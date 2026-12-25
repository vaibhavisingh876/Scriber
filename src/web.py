import json
import os
import re
import tempfile
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from markdown_exporter import render_markdown
from stt_whisper import transcribe_audio
from summarizer_gpt import generate_meeting_minutes
from utils import log

WEB_DIR = Path(__file__).resolve().parent / "web"
MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "100"))
MAX_UPLOAD_BYTES = MAX_UPLOAD_MB * 1024 * 1024
ALLOWED_EXTENSIONS = {".mp3", ".wav", ".m4a", ".webm", ".mp4", ".flac", ".ogg", ".mpga", ".mpeg"}


def parse_audio_upload(content_type: str, body: bytes) -> tuple[str, bytes]:
    """Minimal multipart/form-data parser for a single field named 'audio'."""
    match = re.search(r'boundary=([^;]+)', content_type or "")
    if not match:
        raise ValueError("Invalid upload request (missing multipart boundary)")
    boundary = match.group(1).strip().strip('"').encode("utf-8")

    for part in body.split(b"--" + boundary):
        if not part or part.startswith(b"--"):
            continue
        headers_blob, sep, payload = part.partition(b"\r\n\r\n")
        if not sep:
            continue
        headers = headers_blob.decode("utf-8", errors="replace")
        if 'name="audio"' not in headers:
            continue
        filename_match = re.search(r'filename="([^"]*)"', headers)
        filename = filename_match.group(1) if filename_match else "audio"
        if payload.endswith(b"\r\n"):
            payload = payload[:-2]
        if not payload:
            raise ValueError("Uploaded audio file is empty")
        return filename, payload

    raise ValueError("No audio file found in upload")


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        log(f"[WEB] {self.address_string()} - {fmt % args}")

    def _json(self, status: int, data: dict):
        body = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            page = (WEB_DIR / "index.html").read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(page)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(page)
        elif self.path == "/favicon.ico":
            self.send_response(204)
            self.end_headers()
        else:
            self.send_response(404)
            self.end_headers()

    def do_POST(self):
        if self.path != "/api/summarize":
            self._json(404, {"ok": False, "error": "Not found"})
            return

        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            length = 0
        if length <= 0:
            self._json(400, {"ok": False, "error": "Empty upload"})
            return
        if length > MAX_UPLOAD_BYTES:
            self._json(413, {"ok": False, "error": f"File too large (max {MAX_UPLOAD_MB}MB)"})
            return

        try:
            filename, payload = parse_audio_upload(self.headers.get("Content-Type", ""), self.rfile.read(length))
        except ValueError as exc:
            self._json(400, {"ok": False, "error": str(exc)})
            return

        suffix = Path(filename).suffix.lower()
        if suffix not in ALLOWED_EXTENSIONS:
            self._json(400, {
                "ok": False,
                "error": f"Unsupported file type '{suffix}'. Use one of: {', '.join(sorted(ALLOWED_EXTENSIONS))}",
            })
            return

        started = time.perf_counter()
        with tempfile.TemporaryDirectory(prefix="meeting_web_") as temp_dir:
            audio_path = Path(temp_dir) / f"upload{suffix}"
            audio_path.write_bytes(payload)

            try:
                log(f"[WEB] transcribing {filename} ({len(payload) / 1024 / 1024:.1f} MB)")
                trans_started = time.perf_counter()
                transcript = transcribe_audio(str(audio_path))
                transcribe_time = time.perf_counter() - trans_started
            except Exception as exc:
                log(f"[WEB] transcription failed: {type(exc).__name__}: {exc}")
                self._json(500, {"ok": False, "error": f"Transcription failed: {type(exc).__name__}: {exc}"})
                return

            try:
                log(f"[WEB] generating minutes for {filename}")
                sum_started = time.perf_counter()
                minutes = generate_meeting_minutes(transcript.get("text", ""))
                summarize_time = time.perf_counter() - sum_started
            except Exception as exc:
                log(f"[WEB] summarization failed: {type(exc).__name__}: {exc}")
                self._json(500, {"ok": False, "error": f"Summarization failed: {type(exc).__name__}: {exc}"})
                return

            if str(minutes.get("title", "")).strip().lower() == "error":
                self._json(502, {"ok": False, "error": str(minutes.get("summary") or "Summarization failed")})
                return

            minutes["_segments"] = transcript.get("segments") or []
            minutes["_transcript"] = transcript.get("text", "")
            markdown = render_markdown(minutes)

            timings = {
                "transcribe": round(transcribe_time, 2),
                "summarize": round(summarize_time, 2),
                "total": round(time.perf_counter() - started, 2),
            }
            log(f"[WEB] done in {timings['total']:.2f}s")
            self._json(200, {"ok": True, "markdown": markdown, "timings": timings})


def main():
    port = int(os.getenv("PORT", "8000"))
    host = os.getenv("HOST", "127.0.0.1")
    server = ThreadingHTTPServer((host, port), Handler)
    shown_host = "127.0.0.1" if host in ("0.0.0.0", "::") else host
    log(f"Meeting Summarizer UI: http://{shown_host}:{port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
