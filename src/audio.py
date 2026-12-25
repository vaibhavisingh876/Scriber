import os
import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

import imageio_ffmpeg

MAX_GROQ_FILE_BYTES = 25 * 1024 * 1024  # free tier upload limit
DURATION_RE = re.compile(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)")


@dataclass
class Chunk:
    path: str
    start: float
    end: float


def ffmpeg_exe() -> str:
    return os.getenv("FFMPEG_BIN") or shutil.which("ffmpeg") or imageio_ffmpeg.get_ffmpeg_exe()


def probe_duration(audio_path: str) -> float:
    proc = subprocess.run(
        [ffmpeg_exe(), "-hide_banner", "-i", str(audio_path)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    match = DURATION_RE.search(proc.stderr)
    if not match:
        detail = (proc.stderr or "").strip().splitlines()[-1:]
        raise RuntimeError(f"Could not determine audio duration: {' '.join(detail) or audio_path}")
    hours, minutes, seconds = match.groups()
    return int(hours) * 3600 + int(minutes) * 60 + float(seconds)


def split_audio(
    audio_path: str,
    out_dir: str,
    chunk_seconds: float = 600.0,
    overlap_seconds: float = 3.0,
) -> list[Chunk]:
    """Decode to 16kHz mono FLAC and split into overlapping chunks (Groq preprocesses to 16kHz mono anyway)."""
    if chunk_seconds <= 0 or overlap_seconds < 0 or overlap_seconds >= chunk_seconds:
        raise ValueError("Invalid chunk settings: need 0 <= overlap < chunk_seconds")

    duration = probe_duration(audio_path)
    step = chunk_seconds - overlap_seconds
    chunks = []
    start = 0.0
    index = 0

    while start < duration:
        end = min(start + chunk_seconds, duration)
        if end - start < 0.05:
            break
        out_path = str(Path(out_dir) / f"chunk_{index:03d}.flac")
        proc = subprocess.run(
            [
                ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-y",
                "-ss", f"{start:.3f}", "-i", str(audio_path),
                "-t", f"{end - start:.3f}", "-vn",
                "-ar", "16000", "-ac", "1", "-map", "0:a:0",
                "-c:a", "flac", "-sample_fmt", "s16", out_path,
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        if proc.returncode != 0 or not os.path.exists(out_path) or os.path.getsize(out_path) == 0:
            raise RuntimeError(f"ffmpeg failed on chunk {index}: {(proc.stderr or '').strip()}")
        if os.path.getsize(out_path) > MAX_GROQ_FILE_BYTES:
            raise RuntimeError(
                f"Chunk {index} is larger than 25MB. Reduce CHUNK_SECONDS (currently {chunk_seconds})."
            )
        chunks.append(Chunk(path=out_path, start=start, end=end))
        if end >= duration:
            break
        start += step
        index += 1

    if not chunks:
        raise RuntimeError("Audio file produced no chunks")
    return chunks
