import os
import sys
import time
from pathlib import Path

from dotenv import load_dotenv
from markdown_exporter import minutes_to_markdown
from stt_whisper import transcribe_audio
from summarizer_gpt import generate_meeting_minutes

load_dotenv()


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")

    print("=== Meeting Summarizer ===")
    flow_started = time.perf_counter()
    if len(sys.argv) > 1:
        audio_path = sys.argv[1].strip().strip('"')
    else:
        audio_path = input("Enter your audio file path (mp3, wav, m4a, webm, mp4 etc.):\n> ").strip().strip('"')

    if not os.path.isfile(audio_path):
        print(f"\n[ERROR] Audio file not found: {audio_path}")
        return 1

    stt_model = os.getenv("GROQ_WHISPER_MODEL", "whisper-large-v3-turbo")
    print(f"\n[STEP 1] Transcribing audio with Groq Whisper ({stt_model})...")
    started = time.perf_counter()
    try:
        transcript = transcribe_audio(audio_path)
    except Exception as exc:
        print(f"\n[ERROR] Transcription failed: {type(exc).__name__}: {exc}")
        return 1
    transcribe_time = time.perf_counter() - started
    cache_note = " (cache hit)" if transcript.get("cached") else ""
    print(f"[DONE] Transcript ready in {transcribe_time:.2f}s "
          f"({transcript.get('chunks', 1)} chunk(s)){cache_note}")

    print("\n[STEP 2] Generating meeting minutes via Groq API...")
    started = time.perf_counter()
    minutes = generate_meeting_minutes(transcript.get("text", ""))
    summarize_time = time.perf_counter() - started
    if str(minutes.get("title", "")).strip().lower() == "error":
        print(f"\n[ERROR] {minutes.get('summary')}")
        return 1
    print(f"[DONE] Minutes ready in {summarize_time:.2f}s")

    minutes["_segments"] = transcript.get("segments") or []
    minutes["_transcript"] = transcript.get("text", "")

    print("\n[STEP 3] Saving meeting minutes as Markdown...")
    try:
        md_path = minutes_to_markdown(minutes)
    except Exception as exc:
        print(f"\n[ERROR] Failed to save markdown: {exc}")
        return 1
    print(f"[DONE] Meeting minutes saved as Markdown: {md_path}")

    print("\n===== MEETING MINUTES =====\n")
    print(Path(md_path).read_text(encoding="utf-8"))
    print(f"\n[TIMING] transcribe={transcribe_time:.2f}s summarize={summarize_time:.2f}s "
          f"total={time.perf_counter() - flow_started:.2f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
