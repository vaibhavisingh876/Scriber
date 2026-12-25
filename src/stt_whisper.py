import os
import whisper

# Load model once (override with WHISPER_MODEL in .env)
model = whisper.load_model(os.getenv("WHISPER_MODEL", "small"))

def transcribe_audio(audio_path: str) -> str:
    """
    Offline Whisper transcription for meeting audio.
    Returns transcript as string.
    """
    print("[INFO] Converting speech to text...")
    result = model.transcribe(audio_path)
    text = result.get("text", "")
    if not text.strip():
        return "No speech detected."
    return text
