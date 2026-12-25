# Scriber

Turn a meeting recording into structured minutes: summary, attendees, decisions, action items and a timestamped transcript.

## Run

```bash
pip install -r requirements.txt
```

Add your Groq API key to `.env` (see `.env.example`):

```
GROQ_API_KEY=your_api_key_here
```

CLI:

```bash
python src/main.py path/to/audio.mp3
```

Web UI:

```bash
python src/web.py
```

Open **http://127.0.0.1:8000** and upload an audio file.

## How it works

- **Chunked transcription:** ffmpeg converts audio to 16kHz mono 16-bit FLAC and splits it into 10-minute chunks with 3s overlap, keeping each chunk under Groq's 25MB upload limit.
- **Overlap merge:** Groq Whisper returns word timestamps; overlapping words are matched and reconciled so boundary words are not dropped or duplicated.
- **Retries:** transient Groq errors are retried with `Retry-After` support and exponential backoff with jitter.
- **Caching:** transcripts and summaries are cached by SHA-256 content hash for instant repeat runs.
- **Summarization:** short transcripts use one Groq JSON call; long ones use sentence-aware map-reduce with deterministic dedupe before the final summary.
- **Output:** Markdown with attendees, summary, decisions, action items and the full transcript with timestamps.

## Configuration

| Variable | Default | Purpose |
|---|---|---|
| `GROQ_API_KEY` | — | Required Groq API key |
| `GROQ_WHISPER_MODEL` | `whisper-large-v3-turbo` | Speech-to-text model |
| `GROQ_MODEL` | `openai/gpt-oss-120b` | Chat model for minutes |
| `CHUNK_SECONDS` | `600` | Audio chunk length |
| `CHUNK_OVERLAP` | `3` | Overlap between chunks (seconds) |
| `MAP_CHARS` | `8000` | Transcript length before map-reduce |
| `CACHE_DIR` | `~/.cache/scriber` | Cache location |
| `NO_CACHE` | unset | Set `1` to disable caching |
| `PORT` | `8000` | Web UI port |
| `HOST` | `127.0.0.1` | Web UI bind address |
| `MAX_UPLOAD_MB` | `100` | Max web upload size |

## Notes

- Groq's free tier has audio and token rate limits; retries wait and recover from 429s automatically.
- Whisper provides timestamps but not speaker diarization, so action item owners come from the transcript content.
- Unknown owners are shown as `Unassigned` and missing due dates as `Not specified`.
