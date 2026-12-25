# Meeting Summarizer

Turn a meeting recording into structured minutes (summary, attendees, decisions, action items) saved as Markdown.

Groq-only pipeline: **chunked Whisper transcription → overlap-aware transcript merge → retry/backoff + caching → map-reduce LLM summarization → timestamped Markdown**.

```
audio file
  -> ffmpeg: 16kHz mono FLAC, overlapping chunks
  -> Groq Whisper (word timestamps) -> overlap reconciliation -> transcript cache
  -> Groq chat: single call or map-reduce -> summary cache
  -> Markdown minutes + timestamped transcript
```

## Setup

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS / Linux:
source .venv/bin/activate

pip install -r requirements.txt
```

`requirements.txt` only needs `python-dotenv`, `openai` (used for Groq's OpenAI-compatible API) and `imageio-ffmpeg` (bundles an ffmpeg binary; no local Whisper/torch install).

Copy `.env.example` to `.env` and add your Groq API key (https://console.groq.com/keys):

```
GROQ_API_KEY=your_api_key_here
```

## Usage

```bash
python src/main.py [path/to/audio.mp3]
```

- Pass the audio path as an argument, or run without it and enter the path when prompted.
- Supports `mp3, wav, m4a, webm, mp4, flac, ogg, mpga, mpeg` (via ffmpeg).
- Prints per-step timings, chunk count and cache hits.
- Saves `<title>_<timestamp>.md` in the current folder, including a timestamped full transcript.
- Re-running on the same audio/config serves transcript and summary from cache in ~0s.

## Minimal Web UI

```bash
python src/web.py
```

Open **http://127.0.0.1:8000** and upload an audio file (click or drag & drop). It uses the same pipeline and shows the generated minutes below; no signup, no database, no extra framework. Uploads are processed in a temporary folder and deleted after the request. Set `PORT` to change the port.

## Deploy on Render (free)

The repo includes `render.yaml` for a free Render web service:

1. Push this repo to GitHub.
2. Open `https://render.com/deploy?repo=https://github.com/vaibhavisingh876/meeting_summarizer` and sign in with GitHub.
3. When prompted, paste `GROQ_API_KEY` (it is never stored in the repo).
4. Render runs `pip install -r requirements.txt` and `python src/web.py` on `0.0.0.0` with its `PORT`.

Free instances sleep after 15 minutes without traffic and cold-start on the next request; `HOST` and `PORT` are read from the environment. Uploads over the default 100MB cap are rejected (`MAX_UPLOAD_MB`).

## How it works (points to defend)

### 1. Chunked speech-to-text (`src/audio.py`, `src/stt_whisper.py`)

- `ffmpeg` probes duration and splits audio into **600s chunks with 3s overlap** (`CHUNK_SECONDS`, `CHUNK_OVERLAP`).
- Each chunk is converted to **16kHz mono FLAC** (Groq downsamples to 16kHz mono anyway; FLAC keeps uploads small) and checked against Groq's **25MB** free-tier upload limit.
- Groq Whisper (`whisper-large-v3-turbo` by default) is called with `response_format="verbose_json"` and **word + segment timestamps**.
- Why chunk instead of one upload: long meetings exceed the 25MB limit, and chunking allows progress logs/retries per chunk.
- Chunks live in a `tempfile.TemporaryDirectory`; they are deleted automatically after upload.

### 2. Overlap reconciliation (`src/stt_whisper.py`)

- Word timestamps from each chunk are converted to **absolute time** by adding the chunk's start offset.
- Naive timestamp trimming can drop a boundary word (a word spanning the cut) or duplicate one. Instead, for each new chunk we:
  1. Take the previous merged tail and new chunk head (40-word window).
  2. Find the **longest suffix/prefix match on normalized tokens** (ignoring case/punctuation).
  3. Replace the matched old tail with the new chunk's version (its right-side context fixes punctuation at the old artificial cut) and append only the words after the match.
  4. Fall back to midpoint timestamp trimming if no match is found.
- Text is rebuilt with a punctuation-aware detokenizer, then grouped into sentence/time-gap segments for the timestamped Markdown transcript.

### 3. Retry, backoff and rate limits (`src/utils.py`)

- The `OpenAI` client is created with `max_retries=0`, so `call_with_retry` is the single retry controller (clear logs, no hidden SDK retries).
- Retries transient HTTP statuses (`408, 409, 429, 500, 502, 503, 504`) plus connection/timeout errors.
- If Groq returns `Retry-After` (e.g. on 429), that delay is respected; otherwise **exponential backoff + jitter**, capped at 60s.
- Non-retryable `4xx` errors fail immediately.
- Transcription retries **re-open the chunk file on every attempt**, so a failed request never retries with an already-consumed file handle.

### 4. Content-addressed caching (`src/utils.py`)

- Transcript cache key = `SHA-256(audio bytes)` + hash of STT config (`model`, chunk size, overlap, language, `STT_VERSION`). Cache hit skips ffmpeg and API calls.
- Summary cache key = `SHA-256(transcript)` + hash of summary config (`model`, `MAP_CHARS`, `SUMMARY_VERSION`). Bumping the version string invalidates old prompt/parser caches.
- JSON cache files live in `~/.cache/meeting_summarizer/` (override with `CACHE_DIR`); writes are atomic (`tmp` + `os.replace`); corrupt cache files are ignored and recomputed.
- Disable with `NO_CACHE=1`.

### 5. Map-reduce summarization (`src/summarizer_gpt.py`)

- Short transcripts (≤ `MAP_CHARS`, default 8000 chars) use **one** Groq JSON-mode call.
- Long transcripts are split near sentence/newline boundaries, each part is **mapped** to partial JSON, then **reduced** into final minutes:
  - Maps run per chunk with the same JSON schema.
  - Python deterministically merges/dedupes attendees, decisions and action items before the reduce call (so duplicates don't multiply).
  - Reduce removes contradictions and writes the final concise summary.
- `response_format={"type": "json_object"}` is used, with a tolerant parser that strips code fences/prose and normalizes missing or malformed fields (`action_items` always `{task, owner, due}`).
- Why: avoids truncating long meetings and stays within Groq free-tier token limits while still using LLM reasoning for the final merge.

### 6. Robust CLI, minimal web UI and Markdown (`src/main.py`, `src/web.py`, `src/markdown_exporter.py`)

- CLI: `python src/main.py audio.m4a` or interactive input.
- Web: `python src/web.py` serves one HTML page with a file upload box (click or drag & drop); selecting a file POSTs it to `/api/summarize`, runs the same pipeline and reveals the result card below. No auth/signup/database/frontend framework; stdlib `ThreadingHTTPServer` + ~20-line multipart parser; upload saved in a temp dir and deleted after request.
- Per-step timings, chunk progress, cache-hit and retry logs make behavior observable.
- Windows-safe console output (`errors="replace"`); no emoji prints that crash legacy cp1252 consoles.
- Markdown contains Attendees, Summary, Decisions, Action Items and timestamped Full Transcript. Same `render_markdown()` is shared by CLI file export and web response.

## Environment options

| Variable | Default | Purpose |
|---|---|---|
| `GROQ_API_KEY` | — | Required Groq API key |
| `GROQ_WHISPER_MODEL` | `whisper-large-v3-turbo` | Speech-to-text model |
| `GROQ_MODEL` | `openai/gpt-oss-120b` | Chat model for minutes |
| `STT_LANGUAGE` | auto | ISO-639-1 language hint (e.g. `en`) |
| `CHUNK_SECONDS` | `600` | Audio chunk length |
| `CHUNK_OVERLAP` | `3` | Overlap between chunks (seconds) |
| `MAP_CHARS` | `8000` | Transcript chars before map-reduce kicks in |
| `MAX_ATTEMPTS` | `5` | Max tries per Groq API call |
| `RETRY_BASE_SECONDS` | `1.5` | Exponential backoff base |
| `RETRY_MAX_SECONDS` | `60` | Backoff cap |
| `GROQ_TIMEOUT` | `120` | Per-request timeout (seconds) |
| `CACHE_DIR` | `~/.cache/meeting_summarizer` | Cache location |
| `NO_CACHE` | unset | Set `1` to disable caching |
| `FFMPEG_BIN` | bundled `imageio-ffmpeg` | Custom ffmpeg executable path |
| `PORT` | `8000` | Port for `src/web.py` UI |
| `HOST` | `127.0.0.1` (Render: `0.0.0.0`) | Bind address for `src/web.py` UI |
| `MAX_UPLOAD_MB` | `100` | Max audio upload size for the web UI |

## Tradeoffs / limitations

- **Groq free tier limits:** ~10 RPM, 100 RPD, 30 min audio/hour and 2h audio/day for Whisper; chat model has ~8K tokens/min and 200K tokens/day. Retries wait and recover from 429s, but a very long meeting on a free key will take longer.
- **Overlap merge is heuristic:** token alignment handles normal Whisper output; if two overlapping transcripts disagree completely, it falls back to timestamp trimming.
- **Map-reduce adds calls:** short meetings stay on the fast single-call path; long meetings trade extra calls for no truncation and deterministic dedupe.
- **No speaker diarization:** Whisper provides word timestamps, not speaker IDs; action item owners come from the LLM reading the transcript.
- **Missing values:** unknown owners become `Unassigned`; missing due dates become `Not specified` in Markdown.
