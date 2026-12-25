# Meeting Summarizer

Turn a meeting recording into structured minutes (summary, attendees, decisions, action items) saved as a Markdown file.

- **Speech to text:** [OpenAI Whisper](https://github.com/openai/whisper) (runs locally, offline)
- **Summary:** [Groq](https://groq.com) API (`openai/gpt-oss-120b` by default)

## Setup

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS / Linux:
source .venv/bin/activate

pip install -r requirements.txt
```

Copy `.env.example` to `.env` and add your Groq API key (get one from https://console.groq.com/keys):

```
GROQ_API_KEY=your_api_key_here
```

> On first run Whisper downloads the model (`small` by default, ~460 MB).
> Set `WHISPER_MODEL=tiny` in `.env` for a faster/lighter run.
> Set `GROQ_MODEL` in `.env` to use a different Groq model.

## Usage

```bash
python src/main.py
```

Enter the path to an audio/video file (mp3, wav, m4a, webm, mp4, etc.). The script will:

1. Transcribe the audio with Whisper.
2. Generate meeting minutes with Groq.
3. Save the minutes as a Markdown file in the current folder, including the full transcript.

## Project structure

```
src/
  main.py              # CLI entry point
  stt_whisper.py       # Whisper transcription
  summarizer_gpt.py    # Groq summary (structured JSON)
  markdown_exporter.py # Markdown output
  utils.py             # Transcript cleaning helper
```
