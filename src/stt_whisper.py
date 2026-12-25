import os
import tempfile
import time

from audio import split_audio
from utils import (
    cache_get,
    cache_set,
    call_with_retry,
    file_sha256,
    get_groq_client,
    log,
    text_sha256,
)

STT_VERSION = "v2"


def _to_dict(response) -> dict:
    if isinstance(response, dict):
        return response
    if hasattr(response, "model_dump"):
        return response.model_dump()
    return {"text": getattr(response, "text", "")}


def _words_to_text(words: list[dict]) -> str:
    text = ""
    for item in words:
        token = item["word"].strip()
        if not token:
            continue
        if not text:
            text = token
        elif token[0] in ".,!?;:%)]}\"'":
            text += token
        else:
            text += " " + token
    return text.strip()


def _words_to_segments(words: list[dict], max_words: int = 28) -> list[dict]:
    segments = []
    current = []
    for word in words:
        if current and word["start"] - current[-1]["end"] > 2.5:
            segments.append(current)
            current = []
        current.append(word)
        if word["word"].rstrip().endswith((".", "?", "!")) or len(current) >= max_words:
            segments.append(current)
            current = []
    if current:
        segments.append(current)
    return [
        {
            "start": round(group[0]["start"], 2),
            "end": round(group[-1]["end"], 2),
            "text": _words_to_text([{"word": w["word"]} for w in group]),
        }
        for group in segments
    ]


def _normalize_token(token: str) -> str:
    return token.lower().strip(".,!?;:\"'()[]{}").strip()


def _chunk_words(chunk, result) -> list[dict]:
    words = []
    for word in result.get("words") or []:
        token = str(word.get("word", "")).strip()
        if not token:
            continue
        start = chunk.start + float(word.get("start", 0.0))
        end = chunk.start + float(word.get("end", start))
        words.append({"start": start, "end": end, "word": token})
    return words


def _trim_against_previous(merged: list[dict], new_words: list[dict], cutoff: float) -> list[dict]:
    """Reconcile overlap between two chunks.

    Whisper can differ slightly at a chunk edge, so a pure timestamp cutoff may drop a boundary word
    (e.g. a word spanning the cut) or duplicate one. First align the longest suffix/prefix token match
    between the previous transcript tail and the new chunk head, then fall back to timestamp trimming.
    """
    window = 40
    previous = merged[-window:]
    head = new_words[:window]
    prev_norm = [_normalize_token(w["word"]) for w in previous]
    head_norm = [_normalize_token(w["word"]) for w in head]

    for length in range(min(len(prev_norm), len(head_norm)), 1, -1):
        needle = prev_norm[-length:]
        matches = [
            i for i in range(len(head_norm) - length + 1)
            if head_norm[i:i + length] == needle
        ]
        if matches:
            # Prefer the match that ends nearest to (but not far past) the previous chunk's end.
            best = max(
                matches,
                key=lambda i: (
                    head[i + length - 1]["end"] <= cutoff + 1.0,
                    head[i + length - 1]["end"],
                ),
            )
            # Use the new chunk's version of the matched overlap words: it had right-side context,
            # so its casing/punctuation at the old chunk's artificial cut is more reliable.
            merged[-length:] = [dict(word) for word in head[best:best + length]]
            return new_words[best + length:]

    # Fallback: keep words whose midpoint is after the previous chunk's end (with small tolerance).
    return [
        w for w in new_words
        if (w["start"] + w["end"]) / 2 >= cutoff - 0.25
    ]


def _merge_words(chunks, responses) -> list[dict]:
    """Merge per-chunk word timestamps, removing duplicated speech in overlapping audio."""
    merged = []
    for index, (chunk, result) in enumerate(zip(chunks, responses)):
        words = _chunk_words(chunk, result)
        if not merged:
            merged.extend(words)
            continue
        cutoff = chunks[index - 1].end
        merged.extend(_trim_against_previous(merged, words, cutoff))
    return merged


def _merge_segments(chunks, responses) -> list[dict]:
    """Fallback when the API response has segments but no word timestamps."""
    merged = []
    cutoff = 0.0
    for index, (chunk, result) in enumerate(zip(chunks, responses)):
        for segment in result.get("segments") or []:
            start = chunk.start + float(segment.get("start", 0.0))
            end = chunk.start + float(segment.get("end", start))
            if index > 0 and (start + end) / 2 < cutoff:
                continue
            merged.append({
                "start": round(start, 2),
                "end": round(end, 2),
                "text": str(segment.get("text", "")).strip(),
            })
        cutoff = chunk.end
    return merged


def transcribe_audio(audio_path: str) -> dict:
    """Transcribe with Groq Whisper in chunks, merge overlaps and cache by audio content hash."""
    model = os.getenv("GROQ_WHISPER_MODEL", "whisper-large-v3-turbo")
    chunk_seconds = float(os.getenv("CHUNK_SECONDS", "600"))
    overlap_seconds = float(os.getenv("CHUNK_OVERLAP", "3"))
    language = os.getenv("STT_LANGUAGE", "").strip()

    audio_key = file_sha256(audio_path)
    config_key = text_sha256(f"{STT_VERSION}|{model}|{chunk_seconds}|{overlap_seconds}|{language}")[:16]
    cache_key = f"{audio_key}_{config_key}"

    cached = cache_get("transcript", cache_key)
    if cached:
        cached["cached"] = True
        log(f"[CACHE] transcript hit ({audio_key[:12]}...)")
        return cached

    client = get_groq_client()
    responses = []
    chunks = []
    with tempfile.TemporaryDirectory(prefix="meeting_") as temp_dir:
        chunks = split_audio(audio_path, temp_dir, chunk_seconds, overlap_seconds)
        log(f"[STT] {len(chunks)} chunk(s), model={model}")

        for index, chunk in enumerate(chunks, 1):
            kwargs = {
                "model": model,
                "response_format": "verbose_json",
                "timestamp_granularities": ["segment", "word"],
                "temperature": 0.0,
            }
            if language:
                kwargs["language"] = language

            def call_chunk(chunk_path=chunk.path, call_kwargs=kwargs):
                # Re-open on every attempt so a retry never uploads an already-consumed file handle.
                with open(chunk_path, "rb") as audio_file:
                    return client.audio.transcriptions.create(file=audio_file, **call_kwargs)

            started = time.perf_counter()
            response = call_with_retry(call_chunk, f"transcribe chunk {index}/{len(chunks)}")
            log(f"[STT] chunk {index}/{len(chunks)} done in {time.perf_counter() - started:.2f}s")
            responses.append(_to_dict(response))

    has_words = any(result.get("words") for result in responses)
    if has_words:
        merged_words = _merge_words(chunks, responses)
        text = _words_to_text(merged_words)
        segments = _words_to_segments(merged_words)
    else:
        segments = _merge_segments(chunks, responses)
        text = " ".join(segment["text"] for segment in segments).strip()

    result = {
        "text": text,
        "segments": segments,
        "chunks": len(chunks),
        "cached": False,
    }
    cache_set("transcript", cache_key, result)
    return result
