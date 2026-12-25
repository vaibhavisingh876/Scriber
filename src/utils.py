import hashlib
import json
import os
import random
import time
from pathlib import Path

from dotenv import load_dotenv
from openai import APIConnectionError, APIStatusError, OpenAI

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

GROQ_BASE_URL = "https://api.groq.com/openai/v1"
RETRYABLE_STATUS = {408, 409, 429, 500, 502, 503, 504}


def log(message: str) -> None:
    print(message, flush=True)


def get_groq_client() -> OpenAI:
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError("GROQ_API_KEY is missing. Add it to .env (see .env.example).")
    # OpenAI SDK's own retries are disabled so call_with_retry controls backoff/logging.
    return OpenAI(
        api_key=api_key,
        base_url=GROQ_BASE_URL,
        max_retries=0,
        timeout=float(os.getenv("GROQ_TIMEOUT", "120")),
    )


def _retry_after(exc: APIStatusError):
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None) or {}
    value = headers.get("retry-after") or headers.get("Retry-After")
    try:
        return max(0.0, float(value)) if value is not None else None
    except (TypeError, ValueError):
        return None


def _backoff(attempt: int, base: float, cap: float) -> float:
    return min(cap, base * (2 ** (attempt - 1))) + random.uniform(0, 0.5)


def call_with_retry(fn, label: str = "Groq API call"):
    """Retry transient Groq errors with Retry-After support and exponential backoff + jitter."""
    max_attempts = int(os.getenv("MAX_ATTEMPTS", "5"))
    base = float(os.getenv("RETRY_BASE_SECONDS", "1.5"))
    cap = float(os.getenv("RETRY_MAX_SECONDS", "60"))

    for attempt in range(1, max_attempts + 1):
        try:
            return fn()
        except APIStatusError as exc:
            if exc.status_code not in RETRYABLE_STATUS or attempt == max_attempts:
                raise
            delay = _retry_after(exc)
            if delay is None:
                delay = _backoff(attempt, base, cap)
            log(f"[RETRY] {label}: HTTP {exc.status_code}, retrying in {delay:.1f}s "
                f"(attempt {attempt}/{max_attempts})")
        except APIConnectionError as exc:
            if attempt == max_attempts:
                raise
            delay = _backoff(attempt, base, cap)
            log(f"[RETRY] {label}: {type(exc).__name__}, retrying in {delay:.1f}s "
                f"(attempt {attempt}/{max_attempts})")
        time.sleep(delay)


def file_sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def text_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def cache_dir() -> Path:
    path = Path(os.getenv("CACHE_DIR", Path.home() / ".cache" / "meeting_summarizer"))
    path.mkdir(parents=True, exist_ok=True)
    return path


def cache_get(namespace: str, key: str):
    if os.getenv("NO_CACHE", "").lower() in {"1", "true", "yes"}:
        return None
    path = cache_dir() / f"{namespace}_{key}.json"
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def cache_set(namespace: str, key: str, data) -> None:
    if os.getenv("NO_CACHE", "").lower() in {"1", "true", "yes"}:
        return
    path = cache_dir() / f"{namespace}_{key}.json"
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)
