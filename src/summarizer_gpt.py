import json
import os
import time

from utils import cache_get, cache_set, call_with_retry, get_groq_client, log, text_sha256

SUMMARY_VERSION = "v4"
SYSTEM_INSTRUCTION = (
    "You are a professional meeting summarization assistant. "
    "Analyze the transcript and return a single, well-formed JSON object with keys: "
    "'title' (string), 'summary' (string), "
    "'attendees' (array of strings: all named people in the transcript, including speakers and action-item owners), "
    "'decisions' (array of strings), and 'action_items' (array of objects with 'task', 'owner', and 'due' keys). "
    "Only use information present in the transcript. Use 'Unassigned' for unknown owners and '' for unknown due dates."
)


def _clean_actions(items) -> list[dict]:
    cleaned = []
    for item in items if isinstance(items, list) else []:
        if isinstance(item, dict):
            task = str(item.get("task") or "").strip()
            owner = str(item.get("owner") or "Unassigned").strip() or "Unassigned"
            due = str(item.get("due") or "").strip()
        else:
            task, owner, due = str(item).strip(), "Unassigned", ""
        if task:
            cleaned.append({"task": task, "owner": owner, "due": due})
    return cleaned


def _parse_minutes(text: str, transcript: str = "") -> dict:
    """Parse Groq's JSON response (tolerating ```json fences) and fill missing fields."""
    text = (text or "").strip()
    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end > start:
        text = text[start:end + 1]

    data = json.loads(text)
    if not isinstance(data, dict):
        raise ValueError("Response is not a JSON object")

    return {
        "title": data.get("title") or "Meeting Minutes",
        "summary": data.get("summary") or "",
        "attendees": [str(a).strip() for a in data.get("attendees", []) if str(a).strip()]
        if isinstance(data.get("attendees"), list) else [],
        "decisions": [str(d).strip() for d in data.get("decisions", []) if str(d).strip()]
        if isinstance(data.get("decisions"), list) else [],
        "action_items": _clean_actions(data.get("action_items")),
        "_transcript": transcript,
    }


def _split_transcript(text: str, max_chars: int) -> list[str]:
    """Split long transcripts near sentence/newline boundaries for map-reduce summarization."""
    text = text.strip()
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + max_chars, len(text))
        if end < len(text):
            window = text[start:end]
            cut = max(window.rfind("\n"), window.rfind(". "), window.rfind("? "), window.rfind("! "))
            if cut > max_chars // 2:
                end = start + cut + 1
            else:
                space = window.rfind(" ")
                if space > 0:
                    end = start + space
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        start = end
    return chunks


def _key(value) -> str:
    return " ".join(str(value).lower().split()).strip(" .")


def _merge_partials(partials: list[dict]) -> dict:
    """Deterministic merge before the reduce call: union/dedupe lists so repeated items don't multiply."""
    summaries, attendees, decisions, actions = [], [], [], []
    seen_attendees, seen_decisions, seen_actions = set(), set(), set()

    for partial in partials:
        summary = str(partial.get("summary") or "").strip()
        if summary:
            summaries.append(summary)
        for attendee in partial.get("attendees") or []:
            attendee = str(attendee).strip()
            if attendee and _key(attendee) not in seen_attendees:
                seen_attendees.add(_key(attendee))
                attendees.append(attendee)
        for decision in partial.get("decisions") or []:
            decision = str(decision).strip()
            if decision and _key(decision) not in seen_decisions:
                seen_decisions.add(_key(decision))
                decisions.append(decision)
        for item in partial.get("action_items") or []:
            if not isinstance(item, dict):
                continue
            task = str(item.get("task") or "").strip()
            owner = str(item.get("owner") or "Unassigned").strip() or "Unassigned"
            due = str(item.get("due") or "").strip()
            dedupe_key = (_key(task), _key(owner), _key(due))
            if task and dedupe_key not in seen_actions:
                seen_actions.add(dedupe_key)
                actions.append({"task": task, "owner": owner, "due": due})

    return {"summaries": summaries, "attendees": attendees, "decisions": decisions, "action_items": actions}


def _call_json(client, model: str, system: str, user: str, label: str) -> dict:
    def request():
        return client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            temperature=0.1,
            response_format={"type": "json_object"},
        )

    response = call_with_retry(request, label)
    return _parse_minutes(response.choices[0].message.content)


def generate_meeting_minutes(transcript: str) -> dict:
    """Summarize with Groq: single call for short transcripts, map-reduce for long ones, cached by content."""
    if not transcript or not transcript.strip():
        return {"title": "Error", "summary": "No transcript available.", "decisions": [], "action_items": [], "attendees": []}

    model = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
    map_chars = int(os.getenv("MAP_CHARS", "8000"))
    cache_key = text_sha256(f"{SUMMARY_VERSION}|{model}|{map_chars}|{transcript}")

    cached = cache_get("summary", cache_key)
    if cached:
        cached["_transcript"] = transcript
        log(f"[CACHE] summary hit ({cache_key[:12]}...)")
        return cached

    try:
        client = get_groq_client()
        chunks = _split_transcript(transcript, map_chars)

        if len(chunks) <= 1:
            raw = _call_json(client, model, SYSTEM_INSTRUCTION,
                             f"Meeting Transcript to Summarize:\n\n{transcript}", "summarize")
        else:
            log(f"[SUMMARY] map-reduce: {len(chunks)} chunk(s), model={model}")
            partials = []
            for index, chunk in enumerate(chunks, 1):
                user = (
                    f"Meeting transcript part {index} of {len(chunks)}.\n"
                    "Extract partial minutes from this part only. Include every named person as an attendee. "
                    "Use empty strings/lists for fields missing here.\n\n"
                    f"{chunk}"
                )
                started = time.perf_counter()
                partials.append(_call_json(client, model, SYSTEM_INSTRUCTION, user, f"map {index}/{len(chunks)}"))
                log(f"[SUMMARY] map {index}/{len(chunks)} done in {time.perf_counter() - started:.2f}s")

            merged = _merge_partials(partials)
            reduce_payload = json.dumps(
                {"section_summaries": merged["summaries"], "attendees": merged["attendees"],
                 "decisions": merged["decisions"], "action_items": merged["action_items"]},
                ensure_ascii=False, indent=2,
            )
            reduce_user = (
                "These partial minutes were extracted from different parts of the same meeting. "
                "Merge them into one final set of meeting minutes: remove duplicates/contradictions, "
                "write one concise overall summary, and return the same JSON schema.\n\n"
                f"{reduce_payload}"
            )
            started = time.perf_counter()
            raw = _call_json(client, model, SYSTEM_INSTRUCTION, reduce_user, "reduce")
            log(f"[SUMMARY] reduce done in {time.perf_counter() - started:.2f}s")

        result = _parse_minutes(json.dumps(raw), transcript)
        cache_set("summary", cache_key, result)
        return result
    except Exception as exc:
        return {
            "title": "Error",
            "summary": f"Summary failed: {type(exc).__name__}: {exc}",
            "decisions": [], "action_items": [], "attendees": [],
            "_transcript": transcript,
        }
