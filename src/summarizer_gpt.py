import json
import os
from dotenv import load_dotenv
from openai import OpenAI, APIError

load_dotenv()

# Groq exposes an OpenAI-compatible API
try:
    client = OpenAI(
        api_key=os.getenv("GROQ_API_KEY"),
        base_url="https://api.groq.com/openai/v1",
    )
except Exception as e:
    print(f"Error initializing Groq client: {e}")
    client = None


def _parse_minutes(text: str, transcript: str) -> dict:
    """Parse Groq's JSON response (tolerating ```json fences) and fill missing fields."""
    text = (text or "").strip()
    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end > start:
        text = text[start:end + 1]

    data = json.loads(text)
    if not isinstance(data, dict):
        raise ValueError("Response is not a JSON object")

    minutes = {
        "title": data.get("title") or "Meeting Minutes",
        "summary": data.get("summary") or "",
        "attendees": data.get("attendees") if isinstance(data.get("attendees"), list) else [],
        "decisions": data.get("decisions") if isinstance(data.get("decisions"), list) else [],
        "action_items": data.get("action_items") if isinstance(data.get("action_items"), list) else [],
        "_transcript": transcript,
    }
    return minutes


def generate_meeting_minutes(transcript: str) -> dict:
    """
    Call Groq API for abstractive meeting summary.
    """
    if not client:
        return {"title": "Error", "summary": "Groq Client not initialized. Check GROQ_API_KEY in .env.", "decisions": [], "action_items": [], "attendees": []}

    if not transcript.strip():
        return {"title": "Error", "summary": "No transcript available.", "decisions": [], "action_items": [], "attendees": []}

    system_instruction = (
        "You are a professional meeting summarization assistant. "
        "Analyze the following transcript and return the results as a single, "
        "well-formed JSON object. The keys must be 'title', 'summary', 'attendees' (array of strings), "
        "'decisions' (array of strings), and 'action_items' (array of objects with 'task', 'owner', and 'due' keys)."
    )

    try:
        response = client.chat.completions.create(
            model=os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"),
            messages=[
                {"role": "system", "content": system_instruction},
                {"role": "user", "content": f"Meeting Transcript to Summarize:\n\n{transcript}"},
            ],
            temperature=0.1,
            response_format={"type": "json_object"},
        )

        content = response.choices[0].message.content
        try:
            return _parse_minutes(content, transcript)
        except (json.JSONDecodeError, ValueError):
            return {"title": "Error", "summary": f"Groq API returned unparsable JSON: {content}", "decisions": [], "action_items": [], "attendees": [], "_transcript": transcript}

    except APIError as e:
        return {"title": "Error", "summary": f"Groq API Error: {str(e)}", "decisions": [], "action_items": [], "attendees": [], "_transcript": transcript}
    except Exception as e:
        return {"title": "Error", "summary": f"An unexpected error occurred: {str(e)}", "decisions": [], "action_items": [], "attendees": [], "_transcript": transcript}
