
import json
from dotenv import load_dotenv
from google import genai
from google.genai import types
from google.genai.errors import APIError

load_dotenv()
# SDK apne aap GEMINI_API_KEY (ya GOOGLE_API_KEY) .env se utha leta hai
# Client initialization
try:
    client = genai.Client()
except Exception as e:
    print(f"Error initializing Gemini client: {e}")
    client = None


def _parse_minutes(text: str, transcript: str) -> dict:
    """Parse Gemini's JSON response (tolerating ```json fences) and fill missing fields."""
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
    Call Gemini API for abstractive meeting summary using the google-genai SDK.
    """
    if not client:
        return {"title": "Error", "summary": "Gemini Client not initialized.", "decisions": [], "action_items": [], "attendees": []}

    if not transcript.strip():
        return {"title": "Error", "summary": "No transcript available.", "decisions": [], "action_items": [], "attendees": []}

    # Prompt structure
    system_instruction = (
        "You are a professional meeting summarization assistant. "
        "Analyze the following transcript and return the results as a single, "
        "well-formed JSON object. The keys must be 'title', 'summary', 'attendees' (array of strings), "
        "'decisions' (array of strings), and 'action_items' (array of objects with 'task', 'owner', and 'due' keys)."
    )
    
    config = types.GenerateContentConfig(
        temperature=0.1,
        system_instruction=system_instruction,
        response_mime_type="application/json"
    )

    try:
        response = client.models.generate_content(
            model='gemini-2.5-flash',
            contents=f"Meeting Transcript to Summarize:\n\n{transcript}",
            config=config,
        )
        
        # Parse the JSON string from the response
        try:
            return _parse_minutes(response.text, transcript)
        except (json.JSONDecodeError, ValueError):
            return {"title": "Error", "summary": f"Gemini API returned unparsable JSON: {response.text}", "decisions": [], "action_items": [], "attendees": [], "_transcript": transcript}
            
    except APIError as e:
        return {"title": "Error", "summary": f"Gemini API Error: {str(e)}", "decisions": [], "action_items": [], "attendees": [], "_transcript": transcript}
    except Exception as e:
        return {"title": "Error", "summary": f"An unexpected error occurred: {str(e)}", "decisions": [], "action_items": [], "attendees": [], "_transcript": transcript}