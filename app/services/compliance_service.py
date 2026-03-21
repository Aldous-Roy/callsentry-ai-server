import requests
import json
import logging
from app.models.response_models import SopCompliance

OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL_NAME = "llama3.2"

def check_compliance(conversation_json):
    """
    Analyzes the conversation strictly to verify SOP compliance rules.
    """
    prompt = f"""
Analyze the following call center conversation for SOP compliance.

Return ONLY valid JSON with exactly these boolean keys:
{{
 "greeting_used": <true/false>,
 "verification_done": <true/false>,
 "refund_policy_explained": <true/false>,
 "polite_closing": <true/false>
}}

Conversation:
{json.dumps(conversation_json)}
"""
    try:
        response = requests.post(
            OLLAMA_URL,
            json={"model": MODEL_NAME, "prompt": prompt, "format": "json", "stream": False},
            timeout=40
        )
        response.raise_for_status()
        parsed = json.loads(response.json().get("response", "{}"))
        
        return {
            "greeting_used": bool(parsed.get("greeting_used", False)),
            "verification_done": bool(parsed.get("verification_done", False)),
            "refund_policy_explained": bool(parsed.get("refund_policy_explained", False)),
            "polite_closing": bool(parsed.get("polite_closing", False))
        }
    except Exception as e:
        logging.error(f"SOP Compliance error: {e}")
        return {"greeting_used": False, "verification_done": False, "refund_policy_explained": False, "polite_closing": False}
