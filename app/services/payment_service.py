import requests
import json
import logging

OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL_NAME = "llama3.2"

def detect_payment(conversation_json):
    """
    Analyzes the conversation strictly for payment and refund events.
    """
    prompt = f"""
Analyze the following call center conversation purely to detect financial metadata.

Return ONLY valid JSON with exactly these keys:
{{
 "payment_method_detected": "<e.g., card, wire, none>",
 "refund_requested": <true/false>,
 "refund_status": "<pending, processed, denied, n/a>"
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
            "payment_method_detected": str(parsed.get("payment_method_detected", "none")),
            "refund_requested": bool(parsed.get("refund_requested", False)),
            "refund_status": str(parsed.get("refund_status", "n/a"))
        }
    except Exception as e:
        logging.error(f"Payment analysis error: {e}")
        return {"payment_method_detected": "none", "refund_requested": False, "refund_status": "n/a"}
