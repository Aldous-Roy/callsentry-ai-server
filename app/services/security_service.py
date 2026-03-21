import requests
import json
import logging

OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL_NAME = "llama3.2"

def detect_security(conversation_json):
    """
    Analyzes the conversation strictly for security flaws, fraud, and PII leakage.
    """
    prompt = f"""
Analyze the following call center conversation purely to detect security risks.

Return ONLY valid JSON with exactly these keys:
{{
 "pii_leakage_detected": <true/false>,
 "pii_detected": [
    "<string identifying PII type leaked, e.g. email, phone, credit_card, address>"
 ],
 "fraud_suspicion": <true/false>,
 "authentication_verified": <true/false>,
 "security_notes": "<short string summarizing security status>"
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
            "pii_leakage_detected": bool(parsed.get("pii_leakage_detected", False)),
            "pii_detected": parsed.get("pii_detected", []),
            "fraud_suspicion": bool(parsed.get("fraud_suspicion", False)),
            "authentication_verified": bool(parsed.get("authentication_verified", False)),
            "security_notes": str(parsed.get("security_notes", "No notes"))
        }
    except Exception as e:
        logging.error(f"Security analysis error: {e}")
        return {"pii_leakage_detected": False, "pii_detected": [], "fraud_suspicion": False, "authentication_verified": False, "security_notes": "Error processing"}
    