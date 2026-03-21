import requests
import json
import logging

OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL_NAME = "llama3.2"

def analyze_call(conversation_json):
    """
    Analyze the full conversation based on provided prompt.
    """
    prompt = f"""
Analyze the following call conversation.

Return ONLY valid JSON with no additional text. Replace the placeholder values with actual analysis.
You must choose EXACTLY ONE option for the sentiment and status fields. Do not return the literal string with pipes.

{{
 "summary": "<brief summary describing the issue>",
 "customer_sentiment": "<choose exactly one: happy, neutral, frustrated>",
 "issue_type": "<the main issue discussed>",
 "resolution_status": "<choose exactly one: resolved, pending, escalated>",
 "agent_score": <float between 1.0 and 10.0 indicating agent performance>,
 "sop_compliance": {{
    "greeting_used": <true/false>,
    "verification_done": <true/false>,
    "refund_policy_explained": <true/false>,
    "polite_closing": <true/false>
 }},
 "payment_analytics": {{
    "payment_method_detected": "<e.g., card, wire, none>",
    "refund_requested": <true/false>,
    "refund_status": "<pending, processed, denied, n/a>"
 }}
}}

Conversation:
{json.dumps(conversation_json)}
"""
    try:
        response = requests.post(
            OLLAMA_URL,
            json={
                "model": MODEL_NAME,
                "prompt": prompt,
                "format": "json",
                "stream": False
            },
            timeout=60
        )
        response.raise_for_status()
        data = response.json()
        
        parsed = json.loads(data.get("response", "{}"))
        sop = parsed.get("sop_compliance", {})
        pay = parsed.get("payment_analytics", {})
        
        return {
            "summary": parsed.get("summary", "Analysis failed"),
            "customer_sentiment": parsed.get("customer_sentiment", "unknown").replace("choose exactly one: ", "").strip(),
            "issue_type": parsed.get("issue_type", "unknown"),
            "resolution_status": parsed.get("resolution_status", "unknown").replace("choose exactly one: ", "").strip(),
            "agent_score": float(parsed.get("agent_score", 0.0)),
            "sop_compliance": {
                "greeting_used": bool(sop.get("greeting_used", False)),
                "verification_done": bool(sop.get("verification_done", False)),
                "refund_policy_explained": bool(sop.get("refund_policy_explained", False)),
                "polite_closing": bool(sop.get("polite_closing", False))
            },
            "payment_analytics": {
                "payment_method_detected": pay.get("payment_method_detected", "none"),
                "refund_requested": bool(pay.get("refund_requested", False)),
                "refund_status": pay.get("refund_status", "n/a")
            }
        }
    except Exception as e:
        logging.error(f"Error analyzing call: {e}")
        return {
            "summary": "Error analyzing call",
            "customer_sentiment": "error",
            "issue_type": "error",
            "resolution_status": "error"
        }
