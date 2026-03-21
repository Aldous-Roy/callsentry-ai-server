import requests
import json
import logging

OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL_NAME = "llama3.2"

def analyze_transcript(conversation_json):
    """
    Analyzes core NLP metadata, intent, risk, and agent performance.
    """
    prompt = f"""
Analyze the following call conversation.

Return ONLY valid JSON. You must choose EXACTLY ONE option for enum fields.

{{
 "summary": "<brief summary describing the issue>",
 "customer_sentiment": "<choose exactly one: happy, neutral, frustrated>",
 "issue_type": "<the main issue discussed>",
 "resolution_status": "<choose exactly one: resolved, pending, escalated>",
 "call_risk": "<choose exactly one: low, medium, high, critical>",
 "customer_intent": "<choose exactly one: purchase, support, complaint, inquiry, cancellation, other>",
 "conversation_stage_detected": "<choose exactly one: greeting, discovery, resolution, closing, escalated>",
 "agent_performance": {{
    "empathy_score": <float between 1.0 and 10.0>,
    "communication_score": <float between 1.0 and 10.0>,
    "problem_solving_score": <float between 1.0 and 10.0>,
    "feedback_summary": "<short written feedback on agent performance>"
 }}
}}

Conversation:
{json.dumps(conversation_json)}
"""
    try:
        response = requests.post(
            OLLAMA_URL,
            json={"model": MODEL_NAME, "prompt": prompt, "format": "json", "stream": False},
            timeout=60
        )
        response.raise_for_status()
        parsed = json.loads(response.json().get("response", "{}"))
        perf = parsed.get("agent_performance", {})
        
        def clean_enum(val, default="unknown"):
            return str(val).lower().replace("choose exactly one: ", "").strip() if val else default
            
        return {
            "summary": parsed.get("summary", "Analysis failed"),
            "customer_sentiment": clean_enum(parsed.get("customer_sentiment", "unknown")),
            "issue_type": parsed.get("issue_type", "unknown"),
            "resolution_status": clean_enum(parsed.get("resolution_status", "unknown")),
            "call_risk": clean_enum(parsed.get("call_risk", "unknown")),
            "customer_intent": clean_enum(parsed.get("customer_intent", "unknown")),
            "conversation_stage_detected": clean_enum(parsed.get("conversation_stage_detected", "unknown")),
            "agent_performance": {
                "empathy_score": float(perf.get("empathy_score", 0.0)),
                "communication_score": float(perf.get("communication_score", 0.0)),
                "problem_solving_score": float(perf.get("problem_solving_score", 0.0)),
                "feedback_summary": str(perf.get("feedback_summary", "N/A"))
            }
        }
    except Exception as e:
        logging.error(f"NLP analysis error: {e}")
        return {
            "summary": "Error analyzing call",
            "customer_sentiment": "error", "issue_type": "error", "resolution_status": "error",
            "call_risk": "error", "customer_intent": "error", "conversation_stage_detected": "error",
            "agent_performance": {"empathy_score":0.0, "communication_score":0.0, "problem_solving_score":0.0, "feedback_summary":"Error"}
        }
