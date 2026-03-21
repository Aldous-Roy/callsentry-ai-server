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
 "call_category": "<choose exactly one: returns, billing, technical_support, order_tracking, product_inquiry, sales, account_management, other>",
 "root_cause": "<the core underlying problem, e.g., wrong_product_size, late_delivery>",
 "customer_sentiment": "<choose exactly one: happy, neutral, frustrated>",
 "emotion_timeline": [
    {{"stage": "start", "emotion": "<emotion>"}},
    {{"stage": "middle", "emotion": "<emotion>"}},
    {{"stage": "end", "emotion": "<emotion>"}}
 ],
 "issue_type": "<the main issue discussed>",
 "resolution_status": "<choose exactly one: resolved, pending, escalated>",
 "call_risk": "<choose exactly one: low, medium, high, critical>",
 "customer_intent": "<choose exactly one: purchase, support, complaint, inquiry, cancellation, other>",
 "conversation_stage_detected": "<choose exactly one: greeting, discovery, resolution, closing, escalated>",
 "key_events": [
    "<string identifying a key action, e.g. case_escalated, refund_policy_explained>"
 ],
 "agent_performance": {{
    "call_quality_score": <float between 1.0 and 10.0 representing aggregate call grade>,
    "empathy_score": <float between 1.0 and 10.0>,
    "communication_score": <float between 1.0 and 10.0>,
    "problem_solving_score": <float between 1.0 and 10.0>,
    "feedback_summary": "<short written feedback on agent performance>",
    "agent_recommendations": [
        "<actionable step identifying exactly how the agent can improve next time, e.g. 'Verify customer identity earlier'>"
    ]
 }}
}}

Conversation:
{json.dumps(conversation_json)}
"""
    try:
        response = requests.post(
            OLLAMA_URL,
            json={"model": MODEL_NAME, "prompt": prompt, "format": "json", "stream": False},
            timeout=80
        )
        response.raise_for_status()
        parsed = json.loads(response.json().get("response", "{}"))
        perf = parsed.get("agent_performance", {})
        
        def clean_enum(val, default="unknown"):
            return str(val).lower().replace("choose exactly one: ", "").strip() if val else default
            
        return {
            "summary": parsed.get("summary", "Analysis failed"),
            "call_category": clean_enum(parsed.get("call_category", "other")),
            "root_cause": parsed.get("root_cause", "unknown"),
            "customer_sentiment": clean_enum(parsed.get("customer_sentiment", "unknown")),
            "emotion_timeline": parsed.get("emotion_timeline", []),
            "issue_type": parsed.get("issue_type", "unknown"),
            "resolution_status": clean_enum(parsed.get("resolution_status", "unknown")),
            "call_risk": clean_enum(parsed.get("call_risk", "unknown")),
            "customer_intent": clean_enum(parsed.get("customer_intent", "unknown")),
            "conversation_stage_detected": clean_enum(parsed.get("conversation_stage_detected", "unknown")),
            "key_events": parsed.get("key_events", []),
            "agent_performance": {
                "call_quality_score": float(perf.get("call_quality_score", 0.0)),
                "empathy_score": float(perf.get("empathy_score", 0.0)),
                "communication_score": float(perf.get("communication_score", 0.0)),
                "problem_solving_score": float(perf.get("problem_solving_score", 0.0)),
                "feedback_summary": str(perf.get("feedback_summary", "N/A")),
                "agent_recommendations": perf.get("agent_recommendations", [])
            }
        }
    except Exception as e:
        logging.error(f"NLP analysis error: {e}")
        return {
            "summary": "Error analyzing call",
            "call_category": "error", "root_cause": "error", "emotion_timeline": [],
            "customer_sentiment": "error", "issue_type": "error", "resolution_status": "error",
            "call_risk": "error", "customer_intent": "error", "conversation_stage_detected": "error", "key_events": [],
            "agent_performance": {"call_quality_score":0.0, "empathy_score":0.0, "communication_score":0.0, "problem_solving_score":0.0, "feedback_summary":"Error"}
        }
