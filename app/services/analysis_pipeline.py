import json
from app.services.ollama_client import call_ollama_chat

def run_analysis_pipeline(conversation: list, call_duration: float):
    """
    Call 2: One-shot LLM call for analytics. 
    It normalizes the transcript (Hinglish/Tanglish handling) simultaneously to remain within the 2-call limit.
    """
    conv_text = "\n".join([f"{c['speaker']}: {c['text']}" for c in conversation])
    
    prompt = f"""
You are an expert call center transcript processor and analytics engine.

The transcript below comes from a customer support call.

Important:
The audio may contain:
- English
- Hinglish (Hindi + English mixed)
- Tanglish (Tamil + English mixed)

Automatic speech recognition may produce phonetic spelling errors.

Your job is to CLEAN the transcript, NOT translate it.

Rules for cleaning:
1. Do NOT translate English sentences into Hindi or Tamil.
2. Keep the original language spoken by the speaker.
3. Fix only spelling and grammar errors.
4. Keep names, product names, numbers, and addresses unchanged.
5. Preserve speaker labels exactly (Agent / Customer).

Examples:

Input:
Agent: Mane apki madad karsak tahoon

Output:
Agent: Main aapki madad kar sakta hoon


Input:
Agent: Did you receive mail-air from us

Output:
Agent: Did you receive mail from us


Now analyze the conversation and produce analytics.

Conversation:
{conv_text}

Return JSON with EXACTLY this structure:

{{
 "clean_transcription": "Agent: ... \\nCustomer: ...",

 "customer_experience": {{
  "summary": "Brief summary",
  "customer_sentiment": "Positive/Neutral/Negative",
  "call_category": "Support/Sales/Billing etc",
  "issue_type": "Specific issue",
  "resolution_status": "Resolved/Unresolved/Escalated"
 }},

 "agent_performance": {{
  "call_quality_score": 85,
  "empathy_score": 90,
  "communication_score": 80,
  "problem_solving_score": 85
 }},

 "operational_insights": {{
  "call_duration": "{call_duration}s",
  "agent_talk_ratio": 0.55,
  "customer_talk_ratio": 0.45,
  "interruptions": 2
 }},

 "compliance_monitoring": {{
  "greeting_used": true,
  "verification_done": true,
  "refund_policy_explained": false,
  "polite_closing": true
 }},

 "payment_analytics": {{
  "payment_method_detected": "UPI/Credit Card/None",
  "refund_requested": false,
  "refund_status": "None"
 }}
}}
"""
    messages = [{"role": "user", "content": prompt}]
    response = call_ollama_chat(messages, json_format=True)
    
    return response
