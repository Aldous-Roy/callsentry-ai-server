import requests
import json
import logging

OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL_NAME = "llama3.2"

def classify_role(turn_text, is_first_turn=False):
    """
    Determine if speaker is Agent or Customer.
    First turn is ALWAYS Agent.
    """
    if is_first_turn:
        return "Agent"
        
    prompt = f"""
You are analyzing a customer support call.

The first speaker is always the Agent.

Determine if the following text was spoken by the Agent or the Customer.

Return ONLY valid JSON with exactly this structure:
{{
 "speaker": "<choose exactly one: Agent or Customer>"
}}

Text:
{turn_text}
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
            timeout=30
        )
        response.raise_for_status()
        data = response.json()
        parsed = json.loads(data.get("response", "{}"))
        speaker = parsed.get("speaker", "Unknown")
        if speaker not in ("Agent", "Customer"):
            speaker = "Unknown"
        return speaker
    except Exception as e:
        logging.error(f"Error classifying speaker: {e}")
        return "Unknown"

def identify_roles_and_merge(clustered_segments):
    """
    Determines if SPEAKER_0 or SPEAKER_1 is the Agent using the LLM logic once, 
    and cascades the classification map to all clustered timestamps natively.
    """
    if not clustered_segments:
        return []
        
    first_speaker_id = clustered_segments[0]["speaker"]
    
    # Bundle the first few lines uttered by the primary speaker to parse the greeting context natively
    first_few_texts = " ".join([seg["text"] for seg in clustered_segments if seg["speaker"] == first_speaker_id][:3])
    
    # Classify the primary context block using Ollama
    first_role = classify_role(first_few_texts, is_first_turn=False)
    
    if first_role == "Agent":
        agent_id = first_speaker_id
    else:
        agent_id = "SPEAKER_0" if first_speaker_id == "SPEAKER_1" else "SPEAKER_1"
        
    roles = {
        agent_id: "Agent",
        "SPEAKER_0" if agent_id == "SPEAKER_1" else "SPEAKER_1": "Customer"
    }
    
    assigned = []
    for c in clustered_segments:
        assigned.append({
            "start": c["start"],
            "end": c["end"],
            "text": c["text"],
            "speaker": roles.get(c["speaker"], "Unknown")
        })
        
    return assigned
