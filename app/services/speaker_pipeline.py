import json
from pyannote.audio import Pipeline
from app.services.ollama_client import call_ollama_chat

try:
    diarization_pipeline = Pipeline.from_pretrained(
        "pyannote/speaker-diarization-3.1"
    )
except Exception as e:
    print(f"Warning: Could not load pyannote pipeline from HF (needs token?). Error: {e}")
    diarization_pipeline = None

def get_diarization(audio_path: str):
    if not diarization_pipeline:
        print("Fallback diarization used (pipeline not loaded).")
        return [{"start": 0.0, "end": 9999.0, "speaker": "SPEAKER_0"}]
        
    diarization = diarization_pipeline(audio_path)
    segments = []
    for turn, _, speaker in diarization.itertracks(yield_label=True):
        segments.append({
            "start": turn.start,
            "end": turn.end,
            "speaker": speaker
        })
    return segments

def align_speakers(words: list, dia_segments: list):
    """Aligns whisper words to Pyannote segments."""
    conversation = []
    current_speaker = None
    current_segment = {"speaker": "", "text": "", "start": 0.0, "end": 0.0}
    
    for w in words:
        midpoint = w["start"] + (w["end"] - w["start"]) / 2.0
        speaker = "SPEAKER_0" # default
        
        # Find nearest Pyannote segment capturing this midpoint
        for s in dia_segments:
            if s["start"] <= midpoint <= s["end"]:
                speaker = s["speaker"]
                break
                
        if speaker == current_speaker:
            current_segment["text"] += " " + w["word"]
            current_segment["end"] = w["end"]
        else:
            if current_speaker is not None:
                current_segment["text"] = current_segment["text"].strip()
                conversation.append(current_segment)
            current_speaker = speaker
            current_segment = {
                "speaker": speaker,
                "text": w["word"],
                "start": w["start"],
                "end": w["end"]
            }
            
    if current_speaker is not None:
         current_segment["text"] = current_segment["text"].strip()
         conversation.append(current_segment)
         
    return conversation

def identify_agent_speaker(conversation: list) -> str:
    """Call 1: Identifies which cluster is the Agent."""
    
    # Take first 10 segments to avoid sending whole transcript to save tokens
    sample_conv = conversation[:10]
    conv_text = "\n".join([f"{c['speaker']}: {c['text']}" for c in sample_conv])
    
    prompt = f"""
Analyze this call center conversation sample and identify which speaker (SPEAKER_0 or SPEAKER_1) is the Agent.
The Agent typically greets the customer, asks for order numbers, apologizes, or explains policies.

Conversation sample:
{conv_text}

Return a valid JSON object matching exactly this structure:
{{
 "agent_speaker": "SPEAKER_0"
}}
"""
    messages = [{"role": "user", "content": prompt}]
    response = call_ollama_chat(messages, json_format=True)
    
    agent_speaker = response.get("agent_speaker", "SPEAKER_0")
    if agent_speaker not in ["SPEAKER_0", "SPEAKER_1"]:
        agent_speaker = "SPEAKER_0" # fallback
        
    return agent_speaker

def run_speaker_pipeline(audio_path: str, words: list):
    dia_segments = get_diarization(audio_path)
    conversation = align_speakers(words, dia_segments)
    
    agent_id = identify_agent_speaker(conversation)
    
    # Assign actual labels
    for c in conversation:
        if c["speaker"] == agent_id:
            c["speaker"] = "Agent"
        else:
            c["speaker"] = "Customer"
            
    return conversation
