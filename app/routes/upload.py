import tempfile
from fastapi import APIRouter, File, UploadFile
from app.services.transcription import transcribe_audio
from app.services.diarization import process_diarization
from app.services.role_classifier import identify_roles_and_merge
from app.services.conversation_builder import build_conversation
from app.services.call_analysis import analyze_call
from app.services.metrics import calculate_metrics
from app.models.response_models import UploadResponse

router = APIRouter()

@router.post("/upload-audio", response_model=UploadResponse)
async def upload_audio(file: UploadFile = File(...)):
    if not file.content_type.startswith("audio/"):
        return {"error": "Please upload a valid audio file!"}

    file_bytes = await file.read()
    
    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as temp_file:
        temp_file.write(file_bytes)
        temp_path = temp_file.name
        
    try:
        # 1. Transcribe
        segments, raw_text = transcribe_audio(temp_path)
        
        # 2. Resemblyzer Diarization
        clustered_segments = process_diarization(temp_path, segments)
        
        # 3. LLM Role Tagging
        final_turns = identify_roles_and_merge(clustered_segments)
        
        # 4. Final Conversation Build
        conversation = build_conversation(final_turns)
        
        # 7. Call Analysis via Ollama
        analysis = analyze_call(conversation)
        
        # 8. Calculate Metrics
        last_end = conversation[-1]["end"] if conversation else 0.0
        metrics = calculate_metrics(conversation, last_end)
        
        # 9. Build response
        return {
            "raw_transcription": raw_text,
            "analysis": {
                "summary": analysis["summary"],
                "customer_sentiment": analysis["customer_sentiment"],
                "issue_type": analysis["issue_type"],
                "resolution_status": analysis["resolution_status"],
                "agent_score": analysis["agent_score"]
            },
            "metrics": metrics,
            "sop_compliance": analysis.get("sop_compliance", {
                "greeting_used": False,
                "verification_done": False,
                "refund_policy_explained": False,
                "polite_closing": False
            }),
            "payment_analytics": analysis.get("payment_analytics", {
                "payment_method_detected": "none",
                "refund_requested": False,
                "refund_status": "n/a"
            })
        }
    finally:
        import os
        if os.path.exists(temp_path):
            os.remove(temp_path)