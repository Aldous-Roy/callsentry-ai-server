import tempfile
import os
import asyncio
from fastapi import APIRouter, File, UploadFile
from app.services.transcription import transcribe_audio
from app.services.diarization import process_diarization
from app.services.role_classifier import identify_roles_and_merge
from app.services.conversation_builder import build_conversation
from app.services.metrics import calculate_metrics

# Decoupled Analytical Services
from app.services.analysis_service import analyze_transcript
from app.services.compliance_service import check_compliance
from app.services.payment_service import detect_payment
from app.services.security_service import detect_security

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
        # Step 1: Transcribe the raw audio using Faster-Whisper
        words, raw_text = await asyncio.to_thread(transcribe_audio, temp_path)
        
        # Step 2: Run Resemblyzer to split the audio into distinct speaker clusters
        clustered_segments = await asyncio.to_thread(process_diarization, temp_path, words)
        
        # Step 3: Use the LLM to figure out who is the agent and who is the customer
        final_turns = await asyncio.to_thread(identify_roles_and_merge, clustered_segments)
        
        # Step 4: Stitch the turns together into a clean, readable conversation
        conversation = await asyncio.to_thread(build_conversation, final_turns)
        
        # Step 5: Quickly calculate timing metrics like talk ratios and interruptions
        last_end = conversation[-1]["end"] if conversation else 0.0
        metrics = await asyncio.to_thread(calculate_metrics, conversation, last_end)

        # Step 6: Fire off all the heavy AI analysis tasks in parallel so we don't block the server
        analysis, compliance, payment, security = await asyncio.gather(
            asyncio.to_thread(analyze_transcript, conversation),
            asyncio.to_thread(check_compliance, conversation),
            asyncio.to_thread(detect_payment, conversation),
            asyncio.to_thread(detect_security, conversation)
        )
        
        # Step 7: Bundle everything up into our 5 core enterprise data pillars
        return {
            "raw_transcription": raw_text,
            "customer_experience": {
                "summary": analysis["summary"],
                "call_category": analysis["call_category"],
                "root_cause": analysis["root_cause"],
                "customer_sentiment": analysis["customer_sentiment"],
                "emotion_timeline": analysis["emotion_timeline"],
                "issue_type": analysis["issue_type"],
                "resolution_status": analysis["resolution_status"]
            },
            "agent_performance": analysis["agent_performance"],
            "operational_insights": {
                "call_duration": metrics["call_duration"],
                "agent_talk_ratio": metrics["agent_talk_ratio"],
                "customer_talk_ratio": metrics["customer_talk_ratio"],
                "interruptions": metrics["interruptions"],
                "call_risk": analysis["call_risk"],
                "conversation_stage_detected": analysis["conversation_stage_detected"],
                "key_events": analysis["key_events"]
            },
            "compliance_monitoring": {
                "greeting_used": compliance["greeting_used"],
                "verification_done": compliance["verification_done"],
                "refund_policy_explained": compliance["refund_policy_explained"],
                "polite_closing": compliance["polite_closing"],
                "payment_method_detected": payment["payment_method_detected"],
                "refund_requested": payment["refund_requested"],
                "refund_status": payment["refund_status"]
            },
            "security_checks": security
        }
    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)