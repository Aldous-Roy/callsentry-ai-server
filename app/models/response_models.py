from pydantic import BaseModel
from typing import List, Dict, Any, Optional

class CustomerExperience(BaseModel):
    summary: str
    customer_sentiment: str
    call_category: str
    issue_type: str
    root_cause: str
    resolution_status: str
    customer_intent: str
    call_risk: str
    emotion_timeline: List[str]

class AgentPerformance(BaseModel):
    call_quality_score: int
    empathy_score: int
    communication_score: int
    problem_solving_score: int
    feedback_summary: str
    live_coaching: List[str]

class OperationalInsights(BaseModel):
    call_duration: float
    agent_talk_ratio: float
    customer_talk_ratio: float
    interruptions: int
    key_events: List[str]
    conversation_stage_detected: List[str]

class ComplianceMonitoring(BaseModel):
    greeting_used: bool
    verification_done: bool
    refund_policy_explained: bool
    polite_closing: bool

class PaymentAnalytics(BaseModel):
    payment_method_detected: str
    refund_requested: bool
    refund_status: str

class SecurityChecks(BaseModel):
    pii_leakage: List[str]
    fraud_suspicion: bool
    authentication_verified: bool

class UploadResponse(BaseModel):
    raw_transcription: str
    clean_transcription: str
    analysis: Dict[str, Any]
