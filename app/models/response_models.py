from pydantic import BaseModel
from typing import List

class ConversationTurn(BaseModel):
    speaker: str
    text: str

class FormattedTranscription(BaseModel):
    conversation: List[ConversationTurn]

class EmotionPoint(BaseModel):
    stage: str
    emotion: str

class CustomerExperience(BaseModel):
    summary: str
    call_category: str
    root_cause: str
    customer_sentiment: str
    emotion_timeline: List[EmotionPoint]
    issue_type: str
    resolution_status: str

class AgentPerformance(BaseModel):
    call_quality_score: float
    empathy_score: float
    communication_score: float
    problem_solving_score: float
    feedback_summary: str
    agent_recommendations: List[str]

class OperationalInsights(BaseModel):
    call_duration: str
    agent_talk_ratio: int
    customer_talk_ratio: int
    interruptions: int
    call_risk: str
    conversation_stage_detected: str
    key_events: List[str]

class ComplianceMonitoring(BaseModel):
    greeting_used: bool
    verification_done: bool
    refund_policy_explained: bool
    polite_closing: bool
    payment_method_detected: str
    refund_requested: bool
    refund_status: str

class SecurityChecks(BaseModel):
    pii_leakage_detected: bool
    pii_detected: List[str]
    fraud_suspicion: bool
    authentication_verified: bool
    security_notes: str

class UploadResponse(BaseModel):
    raw_transcription: str
    customer_experience: CustomerExperience
    agent_performance: AgentPerformance
    operational_insights: OperationalInsights
    compliance_monitoring: ComplianceMonitoring
    security_checks: SecurityChecks
