from pydantic import BaseModel
from typing import List

class ConversationTurn(BaseModel):
    speaker: str
    text: str

class FormattedTranscription(BaseModel):
    conversation: List[ConversationTurn]

class AgentPerformance(BaseModel):
    empathy_score: float
    communication_score: float
    problem_solving_score: float
    feedback_summary: str

class CallAnalysis(BaseModel):
    summary: str
    customer_sentiment: str
    issue_type: str
    resolution_status: str
    call_risk: str
    customer_intent: str
    conversation_stage_detected: str
    agent_performance: AgentPerformance

class CallMetrics(BaseModel):
    call_duration: str
    agent_talk_ratio: int
    customer_talk_ratio: int
    interruptions: int

class SopCompliance(BaseModel):
    greeting_used: bool
    verification_done: bool
    refund_policy_explained: bool
    polite_closing: bool

class PaymentAnalytics(BaseModel):
    payment_method_detected: str
    refund_requested: bool
    refund_status: str

class UploadResponse(BaseModel):
    raw_transcription: str
    analysis: CallAnalysis
    metrics: CallMetrics
    sop_compliance: SopCompliance
    payment_analytics: PaymentAnalytics
