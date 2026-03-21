from pydantic import BaseModel
from typing import List

class ConversationTurn(BaseModel):
    speaker: str
    text: str

class FormattedTranscription(BaseModel):
    conversation: List[ConversationTurn]

class CallAnalysis(BaseModel):
    summary: str
    customer_sentiment: str
    issue_type: str
    resolution_status: str
    agent_score: float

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
