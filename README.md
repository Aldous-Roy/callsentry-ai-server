# CallSentry AI Backend  🎙️🔍🛡️

A fully local, zero-cloud API dependency backend for processing, diarizing, and analyzing call center audio.  
Built on **FastAPI**, **Faster-Whisper** (Speech-to-Text), **Resemblyzer** (Speech Diarization / Voice Cloning framework), and **Ollama (llama3.2)**, this system ensures absolute privacy by keeping all audio and analytical inferences strictly offline.

---

## 🚀 Core Features

- **Blazing Fast Word-Level Transcriptions:** Powered by `Faster-Whisper` running on CPU leveraging int8 quantization for high throughput per-word timestamps.
- **Native Voice Diarization (No Tokens):** Employs `Resemblyzer` to calculate 256-D d-vectors and cluster voice profiles natively over sliding windows, bypassing all HuggingFace / cloud gated models.
- **Microservices Architecture:** Monolith API shards requests into specialized single-responsibility services asynchronously for rapid parallel execution:
  - `Transcription Service`
  - `NLP Analysis Service`
  - `SOP Compliance Service`
  - `Payment & Financial Service`
  - `Performance Metrics Service`
- **Advanced LLM Native Analytics via Ollama:**
  - Call Summaries & Resolution Status (pending, escalated, resolved)
  - Issue Identification & Intent Detection (complaint, support, cancellation, etc.)
  - Call Risk & Conversation Stage detection
  - Agent Scoring matrices (empathy, communication, problem solving)
  - Strict Binary Rule Compliance tracking
  - Payment method & Refund flagging

---

## 📁 Architecture & Structure

```text
callsentry-ai-server/
│
├── app/
│   ├── main.py                     # Entry point (Uvicorn)
│   ├── routes/
│   │   └── upload.py               # Main pipeline orchestration router
│   ├── services/
│   │   ├── transcription.py        # Faster-Whisper wrapper
│   │   ├── diarization.py          # Resemblyzer sliding window extraction & KMeans
│   │   ├── role_classifier.py      # Identifies the Agent/Customer based on clustered sequence
│   │   ├── conversation_builder.py # Merges split timestamps back into readable script
│   │   ├── metrics.py              # Math engine for turn delays and ratio timings
│   │   ├── analysis_service.py     # NLP LLM microservice
│   │   ├── compliance_service.py   # Rule adherence LLM microservice
│   │   └── payment_service.py      # Financial string logic LLM microservice
│   └── models/
│       └── response_models.py      # Strict Pydantic JSON enforcement types
```

---

## 🛠️ Requirements & Installation

1. Prepare your local Python environment (3.11+ recommended).
2. Install standard Python dependencies:
   ```bash
   pip install fastapi uvicorn faster_whisper resemblyzer scikit-learn numpy requests
   ```
3. Install and run [Ollama](https://ollama.com) on your machine. Ensure it triggers locally safely `http://localhost:11434`.
4. Pull the `llama3.2` model locally via terminal:
   ```bash
   ollama pull llama3.2
   ```

---

## 🚦 Running the Server

Trigger standard `uvicorn` hot-reload binding to `main:app`!

```bash
uvicorn app.main:app --reload --port 8000
```
*(The first startup will auto-download Faster-Whisper 'base' int8 weights and Resemblyzer PyTorch embedding binaries securely into your local cache).*

---

## 📡 API Usage

### `POST /upload-audio`

**Payload:** `multipart/form-data` with an audio file tied to the key `file`.

**Request:**
```bash
curl -X POST "http://localhost:8000/upload-audio" \
  -H "accept: application/json" \
  -H "Content-Type: multipart/form-data" \
  -F "file=@/path/to/my_recording.wav"
```

**JSON Blueprint Response:**
```json
{
  "raw_transcription": "Thank you for calling Nissan. My name is Lauren. How can I help you? ...",
  "analysis": {
    "summary": "Customer inquiring about map updates...",
    "customer_sentiment": "neutral",
    "issue_type": "Navigation Update",
    "resolution_status": "resolved",
    "call_risk": "low",
    "customer_intent": "inquiry",
    "conversation_stage_detected": "closing",
    "agent_performance": {
      "empathy_score": 8.5,
      "communication_score": 9.0,
      "problem_solving_score": 9.0,
      "feedback_summary": "Agent handled inquiry directly and cheerfully."
    }
  },
  "metrics": {
    "call_duration": "4m 12s",
    "agent_talk_ratio": 34,
    "customer_talk_ratio": 66,
    "interruptions": 2
  },
  "sop_compliance": {
    "greeting_used": true,
    "verification_done": true,
    "refund_policy_explained": false,
    "polite_closing": true
  },
  "payment_analytics": {
    "payment_method_detected": "none",
    "refund_requested": false,
    "refund_status": "n/a"
  }
}
```

---

## 🤝 Next Steps

- Expand LLM pipelines to hook into PostgreSQL or Pinecone for real-time history RAG implementations.
- Explore WhisperX for dedicated word-by-word parallelized timestamp chunking if audio sizing scales tremendously. Currently utilizing raw pyannote-lite Resemblyzer logic optimally aligned with Whisper default segmentations map. 
