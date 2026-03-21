import tempfile
import os
from faster_whisper import WhisperModel

# --------------------------------------------------
# Load Faster-Whisper model once at server startup
# --------------------------------------------------
print("Loading Faster-Whisper model...")
model = WhisperModel(
    "base",
    device="cpu",
    compute_type="int8"
)
print("Faster-Whisper model loaded!")

def transcribe_audio(file_path: str):
    """
    Transcribes audio file and returns segments and raw text.
    """
    segments_generator, info = model.transcribe(
        file_path,
        beam_size=1,
        vad_filter=True,
        word_timestamps=True
    )
    
    words = []
    raw_texts = []
    for segment in segments_generator:
        raw_texts.append(segment.text.strip())
        for word in getattr(segment, "words", []):
            words.append(word)
            
    raw_text = " ".join(raw_texts)
    
    return words, raw_text