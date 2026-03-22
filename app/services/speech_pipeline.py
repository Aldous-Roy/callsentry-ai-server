import re
from faster_whisper import WhisperModel

MODEL_SIZE = "base"
print(f"Loading faster-whisper model '{MODEL_SIZE}' for speech_pipeline...")
whisper_model = WhisperModel(MODEL_SIZE, device="auto", compute_type="int8")

def remove_timestamps(text: str) -> str:
    """Removes timestamps like [0.00 - 5.20]"""
    return re.sub(r"\[\d+\.\d+\s*-\s*\d+\.\d+\]\s*", "", text).strip()

def run_speech_pipeline(file_path: str):
    """
    Transcribes audio using faster-whisper forced to Hindi to capture Hinglish well.
    Returns the raw string and a list of word dictionaries with timestamps.
    """
    segments, info = whisper_model.transcribe(
        file_path,
        beam_size=5,
        word_timestamps=True,
        language="hi"
    )
    
    words_data = []
    transcription = []
    
    for segment in segments:
        transcription.append(segment.text.strip())
        if segment.words:
            for w in segment.words:
                words_data.append({
                    "start": w.start,
                    "end": w.end,
                    "word": w.word.strip()
                })
        else:
            # Fallback if words are missing
            words_data.append({
                "start": segment.start,
                "end": segment.end,
                "word": segment.text.strip()
            })
            
    raw_text = " ".join(transcription).strip()
    return raw_text, words_data
