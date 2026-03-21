import numpy as np
from resemblyzer import VoiceEncoder, preprocess_wav
from sklearn.cluster import KMeans
from pathlib import Path

# Load locally (PyTorch model built-in)
encoder = VoiceEncoder("cpu")

def process_diarization(audio_path, words):
    """
    Slices the audio file into a 1.0s sliding window, computes embeddings, 
    clusters them into 2 unique speakers, and aligns each whispered word 
    to the nearest speaker frame timeline.
    """
    if not words:
        return []

    wav = preprocess_wav(Path(audio_path))
    sr = 16000
    
    window_sec = 1.0
    step_sec = 0.5
    
    window_samp = int(window_sec * sr)
    step_samp = int(step_sec * sr)
    
    embeddings = []
    times = []
    
    for start_samp in range(0, max(1, len(wav) - window_samp + 1), step_samp):
        slice_wav = wav[start_samp:start_samp + window_samp]
        if len(slice_wav) < sr * 0.2:
            continue
            
        try:
            embed = encoder.embed_utterance(slice_wav)
            embeddings.append(embed)
            times.append(start_samp / sr + window_sec / 2.0)
        except Exception:
            pass
            
    if not embeddings:
        return [{"start": w.start, "end": w.end, "text": getattr(w, "word", getattr(w, "text", "")).strip(), "speaker": "SPEAKER_0"} for w in words]
        
    embeddings_np = np.array(embeddings)
    times_np = np.array(times)
    
    n_clusters = 2 if len(embeddings_np) >= 2 else 1
    kmeans = KMeans(n_clusters=n_clusters, random_state=42)
    labels = kmeans.fit_predict(embeddings_np)
    
    aligned_segments = []
    current_speaker = None
    curr_segment = {"start": 0, "end": 0, "text": "", "speaker": ""}
    
    for w in words:
        # Extract properties dynamically
        w_start = w.start
        w_end = w.end
        w_text = w.word
        
        midpoint = w_start + (w_end - w_start) / 2.0
        
        # Find nearest time frame in sliding window
        idx = (np.abs(times_np - midpoint)).argmin()
        speaker_id = labels[idx]
        spk = f"SPEAKER_{speaker_id}"
        
        if spk == current_speaker:
            curr_segment["text"] += w_text
            curr_segment["end"] = w_end
        else:
            if current_speaker is not None:
                aligned_segments.append(curr_segment)
            current_speaker = spk
            curr_segment = {
                "start": w_start,
                "end": w_end,
                "text": w_text.lstrip(),
                "speaker": spk
            }
            
    if current_speaker is not None:
        aligned_segments.append(curr_segment)
        
    return aligned_segments
