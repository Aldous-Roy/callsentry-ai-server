from fastapi import APIRouter, File, UploadFile
import tempfile
import os
import whisper

router = APIRouter()

# Load the whisper model globally so it's only loaded once on startup
print("Loading Whisper model (this might take a moment)...")
model = whisper.load_model("base")
print("Whisper model loaded!")

@router.get("/health")
def health_check():
    return {"status": "API running"}

@router.post("/upload-audio")
async def upload_audio(file: UploadFile = File(...)):
    # 1. Check if it's an audio file by looking at the content_type
    if not file.content_type.startswith("audio/"):
        return {"error": "Please upload a valid audio file!"}

    # 2. Read the file into memory to check its size
    file_bytes = await file.read()
    file_size_kb = len(file_bytes) / 1024
    
    # 3. Create a temporary file to save the uploaded audio for Whisper
    temp_fd, temp_path = tempfile.mkstemp(suffix=".wav")
    try:
        # Write the uploaded bytes to the temp file
        with os.fdopen(temp_fd, "wb") as f:
            f.write(file_bytes)
        
        # Transcribe using Whisper
        result = model.transcribe(temp_path)
        transcription_text = result["text"]
    finally:
        # Clean up the temporary file
        if os.path.exists(temp_path):
            os.remove(temp_path)
            
    return {
        "filename": file.filename, 
        "content_type": file.content_type,
        "size_kb": f"{file_size_kb:.2f} KB",
        "transcription": transcription_text,
        "message": "Audio uploaded and transcribed successfully!"
    }