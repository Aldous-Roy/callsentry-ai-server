from fastapi import FastAPI
from app.routes import upload
app = FastAPI()

app.include_router(upload.router, prefix="/api")

@app.get("/")
def read_root():
    return {"message": "CallSentry AI backend running"}