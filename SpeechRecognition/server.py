# server.py
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import shutil
import os
from pathlib import Path
import re
import speech_recognition as sr

app = FastAPI(title="HMM Speech-to-Text Backend (PocketSphinx)")

# Allow cross-origin requests from your frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Dev only, allow all
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

UPLOAD_DIR = Path("uploads")
UPLOAD_DIR.mkdir(exist_ok=True, parents=True)

def remove_stutter(text: str) -> str:
    """
    Remove stutter patterns, repeated letters/words, and filler words.
    """
    text = text.lower()
    # Remove repeated starting letters in words: "c-c-can" -> "can"
    text = re.sub(r'\b(\w)-\1-(\w+)', r'\1\2', text)
    # Remove filler words like "uh", "um", "ah", "er", "mm"
    text = re.sub(r'\b(uh|um|ah|er|mm)\b', '', text)
    # Remove repeated words: "I I want" -> "I want"
    text = re.sub(r'\b(\w+)\s+\1\b', r'\1', text)
    # Remove extra spaces
    text = re.sub(r'\s+', ' ', text).strip()
    return text

@app.post("/transcribe/")
async def transcribe(file: UploadFile = File(...)):
    file_path = UPLOAD_DIR / (file.filename or "upload.wav")
    try:
        # Save uploaded audio file
        with open(file_path, "wb") as f:
            shutil.copyfileobj(file.file, f)

        # Use PocketSphinx (HMM) for speech recognition
        recognizer = sr.Recognizer()
        with sr.AudioFile(str(file_path)) as source:
            audio = recognizer.record(source)

        try:
            transcription = recognizer.recognize_sphinx(audio)
        except sr.UnknownValueError:
            transcription = ""
        except sr.RequestError as e:
            transcription = f"Recognizer error: {e}"

        # Remove stutter/fillers
        cleaned_transcription = remove_stutter(transcription)

        return JSONResponse({"transcript": transcription, "cleaned_transcription": cleaned_transcription})

    finally:
        # Delete uploaded file to save space
        if file_path.exists():
            os.remove(file_path)

@app.get("/test/")
async def test_connection():
    return {"status": "ok", "engine": "PocketSphinx (HMM)"}

@app.get("/health")
async def health():
    return {"status": "ok"}
