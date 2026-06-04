import os
import typing
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import google.generativeai as genai

# Load environment variables from .env file
load_dotenv()
# 2. Ambil key dari environment
api_key_saya = os.getenv("GOOGLE_API_KEY")
# 3. Masukkan key tersebut ke konfigurasi Gemini
genai.configure(api_key=api_key_saya)

import importlib.util

# --- IMPORT PDF ---
if importlib.util.find_spec("pypdf") is not None:
    PdfReader = importlib.import_module("pypdf").PdfReader
else:
    class PdfReader:
        def __init__(self, *args, **kwargs):
            raise ImportError("Jalankan: pip install pypdf")

app = FastAPI(title="MIRA - UMITRA AI Assistant")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- KONFIGURASI AI ---
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY")
genai.configure(api_key=GEMINI_API_KEY)

def ekstrak_pdf(nama_file: str) -> str:
    base_dir = os.path.dirname(os.path.abspath(__file__))
    path = os.path.join(base_dir, "data", nama_file)
    if not os.path.exists(path): return ""
    try:
        reader = PdfReader(path)
        return "\n".join([hal.extract_text() for hal in reader.pages if hal.extract_text()])
    except: return ""

DOKUMEN_REFERENSI = ekstrak_pdf("panduan_kampus.pdf")

# Inisialisasi model dengan System Instruction (Cara Stabil)
model = genai.GenerativeModel(
    model_name="gemini-3.5-flash",
    system_instruction=f"Anda adalah MIRA, asisten UMITRA. Gunakan data ini: {DOKUMEN_REFERENSI}"
)

class ChatPayload(BaseModel):
    message: str
    history: typing.List[typing.Dict[str, str]] = []

@app.post("/api/chat")
async def chat_with_mira(payload: ChatPayload):
    try:
        # Format history agar sesuai standar Google Generative AI
        formatted_history = []
        for turn in payload.history:
            formatted_history.append({
                "role": "user" if turn["role"] == "user" else "model",
                "parts": [turn["content"]]
            })
        
        # Mulai chat session
        chat = model.start_chat(history=formatted_history)
        response = chat.send_message(payload.message)
        
        return {"response": response.text}
    except Exception as e:
        print(f"Error: {e}")
        raise HTTPException(status_code=500, detail=str(e))