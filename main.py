import os
import shutil
import sqlite3
import datetime
import gc
from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from faster_whisper import WhisperModel
import requests

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

DB_NAME = "journal.db"

def init_db():
    conn = sqlite3.connect(DB_NAME)
    c = conn.cursor()
    c.execute('''CREATE TABLE IF NOT EXISTS entries
                 (id INTEGER PRIMARY KEY, timestamp TEXT, raw_text TEXT, polished_text TEXT, audio_path TEXT)''')
    conn.commit()
    conn.close()

init_db()

# Optimization
WHISPER_THREADS = 3 
MODEL_SIZE = "medium" 
OLLAMA_MODEL = "llama3.1"
OLLAMA_API_URL = "http://localhost:11434/api/generate"

POLISHING_PROMPT = (
    "You are a personal archivist and technical editor. Your goal is to translate the provided raw Ukrainian text into clear, concise, and natural English, and then polish it for a personal journal. "
    "Rules: 1. Translate the text from Ukrainian to English. 2. Fix grammar and awkward phrasing. 3. Maintain the first-person perspective ('I'). 4. Output ONLY the final polished text."
)

print(f"Loading Whisper Model '{MODEL_SIZE}' on CPU with {WHISPER_THREADS} threads...")
model = WhisperModel(MODEL_SIZE, device="cpu", compute_type="int8", cpu_threads=WHISPER_THREADS)
print("Model loaded! System ready to crunch data.")

# Call to Ollama API to polish text
async def ollama_engine(raw_text: str, system_prompt: str) -> str:
    full_prompt = f"{system_prompt}\n\nRAW INPUT: \"{raw_text}\"\n\nPOLISHED OUTPUT:"
    polished_text = raw_text
    try:
        print(f"Sending to Ollama ({OLLAMA_MODEL})...")
        response = requests.post(
            OLLAMA_API_URL, 
            json={
                "model": OLLAMA_MODEL, 
                "prompt": full_prompt, 
                "stream": False,
                "options": {
                    "temperature": 0.3,
                    "num_ctx": 4096 
                }
            }
        )
        if response.status_code == 200:
            result = response.json().get('response', '').strip()
            polished_text = result
            if result.startswith('"') and result.endswith('"'):
                polished_text = result[1:-1].strip()
            print("Llama polishing complete.")
        else:
            print(f"Ollama API Error: {response.status_code}. Returning raw text.")

    except Exception as e:
        print(f"Ollama connection error: {e}. Returning raw text.")
    return polished_text

# Voice upload endpoint
@app.post("/upload")
async def upload_audio(file: UploadFile = File(...)):
    timestamp_obj = datetime.datetime.now()
    timestamp_str = timestamp_obj.strftime("%Y-%m-%d_%H-%M-%S")
    year = timestamp_obj.strftime("%Y")
    month = timestamp_obj.strftime("%m")
    
    save_dir = f"uploads/{year}/{month}"
    os.makedirs(save_dir, exist_ok=True)
    file_path = f"{save_dir}/{timestamp_str}_{file.filename}"
    
    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    print(f"Processing audio: {file_path}")
    try:
        segments, info = model.transcribe(
            file_path, 
            beam_size=5, 
            task="transcribe",
            language="uk",     
            vad_filter=True
        )
        
        raw_draft_english = " ".join([segment.text for segment in segments]).strip()
        print(f"Whisper Draft (English): {raw_draft_english}")
    except Exception as e:
        print(f"Whisper Error: {e}")
        return {"status": "error", "message": str(e)}

    if not raw_draft_english or len(raw_draft_english) < 2:
        os.remove(file_path)
        return {"status": "error", "message": "No speech detected."}
    gc.collect()

    polished_text = await ollama_engine(raw_draft_english, POLISHING_PROMPT)
    
    conn = sqlite3.connect(DB_NAME)
    c = conn.cursor()
    c.execute("INSERT INTO entries (timestamp, raw_text, polished_text, audio_path) VALUES (?, ?, ?, ?)",
              (datetime.datetime.now().isoformat(), raw_draft_english, polished_text, file_path))
    conn.commit()
    conn.close()

    return {
        "status": "success", 
        "original_lang": info.language,
        "original_draft": raw_draft_english, 
        "polished": polished_text
    }

# Endpoint to get all journal entries
@app.get("/entries")
def get_entries():
    conn = sqlite3.connect(DB_NAME)
    c = conn.cursor()
    c.execute("SELECT * FROM entries ORDER BY timestamp DESC")
    rows = c.fetchall()
    conn.close()
    return [{"id": r[0], "date": r[1], "raw": r[2], "text": r[3]} for r in rows]