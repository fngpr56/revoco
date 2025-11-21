import os
import shutil
import sqlite3
import datetime
from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from faster_whisper import WhisperModel
import requests

app = FastAPI()

# 1. Allow React to talk to us
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# 2. Setup Database (SQLite)
DB_NAME = "journal.db"
def init_db():
    conn = sqlite3.connect(DB_NAME)
    c = conn.cursor()
    c.execute('''CREATE TABLE IF NOT EXISTS entries
                 (id INTEGER PRIMARY KEY, timestamp TEXT, raw_text TEXT, polished_text TEXT, audio_path TEXT)''')
    conn.commit()
    conn.close()

init_db()

# 3. Load Whisper (Multilingual 'base' model)
# We use "base" instead of "base.en" to support Ukrainian/Russian inputs.
# int8 quantization makes it fast on CPU.
print("Loading Whisper Model 'base'...")
model = WhisperModel("base", device="cpu", compute_type="int8")
print("Model loaded!")

@app.post("/upload")
async def upload_audio(file: UploadFile = File(...)):
    # A. Save Audio File
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    year = datetime.datetime.now().strftime("%Y")
    month = datetime.datetime.now().strftime("%m")
    
    save_dir = f"uploads/{year}/{month}"
    os.makedirs(save_dir, exist_ok=True)
    file_path = f"{save_dir}/{timestamp}_{file.filename}"
    
    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    # B. Transcribe & Translate (Audio -> English Text)
    # task="translate" ensures that even if you speak Ukrainian/Surzhik, 
    # the output is written in English.
    print(f"Processing file: {file_path}")
    segments, info = model.transcribe(file_path, beam_size=5, task="translate")
    
    print(f"Detected language '{info.language}' with probability {info.language_probability}")

    raw_text = " ".join([segment.text for segment in segments]).strip()

    # Check for empty/silence
    if not raw_text or len(raw_text) < 2:
        print("No speech detected.")
        os.remove(file_path) # Clean up empty file
        return {"status": "error", "message": "Could not recognize speech."}

    print(f"Raw Translated Text: {raw_text}")

    # C. Polish Grammar (Ollama)
    polished_text = raw_text 
    try:
        # Prompt optimized for smoothing out rough translations
        prompt = (
            f"The following text is a rough translation from spoken audio. "
            f"Rewrite it to be natural, native-level English. Fix grammar and punctuation. "
            f"Do not add conversational filler like 'Here is the text'. Output ONLY the fixed text: {raw_text}"
        )
        
        # Call local Ollama API
        response = requests.post('http://localhost:11434/api/generate', 
                                 json={"model": "llama3.2:3b", "prompt": prompt, "stream": False})
        
        if response.status_code == 200:
            polished_text = response.json()['response'].strip()
        else:
            print("Ollama API returned error")
            
    except Exception as e:
        print(f"Ollama error: {e}")

    # D. Save to DB
    conn = sqlite3.connect(DB_NAME)
    c = conn.cursor()
    c.execute("INSERT INTO entries (timestamp, raw_text, polished_text, audio_path) VALUES (?, ?, ?, ?)",
              (datetime.datetime.now().isoformat(), raw_text, polished_text, file_path))
    conn.commit()
    conn.close()

    return {
        "status": "success", 
        "original": raw_text, 
        "polished": polished_text, 
        "detected_lang": info.language
    }

@app.get("/entries")
def get_entries():
    conn = sqlite3.connect(DB_NAME)
    c = conn.cursor()
    # Order by newest first
    c.execute("SELECT * FROM entries ORDER BY timestamp DESC")
    rows = c.fetchall()
    conn.close()
    return [{"id": r[0], "date": r[1], "text": r[3]} for r in rows]
