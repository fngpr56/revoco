# Revoco
A private, self-hosted API for multilingual voice-to-text journaling.
## Full Setup & Startup
This guide assumes a fresh Linux installation (Ubuntu/Fedora).
### 1. System Requirements
Install all core dependencies.
```
# Ubuntu/Debian:
sudo apt update && sudo apt install python3 python3-pip curl ffmpeg -y

# Fedora/RHEL:
sudo dnf install python3 python3-pip curl ffmpeg --allowerasing -y
```
### 2. AI Engine Setup (Ollama)
Install the local Large Language Model runner and download the required model.
```
# Install Ollama
curl -fsSL [https://ollama.com/install.sh](https://ollama.com/install.sh) | sh

# Pull the lightweight grammar correction model (llama3.2:3b)
ollama pull llama3.2:3b
```
Make sure ollama service enabled and started.
### 3. Terminal 2: API Setup & Launch
Open a separate terminal window to set up the Python environment and run the server.
```
# Navigate to the API directory (where main.py is)
cd [YOUR_API_DIRECTORY] 

# Create and activate isolated python environment
python3 -m venv venv
source venv/bin/activate

# Install python dependencies
pip install fastapi uvicorn python-multipart requests faster-whisper

# Launch the fastAPI server (leave this running)
uvicorn main:app --host 0.0.0.0 --port 8000
```
