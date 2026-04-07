import os
import sys

# Hack to ensure Ubuntu finds the local CUDA libraries inside the uv virtual environment
venv_site_packages = os.path.join(os.path.dirname(os.path.dirname(sys.executable)), 'lib', 'python3.11', 'site-packages')
os.environ["LD_LIBRARY_PATH"] = f"{venv_site_packages}/nvidia/cublas/lib:{venv_site_packages}/nvidia/cudnn/lib:" + os.environ.get("LD_LIBRARY_PATH", "")

import sounddevice as sd
import soundfile as sf
import numpy as np
import threading
import time
import urllib.request
import json
from faster_whisper import WhisperModel

# --- Configuration ---
TEMP_AUDIO_FILE = "temp_meeting_audio.wav"
SAMPLE_RATE = 16000 
MODEL_SIZE = "small" 
OLLAMA_MODEL = "qwen3.5:4b"
OLLAMA_API_URL = "http://localhost:11434/api/generate"

# --- Global State ---
is_recording = False
audio_data = []

def record_audio():
    """Captures audio from the default input device."""
    global is_recording, audio_data
    with sd.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype='float32') as stream:
        while is_recording:
            chunk, _ = stream.read(int(SAMPLE_RATE * 0.5))
            audio_data.append(chunk)

def save_and_transcribe():
    """Saves the recorded audio and passes it to faster-whisper."""
    global audio_data
    if not audio_data:
        print("[!] No audio captured.")
        return ""

    recording = np.concatenate(audio_data, axis=0)
    sf.write(TEMP_AUDIO_FILE, recording, SAMPLE_RATE)
    
    print(f"\n[*] Loading Whisper ({MODEL_SIZE}) on GPU...")
    model = WhisperModel(MODEL_SIZE, device="cuda", compute_type="float16")
    
    print("[*] Transcribing meeting audio...")
    segments, _ = model.transcribe(TEMP_AUDIO_FILE, beam_size=5)
    
    full_transcript = ""
    for segment in segments:
        print(f"[{segment.start:.1f}s] {segment.text}")
        full_transcript += segment.text + " "
    
    if os.path.exists(TEMP_AUDIO_FILE):
        os.remove(TEMP_AUDIO_FILE)
    
    # Returning the string. The Whisper model object will now drop out of scope, 
    # which helps free up VRAM for Ollama.
    return full_transcript.strip()

def generate_minutes(transcript):
    """Sends the transcript to local Ollama instance for formatting."""
    print(f"\n[*] Booting up {OLLAMA_MODEL} for summary generation...")
    
    prompt_template = f"""
    You are an expert technical project manager. Review the following raw meeting transcript and generate structured, professional meeting minutes in Markdown format.

    Please strictly include the following sections:
    1. **Executive Summary:** A concise 2-3 sentence overview.
    2. **Key Discussion Points:** Bullet points of the main topics covered.
    3. **Decisions Made:** Any firm conclusions reached.
    4. **Action Items:** A checklist [ ] of tasks to be completed.

    Transcript to process:
    {transcript}
    """

    payload = {
        "model": OLLAMA_MODEL,
        "prompt": prompt_template,
        "stream": False,
        "options": {
            "num_ctx": 8192 # Expands memory to ~8,000 tokens
        }
    }

    req = urllib.request.Request(
        OLLAMA_API_URL, 
        data=json.dumps(payload).encode('utf-8'), 
        headers={'Content-Type': 'application/json'}
    )
    
    try:
        with urllib.request.urlopen(req) as response:
            result = json.loads(response.read().decode('utf-8'))
            return result.get("response", "[!] Error: Empty response from Ollama.")
    except Exception as e:
        return f"[!] Failed to connect to Ollama. Is the service running? Error: {e}"

def main():
    global is_recording
    print("--- Personal Agent: Meeting Transcriber & Summarizer ---")
    
    input(">> Press [ENTER] to START recording...")
    is_recording = True
    record_thread = threading.Thread(target=record_audio)
    record_thread.start()
    
    input(">> RECORDING... Press [ENTER] to STOP and Process.")
    is_recording = False
    record_thread.join() 
    
    # Phase 1: Transcribe
    transcript = save_and_transcribe()
    
    if transcript:
        # Phase 2: Summarize
        minutes = generate_minutes(transcript)
        
        print("\n================ MEETING MINUTES ================\n")
        print(minutes)
        print("\n=================================================")
        
        # Phase 3: Save to File
        filename = f"Meeting_Minutes_{time.strftime('%Y%m%d_%H%M%S')}.md"
        with open(filename, "w") as f:
            f.write(minutes)
        print(f"\n[*] Success: Minutes saved locally to {filename}")

if __name__ == "__main__":
    main()