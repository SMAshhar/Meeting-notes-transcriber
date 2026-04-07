# Meeting Notes - Transcriber & Summarizer

A powerful AI-driven tool that records meetings, transcribes them using GPU-accelerated Whisper, and generates structured meeting minutes using local Ollama models. Perfect for capturing meeting insights without manual note-taking.

## Features

- **Real-time Audio Recording**: Captures audio directly from your microphone
- **GPU-Accelerated Transcription**: Uses `faster-whisper` with CUDA for fast, accurate speech-to-text conversion
- **AI-Powered Summarization**: Generates professional meeting minutes using local Ollama LLM (no cloud dependencies)
- **Structured Output**: Automatically formats minutes into:
  - Executive Summary
  - Key Discussion Points
  - Decisions Made
  - Action Items (with checkboxes)
- **Local Processing**: All processing happens on your machine—maintain complete privacy
- **Markdown Format**: Outputs are saved as markdown files for easy sharing and version control

## How It Works

### Three-Phase Workflow

1. **Phase 1: Recording** 
   - Press Enter to start recording from your default audio input device
   - Press Enter again to stop recording
   - Audio is captured at 16kHz sample rate

2. **Phase 2: Transcription**
   - Audio is saved temporarily and loaded into `faster-whisper`
   - Uses the GPU (CUDA) for accelerated inference
   - Transcription is printed to console with timestamps
   - Temporary audio file is cleaned up

3. **Phase 3: Summarization**
   - Full transcript is sent to local Ollama instance
   - Ollama formats the transcript into structured meeting minutes
   - Output is displayed and saved to a timestamped markdown file

## Requirements

### System Requirements
- **Python**: 3.11 or newer
- **CUDA**: For GPU acceleration (NVIDIA GPU required for faster transcription)
  - CUDA Toolkit 12.x
  - cuDNN 9.x
- **Ollama**: Installed and running locally with at least one model loaded
- **Audio Input**: Default microphone or configured audio input device

### Python Dependencies
All dependencies are defined in `pyproject.toml`:
- `faster-whisper>=1.2.1` - GPU-accelerated Whisper transcription
- `nvidia-cublas-cu12>=12.9.2.10` - NVIDIA CUDA Basic Linear Algebra Subroutines
- `nvidia-cudnn-cu12>=9.20.0.48` - NVIDIA cuDNN (accelerated deep learning)
- `sounddevice>=0.5.5` - Audio recording from microphone
- `soundfile>=0.13.1` - WAV file writing
- `requests>=2.33.1` - HTTP requests for Ollama API

## Installation

### Prerequisites

Before starting, ensure you have:
- **Python 3.11+** installed on your system
- **NVIDIA GPU** with CUDA support (for GPU acceleration)
- **CUDA Toolkit 12.x** and **cuDNN 9.x** installed
- **Ollama** installed and ready to use

### Step 1: Install UV (Package Manager)

If you don't have `uv` installed:

```bash
# macOS/Linux
curl -LsSf https://astral.sh/uv/install.sh | sh

# Windows (PowerShell)
powershell -c "irm https://astral.sh/uv/install.ps1 | iex"

# Or via pip
pip install uv
```

Verify installation:
```bash
uv --version
```

### Step 2: Clone and Navigate to Project

```bash
cd meeting-notes
```

### Step 3: Initialize Project with UV

```bash
# UV will automatically create a virtual environment and install dependencies
uv sync
```

This single command:
- Creates a virtual environment (`.venv` by default)
- Installs all dependencies from `pyproject.toml`
- Sets up the Python environment for running the app

**Dependencies installed:**
- `faster-whisper>=1.2.1` - GPU-accelerated Whisper transcription
- `nvidia-cublas-cu12>=12.9.2.10` - NVIDIA CUDA Basic Linear Algebra Subroutines
- `nvidia-cudnn-cu12>=9.20.0.48` - NVIDIA cuDNN (accelerated deep learning)
- `sounddevice>=0.5.5` - Audio recording from microphone
- `soundfile>=0.13.1` - WAV file writing
- `requests>=2.33.1` - HTTP requests for Ollama API

### Step 4: Install and Configure Ollama

1. Download from [ollama.ai](https://ollama.ai)
2. Install following the platform-specific instructions
3. Pull the default model:
   ```bash
   ollama pull qwen2.5:7b
   ```
   
   Or use a smaller/larger model as needed:
   ```bash
   ollama pull qwen2.5:3b    # Lightweight (3B parameters)
   ollama pull qwen2.5:14b   # Larger (14B parameters)
   ```

4. Keep Ollama running - you'll need to start it before running the transcriber

### Step 5: Verify CUDA Installation

Verify your GPU is accessible:
```bash
nvidia-smi
```

You should see your GPU information displayed. The script automatically configures CUDA library paths.

## Quick Start Guide

### First Time Setup (Complete Startup Process)

**Terminal 1: Start Ollama**
```bash
ollama serve
```
Keep this terminal running. You should see output like:
```
time=2026-04-07T... level=INFO msg="listening on '127.0.0.1:11434'"
```

**Terminal 2: Run the Transcriber**
```bash
cd meeting-notes
uv run transcriber.py
```

That's it! The app will:
1. Display: `>> Press [ENTER] to START recording...`
2. Wait for you to press Enter
3. Start recording from your microphone
4. When ready, press Enter again to stop
5. Transcribe the audio and generate meeting minutes
6. Save results to `Meeting_Minutes_YYYYMMDD_HHMMSS.md`

### Running After First Setup

Once you've done the initial setup, subsequent runs are simple:

**Terminal 1:**
```bash
ollama serve
```

**Terminal 2:**
```bash
uv run transcriber.py
```

## Usage

### Running the Transcriber

```bash
uv run transcriber.py
```

### Interactive Workflow

Once you run `uv run transcriber.py`, the interface is straightforward:

```
--- Personal Agent: Meeting Transcriber & Summarizer ---
>> Press [ENTER] to START recording...
```

1. **Press Enter** to begin recording
2. Speak or let the meeting audio play through your microphone
3. **Press Enter again** when done recording

The app will then:
- Transcribe the audio using GPU-accelerated Whisper
- Generate structured meeting minutes using Ollama
- Display the results and save to a file

### Sample Output

```
--- Personal Agent: Meeting Transcriber & Summarizer ---
>> Press [ENTER] to START recording...
>> RECORDING... Press [ENTER] to STOP and Process.
[*] Loading Whisper (small) on GPU...
[*] Transcribing meeting audio...
[0.0s] Welcome to today's quarterly planning meeting
[2.3s] Let's start by reviewing last quarter's metrics
...
[*] Booting up qwen2.5:7b for summary generation...

================ MEETING MINUTES ================

# Meeting Minutes

## Executive Summary
This quarterly planning meeting reviewed previous metrics and discussed Q2 roadmap items, establishing three key action items for implementation.

## Key Discussion Points
- Q1 Performance metrics exceeded targets by 12%
- Q2 roadmap includes three major features
- Team capacity planning for next quarter
- Budget allocation review

## Decisions Made
- Approved Q2 roadmap as proposed
- Budget allocated for team expansion
- Timeline set for feature releases

## Action Items
- [ ] Finalize Q2 feature specifications (Due: April 15)
- [ ] Schedule capacity planning workshop (Due: April 10)
- [ ] Prepare detailed budget breakdown (Due: April 12)

=================================================

[*] Success: Minutes saved locally to Meeting_Minutes_20260407_153022.md
```

### Output Files

Meeting minutes are automatically saved with timestamp-based filenames:
```
Meeting_Minutes_YYYYMMDD_HHMMSS.md
```

Example: `Meeting_Minutes_20260407_153022.md`

### What to Expect

When you run `uv run transcriber.py`, here's what happens:

1. **Immediately**: Prompts appear asking you to press Enter
2. **After you press Enter**: Recording starts silently in the background
3. **After you press Enter again**: 
   - "Loading Whisper on GPU..." (5-15 seconds depending on model)
   - "Transcribing meeting audio..." (watch progress with timestamps)
4. **Next**: "Booting up Ollama..." (3-10 seconds)
5. **Finally**: Results display and file is saved

**Total time for 5-minute meeting**: ~1-2 minutes (GPU-dependent)

### Monitoring Progress

- You can watch GPU utilization: `nvidia-smi` in another terminal
- Transcription shows live timestamps as it processes segments
- Watch Ollama API in another terminal if need to debug: `tail -f /path/to/ollama/logs` (if available)

### Editing Generated Minutes

All output is plain Markdown - edit freely:

```bash
# Open the latest minutes file in your editor
nano Meeting_Minutes_*.md
# or
code Meeting_Minutes_*.md  # VS Code
# or
vim Meeting_Minutes_*.md
```

Files are saved in the project directory by default.

## Configuration

### Customizing Behavior

Edit these variables at the top of `transcriber.py` to customize the application:

```python
# --- Configuration ---
TEMP_AUDIO_FILE = "temp_meeting_audio.wav"  # Temporary audio file name
SAMPLE_RATE = 16000                         # Audio sampling rate (Hz) - don't change
MODEL_SIZE = "small"                        # Whisper model size (see table below)
OLLAMA_MODEL = "qwen3.5:4b"                 # Ollama model to use for summarization
OLLAMA_API_URL = "http://localhost:11434/api/generate"  # Ollama API endpoint
```

### Whisper Model Selection

The `MODEL_SIZE` parameter controls the transcription accuracy/speed tradeoff:

| Model | Parameters | VRAM | Speed | Accuracy |
|-------|-----------|------|-------|----------|
| tiny | 39M | ~1GB | ⚡⚡⚡ Very Fast | ⭐⭐ Good |
| base | 74M | ~1GB | ⚡⚡ Fast | ⭐⭐⭐ Good |
| small | 244M | ~2GB | ⚡ Medium | ⭐⭐⭐⭐ Excellent |
| medium | 769M | ~5GB | 🐢 Slow | ⭐⭐⭐⭐⭐ Excellent |
| large | 1550M | ~10GB | 🐢 Very Slow | ⭐⭐⭐⭐⭐ Excellent |

**For most users**: `small` offers the best balance of speed and accuracy.

**For quick transcripts**: Use `tiny` or `base` if GPU VRAM is limited.

**For high accuracy**: Use `medium` if you have 5+ GB VRAM and can wait longer.

### Ollama Model Selection

The `OLLAMA_MODEL` parameter selects which LLM to use for meeting minutes summarization.

Available options:
```bash
# List all installed models
ollama list

# Popular lightweight models for summaries
ollama pull qwen2.5:1.5b    # Smallest (~1.5B params)
ollama pull qwen2.5:3b      # Small (~3B params)
ollama pull qwen2.5:7b      # Medium (~7B params) - RECOMMENDED
ollama pull qwen2.5:14b     # Large (~14B params)

# Alternative models
ollama pull llama2           # Meta's Llama 2
ollama pull mistral         # Mistral 7B
ollama pull neural-chat     # Intel's Neural Chat
```

Then update `OLLAMA_MODEL` in `transcriber.py`:
```python
OLLAMA_MODEL = "qwen2.5:7b"  # Change this to your preferred model
```

### Example Configurations

**Lightweight Setup (Limited VRAM)**
```python
MODEL_SIZE = "tiny"          # Fast transcription
OLLAMA_MODEL = "qwen2.5:1.5b"  # Lightweight LLM
```

**Balanced Setup (Recommended)**
```python
MODEL_SIZE = "small"         # Good accuracy
OLLAMA_MODEL = "qwen2.5:7b"  # Quality summarization
```

**High Quality Setup (High VRAM)**
```python
MODEL_SIZE = "medium"        # Excellent accuracy
OLLAMA_MODEL = "qwen2.5:14b" # Advanced summarization
```

## Troubleshooting

### Startup Issues

#### "Command not found: uv"
```bash
# Install uv first
curl -LsSf https://astral.sh/uv/install.sh | sh

# Verify installation
uv --version
```

#### "No module named 'faster_whisper'"
Dependencies weren't installed. Run:
```bash
uv sync
```

#### "Ollama connection refused"
Ollama service isn't running. In a separate terminal:
```bash
ollama serve
```

Wait for the message:
```
time=... level=INFO msg="listening on '127.0.0.1:11434'"
```

### Recording Issues

#### "No audio captured"
1. Check microphone connection
2. Verify default audio device:
   ```bash
   uv run -c "import sounddevice; print(sounddevice.default.device)"
   ```
3. Test recording manually:
   ```bash
   uv run -c "
   import sounddevice as sd
   import soundfile as sf
   print('Recording for 3 seconds...')
   audio = sd.rec(int(16000 * 3), samplerate=16000)
   sd.wait()
   sf.write('test.wav', audio, 16000)
   print('Saved to test.wav')
   "
   ```

#### "No audio device found"
- Check connections
- On Linux: `arecord -l` to list devices
- On macOS: `System Preferences > Sound > Input`
- On Windows: `Settings > Sound > Volume mixer`

### Transcription Issues

#### "ModuleNotFoundError: No module named 'faster_whisper'"
The CUDA libraries aren't properly configured:
```bash
# Full reinstall
uv sync --refresh
```

#### "CUDA out of memory"
1. Reduce model size in `transcriber.py`:
   ```python
   MODEL_SIZE = "tiny"  # Instead of "small"
   ```

2. Or close other GPU programs (Discord, Chrome, etc.)

3. Check GPU memory:
   ```bash
   nvidia-smi
   ```

#### "Transcription is very slow"
1. Verify GPU acceleration is active during transcription
2. Check `nvidia-smi` shows GPU usage during Phase 2
3. Try a smaller model:
   ```python
   MODEL_SIZE = "base"  # or "tiny"
   ```

### Summarization Issues

#### "Failed to connect to Ollama" or "HTTP Error 500"
1. Ollama service is running but not responding:
   ```bash
   # Restart Ollama
   ollama serve
   ```

2. Check model is loaded:
   ```bash
   ollama list
   ```

3. Test API directly:
   ```bash
   curl http://localhost:11434/api/tags
   ```

#### "Model not found"
Pull the model first:
```bash
ollama pull qwen2.5:7b
```

#### "Response timeout or very slow"
1. Ollama needs more time for inference - wait longer
2. Try a smaller model:
   ```python
   OLLAMA_MODEL = "qwen2.5:3b"  # Faster but less detailed
   ```

3. Check system resources:
   ```bash
   nvidia-smi  # Check GPU memory
   free -h     # Check RAM
   ```

### File Permission Issues

#### "Permission denied: transcriber.py"
```bash
chmod +x transcriber.py
```

Or just run it with uv (no permissions needed):
```bash
uv run transcriber.py
```

#### "Cannot write output file"
Ensure you have write permissions in the directory:
```bash
ls -ld . # Check directory permissions
```

### System-Specific Issues

#### On WSL (Windows Subsystem for Linux)

Audio may not work by default. Install PulseAudio:
```bash
sudo apt install pulseaudio
pulseaudio &  # Start before running transcriber
```

#### On macOS

If you get "No module named '_sounddevice_core'":
```bash
uv sync --refresh
```

#### On Linux with NVIDIA GPU

If CUDA libraries aren't found:
```bash
# Add to ~/.bashrc or ~/.zshrc
export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:/usr/local/cuda/lib64
```

Then restart your terminal.

### Getting Help

For detailed error information:
1. Re-run with Python debugging:
   ```bash
   uv run -c "
   import transcriber
   transcriber.main()
   "
   ```

2. Check logfiles if generated
3. Verify all requirements are installed:
   ```bash
   uv run -c "
   import faster_whisper
   import sounddevice
   import soundfile
   print('All imports successful!')
   "
   ```

## Architecture

### Three-Phase Execution

The application runs in three distinct phases:

#### Phase 1: Audio Recording
- User presses Enter to start
- Application captures audio from microphone at 16,000 Hz sample rate
- Buffers audio data in memory
- User presses Enter again to stop

#### Phase 2: GPU Transcription
- Audio is saved to temporary WAV file
- `faster-whisper` loads Whisper model on CUDA GPU using float16 precision
- Model transcribes audio with beam search (beam_size=5 for accuracy)
- Timestamps and text are extracted from segments
- Temporary audio file is deleted
- Whisper model is garbage collected to free VRAM

#### Phase 3: LLM Summarization
- Full transcript is sent to local Ollama instance via HTTP API
- Ollama generates structured meeting minutes with:
  - Executive Summary (2-3 sentences)
  - Key Discussion Points (bullet list)
  - Decisions Made
  - Action Items (with checkboxes)
- Results are displayed to console
- Output is saved to timestamped markdown file

### Memory Management

GPU memory efficiency is critical:
- **Whisper model** (~2-10 GB) is loaded and immediately freed after transcription
- Freeing memory before Ollama inference prevents CUDA out-of-memory errors
- This design allows the app to run on GPUs with limited VRAM

### Components Overview

```
record_audio()
  └─ Captures audio in background thread
  
save_and_transcribe()
  ├─ Saves audio to temporary WAV
  ├─ Loads Whisper model on GPU
  ├─ Runs transcription with timestamps
  └─ Returns full transcript
  
generate_minutes()
  ├─ Formats transcript into prompt
  ├─ Sends to Ollama HTTP API
  └─ Returns formatted meeting minutes
  
main()
  ├─ Orchestrates three phases
  ├─ Handles user interaction
  └─ Saves timestamped output file
```

## Performance Notes

- **Recording**: Limited only by microphone and system I/O
- **Transcription**: Depends on audio length and GPU capabilities
  - Typical: 1 minute audio ≈ 2-5 seconds transcription with GPU
- **Summarization**: Depends on Ollama model and system
  - Typical: 2-10 seconds for summary generation

## Project Structure

```
meeting-notes/
├── transcriber.py             # Main application - contains all logic
├── main.py                    # Placeholder for future enhancements
├── pyproject.toml             # Python project configuration (dependencies, metadata)
├── README.md                  # This file - complete documentation
├── .python-version            # Python version specification for uv
├── Meeting_Minutes_*.md       # Generated output files (timestamps added automatically)
├── .venv/                     # Virtual environment (created by `uv sync`)
└── [venv directories]         # Legacy - can be deleted if present
```

### File Descriptions

- **transcriber.py**: Complete application with recording, transcription, and summarization logic
- **pyproject.toml**: Defines project metadata and Python dependencies for uv - this allows `uv sync` to work
- **README.md**: This documentation file
- **Meeting_Minutes_*.md**: Generated markdown files from each recording session

## Future Enhancements

Potential improvements for future versions:
- Web UI for recording and viewing minutes
- Support for audio file input (not just microphone)
- Multiple language support
- Integration with calendar systems
- Speaker diarization (identifying who spoke when)
- Custom meeting minute templates
- Batch processing of multiple recordings

## License

[Add your license information here]

## Contributing

[Add contribution guidelines here]

## Support

For issues or questions, please open an issue in the repository.

---

**Note**: This tool requires significant computational resources. GPU acceleration is highly recommended for practical use. Ensure both Whisper and Ollama models fit in your system's VRAM simultaneously or use smaller model variants.
