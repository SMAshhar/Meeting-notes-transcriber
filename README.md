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

### 1. Clone and Setup Virtual Environment

```bash
# Navigate to the project directory
cd meeting-notes

# Create virtual environment
python3.11 -m venv meeting_env

# Activate virtual environment
source meeting_env/bin/activate  # On Windows: meeting_env\Scripts\activate
```

### 2. Install Python Dependencies

```bash
pip install -e .
```

Or manually:
```bash
pip install faster-whisper>=1.2.1 nvidia-cublas-cu12>=12.9.2.10 nvidia-cudnn-cu12>=9.20.0.48 sounddevice>=0.5.5 soundfile>=0.13.1 requests>=2.33.1
```

### 3. Install and Configure Ollama

- Download from [ollama.ai](https://ollama.ai)
- Install following the platform-specific instructions
- Start the Ollama service:
  ```bash
  ollama serve
  ```
- In another terminal, pull a model (e.g., Qwen):
  ```bash
  ollama pull qwen2:4b
  ```

**Note**: The default model is `qwen2:4b`. See [Configuration](#configuration) to change this.

### 4. Verify CUDA Installation

The script includes a helper to set `LD_LIBRARY_PATH` for CUDA libraries in the virtual environment. If transcription is slow, ensure:
- Your NVIDIA GPU is detected: `nvidia-smi`
- CUDA libraries are in the virtual environment's site-packages

## Usage

### Running the Transcriber

```bash
python transcriber.py
```

### Workflow

```
--- Personal Agent: Meeting Transcriber & Summarizer ---
>> Press [ENTER] to START recording...
[User presses Enter]
>> RECORDING... Press [ENTER] to STOP and Process.
[User presses Enter after meeting ends]
[*] Loading Whisper (small) on GPU...
[*] Transcribing meeting audio...
[0.0s] Welcome to the meeting...
...
[*] Booting up qwen2:4b for summary generation...

================ MEETING MINUTES ================

# Meeting Minutes

## Executive Summary
...

## Key Discussion Points
...

## Decisions Made
...

## Action Items
[ ] Example task

=================================================

[*] Success: Minutes saved locally to Meeting_Minutes_20260407_153022.md
```

### Output

Meeting minutes are saved automatically to a timestamped markdown file:
```
Meeting_Minutes_YYYYMMDD_HHMMSS.md
```

## Configuration

Edit these variables in `transcriber.py` to customize behavior:

```python
TEMP_AUDIO_FILE = "temp_meeting_audio.wav"  # Temporary audio file name
SAMPLE_RATE = 16000                         # Audio recording sample rate (Hz)
MODEL_SIZE = "small"                        # Whisper model size: tiny, base, small, medium, large
OLLAMA_MODEL = "qwen2:4b"                   # Local Ollama model to use
OLLAMA_API_URL = "http://localhost:11434/api/generate"  # Ollama API endpoint
```

### Whisper Model Sizes

Larger models are more accurate but require more VRAM and time:

| Model | Parameters | Required VRAM | Speed |
|-------|-----------|---------------|-------|
| tiny | 39M | ~1GB | Very Fast |
| base | 74M | ~1GB | Fast |
| small | 244M | ~2GB | Good |
| medium | 769M | ~5GB | Quality |
| large | 1550M | ~10GB | Best |

## Troubleshooting

### "Failed to connect to Ollama"
- Ensure Ollama service is running: `ollama serve`
- Check API URL is correct (default: `http://localhost:11434`)
- Verify firewall isn't blocking connections

### No audio captured
- Check microphone is connected and enabled
- Test with: `python -c "import sounddevice; import sounddevice as sd; sd.default.device"`
- Verify `SAMPLE_RATE` matches your device's capabilities

### Slow transcription
- GPU acceleration may not be active; check with `nvidia-smi` during transcription
- Verify CUDA and cuDNN are properly installed
- Reduce `MODEL_SIZE` for faster (but less accurate) transcription
- Move to larger GPU VRAM if available

### CUDA library errors
- The script automatically sets `LD_LIBRARY_PATH` for virtual environment CUDA libraries
- If running outside venv, install CUDA Toolkit separately
- Verify paths match your environment

### Ollama model issues
- Pull model first: `ollama pull qwen2:4b`
- List available models: `ollama list`
- Start Ollama with enough VRAM for both Whisper and LLM inference

## Architecture

### Components

1. **Audio Recorder** (`record_audio()`)
   - Uses `sounddevice` for cross-platform audio input
   - Runs in background thread during recording phase
   - Buffers audio chunks as numpy arrays

2. **Transcriber** (`save_and_transcribe()`)
   - Concatenates audio chunks and saves to WAV
   - Loads Whisper model on CUDA device with float16 precision
   - Uses beam search (beam_size=5) for better accuracy
   - Extracts text from segments with timestamps

3. **Summarizer** (`generate_minutes()`)
   - Constructs detailed prompt for LLM
   - Communicates with Ollama via HTTP JSON API
   - Handles connection errors gracefully

4. **Main Workflow** (`main()`)
   - Orchestrates three phases sequentially
   - Implements user-friendly command-line interface
   - Auto-generates timestamped output filename

### GPU Memory Management

- **Whisper model** is loaded into VRAM during transcription
- Model is allowed to drop out of scope and be garbage collected after transcription completes
- This frees VRAM before Ollama summarization begins
- Helps prevent Out-of-Memory errors on systems with limited VRAM

## Performance Notes

- **Recording**: Limited only by microphone and system I/O
- **Transcription**: Depends on audio length and GPU capabilities
  - Typical: 1 minute audio ≈ 2-5 seconds transcription with GPU
- **Summarization**: Depends on Ollama model and system
  - Typical: 2-10 seconds for summary generation

## Project Structure

```
meeting-notes/
├── transcriber.py          # Main application
├── main.py                 # Placeholder (future enhancements)
├── pyproject.toml          # Python project configuration
├── README.md               # This file
├── .python-version         # Python version specification
├── Meeting_Minutes_*.md    # Generated output files
└── meeting_env/            # Python virtual environment
```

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
