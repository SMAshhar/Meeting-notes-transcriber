import os
import sys
import ctypes

# ---------------------------------------------------------------------------
# CUDA library bootstrap
# ---------------------------------------------------------------------------
# ctranslate2 (used by faster-whisper) calls dlopen("libcublas.so.12") at
# runtime. Setting LD_LIBRARY_PATH *after* the process starts is NOT
# guaranteed to be picked up by the dynamic linker for those subsequent
# dlopen calls. The reliable fix is to pre-load the .so files with ctypes
# using RTLD_GLOBAL — this places them in the process address space so that
# any later dlopen("libcublas.so.12") resolves instantly against the
# already-loaded library.
_venv = os.path.dirname(os.path.dirname(sys.executable))  # <venv>/
_sp   = os.path.join(_venv, "lib", "python3.11", "site-packages")

_CUDA_LIBS = [
    # Order matters: load dependencies before dependents
    f"{_sp}/nvidia/cublas/lib/libcublasLt.so.12",
    f"{_sp}/nvidia/cublas/lib/libcublas.so.12",
    f"{_sp}/nvidia/cudnn/lib/libcudnn.so.9",
    f"{_sp}/nvidia/cudnn/lib/libcudnn_ops.so.9",
    f"{_sp}/nvidia/cudnn/lib/libcudnn_adv.so.9",
    f"{_sp}/nvidia/cudnn/lib/libcudnn_cnn.so.9",
    f"{_sp}/nvidia/cudnn/lib/libcudnn_graph.so.9",
]

for _lib in _CUDA_LIBS:
    if os.path.exists(_lib):
        try:
            ctypes.CDLL(_lib, mode=ctypes.RTLD_GLOBAL)
        except OSError as _e:
            print(f"[warn] Could not preload {os.path.basename(_lib)}: {_e}")

# Also set LD_LIBRARY_PATH as a fallback for any libs not listed above
os.environ["LD_LIBRARY_PATH"] = (
    f"{_sp}/nvidia/cublas/lib:{_sp}/nvidia/cudnn/lib:"
    + os.environ.get("LD_LIBRARY_PATH", "")
)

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
OLLAMA_MODEL = "qwen3:8b"
OLLAMA_API_URL = "http://localhost:11434/api/generate"

# --- Global State ---
is_recording = False
mic_chunks = []
sys_chunks = []


# ---------------------------------------------------------------------------
# Device Discovery
# ---------------------------------------------------------------------------

def _find_pulse_hostapi() -> int:
    """Return the hostapi index for PulseAudio/PipeWire (hostapi type 8)."""
    for i, api in enumerate(sd.query_hostapis()):
        # On Ubuntu with pipewire-pulse the name contains 'pulse' or 'PipeWire'
        if "pulse" in api["name"].lower() or "pipewire" in api["name"].lower():
            return i
    return -1


def find_devices():
    """
    Auto-detect:
      - The default microphone (first source with max_input_channels > 0
        that is NOT a monitor via the PulseAudio/PipeWire hostapi).
      - The monitor of the currently active output sink (the .monitor
        source via PulseAudio/PipeWire hostapi).

    Returns (mic_device_name_or_index, monitor_device_name_or_index, hostapi_idx)
    or raises RuntimeError if nothing is found.
    """
    pulse_api = _find_pulse_hostapi()

    # Collect all devices that belong to the pulse/pipewire hostapi
    all_devices = sd.query_devices()
    pulse_inputs = []
    pulse_monitors = []
    pulse_outputs = []   # sinks (output only)

    for dev in all_devices:
        if dev["hostapi"] != pulse_api:
            continue
        name: str = dev["name"]
        max_in: int = dev["max_input_channels"]
        max_out: int = dev["max_output_channels"]

        if ".monitor" in name and max_in > 0:
            pulse_monitors.append(dev)
        elif max_in > 0 and max_out == 0:
            # Pure input — likely microphone
            pulse_inputs.append(dev)
        elif max_out > 0 and max_in == 0:
            pulse_outputs.append(dev)

    # --- Pick the monitor ---
    # Prefer the "Default Source" monitor if the default output is a speaker/BT.
    # Strategy: find the sink whose name does NOT contain "monitor" and whose
    # matching ".monitor" source exists. We'll prefer the Bluetooth sink when
    # connected (BT headsets are common for calls), otherwise the Speaker sink.
    monitor_dev = None
    preferred_keywords = ["bluez_output", "Speaker__sink", "Headphone", "Headset"]
    for keyword in preferred_keywords:
        for dev in pulse_monitors:
            if keyword.lower() in dev["name"].lower():
                monitor_dev = dev
                break
        if monitor_dev:
            break
    # Fallback: first monitor we find
    if monitor_dev is None and pulse_monitors:
        monitor_dev = pulse_monitors[0]

    # --- Pick the mic ---
    mic_dev = None
    # Prefer the "Default Source" entry when available
    for dev in pulse_inputs:
        if dev["name"] in ("Default Source", "default"):
            mic_dev = dev
            break
    if mic_dev is None and pulse_inputs:
        # Pick first real mic (skip BT input for now)
        for dev in pulse_inputs:
            if "bluez_input" not in dev["name"]:
                mic_dev = dev
                break
    if mic_dev is None and pulse_inputs:
        mic_dev = pulse_inputs[0]

    return mic_dev, monitor_dev, pulse_api


def list_audio_devices():
    """Print all detected audio devices grouped by role."""
    pulse_api = _find_pulse_hostapi()
    print("\n[Audio Devices via PipeWire/PulseAudio]\n")
    print(f"  {'Idx':>4}  {'Name':<65}  {'In':>3}  {'Out':>3}")
    print("  " + "-" * 82)
    for dev in sd.query_devices():
        if dev["hostapi"] != pulse_api:
            continue
        tag = " [monitor]" if ".monitor" in dev["name"] else ""
        print(f"  {dev['index']:>4}  {dev['name'] + tag:<65}  {dev['max_input_channels']:>3}  {dev['max_output_channels']:>3}")
    print()


# ---------------------------------------------------------------------------
# Recording
# ---------------------------------------------------------------------------

def _recording_worker(mic_dev, monitor_dev, mode: str):
    """
    Opens both audio streams from a SINGLE thread using sounddevice callbacks.

    Why: Opening two sd.InputStream objects from two separate Python threads
    simultaneously causes a PulseAudio threaded-mainloop assertion failure
    (pa_threaded_mainloop_wait: 'm->n_waiting > 0').  By opening both streams
    sequentially inside one thread and letting PortAudio's internal audio
    thread run the callbacks, we avoid any mainloop contention.
    """
    global is_recording, mic_chunks, sys_chunks

    def _mic_cb(indata, frames, time_info, status):
        mic_chunks.append(indata.copy())

    def _sys_cb(indata, frames, time_info, status):
        sys_chunks.append(indata.copy())

    streams = []
    try:
        if mode in ("mic", "both") and mic_dev is not None:
            s = sd.InputStream(
                device=mic_dev["name"],
                samplerate=SAMPLE_RATE,
                channels=1,
                dtype="float32",
                callback=_mic_cb,
            )
            s.start()
            streams.append(("Microphone", s))
            print(f"  [+] Microphone stream open:    {mic_dev['name']}")

        if mode in ("system", "both") and monitor_dev is not None:
            s = sd.InputStream(
                device=monitor_dev["name"],
                samplerate=SAMPLE_RATE,
                channels=1,
                dtype="float32",
                callback=_sys_cb,
            )
            s.start()
            streams.append(("System Audio", s))
            print(f"  [+] System Audio stream open:  {monitor_dev['name']}")

        # Sleep in small increments until the main thread sets is_recording=False
        while is_recording:
            sd.sleep(200)

    except Exception as exc:
        print(f"  [!] Recording error: {exc}")
    finally:
        for label, s in streams:
            try:
                s.stop()
                s.close()
            except Exception:
                pass


def record_audio(mic_dev, monitor_dev, mode: str):
    """
    Spawn a single background thread that owns both audio streams.
    Returns the thread so the caller can join() it.
    """
    t = threading.Thread(
        target=_recording_worker,
        args=(mic_dev, monitor_dev, mode),
        daemon=True,
    )
    t.start()
    return [t]


# ---------------------------------------------------------------------------
# Audio Mixing & Transcription
# ---------------------------------------------------------------------------

def _to_mono_array(chunks: list) -> np.ndarray | None:
    """Concatenate recorded chunks into a single mono float32 array."""
    if not chunks:
        return None
    arr = np.concatenate(chunks, axis=0)          # shape: (N, 1) or (N, 2)
    if arr.ndim > 1:
        arr = arr.mean(axis=1)                    # stereo → mono
    return arr.astype(np.float32)


def mix_audio(mic_arr, sys_arr) -> np.ndarray:
    """
    Mix microphone and system audio arrays into one mono array.
    Arrays may differ in length; we pad the shorter one with silence.
    """
    if mic_arr is None and sys_arr is None:
        return np.array([], dtype=np.float32)
    if mic_arr is None:
        return sys_arr
    if sys_arr is None:
        return mic_arr

    max_len = max(len(mic_arr), len(sys_arr))
    mic_padded = np.pad(mic_arr, (0, max_len - len(mic_arr)))
    sys_padded = np.pad(sys_arr, (0, max_len - len(sys_arr)))

    # Weighted mix: give each source equal weight, then normalise to avoid clipping
    mixed = (mic_padded * 0.6) + (sys_padded * 0.8)
    peak = np.max(np.abs(mixed))
    if peak > 1.0:
        mixed /= peak
    return mixed


def save_and_transcribe(mode: str) -> str:
    """Mix captured audio, save to disk, and transcribe with faster-whisper."""
    global mic_chunks, sys_chunks

    mic_arr = _to_mono_array(mic_chunks) if mode in ("mic", "both") else None
    sys_arr = _to_mono_array(sys_chunks) if mode in ("system", "both") else None

    mixed = mix_audio(mic_arr, sys_arr)

    if mixed is None or len(mixed) == 0:
        print("[!] No audio captured.")
        return ""

    duration = len(mixed) / SAMPLE_RATE
    print(f"\n[*] Captured {duration:.1f}s of audio. Writing to disk...")

    sf.write(TEMP_AUDIO_FILE, mixed, SAMPLE_RATE)

    print(f"[*] Loading Whisper ({MODEL_SIZE}) on GPU...")
    model = WhisperModel(MODEL_SIZE, device="cuda", compute_type="float16")

    print("[*] Transcribing meeting audio...")
    segments, info = model.transcribe(TEMP_AUDIO_FILE, beam_size=5)

    full_transcript = ""
    for segment in segments:
        print(f"  [{segment.start:.1f}s] {segment.text}")
        full_transcript += segment.text + " "

    if os.path.exists(TEMP_AUDIO_FILE):
        os.remove(TEMP_AUDIO_FILE)

    return full_transcript.strip()


# ---------------------------------------------------------------------------
# LLM Summary
# ---------------------------------------------------------------------------

def generate_minutes(transcript: str) -> str:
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
            "num_ctx": 8192
        }
    }

    req = urllib.request.Request(
        OLLAMA_API_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )

    try:
        with urllib.request.urlopen(req) as response:
            result = json.loads(response.read().decode("utf-8"))
            return result.get("response", "[!] Error: Empty response from Ollama.")
    except Exception as e:
        return f"[!] Failed to connect to Ollama. Is the service running? Error: {e}"


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def pick_mode(mic_dev, monitor_dev) -> str:
    """Interactive prompt to choose recording mode."""
    options = {}
    print("\n[Recording Mode]")
    if mic_dev and monitor_dev:
        print("  1. Microphone only")
        print("  2. System audio only  (browsers, Meet, Teams, Zoom, VLC, ...)")
        print("  3. Both (mic + system) — recommended for meetings")
        options = {"1": "mic", "2": "system", "3": "both"}
        default = "3"
    elif mic_dev:
        print("  Only microphone detected.")
        return "mic"
    elif monitor_dev:
        print("  Only system audio monitor detected.")
        return "system"
    else:
        raise RuntimeError("No usable audio input devices found.")

    choice = input(f"\n>> Choose mode [1/2/3, default={default}]: ").strip() or default
    return options.get(choice, "both")


def main():
    global is_recording, mic_chunks, sys_chunks

    print("--- Personal Agent: Meeting Transcriber & Summarizer ---")
    print("    Audio backend: PipeWire (pipewire-pulse)\n")

    # --- Discover devices ---
    try:
        mic_dev, monitor_dev, pulse_api = find_devices()
    except Exception as exc:
        print(f"[!] Device discovery failed: {exc}")
        sys.exit(1)

    print("[Detected devices]")
    if mic_dev:
        print(f"  Microphone    : {mic_dev['name']}")
    else:
        print("  Microphone    : (none found)")
    if monitor_dev:
        print(f"  System monitor: {monitor_dev['name']}")
    else:
        print("  System monitor: (none found)")

    # --- Choose mode ---
    mode = pick_mode(mic_dev, monitor_dev)
    print(f"\n  >> Mode: {mode.upper()}\n")

    # --- Start recording ---
    input(">> Press [ENTER] to START recording...")
    is_recording = True
    mic_chunks = []
    sys_chunks = []

    threads = record_audio(mic_dev, monitor_dev, mode)

    input(">> RECORDING... Press [ENTER] to STOP and Process.\n")
    is_recording = False

    for t in threads:
        t.join(timeout=3)

    # --- Transcribe ---
    transcript = save_and_transcribe(mode)

    if transcript:
        # --- Summarize ---
        minutes = generate_minutes(transcript)

        print("\n================ MEETING MINUTES ================\n")
        print(minutes)
        print("\n=================================================")

        # --- Save ---
        filename = f"Meeting_Minutes_{time.strftime('%Y%m%d_%H%M%S')}.md"
        with open(filename, "w") as f:
            f.write(minutes)
        print(f"\n[*] Success: Minutes saved locally to {filename}")
    else:
        print("[!] No transcript generated — nothing to summarize.")


if __name__ == "__main__":
    # Handy flag: python transcriber.py --list-devices
    if "--list-devices" in sys.argv:
        list_audio_devices()
        sys.exit(0)

    main()