"""
Jarvis Voice Assistant — Unified Server
========================================
Combines:
  1. Wake word detection (OpenWakeWord / ONNX)
  2. Speech-to-Text (Faster-Whisper)
  3. AI Brain (Groq / llama-3.3-70b)

Pipeline:
  ESP32 streams audio → wakeword detected →
  record command (3s) → Whisper STT → Groq AI → response

Usage:
  python jarvis_assistant.py

Endpoints:
  POST /audio        — receives int16 PCM from ESP32
  GET  /diagnostics   — audio health + assistant state
"""

import os
import time
import numpy as np
import soundfile as sf
from flask import Flask, request, jsonify
from openwakeword.model import Model
from faster_whisper import WhisperModel
from openai import OpenAI
from dotenv import load_dotenv

# -- Load environment variables -------------------------------------------
load_dotenv()

app = Flask(__name__)

# =========================================================================
# CONFIGURATION
# =========================================================================

# Wakeword
WAKEWORD_NAME = "alexa"
WAKEWORD_THRESHOLD = 0.02   # lowered — clipped audio gives lower scores
WAKEWORD_COOLDOWN = 3.0     # seconds to wait before re-arming after detection

# Recording (after wakeword)
SAMPLE_RATE = 16000
RECORD_SECONDS = 15.0       # real wall-clock seconds to record
                            # ESP32 sends ~1 packet/sec so 15s wall-clock
                            # gives ~15 packets x 512 samples = ~7680 samples (~0.5s audio)
                            # Speak your FULL question during this window
# NOTE: We use elapsed time, NOT sample count, because ESP32
# sends packets slower than real-time due to HTTP overhead

# Whisper STT
WHISPER_MODEL_SIZE = "small" # small is much more accurate than base
WHISPER_DEVICE = "cpu"       # cpu or cuda
WHISPER_COMPUTE = "int8"     # int8 (fast CPU) or float16 (GPU)

# Groq AI
GROQ_MODEL = "llama-3.3-70b-versatile"
SYSTEM_PROMPT = (
    "You are Jarvis, a witty and helpful voice assistant. "
    "Keep replies to 1-2 sentences, no markdown, no bullet points. "
    "Respond as if speaking aloud."
)

# =========================================================================
# STATE MACHINE
# =========================================================================

class AssistantState:
    LISTENING = "listening"      # waiting for wakeword
    RECORDING = "recording"      # recording user command
    PROCESSING = "processing"    # running STT + AI

state = AssistantState.LISTENING
command_buffer = []         # audio samples during recording
record_start_time = 0.0     # wall-clock time when recording started
last_detection_time = 0.0   # wall-clock time of last wakeword detection

# Diagnostics
chunk_count = 0
last_rms = 0.0
last_peak = 0
last_transcript = ""
last_reply = ""
detection_count = 0

# =========================================================================
# LOAD MODELS
# =========================================================================

print("\n[1/3] Loading wakeword model...")
wakeword_model = Model(inference_framework="onnx")
print("[OK]  Wakeword model loaded")

print("[2/3] Loading Whisper STT model...")
print(f"      Model: {WHISPER_MODEL_SIZE} | Device: {WHISPER_DEVICE}")
whisper_model = WhisperModel(
    WHISPER_MODEL_SIZE,
    device=WHISPER_DEVICE,
    compute_type=WHISPER_COMPUTE,
)
print("[OK]  Whisper model loaded")

print("[3/3] Connecting to Groq AI...")
groq_client = OpenAI(
    api_key=os.getenv("GROQ_API_KEY"),
    base_url="https://api.groq.com/openai/v1",
)
print(f"[OK]  Groq connected ({GROQ_MODEL})")
print("\n" + "=" * 50)
print("  JARVIS ASSISTANT — READY")
print("  Say the wakeword, then speak your command")
print("=" * 50 + "\n")


# =========================================================================
# CORE FUNCTIONS
# =========================================================================

def transcribe_audio(audio_samples):
    """Run Whisper STT on audio samples (int16 numpy array)."""
    # Convert int16 to float32 normalized [-1.0, 1.0]
    audio_float = audio_samples.astype(np.float32) / 32768.0

    # Save temp WAV for Whisper
    temp_path = "command_audio.wav"
    sf.write(temp_path, audio_float, SAMPLE_RATE)

    # Transcribe
    segments, info = whisper_model.transcribe(
        temp_path,
        language="en",
        beam_size=5,
        vad_filter=True,  # filter out silence
    )

    # Collect all segments
    text = " ".join([seg.text.strip() for seg in segments])
    return text.strip()


def ask_jarvis(user_text):
    """Send text to Groq AI and get Jarvis's response."""
    try:
        response = groq_client.chat.completions.create(
            model=GROQ_MODEL,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_text},
            ],
            max_tokens=150,
            temperature=0.7,
        )
        return response.choices[0].message.content.strip()
    except Exception as e:
        print(f"[ERROR] Groq API: {e}")
        return f"Sorry, I encountered an error: {str(e)}"


# =========================================================================
# AUDIO ENDPOINT
# =========================================================================

@app.route("/audio", methods=["POST"])
def audio():
    global state, command_buffer, record_start_time
    global chunk_count, last_rms, last_peak
    global last_transcript, last_reply, detection_count, last_detection_time

    try:
        # Parse incoming int16 PCM audio
        audio_bytes = request.data
        audio_int16 = np.frombuffer(audio_bytes, dtype=np.int16)

        # -- Diagnostics --
        chunk_count += 1
        peak = int(np.max(np.abs(audio_int16)))
        rms = float(np.sqrt(np.mean(
            audio_int16.astype(np.float32) ** 2
        )))
        last_rms = rms
        last_peak = peak

        # ============================================================
        # STATE: LISTENING — run wakeword detection
        # ============================================================
        if state == AssistantState.LISTENING:

            prediction = wakeword_model.predict(audio_int16)
            score = prediction[WAKEWORD_NAME]

            # Enforce cooldown to prevent immediate re-triggering
            since_last = time.time() - last_detection_time
            if score > WAKEWORD_THRESHOLD and since_last > WAKEWORD_COOLDOWN:
                # WAKEWORD DETECTED!
                state = AssistantState.RECORDING
                command_buffer = []
                record_start_time = time.time()
                last_detection_time = time.time()
                detection_count += 1

                print("\n" + "=" * 40)
                print(f"  *** WAKEWORD DETECTED *** (#{detection_count})")
                print(f"  Score: {score:.4f}")
                print(f"  Recording {RECORD_SECONDS}s of audio...")
                print("=" * 40)

                return jsonify({"status": "wakeword_detected"}), 200

            # Log every ~8 chunks
            if chunk_count % 8 == 0:
                print(
                    f"[IDLE] chunk={chunk_count} "
                    f"peak={peak} rms={rms:.0f} "
                    f"score={score:.5f}"
                )

            return "OK", 200

        # ============================================================
        # STATE: RECORDING — buffer audio for N seconds
        # ============================================================
        elif state == AssistantState.RECORDING:

            command_buffer.extend(audio_int16.tolist())
            elapsed = time.time() - record_start_time

            # Show recording progress every ~0.5s
            if chunk_count % 8 == 0:
                pct = min(100, int(elapsed / RECORD_SECONDS * 100))
                print(f"  [REC] {elapsed:.1f}s / {RECORD_SECONDS}s | "
                      f"{pct}% | samples={len(command_buffer)}")

            # Stop recording after RECORD_SECONDS of real wall-clock time
            if elapsed >= RECORD_SECONDS:

                state = AssistantState.PROCESSING
                print(f"\n  [REC] Done! Captured "
                      f"{len(command_buffer)} samples")

                # -- Process in this request --
                audio_array = np.array(
                    command_buffer,
                    dtype=np.int16
                )

                # Save the command audio
                sf.write(
                    "last_command.wav",
                    audio_array,
                    SAMPLE_RATE,
                    subtype='PCM_16'
                )

                # Step 1: Speech-to-Text
                print("\n  [STT] Transcribing with Whisper...")
                transcript = transcribe_audio(audio_array)
                last_transcript = transcript
                print(f"  [STT] You said: \"{transcript}\"")

                if not transcript or len(transcript.strip()) < 2:
                    print("  [STT] No speech detected")
                    state = AssistantState.LISTENING
                    command_buffer = []
                    return jsonify({
                        "status": "no_speech",
                        "message": "I didn't catch that."
                    }), 200

                # Step 2: AI Response
                print(f"\n  [AI]  Asking Jarvis...")
                reply = ask_jarvis(transcript)
                last_reply = reply

                print(f"  [AI]  Jarvis: \"{reply}\"")
                print("\n" + "=" * 40)
                print("  Listening for wakeword again...")
                print("=" * 40 + "\n")

                # Reset state
                state = AssistantState.LISTENING
                command_buffer = []

                return jsonify({
                    "status": "response",
                    "transcript": transcript,
                    "reply": reply
                }), 200

            return jsonify({"status": "recording"}), 200

        # ============================================================
        # STATE: PROCESSING — still processing, tell ESP32 to wait
        # ============================================================
        elif state == AssistantState.PROCESSING:
            return jsonify({"status": "processing"}), 200

    except Exception as e:
        print(f"[ERROR] {e}")
        import traceback
        traceback.print_exc()

        # Reset state on error
        state = AssistantState.LISTENING
        command_buffer = []
        return "ERROR", 500


# =========================================================================
# DIAGNOSTICS ENDPOINT
# =========================================================================

@app.route("/diagnostics", methods=["GET"])
def diagnostics():
    return jsonify({
        "status": "ok",
        "assistant_state": state,
        "chunks_received": chunk_count,
        "last_rms": round(last_rms, 1),
        "last_peak": last_peak,
        "rms_health": (
            "GOOD" if last_rms > 100
            else "LOW" if last_rms > 10
            else "SILENT"
        ),
        "wakeword": WAKEWORD_NAME,
        "wakeword_threshold": WAKEWORD_THRESHOLD,
        "detection_count": detection_count,
        "last_transcript": last_transcript,
        "last_reply": last_reply,
        "whisper_model": WHISPER_MODEL_SIZE,
        "ai_model": GROQ_MODEL,
    })


# =========================================================================
# MAIN
# =========================================================================

if __name__ == "__main__":

    if not os.getenv("GROQ_API_KEY"):
        print("[ERROR] GROQ_API_KEY not set!")
        print("        Add it to phase1_server/.env")
        exit(1)

    print("[OK] Starting Jarvis Assistant Server...")
    print("[OK] Endpoints:")
    print("     POST /audio       - ESP32 audio stream")
    print("     GET  /diagnostics - health check")

    app.run(
        host="0.0.0.0",
        port=5000,
        debug=False,   # disable debug to avoid double-loading models
        threaded=True,
    )
