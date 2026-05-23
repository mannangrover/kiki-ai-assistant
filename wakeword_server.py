from flask import Flask, request, jsonify
from openwakeword.model import Model
import numpy as np
import soundfile as sf

app = Flask(__name__)

full_audio = []

# Audio diagnostics
chunk_count = 0
last_rms = 0.0
last_peak = 0

# Load wakeword model
model = Model(
    inference_framework="onnx"
)

print("\n[OK] Wake word model loaded\n")

THRESHOLD = 0.015


@app.route("/audio", methods=["POST"])
def audio():

    global full_audio, chunk_count, last_rms, last_peak

    try:

        # Receive raw audio bytes (int16 PCM)
        audio_bytes = request.data

        # Convert to int16 numpy array
        audio_int16 = np.frombuffer(
            audio_bytes,
            dtype=np.int16
        )

        # === Audio Level Diagnostics ===
        chunk_count += 1
        peak = int(np.max(np.abs(audio_int16)))
        rms = float(np.sqrt(np.mean(
            audio_int16.astype(np.float32) ** 2
        )))
        last_rms = rms
        last_peak = peak

        # Log audio levels every 16 chunks (~1 sec)
        if chunk_count % 16 == 0:
            print(
                f"[AUDIO] chunk={chunk_count} "
                f"peak={peak} rms={rms:.1f} "
                f"samples={len(audio_int16)}"
            )

        # Store audio for WAV saving (as int16)
        full_audio.extend(audio_int16.tolist())

        # Save every ~2 seconds
        if len(full_audio) > 16000 * 2:

            sf.write(
                "test_audio.wav",
                np.array(full_audio, dtype=np.int16),
                16000,
                subtype='PCM_16'
            )

            print(
                f"[WAV] Saved test_audio.wav "
                f"({len(full_audio)} samples)"
            )

            full_audio = []

        # Run wakeword prediction
        prediction = model.predict(audio_int16)

        jarvis_score = prediction["alexa"]

        # Print scores above noise floor
        if jarvis_score > 0.001:
            print(f"Wakeword Score: {jarvis_score:.4f}")

        # Detection threshold
        if jarvis_score > THRESHOLD:
            print("\n*** ALEXA DETECTED ***\n")

        return "OK", 200

    except Exception as e:
        print("ERROR:", e)
        import traceback
        traceback.print_exc()
        return "ERROR", 500


@app.route("/diagnostics", methods=["GET"])
def diagnostics():
    """GET /diagnostics — check audio pipeline health."""
    return jsonify({
        "status": "ok",
        "chunks_received": chunk_count,
        "last_rms": round(last_rms, 1),
        "last_peak": last_peak,
        "audio_buffer_size": len(full_audio),
        "rms_health": (
            "GOOD" if last_rms > 100
            else "LOW" if last_rms > 10
            else "SILENT"
        )
    })


if __name__ == "__main__":

    print("[OK] Starting wake word server...")
    print("[OK] Diagnostics: http://0.0.0.0:5000/diagnostics")

    app.run(
        host="0.0.0.0",
        port=5000,
        debug=True
    )