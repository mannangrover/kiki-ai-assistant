from flask import Flask, request
from openwakeword.model import Model
import numpy as np

app = Flask(__name__)

# Force ONNX backend
model = Model(
    inference_framework="onnx"
)

print("\n[OK] Wake word model loaded\n")

THRESHOLD = 0.12

@app.route("/audio", methods=["POST"])
def audio():

    try:

        audio_bytes = request.data

        audio = np.frombuffer(
            audio_bytes,
            dtype=np.int16
        )

        audio = audio.astype(np.float32)

        prediction = model.predict(audio)

        print(prediction)

        jarvis_score = prediction["alexa"]

        print(f"Jarvis Score: {jarvis_score}")

        if jarvis_score > 0.015:

            print("\n🔥 JARVIS DETECTED 🔥\n")
        return "OK", 200

    except Exception as e:

        print("ERROR:", e)

        return "ERROR", 500


if __name__ == "__main__":

    print("[OK] Starting wake word server...")

    app.run(
        host="0.0.0.0",
        port=5000,
        debug=True
    )