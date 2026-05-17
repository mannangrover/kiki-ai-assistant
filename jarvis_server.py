"""
Jarvis Voice Assistant -- Phase 1 Flask Server
===============================================
Receives a JSON POST with a "message" field,
sends it to Groq (llama-3.3-70b) via OpenAI-compatible API,
and returns the AI reply as JSON.

Usage:
    pip install flask openai python-dotenv
    python jarvis_server.py

Test (PowerShell):
    Invoke-RestMethod -Uri http://127.0.0.1:5000/chat `
        -Method POST -ContentType "application/json" `
        -Body '{"message": "Hello Jarvis"}'
"""

import os
from flask import Flask, request, jsonify
from openai import OpenAI
from dotenv import load_dotenv

# -- Load environment variables from .env --------------------------------
load_dotenv()

app = Flask(__name__)

# -- Groq client (OpenAI-compatible endpoint) ----------------------------
client = OpenAI(
    api_key=os.getenv("GROQ_API_KEY"),
    base_url="https://api.groq.com/openai/v1",
)

# -- Model ---------------------------------------------------------------
MODEL = "llama-3.3-70b-versatile"

# -- System prompt: Jarvis personality -----------------------------------
SYSTEM_PROMPT = (
    "You are Jarvis, a witty and helpful voice assistant. "
    "Keep replies to 1-2 sentences, no markdown, no bullet points. "
    "Respond as if speaking aloud."
)


@app.route("/chat", methods=["POST"])
def chat():
    """
    POST /chat
    Body:    { "message": "user text" }
    Returns: { "reply":   "Jarvis reply" }
    """
    # -- Validate request ------------------------------------------------
    data = request.get_json(silent=True)
    if not data or "message" not in data:
        return jsonify({"error": "Missing 'message' field in JSON body"}), 400

    user_message = data["message"].strip()
    if not user_message:
        return jsonify({"error": "Message cannot be empty"}), 400

    # -- Call Groq -------------------------------------------------------
    try:
        response = client.chat.completions.create(
            model=MODEL,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user",   "content": user_message},
            ],
            max_tokens=150,
            temperature=0.7,
        )
        reply = response.choices[0].message.content.strip()
        print(f"[Jarvis] User : {user_message}")
        print(f"[Jarvis] Reply: {reply}")
        return jsonify({"reply": reply})

    except Exception as e:
        print(f"[ERROR] Groq API call failed: {e}")
        return jsonify({"error": f"Groq error: {str(e)}"}), 500


@app.route("/health", methods=["GET"])
def health():
    """GET /health -- quick liveness check."""
    return jsonify({"status": "ok", "service": "jarvis-phase1", "model": MODEL})


# -- Run server ----------------------------------------------------------
if __name__ == "__main__":
    if not os.getenv("GROQ_API_KEY"):
        print("[ERROR] GROQ_API_KEY not set! Add it to your .env file.")
        exit(1)

    print("[OK] Jarvis Phase 1 server starting on http://0.0.0.0:5000")
    print(f"[OK] Using model: {MODEL}")
    # 0.0.0.0 so ESP32 on the same WiFi network can reach this PC
    app.run(host="0.0.0.0", port=5000, debug=True)
