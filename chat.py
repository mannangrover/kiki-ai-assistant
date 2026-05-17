"""
Jarvis Terminal Chat Client
============================
Type your message, hit Enter, get Jarvis's reply.
Type 'quit' or 'exit' to stop.

Usage:
    python chat.py
"""

import requests

SERVER = "http://127.0.0.1:5000/chat"

print("=" * 45)
print("  JARVIS — Terminal Chat (type 'exit' to quit)")
print("=" * 45)

while True:
    try:
        user_input = input("\nYou: ").strip()
    except (KeyboardInterrupt, EOFError):
        print("\n[Jarvis] Goodbye!")
        break

    if not user_input:
        continue
    if user_input.lower() in ("exit", "quit", "bye"):
        print("[Jarvis] Goodbye!")
        break

    try:
        response = requests.post(SERVER, json={"message": user_input}, timeout=15)
        data = response.json()

        if "reply" in data:
            print(f"Jarvis: {data['reply']}")
        else:
            print(f"[ERROR] {data.get('error', 'Unknown error')}")

    except requests.exceptions.ConnectionError:
        print("[ERROR] Cannot reach server. Is jarvis_server.py running?")
    except Exception as e:
        print(f"[ERROR] {e}")
