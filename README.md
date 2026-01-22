# Meeting Notes Generator

CLI tool to:
1. Transcribe a meeting audio file (.m4a, .mp3, .wav)
2. Summarize it into clean, structured meeting notes

Supports:
- Local Whisper (runs on your machine)
- OpenAI Whisper API (simpler + consistent)

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
