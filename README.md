# Meeting Notes Generator

CLI tool to:
1. Transcribe a meeting audio file (.m4a, .mp3, .wav)
2. Summarize it into clean, structured meeting notes

Supports:
- Local Whisper (runs on your machine)
- OpenAI Whisper API (simpler + consistent)
- Live AI notes from Zoom's live transcript (clipboard or file)

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

## Live class notes (Zoom transcript → AI summary)

Zoom gives you the words; this tool turns them into rolling notes.

1. In Zoom: enable **Live Transcript** (host may need to allow it).
2. Open the transcript panel during class.
3. In a terminal:

```bash
source .venv/bin/activate
cd src
python live_summarize.py --title "EECS 280"
```

4. Every few minutes: **Cmd+A** in the Zoom transcript panel → **Cmd+C**.
5. Open `outputs/*_live_summary.md` in Cursor — it updates every ~45s when enough new text was copied.

**File mode** (paste into a text file instead of clipboard):

```bash
python live_summarize.py --mode file --transcript ../outputs/class.txt --title "EECS 280"
```

Options: `--interval 60` (seconds between updates), `--min-chars 200`.
