# Meeting Notes Generator

CLI tool to:
1. Transcribe a meeting audio file (.m4a, .mp3, .wav)
2. Summarize it into clean, structured meeting notes

Supports:
- Local Whisper (runs on your machine)
- OpenAI Whisper API (simpler + consistent)
- Live AI notes from Zoom's live transcript (clipboard or file)
- Screen-grab context for OBS videos (pull frames at confusing transcript
  segments and describe them with a vision model)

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

## OBS meeting videos → transcript + screen context

For OBS recordings (`.mp4`), transcribe locally and auto-pull screen grabs
where the transcript looks confusing (screen-share talk, "look at this",
inaudible spots). Each grab is described by a vision model and saved next to
the transcript.

```bash
cd src
python cli.py ~/Documents/obs/meeting.mp4 --method local --screen-context
```

Outputs (in `outputs/`):
- `<stamp>_<title>.transcript.txt`
- `<stamp>_<title>.screen_context.md`  (vision descriptions of grabbed frames)
- `<stamp>_<title>_ctx_*.png`          (the frames themselves)

Standalone modes:

```bash
# One timestamp (MM:SS)
python screen_context.py --video ~/Documents/obs/meeting.mp4 --at 12:34

# Auto-scan an existing transcript
python screen_context.py --video ~/Documents/obs/meeting.mp4 \
  --transcript outputs/xx.transcript.txt

# Contact sheet: frames every 3 min, no vision calls
python screen_context.py --video ~/Documents/obs/meeting.mp4 --contact-sheet
```
