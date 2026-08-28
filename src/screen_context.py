"""Screen-grab context for OBS meeting recordings.

When a transcript segment is confusing (inaudible, screen-share talk, "look at
this"), pull a frame from the OBS video around that point and describe it with
a vision model, so the meeting notes get the visual context the audio missed.

CLI examples:
    # Describe one timestamp (MM:SS or seconds)
    python screen_context.py --video ~/Documents/obs/meeting.mp4 --at 12:34

    # Auto-scan a transcript for confusing segments and describe each
    python screen_context.py --video ~/Documents/obs/meeting.mp4 --transcript outputs/xx.transcript.txt --outdir outputs

    # Extract a contact sheet of frames every N minutes (no vision call)
    python screen_context.py --video ~/Documents/obs/meeting.mp4 --contact-sheet --interval 180
"""

from __future__ import annotations

import argparse
import base64
import subprocess
from datetime import datetime
from pathlib import Path

from rich import print

from cli import load_env

CONFUSION_MARKERS = [
    "inaudible",
    "unclear",
    "can you see",
    "do you see",
    "you see this",
    "look at this",
    "look at the",
    "on my screen",
    "share my screen",
    "screen share",
    "let me share",
    "zoom in",
    "this part",
    "this one here",
    "right here",
    "this section",
    "this slide",
    "this drawing",
    "this diagram",
    "see what i",
    "what does this",
    "check this",
    "here we have",
]

VISION_SYSTEM = (
    "You are extracting visual context from an OBS meeting recording frame. "
    "Describe concisely what is visible on screen: application/window, documents, "
    "diagrams, tables, code, slides, and any text you can read. "
    "Note who appears to be presenting if a webcam is visible. "
    "If the frame is a desktop with no obvious content, say so. "
    "No speculation beyond what is visible."
)


def _run(cmd: list[str]) -> None:
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr.strip() or "command failed")


def video_duration_seconds(video: Path) -> float:
    proc = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of",
         "default=noprint_wrappers=1:nokey=1", str(video)],
        capture_output=True, text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr.strip() or "ffprobe failed")
    try:
        return float(proc.stdout.strip())
    except ValueError:
        raise RuntimeError("Could not read video duration")


def parse_timestamp(s: str) -> float:
    s = s.strip()
    if ":" in s:
        parts = s.split(":")
        parts = [float(p) for p in parts]
        return sum(p * (60 ** i) for i, p in enumerate(reversed(parts)))
    return float(s)


def extract_frame(video: Path, at_seconds: float, out_png: Path) -> Path:
    out_png = out_png.expanduser().resolve()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    _run([
        "ffmpeg", "-y",
        "-ss", f"{at_seconds:.3f}",
        "-i", str(video),
        "-frames:v", "1",
        "-q:v", "2",
        str(out_png),
    ])
    return out_png


def _image_b64(png: Path) -> str:
    return base64.b64encode(png.read_bytes()).decode()


def describe_frame_openai(png: Path, model: str = "gpt-4.1-mini") -> str:
    from openai import OpenAI
    client = OpenAI()
    data_url = f"data:image/png;base64,{_image_b64(png)}"
    resp = client.responses.create(
        model=model,
        input=[
            {"role": "system", "content": VISION_SYSTEM},
            {"role": "user", "content": [
                {"type": "input_text", "text": "Describe this meeting recording frame."},
                {"type": "input_image", "image_url": data_url},
            ]},
        ],
    )
    return resp.output_text.strip()


def describe_frame_claude(png: Path, model: str = "claude-sonnet-4-6") -> str:
    import anthropic
    client = anthropic.Anthropic()
    msg = client.messages.create(
        model=model,
        max_tokens=1024,
        system=VISION_SYSTEM,
        messages=[{
            "role": "user",
            "content": [
                {"type": "image", "source": {
                    "type": "base64",
                    "media_type": "image/png",
                    "data": _image_b64(png),
                }},
                {"type": "text", "text": "Describe this meeting recording frame."},
            ],
        }],
    )
    return msg.content[0].text.strip()


def describe_frame(png: Path, provider: str = "auto") -> str:
    """provider: auto (OpenAI first, fall back to Anthropic), openai, anthropic."""
    errors = []
    if provider in ("auto", "openai"):
        try:
            return describe_frame_openai(png)
        except Exception as exc:  # quota / network / auth
            errors.append(f"openai: {exc}")
            if provider == "openai":
                raise
    if provider in ("auto", "anthropic"):
        try:
            return describe_frame_claude(png)
        except Exception as exc:
            errors.append(f"anthropic: {exc}")
            if provider == "anthropic":
                raise
    raise RuntimeError("All vision providers failed: " + " | ".join(errors))


def transcript_excerpt_around(transcript: str, ratio: float, window: int = 260) -> str:
    pos = int(len(transcript) * ratio)
    start = max(0, pos - window // 2)
    end = min(len(transcript), pos + window // 2)
    excerpt = transcript[start:end].strip()
    prefix = "…" if start > 0 else ""
    suffix = "…" if end < len(transcript) else ""
    return prefix + excerpt + suffix


def find_confusion_spots(transcript: str, duration: float, min_gap_seconds: float = 90.0) -> list[dict]:
    """Approximate timestamps for confusing segments by char-position ratio."""
    lowered = transcript.lower()
    spots = []
    for marker in CONFUSION_MARKERS:
        start = 0
        while True:
            idx = lowered.find(marker, start)
            if idx == -1:
                break
            ratio = idx / max(1, len(lowered))
            ts = max(0.0, ratio * duration)
            # skip if too close to an already-kept spot
            if not any(abs(ts - s["timestamp"]) < min_gap_seconds for s in spots):
                spots.append({
                    "marker": marker,
                    "timestamp": ts,
                    "excerpt": transcript_excerpt_around(transcript, ratio),
                })
            start = idx + len(marker)
    spots.sort(key=lambda s: s["timestamp"])
    return spots


def render_context_md(entries: list[dict]) -> str:
    lines = ["# Screen context (auto-extracted from OBS video)", ""]
    for i, e in enumerate(entries, 1):
        ts = e["timestamp"]
        mm = int(ts // 60)
        ss = int(ts % 60)
        lines.append(f"## {i}. {mm:02d}:{ss:02d} — marker: “{e['marker']}”")
        lines.append("")
        lines.append("**Transcript around this point:**")
        lines.append("")
        lines.append(f"> {e['excerpt']}")
        lines.append("")
        lines.append("**Screen context:**")
        lines.append("")
        lines.append(e["description"])
        lines.append("")
        if "frame" in e:
            lines.append(f"(frame: {e['frame']})")
            lines.append("")
    return "\n".join(lines)


def main() -> None:
    load_env()
    parser = argparse.ArgumentParser(description="Pull screen grabs from OBS videos to add visual context to meeting notes.")
    parser.add_argument("--video", required=True, help="Path to OBS .mp4/.mkv recording")
    parser.add_argument("--transcript", help="Path to transcript .txt (enables auto confusion-scan)")
    parser.add_argument("--at", help="Timestamp MM:SS or seconds for a single grab")
    parser.add_argument("--outdir", default="outputs", help="Output folder (default: outputs)")
    parser.add_argument("--provider", choices=["auto", "openai", "anthropic"], default="auto")
    parser.add_argument("--contact-sheet", action="store_true", help="Extract frames every N minutes without vision calls")
    parser.add_argument("--interval", type=float, default=180.0, help="Contact-sheet interval in seconds (default 180)")
    args = parser.parse_args()

    video = Path(args.video).expanduser().resolve()
    if not video.exists():
        raise SystemExit(f"Video not found: {video}")

    outdir = Path(args.outdir).expanduser().resolve()
    outdir.mkdir(parents=True, exist_ok=True)
    duration = video_duration_seconds(video)
    print(f"[bold]Video:[/bold] {video} ({duration:.0f}s)")

    if args.contact_sheet:
        t = 0.0
        while t < duration:
            frame = outdir / f"frame_{int(t // 60):02d}m{int(t % 60):02d}s.png"
            extract_frame(video, t, frame)
            print(f"[green]✓[/green] {frame.name}")
            t += args.interval
        return

    if args.at:
        ts = parse_timestamp(args.at)
        frame = outdir / f"frame_{ts:.0f}s.png"
        extract_frame(video, ts, frame)
        print(f"[cyan]Frame:[/cyan] {frame}")
        desc = describe_frame(frame, provider=args.provider)
        print(f"[green]✓ Context:[/green]\n{desc}")
        return

    if not args.transcript:
        raise SystemExit("Provide --transcript for auto scan, --at for one grab, or --contact-sheet.")

    transcript = Path(args.transcript).expanduser().resolve()
    if not transcript.exists():
        raise SystemExit(f"Transcript not found: {transcript}")
    text = transcript.read_text(encoding="utf-8")

    spots = find_confusion_spots(text, duration)
    print(f"[bold]Confusion markers found:[/bold] {len(spots)}")
    if not spots:
        print("[yellow]No confusion markers — nothing to extract.[/yellow]")
        return

    stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    entries = []
    for s in spots:
        mm = int(s["timestamp"] // 60)
        ss = int(s["timestamp"] % 60)
        frame = outdir / f"{stamp}_ctx_{mm:02d}m{ss:02d}s.png"
        extract_frame(video, s["timestamp"], frame)
        try:
            desc = describe_frame(frame, provider=args.provider)
        except Exception as exc:
            desc = f"(vision description failed: {exc})"
        entries.append({**s, "frame": frame.name, "description": desc})
        print(f"[green]✓[/green] {mm:02d}:{ss:02d} — {desc[:100]}…")

    out_md = outdir / f"{stamp}_screen_context.md"
    out_md.write_text(render_context_md(entries), encoding="utf-8")
    print(f"[bold green]Context notes saved:[/bold green] {out_md}")


if __name__ == "__main__":
    main()
