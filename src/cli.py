from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv
from rich import print
from rich.console import Console
from rich.live import Live
from rich.spinner import Spinner

from transcribe_openai import transcribe_with_openai
from transcribe_local import transcribe_with_local_whisper
from summarize import summarize_transcript

console = Console()


def load_env() -> None:
    """
    Loads env vars from:
      1) repo_root/.env
      2) repo_root/src/.env
    so you're safe even if your .env is currently inside src/.
    """
    here = Path(__file__).resolve()
    repo_root = here.parent.parent

    candidates = [
        repo_root / ".env",
        repo_root / "src" / ".env",
    ]

    for p in candidates:
        if p.exists():
            load_dotenv(dotenv_path=p)
            return

    load_dotenv()  # fallback (cwd)


def safe_slug(s: str) -> str:
    s = s.strip()
    out = []
    for ch in s:
        if ch.isalnum() or ch in ("-", "_"):
            out.append(ch)
        else:
            out.append("_")
    return "".join(out).strip("_") or "meeting"


def _run_screen_context(video_path: Path, transcript_path: Path, outdir: Path, base: Path) -> None:
    """Pull screen grabs from an OBS video at confusing transcript segments."""
    from screen_context import (
        describe_frame,
        extract_frame,
        find_confusion_spots,
        render_context_md,
        video_duration_seconds,
    )

    try:
        duration = video_duration_seconds(video_path)
    except Exception as exc:
        print(f"[yellow]Screen context skipped (could not read video): {exc}[/yellow]")
        return

    text = transcript_path.read_text(encoding="utf-8")
    spots = find_confusion_spots(text, duration)
    print(f"[bold]Screen context:[/bold] {len(spots)} confusing segment(s) found")

    if not spots:
        return

    entries = []
    for s in spots:
        mm = int(s["timestamp"] // 60)
        ss = int(s["timestamp"] % 60)
        frame = outdir / f"{base.name}_ctx_{mm:02d}m{ss:02d}s.png"
        try:
            extract_frame(video_path, s["timestamp"], frame)
            desc = describe_frame(frame)
        except Exception as exc:
            desc = f"(vision description failed: {exc})"
        entries.append({**s, "frame": frame.name, "description": desc})
        print(f"[green]✓[/green] {mm:02d}:{ss:02d} — {desc[:100]}…")

    ctx_path = base.with_suffix(".screen_context.md")
    ctx_path.write_text(render_context_md(entries), encoding="utf-8")
    print(f"[green]✓ Screen context saved:[/green] {ctx_path}")


def main() -> None:
    load_env()

    parser = argparse.ArgumentParser(
        description="Transcribe a meeting audio file (.m4a) and summarize into structured notes."
    )
    parser.add_argument("audio", type=str, help="Path to .m4a/.mp3/.wav meeting file")
    parser.add_argument(
        "--method",
        choices=["openai", "local"],
        default="openai",
        help="Transcription method: openai = upload audio, local = whisper on your machine",
    )
    parser.add_argument(
        "--local-model",
        type=str,
        default="medium",
        help="Local Whisper model when --method local (tiny/base/small/medium/large). Default: medium",
    )
    parser.add_argument("--outdir", type=str, default="outputs", help="Output folder")
    parser.add_argument("--title", type=str, default=None, help="Meeting title for filenames/heading")
    parser.add_argument(
        "--language",
        type=str,
        default="en",
        help="Optional language hint for transcription (e.g., en). Use '' to omit.",
    )
    parser.add_argument(
        "--summary-model",
        type=str,
        default="gpt-4.1-mini",
        help="Model for summarization (Responses API)",
    )
    parser.add_argument(
        "--no-summary",
        action="store_true",
        help="Only write the transcript (skip summary generation).",
    )
    parser.add_argument(
        "--screen-context",
        action="store_true",
        help="After transcribing, pull screen grabs from the video at confusing "
        "transcript segments and describe them with a vision model (OBS videos).",
    )
    args = parser.parse_args()

    audio_path = Path(args.audio).expanduser().resolve()
    if not audio_path.exists():
        raise SystemExit(f"Audio file not found: {audio_path}")

    repo_root = Path(__file__).resolve().parent.parent
    outdir = (repo_root / args.outdir).resolve()
    outdir.mkdir(parents=True, exist_ok=True)

    title = safe_slug(args.title or audio_path.stem)
    stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    base = outdir / f"{stamp}_{title}"

    print(f"[bold]Audio:[/bold] {audio_path}")
    print(f"[bold]Method:[/bold] {args.method}")
    print(f"[bold]Outdir:[/bold] {outdir}")
    print(f"[bold]Base:[/bold] {base.name}")

    # 1) TRANSCRIBE
    language = (args.language or "").strip() or None
    with Live(
        Spinner("dots", text="Transcribing audio…"),
        console=console,
        refresh_per_second=12,
        transient=True,
    ):
        if args.method == "local":
            transcript = transcribe_with_local_whisper(audio_path, model_name=args.local_model, language=language)
        else:
            transcript = transcribe_with_openai(audio_path, language=language)

    transcript_path = base.with_suffix(".transcript.txt")
    transcript_path.write_text(transcript, encoding="utf-8")
    print(f"[green]✓ Transcript saved:[/green] {transcript_path}")

    if args.screen_context:
        _run_screen_context(audio_path, transcript_path, outdir, base)

    if args.no_summary:
        print("[bold green]Done (transcript only).[/bold green]")
        return

    # 2) SUMMARIZE
    with Live(
        Spinner("dots", text="Summarizing meeting…"),
        console=console,
        refresh_per_second=12,
        transient=True,
    ):
        summary_md = summarize_transcript(
            transcript=transcript,
            meeting_title=(args.title or audio_path.stem),
            model=args.summary_model,
        )

    summary_path = base.with_suffix(".summary.md")
    summary_path.write_text(summary_md, encoding="utf-8")
    print(f"[green]✓ Summary saved:[/green] {summary_path}")

    print("[bold green]Done.[/bold green]")


if __name__ == "__main__":
    main()
