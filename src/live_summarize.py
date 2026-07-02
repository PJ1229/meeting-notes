from __future__ import annotations

import argparse
import subprocess
import time
from datetime import datetime
from pathlib import Path

from rich import print
from rich.console import Console
from rich.live import Live
from rich.spinner import Spinner

from cli import load_env, safe_slug
from summarize import update_live_summary

console = Console()


def read_clipboard() -> str:
    proc = subprocess.run(["pbpaste"], capture_output=True, text=True)
    return (proc.stdout or "").strip()


def new_transcript_segment(previous: str, current: str) -> str:
    """Return text added since the last full transcript snapshot."""
    current = current.strip()
    previous = previous.strip()
    if not current:
        return ""
    if not previous:
        return current
    if current.startswith(previous):
        return current[len(previous) :].strip()
    if previous in current:
        return current[current.index(previous) + len(previous) :].strip()
    # Transcript was reset or edited — summarize the whole thing once.
    return current


def run_update(
    *,
    title: str,
    transcript_path: Path,
    summary_path: Path,
    model: str,
    previous_summary: str,
    previous_transcript: str,
    current_transcript: str,
) -> tuple[str, str]:
    segment = new_transcript_segment(previous_transcript, current_transcript)
    if not segment.strip():
        return previous_summary, previous_transcript

    transcript_path.write_text(current_transcript, encoding="utf-8")

    with Live(
        Spinner("dots", text="Updating live summary…"),
        console=console,
        refresh_per_second=12,
        transient=True,
    ):
        summary = update_live_summary(
            previous_summary=previous_summary,
            new_transcript=segment,
            meeting_title=title,
            model=model,
        )

    summary_path.write_text(summary, encoding="utf-8")
    return summary, current_transcript


def main() -> None:
    load_env()

    parser = argparse.ArgumentParser(
        description=(
            "Live AI notes from a growing transcript. "
            "Use with Zoom Live Transcript: copy the panel into a file or clipboard."
        )
    )
    parser.add_argument("--title", default="Class", help="Meeting/class title")
    parser.add_argument(
        "--mode",
        choices=["file", "clipboard"],
        default="clipboard",
        help="file = watch a .txt file; clipboard = poll macOS clipboard (default)",
    )
    parser.add_argument(
        "--transcript",
        type=str,
        default=None,
        help="Transcript file to watch/append (default: outputs/live_transcript.txt)",
    )
    parser.add_argument(
        "--summary",
        type=str,
        default=None,
        help="Live summary output (default: outputs/live_summary.md)",
    )
    parser.add_argument(
        "--interval",
        type=float,
        default=45.0,
        help="Minimum seconds between AI updates (default: 45)",
    )
    parser.add_argument(
        "--min-chars",
        type=int,
        default=150,
        help="Minimum new characters before calling the API (default: 150)",
    )
    parser.add_argument("--model", default="gpt-4.1-mini", help="Summarization model")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parent.parent
    outdir = (repo_root / "outputs").resolve()
    outdir.mkdir(parents=True, exist_ok=True)

    stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    slug = safe_slug(args.title)
    transcript_path = Path(args.transcript or outdir / f"{stamp}_{slug}.live_transcript.txt")
    summary_path = Path(args.summary or outdir / f"{stamp}_{slug}.live_summary.md")

    transcript_path.touch(exist_ok=True)
    if not summary_path.exists():
        summary_path.write_text(f"# {args.title} (live)\n\n_Waiting for transcript…_\n", encoding="utf-8")

    previous_transcript = transcript_path.read_text(encoding="utf-8")
    previous_summary = summary_path.read_text(encoding="utf-8")
    last_clipboard = read_clipboard() if args.mode == "clipboard" else ""
    last_update = 0.0
    pending_transcript = previous_transcript

    print(f"[bold]Mode:[/bold] {args.mode}")
    print(f"[bold]Transcript:[/bold] {transcript_path}")
    print(f"[bold]Summary:[/bold] {summary_path}")
    print()
    if args.mode == "clipboard":
        print(
            "[cyan]Zoom workflow:[/cyan] open Live Transcript → select all (Cmd+A) → "
            "copy (Cmd+C) every few minutes.\n"
            "Each copy refreshes the summary. Press Ctrl+C to stop.\n"
        )
    else:
        print(
            "[cyan]File workflow:[/cyan] paste new transcript lines into the file above.\n"
            "Press Ctrl+C to stop.\n"
        )

    try:
        while True:
            if args.mode == "clipboard":
                current = read_clipboard()
                if current and current != last_clipboard:
                    last_clipboard = current
                    pending_transcript = current
            else:
                pending_transcript = transcript_path.read_text(encoding="utf-8")

            segment = new_transcript_segment(previous_transcript, pending_transcript)
            now = time.monotonic()
            ready = (
                len(segment) >= args.min_chars
                and (now - last_update) >= args.interval
            )

            if ready:
                previous_summary, previous_transcript = run_update(
                    title=args.title,
                    transcript_path=transcript_path,
                    summary_path=summary_path,
                    model=args.model,
                    previous_summary=previous_summary,
                    previous_transcript=previous_transcript,
                    current_transcript=pending_transcript,
                )
                last_update = now
                print(f"[green]✓ Updated[/green] {summary_path.name} (+{len(segment)} chars)")

            time.sleep(2)
    except KeyboardInterrupt:
        print(f"\n[bold green]Stopped.[/bold green] Summary: {summary_path}")


if __name__ == "__main__":
    main()
