from __future__ import annotations

import argparse
from pathlib import Path

from rich import print
from rich.console import Console
from rich.progress import BarColumn, Progress, SpinnerColumn, TextColumn, TimeElapsedColumn

from cli import load_env
from recording_ops import find_transcript, list_media, process_recording

console = Console()


def process_folder(
    folder: Path,
    outdir: Path,
    *,
    language: str | None = "en",
    method: str = "openai",
    local_model: str = "medium",
    dry_run: bool = False,
) -> tuple[int, int, int]:
    transcribed = skipped = 0

    files = list_media(folder)
    if not files:
        print("[yellow]No media files found.[/yellow]")
        return transcribed, skipped, 0

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TextColumn("{task.completed}/{task.total}"),
        TimeElapsedColumn(),
        console=console,
    ) as progress:
        task = progress.add_task("Processing recordings", total=len(files))

        for audio_path in files:
            progress.update(task, description=f"[cyan]{audio_path.name}[/cyan]")

            existing = find_transcript(outdir, audio_path.stem)
            if existing:
                print(f"[dim]Already transcribed → delete:[/dim] {audio_path.name}")
                if not dry_run:
                    audio_path.unlink(missing_ok=True)
                skipped += 1
                progress.advance(task)
                continue

            if dry_run:
                print(f"[yellow]Would transcribe:[/yellow] {audio_path.name}")
                progress.advance(task)
                continue

            try:
                out_path = process_recording(
                    audio_path,
                    outdir,
                    delete_after=True,
                    language=language,
                    method=method,
                    local_model=local_model,
                )
            except Exception as exc:
                print(f"[red]Failed {audio_path.name}:[/red] {exc}")
                progress.advance(task)
                continue

            print(f"[green]✓[/green] {audio_path.name} → {out_path.name}")
            transcribed += 1
            progress.advance(task)

    return transcribed, skipped, 0


def main() -> None:
    load_env()

    parser = argparse.ArgumentParser(description="Transcribe all OBS recordings and clear the folder.")
    parser.add_argument(
        "folder",
        nargs="?",
        default="/Users/pjkim/Documents/obs",
        help="Folder with recordings (default: ~/Documents/obs)",
    )
    parser.add_argument("--outdir", default="outputs", help="Output folder for transcripts")
    parser.add_argument(
        "--language",
        default="en",
        help="Language hint for transcription (e.g. en). Use '' to omit.",
    )
    parser.add_argument("--dry-run", action="store_true", help="List actions without transcribing or deleting")
    parser.add_argument(
        "--method",
        choices=["openai", "local"],
        default="openai",
        help="Transcription method (use local when API quota is exhausted)",
    )
    parser.add_argument(
        "--local-model",
        default="medium",
        help="Local Whisper model when --method local (tiny/base/small/medium/large)",
    )
    args = parser.parse_args()

    folder = Path(args.folder).expanduser().resolve()
    if not folder.is_dir():
        raise SystemExit(f"Folder not found: {folder}")

    repo_root = Path(__file__).resolve().parent.parent
    outdir = (repo_root / args.outdir).resolve()
    outdir.mkdir(parents=True, exist_ok=True)

    language = (args.language or "").strip() or None

    print(f"[bold]Folder:[/bold] {folder}")
    print(f"[bold]Outdir:[/bold] {outdir}")
    print(f"[bold]Files:[/bold] {len(list_media(folder))}")
    if args.dry_run:
        print("[yellow]Dry run — no changes will be made.[/yellow]")

    transcribed, skipped, _ = process_folder(
        folder,
        outdir,
        language=language,
        method=args.method,
        local_model=args.local_model,
        dry_run=args.dry_run,
    )

    print(
        f"\n[bold green]Done.[/bold green] "
        f"Transcribed: {transcribed}, already done (deleted): {skipped}"
    )


if __name__ == "__main__":
    main()
