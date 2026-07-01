from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

from rich import print
from watchdog.events import FileSystemEvent, FileSystemEventHandler
from watchdog.observers import Observer

from cli import load_env
from recording_ops import find_transcript, is_media_file, process_recording

STABLE_SECONDS = 5
POLL_INTERVAL = 1.0
MAX_WAIT_SECONDS = 600


def wait_until_stable(path: Path) -> bool:
    if not path.exists():
        return False

    deadline = time.monotonic() + MAX_WAIT_SECONDS
    last_size = -1
    stable_for = 0.0

    while time.monotonic() < deadline:
        try:
            size = path.stat().st_size
        except FileNotFoundError:
            return False

        if size > 0 and size == last_size:
            stable_for += POLL_INTERVAL
            if stable_for >= STABLE_SECONDS:
                return True
        else:
            stable_for = 0.0
            last_size = size

        time.sleep(POLL_INTERVAL)

    return False


def prompt_action(filename: str) -> str:
    """
    Returns: transcribe_delete | transcribe_keep | skip
    """
    safe_name = filename.replace('"', '\\"')
    script = f'''
        set choice to button returned of (display dialog "New recording detected:\\n{safe_name}" ¬
            with title "Meeting Notes" ¬
            buttons {{"Skip", "Transcribe Only", "Transcribe & Delete"}} ¬
            default button "Transcribe & Delete")
        return choice
    '''
    try:
        proc = subprocess.run(
            ["osascript", "-e", script],
            capture_output=True,
            text=True,
            timeout=300,
        )
        if proc.returncode != 0:
            return "skip"
        choice = proc.stdout.strip()
    except Exception:
        print(f"\nNew recording: {filename}")
        print("  1) Transcribe & Delete")
        print("  2) Transcribe Only")
        print("  3) Skip")
        answer = input("Choice [1/2/3]: ").strip()
        mapping = {"1": "transcribe_delete", "2": "transcribe_keep", "3": "skip"}
        return mapping.get(answer, "skip")

    if choice == "Transcribe & Delete":
        return "transcribe_delete"
    if choice == "Transcribe Only":
        return "transcribe_keep"
    return "skip"


class ObsWatcher(FileSystemEventHandler):
    def __init__(
        self,
        watch_dir: Path,
        outdir: Path,
        *,
        language: str | None,
        method: str,
        local_model: str,
    ) -> None:
        self.watch_dir = watch_dir
        self.outdir = outdir
        self.language = language
        self.method = method
        self.local_model = local_model
        self._seen: set[str] = set()
        self._busy = False

    def _handle_path(self, raw: str) -> None:
        path = Path(raw)
        if not is_media_file(path):
            return

        key = str(path.resolve())
        if key in self._seen or self._busy:
            return

        self._busy = True
        try:
            print(f"[cyan]Detected:[/cyan] {path.name} (waiting for file to finish writing…)")

            if not wait_until_stable(path):
                print(f"[yellow]Skipped {path.name} — file never stabilized[/yellow]")
                return

            if find_transcript(self.outdir, path.stem):
                print(f"[dim]Already transcribed:[/dim] {path.name}")
                self._seen.add(key)
                return

            action = prompt_action(path.name)
            if action == "skip":
                print(f"[dim]Skipped:[/dim] {path.name}")
                self._seen.add(key)
                return

            delete_after = action == "transcribe_delete"
            print(f"[bold]Transcribing {path.name}…[/bold]")

            out_path = process_recording(
                path,
                self.outdir,
                delete_after=delete_after,
                language=self.language,
                method=self.method,
                local_model=self.local_model,
            )
            print(f"[green]✓ Saved:[/green] {out_path}")
            self._seen.add(key)
        except Exception as exc:
            print(f"[red]Failed {path.name}:[/red] {exc}")
        finally:
            self._busy = False

    def on_created(self, event: FileSystemEvent) -> None:
        if not event.is_directory:
            self._handle_path(event.src_path)

    def on_moved(self, event: FileSystemEvent) -> None:
        if not event.is_directory:
            self._handle_path(event.dest_path)


def main() -> None:
    load_env()

    parser = argparse.ArgumentParser(
        description="Watch OBS folder and prompt to transcribe new recordings."
    )
    parser.add_argument(
        "folder",
        nargs="?",
        default="/Users/pjkim/Documents/obs",
        help="Folder to watch (default: ~/Documents/obs)",
    )
    parser.add_argument("--outdir", default="outputs", help="Output folder for transcripts")
    parser.add_argument("--language", default="en", help="Language hint (e.g. en). Use '' to omit.")
    parser.add_argument(
        "--method",
        choices=["openai", "local"],
        default="openai",
        help="Transcription method",
    )
    parser.add_argument("--local-model", default="medium", help="Local Whisper model")
    args = parser.parse_args()

    watch_dir = Path(args.folder).expanduser().resolve()
    if not watch_dir.is_dir():
        raise SystemExit(f"Folder not found: {watch_dir}")

    repo_root = Path(__file__).resolve().parent.parent
    outdir = (repo_root / args.outdir).resolve()
    outdir.mkdir(parents=True, exist_ok=True)
    language = (args.language or "").strip() or None

    handler = ObsWatcher(
        watch_dir,
        outdir,
        language=language,
        method=args.method,
        local_model=args.local_model,
    )
    observer = Observer()
    observer.schedule(handler, str(watch_dir), recursive=False)
    observer.start()

    print(f"[bold green]Watching[/bold green] {watch_dir}")
    print(f"[bold]Transcripts →[/bold] {outdir}")
    print("Press Ctrl+C to stop.\n")

    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        print("\nStopping watcher…")
        observer.stop()
    observer.join()


if __name__ == "__main__":
    main()
