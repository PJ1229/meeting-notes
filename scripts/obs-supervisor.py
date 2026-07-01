#!/usr/bin/env python3
from __future__ import annotations

import argparse
import signal
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
VENV_PYTHON = REPO_ROOT / ".venv" / "bin" / "python"
WATCH_SCRIPT = REPO_ROOT / "src" / "watch_obs.py"
LOG_PATH = REPO_ROOT / "obs-watcher.log"

_shutdown = False


def _handle_signal(signum: int, _frame: object) -> None:
    global _shutdown
    _shutdown = True


def obs_is_running() -> bool:
    return subprocess.run(["pgrep", "-x", "OBS"], capture_output=True).returncode == 0


def start_watcher(method: str, local_model: str) -> subprocess.Popen[str]:
    cmd = [
        str(VENV_PYTHON),
        str(WATCH_SCRIPT),
        "--method",
        method,
        "--local-model",
        local_model,
    ]
    log = LOG_PATH.open("a", encoding="utf-8")
    log.write(f"\n--- watcher started {time.strftime('%Y-%m-%d %H:%M:%S')} ---\n")
    log.flush()
    return subprocess.Popen(
        cmd,
        cwd=REPO_ROOT,
        stdout=log,
        stderr=subprocess.STDOUT,
        text=True,
    )


def stop_watcher(proc: subprocess.Popen[str] | None) -> None:
    if proc is None or proc.poll() is not None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=15)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=5)


def supervise(*, method: str, local_model: str, poll_seconds: float = 3.0) -> int:
    if not VENV_PYTHON.exists():
        print(f"Missing venv: {VENV_PYTHON}", file=sys.stderr)
        return 1
    if not WATCH_SCRIPT.exists():
        print(f"Missing watcher: {WATCH_SCRIPT}", file=sys.stderr)
        return 1

    signal.signal(signal.SIGTERM, _handle_signal)
    signal.signal(signal.SIGINT, _handle_signal)

    watcher: subprocess.Popen[str] | None = None
    obs_was_running = False

    with LOG_PATH.open("a", encoding="utf-8") as log:
        log.write(f"\n=== supervisor started {time.strftime('%Y-%m-%d %H:%M:%S')} ===\n")

    print(f"Supervisor running — will watch obs/ while OBS is open.")
    print(f"Logs: {LOG_PATH}")

    try:
        while not _shutdown:
            running = obs_is_running()

            if running and not obs_was_running:
                print("OBS started — launching folder watcher")
            elif not running and obs_was_running:
                print("OBS quit — stopping folder watcher")

            obs_was_running = running

            if running:
                if watcher is None or watcher.poll() is not None:
                    watcher = start_watcher(method, local_model)
            else:
                stop_watcher(watcher)
                watcher = None

            time.sleep(poll_seconds)
    finally:
        stop_watcher(watcher)

    print("Supervisor stopped.")
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Start the obs folder watcher only while OBS is running."
    )
    parser.add_argument(
        "--method",
        choices=["openai", "local"],
        default="openai",
        help="Transcription method passed to watch_obs.py",
    )
    parser.add_argument("--local-model", default="medium", help="Local Whisper model")
    parser.add_argument("--poll", type=float, default=3.0, help="OBS check interval (seconds)")
    args = parser.parse_args()

    raise SystemExit(supervise(method=args.method, local_model=args.local_model, poll_seconds=args.poll))


if __name__ == "__main__":
    main()
