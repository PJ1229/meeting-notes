from __future__ import annotations

import subprocess
import tempfile
import time
from pathlib import Path

WHISPER_MAX_BYTES = 25 * 1024 * 1024
WHISPER_SUPPORTED = {".flac", ".m4a", ".mp3", ".mp4", ".mpeg", ".mpga", ".oga", ".ogg", ".wav", ".webm"}
SEGMENT_SECONDS = 20 * 60


def _run_ffmpeg(args: list[str]) -> None:
    proc = subprocess.run(
        ["ffmpeg", "-y", *args],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr.strip() or "ffmpeg failed")


def _compress_to_mp3(src: Path, dst: Path, bitrate: str = "64k") -> None:
    _run_ffmpeg(
        [
            "-i",
            str(src),
            "-vn",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-b:a",
            bitrate,
            str(dst),
        ]
    )


def _segment_mp3(src: Path, out_dir: Path) -> list[Path]:
    pattern = out_dir / "part_%03d.mp3"
    _run_ffmpeg(
        [
            "-i",
            str(src),
            "-vn",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-b:a",
            "64k",
            "-f",
            "segment",
            "-segment_time",
            str(SEGMENT_SECONDS),
            str(pattern),
        ]
    )
    return sorted(out_dir.glob("part_*.mp3"))


def prepare_for_whisper(audio_path: Path, work_dir: Path) -> list[Path]:
    """
    Return one or more audio paths suitable for the OpenAI Whisper API (<= 25 MB each).
    """
    ext = audio_path.suffix.lower()
    size = audio_path.stat().st_size

    if ext in WHISPER_SUPPORTED and size <= WHISPER_MAX_BYTES:
        return [audio_path]

    mp3 = work_dir / "audio.mp3"
    _compress_to_mp3(audio_path, mp3)

    if mp3.stat().st_size <= WHISPER_MAX_BYTES:
        return [mp3]

    low = work_dir / "audio_low.mp3"
    _compress_to_mp3(audio_path, low, bitrate="32k")
    if low.stat().st_size <= WHISPER_MAX_BYTES:
        return [low]

    segments_dir = work_dir / "segments"
    segments_dir.mkdir(parents=True, exist_ok=True)
    parts = _segment_mp3(audio_path, segments_dir)
    if not parts:
        raise RuntimeError(f"Could not split audio: {audio_path}")
    return parts


def temp_work_dir() -> Path:
    return Path(tempfile.mkdtemp(prefix="meeting-notes-"))


def ensure_downloaded(path: Path, timeout_s: int = 600) -> None:
    """
    Materialize iCloud-evicted files before ffmpeg/whisper reads them.
    """
    subprocess.run(
        ["/usr/bin/brctl", "download", str(path)],
        capture_output=True,
        text=True,
    )

    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        proc = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "default=noprint_wrappers=1:nokey=1",
                str(path),
            ],
            capture_output=True,
            text=True,
            timeout=120,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return
        time.sleep(5)

    raise RuntimeError(f"Timed out waiting for file to download: {path}")
