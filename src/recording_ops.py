from __future__ import annotations

import shutil
from datetime import datetime
from pathlib import Path

from audio_prep import ensure_downloaded, prepare_for_whisper, temp_work_dir
from cli import safe_slug
from transcribe_local import transcribe_with_local_whisper
from transcribe_openai import transcribe_with_openai

MEDIA_EXTS = {".mp4", ".mov", ".avi", ".m4a", ".mp3", ".wav", ".webm", ".flac", ".mpeg", ".mpga"}


def is_media_file(path: Path) -> bool:
    return path.is_file() and path.suffix.lower() in MEDIA_EXTS


def find_transcript(outdir: Path, stem: str) -> Path | None:
    slug = safe_slug(stem)
    matches = sorted(outdir.glob(f"*_{slug}.transcript.txt"))
    if matches:
        return matches[-1]
    exact = outdir / f"{slug}.transcript.txt"
    if exact.exists():
        return exact
    return None


def list_media(folder: Path) -> list[Path]:
    files = [p for p in folder.iterdir() if is_media_file(p)]
    return sorted(files, key=lambda p: p.name)


def transcribe_file(
    audio_path: Path,
    language: str | None,
    *,
    method: str = "openai",
    local_model: str = "medium",
) -> str:
    ensure_downloaded(audio_path)

    if method == "local":
        return transcribe_with_local_whisper(audio_path, model_name=local_model, language=language)

    work_dir = temp_work_dir()
    try:
        parts = prepare_for_whisper(audio_path, work_dir)
        texts: list[str] = []
        for part in parts:
            try:
                text = transcribe_with_openai(part, language=language)
            except Exception as exc:
                if "insufficient_quota" in str(exc).lower() or "429" in str(exc):
                    return transcribe_with_local_whisper(audio_path, model_name=local_model, language=language)
                raise
            if text.strip():
                texts.append(text.strip())
        return "\n\n".join(texts)
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


def save_transcript(audio_path: Path, transcript: str, outdir: Path) -> Path:
    stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    slug = safe_slug(audio_path.stem)
    out_path = outdir / f"{stamp}_{slug}.transcript.txt"
    out_path.write_text(transcript, encoding="utf-8")
    return out_path


def process_recording(
    audio_path: Path,
    outdir: Path,
    *,
    delete_after: bool,
    language: str | None = "en",
    method: str = "openai",
    local_model: str = "medium",
) -> Path:
    audio_path = audio_path.expanduser().resolve()
    outdir = outdir.resolve()
    outdir.mkdir(parents=True, exist_ok=True)

    existing = find_transcript(outdir, audio_path.stem)
    if existing:
        if delete_after and audio_path.exists():
            audio_path.unlink()
        return existing

    transcript = transcribe_file(
        audio_path,
        language=language,
        method=method,
        local_model=local_model,
    )
    out_path = save_transcript(audio_path, transcript, outdir)

    if delete_after and audio_path.exists():
        audio_path.unlink()

    return out_path
