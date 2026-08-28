from __future__ import annotations

from pathlib import Path


def transcribe_with_local_whisper(audio_path: Path, model_name: str = "medium", language: str | None = None) -> str:
    """
    Runs Whisper locally (requires: pip install openai-whisper, and ffmpeg installed).

    `language` matters: without it, Whisper auto-detects from the first ~30s
    of audio and can lock onto the wrong language for the whole file if that
    window is unclear/quiet (e.g. a meeting opening with silence or
    cross-talk) — happened for real on a 24-min English NCAA compliance
    recording that came back entirely in Welsh, real English proper nouns
    (NCAA, NIL, PSA, names) bleeding through as the only recognizable text.
    """
    try:
        import whisper  # type: ignore
    except Exception as e:
        raise RuntimeError(
            "Local Whisper not installed. Run:\n"
            "  pip install openai-whisper torch\n"
            "Also install ffmpeg:\n"
            "  brew install ffmpeg\n"
        ) from e

    model = whisper.load_model(model_name)
    result = model.transcribe(str(audio_path), language=language)
    text = result.get("text", "")
    return (text or "").strip()
