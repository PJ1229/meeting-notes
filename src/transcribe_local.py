from __future__ import annotations

from pathlib import Path


def transcribe_with_local_whisper(audio_path: Path, model_name: str = "medium") -> str:
    """
    Runs Whisper locally (requires: pip install openai-whisper, and ffmpeg installed).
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
    result = model.transcribe(str(audio_path))
    text = result.get("text", "")
    return (text or "").strip()
