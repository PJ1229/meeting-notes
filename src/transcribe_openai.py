from __future__ import annotations

from pathlib import Path
from openai import OpenAI


def transcribe_with_openai(audio_path: Path, language: str | None = "en") -> str:
    """
    Uploads audio to OpenAI speech-to-text and returns transcript text.
    """
    client = OpenAI()

    with audio_path.open("rb") as f:
        tx = client.audio.transcriptions.create(
            model="whisper-1",
            file=f,
            language=language or None,
            # You can also set response_format="text" (SDK behavior varies by version)
        )

    # Most SDK versions return an object with .text
    text = getattr(tx, "text", None)
    if isinstance(text, str) and text.strip():
        return text.strip()

    # fallback if response differs
    return str(tx).strip()
