from __future__ import annotations

from typing import List
import tiktoken


def chunk_text(
    text: str,
    model: str,
    max_tokens: int = 1800,
    overlap_tokens: int = 150,
) -> List[str]:
    """
    Token-based chunking so long transcripts won't blow context.
    """
    enc = tiktoken.encoding_for_model(model)
    tokens = enc.encode(text)

    chunks: List[str] = []
    i = 0
    n = len(tokens)

    while i < n:
        j = min(i + max_tokens, n)
        chunks.append(enc.decode(tokens[i:j]))

        if j >= n:
            break

        i = max(0, j - overlap_tokens)

    return chunks
