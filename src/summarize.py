from __future__ import annotations

from openai import OpenAI

from chunking import chunk_text


SYSTEM_STYLE = (
    "You are a sharp meeting-notes assistant.\n"
    "Write like an operator: concise, specific, no fluff.\n"
    "If something is unclear or missing, say so.\n"
)

FINAL_TEMPLATE = """# {title}

## TL;DR (2–4 bullets)

## Decisions

## Action Items (owner + due date if mentioned)

## Key Discussion Points

## Risks / Open Questions

## Notable Quotes (optional — only if really useful)
"""


def summarize_transcript(transcript: str, meeting_title: str, model: str = "gpt-4.1-mini") -> str:
    client = OpenAI()

    # If short enough, do one-pass summary
    chunks = chunk_text(transcript, model=model, max_tokens=1800, overlap_tokens=150)
    if len(chunks) == 1:
        prompt = (
            f"Fill out this markdown template exactly (keep headings). "
            f"Be specific and grounded in the transcript.\n\n"
            f"Template:\n{FINAL_TEMPLATE.format(title=meeting_title)}\n\n"
            f"Transcript:\n{transcript}"
        )
        resp = client.responses.create(
            model=model,
            input=[
                {"role": "system", "content": SYSTEM_STYLE},
                {"role": "user", "content": prompt},
            ],
        )
        return resp.output_text.strip()

    # Map step: summarize each chunk
    partials: list[str] = []
    for idx, ch in enumerate(chunks, start=1):
        chunk_prompt = (
            f"Chunk {idx}/{len(chunks)}.\n"
            "Extract:\n"
            "- key points (bullets)\n"
            "- decisions (bullets)\n"
            "- action items (owner + due date if mentioned)\n"
            "- risks/open questions\n\n"
            f"Text:\n{ch}"
        )
        r = client.responses.create(
            model=model,
            input=[
                {"role": "system", "content": SYSTEM_STYLE},
                {"role": "user", "content": chunk_prompt},
            ],
        )
        partials.append(r.output_text.strip())

    # Reduce step: merge partials into final notes
    reduce_prompt = (
        f"Combine these chunk summaries into final meeting notes.\n"
        f"Fill out this template exactly (keep headings):\n\n"
        f"{FINAL_TEMPLATE.format(title=meeting_title)}\n\n"
        "Chunk summaries:\n"
        + "\n\n---\n\n".join(partials)
    )

    final = client.responses.create(
        model=model,
        input=[
            {"role": "system", "content": SYSTEM_STYLE},
            {"role": "user", "content": reduce_prompt},
        ],
    )
    return final.output_text.strip()
