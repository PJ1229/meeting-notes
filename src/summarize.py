from __future__ import annotations

from openai import OpenAI

from chunking import chunk_text


SYSTEM_STYLE = (
    "You are a sharp meeting-notes assistant.\n"
    "Write like an operator: concise, specific, no fluff.\n"
    "If something is unclear or missing, say so.\n"
)

LIVE_TEMPLATE = """# {title} (live)

## Right now
(1–2 sentences on the latest discussion)

## Key points so far

## Decisions

## Action items

## Open questions
"""

FINAL_TEMPLATE = """# {title}

## TL;DR (2–4 bullets)

## Decisions

## Action Items (owner + due date if mentioned)

## Key Discussion Points

## Risks / Open Questions

## Notable Quotes (optional — only if really useful)
"""


def update_live_summary(
    previous_summary: str,
    new_transcript: str,
    meeting_title: str,
    model: str = "gpt-4.1-mini",
) -> str:
    """
    Incrementally refresh live notes from new transcript text since the last update.
    """
    client = OpenAI()
    prompt = (
        "You are updating live class/meeting notes.\n"
        "Merge the previous summary with ONLY the new transcript segment.\n"
        "Keep headings exactly as in the template. Be concise and grounded in the text.\n"
        "Do not drop still-relevant bullets from the previous summary.\n\n"
        f"Template:\n{LIVE_TEMPLATE.format(title=meeting_title)}\n\n"
        f"Previous summary:\n{previous_summary or '(none yet)'}\n\n"
        f"New transcript since last update:\n{new_transcript}"
    )
    resp = client.responses.create(
        model=model,
        input=[
            {"role": "system", "content": SYSTEM_STYLE},
            {"role": "user", "content": prompt},
        ],
    )
    return resp.output_text.strip()


def update_live_summary_claude(
    previous_summary: str,
    new_transcript: str,
    meeting_title: str,
    model: str = "claude-sonnet-4-6",
) -> str:
    """Incrementally refresh live notes using the Anthropic API."""
    import anthropic

    client = anthropic.Anthropic()
    prompt = (
        "You are updating live meeting notes.\n"
        "Produce an updated, condensed summary by merging the previous summary "
        "with the new transcript below. Do not just append — actually revise and condense.\n"
        "Keep headings exactly as in the template. Be concise and grounded in the text.\n"
        "Do not drop still-relevant bullets from the previous summary.\n\n"
        f"Template:\n{LIVE_TEMPLATE.format(title=meeting_title)}\n\n"
        f"Previous summary:\n{previous_summary or '(none yet)'}\n\n"
        f"Full transcript so far:\n{new_transcript}"
    )
    msg = client.messages.create(
        model=model,
        max_tokens=1024,
        system=SYSTEM_STYLE,
        messages=[{"role": "user", "content": prompt}],
    )
    return msg.content[0].text.strip()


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
