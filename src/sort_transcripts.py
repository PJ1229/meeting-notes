from __future__ import annotations

import argparse
import re
import shutil
from pathlib import Path

from cli import safe_slug

# (folder_name, keywords, min_score)
CATEGORY_RULES: list[tuple[str, list[str], int]] = [
    (
        "eecs-tutorials",
        [
            "project 3 sillyql",
            "project 4 among us",
            "traveling salesperson",
            "mst lecture",
            "tips and tricks and pitfalls",
            "tutorial video for project",
        ],
        1,
    ),
    (
        "presentations",
        [
            "this is my presentation",
            "presentation on filming",
            "presentation on why you should share",
            "electrical engineering major",
            "find my passion",
        ],
        2,
    ),
    (
        "yc-markup-pitches",
        [
            "ceo of markup",
            "cto of markup",
            "grant patterson",
            "yazaki north america",
            "engineering drawings",
            "tier one automotive",
            "what's up, yc",
        ],
        1,
    ),
    (
        "milieu",
        ["milieu", "as a studio tj", "nathan's gonna hop"],
        1,
    ),
    (
        "film-and-video",
        [
            "filmic",
            "cinematographer",
            "umich football",
            "athletics",
            "videographer",
            "sony",
            "fujifilm",
            "coloring",
            "s-log",
            "fx3",
            "fx6",
            "shooting football",
            "basketball",
        ],
        2,
    ),
    (
        "job-interviews",
        [
            "internship entails",
            "creative video department",
            "pixly",
            "work at a startup",
            "verci",
            "celebrate a little bit last night",
            "interview",
            "office hours",
        ],
        2,
    ),
    (
        "engineering-work",
        [
            "convolute",
            "spot tape",
            "corrugated tube",
            "engineering drawing",
            "layer 20",
            "tie strap",
        ],
        2,
    ),
    (
        "creative-tutorials",
        [
            "after effects",
            "motion designers",
            "paper fly",
            "subscribe and turn on the notification",
            "shape layer",
            "text bubble",
            "click and drag",
            "rename it text",
        ],
        1,
    ),
    (
        "academic-advising",
        [
            "summer term",
            "midterm assignment",
            "recording in progress",
            "course in summer",
            "office hours",
            "professor",
            "lecture",
            "homework",
            "eecs",
            "discussion section",
        ],
        2,
    ),
    (
        "gaming-personal",
        [
            "oh shit",
            "buying clothes",
            "it's on it's on",
            "evil low",
            "my family my home",
        ],
        2,
    ),
    (
        "interview-practice",
        [
            "interviewer so monotone",
            "tell me about yourself",
            "speak less more concise",
            "mock interview",
        ],
        1,
    ),
    (
        "startup-calls",
        [
            "startup",
            "founder",
            "yc",
            "pitch",
            "raised",
            "seed round",
            "product market fit",
        ],
        2,
    ),
]

FILENAME_HINTS: list[tuple[str, list[str]]] = [
    ("eecs-tutorials", ["sillyql", "among_us", "project_3", "project_4"]),
    ("presentations", ["share_your_work", "filming_stuff", "presentation"]),
    ("milieu", ["milieu"]),
    ("creative-tutorials", ["tutorial", "flying_paper", "animation"]),
    ("film-and-video", ["bobby_pj", "green_valley", "athletics"]),
    ("job-interviews", ["verci", "green_valley"]),
]


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower()).strip()


def classify_text(text: str, filename: str) -> str:
    norm = _normalize(text)
    stem = filename.lower()

    if len(norm) < 80 or norm.startswith("transcription(text=''"):
        return "short-clips"

    scores: dict[str, int] = {}
    for folder, keywords, min_score in CATEGORY_RULES:
        hits = sum(1 for kw in keywords if kw in norm)
        if hits >= min_score:
            scores[folder] = hits

    for folder, hints in FILENAME_HINTS:
        if any(h in stem for h in hints):
            scores[folder] = scores.get(folder, 0) + 2

    if scores:
        return max(scores, key=scores.get)

    if len(norm) < 300:
        return "short-clips"

    return "uncategorized"


def related_files(transcript_path: Path) -> list[Path]:
    stem = transcript_path.name.removesuffix(".transcript.txt")
    parent = transcript_path.parent
    related = [transcript_path]
    summary = parent / f"{stem}.summary.md"
    if summary.exists():
        related.append(summary)
    return related


def sort_transcripts(
    outdir: Path,
    *,
    dry_run: bool = False,
) -> dict[str, int]:
    outdir = outdir.resolve()
    transcripts = sorted(outdir.glob("*.transcript.txt"))
    counts: dict[str, int] = {}

    for path in transcripts:
        text = path.read_text(encoding="utf-8", errors="replace")
        folder = classify_text(text, path.name)
        counts[folder] = counts.get(folder, 0) + 1

        dest_dir = outdir / safe_slug(folder)
        if not dry_run:
            dest_dir.mkdir(parents=True, exist_ok=True)

        for src in related_files(path):
            dest = dest_dir / src.name
            if dry_run:
                print(f"{src.name} -> {folder}/")
            else:
                shutil.move(str(src), str(dest))

    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description="Sort transcript files into folders by content.")
    parser.add_argument("--outdir", default="outputs", help="Transcripts root folder")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parent.parent
    outdir = (repo_root / args.outdir).resolve()

    counts = sort_transcripts(outdir, dry_run=args.dry_run)

    print("\nSorted into:")
    for folder, n in sorted(counts.items(), key=lambda x: (-x[1], x[0])):
        print(f"  {folder}: {n}")


if __name__ == "__main__":
    main()
