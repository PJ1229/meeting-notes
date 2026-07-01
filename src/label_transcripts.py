from __future__ import annotations

import argparse
import re
from collections import defaultdict
from pathlib import Path

from cli import safe_slug

FRONTMATTER_RE = re.compile(r"^---\n.*?\n---\n", re.DOTALL)

NAME_STOPWORDS = {
    "a",
    "an",
    "also",
    "ceo",
    "cto",
    "cs",
    "ce",
    "second",
    "year",
    "student",
    "sophomore",
    "university",
    "michigan",
    "umich",
    "studying",
    "computer",
    "science",
    "engineering",
    "major",
    "good",
    "fine",
    "here",
    "going",
    "doing",
    "sorry",
    "wait",
    "yeah",
    "okay",
    "just",
    "really",
    "pretty",
    "gonna",
    "trying",
    "looking",
    "thinking",
    "being",
    "getting",
    "having",
    "making",
    "said",
    "like",
    "well",
    "actually",
    "probably",
    "definitely",
    "always",
    "never",
    "still",
    "already",
    "almost",
    "about",
    "because",
    "through",
    "both",
    "some",
    "very",
    "super",
    "not",
    "bad",
    "high",
    "sober",
    "high",
}

NAME_ALIASES = {
    "graham patterson": "Grant Patterson",
    "peter kim": "Peter Kim",
    "pj": "Peter Kim",
    "pj i'm": "Peter Kim",
    "peter kim i'm": "Peter Kim",
    "grant patterson": "Grant Patterson",
    "desmond howard": "Desmond Howard",
    "desmond howard jr": "Desmond Howard Jr.",
    "jaden shang": "Jaden Shang",
}

JUNK_NAMES = {
    "san francisco",
    "mad light",
    "set union",
    "pip",
    "pixley",
    "art",
    "adam",
    "bob",
    "batagacha",
    "asayake",
    "oh so so so at kroger you can clip and save more with digital coupons in the app",
}

INTRO_PATTERNS = [
    re.compile(r"\bmy name is\s+([a-z][a-z' -]{1,40})", re.I),
    re.compile(r"\bhi,?\s+my name is\s+([a-z][a-z' -]{1,40})", re.I),
    re.compile(r"\bhey,?\s+my name is\s+([a-z][a-z' -]{1,40})", re.I),
    re.compile(r"\bhello,?\s+my name is\s+([a-z][a-z' -]{1,40})", re.I),
    re.compile(r"\bi'm\s+([a-z][a-z' -]{1,30})\s+and\s+i'm", re.I),
    re.compile(r"\bi am\s+([a-z][a-z' -]{1,30})\s+and\s+i", re.I),
]

MENTION_PATTERNS = [
    re.compile(r"\b(?:hey|hi|thanks|thank you|yo),?\s+([A-Z][a-z]{2,})\b"),
    re.compile(r"\b(?:meet|met|called|named)\s+([A-Z][a-z]{2,}(?:\s+[A-Z][a-z]{2,})?)\b"),
]

FILENAME_NAME_RE = re.compile(r"[A-Za-z][A-Za-z0-9]+")


def _clean_name(raw: str) -> str | None:
    raw = re.split(r"[,.]| and i'm| and i am| i'm a| i am a| i study| at the| at u", raw, maxsplit=1)[0]
    raw = re.sub(r"\s+", " ", raw).strip(" .,-")
    raw = re.sub(r"\s+i'?m$", "", raw, flags=re.I).strip()
    if not raw or len(raw) < 2:
        return None

    parts = raw.split()
    cleaned: list[str] = []
    for part in parts[:3]:
        low = part.lower()
        if low in NAME_STOPWORDS:
            break
        if part.isupper() and len(part) <= 3:
            cleaned.append(part.upper())
        else:
            cleaned.append(part.capitalize())
    if not cleaned:
        return None

    name = " ".join(cleaned)
    if len(name) < 3:
        return None
    key = name.lower()
    if key in JUNK_NAMES:
        return None
    return NAME_ALIASES.get(key, name)


def names_from_filename(path: Path) -> list[str]:
    stem = path.stem.removesuffix(".transcript")
    if "_" not in stem:
        return []

    # drop leading timestamp chunks like 2026-07-01_12-25-37
    parts = stem.split("_")
    while parts and re.fullmatch(r"\d{4}-\d{2}-\d{2}|\d{2}-\d{2}-\d{2}", parts[0]):
        parts.pop(0)
    if not parts:
        return []

    tail = "_".join(parts)
    if tail.lower() in {"meeting", "tutorial"}:
        return []

    names: list[str] = []
    for token in re.split(r"[_<>]+", tail):
        if not token or token.isdigit():
            continue
        if token.lower() in {"project", "tutorial", "flying", "paper", "animation", "among", "us", "sillyql"}:
            continue
        if len(token) <= 2:
            if token.upper() == "PJ":
                names.append("Peter Kim")
            continue
        if token[0].isupper() or token.isupper():
            guess = _clean_name(token.replace("-", " "))
            if guess:
                names.append(guess)
    return names


def names_from_text(text: str) -> list[str]:
    found: list[str] = []
    for pattern in INTRO_PATTERNS:
        for match in pattern.finditer(text):
            name = _clean_name(match.group(1))
            if name:
                found.append(name)

    for pattern in MENTION_PATTERNS:
        for match in pattern.finditer(text):
            name = _clean_name(match.group(1))
            if name:
                found.append(name)

    # explicit first-name mentions common in this corpus
    for alias, canonical in NAME_ALIASES.items():
        if re.search(rf"\b{re.escape(alias)}\b", text, re.I):
            found.append(canonical)

    deduped: list[str] = []
    seen: set[str] = set()
    for name in found:
        key = name.lower()
        if key not in seen:
            seen.add(key)
            deduped.append(name)
    return deduped


def guess_title(text: str, folder: str, people: list[str]) -> str:
    norm = re.sub(r"\s+", " ", text).strip()
    if len(norm) < 80:
        if people:
            return f"Clip with {', '.join(people[:3])}"
        return "Short clip"

    first = norm[:160].strip()
    if people:
        return f"{folder.replace('-', ' ').title()} — {', '.join(people[:4])}"
    return f"{folder.replace('-', ' ').title()} — {first[:80]}…"


def strip_frontmatter(text: str) -> str:
    return FRONTMATTER_RE.sub("", text, count=1)


def build_frontmatter(
    *,
    title: str,
    people: list[str],
    category: str,
    source_file: str,
) -> str:
    people_yaml = "\n".join(f"  - {p}" for p in people) or "  - unknown"
    return (
        "---\n"
        f"title: {title}\n"
        f"category: {category}\n"
        f"source_file: {source_file}\n"
        "people:\n"
        f"{people_yaml}\n"
        "---\n"
    )


def label_transcripts(outdir: Path, *, dry_run: bool = False) -> tuple[int, dict[str, list[str]]]:
    outdir = outdir.resolve()
    files = sorted(outdir.rglob("*.transcript.txt"))
    people_index: dict[str, list[str]] = defaultdict(list)
    labeled = 0

    for path in files:
        category = path.parent.name if path.parent != outdir else "root"
        body = path.read_text(encoding="utf-8", errors="replace")
        body = strip_frontmatter(body)

        people = names_from_text(body)
        for name in names_from_filename(path):
            if name.lower() not in {p.lower() for p in people}:
                people.append(name)

        if not people and category == "yc-markup-pitches":
            people = ["Grant Patterson", "Peter Kim"]

        title = guess_title(body, category, people)
        frontmatter = build_frontmatter(
            title=title,
            people=people,
            category=category,
            source_file=path.name,
        )

        for person in people:
            people_index[person].append(str(path.relative_to(outdir)))

        if dry_run:
            print(f"{path.relative_to(outdir)}")
            print(f"  people: {', '.join(people) or 'unknown'}")
            print(f"  title: {title}")
            continue

        path.write_text(frontmatter + body, encoding="utf-8")
        labeled += 1

    if not dry_run:
        write_index(outdir, files, people_index)

    return labeled, people_index


def write_index(outdir: Path, files: list[Path], people_index: dict[str, list[str]]) -> None:
    index_lines = ["# Transcript Index\n"]
    by_category: dict[str, list[Path]] = defaultdict(list)
    for path in files:
        category = path.parent.name if path.parent != outdir else "root"
        by_category[category].append(path)

    for category in sorted(by_category):
        index_lines.append(f"\n## {category.replace('-', ' ').title()}\n")
        for path in sorted(by_category[category], key=lambda p: p.name):
            text = path.read_text(encoding="utf-8", errors="replace")
            people_match = re.search(r"people:\n((?:  - .+\n)+)", text)
            title_match = re.search(r"^title: (.+)$", text, re.M)
            people = []
            if people_match:
                people = [ln.strip(" -") for ln in people_match.group(1).splitlines()]
            title = title_match.group(1) if title_match else path.name
            rel = path.relative_to(outdir)
            people_str = ", ".join(people) if people else "unknown"
            index_lines.append(f"- **{title}** (`{rel}`) — {people_str}")

    people_lines = ["# People\n"]
    for person in sorted(people_index, key=str.lower):
        people_lines.append(f"\n## {person}\n")
        for rel in sorted(people_index[person]):
            people_lines.append(f"- `{rel}`")

    (outdir / "index.md").write_text("\n".join(index_lines) + "\n", encoding="utf-8")
    (outdir / "people.md").write_text("\n".join(people_lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Label transcripts with people and titles.")
    parser.add_argument("--outdir", default="outputs")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parent.parent
    outdir = (repo_root / args.outdir).resolve()
    labeled, people_index = label_transcripts(outdir, dry_run=args.dry_run)

    if args.dry_run:
        print(f"\nWould label {len(list(outdir.rglob('*.transcript.txt')))} files")
        print(f"Unique people found: {len(people_index)}")
        return

    print(f"Labeled {labeled} transcripts")
    print(f"Wrote {outdir / 'index.md'} and {outdir / 'people.md'}")
    print(f"Found {len(people_index)} people")


if __name__ == "__main__":
    main()
