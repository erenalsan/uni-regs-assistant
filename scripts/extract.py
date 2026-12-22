"""Extract clean, section-structured text from the regulation documents.

Usage (from the project root, with .venv active):
    pip install pymupdf
    python scripts/extract.py

Reads metadata.csv, processes every file in data/raw/, and writes to data/processed/:
    <name>.txt   full cleaned text (for checking by eye)
    <name>.json  metadata + list of sections (one per paragraph sign, e.g. "§ 5")

.doc files are converted to PDF first with LibreOffice:
    sudo apt install -y libreoffice-writer
"""

import csv
import json
import re
import subprocess
from collections import Counter
from pathlib import Path

import pymupdf

ROOT = Path(__file__).resolve().parent.parent
METADATA = ROOT / "metadata.csv"
RAW_DIR = ROOT / "data" / "raw"
CONVERTED_DIR = RAW_DIR / "converted"
OUT_DIR = ROOT / "data" / "processed"

# Words after a line-end hyphen that mean "Studien- und ..." (keep the hyphen).
KEEP_HYPHEN_BEFORE = {"und", "oder", "bzw", "sowie", "bis"}

BOLD = "\x01"  # marks lines set entirely in bold; § headings are bold, cross-references are not
EDGE = 2  # running headers/footers/page numbers only live in the first/last lines of a page
SECTION_RE = re.compile(r"^§\s*(\d+[a-z]?)(?:\s+(.+))?$")  # title may be missing ("§ 1" in amendments)
SUPERSCRIPTS = str.maketrans("¹²³⁴⁵⁶⁷⁸⁹⁰", "1234567890")
ITEM_RE = re.compile(r"^(\d{1,2})\. ")  # numbered amendment items: "3. § 8 wird wie folgt geändert: ..."
# Superscript sentence numbers come out glued to the next word: "1An der ..." -> "[1] An der ..."
SENTENCE_NO_RE = re.compile(r"(?<![\w.§/-])(\d{1,2})(?=[A-ZÄÖÜ][a-zäöüß])")


def to_pdf(path: Path) -> Path:
    """Convert .doc/.docx to PDF with LibreOffice; return the PDF path."""
    if path.suffix.lower() == ".pdf":
        return path
    CONVERTED_DIR.mkdir(parents=True, exist_ok=True)
    target = CONVERTED_DIR / (path.stem + ".pdf")
    if not target.exists():
        subprocess.run(
            ["soffice", "--headless", "--convert-to", "pdf", "--outdir", str(CONVERTED_DIR), str(path)],
            check=True,
            capture_output=True,
        )
    return target


def page_lines(pdf: Path) -> list[list[str]]:
    """Text lines per page; fully bold lines get the BOLD prefix."""
    pages = []
    with pymupdf.open(pdf) as doc:
        for page in doc:
            lines = []
            for block in page.get_text("dict")["blocks"]:
                for line in block.get("lines", []):
                    size = max((s["size"] for s in line["spans"]), default=0)
                    # superscript sentence numbers are small digit spans: "5" + "§ 21" -> "[5] § 21"
                    text = "".join(
                        f" [{s['text'].strip()}] " if s["text"].strip().isdigit() and s["size"] < 0.8 * size else s["text"]
                        for s in line["spans"]
                    ).strip()
                    spans = [s for s in line["spans"] if s["text"].strip()]
                    if not text:
                        continue
                    bold = all(s["flags"] & 16 or "bold" in s["font"].lower() for s in spans)
                    lines.append(BOLD + text if bold else text)
            pages.append(lines)
    return pages


def edges(page: list[str]) -> set[int]:
    return set(range(min(EDGE, len(page)))) | set(range(max(0, len(page) - EDGE), len(page)))


def bare_number(line: str) -> int | None:
    text = line.lstrip(BOLD)
    return int(text) if re.fullmatch(r"\d{1,3}", text) else None


def page_number_lines(pages: list[list[str]], threshold: int) -> list[int | None]:
    """Index of each page's page-number line. Page numbers grow by one per page; table values at a page break do not."""
    candidates = [[(i, value) for i in sorted(edges(page)) if (value := bare_number(page[i])) is not None]
                  for page in pages]
    offsets = Counter(o for n, found in enumerate(candidates) for o in {value - n for _, value in found})
    offset, count = max(offsets.items(), key=lambda item: item[1], default=(0, 0))
    if count < threshold:
        return [None] * len(pages)
    # shortcut: the first match on a page wins; prefer the usual position if a footer-numbered document is added.
    return [next((i for i, value in found if value - n == offset), None) for n, found in enumerate(candidates)]


def drop_headers_footers(pages: list[list[str]]) -> list[list[str]]:
    """Remove lines that repeat on many pages (running headers, footers) and page numbers."""
    if len(pages) < 3:
        return pages

    def norm(line: str) -> str:
        return re.sub(r"\d+", "#", line.lstrip(BOLD)).strip()

    counts = Counter(key for page in pages for key in {norm(page[i]) for i in edges(page) if bare_number(page[i]) is None})
    threshold = max(3, len(pages) // 2)
    repeated = {key for key, n in counts.items() if n >= threshold}
    cleaned = []
    for page, number_line in zip(pages, page_number_lines(pages, threshold)):
        edge = edges(page)
        cleaned.append([
            ln for i, ln in enumerate(page)
            if i != number_line and not (i in edge and bare_number(ln) is None and norm(ln) in repeated)
        ])
    return cleaned


def join_lines(lines: list[str]) -> str:
    """Join lines into text, repairing words hyphenated across line breaks."""
    out = ""
    in_heading = False
    for raw in lines:
        bold = raw.startswith(BOLD)
        line = raw.lstrip(BOLD)
        if bold and SECTION_RE.match(line):
            out += "\n" + line             # bold "§ 5 Title" starts a section
            in_heading = True
            continue
        if in_heading:
            in_heading = bold              # bold lines right after a heading continue its title
            out += (" " if bold else "\n") + line
            continue
        if not out:
            out = line
            continue
        if out.endswith("-") and line[:1].islower():
            next_word = re.match(r"[a-zäöüß]+", line)
            if next_word and next_word.group(0) in KEEP_HYPHEN_BEFORE:
                out += " " + line          # "Studien- und"
            else:
                out = out[:-1] + line      # "Studi-" + "engang" -> "Studiengang"
        elif re.search(r"\w-$", out) and line[:1].isupper():
            out += line                    # "ECTS-" + "Leistungspunkte" -> "ECTS-Leistungspunkte"
        elif re.match(r"^\(\d+\)", line) or re.fullmatch(r"\d{1,2}\.", line):
            out += "\n" + line             # keep (1), (2) paragraphs and "3." list items on new lines
        else:
            out += " " + line
    return out


def clean(text: str) -> str:
    text = re.sub("­\\s*", "", text)  # soft hyphens from the .doc conversion: "beson\xad deren" -> "besonderen"
    text = re.sub(r"([¹²³⁴⁵⁶⁷⁸⁹⁰]+)\s*", lambda m: f"[{m.group(1).translate(SUPERSCRIPTS)}] ", text)  # "²Die" -> "[2] Die"
    text = SENTENCE_NO_RE.sub(r"[\1] ", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    return text.strip()


def split_sections(text: str) -> tuple[str, list[dict]]:
    """Split text into preamble + sections by § headings, skipping the table of contents."""
    lines = text.split("\n")
    heading_idx = [i for i, ln in enumerate(lines) if SECTION_RE.match(ln)]

    # The table of contents lists "§ 1 ..." too; the body starts at the LAST "§ 1".
    first_sections = [i for i in heading_idx if SECTION_RE.match(lines[i]).group(1) == "1"]
    start = first_sections[-1] if first_sections else (heading_idx[0] if heading_idx else len(lines))
    body_heads = [i for i in heading_idx if i >= start]

    preamble = "\n".join(lines[:start]).strip()
    sections = []
    for n, i in enumerate(body_heads):
        end = body_heads[n + 1] if n + 1 < len(body_heads) else len(lines)
        m = SECTION_RE.match(lines[i])
        sections.append({
            "section": f"§ {m.group(1)}",
            "title": (m.group(2) or "").strip(),
            "text": "\n".join(lines[i + 1:end]).strip(),
        })
    return preamble, sections


def split_amendment_items(sections: list[dict]) -> list[dict]:
    """Split an amendment's "§ 1" change list into numbered items, each tagged with the § it amends."""
    out = []
    for sec in sections:
        chunks = re.split(r"\n(?=\d{1,2}\. )", sec["text"])
        if len(chunks) < 2:
            out.append(sec)
            continue
        intro, items = chunks[0], chunks[1:]
        out.append({**sec, "text": intro})
        for item in items:
            no = ITEM_RE.match(item).group(1)
            target = re.search(r"§\s*(\d+[a-z]?)", item)
            out.append({
                "section": f"{sec['section']} Nr. {no}",
                "title": sec["title"],
                "amends": f"§ {target.group(1)}" if target else None,
                "text": item,
            })
    return out


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with METADATA.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    for row in rows:
        src = RAW_DIR / row["file"]
        if not src.exists():
            print(f"missing, skipped: {row['file']}")
            continue
        try:
            pdf = to_pdf(src)
        except (subprocess.CalledProcessError, FileNotFoundError) as exc:
            print(f"conversion failed for {row['file']} (is LibreOffice installed?): {exc}")
            continue

        pages = drop_headers_footers(page_lines(pdf))
        text = clean(join_lines([ln for page in pages for ln in page]))
        preamble, sections = split_sections(text)
        if row["doc_type"] == "amendment":
            sections = split_amendment_items(sections)

        stem = Path(row["file"]).stem
        (OUT_DIR / f"{stem}.txt").write_text(text, encoding="utf-8")
        (OUT_DIR / f"{stem}.json").write_text(
            json.dumps({"metadata": row, "preamble": preamble, "sections": sections}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"{row['file']}: {len(pages)} pages, {len(text):,} chars, {len(sections)} sections")
        # self-check: main § numbers should run 1..n (§ 2a and amendment items excepted)
        nums = [s["section"] for s in sections if re.fullmatch(r"§ \d+", s["section"])]
        if nums != [f"§ {i}" for i in range(1, len(nums) + 1)] or not all(s["text"] for s in sections):
            print(f"  WARNING: section numbering gaps or empty sections: {nums}")


if __name__ == "__main__":
    main()