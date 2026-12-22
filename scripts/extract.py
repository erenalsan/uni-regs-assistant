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

ROW = "\x02"  # marks a table row, already formatted as Markdown
ROW_REST = "\x03"  # marks the rest of a table row that was cut by a page break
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


def line_text(spans: list[dict]) -> str:
    """Text of a line; superscript sentence numbers are small digit spans: "5" + "§ 21" -> "[5] § 21"."""
    size = max((s["size"] for s in spans), default=0)
    return "".join(
        f" [{s['text'].strip()}] " if s["text"].strip().isdigit() and s["size"] < 0.8 * size else s["text"]
        for s in spans
    ).strip()


def cell_text(words: list[tuple], cell: tuple | None) -> str:
    """Words whose centre lies in the cell. find_tables() finds the cells but garbles their text ("5-9" -> "5 9 -")."""
    if cell is None:
        return ""
    rect = pymupdf.Rect(cell)
    lines: dict[tuple, list[str]] = {}
    for x0, y0, x1, y1, word, block, line, _ in words:
        if rect.contains(pymupdf.Point((x0 + x1) / 2, (y0 + y1) / 2)):
            lines.setdefault((block, line), []).append(word)
    text = ""
    for line_words in lines.values():
        text = append_line(text, " ".join(line_words))
    text = re.sub(r"(?<=\d) -(?=\d)", "-", text).replace("ECTS- LP", "ECTS-LP")  # "5 -9" -> "5-9"
    return text.replace("|", "/").replace("\n", " ")


def table_rows(table, words: list[tuple]) -> list[str]:
    """Markdown rows. A table without an "ECTS" header continues the table of the previous page."""
    rows = [[cell_text(words, cell) for cell in row.cells] for row in table.rows]
    lines = [ROW + "| " + " | ".join(row) + " |" for row in rows]
    if any("ECTS" in cell for cell in rows[0]):
        lines.insert(1, ROW + "|" + " --- |" * len(rows[0]))
    elif not rows[0][0]:
        lines[0] = ROW_REST + lines[0][1:]
    return lines


def lines_of_page(page) -> list[str]:
    words = page.get_text("words")
    tables = {tuple(t.bbox): table_rows(t, words) for t in page.find_tables(use_layout=False).tables}
    lines = []
    for block in page.get_text("dict")["blocks"]:
        for line in block.get("lines", []):
            x0, y0, x1, y1 = line["bbox"]
            centre = pymupdf.Point((x0 + x1) / 2, (y0 + y1) / 2)
            text = line_text(line["spans"])
            if not text:
                continue
            box = next((box for box in tables if pymupdf.Rect(box).contains(centre)), None)
            if box:
                lines += tables[box]  # the whole table at its first line, nothing for the others
                tables[box] = []
                continue
            spans = [s for s in line["spans"] if s["text"].strip()]
            bold = all(s["flags"] & 16 or "bold" in s["font"].lower() for s in spans)
            lines.append(BOLD + text if bold else text)
    return lines


def page_lines(pdf: Path) -> list[list[str]]:
    """Text lines per page; fully bold lines get the BOLD prefix, table rows the ROW prefix."""
    with pymupdf.open(pdf) as doc:
        return [lines_of_page(page) for page in doc]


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
    if len(pages) < 2:
        return pages

    def norm(line: str) -> str:
        return re.sub(r"\d+", "#", line.lstrip(BOLD)).strip()

    counts = Counter(key for page in pages for key in {norm(page[i]) for i in edges(page) if bare_number(page[i]) is None})
    threshold = min(len(pages), max(3, len(pages) // 2))
    # "3." is a list number at a page break, not a header
    repeated = {key for key, n in counts.items() if n >= threshold and re.search(r"[^\W\d_]", key)}
    cleaned = []
    for page, number_line in zip(pages, page_number_lines(pages, threshold)):
        edge = edges(page)
        cleaned.append([
            ln for i, ln in enumerate(page)
            if i != number_line and not (i in edge and bare_number(ln) is None and norm(ln) in repeated)
        ])
    return cleaned


def append_line(out: str, line: str) -> str:
    """Append a line of running text, repairing a word hyphenated across the line break."""
    if not out:
        return line
    if out.endswith("-") and line[:1].islower():
        next_word = re.match(r"[a-zäöüß]+", line)
        if next_word and next_word.group(0) in KEEP_HYPHEN_BEFORE:
            return out + " " + line        # "Studien- und"
        return out[:-1] + line             # "Studi-" + "engang" -> "Studiengang"
    if re.search(r"\w-$", out) and line[:1].isupper():
        return out + line                  # "ECTS-" + "Leistungspunkte" -> "ECTS-Leistungspunkte"
    if re.match(r"^\(\d+\)", line) or re.fullmatch(r"\d{1,2}\.", line):
        return out + "\n" + line           # keep (1), (2) paragraphs and "3." list items on new lines
    return out + " " + line


def merge_row(out: str, rest: str) -> str:
    """Complete the last table row of out with the rest that was on the next page."""
    before, _, last = out.rpartition("\n")
    cells = zip(*(row.strip().removeprefix("|").removesuffix("|").split("|") for row in (last, rest)), strict=True)
    return before + "\n| " + " | ".join(append_line(a.strip(), b.strip()).strip() for a, b in cells) + " |"


def join_lines(lines: list[str]) -> str:
    """Join lines into text; § headings and table rows get lines of their own."""
    out = ""
    in_heading = after_row = False
    for raw in lines:
        bold = raw.startswith(BOLD)
        line = raw.lstrip(BOLD)
        if raw.startswith(ROW_REST):
            out = merge_row(out, raw[1:])
        elif raw.startswith(ROW) or after_row:
            out += "\n" + line.lstrip(ROW)
        elif bold and SECTION_RE.match(line):
            out += "\n" + line             # bold "§ 5 Title" starts a section
        elif in_heading:
            out += (" " if bold else "\n") + line  # bold lines right after a heading continue its title
        else:
            out = append_line(out, line)
        in_heading = bold and (in_heading or bool(SECTION_RE.match(line)))
        after_row = raw.startswith((ROW, ROW_REST))
    return out


def drop_stray_hyphens(text: str) -> str:
    """Remove old line-break hyphens left inside a line ("um-fassen") when the document also has the plain word."""
    vocabulary = set(re.findall(r"\w+", text.lower()))

    def repair(match: re.Match) -> str:
        joined = match.group(1) + match.group(2)
        return joined if joined in vocabulary else match.group(0)

    return re.sub(r"\b([a-zäöüß]+)-([a-zäöüß]+)\b", repair, text)


def clean(text: str) -> str:
    text = re.sub(r"\xad\s*", "", text)  # soft hyphens from the .doc conversion: "beson\xad deren" -> "besonderen"
    text = re.sub(r"([¹²³⁴⁵⁶⁷⁸⁹⁰]+)\s*", lambda m: f"[{m.group(1).translate(SUPERSCRIPTS)}] ", text)  # "²Die" -> "[2] Die"
    text = SENTENCE_NO_RE.sub(r"[\1] ", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    return drop_stray_hyphens(text.strip())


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


def mark_amendment_headings(lines: list[str]) -> list[str]:
    """Amendments have only "§ 1" (the changes) and "§ 2" (when they apply), not always in bold."""
    return [BOLD + ln if re.fullmatch(r"§ [12]", ln) else ln for ln in lines]


def amended_section(item: str) -> str | None:
    """The § an item changes; for "Nach § 6 wird folgender neuer § 7 eingefügt" the new one."""
    match = re.search(r"folgender (?:neuer )?§\s*(\d+[a-z]?) eingefügt", item) or re.search(r"§\s*(\d+[a-z]?)", item)
    return f"§ {match.group(1)}" if match else None


def numbered_items(text: str) -> list[str]:
    """Split "... 1. § 4 wird ... 2. In § 8 ..." at 1., 2., 3., ...; other numbers in the text are quoted lists."""
    starts, position = [], 0
    while match := re.compile(rf"(?:^|(?<=\s)){len(starts) + 1}\. (?=§|In |Im |Nach |Die |Der |Es )").search(text, position):
        starts.append(match.start())
        position = match.end()
    return [text[a:b].strip() for a, b in zip([0, *starts], [*starts, len(text)])]


def split_amendment_items(sections: list[dict]) -> list[dict]:
    """Split an amendment's "§ 1" change list into numbered items, each tagged with the § it amends."""
    out = []
    for sec in sections:
        intro, *items = numbered_items(sec["text"]) if sec["section"] == "§ 1" else [sec["text"]]
        amends = amended_section(intro) if sec["section"] == "§ 1" and not items else None
        out.append({**sec, "amends": amends, "text": intro})
        for item in items:
            no = ITEM_RE.match(item).group(1)
            out.append({
                "section": f"{sec['section']} Nr. {no}",
                "title": sec["title"],
                "amends": amended_section(item),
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
        lines = [ln for page in pages for ln in page]
        if row["doc_type"] == "amendment":
            lines = mark_amendment_headings(lines)
        text = clean(join_lines(lines))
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