"""Check the extracted tables against the PDFs. Run from the project root: python scripts/test_tables.py"""

import json
import re

import pymupdf

from extract import METADATA, OUT_DIR, RAW_DIR, csv, to_pdf


def markdown_tables(text: str) -> list[list[list[str]]]:
    """Tables as rows of cells; each table starts with the row above a "| --- |" line."""
    blocks = re.findall(r"(?:^\|.*\n?)+", text, flags=re.M)
    tables = []
    for block in blocks:
        rows = [[c.strip() for c in ln.strip()[1:-1].split("|")] for ln in block.strip().split("\n")]
        for row in rows:
            if set("".join(row)) == {"-"} and len(row[0]) == 3:
                tables[-1] = tables[-1][:-1]  # the row before is the header and belongs to the table that starts here
                tables.append([previous])
            else:
                if not tables:
                    tables.append([])
                tables[-1].append(row)
            previous = row
    return [t for t in tables if t]


def squash(text: str) -> str:
    """Letters and digits only, so that spaces and hyphens do not matter in the comparison."""
    return re.sub(r"[\W_]+", "", text)


def check_words(pdf, text: str) -> int:
    """Every word inside a table on the page is in the extracted text; returns the number of tables on the pages."""
    count = 0
    flat = squash(text)
    with pymupdf.open(pdf) as doc:
        for page in doc:
            for table in page.find_tables(use_layout=False).tables:
                count += 1
                for row in table.rows:
                    for cell in filter(None, row.cells):
                        cell_words = squash(page.get_text("text", clip=cell))
                        assert cell_words[:40] in flat, f"{pdf.name} p.{page.number + 1}: {cell_words[:40]!r} missing"
    return count


def check_totals(tables: list[list[list[str]]]) -> int:
    """The SWS and ECTS columns add up to the "Insgesamt: n Module" row."""
    checked = 0
    for header, *rows in tables:
        if not rows or not rows[-1][0].startswith("Insgesamt:"):
            continue
        assert int(re.search(r"\d+", rows[-1][0]).group()) == len(rows) - 1, rows
        for name in ("SWS", "ECTS-LP"):
            col = header.index(name)
            values = [int(r[col]) if r[col].isdigit() else 0 for r in rows]
            assert sum(values[:-1]) == values[-1], (name, rows)
        checked += 1
    return checked


if __name__ == "__main__":
    with METADATA.open(newline="", encoding="utf-8") as f:
        files = [row["file"] for row in csv.DictReader(f)]
    for name in files:
        src = RAW_DIR / name
        doc = json.loads((OUT_DIR / f"{src.stem}.json").read_text(encoding="utf-8"))
        text = "\n".join(s["text"] for s in doc["sections"])
        tables = markdown_tables(text)
        assert all(len(r) == len(t[0]) for t in tables for r in t), name
        on_pages = check_words(to_pdf(src), text)
        print(f"{name}: {len(tables)} tables from {on_pages} page parts, {check_totals(tables)} totals add up")
