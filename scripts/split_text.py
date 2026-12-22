"""Split a long passage into pieces at sentence, list-item and table-row borders."""

import re

# borders inside running text: "[2] ...", a new line, "b) ...", "• ..."
BORDER_RE = re.compile(r"\n|(?<=\s)(?=\[\d+\] |[a-z]{1,2}\) |• )")
# the line under the column names of a Markdown table
SEPARATOR_RE = re.compile(r"^\|(?: --- \|)+$")
MONTHS = r"Januar|Februar|März|April|Mai|Juni|Juli|August|September|Oktober|November|Dezember"


def split_numbered_items(text: str) -> list[str]:
    """Split sequential numbered list items ("1. ... 2. ... 3. ...") so items stay intact."""
    starts, position = [], 0
    while True:
        number = len(starts) + 1
        pattern = re.compile(rf"(?:^|(?<=[:.;\n])\s+){number}\. (?!{MONTHS}\b)")
        match = pattern.search(text, position)
        if not match:
            break
        starts.append(match.start())
        position = match.end()
    if len(starts) < 2:
        return [text]
    parts = [text[start:end].strip() for start, end in zip([0, *starts], [*starts, len(text)])]
    return [part for part in parts if part]


def split_words(text: str, limit: int) -> list[str]:
    """Last resort for a unit without any border: cut between sentences, else between words."""
    has_sentences = re.search(r"[.;] ", text)
    return pack(re.split(r"(?<=[.;]) " if has_sentences else " ", text), limit)


def pack(units: list[str], limit: int) -> list[str]:
    """Join neighbouring units with spaces into as few pieces as possible; a unit over the limit stays whole."""
    pieces = [""]
    for unit in units:
        if pieces[-1] and len(pieces[-1]) + 1 + len(unit) > limit:
            pieces.append("")
        pieces[-1] = f"{pieces[-1]} {unit}".strip()
    return pieces


def split_prose(text: str, limit: int) -> list[str]:
    """Split running text at its borders, keeping numbered list items whole when they fit."""
    units = []
    for segment in split_numbered_items(text):
        if len(segment) <= limit:
            units.append(segment)
            continue
        for unit in filter(None, map(str.strip, BORDER_RE.split(segment))):
            units += [unit] if len(unit) <= limit else split_words(unit, limit)
    return pack(units, limit)


def split_row(row: str, limit: int) -> list[str]:
    """Split the longest cell of a table row; every part repeats the other cells."""
    if len(row) <= limit:
        return [row]
    cells = [c.strip() for c in row.strip("|").split("|")]
    longest = max(range(len(cells)), key=lambda i: len(cells[i]))
    others = len(row) - len(cells[longest])
    room = max(200, limit - others)  # at least 200, or a row with long other cells would become crumbs
    before, after = cells[:longest], cells[longest + 1:]
    return ["| " + " | ".join([*before, part, *after]) + " |" for part in split_prose(cells[longest], room)]


def split_table(caption: str, rows: list[str], limit: int) -> list[str]:
    """Pack table rows; every piece repeats the caption and the column names."""
    head = "\n".join([caption, *rows[:2]]).strip()
    pieces = [head]
    row_parts = [part for row in rows[2:] for part in split_row(row, limit - len(head))]
    for row in row_parts:
        if pieces[-1] != head and len(pieces[-1]) + 1 + len(row) > limit:
            pieces.append(head)
        pieces[-1] += "\n" + row
    return pieces


def blocks(text: str) -> list[tuple[str, list[str]]]:
    """(prose, table rows) pairs in reading order; a table starts at the row above its separator."""
    result: list[tuple[list[str], list[str]]] = [([], [])]
    lines = text.split("\n")
    for i, line in enumerate(lines):
        is_row = line.startswith("|")
        starts_table = is_row and i + 1 < len(lines) and SEPARATOR_RE.match(lines[i + 1])
        if result[-1][1] and (not is_row or starts_table):
            result.append(([], []))
        result[-1][1 if is_row else 0].append(line)
    return [("\n".join(prose), rows) for prose, rows in result]


def split_passage(text: str, limit: int) -> list[str]:
    """The entry point: a short passage stays whole, a long one is split so that tables keep their column names."""
    if len(text) <= limit:
        return [text]
    pieces = []
    for prose, rows in blocks(text):
        # "... zu absolvieren. Modulgruppe Mathematik" -> the last sentence names the table that follows
        caption = re.split(r"(?<=[.:]) |\n", prose)[-1][-160:] if rows else ""
        table = split_table(caption, rows, limit) if rows else []
        # the first part of a table without a text of its own still fits into the piece before it
        if table and pieces and not prose and len(pieces[-1]) + len(table[0]) < limit:
            pieces[-1] += "\n" + table.pop(0)
        if prose.strip() and prose.strip() != caption:
            pieces += split_prose(prose, limit)
        pieces += table
    return pieces


def self_check() -> None:
    """Check that numbered list items stay together and German dates are not split."""
    text = "Nachweis durch: 1. Abschluss mit 2,7. 2. [1] Englisch B2. [3] Deutsch A1. 3. [1] Deutsch C1."
    parts = split_prose(text, 50)
    assert any("Englisch B2" in p and "Deutsch A1" in p for p in parts), parts
    date_text = "Gilt ab dem 1. Oktober 2025 und endet am 2. November 2026."
    assert split_numbered_items(date_text) == [date_text]


if __name__ == "__main__":
    self_check()
