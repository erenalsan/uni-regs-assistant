"""Split a long passage into pieces at sentence, list-item and table-row borders."""

import re

# borders inside running text: "[2] ...", a new line, "b) ...", "• ..."
BORDER_RE = re.compile(r"\n|(?<=\s)(?=\[\d+\] |[a-z]{1,2}\) |• )")
SEPARATOR_RE = re.compile(r"^\|(?: --- \|)+$")


def split_words(text: str, limit: int) -> list[str]:
    """Last resort for a unit without any border: cut between sentences, else between words."""
    pieces = [""]
    for part in re.split(r"(?<=[.;]) " if re.search(r"[.;] ", text) else " ", text):
        if pieces[-1] and len(pieces[-1]) + 1 + len(part) > limit:
            pieces.append("")
        pieces[-1] = f"{pieces[-1]} {part}".strip()
    return pieces


def pack(units: list[str], limit: int) -> list[str]:
    pieces = [""]
    for unit in units:
        if pieces[-1] and len(pieces[-1]) + 1 + len(unit) > limit:
            pieces.append("")
        pieces[-1] = f"{pieces[-1]} {unit}".strip()
    return pieces


def split_prose(text: str, limit: int) -> list[str]:
    units = [u.strip() for u in BORDER_RE.split(text) if u.strip()]
    return pack([piece for u in units for piece in ([u] if len(u) <= limit else split_words(u, limit))], limit)


def split_row(row: str, limit: int) -> list[str]:
    """Split the longest cell of a table row; every part repeats the other cells."""
    if len(row) <= limit:
        return [row]
    cells = [c.strip() for c in row.strip("|").split("|")]
    longest = max(range(len(cells)), key=lambda i: len(cells[i]))
    room = max(200, limit - (len(row) - len(cells[longest])))
    return ["| " + " | ".join([*cells[:longest], part, *cells[longest + 1:]]) + " |"
            for part in split_prose(cells[longest], room)]


def split_table(caption: str, rows: list[str], limit: int) -> list[str]:
    """Pack table rows; every piece repeats the caption and the column names."""
    head = "\n".join([caption, *rows[:2]]).strip()
    pieces = [head]
    for row in [part for r in rows[2:] for part in split_row(r, limit - len(head))]:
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
    if len(text) <= limit:
        return [text]
    pieces = []
    for prose, rows in blocks(text):
        # "... zu absolvieren. Modulgruppe Mathematik" -> the last sentence names the table that follows
        caption = re.split(r"(?<=[.:]) |\n", prose)[-1][-160:] if rows else ""
        table = split_table(caption, rows, limit) if rows else []
        if table and pieces and not prose and len(pieces[-1]) + len(table[0]) < limit:
            pieces[-1] += "\n" + table.pop(0)
        if prose.strip() and prose.strip() != caption:
            pieces += split_prose(prose, limit)
        pieces += table
    return pieces
