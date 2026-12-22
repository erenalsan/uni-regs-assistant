"""Turn data/processed/*.json sections into retrieval chunks.

Usage (from the project root): python scripts/chunk.py
Writes data/processed/chunks.jsonl, one chunk per line.

A § up to MAX_SECTION is one passage; a longer one is split at its paragraphs "(1)", "(2)", ..., and a passage over
MAX_CHARS at sentences, list items and table rows.
Every chunk text starts with a header naming the document and §, because "Abs. 3" alone means nothing to a retriever.
"context" quotes the passages the chunk refers to ("Abs. 1 Satz 1 Nr. 2"), which are unreadable without them.
"links" names chunks to read together with this one: amendments and to whom they apply (see amendments.py).
"""

import json
import re
from pathlib import Path

from amendments import connect
from references import cited_quotes
from split_text import split_passage

ROOT = Path(__file__).resolve().parent.parent
PROCESSED = ROOT / "data" / "processed"
OUT = PROCESSED / "chunks.jsonl"

MAX_SECTION = 1500  # decides which passages exist; the eval gold names them, so changing it changes the gold ids
MAX_CHARS = 1200  # header and context come on top; together they stay below the 512 tokens of e5
# a new line that starts with "(2) "
PARA_RE = re.compile(r"\n(?=\(\d+\) )")

# how the first line of a chunk names its document; filled with the metadata
DOC_LABEL = {
    "AStuPO": "Allgemeine Studien- und Prüfungsordnung (AStuPO) {level}, {programme}",
    "FStuPO": "Fachstudien- und Prüfungsordnung (FStuPO) {programme}",
}


def doc_label(meta: dict, docs: dict[str, dict]) -> str:
    """Name of a document; an amendment also names the document it changes."""
    if meta["doc_type"] == "amendment":
        return f"Änderungssatzung {meta['version_date']} zu: {doc_label(docs[meta['amends_doc']]['metadata'], docs)}"
    return DOC_LABEL[meta["doc_type"]].format(**meta)


def preamble_section(doc: dict) -> dict:
    """Title, version and legal basis, without the table of contents."""
    text = re.split(r"\s*Inhalts(?:übersicht|verzeichnis)", doc["preamble"])[0]
    return {"section": "Präambel", "title": "Fassung und Rechtsgrundlage", "text": text}


def passages(section: dict) -> list[tuple[str, str]]:
    """(reference, text) of the passages of a section: the whole § or its paragraphs."""
    name, text = section["section"], section["text"]
    signature = text.find(" Ausgefertigt aufgrund")  # who signed and announced it: not part of the rule
    if signature > 0:
        return [(f"{name} Ausfertigung", text[signature:].strip()), (name, text[:signature])]
    if len(text) <= MAX_SECTION:
        return [(name, text)]

    parts = PARA_RE.split(text)
    result = []
    for part in parts:
        number = re.match(r"\((\d+)\) ", part) if len(parts) > 1 else None
        result.append((f"{name} Abs. {number.group(1)}" if number else name, part))
    return result


def section_texts(doc: dict) -> dict[str, str]:
    """§ -> its text, to look up references."""
    return {s["section"]: s["text"] for s in doc["sections"]}


def section_titles(doc: dict) -> dict[str, str]:
    """§ -> its title."""
    return {s["section"]: s["title"] for s in doc["sections"]}


def general_rules(level: str, docs: dict[str, dict]) -> dict[str, str]:
    """Sections of the general regulations (AStuPO) for a degree level."""
    return next(section_texts(doc) for doc in docs.values()
                if doc["metadata"]["doc_type"] == "AStuPO" and doc["metadata"]["level"] == level)


def header_line(label: str, ref: str, section: dict, base_titles: dict[str, str]) -> str:
    """"<document> – § 9 Abs. 3 <title>"; for an amendment item also the § it changes, with the title of that §."""
    header = f"{label} – {ref} {section['title']}".strip()
    changed = section.get("amends")
    if not changed:
        return header
    return header + f" (ändert {changed} {base_titles.get(changed, '')}".rstrip() + ")"


def chunks_for(doc: dict, stem: str, docs: dict[str, dict]) -> list[dict]:
    """All chunks of one document. The links are still empty: connect() fills them when all chunks exist."""
    meta = doc["metadata"]
    label = doc_label(meta, docs)
    own, general = section_texts(doc), general_rules(meta["level"], docs)
    base_titles = section_titles(docs[meta["amends_doc"]]) if meta["amends_doc"] else {}
    chunks = []
    for section in [preamble_section(doc), *doc["sections"]]:
        for ref, passage in passages(section):
            header = header_line(label, ref, section, base_titles)
            is_rule = meta["doc_type"] != "amendment" and ref != "Präambel"  # amendments get their context later
            pieces = split_passage(passage, MAX_CHARS)
            for number, piece in enumerate(pieces, 1):
                chunks.append({
                    "id": f"{stem}#{ref}" + (f" [{number}/{len(pieces)}]" if len(pieces) > 1 else ""),
                    "doc": stem,
                    **{field: meta[field] for field in ("doc_type", "level", "programme", "version_date")},
                    "section": section["section"],
                    "ref": ref,
                    "amends": section.get("amends"),
                    "text": f"{header}\n{piece}",
                    "context": cited_quotes(piece, section["section"], own, general) if is_rule else "",
                    "links": [],
                })
    return chunks


def main() -> None:
    """Chunk every document, connect the amendments and write the result."""
    docs = {path.stem: json.loads(path.read_text(encoding="utf-8")) for path in sorted(PROCESSED.glob("*.json"))}
    chunks = [c for stem, doc in docs.items() for c in chunks_for(doc, stem, docs)]
    connect(chunks, docs)

    ids = [c["id"] for c in chunks]
    assert len(ids) == len(set(ids)), "duplicate chunk ids"
    OUT.write_text("".join(json.dumps(c, ensure_ascii=False) + "\n" for c in chunks), encoding="utf-8")

    lengths = sorted(len(c["text"]) for c in chunks)
    print(f"{len(chunks)} chunks -> {OUT.relative_to(ROOT)}; chars min {lengths[0]}, "
          f"median {lengths[len(lengths) // 2]}, max {lengths[-1]}")


if __name__ == "__main__":
    main()
