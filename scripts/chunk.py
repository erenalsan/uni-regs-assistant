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
PARA_RE = re.compile(r"\n(?=\(\d+\) )")

DOC_LABEL = {
    "AStuPO": "Allgemeine Studien- und Prüfungsordnung (AStuPO) {level}, {programme}",
    "FStuPO": "Fachstudien- und Prüfungsordnung (FStuPO) {programme}",
}


def doc_label(meta: dict, docs: dict[str, dict]) -> str:
    if meta["doc_type"] == "amendment":
        return f"Änderungssatzung {meta['version_date']} zu: {doc_label(docs[meta['amends_doc']]['metadata'], docs)}"
    return DOC_LABEL[meta["doc_type"]].format(**meta)


def preamble_section(doc: dict) -> dict:
    """Title, version and legal basis, without the table of contents."""
    text = re.split(r"\s*Inhalts(?:übersicht|verzeichnis)", doc["preamble"])[0]
    return {"section": "Präambel", "title": "Fassung und Rechtsgrundlage", "text": text}


def passages(section: dict) -> list[tuple[str, str]]:
    """(reference, text) of the passages of a section: the whole § or its paragraphs."""
    text = section["text"]
    parts = PARA_RE.split(text) if len(text) > MAX_SECTION else [text]
    result = []
    signature = text.find(" Ausgefertigt aufgrund")  # who signed and announced it: not part of the rule
    if signature > 0:
        parts = [text[:signature]]
        result.append((section["section"] + " Ausfertigung", text[signature:].strip()))
    for part in parts:
        number = re.match(r"\((\d+)\) ", part) if len(parts) > 1 else None
        result.append((section["section"] + (f" Abs. {number.group(1)}" if number else ""), part))
    return result


def section_texts(doc: dict) -> dict[str, str]:
    return {s["section"]: s["text"] for s in doc["sections"]}


def chunks_for(doc: dict, stem: str, docs: dict[str, dict]) -> list[dict]:
    meta = doc["metadata"]
    label = doc_label(meta, docs)
    general = next(section_texts(d) for d in docs.values()
                   if d["metadata"]["doc_type"] == "AStuPO" and d["metadata"]["level"] == meta["level"])
    amended = {s["section"]: s["title"] for s in docs[meta["amends_doc"]]["sections"]} if meta["amends_doc"] else {}
    own = section_texts(doc)
    out = []
    for section in [preamble_section(doc), *doc["sections"]]:
        for ref, passage in passages(section):
            header = f"{label} – {ref} {section['title']}".strip()
            if section.get("amends"):
                header += f" (ändert {section['amends']} {amended.get(section['amends'], '')})".replace(" )", ")")
            pieces = split_passage(passage, MAX_CHARS)
            for number, piece in enumerate(pieces, 1):
                is_rule = meta["doc_type"] != "amendment" and ref != "Präambel"
                out.append({
                    "id": f"{stem}#{ref}" + (f" [{number}/{len(pieces)}]" if len(pieces) > 1 else ""),
                    "doc": stem,
                    "doc_type": meta["doc_type"],
                    "level": meta["level"],
                    "programme": meta["programme"],
                    "version_date": meta["version_date"],
                    "section": section["section"],
                    "ref": ref,
                    "amends": section.get("amends"),
                    "text": f"{header}\n{piece}",
                    "context": cited_quotes(piece, section["section"], own, general) if is_rule else "",
                    "links": [],
                })
    return out


def main() -> None:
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
