"""Turn data/processed/*.json sections into retrieval chunks.

Usage (from the project root): python scripts/chunk.py
Writes data/processed/chunks.jsonl, one chunk per line.

A § up to MAX_CHARS is one chunk; a longer one is split at its paragraphs "(1)", "(2)", ...
Every chunk text starts with a header naming the document and §, because "Abs. 3" alone means nothing to a retriever.
"""

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PROCESSED = ROOT / "data" / "processed"
OUT = PROCESSED / "chunks.jsonl"

# shortcut: no size cap per paragraph (largest is ~5k chars); add sentence windows if a new document has huge ones.
MAX_CHARS = 1500
PARA_RE = re.compile(r"\n(?=\(\d+\) )")

DOC_LABEL = {
    "AStuPO": "Allgemeine Studien- und Prüfungsordnung (AStuPO) {level}, {programme}",
    "FStuPO": "Fachstudien- und Prüfungsordnung (FStuPO) {programme}",
    "amendment": "Änderungssatzung {version_date} zur AStuPO {level}, {programme}",
}


def preamble_section(doc: dict) -> dict:
    """Title, version and legal basis, without the table of contents."""
    text = re.split(r"\s*Inhalts(?:übersicht|verzeichnis)", doc["preamble"])[0]
    return {"section": "Präambel", "title": "Fassung und Rechtsgrundlage", "text": text}


def chunks_for(doc: dict, stem: str) -> list[dict]:
    meta = doc["metadata"]
    label = DOC_LABEL[meta["doc_type"]].format(**meta)
    out = []
    for sec in [preamble_section(doc), *doc["sections"]]:
        paras = PARA_RE.split(sec["text"]) if len(sec["text"]) > MAX_CHARS else [sec["text"]]
        for para in paras:
            abs_no = re.match(r"\((\d+)\) ", para) if len(paras) > 1 else None
            ref = sec["section"] + (f" Abs. {abs_no.group(1)}" if abs_no else "")
            header = f"{label} – {ref} {sec['title']}".strip()
            if sec.get("amends"):
                header += f" (ändert {sec['amends']} der AStuPO {meta['level']})"
            out.append({
                "id": f"{stem}#{ref}",
                "doc": stem,
                "doc_type": meta["doc_type"],
                "level": meta["level"],
                "programme": meta["programme"],
                "version_date": meta["version_date"],
                "section": sec["section"],
                "ref": ref,
                "amends": sec.get("amends"),
                "text": f"{header}\n{para}",
            })
    return out


def main() -> None:
    chunks = []
    for path in sorted(PROCESSED.glob("*.json")):
        chunks += chunks_for(json.loads(path.read_text(encoding="utf-8")), path.stem)

    ids = [c["id"] for c in chunks]
    assert len(ids) == len(set(ids)), "duplicate chunk ids"
    OUT.write_text("".join(json.dumps(c, ensure_ascii=False) + "\n" for c in chunks), encoding="utf-8")

    lengths = sorted(len(c["text"]) for c in chunks)
    print(f"{len(chunks)} chunks -> {OUT.relative_to(ROOT)}; chars min {lengths[0]}, "
          f"median {lengths[len(lengths) // 2]}, max {lengths[-1]}")


if __name__ == "__main__":
    main()
