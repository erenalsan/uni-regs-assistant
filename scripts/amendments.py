"""Connect amendments with the rules they change.

An amendment consists of items ("In § 20 Abs. 1 Satz 1 Nr. 2 wird die Zahl „40“ durch die Zahl „70“ ersetzt.") and a
last § saying when and to whom they apply. Neither is readable alone, and a student who started earlier may still be
under the old rule. connect() therefore adds to the chunks
    "context"  what an item is about and to whom it applies
    "links"    ids of chunks that have to be read together with this one
"""

import re

from references import cited_quotes

# Students of older amendments have reached the last possible semester (8 in the master, 10 in the bachelor).
LINK_SINCE = "2021"  # compared with version_date
# Words of a transition rule that limits a change to some students
COHORT_RE = re.compile(r"erstmal|weiterhin|keine Anwendung")
# "Nr. 4", "Nrn. 7 und 8": the items of the change list that a transition rule is about
ITEM_NUMBERS_RE = re.compile(r"(?:Nrn?\.|Nummern?) (\d+(?:(?:,| und| sowie) \d+)*)")
PARAGRAPH_RE = re.compile(r"Abs(?:atz|\.) ?(\d+)")
MAX_RULE = 500  # characters; longer transition rules are cut in a context, longer items are not linked


def body(chunk: dict) -> str:
    """Text of a chunk without its header line."""
    return chunk["text"].split("\n", 1)[1]


def rule_sentences(transition: str) -> list[str]:
    """Sentences of the last §; the numbered exceptions of one sentence count as sentences of their own."""
    return [s.strip() for s in re.split(r"(?=\[\d+\] )|\s(?=\d\. § 1 Nr)", transition) if s and s.strip()]


def item_numbers(sentence: str) -> set[str]:
    """All item numbers named in a sentence: "§ 1 Nrn. 7 und 8" -> {"7", "8"}."""
    return {n for group in ITEM_NUMBERS_RE.findall(sentence) for n in re.findall(r"\d+", group)}


def cohort_rules(transition: str, item: str | None) -> list[str]:
    """Sentences that limit an item to some students; rules without item numbers apply to every item."""
    rules = [s for s in rule_sentences(transition) if COHORT_RE.search(s)]
    general = [s for s in rules if not item_numbers(s)]
    return [s for s in rules if item in item_numbers(s)] + general


def item_number(chunk: dict) -> str | None:
    """"4" for the chunk of "§ 1 Nr. 4"."""
    match = re.fullmatch(r"§ 1 Nr\. (\d+)", chunk["ref"])
    return match.group(1) if match else None


def changed_paragraphs(chunks: list[dict]) -> set[str]:
    """Numbers of the paragraphs (Abs.) the items name, except those inside the quoted old and new wording."""
    unquoted = [re.sub(r"„[^“]*“", "", body(c)) for c in chunks]
    return {number for text in unquoted for number in PARAGRAPH_RE.findall(text)}


def changes(item: dict, items: list[dict], rule: dict) -> bool:
    """Whether a chunk of an amendment item changes the passage of a rule chunk."""
    if item["amends"] != rule["section"]:
        return False
    paragraph = PARAGRAPH_RE.search(rule["ref"])
    whole_item = [i for i in items if i["ref"] == item["ref"]]
    if not paragraph or not changed_paragraphs(whole_item):
        return True
    return paragraph.group(1) in changed_paragraphs([item])


def shorten(text: str, limit: int) -> str:
    """Cut at a word border and mark the cut."""
    return text if len(text) <= limit else text[:limit].rsplit(" ", 1)[0] + " …"


def link_rules(rules: list[dict], targets: list[dict]) -> None:
    """Add the targets to the links of the rules, unless they are linked already."""
    for rule in rules:
        rule["links"] += [t["id"] for t in targets if t["id"] not in rule["links"]]


def connect_items(items: list[dict], transitions: list[dict], rules: list[dict], sections: dict[str, str]) -> None:
    """Tell every item to whom it applies, and link the rules it changes to it and to the transition rule."""
    transition = "\n".join(map(body, transitions))
    # up to a colon: "Die Prüfungsordnung wird wie folgt geändert: ... § 4 wird aufgehoben" repeals one rule only
    repealed = any(re.search(r"(?:studien|prüfungs)ordnung\b[^:]*wird aufgehoben", body(i), re.I) for i in items)
    for item in items:
        number = item_number(item)
        limits = cohort_rules(transition, number)
        applies = " ".join(limits) or rule_sentences(transition)[0]  # else the date it comes into force
        current = cited_quotes(body(item), item["amends"] or "", sections, {})
        item["context"] = f"Geltung: {shorten(applies, MAX_RULE)}\n{current}".strip()

        cohort = [t for t in transitions if limits and COHORT_RE.search(body(t))]
        item["links"] = [t["id"] for t in cohort]
        if limits and item["version_date"] >= LINK_SINCE:
            # a limit that names the item is about this change; a single short item is linked with its transition rule
            is_named = number is not None and any(number in item_numbers(s) for s in limits)
            single_short = len(items) == 1 and len(body(item)) < MAX_RULE
            changed = [rule for rule in rules if repealed or changes(item, items, rule)]
            link_rules(changed, [item, *cohort] if (is_named or single_short) else cohort)


def connect_transitions(items: list[dict], transitions: list[dict]) -> None:
    """Explain the bare item numbers in a transition rule: quote the items and link the short ones."""
    first_chunks = {item["ref"]: item for item in reversed(items)}  # of an item split into several chunks
    for chunk in transitions:
        numbers = item_numbers(body(chunk))
        if not numbers and len(items) == 1:
            named = items
        else:
            named = [i for i in items if item_number(i) in numbers and i is first_chunks[i["ref"]]]
        chunk["context"] = "\n".join(f"{i['ref']}: {shorten(body(i), 160)}" for i in named)
        chunk["links"] = [i["id"] for i in named if len(body(i)) < MAX_RULE]


def connect(chunks: list[dict], docs: dict[str, dict]) -> None:
    """Connect every amendment with the document it changes; the chunks are changed in place."""
    for stem, doc in docs.items():
        if doc["metadata"]["doc_type"] != "amendment":
            continue
        own = [c for c in chunks if c["doc"] == stem]
        base = doc["metadata"]["amends_doc"]
        items = [c for c in own if c["section"].startswith("§ 1")]
        transitions = [c for c in own if c["ref"] == "§ 2"]
        rules = [c for c in chunks if c["doc"] == base and c["ref"].startswith("§") and "Ausfertigung" not in c["ref"]]
        sections = {s["section"]: s["text"] for s in docs[base]["sections"]}
        connect_items(items, transitions, rules, sections)
        connect_transitions(items, transitions)


def self_check() -> None:
    """Check single-item amendment linking and narrow repeal matching."""
    item = {
        "id": "a#§ 1", "doc": "a", "section": "§ 1", "ref": "§ 1", "amends": "§ 4",
        "version_date": "2026-02-24", "text": "Header\nIn § 4 Abs. 1 wird etwas geändert.", "context": "", "links": [],
    }
    trans = {
        "id": "a#§ 2", "doc": "a", "section": "§ 2", "ref": "§ 2", "amends": None,
        "version_date": "2026-02-24",
        "text": "Header\n[1] Tritt am 1. März 2026 in Kraft. [2] Gilt erstmalig für WS 2026/27.",
        "context": "", "links": [],
    }
    rule1 = {"id": "b#§ 4 Abs. 1", "doc": "b", "section": "§ 4", "ref": "§ 4 Abs. 1", "text": "H\n(1) Alt.", "links": []}
    rule2 = {"id": "b#§ 5", "doc": "b", "section": "§ 5", "ref": "§ 5", "text": "H\nAndere Regel.", "links": []}
    connect_items([item], [trans], [rule1, rule2], {"§ 4": "(1) Alt."})
    connect_transitions([item], [trans])
    assert rule1["links"] == ["a#§ 1", "a#§ 2"]
    assert rule2["links"] == []
    assert trans["links"] == ["a#§ 1"]
    assert "§ 1:" in trans["context"]

    text = "Header\nDie Prüfungsordnung wird geändert: § 4 Abs. 3 wird aufgehoben."
    para_repeal = {**item, "id": "c#§ 1", "text": text}
    rule3 = {"id": "b#§ 5", "doc": "b", "section": "§ 5", "ref": "§ 5", "text": "H\nAndere Regel.", "links": []}
    connect_items([para_repeal], [trans], [rule3], {"§ 4": "(3) Weg."})
    assert rule3["links"] == []


if __name__ == "__main__":
    self_check()
