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
LINK_SINCE = "2021"
COHORT_RE = re.compile(r"erstmal|weiterhin|keine Anwendung")
ITEM_NUMBERS_RE = re.compile(r"(?:Nrn?\.|Nummern?) (\d+(?:(?:,| und| sowie) \d+)*)")
PARAGRAPH_RE = re.compile(r"Abs(?:atz|\.) ?(\d+)")
MAX_RULE = 500


def body(chunk: dict) -> str:
    return chunk["text"].split("\n", 1)[1]


def rule_sentences(transition: str) -> list[str]:
    """Sentences of the last §; the numbered exceptions of one sentence count as sentences of their own."""
    return [s.strip() for s in re.split(r"(?=\[\d+\] )|\s(?=\d\. § 1 Nr)", transition) if s and s.strip()]


def item_numbers(sentence: str) -> set[str]:
    return {n for group in ITEM_NUMBERS_RE.findall(sentence) for n in re.findall(r"\d+", group)}


def cohort_rules(transition: str, item: str | None) -> list[str]:
    """Sentences that limit an item to some students; rules without item numbers apply to every item."""
    rules = [s for s in rule_sentences(transition) if COHORT_RE.search(s)]
    general = [s for s in rules if not item_numbers(s)]
    return [s for s in rules if item in item_numbers(s)] + general


def item_number(chunk: dict) -> str | None:
    match = re.fullmatch(r"§ 1 Nr\. (\d+)", chunk["ref"])
    return match.group(1) if match else None


def changed_paragraphs(chunks: list[dict]) -> set[str]:
    return {n for c in chunks for n in PARAGRAPH_RE.findall(re.sub(r"„[^“]*“", "", body(c)))}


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
    return text if len(text) <= limit else text[:limit].rsplit(" ", 1)[0] + " …"


def connect_amendment(items: list[dict], transitions: list[dict], rules: list[dict], sections: dict[str, str]) -> None:
    """Fill context and links for one amendment and the rule chunks of the document it changes."""
    transition = "\n".join(map(body, transitions))
    repealed = any("wird aufgehoben" in body(item) for item in items)
    for item in items:
        number = item_number(item)
        limits = cohort_rules(transition, number)
        applies = " ".join(limits) or rule_sentences(transition)[0]
        current = cited_quotes(body(item), item["amends"] or "", sections, {})
        item["context"] = f"Geltung: {shorten(applies, MAX_RULE)}\n{current}".strip()
        cohort = [t for t in transitions if limits and COHORT_RE.search(body(t))]
        item["links"] = [t["id"] for t in cohort]
        numbered = number is not None and any(number in item_numbers(s) for s in limits)
        for rule in rules:
            if limits and item["version_date"] >= LINK_SINCE and (repealed or changes(item, items, rule)):
                rule["links"] += [c["id"] for c in ([item] if numbered else []) + cohort if c["id"] not in rule["links"]]
    for chunk in transitions:
        numbers = item_numbers(body(chunk))
        first_chunks = {i["ref"]: i for i in reversed(items)}
        named = [i for i in items if item_number(i) in numbers and i is first_chunks[i["ref"]]]
        chunk["context"] = "\n".join(f"{i['ref']}: {shorten(body(i), 160)}" for i in named)
        chunk["links"] = [i["id"] for i in named if len(body(i)) < MAX_RULE]


def connect(chunks: list[dict], docs: dict[str, dict]) -> None:
    for stem, doc in docs.items():
        if doc["metadata"]["doc_type"] != "amendment":
            continue
        own = [c for c in chunks if c["doc"] == stem]
        base = doc["metadata"]["amends_doc"]
        connect_amendment(
            items=[c for c in own if c["section"].startswith("§ 1")],
            transitions=[c for c in own if c["ref"] == "§ 2"],
            rules=[c for c in chunks if c["doc"] == base and c["ref"].startswith("§") and "Ausfertigung" not in c["ref"]],
            sections={s["section"]: s["text"] for s in docs[base]["sections"]},
        )
