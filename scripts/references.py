"""Resolve references such as "Abs. 1 Satz 1 Nr. 2 Satz 3" to the text they point to."""

import re

# "§ 4 Abs. 1 Satz 1 Nr. 2 Satz 3" or "Abs. 1 und 3" / "Abs. 4 bis 6"
REFERENCE_RE = re.compile(
    r"(?:§ ?(?P<section>\d+[a-z]?) )?Abs\. ?(?P<paragraph>\d+)"
    r"(?: (?P<join>und|bis) (?P<paragraph_end>\d+)"
    r"|(?: S(?:atz|ätzen?) (?P<sentence>\d+))?(?: Nrn?\. (?P<item>\d+))?(?: Satz (?P<item_sentence>\d+))?)"
)
# What follows a reference to another law, or to the general regulations (AStuPO)
OTHER_LAW_RE = re.compile(r"[^.;,]{0,30}\b(?:Bay\w+|HSchPrüferV|MuSchG|BEEG|Immatrikulationssatzung)")
GENERAL_RULES_RE = re.compile(r"[^.;,]{0,30}\bAStuPO\b")
MAX_QUOTE = 220  # characters
MAX_QUOTES = 3  # per chunk


def paragraphs(section_text: str) -> dict[str, str]:
    """{"1": "(1) ...", "2": "(2) ..."}; a section without numbered paragraphs has none."""
    parts = re.split(r"\n(?=\(\d+\) )", section_text)
    return {m.group(1): part for part in parts if (m := re.match(r"\((\d+)\) ", part))}


def sentence(text: str, number: str | None) -> str:
    """Sentence "[number] ..." of the text; the whole text if there is no such sentence."""
    match = re.search(rf"\[{number}\] (.*?)(?=\[\d+\] |$)", text, flags=re.S) if number else None
    return match.group(1) if match else text


def item(text: str, number: str) -> str:
    """List item "number. ..." of the text; the whole text if there is no such item."""
    match = re.search(rf"(?:^|\s){number}\. (.*?)(?=\s{int(number) + 1}\. |$)", text, flags=re.S)
    return match.group(1) if match else text


def quote(paragraph: str, match: re.Match) -> str:
    """The cited part of a paragraph, shortened."""
    if match["item"]:
        text = sentence(item(paragraph, match["item"]), match["item_sentence"])
    else:
        text = sentence(paragraph, match["sentence"])
    text = re.sub(r"^\(\d+\) |\[\d+\] ", "", text)  # without paragraph and sentence numbers
    text = re.sub(r"\s+", " ", text).strip()
    return text if len(text) <= MAX_QUOTE else text[:MAX_QUOTE].rsplit(" ", 1)[0] + " …"


def named_section(text: str, previous: tuple[int, str | None] | None, match: re.Match) -> str | None:
    """The § a reference names itself or shares with the one before it: "§ 5 Abs. 2 und Abs. 4"."""
    if match["section"] or previous is None:
        return match["section"]
    end, section = previous
    return section if re.fullmatch(r",? ?(?:und|oder|sowie|bis)? ?", text[end:match.start()]) else None


def paragraph_numbers(match: re.Match) -> list[str]:
    """Paragraph numbers named by a reference match: "Abs. 1 und 3" -> ["1", "3"], "Abs. 4 bis 6" -> ["4", "5", "6"]."""
    start = int(match["paragraph"])
    if not match["join"]:
        return [str(start)]
    end = int(match["paragraph_end"])
    if match["join"] == "und":
        return [str(start), str(end)]
    return [str(number) for number in range(start, min(end, start + MAX_QUOTES - 1) + 1)]


def cited_quotes(text: str, section: str, own: dict[str, str], general: dict[str, str]) -> str:
    """Quotes for the references in text. own and general map "§ 4" to the section text of the document itself
    and of the AStuPO; references to other laws are skipped."""
    quotes: dict[str, str] = {}  # quote -> the reference as written in the text
    previous = None  # (end, §) of the reference before
    for match in REFERENCE_RE.finditer(text):
        named = named_section(text, previous, match)
        previous = (match.end(), named)
        after_article = re.search(r"Art\.? ?\d+[a-z]? $", text[:match.start()])  # "Art. 5 Abs. 2": a state law
        if after_article or OTHER_LAW_RE.match(text, match.end()):
            continue
        sections = general if GENERAL_RULES_RE.match(text, match.end()) else own
        target = f"§ {named}" if named else section
        para_map = paragraphs(sections.get(target, ""))
        for para_no in paragraph_numbers(match):
            paragraph = para_map.get(para_no)
            if paragraph and paragraph[:60] not in text:  # no need to quote what the text itself contains
                label = match.group(0) if not match["join"] else f"{target} Abs. {para_no}"
                quotes.setdefault(quote(paragraph, match), label)
    return "\n".join(f"{name}: {cited}" for cited, name in list(quotes.items())[:MAX_QUOTES])


def self_check() -> None:
    """Check multi-paragraph, shared-section and external-law reference resolution."""
    own = {
        "§ 4": "(1) Eins.\n(2) Zwei.\n(3) Drei.\n(4) Vier.\n(5) Fünf.\n(6) Sechs.",
        "§ 5": "(2) Fünf-Zwei.\n(4) Fünf-Vier.",
    }
    assert cited_quotes("Siehe Abs. 1 und 3.", "§ 4", own, {}) == "§ 4 Abs. 1: Eins.\n§ 4 Abs. 3: Drei."
    quotes = cited_quotes("Siehe Abs. 4 bis 6.", "§ 4", own, {})
    assert quotes == "§ 4 Abs. 4: Vier.\n§ 4 Abs. 5: Fünf.\n§ 4 Abs. 6: Sechs."
    assert cited_quotes("Siehe § 5 Abs. 2 und Abs. 4.", "§ 4", own, {}) == "§ 5 Abs. 2: Fünf-Zwei.\nAbs. 4: Fünf-Vier."
    assert cited_quotes("Gemäß Art. 5 Abs. 2 BayHIG.", "§ 4", own, {}) == ""


if __name__ == "__main__":
    self_check()
