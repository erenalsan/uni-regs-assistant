"""Guess from the question alone which study programme it is about, so that nobody has to be asked first.

Only names and degree words count. An unclear question gets no programme and is searched in all documents.
"""

import re

# How questions name a programme or a degree level, in German and English. Upper and lower case do not matter.
AI = r"\b(ai|ki|artificial intelligence)[ -]engineering\b|\baie\b"
INTERNET = r"\binternet[ -]computing\b"
INFORMATIK = r"\b(informatik|computer science)\b"
MATHEMATICS = r"\bmathemati(k|cs)\b"
# also matches "Masterarbeit" and "Masterstudium", but not the English words "mastering" and "mastery"
MASTER = r"\b(master(?!ing|y)|m\.? ?sc\b)"
BACHELOR = r"\b(bachelor|b\.? ?sc\b)"

# (pattern, level, name in metadata.csv)
PROGRAMMES = [
    (AI, "master", "M.Sc. Artificial Intelligence Engineering"),
    (INTERNET, "bachelor", "B.Sc. Internet Computing"),
    (INFORMATIK, "master", "M.Sc. Informatik"),
    (INFORMATIK, "bachelor", "B.Sc. Informatik"),
    (MATHEMATICS, "master", "M.Sc. Mathematics"),
]
LEVELS = {programme: level for _, level, programme in PROGRAMMES}
# These names exist at one level only, so the question need not mention "Master" or "Bachelor".
# Mathematics is missing here because there is a bachelor too, although its regulations are not among our documents.
UNIQUE = {"M.Sc. Artificial Intelligence Engineering", "B.Sc. Internet Computing"}


def mentioned_levels(question: str) -> set[str]:
    """Which degree levels the question names, as a word or as "M.Sc." or "B.Sc."."""
    patterns = {"master": MASTER, "bachelor": BACHELOR}
    return {level for level, pattern in patterns.items() if re.search(pattern, question, re.I)}


def guess(question: str) -> tuple[str | None, str | None]:
    """(programme, level); None where the question does not say or names more than one."""
    levels = mentioned_levels(question)
    named = [(programme, level) for pattern, level, programme in PROGRAMMES
             if re.search(pattern, question, re.I) and (level in levels or programme in UNIQUE)]
    if len(named) == 1:
        return named[0]
    if named or len(levels) != 1:  # several programmes, both levels or none: search everything
        return None, None
    return None, levels.pop()


def in_scope(question: str, chunk: dict, chosen: str | None = None) -> bool:
    """Whether the chunk can apply to the chosen programme, or else to the programme or level the question names."""
    programme, level = (chosen, LEVELS[chosen]) if chosen else guess(question)
    if programme:
        return chunk["programme"] in (programme, f"FIM (all {level} programmes)")
    return level in (None, chunk["level"])


def self_check() -> None:
    """Examples that went wrong once or are easy to get wrong."""
    assert guess("Pflichtmodule im Master Informatik?") == ("M.Sc. Informatik", "master")
    assert guess("Pflichtmodule im Master Wirtschaftsinformatik?") == (None, "master")
    assert guess("Is a bachelor's thesis required for the master?") == (None, None)
    assert guess("How long is the thesis in AI Engineering?")[0] == "M.Sc. Artificial Intelligence Engineering"
    assert guess("Kann ich vom Bachelor Internet Computing in den Master Informatik wechseln?") == (None, None)
    assert guess("Wie lange dauert die Bachelorarbeit?") == (None, "bachelor")
    general = {"programme": "FIM (all master programmes)", "level": "master"}
    assert in_scope("Wie lange dauert die Bachelorarbeit?", general, "M.Sc. Informatik")
    assert not in_scope("Wie lange dauert die Arbeit?", general, "B.Sc. Informatik")


if __name__ == "__main__":
    self_check()
