"""Guess from the question alone which study programme it is about, so that nobody has to be asked first.

Only names and degree words count. An unclear question gets no programme and is searched in all documents.
"""

import re

AI = r"\b(ai|ki|artificial intelligence)[ -]engineering\b|\baie\b"
INTERNET = r"\binternet[ -]computing\b"
INFORMATIK = r"\b(informatik|computer science)\b"
MATHEMATICS = r"\bmathemati(k|cs)\b"
MASTER = r"\b(master(?!ing|y)|m\.? ?sc\b)"
BACHELOR = r"\b(bachelor|b\.? ?sc\b)"

PROGRAMMES = [
    (AI, "master", "M.Sc. Artificial Intelligence Engineering"),
    (INTERNET, "bachelor", "B.Sc. Internet Computing"),
    (INFORMATIK, "master", "M.Sc. Informatik"),
    (INFORMATIK, "bachelor", "B.Sc. Informatik"),
    (MATHEMATICS, "master", "M.Sc. Mathematics"),
]
# these names exist at one level only, so the question need not mention it
UNIQUE = {"M.Sc. Artificial Intelligence Engineering", "B.Sc. Internet Computing"}


def mentioned_levels(question: str) -> set[str]:
    return {level for level, pattern in (("master", MASTER), ("bachelor", BACHELOR)) if re.search(pattern, question, re.I)}


def guess(question: str) -> tuple[str | None, str | None]:
    """(programme, level); None where the question does not say or names more than one."""
    levels = mentioned_levels(question)
    named = [(programme, level) for pattern, level, programme in PROGRAMMES
             if re.search(pattern, question, re.I) and (level in levels or programme in UNIQUE)]
    if len(named) == 1:
        return named[0]
    return None, levels.pop() if len(levels) == 1 and not named else None


def in_scope(question: str, chunk: dict) -> bool:
    """Whether the chunk can apply to the programme or level the question names."""
    programme, level = guess(question)
    if programme:
        return chunk["programme"] in (programme, f"FIM (all {level} programmes)")
    return level in (None, chunk["level"])


def self_check() -> None:
    assert guess("Pflichtmodule im Master Informatik?") == ("M.Sc. Informatik", "master")
    assert guess("Pflichtmodule im Master Wirtschaftsinformatik?") == (None, "master")
    assert guess("Is a bachelor's thesis required for the master?") == (None, None)
    assert guess("How long is the thesis in AI Engineering?")[0] == "M.Sc. Artificial Intelligence Engineering"
    assert guess("Kann ich vom Bachelor Internet Computing in den Master Informatik wechseln?") == (None, None)
    assert guess("Wie lange dauert die Bachelorarbeit?") == (None, "bachelor")


if __name__ == "__main__":
    self_check()
