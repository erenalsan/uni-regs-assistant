"""The prompt for the language model: the rules, the numbered passages and the question. Needs only Python."""

import re

from translate import is_english

# The passages contain sentence numbers such as "[2]", so passages are called [P2] to keep the two apart.
# The sentence numbers stay in the text because rules refer to them ("Satz 2").
SYSTEM = """You answer questions of students about the study and examination regulations of the Faculty of Computer \
Science and Mathematics (FIM), University of Passau.
Rules:
- Use only the passages below. Do not add anything from your own knowledge.
- Answer in at most five sentences, in the language named after the question.
- After every statement cite its passage, for example [P2]. Plain numbers such as [2] inside a passage only count its \
sentences; never cite them.
- If the rule differs between programmes, or between students who started at different times, say which rule applies \
to whom.
- If the passages do not answer the question, begin the answer with NOT_COVERED and say in one sentence that the \
regulations you have do not answer it."""
# how a refusal by the last rule starts, also with light Markdown around the marker
REFUSAL_RE = re.compile(r"""^[\s*_`#"']*NOT_COVERED\b""")


def plain(text: str) -> str:
    """The text on one line and without sentence numbers, the way references.quote() writes quotes."""
    return re.sub(r"\s+", " ", re.sub(r"\[\d+\] ", "", text))


def is_repeated(line: str, present: str) -> bool:
    """Whether a context line quotes the beginning of a whole passage that is in the prompt anyway.
    A quoted sentence ("Abs. 1 Satz 2: ...") stays, because it points to the exact place."""
    label, _, quoted = line.partition(": ")
    return bool(re.fullmatch(r"(§ \S+ ?)?((Abs|Nr)\. \S+)?", label)) and quoted.endswith(" …") \
        and plain(quoted).removesuffix(" …") in present


def prompt_texts(passages: list[dict]) -> list[str]:
    """Text and quotes of every passage, without the quotes that repeat a passage of the same document and prompt."""
    texts = []
    for chunk in passages:
        present = "\n".join(plain(other["text"]) for other in passages if other["doc"] == chunk["doc"])
        quotes = [line for line in chunk["context"].splitlines() if not is_repeated(line, present)]
        texts.append("\n".join([chunk["text"], *quotes]).strip())
    return texts


def user_message(question: str, passages: list[str]) -> str:
    """The numbered passages, the question, and the language of the answer."""
    # named explicitly because small models drift into the language of the passages
    language = "English" if is_english(question) else "German"
    numbered = "\n\n".join(f"[P{number}] {text}" for number, text in enumerate(passages, 1))
    return f"Passages:\n\n{numbered}\n\nQuestion: {question}\nAnswer in {language}."


def prompt_messages(question: str, passages: list[str]) -> list[dict]:
    """The chat messages for the language model. passages are the prompt_texts()."""
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user_message(question, passages)}]


def self_check() -> None:
    """A quote goes only when its passage is in the prompt."""
    rule = {"doc": "d", "text": "Header\n(3) [1] Eins gilt.\n[2] Zwei gilt.", "context": ""}
    citing = {"doc": "d", "text": "Header\n(1) Siehe Abs. 3.",
              "context": "Abs. 3: Eins gilt. Zwei …\nAbs. 3 Satz 2: Zwei gilt."}
    assert prompt_texts([citing, rule])[0] == "Header\n(1) Siehe Abs. 3.\nAbs. 3 Satz 2: Zwei gilt."
    assert prompt_texts([citing])[0].count("\n") == 3


if __name__ == "__main__":
    self_check()
