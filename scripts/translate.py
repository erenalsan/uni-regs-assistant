"""Detect English questions and translate them to German, the language of the regulations (on the CPU).

Searching with the translation did not help enough to keep it (see eval/results.md). The evaluation still measures it,
and the prompts use is_english() to tell the language model in which language to answer.
"""

import json
import re
from pathlib import Path

MODEL_ID = "Helsinki-NLP/opus-mt-en-de"
# Hugging Face's own safetensors conversion; the main branch only has an old pickle, which could run code on loading
REVISION = "0012d6d6ff4b4dd06bee042d3294295f0e587abd"
BATCH = 16
CACHE = Path(__file__).resolve().parent.parent / "data" / "processed" / "embeddings" / "translations.json"

# Words typical of one language in questions. "in" and "an" are left out because both languages use them all the time.
ENGLISH = set(
    "the is are do does did can could how what when where which who why my i if of to for a and it must am be any all "
    "have has there not this that as or with".split()
)
GERMAN = set(
    "der die das ist sind kann darf muss wie was wann wo welche wer warum mein ich wenn von zu für im ein eine und es"
    .split()
)


def is_english(question: str) -> bool:
    """Whether the question has more typical English than typical German words."""
    words = re.findall(r"\w+", question.lower())
    return sum(word in ENGLISH for word in words) > sum(word in GERMAN for word in words)


def translate_new(questions: list[str]) -> list[str]:
    """Run the model on questions that are not in the cache yet."""
    # imported here because loading torch takes seconds and is not needed when everything is cached
    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=REVISION)
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_ID, revision=REVISION, dtype=torch.float32).eval()
    german = []
    for start in range(0, len(questions), BATCH):
        batch = tokenizer(questions[start:start + BATCH], padding=True, truncation=True, return_tensors="pt")
        with torch.inference_mode():
            tokens = model.generate(**batch, num_beams=4, max_new_tokens=128)
        german += tokenizer.batch_decode(tokens, skip_special_tokens=True)
    return german


def to_german(questions: list[str]) -> list[str]:
    """German questions stay as they are; every English one is translated once and then read from the cache."""
    known = json.loads(CACHE.read_text(encoding="utf-8")) if CACHE.exists() else {}
    new = [q for q in dict.fromkeys(questions) if is_english(q) and q not in known]
    if new:
        known |= zip(new, translate_new(new))
        CACHE.parent.mkdir(parents=True, exist_ok=True)
        CACHE.write_text(json.dumps(known, ensure_ascii=False, indent=1), encoding="utf-8")
    return [known[q] if is_english(q) else q for q in questions]
