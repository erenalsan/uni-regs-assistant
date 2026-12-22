"""Translate English questions to German, the language of the regulations (Helsinki-NLP/opus-mt-en-de, CPU)."""

import json
import re
from pathlib import Path

MODEL_ID = "Helsinki-NLP/opus-mt-en-de"
# Hugging Face's own safetensors conversion; the main branch only has an old pickle, which could run code on loading
REVISION = "0012d6d6ff4b4dd06bee042d3294295f0e587abd"
CACHE = Path(__file__).resolve().parent.parent / "data" / "processed" / "embeddings" / "translations.json"
ENGLISH = set("the is are do does did can could how what when where which who why my i if of to for a and it must am be any all have has there not this that as or with".split())
GERMAN = set("der die das ist sind kann darf muss wie was wann wo welche wer warum mein ich wenn von zu für im ein eine und es".split())


def is_english(question: str) -> bool:
    words = re.findall(r"\w+", question.lower())
    return sum(w in ENGLISH for w in words) > sum(w in GERMAN for w in words)


def translate_new(questions: list[str]) -> list[str]:
    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=REVISION)
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_ID, revision=REVISION, dtype=torch.float32).eval()
    result = []
    for start in range(0, len(questions), 16):
        batch = tokenizer(questions[start:start + 16], padding=True, truncation=True, return_tensors="pt")
        with torch.inference_mode():
            result += tokenizer.batch_decode(model.generate(**batch, num_beams=4, max_new_tokens=128),
                                             skip_special_tokens=True)
    return result


def to_german(questions: list[str]) -> list[str]:
    """German questions stay as they are; every translation is computed once."""
    known = json.loads(CACHE.read_text(encoding="utf-8")) if CACHE.exists() else {}
    new = [q for q in dict.fromkeys(questions) if is_english(q) and q not in known]
    if new:
        known |= zip(new, translate_new(new))
        CACHE.parent.mkdir(parents=True, exist_ok=True)
        CACHE.write_text(json.dumps(known, ensure_ascii=False, indent=1), encoding="utf-8")
    return [known[q] if is_english(q) else q for q in questions]
