"""Measure how long the language models take on this computer. Needs only Python and a running Ollama.

    python scripts/speed_test.py                      both models
    python scripts/speed_test.py gemma4:e4b-it-qat    one model
"""

import json
import statistics
import sys
import time
import urllib.request
from pathlib import Path

PROMPTS = Path(__file__).resolve().parent.parent / "eval" / "prompts.jsonl"
URL = "http://127.0.0.1:11434/api/"
MODELS = ["gemma4:e4b-it-qat", "gemma4:26b-a4b-it-qat"]
# the same settings as in notebooks/compare_llms.ipynb
OPTIONS = {"temperature": 0, "seed": 0, "num_ctx": 16384, "num_predict": 600}


def post(path: str, payload: dict) -> dict:
    """Send a request to Ollama and return its reply."""
    request = urllib.request.Request(URL + path, json.dumps(payload).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=1800) as reply:
        return json.load(reply)


def pick_prompts(count: int = 5) -> list[dict]:
    """Dev prompts spread evenly from the shortest to the longest."""
    prompts = [json.loads(line) for line in PROMPTS.read_text(encoding="utf-8").splitlines()]
    dev = sorted((p for p in prompts if p["split"] == "dev"), key=lambda p: len(p["messages"][1]["content"]))
    return [dev[round(i * (len(dev) - 1) / (count - 1))] for i in range(count)]


def measure(model: str, prompts: list[dict]) -> None:
    """Print the seconds for loading the model, reading each prompt and writing each answer."""
    start = time.perf_counter()
    post("generate", {"model": model, "stream": False, "options": OPTIONS})  # without a prompt it only loads the model
    load = time.perf_counter() - start
    print(f"\n{model}: loaded in {load:.0f} s\n{'question':<9}{'prompt tokens':>14}{'read s':>8}{'answer tokens':>15}"
          f"{'write s':>9}{'total s':>9}")
    totals = []
    for prompt in prompts:
        reply = post("chat", {"model": model, "messages": prompt["messages"], "stream": False, "think": False,
                              "options": OPTIONS})
        read, write = reply.get("prompt_eval_duration", 0) / 1e9, reply.get("eval_duration", 0) / 1e9
        totals.append(read + write)
        print(f"{prompt['id']:<9}{reply.get('prompt_eval_count', 0):>14}{read:>8.1f}{reply.get('eval_count', 0):>15}"
              f"{write:>9.1f}{totals[-1]:>9.1f}", flush=True)
    print(f"median {statistics.median(totals):.0f} s per answer, without search and reranking")
    post("generate", {"model": model, "stream": False, "keep_alive": 0})  # free the memory for the next model


if __name__ == "__main__":
    for name in sys.argv[1:] or MODELS:
        measure(name, pick_prompts())
