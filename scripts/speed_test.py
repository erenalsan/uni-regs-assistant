"""Measure how long a language model takes on this computer. Needs only Python and a running llama-server (llama.cpp).

Start the server with one model (the commands are in HANDOVER.md), then run in a second window:
    python scripts/speed_test.py
"""

import json
import statistics
import urllib.request
from pathlib import Path

PROMPTS = Path(__file__).resolve().parent.parent / "eval" / "prompts.jsonl"
URL = "http://127.0.0.1:8080/v1/chat/completions"
# the same settings as in notebooks/compare_llms.ipynb; without the cache every prompt is read in full
OPTIONS = {"temperature": 0, "seed": 0, "max_tokens": 600, "cache_prompt": False,
           "chat_template_kwargs": {"enable_thinking": False}}


def ask(messages: list[dict]) -> dict:
    """Send one prompt to llama-server and return its reply."""
    body = json.dumps({"messages": messages, **OPTIONS}).encode()
    request = urllib.request.Request(URL, body, {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=1800) as reply:
        return json.load(reply)


def pick_prompts(count: int = 5) -> list[dict]:
    """Dev prompts spread evenly from the shortest to the longest."""
    prompts = [json.loads(line) for line in PROMPTS.read_text(encoding="utf-8").splitlines()]
    dev = sorted((p for p in prompts if p["split"] == "dev"), key=lambda p: len(p["messages"][1]["content"]))
    return [dev[round(i * (len(dev) - 1) / (count - 1))] for i in range(count)]


def main() -> None:
    """Print the seconds for reading each prompt and writing each answer, and the start of the answer."""
    print(f"{'question':<9}{'prompt tokens':>14}{'read s':>8}{'answer tokens':>15}{'write s':>9}{'total s':>9}")
    totals = []
    for prompt in pick_prompts():
        reply = ask(prompt["messages"])
        timings = reply["timings"]
        read, write = timings["prompt_ms"] / 1000, timings["predicted_ms"] / 1000
        totals.append(read + write)
        print(f"{prompt['id']:<9}{timings['prompt_n']:>14}{read:>8.1f}{timings['predicted_n']:>15}{write:>9.1f}"
              f"{totals[-1]:>9.1f}")
        # ascii(): a Windows console may not be able to print every character
        print("   ", ascii(reply["choices"][0]["message"]["content"][:100]), flush=True)
    print(f"{reply.get('model')}: median {statistics.median(totals):.0f} s per answer, without search and reranking")


if __name__ == "__main__":
    main()
