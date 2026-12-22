"""Download the regulation documents listed in metadata.csv into data/raw/.

Usage (from the project root):
    python scripts/download.py

- Skips files that already exist, so it is safe to re-run.
- Waits between requests to stay polite to the university server.
- Uses only the Python standard library.
"""

import csv
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
METADATA = ROOT / "metadata.csv"
RAW_DIR = ROOT / "data" / "raw"
DELAY_SECONDS = 3
USER_AGENT = "uni-regs-assistant/0.1 (student research project)"


def download(url: str, target: Path) -> None:
    """Save the file behind the url."""
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=60) as response:
        target.write_bytes(response.read())


def main() -> None:
    """Download what is missing and report what failed."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    with METADATA.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    skipped, failed = 0, []
    for i, row in enumerate(rows, start=1):
        target = RAW_DIR / row["file"]
        if target.exists():
            print(f"[{i}/{len(rows)}] skip (exists): {row['file']}")
            skipped += 1
            continue

        print(f"[{i}/{len(rows)}] downloading: {row['file']}")
        try:
            download(row["url"], target)
        except Exception as exc:  # report and continue with the rest
            print(f"    failed: {exc}")
            failed.append(row["file"])
        time.sleep(DELAY_SECONDS)

    print(f"\nDone: {len(rows) - skipped - len(failed)} downloaded, {skipped} skipped, {len(failed)} failed")
    print("".join(f"  - {name}\n" for name in failed), end="")


if __name__ == "__main__":
    main()
