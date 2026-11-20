#!/usr/bin/env python3
"""Download WikiText-2 raw train/valid splits for Phase 2."""

from __future__ import annotations

import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "wikitext-2-raw"
URLS = {
    "wiki.train.raw": [
        "https://raw.githubusercontent.com/pytorch/examples/main/word_language_model/data/wikitext-2/train.txt",
        "https://huggingface.co/datasets/Salesforce/wikitext/resolve/main/wikitext-2-raw-v1/wiki.train.raw",
    ],
    "wiki.valid.raw": [
        "https://raw.githubusercontent.com/pytorch/examples/main/word_language_model/data/wikitext-2/valid.txt",
        "https://huggingface.co/datasets/Salesforce/wikitext/resolve/main/wikitext-2-raw-v1/wiki.valid.raw",
    ],
}


def _fetch(url: str, dest: Path) -> None:
    print(f"GET {url}", flush=True)
    req = urllib.request.Request(url, headers={"User-Agent": "CPA-phase2/1.0"})
    with urllib.request.urlopen(req, timeout=120) as r, dest.open("wb") as f:
        f.write(r.read())


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for name, mirrors in URLS.items():
        dest = OUT / name
        if dest.exists() and dest.stat().st_size > 1000:
            print(f"exists {dest} ({dest.stat().st_size} bytes)", flush=True)
            continue
        last = None
        for url in mirrors:
            try:
                _fetch(url, dest)
                print(f"wrote {dest} ({dest.stat().st_size} bytes)", flush=True)
                last = None
                break
            except Exception as e:  # noqa: BLE001
                last = e
                print(f"  fail: {e}", flush=True)
        if last is not None:
            raise SystemExit(f"Could not download {name}: {last}")
    print(f"OK → {OUT}")


if __name__ == "__main__":
    main()
