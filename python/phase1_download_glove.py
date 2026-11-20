#!/usr/bin/env python3
"""
Download GloVe 6B 50d for Phase 1 real-embedding experiments.

```bash
cd python && python3 phase1_download_glove.py
# writes ../data/glove/glove.6B.50d.txt
```
"""

from __future__ import annotations

import argparse
import io
import zipfile
from pathlib import Path
from urllib.request import urlopen

URLS = [
    "https://nlp.stanford.edu/data/glove.6B.zip",
    # Hugging Face mirror of the same Stanford zip
    "https://huggingface.co/stanfordnlp/glove/resolve/main/glove.6B.zip",
]


def _download(url: str) -> bytes:
    print(f"Trying {url} …")
    with urlopen(url, timeout=600) as resp:
        return resp.read()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--out-dir",
        default=str(Path(__file__).resolve().parents[1] / "data" / "glove"),
    )
    ap.add_argument("--dim", type=int, default=50, choices=[50, 100, 200, 300])
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / f"glove.6B.{args.dim}d.txt"
    if target.exists() and target.stat().st_size > 1_000_000:
        print(f"Already present: {target}")
        return
    data = None
    last_err: Exception | None = None
    for url in URLS:
        try:
            data = _download(url)
            break
        except Exception as e:  # noqa: BLE001 — try next mirror
            last_err = e
            print(f"  failed: {e}")
    if data is None:
        raise SystemExit(f"All downloads failed. Last error: {last_err}")
    print(f"Downloaded {len(data) / 1e6:.1f} MB; extracting glove.6B.{args.dim}d.txt …")
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        name = f"glove.6B.{args.dim}d.txt"
        zf.extract(name, path=out_dir)
    print(f"Wrote {target}")


if __name__ == "__main__":
    main()
