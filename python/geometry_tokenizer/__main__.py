"""python -m geometry_tokenizer — self-check + demo round-trip."""

from __future__ import annotations

import json

from geometry_tokenizer import GeometryTokenizer


def main():
    tok = GeometryTokenizer(d=32, seed=0)
    gates = tok.self_check()
    demo = tok.roundtrip_text("duck walk gorilla hand")
    print(json.dumps({"self_check": gates, "demo": demo}, indent=2))
    raise SystemExit(0 if gates["passes"] else 1)


if __name__ == "__main__":
    main()
