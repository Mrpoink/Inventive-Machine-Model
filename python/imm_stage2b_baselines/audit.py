"""Source audit: eligible arms must not call apply_law / rebuild / snap on train path."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parent
FORBIDDEN = ("apply_law(", "rebuild(", "snap(")


def audit_sources() -> list[str]:
    hits: list[str] = []
    for path in sorted(ROOT.glob("*.py")):
        if path.name in {"audit.py", "verify.py"}:
            continue
        text = path.read_text()
        # train/rollout paths live in model.py and campaign.py
        if path.name not in {"model.py", "campaign.py"}:
            continue
        for token in FORBIDDEN:
            if token in text:
                # allow comments / docs mentioning the names
                for line_no, line in enumerate(text.splitlines(), start=1):
                    stripped = line.strip()
                    if stripped.startswith("#") or stripped.startswith('"""') or stripped.startswith("'''"):
                        continue
                    if token in line and "audit" not in line.lower():
                        hits.append(f"{path.name}:{line_no}:{token}")
    return hits
