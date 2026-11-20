#!/usr/bin/env python3
"""Train and smoke-test the usable Slotform system."""

from __future__ import annotations

import sys
from pathlib import Path

# Allow `python python/train_usable.py` from repo root
ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from slotform.pipeline import SlotformSystem, train_default_artifact


def main() -> None:
    repo = ROOT.parent
    out = repo / "artifacts" / "slotform_model.pt"
    demo = repo / "public" / "data" / "slotform_usable.json"
    sys = train_default_artifact(out, demo, seed=0, scale="S")
    # Spawn a new cluster and check compose/generate still works
    new_c = sys.spawn_cluster(seed=7)
    # New cluster's slot-0 token id
    tid0 = new_c * sys.n_slots
    step = sys.generate_next([tid0])
    print(
        f"spawned cluster={new_c} from token {tid0} -> next={step['token_id']} "
        f"(c={step['cluster']}, s={step['slot']}, Δ={step['delta']})"
    )
    sys.save(out)
    print(f"updated {out}")


if __name__ == "__main__":
    main()
