#!/usr/bin/env python3
"""CLI for the usable Slotform system."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from slotform.pipeline import SlotformSystem, train_default_artifact


def main() -> None:
    ap = argparse.ArgumentParser(description="Slotform usable model CLI")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_train = sub.add_parser("train", help="Train default synthetic Slotform system")
    p_train.add_argument("--out", default="artifacts/slotform_model.pt")
    p_train.add_argument("--demo-json", default="public/data/slotform_usable.json")
    p_train.add_argument("--scale", choices=["S", "M"], default="S")
    p_train.add_argument("--seed", type=int, default=0)

    p_gen = sub.add_parser("generate", help="Generate from a saved model")
    p_gen.add_argument("--model", default="artifacts/slotform_model.pt")
    p_gen.add_argument("--start", type=int, nargs="+", default=[0])
    p_gen.add_argument("--steps", type=int, default=8)

    p_spawn = sub.add_parser("spawn-cluster", help="Add a new cluster and save")
    p_spawn.add_argument("--model", default="artifacts/slotform_model.pt")
    p_spawn.add_argument("--out", default="artifacts/slotform_model.pt")
    p_spawn.add_argument("--seed", type=int, default=0)

    p_next = sub.add_parser("next", help="One-step next-token prediction")
    p_next.add_argument("--model", default="artifacts/slotform_model.pt")
    p_next.add_argument("--context", type=int, nargs="+", required=True)

    args = ap.parse_args()
    if args.cmd == "train":
        train_default_artifact(args.out, args.demo_json, args.seed, args.scale)
    elif args.cmd == "generate":
        sys = SlotformSystem.load(args.model)
        ids = sys.generate(args.start, steps=args.steps)
        print(json.dumps({"sequence": ids}, indent=2))
    elif args.cmd == "spawn-cluster":
        sys = SlotformSystem.load(args.model)
        new_id = sys.spawn_cluster(seed=args.seed)
        sys.save(args.out)
        print(json.dumps({"new_cluster_id": new_id, "n_clusters": sys.lattice.n_clusters}))
    elif args.cmd == "next":
        sys = SlotformSystem.load(args.model)
        out = sys.generate_next(args.context)
        print(json.dumps(out, indent=2))
    else:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
