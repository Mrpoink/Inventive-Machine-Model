"""Run the pre-registered repair campaign.

Eval seeds are 0–3. Seed 100 is debug and is not aggregated.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from verified_repair.ces import run_ces_seed
from verified_repair.gates import judge_all
from verified_repair.gorilla import run_gorilla_seed
from verified_repair.lattice import run_lattice_seed
from verified_repair.prereg import SEEDS_EVAL, prereg_hash, render_prereg_md
from verified_repair.util import to_py

REPO = Path(__file__).resolve().parents[2]
STORE_DOCS = Path("/cursor/stores/bc-2f2b707f-b5e4-489f-9f8c-a4db0006b184/docs")


def write_prereg() -> str:
    text = render_prereg_md()
    repo_path = REPO / "docs" / "VERIFIED_REPAIR_PREREGISTER.md"
    store_path = STORE_DOCS / "verified-repair-preregister.md"
    repo_path.write_text(text)
    store_path.write_text(text)
    return prereg_hash()


def _summarize_lattice(row: dict) -> str:
    acc = {arm: float(np_mean(bits)) for arm, bits in row["test_acc80"].items()}
    return (
        f"lattice seed {row['seed']} selected={row['selected_imm']} "
        f"ridge={acc['ridge']:.3f} nrls={acc['nrls']:.3f} gd={acc['gd8']:.3f} "
        f"control={row['control_addr']:.3f} same={row['same_address_demos']}"
    )


def _summarize_ces(row: dict) -> str:
    return (
        f"ces seed {row['seed']} uncond={row['uncond_t4']:.3f} ctx={row['ctx_t4']:.3f} "
        f"closed={row['closed_t4']:.3f} hard={row['hard_t4']:.3f} "
        f"rho={row['rho_ctx']:.3f} sanity={row['sanity_plus1_t1']:.3f} "
        f"per_law={row['ctx_per_law']}"
    )


def _summarize_gorilla(row: dict) -> str:
    ann = row["anneal"]
    return (
        f"gorilla seed {row['seed']} zero={row['zero_shot']:.3f} one={row['one_bit']:.3f} "
        f"swap={row['one_bit_mu_swap']:.3f} gauss={row['gauss_one_bit']:.3f} "
        f"duck={row['duck_one_bit']:.3f} delta={ann['delta']:.4f} lift={ann['lift']:.3f} "
        f"ann_xfer={ann['transfer']:.3f} ridge={row['ridge_frame']:.3f}"
    )


def np_mean(bits) -> float:
    if not bits:
        return 0.0
    return float(sum(bits) / len(bits))


def run_seeds(seeds: list[int]) -> dict:
    lattice, ces, gorilla = {}, {}, {}
    for seed in seeds:
        print(f"--- seed {seed} lattice", flush=True)
        lattice[str(seed)] = run_lattice_seed(seed)
        print(_summarize_lattice(lattice[str(seed)]), flush=True)
        print(f"--- seed {seed} gorilla", flush=True)
        gorilla[str(seed)] = run_gorilla_seed(seed)
        print(_summarize_gorilla(gorilla[str(seed)]), flush=True)
        print(f"--- seed {seed} ces", flush=True)
        ces[str(seed)] = run_ces_seed(seed)
        print(_summarize_ces(ces[str(seed)]), flush=True)
    return {
        "prereg_hash": prereg_hash(),
        "seeds": seeds,
        "lattice": lattice,
        "ces": ces,
        "gorilla": gorilla,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--write-prereg", action="store_true")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS_EVAL))
    parser.add_argument(
        "--out",
        default=str(REPO / "public" / "data" / "verified_repair" / "campaign.json"),
    )
    args = parser.parse_args()
    if args.write_prereg:
        digest = write_prereg()
        print(f"wrote prereg {digest}", flush=True)
        if args.seeds == list(SEEDS_EVAL) and not any(s == 100 for s in args.seeds):
            # Writing the gates is a separate step from scoring.
            if "--seeds" not in __import__("sys").argv:
                return
    payload = to_py(run_seeds(args.seeds))
    eval_seeds = [s for s in args.seeds if s in SEEDS_EVAL]
    if eval_seeds == list(SEEDS_EVAL):
        payload["judgment"] = judge_all(payload)
        payload["claims"] = payload["judgment"]["claims"]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2))
    print(f"wrote {out}", flush=True)
    if "claims" in payload:
        print(json.dumps(payload["claims"], indent=2), flush=True)


if __name__ == "__main__":
    main()
