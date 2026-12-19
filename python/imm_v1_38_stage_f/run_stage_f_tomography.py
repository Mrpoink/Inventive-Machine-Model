"""CLI Runner for Stage F White-Box Mechanistic Tomography (CPU-Only, Zero-Grad)."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import time
from typing import Any

from imm_v1_36_scaling.models_1_36 import enforce_strict_fp32
from imm_v1_38_stage_f import SCHEMA_TOMOGRAPHY_SUMMARY, SIGNED_BY_MODEL
from imm_v1_38_stage_f.probes_f1_f8 import run_all_probes_f1_f8
from imm_v1_38_stage_f.tomography_core import (
    CHECKPOINT_SPECS,
    load_imm_purelm_checkpoint,
    run_zero_grad_verified,
)

DEFAULT_OUT_DIR = Path("/data/imm_v1_38_stage_f_tomography_out")

PASS1_DEFAULT_MODELS: tuple[str, ...] = (
    "stage_c_M_1M",
    "stage_c_XL_10M",
    "stage_c_XXL_30M",
    "stage_e_M_1M",
    "stage_e_XL_10M_200M",
)

PASS2_DEFAULT_MODELS: tuple[str, ...] = (
    "stage_e_M_1M",
    "stage_e_XL_10M_50M",
    "stage_e_XL_10M_100M",
    "stage_e_XL_10M_200M",
)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    with tmp.open("w", encoding="utf-8") as fh:
        fh.write(json.dumps(payload, indent=2) + "\n")
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def _parse_models_arg(raw_models: list[str] | None, pass_name: str, smoke: bool) -> list[str]:
    if not raw_models:
        if smoke:
            return ["stage_e_M_1M"]
        return list(PASS1_DEFAULT_MODELS if pass_name == "pass1_cpu" else PASS2_DEFAULT_MODELS)
    out: list[str] = []
    for item in raw_models:
        for tok in str(item).split(","):
            t = tok.strip()
            if t:
                if t not in CHECKPOINT_SPECS:
                    raise ValueError(f"Unknown checkpoint_id={t!r}; allowed={sorted(CHECKPOINT_SPECS.keys())}")
                out.append(t)
    return out


def run_tomography_suite(
    *,
    pass_name: str = "pass1_cpu",
    out_dir: Path = DEFAULT_OUT_DIR,
    models: list[str] | None = None,
    max_lag: int = 4096,
    smoke: bool = False,
) -> dict[str, Any]:
    """Run F1..F8 tomography across selected checkpoints and write atomic per-ckpt & summary JSONs."""
    enforce_strict_fp32()
    t_start = time.perf_counter()
    ckpt_ids = _parse_models_arg(models, pass_name, smoke)
    eff_max_lag = min(int(max_lag), 128) if smoke else int(max_lag)

    out_dir.mkdir(parents=True, exist_ok=True)
    checkpoints_out: dict[str, Any] = {}
    all_zero_grad = True

    for cid in ckpt_ids:
        t_c0 = time.perf_counter()
        lc = load_imm_purelm_checkpoint(cid)
        probe_res, zg_info = run_zero_grad_verified(
            lc.model,
            run_all_probes_f1_f8,
            lc,
            max_lag=eff_max_lag,
            smoke=smoke,
        )
        if not bool(zg_info.get("zero_grad_enforced", False)):
            all_zero_grad = False
        elapsed_s = time.perf_counter() - t_c0

        ckpt_payload: dict[str, Any] = {
            "schema": SCHEMA_TOMOGRAPHY_SUMMARY,
            "checkpoint_id": cid,
            "meta": {
                "tier": lc.tier,
                "vocab_size": lc.vocab_size,
                "stage": lc.stage,
                "step": lc.step,
                "tokens_done": lc.tokens_done,
                "ckpt_sha256": lc.ckpt_sha256,
                "param_sha256": lc.param_sha256,
                "strict_load": lc.strict_load,
                "elapsed_sec": float(elapsed_s),
            },
            "zero_grad_enforced": bool(zg_info["zero_grad_enforced"]),
            "signed_by_model": SIGNED_BY_MODEL,
            **probe_res,
        }
        _atomic_write_json(out_dir / f"{cid}.json", ckpt_payload)
        checkpoints_out[cid] = {
            "meta": ckpt_payload["meta"],
            "zero_grad_enforced": ckpt_payload["zero_grad_enforced"],
            "f1": probe_res["f1"],
            "f2": probe_res["f2"],
            "f3": probe_res["f3"],
            "f4": probe_res["f4"],
            "f5": probe_res["f5"],
            "f6": probe_res["f6"],
            "f7": probe_res["f7"],
            "f8": probe_res["f8"],
        }

    summary_name = (
        "stage_f_pass1_summary.json"
        if pass_name == "pass1_cpu"
        else "stage_f_pass2_stage_e_evolution.json"
    )
    summary_payload: dict[str, Any] = {
        "schema": SCHEMA_TOMOGRAPHY_SUMMARY,
        "pass": str(pass_name),
        "smoke": bool(smoke),
        "max_lag": int(eff_max_lag),
        "generated_utc": _utc_now_iso(),
        "elapsed_sec": float(time.perf_counter() - t_start),
        "zero_grad_enforced": bool(all_zero_grad),
        "signed_by_model": SIGNED_BY_MODEL,
        "checkpoints": checkpoints_out,
    }
    _atomic_write_json(out_dir / summary_name, summary_payload)
    return summary_payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="IMM v1.38 Stage F White-Box Mechanistic Tomography")
    parser.add_argument("--pass", dest="pass_name", choices=["pass1_cpu", "pass2_stage_e"], default="pass1_cpu")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--models", nargs="*", default=None)
    parser.add_argument("--max-lag", type=int, default=4096)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args(argv)

    summary = run_tomography_suite(
        pass_name=str(args.pass_name),
        out_dir=Path(args.out_dir),
        models=args.models,
        max_lag=int(args.max_lag),
        smoke=bool(args.smoke),
    )
    print(
        json.dumps(
            {
                "status": "ok",
                "pass": summary["pass"],
                "checkpoints": list(summary["checkpoints"].keys()),
                "elapsed_sec": round(summary["elapsed_sec"], 3),
                "zero_grad_enforced": summary["zero_grad_enforced"],
                "signed_by_model": summary["signed_by_model"],
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
