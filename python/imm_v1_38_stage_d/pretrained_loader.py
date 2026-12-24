"""Hard Pretrained Stage-C Checkpoint Loader & PG-19 Perplexity Gate for Stage D v2."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
from pathlib import Path
import pickle
from typing import Any

import torch
from torch import nn

from imm_v1_38_precursor.run_multiday_pure_lm_campaign import (
    TIER_EXEC_CFG,
    _eval_pg19_split,
)

STAGE_B_DIR = Path("/data/imm_v1_38_stageb_run")


class PretrainedCheckpointRequiredError(RuntimeError):
    """Raised when a required Stage-C pretrained checkpoint is missing, invalid, or fails PPL verification."""


def atomic_write_json(path: Path, obj: dict[str, Any]) -> None:
    """Atomically write JSON via temp file + fsync + os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        fh.write(json.dumps(obj, indent=2) + "\n")
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def sanitize_receipt_path(p: Path) -> str:
    """Return path string without exposing /home/ prefixes in JSON receipts."""
    s = str(p)
    if s.startswith("/home/"):
        return p.name
    return s


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _extract_stage_c_metrics(
    sb_root: Path,
    job_dir: Path,
    tier: str,
    arm: str,
    seed: int,
    raw_ckpt: dict[str, Any],
) -> tuple[int, float | None, float | None]:
    stageb_step = int(raw_ckpt.get("step", -1))
    val_ppl: float | None = None
    test_ppl: float | None = None

    res_p = job_dir / "result.json"
    if res_p.exists():
        res_obj = json.loads(res_p.read_text(encoding="utf-8"))
        fin = res_obj.get("final", {})
        if "step" in fin:
            stageb_step = int(fin["step"])
        elif "total_steps" in res_obj:
            stageb_step = int(res_obj["total_steps"])
        pg_v = fin.get("pg19_val")
        if isinstance(pg_v, dict) and "ppl" in pg_v:
            val_ppl = float(pg_v["ppl"])
        pg_t = fin.get("pg19_test")
        if isinstance(pg_t, dict) and "ppl" in pg_t:
            test_ppl = float(pg_t["ppl"])

    if val_ppl is None or test_ppl is None:
        csv_p = sb_root / "csv" / "pg19_scaling_curve.csv"
        if csv_p.exists():
            with csv_p.open("r", encoding="utf-8", newline="") as fh:
                reader = csv.DictReader(fh)
                for row in reader:
                    if (
                        str(row.get("tier", "")) == str(tier)
                        and str(row.get("arm", "")) == str(arm)
                        and str(row.get("seed", "")) == str(int(seed))
                        and str(row.get("is_repeat", "0")) in ("0", "False", "false")
                        and str(row.get("checkpoint_tag", "")) == "final"
                    ):
                        if val_ppl is None and row.get("pg19_val_ppl"):
                            val_ppl = float(row["pg19_val_ppl"])
                        if test_ppl is None and row.get("pg19_test_ppl"):
                            test_ppl = float(row["pg19_test_ppl"])
                        if stageb_step < 0 and row.get("step"):
                            stageb_step = int(row["step"])
                        break

    return stageb_step, val_ppl, test_ppl


def load_pretrained_stage_c_checkpoint(
    model: nn.Module,
    tier: str,
    arm: str,
    seed: int,
    stageb_dir: Path | str | None,
    dev: torch.device,
    *,
    require_pretrained: bool = True,
    pg_mms: dict[str, Any] | None = None,
    verify_ppl_tol: float = 0.05,
    eval_n_pg19: int = 64,
) -> dict[str, Any] | None:
    """Strictly load a read-only Stage-C checkpoint, compute SHA-256, and optionally verify pre-SFT PG-19 PPL."""
    if stageb_dir is None:
        if require_pretrained:
            raise PretrainedCheckpointRequiredError(
                f"stageb_dir is None while require_pretrained=True for {tier}__{arm}__s{seed}"
            )
        return None

    sb_root = Path(stageb_dir)
    job_dir = sb_root / "jobs" / f"{tier}__{arm}__s{seed}"
    ckpt_p = job_dir / "ckpt_latest.pt"
    if not ckpt_p.exists():
        if require_pretrained:
            raise PretrainedCheckpointRequiredError(
                f"Required Stage-C checkpoint not found: {ckpt_p}"
            )
        return None

    sha256_hex = _sha256_file(ckpt_p)
    try:
        raw = torch.load(ckpt_p, map_location="cpu", weights_only=False)
        if not isinstance(raw, dict):
            raise PretrainedCheckpointRequiredError(f"Unexpected checkpoint payload type in {ckpt_p}")
        sd = raw.get("model_state_dict", raw.get("model", raw))
        if not isinstance(sd, dict):
            raise PretrainedCheckpointRequiredError(f"Unexpected checkpoint state_dict format in {ckpt_p}")
        model.load_state_dict(sd, strict=True)
    except PretrainedCheckpointRequiredError:
        raise
    except (RuntimeError, OSError, EOFError, KeyError, ValueError, pickle.UnpicklingError) as exc:
        raise PretrainedCheckpointRequiredError(
            f"Failed to load valid Stage-C checkpoint {ckpt_p}: {exc}"
        ) from exc
    model.to(dev)

    stageb_step, stage_c_val_ppl, stage_c_test_ppl = _extract_stage_c_metrics(
        sb_root, job_dir, tier, arm, seed, raw
    )

    pre_sft_val_ppl: float | None = None
    rel_diff: float | None = None
    if pg_mms is not None:
        ecfg = TIER_EXEC_CFG.get(tier, {"seq_len": 512, "micro_batch": 4})
        seq_len = int(ecfg["seq_len"])
        batch_size = int(ecfg["micro_batch"])
        pg_val = _eval_pg19_split(
            model,
            pg_mms["val"],
            seq_len=seq_len,
            n_seqs=int(eval_n_pg19),
            batch_size=batch_size,
            seed_offset=int(seed) + 3001,
            dev=dev,
        )
        pre_sft_val_ppl = float(pg_val["ppl"])
        if not math.isfinite(pre_sft_val_ppl):
            raise PretrainedCheckpointRequiredError(
                f"Non-finite pre-SFT PG-19 val PPL ({pre_sft_val_ppl}) for {tier}__{arm}__s{seed}"
            )
        if stage_c_val_ppl is not None:
            rel_diff = abs(pre_sft_val_ppl - float(stage_c_val_ppl)) / (float(stage_c_val_ppl) + 1e-8)
            if rel_diff > float(verify_ppl_tol):
                raise PretrainedCheckpointRequiredError(
                    f"Pre-SFT PG-19 val PPL mismatch for {tier}__{arm}__s{seed}: "
                    f"pre_ppl={pre_sft_val_ppl:.4f} vs stage_c_val_ppl={stage_c_val_ppl:.4f} "
                    f"(rel_diff={rel_diff:.4f} > tol={verify_ppl_tol:.4f})"
                )

    return {
        "ckpt_path_readonly": sanitize_receipt_path(ckpt_p),
        "sha256": sha256_hex,
        "stageb_step": int(stageb_step),
        "stage_c_val_ppl": stage_c_val_ppl,
        "stage_c_test_ppl": stage_c_test_ppl,
        "pre_sft_val_ppl": pre_sft_val_ppl,
        "stage_c_ppl_rel_diff": rel_diff,
        "strict_load": True,
    }
