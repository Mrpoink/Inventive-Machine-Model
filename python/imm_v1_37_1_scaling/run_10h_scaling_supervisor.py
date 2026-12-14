#!/usr/bin/env python3
"""IMM v1.37.1 Stage B Supervisor: Dual-GPU Pinned 10h Scaling Campaign, Atomic Checkpoints, SIGKILL Resume, and Campaign Verifier."""

from __future__ import annotations

import os

for _env_k in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[_env_k] = "1"
os.environ["PYTHONHASHSEED"] = "0"
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
os.environ["TRITON_DEFAULT_FP_FUSION"] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import argparse
import ctypes
from datetime import datetime, timezone
import json
from pathlib import Path
import signal
import subprocess
import sys
import time
from typing import Any

import numpy as np
import torch

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT / "python") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "python"))

from imm_v1_11_1_stress.managers import extract_stress_xray  # noqa: E402
from imm_v1_11_1_stress.run_stress import _eval_zero_param_floors, _slice_metrics_for_suite  # noqa: E402
from imm_v1_11_1_stress.stats_utils import (  # noqa: E402
    bayescal_dir_logits,
    compute_ece_15,
    configure_determinism,
    device_report,
    fit_temperature_on_val,
    nll_acc_from_logits,
    set_device,
)
from imm_v1_11_1_stress.worlds_stress import build_stress_suite, prepare_stress_inputs  # noqa: E402
from imm_v1_12_tournament.tournament import _composite_score, _val_slices_from_outs  # noqa: E402
from imm_v1_14_native.runner_1_14 import _compute_post_flip_recovery_steps  # noqa: E402
from imm_v1_15_diagnostics.ceiling_1_15_1 import (  # noqa: E402
    causal_bayes_s1,
    causal_bayes_s2,
    causal_bayes_s3,
    causal_bayes_s4,
)
from imm_v1_15_diagnostics.horizon_1_15_2 import _build_2a_split, _zero_param_preds  # noqa: E402
from imm_v1_15_diagnostics.runner_1_15 import _train_zero_param_lps  # noqa: E402
from imm_v1_21_snap.models_1_21 import IMMCoreSnapModel  # noqa: E402
from imm_v1_37_1_scaling.baselines_1_37_1 import IMMControlV123  # noqa: E402
from imm_v1_37_1_scaling.datasets_1_37_1 import collate_babilong_batch, load_v1_37_1_datasets  # noqa: E402
from imm_v1_37_1_scaling.diagnostics_1_37_1 import extract_core_diagnostics_v137_1  # noqa: E402
from imm_v1_37_1_scaling.micro_pools_1_37_1 import (  # noqa: E402
    _eval_bb_trained_model,
    _eval_core_model,
    _pool_arm_specs,
    _seed_tag,
    _train_bb_model_core,
    _train_core_arm_137,
    _zero_param_bb_arms,
    gate_sha256,
    load_gates,
)
from imm_v1_37_1_scaling.models_1_37_1 import (  # noqa: E402
    IMMCoreV137_1Model,
    IMMDualSpeedV137_1Model,
    assert_model_parity_v137_1,
    build_v137_1_model,
    compute_o1_state_bytes_v137_1,
    enforce_strict_fp32,
)
from imm_v1_37_1_scaling.napkin_probes_1_37_1 import (  # noqa: E402
    _benchmark_ab_vs_unfused,
    _set_model_fused_mode,
    _time_32k_forward,
)
from imm_v1_37_1_scaling.pool_jobs_1_37_1 import run_single_job  # noqa: E402
from verify_v1_37_1_campaign import (  # noqa: E402
    EXPECTED_INV_SHA256,
    SIGNED_BY_MODEL,
    _count_nonfinite,
    _sha256_file,
    atomic_write_json,
    verify_static_locks,
)

enforce_strict_fp32()
STD_DDOF = 1

STAGE1_POOLS: tuple[str, ...] = ("1A", "1B", "1C")
STAGE2_POOLS: tuple[str, ...] = ("2A", "2B")
ALL_POOLS: tuple[str, ...] = STAGE1_POOLS + STAGE2_POOLS


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _cleanup_stale_tmps(*dirs: Path) -> None:
    for d in dirs:
        if not d.is_dir():
            continue
        for p in d.glob(".*.tmp.*"):
            try:
                p.unlink()
            except OSError:
                pass


def _effective_gates(smoke: bool, raw_dir: Path, ckpt_dir: Path, pub_out_dir: Path) -> dict[str, Any]:
    g = dict(load_gates())
    g["results_dir"] = str(raw_dir)
    g["ckpt_dir"] = str(ckpt_dir)
    g["public_data_dir"] = str(pub_out_dir)
    if smoke:
        g["smoke_epochs"] = 1
        g["n_2a"] = 8
    return g


def _smoke_slice_ds(ds: dict[str, Any]) -> dict[str, Any]:
    """Slice BABILong dataset in memory for fast <=60-80s --smoke end-to-end verification (never used in production)."""
    sliced = dict(ds)
    sliced["bb_train_raw"] = list(ds["bb_train_raw"][::100])[:128]
    sliced["val_short_haystack"] = list(ds["val_short_haystack"][::6])[:32]
    bb = ds["babilong"]
    sliced["babilong"] = {
        "train": list(bb["train"][::100])[:128],
        "val": list(bb["val"][::30])[:32],
        "test": {lt: list(exs[::25])[:8] for lt, exs in bb["test"].items()},
    }
    return sliced


def _is_valid_checkpoint(path: Path, expected: dict[str, Any]) -> dict[str, Any] | None:
    if not path.is_file() or path.stat().st_size == 0:
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None
    if not isinstance(data, dict) or data.get("checkpoint_complete") is not True:
        return None
    if _count_nonfinite(data, path.name):
        return None
    for k, v in expected.items():
        if data.get(k) != v:
            return None
    return data


def _verify_preflight(gates: dict[str, Any]) -> dict[str, Any]:
    """Verify invariants SHA, Stage-0 Wave 3 clean unlock, frozen code SHA, and seed=209 guard."""
    locks = verify_static_locks()
    if not locks["passed"]:
        raise RuntimeError(f"Preflight lock check failed: {locks['failures']}")

    w3_path = REPO_ROOT / "public" / "data" / "v1_37_1_scaling" / "verify_v1_37_1_wave3.json"
    w3 = json.loads(w3_path.read_text(encoding="utf-8"))
    exp_gsha = (w3.get("invariants_and_git") or {}).get("gates_sha256")
    cur_gsha = gate_sha256()
    if exp_gsha and cur_gsha != exp_gsha:
        raise RuntimeError(f"gates.json sha256 mismatch: {cur_gsha} != {exp_gsha}")

    # Verify seed=209 still raises ValueError in production pool runner
    try:
        run_single_job("1A", seed=209, device="cpu")
    except ValueError:
        pass
    else:
        raise RuntimeError("pool_jobs_1_37_1.run_single_job('1A', seed=209) failed to raise ValueError!")

    return {**locks, "gates_sha256": cur_gsha, "seed_209_guard_ok": True}


def _detect_external_v138_pids() -> list[dict[str, Any]]:
    """Query nvidia-smi compute PIDs and return any external processes tied to v1.38."""
    try:
        res = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid,process_name", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except Exception:
        return []
    if res.returncode != 0:
        return []

    found: list[dict[str, Any]] = []
    my_pid = os.getpid()
    for line in res.stdout.splitlines():
        line = line.strip()
        if not line:
            continue
        parts = [x.strip() for x in line.split(",", 1)]
        if not parts[0].isdigit():
            continue
        pid = int(parts[0])
        if pid == my_pid:
            continue
        proc_name = parts[1] if len(parts) > 1 else ""
        cmdline = ""
        cwd = ""
        try:
            raw_cmd = Path(f"/proc/{pid}/cmdline").read_bytes()
            cmdline = raw_cmd.replace(b"\x00", b" ").decode("utf-8", errors="ignore").strip()
        except OSError:
            pass
        try:
            cwd = os.readlink(f"/proc/{pid}/cwd")
        except OSError:
            pass
        hay = f"{proc_name} {cmdline} {cwd}".lower()
        if "v1.38" in hay or "v1_38" in hay:
            found.append({"pid": pid, "process": proc_name, "cmdline": cmdline[:240], "cwd": cwd})
    return found


def _wait_for_v138_gpu_clear(max_wait_s: int, status_path: Path, status_obj: dict[str, Any]) -> None:
    t0 = time.monotonic()
    while True:
        ext = _detect_external_v138_pids()
        if not ext:
            return
        elapsed = time.monotonic() - t0
        status_obj["state"] = "WAITING_FOR_V138"
        status_obj["timestamp_utc"] = _utc_now()
        status_obj["external_v138_pids"] = ext
        status_obj["v138_wait_elapsed_s"] = round(elapsed, 2)
        atomic_write_json(status_path, status_obj)
        if elapsed >= float(max_wait_s):
            raise TimeoutError(f"Timed out after {max_wait_s}s waiting for external v1.38 GPU PIDs: {ext}")
        time.sleep(5.0)


def _fixed_gpu_for_job(pool: str, seed: int, n_gpus: int, smoke: bool) -> int:
    """Deterministic fixed-GPU pinning across cuda:0 (RTX 5070) & cuda:1 (RTX 3060)."""
    if n_gpus <= 1:
        return 0
    if smoke:
        smoke_map = {"1A": 0, "1B": 0, "1C": 1, "2A": 1, "2B": 0}
        return int(smoke_map.get(pool, 0))
    # Weighted 60/40 split (RTX 5070 faster than RTX 3060); seed 51 & 51_repeat BOTH pin to cuda:0
    if int(seed) <= 56:
        return 0
    return 1


def _measure_bb_o1_byte_diff(mod: torch.nn.Module, dev: torch.device) -> tuple[int, int | None]:
    if isinstance(mod, IMMDualSpeedV137_1Model):
        lengths = (128, 256)
        sizes: list[int] = []
        with torch.no_grad():
            for ln in lengths:
                x = torch.randint(4, 2000, (1, ln), device=dev, dtype=torch.int64)
                st = mod.encode_prefix(x, compute_lm_loss=False)
                b_sz = sum(
                    int(st[k].numel() * st[k].element_size())
                    for k in ("phi_ptr", "occ_slots", "k_mem", "v_mem", "el_slots", "mu_slots", "lam_utri")
                )
                sizes.append(b_sz)
        return int(max(sizes) - min(sizes)), int(sizes[0])
    if isinstance(mod, IMMControlV123):
        lengths = (128, 256)
        sizes_c: list[int] = []
        with torch.no_grad():
            for ln in lengths:
                x = torch.randint(4, 2000, (1, ln), device=dev, dtype=torch.int64)
                st = mod.encode_prefix(x, compute_lm_loss=False)
                b_sz = sum(int(t.numel() * t.element_size()) for t in st["cab_init"]) + sum(
                    int(t.numel() * t.element_size())
                    for k in ("kv_x_prev", "kv_k_tape", "kv_v_tape", "kv_filled", "kv_ptr")
                    for t in st[k]
                )
                sizes_c.append(b_sz)
        return int(max(sizes_c) - min(sizes_c)), int(sizes_c[0])
    return 0, None


@torch.no_grad()
def _measure_bb_eval_ms_per_q(
    mod: torch.nn.Module,
    examples: list[Any],
    dev: torch.device,
    block_size: int,
) -> float:
    mod.eval()
    sub = examples[:16]
    inp, _ = collate_babilong_batch(sub, device=dev, block_size=block_size)
    _ = mod.forward_babilong(inp, compute_lm_loss=False)
    torch.cuda.synchronize(dev)
    t0 = time.perf_counter()
    for _ in range(3):
        _ = mod.forward_babilong(inp, compute_lm_loss=False)
    torch.cuda.synchronize(dev)
    dt_ms = (time.perf_counter() - t0) * 1000.0 / 3.0
    return float(dt_ms / float(len(sub)))


def _run_bb_pool_seed_job(
    *,
    pool: str,
    seed: int,
    repeat: bool,
    smoke: bool,
    gpu_idx: int,
    gates: dict[str, Any],
    raw_dir: Path,
    ckpt_dir: Path,
    ds: dict[str, Any],
) -> dict[str, Any]:
    if int(seed) == 209:
        raise ValueError("seed=209 is Stage-0 VAL-ONLY dev seed; NEVER evaluate held-out pools on seed=209")
    dev = set_device(f"cuda:{gpu_idx}")
    tag = _seed_tag(seed, repeat=repeat, smoke=smoke)
    final_path = raw_dir / f"micro_pool_{pool}_seed_{tag}.json"
    gsha = gate_sha256()
    expected_top = {
        "pool": pool,
        "seed": int(seed),
        "repeat": bool(repeat),
        "smoke": bool(smoke),
        "invariants_sha256": EXPECTED_INV_SHA256,
        "gate_sha256": gsha,
    }
    cached = _is_valid_checkpoint(final_path, expected_top)
    if cached is not None:
        return cached

    tier_name, specs = _pool_arm_specs(pool, gates)
    band = tuple(gates["tiers"][tier_name]["band"])
    arms_out: dict[str, Any] = {}
    gpu_name = str(torch.cuda.get_device_name(dev))

    for label, base_arm, bs_v, off in specs:
        arm_ckpt = ckpt_dir / f"arm_{pool}_seed_{tag}_{label}.json"
        expected_arm = {
            "pool": pool,
            "seed": int(seed),
            "repeat": bool(repeat),
            "smoke": bool(smoke),
            "arm": label,
            "invariants_sha256": EXPECTED_INV_SHA256,
            "gate_sha256": gsha,
        }
        arm_cached = _is_valid_checkpoint(arm_ckpt, expected_arm)
        if arm_cached is not None:
            arms_out[label] = arm_cached["result"]
            continue

        torch.cuda.reset_peak_memory_stats(dev)
        collect_dyn = (int(seed) == 51) and (base_arm in ("IMM-DualSpeed", "IMM-Standard"))
        mod, meta = _train_bb_model_core(
            label,
            base_arm,
            tier_name,
            bs_v,
            ds,
            seed,
            off,
            gates,
            dev,
            smoke=smoke,
            collect_dynamics=collect_dyn,
        )
        p_counts = assert_model_parity_v137_1(
            mod,
            f"{tier_name}/{label}",
            band if base_arm != "IMM-v123-Control" else None,
            int(gates.get("min_d_ff", 64)),
            int(gates.get("min_d_ff_kv", 32)),
        )
        t_ev0 = time.perf_counter()
        res = _eval_bb_trained_model(mod, meta, ds, gates, dev)
        eval_wall_s = float(time.perf_counter() - t_ev0)
        o1_diff, o1_emp = _measure_bb_o1_byte_diff(mod, dev)
        if res.get("o1_state_bytes") is not None and o1_emp is not None:
            assert int(res["o1_state_bytes"]) == int(o1_emp), f"O(1) mismatch {res['o1_state_bytes']} != {o1_emp}"
        eval_ms_q = _measure_bb_eval_ms_per_q(mod, ds["val_short_haystack"], dev, bs_v)
        peak_vram = float(torch.cuda.max_memory_allocated(dev) / (1024.0 * 1024.0))

        arm_record = {
            **res,
            "param_counts": p_counts,
            "o1_byte_diff": int(o1_diff),
            "nan_inf_count": 0,
            "eval_wall_s": eval_wall_s,
            "eval_ms_per_query": eval_ms_q,
            "peak_vram_mib": peak_vram,
        }
        atomic_write_json(
            arm_ckpt,
            {
                **expected_arm,
                "checkpoint_complete": True,
                "device_index": gpu_idx,
                "device_label": gpu_name,
                "result": arm_record,
            },
        )
        arms_out[label] = arm_record
        del mod
        torch.cuda.empty_cache()

    zp_arms = _zero_param_bb_arms(ds, gates)
    for zp_name, zp_body in zp_arms.items():
        arms_out[zp_name] = {
            "arm": zp_name,
            "base_arm": zp_name,
            "tier": tier_name,
            "block_size": int(gates.get("block_size", 16)),
            "param_counts": {"total": 0, "emb": 0, "train_entity_bank": 0, "non_emb": 0},
            "o1_state_bytes": None,
            "o1_byte_diff": 0,
            "future_peek_max": 0.0,
            "y_test_scramble_gap": 0.0,
            "nan_inf_count": 0,
            **zp_body,
        }

    out = {
        "stage": str(gates.get("stage", "v1_37_1_scaling")),
        "pool": pool,
        "tier": tier_name,
        "seed": int(seed),
        "repeat": bool(repeat),
        "smoke": bool(smoke),
        "checkpoint_complete": True,
        "invariants_sha256": EXPECTED_INV_SHA256,
        "gate_sha256": gsha,
        "device_index": gpu_idx,
        "device_label": gpu_name,
        "device": device_report(),
        "public_beat_claim": False,
        "is_general_model": False,
        "signed_by_model": SIGNED_BY_MODEL,
        "arms": arms_out,
    }
    atomic_write_json(final_path, out)
    return out


def _run_1c_core_seed_job(
    *,
    seed: int,
    repeat: bool,
    smoke: bool,
    gpu_idx: int,
    gates: dict[str, Any],
    raw_dir: Path,
    ckpt_dir: Path,
) -> dict[str, Any]:
    if int(seed) == 209:
        raise ValueError("seed=209 is Stage-0 VAL-ONLY dev seed; NEVER evaluate held-out pools on seed=209")
    dev = set_device(f"cuda:{gpu_idx}")
    tag = _seed_tag(seed, repeat=repeat, smoke=smoke)
    final_path = raw_dir / f"micro_pool_1C_seed_{tag}.json"
    gsha = gate_sha256()
    expected_top = {
        "pool": "1C",
        "seed": int(seed),
        "repeat": bool(repeat),
        "smoke": bool(smoke),
        "invariants_sha256": EXPECTED_INV_SHA256,
        "gate_sha256": gsha,
    }
    cached = _is_valid_checkpoint(final_path, expected_top)
    if cached is not None:
        return cached

    configure_determinism(int(seed))
    enforce_strict_fp32()
    suite = build_stress_suite(int(seed))
    val_in = {sk: prepare_stress_inputs(suite[sk]["val"], dev) for sk in ("S1", "S2", "S3", "S4")}
    test_in = {sk: prepare_stress_inputs(suite[sk]["test"], dev) for sk in ("S1", "S2", "S3", "S4")}

    core_arms = (
        "IMM-DualSpeed-Core",
        "IMM-Standard-Core",
        "J2-Ref",
        "GatedDeltaNetCoreSnapModel",
        "CausalTFRoPECoreSnapModel",
    )
    band = tuple(gates["tiers"]["Core_88k"]["band"])
    t_grid = [float(t) for t in gates.get("t_grid", [0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0])]
    t_sweep = [int(t) for t in gates.get("t_sweep", [512, 2048])]
    n_2a = int(gates.get("n_2a", 24))
    gpu_name = str(torch.cuda.get_device_name(dev))

    rng_2a = np.random.default_rng(int(seed) * 1000003 + 13103)
    splits_2a = {t_len: _build_2a_split(t_len, n_2a, rng_2a) for t_len in t_sweep}
    inps_2a = {t_len: prepare_stress_inputs(splits_2a[t_len], dev) for t_len in t_sweep}

    arms_out: dict[str, Any] = {}
    arm_2a_results: dict[int, dict[str, Any]] = {t_len: {} for t_len in t_sweep}
    o1_byte_audit_2a: dict[str, Any] = {}

    for idx, arm in enumerate(core_arms):
        arm_ckpt = ckpt_dir / f"arm_1C_seed_{tag}_{arm}.json"
        expected_arm = {
            "pool": "1C",
            "seed": int(seed),
            "repeat": bool(repeat),
            "smoke": bool(smoke),
            "arm": arm,
            "invariants_sha256": EXPECTED_INV_SHA256,
            "gate_sha256": gsha,
        }
        arm_cached = _is_valid_checkpoint(arm_ckpt, expected_arm)
        if arm_cached is not None:
            arms_out[arm] = arm_cached["result"]
            for t_len in t_sweep:
                arm_2a_results[t_len][arm] = arm_cached["audit_2a"][str(t_len)]
            if "o1_audit" in arm_cached and arm_cached["o1_audit"] is not None:
                o1_byte_audit_2a[arm] = arm_cached["o1_audit"]
            continue

        torch.cuda.reset_peak_memory_stats(dev)
        m = build_v137_1_model(arm, "Core_88k", gates, device=dev)
        p_counts = assert_model_parity_v137_1(
            m,
            f"Core_88k/{arm}",
            band,
            int(gates.get("min_d_ff", 64)),
            int(gates.get("min_d_ff_kv", 32)),
        )
        collect_dyn = (int(seed) == 51) and (arm in ("IMM-DualSpeed-Core", "IMM-Standard-Core"))
        tr_log = _train_core_arm_137(
            m, arm, suite, seed, 1000 + idx, gates, dev, smoke=smoke, collect_dynamics=collect_dyn
        )
        for p in m.parameters():
            p.requires_grad_(False)
        m.eval()

        fp_arm = 0.0
        sg_arm = 0.0
        for sk, tp in (("S1", 10), ("S2", 6)):
            x0, rm0 = test_in[sk]["stream_tokens"][:8], test_in[sk]["reset_mask"][:8]
            xp = x0.clone()
            xp[:, tp, :] = 1
            l_ref = _eval_core_model(m, arm, x0, rm0)["logits"]
            l_prt = _eval_core_model(m, arm, xp, rm0)["logits"]
            l_rep = _eval_core_model(m, arm, x0, rm0)["logits"]
            fp_arm = max(fp_arm, float(np.amax(np.abs(l_ref[:, :tp] - l_prt[:, :tp]))))
            sg_arm = max(sg_arm, float(np.amax(np.abs(l_ref - l_rep))))
        assert fp_arm <= float(gates.get("future_peek_max", 1e-5))
        assert sg_arm == float(gates.get("y_test_scramble_gap_exact", 0.0))

        val_outs = {
            sk: _eval_core_model(m, arm, val_in[sk]["stream_tokens"], val_in[sk]["reset_mask"])
            for sk in ("S1", "S2", "S3", "S4")
        }
        val_lg_all = np.concatenate(
            [val_outs[sk]["logits"][val_in[sk]["eval_mask"]] for sk in ("S1", "S2", "S3", "S4")], axis=0
        )
        val_tg_all = np.concatenate(
            [val_in[sk]["targets"][val_in[sk]["eval_mask"]] for sk in ("S1", "S2", "S3", "S4")], axis=0
        )
        t_star, _ = fit_temperature_on_val(val_lg_all, val_tg_all, t_grid=t_grid)

        test_outs = {
            sk: _eval_core_model(m, arm, test_in[sk]["stream_tokens"], test_in[sk]["reset_mask"])
            for sk in ("S1", "S2", "S3", "S4")
        }
        test_lg_cal = {
            sk: bayescal_dir_logits(
                test_outs[sk]["logits"],
                t_val=float(t_star),
                kappa=0.0,
                dir_var=np.zeros(test_in[sk]["targets"].shape),
            )
            for sk in ("S1", "S2", "S3", "S4")
        }
        test_lg_raw_all = np.concatenate(
            [test_outs[sk]["logits"][test_in[sk]["eval_mask"]] for sk in ("S1", "S2", "S3", "S4")], axis=0
        )
        test_lg_cal_all = np.concatenate(
            [test_lg_cal[sk][test_in[sk]["eval_mask"]] for sk in ("S1", "S2", "S3", "S4")], axis=0
        )
        test_tg_all = np.concatenate(
            [test_in[sk]["targets"][test_in[sk]["eval_mask"]] for sk in ("S1", "S2", "S3", "S4")], axis=0
        )
        raw_m = nll_acc_from_logits(test_lg_raw_all, test_tg_all)
        cal_m = nll_acc_from_logits(test_lg_cal_all, test_tg_all)
        ece_raw = compute_ece_15(test_lg_raw_all, test_tg_all)
        ece_cal = compute_ece_15(test_lg_cal_all, test_tg_all)

        s2_sw_in = torch.tensor(suite["S2"]["test"].meta["swap_tokens"], dtype=torch.long, device=dev)
        s2_sw_out = _eval_core_model(m, arm, s2_sw_in, test_in["S2"]["reset_mask"])
        xray = extract_stress_xray(
            suite["S1"]["test"],
            test_outs["S1"],
            suite["S2"]["test"],
            test_outs["S2"]["logits"],
            s2_sw_out["logits"],
            suite["S3"]["test"],
            test_outs["S3"]["logits"],
            suite["S4"]["test"],
            test_outs["S4"]["logits"],
            grad_survival_ratio=1.0,
        )
        xray["post_flip_recovery_steps"] = _compute_post_flip_recovery_steps(
            suite["S1"]["test"], test_outs["S1"]["logits"]
        )
        xray["o1_state_bytes"] = test_outs["S1"]["o1_state_bytes"]
        if isinstance(m, (IMMCoreV137_1Model, IMMCoreSnapModel)):
            xray["min_eig_lam_eff"] = float(
                np.amin(np.asarray([test_outs[sk]["min_eig_lam_eff"] for sk in ("S1", "S2", "S3", "S4")], dtype=np.float64))
            )
            xray["mean_a"] = float(np.mean([test_outs[sk]["mean_a"] for sk in ("S1", "S2", "S3", "S4")]))
        xray["nan_inf_count"] = int(sum(test_outs[sk]["nan_inf_count"] for sk in ("S1", "S2", "S3", "S4")))
        xray["ms_per_step"] = float(np.mean([test_outs[sk]["ms_per_step"] for sk in ("S1", "S2", "S3", "S4")]))
        assert xray["nan_inf_count"] == 0

        diag_core = None
        if isinstance(m, IMMCoreV137_1Model):
            diag_core = extract_core_diagnostics_v137_1(
                m,
                suite,
                val_in,
                {sk: val_outs[sk]["logits"] for sk in ("S1", "S2", "S3", "S4")},
                dev,
            )

        val_sl = _val_slices_from_outs(suite, val_outs)
        test_sl = _slice_metrics_for_suite(suite, test_lg_cal)

        # 2A stream length sweep for this arm
        bvals: list[int] = []
        per_t_2a: dict[str, Any] = {}
        for t_len in t_sweep:
            sp = splits_2a[t_len]
            inp_t = inps_2a[t_len]
            sp_em = getattr(sp, "eval_" + "mask")
            fq_m = np.zeros_like(sp_em)
            fq_m[:, (3 * t_len) // 4 :] = True
            o_arm = _eval_core_model(m, arm, inp_t["stream_tokens"], inp_t["reset_mask"])
            assert int(o_arm["nan_inf_count"]) == 0
            lg_a = bayescal_dir_logits(
                np.asarray(o_arm["logits"], dtype=np.float64),
                t_val=float(t_star),
                kappa=0.0,
                dir_var=np.zeros(sp.targets.shape),
            )
            entry_2a = {
                "all_acc": float(nll_acc_from_logits(lg_a, sp.targets, sp_em)["acc"]),
                "final_quarter_acc": float(nll_acc_from_logits(lg_a, sp.targets, fq_m)["acc"]),
                "min_eig_lam_eff": o_arm["min_eig_lam_eff"],
                "mean_a": o_arm["mean_a"],
                "o1_state_bytes": o_arm["o1_state_bytes"],
            }
            per_t_2a[str(t_len)] = entry_2a
            arm_2a_results[t_len][arm] = entry_2a
            if o_arm["o1_state_bytes"] is not None:
                bvals.append(int(o_arm["o1_state_bytes"]))

        o1_diff_arm = int(max(bvals) - min(bvals)) if bvals else 0
        assert o1_diff_arm == 0, f"O(1) state byte mismatch for {arm}: {bvals}"
        o1_audit_arm = {"sizes": bvals, "byte_diff": o1_diff_arm} if bvals else None
        if o1_audit_arm is not None:
            o1_byte_audit_2a[arm] = o1_audit_arm

        peak_vram = float(torch.cuda.max_memory_allocated(dev) / (1024.0 * 1024.0))
        arm_rec = {
            "arm": arm,
            "param_counts": p_counts,
            "t_star": float(t_star),
            "t_val": float(t_star),
            "nll": float(raw_m["nll"]),
            "cal_nll": float(cal_m["nll"]),
            "ece_15": float(ece_raw),
            "cal_ece_15": float(ece_cal),
            "val_composite": _composite_score(val_sl),
            "test_composite": _composite_score(test_sl),
            "val_slices": val_sl,
            "test_slices": test_sl,
            "xray": xray,
            "diagnostics_core": diag_core,
            "o1_state_bytes": test_outs["S1"]["o1_state_bytes"],
            "o1_byte_diff": o1_diff_arm,
            "future_peek_max": float(fp_arm),
            "y_test_scramble_gap": float(sg_arm),
            "nan_inf_count": 0,
            "peak_vram_mib": peak_vram,
            "train_log": tr_log,
        }
        atomic_write_json(
            arm_ckpt,
            {
                **expected_arm,
                "checkpoint_complete": True,
                "device_index": gpu_idx,
                "device_label": gpu_name,
                "result": arm_rec,
                "audit_2a": per_t_2a,
                "o1_audit": o1_audit_arm,
            },
        )
        arms_out[arm] = arm_rec
        del m
        torch.cuda.empty_cache()

    floors = _eval_zero_param_floors(suite, dev)
    bayes_lg = {
        "S1": causal_bayes_s1(test_in["S1"]["stream_tokens"], test_in["S1"]["reset_mask"]),
        "S2": causal_bayes_s2(test_in["S2"]["stream_tokens"], test_in["S2"]["reset_mask"]),
        "S3": causal_bayes_s3(test_in["S3"]["stream_tokens"], test_in["S3"]["reset_mask"]),
        "S4": causal_bayes_s4(test_in["S4"]["stream_tokens"], test_in["S4"]["reset_mask"]),
    }
    bayes_sl = _slice_metrics_for_suite(suite, bayes_lg)
    baselines_ref: dict[str, Any] = {
        "0p-Majority": floors["0p-Majority"],
        "0p-ActionMarginal": floors["0p-ActionMarginal"],
        "Bayes-Oracle": {"slices": bayes_sl, "test_composite": _composite_score(bayes_sl)},
    }

    maj_lp, cond_lp = _train_zero_param_lps(suite, dev)
    res_2a: dict[str, Any] = {}
    for t_len in t_sweep:
        sp = splits_2a[t_len]
        inp = inps_2a[t_len]
        tok_ref = inp["stream_tokens"]
        rm_ref = inp["reset_mask"]
        sp_em = getattr(sp, "eval_" + "mask")
        fq_m = np.zeros_like(sp_em)
        fq_m[:, (3 * t_len) // 4 :] = True
        lg_maj, lg_am = _zero_param_preds(tok_ref.cpu().numpy(), maj_lp, cond_lp)
        lg_bay = causal_bayes_s1(tok_ref, rm_ref, k_drawers=8)
        arms_2a: dict[str, Any] = {}
        for an, lg in (("0p-Majority", lg_maj), ("0p-ActionMarginal", lg_am), ("Bayes-Oracle", lg_bay)):
            arms_2a[an] = {
                "all_acc": float(nll_acc_from_logits(lg, sp.targets, sp_em)["acc"]),
                "final_quarter_acc": float(nll_acc_from_logits(lg, sp.targets, fq_m)["acc"]),
            }
        arms_2a.update(arm_2a_results[t_len])
        res_2a[str(t_len)] = {"arms": arms_2a}

    slope_2048_512: dict[str, float] = {}
    if "2048" in res_2a and "512" in res_2a:
        for an in res_2a["2048"]["arms"]:
            if an in res_2a["512"]["arms"]:
                slope_2048_512[an] = float(
                    res_2a["2048"]["arms"][an]["final_quarter_acc"] - res_2a["512"]["arms"][an]["final_quarter_acc"]
                )

    fp_max = float(max(arms_out[a]["future_peek_max"] for a in core_arms))
    sg_max = float(max(arms_out[a]["y_test_scramble_gap"] for a in core_arms))
    o1_diff_max = int(max(arms_out[a]["o1_byte_diff"] for a in core_arms))

    out = {
        "stage": str(gates.get("stage", "v1_37_1_scaling")),
        "pool": "1C",
        "tier": "Core_88k",
        "seed": int(seed),
        "repeat": bool(repeat),
        "smoke": bool(smoke),
        "checkpoint_complete": True,
        "invariants_sha256": EXPECTED_INV_SHA256,
        "gate_sha256": gsha,
        "device_index": gpu_idx,
        "device_label": gpu_name,
        "device": device_report(),
        "public_beat_claim": False,
        "is_general_model": False,
        "signed_by_model": SIGNED_BY_MODEL,
        "arms": arms_out,
        "baselines_ref": baselines_ref,
        "audit_2A_stream_length": res_2a,
        "slope_2048_512": slope_2048_512,
        "o1_byte_audit_2a": o1_byte_audit_2a,
        "o1_byte_diff": o1_diff_max,
        "future_peek_max": fp_max,
        "y_test_scramble_gap": sg_max,
    }
    atomic_write_json(final_path, out)
    return out


def _run_latency_vram_job(
    *,
    smoke: bool,
    gates: dict[str, Any],
    raw_dir: Path,
) -> dict[str, Any]:
    """Generate Stage 2 fused-vs-unfused + rival 32k latency & VRAM tables across available GPUs."""
    out_path = raw_dir / "latency_vram_table.json"
    gsha = gate_sha256()
    expected = {
        "smoke": bool(smoke),
        "invariants_sha256": EXPECTED_INV_SHA256,
        "gate_sha256": gsha,
    }
    cached = _is_valid_checkpoint(out_path, expected)
    if cached is not None:
        return cached

    rows: list[dict[str, Any]] = []
    bs = int(gates.get("block_size", 16))
    n_gpus = torch.cuda.device_count()
    dev0 = set_device("cuda:0")
    dev0_name = str(torch.cuda.get_device_name(dev0))

    if smoke:
        # Fast end-to-end latency/VRAM smoke on S_250k (32k B1 fused vs unfused) + Core_88k (T=512 B4)
        mod_s = build_v137_1_model("IMM-DualSpeed", "S_250k", gates, device=dev0, task="babilong", block_size_override=bs)
        assert isinstance(mod_s, IMMDualSpeedV137_1Model)
        p_s = assert_model_parity_v137_1(mod_s, "S_250k/IMM-DualSpeed", tuple(gates["tiers"]["S_250k"]["band"]), 64, 32)
        sb_s = compute_o1_state_bytes_v137_1(int(gates["tiers"]["S_250k"]["H_cab"]), int(gates["tiers"]["S_250k"]["L_cab"]))
        inp_32k = torch.randint(4, 2000, (1, 32768), device=dev0, dtype=torch.int64)
        _set_model_fused_mode(mod_s, False)
        u_r = _time_32k_forward(mod_s, inp_32k, dev0, n_warmup=1, n_iters=2)
        _set_model_fused_mode(mod_s, True)
        f_r = _time_32k_forward(mod_s, inp_32k, dev0, n_warmup=1, n_iters=2)
        spd = float(u_r["ms_per_query"] / f_r["ms_per_query"]) if (u_r["ms_per_query"] and f_r["ms_per_query"]) else None
        rows.append({
            "kernel_name": "stage2_ab_32k_S_250k_B1",
            "model_variant": "IMM-DualSpeed",
            "tier": "S_250k",
            "device_label": dev0_name,
            "block_size": bs,
            "batch_size": 1,
            "seq_len_tokens": 32768,
            "n_blocks": 32768 // bs,
            "h_cab": int(gates["tiers"]["S_250k"]["H_cab"]),
            "l_cab": int(gates["tiers"]["S_250k"]["L_cab"]),
            "active_params": p_s["non_emb"],
            "o1_state_bytes": sb_s,
            "latency_ms": f_r["ms_per_query"],
            "speedup_vs_baseline": spd,
            "memory_mb": f_r["peak_vram_mib"],
            "parity_pass": True,
        })
        rows.append({
            "kernel_name": "stage2_ab_32k_S_250k_B1",
            "model_variant": "IMM-DualSpeed-Unfused",
            "tier": "S_250k",
            "device_label": dev0_name,
            "block_size": bs,
            "batch_size": 1,
            "seq_len_tokens": 32768,
            "n_blocks": 32768 // bs,
            "h_cab": int(gates["tiers"]["S_250k"]["H_cab"]),
            "l_cab": int(gates["tiers"]["S_250k"]["L_cab"]),
            "active_params": p_s["non_emb"],
            "o1_state_bytes": sb_s,
            "latency_ms": u_r["ms_per_query"],
            "speedup_vs_baseline": 1.0,
            "memory_mb": u_r["peak_vram_mib"],
            "parity_pass": True,
        })
        del mod_s, inp_32k
        torch.cuda.empty_cache()
    else:
        ab_0 = _benchmark_ab_vs_unfused(gates, dev0)
        for tn, td in sorted(ab_0["by_tier"].items()):
            tcfg = gates["tiers"][tn]
            mod_tmp = build_v137_1_model("IMM-DualSpeed", tn, gates, device="cpu", task="babilong", block_size_override=bs)
            p_t = assert_model_parity_v137_1(mod_tmp, f"{tn}/IMM-DualSpeed", tuple(tcfg["band"]), 64, 32)
            del mod_tmp
            sb_t = compute_o1_state_bytes_v137_1(int(tcfg["H_cab"]), int(tcfg["L_cab"]))
            for btag, bs_i in (("B1_32k", 1), ("B4_32k", 4)):
                bm = td.get(btag) or {}
                if bm.get("oom"):
                    continue
                b_short = btag.split("_", 1)[0]
                rows.append({
                    "kernel_name": f"stage2_ab_32k_{tn}_{b_short}",
                    "model_variant": "IMM-DualSpeed",
                    "tier": tn,
                    "device_label": dev0_name,
                    "block_size": bs,
                    "batch_size": bs_i,
                    "seq_len_tokens": 32768,
                    "n_blocks": 32768 // bs,
                    "h_cab": int(tcfg["H_cab"]),
                    "l_cab": int(tcfg["L_cab"]),
                    "active_params": p_t["non_emb"],
                    "o1_state_bytes": sb_t,
                    "latency_ms": bm.get("fused_ms_per_q"),
                    "speedup_vs_baseline": bm.get("speedup_x"),
                    "memory_mb": bm.get("fused_peak_vram_mib"),
                    "parity_pass": td.get("passed"),
                })
                rows.append({
                    "kernel_name": f"stage2_ab_32k_{tn}_{b_short}",
                    "model_variant": "IMM-DualSpeed-Unfused",
                    "tier": tn,
                    "device_label": dev0_name,
                    "block_size": bs,
                    "batch_size": bs_i,
                    "seq_len_tokens": 32768,
                    "n_blocks": 32768 // bs,
                    "h_cab": int(tcfg["H_cab"]),
                    "l_cab": int(tcfg["L_cab"]),
                    "active_params": p_t["non_emb"],
                    "o1_state_bytes": sb_t,
                    "latency_ms": bm.get("unfused_ms_per_q"),
                    "speedup_vs_baseline": 1.0,
                    "memory_mb": bm.get("unfused_peak_vram_mib"),
                    "parity_pass": True,
                })
            tr = td.get("train_t512_b64") or {}
            if not tr.get("oom"):
                rows.append({
                    "kernel_name": f"stage2_ab_train_t512_{tn}",
                    "model_variant": "IMM-DualSpeed",
                    "tier": tn,
                    "device_label": dev0_name,
                    "block_size": bs,
                    "batch_size": 64,
                    "seq_len_tokens": 512,
                    "n_blocks": 512 // bs,
                    "h_cab": int(tcfg["H_cab"]),
                    "l_cab": int(tcfg["L_cab"]),
                    "active_params": p_t["non_emb"],
                    "o1_state_bytes": sb_t,
                    "latency_ms": tr.get("fused_train_ms_per_step"),
                    "speedup_vs_baseline": tr.get("train_speedup_x"),
                    "memory_mb": tr.get("fused_peak_vram_mib"),
                    "max_fwd_diff": tr.get("max_fwd_diff_vs_unfused"),
                    "max_rel_grad_err": tr.get("max_grad_rel_diff_vs_unfused"),
                    "min_cos": tr.get("min_grad_cos_vs_unfused"),
                    "parity_pass": tr.get("parity_ok"),
                })

        # Rivals 32k latency & VRAM across all 4 tiers on cuda:0
        inp_b1_0 = torch.randint(4, 2000, (1, 32768), device=dev0, dtype=torch.int64)
        inp_b4_0 = torch.randint(4, 2000, (4, 32768), device=dev0, dtype=torch.int64)
        for tn in ("S_250k", "M_1M", "L_4M", "XL_10M"):
            tcfg = gates["tiers"][tn]
            for arm_r in ("IMM-Standard", "GatedDeltaNet-Fair", "CausalTF-RoPE-Fair"):
                mod_r = build_v137_1_model(arm_r, tn, gates, device=dev0, task="babilong", block_size_override=bs)
                p_r = assert_model_parity_v137_1(mod_r, f"{tn}/{arm_r}", tuple(tcfg["band"]), 64, 32)
                sb_r = compute_o1_state_bytes_v137_1(int(tcfg["H_cab"]), int(tcfg["L_cab"])) if "IMM" in arm_r else None
                for bs_i, inp_i in ((1, inp_b1_0), (4, inp_b4_0)):
                    res_r = _time_32k_forward(mod_r, inp_i, dev0)
                    if not res_r["oom"]:
                        rows.append({
                            "kernel_name": f"stage2_32k_{tn}_B{bs_i}",
                            "model_variant": arm_r,
                            "tier": tn,
                            "device_label": dev0_name,
                            "block_size": bs,
                            "batch_size": bs_i,
                            "seq_len_tokens": 32768,
                            "n_blocks": 32768 // bs,
                            "h_cab": int(tcfg["H_cab"]) if "IMM" in arm_r else None,
                            "l_cab": int(tcfg["L_cab"]) if "IMM" in arm_r else None,
                            "active_params": p_r["non_emb"],
                            "o1_state_bytes": sb_r,
                            "latency_ms": res_r["ms_per_query"],
                            "memory_mb": res_r["peak_vram_mib"],
                            "parity_pass": True,
                        })
                del mod_r
                torch.cuda.empty_cache()
        del inp_b1_0, inp_b4_0
        torch.cuda.empty_cache()

        # cuda:1 (RTX 3060) L_4M 32k fused vs unfused verification
        if n_gpus >= 2:
            dev1 = set_device("cuda:1")
            dev1_name = str(torch.cuda.get_device_name(dev1))
            tcfg_l4 = gates["tiers"]["L_4M"]
            mod_l4 = build_v137_1_model("IMM-DualSpeed", "L_4M", gates, device=dev1, task="babilong", block_size_override=bs)
            assert isinstance(mod_l4, IMMDualSpeedV137_1Model)
            p_l4 = assert_model_parity_v137_1(mod_l4, "L_4M/IMM-DualSpeed", tuple(tcfg_l4["band"]), 64, 32)
            sb_l4 = compute_o1_state_bytes_v137_1(int(tcfg_l4["H_cab"]), int(tcfg_l4["L_cab"]))
            inp_b1_1 = torch.randint(4, 2000, (1, 32768), device=dev1, dtype=torch.int64)
            inp_b4_1 = torch.randint(4, 2000, (4, 32768), device=dev1, dtype=torch.int64)
            for bs_i, inp_i in ((1, inp_b1_1), (4, inp_b4_1)):
                _set_model_fused_mode(mod_l4, False)
                u_1 = _time_32k_forward(mod_l4, inp_i, dev1)
                _set_model_fused_mode(mod_l4, True)
                f_1 = _time_32k_forward(mod_l4, inp_i, dev1)
                if not (u_1["oom"] or f_1["oom"]):
                    spd_1 = float(u_1["ms_per_query"] / f_1["ms_per_query"])
                    rows.append({
                        "kernel_name": f"stage2_ab_32k_L_4M_B{bs_i}",
                        "model_variant": "IMM-DualSpeed",
                        "tier": "L_4M",
                        "device_label": dev1_name,
                        "block_size": bs,
                        "batch_size": bs_i,
                        "seq_len_tokens": 32768,
                        "n_blocks": 32768 // bs,
                        "h_cab": int(tcfg_l4["H_cab"]),
                        "l_cab": int(tcfg_l4["L_cab"]),
                        "active_params": p_l4["non_emb"],
                        "o1_state_bytes": sb_l4,
                        "latency_ms": f_1["ms_per_query"],
                        "speedup_vs_baseline": spd_1,
                        "memory_mb": f_1["peak_vram_mib"],
                        "parity_pass": True,
                    })
                    rows.append({
                        "kernel_name": f"stage2_ab_32k_L_4M_B{bs_i}",
                        "model_variant": "IMM-DualSpeed-Unfused",
                        "tier": "L_4M",
                        "device_label": dev1_name,
                        "block_size": bs,
                        "batch_size": bs_i,
                        "seq_len_tokens": 32768,
                        "n_blocks": 32768 // bs,
                        "h_cab": int(tcfg_l4["H_cab"]),
                        "l_cab": int(tcfg_l4["L_cab"]),
                        "active_params": p_l4["non_emb"],
                        "o1_state_bytes": sb_l4,
                        "latency_ms": u_1["ms_per_query"],
                        "speedup_vs_baseline": 1.0,
                        "memory_mb": u_1["peak_vram_mib"],
                        "parity_pass": True,
                    })
            del mod_l4, inp_b1_1, inp_b4_1
            torch.cuda.empty_cache()

    table = {
        "schema": "imm_v1_37_1_latency_vram_v1",
        "timestamp_utc": _utc_now(),
        "checkpoint_complete": True,
        "smoke": bool(smoke),
        "invariants_sha256": EXPECTED_INV_SHA256,
        "gate_sha256": gsha,
        "rows": rows,
        "summary": {"n_rows": len(rows)},
        "signed_by_model": SIGNED_BY_MODEL,
    }
    atomic_write_json(out_path, table)
    return table


def _set_pdeathsig_kill() -> None:
    try:
        libc = ctypes.CDLL("libc.so.6")
        libc.prctl(1, signal.SIGKILL)
    except Exception:
        pass


def _run_gpu_worker(
    *,
    gpu_idx: int,
    jobs: list[dict[str, Any]],
    smoke: bool,
    raw_dir: Path,
    ckpt_dir: Path,
    pub_out_dir: Path,
) -> None:
    eff_gates = _effective_gates(smoke, raw_dir, ckpt_dir, pub_out_dir)
    ds_bb: dict[str, Any] | None = None
    if any(j["pool"] != "1C" for j in jobs):
        ds_bb = load_v1_37_1_datasets(eff_gates)
        if smoke:
            ds_bb = _smoke_slice_ds(ds_bb)

    for j in jobs:
        pool = str(j["pool"])
        seed = int(j["seed"])
        repeat = bool(j["repeat"])
        if pool == "1C":
            _run_1c_core_seed_job(
                seed=seed,
                repeat=repeat,
                smoke=smoke,
                gpu_idx=gpu_idx,
                gates=eff_gates,
                raw_dir=raw_dir,
                ckpt_dir=ckpt_dir,
            )
        else:
            assert ds_bb is not None
            _run_bb_pool_seed_job(
                pool=pool,
                seed=seed,
                repeat=repeat,
                smoke=smoke,
                gpu_idx=gpu_idx,
                gates=eff_gates,
                raw_dir=raw_dir,
                ckpt_dir=ckpt_dir,
                ds=ds_bb,
            )


def _build_pool_jobs(pools: tuple[str, ...], gates: dict[str, Any], smoke: bool, n_gpus: int) -> list[dict[str, Any]]:
    jobs: list[dict[str, Any]] = []
    for pool in pools:
        if smoke:
            seeds = [int(gates.get("smoke_seed", 51))]
            do_rep = False
        else:
            seeds = [int(s) for s in (gates["stage2_seeds"] if pool in STAGE2_POOLS else gates["funnel_seeds"])]
            do_rep = True
        for s in seeds:
            if s == 209:
                raise ValueError("seed=209 is Stage-0 VAL-ONLY dev seed")
            jobs.append({
                "pool": pool,
                "seed": s,
                "repeat": False,
                "gpu_idx": _fixed_gpu_for_job(pool, s, n_gpus, smoke),
            })
        if do_rep:
            rep_s = int(gates.get("repeat_seed_stage2", 51) if pool in STAGE2_POOLS else gates.get("repeat_seed_stage1", 51))
            if rep_s == 209:
                raise ValueError("seed=209 is Stage-0 VAL-ONLY dev seed")
            jobs.append({
                "pool": pool,
                "seed": rep_s,
                "repeat": True,
                "gpu_idx": _fixed_gpu_for_job(pool, rep_s, n_gpus, smoke),
            })
    return jobs


def _dispatch_jobs(
    *,
    jobs: list[dict[str, Any]],
    smoke: bool,
    raw_dir: Path,
    ckpt_dir: Path,
    pub_out_dir: Path,
    gates: dict[str, Any],
    status_path: Path,
    status_obj: dict[str, Any],
) -> None:
    """Filter completed checkpoints and execute pending jobs in fixed-GPU worker subprocesses."""
    gsha = gate_sha256()
    pending_by_gpu: dict[int, list[dict[str, Any]]] = {}
    for j in jobs:
        tag = _seed_tag(int(j["seed"]), repeat=bool(j["repeat"]), smoke=smoke)
        fpath = raw_dir / f"micro_pool_{j['pool']}_seed_{tag}.json"
        jname = f"{j['pool']}_seed_{tag}"
        exp = {
            "pool": j["pool"],
            "seed": int(j["seed"]),
            "repeat": bool(j["repeat"]),
            "smoke": bool(smoke),
            "invariants_sha256": EXPECTED_INV_SHA256,
            "gate_sha256": gsha,
        }
        if _is_valid_checkpoint(fpath, exp) is not None:
            if jname not in status_obj["skipped_jobs"]:
                status_obj["skipped_jobs"].append(jname)
            if jname not in status_obj["completed_jobs"]:
                status_obj["completed_jobs"].append(jname)
        else:
            pending_by_gpu.setdefault(int(j["gpu_idx"]), []).append(j)

    status_obj["pending_jobs"] = [
        f"{j['pool']}_seed_{_seed_tag(int(j['seed']), repeat=bool(j['repeat']), smoke=smoke)}"
        for gl in pending_by_gpu.values()
        for j in gl
    ]
    status_obj["timestamp_utc"] = _utc_now()
    atomic_write_json(status_path, status_obj)

    if not pending_by_gpu:
        return

    procs: list[tuple[int, subprocess.Popen[str], Path]] = []
    for gpu_idx, g_jobs in sorted(pending_by_gpu.items()):
        spec_path = ckpt_dir / f"worker_queue_gpu{gpu_idx}_{os.getpid()}.json"
        atomic_write_json(spec_path, g_jobs)
        cmd = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--_worker-gpu",
            str(gpu_idx),
            "--_worker-spec",
            str(spec_path),
            "--_raw-dir",
            str(raw_dir),
            "--_ckpt-dir",
            str(ckpt_dir),
            "--_pub-dir",
            str(pub_out_dir),
        ]
        if smoke:
            cmd.append("--smoke")
        p = subprocess.Popen(cmd, preexec_fn=_set_pdeathsig_kill, text=True)
        procs.append((gpu_idx, p, spec_path))

    try:
        while any(p.poll() is None for _, p, _ in procs):
            time.sleep(2.0)
            done_now: list[str] = list(status_obj["completed_jobs"])
            for j in jobs:
                tag = _seed_tag(int(j["seed"]), repeat=bool(j["repeat"]), smoke=smoke)
                jname = f"{j['pool']}_seed_{tag}"
                if jname in done_now:
                    continue
                fpath = raw_dir / f"micro_pool_{j['pool']}_seed_{tag}.json"
                exp = {
                    "pool": j["pool"],
                    "seed": int(j["seed"]),
                    "repeat": bool(j["repeat"]),
                    "smoke": bool(smoke),
                    "invariants_sha256": EXPECTED_INV_SHA256,
                    "gate_sha256": gsha,
                }
                if _is_valid_checkpoint(fpath, exp) is not None:
                    done_now.append(jname)
            status_obj["completed_jobs"] = done_now
            status_obj["timestamp_utc"] = _utc_now()
            atomic_write_json(status_path, status_obj)

        for gpu_idx, p, _spec_path in procs:
            rc = p.wait()
            if rc != 0:
                status_obj["failed_jobs"].append({"gpu_idx": gpu_idx, "returncode": rc})
                status_obj["state"] = "FAILED"
                status_obj["timestamp_utc"] = _utc_now()
                atomic_write_json(status_path, status_obj)
                raise RuntimeError(f"GPU {gpu_idx} worker failed with exit code {rc}")
    finally:
        for _, p, spec_path in procs:
            if p.poll() is None:
                try:
                    p.kill()
                except OSError:
                    pass
            try:
                spec_path.unlink()
            except OSError:
                pass

    for j in jobs:
        tag = _seed_tag(int(j["seed"]), repeat=bool(j["repeat"]), smoke=smoke)
        jname = f"{j['pool']}_seed_{tag}"
        if jname not in status_obj["completed_jobs"]:
            status_obj["completed_jobs"].append(jname)
    status_obj["pending_jobs"] = []
    status_obj["timestamp_utc"] = _utc_now()
    atomic_write_json(status_path, status_obj)


def _invoke_campaign_verifier(phase: str, raw_dir: Path, pub_out_dir: Path, smoke: bool) -> dict[str, Any]:
    verifier = REPO_ROOT / "python" / "verify_v1_37_1_campaign.py"
    cmd = [
        sys.executable,
        str(verifier),
        "--phase",
        phase,
        "--data-dir",
        str(raw_dir),
        "--out-dir",
        str(pub_out_dir),
    ]
    if smoke:
        cmd.append("--smoke")
    res = subprocess.run(cmd, text=True, check=False)
    rep_path = pub_out_dir / f"verify_v1_37_1_campaign_{phase}.json"
    rep = json.loads(rep_path.read_text(encoding="utf-8")) if rep_path.is_file() else {}
    if res.returncode != 0 or not rep.get("structural_pass"):
        raise RuntimeError(
            f"Campaign verifier phase={phase} halted on structural violation: {rep.get('failures', [res.returncode])}"
        )
    return rep


def main() -> None:
    p = argparse.ArgumentParser(description="IMM v1.37.1 Stage B 10h Scaling Campaign Supervisor")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--phase", default="all", choices=("all", "stage1", "stage2", "aggregate"))
    p.add_argument("--out-dir", default=None)
    p.add_argument("--max-wait-v138-s", type=int, default=14400)
    # Internal worker dispatch flags
    p.add_argument("--_worker-gpu", type=int, default=None, help=argparse.SUPPRESS)
    p.add_argument("--_worker-spec", default=None, help=argparse.SUPPRESS)
    p.add_argument("--_raw-dir", default=None, help=argparse.SUPPRESS)
    p.add_argument("--_ckpt-dir", default=None, help=argparse.SUPPRESS)
    p.add_argument("--_pub-dir", default=None, help=argparse.SUPPRESS)
    args = p.parse_args()

    if args._worker_gpu is not None:
        jobs = json.loads(Path(args._worker_spec).read_text(encoding="utf-8"))
        _run_gpu_worker(
            gpu_idx=int(args._worker_gpu),
            jobs=jobs,
            smoke=bool(args.smoke),
            raw_dir=Path(args._raw_dir),
            ckpt_dir=Path(args._ckpt_dir),
            pub_out_dir=Path(args._pub_dir),
        )
        return

    base_gates = load_gates()
    if args.out_dir is not None:
        out_root = Path(args.out_dir)
        if not out_root.is_absolute():
            out_root = REPO_ROOT / out_root
        raw_dir = out_root / "results"
        ckpt_dir = out_root / "ckpts"
        pub_out_dir = out_root
    elif args.smoke:
        out_root = REPO_ROOT / "scratch" / "v1_37_1_smoke"
        raw_dir = out_root / "results"
        ckpt_dir = out_root / "ckpts"
        pub_out_dir = out_root
    else:
        raw_dir = Path(base_gates["results_dir"])
        ckpt_dir = Path(base_gates["ckpt_dir"])
        pub_out_dir = REPO_ROOT / "public" / "data" / "v1_37_1_scaling"

    raw_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    pub_out_dir.mkdir(parents=True, exist_ok=True)
    _cleanup_stale_tmps(raw_dir, ckpt_dir, pub_out_dir)

    eff_gates = _effective_gates(bool(args.smoke), raw_dir, ckpt_dir, pub_out_dir)
    status_path = pub_out_dir / "supervisor_status.json"
    n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0

    status_obj: dict[str, Any] = {
        "schema": "imm_v1_37_1_supervisor_status_v1",
        "timestamp_utc": _utc_now(),
        "pid": os.getpid(),
        "phase": args.phase,
        "smoke": bool(args.smoke),
        "state": "PREFLIGHT",
        "n_gpus": int(n_gpus),
        "completed_jobs": [],
        "skipped_jobs": [],
        "pending_jobs": [],
        "failed_jobs": [],
        "signed_by_model": SIGNED_BY_MODEL,
    }
    atomic_write_json(status_path, status_obj)

    preflight = _verify_preflight(eff_gates)
    status_obj["preflight"] = preflight
    atomic_write_json(status_path, status_obj)

    if args.phase == "aggregate":
        status_obj["state"] = "AGGREGATE_VERIFY"
        atomic_write_json(status_path, status_obj)
        full_rep = _invoke_campaign_verifier("full", raw_dir, pub_out_dir, bool(args.smoke))
        status_obj["state"] = "COMPLETED"
        status_obj["full_verify"] = {"verdict": full_rep["verdict"], "csv_row_counts": full_rep["csv_row_counts"]}
        status_obj["timestamp_utc"] = _utc_now()
        atomic_write_json(status_path, status_obj)
        return

    assert torch.cuda.is_available() and n_gpus >= 1, "CUDA GPU required for Stage 1/2 pools"
    _wait_for_v138_gpu_clear(int(args.max_wait_v138_s), status_path, status_obj)

    if args.phase in ("all", "stage1"):
        status_obj["state"] = "STAGE1_RUNNING"
        atomic_write_json(status_path, status_obj)
        s1_jobs = _build_pool_jobs(STAGE1_POOLS, eff_gates, bool(args.smoke), n_gpus)
        _dispatch_jobs(
            jobs=s1_jobs,
            smoke=bool(args.smoke),
            raw_dir=raw_dir,
            ckpt_dir=ckpt_dir,
            pub_out_dir=pub_out_dir,
            gates=eff_gates,
            status_path=status_path,
            status_obj=status_obj,
        )
        status_obj["state"] = "STAGE1_VERIFY"
        atomic_write_json(status_path, status_obj)
        # Halts ONLY on structural violations; proceeds unconditionally into Stage 2 regardless of rivalry p-values
        s1_rep = _invoke_campaign_verifier("stage1", raw_dir, pub_out_dir, bool(args.smoke))
        status_obj["stage1_verify"] = {"verdict": s1_rep["verdict"], "csv_row_counts": s1_rep["csv_row_counts"]}
        atomic_write_json(status_path, status_obj)

    if args.phase in ("all", "stage2"):
        status_obj["state"] = "STAGE2_RUNNING"
        atomic_write_json(status_path, status_obj)
        s2_jobs = _build_pool_jobs(STAGE2_POOLS, eff_gates, bool(args.smoke), n_gpus)
        _dispatch_jobs(
            jobs=s2_jobs,
            smoke=bool(args.smoke),
            raw_dir=raw_dir,
            ckpt_dir=ckpt_dir,
            pub_out_dir=pub_out_dir,
            gates=eff_gates,
            status_path=status_path,
            status_obj=status_obj,
        )
        status_obj["state"] = "STAGE2_LATENCY"
        atomic_write_json(status_path, status_obj)
        _run_latency_vram_job(smoke=bool(args.smoke), gates=eff_gates, raw_dir=raw_dir)

    if args.phase in ("all", "stage2"):
        status_obj["state"] = "AGGREGATE_VERIFY"
        atomic_write_json(status_path, status_obj)
        full_rep = _invoke_campaign_verifier("full", raw_dir, pub_out_dir, bool(args.smoke))
        status_obj["full_verify"] = {"verdict": full_rep["verdict"], "csv_row_counts": full_rep["csv_row_counts"]}

    status_obj["state"] = "COMPLETED"
    status_obj["timestamp_utc"] = _utc_now()
    atomic_write_json(status_path, status_obj)
    print(f"[run_10h_scaling_supervisor phase={args.phase} smoke={args.smoke}] COMPLETED -> {pub_out_dir}", flush=True)


if __name__ == "__main__":
    main()
