"""Stage 1.23 Autonomous Napkin-Math Proofs: Probe 1 (muP beta_t), Probe 2 (32k Latency on RTX 3060), Probe 3 (LM Aux Causality)."""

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

import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

from imm_v1_11_1_stress.stats_utils import configure_determinism, device_report, set_device
from imm_v1_23_funnel.models_1_23 import (
    IMMMultiHeadV123Model,
    build_mup_optimizer,
    build_v123_model,
    enforce_strict_fp32,
)

enforce_strict_fp32()

GATES_PATH = Path(__file__).resolve().parent / "gates.json"
DEFAULT_OUT_PATH = Path(
    "/home/mrpoink/.gemini/antigravity/brain/4dfdd19d-fbe5-4503-9000-7d47ba03e10d/scratch/v1_23_funnel_results/napkin_probes_1_23.json"
)


def _largest(vals: Any) -> float:
    return float(np.amax(np.asarray(list(vals), dtype=np.float64)))


def _smallest(vals: Any) -> float:
    return float(np.amin(np.asarray(list(vals), dtype=np.float64)))


def _spread_pct(vals: list[float]) -> float:
    arr = np.asarray(vals, dtype=np.float64)
    lo = float(np.amin(arr))
    hi = float(np.amax(arr))
    mu = float(arr.mean())
    return float(((hi - lo) / (mu if abs(mu) > 1e-12 else 1.0)) * 100.0)


def run_probe1_mup_beta(gates: dict[str, Any], dev: torch.device, block_size: int = 16) -> dict[str, Any]:
    """Probe 1: Width-invariance across d_model in {64, 128, 256, 384} (H_cab in {1, 2, 4, 8}) + 1,000-init sweep."""
    t0 = time.perf_counter()
    tiers = ["S_250k", "M_1M", "L_4M", "XL_10M"]
    lr_base = float(gates["tiers"]["S_250k"].get("lr_base", 0.002))
    beta_shared_power = float(gates.get("beta_shared_power", 0.5))

    b_sz, t_blk = 32, 8
    n_probe_seeds = 16

    width_records: dict[str, Any] = {}
    preact_vals: list[float] = []
    beta_std_vals: list[float] = []
    grad_norm_vals: list[float] = []
    vhat_rms_vals: list[float] = []
    saturated_heads_total = 0

    for tier_name in tiers:
        tcfg = gates["tiers"][tier_name]
        d_model = int(tcfg["d_model"])
        h_cab = int(tcfg["H_cab"])
        pas, sbs, mbs, gns, vrs = [], [], [], [], []
        tier_sat = 0

        for sd in range(201, 201 + n_probe_seeds):
            configure_determinism(sd)
            mod = build_v123_model(
                "IMM-v123",
                tier_name,
                gates,
                device=dev,
                task="babilong",
                block_size_override=block_size,
                use_lm_aux=True,
            )
            assert isinstance(mod, IMMMultiHeadV123Model)
            mod.train()
            opt = build_mup_optimizer(
                mod,
                lr_base=lr_base,
                weight_decay=0.01,
                beta_shared_power=beta_shared_power,
            )

            last_grad_norm = 0.0
            for step in range(5):
                gen = torch.Generator(device=dev).manual_seed(sd * 100 + step)
                h_blk = torch.randn(b_sz, t_blk, d_model, device=dev, generator=gen)
                v_seq = torch.randn(b_sz, h_cab, t_blk, 32, device=dev, generator=gen)
                u_seq = torch.randn(b_sz, h_cab, t_blk, 32, device=dev, generator=gen)
                valid_blk = torch.ones(b_sz, t_blk, dtype=torch.bool, device=dev)
                targets = torch.randint(0, 6, (b_sz,), device=dev, generator=gen)

                opt.zero_grad(set_to_none=True)
                v_hat_last, logits_cab_last, st = mod._rollout_from_dual(v_seq, u_seq, valid_blk, h_blk=h_blk)
                feat = torch.cat([v_hat_last, logits_cab_last], dim=-1).reshape(b_sz, -1)
                logits = mod.bb_head(feat)
                loss = F.cross_entropy(logits, targets) + 0.3 * st["last_aux_mse"] + 0.005 * st["last_beta_mean"]
                loss.backward()
                g_sh = mod.w_beta_shared.grad
                g_hd = mod.w_beta_head.grad
                assert g_sh is not None and g_hd is not None
                last_grad_norm = float(torch.sqrt((g_sh * g_sh).sum() + (g_hd * g_hd).sum()).item())
                torch.nn.utils.clip_grad_norm_(mod.parameters(), 1.0)
                opt.step()

            mod.eval()
            with torch.no_grad():
                gen_ev = torch.Generator(device=dev).manual_seed(9999)
                h_ev = torch.randn(b_sz, t_blk, d_model, device=dev, generator=gen_ev)
                v_ev = torch.randn(b_sz, h_cab, t_blk, 32, device=dev, generator=gen_ev)
                u_ev = torch.randn(b_sz, h_cab, t_blk, 32, device=dev, generator=gen_ev)
                vb_ev = torch.ones(b_sz, t_blk, dtype=torch.bool, device=dev)
                _, _, st_eval = mod._rollout_from_dual(v_ev, u_ev, vb_ev, h_blk=h_ev)
                assert mod._last_beta is not None and mod._last_beta_preact is not None
                beta_t = mod._last_beta.squeeze(-1)
                preact = mod._last_beta_preact.squeeze(-1)
                v_hat_seq = st_eval["v_hat_seq"]
                pas.append(float(preact.abs().mean().item()))
                sbs.append(float(beta_t.std(unbiased=True).item()))
                mbs.append(float(beta_t.mean().item()))
                gns.append(last_grad_norm)
                vrs.append(float(torch.sqrt((v_hat_seq * v_hat_seq).mean()).item()))
                head_means = beta_t.mean(dim=(0, 2)).detach().cpu().tolist()
                tier_sat += sum(1 for hm in head_means if hm < 0.02 or hm > 0.95)

        saturated_heads_total += tier_sat
        mean_abs_preact = float(np.mean(pas))
        std_beta = float(np.mean(sbs))
        last_grad_norm = float(np.mean(gns))
        v_hat_rms = float(np.mean(vrs))

        preact_vals.append(mean_abs_preact)
        beta_std_vals.append(std_beta)
        grad_norm_vals.append(last_grad_norm)
        vhat_rms_vals.append(v_hat_rms)
        width_records[tier_name] = {
            "d_model": d_model,
            "H_cab": h_cab,
            "n_probe_seeds": n_probe_seeds,
            "mean_abs_beta_preact": mean_abs_preact,
            "std_beta_t": std_beta,
            "mean_beta_t": float(np.mean(mbs)),
            "grad_norm_w_beta": last_grad_norm,
            "v_hat_rms": v_hat_rms,
            "saturated_heads": int(tier_sat),
        }

    spreads = {
        "mean_abs_beta_preact_spread_pct": _spread_pct(preact_vals),
        "std_beta_t_spread_pct": _spread_pct(beta_std_vals),
        "grad_norm_w_beta_spread_pct": _spread_pct(grad_norm_vals),
        "v_hat_rms_spread_pct": _spread_pct(vhat_rms_vals),
    }
    width_pass = (
        _largest(spreads.values()) < 15.0
        and saturated_heads_total == 0
    )

    # 1,000 random initializations + 5-step AdamW updates across d_model in {64, 128, 256, 384}
    n_inits_per_width = 250
    locked_low = 0
    locked_high = 0
    init_beta_means: list[float] = []
    step5_beta_means: list[float] = []
    for w_idx, (d_m, h_c) in enumerate(((64, 1), (128, 2), (256, 4), (384, 8))):
        m_d = float(d_m) / 64.0
        lr_w_sh = lr_base / (m_d ** beta_shared_power)
        g_gen = torch.Generator(device=dev).manual_seed(7000 + w_idx)
        h_syn = torch.randn(n_inits_per_width, 8, 8, d_m, device=dev, generator=g_gen)
        u_syn = torch.randn(n_inits_per_width, 8, h_c, 8, 32, device=dev, generator=g_gen)
        h_norm = F.layer_norm(h_syn, (d_m,), None, None, 1e-5)
        u_norm = F.layer_norm(u_syn.transpose(2, 3), (h_c, 32), None, None, 1e-5).transpose(2, 3)

        w_sh = torch.randn(n_inits_per_width, d_m, 1, device=dev, generator=g_gen).requires_grad_(True)
        w_hd = torch.zeros(n_inits_per_width, h_c, 32, device=dev, requires_grad=True)
        b_bt = torch.full((n_inits_per_width, 1), -0.70, device=dev, requires_grad=True)
        opt_i = torch.optim.AdamW(
            [
                {"params": [w_sh], "lr": lr_w_sh, "weight_decay": 0.01},
                {"params": [w_hd], "lr": lr_base, "weight_decay": 0.01},
                {"params": [b_bt], "lr": lr_base, "weight_decay": 0.0},
            ]
        )
        # Random linear readout target per init simulating task + beta sparsity
        proj_tgt = torch.randn(n_inits_per_width, 8, h_c, 8, device=dev, generator=g_gen) * 0.2

        with torch.no_grad():
            z0 = (torch.einsum("nbtd,ndi->nbti", h_norm, w_sh) / math.sqrt(float(d_m))).squeeze(-1).unsqueeze(2)
            u0 = z0 - b_bt.view(n_inits_per_width, 1, 1, 1)
            s0 = 0.5 * (1.0 + u0 * torch.rsqrt(1.0 + u0 * u0))
            b0 = (s0 * s0).mean(dim=(1, 2, 3))
            init_beta_means.extend(b0.cpu().tolist())

        for _ in range(5):
            opt_i.zero_grad(set_to_none=True)
            z_s = (torch.einsum("nbtd,ndi->nbti", h_norm, w_sh) / math.sqrt(float(d_m))).squeeze(-1).unsqueeze(2)
            z_h = torch.einsum("nbhtd,nhd->nbht", u_norm, w_hd) / math.sqrt(32.0)
            u_t = z_s + z_h - b_bt.view(n_inits_per_width, 1, 1, 1)
            s_t = 0.5 * (1.0 + u_t * torch.rsqrt(1.0 + u_t * u_t))
            beta_t = s_t * s_t
            # Per-init sum so each of the 1000 inits gets full independent gradient
            loss_vec = ((beta_t - (0.5 + proj_tgt)) ** 2).mean(dim=(1, 2, 3)) + 0.005 * beta_t.mean(dim=(1, 2, 3))
            loss_vec.sum().backward()
            opt_i.step()

        with torch.no_grad():
            z_s = (torch.einsum("nbtd,ndi->nbti", h_norm, w_sh) / math.sqrt(float(d_m))).squeeze(-1).unsqueeze(2)
            z_h = torch.einsum("nbhtd,nhd->nbht", u_norm, w_hd) / math.sqrt(32.0)
            u_t = z_s + z_h - b_bt.view(n_inits_per_width, 1, 1, 1)
            s_t = 0.5 * (1.0 + u_t * torch.rsqrt(1.0 + u_t * u_t))
            beta_end = s_t * s_t
            b_end_mean = beta_end.mean(dim=(1, 2, 3))
            locked_low += int((b_end_mean < 0.02).sum().item())
            locked_high += int((b_end_mean > 0.95).sum().item())
            step5_beta_means.extend(b_end_mean.cpu().tolist())

    sweep_pass = (locked_low == 0) and (locked_high == 0)
    return {
        "passed": bool(width_pass and sweep_pass),
        "width_pass": bool(width_pass),
        "sweep_pass": bool(sweep_pass),
        "beta_shared_power": beta_shared_power,
        "lr_base": lr_base,
        "by_tier": width_records,
        "spreads_pct": spreads,
        "saturated_heads_total": int(saturated_heads_total),
        "init_sweep_1000": {
            "n_inits": 1000,
            "locked_low_lt_0_02": int(locked_low),
            "locked_high_gt_0_95": int(locked_high),
            "init_beta_amin": _smallest(init_beta_means),
            "init_beta_amax": _largest(init_beta_means),
            "step5_beta_amin": _smallest(step5_beta_means),
            "step5_beta_amax": _largest(step5_beta_means),
            "step5_beta_mean": float(np.mean(step5_beta_means)),
        },
        "wall_clock_s": float(time.perf_counter() - t0),
    }


def _time_32k_forward(
    mod: torch.nn.Module,
    inp: torch.Tensor,
    dev: torch.device,
    n_warmup: int = 2,
    n_iters: int = 4,
) -> dict[str, Any]:
    mod.eval()
    b = int(inp.shape[0])
    torch.cuda.empty_cache()
    torch.cuda.synchronize(dev)
    torch.cuda.reset_peak_memory_stats(dev)
    try:
        with torch.no_grad():
            for _ in range(n_warmup):
                _ = mod.forward_babilong(inp)
            torch.cuda.synchronize(dev)
            torch.cuda.reset_peak_memory_stats(dev)
            t0 = time.perf_counter()
            for _ in range(n_iters):
                _ = mod.forward_babilong(inp)
            torch.cuda.synchronize(dev)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0 / float(n_iters)
            vram_mib = float(torch.cuda.max_memory_allocated(dev) / (1024.0 ** 2))
        return {
            "oom": False,
            "ms_per_batch": float(elapsed_ms),
            "ms_per_query": float(elapsed_ms / float(b)),
            "peak_vram_mib": vram_mib,
        }
    except torch.cuda.OutOfMemoryError:
        torch.cuda.synchronize(dev)
        vram_mib = float(torch.cuda.max_memory_allocated(dev) / (1024.0 ** 2))
        torch.cuda.empty_cache()
        return {
            "oom": True,
            "ms_per_batch": None,
            "ms_per_query": None,
            "peak_vram_mib": vram_mib,
        }


def run_probe2_32k_latency(gates: dict[str, Any], dev: torch.device) -> dict[str, Any]:
    """Probe 2: XL_10M (d=384, H_cab=8) T_tok=32,768 latency at B=1 and B=4 across block_size in {8, 16, 32}."""
    t0 = time.perf_counter()
    configure_determinism(209)
    t_tok = 32768
    inp_b1 = torch.randint(4, 2000, (1, t_tok), device=dev, dtype=torch.int64)
    inp_b4 = torch.randint(4, 2000, (4, t_tok), device=dev, dtype=torch.int64)

    results: dict[str, Any] = {}

    # v1.22 IMM-Snap baseline (block_size=8)
    m_v122 = build_v123_model(
        "IMM-v122-Snap", "XL_10M", gates, device=dev, task="babilong", block_size_override=8, enforce_band=False
    )
    res_v122_b1 = _time_32k_forward(m_v122, inp_b1, dev)
    res_v122_b4 = _time_32k_forward(m_v122, inp_b4, dev)
    results["IMM-v122-Snap_bs8"] = {"B1": res_v122_b1, "B4": res_v122_b4, "block_size": 8, "L_blk": t_tok // 8}
    del m_v122
    torch.cuda.empty_cache()

    base_b1_ms = float(res_v122_b1["ms_per_query"])
    base_b4_ms = float(res_v122_b4["ms_per_query"])

    imm_speedups: dict[int, dict[str, float]] = {}
    for bs in (8, 16, 32):
        for arm in ("IMM-v123", "GatedDeltaNet-Fair", "CausalTF-RoPE-Fair"):
            key = f"{arm}_bs{bs}"
            mod = build_v123_model(
                arm, "XL_10M", gates, device=dev, task="babilong", block_size_override=bs, use_lm_aux=True
            )
            r_b1 = _time_32k_forward(mod, inp_b1, dev)
            r_b4 = _time_32k_forward(mod, inp_b4, dev)
            entry: dict[str, Any] = {
                "B1": r_b1,
                "B4": r_b4,
                "block_size": int(bs),
                "L_blk": int(t_tok // bs),
            }
            if arm == "IMM-v123" and (not r_b1["oom"]) and (not r_b4["oom"]):
                sp_b1 = base_b1_ms / float(r_b1["ms_per_query"])
                sp_b4 = base_b4_ms / float(r_b4["ms_per_query"])
                entry["speedup_vs_v122_B1"] = float(sp_b1)
                entry["speedup_vs_v122_B4"] = float(sp_b4)
                imm_speedups[bs] = {"B1": float(sp_b1), "B4": float(sp_b4)}
            results[key] = entry
            del mod
            torch.cuda.empty_cache()

    # Pick fastest block_size in {16, 32} meeting >= 2.2x speedup on both B=1 and B=4
    best_bs = 16
    best_score = -1.0
    for bs in (16, 32):
        sp = imm_speedups.get(bs)
        if sp is not None:
            sc = sp["B1"] if sp["B1"] < sp["B4"] else sp["B4"]
            if sc > best_score:
                best_score = sc
                best_bs = bs

    return {
        "passed": bool(best_score >= 2.2),
        "target_speedup": 2.2,
        "best_block_size": int(best_bs),
        "best_min_speedup_vs_v122": float(best_score),
        "v122_baseline_B1_ms_q": base_b1_ms,
        "v122_baseline_B4_ms_q": base_b4_ms,
        "timings": results,
        "wall_clock_s": float(time.perf_counter() - t0),
    }


def run_probe3_lm_aux(gates: dict[str, Any], dev: torch.device, block_size: int = 16) -> dict[str, Any]:
    """Probe 3: Strict future_peek_max == 0.0 causality + 5-step LM loss drop across CausalTF, GDN, IMM."""
    t0 = time.perf_counter()
    configure_determinism(209)
    b_sz, t_tok = 4, 64
    seq_orig = torch.randint(4, 2000, (b_sz, t_tok), device=dev, dtype=torch.int64)
    cut_positions = (19, 32, 45)
    lr_base = float(gates["tiers"]["S_250k"].get("lr_base", 0.002))

    # Fixed 128-token synthetic sequence for 5-step LM loss drop verification
    train_seq = torch.randint(4, 512, (16, 128), device=dev, dtype=torch.int64)
    train_targets = torch.arange(16, device=dev, dtype=torch.int64) % 6

    arm_reports: dict[str, Any] = {}
    overall_peek = 0.0
    all_decreased = True

    for arm in ("CausalTF-RoPE-Fair", "GatedDeltaNet-Fair", "IMM-v123"):
        configure_determinism(209)
        mod = build_v123_model(
            arm, "S_250k", gates, device=dev, task="babilong", block_size_override=block_size, use_lm_aux=True
        )
        mod.eval()

        peek_by_cut: dict[str, float] = {}
        with torch.no_grad():
            lg_orig = mod.forward_lm_logits(seq_orig)
            for pos in cut_positions:
                seq_mut = seq_orig.clone()
                seq_mut[:, pos:] = torch.randint(4, 2000, (b_sz, t_tok - pos), device=dev, dtype=torch.int64)
                lg_mut = mod.forward_lm_logits(seq_mut)
                diff = float((lg_orig[:, :pos, :] - lg_mut[:, :pos, :]).abs().amax().item())
                peek_by_cut[f"pos_{pos}"] = diff
                if diff > overall_peek:
                    overall_peek = diff

        # Verify 5-step LM aux loss decrease
        mod.train()
        opt = build_mup_optimizer(mod, lr_base=lr_base, weight_decay=0.01)
        lm_losses: list[float] = []
        for _ in range(5):
            opt.zero_grad(set_to_none=True)
            bb_lg = mod.forward_babilong(train_seq, compute_lm_loss=True)
            ce_task = F.cross_entropy(bb_lg, train_targets)
            ce_lm = mod._last_lm_loss
            lm_losses.append(float(ce_lm.item()))
            loss = ce_task + 0.2 * ce_lm
            loss.backward()
            torch.nn.utils.clip_grad_norm_(mod.parameters(), 1.0)
            opt.step()

        dropped = lm_losses[-1] < lm_losses[0] - 0.1
        if not dropped:
            all_decreased = False
        arm_reports[arm] = {
            "future_peek_by_cut": peek_by_cut,
            "future_peek_max": _largest(peek_by_cut.values()),
            "lm_loss_step0": lm_losses[0],
            "lm_loss_step4": lm_losses[-1],
            "lm_loss_drop": float(lm_losses[0] - lm_losses[-1]),
            "lm_loss_trajectory": lm_losses,
            "lm_dropped": bool(dropped),
        }

    return {
        "passed": bool(overall_peek == 0.0 and all_decreased),
        "future_peek_max": float(overall_peek),
        "all_arms_lm_dropped": bool(all_decreased),
        "block_size": int(block_size),
        "arms": arm_reports,
        "wall_clock_s": float(time.perf_counter() - t0),
    }


def main() -> None:
    gates = json.loads(GATES_PATH.read_text(encoding="utf-8"))
    dev = set_device("cuda:0")
    assert dev.type == "cuda", f"CUDA required, got {dev}"

    p2 = run_probe2_32k_latency(gates, dev)
    chosen_bs = int(p2["best_block_size"])
    p1 = run_probe1_mup_beta(gates, dev, block_size=chosen_bs)
    p3 = run_probe3_lm_aux(gates, dev, block_size=chosen_bs)

    out = {
        "stage": "v1_23_napkin_probes",
        "device": device_report(),
        "chosen_block_size": chosen_bs,
        "all_probes_passed": bool(p1["passed"] and p2["passed"] and p3["passed"]),
        "probe1_mup_beta": p1,
        "probe2_32k_latency": p2,
        "probe3_lm_aux": p3,
    }
    DEFAULT_OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    DEFAULT_OUT_PATH.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"[1.23-probes] all_passed={out['all_probes_passed']} chosen_bs={chosen_bs} saved={DEFAULT_OUT_PATH}")


if __name__ == "__main__":
    main()
