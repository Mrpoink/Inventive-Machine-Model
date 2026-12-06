"""Stage 1.18:3 Persistent Warp-Group CUDA Kernel Parity, VRAM, & Throughput Benchmark."""

from __future__ import annotations

import os

for _env_k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_env_k, "1")
os.environ.setdefault("PYTHONHASHSEED", "0")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")

import argparse
import time
from typing import Any

import numpy as np
import torch

from imm_kernels.persistent_cabinet_cuda import run_o1_cabinet_cuda, unit_test_chol8, unit_test_monoid
from imm_v1_11_1_stress.stats_utils import (
    configure_determinism,
    device_report,
    nll_acc_from_logits,
    set_device,
)
from imm_v1_11_1_stress.worlds_stress import build_stress_suite, prepare_stress_inputs
from imm_v1_12_tournament.tournament import _composite_score
from imm_v1_15_diagnostics.horizon_1_15_2 import _build_2a_split, _chunked_seq_forward
from imm_v1_18_core.cabinets_1_18 import load_or_build_v118_models, run_o1_cabinet_1_18
from imm_v1_18_core.models_1_18 import enforce_strict_fp32
from imm_v1_18_core.runner_1_18 import _load_seq_rivals

CUDA_BENCH_ARMS_1_18: tuple[str, ...] = ("I1", "I4")


def _bench_cuda_fn(
    fn: Any,
    dev: torch.device,
    warmup: int = 2,
    reps: int = 5,
    catch_oom: bool = False,
) -> dict[str, Any]:
    """Measure warmed wall-clock latency & peak VRAM (MiB) with strict FP32 and explicit CUDA sync."""
    enforce_strict_fp32()
    try:
        with torch.no_grad():
            for _ in range(max(0, int(warmup))):
                fn()
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
            samples_ms: list[float] = []
            peak_bytes_max = 0
            for _ in range(max(1, int(reps))):
                if dev.type == "cuda":
                    torch.cuda.synchronize(dev)
                    torch.cuda.reset_peak_memory_stats(dev)
                t0 = time.perf_counter()
                fn()
                if dev.type == "cuda":
                    torch.cuda.synchronize(dev)
                    peak_bytes_max = max(peak_bytes_max, int(torch.cuda.max_memory_allocated(dev)))
                samples_ms.append((time.perf_counter() - t0) * 1000.0)
        arr = np.asarray(samples_ms, dtype=np.float64)
        return {
            "oom": False,
            "min_ms": float(arr.min()),
            "median_ms": float(np.median(arr)),
            "mean_ms": float(arr.mean()),
            "std_ms": float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0,
            "samples_ms": [round(float(x), 3) for x in samples_ms],
            "peak_vram_mib": round(float(peak_bytes_max / (1024.0 ** 2)), 2),
        }
    except torch.cuda.OutOfMemoryError:
        if not catch_oom:
            raise
        peak_mib = round(float(torch.cuda.max_memory_allocated(dev) / (1024.0 ** 2)), 2) if dev.type == "cuda" else 0.0
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        return {
            "oom": True,
            "peak_vram_mib": peak_mib,
        }


def _compare_logits(
    cuda_out: dict[str, Any],
    ref_out: dict[str, Any],
    targets: np.ndarray,
    eval_mask: np.ndarray,
) -> dict[str, Any]:
    """Compare CUDA vs eager reference logits & accuracies cleanly on eval_mask and full stream."""
    c_lg = np.asarray(cuda_out["logits"], dtype=np.float64)
    r_lg = np.asarray(ref_out["logits"], dtype=np.float64)
    diff = np.abs(c_lg - r_lg)

    c_pred = c_lg.argmax(axis=-1)
    r_pred = r_lg.argmax(axis=-1)
    amm_all = int((c_pred != r_pred).sum())
    amm_eval = int(((c_pred != r_pred) & eval_mask).sum())

    acc_cuda = float(nll_acc_from_logits(c_lg, targets, mask=eval_mask)["acc"])
    acc_ref = float(nll_acc_from_logits(r_lg, targets, mask=eval_mask)["acc"])
    nll_cuda = float(nll_acc_from_logits(c_lg, targets, mask=eval_mask)["nll"])
    nll_ref = float(nll_acc_from_logits(r_lg, targets, mask=eval_mask)["nll"])

    return {
        "max_logit_diff": float(diff.max()),
        "mean_logit_diff": float(diff.mean()),
        "eval_max_logit_diff": float(diff[eval_mask].max()) if eval_mask.any() else 0.0,
        "eval_mean_logit_diff": float(diff[eval_mask].mean()) if eval_mask.any() else 0.0,
        "argmax_mismatch_all": amm_all,
        "argmax_mismatch_eval": amm_eval,
        "acc_cuda": acc_cuda,
        "acc_ref": acc_ref,
        "acc_diff": float(acc_cuda - acc_ref),
        "nll_cuda": nll_cuda,
        "nll_ref": nll_ref,
        "nan_inf_count": int(cuda_out["nan_inf_count"]),
        "min_eig_lambda": float(cuda_out["min_eig_lambda"]),
        "o1_state_bytes": int(cuda_out["o1_state_bytes"]),
        "o1_state_bytes_ref": int(ref_out["o1_state_bytes"]),
    }


def _run_unit_checks(models_by_arm: dict[str, Any], dev: torch.device) -> dict[str, Any]:
    """Run Cholesky 8x8 and Monoid+Jacobian unit tests vs torch reference for I1 and I4."""
    gen = torch.Generator(device=dev).manual_seed(209)
    n = 32
    x_r = torch.randn((n, 8, 8), device=dev, generator=gen)
    a_mat = torch.bmm(x_r, x_r.transpose(-1, -2)) + 0.2 * torch.eye(8, device=dev)
    b_vec = torch.randn((n, 8), device=dev, generator=gen)
    inv_cu, sol_cu = unit_test_chol8(a_mat, b_vec)
    inv_ref = torch.linalg.inv(a_mat)
    sol_ref = torch.linalg.solve(a_mat, b_vec.unsqueeze(-1)).squeeze(-1)

    res: dict[str, Any] = {
        "chol8": {
            "inv_max_diff": float((inv_cu - inv_ref).abs().max().item()),
            "sol_max_diff": float((sol_cu - sol_ref).abs().max().item()),
        }
    }
    v0 = torch.randn((n, 32), device=dev, generator=gen)
    m_v = torch.randn((n, 8), device=dev, generator=gen)
    u_d = torch.randn((n, 1, 32), device=dev, generator=gen)
    for arm in CUDA_BENCH_ARMS_1_18:
        mdl = models_by_arm[arm]
        sf = mdl.step_features(u_d)
        al = sf["alpha"][:, 0]
        eg = sf["erase_g"][:, 0]
        pa = sf["p_anc"][:, 0]
        ccb = sf["c_cb"][:, 0] if "c_cb" in sf else None
        pcb = sf["p_cb"][:, 0] if "p_cb" in sf else None
        phi = sf["phi"][:, 0] if "phi" in sf else None
        psi = sf["psi"][:, 0] if "psi" in sf else None
        el = sf["erase_logit"][:, 0] if "erase_logit" in sf else None
        use_rms = bool(getattr(mdl, "use_rms_transport", getattr(mdl, "use_uncollapsed_octants", False)))
        v_cu, j_cu = unit_test_monoid(
            mdl, v0, m_v, al, eg, pa, ccb, pcb,
            phi=phi, psi=psi, erase_logit=el, use_rms_transport=use_rms,
        )
        if getattr(mdl, "use_bilinear_coupling", False):
            v_ref, j_ref = mdl.apply_monoid_and_jacobian(
                v0, al, eg, pa, m_v, sf["gens"],
                c_cb=ccb, p_cb=pcb, compute_jac=True,
                phi=phi, psi=psi, erase_logit=el,
            )
        else:
            v_ref, j_ref = mdl.apply_monoid_and_jacobian(
                v0, al, eg, pa, m_v, sf["gens"],
                c_cb=ccb, p_cb=pcb, compute_jac=True,
            )
        res[arm] = {
            "v_max_diff": float((v_cu - v_ref).abs().max().item()),
            "j_max_diff": float((j_cu - j_ref).abs().max().item()),
        }
    return res


def run_cuda_bench_seed_1_18(
    seed: int,
    repeat: bool = False,
    gates: dict[str, Any] | None = None,
    device_str: str = "cuda:0",
) -> dict[str, Any]:
    """Run Stage 1.18:3 CUDA parity, O(1) invariance, causality, VRAM & T=512/2048/4096 crossover."""
    from imm_v1_11_1_stress.run_stress import _slice_metrics_for_suite
    from imm_v1_18_core.pool_jobs import gate_sha256, load_gates

    if gates is None:
        gates = load_gates()

    enforce_strict_fp32()
    configure_determinism(seed)
    enforce_strict_fp32()
    dev = set_device(device_str)
    assert dev.type == "cuda", f"CUDA benchmark requires CUDA device, got {dev}"
    torch.cuda.reset_peak_memory_stats(dev)

    t0_wall = time.perf_counter()
    models_by_arm, qout_by_arm, build_info = load_or_build_v118_models(seed, repeat, gates, dev)
    dn_model, tf_model, v114_ckpt_path = _load_seq_rivals(seed, repeat, gates, dev)
    suite = build_stress_suite(seed)
    test_in = {sk: prepare_stress_inputs(suite[sk]["test"], dev) for sk in ("S1", "S2", "S3", "S4")}

    # 1. Unit tests & O(1) state-byte invariance across T = (1, 12, 48, 512, 2048, 4096)
    monoid_unit = _run_unit_checks(models_by_arm, dev)
    o1_byte_audit: dict[str, Any] = {}
    for arm in CUDA_BENCH_ARMS_1_18:
        sizes: dict[str, int] = {}
        for t_len in (1, 12, 48, 512, 2048, 4096):
            x_b = torch.randint(10, 50, (1, t_len, 16), device=dev)
            rm_b = torch.zeros((1, t_len), dtype=torch.bool, device=dev)
            out_b = run_o1_cabinet_cuda(
                models_by_arm[arm], x_b, rm_b, qout_by_arm[arm], arm, gates=gates, check_spd_steps=False
            )
            sizes[f"T{t_len}"] = int(out_b["o1_state_bytes"])
        bdiff = max(sizes.values()) - min(sizes.values())
        assert bdiff == 0, f"{arm} CUDA kernel non-O(1) bytes: {sizes}"
        o1_byte_audit[arm] = {"sizes": sizes, "byte_diff": int(bdiff)}

    # 2. Causality (future_peek_max) & bitwise repeat determinism (repeat_gap)
    future_peek_max = 0.0
    repeat_gap = 0.0
    for arm in CUDA_BENCH_ARMS_1_18:
        m = models_by_arm[arm]
        qo = qout_by_arm[arm]
        for sk, tp in (("S1", 10), ("S2", 6)):
            x0, rm0 = test_in[sk]["stream_tokens"][:8], test_in[sk]["reset_mask"][:8]
            xp = x0.clone()
            xp[:, tp, :] = 1
            l_ref = np.asarray(run_o1_cabinet_cuda(m, x0, rm0, qo, arm, gates=gates, check_spd_steps=False)["logits"])
            l_prt = np.asarray(run_o1_cabinet_cuda(m, xp, rm0, qo, arm, gates=gates, check_spd_steps=False)["logits"])
            l_rep = np.asarray(run_o1_cabinet_cuda(m, x0, rm0, qo, arm, gates=gates, check_spd_steps=False)["logits"])
            future_peek_max = max(future_peek_max, float(np.max(np.abs(l_ref[:, :tp] - l_prt[:, :tp]))))
            repeat_gap = max(repeat_gap, float(np.max(np.abs(l_ref - l_rep))))

    # 3. S1..S4 Parity + Speed + VRAM Audit (I1 & I4 CUDA vs Eager + GDN + CausalTF-RoPE-Fair)
    s_parity: dict[str, dict[str, Any]] = {arm: {} for arm in CUDA_BENCH_ARMS_1_18}
    s_timing: dict[str, dict[str, Any]] = {}
    s_composites: dict[str, dict[str, float]] = {}

    for arm in CUDA_BENCH_ARMS_1_18:
        m = models_by_arm[arm]
        qo = qout_by_arm[arm]
        cuda_lgs: dict[str, np.ndarray] = {}
        ref_lgs: dict[str, np.ndarray] = {}
        eager_rows: dict[str, dict[str, Any]] = {}
        cuda_rows: dict[str, dict[str, Any]] = {}
        for sk in ("S1", "S2", "S3", "S4"):
            sp = suite[sk]["test"]
            inp = test_in[sk]
            tok, rm = inp["stream_tokens"], inp["reset_mask"]
            ref_out = run_o1_cabinet_1_18(m, tok, rm, qo, arm, gates, check_spd_steps=True)
            cuda_out = run_o1_cabinet_cuda(m, tok, rm, qo, arm, gates=gates, check_spd_steps=True)
            cmp_res = _compare_logits(cuda_out, ref_out, sp.targets, sp.eval_mask)

            c_tm = _bench_cuda_fn(
                lambda m_=m, tok_=tok, rm_=rm, qo_=qo, arm_=arm: run_o1_cabinet_cuda(
                    m_, tok_, rm_, qo_, arm_, gates=gates, check_spd_steps=False
                ),
                dev,
                warmup=2,
                reps=5,
            )
            e_tm = _bench_cuda_fn(
                lambda m_=m, tok_=tok, rm_=rm, qo_=qo, arm_=arm: run_o1_cabinet_1_18(
                    m_, tok_, rm_, qo_, arm_, gates, check_spd_steps=False
                ),
                dev,
                warmup=1,
                reps=2,
            )
            cmp_res["cuda_min_ms"] = c_tm["min_ms"]
            cmp_res["eager_min_ms"] = e_tm["min_ms"]
            cmp_res["speedup_vs_eager"] = float(e_tm["min_ms"] / max(c_tm["min_ms"], 1e-6))
            s_parity[arm][sk] = cmp_res
            cuda_rows[sk] = c_tm
            eager_rows[sk] = e_tm
            cuda_lgs[sk] = np.asarray(cuda_out["logits"], dtype=np.float64)
            ref_lgs[sk] = np.asarray(ref_out["logits"], dtype=np.float64)

        c_sl = _slice_metrics_for_suite(suite, cuda_lgs)
        r_sl = _slice_metrics_for_suite(suite, ref_lgs)
        s_composites[arm] = {
            "cuda_test_composite": float(_composite_score(c_sl)),
            "ref_test_composite": float(_composite_score(r_sl)),
            "diff": float(_composite_score(c_sl) - _composite_score(r_sl)),
        }
        s_timing[f"{arm}_cuda"] = {
            "by_split_ms": {sk: cuda_rows[sk]["min_ms"] for sk in ("S1", "S2", "S3", "S4")},
            "by_split_vram_mib": {sk: cuda_rows[sk]["peak_vram_mib"] for sk in ("S1", "S2", "S3", "S4")},
            "total_s1_s4_ms": float(sum(cuda_rows[sk]["min_ms"] for sk in ("S1", "S2", "S3", "S4"))),
            "peak_vram_mib": float(max(cuda_rows[sk]["peak_vram_mib"] for sk in ("S1", "S2", "S3", "S4"))),
        }
        s_timing[f"{arm}_eager"] = {
            "by_split_ms": {sk: eager_rows[sk]["min_ms"] for sk in ("S1", "S2", "S3", "S4")},
            "by_split_vram_mib": {sk: eager_rows[sk]["peak_vram_mib"] for sk in ("S1", "S2", "S3", "S4")},
            "total_s1_s4_ms": float(sum(eager_rows[sk]["min_ms"] for sk in ("S1", "S2", "S3", "S4"))),
            "peak_vram_mib": float(max(eager_rows[sk]["peak_vram_mib"] for sk in ("S1", "S2", "S3", "S4"))),
        }

    for lbl, rmod in (("CausalTF-RoPE-Fair", tf_model), ("GatedDeltaNet-Fair", dn_model)):
        r_ms: dict[str, float] = {}
        r_vram: dict[str, float] = {}
        with torch.no_grad():
            for sk in ("S1", "S2", "S3", "S4"):
                tok, rm = test_in[sk]["stream_tokens"], test_in[sk]["reset_mask"]
                tm = _bench_cuda_fn(lambda rm_=rm, tok_=tok, m_=rmod: m_.forward_stream(tok_, rm_), dev, warmup=2, reps=5)
                r_ms[sk] = tm["min_ms"]
                r_vram[sk] = tm["peak_vram_mib"]
        s_timing[lbl] = {
            "by_split_ms": r_ms,
            "by_split_vram_mib": r_vram,
            "total_s1_s4_ms": float(sum(r_ms.values())),
            "peak_vram_mib": float(max(r_vram.values())),
        }

    # 4. Long-Horizon 2A Parity + Warmed Speed & Peak VRAM (T = 512, 2048, 4096, n_2a = 24)
    rng_2a = np.random.default_rng(int(seed) * 1000003 + 11803)
    n_2a = int(gates.get("n_2a", 24))
    horizon_2a: dict[str, Any] = {}
    t_lengths = (512, 2048, int(gates.get("t_cuda_crossover", 4096)))

    for t_len in t_lengths:
        sp2 = _build_2a_split(t_len, n_2a, rng_2a)
        inp2 = prepare_stress_inputs(sp2, dev)
        tok2, rm2 = inp2["stream_tokens"], inp2["reset_mask"]
        fq_m = np.zeros_like(sp2.eval_mask)
        fq_m[:, (3 * t_len) // 4 :] = True

        arm_rows: dict[str, Any] = {}
        speed_rows: dict[str, Any] = {}
        for arm in CUDA_BENCH_ARMS_1_18:
            m = models_by_arm[arm]
            qo = qout_by_arm[arm]
            ref_2 = run_o1_cabinet_1_18(m, tok2, rm2, qo, arm, gates, check_spd_steps=True)
            cuda_2 = run_o1_cabinet_cuda(m, tok2, rm2, qo, arm, gates=gates, check_spd_steps=True)
            cmp_2 = _compare_logits(cuda_2, ref_2, sp2.targets, sp2.eval_mask)

            c_fq = float(nll_acc_from_logits(np.asarray(cuda_2["logits"], dtype=np.float64), sp2.targets, mask=fq_m)["acc"])
            r_fq = float(nll_acc_from_logits(np.asarray(ref_2["logits"], dtype=np.float64), sp2.targets, mask=fq_m)["acc"])
            cmp_2["final_quarter_acc_cuda"] = c_fq
            cmp_2["final_quarter_acc_ref"] = r_fq

            cuda_2_rep = run_o1_cabinet_cuda(m, tok2, rm2, qo, arm, gates=gates, check_spd_steps=False)
            rep_diff_2 = float(
                np.max(np.abs(np.asarray(cuda_2["logits"], dtype=np.float64) - np.asarray(cuda_2_rep["logits"], dtype=np.float64)))
            )
            repeat_gap = max(repeat_gap, rep_diff_2)

            c_tm2 = _bench_cuda_fn(
                lambda m_=m, tok_=tok2, rm_=rm2, qo_=qo, arm_=arm: run_o1_cabinet_cuda(
                    m_, tok_, rm_, qo_, arm_, gates=gates, check_spd_steps=False
                ),
                dev,
                warmup=2,
                reps=5,
            )
            e_tm2 = _bench_cuda_fn(
                lambda m_=m, tok_=tok2, rm_=rm2, qo_=qo, arm_=arm: run_o1_cabinet_1_18(
                    m_, tok_, rm_, qo_, arm_, gates, check_spd_steps=False
                ),
                dev,
                warmup=0 if t_len >= 2048 else 1,
                reps=1,
            )
            arm_rows[arm] = cmp_2
            speed_rows[f"{arm}_cuda"] = {
                **c_tm2,
                "ms_per_step": float(c_tm2["min_ms"] / t_len),
                "speedup_vs_eager": float(e_tm2["min_ms"] / max(c_tm2["min_ms"], 1e-6)),
            }
            speed_rows[f"{arm}_eager"] = {
                **e_tm2,
                "ms_per_step": float(e_tm2["min_ms"] / t_len),
            }

        ctf_tm2 = _bench_cuda_fn(
            lambda tok_=tok2, rm_=rm2: _chunked_seq_forward(tf_model, tok_, rm_, chunk_b=8),
            dev,
            warmup=2,
            reps=5,
            catch_oom=True,
        )
        gdn_tm2 = _bench_cuda_fn(
            lambda tok_=tok2, rm_=rm2: _chunked_seq_forward(dn_model, tok_, rm_, chunk_b=8),
            dev,
            warmup=2,
            reps=5,
            catch_oom=True,
        )
        if not ctf_tm2.get("oom", False):
            ctf_tm2["ms_per_step"] = float(ctf_tm2["min_ms"] / t_len)
        if not gdn_tm2.get("oom", False):
            gdn_tm2["ms_per_step"] = float(gdn_tm2["min_ms"] / t_len)
        speed_rows["CausalTF-RoPE-Fair"] = ctf_tm2
        speed_rows["GatedDeltaNet-Fair"] = gdn_tm2

        for arm in CUDA_BENCH_ARMS_1_18:
            c_ms = speed_rows[f"{arm}_cuda"]["min_ms"]
            if not gdn_tm2.get("oom", False):
                speed_rows[f"{arm}_cuda"]["speedup_vs_gdn"] = float(gdn_tm2["min_ms"] / max(c_ms, 1e-6))
            if not ctf_tm2.get("oom", False):
                speed_rows[f"{arm}_cuda"]["ratio_vs_ctf"] = float(c_ms / max(ctf_tm2["min_ms"], 1e-6))
                speed_rows[f"{arm}_cuda"]["vram_ratio_vs_ctf"] = float(
                    speed_rows[f"{arm}_cuda"]["peak_vram_mib"] / max(ctf_tm2["peak_vram_mib"], 1e-6)
                )

        horizon_2a[f"T{t_len}"] = {"parity": arm_rows, "speed": speed_rows}

    # 5. Aggregate hard parity & safety checks
    all_cmp = [s_parity[arm][sk] for arm in CUDA_BENCH_ARMS_1_18 for sk in ("S1", "S2", "S3", "S4")] + [
        horizon_2a[f"T{t_len}"]["parity"][arm] for t_len in t_lengths for arm in CUDA_BENCH_ARMS_1_18
    ]
    amm_eval_total = sum(int(r["argmax_mismatch_eval"]) for r in all_cmp)
    amm_all_total = sum(int(r["argmax_mismatch_all"]) for r in all_cmp)
    max_mean_diff = max(float(r["mean_logit_diff"]) for r in all_cmp)
    max_logit_diff = max(float(r["max_logit_diff"]) for r in all_cmp)
    min_acc_diff = min(float(r["acc_diff"]) for r in all_cmp)
    nan_inf_total = sum(int(r["nan_inf_count"]) for r in all_cmp)
    min_eig_all = min(float(r["min_eig_lambda"]) for r in all_cmp)

    if int(seed) == int(gates["smoke_seed"]):
        assert amm_eval_total == 0, f"argmax_mismatch_eval={amm_eval_total}"
        assert min_acc_diff >= -1e-9, f"acc_cuda < acc_ref on smoke seed: min_acc_diff={min_acc_diff}"
    else:
        assert min_acc_diff >= -5e-4, f"acc_cuda < acc_ref beyond tie threshold: min_acc_diff={min_acc_diff}"
    assert max_mean_diff <= 1e-4, f"max_mean_logit_diff={max_mean_diff}"
    assert repeat_gap == 0.0, f"repeat_gap={repeat_gap}"
    assert future_peek_max == 0.0, f"future_peek_max={future_peek_max}"
    assert nan_inf_total == 0 and min_eig_all > 0.0, f"nan={nan_inf_total} eig={min_eig_all}"

    peak_vram = float(torch.cuda.max_memory_allocated(dev) / (1024.0 ** 2))
    return {
        "stage": gates["stage"],
        "seed": int(seed),
        "repeat": bool(repeat),
        "phase": "cuda",
        "gate_hash": gate_sha256(),
        "v112_ckpt_path": build_info["v112_ckpt_path"],
        "v117_ckpt_path": build_info["v117_ckpt_path"],
        "v118_ckpt_path": build_info["v118_ckpt_path"],
        "v114_ckpt_path": v114_ckpt_path,
        "compute": device_report(),
        "public_beat_claim": False,
        "is_general_model": False,
        "peak_vram_mib": round(peak_vram, 2),
        "wall_clock_s": float(time.perf_counter() - t0_wall),
        "monoid_unit_tests": monoid_unit,
        "o1_byte_audits": o1_byte_audit,
        "future_peek_max": float(future_peek_max),
        "repeat_gap": float(repeat_gap),
        "s1_s4_parity": s_parity,
        "s1_s4_composites": s_composites,
        "s1_s4_timing": s_timing,
        "horizon_2a": horizon_2a,
        "gates_summary": {
            "argmax_mismatch_eval_total": int(amm_eval_total),
            "argmax_mismatch_all_total": int(amm_all_total),
            "max_mean_logit_diff": float(max_mean_diff),
            "max_logit_diff": float(max_logit_diff),
            "min_acc_diff_cuda_minus_ref": float(min_acc_diff),
            "strict_zero_acc_drop": bool(min_acc_diff >= -1e-9),
            "nan_inf_count_total": int(nan_inf_total),
            "min_eig_lambda_min": float(min_eig_all),
            "repeat_gap_cuda_deterministic": float(repeat_gap),
            "repeat_gap_exact_zero": repeat_gap == 0.0,
            "future_peek_exact_zero": future_peek_max == 0.0,
            "o1_bytes_invariant": all(v["byte_diff"] == 0 for v in o1_byte_audit.values()),
            "all_parity_gates_pass": True,
        },
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Stage 1.18:3 CUDA Kernel Smoke & Benchmark")
    p.add_argument("--seed", type=int, default=209)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--smoke", action="store_true", help="Run smoke seed=209 via pool_jobs.run_smoke('cuda')")
    args = p.parse_args()

    from imm_v1_18_core.pool_jobs import load_gates, run_smoke

    if args.smoke:
        out = run_smoke(phase="cuda", device=args.device)
        r = out["cuda"]
    else:
        r = run_cuda_bench_seed_1_18(seed=args.seed, repeat=False, gates=load_gates(), device_str=args.device)
    gs = r["gates_summary"]
    t_max = f"T{max(int(k[1:]) for k in r['horizon_2a'])}"
    tmax_sp = r["horizon_2a"][t_max]["speed"]
    ctf_s = "OOM" if tmax_sp["CausalTF-RoPE-Fair"].get("oom", False) else f"{tmax_sp['CausalTF-RoPE-Fair']['min_ms']:.2f}ms"
    gdn_s = "OOM" if tmax_sp["GatedDeltaNet-Fair"].get("oom", False) else f"{tmax_sp['GatedDeltaNet-Fair']['min_ms']:.2f}ms"
    print(
        f"[1.18:3 CUDA seed={r['seed']}] wall={r['wall_clock_s']:.1f}s amm_eval={gs['argmax_mismatch_eval_total']} "
        f"amm_all={gs['argmax_mismatch_all_total']} max_mean={gs['max_mean_logit_diff']:.2e} "
        f"repeat_gap={r['repeat_gap']:.1e} future_peek={r['future_peek_max']:.1e} "
        f"{t_max}(I1={tmax_sp['I1_cuda']['min_ms']:.2f}ms/{tmax_sp['I1_cuda']['peak_vram_mib']:.1f}MiB, "
        f"I4={tmax_sp['I4_cuda']['min_ms']:.2f}ms/{tmax_sp['I4_cuda']['peak_vram_mib']:.1f}MiB, "
        f"CTF={ctf_s}, GDN={gdn_s})"
    )


if __name__ == "__main__":
    main()
