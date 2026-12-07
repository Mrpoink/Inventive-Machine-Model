"""Stage 1.20:2 Backward-CUDA Throughput, Peak VRAM, Checkpoint Stride Scaling & S1..S4 Training Equivalence."""

from __future__ import annotations

import os

for _env_k in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ.setdefault(_env_k, "1")
os.environ.setdefault("PYTHONHASHSEED", "0")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from imm_v1_11_1_stress.stats_utils import configure_determinism, device_report, set_device
from imm_v1_11_1_stress.worlds_stress import VOCAB_SIZE as STRESS_VOCAB_SIZE
from imm_v1_11_1_stress.worlds_stress import build_stress_suite, prepare_stress_inputs
from imm_v1_19_ext.datasets_1_19 import BLOCK_SIZE
from imm_v1_20_bwd.models_1_20 import (
    IMMCabinetAutogradExt,
    build_model_1_20,
    enforce_strict_fp32,
)

enforce_strict_fp32()

_SWEEP_CONFIGS: tuple[tuple[int, int], ...] = (
    (64, 8),
    (512, 8),
    (2048, 4),
    (4096, 2),
)


def _measure_model_step(
    arm_label: str,
    model_key: str,
    eager_reference: bool,
    t_blk: int,
    batch_size: int,
    gates: dict[str, Any],
    dev: torch.device,
) -> dict[str, Any]:
    """Measure warmed fwd_ms, bwd_ms, step_ms, and peak_vram_mib for one (arm, T_blk, B) config."""
    enforce_strict_fp32()
    configure_determinism(209 + t_blk)
    model = build_model_1_20(model_key, gates, dev, task="babilong")
    model.train()
    x = torch.randint(4, 500, (batch_size, t_blk * BLOCK_SIZE), device=dev, dtype=torch.long)
    y = torch.randint(0, 6, (batch_size,), device=dev, dtype=torch.long)
    is_imm = isinstance(model, IMMCabinetAutogradExt)

    def _run_once() -> tuple[float, float, float, float]:
        model.zero_grad(set_to_none=True)
        torch.cuda.synchronize(dev)
        torch.cuda.reset_peak_memory_stats(dev)
        t0 = time.perf_counter()
        if is_imm:
            logits = model.forward_babilong(x, eager_reference=eager_reference)
            loss = F.cross_entropy(logits, y) + float(gates.get("aux_mse_weight", 0.3)) * model._last_aux_mse
        else:
            logits = model.forward_babilong(x)
            loss = F.cross_entropy(logits, y)
        torch.cuda.synchronize(dev)
        t1 = time.perf_counter()
        loss.backward()
        torch.cuda.synchronize(dev)
        t2 = time.perf_counter()
        vram = float(torch.cuda.max_memory_allocated(dev) / (1024.0 ** 2))
        return (t1 - t0) * 1000.0, (t2 - t1) * 1000.0, (t2 - t0) * 1000.0, vram

    try:
        if eager_reference and t_blk >= 512:
            # T=64 already warmed CUDA/cuBLAS; run 1 clean timed iter at T>=512 so eager doesn't double-hang.
            reps = 1
        else:
            _, _, warm_ms, _ = _run_once()
            if eager_reference:
                reps = 1 if warm_ms > 5000.0 else 3
            else:
                reps = 5

        fwds, bwds, steps = [], [], []
        peak_mib = 0.0
        for _ in range(reps):
            fm, bm, sm, vm = _run_once()
            fwds.append(fm)
            bwds.append(bm)
            steps.append(sm)
            peak_mib = max(peak_mib, vm)

        out = {
            "oom": False,
            "arm": arm_label,
            "t_blk": int(t_blk),
            "t_tok": int(t_blk * BLOCK_SIZE),
            "batch_size": int(batch_size),
            "reps": int(reps),
            "fwd_ms": round(float(np.mean(fwds)), 3),
            "bwd_ms": round(float(np.mean(bwds)), 3),
            "step_ms": round(float(np.mean(steps)), 3),
            "min_ms": round(float(np.min(steps)), 3),
            "peak_vram_mib": round(peak_mib, 2),
        }
    except torch.cuda.OutOfMemoryError:
        torch.cuda.synchronize(dev)
        peak_mib = round(float(torch.cuda.max_memory_allocated(dev) / (1024.0 ** 2)), 2)
        out = {
            "oom": True,
            "arm": arm_label,
            "t_blk": int(t_blk),
            "t_tok": int(t_blk * BLOCK_SIZE),
            "batch_size": int(batch_size),
            "peak_vram_mib": peak_mib,
        }
    finally:
        del model, x, y
        torch.cuda.empty_cache()
    return out


def _bench_stride_scaling(gates: dict[str, Any], dev: torch.device) -> dict[str, Any]:
    """Verify C in {8, 16, 32} exact parity and monotonic VRAM drop at B=16, T=512."""
    enforce_strict_fp32()
    configure_determinism(20901)
    b, t_blk = 16, 512
    model = build_model_1_20("IMM-BilinearZeroScaffold", gates, dev, task="babilong")
    model.train()
    x = torch.randint(4, 500, (b, t_blk * BLOCK_SIZE), device=dev, dtype=torch.long)
    y = torch.randint(0, 6, (b,), device=dev, dtype=torch.long)
    params = [p for p in model.parameters() if p.requires_grad]

    outs: dict[int, torch.Tensor] = {}
    grads: dict[int, tuple[torch.Tensor | None, ...]] = {}
    stats: dict[int, dict[str, Any]] = {}

    # Warmup once on C=16
    lg_w = model.forward_babilong(x, eager_reference=False, ckpt_stride=16)
    (F.cross_entropy(lg_w, y) + 0.3 * model._last_aux_mse).backward()
    model.zero_grad(set_to_none=True)
    del lg_w

    for c_st in (8, 16, 32):
        torch.cuda.synchronize(dev)
        torch.cuda.reset_peak_memory_stats(dev)
        base_alloc = int(torch.cuda.memory_allocated(dev))
        t0 = time.perf_counter()
        lg = model.forward_babilong(x, eager_reference=False, ckpt_stride=c_st)
        loss = F.cross_entropy(lg, y) + 0.3 * model._last_aux_mse
        torch.cuda.synchronize(dev)
        act_bytes = int(torch.cuda.memory_allocated(dev)) - base_alloc
        g_list = torch.autograd.grad(loss, params, allow_unused=True)
        torch.cuda.synchronize(dev)
        step_ms = (time.perf_counter() - t0) * 1000.0
        peak_mib = round(float(torch.cuda.max_memory_allocated(dev) / (1024.0 ** 2)), 2)

        outs[c_st] = lg.detach().clone()
        grads[c_st] = tuple(g.detach().clone() if g is not None else None for g in g_list)
        stats[c_st] = {
            "ckpt_stride": int(c_st),
            "act_bytes": int(act_bytes),
            "act_mib": round(act_bytes / (1024.0 ** 2), 3),
            "peak_vram_mib": peak_mib,
            "step_ms": round(step_ms, 3),
        }
        del lg, loss, g_list
        torch.cuda.empty_cache()

    cmp: dict[str, dict[str, float]] = {}
    for c_st in (8, 32):
        fwd_diff = float((outs[16] - outs[c_st]).abs().max().item())
        bwd_abs_diff = max(
            float((a - b_g).abs().max().item())
            for a, b_g in zip(grads[16], grads[c_st])
            if a is not None and b_g is not None
        )
        bwd_rel_diff = max(
            float((a.double() - b_g.double()).norm().item() / max(a.double().norm().item(), 1e-4))
            for a, b_g in zip(grads[16], grads[c_st])
            if a is not None and b_g is not None
        )
        bwd_min_cos = min(
            float(F.cosine_similarity(a.double().reshape(1, -1), b_g.double().reshape(1, -1), dim=-1).item())
            for a, b_g in zip(grads[16], grads[c_st])
            if a is not None and b_g is not None and a.double().norm().item() > 1e-5
        )
        assert fwd_diff == 0.0, f"Stride C={c_st} fwd_diff={fwd_diff} != 0.0"
        assert bwd_abs_diff <= 1e-5 and bwd_rel_diff <= 1e-3 and bwd_min_cos >= 0.99999, (
            f"Stride C={c_st} bwd_abs={bwd_abs_diff} bwd_rel={bwd_rel_diff} cos={bwd_min_cos}"
        )
        cmp[f"C{c_st}_vs_C16"] = {
            "fwd_max_diff": fwd_diff,
            "bwd_max_abs_diff": bwd_abs_diff,
            "bwd_max_rel_diff": bwd_rel_diff,
            "bwd_min_cos": bwd_min_cos,
        }

    assert stats[8]["act_bytes"] > stats[16]["act_bytes"] > stats[32]["act_bytes"], (
        f"Expected monotonic act_bytes drop C8>C16>C32, got {stats}"
    )
    del model, x, y
    torch.cuda.empty_cache()
    return {
        "batch_size": b,
        "t_blk": t_blk,
        "by_stride": {str(k): v for k, v in stats.items()},
        "parity": cmp,
        "monotonic_act_vram_drop": True,
    }


def _bench_s1_s4_training_equivalence(gates: dict[str, Any], dev: torch.device, n_steps: int = 100) -> dict[str, Any]:
    """Train IMM-I3 / BilinearZeroScaffold 100 steps on S1..S4 from identical init & batches (CUDA vs Eager)."""
    enforce_strict_fp32()
    configure_determinism(20902)
    suite = build_stress_suite(209)
    worlds = ("S1", "S2", "S3", "S4")
    train_in = {sk: prepare_stress_inputs(suite[sk]["train"], dev) for sk in worlds}
    test_in = {sk: prepare_stress_inputs(suite[sk]["test"], dev) for sk in worlds}

    def _make_s1s4_model() -> IMMCabinetAutogradExt:
        return IMMCabinetAutogradExt(
            vocab_size=STRESS_VOCAB_SIZE,
            ff_stem=int(gates.get("ff_stem", 128)),
            n_trunk_layers=int(gates.get("n_trunk_layers", 3)),
            ff_trunk=int(gates.get("ff_trunk_bilinear", 360)),
            ff_head=int(gates.get("ff_head", 128)),
            ff_kv=int(gates.get("ff_kv", 64)),
            block_size=16,
            use_clause_stem=True,
            use_u1_sinks=True,
            use_mid_xattn=True,
            use_vec_riccati=True,
            use_bilinear_coupling=True,
            use_beta=True,
            control_mode=False,
            n_iters=1,
            gamma_prior=float(gates.get("gamma_prior", 0.3)),
            damping=float(gates.get("damping", 0.02)),
            ckpt_stride=int(gates.get("ckpt_stride", 16)),
            task="both",
        ).to(dev)

    mod_cuda = _make_s1s4_model()
    mod_eager = _make_s1s4_model()
    mod_eager.load_state_dict({k: v.clone() for k, v in mod_cuda.state_dict().items()})

    aux_w = float(gates.get("aux_mse_weight", 0.3))
    opt_cuda = torch.optim.SGD(mod_cuda.parameters(), lr=0.01)
    opt_eager = torch.optim.SGD(mod_eager.parameters(), lr=0.01)

    rng = np.random.default_rng(20902)
    bs = 32
    losses_cuda: list[float] = []
    losses_eager: list[float] = []

    mod_cuda.train()
    mod_eager.train()
    t0_cu = time.perf_counter()
    step_batches: list[tuple[str, torch.Tensor, torch.Tensor, torch.Tensor]] = []
    for step in range(n_steps):
        sk = worlds[step % len(worlds)]
        d = train_in[sk]
        n_tot = d["stream_tokens"].shape[0]
        idx_np = rng.choice(n_tot, size=bs, replace=False)
        idx_t = torch.as_tensor(idx_np, device=dev, dtype=torch.long)
        toks = d["stream_tokens"][idx_t]
        ev_m = torch.as_tensor(d["eval_mask"][idx_np], device=dev, dtype=torch.bool)
        tgts = torch.as_tensor(d["targets"][idx_np], device=dev, dtype=torch.long)
        step_batches.append((sk, toks, ev_m, tgts))

    for _, toks, ev_m, tgts in step_batches:
        opt_cuda.zero_grad(set_to_none=True)
        lg = mod_cuda.forward_sequence_steps(toks, eager_reference=False, soft_routing=True)
        loss = F.cross_entropy(lg[ev_m], tgts[ev_m]) + aux_w * mod_cuda._last_aux_mse
        loss.backward()
        torch.nn.utils.clip_grad_norm_(mod_cuda.parameters(), 1.0)
        opt_cuda.step()
        losses_cuda.append(float(loss.item()))
    torch.cuda.synchronize(dev)
    cuda_train_s = float(time.perf_counter() - t0_cu)

    t0_ea = time.perf_counter()
    for _, toks, ev_m, tgts in step_batches:
        opt_eager.zero_grad(set_to_none=True)
        lg = mod_eager.forward_sequence_steps(toks, eager_reference=True, soft_routing=True)
        loss = F.cross_entropy(lg[ev_m], tgts[ev_m]) + aux_w * mod_eager._last_aux_mse
        loss.backward()
        torch.nn.utils.clip_grad_norm_(mod_eager.parameters(), 1.0)
        opt_eager.step()
        losses_eager.append(float(loss.item()))
    torch.cuda.synchronize(dev)
    eager_train_s = float(time.perf_counter() - t0_ea)

    # Parameter cosine similarity & max abs diff
    vec_c = torch.cat([p.detach().double().reshape(-1) for p in mod_cuda.parameters()])
    vec_e = torch.cat([p.detach().double().reshape(-1) for p in mod_eager.parameters()])
    param_cos = float(F.cosine_similarity(vec_c.unsqueeze(0), vec_e.unsqueeze(0), dim=-1).item())
    param_max_diff = float((vec_c - vec_e).abs().max().item())

    # Held-out S1..S4 accuracy
    mod_cuda.eval()
    mod_eager.eval()
    acc_cu: dict[str, float] = {}
    acc_ea: dict[str, float] = {}
    with torch.no_grad():
        for sk in worlds:
            d = test_in[sk]
            ev_m = torch.as_tensor(d["eval_mask"], device=dev, dtype=torch.bool)
            tgts = torch.as_tensor(d["targets"], device=dev, dtype=torch.long)
            lg_c = mod_cuda.forward_sequence_steps(d["stream_tokens"], eager_reference=False, soft_routing=True)
            lg_e = mod_eager.forward_sequence_steps(d["stream_tokens"], eager_reference=True, soft_routing=True)
            acc_cu[sk] = float((lg_c[ev_m].argmax(dim=-1) == tgts[ev_m]).float().mean().item())
            acc_ea[sk] = float((lg_e[ev_m].argmax(dim=-1) == tgts[ev_m]).float().mean().item())
    acc_cu["mean"] = float(np.mean([acc_cu[sk] for sk in worlds]))
    acc_ea["mean"] = float(np.mean([acc_ea[sk] for sk in worlds]))
    max_acc_diff = max(abs(acc_cu[sk] - acc_ea[sk]) for sk in worlds + ("mean",))
    final_loss_diff = abs(losses_cuda[-1] - losses_eager[-1])

    assert final_loss_diff <= 5e-3, f"S1..S4 final loss diff {final_loss_diff} > 5e-3"
    assert param_cos >= 0.9999, f"S1..S4 param cosine {param_cos} < 0.9999"
    assert abs(acc_cu["mean"] - acc_ea["mean"]) <= 5e-3 and max_acc_diff <= 2e-2, (
        f"S1..S4 test acc diff {max_acc_diff} (mean={acc_cu['mean'] - acc_ea['mean']})"
    )

    del mod_cuda, mod_eager, opt_cuda, opt_eager, train_in, test_in
    torch.cuda.empty_cache()
    return {
        "steps": int(n_steps),
        "cuda_train_s": round(cuda_train_s, 3),
        "eager_train_s": round(eager_train_s, 3),
        "train_speedup": round(eager_train_s / max(cuda_train_s, 1e-6), 2),
        "final_loss_cuda": float(losses_cuda[-1]),
        "final_loss_eager": float(losses_eager[-1]),
        "final_loss_abs_diff": float(final_loss_diff),
        "max_step_loss_diff": float(max(abs(a - b) for a, b in zip(losses_cuda, losses_eager))),
        "param_cosine_sim": float(param_cos),
        "param_max_abs_diff": float(param_max_diff),
        "s1_s4_test_acc_cuda": acc_cu,
        "s1_s4_test_acc_eager": acc_ea,
        "max_acc_diff": float(max_acc_diff),
    }


def run_bench_1_20_2(gates: dict[str, Any] | None = None, device_str: str = "cuda:0", gpu_tag: str | None = None) -> dict[str, Any]:
    """Run full 1.20:2 latency/VRAM sweep, stride scaling, and S1..S4 training equivalence."""
    if gates is None:
        gates = json.loads((Path(__file__).resolve().parent / "gates.json").read_text(encoding="utf-8"))
    enforce_strict_fp32()
    configure_determinism(209)
    dev = set_device(device_str)
    assert dev.type == "cuda", f"1.20:2 benchmark requires CUDA, got {dev}"

    dev_rep = device_report()
    gpu_name = str(dev_rep.get("gpu_name", "cuda")).lower()
    if gpu_tag is None:
        gpu_tag = "rtx5070" if "5070" in gpu_name else ("rtx3060" if "3060" in gpu_name else "gpu")

    sweep_arms: list[tuple[str, str, bool]] = [
        ("IMM-I1_cuda", "IMM-I1", False),
        ("IMM-I1_eager", "IMM-I1", True),
        ("IMM-BilinearZeroScaffold_cuda", "IMM-BilinearZeroScaffold", False),
        ("IMM-BilinearZeroScaffold_eager", "IMM-BilinearZeroScaffold", True),
        ("CausalTF-RoPE-Fair", "CausalTF-RoPE-Fair", False),
        ("GatedDeltaNet-Fair", "GatedDeltaNet-Fair", False),
    ]

    print(f"[1.20:2 {gpu_tag}] Stride scaling C in {{8, 16, 32}}...", flush=True)
    stride_scaling = _bench_stride_scaling(gates, dev)

    print(f"[1.20:2 {gpu_tag}] S1..S4 100-step training equivalence...", flush=True)
    s1_s4_equiv = _bench_s1_s4_training_equivalence(gates, dev, n_steps=100)

    sweep_rows: dict[str, dict[str, Any]] = {}
    for t_blk, bs in _SWEEP_CONFIGS:
        t_key = f"T{t_blk}_B{bs}"
        row: dict[str, Any] = {}
        for arm_lbl, mod_key, is_eager in sweep_arms:
            print(f"[1.20:2 {gpu_tag}] {t_key} {arm_lbl}...", flush=True)
            row[arm_lbl] = _measure_model_step(arm_lbl, mod_key, is_eager, t_blk, bs, gates, dev)
        # Summary speedups
        speedups: dict[str, Any] = {}
        for base_nm in ("IMM-I1", "IMM-BilinearZeroScaffold"):
            cu = row[f"{base_nm}_cuda"]
            ea = row[f"{base_nm}_eager"]
            if not cu.get("oom") and not ea.get("oom"):
                speedups[f"{base_nm}_cuda_vs_eager"] = round(float(ea["step_ms"]) / max(float(cu["step_ms"]), 1e-6), 2)
            else:
                speedups[f"{base_nm}_cuda_vs_eager"] = None
        bz_cu = row["IMM-BilinearZeroScaffold_cuda"]
        gdn = row["GatedDeltaNet-Fair"]
        ctf = row["CausalTF-RoPE-Fair"]
        if not bz_cu.get("oom") and not gdn.get("oom"):
            speedups["BilinearZeroScaffold_vs_GDN"] = round(float(gdn["step_ms"]) / max(float(bz_cu["step_ms"]), 1e-6), 2)
        if not bz_cu.get("oom") and not ctf.get("oom"):
            speedups["BilinearZeroScaffold_vs_CausalTF"] = round(float(ctf["step_ms"]) / max(float(bz_cu["step_ms"]), 1e-6), 2)
        row["speedups"] = speedups
        sweep_rows[t_key] = row

    out = {
        "stage": str(gates.get("stage", "v1_20_bwd")),
        "phase": "bench_bwd_1_20_2",
        "gpu_tag": gpu_tag,
        "public_beat_claim": bool(gates.get("public_beat_claim", False)),
        "is_general_model": bool(gates.get("is_general_model", False)),
        "device": dev_rep,
        "sweep": sweep_rows,
        "stride_scaling": stride_scaling,
        "s1_s4_training_equivalence": s1_s4_equiv,
    }

    out_dir = Path(gates.get("public_data_dir", "public/data/v1_20_bwd"))
    if not out_dir.is_absolute():
        out_dir = Path(__file__).resolve().parents[2] / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"bench_bwd_1_20_2_{gpu_tag}.json"
    out_path.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    out["output_path"] = str(out_path)
    return out


def main() -> None:
    p = argparse.ArgumentParser(description="Stage 1.20:2 Backward-CUDA Benchmark Suite")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--gpu-tag", default=None)
    args = p.parse_args()
    res = run_bench_1_20_2(device_str=args.device, gpu_tag=args.gpu_tag)
    print(f"[1.20:2 DONE] saved -> {res['output_path']}")


if __name__ == "__main__":
    main()
