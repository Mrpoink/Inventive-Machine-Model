"""Stage 1.21:1 Core Knockout Runner (J0..J3 on S1..S4, 2C L_silent=1..24, 2A T=32..2048, & RTX 3060 Hardware Bench)."""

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

import hashlib
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from imm_v1_11_1_stress.managers import extract_stress_xray
from imm_v1_11_1_stress.models import CausalTFRoPEFairModel, GatedDeltaNetFairModel, grad_reverse
from imm_v1_11_1_stress.pool_jobs import load_gates as load_v111_gates
from imm_v1_11_1_stress.run_stress import _eval_zero_param_floors, _slice_metrics_for_suite
from imm_v1_11_1_stress.stats_utils import (
    assert_model_parity,
    bayescal_dir_logits,
    configure_determinism,
    device_report,
    fit_temperature_on_val,
    nll_acc_from_logits,
    set_device,
)
from imm_v1_11_1_stress.worlds_stress import TOK_OBS, VOCAB_SIZE, build_stress_suite, prepare_stress_inputs
from imm_v1_12_tournament.tournament import _composite_score, _val_slices_from_outs
from imm_v1_14_native.runner_1_14 import _compute_post_flip_recovery_steps
from imm_v1_15_diagnostics.ceiling_1_15_1 import causal_bayes_s1, causal_bayes_s2, causal_bayes_s3, causal_bayes_s4
from imm_v1_15_diagnostics.horizon_1_15_2 import (
    _build_2a_split,
    _build_2c_split,
    _chunked_seq_forward,
    _zero_param_preds,
)
from imm_v1_15_diagnostics.runner_1_15 import _freeze_eval, _train_zero_param_lps
from imm_v1_21_snap.models_1_21 import (
    ARMS_1_21_CORE,
    IMMCoreSnapModel,
    build_core_model_1_21,
    compute_kappa_ek,
    compute_o1_state_bytes_v121,
    enforce_strict_fp32,
)

enforce_strict_fp32()

GATES_PATH = Path(__file__).resolve().parent / "gates.json"


def _load_gates(gates: dict[str, Any] | None = None) -> dict[str, Any]:
    if gates is not None:
        return gates
    return json.loads(GATES_PATH.read_text(encoding="utf-8"))


def _gate_sha256() -> str:
    return hashlib.sha256(GATES_PATH.read_bytes()).hexdigest()


def _seed_tag(seed: int, repeat: bool = False, blind: bool = False, smoke: bool = False) -> str:
    if smoke:
        return f"{int(seed)}_smoke"
    if repeat:
        return f"{int(seed)}_repeat"
    if blind:
        return f"{int(seed)}_blind"
    return f"{int(seed)}"


def _largest(vals: Any) -> float:
    return float(np.amax(np.asarray(list(vals), dtype=np.float64)))


def _smallest(vals: Any) -> float:
    return float(np.amin(np.asarray(list(vals), dtype=np.float64)))


def _largest_int(vals: Any) -> int:
    return int(np.amax(np.asarray(list(vals), dtype=np.int64)))


def _smallest_int(vals: Any) -> int:
    return int(np.amin(np.asarray(list(vals), dtype=np.int64)))


def _load_optional_seq_rivals(
    seed: int,
    repeat: bool,
    gates: dict[str, Any],
    dev: torch.device,
) -> tuple[torch.nn.Module, torch.nn.Module, str] | None:
    ckpt_name = f"seed_{int(seed)}_repeat.pt" if repeat else f"seed_{int(seed)}.pt"
    v114_dir = gates.get("v114_ckpt_dir")
    if not v114_dir:
        return None
    v114_ckpt_path = Path(v114_dir) / ckpt_name
    if not v114_ckpt_path.exists():
        return None

    v111_gates = load_v111_gates()
    ck14 = torch.load(v114_ckpt_path, map_location="cpu", weights_only=False)

    def _sd(obj: Any) -> dict[str, Any]:
        return obj["state_dict"] if isinstance(obj, dict) and "state_dict" in obj else obj

    dn_model = GatedDeltaNetFairModel(VOCAB_SIZE, int(v111_gates["ff_trunk_seq"]), int(v111_gates["ff_dn"])).to(dev)
    dn_model.load_state_dict(_sd(ck14["GatedDeltaNet-Fair"]))
    _freeze_eval(dn_model)

    tf_model = CausalTFRoPEFairModel(VOCAB_SIZE, int(v111_gates["ff_trunk_seq"]), int(v111_gates["ff_tf"])).to(dev)
    tf_model.load_state_dict(_sd(ck14["CausalTF-RoPE-Fair"]))
    _freeze_eval(tf_model)

    band = tuple(gates["core_param_band_non_emb"])
    for lbl, rmod in (("GatedDeltaNet-Fair", dn_model), ("CausalTF-RoPE-Fair", tf_model)):
        assert_model_parity(rmod, lbl, band, int(gates["min_d_ff"]), int(gates["min_d_ff_kv"]))
    return dn_model, tf_model, str(v114_ckpt_path)


def _train_core_arm(
    model: IMMCoreSnapModel,
    arm_name: str,
    suite: dict[str, dict[str, Any]],
    seed: int,
    seed_offset: int,
    gates: dict[str, Any],
    dev: torch.device,
) -> dict[str, Any]:
    """Train one 1.21:1 core arm (J0..J3) on S1..S4 with matched pipeline & persistent CUDA kernel."""
    enforce_strict_fp32()
    configure_determinism(int(seed) + int(seed_offset))
    enforce_strict_fp32()
    model = model.to(dev)
    assert_model_parity(
        model,
        arm_name,
        tuple(gates["core_param_band_non_emb"]),
        int(gates["min_d_ff"]),
        int(gates["min_d_ff_kv"]),
    )

    tr_data = {}
    for sk in ("S1", "S2", "S3", "S4"):
        sp = suite[sk]["train"]
        inp = prepare_stress_inputs(sp, dev)
        has_obs = torch.tensor((sp.stream_tokens == TOK_OBS).any(axis=-1), dtype=torch.bool, device=dev)
        tr_data[sk] = {
            "x": inp["stream_tokens"],
            "rm": inp["reset_mask"],
            "y": torch.tensor(sp.targets, dtype=torch.long, device=dev),
            "s": torch.tensor(sp.states, dtype=torch.long, device=dev),
            "a": torch.tensor(sp.actions, dtype=torch.long, device=dev),
            "vm": torch.tensor(sp.valid_mask, dtype=torch.bool, device=dev),
            "em": torch.tensor(sp.eval_mask, dtype=torch.bool, device=dev),
            "has_obs": has_obs,
        }

    epochs = int(gates.get("core_epochs", 18))
    batch_size = int(gates.get("core_batch_size", 128))
    aux_w = float(gates.get("aux_mse_weight", 0.3))
    beta_w = float(gates.get("core_beta_sparsity_weight", gates.get("beta_sparsity_weight", 0.005)))
    wd = float(gates.get("core_weight_decay", 0.001))

    decay_params, nodecay_params = [], []
    for pname, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if any(k in pname for k in ("bias", "ln", "theta_q", "gamma_attn", "eta_crys", "b_beta")):
            nodecay_params.append(p)
        else:
            decay_params.append(p)
    opt = torch.optim.AdamW(
        [{"params": decay_params, "weight_decay": wd}, {"params": nodecay_params, "weight_decay": 0.0}],
        lr=float(gates.get("core_lr", 0.003)),
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=epochs, eta_min=float(gates.get("core_lr_min", 0.0003))
    )
    gen = torch.Generator(device="cpu").manual_seed(int(seed) + int(seed_offset))

    t0 = time.perf_counter()
    loss_first, loss_last = 0.0, 0.0
    grad_seen: dict[str, float] = {
        "theta_q_min": 0.0,
        "eta_crys_min": 0.0,
        "b_beta": 0.0,
        "w_beta": 0.0,
        "phi": 0.0,
        "psi": 0.0,
    }
    model.train()

    for ep in range(epochs):
        ep_loss, nb = 0.0, 0
        for sk in ("S1", "S2", "S3", "S4"):
            d = tr_data[sk]
            n = d["x"].shape[0]
            perm = torch.randperm(n, generator=gen).to(dev)
            for s0 in range(0, n, batch_size):
                idx = perm[s0 : s0 + batch_size]
                xb, rmb, yb = d["x"][idx], d["rm"][idx], d["y"][idx]
                sb, ab, vm, em, hob = d["s"][idx], d["a"][idx], d["vm"][idx], d["em"][idx], d["has_obs"][idx]

                opt.zero_grad(set_to_none=True)
                lg = model.forward_stream(xb, rmb, eager_reference=False, soft_routing=True)
                ce_pred = F.cross_entropy(lg[em], yb[em])
                v_seq = model._last_v_seq
                u_seq = model._last_u_seq
                assert v_seq is not None and u_seq is not None
                obs_m = vm & hob
                ce_obs = F.cross_entropy(model.readout(v_seq[obs_m]), sb[obs_m]) if obs_m.any() else v_seq.new_zeros(())
                ce_act = F.cross_entropy(model.act_head(u_seq[vm]), ab[vm])
                adv_s = (
                    F.cross_entropy(model.adv_state_head(grad_reverse(u_seq[obs_m], 1.0)), sb[obs_m])
                    if obs_m.any()
                    else v_seq.new_zeros(())
                )
                adv_a = (
                    F.cross_entropy(model.adv_act_head(grad_reverse(v_seq[obs_m], 1.0)), ab[obs_m])
                    if obs_m.any()
                    else v_seq.new_zeros(())
                )
                beta_reg = (
                    beta_w * model._last_beta.squeeze(-1)[vm].mean()
                    if (model._last_beta is not None and vm.any())
                    else v_seq.new_zeros(())
                )
                loss = ce_pred + aux_w * model._last_aux_mse + 0.5 * ce_obs + 0.3 * ce_act + 0.05 * (adv_s + adv_a) + beta_reg
                assert torch.isfinite(loss).all(), f"Non-finite loss in {arm_name} ep={ep} sk={sk}"
                loss.backward()

                if model.use_vec_riccati and model.theta_q.grad is not None:
                    gq = float(model.theta_q.grad.detach().abs().amin().item())
                    if gq > grad_seen["theta_q_min"]:
                        grad_seen["theta_q_min"] = gq
                if model.use_josephson_snap and model.eta_crys is not None and model.eta_crys.grad is not None:
                    ge = float(model.eta_crys.grad.detach().abs().amin().item())
                    if ge > grad_seen["eta_crys_min"]:
                        grad_seen["eta_crys_min"] = ge
                if model.beta_mode == "st4":
                    if model.b_beta is not None and model.b_beta.grad is not None:
                        gb = float(model.b_beta.grad.detach().abs().item())
                        if gb > grad_seen["b_beta"]:
                            grad_seen["b_beta"] = gb
                    if model.w_beta.weight.grad is not None:
                        gw = float(model.w_beta.weight.grad.detach().abs().mean().item())
                        if gw > grad_seen["w_beta"]:
                            grad_seen["w_beta"] = gw
                if model.use_bilinear_coupling:
                    if model.phi_u.grad is not None and model.phi_v.grad is not None:
                        gp = 0.5 * (
                            float(model.phi_u.grad.detach().abs().mean().item())
                            + float(model.phi_v.grad.detach().abs().mean().item())
                        )
                        if gp > grad_seen["phi"]:
                            grad_seen["phi"] = gp
                    if model.psi_u.grad is not None and model.psi_v.grad is not None:
                        gs = 0.5 * (
                            float(model.psi_u.grad.detach().abs().mean().item())
                            + float(model.psi_v.grad.detach().abs().mean().item())
                        )
                        if gs > grad_seen["psi"]:
                            grad_seen["psi"] = gs

                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                ep_loss += float(loss.item())
                nb += 1
        sched.step()
        avg_ep = ep_loss / float(nb if nb > 0 else 1)
        if ep == 0:
            loss_first = avg_ep
        loss_last = avg_ep

    model.eval()
    lam_d = (
        torch.diagonal(0.5 * (model._last_lam_slots + model._last_lam_slots.transpose(-1, -2)), dim1=-2, dim2=-1)
        if model._last_lam_slots is not None
        else None
    )
    kappa = compute_kappa_ek(model.eta_crys, lam_diag=lam_d) if model.use_josephson_snap else None
    return {
        "loss_first": float(loss_first),
        "loss_last": float(loss_last),
        "theta_q_value": [float(x) for x in model.theta_q.detach().cpu().tolist()] if model.use_vec_riccati else None,
        "eta_crys_value": [float(x) for x in model.eta_crys.detach().cpu().tolist()] if model.eta_crys is not None else None,
        "mean_kappa_ek": float(kappa.detach().mean().item()) if kappa is not None else None,
        "b_beta_value": float(model.b_beta.detach().item()) if model.b_beta is not None else None,
        "grad_seen": grad_seen,
        "train_wall_s": float(time.perf_counter() - t0),
    }


def _verify_live_grads_1_21(
    model: IMMCoreSnapModel,
    arm_name: str,
    s1_split: Any,
    dev: torch.device,
) -> dict[str, Any]:
    """Verify strictly non-zero live gradients on theta_q, eta_crys, b_beta, w_beta, phi, psi."""
    out: dict[str, Any] = {}
    if arm_name == "J0":
        return out
    inp = prepare_stress_inputs(s1_split, dev)
    xb = inp["stream_tokens"][:16]
    rmb = inp["reset_mask"][:16]
    yb = torch.tensor(s1_split.targets[:16], dtype=torch.long, device=dev)
    em = torch.tensor(s1_split.eval_mask[:16], dtype=torch.bool, device=dev)
    vm = torch.tensor(s1_split.valid_mask[:16], dtype=torch.bool, device=dev)

    probe_params: list[torch.nn.Parameter] = [model.theta_q]
    if model.use_bilinear_coupling:
        probe_params.extend([model.phi_u, model.phi_v, model.psi_u, model.psi_v])
    if model.use_josephson_snap and model.eta_crys is not None:
        probe_params.append(model.eta_crys)
    if model.beta_mode == "st4":
        assert model.b_beta is not None
        probe_params.extend([model.w_beta.weight, model.b_beta])

    was_reqs = [p.requires_grad for p in probe_params]
    was_train = model.training
    model.train()
    for p in probe_params:
        p.requires_grad_(True)
        p.grad = None

    lg = model.forward_stream(xb, rmb, eager_reference=False, soft_routing=True)
    loss = F.cross_entropy(lg[em], yb[em]) + 0.3 * model._last_aux_mse
    if model._last_beta is not None:
        loss = loss + 0.005 * model._last_beta.squeeze(-1)[vm].mean()
    loss.backward()

    g_tq = [float(x) for x in model.theta_q.grad.detach().abs().cpu().tolist()] if model.theta_q.grad is not None else [0.0] * model.k_stages
    assert all(v > 0.0 for v in g_tq), f"{arm_name} zero grad in theta_q: {g_tq}"
    out["theta_q_grad_abs"] = g_tq
    out["theta_q_grad_min"] = _smallest(g_tq)

    if model.use_bilinear_coupling:
        gp = 0.5 * (
            float(model.phi_u.grad.detach().abs().mean().item())
            + float(model.phi_v.grad.detach().abs().mean().item())
        ) if (model.phi_u.grad is not None and model.phi_v.grad is not None) else 0.0
        gs = 0.5 * (
            float(model.psi_u.grad.detach().abs().mean().item())
            + float(model.psi_v.grad.detach().abs().mean().item())
        ) if (model.psi_u.grad is not None and model.psi_v.grad is not None) else 0.0
        assert gp > 0.0 and gs > 0.0, f"{arm_name} zero bilinear grad: phi={gp}, psi={gs}"
        out["phi_grad_mean"] = gp
        out["psi_grad_mean"] = gs

    if model.use_josephson_snap and model.eta_crys is not None:
        g_ec = [float(x) for x in model.eta_crys.grad.detach().abs().cpu().tolist()] if model.eta_crys.grad is not None else [0.0] * 4
        assert all(v > 0.0 for v in g_ec), f"{arm_name} zero grad in eta_crys: {g_ec}"
        out["eta_crys_grad_abs"] = g_ec
        out["eta_crys_grad_min"] = _smallest(g_ec)

    if model.beta_mode == "st4":
        assert model.b_beta is not None
        g_wb = float(model.w_beta.weight.grad.detach().abs().mean().item()) if model.w_beta.weight.grad is not None else 0.0
        g_bb = float(model.b_beta.grad.detach().abs().item()) if model.b_beta.grad is not None else 0.0
        assert g_wb > 0.0 and g_bb > 0.0, f"{arm_name} zero beta grad: w_beta={g_wb}, b_beta={g_bb}"
        out["w_beta_grad_mean"] = g_wb
        out["b_beta_grad_abs"] = g_bb

    for p, wr in zip(probe_params, was_reqs):
        p.grad = None
        p.requires_grad_(wr)
    if not was_train:
        model.eval()
    return out


@torch.no_grad()
def _eval_core_model(
    model: IMMCoreSnapModel,
    stream_tokens: torch.Tensor,
    reset_mask: torch.Tensor,
    eager_reference: bool = False,
) -> dict[str, Any]:
    """Evaluate IMMCoreSnapModel with strict FP32 telemetry (min_eig_lam_eff, mean_s_t4, mean_kappa_ek)."""
    enforce_strict_fp32()
    t0 = time.perf_counter()
    lg = model.forward_stream(stream_tokens, reset_mask, eager_reference=eager_reference, soft_routing=False)
    if stream_tokens.is_cuda:
        torch.cuda.synchronize(stream_tokens.device)
    ms_per_step = (time.perf_counter() - t0) * 1000.0 / float(stream_tokens.shape[1] if stream_tokens.shape[1] > 0 else 1)

    lam_slots = model._last_lam_slots
    assert lam_slots is not None
    lam_sym = 0.5 * (lam_slots + lam_slots.transpose(-1, -2))
    evals = torch.linalg.eigvalsh(lam_sym)
    nan_inf = 0 if (torch.isfinite(lg).all() and torch.isfinite(evals).all()) else 1
    min_eig_lam_eff = float(evals.amin().item())

    valid_blk = (stream_tokens != 0).any(dim=-1)
    if model._last_beta is not None and bool(valid_blk.any()):
        mean_s_t4 = float(model._last_beta.squeeze(-1)[valid_blk].mean().item())
    else:
        mean_s_t4 = 1.0

    lam_diag = torch.diagonal(lam_sym, dim1=-2, dim2=-1)
    kappa = compute_kappa_ek(model.eta_crys, lam_diag=lam_diag) if model.use_josephson_snap else None
    mean_kappa_ek = float(kappa.mean().item()) if kappa is not None else None

    return {
        "logits": lg.detach().cpu().numpy(),
        "o1_state_bytes": compute_o1_state_bytes_v121(),
        "min_eig_lam_eff": min_eig_lam_eff,
        "mean_s_t4": mean_s_t4,
        "mean_kappa_ek": mean_kappa_ek,
        "nan_inf_count": int(nan_inf),
        "ms_per_step": float(ms_per_step),
    }


def _verify_o1_bytes_core(
    model: IMMCoreSnapModel,
    arm_name: str,
    gates: dict[str, Any],
    dev: torch.device,
) -> dict[str, Any]:
    lengths = (32, 128, 512, 2048)
    sizes: dict[str, int] = {}
    for t_len in lengths:
        x = torch.randint(10, 50, (1, t_len, 16), device=dev)
        rm = torch.zeros((1, t_len), dtype=torch.bool, device=dev)
        out = _eval_core_model(model, x, rm)
        sizes[f"T{t_len}"] = int(out["o1_state_bytes"])
    bdiff = _largest_int(sizes.values()) - _smallest_int(sizes.values())
    assert bdiff == int(gates.get("o1_byte_diff_exact", 0)), f"{arm_name} non-O(1) bytes: {sizes}"
    return {"sizes": sizes, "byte_diff": int(bdiff), "invariant": bdiff == 0}


def run_seed_1_21_core(
    seed: int,
    repeat: bool = False,
    blind: bool = False,
    smoke: bool = False,
    gates: dict[str, Any] | None = None,
    device_str: str = "cuda:0",
) -> dict[str, Any]:
    """Execute Stage 1.21:1 Core Knockout (J0..J3) for a single seed."""
    gates = _load_gates(gates)
    enforce_strict_fp32()
    configure_determinism(int(seed))
    enforce_strict_fp32()
    dev = set_device(device_str)
    enforce_strict_fp32()
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)

    t0_wall = time.perf_counter()
    suite = build_stress_suite(int(seed))
    val_in = {sk: prepare_stress_inputs(suite[sk]["val"], dev) for sk in ("S1", "S2", "S3", "S4")}
    test_in = {sk: prepare_stress_inputs(suite[sk]["test"], dev) for sk in ("S1", "S2", "S3", "S4")}

    ckpt_dir = Path(gates["ckpt_dir"])
    results_dir = Path(gates["results_dir"])
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)
    tag = _seed_tag(seed, repeat=repeat, blind=blind, smoke=smoke)
    ckpt_path = ckpt_dir / f"core_seed_{tag}.pt"

    models_by_arm: dict[str, IMMCoreSnapModel] = {}
    train_logs: dict[str, Any] = {}
    params_by_arm: dict[str, Any] = {}

    if ckpt_path.exists():
        ck = torch.load(ckpt_path, map_location=dev, weights_only=False)
        for arm in ARMS_1_21_CORE:
            m = build_core_model_1_21(arm, gates, dev)
            assert isinstance(m, IMMCoreSnapModel)
            m.load_state_dict(ck["arms"][arm])
            for p in m.parameters():
                p.requires_grad_(False)
            m.eval()
            models_by_arm[arm] = m
            train_logs = ck.get("train_logs", {})
    else:
        save_blob: dict[str, Any] = {}
        for idx, arm in enumerate(ARMS_1_21_CORE):
            m = build_core_model_1_21(arm, gates, dev)
            assert isinstance(m, IMMCoreSnapModel)
            tr_log = _train_core_arm(m, arm, suite, seed, 1000 + idx, gates, dev)
            for p in m.parameters():
                p.requires_grad_(False)
            m.eval()
            models_by_arm[arm] = m
            train_logs[arm] = tr_log
            save_blob[arm] = {k: v.detach().cpu() for k, v in m.state_dict().items()}
            if dev.type == "cuda":
                torch.cuda.empty_cache()
        torch.save({"seed": int(seed), "arms": save_blob, "train_logs": train_logs}, ckpt_path)

    ckpt_sha256 = hashlib.sha256(ckpt_path.read_bytes()).hexdigest()
    band = tuple(gates["core_param_band_non_emb"])
    for arm in ARMS_1_21_CORE:
        params_by_arm[arm] = assert_model_parity(
            models_by_arm[arm], arm, band, int(gates["min_d_ff"]), int(gates["min_d_ff_kv"])
        )

    # Anti-cheat audits: O(1) bytes, causality (future_peek), repeat/scramble, CUDA-vs-Eager parity
    future_peek_max = 0.0
    scramble_gap_max = 0.0
    byte_audits: dict[str, Any] = {}
    cuda_parity: dict[str, Any] = {}
    rng_scr = np.random.default_rng(int(seed) + 9999)

    for arm in ARMS_1_21_CORE:
        m = models_by_arm[arm]
        byte_audits[arm] = _verify_o1_bytes_core(m, arm, gates, dev)

        for sk, tp in (("S1", 10), ("S2", 6)):
            x0, rm0 = test_in[sk]["stream_tokens"][:8], test_in[sk]["reset_mask"][:8]
            xp = x0.clone()
            xp[:, tp, :] = 1
            l_ref = _eval_core_model(m, x0, rm0)["logits"]
            l_prt = _eval_core_model(m, xp, rm0)["logits"]
            l_rep = _eval_core_model(m, x0, rm0)["logits"]
            fp = _largest(np.abs(l_ref[:, :tp] - l_prt[:, :tp]))
            sg = _largest(np.abs(l_ref - l_rep))
            if fp > future_peek_max:
                future_peek_max = fp
            if sg > scramble_gap_max:
                scramble_gap_max = sg

        # CUDA-vs-Eager parity on S1 val[:8]
        x_p, rm_p = val_in["S1"]["stream_tokens"][:8], val_in["S1"]["reset_mask"][:8]
        o_cu = _eval_core_model(m, x_p, rm_p, eager_reference=False)["logits"]
        o_ea = _eval_core_model(m, x_p, rm_p, eager_reference=True)["logits"]
        diff_p = np.abs(o_cu.astype(np.float64) - o_ea.astype(np.float64))
        mean_ld = float(diff_p.mean())
        max_ld = float(np.amax(diff_p))
        assert mean_ld <= 5e-4, f"{arm} CUDA-vs-Eager mean_logit_diff={mean_ld} > 5e-4"
        cuda_parity[arm] = {
            "mean_logit_diff": mean_ld,
            "max_logit_diff": max_ld,
        }

    assert future_peek_max <= float(gates["future_peek_max"]), f"future_peek_max={future_peek_max}"
    assert scramble_gap_max == float(gates["y_test_scramble_gap_exact"]), f"scramble_gap={scramble_gap_max}"

    # Evaluate S1..S4 Val & Test + Telemetry + Live Grads
    stage_1_21_1: dict[str, Any] = {}
    for arm in ARMS_1_21_CORE:
        m = models_by_arm[arm]
        val_outs = {sk: _eval_core_model(m, val_in[sk]["stream_tokens"], val_in[sk]["reset_mask"]) for sk in ("S1", "S2", "S3", "S4")}
        test_outs = {sk: _eval_core_model(m, test_in[sk]["stream_tokens"], test_in[sk]["reset_mask"]) for sk in ("S1", "S2", "S3", "S4")}

        s2_sw_in = torch.tensor(suite["S2"]["test"].meta["swap_tokens"], dtype=torch.long, device=dev)
        s2_sw_out = _eval_core_model(m, s2_sw_in, test_in["S2"]["reset_mask"])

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
        xray["o1_state_bytes"] = int(test_outs["S1"]["o1_state_bytes"])
        xray["min_eig_lam_eff"] = _smallest([test_outs[sk]["min_eig_lam_eff"] for sk in ("S1", "S2", "S3", "S4")])
        xray["mean_s_t4"] = float(np.mean([test_outs[sk]["mean_s_t4"] for sk in ("S1", "S2", "S3", "S4")]))
        kappas = [test_outs[sk]["mean_kappa_ek"] for sk in ("S1", "S2", "S3", "S4") if test_outs[sk]["mean_kappa_ek"] is not None]
        xray["mean_kappa_ek"] = float(np.mean(kappas)) if kappas else None
        xray["nan_inf_count"] = int(sum(test_outs[sk]["nan_inf_count"] for sk in ("S1", "S2", "S3", "S4")))
        xray["ms_per_step"] = float(np.mean([test_outs[sk]["ms_per_step"] for sk in ("S1", "S2", "S3", "S4")]))

        assert xray["nan_inf_count"] == 0 and xray["min_eig_lam_eff"] > 0.0, f"{arm} bad SPD/NaN: {xray}"
        live_g = _verify_live_grads_1_21(m, arm, suite["S1"]["train"], dev)
        xray["live_grads"] = live_g

        # Scramble accuracy sanity on S1 test
        s1_em = suite["S1"]["test"].eval_mask
        s1_y = suite["S1"]["test"].targets[s1_em]
        s1_y_scr = rng_scr.permutation(s1_y)
        s1_pred = test_outs["S1"]["logits"][s1_em].argmax(axis=-1)
        xray["s1_scramble_acc"] = float((s1_pred == s1_y_scr).mean())

        val_sl = _val_slices_from_outs(suite, val_outs)
        test_sl = _slice_metrics_for_suite(suite, {sk: test_outs[sk]["logits"] for sk in ("S1", "S2", "S3", "S4")})
        stage_1_21_1[arm] = {
            "arm": arm,
            "val_composite": _composite_score(val_sl),
            "test_composite": _composite_score(test_sl),
            "val_slices": val_sl,
            "test_slices": test_sl,
            "xray": xray,
            "params": params_by_arm[arm],
        }

    # Reference baselines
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

    seq_rivals = _load_optional_seq_rivals(seed, repeat, gates, dev)
    seq_t_vals: dict[str, float] = {}
    dn_model: torch.nn.Module | None = None
    tf_model: torch.nn.Module | None = None
    v114_ckpt_path: str | None = None
    if seq_rivals is not None:
        dn_model, tf_model, v114_ckpt_path = seq_rivals
        t_grid = list(gates.get("t_grid", [0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0]))
        with torch.no_grad():
            val_tg = np.concatenate(
                [val_in[sk]["targets"][val_in[sk]["eval_mask"]] for sk in ("S1", "S2", "S3", "S4")], axis=0
            )
            for rname, rmod in (("GatedDeltaNet-Fair", dn_model), ("CausalTF-RoPE-Fair", tf_model)):
                val_lg = np.concatenate(
                    [
                        rmod.forward_stream(val_in[sk]["stream_tokens"], val_in[sk]["reset_mask"])
                        .cpu()
                        .numpy()[val_in[sk]["eval_mask"]]
                        for sk in ("S1", "S2", "S3", "S4")
                    ],
                    axis=0,
                )
                t_star, _ = fit_temperature_on_val(val_lg, val_tg, t_grid)
                seq_t_vals[rname] = float(t_star)
                r_test_lg = {
                    sk: bayescal_dir_logits(
                        rmod.forward_stream(test_in[sk]["stream_tokens"], test_in[sk]["reset_mask"]).cpu().numpy(),
                        t_val=float(t_star),
                        kappa=0.0,
                        dir_var=np.zeros(test_in[sk]["targets"].shape),
                    )
                    for sk in ("S1", "S2", "S3", "S4")
                }
                r_sl = _slice_metrics_for_suite(suite, r_test_lg)
                baselines_ref[rname] = {
                    "slices": r_sl,
                    "test_composite": _composite_score(r_sl),
                    "t_val": float(t_star),
                }

    # Strict Val-only J* selection
    j_star = sorted(ARMS_1_21_CORE, key=lambda a: float(stage_1_21_1[a]["val_composite"]))[-1]
    j0_comp = float(stage_1_21_1["J0"]["test_composite"])
    j1_comp = float(stage_1_21_1["J1"]["test_composite"])
    seed_val_winner = {
        "arm": j_star,
        "val_composite": float(stage_1_21_1[j_star]["val_composite"]),
        "test_composite": float(stage_1_21_1[j_star]["test_composite"]),
        "test_diff_vs_j0": float(stage_1_21_1[j_star]["test_composite"] - j0_comp),
        "test_diff_vs_j1": float(stage_1_21_1[j_star]["test_composite"] - j1_comp),
    }

    # 2C: L_silent = [1, 2, 4, 8, 12, 24]
    maj_lp, cond_lp = _train_zero_param_lps(suite, dev)
    rng_2c = np.random.default_rng(int(seed) * 1000003 + 12102)
    l_silent_results: dict[str, dict[str, float]] = {}
    for l_sil in gates.get("l_silent_sweep", [1, 2, 4, 8, 12, 24]):
        sp_c = _build_2c_split(int(l_sil), 64, rng_2c)
        inp_c = prepare_stress_inputs(sp_c, dev)
        lg_maj, lg_am = _zero_param_preds(sp_c.stream_tokens, maj_lp, cond_lp)
        lg_bo = causal_bayes_s4(inp_c["stream_tokens"], inp_c["reset_mask"])
        row_c: dict[str, float] = {
            "0p-Majority": nll_acc_from_logits(lg_maj, sp_c.targets, mask=sp_c.eval_mask)["acc"],
            "0p-ActionMarginal": nll_acc_from_logits(lg_am, sp_c.targets, mask=sp_c.eval_mask)["acc"],
            "Bayes-Oracle": nll_acc_from_logits(lg_bo, sp_c.targets, mask=sp_c.eval_mask)["acc"],
        }
        for arm in ARMS_1_21_CORE:
            out_c = _eval_core_model(models_by_arm[arm], inp_c["stream_tokens"], inp_c["reset_mask"])
            row_c[arm] = nll_acc_from_logits(out_c["logits"], sp_c.targets, mask=sp_c.eval_mask)["acc"]
        l_silent_results[str(int(l_sil))] = row_c

    # 2A: T = [32, 128, 512, 2048]
    rng_2a = np.random.default_rng(int(seed) * 1000003 + 12103)
    t_sweep = [int(t) for t in gates.get("t_sweep", [32, 128, 512, 2048])]
    n_2a = int(gates.get("n_2a", 24))
    res_2a: dict[str, Any] = {}
    bytes_by_arm: dict[str, list[int]] = {arm: [] for arm in ARMS_1_21_CORE}

    for t_len in t_sweep:
        sp = _build_2a_split(t_len, n_2a, rng_2a)
        inp = prepare_stress_inputs(sp, dev)
        tok_ref = inp["stream_tokens"].clone()
        rm_ref = inp["reset_mask"].clone()
        fq_m = np.zeros_like(sp.eval_mask)
        fq_m[:, (3 * t_len) // 4 :] = True

        lg_maj, lg_am = _zero_param_preds(tok_ref.cpu().numpy(), maj_lp, cond_lp)
        lg_bay = causal_bayes_s1(tok_ref, rm_ref, k_drawers=8)

        arms_2a: dict[str, Any] = {}
        base_pairs: list[tuple[str, np.ndarray]] = [
            ("0p-Majority", lg_maj),
            ("0p-ActionMarginal", lg_am),
            ("Bayes-Oracle", lg_bay),
        ]
        if tf_model is not None and dn_model is not None:
            lg_ctf = bayescal_dir_logits(
                _chunked_seq_forward(tf_model, tok_ref, rm_ref, chunk_b=8),
                t_val=seq_t_vals["CausalTF-RoPE-Fair"],
                kappa=0.0,
                dir_var=np.zeros(sp.targets.shape),
            )
            lg_gdn = bayescal_dir_logits(
                _chunked_seq_forward(dn_model, tok_ref, rm_ref, chunk_b=8),
                t_val=seq_t_vals["GatedDeltaNet-Fair"],
                kappa=0.0,
                dir_var=np.zeros(sp.targets.shape),
            )
            base_pairs.extend([("CausalTF-RoPE-Fair", lg_ctf), ("GatedDeltaNet-Fair", lg_gdn)])

        for an, lg in base_pairs:
            arms_2a[an] = {
                "all_acc": nll_acc_from_logits(lg, sp.targets, mask=sp.eval_mask)["acc"],
                "final_quarter_acc": nll_acc_from_logits(lg, sp.targets, mask=fq_m)["acc"],
            }

        diags_2a: dict[str, Any] = {}
        for arm in ARMS_1_21_CORE:
            assert torch.equal(inp["stream_tokens"], tok_ref)
            o_arm = _eval_core_model(models_by_arm[arm], tok_ref, rm_ref)
            assert int(o_arm["nan_inf_count"]) == 0 and float(o_arm["min_eig_lam_eff"]) > 0.0
            lg_a = np.asarray(o_arm["logits"], dtype=np.float64)
            arms_2a[arm] = {
                "all_acc": nll_acc_from_logits(lg_a, sp.targets, mask=sp.eval_mask)["acc"],
                "final_quarter_acc": nll_acc_from_logits(lg_a, sp.targets, mask=fq_m)["acc"],
                "min_eig_lam_eff": float(o_arm["min_eig_lam_eff"]),
                "mean_s_t4": float(o_arm["mean_s_t4"]),
                "mean_kappa_ek": o_arm["mean_kappa_ek"],
                "nan_inf_count": int(o_arm["nan_inf_count"]),
            }
            sb = int(o_arm["o1_state_bytes"])
            bytes_by_arm[arm].append(sb)
            diags_2a[arm] = {
                "o1_state_bytes": sb,
                "min_eig_lam_eff": float(o_arm["min_eig_lam_eff"]),
                "mean_s_t4": float(o_arm["mean_s_t4"]),
                "mean_kappa_ek": o_arm["mean_kappa_ek"],
                "ms_per_step": float(o_arm["ms_per_step"]),
            }
        res_2a[str(t_len)] = {"arms": arms_2a, "diagnostics": diags_2a}

    slope_2048_512: dict[str, float] = {}
    if "2048" in res_2a and "512" in res_2a:
        for an in res_2a["2048"]["arms"]:
            if an in res_2a["512"]["arms"]:
                slope_2048_512[an] = float(
                    res_2a["2048"]["arms"][an]["final_quarter_acc"] - res_2a["512"]["arms"][an]["final_quarter_acc"]
                )

    o1_byte_audit_2a: dict[str, Any] = {}
    for arm in ARMS_1_21_CORE:
        bvals = bytes_by_arm[arm]
        bdiff = _largest_int(bvals) - _smallest_int(bvals) if bvals else 0
        assert bdiff == 0, f"O(1) state byte mismatch for {arm}: {bvals}"
        o1_byte_audit_2a[arm] = {
            "o1_state_bytes_by_t": {
                str(t_len): int(res_2a[str(t_len)]["diagnostics"][arm]["o1_state_bytes"]) for t_len in t_sweep
            },
            "byte_diff": bdiff,
        }

    peak_vram = float(torch.cuda.max_memory_allocated(dev) / (1024.0 ** 2)) if dev.type == "cuda" else 0.0
    out = {
        "stage": gates["stage"],
        "phase": "core",
        "seed": int(seed),
        "repeat": bool(repeat),
        "blind": bool(blind),
        "smoke": bool(smoke),
        "gate_sha256": _gate_sha256(),
        "ckpt_path": str(ckpt_path),
        "ckpt_sha256": ckpt_sha256,
        "v114_ckpt_path": v114_ckpt_path,
        "compute": device_report(),
        "public_beat_claim": False,
        "is_general_model": False,
        "future_peek_max": float(future_peek_max),
        "y_test_scramble_gap": float(scramble_gap_max),
        "cuda_parity": cuda_parity,
        "o1_byte_audits": byte_audits,
        "o1_byte_audit_2a": o1_byte_audit_2a,
        "peak_vram_mib": peak_vram,
        "wall_clock_s": float(time.perf_counter() - t0_wall),
        "train_logs": train_logs,
        "stage_1_21_1": stage_1_21_1,
        "baselines_ref": baselines_ref,
        "seed_val_winner": seed_val_winner,
        "l_silent_sweep": l_silent_results,
        "audit_2A_stream_length": res_2a,
        "slope_2048_512": slope_2048_512,
    }
    out_path = results_dir / f"core_seed_{tag}.json"
    out_path.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    out["output_path"] = str(out_path)
    return out


def run_core_hardware_bench(
    seed: int = 209,
    gates: dict[str, Any] | None = None,
    device_str: str = "cuda:0",
    gpu_tag: str | None = None,
) -> dict[str, Any]:
    """RTX 3060 step-latency & T=2048 hardware benchmark: J1, J2, J3, GatedDeltaNet-Fair (C++), CausalTF-RoPE-Fair."""
    gates = _load_gates(gates)
    enforce_strict_fp32()
    configure_determinism(int(seed))
    enforce_strict_fp32()
    dev = set_device(device_str)
    assert dev.type == "cuda", f"Hardware benchmark requires CUDA, got {dev}"

    dev_rep = device_report()
    gname = str(dev_rep.get("gpu_name", "cuda")).lower()
    if gpu_tag is None:
        gpu_tag = "rtx3060" if "3060" in gname else ("rtx5070" if "5070" in gname else "gpu")

    bench_arms = ("J1", "J2", "J3", "GatedDeltaNet-Fair", "CausalTF-RoPE-Fair")
    configs = ((32, 8), (128, 8), (512, 8), (2048, 4))
    band = tuple(gates["core_param_band_non_emb"])

    rows: dict[str, dict[str, Any]] = {}
    for t_len, bs in configs:
        t_key = f"T{t_len}_B{bs}"
        row: dict[str, Any] = {}
        x = torch.randint(10, 50, (bs, t_len, 16), device=dev, dtype=torch.long)
        rm = torch.zeros((bs, t_len), dtype=torch.bool, device=dev)
        y = torch.randint(0, 8, (bs, t_len), device=dev, dtype=torch.long)

        for arm in bench_arms:
            configure_determinism(int(seed) + t_len)
            mod = build_core_model_1_21(arm, gates, dev)
            if isinstance(mod, IMMCoreSnapModel):
                mod.n_iters = mod.eval_n_iters
            params = assert_model_parity(mod, arm, band, int(gates["min_d_ff"]), int(gates["min_d_ff_kv"]))
            mod.train()

            def _step_once() -> tuple[float, float, float, float]:
                mod.zero_grad(set_to_none=True)
                torch.cuda.synchronize(dev)
                torch.cuda.reset_peak_memory_stats(dev)
                t0 = time.perf_counter()
                lg = mod.forward_stream(x, rm)
                loss = F.cross_entropy(lg.reshape(-1, 8), y.reshape(-1))
                if isinstance(mod, IMMCoreSnapModel):
                    loss = loss + 0.3 * mod._last_aux_mse
                torch.cuda.synchronize(dev)
                t1 = time.perf_counter()
                loss.backward()
                torch.cuda.synchronize(dev)
                t2 = time.perf_counter()
                vram = float(torch.cuda.max_memory_allocated(dev) / (1024.0 ** 2))
                return (t1 - t0) * 1000.0, (t2 - t1) * 1000.0, (t2 - t0) * 1000.0, vram

            try:
                _ = _step_once()
                fwds, bwds, steps = [], [], []
                peak_mib = 0.0
                for _ in range(5):
                    fm, bm, sm, vm = _step_once()
                    fwds.append(fm)
                    bwds.append(bm)
                    steps.append(sm)
                    if vm > peak_mib:
                        peak_mib = vm
                s_arr = np.asarray(steps, dtype=np.float64)
                row[arm] = {
                    "oom": False,
                    "arm": arm,
                    "params": params,
                    "t_len": int(t_len),
                    "batch_size": int(bs),
                    "fwd_ms": float(np.mean(fwds)),
                    "bwd_ms": float(np.mean(bwds)),
                    "step_ms": float(s_arr.mean()),
                    "median_ms": float(np.median(s_arr)),
                    "min_ms": float(np.amin(s_arr)),
                    "std_ms": float(np.std(s_arr, ddof=1)),
                    "ms_per_step": float(s_arr.mean() / float(t_len)),
                    "samples_ms": [float(v) for v in steps],
                    "peak_vram_mib": float(peak_mib),
                }
            except torch.cuda.OutOfMemoryError:
                torch.cuda.synchronize(dev)
                vram_oom = float(torch.cuda.max_memory_allocated(dev) / (1024.0 ** 2))
                torch.cuda.empty_cache()
                row[arm] = {
                    "oom": True,
                    "arm": arm,
                    "params": params,
                    "t_len": int(t_len),
                    "batch_size": int(bs),
                    "peak_vram_mib": vram_oom,
                }
            finally:
                del mod
                torch.cuda.empty_cache()

        del x, rm, y
        torch.cuda.empty_cache()
        rows[t_key] = row

    results_dir = Path(gates["results_dir"])
    results_dir.mkdir(parents=True, exist_ok=True)
    out = {
        "stage": gates["stage"],
        "phase": "core_bench",
        "seed": int(seed),
        "gpu_tag": gpu_tag,
        "public_beat_claim": False,
        "is_general_model": False,
        "device": dev_rep,
        "sweep": rows,
    }
    out_path = results_dir / f"core_bench_{gpu_tag}.json"
    out_path.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    out["output_path"] = str(out_path)
    return out
