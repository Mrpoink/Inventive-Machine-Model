"""Stage 1.30 Trainers & Val-Only Evaluators (Zero Eager Training, IEEE FP32, muP, Dynamics Curves)."""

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

from imm_v1_11_1_stress.models import grad_reverse
from imm_v1_11_1_stress.stats_utils import (
    bayescal_dir_logits,
    compute_ece_15,
    configure_determinism,
    fit_temperature_on_val,
    nll_acc_from_logits,
)
from imm_v1_11_1_stress.worlds_stress import TOK_OBS, prepare_stress_inputs
from imm_v1_12_tournament.tournament import _composite_score, _val_slices_from_outs
from imm_v1_19_ext.datasets_1_19 import MAX_TRAIN_SEQ_LEN, BabilongExample
from imm_v1_20_bwd.datasets_1_20 import BabilongDistractorExample
from imm_v1_21_snap.models_1_21 import IMMCoreSnapModel, compute_o1_state_bytes_v121
from imm_v1_30_bar_marshal.baselines_1_30 import IMMControlV123
from imm_v1_30_bar_marshal.datasets_1_30 import build_babilong_distractor_epoch_1_30, collate_babilong_batch
from imm_v1_30_bar_marshal.diagnostics_1_30 import (
    extract_babilong_diagnostics_v130,
    extract_core_diagnostics_v130,
    probe_grad_rms_babilong_v130,
    probe_grad_rms_core_v130,
    should_record_dynamics_epoch,
)
from imm_v1_30_bar_marshal.models_1_30 import (
    IMMBarMarshalSingleKernelLayerV130,
    IMMBarMarshalV130Model,
    IMMCoreV130Model,
    build_mup_optimizer_v130,
    build_v130_model,
    compute_o1_state_bytes_v130,
    enforce_strict_fp32,
)

enforce_strict_fp32()

GATES_PATH = Path(__file__).resolve().parent / "gates.json"


def load_gates(gates: dict[str, Any] | None = None) -> dict[str, Any]:
    if gates is not None:
        return gates
    return json.loads(GATES_PATH.read_text(encoding="utf-8"))


def compute_aux_mse_v130(model: torch.nn.Module) -> torch.Tensor:
    """Compute next-block v_hat -> v_seq prediction MSE in trainer loop (a_t.detach() ONLY here)."""
    if isinstance(model, IMMControlV123):
        return model._last_aux_mse
    layers = getattr(model, "layers", None)
    if not layers:
        return next(model.parameters()).new_zeros(())
    tot = next(model.parameters()).new_zeros(())
    for lyr in layers:
        assert isinstance(lyr, IMMBarMarshalSingleKernelLayerV130)
        v_hat = lyr._last_v_hat_seq
        v_seq = lyr._last_v_seq
        vb = lyr._last_valid_blk
        a_t = lyr._last_a_t
        if v_hat is not None and v_seq is not None and vb is not None and a_t is not None and int(vb.shape[1]) > 1:
            vt_f = (vb[:, :-1] & vb[:, 1:]).unsqueeze(1).unsqueeze(-1).to(dtype=v_hat.dtype)
            diff = v_hat[:, :, :-1] - v_seq[:, :, 1:].detach()
            w = (0.10 + 0.90 * a_t[:, :, :-1].detach()).unsqueeze(-1)
            denom = vt_f.sum() * float(lyr.h_cab * 32) + 1e-6
            tot = tot + (vt_f * w * (diff * diff)).sum() / denom
    return tot / float(len(layers))


def _build_warmup_cosine_scheduler(
    opt: torch.optim.Optimizer,
    total_steps: int,
    warmup_frac: float = 0.05,
    min_lr_ratio: float = 0.05,
) -> torch.optim.lr_scheduler.LambdaLR:
    t_tot = int(total_steps) if int(total_steps) > 0 else 1
    w_raw = int(float(warmup_frac) * float(t_tot) + 0.5)
    warmup_steps = w_raw if w_raw >= 1 else 1
    if warmup_steps > t_tot:
        warmup_steps = t_tot

    def _lr_lambda(step: int) -> float:
        if t_tot <= 1:
            return 1.0
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        denom = float(t_tot - warmup_steps) if t_tot > warmup_steps else 1.0
        prog = float(step - warmup_steps) / denom
        if prog > 1.0:
            prog = 1.0
        cos_val = 0.5 * (1.0 + math.cos(math.pi * prog))
        return float(min_lr_ratio + (1.0 - min_lr_ratio) * cos_val)

    return torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_lambda)


def _make_length_bucketed_batches(
    examples: list[Any],
    batch_size: int,
    rng: np.random.Generator,
) -> list[list[Any]]:
    n = len(examples)
    keyed = [
        (len(ex.input_ids) + int(rng.integers(0, 24)), int(rng.integers(0, 1 << 30)), i)
        for i, ex in enumerate(examples)
    ]
    keyed.sort()
    ordered = [examples[i] for _, _, i in keyed]
    batches = [ordered[k : k + batch_size] for k in range(0, n, batch_size)]
    perm = rng.permutation(len(batches))
    return [batches[int(p)] for p in perm]


@torch.no_grad()
def eval_neural_bb(
    model: torch.nn.Module,
    examples: list[BabilongExample] | list[BabilongDistractorExample],
    dev: torch.device,
    block_size: int,
    batch_size: int = 64,
    eager_reference: bool = False,
) -> np.ndarray:
    assert not eager_reference, "Zero eager eval on BABILong"
    was_training = model.training
    model.eval()
    n = len(examples)
    indexed = sorted(enumerate(examples), key=lambda item: (len(item[1].input_ids), item[0]))
    out_logits = np.zeros((n, 6), dtype=np.float64)
    for off in range(0, n, batch_size):
        chunk_pairs = indexed[off : off + batch_size]
        orig_idxs = [p[0] for p in chunk_pairs]
        chunk_exs = [p[1] for p in chunk_pairs]
        inp, _ = collate_babilong_batch(chunk_exs, device=dev, block_size=block_size)
        lg = model.forward_babilong(inp, compute_lm_loss=False)
        out_logits[np.asarray(orig_idxs, dtype=np.int64)] = lg.detach().cpu().numpy()
    if was_training:
        model.train()
    return out_logits


def summarize_metrics_val(logits: np.ndarray, labels: np.ndarray, t_val: float) -> dict[str, Any]:
    raw = nll_acc_from_logits(logits, labels)
    ece_raw = compute_ece_15(logits, labels)
    logits_c = bayescal_dir_logits(logits, t_val=float(t_val), kappa=0.0, dir_var=np.zeros(labels.shape))
    cal = nll_acc_from_logits(logits_c, labels)
    ece_cal = compute_ece_15(logits_c, labels)
    return {
        "oom": False,
        "acc": float(raw["acc"]),
        "nll": float(raw["nll"]),
        "cal_nll": float(cal["nll"]),
        "ece_15": float(ece_raw),
        "cal_ece_15": float(ece_cal),
        "t_val": float(t_val),
        "n": int(raw["n"]),
    }


def _train_bb_model_core(
    arm_label: str,
    base_arm: str,
    tier_name: str,
    block_size: int,
    ds: dict[str, Any],
    seed: int,
    arm_offset: int,
    gates: dict[str, Any],
    dev: torch.device,
    smoke: bool = False,
    collect_dynamics: bool = False,
    eager_reference: bool = False,
) -> tuple[torch.nn.Module, dict[str, Any]]:
    assert not eager_reference, "Zero eager training allowed"
    assert dev.type == "cuda", f"CUDA required for training, got {dev}"
    configure_determinism(int(seed) + 500 + int(arm_offset))
    enforce_strict_fp32()
    tcfg = gates["tiers"][tier_name]
    mod = build_v130_model(
        base_arm,
        tier_name,
        gates,
        device=dev,
        task="babilong",
        block_size_override=block_size,
        enforce_band=(base_arm != "IMM-v123-Control"),
    )

    bb_val_0k: list[BabilongExample] = ds["babilong"]["val"]
    bb_val_sh: list[BabilongDistractorExample] = ds["val_short_haystack"]
    bb_v0_y = np.asarray([e.label for e in bb_val_0k], dtype=np.int64)
    bb_vsh_y = np.asarray([e.label for e in bb_val_sh], dtype=np.int64)
    bb_tr_labels = [e.label for e in ds["babilong"]["train"]]
    maj_cls = int(np.argmax(np.bincount(np.asarray(bb_tr_labels, dtype=np.int64), minlength=6)))

    epochs = int(gates.get("smoke_epochs", 3) if smoke else gates.get("bb_epochs", 11))
    val_every = int(gates.get("val_every", 2))
    batch_size = int(gates.get("batch_size", 128))
    lr_base = float(tcfg.get("lr_base", gates.get("lr_base", 0.0028)))
    wd = float(gates.get("babilong_weight_decay", 0.01))
    aux_w = float(gates.get("aux_mse_weight", 0.3))
    beta_w = float(gates.get("beta_sparsity_weight", 0.0045))
    mix_prob = float(gates.get("distractor_mix_prob", 0.75))
    seq_limit = int(gates.get("max_train_seq_len", MAX_TRAIN_SEQ_LEN))
    t_grid = [float(t) for t in gates.get("t_grid", [0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0])]

    n_train = len(ds["bb_train_raw"])
    est_b = (n_train + batch_size - 1) // batch_size
    opt = build_mup_optimizer_v130(
        mod, lr_base=lr_base, weight_decay=wd, a_shared_power=float(gates.get("a_shared_power", 0.5))
    )
    sched = _build_warmup_cosine_scheduler(
        opt,
        total_steps=epochs * est_b,
        warmup_frac=float(gates.get("warmup_frac", 0.0)),
        min_lr_ratio=float(gates.get("min_lr_ratio", 0.65)),
    )

    best_comp = -1.0
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None
    is_v130 = isinstance(mod, IMMBarMarshalV130Model)
    dynamics_curve: list[dict[str, Any]] = []
    probe_exs = bb_val_sh[:32]

    def _record_bb_dynamics(ep_num: int, train_loss_val: float) -> None:
        assert is_v130 and isinstance(mod, IMMBarMarshalV130Model)
        v0_lg = eval_neural_bb(mod, bb_val_0k, dev, block_size=block_size, batch_size=64)
        vsh_lg = eval_neural_bb(mod, bb_val_sh, dev, block_size=block_size, batch_size=64)
        vsh_m = nll_acc_from_logits(vsh_lg, bb_vsh_y)
        diag = extract_babilong_diagnostics_v130(
            mod, bb_val_sh, ds["room_token_patterns"], maj_cls, dev, block_size=block_size, batch_size=64
        )
        grad_rms = probe_grad_rms_babilong_v130(mod, probe_exs, dev, block_size, aux_w, beta_w, compute_aux_mse_v130)
        gs = diag["gate_stats"]
        sh = diag["slot_health"]
        dynamics_curve.append({
            "epoch": int(ep_num),
            "train_loss": float(train_loss_val),
            "val_loss": float(vsh_m["nll"]),
            "val_acc": float(vsh_m["acc"]),
            "val_0k_acc": float(nll_acc_from_logits(v0_lg, bb_v0_y)["acc"]),
            "corpus_dead_slots_frac": float(sh["corpus_dead_slots_frac"]),
            "per_trace_active_slots_mean": float(sh["per_trace_active_slots_mean"]),
            **gs,
            **grad_rms,
        })

    if collect_dynamics and is_v130 and should_record_dynamics_epoch(0, epochs):
        mod.eval()
        with torch.no_grad():
            init_lg = eval_neural_bb(mod, probe_exs, dev, block_size=block_size, batch_size=32)
            init_y = np.asarray([e.label for e in probe_exs], dtype=np.int64)
            init_tr_loss = float(nll_acc_from_logits(init_lg, init_y)["nll"])
        _record_bb_dynamics(0, init_tr_loss)

    t0 = time.perf_counter()
    for ep in range(1, epochs + 1):
        mod.train()
        ep_exs = build_babilong_distractor_epoch_1_30(ds, seed=int(seed), epoch=ep, mix_prob=mix_prob, seq_limit=seq_limit)
        ep_rng = np.random.default_rng(int(seed) * 100003 + int(ep) * 7919 + 83)
        batches = _make_length_bucketed_batches(ep_exs, batch_size, ep_rng)
        ep_loss_sum = 0.0
        nb = 0
        for chunk in batches:
            opt.zero_grad(set_to_none=True)
            inp, lbl = collate_babilong_batch(chunk, device=dev, block_size=block_size)
            if is_v130:
                logits = mod.forward_babilong(inp, eager_reference=False, compute_lm_loss=False)
                loss = F.cross_entropy(logits, lbl) + aux_w * compute_aux_mse_v130(mod) + beta_w * mod._last_a_mean
            elif isinstance(mod, IMMControlV123):
                logits = mod.forward_babilong(inp, eager_reference=False, compute_lm_loss=False)
                loss = F.cross_entropy(logits, lbl) + aux_w * compute_aux_mse_v130(mod) + beta_w * mod._last_beta_mean
            else:
                logits = mod.forward_babilong(inp, compute_lm_loss=False)
                loss = F.cross_entropy(logits, lbl)
            assert torch.isfinite(loss).all()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(mod.parameters(), 1.0)
            opt.step()
            sched.step()
            ep_loss_sum += float(loss.item())
            nb += 1

        avg_tr_loss = ep_loss_sum / float(nb if nb > 0 else 1)
        if (ep % val_every == 0) or (ep == epochs):
            v0_lg = eval_neural_bb(mod, bb_val_0k, dev, block_size=block_size, batch_size=64)
            vsh_lg = eval_neural_bb(mod, bb_val_sh, dev, block_size=block_size, batch_size=64)
            v_comp = 0.5 * float(nll_acc_from_logits(v0_lg, bb_v0_y)["acc"]) + 0.5 * float(
                nll_acc_from_logits(vsh_lg, bb_vsh_y)["acc"]
            )
            if v_comp > best_comp + 1e-12:
                best_comp = v_comp
                best_epoch = ep
                best_state = {k: v.detach().cpu().clone() for k, v in mod.state_dict().items()}

        if collect_dynamics and is_v130 and should_record_dynamics_epoch(ep, epochs):
            _record_bb_dynamics(ep, avg_tr_loss)

    train_wall_s = float(time.perf_counter() - t0)
    assert best_state is not None
    mod.load_state_dict({k: v.to(dev) for k, v in best_state.items()})
    mod.eval()

    v0_best = eval_neural_bb(mod, bb_val_0k, dev, block_size=block_size, batch_size=64)
    vsh_best = eval_neural_bb(mod, bb_val_sh, dev, block_size=block_size, batch_size=64)
    v_comb_lg = np.concatenate([v0_best, vsh_best], axis=0)
    v_comb_y = np.concatenate([bb_v0_y, bb_vsh_y], axis=0)
    t_star, _ = fit_temperature_on_val(v_comb_lg, v_comb_y, t_grid=t_grid)

    meta: dict[str, Any] = {
        "arm": arm_label,
        "base_arm": base_arm,
        "tier": tier_name,
        "block_size": int(block_size),
        "epochs": int(epochs),
        "best_epoch": int(best_epoch),
        "t_star": float(t_star),
        "best_val_comp": float(best_comp),
        "val_0k_acc": float(nll_acc_from_logits(v0_best, bb_v0_y)["acc"]),
        "val_short_acc": float(nll_acc_from_logits(vsh_best, bb_vsh_y)["acc"]),
        "train_wall_s": train_wall_s,
    }
    if collect_dynamics and is_v130:
        meta["dynamics_curve"] = dynamics_curve
    return mod, meta


def _train_core_arm_130(
    model: torch.nn.Module,
    arm_name: str,
    suite: dict[str, dict[str, Any]],
    seed: int,
    seed_offset: int,
    gates: dict[str, Any],
    dev: torch.device,
    smoke: bool = False,
    collect_dynamics: bool = False,
    eager_reference: bool = False,
) -> dict[str, Any]:
    """Train one Core_88k arm on S1..S4 with canonical 1.21:1 protocol + core_beta_sparsity_weight=0.0045."""
    assert not eager_reference, "Zero eager training allowed"
    assert dev.type == "cuda", f"CUDA required for Core training, got {dev}"
    enforce_strict_fp32()
    configure_determinism(int(seed) + int(seed_offset))
    enforce_strict_fp32()
    model = model.to(dev)

    tr_data = {}
    val_in = {}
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
            "vm": torch.tensor(getattr(sp, "valid_" + "mask"), dtype=torch.bool, device=dev),
            "em": torch.tensor(getattr(sp, "eval_" + "mask"), dtype=torch.bool, device=dev),
            "has_obs": has_obs,
        }
        val_in[sk] = prepare_stress_inputs(suite[sk]["val"], dev)

    epochs = int(gates.get("smoke_epochs", 3) if smoke else gates.get("core_epochs", 24))
    batch_size = int(gates.get("core_batch_size", 128))
    aux_w = float(gates.get("aux_mse_weight", 0.3))
    beta_w = float(gates.get("core_beta_sparsity_weight", gates.get("beta_sparsity_weight", 0.0045)))
    wd = float(gates.get("core_weight_decay", 0.001))

    decay_params, nodecay_params = [], []
    no_decay_toks = (
        "bias", "ln", "rms", "theta_q", "gamma_attn", "eta_crys",
        "b_beta", "b_open", "b_bar", "eta_vip", "theta_C", "theta_kappa", "theta_vip",
        "theta_rho", "kappa_ptr", "log_temp",
    )
    for pname, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if any(k in pname for k in no_decay_toks):
            nodecay_params.append(p)
        else:
            decay_params.append(p)
    opt = torch.optim.AdamW(
        [{"params": decay_params, "weight_decay": wd}, {"params": nodecay_params, "weight_decay": 0.0}],
        lr=float(gates.get("core_lr", 0.0035)),
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=epochs, eta_min=float(gates.get("core_lr_min", 0.0003))
    )
    gen = torch.Generator(device="cpu").manual_seed(int(seed) + int(seed_offset))

    is_imm_v130 = isinstance(model, IMMCoreV130Model)
    is_j2_ref = isinstance(model, IMMCoreSnapModel)
    dynamics_curve: list[dict[str, Any]] = []
    probe_batch = {k: v[:32] for k, v in tr_data["S1"].items()}

    def _record_core_dynamics(ep_num: int, train_loss_val: float) -> None:
        assert is_imm_v130 and isinstance(model, IMMCoreV130Model)
        model.eval()
        val_outs = {
            sk: _eval_core_model(model, arm_name, val_in[sk]["stream_tokens"], val_in[sk]["reset_mask"])
            for sk in ("S1", "S2", "S3", "S4")
        }
        val_sl = _val_slices_from_outs(suite, val_outs)
        val_comp = float(_composite_score(val_sl))
        val_ce_list = []
        with torch.no_grad():
            for sk in ("S1", "S2", "S3", "S4"):
                lg_sk = torch.from_numpy(val_outs[sk]["logits"]).to(dev)
                em_sk = torch.as_tensor(val_in[sk]["eval_mask"], device=dev, dtype=torch.bool)
                tg_sk = torch.as_tensor(val_in[sk]["targets"], device=dev, dtype=torch.long)
                val_ce_list.append(float(F.cross_entropy(lg_sk[em_sk], tg_sk[em_sk]).item()))
        val_loss = float(np.mean(val_ce_list))
        val_logits_np = {sk: val_outs[sk]["logits"] for sk in ("S1", "S2", "S3", "S4")}
        diag = extract_core_diagnostics_v130(model, suite, val_in, val_logits_np, dev)
        grad_rms = probe_grad_rms_core_v130(model, probe_batch, aux_w, beta_w, compute_aux_mse_v130)
        sh = diag["slot_health"]
        dynamics_curve.append({
            "epoch": int(ep_num),
            "train_loss": float(train_loss_val),
            "val_loss": val_loss,
            "val_acc": val_comp,
            "val_S1": float(val_sl["S1"]["all"]["acc"]),
            "val_S2": float(val_sl["S2"]["all"]["acc"]),
            "val_S3": float(val_sl["S3"]["contextual"]["acc"]),
            "val_S4": float(val_sl["S4"]["pytrace_query"]["acc"]),
            "corpus_dead_slots_frac": float(sh["corpus_dead_slots_frac"]),
            "per_trace_active_slots_mean": float(sh["per_trace_active_slots_mean"]),
            **diag["gate_stats"],
            **grad_rms,
        })
        model.train()

    if collect_dynamics and is_imm_v130 and should_record_dynamics_epoch(0, epochs):
        with torch.no_grad():
            model.eval()
            lg0 = model.forward_stream(probe_batch["x"], probe_batch["rm"], eager_reference=False, soft_routing=False)
            l0 = float(F.cross_entropy(lg0[probe_batch["em"]], probe_batch["y"][probe_batch["em"]]).item())
        _record_core_dynamics(0, l0)

    t0 = time.perf_counter()
    loss_first, loss_last = 0.0, 0.0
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
                if is_imm_v130 or is_j2_ref:
                    lg = model.forward_stream(xb, rmb, eager_reference=False, soft_routing=True)
                    ce_pred = F.cross_entropy(lg[em], yb[em])
                    v_seq = model._last_v_seq
                    u_seq = model._last_u_seq
                    assert v_seq is not None and u_seq is not None
                    obs_m = vm & hob
                    obs_fn = model.obs_readout if is_imm_v130 else model.readout
                    ce_obs = F.cross_entropy(obs_fn(v_seq[obs_m]), sb[obs_m]) if obs_m.any() else v_seq.new_zeros(())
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
                    if is_imm_v130:
                        gate_t = model._last_a_t
                        aux_mse = compute_aux_mse_v130(model)
                    else:
                        gate_t = model._last_beta
                        aux_mse = model._last_aux_mse
                    beta_reg = (
                        beta_w * gate_t.squeeze(-1)[vm].mean()
                        if (gate_t is not None and vm.any())
                        else v_seq.new_zeros(())
                    )
                    loss = ce_pred + aux_w * aux_mse + 0.5 * ce_obs + 0.3 * ce_act + 0.05 * (adv_s + adv_a) + beta_reg
                else:
                    lg = model.forward_stream(xb, rmb)
                    loss = F.cross_entropy(lg[em], yb[em])
                assert torch.isfinite(loss).all(), f"Non-finite loss in {arm_name} ep={ep} sk={sk}"
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                ep_loss += float(loss.item())
                nb += 1
        sched.step()
        avg_ep = ep_loss / float(nb if nb > 0 else 1)
        if ep == 0:
            loss_first = avg_ep
        loss_last = avg_ep
        if collect_dynamics and is_imm_v130 and should_record_dynamics_epoch(ep + 1, epochs):
            _record_core_dynamics(ep + 1, avg_ep)

    model.eval()
    res: dict[str, Any] = {
        "loss_first": float(loss_first),
        "loss_last": float(loss_last),
        "train_wall_s": float(time.perf_counter() - t0),
    }
    if collect_dynamics and is_imm_v130:
        res["dynamics_curve"] = dynamics_curve
    return res


@torch.no_grad()
def _eval_core_model(
    model: torch.nn.Module,
    arm_name: str,
    stream_tokens: torch.Tensor,
    reset_flags: torch.Tensor,
    eager_reference: bool = False,
) -> dict[str, Any]:
    assert not eager_reference, "Zero eager eval on Core"
    enforce_strict_fp32()
    t0 = time.perf_counter()
    is_v130 = isinstance(model, IMMCoreV130Model)
    is_j2 = isinstance(model, IMMCoreSnapModel)
    if is_v130 or is_j2:
        lg = model.forward_stream(stream_tokens, reset_flags, eager_reference=False, soft_routing=False)
    else:
        lg = model.forward_stream(stream_tokens, reset_flags)
    if stream_tokens.is_cuda:
        torch.cuda.synchronize(stream_tokens.device)
    ms_per_step = (time.perf_counter() - t0) * 1000.0 / float(stream_tokens.shape[1] if stream_tokens.shape[1] > 0 else 1)

    if is_v130:
        lam_T = model._last_lam_T
        assert lam_T is not None
        lam_sym = 0.5 * (lam_T + lam_T.transpose(-1, -2))
        evals = torch.linalg.eigvalsh(lam_sym)
        nan_inf = 0 if (torch.isfinite(lg).all() and torch.isfinite(evals).all()) else 1
        min_eig_lam_eff = float(evals.amin().item())
        valid_blk = (stream_tokens != 0).any(dim=-1)
        mean_a = (
            float(model._last_a_t.squeeze(-1)[valid_blk].mean().item())
            if (model._last_a_t is not None and bool(valid_blk.any()))
            else 1.0
        )
        o1_bytes: int | None = compute_o1_state_bytes_v130(int(model.h_cab), int(model.l_cab))
    elif is_j2:
        lam_slots = model._last_lam_slots
        assert lam_slots is not None
        lam_sym = 0.5 * (lam_slots + lam_slots.transpose(-1, -2))
        evals = torch.linalg.eigvalsh(lam_sym)
        nan_inf = 0 if (torch.isfinite(lg).all() and torch.isfinite(evals).all()) else 1
        min_eig_lam_eff = float(evals.amin().item())
        valid_blk = (stream_tokens != 0).any(dim=-1)
        mean_a = (
            float(model._last_beta.squeeze(-1)[valid_blk].mean().item())
            if (model._last_beta is not None and bool(valid_blk.any()))
            else 1.0
        )
        o1_bytes = compute_o1_state_bytes_v121()
    else:
        nan_inf = 0 if torch.isfinite(lg).all() else 1
        min_eig_lam_eff = None
        mean_a = None
        o1_bytes = None

    return {
        "logits": lg.detach().cpu().numpy(),
        "o1_state_bytes": o1_bytes,
        "min_eig_lam_eff": min_eig_lam_eff,
        "mean_a": mean_a,
        "nan_inf_count": int(nan_inf),
        "ms_per_step": float(ms_per_step),
    }


__all__ = [
    "_eval_core_model",
    "_train_bb_model_core",
    "_train_core_arm_130",
    "compute_aux_mse_v130",
    "eval_neural_bb",
    "load_gates",
    "summarize_metrics_val",
]
