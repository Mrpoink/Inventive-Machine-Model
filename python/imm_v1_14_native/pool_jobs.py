"""Pool jobs, Val-only selection, Do-No-Harm judge, & 4-stage read-only aggregation for Stage 1.14."""

from __future__ import annotations

import hashlib
import json
import multiprocessing as mp
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import torch

from imm_v1_11_1_stress.models import CausalTFRoPEFairModel, GatedDeltaNetFairModel
from imm_v1_11_1_stress.pool_jobs import load_gates as load_v111_gates
from imm_v1_11_1_stress.stats_utils import exact_wilcoxon_two_sided, get_device, set_device
from imm_v1_11_1_stress.worlds_stress import VOCAB_SIZE, build_stress_suite, prepare_stress_inputs
from imm_v1_12_tournament.pool_jobs import load_gates as load_v112_gates
from imm_v1_12_tournament.trunks_1_12 import AffineMonoidNapkinModel
from imm_v1_14_native.filters_1_14_2 import (
    FILTERS_1_14_2,
    calibrate_val_maha_scale_114,
    filter_flags_1_14,
    run_o1_streaming_114,
)
from imm_v1_14_native.runner_1_14 import TRUNK_ORDER_1_14, run_seed_1_14_core
from imm_v1_14_native.trunks_1_14_3 import (
    U1ClusterMonoidModel,
    U2TicketContractionModel,
    U3FirstOrderHorizonModel,
    U4InverseDetailModel,
    U5UnifiedNativeModel,
)

GATES_PATH = Path(__file__).resolve().parent / "gates.json"
REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "public" / "data" / "v1_14_native"
DOCS_DIR = REPO_ROOT / "docs"
NUMBERS_PATH = DOCS_DIR / "v1.14-native-numbers.json"
VERDICT_PATH = DOCS_DIR / "v1.14-native-verdict.md"

_REPEAT_IGNORE_KEYS = frozenset({
    "wall_clock_s", "peak_vram_mib", "repeat", "compute",
    "ckpt_path", "v112_ckpt_path", "v114_ckpt_path",
})


def load_gates() -> dict[str, Any]:
    return json.loads(GATES_PATH.read_text())


def gate_sha256() -> str:
    return hashlib.sha256(GATES_PATH.read_bytes()).hexdigest()


def seed_json_path(seed: int, stage_tag: str = "core", repeat: bool = False, smoke: bool = False) -> Path:
    if smoke:
        return DATA_DIR / f"seed_{seed}_{stage_tag}_smoke.json"
    if repeat:
        return DATA_DIR / f"seed_{seed}_{stage_tag}_repeat.json"
    return DATA_DIR / f"seed_{seed}_{stage_tag}.json"


def _build_s5_models_from_ckpts(
    seed: int,
    repeat: bool,
    device: str,
    gates: dict[str, Any],
    u_star: str = "U0",
    f_star: str = "F0",
) -> tuple[Any, str, dict[str, Any], Any, Any, dict[str, Any]]:
    dev = set_device(device)
    v111_gates = load_v111_gates()
    v112_gates = load_v112_gates()
    ckpt_name = f"seed_{seed}_repeat.pt" if repeat else f"seed_{seed}.pt"

    v114_ckpt = torch.load(Path(gates["v114_ckpt_dir"]) / ckpt_name, map_location=dev, weights_only=True)
    if u_star == "U0":
        ck112 = torch.load(Path(gates["v112_ckpt_dir"]) / ckpt_name, map_location=dev, weights_only=True)
        u_model = AffineMonoidNapkinModel(VOCAB_SIZE, k_stages=int(gates["k_stages"]), ff_trunk=int(v112_gates["ff_t4_trunk"])).to(dev)
        u_model.load_state_dict(ck112["T4"])
    elif u_star == "U1":
        u_model = U1ClusterMonoidModel(VOCAB_SIZE, k_stages=int(gates["k_stages"]), ff_trunk=int(gates["ff_u1_trunk"])).to(dev)
        u_model.load_state_dict(v114_ckpt["U1"])
    elif u_star == "U2":
        u_model = U2TicketContractionModel(VOCAB_SIZE, k_stages=int(gates["k_stages"]), ff_trunk=int(gates["ff_u2_trunk"])).to(dev)
        u_model.load_state_dict(v114_ckpt["U2"])
    elif u_star == "U3":
        u_model = U3FirstOrderHorizonModel(VOCAB_SIZE, k_stages=int(gates["k_stages"]), ff_trunk=int(gates["ff_u3_trunk"])).to(dev)
        u_model.load_state_dict(v114_ckpt["U3"])
    elif u_star == "U4":
        u_model = U4InverseDetailModel(VOCAB_SIZE, k_stages=int(gates["k_stages"]), ff_trunk=int(gates["ff_u4_trunk"])).to(dev)
        u_model.load_state_dict(v114_ckpt["U4"])
    elif u_star == "U5":
        u_model = U5UnifiedNativeModel(VOCAB_SIZE, k_stages=int(gates["k_stages"]), ff_trunk=int(gates["ff_u5_trunk"])).to(dev)
        u_model.load_state_dict(v114_ckpt["U5"])
    else:
        raise ValueError(f"Unknown u_star={u_star}")
    u_model.eval()

    dn_model = GatedDeltaNetFairModel(VOCAB_SIZE, int(v111_gates["ff_trunk_seq"]), int(v111_gates["ff_dn"])).to(dev)
    dn_model.load_state_dict(v114_ckpt["GatedDeltaNet-Fair"])
    dn_model.eval()

    tf_model = CausalTFRoPEFairModel(VOCAB_SIZE, int(v111_gates["ff_trunk_seq"]), int(v111_gates["ff_tf"])).to(dev)
    tf_model.load_state_dict(v114_ckpt["CausalTF-RoPE-Fair"])
    tf_model.eval()

    w_out = u_model.readout.weight.detach().to(dtype=torch.float32)
    q_o, _ = torch.linalg.qr(w_out.T)
    qo = {"p_out": q_o.T, "sigma2_8": 0.25}
    val_s1 = prepare_stress_inputs(build_stress_suite(seed)["S1"]["val"], dev)
    qo["val_maha_scale"] = calibrate_val_maha_scale_114(u_model, val_s1, qo, filter_flags_1_14("F0", gates))

    filter_cfg = filter_flags_1_14(f_star, gates)
    return u_model, f"{u_star}+{f_star}", filter_cfg, dn_model, tf_model, qo


def _pool_worker(args: tuple[int, str, bool, str, str | None, str | None]) -> dict[str, Any]:
    seed, stage, repeat, device, u_star, f_star = args
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[k] = "1"
    os.environ["PYTHONHASHSEED"] = "0"
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if stage in ("1_14_12", "1_14_3", "1_14_123"):
        res = run_seed_1_14_core(seed=seed, repeat=repeat, device=device)
        seed_json_path(seed, "core", repeat=repeat, smoke=False).write_text(json.dumps(res, indent=2) + "\n")
        return {
            "seed": int(seed),
            "stage": stage,
            "repeat": bool(repeat),
            "wall_clock_s": res["wall_clock_s"],
            "winner": res["seed_val_winner"],
        }
    if stage == "1_14_4":
        from imm_v1_14_native.active_s5 import eval_s5_suite
        gates = load_gates()
        u_sel = u_star or "U0"
        f_sel = f_star or "F0"
        u_mod, u_name, flt_cfg, dn_mod, tf_mod, qo = _build_s5_models_from_ckpts(
            seed=seed, repeat=repeat, device=device, gates=gates, u_star=u_sel, f_star=f_sel
        )
        res = eval_s5_suite(u_mod, u_name, flt_cfg, dn_mod, tf_mod, qo, gates, seed, get_device())
        res["repeat"] = bool(repeat)
        res["u_star"] = u_sel
        res["f_star"] = f_sel
        seed_json_path(seed, "s5", repeat=repeat, smoke=False).write_text(json.dumps(res, indent=2) + "\n")
        return {"seed": int(seed), "stage": stage, "repeat": bool(repeat), "wall_clock_s": res.get("wall_clock_s", 0.0)}
    raise ValueError(f"Unsupported stage for worker: {stage}")


def _stats(xs: list[float]) -> dict[str, float]:
    arr = np.asarray(xs, dtype=np.float64)
    return {
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0,
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
    }


def _max_numeric_diff(a: Any, b: Any) -> float:
    if isinstance(a, dict) and isinstance(b, dict):
        mx = 0.0
        for k in a:
            if k in _REPEAT_IGNORE_KEYS:
                continue
            if k in b:
                mx = max(mx, _max_numeric_diff(a[k], b[k]))
        return mx
    if isinstance(a, list) and isinstance(b, list):
        return max((_max_numeric_diff(x, y) for x, y in zip(a, b)), default=0.0)
    if isinstance(a, (int, float)) and not isinstance(a, bool) and isinstance(b, (int, float)) and not isinstance(b, bool):
        return float(abs(float(a) - float(b)))
    return 0.0


def _summarize_entries(entries: list[dict[str, Any]], baseline_entries: list[dict[str, Any]]) -> dict[str, Any]:
    val_c = [float(e["val_composite"]) for e in entries]
    test_c = [float(e["test_composite"]) for e in entries]
    base_c = [float(e["test_composite"]) for e in baseline_entries]
    diffs = [t - b for t, b in zip(test_c, base_c)]

    slice_specs = (
        ("S1_all", "S1", "all"),
        ("S1_post_flip", "S1", "post_flip"),
        ("S1_it_probe", "S1", "it_probe"),
        ("S1_filler", "S1", "filler"),
        ("S2_all", "S2", "all"),
        ("S2_abelian", "S2", "abelian"),
        ("S2_swap_shift", "S2", "swap_shift"),
        ("S2_irreversible", "S2", "irreversible"),
        ("S3_core_all", "S3", "core_all"),
        ("S3_contextual", "S3", "contextual"),
        ("S3_hop8_core", "S3", "hop8_core"),
        ("S4_pytrace_query", "S4", "pytrace_query"),
    )
    slices_stats = {
        k_out: _stats([float(e["test_slices"][sk][sub]["acc"]) for e in entries])
        for k_out, sk, sub in slice_specs
    }

    xray_keys = (
        "blip_false_reset_rate",
        "true_flip_reset_rate",
        "flip_phantom_clone_birth_rate",
        "pronoun_misroute_under_flip_rate",
        "recurring_entity_retention_12_in_8",
        "post_flip_recovery_steps",
        "abelian_swap_err",
        "irreversible_vs_reversible_acc_gap",
        "irreversible_fsm_acc",
        "hop8_core_bleed",
        "pytrace_grad_survival_ratio",
        "pytrace_state_chain_grad_ratio",
        "iekf_2nd_order_grad_norm",
        "iekf_fo_grad_norm",
        "octant_wall_collision_rate",
        "wall_collision_delta_vs_f0",
        "s1_post_flip_gain",
        "ticket_register_retention_norm",
        "s2_irrev_local_cluster_entropy",
    )
    xray_stats: dict[str, Any] = {
        xk: _stats([float(e["xray"][xk]) for e in entries])
        for xk in xray_keys
        if all(xk in e["xray"] and e["xray"][xk] is not None for e in entries)
    }
    for ek in ("overall", "epistemic", "aleatoric"):
        xray_stats[f"ece_{ek}"] = _stats([float(e["xray"]["ece_calibration"][ek]) for e in entries])

    return {
        "val_composite": _stats(val_c),
        "val_composite_mean": float(np.mean(val_c)),
        "test_composite": _stats(test_c),
        "test_composite_mean": float(np.mean(test_c)),
        "vs_u0_f0": {
            "mean_diff": float(np.mean(diffs)),
            "std_diff": float(np.std(diffs, ddof=1)) if len(diffs) > 1 else 0.0,
            "p_two_sided": exact_wilcoxon_two_sided(diffs),
            "wins": int(sum(1 for d in diffs if d > 0)),
        },
        "slices": slices_stats,
        "xray": xray_stats,
    }


def _summarize_rival(records: list[dict[str, Any]], r_name: str, base_test: list[float]) -> dict[str, Any]:
    entries = [r["rivals"][r_name] for r in records]
    test_c = []
    for e in entries:
        if "test_composite" in e:
            test_c.append(float(e["test_composite"]))
        else:
            sl = e["slices"]
            test_c.append(float(0.25 * (sl["S1"]["all"]["acc"] + sl["S2"]["all"]["acc"] + sl["S3"]["contextual"]["acc"] + sl["S4"]["pytrace_query"]["acc"])))
    diffs = [t - b for t, b in zip(test_c, base_test)]
    out: dict[str, Any] = {
        "test_composite": _stats(test_c),
        "vs_u0_f0": {
            "mean_diff": float(np.mean(diffs)),
            "std_diff": float(np.std(diffs, ddof=1)) if len(diffs) > 1 else 0.0,
            "p_two_sided": exact_wilcoxon_two_sided(diffs),
        },
    }
    if "val_composite" in entries[0]:
        out["val_composite"] = _stats([float(e["val_composite"]) for e in entries])
    return out


def _summarize_s5_pool(seeds: list[int], gates: dict[str, Any]) -> dict[str, Any] | None:
    paths = [seed_json_path(s, "s5") for s in seeds]
    rep_p = seed_json_path(int(gates["repeat_seed"]), "s5", repeat=True)
    blind_p = seed_json_path(int(gates["blind_seed"]), "s5")
    if not all(p.exists() for p in paths) or not rep_p.exists() or not blind_p.exists():
        return None

    recs = [json.loads(p.read_text()) for p in paths]
    rep = json.loads(rep_p.read_text())
    base = json.loads(seed_json_path(int(gates["repeat_seed"]), "s5").read_text())
    blind = json.loads(blind_p.read_text())

    arms = list(recs[0]["arms"])
    budgets = [str(b) for b in recs[0]["budgets"]]
    arms_summary: dict[str, dict[str, Any]] = {}
    for arm in arms:
        arms_summary[arm] = {}
        for bk in budgets:
            arms_summary[arm][bk] = {
                "acc": _stats([float(r["test"][arm][bk]["all"]["acc"]) for r in recs]),
                "nll": _stats([float(r["test"][arm][bk]["all"]["nll"]) for r in recs]),
                "ece": _stats([float(r["test"][arm][bk]["all"]["ece"]) for r in recs]),
            }

    eig_b3 = [float(r["test"]["1.14-IMM-ActiveEIG"]["3"]["all"]["acc"]) for r in recs]
    rnd_b3 = [float(r["test"]["1.14-IMM-PassiveRandom"]["3"]["all"]["acc"]) for r in recs]
    rnd_b6 = [float(r["test"]["1.14-IMM-PassiveRandom"]["6"]["all"]["acc"]) for r in recs]
    ctf_b3 = [float(r["test"]["1.14-CausalTF-EntropyExplore"]["3"]["all"]["acc"]) for r in recs]
    gdn_b3 = [float(r["test"]["1.14-GatedDeltaNet-EntropyExplore"]["3"]["all"]["acc"]) for r in recs]

    def _cmp(a: list[float], b: list[float]) -> dict[str, float]:
        df = [x - y for x, y in zip(a, b)]
        return {"mean_diff": float(np.mean(df)), "p_two_sided": exact_wilcoxon_two_sided(df)}

    return {
        "s5_repeat_gap": _max_numeric_diff(base, rep),
        "s5_future_peek_max": max(float(r["future_peek_max"]) for r in recs + [rep, blind]),
        "s5_scramble_gap": max(float(r["y_test_scramble_gap"]) for r in recs + [rep, blind]),
        "session2_torch_equal_all": all(bool(r["session2_torch_equal_verified"]) for r in recs + [rep, blind]),
        "arms_by_budget": arms_summary,
        "b3_comparisons": {
            "active_eig_b3_vs_passive_random_b3": _cmp(eig_b3, rnd_b3),
            "active_eig_b3_vs_causaltf_b3": _cmp(eig_b3, ctf_b3),
            "active_eig_b3_vs_gateddeltanet_b3": _cmp(eig_b3, gdn_b3),
            "active_eig_b3_minus_passive_random_b6": _cmp(eig_b3, rnd_b6),
        },
        "s5_blind_seed_8": blind.get("s5_eig_sample_efficiency_gain"),
    }


def aggregate_and_judge(gates: dict[str, Any]) -> dict[str, Any]:
    seeds = [int(s) for s in gates["seeds"]]
    records = [json.loads(seed_json_path(s, "core").read_text()) for s in seeds]
    rep = json.loads(seed_json_path(int(gates["repeat_seed"]), "core", repeat=True).read_text())
    base = json.loads(seed_json_path(int(gates["repeat_seed"]), "core", repeat=False).read_text())
    blind = json.loads(seed_json_path(int(gates["blind_seed"]), "core", repeat=False).read_text())

    rep_gap = _max_numeric_diff(base, rep)
    future_peek_max = max(float(r["future_peek_max"]) for r in records + [rep, blind])
    scramble_gap_max = max(float(r["y_test_scramble_gap"]) for r in records + [rep, blind])
    peak_vram_mib_max = max(float(r.get("peak_vram_mib", 0.0)) for r in records + [rep, blind])

    # 1.14:1 summary
    haz_slices = ("S1", "S2", "S3", "S4", "pooled")
    haz_signals = ("h_fliplock", "h_amnesia", "h_octant_split", "h_combined")
    stage_1_14_1_summary = {
        "readonly_logits_max_diff": max(float(r["stage_1_14_1"]["readonly_logits_max_diff"]) for r in records),
        "eta_haz_val": _stats([float(r["stage_1_14_1"]["eta_haz_val"]) for r in records]),
        "lead1_prefailure_auroc": {
            sk: {hk: _stats([float(r["stage_1_14_1"]["lead1_prefailure_auroc"][sk][hk]) for r in records]) for hk in haz_signals}
            for sk in haz_slices
        },
        "hazard_ece_delta": _stats([float(r["stage_1_14_1"]["hazard_ece_delta"]) for r in records]),
        "hazard_nll_delta": _stats([float(r["stage_1_14_1"]["hazard_nll_delta"]) for r in records]),
    }

    # 1.14:2 summary
    u0_f0_entries = [r["stage_1_14_2"]["F0"] for r in records]
    summary_1_14_2 = {
        fn: _summarize_entries([r["stage_1_14_2"][fn] for r in records], u0_f0_entries)
        for fn in FILTERS_1_14_2
    }
    f_best_pool = max(("F1", "F2", "F3", "F4", "F5", "F6"), key=lambda fn: summary_1_14_2[fn]["val_composite_mean"])

    # 1.14:3 summary
    summary_1_14_3: dict[str, dict[str, Any]] = {}
    for t_name in TRUNK_ORDER_1_14:
        summary_1_14_3[t_name] = {}
        for alias in ("F0", "F_best"):
            summary_1_14_3[t_name][alias] = _summarize_entries(
                [r["stage_1_14_3"][t_name][alias] for r in records], u0_f0_entries
            )

    best_pair = max(
        ((t_n, f_a) for t_n in TRUNK_ORDER_1_14 for f_a in ("F0", "F_best")),
        key=lambda pm: summary_1_14_3[pm[0]][pm[1]]["val_composite_mean"],
    )
    t_star, f_star_alias = best_pair
    cand_test = [float(r["stage_1_14_3"][t_star][f_star_alias]["test_composite"]) for r in records]
    base_test = [float(r["stage_1_14_3"]["U0"]["F0"]["test_composite"]) for r in records]
    diffs = [c - b for c, b in zip(cand_test, base_test)]
    p_val = exact_wilcoxon_two_sided(diffs)

    slice_diffs = {}
    for sk, sub in (("S1", "all"), ("S2", "all"), ("S3", "contextual"), ("S4", "pytrace_query")):
        c_s = [float(r["stage_1_14_3"][t_star][f_star_alias]["test_slices"][sk][sub]["acc"]) for r in records]
        b_s = [float(r["stage_1_14_3"]["U0"]["F0"]["test_slices"][sk][sub]["acc"]) for r in records]
        slice_diffs[f"{sk}_{sub}"] = float(np.mean([x - y for x, y in zip(c_s, b_s)]))
    min_slice_diff = min(slice_diffs.values())

    mean_diff = float(np.mean(diffs))
    promote = mean_diff > 0.0 and p_val <= float(gates["promote_p_max"]) and min_slice_diff >= float(gates["promote_min_slice_diff"])

    rivals_summary = {
        rn: _summarize_rival(records, rn, base_test)
        for rn in ("0p-Majority", "0p-ActionMarginal", "1.11-GatedDeltaNet-Fair", "1.11-CausalTF-RoPE-Fair")
    }
    inv_train_acc = {
        tk: _stats([float(r["train"][tk]["inverse_action_train_acc"]) for r in records])
        for tk in ("U4", "U5")
    }

    s5_summary = _summarize_s5_pool(seeds, gates)

    out: dict[str, Any] = {
        "stage": gates["stage"],
        "gate_hash": gate_sha256(),
        "public_beat_claim": False,
        "is_general_model": False,
        "n_main_seeds": len(records),
        "repeat_gap": rep_gap,
        "future_peek_max": future_peek_max,
        "y_test_scramble_gap": scramble_gap_max,
        "peak_vram_mib_max": peak_vram_mib_max,
        "f_best_pool_val": f_best_pool,
        "stage_1_14_1_summary": stage_1_14_1_summary,
        "stage_1_14_2_summary": summary_1_14_2,
        "stage_1_14_3_summary": summary_1_14_3,
        "rivals_summary": rivals_summary,
        "inverse_action_train_acc": inv_train_acc,
        "promotion_gate": {
            "val_selected": {"trunk": t_star, "filter_alias": f_star_alias, "val_composite_mean": summary_1_14_3[t_star][f_star_alias]["val_composite_mean"]},
            "held_test_vs_u0_f0": {
                "candidate_mean": float(np.mean(cand_test)),
                "baseline_mean": float(np.mean(base_test)),
                "mean_diff": mean_diff,
                "wilcoxon_p": p_val,
                "slice_diffs": slice_diffs,
                "min_slice_diff": min_slice_diff,
            },
            "decision": "PROMOTE_CANDIDATE" if promote else "KEEP_U0_F0",
        },
        "blind_seed_8": {
            "u0_f0_test": blind["stage_1_14_3"]["U0"]["F0"]["test_composite"],
            "winner_test": blind["stage_1_14_3"][t_star][f_star_alias]["test_composite"],
        },
    }
    if s5_summary is not None:
        out["stage_1_14_4_summary"] = s5_summary

    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    NUMBERS_PATH.write_text(json.dumps(out, indent=2) + "\n")
    lines = [
        "# Stage 1.14 Native Core, Hazard, & Active S5 Verdict\n",
        f"- **Decision**: `{out['promotion_gate']['decision']}` (`{t_star}+{f_star_alias}` vs `U0+F0`)",
        f"- **Held-Test**: `{np.mean(cand_test):.4f}` vs `{np.mean(base_test):.4f}` (`diff={mean_diff:+.4f}`, `p={p_val:.6f}`)",
        f"- **1.14:1 Hazard AUROC (pooled `h_combined`)**: `{stage_1_14_1_summary['lead1_prefailure_auroc']['pooled']['h_combined']['mean']:.4f}` (`h_fliplock={stage_1_14_1_summary['lead1_prefailure_auroc']['pooled']['h_fliplock']['mean']:.4f}`, `ece_delta={stage_1_14_1_summary['hazard_ece_delta']['mean']:+.4f}`)",
        f"- **Invariants**: `repeat_gap={rep_gap:.2e}`, `future_peek_max={future_peek_max:.2e}`, `scramble_gap={scramble_gap_max:.2e}`",
    ]
    if s5_summary is not None:
        c_eig = s5_summary["b3_comparisons"]["active_eig_b3_vs_passive_random_b3"]
        lines.append(f"- **1.14:4 ActiveEIG@B=3 vs PassiveRandom@B=3**: `diff={c_eig['mean_diff']:+.4f}`, `p={c_eig['p_two_sided']:.6f}`, `s5_repeat_gap={s5_summary['s5_repeat_gap']:.2e}`")
    VERDICT_PATH.write_text("\n".join(lines) + "\n")
    return out


def run_pool(
    stage: str = "1_14_123",
    seeds: list[int] | None = None,
    include_repeat: bool = True,
    workers: int = 1,
    device: str = "cuda:0",
    u_star: str | None = None,
    f_star: str | None = None,
) -> dict[str, Any]:
    gates = load_gates()
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    seed_list = [int(s) for s in (seeds if seeds is not None else list(gates["seeds"]) + [int(gates["blind_seed"])])]
    jobs: list[tuple[int, str, bool, str, str | None, str | None]] = [
        (s, stage, False, device, u_star, f_star) for s in seed_list
    ]
    if include_repeat:
        jobs.append((int(gates["repeat_seed"]), stage, True, device, u_star, f_star))

    t0 = time.perf_counter()
    ctx = mp.get_context("spawn")
    summaries = []
    with ProcessPoolExecutor(max_workers=max(1, int(workers)), mp_context=ctx) as ex:
        for res in ex.map(_pool_worker, jobs):
            summaries.append(res)
    pool_wall = float(time.perf_counter() - t0)
    (DATA_DIR / f"pool_meta_{stage}.json").write_text(json.dumps({"pool_wall_seconds": pool_wall, "jobs": summaries}, indent=2) + "\n")
    return {"pool_wall_seconds": pool_wall, "jobs": summaries}


def run_smoke(
    stage: str = "1_14_123",
    device: str = "cuda:0",
    u_star: str | None = None,
    f_star: str | None = None,
) -> dict[str, Any]:
    gates = load_gates()
    seed = int(gates["smoke_seed"])
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    out: dict[str, Any] = {}
    if stage in ("1_14_12", "1_14_3", "1_14_123", "all"):
        res_core = run_seed_1_14_core(seed=seed, repeat=False, device=device)
        seed_json_path(seed, "core", smoke=True).write_text(json.dumps(res_core, indent=2) + "\n")
        out["core"] = res_core
    if stage in ("1_14_4", "all"):
        from imm_v1_14_native.active_s5 import eval_s5_suite
        u_sel = u_star or "U0"
        f_sel = f_star or "F0"
        u_mod, u_name, flt_cfg, dn_mod, tf_mod, qo = _build_s5_models_from_ckpts(
            seed=seed, repeat=False, device=device, gates=gates, u_star=u_sel, f_star=f_sel
        )
        res_s5 = eval_s5_suite(u_mod, u_name, flt_cfg, dn_mod, tf_mod, qo, gates, seed, get_device())
        seed_json_path(seed, "s5", smoke=True).write_text(json.dumps(res_s5, indent=2) + "\n")
        out["s5"] = res_s5
    return out
