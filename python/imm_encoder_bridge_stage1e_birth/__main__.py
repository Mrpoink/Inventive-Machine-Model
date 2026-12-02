"""Runner. Scored seeds refuse to start until the preregister names the gate hash.

Threads are 1. An independent replay has to use one thread as well.
"""

from __future__ import annotations

import json
import os
import sys
import time

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import numpy as np
import torch

torch.set_num_threads(1)
try:
    torch.set_num_interop_threads(1)
except RuntimeError:
    pass

from imm_encoder_bridge_stage1e_birth.audit import audit_sources
from imm_encoder_bridge_stage1e_birth.campaign import (
    PREREG_PATH,
    PUBLIC_PATH,
    SEED_DIR,
    fit_arm,
    gate_hash,
    judge,
    load_gates,
    oracle_ok,
    pool_seeds,
    require_preregistered,
    run_seed,
    world_identity,
)
from imm_encoder_bridge_stage1e_birth.model import (
    BASIN_TAU,
    SlotDelta,
    SplitTrunkEncoder,
    _label_r2,
    assert_disjoint_trunks,
    cabinets_with_null,
    embedding_unchanged,
    factored_parts,
    param_count,
    row_norm_report,
)
from imm_encoder_bridge_stage1e_birth.world import (
    CLAUSE_LEN,
    FRAME_POS,
    HELD_START,
    N_NOUNS,
    N_SLOTS,
    SUBJECT,
    apply_law,
    contains_held,
    mark_pos,
    memoryless_mixture,
    render,
    role_codes,
    scramble,
    train_epoch,
)


def _locked() -> bool:
    if not PREREG_PATH.exists():
        return False
    return gate_hash(load_gates()) in PREREG_PATH.read_text()


def selfcheck() -> None:
    gates = load_gates()
    mix = memoryless_mixture()
    if abs(mix - 17.0 / 64.0) > 1e-12:
        raise SystemExit(f"mixture {mix}")
    if abs(mix - float(gates["memoryless_mixture"])) > 1e-12:
        raise SystemExit("gates mixture drifted")
    identity = world_identity(gates)
    if not all(identity[key] for key in identity if key.startswith("world_matches") or key.startswith("thought_matches")):
        raise SystemExit(f"world identity {identity}")
    oracle = oracle_ok(gates)
    if not oracle["pass"]:
        raise SystemExit(f"oracle {oracle}")
    if abs(float(BASIN_TAU) - 0.0975) > 5e-4:
        raise SystemExit(f"basin tau {BASIN_TAU}")
    probe = train_epoch(51, 0)
    if any(contains_held(ep["tokens"]) for ep in probe):
        raise SystemExit("held token in train")
    bags = []
    for role in (0, 7, 8, 15):
        tokens = render(3, role, 1, 4, 5, 2)
        bags.append(tuple(sorted(int(tok) for tok in tokens)))
    if len(set(bags)) != 1:
        raise SystemExit("role changed the token bag")
    scrambled = scramble(probe[:4], 51)
    for raw, moved in zip(probe[:4], scrambled):
        if not np.array_equal(raw["tokens"][:, SUBJECT], moved["tokens"][:, SUBJECT]):
            raise SystemExit("scramble moved the subject")
    marks = [mark_pos(role) for role in range(N_SLOTS)]
    if len(set(marks)) != N_SLOTS or SUBJECT in marks or FRAME_POS in marks:
        raise SystemExit(f"mark positions {marks}")
    if audit_sources():
        raise SystemExit(f"audit {audit_sources()}")
    split = SplitTrunkEncoder(False)
    assert_disjoint_trunks(split)
    bank = cabinets_with_null(51)
    if bank.shape != (25, 48):
        raise SystemExit(f"null bank shape {bank.shape}")
    gram = bank @ bank.T
    if float(np.max(np.abs(gram - np.eye(25)))) > 1e-6:
        raise SystemExit("null bank not orthonormal")
    factored = param_count(split) + param_count(SlotDelta(12, 2))
    tokens = probe[0]["tokens"]
    torch.manual_seed(0)
    with torch.no_grad():
        mu, sigma, mu_raw = split(torch.tensor(tokens, dtype=torch.long))
    energy = float(mu_raw.pow(2).sum(dim=-1).mean())
    dot = torch.sum(
        torch.cat([mu, torch.zeros_like(sigma)], dim=-1) * torch.cat([torch.zeros_like(mu), sigma], dim=-1),
        dim=-1,
    )
    held_frac = (N_NOUNS - HELD_START) / N_NOUNS
    norms = split.emb.weight.detach().norm(dim=1)
    report = {
        "mixture": mix,
        "oracle": oracle,
        "world": identity,
        "train_episodes": len(probe),
        "subspace_null_params": factored,
        "dot_max": float(dot.abs().max()),
        "energy_mean": energy,
        "basin_tau": float(BASIN_TAU),
        "held_frac": held_frac,
        "row_norm_min": float(norms.min()),
        "row_norm_max": float(norms.max()),
        "gate_hash": gate_hash(gates),
        "n_cabinets_null": int(bank.shape[0]),
        "audit": audit_sources(),
        "threads": torch.get_num_threads(),
        "torch": torch.__version__,
        "epochs": int(gates["fit"]["epochs"]),
        "tau_perp_clip": gates["birth"]["tau_perp_clip"],
        "isometry_weight": gates["invariance"]["isometry_weight"],
        "eligible": gates["eligible"],
    }
    print(json.dumps(report, indent=2))
    if held_frac != 0.25:
        raise SystemExit("held fraction")
    if float(dot.abs().max()) > 1e-6:
        raise SystemExit("dot")
    if abs(float(norms.min()) - float(norms.max())) > 1e-5:
        raise SystemExit("row norms are not tied")
    if apply_law("mirror", 0) != 0 or apply_law("plus1", 15) != 0:
        raise SystemExit("law")
    if int(gates["threads"]) != 1 or torch.get_num_threads() != 1:
        raise SystemExit("threads")
    if int(probe[0]["tokens"].shape[-1]) != CLAUSE_LEN:
        raise SystemExit("clause length")
    if int(gates["fit"]["epochs"]) != 48:
        raise SystemExit("epochs")
    if gates["eligible"] != ["subspace_null", "outlier_complement"]:
        raise SystemExit("eligible arms")


def terms() -> None:
    """Loss-term scale on seed 209. No accuracy is computed. Refuses once the preregister is locked."""
    if _locked():
        raise SystemExit("terms refused: preregister is locked")
    gates = load_gates()
    torch.manual_seed(10_000 * 209 + 1)
    encoder = SplitTrunkEncoder(False)
    delta = SlotDelta(12, 2)
    episodes = train_epoch(209, 0)[: int(gates["fit"]["batch_episodes"])]
    mu_bank = torch.tensor(cabinets_with_null(209), dtype=torch.float32)
    sig_bank = torch.tensor(role_codes(), dtype=torch.float32)
    parts = factored_parts(encoder, delta, episodes, mu_bank, sig_bank, True)
    values = {key: float(value.detach()) for key, value in parts.items()}
    roles = torch.tensor(np.stack([ep["roles"] for ep in episodes]), dtype=torch.long)
    role_labels = roles[:, :4].reshape(-1)
    noun_labels = torch.tensor([ep["noun"] for ep in episodes], dtype=torch.long)[:, None].expand(16, 4).reshape(-1)
    code = torch.randn(16, 48)
    full_leak = float(_label_r2(code[role_labels % 16], role_labels).detach())
    noise_leak = float(_label_r2(torch.randn(role_labels.shape[0], 48), role_labels).detach())
    noun_code = torch.randn(int(noun_labels.max()) + 1, 16)
    noun_leak = float(_label_r2(noun_code[noun_labels], noun_labels).detach())
    loss = (
        parts["infonce_mu"]
        + parts["infonce_sigma"]
        + parts["commit_mu"]
        + parts["commit_sigma"]
        + parts["commit_null"]
        + parts["delta"]
        + float(gates["invariance"]["cross_weight"]) * (parts["cross_role"] + parts["cross_noun"])
        + float(gates["invariance"]["uniformity_weight"]) * parts["uniformity"]
        + float(gates["invariance"]["isometry_weight"]) * parts["isometry"]
    )
    encoder.zero_grad(set_to_none=True)
    loss.backward()
    grad = float(sum(param.grad.norm().item() for param in encoder.parameters() if param.grad is not None))
    started = time.time()
    timed = json.loads(json.dumps(gates))
    timed["fit"]["epochs"] = 1
    bundle = fit_arm("subspace_null", 209, timed, cabinets_with_null(209), role_codes())
    elapsed = time.time() - started
    print(
        json.dumps(
            {
                "seed": 209,
                "terms": values,
                "full_role_leak": full_leak,
                "noise_role": noise_leak,
                "full_noun_leak": noun_leak,
                "cross_weight": gates["invariance"]["cross_weight"],
                "uniformity_weight": gates["invariance"]["uniformity_weight"],
                "isometry_weight": gates["invariance"]["isometry_weight"],
                "weighted_loss": float(loss.detach()),
                "encoder_grad_norm": grad,
                "one_epoch_seconds": elapsed,
                "one_epoch_loss": bundle["loss"][0],
                "basin_tau": float(BASIN_TAU),
                "norms": row_norm_report(bundle["encoder"]),
                "held_frozen": embedding_unchanged(bundle["encoder"], bundle["snapshot"]),
                "architecture": bundle["architecture"],
                "accuracy": "not computed",
            },
            indent=2,
        )
    )


def _seed_path(seed: int, repeat: bool) -> os.PathLike:
    SEED_DIR.mkdir(parents=True, exist_ok=True)
    name = f"seed_{seed}_repeat.json" if repeat else f"seed_{seed}.json"
    return SEED_DIR / name


def _write_seed(seed: int, repeat: bool) -> None:
    path = _seed_path(seed, repeat)
    if path.exists():
        print(f"already saved {path.name}", flush=True)
        return
    gates = require_preregistered()
    started = time.time()
    record = run_seed(seed, gates, scored=True)
    record["repeat"] = repeat
    record["seconds"] = time.time() - started
    path.write_text(json.dumps(record, indent=2, sort_keys=True))
    winner = "subspace_null"
    arm = record["arms"][winner]["held"]
    other = record["arms"]["outlier_complement"]["held"]
    print(
        json.dumps(
            {
                "seed": seed,
                "repeat": repeat,
                "seconds": record["seconds"],
                "null_role": arm["role_acc"],
                "null_primary": arm["primary"],
                "null_step2": arm["step"]["2"],
                "null_birth": record["arms"][winner]["birth"]["rate"],
                "oov_role": other["role_acc"],
                "oov_primary": other["primary"],
                "oov_birth": record["arms"]["outlier_complement"]["birth"]["rate"],
            }
        ),
        flush=True,
    )


def assemble() -> None:
    gates = require_preregistered()
    records = []
    for seed in gates["scored_seeds"]:
        path = _seed_path(int(seed), False)
        if not path.exists():
            raise SystemExit(f"missing {path}")
        records.append(json.loads(path.read_text()))
    repeat_path = _seed_path(int(gates["repeat_seed"]), True)
    if not repeat_path.exists():
        raise SystemExit(f"missing {repeat_path}")
    repeat = json.loads(repeat_path.read_text())
    blind_path = SEED_DIR / f"seed_{int(gates['blind_seed'])}.json"
    if not blind_path.exists():
        raise SystemExit(f"missing {blind_path}")
    blind = json.loads(blind_path.read_text())
    pooled = pool_seeds(records)
    verdict = judge(pooled, records, gates)
    winner = verdict["winner"]
    first = [row for row in records if row["seed"] == int(gates["repeat_seed"])][0]
    gap = abs(first["arms"][winner]["held"]["primary"] - repeat["arms"][winner]["held"]["primary"])
    if gap > 1e-4:
        verdict["hard_fails"] = sorted(set(verdict["hard_fails"] + ["repeat_mismatch"]))
        verdict["overall"] = "FAIL"
    payload = {
        "gate_hash": gate_hash(gates),
        "torch": torch.__version__,
        "threads": 1,
        "basin_tau": float(BASIN_TAU),
        "oracle": oracle_ok(gates),
        "world": world_identity(gates),
        "seeds": records,
        "repeat": repeat,
        "repeat_gap": gap,
        "blind": blind,
        "pooled": pooled,
        "verdict": verdict,
        "public_beat_claim": False,
        "is_general_model": False,
        "plumbing_excluded": True,
    }
    PUBLIC_PATH.parent.mkdir(parents=True, exist_ok=True)
    PUBLIC_PATH.write_text(json.dumps(payload, indent=2, sort_keys=True))
    print(json.dumps(verdict, indent=2))


def main() -> None:
    command = sys.argv[1] if len(sys.argv) > 1 else "selfcheck"
    if command == "selfcheck":
        selfcheck()
    elif command == "terms":
        terms()
    elif command == "seed":
        seed = int(sys.argv[2])
        repeat = len(sys.argv) > 3 and sys.argv[3] == "repeat"
        _write_seed(seed, repeat)
    elif command == "blind":
        _write_seed(int(load_gates()["blind_seed"]), False)
    elif command == "assemble":
        assemble()
    else:
        raise SystemExit(f"unknown {command}")


if __name__ == "__main__":
    main()
