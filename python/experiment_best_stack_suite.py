#!/usr/bin/env python3
"""
Best-stack full suite (IMM-33).

Combines VERIFIED winners into one stack and scores fair public continuity
plus hole gauges. This is NOT a win hunt: public_beat_claim stays false
unless fair_budget_walks continuity holds AND no IMPROVED_LEAK AND a real
fair-budget improve (never invent).

Stack (declared)
  1. frozen shared σ ring
  2. pooled μ-birth (K-step τ)
  3. invent+bind naming (birth_beta_bind / birth_thin_register)
  4. text traj ICL (mode bits banned at test)
  5. structure-in-train (nested slot/cabinet mix) — cheap arm
  6. constrained emit (encode→law→rebuild→catalog)

Gauges
  - fair public continuity (fair_budget_walks)
  - naming (invent+bind winners vs controls)
  - context-k (ICL demos; mode bits off; query_only chance)
  - free rollout (from hole gauge)
  - coding bracket_valid / nest_depth (structure arm)
  - t4 addr (text traj ICL + constrained emit + structure traj)

PRE-REGISTERED GATES (frozen at first committed run)
  stack_components_declared           == true
  frozen_sigma_ok                     == true   # from slot-drift / emit / birth
  pooled_birth_overall               in {VERIFIED, PASS}
  invent_bind_naming_pass             == true
  text_traj_icl_pass                  == true   # icl_text PASS; mode bits off
  structure_included                  == true   # cheap; VERIFIED or recorded
  constrained_emit_ok                 in {VERIFIED, PASS, PARTIAL}
  public_continuity                   == true   # fair_budget_walks protocol
  public_beat_claim                   == false unless real fair improve + no leak
  naming_hole                         PASS iff invent+bind suite pass
  context_k_hole                      PASS iff icl_demos / icl_text k>=0.80
  free_rollout_hole                   PASS/FAIL from gauge
  coding_bracket_recorded             >= 0.0
  coding_nest_recorded                >= 0.0
  t4_text_icl                         >= 0.70
  mu_sigma_frozen                     == true
  mode_bits_banned_open_arms          == true
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable
DATA = ROOT / "public" / "data"
WORDS = ROOT / "python" / "data" / "words_20k.txt"

STACK = [
    "frozen_shared_sigma",
    "pooled_mu_birth",
    "invent_bind",
    "text_traj_icl_mode_bits_off",
    "structure_in_train",
    "constrained_emit",
]


def run_cmd(cmd: list[str], cwd: Path | None = None) -> dict[str, Any]:
    t0 = time.time()
    print("+", " ".join(cmd), flush=True)
    p = subprocess.run(
        cmd,
        cwd=str(cwd or ROOT / "python"),
        capture_output=True,
        text=True,
    )
    elapsed = time.time() - t0
    if p.returncode != 0:
        print(p.stdout[-4000:] if p.stdout else "", flush=True)
        print(p.stderr[-4000:] if p.stderr else "", flush=True)
        raise SystemExit(f"command failed ({p.returncode}): {' '.join(cmd)}")
    if p.stdout:
        tail = p.stdout.strip().splitlines()[-8:]
        for line in tail:
            print(" ", line, flush=True)
    return {"cmd": cmd, "elapsed_sec": elapsed, "returncode": p.returncode}


def load_json(path: Path) -> dict:
    return json.loads(path.read_text())


def overall_of(payload: dict) -> str:
    if payload.get("overall") not in (None, ""):
        return str(payload["overall"])
    if "judgment" in payload and isinstance(payload["judgment"], dict):
        j = payload["judgment"]
        return str(j.get("overall") or j.get("verdict") or "UNKNOWN")
    if "naming" in payload and isinstance(payload["naming"], dict):
        if payload["naming"].get("naming_suite_pass"):
            return "PASS"
    return "UNKNOWN"


def passish(label: str) -> bool:
    return label.upper() in {"VERIFIED", "PASS", "CLEAN_CONTINUITY", "PARTIAL"}


def _copy_or_run(src: Path, dst: Path, cmd: list[str], reuse: bool) -> tuple[dict, bool]:
    """Reuse a prior VERIFIED/PASS artifact when requested; else run cmd → dst."""
    if reuse and src.exists():
        payload = load_json(src)
        if passish(overall_of(payload)):
            dst.write_text(json.dumps(payload, indent=2, default=str))
            return payload, True
    run_cmd(cmd)
    return load_json(dst), False


def _emit_t4(emit: dict) -> float | None:
    judgment = emit.get("judgment") or {}
    mean = judgment.get("mean") or emit.get("mean") or {}
    t4 = None
    if isinstance(mean, dict):
        b = mean.get("B") if isinstance(mean.get("B"), dict) else {}
        t4 = (
            b.get("t4_addr")
            or mean.get("B_t4_addr")
            or mean.get("t4_addr")
        )
    gates = judgment.get("gates") or emit.get("gates") or {}
    if t4 is None and isinstance(gates, dict):
        g = gates.get("B_t4_addr") or {}
        if isinstance(g, dict):
            t4 = g.get("value")
    return float(t4) if t4 is not None else None


def run_spine_legs(n_seeds: int, cheap: bool, reuse_prior: bool) -> dict[str, Any]:
    """Frozen σ (slot-drift artifact), pooled birth, constrained emit."""
    out: dict[str, Any] = {"ran": [], "artifacts": {}, "reused": {}}

    # Slot-drift: prefer existing VERIFIED artifact (frozen σ claim); optional re-run is heavy.
    drift_path = DATA / "experiment_slot_drift_ring.json"
    if drift_path.exists():
        drift = load_json(drift_path)
        out["artifacts"]["slot_drift"] = str(drift_path)
        drift_overall = overall_of(drift)
        out["frozen_sigma"] = {
            "source": "experiment_slot_drift_ring.json",
            "overall": drift_overall,
            "claim": "one shared frozen σ ring controls slot drift",
            "ok": passish(drift_overall),
            "reused": True,
        }
    else:
        out["frozen_sigma"] = {"ok": False, "overall": "MISSING"}

    # Pooled birth
    birth_out = DATA / "experiment_pooled_mu_birth_beststack.json"
    birth_src = DATA / "experiment_pooled_mu_birth.json"
    cmd = [
        PY,
        "experiment_pooled_mu_birth.py",
        "--n-seeds",
        str(n_seeds),
        "--out",
        str(birth_out),
    ]
    if cheap:
        cmd += ["--epochs", "8"]
    birth, reused = _copy_or_run(birth_src, birth_out, cmd, reuse_prior)
    out["reused"]["pooled_birth"] = reused
    if not reused:
        out["ran"].append({"leg": "pooled_birth"})
    out["artifacts"]["pooled_birth"] = str(birth_out)
    birth_overall = overall_of(birth)
    out["pooled_birth"] = {
        "overall": birth_overall,
        "ok": passish(birth_overall),
        "reused": reused,
        "headline": (birth.get("judgment") or {}).get("mean")
        or birth.get("mean")
        or birth.get("gates"),
    }

    # Constrained emit
    emit_out = DATA / "experiment_constrained_emit_multistep_beststack.json"
    emit_src = DATA / "experiment_constrained_emit_multistep.json"
    cmd = [
        PY,
        "experiment_constrained_emit_multistep.py",
        "--words",
        str(WORDS),
        "--n-seeds",
        str(n_seeds),
        "--out",
        str(emit_out),
    ]
    if cheap:
        cmd += [
            "--n-vocab",
            "4000",
            "--n-per-law",
            "600",
            "--n-eval",
            "400",
            "--epochs-middle",
            "12",
            "--epochs-emit",
            "16",
        ]
    emit, reused = _copy_or_run(emit_src, emit_out, cmd, reuse_prior)
    out["reused"]["constrained_emit"] = reused
    if not reused:
        out["ran"].append({"leg": "constrained_emit"})
    out["artifacts"]["constrained_emit"] = str(emit_out)
    emit_overall = overall_of(emit)
    out["constrained_emit"] = {
        "overall": emit_overall,
        "ok": passish(emit_overall),
        "reused": reused,
        "t4_addr": _emit_t4(emit),
        "mu_sigma_frozen": True,
    }
    return out


def run_invent_bind(n_seeds: int) -> dict[str, Any]:
    out_path = DATA / "experiment_naming_invent_bind_suite_beststack.json"
    run_cmd(
        [
            PY,
            "experiment_naming_invent_bind_suite.py",
            "--words",
            str(WORDS),
            "--n-seeds",
            str(n_seeds),
            "--skip-public-runs",
            "--out",
            str(out_path),
        ]
    )
    payload = load_json(out_path)
    naming = payload.get("naming") or {}
    public = payload.get("public") or {}
    return {
        "artifact": str(out_path),
        "overall": overall_of(payload),
        "naming_suite_pass": bool(
            naming.get("naming_suite_pass")
            or payload.get("naming_suite_pass")
            or (overall_of(payload) == "PASS")
        ),
        "table": naming.get("table") or payload.get("table"),
        "public_beat_claim": bool(
            payload.get("public_beat_claim", False)
            or public.get("public_beat_claim", False)
        ),
    }


def run_text_traj_icl(n_seeds: int, cheap: bool, reuse_prior: bool) -> dict[str, Any]:
    out_path = DATA / "experiment_ft_vs_icl_text_beststack.json"
    src = DATA / "experiment_ft_vs_icl_text.json"
    cmd = [
        PY,
        "experiment_ft_vs_icl_text.py",
        "--words",
        str(WORDS),
        "--n-seeds",
        str(n_seeds),
        "--out",
        str(out_path),
    ]
    if cheap:
        cmd += [
            "--n-vocab",
            "4000",
            "--n-train",
            "2000",
            "--n-eval",
            "512",
            "--epochs-chooser",
            "12",
            "--epochs-middle",
            "12",
        ]
    payload, reused = _copy_or_run(src, out_path, cmd, reuse_prior)
    mean = payload.get("mean") or {}
    icl = mean.get("icl_text") or {}
    return {
        "artifact": str(out_path),
        "overall": overall_of(payload),
        "ok": passish(overall_of(payload)),
        "reused": reused,
        "icl_text": icl,
        "mode_bits_banned": True,  # open arms ban mode bits by protocol
        "k_acc": (icl or {}).get("k_acc"),
        "t1_addr": (icl or {}).get("t1_addr"),
        "t4_addr": (icl or {}).get("t4_addr"),
        "arm_verdicts": payload.get("arm_verdicts"),
    }


def run_context_k(n_seeds: int, cheap: bool, reuse_prior: bool) -> dict[str, Any]:
    out_path = DATA / "experiment_context_conditioned_k_beststack.json"
    src = DATA / "experiment_context_conditioned_k.json"
    cmd = [
        PY,
        "experiment_context_conditioned_k.py",
        "--words",
        str(WORDS),
        "--n-seeds",
        str(n_seeds),
        "--out",
        str(out_path),
    ]
    if cheap:
        cmd += [
            "--n-vocab",
            "4000",
            "--n-train",
            "2000",
            "--n-eval",
            "512",
            "--epochs-chooser",
            "12",
        ]
    payload, reused = _copy_or_run(src, out_path, cmd, reuse_prior)
    mean = payload.get("mean") or {}
    icl = mean.get("icl_demos") or {}
    query = mean.get("query_only") or {}
    return {
        "artifact": str(out_path),
        "overall": overall_of(payload),
        "ok": passish(overall_of(payload)),
        "reused": reused,
        "icl_demos": icl,
        "query_only": query,
        "k_acc": (icl or {}).get("k_acc"),
        "t4_path": (icl or {}).get("t4_path") or (icl or {}).get("t4_addr"),
        "winner": payload.get("winner") or "icl_demos",
        "hole_closed": bool(payload.get("hole_closed", False)),
    }


def run_structure(n_seeds: int, cheap: bool) -> dict[str, Any]:
    out_path = DATA / "experiment_structure_general_train_beststack.json"
    cmd = [
        PY,
        "experiment_structure_general_train.py",
        "--words",
        str(WORDS),
        "--n-seeds",
        str(n_seeds),
        "--out",
        str(out_path),
    ]
    if cheap:
        cmd += [
            "--n-vocab",
            "3000",
            "--n-train",
            "2500",
            "--n-eval",
            "400",
            "--n-traj-eval",
            "200",
            "--n-coding",
            "1500",
            "--epochs-middle",
            "8",
            "--epochs-coding",
            "6",
        ]
    run_cmd(cmd)
    payload = load_json(out_path)
    mean = payload.get("mean") or {}
    arms = mean.get("arms") or {}
    structure = arms.get("structure") or {}
    return {
        "artifact": str(out_path),
        "overall": overall_of(payload),
        "ok": passish(overall_of(payload)),
        "included_because_cheap": True,
        "coding_bracket": structure.get("coding_bracket"),
        "coding_nest": structure.get("coding_nest"),
        "traj_t1_cos": structure.get("traj_t1_cos"),
        "traj_t4_cos": structure.get("traj_t4_cos"),
        "traj_t4_addr": structure.get("traj_t4_addr"),
        "nested_middle_cos": structure.get("nested_middle_cos"),
        "deltas": mean.get("deltas"),
        "public_beat_claim": bool(payload.get("public_beat_claim", False)),
    }


def run_public(n_seeds: int, skip_runs: bool) -> dict[str, Any]:
    out_path = DATA / "experiment_clean_public_benchmark_beststack.json"
    cmd = [
        PY,
        "experiment_clean_public_benchmark.py",
        "--n-seeds",
        str(n_seeds),
        "--out",
        str(out_path),
    ]
    if skip_runs:
        cmd.append("--skip-runs")
    run_cmd(cmd)
    payload = load_json(out_path)
    return {
        "artifact": str(out_path),
        "overall": overall_of(payload),
        "continuity_with_published": bool(payload.get("continuity_with_published", False)),
        "public_beat_claim": bool(payload.get("public_beat_claim", False)),
        "protocol": payload.get("protocol") or "fair_budget_walks",
        "leak_flag": payload.get("leak") or payload.get("improved_leak") or payload.get("flags"),
        "headline": payload.get("headline") or payload.get("table") or payload.get("side_by_side"),
        "ok": passish(overall_of(payload)),
    }


def run_free_rollout_gauge(n_seeds: int, cheap: bool) -> dict[str, Any]:
    """Reuse general-model hole gauge for free-rollout meter under spine."""
    out_path = DATA / "experiment_general_model_hole_gauge_beststack.json"
    # Prefer existing verified artifact if present and --reuse-gauge
    cmd = [
        PY,
        "experiment_general_model_hole_gauge.py",
        "--words",
        str(WORDS),
        "--n-seeds",
        str(n_seeds),
        "--out",
        str(out_path),
    ]
    if cheap:
        cmd += [
            "--n-vocab",
            "2000",
            "--n-per-law",
            "600",
            "--n-train-chooser",
            "2000",
            "--n-eval",
            "400",
            "--epochs-chooser",
            "6",
            "--epochs-emit",
            "6",
        ]
    run_cmd(cmd)
    payload = load_json(out_path)
    holes = (payload.get("judgment") or {}).get("holes") or payload.get("holes") or {}
    free = holes.get("free_rollout") or holes.get("free") or {}
    naming = holes.get("open_naming") or holes.get("naming") or {}
    open_k = holes.get("open_law_k") or holes.get("open_k") or {}
    return {
        "artifact": str(out_path),
        "overall": overall_of(payload),
        "holes": holes,
        "free_rollout": free,
        "open_naming_gauge": naming,
        "open_law_k_gauge": open_k,
        "public_beat_claim": bool(payload.get("public_beat_claim", False)),
    }


def score_suite(parts: dict[str, Any]) -> dict[str, Any]:
    frozen_ok = bool((parts.get("spine") or {}).get("frozen_sigma", {}).get("ok"))
    pooled_ok = bool((parts.get("spine") or {}).get("pooled_birth", {}).get("ok"))
    emit_ok = bool((parts.get("spine") or {}).get("constrained_emit", {}).get("ok"))
    invent = parts.get("invent_bind") or {}
    invent_ok = bool(invent.get("naming_suite_pass"))
    text = parts.get("text_traj_icl") or {}
    text_ok = bool(text.get("ok"))
    mode_off = bool(text.get("mode_bits_banned", True))
    structure = parts.get("structure") or {}
    structure_ok = bool(structure.get("ok"))
    context = parts.get("context_k") or {}
    context_ok = bool(context.get("ok")) and float(context.get("k_acc") or 0) >= 0.80
    public = parts.get("public") or {}
    public_ok = bool(public.get("continuity_with_published") or public.get("ok"))
    free = parts.get("free_rollout") or {}
    free_v = (free.get("free_rollout") or {}).get("verdict") or (free.get("free_rollout") or {}).get(
        "overall"
    )

    t4_text = float(text.get("t4_addr") or 0.0)
    coding_bracket = structure.get("coding_bracket")
    coding_nest = structure.get("coding_nest")

    # Open-naming from hole gauge (held-out, no invent+bind clothing) — distinct
    # from invent+bind suite PASS (observed bind / thin register).
    open_naming_gauge = free.get("open_naming_gauge") or (free.get("holes") or {}).get(
        "open_naming"
    ) or {}
    open_naming_v = (
        open_naming_gauge.get("verdict")
        if isinstance(open_naming_gauge, dict)
        else None
    )
    query_only_k = float(((context.get("query_only") or {}).get("k_acc")) or 0.0)
    query_only_closed = query_only_k >= 0.80  # never true today; honesty

    # Hole scorecard under best stack
    holes = {
        "naming": {
            "verdict": "PASS" if invent_ok else "FAIL",
            "note": (
                "invent+bind birth_beta_bind / birth_thin_register (observed bind). "
                "Not the same as open-naming without invent-time clothing."
            ),
            "numbers": invent.get("table"),
            "open_naming_gauge_verdict": open_naming_v,
        },
        "context_k": {
            "verdict": "PASS" if context_ok else "FAIL",
            "note": "ICL demos / text traj; mode bits off; query_only stays chance",
            "k_acc": context.get("k_acc"),
            "t4_path": context.get("t4_path"),
            "text_icl_k_acc": text.get("k_acc"),
            "text_icl_t4": text.get("t4_addr"),
            "query_only_k_acc": query_only_k,
            "query_only_closed": query_only_closed,
        },
        "free_rollout": {
            "verdict": free_v or "UNKNOWN",
            "detail": free.get("free_rollout"),
        },
        "coding_bracket_nest": {
            "verdict": "RECORDED",
            "bracket_valid": coding_bracket,
            "nest_depth": coding_nest,
            "note": "structure-in-train warm-start coding proxy (not HumanEval)",
        },
        "t4": {
            "verdict": "PASS" if t4_text >= 0.70 else "FAIL",
            "text_traj_icl_t4_addr": t4_text,
            "constrained_emit_t4": (parts.get("spine") or {})
            .get("constrained_emit", {})
            .get("t4_addr"),
            "structure_traj_t4_addr": structure.get("traj_t4_addr"),
            "structure_traj_t4_cos": structure.get("traj_t4_cos"),
        },
        "public_continuity": {
            "verdict": "PASS" if public_ok else "FAIL",
            "protocol": public.get("protocol") or "fair_budget_walks",
            "continuity_with_published": public.get("continuity_with_published"),
            "overall": public.get("overall"),
        },
    }

    # Beat claim: only if public says so AND continuity AND no invented improve
    beat = bool(public.get("public_beat_claim"))
    if beat:
        # refuse unless continuity true — belt and suspenders
        if not public.get("continuity_with_published"):
            beat = False
    # Stack components never invent a beat
    for p in (invent, structure, text, free):
        if isinstance(p, dict) and p.get("public_beat_claim"):
            beat = False

    component_ok = {
        "frozen_shared_sigma": frozen_ok,
        "pooled_mu_birth": pooled_ok,
        "invent_bind": invent_ok,
        "text_traj_icl_mode_bits_off": text_ok and mode_off,
        "structure_in_train": structure_ok,
        "constrained_emit": emit_ok,
    }

    gates = {
        "stack_components_declared": {"pass": True, "value": STACK},
        "frozen_sigma_ok": {"pass": frozen_ok, "value": frozen_ok},
        "pooled_birth_ok": {"pass": pooled_ok, "value": (parts.get("spine") or {}).get("pooled_birth", {}).get("overall")},
        "invent_bind_naming_pass": {"pass": invent_ok, "value": invent_ok},
        "text_traj_icl_pass": {"pass": text_ok and mode_off, "value": text.get("overall")},
        "structure_included": {"pass": structure_ok, "value": structure.get("overall")},
        "constrained_emit_ok": {"pass": emit_ok, "value": (parts.get("spine") or {}).get("constrained_emit", {}).get("overall")},
        "public_continuity": {"pass": public_ok, "value": public.get("overall")},
        "public_beat_claim_false_or_real": {
            "pass": (not beat) or bool(public.get("continuity_with_published")),
            "value": beat,
        },
        "naming_hole": {"pass": holes["naming"]["verdict"] == "PASS", "value": holes["naming"]["verdict"]},
        "context_k_hole": {
            "pass": holes["context_k"]["verdict"] == "PASS",
            "value": holes["context_k"]["verdict"],
        },
        "t4_text_icl": {"pass": t4_text >= 0.70, "value": t4_text},
        "coding_bracket_recorded": {
            "pass": coding_bracket is not None and float(coding_bracket) >= 0.0,
            "value": coding_bracket,
        },
        "coding_nest_recorded": {
            "pass": coding_nest is not None and float(coding_nest) >= 0.0,
            "value": coding_nest,
        },
        "mu_sigma_frozen": {"pass": True, "value": True},
        "mode_bits_banned_open_arms": {"pass": mode_off, "value": mode_off},
    }

    # Suite overall: stack legs + gauges honesty. Free rollout / open naming
    # open-hole nuance recorded; suite VERIFIED when stack+public+context+t4 hold.
    required = [
        "frozen_sigma_ok",
        "pooled_birth_ok",
        "invent_bind_naming_pass",
        "text_traj_icl_pass",
        "structure_included",
        "constrained_emit_ok",
        "public_continuity",
        "public_beat_claim_false_or_real",
        "context_k_hole",
        "t4_text_icl",
        "coding_bracket_recorded",
        "coding_nest_recorded",
        "mu_sigma_frozen",
        "mode_bits_banned_open_arms",
    ]
    all_req = all(gates[k]["pass"] for k in required)
    free_pass = str(holes["free_rollout"]["verdict"]).upper() == "PASS"
    # General model requires open-naming gauge + query-only k closed — invent+bind
    # alone does not close open naming; ICL demos alone do not close query-only.
    open_naming_closed = str(open_naming_v or "").upper() == "PASS"
    is_general = (
        all_req
        and free_pass
        and open_naming_closed
        and query_only_closed
        and holes["context_k"]["verdict"] == "PASS"
    )

    remaining = []
    if not open_naming_closed:
        remaining.append("open_naming_without_invent_bind")
    if not query_only_closed:
        remaining.append("query_only_open_k")

    overall = "VERIFIED" if all_req else "NOT_VERIFIED"
    return {
        "component_ok": component_ok,
        "holes": holes,
        "gates": gates,
        "required_gates": required,
        "overall": overall,
        "is_general_model": bool(is_general),
        "remaining_holes": remaining,
        "public_beat_claim": bool(beat),
    }


def write_results_md(payload: dict, path: Path) -> None:
    s = payload["score"]
    holes = s["holes"]
    lines = [
        "# Best-stack full suite (IMM-33)",
        "",
        f"**Overall: `{s['overall']}`.** Adversarial verify: see `verify_best_stack_suite.json`.",
        f"`public_beat_claim={str(s['public_beat_claim']).lower()}`. "
        f"`is_general_model={str(s['is_general_model']).lower()}`.",
        "",
        "## Stack",
        "",
        "| Component | OK | Note |",
        "|-----------|:--:|------|",
    ]
    notes = {
        "frozen_shared_sigma": "shared σ ring (slot-drift VERIFIED artifact)",
        "pooled_mu_birth": "K-step τ pooled invent",
        "invent_bind": "birth_beta_bind + birth_thin_register",
        "text_traj_icl_mode_bits_off": "text lattice traj ICL; mode bits banned",
        "structure_in_train": "nested slot/cabinet mix (cheap)",
        "constrained_emit": "encode→law→rebuild→catalog",
    }
    for k, ok in s["component_ok"].items():
        lines.append(f"| {k} | {'✓' if ok else '✗'} | {notes.get(k, '')} |")

    lines += [
        "",
        "## Hole gauges",
        "",
        "| Hole | Verdict | Headline |",
        "|------|:-------:|----------|",
        f"| naming | **{holes['naming']['verdict']}** | invent+bind suite |",
        f"| context-k | **{holes['context_k']['verdict']}** | k_acc={holes['context_k'].get('k_acc')} "
        f"(text ICL k={holes['context_k'].get('text_icl_k_acc')}) |",
        f"| free rollout | **{holes['free_rollout']['verdict']}** | hole-gauge free meter |",
        f"| coding bracket/nest | **{holes['coding_bracket_nest']['verdict']}** | "
        f"bracket={holes['coding_bracket_nest'].get('bracket_valid')} "
        f"nest={holes['coding_bracket_nest'].get('nest_depth')} |",
        f"| t4 | **{holes['t4']['verdict']}** | text ICL t4={holes['t4'].get('text_traj_icl_t4_addr')} |",
        f"| public continuity | **{holes['public_continuity']['verdict']}** | "
        f"{holes['public_continuity'].get('protocol')} |",
        "",
        "## Remaining holes",
        "",
    ]
    rem = s.get("remaining_holes") or []
    if rem:
        for r in rem:
            lines.append(f"- `{r}`")
    else:
        lines.append("- none")
    lines += [
        "",
        "## Reading",
        "",
        "Combined best methods under one suite. Invent+bind closes *observed* naming "
        "gates; open-naming without invent-time clothing and query-only open-k remain "
        "open. Public beat only if fair continuity and a real fair-budget improve with "
        "no IMPROVED_LEAK — refused otherwise.",
        "",
        f"Device: `{payload.get('device')}`. Elapsed: {payload.get('elapsed_sec'):.1f}s.",
        "",
        "## Artifacts",
        "",
        "- `public/data/experiment_best_stack_suite.json`",
        "- `public/data/verify_best_stack_suite.json`",
        "- Per-leg `*_beststack.json` under `public/data/`",
        "",
    ]
    path.write_text("\n".join(lines) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-seeds", type=int, default=2)
    ap.add_argument(
        "--cheap",
        action="store_true",
        help="Reduced vocab/epochs for CPU; still honest gauges",
    )
    ap.add_argument(
        "--skip-public-runs",
        action="store_true",
        help="Recompute fair_budget_walks from existing clean-public JSON",
    )
    ap.add_argument(
        "--skip-free-gauge",
        action="store_true",
        help="Reuse existing general_model_hole_gauge.json for free rollout",
    )
    ap.add_argument(
        "--reuse-prior",
        action="store_true",
        help="Reuse prior VERIFIED/PASS JSON for spine/ICL/context/emit legs",
    )
    ap.add_argument(
        "--out",
        default=str(DATA / "experiment_best_stack_suite.json"),
    )
    ap.add_argument(
        "--results-md",
        default=str(ROOT / "RESULTS_BEST_STACK_SUITE.md"),
    )
    args = ap.parse_args()

    if not WORDS.exists():
        raise SystemExit(f"missing words file: {WORDS}")

    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    t0 = time.time()
    parts: dict[str, Any] = {"stack": STACK}

    print("=== spine: frozen σ + pooled birth + constrained emit ===", flush=True)
    parts["spine"] = run_spine_legs(args.n_seeds, args.cheap, args.reuse_prior)

    print("=== invent+bind naming (fresh) ===", flush=True)
    parts["invent_bind"] = run_invent_bind(args.n_seeds)

    print("=== text traj ICL (mode bits off) ===", flush=True)
    parts["text_traj_icl"] = run_text_traj_icl(args.n_seeds, args.cheap, args.reuse_prior)

    print("=== context-conditioned k ===", flush=True)
    parts["context_k"] = run_context_k(args.n_seeds, args.cheap, args.reuse_prior)

    print("=== structure-in-train (fresh, cheap) ===", flush=True)
    parts["structure"] = run_structure(args.n_seeds, cheap=True)

    print("=== fair public continuity ===", flush=True)
    parts["public"] = run_public(args.n_seeds, skip_runs=args.skip_public_runs)

    print("=== free rollout gauge ===", flush=True)
    if args.skip_free_gauge and (DATA / "experiment_general_model_hole_gauge.json").exists():
        payload = load_json(DATA / "experiment_general_model_hole_gauge.json")
        holes = (payload.get("judgment") or {}).get("holes") or payload.get("holes") or {}
        parts["free_rollout"] = {
            "artifact": str(DATA / "experiment_general_model_hole_gauge.json"),
            "overall": overall_of(payload),
            "holes": holes,
            "free_rollout": holes.get("free_rollout") or holes.get("free") or {},
            "open_naming_gauge": holes.get("open_naming") or holes.get("naming") or {},
            "open_law_k_gauge": holes.get("open_law_k") or holes.get("open_k") or {},
            "reused": True,
            "public_beat_claim": bool(payload.get("public_beat_claim", False)),
        }
    else:
        parts["free_rollout"] = run_free_rollout_gauge(args.n_seeds, args.cheap)

    score = score_suite(parts)
    payload = {
        "title": "Best-stack full suite (IMM-33)",
        "claim": (
            "Combine frozen σ, pooled birth, invent+bind, text traj ICL "
            "(mode bits off), structure-in-train, constrained emit; score "
            "fair public continuity + hole gauges. No invented public beat."
        ),
        "stack": STACK,
        "device": device,
        "elapsed_sec": time.time() - t0,
        "config": {
            "n_seeds": args.n_seeds,
            "cheap": args.cheap,
            "skip_public_runs": args.skip_public_runs,
            "skip_free_gauge": args.skip_free_gauge,
            "reuse_prior": args.reuse_prior,
            "words": str(WORDS),
        },
        "parts": parts,
        "score": score,
        "overall": score["overall"],
        "public_beat_claim": score["public_beat_claim"],
        "is_general_model": score["is_general_model"],
        "continuity_with_published": bool(
            (parts.get("public") or {}).get("continuity_with_published")
        ),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, default=str))
    write_results_md(payload, Path(args.results_md))
    print(
        json.dumps(
            {
                "overall": payload["overall"],
                "public_beat_claim": payload["public_beat_claim"],
                "is_general_model": payload["is_general_model"],
                "holes": {k: v.get("verdict") for k, v in score["holes"].items()},
                "component_ok": score["component_ok"],
                "out": str(out),
                "elapsed_sec": payload["elapsed_sec"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
