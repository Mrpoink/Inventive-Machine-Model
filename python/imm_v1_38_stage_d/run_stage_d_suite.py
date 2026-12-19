"""Stage D Suite Runner: --smoke (<90s CPU + SIGKILL resume), --phase <D0..D6>, --enqueue."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import signal
import sqlite3
import subprocess
import sys
import time
from typing import Any

import torch

from imm_v1_38_precursor.models_1_38 import enforce_strict_fp32
from imm_v1_38_stage_d import SIGNED_BY_MODEL
from imm_v1_38_stage_d.phase_d0_equalizer import run_phase_d0
from imm_v1_38_stage_d.phase_d1_kinematics import run_phase_d1, run_phase_d1_v2_pretrained
from imm_v1_38_stage_d.phase_d2_d3_d4_chat import (
    run_d2_chat_sft_job,
    run_d3_p3_long_battery,
    run_d4_cross_session_battery,
    run_phase_d2_d3_d4,
    run_phase_d2_d3_d4_v2_pretrained,
)
from imm_v1_38_stage_d.phase_d5_code import run_phase_d5, run_phase_d5_v2_pretrained
from imm_v1_38_stage_d.phase_d6_general_viability import run_phase_d6, run_phase_d6_v2_pretrained
from imm_v1_38_stage_d.pretrained_loader import STAGE_B_DIR

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_OUT_DIR = Path("/tmp/imm_v1_38_stage_d_out")
DEFAULT_PRETRAINED_OUT_DIR = Path("/data/imm_v1_38_stage_d_pretrained_out")
QUEUE_TOOL = REPO_ROOT / "tools" / "imm_gpu_queue.py"
CPA_VENV_PYTHON = Path("/home/mrpoink/Projects/CPA/.venv/bin/python")


def _resolve_cpa_python() -> str:
    exe = Path(sys.executable)
    if exe.exists() and ("CPA" in str(exe) or not CPA_VENV_PYTHON.exists()):
        return str(exe)
    return str(CPA_VENV_PYTHON) if CPA_VENV_PYTHON.exists() else sys.executable


def resolve_device(device_str: str) -> torch.device:
    s = str(device_str or "auto").strip().lower()
    if s == "auto":
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    return torch.device(device_str)


def _d2_resume_worker(args: argparse.Namespace) -> int:
    enforce_strict_fp32()
    dev = torch.device("cpu")
    out_dir = Path(args.out_dir)
    if args.halt_after_step is not None:
        res = run_d2_chat_sft_job(
            "XS_125k",
            "IMM-PureLM",
            "arch5_dft64_2rot1stat_bbarneg_par_l1_tied_p1",
            101,
            out_dir,
            dev,
            n_steps=int(args.steps),
            batch_size=2,
            seq_cap=32,
            fix_l0_ff2_mup=True,
            ckpt_every=int(args.ckpt_every),
            stop_after_step=int(args.halt_after_step),
            resume_from_ckpt=True,
            pg19_eval_seqs=1,
            max_examples=16,
            skip_pg19_eval=True,
        )
        print(f"CKPT_READY_STEP_{res['steps_done']}", flush=True)
        # Wait to be terminated by parent SIGKILL test on this isolated child process
        while True:
            time.sleep(0.5)
    else:
        res = run_d2_chat_sft_job(
            "XS_125k",
            "IMM-PureLM",
            "arch5_dft64_2rot1stat_bbarneg_par_l1_tied_p1",
            101,
            out_dir,
            dev,
            n_steps=int(args.steps),
            batch_size=2,
            seq_cap=32,
            fix_l0_ff2_mup=True,
            ckpt_every=int(args.ckpt_every),
            stop_after_step=None,
            resume_from_ckpt=bool(args.resume),
            pg19_eval_seqs=1,
            max_examples=16,
            skip_pg19_eval=True,
        )
        res.pop("model")
        (out_dir / "worker_result.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    return 0


def run_sigkill_resume_test(out_dir: Path) -> dict[str, Any]:
    """Verify bit-exact resume_loss_diff == 0.0 across an actual SIGKILL preemption."""
    ref_dir = out_dir / "_sigkill_ref"
    res_dir = out_dir / "_sigkill_resumed"
    for d in (ref_dir, res_dir):
        if d.exists():
            for f in d.glob("*"):
                f.unlink()
        d.mkdir(parents=True, exist_ok=True)

    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["OMP_NUM_THREADS"] = "4"
    env["PYTHONPATH"] = str(REPO_ROOT / "python")

    # 1. Uninterrupted 2-step reference
    p_ref = subprocess.run(
        [
            sys.executable,
            "-m",
            "imm_v1_38_stage_d.run_stage_d_suite",
            "--d2-resume-worker",
            "--out-dir",
            str(ref_dir),
            "--steps",
            "2",
            "--ckpt-every",
            "1",
            "--no-resume",
        ],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    del p_ref
    ref_res = json.loads((ref_dir / "worker_result.json").read_text(encoding="utf-8"))

    # 2. Preempted child killed with SIGKILL at step 1
    child = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "imm_v1_38_stage_d.run_stage_d_suite",
            "--d2-resume-worker",
            "--out-dir",
            str(res_dir),
            "--steps",
            "2",
            "--ckpt-every",
            "1",
            "--halt-after-step",
            "1",
        ],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    ready = False
    t_wait0 = time.perf_counter()
    assert child.stdout is not None
    while time.perf_counter() - t_wait0 < 30.0:
        line = child.stdout.readline()
        if "CKPT_READY_STEP_1" in line:
            ready = True
            break
    if not ready:
        child.kill()
        raise RuntimeError("Preemption worker did not reach CKPT_READY_STEP_1")
    os.kill(child.pid, signal.SIGKILL)
    rc_killed = child.wait(timeout=5.0)

    # 3. Resume from ckpt_latest.pt to step 2
    subprocess.run(
        [
            sys.executable,
            "-m",
            "imm_v1_38_stage_d.run_stage_d_suite",
            "--d2-resume-worker",
            "--out-dir",
            str(res_dir),
            "--steps",
            "2",
            "--ckpt-every",
            "1",
        ],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    resumed_res = json.loads((res_dir / "worker_result.json").read_text(encoding="utf-8"))
    ref_losses = [float(x) for x in ref_res["step_losses"]]
    res_losses = [float(x) for x in resumed_res["step_losses"]]
    assert len(ref_losses) == len(res_losses) == 2
    max_diff = 0.0
    for a, b in zip(ref_losses, res_losses):
        d = abs(a - b)
        if d > max_diff:
            max_diff = d
    return {
        "killed_returncode": int(rc_killed),
        "n_steps": 2,
        "checkpoint_step": 1,
        "resume_loss_diff": float(max_diff),
        "ref_losses": ref_losses,
        "resumed_losses": res_losses,
    }


def run_smoke_suite(out_dir: Path) -> dict[str, Any]:
    """Run full CPU-only end-to-end smoke of D0..D5 + SIGKILL atomic resume (< 90s)."""
    enforce_strict_fp32()
    dev = torch.device("cpu")
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    sigkill_res = run_sigkill_resume_test(out_dir)
    d0 = run_phase_d0(out_dir, dev, smoke=True)
    d1 = run_phase_d1(out_dir, dev, smoke=True)
    d234 = run_phase_d2_d3_d4(out_dir, dev, smoke=True)
    d5 = run_phase_d5(out_dir, dev, smoke=True)
    d6 = run_phase_d6(out_dir, dev, smoke=True)
    wall_s = float(time.perf_counter() - t0)

    summary = {
        "schema": "imm_v1_38_stage_d_smoke_summary_v1",
        "signed_by_model": SIGNED_BY_MODEL,
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "device": "cpu",
        "wall_s": wall_s,
        "smoke_max_wall_s": 90.0,
        "within_90s_budget": bool(wall_s < 90.0),
        "resume_loss_diff": float(sigkill_res["resume_loss_diff"]),
        "sigkill_resume": sigkill_res,
        "phases_completed": ["D0", "D1", "D2", "D3", "D4", "D5", "D6"],
        "d0_wall_s": d0["wall_s"],
        "d1_wall_s": d1["wall_s"],
        "d234_wall_s": d234["wall_s"],
        "d5_wall_s": d5["wall_s"],
        "d6_wall_s": d6["wall_s"],
    }
    (out_dir / "stage_d_smoke_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def enqueue_stage_d_jobs(db_path: Path, out_dir: Path) -> dict[str, Any]:
    """Enqueue all Stage-D D0..D5 experiment groups to queue.db with --gpu-pref both-idle."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    py_exe = _resolve_cpa_python()

    help_proc = subprocess.run(
        [py_exe, str(QUEUE_TOOL), "enqueue", "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    has_v2_exp = "--experiment-id" in help_proc.stdout
    has_wave = "--wave-id" in help_proc.stdout
    has_spec = "--spec-json" in help_proc.stdout

    py_path = str(REPO_ROOT / "python")
    specs = [
        ("stage_d__D0_equalizer", "D0_equalizer", "IMMUTABLE_CONFIRMATORY", 90, 9500, 3600, f"PYTHONPATH={py_path} {py_exe} -m imm_v1_38_stage_d.run_stage_d_suite --phase D0 --device auto --out-dir {out_dir}"),
        ("stage_d__D1_kinematics", "D1_kinematics_g1_g2", "IMMUTABLE_CONFIRMATORY", 85, 6500, 1800, f"PYTHONPATH={py_path} {py_exe} -m imm_v1_38_stage_d.run_stage_d_suite --phase D1 --device auto --out-dir {out_dir}"),
        ("stage_d__D2_chat_pilot_m1m", "D2_chat_sft_pilot_m1m", "ADAPTIVE_WAVE", 80, 4500, 1800, f"PYTHONPATH={py_path} {py_exe} -m imm_v1_38_stage_d.run_stage_d_suite --phase D2 --tier M_1M --device auto --out-dir {out_dir}"),
        ("stage_d__D3_p3_long", "D3_p3_long", "IMMUTABLE_CONFIRMATORY", 75, 9500, 3600, f"PYTHONPATH={py_path} {py_exe} -m imm_v1_38_stage_d.run_stage_d_suite --phase D3 --device auto --out-dir {out_dir}"),
        ("stage_d__D4_cross_session", "D4_cross_session", "IMMUTABLE_CONFIRMATORY", 70, 9500, 3600, f"PYTHONPATH={py_path} {py_exe} -m imm_v1_38_stage_d.run_stage_d_suite --phase D4 --device auto --out-dir {out_dir}"),
        ("stage_d__D5_code_sft", "D5_code_sft_eval", "IMMUTABLE_CONFIRMATORY", 65, 9500, 3600, f"PYTHONPATH={py_path} {py_exe} -m imm_v1_38_stage_d.run_stage_d_suite --phase D5 --device auto --out-dir {out_dir}"),
        ("stage_d__D6_general_viability", "D6_general_viability", "IMMUTABLE_CONFIRMATORY", 60, 9500, 3600, f"PYTHONPATH={py_path} {py_exe} -m imm_v1_38_stage_d.run_stage_d_suite --phase D6 --device auto --out-dir {out_dir}"),
    ]

    is_prod_db = db_path.resolve() == Path("/tmp/imm_lab_queue/queue.db").resolve()
    status_args = [] if is_prod_db else ["--status-json", str(db_path.parent / "gpu_queue_status.json")]

    enqueued: list[dict[str, Any]] = []
    for job_id, group_name, mode, prio, vram, est_s, cmd in specs:
        if has_v2_exp:
            subprocess.run(
                [
                    py_exe,
                    str(QUEUE_TOOL),
                    "register-experiment",
                    "--db-path",
                    str(db_path),
                    *status_args,
                    "--experiment-id",
                    group_name,
                    "--title",
                    f"Stage D {group_name}",
                    "--mode",
                    mode,
                ],
                capture_output=True,
                text=True,
                check=False,
            )
        cli = [
            py_exe,
            str(QUEUE_TOOL),
            "enqueue",
            "--db-path",
            str(db_path),
            *status_args,
            "--job-id",
            job_id,
            "--priority",
            str(prio),
            "--vram-mib",
            str(vram),
            "--est-sec",
            str(est_s),
            "--gpu-pref",
            "both-idle",
            "--cmd",
            cmd,
        ]
        if has_v2_exp:
            cli.extend(["--experiment-id", group_name])
        if has_wave:
            cli.extend(["--wave-id", f"{group_name}_w0"])
        if has_spec:
            cli.extend(["--spec-json", json.dumps({"experiment_group": group_name, "mode": mode})])
        proc = subprocess.run(cli, capture_output=True, text=True, check=False)
        enqueued.append(
            {
                "job_id": job_id,
                "experiment_group": group_name,
                "mode": mode,
                "gpu_pref": "both-idle",
                "returncode": int(proc.returncode),
                "stdout": proc.stdout.strip(),
            }
        )

    manifest = {
        "schema": "imm_v1_38_stage_d_enqueue_v1",
        "signed_by_model": SIGNED_BY_MODEL,
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "db_path": str(db_path),
        "jobs": enqueued,
    }
    (out_dir / "stage_d_enqueue_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="IMM v1.38 Stage D Runner")
    parser.add_argument("--smoke", action="store_true", help="Run full CPU-only D0..D6 smoke + SIGKILL resume (<90s)")
    parser.add_argument(
        "--phase",
        choices=["D0", "D1", "D2", "D3", "D4", "D5", "D6", "D1_v2", "D2_v2", "D5_v2", "D6_v2"],
        default=None,
    )
    parser.add_argument("--enqueue", action="store_true", help="Enqueue Stage D jobs into queue.db")
    parser.add_argument("--db", type=Path, default=Path("/tmp/imm_lab_queue/queue.db"))
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--tier", type=str, default="S_250k")
    parser.add_argument("--tiers", type=str, default=None)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--stageb-dir", type=Path, default=None)
    parser.add_argument("--require-pretrained", action="store_true", help="Require read-only Stage-C pretrained checkpoints")
    parser.add_argument("--d2-resume-worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--steps", type=int, default=6, help=argparse.SUPPRESS)
    parser.add_argument("--ckpt-every", type=int, default=2, help=argparse.SUPPRESS)
    parser.add_argument("--halt-after-step", type=int, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--no-resume", dest="resume", action="store_false", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)

    is_v2_phase = bool(args.phase is not None and str(args.phase).endswith("_v2"))
    out_dir = args.out_dir if args.out_dir is not None else (DEFAULT_PRETRAINED_OUT_DIR if is_v2_phase else DEFAULT_OUT_DIR)
    sb_dir = args.stageb_dir if args.stageb_dir is not None else (STAGE_B_DIR if is_v2_phase else None)
    tiers_override = tuple(t.strip() for t in str(args.tiers).split(",") if t.strip()) if args.tiers else None

    if args.d2_resume_worker:
        args.out_dir = out_dir
        return _d2_resume_worker(args)
    if args.enqueue:
        rep = enqueue_stage_d_jobs(args.db, out_dir)
        print(f"ENQUEUED {len(rep['jobs'])} Stage-D jobs to {args.db}")
        return 0
    if args.smoke:
        rep = run_smoke_suite(out_dir)
        print(
            f"STAGE_D_SMOKE PASS={rep['within_90s_budget']} wall_s={rep['wall_s']:.2f} "
            f"resume_loss_diff={rep['resume_loss_diff']:.6e}"
        )
        return 0 if rep["within_90s_budget"] and rep["resume_loss_diff"] == 0.0 else 1

    dev = resolve_device(args.device)
    if args.phase == "D0":
        run_phase_d0(out_dir, dev, smoke=False)
    elif args.phase == "D1":
        run_phase_d1(
            out_dir,
            dev,
            smoke=False,
            tier=args.tier,
            stageb_dir=sb_dir,
            require_pretrained=bool(args.require_pretrained),
        )
    elif args.phase == "D1_v2":
        run_phase_d1_v2_pretrained(
            out_dir,
            dev,
            stageb_dir=(sb_dir or STAGE_B_DIR),
            require_pretrained=True,
            tiers=(tiers_override or ("M_1M", "L_4M", "XL_10M")),
        )
    elif args.phase == "D2_v2":
        run_phase_d2_d3_d4_v2_pretrained(
            out_dir,
            dev,
            stageb_dir=(sb_dir or STAGE_B_DIR),
            require_pretrained=True,
            tiers=(tiers_override or ("M_1M", "XL_10M", "XXL_30M")),
        )
    elif args.phase == "D5_v2":
        run_phase_d5_v2_pretrained(
            out_dir,
            dev,
            stageb_dir=(sb_dir or STAGE_B_DIR),
            require_pretrained=True,
            tiers=(tiers_override or ("M_1M", "XL_10M", "XXL_30M")),
        )
    elif args.phase == "D6_v2":
        run_phase_d6_v2_pretrained(
            out_dir,
            dev,
            stageb_dir=(sb_dir or STAGE_B_DIR),
            require_pretrained=True,
            tiers=(tiers_override or ("M_1M", "XL_10M", "XXL_30M")),
        )
    elif args.phase in ("D2", "D3", "D4"):
        if args.phase == "D2":
            run_phase_d2_d3_d4(
                out_dir,
                dev,
                smoke=False,
                tier=args.tier,
                stageb_dir=sb_dir,
                require_pretrained=bool(args.require_pretrained),
            )
        else:
            from imm_v1_38_precursor.models_1_38 import build_v138_model

            m = build_v138_model("arch5_dft64_2rot1stat_bbarneg_par_l1_tied_p1", tier_name=args.tier, device=dev)
            if args.phase == "D3":
                r = run_d3_p3_long_battery(m, "IMM-PureLM", dev)
                (out_dir / "phase_d3_report.json").write_text(json.dumps(r, indent=2) + "\n", encoding="utf-8")
            else:
                r = run_d4_cross_session_battery(m, "IMM-PureLM", out_dir / "d4_sessions", dev)
                (out_dir / "phase_d4_report.json").write_text(json.dumps(r, indent=2) + "\n", encoding="utf-8")
    elif args.phase == "D5":
        run_phase_d5(
            out_dir,
            dev,
            smoke=False,
            tier=args.tier,
            stageb_dir=sb_dir,
            require_pretrained=bool(args.require_pretrained),
        )
    elif args.phase == "D6":
        d6_sb_dir = sb_dir if args.require_pretrained else (sb_dir or STAGE_B_DIR)
        run_phase_d6(
            out_dir,
            dev,
            smoke=False,
            stageb_dir=d6_sb_dir,
            require_pretrained=bool(args.require_pretrained),
        )
    else:
        parser.print_help()
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
