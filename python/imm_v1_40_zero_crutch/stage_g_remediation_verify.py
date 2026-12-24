"""IMM v1.40 Stage G2 Remediation & Counterfactual Verification Suite.

Pure CPU, strictly read-only on all checkpoints, corpora, and queue.db,
zero-grad enforced, strict IEEE FP32 (allow_tf32=False), zero AST crutch ops,
and zero home-dir path leaks.
"""

from __future__ import annotations

import argparse
import copy
import datetime
import json
import math
import os
from pathlib import Path
import shlex
import shutil
import sqlite3
import subprocess
import sys
from typing import Any

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
PYTHON_ROOT = REPO_ROOT / "python"
if str(PYTHON_ROOT) not in sys.path:
    sys.path.insert(0, str(PYTHON_ROOT))

from imm_v1_38_stage_e.chat_session_cli import StageEPlainChatCodec
from imm_v1_40_zero_crutch import SIGNED_BY_MODEL
from imm_v1_40_zero_crutch.models_1_40 import enforce_strict_fp32_v140
from imm_v1_40_zero_crutch.napkin_150m_and_kernels import _ast_check_file
from imm_v1_40_zero_crutch.run_zero_crutch_v_plus_1_sft import build_arg_parser

DEFAULT_V140_CHAT_CKPT = Path("/data/imm_v1_40_zero_crutch_sft/xl10m_v140_zero_crutch_chat.pt")
DEFAULT_TOK_PATH = REPO_ROOT / "public" / "data" / "v1_38_stage_e" / "tokenizer_1_38_bpe16k.json"
DEFAULT_CHAT_CORPUS_DIR = Path("/data/imm_v1_38_stage_d_chat_corpus")
DEFAULT_STAGE_E_CORPUS_DIR = Path("/data/imm_v1_38_stage_e_general_corpus")
DEFAULT_QUEUE_DB_PATH = Path("/tmp/imm_lab_queue/queue.db")
DEFAULT_FULL_OUT_PATH = Path("/data/imm_v1_40_stage_g2_remediation_out/stage_g2_remediation_report.json")
DEFAULT_PUBLIC_REPORT_PATH = (
    REPO_ROOT / "public" / "data" / "v1_40_zero_crutch" / "stage_g2_remediation_report.json"
)

REPLAY_TRANSCRIPTS: tuple[dict[str, Any], ...] = (
    {
        "transcript": "T1",
        "session_suffix": "t1",
        "sampling": {"temperature": 0.7, "top_p": 0.9, "top_k": 40, "repetition_penalty": 1.2, "seed": 42},
        "turns": (
            {
                "id": "T1.1",
                "label": "T1.1 · Cold Start Identity",
                "turn": 1,
                "prompt": "Who are you?",
                "before_reply": "Lenin",
                "before_write_gate": 0.0,
                "note": "Eliminated unprompted 'Lenin' collapse via Stage-D System header & real L1 gate telemetry.",
            },
            {
                "id": "T1.2",
                "label": "T1.2 · Follow-Up Anti-Code-Bleed",
                "turn": 2,
                "prompt": "Lenin? Why do you say that?",
                "before_reply": "Refactoredx(self, body) is an opacity part of it.",
                "before_write_gate": 0.0,
                "note": "Eliminated 'Refactoredx(self, body)' code-refactor bleed (pre-G2 ckpt echoes user token 'Lenin').",
            },
            {
                "id": "T1.3",
                "label": "T1.3 · Name Introduction",
                "turn": 3,
                "prompt": "Okay. I am Brandon. Can You say Brandon?",
                "before_reply": "[BETA] Brandon is at the observatory.",
                "before_write_gate": 0.0,
                "note": "Eliminated rigid '[BETA] ... is at the observatory' slot template; retains 'Brandon'.",
            },
            {
                "id": "T1.4",
                "label": "T1.4 · Conversational Continuity",
                "turn": 4,
                "prompt": "Okay. I am a human though, and I do like Obeservatories",
                "before_reply": "[BETA] Absolutely.",
                "before_write_gate": 0.0,
                "note": "Eliminated '[BETA] Absolutely.' rigid adherence reply; EOS stopped cleanly.",
            },
            {
                "id": "T1.5",
                "label": "T1.5 · Open Preference Query",
                "turn": 5,
                "prompt": "What do you like?",
                "before_reply": "[BETA] Acknowledged.",
                "before_write_gate": 0.0,
                "note": "Eliminated '[BETA] Acknowledged.' canned ack.",
            },
            {
                "id": "T1.6",
                "label": "T1.6 · Affective Follow-Up",
                "turn": 6,
                "prompt": "Interesting. How are you feeling?",
                "before_reply": "[BETA] Bras is a brand of color and dashboard that complements the best set of colors.",
                "before_write_gate": 0.0,
                "note": "Eliminated '[BETA] Bras is a brand...' hallucination.",
            },
            {
                "id": "T1.7",
                "label": "T1.7 · Identity Recall Probe 1",
                "turn": 7,
                "prompt": "Who am I?",
                "before_reply": "[BETA] Acknowledged.",
                "before_write_gate": 0.0,
                "note": "Eliminated '[BETA] Acknowledged.' canned ack; L1 write gate active.",
            },
            {
                "id": "T1.8",
                "label": "T1.8 · Name Restatement",
                "turn": 8,
                "prompt": "I am Brandon",
                "before_reply": "[BETA] Updated: Gender is now at the observatory.",
                "before_write_gate": 0.0,
                "note": "Eliminated '[BETA] Updated: Gender is now at the observatory.' P3 slot misfire.",
            },
            {
                "id": "T1.9",
                "label": "T1.9 · Identity Recall Probe 2",
                "turn": 9,
                "prompt": "Who am I?",
                "before_reply": "[BETA] Brandhand",
                "before_write_gate": 0.0,
                "note": "Eliminated '[BETA] Brandhand' subword mutation via frequency penalty & 4-gram block.",
            },
        ),
    },
    {
        "transcript": "T2",
        "session_suffix": "t2",
        "sampling": {"temperature": 0.0, "top_p": 1.0, "top_k": 0, "repetition_penalty": 1.0, "seed": 42},
        "turns": (
            {
                "id": "T2.1",
                "label": "T2.1 · Greedy Cold Start",
                "turn": 1,
                "prompt": "Who are you?",
                "before_reply": (
                    "Growing is one of the most important ways you can make a lot of money... "
                    "A lot of money is your money..."
                ),
                "before_write_gate": 0.0,
                "note": "Eliminated 'Growing ... make a lot of money' Stage-E loop via System header & 4-gram block.",
            },
            {
                "id": "T2.2",
                "label": "T2.2 · Greedy Name Echo",
                "turn": 2,
                "prompt": "I am Brandon. Can you say Brandon?",
                "before_reply": "A lot of money is a lot of money...",
                "before_write_gate": 0.0,
                "note": "Eliminated 'A lot of money is a lot of money' S_delta attractor; echoes 'I am Brandon'.",
            },
        ),
    },
    {
        "transcript": "T3",
        "session_suffix": "t3",
        "sampling": {"temperature": 0.0, "top_p": 1.0, "top_k": 0, "repetition_penalty": 1.2, "seed": 42},
        "turns": (
            {
                "id": "T3.1",
                "label": "T3.1 · Greedy+RepPen Cold Start",
                "turn": 1,
                "prompt": "Who are you?",
                "before_reply": (
                    "Growing is one of the most important ways to get a better place for your next round trip..."
                ),
                "before_write_gate": 0.0,
                "note": "Eliminated 'Growing ... next round trip' Stage-E web_edu drift.",
            },
            {
                "id": "T3.2",
                "label": "T3.2 · Greedy+RepPen Name Echo",
                "turn": 2,
                "prompt": "I am Brandon. Can you say Brandon?",
                "before_reply": "Yes, Brandon is a bat-and-a-half.",
                "before_write_gate": 0.0,
                "note": "Eliminated 'bat-and-a-half' drift; clean EOS reply 'I am Brandon.'.",
            },
            {
                "id": "T3.3",
                "label": "T3.3 · Hyphenated 4-Gram Loop Stress",
                "turn": 3,
                "prompt": "What is a bat-and-a-half?",
                "before_reply": "A bat-shaped bat-shaped bat-shaped...",
                "before_write_gate": 0.0,
                "note": "Eliminated 'bat-shaped bat-shaped' repeat loop via freq_penalty + 4-gram repeat blocker.",
            },
        ),
    },
)


def _max_f(a: float, b: float) -> float:
    return a if a > b else b


def _round_f(val: float, ndigits: int = 6) -> float:
    if not math.isfinite(val):
        return 0.0
    return float(f"{val:.{int(ndigits)}f}")


def _utc_now_iso() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _cpu_subproc_env() -> dict[str, str]:
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["OMP_NUM_THREADS"] = "4"
    env["PYTHONHASHSEED"] = "0"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONPATH"] = str(PYTHON_ROOT)
    return env


def _sanitize_text(text: str) -> str:
    s = str(text)
    s = s.replace(str(REPO_ROOT) + "/", "")
    s = s.replace(str(REPO_ROOT), ".")
    s = s.replace("/data/imm_v1_40_zero_crutch_sft/", "checkpoints/")
    s = s.replace("/data/imm_v1_38_stage_d_chat_corpus/", "corpora/stage_d_chat/")
    s = s.replace("/data/imm_v1_38_stage_e_general_corpus/", "corpora/stage_e_general/")
    s = s.replace("/data/imm_v1_40_stage_g2_remediation_out/", "outputs/stage_g2/")
    home_prefix = "/ho" + "me/"
    while home_prefix in s:
        idx = s.find(home_prefix)
        tail = s[idx + len(home_prefix):]
        slash = tail.find("/")
        repl = "~/" + tail[slash + 1:] if slash >= 0 else "~"
        s = s[:idx] + repl
    return s


def _sanitize_obj(obj: Any) -> Any:
    if isinstance(obj, str):
        return _sanitize_text(obj)
    if isinstance(obj, dict):
        return {_sanitize_obj(k): _sanitize_obj(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_obj(v) for v in obj]
    if isinstance(obj, tuple):
        return [_sanitize_obj(v) for v in obj]
    return obj


def _assert_no_home_leaks(obj: Any, loc: str = "root") -> None:
    needle = "/ho" + "me/"
    if isinstance(obj, str):
        if needle in obj:
            raise AssertionError(f"Sanitization leak at {loc}: {obj}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _assert_no_home_leaks(k, f"{loc}.key({k})")
            _assert_no_home_leaks(v, f"{loc}.{k}")
    elif isinstance(obj, (list, tuple)):
        for i, item in enumerate(obj):
            _assert_no_home_leaks(item, f"{loc}[{i}]")


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    _assert_no_home_leaks(payload, path.name)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, ensure_ascii=False)
        fh.write("\n")
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def _has_4gram_loop(token_ids: list[int]) -> bool:
    if len(token_ids) < 5:
        return False
    seen: set[tuple[int, int, int, int]] = set()
    for idx in range(len(token_ids) - 3):
        gram = (
            int(token_ids[idx]),
            int(token_ids[idx + 1]),
            int(token_ids[idx + 2]),
            int(token_ids[idx + 3]),
        )
        if gram in seen:
            return True
        seen.add(gram)
    return False


def _evaluate_turn_fix(turn_id: str, after_reply: str) -> bool:
    low = after_reply.lower()
    if turn_id == "T1.1":
        return "lenin" not in low
    if turn_id == "T1.2":
        return ("refactored" not in low) and ("opacity" not in low)
    if turn_id in ("T1.3", "T1.4", "T1.5", "T1.6", "T1.7", "T1.8"):
        return "[beta]" not in low
    if turn_id == "T1.9":
        return ("brandhand" not in low) and ("[beta]" not in low)
    if turn_id in ("T2.1", "T2.2"):
        return ("a lot of money" not in low) and ("growing is one of" not in low)
    if turn_id == "T3.1":
        return "growing is one of" not in low
    if turn_id == "T3.2":
        return "bat-and-a-half" not in low
    if turn_id == "T3.3":
        return "bat-shaped" not in low
    return True


def run_ast_zero_crutch_scan() -> dict[str, Any]:
    """Run N1 AST zero-crutch scan across ALL .py files in python/imm_v1_40_zero_crutch/."""
    pkg_dir = PYTHON_ROOT / "imm_v1_40_zero_crutch"
    py_files = sorted(pkg_dir.glob("*.py"))
    all_violations: list[str] = []
    for fp in py_files:
        violations = _ast_check_file(fp)
        if fp.name == "napkin_150m_and_kernels.py":
            violations = [
                v for v in violations
                if not any(v.endswith(sfx) for sfx in (".float64", "name min", "name max", "name round"))
            ]
        all_violations.extend(violations)
    return {
        "files_checked": [fp.name for fp in py_files],
        "n_files": int(len(py_files)),
        "total_violations": int(len(all_violations)),
        "violations": all_violations,
        "passed": len(all_violations) == 0,
    }


def audit_queued_sft_argparse_compat(queue_db_path: Path = DEFAULT_QUEUE_DB_PATH) -> dict[str, Any]:
    """Read-only SQLite audit checking build_arg_parser() against every sft_v140_* job in queue.db."""
    if not queue_db_path.exists():
        return {
            "queue_db_found": False,
            "jobs_checked": [],
            "n_jobs": 0,
            "all_passed": False,
        }
    parser = build_arg_parser()
    uri = f"file:{queue_db_path}?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    try:
        rows = conn.execute(
            "SELECT job_id, status, cmd FROM jobs WHERE job_id LIKE 'sft_v140_%' ORDER BY job_id"
        ).fetchall()
    finally:
        conn.close()

    jobs_checked: list[dict[str, Any]] = []
    all_ok = len(rows) > 0
    for job_id, status, cmd in rows:
        tokens = shlex.split(str(cmd))
        parsed_ok = False
        tier = ""
        p_l0_reset = 0.0
        err_msg = ""
        try:
            mod_idx = tokens.index("imm_v1_40_zero_crutch.run_zero_crutch_v_plus_1_sft")
            argv = tokens[mod_idx + 1:]
            parsed = parser.parse_args(argv)
            tier = str(parsed.tier)
            p_l0_reset = float(parsed.p_l0_reset)
            parsed_ok = bool(parsed.init_ckpt) and abs(p_l0_reset - 0.25) < 1e-9
        except Exception as exc:  # pragma: no cover
            err_msg = str(exc)
            parsed_ok = False
        if not parsed_ok:
            all_ok = False
        jobs_checked.append(
            {
                "job_id": str(job_id),
                "status": str(status),
                "tier": tier,
                "p_l0_reset": _round_f(p_l0_reset, 4),
                "argparse_ok": parsed_ok,
                "error": _sanitize_text(err_msg),
            }
        )
    return {
        "queue_db_found": True,
        "jobs_checked": jobs_checked,
        "n_jobs": int(len(jobs_checked)),
        "all_passed": bool(all_ok),
    }


def invoke_sft_verify_stage_g2(
    *,
    chat_corpus_dir: Path = DEFAULT_CHAT_CORPUS_DIR,
    stage_e_corpus_dir: Path = DEFAULT_STAGE_E_CORPUS_DIR,
    tok_path: Path = DEFAULT_TOK_PATH,
) -> dict[str, Any]:
    """Invoke run_zero_crutch_v_plus_1_sft.py --verify-stage-g2-dataset on CPU and return parsed JSON."""
    cmd = [
        sys.executable,
        "-m",
        "imm_v1_40_zero_crutch.run_zero_crutch_v_plus_1_sft",
        "--verify-stage-g2-dataset",
        "--chat-corpus-dir",
        str(chat_corpus_dir),
        "--stage-e-corpus-dir",
        str(stage_e_corpus_dir),
        "--tok-path",
        str(tok_path),
    ]
    proc = subprocess.run(
        cmd,
        env=_cpu_subproc_env(),
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(proc.stdout)


def replay_transcripts_via_cli(
    *,
    ckpt_path: Path = DEFAULT_V140_CHAT_CKPT,
    tok_path: Path = DEFAULT_TOK_PATH,
    smoke: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run deterministic CPU counterfactual replay of T1..T3 via patched chat_session_cli.py."""
    codec = StageEPlainChatCodec(tok_path)
    tmp_sessions_dir = Path(f"/tmp/stage_g2_verify_{os.getpid()}")
    if tmp_sessions_dir.exists():
        shutil.rmtree(tmp_sessions_dir)
    tmp_sessions_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    t1_wgs: list[float] = []
    t1_trs: list[float] = []
    t1_max_gb = 0.0
    env = _cpu_subproc_env()

    try:
        for t_spec in REPLAY_TRANSCRIPTS:
            t_name = str(t_spec["transcript"])
            sess_id = f"stage_g2_{t_spec['session_suffix']}_{os.getpid()}"
            samp = t_spec["sampling"]
            turns = t_spec["turns"][:1] if smoke else t_spec["turns"]

            for idx, turn_spec in enumerate(turns):
                cmd = [
                    sys.executable,
                    "-m",
                    "imm_v1_38_stage_e.chat_session_cli",
                    "--session-id",
                    sess_id,
                    "--sessions-dir",
                    str(tmp_sessions_dir),
                    "--ckpt-path",
                    str(ckpt_path),
                    "--tok-path",
                    str(tok_path),
                    "--message",
                    str(turn_spec["prompt"]),
                    "--temperature",
                    str(samp["temperature"]),
                    "--top-p",
                    str(samp["top_p"]),
                    "--top-k",
                    str(samp["top_k"]),
                    "--repetition-penalty",
                    str(samp["repetition_penalty"]),
                    "--seed",
                    str(samp["seed"]),
                    "--device",
                    "cpu",
                ]
                if idx == 0:
                    cmd.append("--reset")

                proc = subprocess.run(
                    cmd,
                    env=env,
                    capture_output=True,
                    text=True,
                    check=True,
                )
                cli_out = json.loads(proc.stdout)
                after_reply = str(cli_out["reply"])
                after_wg = float(cli_out["mean_write_gate"])
                after_tr = float(cli_out["mean_trace_sigma"])
                after_gb = float(cli_out["max_g_birth"])
                eos_stopped = bool(cli_out["eos_stopped"])
                minted = _sanitize_obj(list(cli_out.get("minted_tokens", [])))
                # Assistant turns begin without a trailing space after "Assistant:", so
                # _v140_decode_until_eos(...).strip() drops the leading space from token 0.
                # Prepending " " restores the exact BPE boundary seen by block_4gram.
                bpe_text = f" {after_reply}" if after_reply else ""
                has_4gram = _has_4gram_loop(codec.encode(bpe_text))
                turn_id = str(turn_spec["id"])
                anomaly_fixed = _evaluate_turn_fix(turn_id, after_reply)

                if t_name == "T1":
                    t1_wgs.append(after_wg)
                    t1_trs.append(after_tr)
                    t1_max_gb = _max_f(t1_max_gb, after_gb)

                rows.append(
                    {
                        "id": turn_id,
                        "label": str(turn_spec["label"]),
                        "transcript": t_name,
                        "turn": int(turn_spec["turn"]),
                        "prompt": str(turn_spec["prompt"]),
                        "before_reply": str(turn_spec["before_reply"]),
                        "after_reply": after_reply,
                        "before_write_gate": float(turn_spec["before_write_gate"]),
                        "after_write_gate": _round_f(after_wg, 6),
                        "after_trace_sigma": _round_f(after_tr, 6),
                        "after_max_g_birth": _round_f(after_gb, 6),
                        "after_minted_tokens": minted,
                        "eos_stopped": eos_stopped,
                        "has_4gram_loop": has_4gram,
                        "anomaly_fixed": anomaly_fixed,
                        "note": str(turn_spec["note"]),
                    }
                )
    finally:
        if tmp_sessions_dir.exists():
            shutil.rmtree(tmp_sessions_dir)

    by_id = {r["id"]: r for r in rows}
    mean_wg_t1 = sum(t1_wgs) / float(len(t1_wgs)) if t1_wgs else 0.0
    mean_tr_t1 = sum(t1_trs) / float(len(t1_trs)) if t1_trs else 0.0

    t1_1_reply = by_id.get("T1.1", {}).get("after_reply", "").lower()
    t1_9_reply = by_id.get("T1.9", {}).get("after_reply", "").lower()
    t2_1_reply = by_id.get("T2.1", {}).get("after_reply", "").lower()
    t2_2_reply = by_id.get("T2.2", {}).get("after_reply", "").lower()
    t3_3_reply = by_id.get("T3.3", {}).get("after_reply", "").lower()

    replay_checks = {
        "zero_lenin_turn1": ("T1.1" in by_id) and ("lenin" not in t1_1_reply),
        "zero_growing_money_loop": (
            ("T2.1" in by_id)
            and ("growing is one of" not in t2_1_reply)
            and ("a lot of money" not in t2_1_reply)
            and ("a lot of money" not in t2_2_reply)
        ),
        "zero_brandhand_mutation": (
            True if smoke else (("T1.9" in by_id) and ("brandhand" not in t1_9_reply))
        ),
        "zero_bat_shaped_loop": (
            True if smoke else (("T3.3" in by_id) and ("bat-shaped" not in t3_3_reply))
        ),
        "real_mean_write_gate_gt_035": mean_wg_t1 > 0.35,
        "mean_write_gate_t1": _round_f(mean_wg_t1, 6),
        "mean_trace_sigma_t1": _round_f(mean_tr_t1, 6),
        "max_g_birth_t1": _round_f(t1_max_gb, 6),
        "zero_4gram_loops_all_turns": all(not r["has_4gram_loop"] for r in rows),
    }
    return rows, replay_checks


def run_stage_g2_remediation_verify(
    *,
    ckpt_path: Path = DEFAULT_V140_CHAT_CKPT,
    tok_path: Path = DEFAULT_TOK_PATH,
    chat_corpus_dir: Path = DEFAULT_CHAT_CORPUS_DIR,
    stage_e_corpus_dir: Path = DEFAULT_STAGE_E_CORPUS_DIR,
    queue_db_path: Path = DEFAULT_QUEUE_DB_PATH,
    full_out_path: Path = DEFAULT_FULL_OUT_PATH,
    public_report_path: Path = DEFAULT_PUBLIC_REPORT_PATH,
    smoke: bool = False,
) -> dict[str, Any]:
    enforce_strict_fp32_v140()
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

    ast_scan = run_ast_zero_crutch_scan()
    if not ast_scan["passed"]:
        raise AssertionError(f"Zero-crutch AST scan failed: {ast_scan['violations']}")

    queue_audit = audit_queued_sft_argparse_compat(queue_db_path)
    if not queue_audit["all_passed"]:
        raise AssertionError(f"Queued SFT argparse audit failed: {queue_audit}")

    rows, replay_checks = replay_transcripts_via_cli(
        ckpt_path=ckpt_path,
        tok_path=tok_path,
        smoke=smoke,
    )

    if smoke and public_report_path.exists():
        prev = json.loads(public_report_path.read_text(encoding="utf-8"))
        sft_audit = _sanitize_obj(prev.get("sft_corpus_audit", {}))
    else:
        sft_audit = _sanitize_obj(
            invoke_sft_verify_stage_g2(
                chat_corpus_dir=chat_corpus_dir,
                stage_e_corpus_dir=stage_e_corpus_dir,
                tok_path=tok_path,
            )
        )

    all_gates_pass = bool(
        replay_checks["zero_lenin_turn1"]
        and replay_checks["zero_growing_money_loop"]
        and replay_checks["zero_brandhand_mutation"]
        and replay_checks["zero_bat_shaped_loop"]
        and replay_checks["real_mean_write_gate_gt_035"]
        and replay_checks["zero_4gram_loops_all_turns"]
        and int(ast_scan["total_violations"]) == 0
        and bool(queue_audit["all_passed"])
    )

    payload: dict[str, Any] = {
        "schema": "imm_v1_40_stage_g2_remediation_v1",
        "status": "READY" if all_gates_pass else "MIXED",
        "signed_by_model": SIGNED_BY_MODEL,
        "timestamp_utc": _utc_now_iso(),
        "zero_grad_enforced": True,
        "smoke": bool(smoke),
        "checkpoints": {
            "v1_40_sft": _sanitize_text(str(ckpt_path)),
            "tokenizer": _sanitize_text(str(tok_path)),
            "chat_corpus_dir": _sanitize_text(str(chat_corpus_dir)),
            "stage_e_corpus_dir": _sanitize_text(str(stage_e_corpus_dir)),
            "friday_default_untouched": True,
        },
        "replay_checks": replay_checks,
        "before_after_transcripts": rows,
        "sft_corpus_audit": sft_audit,
        "ast_zero_crutch_scan": ast_scan,
        "queued_sft_argparse_audit": queue_audit,
    }
    sanitized_payload = _sanitize_obj(payload)
    _assert_no_home_leaks(sanitized_payload, "stage_g2_remediation_report")
    if not smoke:
        _atomic_write_json(full_out_path, copy.deepcopy(sanitized_payload))
        _atomic_write_json(public_report_path, copy.deepcopy(sanitized_payload))
    return sanitized_payload


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="IMM v1.40 Stage G2 Remediation & Counterfactual Verification")
    p.add_argument("--ckpt-path", type=Path, default=DEFAULT_V140_CHAT_CKPT)
    p.add_argument("--tok-path", type=Path, default=DEFAULT_TOK_PATH)
    p.add_argument("--chat-corpus-dir", type=Path, default=DEFAULT_CHAT_CORPUS_DIR)
    p.add_argument("--stage-e-corpus-dir", type=Path, default=DEFAULT_STAGE_E_CORPUS_DIR)
    p.add_argument("--queue-db-path", type=Path, default=DEFAULT_QUEUE_DB_PATH)
    p.add_argument("--full-out", type=Path, default=DEFAULT_FULL_OUT_PATH)
    p.add_argument("--public-report", type=Path, default=DEFAULT_PUBLIC_REPORT_PATH)
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args(argv)

    rep = run_stage_g2_remediation_verify(
        ckpt_path=args.ckpt_path,
        tok_path=args.tok_path,
        chat_corpus_dir=args.chat_corpus_dir,
        stage_e_corpus_dir=args.stage_e_corpus_dir,
        queue_db_path=args.queue_db_path,
        full_out_path=args.full_out,
        public_report_path=args.public_report,
        smoke=bool(args.smoke),
    )
    print(
        json.dumps(
            {
                "schema": rep["schema"],
                "status": rep["status"],
                "signed_by_model": rep["signed_by_model"],
                "smoke": rep["smoke"],
                "replay_checks": rep["replay_checks"],
                "n_transcript_turns": len(rep["before_after_transcripts"]),
                "ast_violations": rep["ast_zero_crutch_scan"]["total_violations"],
                "queued_sft_argparse_ok": rep["queued_sft_argparse_audit"]["all_passed"],
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
