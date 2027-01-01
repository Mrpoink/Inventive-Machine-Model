#!/usr/bin/env python3
"""Zero-dependency SQLite WAL GPU queue for IMM Lab (v1.38 Stage C/D Queue v2).

Enforces latency freeze (Rule A), opposite/idle GPU priority (Rule B),
safe micro-co-tenancy fallback (Rule C), and both-idle deferral (Rule D),
plus Event-Driven Orchestrator-Gated Adaptive Queue v2 (experiments,
HOLD_ALTERING proposals, strict role + HMAC separation, graceful drain).
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import hmac
import json
import math
import os
import re
import select
import shlex
import signal
import sqlite3
import struct
import subprocess
import sys
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SIGNED_BY_MODEL = "Gemini 4 Flash"


def _find_repo_root() -> Path:
    """Locate the CPA repository root containing .venv without following symlinks."""
    here = Path(os.path.abspath(__file__))
    for parent in here.parents:
        venv_py = parent / ".venv" / "bin" / "python"
        if venv_py.exists() or venv_py.is_symlink():
            return parent
    return here.parent.parent


REPO_ROOT = _find_repo_root()
MILESTONE_SFT_JOB_PREFIX = "sft_v140_H150M_milestone_chat_"
MILESTONE_SFT_MAX_VRAM_MIB = 6500

DEFAULT_DB_PATH = Path(
    os.environ.get("IMM_QUEUE_DB_PATH", "/tmp/imm_lab_queue/queue.db")
)
DEFAULT_LOG_DIR = Path(
    os.environ.get("IMM_QUEUE_LOG_DIR", "/tmp/imm_lab_queue/logs")
)
DEFAULT_STATUS_JSON = Path(
    os.environ.get(
        "IMM_QUEUE_STATUS_JSON",
        str(
            Path(__file__).resolve().parent.parent
            / "public"
            / "data"
            / "v1_38_precursor"
            / "gpu_queue_status.json"
        ),
    )
)

VALID_GPU_PREFS = ("opposite-or-idle", "any", "cuda:0", "cuda:1", "both-idle")
VALID_EXPERIMENT_MODES = ("IMMUTABLE_CONFIRMATORY", "ADAPTIVE_WAVE")
VALID_JOB_STATUSES = (
    "QUEUED",
    "RUNNING",
    "DONE",
    "FAILED",
    "BLOCKED_UPSTREAM",
    "HOLD_ALTERING",
    "HOLD_AFTER_STAGE_D",
    "HOLD_COMPARATIVES",
    "STOPPED",
    "CANCELLED",
)
VALID_ENQUEUE_INITIAL_STATUSES = ("QUEUED", "HOLD_AFTER_STAGE_D")
STAGE_E_EXPERIMENT_IDS = (
    "E1_anchor_20x",
    "E1_confirm_20x",
    "E2_zeroshot_general_eval",
)


def is_stage_e_job(experiment_id: str | None, job_id: str | None = None) -> bool:
    """Return True if a job belongs to Stage E (E1_anchor_20x, E1_confirm_20x, E2_zeroshot_general_eval)."""
    eid = str(experiment_id or "").strip().lower()
    jid = str(job_id or "").strip().lower()
    if eid:
        return (
            eid in {"e1_anchor_20x", "e1_confirm_20x", "e2_zeroshot_general_eval"}
            or eid.startswith("e1_")
            or eid.startswith("e2_")
            or "stage_e" in eid
        )
    return jid.startswith("e1_") or jid.startswith("e2_") or jid.startswith("stage_e")

GUI_PROCESS_TOKENS = (
    "antigravity",
    "showtime",
    "xdg-desktop-portal",
    "nautilus",
    "resources",
    "gnome-shell",
    "xorg",
    "xwayland",
    "systemd",
)

ML_CMD_TOKENS = ("python", "imm_", "torch", "pytest", "nvrtc")
FREEZE_CMD_TOKENS = ("napkin_probes", "32k")
COTENANCY_ALLOWED_TOKENS = ("pool_jobs_1_37", "micro_pools_1_37")


class ImmutableExperimentError(PermissionError):
    """Raised when attempting to mutate an IMMUTABLE_CONFIRMATORY experiment."""


class WorkerApprovalForbiddenError(PermissionError):
    """Raised when a non-orchestrator role attempts to approve or reject a mutation."""


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


@dataclass
class ComputeProc:
    gpu_uuid: str
    gpu_index: int | None
    pid: int
    used_memory_mib: int
    cmdline: str
    classification: str  # "desktop_gui" | "queue_self" | "external_ml" | "ignored_low_vram"


@dataclass
class GpuTelemetry:
    index: int
    uuid: str
    utilization_gpu: int
    memory_free_mib: int
    external_ml_procs: list[ComputeProc]
    queue_procs: list[ComputeProc]
    gui_procs: list[ComputeProc]
    other_ignored_procs: list[ComputeProc]


def _read_proc_cmdline(pid: int) -> str:
    path = Path(f"/proc/{pid}/cmdline")
    try:
        raw = path.read_bytes()
    except OSError:
        return ""
    if not raw:
        return ""
    parts = [p.decode("utf-8", errors="replace") for p in raw.split(b"\x00") if p]
    return " ".join(parts).strip()


def _read_proc_pgid(pid: int) -> int | None:
    try:
        return os.getpgid(pid)
    except OSError:
        return None


def _is_desktop_gui(cmdline: str) -> bool:
    if not cmdline:
        return False
    cmd_lower = cmdline.lower()
    try:
        argv = shlex.split(cmdline)
    except ValueError:
        argv = cmdline.split()
    exe_base = os.path.basename(argv[0]).lower() if argv else ""
    arg1_base = os.path.basename(argv[1]).lower() if len(argv) > 1 else ""

    if "showtime" in cmd_lower and (
        "showtime" in exe_base or "showtime" in arg1_base or "/showtime" in cmd_lower
    ):
        return True
    for tok in GUI_PROCESS_TOKENS:
        if tok == "showtime":
            continue
        if tok in exe_base:
            return True
        if tok in ("antigravity", "xdg-desktop-portal", "gnome-shell", "xorg", "xwayland") and tok in cmd_lower:
            return True
        if tok in ("nautilus", "resources", "systemd") and (
            exe_base == tok or f"/{tok}" in cmd_lower or f" {tok}" in cmd_lower
        ):
            return True
    return False


def _is_external_ml(cmdline: str, used_memory_mib: int) -> bool:
    cmd_lower = cmdline.lower()
    if "python" in cmd_lower and "showtime" not in cmd_lower:
        return True
    for tok in ("imm_", "torch", "pytest", "nvrtc"):
        if tok in cmd_lower:
            return True
    return used_memory_mib >= 250


def _classify_proc(
    pid: int,
    cmdline: str,
    used_memory_mib: int,
    queue_pids: set[int],
    queue_pgids: set[int],
) -> str:
    if pid == os.getpid() or pid in queue_pids:
        return "queue_self"
    pgid = _read_proc_pgid(pid)
    if pgid is not None and pgid in queue_pgids:
        return "queue_self"
    if _is_desktop_gui(cmdline):
        return "desktop_gui"
    if _is_external_ml(cmdline, used_memory_mib):
        return "external_ml"
    return "ignored_low_vram"


def _parse_mock_apps_payload(raw_spec: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]] | None]:
    raw_spec = raw_spec.strip()
    if not raw_spec:
        return [], None
    if raw_spec.startswith("{") or raw_spec.startswith("["):
        data = json.loads(raw_spec)
    else:
        data = json.loads(Path(raw_spec).read_text(encoding="utf-8"))
    if isinstance(data, list):
        return data, None
    if isinstance(data, dict):
        return list(data.get("apps", [])), data.get("gpus")
    raise ValueError("Mock apps JSON must be a list or an object with 'apps'.")


def poll_telemetry(
    conn: sqlite3.Connection,
    mock_apps_json: str | None = None,
) -> dict[int, GpuTelemetry]:
    rows = conn.execute(
        "SELECT queue_pid, queue_pgid FROM jobs WHERE status = 'RUNNING'"
    ).fetchall()
    queue_pids = {int(r[0]) for r in rows if r[0] is not None}
    queue_pgids = {int(r[1]) for r in rows if r[1] is not None}

    mock_spec = mock_apps_json
    if mock_spec is None:
        mock_spec = os.environ.get("IMM_QUEUE_MOCK_APPS_JSON")

    mock_apps: list[dict[str, Any]] | None = None
    mock_gpus: list[dict[str, Any]] | None = None
    if mock_spec:
        mock_apps, mock_gpus = _parse_mock_apps_payload(mock_spec)

    gpus: dict[int, GpuTelemetry] = {}
    uuid_to_idx: dict[str, int] = {}

    if mock_gpus is not None:
        for g in mock_gpus:
            idx = int(g["index"])
            g_uuid = str(g.get("uuid", f"MOCK-GPU-{idx}"))
            gpus[idx] = GpuTelemetry(
                index=idx,
                uuid=g_uuid,
                utilization_gpu=int(g.get("utilization_gpu", 0)),
                memory_free_mib=int(g.get("memory_free_mib", 11000)),
                external_ml_procs=[],
                queue_procs=[],
                gui_procs=[],
                other_ignored_procs=[],
            )
            uuid_to_idx[g_uuid] = idx
    else:
        gpu_out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=index,uuid,utilization.gpu,memory.free",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=10,
        )
        for line in gpu_out.strip().splitlines():
            if not line.strip():
                continue
            parts = [p.strip() for p in line.split(",")]
            if len(parts) < 4:
                continue
            idx = int(parts[0])
            g_uuid = parts[1]
            util = int(float(parts[2]))
            mem_free = int(float(parts[3]))
            gpus[idx] = GpuTelemetry(
                index=idx,
                uuid=g_uuid,
                utilization_gpu=util,
                memory_free_mib=mem_free,
                external_ml_procs=[],
                queue_procs=[],
                gui_procs=[],
                other_ignored_procs=[],
            )
            uuid_to_idx[g_uuid] = idx

    raw_apps: list[tuple[str, int | None, int, int, str]] = []
    if mock_apps is not None:
        for item in mock_apps:
            g_idx = item.get("gpu_index")
            g_uuid = str(item.get("gpu_uuid", ""))
            if g_idx is not None:
                g_idx = int(g_idx)
                if not g_uuid and g_idx in gpus:
                    g_uuid = gpus[g_idx].uuid
            elif g_uuid in uuid_to_idx:
                g_idx = uuid_to_idx[g_uuid]
            pid = int(item.get("pid", 999000))
            mem = int(item.get("used_memory_mib", item.get("used_memory", 0)))
            cmd = str(item.get("cmdline", ""))
            raw_apps.append((g_uuid, g_idx, pid, mem, cmd))
    else:
        apps_out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-compute-apps=gpu_uuid,pid,used_memory",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=10,
        )
        for line in apps_out.strip().splitlines():
            if not line.strip():
                continue
            parts = [p.strip() for p in line.split(",")]
            if len(parts) < 3:
                continue
            g_uuid = parts[0]
            pid = int(parts[1])
            mem_str = parts[2]
            mem = 0 if mem_str in ("[N/A]", "N/A", "") else int(float(mem_str))
            g_idx = uuid_to_idx.get(g_uuid)
            cmd = _read_proc_cmdline(pid)
            raw_apps.append((g_uuid, g_idx, pid, mem, cmd))

    for g_uuid, g_idx, pid, mem, cmd in raw_apps:
        if g_idx is None or g_idx not in gpus:
            continue
        cls = _classify_proc(pid, cmd, mem, queue_pids, queue_pgids)
        proc = ComputeProc(
            gpu_uuid=g_uuid,
            gpu_index=g_idx,
            pid=pid,
            used_memory_mib=mem,
            cmdline=cmd,
            classification=cls,
        )
        gpu = gpus[g_idx]
        if cls == "external_ml":
            gpu.external_ml_procs.append(proc)
        elif cls == "queue_self":
            gpu.queue_procs.append(proc)
        elif cls == "desktop_gui":
            gpu.gui_procs.append(proc)
        else:
            gpu.other_ignored_procs.append(proc)

    return gpus


def check_rule_a_freeze(gpus: dict[int, GpuTelemetry]) -> str | None:
    for gpu in gpus.values():
        for proc in gpu.external_ml_procs:
            cmd_lower = proc.cmdline.lower()
            for tok in FREEZE_CMD_TOKENS:
                if tok in cmd_lower:
                    return (
                        f"Rule A latency freeze: GPU {gpu.index} PID {proc.pid} "
                        f"matches '{tok}' ({proc.cmdline})"
                    )
    return None


def _pref_allows_gpu(gpu_pref: str, gpu_idx: int) -> bool:
    if gpu_pref == "cuda:0":
        return gpu_idx == 0
    if gpu_pref == "cuda:1":
        return gpu_idx == 1
    return gpu_pref in ("opposite-or-idle", "any", "both-idle")


def _all_procs_are_cotenancy_pool(procs: list[ComputeProc]) -> bool:
    if not procs:
        return False
    for proc in procs:
        cmd_lower = proc.cmdline.lower()
        if not any(tok in cmd_lower for tok in COTENANCY_ALLOWED_TOKENS):
            return False
    return True


def select_gpu_for_job(
    job: sqlite3.Row,
    gpus: dict[int, GpuTelemetry],
    busy_gpu_indices: set[int] | None = None,
) -> tuple[int | None, str, str]:
    """Return (gpu_index, mode, reason).

    mode is one of: 'rule_b_idle', 'rule_c_cotenant', 'deferred', 'blocked'.
    """
    busy = busy_gpu_indices or set()
    gpu_pref = str(job["gpu_pref"])
    vram_mib = int(job["vram_mib"])
    est_sec = int(job["est_sec"])
    req_free = max(vram_mib + 2048, 6144)

    total_external_ml = sum(len(g.external_ml_procs) for g in gpus.values())
    if gpu_pref == "both-idle" and total_external_ml > 0:
        return None, "deferred", "Rule D: waiting for 0 external ML procs on BOTH GPUs"

    # Rule B: idle GPU priority
    rule_b_candidates: list[GpuTelemetry] = []
    for idx in sorted(gpus.keys()):
        g = gpus[idx]
        if idx in busy or len(g.queue_procs) > 0:
            continue
        if not _pref_allows_gpu(gpu_pref, idx):
            continue
        if len(g.external_ml_procs) == 0 and g.memory_free_mib >= req_free:
            rule_b_candidates.append(g)

    if rule_b_candidates:
        rule_b_candidates.sort(key=lambda g: (-g.memory_free_mib, g.index))
        chosen = rule_b_candidates[0]
        return chosen.index, "rule_b_idle", (
            f"Rule B: GPU {chosen.index} has 0 external ML procs and "
            f"{chosen.memory_free_mib} MiB free >= {req_free} MiB"
        )

    if gpu_pref == "both-idle":
        return None, "deferred", "Rule D: no idle GPU with required free VRAM"

    # Rule C: safe micro-co-tenancy fallback
    if len(gpus) >= 2 and all(len(g.external_ml_procs) > 0 for g in gpus.values()):
        both_are_pool = all(
            _all_procs_are_cotenancy_pool(g.external_ml_procs) for g in gpus.values()
        )
        if both_are_pool and vram_mib <= 1800 and est_sec <= 120:
            cotenant_candidates: list[GpuTelemetry] = []
            for idx in sorted(gpus.keys()):
                g = gpus[idx]
                if idx in busy or len(g.queue_procs) > 0:
                    continue
                if not _pref_allows_gpu(gpu_pref, idx):
                    continue
                if g.memory_free_mib >= 7500 and g.utilization_gpu <= 55:
                    cotenant_candidates.append(g)
            if cotenant_candidates:
                cotenant_candidates.sort(
                    key=lambda g: (g.utilization_gpu, -g.memory_free_mib, g.index)
                )
                chosen = cotenant_candidates[0]
                return chosen.index, "rule_c_cotenant", (
                    f"Rule C candidate: GPU {chosen.index} util={chosen.utilization_gpu}% "
                    f"<= 55%, free={chosen.memory_free_mib} MiB >= 7500 MiB"
                )

    if gpu_pref in ("cuda:0", "cuda:1"):
        target_idx = int(gpu_pref.split(":")[1])
        g = gpus.get(target_idx)
        if g and len(g.external_ml_procs) > 0:
            return None, "deferred", f"Waiting for {gpu_pref} external ML procs to clear"

    return None, "blocked", "No eligible GPU satisfies Rule B or Rule C"


def _db_file_path(conn: sqlite3.Connection) -> Path:
    row = conn.execute("PRAGMA database_list").fetchone()
    return Path(str(row[2]))


def _event_signal_path(db_path: Path) -> Path:
    return db_path.parent / "mutation_event.seq"


def _touch_mutation_event(db_path: Path) -> int:
    sig_path = _event_signal_path(db_path)
    sig_path.parent.mkdir(parents=True, exist_ok=True)
    prev = 0
    if sig_path.exists():
        try:
            prev = int(sig_path.read_text(encoding="utf-8").strip().splitlines()[0])
        except Exception:
            prev = 0
    nxt = prev + 1
    tmp = sig_path.with_suffix(".seq.tmp")
    tmp.write_text(f"{nxt}\n{utc_now_iso()}\n", encoding="utf-8")
    os.replace(tmp, sig_path)
    return nxt


def _read_event_seq(db_path: Path) -> int:
    sig_path = _event_signal_path(db_path)
    if not sig_path.exists():
        return 0
    try:
        return int(sig_path.read_text(encoding="utf-8").strip().splitlines()[0])
    except Exception:
        return 0


def init_db(db_path: Path) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), timeout=30.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA busy_timeout=10000;")
    conn.execute("PRAGMA synchronous=NORMAL;")

    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS jobs (
            job_id TEXT PRIMARY KEY,
            priority INTEGER NOT NULL,
            vram_mib INTEGER NOT NULL,
            est_sec INTEGER NOT NULL,
            gpu_pref TEXT NOT NULL,
            cmd TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'QUEUED',
            log_path TEXT,
            exit_code INTEGER,
            wall_sec REAL,
            gpu_index INTEGER,
            peak_vram_mib INTEGER DEFAULT 0,
            co_tenancy_mode TEXT,
            reason TEXT,
            queue_pid INTEGER,
            queue_pgid INTEGER,
            created_at TEXT NOT NULL,
            started_at TEXT,
            finished_at TEXT,
            experiment_id TEXT,
            wave_id TEXT,
            revision INTEGER NOT NULL DEFAULT 0,
            step_current INTEGER DEFAULT 0,
            step_total INTEGER DEFAULT 0,
            flop_weight REAL NOT NULL DEFAULT 1.0,
            spec_json TEXT,
            superseded_specs_json TEXT,
            depends_on_job_id TEXT DEFAULT NULL,
            required_artifacts_json TEXT DEFAULT NULL
        )
        """
    )

    # Safe backward-compatible migration for existing v1 queue.db files
    existing_cols = {
        str(r["name"]) for r in conn.execute("PRAGMA table_info(jobs)").fetchall()
    }
    migrations = [
        ("experiment_id", "ALTER TABLE jobs ADD COLUMN experiment_id TEXT"),
        ("wave_id", "ALTER TABLE jobs ADD COLUMN wave_id TEXT"),
        ("revision", "ALTER TABLE jobs ADD COLUMN revision INTEGER NOT NULL DEFAULT 0"),
        ("step_current", "ALTER TABLE jobs ADD COLUMN step_current INTEGER DEFAULT 0"),
        ("step_total", "ALTER TABLE jobs ADD COLUMN step_total INTEGER DEFAULT 0"),
        ("flop_weight", "ALTER TABLE jobs ADD COLUMN flop_weight REAL NOT NULL DEFAULT 1.0"),
        ("spec_json", "ALTER TABLE jobs ADD COLUMN spec_json TEXT"),
        ("superseded_specs_json", "ALTER TABLE jobs ADD COLUMN superseded_specs_json TEXT"),
        ("depends_on_job_id", "ALTER TABLE jobs ADD COLUMN depends_on_job_id TEXT DEFAULT NULL"),
        ("required_artifacts_json", "ALTER TABLE jobs ADD COLUMN required_artifacts_json TEXT DEFAULT NULL"),
    ]
    for col, ddl in migrations:
        if col not in existing_cols:
            conn.execute(ddl)

    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS experiments (
            experiment_id TEXT PRIMARY KEY,
            title TEXT NOT NULL,
            mode TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'ACTIVE',
            created_at_utc TEXT NOT NULL,
            metadata_json TEXT
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS queue_control (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL
        )
        """
    )
    conn.execute(
        "INSERT OR IGNORE INTO queue_control (key, value) VALUES ('drain_requested', '0')"
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS mutation_proposals (
            proposal_id TEXT PRIMARY KEY,
            experiment_id TEXT NOT NULL,
            trigger_job_id TEXT,
            bad_metrics_json TEXT NOT NULL,
            proposed_job_patch_json TEXT NOT NULL,
            affected_job_ids_json TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'PENDING_ORCHESTRATOR',
            proposed_by_role TEXT NOT NULL,
            created_at_utc TEXT NOT NULL,
            resolved_at_utc TEXT
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS mutation_audit_log (
            audit_id TEXT PRIMARY KEY,
            proposal_id TEXT NOT NULL,
            experiment_id TEXT NOT NULL,
            action TEXT NOT NULL,
            actor_role TEXT NOT NULL,
            runtime_model_signature TEXT NOT NULL,
            rationale TEXT,
            diff_json TEXT,
            hmac_verified INTEGER NOT NULL DEFAULT 0,
            timestamp_utc TEXT NOT NULL
        )
        """
    )
    conn.commit()
    return conn


def compute_orchestrator_hmac(
    session_secret: str, proposal_id: str, action: str
) -> str:
    """Compute constant-time HMAC-SHA256 signature for Orchestrator mutation decisions."""
    msg = f"{proposal_id}:{action.upper()}".encode("utf-8")
    return hmac.new(session_secret.encode("utf-8"), msg, hashlib.sha256).hexdigest()


def evaluate_bad_result_rules(
    metrics: dict[str, Any],
    rules: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Deterministic zero-LLM post-job evaluator detecting collapsed/anomalous runs."""
    cfg = rules or {}
    reasons: list[str] = []

    max_ratio = float(cfg.get("max_target_ratio", 1.15))
    min_a_diff_l1 = float(cfg.get("min_a_diff_l1", 0.05))
    min_tokens_a_diff = int(cfg.get("min_tokens_for_a_diff", 2000))
    min_grad_rms = float(cfg.get("min_grad_rms", 1e-7))

    # 1. NaN / Inf checks
    for key in ("loss", "val_loss", "ppl", "val_ppl", "test_ppl", "grad_rms"):
        val = metrics.get(key)
        if isinstance(val, (int, float)) and (math.isnan(val) or math.isinf(val)):
            reasons.append(f"non_finite_{key}")

    # 2. Loss / PPL > 1.15x target
    for metric_key, target_key in (
        ("loss", "target_loss"),
        ("val_loss", "target_loss"),
        ("ppl", "target_ppl"),
        ("val_ppl", "target_ppl"),
        ("test_ppl", "target_ppl"),
    ):
        val = metrics.get(metric_key)
        tgt = metrics.get(target_key) or cfg.get(target_key)
        if (
            isinstance(val, (int, float))
            and isinstance(tgt, (int, float))
            and tgt > 0
            and not math.isnan(val)
            and val > tgt * max_ratio
        ):
            reasons.append(
                f"{metric_key}_exceeds_{max_ratio:.2f}x_target:{val:.4f}>{tgt * max_ratio:.4f}"
            )

    # 3. Grad collapse
    if bool(metrics.get("grad_collapse")):
        reasons.append("grad_collapse_flag")
    grad_rms = metrics.get("grad_rms")
    if isinstance(grad_rms, (int, float)) and not math.isnan(grad_rms) and grad_rms < min_grad_rms:
        reasons.append(f"grad_collapse:{grad_rms:.3e}<{min_grad_rms:.3e}")

    # 4. State invariance / action sensitivity collapse at >= 2k tokens
    tokens_done = int(metrics.get("tokens_done") or 0)
    a_diff = metrics.get("a_diff_L1")
    if (
        tokens_done >= min_tokens_a_diff
        and isinstance(a_diff, (int, float))
        and not math.isnan(a_diff)
        and a_diff < min_a_diff_l1
    ):
        reasons.append(f"a_diff_L1_collapse:{a_diff:.4f}<{min_a_diff_l1:.4f}@{tokens_done}tok")

    # 5. Code pass@1 collapse
    if "code_pass_at_1" in metrics and metrics["code_pass_at_1"] is not None:
        pass1 = float(metrics["code_pass_at_1"])
        if math.isnan(pass1) or pass1 <= 0.0:
            reasons.append(f"code_pass_at_1_zero:{pass1}")

    # 6. Worker anomaly
    if bool(metrics.get("worker_anomaly")):
        reasons.append("worker_anomaly")
    exit_code = metrics.get("exit_code")
    if isinstance(exit_code, int) and exit_code != 0:
        reasons.append(f"nonzero_exit_code:{exit_code}")

    return {"triggered": len(reasons) > 0, "reasons": reasons, "metrics": metrics}


def register_experiment(
    conn: sqlite3.Connection,
    experiment_id: str,
    title: str,
    mode: str,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if mode not in VALID_EXPERIMENT_MODES:
        raise ValueError(f"Invalid experiment mode {mode!r}; expected {VALID_EXPERIMENT_MODES}")
    existing = conn.execute(
        "SELECT mode FROM experiments WHERE experiment_id = ?", (experiment_id,)
    ).fetchone()
    if (
        existing is not None
        and str(existing["mode"]) == "IMMUTABLE_CONFIRMATORY"
        and mode != "IMMUTABLE_CONFIRMATORY"
    ):
        raise ImmutableExperimentError(
            f"Experiment '{experiment_id}' is IMMUTABLE_CONFIRMATORY and cannot be downgraded to {mode!r}."
        )
    now = utc_now_iso()
    meta_json = json.dumps(metadata or {}, sort_keys=True)
    conn.execute(
        """
        INSERT INTO experiments (experiment_id, title, mode, status, created_at_utc, metadata_json)
        VALUES (?, ?, ?, 'ACTIVE', ?, ?)
        ON CONFLICT(experiment_id) DO UPDATE SET
            title = excluded.title,
            mode = CASE
                WHEN experiments.mode = 'IMMUTABLE_CONFIRMATORY' THEN 'IMMUTABLE_CONFIRMATORY'
                ELSE excluded.mode
            END,
            metadata_json = excluded.metadata_json
        """,
        (experiment_id, title, mode, now, meta_json),
    )
    conn.commit()
    return {
        "experiment_id": experiment_id,
        "title": title,
        "mode": mode,
        "status": "ACTIVE",
        "created_at_utc": now,
    }


def _get_experiment_or_raise(conn: sqlite3.Connection, experiment_id: str) -> sqlite3.Row:
    exp = conn.execute(
        "SELECT * FROM experiments WHERE experiment_id = ?", (experiment_id,)
    ).fetchone()
    if exp is None:
        raise KeyError(f"Unknown experiment_id: {experiment_id}")
    return exp


def propose_mutation(
    conn: sqlite3.Connection,
    *,
    experiment_id: str,
    trigger_job_id: str | None,
    bad_metrics: dict[str, Any],
    proposed_job_patch: dict[str, Any],
    affected_job_ids: list[str] | None = None,
    role: str = "worker",
    rationale: str = "",
    proposal_id: str | None = None,
    runtime_model: str = SIGNED_BY_MODEL,
    db_path: Path | None = None,
) -> dict[str, Any]:
    """Propose a mutation on an ADAPTIVE_WAVE experiment and hold downstream QUEUED jobs."""
    exp = _get_experiment_or_raise(conn, experiment_id)
    if str(exp["mode"]) == "IMMUTABLE_CONFIRMATORY":
        raise ImmutableExperimentError(
            f"Experiment '{experiment_id}' is IMMUTABLE_CONFIRMATORY; mutations are forbidden."
        )

    pid = proposal_id or f"prop_{uuid.uuid4().hex[:12]}"
    now = utc_now_iso()

    if affected_job_ids is None:
        rows = conn.execute(
            """
            SELECT job_id FROM jobs
            WHERE experiment_id = ? AND status = 'QUEUED'
              AND (? IS NULL OR job_id != ?)
            ORDER BY priority DESC, rowid ASC
            """,
            (experiment_id, trigger_job_id, trigger_job_id),
        ).fetchall()
        target_ids = [str(r["job_id"]) for r in rows]
    else:
        target_ids = list(affected_job_ids)

    held_ids: list[str] = []
    with conn:
        for jid in target_ids:
            cur = conn.execute(
                """
                UPDATE jobs
                SET status = 'HOLD_ALTERING',
                    reason = ?
                WHERE job_id = ? AND experiment_id = ? AND status = 'QUEUED'
                """,
                (f"HOLD_ALTERING:{pid}", jid, experiment_id),
            )
            if cur.rowcount > 0:
                held_ids.append(jid)

        conn.execute(
            """
            INSERT INTO mutation_proposals (
                proposal_id, experiment_id, trigger_job_id,
                bad_metrics_json, proposed_job_patch_json, affected_job_ids_json,
                status, proposed_by_role, created_at_utc, resolved_at_utc
            ) VALUES (?, ?, ?, ?, ?, ?, 'PENDING_ORCHESTRATOR', ?, ?, NULL)
            """,
            (
                pid,
                experiment_id,
                trigger_job_id,
                json.dumps(bad_metrics, sort_keys=True),
                json.dumps(proposed_job_patch, sort_keys=True),
                json.dumps(held_ids),
                role,
                now,
            ),
        )
        conn.execute(
            """
            INSERT INTO mutation_audit_log (
                audit_id, proposal_id, experiment_id, action, actor_role,
                runtime_model_signature, rationale, diff_json, hmac_verified, timestamp_utc
            ) VALUES (?, ?, ?, 'PROPOSE', ?, ?, ?, ?, 0, ?)
            """,
            (
                f"aud_{uuid.uuid4().hex[:12]}",
                pid,
                experiment_id,
                role,
                runtime_model,
                rationale,
                json.dumps(
                    {"held_job_ids": held_ids, "proposed_patch": proposed_job_patch},
                    sort_keys=True,
                ),
                now,
            ),
        )

    seq = _touch_mutation_event(db_path or _db_file_path(conn))
    return {
        "proposal_id": pid,
        "experiment_id": experiment_id,
        "status": "PENDING_ORCHESTRATOR",
        "held_job_ids": held_ids,
        "event_seq": seq,
    }


def _verify_orchestrator_auth(
    *,
    role: str,
    proposal_id: str,
    action: str,
    hmac_token: str,
    session_secret: str,
) -> None:
    if role != "orchestrator":
        raise WorkerApprovalForbiddenError(
            f"Role {role!r} is forbidden from {action}; only 'orchestrator' may approve/reject."
        )
    if not session_secret or not hmac_token:
        raise PermissionError("Missing Orchestrator HMAC token or session secret.")
    expected = compute_orchestrator_hmac(session_secret, proposal_id, action)
    if not hmac.compare_digest(str(hmac_token), expected):
        raise PermissionError("Invalid or forged Orchestrator HMAC token.")


def _resolve_patch_for_job(patch_obj: dict[str, Any], job_id: str) -> dict[str, Any]:
    if "per_job" in patch_obj or "default" in patch_obj:
        merged = dict(patch_obj.get("default") or {})
        per_job = patch_obj.get("per_job") or {}
        if job_id in per_job and isinstance(per_job[job_id], dict):
            merged.update(per_job[job_id])
        return merged
    if job_id in patch_obj and isinstance(patch_obj[job_id], dict):
        return dict(patch_obj[job_id])
    return dict(patch_obj)


def approve_mutation(
    conn: sqlite3.Connection,
    proposal_id: str,
    *,
    role: str,
    hmac_token: str,
    session_secret: str,
    runtime_model: str = SIGNED_BY_MODEL,
    rationale: str = "",
    db_path: Path | None = None,
) -> dict[str, Any]:
    _verify_orchestrator_auth(
        role=role,
        proposal_id=proposal_id,
        action="APPROVE",
        hmac_token=hmac_token,
        session_secret=session_secret,
    )

    prop = conn.execute(
        "SELECT * FROM mutation_proposals WHERE proposal_id = ?", (proposal_id,)
    ).fetchone()
    if prop is None:
        raise KeyError(f"Unknown proposal_id: {proposal_id}")
    experiment_id = str(prop["experiment_id"])
    exp = _get_experiment_or_raise(conn, experiment_id)
    if str(exp["mode"]) == "IMMUTABLE_CONFIRMATORY":
        raise ImmutableExperimentError(
            f"Experiment '{experiment_id}' is IMMUTABLE_CONFIRMATORY."
        )
    if str(prop["status"]) != "PENDING_ORCHESTRATOR":
        raise ValueError(f"Proposal '{proposal_id}' is already {prop['status']}")

    patch_obj = json.loads(str(prop["proposed_job_patch_json"]))
    affected_ids = json.loads(str(prop["affected_job_ids_json"]))
    now = utc_now_iso()
    applied_diffs: dict[str, Any] = {}

    patchable_cols = (
        "cmd",
        "priority",
        "vram_mib",
        "est_sec",
        "gpu_pref",
        "wave_id",
        "step_total",
        "flop_weight",
        "spec_json",
    )

    with conn:
        for jid in affected_ids:
            job = conn.execute("SELECT * FROM jobs WHERE job_id = ?", (jid,)).fetchone()
            if job is None:
                continue
            job_patch = _resolve_patch_for_job(patch_obj, jid)
            if "spec" in job_patch and "spec_json" not in job_patch:
                job_patch["spec_json"] = json.dumps(job_patch.pop("spec"), sort_keys=True)

            prior_snapshot = {
                "revision": int(job["revision"] or 0),
                "cmd": job["cmd"],
                "priority": job["priority"],
                "vram_mib": job["vram_mib"],
                "est_sec": job["est_sec"],
                "gpu_pref": job["gpu_pref"],
                "wave_id": job["wave_id"],
                "step_total": job["step_total"],
                "flop_weight": job["flop_weight"],
                "spec_json": job["spec_json"],
                "archived_at_utc": now,
                "proposal_id": proposal_id,
            }
            history = []
            if job["superseded_specs_json"]:
                try:
                    history = json.loads(str(job["superseded_specs_json"]))
                except Exception:
                    history = []
            history.append(prior_snapshot)

            updates: dict[str, Any] = {
                "revision": int(job["revision"] or 0) + 1,
                "superseded_specs_json": json.dumps(history),
            }
            job_diff: dict[str, Any] = {}
            for col in patchable_cols:
                if col in job_patch:
                    val = job_patch[col]
                    if col == "spec_json" and isinstance(val, dict):
                        val = json.dumps(val, sort_keys=True)
                    job_diff[col] = {"before": job[col], "after": val}
                    updates[col] = val

            if str(job["status"]) == "HOLD_ALTERING":
                updates["status"] = "QUEUED"
                updates["reason"] = f"MUTATION_APPROVED:{proposal_id}"

            set_clause = ", ".join(f"{k} = ?" for k in updates.keys())
            conn.execute(
                f"UPDATE jobs SET {set_clause} WHERE job_id = ?",
                [*updates.values(), jid],
            )
            applied_diffs[jid] = job_diff

        conn.execute(
            """
            UPDATE mutation_proposals
            SET status = 'APPROVED', resolved_at_utc = ?
            WHERE proposal_id = ?
            """,
            (now, proposal_id),
        )
        conn.execute(
            """
            INSERT INTO mutation_audit_log (
                audit_id, proposal_id, experiment_id, action, actor_role,
                runtime_model_signature, rationale, diff_json, hmac_verified, timestamp_utc
            ) VALUES (?, ?, ?, 'APPROVE', ?, ?, ?, ?, 1, ?)
            """,
            (
                f"aud_{uuid.uuid4().hex[:12]}",
                proposal_id,
                experiment_id,
                role,
                runtime_model,
                rationale,
                json.dumps(applied_diffs, sort_keys=True),
                now,
            ),
        )

    _touch_mutation_event(db_path or _db_file_path(conn))
    return {
        "proposal_id": proposal_id,
        "experiment_id": experiment_id,
        "status": "APPROVED",
        "resumed_job_ids": affected_ids,
        "diffs": applied_diffs,
    }


def reject_mutation(
    conn: sqlite3.Connection,
    proposal_id: str,
    *,
    role: str,
    hmac_token: str,
    session_secret: str,
    runtime_model: str = SIGNED_BY_MODEL,
    rationale: str = "",
    resume_jobs: bool = True,
    db_path: Path | None = None,
) -> dict[str, Any]:
    _verify_orchestrator_auth(
        role=role,
        proposal_id=proposal_id,
        action="REJECT",
        hmac_token=hmac_token,
        session_secret=session_secret,
    )

    prop = conn.execute(
        "SELECT * FROM mutation_proposals WHERE proposal_id = ?", (proposal_id,)
    ).fetchone()
    if prop is None:
        raise KeyError(f"Unknown proposal_id: {proposal_id}")
    experiment_id = str(prop["experiment_id"])
    exp = _get_experiment_or_raise(conn, experiment_id)
    if str(exp["mode"]) == "IMMUTABLE_CONFIRMATORY":
        raise ImmutableExperimentError(
            f"Experiment '{experiment_id}' is IMMUTABLE_CONFIRMATORY."
        )
    if str(prop["status"]) != "PENDING_ORCHESTRATOR":
        raise ValueError(f"Proposal '{proposal_id}' is already {prop['status']}")

    affected_ids = json.loads(str(prop["affected_job_ids_json"]))
    target_status = "QUEUED" if resume_jobs else "CANCELLED"
    now = utc_now_iso()

    with conn:
        for jid in affected_ids:
            conn.execute(
                """
                UPDATE jobs
                SET status = ?, reason = ?
                WHERE job_id = ? AND status = 'HOLD_ALTERING'
                """,
                (target_status, f"MUTATION_REJECTED:{proposal_id}", jid),
            )
        conn.execute(
            """
            UPDATE mutation_proposals
            SET status = 'REJECTED', resolved_at_utc = ?
            WHERE proposal_id = ?
            """,
            (now, proposal_id),
        )
        conn.execute(
            """
            INSERT INTO mutation_audit_log (
                audit_id, proposal_id, experiment_id, action, actor_role,
                runtime_model_signature, rationale, diff_json, hmac_verified, timestamp_utc
            ) VALUES (?, ?, ?, 'REJECT', ?, ?, ?, ?, 1, ?)
            """,
            (
                f"aud_{uuid.uuid4().hex[:12]}",
                proposal_id,
                experiment_id,
                role,
                runtime_model,
                rationale,
                json.dumps({"resume_jobs": resume_jobs, "target_status": target_status}),
                now,
            ),
        )

    _touch_mutation_event(db_path or _db_file_path(conn))
    return {
        "proposal_id": proposal_id,
        "experiment_id": experiment_id,
        "status": "REJECTED",
        "target_status": target_status,
        "affected_job_ids": affected_ids,
    }


def wait_for_mutation_event(
    db_path: Path,
    timeout_s: float = 30.0,
    last_seq: int | None = None,
) -> dict[str, Any] | None:
    """Wait on OS inotify (or fallback stat) for mutation_event.seq changes with 0 LLM tokens."""
    baseline_seq = _read_event_seq(db_path) if last_seq is None else int(last_seq)
    if last_seq is not None and _read_event_seq(db_path) > baseline_seq:
        return {"event": "mutation_event", "seq": _read_event_seq(db_path)}

    watch_dir = db_path.parent
    watch_dir.mkdir(parents=True, exist_ok=True)
    deadline = time.monotonic() + max(0.0, float(timeout_s))

    # Try Linux libc inotify first for true event-driven wakeup
    libc = None
    in_fd = -1
    wd = -1
    IN_CLOSE_WRITE = 0x00000008
    IN_MOVED_TO = 0x00000080
    IN_CREATE = 0x00000100
    IN_MODIFY = 0x00000002
    try:
        libc = ctypes.CDLL("libc.so.6", use_errno=True)
        in_fd = libc.inotify_init1(0o4000)  # IN_NONBLOCK
        if in_fd >= 0:
            mask = IN_CLOSE_WRITE | IN_MOVED_TO | IN_CREATE | IN_MODIFY
            wd = libc.inotify_add_watch(in_fd, str(watch_dir).encode("utf-8"), mask)
    except Exception:
        in_fd = -1

    try:
        if in_fd >= 0 and wd >= 0:
            while True:
                cur_seq = _read_event_seq(db_path)
                if cur_seq > baseline_seq:
                    return {"event": "mutation_event", "seq": cur_seq}
                rem = deadline - time.monotonic()
                if rem <= 0:
                    return None
                rlist, _, _ = select.select([in_fd], [], [], rem)
                if not rlist:
                    cur_seq = _read_event_seq(db_path)
                    if cur_seq > baseline_seq:
                        return {"event": "mutation_event", "seq": cur_seq}
                    return None
                try:
                    buf = os.read(in_fd, 4096)
                    # Drain event header bytes
                    offset = 0
                    while offset + 16 <= len(buf):
                        _, _, _, name_len = struct.unpack_from("iIII", buf, offset)
                        offset += 16 + name_len
                except BlockingIOError:
                    pass
        else:
            # Portable fallback when inotify is unavailable
            while True:
                cur_seq = _read_event_seq(db_path)
                if cur_seq > baseline_seq:
                    return {"event": "mutation_event", "seq": cur_seq}
                rem = deadline - time.monotonic()
                if rem <= 0:
                    return None
                time.sleep(min(0.25, rem))
    finally:
        if in_fd >= 0:
            try:
                os.close(in_fd)
            except OSError:
                pass


def is_drain_requested(conn: sqlite3.Connection) -> bool:
    row = conn.execute(
        "SELECT value FROM queue_control WHERE key = 'drain_requested'"
    ).fetchone()
    return row is not None and str(row["value"]) == "1"


def set_drain_requested(conn: sqlite3.Connection, enabled: bool) -> bool:
    val = "1" if enabled else "0"
    conn.execute(
        """
        INSERT INTO queue_control (key, value) VALUES ('drain_requested', ?)
        ON CONFLICT(key) DO UPDATE SET value = excluded.value
        """,
        (val,),
    )
    conn.commit()
    return enabled


def cancel_job(
    conn: sqlite3.Connection,
    job_id: str,
    kill_timeout_s: float = 3.0,
) -> dict[str, Any]:
    job = conn.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
    if job is None:
        raise KeyError(f"Unknown job_id: {job_id}")
    st = str(job["status"])
    if st in ("DONE", "FAILED", "CANCELLED", "STOPPED"):
        return {"job_id": job_id, "status": st, "changed": False}

    killed_pid: int | None = None
    if st == "RUNNING":
        pid = job["queue_pid"]
        pgid = job["queue_pgid"]
        if pid is not None:
            pid_i = int(pid)
            killed_pid = pid_i
            try:
                if pgid is not None and int(pgid) > 0:
                    os.killpg(int(pgid), signal.SIGTERM)
                else:
                    os.kill(pid_i, signal.SIGTERM)
            except ProcessLookupError:
                pass
            deadline = time.monotonic() + max(0.1, float(kill_timeout_s))
            while time.monotonic() < deadline:
                try:
                    os.kill(pid_i, 0)
                    time.sleep(0.05)
                except ProcessLookupError:
                    break
            else:
                try:
                    if pgid is not None and int(pgid) > 0:
                        os.killpg(int(pgid), signal.SIGKILL)
                    else:
                        os.kill(pid_i, signal.SIGKILL)
                except ProcessLookupError:
                    pass

    now = utc_now_iso()
    conn.execute(
        """
        UPDATE jobs
        SET status = 'CANCELLED',
            reason = 'CANCELLED_BY_OPERATOR',
            queue_pid = NULL,
            queue_pgid = NULL,
            finished_at = COALESCE(finished_at, ?)
        WHERE job_id = ?
        """,
        (now, job_id),
    )
    conn.commit()
    return {"job_id": job_id, "status": "CANCELLED", "changed": True, "killed_pid": killed_pid}


def _toggle_stage_e_gate(
    db_path: Path | str,
    *,
    from_status: str,
    to_status: str,
    action: str,
    reason_prefix: str,
    actor_role: str = "orchestrator",
    runtime_model: str = SIGNED_BY_MODEL,
    rationale: str = "",
) -> dict[str, Any]:
    if actor_role != "orchestrator":
        raise WorkerApprovalForbiddenError(
            f"Role {actor_role!r} is forbidden from {action}; only 'orchestrator' may toggle Stage-E gate."
        )
    db_p = Path(db_path)
    conn = init_db(db_p)
    try:
        rows = conn.execute(
            "SELECT job_id, experiment_id, status FROM jobs WHERE status = ? ORDER BY priority DESC, rowid ASC",
            (from_status,),
        ).fetchall()
        matched = [r for r in rows if is_stage_e_job(r["experiment_id"], r["job_id"])]
        changed_ids = [str(r["job_id"]) for r in matched]
        touched_exps = sorted(
            {str(r["experiment_id"]) for r in matched if r["experiment_id"]}
        )
        now = utc_now_iso()
        audit_id = f"aud_{uuid.uuid4().hex[:12]}"
        gate_prop_id = f"stage_e_gate_{uuid.uuid4().hex[:8]}"
        reason_txt = f"{reason_prefix}:{actor_role}"
        rationale_txt = rationale or f"{action} by {actor_role} ({from_status} -> {to_status})"

        with conn:
            for jid in changed_ids:
                conn.execute(
                    "UPDATE jobs SET status = ?, reason = ? WHERE job_id = ? AND status = ?",
                    (to_status, reason_txt, jid, from_status),
                )
            conn.execute(
                """
                INSERT INTO mutation_audit_log (
                    audit_id, proposal_id, experiment_id, action, actor_role,
                    runtime_model_signature, rationale, diff_json, hmac_verified, timestamp_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 0, ?)
                """,
                (
                    audit_id,
                    gate_prop_id,
                    ",".join(touched_exps) if touched_exps else "stage_e",
                    action,
                    actor_role,
                    runtime_model,
                    rationale_txt,
                    json.dumps(
                        {
                            "changed_job_ids": changed_ids,
                            "from_status": from_status,
                            "to_status": to_status,
                        },
                        sort_keys=True,
                    ),
                    now,
                ),
            )

        all_stage_e = [
            r
            for r in conn.execute("SELECT job_id, experiment_id, status FROM jobs").fetchall()
            if is_stage_e_job(r["experiment_id"], r["job_id"])
        ]
        held_count = sum(1 for r in all_stage_e if str(r["status"]) == "HOLD_AFTER_STAGE_D")
        released_count = sum(
            1
            for r in all_stage_e
            if str(r["status"]) in ("QUEUED", "RUNNING", "DONE", "FAILED", "HOLD_ALTERING")
        )
        seq = _touch_mutation_event(db_p)
        return {
            "ok": True,
            "action": action,
            "audit_id": audit_id,
            "actor_role": actor_role,
            "runtime_model": runtime_model,
            "rationale": rationale_txt,
            "changed_job_ids": changed_ids,
            "changed_count": len(changed_ids),
            "held_count": held_count,
            "released_count": released_count,
            "event_seq": seq,
        }
    finally:
        conn.close()


def release_stage_e(
    db_path: Path | str,
    *,
    actor_role: str = "orchestrator",
    runtime_model: str = SIGNED_BY_MODEL,
    rationale: str = "",
) -> dict[str, Any]:
    """Release Stage E jobs from HOLD_AFTER_STAGE_D -> QUEUED and write an audit receipt."""
    res = _toggle_stage_e_gate(
        db_path,
        from_status="HOLD_AFTER_STAGE_D",
        to_status="QUEUED",
        action="RELEASE_STAGE_E",
        reason_prefix="STAGE_E_RELEASED",
        actor_role=actor_role,
        runtime_model=runtime_model,
        rationale=rationale,
    )
    res["released_job_ids"] = res["changed_job_ids"]
    return res


def hold_stage_e(
    db_path: Path | str,
    *,
    actor_role: str = "orchestrator",
    runtime_model: str = SIGNED_BY_MODEL,
    rationale: str = "",
) -> dict[str, Any]:
    """Re-hold unstarted Stage E jobs from QUEUED -> HOLD_AFTER_STAGE_D and write an audit receipt."""
    res = _toggle_stage_e_gate(
        db_path,
        from_status="QUEUED",
        to_status="HOLD_AFTER_STAGE_D",
        action="HOLD_STAGE_E",
        reason_prefix="STAGE_E_HELD",
        actor_role=actor_role,
        runtime_model=runtime_model,
        rationale=rationale,
    )
    res["held_job_ids"] = res["changed_job_ids"]
    return res


def export_state_dict(conn: sqlite3.Connection) -> dict[str, Any]:
    rows = conn.execute(
        "SELECT * FROM jobs ORDER BY priority DESC, rowid ASC"
    ).fetchall()
    counts: dict[str, int] = {s: 0 for s in VALID_JOB_STATUSES}
    jobs_list: list[dict[str, Any]] = []
    for r in rows:
        st = str(r["status"])
        counts[st] = counts.get(st, 0) + 1
        jobs_list.append({k: r[k] for k in r.keys()})

    exps = [
        {k: r[k] for k in r.keys()}
        for r in conn.execute(
            "SELECT * FROM experiments ORDER BY created_at_utc ASC"
        ).fetchall()
    ]
    proposals = [
        {k: r[k] for k in r.keys()}
        for r in conn.execute(
            "SELECT * FROM mutation_proposals ORDER BY created_at_utc DESC"
        ).fetchall()
    ]
    audit = [
        {k: r[k] for k in r.keys()}
        for r in conn.execute(
            "SELECT * FROM mutation_audit_log ORDER BY timestamp_utc DESC LIMIT 50"
        ).fetchall()
    ]
    ctrl = {
        str(r["key"]): str(r["value"])
        for r in conn.execute("SELECT key, value FROM queue_control").fetchall()
    }
    return {
        "schema_version": "2.0",
        "signed_by_model": SIGNED_BY_MODEL,
        "updated_at_utc": utc_now_iso(),
        "drain_requested": ctrl.get("drain_requested", "0") == "1",
        "queue_control": ctrl,
        "counts": counts,
        "experiments": exps,
        "jobs": jobs_list,
        "mutation_proposals": proposals,
        "mutation_audit_log": audit,
    }


def write_status_mirror(
    conn: sqlite3.Connection,
    status_json_path: Path,
    gpus: dict[int, GpuTelemetry],
    freeze_reason: str | None,
) -> dict[str, Any]:
    state = export_state_dict(conn)
    gpu_list = []
    for idx in sorted(gpus.keys()):
        g = gpus[idx]
        gpu_list.append(
            {
                "index": g.index,
                "uuid": g.uuid,
                "utilization_gpu_pct": g.utilization_gpu,
                "memory_free_mib": g.memory_free_mib,
                "external_ml_pids": [
                    {
                        "pid": p.pid,
                        "used_memory_mib": p.used_memory_mib,
                        "cmdline": p.cmdline,
                    }
                    for p in g.external_ml_procs
                ],
                "queue_running_pids": [p.pid for p in g.queue_procs],
                "desktop_gui_ignored_pids": [p.pid for p in g.gui_procs],
            }
        )

    payload = {
        "schema_version": "2.0",
        "signed_by_model": SIGNED_BY_MODEL,
        "updated_at_utc": utc_now_iso(),
        "db_path": str(_db_file_path(conn)),
        "freeze_active": freeze_reason is not None,
        "freeze_reason": freeze_reason,
        "drain_requested": state["drain_requested"],
        "gpus": gpu_list,
        "counts": state["counts"],
        "experiments": state["experiments"],
        "mutation_proposals": state["mutation_proposals"],
        "mutation_audit_log": state["mutation_audit_log"],
        "jobs": state["jobs"],
    }
    status_json_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = status_json_path.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_path, status_json_path)
    return payload


def _sample_pid_tree_vram_mib(
    gpu_uuid: str,
    root_pid: int,
    pgid: int | None,
    mock_apps_json: str | None = None,
) -> int:
    if mock_apps_json or os.environ.get("IMM_QUEUE_MOCK_APPS_JSON"):
        return 0
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-compute-apps=gpu_uuid,pid,used_memory",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=5,
        )
    except (subprocess.SubprocessError, OSError):
        return 0

    total = 0
    for line in out.strip().splitlines():
        if not line.strip():
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 3:
            continue
        if parts[0] != gpu_uuid:
            continue
        pid = int(parts[1])
        mem = 0 if parts[2] in ("[N/A]", "N/A", "") else int(float(parts[2]))
        if pid == root_pid or (pgid is not None and _read_proc_pgid(pid) == pgid):
            total += mem
    return total


def _launch_job_subprocess(
    conn: sqlite3.Connection,
    job: sqlite3.Row,
    gpu_index: int,
    mode: str,
    reason: str,
    log_dir: Path,
) -> tuple[subprocess.Popen[bytes], Path, float, int | None]:
    log_dir.mkdir(parents=True, exist_ok=True)
    job_id = str(job["job_id"])
    log_path = log_dir / f"{job_id}.log"
    cmd_str = str(job["cmd"])
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_index)
    if mode == "rule_c_cotenant":
        env["IMM_MAX_VRAM_FRACTION"] = "0.15"
        exec_cmd = f"nice -n 15 bash -lc {shlex.quote(cmd_str)}"
    else:
        exec_cmd = cmd_str

    log_file = log_path.open("wb")
    started_at = utc_now_iso()
    t0 = time.monotonic()
    proc = subprocess.Popen(
        ["bash", "-lc", exec_cmd],
        stdout=log_file,
        stderr=subprocess.STDOUT,
        env=env,
        start_new_session=True,
    )
    log_file.close()
    pgid = _read_proc_pgid(proc.pid)

    conn.execute(
        """
        UPDATE jobs
        SET status = 'RUNNING',
            log_path = ?,
            gpu_index = ?,
            co_tenancy_mode = ?,
            reason = ?,
            queue_pid = ?,
            queue_pgid = ?,
            started_at = ?
        WHERE job_id = ?
        """,
        (str(log_path), gpu_index, mode, reason, proc.pid, pgid, started_at, job_id),
    )
    conn.commit()
    return proc, log_path, t0, pgid


def _finalize_job(
    conn: sqlite3.Connection,
    job_id: str,
    exit_code: int,
    wall_sec: float,
    peak_vram_mib: int,
) -> None:
    row = conn.execute("SELECT status FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
    if row is not None and str(row["status"]) in ("CANCELLED", "STOPPED"):
        return
    status = "DONE" if exit_code == 0 else "FAILED"
    conn.execute(
        """
        UPDATE jobs
        SET status = ?,
            exit_code = ?,
            wall_sec = ?,
            peak_vram_mib = ?,
            queue_pid = NULL,
            queue_pgid = NULL,
            finished_at = ?
        WHERE job_id = ?
        """,
        (status, exit_code, round(wall_sec, 4), peak_vram_mib, utc_now_iso(), job_id),
    )
    conn.commit()


def _verify_cotenancy_second_sample(
    conn: sqlite3.Connection,
    gpu_index: int,
    sample_sec: float,
    mock_apps_json: str | None = None,
) -> tuple[bool, dict[int, GpuTelemetry], str | None]:
    time.sleep(sample_sec)
    gpus2 = poll_telemetry(conn, mock_apps_json=mock_apps_json)
    freeze = check_rule_a_freeze(gpus2)
    if freeze is not None:
        return False, gpus2, freeze
    g = gpus2.get(gpu_index)
    if g is None or g.memory_free_mib < 7500 or g.utilization_gpu > 55:
        return False, gpus2, (
            f"Rule C 2nd sample failed on GPU {gpu_index}: "
            f"util={g.utilization_gpu if g else 'NA'}%, free={g.memory_free_mib if g else 'NA'} MiB"
        )
    if not _all_procs_are_cotenancy_pool(g.external_ml_procs):
        return False, gpus2, f"Rule C 2nd sample: non-pool proc appeared on GPU {gpu_index}"
    return True, gpus2, None


def _parse_required_artifacts(raw_json: Any) -> list[str]:
    if raw_json is None:
        return []
    if isinstance(raw_json, list):
        return [str(p).strip() for p in raw_json if str(p).strip()]
    if isinstance(raw_json, str):
        if not raw_json.strip():
            return []
        parsed = json.loads(raw_json)
        if not isinstance(parsed, list):
            raise ValueError("expected JSON list")
        return [str(p).strip() for p in parsed if str(p).strip()]
    raise ValueError(f"unexpected type {type(raw_json).__name__}")


def _transition_blocked_upstream(
    conn: sqlite3.Connection,
    job_id: str,
    reason: str,
) -> None:
    with conn:
        conn.execute(
            """
            UPDATE jobs
            SET status = 'BLOCKED_UPSTREAM', reason = ?, finished_at = ?
            WHERE job_id = ? AND status = 'QUEUED'
            """,
            (reason, utc_now_iso(), job_id),
        )
    print(f"BLOCKED_UPSTREAM: {job_id} ({reason})")


def _evaluate_job_dependencies(
    conn: sqlite3.Connection,
    job: sqlite3.Row,
) -> str:
    """Return 'READY', 'WAITING', or 'BLOCKED' (transitioning QUEUED -> BLOCKED_UPSTREAM)."""
    cols = set(job.keys())
    job_id = str(job["job_id"])
    raw_dep = job["depends_on_job_id"] if "depends_on_job_id" in cols else None
    dep_id = str(raw_dep).strip() if raw_dep else ""
    raw_arts = job["required_artifacts_json"] if "required_artifacts_json" in cols else None
    try:
        req_artifacts = _parse_required_artifacts(raw_arts)
    except (json.JSONDecodeError, ValueError) as exc:
        _transition_blocked_upstream(
            conn, job_id, f"malformed required_artifacts_json ({exc})"
        )
        return "BLOCKED"

    if dep_id:
        up_row = conn.execute(
            "SELECT status FROM jobs WHERE job_id = ?",
            (dep_id,),
        ).fetchone()
        if up_row is None:
            _transition_blocked_upstream(
                conn, job_id, f"upstream job '{dep_id}' not found"
            )
            return "BLOCKED"
        up_status = str(up_row["status"]).upper()
        if up_status in ("FAILED", "CANCELLED", "BLOCKED_UPSTREAM"):
            _transition_blocked_upstream(
                conn, job_id, f"upstream job '{dep_id}' status={up_status}"
            )
            return "BLOCKED"
        if up_status != "DONE":
            return "WAITING"

    for art_path in req_artifacts:
        p = Path(art_path)
        try:
            ok = p.exists() and p.is_file() and p.stat().st_size > 0
        except OSError:
            ok = False
        if not ok:
            _transition_blocked_upstream(
                conn, job_id, f"missing or empty required artifact '{art_path}'"
            )
            return "BLOCKED"

    return "READY"


def _is_env_assignment(token: str) -> bool:
    if "=" not in token:
        return False
    key = token.split("=", 1)[0]
    return bool(key) and key.isidentifier()


def _normalize_milestone_sft_cmd(orig_cmd: str, target_py: str) -> str:
    """Idempotently normalize a milestone SFT shell command for single-GPU queue execution."""
    try:
        tokens = shlex.split(orig_cmd)
    except ValueError:
        tokens = orig_cmd.split()
    if not tokens:
        return orig_cmd

    changed = False
    exe_idx = 0
    while exe_idx < len(tokens) and _is_env_assignment(tokens[exe_idx]):
        exe_idx += 1

    has_alloc_conf = any(
        tok.startswith("PYTORCH_CUDA_ALLOC_CONF=") and "expandable_segments:True" in tok
        for tok in tokens[:exe_idx]
    )
    if not has_alloc_conf:
        tokens.insert(0, "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True")
        exe_idx += 1
        changed = True

    if exe_idx < len(tokens):
        exe_tok = tokens[exe_idx]
        exe_base = os.path.basename(exe_tok).lower()
        if exe_base.startswith("python") and exe_tok != target_py:
            tokens[exe_idx] = target_py
            changed = True
        elif (
            exe_base == "env"
            and exe_idx + 1 < len(tokens)
            and os.path.basename(tokens[exe_idx + 1]).lower().startswith("python")
            and tokens[exe_idx + 1] != target_py
        ):
            tokens[exe_idx + 1] = target_py
            changed = True

    for idx in range(exe_idx + 1, len(tokens)):
        if tokens[idx] == "--device" and idx + 1 < len(tokens) and tokens[idx + 1] == "cuda:1":
            tokens[idx + 1] = "cuda:0"
            changed = True
        elif tokens[idx] == "--device=cuda:1":
            tokens[idx] = "--device=cuda:0"
            changed = True

    if "--use-grad-ckpt" not in tokens:
        if "--optimizer" in tokens:
            opt_idx = tokens.index("--optimizer")
            insert_at = min(opt_idx + 2, len(tokens))
            tokens.insert(insert_at, "--use-grad-ckpt")
        else:
            tokens.append("--use-grad-ckpt")
        changed = True

    return shlex.join(tokens) if changed else orig_cmd


def normalize_queued_milestone_sft_jobs(
    conn: sqlite3.Connection,
    *,
    venv_python: str | Path | None = None,
) -> dict[str, Any]:
    """Idempotently normalize QUEUED milestone chat SFT jobs prior to dequeue.

    Performs zero SQLite writes when all matching QUEUED rows are already normalized.
    """
    target_py = (
        os.path.abspath(str(venv_python))
        if venv_python is not None
        else os.path.abspath(str(REPO_ROOT / ".venv" / "bin" / "python"))
    )
    rows = conn.execute(
        """
        SELECT job_id, cmd, vram_mib
        FROM jobs
        WHERE status = 'QUEUED'
          AND job_id LIKE ?
        ORDER BY rowid ASC
        """,
        (f"{MILESTONE_SFT_JOB_PREFIX}%",),
    ).fetchall()

    updates: list[tuple[str, int, str]] = []
    for row in rows:
        job_id = str(row["job_id"])
        orig_cmd = str(row["cmd"])
        orig_vram = int(row["vram_mib"])
        new_cmd = _normalize_milestone_sft_cmd(orig_cmd, target_py)
        if job_id.endswith(("_3.0B", "_3000M")):
            new_cmd = re.sub(
                r"--out-dir\s+/data/imm_v1_40_h150m_chat_sft(?=\s|$)",
                "--out-dir /data/imm_v1_40_h150m_chat_sft_3000m",
                new_cmd,
            )
        new_vram = (
            min(orig_vram, MILESTONE_SFT_MAX_VRAM_MIB)
            if orig_vram > MILESTONE_SFT_MAX_VRAM_MIB
            else orig_vram
        )
        if new_cmd != orig_cmd or new_vram != orig_vram:
            updates.append((new_cmd, new_vram, job_id))

    normalized_ids: list[str] = []
    if updates:
        for new_cmd, new_vram, job_id in updates:
            cur = conn.execute(
                """
                UPDATE jobs
                SET cmd = ?, vram_mib = ?
                WHERE job_id = ? AND status = 'QUEUED'
                """,
                (new_cmd, new_vram, job_id),
            )
            if cur.rowcount > 0:
                normalized_ids.append(job_id)
        if normalized_ids:
            conn.commit()

    return {
        "normalized_count": len(normalized_ids),
        "job_ids": normalized_ids,
    }


def _next_runnable_jobs(conn: sqlite3.Connection) -> list[sqlite3.Row]:
    """Return QUEUED jobs whose upstream dependencies and required artifacts are satisfied."""
    while True:
        queued = conn.execute(
            "SELECT * FROM jobs WHERE status = 'QUEUED' ORDER BY priority DESC, rowid ASC"
        ).fetchall()
        ready: list[sqlite3.Row] = []
        blocked_any = False
        for job in queued:
            state = _evaluate_job_dependencies(conn, job)
            if state == "BLOCKED":
                blocked_any = True
            elif state == "READY":
                ready.append(job)
        if not blocked_any:
            return ready


def cmd_enqueue(
    conn: sqlite3.Connection,
    status_json_path: Path,
    args: argparse.Namespace,
) -> int:
    initial_status = getattr(args, "initial_status", "QUEUED") or "QUEUED"
    if initial_status not in VALID_ENQUEUE_INITIAL_STATUSES:
        print(
            f"ERROR: invalid initial status {initial_status!r}; expected {VALID_ENQUEUE_INITIAL_STATUSES}",
            file=sys.stderr,
        )
        return 1
    raw_dep = getattr(args, "depends_on", None)
    depends_on_job_id = str(raw_dep).strip() if raw_dep and str(raw_dep).strip() else None
    raw_arts = getattr(args, "require_artifacts", None)
    art_list = [str(p).strip() for p in (raw_arts or []) if str(p).strip()]
    required_artifacts_json = json.dumps(art_list) if art_list else None
    try:
        conn.execute(
            """
            INSERT INTO jobs (
                job_id, priority, vram_mib, est_sec, gpu_pref, cmd, status, created_at,
                experiment_id, wave_id, step_total, flop_weight, spec_json,
                depends_on_job_id, required_artifacts_json
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                args.job_id,
                args.priority,
                args.vram_mib,
                args.est_sec,
                args.gpu_pref,
                args.cmd,
                initial_status,
                utc_now_iso(),
                getattr(args, "experiment_id", None),
                getattr(args, "wave_id", None),
                int(getattr(args, "step_total", 0) or 0),
                float(getattr(args, "flop_weight", 1.0) or 1.0),
                getattr(args, "spec_json", None),
                depends_on_job_id,
                required_artifacts_json,
            ),
        )
        conn.commit()
    except sqlite3.IntegrityError:
        print(f"ERROR: job_id '{args.job_id}' already exists.", file=sys.stderr)
        return 1

    gpus = poll_telemetry(conn, mock_apps_json=args.mock_apps_json)
    freeze = check_rule_a_freeze(gpus)
    write_status_mirror(conn, status_json_path, gpus, freeze)
    print(f"ENQUEUED {args.job_id} (status={initial_status}, priority={args.priority}, gpu_pref={args.gpu_pref})")
    return 0


def cmd_status(
    conn: sqlite3.Connection,
    status_json_path: Path,
    args: argparse.Namespace,
) -> int:
    gpus = poll_telemetry(conn, mock_apps_json=args.mock_apps_json)
    freeze = check_rule_a_freeze(gpus)
    payload = write_status_mirror(conn, status_json_path, gpus, freeze)

    if freeze:
        print(f"FREEZE_ACTIVE: {freeze}")
    if payload["drain_requested"]:
        print("DRAIN_REQUESTED: 1 (no new jobs will launch; running jobs finish cleanly)")
    for g in payload["gpus"]:
        ext_str = ", ".join(
            f"{p['pid']}({p['used_memory_mib']}MiB)" for p in g["external_ml_pids"]
        ) or "none"
        print(
            f"GPU {g['index']}: util={g['utilization_gpu_pct']}% "
            f"free={g['memory_free_mib']}MiB external_ml=[{ext_str}]"
        )
    c = payload["counts"]
    print(
        f"JOBS: QUEUED={c['QUEUED']} RUNNING={c['RUNNING']} "
        f"BLOCKED_UPSTREAM={c.get('BLOCKED_UPSTREAM', 0)} "
        f"HOLD_ALTERING={c.get('HOLD_ALTERING', 0)} "
        f"HOLD_AFTER_STAGE_D={c.get('HOLD_AFTER_STAGE_D', 0)} "
        f"DONE={c['DONE']} FAILED={c['FAILED']} CANCELLED={c.get('CANCELLED', 0)}"
    )
    for j in payload["jobs"]:
        dep_str = f" dep={j['depends_on_job_id']}" if j.get("depends_on_job_id") else ""
        rsn_str = f" reason={j['reason']}" if j.get("reason") else ""
        print(
            f"  - {j['job_id']} [{j['status']}] prio={j['priority']} pref={j['gpu_pref']} "
            f"rev={j.get('revision', 0)} gpu={j['gpu_index']} peak_vram={j['peak_vram_mib']}MiB "
            f"wall={j['wall_sec']}s rc={j['exit_code']}{dep_str}{rsn_str}"
        )
    return 0


def run_next(
    conn: sqlite3.Connection,
    status_json_path: Path,
    log_dir: Path,
    mock_apps_json: str | None = None,
    cotenancy_sample_sec: float = 5.0,
) -> str:
    gpus = poll_telemetry(conn, mock_apps_json=mock_apps_json)
    if is_drain_requested(conn):
        write_status_mirror(conn, status_json_path, gpus, check_rule_a_freeze(gpus))
        return "DRAIN_REQUESTED"

    freeze = check_rule_a_freeze(gpus)
    if freeze is not None:
        write_status_mirror(conn, status_json_path, gpus, freeze)
        return "FROZEN_BY_LATENCY_PROBE"

    has_queued = conn.execute(
        "SELECT 1 FROM jobs WHERE status = 'QUEUED' LIMIT 1"
    ).fetchone()
    if has_queued is None:
        write_status_mirror(conn, status_json_path, gpus, None)
        return "NO_QUEUED_JOBS"

    normalize_queued_milestone_sft_jobs(conn)
    queued = _next_runnable_jobs(conn)
    if not queued:
        write_status_mirror(conn, status_json_path, gpus, None)
        rem_queued = conn.execute(
            "SELECT COUNT(*) FROM jobs WHERE status = 'QUEUED'"
        ).fetchone()[0]
        return "WAITING_ON_UPSTREAM" if rem_queued > 0 else "BLOCKED_UPSTREAM"

    chosen_job: sqlite3.Row | None = None
    chosen_gpu: int | None = None
    chosen_mode = ""
    chosen_reason = ""
    saw_deferred = False

    for job in queued:
        g_idx, mode, reason = select_gpu_for_job(job, gpus)
        if g_idx is not None:
            if mode == "rule_c_cotenant":
                ok, gpus, err = _verify_cotenancy_second_sample(
                    conn, g_idx, cotenancy_sample_sec, mock_apps_json=mock_apps_json
                )
                if not ok:
                    if err and "Rule A" in err:
                        write_status_mirror(conn, status_json_path, gpus, err)
                        return "FROZEN_BY_LATENCY_PROBE"
                    continue
            chosen_job = job
            chosen_gpu = g_idx
            chosen_mode = mode
            chosen_reason = reason
            break
        if mode == "deferred":
            saw_deferred = True

    if chosen_job is None or chosen_gpu is None:
        write_status_mirror(conn, status_json_path, gpus, None)
        return "DEFERRED_BY_POLICY" if saw_deferred else "NO_ELIGIBLE_GPU"

    proc, _log_path, t0, pgid = _launch_job_subprocess(
        conn, chosen_job, chosen_gpu, chosen_mode, chosen_reason, log_dir
    )
    gpus_running = poll_telemetry(conn, mock_apps_json=mock_apps_json)
    write_status_mirror(conn, status_json_path, gpus_running, None)

    gpu_uuid = gpus[chosen_gpu].uuid
    peak_vram = 0
    while proc.poll() is None:
        v = _sample_pid_tree_vram_mib(
            gpu_uuid, proc.pid, pgid, mock_apps_json=mock_apps_json
        )
        if v > peak_vram:
            peak_vram = v
        time.sleep(0.25)

    v = _sample_pid_tree_vram_mib(
        gpu_uuid, proc.pid, pgid, mock_apps_json=mock_apps_json
    )
    if v > peak_vram:
        peak_vram = v

    wall_sec = time.monotonic() - t0
    rc = int(proc.returncode or 0)
    _finalize_job(conn, str(chosen_job["job_id"]), rc, wall_sec, peak_vram)

    gpus_after = poll_telemetry(conn, mock_apps_json=mock_apps_json)
    freeze_after = check_rule_a_freeze(gpus_after)
    write_status_mirror(conn, status_json_path, gpus_after, freeze_after)
    return f"{'DONE' if rc == 0 else 'FAILED'}:{chosen_job['job_id']}:gpu={chosen_gpu}:rc={rc}"


def cmd_run_next(
    conn: sqlite3.Connection,
    status_json_path: Path,
    log_dir: Path,
    args: argparse.Namespace,
) -> int:
    outcome = run_next(
        conn,
        status_json_path,
        log_dir,
        mock_apps_json=args.mock_apps_json,
        cotenancy_sample_sec=args.cotenancy_sample_sec,
    )
    print(outcome)
    if outcome.startswith("FAILED:"):
        return 1
    return 0


def cmd_drain(
    conn: sqlite3.Connection,
    status_json_path: Path,
    log_dir: Path,
    args: argparse.Namespace,
) -> int:
    deadline = time.monotonic() + float(args.timeout_s)
    active: dict[str, dict[str, Any]] = {}
    poll_sec = max(0.25, min(15.0, float(args.poll_sec)))

    while True:
        # 1. Reap finished jobs and sample peak VRAM for active jobs
        finished_ids: list[str] = []
        for job_id, info in active.items():
            proc: subprocess.Popen[bytes] = info["proc"]
            v = _sample_pid_tree_vram_mib(
                info["gpu_uuid"],
                proc.pid,
                info["pgid"],
                mock_apps_json=args.mock_apps_json,
            )
            if v > info["peak_vram"]:
                info["peak_vram"] = v
            rc = proc.poll()
            if rc is not None:
                wall_sec = time.monotonic() - info["t0"]
                _finalize_job(conn, job_id, int(rc), wall_sec, info["peak_vram"])
                finished_ids.append(job_id)
                print(
                    f"{'DONE' if rc == 0 else 'FAILED'}: {job_id} "
                    f"gpu={info['gpu_index']} wall={wall_sec:.2f}s peak_vram={info['peak_vram']}MiB rc={rc}"
                )
        for jid in finished_ids:
            active.pop(jid, None)

        gpus = poll_telemetry(conn, mock_apps_json=args.mock_apps_json)
        freeze = check_rule_a_freeze(gpus)

        # Graceful drain check: stop launching new jobs, let active jobs finish cleanly
        if is_drain_requested(conn):
            write_status_mirror(conn, status_json_path, gpus, freeze)
            if not active:
                queued_cnt = conn.execute(
                    "SELECT COUNT(*) FROM jobs WHERE status = 'QUEUED'"
                ).fetchone()[0]
                print(f"GRACEFUL_DRAIN_COMPLETE: active=0 remaining_queued={queued_cnt}")
                return 0
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                print("DRAIN_TIMEOUT: active jobs still running during graceful drain.")
                return 1
            time.sleep(min(0.25, remaining))
            continue

        if freeze is not None:
            queued_any = conn.execute(
                "SELECT 1 FROM jobs WHERE status = 'QUEUED' LIMIT 1"
            ).fetchone()
            write_status_mirror(conn, status_json_path, gpus, freeze)
            if not active and queued_any is None:
                print("DRAIN_COMPLETE: no active or queued jobs.")
                return 0
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                print(f"DRAIN_TIMEOUT: FROZEN_BY_LATENCY_PROBE ({freeze})")
                return 1
            time.sleep(min(0.25 if active else 15.0, remaining))
            continue

        normalize_queued_milestone_sft_jobs(conn)
        queued = _next_runnable_jobs(conn)

        # 2. Try to launch eligible jobs on free GPUs
        busy_gpus = {info["gpu_index"] for info in active.values()}
        non_deferred_remaining = False
        for job in queued:
            if is_drain_requested(conn):
                break
            g_idx, mode, reason = select_gpu_for_job(job, gpus, busy_gpu_indices=busy_gpus)
            if g_idx is not None:
                if mode == "rule_c_cotenant":
                    ok, gpus, err = _verify_cotenancy_second_sample(
                        conn,
                        g_idx,
                        args.cotenancy_sample_sec,
                        mock_apps_json=args.mock_apps_json,
                    )
                    if not ok:
                        non_deferred_remaining = True
                        continue
                proc, _lp, t0, pgid = _launch_job_subprocess(
                    conn, job, g_idx, mode, reason, log_dir
                )
                active[str(job["job_id"])] = {
                    "proc": proc,
                    "t0": t0,
                    "pgid": pgid,
                    "gpu_index": g_idx,
                    "gpu_uuid": gpus[g_idx].uuid,
                    "peak_vram": 0,
                }
                busy_gpus.add(g_idx)
                print(f"LAUNCHED: {job['job_id']} on gpu={g_idx} ({mode})")
            elif mode != "deferred":
                non_deferred_remaining = True

        gpus_after = poll_telemetry(conn, mock_apps_json=args.mock_apps_json)
        write_status_mirror(conn, status_json_path, gpus_after, None)

        if not active and not non_deferred_remaining:
            deferred_count = conn.execute(
                "SELECT COUNT(*) FROM jobs WHERE status = 'QUEUED'"
            ).fetchone()[0]
            print(f"DRAIN_COMPLETE: active=0 deferred_queued={deferred_count}")
            return 0

        remaining = deadline - time.monotonic()
        if remaining <= 0:
            print("DRAIN_TIMEOUT: timeout reached with remaining jobs.")
            return 1

        step_sleep = min(0.25 if active else poll_sec, remaining)
        time.sleep(step_sleep)


def _resolve_status_json_path(db_path: Path, status_json_arg: Path | None) -> Path:
    if status_json_arg is not None:
        return status_json_arg
    try:
        if db_path.resolve() == DEFAULT_DB_PATH.resolve():
            return DEFAULT_STATUS_JSON
    except OSError:
        if db_path == DEFAULT_DB_PATH:
            return DEFAULT_STATUS_JSON
    return db_path.parent / "gpu_queue_status.json"


def build_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--db-path", type=Path, default=DEFAULT_DB_PATH)
    common.add_argument("--log-dir", type=Path, default=DEFAULT_LOG_DIR)
    common.add_argument("--status-json", type=Path, default=None)
    common.add_argument("--mock-apps-json", type=str, default=None)

    parser = argparse.ArgumentParser(description="IMM Lab SQLite WAL GPU Queue v2")
    sub = parser.add_subparsers(dest="subcommand", required=True)

    p_enq = sub.add_parser("enqueue", parents=[common], help="Enqueue a GPU job")
    p_enq.add_argument("--job-id", required=True)
    p_enq.add_argument("--priority", type=int, required=True)
    p_enq.add_argument("--vram-mib", type=int, required=True)
    p_enq.add_argument("--est-sec", type=int, required=True)
    p_enq.add_argument("--gpu-pref", choices=VALID_GPU_PREFS, required=True)
    p_enq.add_argument("--cmd", required=True)
    p_enq.add_argument("--experiment-id", default=None)
    p_enq.add_argument("--wave-id", default=None)
    p_enq.add_argument("--step-total", type=int, default=0)
    p_enq.add_argument("--flop-weight", type=float, default=1.0)
    p_enq.add_argument("--spec-json", default=None)
    p_enq.add_argument(
        "--depends-on",
        default=None,
        help="Upstream job_id that must reach DONE before launching",
    )
    p_enq.add_argument(
        "--require-artifact",
        action="append",
        dest="require_artifacts",
        default=None,
        help="Required non-empty artifact file path before launching (repeatable)",
    )
    p_enq.add_argument(
        "--initial-status",
        choices=VALID_ENQUEUE_INITIAL_STATUSES,
        default="QUEUED",
        help="Initial job status (QUEUED or HOLD_AFTER_STAGE_D)",
    )

    p_next = sub.add_parser("run-next", parents=[common], help="Run next eligible job")
    p_next.add_argument("--cotenancy-sample-sec", type=float, default=5.0)

    p_drain = sub.add_parser("drain", parents=[common], help="Drain runnable queue jobs")
    p_drain.add_argument("--timeout-s", type=int, required=True)
    p_drain.add_argument("--poll-sec", type=float, default=5.0)
    p_drain.add_argument("--cotenancy-sample-sec", type=float, default=5.0)

    sub.add_parser("status", parents=[common], help="Print queue and GPU status")

    p_reg = sub.add_parser("register-experiment", parents=[common], help="Register a multi-job experiment")
    p_reg.add_argument("--experiment-id", required=True)
    p_reg.add_argument("--title", required=True)
    p_reg.add_argument("--mode", choices=VALID_EXPERIMENT_MODES, required=True)
    p_reg.add_argument("--metadata-json", default="{}")

    p_prop = sub.add_parser("propose-mutation", parents=[common], help="Propose adaptive mutation & hold QUEUED jobs")
    p_prop.add_argument("--proposal-id", default=None)
    p_prop.add_argument("--experiment-id", required=True)
    p_prop.add_argument("--trigger-job-id", default=None)
    p_prop.add_argument("--bad-metrics-json", required=True)
    p_prop.add_argument("--patch-json", required=True)
    p_prop.add_argument("--affected-job-ids", default=None)
    p_prop.add_argument("--role", default="worker")
    p_prop.add_argument("--rationale", default="")

    p_app = sub.add_parser("approve-mutation", parents=[common], help="Orchestrator HMAC-signed mutation approval")
    p_app.add_argument("--proposal-id", required=True)
    p_app.add_argument("--role", required=True)
    p_app.add_argument("--hmac-token", required=True)
    p_app.add_argument("--session-secret", default=os.environ.get("IMM_ORCHESTRATOR_SECRET", ""))
    p_app.add_argument("--runtime-model", default=SIGNED_BY_MODEL)
    p_app.add_argument("--rationale", default="")

    p_rej = sub.add_parser("reject-mutation", parents=[common], help="Orchestrator HMAC-signed mutation rejection")
    p_rej.add_argument("--proposal-id", required=True)
    p_rej.add_argument("--role", required=True)
    p_rej.add_argument("--hmac-token", required=True)
    p_rej.add_argument("--session-secret", default=os.environ.get("IMM_ORCHESTRATOR_SECRET", ""))
    p_rej.add_argument("--runtime-model", default=SIGNED_BY_MODEL)
    p_rej.add_argument("--rationale", default="")
    p_rej.add_argument("--prune", action="store_true", help="Cancel held jobs instead of resuming")

    sub.add_parser("graceful-drain", parents=[common], help="Set drain_requested=1 without killing active jobs")
    sub.add_parser("resume-queue", parents=[common], help="Clear drain_requested=0")

    p_cancel = sub.add_parser("cancel-job", parents=[common], help="Cancel a queued or running job safely")
    p_cancel.add_argument("--job-id", required=True)

    p_rel = sub.add_parser("release-stage-e", parents=[common], help="Release HOLD_AFTER_STAGE_D Stage-E jobs to QUEUED")
    p_rel.add_argument("--actor-role", default="orchestrator")
    p_rel.add_argument("--runtime-model", default=SIGNED_BY_MODEL)
    p_rel.add_argument("--rationale", default="")

    p_hold = sub.add_parser("hold-stage-e", parents=[common], help="Re-hold unstarted QUEUED Stage-E jobs to HOLD_AFTER_STAGE_D")
    p_hold.add_argument("--actor-role", default="orchestrator")
    p_hold.add_argument("--runtime-model", default=SIGNED_BY_MODEL)
    p_hold.add_argument("--rationale", default="")

    p_wait = sub.add_parser("wait-event", parents=[common], help="Event-driven wait for mutation proposal event")
    p_wait.add_argument("--timeout-s", type=float, default=30.0)
    p_wait.add_argument("--last-seq", type=int, default=None)

    p_exp = sub.add_parser("export-state-json", parents=[common], help="Export full queue.db v2 state JSON")
    p_exp.add_argument("--out", type=Path, default=None)

    p_norm = sub.add_parser(
        "normalize-milestone-sft",
        parents=[common],
        help="Idempotently normalize QUEUED milestone chat SFT jobs",
    )
    p_norm.add_argument("--db", dest="db_override", type=Path, default=None)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    db_path = getattr(args, "db_override", None) or args.db_path
    status_json = _resolve_status_json_path(db_path, args.status_json)
    conn = init_db(db_path)
    try:
        if args.subcommand == "enqueue":
            return cmd_enqueue(conn, status_json, args)
        if args.subcommand == "status":
            return cmd_status(conn, status_json, args)
        if args.subcommand == "run-next":
            return cmd_run_next(conn, status_json, args.log_dir, args)
        if args.subcommand == "drain":
            return cmd_drain(conn, status_json, args.log_dir, args)
        if args.subcommand == "register-experiment":
            try:
                res = register_experiment(
                    conn,
                    args.experiment_id,
                    args.title,
                    args.mode,
                    metadata=json.loads(args.metadata_json),
                )
            except ImmutableExperimentError as exc:
                print(f"ERROR: {exc}", file=sys.stderr)
                return 1
            print(json.dumps(res))
            return 0
        if args.subcommand == "propose-mutation":
            affected = (
                [s.strip() for s in args.affected_job_ids.split(",") if s.strip()]
                if args.affected_job_ids
                else None
            )
            res = propose_mutation(
                conn,
                proposal_id=args.proposal_id,
                experiment_id=args.experiment_id,
                trigger_job_id=args.trigger_job_id,
                bad_metrics=json.loads(args.bad_metrics_json),
                proposed_job_patch=json.loads(args.patch_json),
                affected_job_ids=affected,
                role=args.role,
                rationale=args.rationale,
                db_path=args.db_path,
            )
            print(json.dumps(res))
            return 0
        if args.subcommand == "approve-mutation":
            res = approve_mutation(
                conn,
                args.proposal_id,
                role=args.role,
                hmac_token=args.hmac_token,
                session_secret=args.session_secret,
                runtime_model=args.runtime_model,
                rationale=args.rationale,
                db_path=args.db_path,
            )
            print(json.dumps(res))
            return 0
        if args.subcommand == "reject-mutation":
            res = reject_mutation(
                conn,
                args.proposal_id,
                role=args.role,
                hmac_token=args.hmac_token,
                session_secret=args.session_secret,
                runtime_model=args.runtime_model,
                rationale=args.rationale,
                resume_jobs=not args.prune,
                db_path=args.db_path,
            )
            print(json.dumps(res))
            return 0
        if args.subcommand == "graceful-drain":
            set_drain_requested(conn, True)
            print(json.dumps({"drain_requested": True}))
            return 0
        if args.subcommand == "resume-queue":
            set_drain_requested(conn, False)
            print(json.dumps({"drain_requested": False}))
            return 0
        if args.subcommand == "cancel-job":
            res = cancel_job(conn, args.job_id)
            print(json.dumps(res))
            return 0
        if args.subcommand == "release-stage-e":
            try:
                res = release_stage_e(
                    args.db_path,
                    actor_role=args.actor_role,
                    runtime_model=args.runtime_model,
                    rationale=args.rationale,
                )
            except WorkerApprovalForbiddenError as exc:
                print(f"ERROR: {exc}", file=sys.stderr)
                return 1
            gpus = poll_telemetry(conn, mock_apps_json=args.mock_apps_json)
            write_status_mirror(conn, status_json, gpus, check_rule_a_freeze(gpus))
            print(json.dumps(res))
            return 0
        if args.subcommand == "hold-stage-e":
            try:
                res = hold_stage_e(
                    args.db_path,
                    actor_role=args.actor_role,
                    runtime_model=args.runtime_model,
                    rationale=args.rationale,
                )
            except WorkerApprovalForbiddenError as exc:
                print(f"ERROR: {exc}", file=sys.stderr)
                return 1
            gpus = poll_telemetry(conn, mock_apps_json=args.mock_apps_json)
            write_status_mirror(conn, status_json, gpus, check_rule_a_freeze(gpus))
            print(json.dumps(res))
            return 0
        if args.subcommand == "wait-event":
            ev = wait_for_mutation_event(
                args.db_path, timeout_s=args.timeout_s, last_seq=args.last_seq
            )
            print(json.dumps(ev if ev is not None else {"event": "timeout"}))
            return 0 if ev is not None else 1
        if args.subcommand == "export-state-json":
            state = export_state_dict(conn)
            txt = json.dumps(state, indent=2) + "\n"
            if args.out:
                args.out.parent.mkdir(parents=True, exist_ok=True)
                args.out.write_text(txt, encoding="utf-8")
            else:
                print(txt, end="")
            return 0
        if args.subcommand == "normalize-milestone-sft":
            res = normalize_queued_milestone_sft_jobs(conn)
            print(json.dumps(res))
            return 0
        return 2
    finally:
        conn.close()


if __name__ == "__main__":
    raise SystemExit(main())
