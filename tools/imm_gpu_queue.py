#!/usr/bin/env python3
"""Zero-dependency SQLite WAL GPU queue for IMM Lab (v1.38 Precursor).

Enforces latency freeze (Rule A), opposite/idle GPU priority (Rule B),
safe micro-co-tenancy fallback (Rule C), and both-idle deferral (Rule D).
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import sqlite3
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SIGNED_BY_MODEL = "Gemini 4 Hydrogen High (gemini-4-hydrogen-tiered-high)"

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
            uuid = str(g.get("uuid", f"MOCK-GPU-{idx}"))
            gpus[idx] = GpuTelemetry(
                index=idx,
                uuid=uuid,
                utilization_gpu=int(g.get("utilization_gpu", 0)),
                memory_free_mib=int(g.get("memory_free_mib", 11000)),
                external_ml_procs=[],
                queue_procs=[],
                gui_procs=[],
                other_ignored_procs=[],
            )
            uuid_to_idx[uuid] = idx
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
            uuid = parts[1]
            util = int(float(parts[2]))
            mem_free = int(float(parts[3]))
            gpus[idx] = GpuTelemetry(
                index=idx,
                uuid=uuid,
                utilization_gpu=util,
                memory_free_mib=mem_free,
                external_ml_procs=[],
                queue_procs=[],
                gui_procs=[],
                other_ignored_procs=[],
            )
            uuid_to_idx[uuid] = idx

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
            finished_at TEXT
        )
        """
    )
    conn.commit()
    return conn


def write_status_mirror(
    conn: sqlite3.Connection,
    status_json_path: Path,
    gpus: dict[int, GpuTelemetry],
    freeze_reason: str | None,
) -> dict[str, Any]:
    rows = conn.execute(
        "SELECT * FROM jobs ORDER BY priority DESC, rowid ASC"
    ).fetchall()
    counts = {"QUEUED": 0, "RUNNING": 0, "DONE": 0, "FAILED": 0}
    jobs_list: list[dict[str, Any]] = []
    for r in rows:
        st = str(r["status"])
        counts[st] = counts.get(st, 0) + 1
        jobs_list.append(
            {
                "job_id": r["job_id"],
                "priority": r["priority"],
                "vram_mib": r["vram_mib"],
                "est_sec": r["est_sec"],
                "gpu_pref": r["gpu_pref"],
                "cmd": r["cmd"],
                "status": st,
                "log_path": r["log_path"],
                "exit_code": r["exit_code"],
                "wall_sec": r["wall_sec"],
                "gpu_index": r["gpu_index"],
                "peak_vram_mib": r["peak_vram_mib"],
                "co_tenancy_mode": r["co_tenancy_mode"],
                "reason": r["reason"],
                "created_at": r["created_at"],
                "started_at": r["started_at"],
                "finished_at": r["finished_at"],
            }
        )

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
        "schema_version": "1.0",
        "signed_by_model": SIGNED_BY_MODEL,
        "updated_at_utc": utc_now_iso(),
        "db_path": str(conn.execute("PRAGMA database_list").fetchone()[2]),
        "freeze_active": freeze_reason is not None,
        "freeze_reason": freeze_reason,
        "gpus": gpu_list,
        "counts": counts,
        "jobs": jobs_list,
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


def cmd_enqueue(
    conn: sqlite3.Connection,
    status_json_path: Path,
    args: argparse.Namespace,
) -> int:
    try:
        conn.execute(
            """
            INSERT INTO jobs (job_id, priority, vram_mib, est_sec, gpu_pref, cmd, status, created_at)
            VALUES (?, ?, ?, ?, ?, ?, 'QUEUED', ?)
            """,
            (
                args.job_id,
                args.priority,
                args.vram_mib,
                args.est_sec,
                args.gpu_pref,
                args.cmd,
                utc_now_iso(),
            ),
        )
        conn.commit()
    except sqlite3.IntegrityError:
        print(f"ERROR: job_id '{args.job_id}' already exists.", file=sys.stderr)
        return 1

    gpus = poll_telemetry(conn, mock_apps_json=args.mock_apps_json)
    freeze = check_rule_a_freeze(gpus)
    write_status_mirror(conn, status_json_path, gpus, freeze)
    print(f"ENQUEUED {args.job_id} (priority={args.priority}, gpu_pref={args.gpu_pref})")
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
        f"DONE={c['DONE']} FAILED={c['FAILED']}"
    )
    for j in payload["jobs"]:
        print(
            f"  - {j['job_id']} [{j['status']}] prio={j['priority']} pref={j['gpu_pref']} "
            f"gpu={j['gpu_index']} peak_vram={j['peak_vram_mib']}MiB "
            f"wall={j['wall_sec']}s rc={j['exit_code']}"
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
    freeze = check_rule_a_freeze(gpus)
    if freeze is not None:
        write_status_mirror(conn, status_json_path, gpus, freeze)
        return "FROZEN_BY_LATENCY_PROBE"

    queued = conn.execute(
        "SELECT * FROM jobs WHERE status = 'QUEUED' ORDER BY priority DESC, rowid ASC"
    ).fetchall()
    if not queued:
        write_status_mirror(conn, status_json_path, gpus, None)
        return "NO_QUEUED_JOBS"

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
    poll_sec = max(5.0, min(15.0, float(args.poll_sec)))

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
        queued = conn.execute(
            "SELECT * FROM jobs WHERE status = 'QUEUED' ORDER BY priority DESC, rowid ASC"
        ).fetchall()

        if freeze is not None:
            write_status_mirror(conn, status_json_path, gpus, freeze)
            if not active and not queued:
                print("DRAIN_COMPLETE: no active or queued jobs.")
                return 0
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                print(f"DRAIN_TIMEOUT: FROZEN_BY_LATENCY_PROBE ({freeze})")
                return 1
            time.sleep(min(0.25 if active else 15.0, remaining))
            continue

        # 2. Try to launch eligible jobs on free GPUs
        busy_gpus = {info["gpu_index"] for info in active.values()}
        non_deferred_remaining = False
        for job in queued:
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


def build_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--db-path", type=Path, default=DEFAULT_DB_PATH)
    common.add_argument("--log-dir", type=Path, default=DEFAULT_LOG_DIR)
    common.add_argument("--status-json", type=Path, default=DEFAULT_STATUS_JSON)
    common.add_argument("--mock-apps-json", type=str, default=None)

    parser = argparse.ArgumentParser(description="IMM Lab SQLite WAL GPU Queue")
    sub = parser.add_subparsers(dest="subcommand", required=True)

    p_enq = sub.add_parser("enqueue", parents=[common], help="Enqueue a GPU job")
    p_enq.add_argument("--job-id", required=True)
    p_enq.add_argument("--priority", type=int, required=True)
    p_enq.add_argument("--vram-mib", type=int, required=True)
    p_enq.add_argument("--est-sec", type=int, required=True)
    p_enq.add_argument("--gpu-pref", choices=VALID_GPU_PREFS, required=True)
    p_enq.add_argument("--cmd", required=True)

    p_next = sub.add_parser("run-next", parents=[common], help="Run next eligible job")
    p_next.add_argument("--cotenancy-sample-sec", type=float, default=5.0)

    p_drain = sub.add_parser("drain", parents=[common], help="Drain runnable queue jobs")
    p_drain.add_argument("--timeout-s", type=int, required=True)
    p_drain.add_argument("--poll-sec", type=float, default=5.0)
    p_drain.add_argument("--cotenancy-sample-sec", type=float, default=5.0)

    sub.add_parser("status", parents=[common], help="Print queue and GPU status")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    conn = init_db(args.db_path)
    try:
        if args.subcommand == "enqueue":
            return cmd_enqueue(conn, args.status_json, args)
        if args.subcommand == "status":
            return cmd_status(conn, args.status_json, args)
        if args.subcommand == "run-next":
            return cmd_run_next(conn, args.status_json, args.log_dir, args)
        if args.subcommand == "drain":
            return cmd_drain(conn, args.status_json, args.log_dir, args)
        return 2
    finally:
        conn.close()


if __name__ == "__main__":
    raise SystemExit(main())
