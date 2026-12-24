"""Stage D Early Scout Runner (Scouts 1..5) with Cuda0SafetyWatchdog & 1,450 MiB VRAM Cap.

Tier Scope: EARLY_SCOUT_NON_CONFIRMATORY
Invariants:
- /data/imm_v1_38_stageb_run is STRICTLY READ-ONLY.
- All outputs go exclusively to /data/imm_v1_38_stage_d_early_scout/ (or --out-dir).
- NEVER touches imm-v138-multiday.service, cuda:1, or IMMUTABLE_CONFIRMATORY jobs in queue.db.
- Strict IEEE FP32 (allow_tf32=False), ddof=1, zero AST scaffolds.
"""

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
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")

import argparse
import copy
from datetime import datetime, timezone
import gc
import json
from pathlib import Path
import random
import subprocess
import sys
import threading
import time
from typing import Any

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from tokenizers import Tokenizer

from imm_v1_11_1_stress.stats_utils import configure_determinism
from imm_v1_19_ext.datasets_1_19 import BOS_ID, DEFAULT_DATASET_DIR, EOS_ID, PAD_ID, ROOMS
from imm_v1_36_scaling.micro_pools_1_36 import compute_aux_mse_v136, compute_beta_sparsity_loss_v136
from imm_v1_38_precursor.models_1_38 import (
    V138_TIERS,
    _Wave5ParallelIMMDualBaseLM,
    build_v138_model,
    enforce_strict_fp32,
)
from imm_v1_38_precursor.probes_1_38 import _build_p1_dataset, _collate_p1
from imm_v1_38_precursor.run_multiday_pure_lm_campaign import (
    CAMPAIGN_ARMS,
    PG19_CORPUS_DIR,
    S3_STATES,
    _build_s2_episode,
    _build_s3_episode,
    _eval_pg19_split,
    _load_pg19_memmaps,
    _sample_pg19_batch,
)
from imm_v1_38_precursor.telemetry_1_38 import (
    mean_std_ddof1,
    measure_o1_state_bytes,
    summarize_calibrated_metrics,
)
from imm_v1_38_stage_d import SIGNED_BY_MODEL
from imm_v1_38_stage_d.code_sandbox import run_python_in_sandbox
from imm_v1_38_stage_d.phase_d1_kinematics import (
    CausalTFIMMVelocityGraft,
    compute_trajectory_kinematics_g1,
)
from imm_v1_38_stage_d.phase_d2_d3_d4_chat import (
    _compute_l2_anchor_loss,
    _load_chat_jsonl,
    _prepare_chat_tensors,
    _sft_lr_multiplier,
    _weighted_masked_sft_ce,
    evaluate_bad_result_rules,
    run_d4_cross_session_battery,
)
from imm_v1_38_stage_d.phase_d5_code import (
    _load_jsonl,
    _select_concise_code_test_rows,
    align_code_prompt_signature,
    evaluate_python_syntax,
)
from imm_v1_38_stage_d.phase_d6_general_viability import (
    BOOTH_CAPACITY_PER_HEAD,
    ZeroGradEvalGuard,
    _prefill_chunked_session,
    _score_candidate_nll,
    assert_zero_grad_eval,
    run_d6a_compositional_icl,
    run_d6d_spd8_abstention,
)
from imm_v1_38_stage_d.session_persistence import (
    advance_session_prefix,
    build_stage_d_optimizer,
    generate_from_session,
    init_session_state,
    load_session,
    save_session,
)
from imm_v1_38_stage_d.stage_d_corpora import CODE_CORPUS_DIR
from imm_v1_38_stage_d.tokenizer_codec import StageDTokenizerCodec

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_STAGE_B_DIR = Path("/data/imm_v1_38_stageb_run")
DEFAULT_OUT_DIR = Path("/data/imm_v1_38_stage_d_early_scout")
DEFAULT_QUEUE_DB = Path("/tmp/imm_lab_queue/queue.db")
TIER_SCOPE = "EARLY_SCOUT_NON_CONFIRMATORY"
CUDA0_VRAM_FRACTION = 0.12
CUDA0_PREFLIGHT_MIN_FREE_MIB = 6500
CUDA0_YIELD_MIN_FREE_MIB = 5500
CUDA0_MAX_TEMP_C = 70
CUDA0_MAX_BATCH_SIZE = 2
CUDA0_PID_VRAM_CAP_MIB = 2048


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    with tmp.open("w", encoding="utf-8") as fh:
        fh.write(text)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    _atomic_write_text(path, json.dumps(payload, indent=2) + "\n")


def _atomic_save_ckpt(path: Path, obj: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    with tmp.open("wb") as fh:
        torch.save(obj, fh)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def _append_log(log_path: Path, msg: str) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    line = f"[{_utc_now()}] [{SIGNED_BY_MODEL}] {msg}\n"
    with log_path.open("a", encoding="utf-8") as fh:
        fh.write(line)
        fh.flush()


def _is_cuda_oom_error(exc: BaseException) -> bool:
    if isinstance(exc, torch.cuda.OutOfMemoryError):
        return True
    if isinstance(exc, RuntimeError):
        txt = str(exc).lower()
        return ("out of memory" in txt) or ("cuda out of memory" in txt)
    return False


def _clear_cuda_cache_if_needed(dev: torch.device) -> None:
    if dev.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(dev)
        torch.cuda.empty_cache()


def _peak_vram_mib(dev: torch.device) -> float:
    if dev.type == "cuda" and torch.cuda.is_available():
        return float(torch.cuda.max_memory_allocated(dev) / (1024.0 * 1024.0))
    return 0.0


def _reset_peak_vram(dev: torch.device) -> None:
    if dev.type == "cuda" and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(dev)


def query_cuda0_telemetry() -> dict[str, Any]:
    """Query GPU 0 (RTX 5070) telemetry via pynvml or nvidia-smi, plus per-PID VRAM & multiday state."""
    free_mib = -1
    used_mib = -1
    temp_c = 999
    util_gpu = -1
    cur_pid = int(os.getpid())
    pid_used_mib = 0
    pid_query_ok = False
    source = "unavailable"

    used_pynvml = False
    try:
        import pynvml  # type: ignore[import-not-found]

        pynvml.nvmlInit()
        try:
            handle = pynvml.nvmlDeviceGetHandleByIndex(0)
            mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
            free_mib = int(mem.free // (1024 * 1024))
            used_mib = int(mem.used // (1024 * 1024))
            temp_c = int(pynvml.nvmlDeviceGetTemperature(handle, pynvml.NVML_TEMPERATURE_GPU))
            util = pynvml.nvmlDeviceGetUtilizationRates(handle)
            util_gpu = int(util.gpu)
            try:
                procs = pynvml.nvmlDeviceGetComputeRunningProcesses(handle)
                for p_info in procs:
                    if int(p_info.pid) == cur_pid and p_info.usedGpuMemory is not None:
                        pid_used_mib = int(p_info.usedGpuMemory) // (1024 * 1024)
                pid_query_ok = True
            except Exception:
                pid_query_ok = False
            source = "pynvml"
            used_pynvml = True
        finally:
            pynvml.nvmlShutdown()
    except Exception:
        used_pynvml = False

    if not used_pynvml:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--id=0",
                "--query-gpu=memory.free,memory.used,temperature.gpu,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            first_line = proc.stdout.strip().splitlines()[0]
            parts = [p.strip() for p in first_line.split(",")]
            if len(parts) >= 4:
                free_mib = int(float(parts[0]))
                used_mib = int(float(parts[1]))
                temp_c = int(float(parts[2]))
                util_gpu = int(float(parts[3]))
                source = "nvidia-smi"

    if not pid_query_ok:
        p_apps = subprocess.run(
            [
                "nvidia-smi",
                "--id=0",
                "--query-compute-apps=pid,used_memory",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        if p_apps.returncode == 0:
            pid_query_ok = True
            for line in p_apps.stdout.splitlines():
                if not line.strip():
                    continue
                parts = [p.strip() for p in line.split(",")]
                if len(parts) >= 2:
                    try:
                        if int(parts[0]) == cur_pid:
                            pid_used_mib = int(float(parts[1]))
                    except ValueError:
                        pass

    svc = subprocess.run(
        ["systemctl", "--user", "is-active", "imm-v138-multiday.service"],
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    svc_status = svc.stdout.strip() or svc.stderr.strip() or f"rc={svc.returncode}"
    multiday_active = (svc.returncode == 0) and (svc_status == "active")

    return {
        "timestamp_utc": _utc_now(),
        "gpu_index": 0,
        "source": source,
        "free_vram_mib": free_mib,
        "used_vram_mib": used_mib,
        "pid": cur_pid,
        "pid_used_vram_mib": pid_used_mib,
        "pid_vram_cap_mib": CUDA0_PID_VRAM_CAP_MIB,
        "pid_query_ok": bool(pid_query_ok),
        "temp_c": temp_c,
        "utilization_gpu": util_gpu,
        "multiday_service_status": svc_status,
        "multiday_active": bool(multiday_active),
    }


def preflight_cuda0() -> dict[str, Any]:
    """Assert GPU 0 safety invariants before launching any cuda:0 scout."""
    tel = query_cuda0_telemetry()
    failures: list[str] = []
    if tel["free_vram_mib"] < CUDA0_PREFLIGHT_MIN_FREE_MIB:
        failures.append(f"free_vram_mib={tel['free_vram_mib']} < {CUDA0_PREFLIGHT_MIN_FREE_MIB}")
    if int(tel["pid_used_vram_mib"]) > CUDA0_PID_VRAM_CAP_MIB:
        failures.append(f"pid_used_vram_mib={tel['pid_used_vram_mib']} > {CUDA0_PID_VRAM_CAP_MIB}")
    if tel["temp_c"] > CUDA0_MAX_TEMP_C:
        failures.append(f"temp_c={tel['temp_c']} > {CUDA0_MAX_TEMP_C}")
    if not tel["multiday_active"]:
        failures.append(f"imm-v138-multiday.service status={tel['multiday_service_status']!r}")
    if failures:
        raise RuntimeError(f"Cuda0SafetyWatchdog preflight_cuda0 failed: {'; '.join(failures)}")
    return tel


def enforce_cuda0_cap(batch_size: int = CUDA0_MAX_BATCH_SIZE) -> torch.device:
    """Enforce exclusive GPU 0, 12% VRAM cap (<=1,450 MiB), allow_tf32=False, nice>=15, bs<=2."""
    if int(batch_size) > CUDA0_MAX_BATCH_SIZE:
        raise ValueError(f"batch_size={batch_size} exceeds CUDA0_MAX_BATCH_SIZE={CUDA0_MAX_BATCH_SIZE}")

    cvd = os.environ.get("CUDA_VISIBLE_DEVICES")
    if cvd is not None and cvd.strip() != "0":
        raise RuntimeError(f"CUDA_VISIBLE_DEVICES must be '0' for cuda:0 scouts, got {cvd!r}")
    if cvd is None:
        os.environ["CUDA_VISIBLE_DEVICES"] = "0"

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available for cuda:0 scout")
    if torch.cuda.device_count() != 1:
        raise RuntimeError(f"Expected exactly 1 visible GPU (GPU 0), got count={torch.cuda.device_count()}")

    torch.cuda.set_device(0)
    torch.cuda.set_per_process_memory_fraction(CUDA0_VRAM_FRACTION, 0)
    enforce_strict_fp32()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    try:
        cur_nice = os.nice(0)
        if cur_nice < 15:
            os.nice(15 - cur_nice)
    except OSError:
        pass

    return torch.device("cuda:0")


class Cuda0SafetyWatchdog:
    """Background 30s hardware safety watchdog for GPU 0 (RTX 5070)."""

    def __init__(
        self,
        log_path: Path,
        poll_interval_s: float = 30.0,
        min_free_mib: int = CUDA0_YIELD_MIN_FREE_MIB,
        max_temp_c: int = CUDA0_MAX_TEMP_C,
        pid_vram_cap_mib: int = CUDA0_PID_VRAM_CAP_MIB,
    ) -> None:
        self.log_path = log_path
        self.poll_interval_s = float(poll_interval_s)
        self.min_free_mib = int(min_free_mib)
        self.max_temp_c = int(max_temp_c)
        self.pid_vram_cap_mib = int(pid_vram_cap_mib)
        self.yield_event = threading.Event()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self.yielded: bool = False
        self.yield_reason: str | None = None
        self.preflight_tel: dict[str, Any] | None = None
        self.poll_count: int = 0
        self.lowest_free_vram_mib: int | None = None
        self.highest_temp_c: int | None = None
        self.max_pid_vram_mib: int = 0
        self.last_tel: dict[str, Any] | None = None

    def _record_sample(self, tel: dict[str, Any]) -> None:
        with self._lock:
            self.poll_count += 1
            self.last_tel = tel
            fv = int(tel["free_vram_mib"])
            tc = int(tel["temp_c"])
            pv = int(tel.get("pid_used_vram_mib", 0))
            if self.lowest_free_vram_mib is None or fv < self.lowest_free_vram_mib:
                self.lowest_free_vram_mib = fv
            if self.highest_temp_c is None or tc > self.highest_temp_c:
                self.highest_temp_c = tc
            if pv > self.max_pid_vram_mib:
                self.max_pid_vram_mib = pv

            reasons: list[str] = []
            if fv < self.min_free_mib:
                reasons.append(f"free_vram_mib={fv} < {self.min_free_mib}")
            if pv > self.pid_vram_cap_mib:
                reasons.append(f"pid_used_vram_mib={pv} > {self.pid_vram_cap_mib}")
            if tc > self.max_temp_c:
                reasons.append(f"temp_c={tc} > {self.max_temp_c}")
            if not bool(tel["multiday_active"]):
                reasons.append(f"multiday_inactive={tel['multiday_service_status']!r}")

            if reasons and not self.yielded:
                self.yielded = True
                self.yield_reason = "; ".join(reasons)
                self.yield_event.set()
                _append_log(self.log_path, f"WATCHDOG_YIELD yielded=true reason={self.yield_reason}")

    def _loop(self) -> None:
        while not self._stop_event.wait(self.poll_interval_s):
            try:
                tel = query_cuda0_telemetry()
                self._record_sample(tel)
            except Exception as exc:
                with self._lock:
                    if not self.yielded:
                        self.yielded = True
                        self.yield_reason = f"telemetry_query_error:{exc}"
                        self.yield_event.set()
                        _append_log(self.log_path, f"WATCHDOG_YIELD yielded=true reason={self.yield_reason}")

    def start(self) -> dict[str, Any]:
        tel = preflight_cuda0()
        self.preflight_tel = tel
        self._record_sample(tel)
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._loop, name="cuda0-safety-watchdog", daemon=True)
        self._thread.start()
        _append_log(
            self.log_path,
            f"WATCHDOG_STARTED free_vram_mib={tel['free_vram_mib']} pid_vram_mib={tel.get('pid_used_vram_mib', 0)}/{self.pid_vram_cap_mib} temp_c={tel['temp_c']} multiday={tel['multiday_active']}",
        )
        return tel

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.0)

    def telemetry_summary(self) -> dict[str, Any]:
        with self._lock:
            return {
                "cuda0_memory_fraction_cap": CUDA0_VRAM_FRACTION,
                "pid_vram_cap_mib": self.pid_vram_cap_mib,
                "max_pid_vram_mib": self.max_pid_vram_mib,
                "preflight": self.preflight_tel,
                "poll_interval_s": self.poll_interval_s,
                "poll_count": self.poll_count,
                "lowest_free_vram_mib": self.lowest_free_vram_mib,
                "highest_temp_c": self.highest_temp_c,
                "yielded": bool(self.yielded),
                "yield_reason": self.yield_reason,
                "last_sample": self.last_tel,
            }

    def __enter__(self) -> Cuda0SafetyWatchdog:
        self.start()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> bool:
        self.stop()
        return False


def _load_stageb_model(
    stageb_dir: Path,
    tier: str,
    arm: str,
    candidate: str,
    seed: int,
    dev: torch.device,
) -> tuple[nn.Module, dict[str, Any]]:
    """Read-only load of a completed Stage-B checkpoint from /data/imm_v1_38_stageb_run."""
    ckpt_p = stageb_dir / "jobs" / f"{tier}__{arm}__s{seed}" / "ckpt_latest.pt"
    if not ckpt_p.exists():
        raise FileNotFoundError(f"Missing Stage-B checkpoint (read-only): {ckpt_p}")
    model = build_v138_model(candidate, tier_name=tier, device="cpu")
    raw = torch.load(ckpt_p, map_location="cpu", weights_only=False)
    sd = raw.get("model_state_dict", raw.get("model", raw))
    if not isinstance(sd, dict):
        raise ValueError(f"Unexpected checkpoint state_dict format in {ckpt_p}")
    incompat = model.load_state_dict(sd, strict=True)
    model = model.to(dev)
    model.eval()
    meta = {
        "ckpt_path_readonly": str(ckpt_p),
        "stageb_step": int(raw.get("step", -1)),
        "strict_load": True,
        "missing_keys": len(incompat.missing_keys),
        "unexpected_keys": len(incompat.unexpected_keys),
    }
    return model, meta


def _update_results_file(
    out_dir: Path,
    scout_key: str,
    scout_payload: dict[str, Any],
    watchdog_summary: dict[str, Any] | None,
) -> Path:
    res_p = out_dir / "early_scout_results.json"
    doc: dict[str, Any] = {}
    if res_p.exists():
        try:
            loaded = json.loads(res_p.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                doc = loaded
        except Exception:
            doc = {}

    scouts_map = doc.get("scouts")
    if not isinstance(scouts_map, dict):
        scouts_map = {}
    scouts_map[scout_key] = scout_payload

    doc["schema"] = "imm_v1_38_stage_d_early_scout_v1"
    doc["tier_scope"] = TIER_SCOPE
    doc["signed_by_model"] = SIGNED_BY_MODEL
    doc["timestamp_utc"] = _utc_now()
    doc["stageb_dir_readonly"] = str(DEFAULT_STAGE_B_DIR)
    if watchdog_summary is not None:
        doc["watchdog_telemetry"] = watchdog_summary
    elif "watchdog_telemetry" not in doc:
        doc["watchdog_telemetry"] = {"mode": "cpu_only_no_gpu_watchdog"}
    doc["scouts"] = scouts_map
    _atomic_write_json(res_p, doc)
    return res_p


def run_scout_1(stageb_dir: Path, out_dir: Path) -> dict[str, Any]:
    """Scout 1 (CPU ONLY): D4a session round-trip (S..XL s101) + D1-G1 kinematics (M, L s101..s103)."""
    enforce_strict_fp32()
    dev = torch.device("cpu")
    t0 = time.perf_counter()
    log_p = out_dir / "logs" / "early_scout.log"
    _append_log(log_p, "SCOUT_1_START device=cpu")

    # Part A: D4a session save/load round-trip across S_250k, M_1M, L_4M, XL_10M (s101)
    torch.manual_seed(101)
    p1 = torch.randint(4, 500, (1, 17), dtype=torch.long, device=dev)
    p2 = torch.randint(4, 500, (1, 13), dtype=torch.long, device=dev)
    full_seq = torch.cat([p1, p2], dim=1)
    sess_dir = out_dir / "ckpts" / "scout1_sessions"
    sess_dir.mkdir(parents=True, exist_ok=True)

    d4a_records: list[dict[str, Any]] = []
    for tier in ("S_250k", "M_1M", "L_4M", "XL_10M"):
        for arm, cand in CAMPAIGN_ARMS:
            mod, ckpt_meta = _load_stageb_model(stageb_dir, tier, arm, cand, 101, dev)
            with torch.no_grad():
                _, lg_contig = mod.generate(
                    full_seq, max_new_tokens=6, eos_token_id=None, temperature=0.0, return_logits=True
                )
                b1 = init_session_state(mod, p1)
                sp = sess_dir / f"{tier}__{arm}__s101.pt"
                blob_bytes = save_session(mod, b1, sp)
                b1_rel = load_session(mod, sp, "cpu")
                _, lg_mem, _ = generate_from_session(
                    mod, b1, prompt_ids=p2, max_new_tokens=6, eos_token_id=None, temperature=0.0, return_logits=True
                )
                _, lg_rel, b2_rel = generate_from_session(
                    mod, b1_rel, prompt_ids=p2, max_new_tokens=6, eos_token_id=None, temperature=0.0, return_logits=True
                )
            reload_diff = float((lg_mem - lg_rel).abs().amax().item())
            parity_diff = float((lg_contig - lg_rel).abs().amax().item())
            o1_bytes = int(b1["o1_state_bytes"])
            o1_diff = abs(int(b2_rel["o1_state_bytes"]) - o1_bytes) if arm != "CausalTF-RoPE-Fair-LM" else 0
            d4a_records.append(
                {
                    "tier": tier,
                    "arm": arm,
                    "seed": 101,
                    "ckpt_meta": ckpt_meta,
                    "reload_logit_diff": reload_diff,
                    "generate_parity_diff": parity_diff,
                    "o1_state_bytes": o1_bytes,
                    "o1_byte_diff": o1_diff,
                    "session_file_bytes": int(blob_bytes),
                }
            )
            del mod
            gc.collect()

    # Part B: D1-G1 kinematics on M_1M & L_4M (s101..s103)
    tok = Tokenizer.from_file(str(DEFAULT_DATASET_DIR / "tokenizer_1_19.json"))
    pg_mms = _load_pg19_memmaps(PG19_CORPUS_DIR)
    rng = np.random.default_rng(7711)
    g1_n = 16
    s2_eps = [_build_s2_episode(tok, pg_mms["val"], 128, rng) for _ in range(g1_n)]
    mlen = 0
    for ep in s2_eps:
        if len(ep["prompt_ids"]) > mlen:
            mlen = len(ep["prompt_ids"])
    arr = np.full((g1_n, mlen), PAD_ID, dtype=np.int64)
    fm = np.zeros((g1_n, mlen), dtype=bool)
    for bi, ep in enumerate(s2_eps):
        n = len(ep["prompt_ids"])
        arr[bi, :n] = ep["prompt_ids"]
        fm[bi, :n] = ep["fact_tok_mask"]
    g1_ids = torch.from_numpy(arr).to(dev)
    g1_fmask = torch.from_numpy(fm).to(dev)

    g1_records: list[dict[str, Any]] = []
    g1_summary: dict[str, dict[str, Any]] = {}
    for tier in ("M_1M", "L_4M"):
        g1_summary[tier] = {}
        for arm, cand in CAMPAIGN_ARMS:
            arm_rows: list[dict[str, Any]] = []
            for seed in (101, 102, 103):
                mod, ckpt_meta = _load_stageb_model(stageb_dir, tier, arm, cand, seed, dev)
                kin = compute_trajectory_kinematics_g1(mod, g1_ids, g1_fmask)
                row = {"tier": tier, "arm": arm, "seed": int(seed), "ckpt_meta": ckpt_meta, **kin}
                g1_records.append(row)
                arm_rows.append(row)
                del mod
                gc.collect()
            g1_summary[tier][arm] = {
                "r2_linear": mean_std_ddof1([r["r2_linear"] for r in arm_rows]),
                "r2_orthogonal": mean_std_ddof1([r["r2_orthogonal"] for r in arm_rows]),
                "turning_curvature_rad": mean_std_ddof1([r["turning_curvature_rad"] for r in arm_rows]),
                "entity_velocity_snr": mean_std_ddof1([r["entity_velocity_snr"] for r in arm_rows]),
                "entity_velocity_snr_db": mean_std_ddof1([r["entity_velocity_snr_db"] for r in arm_rows]),
            }

    wall_s = float(time.perf_counter() - t0)
    _append_log(log_p, f"SCOUT_1_DONE wall_s={wall_s:.2f}")
    return {
        "scout": 1,
        "name": "D4a_D1_G1_CPU",
        "device": "cpu",
        "yielded": False,
        "wall_s": wall_s,
        "peak_vram_mib": 0.0,
        "d4a_session_roundtrip": d4a_records,
        "d1_g1_summary_ddof1": g1_summary,
        "d1_g1_records": g1_records,
    }


def _train_eval_p1_bs2(
    model: nn.Module,
    p1_exs: list[Any],
    n_steps: int,
    lr_base: float,
    dev: torch.device,
    seed: int,
    watchdog: Cuda0SafetyWatchdog,
) -> tuple[dict[str, Any], bool]:
    configure_determinism(seed)
    opt = build_stage_d_optimizer(model, lr_base=lr_base, weight_decay=0.01, fix_l0_ff2_mup=True)
    is_imm_like = hasattr(model, "layers") and len(getattr(model, "layers", [])) > 0
    n_half = len(p1_exs) // 2
    tr_exs = p1_exs[:n_half]
    ev_exs = p1_exs[n_half:]
    rng = np.random.default_rng(int(seed) * 41 + 3)

    bs = 2
    model.train()
    for _ in range(int(n_steps)):
        if watchdog.yield_event.is_set():
            return {"p1_mean_acc": 0.0, "p1_by_lag": {}, "partial": True}, True
        idxs = rng.integers(0, len(tr_exs), size=bs)
        batch = [tr_exs[int(i)] for i in idxs]
        x, t_pos, tgt = _collate_p1(batch, dev)
        opt.zero_grad(set_to_none=True)
        lg, _ = model.forward_lm(x)
        lg_pos = lg[torch.arange(bs, device=dev), t_pos]
        loss = F.cross_entropy(lg_pos, tgt)
        if is_imm_like:
            loss = loss + compute_aux_mse_v136(model, 0.15, 0.0) + compute_beta_sparsity_loss_v136(model)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

    model.eval()
    by_lag: dict[str, list[float]] = {}
    with torch.no_grad():
        for start in range(0, len(ev_exs), bs):
            if watchdog.yield_event.is_set():
                return {"p1_mean_acc": 0.0, "p1_by_lag": {}, "partial": True}, True
            sub = ev_exs[start : start + bs]
            x_ev, t_pos_ev, tgt_ev = _collate_p1(sub, dev)
            lg_ev, _ = model.forward_lm(x_ev)
            ev_rows = torch.arange(len(sub), device=dev)
            preds = lg_ev[ev_rows, t_pos_ev].topk(1, dim=-1).indices.squeeze(-1)
            for bi, ex in enumerate(sub):
                lag_k = str(int(ex.lag_d))
                hit = 1.0 if int(preds[bi].item()) == int(tgt_ev[bi].item()) else 0.0
                by_lag.setdefault(lag_k, []).append(hit)
    lag_acc = {k: float(sum(v) / len(v)) for k, v in sorted(by_lag.items(), key=lambda kv: int(kv[0]))}
    mean_acc = float(sum(lag_acc.values()) / len(lag_acc)) if lag_acc else 0.0
    return {"p1_mean_acc": mean_acc, "p1_by_lag": lag_acc, "partial": False}, False


def _train_eval_s2_bs2(
    model: nn.Module,
    tok: Tokenizer,
    pg_mms: dict[str, np.memmap],
    n_steps: int,
    n_eval: int,
    lr_base: float,
    dev: torch.device,
    seed: int,
    watchdog: Cuda0SafetyWatchdog,
    ctx_len: int = 128,
) -> tuple[dict[str, float], bool]:
    configure_determinism(seed)
    opt = build_stage_d_optimizer(model, lr_base=lr_base, weight_decay=0.01, fix_l0_ff2_mup=True)
    is_imm_like = hasattr(model, "layers") and len(getattr(model, "layers", [])) > 0
    room_ids = [int(tok.encode(" " + r).ids[0]) for r in ROOMS]
    rng = np.random.default_rng(int(seed) * 73 + 9)
    bs = 2
    tr_eps = [_build_s2_episode(tok, pg_mms["train"], int(ctx_len), rng) for _ in range(int(n_steps) * bs)]

    model.train()
    for st in range(int(n_steps)):
        if watchdog.yield_event.is_set():
            return {"s2_acc": 0.0, "partial": 1.0}, True
        batch = tr_eps[st * bs : (st + 1) * bs]
        mlen = 0
        for ep in batch:
            if len(ep["full_ids"]) > mlen:
                mlen = len(ep["full_ids"])
        arr = np.full((bs, mlen), PAD_ID, dtype=np.int64)
        am = np.zeros((bs, mlen), dtype=bool)
        for bi, ep in enumerate(batch):
            n = len(ep["full_ids"])
            arr[bi, :n] = ep["full_ids"]
            am[bi, :n] = ep["ans_tok_mask"]
        inp = torch.from_numpy(arr).to(dev)
        ans_m = torch.from_numpy(am).to(dev)
        opt.zero_grad(set_to_none=True)
        lg, _ = model.forward_lm(inp)
        pred = lg[:, :-1, :].reshape(-1, lg.shape[-1])
        tgt = inp[:, 1:].reshape(-1)
        m = ans_m[:, 1:].reshape(-1) & (tgt != PAD_ID)
        loss = F.cross_entropy(pred[m], tgt[m])
        if is_imm_like:
            loss = loss + compute_aux_mse_v136(model, 0.15, 0.0) + compute_beta_sparsity_loss_v136(model)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

    model.eval()
    hits = 0
    with torch.no_grad():
        for _ in range(int(n_eval)):
            if watchdog.yield_event.is_set():
                return {"s2_acc": 0.0, "partial": 1.0}, True
            ex = _build_s2_episode(tok, pg_mms["test"], int(ctx_len), rng)
            pt = torch.tensor(ex["prompt_ids"], dtype=torch.long, device=dev).unsqueeze(0)
            lg, _ = model.forward_lm(pt)
            pred_idx = int(lg[0, -1, room_ids].topk(1, dim=-1).indices.item())
            if pred_idx == int(ex["target_room_idx"]):
                hits += 1
    return {"s2_acc": float(hits / float(n_eval))}, False


def run_scout_2(
    stageb_dir: Path,
    out_dir: Path,
    dev: torch.device,
    watchdog: Cuda0SafetyWatchdog,
) -> dict[str, Any]:
    """Scout 2 (cuda:0 guarded): D1-G2 Static vs Velocity Graft vs Native IMM-PureLM (M_1M s101)."""
    enforce_strict_fp32()
    _reset_peak_vram(dev)
    t0 = time.perf_counter()
    log_p = out_dir / "logs" / "early_scout.log"
    _append_log(log_p, "SCOUT_2_START device=cuda:0 tier=M_1M seed=101")

    seed = 101
    tier = "M_1M"
    tok = Tokenizer.from_file(str(DEFAULT_DATASET_DIR / "tokenizer_1_19.json"))
    pg_mms = _load_pg19_memmaps(PG19_CORPUS_DIR)
    p1_exs = _build_p1_dataset(
        lags_d=[1, 2, 4, 6, 9, 12, 16, 20, 24],
        phases=[0, 1, 7, 14, 15],
        seed=seed,
        n_per_pair=4,
        n_single_block_lt16=4,
    )
    lr_base = float(V138_TIERS[tier]["lr_base"])

    frozen_tf, tf_meta = _load_stageb_model(
        stageb_dir, tier, "CausalTF-RoPE-Fair-LM", "causal_tf_rope_fair_lm", seed, dev
    )
    for p in frozen_tf.parameters():
        p.requires_grad_(False)
    frozen_tf.eval()

    native_imm, imm_meta = _load_stageb_model(
        stageb_dir, tier, "IMM-PureLM", "arch5_dft64_2rot1stat_bbarneg_par_l1_tied_p1", seed, dev
    )
    native_init_sd = {k: v.clone().cpu() for k, v in native_imm.state_dict().items()}
    del native_imm
    _clear_cuda_cache_if_needed(dev)

    arm_results: dict[str, Any] = {}
    yielded = False
    for arm_name in ("StaticGraft", "VelocityGraft", "Native-IMM-PureLM"):
        if watchdog.yield_event.is_set():
            yielded = True
            break

        def _build_arm() -> nn.Module:
            if arm_name == "StaticGraft":
                return CausalTFIMMVelocityGraft(frozen_tf, tier_name=tier, use_velocity=False).to(dev)
            if arm_name == "VelocityGraft":
                return CausalTFIMMVelocityGraft(frozen_tf, tier_name=tier, use_velocity=True).to(dev)
            m = build_v138_model("arch5_dft64_2rot1stat_bbarneg_par_l1_tied_p1", tier_name=tier, device="cpu")
            m.load_state_dict(native_init_sd, strict=True)
            return m.to(dev)

        m_p1 = _build_arm()
        p1_r, y1 = _train_eval_p1_bs2(m_p1, p1_exs, n_steps=40, lr_base=lr_base, dev=dev, seed=seed, watchdog=watchdog)
        del m_p1
        _clear_cuda_cache_if_needed(dev)
        if y1:
            yielded = True
            arm_results[arm_name] = {"partial": True, "p1": p1_r}
            break

        m_s2 = _build_arm()
        s2_r, y2 = _train_eval_s2_bs2(
            m_s2, tok, pg_mms, n_steps=48, n_eval=32, lr_base=lr_base, dev=dev, seed=seed, watchdog=watchdog, ctx_len=128
        )
        del m_s2
        _clear_cuda_cache_if_needed(dev)
        arm_results[arm_name] = {**p1_r, **s2_r}
        if y2:
            yielded = True
            break

    del frozen_tf
    _clear_cuda_cache_if_needed(dev)
    wall_s = float(time.perf_counter() - t0)
    peak_mib = _peak_vram_mib(dev)
    _append_log(log_p, f"SCOUT_2_DONE wall_s={wall_s:.2f} peak_vram_mib={peak_mib:.1f} yielded={yielded}")
    return {
        "scout": 2,
        "name": "D1_G2_M1M_Graft_vs_Native",
        "device": str(dev),
        "tier": tier,
        "seed": seed,
        "yielded": yielded,
        "wall_s": wall_s,
        "peak_vram_mib": peak_mib,
        "checkpoint_sources": {"frozen_tf": tf_meta, "native_imm": imm_meta},
        "arms": arm_results,
    }


def _eval_d0_single_ctx_with_fallback(
    model: nn.Module,
    exs: list[dict[str, Any]],
    cls_ids: list[int],
    key_idx: str,
    key_str: str,
    tok: Tokenizer,
    dev: torch.device,
    watchdog: Cuda0SafetyWatchdog,
) -> tuple[dict[str, Any], bool, bool]:
    """Evaluate bs=1 S2/S3 queries on dev; fallback single batch to CPU on OOM without loosening 1,450 MiB cap."""
    exact_hits = 0
    eos_hits = 0
    cls_logits: list[np.ndarray] = []
    cls_tgts: list[int] = []
    fallback_cpu = False
    yielded = False

    def _run_one(ex: dict[str, Any], target_dev: torch.device) -> tuple[np.ndarray, int, bool, bool]:
        p_t = torch.tensor(ex["prompt_ids"], dtype=torch.long, device=target_dev).unsqueeze(0)
        out_ids, lg_gen = model.generate(
            p_t, max_new_tokens=6, eos_token_id=EOS_ID, temperature=0.0, return_logits=True
        )
        cls_row = lg_gen[0, 0, cls_ids].cpu().numpy()
        tail = out_ids[0, len(ex["prompt_ids"]) :].tolist()
        eos_ok = EOS_ID in tail
        ans_toks = tail[: tail.index(EOS_ID)] if eos_ok else tail
        hit_ok = tok.decode(ans_toks).strip() == ex[key_str]
        return cls_row, int(ex[key_idx]), eos_ok, hit_ok

    with torch.no_grad():
        for ex in exs:
            if watchdog.yield_event.is_set():
                yielded = True
                break
            cur_dev = torch.device("cpu") if fallback_cpu else dev
            try:
                cls_row, tgt_i, eos_ok, hit_ok = _run_one(ex, cur_dev)
            except Exception as exc:
                if (not fallback_cpu) and _is_cuda_oom_error(exc):
                    _clear_cuda_cache_if_needed(dev)
                    model.to("cpu")
                    fallback_cpu = True
                    cls_row, tgt_i, eos_ok, hit_ok = _run_one(ex, torch.device("cpu"))
                else:
                    raise
            cls_logits.append(cls_row)
            cls_tgts.append(tgt_i)
            if eos_ok:
                eos_hits += 1
            if hit_ok:
                exact_hits += 1

    if fallback_cpu and dev.type == "cuda" and (not yielded):
        _clear_cuda_cache_if_needed(dev)
        model.to(dev)

    n_done = len(cls_logits)
    if n_done == 0:
        return {
            "n_eval": 0,
            "free_gen_exact_match": 0.0,
            "eos_clean_stop_rate": 0.0,
            "acc": 0.0,
            "ece_15": 0.0,
            "eval_fallback_cpu": fallback_cpu,
        }, fallback_cpu, yielded

    cal = summarize_calibrated_metrics(np.stack(cls_logits, axis=0), np.asarray(cls_tgts, dtype=np.int64))
    return {
        "n_eval": n_done,
        "free_gen_exact_match": float(exact_hits / float(n_done)),
        "eos_clean_stop_rate": float(eos_hits / float(n_done)),
        "acc": float(cal["acc"]),
        "ece_15": float(cal["ece_15"]),
        "eval_fallback_cpu": fallback_cpu,
    }, fallback_cpu, yielded


def run_scout_3(
    stageb_dir: Path,
    out_dir: Path,
    dev: torch.device,
    watchdog: Cuda0SafetyWatchdog,
) -> dict[str, Any]:
    """Scout 3 (cuda:0 guarded): D0-Early XL_10M s101 512-step ctx=256 bs=2 + N=128 256..32k eval."""
    enforce_strict_fp32()
    _reset_peak_vram(dev)
    t0 = time.perf_counter()
    log_p = out_dir / "logs" / "early_scout.log"
    ckpt_dir = out_dir / "ckpts"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    _append_log(log_p, "SCOUT_3_START device=cuda:0 tier=XL_10M seed=101")

    tier = "XL_10M"
    seed = 101
    adapt_steps = 512
    train_ctx_len = 256
    bs = 2
    eval_n = 128
    ctx_lens: tuple[int, ...] = (256, 1024, 4096, 16384, 32768)

    tok = Tokenizer.from_file(str(DEFAULT_DATASET_DIR / "tokenizer_1_19.json"))
    pg_mms = _load_pg19_memmaps(PG19_CORPUS_DIR)
    room_ids = [int(tok.encode(" " + r).ids[0]) for r in ROOMS]
    state_ids = [int(tok.encode(" " + s).ids[0]) for s in S3_STATES]

    arm_reports: dict[str, Any] = {}
    yielded = False

    for arm, cand in CAMPAIGN_ARMS:
        if watchdog.yield_event.is_set():
            yielded = True
            break

        configure_determinism(seed)
        model, ckpt_meta = _load_stageb_model(stageb_dir, tier, arm, cand, seed, dev)
        if hasattr(model, "use_grad_ckpt"):
            model.use_grad_ckpt = True

        lr_base = float(V138_TIERS[tier]["lr_base"])
        opt = build_stage_d_optimizer(model, lr_base=lr_base, weight_decay=0.01, fix_l0_ff2_mup=True)
        is_imm = hasattr(model, "layers") and len(getattr(model, "layers", [])) > 0

        rng_tr = np.random.default_rng(int(seed) * 1301 + 7)
        ad_pool = [
            (_build_s2_episode if (i % 2 == 0) else _build_s3_episode)(tok, pg_mms["val"], train_ctx_len, rng_tr)
            for i in range(adapt_steps * bs)
        ]

        ad_losses: list[float] = []
        model.train()
        arm_yielded = False
        for step_idx in range(adapt_steps):
            if watchdog.yield_event.is_set():
                arm_yielded = True
                yielded = True
                _atomic_save_ckpt(
                    ckpt_dir / f"scout3_{arm}_s{seed}_yielded.pt",
                    {"step": step_idx, "arm": arm, "model": model.state_dict(), "ad_losses": ad_losses},
                )
                break
            batch = ad_pool[step_idx * bs : (step_idx + 1) * bs]
            mlen = 0
            for ep in batch:
                if len(ep["full_ids"]) > mlen:
                    mlen = len(ep["full_ids"])
            arr = np.full((bs, mlen), PAD_ID, dtype=np.int64)
            am = np.zeros((bs, mlen), dtype=bool)
            for bi, ep in enumerate(batch):
                n = len(ep["full_ids"])
                arr[bi, :n] = ep["full_ids"]
                am[bi, :n] = ep["ans_tok_mask"]
            inp = torch.from_numpy(arr).to(dev)
            ans_m = torch.from_numpy(am).to(dev)
            opt.zero_grad(set_to_none=True)
            lg, _ = model.forward_lm(inp)
            pred = lg[:, :-1, :].reshape(-1, lg.shape[-1])
            tgt = inp[:, 1:].reshape(-1)
            m = ans_m[:, 1:].reshape(-1) & (tgt != PAD_ID)
            loss = F.cross_entropy(pred[m], tgt[m])
            if is_imm:
                loss = loss + compute_aux_mse_v136(model, 0.15, 0.0) + compute_beta_sparsity_loss_v136(model)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            ad_losses.append(float(loss.item()))

        del opt
        if hasattr(model, "use_grad_ckpt"):
            model.use_grad_ckpt = False
        model.eval()
        _clear_cuda_cache_if_needed(dev)

        eval_res: dict[str, dict[str, Any]] = {"S2": {}, "S3": {}}
        any_fallback_cpu = False
        if not arm_yielded:
            _atomic_save_ckpt(
                ckpt_dir / f"scout3_{arm}_s{seed}_adapted.pt",
                {"step": adapt_steps, "arm": arm, "model": model.state_dict(), "ad_losses": ad_losses},
            )
            rng_ev = np.random.default_rng(int(seed) * 1901 + 11)
            for task_name, builder, cls_ids, key_idx, key_str in [
                ("S2", _build_s2_episode, room_ids, "target_room_idx", "target_room"),
                ("S3", _build_s3_episode, state_ids, "target_state_idx", "target_state"),
            ]:
                if arm_yielded:
                    break
                for c_len in ctx_lens:
                    exs = [builder(tok, pg_mms["test"], int(c_len), rng_ev) for _ in range(eval_n)]
                    ctx_metrics, used_cpu, y_ev = _eval_d0_single_ctx_with_fallback(
                        model, exs, cls_ids, key_idx, key_str, tok, dev, watchdog
                    )
                    if used_cpu:
                        any_fallback_cpu = True
                    eval_res[task_name][str(c_len)] = {"context_len": int(c_len), **ctx_metrics}
                    _clear_cuda_cache_if_needed(dev)
                    if y_ev:
                        arm_yielded = True
                        yielded = True
                        break

        o1_info: dict[str, int]
        try:
            o1_info = measure_o1_state_bytes(model, model_dev := next(model.parameters()).device, len_a=16, len_b=256)
            del model_dev
        except Exception as exc:
            if _is_cuda_oom_error(exc):
                _clear_cuda_cache_if_needed(dev)
                model.to("cpu")
                o1_info = measure_o1_state_bytes(model, torch.device("cpu"), len_a=16, len_b=256)
                any_fallback_cpu = True
            else:
                raise

        arm_reports[arm] = {
            "tier": tier,
            "arm": arm,
            "seed": seed,
            "ckpt_meta": ckpt_meta,
            "adapt_steps_done": len(ad_losses),
            "adapt_final_loss": float(ad_losses[-1]) if ad_losses else 0.0,
            "eval_fallback_cpu": any_fallback_cpu,
            "yielded": arm_yielded,
            "o1_byte_diff": int(o1_info["o1_byte_diff"]),
            "o1_bytes": int(o1_info["o1_bytes_len_a"]),
            "eval": eval_res,
        }
        del model
        gc.collect()
        _clear_cuda_cache_if_needed(dev)
        if yielded:
            break

    wall_s = float(time.perf_counter() - t0)
    peak_mib = _peak_vram_mib(dev)
    _append_log(log_p, f"SCOUT_3_DONE wall_s={wall_s:.2f} peak_vram_mib={peak_mib:.1f} yielded={yielded}")
    return {
        "scout": 3,
        "name": "D0_Early_XL10M_32k_Equalizer",
        "device": str(dev),
        "tier": tier,
        "seed": seed,
        "yielded": yielded,
        "wall_s": wall_s,
        "peak_vram_mib": peak_mib,
        "arms": arm_reports,
    }


@assert_zero_grad_eval
def _run_d6b_k4_to_64(
    model: nn.Module,
    arm: str,
    dev: torch.device,
    *,
    seed: int = 101,
    k_grid: tuple[int, ...] = (4, 8, 16, 32, 64),
    ctx_lens: tuple[int, ...] = (512, 2048, 8192, 16384),
) -> dict[str, Any]:
    """Zero-grad MQAR & UUID passkey copying for K in (4, 8, 16, 32, 64) at bs=1."""
    codec = StageDTokenizerCodec()
    is_imm = isinstance(model, _Wave5ParallelIMMDualBaseLM)
    analytical_cap = int(model.h_cab) * BOOTH_CAPACITY_PER_HEAD if is_imm else None
    rng = np.random.default_rng(int(seed) * 4099 + 3)

    if arm == "CausalTF-RoPE-Fair-LM":
        o1_info = {"o1_state_bytes": 0, "o1_bytes_len_a": 0, "o1_bytes_len_b": 0, "o1_byte_diff": 0}
    else:
        o1_info = measure_o1_state_bytes(model, dev, len_a=16, len_b=ctx_lens[-1])

    grid_results: dict[str, dict[str, Any]] = {}
    for ctx_len in ctx_lens:
        ctx_key = str(ctx_len)
        grid_results[ctx_key] = {}
        n_fill_words = int(ctx_len) // 4 if int(ctx_len) // 4 >= 4 else 4
        distractor = " ".join(["manuscript"] * n_fill_words)
        for k_pairs in k_grid:
            kv_pairs: list[tuple[str, str]] = []
            for ki in range(int(k_pairs)):
                hex_k = f"{int(rng.integers(0x1000, 0xFFFF)):04x}"
                hex_v = f"{int(rng.integers(0x100000, 0xFFFFFF)):06x}"
                kv_pairs.append((f"KEY_{ki:03d}_{hex_k}", f"UUID_{hex_v}"))
            kv_text = "\n".join(f"Store {k} = {v}." for k, v in kv_pairs)
            ctx_text = f"System: Recall exact UUID passkeys.\n{kv_text}\n{distractor}\n"
            ctx_ids = [BOS_ID] + codec.encode(ctx_text)
            bundle = _prefill_chunked_session(model, ctx_ids, dev)

            n_q = k_pairs if k_pairs < 8 else 8
            q_indices = [int(i) for i in np.linspace(0, k_pairs - 1, num=n_q, dtype=np.int64)]
            hits = 0
            nlls: list[float] = []
            for qi in q_indices:
                qk, qv = kv_pairs[qi]
                q_ids = codec.encode(f"Query {qk} -> ")
                _, q_bundle = advance_session_prefix(model, bundle, torch.tensor([q_ids], dtype=torch.long, device=dev))
                nlls.append(_score_candidate_nll(model, q_bundle, codec.encode(qv), dev))
                gen_ids, _ = generate_from_session(
                    model, q_bundle, max_new_tokens=8, eos_token_id=EOS_ID, temperature=0.0
                )
                if qv in codec.decode(gen_ids[0].tolist()):
                    hits += 1

            n_nll = len(nlls) if len(nlls) > 0 else 1
            grid_results[ctx_key][str(k_pairs)] = {
                "ctx_len": int(ctx_len),
                "k_pairs": int(k_pairs),
                "n_queries": int(n_q),
                "exact_copy_acc": float(hits / float(n_q)),
                "mean_passkey_nll": float(sum(nlls) / float(n_nll)),
                "analytical_l1_booth_capacity": analytical_cap,
                "k_over_capacity_ratio": float(k_pairs) / float(analytical_cap) if analytical_cap else None,
            }

    return {
        "schema": "imm_v1_38_stage_d_d6b_early_v1",
        "arm": arm,
        "zero_grad_enforced": True,
        "k_grid": list(k_grid),
        "analytical_l1_booth_capacity": analytical_cap,
        "o1_state_bytes": int(o1_info["o1_state_bytes"]),
        "o1_byte_diff": int(o1_info["o1_byte_diff"]),
        "mqar_grid": grid_results,
    }


def _run_d6_probe_with_oom_fallback(
    probe_fn: Any,
    model: nn.Module,
    arm: str,
    dev: torch.device,
    **kwargs: Any,
) -> tuple[dict[str, Any], bool]:
    """Run a strict ZeroGradEvalGuard probe at bs=1 on dev, falling back to CPU cleanly on CUDA OOM."""
    try:
        res = probe_fn(model, arm, dev, **kwargs)
        return res, False
    except Exception as exc:
        if dev.type == "cuda" and _is_cuda_oom_error(exc):
            _clear_cuda_cache_if_needed(dev)
            model.to("cpu")
            res = probe_fn(model, arm, torch.device("cpu"), **kwargs)
            res["eval_fallback_cpu"] = True
            _clear_cuda_cache_if_needed(dev)
            model.to(dev)
            return res, True
        raise


def run_scout_4(
    stageb_dir: Path,
    out_dir: Path,
    dev: torch.device,
    watchdog: Cuda0SafetyWatchdog,
) -> dict[str, Any]:
    """Scout 4 (cuda:0 guarded): D6-Early Zero-Grad Viability (M_1M & XL_10M s101 across all 3 arms)."""
    enforce_strict_fp32()
    _reset_peak_vram(dev)
    t0 = time.perf_counter()
    log_p = out_dir / "logs" / "early_scout.log"
    _append_log(log_p, "SCOUT_4_START device=cuda:0 tiers=M_1M,XL_10M seed=101")

    records: list[dict[str, Any]] = []
    yielded = False
    seed = 101

    for tier in ("M_1M", "XL_10M"):
        if yielded:
            break
        for arm, cand in CAMPAIGN_ARMS:
            if watchdog.yield_event.is_set():
                yielded = True
                break
            configure_determinism(seed)
            model, ckpt_meta = _load_stageb_model(stageb_dir, tier, arm, cand, seed, dev)
            model.eval()
            any_cpu_fb = False

            with ZeroGradEvalGuard(model):
                assert not torch.is_grad_enabled()

            d6a, fb_a = _run_d6_probe_with_oom_fallback(
                run_d6a_compositional_icl, model, arm, dev, smoke=False, seed=seed
            )
            any_cpu_fb = any_cpu_fb or fb_a
            if watchdog.yield_event.is_set():
                yielded = True
                records.append({"tier": tier, "arm": arm, "seed": seed, "d6a": d6a, "eval_fallback_cpu": any_cpu_fb, "partial": True})
                del model
                gc.collect()
                _clear_cuda_cache_if_needed(dev)
                break

            d6b, fb_b = _run_d6_probe_with_oom_fallback(
                _run_d6b_k4_to_64,
                model,
                arm,
                dev,
                seed=seed,
                k_grid=(4, 8, 16, 32, 64),
                ctx_lens=(512, 2048, 8192, 16384),
            )
            any_cpu_fb = any_cpu_fb or fb_b
            if watchdog.yield_event.is_set():
                yielded = True
                records.append({"tier": tier, "arm": arm, "seed": seed, "d6a": d6a, "d6b": d6b, "eval_fallback_cpu": any_cpu_fb, "partial": True})
                del model
                gc.collect()
                _clear_cuda_cache_if_needed(dev)
                break

            d6d, fb_d = _run_d6_probe_with_oom_fallback(
                run_d6d_spd8_abstention, model, arm, dev, smoke=False
            )
            any_cpu_fb = any_cpu_fb or fb_d

            records.append(
                {
                    "tier": tier,
                    "arm": arm,
                    "seed": seed,
                    "ckpt_meta": ckpt_meta,
                    "zero_grad_enforced": True,
                    "eval_fallback_cpu": any_cpu_fb,
                    "d6a": d6a,
                    "d6b": d6b,
                    "d6d": d6d,
                }
            )
            del model
            gc.collect()
            _clear_cuda_cache_if_needed(dev)

    wall_s = float(time.perf_counter() - t0)
    peak_mib = _peak_vram_mib(dev)
    _append_log(log_p, f"SCOUT_4_DONE wall_s={wall_s:.2f} peak_vram_mib={peak_mib:.1f} yielded={yielded}")
    return {
        "scout": 4,
        "name": "D6_Early_ZeroGrad_Viability",
        "device": str(dev),
        "tiers": ["M_1M", "XL_10M"],
        "seed": seed,
        "zero_grad_enforced": True,
        "yielded": yielded,
        "wall_s": wall_s,
        "peak_vram_mib": peak_mib,
        "records": records,
    }


def _run_joint_sft_steps_bs2(
    model: nn.Module,
    chat_data: list[tuple[torch.Tensor, torch.Tensor]],
    code_data: list[tuple[torch.Tensor, torch.Tensor]],
    pg_train_mm: np.memmap | None,
    n_steps: int,
    lr_base: float,
    dev: torch.device,
    seed: int,
    watchdog: Cuda0SafetyWatchdog,
    *,
    pg19_replay_mix: float = 0.50,
    pg19_replay_seq_len: int = 128,
    eos_loss_weight: float = 4.0,
    lambda_anchor: float = 3e-3,
) -> tuple[list[float], bool]:
    """Run jointly interleaved Chat + Code + PG-19 replay SFT with warmup/cosine LR & L2 anchor."""
    with torch.no_grad():
        anchor_params = [(p, p.clone()) for p in model.parameters() if p.requires_grad]

    opt = build_stage_d_optimizer(model, lr_base=lr_base, weight_decay=0.01, fix_l0_ff2_mup=True)
    init_group_lrs = [float(g["lr"]) for g in opt.param_groups]
    is_imm = hasattr(model, "layers") and len(getattr(model, "layers", [])) > 0
    rng_np = np.random.default_rng(int(seed) * 2027 + 5)
    bs = 2
    losses: list[float] = []
    model.train()
    for step_idx in range(int(n_steps)):
        if watchdog.yield_event.is_set():
            model.eval()
            return losses, True

        lr_mult = _sft_lr_multiplier(step_idx, int(n_steps), warmup_frac=0.15, end_lr_ratio=0.15)
        for grp, g_lr in zip(opt.param_groups, init_group_lrs):
            grp["lr"] = float(g_lr) * lr_mult

        if chat_data and code_data:
            i_chat = int(rng_np.integers(0, len(chat_data)))
            i_code = int(rng_np.integers(0, len(code_data)))
            batch = [chat_data[i_chat], code_data[i_code]]
        else:
            pool = chat_data if chat_data else code_data
            idxs = rng_np.integers(0, len(pool), size=bs)
            batch = [pool[int(i)] for i in idxs]

        mlen = 0
        for seq_t, _ in batch:
            if int(seq_t.shape[0]) > mlen:
                mlen = int(seq_t.shape[0])
        inp = torch.full((bs, mlen), PAD_ID, dtype=torch.long, device=dev)
        mask = torch.zeros((bs, mlen), dtype=torch.bool, device=dev)
        for bi, (seq_t, m_t) in enumerate(batch):
            n = int(seq_t.shape[0])
            inp[bi, :n] = seq_t.to(dev)
            mask[bi, :n] = m_t.to(dev)

        opt.zero_grad(set_to_none=True)
        lg, _ = model.forward_lm(inp)
        ce_sft = _weighted_masked_sft_ce(lg, inp, mask, eos_loss_weight=eos_loss_weight)
        aux_sft = (
            compute_aux_mse_v136(model, 0.15, 0.0) + 3.0 * compute_beta_sparsity_loss_v136(model)
            if is_imm
            else ce_sft.new_zeros(())
        )

        if pg_train_mm is not None and float(pg19_replay_mix) > 0.0:
            pg_xb = _sample_pg19_batch(pg_train_mm, bs, int(pg19_replay_seq_len), rng_np, dev)
            pg_lg, _ = model.forward_lm(pg_xb)
            pg_pred = pg_lg[:, :-1, :].reshape(-1, pg_lg.shape[-1])
            pg_tgt = pg_xb[:, 1:].reshape(-1)
            ce_pg19 = F.cross_entropy(pg_pred, pg_tgt)
            aux_pg = (
                compute_aux_mse_v136(model, 0.15, 0.0) + 3.0 * compute_beta_sparsity_loss_v136(model)
                if is_imm
                else ce_sft.new_zeros(())
            )
            mix = float(pg19_replay_mix)
            loss = (1.0 - mix) * (ce_sft + aux_sft) + mix * (ce_pg19 + aux_pg)
        else:
            loss = ce_sft + aux_sft

        loss = loss + _compute_l2_anchor_loss(anchor_params, lambda_anchor, loss)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        losses.append(float(loss.item()))
    model.eval()
    return losses, False


def _run_p3_long_with_2k_adiff(
    model: nn.Module,
    arm: str,
    dev: torch.device,
    watchdog: Cuda0SafetyWatchdog,
    turn_counts: tuple[int, ...] = (8, 16, 32, 64),
    n_per_turn_count: int = 2,
    distractor_tokens_per_turn: int = 48,
) -> tuple[dict[str, Any], bool]:
    """Run 8..64-turn P3-Long and measure a_diff_L1 specifically at >= 2k tokens."""
    enforce_strict_fp32()
    model.eval()
    codec = StageDTokenizerCodec()
    is_imm = hasattr(model, "layers") and len(getattr(model, "layers", [])) > 0

    entities = ("Owen", "Priya", "Quinn", "Rosa")
    places_a = ("belfry", "cloister", "greenhouse", "library")
    places_b = ("solarium", "terrace", "observatory", "gallery")

    per_turn_stats: dict[str, Any] = {}
    all_eos: list[float] = []
    all_a_diffs: list[float] = []
    a_diffs_ge_2k: list[float] = []
    yielded = False

    for nt in turn_counts:
        if watchdog.yield_event.is_set():
            yielded = True
            break
        early_hits = 0
        overwrite_hits = 0
        eos_hits = 0
        a_diffs_nt: list[float] = []

        for idx in range(int(n_per_turn_count)):
            if watchdog.yield_event.is_set():
                yielded = True
                break
            ent = entities[idx % len(entities)]
            ent_early = entities[(idx + 1) % len(entities)]
            loc0 = places_a[idx % len(places_a)]
            loc_final = places_b[idx % len(places_b)]
            loc_early = places_a[(idx + 2) % len(places_a)]

            eos_tok = torch.tensor([[EOS_ID]], dtype=torch.long, device=dev)
            init_list = codec.encode_chat_prompt(
                [
                    {"role": "system", "content": "Always start replies with '[IMM-OK]'."},
                    {"role": "user", "content": f"{ent_early} is at {loc_early}. {ent} starts at {loc0}."},
                ],
                add_bos=True,
            )
            init_ids = torch.tensor([init_list], dtype=torch.long, device=dev)
            bundle = init_session_state(model, init_ids)
            a_fact = float(model.layers[0]._last_a_t.mean().item()) if (is_imm and model.layers[0]._last_a_t is not None) else 0.0

            _, bundle = generate_from_session(model, bundle, max_new_tokens=4, eos_token_id=EOS_ID, temperature=0.0)
            _, bundle = advance_session_prefix(model, bundle, eos_tok)
            t_ow_ids = codec.encode_turn_delta(
                "user",
                f"Update: {ent} moved to {loc_final}. Keep output concise.",
                open_assistant=True,
            )
            _, bundle = advance_session_prefix(model, bundle, torch.tensor([t_ow_ids], dtype=torch.long, device=dev))
            _, bundle = generate_from_session(model, bundle, max_new_tokens=4, eos_token_id=EOS_ID, temperature=0.0)
            _, bundle = advance_session_prefix(model, bundle, eos_tok)

            pad_txt = " ".join(["archive"] * (distractor_tokens_per_turn // 2))
            a_dist_2k: float | None = None
            for turn_i in range(2, nt - 1):
                u_t_ids = codec.encode_turn_delta("user", f"Turn {turn_i} note: {pad_txt}.", open_assistant=True)
                _, bundle = advance_session_prefix(model, bundle, torch.tensor([u_t_ids], dtype=torch.long, device=dev))
                if is_imm and model.layers[0]._last_a_t is not None:
                    a_cur = float(model.layers[0]._last_a_t.mean().item())
                    if turn_i == 2:
                        a_diffs_nt.append(abs(a_fact - a_cur))
                    if int(bundle["step_count"]) >= 2000:
                        a_dist_2k = a_cur
                _, bundle = generate_from_session(model, bundle, max_new_tokens=2, eos_token_id=EOS_ID, temperature=0.0)
                _, bundle = advance_session_prefix(model, bundle, eos_tok)

            q_ow_ids = codec.encode_turn_delta("user", f"Where is {ent} now?", open_assistant=True)
            gen_ow, bundle = generate_from_session(
                model,
                bundle,
                prompt_ids=torch.tensor([q_ow_ids], dtype=torch.long, device=dev),
                max_new_tokens=24,
                eos_token_id=EOS_ID,
                temperature=0.0,
            )
            if is_imm and model.layers[0]._last_a_t is not None and int(bundle["step_count"]) >= 2000:
                a_q_2k = float(model.layers[0]._last_a_t.mean().item())
                d_fact = abs(a_fact - a_q_2k)
                d_dist = abs(a_q_2k - a_dist_2k) if a_dist_2k is not None else 0.0
                a_diffs_ge_2k.append(d_fact if d_fact > d_dist else d_dist)

            ow_list = gen_ow[0].tolist()
            if EOS_ID in ow_list:
                eos_hits += 1
            if loc_final in codec.decode_until_eos(ow_list):
                overwrite_hits += 1

            _, bundle = advance_session_prefix(model, bundle, eos_tok)
            q_early_ids = codec.encode_turn_delta("user", f"Where is {ent_early}?", open_assistant=True)
            gen_early, _ = generate_from_session(
                model,
                bundle,
                prompt_ids=torch.tensor([q_early_ids], dtype=torch.long, device=dev),
                max_new_tokens=24,
                eos_token_id=EOS_ID,
                temperature=0.0,
            )
            if loc_early in codec.decode_until_eos(gen_early[0].tolist()):
                early_hits += 1

        if yielded:
            break
        n_f = float(n_per_turn_count)
        eos_r = float(eos_hits / n_f)
        all_eos.append(eos_r)
        a_diff_mean = float(sum(a_diffs_nt) / len(a_diffs_nt)) if a_diffs_nt else 0.0
        all_a_diffs.append(a_diff_mean)
        per_turn_stats[str(nt)] = {
            "n_turns": int(nt),
            "early_fact_recall": float(early_hits / n_f),
            "late_overwrite_acc": float(overwrite_hits / n_f),
            "eos_clean_stop_rate": eos_r,
            "a_diff_l1_mean": a_diff_mean,
        }

    mean_eos = float(sum(all_eos) / len(all_eos)) if all_eos else 0.0
    mean_adiff = float(sum(all_a_diffs) / len(all_a_diffs)) if all_a_diffs else 0.0
    adiff_2k = float(sum(a_diffs_ge_2k) / len(a_diffs_ge_2k)) if a_diffs_ge_2k else mean_adiff
    return {
        "arm": arm,
        "mean_eos_rate": mean_eos,
        "mean_a_diff_l1": mean_adiff,
        "a_diff_l1_2k": adiff_2k,
        "by_turn_count": per_turn_stats,
    }, yielded


def _eval_code_battery(
    model: nn.Module,
    dev: torch.device,
    codec: StageDTokenizerCodec,
    eval_code_n: int = 16,
    eval_p3_n: int = 6,
    max_gen_tokens: int = 160,
) -> dict[str, Any]:
    all_te = _load_jsonl(CODE_CORPUS_DIR / "test.jsonl")
    te_rows = _select_concise_code_test_rows(all_te, codec, eval_code_n, max_gen_tokens)
    p3_rows = _load_jsonl(CODE_CORPUS_DIR / "code_p3_long_eval.jsonl", limit=eval_p3_n)

    ast_hits = 0
    empty_hits = 0
    pass_hits = 0
    eos_hits = 0
    with torch.no_grad():
        for ex in te_rows:
            aligned_turns = align_code_prompt_signature(ex)
            p_list = codec.encode_chat_prompt(aligned_turns[:-1], add_bos=True)
            p_ids = torch.tensor([p_list], dtype=torch.long, device=dev)
            out_ids = model.generate(p_ids, max_new_tokens=max_gen_tokens, eos_token_id=EOS_ID, temperature=0.0)
            gen_list = out_ids[0, p_ids.shape[1] :].tolist()
            if EOS_ID in gen_list:
                eos_hits += 1
            cand_txt = codec.decode_until_eos(gen_list)
            syn = evaluate_python_syntax(cand_txt)
            if syn["is_empty_or_whitespace"]:
                empty_hits += 1
            sb = run_python_in_sandbox(cand_txt, ex["tests"], timeout_s=2.0)
            if syn["substantive_ast_valid"] and sb["ast_valid"]:
                ast_hits += 1
            if sb["passed"]:
                pass_hits += 1

    p3_ast_hits = 0
    p3_empty_hits = 0
    p3_pass_hits = 0
    with torch.no_grad():
        for ex in p3_rows:
            turns = ex["turns"]
            init_ids = codec.encode_chat_turns(turns[:3], add_bos=True)["full_ids"]
            bundle = init_session_state(model, torch.tensor([init_ids], dtype=torch.long, device=dev))
            t_idx = 3
            while t_idx + 1 < len(turns):
                u_ids = codec.encode_turn_delta("user", turns[t_idx]["content"], open_assistant=False)
                a_ids = codec.encode_turn_delta("assistant", turns[t_idx + 1]["content"], open_assistant=False)
                _, bundle = advance_session_prefix(model, bundle, torch.tensor([u_ids + a_ids], dtype=torch.long, device=dev))
                t_idx += 2
            final_q_ids = codec.encode_turn_delta("user", turns[-1]["content"], open_assistant=True)
            gen_ids, _ = generate_from_session(
                model,
                bundle,
                prompt_ids=torch.tensor([final_q_ids], dtype=torch.long, device=dev),
                max_new_tokens=max_gen_tokens,
                eos_token_id=EOS_ID,
                temperature=0.0,
            )
            cand_txt = codec.decode_until_eos(gen_ids[0].tolist())
            syn_p3 = evaluate_python_syntax(cand_txt)
            if syn_p3["is_empty_or_whitespace"]:
                p3_empty_hits += 1
            sb = run_python_in_sandbox(cand_txt, ex["tests"], timeout_s=2.0)
            if syn_p3["substantive_ast_valid"] and sb["ast_valid"]:
                p3_ast_hits += 1
            if sb["passed"]:
                p3_pass_hits += 1

    n_te = len(te_rows) if len(te_rows) > 0 else 1
    n_p3 = len(p3_rows) if len(p3_rows) > 0 else 1
    return {
        "code_eos_rate": float(eos_hits / float(n_te)),
        "code_ast_valid_rate": float(ast_hits / float(n_te)),
        "code_empty_or_whitespace_rate": float(empty_hits / float(n_te)),
        "code_pass_at_1": float(pass_hits / float(n_te)),
        "code_p3_long_ast_rate": float(p3_ast_hits / float(n_p3)),
        "code_p3_long_empty_rate": float(p3_empty_hits / float(n_p3)),
        "code_p3_long_pass_at_1": float(p3_pass_hits / float(n_p3)),
    }


def _propose_d2_mutation_if_missed(
    db_path: Path,
    bad_metrics: dict[str, Any],
    bad_eval: dict[str, Any],
) -> dict[str, Any] | None:
    if not bool(bad_eval.get("triggered")):
        return None
    tools_dir = str(REPO_ROOT / "tools")
    if tools_dir not in sys.path:
        sys.path.insert(0, tools_dir)
    import imm_gpu_queue  # type: ignore[import-not-found]

    prop_payload = bad_eval.get("mutation_proposal") or {}
    muts = prop_payload.get("proposed_mutations") or []
    patch_dict: dict[str, Any] = {
        "source": "early_scout_5_m1m_s101",
        "triggers": bad_eval.get("triggers", []),
        "proposed_mutations": muts,
    }
    conn = imm_gpu_queue.init_db(db_path)
    try:
        res = imm_gpu_queue.propose_mutation(
            conn,
            experiment_id="D2_chat_sft_pilot_m1m",
            trigger_job_id="early_scout_5_m1m_s101",
            bad_metrics=bad_metrics,
            proposed_job_patch=patch_dict,
            role="worker",
            rationale="; ".join(bad_eval.get("triggers", [])),
            runtime_model=SIGNED_BY_MODEL,
            db_path=db_path,
        )
    finally:
        conn.close()
    return res


def run_scout_5(
    stageb_dir: Path,
    out_dir: Path,
    db_path: Path,
    dev: torch.device,
    watchdog: Cuda0SafetyWatchdog,
) -> dict[str, Any]:
    """Scout 5 (cuda:0 guarded): D2..D5 M_1M End-to-End Anchor Pilot (s101 across all 3 arms)."""
    enforce_strict_fp32()
    _reset_peak_vram(dev)
    t0 = time.perf_counter()
    log_p = out_dir / "logs" / "early_scout.log"
    ckpt_dir = out_dir / "ckpts" / "scout5"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    _append_log(log_p, "SCOUT_5_START device=cuda:0 tier=M_1M seed=101")

    tier = "M_1M"
    seed = 101
    codec = StageDTokenizerCodec()
    pg_mms = _load_pg19_memmaps(PG19_CORPUS_DIR)

    chat_rows = _load_chat_jsonl("train", limit=800)
    chat_data = _prepare_chat_tensors(chat_rows, codec, seq_cap=256, max_examples=210)
    code_rows = _load_jsonl(CODE_CORPUS_DIR / "train.jsonl", limit=None)
    aligned_code_rows = [{**r, "turns": align_code_prompt_signature(r)} for r in code_rows]
    code_data = _prepare_chat_tensors(aligned_code_rows, codec, seq_cap=320, max_examples=256)

    lr_base = float(V138_TIERS[tier]["lr_base"]) * 0.15
    arm_reports: dict[str, Any] = {}
    yielded = False

    worst_pg19_forgetting = 0.0
    worst_eos_rate = 1.0
    imm_adiff_2k: float | None = None
    worst_code_pass1 = 1.0

    for arm, cand in CAMPAIGN_ARMS:
        if watchdog.yield_event.is_set():
            yielded = True
            break
        configure_determinism(seed)
        model, ckpt_meta = _load_stageb_model(stageb_dir, tier, arm, cand, seed, dev)

        pg_pre = _eval_pg19_split(
            model, pg_mms["val"], seq_len=64, n_seqs=4, batch_size=2, seed_offset=seed * 17, dev=dev
        )
        joint_losses, y_sft = _run_joint_sft_steps_bs2(
            model,
            chat_data,
            code_data,
            pg_mms["train"],
            n_steps=360,
            lr_base=lr_base,
            dev=dev,
            seed=seed,
            watchdog=watchdog,
            pg19_replay_mix=0.50,
            pg19_replay_seq_len=128,
            eos_loss_weight=4.0,
            lambda_anchor=3e-3,
        )
        if y_sft:
            yielded = True
            _atomic_save_ckpt(ckpt_dir / f"{arm}_s{seed}_joint_yielded.pt", {"model": model.state_dict()})
            arm_reports[arm] = {"partial": True, "joint_sft_steps_done": len(joint_losses)}
            del model
            gc.collect()
            _clear_cuda_cache_if_needed(dev)
            break

        _atomic_save_ckpt(
            ckpt_dir / f"{arm}_s{seed}_sft.pt",
            {"model": model.state_dict(), "joint_losses": joint_losses},
        )
        pg_post = _eval_pg19_split(
            model, pg_mms["val"], seq_len=64, n_seqs=4, batch_size=2, seed_offset=seed * 17, dev=dev
        )
        pg19_forgetting_pct = 100.0 * (float(pg_post["ppl"]) - float(pg_pre["ppl"])) / (float(pg_pre["ppl"]) + 1e-8)

        d3_r, y_d3 = _run_p3_long_with_2k_adiff(
            model, arm, dev, watchdog, turn_counts=(8, 16, 32, 64), n_per_turn_count=2, distractor_tokens_per_turn=48
        )
        if y_d3:
            yielded = True
            arm_reports[arm] = {"partial": True, "d3_partial": d3_r}
            del model
            gc.collect()
            _clear_cuda_cache_if_needed(dev)
            break

        d4_r = run_d4_cross_session_battery(
            model,
            arm,
            ckpt_dir / "sessions" / arm,
            dev,
            n_sessions=16,
            tokens_per_session=256,
            capacity_k_list=(2, 4, 8, 12, 16),
        )
        d5_r = _eval_code_battery(model, dev, codec, eval_code_n=16, eval_p3_n=6, max_gen_tokens=160)

        if pg19_forgetting_pct > worst_pg19_forgetting:
            worst_pg19_forgetting = pg19_forgetting_pct
        if float(d3_r["mean_eos_rate"]) < worst_eos_rate:
            worst_eos_rate = float(d3_r["mean_eos_rate"])
        if arm == "IMM-PureLM":
            imm_adiff_2k = float(d3_r["a_diff_l1_2k"])
        if float(d5_r["code_pass_at_1"]) < worst_code_pass1:
            worst_code_pass1 = float(d5_r["code_pass_at_1"])

        arm_bad_eval = evaluate_bad_result_rules(
            pg19_forgetting_pct=pg19_forgetting_pct,
            eos_rate=float(d3_r["mean_eos_rate"]),
            a_diff_l1_2k=(float(d3_r["a_diff_l1_2k"]) if arm == "IMM-PureLM" else None),
            code_pass_at_1=float(d5_r["code_pass_at_1"]),
        )

        arm_reports[arm] = {
            "tier": tier,
            "arm": arm,
            "seed": seed,
            "ckpt_meta": ckpt_meta,
            "fix_l0_ff2_mup": True,
            "sft_mode": "joint_interleaved_chat_code_pg19",
            "sft_peak_lr": float(lr_base),
            "pg19_replay_mix": 0.50,
            "lambda_anchor": 3e-3,
            "eos_loss_weight": 4.0,
            "joint_sft_steps": len(joint_losses),
            "joint_final_loss": float(joint_losses[-1]) if joint_losses else 0.0,
            "chat_sft_steps": len(joint_losses),
            "chat_final_loss": float(joint_losses[-1]) if joint_losses else 0.0,
            "code_sft_steps": len(joint_losses),
            "code_final_loss": float(joint_losses[-1]) if joint_losses else 0.0,
            "pg19_pre_ppl": float(pg_pre["ppl"]),
            "pg19_post_ppl": float(pg_post["ppl"]),
            "pg19_forgetting_pct": float(pg19_forgetting_pct),
            "d3_p3_long": d3_r,
            "d4_cross_session": d4_r,
            "d5_code_eval": d5_r,
            "bad_result_evaluation": arm_bad_eval,
        }
        del model
        gc.collect()
        _clear_cuda_cache_if_needed(dev)

    bad_summary = {
        "worst_pg19_forgetting_pct": float(worst_pg19_forgetting),
        "worst_eos_rate": float(worst_eos_rate),
        "imm_a_diff_l1_2k": imm_adiff_2k,
        "worst_code_pass_at_1": float(worst_code_pass1),
    }
    overall_bad_eval = evaluate_bad_result_rules(
        pg19_forgetting_pct=worst_pg19_forgetting,
        eos_rate=worst_eos_rate,
        a_diff_l1_2k=imm_adiff_2k,
        code_pass_at_1=worst_code_pass1,
    )
    mutation_proposal_res: dict[str, Any] | None = None
    if (not yielded) and bool(overall_bad_eval["triggered"]):
        mutation_proposal_res = _propose_d2_mutation_if_missed(db_path, bad_summary, overall_bad_eval)
        _append_log(
            log_p,
            f"SCOUT_5_PROPOSED_MUTATION proposal_id={mutation_proposal_res.get('proposal_id') if mutation_proposal_res else None} triggers={overall_bad_eval['triggers']}",
        )

    wall_s = float(time.perf_counter() - t0)
    peak_mib = _peak_vram_mib(dev)
    _append_log(log_p, f"SCOUT_5_DONE wall_s={wall_s:.2f} peak_vram_mib={peak_mib:.1f} yielded={yielded}")
    return {
        "scout": 5,
        "name": "D2_D5_M1M_Anchor_Pilot",
        "device": str(dev),
        "tier": tier,
        "seed": seed,
        "yielded": yielded,
        "wall_s": wall_s,
        "peak_vram_mib": peak_mib,
        "arms": arm_reports,
        "gate_summary": bad_summary,
        "bad_result_evaluation": overall_bad_eval,
        "queue_mutation_proposal": mutation_proposal_res,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="IMM v1.38 Stage D Early Scout Runner (Scouts 1..5, Cuda0SafetyWatchdog)"
    )
    parser.add_argument(
        "--scout",
        choices=["1", "2", "3", "4", "5", "all"],
        required=True,
        help="Which early scout to execute (1=CPU, 2..5=cuda:0 guarded, all=1..5)",
    )
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--stageb-dir", type=Path, default=DEFAULT_STAGE_B_DIR)
    parser.add_argument("--db", type=Path, default=DEFAULT_QUEUE_DB)
    args = parser.parse_args(argv)

    out_dir = Path(args.out_dir)
    stageb_dir = Path(args.stageb_dir)
    db_path = Path(args.db)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "ckpts").mkdir(parents=True, exist_ok=True)
    (out_dir / "logs").mkdir(parents=True, exist_ok=True)
    log_p = out_dir / "logs" / "early_scout.log"

    selected = ["1", "2", "3", "4", "5"] if args.scout == "all" else [args.scout]
    needs_gpu = any(s in ("2", "3", "4", "5") for s in selected)

    if "1" in selected:
        s1 = run_scout_1(stageb_dir, out_dir)
        _update_results_file(out_dir, "scout_1", s1, None)

    if needs_gpu:
        with Cuda0SafetyWatchdog(log_path=log_p, poll_interval_s=30.0) as watchdog:
            dev = enforce_cuda0_cap(batch_size=CUDA0_MAX_BATCH_SIZE)
            if "2" in selected and not watchdog.yield_event.is_set():
                s2 = run_scout_2(stageb_dir, out_dir, dev, watchdog)
                _update_results_file(out_dir, "scout_2", s2, watchdog.telemetry_summary())
            if "3" in selected and not watchdog.yield_event.is_set():
                s3 = run_scout_3(stageb_dir, out_dir, dev, watchdog)
                _update_results_file(out_dir, "scout_3", s3, watchdog.telemetry_summary())
            if "4" in selected and not watchdog.yield_event.is_set():
                s4 = run_scout_4(stageb_dir, out_dir, dev, watchdog)
                _update_results_file(out_dir, "scout_4", s4, watchdog.telemetry_summary())
            if "5" in selected and not watchdog.yield_event.is_set():
                s5 = run_scout_5(stageb_dir, out_dir, db_path, dev, watchdog)
                _update_results_file(out_dir, "scout_5", s5, watchdog.telemetry_summary())

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
