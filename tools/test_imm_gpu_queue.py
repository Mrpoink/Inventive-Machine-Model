#!/usr/bin/env python3
"""Unit tests for tools/imm_gpu_queue.py (Rules A/B/C/D & GUI filter)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import imm_gpu_queue as q  # noqa: E402


class ImmGpuQueueTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.db_path = self.root / "queue.db"
        self.log_dir = self.root / "logs"
        self.status_json = self.root / "gpu_queue_status.json"
        self.conn = q.init_db(self.db_path)

    def tearDown(self) -> None:
        self.conn.close()
        self.tmp.cleanup()

    def _run_cli(self, *args: str, mock_payload: dict | None = None) -> subprocess.CompletedProcess[str]:
        cmd = [
            sys.executable,
            str(Path(__file__).resolve().parent / "imm_gpu_queue.py"),
            args[0],
            "--db-path",
            str(self.db_path),
            "--log-dir",
            str(self.log_dir),
            "--status-json",
            str(self.status_json),
            *args[1:],
        ]
        if mock_payload is not None:
            cmd.extend(["--mock-apps-json", json.dumps(mock_payload)])
        return subprocess.run(cmd, text=True, capture_output=True, check=False)

    def test_wal_mode_and_gui_filter_and_status(self) -> None:
        mode = self.conn.execute("PRAGMA journal_mode;").fetchone()[0]
        self.assertEqual(mode.lower(), "wal")

        mock = {
            "gpus": [
                {"index": 0, "uuid": "GPU-0", "utilization_gpu": 0, "memory_free_mib": 11500},
                {"index": 1, "uuid": "GPU-1", "utilization_gpu": 10, "memory_free_mib": 10400},
            ],
            "apps": [
                {"gpu_index": 0, "pid": 101, "used_memory_mib": 166, "cmdline": "/usr/bin/python3 /usr/bin/showtime --gapplication-service"},
                {"gpu_index": 1, "pid": 102, "used_memory_mib": 112, "cmdline": "/opt/antigravity/antigravity --type=gpu-process"},
                {"gpu_index": 1, "pid": 103, "used_memory_mib": 30, "cmdline": "/usr/bin/resources"},
                {"gpu_index": 1, "pid": 104, "used_memory_mib": 25, "cmdline": "/usr/bin/nautilus --gapplication-service"},
                {"gpu_index": 1, "pid": 105, "used_memory_mib": 6, "cmdline": "/usr/libexec/xdg-desktop-portal-gnome"},
            ],
        }
        res = self._run_cli("status", mock_payload=mock)
        self.assertEqual(res.returncode, 0, res.stderr)
        status = json.loads(self.status_json.read_text(encoding="utf-8"))
        self.assertEqual(status["signed_by_model"], q.SIGNED_BY_MODEL)
        self.assertFalse(status["freeze_active"])
        self.assertEqual(status["gpus"][0]["external_ml_pids"], [])
        self.assertEqual(status["gpus"][1]["external_ml_pids"], [])

    def test_rule_a_napkin_probes_and_32k_freeze(self) -> None:
        res_enq = self._run_cli(
            "enqueue",
            "--job-id", "job_freeze_test",
            "--priority", "10",
            "--vram-mib", "512",
            "--est-sec", "5",
            "--gpu-pref", "opposite-or-idle",
            "--cmd", "echo SHOULD_NOT_RUN",
        )
        self.assertEqual(res_enq.returncode, 0, res_enq.stderr)

        for probe_cmd in (
            "/home/mrpoink/Projects/CPA/.venv/bin/python -m imm_v1_37.napkin_probes_1_37",
            "/home/mrpoink/Projects/CPA/.venv/bin/python bench_32k_latency.py",
        ):
            mock = {
                "gpus": [
                    {"index": 0, "uuid": "GPU-0", "utilization_gpu": 50, "memory_free_mib": 9000},
                    {"index": 1, "uuid": "GPU-1", "utilization_gpu": 0, "memory_free_mib": 11000},
                ],
                "apps": [
                    {"gpu_index": 0, "pid": 201, "used_memory_mib": 900, "cmdline": probe_cmd},
                ],
            }
            res_run = self._run_cli("run-next", mock_payload=mock)
            self.assertEqual(res_run.returncode, 0, res_run.stderr)
            self.assertEqual(res_run.stdout.strip(), "FROZEN_BY_LATENCY_PROBE")
            row = self.conn.execute("SELECT status FROM jobs WHERE job_id='job_freeze_test'").fetchone()
            self.assertEqual(row["status"], "QUEUED")

    def test_rule_b_and_rule_d_both_idle_stays_queued(self) -> None:
        self._run_cli(
            "enqueue",
            "--job-id", "job_both_idle",
            "--priority", "100",
            "--vram-mib", "512",
            "--est-sec", "5",
            "--gpu-pref", "both-idle",
            "--cmd", "echo BOTH_IDLE",
        )
        self._run_cli(
            "enqueue",
            "--job-id", "job_opp",
            "--priority", "50",
            "--vram-mib", "512",
            "--est-sec", "5",
            "--gpu-pref", "opposite-or-idle",
            "--cmd", "echo OPP_OK",
        )

        mock = {
            "gpus": [
                {"index": 0, "uuid": "GPU-0", "utilization_gpu": 80, "memory_free_mib": 7000},
                {"index": 1, "uuid": "GPU-1", "utilization_gpu": 0, "memory_free_mib": 10500},
            ],
            "apps": [
                {"gpu_index": 0, "pid": 301, "used_memory_mib": 2500, "cmdline": "python train_other.py"},
            ],
        }
        res_drain = self._run_cli("drain", "--timeout-s", "10", mock_payload=mock)
        self.assertEqual(res_drain.returncode, 0, res_drain.stdout + res_drain.stderr)

        r_both = self.conn.execute("SELECT status FROM jobs WHERE job_id='job_both_idle'").fetchone()
        r_opp = self.conn.execute("SELECT status, gpu_index, exit_code FROM jobs WHERE job_id='job_opp'").fetchone()
        self.assertEqual(r_both["status"], "QUEUED")
        self.assertEqual(r_opp["status"], "DONE")
        self.assertEqual(r_opp["gpu_index"], 1)
        self.assertEqual(r_opp["exit_code"], 0)

    def test_rule_c_safe_cotenancy(self) -> None:
        self._run_cli(
            "enqueue",
            "--job-id", "job_cotenant",
            "--priority", "10",
            "--vram-mib", "1000",
            "--est-sec", "30",
            "--gpu-pref", "opposite-or-idle",
            "--cmd", "python3 -c \"import os; print(os.environ.get('CUDA_VISIBLE_DEVICES'), os.environ.get('IMM_MAX_VRAM_FRACTION'))\"",
        )
        mock = {
            "gpus": [
                {"index": 0, "uuid": "GPU-0", "utilization_gpu": 40, "memory_free_mib": 8200},
                {"index": 1, "uuid": "GPU-1", "utilization_gpu": 25, "memory_free_mib": 8000},
            ],
            "apps": [
                {"gpu_index": 0, "pid": 401, "used_memory_mib": 2000, "cmdline": "python pool_jobs_1_37.py"},
                {"gpu_index": 1, "pid": 402, "used_memory_mib": 1800, "cmdline": "python micro_pools_1_37.py"},
            ],
        }
        res_run = self._run_cli("run-next", "--cotenancy-sample-sec", "0.05", mock_payload=mock)
        self.assertEqual(res_run.returncode, 0, res_run.stdout + res_run.stderr)
        row = self.conn.execute(
            "SELECT status, gpu_index, co_tenancy_mode, log_path FROM jobs WHERE job_id='job_cotenant'"
        ).fetchone()
        self.assertEqual(row["status"], "DONE")
        self.assertEqual(row["gpu_index"], 1)
        self.assertEqual(row["co_tenancy_mode"], "rule_c_cotenant")
        log_txt = Path(row["log_path"]).read_text(encoding="utf-8")
        self.assertIn("1 0.15", log_txt)


if __name__ == "__main__":
    unittest.main(verbosity=2)
