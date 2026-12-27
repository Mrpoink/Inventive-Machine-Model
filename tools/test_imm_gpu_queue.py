#!/usr/bin/env python3
"""Unit & integration tests for tools/imm_gpu_queue.py (v1 Rules A/B/C/D + v2 Adaptive Queue)."""

from __future__ import annotations

import json
import os
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import imm_gpu_queue as q  # noqa: E402


MOCK_IDLE_GPUS = {
    "gpus": [
        {"index": 0, "uuid": "GPU-0", "utilization_gpu": 0, "memory_free_mib": 11500},
        {"index": 1, "uuid": "GPU-1", "utilization_gpu": 0, "memory_free_mib": 11500},
    ],
    "apps": [],
}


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

    def test_v1_to_v2_safe_schema_migration(self) -> None:
        v1_db = self.root / "v1_legacy.db"
        c = sqlite3.connect(str(v1_db))
        c.execute(
            """
            CREATE TABLE jobs (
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
        c.execute(
            "INSERT INTO jobs (job_id, priority, vram_mib, est_sec, gpu_pref, cmd, status, created_at) "
            "VALUES ('legacy_1', 10, 500, 10, 'any', 'echo hi', 'DONE', '2026-12-14T00:00:00Z')"
        )
        c.commit()
        c.close()

        migrated = q.init_db(v1_db)
        try:
            cols = {r["name"] for r in migrated.execute("PRAGMA table_info(jobs)").fetchall()}
            for expected in ("experiment_id", "wave_id", "revision", "step_current", "step_total", "flop_weight", "spec_json", "superseded_specs_json"):
                self.assertIn(expected, cols)
            row = migrated.execute("SELECT job_id, status, revision FROM jobs WHERE job_id='legacy_1'").fetchone()
            self.assertEqual(row["status"], "DONE")
            self.assertEqual(row["revision"], 0)
            tables = {r[0] for r in migrated.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
            self.assertTrue({"experiments", "queue_control", "mutation_proposals", "mutation_audit_log"}.issubset(tables))
        finally:
            migrated.close()

    def test_immutable_experiment_raises_on_mutation(self) -> None:
        q.register_experiment(
            self.conn, "exp_confirmatory", "Stage C Confirmatory", "IMMUTABLE_CONFIRMATORY"
        )
        self._run_cli(
            "enqueue",
            "--job-id", "conf_job_1",
            "--priority", "10",
            "--vram-mib", "512",
            "--est-sec", "5",
            "--gpu-pref", "any",
            "--experiment-id", "exp_confirmatory",
            "--cmd", "echo CONF_1",
        )
        with self.assertRaises(q.ImmutableExperimentError):
            q.propose_mutation(
                self.conn,
                experiment_id="exp_confirmatory",
                trigger_job_id="conf_job_0",
                bad_metrics={"ppl": 99.0},
                proposed_job_patch={"cmd": "echo MUTATED"},
                role="worker",
                db_path=self.db_path,
            )
        # Downgrading IMMUTABLE_CONFIRMATORY -> ADAPTIVE_WAVE MUST raise ImmutableExperimentError (API & CLI)
        with self.assertRaises(q.ImmutableExperimentError):
            q.register_experiment(
                self.conn, "exp_confirmatory", "Downgrade Attempt", "ADAPTIVE_WAVE"
            )
        res_cli = self._run_cli(
            "register-experiment",
            "--experiment-id", "exp_confirmatory",
            "--title", "Downgrade CLI Attempt",
            "--mode", "ADAPTIVE_WAVE",
        )
        self.assertNotEqual(res_cli.returncode, 0)
        row_exp = self.conn.execute(
            "SELECT mode FROM experiments WHERE experiment_id='exp_confirmatory'"
        ).fetchone()
        self.assertEqual(row_exp["mode"], "IMMUTABLE_CONFIRMATORY")

    def test_worker_role_forbidden_and_forged_hmac_rejected(self) -> None:
        secret = "test_orch_secret_v2"
        q.register_experiment(self.conn, "exp_adapt_auth", "Stage D Adaptive", "ADAPTIVE_WAVE")
        self._run_cli(
            "enqueue",
            "--job-id", "d1_next",
            "--priority", "10",
            "--vram-mib", "512",
            "--est-sec", "5",
            "--gpu-pref", "any",
            "--experiment-id", "exp_adapt_auth",
            "--cmd", "echo D1_ORIG",
        )
        prop = q.propose_mutation(
            self.conn,
            proposal_id="prop_auth_1",
            experiment_id="exp_adapt_auth",
            trigger_job_id="d0_fail",
            bad_metrics={"loss": 5.0, "target_loss": 2.0},
            proposed_job_patch={"cmd": "echo D1_FIXED"},
            role="worker",
            rationale="Loss > 1.15x target",
            db_path=self.db_path,
        )
        valid_app_tok = q.compute_orchestrator_hmac(secret, prop["proposal_id"], "APPROVE")
        valid_rej_tok = q.compute_orchestrator_hmac(secret, prop["proposal_id"], "REJECT")

        # Worker role MUST fail even with valid token
        with self.assertRaises(q.WorkerApprovalForbiddenError):
            q.approve_mutation(
                self.conn,
                prop["proposal_id"],
                role="worker",
                hmac_token=valid_app_tok,
                session_secret=secret,
                db_path=self.db_path,
            )
        with self.assertRaises(q.WorkerApprovalForbiddenError):
            q.reject_mutation(
                self.conn,
                prop["proposal_id"],
                role="worker",
                hmac_token=valid_rej_tok,
                session_secret=secret,
                db_path=self.db_path,
            )

        # Orchestrator role with forged/empty HMAC MUST fail with PermissionError
        with self.assertRaises(PermissionError):
            q.approve_mutation(
                self.conn,
                prop["proposal_id"],
                role="orchestrator",
                hmac_token="0" * 64,
                session_secret=secret,
                db_path=self.db_path,
            )
        with self.assertRaises(PermissionError):
            q.approve_mutation(
                self.conn,
                prop["proposal_id"],
                role="orchestrator",
                hmac_token="",
                session_secret=secret,
                db_path=self.db_path,
            )

    def test_orchestrator_hmac_approval_and_unrelated_experiment_runs(self) -> None:
        secret = "orch_secret_live_test"
        q.register_experiment(self.conn, "exp_d_mut", "Adaptive Wave D", "ADAPTIVE_WAVE")
        q.register_experiment(self.conn, "exp_other", "Unrelated Healthy Wave", "ADAPTIVE_WAVE")

        self._run_cli(
            "enqueue",
            "--job-id", "d_trigger",
            "--priority", "10",
            "--vram-mib", "512",
            "--est-sec", "5",
            "--gpu-pref", "any",
            "--experiment-id", "exp_d_mut",
            "--cmd", "echo TRIGGER",
        )
        self._run_cli(
            "enqueue",
            "--job-id", "d_downstream",
            "--priority", "90",
            "--vram-mib", "512",
            "--est-sec", "5",
            "--gpu-pref", "any",
            "--experiment-id", "exp_d_mut",
            "--spec-json", '{"lr": 0.001}',
            "--cmd", "echo OLD_CMD",
        )
        self._run_cli(
            "enqueue",
            "--job-id", "other_healthy_job",
            "--priority", "50",
            "--vram-mib", "512",
            "--est-sec", "5",
            "--gpu-pref", "any",
            "--experiment-id", "exp_other",
            "--cmd", "echo HEALTHY_RUN",
        )

        # Check deterministic bad result evaluator
        bad = q.evaluate_bad_result_rules(
            {"loss": 3.0, "target_loss": 2.0, "tokens_done": 4096, "a_diff_L1": 0.01, "code_pass_at_1": 0.0}
        )
        self.assertTrue(bad["triggered"])
        self.assertGreaterEqual(len(bad["reasons"]), 3)

        # Event-driven wait catches proposal creation
        received: list[dict | None] = []
        base_seq = q._read_event_seq(self.db_path)

        def _watcher() -> None:
            received.append(q.wait_for_mutation_event(self.db_path, timeout_s=3.0, last_seq=base_seq))

        t = threading.Thread(target=_watcher, daemon=True)
        t.start()
        time.sleep(0.05)

        prop = q.propose_mutation(
            self.conn,
            proposal_id="prop_wave_2",
            experiment_id="exp_d_mut",
            trigger_job_id="d_trigger",
            bad_metrics=bad,
            proposed_job_patch={"cmd": "echo NEW_MUTATED_CMD", "spec": {"lr": 0.0003}},
            role="worker",
            rationale="a_diff_L1 collapse & code_pass@1=0",
            db_path=self.db_path,
        )
        t.join(timeout=2.0)
        self.assertIsNotNone(received[0])
        self.assertEqual(prop["held_job_ids"], ["d_downstream"])

        # d_downstream is HOLD_ALTERING; running next picks other_healthy_job instead!
        res_other = self._run_cli("run-next", mock_payload=MOCK_IDLE_GPUS)
        self.assertEqual(res_other.returncode, 0, res_other.stderr)
        self.assertIn("other_healthy_job", res_other.stdout)
        r_down = self.conn.execute("SELECT status FROM jobs WHERE job_id='d_downstream'").fetchone()
        self.assertEqual(r_down["status"], "HOLD_ALTERING")

        # Now Orchestrator approves with valid HMAC
        tok = q.compute_orchestrator_hmac(secret, "prop_wave_2", "APPROVE")
        app_res = q.approve_mutation(
            self.conn,
            "prop_wave_2",
            role="orchestrator",
            hmac_token=tok,
            session_secret=secret,
            runtime_model="Gemini 4 Flash",
            rationale="Lower lr to 3e-4 to avoid state collapse",
            db_path=self.db_path,
        )
        self.assertEqual(app_res["status"], "APPROVED")

        r_down_after = self.conn.execute(
            "SELECT status, cmd, revision, superseded_specs_json, spec_json FROM jobs WHERE job_id='d_downstream'"
        ).fetchone()
        self.assertEqual(r_down_after["status"], "QUEUED")
        self.assertEqual(r_down_after["cmd"], "echo NEW_MUTATED_CMD")
        self.assertEqual(r_down_after["revision"], 1)
        self.assertIn("echo OLD_CMD", r_down_after["superseded_specs_json"])
        self.assertIn("0.0003", r_down_after["spec_json"])

        audit_rows = self.conn.execute(
            "SELECT action, actor_role, runtime_model_signature, hmac_verified FROM mutation_audit_log WHERE proposal_id='prop_wave_2' ORDER BY timestamp_utc ASC"
        ).fetchall()
        self.assertEqual(len(audit_rows), 2)
        self.assertEqual(audit_rows[1]["action"], "APPROVE")
        self.assertEqual(audit_rows[1]["runtime_model_signature"], "Gemini 4 Flash")
        self.assertEqual(audit_rows[1]["hmac_verified"], 1)

    def test_graceful_drain_and_cancel_dummy_sleep_subprocess(self) -> None:
        # Enqueue dummy CPU sleep job and a second queued job targeting the same GPU
        self._run_cli(
            "enqueue",
            "--job-id", "dummy_sleep_1",
            "--priority", "100",
            "--vram-mib", "256",
            "--est-sec", "5",
            "--gpu-pref", "cuda:0",
            "--cmd", "sleep 30",
        )
        self._run_cli(
            "enqueue",
            "--job-id", "dummy_queued_2",
            "--priority", "50",
            "--vram-mib", "256",
            "--est-sec", "5",
            "--gpu-pref", "cuda:0",
            "--cmd", "echo SHOULD_WAIT_DRAIN",
        )

        # Start drain in background subprocess so dummy_sleep_1 launches on cuda:0
        proc = subprocess.Popen(
            [
                sys.executable,
                str(Path(__file__).resolve().parent / "imm_gpu_queue.py"),
                "drain",
                "--db-path", str(self.db_path),
                "--log-dir", str(self.log_dir),
                "--status-json", str(self.status_json),
                "--mock-apps-json", json.dumps(MOCK_IDLE_GPUS),
                "--timeout-s", "15",
                "--poll-sec", "0.25",
            ],
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        try:
            # Wait for dummy_sleep_1 to become RUNNING
            pid_found = None
            for _ in range(40):
                row = self.conn.execute(
                    "SELECT status, queue_pid FROM jobs WHERE job_id='dummy_sleep_1'"
                ).fetchone()
                if row and row["status"] == "RUNNING" and row["queue_pid"]:
                    pid_found = int(row["queue_pid"])
                    break
                time.sleep(0.1)
            self.assertIsNotNone(pid_found, "dummy_sleep_1 did not enter RUNNING")

            # Set graceful drain while dummy_sleep_1 is running
            res_gd = self._run_cli("graceful-drain")
            self.assertEqual(res_gd.returncode, 0)
            self.assertTrue(q.is_drain_requested(self.conn))

            # Cancel dummy_sleep_1 cleanly via CLI (SIGTERM -> wait -> status CANCELLED)
            res_can = self._run_cli("cancel-job", "--job-id", "dummy_sleep_1")
            self.assertEqual(res_can.returncode, 0, res_can.stderr)
            out_can = json.loads(res_can.stdout)
            self.assertEqual(out_can["status"], "CANCELLED")
            self.assertEqual(out_can["killed_pid"], pid_found)

            out, err = proc.communicate(timeout=5)
            self.assertEqual(proc.returncode, 0, out + err)
            self.assertIn("GRACEFUL_DRAIN_COMPLETE", out)

            # Verify dummy_queued_2 stayed QUEUED because drain_requested=1
            r2 = self.conn.execute("SELECT status FROM jobs WHERE job_id='dummy_queued_2'").fetchone()
            self.assertEqual(r2["status"], "QUEUED")

            # Resume queue and run dummy_queued_2
            res_res = self._run_cli("resume-queue")
            self.assertEqual(res_res.returncode, 0)
            res_next = self._run_cli("run-next", mock_payload=MOCK_IDLE_GPUS)
            self.assertEqual(res_next.returncode, 0)
            self.assertIn("DONE:dummy_queued_2", res_next.stdout)
        finally:
            if proc.poll() is None:
                proc.terminate()
                proc.communicate(timeout=5)

    def test_orchestrator_reject_mutation_resume_and_prune(self) -> None:
        secret = "orch_reject_secret"
        q.register_experiment(self.conn, "exp_rej", "Reject Test", "ADAPTIVE_WAVE")
        self._run_cli(
            "enqueue", "--job-id", "rej_j1", "--priority", "10", "--vram-mib", "256",
            "--est-sec", "5", "--gpu-pref", "any", "--experiment-id", "exp_rej", "--cmd", "echo J1",
        )
        p1 = q.propose_mutation(
            self.conn, proposal_id="prop_rej_1", experiment_id="exp_rej",
            trigger_job_id="rej_j0", bad_metrics={"loss": 4.0},
            proposed_job_patch={"cmd": "echo PATCHED"}, role="worker", db_path=self.db_path,
        )
        self.assertEqual(p1["held_job_ids"], ["rej_j1"])
        tok1 = q.compute_orchestrator_hmac(secret, "prop_rej_1", "REJECT")
        q.reject_mutation(
            self.conn, "prop_rej_1", role="orchestrator", hmac_token=tok1,
            session_secret=secret, rationale="Noise spike; resume original", resume_jobs=True,
            db_path=self.db_path,
        )
        r1 = self.conn.execute("SELECT status, cmd FROM jobs WHERE job_id='rej_j1'").fetchone()
        self.assertEqual(r1["status"], "QUEUED")
        self.assertEqual(r1["cmd"], "echo J1")

        # Now test prune (resume_jobs=False -> CANCELLED)
        q.propose_mutation(
            self.conn, proposal_id="prop_rej_2", experiment_id="exp_rej",
            trigger_job_id="rej_j0", bad_metrics={"loss": 9.0},
            proposed_job_patch={"cmd": "echo PATCHED"}, role="worker", db_path=self.db_path,
        )
        tok2 = q.compute_orchestrator_hmac(secret, "prop_rej_2", "REJECT")
        q.reject_mutation(
            self.conn, "prop_rej_2", role="orchestrator", hmac_token=tok2,
            session_secret=secret, rationale="Prune collapsed branch", resume_jobs=False,
            db_path=self.db_path,
        )
        r2 = self.conn.execute("SELECT status FROM jobs WHERE job_id='rej_j1'").fetchone()
        self.assertEqual(r2["status"], "CANCELLED")

    def test_custom_db_enqueue_does_not_overwrite_default_status_json(self) -> None:
        custom_dir = self.root / "custom_q"
        custom_dir.mkdir(parents=True, exist_ok=True)
        custom_db = custom_dir / "custom.db"
        expected_local_status = custom_dir / "gpu_queue_status.json"
        prod_status_before = (
            q.DEFAULT_STATUS_JSON.read_bytes() if q.DEFAULT_STATUS_JSON.exists() else None
        )
        res = subprocess.run(
            [
                sys.executable,
                str(Path(__file__).resolve().parent / "imm_gpu_queue.py"),
                "enqueue",
                "--db-path",
                str(custom_db),
                "--log-dir",
                str(custom_dir / "logs"),
                "--mock-apps-json",
                json.dumps(MOCK_IDLE_GPUS),
                "--job-id",
                "isolated_job_1",
                "--priority",
                "10",
                "--vram-mib",
                "256",
                "--est-sec",
                "5",
                "--gpu-pref",
                "both-idle",
                "--cmd",
                "echo ISOLATED",
            ],
            text=True,
            capture_output=True,
            check=False,
        )
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertTrue(expected_local_status.exists())
        payload = json.loads(expected_local_status.read_text(encoding="utf-8"))
        self.assertEqual(payload["jobs"][0]["job_id"], "isolated_job_1")
        if prod_status_before is not None:
            self.assertEqual(q.DEFAULT_STATUS_JSON.read_bytes(), prod_status_before)

    def test_hold_after_stage_d_never_dequeued_by_run_next_or_drain(self) -> None:
        q.register_experiment(self.conn, "D6_general_viability", "Stage D6", "IMMUTABLE_CONFIRMATORY")
        q.register_experiment(self.conn, "E1_anchor_20x", "Stage E1 Anchor", "IMMUTABLE_CONFIRMATORY")

        self._run_cli(
            "enqueue",
            "--job-id", "stage_d__D6_general_viability",
            "--priority", "60",
            "--vram-mib", "256",
            "--est-sec", "5",
            "--gpu-pref", "both-idle",
            "--experiment-id", "D6_general_viability",
            "--cmd", "echo STAGE_D6_DONE",
            mock_payload=MOCK_IDLE_GPUS,
        )
        self._run_cli(
            "enqueue",
            "--job-id", "e1_anchor_hold_1",
            "--priority", "100",
            "--vram-mib", "256",
            "--est-sec", "5",
            "--gpu-pref", "both-idle",
            "--initial-status", "HOLD_AFTER_STAGE_D",
            "--experiment-id", "E1_anchor_20x",
            "--cmd", "echo SHOULD_NEVER_RUN_WHILE_HELD",
            mock_payload=MOCK_IDLE_GPUS,
        )

        res_drain = self._run_cli("drain", "--timeout-s", "10", "--poll-sec", "0.25", mock_payload=MOCK_IDLE_GPUS)
        self.assertEqual(res_drain.returncode, 0, res_drain.stdout + res_drain.stderr)
        self.assertIn("DRAIN_COMPLETE", res_drain.stdout)

        r_d6 = self.conn.execute("SELECT status FROM jobs WHERE job_id='stage_d__D6_general_viability'").fetchone()
        r_e1 = self.conn.execute("SELECT status FROM jobs WHERE job_id='e1_anchor_hold_1'").fetchone()
        self.assertEqual(r_d6["status"], "DONE")
        self.assertEqual(r_e1["status"], "HOLD_AFTER_STAGE_D")

        # run-next must also never dequeue HOLD_AFTER_STAGE_D
        res_next = self._run_cli("run-next", mock_payload=MOCK_IDLE_GPUS)
        self.assertEqual(res_next.returncode, 0, res_next.stderr)
        self.assertEqual(res_next.stdout.strip(), "NO_QUEUED_JOBS")
        r_e1_after = self.conn.execute("SELECT status FROM jobs WHERE job_id='e1_anchor_hold_1'").fetchone()
        self.assertEqual(r_e1_after["status"], "HOLD_AFTER_STAGE_D")

    def test_release_stage_e_and_hold_stage_e_audit_and_filtering(self) -> None:
        q.register_experiment(self.conn, "E1_anchor_20x", "E1 Anchor", "IMMUTABLE_CONFIRMATORY")
        q.register_experiment(self.conn, "E1_confirm_20x", "E1 Confirm", "ADAPTIVE_WAVE")
        q.register_experiment(self.conn, "other_hold_exp", "Unrelated Held", "ADAPTIVE_WAVE")

        # Stage-E held job (should be released)
        self._run_cli(
            "enqueue", "--job-id", "e1_anchor_j1", "--priority", "50", "--vram-mib", "256",
            "--est-sec", "5", "--gpu-pref", "both-idle", "--initial-status", "HOLD_AFTER_STAGE_D",
            "--experiment-id", "E1_anchor_20x", "--cmd", "echo E1_A", mock_payload=MOCK_IDLE_GPUS,
        )
        # Stage-E job in HOLD_ALTERING (must NOT be released by release-stage-e)
        self._run_cli(
            "enqueue", "--job-id", "e1_confirm_alter", "--priority", "40", "--vram-mib", "256",
            "--est-sec", "5", "--gpu-pref", "both-idle", "--initial-status", "QUEUED",
            "--experiment-id", "E1_confirm_20x", "--cmd", "echo E1_C", mock_payload=MOCK_IDLE_GPUS,
        )
        q.propose_mutation(
            self.conn,
            proposal_id="prop_e1_alter",
            experiment_id="E1_confirm_20x",
            trigger_job_id="e1_trigger",
            bad_metrics={"loss": 9.0},
            proposed_job_patch={"cmd": "echo PATCH"},
            db_path=self.db_path,
        )
        # Non-Stage-E job in HOLD_AFTER_STAGE_D (must NOT be released by release-stage-e)
        self._run_cli(
            "enqueue", "--job-id", "other_held_job", "--priority", "50", "--vram-mib", "256",
            "--est-sec", "5", "--gpu-pref", "both-idle", "--initial-status", "HOLD_AFTER_STAGE_D",
            "--experiment-id", "other_hold_exp", "--cmd", "echo OTHER", mock_payload=MOCK_IDLE_GPUS,
        )
        # Non-Stage-E QUEUED job (must NOT be re-held by hold-stage-e)
        self._run_cli(
            "enqueue", "--job-id", "other_queued_job", "--priority", "50", "--vram-mib", "256",
            "--est-sec", "5", "--gpu-pref", "both-idle", "--initial-status", "QUEUED",
            "--experiment-id", "other_hold_exp", "--cmd", "echo OTHER_Q", mock_payload=MOCK_IDLE_GPUS,
        )

        # Worker role MUST be rejected on release_stage_e / hold_stage_e (API & CLI)
        with self.assertRaises(q.WorkerApprovalForbiddenError):
            q.release_stage_e(self.db_path, actor_role="worker")
        with self.assertRaises(q.WorkerApprovalForbiddenError):
            q.hold_stage_e(self.db_path, actor_role="worker")
        res_rel_worker = self._run_cli(
            "release-stage-e",
            "--actor-role", "worker",
            mock_payload=MOCK_IDLE_GPUS,
        )
        self.assertNotEqual(res_rel_worker.returncode, 0)
        self.assertEqual(
            self.conn.execute("SELECT status FROM jobs WHERE job_id='e1_anchor_j1'").fetchone()["status"],
            "HOLD_AFTER_STAGE_D",
        )

        res_rel = self._run_cli(
            "release-stage-e",
            "--actor-role", "orchestrator",
            "--runtime-model", "Gemini 4 Flash",
            "--rationale", "Stage D passed; release Stage E",
            mock_payload=MOCK_IDLE_GPUS,
        )
        self.assertEqual(res_rel.returncode, 0, res_rel.stderr)
        rel_out = json.loads(res_rel.stdout)
        self.assertEqual(rel_out["action"], "RELEASE_STAGE_E")
        self.assertEqual(rel_out["released_job_ids"], ["e1_anchor_j1"])
        status_after_rel = json.loads(self.status_json.read_text(encoding="utf-8"))
        self.assertEqual(status_after_rel["counts"]["HOLD_AFTER_STAGE_D"], 1)
        self.assertEqual(status_after_rel["counts"]["QUEUED"], 2)
        self.assertEqual(
            self.conn.execute("SELECT status FROM jobs WHERE job_id='e1_anchor_j1'").fetchone()["status"],
            "QUEUED",
        )
        self.assertEqual(
            self.conn.execute("SELECT status FROM jobs WHERE job_id='e1_confirm_alter'").fetchone()["status"],
            "HOLD_ALTERING",
        )
        self.assertEqual(
            self.conn.execute("SELECT status FROM jobs WHERE job_id='other_held_job'").fetchone()["status"],
            "HOLD_AFTER_STAGE_D",
        )

        aud = self.conn.execute(
            "SELECT action, actor_role, runtime_model_signature, rationale FROM mutation_audit_log WHERE audit_id = ?",
            (rel_out["audit_id"],),
        ).fetchone()
        self.assertIsNotNone(aud)
        self.assertEqual(aud["action"], "RELEASE_STAGE_E")
        self.assertEqual(aud["actor_role"], "orchestrator")
        self.assertEqual(aud["runtime_model_signature"], "Gemini 4 Flash")
        self.assertIn("Stage D passed", aud["rationale"])

        # Re-hold unstarted Stage-E jobs via CLI hold-stage-e
        res_hold_worker = self._run_cli(
            "hold-stage-e",
            "--actor-role", "worker",
            mock_payload=MOCK_IDLE_GPUS,
        )
        self.assertNotEqual(res_hold_worker.returncode, 0)
        res_hold = self._run_cli(
            "hold-stage-e",
            "--actor-role", "orchestrator",
            "--runtime-model", "Gemini 4 Flash",
            "--rationale", "Pause Stage E before launch",
            mock_payload=MOCK_IDLE_GPUS,
        )
        self.assertEqual(res_hold.returncode, 0, res_hold.stderr)
        hold_out = json.loads(res_hold.stdout)
        self.assertEqual(hold_out["action"], "HOLD_STAGE_E")
        self.assertEqual(hold_out["held_job_ids"], ["e1_anchor_j1"])
        status_after_hold = json.loads(self.status_json.read_text(encoding="utf-8"))
        self.assertEqual(status_after_hold["counts"]["HOLD_AFTER_STAGE_D"], 2)
        self.assertEqual(status_after_hold["counts"]["QUEUED"], 1)
        self.assertEqual(
            self.conn.execute("SELECT status FROM jobs WHERE job_id='e1_anchor_j1'").fetchone()["status"],
            "HOLD_AFTER_STAGE_D",
        )
        self.assertEqual(
            self.conn.execute("SELECT status FROM jobs WHERE job_id='other_queued_job'").fetchone()["status"],
            "QUEUED",
        )

    def test_run_stage_e_general_lm_enqueue_registers_hold_after_stage_d(self) -> None:
        custom_dir = self.root / "stage_e_q"
        custom_dir.mkdir(parents=True, exist_ok=True)
        custom_db = custom_dir / "queue.db"
        expected_status_json = custom_dir / "gpu_queue_status.json"
        prod_status_before = (
            q.DEFAULT_STATUS_JSON.read_bytes() if q.DEFAULT_STATUS_JSON.exists() else None
        )

        worktree_root = Path(__file__).resolve().parent.parent
        cpa_py = Path("/home/mrpoink/Projects/CPA/.venv/bin/python")
        py_bin = str(cpa_py) if cpa_py.exists() else sys.executable
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = ""
        env["OMP_NUM_THREADS"] = "4"
        env["PYTHONPATH"] = str(worktree_root / "python")
        env["IMM_QUEUE_MOCK_APPS_JSON"] = json.dumps(MOCK_IDLE_GPUS)

        res = subprocess.run(
            [
                py_bin,
                "-m",
                "imm_v1_38_stage_e.run_stage_e_general_lm",
                "--enqueue",
                "--db",
                str(custom_db),
            ],
            cwd=str(worktree_root),
            env=env,
            text=True,
            capture_output=True,
            check=False,
        )
        self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
        self.assertTrue(expected_status_json.exists())
        if prod_status_before is not None:
            self.assertEqual(q.DEFAULT_STATUS_JSON.read_bytes(), prod_status_before)

        conn = q.init_db(custom_db)
        try:
            exps = {
                r["experiment_id"]: dict(r)
                for r in conn.execute("SELECT * FROM experiments").fetchall()
            }
            self.assertEqual(
                set(exps.keys()),
                {"E1_anchor_20x", "E1_confirm_20x", "E2_zeroshot_general_eval"},
            )
            self.assertEqual(exps["E1_anchor_20x"]["mode"], "IMMUTABLE_CONFIRMATORY")
            self.assertEqual(exps["E1_confirm_20x"]["mode"], "ADAPTIVE_WAVE")
            self.assertEqual(exps["E2_zeroshot_general_eval"]["mode"], "IMMUTABLE_CONFIRMATORY")

            jobs = conn.execute("SELECT job_id, experiment_id, status, gpu_pref, cmd FROM jobs").fetchall()
            self.assertEqual(len(jobs), 25)
            self.assertTrue(all(r["status"] == "HOLD_AFTER_STAGE_D" for r in jobs))
            self.assertTrue(all(r["gpu_pref"] == "both-idle" for r in jobs))
            self.assertTrue(all(".venv/bin/python" in r["cmd"] for r in jobs))
            self.assertTrue(all("PYTHONPATH=" in r["cmd"] for r in jobs))
            self.assertTrue(all("--device auto" in r["cmd"] for r in jobs))
        finally:
            conn.close()

    def test_depends_on_failed_transitions_to_blocked_upstream_and_never_launches(self) -> None:
        marker = self.root / "downstream_should_not_exist.txt"
        res_up = self._run_cli(
            "enqueue",
            "--job-id", "up_fail_job",
            "--priority", "50",
            "--vram-mib", "256",
            "--est-sec", "5",
            "--gpu-pref", "any",
            "--cmd", "exit 1",
            mock_payload=MOCK_IDLE_GPUS,
        )
        self.assertEqual(res_up.returncode, 0, res_up.stderr)

        res_down = self._run_cli(
            "enqueue",
            "--job-id", "down_after_fail",
            "--priority", "100",
            "--vram-mib", "256",
            "--est-sec", "5",
            "--gpu-pref", "any",
            "--depends-on", "up_fail_job",
            "--cmd", f"touch {marker}",
            mock_payload=MOCK_IDLE_GPUS,
        )
        self.assertEqual(res_down.returncode, 0, res_down.stderr)

        res_cascade = self._run_cli(
            "enqueue",
            "--job-id", "down_cascade_job",
            "--priority", "120",
            "--vram-mib", "256",
            "--est-sec", "5",
            "--gpu-pref", "any",
            "--depends-on", "down_after_fail",
            "--cmd", f"touch {marker}",
            mock_payload=MOCK_IDLE_GPUS,
        )
        self.assertEqual(res_cascade.returncode, 0, res_cascade.stderr)

        res_drain = self._run_cli("drain", "--timeout-s", "10", "--poll-sec", "0.25", mock_payload=MOCK_IDLE_GPUS)
        self.assertEqual(res_drain.returncode, 0, res_drain.stdout + res_drain.stderr)
        self.assertFalse(marker.exists(), "Downstream job launched despite failed upstream!")

        r_up = self.conn.execute("SELECT status FROM jobs WHERE job_id='up_fail_job'").fetchone()
        r_down = self.conn.execute("SELECT status, reason FROM jobs WHERE job_id='down_after_fail'").fetchone()
        r_cas = self.conn.execute("SELECT status, reason FROM jobs WHERE job_id='down_cascade_job'").fetchone()
        self.assertEqual(r_up["status"], "FAILED")
        self.assertEqual(r_down["status"], "BLOCKED_UPSTREAM")
        self.assertIn("up_fail_job", str(r_down["reason"]))
        self.assertEqual(r_cas["status"], "BLOCKED_UPSTREAM")
        self.assertIn("down_after_fail", str(r_cas["reason"]))

        res_st = self._run_cli("status", mock_payload=MOCK_IDLE_GPUS)
        self.assertEqual(res_st.returncode, 0, res_st.stderr)
        self.assertIn("BLOCKED_UPSTREAM=2", res_st.stdout)

    def test_depends_on_done_missing_or_empty_artifact_blocked_upstream(self) -> None:
        missing_art = self.root / "missing_ckpt.pt"
        empty_art = self.root / "empty_ckpt.pt"
        empty_art.write_bytes(b"")
        marker = self.root / "should_not_run_artifact.txt"

        self._run_cli(
            "enqueue",
            "--job-id", "up_done_no_art",
            "--priority", "80",
            "--vram-mib", "256",
            "--est-sec", "5",
            "--gpu-pref", "any",
            "--cmd", "echo UP_DONE",
            mock_payload=MOCK_IDLE_GPUS,
        )
        self._run_cli(
            "enqueue",
            "--job-id", "down_missing_art",
            "--priority", "60",
            "--vram-mib", "256",
            "--est-sec", "5",
            "--gpu-pref", "any",
            "--depends-on", "up_done_no_art",
            "--require-artifact", str(missing_art),
            "--cmd", f"touch {marker}",
            mock_payload=MOCK_IDLE_GPUS,
        )
        self._run_cli(
            "enqueue",
            "--job-id", "down_empty_art",
            "--priority", "50",
            "--vram-mib", "256",
            "--est-sec", "5",
            "--gpu-pref", "any",
            "--depends-on", "up_done_no_art",
            "--require-artifact", str(empty_art),
            "--cmd", f"touch {marker}",
            mock_payload=MOCK_IDLE_GPUS,
        )

        res_drain = self._run_cli("drain", "--timeout-s", "10", "--poll-sec", "0.25", mock_payload=MOCK_IDLE_GPUS)
        self.assertEqual(res_drain.returncode, 0, res_drain.stdout + res_drain.stderr)
        self.assertFalse(marker.exists())

        r_up = self.conn.execute("SELECT status FROM jobs WHERE job_id='up_done_no_art'").fetchone()
        r_m = self.conn.execute("SELECT status, reason FROM jobs WHERE job_id='down_missing_art'").fetchone()
        r_e = self.conn.execute("SELECT status, reason FROM jobs WHERE job_id='down_empty_art'").fetchone()
        self.assertEqual(r_up["status"], "DONE")
        self.assertEqual(r_m["status"], "BLOCKED_UPSTREAM")
        self.assertIn("missing or empty required artifact", str(r_m["reason"]))
        self.assertEqual(r_e["status"], "BLOCKED_UPSTREAM")
        self.assertIn("missing or empty required artifact", str(r_e["reason"]))

    def test_depends_on_done_and_valid_artifacts_dequeues_cleanly(self) -> None:
        art1 = self.root / "ckpt_stage_a.pt"
        art2 = self.root / "report_stage_a.json"
        marker = self.root / "downstream_ran_ok.txt"

        self._run_cli(
            "enqueue",
            "--job-id", "up_writes_art",
            "--priority", "10",
            "--vram-mib", "256",
            "--est-sec", "5",
            "--gpu-pref", "any",
            "--cmd", f"sh -c 'echo ok > {art1} && echo {{}} > {art2}'",
            mock_payload=MOCK_IDLE_GPUS,
        )
        # Higher priority on downstream ensures scheduling respects dependency order
        self._run_cli(
            "enqueue",
            "--job-id", "down_after_art",
            "--priority", "100",
            "--vram-mib", "256",
            "--est-sec", "5",
            "--gpu-pref", "any",
            "--depends-on", "up_writes_art",
            "--require-artifact", str(art1),
            "--require-artifact", str(art2),
            "--cmd", f"touch {marker}",
            mock_payload=MOCK_IDLE_GPUS,
        )

        res_drain = self._run_cli("drain", "--timeout-s", "10", "--poll-sec", "0.25", mock_payload=MOCK_IDLE_GPUS)
        self.assertEqual(res_drain.returncode, 0, res_drain.stdout + res_drain.stderr)
        self.assertTrue(marker.exists(), "Downstream job did not launch after upstream DONE + artifacts!")

        r_up = self.conn.execute("SELECT status FROM jobs WHERE job_id='up_writes_art'").fetchone()
        r_down = self.conn.execute("SELECT status FROM jobs WHERE job_id='down_after_art'").fetchone()
        self.assertEqual(r_up["status"], "DONE")
        self.assertEqual(r_down["status"], "DONE")

        # Verify legacy queue.db without new columns migrates safely without losing rows
        legacy_db = self.root / "legacy_v1_dep.db"
        lconn = sqlite3.connect(str(legacy_db))
        lconn.execute(
            """
            CREATE TABLE jobs (
                job_id TEXT PRIMARY KEY, priority INTEGER NOT NULL, vram_mib INTEGER NOT NULL,
                est_sec INTEGER NOT NULL, gpu_pref TEXT NOT NULL, cmd TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'QUEUED', created_at TEXT NOT NULL
            )
            """
        )
        lconn.execute(
            "INSERT INTO jobs (job_id, priority, vram_mib, est_sec, gpu_pref, cmd, status, created_at) "
            "VALUES ('old_row_1', 10, 512, 5, 'any', 'echo hi', 'DONE', '2026-12-01T00:00:00Z')"
        )
        lconn.commit()
        lconn.close()
        mconn = q.init_db(legacy_db)
        try:
            cols = {str(r["name"]) for r in mconn.execute("PRAGMA table_info(jobs)").fetchall()}
            self.assertIn("depends_on_job_id", cols)
            self.assertIn("required_artifacts_json", cols)
            old_row = mconn.execute("SELECT job_id, status, depends_on_job_id FROM jobs WHERE job_id='old_row_1'").fetchone()
            self.assertEqual(old_row["status"], "DONE")
            self.assertIsNone(old_row["depends_on_job_id"])
        finally:
            mconn.close()

    def test_malformed_required_artifacts_json_fails_closed_to_blocked_upstream(self) -> None:
        marker = self.root / "should_not_run_malformed.txt"
        self.conn.execute(
            """
            INSERT INTO jobs (
                job_id, priority, vram_mib, est_sec, gpu_pref, cmd, status, created_at,
                required_artifacts_json
            )
            VALUES
              ('bad_art_syntax', 90, 256, 5, 'any', ?, 'QUEUED', '2026-12-23T00:00:00Z', '{not_valid_json'),
              ('bad_art_type', 80, 256, 5, 'any', ?, 'QUEUED', '2026-12-23T00:00:01Z', '{"a": 1}')
            """,
            (f"touch {marker}", f"touch {marker}"),
        )
        self.conn.commit()

        res_drain = self._run_cli("drain", "--timeout-s", "10", "--poll-sec", "0.25", mock_payload=MOCK_IDLE_GPUS)
        self.assertEqual(res_drain.returncode, 0, res_drain.stdout + res_drain.stderr)
        self.assertFalse(marker.exists(), "Job with malformed required_artifacts_json launched!")

        for jid in ("bad_art_syntax", "bad_art_type"):
            row = self.conn.execute(
                "SELECT status, reason FROM jobs WHERE job_id = ?", (jid,)
            ).fetchone()
            self.assertEqual(row["status"], "BLOCKED_UPSTREAM")
            self.assertIn("malformed required_artifacts_json", str(row["reason"]))

    def test_normalize_queued_milestone_sft_jobs_idempotent_and_cli(self) -> None:
        broken_cmd = (
            "CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONPATH=/tmp/py "
            "/usr/local/bin/python3.12 -u -m imm_v1_40_zero_crutch.run_zero_crutch_v_plus_1_sft "
            "--tier H_150M --device cuda:1 --optimizer int8_adamw --milestone-tag 1500M"
        )
        cancelled_cmd = (
            "PYTHONPATH=/tmp/py /usr/bin/python3 -m imm_v1_40_zero_crutch.run_zero_crutch_v_plus_1_sft "
            "--device cuda:1 --milestone-tag 375M"
        )
        unrelated_cmd = "/usr/bin/python3 -c 'print(1)' --device cuda:1"

        self.conn.execute(
            """
            INSERT INTO jobs (job_id, priority, vram_mib, est_sec, gpu_pref, cmd, status, created_at)
            VALUES
              ('sft_v140_H150M_milestone_chat_1500M', 88, 8800, 1800, 'opposite-or-idle', ?, 'QUEUED', '2026-12-25T00:00:00Z'),
              ('sft_v140_H150M_milestone_chat_375M', 88, 8800, 1800, 'opposite-or-idle', ?, 'CANCELLED', '2026-12-25T00:00:01Z'),
              ('unrelated_queued_job', 50, 9000, 60, 'any', ?, 'QUEUED', '2026-12-25T00:00:02Z')
            """,
            (broken_cmd, cancelled_cmd, unrelated_cmd),
        )
        self.conn.commit()

        res1 = q.normalize_queued_milestone_sft_jobs(self.conn)
        self.assertEqual(res1["normalized_count"], 1)
        self.assertEqual(res1["job_ids"], ["sft_v140_H150M_milestone_chat_1500M"])

        row_1500 = self.conn.execute(
            "SELECT cmd, vram_mib FROM jobs WHERE job_id = 'sft_v140_H150M_milestone_chat_1500M'"
        ).fetchone()
        cmd_1500 = str(row_1500["cmd"])
        self.assertTrue(cmd_1500.startswith("PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "))
        self.assertIn("/home/mrpoink/Projects/CPA/.venv/bin/python ", cmd_1500)
        self.assertNotIn("/usr/local/bin/python3.12", cmd_1500)
        self.assertIn("--device cuda:0", cmd_1500)
        self.assertNotIn("--device cuda:1", cmd_1500)
        self.assertIn("--use-grad-ckpt", cmd_1500)
        self.assertEqual(int(row_1500["vram_mib"]), 6500)

        # Non-QUEUED milestone job and unrelated QUEUED job must remain untouched
        row_375 = self.conn.execute(
            "SELECT cmd, vram_mib FROM jobs WHERE job_id = 'sft_v140_H150M_milestone_chat_375M'"
        ).fetchone()
        self.assertEqual(str(row_375["cmd"]), cancelled_cmd)
        self.assertEqual(int(row_375["vram_mib"]), 8800)

        row_unrel = self.conn.execute(
            "SELECT cmd, vram_mib FROM jobs WHERE job_id = 'unrelated_queued_job'"
        ).fetchone()
        self.assertEqual(str(row_unrel["cmd"]), unrelated_cmd)
        self.assertEqual(int(row_unrel["vram_mib"]), 9000)

        # Second pass must be an exact no-op with zero SQLite writes
        changes_before = self.conn.total_changes
        res2 = q.normalize_queued_milestone_sft_jobs(self.conn)
        self.assertEqual(res2, {"normalized_count": 0, "job_ids": []})
        self.assertEqual(self.conn.total_changes, changes_before)

        # CLI subcommand test with --db flag
        self.conn.execute(
            """
            INSERT INTO jobs (job_id, priority, vram_mib, est_sec, gpu_pref, cmd, status, created_at)
            VALUES (
                'sft_v140_H150M_milestone_chat_2250M', 88, 9200, 1800, 'opposite-or-idle',
                '/usr/bin/python3 -m imm_v1_40_zero_crutch.run_zero_crutch_v_plus_1_sft --device cuda:1',
                'QUEUED', '2026-12-25T00:00:03Z'
            )
            """
        )
        self.conn.commit()
        cli_res = subprocess.run(
            [
                sys.executable,
                str(Path(__file__).resolve().parent / "imm_gpu_queue.py"),
                "normalize-milestone-sft",
                "--db",
                str(self.db_path),
            ],
            text=True,
            capture_output=True,
            check=False,
        )
        self.assertEqual(cli_res.returncode, 0, cli_res.stdout + cli_res.stderr)
        payload = json.loads(cli_res.stdout.strip())
        self.assertEqual(
            payload,
            {"normalized_count": 1, "job_ids": ["sft_v140_H150M_milestone_chat_2250M"]},
        )
        row_2250 = self.conn.execute(
            "SELECT cmd, vram_mib FROM jobs WHERE job_id = 'sft_v140_H150M_milestone_chat_2250M'"
        ).fetchone()
        self.assertTrue(str(row_2250["cmd"]).startswith("PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "))
        self.assertIn("/home/mrpoink/Projects/CPA/.venv/bin/python", str(row_2250["cmd"]))
        self.assertIn("--device cuda:0", str(row_2250["cmd"]))
        self.assertIn("--use-grad-ckpt", str(row_2250["cmd"]))
        self.assertEqual(int(row_2250["vram_mib"]), 6500)

        # Verify drain automatically normalizes QUEUED milestone SFT jobs before dequeue
        self.conn.execute("DELETE FROM jobs")
        drain_broken_cmd = (
            "/usr/bin/python3 -c "
            "\"import sys; assert sys.argv[1:] == ['--device', 'cuda:0', '--use-grad-ckpt']\" "
            "--device cuda:1"
        )
        self.conn.execute(
            """
            INSERT INTO jobs (job_id, priority, vram_mib, est_sec, gpu_pref, cmd, status, created_at)
            VALUES (
                'sft_v140_H150M_milestone_chat_3000M', 88, 8800, 5, 'opposite-or-idle',
                ?, 'QUEUED', '2026-12-25T00:00:04Z'
            )
            """,
            (drain_broken_cmd,),
        )
        self.conn.commit()
        drain_res = self._run_cli("drain", "--timeout-s", "10", "--poll-sec", "0.25", mock_payload=MOCK_IDLE_GPUS)
        self.assertEqual(drain_res.returncode, 0, drain_res.stdout + drain_res.stderr)
        row_3000 = self.conn.execute(
            "SELECT status, exit_code, vram_mib, cmd FROM jobs WHERE job_id = 'sft_v140_H150M_milestone_chat_3000M'"
        ).fetchone()
        self.assertEqual(row_3000["status"], "DONE")
        self.assertEqual(int(row_3000["exit_code"]), 0)
        self.assertEqual(int(row_3000["vram_mib"]), 6500)
        self.assertTrue(str(row_3000["cmd"]).startswith("PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "))
        self.assertIn("/home/mrpoink/Projects/CPA/.venv/bin/python", str(row_3000["cmd"]))
        self.assertIn("--device cuda:0", str(row_3000["cmd"]))
        self.assertIn("--use-grad-ckpt", str(row_3000["cmd"]))


if __name__ == "__main__":
    unittest.main(verbosity=2)
