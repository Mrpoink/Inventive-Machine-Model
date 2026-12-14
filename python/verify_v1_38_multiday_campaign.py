"""Independent Verifier for IMM v1.38 Stage B Multi-Day Pure-LM Campaign."""

from __future__ import annotations

import os

for _env_k in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[_env_k] = "1"
os.environ["PYTHONHASHSEED"] = "0"
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
os.environ["TRITON_DEFAULT_FP_FUSION"] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
from typing import Any

from imm_v1_38_precursor.models_1_38 import V138_TIERS, check_ast_zero_scaffold_v138_models
from imm_v1_38_precursor.telemetry_1_38 import mean_std_ddof1

SIGNED_BY_MODEL = "Gemini 4 Hydrogen High (gemini-4-hydrogen-tiered-high)"
EXPECTED_INVARIANTS_SHA256 = "fbdbbac011afcb73aa9b1820e3360962ba4a87d6873c1f4de005ec77f6081430"
PUBLIC_DIR = Path(__file__).resolve().parent.parent / "public" / "data" / "v1_38_precursor"
INVARIANTS_PATH = PUBLIC_DIR / "IMMUTABLE_PRECURSOR_INVARIANTS.json"
MAX_DISK_CAP_BYTES = 30 * (1024**3)


def _assert_finite(obj: Any, loc: str = "root") -> None:
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise AssertionError(f"Non-finite float at {loc}: {obj}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _assert_finite(v, f"{loc}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            _assert_finite(v, f"{loc}[{i}]")


def verify_campaign(out_dir: Path, require_eval73: bool = True) -> dict[str, Any]:
    failures: list[str] = []

    def _chk(cond: bool, msg: str) -> None:
        if not cond:
            failures.append(msg)

    # 1. Immutable invariants SHA-256 & AST zero-scaffold
    inv_sha = hashlib.sha256(INVARIANTS_PATH.read_bytes()).hexdigest()
    _chk(inv_sha == EXPECTED_INVARIANTS_SHA256, f"Invariants SHA mismatch: {inv_sha}")
    ast_res = check_ast_zero_scaffold_v138_models()
    _chk(bool(ast_res["passed"]), f"AST violations: {ast_res['violations']}")

    # 2. PG-19 manifest
    pg_man_p = PUBLIC_DIR / "pg19_corpus_manifest_sha256.json"
    _chk(pg_man_p.exists(), f"Missing {pg_man_p}")
    if pg_man_p.exists():
        pg_man = json.loads(pg_man_p.read_text(encoding="utf-8"))
        _chk(pg_man.get("signed_by_model") == SIGNED_BY_MODEL, "pg19 manifest bad signature")
        _chk(bool(pg_man.get("zero_book_overlap_verified")), "pg19 overlap not verified")
        sp = pg_man.get("splits", {})
        _chk(int(sp.get("train", {}).get("n_tokens", 0)) >= 200_000_000, "pg19 train < 200M")
        _chk(int(sp.get("val", {}).get("n_tokens", 0)) >= 4_000_000, "pg19 val < 4M")
        _chk(int(sp.get("test", {}).get("n_tokens", 0)) >= 4_000_000, "pg19 test < 4M")

    # 3. eval_seed=73 confirmation
    ev73_p = PUBLIC_DIR / "eval_seed73_confirmation.json"
    if require_eval73:
        _chk(ev73_p.exists(), f"Missing {ev73_p}")
        if ev73_p.exists():
            ev73 = json.loads(ev73_p.read_text(encoding="utf-8"))
            _assert_finite(ev73, "eval_seed73_confirmation")
            _chk(ev73.get("signed_by_model") == SIGNED_BY_MODEL, "eval73 bad signature")
            _chk(int(ev73.get("eval_seed", 0)) == 73, "eval73 seed mismatch")
            pp73 = ev73.get("probes_passed", {})
            _chk(bool(pp73.get("P1")) and bool(pp73.get("P2")) and bool(pp73.get("P4")), f"eval73 P1/P2/P4 failed: {pp73}")

    # 4. Calibration JSON
    cal_p = PUBLIC_DIR / "multiday_schedule_calibration.json"
    _chk(cal_p.exists(), f"Missing {cal_p}")
    if cal_p.exists():
        cal = json.loads(cal_p.read_text(encoding="utf-8"))
        eh = float(cal.get("est_hours", 0.0))
        _chk(48.0 <= eh <= 84.0, f"Calibration est_hours={eh:.2f} outside [48, 84]")
        _chk(float(cal.get("xxl_30m_peak_vram_mib", 99999.0)) < 10752.0, "XXL_30M VRAM >= 10.5 GiB")

    # 5. Campaign out_dir checks
    _chk(out_dir.exists(), f"Missing out_dir={out_dir}")
    sup_p = out_dir / "supervisor_status.json"
    sum_p = out_dir / "campaign_summary.json"
    _chk(sup_p.exists(), f"Missing {sup_p}")
    _chk(sum_p.exists(), f"Missing {sum_p}")

    if sup_p.exists():
        sup = json.loads(sup_p.read_text(encoding="utf-8"))
        for k in ("phase", "job_id", "step", "total_steps", "tokens_done", "loss", "tok_s", "elapsed_h", "eta_h", "gpu_vram_mib"):
            _chk(k in sup, f"supervisor_status.json missing {k}")
        _assert_finite(sup, "supervisor_status")

    if sum_p.exists():
        summ = json.loads(sum_p.read_text(encoding="utf-8"))
        _assert_finite(summ, "campaign_summary")
        _chk(summ.get("signed_by_model") == SIGNED_BY_MODEL, "campaign_summary bad signature")
        if summ.get("mode") == "smoke":
            _chk("resume_loss_diff" in summ, "campaign_summary missing resume_loss_diff")
            if "resume_loss_diff" in summ:
                _chk(float(summ["resume_loss_diff"]) == 0.0, f"resume_loss_diff={summ['resume_loss_diff']}")
        _chk("repeat_loss_diff" in summ, "campaign_summary missing repeat_loss_diff")
        if "repeat_loss_diff" in summ:
            _chk(float(summ["repeat_loss_diff"]) == 0.0, f"repeat_loss_diff={summ['repeat_loss_diff']} > 0.0")
        _chk("repeat_ppl_diff" in summ, "campaign_summary missing repeat_ppl_diff")
        if "repeat_ppl_diff" in summ:
            _chk(float(summ["repeat_ppl_diff"]) == 0.0, f"repeat_ppl_diff={summ['repeat_ppl_diff']} > 0.0")
        _chk(int(summ.get("disk_usage_bytes", 0)) < MAX_DISK_CAP_BYTES, "Disk cap exceeded")

    job_res_paths = sorted((out_dir / "jobs").glob("*/result.json"))
    _chk(len(job_res_paths) > 0, "No job result.json files found")
    job_results: list[dict[str, Any]] = []
    for jp in job_res_paths:
        raw_txt = jp.read_text(encoding="utf-8")
        _chk("Worker #" not in raw_txt, f"Placeholder string in {jp}")
        jr = json.loads(raw_txt)
        _assert_finite(jr, str(jp))
        band = V138_TIERS[jr["tier"]]["band"]
        _chk(band[0] <= int(jr["non_emb_params"]) <= band[1], f"{jp}: params out of band")
        if jr["arm"] in ("IMM-PureLM", "GatedDeltaNet-Fair-LM"):
            _chk(int(jr["o1_byte_diff"]) == 0, f"{jp}: o1_byte_diff != 0")
        job_results.append(jr)

    # 6. CSVs: non-empty, zero /home/ leaks, paired_comparisons ddof=1 exact recompute
    csv_dir = out_dir / "csv"
    req_csvs = (
        "pg19_scaling_curve.csv",
        "s2_s3_context_curve.csv",
        "imm_telemetry_summary.csv",
        "paired_comparisons.csv",
    )
    for cname in req_csvs:
        cp = csv_dir / cname
        _chk(cp.exists(), f"Missing CSV {cp}")
        if cp.exists():
            txt = cp.read_text(encoding="utf-8")
            _chk("/home/" not in txt, f"/home/ path leak in {cp}")
            _chk("Worker #" not in txt, f"Worker placeholder in {cp}")
            rows = list(csv.DictReader(txt.splitlines()))
            _chk(len(rows) > 0, f"Empty CSV {cp}")

    # Validate imm_telemetry_summary.csv grad_rms_* columns and non-zero core gradients
    tel_path = csv_dir / "imm_telemetry_summary.csv"
    if tel_path.exists():
        tel_rows = list(csv.DictReader(tel_path.read_text(encoding="utf-8").splitlines()))
        grad_rms_cols = (
            "grad_rms_lie_monoid",
            "grad_rms_kv_wk",
            "grad_rms_kv_wv",
            "grad_rms_iekf_theta_q",
            "grad_rms_gate_a",
            "grad_rms_kv2lie",
            "grad_rms_marshal_vip",
        )
        for idx, row in enumerate(tel_rows):
            for col in grad_rms_cols:
                _chk(col in row, f"imm_telemetry_summary.csv missing column {col}")
                if col in row:
                    val = float(row[col])
                    _chk(math.isfinite(val) and val >= 0.0, f"imm_telemetry_summary.csv row {idx} invalid {col}={val}")
            if "grad_rms_lie_monoid" in row and "grad_rms_kv_wk" in row:
                _chk(
                    float(row["grad_rms_lie_monoid"]) > 0.0 and float(row["grad_rms_kv_wk"]) > 0.0,
                    f"imm_telemetry_summary.csv row {idx} ({row.get('tier')} {row.get('checkpoint_tag')}) has zero core grad_rms",
                )

    # Recompute paired_comparisons ddof=1 from job_results
    pc_path = csv_dir / "paired_comparisons.csv"
    if pc_path.exists():
        pc_rows = list(csv.DictReader(pc_path.read_text(encoding="utf-8").splitlines()))
        for row in pc_rows:
            tier, tag, m_name = row["tier"], row["checkpoint_tag"], row["metric"]
            imm_vals = [
                float(r[tag]["pg19_val"]["ppl"] if m_name == "pg19_val_ppl" else r[tag]["pg19_test"]["ppl"])
                for r in job_results
                if r["tier"] == tier and (not r["is_repeat"]) and r["arm"] == "IMM-PureLM" and r.get(tag)
            ]
            if imm_vals:
                re_imm = mean_std_ddof1(imm_vals)
                _chk(abs(re_imm["mean"] - float(row["imm_mean"])) <= 1e-4, f"paired mismatch mean {tier} {tag}")
                _chk(abs(re_imm["std_ddof1"] - float(row["imm_sd"])) <= 1e-4, f"paired mismatch sd {tier} {tag}")

    report = {
        "schema": "imm_v1_38_verify_multiday_v1",
        "signed_by_model": SIGNED_BY_MODEL,
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "out_dir": str(out_dir.name),
        "n_job_results": len(job_results),
        "passed": len(failures) == 0,
        "failure_count": len(failures),
        "failures": failures,
    }
    rep_path = out_dir / "verification_report.json"
    rep_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify IMM v1.38 Stage B Multi-Day Campaign Outputs")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--skip-eval73-check", action="store_true")
    args = parser.parse_args(argv)
    rep = verify_campaign(args.out_dir, require_eval73=(not args.skip_eval73_check))
    print(f"VERIFY PASS={rep['passed']} jobs={rep['n_job_results']} failures={rep['failure_count']}")
    if not rep["passed"]:
        for f in rep["failures"]:
            print("FAIL:", f)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
