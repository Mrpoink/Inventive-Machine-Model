# IMM v1.38 Stage D & Zero-CUDA Dashboard — Gate V1 Final Audit

- **GATE_V1_VERDICT:** `APPROVED_CLEAN`
- **Verifier Model:** `Gemini 4 Pro` (`verifier_rank: 3 > builder_rank: 1`, builder: `Gemini 4 Flash`)
- **Timestamp (UTC):** `2026-12-15T02:36:30Z`
- **Execution Mode:** 100% CPU-ONLY (`CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4 nice -n 10`), zero GPU VRAM allocated, `/data/imm_v1_38_stageb_run` read-only, `imm-v138-multiday.service` untouched.

## Final Delta Verification Summary (0 Blockers)

1. **`python/imm_v1_38_stage_d/code_sandbox.py` (5-Layer Sandbox + Nonce/Stdout Isolation):**
   - Verified `secrets.token_hex(16)` `nonce`, `StringIO` stdout/stderr capture during `exec`, `returncode == 0` + `len(stdout_lines) == 1` + `nonce` check, `except BaseException:`, `operator.attrgetter` removal + safe module proxies (`_os`/`_sys` stripped), `_safe_getattr`/`_safe_import`, `sys.addaudithook`, and `RLIMIT_AS/CPU/FSIZE/NPROC=0`.
   - **15/15 red-team vectors blocked (`passed=False`, `0` files created):** `KeyboardInterrupt`/`GeneratorExit`/`BaseException` stdout JSON spoofing, `operator.attrgetter` -> `random.randint.__globals__['_os']._exit(0)`, `from operator import attrgetter`, `posix.posix_spawn`, `posix.symlink`, `posix.mkfifo`, `sqlite3.connect`, `_ctypes`, `_posixsubprocess`, `socket`, `open('/etc/passwd','r')`, and `while True: pass`.
   - **Corpus compatibility:** Legitimate stdlib/class tests and 45/45 sampled corpus tasks across `train`/`val`/`test` pass cleanly.
2. **Track 1 (`linux-aide` & `imm_gpu_queue.py` v2):**
   - `pytest -q tests/test_gpu_queue_dashboard.py`: **8 passed in 3.94s**.
   - `pytest -q tools/test_imm_gpu_queue.py`: **11 passed in 3.84s**.
   - Partial-baseline `_synthesize_stage_c` `_fmt_opt` + `IN-FLIGHT` guards, `gpu_dashboard.html` `data-job-id` delegated click listener, live `/data/imm_v1_38_stageb_run` read-only ingestion (`"torch" not in sys.modules`, `0` CUDA bytes, `36/60` = `60.0%` job count vs `2.71%` FLOPs, `eta_h=132.14h`), `[IMMUTABLE LOCK]` `403`, HMAC/role separation, and `--enqueue --db <tmp_db>` isolation all verified clean.
3. **Track 2 (`IMM v1.38 Stage D` Suite & Corpora):**
   - `python/verify_v1_38_stage_d_suite.py`: **`STAGE_D_VERIFY PASS=True failures=0`**.
   - Fresh CPU smoke `run_stage_d_suite.py --smoke`: `wall_s=76.39s < 90s`, `resume_loss_diff=0.0` across `SIGKILL`, `D0..D5` completed; `_rotate_and_save_checkpoint` verified; `19/20` precursor SHA-256 + `models_1_38.py` + `tokenizer_1_19.json` + `IMMUTABLE_STAGE_D_INVARIANTS.json` intact; zero AST scaffolds; `build_stage_d_optimizer` `1/m_ff` `muP` verified across `S_250k..XXL_30M`; `0.0` reload diff, `<= 1e-5` `.generate()` parity across `(1,1)..(64,65)`, `0.0` future-turn peek, `o1_byte_diff=0`, `XXL_30M=111,272 B`; lossless `StageDTokenizerCodec`; `0` overlap across chat & code splits.

## Model Signatures

- **Gate V1 Final Auditor:** `Gemini 4 Pro` (`verifier_rank: 3 > builder_rank: 1`)
- **Builder:** `Gemini 4 Flash` (`builder_rank: 1`)
