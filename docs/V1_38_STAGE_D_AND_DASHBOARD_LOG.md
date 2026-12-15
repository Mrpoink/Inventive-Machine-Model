# IMM v1.38 Stage D & Dashboard Engineering Log

## Track 2 Receipt — Stage D (`D0..D5` Suite, Corpora, Persistence, Sandbox & Verifier)
- **Signed By:** `Gemini 4 Flash`
- **Worktree:** `/home/mrpoink/Projects/CPA/.worktrees/v1.38-stage-d-chat-code-kinematics`
- **Timestamp (UTC):** `2026-12-15T02:02:00Z`
- **Frozen Precursor Integrity:**
  - `python/imm_v1_38_precursor/models_1_38.py` SHA-256: `fe72aa65cd52df109beb51fe45dada8cedc9912ac82ba39e829191a5e3256ef5` (unmodified)
  - `tokenizer_1_19.json` SHA-256: `89b4e26d95f48a3ada7fffac2b08b32da76188b6766f23cb7d72dcd01714e82a` (unmodified)
  - `public/data/v1_38_stage_d/IMMUTABLE_STAGE_D_INVARIANTS.json` locked in `public/data/v1_38_stage_d/stage_d_invariants_sha256.json` (`d9cfa1b9e98b48649ffff2b5071519dd5d8098f9258248b39d8658d374422b76`).
- **Tokenizer Round-Trip & Codec:**
  - Raw `tokenizer_1_19.json` (`vocab=527`) drops 60 ASCII characters (including `>`, `_`, `\t`, `[`, `]`, `*`, `%`, `"`, `'`, `q`, `z`, `{`, `}`).
  - Built `StageDTokenizerCodec` (`python/imm_v1_38_stage_d/tokenizer_codec.py`) combining frozen BPE `4..526` with lossless UTF-8 byte fallback slots `528..783` inside `VOCAB_SIZE=2048`. Verified 100% exact round-trip in `public/data/v1_38_stage_d/tokenizer_python_roundtrip.json`.
- **SHA-256 Locked Corpora (`/data/`):**
  - Chat Corpus (`/data/imm_v1_38_stage_d_chat_corpus/`): `train=800`, `val=120`, `test=120`, `overlap=0` (`chat_corpus_manifest_sha256.json`).
  - Code Corpus (`/data/imm_v1_38_stage_d_code_corpus/`): `train=395`, `val=98`, `test=582`, `code_p3_long_eval=24`, `pytrace_tokenlm_eval=32`, 100% sandbox-verified, `overlap=0` (`code_corpus_manifest_sha256.json`).
- **Stage D Package (`python/imm_v1_38_stage_d/`):**
  - `session_persistence.py`: bit-exact `save_session` / `load_session` across all 3 arms (`IMM-PureLM`, `GatedDeltaNet-Fair-LM`, `CausalTF-RoPE-Fair-LM`), `XXL_30M` `111,272 B` O(1) recurrent state + `t % 64` phase counter, `wipe_l0_state`, and `1/m_ff` `muP` fix on `l0_rot.ff2.weight`.
  - `code_sandbox.py`: isolated subprocess sandbox (`timeout=2.0s`, `RLIMIT_AS/CPU/FSIZE=0`, AST + `sys.addaudithook`).
  - `phase_d0_equalizer.py`, `phase_d1_kinematics.py`, `phase_d2_d3_d4_chat.py`, `phase_d5_code.py`, `run_stage_d_suite.py`, `python/verify_v1_38_stage_d_suite.py`.
- **CPU Smoke & Verification Results (`CUDA_VISIBLE_DEVICES=""`):**
  - `python -m imm_v1_38_stage_d.run_stage_d_suite --smoke`: `PASS=True`, `wall_s=77.42s` (`< 90.0s`), `resume_loss_diff=0.0` (verified across real child `SIGKILL` preemption), phases `D0..D5` completed.
  - `python python/verify_v1_38_stage_d_suite.py`: `PASS=True`, `failures=0` (`public/data/v1_38_stage_d/verification_report.json`):
    - `IMM-PureLM`: `reload_logit_diff=0.0`, `generate_parity_diff=4.17e-7`, `future_turn_peek=0.0`, `o1_byte_diff=0`, `XXL_30M=111,272 B`.
    - `GatedDeltaNet-Fair-LM`: `reload_logit_diff=0.0`, `generate_parity_diff=9.54e-7`, `future_turn_peek=0.0`, `o1_byte_diff=0`.
    - `CausalTF-RoPE-Fair-LM`: `reload_logit_diff=0.0`, `generate_parity_diff=9.54e-7`, `future_turn_peek=0.0`.
    - Zero AST scaffold violations, zero corpus split overlap, lossless Python tokenizer round-trip, sandbox escape blocks verified.

## Gate V1 Adversarial Audit Receipt
- **GATE_V1_VERDICT:** `REJECT_NEEDS_FIXES`
- **Signed By:** `Gemini 4 Pro` (`verifier_rank: 3 > builder_rank: 1 [Gemini 4 Flash]`)
- **Timestamp (UTC):** `2026-12-15T02:24:30Z`
- **Artifacts:** `VERIFY_V1_38_STAGE_D_GATE_V1.md`, `public/data/v1_38_stage_d/verify_v1_38_stage_d_gate_v1.json`
- **Blocking Defects:**
  1. `python/imm_v1_38_stage_d/code_sandbox.py`: arbitrary OS command & filesystem escape via `import posix; posix.posix_spawn(...)`, `posix.symlink`, `posix.mkfifo`, `sqlite3.connect` (`passed=True, security_blocked=False`), plus unblocked `_ctypes`/`_posixsubprocess`, `getattr(..., '__subclasses__')`, and host file reads (`open('/etc/passwd', 'r')`).
  2. `src/linux_aide/gpu_queue_dashboard.py` (`_synthesize_stage_c` L692-713): `TypeError: unsupported format string passed to NoneType.__format__` crash when `imm_list >= 3` and only one baseline arm (`GatedDeltaNet` vs `CausalTF`) has completed jobs.
- **Non-Blocking Findings:** DOM `onclick` quote-breakout XSS in `ui/web/gpu_dashboard.html` L362; `--enqueue --db` mutating tracked `public/data/v1_38_precursor/gpu_queue_status.json`; `ckpt_latest -> ckpt_prev` ordering gap in `phase_d2_d3_d4_chat.py`.
- **Verified Passing:** `linux-aide` pytest (`6/6`), `imm_gpu_queue` pytest (`10/10`), live read-only Stage-C ingestion (`0` CUDA bytes, `60.0%` count vs `2.71%` FLOPs), HMAC/role separation, `verify_v1_38_stage_d_suite.py` (`PASS=True`), fresh CPU smoke (`76.39s < 90s`, `SIGKILL resume_loss_diff=0.0`), `1/m_ff` muP LR, `111,272 B` XXL O(1), boundary `.generate()` parity (`<= 1e-5`), `0` split overlap.

## Gate V1 Root-Cause Remediation Receipt
- **Signed By:** `Gemini 4 Flash`
- **Timestamp (UTC):** `2026-12-15T02:31:00Z`
- **Execution Mode:** 100% CPU-ONLY (`CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4 nice -n 10`), zero GPU VRAM allocated, `imm-v138-multiday.service` untouched.
- **Fixes Applied:**
  1. **Blocker 1 (`python/imm_v1_38_stage_d/code_sandbox.py` + `python/verify_v1_38_stage_d_suite.py`):** Implemented 5-layer sandbox defense-in-depth: strict pure-compute AST stdlib allowlist (`math`, `cmath`, `collections`, `itertools`, `functools`, `heapq`, `bisect`, `typing`, `dataclasses`, `re`, `string`, `json`, `copy`, `operator`, `fractions`, `decimal`, `statistics`, `enum`, `abc`, `array`, `random`, `datetime`, `numbers`) + dunder/builtin call & string literal gate; restricted `__builtins__` with `_safe_import`/`_safe_getattr`/`_safe_hasattr`; pre-armed `sys.addaudithook` blocking `os.*`, `posix.*`, `subprocess.*`, `socket.*`, `urllib.*`, `http.*`, `ftplib.*`, `smtplib.*`, `open`, `sqlite3.*`, `ctypes.*`, `cffi.*`, `shutil.*`, `tempfile.*`, `pathlib.*`, `mmap.*`, `fcntl.*`, `pty.*`, `signal.*`, `gc.*`, `sys._getframe`, `code.__new__`, `compile`, nested `exec`, and non-allowlisted imports; `preexec_fn` OS limits (`RLIMIT_CPU=2`, `RLIMIT_AS=384 MiB`, `RLIMIT_FSIZE=0`, `RLIMIT_NPROC=0`), `tempfile.TemporaryDirectory` cwd, `PATH=""`. Verified 15/15 red-team escapes blocked (`passed=False, security_blocked=True`) + infinite loop `timed_out=True` + `24/24` `Code-P3-Long` & `50/50` `test.jsonl` valid algorithms passing.
  2. **Blocker 2 (`src/linux_aide/gpu_queue_dashboard.py` + `tests/test_gpu_queue_dashboard.py`):** Added `_fmt_opt` and guarded `imm_ppl`, `imm_sd`, `gdn_ppl`, `ctf_ppl`, and progress metrics in `_synthesize_stage_c` so partial tiers (e.g. `>=3` IMM seeds with `0` CausalTF or `0` GatedDeltaNet) cleanly emit `IN-FLIGHT` verdicts without `TypeError: NoneType.__format__`.
  3. **Polish 1 (`ui/web/gpu_dashboard.html`):** Replaced inline `onclick="cancelJob(...)"` with `data-job-id` + `.btn-cancel-job` delegated click listener on `#jobsTableBody`.
  4. **Polish 2 (`tools/imm_gpu_queue.py`, `python/imm_v1_38_stage_d/run_stage_d_suite.py`, `tools/test_imm_gpu_queue.py`):** Scoped default `--status-json` to `db_path.parent / "gpu_queue_status.json"` for non-production DBs, added `--tier M_1M` and absolute `PYTHONPATH` to `D2_chat_sft_pilot_m1m`, and restored `public/data/v1_38_precursor/gpu_queue_status.json` via `git checkout`.
  5. **Polish 3 (`python/imm_v1_38_stage_d/phase_d2_d3_d4_chat.py`):** Added `_rotate_and_save_checkpoint` (`ckpt_tmp.pt` + `fsync` -> hard-link/atomic `ckpt_prev_tmp.pt` -> `ckpt_prev.pt` -> `os.replace(ckpt_tmp.pt, ckpt_latest.pt)`) plus `ckpt_prev.pt` resume fallback.
- **Re-Verification Results (after final edits):**
  - `pytest -q tests/test_gpu_queue_dashboard.py` (`linux-aide` worktree): `8 passed in 3.88s`.
  - `pytest -q tools/test_imm_gpu_queue.py` (CPA Stage-D worktree): `11 passed in 3.88s`.
  - `python -m imm_v1_38_stage_d.run_stage_d_suite --smoke`: `STAGE_D_SMOKE PASS=True wall_s=77.21 resume_loss_diff=0.000000e+00`.
  - `python python/verify_v1_38_stage_d_suite.py`: `STAGE_D_VERIFY PASS=True failures=0` (15/15 red-team probes blocked, `Code-P3-Long` `24/24`, `test.jsonl` sample `50/50`, `ckpt_prev=1 -> ckpt_latest=2`, clean `git status` for `gpu_queue_status.json`).

## Gate V2 Root-Cause Remediation Receipt
- **Signed By:** `Gemini 4 Flash`
- **Timestamp (UTC):** `2026-12-15T02:46:30Z`
- **Execution Mode:** 100% CPU-ONLY (`CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4 nice -n 10`).
- **Fixes Applied:**
  1. **`BLK-QUEUE-01` (`tools/imm_gpu_queue.py`, `tools/test_imm_gpu_queue.py`):** `register_experiment()` now checks existing `IMMUTABLE_CONFIRMATORY` rows and raises `ImmutableExperimentError` on downgrade attempts (plus SQL `CASE` guard and CLI non-zero exit).
  2. **`BLK-SANDBOX-01` (`python/imm_v1_38_stage_d/code_sandbox.py`):** Blocked all `gi_frame`/`cr_frame`/`ag_frame`/`tb_frame`/`f_back`/`f_locals`/`f_globals`/`f_builtins`/`f_code`/`co_*`/`func_*` introspection attributes in AST (attributes + string literals) and `_safe_getattr`/`_safe_hasattr`; moved `nonce` into a dedicated `os.pipe()` read only after isolated execution completes; redirected fd 1/2 to `/dev/null` after `dup(1)`; scrubbed privileged module refs from harness globals before untrusted exec.
  3. **`BLK-SANDBOX-02` (`python/imm_v1_38_stage_d/code_sandbox.py`):** Blocked `methodcaller` alongside `attrgetter` in AST, `operator` proxy, and `_safe_import`; permitted `compile`/`exec`/`sys._getframe` audit events exclusively for `dataclasses._create_fn` (`<string>`) and `collections.namedtuple` while blocking untrusted `compile`/`exec`/`sys._getframe`.
  4. **`WARN-DASH-01` (`src/linux_aide/gpu_queue_dashboard.py`, `tests/test_gpu_queue_dashboard.py`):** `_synthesize_stage_c` requires `>= 3` seeds per baseline arm (`imm_list`, `gdn_list`, `ctf_list`) before issuing `GOOD`/`MIXED`/`BAD`.
- **Re-Verification Results (after final edits):**
  - `pytest -q tests/test_gpu_queue_dashboard.py`: `8 passed in 3.94s`.
  - `pytest -q tools/test_imm_gpu_queue.py`: `11 passed in 3.98s` (including `IMMUTABLE_CONFIRMATORY` downgrade rejection).
  - `python python/verify_v1_38_stage_d_suite.py`: `STAGE_D_VERIFY PASS=True failures=0` (`@dataclass` + `namedtuple` pass, 21/21 red-team + timeout probes blocked including `gi_frame`/`cr_frame`/`ag_frame`/`tb_frame`/`methodcaller`/stdout-spoof).

## Gate V1 Delta Re-Verification Receipt
- **GATE_V1_VERDICT:** `REJECT_NEEDS_FIXES`
- **Signed By:** `Gemini 4 Pro` (`verifier_rank: 3 > builder_rank: 1 [Gemini 4 Flash]`)
- **Timestamp (UTC):** `2026-12-15T02:33:30Z`
- **Verified Fixed:** `gpu_queue_dashboard.py` `_fmt_opt` partial-baseline guards (`8/8` pytest), `gpu_dashboard.html` `data-job-id` XSS fix, `imm_gpu_queue.py`/`run_stage_d_suite.py` custom `--db` status isolation (`11/11` pytest), `phase_d2_d3_d4_chat.py` `_rotate_and_save_checkpoint`, `verify_v1_38_stage_d_suite.py` (`PASS=True`), and all prior OS/filesystem sandbox escape vectors (`posix_spawn`, `symlink`, `mkfifo`, `sqlite3`, `_ctypes`, `_posixsubprocess`, `socket`, `open('/etc/passwd')`, `getattr(...,'__subclasses__')`).
- **Remaining Blocker (`code_sandbox.py`):** Candidate code can spoof `passed=True` against `assert False` via `print('{"passed": true, ...}', flush=True); raise KeyboardInterrupt()` (zero imports; `BaseException`/`KeyboardInterrupt`/`GeneratorExit` exposed & uncaught) or via `operator.attrgetter` -> `random.randint.__globals__['_os']._exit(0)` (also exposes `object.__subclasses__()`). Needs per-run secret `nonce` + stdout isolation, `except BaseException:`, and wrapped `operator.attrgetter`.

## Gate V1 Final Approval Receipt
- **GATE_V1_VERDICT:** `APPROVED_CLEAN`
- **Signed By:** `Gemini 4 Pro` (`verifier_rank: 3 > builder_rank: 1 [Gemini 4 Flash]`)
- **Timestamp (UTC):** `2026-12-15T02:36:30Z`
- **Final Delta Verification:**
  - `python/imm_v1_38_stage_d/code_sandbox.py` 5-layer defense + `secrets.token_hex(16)` `nonce` + `StringIO` stdout/stderr isolation + `except BaseException:` + `attrgetter`/safe module proxies: 15/15 red-team escape & verdict-spoof attacks blocked (`passed=False`), 45/45 sampled `code_corpus` tasks pass cleanly.
  - `pytest -q tests/test_gpu_queue_dashboard.py`: `8 passed in 3.94s`.
  - `pytest -q tools/test_imm_gpu_queue.py`: `11 passed in 3.84s`.
  - `python python/verify_v1_38_stage_d_suite.py`: `STAGE_D_VERIFY PASS=True failures=0`.
  - All Track 1 & Track 2 invariants approved clean (`0` blockers remaining).

---
### Gate V2 Clean-Room Blinded Adversarial Receipt (`2026-12-15T02:44:00Z`)
- **Verifier Model:** `Gemini 4 Pro` (`verifier_rank = 3 > builder_rank = 1 [Gemini 4 Flash]`)
- **GATE_V2_VERDICT:** `REJECT_NEEDS_FIXES` (`3` blockers, `2` warnings)
- **Blockers:**
  1. `BLK-SANDBOX-01` (CRITICAL): `code_sandbox.py` allows `gi_frame`/`cr_frame`/`ag_frame` + `f_back`/`f_locals`/`f_globals` escape, leaking `nonce` + `result_stream` and spoofing `passed=True` via `_os_mod._exit(0)` on `assert False`.
  2. `BLK-SANDBOX-02` (HIGH): `code_sandbox.py` leaves `operator.methodcaller` unblocked (dunder introspection bypass) while breaking allowlisted `@dataclasses.dataclass` and `collections.namedtuple` (`audit event=compile`).
  3. `BLK-QUEUE-01` (HIGH): `tools/imm_gpu_queue.py` `register_experiment()` (`ON CONFLICT DO UPDATE SET mode=excluded.mode`) allows unauthenticated downgrade of `IMMUTABLE_CONFIRMATORY` -> `ADAPTIVE_WAVE`.
- **Artifacts:** `VERIFY_V1_38_STAGE_D_GATE_V2_BLINDED.md`, `public/data/v1_38_stage_d/verify_v1_38_stage_d_gate_v2_blinded.json`

---
### Gate V2 Delta Re-Verification Receipt (`2026-12-15T02:49:00Z`)
- **Verifier Model:** `Gemini 4 Pro` (`verifier_rank = 3 > builder_rank = 1 [Gemini 4 Flash]`)
- **GATE_V2_VERDICT:** `APPROVED_CLEAN` (`0` blockers; `1` informational corpus warning)
- **Resolved:** `BLK-QUEUE-01` (API + SQL CASE + CLI exit 1), `BLK-SANDBOX-01` (frame attrs + post-exec `os.pipe()` nonce + fd 1/2 `/dev/null` + scrubbed globals), `BLK-SANDBOX-02` (`methodcaller` stripped + `@dataclass`/`namedtuple` functional), `WARN-DASH-01` (`>=3` seeds across all 3 arms).
- **Post-Fix Suites:** `test_gpu_queue_dashboard.py` `8/8`, `test_imm_gpu_queue.py` `11/11`, `run_stage_d_suite --smoke` `PASS=True wall_s=62.02s resume_loss_diff=0.0`, `verify_v1_38_stage_d_suite.py` `PASS=True failures=0`.
