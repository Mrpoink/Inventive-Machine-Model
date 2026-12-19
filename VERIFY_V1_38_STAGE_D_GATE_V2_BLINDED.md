# IMM v1.38 Stage D & Zero-CUDA Dashboard — Clean-Room Blinded Gate V2 Report

- **GATE_V2_VERDICT:** `APPROVED_CLEAN`
- **Verifier Model:** `Gemini 4 Pro` (`verifier_rank = 3`)
- **Builder Model:** `Gemini 4 Flash` (`builder_rank = 1`)
- **Timestamp (UTC):** `2026-12-15T02:49:00Z`
- **Blockers:** `0` (`3` initial blockers + `1` dashboard warning fixed and re-verified clean)
- **Informational Warnings:** `1` (upstream MBPP near-duplicate `mbpp_train_928`/`mbpp_test_427`, `0` exact AST/prompt/test overlap)

## Delta Re-Verification of Fixed Blockers & Warnings

1. **`[BLK-QUEUE-01]` Fixed & Verified (`tools/imm_gpu_queue.py`):**
   - `register_experiment()` rejects `IMMUTABLE_CONFIRMATORY -> ADAPTIVE_WAVE` downgrades with `ImmutableExperimentError`, backed by SQL `ON CONFLICT ... CASE WHEN experiments.mode = 'IMMUTABLE_CONFIRMATORY' THEN 'IMMUTABLE_CONFIRMATORY'` and CLI exit code `1`. Same-mode idempotent re-registration continues to work.
2. **`[BLK-SANDBOX-01]` Fixed & Verified (`python/imm_v1_38_stage_d/code_sandbox.py`):**
   - `gi_frame`, `cr_frame`, `ag_frame`, `tb_frame`, `f_back`, `f_locals`, `f_globals`, `f_builtins`, `co_*`, `func_*` are blocked in Layer 1 AST and `_safe_getattr`/`_safe_hasattr`.
   - `nonce` is transferred via post-exec `os.pipe()`, fds `1` and `2` are redirected to `/dev/null`, and privileged harness globals (`_os_mod`, `_posix_mod`, `_subprocess_mod`, `_io_mod`, `sys`, etc.) are scrubbed before execution. Frame-escape and stdout-spoof payloads all returned `passed=False`.
3. **`[BLK-SANDBOX-02]` Fixed & Verified (`python/imm_v1_38_stage_d/code_sandbox.py`):**
   - `operator.attrgetter` and `operator.methodcaller` are blocked in AST (`import`, `from`, `Call`, `Attribute`, string literals) and stripped from the safe `operator` module (`getattr(operator, "method"+"caller")` raises `AttributeError`, `passed=False`).
   - `@dataclasses.dataclass` and `collections.namedtuple` both pass functionally while `make_dataclass` / `namedtuple` injection payloads fail safely (`passed=False`).
4. **`[WARN-DASH-01]` Fixed & Verified (`linux-aide/src/linux_aide/gpu_queue_dashboard.py`):**
   - `_synthesize_stage_c` enforces `len(imm_list) >= 3 and len(gdn_list) >= 3 and len(ctf_list) >= 3`; `3 IMM + 1 GDN + 1 CausalTF` returns `IN-FLIGHT`, and `3/3/3` returns `MIXED`.

## Full Suite & Safety Confirmation

- `linux-aide` `tests/test_gpu_queue_dashboard.py`: `8/8` passed (`3.75s`), `"torch" not in sys.modules` (API & CLI), `4/4` HTTP `403` protected-daemon checks, XSS escaping verified, `imm-v138-multiday.service` untouched (`inactive`).
- `CPA` `tools/test_imm_gpu_queue.py`: `11/11` passed (`3.883s`); worker role (`10/10`) and forged HMAC (`7/7`) attacks blocked.
- `CPA` `python/verify_v1_38_stage_d_suite.py --smoke-dir /tmp/v2_smoke_test_out_recheck`: `STAGE_D_VERIFY PASS=True failures=0`.
- `CPA` `run_stage_d_suite --smoke` (post-fix CPU-only): `STAGE_D_SMOKE PASS=True wall_s=62.02 (<90s) resume_loss_diff=0.000000e+00`.
- Frozen precursor invariants intact: `models_1_38.py` SHA `fe72aa65...`, `tokenizer_1_19.json` SHA `89b4e26d...`, `19/20` precursor hashes untouched (`tools/imm_gpu_queue.py` upgraded for Queue v2), `allow_tf32=False`, `ddof=1`, `0` AST scaffolds, `1/m_ff` `muP` fix verified, `0.0` reload logit diff, `<= 1.907e-6` cross-session `.generate()` parity, `XXL_30M == 111272` B.

## Model Signatures

- **Clean-Room Blinded Gate V2 Verifier:** `Gemini 4 Pro` (`verifier_rank = 3 > builder_rank = 1 [Gemini 4 Flash]`)
