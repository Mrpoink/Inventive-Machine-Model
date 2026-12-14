# IMM v1.38 Stage B — `Gate V1` Final Adversarial Re-Audit (`APPROVED_CLEAN`)

- **Verdict:** `LAUNCH_VERDICT=APPROVED_CLEAN` (re-audited after `PAD_ID` `.generate()` masking, FP64 `RotaryMonoidAssociativeLayer` WY/step-1 scan, 8-step `--smoke`, and `20/20` `frozen_code_sha256.json` lock at `2026-12-14T22:17:56Z`)
- **Audit JSON:** [verify_v1_38_gate_v1.json](file:///home/mrpoink/Projects/CPA/.worktrees/v1.38-precursor-token-lm/public/data/v1_38_precursor/verify_v1_38_gate_v1.json)
- **Logs:** `/tmp/imm_1_38_gate_v1_static.log`, `/tmp/imm_1_38_gate_v1_live.log`
- **Read-Only Compliance:** `0` edits to any of the `20` files in `frozen_code_sha256.json`, `IMMUTABLE_PRECURSOR_INVARIANTS.json`, `gated_deltanet_autograd_cuda.py`, `origin/main`, or `.worktrees/v1.37*`.

---

## 1. Static, SHA-256, Baseline, Calibration & AST Audit (`8/8` PASS)

| Check | Result | Observed Value |
| --- | --- | --- |
| `IMMUTABLE_PRECURSOR_INVARIANTS.json` | **PASS** | `fbdbbac011afcb73aa9b1820e3360962ba4a87d6873c1f4de005ec77f6081430` |
| `frozen_code_sha256.json` (`20/20`) | **PASS** | `20/20` MATCH exact bytes & SHA-256 (`2026-12-14T22:17:56Z`), incl. `models_1_38.py` (`fe72aa65...`), `run_multiday_pure_lm_campaign.py` (`17ad5e08...`), `gated_deltanet_v138_cuda.py` (`963c9bd8...`) |
| `gated_deltanet_autograd_cuda.py` Isolation | **PASS** | Exact match vs `public/data/v1_36_dualspeed_2004b_scaling/baseline_sha256_manifest.json` (`35,630 B`, `abb919da704262c88f3a410cf4a0ca25496fecf6b0266215e854c84ae9e70bea`) |
| PG-19 Corpus (`/data/imm_v1_38_pg19_corpus/`) | **PASS** | `train=260,340,995`, `val=10,903,791`, `test=25,242,039`, `overlap=0`, `3/3` memmap & `.bin` SHA-256 MATCH |
| `multiday_schedule_calibration.json` & 5 Tiers | **PASS** | `est_hours=65.44h` (`65.4350h` exact recompute in `[48.0, 84.0]`, `c_chinchilla=2.0`), `xxl_vram=951.2 MiB` (`< 10.5 GiB`), `S_250k..XXL_30M` `±3%` & IMM `O(1)` verified |
| `wave8_struct_5_9_patch1_results.json` & `eval_seed73` | **PASS** | `P1/P2/P4 = 2/2`; `P3 EM=0.9975` (`399/400`), `a_diff=[+0.1646, +0.2593]`, `dead=0.0`, `n_errors=[1, 0]` (`s71` `err_unw=1.0` = `1/1` single-error denominator artifact); `eval73` `P1/P2/P4=PASS` (`P3 EM=1.000`, `err_unw=0.0`) |
| AST, `PAD_ID` Masking, FP64 WY & Safety Guards | **PASS** | `0` AST violations (`8` `.py` files), `allow_tf32=False`, `ddof=1`, `v_next = next_tok != PAD_ID` in CausalTF & GDN `.generate()`, FP64 WY scan with FP32 `s_next` cast, explicit `isfinite` guards, same-GPU pinning, non-defaulted repeat checks, `0` placeholder regex hits (`37` `.md`/`.json` + `8` `.py`), `0` git diffs, `0` `v1.37*` leaks |

---

## 2. Live `PAD_ID` + `IMM` Parity, `cuda:1` GDN, `--smoke` & `SIGKILL` Tests (`6/6` PASS)

- **`--help` (`TEST 0`):** `rc=0`, CLI flags verified.
- **Fresh Subprocess `cuda:1` GDN Test WITHOUT `set_device(1)` (`TEST 0A`):** **`GDN_CUDA1_NO_SET_DEVICE_PASS`** (`fwd_eager_diff=1.907e-06`, `current_device=0`).
- **Live `IMM` `XL_10M`/`XXL_30M` + `PAD_ID` `.generate()` Parity (`TEST 0B`, `cuda:0`):**
  - **`IMM-PureLM`:** `XL_10M = 1.401e-06 <= 1e-5`, `XXL_30M = 2.060e-06 <= 1e-5`; `std_max = 2.060e-06`, `pad_max = 1.192e-06` (`64` `PAD_ID`s emitted, `tok_mismatch = 0`).
  - **`GatedDeltaNet-Fair-LM`:** `std_max = 4.530e-06 <= 1e-5`, `pad_max = 0.000e+00 <= 1e-5` (`64` `PAD_ID`s emitted, `tok_mismatch = 0`).
  - **`CausalTF-RoPE-Fair-LM`:** `std_max = 3.815e-06 <= 1e-5`, `pad_max = 0.000e+00 <= 1e-5` (`64` `PAD_ID`s emitted, `tok_mismatch = 0`).
- **`--smoke --out-dir /tmp/imm_1_38_smoke_v1` (`TEST 1`, `8` steps):** `exit=0` in **`83.47s`** internal (`86.62s` subprocess `<= 90s`), `7/7` jobs, `disk=63.0 MiB`, flushed timestamped `supervisor.log` (`3` lines), `supervisor_status.json` (`phase="done"`), `28` `S2/S3` blocks, `4/4` CSVs (`0` `/home/` leaks), **`18/18` rows** `7/7` `grad_rms_* > 0.0` (`grad_rms_lie_monoid` `[1.771e-04, 2.410e-04]`, `grad_rms_kv_wk` `[3.628e-05, 8.739e-05]`), **`resume_loss_diff=0.0`**, **`repeat_loss_diff=0.0`**, `repeat_ppl_diff=0.0`, `verify_v1_38_multiday_campaign.py` `rc=0` (`VERIFY PASS=True jobs=7 failures=0`).
- **External `SIGKILL` (`kill -9`) Test (`TEST 2`, `/tmp/imm_1_38_smoke_sigkill`):** Killed supervisor `pid=1480408` mid-run (active child `pid=1480800`, atomic `ckpt_latest.pt` `step=2, tokens_done=16384`) -> **`0` child survivors** after `0.5s` (`PR_SET_PDEATHSIG`), resumed `--smoke` -> `exit=0` in **`83.07s`** internal (`86.03s` subprocess `<= 90s`), **`resume_loss_diff=0.0`**, **`repeat_loss_diff=0.0`**, `repeat_ppl_diff=0.0`, `verify_v1_38_multiday_campaign.py` `rc=0`.
- **Direct `--worker --resume` after `SIGKILL` (`TEST 3`):** `exit=0`, **`resume_loss_diff=0.0`**.
- **Cleanup:** Removed all `/tmp/imm_1_38_smoke_*` directories and verified `public/data/v1_38_precursor/` remained unpolluted.

---

## Model Signatures
- Stage B `Gate V2` Round 3 Fix Builder: `Gemini 4 Hydrogen High (gemini-4-hydrogen-tiered-high)`
- `Gate V1` Adversarial Gatekeeper: `Gemini 4 Hydrogen XHigh (gemini-4-hydrogen-tiered-xhigh)`
