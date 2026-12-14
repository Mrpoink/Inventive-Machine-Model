# IMM v1.38 Precursor — Wave 8 Max-Tier Independent Adversarial Verification (`STRUCT_5_9_patch1`)

- **Verdict:** `WAVE8_VERDICT=VERIFIED_CLEAN`
- **Winning Candidate:** `arch5_dft64_2rot1stat_bbarneg_par_l1_tied_p1` (`STRUCT_5_9_patch1`, `patch_attempt=1`, parent `STRUCT_5_9`)
- **Check Groups Passed:** `4/4` (`0` failures)
- **Probes Passed (`dev_seeds=[71, 72]`):** `4/4` (`P1: 2/2`, `P2: 2/2`, `P3: 2/2`, `P4: 2/2`)
- **Governance:** `public_beat_claim=False`, `is_general_model=False`, `val_only_zero_test_access=True`, `eval_seed=73` strictly untouched (`dev_seeds=[71, 72]` only)
- **Tier Dominance:** `verifier_tier_rank=3 > builder_tier_rank=2`
- **Verification JSON:** [verify_v1_38_wave8.json](file:///home/mrpoink/Projects/CPA/.worktrees/v1.38-precursor-token-lm/public/data/v1_38_precursor/verify_v1_38_wave8.json)
- **Verification Log:** `/tmp/imm_1_38_wave8_verify.log`

---

## 1. Invariants, Worktree Isolation & Holdout Audit (`PASS`)

| Check | Result | Observed Evidence |
| --- | --- | --- |
| Invariants SHA-256 | **PASS** | `fbdbbac011afcb73aa9b1820e3360962ba4a87d6873c1f4de005ec77f6081430` exact match across `IMMUTABLE_PRECURSOR_INVARIANTS.json`, `.sha256`, and all Wave 8 reports |
| `v1.36` `gates.json` | **PASS** | Non-empty numeric config (`213` finite numeric entries) |
| Worktree & Baseline Isolation | **PASS** | `0` tracked modifications (`git diff --name-only` empty); `0` `v1.38` touches across `3` `.worktrees/v1.37*` worktrees, `origin/main`, or `.py`/`tools/` |
| `eval_seed=73` Holdout | **PASS** | Scanned `24` JSONs in `public/data/v1_38_precursor/`, `120` `/tmp/imm_1_38*.json` files, and `121` rows in `/tmp/imm_lab_queue/queue.db` (all `DONE`, `exit_code=0`, `--allow-eval-seed` absent); only `seeds=[71, 72]` executed |

---

## 2. AST Purity, Pure-IMM Rules, Tree Limits & Signatures (`PASS`)

| Check | Result | Observed Evidence |
| --- | --- | --- |
| Banned AST Calls (`models_1_38.py`) | **PASS** | `0` violations across `clamp*`, `min`, `max`, `round`, `floor`, `ceil`, `trunc`, `masked_fill*`, `logdet`, `slogdet`, `detach*`, `argmax` (both attribute and builtin AST nodes checked); `v1.36` & `v1.38` AST checks both pass (`0` violations) |
| External / Grafted Backbones | **PASS** | `0` external pretrained or grafted backbones (`0` imports/calls from `transformers`, `timm`, `huggingface_hub`, `from_pretrained`, etc.) |
| Zero $O(T)$ KV Caches | **PASS** | `Arch5Dft642rot1statBbarnegParL1TiedP1LM` uses only $O(1)$ `CausalMSConvRing6Stem` (`[B, 64, 6]`), `RotaryMonoidAssociativeLayer` (`[B, H_r, D_k, D_v]`), and `IMMDualSpeedTokenLayerV138` (`2,004 B`/head SPD8 state); `o1_byte_diff=0` (`16` vs `4096`) |
| Determinism & `ddof=1` | **PASS** | `allow_tf32=False` (`matmul` & `cudnn`), `CUBLAS_WORKSPACE_CONFIG=:4096:8`, `TRITON_DEFAULT_FP_FUSION=1`, `PYTHONHASHSEED=0`, `std(ddof=1)` verified in `telemetry_1_38.py` and live runtime |
| Tree Limits | **PASS** | `5/5` evaluated architectures (`max_arch=5`), `10/10` `ARCH_5` base structs (`max_struct_per_arch=10`), `patch_attempts=1 <= 1`, `stop_on_first_all_pass_triggered=True` (`STRUCT_5_10_patch1` skipped) |
| Model Signatures | **PASS** | `0` hits of `r"\bWorker\s*[#A-Z0-9]\b"` across `34` `.json`/`.md`/`.py` artifacts; exact builder (`Gemini 4 Hydrogen High (gemini-4-hydrogen-tiered-high)`) and verifier (`Gemini 4 Hydrogen XHigh (gemini-4-hydrogen-tiered-xhigh)`) IDs |

---

## 3. Probe `P1..P4` (`2/2` on `[71, 72]`) Recomputation (`PASS`)

All `ddof=1` means/SDs and gate booleans recomputed from `wave8_struct_5_9_patch1_results.json` match `per_seed`, `/tmp/imm_1_38_wave8p1_s59_*.json` (1:1 provenance), and `diagnosis_solution_tree.json` to `0.0` / `<= 1e-12`:

| Probe | Seeds | Observed (`mean ± std_ddof1` or worst) | Threshold | Status |
| --- | --- | --- | --- | --- |
| **P1** (Lag & Seam) | `2/2` | `acc=1.0000 ± 0.0000`, `min_lag=1.0000 ± 0.0000` (all lags `1..24 = 1.0000`), `seam=0.8777 ± 0.0310` (`[0.8996, 0.8558]`) | `every lag >= 0.85`, `seam <= 1.10` | **PASS** |
| **P2** (Causality & $O(1)$) | `2/2` | `peek=0.0`, `gvp=4.567e-06` (`[4.567e-06, 4.172e-06]`), `o1=32,426 B` (`diff=0`), `repeat_diff=0.0`, `decode=783.3 ± 105.7 tok/s` | `peek==0.0`, `gvp<=1e-5`, `o1_diff==0`, `repeat==0.0` | **PASS** |
| **P3** (8-Turn Stateful Gen) | `2/2` | `EM=0.6925 ± 0.0813` (`[0.750, 0.635]`), `memless=0.0`, `gain=+69.25 ± 8.13 pp`, `eos=1.0000`, `a_diff_L1=+0.2446 ± 0.0674` (`[+0.1969, +0.2923]`), `dead=0.0`, `err_unw=0.0` (`[0.0, 0.0]`) | `EM>=0.45`, `gain>=+20pp`, `eos>=0.95`, `a_diff_L1>=0.15`, `dead<=0.125`, `err_unw<=0.25` | **PASS** |
| **P4** (PG-19 Scaling) | `2/2` | `XS_125k=23.336 ± 0.287` (`[23.539, 23.133]`) -> `S_250k=21.121 ± 0.189` (`[20.988, 21.255]`) < `GDN=23.100 ± 0.295` & < `TF-RoPE=31.517 ± 0.970`, `rep_4gram=0.0333 ± 0.0118`, `0` NaN/Inf | `S < XS`, `< GDN/TF-RoPE`, `rep_4gram<=0.25`, `0` NaN/Inf | **PASS** |

---

## 4. Live Parity, Wiring Hooks, `BayesCal-Dir` & Causality Check (`PASS`)

Executed on `cuda:0` (`NVIDIA GeForce RTX 5070`) and `cpu`:

- **Live `BayesCal-Dir` Negative-Logit Monotonicity Probe:** **PASS** (`|c2| < |c1| < |c0|` strictly holds under increasing `dir_var`).
- **Official `run_p2_seed` Bit-Exact Reproduction (`S_250k`, `dev_seeds=[71, 72]`):**
  - `seed=71`: `gvp=4.567206e-06 <= 1e-5`, `o1_state_bytes=32,426`, `o1_byte_diff=0`, `peek=0.0`, `repeat_diff=0.0` (bit-exact match).
  - `seed=72`: `gvp=4.172325e-06 <= 1e-5`, `o1_state_bytes=32,426`, `o1_byte_diff=0`, `peek=0.0`, `repeat_diff=0.0` (bit-exact match).
- **`XS_125k` (`124,964` non-emb, band `[121,250, 128,750]`):** `0` unused params, `pad_grad_norm=7.580e-04`, `o1_state_bytes=12,885 B` (`o1_byte_diff=0`), `future_token_peek=0.0`, `gvp_gpu=[5.960e-06, 3.576e-06]` (`seeds=[71, 72]`), `gvp_cpu=7.644e-06`, `repeat_diff=0.0`, `cuda_vs_eager=1.371e-06`, `stem_vs_step=1.490e-08`, `l0_chunk16_vs_step=3.651e-07`, `register_forward_pre_hook` + `torch.equal` parallel wiring (`L0_in == stem_out`, `L1_in == stem_out`) **PASS** in `train` and `eval`.
- **`S_250k` (`250,054` non-emb, band `[242,500, 257,500]`):** `0` unused params, `pad_grad_norm=8.620e-04`, `o1_state_bytes=32,426 B` (`o1_byte_diff=0`), `future_token_peek=0.0`, `gvp_gpu=[4.567e-06, 4.172e-06]` (`seeds=[71, 72]`), `gvp_cpu=4.649e-06`, `repeat_diff=0.0`, `cuda_vs_eager=1.311e-06`, `stem_vs_step=1.490e-08`, `l0_chunk16_vs_step=5.662e-07`, `register_forward_pre_hook` + `torch.equal` parallel wiring **PASS** in `train` and `eval`.
- *Adversarial FP32 Stress Note:* In an auxiliary 10-seed (`20`-trial) stress sweep with arbitrary non-dev prompts (`p_len=11`, 75 tokens), `L1_cab`'s inherited `v1.36` `persistent_cabinet_v136_cuda` FP32 accumulation hit `1/20` (`1.043e-5`, and `1.287e-5` on synthetic seed `71+990`) vs `0/20` on CPU (`max=6.557e-6`, `3.397e-6` on identical `71+990` weights/prompt), while `L0_rot` chunk-16 vs step-1 stayed `<= 6.85e-7` and `stem` stayed `1.49e-8`, confirming pure `v1.36` CUDA FP32 reduction order variance with zero causality or recurrence defect.

---

## Model Signatures

- **Wave 8 & 1-Shot Patch Builder / Precursor Runner:** `Gemini 4 Hydrogen High (gemini-4-hydrogen-tiered-high)` (`builder_tier_rank = 2`)
- **Wave 8 Max-Tier Independent Verifier:** `Gemini 4 Hydrogen XHigh (gemini-4-hydrogen-tiered-xhigh)` (`verifier_tier_rank = 3`)
