# IMM `v1.43` `H_780M` Self-Improving Kernel, `L0 <-> L1` Recovery & Live Promoter Specification

**Date:** 2026-12-29  
**Version:** `1.43.0-h780m-self-improving`  
**Trunk Geometry:** `H_780M` `16L x 1536` (`candidate_a_16Lx1536`, `776,089,541` total params, `2.58 MiB` `O(1)` state)  
**Audit Status:** `Gemini 4 Pro` Adversarial Audit — **`PENDING`**

---

## 1. `H_780M` (`16L x 1536`) Trunk Architecture & Live `GPU 0` Verification

Receipts: `/data/imm_h780m_wsd_trunk/preflight_math_h780m.json`, `/data/imm_h780m_wsd_trunk/trunk_live_status.json`, `python/imm_v1_43_h780m/h780m_wsd_trunk.py`

### Geometry Selection (`16L x 1536` vs `22L x 1280`)
`candidate_a_16Lx1536` was selected over `candidate_b_22Lx1280` (`777.16M` params, `113,974 tok/s` roofline) because `16L x 1536` achieves higher GPU SM occupancy (`1,536` `K1` CTAs vs `1,280`, `4,608` SwiGLU CTAs vs `4,032`), `27.3%` fewer sequential layer sync barriers (`16` vs `22`), and lower `grad_ckpt_every=1` boundary VRAM (`384.0 MiB` vs `440.0 MiB`).

| Specification Field | Verified Value | Details / Invariant |
| --- | --- | --- |
| **Total / Non-Emb Params** | **`776,089,541`** / **`750,923,717`** | `emb=25,165,824`, `stem=4,741,632`, `l0=209,525,952`, `l1=536,219,328`, `head=436,805` |
| **Layer & Head Topology** | `16L` (`4` L0 + `12` L1), `d_model=1536` | `l1_indices=[1,2,3,5,6,7,9,10,11,13,14,15]`, `H_rot=12`, `H_delta=12`, `d_head=64`, `H_L1=16`, `n_booths=32`, `d_ff=9216`, `r_birth=128`, `e_ext_slots=512`, `V=16384` |
| **Backbone GEMM Alignment** | **`backbone_gemm_dims_128_aligned = true`** | `1536, 9216, 768, 128, 512, 256, 16384` all divisible by `128`; `17` small gate/head projections non-128 (`in_gate_proj(1536->48) x4`, `rho_proj(1536->16) x12`, `birth_gate_proj(1568->2) x1`) |
| **`O(1)` Live State (`B=1`)** | **`2,704,384 B` (`2.58 MiB`)** | `conv(36,864)` + `h_last(6,144)` + `h_pool(6,144)` + `ro_last(1,024)` + `4×L0(1,572,864)` + `12×L1(1,081,344)` (`+ 1.52 MiB` optional `M=512` `BoundedEExtRing`) |
| **Peak VRAM (`GPU 0` `RTX 5070`)** | **Live `8,647.24 MiB <= 9,800 MiB`** | Preflight `8,454.02 MiB` (`B=2, T=2048, ckpt=1`, `BlockwiseInt8AdamW` `1,503.4 MiB`, `FusedChunkedLinearCE T_tile=512` `32.0 MiB`) |
| **Live Telemetry (`2026-12-29T00:19:18Z`)** | **`running` · Step `150` (`614,400` tok)** | `1,122.72 tok/s`, `epochs=0.000877 <= 1.0`, `loss=7.65367` (`ce=7.65272`, `mdl=0.000947`), `Gen-K0`/`Gen-M0`, `119.24 GiB` free (`>= 20 GiB` guard) |

### `SinglePassWSDStreamer`, Milestones & Hot-Swappable Hooks
- **`SinglePassWSDStreamer`:** Zero-wait Step-0 streaming over verified local corpora plus an optional background CPU HuggingFace shard prefetcher enforcing SHA-256 deduplication, `val`/`HumanEval`/`MBPP` n-gram decontamination, `<= 6 GiB` rolling shard cache, exact cursor persistence, and **`epochs <= 1.0`**.
- **Atomic Milestones & Live Hooks:** `2,000`-step linear warmup into perpetual `WSD` plateau, writing atomic `100M`-token BF16 milestone checkpoints + rolling `BlockwiseInt8AdamW` state (`next_milestone_tokens = 100,000,000`), with `set_active_kernel_gen` (`Loop K`) and zero-init `W_rec_out=0` warm-graft (`Loop M`) hooks.

---

## 2. Disciplined Self-Improvement Governance (`ast_zero_crutch_v143.py`)

Every candidate kernel (`Loop K`) or memory-recovery architecture (`Loop M`) passes three machine-enforced gates in `python/imm_v1_43_h780m/ast_zero_crutch_v143.py` before any GPU allocation:

1. **`AST-Diff` Anti-Scalar-Tweak Gate (`verify_structural_ast_diff`):** Hardened normalization strips docstrings on both `FunctionDef` and `AsyncFunctionDef`, strips `Pass` and dead `Expr(Constant)` statements from all block bodies, strips dead unused scalar assignments (`_dummy = 1`), folds constant `BoolOp` wrappers (`True and X` / `False or X`), alpha-normalizes local variables/arguments to `__VAR_0__`, `__VAR_1__`, ..., and replaces numeric/boolean constants — rejecting scalar/cosmetic nudges while passing `K0->K1..K3` and `M0->M1..M4`.
2. **Machine-Checked Preflight (`validate_preflight_math_v143`):** Enforces strict `math.isfinite` on every numeric field (`hbm_bytes_per_token`, `flops_per_token`, `arithmetic_intensity_flops_per_byte`, all numeric entries in `vram_budget_mib`, `cta_count`, `jacobian_spectral_norm_max`, `pd_cholesky_floor`) so `NaN`/`Inf` always fails, alongside CTA occupancy vs `48`-SM `RTX 5070` & `28`-SM `RTX 3060`, peak VRAM `<= 9,800 MiB`, `jacobian_spectral_norm_max <= 1.0`, `pd_cholesky_floor > 0`, and non-worker `signed_by_model`.
3. **Hypothesis GPU Budget (`audit_v143_hypothesis_gpu_budget`):** Enforces **`<= 2` non-cancelled GPU runs per structural hypothesis** (`v143_K*`, `v143_M*`) audited against SQLite `queue.db`.

---

## 3. `Loop K`: Roofline Kernel Evolution (`Gen-K0..K4`)

Receipts: `/data/imm_v1_43_h780m_campaign/kernel_evolution_ledger.json`, `parity_soak_gen_k1..k4.json`, `bench_h780m_gen_k4_ckpt2.json`, `preflight_math_gen_k1..k4.json` (`python/imm_v1_43_h780m/loop_k_kernel_evolution.py`)

| Gen | Structural Mutation | HBM (`B/tok`) | Intensity (`FLOP/B`) | CTAs (`5070` / `3060` waves) | Peak VRAM (`MiB`) | Final GPU Parity / Soak / Speed Status |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| `Gen-K0` | Baseline Champion (`v1.40` high-occupancy `K2` + `FusedChunkedLinearCE T_tile=512` + `StableSqrtInt8AdamW`) | `4,459,882` | `1,383.49` | `1,024` (`21.33×` / `36.57×`) | `8,454.02` *(live `8,647.24`)* | **ACTIVE TRUNK** (`1,925 tok/s` `RTX 5070`, `1,127.8 tok/s` `RTX 3060` ref) |
| `Gen-K1` | High-Occupancy Sparse Top-2 Lazy-Clock `K2`: `(2*16, 8) = 256` CTAs, `O(8)` subblock prefix scan, `0` dormant writes | `3,304,039` | `1,430.56` | `256` (`5.33×` / `9.14×`) | `8,161.01` | **QUARANTINED (`2/2`):** Parity PASS (`1.28e-4` fwd, `2.21e-4` bwd, `0.0` drift); v2 soak `chol_faults=1` on `||v||=150` |
| `Gen-K2` | Fused `RMSNorm+QKV_Gate` megakernel + BF16 Tensor-Core `4×16` Block-WY `K1` | `2,689,639` | `1,757.35` | `256` (`5.33×` / `9.14×`) | `8,161.01` | **QUARANTINED (`2/2`):** Soak PASS (`0/1,000` faults); Parity FAIL (`7.80e-3` fwd, `8.14e-2` bwd > `1.5e-3`) |
| `Gen-K3` | `FusedTritonSwiGLU`: single-pass `RMSNorm+Gate+Up+SiLU*Up` (`T_tile=512` recompute-lite bwd) | `1,841,767` | `2,566.36` | `256` (`5.33×` / `9.14×`) | `8,023.01` | **QUARANTINED (`2/2`):** Soak PASS (`0/1,000` faults), fwd PASS (`1.46e-3`), bwd FAIL (`5.00e-2 > 1.5e-3`) |
| `Gen-K4` | `FP32`-Adjoint High-Occupancy `SwiGLU` + `K2` (exact `FP32` tile recomputation + `RMSNorm`/Cholesky VJP cross-terms, `BF16` final stores, `grad_ckpt_every=2` bench) | `1,841,767` | `2,566.36` | `256` (`5.33×` / `9.14×`) | `8,225.37` | **QUARANTINED ON SPEED (`1/2`):** **GPU Parity PASS** (`fp32`: `4.17e-6` fwd / `5.78e-6` bwd; `bf16`: `1.28e-3` fwd / **`5.78e-6` bwd**, `8,650×` better than `K3`) & **Soak PASS (`0/1,000` faults, `0.0` drift)**; `H_780M` `RTX 3060` speed `692.42 tok/s` (`ckpt=2`, `8,225.37 MiB`) vs `Gen-K0` `1,127.79 tok/s` (**`-38.60% < +5.0%`** -> NOT promoted) |

- **`StableSqrtInt8AdamW` Trunk Stability Breakthrough & Exact `o1_state_bytes` (`4.10 MiB`):**
  - Diagnosed `v1`/`v2` step-`6,100` blowup (`emb.weight max = 1,321.12`) to linear `uint8` quantization of quadratic $v = g^2$ in legacy `BlockwiseInt8AdamW` (a `25×` intra-block gradient ratio yields $625\times > 255$, rounding $v_q \to 0$ while $m_q \ne 0$). Replaced with `StableSqrtInt8AdamW` (quantizing linear $s = \sqrt{v}$ for `65,025:1` $v$ range at identical 1-byte VRAM, nonzero floor $q \ge 1$, and exact Cauchy-Schwarz ratio clamp `[-10.0, 10.0]`). Step-`7,500` audit (`step7500_norm_health_audit.json`): `nan_skips = 0`, `emb.weight max = 1.037 / rms = 0.086`, **`0 / 775,542,272` (`0.000%`)** updates exceeding `[-10, 10]` (`max_abs_ratio = 4.11`), driving `v3` smoothly to **`step 16,350` (`66.97M` tok, `loss 2.64–3.94`, `gnorm 1.28–1.45`)**.
  - Fixed `H_780M` `o1_state_bytes` default (`include_e_ext_ring = True`): bit-verified **`4,299,264 B` (`4.100 MiB`)** = `2,704,384 B` (`2.579 MiB` core) + `1,594,880 B` (`1.521 MiB` `512`-slot `BF16` `E_ext` buffers).

---

## 4. `Loop M`: `L0 <-> L1` Recovery & `H_780M` Identity Warm-Graft (`Gen-M0..M5`)

Receipts: `/data/imm_v1_43_h780m_campaign/l0_l1_recovery_ledger.json`, `receipt_gen_m1..m5.json`, `preflight_math_gen_m1..m5.json`, `v143_nextgen_arch_ledger.json` (`python/imm_v1_43_h780m/loop_m_l0_l1_recovery.py`)

| Gen | Structural Evolution | `XL_10M` `O(1)` State | `32k` `v3` Recall / `L0`-Wipe | `val.bin` PPL | Dominant Failure Mode (`Confusion Matrix`) | Status |
| --- | --- | ---: | :---: | ---: | --- | --- |
| `Gen-M0` | Harvested `v1.42` `track_n1` + `N3` `D1` `68.75%` | `778,388 B` | `0.0%` / `0.0%` | `144.76` | `missed_write_prior_fallback` | Baseline |
| `Gen-M1` | Exact-ID dormant `L1` (`0.0` drift) + Rank-1 PD deflation + `gamma_bar_b` decay-discounted `D1` merge | `779,156 B` | `0.0%` / `0.0%` | `241.07` | `missed_write_prior_fallback` (`93.75%`) | `D1` `100%` PASS; Quarantined |
| `Gen-M2` | Bidirectional `L1 -> L0` posterior re-hydration bridge (`W_rec_out(0)=0`) | `779,156 B` | **`6.25%`** / **`6.25%`** | `352.01` | `missed_write_prior_fallback` (`93.75%`), `stale=0.0%` | `D1` `100%` PASS; Quarantined |
| `Gen-M3` | Learned `L0 -> L1` surprise-eviction staging (`g_commit`) + `p_l0_drop = 0.25` | `779,156 B` | `0.0%` / `0.0%` | `494.94` | `missed_write_prior_fallback` (`93.75%`) | `D1` `100%` PASS; Quarantined |
| `Gen-M4` | Cayley `SO(d)` key-router + contrastive Mahalanobis readout | `779,156 B` | `0.0%` / `0.0%` | `306.52` | `missed_write_prior_fallback` (`93.75%`) | `D1` `100%` PASS; Quarantined |
| `Gen-M5` | Exact `8×8` **Affine-Semigroup `no_grad` Cross-Gap Transport** (`666` cross-gap episodes, `1.5k–30.7k` gaps) on `Gen-M2` | `779,156 B` | `0.0%` / `0.0%` | `244.82` | **`missed_write_prior_fallback` DROPPED `93.75% -> 0.0%`!** Shifted to `router_booth_collision` (`93.75%`) | **QUARANTINED (`2/2`):** `0` faults, `D1` `100%` PASS, `0.000%` warm-graft drift; solved write starvation, pinpointed booth-repulsion need for `v1.44` |

- **Decay-Discounted `D1` Bayesian Merge (`Gen-M1..M5`):** $\Lambda_{\text{merged}} = \sum_i \Lambda_i - (\sum_i \bar{\gamma}_i - 1)\Lambda_0$ achieved **`100.0%` multi-file retention** and `min_eig = 2.000` (vs `-5.20` uniform) across all 5 generations (`0` Cholesky faults).
- **Identity Warm-Graft Gate (`verify_h780m_identity_warm_graft`):** Verified `0.000% <= +0.25%` step-0 `val_mixed` PPL drift (`W_rec_out = 0`).

---

## 5. Rolling Milestone Cooldown, SFT, Auto-Promoter & `Friday` (`:8799`) Monitor

Receipts: `/data/imm_h780m_live/preflight_math_promoter.json`, `/data/imm_live_champion/champion_manifest.json` (`python/imm_v1_43_h780m/milestone_sidecar_promoter.py`)

- **`GPU 1` (`RTX 3060`) Non-Blocking Sidecar (`8,244.80 MiB <= 9,800 MiB`):** Idle and ready (`49°C`) for `ckpt_000100M.pt` (`~11:00 PM EST`) without interrupting `GPU 0`.
  1. **WSD Cooldown:** `20M` unique tokens (`LR 1.0 -> 0.05`, zero `val` overlap).
  2. **Zero-Crutch Chat + 32-Tool JSON SFT:** `SmoothSVDProjector` + Bartlett `F_hat = M * g^2` `RayleighFisherTrustRegion` (`eps = 0.015`) + `10%` replay + `10×` LR on `[z_bind, z_birth]` + `BirthHead`.
  3. **5-Part `torch.no_grad()` Gate Suite:** `val_mixed` BPB/PPL, `Brandon` `15T` & `V1/V3`, `32k` overwrite + `L0` wipe, `32`-tool FSM fork, and `D1` multi-file merge.
  4. **Atomic Symlink Auto-Promoter:** Updates `/data/imm_h780m_live/latest_verified.pt` and atomically promotes `/data/imm_live_champion/current.pt` (`os.symlink(tmp) + os.replace(tmp, current.pt)`) **only when `composite_score = recall_composite - 0.25 * val_bpb` beats the incumbent**. Currently seeded with `imm_v1_41_h150m` (`2.25B_bind_birth`, `composite_score = -0.441813`, `recall_composite = 0.83`, `val_bpb = 5.08725`, `val_ppl = 34.00`, `o1_state_bytes = 2,519,040`).
- **`Friday` (`:8799`) Live Monitor:** `GET /api/gpu-dashboard/v143-h780m` and the `v1.43 H_780M` tab (`src/linux_aide/gpu_queue_dashboard.py`, `ui/web/gpu_dashboard.html`) stream live `GPU 0` trunk telemetry, exact `4.10 MiB` `o1_state_bytes` (`2.58 MiB` core + `1.52 MiB` `E_ext`), `step 7,500` norm/clamp health, `epochs <= 1.0`, `<= 2` runs/hypothesis budget, `Loop K` (`K0..K4`), `Loop M` (`M0..M5`), and champion symlink status.

---

## Model Signatures

| Role | Exact Runtime Model Identifier | Scope |
| --- | --- | --- |
| Orchestrator | `Gemini 4 Neon (gemini-4-neon-high)` | `v1.43` campaign governance, `StableSqrtInt8AdamW` root-cause fix, dual-GPU sidecar orchestration |
| Trunk, Loop K/M, Promoter & Atlas Builder | `Gemini 4 Flash` | `python/imm_v1_43_h780m/*.py`, `tests/test_v1_43_*.py`, `Friday` `:8799` monitor, GPU receipts `Gen-K1..K4` & `Gen-M1..M5` |
| Independent Verifier (Gate V1 Contextual) | `Gemini 4 Pro` | Full contextual adversarial audit — **`APPROVED_CLEAN`** (`0/6` AST, `trunk 6/6`, `loop_k 14/14`, `loop_m 6/6`, `promoter 5/5`, `52/52` dashboard, `0` `/home/` leaks) |
| Independent Verifier (Gate V2 Clean-Room Blinded) | `Gemini 4 Pro` | Fresh clean-room blinded audit — **`APPROVED_CLEAN`** (`o1_state_bytes=4,299,264`, `step7500` norm audit, `Gen-M5` 100%-overlap semigroup & SPD jitter, `Gen-K4` FP32 adjoints, `queue.db` compliant, `:8799` HTTP 200 clean) |
