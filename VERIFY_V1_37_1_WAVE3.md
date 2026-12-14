# IMM v1.37.1 Stage A Wave 3 (`STRUCT_3_1`) Independent Verification Report

- **Verdict:** `WAVE3_VERDICT: VERIFIED_CLEAN`
- **Failures:** `0`
- **Stage-0 Unlock Decision:** `stage1_unlocked=True` (`STAGE1_UNLOCKED`, `infra_stage0_pass=True`, `scaling_stage0_pass=True`, `unification_stage0_pass=False`, `rev_0`, `cumulative_gpu_wall_s=891.077s <= 900.0s`)
- **Governance:** `public_beat_claim=False`, `is_general_model=False`, `val_only_zero_test_access=True`
- **Verification JSON:** [verify_v1_37_1_wave3.json](file:///home/mrpoink/Projects/CPA/.worktrees/v1.37.1-fused-10m-overnight/public/data/v1_37_1_scaling/verify_v1_37_1_wave3.json)
- **Immutable Invariants:** [IMMUTABLE_INVARIANTS_V137_1.json](file:///home/mrpoink/Projects/CPA/.worktrees/v1.37.1-fused-10m-overnight/public/data/v1_37_1_scaling/IMMUTABLE_INVARIANTS_V137_1.json) (`sha256=bdd275604b895a6298b890ba210d2f5284825fec8e3802f4eed04f453a299b37`)
- **Wave 3 Log:** `/tmp/imm_1_37_1_wave3.log` (`403.78s` independent GPU re-verification)

---

## 1. Determinism, Baseline Manifest, Datasets & Git Isolation

| Check | Status | Observed Value |
| --- | --- | --- |
| Immutable Invariants SHA-256 | PASS | `bdd275604b895a6298b890ba210d2f5284825fec8e3802f4eed04f453a299b37` (exact match) |
| Determinism & FP32 | PASS | `CUBLAS_WORKSPACE_CONFIG=:4096:8`, `TRITON_DEFAULT_FP_FUSION=1`, `PYTHONHASHSEED=0`, `PYTHONDONTWRITEBYTECODE=1`, threads=`1`, `allow_tf32=False` (matmul/cudnn), `deterministic_algorithms=True`, `STD_DDOF=1`, AST `ddof=1` clean |
| Baseline Manifest | PASS | `370/370` matched (`0` mismatches, `0` missing), `0` dirty tracked files in worktree |
| Dataset Shards & PG-19 | PASS | `449/449` shards SHA-256 matched; `2,900` PG-19 distractors (`2,465` train / `435` val, `0` overlap) |
| `gates.json` Lock & Presets | PASS | `sha256=46cd099528761615d15522eef3b8a962e8db4a30cb4b00db8ad65b821b24619a == pre_rev0_hyperparam_sha256`; `b_bar=-0.50` & `beta_sparsity=0.004` on `DualSpeed_L1` & `Standard`; `DualSpeed_L0` intact (`tau=48.0`, `b_open=0.75`, `gamma_vip=3.0` frozen, `b_bar=-8.0`); thresholds match invariants |
| Git & Worktree Isolation | PASS | `origin/main` (`068176d`) untouched (`0` `v1_37_1` status hits); `.worktrees/v1.38-precursor-token-lm` (`277366a`) untouched (`0` `v1_37_1` files); `scratch/v1_37_1_ckpts` & `scratch/v1_37_1_results` empty (`[]`) |

---

## 2. AST Purity, Anti-Cheat Laws & Live Structural Checks

- **AST & CUDA Source:** `0` violations across `persistent_cabinet_v137_1_cuda.py` and all `9` `.py` modules in `python/imm_v1_37_1_scaling/`; `atomicAdd_count=0`; `blockDim.x=256`; `bwd_static_smem=0 B`, `bwd_dynamic_smem_c16=42,944 B <= 49,152 B`.
- **0-5D Tensor Dispatch:** Live `TorchDispatchMode` across `S_250k..XL_10M` (`train()` & `eval()`) observed `all_5d_step_tensors_count == 0`.
- **O(1) State & Causality:** Live `encode_prefix` state bytes `Core_88k=4,008`, `S_250k=8,016`, `M_1M=16,032`, `L_4M=24,048`, `XL_10M=32,064` (`2,004 * H * L`, `o1_byte_diff=0`); `future_peek_max=0.0`; `repeat_fwd_diff=0.0`, `repeat_grad_diff=0.0`.
- **Anti-Cheat Wiring:** `register_forward_pre_hook` + `torch.equal` confirms `L1_in == L0_out` & `residual_base=None` across `S_250k..XL_10M` (`train()` & `eval()`); `aux_mse` `L0=0.15 / L1=0.0` with `a_t.detach()` only in `compute_aux_mse_v137_1`; `build_mup_optimizer_v137_1` assigns `kv_wz`/`kv_wz_read` exact `lr_base`; live `BayesCal-Dir` negative-logit monotonicity PASS; 5-tier `±3%` iso-param (`Core_88k..XL_10M`, `d_ff >= d_model`, `pos_emb=0`) & zero-param floors PASS; `seed=209` raises `ValueError` on `1A/1B/1C/2A/2B`; `_require_stage0_unlocked` mechanically locks Stage-1/2 pools until `verify_v1_37_1_stage0.json` verifies clean.

---

## 3. Independent Live Probe Reproduction & Wave-3 Telemetry Verification

| Probe | Invariant Gate | Live Verified / Recorded Value | Status |
| --- | --- | --- | --- |
| `Probe 1A` | `noop=0.0`, `leak<=0.005`, `eig>=0.30`, `fade16>=0.99`, `pack_diff=0.0` | Live: `zero=0.0`, `leak=1.324e-08`, `eig=0.4219`, `fade16=0.9952`, `pack_diff=0.0` | PASS |
| `Probe 1B (FP64)` | Both GPUs: `fwd<=1e-5`, `rel_grad<=3e-5`, `cos>=0.9999999` | Live (`cuda:0` & `cuda:1`): `max_fwd=4.947e-06`, `max_rel_grad=1.642e-05` (`cos=0.99999999979`) | PASS |
| `Probe 2` | `n=16`, spread `<12.0%`, `sat=0`, `0/1000` locked, `init_a0_gap>=0.05`, `mean_at_gap>=0.10` | Live (`n=16`): `ds_spread=9.7904%`, `std_spread=9.5713%`, `sat=0`, `0/1000` locked, tier `init_a0_gap=0.0877..0.1199`, `mean_at_gap=0.1859` | PASS |
| `Probe 3` | `FP64<=1.15`, A/B `fwd<=1e-5`, `grad<=5e-5`, `cos>=0.9999999`, `3060<=140/46 ms/q`, `>=1.10x`, `atomicAdd=0` | Live: `fp64_ratio_max=1.0011`, A/B `fwd=0.0`, `grad<=2.35e-06` (`cos>=0.99999999999`), `RTX 3060 32k B1=128.67 ms/q (1.13x)`, `B4=41.88 ms/q (1.12x)`, `RTX 5070 L_4M=1.14x/1.15x`, `XL_10M=1.18x/1.13x` | PASS |
| `Probe 4A/4B/5a` | Tracked non-blocking telemetry cleanly logged | Recorded: `4A=0.6484`, `4B s250k=0.8047`, `core=0.2188`, `5a DualSpeed=0.2598 / Standard=0.2124` | LOGGED |
| `Probe 5b (DualSpeed)` | `vsh>=0.485`, `a_fact_L1>=0.25`, `a_dist_L1<=0.20`, `a_diff_L1>=0.18`, `dead<=0.125`, `unwr<=0.50` | Recorded + 1-ep live replay (`ep0/ep1 diff=0.0` on `cuda:0`): `vsh=0.5317`, `a_fact_L1=0.3346`, `a_dist_L1=0.0726`, `a_diff_L1=0.2620`, `corpus_dead=0.0`, `unwr=0.0` | PASS |
| `Probe 5b (Standard)` | Same gates cleanly logged & satisfied | Recorded + 1-ep live replay (`ep0/ep1 diff=0.0` on `cuda:1`): `vsh=0.4950`, `a_fact_L1=0.2500`, `a_dist_L1=0.0668`, `a_diff_L1=0.1832`, `corpus_dead=0.0`, `unwr=0.0429` | PASS |
| Unlock & Budget | `stage1_unlocked==True`, `cum_gpu_wall_s<=900.0` | `stage1_unlocked=True`, `STAGE1_UNLOCKED`, `cum_gpu_wall_s=891.077s` (exact probe sum) | PASS |
| Signature Regex Audit | Authentic `signed_by_model` / `## Model Signatures`, `0` `r"\bWorker\s*[#A-Z0-9]\b"` | `0` placeholder/alias regex matches across all Wave-3 `.json` and `.md` artifacts | PASS |

---

## Model Signatures

- **Stage A Attribution, Wave 1, Wave 2 & Wave 3 Builder:** `Gemini 4 Hydrogen High (gemini-4-hydrogen-tiered-high)`
- **Wave 3 Independent Adversarial Verifier:** `Gemini 4 Hydrogen XHigh (gemini-4-hydrogen-tiered-xhigh)`
