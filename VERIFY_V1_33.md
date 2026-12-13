# VERIFY v1.33 (`1.33.0`) — Independent Stage-0 Audit Certificate (`STAGE0_HARD_STOP` / `ARCHITECTURAL_HARD_STOP`)

- **POST_STAGE0_AUDIT:** `FAILED` (`failures = 1`; `exit 1`)
  - **Failure (`C3` Live Per-Role `muP` `<12.0%`):** Evaluated identically to `diagnostics_1_33.evaluate_per_role_mup_v133` across `S_250k..XL_10M` (`16` seeds, `cuda:0`), both arms genuinely exceed the `< 12.0%` width-spread gate:
    - `IMM-DualSpeed`: **`L1_mean_abs_z_patron_spread_pct = 16.35%`** (`16.3533%`) and **`L1_std_a_t_spread_pct = 12.26%`** (`12.2585%`).
    - `IMM-Standard`: **`L1_grad_norm_w_a_spread_pct = 12.12%`** (`12.1200%`).
- **Triage & Funnel Decision:** `ARCHITECTURAL_HARD_STOP` (`code_wiring_bugs = 0`), `STAGE0_HARD_STOP` (`infra_stage0_pass = false`, `unification_stage0_pass = false`, `scaling_stage0_pass = false`, `stage1_unlocked = false`)
- **Governance Honesty Flags:** `public_beat_claim = false`, `is_general_model = false`, `val_only_zero_test_access = true`
- **Stage-0 Revisions Used:** `1 / 3` (`rev_0`; append-only, zero Bucket C tuning)
- **Cumulative GPU Wall-Clock:** `640.8662 s` (`640.87 s <= 900.0 s`)

---

## Independent Audit Findings

### 1. C1 Determinism, Baseline Manifest, Shards & PG-19 Distractors (`PASS`)
- **Determinism:** Verified `CUBLAS_WORKSPACE_CONFIG=:4096:8`, `TRITON_DEFAULT_FP_FUSION=1`, `PYTHONHASHSEED=0`, `PYTHONDONTWRITEBYTECODE=1`, `OMP_NUM_THREADS=1`, `torch.backends.cuda.matmul.allow_tf32=False`, `torch.backends.cudnn.allow_tf32=False`, `torch.are_deterministic_algorithms_enabled()=True`, and `STD_DDOF=1`.
- **Baseline SHA-256 Manifest:** `370 / 370` matched (`0` mismatches, `0` missing) against [baseline_sha256_manifest.json](file:///home/mrpoink/.gemini/antigravity/brain/4dfdd19d-fbe5-4503-9000-7d47ba03e10d/scratch/v1_33_around_l1_ckpts/baseline_sha256_manifest.json); `0` dirty tracked baseline files (`git diff --name-only` empty).
- **Dataset Shards & PG-19 Distractors:** `449 / 449` dataset shards verified against [dataset_manifest_sha256.json](file:///home/mrpoink/.gemini/antigravity/brain/4dfdd19d-fbe5-4503-9000-7d47ba03e10d/scratch/v1_19_ext_datasets/dataset_manifest_sha256.json) (`0` bad/missing); `2,900` PG-19 distractors verified (`2,465` train + `435` val, `0` train/val overlap) in [pg19_train_distractors.json](file:///home/mrpoink/.gemini/antigravity/brain/4dfdd19d-fbe5-4503-9000-7d47ba03e10d/scratch/v1_20_bwd_datasets/pg19_train_distractors.json).
- **Governance Flags:** [gates.json](file:///home/mrpoink/Projects/CPA/.worktrees/v1.33-around-l1-dualspeed-scaling/python/imm_v1_33_scaling/gates.json) (`public_beat_claim=false`, `is_general_model=false`) and kernel flags (`PUBLIC_BEAT_CLAIM=False`, `IS_GENERAL_MODEL=False`) verified.

### 2. C2 AST Zero-Scaffold, Around-`L1` Wiring, Unification, Iso-Param & `O(1)` Bytes (`PASS`)
- **AST Zero-Scaffold & Zero-Oracle:** `0` violations in [persistent_cabinet_v133_cuda.py](file:///home/mrpoink/Projects/CPA/.worktrees/v1.33-around-l1-dualspeed-scaling/python/imm_kernels/persistent_cabinet_v133_cuda.py), `0` violations in [models_1_33.py](file:///home/mrpoink/Projects/CPA/.worktrees/v1.33-around-l1-dualspeed-scaling/python/imm_v1_33_scaling/models_1_33.py), and `0` unexpected violations across `python/imm_v1_33_scaling/*.py`.
- **`a_t.detach()` & `aux_mse` Isolation:** `a_t.detach()` appears strictly once at `micro_pools_1_33.py:207` (`compute_aux_mse_v133`), with `aux_mse_weight_L0 = 0.20` and `aux_mse_weight_L1 = 0.0`. Live gradient check confirms `L0._last_v_hat_seq` receives nonzero gradient while `L1._last_v_hat_seq` and `L0._last_a_t` receive `None`.
- **Algebraic Around-`L1` Bypass Drop (`p_l0_bypass_drop = 0.50`, `h_1_clean -> L1`):** AST verifies algebraic `torch.bernoulli` + `h_0 + m_bypass * (h_cur - h_0)` + `residual_base=h_bypass` with zero tensor-comparison `if` scaffolds in both `IMMDualSpeedV133Model._run_stack` and `IMMCoreV133Model.forward_stream`. Live `register_forward_pre_hook` + `torch.equal` probes on `IMM-DualSpeed` (`S_250k`) and `IMM-DualSpeed-Core` (`Core_88k`) confirm `L1` receives exact `h_1_clean` (`torch.equal == True`) while `residual_base` drops per-block `(h_1_clean - h_0)` in train (`0x` or `2x`, empirical drop `0.578` / `0.609`) and equals `h_1_clean` in eval.
- **Unification & Zero Eager Training:** `op2_absent = true`, `blockDim.x = 256` on both `cabinet_v133_fwd_kernel` and `cabinet_v133_bwd_kernel`, `shared_layer_unified = true` (`IMMDualSpeedSingleKernelLayerV133` shared across `Core_88k` and `S_250k..XL_10M`, `out_proj_scale = 1.0`, `fast_working` L0 + `slow_archival` L1 on `IMM-DualSpeed`, `standard_archival` on `IMM-Standard`). `zero_test_access = true` and `zero_eager_training = true` (`assert not eager_reference` enforced in `4A/4B`, `5a/5b`, diagnostics, and trainers/evaluators).
- **5-Tier `±3%` Iso-Param & Zero-Param Floor:** All 5 tiers (`Core_88k`, `S_250k`, `M_1M`, `L_4M`, `XL_10M`) within `±3%` (`d_ff >= d_model` / `>= 64` / `>= 32`, `pos_emb = 0`); `ZeroParamLastMention` and `ZeroParamMajority` verified `0` params.
- **`O(1)` Persistent State Bytes:** `compute_o1_state_bytes_v133(H, L) = 2116 * H * L` length-invariant across `64..32768` (`o1_byte_diff = 0`): `Core_88k = 4,232 B`, `S_250k = 8,464 B`, `M_1M = 16,928 B`, `L_4M = 16,928 B`, `XL_10M = 33,856 B`.

### 3. C3 Live Dual-GPU CUDA Kernel Parity (`PASS`) & Synced Per-Role `muP` `<12.0%` (`FAIL`)
Executed live on both `cuda:0` (`NVIDIA GeForce RTX 5070`, `sm_120`) and `cuda:1` (`NVIDIA GeForce RTX 3060`, `sm_86`) with `allow_tf32=False`:

| Metric | `cuda:0` (`RTX 5070`) | `cuda:1` (`RTX 3060`) | Threshold |
| --- | ---: | ---: | --- |
| FP64 Ref + Dual-Speed Preset `max_fwd_diff` | `1.907e-06` | `1.907e-06` | `<= 1e-5` |
| FP64 Ref + Dual-Speed Preset `max_rel_grad` | `1.703e-05` | `9.765e-06` | `<= 3e-5` |
| FP64 Ref + Dual-Speed Preset `min_cos` | `0.999999999995` | `0.999999999957` | `>= 0.9999999` |
| `frozen_indep_backward` (`needs_input_grad=False -> None`) | `True` | `True` | `True` |
| Marshal Params `max_rel_grad` (`theta_C, theta_kappa, theta_vip, eta_vip, b_bar, b_open`) | `<= 7.998e-07` | `<= 1.168e-06` | `<= 3e-5` |
| J2 `a_raw=1.0, W_kv2lie=0` vs `snap` (`vhat_abs` / `mut_abs` / `lamt_rel` / `max_rel_grad`) | `1.18e-6` / `4.47e-6` / `3.02e-7` / `8.48e-6` | `1.18e-6` / `4.47e-6` / `3.02e-7` / `9.14e-6` | `<= 1e-5` |
| `a_raw=0` 4096-step drift (all 7 states) | `0.0` | `0.0` | `== 0.0` |
| `a_raw=1e-5` 4096-step `V_mem` drift | `9.583e-07` | `9.583e-07` | `< 0.005` |
| Kernel `repeat_diff` / `dualspeed_repeat_diff` / `no_grad_ckpt_bytes` | `0.0` / `0.0` / `0` | `0.0` / `0.0` / `0` | `0.0` / `0.0` / `0` |
| `S_250k` (`DualSpeed` & `Standard`) `future_peek` / `repeat_diff` / `cuda_vs_eager` | `0.0` / `0.0` / `<= 3.13e-07` | `0.0` / `0.0` / `<= 4.56e-07` | `0.0` / `0.0` / `<= 5e-4` |
| `Core_88k` (`DualSpeed` & `Standard`) `future_peek` / `repeat_diff` / `cuda_vs_eager` | `0.0` / `0.0` / `<= 1.78e-07` | `0.0` / `0.0` / `<= 2.22e-07` | `0.0` / `0.0` / `<= 5e-4` |

- **Live Synced Per-Role `muP` Spread (`diagnostics_1_33.evaluate_per_role_mup_v133`, `cuda:0`, `S_250k..XL_10M`, 16 seeds, `0` saturated heads):**
  - `IMM-DualSpeed` (**FAILED `<12.0%`**): `L0_mean_abs_z_patron = 3.96%`, `L0_std_a_t = 2.03%`, `L0_grad_norm_w_a = 11.45%`, **`L1_mean_abs_z_patron = 16.35%`** (`>= 12.0%`), **`L1_std_a_t = 12.26%`** (`>= 12.0%`), `L1_grad_norm_w_a = 3.83%`, `stack_grad_norm_w_a = 7.94%`, `h_out_rms = 5.00%`.
  - `IMM-Standard` (**FAILED `<12.0%`**): `L0_mean_abs_z_patron = 3.93%`, `L0_std_a_t = 2.62%`, `L0_grad_norm_w_a = 4.70%`, `L1_mean_abs_z_patron = 9.85%`, `L1_std_a_t = 11.61%`, **`L1_grad_norm_w_a = 12.12%`** (`>= 12.0%`), `stack_grad_norm_w_a = 5.85%`, `h_out_rms = 5.40%`.
  - Exact match to recorded `probe2_mup_dual_gpu` in [napkin_probes_1_33.json](file:///home/mrpoink/Projects/CPA/.worktrees/v1.33-around-l1-dualspeed-scaling/public/data/v1_33_around_l1_scaling/napkin_probes_1_33.json).

### 4. C4 Cryptographic Hyperparam Lock & Stage-0 Triage Ledger (`PASS`)
- **Cryptographic `gates.json` Lock:** `sha256(gates.json) = b9c82d583418959068b3e32af2a3d161d827d8bd67081bb96ae03befbbe4eac3` matches `pre_rev0_hyperparam_sha256` and `rev_0.hyperparam_sha256` in [stage0_revision_ledger.json](file:///home/mrpoink/Projects/CPA/.worktrees/v1.33-around-l1-dualspeed-scaling/public/data/v1_33_around_l1_scaling/stage0_revision_ledger.json) (`1 / 3` revs, zero Bucket C tuning).
- **Ledger & Artifact Boundary:** `rev_0` wall-clock `640.8662 s` (`640.87 s <= 900.0 s`) matches sum of `probe1a..probe5` in [napkin_probes_1_33.json](file:///home/mrpoink/Projects/CPA/.worktrees/v1.33-around-l1-dualspeed-scaling/public/data/v1_33_around_l1_scaling/napkin_probes_1_33.json). Clean scratch/public boundary (zero Stage-1/2 pools or checkpoints).
- **Triage & Governance:** `triage_classification = "ARCHITECTURAL_HARD_STOP"` (`code_wiring_bugs = 0`), `val_only_zero_test_access = true`, `stage1_unlocked = false`, `funnel_decision = "STAGE0_HARD_STOP"`, `public_beat_claim = false`, `is_general_model = false`.
- **Probe `5` Diagnostics & `rev_0` Outcomes:**
  - `5a` `Core_88k` Val-Only (`seed=209`): `IMM-DualSpeed = 0.2359` (`S1=0.2571`, `S2=0.3038`, `S3=0.2734`, `S4=0.1094`) vs `IMM-Standard = 0.2315`.
  - `5b` `S_250k` BABILong Val-Only (`seed=209`): `IMM-DualSpeed val_short_acc = 0.5367` (`a_dist_L0 = 0.0861`, `a_fact_L0 = 0.7829`, `a_dist_L1 = 0.0107`, `a_fact_L1 = 0.1086`, `a_diff_L1 = +0.0979`, `corpus_dead_slots_frac = 0.0`, `per_trace_active_slots_mean = 0.7446`, 3-bucket `[0.014388, 0.946043, 0.039568]` sum `= 1.000000000000`) vs `IMM-Standard val_short_acc = 0.5000`.

---

## Artifacts
- [verify_v1_33_0_stage0.py](file:///home/mrpoink/Projects/CPA/.worktrees/v1.33-around-l1-dualspeed-scaling/python/verify_v1_33_0_stage0.py)
- [verify_v1_33_0_stage0.json](file:///home/mrpoink/Projects/CPA/.worktrees/v1.33-around-l1-dualspeed-scaling/public/data/verify_v1_33_0_stage0.json)
- [VERIFY_V1_33.md](file:///home/mrpoink/Projects/CPA/.worktrees/v1.33-around-l1-dualspeed-scaling/VERIFY_V1_33.md)
- [stage0_revision_ledger.json](file:///home/mrpoink/Projects/CPA/.worktrees/v1.33-around-l1-dualspeed-scaling/public/data/v1_33_around_l1_scaling/stage0_revision_ledger.json)
- [napkin_probes_1_33.json](file:///home/mrpoink/Projects/CPA/.worktrees/v1.33-around-l1-dualspeed-scaling/public/data/v1_33_around_l1_scaling/napkin_probes_1_33.json)
- [gates.json](file:///home/mrpoink/Projects/CPA/.worktrees/v1.33-around-l1-dualspeed-scaling/python/imm_v1_33_scaling/gates.json)
- [persistent_cabinet_v133_cuda.py](file:///home/mrpoink/Projects/CPA/.worktrees/v1.33-around-l1-dualspeed-scaling/python/imm_kernels/persistent_cabinet_v133_cuda.py)
- [models_1_33.py](file:///home/mrpoink/Projects/CPA/.worktrees/v1.33-around-l1-dualspeed-scaling/python/imm_v1_33_scaling/models_1_33.py)
