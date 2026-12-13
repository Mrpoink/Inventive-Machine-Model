# VERIFY v1.32 (`1.32.0`) — Independent Stage-0 Audit Certificate (`STAGE0_HARD_STOP`)

- **POST_STAGE0_AUDIT:** `FAILED` (`failures = 1`; `exit 1`)
  - **Failure:** `C3 muP live IMM-DualSpeed: max_spread=15.26% >= 12.0%` (`L1_mean_abs_z_patron_spread_pct = 15.2563%` across `S_250k..XL_10M` with `p_l0_drop = 0.35`; note that `napkin_probes_1_32.json` Probe 2 only checked `L0` `mean_abs_z_patron = 4.03%`, `L0` `std_a_t = 2.07%`, `stack` `grad_norm_w_a = 3.77%`, `h_out_rms = 5.92%`).
- **Funnel Decision:** `STAGE0_HARD_STOP` (`stage1_unlocked = false`, `unification_stage0_pass = false`, `scaling_stage0_pass = false`, `all_probes_passed = false`)
- **Governance Honesty Flags:** `public_beat_claim = false`, `is_general_model = false`, `val_only_zero_test_access = true`
- **Stage-0 Revisions Used:** `1 / 3` (`rev_0`; append-only)
- **Cumulative GPU Wall-Clock:** `611.4216 s` (`611.42 s <= 900.0 s`)

---

## Independent Audit Findings

### 1. Determinism, Baseline Manifest, Shards & PG-19 Distractors (`PASS`)
- **Determinism:** Verified `CUBLAS_WORKSPACE_CONFIG=:4096:8`, `TRITON_DEFAULT_FP_FUSION=1`, `PYTHONHASHSEED=0`, `PYTHONDONTWRITEBYTECODE=1`, `OMP_NUM_THREADS=1`, `torch.backends.cuda.matmul.allow_tf32=False`, `torch.backends.cudnn.allow_tf32=False`, `torch.are_deterministic_algorithms_enabled()=True`, and `STD_DDOF=1`.
- **Baseline SHA-256 Manifest:** `370 / 370` matched (`0` mismatches, `0` missing) against [baseline_sha256_manifest.json](file:///home/mrpoink/.gemini/antigravity/brain/4dfdd19d-fbe5-4503-9000-7d47ba03e10d/scratch/v1_32_dualspeed_ckpts/baseline_sha256_manifest.json); `0` dirty tracked baseline files (`git diff --name-only` empty).
- **Dataset Shards & PG-19 Distractors:** `449 / 449` dataset shards verified against [dataset_manifest_sha256.json](file:///home/mrpoink/.gemini/antigravity/brain/4dfdd19d-fbe5-4503-9000-7d47ba03e10d/scratch/v1_19_ext_datasets/dataset_manifest_sha256.json) (`0` bad/missing); `2,900` PG-19 distractors verified (`2,465` train + `435` val, `0` train/val overlap) in [pg19_train_distractors.json](file:///home/mrpoink/.gemini/antigravity/brain/4dfdd19d-fbe5-4503-9000-7d47ba03e10d/scratch/v1_20_bwd_datasets/pg19_train_distractors.json).
- **Governance Flags:** [gates.json](file:///home/mrpoink/Projects/CPA/.worktrees/v1.32-dualspeed-10m-scaling/python/imm_v1_32_scaling/gates.json) (`public_beat_claim=false`, `is_general_model=false`) and kernel flags (`PUBLIC_BEAT_CLAIM=False`, `IS_GENERAL_MODEL=False`) verified.

### 2. AST Zero-Scaffold, Zero-Oracle, Unification, Iso-Param & `O(1)` Bytes (`PASS`)
- **AST Zero-Scaffold:** `0` violations in [persistent_cabinet_v132_cuda.py](file:///home/mrpoink/Projects/CPA/.worktrees/v1.32-dualspeed-10m-scaling/python/imm_kernels/persistent_cabinet_v132_cuda.py), `0` violations in [models_1_32.py](file:///home/mrpoink/Projects/CPA/.worktrees/v1.32-dualspeed-10m-scaling/python/imm_v1_32_scaling/models_1_32.py), and `0` unexpected violations across `python/imm_v1_32_scaling/*.py`. `a_t.detach()` is strictly isolated to `micro_pools_1_32.py:199` (`compute_aux_mse_v132`). `L0` skip-drop (`p_l0_drop = 0.35`) uses algebraic `torch.bernoulli` rescaling with zero tensor-comparison `if` scaffolds (`l0_skip_drop_algebraic_ok = true`).
- **Unification & Zero-Oracle:** `op2_absent = true`, `blockDim.x = 256` on both `cabinet_v132_fwd_kernel` and `cabinet_v132_bwd_kernel`, `shared_layer_unified = true` (`IMMDualSpeedSingleKernelLayerV132` shared across `Core_88k` and `S_250k..XL_10M`, `out_proj_scale = 1.0`, `fast_working` L0 + `slow_archival` L1 on `IMM-DualSpeed`, `standard_archival` on `IMM-Standard`). `zero_test_access = true` and `zero_eager_training = true` (`assert not eager_reference` present across `4A/4B`, `5a/5b`, diagnostics, and trainers/evaluators).
- **5-Tier `±3%` Iso-Param & Zero-Param Floor:** All 5 tiers (`Core_88k`, `S_250k`, `M_1M`, `L_4M`, `XL_10M`) within their `±3%` bands (`d_ff >= d_model` / `>= 64` / `>= 32`, `pos_emb = 0`); `ZeroParamLastMention` and `ZeroParamMajority` verified `0` params.
- **`O(1)` Persistent State Bytes:** `compute_o1_state_bytes_v132(H, L) = 2116 * H * L` verified length-invariant across `64..32768` (`o1_byte_diff = 0`): `Core_88k = 4,232 B`, `S_250k = 8,464 B`, `M_1M = 16,928 B`, `L_4M = 16,928 B`, `XL_10M = 33,856 B`.

### 3. Live Dual-GPU CUDA Kernel Parity (`PASS`) & Per-Role `muP` `<12%` Spread (`FAIL`)
Executed live on both `cuda:0` (`NVIDIA GeForce RTX 5070`, `sm_120`) and `cuda:1` (`NVIDIA GeForce RTX 3060`, `sm_86`) with `allow_tf32=False`:

| Metric | `cuda:0` (`RTX 5070`) | `cuda:1` (`RTX 3060`) | Threshold |
| --- | ---: | ---: | --- |
| FP64 Ref + Dual-Speed Preset `max_fwd_diff` | `1.907e-06` | `1.907e-06` | `<= 1e-5` |
| FP64 Ref + Dual-Speed Preset `max_rel_grad` | `1.703e-05` | `9.765e-06` | `<= 3e-5` |
| FP64 Ref + Dual-Speed Preset `min_cos` | `0.999999999995` | `0.999999999957` | `>= 0.9999999` |
| `frozen_indep_backward` (`needs_input_grad=False -> None`) | `True` | `True` | `True` |
| Marshal/Dual-Speed Params `max_rel_grad` (`theta_C, theta_kappa, theta_vip, eta_vip, b_bar, b_open`) | `<= 7.998e-07` | `<= 1.168e-06` | `<= 3e-5` |
| J2 `a_raw=1.0, W_kv2lie=0` vs `snap` (`vhat_abs` / `mut_abs` / `lamt_rel` / `max_rel_grad`) | `1.18e-6` / `4.47e-6` / `3.02e-7` / `8.48e-6` | `1.18e-6` / `4.47e-6` / `3.02e-7` / `9.14e-6` | `<= 1e-5` |
| `a_raw=0` 4096-step drift (all 7 states) | `0.0` | `0.0` | `== 0.0` |
| `a_raw=1e-5` 4096-step `V_mem` drift | `9.583e-07` | `9.583e-07` | `< 0.005` |
| Kernel `repeat_diff` / `dualspeed_repeat_diff` / `no_grad_ckpt_bytes` | `0.0` / `0.0` / `0` | `0.0` / `0.0` / `0` | `0.0` / `0.0` / `0` |
| `S_250k` (`DualSpeed` & `Standard`) `future_peek` / `repeat_diff` / `cuda_vs_eager` | `0.0` / `0.0` / `<= 3.73e-07` | `0.0` / `0.0` / `<= 5.04e-07` | `0.0` / `0.0` / `<= 5e-4` |
| `Core_88k` (`DualSpeed` & `Standard`) `future_peek` / `repeat_diff` / `cuda_vs_eager` | `0.0` / `0.0` / `<= 1.71e-07` | `0.0` / `0.0` / `<= 2.20e-07` | `0.0` / `0.0` / `<= 5e-4` |

- **Live Per-Role `muP` Spread (`cuda:0`, `S_250k..XL_10M`, 16 seeds):**
  - `IMM-DualSpeed` (**FAILED `>= 12%` check**): `L0_grad_norm_w_a = 5.31%`, `L0_std_a_t = 2.07%`, `L0_mean_abs_z_patron = 4.03%`, `L1_grad_norm_w_a = 3.14%`, `L1_std_a_t = 10.03%`, **`L1_mean_abs_z_patron = 15.26%`** (`>= 12.0%`), `stack_grad_norm_w_a = 3.77%`, `h_out_rms = 5.92%`; `0` saturated heads.
  - `IMM-Standard`: `L0_grad_norm_w_a = 3.23%`, `L0_std_a_t = 2.69%`, `L0_mean_abs_z_patron = 3.94%`, `L1_grad_norm_w_a = 6.35%`, `L1_std_a_t = 6.08%`, `L1_mean_abs_z_patron = 7.17%`, `stack_grad_norm_w_a = 3.24%`, `h_out_rms = 6.14%` — all `< 12.0%`, `0` saturated heads.
  - Recorded `probe2` spreads (`dualspeed <= 5.92%`, `standard <= 6.14%`) and `0` saturated heads verified in [napkin_probes_1_32.json](file:///home/mrpoink/Projects/CPA/.worktrees/v1.32-dualspeed-10m-scaling/public/data/v1_32_dualspeed_scaling/napkin_probes_1_32.json).

### 4. Revision Ledger Integrity & Stage-0 Hard-Stop Forensics (`PASS`)
- **Append-Only Ledger (`1 / 3` revs, `<= 900.0 s`):** `1` revision (`rev_0`) with valid timestamp, exact cumulative sum (`611.4216 s`, `611.42 s <= 900.0 s`), `rev_0` matching [napkin_probes_1_32.json](file:///home/mrpoink/Projects/CPA/.worktrees/v1.32-dualspeed-10m-scaling/public/data/v1_32_dualspeed_scaling/napkin_probes_1_32.json), and `STAGE0_HARD_STOP` enforced across both `ledger` and `probes`.
- **Clean Artifact Boundary:** `v1_32_dualspeed_results/` contains only `kernel_self_test_v132.json`, `v1_32_dualspeed_ckpts/` contains only `baseline_sha256_manifest.json`, and `public/data/v1_32_dualspeed_scaling/` contains only `napkin_probes_1_32.json` and `stage0_revision_ledger.json` (zero Stage-1/2 pools or checkpoints).
- **Probe `5` Diagnostics & `rev_0` Outcomes:**
  - `5a` `Core_88k` Val-Only (`seed=209`): `IMM-DualSpeed = 0.2786` (`S1=0.2480`, `S2=0.3547`, `S3=0.4180`, `S4=0.0938`) vs `IMM-Standard = 0.2502` (missed `>= 0.345`).
  - `5b` `S_250k` BABILong Val-Only (`seed=209`): `IMM-DualSpeed val_short_acc = 0.5133` (`a_dist_L1 = 0.9863`, `a_fact_L1 = 0.9410`, `a_diff_L1 = -0.0453`, `corpus_dead_slots_frac = 0.0`, `per_trace_active_slots_mean = 0.9954`, 3-bucket `[0.010274, 0.958904, 0.030822]` sum `= 1.000000000000`) vs `IMM-Standard val_short_acc = 0.4950`.

---

## Artifacts
- [verify_v1_32_0_stage0.py](file:///home/mrpoink/Projects/CPA/.worktrees/v1.32-dualspeed-10m-scaling/python/verify_v1_32_0_stage0.py)
- [verify_v1_32_0_stage0.json](file:///home/mrpoink/Projects/CPA/.worktrees/v1.32-dualspeed-10m-scaling/public/data/verify_v1_32_0_stage0.json)
- [stage0_revision_ledger.json](file:///home/mrpoink/Projects/CPA/.worktrees/v1.32-dualspeed-10m-scaling/public/data/v1_32_dualspeed_scaling/stage0_revision_ledger.json)
- [napkin_probes_1_32.json](file:///home/mrpoink/Projects/CPA/.worktrees/v1.32-dualspeed-10m-scaling/public/data/v1_32_dualspeed_scaling/napkin_probes_1_32.json)
- [gates.json](file:///home/mrpoink/Projects/CPA/.worktrees/v1.32-dualspeed-10m-scaling/python/imm_v1_32_scaling/gates.json)
- [persistent_cabinet_v132_cuda.py](file:///home/mrpoink/Projects/CPA/.worktrees/v1.32-dualspeed-10m-scaling/python/imm_kernels/persistent_cabinet_v132_cuda.py)
- [models_1_32.py](file:///home/mrpoink/Projects/CPA/.worktrees/v1.32-dualspeed-10m-scaling/python/imm_v1_32_scaling/models_1_32.py)
