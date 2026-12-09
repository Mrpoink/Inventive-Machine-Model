# VERIFY v1.30 (`1.30:0`) — Independent Stage-0 Audit Certificate (`STAGE0_HARD_STOP`)

- **POST_STAGE0_AUDIT:** `VERIFIED_CLEAN` (`failures = 0`)
- **Funnel Decision:** `STAGE0_HARD_STOP` (`stage1_unlocked = false`, `all_probes_passed = false`)
- **Governance Honesty Flags:** `public_beat_claim = false`, `is_general_model = false`
- **Stage-0 Revisions Used:** `3 / 3` (`rev_0`, `rev_1`, `rev_2`)
- **Cumulative GPU Wall-Clock:** `827.8758 s` (`827.88 s <= 900.0 s`: `rev_0 = 305.63 s`, `rev_1 = 277.86 s`, `rev_2 = 244.38 s`)

---

## Independent Audit Findings (C1–C4)

### C1 — Baseline Integrity & Governance Honesty
- **Baseline SHA-256 Manifest:** `370 / 370` matched (`0` mismatches, `0` missing) against [baseline_sha256_manifest.json](file:///home/mrpoink/.gemini/antigravity/brain/4dfdd19d-fbe5-4503-9000-7d47ba03e10d/scratch/v1_30_bar_marshal_ckpts/baseline_sha256_manifest.json).
- **Git Tracked Tree:** `0` dirty tracked baseline files (`git diff --name-only` empty).
- **Governance Flags:** `gates.json` (`public_beat_claim = false`, `is_general_model = false`) and kernel flags (`PUBLIC_BEAT_CLAIM = False`, `IS_GENERAL_MODEL = False`) verified.

### C2 — AST Zero-Scaffold & Single-Kernel Unification
- **AST Zero-Scaffold:** `0` violations in [persistent_cabinet_v130_cuda.py](file:///home/mrpoink/Projects/CPA/.worktrees/v1.30-headcount-clicker-bar-sink/python/imm_kernels/persistent_cabinet_v130_cuda.py) and `0` violations in [models_1_30.py](file:///home/mrpoink/Projects/CPA/.worktrees/v1.30-headcount-clicker-bar-sink/python/imm_v1_30_bar_marshal/models_1_30.py); `0` unexpected violations across `python/imm_v1_30_bar_marshal/*.py`.
- **`a_t.detach()` Isolation:** Strictly external in `micro_pools_1_30.py:93` (`compute_aux_mse_v130`) only.
- **Single-Kernel & O(1) State:** `op2_absent = true`, `blockDim.x = 256` on both `cabinet_v130_fwd_kernel` and `cabinet_v130_bwd_kernel`, `compute_o1_state_bytes_v130(4, 2) = 16928` (`2116 * H * L`, `o1_byte_diff = 0` across `64..32768`), `shared_layer_unified = true` (`IMMBarMarshalSingleKernelLayerV130` unified across `Core_88k` and `S_250k..XL_10M`).
- **Iso-Parameter & Zero-Param Floor:** All 5 tiers (`Core_88k`, `S_250k`, `M_1M`, `L_4M`, `XL_10M`) within `±5%` (and `±3%` band), `d_ff >= d_model` (`>= 64` / `>= 32`), `pos_emb = 0`, `ZeroParamLastMention` and `ZeroParamMajority` verified `0` params.
- **Zero Test Access & Zero Eager Training:** `zero_test_access = true`, `zero_eager_training = true` (`assert not eager_reference` present in `4A/4B`, `5a/5b`, `diagnostics_1_30.py`, and `micro_pools_1_30.py` trainers/evaluators).

### C3 — Live Dual-GPU CUDA Kernel & Model Parity
Executed live on both `cuda:0` (`NVIDIA GeForce RTX 5070`, `sm_120`) and `cuda:1` (`NVIDIA GeForce RTX 3060`, `sm_86`) under `allow_tf32=False`:

| Metric | `cuda:0` (`RTX 5070`) | `cuda:1` (`RTX 3060`) | Threshold |
| --- | ---: | ---: | --- |
| FP64 Ref `max_fwd_diff` | `1.252e-06` | `1.252e-06` | `<= 1e-5` |
| FP64 Ref `max_rel_grad` | `1.703e-05` | `9.765e-06` | `<= 3e-5` |
| FP64 Ref `min_cos` | `0.999999999997` | `0.999999999957` | `>= 0.9999999` |
| Marshal/Bar Params `max_rel_grad` (`theta_C, theta_kappa, theta_vip, eta_vip, b_bar, b_open`) | `<= 7.998e-07` | `<= 1.257e-06` | `<= 3e-5` |
| J2 `a_raw=1.0, W_kv2lie=0` vs `snap` (`vhat_abs` / `mut_abs` / `lamt_rel` / `max_rel_grad`) | `1.18e-6` / `4.47e-6` / `3.02e-7` / `8.48e-6` | `1.18e-6` / `4.47e-6` / `3.02e-7` / `9.14e-6` | `<= 1e-5` |
| `a_raw=0` 4096-step drift (all 7 states) | `0.0` | `0.0` | `== 0.0` |
| `a_raw=1e-5` 4096-step `V_mem` drift | `1.907e-06` | `1.907e-06` | `< 0.005` |
| Kernel `repeat_diff` / `no_grad_ckpt_bytes` | `0.0` / `0` | `0.0` / `0` | `0.0` / `0` |
| `S_250k` `future_peek` / `repeat_diff` / `cuda_vs_eager` | `0.0` / `0.0` / `8.05e-07` | `0.0` / `0.0` / `1.07e-06` | `0.0` / `0.0` / `<= 5e-4` |
| `Core_88k` `future_peek` / `repeat_diff` / `cuda_vs_eager` | `0.0` / `0.0` / `1.53e-07` | `0.0` / `0.0` / `1.26e-07` | `0.0` / `0.0` / `<= 5e-4` |

Zero NaN/Inf/OOM across all live dual-GPU checks.

### C4 — Stage-0 Governance, Forensics & Hard Stop
- **Revision Cap & Wall Budget:** Exactly 3 revisions (`rev_0`, `rev_1`, `rev_2`), cumulative GPU wall-clock `827.8758 s` (`827.88 s <= 900.0 s`), `allow_nan = false`.
- **Clean Artifact Boundary:** `0` unlogged tuning files in `v1_30_bar_marshal_results/`, `0` Stage-1/2 pool files or pool checkpoints (`v1_30_bar_marshal_ckpts/` contains only `baseline_sha256_manifest.json`; `public/data/v1_30_bar_marshal/` contains only `napkin_probes_1_30.json` and `stage0_revision_ledger.json`).
- **Val-Only & Full `diagnostics_1_30` Schema:** `val_only_zero_test_access = true` on both `5a` and `5b`; `val_S1..val_S4`, Fire-Marshal + Bar-Sink telemetry (`bar_sink_share_fact_mean`, `bar_sink_share_distractor_mean`, `b_bar_mean`, `eta_vip_mean`), `corpus_dead_slots_frac`, `per_trace_active_slots_mean`, and `dynamics_curve` all populated.
- **Probe `5b` 3-Bucket Partition:** `err_unwritten_or_evicted_frac (0.0) + err_slot_collision_smear_frac (0.9585987261146497) + err_isolated_readout_miss_frac (0.041401273885350316) = 1.000000000000`.

---

## Stage-0 Revision Ledger Summary (`rev_0`..`rev_2`)

| Revision | `rev_gpu_wall_s` | `cumulative_gpu_wall_s` | `1A` | `1B` | `2` | `3` | `4A` | `4B` | `5a` | `5b` | Notes |
| --- | ---: | ---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | --- |
| `rev_0` | 305.63 | 305.63 | PASS | PASS | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL | Initial v1.30 True +1 Headcount Clicker + Bar Sink + muP spherical gate + eval cache |
| `rev_1` | 277.86 | 583.50 | PASS | PASS | FAIL | FAIL | FAIL | PASS | FAIL | FAIL | `g_wa_init=1.50` nonsaturated muP gate with `z_patron_offset=0.0`, `b_open=0.15` |
| `rev_2` | 244.38 | 827.88 | PASS | PASS | FAIL | PASS | FAIL | FAIL | FAIL | FAIL | `c_marshal=5.50`, `b_open=0.90`, `g_wa=1.35`, `b_bar=0.85`, `eta_vip=1.50`, `gamma_vip=2.20`, `kappa_ptr=1.25`, `rho_ptr=0.92`, `beta_w=0.030`, `core_beta_w=0.001` |

## `rev_2` Per-Probe & Forensics Summary

| Probe | Status | Observed Metrics (`rev_2`) | Outcome / Threshold |
| --- | :---: | --- | --- |
| `1A` No-Op Persistence | **PASS** | `zero_max_drift = 0.0`, `leak_max_drift = 1.063e-08`, `min_eig_lam = 0.8619`, `occ_in_0_1 = true` | `0.0` drift, `< 0.005` leak, `min_eig >= 0.30` |
| `1B` J2 `a=1` Limit | **PASS** | `v_hat_seq_abs = 5.215e-07`, `mu_T_abs = 7.153e-07`, `Lambda_T_rel = 2.116e-06`, `max_rel_grad_err = 6.180e-07`, `min_grad_cos = 0.99999994` | `<= 1e-5` fwd/bwd, `cos >= 0.999999` |
| `2` muP & Dual-GPU Parity | **FAIL** | `init_sweep_1000` PASS (`init_a_mean = 0.4730`, `init_a_std = 0.2890`, `0/1000` locked); `saturated_heads_total = 0`; `grad_norm_w_a_spread_pct = 14.78%` | Failed `grad_norm_w_a_spread_pct <= 12.0%` |
| `3` Parity, O(1), 32k | **PASS** | `ast_violations = 0`, `o1_bytes = [2116, 8464, 16928, 16928, 33856]` (`byte_diff = 0`), `future_peek_max = 0.0`, `repeat_diff = 0.0`; RTX 3060 `L_4M 32k`: `B=1 = 142.44 ms/q`, `B=4 = 44.26 ms/q` | Passed (`<= 145 ms/q` B=1, `<= 50 ms/q` B=4) |
| `4A` Sparse 2-Entity + 50 Noise | **FAIL** | `best_val_acc = 0.2969`, `corpus_dead_slots_frac = 0.000`, `per_trace_active_slots_mean = 1.0`, `bar_sink_share_distractor_mean = 0.3618 > bar_sink_share_fact_mean = 0.2344` | Missed `best_val_acc > 0.95` |
| `4B` Dense 8-Hop `S_3` | **FAIL** | `Core_88k` PASS (`0.8281`, `405` steps); `S_250k` FAIL (`0.6602`, `-1` steps) | Missed `S_250k > 0.80` |
| `5a` `Core_88k` Val-Only (`seed=209`) | **FAIL** | `val_composite = 0.2481` (`S1=0.2798`, `S2=0.3962`, `S3=0.2383`, `S4=0.0781`), `bar_sink_share_fact = 0.3633`, `bar_sink_share_distractor = 0.3666`, `b_bar_mean = 0.8557`, `eta_vip_mean = 1.6710`, `corpus_dead_slots_frac = 0.000`, `per_trace_active_slots_mean = 1.000` | Missed `val_composite >= 0.350` |
| `5b` `S_250k` BABILong Val-Only (`seed=209`) | **FAIL** | `val_short_acc = 0.4767` (`val_0k_acc = 0.4933`), `mean_a_distractor = 0.5260`, `a_diff = 0.3886`, `bar_sink_share_fact = 0.2511`, `bar_sink_share_distractor = 0.4194`, `b_bar_mean = 0.6856`, `eta_vip_mean = 1.6969`, `corpus_dead_slots_frac = 0.000`, `per_trace_active_slots_mean = 0.9956`, 3-bucket `[0.0, 0.9586, 0.0414]` (sum `1.0`) | Missed `val_short_acc >= 0.485` and `mean_a_distractor <= 0.20` |

## Artifacts

- [verify_v1_30_0_stage0.py](file:///home/mrpoink/Projects/CPA/.worktrees/v1.30-headcount-clicker-bar-sink/python/verify_v1_30_0_stage0.py)
- [verify_v1_30_0_stage0.json](file:///home/mrpoink/Projects/CPA/.worktrees/v1.30-headcount-clicker-bar-sink/public/data/verify_v1_30_0_stage0.json)
- [stage0_revision_ledger.json](file:///home/mrpoink/Projects/CPA/.worktrees/v1.30-headcount-clicker-bar-sink/public/data/v1_30_bar_marshal/stage0_revision_ledger.json)
- [napkin_probes_1_30.json](file:///home/mrpoink/Projects/CPA/.worktrees/v1.30-headcount-clicker-bar-sink/public/data/v1_30_bar_marshal/napkin_probes_1_30.json)
- [gates.json](file:///home/mrpoink/Projects/CPA/.worktrees/v1.30-headcount-clicker-bar-sink/python/imm_v1_30_bar_marshal/gates.json)
- [persistent_cabinet_v130_cuda.py](file:///home/mrpoink/Projects/CPA/.worktrees/v1.30-headcount-clicker-bar-sink/python/imm_kernels/persistent_cabinet_v130_cuda.py)
- [models_1_30.py](file:///home/mrpoink/Projects/CPA/.worktrees/v1.30-headcount-clicker-bar-sink/python/imm_v1_30_bar_marshal/models_1_30.py)
