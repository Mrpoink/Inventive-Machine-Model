# IMM v1.28 Stage-0 Independent Audit Certificate & Forensics Summary (`1.28:0`)

**Audit Verdict:** `POST_STAGE0_AUDIT = "VERIFIED_CLEAN"` (`failures = 0`)  
**Funnel Decision:** `stage1_unlocked = false`, `funnel_decision = "STAGE0_HARD_STOP"`  
**Governance Flags:** `public_beat_claim = false`, `is_general_model = false`  
**Audit Script:** [verify_v1_28_0_stage0.py](file:///home/mrpoink/Projects/CPA/.worktrees/v1.28-serial-kv-j2-single-kernel/python/verify_v1_28_0_stage0.py)  
**Audit Certificate JSON:** [verify_v1_28_0_stage0.json](file:///home/mrpoink/Projects/CPA/.worktrees/v1.28-serial-kv-j2-single-kernel/public/data/verify_v1_28_0_stage0.json)  
**Stage-0 Revision Ledger:** [stage0_revision_ledger.json](file:///home/mrpoink/Projects/CPA/.worktrees/v1.28-serial-kv-j2-single-kernel/public/data/v1_28_serial_kernel/stage0_revision_ledger.json) (`rev_0` = `389.37s`, `rev_1` = `360.54s`, `cumulative_gpu_wall_s = 749.91s / 900.0s`)  
**Stage-0 Probes Report:** [napkin_probes_1_28.json](file:///home/mrpoink/Projects/CPA/.worktrees/v1.28-serial-kv-j2-single-kernel/public/data/v1_28_serial_kernel/napkin_probes_1_28.json)

---

## Independent Verification Pillars (`C1`–`C4`)

### C1 — Baseline Integrity & Governance
- **Baseline SHA-256 Manifest:** [baseline_sha256_manifest.json](file:///home/mrpoink/.gemini/antigravity/brain/4dfdd19d-fbe5-4503-9000-7d47ba03e10d/scratch/v1_28_serial_ckpts/baseline_sha256_manifest.json) verified `370/370` matches, `0` mismatches, `0` missing files.
- **Worktree Hygiene:** `0` dirty tracked baseline files (`git status --porcelain` clean of tracked edits; `git diff --name-only` empty).
- **`gates.json` Honesty:** [gates.json](file:///home/mrpoink/Projects/CPA/.worktrees/v1.28-serial-kv-j2-single-kernel/python/imm_v1_28_serial/gates.json) verified finite (`allow_nan=False`), `public_beat_claim = false`, `is_general_model = false`, `pos_emb = 0`, `min_d_ff >= 64`, `min_d_ff_kv >= 32`, `future_peek_max <= 1e-5`, `y_test_scramble_gap_exact = 0.0`, `repeat_diff_max = 0.0`, `o1_byte_diff_exact = 0`, `promote_p_max = 0.05`, and valid `±3%` parameter bands across all 5 tiers.

### C2 — AST Zero-Scaffold & Single-Kernel Invariants
- **Independent + Builtin AST Scans:** `0` violations across [persistent_cabinet_v128_cuda.py](file:///home/mrpoink/Projects/CPA/.worktrees/v1.28-serial-kv-j2-single-kernel/python/imm_kernels/persistent_cabinet_v128_cuda.py) and [models_1_28.py](file:///home/mrpoink/Projects/CPA/.worktrees/v1.28-serial-kv-j2-single-kernel/python/imm_v1_28_serial/models_1_28.py), and `0` unexpected package violations across all 8 scanned files (`baselines_1_28.py`, `diagnostics_1_28.py`, `micro_pools_1_28.py`, and `napkin_probes_1_28.py` contain only documented non-model telemetry/eval/STE/timing helpers).
- **Single-Kernel Invariants:** `Op2` micro-ring absent (`op2_absent = true`), `blockDim.x == 256` on both `cabinet_v128_fwd_kernel` and `cabinet_v128_bwd_kernel`, and `IMMSerialSingleKernelLayerV128` in [models_1_28.py](file:///home/mrpoink/Projects/CPA/.worktrees/v1.28-serial-kv-j2-single-kernel/python/imm_v1_28_serial/models_1_28.py) is unified across `IMMCoreV128Model` (`H_cab=1, L_cab=1`) and `IMMSerialV128Model` (`L_cab=2`).
- **`O(1)` Persistent State Bytes (`2084 * H_cab * L_cab`):** `compute_o1_state_bytes_v128(4, 2) == 16672`, `o1_byte_diff == 0` (`Core_88k = 2084`, `S_250k = 8336`, `M_1M = 16672`, `L_4M = 16672`, `XL_10M = 33344`).
- **Zero Test Access & Zero Eager Training:** `zero_test_access = true` (zero test-split references in `napkin_probes_1_28.py`, `diagnostics_1_28.py`, and `micro_pools_1_28.py`), `zero_eager_training = true` (`assert not eager_reference` verified across all 9 target functions in Probes `4`, `5a`, `5b`, `diagnostics_1_28.py`, and `micro_pools_1_28.py`).
- **5-Tier Active `non_emb` Parity (`±3%`):**
  - `Core_88k`: `IMM-v128-Core = 88,119`, `J2-Ref = 88,317`, `GatedDeltaNetCoreSnapModel = 88,153`, `CausalTFRoPECoreSnapModel = 88,137`
  - `S_250k` (`babilong`): `IMM-v128 = 250,122`, `IMM-v123-Control = 250,039`, `GatedDeltaNet-Fair = 250,278`, `CausalTF-RoPE-Fair = 250,246`
  - `M_1M`: `IMM-v128 = 1,000,462`, `GatedDeltaNet-Fair = 999,254`, `CausalTF-RoPE-Fair = 999,174`
  - `L_4M`: `IMM-v128 = 4,000,526`, `GatedDeltaNet-Fair = 4,001,478`, `CausalTF-RoPE-Fair = 4,001,286`
  - `XL_10M`: `IMM-v128 = 10,000,662`, `GatedDeltaNet-Fair = 9,994,326`, `CausalTF-RoPE-Fair = 10,004,742`

### C3 — Live Dual-GPU CUDA Kernel & Model Parity (`cuda:0` + `cuda:1`)
| Metric | `cuda:0` (`NVIDIA GeForce RTX 5070`, `sm_120`) | `cuda:1` (`NVIDIA GeForce RTX 3060`, `sm_86`) | Threshold |
| :--- | :--- | :--- | :--- |
| Kernel FP64 `max_fwd_diff` | `3.278e-06` | `3.278e-06` | `<= 1e-5` |
| Kernel FP64 `max_rel_grad` | `1.072e-05` | `7.392e-06` | `<= 3e-5` |
| Kernel FP64 `min_cos` | `0.999999999979` | `0.999999999982` | `>= 0.9999999` |
| Kernel `J2 a=1.0, W_kv2lie=0` vs `snap` (`vhat` / `mut` / `lam_rel`) | `1.982e-06` / `5.245e-06` / `2.682e-07` | `1.982e-06` / `5.245e-06` / `2.682e-07` | `<= 1e-5` |
| Kernel `J2 a=1.0` `max_rel_grad` / `min_cos` | `8.821e-06` / `0.999999999978` | `8.973e-06` / `0.999999999978` | `<= 1e-5` / `>= 0.999999` |
| Kernel `a=0` max drift (all 6 states) | `0.0` (`min_eig = 0.3500`) | `0.0` (`min_eig = 0.3500`) | `0.0` |
| Kernel `repeat_diff` / `no_grad_ckpt_bytes` | `0.0` / `0` | `0.0` / `0` | `0.0` / `0` |
| `S_250k` Model `repeat_diff` (fwd / bwd) | `0.0` / `0.0` | `0.0` / `0.0` | `0.0` |
| `S_250k` Model CUDA-vs-Eager (mean / max) | `5.855e-07` / `2.086e-06` | `6.165e-07` / `1.274e-06` | `<= 1e-5` |
| `Core_88k` Model `repeat_diff` / CUDA-vs-Eager | `0.0` / `4.768e-07` | `0.0` / `6.184e-07` | `0.0` / `<= 1e-5` |
| `future_peek_max` (`encode_prefix` + stack) | `0.0` | `0.0` | `<= 1e-5` |
| `register_forward_pre_hook` + `torch.equal` | `6` calls, preserved=`true` | `6` calls, preserved=`true` | Clean |
| `NaN` / `Inf` / `OOM` | `0` / `0` / `0` | `0` / `0` / `0` | `0` |

### C4 — Stage-0 Artifacts, 3-Bucket Forensics & Hard Stop
- **Strict JSON Compliance:** Both [stage0_revision_ledger.json](file:///home/mrpoink/Projects/CPA/.worktrees/v1.28-serial-kv-j2-single-kernel/public/data/v1_28_serial_kernel/stage0_revision_ledger.json) and [napkin_probes_1_28.json](file:///home/mrpoink/Projects/CPA/.worktrees/v1.28-serial-kv-j2-single-kernel/public/data/v1_28_serial_kernel/napkin_probes_1_28.json) validate cleanly with `allow_nan=False`, `2` revisions (`rev_0`, `rev_1 <= 3`), and `cumulative_gpu_wall_s = 749.9064s <= 900.0s`.
- **Forensics Schema (`diagnostics_1_28`) & `val_only`:** `dynamics_curve`, `slot_health`, `error_taxonomy`, `gate_stats`, and `5a` per-slice `val_S1..val_S4` are fully populated and finite in both `Probe 5a` (`Core_88k`) and `Probe 5b` (`S_250k`), with `val_only_zero_test_access = true`.
- **Probe `5b` 3-Bucket Error Taxonomy (`n_total = 600`, `n_errors = 308`):** `err_unwritten_or_evicted_frac (0.1720779221) + err_slot_collision_smear_frac (0.7759740260) + err_isolated_readout_miss_frac (0.0519480519) = 1.0000000000` (`abs_diff_from_1 = 0.0 <= 1e-6`).
- **Zero Pool Execution:** `0` Stage-1/Stage-2 pool files or checkpoints exist in `public/data/v1_28_serial_kernel/`, `v1_28_serial_results/`, or `v1_28_serial_ckpts/` (only `baseline_sha256_manifest.json`).

---

## Stage-0 Probe Verdicts (`rev_1`) & Forensics Summary
| Probe | Audited Verdict | Measured (`rev_1`) | Threshold / Requirement |
| :--- | :--- | :--- | :--- |
| `1A` No-Op Persistence | **FAIL** | `zero=0.0`, `leak=0.007041` (`V_mem`), `min_eig=0.8831` | `0.0` drift, `<0.005`, `>=0.30` |
| `1B` `J2` `a=1, W_kv2lie=0` | **PASS** | `v_hat=5.215e-07`, `mu_T=7.153e-07`, `lam_rel=2.116e-06`, `rel_grad=6.288e-07`, `cos=0.99999988` | `<=1e-5` fwd+bwd, `cos>=0.999999` |
| `2` `muP` & Dual-GPU | **FAIL** | `init_a=0.5356`, `0/1000` locked, `grads_step0_ok=true`, `grad_norm_w_a` spread `25.93%` (`width_pass=false`) | `<12%` spread, `[0.42,0.58]`, `0/1000` |
| `3` Parity, `O(1)`, `32k` | **PASS** | `L_4M 32k B=1 = 137.97 ms/q`, `B4 = 43.99 ms/q`, `fp=0.0`, `rep=0.0`, `o1_diff=0` | `L_4M B1<=140`, `B4<=48 ms/q`, `fp=0.0` |
| `4A` Sparse `2-ent+50` | **FAIL** | `best_val_acc = 0.3984`, `a_sep = -0.2279`, `dead_slots = 0.09375`, `wall = 28.56s` | `>0.95`, `dead==0`, `<20s` |
| `4B` Dense `8-hop S_3` | **FAIL** | `Core_88k (L1,H1) = 0.8828` (PASS), `S_250k = 0.7070` (FAIL) | `>0.80` both, `<20s` |
| `5a` `Core_88k` VAL | **FAIL** | `val_composite = 0.3342` (`S1=0.2867`, `S2=0.4094`, `S3=0.5156`, `S4=0.1250`), `dead_slots=0.0` | `>=0.350` |
| `5b` `S_250k` BB VAL | **FAIL** | `val_short=0.4867`, `a_dist=0.0843`, `a_diff=+0.3410`, `dead_slots=0.34375`, `collision_smear=0.7760` | `val_short>=0.485`, `a_dist<=0.20`, `a_diff>=+0.25`, `dead_slots<=0.125` |

**Stage-0 Hard Stop Conclusion:** The v1.28 serial single-kernel implementation is mathematically, deterministically, and governance-clean (`POST_STAGE0_AUDIT = "VERIFIED_CLEAN"`), and Stage-0 properly enforced `STAGE0_HARD_STOP` (`stage1_unlocked = false`) within the `749.91s / 900.0s` GPU budget without launching Stage-1/Stage-2 pools due to failures on Probes `1A`, `2`, `4A`, `4B`, `5a`, and `5b`.
