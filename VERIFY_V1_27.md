# IMM v1.27 Stage-0 Independent Audit Certificate & Forensics Summary (`1.27:0`)

**Audit Verdict:** `POST_STAGE0_AUDIT = "VERIFIED_CLEAN"` (`failures = 0`)  
**Funnel Decision:** `stage1_unlocked = false`, `funnel_decision = "STAGE0_HARD_STOP"`  
**Governance Flags:** `public_beat_claim = false`, `is_general_model = false`  
**Audit Script:** [verify_v1_27_0_stage0.py](file:///home/mrpoink/Projects/CPA/.worktrees/v1.27-single-kernel-j2-assoc/python/verify_v1_27_0_stage0.py)  
**Audit Certificate JSON:** [verify_v1_27_0_stage0.json](file:///home/mrpoink/Projects/CPA/.worktrees/v1.27-single-kernel-j2-assoc/public/data/verify_v1_27_0_stage0.json)  
**Stage-0 Revision Ledger:** [stage0_revision_ledger.json](file:///home/mrpoink/Projects/CPA/.worktrees/v1.27-single-kernel-j2-assoc/public/data/v1_27_single_kernel/stage0_revision_ledger.json) (`rev_0` = `382.08s`, `rev_1` = `384.22s`, `cumulative_gpu_wall_s = 766.30s / 900.0s`)  
**Stage-0 Probes Report:** [napkin_probes_1_27.json](file:///home/mrpoink/Projects/CPA/.worktrees/v1.27-single-kernel-j2-assoc/public/data/v1_27_single_kernel/napkin_probes_1_27.json)

---

## Independent Verification Pillars (`C1`–`C4`)

### C1 — Baseline Integrity & Governance
- **Baseline SHA-256 Manifest:** [baseline_sha256_manifest.json](file:///home/mrpoink/.gemini/antigravity/brain/4dfdd19d-fbe5-4503-9000-7d47ba03e10d/scratch/v1_27_single_ckpts/baseline_sha256_manifest.json) verified `370/370` matches, `0` mismatches, `0` missing files.
- **Worktree Hygiene:** `0` dirty tracked baseline files (`git status --porcelain` clean of tracked edits; `git diff --name-only` empty).
- **`gates.json` Honesty:** [gates.json](file:///home/mrpoink/Projects/CPA/.worktrees/v1.27-single-kernel-j2-assoc/python/imm_v1_27_single/gates.json) verified finite (`allow_nan=False`), `public_beat_claim = false`, `is_general_model = false`, `pos_emb = 0`, `min_d_ff >= 64`, `min_d_ff_kv >= 32`, `future_peek_max <= 1e-5`, `y_test_scramble_gap_exact = 0.0`, `repeat_diff_max = 0.0`, `o1_byte_diff_exact = 0`, `promote_p_max = 0.05`, and valid `±3%` parameter bands across all 5 tiers.

### C2 — AST Zero-Scaffold & Single-Kernel Unification
- **Independent + Builtin AST Scans:** `0` violations across [persistent_cabinet_v127_cuda.py](file:///home/mrpoink/Projects/CPA/.worktrees/v1.27-single-kernel-j2-assoc/python/imm_kernels/persistent_cabinet_v127_cuda.py) and all 8 files in `python/imm_v1_27_single/`.
- **Single-Kernel Invariants:** `Op2` micro-ring absent (`op2_absent = true`), `blockDim.x == 256` on both `cabinet_v127_fwd_kernel` and `cabinet_v127_bwd_kernel`, and `IMMUnifiedSingleKernelLayerV127` in [models_1_27.py](file:///home/mrpoink/Projects/CPA/.worktrees/v1.27-single-kernel-j2-assoc/python/imm_v1_27_single/models_1_27.py) is shared by `IMMCoreV127Model` (`H_cab=1, L_cab=1`) and `IMMUnifiedV127Model` (`L_cab=2`).
- **`O(1)` Persistent State Bytes (`2080 * H_cab * L_cab`):** `compute_o1_state_bytes_v127(4, 2) == 16640`, `o1_byte_diff == 0` (`Core_88k = 2080`, `S_250k = 8320`, `M_1M = 16640`, `L_4M = 16640`, `XL_10M = 33280`).
- **Zero Test Access & Zero Eager Training:** `zero_test_access = true` (zero test-split references in `napkin_probes_1_27.py` and `diagnostics_1_27.py`), `zero_eager_training = true` (`assert not eager_reference` verified in Probes 4, 5a, 5b, diagnostics, and trainers).
- **5-Tier Active `non_emb` Parity (`±3%`):**
  - `Core_88k`: `IMM-v127-Core = 88,316`, `J2-Ref = 88,317`, `GatedDeltaNetCoreSnapModel = 88,153`, `CausalTFRoPECoreSnapModel = 88,137`
  - `S_250k` (`task=both`/`babilong`): `IMM-v127 = 250,147` (`250,082` `babilong`-only), `IMM-v123-Control = 249,952`, `GatedDeltaNet-Fair = 250,215`, `CausalTF-RoPE-Fair = 250,183`
  - `M_1M`: `IMM-v127 = 1,000,059`, `GatedDeltaNet-Fair = 999,127`, `CausalTF-RoPE-Fair = 999,047`
  - `L_4M`: `IMM-v127 = 4,000,127`, `GatedDeltaNet-Fair = 4,001,223`, `CausalTF-RoPE-Fair = 4,001,031`
  - `XL_10M`: `IMM-v127 = 10,000,751`, `GatedDeltaNet-Fair = 9,993,943`, `CausalTF-RoPE-Fair = 10,004,359`

### C3 — Live Dual-GPU CUDA Kernel & Model Parity (`cuda:0` + `cuda:1`)
| Metric | `cuda:0` (`NVIDIA GeForce RTX 5070`, `sm_120`) | `cuda:1` (`NVIDIA GeForce RTX 3060`, `sm_86`) | Threshold |
| :--- | :--- | :--- | :--- |
| Kernel FP64 `max_fwd_diff` | `2.027e-06` | `2.027e-06` | `<= 1e-5` |
| Kernel FP64 `max_rel_grad` | `5.632e-06` | `5.632e-06` | `<= 3e-5` |
| Kernel FP64 `min_cos` | `0.999999999998` | `0.999999999998` | `>= 0.9999999` |
| Kernel `a=0` max drift | `0.0` (`min_eig = 0.3500`) | `0.0` (`min_eig = 0.3500`) | `0.0` |
| Kernel `repeat_diff` | `0.0` | `0.0` | `0.0` |
| `no_grad_ckpt_bytes` | `0` | `0` | `0` |
| `S_250k` Model `repeat_diff` (fwd / bwd) | `0.0` / `0.0` | `0.0` / `0.0` | `0.0` |
| `S_250k` Model CUDA-vs-Eager (mean / max) | `8.730e-07` / `3.338e-06` | `1.825e-06` / `4.157e-06` | `<= 1e-5` |
| `Core_88k` Model `repeat_diff` / CUDA-vs-Eager | `0.0` / `4.172e-06` | `0.0` / `2.205e-06` | `0.0` / `<= 1e-5` |
| `future_peek_max` (`encode_prefix` + stack) | `0.0` | `0.0` | `<= 1e-5` |
| `register_forward_pre_hook` + `torch.equal` | `6` calls, preserved=`true` | `6` calls, preserved=`true` | Clean |
| `NaN` / `Inf` / `OOM` | `0` / `0` / `0` | `0` / `0` / `0` | `0` |

### C4 — Stage-0 Artifacts, Forensics Schema & Hard Stop
- **Strict JSON Compliance:** Both [stage0_revision_ledger.json](file:///home/mrpoink/Projects/CPA/.worktrees/v1.27-single-kernel-j2-assoc/public/data/v1_27_single_kernel/stage0_revision_ledger.json) and [napkin_probes_1_27.json](file:///home/mrpoink/Projects/CPA/.worktrees/v1.27-single-kernel-j2-assoc/public/data/v1_27_single_kernel/napkin_probes_1_27.json) validate cleanly with `allow_nan=False`, `2` revisions (`rev_0`, `rev_1 <= 3`), and `cumulative_gpu_wall_s = 766.30s <= 900.0s`.
- **Forensics Schema (`diagnostics_1_27`) & `val_only`:** `dynamics_curve`, `slot_health`, `error_taxonomy`, and `gate_stats` are fully populated and finite in both `Probe 5a` (`Core_88k`) and `Probe 5b` (`S_250k`), with `val_only_zero_test_access = true`.
- **Zero Pool Execution:** `0` Stage-1/Stage-2 pool results or checkpoints exist in `public/data/v1_27_single_kernel/`, `v1_27_single_results/`, or `v1_27_single_ckpts/` (only `baseline_sha256_manifest.json`).

---

## Stage-0 Probe Verdicts (`rev_1`) & Forensics Summary
| Probe | Audited Verdict | Measured (`rev_1`) | Threshold / Requirement |
| :--- | :--- | :--- | :--- |
| `1A` No-Op Persistence | **PASS** | `zero=0.0`, `leak=0.002525`, `min_eig=0.4089` | `0.0` drift, `<0.005`, `>=0.30` |
| `1B` `J2` `a=1, alpha_kv=0` | **FAIL** | `lam_T=2.289e-5` (`T=32`), `v_hat=5.22e-7`, `rel_grad=6.29e-7`, `cos=0.99999988` | `<1e-5` fwd+bwd |
| `2` `muP` & Dual-GPU | **PASS** | `init_a=0.7003`, `0/1000` locked, `grads_step0_ok=true`, spreads `1.27%/4.38%/9.25%/1.50%` | `<12%` spread, `[0.65,0.78]`, `0/1000` |
| `3` Parity, `O(1)`, `32k` | **FAIL** | `L_4M 32k B=1 = 139.62 ms/q` (`B4 = 45.22 ms/q`), `fp=0.0`, `rep=0.0`, `cu_ea=3.22e-6` | `L_4M B=1 <= 125 ms/q` on RTX 3060 |
| `4A` Sparse `2-ent+50` | **FAIL** | `best_val_acc = 0.3281`, `a_sep = 0.0054`, `wall = 27.34s` | `>95%`, `<20s` |
| `4B` Dense `8-hop S_3` | **FAIL** | `S_250k = 0.4062`, `Core_88k = 0.1875` | `>80%` both, `<20s` |
| `5a` `Core_88k` VAL | **FAIL** | `val_composite = 0.2452` (`S1=0.2721`, `S2=0.3453`, `S3=0.2070`, `S4=0.1562`), `dead_slots=0.0` | `>=0.350` |
| `5b` `S_250k` BB VAL | **FAIL** | `val_short=0.3550`, `a_dist=0.4189`, `a_diff=+0.0358`, `dead_slots=0.5`, `max_share=0.8295` | `val_short>=0.485`, `a_dist<=0.20`, `a_diff>=+0.25` |

**Stage-0 Hard Stop Conclusion:** The single-kernel implementation is mathematically, deterministically, and governance-clean (`POST_STAGE0_AUDIT = "VERIFIED_CLEAN"`), and Stage-0 correctly executed a hard stop (`STAGE0_HARD_STOP`, `stage1_unlocked = false`) without unlocking Stage-1/Stage-2 pools due to failing Probes `1B`, `3`, `4A`, `4B`, `5a`, and `5b` within the `766.30s / 900.0s` GPU budget.
