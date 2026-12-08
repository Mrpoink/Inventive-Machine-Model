# IMM v1.29 Independent Stage-0 Audit Certificate (`1.29:0`)

**Audit Verdict:** `POST_STAGE0_AUDIT = "VERIFIED_CLEAN"` (`failures = 0`)  
**Funnel Decision:** `stage1_unlocked = false`, `funnel_decision = "STAGE0_HARD_STOP"`  
**Governance Flags:** `public_beat_claim = false`, `is_general_model = false`, `val_only_zero_test_access = true`, `zero_eager_training = true`, `op2_absent = true`, `shared_layer_unified = true`  
**Audit Artifacts:**
- Verifier Script: [verify_v1_29_0_stage0.py](file:///home/mrpoink/Projects/CPA/.worktrees/v1.29-fire-marshal-occupancy-clicker/python/verify_v1_29_0_stage0.py)
- Audit Certificate JSON: [verify_v1_29_0_stage0.json](file:///home/mrpoink/Projects/CPA/.worktrees/v1.29-fire-marshal-occupancy-clicker/public/data/verify_v1_29_0_stage0.json) (`allow_nan = false`)
- Stage-0 Revision Ledger: [stage0_revision_ledger.json](file:///home/mrpoink/Projects/CPA/.worktrees/v1.29-fire-marshal-occupancy-clicker/public/data/v1_29_marshal_clicker/stage0_revision_ledger.json)
- Stage-0 Probes Report (`rev_2`): [napkin_probes_1_29.json](file:///home/mrpoink/Projects/CPA/.worktrees/v1.29-fire-marshal-occupancy-clicker/public/data/v1_29_marshal_clicker/napkin_probes_1_29.json)

---

## C1. Baseline Integrity & Governance

- **SHA-256 Baseline Manifest:** [baseline_sha256_manifest.json](file:///home/mrpoink/.gemini/antigravity/brain/4dfdd19d-fbe5-4503-9000-7d47ba03e10d/scratch/v1_29_marshal_ckpts/baseline_sha256_manifest.json) verified **`370 / 370`** matched (`0` mismatches, `0` missing).
- **Tracked Worktree Cleanliness:** `0` dirty tracked baseline files (`git diff --name-only` empty).
- **Honesty Flags:** `public_beat_claim = false` and `is_general_model = false` verified in [gates.json](file:///home/mrpoink/Projects/CPA/.worktrees/v1.29-fire-marshal-occupancy-clicker/python/imm_v1_29_marshal/gates.json), [persistent_cabinet_v129_cuda.py](file:///home/mrpoink/Projects/CPA/.worktrees/v1.29-fire-marshal-occupancy-clicker/python/imm_kernels/persistent_cabinet_v129_cuda.py), [stage0_revision_ledger.json](file:///home/mrpoink/Projects/CPA/.worktrees/v1.29-fire-marshal-occupancy-clicker/public/data/v1_29_marshal_clicker/stage0_revision_ledger.json), [napkin_probes_1_29.json](file:///home/mrpoink/Projects/CPA/.worktrees/v1.29-fire-marshal-occupancy-clicker/public/data/v1_29_marshal_clicker/napkin_probes_1_29.json), and [verify_v1_29_0_stage0.json](file:///home/mrpoink/Projects/CPA/.worktrees/v1.29-fire-marshal-occupancy-clicker/public/data/verify_v1_29_0_stage0.json).

---

## C2. AST Zero-Scaffold & Single-Kernel Unification

- **AST Zero-Scaffold Scan:** `0` violations in [persistent_cabinet_v129_cuda.py](file:///home/mrpoink/Projects/CPA/.worktrees/v1.29-fire-marshal-occupancy-clicker/python/imm_kernels/persistent_cabinet_v129_cuda.py) (`blockDim.x == [256]` on both `cabinet_v129_fwd_kernel` and `cabinet_v129_bwd_kernel`, `op2_absent = true`), `0` violations in [models_1_29.py](file:///home/mrpoink/Projects/CPA/.worktrees/v1.29-fire-marshal-occupancy-clicker/python/imm_v1_29_marshal/models_1_29.py), and `0` unexpected violations across `python/imm_v1_29_marshal/` (`a_t.detach()` present ONLY in `compute_aux_mse_v129` at `micro_pools_1_29.py:94`).
- **Unified Single-Kernel Layer:** `shared_layer_unified = true` — both `IMMCoreV129Model` (`L_cab=1, H_cab=1`) and `IMMMarshalV129Model` (`L_cab=2, H_cab in {2,4,4,8}`) use `IMMMarshalSingleKernelLayerV129`.
- **Execution Discipline:** `zero_test_access = true` and `zero_eager_training = true` (`assert not eager_reference` verified in `4A/4B`, `5a`, `5b`, `diagnostics_1_29.py`, and `micro_pools_1_29.py`).
- **`O(1)` Persistent State (`2116 * H * L`):** `compute_o1_state_bytes_v129(4, 2) == 16928`, `o1_byte_diff == 0` (`Core_88k = 2116`, `S_250k = 8464`, `M_1M = 16928`, `L_4M = 16928`, `XL_10M = 33856`).
- **5-Tier Active `non_emb` Parity (`±3%` / `±5%`) & `ZeroParamLastMention == 0`:**
  - `Core_88k`: `IMM-v129-Core = 88,180`, `J2-Ref = 88,317`, `GatedDeltaNetCoreSnapModel = 88,153`, `CausalTFRoPECoreSnapModel = 88,137`
  - `S_250k`: `IMM-v129 = 250,110`, `IMM-v123-Control = 250,039`, `GatedDeltaNet-Fair = 250,278`, `CausalTF-RoPE-Fair = 250,246`
  - `M_1M`: `IMM-v129 = 1,000,438`, `GatedDeltaNet-Fair = 999,254`, `CausalTF-RoPE-Fair = 999,174`
  - `L_4M`: `IMM-v129 = 3,999,990`, `GatedDeltaNet-Fair = 4,001,478`, `CausalTF-RoPE-Fair = 4,001,286`
  - `XL_10M`: `IMM-v129 = 10,000,102`, `GatedDeltaNet-Fair = 9,994,326`, `CausalTF-RoPE-Fair = 10,004,742`

---

## C3. Live Dual-GPU CUDA Kernel & Model Parity

| Check (Live Audit) | `cuda:0` (`NVIDIA GeForce RTX 5070`, `sm_120`) | `cuda:1` (`NVIDIA GeForce RTX 3060`, `sm_86`) | Threshold |
| :--- | :--- | :--- | :--- |
| FP64 Ref `max_fwd_diff` | `1.132e-06` | `1.132e-06` | `<= 1e-5` |
| FP64 Ref `max_rel_grad` | `1.907e-05` | `1.737e-05` | `<= 3e-5` |
| FP64 Ref `min_cos` | `0.999999999981` | `0.999999999984` | `>= 0.9999999` |
| Marshal `theta_C / theta_kappa / theta_vip` rel grad | `5.49e-07 / 3.88e-07 / 1.43e-06` | `2.31e-07 / 4.65e-07 / 1.39e-06` | `<= 3e-5` |
| J2 `a_raw=1, W_kv2lie=0` vs `snap` (fwd / rel_grad) | `<= 3.576e-06` / `<= 8.032e-06` | `<= 3.576e-06` / `<= 7.032e-06` | `<= 1e-5` |
| `a_raw=0.0` 4096-step drift (all 7 states) | `0.0` (`min_eig = 0.3500`) | `0.0` (`min_eig = 0.3500`) | `== 0.0` |
| `a_raw=1e-5` 4096-step `V_mem` drift | `9.551e-07` | `9.551e-07` | `< 0.005` |
| Kernel `repeat_diff` / `no_grad_ckpt_bytes` | `0.0` / `0` | `0.0` / `0` | `0.0` / `0` |
| `S_250k` & `Core_88k` `future_peek` / `repeat_diff` | `0.0` / `0.0` | `0.0` / `0.0` | `0.0` / `0.0` |
| `S_250k` / `Core_88k` CUDA vs eager mean diff | `6.277e-07` / `1.743e-07` | `6.243e-07` / `1.112e-07` | `<= 5e-4` |

Zero NaN, Inf, or OOM observed across all live dual-GPU kernel and model checks.

---

## C4. Stage-0 Governance (`rev_0`, `rev_1`, `rev_2`), Forensics & Hard Stop

- **Revision Ledger & GPU Budget:** `3` logged revisions (`rev_0 = 328.67s`, `rev_1 = 326.65s`, `rev_2 = 230.86s`, **`cumulative_gpu_wall_s = 886.19s <= 900.0s`**).
- **Stage-0 Artifact Hygiene:** `0` unlogged files in `v1_29_marshal_results/`, `0` Stage-1/Stage-2 pool files or pool checkpoints (`v1_29_marshal_ckpts/` contains only `baseline_sha256_manifest.json`).
- **Revision Progression (`rev_0 -> rev_1 -> rev_2`):**
  - `rev_0` (`328.67s`): `1A=PASS, 1B=PASS, 2=FAIL, 3=PASS, 4A=FAIL, 4B=FAIL, 5a=FAIL, 5b=FAIL`
  - `rev_1` (`326.65s`): `1A=PASS, 1B=PASS, 2=FAIL, 3=PASS, 4A=FAIL, 4B=PASS, 5a=FAIL, 5b=FAIL`
  - `rev_2` (`230.86s`): `1A=PASS, 1B=PASS, 2=FAIL, 3=FAIL, 4A=FAIL, 4B=PASS, 5a=FAIL, 5b=FAIL`
- **Probe 5 (`rev_2`, `seed=209`, `val_only_zero_test_access = true`) Forensics:**
  - `5a` `Core_88k` VAL: `val_composite = 0.3362` (`S1 = 0.2885`, `S2 = 0.5094`, `S3 = 0.3750`, `S4 = 0.1719`, vs `0.350`), `corpus_dead_slots_frac = 0.0`, `per_trace_active_slots_mean = 1.0`, `occ_total_mean = 2.855`, `backpressure_p_mean = 0.386`, `vip_score_fact_mean = 0.6000 > vip_score_distractor_mean = 0.5931`.
  - `5b` `S_250k` BABILong VAL: `val_short_acc = 0.5033` (`>= 0.485`), `a_distractor_mean = 0.5915` (`> 0.20`), `a_diff = +0.2976` (`>= +0.25`), `corpus_dead_slots_frac = 0.0000`, `per_trace_active_slots_mean = 0.9990`, `occ_total_mean = 2.253`, `backpressure_p_mean = 0.303`, `vip_score_fact_mean = 0.7602 > vip_score_distractor_mean = 0.5377`.
  - **Probe `5b` 3-Bucket Error Taxonomy:** `err_unwritten_or_evicted_frac = 0.0` + `err_slot_collision_smear_frac = 0.9765100671140939` + `err_isolated_readout_miss_frac = 0.02348993288590604` = **`1.000000000000`** (`n_errors = 298 / 600`).

Stage-0 remains strictly in `STAGE0_HARD_STOP` (`stage1_unlocked = false`); no Stage-1 or Stage-2 pools were unlocked or executed.
