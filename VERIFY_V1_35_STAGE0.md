# IMM v1.35 Gate-0 Independent Adversarial Audit (`1.35.0-audit`)

- **Verdict:** `POST_STAGE0_AUDIT=VERIFIED_CLEAN`
- **spec_diff_violations:** `0`
- **failures:** `0`
- **Stage-0 Decision:** `stage1_unlocked=False`, `funnel_decision=STAGE0_HARD_STOP`, `triage_classification=ARCHITECTURAL_HARD_STOP` (`code_wiring_bugs=0`, `1/3` rev `rev_0`, `702.35s` (`702.4s`) `<= 900.0s`)
- **Governance:** `public_beat_claim=False`, `is_general_model=False`, `val_only_zero_test_access=True`
- **Audit Script:** [verify_v1_35_0_stage0.py](file:///home/mrpoink/Projects/CPA/.worktrees/v1.35-linear-key-fade-10m-scaling/python/verify_v1_35_0_stage0.py)
- **Audit JSON:** [verify_v1_35_0_stage0.json](file:///home/mrpoink/Projects/CPA/.worktrees/v1.35-linear-key-fade-10m-scaling/public/data/verify_v1_35_0_stage0.json)
- **Execution Log:** `/tmp/imm_1_35_gate0_audit.log`

---

## 1. Determinism, Baseline & Data Integrity

| Check | Result | Observed Value |
| --- | --- | --- |
| Determinism env | PASS | `CUBLAS_WORKSPACE_CONFIG=:4096:8`, `TRITON_DEFAULT_FP_FUSION=1`, `PYTHONHASHSEED=0`, `PYTHONDONTWRITEBYTECODE=1`, `OMP_NUM_THREADS=1` |
| IEEE FP32 & Determinism | PASS | `matmul.allow_tf32=False`, `cudnn.allow_tf32=False`, `deterministic_algorithms=True`, `STD_DDOF=1`, `ddof=1`/`correction=1` in AST |
| Baseline SHA-256 manifest | PASS | `370/370` matched (`0` mismatches, `0` missing), `0` dirty tracked files (`git diff --name-only`) |
| Dataset shards | PASS | `449/449` SHA-256 & byte-size matched |
| PG-19 distractors | PASS | `2,900` total (`2,465` train + `435` val, `0` overlap) |
| Hyperparam SHA-256 lock | PASS | `sha256(gates.json) == pre_rev0_hyperparam_sha256 == 78a0d5d72d37f81832a5095f7348102cb4d87c305d15339d0828ea45207f5fad` (`rev_0` only, `0` Bucket C tuning) |

---

## 2. AST & Adversarial Spec-Diff (`spec_diff_violations = 0`)

| Check | Status | Verification Evidence |
| --- | --- | --- |
| Zero-scaffold / oracle / `Op2` / `p_l0_bypass_drop` | PASS | `kernel_ast=0`, `models_ast=0`, `pkg_unexp=0`, `op2_absent=True`, `p_l0_bypass_drop=0.0`, `register_forward_pre_hook` + `torch.equal` (`train` & `eval` `L1_in == L0_out`, `residual_base=None`), `a_t.detach()` only in `compute_aux_mse_v135` (`L0=0.15, L1=0.0`), `zero_test_access_stage0=True`, `zero_eager_training=True`, live negative-logit `BayesCal-Dir` monotonicity PASS |
| `(a)` Pools 2A/2B seeds & no `seed=209` on test | PASS | `gates.json` `funnel_seeds=stage2_seeds=[51..60]` (`N=10`), `repeat_seed_stage1=repeat_seed_stage2=repeat_seed=51`; AST of `micro_pools_1_35.py` & `pool_jobs_1_35.py` bans `seed=209`; live `run_pool_seed(..., seed=209)` raises `ValueError` for `1A/1B/1C/2A/2B` |
| `(b)` No `0.10x` `kv_wz` LR choke & `std=0.05` init | PASS | AST of `build_mup_optimizer_v135` has zero `kv_wz` choke / `0.10` multiplier; live 5-tier optimizer assigns `kv_wz.weight` and `kv_wz_read.weight` exact `lr_base`; `post_init_layer` sets `std=0.05` (`XL_10M` live sample stds: `kv_wz=[0.0492, 0.0493]`, `kv_wz_read=[0.0509, 0.0502]`) |
| `(c)` No `0.02` post-init overwrite loop in `IMMCoreV135Model` | PASS | AST of `IMMCoreV135Model.__init__` confirms zero `0.02` / `named_parameters()` overwrite after `layer.post_init_layer()`; live `Core_88k` post-init stds (`w_xattn_q=0.2057`, `w_xattn_k=0.2953`, `w_xattn_v=0.2265`, `kv_wz=0.0491`, `kv_wz_read=0.0508`) |
| `(d)` `eta_k = (1.02f * g) / (g + 0.02f)` & Dual-GPU FP64 Parity | PASS | Verified across `_reference_cabinet_v135_head` + all 4 CUDA fwd/bwd sites + `0.0204f/(g+0.02)^2` adjoint; live small-`g` analytical probe `err=3.23e-8` on both GPUs; `cuda:0` RTX 5070 (`fwd=2.891e-6`, `rel=2.796e-5`, `cos>=0.9999999`, `rep=0.0`), `cuda:1` RTX 3060 (`fwd=2.891e-6`, `rel=1.541e-5`, `cos>=0.9999999`, `rep=0.0`) |
| `(e)` Thresholds NOT loosened (`Probe 2`, `3`, `5b`) | PASS | `Probe 2`: `n_probe_seeds=16`, `max_spread < 12.0%`, `saturated_heads_total == 0`, `init_a0_gap >= 0.05`, `mean_at_gap >= 0.10`; `Probe 3`: `<= 155.0 / 52.0 ms/q`; `Probe 5b`: `err_unwritten <= 0.50`, `corpus_dead <= 0.125`, `val_short >= 0.485`, `a_fact_L1 >= 0.25`, `a_dist_L1 <= 0.20`, `a_diff_L1 >= 0.18` |
| `(f)` `_require_stage0_unlocked` mechanical enforcement | PASS | AST verifies `run_pool_seed`, `aggregate_pool`, `main` invoke `_require_stage0_unlocked`; live tests verify real locked ledger blocks, and temp-dir tests block missing JSON, `FAILED`, `spec_diff_violations=1`, and `spec_diff_violations=False` (bool), allowing only `VERIFIED_CLEAN` + `spec_diff_violations==0` |

---

## 3. Live Dual-GPU Kernel, O(1) State, Iso-Param & C3 muP

- **O(1) State Bytes (`2116 * H * L`, `byte_diff=0`):** `Core_88k=4,232`, `S_250k=8,464`, `M_1M=16,928`, `L_4M=25,392`, `XL_10M=33,856`.
- **5-Tier Iso-Param (`±3%`, `d_ff >= d_model`, `pos_emb=0`, `ZeroParam=0`):**
  - `Core_88k`: `IMM-DualSpeed-Core=87,998`, `IMM-Standard-Core=87,998`, `J2-Ref=88,317`, `GatedDeltaNetCoreSnapModel=88,153`, `CausalTFRoPECoreSnapModel=88,137`
  - `S_250k`: `IMM-DualSpeed=249,990`, `IMM-Standard=249,990`, `IMM-v123-Control=250,039`, `GatedDeltaNet-Fair=250,278`, `CausalTF-RoPE-Fair=250,246`
  - `M_1M`: `IMM-DualSpeed=1,000,710`, `IMM-Standard=1,000,710`, `GatedDeltaNet-Fair=999,254`, `CausalTF-RoPE-Fair=999,174`
  - `L_4M`: `IMM-DualSpeed=4,000,134`, `IMM-Standard=4,000,134`, `GatedDeltaNet-Fair=4,001,478`, `CausalTF-RoPE-Fair=4,001,286`
  - `XL_10M`: `IMM-DualSpeed=10,004,486`, `IMM-Standard=10,004,486`, `GatedDeltaNet-Fair=9,994,326`, `CausalTF-RoPE-Fair=10,004,742`
- **Live C3 muP (`cuda:0`, `n_probe_seeds=16`):**
  - DualSpeed max spread: `10.74% <= 12.0%` (`10.7354%`), Standard max spread: `10.10% <= 12.0%` (`10.1029%`), `saturated_heads_total=0`.
  - Honest Stage-0 hard-stop match: `XL_10M init_a_0_L0_minus_L1 = 0.0457 < 0.05` (and recorded Probe 5b DualSpeed `corpus_dead_slots_frac = 0.1875 > 0.125`, `err_unwritten_or_evicted_frac = 0.0000`).
- **Stage-0 Boundary Integrity:** `v1_35_linear_key_results/` contains only `kernel_self_test_v135.json`; `v1_35_linear_key_ckpts/` contains only `baseline_sha256_manifest.json`; `public/data/v1_35_linear_key_scaling/` contains only `napkin_probes_1_35.json` and `stage0_revision_ledger.json`.

---

## 4. Frozen Artifact SHA-256 Lock

| File | Bytes | SHA-256 |
| --- | ---: | --- |
| `python/imm_v1_35_scaling/__init__.py` | 1510 | `94a90e84485d47ffb3899ff643dfb847fdfddf652177874c95a8347de652af14` |
| `python/imm_v1_35_scaling/baselines_1_35.py` | 49724 | `ecf1f706fdaa23f9e0daf7d6df5bec1895d5d6985f707a95685d99f6a500dd42` |
| `python/imm_v1_35_scaling/datasets_1_35.py` | 15910 | `c68f08728a3ca042c4173acf59f241eaaa2b21ff08a68a86c5dcd359cfcd4ab6` |
| `python/imm_v1_35_scaling/diagnostics_1_35.py` | 58010 | `094ce9f26b8bd3759f2ff85ba9717bf5138eafe0912ed95c8e055155c3117558` |
| `python/imm_v1_35_scaling/micro_pools_1_35.py` | 62413 | `a90da4c26e4acde1b3bf7c6c43e5c9229c9ec8aa5c836a66ed59e252a56596eb` |
| `python/imm_v1_35_scaling/models_1_35.py` | 81088 | `ce301223bf53651bdf7cee2969a895f67e3fd6d7d6f23bce8728db7a7c4dfa4b` |
| `python/imm_v1_35_scaling/napkin_probes_1_35.py` | 87772 | `dd07be7aa6bb063573b4cde37698726d5a6d527062e5b4ab4a030766f54c0527` |
| `python/imm_v1_35_scaling/pool_jobs_1_35.py` | 3493 | `01f2e9f537dc3d336a41a837368da7d76fc41016747151a985e48337b6ff04a0` |
| `python/imm_v1_35_scaling/gates.json` | 6382 | `78a0d5d72d37f81832a5095f7348102cb4d87c305d15339d0828ea45207f5fad` |
| `python/imm_kernels/persistent_cabinet_v135_cuda.py` | 267527 | `919dc7ce78d23464a3085e3e2efe33ca634d4e8ae43b136c1e68e401f4ce20cc` |
| `public/data/v1_35_linear_key_scaling/stage0_revision_ledger.json` | 3832 | `03fa7f6878d2870cc520c128bf6284bd2ea6183ffb7228d5fc309016ac985605` |
| `public/data/v1_35_linear_key_scaling/napkin_probes_1_35.json` | 179185 | `e10d8c6a8c4f80a4a6bb975e8d8179b8b9ebdbfeddfb2c4b5c17570a63d7306b` |
