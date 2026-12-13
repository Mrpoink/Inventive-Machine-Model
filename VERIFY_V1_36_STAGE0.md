# IMM v1.36 Gate-0 Independent Adversarial Audit (`1.36.0-audit`)

- **Verdict:** `POST_STAGE0_AUDIT=VERIFIED_CLEAN`
- **spec_diff_violations:** `0`
- **failures:** `0`
- **Stage-0 Decision:** `infra_stage0_pass=True`, `stage1_unlocked=False`, `funnel_decision=STAGE0_HARD_STOP`, `triage_classification=ARCHITECTURAL_HARD_STOP` (`code_wiring_bugs=0`, `1/3` rev `rev_0`, `711.825s <= 900.0s`)
- **Governance:** `public_beat_claim=False`, `is_general_model=False`, `val_only_zero_test_access=True`
- **Audit Script:** [verify_v1_36_0_stage0.py](file:///home/mrpoink/Projects/CPA/.worktrees/v1.36-dualspeed-2004b-10m-scaling/python/verify_v1_36_0_stage0.py)
- **Audit JSON:** [verify_v1_36_0_stage0.json](file:///home/mrpoink/Projects/CPA/.worktrees/v1.36-dualspeed-2004b-10m-scaling/public/data/verify_v1_36_0_stage0.json)
- **Execution Log:** `/tmp/imm_1_36_gate0.log`

---

## 1. Determinism, Baseline & Data Integrity

| Check | Result | Observed Value |
| --- | --- | --- |
| Determinism env | PASS | `CUBLAS_WORKSPACE_CONFIG=:4096:8`, `TRITON_DEFAULT_FP_FUSION=1`, `PYTHONHASHSEED=0`, `PYTHONDONTWRITEBYTECODE=1`, `OMP_NUM_THREADS=1` |
| IEEE FP32 & Determinism | PASS | `matmul.allow_tf32=False`, `cudnn.allow_tf32=False`, `deterministic_algorithms=True`, `STD_DDOF=1`, `ddof1_ast_ok=True` |
| Baseline SHA-256 manifest | PASS | `370/370` matched (`0` mismatches, `0` missing), `v1.35` parity `True` (`diffs=0`), `0` dirty tracked files |
| Dataset shards | PASS | `449/449` SHA-256 & byte-size matched |
| PG-19 distractors | PASS | `2,900` total (`2,465` train + `435` val, `0` overlap) |
| Hyperparam SHA-256 lock | PASS | `sha256(gates.json) == pre_rev0_hyperparam_sha256 == adf940227afec6471374843b553edea646500126ce19eb9a7a5b80add97fdf97` (`rev_0` only, `0` Bucket C tuning) |

---

## 2. AST Purity, Gate-0 Interlock & Spec-Diff (`spec_diff_violations = 0`)

| Check | Status | Verification Evidence |
| --- | --- | --- |
| Zero-scaffold / oracle / `Op2` / `p_l0_bypass_drop` | PASS | `kernel_ast=0`, `models_ast=0`, `pkg_unexp=0`, `op2_absent=True`, `p_l0_bypass_drop=0.0`, `shared_layer_unified=True`, `register_forward_pre_hook` + `torch.equal` (`S_250k..XL_10M` & `Core_88k`, `train` & `eval` `L1_in == L0_out`, `residual_base=None`), `a_t.detach()` only in `compute_aux_mse_v136` (`L0=0.15, L1=0.0`), `zero_test_access_stage0=True`, `zero_eager_training=True`, live negative-logit `BayesCal-Dir` monotonicity PASS |
| `(a)` Pools `2A/2B` seeds & no `seed=209` on test | PASS | `gates.json` `funnel_seeds=stage2_seeds=[51..60]` (`N=10`), `repeat_seed_stage1=repeat_seed_stage2=repeat_seed=51`; AST of `micro_pools_1_36.py` & `pool_jobs_1_36.py` bans `seed=209`; live `run_pool_seed(..., seed=209)` and `run_single_job(..., seed=209)` raise `ValueError` for `1A/1B/1C/2A/2B` |
| `(b)` No `0.10x` `kv_wz` LR choke & `std=0.05` init | PASS | AST of `build_mup_optimizer_v136` has zero `kv_wz` choke / `0.10` multiplier; live 5-tier optimizer assigns `kv_wz.weight` and `kv_wz_read.weight` exact `lr_base`; `XL_10M` sample stds: `kv_wz=[0.0492, 0.0493]`, `kv_wz_read=[0.0509, 0.0502]` |
| `(c)` No `0.02` post-init overwrite loop in `IMMCoreV136Model` | PASS | AST of `IMMCoreV136Model.__init__` confirms zero `0.02` / `named_parameters()` overwrite after `layer.post_init_layer()`; live `Core_88k` post-init scales preserved |
| `(d)` `eta_k = (1.02f * g) / (g + 0.02f)` & Dual-GPU FP64 Parity | PASS | Verified across `_reference_cabinet_v136_head` + 4 CUDA sites + `0.0204f/(g+0.02)^2` adjoint + `rho_persist` fade (`DualSpeed L0 tau=48.0`, `1.0` elsewhere); `cuda:0` (NVIDIA GeForce RTX 5070: `fwd=2.891e-06`, `rel=2.796e-05`, `rep=0.0`), `cuda:1` (NVIDIA GeForce RTX 3060: `fwd=2.891e-06`, `rel=1.541e-05`, `rep=0.0`) |
| `(e)` Thresholds NOT loosened (`Probe 2`, `3`, `5b`) | PASS | `Probe 2`: `n_probe_seeds=16`, `max_spread < 12.0%`, `saturated_heads_total == 0`, `init_a0_gap >= 0.05`, `mean_at_gap >= 0.10`; `Probe 3`: `<= 155.0 / 52.0 ms/q`; `Probe 5b`: `err_unwritten <= 0.50`, `corpus_dead <= 0.125`, `val_short >= 0.485`, `a_fact_L1 >= 0.25`, `a_dist_L1 <= 0.20`, `a_diff_L1 >= 0.18` |
| `(f)` `_require_stage0_unlocked` mechanical interlock | PASS | AST + live `tmp` tests across BOTH `micro_pools_1_36.py` and `pool_jobs_1_36.py` confirm locked ledger, missing JSON, `FAILED`, `spec_diff_violations=1`, `False` bool spoof, `'0'` str spoof, and `None` all raise `RuntimeError`, allowing only `VERIFIED_CLEAN` + `spec_diff_violations==0` |
| `(g)` Upgrade `2,004 B`/head SPD8 `lam_utri` + 4D `v0_seq` | PASS | Lossless `pack_spd8_upper`/`unpack_spd8_upper` roundtrip `max_diff=0.0`, grad diff `0.0`; `state_T[6]` is `lam_utri [..., 36]` (`144 B/head`), `o1_byte_diff=0` across `T=64..32768`; AST + `TorchDispatchMode` confirm zero 5D `v0_ops [B,H,T,8,32]` allocation; 4D `v0_seq` FP32 parity `<= 1e-6` across `S_250k..XL_10M` |
| `(h)` Upgrade `DualSpeed_L0` config | PASS | `DualSpeed_L0`: `b_open=0.75`, `gamma_vip=1.50`, `theta_vip=None`, `gamma_vip_trainable=False`, `b_bar=-8.0` frozen; `DualSpeed_L1` `b_open=0.35`, `Standard` `b_open=0.25`; live models match `True` |
| `(i)` Authentic model-signature audit | PASS | Mechanical regex + alias scan across `VERIFY_V1_36_STAGE0.md`, `napkin_probes_1_36.json`, `stage0_revision_ledger.json`, `baseline_sha256_manifest.json`, and `verify_v1_36_0_stage0.json` (`violations=0`) |

---

## 3. Live Dual-GPU Kernel, O(1) State, Iso-Param, C3 muP & Stage-0 Hard-Stop

- **O(1) State Bytes (`2004 * H * L`, `byte_diff=0`):** `Core_88k=4008`, `S_250k=8016`, `M_1M=16032`, `L_4M=24048`, `XL_10M=32064`.
- **5-Tier Iso-Param (`±3%`, `d_ff >= d_model`, `pos_emb=0`, `ZeroParam=0`):**
  - `Core_88k`: `IMM-DualSpeed-Core=87,998`, `IMM-Standard-Core=87,998`, `J2-Ref=88,317`, `GatedDeltaNetCoreSnapModel=88,153`, `CausalTFRoPECoreSnapModel=88,137`
  - `S_250k`: `IMM-DualSpeed=249,990`, `IMM-Standard=249,990`, `IMM-v123-Control=250,039`, `GatedDeltaNet-Fair=250,278`, `CausalTF-RoPE-Fair=250,246`
  - `M_1M`: `IMM-DualSpeed=1,000,710`, `IMM-Standard=1,000,710`, `GatedDeltaNet-Fair=999,254`, `CausalTF-RoPE-Fair=999,174`
  - `L_4M`: `IMM-DualSpeed=4,000,134`, `IMM-Standard=4,000,134`, `GatedDeltaNet-Fair=4,001,478`, `CausalTF-RoPE-Fair=4,001,286`
  - `XL_10M`: `IMM-DualSpeed=10,004,486`, `IMM-Standard=10,004,486`, `GatedDeltaNet-Fair=9,994,326`, `CausalTF-RoPE-Fair=10,004,742`
- **Live C3 muP (`cuda:0`, `n_probe_seeds=16`, PASS):** DualSpeed max spread `9.8610% < 12.0%`, Standard max spread `10.1029% < 12.0%`, `saturated_heads_total=0`; tier `init_a_0_L0_minus_L1`: `S_250k=0.1095`, `M_1M=0.1118`, `L_4M=0.1199`, `XL_10M=0.0877` (all `>= 0.05`, matching recorded `Probe 2`).
- **Honest Stage-0 Hard-Stop (`Probe 5b`):** DualSpeed `val_short_acc=0.5317`, `corpus_dead_slots_frac=0.15625 > 0.125`, `err_unwritten_or_evicted_frac=0.0107`, `3-bucket sum == 1.0`, `stage1_unlocked=False`, `funnel_decision=STAGE0_HARD_STOP`, `cum_gpu_wall_s=711.825s <= 900.0s`.
- **Stage-0 Boundary Integrity:** `v1_36_dualspeed_2004b_results/` files=`[]`, `v1_36_dualspeed_2004b_ckpts/` files=`[]`, `public/data/v1_36_dualspeed_2004b_scaling/` files=`['baseline_sha256_manifest.json', 'napkin_probes_1_36.json', 'stage0_revision_ledger.json']` (zero Stage-1/2 checkpoints or pool artifacts).

---

## 4. Frozen Artifact SHA-256 Lock

| File | Bytes | SHA-256 |
| --- | ---: | --- |
| `public/data/v1_36_dualspeed_2004b_scaling/baseline_sha256_manifest.json` | 140876 | `a34cdcf9a185b7741eb9a045d537013eaf664a4b1c28539d029a6f8d2a26498c` |
| `public/data/v1_36_dualspeed_2004b_scaling/napkin_probes_1_36.json` | 180731 | `bb9dafc73d35c8265775458924ca61f7bb7c603dd71ec7b7293966b450cc0e61` |
| `public/data/v1_36_dualspeed_2004b_scaling/stage0_revision_ledger.json` | 3939 | `b5c3e62bfb18fed57ce7b440bd79d73949489c0967b98af7473fda83c4de3eae` |
| `python/imm_kernels/persistent_cabinet_v136_cuda.py` | 283533 | `04b0f8459d0554416910d847edd69b48456daba7ba74cdad630ad4d30c4a6e01` |
| `python/imm_v1_36_scaling/__init__.py` | 1600 | `1229b715db8d22bb1bef00269f5c09cc4157db4ed812306ce8dcb5d32c71b50e` |
| `python/imm_v1_36_scaling/baselines_1_36.py` | 49724 | `0d6ff1f3e054ee31b14ab2594d5b6a269f9184bf7bcf8c765e0d1aef3bfda24b` |
| `python/imm_v1_36_scaling/datasets_1_36.py` | 15910 | `48f3d7002448e3a4211f2c5aaeaa68b14c6136d94079e5de06d0f7d19b051087` |
| `python/imm_v1_36_scaling/diagnostics_1_36.py` | 58295 | `87d5e43bfdd0eac22aea561c0596d3182c888f708d6124dfabd812ca2b125c39` |
| `python/imm_v1_36_scaling/gates.json` | 6402 | `adf940227afec6471374843b553edea646500126ce19eb9a7a5b80add97fdf97` |
| `python/imm_v1_36_scaling/micro_pools_1_36.py` | 62856 | `27abfd5a26e6500fcbcf530ff2fe526ebfc661f06fad5e447d8a3503e6c57581` |
| `python/imm_v1_36_scaling/models_1_36.py` | 82809 | `a62dc81f59e91ab7f3fa4843a7d66fd09534eddfc86cc0c58546f3afdb381cd8` |
| `python/imm_v1_36_scaling/napkin_probes_1_36.py` | 90105 | `838e7af69f7d8944ed17374c0e21104b674bac5260dfa530aad267b7cc4fa569` |
| `python/imm_v1_36_scaling/pool_jobs_1_36.py` | 3493 | `e8617f887b67ccad97ce9bf4f672f0c9d82ba4bc2c14caa780039e449d57fe4d` |

---

## Model Signatures

- **Planning:** `Gemini 4 Neon (gemini-4-neon-high)`
- **Orchestrator:** `Gemini 4 Hydrogen (gemini-4-hydrogen-high)`
- **Worktree / Baseline Manifest:** `Gemini 4 Hydrogen High (gemini-4-hydrogen-tiered-high)`
- **CUDA / Package / Stage-0 / Gate-0 Independent Verification Audit:** `Gemini 4 Hydrogen XHigh (gemini-4-hydrogen-tiered-xhigh)`
- **Runtime Resolution Note:** `invoke_subagent Model="pro" resolved in the runtime transcript to gemini-4-hydrogen-tiered-xhigh`
