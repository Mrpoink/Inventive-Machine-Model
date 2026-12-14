# IMM v1.37 Gate-0 Independent Adversarial Audit (`1.37.0-audit`)

- **Verdict:** `POST_STAGE0_AUDIT=VERIFIED_CLEAN`
- **spec_diff_violations:** `0`
- **failures:** `0`
- **Stage-0 Decision:** `infra_stage0_pass=False`, `unification_stage0_pass=False`, `scaling_stage0_pass=True`, `stage1_unlocked=False`, `funnel_decision=STAGE0_HARD_STOP`, `triage_classification=ARCHITECTURAL_HARD_STOP` (`code_wiring_bugs=0`, `1/3` rev `rev_0`, `747.390s <= 900.0s`)
- **Governance:** `public_beat_claim=False`, `is_general_model=False`, `val_only_zero_test_access=True`
- **Audit Script:** [verify_v1_37_0_stage0.py](file:///home/mrpoink/Projects/CPA/.worktrees/v1.37-fused-4bank-latency-10m-scaling/python/verify_v1_37_0_stage0.py)
- **Audit JSON:** [verify_v1_37_0_stage0.json](file:///home/mrpoink/Projects/CPA/.worktrees/v1.37-fused-4bank-latency-10m-scaling/public/data/verify_v1_37_0_stage0.json)
- **Execution Log:** `/tmp/imm_1_37_gate0.log`

---

## 1. Determinism, Baseline & Data Integrity

| Check | Result | Observed Value |
| --- | --- | --- |
| Determinism env | PASS | `CUBLAS_WORKSPACE_CONFIG=:4096:8`, `TRITON_DEFAULT_FP_FUSION=1`, `PYTHONHASHSEED=0`, `PYTHONDONTWRITEBYTECODE=1`, `OMP/MKL/OPENBLAS/VECLIB/NUMEXPR=1` |
| IEEE FP32 & Determinism | PASS | `matmul.allow_tf32=False`, `cudnn.allow_tf32=False`, `deterministic_algorithms=True`, `STD_DDOF=1`, `ddof1_ast_ok=True` |
| Baseline SHA-256 manifest | PASS | `370/370` matched (`0` mismatches, `0` missing), `v1.36` parity `True` (`diffs=0`), `v1.35` parity `True`, `0` dirty tracked files |
| Dataset shards | PASS | `449/449` SHA-256 & byte-size matched |
| PG-19 distractors | PASS | `2,900` total (`2,465` train + `435` val, `0` overlap) |
| Hyperparam SHA-256 lock | PASS | `sha256(gates.json) == pre_rev0_hyperparam_sha256 == 0443abcffb0f57fbc08b413fcafb39cf55d51c0458ccd940143a70f97923bbfb` (`rev_0` only, `0` tuning) |

---

## 2. AST Purity, Gate-0 Interlock & Spec-Diff (`spec_diff_violations = 0`)

| Check | Status | Verification Evidence |
| --- | --- | --- |
| Zero-scaffold / oracle / `Op2` / `p_l0_bypass_drop` | PASS | `kernel_ast=0`, `models_ast=0`, `pkg_unexp=0`, `op2_absent=True`, `p_l0_bypass_drop=0.0`, `shared_layer_unified=True`, `register_forward_pre_hook` + `torch.equal` (`S_250k..XL_10M` & `Core_88k`, `train` & `eval` `L1_in == L0_out`, `residual_base=None`), `a_t.detach()` only in `compute_aux_mse_v137` (`L0=0.15, L1=0.0`), `zero_test_access_stage0=True`, `zero_eager_training=True`, live negative-logit `BayesCal-Dir` monotonicity PASS |
| `(a)` Pools `2A/2B` seeds & no `seed=209` on test | PASS | `gates.json` `funnel_seeds=stage2_seeds=[51..60]` (`N=10`), `repeat_seed_stage1=repeat_seed_stage2=repeat_seed=51`; AST of `micro_pools_1_37.py` & `pool_jobs_1_37.py` bans `seed=209`; live `run_pool_seed(..., seed=209)` and `run_single_job(..., seed=209)` raise `ValueError` for `1A/1B/1C/2A/2B` |
| `(b)` No `0.10x` `kv_wz` LR choke & `std=0.05` init | PASS | AST of `build_mup_optimizer_v137` has zero `kv_wz` choke / `0.10` multiplier; live 5-tier optimizer assigns `kv_wz.weight` and `kv_wz_read.weight` exact `lr_base`; `XL_10M` sample stds: `kv_wz=[0.0492, 0.0493]`, `kv_wz_read=[0.0509, 0.0502]` |
| `(c)` No `0.02` post-init overwrite loop in `IMMCoreV137Model` | PASS | AST of `IMMCoreV137Model.__init__` confirms zero `0.02` / `named_parameters()` overwrite after `layer.post_init_layer()`; live `Core_88k` post-init scales preserved |
| `(d)` `eta_k = (1.02f * g) / (g + 0.02f)` & Dual-GPU FP64 Parity | PASS | Verified across `_reference_cabinet_v136_head` + 4 CUDA sites + `0.0204f/(g+0.02)^2` adjoint + `rho_persist` fade (`DualSpeed L0 tau=48.0`, `1.0` elsewhere) across `r_ops in (8, 10)`; `cuda:0` (NVIDIA GeForce RTX 5070: `fwd=5.186e-06`, `rel=1.328e-05`, `rep=0.0`), `cuda:1` (NVIDIA GeForce RTX 3060: `fwd=5.186e-06`, `rel=1.429e-05`, `rep=0.0`) |
| `(e)` Thresholds NOT loosened (`Probe 2`, `3`, `5b`) | PASS | `Probe 2`: `n_probe_seeds=16`, `max_spread < 12.0%`, `saturated_heads_total == 0`, `init_a0_gap >= 0.05`, `mean_at_gap >= 0.10`; `Probe 3`: `<= 155.0 / 52.0 ms/q` + A/B `fwd <= 1e-5`, `grad <= 3e-5`, `0` 5D step tensors; `Probe 5b`: `err_unwritten <= 0.50`, `corpus_dead <= 0.125`, `val_short >= 0.485`, `a_fact_L1 >= 0.25`, `a_dist_L1 <= 0.20`, `a_diff_L1 >= 0.18` |
| `(f)` `_require_stage0_unlocked` mechanical interlock | PASS | AST + live `tmp` tests across BOTH `micro_pools_1_37.py` and `pool_jobs_1_37.py` confirm locked ledger, missing JSON, `FAILED`, `spec_diff_violations=1`, `False` bool spoof, `'0'` str spoof, and `None` all raise `RuntimeError`, allowing only `VERIFIED_CLEAN` + `spec_diff_violations==0` |
| `(g)` `2,004 B`/head SPD8 `lam_utri` + 4D `v0_seq` | PASS | Lossless `pack_spd8_upper`/`unpack_spd8_upper` roundtrip `max_diff=0.0`, grad diff `0.0`; `state_T[6]` is `lam_utri [..., 36]` (`144 B/head`), `o1_byte_diff=0` across `T=64..32768`; zero 5D `v0_ops` allocation; 4D `v0_seq` FP32 parity `<= 1e-6` across `S_250k..XL_10M` |
| `(h)` `DualSpeed` & `Standard` preset `b_open`/`rho_persist` | PASS | `DualSpeed_L0`: `b_open=0.75`, `rho_persist=exp(-bs/48)`; `DualSpeed_L1`: `b_open=0.35`, `rho_persist=1.0`; `Standard`: `b_open=0.25`, `rho_persist=1.0`; live models match `True` |
| `(i)` Authentic model-signature audit | PASS | Mechanical regex + alias scan across `VERIFY_V1_37_STAGE0.md`, `napkin_probes_1_37.json`, `stage0_revision_ledger.json`, `baseline_sha256_manifest.json`, and `verify_v1_37_0_stage0.json` (`violations=0`) |
| `(j)` 5D-Free 4-Bank Fusion + 135-way GEMM | PASS | Live `TorchDispatchMode` `all_5d_step_tensors_count=0` (`eval()` & `train()` across `S_250k..XL_10M`), `atomicAdd=0`, `bwd_static_smem=0`, `bwd_dynamic_smem_c16=42944 <= 49152 B`, deterministic `[B, H, ...]` bank-grad reduction (`repeat_diff=0.0`), 135-way GEMM parity PASS, `probe3.latency_ab_vs_unfused` schema verified |
| `(k)` Smooth `(-3, +3)` `z_slot` & `DualSpeed_L0 gamma_vip == 3.00` | PASS | AST-clean `_smooth_bounded_z_slot` verified live on balanced extreme inputs `±1000` inside `(-3, +3)` (`mean=0.0`), unit slope `1.000000` at `z_c=0` (`z_b` in `(-3,+3)` & span `<6.0` on skewed inputs); `DualSpeed_L0` frozen `gamma_vip=3.00`, `b_open=0.75`, `theta_vip=None`, `gamma_vip_trainable=False`, `b_bar=-8.0` (`DualSpeed_L1` & `Standard` unchanged) |

---

## 3. Live Dual-GPU Kernel, O(1) State, Iso-Param, C3 muP & Stage-0 Hard-Stop

- **O(1) State Bytes (`2004 * H * L`, `byte_diff=0`):** `Core_88k=4008`, `S_250k=8016`, `M_1M=16032`, `L_4M=24048`, `XL_10M=32064`.
- **5-Tier Iso-Param (`±3%`, `d_ff >= d_model`, `pos_emb=0`, `ZeroParam=0`):**
  - `Core_88k`: `IMM-DualSpeed-Core=87,998`, `IMM-Standard-Core=87,998`, `J2-Ref=88,317`, `GatedDeltaNetCoreSnapModel=88,153`, `CausalTFRoPECoreSnapModel=88,137`
  - `S_250k`: `IMM-DualSpeed=249,990`, `IMM-Standard=249,990`, `IMM-v123-Control=250,039`, `GatedDeltaNet-Fair=250,278`, `CausalTF-RoPE-Fair=250,246`
  - `M_1M`: `IMM-DualSpeed=1,000,710`, `IMM-Standard=1,000,710`, `GatedDeltaNet-Fair=999,254`, `CausalTF-RoPE-Fair=999,174`
  - `L_4M`: `IMM-DualSpeed=4,000,134`, `IMM-Standard=4,000,134`, `GatedDeltaNet-Fair=4,001,478`, `CausalTF-RoPE-Fair=4,001,286`
  - `XL_10M`: `IMM-DualSpeed=10,004,486`, `IMM-Standard=10,004,486`, `GatedDeltaNet-Fair=9,994,326`, `CausalTF-RoPE-Fair=10,004,742`
- **Live C3 muP (`cuda:0`, `n_probe_seeds=16`, PASS):** DualSpeed max spread `9.7695% < 12.0%`, Standard max spread `10.1571% < 12.0%`, `saturated_heads_total=0`; tier `init_a_0_L0_minus_L1`: `S_250k=0.1095`, `M_1M=0.1118`, `L_4M=0.1199`, `XL_10M=0.0877` (all `>= 0.05`, matching recorded `Probe 2`).
- **Honest Stage-0 Hard-Stop Ledger (`rev_0`, `747.390s <= 900.0s`):**
  - **Passed:** `Probe 1A` (4,096-step zero-drift + 16-step fade), `Probe 2` (DualSpeed `9.77% < 12.0%`), `Probe 4A` (`best_val_acc=0.9922`), `Probe 5b` (`DualSpeed val_short=0.5100`, `a_fact_L1=0.5066`, `a_dist_L1=0.0814`, `a_diff_L1=+0.4253`, `corpus_dead_slots_frac=0.0000`, `active_write_dead_slots_frac=0.0000`, `err_unwritten=0.1701`, 3-bucket sum `== 1.0`).
  - **Honestly Failed:** `Probe 1B` (`2.58e-05 > 1e-5` on `mu0`, `cos=0.99999988`) & `Probe 3` (`M_1M/L_4M/XL_10M` train rel grad `4.44e-5 / 7.38e-4 / 1.66e-3 > 3e-5` vs unfused, `abs <= 2.15e-7`, `cos >= 0.99999988`, `fwd <= 9.89e-6 <= 1e-5`; RTX 3060 32k `B1=128.14ms/q <= 155.0`, `B4=41.10ms/q <= 52.0`).
- **Stage-0 Boundary Integrity:** `v1_37_fused_latency_results/` files=`[]`, `v1_37_fused_latency_ckpts/` files=`[]`, `public/data/v1_37_fused_latency_scaling/` files=`['baseline_sha256_manifest.json', 'napkin_probes_1_37.json', 'stage0_revision_ledger.json']` (`0` Stage-1/2 checkpoints or pool artifacts).

---

## 4. Frozen Artifact SHA-256 Lock

| File | Bytes | SHA-256 |
| --- | ---: | --- |
| `public/data/v1_37_fused_latency_scaling/baseline_sha256_manifest.json` | 142283 | `f4d13d1c82e3f25d74bb32b222f7d3662af56c43417e94c2408694b6a2572754` |
| `public/data/v1_37_fused_latency_scaling/napkin_probes_1_37.json` | 195275 | `62906aa95cd253e43312d7089aa4ed1c697e3c9c55e90404e33b9e99f0dff8af` |
| `public/data/v1_37_fused_latency_scaling/stage0_revision_ledger.json` | 4545 | `c07a7e30b3a7a4d05c6b92e721dc52f703571eb077fa86fe42d02a03f66f1c56` |
| `python/imm_kernels/persistent_cabinet_v137_cuda.py` | 317479 | `648abf0027133ab913779908a3961e3941f0a3be841ce85f3777a6337e9d5b12` |
| `python/imm_v1_37_scaling/__init__.py` | 1606 | `c84d8ccf2be1caa79574d6fbbd49074c057dc766ea99a397e24f66c5551a7294` |
| `python/imm_v1_37_scaling/baselines_1_37.py` | 49724 | `d03869b63ef4aad8ebc49a272fd12a4585818d7dd2d371dd7e19971800049e11` |
| `python/imm_v1_37_scaling/datasets_1_37.py` | 15910 | `f6ec628c46a5cd061e6724e25ea728df71a1d2cb474c688f9c5a4573c0ba636c` |
| `python/imm_v1_37_scaling/diagnostics_1_37.py` | 58798 | `3bffc1bca25e25cf6da830980a8bef9e5548428c26a3daba9b55e4e793cf3cc9` |
| `python/imm_v1_37_scaling/gates.json` | 6394 | `0443abcffb0f57fbc08b413fcafb39cf55d51c0458ccd940143a70f97923bbfb` |
| `python/imm_v1_37_scaling/micro_pools_1_37.py` | 63020 | `5666ce11eb8d7ab72740172caa874a6dca1e6237456f143a5aef22f1492d43e1` |
| `python/imm_v1_37_scaling/models_1_37.py` | 95699 | `748b3906abbb009f48c9613372dad54ddea732e2dae63f12c82f80cdc83c903a` |
| `python/imm_v1_37_scaling/napkin_probes_1_37.py` | 107002 | `c2fe34da8315b0b77c95aa3fb5fe82d7aa1fb5f68010bbe94feec85c65b0d4c0` |
| `python/imm_v1_37_scaling/pool_jobs_1_37.py` | 3719 | `a79408cc1207f8e9544f9846ff5cdcb5a8c81ece12d03e7e40e8ae1aed7c4e97` |

---

## Model Signatures

- **Worktree / Baseline Manifest:** `Gemini 4 Hydrogen High (gemini-4-hydrogen-tiered-high)`
- **CUDA / Package / Stage-0 Probes:** `Gemini 4 Hydrogen XHigh (gemini-4-hydrogen-tiered-xhigh)`
- **Gate-0 Independent Verification Audit:** `Gemini 4 Hydrogen XHigh (gemini-4-hydrogen-tiered-xhigh)`
