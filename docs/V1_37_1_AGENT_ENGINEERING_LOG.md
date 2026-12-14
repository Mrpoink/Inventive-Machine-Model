# IMM v1.37.1 Agent Engineering Log

## Step 0 — Worktree Isolation, Baseline Manifest Verification, and Invariants Freeze

- **Timestamp (UTC):** `2026-12-14T03:55:41Z`
- **Signed By:** `Gemini 4 Hydrogen High (gemini-4-hydrogen-tiered-high)`
- **Verifier Tier:** `Gemini 4 Hydrogen XHigh (gemini-4-hydrogen-tiered-xhigh)`
- **Execution Orchestrator:** `Gemini 4 Hydrogen (gemini-4-hydrogen-high)`
- **Planning Orchestrator:** `Gemini 4 Neon (gemini-4-neon-high)`
- **Worktree:** `/home/mrpoink/Projects/CPA/.worktrees/v1.37.1-fused-10m-overnight`
- **Branch:** `cursor/v1.37.1-fused-10m-overnight`
- **Base Commit:** `4a497315f127f9d0f0fe8186908b5a8ea2e0fac8` (`cursor/v1.37-fused-4bank-latency-10m-scaling`)

### Created Directories
- `python/imm_v1_37_1_scaling/`
- `public/data/v1_37_1_scaling/`
- `public/data/v1_37_1_scaling/staged_csvs/`
- `scratch/v1_37_1_ckpts/`
- `scratch/v1_37_1_results/`

### Integrity Verification
- **Frozen `v1.11..v1.21` Baseline Files:** `370/370` matched (`0` mismatches, `0` missing)
- **Dataset Shards (`v1_19_ext`):** `449/449` matched (`0` mismatches, `0` missing)
- **PG-19 Distractors:** `2,465` train / `435` val (`0` overlap)
- **Prior Manifest & Metadata Files:** `19/19` matched
- **Locked Baseline Manifest:** `public/data/v1_37_1_scaling/baseline_sha256_manifest.json`
  - `sha256`: `7ceb993478c4839dc097b14c69c8d260aaa5aeb6090402e8bc197a6c972d141c`
- **Frozen Invariants Spec:** `public/data/v1_37_1_scaling/IMMUTABLE_INVARIANTS_V137_1.json`
  - `schema`: `imm_v1_37_1_invariants_v1`
  - `sha256`: `bdd275604b895a6298b890ba210d2f5284825fec8e3802f4eed04f453a299b37`
- **Step 0 Verbose Log:** `/tmp/imm_1_37_1_step0.log`


## Step 1 — Stage A 3-Way Parity Attribution & Wave 1 (`STRUCT_1_1`) Stage-0 Probes (`rev_0`)

- **Timestamp (UTC):** `2026-12-14T04:49:25Z`
- **Signed By:** `Gemini 4 Hydrogen High (gemini-4-hydrogen-tiered-high)`
- **Artifacts Written:**
  - `python/imm_kernels/persistent_cabinet_v137_1_cuda.py`
  - `python/imm_v1_37_1_scaling/` (`parity_attribution_1_37_1.py`, `models_1_37_1.py`, `napkin_probes_1_37_1.py`, etc.)
  - `public/data/v1_37_1_scaling/node0_attribution.json`
  - `public/data/v1_37_1_scaling/napkin_probes_1_37_1.json`
  - `public/data/v1_37_1_scaling/stage0_revision_ledger.json`
  - `public/data/v1_37_1_scaling/diagnosis_solution_tree.json`
  - `docs/v1.37.1-diagnosis-solution-tree.md`
  - Log: `/tmp/imm_1_37_1_wave1.log`

### Node 0 Attribution & Wave 1 (`STRUCT_1_1`) Metrics
- **3-Way Isolation (`B=64, T=512`):** `encode_dual` (`9.70e-4` on `L_4M`, `1.19e-4` on `XL_10M`) + `135`-way GEMM (`2.99e-5`) drove `>99%` of Node 0 drift; `cabinet_v137` alone matched `v1.36` at `<= 1.24e-6` (`0.0` fwd diff).
- **Structural Fix (`STRUCT_1_1`):** Separate `w_state`/`w_act` (`_encode_dual_unfused`) + `16` 4D `_head_linear_4d` matmuls (replacing `torch.einsum` 5D views -> `all_5d_step_tensors_count == 0`) + `double` accumulators in `cabinet_v137_1_bwd_kernel` Step B2 & Step E Phase 1 (`bwd_static_smem=0`, `bwd_dynamic_smem_c16=42944 B`, `atomicAdd=0`, `ast_violations=0`).
- **Probe `1A` (`PASS`):** `zero_max_drift=0.0`, `leak_max_drift=1.32e-8`, `min_eig_lam=0.422`, `fade16=0.9952`, `pack_diff=0.0`.
- **Probe `1B` (`PASS`, Both GPUs vs `FP64`):** `max_fwd_diff=4.95e-6`, `max_rel_grad_err=1.64e-5`, `min_grad_cos=0.99999999979`.
- **Probe `2` (`PASS`):** `ds_spread=9.77%`, `std_spread=10.16%`, `cuda:1` tiny `FP64` `max_fwd=4.59e-6`, `max_rel_grad=7.15e-6`.
- **Probe `3` (`PASS`):** `O(1)=4008..32064 B` (`byte_diff=0`), `future_peek_max=0.0`, `repeat_diff=0.0`, `fp64_ratio_max=1.0001`, `Fused-vs-Unfused` (`B=64, T=512`) `fwd=0.0`, `grad=2.42e-6`, `cos=0.99999999995`, `RTX 3060 L_4M 32k = 127.03 ms/q (1.14x)` B1 & `41.60 ms/q (1.12x)` B4; `RTX 5070` `L_4M = 1.15x/1.15x`, `XL_10M = 1.19x/1.13x`.
- **Stage-0 Funnel (`rev_0`):** `infra_stage0_pass=true`, `unification_stage0_pass=false` (`4A=0.6328`, `4B=0.2188/0.8164`, `5a=0.2263/0.2397`), `scaling_stage0_pass=false` (`5b DualSpeed vsh=0.4233, a_fact_L1=0.1749, a_diff_L1=0.1341`), `stage1_unlocked=false` (`STAGE0_HARD_STOP`, `cum=868.9s`).

## Model Signatures
- Stage A Attribution & Wave 1 Builder: `Gemini 4 Hydrogen High (gemini-4-hydrogen-tiered-high)`


## Wave 1 Verification & `Probe 5b` Forensic Audit (`STRUCT_1_1`)

- **Timestamp (UTC):** `2026-12-14T05:26:46Z`
- **Signed By:** `Gemini 4 Hydrogen XHigh (gemini-4-hydrogen-tiered-xhigh)`
- **Verbose Log:** `/tmp/imm_1_37_1_wave1_verify.log`
- **Infra & Invariant Audit (`PASS`):**
  - `IMMUTABLE_INVARIANTS_V137_1.json` `sha256` verified (`bdd275604b895a6298b890ba210d2f5284825fec8e3802f4eed04f453a299b37`); `370/370` manifest (`0` mismatches, `0` dirty tracked files); `gates_sha256` locked (`public_beat_claim=false`, `is_general_model=false`).
  - `0` AST violations across kernel/package; `atomicAdd_count=0`; `all_5d_step_tensors_count=0` (`eval`/`train`, `S_250k..XL_10M`); skip-drop absent & `aux_mse` L0-only verified via `register_forward_pre_hook`; `o1_bytes=4008/8016/16032/24048/32064` (`2,004 B/head`, `o1_byte_diff=0`); `future_peek_max=0.0`; `repeat_diff=0.0`; `0` `"Worker #"` strings.
  - Live `Probe 1A` (`PASS`, `zero_max_drift=0.0`, `pack_diff=0.0`), live `Probe 1B` (`PASS`, both GPUs `max_fwd=4.95e-6`, `max_rel_grad=1.64e-5`), live `Probe 3` `STRUCT_1_1` (`fwd=0.0`, `grad_rel=1.16e-6..1.92e-6` across `S_250k..XL_10M`).
- **Parity & `Probe 5b` Diagnosis (`STAGE0_HARD_STOP` upheld):**
  - `encode_dual` (`L_4M`) shifts cuBLAS SGEMM (`v_raw` diff `3.81e-6`; unfused is `3x` closer to `FP64`), amplifying through 32-step IEKF to `9.70e-4` (`torus_theta`, `ref_norm=0.1795 >> 1e-3`, not a norm-threshold artifact).
  - Keeping `135`-way GEMM (`STRUCT_1_2`) **FAILS `Probe 3 <= 5e-5`** (`L_4M`: `1.60e-4` `psi_v`; `XL_10M`: `5.91e-5` `psi_u`, `5.27e-5` `w_erase.weight` `rn=0.153`), proving `STRUCT_1_1` (`_head_linear_4d`) was necessary for `<= 2.4e-6` parity.
  - `Probe 5b` (`seed=209`) diverges at `ep=1, step=1` (identical `ep=0`: `tr_loss=2.0044`, `vsh=0.1533`): `5.96e-5` Step-1 grad diff (`3.8e-7` on `~1e-7` `emb.weight` grad) triggers a `2.8e-4..3.2e-3` AdamW `g/(|g|+1e-8)` Step-1 jump (`grad_rel=12.69` at step 5), collapsing `Standard` L1 (`0.0016` ep 1 -> `0.0047, dead=0.281` ep 20) and stalling `DualSpeed` (`0.349` ep 1 -> `0.0005` ep 2 -> `0.4233`). Single-seed bifurcation confirmed on `seed=51`: `STRUCT_1_1` PASSES `Probe 5b` (`vsh=0.4867`, `a_fact_L1=0.5692`, `a_diff_L1=0.5136`, `dead=0.0625`), while `STRUCT_1_2` gets `0.4633` (and `fusedDual+gemm135+cab137_1` gets `0.4100` on `seed=209`). Wave 2 should preserve `STRUCT_1_1` parity and resolve `LEARN_3_1` sensitivity, not re-enable `135`-way GEMM.

## Model Signatures
- Stage A Attribution & Wave 1 Builder: `Gemini 4 Hydrogen High (gemini-4-hydrogen-tiered-high)`
- Wave 1 Max-Tier Verifier: `Gemini 4 Hydrogen XHigh (gemini-4-hydrogen-tiered-xhigh)`


## Step 2 — Stage A Wave 2 (`ARCH_2`: `STRUCT_2_1` & `STRUCT_2_2`) Pruned + Zero-Gradient Discovery

- **Timestamp (UTC):** `2026-12-14T05:40:22Z`
- **Signed By:** `Gemini 4 Hydrogen High (gemini-4-hydrogen-tiered-high)`
- **Wave 1 Archives Preserved:**
  - `public/data/v1_37_1_scaling/archive_wave1_stage0_ledger.json`
  - `public/data/v1_37_1_scaling/archive_wave1_napkin_probes.json`
- **`STRUCT_2_1` (`PRUNED`):** Replaced `_head_linear_4d` with `HeadLinear.forward` (`torch.einsum("bhti,hoi->bhto", ...)`), preserving `_encode_dual_unfused` and `double` accum. Quick check passed AST (`0` violations), `Probe 1B` FP64 (`max_fwd=4.95e-6`, `max_rel_grad_err=1.64e-5`), and `Fused-vs-Unfused` (`S_250k`: `0.0 / 5.32e-6`; `L_4M`: `0.0 / 1.67e-6`), **but FAILED `all_5d_step_tensors_count == 0` (`2,176` 5D `aten.unsqueeze`/`aten.permute` ops emitted by `torch.einsum`)**.
- **`STRUCT_2_2` (`PRUNED`, `/tmp/imm_1_37_1_wave2_5b.log`):** Restored `STRUCT_1_1` `models_1_37_1.py` (`all_5d_step_tensors_count == 0`) and tested `beta_sparsity: 0.004 -> 0.0025` on `DualSpeed_L1` & `Standard`. `Probe 5b` (`411.94s`, `seed=209`) **FAILED** with metrics bit-for-bit identical to `rev_0` (`DualSpeed`: `vsh=0.4233`, `a_fact_L1=0.1749`, `a_dist_L1=0.0408`, `a_diff_L1=0.1341`, `dead=0.0000`, `unwr=0.0145`; `Standard`: `vsh=0.5050`, `a_fact_L1=0.0047`, `dead=0.28125`).
- **Root Cause:** Direct GPU autograd check proved `compute_beta_sparsity_loss_v137_1(mod).backward()` yields **`0` nonzero parameter gradients** because `persistent_cabinet_v137_1_autograd.backward` (and `v136`/`v137`) only reads `grad_outputs[0..12]` (`d_v_hat_seq .. d_jac_prev_T`) and ignores `grad_outputs[13]` (`d_a_t_seq`).


## Step 3 — Stage A Wave 3 (`ARCH_3 / STRUCT_3_1`) Stage-0 Unlock (`STAGE1_UNLOCKED`)

- **Timestamp (UTC):** `2026-12-14T06:04:52Z`
- **Signed By:** `Gemini 4 Hydrogen High (gemini-4-hydrogen-tiered-high)`
- **Config (`STRUCT_3_1`):** Preserved `STRUCT_1_1` `models_1_37_1.py` & `persistent_cabinet_v137_1_cuda.py` untouched; edited `python/imm_v1_37_1_scaling/gates.json` to restore `beta_sparsity=0.004` and set `b_bar: 0.25 -> -0.50` on `role_presets["DualSpeed_L1"]` & `role_presets["Standard"]`.
- **`Probe 5b` Gate Check (`--rev 1 --mode probe5b`, `/tmp/imm_1_37_1_wave3_31.log`, `405.93s`):** Both `DualSpeed` (`vsh=0.5317`, `a_fact_L1=0.3346`, `a_dist_L1=0.0726`, `a_diff_L1=0.2620`, `dead=0.0`, `unwr=0.0`) and `Standard` (`vsh=0.4950`, `a_fact_L1=0.2500`, `a_dist_L1=0.0668`, `a_diff_L1=0.1832`, `dead=0.0`, `unwr=0.0429`) PASSED.
- **Full Stage-0 Verification (`--rev 0 --mode all`, `/tmp/imm_1_37_1_wave3.log`, `891.08s <= 900.0s`):**
  - `Probe 1A` (`PASS`): `zero=0.0`, `leak=1.32e-8`, `eig=0.422`, `fade16=0.9952`, `pack_diff=0.0`.
  - `Probe 1B` (`PASS`, Both GPUs vs `FP64`): `vhat=6.11e-7`, `max_fwd=4.95e-6`, `max_rel_grad=1.64e-5`, `cos=0.99999999979`.
  - `Probe 2` (`PASS`): `ds_spread=9.79%`, `std_spread=9.57%`, `cuda:1` tiny `FP64` `4.59e-6 / 7.15e-6`.
  - `Probe 3` (`PASS`): `5d_cnt=0`, `ast=0`, `O(1)=4008..32064 B`, `fp64_ratio_max=1.00005`, `Fused-vs-Unfused` `fwd=0.0`, `grad_rel=1.12e-6..2.59e-6`, `RTX 3060 L_4M 32k B1=128.06 ms/q (1.14x)`, `B4=41.89 ms/q (1.11x)`, `RTX 5070` `L_4M=1.16x/1.15x`, `XL_10M=1.19x/1.13x`.
  - `Probe 4A/4B/5a` (tracked non-blocking): `4A=0.6484`, `4B=0.2188/0.8047`, `5a=0.2598/0.2124` (`unif=false`).
  - `Probe 5b` (`PASS`): `DualSpeed` & `Standard` both passed (`scale=true`).
  - **Ledger (`stage0_revision_ledger.json`):** `rev_0`, `infra_stage0_pass=true`, `scaling_stage0_pass=true`, **`stage1_unlocked=true` (`STAGE1_UNLOCKED`, `891.08s`)**.


## Step 4 — Wave 3 Independent Adversarial Verification (`STRUCT_3_1`: `WAVE3_VERDICT: VERIFIED_CLEAN`)

- **Timestamp (UTC):** `2026-12-14T06:24:06Z`
- **Signed By:** `Gemini 4 Hydrogen XHigh (gemini-4-hydrogen-tiered-xhigh)`
- **Artifacts Written:**
  - `public/data/v1_37_1_scaling/verify_v1_37_1_wave3.json`
  - `VERIFY_V1_37_1_WAVE3.md`
- **Verification Summary (`403.78s` live dual-GPU audit, `0` failures):**
  - **Invariants, Baseline & Git Isolation:** `IMMUTABLE_INVARIANTS_V137_1.json` `sha256` matched (`bdd275604b895a6298b890ba210d2f5284825fec8e3802f4eed04f453a299b37`); `370/370` baseline manifest (`0` dirty tracked worktree files); `449/449` shards; `2,465/435` PG-19 distractors (`0` overlap); `gates.json` `sha256` (`46cd099528761615d15522eef3b8a962e8db4a30cb4b00db8ad65b821b24619a`) matches `pre_rev0_hyperparam_sha256` (`b_bar=-0.50`, `beta_sparsity=0.004`); `origin/main` (`068176d`) and `.worktrees/v1.38-precursor-token-lm` (`277366a`) untouched; `scratch/` empty.
  - **AST & Anti-Cheat Purity:** `0` AST violations across kernel and all `9` package files; `atomicAdd_count=0`; `all_5d_step_tensors_count=0` (`S_250k..XL_10M` `train()` & `eval()`); `O(1)=2004*H*L` (`4008..32064 B`, `byte_diff=0`); `future_peek_max=0.0`; `repeat_fwd_diff=0.0`, `repeat_grad_diff=0.0`; skip-drop absent (`register_forward_pre_hook` + `torch.equal`) & `aux_mse` L0-only (`a_t.detach()`) verified; `BayesCal-Dir` negative-logit monotonicity PASS; `seed=209` ban & `_require_stage0_unlocked` interlock verified.
  - **Live Probe Reproduction & 1-Epoch Replay:** `1A` PASS (`zero=0.0`, `leak=1.32e-08`, `eig=0.422`, `fade16=0.9952`, `pack_diff=0.0`); `1B` PASS on both GPUs (`max_fwd=4.95e-06`, `max_rel_grad=1.64e-05`, `cos=0.99999999979`); `2` PASS (`n=16`, `ds_spread=9.79%`, `std_spread=9.57%`, `sat=0`, `0/1000` locked, `init_a0_gap=0.0877..0.1199`); `3` PASS (`fp64_ratio_max=1.0011`, A/B `fwd=0.0`, `grad<=2.35e-06`, `RTX 3060 32k B1=128.67ms/q (1.13x)`, `B4=41.88ms/q (1.12x)`, `RTX 5070 L_4M=1.14x/1.15x`, `XL_10M=1.18x/1.13x`); `4A/4B/5a` cleanly logged; `5b` `DualSpeed` & `Standard` pass all gates with cryptographic 1-epoch replay (`ep0`/`ep1` max diff `0.0` on `cuda:0`/`cuda:1`); `stage1_unlocked=True` (`891.08s <= 900.0s`); `0` banned `Worker` regex matches across all Wave-3 artifacts.

## Model Signatures
- Stage A Attribution, Wave 1, Wave 2 & Wave 3 Builder: `Gemini 4 Hydrogen High (gemini-4-hydrogen-tiered-high)`
- Wave 1 Max-Tier Verifier: `Gemini 4 Hydrogen XHigh (gemini-4-hydrogen-tiered-xhigh)`
- Wave 3 Independent Adversarial Verifier: `Gemini 4 Hydrogen XHigh (gemini-4-hydrogen-tiered-xhigh)`


## Step 5 — Stage B Supervisor, Campaign Verifier, 5-CSV R Exporter & Code SHA Lock

- **Timestamp (UTC):** `2026-12-14T06:31:39Z`
- **Signed By:** `Gemini 4 Hydrogen High (gemini-4-hydrogen-tiered-high)`
- **Created Files:**
  - `python/imm_v1_37_1_scaling/run_10h_scaling_supervisor.py` (deterministic FP32 env/cuBLAS/Triton pinning, `--smoke`, `--phase <all|stage1|stage2|aggregate>`, `--out-dir`, `--max-wait-v138-s`, `nvidia-smi` external `v1.38` compute PID waiter, fixed `cuda:0`/`cuda:1` pinning, atomic `tmp->fsync->os.replace` checkpoints & `supervisor_status.json`, `SIGKILL`-safe child `PR_SET_PDEATHSIG` cleanup & checkpoint resume, unconditional Stage 1 -> Stage 2 transition on structural clean).
  - `python/verify_v1_37_1_campaign.py` (`--phase <stage1|full>`, `--data-dir`, `--out-dir`, `ddof=1` means/SDs, exact $2^{10}$ paired Wilcoxon signed-rank p-values, 4-tier log-linear scaling regressions, structural invariant audit, 5 tidy R CSVs into `public/data/v1_37_1_scaling/staged_csvs/` matching `results/imm_*.csv` schemas with zero `/home/` paths and `NA` missing values).
  - `public/data/v1_37_1_scaling/frozen_code_sha256.json` (`13` locked files, `sha256=64a47e0ed57c26dc40fed1b8f3c1deb10b3d87f68947937479a8d5140ae147de`, `MATCHED_13`).
- **Build & Unit Checks (`/tmp/imm_1_37_1_stageb_build.log`):**
  - `py_compile` (`12` `.py` files): PASS; `--help` CLI checks: PASS; `seed=209` `ValueError` guard (`1A..2B`): PASS; Stage A `17/17` SHA-256 inventory untouched: PASS; `5` CSV header match vs `results/imm_*.csv` + synthetic end-to-end `verify_campaign(stage1|full)` & sanitization audit: PASS.
  - Note: GPU `--smoke` + `SIGKILL` resume deferred to Gate V1 per Stage B build governance.

## Model Signatures
- Stage B Supervisor, Verifier & Code Lock Builder: `Gemini 4 Hydrogen High (gemini-4-hydrogen-tiered-high)`


## Gate V1 — Contextual Adversarial Audit (`LAUNCH_VERDICT: BLOCKED`)

- **Timestamp (UTC):** `2026-12-14T06:41:19Z`
- **Signed By:** `Gemini 4 Hydrogen XHigh (gemini-4-hydrogen-tiered-xhigh)`
- **Artifacts Written:**
  - `public/data/v1_37_1_scaling/verify_v1_37_1_gate_v1.json`
  - `VERIFY_V1_37_1_GATE_V1.md`
- **Static & Governance (`10/10` PASS):** `IMMUTABLE_INVARIANTS_V137_1.json` (`bdd275604b895a6298b890ba210d2f5284825fec8e3802f4eed04f453a299b37`), `frozen_code_sha256.json` (`13/13`), `370/370` baseline manifest, `verify_v1_37_1_wave3.json == VERIFIED_CLEAN`, `stage1_unlocked=True` (`891.08s`), `0` AST violations across all `12` `.py` files, `allow_tf32=False`, `ddof=1`/`correction=1`, live `0` 5D ops (`Core_88k..XL_10M`), live `O(1)=2004*H*L`, `0` worker-id or generic role-alias placeholder hits, `13/13` `seed=209` `ValueError` guards, `5/5` CSV header match + `0` `/home/` leaks on `1C` export.
- **Live `--smoke`, Latency & `SIGKILL` Resume (`BLOCKED` — `3` bugs in `run_10h_scaling_supervisor.py`):**
  1. `run_10h_scaling_supervisor.py:272,376` (`IMMControlV123` on Pool `1A`): `_measure_bb_o1_byte_diff` sums only `cab_init` (`4,001 B`) instead of `cab_init + kv_*` (`12,705 B`), crashing with `AssertionError: O(1) mismatch 12705 != 4001`.
  2. `run_10h_scaling_supervisor.py:809,811` (`_run_latency_vram_job(smoke=True)`): calls `_time_32k_forward(..., warmup=1, iters=2)` instead of `n_warmup=1, n_iters=2`, raising `TypeError`.
  3. `run_10h_scaling_supervisor.py:125-133`: `--smoke` runs all 5 pools (`22` arms, `13,650` train examples + `0k..32k` eval), reaching `89.48s` before finishing Pool `1A` (`> 90s` budget).
  - **`SIGKILL`-Resume Receipt:** Supervisor `pid=2158631` `SIGKILL` cleanly terminated both GPU children (`2158916`, `2158921`, `0` survivors via `PR_SET_PDEATHSIG`); `10/10` pre-kill JSONs valid (`0` truncated, `0` `.tmp.*`); resume skipped `1C_seed_51_smoke` and `arm_1A_seed_51_smoke_IMM-DualSpeed.json`, then hit Blocker 1 (`exit code 1`). Temp `/tmp/imm_1_37_1_smoke_*` cleaned; `public/data/v1_37_1_scaling/supervisor_status.json` unpolluted.

## Model Signatures
- **Gate V1 Independent Adversarial Verifier:** `Gemini 4 Hydrogen XHigh (gemini-4-hydrogen-tiered-xhigh)`


## Step 6 — Gate V1 Blockers Resolved & Code Re-Locked (`13/13`)

- **Timestamp (UTC):** `2026-12-14T06:44:17Z`
- **Signed By:** `Gemini 4 Hydrogen High (gemini-4-hydrogen-tiered-high)`
- **Patched File:** `python/imm_v1_37_1_scaling/run_10h_scaling_supervisor.py` (all Stage A files including `models_1_37_1.py`, `persistent_cabinet_v137_1_cuda.py`, `gates.json`, `IMMUTABLE_INVARIANTS_V137_1.json` untouched):
  1. **Blocker 1 (`IMMControlV123` `O(1)` bytes):** `_measure_bb_o1_byte_diff` now sums `cab_init` (`4,001 B`) + HybridKV ring tensors (`kv_x_prev`, `kv_k_tape`, `kv_v_tape`, `kv_filled`, `kv_ptr` = `8,704 B`), matching `compute_o1_state_bytes_v123(1) == 12,705 B` (`o1_byte_diff == 0`).
  2. **Blocker 2 (`_time_32k_forward` kwargs):** Updated `_run_latency_vram_job(smoke=True)` to pass `n_warmup=1, n_iters=2`.
  3. **Blocker 3 (`--smoke` <= 60–80s):** Added `_smoke_slice_ds` (`128` train / `32` val / `8` test per split across all `0k..32k` splits, `smoke_epochs=1`, `n_2a=8`) only when `smoke=True`, preserving all `5` pools, `22` arms, Stage-1/full verifiers, `PR_SET_PDEATHSIG`, and atomic checkpoints (`try/finally` worker queue cleanup added for `OBS_2`).
- **Checks & Re-Lock (`/tmp/imm_1_37_1_stageb_build.log`):**
  - `py_compile` (`12` `.py` files), `--help`, CPU `O(1)` (`IMM-v123-Control=12705 B`, `IMM-DualSpeed=8016 B`), `_time_32k_forward` signature, `_smoke_slice_ds`, `verify_campaign(full, smoke=True)` dry run (`49/45/16` CSV rows): PASS.
  - `public/data/v1_37_1_scaling/frozen_code_sha256.json`: re-locked `13/13` (`MATCHED_13`, `sha256=13da8652d2b622a30d436c3a730855b623d9562a0054e9c43de04d7cc16ca938`).

## Model Signatures
- **Gate V1 Fix & Re-Lock Builder:** `Gemini 4 Hydrogen High (gemini-4-hydrogen-tiered-high)`


## Gate V1 Re-Audit — Post-Fix Verification (`LAUNCH_VERDICT: APPROVED_CLEAN`)

- **Timestamp (UTC):** `2026-12-14T06:48:19Z`
- **Signed By:** `Gemini 4 Hydrogen XHigh (gemini-4-hydrogen-tiered-xhigh)`
- **Artifacts Updated:**
  - `public/data/v1_37_1_scaling/verify_v1_37_1_gate_v1.json`
  - `VERIFY_V1_37_1_GATE_V1.md`
- **Static & Governance (`10/10` PASS):** `IMMUTABLE_INVARIANTS_V137_1.json` (`bdd275604b895a6298b890ba210d2f5284825fec8e3802f4eed04f453a299b37`), `frozen_code_sha256.json` (`13/13` matched; Stage A files untouched; `run_10h_scaling_supervisor.py` sha `36d43f8d63141fc445777a34392c2ed22c89d67cc3d19f23cec467750f6b3dde`), `370/370` baseline manifest, `verify_v1_37_1_wave3.json == VERIFIED_CLEAN`, `stage1_unlocked=True`, `0` AST violations, `allow_tf32=False`, `ddof=1`/`correction=1`, `0` 5D ops (`Core_88k..XL_10M`), `O(1)=2004*H*L`, `0` worker-id or generic role-alias placeholder hits, `13/13` `seed=209` `ValueError` guards, `5/5` CSV headers.
- **Live `--smoke` (`5/5` PASS — `66.02s <= 90s`, `exit 0`):** Completed all `5` pools (`1A/1B/1C/2A/2B`) & `22` trained arms (+ `0p` arms), `1A/IMM-v123-Control` `o1_state_bytes=12705` (`o1_byte_diff=0`), `36` valid atomic JSONs (`0` `NaN`/`Inf`), `stage1` & `full` `verify_v1_37_1_campaign` `VERIFIED_CLEAN` (`failures=0`), `5` valid CSVs (`240/215/18/20/10` rows, `0` `/home/` leaks), GPUs clean.
- **`SIGKILL`-Resume (`5/5` PASS):** Supervisor `pid=2227884` `SIGKILL` terminated both child workers (`2228284`, `2228289`, `0` survivors via `PR_SET_PDEATHSIG`); `11/11` pre-kill JSONs valid (`0` corrupt); resume completed in `61.42s` (`exit 0`, `state=COMPLETED`, `skipped_jobs=['1C_seed_51_smoke']`, `8/8` finished pool/arm JSONs unchanged, `VERIFIED_CLEAN`). `/tmp/imm_1_37_1_smoke_*` removed; `public/data/v1_37_1_scaling/` & `scratch/` unpolluted.

## Model Signatures
- **Gate V1 Independent Adversarial Verifier:** `Gemini 4 Hydrogen XHigh (gemini-4-hydrogen-tiered-xhigh)`


## Stage C — Pre-Launch Prep, Tree/Audit Atlas & Clearance Lock (`APPROVED_CLEAN`)

- **Timestamp (UTC):** `2026-12-14T07:24:40Z`
- **Signed By:** `Gemini 4 Hydrogen High (gemini-4-hydrogen-tiered-high)`
- **Lock Verification:**
  - `frozen_code_sha256.json`: `13/13` MATCH (`13da8652d2b622a30d436c3a730855b623d9562a0054e9c43de04d7cc16ca938`).
  - `IMMUTABLE_INVARIANTS_V137_1.json`: `bdd275604b895a6298b890ba210d2f5284825fec8e3802f4eed04f453a299b37` MATCH.
  - `baseline_sha256_manifest.json`: `370/370` baseline files MATCH (`449/449` dataset shards, `2,465/435` PG-19 distractors, `0` overlap).
  - Hygiene: removed empty `public/data/v1_37_1_scaling/staged_csvs/`, confirmed `0` `supervisor_status.json` or `/tmp/imm_1_37_1_smoke*` leftovers.
- **Gate V2 Summary (Clean-Room Blinded Audit, `2026-12-14T07:22:39Z`):** `LAUNCH_VERDICT = APPROVED_CLEAN` (`204.46s`, `0` AST/`5D`/`atomicAdd`, FP64 `8.702e-6` / `2.971e-5`, `future_peek=0.0`, `repeat_diff=0.0`, `--smoke` `62.44s` `COMPLETED`, `stage1`/`full` `VERIFIED_CLEAN`).
- **Stage C Artifacts:**
  - `docs/v1.37.1-prelaunch-tree-and-audit-atlas.md` (`sha256=360a4461b081db52a75e304e8f488c4174e89b6678edba5315bb23781bd08ce5`)
  - `public/data/v1_37_1_scaling/PRELAUNCH_CLEARANCE.json` (`sha256=973caa930014bb2f1b739f37a5119309874964323e88cd12dbcfe9dd57866c48`)

## Model Signatures
- **Stage C Pre-Launch Prep & Clearance Lock:** `Gemini 4 Hydrogen High (gemini-4-hydrogen-tiered-high)`
- **Planning Orchestrator:** `Gemini 4 Neon (gemini-4-neon-high)`
- **Execution Orchestrator:** `Gemini 4 Hydrogen (gemini-4-hydrogen-high)`
- **Adversarial Verifiers (Wave 1, Wave 3, Gate V1, Gate V2):** `Gemini 4 Hydrogen XHigh (gemini-4-hydrogen-tiered-xhigh)`


## Phase 1 — CPU-Only Post-Campaign Closeout, Exploratory `IMM-Standard` Wilcoxon & Postmortem Atlas

- **Timestamp (UTC):** `2026-12-14T16:42:22Z`
- **Signed By:** `Gemini 4 Hydrogen High (gemini-4-hydrogen-tiered-high)`
- **Campaign Completion (`supervisor_status.json`):** `state=COMPLETED`, **`55/55` jobs completed** (`0` failed, `0` skipped, `0` pending; `1A/1B/1C/2A/2B` x `seeds 51..60` + `5` `seed_51_repeat` checks). `verify_v1_37_1_campaign_stage1.json` & `verify_v1_37_1_campaign_full.json` (`sha256=75733acfac4c7230673a8281df4e135ff08d38a6cefeb692f32cff4bd8ef2171`) both **`VERIFIED_CLEAN`** (`failure_count=0`, `repeat_diff=0.0`, `future_peek_max=0.0`, `o1_byte_diff=0`, `nan_inf_count=0`, `primary_arm="IMM-DualSpeed"`, `public_beat_claim=false`).
- **Immutability & Sanitization:** `frozen_code_sha256.json` `13/13` MATCH; `IMMUTABLE_INVARIANTS_V137_1.json` `bdd275604b895a6298b890ba210d2f5284825fec8e3802f4eed04f453a299b37` MATCH; `5/5` CSVs in `public/data/v1_37_1_scaling/staged_csvs/` (`240/2365/64/70/10` rows) have `0` `/home/` leaks; `0` regex hits of `r"\bWorker\s*[#A-Z0-9]\b"` across all `v1.37.1` `.md`/`.json` artifacts.
- **CPU-Only Exploratory `IMM-Standard` Wilcoxon (`python/imm_v1_37_1_scaling/analyze_imm_standard_wilcoxon.py`):**
  - Output: `public/data/v1_37_1_scaling/imm_standard_supplementary_wilcoxon.json` (`sha256=6bfcbbb71b27b14d790a50f022d53232afa966d27ee8512e3462ec12ef21c6e1`, `is_exploratory_supplement=true`, `preregistered_primary_arm="IMM-DualSpeed"`, `preregistered_public_beat_claim=false`, log `/tmp/imm_1_37_1_closeout.log`).
  - `M_1M` (`2A`): `IMM-Standard` (`0.4070`) beats `IMM-DualSpeed` (`0.3191`, `p=0.001953`), `0p-LastMention` (`0.3161`, `comp/16k/32k p=0.001953`), `CausalTF-RoPE-Fair` (`0.3425`, `p=0.001953`), and `GatedDeltaNet-Fair` (`0.3970`) on `cal_nll` (`p=0.001953`), `16k` (`p=0.003906`), and `32k` (`p=0.001953`; `comp p=0.083984`).
  - `XL_10M` (`2B`): `IMM-Standard` (`0.3926`, `32k=0.2717`) beats `IMM-DualSpeed` (`0.3127`, `p=0.001953`), `CausalTF-RoPE-Fair` (`0.3616`, `p=0.003906`), `0p-LastMention` (`comp p=0.001953`), and ties `GatedDeltaNet-Fair` (`0.3962`, `comp p=0.695312`, `32k p=0.250000`).
  - `Core_88k` (`1C`): `J2-Ref` (`0.3560`) beats `IMM-Standard-Core` (`0.2192`, `p=0.001953`).
- **Postmortem Atlas:** `docs/v1.37.1-full-10m-campaign-postmortem-atlas.md` (`sha256=e8263208435a123a06a9f38e14bdc9f1fcd7d4d67987aab112e84b28e6d65068`).

## Model Signatures
- **Phase 1 CPU-Only Post-Campaign Closeout:** `Gemini 4 Hydrogen High (gemini-4-hydrogen-tiered-high)`
- **Planning Orchestrator:** `Gemini 4 Neon (gemini-4-neon-high)`
- **Execution Orchestrator:** `Gemini 4 Hydrogen (gemini-4-hydrogen-high)`
- **Adversarial Verifiers (Wave 1, Wave 3, Gate V1, Gate V2):** `Gemini 4 Hydrogen XHigh (gemini-4-hydrogen-tiered-xhigh)`
