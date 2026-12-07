POST_POOL_AUDIT = VERIFIED_CLEAN
failures = 0
max_recompute_err = 0.0
repeat_gap = 0.0
Gate 1A = FAIL
Gate 1B = FAIL
Gate 1C = FAIL
stage2_unlocked = False
funnel_decision = KILL_SWITCH_1_HARD_STOP

# VERIFY v1.25.1 — Worker V Independent Micro-Pool, Live Kernel Parity & Kill-Switch 1 Audit

- **Verdict:** `VERIFIED_CLEAN` (`failures=0`, `stage2_unlocked=False`, `funnel_decision=KILL_SWITCH_1_HARD_STOP`)
- **Baseline Manifest:** `370/370` files SHA-256 bit-identical (`0` mismatches); `gate_sha256=bc7cc929143ac848eeccb55241c55114dfeb1cad85ecce1f8917d741bf6e1358` matched across all 33 seed JSONs; `0` tracked git modifications
- **AST Zero-Scaffold & Structural Unification (`persistent_cabinet_v125_cuda.py` + `imm_v1_25_homotopy/*.py`):** `8` files scanned (`0` violations total; `0` in `persistent_cabinet_v125_cuda.py`; `0` in `models_1_25.py`; `structural_unification_passed=True`; `18` detach locations audited; `1` diagnostic mask location audited)
- **Live Dual-GPU CUDA Parity (`verify_kernel_parity_v125`):**
  - `cuda:0` (`NVIDIA GeForce RTX 5070`): `max_fwd=3.28e-07`, `max_rel=9.44e-06`, `min_cos=1.00000000`, `repeat_diff=0.0`, `no_grad_ckpt_delta=0B`, `bwd_smem=20384B`, `T2048_L2=188.93ms`
  - `cuda:1` (`NVIDIA GeForce RTX 3060`): `max_fwd=3.28e-07`, `max_rel=9.23e-06`, `min_cos=1.00000000`, `repeat_diff=0.0`, `no_grad_ckpt_delta=0B`, `bwd_smem=20384B`, `T2048_L2=309.50ms`
- **Independent Full Recompute (`30` main seeds `51..60`):** `1069` summary leaves across `1A`, `1B`, `1C` matched (`max_recompute_err=0.0`, exact `2^10` Wilcoxon agreement `41/41`)
- **Repeat Determinism (`seed_51` vs `seed_51_repeat`):** `repeat_gap_strict_max=0.0` (`repeat_gap_builder_max=0.0`) across all 3 pools
- **Integrity & Zero-Leak Audits (`37` JSONs):** `nan_inf_count=0`, `oom_hits=0`, `future_peek_max=0.0`, `y_test_scramble_gap=0.0`, `o1_byte_diffs={'1A': 0, '1B': 0, '1C': 0}`, `o1_state_bytes={'1A': {'IMM-v125': [13312], 'IMM-v123-Control': [12705]}, '1B': {'IMM-v125': [39936]}, '1C': {'IMM-v125-Core': [6656], 'J2-Ref': [12705]}}`
- **Honesty Flags:** `public_beat_claim=False`, `is_general_model=False`

## Check-by-Check Summary

| # | Check | Status | Detail |
| --- | --- | --- | --- |
| C1 | Baseline SHA-256 manifest (370/370), git tracked cleanliness, gates honesty | **PASS** | verified=370/370 (expected=370), mismatches=0, git_dirty_tracked=0, gate_sha256=bc7cc929143a |
| C2 | AST Zero-Scaffold, structural unification & stat/JSON contract scan | **PASS** | scanned=8 files, violations=0, kernel_v=0, models_v=0, unified=True, detach_audited=18, mask_audited=1 |
| C3 | Live CUDA fwd+bwd parity test on GPU 0 (cuda:0) and GPU 1 (cuda:1) | **PASS** | cuda:0(NVIDIA GeForce RTX 5070): fwd=3.28e-07, rel=9.44e-06, cos=1.00000000, rep=0.0, nograd=0B, smem=20384B, T2048=188.93ms, cuda:1(NVIDIA GeForce RTX 3060): fwd=3.28e-07, rel=9.23e-06, cos=1.00000000, rep=0.0, nograd=0B, smem=20384B, T2048=309.50ms |
| C4 | Zero NaN/Inf (37 JSONs), Zero OOMs, Zero-Leak, O(1) Byte Diff == 0, gate_sha256 & Honesty | **PASS** | nan_inf=0, ooms=0, future_peek_max=0.0, y_test_scramble_gap=0.0, o1_byte_diffs={'1A': 0, '1B': 0, '1C': 0}, o1_bytes={'1A': {'IMM-v125': [13312], 'IMM-v123-Control': [12705]}, '1B': {'IMM-v125': [39936]}, '1C': {'IMM-v125-Core': [6656], 'J2-Ref': [12705]}}, issues=0 |
| C5 | Bitwise repeat determinism (seed_51 vs seed_51_repeat across 1A, 1B, 1C) | **PASS** | repeat_gap_strict_max=0.0, repeat_gap_builder_max=0.0, issues=0 |
| C6 | Independent full recompute of all 3 summary JSONs from 30 raw seeds (51..60) | **PASS** | leaves_compared=1069, max_recompute_err=0.0, wilcoxon_impl_agree=41/41, issues=0 |
| C7 | Napkin probes + Gate 1A/1B/1C scoring + Kill-Switch 1 certification | **PASS** | napkin_ok=True, Gate1A=FAIL, Gate1B=FAIL, Gate1C=FAIL, stage2_unlocked=False, funnel_decision=KILL_SWITCH_1_HARD_STOP |

## Gate 1A (`1A`: `S_250k`, BABILong `0k..32k`, `N=10` Seeds `51..60`) — **FAIL**

- **1A(a) (`PASS`):** 5-split `0k..32k` beats `IMM-v123-Control` (`+0.0981, p=0.001953`), `CausalTF-RoPE-Fair` (`+0.0385, p=0.001953`), `0p-Majority` (`+0.1817, p=0.001953`), and `0p-LastMention` (`+0.0551, p=0.001953`).
- **1A(b) (`FAIL`):** Beats `GatedDeltaNet-Fair` on 5-split `Cal-NLL` (`-0.1456, p=0.009766`), **FAILS** `4k..32k` acc `>= 0.0` (`-0.0071, p=0.105469`).
- **1A(c) (`FAIL`):** **FAILS** vs `0p-LastMention` at `16k` (`+0.0003, p=0.824219 > 0.05`) and `32k` (`0.2363 < 0.2533`).
- **1A(d) (`PASS`):** `g_eff_diff` positive in `10/10` seeds (`0` collapsed, min=`+0.1025`); raw `beta_diff` positive in `5/10` seeds (`5` non-positive).

| Arm | 6-Split Comp | 5-Split `0k..32k` | `4k..32k` | `16k` | `32k` | 5-Split Diff vs `IMM-v125` (`p`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `IMM-v125` | 0.3859 | 0.3597 | 0.2868 | 0.2670 | 0.2363 | primary |
| `IMM-v123-Control` | 0.2863 | 0.2617 | 0.1992 | 0.1890 | 0.1860 | +0.0981 (`p=0.001953`) |
| `GatedDeltaNet-Fair` | 0.3881 | 0.3642 | 0.2939 | 0.2747 | 0.2377 | -0.0045 (`p=0.232422`) |
| `CausalTF-RoPE-Fair` | 0.3501 | 0.3212 | 0.2436 | 0.2367 | 0.2207 | +0.0385 (`p=0.001953`) |
| `0p-Majority` | 0.1803 | 0.1780 | 0.1800 | 0.1800 | 0.1800 | +0.1817 (`p=0.001953`) |
| `0p-LastMention` | 0.3161 | 0.3047 | 0.2756 | 0.2667 | 0.2533 | +0.0551 (`p=0.001953`) |

## Gate 1B (`1B`: `L_4M`, BABILong `0k..32k` + `4M > 250k` Scaling, `N=10`) — **FAIL**

- **1B(a) (`FAIL`):** `4M > 250k` 5-split `0k..32k` Acc `+0.0052` (`p=0.695312 > 0.05` — **FAIL**), 5-split `Cal-NLL` `-0.0416` (`p=0.130859 > 0.05` — **FAIL**).
- **1B(b) (`FAIL`):** Vs `GatedDeltaNet-Fair`: 5-split `-0.0081` (`p=0.322266` — **FAIL**), `4k..32k` `-0.0146` (`p=0.375000` — **FAIL**); vs `CausalTF-RoPE-Fair`: 5-split `+0.0342` (`p=0.003906`), `4k..32k` `+0.0418` (`p=0.003906`); vs `0p-LastMention`: 5-split `+0.0603` (`p=0.001953`), `4k..32k` `+0.0167` (`p=0.103516` — **FAIL**), `16k` `+0.0083` (`p=0.476562` — **FAIL**), `32k` `-0.0150` (`p=0.078125` — **FAIL**).
- **1B(c) (`FAIL`):** `beta_diff >= +0.15` in `1/10` seeds (`5` negative — **FAIL**); `g_eff_diff >= +0.15` in `0/10` seeds (`0` negative, max=`+0.1424` — **FAIL**).

## Gate 1C (`1C`: `Core_88k`, StateBench `S1..S4` + `2A`, `N=10`) — **FAIL**

- **1C(a) (`FAIL`):** `IMM-v125-Core` Test Composite `0.2231 ± 0.0147` (`< 0.3400` — **FAIL**); vs `J2-Ref` (`0.3594`): `-0.1362` (`p=0.001953`, `< -0.015` — **FAIL**).
- **1C(b) (`FAIL`):** Vs `GatedDeltaNetCoreSnapModel` (`0.2188`): `+0.0043` (`p=0.375000 > 0.01` — **FAIL**); vs `CausalTFRoPECoreSnapModel` (`0.1823`): `+0.0408` (`p=0.001953 <= 0.01` — PASS).
- **1C(c) (`PASS`):** `min_eig_lam_eff` worst `0.3000 >= 0.25` (PASS), `o1_byte_diff=0` (PASS).

Machine-readable audit JSON: `/home/mrpoink/Projects/CPA/.worktrees/v1.25-unified-lie-homotopy-cabinet/public/data/verify_v1_25_1_micropool.json`
