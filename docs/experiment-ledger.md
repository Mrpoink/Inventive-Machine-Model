# IMM experiment ledger

Generated 2026-12-18T12:25:00-05:00 (America/Indianapolis).

Labels are the standing result after later hostile audits, not the friendliest sentence in the original note. A PASS on a scoped gate stays on that gate. Query-only k, open naming without bind, free emit, and an IMM public beat do not get partial credit. VERIFIED means the recompute matched. It does not mean the method got better.

Machine-readable twin: `docs/experiment-ledger.json`. The HTML handbook should read the JSON. This page is the same catalog, grouped by module.

## Counts

Store campaigns: **165** (165 finished, 0 pending).

| Label | Campaigns |
|---|---:|
| PASS | 20 |
| FAIL | 37 |
| PARTIAL | 68 |
| SURVIVE | 7 |
| FALSIFIED | 8 |
| VOID | 7 |
| PENDING | 0 |
| VERIFIED | 18 |

Repo rows: **69** (68 repo markdown files, plus the OOD JSON verdict).

| Label | Repo rows |
|---|---:|
| PASS | 21 |
| FAIL | 17 |
| PARTIAL | 24 |
| SURVIVE | 1 |
| VOID | 1 |
| VERIFIED | 5 |

Source files indexed: 99 verdict notes, 50 verdict JSON files, 71 repo RESULTS files.

Standing rules used while labeling:

- `VERIFIED` means an adversarial recompute matched. It is not a capability win.
- `SURVIVE` means the pre-registered claim still holds after a hostile re-score.
- `FALSIFIED` means the claim's own gate missed.
- `VOID` means the number is not evidence for the claim that was attached to it.
- `PARTIAL` means some arms hold and some do not. It is not a soft pass.
- `PENDING` means a brief exists and no verdict file does.
- A later audit replaces the campaign headline. The campaign's own word is kept in `original_verdict`.

`is_general_model` is false. `public_beat_as_imm` is false.

## Versioning (`v1.37.0`)

- **Ledger Version:** `1.37.0` (`cursor/v1.37.0-ledger-sync` from `b67fe0a`).
- **Verification Stamps (`1.37`):** `1.37.0` (`VERIFIED_CLEAN`, `spec_diff_violations=0`, `failures=0`, `ARCHITECTURAL_HARD_STOP`, `code_wiring_bugs=0` via hooks + `torch.equal`, `370/370` baseline SHA-256 unchanged, `449/449` dataset shards intact, `2,900` PG-19 distractors `0` overlap, `0` AST violations, `gate_sha256=0443abcffb0f57fb...`, preserved OPEN PRs `#142..#170`, `Gemini 4 Hydrogen XHigh`), `1.37:0` (5D-free 4-bank fusion [`all_5d_step_tensors_count=0`, `atomicAdd=0`, `bwd_static_smem=0 B`, `bwd_dyn_c16=42944 B`] + `135`-way single-GEMM `u_seq` + `2,004 B`/head SPD8 + smooth `(-3, +3)` `z_slot` + `DualSpeed_L0 gamma_vip=3.00` dual-GPU IEEE FP32 parity `PASS` on RTX 5070 & RTX 3060 [`<=5.186e-6` fwd / `<=1.429e-5` rel_grad, `eta_k_err=2.718e-08/2.975e-08`]; `Probe 1A` `PASS`, `Probe 2` `C3` `PASS` [`9.77%`/`10.16%`, `XL_10M a0_gap=0.0877>=0.05`], `RTX 3060 L4M 32k` `B1=128.14, B4=41.10 ms/q` [`1.14x/1.12x` vs unfused; `RTX 5070 L4M B4 1.16x`, `XL_10M B1 1.19x`], `4A=0.9922` `PASS`, `4B S_250k=0.8516` `PASS`; **`Probe 5b` `PASS` on BOTH arms** [`DualSpeed val_short=0.5100, a_fact_L1=0.5066, a_dist_L1=0.0814, a_diff_L1=+0.4253, corpus_dead_slots_frac=0.0000, active_write_dead_slots_frac=0.0000, err_unwritten=0.1701, smear=0.7653`; `Standard 0.5067, a_diff_L1=+0.2202, dead=0.0000`]; `STAGE0_HARD_STOP` blockers: `Probe 1B mu0=2.58e-5 > 1e-5` [`cos=0.99999988`], `Probe 3 M_1M/L_4M/XL_10M 4.44e-5..1.66e-3 > 3e-5` [`abs<=2.15e-7`, `cos>=0.999999996`, `fwd<=9.89e-6`], `4B Core_88k=0.2188`, `5a=0.2752/0.2416 < 0.345`, `rev_0 = 747.390s / 900.0s`, `stage1_unlocked=False` — Stages 1 & 2 skipped).
- **Verification Stamps (`1.37.1`):** `Gate V1` (`docs/verification/VERIFY_V1_37_1_GATE_V1.md`) & Blinded `Gate V2` (`docs/verification/VERIFY_V1_37_1_BLINDED_ANGRY.md`) `APPROVED_CLEAN`; `55/55` jobs completed (`N=10`, `250k -> 10M` `BABILong` + `Core_88k`). Primary `IMM-DualSpeed` falsified (`public_beat_claim=false`); homogeneous `IMM-Standard` (`1M`) reached `40.70%` composite / `33.63%` `16k` / `30.17%` `32k` (beating `0p-LastMention` `25.33%` and `10M` `GDN`).
- **Verification Stamps (`1.38`):** Precursor `Gate V1` (`docs/verification/VERIFY_V1_38_GATE_V1.md`) & Blinded `Gate V2` (`docs/verification/VERIFY_V1_38_BLINDED_ANGRY.md`) `APPROVED_CLEAN`; Stage C `60/60` (`0.0` bit-exact repeats, `o1_byte_diff=0`) & Stage D `10/10` (`strict_load=True`) verified; Stage E & `D5_v3` `Gate V1` (`public/data/verify_v1_38_d5_v3_stage_e_v1.json`) & Blinded `Gate V2` (`public/data/verify_v1_38_d5_v3_stage_e_v2_blinded.json`) `APPROVED_CLEAN` (`0` contamination hits across `212,005,597` tokens; `M_1M` `12/12` complete with `0.0` repeats across all 3 arms; `XL_10M IMM 200M` complete).
- **Verification Stamps (`1.36`):** `1.36.0` (`VERIFIED_CLEAN`, `spec_diff_violations=0`, `failures=0`, `ARCHITECTURAL_HARD_STOP`, `code_wiring_bugs=0` via hooks + `torch.equal`, `370/370` baseline SHA-256 unchanged, `449/449` dataset shards intact, `2,900` PG-19 distractors `0` overlap, `0` AST violations, `gate_sha256=adf940227afec647...`, preserved OPEN PRs `#142..#168`, `Gemini 4 Hydrogen XHigh`), `1.36:0` (`DualSpeed_L0` VIP `b_open=0.75, gamma_vip=1.50` frozen + lossless `2,004 B`/head SPD8 `lam_utri` [`pack/unpack=0.0`] + 4D `v0_seq` [`grad diff=4.77e-7`, VRAM `176.2->50.5 MB`] + `eta_k=(1.02*g)/(g+0.02)` dual-GPU IEEE FP32 parity `PASS` on RTX 5070 & RTX 3060 [`<=2.891e-6` fwd / `<=2.796e-5` rel_grad, `eta_k_err=2.558e-08`]; Probes `1A/1B/2/3/4A` `PASS` [`XL_10M a0_gap=0.0877>=0.05`, `C3` spreads `9.86%`/`10.10%`, `RTX 3060 L4M 32k B1=145.52, B4=46.75 ms/q`, `4A=0.9531`], `4B S_250k=0.8359` `PASS`; `Probe 5b` `DualSpeed val_short=0.5317, a_diff_L1=+0.2486, err_unwritten=0.0107, collision_smear=0.9395`, `Standard PASS` [`0.5017, dead=0.0, a_diff_L1=+0.2881`]; `STAGE0_HARD_STOP` blockers: `DualSpeed corpus_dead_slots_frac=0.15625 > 0.125`, `4B Core_88k=0.2305`, `5a=0.2168/0.2281 < 0.345`, `rev_0 = 711.825s / 900.0s`, `stage1_unlocked=False` — Stages 1 & 2 skipped).
- **Verification Stamps (`1.35`):** `1.35.0` (`VERIFIED_CLEAN`, `spec_diff_violations=0`, `failures=0`, `ARCHITECTURAL_HARD_STOP`, `code_wiring_bugs=0` via hooks + `torch.equal`, `370/370` baseline SHA-256 unchanged, `449/449` dataset shards intact, `2,900` PG-19 distractors `0` overlap, `0` AST violations, `gate_sha256=78a0d5d72d37f818...`, preserved OPEN PRs `#142..#166`), `1.35:0` (Linear key-write `eta_k=(1.02*g)/(g+0.02)` + `L0 tau=48` fade + Exact C3 `muP` + un-choked `kv_wz` lr [`std=0.05`] dual-GPU IEEE FP32 parity `PASS` on RTX 5070 & RTX 3060 [`<=2.891e-6` fwd / `<=2.796e-5` rel_grad, `eta_k` err `3.23e-8`], `2,116 B`/head/layer; Napkin Probes `1A/1B/3` `PASS` [`L4M 32k B1=138.79 ms/q <= 155`, `B4=43.19 ms/q <= 52`, `XL_10M B4=1763.14 MiB`]; `C3` spreads `<= 12.0%` [`10.74%` / `10.10%`, `0` saturated]; `Probe 5b` `err_unwritten` collapsed `0.7661 -> 0.0000` [`DualSpeed`] / `0.0203` [`Standard`], `DualSpeed L1` `a_fact_L1=0.4642, a_dist_L1=0.0553, a_diff_L1=+0.4089, val_short=0.5033`, `IMM-Standard` `PASS` [`0.5067, a_diff_L1=+0.2318, dead=0.000`]; `STAGE0_HARD_STOP` blockers: `DualSpeed corpus_dead_slots_frac=0.1875 > 0.125`, `XL_10M init_a0_gap=0.0457 < 0.05`, `4A=0.3672`, `4B=0.2070/0.8164`, `5a=0.2341/0.2227`, `rev_0 = 702.35s / 900.0s`, `stage1_unlocked=False` — Stages 1 & 2 skipped).
- **Verification Stamps (`1.34`):** `1.34.0` (`STAGE1_ABORTED_SPEC_AUDIT_INTERCEPT`, `stage0_rev0_preserved=True`, `public_beat_claim=False`, `is_general_model=False`, `370/370` baseline SHA-256 unchanged, `449/449` dataset shards intact, `gate_sha256=213bd0c6de5bba7e...`, preserved OPEN PRs `#142..#166`), `1.34:0` (L0 `tau=48` fade + Exact C3 `muP` + monotonic 5-tier `H=(1,2,4,6,8)` CUDA self-test `PASS` on RTX 5070 & RTX 3060 [`0` AST violations, `2,116 B`/head]; Napkin Probes `1A/1B/2/3/5b` `PASS` [`muP` max spread `5.80% < 12.0%`, `L4M 32k B1=144.50 ms/q <= 145`, `B4=45.81 ms/q <= 50`, `XL_10M B4=1765.17 MiB`, `S_250k` BABILong `DualSpeed val_short=0.5083`, `a_fact_L1=0.4033`, `a_dist_L1=0.0431`, `a_diff_L1=0.3602`], `4A/4B_Core/5a` `FAIL` [`4A=0.3750`, `4B Core_88k=0.2031`, `Core_88k DualSpeed=0.2998` vs `Standard=0.2242 < 0.345`], `rev_0 = 747.28s / 900.0s`, **`STAGE1_ABORTED_SPEC_AUDIT_INTERCEPT`** — Stage-1 micro-pools aborted cleanly & partial scratch cleaned).
- **Verification Stamps (`1.33`):** `1.33.0` (`FAILED`, `failures=1` [`C3 muP live IMM-DualSpeed L1_mean_abs_z_patron_spread_pct=16.35% & L1_std_a_t=12.26%; IMM-Standard L1_grad_norm_w_a=12.12% >= 12.0%`], `ARCHITECTURAL_HARD_STOP`, `code_wiring_bugs=0` verified via hooks + `torch.equal`, `370/370` baseline SHA-256 unchanged, `449/449` dataset shards intact, `0` AST violations, `gate_sha256=b9c82d5834189590...`, preserved OPEN PRs `#142..#164`), `1.33:0` (Around-`L1` Dual-Speed `p_l0_bypass_drop=0.50` + `L0_aux=0.20` + `L1_aux=0.0` + `out_proj_scale=1.0` single-kernel `Op2`-absent CUDA parity `PASS` on RTX 5070 & RTX 3060 [`<=1.91e-6` fwd / `<=1.70e-5` rel_grad], `2,116 B`/head/layer; Napkin Probes `1A/1B/3` `PASS` [`L4M 32k B1=141.92 ms/q <= 145`, `B4=43.28 ms/q <= 50`, `XL_10M B4=1762.55 MiB`], `2/4A/4B/5a/5b` `FAIL` [`Core_88k` `DualSpeed=0.2359` vs `Standard=0.2315 < 0.345`, `4B_s250k=0.2695`, `S_250k` BABILong `DualSpeed val_short=0.5367, a_dist_stack=0.0484, a_diff_stack=+0.3974, dead=0.0`, yet `L1` starved `a_fact_L1=0.1086, a_diff_L1=+0.0979`], `rev_0 = 640.87s / 900.0s`, `stage1_unlocked=False`, `stage2_4tier_scaling_unlocked=False`, `scaling_law_verified=False`, **`STAGE0_HARD_STOP`** — Stages 1 & 2 skipped).
- **Verification Stamps (`1.32`):** `1.32.0` (`FAILED`, `failures=1` [`C3 muP live IMM-DualSpeed L1_mean_abs_z_patron_spread_pct=15.26% >= 12.0%`], `370/370` baseline SHA-256 unchanged, `449/449` dataset shards intact, `0` AST violations, `gate_sha256=5a8de94778072084...`, preserved OPEN PRs `#142..#162`), `1.32:0` (Dual-Speed + algebraic `L0` skip-drop `p_l0_drop=0.35` + unnormalized `aux_mse` `w=0.20` + `out_proj_scale=1.0` single-kernel `Op2`-absent CUDA parity `PASS` on RTX 5070 & RTX 3060, `2,116 B`/head/layer; Napkin Probes `1A/1B/2/3/4B_S250k` `PASS` [`4B_S250k=0.8359` in `285` steps, `L4M 32k B1=142.46 ms/q <= 145`, `B4=44.37 ms/q <= 50`, `XL_10M B4=1765.72 MiB`], `4A/4B_Core/5a/5b` `FAIL` [`Core_88k` `DualSpeed=0.2786` vs `Standard=0.2502 < 0.345`, `S_250k` BABILong `DualSpeed val_short=0.5133 >= 0.485` & `Standard=0.4950 >= 0.485` & `dead_slots=0.0`, yet `L1` gate saturation `DualSpeed a_dist_L1=0.9863, a_diff_L1=-0.0453` & `Standard a_dist_L1=0.9749, a_diff_L1=-0.0624`, `collision_smear=0.9589/0.8779`], `rev_0 = 611.42s / 900.0s`, `stage1_unlocked=False`, `stage2_4tier_scaling_unlocked=False`, **`STAGE0_HARD_STOP`** — Stages 1 & 2 skipped).
- **Verification Stamps (`1.31`):** `1.31.0` (`VERIFIED_CLEAN`, `failures=0`, `370/370` baseline SHA-256 unchanged, `449/449` dataset shards intact, `0` AST violations, `gate_sha256=0b95cb1e8f7be253...`, preserved OPEN PRs `#142..#159`), `1.31:0` (Dual-Speed `L0_fast` + `L1_slow` vs homogeneous `IMM-Standard` single-kernel `Op2`-absent CUDA parity `PASS` on RTX 5070 & RTX 3060, `2,116 B`/head/layer; Napkin Probes `1A/1B/2/3` `PASS` [`1A a=1e-5 V_mem=1.071e-8`, `muP` spread `14.78% -> 6.53% / 7.14%`, `L4M 32k B1=142.35 ms/q <= 145`, `B4=44.38 ms/q <= 50`], `4A/4B/5a/5b` `FAIL` [`Core_88k` `rev_0 DualSpeed=0.3114`, `rev_1 DualSpeed=0.2352` vs `Standard=0.2221 < 0.345`, `S_250k` BABILong `DualSpeed` `val_short=0.4917 >= 0.485` & `a_dist_L1=0.0065 <= 0.20` & `corpus_dead=0.0`, yet `a_diff_L1=0.0851 < 0.25` & 3-bucket `collision_smear=0.7049` / `unwritten=0.2393`; `Standard` `val_short=0.4667 < 0.485`], `rev_0..rev_1 = 876.15s / 900.0s`, `stage1_unlocked=False`, `stage2_4tier_scaling_unlocked=False`, **`STAGE0_HARD_STOP`** — Stages 1 & 2 skipped).
- **Verification Stamps (`1.30`):** `1.30.0` (`VERIFIED_CLEAN`, `failures=0`, `370/370` baseline SHA-256 unchanged, `0` AST violations, `gate_sha256=0379c57fbde8d5b3...`, preserved OPEN PRs `#142..#157`), `1.30:0` (True `+1` Headcount Clicker + `9`-Way Standing-Room Bar Sink single-kernel `Op2`-absent CUDA parity `PASS` on RTX 5070 & RTX 3060, `2,116 B`/head/layer; Napkin Probes `1A/1B/3/4B_Core` `PASS` [`1A a=1e-5 V_mem=1.063e-8`, `L4M 32k B1=142.44 ms/q <= 145`, `B4=44.26 ms/q <= 50`, `4B Core_88k=0.8281`], `2/4A/4B_S250k/5a/5b` `FAIL` [`grad_norm_w_a=14.78%`, `Core_88k` `val_composite=0.2481 < 0.350`, `S_250k` BABILong `corpus_dead=0.0` & `a_diff=+0.3886 >= +0.25` & `bar_sink_dist=0.4194 > fact=0.2511`, yet `val_short=0.4767 < 0.485` & `a_dist=0.5260 > 0.20`, 3-bucket `collision_smear=0.9586`], `rev_0..rev_2 = 827.88s / 900.0s`, `stage1_unlocked=False`, **`STAGE0_HARD_STOP`** — Stages 1 & 2 skipped).
- **Verification Stamps (`1.29`):** `1.29.0` (`VERIFIED_CLEAN`, `failures=0`, `370/370` baseline SHA-256 unchanged, `0` AST violations, `gate_sha256=cc02d75fc2ea385d...`, preserved OPEN PRs `#142..#155`), `1.29:0` (Fire-Marshal Occupancy Clicker single-kernel `Op2`-absent CUDA parity `PASS` on RTX 5070 & RTX 3060, `2,116 B`/head/layer; Napkin Probes `1A/1B/4B` `PASS` [`1A a=1e-5 V_mem=1.909e-8`, `4B S_250k=0.8047`, `Core_88k=0.8516`], `2/3/4A/5a/5b` `FAIL` [`L4M 32k B1=145.73 ms/q > 145`, `Core_88k` `val_composite=0.3362 < 0.350`, `S_250k` BABILong `val_short=0.5033 >= 0.485` & `corpus_dead=0.0` & `a_diff=+0.2976 >= +0.25`, yet `a_dist=0.5915 > 0.20`, 3-bucket `collision_smear=0.9765`], `rev_0..rev_2 = 886.19s / 900.0s`, `stage1_unlocked=False`, **`STAGE0_HARD_STOP`** — Stages 1 & 2 skipped).
- **Verification Stamps (`1.28`):** `1.28.0` (`VERIFIED_CLEAN`, `failures=0`, `370/370` baseline SHA-256 unchanged, `0` AST violations, `gate_sha256=164e3f636d341876...`, preserved OPEN PRs `#142..#153`), `1.28:0` (Serial `KV->W_kv2lie->J2` single-kernel `Op2`-absent CUDA parity `PASS` on RTX 5070 & RTX 3060, `2,084 B`/head/layer; Napkin Probes `1B/3` `PASS` [`L4M 32k B1=137.97 ms/q <= 140`, `B4=43.99 ms/q <= 48`], `1A/2/4/5a/5b` `FAIL` [`Core_88k` `val_composite=0.3342 < 0.350`, `S_250k` BABILong `val_short=0.4867 >= 0.485` & `a_dist=0.0843 <= 0.20` & `a_diff=+0.3410 >= +0.25`, yet `dead_slots=0.34375 > 0.125`, 3-bucket `collision_smear=0.7760`], `rev_0 + rev_1 = 749.91s / 900.0s`, `stage1_unlocked=False`, **`STAGE0_HARD_STOP`** — Stages 1 & 2 skipped).
- **Verification Stamps (`1.27`):** `1.27.0` (`VERIFIED_CLEAN`, `failures=0`, `370/370` baseline SHA-256 unchanged, `0` AST violations, `gate_sha256=6725cca247d3e76f...`, preserved OPEN PRs `#142..#151`), `1.27:0` (Single-kernel `Op2`-absent CUDA parity `PASS` on RTX 5070 & RTX 3060, `2,080 B`/head/layer; Napkin Probes `1A/2` `PASS` [`init_a=0.7003`, `0/1000` locked, spreads `1.27%..9.25%`], `1B/3/4A/4B/5a/5b` `FAIL` [`Core_88k` `val_composite=0.2452 < 0.350`, `S_250k` BABILong `val_short=0.3550 < 0.485`, `a_dist=0.4189`, `dead_slots=0.50`, `read_comp_miss=1.0`], `rev_0 + rev_1 = 766.30s / 900.0s`, `stage1_unlocked=False`, **`STAGE0_HARD_STOP`** — Stages 1 & 2 skipped).
- **Verification Stamps (`1.26`):** `1.26.0` (`VERIFIED_CLEAN`, `failures=0`, `370/370` baseline SHA-256 unchanged, `0` AST violations, `gate_sha256=5e38ac5b65491976...`, preserved OPEN PRs `#142..#149`), `1.26:0` (Dual-GPU CUDA parity `PASS` on RTX 5070 & RTX 3060, `47,624 B` at `H=4, L=2`; Napkin Probes `1A/1B/3/4A/5b` `PASS` [`S_250k` BABILong `val_short=0.5067`, `beta_dist=0.0543`, `beta_diff=+0.4876`], `2/4B/5a` `FAIL` [`Core_88k` `val_composite=0.2363 < 0.350`], `stage1_unlocked=False`, **`STAGE0_HARD_STOP`** — Stages 1 & 2 skipped, `~3 GPU hours` saved).
- **Verification Stamps (`1.25`):** `1.25.0` (`VERIFIED_CLEAN`, `370/370` baseline SHA-256 unchanged, `gate_sha256=bc7cc929143ac848...`, preserved OPEN PRs `#142/#143/#144/#145/#146/#147`), `1.25:0` (Stage 0 Napkin Probes `1, 2, 3A, 3B, 4` `PASS` + Dual-GPU 8-warp CUDA parity `PASS` on RTX 5070 & RTX 3060, `3,328 B`/head/layer, `L4M 32k B1 = 128.53 ms/q` = `2.99x` vs `v1.24`), `1.25:1` (Stage 1 `N=10` micro-pools `1A` `FAIL`, `1B` `FAIL`, `1C` `FAIL`), `1.25.1` (`VERIFIED_CLEAN`, `failures=0`, `max_recompute_err=0.0`, `repeat_gap_strict_max=0.0`, `1,069` leaves, `41/41` Wilcoxon, `stage2_unlocked=False`, **`KILL_SWITCH_1_HARD_STOP`** — Stage 2 skipped).
- **Verification Stamps (`1.24`):** `1.24.0` (`VERIFIED_CLEAN`, `370/370` baseline SHA-256 unchanged, `gate_sha256=f8129bc35a66cc9b...`, preserved OPEN PRs `#142/#143/#144/#145`), `1.24:0` (Stage 0 Napkin Probes 1–4 `PASS` + Dual-GPU CUDA parity `PASS` on RTX 5070 & RTX 3060, `3,328 B`/head/layer, `--maxrregcount=128`), `1.24:1` (Stage 1 `N=10` micro-pools `1A` `FAIL` strict, `1B` `PASS`, `1C` `FAIL`), `1.24.1` (`VERIFIED_CLEAN`, `failures=0`, `max_recompute_err=0.0`, `repeat_gap_strict_max=0.0`, `960` leaves, `38/38` Wilcoxon, `stage2_3_unlocked=False`, **`KILL_SWITCH_1_HARD_STOP`**).
- **Verification Stamps (`1.23`):** `1.23.0` (`VERIFIED_CLEAN`, `370/370` baseline SHA-256 unchanged, `gate_sha256=0e492fc0f546af8b...`, `v1.22` PRs `#142/#143` OPEN negative control), `1.23:1` (Stage 0 Napkin Probes 1–3 `PASS` + Stage 1 `N=10` micro-pools `1A` `FAIL`, `1A_d256` `FAIL`, `1B` `PASS`, `1C` `FAIL`), `1.23.1` (`VERIFIED_CLEAN`, `failures=0`, `max_recompute_err=0.0`, `repeat_gap_strict_max=0.0`, `892` leaves, `27/27` Wilcoxon, **`KILL_SWITCH_1_HARD_STOP`** — Stages 2 & 3 skipped).
- **Verification Stamps (`1.22` [OPEN Negative Control `#142/#143`]):** `1.22.0` (`VERIFIED_CLEAN`, `370/370` baseline SHA-256 unchanged, `449/449` dataset files SHA-256 verified, `2,465/435` PG-19 zero-overlap distractors, `gate_sha256=1b182da0a1d4665c...`), `1.22.1` pre-pool (`PASS`, `0` violations, `8/8` laws), `1.22.2` post-pool (`VERIFIED_CLEAN`, `failures=0`, `max_recompute_err=0.0`, `max_repeat_gap_train=0.0`, `max_repeat_gap_eval=0.0`, `scaling_law_verified=False`, `9,989` leaves, `144/144` Wilcoxon).
- **Verification Stamps (`1.21`):** `1.21.0` (`VERIFIED_CLEAN`, `336/336` baseline SHA-256 unchanged, `449/449` dataset files SHA-256 verified, `2,465/435` PG-19 zero-overlap distractors, `gate_sha256=694476d05f1d3994...`), `1.21.1` pre-pool (`PASS`, `0` violations, `10/10` laws), `1.21.2` post-pool (`VERIFIED_CLEAN`, `failures=0`, `max_recompute_err=0.0`, `repeat_gap_core=0.0`, `repeat_gap_train=0.0`, `repeat_gap_eval=0.0`, `val_selected_j_star=J2`, `4,444` leaves, `35/35` Wilcoxon).
- **Verification Stamps (`1.20`):** `1.20.0` (`VERIFIED_CLEAN`, PRs `#132..#137` merged bottom-up, `148/148` baseline SHA-256 unchanged, `449/449` dataset files SHA-256 verified, `2,465/435` PG-19 zero-overlap distractors, `gates_sha256=c6251465be2936d7...`), `1.20.1` pre-pool (`PASS`, `0` violations, `12/12` laws), `1.20.2` post-pool (`VERIFIED_CLEAN`, `failures=0`, `max_recompute_err=0.0`, `repeat_gap_train=0.0`, `repeat_gap_eval_deterministic=0.0`, `v118_status=KEEP_H0_CONTROL (I*=I1)`).
- **Verification Stamps (`1.19`):** `1.19.0` (`VERIFIED_CLEAN`, `449/449` dataset files SHA-256 verified, `129/129` baseline SHA-256 unchanged, `gates_sha256=71a5ff267f2f6af2...`), `1.19.1` pre-pool (`PASS`, `0` violations, `10/10` laws), `1.19.2` post-pool (`VERIFIED_CLEAN`, `failures=0`, `max_recompute_err=0.0`, `repeat_gap_train=0.0`, `repeat_gap_eval_deterministic=0.0`, `v118_status=KEEP_H0_CONTROL (I*=I1)`).
- **Verification Stamps (`1.18`):** `1.18.0` (`VERIFIED_CLEAN`, `104/104` baseline SHA-256 unchanged, `gates_sha256=9080d449503a0234...`), `1.18.1` pre-pool (`PASS`, `0` violations, `11/11` laws), `1.18.2` post-pool (`VERIFIED_CLEAN`, `failures=0`, `max_recompute_err=0.0`, `repeat_gap_core=0.0`, `repeat_gap_cuda_deterministic=0.0`, `KEEP_H0_CONTROL`).
- **Verification Stamps (`1.17`):** `1.17.0` (`VERIFIED_CLEAN`, `94/94` baseline SHA-256 unchanged, `gates_sha256=632361b4cfb6ab0e...`), `1.17.1` pre-pool (`PASS`, `0` violations, `11/11` laws), `1.17.2` post-pool (`VERIFIED_CLEAN`, `failures=0`, `max_recompute_err=0.0`, `repeat_gap_core=0.0`, `repeat_gap_cuda_deterministic=0.0`, `KEEP_H0_CONTROL`).
- **Verification Stamps (`1.16`):** `1.16.0` (`VERIFIED_CLEAN`, `73/73` baseline SHA-256 unchanged, `gates_sha256=abf167705a489eb3...`), `1.16.1` pre-pool (`PASS`, `0` violations, `11/11` laws), `1.16.2` post-pool (`VERIFIED_CLEAN`, `failures=0`, `max_recompute_err=0.0`, `repeat_gap_core=0.0`, `repeat_gap_ext=0.0`, `KEEP_G0_CONTROL`).
- **Pre-Flight Check (`1.15.0`):** Zero Python compute processes; GPU 0 `RTX 5070` `0%` util (`25 / 12227 MiB`, `11749 MiB` free), GPU 1 `RTX 3060` desktop-only (`1344 / 12288 MiB`, `10564 MiB` free); experiment worktree `.worktrees/v1.15-ceiling-and-long-horizon` (`cursor/v1.15-ceiling-and-long-horizon` from `f9600ec`); `13/13` locked `v1_12_trunks_ckpts` (`T4`) & `13/13` `v1_14_native_ckpts` (`U1`, `GatedDeltaNet-Fair`, `CausalTF-RoPE-Fair`) verified on CPU.
- **Pre-Flight Check (`1.14.0`):** Zero Python compute processes; GPU 0 `RTX 5070` `0%` util (`25 / 12227 MiB`, `11749 MiB` free), GPU 1 `RTX 3060` desktop-only (`1329 / 12288 MiB`, `10579 MiB` free); `13/13` locked `T4` checkpoints verified.
- **Pre-Flight Check (`1.13.0`):** Zero Python compute processes; GPU 0 `RTX 5070` `0%` util, GPU 1 `RTX 3060` desktop-only; `Qwen/Qwen3-0.6B` (`vocab=151936`, `28` layers, `hidden=1024`) verified offline.
- **Pre-Flight Check (`1.11.0`):** Zero Python compute processes; GPU 0 `RTX 5070` `0%` util, GPU 1 `RTX 3060` `10.63 GiB` free; `Qwen/Qwen3-0.6B` verified offline.
- **Verification Stamps (`1.11`–`1.15`):** `1.11.1`..`1.15.2` (`VERIFIED_CLEAN`, `0` failures).
- **Scheme:** `1.00`..`1.21.2` historical; `1.22.0` (`370/370` baseline SHA-256 & `449/449` dataset + PG-19 staging), `1.22:1` (IMM-Snap 7 Hard Scaling Proof Gates `S1..S7` across `250k -> 10M`), `1.22:2` (6-arm `250k -> 10M` multi-scale campaign on expanded `StateBench 1x->16x` & `BABILong 0k->32k` across `N=6`), `1.22.1` (pre-pool 8-law gatekeeper `PASS`), `1.22.2` (post-pool `VERIFIED_CLEAN`, `scaling_law_verified=False`). `1.23.0` (`370/370` baseline SHA-256 & `v1.22` `#142/#143` OPEN negative control), `1.23:1` (Napkin Probes 1–3 `PASS`, Gate `1A` `FAIL`, Gate `1B` `PASS`, Gate `1C` `FAIL`), `1.23.1` (Agent-V `VERIFIED_CLEAN`, `892` leaves, `27/27` Wilcoxon, `KILL_SWITCH_1_HARD_STOP` — Stages 2 & 3 skipped); `1.24.0` (`370/370` baseline SHA-256 & preserved `#142..#145` OPEN), `1.24:0` (Napkin Probes 1–4 & Dual-GPU CUDA parity `PASS`), `1.24:1` (Micro-Pools `1A` `FAIL` strict, `1B` `PASS`, `1C` `FAIL`), `1.24.1` (Agent-V `VERIFIED_CLEAN`, `960` leaves, `38/38` Wilcoxon, `KILL_SWITCH_1_HARD_STOP`); `1.25.0` (`370/370` baseline SHA-256 & preserved `#142..#147` OPEN), `1.25:0` (Napkin Probes `1, 2, 3A, 3B, 4` & Dual-GPU 8-warp CUDA parity `PASS`, `2.99x` `L4M` speedup), `1.25:1` (Micro-Pools `1A` `FAIL`, `1B` `FAIL`, `1C` `FAIL`), `1.25.1` (Agent-V `VERIFIED_CLEAN`, `1,069` leaves, `41/41` Wilcoxon, `KILL_SWITCH_1_HARD_STOP`); `1.26.0` (`370/370` baseline SHA-256, `0` AST violations, dual-GPU parity, `VERIFIED_CLEAN`), `1.26:0` (Stage-0 Napkin Probes `1A..5`, `Probe 5b` `S_250k` `PASS` `0.5067`, `Probe 5a` `Core_88k` `FAIL` `0.2363 < 0.350` -> `STAGE0_HARD_STOP`, Stages 1 & 2 skipped); `1.27.0` (`370/370` baseline SHA-256, `0` AST violations, single-kernel dual-GPU parity, `VERIFIED_CLEAN`), `1.27:0` (Stage-0 Napkin Probes `1A..5`, `1A/2` `PASS`, `1B/3/4A/4B/5a/5b` `FAIL` [`Core_88k` `0.2452`, `S_250k` `0.3550`] -> `STAGE0_HARD_STOP`, Stages 1 & 2 skipped); `1.28.0` (`370/370` baseline SHA-256, `0` AST violations, single-kernel dual-GPU parity, `VERIFIED_CLEAN`), `1.28:0` (Stage-0 Napkin Probes `1A..5`, `1B/3` `PASS`, `1A/2/4/5a/5b` `FAIL` [`Core_88k` `0.3342 < 0.350`, `S_250k` `val_short=0.4867 >= 0.485` yet `dead_slots=0.34375 > 0.125`, 3-bucket `collision_smear=0.7760`] -> `STAGE0_HARD_STOP`, Stages 1 & 2 skipped).; `1.29.0` (`370/370` baseline SHA-256, `0` AST violations, single-kernel dual-GPU parity, `VERIFIED_CLEAN`), `1.29:0` (Stage-0 Napkin Probes `1A..5`, `1A/1B/4B` `PASS`, `2/3/4A/5a/5b` `FAIL` [`Core_88k` `0.3362 < 0.350`, `S_250k` `val_short=0.5033 >= 0.485` & `corpus_dead=0.0` yet `a_dist=0.5915 > 0.20`, 3-bucket `collision_smear=0.9765`] -> `STAGE0_HARD_STOP`, Stages 1 & 2 skipped); `1.30.0` (`370/370` baseline SHA-256, `0` AST violations, single-kernel dual-GPU parity, `VERIFIED_CLEAN`), `1.30:0` (Stage-0 Napkin Probes `1A..5`, `1A/1B/3/4B_Core` `PASS`, `2/4A/4B_S250k/5a/5b` `FAIL` [`Core_88k` `0.2481 < 0.350`, `S_250k` `val_short=0.4767 < 0.485` & `a_dist=0.5260 > 0.20` despite `bar_sink_dist=0.4194 > fact=0.2511` & `corpus_dead=0.0`, 3-bucket `collision_smear=0.9586`] -> `STAGE0_HARD_STOP`, Stages 1 & 2 skipped); `1.31.0` (`370/370` baseline SHA-256, `449/449` dataset shards, `0` AST violations, single-kernel dual-GPU parity, `VERIFIED_CLEAN`), `1.31:0` (Stage-0 Napkin Probes `1A..5`, `1A/1B/2/3` `PASS` [`muP` spread `14.78% -> 6.53% / 7.14%`], `4A/4B/5a/5b` `FAIL` [`Core_88k` `0.2352` vs `0.2221 < 0.345`, `S_250k` `DualSpeed val_short=0.4917 >= 0.485` & `a_dist_L1=0.0065` yet `a_diff_L1=0.0851 < 0.25` & `collision_smear=0.7049`] -> `STAGE0_HARD_STOP`, Stages 1 & 2 skipped); `1.32.0` (`POST_STAGE0_AUDIT=FAILED`, `failures=1`: `C3` `IMM-DualSpeed L1_mean_abs_z_patron_spread_pct=15.26% >= 12.0%`; `370/370` baseline SHA-256, `449/449` shards, `0` AST, `C1/C2/C4` & dual-GPU parity `PASS`), `1.32:0` (`L0` skip-drop `p_l0_drop=0.35` + unnormalized `aux_mse` `w=0.20`, `4B_S250k=0.8359` `PASS`, `5b val_short DualSpeed=0.5133` / `Standard=0.4950`, `dead_slots=0.0`, yet `5b L1` saturation `a_dist_L1=0.9863/0.9749, a_diff_L1=-0.0453/-0.0624` & `C3` `15.26%` -> `STAGE0_HARD_STOP`, Stages 1 & 2 skipped); `1.33.0` (`POST_STAGE0_AUDIT=FAILED`, `failures=1`: `C3` `IMM-DualSpeed` `16.35%/12.26%` & `IMM-Standard` `12.12% >= 12.0%`; `370/370` baseline SHA-256, `449/449` shards, `0` AST, `0` wiring bugs via hooks/`torch.equal`, `C1/C2/C4` & dual-GPU parity `<=1.91e-6/1.70e-5` `PASS`), `1.33:0` (`Around-L1 50%` + `L1_aux=0.0`, strongest stack selectivity `5b DualSpeed val_short=0.5367, a_dist_stack=0.0484, a_diff_stack=+0.3974, dead=0.0`, yet `L1` starved `a_fact_L1=0.1086, a_diff_L1=+0.0979`, `4B_s250k=0.2695`, `5a Core_88k=0.2359` -> `ARCHITECTURAL_HARD_STOP` & `STAGE0_HARD_STOP`, Stages 1 & 2 skipped); `1.34.0` (`STAGE1_ABORTED_SPEC_AUDIT_INTERCEPT`, `stage0_rev0_preserved=True`, `public_beat_claim=False`), `1.34:0` (`L0 tau=48` fade + Exact C3 `muP` + monotonic 5-tier `H=(1,2,4,6,8)`, `rev_0=747.28s`, `1A/1B/2/3/5b PASS`, `4A/4B_Core/5a FAIL` -> `STAGE1_ABORTED_SPEC_AUDIT_INTERCEPT`); `1.35.0` (`POST_STAGE0_AUDIT=VERIFIED_CLEAN`, `spec_diff_violations=0`, `failures=0`, `ARCHITECTURAL_HARD_STOP`, `STAGE0_HARD_STOP`, `public_beat_claim=False`, `is_general_model=False`, `160` campaigns, `PENDING=0`), `1.35:0` (`eta_k` linear key-write + `L0 tau=48` fade + Exact C3 `muP`, `rev_0=702.35s`, `1A/1B/3 PASS`, `C3` `10.74%/10.10%`, `5b err_unwritten 0.7661->0.0000/0.0203`, `Standard 5b PASS` `0.5067`, `DualSpeed` `a_fact_L1=0.4642` yet `dead=0.1875>0.125`, `XL_10M init_a0_gap=0.0457<0.05`, `4A=0.3672`, `4B=0.2070/0.8164`, `5a=0.2341/0.2227` -> `STAGE0_HARD_STOP`); `1.36.0` (`POST_STAGE0_AUDIT=VERIFIED_CLEAN`, `Gemini 4 Hydrogen XHigh`, `spec_diff_violations=0`, `failures=0`, `ARCHITECTURAL_HARD_STOP`, `STAGE0_HARD_STOP`, `public_beat_claim=False`, `is_general_model=False`, `161` campaigns, `PENDING=0`), `1.36:0` (`DualSpeed_L0` VIP `b_open=0.75, gamma_vip=1.50` frozen + `2,004 B`/head SPD8 + 4D `v0_seq` [`4.77e-7`, `176.2->50.5 MB`], `rev_0=711.825s`, `1A/1B/2/3/4A PASS` [`XL_10M a0_gap=0.0877`, `C3` `9.86%/10.10%`, `RTX 3060 145.52/46.75 ms/q`, `4A=0.9531`], `4B_S250k=0.8359 PASS`, `Standard 5b PASS` `0.5017`, `DualSpeed 5b val_short=0.5317` yet `dead=0.15625>0.125`, `4B_Core=0.2305`, `5a=0.2168/0.2281` -> `STAGE0_HARD_STOP`); `1.37.0` (`POST_STAGE0_AUDIT=VERIFIED_CLEAN`, `Gemini 4 Hydrogen XHigh`, `spec_diff_violations=0`, `failures=0`, `ARCHITECTURAL_HARD_STOP`, `STAGE0_HARD_STOP`, `public_beat_claim=False`, `is_general_model=False`, `162` campaigns, `PENDING=0`), `1.37:0` (5D-free 4-bank fusion [`all_5d=0`] + `135`-way GEMM + `2,004 B` SPD8 + smooth `z_slot` + `DualSpeed_L0 gamma_vip=3.00`, `rev_0=747.390s`, `1A/2/4A/4B_S250k PASS`, `RTX 3060 L4M 32k 128.14/41.10 ms/q`, `RTX 5070 L4M B4 1.16x`, **`5b PASS BOTH ARMS`** [`DualSpeed val_short=0.5100, a_diff_L1=+0.4253, corpus_dead=0.0000, active_write_dead=0.0000`], blocked by FP32 parity `1B mu0=2.58e-5` & `3 M_1M..XL_10M 4.44e-5..1.66e-3` [`abs<=2.15e-7`], `4B_Core=0.2188`, `5a=0.2752/0.2416` -> `STAGE0_HARD_STOP`)

## Lattice and rails

The controlled spine is a frozen shared slot ring, a typed law, and a rebuild. Free or soft emit does not replace that rebuild. These wins are design facts of that spine, not a general model.

### Methods

- **Factorized lattice x = mu_c + sigma_s** — SURVIVE. Shared frozen sigma is load-bearing. Per-cabinet sigma, thaw, and mu-only kill duck-to-gorilla. Code: `python/slotform/lattice.py` 25-174 `SharedSlotLattice` (main); `python/imm/lattice.py` 23-103 `FactorLattice` (cursor/modular-imm-directory-b0e1).
- **Typed law then hard rebuild emit** — SURVIVE. Address and word at T=1..4 hit 1.0 under the law. Free y-hat, soft snap, and Procrustes-free emit sit near chance. Code: `python/imm/rebuild_emit.py` 27-38 `rebuild_emit` (cursor/modular-imm-directory-b0e1); `python/imm/law_bank.py` 73-85 `apply_law` (cursor/modular-imm-directory-b0e1); `python/imm/geometry_world.py` 59-66 `rebuild` (cursor/geometry-cue-law-scorer-c136); `python/imm/geometry_world.py` 81-104 `apply_law` (cursor/geometry-cue-law-scorer-c136).
- **Two-step factorized history chooser** — SURVIVE. On a persistent law, one or two past frames reach the mirror/stay ceiling 3120/3200. Raw frames and the single frame stay near 0.20. Scoped to a law that persists. Code: `python/imm_best_methods_suite/encoder.py` 54-65 `encode_history` (cursor/best-methods-two-step-suite-32fa); `python/imm_best_methods_suite/chooser.py` 28-51 `fit_linear` (cursor/best-methods-two-step-suite-32fa); `python/imm_best_methods_suite/encoder.py` 85-89 `decode_rebuild_next` (cursor/best-methods-two-step-suite-32fa).
- **Net displacement of two law steps** — SURVIVE. Endpoints only. Unique two-step maps are 1920/1920. Mirror and stay share a net; mean P(true) is 0.492. The path with the middle frame stays 3120/3200. Scoped to a persistent law. Not query-only open-k. Code: `python/imm_net_law_motion/features.py` 59-75 `net_features` (cursor/net-law-motion-11da); `python/imm_net_law_motion/chooser.py` 28-51 `fit_linear` (cursor/net-law-motion-11da); `python/imm_net_law_motion/features.py` 148-155 `path_features` (cursor/net-law-motion-11da).

### Experiments

#### Frozen shared sigma versus slot drift

**VERIFIED**. Verify: VERIFIED. Version: `1.00`.

One shared frozen sigma ring keeps duck-to-gorilla at 1.0. Per-cabinet sigma falls to 0.049 and thawed sigma plus pooling falls to 0.063.

Scoped stability fact. It is not transfer onto a new domain and not open emit.

Key numbers: shared_frozen_gorilla=1.0, per_cab_gorilla=0.049, thaw_pool_gorilla=0.063.

Code: `python/slotform/lattice.py` 25-174 `SharedSlotLattice` (main); `python/imm/lattice.py` 23-103 `FactorLattice` (cursor/modular-imm-directory-b0e1).

Links: branch `cursor/slot-drift-ring-32ff`. store `docs/slot-drift-ring-verdict.md`.

#### Constrained multi-step emit

**VERIFIED**. Verify: VERIFIED. Version: `1.00`.

Encode, apply the law, rebuild, then catalog-emit locks T=1..4 at 1.0. Free raw, snap, and rollout sit at about 0.05.

Key numbers: law_t1_t4=1.0, free_raw=0.055, free_snap=0.049, free_rollout_t3=0.062.

Code: `python/imm/rebuild_emit.py` 27-38 `rebuild_emit` (cursor/modular-imm-directory-b0e1); `python/imm/geometry_world.py` 81-104 `apply_law` (cursor/geometry-cue-law-scorer-c136); `python/imm/geometry_world.py` 59-66 `rebuild` (cursor/geometry-cue-law-scorer-c136).

Links: branch `cursor/constrained-emit-multistep-32ff`. store `docs/constrained-emit-multistep-verdict.md`.

#### Emit from rebuilt x-prime versus law-id

**PARTIAL**. Version: `1.00`.

Catalog emit from rebuilt x-prime recovers address and word at 1.0 through T=4. Law-id alone cannot skip the geometry, and mix-at-y-hat stays soft-fail (0.019 and 0.154).

Key numbers: t1_t4_addr=1.0, mix_yhat_a=0.019, mix_yhat_b=0.154.

Code: `python/imm/geometry_world.py` 59-66 `rebuild` (cursor/geometry-cue-law-scorer-c136); `python/imm/rebuild_emit.py` 27-38 `rebuild_emit` (cursor/modular-imm-directory-b0e1).

Links: branch `cursor/emit-xprime-vs-lawid-a6ae`. store `docs/emit-xprime-vs-lawid-verdict.md`.

#### Pooled-context mu birth

**VERIFIED**. Verify: VERIFIED. Version: `1.00`.

A K-step pooled tau gate rejects the single-token spike (birth 0 at K=3 and K=5) and still invents a real gap (far birth 1.0). It does not buy emit fluency or open naming.

Key numbers: far_birth=1.0, spike_birth_k3=0.0, spawned_plus1=1.0, gorilla_after_birth=1.0.

| Arm | Verdict | Note |
|---|---|---|
| single_step | VERIFIED | spike birth 1.0, which the pool is there to reject |
| pooled_k3_mean | PASS | spike 0, far birth 1.0 |

Code: `python/imm/lattice.py` 23-103 `FactorLattice` (cursor/modular-imm-directory-b0e1).

Links: https://github.com/Mrpoink/Inventive-Machine-Model/pull/1. branch `cursor/pooled-mu-birth-91a2`. store `docs/pooled-birth-verdict.md`.

#### Crutch options campaign (IMM-37)

**PARTIAL**. Verify: VERIFIED. Version: `1.00`.

Each crutch's own winner clears its gate, and no arm drops the crutch and still clears it. Query-only k and open naming without bind stay closed. Not a public beat.

Key numbers: hard_rebuild_t1_t4=1.0, free_yhat_t1=0.0703, query_only_k=0.1865, ft_text_k=0.9922.

| Arm | Verdict | Note |
|---|---|---|
| hard_law_rebuild | PASS | emit lock; free and soft FAIL |
| shared_frozen | PASS | per-cab, thaw, mu-only, VQ FAIL |
| birth_beta_bind | PASS | char probe held 0 |
| ft_text_demo_vote | PASS | needs demos; unlabeled FAIL |
| pooled_k3_mean | PASS | single-step spike remains |

Code: `python/imm/rebuild_emit.py` 27-38 `rebuild_emit` (cursor/modular-imm-directory-b0e1); `python/imm/lattice.py` 23-103 `FactorLattice` (cursor/modular-imm-directory-b0e1).

Links: branch `cursor/crutch-options-campaign-bce3`. store `docs/crutch-options-campaign-final.md`, `docs/crutch-options-campaign-final.json`, `docs/crutch-campaign/00-preregister.md`, `docs/crutch-campaign/01-emit-lock.md`, `docs/crutch-campaign/02-frozen-sigma.md`, `docs/crutch-campaign/03-invent-bind.md`, `docs/crutch-campaign/04-text-traj-k.md`, `docs/crutch-campaign/05-pooled-birth.md`.

#### Anneal scaffold campaign (IMM-40)

**PARTIAL**. Verify: VERIFIED. Version: `1.00`.

Two of five scaffolds anneal. Unlabeled end-to-end context reaches k=0.709, and a shared cabinet prior keeps gorilla at 1.0. Invent-without-bind, soft snap, and open emit stay at the floor. Cold query-only k is 0.217.

Key numbers: anneal_cleared=2/5, e2e_k=0.709, cold_query_k=0.217, soft_t1=0.01, open_emit_t1=0.062, thaw_gorilla=0.148.

| Arm | Verdict | Note |
|---|---|---|
| e2e_middle_Lk | PASS | not query-only |
| shared_cab_prior | PASS | soft freeze, not a thaw |
| invent_without_bind | FAIL | held 0 |
| soft_snap | FAIL | t1 0.010 |
| open_emit | FAIL | t1 0.062 |

Code: `python/imm/geometry_world.py` 81-104 `apply_law` (cursor/geometry-cue-law-scorer-c136); `python/imm/geometry_world.py` 59-66 `rebuild` (cursor/geometry-cue-law-scorer-c136).

Links: store `docs/anneal-scaffold-campaign-final.md`, `docs/anneal-scaffold-campaign-final.json`.

#### Lattice stability fixes (IMM-39)

**VERIFIED**. Verify: VERIFIED. Version: `1.00`.

With the rails kept, stability training lifts k from 0.858 to 0.963. It does not drop the rails and it is not a public beat.

Key numbers: baseline_k=0.858, stability_k=0.963, delta_k=0.104.

Code: `python/imm/lattice.py` 23-103 `FactorLattice` (cursor/modular-imm-directory-b0e1); `python/slotform/lattice.py` 25-174 `SharedSlotLattice` (main).

Links: https://github.com/Mrpoink/Inventive-Machine-Model/pull/28. store `docs/lattice-stability-fixes-verdict.md`, `docs/lattice-stability-fixes-verdict.json`.

#### Rails-off versus matched ComposeTF (IMM-36)

**VERIFIED**. Verify: VERIFIED. Version: `1.00`.

The crutches are real. Free EmbMiddle competes on 4 of 5 open-task meters and loses the coding bracket. Rebuild-snap on continuous W x scores 0 and is harmful there. No public beat.

Key numbers: fair_compose_acc80=0.941, rebuild_snap_continuous=0.0, open_meters_compete=4/5.

Code: `python/experiment_fair_tf_benchmark.py` 239-414 `run_seed` (main).

Links: store `docs/rails-off-open-tasks-verdict.md`, `docs/rails-off-open-tasks-verdict.json`, `docs/rails-off-open-tasks-verify.json`.

#### Rails sticks audit (IMM-38)

**VERIFIED**. Verify: VERIFIED. Version: `1.00`.

Hard arithmetic on the disclosed rails holds. Soft readings that turn those rails into open-k, open naming, free emit, or a general model are invalidated.

VERIFIED means the audit recomputed. It is not a new capability pass.

Key numbers: invalidate_general_open_claims=True, invalidate_method_wholesale=False.

Code: `python/imm/rebuild_emit.py` 27-38 `rebuild_emit` (cursor/modular-imm-directory-b0e1); `python/imm/lattice.py` 23-103 `FactorLattice` (cursor/modular-imm-directory-b0e1).

Links: store `docs/rails-sticks-audit-verdict.md`, `docs/rails-sticks-audit-verdict.json`, `docs/scaffold-rails-compendium.md`, `docs/scaffold-rails-compendium.json`.

#### Best-stack full suite (IMM-33)

**VERIFIED**. Verify: VERIFIED. Version: `1.00`.

Frozen sigma, pooled birth, invent-bind, text-trajectory ICL, and constrained emit recompute together. Public continuity holds. No invented beat and not a general model.

Key numbers: public_beat_claim=False, is_general_model=False.

Code: `python/imm/lattice.py` 23-103 `FactorLattice` (cursor/modular-imm-directory-b0e1); `python/imm/rebuild_emit.py` 27-38 `rebuild_emit` (cursor/modular-imm-directory-b0e1).

Links: store `docs/best-stack-suite-verdict.md`, `docs/best-stack-suite-verdict.json`.

#### Best-stack bakeoff (IMM-41)

**PASS**. Verify: VERIFIED. Version: `1.00`.

Folding the anneal wins into the rails spine keeps text-ICL k at 0.960 and t4 at 0.971 against the prior rails. Mode bits stay banned. Not a public beat.

PASS against the prior rails stack only.

Key numbers: text_icl_k=0.96, t4=0.971, unlabeled_k_lift=0.154.

Code: `python/imm/geometry_world.py` 81-104 `apply_law` (cursor/geometry-cue-law-scorer-c136); `python/imm/geometry_world.py` 59-66 `rebuild` (cursor/geometry-cue-law-scorer-c136).

Links: store `docs/best-stack-bakeoff-verdict.md`, `docs/best-stack-bakeoff-numbers.json`.

#### Best methods with the two-step history chooser

**SURVIVE**. Verify: none yet. Version: `1.00`.

Persistent-law history, rebuild-fit, known-law emit, and demo vote hold together on the two-step lattice. Single-frame k is 640/3200. Bind without the register is 0/160. Free ridge address is 237/3200. Query-only open-k stays open. Not a public beat and not a general model.

The campaign word is SURVIVE under its own gate: the rails held and the pre-registered holes stayed inside their open bands. Hole arms are FAIL on purpose. No separate later audit.

Key numbers: composed_k=0.975, composed_correct=3120, composed_n=3200, nontie=3040/3040, emit_fit=1.0, wilson_low=0.9689944396337911, single_frame_k=0.2, iid_k=0.2, icl_k=1.0, free_emit=0.0740625, bind_with=1.0, bind_without=0.0, query_only_open_k_fixed=False, public_beat_claim=False, is_general_model=False.

| Arm | Verdict | Note |
|---|---|---|
| composed_two_step | SURVIVE | 3120/3200. Non-tie 3040/3040. Emit 3200/3200. |
| one_step_factorized | SURVIVE | 3120/3200. Same as two steps on these five laws. |
| rebuild_fit_after | SURVIVE | 3120/3200. Reads the after frame. |
| frozen_unrolled | SURVIVE | Same picks as rebuild-fit. |
| known_law_emit | SURVIVE | Address 3200/3200 at T=1 and T=4. Law given. |
| icl_demo_vote | SURVIVE | 3200/3200 with four demos. |
| frozen_sigma_decode | SURVIVE | 9600/9600 exact frames. |
| invent_bind | SURVIVE | 160/160. Invent-time register. |
| pooled_birth_far | SURVIVE | 80/80. |
| single_frame | FAIL | 640/3200. Query-only open-k stays open. |
| two_step_raw | FAIL | 613/3200. |
| iid_two_step | FAIL | 640/3200. |
| free_ridge_emit | FAIL | Address 237/3200. |
| copy_frame_emit | FAIL | Address 720/3200. |
| icl_no_demo | FAIL | 640/3200. |
| invent_no_bind | FAIL | 0/160. |
| pooled_birth_spike | FAIL | 0/80. |
| per_cabinet_sigma | FAIL | Slot 270/3200. |
| history_frozen | FAIL | 640/3200. |
| history_shuffled | FAIL | 662/3200. |
| label_shuffle | FAIL | 27232/128000. |
| two_step_argmax | SURVIVE | 3120/3200. Unfitted. Reported. |
| icl_ridge_map | FAIL | Address 23/3200. Reported. |

Code: `python/imm_best_methods_suite/encoder.py` 54-65 `encode_history` (cursor/best-methods-two-step-suite-32fa); `python/imm_best_methods_suite/chooser.py` 28-51 `fit_linear` (cursor/best-methods-two-step-suite-32fa); `python/imm_best_methods_suite/score.py` 14-22 `law_energies` (cursor/best-methods-two-step-suite-32fa); `python/imm_best_methods_suite/score.py` 30-54 `factorized_unroll_decode` (cursor/best-methods-two-step-suite-32fa); `python/imm_best_methods_suite/rails.py` 44-51 `vote_from_demos` (cursor/best-methods-two-step-suite-32fa); `python/imm_best_methods_suite/rails.py` 109-128 `bind_hits` (cursor/best-methods-two-step-suite-32fa); `python/imm_best_methods_suite/world.py` 78-98 `apply_law` (cursor/best-methods-two-step-suite-32fa); `python/imm_best_methods_suite/protocol.py` 419-565 `judge_campaign` (cursor/best-methods-two-step-suite-32fa); `python/imm_best_methods_suite/protocol.py` 169-373 `run_seed` (cursor/best-methods-two-step-suite-32fa).

Links: https://github.com/Mrpoink/Inventive-Machine-Model/pull/63. branch `cursor/best-methods-two-step-suite-32fa`. store `docs/best-methods-two-step-suite-verdict.md`, `docs/best-methods-two-step-suite-numbers.json`, `docs/best-methods-two-step-suite-preregister.md`.

#### Net displacement of a persistent law

**SURVIVE**. Verify: none yet. Version: `1.00`.

Two-step endpoints name plus1, plus3, and hypernym on 1920/1920 held rows and leave mirror against stay at a coin, mean P(true) 0.492. Pooled k is 2560/3200, the pre-registered ceiling. The factorized path is 3120/3200. The single frame is 640/3200. At eight steps the held hypernym closes its cycle and k falls to 1280/3200. Not query-only open-k, not a public beat, and not a general model.

The campaign word is SURVIVE under its own gate: the net names the three unique two-step maps and the soft scores leave mirror against stay unresolved. The path stays ahead by 560 rows. No separate later audit.

Key numbers: net_correct=2560, net_n=3200, net_k=0.8, unique=1920/1920, collision_p_true=0.49175029622930355, wilson_low=0.7857848978999491, path_k=0.975, single_frame_k=0.2, iid_k=0.200625, sigma_only_k=0.4175, h8_k=0.4, emit_k=0.825, query_only_open_k_fixed=False, public_beat_claim=False, is_general_model=False.

| Arm | Verdict | Note |
|---|---|---|
| net_h2_delta_linear | SURVIVE | 2560/3200. Unique maps 1920/1920. Collision P(true) 0.492. |
| path_h2_factorized_linear | SURVIVE | 3120/3200. Comparison. Keeps the middle frame. |
| net_h2_scalars_linear | SURVIVE | 2560/3200. Reported. Plane coordinates left out. |
| net_h2_template_argmax | SURVIVE | 2560/3200. Reported. No fit. |
| single_frame | FAIL | 640/3200. Query-only open-k stays open. |
| iid_world | FAIL | 642/3200. |
| label_shuffle | FAIL | Mean 0.189 over 40 permutations. |
| frozen_net | FAIL | 640/3200. |
| shuffled_start | FAIL | 661/3200. |
| net_h2_sigma_only_linear | FAIL | 1336/3200. Reported. |
| net_h2_template_softmax_draw | FAIL | 1377/3200. Reported. |

Code: `python/imm_net_law_motion/features.py` 59-75 `net_features` (cursor/net-law-motion-11da); `python/imm_net_law_motion/chooser.py` 28-51 `fit_linear` (cursor/net-law-motion-11da); `python/imm_net_law_motion/features.py` 148-155 `path_features` (cursor/net-law-motion-11da); `python/imm_net_law_motion/protocol.py` 118-284 `run_seed` (cursor/net-law-motion-11da); `python/imm_net_law_motion/protocol.py` 303-548 `judge` (cursor/net-law-motion-11da).

Links: https://github.com/Mrpoink/Inventive-Machine-Model/pull/64. branch `cursor/net-law-motion-11da`. store `docs/net-law-motion-verdict.md`, `docs/net-law-motion-numbers.json`, `docs/net-law-motion-preregister.md`.

#### Chooser cue ablations

**PASS**. Verify: VERIFIED. Version: `1.00`.

Mode bits and ICL demos recover k under the pre-registered gates, and query-only x stays at chance. Mode bits are an oracle channel: noise on the geometry still leaves k at 1.0.

Campaign overall is PASS. The mode-bit arm is VOID as an open-k claim.

Key numbers: mode_bits_k=1.0, query_only_is_chance=True.

| Arm | Verdict | Note |
|---|---|---|
| mode_bits | VOID | oracle side channel, not open-k |
| icl_demos | PASS | needs demos |
| query_only | FAIL | chance |

Code: `python/imm/law_bank.py` 104-136 `vote_discrete_law` (cursor/modular-imm-directory-b0e1); `python/imm/geometry_world.py` 81-104 `apply_law` (cursor/geometry-cue-law-scorer-c136).

Links: https://github.com/Mrpoink/Inventive-Machine-Model/pull/7. store `docs/chooser-cue-ablations.md`.

## Query-k and open-k

A single lattice point does not carry the law index. A direction planted in that point is readable on held-out cabinets; the untagged point is not. A writer trained on demos and step-pair labels also leaves held-out query-only k at 0.198. An unlabeled step, or in-context demos of that step, can. Mode bits are an oracle and do not count as open-k.

### Methods

- **Query-only law index from one frame** — FAIL. Pooled k stays near 0.20. Shared isometries on the sigma circle are not separable from x. Code: `python/experiment_query_only_k_repair.py` 831-856 `invariant_features` (cursor/query-only-k-repair-4f8f); `python/experiment_query_only_k_repair.py` 1339-1504 `judge_campaign` (cursor/query-only-k-repair-4f8f).
- **Planted law direction inside the query** — SURVIVE. A linear chooser on q = μ + σ + 0.5 v_k scores held-out k=0.943. Untagged q is 0.202. Scoped to the planted tag. No hostile re-score yet. Code: `python/imm_query_cue_inject/chooser.py` 8-54 `fit_linear` (cursor/query-cue-inject-2ccb); `python/imm_query_cue_inject/world.py` 86-98 `queries` (cursor/query-cue-inject-2ccb); `python/imm_query_cue_inject/protocol.py` 86-187 `judge` (cursor/query-cue-inject-2ccb).
- **Writer trained to mark the query** — FAIL. A writer trained on step-pair labels and two demo steps scores held-out k=0.198. Untagged and shuffled controls stay at chance. The coupled slot-residue world scores 1.0, so the trainer fits a cue when the query contains one. Code: `python/imm_learned_query_cue/model.py` 55-57 `writer_mark` (cursor/learned-query-cue-e4d0); `python/imm_learned_query_cue/model.py` 60-68 `eval_marked_query` (cursor/learned-query-cue-e4d0); `python/imm_learned_query_cue/protocol.py` 359-456 `judge_campaign` (cursor/learned-query-cue-e4d0).
- **Unlabeled-step rebuild-fit scorer** — SURVIVE. s is the fraction of decoded steps a law rebuilds. It needs the step. One frame is blank. Code: `python/imm/geometry_cue.py` 47-76 `explained_step_scores` (cursor/geometry-cue-law-scorer-c136); `python/experiment_geometry_cue_law_scorer.py` 146-416 `run_seed` (cursor/geometry-cue-law-scorer-c136); `python/imm/geometry_world.py` 59-66 `rebuild` (cursor/geometry-cue-law-scorer-c136).
- **Attention over the unlabeled step** — FALSIFIED. Argmax matches the scorer, including the mirror/stay tie, and misses the pre-registered margin floor of 0.50. Softmax does not recover k. Code: `python/imm/attention_motion.py` 70-102 `attended_step_scores` (cursor/attention-motion-k-dccf); `python/experiment_attention_motion_k.py` 152-180 `_score_attention` (cursor/attention-motion-k-dccf).
- **CE sidecar and known-step memory** — PARTIAL. The MLP clears its gates at k=0.594 and does not beat rebuild-fit s at 0.977. Linear CE on the step and attention over stored steps miss the margin and stay near chance. Code: `python/imm/ce_sidecar.py` 158-218 `fit_sidecar` (cursor/ce-step-sidecar-4814); `python/imm/ce_sidecar.py` 242-272 `memory_class_scores` (cursor/ce-step-sidecar-4814).
- **Harder losses on the unlabeled step** — PARTIAL. Hinge, focal CE, InfoNCE, a rebuild residual, and distillation do not beat rebuild-fit s at k=0.977. Distillation and plain CE survive. Focal reaches k=0.650 and misses the probability floor. The residual matches s and misses the squared-distance floor. InfoNCE and one frame stay near chance. Code: `python/imm/step_losses.py` 30-48 `residual_scores` (cursor/harder-step-losses-43b6); `python/imm/step_losses.py` 290-315 `fit_mlp` (cursor/harder-step-losses-43b6).
- **Focal CE on the large EmbMiddle** — PARTIAL. Focal on d=256, hidden=1024 is 2018/4096 pooled and 673/1024 fresh. Plain CE on the same trunk is 2250/4096 and 624/1024. Rebuild-fit s stays 4003/4096 and 994/1024. Code: `python/imm/focal_large.py` 64-81 `focal_grad` (cursor/focal-large-model-2534); `python/imm/focal_large.py` 221-262 `fit_classifier` (cursor/focal-large-model-2534).
- **Focal plus distill and train noise** — PARTIAL. Focal plus distill on the width-64 sidecar survives at 2281/4096 and does not beat plain CE, focal, distillation, or rebuild-fit s. Train noise and the noisy combined loss miss the margin floor. One frame is 802/4096. Code: `python/imm/focal_distill.py` 56-65 `focal_distill_grad` (cursor/focal-distill-noise-e09d); `python/imm/focal_distill.py` 95-147 `fit_hardened` (cursor/focal-distill-noise-e09d).
- **Clean-step algorithmic hardness** — PARTIAL. Label smoothing plus soft-s is 2739/4096 and a gamma/temperature curriculum is 2575/4096. Both survive and beat plain CE. The gain is plus1. Hypernym falls to 2/861 and 7/861. Neither beats focal on every split or rebuild-fit s. Hard mining survives at 2512/4096 and misses the blind split. The tie penalty is 2718/4096 with margin 0.241. Code: `python/imm/hard_clean.py` 107-112 `smooth_soft_grad` (cursor/hard-clean-data-a459); `python/imm/hard_clean.py` 73-85 `curriculum_grad` (cursor/hard-clean-data-a459); `python/imm/hard_clean.py` 224-286 `fit_clean` (cursor/hard-clean-data-a459).
- **Unrolled residual and energy heads** — PARTIAL. A five-scalar unrolled residual head matches rebuild-fit s at 4003/4096. The energy head is 4002/4096. Soft-s on the same unroll is 4004/4096, one mirror/stay tie-row above s. All three beat plain CE at 2432/4096. None beat s. One frame is 802/4096. Code: `python/imm/unrolled_residual.py` 136-159 `unrolled_energies` (cursor/residual-energy-bakeoff-228c); `python/imm/unrolled_residual.py` 305-339 `fit_unrolled` (cursor/residual-energy-bakeoff-228c); `python/imm/energy_head.py` 67-123 `energy_energies` (cursor/residual-energy-bakeoff-228c); `python/imm/energy_head.py` 185-210 `fit_energy` (cursor/residual-energy-bakeoff-228c).
- **In-context or fine-tuned trajectory demos** — SURVIVE. Demos of the lattice step condition k. That is not query-only open-k. Code: `python/imm/icl_chooser.py` 47-73 `fit_linear_map` (cursor/modular-imm-directory-b0e1); `python/imm/icl_chooser.py` 74-95 `predict_closedform` (cursor/modular-imm-directory-b0e1); `python/imm/law_bank.py` 104-136 `vote_discrete_law` (cursor/modular-imm-directory-b0e1).

### Experiments

#### Query cue injected into geometry

**SURVIVE**. Verify: none yet. Version: `1.00`.

A planted direction inside the query is readable on held-out cabinets (k=0.943, Wilson lower 0.934). Untagged queries stay at 0.202. Removing the tag at test drops k to 0.209. A linear step displacement, which is not eligible, scores 0.284. This is not unmarked open-k and not a general model.

Key numbers: query_k=0.943359375, query_correct=2415, query_n=2560, query_wilson_low=0.9337228842213556, query_margin=0.8501365953864074, seed_min_k=0.861328125, alpha0_k=0.20234375, cue_removed_k=0.20859375, step_k=0.283984375, chance=0.2, winner=query_cue_linear.

| Arm | Verdict | Note |
|---|---|---|
| query_cue_linear | SURVIVE | 2415/2560. Planted tag. Not unmarked open-k. |
| alpha0_linear | FAIL | untagged query 0.202, near chance |
| step_delta_linear | FAIL | ineligible raw displacement 0.284. Above chance. Not a win. |

Code: `python/imm_query_cue_inject/chooser.py` 8-54 `fit_linear` (cursor/query-cue-inject-2ccb); `python/imm_query_cue_inject/protocol.py` 86-187 `judge` (cursor/query-cue-inject-2ccb); `python/imm_query_cue_inject/protocol.py` 418-435 `main` (cursor/query-cue-inject-2ccb); `python/imm_query_cue_inject/world.py` 86-98 `queries` (cursor/query-cue-inject-2ccb); `python/imm_query_cue_inject/test_invariants.py` 126-152 `test_judge_survive_fail_and_void` (cursor/query-cue-inject-2ccb).

Links: branch `cursor/query-cue-inject-2ccb`. PR https://github.com/Mrpoink/Inventive-Machine-Model/pull/60. store `docs/query-cue-inject-verdict.md`, `docs/query-cue-inject-numbers.json`, `docs/query-cue-inject-preregister.md`.

The campaign word is SURVIVE. No hostile re-score has been run, so this is not the audit sense of that label.

#### Learned query cue

**FAIL**. Verify: none yet. Version: `1.00`.

A writer trained on step-pair labels and two demo steps scores 507/2560 (0.198) on held-out cabinets. Wilson lower bound 0.183. Chance is 0.20. No-writer and alpha 0 are 513/2560. Shuffled labels are 496/2560. The demo encoder names the training law at about 0.995, and the coupled slot-residue world scores 2560/2560. No planted true-k direction. Not a general model.

Key numbers: query_k=0.198046875, query_correct=507, query_n=2560, query_wilson_low=0.18306639250568002, query_margin=0.34532631292076765, seed_min_k=0.173828125, seed_max_k=0.220703125, no_writer_k=0.200390625, alpha0_k=0.200390625, shuffle_k=0.19375, mark_dropped_k=0.198046875, demo_head_min=0.994140625, coupled_k=1.0, chance=0.2, winner=NONE.

| Arm | Verdict | Note |
|---|---|---|
| learned_writer | FAIL | 507/2560. Trained mark. Held-out cabinets stay at chance. |
| no_writer | FAIL | 513/2560. Raw query. |
| alpha0 | FAIL | 513/2560. Same predictions as no_writer. |
| shuffled | FAIL | 496/2560. Permuted training labels. |
| mark_dropped | FAIL | 507/2560. Eligible weights with the mark removed at test. |

Code: `python/imm_learned_query_cue/model.py` 55-57 `writer_mark` (cursor/learned-query-cue-e4d0); `python/imm_learned_query_cue/model.py` 60-68 `eval_marked_query` (cursor/learned-query-cue-e4d0); `python/imm_learned_query_cue/model.py` 180-212 `adam_fit` (cursor/learned-query-cue-e4d0); `python/imm_learned_query_cue/protocol.py` 359-456 `judge_campaign` (cursor/learned-query-cue-e4d0); `python/imm_learned_query_cue/protocol.py` 483-510 `run_campaign` (cursor/learned-query-cue-e4d0); `python/imm_learned_query_cue/__main__.py` 46-87 `main` (cursor/learned-query-cue-e4d0); `python/imm_learned_query_cue/world.py` 66-85 `apply_law` (cursor/learned-query-cue-e4d0); `python/imm_learned_query_cue/test_invariants.py` 122-152 `test_judge_fail_survive_void` (cursor/learned-query-cue-e4d0).

Links: branch `cursor/learned-query-cue-e4d0`. PR https://github.com/Mrpoink/Inventive-Machine-Model/pull/62. store `docs/learned-query-cue-verdict.md`, `docs/learned-query-cue-numbers.json`, `docs/learned-query-cue-preregister.md`.

The campaign word is FAIL. The writer was not given true k at eval. Held-out query-only k stays at chance. The coupled slot-residue control scores 1.0 and is not a canonical win.

#### Query-only law-k levers

**FAIL**. Verify: VERIFIED. Version: `1.00`.

No eligible lever closes query-only open-k. The hole stays open.

Key numbers: winner=NONE, hole_closed=False.

Code: `python/experiment_query_only_k_repair.py` 831-856 `invariant_features` (cursor/query-only-k-repair-4f8f).

Links: branch `cursor/query-only-k-levers-1b3f`. store `docs/query-only-k-levers-verdict.md`, `docs/query-only-k-levers-verdict.json`.

#### Query-only k repair

**FAIL**. Verify: VERIFIED. Version: `1.00`.

Invariant features of one lattice point score k=0.201. Within-isometry is 0.189, under the 0.45 indistinguishability line. One unlabeled step, which is not query-only, scores 0.977.

Key numbers: invariant_k=0.201, within_iso=0.189, orbit_delta_k=0.977, bayes_address_k=0.208, chance=0.2.

| Arm | Verdict | Note |
|---|---|---|
| invariant_symmetry | FAIL | k 0.201 |
| meta_selector | FAIL | k 0.198 |
| deltanet_fast_weight | FAIL | k 0.198 |
| energy_consistency | FAIL | k 0.200 |
| enumerate_snap | FAIL | k 0.209 |
| bayes_address | FAIL | k 0.208 |
| orbit_delta | SURVIVE | not eligible as query-only |

Code: `python/experiment_query_only_k_repair.py` 831-856 `invariant_features` (cursor/query-only-k-repair-4f8f); `python/experiment_query_only_k_repair.py` 399-405 `rebuild` (cursor/query-only-k-repair-4f8f); `python/experiment_query_only_k_repair.py` 1339-1504 `judge_campaign` (cursor/query-only-k-repair-4f8f); `python/experiment_query_only_k_repair.py` 1628-1685 `main` (cursor/query-only-k-repair-4f8f); `python/verify_query_only_k_repair.py` 77-179 `main` (cursor/query-only-k-repair-4f8f).

Links: branch `cursor/query-only-k-repair-4f8f`. store `docs/query-only-k-repair-verdict.md`, `docs/query-only-k-repair-verdict.json`, `docs/query-only-k-repair-preregister.md`.

#### Context-conditioned law-k

**PASS**. Verify: VERIFIED. Version: `1.00`.

Clean ICL demos alone reach k=0.849 and path t1/t4 of 0.889/0.902. Query-only stays at 0.197. The closed hole is the demo hole, not the query-only hole.

Key numbers: icl_k=0.849, icl_t1=0.889, icl_t4=0.902, query_only_k=0.197.

| Arm | Verdict | Note |
|---|---|---|
| icl_demos | PASS |  |
| query_only | FAIL |  |

Code: `python/imm/icl_chooser.py` 47-73 `fit_linear_map` (cursor/modular-imm-directory-b0e1); `python/imm/icl_chooser.py` 74-95 `predict_closedform` (cursor/modular-imm-directory-b0e1).

Links: store `docs/context-conditioned-k-verdict.md`, `docs/context-conditioned-k-verdict.json`.

#### K-collapse context gauge

**PASS**. Verify: VERIFIED. Version: `1.00`.

With mode bits off, the chooser is at chance at K=0 (k about 0.22) and first healthy at K=8 (k=0.850). No architectural collapse through K=128.

Key numbers: k0=0.22, k8=0.85, k8_t1=0.879, k8_t4=0.887, collapse_through=128.

Code: `python/imm/icl_chooser.py` 74-95 `predict_closedform` (cursor/modular-imm-directory-b0e1).

Links: store `docs/k-collapse-gauge-verdict.md`, `docs/k-collapse-gauge-verdict.json`.

#### Query-k method bake-off (IMM-34)

**PASS**. Verify: VERIFIED. Version: `1.00`.

Demo-coupled arms pass. task_mode_prefix leads at k=0.859 and text-trajectory ICL is a near tie. Unlabeled windows and soft snap fail. Fresh seed 7 flips the leader back to text-trajectory ICL.

PASS is not a query-only win. Mode bits are not open-k.

Key numbers: task_mode_prefix_k=0.859, unlabeled_window_k=0.356.

| Arm | Verdict | Note |
|---|---|---|
| task_mode_prefix | PASS | demos, not mode-bit open-k |
| text_traj_icl | PASS |  |
| unlabeled_window | FAIL | k 0.356 |
| soft_mix_snap | FAIL |  |

Code: `python/imm/law_bank.py` 104-136 `vote_discrete_law` (cursor/modular-imm-directory-b0e1); `python/imm/icl_chooser.py` 74-95 `predict_closedform` (cursor/modular-imm-directory-b0e1).

Links: store `docs/query-k-method-bakeoff-verdict.md`, `docs/query-k-method-bakeoff-verdict.json`.

#### Law theory bake-off (IMM-35)

**PASS**. Verify: VERIFIED. Version: `1.00`.

fewer_typed_laws with text ICL reaches k=0.892. Soft mix and ring-delta snap stay near chance (soft k=0.202). Fresh seed 7 flips the leader to the discrete bank. Not a displacement of text-trajectory ICL.

Key numbers: fewer_typed_k=0.892, soft_mix_k=0.202.

| Arm | Verdict | Note |
|---|---|---|
| fewer_typed_laws | PASS |  |
| discrete_bank_text_icl | PASS |  |
| soft_mix_snap | FAIL |  |
| ring_delta_snap | FAIL |  |

Code: `python/imm/law_bank.py` 73-85 `apply_law` (cursor/modular-imm-directory-b0e1); `python/imm/law_bank.py` 104-136 `vote_discrete_law` (cursor/modular-imm-directory-b0e1).

Links: store `docs/law-theory-bakeoff-verdict.md`, `docs/law-theory-bakeoff-verdict.json`.

#### Fine-tune versus ICL on text lattice trajectories (IMM-29)

**PASS**. Verify: VERIFIED. Version: `1.00`.

Both text-trajectory arms pass with mode bits banned. Offline fine-tune plus demo vote reaches k=0.992. Neural ICL reaches k=0.893. Both need the demos.

Key numbers: ft_k=0.992, icl_k=0.893, ft_t4=0.996, icl_t4=0.933.

| Arm | Verdict | Note |
|---|---|---|
| ft_text | PASS |  |
| icl_text | PASS |  |

Code: `python/imm/icl_chooser.py` 47-73 `fit_linear_map` (cursor/modular-imm-directory-b0e1); `python/imm/law_bank.py` 104-136 `vote_discrete_law` (cursor/modular-imm-directory-b0e1).

Links: store `docs/ft-vs-icl-text-verdict.md`, `docs/ft-vs-icl-text-verdict.json`.

#### ICL semantic motion (IMM-26)

**PASS**. Verify: VERIFIED. Version: `1.00`.

Lattice before-and-after demos under a fixed law reach k=0.849. A glossary of words alone falls to 0.206.

Key numbers: traj_k=0.849, traj_t4=0.902, word_only_k=0.206.

| Arm | Verdict | Note |
|---|---|---|
| traj_demos | PASS |  |
| word_only | FAIL |  |

Code: `python/imm/icl_chooser.py` 74-95 `predict_closedform` (cursor/modular-imm-directory-b0e1); `python/imm/geometry_world.py` 59-66 `rebuild` (cursor/geometry-cue-law-scorer-c136).

Links: store `docs/icl-semantic-motion-verdict.md`, `docs/icl-semantic-motion-verdict.json`.

#### Codec beta plus mode-bit laws (IMM-18)

**PASS**. Verify: VERIFIED. Version: `1.00`.

Carry and rebuild-aware packing lift bit survival under law-plus-rebuild from 0 to 1. Mode-bit k stays at 1.0 and remains an oracle. This does not open word-to-address naming.

Key numbers: law_rebuild_bits=1.0, prior_zero_bits=0.0, k_acc=1.0, zero_k=0.212.

| Arm | Verdict | Note |
|---|---|---|
| bit_carry | PASS |  |
| rebuild_aware | PASS |  |
| mode_bits_as_open_k | VOID | oracle channel |

Code: `python/imm/geometry_world.py` 59-66 `rebuild` (cursor/geometry-cue-law-scorer-c136).

Links: store `docs/codec-mode-bits-verdict.md`.

#### Geometry cue plus law scorer

**PARTIAL**. Verify: VERIFIED. Version: `1.00`.

The unlabeled-step scorer survives at k=0.977 with margin 0.955. One frame does not. Prototype distance is flat (margin 0.022) and falsified. Query-only open-k fails.

Key numbers: law_scorer_k=0.977, law_scorer_margin=0.955, prototype_k=0.602, prototype_margin=0.022, point_invariant_k=0.202, mirror_stay_ties=186.

| Arm | Verdict | Note |
|---|---|---|
| law_scorer | SURVIVE |  |
| multi_view_orbit | SURVIVE | same picks |
| unlabeled_traj_stubs | SURVIVE | same picks |
| invariant_features | SURVIVE | same step, opposite tie-break |
| law_prototypes_argmax | FALSIFIED | margin 0.022 |
| law_prototypes_softmax | FALSIFIED | k 0.201 |
| one_frame | FAIL |  |

Code: `python/imm/geometry_cue.py` 47-76 `explained_step_scores` (cursor/geometry-cue-law-scorer-c136); `python/imm/geometry_cue.py` 147-159 `prototype_scores` (cursor/geometry-cue-law-scorer-c136); `python/experiment_geometry_cue_law_scorer.py` 146-416 `run_seed` (cursor/geometry-cue-law-scorer-c136); `python/imm/geometry_gates.py` 565-606 `judge_campaign` (cursor/geometry-cue-law-scorer-c136); `python/verify_geometry_cue_law_scorer.py` 105-219 `main` (cursor/geometry-cue-law-scorer-c136); `python/imm/geometry_world.py` 59-66 `rebuild` (cursor/geometry-cue-law-scorer-c136).

Links: branch `cursor/geometry-cue-law-scorer-c136`. store `docs/geometry-cue-law-scorer-verdict.md`, `docs/geometry-cue-law-scorer-numbers.json`, `docs/geometry-cue-law-scorer-preregister.md`.

#### Attention over motion

**PARTIAL**. Verify: VERIFIED. Version: `1.00`.

Step attention argmax copies the law scorer (k=0.977) and misses the margin floor: 0.471 against 0.50. Softmax lands at 0.337. One frame matches the constant prior at 0.211. No new mechanism.

Key numbers: attention_step_k=0.977, attention_step_margin=0.471, margin_floor=0.5, softmax_k=0.337, one_frame_k=0.211, law_scorer_margin=0.955.

| Arm | Verdict | Note |
|---|---|---|
| attention_step_argmax | FALSIFIED |  |
| attention_step_softmax | FALSIFIED |  |
| attention_orbit_argmax | FALSIFIED |  |
| attention_orbit_softmax | FALSIFIED |  |
| attention_point_argmax | FALSIFIED |  |
| attention_point_softmax | FALSIFIED |  |
| law_scorer | SURVIVE |  |

Code: `python/imm/attention_motion.py` 70-102 `attended_step_scores` (cursor/attention-motion-k-dccf); `python/imm/attention_motion.py` 40-69 `explained_step_scores` (cursor/attention-motion-k-dccf); `python/experiment_attention_motion_k.py` 152-180 `_score_attention` (cursor/attention-motion-k-dccf); `python/imm/attention_gates.py` 621-669 `judge_campaign` (cursor/attention-motion-k-dccf); `python/verify_attention_motion_k.py` 103-230 `main` (cursor/attention-motion-k-dccf).

Links: branch `cursor/attention-motion-k-dccf`. store `docs/attention-motion-k-verdict.md`, `docs/attention-motion-k-numbers.json`, `docs/attention-motion-k-preregister.md`.

#### CE step sidecar

**PARTIAL**. Verify: VERIFIED. Version: `1.00`.

The MLP sidecar clears its gates at k=0.594 and margin 0.596, and loses to rebuild-fit s at k=0.977 and margin 0.955. Linear CE and known-step memory attention stay near chance. One frame stays near chance. No new win.

Key numbers: ce_mlp_k=0.594, ce_mlp_margin=0.596, ce_mlp_nontie_k=0.602, ce_linear_k=0.237, memory_argmax_k=0.224, memory_margin=0.006, one_frame_k=0.196, law_scorer_k=0.977, law_scorer_margin=0.955, beats_rebuild_fit=false.

| Arm | Verdict | Note |
|---|---|---|
| ce_mlp_concat | SURVIVE | k 0.594, does not beat s |
| ce_linear_delta | FALSIFIED | margin 0.016 |
| memory_attention_argmax | FALSIFIED | margin 0.006 |
| memory_attention_softmax | FALSIFIED | k 0.203 |
| ce_linear_point | FALSIFIED | one frame |
| ce_mlp_point | FALSIFIED | one frame |
| memory_point_argmax | FALSIFIED | one frame |
| memory_point_softmax | FALSIFIED | one frame |
| law_scorer | SURVIVE |  |

Code: `python/imm/ce_sidecar.py` 158-218 `fit_sidecar` (cursor/ce-step-sidecar-4814); `python/imm/ce_sidecar.py` 242-272 `memory_class_scores` (cursor/ce-step-sidecar-4814); `python/imm/ce_sidecar.py` 43-70 `explained_step_scores` (cursor/ce-step-sidecar-4814); `python/experiment_ce_step_sidecar.py` 172-223 `_score_sidecar` (cursor/ce-step-sidecar-4814); `python/imm/ce_gates.py` 713-764 `judge_campaign` (cursor/ce-step-sidecar-4814); `python/verify_ce_step_sidecar.py` 123-268 `main` (cursor/ce-step-sidecar-4814).

Links: https://github.com/Mrpoink/Inventive-Machine-Model/pull/51. branch `cursor/ce-step-sidecar-4814`. store `docs/ce-step-sidecar-verdict.md`, `docs/ce-step-sidecar-numbers.json`, `docs/ce-step-sidecar-preregister.md`.

#### Harder step losses

**PARTIAL**. Verify: VERIFIED. Version: `1.00`.

Hinge, focal CE, InfoNCE, a rebuild residual, and distillation on an unlabeled step do not beat rebuild-fit s at k=0.977 and margin 0.955. Distillation and plain CE survive. Focal reaches k=0.650 and misses the probability floor at margin 0.454. The residual matches s and misses the squared-distance floor at margin 0.471. InfoNCE and one frame stay near chance. No new win.

Key numbers: hinge_k=0.592, hinge_margin=0.389, focal_k=0.650, focal_margin=0.454, infonce_k=0.225, infonce_margin=0.106, residual_k=0.977, residual_margin=0.471, distill_k=0.551, distill_margin=0.642, plain_ce_k=0.594, plain_ce_margin=0.596, no_step_k=0.196, law_scorer_k=0.977, law_scorer_margin=0.955, beats_rebuild_fit=false, beats_plain_ce=false.

| Arm | Verdict | Note |
|---|---|---|
| hinge_mlp | FALSIFIED | margin 0.389 |
| focal_mlp | FALSIFIED | k 0.650, margin 0.454 |
| infonce_mlp | FALSIFIED | k 0.225 |
| rebuild_residual | FALSIFIED | same picks as s, margin 0.471 |
| distill_mlp | SURVIVE | k 0.551, does not beat s or plain CE |
| plain_ce | SURVIVE | 2432/4096, the published prior |
| no_step_ce | FALSIFIED | one frame |
| law_scorer | SURVIVE |  |

Code: `python/imm/step_losses.py` 30-48 `residual_scores` (cursor/harder-step-losses-43b6); `python/imm/step_losses.py` 290-315 `fit_mlp` (cursor/harder-step-losses-43b6); `python/imm/step_losses.py` 126-165 `infonce_loss_and_grad` (cursor/harder-step-losses-43b6); `python/experiment_harder_step_losses.py` 271-314 `_score_mlp_loss` (cursor/harder-step-losses-43b6); `python/imm/step_loss_gates.py` 756-819 `judge_campaign` (cursor/harder-step-losses-43b6); `python/verify_harder_step_losses.py` 141-297 `main` (cursor/harder-step-losses-43b6).

Links: https://github.com/Mrpoink/Inventive-Machine-Model/pull/52. branch `cursor/harder-step-losses-43b6`. store `docs/harder-step-losses-verdict.md`, `docs/harder-step-losses-numbers.json`, `docs/harder-step-losses-preregister.md`.

#### Focal CE on the large EmbMiddle

**PARTIAL**. Verify: VERIFIED. Version: `1.00`.

Focal CE on the large EmbMiddle (d=256, hidden=1024) is 2018/4096 pooled and 673/1024 fresh. Plain CE on the same trunk is 2250/4096 and 624/1024 and survives. Rebuild-fit s stays 4003/4096 and 994/1024. Focal misses pooled k 0.493 and within-isometry 0.581. No new win. Mode bits stay banned.

Key numbers: focal_pooled=2018/4096, focal_fresh=673/1024, plain_pooled=2250/4096, plain_fresh=624/1024, law_scorer_pooled=4003/4096, law_scorer_fresh=994/1024, beats_rebuild_fit=false, beats_plain_ce=false.

| Arm | Verdict | Note |
|---|---|---|
| focal_emb | FALSIFIED | pooled 2018/4096, fresh 673/1024 |
| plain_ce | SURVIVE | pooled 2250/4096, fresh 624/1024 |
| no_step_ce | FALSIFIED | one frame, 828/4096 |
| law_scorer | SURVIVE | 4003/4096, fresh 994/1024 |

Code: `python/imm/focal_large.py` 64-81 `focal_grad` (cursor/focal-large-model-2534); `python/imm/focal_large.py` 221-262 `fit_classifier` (cursor/focal-large-model-2534); `python/experiment_focal_large_model.py` 98-122 `explained_step_scores` (cursor/focal-large-model-2534); `python/experiment_focal_large_model.py` 292-334 `_score_readout` (cursor/focal-large-model-2534); `python/imm/focal_large_gates.py` 647-710 `judge_campaign` (cursor/focal-large-model-2534); `python/verify_focal_large_model.py` 177-258 `main` (cursor/focal-large-model-2534).

Links: https://github.com/Mrpoink/Inventive-Machine-Model/pull/54. branch `cursor/focal-large-model-2534`. store `docs/focal-large-model-verdict.md`, `docs/focal-large-model-numbers.json`, `docs/focal-large-model-preregister.md`.

#### Focal plus distill and train noise

**PARTIAL**. Verify: VERIFIED. Version: `1.00`.

Focal plus distill on the width-64 sidecar is 2281/4096 pooled (k=0.557, margin 0.621) and 756/1024 fresh. It survives and does not beat plain CE at 2432/4096, focal at 2661/4096, distillation at 2257/4096, or rebuild-fit s at 4003/4096 and margin 0.955. Train noise is 2038/4096 and misses the margin floor. Noise plus focal+distill is 1839/4096 and misses the floor. One frame is 802/4096. No new win. Mode bits stay banned.

Key numbers: focal_distill_pooled=2281/4096, focal_distill_k=0.557, focal_distill_margin=0.621, focal_distill_fresh=756/1024, plain_ce_pooled=2432/4096, focal_pooled=2661/4096, distill_pooled=2257/4096, noise_ce_pooled=2038/4096, noise_focal_distill_pooled=1839/4096, no_step_pooled=802/4096, law_scorer_pooled=4003/4096, law_scorer_fresh=994/1024, beats_rebuild_fit=false, beats_plain_ce=false, beats_focal=false, beats_distill=false.

| Arm | Verdict | Note |
|---|---|---|
| focal_distill | SURVIVE | 2281/4096, margin 0.621, does not beat CE, focal, or distill |
| noise_ce | FALSIFIED | 2038/4096, margin 0.351 |
| noise_focal_distill | FALSIFIED | 1839/4096, margin 0.395 |
| focal_mlp | FALSIFIED | 2661/4096, margin 0.454 |
| distill_mlp | SURVIVE | 2257/4096, margin 0.642 |
| plain_ce | SURVIVE | 2432/4096, margin 0.596 |
| no_step_ce | FALSIFIED | 802/4096, one frame |
| law_scorer | SURVIVE | 4003/4096, margin 0.955 |

Code: `python/imm/focal_distill.py` 56-65 `focal_distill_grad` (cursor/focal-distill-noise-e09d); `python/imm/focal_distill.py` 95-147 `fit_hardened` (cursor/focal-distill-noise-e09d); `python/imm/focal_distill.py` 36-42 `slot_chord` (cursor/focal-distill-noise-e09d); `python/experiment_focal_distill_noise.py` 308-354 `_score_hardened` (cursor/focal-distill-noise-e09d); `python/imm/focal_distill_gates.py` 804-883 `judge_campaign` (cursor/focal-distill-noise-e09d); `python/verify_focal_distill_noise.py` 141-314 `main` (cursor/focal-distill-noise-e09d).

Links: https://github.com/Mrpoink/Inventive-Machine-Model/pull/55. branch `cursor/focal-distill-noise-e09d`. store `docs/focal-distill-noise-verdict.md`, `docs/focal-distill-noise-numbers.json`, `docs/focal-distill-noise-preregister.md`.

#### Hardness without dirtying the step

**PARTIAL**. Verify: VERIFIED. Version: `1.00`.

Label smoothing plus soft-s is 2739/4096 (k=0.669, margin 0.593) and the gamma/temperature curriculum is 2575/4096 (k=0.629, margin 0.553). Both survive and beat plain CE at 2432/4096. The gain is plus1; hypernym falls to 2/861 and 7/861. Neither beats focal at 2661/4096 on every split or rebuild-fit s at 4003/4096 and margin 0.955. Hard mining survives at 2512/4096 with margin 0.680 and misses the blind split, 1127/2048 against plain CE 1131/2048. The tie penalty is 2718/4096 with margin 0.241. One frame is 802/4096. No new win over s. Mode bits and train input noise stay banned.

Key numbers: smooth_soft_s_pooled=2739/4096, smooth_soft_s_k=0.669, curriculum_pooled=2575/4096, hard_mine_pooled=2512/4096, tie_penalty_pooled=2718/4096, tie_penalty_margin=0.241, plain_ce_pooled=2432/4096, focal_pooled=2661/4096, law_scorer_pooled=4003/4096, beats_rebuild_fit=false, beats_plain_ce=true, beats_focal=false.

| Arm | Verdict | Note |
|---|---|---|
| smooth_soft_s | SURVIVE | 2739/4096, margin 0.593, beats plain CE, plus1 719/866, hypernym 2/861 |
| curriculum | SURVIVE | 2575/4096, margin 0.553, beats plain CE, hypernym 7/861 |
| hard_mine | SURVIVE | 2512/4096, margin 0.680, blind 1127/2048 against CE 1131/2048 |
| tie_penalty | FALSIFIED | 2718/4096, margin 0.241 |
| focal_mlp | FALSIFIED | 2661/4096, margin 0.454 |
| plain_ce | SURVIVE | 2432/4096, margin 0.596 |
| no_step_ce | FALSIFIED | 802/4096, one frame |
| law_scorer | SURVIVE | 4003/4096, margin 0.955 |

Code: `python/imm/hard_clean.py` 107-112 `smooth_soft_grad` (cursor/hard-clean-data-a459); `python/imm/hard_clean.py` 73-85 `curriculum_grad` (cursor/hard-clean-data-a459); `python/imm/hard_clean.py` 148-166 `tie_penalty_grads` (cursor/hard-clean-data-a459); `python/imm/hard_clean.py` 224-286 `fit_clean` (cursor/hard-clean-data-a459); `python/experiment_hard_clean.py` 300-340 `_score_clean` (cursor/hard-clean-data-a459); `python/imm/hard_clean_gates.py` 802-872 `judge_campaign` (cursor/hard-clean-data-a459); `python/verify_hard_clean.py` 144-316 `main` (cursor/hard-clean-data-a459).

Links: https://github.com/Mrpoink/Inventive-Machine-Model/pull/56. branch `cursor/hard-clean-data-a459`. store `docs/hard-clean-verdict.md`, `docs/hard-clean-numbers.json`, `docs/hard-clean-preregister.md`.

#### Residual and energy bakeoff

**PARTIAL**. Verify: VERIFIED. Version: `1.00`.

A five-scalar unrolled residual head matches rebuild-fit s at 4003/4096 and margin 0.954. The anchored energy head is 4002/4096. Soft-s distillation into the same unroll is 4004/4096. All three survive and beat plain CE at 2432/4096. Fresh is 994/1024 for each attempt, the same count as s. Nontie accuracy is 1.000. The one-row gaps sit in the mirror/stay tie. No new win over s. One frame is 802/4096. Query-only open-k stays FAIL.

Key numbers: unrolled_residual_pooled=4003/4096, energy_hopfield_pooled=4002/4096, unrolled_distill_pooled=4004/4096, plain_ce_pooled=2432/4096, no_step_pooled=802/4096, law_scorer_pooled=4003/4096, law_scorer_fresh=994/1024, beats_rebuild_fit=false, beats_plain_ce=true, gap_closed=true.

| Arm | Verdict | Note |
|---|---|---|
| unrolled_residual | SURVIVE | 4003/4096, margin 0.954, same picks as s, beats plain CE |
| energy_hopfield | SURVIVE | 4002/4096, margin 0.954, one tie-row under s |
| unrolled_distill | SURVIVE | 4004/4096, margin 0.954, one tie-row above s, fresh 994/1024 |
| plain_ce | SURVIVE | 2432/4096, margin 0.596 |
| no_step_ce | FALSIFIED | 802/4096, one frame |
| law_scorer | SURVIVE | 4003/4096, margin 0.955 |

Code: `python/imm/unrolled_residual.py` 136-159 `unrolled_energies` (cursor/residual-energy-bakeoff-228c); `python/imm/unrolled_residual.py` 305-339 `fit_unrolled` (cursor/residual-energy-bakeoff-228c); `python/imm/energy_head.py` 67-123 `energy_energies` (cursor/residual-energy-bakeoff-228c); `python/imm/energy_head.py` 185-210 `fit_energy` (cursor/residual-energy-bakeoff-228c); `python/experiment_residual_energy.py` 279-519 `run_seed` (cursor/residual-energy-bakeoff-228c); `python/imm/residual_energy_gates.py` 858-929 `judge_campaign` (cursor/residual-energy-bakeoff-228c); `python/verify_residual_energy.py` 49-113 `main` (cursor/residual-energy-bakeoff-228c).

Links: https://github.com/Mrpoink/Inventive-Machine-Model/pull/57. branch `cursor/residual-energy-bakeoff-228c`. store `docs/residual-energy-bakeoff-verdict.md`, `docs/residual-energy-bakeoff-numbers.json`, `docs/residual-energy-bakeoff-preregister.md`.

#### Hole campaign

**FAIL**. Verify: VERIFIED. Version: `1.00`.

Open naming fails all five mechanisms. Query-only open-k fails all five. The public-protocol arm passes as fair-budget discipline, not as a benchmark beat.

Key numbers: open_naming=FAIL, query_only_open_k=FAIL, public_protocol=PASS, public_beat_claim=False.

Code: `python/experiment_query_only_k_repair.py` 831-856 `invariant_features` (cursor/query-only-k-repair-4f8f).

Links: branch `cursor/hole-campaign-97e5`. store `docs/hole-campaign-final.md`, `docs/hole-campaign/01-naming.md`, `docs/hole-campaign/02-query-k.md`, `docs/hole-campaign/03-public.md`.

#### General-model hole gauge

**FAIL**. Verify: VERIFIED. Version: `1.00`.

Two of four holes close, and only with ICL demos. Query-only k is 0.195. Open naming held register is 0. The walks headline is the +0.017 leak, not a beat.

Key numbers: icl_k=0.822, query_only_k=0.195, open_naming_held=0.0, walks_leak=0.017, half_icl_geom=0.555.

| Arm | Verdict | Note |
|---|---|---|
| icl_open_k | PASS |  |
| query_only_open_k | FAIL |  |
| open_naming | FAIL |  |
| public_continuity | FAIL | leak flagged, beat false |
| free_rollout_on_icl | PASS | rides ICL, not a fluent surface |

Code: `python/imm/icl_chooser.py` 74-95 `predict_closedform` (cursor/modular-imm-directory-b0e1); `python/experiment_fair_tf_benchmark.py` 239-414 `run_seed` (main).

Links: branch `cursor/general-model-hole-gauge-97e5`. store `docs/general-model-hole-gauge.md`.

## Invent, bind, and naming

Naming gates clear when a string is observed at invent time and written into clothing. They fail without that bind. Character bits can round-trip spelling and still are not open word-to-address naming.

### Methods

- **Birth plus beta bind** — SURVIVE. Held register is 1.0 with bind and 0 without it. This is invent-time clothing, not unsupervised orthography. Code: `python/imm/delta_hebbian.py` 42-46 `hebbian_bind` (cursor/modular-imm-directory-b0e1); `python/imm/delta_hebbian.py` 65-91 `delta_rule_bind` (cursor/modular-imm-directory-b0e1).
- **Pooled mu birth** — SURVIVE. See the pooled-birth experiment. Single-step spikes are rejected only by the pool. Code: `python/imm/lattice.py` 23-103 `FactorLattice` (cursor/modular-imm-directory-b0e1).

### Experiments

#### Character bit codec

**PARTIAL**. Verify: VERIFIED. Version: `1.00`.

Closed-form bit codecs round-trip held-out spelling at 1.0 and then lose every bit under law-plus-rebuild (survival 0). Lexicon register held is 0. Open word-to-address naming stays shut.

Key numbers: held_rt=1.0, law_survive=0.0, lexicon_held=0.0.

| Arm | Verdict | Note |
|---|---|---|
| dim_sign | PARTIAL |  |
| slot_phase | PARTIAL |  |
| learned_bij | FAIL | needs a branch; law survival 0 |
| lexicon_register | FAIL |  |

Code: `python/imm/geometry_world.py` 59-66 `rebuild` (cursor/geometry-cue-law-scorer-c136).

Links: store `docs/character-bit-codec-verdict.md`.

#### Open-naming levers

**PASS**. Verify: VERIFIED. Version: `1.00`.

Birth plus beta, and the thin register, hit held 1.0 when the string is bound at invent. Beta from mu and sigma alone is 0. A pre-filled lexicon stays at held 0. This is not unsupervised naming.

Conditional PASS. The stricter hole-campaign naming mechanisms remain FAIL.

Key numbers: birth_beta_held=1.0, thin_held=1.0, mu_sigma_held=0.0, lexicon_held=0.0.

| Arm | Verdict | Note |
|---|---|---|
| birth_beta_bind | PASS |  |
| birth_thin_register | PASS |  |
| beta_from_mu_sigma | FAIL |  |
| lexicon_register | FAIL |  |

Code: `python/imm/delta_hebbian.py` 42-46 `hebbian_bind` (cursor/modular-imm-directory-b0e1).

Links: branch `cursor/open-naming-levers-572f`. store `docs/open-naming-levers-verdict.md`, `docs/open-naming-levers-verdict.json`.

#### Invent plus bind naming suite (IMM-21)

**PASS**. Verify: VERIFIED. Version: `1.00`.

The same bind arms hold on the naming gates. Fair public numbers stay similar to published, and the naming stack does not move them. The 12k/25-epoch walks bump is a leak, not a beat.

Key numbers: birth_beta_held=1.0, fair_geom_acc80=0.9412173117078524, fair_tf_acc80=0.9182649266188804, walks_leak=0.017.

Code: `python/imm/delta_hebbian.py` 42-46 `hebbian_bind` (cursor/modular-imm-directory-b0e1); `python/experiment_fair_tf_benchmark.py` 239-414 `run_seed` (main).

Links: branch `cursor/naming-invent-bind-suite-d2c7`. store `docs/naming-invent-bind-suite-verdict.md`, `docs/naming-invent-bind-suite-verdict.json`.

#### Delta-rule binding versus Hebbian (IMM-46)

**PASS**. Verify: VERIFIED. Version: `1.00`.

Normalized delta-rule binding matches the Hebbian invent-bind gates: held 1.0 with the observation and 0.0 without it. It does not remove the bind.

PASS means it meets the Hebbian gate. It is not a win over Hebbian and not open naming.

Key numbers: held_with_bind=1.0, held_without_bind=0.0, coords=0.031.

| Arm | Verdict | Note |
|---|---|---|
| normalized_delta_rule | PASS |  |
| hebbian_outer | PASS |  |
| softmax_dynamic_kv | PASS |  |

Code: `python/imm/delta_hebbian.py` 65-91 `delta_rule_bind` (cursor/modular-imm-directory-b0e1); `python/imm/delta_hebbian.py` 42-46 `hebbian_bind` (cursor/modular-imm-directory-b0e1).

Links: store `docs/delta-rule-binding-verdict.md`, `docs/delta-rule-binding-numbers.json`.

## CES, Hopfield, and Delta

Hard rebuild still locks emit. Energy-score and Hopfield descent do not replace it. A later mechanism audit withdrew the contractive-ES recipe claim. Sequence Delta holds on its coding proxies.

### Methods

- **Contractive energy-score emit** — FALSIFIED. The published pass was law-id conditioned. Unconditioned t4 is about 0.04. The recipe does not replace hard rebuild. Code: `python/imm/ces.py` 41-59 `energy_score_beta1` (cursor/modular-imm-directory-b0e1); `python/verified_repair/ces.py` 391-454 `run_ces_seed` (cursor/verified-repair-campaign-92bb).
- **Hopfield emit descent** — FAIL. Iterative descent stays near t1 0.13. Hard rebuild stays at 1.0. Code: `python/imm/ces.py` 41-59 `energy_score_beta1` (cursor/modular-imm-directory-b0e1).
- **Sequence Delta dynamics** — SURVIVE. Depth-keyed state, beta up to 2, and dynamic keys clear the coding proxies. This is not a walks headline. Code: `python/imm/delta_hebbian.py` 57-64 `seq_delta_step` (cursor/modular-imm-directory-b0e1); `python/imm/delta_hebbian.py` 92-95 `householder_matrix` (cursor/modular-imm-directory-b0e1); `python/imm/sequence_state.py` 115-188 `SequenceMemory` (cursor/modular-imm-directory-b0e1).
- **Block-orthogonal cyclic sigma** — SURVIVE. The cyclic law is hardcoded on the sigma plane. Thawing it scores 0. It is a design, not learned motion. Code: `python/imm/lattice.py` 23-103 `FactorLattice` (cursor/modular-imm-directory-b0e1); `python/imm/law_bank.py` 73-85 `apply_law` (cursor/modular-imm-directory-b0e1).

### Experiments

#### Foundational-form bakeoff (IMM-43)

**PARTIAL**. Verify: VERIFIED. Version: `1.00`.

Energy-score emit fails (t1 0.025) against hard rebuild at 1.0. Block-orthogonal cyclic sigma plus Hebbian bind passes, and the cyclic law is hardcoded. Naked thaw fails.

Key numbers: energy_score_t1=0.025, hard_rebuild_t1=1.0, block_orth=1.0, naked_thaw=0.125.

| Arm | Verdict | Note |
|---|---|---|
| energy_score_emit | FAIL |  |
| energy_score_flow | FAIL |  |
| soft_mix_snap | FAIL |  |
| hard_law_rebuild | PASS |  |
| block_orth_cyclic | PASS |  |
| hebbian_outer | PASS |  |
| naked_thaw | FAIL |  |

Code: `python/imm/ces.py` 41-59 `energy_score_beta1` (cursor/modular-imm-directory-b0e1); `python/imm/delta_hebbian.py` 42-46 `hebbian_bind` (cursor/modular-imm-directory-b0e1); `python/imm/law_bank.py` 73-85 `apply_law` (cursor/modular-imm-directory-b0e1).

Links: store `docs/foundational-form-bakeoff-verdict.md`, `docs/foundational-form-bakeoff-numbers.json`.

#### Contractive energy-score emit (IMM-44)

**FALSIFIED** (campaign said `PASS`). Verify: VERIFIED. Version: `1.00`.

The campaign called a law-conditioned free path a PASS (t4 0.871). The mechanism audit falsified the recipe: candidate minus law-id is about -0.20, and unconditioned t4 is about 0.04. The published t4 does not reproduce as a CES result.

Original campaign verdict was PASS. Standing after IMM-54 mechanism fixes is FALSIFIED.

Key numbers: campaign_free_t4=0.871, unconditioned_t4=0.04, candidate_minus_law_id=-0.199.

| Arm | Verdict | Note |
|---|---|---|
| law_conditioned_free_path | FALSIFIED | attribution withdrawn |
| hard_law_rebuild | PASS |  |
| soft_snap | FAIL |  |
| ces_replaces_hard_law | FALSIFIED |  |

Code: `python/imm/ces.py` 41-59 `energy_score_beta1` (cursor/modular-imm-directory-b0e1); `python/verified_repair/ces.py` 391-454 `run_ces_seed` (cursor/verified-repair-campaign-92bb).

Links: https://github.com/Mrpoink/Inventive-Machine-Model/pull/32. store `docs/contractive-es-emit-verdict.md`, `docs/contractive-es-emit-numbers.json`, `docs/mechanism-claim-fixes-verdict.md`.

#### Hopfield emit descent (IMM-45)

**FAIL**. Verify: VERIFIED. Version: `1.00`.

Unconditioned Hopfield descent reaches t1 0.127. Hard rebuild stays at 1.0. Contraction without a law id does not close emit.

Key numbers: hopfield_t1=0.127, hopfield_t4=0.092, hard_t1=1.0, energy_score_1step_t1=0.039.

| Arm | Verdict | Note |
|---|---|---|
| hard_law_rebuild | PASS |  |
| hopfield_descent | FAIL |  |
| hopfield_gd_descent | FAIL |  |
| energy_score_1step | FAIL |  |
| soft_mix_snap | FAIL |  |

Code: `python/imm/ces.py` 41-59 `energy_score_beta1` (cursor/modular-imm-directory-b0e1).

Links: store `docs/hopfield-emit-descent-verdict.md`, `docs/hopfield-emit-descent-numbers.json`.

#### Sequence Delta dynamics (IMM-47)

**PASS**. Verify: VERIFIED. Version: `1.00`.

Per-token sequence state reaches parent-state 0.919 and nest 0.970. Unlocking beta to 2 flips polarity from 0.167 to 0.927. Dynamic keys beat static character keys by 0.523 on state. Scoped to the coding proxy.

Key numbers: state=0.919, nest=0.97, bracket=0.944, polarity_at_beta2=0.927, static_state=0.396.

Code: `python/imm/delta_hebbian.py` 57-64 `seq_delta_step` (cursor/modular-imm-directory-b0e1); `python/imm/delta_hebbian.py` 92-95 `householder_matrix` (cursor/modular-imm-directory-b0e1); `python/imm/sequence_state.py` 115-188 `SequenceMemory` (cursor/modular-imm-directory-b0e1).

Links: store `docs/sequence-delta-dynamics-verdict.md`, `docs/sequence-delta-dynamics-numbers.json`.

#### Composed stack pipe (IMM-48)

**PARTIAL** (campaign said `PASS`). Verify: VERIFIED. Version: `1.00`.

The pipe's own gates passed against the prior rails, with hard rebuild still at 1.0 and soft snap failing. The contractive-ES piece of that pipe later lost its recipe claim, so the stack is not a free-emit pass.

Original verdict PASS. Standing is PARTIAL because the CES attribution was later falsified.

Key numbers: hard_rebuild=1.0, soft_snap_t1=0.7, public_beat_claim=False.

Code: `python/imm/ces.py` 41-59 `energy_score_beta1` (cursor/modular-imm-directory-b0e1); `python/imm/delta_hebbian.py` 57-64 `seq_delta_step` (cursor/modular-imm-directory-b0e1); `python/imm/delta_hebbian.py` 65-91 `delta_rule_bind` (cursor/modular-imm-directory-b0e1); `python/imm/law_bank.py` 73-85 `apply_law` (cursor/modular-imm-directory-b0e1).

Links: store `docs/composed-stack-pipe-verdict.md`, `docs/composed-stack-pipe-numbers.json`.

## RLS, fused layer, and the public half-ICL number

Sherman-Morrison RLS matches ridge in one pass. That is textbook least squares. It is not an IMM method beating a fair Transformer, and it does not put energy-score emit onto the public walks.

### Methods

- **Normalized RLS and ridge least squares** — SURVIVE. One-pass SM-RLS matches ridge at 0.727 on the fair half-ICL fold. The IMM label on that win is void. Code: `python/imm/nrls.py` 42-58 `nrls_step` (cursor/modular-imm-directory-b0e1); `python/imm/nrls.py` 71-93 `nrls_predict` (cursor/modular-imm-directory-b0e1); `python/imm/law_bank.py` 137-150 `fit_ridge_map` (cursor/modular-imm-directory-b0e1); `python/imm/icl_chooser.py` 47-73 `fit_linear_map` (cursor/modular-imm-directory-b0e1).
- **Unit-key Householder bound** — PARTIAL. Unit keys and beta in [0, 2] keep the operator norm at most 1. The bound is not sufficient for multi-step rollout, and CES without a law id does not read unseen laws. Code: `python/imm/delta_hebbian.py` 92-95 `householder_matrix` (cursor/modular-imm-directory-b0e1); `python/imm/ces.py` 41-59 `energy_score_beta1` (cursor/modular-imm-directory-b0e1).

### Experiments

#### RLS and CES walk bridge (IMM-50)

**FAIL**. Verify: VERIFIED. Version: `1.00`.

Lever 1 passes: one-pass SM-RLS equals ridge at 0.727, while Delta-LMS is 0.633. Lever 2 fails: CES conditioned on continuous context scores 0 on half-ICL.

Key numbers: sm_rls_half_icl=0.727, ridge_half_icl=0.727, delta_lms=0.633, ces_half_icl=0.0.

| Arm | Verdict | Note |
|---|---|---|
| sm_rls_one_pass | PASS |  |
| ces_on_continuous_context | FAIL |  |

Code: `python/imm/nrls.py` 42-58 `nrls_step` (cursor/modular-imm-directory-b0e1); `python/imm/ces.py` 41-59 `energy_score_beta1` (cursor/modular-imm-directory-b0e1); `python/imm/law_bank.py` 137-150 `fit_ridge_map` (cursor/modular-imm-directory-b0e1).

Links: store `docs/rls-ces-walk-bridge-verdict.md`, `docs/rls-ces-walk-bridge-numbers.json`.

#### Shared RLS-Delta layer (IMM-51)

**SURVIVE** (campaign said `PASS`). Verify: VERIFIED. Version: `1.00`.

The fused layer matches ridge and SM-RLS on half-ICL (0.734 versus 0.727) and matches sequence Delta on the coding proxy. Cold-k without the bind is 0. The IMM credit for that arithmetic was withdrawn; the least-squares statement stands.

Arithmetic SURVIVE. Selling it as an IMM-specific layer is VOID.

Key numbers: fused_half_icl=0.734, ridge=0.727, nest=0.961, cold_without_bind=0.0.

Code: `python/imm/nrls.py` 42-58 `nrls_step` (cursor/modular-imm-directory-b0e1); `python/imm/nrls.py` 71-93 `nrls_predict` (cursor/modular-imm-directory-b0e1); `python/imm/delta_hebbian.py` 57-64 `seq_delta_step` (cursor/modular-imm-directory-b0e1).

Links: https://github.com/Mrpoink/Inventive-Machine-Model/pull/39. store `docs/shared-rls-delta-layer-verdict.md`, `docs/shared-rls-delta-layer-numbers.json`.

#### Spectral stability and optional CES (IMM-51)

**PARTIAL** (campaign said `PASS`). Verify: VERIFIED. Version: `1.00`.

The unit-key beta<=2 lemma holds (max norm 1.000; beta>2 reaches 1.500). A beta<=2 bound does not carry rollout (in-bound t4 about 0.02). CES without a law id scores 0 on unseen laws. The follow-on that CES is optional should be withdrawn.

Key numbers: unit_beta_le_2_norm=1.0, beta_gt_2_norm=1.5, in_bound_t4=0.016, unseen_ces_without_law_id=0.0.

| Arm | Verdict | Note |
|---|---|---|
| householder_stable | SURVIVE |  |
| bound_sufficient | FALSIFIED |  |
| ces_optional_unseen | FALSIFIED |  |

Code: `python/imm/delta_hebbian.py` 92-95 `householder_matrix` (cursor/modular-imm-directory-b0e1); `python/imm/ces.py` 41-59 `energy_score_beta1` (cursor/modular-imm-directory-b0e1).

Links: https://github.com/Mrpoink/Inventive-Machine-Model/pull/39. store `docs/spectral-stability-ces-optional-verdict.md`, `docs/spectral-stability-ces-optional-numbers.json`.

#### Public best-method benchmark (IMM-49)

**VOID** (campaign said `PUBLIC_BEAT`). Verify: VERIFIED. Version: `1.00`.

The half-ICL number is real and it is not an IMM beat. Ridge at 0.727 beats the campaign's own Procrustes row at 0.555 and a meta-trained linear-attention peer at 0. The mechanism audit voided the IMM attribution: both IMM arms score 0, and the winner is textbook least squares. all_sup and walks do not move.

Campaign label PUBLIC_BEAT. Standing as an IMM claim is VOID.

Key numbers: ridge_half_icl=0.727, procrustes_half_icl=0.555, tf_half_icl=0.0, all_sup_geom=0.941, all_sup_tf=0.918, imm_arms=0.0.

| Arm | Verdict | Note |
|---|---|---|
| ridge_half_icl | SURVIVE | textbook least squares |
| imm_half_icl_beat | VOID |  |
| tf_scores_zero | FALSIFIED | a fair peer scores about 0.57 |
| walks_beat | FAIL |  |

Code: `python/imm/law_bank.py` 137-150 `fit_ridge_map` (cursor/modular-imm-directory-b0e1); `python/imm/nrls.py` 42-58 `nrls_step` (cursor/modular-imm-directory-b0e1); `python/imm/icl_chooser.py` 47-73 `fit_linear_map` (cursor/modular-imm-directory-b0e1); `python/experiment_fair_tf_benchmark.py` 239-414 `run_seed` (main).

Links: https://github.com/Mrpoink/Inventive-Machine-Model/pull/37. store `docs/public-best-method-benchmark-verdict.md`, `docs/public-best-method-benchmark-numbers.json`, `docs/mechanism-claim-fixes-verdict.md`.

## Public benchmarks and leaks

Fair-budget continuity with the published suite holds. There is no public beat. The walks +0.017 headline is a harness leak.

### Methods

- **Fair-budget walks protocol** — VERIFIED. 10k examples, 20 epochs, words_20k. Geom acc@0.8 is 0.941 and the matched Transformer is 0.918. Half-supervised is 0. Code: `python/experiment_fair_tf_benchmark.py` 239-414 `run_seed` (main); `python/verify_fair_tf_benchmark.py` 1-86 `main` (main); `python/benchmark_time_space.py` 81-203 `run_bench` (main).

### Experiments

#### Adversarial walks leak

**VOID** (campaign said `LEAK`). Version: `1.00`.

The published walks all-held number bit-matches fair geom embedding cosine. A 12k/25-epoch rerun sits about +0.017 higher and is a harness mismatch, not a beat. Fair 10k/20-epoch recovers the published 0.872582.

The campaign word is LEAK. The ledger label is VOID: the bump is not evidence of a better method.

Key numbers: fair_walks_all_held=0.8725821673870087, leak_budget_all_held=0.889773, delta=0.0172.

Code: `python/experiment_fair_tf_benchmark.py` 239-414 `run_seed` (main).

Links: branch `not-on-main`. store `docs/adversarial-walks-leak-verdict.md`.

#### Public law bank plus n+1

**PARTIAL**. Version: `1.00`.

Fair continuity with the published budget holds and the public-beat claim is false. Birth invent on that budget was recomputed later as verified, separate from the walks bump.

Key numbers: geom_acc80=0.9412, tf_acc80=0.9183, public_beat_claim=False.

Code: `python/experiment_fair_tf_benchmark.py` 239-414 `run_seed` (main); `python/geometry_tokenizer/tokenizer.py` 41-284 `GeometryTokenizer` (main).

Links: store `docs/public-law-bank-nplus1-results.md`, `docs/public-law-bank-nplus1-numbers.json`.

#### Clean public benchmark

**VERIFIED**. Verify: VERIFIED. Version: `1.00`.

Fair-budget continuity matches the published geom and Transformer numbers. public_beat_claim is false. Half-ICL in this run is Procrustes at 0.555, later superseded on that one fold by ridge.

VERIFIED continuity. Not a beat.

Key numbers: geom_acc80=0.941217, tf_acc80=0.918265, half_icl_procrustes=0.555, public_beat_claim=False.

Code: `python/experiment_fair_tf_benchmark.py` 239-414 `run_seed` (main); `python/verify_fair_tf_benchmark.py` 1-86 `main` (main).

Links: store `docs/clean-public-benchmark-verdict.md`, `docs/clean-public-benchmark-numbers.json`, `docs/clean-public-benchmark-verify.json`.

#### Time and space bake-off

**VERIFIED**. Verify: VERIFIED. Version: `1.00`.

Same fair-budget quality continuity. On that CPU run the geometry arm is about 2.4 times faster to train than the matched Transformer. Peak RSS is process-dominated. Not a quality beat.

Key numbers: train_speed_vs_tf=2.4, public_beat_claim=False.

Code: `python/benchmark_time_space.py` 81-203 `run_bench` (main); `python/experiment_fair_tf_benchmark.py` 239-414 `run_seed` (main).

Links: store `docs/time-space-benchmark-verdict.md`, `docs/time-space-benchmark-numbers.json`, `docs/time-space-benchmark-verify.json`.

#### Scale bake-off versus matched ComposeTF (IMM-25)

**VERIFIED**. Verify: VERIFIED. Version: `1.00`.

Capacity ladder on the fair-budget world. Continuity holds and public_beat_claim is false.

Key numbers: public_beat_claim=False, continuity_with_published=True.

Code: `python/experiment_fair_tf_benchmark.py` 239-414 `run_seed` (main).

Links: https://github.com/Mrpoink/Inventive-Machine-Model/pull/15. store `docs/scale-bakeoff-verdict.md`, `docs/scale-bakeoff-numbers.json`, `docs/scale-bakeoff-verify.json`, `docs/scale-bakeoff-adversarial-rebreak.md`, `docs/scale-bakeoff-adversarial-rebreak.json`.

#### Arm time, space, and train-budget tie (IMM-28)

**VERIFIED**. Verify: VERIFIED. Version: `1.00`.

Geom is EmbMiddle plus Procrustes and the Transformer is param-matched, on the fair-budget world. Continuity holds. No public beat.

Key numbers: public_beat_claim=False.

Code: `python/benchmark_time_space.py` 81-203 `run_bench` (main); `python/experiment_fair_tf_benchmark.py` 239-414 `run_seed` (main).

Links: store `docs/arm-budget-tie-verdict.md`, `docs/arm-budget-tie-verdict.json`, `docs/arm-budget-tie-verify.json`.

#### Structure in general train (IMM-30)

**VERIFIED**. Verify: VERIFIED. Version: `1.00`.

Mixing nested slot and cabinet walks into general training lifts nested middle cosine from 0.235 to 0.796. Trajectory address at t4 does not move off the floor. Not a public beat and not the text FT-versus-ICL run.

Key numbers: nested_cos_baseline=0.235, nested_cos_mix=0.796, traj_t4_addr_mix=0.001, coding_nest_delta=0.063.

Code: `python/imm/lattice.py` 23-103 `FactorLattice` (cursor/modular-imm-directory-b0e1).

Links: store `docs/structure-general-train-verdict.md`, `docs/structure-general-train-verdict.json`.

## Hostile audits and repairs

Re-checks keep the scoped arithmetic and throw out mechanism stories that the arithmetic does not support. A verify pass is not a new win.

### Experiments

#### Malicious method tear-down (IMM-32)

**SURVIVE** (campaign said `HOLDS`). Verify: VERIFIED. Version: `1.09`.

No attacked method claim broke on a hard recomputation. Soft wounds only. The FT-versus-ICL suite was absent from this tear. No public beat anywhere checked.

Campaign word HOLDS. Ledger label SURVIVE for the scoped claims that were attacked.

Key numbers: hard_broken=0, public_beat_claim=False.

Code: `python/experiment_fair_tf_benchmark.py` 239-414 `run_seed` (main).

Links: store `docs/malicious-method-tear-verdict.md`, `docs/malicious-method-tear-verdict.json`.

#### Hostile overall method audit (IMM-53)

**PARTIAL** (campaign said `HOLDS_SCOPED`). Verify: VERIFIED. Version: `1.09`.

Disclosed scoped arithmetic did not break on a live rerun. Every soft reading that upgrades the spine into a general model, open-k, open naming, or free emit is invalidated. Twenty-two scaffolds are named.

Key numbers: hard_broken=0, scaffolds_named=22, fused_half_icl=0.734, ridge=0.727.

Code: `python/imm/nrls.py` 42-58 `nrls_step` (cursor/modular-imm-directory-b0e1); `python/imm/rebuild_emit.py` 27-38 `rebuild_emit` (cursor/modular-imm-directory-b0e1).

Links: store `docs/hostile-overall-method-audit.md`, `docs/hostile-overall-method-audit.json`.

#### Large-model hostile review (IMM-54)

**PARTIAL** (campaign said `ARITHMETIC_HOLDS_ATTRIBUTIONS_INVALID`). Version: `1.09`.

The published numbers recompute and the causes named in the verdicts do not. Half-ICL, the fused if/else, the spectral story, CES-from-law-id, and gorilla transfer were the attributions under attack.

Key numbers: open_prs_reviewed=[26, 29, 32, 37, 39, 40].

Code: `python/imm/nrls.py` 42-58 `nrls_step` (cursor/modular-imm-directory-b0e1); `python/imm/ces.py` 41-59 `energy_score_beta1` (cursor/modular-imm-directory-b0e1).

Links: https://github.com/Mrpoink/Inventive-Machine-Model/pull/41. store `docs/large-model-hostile-review.md`, `docs/large-model-hostile-review.json`.

#### Mechanism-claim fixes (IMM-54)

**PARTIAL**. Verify: VERIFIED. Version: `1.09`.

Four claims survive, six are falsified, and three are void. The survivors are the fused least-squares identities. The voids are the IMM half-ICL beat and both gorilla-transfer claims. The falsified set includes a fair Transformer scoring about 0.57, a beta=2 rollout, and CES replacing hard law.

Key numbers: survive=4, falsified=6, void=3, fair_tf_half_icl=0.572, nrls_margin_acc80=0.12.

| Arm | Verdict | Note |
|---|---|---|
| HALF-ICL-IMM-BEAT | VOID |  |
| TF-SCORES-ZERO | FALSIFIED |  |
| FUSED-PEERS-RIDGE | SURVIVE |  |
| FUSED-CODING | SURVIVE |  |
| FUSED-P-SERVES-CODING | SURVIVE |  |
| SPECTRAL-HOUSEHOLDER-STABLE | SURVIVE |  |
| SPECTRAL-BOUND-SUFFICIENT | FALSIFIED |  |
| SPECTRAL-NONLINEAR-LAW | FALSIFIED |  |
| SPECTRAL-UNCOVERED | FALSIFIED |  |
| CES-RECIPE-ATTRIBUTION | FALSIFIED |  |
| CES-REPLACES-HARD-LAW | FALSIFIED |  |
| GORILLA-TRANSFER | VOID |  |
| GORILLA-ANNEAL | VOID |  |

Code: `python/imm/nrls.py` 42-58 `nrls_step` (cursor/modular-imm-directory-b0e1); `python/verified_repair/ces.py` 391-454 `run_ces_seed` (cursor/verified-repair-campaign-92bb).

Links: https://github.com/Mrpoink/Inventive-Machine-Model/pull/42. branch `cursor/mechanism-claim-fixes-7dd3`. store `docs/mechanism-claim-fixes-verdict.md`, `docs/mechanism-claim-fixes-numbers.json`, `docs/mechanism-claim-fixes-verify.json`.

#### Verified repair campaign

**PARTIAL**. Verify: VERIFIED. Version: `1.09`.

Three claims survive and six are falsified. A lattice arm does not beat NRLS (held acc@0.8 is 0 against 0.884). Unconditioned energy-score t4 is 0.040. Zero-shot gorilla transfer on a per-cabinet frame is 0.281. One labeled orientation bit and a real task-graph anneal survive, and that anneal does not transfer.

Key numbers: survive=3, falsified=6, void=0, nrls_held=0.884, lattice_held=0.0, uncond_t4=0.04, zero_shot_gorilla=0.281.

| Arm | Verdict | Note |
|---|---|---|
| HI-LATTICE-BEATS-NRLS | FALSIFIED |  |
| HI-TF-PEER | FALSIFIED |  |
| HI-TRAPS | SURVIVE |  |
| CE-UNCOND-HELD | FALSIFIED |  |
| CE-CONTEXT-HELD | FALSIFIED |  |
| GO-ZERO-SHOT | FALSIFIED |  |
| GO-ONE-BIT | SURVIVE |  |
| GO-ANNEAL | SURVIVE |  |
| GO-ANNEAL-TRANSFER | FALSIFIED |  |

Code: `python/verified_repair/ces.py` 391-454 `run_ces_seed` (cursor/verified-repair-campaign-92bb); `python/verified_repair/campaign.py` 66-86 `run_seeds` (cursor/verified-repair-campaign-92bb); `python/imm/nrls.py` 42-58 `nrls_step` (cursor/modular-imm-directory-b0e1).

Links: branch `cursor/verified-repair-campaign-92bb`. store `docs/verified-repair-campaign-verdict.md`, `docs/verified-repair-campaign-numbers.json`, `docs/verified-repair-preregister.md`.


#### Repaired Suite R1 — Non-Multiset Dynamics & Fair CausalTransformer (Stage 2d/2e Audit)

**FALSIFIED**. Verify: VERIFIED. Version: `1.09:R1`.

Audits Stage 2d/2e's >35pt CausalTransformer superiority claim on 10 pooled seeds (51-60) + 51_repeat (repeat_diff=0.0) + blind seed 8 on RTX 5070, fixing the active-vs-total param discrepancy (2r-S1-ZeroMeta 49,656 active_non_emb / 89,592 total vs CausalTF 85,776) and CausalTF Post-LN + span-pool bug. 2r-CausalTF-OriginalBug reproduces collapse (0.4235 +- 0.1340 Held Fixed, B8 0.4906). 2r-CausalTF-PreLN-SpanPool-85k (85,392) reaches 0.7578 +- 0.1009 (B8 0.8307, p=0.37500 vs S1-ZeroMeta). Causal intra-clause span-pooled 2r-CausalTF-ClauseSeg-50k (49,648 active) hits 0.8498 +- 0.0822 Held Fixed / 0.8513 +- 0.0809 Held Random (Cal NLL 1.2831, B8 0.6354) and 2r-CausalTF-ClauseSeg-85k (86,928) hits 0.8563 +- 0.0749 (B8 0.7510), versus 2r-S1-ZeroMeta (49,656 active) 0.8118 +- 0.1366 (B8 0.8031; paired Wilcoxon p=0.69531 vs 50k, p=1.00000 vs 85k). FALSIFIED. public_beat_claim=false. is_general_model=false.

Key numbers: s1_zerometa_active_params=49656, s1_zerometa_total_params=89592, s1_zerometa_held_fixed_mean=0.811849, s1_zerometa_held_fixed_std=0.136594, s1_zerometa_blind8=0.80306, tf_orig_bug_held_fixed_mean=0.423535, tf_orig_bug_held_fixed_std=0.134023, tf_preln_span85k_held_fixed_mean=0.757845, tf_clauseseg_50k_active_params=49648, tf_clauseseg_50k_held_fixed_mean=0.849837, tf_clauseseg_50k_held_fixed_std=0.082154, tf_clauseseg_50k_blind8=0.635417, tf_clauseseg_85k_held_fixed_mean=0.856283, tf_clauseseg_85k_held_fixed_std=0.074922, s1_vs_clauseseg50k_p=0.695312, s1_vs_clauseseg85k_p=1.0, s1_vs_preln_span85k_p=0.375, repeat_diff=0.0, public_beat_claim=False, is_general_model=False.

| Arm | Verdict | Note |
|---|---|---|
| 2r-S1-ZeroMeta | FALSIFIED | 49,656 active / 89,592 total; Held Fixed 0.8118 +- 0.1366 (B8 0.8031); fails >35pt TF superiority claim (p=0.69531 vs 50k) |
| 2r-CausalTF-OriginalBug | FAIL | 85,776 active; Held Fixed 0.4235 +- 0.1340 (B8 0.4906); reproduces Post-LN/span-pool bug |
| 2r-CausalTF-PreLN-SpanPool-85k | SURVIVE | 85,392 active; Held Fixed 0.7578 +- 0.1009 (B8 0.8307, p=0.37500) |
| 2r-CausalTF-ClauseSeg-50k | PASS | 49,648 active (1:1 parity); Held Fixed 0.8498 +- 0.0822 (B8 0.6354, p=0.69531 vs S1) |
| 2r-CausalTF-ClauseSeg-85k | PASS | 86,928 active; Held Fixed 0.8563 +- 0.0749 (B8 0.7510, p=1.00000 vs S1) |

Code: `python/imm_repaired_peer_review/r1_nonmultiset_tf.py` 1-600 `run_suite` (cursor/repaired-peer-review-suite); `python/verify_repaired_peer_review.py` 1-350 `main` (cursor/repaired-peer-review-suite).

Links: branch `cursor/repaired-peer-review-suite`. store `docs/repaired-r1-nonmultiset.md`, `public/data/repaired_r1_nonmultiset.json`, `docs/repaired-peer-review-results.md`, `public/data/verify_repaired_peer_review.json`.


#### Repaired Suite R2 — ProPara Next-State with Fair Baselines & Honest RLS (Stage 3a-3c Audit)

**FAIL**. Verify: VERIFIED. Version: `1.09:R2`.

Audits Stage 3a-3c ProPara state tracking across 10 pooled seeds (51-60) + 51_repeat (repeat_diff=0.0) + blind seed 8 on RTX 3060, enforcing causal state[t+1] next-state alignment, honest entity masking (removing is_seen oracle leak), and 0-param empirical baselines. 3r-ActionStep-Empirical (0p) leads at 0.8272 +- 0.0000 Held (0.7258 Overall, B8 0.8272), followed by 3r-CausalTF-NextState (87,365: 0.6327 +- 0.0143 Held, B8 0.6358), 3r-Majority-Present (0p: 0.6173 +- 0.0000 Held, B8 0.6173), and 3r-Unfactored-NextState (87,301: 0.6167 +- 0.0125 Held). 3r-ObsRLS-Honest-Persistent (86,541 active) scores 0.5759 +- 0.0250 Held / 0.5222 +- 0.0216 Overall (B8 0.5556), losing to CausalTF (p=0.00195) and Majority (p=0.00391), and tying Episodic (p=1.00000), with mdl_auroc=0.4304, mdl_fp=0.7614. FAIL. public_beat_claim=false. is_general_model=false.

Key numbers: actionstep_held_mean=0.82716, actionstep_overall_mean=0.725806, causaltf_held_mean=0.632716, causaltf_held_std=0.01433, majority_held_mean=0.617284, unfactored_held_mean=0.616667, obsrls_honest_persist_held_mean=0.575926, obsrls_honest_persist_held_std=0.02504, obsrls_honest_persist_overall_mean=0.522177, obsrls_honest_persist_blind8_held=0.555556, honest_persist_vs_causaltf_held_p=0.001953, honest_persist_vs_majority_held_p=0.003906, honest_persist_vs_episodic_held_p=1.0, mdl_auroc=0.43042, mdl_fp=0.761364, repeat_diff=0.0, public_beat_claim=False, is_general_model=False.

| Arm | Verdict | Note |
|---|---|---|
| 3r-ActionStep-Empirical | PASS | 0p empirical baseline; Held 0.8272 +- 0.0000 / Overall 0.7258 / B8 0.8272 |
| 3r-CausalTF-NextState | SURVIVE | 87,365 non-emb; Held 0.6327 +- 0.0143 (B8 0.6358); beats Honest-Persistent p=0.00195 |
| 3r-Majority-Present | SURVIVE | 0p; Held 0.6173 +- 0.0000 / Overall 0.5343 (B8 0.6173); beats Honest-Persistent Held p=0.00391 |
| 3r-Unfactored-NextState | SURVIVE | 87,301 non-emb; Held 0.6167 +- 0.0125 (B8 0.6173) |
| 3r-Stable-ZeroMeta | FAIL | 86,541 active non-emb; Held 0.5673 +- 0.0253 (B8 0.5556) |
| 3r-ObsRLS-Honest-Episodic | FAIL | 86,541 active non-emb; Held 0.5753 +- 0.0195, mdl_auroc=0.4692 |
| 3r-ObsRLS-Honest-Persistent | FAIL | 86,541 active non-emb; Held 0.5759 +- 0.0250 (B8 0.5556), mdl_auroc=0.4304, mdl_fp=0.7614 |
| 3r-ObsRLS-Stage3c-SeenOracle | FAIL | 97,037 active non-emb; Held 0.5660 +- 0.0257, mdl_auroc=0.4625 |

Code: `python/imm_repaired_peer_review/r2_propara_fair.py` 1-750 `run_suite` (cursor/repaired-peer-review-suite); `python/verify_repaired_peer_review.py` 1-350 `main` (cursor/repaired-peer-review-suite).

Links: branch `cursor/repaired-peer-review-suite`. store `docs/repaired-r2-propara.md`, `public/data/repaired_r2_propara.json`, `docs/repaired-peer-review-results.md`, `public/data/verify_repaired_peer_review.json`.


#### Repaired Suite R3 — Latent Physics (Un-Crippled Rivals, BayesCal-Dir & MultOp-GN-RLS)

**FAIL**. Verify: VERIFIED. Version: `1.09:R3`.

Audits Stages 4a-4d across 10 pooled seeds (51-60) + 51_repeat (repeat_diff=0.0) + blind seed 8 on RTX 5070, replacing ff=16 crippled baselines with un-crippled ff>=48 RoPE/GDN/Gated-TTT rivals (85,128-86,552 non-emb) and testing bidirectional Cayley 4r-MultOp-GN-RLS (86,356) + BayesCal-Dir. On Held-NovelCombo p2_all, 4r-ObsRLS-Additive (85,872) hits 0.4992 +- 0.1079 (Cal NLL 1.1936, B8 0.4648) and 4r-MultOp-GN-RLS hits 0.4966 +- 0.1251 (Cal NLL 1.3106, B8 0.3672; p=0.84570 vs Additive). Both retain a real ~+18pt win over un-crippled rivals (4r-TTT-Linear-Gated 0.3191 p=0.00781, 4r-CausalTF-RoPE 0.3051 p=0.00977, 4r-GatedDeltaNet 0.2561 p=0.00195), but fail the >=0.70 Held-NovelCombo gate and MultOp does not beat Additive. FAIL. public_beat_claim=false. is_general_model=false.

Key numbers: additive_seen_p2_all_acc=0.817708, additive_hs_p2_all_acc=0.802604, additive_hn_p2_all_dir_acc=0.499219, additive_hn_p2_all_dir_std=0.107873, additive_hn_cal_nll=1.193569, additive_blind8_hn_dir_acc=0.464844, multop_seen_p2_all_acc=0.866319, multop_hs_p2_all_acc=0.846745, multop_hn_p2_all_dir_acc=0.496615, multop_hn_p2_all_dir_std=0.125115, multop_hn_cal_nll=1.310553, multop_blind8_hn_dir_acc=0.367188, causaltf_hn_p2_all_acc=0.305078, gdn_hn_p2_all_acc=0.25612, ttt_hn_p2_all_acc=0.319141, multop_vs_additive_p=0.845703, multop_vs_ttt_p=0.007812, multop_vs_causaltf_p=0.009766, multop_vs_gdn_p=0.001953, repeat_diff=0.0, public_beat_claim=False, is_general_model=False.

| Arm | Verdict | Note |
|---|---|---|
| 4r-CausalTF-RoPE | SURVIVE | 85,128 non-emb; HN p2_all 0.3051 +- 0.0701 (Cal NLL 1.6033, B8 0.3060) |
| 4r-GatedDeltaNet | SURVIVE | 86,168 non-emb; HN p2_all 0.2561 +- 0.0185 (Cal NLL 1.4395, B8 0.2344) |
| 4r-TTT-Linear-Gated | SURVIVE | 86,552 non-emb; HN p2_all 0.3191 +- 0.0456 (Cal NLL 1.4004, B8 0.3060) |
| 4r-ObsRLS-Additive | PARTIAL | 85,872 active non-emb; Seen 0.8177, HS 0.8026, HN 0.4992 +- 0.1079 (B8 0.4648); +18pt win over rivals, <0.70 plateau |
| 4r-MultOp-GN-RLS | FAIL | 86,356 active non-emb; Seen 0.8663, HS 0.8467, HN 0.4966 +- 0.1251 (B8 0.3672); p=0.84570 vs Additive, <0.70 gate miss |

Code: `python/imm_repaired_peer_review/r3_latent_physics_multop.py` 1-1100 `run_suite` (cursor/repaired-peer-review-suite); `python/verify_repaired_peer_review.py` 1-350 `main` (cursor/repaired-peer-review-suite).

Links: branch `cursor/repaired-peer-review-suite`. store `docs/repaired-r3-latent-physics.md`, `public/data/repaired_r3_latent_physics.json`, `docs/repaired-peer-review-results.md`, `public/data/verify_repaired_peer_review.json`.


#### Repaired Suite R4 — Inductive FB15k-237 (Strict Train-Only Split & 0-Param CF Baselines)

**FALSIFIED**. Verify: VERIFIED. Version: `1.09:R4`.

Audits Stage 5a/5b inductive FB15k-237 across 10 pooled seeds (51-60) + 51_repeat (repeat_diff=0.0) + blind seed 8 on RTX 3060, enforcing strict train.txt-only purity (no valid/test candidate/marginal leak), 0-param CF baselines, and causal PermES neural rivals. 5r-Item-Ridge-CF (0p) leads at 0.4519 +- 0.0290 S2 all Filt Top-1 (Top-5 0.7378, B8 0.4647) and 5r-Cosine-kNN-CF (0p) hits 0.4386 +- 0.0287 (NLL 2.4320, B8 0.4429). 5r-CausalTF-PermES (120,064) hits 0.3731 +- 0.0563 (NLL 2.4240, B8 0.3071). 5r-SetObsRLS (120,056 active) scores 0.3611 +- 0.0357 (B8 0.3234, mdl_auroc=0.6867), losing to both 0p CF baselines (p=0.00195 vs Item-Ridge, p=0.00195 vs Cosine-kNN) and tying CausalTF-PermES (p=0.57422). FALSIFIED. public_beat_claim=false. is_general_model=false.

Key numbers: item_ridge_cf_s2_all_top1=0.451902, item_ridge_cf_s2_all_std=0.029043, item_ridge_cf_blind8=0.464674, cosine_knn_cf_s2_all_top1=0.438587, cosine_knn_cf_s2_all_std=0.028707, cosine_knn_cf_blind8=0.442935, causaltf_permes_s2_all_top1=0.373098, causaltf_permes_s2_all_std=0.056321, gdn_permes_s2_all_top1=0.27038, setobsrls_s2_all_top1=0.361141, setobsrls_s2_all_std=0.035695, setobsrls_blind8=0.32337, setobsrls_mdl_auroc=0.686658, setobsrls_vs_item_ridge_p=0.001953, setobsrls_vs_cosine_knn_p=0.001953, setobsrls_vs_causaltf_p=0.574219, setobsrls_vs_gdn_p=0.001953, repeat_diff=0.0, public_beat_claim=False, is_general_model=False.

| Arm | Verdict | Note |
|---|---|---|
| 5r-Relation-Marginal | SURVIVE | 0p; S2 all Top-1 0.2389 +- 0.0147 (B8 0.2473) |
| 5r-Cosine-kNN-CF | PASS | 0p; S2 all Top-1 0.4386 +- 0.0287 (NLL 2.4320, B8 0.4429); beats SetObsRLS p=0.00195 |
| 5r-Item-Ridge-CF | PASS | 0p; S2 all Top-1 0.4519 +- 0.0290 (Top-5 0.7378, B8 0.4647); beats SetObsRLS p=0.00195 |
| 5r-CausalTF-PermES | SURVIVE | 120,064 non-emb; S2 all Top-1 0.3731 +- 0.0563 (NLL 2.4240, B8 0.3071, p=0.57422) |
| 5r-GatedDeltaNet-PermES | SURVIVE | 120,080 non-emb; S2 all Top-1 0.2704 +- 0.0175 (B8 0.3207) |
| 5r-SetObsRLS | FALSIFIED | 120,056 active non-emb; S2 all Top-1 0.3611 +- 0.0357 (B8 0.3234, mdl_auroc=0.6867); loses to 0p CF p=0.00195 |

Code: `python/imm_repaired_peer_review/r4_fb15k237_cf.py` 1-750 `run_suite` (cursor/repaired-peer-review-suite); `python/verify_repaired_peer_review.py` 1-350 `main` (cursor/repaired-peer-review-suite).

Links: branch `cursor/repaired-peer-review-suite`. store `docs/repaired-r4-fb15k237.md`, `public/data/repaired_r4_fb15k237.json`, `docs/repaired-peer-review-results.md`, `public/data/verify_repaired_peer_review.json`.


#### Repaired Suite R5 — True Held-Out Template 3 & 32-Schema JSON Emission (Stage 7b Audit)

**PARTIAL**. Verify: VERIFIED. Version: `1.09:R5`.

Audits Stage 7b across 10 pooled seeds (51-60) + 51_repeat (repeat_diff=0.0) + blind seed 8 on RTX 5070, enforcing disjoint train templates (0,1,2) vs held template (3), 32-schema json.loads() grading, ShiftInvTrunk, and fair rivals. 7r-IMM-Additive (86,768 core, legacy absolute pos_emb) collapses to 0.0375 +- 0.0368 HS / 0.0206 +- 0.0207 HN E2E (B8 0.0000). 7r-Mamba2-SSD (86,936 core) leads pooled means at 0.3517 +- 0.2509 HS / 0.1778 +- 0.0990 HN E2E (B8 0.0891). 7r-IMM-MultOp (87,636 core) reaches 0.2308 +- 0.2346 HS / 0.1220 +- 0.1022 HN Greedy E2E (Verified B=4: 0.3233 HS / 0.1644 HN, p=0.01172, B8 Greedy 0.1938 / Verified 0.2703), beating Additive (p=0.00586) while NS vs rivals (p=0.37500 vs Mamba2) and missing >=0.65. PARTIAL. public_beat_claim=false. is_general_model=false.

Key numbers: mamba2_hs_e2e=0.351719, mamba2_hn_e2e=0.177812, mamba2_hn_std=0.09898, mamba2_blind8_hn_e2e=0.089063, multop_hs_greedy_e2e=0.230781, multop_hn_greedy_e2e=0.122031, multop_hs_verified_e2e=0.323281, multop_hn_verified_e2e=0.164375, multop_blind8_hn_greedy=0.19375, multop_blind8_hn_verified=0.270313, additive_hs_greedy_e2e=0.0375, additive_hn_greedy_e2e=0.020625, additive_blind8_hn_e2e=0.0, multop_vs_additive_p=0.005859, multop_verified_vs_greedy_p=0.011719, best_imm_vs_mamba2_p=0.375, repeat_diff=0.0, public_beat_claim=False, is_general_model=False.

| Arm | Verdict | Note |
|---|---|---|
| 7r-CausalTF-RoPE | SURVIVE | 87,560 core / 28,531 dec; HS 0.1273 / HN 0.0991 E2E (B8 0.1078) |
| 7r-Mamba2-SSD | PARTIAL | 86,936 core / 28,531 dec; HS 0.3517 / HN 0.1778 E2E (B8 0.0891); NS vs BestIMM p=0.37500 |
| 7r-DeltaProduct | SURVIVE | 88,096 core / 28,531 dec; HS 0.0945 / HN 0.0808 E2E (B8 0.0703) |
| 7r-TTT-Linear-Gated | SURVIVE | 85,912 core / 28,531 dec; HS 0.1670 / HN 0.1097 E2E (B8 0.1531) |
| 7r-IMM-Additive | FAIL | 86,768 core / 27,423 dec; collapses on held Template 3 to 0.0375 HS / 0.0206 HN E2E (B8 0.0000) |
| 7r-IMM-MultOp | PARTIAL | 87,636 core / 27,447 dec; Greedy 0.2308 HS / 0.1220 HN, Verified B=4 0.3233 HS / 0.1644 HN (p=0.01172, B8 0.1938/0.2703); beats Additive p=0.00586 |

Code: `python/imm_repaired_peer_review/r5_json_schema_fair.py` 1-1100 `run_suite` (cursor/repaired-peer-review-suite); `python/verify_repaired_peer_review.py` 1-350 `main` (cursor/repaired-peer-review-suite).

Links: branch `cursor/repaired-peer-review-suite`. store `docs/repaired-r5-json-schema.md`, `public/data/repaired_r5_json_schema.json`, `docs/repaired-peer-review-results.md`, `public/data/verify_repaired_peer_review.json`.


#### Repaired Suite R6A — Fair MQ-NIAH (Non-Adjacent Delimited & Overflow > M_kv=16)

**FAIL**. Verify: VERIFIED. Version: `1.09:R6A`.

Tests Stage 8a under mixed Adj + NonAdj (gap=2) training, Adj OOD L256, NonAdj OOD L256, and Overflow 20p L256 (> M_kv=16) across 10 pooled seeds (51-60) + 51_repeat (repeat_diff=0.0) + blind seed 8 on RTX 3060. 8r-IMM-HybridKV (100,858 non-emb) remains resilient at 0.9803 +- 0.0294 Adj OOD, 0.9623 +- 0.0388 NonAdj OOD (B8 0.9842), and 0.8229 +- 0.0243 Overflow 20p (915.2 ms L256). 8r-IMM-FastMatrix (97,840, intended fast replacement) misses >=0.90 at 0.4703 +- 0.3038 Adj OOD / 0.4605 +- 0.2961 NonAdj OOD / 0.2824 +- 0.2168 Overflow (167.9 ms, B8 0.1892; p=0.00195 vs HybridKV, p=0.00781 vs DeltaProduct 0.1844). FAIL on FastMatrix repair gate. public_beat_claim=false. is_general_model=false.

Key numbers: hybridkv_adj_ood_l256=0.98025, hybridkv_nonadj_ood_l256=0.962333, hybridkv_overflow_20p_l256=0.822917, hybridkv_l256_ms=915.241, hybridkv_blind8_nonadj=0.984167, fastmatrix_adj_ood_l256=0.47025, fastmatrix_nonadj_ood_l256=0.4605, fastmatrix_nonadj_ood_std=0.296097, fastmatrix_overflow_20p_l256=0.282375, fastmatrix_overflow_std=0.21676, fastmatrix_l256_ms=167.858, fastmatrix_blind8_nonadj=0.189167, deltaproduct_nonadj_ood_l256=0.184417, deltaproduct_overflow_20p_l256=0.108417, fastmatrix_vs_hybridkv_nonadj_p=0.001953, fastmatrix_vs_deltaproduct_nonadj_p=0.007812, repeat_diff=0.0, public_beat_claim=False, is_general_model=False.

| Arm | Verdict | Note |
|---|---|---|
| 8r-CausalTF-RoPE | FAIL | 101,152 non-emb; Adj 0.1489 / NonAdj 0.1445 / Overflow 0.1043 (B8 0.1692) |
| 8r-Mamba2-SSD | FAIL | 100,776 non-emb; Adj 0.1010 / NonAdj 0.0993 / Overflow 0.0923 (B8 0.0292) |
| 8r-DeltaProduct | FAIL | 100,792 non-emb; Adj 0.1820 / NonAdj 0.1844 / Overflow 0.1084 (B8 0.1917) |
| 8r-IMM-PureStable | FAIL | 100,856 non-emb; Adj 0.1055 / NonAdj 0.1033 / Overflow 0.0666 (B8 0.0925) |
| 8r-IMM-HybridKV | PASS | 100,858 non-emb; Adj 0.9803 / NonAdj 0.9623 / Overflow 0.8229 (915.2 ms, B8 0.9842) |
| 8r-IMM-FastMatrix | FAIL | 97,840 non-emb; Adj 0.4703 / NonAdj 0.4605 / Overflow 0.2824 (167.9 ms, B8 0.1892); fails >=0.90 gate |

Code: `python/imm_repaired_peer_review/r6a_mq_niah_fair.py` 1-600 `run_suite` (cursor/repaired-peer-review-suite); `python/verify_repaired_peer_review.py` 1-350 `main` (cursor/repaired-peer-review-suite).

Links: branch `cursor/repaired-peer-review-suite`. store `docs/repaired-r6a-mq-niah.md`, `public/data/repaired_r6a_mq_niah.json`, `docs/repaired-peer-review-results.md`, `public/data/verify_repaired_peer_review.json`.


#### Repaired Suite R6B — Fair Drift CUSUM, Haystack IRLS Soft-Gate & Zero-Oracle Online-EM Router

**PARTIAL**. Verify: VERIFIED. Version: `1.09:R6B`.

Replaces Stage 8b cleanly across 10 pooled seeds (51-60) + 51_repeat (repeat_diff=0.0) + blind seed 8 on RTX 3060, enforcing 100% masked P1/P2 raw entity tokens (OOV parity), Q_out 8D subspace projection, and a zero-oracle Online-EM variable-span <IT> router (no slot_gt or fixed [14,20]). P1 (PASS): RLS-CUSUM-Drift hits 0.8887 pre / 0.7652 +- 0.1046 post-adapt (B8 0.6624), beating FixedForget (0.7531, p=0.03711), NoForget (0.3329, p=0.00195), and 8r-GatedDeltaNet (0.3708, p=0.00195). P2 (FAIL): RLS-IRLS-SoftGate hits 0.6254 +- 0.1946 F1 / 0.9266 FU (B8 F1 0.4367), NS vs HardChi2 (0.6378 F1, p=0.43164) and Naive FU (0.9292, p=0.10938). P3 (PASS): RLS-ZeroOracle-OnlineEM-Router hits 0.7413 +- 0.0964 <IT> (0.8756 ref FU, B8 0.6680), beating Unrouted (0.4435, p=0.00195), 8r-GatedDeltaNet (0.3573, p=0.00195), and 8r-TTT-Linear-Gated (0.2622, p=0.00195). PARTIAL. public_beat_claim=false. is_general_model=false.

Key numbers: p1_cusum_pre=0.888672, p1_cusum_post=0.765234, p1_cusum_post_std=0.104636, p1_fixedforget_post=0.753069, p1_noforget_post=0.332924, p1_gdn_post=0.370815, p1_cusum_vs_fixedforget_p=0.037109, p2_hardchi2_f1=0.637769, p2_irls_f1=0.625358, p2_irls_fu=0.926562, p2_irls_vs_hardchi2_p=0.431641, p3_online_em_it_acc=0.741313, p3_online_em_it_std=0.096399, p3_online_em_ref_fu=0.875638, p3_online_em_blind8_it=0.667959, p3_unrouted_it_acc=0.443492, p3_gdn_it_acc=0.357319, p3_ttt_it_acc=0.262161, p3_online_em_vs_unrouted_p=0.001953, repeat_diff=0.0, public_beat_claim=False, is_general_model=False.

| Arm | Verdict | Note |
|---|---|---|
| 8r-RLS-CUSUM-Drift | PASS | P1 masked flip: 0.8887 pre / 0.7652 +- 0.1046 post; beats FixedForget p=0.03711, GDN p=0.00195 |
| 8r-RLS-IRLS-SoftGate | FAIL | P2 haystack: 0.6254 +- 0.1946 F1, 0.5312 recall, 0.9266 FU (p=0.43164 vs HardChi2) |
| 8r-RLS-ZeroOracle-OnlineEM-Router | PASS | P3 variable-span <IT>: 0.7413 +- 0.0964 <IT>, 0.8756 ref FU (B8 0.6680); beats Unrouted/GDN/TTT p=0.00195 |
| 8r-GatedDeltaNet | FAIL | 86,168 non-emb; P1 0.3957 -> 0.3708 +- 0.0507; P3 <IT> 0.3573 |
| 8r-TTT-Linear-Gated | FAIL | 86,552 non-emb; P1 0.2958 -> 0.2835 +- 0.0282; P3 <IT> 0.2622 |

Code: `python/imm_repaired_peer_review/r6b_drift_haystack_fair.py` 1-950 `run_suite` (cursor/repaired-peer-review-suite); `python/verify_repaired_peer_review.py` 1-350 `main` (cursor/repaired-peer-review-suite).

Links: branch `cursor/repaired-peer-review-suite`. store `docs/repaired-r6b-drift-haystack.md`, `public/data/repaired_r6b_drift_haystack.json`, `docs/repaired-peer-review-results.md`, `public/data/verify_repaired_peer_review.json`.

## Modular python/imm package

The current spine is being gathered into python/imm. The package smoke is an algebraic readback. It is not a re-score of the published suites, and the package is not on main yet.

### Methods

- **python/imm package** — PASS. Smoke is 8/8 on seeds 0-9. Comments in the package already void the IMM label on the least-squares win. Code: `python/imm/harness.py` 236-253 `run_smoke` (cursor/modular-imm-directory-b0e1); `python/imm/lattice.py` 23-103 `FactorLattice` (cursor/modular-imm-directory-b0e1); `python/imm/rebuild_emit.py` 27-38 `rebuild_emit` (cursor/modular-imm-directory-b0e1); `python/imm/nrls.py` 42-58 `nrls_step` (cursor/modular-imm-directory-b0e1); `python/imm/ces.py` 41-59 `energy_score_beta1` (cursor/modular-imm-directory-b0e1); `python/imm/sequence_state.py` 115-188 `SequenceMemory` (cursor/modular-imm-directory-b0e1); `python/imm/icl_chooser.py` 74-95 `predict_closedform` (cursor/modular-imm-directory-b0e1).

### Experiments

#### Modular IMM directory smoke

**PASS**. Version: `1.00`.

python -m imm prints smoke PASS 8/8. That checks the refactored steps against themselves. It does not re-score a published suite and it does not make IMM a general model.

Smoke only. Later geometry and attention branches add python/imm/geometry_cue.py and attention_motion.py, which are not in this 12-file package.

Key numbers: smoke=8/8, seeds=0-9, files=12, lines=1215.

Code: `python/imm/harness.py` 236-253 `run_smoke` (cursor/modular-imm-directory-b0e1); `python/imm/lattice.py` 23-103 `FactorLattice` (cursor/modular-imm-directory-b0e1); `python/imm/law_bank.py` 73-85 `apply_law` (cursor/modular-imm-directory-b0e1); `python/imm/rebuild_emit.py` 27-38 `rebuild_emit` (cursor/modular-imm-directory-b0e1); `python/imm/icl_chooser.py` 47-73 `fit_linear_map` (cursor/modular-imm-directory-b0e1); `python/imm/delta_hebbian.py` 65-91 `delta_rule_bind` (cursor/modular-imm-directory-b0e1); `python/imm/nrls.py` 42-58 `nrls_step` (cursor/modular-imm-directory-b0e1); `python/imm/ces.py` 41-59 `energy_score_beta1` (cursor/modular-imm-directory-b0e1); `python/imm/sequence_state.py` 115-188 `SequenceMemory` (cursor/modular-imm-directory-b0e1).

Links: https://github.com/Mrpoink/Inventive-Machine-Model/pull/43. branch `cursor/modular-imm-directory-b0e1`. store `docs/modular-imm-directory.md`.

## New geometry banks and continuous degree

Scored on November 29, 2026. A continuous degree does not separate the slot laws. On the new banks, a vector step still survives and a single frame still does not. Address-compare on the geometry bank misses a law entirely.

### Methods

- **Continuous degree of an unlabeled orbit** — FALSIFIED. Scalar and signed degrees miss the margin floor of 0.50. The discrete rebuild control still scores 0.977. Code: `python/imm/motion_degree.py` 126-139 `neg_sq_scores` (cursor/motion-degree-k-c83e); `python/imm/motion_degree.py` 68-107 `degrees_from_frames` (cursor/motion-degree-k-c83e).

### Experiments

#### Alternate orthogonal law geometries

**PARTIAL**. Verify: VERIFIED. Version: `1.00`.

An unlabeled step separates the new banks where the maps differ. Arithmetic step rebuild survives at k=0.950, and plus2 and plus4-7 are not confused with plus1 or plus3. Vector compare on rotations, two radii, and axis-swap survives at k=0.938. Address compare is falsified: radius_half recall is 0 because both scales share a next address. One frame stays at chance (0.166 and 0.104). Query-only open-k fails.

The new-bank script was not on origin when this ledger was written, so the line pointer is the existing rebuild-fit scorer, not a new file.

Key numbers: arith_step_k=0.95, arith_step_margin=0.903, arith_min_recall=0.623, geo_vector_k=0.938, geo_vector_margin=0.88, geo_address_k=0.749, geo_address_min_recall=0.0, geo_single_frame_k=0.166, arith_single_frame_k=0.104, original_step_control_k=0.972.

| Arm | Verdict | Note |
|---|---|---|
| arith_step | SURVIVE | winner; mirror recall 0.623 on ties |
| geo_vector_step | SURVIVE | axis_swap recall 0.621 on rotation ties |
| geo_address_step | FALSIFIED | radius_half recall 0 |
| single_frame | FAIL |  |
| query_ridge | FAIL |  |

Code: `python/imm/geometry_cue.py` 47-76 `explained_step_scores` (cursor/geometry-cue-law-scorer-c136); `python/imm/geometry_world.py` 59-66 `rebuild` (cursor/geometry-cue-law-scorer-c136); `python/imm/geometry_world.py` 81-104 `apply_law` (cursor/geometry-cue-law-scorer-c136).

Links: store `docs/alt-geometry-laws-verdict.md`, `docs/alt-geometry-laws-numbers.json`, `docs/alt-geometry-laws-preregister.md`, `internal/alt-geometry-laws-brief.md`.

#### Continuous motion-degree open-k

**FAIL**. Verify: VERIFIED. Version: `1.00`.

Every degree arm misses the margin floor of 0.50. Scalar argmax reaches k=0.927 with margin 0.210 because mirror's chord crosses plus1 and plus3. Signed argmax calls most mirror rows stay (k=0.824, margin 0.237). Softmax stays near 0.28. The discrete rebuild control is 0.977. One frame is 0.188.

Key numbers: scalar_argmax_k=0.927, scalar_margin=0.21, signed_argmax_k=0.824, signed_margin=0.237, scalar_softmax_k=0.289, discrete_rebuild_k=0.977, query_only_k=0.188, margin_floor=0.5.

| Arm | Verdict | Note |
|---|---|---|
| scalar_degree_argmax | FALSIFIED |  |
| scalar_degree_softmax | FALSIFIED |  |
| signed_degree_argmax | FALSIFIED |  |
| signed_degree_softmax | FALSIFIED |  |
| discrete_rebuild | SURVIVE | control, k 0.977 |
| query_only | FAIL |  |

Code: `python/imm/motion_degree.py` 126-139 `neg_sq_scores` (cursor/motion-degree-k-c83e); `python/imm/motion_degree.py` 68-107 `degrees_from_frames` (cursor/motion-degree-k-c83e); `python/experiment_motion_degree_k.py` 167-338 `run_seed` (cursor/motion-degree-k-c83e); `python/verify_motion_degree_k.py` 133-209 `main` (cursor/motion-degree-k-c83e).

Links: branch `cursor/motion-degree-k-c83e`. store `docs/motion-degree-k-verdict.md`, `docs/motion-degree-k-numbers.json`, `docs/motion-degree-k-preregister.md`, `internal/motion-degree-k-brief.md`.

#### Compositional sub-cabinets versus a basin-widened encoder

**PARTIAL**. Version: `1.00`.

Product sub-cabinets keep a sibling hit of 0.986, a clean gorilla plus1 of 1.0, and a birth false-lock of 0. Their free path on gorilla rows loses to a raw residual net (t1 0.067 against 0.626). Basin training on the frozen single-block lattice clears the pooled margin (t1 gap 0.066, t4 gap 0.215). Seed 45's own t1 gap is 0.015. Composition was not scored. Single-frame k stays at 0.201. `hard_fails` is empty. This is not a public beat and not a general model.

Key numbers: A_t1=0.067, A_t4=0.0714, A_t1_gap=-0.559, B_t1=0.387, B_t4=0.9868, B_t1_gap=0.066, B_t4_gap=0.2154, B_rho=5.914, sibling_hit=0.986, gorilla_plus1=1.0, single_frame_k=0.201.

| Arm | Verdict | Note |
|---|---|---|
| A_product | FAIL | sibling and birth hold; free path loses |
| B_basin | PASS | pooled t1 gap 0.066; seed 45 t1 gap 0.015 |
| hard_law_rebuild | PASS | upper bound, not eligible |

Code: `python/imm_subcabinet_basin/world.py` 33-217 `Lattice` (cursor/subcabinet-vs-basin-encoder-e8e5); `python/imm_subcabinet_basin/model.py` 240-248 `rollout` (cursor/subcabinet-vs-basin-encoder-e8e5); `python/imm_subcabinet_basin/model.py` 164-238 `train_transition` (cursor/subcabinet-vs-basin-encoder-e8e5); `python/imm_subcabinet_basin/run.py` 522-614 `run_bakeoff` (cursor/subcabinet-vs-basin-encoder-e8e5).

Links: https://github.com/Mrpoink/Inventive-Machine-Model/pull/66. branch `cursor/subcabinet-vs-basin-encoder-e8e5`. store `docs/subcabinet-vs-basin-encoder-verdict.md`, `docs/subcabinet-vs-basin-encoder-numbers.json`, `docs/subcabinet-vs-basin-encoder-preregister.md`, `internal/subcabinet-vs-basin-encoder-run.md`.

#### Basin training on an unsnapped dual-stream thought

**FAIL**. Version: `1.00`.

A residual emission trained with basin noise and a commitment, reading an unsnapped (h, S) and no law bit, reaches soft mass 0.688 at steps 2 and 3 on the train cabinets and 0.252 on the held cabinets. The pooled gap against the same emission without the thought is 0.034. The bar was 0.15, and 0.10 on at least four seeds. The largest seed gap is 0.091. The closed-form reader stays at 0.933, and its rebuild is 3200/3200 at steps 2 and 3. Single-frame k is 0.200. `hard_fails` is empty. This is not a public beat and not a general model.

Key numbers: combo_primary=0.246, basin_primary=0.212, gap=0.034, dual_step2=0.933, train_combo_primary=0.623, combo_hard=0.097, query_k=0.200, rho=73.2.

| Arm | Verdict | Note |
|---|---|---|
| basin_unsnapped | FAIL | held primary 0.246; largest seed gap 0.091 |
| hard_law_rebuild | PASS | upper bound, not eligible |

Code: `python/imm_basin_dual_stream/thought.py` 63-79 `write_map` (cursor/basin-dual-stream-combo-1d4d); `python/imm_basin_dual_stream/model.py` 101-109 `forward` (cursor/basin-dual-stream-combo-1d4d); `python/imm_basin_dual_stream/model.py` 120-130 `rollout` (cursor/basin-dual-stream-combo-1d4d); `python/imm_basin_dual_stream/model.py` 132-183 `train_emission` (cursor/basin-dual-stream-combo-1d4d); `python/imm_basin_dual_stream/campaign.py` 324-645 `run_seed` (cursor/basin-dual-stream-combo-1d4d).

Links: https://github.com/Mrpoink/Inventive-Machine-Model/pull/67. branch `cursor/basin-dual-stream-combo-1d4d`. store `docs/basin-dual-stream-combo-verdict.md`, `docs/basin-dual-stream-combo-numbers.json`, `docs/basin-dual-stream-combo-preregister.md`.

#### Slot-delta skip on a cabinet-stripped residual

**SURVIVE**. Version: `1.00`.

A map that adds only a slot-plane delta to the current point, reading an unsnapped (h, S) and no law bit, reaches slot-law soft mass 0.653 on held cabinets and 0.780 at step 2. The gap against the same map without the thought is 0.389. The bar was 0.15, and 0.10 on at least four seeds. All five gaps clear, from 0.372 to 0.411. The gap against the mixture is 0.440. The gap against the width-64 re-emit is 0.358. The re-emit stays at 0.236 all-law on held cabinets and 0.611 on train cabinets. Hypernym stays near 0.0002. Stay at step 2 is 0.556 against the reader at 0.887. Single-frame k is 0.200. `hard_fails` is empty. This is not a public beat and not a general model.

Key numbers: slot_primary=0.653, basin_primary=0.264, r64_slot=0.295, gap_basin=0.389, gap_r64=0.358, slot_step2=0.780, r64_all=0.236, dual_step2=0.933, slot_hard_gated=0.5875, query_k=0.200, rho=38.0.

| Arm | Verdict | Note |
|---|---|---|
| slot_delta | SURVIVE | slot-law primary 0.653; five seed gaps 0.372 to 0.411 |
| r64_reemit | FAIL | held all-law 0.236; train all-law 0.611 |
| hard_law_rebuild | PASS | upper bound, not eligible |

Code: `python/imm_residual_slot_delta/lattice.py` 135-148 `cabinet_residual` (cursor/residual-slot-delta-emission-cf36); `python/imm_residual_slot_delta/model.py` 165-183 `predict_slot` (cursor/residual-slot-delta-emission-cf36); `python/imm_residual_slot_delta/model.py` 204-257 `train_slot` (cursor/residual-slot-delta-emission-cf36); `python/imm_residual_slot_delta/model.py` 258-307 `train_full` (cursor/residual-slot-delta-emission-cf36); `python/imm_residual_slot_delta/campaign.py` 408-782 `run_seed` (cursor/residual-slot-delta-emission-cf36).

Links: https://github.com/Mrpoink/Inventive-Machine-Model/pull/68. branch `cursor/residual-slot-delta-emission-cf36`. store `docs/residual-slot-delta-emission-verdict.md`, `docs/residual-slot-delta-emission-numbers.json`, `docs/residual-slot-delta-emission-preregister.md`.

#### Orthogonal subspace encoder bridge, stage 1

**FAIL**. Version: `1.01`.

On generated 18-token clauses, a disjoint μ/σ encoder plus an unsnapped (h, S) and a cabinet-skip slot delta reaches held soft mass 0.182 and role accuracy 0.315. The bars were 0.60 at step 2 and 0.85 role accuracy. Two of five seeds leave the floor. Three do not. The thought gap is 0.060 against a bar of 0.25. Scramble returns the role read to 0.064. The step-0 law is 0.204. The i.i.d. primary is 0.129. The adjective spike births at 0.367. `hard_fails` is empty. This is not a public beat and not a general model.

Key numbers: orthogonal_primary=0.1815, step2=0.1907, role_acc=0.3148, intra=0.8778, inter=0.4288, noun_swap=0.9765, no_thought=0.1216, unfactored=0.0625, transformer=0.0625, hard_rail=0.3158, scramble_role=0.0645, step0_law=0.2045, iid=0.1288, birth=0.9625, spike=0.3667, blind_role=0.7463.

| Arm | Verdict | Note |
|---|---|---|
| orthogonal | FAIL | role 0.315; step 2 0.191; margin on 2/5 seeds |
| unfactored | FAIL | role and soft mass at 1/16 |
| static | PASS | floor; role 0.061 |
| transformer | FAIL | matched peer stays at 0.0625 on seen and held |
| hard_rail | PASS | scaffold tracks the decode, 0.316; not eligible |

Code: `python/imm_encoder_bridge_stage1/world.py` 113-133 `render` (cursor/encoder-bridge-stage1-786f); `python/imm_encoder_bridge_stage1/model.py` 204-232 `train_factored` (cursor/encoder-bridge-stage1-786f); `python/imm_encoder_bridge_stage1/model.py` 388-419 `rollout_factored` (cursor/encoder-bridge-stage1-786f); `python/imm_encoder_bridge_stage1/thought.py` 59-67 `write_map` (cursor/encoder-bridge-stage1-786f); `python/imm_encoder_bridge_stage1/campaign.py` 568-659 `judge` (cursor/encoder-bridge-stage1-786f).

Links: https://github.com/Mrpoink/Inventive-Machine-Model/pull/69. branch `cursor/encoder-bridge-stage1-786f`. store `docs/encoder-bridge-stage1-verdict.md`, `docs/encoder-bridge-stage1-numbers.json`, `docs/encoder-bridge-stage1-preregister.md`.

#### Orthogonal subspace encoder bridge, stage 1b

**FAIL**. Verify: VERIFIED. Version: `1.01`.

On the same 18-token world, token and position init 0.2, tied row lengths, and content penalties lift the escape rate to 9/10 and the calibrated primary to 0.480. The role bar was 0.85 and the pool is 0.636. Step 2 is 0.542 against 0.60, with both rollout margins on 7 of 10 seeds. Role-from-μ is 0.431. Inter-noun cosine is 0.076. The different-adjective spike agrees at 0.875, and the honest far-birth rate is 0.013. Scramble, step-0, and i.i.d. stay inside their bands. `hard_fails` is empty. This is not a public beat and not a general model.

Key numbers: escape=9/10, orthogonal_primary=0.4801, step2=0.5421, role_acc=0.6361, role_from_mu=0.4313, noun_from_sigma=0.2234, inter=0.0764, thought_gap=0.2743, unfactored_gap=0.3552, spike=0.875, birth=0.0125, legacy_spike=0.0375, legacy_birth=1.0, transformer_held=0.4455, transformer_train=0.9690, scramble_role=0.0630, step0_law=0.1794, iid=0.2221.

| Arm | Verdict | Note |
|---|---|---|
| orthogonal | FAIL | role 0.636; step 2 0.542; escape 9/10; role-from-μ 0.431 |
| unfactored | FAIL | role 0.128; 1/10 above 0.30 |
| static | PASS | floor; role 0.062 |
| hard_rail | PASS | scaffold tracks the decode, 0.636; not eligible |

Code: `python/imm_encoder_bridge_stage1b/world.py` 113-133 `render` (cursor/encoder-bridge-stage1b-dbfb); `python/imm_encoder_bridge_stage1b/model.py` 265-284 `_label_r2` (cursor/encoder-bridge-stage1b-dbfb); `python/imm_encoder_bridge_stage1b/model.py` 313-348 `train_factored` (cursor/encoder-bridge-stage1b-dbfb); `python/imm_encoder_bridge_stage1b/model.py` 548-584 `rollout_factored` (cursor/encoder-bridge-stage1b-dbfb); `python/imm_encoder_bridge_stage1b/score.py` 39-57 `law_softmax` (cursor/encoder-bridge-stage1b-dbfb); `python/imm_encoder_bridge_stage1b/campaign.py` 674-793 `judge` (cursor/encoder-bridge-stage1b-dbfb).

Links: https://github.com/Mrpoink/Inventive-Machine-Model/pull/70. branch `cursor/encoder-bridge-stage1b-dbfb`. store `docs/encoder-bridge-stage1b-verdict.md`, `docs/encoder-bridge-stage1b-numbers.json`, `docs/encoder-bridge-stage1b-preregister.md`, `docs/encoder-bridge-stage1b-independent-verify.md`.


#### Orthogonal subspace encoder bridge, stage 1c

**FAIL**. Verify: VERIFIED. Version: `1.01`.

On the same 18-token world, a 48-epoch ring-aligned freeze plus a 16-epoch slot-delta stack misses the stage-1b bars. Adv escapes on 9/10 with role 0.460 and step 2 0.394. Role-from-μ is 0.394. Pos keeps role-from-μ at 0.164 and escapes on 3/10. Inv escapes on 4/10. Radius birth is 1.0; the energy spike filter was vacuous. Scramble, step-0, and i.i.d. stay inside their bands. `hard_fails` is empty. This is not a public beat and not a general model. The joint Orthogonal numbers from PR #70 are referenced and were not re-scored.

Key numbers: adv_primary=0.3643, adv_step2=0.3943, adv_role=0.4597, adv_role_from_mu=0.3938, pos_role=0.2091, inv_role=0.2488, unfactored=0.2815, no_thought=0.1264, thought_gap=0.2379, unfactored_gap=0.0828, spike=0.8667, birth=1.0, joint_ref_primary=0.4801, scramble_role=0.0605, step0_law=0.1754, iid=0.1860.

| Arm | Verdict | Note |
|---|---|---|
| 1c-Adv | FAIL | role 0.460; step 2 0.394; escape 9/10; role-from-μ 0.394 |
| 1c-Pos | FAIL | role 0.209; escape 3/10; Gate C VOID |
| 1c-Inv | FAIL | role 0.249; escape 4/10 |
| staged unfactored | FAIL | role 0.350; primary 0.282 |
| hard_rail | PASS | scaffold tracks Adv decode, 0.460; not eligible |

Code: `python/imm_encoder_bridge_stage1c/world.py` 113-133 `render` (cursor/encoder-bridge-stage1c-e122); `python/imm_encoder_bridge_stage1c/model.py` 411-450 `train_bridge_phase1` (cursor/encoder-bridge-stage1c-e122); `python/imm_encoder_bridge_stage1c/model.py` 475-520 `train_bridge_phase2` (cursor/encoder-bridge-stage1c-e122); `python/imm_encoder_bridge_stage1c/score.py` 164-182 `intra_noun_radius` (cursor/encoder-bridge-stage1c-e122); `python/imm_encoder_bridge_stage1c/campaign.py` 763-850 `judge` (cursor/encoder-bridge-stage1c-e122).

Links: https://github.com/Mrpoink/Inventive-Machine-Model/pull/72. branch `cursor/encoder-bridge-stage1c-e122`. store `docs/encoder-bridge-stage1c-verdict.md`, `docs/encoder-bridge-stage1c-numbers.json`, `docs/encoder-bridge-stage1c-preregister.md`, `docs/encoder-bridge-stage1c-independent-verify.md`.


#### Orthogonal subspace encoder bridge, stage 1d

**FAIL**. Verify: VERIFIED. Version: `1.01`.

On the same 18-token world, joint 48-epoch σ-ring training with SplitTrunk and PosFree misses the stage-1b bars. PosFree wins on primary 0.722 with role 0.964 and step 2 0.833. Role-from-μ falls to chance. Unfactored under the same budget reaches role 0.781, so the unfactored soft margin misses. Far birth under clipped tau_dist is 0.856; energy spike 0.121; subjectless train negatives birth at 1.0 on PosFree. SplitTrunk keeps inter at 0.033 and clears scramble. `hard_fails` is empty. Branched from PR #70, not PR #72. This is not a public beat and not a general model.

Key numbers: pos_primary=0.7216, pos_step2=0.8328, pos_role=0.9643, pos_role_from_mu=0.0625, pos_inter=0.7111, split_primary=0.7086, split_step2=0.8164, split_role=0.9284, split_inter=0.0327, unfactored=0.5746, no_thought=0.2203, thought_gap=0.5013, unfactored_gap=0.1470, spike=0.1208, birth=0.8562, subjectless_train=1.0, joint_ref_primary=0.4801, scramble_role=0.0625, step0_law=0.1655, iid=0.2515.

| Arm | Verdict | Note |
|---|---|---|
| 1d-PosFree | FAIL | role 0.964; step 2 0.833; escape 10/10; inter 0.711; unfactored gap 0.147 |
| 1d-SplitTrunk | FAIL | role 0.928; step 2 0.816; inter 0.033; role margin 6/10; unfactored gap 0.134 |
| unfactored | FAIL | role 0.781; primary 0.575 under same 48-ep budget |
| no_thought | FAIL | role 0.763; primary 0.220 |
| hard_rail | PASS | scaffold tracks PosFree decode, 0.964; not eligible |

Code: `python/imm_encoder_bridge_stage1d/world.py` 113-133 `render` (cursor/encoder-bridge-stage1d-6dd6); `python/imm_encoder_bridge_stage1d/model.py` 135-171 `SplitTrunkEncoder` (cursor/encoder-bridge-stage1d-6dd6); `python/imm_encoder_bridge_stage1d/model.py` 420-456 `train_factored` (cursor/encoder-bridge-stage1d-6dd6); `python/imm_encoder_bridge_stage1d/score.py` 188-191 `clip_tau_dist` (cursor/encoder-bridge-stage1d-6dd6); `python/imm_encoder_bridge_stage1d/campaign.py` 820-885 `judge` (cursor/encoder-bridge-stage1d-6dd6).

Links: https://github.com/Mrpoink/Inventive-Machine-Model/pull/73. branch `cursor/encoder-bridge-stage1d-6dd6`. store `docs/encoder-bridge-stage1d-verdict.md`, `docs/encoder-bridge-stage1d-numbers.json`, `docs/encoder-bridge-stage1d-preregister.md`, `docs/encoder-bridge-stage1d-independent-verify.md`.


#### Orthogonal subspace encoder bridge, stage 1e-Birth

**PARTIAL**. Verify: none yet. Version: `1.01`.

Winner arm is OutlierComplement. Gate 0 SURVIVE on both eligible arms. SubspaceNull clears non-regression guardrails (role 0.963, step 2 0.836) with Gate C birth 0. OutlierComplement Gate C birth 1.0, spike 0.667, inter 0.998, so guardrails miss. Scramble, step-0, and i.i.d. pass. `hard_fails` is empty. SplitTrunk σ / (h, S) / slot-delta / 48-ep / scorer held fixed from Stage 1d. This is not a public beat and not a general model.

Key numbers: winner=OutlierComplement, subspace_null_role=0.963, subspace_null_step2=0.836, subspace_null_birth=0.0, outlier_birth=1.0, outlier_spike=0.667, outlier_inter=0.998.

| Arm | Verdict | Note |
|---|---|---|
| 1e-SubspaceNull | PARTIAL | Gate0 SURVIVE; guardrails SURVIVE role 0.963 step2 0.836; GateC birth 0 |
| 1e-OutlierComplement | PARTIAL | winner; Gate0 SURVIVE; GateC birth 1.0 spike 0.667 inter 0.998 |
| hard_rail | PASS | scaffold on winner plane; not eligible |

Code: `python/imm_encoder_bridge_stage1e_birth/world.py` 113-132 `render` (cursor/stage1e-birth-geometry); `python/imm_encoder_bridge_stage1e_birth/model.py` 151-187 `SplitTrunkEncoder` (cursor/stage1e-birth-geometry); `python/imm_encoder_bridge_stage1e_birth/model.py` 539-590 `train_factored` (cursor/stage1e-birth-geometry); `python/imm_encoder_bridge_stage1e_birth/score.py` 250-293 `subspace_birth` (cursor/stage1e-birth-geometry); `python/imm_encoder_bridge_stage1e_birth/campaign.py` 794-838 `judge` (cursor/stage1e-birth-geometry).

Links: https://github.com/Mrpoink/Inventive-Machine-Model/pull/76. branch `cursor/stage1e-birth-geometry`. store `docs/encoder-bridge-stage1e-birth-preregister.md`, `docs/encoder-bridge-stage1e-birth-verdict.md`, `docs/encoder-bridge-stage1e-birth-numbers.json`.


#### Orthogonal subspace encoder bridge, stage 1e-Capacity

**PARTIAL**. Original: CAPACITY_CLOSES. Verify: none yet. Version: `1.01`.

Unfactored-84k trained alone at 84352 parameters. SplitTrunk and Unfactored-55k stay locked from stage 1d. Mean paired edges favor SplitTrunk (role +0.215, primary +0.162), but the seed-count soft hold misses, so the campaign word is CAPACITY_CLOSES. Traps pass. `hard_fails` is empty. This is not a public beat and not a general model.

Key numbers: unfactored_84k_params=84352, paired_role_mean=0.215, paired_primary_mean=0.162.

| Arm | Verdict | Note |
|---|---|---|
| Unfactored-84k | PARTIAL | 84352 params; trails SplitTrunk role +0.215 primary +0.162 |
| SplitTrunk | PASS | locked stage-1d reference; mean paired edges positive |
| Unfactored-55k | PASS | locked stage-1d ablation; not retrained |

Code: `python/imm_encoder_bridge_stage1e_capacity/model.py` 173-192 `UnfactoredEncoder` (cursor/stage1e-capacity-ablation); `python/imm_encoder_bridge_stage1e_capacity/model.py` 195-198 `assert_capacity_band` (cursor/stage1e-capacity-ablation); `python/imm_encoder_bridge_stage1e_capacity/model.py` 467-529 `train_unfactored` (cursor/stage1e-capacity-ablation); `python/imm_encoder_bridge_stage1e_capacity/campaign.py` 780-899 `judge_capacity` (cursor/stage1e-capacity-ablation); `python/imm_encoder_bridge_stage1e_capacity/campaign.py` 902-903 `judge` (cursor/stage1e-capacity-ablation).

Links: https://github.com/Mrpoink/Inventive-Machine-Model/pull/75. branch `cursor/stage1e-capacity-ablation`. store `docs/encoder-bridge-stage1e-capacity-preregister.md`, `docs/encoder-bridge-stage1e-capacity-verdict.md`, `docs/encoder-bridge-stage1e-capacity-numbers.json`.


#### Stage 2-World non-multiset generator and harness

**PASS**. Original: ALL_AUDITS_PASS. Verify: PASS. Version: `1.02`.

Quiet packaging pass for `python/imm_nonmultiset_world/`. No encoder trained. Check 2 FLAG (subject/length naming syntax) closed by decoupling plus a hard purity assert. MOD train exposure is on the default stream. Independent verify PASS after those closes. `ALL_AUDITS_PASS`. This is not a public beat and not a general model.

Key numbers: all_pass=true, check2=PASS, mod_train_exposure=PASS.

| Arm | Verdict | Note |
|---|---|---|
| position_syntax_purity | PASS | Check2 FLAG closed; hard purity assert |
| mod_train_exposure | PASS | MOD on default train stream |
| all_audits | PASS | ALL_AUDITS_PASS |

Code: `python/imm_nonmultiset_world/world.py` 237-327 `render` (cursor/stage2-nonmultiset-world-3f7b); `python/imm_nonmultiset_world/world.py` 343-383 `oracle_role` (cursor/stage2-nonmultiset-world-3f7b); `python/imm_nonmultiset_world/audits.py` 335-363 `position_syntax_purity_audit` (cursor/stage2-nonmultiset-world-3f7b); `python/imm_nonmultiset_world/audits.py` 392-417 `mod_train_exposure_audit` (cursor/stage2-nonmultiset-world-3f7b); `python/imm_nonmultiset_world/audits.py` 430-466 `run_all_audits` (cursor/stage2-nonmultiset-world-3f7b).

Links: https://github.com/Mrpoink/Inventive-Machine-Model/pull/74. branch `cursor/stage2-nonmultiset-world-3f7b`. store `docs/stage2-nonmultiset-world-spec.md`, `docs/stage2-nonmultiset-world-audit.json`, `docs/stage2-nonmultiset-world-independent-verify.md`.


#### Stage 2 birth geometry — Null Sink fixes on PR #74 world

**PARTIAL**. Verify: none yet. Version: `1.02`.

Winner arm is OutlierRepel. Gate 0 SURVIVE 10/10 on both eligible arms. Guardrails miss (winner role 0.795, step 2 0.638). Gate C birth 0 on both; spike/subjectless/expletive/single-token stay 0; OutlierRepel inter 0.131 (Stage 1e OutlierComplement was 0.998). Scramble PARTIAL; step-0 and i.i.d. pass; `hard_fails` empty. Soft talk: do not merge. Local Torch `2.15.0+cu132` CPU, threads=1. This is not a public beat and not a general model.

Key numbers: winner=OutlierRepel, full_null_role=0.786, full_null_step2=0.613, full_null_birth=0.0, outlier_role=0.795, outlier_step2=0.638, outlier_birth=0.0, outlier_spike=0.0, outlier_inter=0.131.

| Arm | Verdict | Note |
|---|---|---|
| 2-FullNull | PARTIAL | Gate0 SURVIVE; guardrails FAIL role 0.786 step2 0.613 inter 0.448; GateC birth 0 |
| 2-OutlierRepel | PARTIAL | winner; Gate0 SURVIVE; GateC birth 0 coherence_scatter 160; spike 0 inter 0.131 |
| hard_rail | PASS | scaffold on winner plane ~0.924; not eligible |

Code: `python/imm_nonmultiset_world/world.py` 237-327 `render` (cursor/stage2-birth-geometry-a9a0); `python/imm_stage2_birth_geometry/model.py` 163-195 `SplitTrunkEncoder` (cursor/stage2-birth-geometry-a9a0); `python/imm_stage2_birth_geometry/model.py` 617-674 `train_factored` (cursor/stage2-birth-geometry-a9a0); `python/imm_stage2_birth_geometry/score.py` 335-397 `subspace_birth` (cursor/stage2-birth-geometry-a9a0); `python/imm_stage2_birth_geometry/campaign.py` 862-909 `judge` (cursor/stage2-birth-geometry-a9a0).

Links: https://github.com/Mrpoink/Inventive-Machine-Model/pull/77. branch `cursor/stage2-birth-geometry-a9a0`. store `docs/stage2-birth-geometry-preregister.md`, `docs/stage2-birth-geometry-verdict.md`, `docs/stage2-birth-geometry-numbers.json`.


#### Stage 2 two-view Outlier — positive pull on PR #74 world

**SURVIVE**. Verify: FLAG. Version: `1.02`.

Winner arm is TwoViewOutlier. Gate 0 SURVIVE 10/10. Stage-2 guardrails SURVIVE (Stage 1 role/step2 floors dropped). Gate C SURVIVE with far birth 0.975; spike/subjectless/expletive/single-token 0; train birth 0. Scramble PASS under ≤0.30 (role 0.230). Step-0 and i.i.d. pass; `hard_fails` empty; seed-51 repeat gap 0. Byte-identical OutlierRepel control stays PARTIAL (birth 0, coherence_scatter 160) and matches Stage 2 birth OutlierRepel bit-for-bit. Independent verify FLAG: train/eval are `fixed_distractor`; two-view loss backprops into shared `encoder.emb`. Binding sags on random/adversarial across seeds 51–54 (mean adv MOD 0.54 vs fixed MOD 0.85; seed 51 worst). OutlierRepel seed-51 contrast keeps adv MOD ~0.80. Soft talk: do not merge. Local Torch `2.15.0+cu132` CPU, threads=1. This is not a public beat and not a general model.

Key numbers: winner=TwoViewOutlier, outlier_role=0.795, outlier_step2=0.638, outlier_birth=0.0, outlier_inter=0.131, twoview_role=0.819, twoview_step2=0.652, twoview_birth=0.975, twoview_inter=0.084, twoview_scramble=0.230.

| Arm | Verdict | Note |
|---|---|---|
| 2-OutlierRepel | PARTIAL | byte-identical control; Gate0 SURVIVE; GateC birth 0 coherence_scatter 160 |
| 2-TwoViewOutlier | SURVIVE | winner; GateC birth 0.975; scramble PASS ≤0.30; Stage-2 guardrails SURVIVE |

Code: `python/imm_stage2_twoview_outlier/model.py` 452-480 `_synthetic_oov_parts` (cursor/stage2-twoview-outlier-73cb); `python/imm_stage2_twoview_outlier/model.py` 539-598 `_synthetic_oov_twoview_parts` (cursor/stage2-twoview-outlier-73cb); `python/imm_stage2_twoview_outlier/model.py` 758-820 `train_factored` (cursor/stage2-twoview-outlier-73cb); `python/imm_stage2_twoview_outlier/campaign.py` 157-250 `fit_arm` (cursor/stage2-twoview-outlier-73cb); `python/imm_stage2_twoview_outlier/campaign.py` 877-920 `judge` (cursor/stage2-twoview-outlier-73cb).

Links: https://github.com/Mrpoink/Inventive-Machine-Model/pull/78. branch `cursor/stage2-twoview-outlier-73cb`. store `docs/stage2-twoview-outlier-preregister.md`, `docs/stage2-twoview-outlier-verdict.md`, `docs/stage2-twoview-outlier-numbers.json`, `docs/stage2-twoview-outlier-independent-verify.md`.


#### Stage 2 PR #74 baselines — capacity-matched Unfactored and Causal TF

**PARTIAL**. Original: REPORT. Verify: none yet. Version: `1.02`.

Capacity-matched Unfactored-85k and Causal TF-85k baselines on the PR #74 world. Both inside the ±2% band around OutlierRepel 85570 (85504 / 85776). Escape 10/10. Unfactored hard-next 0.387 NLL 1.696 IMM primary/step2 0.412/0.462. Causal hard-next 0.487 NLL 2.580 IMM 0.458/0.473 (Causal soft mass is its own 16-way softmax). Locked OutlierRepel ref role/step2 0.795/0.638 not retrained; neither baseline reaches it. `hard_fails` empty; seed-51 repeat gap 0. Soft talk: do not merge. Local Torch `2.15.0+cu132` CPU, threads=1. This is not a public beat and not a general model.

Key numbers: unfactored_hard_next=0.387, unfactored_nll=1.696, unfactored_primary=0.412, unfactored_step2=0.462, causal_hard_next=0.487, causal_nll=2.580, causal_primary=0.458, causal_step2=0.473, outlier_role=0.795, outlier_step2=0.638, unfactored_params=85504, causal_params=85776, outlier_params=85570.

| Arm | Verdict | Note |
|---|---|---|
| Unfactored-85k | PARTIAL | 85504 params; hard-next 0.387 NLL 1.696 IMM 0.412/0.462; trails OutlierRepel role/step2 |
| Causal TF-85k | PARTIAL | 85776 params; hard-next 0.487 NLL 2.580 softmax mass 0.458/0.473; trails OutlierRepel ref |
| 2-OutlierRepel | PASS | locked Stage-2 birth reference role 0.795 step2 0.638; not retrained |

Code: `python/imm_stage2_pr74_baselines/model.py` 150-168 `UnfactoredEncoder` (cursor/stage2-pr74-baselines-cd6c); `python/imm_stage2_pr74_baselines/model.py` 217-249 `CausalTransformer` (cursor/stage2-pr74-baselines-cd6c); `python/imm_stage2_pr74_baselines/model.py` 254-258 `assert_param_band` (cursor/stage2-pr74-baselines-cd6c); `python/imm_stage2_pr74_baselines/model.py` 392-454 `train_unfactored` (cursor/stage2-pr74-baselines-cd6c); `python/imm_stage2_pr74_baselines/campaign.py` 421-457 `judge` (cursor/stage2-pr74-baselines-cd6c).

Links: https://github.com/Mrpoink/Inventive-Machine-Model/pull/79. branch `cursor/stage2-pr74-baselines-cd6c`. store `docs/stage2-pr74-baselines-preregister.md`, `docs/stage2-pr74-baselines-verdict.md`, `docs/stage2-pr74-baselines-numbers.json`.


#### Stage 2b TwoView Coupled vs Detached — random_distractor train

**PARTIAL**. Verify: none yet. Version: `1.02`.

Winner arm is `twoview_coupled`. Both eligible arms clear Gate 0, Stage-2 guardrails, and Binding Gate, then miss Gate C (held far birth: Coupled 0.781, Detached 0.606). Coupled Gate C autopsy: coherence_scatter 35, cross_role_fail 0, null_sink_capture 1, null_sink_escape 3, span_collapse 0; spike/single-token clean. Detached spike 0.192 / single-token 0.500 with coherence_scatter 63 and null_sink_escape 91. Scramble PARTIAL. Paired Coupled−Causal TF hard-next / Step-2 hard / NLL mean Δ +0.130 / +0.187 / −1.783 (descriptive Wilcoxon p≈0.010 / 0.006 / 0.002). Soft talk: do not merge. Pool wall-clock 2815 s on RTX 5070. This is not a public beat and not a general model.

Key numbers: winner=twoview_coupled, coupled_role=0.858, coupled_primary=0.616, coupled_step2=0.698, coupled_hard_next=0.583, coupled_nll=1.330, coupled_birth=0.781, coupled_adv_role_mod=0.801, coupled_coherence_scatter=35, coupled_cross_role_fail=0, coupled_null_sink_capture=1, coupled_null_sink_escape=3, coupled_span_collapse=0, coupled_spike=0.013, coupled_single_token=0.038, detached_role=0.778, detached_primary=0.555, detached_step2=0.625, detached_hard_next=0.518, detached_nll=1.495, detached_birth=0.606, detached_spike=0.192, detached_coherence_scatter=63, detached_null_sink_escape=91, coupled_vs_causal_hard_next_mean=0.130, coupled_vs_causal_hard_next_p=0.010, coupled_vs_causal_step2_hard_mean=0.187, coupled_vs_causal_step2_hard_p=0.006, coupled_vs_causal_nll_mean=-1.783, coupled_vs_causal_nll_p=0.002, pool_wall_seconds=2815.

| Arm | Verdict | Note |
|---|---|---|
| 2b-TwoViewCoupled | PARTIAL | winner; Gate0/guardrails/Binding SURVIVE; GateC FAIL birth 0.781; autopsy coherence_scatter 35 cross_role 0 null_sink_capture 1 escape 3 span_collapse 0; scramble PARTIAL |
| 2b-TwoViewDetached | PARTIAL | Gate0/guardrails/Binding SURVIVE; GateC FAIL birth 0.606; spike/single-token FAIL; autopsy coherence_scatter 63 null_sink_escape 91 |

Code: `python/imm_stage2b_twoview/model.py` 231-263 `SplitTrunkEncoder` (cursor/stage2b-twoview-detached); `python/imm_stage2b_twoview/model.py` 616-680 `_synthetic_oov_twoview_parts` (cursor/stage2b-twoview-detached); `python/imm_stage2b_twoview/model.py` 846-912 `train_factored` (cursor/stage2b-twoview-detached); `python/imm_stage2b_twoview/campaign.py` 170-238 `fit_arm` (cursor/stage2b-twoview-detached); `python/imm_stage2b_twoview/campaign.py` 1166-1218 `judge` (cursor/stage2b-twoview-detached).

Links: https://github.com/Mrpoink/Inventive-Machine-Model/pull/82. branch `cursor/stage2b-twoview-detached`. store `docs/stage2b-twoview-preregister.md`, `docs/stage2b-twoview-verdict.md`, `docs/stage2b-twoview-numbers.json`, `docs/stage2b-head-to-head.md`.


#### Stage 2b baselines — random_distractor Unfactored and Causal TF

**PARTIAL**. Original: REPORT. Verify: none yet. Version: `1.02`.

Capacity-matched Unfactored-85k and Causal TF-85k on the PR #74 world under `random_distractor` train. Both inside the ±2% band around OutlierRepel 85570 (85504 / 85776). Escape 10/10 Unfactored, 9/10 Causal. Unfactored hard-next 0.357 NLL 1.908 IMM primary/step2 0.380/0.418. Causal hard-next 0.453 NLL 3.113 softmax mass 0.431/0.440. Locked OutlierRepel ref role/step2 0.795/0.638 not retrained; neither baseline reaches it. `hard_fails` empty; seed-51 repeat gap 0. Soft talk: do not merge. Pool wall-clock 1226 s on RTX 3060. This is not a public beat and not a general model.

Key numbers: unfactored_hard_next=0.357, unfactored_nll=1.908, unfactored_primary=0.380, unfactored_step2=0.418, unfactored_role=0.554, causal_hard_next=0.453, causal_nll=3.113, causal_primary=0.431, causal_step2=0.440, outlier_role=0.795, outlier_step2=0.638, unfactored_params=85504, causal_params=85776, outlier_params=85570, pool_wall_seconds=1226.

| Arm | Verdict | Note |
|---|---|---|
| Unfactored-85k | PARTIAL | 85504 params; hard-next 0.357 NLL 1.908 IMM 0.380/0.418; trails OutlierRepel role/step2 |
| Causal TF-85k | PARTIAL | 85776 params; hard-next 0.453 NLL 3.113 softmax mass 0.431/0.440; trails OutlierRepel ref |
| 2-OutlierRepel | PASS | locked Stage-2 birth reference role 0.795 step2 0.638; not retrained |

Code: `python/imm_stage2b_baselines/model.py` 205-221 `UnfactoredEncoder` (cursor/stage2b-baselines-random); `python/imm_stage2b_baselines/model.py` 272-302 `CausalTransformer` (cursor/stage2b-baselines-random); `python/imm_stage2b_baselines/model.py` 309-311 `assert_param_band` (cursor/stage2b-baselines-random); `python/imm_stage2b_baselines/model.py` 460-521 `train_unfactored` (cursor/stage2b-baselines-random); `python/imm_stage2b_baselines/campaign.py` 746-780 `judge` (cursor/stage2b-baselines-random).

Links: https://github.com/Mrpoink/Inventive-Machine-Model/pull/81. branch `cursor/stage2b-baselines-random`. store `docs/stage2b-baselines-preregister.md`, `docs/stage2b-baselines-verdict.md`, `docs/stage2b-baselines-numbers.json`, `docs/stage2b-head-to-head.md`.



#### Stage 2c Knockouts A — K1/K2/K5 crutch ablations

**PARTIAL**. Verify: none yet. Version: `1.02`.

Agent-A K1/K2/K5 on PR #74 world from Coupled (PR #82). Winner K1 PARTIAL. K1/K2 clear Gate 0+Binding then miss Gate C (K1 spike 0.704; K2 birth 0 / inter 0.453). K5 FAIL Gate 0+Binding (role 0.050, hard-next 0.063, NLL 18.04). Corrected vs Causal TF 10-seed pool (not blind seed 8): K1/K2 hard-next Δ +0.111/+0.116 (p≈0.020/0.010); K5 Δ −0.390 / NLL +14.93 (p=0.002). K5 audit VALID_ARCHITECTURAL_COLLAPSE (NextRoleHead train vs frozen-ring eval). Crutch verdicts: K1 LOAD-BEARING, K2 LOAD-BEARING, K5 LOAD-BEARING. Soft talk: do not merge. Pool wall-clock 3317 s on RTX 5070, peak VRAM 123.4 MiB. This is not a public beat and not a general model.

Key numbers: winner=k1_no_curated_neg, k1_hard_next=0.564, k1_nll=1.354, k1_spike=0.704, k2_hard_next=0.569, k2_birth=0.0, k2_inter=0.453, k5_hard_next=0.063, k5_nll=18.04, k5_role=0.05, k5_role_from_sigma=0.258, causal_tf_hard_next_corrected=0.453, causal_tf_nll_corrected=3.113, k1_vs_tf_hard_next_mean=0.111, k1_vs_tf_hard_next_p=0.02, k5_vs_tf_hard_next_mean=-0.39, k5_vs_tf_hard_next_p=0.002, k5_audit=VALID_ARCHITECTURAL_COLLAPSE, pool_wall_seconds=3317, peak_vram_mib=123.4.

| Arm | Verdict | Note |
|---|---|---|
| K1-NoCuratedNeg | PARTIAL | LOAD-BEARING null rejection; spike 0.704; Binding SURVIVE; Gate C FAIL |
| K2-NoOracleOOV | PARTIAL | LOAD-BEARING birth/geometry; birth 0 inter 0.453; Binding SURVIVE |
| K5-NoCrutches | FAIL | LOAD-BEARING; Gate0 FAIL; NLL 18.04; audit VALID_ARCHITECTURAL_COLLAPSE |

Code: `python/imm_stage2c_knockouts_a/model.py` 235-263 `SplitTrunkEncoder` (cursor/stage2c-knockouts-k1-k2-k5-e173); `python/imm_stage2c_knockouts_a/model.py` 325-340 `NextRoleHead` (cursor/stage2c-knockouts-k1-k2-k5-e173); `python/imm_stage2c_knockouts_a/model.py` 780-875 `factored_parts` (cursor/stage2c-knockouts-k1-k2-k5-e173); `python/imm_stage2c_knockouts_a/campaign.py` 263-320 `fit_arm` (cursor/stage2c-knockouts-k1-k2-k5-e173); `python/imm_stage2c_knockouts_a/campaign.py` 1393-1430 `judge` (cursor/stage2c-knockouts-k1-k2-k5-e173).

Links: https://github.com/Mrpoink/Inventive-Machine-Model/pull/86. branch `cursor/stage2c-knockouts-k1-k2-k5-e173`. store `docs/stage2c-knockouts-a-preregister.md`, `docs/stage2c-knockouts-a-verdict.md`, `docs/stage2c-knockouts-a-numbers.json`, `docs/stage2c-k3-k5-audit.md`, `docs/stage2c-3a-synthesis.md`.


#### Stage 2c Knockouts B — K3/K4 crutch ablations

**FAIL**. Verify: none yet. Version: `1.02`.

Agent-B K3/K4 on PR #74 world. Winner K4 PARTIAL; campaign FAIL (K3). K3 Gate0 FAIL role 0.086 hard-next 0.072 NLL 13.75; future_peek hard-fail from seed 58 only (audit: not a step-0 leak). K4 role/hard/NLL Coupled-like; Binding SURVIVE; Gate C FAIL birth 0.813; M_learned Gram off-diag mean 0.093 max 0.994 effective rank 24. Corrected vs Causal TF pool: K3 hard Δ −0.380 / NLL +10.64 (p=0.002); K4 hard Δ +0.114 (p=0.010). Crutch verdicts: K3 LOAD-BEARING, K4 REDUNDANT. Soft talk: do not merge. Wall-clock 15093 s on RTX 3060, peak VRAM 123.4 MiB. This is not a public beat and not a general model.

Key numbers: winner=k4_no_fixed_ortho_m, k3_hard_next=0.072, k3_nll=13.75, k3_role=0.086, k3_role_from_sigma=0.137, k3_future_peek_seeds=1, k4_hard_next=0.567, k4_nll=1.317, k4_role=0.841, k4_birth=0.813, k4_gram_offdiag_mean=0.093, k4_gram_offdiag_max=0.994, k4_effective_rank=24.0, causal_tf_hard_next_corrected=0.453, k3_vs_tf_hard_next_mean=-0.38, k3_vs_tf_hard_next_p=0.002, k4_vs_tf_hard_next_mean=0.114, k4_vs_tf_hard_next_p=0.01, k3_audit=VALID_ARCHITECTURAL_COLLAPSE, wall_clock_seconds=15093, peak_vram_mib=123.4.

| Arm | Verdict | Note |
|---|---|---|
| K3-NoDirectRoleSup | FAIL | LOAD-BEARING; Gate0 FAIL; NLL 13.75; future_peek seed58 flake; audit VALID_ARCHITECTURAL_COLLAPSE |
| K4-NoFixedOrthoM | PARTIAL | REDUNDANT for role/hard-next; Gate C FAIL birth 0.813; Gram rank 24 |

Code: `python/imm_stage2c_knockouts_b/model.py` 357-365 `NextRoleHead` (cursor/stage2c-knockouts-k3-k4-6977); `python/imm_stage2c_knockouts_b/model.py` 844-955 `factored_parts` (cursor/stage2c-knockouts-k3-k4-6977); `python/imm_stage2c_knockouts_b/campaign.py` 698-706 `future_ok` (cursor/stage2c-knockouts-k3-k4-6977); `python/imm_stage2c_knockouts_b/campaign.py` 253-310 `fit_arm` (cursor/stage2c-knockouts-k3-k4-6977); `python/imm_stage2c_knockouts_b/campaign.py` 1372-1420 `judge` (cursor/stage2c-knockouts-k3-k4-6977).

Links: https://github.com/Mrpoink/Inventive-Machine-Model/pull/87. branch `cursor/stage2c-knockouts-k3-k4-6977`. store `docs/stage2c-knockouts-b-preregister.md`, `docs/stage2c-knockouts-b-verdict.md`, `docs/stage2c-knockouts-b-numbers.json`, `docs/stage2c-k3-k5-audit.md`, `docs/stage2c-3a-synthesis.md`.


#### Stage 3a Real-World ProPara — IMM vs Unfactored vs CausalTF

**VOID** (campaign said `PARTIAL`). Verify: FALSIFIED. Version: `1.03`.

[R2 AUDIT VOID/FALSIFIED: state[t] tautological alignment + is_seen bank oracle leak; in Repaired R2, honest next-state ObsRLS 0.5759 < Majority 0.6173 (p=0.00391), CausalTF 0.6327 (p=0.00195), ActionStep 0.8272, mdl_auroc=0.4304.] tautological alignment + is_seen bank oracle leak; in Repaired R2, honest next-state ObsRLS 0.5759 < Majority 0.6173 (p=0.00391), CausalTF 0.6327 (p=0.00195), ActionStep 0.8272, mdl_auroc=0.4304.] ProPara next-state tracking. Winner Unfactored SURVIVE (overall Acc 0.448 / F1 0.249 / NLL 1.834). CausalTF SURVIVE Acc 0.404. IMM-AllCrutches PARTIAL Acc 0.366 held 0.219; Gate C birth 0.0 / FP 0.0. Paired Wilcoxon IMM−Unf Acc Δ −0.082 p≈0.006; Unf−TF Acc Δ +0.045 p≈0.014. IMM r⊥ AUROC held-vs-absent 0.537; nearest-cabinet AUROC 0.559. `dataset_fallback=false`. Soft talk: do not merge. Pool wall-clock 3409 s on RTX 3060, peak VRAM 1.03 GB. This is not a public beat and not a general model.

Key numbers: winner=unfactored, imm_overall_acc=0.366, imm_held_acc=0.219, imm_multi_acc=0.371, imm_birth=0.0, unfactored_overall_acc=0.448, unfactored_held_acc=0.407, causal_tf_overall_acc=0.404, imm_vs_unf_acc_mean=-0.082, imm_vs_unf_acc_p=0.006, unf_vs_tf_acc_mean=0.045, unf_vs_tf_acc_p=0.014, rperp_auroc_held_vs_absent=0.537, nearest_cabinet_auroc=0.559, pool_wall_seconds=3409, peak_vram_gb=1.03.

| Arm | Verdict | Note |
|---|---|---|
| 3a-IMM-AllCrutches | PARTIAL | Gate0 SURVIVE; GateC FAIL birth 0.0; overall Acc 0.366 held 0.219 |
| 3a-Unfactored | SURVIVE | winner; overall Acc 0.448 F1 0.249 NLL 1.834 |
| 3a-CausalTF | SURVIVE | overall Acc 0.404 F1 0.218 NLL 3.058 |

Code: `python/imm_stage3a_realworld/model.py` 355-370 `UnfactoredEncoder` (cursor/stage3a-realworld-propara-31ae); `python/imm_stage3a_realworld/model.py` 411-450 `CausalTransformer` (cursor/stage3a-realworld-propara-31ae); `python/imm_stage3a_realworld/model.py` 658-720 `train_imm` (cursor/stage3a-realworld-propara-31ae); `python/imm_stage3a_realworld/model.py` 873-920 `fit_arm` (cursor/stage3a-realworld-propara-31ae); `python/imm_stage3a_realworld/campaign.py` 253-310 `judge` (cursor/stage3a-realworld-propara-31ae).

Links: https://github.com/Mrpoink/Inventive-Machine-Model/pull/85. branch `cursor/stage3a-realworld-propara-31ae`. store `docs/stage3a-realworld-preregister.md`, `docs/stage3a-realworld-verdict.md`, `docs/stage3a-realworld-numbers.json`, `docs/stage2c-3a-synthesis.md`.



#### Stage 2d-StableMatrix-K3 — full-rank stable operator bank + aligned readout

**FALSIFIED** (campaign said `FAIL`). Verify: FALSIFIED. Version: `1.02`.

[R1 AUDIT FALSIFIED: active-vs-total param discrepancy (49,656 active vs 89,592 total / 85,776 CausalTF-85k) + CausalTF Post-LN/span-pool bug; in Repaired R1, 2r-CausalTF-ClauseSeg-50k (49,648 active) scores 0.8498 vs 2r-S1-ZeroMeta (49,656 active) 0.8118, p=0.69531 NS.] Replaces Stage 2c K3 2D cyclic QR ring + misaligned `(h, S)` readout with full-rank `d_σ = 16`, `R = 8` learned stable operators `A_r = diag(sigmoid(s_r)) exp(K_r − K_r^T)`, causal GRU belief `h_t`, and single aligned `Linear(16, 16)` readout (core params `89,592` inside `85k ± 5%`). Breaks the Stage 2c K3 self-bootstrapping wall under strictly equal next-clause supervision (zero current-clause role labels, zero hard fails, `repeat_gap = 0.0`): `S1-StableMatrix-K3` achieves `0.8288` hard-next, `0.8498` Step-2, `0.7177` 16-way NLL, `Adv 0.7889` (`Adv|MOD 0.7832`, gap `+0.0087`), `role-from-σ 0.8211`, `max|λ| 0.9339`, `H(α_t) 1.742 → 1.410 → 1.325 → 1.312` — beating corrected `Causal TF-85k` (`0.4529`) and `2b-TwoViewCoupled` (`0.5828`) on **10/10 seeds** (`p = 0.00195`); blind seed 8 `0.8034`. `S2-StableMatrix-K3-Recon` (`+10,996` train-only recon) achieves `0.7189` hard-next, `1.1267` NLL, `far birth 0.9063` (vs S1 `0.7625`, both `spike 0.000`), held recon `token_acc 0.0611`. Soft talk: do not merge. Pool wall-clock `2517 s` on RTX 5070, peak VRAM `123.6 MiB`. This is not a public beat and not a general model.

Key numbers: winner=s1_stable_matrix_k3, s1_hard_next=0.8288, s1_step2=0.8498, s1_nll=0.7177, s1_adv_hard_next_mod=0.7832, s1_role_from_sigma=0.8211, s1_max_eig_mag=0.9339, s1_vs_tf_p=0.00195, s1_vs_coupled_p=0.00195, s2_hard_next=0.7189, s2_birth=0.9063, s2_recon_token_acc=0.0611, repeat_gap=0.0, pool_wall_seconds=2517, peak_vram_mib=123.59.

| Arm | Verdict | Note |
|---|---|---|
| S1-StableMatrix-K3 | PARTIAL | Breaks K3 wall (`0.8288` hard-next, 10/10 vs Causal TF & Coupled `p=0.00195`, `role-from-σ 0.8211`, `Adv|MOD 0.7832`, `max|λ| 0.9339`); Guardrails SURVIVE; Gate C birth `0.7625 < 0.95` |
| S2-StableMatrix-K3-Recon | PARTIAL | `0.7189` hard-next (10/10 vs Causal TF `p=0.00195`), `far birth 0.9063`, `spike 0.000`; held recon `acc 0.0611` fails invertibility |

Code: `python/imm_stage2d_stable_k3/stable_matrix.py` 31-200 `StableOperatorBank / StableTransition` (cursor/stage2d-stable-matrix-k3-4c77); `python/imm_stage2d_stable_k3/stable_train.py` 49-200 `stable_parts_tensors` (cursor/stage2d-stable-matrix-k3-4c77); `python/imm_stage2d_stable_k3/campaign.py` 265-350 `fit_arm` (cursor/stage2d-stable-matrix-k3-4c77).

Links: https://github.com/Mrpoink/Inventive-Machine-Model/pull/90. branch `cursor/stage2d-stable-matrix-k3-4c77`. store `docs/stage2d-stable-k3-preregister.md`, `docs/stage2d-stable-k3-verdict.md`, `docs/stage2d-stable-k3-numbers.json`.


#### Stage 2e-StableMatrix-Fairness — S1-K5-NoCrutches & S1-ZeroMeta (1:1 Causal TF parity)

**FALSIFIED** (campaign said `PARTIAL`). Verify: FALSIFIED. Version: `1.02`.

[R1 AUDIT FALSIFIED: active-vs-total param discrepancy (49,656 active vs 89,592 total / 85,776 CausalTF-85k) + CausalTF Post-LN/span-pool bug; in Repaired R1, 2r-CausalTF-ClauseSeg-50k (49,648 active) scores 0.8498 vs 2r-S1-ZeroMeta (49,656 active) 0.8118, p=0.69531 NS.] Closes the metadata fairness gap against `Causal TF-85k` after Stage 2d. `S1-ZeroMeta` strips ALL crutches and ALL auxiliary metadata (zero `noun_ids`, `subject_indices`, `current_roles`, `law_ids`, curated negs, `μ` loss, `σ` noun-invariance loss; strictly next-clause 16-way CE on `roles[:, 1:]` with `49,656` active-gradient params, 42.1% fewer than `Causal TF-85k`'s `85,776`): achieves `0.8069` hard-next, `0.8253` Step-2, `0.8644` NLL, `Adv 0.7597` (`Adv|MOD 0.7532`, gap `+0.0095`), `role-from-σ 0.8133`, spontaneous `noun-from-σ 0.1266`, `max|λ| 0.9331`, `H(α_t) 1.688 → 1.288 → 1.185 → 1.160` — beating `Causal TF-85k` (`+35.41 pts`, **10/10 seeds**, `p = 0.00195`) and statistically indistinguishable from Stage 2d S1 (`p = 1.000`, 6/10 seeds); `repeat_gap = 0.0`; blind seed 8 `0.8092`. `S1-K5-NoCrutches` (removes K1–K4, free learned unit-norm `M_learned` rank `24.0`, off-diag `|cos| 0.0488 / 0.9727`) achieves `0.7495` hard-next (`+68.64 pts` vs Stage 2c K5 `0.0631`, `p = 0.00195`), `0.7732` Step-2, `1.0850` NLL, `far birth 0.000`; blind seed 8 `0.9694`. Soft talk: do not merge. Pool wall-clock `1190 s` on RTX 5070, peak VRAM `113.1 MiB`. This is not a public beat and not a general model.

Key numbers: winner=s1_zerometa, s1_zerometa_hard_next=0.8069, s1_zerometa_step2=0.8253, s1_zerometa_nll=0.8644, s1_zerometa_active_params=49656, s1_zerometa_vs_tf_delta=0.3541, s1_zerometa_vs_tf_p=0.00195, s1_zerometa_vs_s1_2d_p=1.0, s1_zerometa_noun_from_sigma=0.1266, s1_k5_hard_next=0.7495, s1_k5_vs_stage2c_k5_delta=0.6864, s1_k5_effective_rank=24.0, repeat_gap=0.0, pool_wall_seconds=1190, peak_vram_mib=113.11.

| Arm | Verdict | Note |
|---|---|---|
| S1-ZeroMeta | PARTIAL | 1:1 Causal TF parity (`49,656` active params, `0.8069` hard-next, `+35.41 pts` 10/10 `p=0.00195`, `p=1.000` vs S1-2d, spontaneous `noun-from-σ 0.1266`); `μ` untrained (Gate C VOID) |
| S1-K5-NoCrutches | PARTIAL | `0.7495` hard-next (`+68.64 pts` vs Stage 2c K5 `p=0.00195`, Guardrails SURVIVE, free `M_learned` rank `24.0`); Gate C birth `0.000` |

Code: `python/imm_stage2e_stable_fairness/stable_train.py` 50-190 `stable_parts_tensors` (cursor/stage2e-stable-matrix-fairness); `python/imm_stage2e_stable_fairness/campaign.py` 285-370 `fit_arm` (cursor/stage2e-stable-matrix-fairness).

Links: https://github.com/Mrpoink/Inventive-Machine-Model/pull/91. branch `cursor/stage2e-stable-matrix-fairness`. store `docs/stage2e-stable-fairness-preregister.md`, `docs/stage2e-stable-fairness-verdict.md`, `docs/stage2e-stable-fairness-numbers.json`.


#### Stage 3b-ProPara-StableMatrix-RLS — real-world ProPara Core & closed-form RLS invention

**VOID** (campaign said `PARTIAL`). Verify: FALSIFIED. Version: `1.03`.

[R2 AUDIT VOID/FALSIFIED: state[t] tautological alignment + is_seen bank oracle leak; in Repaired R2, honest next-state ObsRLS 0.5759 < Majority 0.6173 (p=0.00391), CausalTF 0.6327 (p=0.00195), ActionStep 0.8272, mdl_auroc=0.4304.] tautological alignment + is_seen bank oracle leak; in Repaired R2, honest next-state ObsRLS 0.5759 < Majority 0.6173 (p=0.00391), CausalTF 0.6327 (p=0.00195), ActionStep 0.8272, mdl_auroc=0.4304.] Replaces Stage 3a's 2D cyclic ring with full-rank `StableMatrix` (`d_σ = 32`, `R = 8`) on locked ProPara NAACL18 (`SHA 86c3dc61...`, 10 seeds `51–60` + blind `8`, `repeat_gap = 0.0`). Breaks Stage 3a's accuracy ceiling: `3b-Stable-ZeroMeta` (`86,637` non-emb) achieves `0.5298` Overall / `0.5765` Held / `1.4218` NLL / `0.4682` Held `t>=1` — beating `3a-CausalTF` (`0.4036`), `3a-Unfactored` (`0.4484`), and `3a-IMM` (`0.3663`) on **10/10 seeds** (`p = 0.00195`), with 100% contractive operators (`|λ| < 0.90`). `3b-Stable-GatedCoupling` reaches `0.5399` Overall / `0.5815` Held (NS accuracy vs `ZeroMeta` `p = 0.375`, Held NLL `+0.225` penalty `p = 0.00195`). `3b-Stable-RLS-Raw` improves off-mode backbone over Stage 3a (`0.5265` held), yet inference-time RLS leaves held accuracy neutral (`0.5265` Off vs Persistent, `p = 1.0`; `para2+` `0.3949` vs `0.3872` `p = 0.50` NS; Held NLL `+0.032` `p = 0.00195`), gets `0.4933` all-absent MDL AUROC (`< 3a 0.537`) vs `0.6426` held-only AUROC, and collapses invented norms (`||m*|| = 0.023–0.067`). RTX 5070 `763 s` (`88.4 MiB`) + RTX 3060 `388 s` (`88.2 MiB`). Soft talk: do not merge. This is not a public beat and not a general model.

Key numbers: winner=3b_stable_zerometa, zerometa_overall=0.5298, zerometa_held=0.5765, zerometa_nll=1.4218, gated_overall=0.5399, gated_vs_zerometa_p=0.375, rls_raw_held_off=0.5265, rls_raw_held_per=0.5265, rls_raw_per_para2=0.3949, rls_raw_all_absent_mdl=0.4933, rls_raw_held_only_mdl=0.6426, repeat_gap=0.0.

| Arm | Verdict | Note |
|---|---|---|
| 3b-Stable-ZeroMeta | PARTIAL | `0.5298` overall / `0.5765` held / `1.4218` NLL; beats `3a-CausalTF`, `3a-Unfactored`, `3a-IMM` 10/10 `p=0.00195`; 100% `|λ|<0.90` |
| 3b-Stable-GatedCoupling | PARTIAL | `0.5399` overall; NS vs `ZeroMeta` `p=0.375`; Held NLL `+0.225` penalty `p=0.00195` |
| 3b-Stable-RLS-Raw | FAIL | `0.5265` held Off/Persistent neutral `p=1.0`; all-absent MDL AUROC `0.4933`; held-only `0.6426`; `||m*|| 0.023–0.067` collapse |

Links: https://github.com/Mrpoink/Inventive-Machine-Model/pull/93, https://github.com/Mrpoink/Inventive-Machine-Model/pull/94. branches `cursor/stage3b-propara-stable-core`, `cursor/stage3b-propara-rls-invention`. store `docs/stage3b-propara-core-numbers.json`, `docs/stage3b-propara-rls-numbers.json`, `docs/stage3b-realworld-synthesis.md`.


#### Stage 4a-LatentPhysics-RLS-Falsification — Raw vs E_obs-Filtered causal Ridge

**PARTIAL**. Verify: CONFOUNDED. Version: `1.04`.

[R3 AUDIT PARTIAL/CONFOUNDED: original ff=16 rival crippling; in Repaired R3 against un-crippled ff>=48 RoPE/GDN/TTT rivals, ObsRLS-Additive 0.4992 and MultOp-GN-RLS 0.4966 retain a real +18pt win (p<0.01), though both plateau below 0.70 on Held-NovelCombo.] Locked world `31af4fa327d32d9afdec445b462779f7e9f61b1f8e12fb9fe8bcf0ecdf3a888e` (`entity-blind <= 0.284`, `trait-aware 1.000`, 10 seeds `51–60` + blind `8`, `repeat_gap = 0.0`, `non_emb ~85.8k`). `4a-CausalTF-ConcatICL` hits `0.3164` Held-Seen `Para2 t=0` / `0.4250` `Para2 all` and `0.2906` / `0.3065` Held-Novel; `4a-Stable-ZeroMeta` hits `1.0000` `Seen` and resets to `0.2602` / `0.2031` at `Para2 t=0`. `4a-RLS-Raw` reproduces Stage 3b collapse (`0.2000` Held-Seen `Para2 t=0`, `0.4797` MDL AUROC). `4a-RLS-ObsFiltered (Persistent)` breaks the collapse: **`0.7312`** Held-Seen `Para2 t=0` / **`0.8092`** `Para2 all` (vs `CausalTF-ConcatICL` `+41.5 pts`, **10/10 `p = 0.00195`**), **`0.8546`** MDL AUROC (`0.9425` seen-vs-noise, `FP 0.0945`); `Held-NovelCombo` `M_train -> m*` trait probe recovers **`0.9018 / 0.6570`** per-episode and **`0.9812 / 0.9250`** entity-pooled, while downstream `Para2 all` predicts `0.4370` (vs `CausalTF-ConcatICL` `0.3065`, `p = 0.00195`). RTX 5070 `682 s` (`254.4 MiB`) + RTX 3060 `1064 s` (`119.5 MiB`). Soft talk: do not merge. This is not a public beat and not a general model.

Key numbers: winner=4a_rls_obs_filtered_persistent, causaltf_concat_hs_p2_t0=0.3164, zerometa_seen=1.0, rls_raw_hs_p2_t0=0.2000, rls_raw_mdl=0.4797, obs_per_hs_p2_t0=0.7312, obs_per_hs_p2_all=0.8092, obs_per_hn_p2_all=0.4370, obs_mdl_auroc=0.8546, obs_fp_noise=0.0945, obs_hn_probe_pooled_combo=0.9250, repeat_gap=0.0.

| Arm | Verdict | Note |
|---|---|---|
| 4a-CausalTF | SURVIVE | `0.963` Seen; `ConcatICL` `0.3164 / 0.4250` Held-Seen, `0.2906 / 0.3065` Held-Novel |
| 4a-Stable-ZeroMeta | SURVIVE | `1.0000` Seen; resets `0.2602 / 0.2031` `Para2 t=0` |
| 4a-RLS-Raw | FAIL | Reproduces Stage 3b collapse (`0.2000` Held-Seen `Para2 t=0`, `0.4797` MDL AUROC) |
| 4a-RLS-ObsFiltered | PARTIAL | `0.7312 / 0.8092` Held-Seen (`p=0.00195`), `0.8546` MDL AUROC (`FP 0.0945`), `0.9812/0.9250` Novel probe, `0.4370` Novel pred |

Links: https://github.com/Mrpoink/Inventive-Machine-Model/pull/95, https://github.com/Mrpoink/Inventive-Machine-Model/pull/96, https://github.com/Mrpoink/Inventive-Machine-Model/pull/97. branches `cursor/stage4a-latent-physics-base`, `cursor/stage4a-baselines`, `cursor/stage4a-rls-ablation`. store `docs/stage4a-baselines-numbers.json`, `docs/stage4a-rls-numbers.json`, `docs/stage4a-rls-falsification-synthesis.md`.



#### Stage 3c-ProPara-ObsRLS — E_obs-filtered causal RLS port on ProPara

**VOID** (campaign said `PARTIAL`). Verify: FALSIFIED. Version: `1.03`.

[R2 AUDIT VOID/FALSIFIED: state[t] tautological alignment + is_seen bank oracle leak; in Repaired R2, honest next-state ObsRLS 0.5759 < Majority 0.6173 (p=0.00391), CausalTF 0.6327 (p=0.00195), ActionStep 0.8272, mdl_auroc=0.4304.] tautological alignment + is_seen bank oracle leak; in Repaired R2, honest next-state ObsRLS 0.5759 < Majority 0.6173 (p=0.00391), CausalTF 0.6327 (p=0.00195), ActionStep 0.8272, mdl_auroc=0.4304.] Ports Stage 4a's full-clause observation filter `E_obs` (next-state CE only, zero span oracles) onto locked ProPara NAACL18 (`SHA 86c3dc61...`, 10 seeds `51–60` + blind `8`, `repeat_gap = 0.0`, `future_peek_max = 0.0`, `affine_err_max = 0.0`, `cur_y_train_scramble_gap = 0.0`, `y_test_scramble_gap = 0.0`, both arms `86,541` non-emb within `86,592 ± 5%`). `3c-ObsRLS Persistent` hits `0.5429` Overall / `0.5815` Held / `0.4803` Held `t>=1` / `0.4974` Held `para2+` / `0.5804` Active (`1.9653` Overall NLL / `1.7742` Held NLL) — significantly beating its own `Off` baseline on identical checkpoints (`Overall +0.65 pts` `p = 0.00781` `8/10`, `Held +1.98 pts` `p = 0.00781` `8/10`, `Held t>=1 +4.09 pts` `p = 0.00781` `8/10`, `Held para2+ +3.33 pts` `p = 0.0625` NS; `Episodic` `Held t>=1 0.4879`), beating `3b-RLS-Raw Persistent` on `Held para2+` (`+10.26 pts`, `0.4974` vs `0.3949`, `p = 0.01172` `8/10`) and `3a-Unfactored` / `3a-CausalTF` (`10/10` `p = 0.00195`), and tying `3b-Stable-ZeroMeta` (`Held +0.49 pts`, `p = 0.867` NS). Restores `mean ||m*|| = 1.0603` (`max 1.9999`, >15× Stage 3b's `0.023–0.067`), stays 100% contractive (`max|λ| = 0.8186`), and clears Stage 3b's 7/10 generic cluster collapse (`jacket/saliva/smaller piece`), while degrading Held NLL (`+0.1569` vs `Off`, `p = 0.00195`) and failing all-absent MDL AUROC (`0.4280 < 0.537`; `held_only 0.4679`, `para_mean 0.5756`). `3c-ObsRLS-EntMasked` with un-warmed `λ_nuc = 0.003` across `656` entities collapses `||m*||` to `0.1826` (`0.000–0.001` on seed 51), neutralizing RLS (`Held 0.5660` vs `Off 0.5673`, `p = 0.75`). RTX 3060 `352.34 s` (`311.51 MiB`). Soft talk: do not merge. This is not a public beat and not a general model.

Key numbers: obs_rls_off_held=0.5617, obs_rls_per_overall=0.5429, obs_rls_per_held=0.5815, obs_rls_per_held_t_ge_1=0.4803, obs_rls_per_held_para2=0.4974, obs_rls_per_vs_off_held_p=0.00781, obs_rls_per_vs_3b_para2_p=0.01172, obs_rls_per_vs_3b_zerometa_p=0.867, obs_rls_per_held_nll_delta=0.1569, obs_rls_mean_m_norm=1.0603, obs_rls_all_absent_mdl=0.4280, entmasked_mean_m_norm=0.1826, repeat_gap=0.0.

| Arm | Verdict | Note |
|---|---|---|
| 3c-ObsRLS | PARTIAL | Persistent beats own Off (`Held +1.98 pts` `p=0.00781`, `Held t>=1 +4.09 pts` `p=0.00781`), beats `3b-RLS-Raw` on `Held para2+` (`+10.26 pts` `p=0.01172`), ties `3b-ZeroMeta` (`p=0.867` NS), restores `mean ||m*||=1.060` & clears 7/10 collapse; Held NLL `+0.157`, all-absent MDL `0.4280 < 0.537` |
| 3c-ObsRLS-EntMasked | FAIL | Un-warmed `λ_nuc=0.003` collapses `||m*||` to `0.183` (`0.000–0.001` seed 51), neutralizing RLS (`Held p=0.75`) |

Code: `python/imm_stage3c_propara_obs_rls/model.py` 61-177 `ObsFilteredProParaRLSModel` (cursor/stage3c-propara-obs-rls); `python/imm_stage3c_propara_obs_rls/model.py` 440-725 `run_rls_inference_3c / semantic_gist_check_3c` (cursor/stage3c-propara-obs-rls).

Links: https://github.com/Mrpoink/Inventive-Machine-Model/pull/99. branch `cursor/stage3c-propara-obs-rls`. store `docs/stage3c-propara-obs-rls-numbers.json`, `docs/stage3c-propara-obs-rls-verdict.md`, `docs/stage4b-3c-parallel-synthesis.md`.


#### Stage 4b-Compositional-Readout — warmed nuclear-norm subspace & readout bottleneck test

**PARTIAL**. Verify: CONFOUNDED. Version: `1.04`.

[R3 AUDIT PARTIAL/CONFOUNDED: original ff=16 rival crippling; in Repaired R3 against un-crippled ff>=48 RoPE/GDN/TTT rivals, ObsRLS-Additive 0.4992 and MultOp-GN-RLS 0.4966 retain a real +18pt win (p<0.01), though both plateau below 0.70 on Held-NovelCombo.] Tests whether Stage 4a's rank-16 readout caused the `Held-NovelCombo` gap on locked Latent-Physics World (`SHA 31af4fa3...`, 10 seeds `51–60` + blind `8`, `repeat_gap = 0.0`, `y_test_scramble_gap = 0.0`, `affine_err_max = 0.0`, `future_peek_max = 0.0`, `85,872` non-emb, zero trait/rank oracle). Warmed nuclear norm (`λ_nuc = 0.0003`, 15-epoch linear warmup) isolates the exact 4D physics subspace without oracle: `4b-ObsFiltered-NucNorm` hits `M_train eff_rank = 4.57` / `W_phi eff_rank = 4.63` (`3.26× / 3.61×` drop after `σ_4`), and `4b-ObsFiltered-NucDrop` (plus `0.2` `m_e` dropout + warmed `0.01` L1) hits `M_train eff_rank = 4.72` / `W_phi eff_rank = 4.13` (`5.97×` drop on `W_phi`). Refutes rank bloat as the `Held-NovelCombo` bottleneck: neither `4b-NucNorm` (`0.4092`, `p = 0.432` vs `4a-ObsFiltered 0.4370`; `Held-Seen 0.7749`) nor `4b-NucDrop` (`0.4424`, `p = 0.824`; `p1_t2_5 0.4338` `p = 0.508`; `p2_t0 0.3852` `p = 0.801`; `Held-Seen 0.7841`) beats `4a-ObsFiltered`, and pooled trait-combo probe accuracy drops (`0.9250 → 0.7375 / 0.6000`). Both still crush `4a-CausalTF-ConcatICL` (`0.3065`): `4b-NucDrop +13.59 pts` (`p = 0.00195`, **10/10** wins, NLL `-0.7669` `p = 0.0488`) and `Held-Seen` `10/10` (`p = 0.00195`); `4b-NucNorm +10.27 pts` (`p = 0.00977`, `9/10`). MDL AUROC `0.8330` / `0.8249`. RTX 5070 `912.67 s` (`119.52 MiB`). Soft talk: do not merge. This is not a public beat and not a general model.

Key numbers: nuc_norm_m_rank=4.57, nuc_norm_w_phi_rank=4.63, nuc_norm_hn_p2_all=0.4092, nuc_norm_vs_4a_p=0.432, nuc_drop_m_rank=4.72, nuc_drop_w_phi_rank=4.13, nuc_drop_hs_p2_all=0.7841, nuc_drop_hn_p2_all=0.4424, nuc_drop_vs_4a_p=0.824, nuc_drop_vs_tf_delta=0.1359, nuc_drop_vs_tf_p=0.00195, nuc_drop_mdl=0.8249, repeat_gap=0.0.

| Arm | Verdict | Note |
|---|---|---|
| 4b-ObsFiltered-NucNorm | PARTIAL | Recovers 4D subspace without oracle (`M_train 4.57`, `W_phi 4.63`), beats `CausalTF-ConcatICL` (`+10.27 pts` `p=0.00977` 9/10); fails to beat `4a-ObsFiltered` (`0.4092` vs `0.4370`, `p=0.432`) |
| 4b-ObsFiltered-NucDrop | PARTIAL | Recovers 4D subspace (`M_train 4.72`, `W_phi 4.13`), beats `CausalTF-ConcatICL` by `+13.59 pts` (`p=0.00195` 10/10); fails to beat `4a-ObsFiltered` (`0.4424` vs `0.4370`, `p=0.824`) |

Code: `python/imm_stage4b_compositional/model.py` 23-152 `spectral_rank_report / train_stage4b_model` (cursor/stage4b-compositional-readout); `python/imm_stage4b_compositional/campaign.py` 86-405 `run_seed / judge_scorecard` (cursor/stage4b-compositional-readout).

Links: https://github.com/Mrpoink/Inventive-Machine-Model/pull/100. branch `cursor/stage4b-compositional-readout`. store `docs/stage4b-compositional-numbers.json`, `docs/stage4b-compositional-verdict.md`, `docs/stage4b-3c-parallel-synthesis.md`.


#### Stage 4c-MLP-Readout — shared 2-layer MLP_out compositional readout test

**FAIL**. Verify: none yet. Version: `1.04`.

Tests whether replacing `Linear(32, 8)` with a shared 2-layer `MLP_out` (`32 -> 64 -> GELU -> 8`, `ff_sig = 144`, `non_emb = 85,936`, `+0.20%` vs `CausalTF-ConcatICL 85,768`) unlocks `Held-NovelCombo` on locked Latent-Physics World (`SHA 31af4fa3...`, 10 seeds `51–60` + blind `8`, `repeat_gap = 0.0`, `y_test_scramble_gap = 0.0`, `mlp_train_eval_delta = 0.0`, `affine_err_max = 0.0`, `future_peek_max = 0.0`, `max|λ| <= 0.8863`, zero trait/rank oracle). Refutes the nonlinear `MLP_out` fix: `4c-ObsFiltered-MLPOut` hits `0.4232` `Held-Novel p2_all` (`-0.0138` vs `4a-ObsFiltered 0.4370`, `p = 0.695` `4/10`; `-0.0193` vs `4b-NucDrop 0.4424`, `p = 0.695` `5/10`; `Held-Seen p2_all 0.7474`), and `4c-ObsFiltered-MLPOut-NucNorm` (`λ_nuc = 0.0003`, 15-ep warmup) hits `0.3811` (`p = 0.242` vs `4a`, `p = 0.232` vs `4b`; `Held-Seen 0.7065`). Both significantly degrade NLL calibration (`Held-Novel p2_all 3.3743 / 3.5162` vs `4a 2.2199`, `+1.154 / +1.296` nats `p = 0.064 / 0.037`; `Held-Seen 1.1014` vs `4a 0.5694`, `+0.532` `p = 0.0195`) and lower MDL AUROC (`0.8050 / 0.7707` vs `4a 0.8546`), because `ce_obs` trains `MLP_out(o_{t+1})` separately from affine `z_hat(m)`. Unregularized `M_train eff_rank = 9.79` (`W_phi 8.36`) confirms a quadratic pair-basis shortcut before `MLP_out`, while `NucNorm` still isolates the 4D cliff (`M_train 4.70`, `W_phi 4.70`, `σ_4/σ_5 = 4.06×/4.58×`) without improving `Held-Novel`. Both still beat `4a-CausalTF-ConcatICL` (`0.3065`): `+11.67 pts` (`p = 0.00195` `10/10`) and `+7.46 pts` (`p = 0.0488` `7/10`). RTX 5070 `923.00 s` (`119.52 MiB`). Soft talk: do not merge. This is not a public beat and not a general model.

Key numbers: mlp_out_hs_p2_all=0.7474, mlp_out_hn_p2_all=0.4232, mlp_out_hn_nll=3.3743, mlp_out_vs_4a_p=0.695, mlp_out_vs_4a_nll_delta=1.1544, mlp_out_vs_tf_p=0.00195, mlp_out_mdl=0.8050, mlp_out_m_rank=9.79, mlp_out_w_phi_rank=8.36, mlp_out_nuc_hn_p2_all=0.3811, mlp_out_nuc_m_rank=4.70, mlp_out_nuc_w_phi_rank=4.70, repeat_gap=0.0.

| Arm | Verdict | Note |
|---|---|---|
| 4c-ObsFiltered-MLPOut | FAIL | Refuted as `Held-NovelCombo` fix (`0.4232` vs `4a 0.4370` `p=0.695`, `4b-NucDrop 0.4424` `p=0.695`), NLL `+1.154` nats, `M_train eff_rank 9.79` pair-basis shortcut; beats `CausalTF-ConcatICL` (`+11.67 pts` `10/10` `p=0.00195`) |
| 4c-ObsFiltered-MLPOut-NucNorm | FAIL | Recovers 4D cliff (`M_train 4.70`, `W_phi 4.70`) without lifting `Held-Novel` (`0.3811` `p=0.242`), NLL `+1.296` `p=0.037`; beats `CausalTF-ConcatICL` (`+7.46 pts` `7/10` `p=0.0488`) |

Code: `python/imm_stage4c_mlp_readout/model.py` 29-177 `MLPReadoutStableRLSModel / spectral_rank_report / train_stage4c_model` (cursor/stage4c-mlp-readout); `python/imm_stage4c_mlp_readout/campaign.py` 54-431 `run_seed / judge_scorecard` (cursor/stage4c-mlp-readout).

Links: https://github.com/Mrpoink/Inventive-Machine-Model/pull/103. branch `cursor/stage4c-mlp-readout`. store `docs/stage4c-mlp-readout-numbers.json`, `docs/stage4c-mlp-readout-verdict.md`, `docs/stage4c-5a-parallel-synthesis.md`.


#### Stage 5a-FB15k237-Inductive — public FB15k-237 disjoint-entity / disjoint-session benchmark

**FALSIFIED** (campaign said `PARTIAL`). Verify: FALSIFIED. Version: `1.05`.

[R4 AUDIT FALSIFIED: pooled train+valid+test candidate/marginal leak; in Repaired R4 under strict train.txt-only purity, 0-param Item-Ridge-CF 0.4519 and Cosine-kNN-CF 0.4386 beat SetObsRLS 0.3611, p=0.00195.] Public `FB15k-237` inductive entity-stream benchmark (`forward_plus_inverse`, `K=128` tails, `1,241 / 265 / 267` Train/Dev/Held-Test entities, `SHA c7693f30...`, zero entity overlap, strictly disjoint `S1(5)` and `S2(3)` relations per entity, 10 seeds `51–60` + blind `8`, `repeat_gap = 0.0`, `future_peek_max = 0.0`, `affine_err_max = 0.0`, `y_test_scramble_gap_max = 0.0`, `e_obs_full_clause_tokens = true`, matched `non_emb ~120k`: `CausalTF 120,192`, `Stable-ZeroMeta 120,008`, `ObsRLS 120,024`). `5a-ObsRLS (Persistent)` hits **`0.5373`** `S2 all` / `0.5715` `S2 t=0` / `0.5005` `S1 t=2..4` / `0.5196` `All` Filtered Top-1 (`1.8259` `S2 all` NLL; blind seed `8` `0.5493` `S2 all`), significantly beating every equal-parameter neural baseline on `S2 all`: `Off` (`0.5097`, `+2.76 pts` `p = 0.00195` `10/10`), `Episodic` (`0.5207`, `+1.66 pts` `p = 0.00195` `10/10`), `Stable-ZeroMeta` (`0.5182`, `+1.91 pts` `p = 0.00977` `8/10`), `CausalTF-SingleSession` (`0.4820`, `+5.53 pts` `p = 0.00195` `10/10`), and `CausalTF-ConcatICL` (`0.5045`, `+3.28 pts` `p = 0.00391` `9/10`, `-1.40` nats NLL `p = 0.00195` `10/10`). Prequential `MDL AUROC = 0.5780` (`birth 0.5393`, `FP 0.4318`, blind `0.5730`), warmed nuclear norm compresses `M_train` to `eff_rank 19.08` / `W_phi 8.16` (`89.9%` mixed operators `<0.90`), and Seed-51 `M_train` neighbors are domain-coherent (`Roger Meddows Taylor` -> `Imogen Heap/Robert Fripp/Fred Frith`, `The Wizard of Oz` -> `The Polar Express/Where the Wild Things Are/300`). Still trails hub-dominated `Relation-Marginal Oracle` on `S2 all` (`0.5605` Filt Top-1, `p = 0.00195`) and `All` (`0.5346`, `p = 0.00195`), while matching Oracle on `S1 t=2..4` Filt Top-1 (`p = 0.0527` NS) and beating Oracle on `S1` Exact Top-1 (`+1.02 pts`, `0.4559` vs `0.4457`, `p = 0.00391` `9/10`), with slight NLL cost vs `Off` (`+0.0443` `S2 all`, `p = 0.0273`). RTX 3060 `1038.54 s` (`223.39 MiB`). Soft talk: do not merge. This is not a public beat and not a general model.

Key numbers: n_train_entities=1241, n_dev_entities=265, n_test_entities=267, oracle_s2_all=0.5605, oracle_s1_exact=0.4457, causaltf_single_s2_all=0.4820, causaltf_concat_s2_all=0.5045, causaltf_concat_nll=3.2229, zerometa_s2_all=0.5182, obsrls_off_s2_all=0.5097, obsrls_epi_s2_all=0.5207, obsrls_per_s2_all=0.5373, obsrls_per_s2_all_nll=1.8259, obsrls_per_s1_exact=0.4559, obsrls_mdl_auroc=0.5780, obsrls_fp_rate=0.4318, repeat_gap=0.0.

| Arm | Verdict | Note |
|---|---|---|
| 5a-CausalTF | SURVIVE | `120,192` non-emb (`SingleSession 0.4820` / `ConcatICL 0.5045` `S2 all` Filt Top-1, `3.2229` NLL, `future_peek=0`); trails `5a-ObsRLS (Persistent)` by `-5.53 / -3.28 pts` |
| 5a-Stable-ZeroMeta | SURVIVE | `120,008` non-emb (`0.5182` `S2 all` / `0.5663` `S2 t=0` Filt Top-1, `max|λ|=0.9485`); trails `5a-ObsRLS (Persistent)` by `-1.91 pts` (`p=0.00977`) |
| 5a-ObsRLS | PARTIAL | Persistent (`0.5373` `S2 all`) beats `Off` (`+2.76 pts` 10/10), `Episodic` (`+1.66 pts` 10/10), `ZeroMeta` (`+1.91 pts` 8/10), `CausalTF` (`+5.53 / +3.28 pts`, `-1.40` nats NLL), and Oracle `S1` Exact Top-1 (`+1.02 pts` `p=0.00391`); `MDL AUROC 0.5780` (`FP 0.4318`), trails `Relation-Marginal Oracle` on `S2 all` (`0.5605`) |

Code: `python/imm_stage5a_fb15k237/dataset.py` 246-519 `eval_relation_marginal_oracle / build_fb15k237_inductive_bundle` (cursor/stage5a-fb15k237-inductive); `python/imm_stage5a_fb15k237/model.py` 370-1010 `ObsRLSModel / infer_obsrls_split` (cursor/stage5a-fb15k237-inductive); `python/imm_stage5a_fb15k237/campaign.py` 226-604 `run_seed / judge_scorecard` (cursor/stage5a-fb15k237-inductive).

Links: https://github.com/Mrpoink/Inventive-Machine-Model/pull/102. branch `cursor/stage5a-fb15k237-inductive`. store `docs/stage5a-fb15k237-numbers.json`, `docs/stage5a-fb15k237-verdict.md`, `docs/stage4c-5a-parallel-synthesis.md`.


#### Stage 5b-FB15k237-DeHubbed-SetRLS-DeltaNet — de-hubbed FB15k-237 inductive Set-RLS, Bayesian Sigma_t calibration & Gated DeltaNet

**FALSIFIED** (campaign said `PASS`). Verify: FALSIFIED. Version: `1.05`.

[R4 AUDIT FALSIFIED: pooled train+valid+test candidate/marginal leak; in Repaired R4 under strict train.txt-only purity, 0-param Item-Ridge-CF 0.4519 and Cosine-kNN-CF 0.4386 beat SetObsRLS 0.3611, p=0.00195.] Public de-hubbed `FB15k-237` inductive entity-stream benchmark (`forward_plus_inverse`, `K=256` tails, top-1 tail `<=40%` -> `173` surviving relations, `min_rels=6` -> `1,432` entities: `1,002` Train / `214` Dev / `216` Held-Test, canonical split `SHA eaa57a28...`, zero entity overlap, strictly disjoint `S1(4)` and `S2(2)` relations per entity, `vocab_size=359`, `Relation-Marginal Oracle` `S2 all = 0.2269`, `All = 0.2353`, 10 seeds `51–60` + `51_repeat` + blind `8`, `repeat_gap = 0.0`, `future_peek_max = 0.0`, `affine_err_max = 0.0`, `order_inv_err_max = 0.0`, `y_test_scramble_gap_max = 0.0`, `max|Delta_acc(Point, BayesCal)| = 0.0`, `max|λ| = 0.9392`, matched `non_emb ~120k`: `CausalTF 120,064`, `GatedDeltaNet 120,080`, `SetObsRLS 120,056`). `5b-SetObsRLS (Persistent-BayesCal)` reaches **`0.3678`** `S2 all` Filt Top-1 / `0.3076` Exact Top-1 / `0.7076` Filt Top-5 / `2.5249` NLL (`All = 0.3370 / 2.6421`, `S1 t=2..3 = 0.3572 / 2.6246`, `S2 t=0 = 0.3444 / 2.5170`; blind seed `8` `S2 all = 0.3287 / 2.6119`), decisively beating `Relation-Marginal Oracle` (`0.2269`, **`+14.10 pts`**, `-0.2689` nats), `Off` (`0.2255`, **`+14.24 pts`**, `-0.2510` nats), `Episodic` (`0.2898`, **`+7.80 pts`**, `-0.2030` nats), `5b-CausalTF-ConcatICL` (`0.2618 / 5.9372` NLL, **`+10.60 pts`**, **`-3.412` nats**), `5b-GatedDeltaNet-ConcatICL` (`0.2257 / 5.4410` NLL, **`+14.21 pts`**, **`-2.916` nats**), and `5b-GatedDeltaNet-SingleSession` (`0.2164 / 4.4315` NLL, **`+15.14 pts`**, `-1.907` nats) on **`10/10` seeds (`p = 0.00195`)**. Prequential `MDL AUROC = 0.6908` (`0.7073` blind seed `8`, `birth_rate = 0.5593`, `fp_rate = 0.3005`), warmed nuclear norm yields `M_train eff_rank = 22.42` / `W_phi = 19.39` (`72.85%` mixed contractive `<0.90`), and `BayesCal` significantly improves `All` NLL (`-0.0163`, `p = 0.00195`, `10/10`) and `S1 t=2..3` NLL (`-0.0216`, `p = 0.00195`, `10/10`) over `Persistent-Point` with `0.0` accuracy drift (`S2 all` NLL `-0.0078`, `p = 0.23242` NS, `5/10`). RTX 5070 `384.44 s` (`210.99 MiB`). Soft talk: do not merge. This is not a public beat and not a general model.

Key numbers: k_tails=256, n_surviving_relations=173, n_train_entities=1002, n_dev_entities=214, n_test_entities=216, oracle_s2_all=0.2269, causaltf_concat_s2_all=0.2618, causaltf_concat_nll=5.9372, deltanet_single_s2_all=0.2164, deltanet_concat_s2_all=0.2257, deltanet_concat_nll=5.4410, setobsrls_off_s2_all=0.2255, setobsrls_epi_s2_all=0.2898, setobsrls_per_bayescal_s2_all=0.3678, setobsrls_per_bayescal_s2_all_nll=2.5249, setobsrls_per_bayescal_all=0.3370, setobsrls_per_bayescal_all_nll=2.6421, mdl_auroc=0.6908, blind8_mdl_auroc=0.7073, bayescal_all_nll_delta=-0.0163, repeat_gap=0.0.

| Arm | Verdict | Note |
|---|---|---|
| 5b-CausalTF | SURVIVE | `120,064` non-emb (`SingleSession 0.2310` / `ConcatICL 0.2618` `S2 all` Filt Top-1, `5.9372` NLL, `future_peek=0`); trails `5b-SetObsRLS (Persistent-BayesCal)` by `-13.68 / -10.60 pts` (`-3.412` nats NLL, `p=0.00195` `10/10`) |
| 5b-GatedDeltaNet | SURVIVE | `120,080` non-emb (`SingleSession 0.2164` / `ConcatICL 0.2257` `S2 all` Filt Top-1, `4.4315 / 5.4410` NLL, `future_peek=0`); trails `5b-SetObsRLS (Persistent-BayesCal)` by `-15.14 / -14.21 pts` (`-1.907 / -2.916` nats NLL, `p=0.00195` `10/10`) |
| 5b-SetObsRLS | PASS | `120,056` non-emb `Persistent-BayesCal` (`0.3678` `S2 all` Filt Top-1 / `2.5249` NLL) beats `Oracle` (`+14.10 pts`), `Off` (`+14.24 pts`), `Episodic` (`+7.80 pts`), `CausalTF-ConcatICL` (`+10.60 pts`, `-3.412` nats), and `GatedDeltaNet-ConcatICL` (`+14.21 pts`, `-2.916` nats) on `10/10` seeds (`p=0.00195`); `MDL AUROC=0.6908` (`0.7073` blind); `BayesCal` improves `All` NLL (`-0.0163`, `p=0.00195` `10/10`) with `0.0` accuracy drift |

Code: `python/imm_stage5b_fb15k237/dataset.py` 283-554 `eval_relation_marginal_oracle / build_fb15k237_dehubbed_bundle` (cursor/stage5b-fb15k237-setrls-deltanet); `python/imm_stage5b_fb15k237/model.py` 250-969 `GatedDeltaNetModel / SetObsRLSModel / infer_setobsrls_split` (cursor/stage5b-fb15k237-setrls-deltanet); `python/imm_stage5b_fb15k237/campaign.py` 248-660 `run_seed / judge_scorecard` (cursor/stage5b-fb15k237-setrls-deltanet).

Links: https://github.com/Mrpoink/Inventive-Machine-Model/pull/105. branch `cursor/stage5b-fb15k237-setrls-deltanet`. store `docs/stage5b-fb15k237-numbers.json`, `docs/stage5b-fb15k237-verdict.md`, `docs/stage5b-6a-parallel-synthesis.md`.


#### Stage 6a-Thought-To-Text — deterministic detached PrefixAR, FSQ(L=5) & E_obs verifier on Latent-Physics World

**PARTIAL**. Verify: none yet. Version: `1.06`.

Deterministic thought-to-text decoding on locked Latent-Physics World (`SHA 31af4fa3...`, 10 seeds `51–60` + `51_repeat` + blind `8`, `repeat_gap = 0.0`, `frozen_core_drift = 0.0`, `y_test_scramble_gap = 0.0`, `affine_err_max = 0.0`, `future_peek_max = 0.0`, `max_eig_mag <= 0.9146`, `fsq_repeatability_pct = 100.0%`, `Core non_emb = 85,872`, `Decoder non_emb = 27,685` `Joint-PosMLP` / `27,547` `PrefixAR`). `6a-Detached-PrefixAR` preserves standalone `4a-ObsFiltered` core with exact **`0.0` delta** (`Held-Seen p2_all = 0.8092`, `Held-Novel p2_all = 0.4370`), attains **`0.9902`** (`HS`) / **`0.9836`** (`HN`) `p2_all` valid grammar (`0.9812 / 0.9703` `p2_t0`, `+8.29 / +12.97 pts` `p2_all` and `+10.55 / +22.19 pts` `p2_t0` vs `Joint-PosMLP`, `p = 0.00195` `10/10`), **`100.0%` `Perm A vs B` byte determinism**, **`+21.88 pts` `HN` cross-episode byte consistency** (`0.7000` vs `0.4812`, `p = 0.00195` `10/10`), and **`0.7862` `HS` E2E state acc** (`97.2%` of `0.8092` core; `0.4219` `HN`). `6a-Detached-PrefixAR-FSQ-Verified` (`FSQ(L=5) + B=4` beam + `E_obs` reranking) hits `0.9906` (`HS`) / `0.9773` (`HN`) `p2_t0` grammar (`0.9895 / 0.9841` `p2_all`, `+13.02 pts` `HN p2_all` vs `Joint`, `p = 0.00195` `10/10`), tightest latent L2 (`42.04` `HS` / `48.62` `HN`), and lifts `[MODE_INVERT]` held-template `4–5` `RT State Match` (`0.7865 -> 0.9340` `HN`, `0.8042 -> 0.9266` `HS`), while `FSQ(L=5)` hurts continuous precision (`0.7766` vs `0.7862` `HS` E2E state acc, `p = 0.275` NS; `0.4111` vs `0.4219` `HN`, `p = 0.129` NS). Surprisingly, `6a-Joint-PosMLP` lifted `Held-Novel` core dynamics (`0.5303` vs `0.4370`, **`+9.34 pts`**, `p = 0.0273` `7/10`; `p2_t0 0.4516` vs `0.3695`, `p = 0.0430`), train-template `0–3` invert (`0.9947`), and `[MODE_OUTCOME]` `RT Match` (`0.9072` `HS` / `0.8413` `HN`), at the cost of non-AR grammar breaks (`0.8758 / 0.7484` `p2_t0`). Held-template `4–5` full-clause token accuracy stays `<10%` across all arms (`0.0985 / 0.0972` `FSQ-Verified`, `0.0891 / 0.0901` `Detached-PrefixAR`, `0.0499 / 0.0526` `Joint-PosMLP`). RTX 3060 `2278.72 s` (`206.81 MiB`). Soft talk: do not merge. This is not a public beat and not a general model.

Key numbers: core_non_emb=85872, detached_core_delta=0.0, detached_hs_core=0.8092, detached_hn_core=0.4370, joint_hn_core=0.5303, joint_hn_core_p=0.0273, prefix_ar_hs_grammar=0.9902, prefix_ar_hn_grammar=0.9836, fsq_hs_grammar_t0=0.9906, fsq_hn_grammar=0.9841, joint_hn_grammar_t0=0.7484, prefix_ar_hs_e2e_state=0.7862, fsq_hs_e2e_state=0.7766, perm_a_b_byte_match=1.0, prefix_ar_hn_cross_ep=0.7000, joint_hn_cross_ep=0.4812, fsq_hn_invert_rt_match=0.9340, prefix_ar_hn_invert_rt_match=0.7865, fsq_hn_invert_tok=0.0972, repeat_gap=0.0.

| Arm | Verdict | Note |
|---|---|---|
| 6a-Joint-PosMLP | PARTIAL | Lifts `Held-Novel` core dynamics (`0.5303` vs `0.4370`, `+9.34 pts` `p=0.0273`), train-template `0-3` invert (`0.9947`), and outcome `RT Match` (`0.9072 HS / 0.8413 HN`), while breaking non-AR grammar (`0.8758 / 0.7484 p2_t0`) and `HN` cross-ep consistency (`0.4812`) |
| 6a-Detached-PrefixAR | PARTIAL | Exact `0.0` core delta vs `4a-ObsFiltered`; hits `0.9902 HS / 0.9836 HN` grammar (`+13.0 pts` vs `Joint-PosMLP` `p=0.00195` `10/10`), `100.0%` `Perm A vs B` byte determinism, `+21.88 pts` `HN` cross-ep byte match (`0.7000` `p=0.00195`), and `0.7862 HS` E2E state acc (`97.2%` of core); held-template `4-5` invert stays `0.0891 / 0.0901` |
| 6a-Detached-PrefixAR-FSQ-Verified | PARTIAL | Exact `0.0` core delta; `FSQ(L=5) + E_obs` rerank leads `p2_t0` grammar (`0.9906 HS / 0.9773 HN`), latent L2 (`42.04 / 48.62`), and `[MODE_INVERT]` `RT State Match` (`0.7865 -> 0.9340 HN`, `0.8042 -> 0.9266 HS`), while `L=5` hurts continuous E2E precision (`0.7766` vs `0.7862` `HS`, `p=0.275` NS) and held-template `4-5` invert stays `0.0985 / 0.0972` |

Code: `python/imm_stage6a_thought_to_text/model.py` 135-699 `PosMLPDecoder / PrefixARDecoder / train_joint_posmlp / train_detached_prefix_ar` (cursor/stage6a-thought-to-text); `python/imm_stage6a_thought_to_text/campaign.py` 92-1270 `infer_rls_thoughts_persistent / run_seed / judge_scorecard` (cursor/stage6a-thought-to-text).

Links: https://github.com/Mrpoink/Inventive-Machine-Model/pull/106. branch `cursor/stage6a-thought-to-text`. store `docs/stage6a-thought-to-text-numbers.json`, `docs/stage6a-thought-to-text-verdict.md`, `docs/stage5b-6a-parallel-synthesis.md`.


#### Stage 4d-Sequential-Rivals-BayesCal — matched sequential fast-weight rivals (GatedDeltaNet & TTT-Linear) + Bayesian Sigma_t calibration

**PARTIAL** (campaign said `PASS`). Verify: CONFOUNDED. Version: `1.04`.

[R3 AUDIT PARTIAL/CONFOUNDED: original ff=16 rival crippling; in Repaired R3 against un-crippled ff>=48 RoPE/GDN/TTT rivals, ObsRLS-Additive 0.4992 and MultOp-GN-RLS 0.4966 retain a real +18pt win (p<0.01), though both plateau below 0.70 on Held-NovelCombo.] Matched `~85.8k` `non_emb` sequential fast-weight rivals on locked Latent-Physics World (`SHA 31af4fa3...`, 10 seeds `51–60` + `51_repeat` + blind `8`, `repeat_gap = 0.0`, `future_peek_max = 0.0`, `affine_err_max = 0.0`, `y_test_scramble_gap = 0.0`, `max|Delta_acc(Persistent-Point, Persistent-BayesCal)| = 0.0`, `rls_point_vs_stage4a_max_acc_diff = 0.0`, matched `non_emb`: `4d-GatedDeltaNet 85,784`, `4d-TTT-Linear 85,904`, `4d-RLS-ObsFiltered-BayesCal 85,872`, `4a-CausalTF 85,768`, `4a-Stable-ZeroMeta 85,776`). Both sequential rivals memorize `Seen` near-100% (`1.0000 / 0.9952`; `4d-TTT-Linear` inner fast weights actively update under `eval()` with mean `||W_5-W_0||_F = [1.2509, 1.2494]`, `min = 0.9648`) and `4d-TTT-Linear-ConcatICL` achieves cross-paragraph persistence (`+0.1813` at `Held-Seen p2_t0`, `p = 0.00195`), while `4d-GatedDeltaNet-ConcatICL` gains `+0.0625` (`p = 0.03906`). Yet `4d-RLS-ObsFiltered (Persistent-BayesCal)` (`0.7312 p2_t0 / 0.8092 p2_all` `Held-Seen`, `0.3695 p2_t0 / 0.4370 p2_all` `Held-Novel`) decisively beats `4d-GatedDeltaNet-ConcatICL` (`+40.62 / +41.98 pts` `Held-Seen`, `+11.95 / +17.03 pts` `Held-Novel`, `10/10` `p = 0.00195`) and `4d-TTT-Linear-ConcatICL` (`+30.86 / +36.46 pts` `Held-Seen`, `+12.60 pts` `Held-Novel p2_all`, `p <= 0.00391`). Exact Ridge posterior covariance `Sigma_t = (G_t + gamma I)^{-1}` with validation-only `kappa = 25.0` (`BayesCal`) preserves exact `0.0` accuracy delta vs `Persistent-Point` while cutting NLL on `10/10` seeds across all 4 splits (`Seen -0.1251`, `Held-Seen -0.1420`, `Held-Novel -0.6577` / `p2_all 2.2199 -> 1.6336`, `Noise/Absent -1.0869`, all `p = 0.00195`). Blind seed `8` `Persistent-BayesCal` hits `Held-Seen p2_all = 0.8281 / 0.5401` and `Held-Novel p2_all = 0.4036 / 2.2542` (vs Point `3.5659`). RTX 3060 `2136.19 s` (`120.85 MiB`). Soft talk: do not merge. This is not a public beat and not a general model.

Key numbers: deltanet_non_emb=85784, ttt_non_emb=85904, rls_non_emb=85872, deltanet_concat_hs=0.3895, deltanet_concat_hn=0.2667, ttt_concat_hs=0.4447, ttt_concat_hn=0.3109, ttt_concat_hn_nll=1.3676, rls_bayescal_hs_t0=0.7312, rls_bayescal_hs=0.8092, rls_bayescal_hn_t0=0.3695, rls_bayescal_hn=0.4370, rls_bayescal_hn_nll=1.6336, rls_point_hn_nll=2.2199, bayescal_kappa=25.0, bayescal_hs_all_nll_delta=-0.1420, bayescal_hn_all_nll_delta=-0.6577, bayescal_noise_all_nll_delta=-1.0869, max_delta_acc_point_vs_bayescal=0.0, repeat_gap=0.0.

| Arm | Verdict | Note |
|---|---|---|
| 4d-GatedDeltaNet | SURVIVE | `85,784` non-emb (`future_peek=0`); memorizes `Seen` (`1.0000 / 0.9997`) and reaches `0.3250 / 0.3895` `HS`, `0.2500 / 0.2667` `HN` (`ConcatICL`), trailing `4d-RLS-ObsFiltered` by `-40.62 / -41.98 pts` `HS` and `-11.95 / -17.03 pts` `HN` (`10/10` `p=0.00195`) |
| 4d-TTT-Linear | SURVIVE | `85,904` non-emb (`future_peek=0`, active eval inner updates `\|\|W_5-W_0\|\|_F=1.25`); memorizes `Seen` (`0.9950 / 0.9936`) and achieves `0.4227 / 0.4447` `HS`, `0.3016 / 0.3109` `HN` (`1.3676` NLL), beating `CausalTF-ConcatICL` while trailing `4d-RLS-ObsFiltered` by `-30.86 / -36.46 pts` `HS` and `-12.60 pts` `HN p2_all` (`p<=0.00391`) |
| 4d-RLS-ObsFiltered-BayesCal | PASS | `85,872` non-emb (`0.0` diff vs Stage 4a `Persistent-Point`); `Persistent-BayesCal` (`0.7312 / 0.8092` `HS`, `0.3695 / 0.4370` `HN`) beats `GatedDeltaNet-ConcatICL` and `TTT-Linear-ConcatICL` (`p<=0.00391`); `BayesCal` (`kappa=25.0`) preserves exact `0.0` accuracy delta while cutting NLL on `10/10` seeds (`HS -0.142`, `HN -0.658`, `Noise -1.087`, `p=0.00195`) |

Code: `python/imm_stage4d_sequential_rivals/model.py` 86-556 `GatedDeltaNetModel / TTTLinearModel / infer_rls_bayescal_episode_pair / calibrate_bayescal_kappa` (cursor/stage4d-sequential-rivals-bayescal); `python/imm_stage4d_sequential_rivals/campaign.py` 121-761 `_eval_rls_bayescal / run_seed / judge_scorecard` (cursor/stage4d-sequential-rivals-bayescal).

Links: https://github.com/Mrpoink/Inventive-Machine-Model/pull/108. branch `cursor/stage4d-sequential-rivals-bayescal`. store `docs/stage4d-sequential-rivals-numbers.json`, `docs/stage4d-sequential-rivals-verdict.md`, `docs/stage6b-4d-parallel-synthesis.md`.


#### Stage 6b-Joint-Prefix-Verified — joint PrefixAR + unquantized B=4 E_obs verifier on Latent-Physics World

**PARTIAL**. Verify: none yet. Version: `1.06`.

Unquantized `PrefixAR` + `B=4` `E_obs` reranking (zero `FSQ`) on locked Latent-Physics World (`SHA 31af4fa3...`, 10 seeds `51–60` + `51_repeat` + blind `8`, `repeat_gap = 0.0`, `frozen_core_drift = 0.0`, `detached_internal_core_delta = 0.0`, `y_test_scramble_gap = 0.0`, `affine_err_max = 0.0`, `future_peek_max = 0.0`, `max_eig_mag <= 0.9150`, `verified_repeatability_pct = 100.0%`, `Core non_emb = 85,872`, `PrefixAR non_emb = 27,547`, locked seed-209 sweep `lambda_dec = 0.25`, `p_tok_drop = 0.0`). Dropping `FSQ` in `6b-Detached Verified` strictly beats `6a-FSQ-Verified` on `RT Match` (`+5.65 pts` `HS p2_all` `p = 0.00391`, `+8.61 pts` `HN p2_all` `10/10` `p = 0.00195`), tightens `Latent L2` (`40.37 HS / 45.91 HN`, `10/10` `p = 0.00195`), recovers `Train (0–3)` inversion (`+10.38 pts` `p = 0.00195`), and hits **`0.7988`** `HS p2_all` `E2E State` (`0.4375 HN`, `+2.2 to +4.2 pts` vs `6a-FSQ-Verified` `p >= 0.20` NS) with `100.0%` `Perm A vs B` byte match. `6b-Joint Verified` (`lambda_dec = 0.25`) eliminates `6a-Joint-PosMLP`'s grammar failures (**`0.9962–0.9992`** valid grammar, `+25.08 pts` on `HN p2_t0` vs `Joint-PosMLP` `10/10` `p = 0.00195`), cuts `Latent L2` by `15–19 pts` (`p <= 0.00586`), triples `Held-Template (4–5)` inversion (`0.1531 HS / 0.1593 HN` vs `0.0499 / 0.0526`, `10/10` `p = 0.00195`; `RT State Match 0.9798 / 0.9772`), hits **`0.8614`** `MDL AUROC`, and reaches **`0.4831`** `HN p2_all` `E2E State` (`0.4156 p2_t0`, `+7.19 pts` vs `6a-Detached-PrefixAR` `p = 0.0371`; **`0.5508`** `HN` / `0.8633` `HS` on blind seed `8`), while `HN` core lift (`0.4858` vs `0.4370`, `+4.88 pts` `p = 0.160` NS) is non-significant and joint gradients raise `Latent L2` (`52.01 / 55.91`) and lower `HN` cross-episode byte match (`0.5844` vs `0.7000` `6a-Detached`, `p = 0.00391`). RTX 5070 `1755.07 s` (`206.58 MiB`). Soft talk: do not merge. This is not a public beat and not a general model.

Key numbers: core_non_emb=85872, prefix_ar_dec_non_emb=27547, locked_lambda_dec=0.25, detached_verified_hs_e2e_state=0.7988, detached_verified_hn_e2e_state=0.4375, detached_verified_hs_rt_match=0.9074, detached_verified_hn_rt_match=0.7996, detached_verified_hs_l2=40.37, detached_verified_hn_l2=45.91, joint_verified_hs_grammar=0.9962, joint_verified_hn_grammar_t0=0.9992, joint_verified_hn_grammar=0.9983, joint_verified_mdl_auroc=0.8614, joint_verified_hn_e2e_state=0.4831, blind8_joint_verified_hn_e2e=0.5508, joint_verified_hs_invert_4_5_tok=0.1531, joint_verified_hn_invert_4_5_tok=0.1593, perm_a_vs_b_byte_match=1.0, repeat_gap=0.0.

| Arm | Verdict | Note |
|---|---|---|
| 6b-Detached Greedy | PARTIAL | Exact `0.0` internal core delta (`0.8134 HS / 0.4397 HN`); hits `0.9951 HS / 0.9870 HN` grammar, `0.7952 HS / 0.4392 HN` E2E state, and `41.67 / 47.84` L2 without `FSQ`; held-template `4-5` invert stays `0.0992 / 0.0968` |
| 6b-Detached Verified | PARTIAL | Beats `6a-FSQ-Verified` on RT Match (`+5.65 pts` `HS`, `+8.61 pts` `HN` `10/10` `p=0.00195`), Latent L2 (`40.37 / 45.91`), and Train Invert (`+10.38 pts`), hitting `0.7988 HS` E2E State and `0.9424 / 0.9426` Invert RT Match; E2E gain vs `6a-FSQ-Verified` (`+2.2 to +4.2 pts`) is `p>=0.20` NS and held-template `4-5` invert stays `0.0980 / 0.0957` |
| 6b-Joint Greedy | PARTIAL | `lambda_dec=0.25` hits `0.9984 HS / 0.9986 HN` grammar, `0.8614` MDL AUROC, `0.4816 HN` E2E State, and `0.1467 / 0.1528` held-template `4-5` invert, with higher Latent L2 (`53.87 / 58.24`) and lower `HN` cross-ep byte match (`0.5906`) |
| 6b-Joint Verified | PARTIAL | Reaches `0.9962–0.9992` grammar (`+25.08 pts` vs `Joint-PosMLP` `10/10`), `3x` held-template `4-5` invert (`0.1531 HS / 0.1593 HN`), `0.8614` MDL AUROC, and `0.4831 HN` E2E State (`0.5508` blind seed `8`); `HN` core lift (`+4.88 pts` `p=0.160` NS), higher L2 (`52.01 / 55.91`), and lower `HN` cross-ep byte match (`0.5844`) |

Code: `python/imm_stage6b_joint_prefix_verified/model.py` 34-234 `drop_state_tokens_to_pad / PrefixARDecoder6b / train_joint_prefix_ar` (cursor/stage6b-joint-prefix-verified); `python/imm_stage6b_joint_prefix_verified/campaign.py` 90-1414 `tune_eta_on_val_seen_6b / _eval_arm_6b / run_seed / judge_scorecard` (cursor/stage6b-joint-prefix-verified).

Links: https://github.com/Mrpoink/Inventive-Machine-Model/pull/109. branch `cursor/stage6b-joint-prefix-verified`. store `docs/stage6b-joint-prefix-numbers.json`, `docs/stage6b-joint-prefix-verdict.md`, `docs/stage6b-4d-parallel-synthesis.md`.


#### Stage 7a-Code-Syntax-Exec — Dyck-JSON multi-bracket closure + PyTrace imperative execution

**PARTIAL**. Verify: none yet. Version: `1.07`.

Matched `~100k` `non_emb` coding mechanics suite (`Dyck-JSON` multi-bracket closure + `PyTrace` end-only imperative execution; `gate_hash = cb96aa61...`, `world_sha = e9e4a8b5...`, `data_sha = bb8f1a8f...`, commit `dcfe5a2678a4de18e7f1789d6cd989e9bb4bf65f`, 10 seeds `51–60` + `51_repeat` + blind `8`, `repeat_gap = 0.0`, `future_peek_max = 0.0` across all 6 models, `y_test_scramble_gap = 0.0` on seed `209`, `ring2d_comm_err_max = 5.96e-08`, `7a-IMM-StableMatrix` `max|lambda| <= 1.0 + 1e-5`, `7a-TTT-Linear` active eval updates `min ||W_T - W_0||_F > 0`, `pos_emb = 0`, `Dyck non_emb = 100,461–100,709`, `PyTrace non_emb = 98,576–98,824`). On `Dyck-JSON` ID (`d=1..4`, len `7–49`), `7a-IMM-StableMatrix` ranks #1 across every metric (**`0.9878`** closing acc, **`0.0382`** NLL, **`0.9520`** full-seq closing valid, **`0.9423`** full-seq struct valid, **`0.9647`** AR closing-tail exact, **`0.9532`** AR tail `len>=2`), significantly beating all 5 rivals (`+0.62 pts` vs `7a-Phase3-Ring2D` `p = 0.0156`, `+0.96 pts` vs `7a-DeltaProduct` `p = 0.00391`, `+1.93 pts` vs `7a-Mamba2-SSD`, `+2.14 pts` vs `7a-CausalTF-RoPE`, `+5.16 pts` vs `7a-TTT-Linear`, `p = 0.00195`). On `Dyck-JSON` OOD (`d=5..8`, len `65–95`), `7a-IMM-StableMatrix` (`0.8017` closing acc, `0.9911` NLL, `0.1542` AR tail exact) beats `7a-TTT-Linear` (`0.6286`, `+17.31 pts`), `7a-CausalTF-RoPE` (`0.7125`, `+8.92 pts`), and `7a-Mamba2-SSD` (`0.7875`, `+1.42 pts`, all `p <= 0.00391`), while trailing **`7a-DeltaProduct`** (`0.8465` closing acc, `0.2505` AR tail exact, `0.6044` NLL, `-4.49 pts`, `p = 0.00195`) and `7a-Phase3-Ring2D` (`0.8244`, `-2.27 pts`, `p = 0.00195`). On end-only `PyTrace` (`40–157` tokens, `S_6` swaps + `mod 8` + `if/else`, `3,000` train programs), all 6 models stay well below full execution (`0.1218–0.2652` ID vs `0.1250` chance); **`7a-Mamba2-SSD`** (`0.2652` ID / `0.2250` OOD), `7a-TTT-Linear` (`0.2585` ID / `0.2250` OOD, best NLL `1.8296 / 1.9703`), `7a-CausalTF-RoPE` (`0.2517` ID / `0.2217` OOD), and `7a-DeltaProduct` (`0.2205` ID / `0.2147` OOD) all beat `7a-IMM-StableMatrix` (`0.1600` ID / `0.1505` OOD, `p = 0.00195`), which only beats `7a-Phase3-Ring2D` (`0.1218` ID `p = 0.00391`, `0.1317` OOD `p = 0.0195`). Blind seed `8` `7a-IMM-StableMatrix` hits `Dyck ID/OOD/TailOOD = 0.9908 / 0.8148 / 0.1567` and `PyTrace ID/OOD = 0.1817 / 0.1600`. RTX 5070 `1020.93 s` (`707.55 MiB`). Soft talk: do not merge. This is not a public beat and not a general model.

Key numbers: imm_dyck_non_emb=100669, imm_pytrace_non_emb=98784, imm_dyck_id_closing_acc=0.9878, imm_dyck_id_nll=0.0382, imm_dyck_id_struct_valid=0.9423, imm_dyck_id_tail_exact=0.9647, imm_dyck_ood_closing_acc=0.8017, imm_dyck_ood_nll=0.9911, imm_dyck_ood_tail_exact=0.1542, deltaproduct_dyck_ood_closing_acc=0.8465, deltaproduct_dyck_ood_tail_exact=0.2505, ring2d_dyck_ood_closing_acc=0.8244, imm_pytrace_id_acc=0.1600, imm_pytrace_ood_acc=0.1505, mamba2_pytrace_id_acc=0.2652, mamba2_pytrace_ood_acc=0.2250, ttt_pytrace_id_acc=0.2585, ttt_pytrace_id_nll=1.8296, ttt_pytrace_ood_acc=0.2250, ttt_pytrace_ood_nll=1.9703, ring2d_comm_err_max=5.96e-08, future_peek_max=0.0, repeat_gap=0.0.

| Arm | Verdict | Note |
|---|---|---|
| 7a-Phase3-Ring2D | PARTIAL | `100,581` Dyck / `98,696` PyTrace non-emb (`comm_err=5.96e-08`); `#2` Dyck OOD (`0.8244` vs IMM `0.8017` `p=0.00195`; `0.9815` ID), chance-level on PyTrace (`0.1218 ID / 0.1317 OOD`) |
| 7a-CausalTF-RoPE | PARTIAL | `100,709` Dyck / `98,824` PyTrace non-emb; beats IMM on PyTrace (`0.2517 ID / 0.2217 OOD` `p=0.00195`), trails IMM on Dyck ID (`0.9664`) and Dyck OOD (`0.7125` `p=0.00195`) |
| 7a-Mamba2-SSD | PARTIAL | `100,589` Dyck / `98,704` PyTrace non-emb; `#1` PyTrace ID (`0.2652`) and tied `#1` OOD (`0.2250` `p=0.00195` vs IMM), trails IMM on Dyck ID (`0.9684`) and Dyck OOD (`0.7875` `p<=0.00391`) |
| 7a-DeltaProduct | PARTIAL | `100,605` Dyck / `98,720` PyTrace non-emb; `#1` Dyck OOD (`0.8465` closing acc, `0.2505` AR tail exact, `0.6044` NLL, `p=0.00195` vs IMM) and beats IMM on PyTrace (`0.2205 ID / 0.2147 OOD`), trails IMM on Dyck ID (`0.9782` `p=0.00391`) |
| 7a-TTT-Linear | PARTIAL | `100,461` Dyck / `98,576` PyTrace non-emb (active eval updates); best PyTrace NLL (`1.8296 ID / 1.9703 OOD`, `0.2585 / 0.2250` acc `p=0.00195` vs IMM), trails on Dyck ID (`0.9361`) and Dyck OOD (`0.6286` `p=0.00195`) |
| 7a-IMM-StableMatrix | PARTIAL | `100,669` Dyck / `98,784` PyTrace non-emb (`max|lambda|<=1.0+1e-5`); `PASS` Dyck-JSON ID (`#1` every metric, `0.9878` acc, `0.9423` struct valid, `p<=0.0156` vs all 5), `PARTIAL` Dyck OOD (`0.8017` `#3`), `FAIL` end-only PyTrace (`0.1600 ID / 0.1505 OOD` vs Mamba2-SSD `0.2652`, `p=0.00195`) |

Code: `python/imm_stage7a_code_syntax_exec/models.py` 144-769 `Phase3Ring2DBlock / CausalTFRoPEBlock / Mamba2SSDBlock / DeltaProductBlock / TTTLinearBlock / IMMStableMatrixBlock / Stage7aCausalModel` (cursor/stage7a-code-syntax-exec); `python/imm_stage7a_code_syntax_exec/campaign.py` 139-757 `_train_dyck / _eval_dyck_split / _train_pytrace / _eval_pytrace_split / run_seed / judge_scorecard` (cursor/stage7a-code-syntax-exec).

Links: https://github.com/Mrpoink/Inventive-Machine-Model/pull/111. branch `cursor/stage7a-code-syntax-exec`. commit `dcfe5a2678a4de18e7f1789d6cd989e9bb4bf65f`. store `docs/stage7a-code-syntax-numbers.json`, `docs/stage7a-code-syntax-verdict.md`, `docs/stage7-coding-suite-synthesis.md`.


#### Stage 7b-JSON-Schema-Invention — cross-session JSON schema invention & json.loads()-validated generation

**VOID** (campaign said `PASS`). Verify: FALSIFIED. Version: `1.07`.

[R5 AUDIT VOID/FALSIFIED: TRAIN_TEMPLATES == HELD_TEMPLATES == (0,1,2,3) template leak; in Repaired R5 under strict held Template 3, legacy IMM-Additive absolute pos_emb collapses to 0.0206 HN E2E.] Cross-session JSON schema invention and `json.loads()`-validated generation on locked `imm_json_schema_world` (`world_sha = fd9dd6d3...`, `gate_hash = 041af9e7...`, commit `1414fcad0a8c5c7762effb81578a448bbfab230c`, 10 seeds `51–60` + `51_repeat` + blind `8`, `repeat_gap = 0.0`, `affine_err_max = 0.0`, `future_peek_max = 0.0` across all 5 models, `max_eig_mag <= 0.9084`, `max|Delta_acc(Point, BayesCal)| = 0.0`, `TTT-Linear ||W_4-W_0||_F min = 0.8503 > 0` in `eval()`; matched `Core non_emb = 85,848–89,056` + `PrefixAR non_emb = 27,505–27,537`, `lambda_dec = 0.25`). On `Held-SeenSchema` (`S2 t=0 / S2 all`), `7b-IMM-v1` (`Persistent-BayesCal`) hits **`0.8336 / 0.8814`** state acc (`0.4082 / 0.3238` NLL) and **`0.8359 / 0.8792`** E2E valid+schema-correct JSON (`1.0000` `json.loads()` parse & closing-delim match with `Greedy`; `0.9984 / 0.9978` parse and `0.8281 / 0.8734` E2E with `B=4 E_obs Verified`), beating all 4 `ConcatICL` rivals (`CausalTF-RoPE 0.6042 / 0.6061`, `Mamba2-SSD 0.6111 / 0.6119`, `DeltaProduct 0.6153 / 0.6170`, `TTT-Linear 0.5956 / 0.5898`) by **`+26.2 to +28.9 pts`** on `10/10` seeds (`p = 0.00195`). On `Held-NovelSchema` (`S2 t=0 / S2 all`), `7b-IMM-v1` hits **`0.4070 / 0.4473`** state acc (`1.2142 / 1.4459` NLL) and `0.4023 / 0.4461` (`Greedy`) or `0.4148 / 0.4397` (`Verified`) E2E JSON (`+7 to +8 pts` state acc over `ConcatICL` rivals `0.3666–0.3773` on `S2 all`; significant vs `CausalTF-RoPE` `S1 t=2..4` `p = 0.01953` and `TTT-Linear` `S1 t=2..4` `p = 0.02148` & `S2 all` `p = 0.04297`, NS vs `DeltaProduct` `p = 0.13086` and `Mamba2-SSD` `p = 0.08398`; NLL beats `CausalTF-RoPE` `p <= 0.00586` and `Mamba2-SSD` `p = 0.00195`). `Sigma_t` `BayesCal` (`kappa = 25.0`) preserves exact `0.0` accuracy delta while cutting all-split NLL vs `Persistent-Point` (`Seen -0.0617 p=0.02734`, `HS -0.0755 p=0.00977`, `HN -0.6319 p=0.00195`, `Noise -1.1277 p=0.00195`). `B=4 E_obs Verified` lifts RT Thought Match (`+3.25 pts HS p=0.00391`, `+9.63 pts HN p=0.00195`) while `Greedy` edges E2E JSON by `~0.6%` (NS). `IMM-v1` attains **`0.8053`** MDL AUROC (`HS 0.9169`, `HN 0.6937`; birth rates `HS/HN/Noise-FP = 0.8742 / 0.3859 / 0.1852`), 4-rule schema probe `HS/HN` ep bit acc `0.9664 / 0.9287` (`combo 0.8727 / 0.7562`), **`1.0000` `Perm A vs B` byte-for-byte JSON determinism** on `HS` and `HN` (`perm_l2_diff_m = 2.85e-06`), and blind seed `8` `Persistent-BayesCal` `HS/HN S2 all = 0.8797 / 0.5312` state acc (`0.8453 / 0.4984` Verified E2E JSON). RTX 3060 `4355.16 s` (`225.90 MiB`). Soft talk: do not merge. This is not a public beat and not a general model.

Key numbers: imm_core_non_emb=86768, imm_dec_non_emb=27537, rival_dec_non_emb=27505, imm_hs_s2_t0_acc=0.8336, imm_hs_s2_all_acc=0.8814, imm_hs_s2_all_nll=0.3238, imm_hs_s2_t0_greedy_e2e_json=0.8359, imm_hs_s2_all_greedy_e2e_json=0.8792, imm_hs_s2_all_verified_e2e_json=0.8734, imm_hn_s2_t0_acc=0.4070, imm_hn_s2_all_acc=0.4473, imm_hn_s2_all_nll=1.4459, imm_hn_s2_t0_verified_e2e_json=0.4148, imm_hn_s2_all_greedy_e2e_json=0.4461, imm_hn_s2_all_verified_e2e_json=0.4397, deltaproduct_concat_hs_s2_all_e2e=0.6170, mdl_auroc_overall=0.8053, schema_probe_hs_ep_bit_acc=0.9664, schema_probe_hn_ep_bit_acc=0.9287, perm_a_vs_b_json_match_hs=1.0, perm_a_vs_b_json_match_hn=1.0, verified_vs_greedy_hn_rt_match_delta=0.0963, bayescal_hn_all_nll_delta=-0.6319, blind8_imm_hs_s2_all_acc=0.8797, blind8_imm_hn_s2_all_acc=0.5312, future_peek_max=0.0, repeat_gap=0.0.

| Arm | Verdict | Note |
|---|---|---|
| 7b-CausalTF-RoPE | SURVIVE | `86,216` core / `27,505` dec non-emb; `1.0000` `json.loads()` parse; `ConcatICL` hits `0.6042` acc / `0.6061` E2E `HS S2 all` and `0.3773 / 0.3806` `HN S2 all`, trailing `7b-IMM-v1` by `-27.72 / -27.31 pts` `HS` (`10/10` `p=0.00195`) |
| 7b-Mamba2-SSD | SURVIVE | `85,848` core / `27,505` dec non-emb; `1.0000` `json.loads()` parse; `ConcatICL` hits `0.6111` acc / `0.6119` E2E `HS S2 all` and `0.3717 / 0.3759` `HN S2 all`, trailing `7b-IMM-v1` by `-27.03 / -26.73 pts` `HS` (`10/10` `p=0.00195`) |
| 7b-DeltaProduct | SURVIVE | `89,056` core / `27,505` dec non-emb; `1.0000` `json.loads()` parse; `ConcatICL` hits `0.6153` acc / `0.6170` E2E `HS S2 all` and `0.3723 / 0.3778` `HN S2 all`, trailing `7b-IMM-v1` by `-26.61 / -26.22 pts` `HS` (`10/10` `p=0.00195`) |
| 7b-TTT-Linear | SURVIVE | `86,352` core / `27,505` dec non-emb (active eval updates `min \|\|W_4-W_0\|\|_F=0.8503`); `1.0000` `json.loads()` parse; `ConcatICL` hits `0.5956` acc / `0.5898` E2E `HS S2 all` and `0.3666 / 0.3708` `HN S2 all`, trailing `7b-IMM-v1` by `-28.58 / -28.94 pts` `HS` (`10/10` `p=0.00195`) and `-8.08 pts` `HN S2 all` state acc (`p=0.04297`) |
| 7b-IMM-v1 | PASS | `86,768` core / `27,537` dec non-emb; `Persistent-BayesCal + PrefixAR` hits `0.8814` acc / `0.8792` Greedy E2E JSON on `HS S2 all` (`+26.2 to +28.9 pts` vs all 4 `ConcatICL` rivals, `10/10` `p=0.00195`), `0.4473` acc / `0.4461` Greedy E2E on `HN S2 all`, `0.8053` MDL AUROC, `1.0000` `Perm A vs B` byte-for-byte JSON determinism, and `B=4 E_obs` Verified lifts `HN` RT Match (`+9.63 pts` `p=0.00195`) |

Code: `python/imm_stage7b_json_schema_invention/model.py` 308-1560 `PrefixARDecoder7b / CausalTFRoPEModel / Mamba2SSDModel / DeltaProductModel / TTTLinearModel / AffineStableRLSModel / infer_rls_7b` (cursor/stage7b-json-schema-invention); `python/imm_stage7b_json_schema_invention/campaign.py` 208-1128 `_eval_rival_full / _eval_imm_full / run_seed / judge_scorecard` (cursor/stage7b-json-schema-invention).

Links: https://github.com/Mrpoink/Inventive-Machine-Model/pull/112. branch `cursor/stage7b-json-schema-invention`. commit `1414fcad0a8c5c7762effb81578a448bbfab230c`. store `docs/stage7b-json-schema-numbers.json`, `docs/stage7b-json-schema-verdict.md`, `docs/stage7-coding-suite-synthesis.md`.


#### Stage 8a-MQ-NIAH-HybridKV — verbatim MQ-NIAH (L=64->512) & causal gate-written KV tape

**PARTIAL**. Verify: VERIFIED. Version: `1.08`.

[R6A AUDIT VERIFIED: validated in Repaired R6A where 8r-IMM-HybridKV retains 0.9803 Adj OOD, 0.9623 NonAdj OOD, and 0.8229 Overflow 20p.] Matched `~100k` `non_emb` verbatim multi-query needle-in-a-haystack (`MQ-NIAH`, `L=64 -> 512`, trained strictly on `L=64`; `gate_hash = ea669f88...`, `world_sha = 0e8f7bca...`, `data_sha = a1241b3d...`, commit `236878e4c6c9741ee10900d3587dc263d1a3d32d`, 10 seeds `51–60` + `51_repeat` + blind `8`, `repeat_gap = 0.0`, `future_peek_max = 0.0` across all 5 models, `pos_emb = 0` across all 5 models, `4/4` unit tests OK, `non_emb = 100,776–101,152`). Adding a causal `M_kv = 16` gate-written KV tape (`8a-IMM-HybridKV`, `100,858` `non_emb`, `max|λ| = 0.8829`, `gate_needle_mean = 0.9287–0.9352` vs `gate_filler_mean = 0.0002–0.0003`) resolves `8a-IMM-PureStable`'s contractive retrieval collapse (`0.1789` `L64` / `0.1630` `L128` / `0.1349` `L256` / `0.1060` `L512`, `0.0000` exact, `3.4694` NLL), achieving **`0.9956`** `L64` (`0.9836` exact, `0.0101` NLL), **`0.9909`** `L128` (`0.9660` exact, `0.0256` NLL), **`0.9841`** `L256` (`0.9450` exact, `0.0439` NLL), and **`0.9807`** `L512` (`0.9330` exact, `0.0527` NLL), plus **`1.0000`** acc / exact (`0.0001` NLL) across all 4 lengths on blind seed `8`. On paired 10-seed Wilcoxon tests, `8a-IMM-HybridKV` beats `8a-IMM-PureStable` (`+0.8168` to `+0.8748`, `10/10` `p = 0.00195`), crushes `8a-CausalTF-RoPE` on all OOD lengths (`+0.0994` `L128`, `+0.4859` `L256`, **`+0.8299`** `L512` where `CausalTF-RoPE` collapses to `0.1508` acc / `0.0012` exact / `7.9618` NLL, `10/10` `p = 0.00195`; `L64 -0.0030` `p = 0.29688` NS), beats `8a-Mamba2-SSD` across all 4 lengths (`+0.0163` `L64` `p = 0.00781`, `+0.0178` `L128` `p = 0.00391`, `+0.0530` `L256`, **`+0.2176`** `L512` vs `0.7631`, `10/10` `p = 0.00195`), and ties **`8a-DeltaProduct`** statistically across all 4 lengths (`0.9945` `L64`, `0.9951` `L128`, `0.9954` `L256`, `0.9923` `L512`; `p = 0.54102 / 0.43164 / 0.27539 / 0.49219` NS; `L512` NLL `+0.0242` `p = 0.62500` NS). Remaining engineering limitation: sequential Python-loop prefill at `L=512` (`B=64`) takes `639.90 ± 192.38 ms/batch` (`16.1×` slower than `DeltaProduct` `39.76 ms` and `49.3×` slower than `Mamba2-SSD` `12.97 ms`). RTX 5070 `3826.75 s` (`658.03 MiB`). Soft talk: do not merge. This is not a public beat and not a general model.

Key numbers: hybridkv_non_emb=100858, purestable_non_emb=100856, deltaproduct_non_emb=100792, mamba2_non_emb=100776, causaltf_non_emb=101152, hybridkv_l64_acc=0.9956, hybridkv_l128_acc=0.9909, hybridkv_l256_acc=0.9841, hybridkv_l512_acc=0.9807, hybridkv_l512_exact=0.9330, hybridkv_l512_nll=0.0527, hybridkv_l512_gate_needle=0.9325, hybridkv_l512_gate_filler=0.0002, hybridkv_blind8_all_lengths_acc=1.0000, purestable_l512_acc=0.1060, causaltf_l512_acc=0.1508, mamba2_l512_acc=0.7631, deltaproduct_l512_acc=0.9923, hybridkv_l512_prefill_ms=639.90, deltaproduct_l512_prefill_ms=39.76, mamba2_l512_prefill_ms=12.97, future_peek_max=0.0, repeat_gap=0.0.

| Arm | Verdict | Note |
|---|---|---|
| 8a-CausalTF-RoPE | PARTIAL | `101,152` non-emb, `pos_emb=0`; `#1` `L=64` ID (`0.9986` acc / `0.9944` exact / `0.0046` NLL), collapses OOD to `0.8915` `L=128`, `0.4982` `L=256`, and `0.1508` acc / `0.0012` exact / `7.9618` NLL at `L=512` (`-82.99 pts` vs HybridKV, `10/10` `p=0.00195`); `37.19 ms/batch` |
| 8a-Mamba2-SSD | PARTIAL | `100,776` non-emb, `pos_emb=0`; fastest `L=512` prefill (`12.97 ms/batch`); `0.9793` `L=64`, `0.9731` `L=128`, `0.9311` `L=256`, drops to `0.7631` acc / `0.4140` exact / `1.0706` NLL at `L=512` (`-21.76 pts` vs HybridKV, `10/10` `p=0.00195`) |
| 8a-DeltaProduct | PASS | `100,792` non-emb, `pos_emb=0`; `0.9945` `L=64`, `0.9951` `L=128`, `0.9954` `L=256`, `0.9923` acc / `0.9706` exact / `0.0285` NLL at `L=512` (`39.76 ms/batch`); statistically tied with `8a-IMM-HybridKV` across all 4 lengths (`p>=0.275` NS) |
| 8a-IMM-PureStable | FAIL | `100,856` non-emb, `pos_emb=0`, `max\|λ\|=0.9152`; contractive state collapse on verbatim `MQ-NIAH` (`0.1789 L=64 -> 0.1630 L=128 -> 0.1349 L=256 -> 0.1060` acc / `0.0000` exact / `3.4694` NLL at `L=512`, `-87.48 pts` vs HybridKV, `10/10` `p=0.00195`) |
| 8a-IMM-HybridKV | PARTIAL | `100,858` non-emb, `pos_emb=0`, `M_kv=16` causal gate-written KV tape (`max\|λ\|=0.8829`, `gate_needle=0.929-0.935` vs `filler=0.0002`); `PASS` recall recovery (`0.9956 L=64 -> 0.9807` acc / `0.9330` exact / `0.0527` NLL at `L=512`; `1.0000` blind seed `8`; beats PureStable, CausalTF `L>=128`, and Mamba2 `10/10` `p=0.00195`, ties DeltaProduct `p=0.492` NS); `PARTIAL` on `L=512` prefill latency (`639.90 ms/batch`, `16.1x` slower than DeltaProduct) |

Code: `python/imm_stage8a_mq_niah/models.py` 160-663 `CausalTFRoPEBlock / Mamba2SSDBlock / DeltaProductBlock / IMMStableMatrixBlock / IMMHybridKVBlock / Stage8aCausalModel / build_model` (cursor/stage8a-mq-niah-hybridkv); `python/imm_stage8a_mq_niah/run.py` 141-744 `_eval_split / _train_model / _check_future_peek / _measure_prefill_ms_l512 / run_seed / judge` (cursor/stage8a-mq-niah-hybridkv).

Links: https://github.com/Mrpoink/Inventive-Machine-Model/pull/115. branch `cursor/stage8a-mq-niah-hybridkv`. commit `236878e4c6c9741ee10900d3587dc263d1a3d32d`. store `docs/stage8a-mq-niah-numbers.json`, `docs/stage8a-mq-niah-verdict.md`, `docs/stage8-long-context-synthesis.md`.


#### Stage 8b-Drift-Haystack-Routing — non-stationary regime flip (T=36), 160-clause MDL haystack & <IT> pronoun router

**VOID** (campaign said `PARTIAL`). Verify: CONFOUNDED. Version: `1.08`.

[R6B AUDIT VOID/CONFOUNDED: unmasked raw entity leak in P1/P2 + oracle slot_gt/[14,20] router in P3; replaced cleanly by Repaired R6B.] router in P3; replaced cleanly by Repaired R6B.] Three long-context failure-detection and closed-form routing protocols on locked Latent-Physics World (`world_sha = 31af4fa3...`, `gate_hash = e014053e...`, commit `7d3521e15fb6feae33c58da10ffc5cb17349fecb`, 10 seeds `51–60` + `51_repeat` + blind `8`, `repeat_gap = 0.0`, `future_peek_t36_max = 0.0`, `max_eig_mag = 0.9146`, `ttt_step5_delta_eval_min = 0.8205`, `y_test_scramble_gap = 0.0` on seed `209`, `5/5` unit tests OK; matched `non_emb` trained strictly on `T=6` `Seen`: `8b-GatedDeltaNet 85,784`, `8b-TTT-Linear 85,904`, `8b-IMM-ObsFiltered 85,872` + `384` train-only `entity_bank`). **Protocol 1** (`T=36`, flip 2 traits at `t=18`, `PARTIAL`): `8b-GatedDeltaNet` and `8b-TTT-Linear` collapse post-flip (`Seen 0.9999/0.9973 -> 0.1692/0.1701`; `Unseen` settled `0.4341/0.2913`) and `RLS-Static` freezes (`0.3486` `Unseen` settled); closed-form `RLS-SurpriseForget` (`Bonferroni Mahalanobis` + `E_obs` trigger; pre-flip false-trigger `0.0063` `Unseen` / `0.0094` `Seen`, post-flip trigger `0.7234` `Unseen`) preserves pre-flip precision over `RLS-FixedForget` (`0.7879` vs `0.7569` `Unseen`, `+3.10 pts` `10/10` `p = 0.00195`), beats `RLS-Static` post-flip settled (`+33.21 pts`, `0.6807` vs `0.3486`, `10/10` `p = 0.00195`), and wins blind seed `8` (`0.7741` vs `0.7669` settled), while trailing `RLS-FixedForget` on 10-seed settled mean (`0.6807` vs `0.7391`, `p = 0.02734`) due to conservative `alpha=0.05/36` triggering on low-SNR seeds (`54, 57, 60`). **Protocol 2** (`160`-clause MDL haystack, `needle_len=8`, `PASS` on false-alarm control): `Bonferroni-Mahalanobis-Manager` cuts false alarms **23.6×** vs `Naive-Stage4a-Manager` (**`0.0817`** vs `1.9314 / 160`, `p = 0.00781`), lifts precision (**`0.8957`** vs `0.6355`, `p = 0.01953`), preserves clean unfragmented streams (**`0.9344`** vs `0.4406`, `p = 0.01172`), clean transition retention (`0.9994` vs `0.9883`, `p = 0.00781`), AUROC (**`0.9141`** vs `0.8989`, `10/10` `p = 0.00195`), and clean follow-up NLL (`0.2661` vs `0.2704`, `p = 0.03711`) at conservative per-step recall (`0.3559` vs `0.5129`, `p = 0.00586`; `F1 0.4932` vs `0.4942`; blind seed `8` `prec=0.9048, rec=0.5195, f1=0.6600, auroc=0.9628, FA/160=0.0980, unfrag=0.9375`). **Protocol 3** (`<IT>` pronoun coreference router, `Unseen T=32`, `PASS`): closed-form `E_obs` Bayesian posterior routing achieves **`0.9883`** final `<IT>` routing accuracy (`t=15..19: 0.8766 -> 0.9539 -> 0.9758 -> 0.9875 -> 0.9883`; `1.0000` blind seed `8`), reaching `<IT> t=1..5` **`0.8303`** / `0.5626` NLL, distractor follow-up **`0.8533`** / `0.3799` NLL, referent follow-up **`0.8750`** / `0.3410` NLL, and post-intro **`0.8216`** / `0.4813` NLL, beating `RLS-RecencyHeuristic` (`+58.86 pts` `<IT> t=1..5`, `+22.66 pts` distractor, `+25.69 pts` post-intro), `RLS-NoRouter`, `8b-GatedDeltaNet`, and `8b-TTT-Linear` on `10/10` seeds (`p = 0.00195`). RTX 3060 `2118.60 s` (`524.83 MiB`). Soft talk: do not merge. This is not a public beat and not a general model.

Key numbers: deltanet_non_emb=85784, ttt_non_emb=85904, imm_obsfiltered_non_emb=85872, p1_unseen_surpriseforget_pre=0.7879, p1_unseen_surpriseforget_post_settled=0.6807, p1_unseen_fixedforget_pre=0.7569, p1_unseen_fixedforget_post_settled=0.7391, p1_unseen_static_post_settled=0.3486, p1_blind8_unseen_surpriseforget_settled=0.7741, p2_bonferroni_precision=0.8957, p2_bonferroni_recall=0.3559, p2_bonferroni_auroc=0.9141, p2_bonferroni_fa_per_160=0.0817, p2_naive_fa_per_160=1.9314, p2_bonferroni_unfragmented_rate=0.9344, p3_e_obs_it_routing_acc_final=0.9883, p3_e_obs_blind8_it_routing_acc=1.0000, p3_e_obs_it_t1_5_acc=0.8303, p3_recency_it_t1_5_acc=0.2417, p3_e_obs_distractor_acc=0.8533, p3_recency_distractor_acc=0.6267, p3_e_obs_post_intro_acc=0.8216, future_peek_t36_max=0.0, repeat_gap=0.0.

| Arm | Verdict | Note |
|---|---|---|
| 8b-GatedDeltaNet | FAIL | `85,784` non-emb (`cpos` omitted); Protocol 1 collapses after `t=18` regime flip (`Seen 0.9999 -> 0.1692` post-flip / `0.1694` settled; `Unseen` settled `0.4341`); Protocol 3 `<IT>` `0.4155 t=1..5` / `0.2638` distractor / `0.3010` post-intro (`-52.06 pts` vs `E_obs` router, `10/10` `p=0.00195`) |
| 8b-TTT-Linear | FAIL | `85,904` non-emb (`cpos` omitted, active eval updates `min=0.8205`); Protocol 1 collapses after `t=18` flip (`Seen 0.9973 -> 0.1701`; `Unseen` settled `0.2913`); Protocol 3 `<IT>` `0.3917 t=1..5` / `0.2419` distractor / `0.2943` post-intro (`-52.73 pts` vs `E_obs` router, `10/10` `p=0.00195`) |
| 8b-IMM-ObsFiltered-RegimeFlip | PARTIAL | `85,872` core non-emb (frozen `T=6` weights, `max\|λ\|=0.9146`); `RLS-SurpriseForget` preserves pre-flip precision over `RLS-FixedForget` (`0.7879` vs `0.7569` `Unseen`, `+3.10 pts` `10/10` `p=0.00195`; false-trigger `0.0063`), beats `RLS-Static` post-flip settled (`+33.21 pts` `10/10` `p=0.00195`), and wins blind seed `8` (`0.7741` vs `0.7669`), while conservative `alpha=0.05/36` triggers at `0.7234` and trails `FixedForget` on pooled settled mean (`0.6807` vs `0.7391`, `p=0.02734`) |
| 8b-Bonferroni-Mahalanobis-Manager | PASS | Protocol 2 `T=160` MDL haystack: cuts false alarms `23.6x` vs `Naive-Stage4a` (`0.0817` vs `1.9314/160`, `p=0.00781`), lifts precision (`0.8957` vs `0.6355`, `p=0.01953`), preserves `0.9344` unfragmented clean streams (`p=0.01172`), `0.9994` transition retention, and lifts AUROC (`0.9141` vs `0.8989`, `10/10` `p=0.00195`) at conservative recall (`0.3559` vs `0.5129`) |
| 8b-RLS-E_obs-IT-Router | PASS | Protocol 3 `<IT>` pronoun router (`Unseen T=32`): `0.9883` final `<IT>` routing acc (`1.0000` blind seed `8`), beating `RLS-RecencyHeuristic` (`+58.86 pts` `<IT> t=1..5`, `+22.66 pts` distractor, `+25.69 pts` post-intro), `RLS-NoRouter`, `8b-GatedDeltaNet`, and `8b-TTT-Linear` on `10/10` seeds (`p=0.00195`) |

Code: `python/imm_stage8b_drift_haystack/models.py` 74-200 `PosFreeGatedDeltaNetModel / PosFreeTTTLinearModel / train_seq_t6` (cursor/stage8b-drift-haystack-routing); `python/imm_stage8b_drift_haystack/protocols.py` 126-1102 `calibrate_mahalanobis_stats_on_val / infer_rls_regime_rollout / eval_protocol1 / eval_protocol2 / eval_protocol3` (cursor/stage8b-drift-haystack-routing); `python/imm_stage8b_drift_haystack/campaign.py` 132-706 `run_seed / judge_scorecard` (cursor/stage8b-drift-haystack-routing).

Links: https://github.com/Mrpoink/Inventive-Machine-Model/pull/114. branch `cursor/stage8b-drift-haystack-routing`. commit `7d3521e15fb6feae33c58da10ffc5cb17349fecb`. store `docs/stage8b-drift-haystack-numbers.json`, `docs/stage8b-drift-haystack-verdict.md`, `docs/stage8-long-context-synthesis.md`.



#### Stage 10a-Wall1-Comp-Recon — compositional disentanglement, associative reconsolidation & mechanistic X-ray

**PARTIAL**. Verify: VERIFIED_CLEAN. Version: `1.10:1`.

Tests Wall 1 on locked Latent-Physics World (world_sha 31af4fa327d3..., gate_hash 1fd5cc77d4ac..., 10 pooled seeds 51-60 + 51_repeat + blind seed 8, repeat_gap=0.0, future_peek_max=0.0, y_test_scramble_gap=0.0, ~86k non_emb parity, pool_wall=1031.94 s, max VRAM 399.25 MiB). Protocol A (Held-NovelCombo p2_all): 10a-MultOp-Disentangled (86127 non-emb) reaches 0.5866 +- 0.1510 (p2_t0 0.5828, Seen 0.8175, Held-Syntax 0.8202, Blind8 0.5898), statistically beating all 4 neural rivals and both 0p floors: 10a-MultOp-Unconstrained (0.4372, p=0.01953), 10a-CausalTF-RoPE-Fair (0.3224, p=0.00391), 10a-GatedDeltaNet-Fair (0.3178, p=0.00391), and 10a-ObsRLS-Additive (0.2915, p=0.00195), while matching the oracle-M ceiling (0.5822) with negligible multistart basin_escape_gain (+0.0012) and missing the >=0.65 gate (gates_passed=false). Protocol B (3-Episode Reconsolidation): 10a-MultOp-Reconsolidate (86127 non-emb) hits 0.7123 Core / 0.5365 Contextual (Blind8 0.3134), delivering +0.0903 transitive transfer over Isolated (0.4462, p=0.00195 10/10), keeping core_bleed at +0.0023 (<=0.03 PASS, p=0.25000), and beating 10a-GatedDeltaNet-Concat on Core (+0.3740 vs 0.3383, p=0.00195), while trailing DeltaNet on Contextual (0.6527, p=0.16016 NS) and missing >=0.65. X-Ray: WH deg1=0.9749, commutator_ratio=0.2104, jac_cond=16.78, eobs_snr=38.48. POST_POOL_AUDIT=VERIFIED_CLEAN (max_recompute_err=0.0). public_beat_claim=false. is_general_model=false.

Key numbers: proto_a_disentangled_hn_p2_all=0.586589, proto_a_disentangled_hn_p2_all_std=0.150968, proto_a_disentangled_hn_p2_t0=0.582812, proto_a_disentangled_blind8=0.589844, proto_a_unconstrained_hn_p2_all=0.43724, proto_a_causaltf_hn_p2_all=0.322396, proto_a_gdn_hn_p2_all=0.317839, proto_a_obsrls_hn_p2_all=0.291536, proto_a_max_rival_p=0.019531, proto_b_recon_core=0.712326, proto_b_recon_ctx=0.536458, proto_b_isolated_ctx=0.446181, proto_b_gdn_core=0.338281, proto_b_gdn_ctx=0.652691, proto_b_transfer_gain=0.090278, proto_b_core_bleed=0.002344, oracle_m_ceiling_acc=0.582161, basin_escape_gain=0.001172, wh_deg1_linear_frac=0.974908, commutator_ratio=0.210435, jac_cond_number=16.775686, eobs_snr_state_over_syntax=38.483602, gates_passed=False, repeat_gap=0.0, max_recompute_err=0.0, public_beat_claim=False, is_general_model=False.

| Arm | Verdict | Note |
|---|---|---|
| 10a-GatedDeltaNet-Fair | SURVIVE | 86,617 non-emb; ProtoA Seen 0.3901 / HS 0.4046 / HN 0.3178 (B8 0.3268); trails Disentangled p=0.00391 |
| 10a-CausalTF-RoPE-Fair | SURVIVE | 86,601 non-emb; ProtoA Seen 0.3821 / HS 0.3911 / HN 0.3224 (B8 0.3216); trails Disentangled p=0.00391 |
| 10a-ObsRLS-Additive | FAIL | 86,130 non-emb; ProtoA Seen 0.4111 / HS 0.4176 / HN 0.2915 (B8 0.2747); trails Disentangled p=0.00195 |
| 10a-MultOp-Unconstrained | PARTIAL | 86,041 non-emb; ProtoA Seen 0.7667 / HS 0.7630 / HN 0.4372 (B8 0.3711); trails Disentangled p=0.01953 |
| 10a-MultOp-Disentangled | PARTIAL | 86,127 non-emb; ProtoA Seen 0.8175 / HS 0.8202 / HN 0.5866 (B8 0.5898); beats all rivals p<=0.01953, matches oracle_m 0.5822, misses >=0.65 |
| 10a-GatedDeltaNet-Concat | PARTIAL | 86,617 non-emb; ProtoB Core 0.3383 / Contextual 0.6527 (Ctx First-2 0.4319) |
| 10a-MultOp-Isolated | PARTIAL | 86,127 non-emb; ProtoB Core 0.7147 / Contextual 0.4462 |
| 10a-MultOp-Reconsolidate | PARTIAL | 86,127 non-emb; ProtoB Core 0.7123 / Contextual 0.5365 (B8 0.3134); +0.0903 transfer vs Isolated p=0.00195, core_bleed=+0.0023 PASS, +0.3740 Core vs DeltaNet p=0.00195, misses >=0.65 ctx |

Code: `python/imm_stage10a_wall1_comp_recon/models.py` 1-950 `MultOpDisentangledModel` (cursor/stage10a-wall1-comp-recon); `python/imm_stage10a_wall1_comp_recon/protocols.py` 1-1200 `run_protocol_a / run_protocol_b` (cursor/stage10a-wall1-comp-recon); `python/imm_stage10a_wall1_comp_recon/xray.py` 1-350 `compute_xray` (cursor/stage10a-wall1-comp-recon).

Links: branch `cursor/stage10a-wall1-comp-recon`. store `docs/stage10a-verdict.md`, `docs/stage10a-numbers.json`, `docs/stage10-walls-and-xray-synthesis.md`, `VERIFY_STAGE10.md`, `public/data/verify_stage10_prepool.json`, `public/data/verify_stage10_postpool.json`.


#### Stage 10b-Wall2-Qwen-Text — frozen Qwen3-0.6B real-text grounding (ProPara + LongMemEval) & X-ray

**FAIL**. Verify: VERIFIED_CLEAN. Version: `1.10:2`.

Tests Wall 2 on frozen Qwen3-0.6B (gate_hash 4ff631736249..., 10 pooled seeds 51-60 + 51_repeat + blind seed 8, repeat_gap=0.0, zero_oracle_ast_violations_max=0, zero_prefix_ce_diff_max=0.022744, pool_wall=3294.2 s on RTX 3060, gates_passed=false: 4 PASS / 9 FAIL). Task B1 (ProPara R2 Next-State, ~88k trainable): 10b-Qwen3-IMMv2-Persistent (88,281) reaches 0.6599 +- 0.0128 Held Acc (NLL 0.8299, F1 0.4812, mdl_auroc=0.4807, Blind8 0.6975), beating 10b-Qwen3-CausalHead (0.6204, p=0.00391), 10b-Qwen3-GatedDeltaNet (0.6358, p=0.00781), and 0p-Majority-Present (0.6173, p=0.00195), yet losing -0.1673 to 0p-ActionStep-Empirical (0.8272, p=0.00195) and missing >=0.70 / mdl_auroc >=0.65. Task B2 (LongMemEval-Oracle 16 sessions, ~1.20M trainable, 8-token prefix): 10b-Qwen3-IMMv2-Hybrid (1,199,811) cuts stale_fact_intrusion to 7.04% (<=10% PASS vs TurnRAG-Top4 14.81%, p=0.00781), yet ties 10b-Qwen3-GatedDeltaNet-Adapter (1,199,138; sub_rec 0.0487 vs 0.0481, p=1.00000; F1 0.1323 vs 0.1397, p=0.92188), loses -0.0889 to TurnRAG-Top4 on substring_recall (0.1376, p=0.00195), and misses bal_abs (49.12% < 65%), abs_rec (24.55% < 25%), and GC PPL drift (-23.29%). X-Ray: h_mid_erank=1.0594 -> e_obs_erank=14.2730, cusum_recall=0.9444, online_em_prob=0.9661, hybridkv_gate_ratio=1.2650. POST_POOL_AUDIT=VERIFIED_CLEAN (max_recompute_err=1.776e-15). public_beat_claim=false. is_general_model=false.

Key numbers: b1_immv2_persistent_held_acc=0.659877, b1_immv2_persistent_held_std=0.012833, b1_immv2_persistent_mdl_auroc=0.480709, b1_immv2_persistent_blind8=0.697531, b1_actionstep_held_acc=0.82716, b1_majority_held_acc=0.617284, b1_causalhead_held_acc=0.62037, b1_gdn_held_acc=0.635802, b2_imm_sub_recall=0.048677, b2_imm_token_f1=0.132346, b2_imm_stale_intrusion_pct=7.037037, b2_imm_bal_abs_pct=49.124579, b2_imm_abs_recall_pct=24.545455, b2_imm_gc_ppl_drift_pct=-23.289382, b2_gdn_sub_recall=0.048148, b2_gdn_token_f1=0.139744, b2_turnrag_sub_recall=0.137566, b2_turnrag_stale_intrusion_pct=14.814815, b2_nomem_sub_recall=0.047619, h_mid_erank=1.059435, e_obs_erank=14.27298, cusum_update_trigger_recall=0.944444, online_em_pronoun_max_prob=0.966075, hybridkv_ans_vs_filler_gate_ratio=1.265046, gates_passed=False, repeat_gap=0.0, max_recompute_err=1.7763568394002505e-15, public_beat_claim=False, is_general_model=False.

| Arm | Verdict | Note |
|---|---|---|
| 0p-Majority-Present | SURVIVE | B1 0 trainable; Held Acc 0.6173 / NLL 0.9320 / F1 0.2545 |
| 0p-ActionStep-Empirical | PASS | B1 0 trainable; Held Acc 0.8272 / NLL 0.4292 / F1 0.6116; beats IMMv2-Persistent +0.1673 p=0.00195 |
| 10b-Qwen3-CausalHead | SURVIVE | B1 88,003 trainable; Held Acc 0.6204 +- 0.0269; trails IMMv2-Persistent p=0.00391 |
| 10b-Qwen3-GatedDeltaNet | SURVIVE | B1 88,531 trainable; Held Acc 0.6358 +- 0.0284 (B8 0.5741); trails IMMv2-Persistent p=0.00781 |
| 10b-Qwen3-IMMv2-Episodic | FAIL | B1 88,281 trainable; Held Acc 0.6611 +- 0.0152, NLL 0.8280 |
| 10b-Qwen3-IMMv2-Persistent | FAIL | B1 88,281 trainable; Held Acc 0.6599 +- 0.0128 (B8 0.6975), mdl_auroc=0.4807; beats CausalHead/GDN/Majority p<=0.00781, loses -0.1673 to ActionStep p=0.00195 |
| 10b-Qwen3-NoMemory | SURVIVE | B2 0 trainable; sub_rec 0.0476, F1 0.1082, stale 7.41%, bal_abs 48.46% |
| 10b-Qwen3-TurnRAG-Top4 | PARTIAL | B2 0 trainable (+261.3 ctx tok); sub_rec 0.1376, F1 0.1201, stale 14.81%, bal_abs 55.39%, GC drift +11.46% |
| 10b-Qwen3-GatedDeltaNet-Adapter | FAIL | B2 1,199,138 trainable; sub_rec 0.0481, F1 0.1397, stale 6.67%, bal_abs 49.30%, GC drift -16.85% |
| 10b-Qwen3-IMMv2-Hybrid | FAIL | B2 1,199,811 trainable; stale 7.04% PASS (vs TurnRAG 14.81% p=0.00781), sub_rec 0.0487, F1 0.1323, bal_abs 49.12%, abs_rec 24.55%, GC drift -23.29%; ties GDN p=1.0 |

Code: `python/imm_stage10b_wall2_qwen_text/models.py` 1-1000 `Qwen3IMMv2 / IMMv2HybridAdapterB2` (cursor/stage10b-wall2-qwen-text); `python/imm_stage10b_wall2_qwen_text/task_b1_propara.py` 1-700 `run_task_b1` (cursor/stage10b-wall2-qwen-text); `python/imm_stage10b_wall2_qwen_text/task_b2_longmemeval.py` 1-1000 `run_task_b2` (cursor/stage10b-wall2-qwen-text).

Links: branch `cursor/stage10b-wall2-qwen-text`. store `docs/stage10b-verdict.md`, `docs/stage10b-numbers.json`, `docs/stage10-walls-and-xray-synthesis.md`, `VERIFY_STAGE10.md`, `public/data/verify_stage10_prepool.json`, `public/data/verify_stage10_postpool.json`.

#### Stage 1.11:1-Baseline-Stress — compound stress diagnosis across S1-S4 & mechanistic X-ray

**PARTIAL**. Verify: VERIFIED_CLEAN. Version: `1.11:1`.

Compound-stress baseline on S1-S4 (gate_hash ec35b6f950f5..., 10 pooled seeds 51-60 + 51_repeat + blind seed 8, repeat_gap=0.0, max_recompute_err=0.0, prepool_1_11_1=PASS with 0 violations). 1.11-IMM-Baseline achieves S1_all=0.3035, S2_all=0.3369, S3_contextual=0.2203, S4_pytrace_query=0.1281, ece_overall=0.0478 (Blind8 S1/S2/S3/S4: 0.3071/0.3452/0.2448/0.2188). Statistically beats 1.11-GatedDeltaNet-Fair (S1=0.2734 p=0.00195, S2=0.3124 p=0.00195) and 1.11-CausalTF-RoPE-Fair (S1=0.2214, S2=0.2767, S3_ctx=0.1349), while exposing severe compound-stress failures on X-ray: blip_false_reset_rate=0.9885, pronoun_misroute_under_flip=0.8594, and buffered history dependence. POST_POOL_AUDIT=VERIFIED_CLEAN (max_recompute_err=0.0). public_beat_claim=false. is_general_model=false.

Key numbers: imm_s1_all=0.303504, imm_s2_all=0.336913, imm_s3_contextual=0.220312, imm_s4_pytrace_query=0.128125, imm_ece_overall=0.047809, gdn_s1_all=0.273449, gdn_s2_all=0.31239, ctf_s1_all=0.22135, ctf_s2_all=0.276727, wilcoxon_vs_gdn_s1_p=0.001953125, wilcoxon_vs_gdn_s2_p=0.001953125, blip_false_reset_rate=0.988542, pronoun_misroute_under_flip_rate=0.859375, repeat_gap=0.0, max_recompute_err=0.0, gates_passed=False, public_beat_claim=False, is_general_model=False.

| Arm | Verdict | Note |
|---|---|---|
| 0p-Majority | SURVIVE | S1=0.1263, S2=0.1497, S3_ctx=0.1240, S4=0.1052 |
| 0p-ActionMarginal | SURVIVE | S1=0.2683, S2=0.2940, S3_ctx=0.1453, S4=0.1052 |
| 1.11-CausalTF-RoPE-Fair | FAIL | S1=0.2214, S2=0.2767, S3_ctx=0.1349, S4=0.1229, ECE=0.0355 |
| 1.11-GatedDeltaNet-Fair | PARTIAL | S1=0.2734, S2=0.3124, S3_ctx=0.2099, S4=0.1292, ECE=0.0457 |
| 1.11-IMM-Baseline | PARTIAL | S1=0.3035, S2=0.3369, S3_ctx=0.2203, S4=0.1281; beats GDN on S1/S2 p=0.00195; blip_false_reset=0.9979 |

Code: `python/imm_v1_11_1_stress/worlds_stress.py` 1-600 `build_stress_suite` (cursor/v1.11-baseline-stress); `python/imm_v1_11_1_stress/managers.py` 1-700 `run_v111_manager` (cursor/v1.11-baseline-stress); `python/imm_v1_11_1_stress/run_stress.py` 1-500 `run_stress_suite` (cursor/v1.11-baseline-stress).

Links: branch `cursor/v1.11-baseline-stress`. store `docs/v1_11_1-stress-verdict.md`, `docs/v1_11_1-stress-numbers.json`, `docs/v1.11-stress-and-prose-report.md`, `VERIFY_V1_11.md`, `public/data/verify_v1_11_1_prepool.json`, `public/data/verify_v1_11_2_postpool.json`.

#### Stage 1.11:2-Prose-Invention — frozen Qwen3-0.6B unseen-chain P1/P2 prose & ProPara P3 X-ray

**FAIL**. Verify: VERIFIED_CLEAN. Version: `1.11:2`.

Frozen Qwen3-0.6B prose grounding baseline (gate_hash 32b6d4111d1a..., 10 pooled seeds 51-60 + 51_repeat + blind seed 8, pool_wall=3048.2s, repeat_gap=0.0, max_recompute_err=0.0, gates_passed=false). 1.11-Qwen3-IMMv2-Hybrid (446242 trainable): P1 unseen-chain text_acc=0.1644 +- 0.0278 (NLL 2.0760, Blind8 0.1062, misses <=0p-Lexical-Empirical 0.1938), P2 composition text_acc=0.1469 +- 0.0288 (NLL 2.1053, gain +0.0013, Blind8 0.1562), zero_mem_ppl_drift=0.0000%, standalone_gen_chat_drift=0.0000%. Ties 1.11-Qwen3-GatedDeltaNet-Adapter (450785 trainable; P1=0.1431, P2=0.1456) while beating TurnRAG (0.1062/0.0000) and NoMemory (0.0500/0.0063). P3 ProPara: held_acc=0.6605 +- 0.0279, mdl_auroc=0.4982, snr=0.0398, e_obs_erank=7.7714. POST_POOL_AUDIT=VERIFIED_CLEAN (max_recompute_err=0.0). public_beat_claim=false. is_general_model=false.

Key numbers: imm_p1_text_acc=0.164375, imm_p2_text_acc=0.146875, imm_p1_nll=2.075985, imm_p2_nll=2.105296, gdn_p1_text_acc=0.143125, gdn_p2_text_acc=0.145625, turnrag_p1_text_acc=0.10625, nomem_p1_text_acc=0.05, lex_p1_text_acc=0.19375, p3_held_acc=0.660494, p3_mdl_auroc=0.498207, p3_snr=0.0398, p3_e_obs_erank=7.77137, zero_mem_ppl_drift_pct=0.0, standalone_gen_chat_ppl_drift_pct=0.0, repeat_gap=0.0, max_recompute_err=0.0, gates_passed=False, public_beat_claim=False, is_general_model=False.

| Arm | Verdict | Note |
|---|---|---|
| 0p-Lexical-Empirical | SURVIVE | 0 trainable; P1=0.1938, P2=0.1313 |
| 1.11-Qwen3-NoMemory | SURVIVE | 0 trainable; P1=0.0500, P2=0.0063 |
| 1.11-Qwen3-TurnRAG-Top4 | FAIL | 0 trainable; P1=0.1062, P2=0.0000, stale_err=0.0813 |
| 1.11-Qwen3-GatedDeltaNet-Adapter | FAIL | 450785 trainable; P1=0.1431, P2=0.1456 |
| 1.11-Qwen3-IMMv2-Hybrid | FAIL | 446242 trainable; P1=0.1644, P2=0.1469, P3 held_acc=0.6605, mdl_auroc=0.4982; misses P1/P2/SNR/AUROC gates |

Code: `python/imm_v1_11_2_prose/prose_tasks.py` 1-900 `run_prose_invention` (cursor/v1.11-prose-invention).

Links: branch `cursor/v1.11-prose-invention`. store `docs/v1.11.2-prose-verdict.md`, `docs/v1.11.2-prose-numbers.json`, `docs/v1.11-stress-and-prose-report.md`, `VERIFY_V1_11.md`, `public/data/verify_v1_11_1_prepool.json`, `public/data/verify_v1_11_2_postpool.json`.

#### Stage 1.12:1-Manager-Knockout — 17-config manager knockout & NatParam + Napkin N7 X-ray

**PASS**. Verify: VERIFIED_CLEAN. Version: `1.12:1`.

17-row controlled manager ablation on identical T0 checkpoint (gate_hash dd729423766a..., 10 pooled seeds 51-60 + 51_repeat + blind seed 8, repeat_gap=0.0, max_recompute_err=0.0, prepool_1_12_1=PASS with 0 violations). Isolates why K0 (Full 1.11 Manager: test_composite=0.2488, blip_false_reset=0.9979, ECE=0.0740) underperformed: dropping HardChi2 alone (K2=0.2488, p=1.00000) leaves CUSUM firing at 0.9979, dropping CUSUM alone (K1=0.2553, p=0.08398) hurts retention (0.8203), whereas removing BOTH CUSUM+HardChi2 (K6) lifts test_composite to 0.2623 (+0.0135, p=0.00977) with retention 0.9326; stripping all 5 heuristic patches (K9 Bare-RLS) reaches 0.2638 (+0.0149, p=0.00391). Napkin N7 (Student-t IRLS + Coherence Forgetting + Convex CI + MacKay pi/8, eliminating CUSUM/HardChi2/W_assoc/BayesCal) reaches 0.2616 (+0.0128 vs K0, p=0.00977), cuts blip_false_reset to 0.0052, keeps retention_12_in_8 at 0.9326, lowers ECE to the best 1.12:1 mark (0.0621), and unlocks T2..T4 in 1.12:2. POST_POOL_AUDIT=VERIFIED_CLEAN (max_recompute_err=0.0). public_beat_claim=false. is_general_model=false.

Key numbers: k0_test_composite=0.248811, k3_no_online_em_test_composite=0.249152, k6_no_cusum_hardchi2_test_composite=0.262301, k9_bare_rls_test_composite=0.263754, n6_test_composite=0.253797, n7_test_composite=0.261646, n7_diff_vs_k0=0.012834, n7_p_vs_k0=0.009765625, k0_blip_false_reset_rate=0.997917, n7_blip_false_reset_rate=0.005208, k0_ece_overall=0.074029, n7_ece_overall=0.062146, repeat_gap=0.0, max_recompute_err=0.0, gates_passed=True, public_beat_claim=False, is_general_model=False.

| Arm | Verdict | Note |
|---|---|---|
| K0 (Full 1.11 Manager) | PARTIAL | test_comp=0.2488, val=0.2477, blip_reset=0.9979, ECE=0.0740 |
| K3 (No OnlineEM) | FAIL | test_comp=0.2492 (+0.0003, p=0.01172) |
| K6 (No CUSUM, No HardChi2) | PASS | test_comp=0.2623 (+0.0135, p=0.00977), blip_reset=0.0000 |
| K9 (Bare RLS) | PASS | test_comp=0.2638 (+0.0149, p=0.00391) |
| N6 (BOCPD+Dir+NatPoE+MacKay) | PASS | test_comp=0.2538 (+0.0050, p=0.27539) |
| N7 (Napkin Student-t+CohForget+CI+MacKay) | PASS | test_comp=0.2616 (+0.0128, p=0.00977), blip_reset=0.0052, ECE=0.0621 |

Code: `python/imm_v1_12_tournament/managers_1_12.py` 1-629 `config_flags / run_o1_streaming_manager` (cursor/v1.12-knockout-tournament); `python/imm_v1_12_tournament/tournament.py` 1-386 `run_tournament` (cursor/v1.12-knockout-tournament).

Links: branch `cursor/v1.12-knockout-tournament`. store `docs/v1_12-tournament-verdict.md`, `docs/v1_12-tournament-numbers.json`, `docs/v1.12-knockout-xray-atlas.md`, `VERIFY_V1_12.md`, `public/data/verify_v1_12_1_prepool.json`, `public/data/verify_v1_12_2_postpool.json`.

#### Stage 1.12:2-Trunk-Permutations — 6x3 O(1) streaming core motion trunks (T0..T4 x K0/N6/N7)

**PASS**. Verify: VERIFIED_CLEAN. Version: `1.12:2`.

18-cell 6x3 factorial across trunks T0 (Buffered IMM), T1 (O(1) Streaming IEKF-3 IMM), T2/T3/T3b (Cartan-Lie), and T4 (Affine-Monoid + 4-Octant O(1) Filter) paired with managers K0/N6/N7 at ~88k-89k non-emb parity (gate_hash dd729423766a..., pool_wall=1921.02s, peak_vram=1597.12 MiB, repeat_gap=0.0, future_peek_max=0.0, y_test_scramble_gap=0.0). Streaming T1 matches buffered T0 (streaming_vs_buffered_gap=+0.000196). T2..T4 escape T0/T1's involution saddle (involution_step1_grad_norm 1.30 -> T2=11.54, T4=11.03) and activate non-commuting root generators (torus_alpha_frac 1.0000 -> 0.4163 in T4). T4+N7 (87988 non-emb, strict O(1) 1224 B/entity at T=12 and T=48) achieves test_composite=0.3206 vs T0+K0 0.2488 (+0.0718, p=0.00391), lifting S2_all=0.4119 (S2_swap_shift=0.2986), S3_contextual=0.4188, and ECE=0.0386. POST_POOL_AUDIT=VERIFIED_CLEAN (max_recompute_err=0.0). public_beat_claim=false. is_general_model=false.

Key numbers: t0_k0_test_composite=0.248811, t1_k0_test_composite=0.249007, t2_n7_test_composite=0.303774, t3_n7_test_composite=0.277801, t3b_n7_test_composite=0.273375, t4_n7_test_composite=0.320599, t4_n7_diff_vs_t0_k0=0.071788, t4_n7_p_vs_t0_k0=0.00390625, streaming_vs_buffered_gap=0.000196, t4_state_bytes_per_entity=1224, t0_inv_step1_grad=1.296334, t4_inv_step1_grad=11.025058, t4_torus_alpha_frac=0.416289, t4_n7_ece_overall=0.038571, repeat_gap=0.0, max_recompute_err=0.0, gates_passed=True, public_beat_claim=False, is_general_model=False.

| Arm | Verdict | Note |
|---|---|---|
| T0+K0 (Buffered IMM + Full 1.11 Mgr) | PARTIAL | 89,312 non-emb; val=0.2477, test=0.2488 |
| T1+N7 (Streaming O(1) 220B IMM + N7) | PASS | 89,312 non-emb, 220 B/ent; test=0.2616 (p=0.00977) |
| T2+N7 (Cartan-Lie mu=0 + N7) | PASS | 88,034 non-emb, 348 B/ent; test=0.3038 (p=0.00195) |
| T3+N7 (Cartan-Lie mu=0.25 + N7) | PASS | 88,034 non-emb, 348 B/ent; test=0.2778 (p=0.00195) |
| T3b+N7 (Cartan-Lie Damped + N7) | PASS | 87,942 non-emb, 348 B/ent; test=0.2734 (p=0.00586) |
| T4+N7 (AffineMonoid 4-Octant + Napkin N7) | PASS | 87,988 non-emb, 1224 B/ent; val=0.3029, test=0.3206 (+0.0718, p=0.00391), ECE=0.0386 |

Code: `python/imm_v1_12_tournament/trunks_1_12.py` 1-492 `CartanLieTrunkModel / AffineMonoidNapkinModel` (cursor/v1.12-knockout-tournament); `python/imm_v1_12_tournament/managers_1_12.py` 217-629 `run_o1_streaming_manager` (cursor/v1.12-knockout-tournament).

Links: branch `cursor/v1.12-knockout-tournament`. store `docs/v1_12-tournament-verdict.md`, `docs/v1_12-tournament-numbers.json`, `docs/v1.12-knockout-xray-atlas.md`, `VERIFY_V1_12.md`, `public/data/verify_v1_12_1_prepool.json`, `public/data/verify_v1_12_2_postpool.json`.

#### Stage 1.12:3-Promotion-Gate — pre-registered val-only selection & held-test promotion gate

**PASS**. Verify: VERIFIED_CLEAN. Version: `1.12:3`.

Pre-registered val-only selection gate across all 18 (trunk, manager) cells (gate_hash dd729423766a..., select_and_judge_val_only_ast_ok=True). Val-only selector picks T4+N7 (val_composite=0.3029). On held test: T4+N7 reaches 0.3206 vs T0+K0 0.2488 (+0.0718, Wilcoxon two-sided p=0.00391 <= 0.05), strictly positive across all 4 slices (S1_all +0.0107, S2_all +0.0739, S3_contextual +0.1932, S4_pytrace_query +0.0094; min_slice_diff=+0.009375), Blind seed 8 confirms 0.3053 vs 0.2815 (+0.0237), is_true_O1=True (1224 B/entity), patches_eliminated=4 -> decision=PROMOTE_CANDIDATE. POST_POOL_AUDIT=VERIFIED_CLEAN (max_recompute_err=0.0). public_beat_claim=false. is_general_model=false.

Key numbers: decision=PROMOTE_CANDIDATE, val_selected_pair=T4+N7, val_composite_mean=0.302854, held_candidate_mean=0.320599, held_baseline_mean=0.248811, mean_diff=0.071788, wilcoxon_p=0.00390625, min_slice_diff=0.009375, blind_seed_8_winner=0.305262, blind_seed_8_baseline=0.281531, is_true_O1=True, patches_eliminated=4, repeat_gap=0.0, max_recompute_err=0.0, gates_passed=True, public_beat_claim=False, is_general_model=False.

| Arm | Verdict | Note |
|---|---|---|
| T0+K0 (Baseline) | PARTIAL | val=0.2477, held_test=0.2488, blind8=0.2815 |
| T4+N7 (Val-Selected Candidate) | PASS | val=0.3029, held_test=0.3206 (+0.0718, p=0.00391), min_slice=+0.009375, blind8=0.3053 -> PROMOTE_CANDIDATE |

Code: `python/imm_v1_12_tournament/tournament.py` 315-386 `summarize_pool_verdict` (cursor/v1.12-knockout-tournament).

Links: branch `cursor/v1.12-knockout-tournament`. store `docs/v1_12-tournament-verdict.md`, `docs/v1_12-tournament-numbers.json`, `docs/v1.12-knockout-xray-atlas.md`, `VERIFY_V1_12.md`, `public/data/verify_v1_12_1_prepool.json`, `public/data/verify_v1_12_2_postpool.json`.

#### Stage 1.12:4-Prose-Verify — frozen Qwen3-0.6B real-text transfer check for T4+N7 vs 1.11 rivals

**PARTIAL**. Verify: VERIFIED_CLEAN. Version: `1.12:4`.

Real-text transfer verification of promoted T4+N7 on frozen Qwen3-0.6B (10 pooled seeds 51-60 + 51_repeat + blind seed 8, pool_wall=4015.70s, O(1) state=12496 B/entity invariant, P1/P2 trainable=446850, P3 trainable=91410, actual_model_eval_repeat_gap=0.0 [raw timing omission note: 7.0515 s wall-clock diff]). Do-no-harm: zero_mem_ppl_drift=0.0000%, standalone_gen_chat_drift=0.0000%. On P1/P2 prose: P1=0.1494 +- 0.0433 (NLL 2.0798), P2=0.1388 +- 0.0193 (NLL 2.0920, Blind8 P1/P2=0.1875/0.1437); ties 1.11-Qwen3-IMMv2-Hybrid on P1/P2 acc (p=0.4961/0.6406 NS), beats IMMv2-Hybrid on P2 NLL (-0.0133, p=0.00977), ties GatedDeltaNet-Adapter (p>=0.5566), and beats TurnRAG/NoMemory (p<=0.02344) while trailing 0p-Lexical-Empirical on P1 (-0.0444, p=0.00391). On P3 ProPara: gains significantly on mdl_auroc (0.5385 vs 0.4982, +0.0403, p=0.04883) and snr (0.0610 vs 0.0398), yet loses held_acc (0.6099 vs 0.6605, -0.0506, p=0.00781). Combined verdict: SYMBOLIC_PROMOTE_1_12_3__TEXT_MIXED_KEEP_1_11_TEXT. POST_POOL_AUDIT=VERIFIED_CLEAN (max_recompute_err=0.0). public_beat_claim=false. is_general_model=false.

Key numbers: t4n7_p1_text_acc=0.149375, t4n7_p2_text_acc=0.13875, t4n7_p1_nll=2.079834, t4n7_p2_nll=2.092003, t4n7_p3_held_acc=0.609877, t4n7_p3_mdl_auroc=0.538508, t4n7_p3_snr=0.061047, t4n7_p3_e_obs_erank=4.382244, vs_111_p1_diff=-0.015, vs_111_p2_nll_diff=-0.013293, vs_111_p2_nll_p=0.009765625, vs_111_p3_held_acc_diff=-0.050617, vs_111_p3_held_acc_p=0.0078125, vs_111_p3_mdl_auroc_diff=0.040302, vs_111_p3_mdl_auroc_p=0.048828125, o1_state_bytes_per_entity=12496, zero_mem_ppl_drift_pct=0.0, standalone_gen_chat_ppl_drift_pct=0.0, actual_model_eval_repeat_gap=0.0, max_recompute_err=0.0, combined_status=SYMBOLIC_PROMOTE_1_12_3__TEXT_MIXED_KEEP_1_11_TEXT, gates_passed=False, public_beat_claim=False, is_general_model=False.

| Arm | Verdict | Note |
|---|---|---|
| 1.12-Qwen3-T4N7-Hybrid (P1/P2) | PARTIAL | 446,850 trainable, 12,496 B/ent O(1); P1=0.1494, P2=0.1388, P2_NLL=2.0920 (beats 1.11 p=0.00977); 0.0% drift |
| 1.12-Qwen3-T4N7-ProPara (P3) | PARTIAL | 91,410 trainable; mdl_auroc=0.5385 (+0.0403 vs 1.11 p=0.04883), SNR=0.0610; held_acc=0.6099 (-0.0506 vs 1.11 p=0.00781) |

Code: `python/imm_v1_12_tournament/prose_1_12_4.py` 1-650 `run_prose_verify_1_12_4` (cursor/v1.12-knockout-tournament).

Links: branch `cursor/v1.12-knockout-tournament`. store `docs/v1.12.4-prose-verdict.md`, `docs/v1.12.4-prose-numbers.json`, `docs/v1.12-knockout-xray-atlas.md`, `VERIFY_V1_12.md`, `public/data/verify_v1_12_1_prepool.json`, `public/data/verify_v1_12_2_postpool.json`.

#### Stage 1.13:1-Filter-Refinement — M0..M3 streaming filters on locked T4 (coref & martingale flip)

**PARTIAL**. Verify: VERIFIED_CLEAN. Version: `1.13:1`.

Controlled 4-filter knockout (M0=N7 control, M1=+Decoupled Coreference, M2=+2-Step Martingale Flip, M3=Unified N8) on locked T4 across 10 pooled seeds 51-60 + 51_repeat + blind seed 8 (gate_hash 9a83f9b15acb..., repeat_gap=0.0, max_recompute_err=0.0, prepool_1_13_1=PASS with 0 violations). M1 eliminates pronoun_misroute_under_flip_rate (0.9920 -> 0.0000; M3=0.0000) at 0.0000 blip_false_reset_rate and wins val M_best=M1, yet leaves overall test_composite unchanged (0.3204 vs M0 0.3206, diff=-0.0002, Wilcoxon p=0.37500 NS). M2 and M3 miss the true_flip_reset >= 0.50 capability gate (0.0000 on d_out=15.51 / c_null=0.38; test_composite M2=0.3216 p=0.76953, M3=0.3214 p=0.69531). POST_POOL_AUDIT=VERIFIED_CLEAN. public_beat_claim=false. is_general_model=false.

Key numbers: m_best_pool_val=M1, m0_test_composite=0.320599, m1_test_composite=0.320429, m2_test_composite=0.321577, m3_test_composite=0.321394, m1_p_vs_m0=0.375, m0_pronoun_misroute=0.992014, m1_pronoun_misroute=0.0, m3_pronoun_misroute=0.0, m2_true_flip_reset=0.0, repeat_gap=0.0, max_recompute_err=0.0, gates_passed=False, public_beat_claim=False, is_general_model=False.

| Arm | Verdict | Note |
|---|---|---|
| T4+M0 (N7 Control) | PASS | val=0.3029, test=0.3206, pronoun_misroute=0.9920 |
| T4+M1 (+Decoupled Coref, Val M_best) | PARTIAL | val=0.3022, test=0.3204 (p=0.37500), pronoun_misroute=0.0000 |
| T4+M2 (+Martingale Flip) | FAIL | val=0.3010, test=0.3216 (p=0.76953), true_flip_reset=0.0000 |
| T4+M3 (Unified M1+M2 / N8) | FAIL | val=0.3003, test=0.3214 (p=0.69531), pronoun_misroute=0.0000, true_flip_reset=0.0000 |

Code: `python/imm_v1_13_core/filters_1_13.py` 1-539 `filter_flags_1_13 / M0..M3` (cursor/v1.13-core-refinement).

Links: branch `cursor/v1.13-core-refinement`. store `docs/v1_13-core-verdict.md`, `docs/v1_13-core-numbers.json`, `docs/v1.13-core-and-sidecar-atlas.md`, `VERIFY_V1_13.md`, `public/data/verify_v1_13_1_prepool.json`, `public/data/verify_v1_13_2_postpool.json`.

#### Stage 1.13:2-Monoid-Trunks — T4..T5c Householder/z_cond/O(log L) scan trunks & KEEP_T4_M0 promotion gate

**PARTIAL**. Verify: VERIFIED_CLEAN. Version: `1.13:2`.

Trunks T4 (Cartan Affine-Monoid) vs T5a (Householder), T5b (z_cond + 2-step assoc + O(log L) scan over T4 Cartan roots), and T5c (z_cond + O(log L) scan Householder) x {M0, M_best} at ~88k non-emb parity (1,345 B/entity strict O(1) at T=12/T=48), with rivals and 0p floors across 10 seeds 51-60 + 51_repeat + blind seed 8 (repeat_gap=0.0, future_peek_max=0.0, y_test_scramble_gap=0.0, peak_vram=2068.22 MiB). Kogge-Stone O(log L) scan achieves 2.12x +- 0.88x speedup (parallel_scan_eq_diff=4.77e-7). However, strict do-no-harm promotion gate selects T5b+M0 on val (0.3057 vs T4+M0 0.3029) and rejects promotion (KEEP_T4_M0): T5b+M0 held test=0.3119 vs T4+M0 0.3206 (diff=-0.0087, Wilcoxon p=0.32227, S3_contextual=-0.0253, Blind8 0.2899 vs 0.3053). T5a (0.2367, p=0.00195) and T5c (0.2176, p=0.00195) underperform T4+M0, while T4+M0 strongly beats 1.11-GatedDeltaNet-Fair (0.2253, p=0.00195), 1.11-CausalTF-RoPE-Fair (0.1818, p=0.00195), 0p-ActionMarginal (0.2032, p=0.00195), and 0p-Majority (0.1263, p=0.00195). POST_POOL_AUDIT=VERIFIED_CLEAN (max_recompute_err=0.0). public_beat_claim=false. is_general_model=false.

Key numbers: decision=KEEP_T4_M0, t4_m0_test_composite=0.320599, t4_mbest_test_composite=0.321933, t5a_m0_test_composite=0.236672, t5b_m0_test_composite=0.311857, t5c_m0_test_composite=0.217643, t5b_m0_diff_vs_t4_m0=-0.008742, t5b_m0_p_vs_t4_m0=0.322265625, scan_speedup_x_mean=2.12422, gdn_fair_test_composite=0.225334, ctf_fair_test_composite=0.18179, action_marginal_test_composite=0.203211, majority_test_composite=0.126299, blind_seed_8_t4_m0=0.305262, blind_seed_8_t5b_m0=0.289879, repeat_gap=0.0, max_recompute_err=0.0, gates_passed=False, public_beat_claim=False, is_general_model=False.

| Arm | Verdict | Note |
|---|---|---|
| T4+M0 (Incumbent Control) | PASS | 87,988 non-emb, 1,345 B/ent; test=0.3206, Blind8=0.3053; beats all rivals/0p p=0.00195 |
| T4+M_best (M1) | PARTIAL | test=0.3219 (p=0.3750 NS vs T4+M0), pronoun_misroute=0.3976 |
| T5a+M0 (Householder) | FAIL | 87,992 non-emb; test=0.2367 (-0.0839, p=0.00195) |
| T5b+M0 (z_cond+Scan Cartan) | PARTIAL | 88,056 non-emb, 2.12x scan speedup; val=0.3057, test=0.3119 (-0.0087, p=0.32227) -> KEEP_T4_M0 |
| T5c+M0 (z_cond+Scan Householder) | FAIL | 87,948 non-emb; test=0.2176 (-0.1030, p=0.00195) |
| 1.11-GatedDeltaNet-Fair / CausalTF-RoPE-Fair | FAIL | GDN=0.2253, CausalTF=0.1818 (both lose to T4+M0 p=0.00195) |

Code: `python/imm_v1_13_core/trunks_1_13.py` 1-604 `parallel_affine_scan / T5a..T5c` (cursor/v1.13-core-refinement); `python/imm_v1_13_core/core_1_13.py` 1-420 `run_core_1_13` (cursor/v1.13-core-refinement).

Links: branch `cursor/v1.13-core-refinement`. store `docs/v1_13-core-verdict.md`, `docs/v1_13-core-numbers.json`, `docs/v1.13-core-and-sidecar-atlas.md`, `VERIFY_V1_13.md`, `public/data/verify_v1_13_1_prepool.json`, `public/data/verify_v1_13_2_postpool.json`.

#### Stage 1.13:3-Layer-Diag-ProPara — frozen Qwen3-0.6B L14 vs L28 de-sinked SNR & ProPara P3

**PARTIAL**. Verify: VERIFIED_CLEAN. Version: `1.13:3`.

Layer-depth representation diagnostic & unsegmented ProPara P3 on frozen Qwen3-0.6B across 10 seeds 51-60 + 51_repeat + blind seed 8 (gate_hash 37b420681ffd..., repeat_gap=0.0, max_recompute_err=0.0, train-only SVD de-sinking across 1,484 train uids with 0 val/test overlap and subspace min_sv >= 0.999). SVD de-sinking increases h_final effective rank (54.13 -> 78.65), yet raw layer-28 state/phrasing SNR falls well below layer-14 (raw_snr_l14=0.05369 vs raw_snr_l28_raw=0.01769, raw_snr_l28_desinked=0.00936). IMMSidecarProParaP3 (90421 trainable) lifts ProPara latent mdl_auroc to 0.5703 +- 0.0364 (up from 1.11:2 0.4982 and 1.12:4 0.5385) and e_obs SNR=0.05048 (erank=9.57), with held_acc=0.6512 +- 0.0202 (overall=0.5810, macro_f1=0.4381, Blind8 held_acc=0.6420). POST_POOL_AUDIT=VERIFIED_CLEAN. public_beat_claim=false. is_general_model=false.

Key numbers: raw_snr_l14=0.053689, raw_snr_l28_raw=0.017687, raw_snr_l28_desinked=0.009358, h_final_raw_erank=54.127961, h_final_desinked_erank=78.648932, p3_held_acc=0.651235, p3_overall_acc=0.581048, p3_held_macro_f1=0.438145, p3_mdl_auroc=0.570253, p3_e_obs_snr=0.050478, p3_e_obs_erank=9.571691, p3_blind8_held_acc=0.641975, repeat_gap=0.0, max_recompute_err=0.0, gates_passed=False, public_beat_claim=False, is_general_model=False.

| Arm | Verdict | Note |
|---|---|---|
| 1.13-IMMSidecarProParaP3 (L28 De-sinked) | PARTIAL | 90421 trainable; held_acc=0.6512, mdl_auroc=0.5703, snr=0.05048, Blind8=0.6420 |

Code: `python/imm_v1_13_wu_sidecar/cache_hfinal.py` 1-450 `train_only_svd_desink` (cursor/v1.13-wu-sidecar); `python/imm_v1_13_wu_sidecar/train_and_knockout.py` 1-1221 `run_p3_propara` (cursor/v1.13-wu-sidecar).

Links: branch `cursor/v1.13-wu-sidecar`. store `docs/v1.13-wu-sidecar-numbers.json`, `docs/v1.13-core-and-sidecar-atlas.md`, `VERIFY_V1_13.md`, `public/data/verify_v1_13_1_prepool.json`, `public/data/verify_v1_13_2_postpool.json`.

#### Stage 1.13:4-Wu-Sidecar-Readout — frozen Qwen3-0.6B W_U sidecar & 5-way R0..R4 knockout on P1/P2/P4/GenChat

**FAIL**. Verify: VERIFIED_CLEAN. Version: `1.13:4`.

Frozen Qwen3-0.6B unmasked 151,936-vocab W_U prototype sidecar (1.13-IMM-Sidecar 414,635 trainable, 12,264 B/entity strict O(1)) vs 1.13-GatedDeltaNet-Sidecar (414,322 trainable), NoMemory, TurnRAG-Top4, and 0p-Lexical-Empirical across R0..R4 on P1/P2/P4 & standalone GenChat (10 seeds 51-60 + 51_repeat + blind seed 8, pool_wall=3346.04s, repeat_gap=0.0, max_recompute_err=0.0). Under R0 (direct sidecar classifier), IMM-Sidecar-R0 reaches P1=0.1394, P2=0.1175, P4=0.1381, statistically tying GDN-Sidecar-R0 (0.1588/0.1187/0.1613; Wilcoxon p=0.3340/0.9512/0.1602 NS) and trailing 0p-Lexical-Empirical on P1 (0.1938). Under gated modes R1/R3/R4, val tuning sets tau_val=1.007 (up to 1.010) to hold standalone_gen_chat_ppl_drift=0.0000% (r3_abstention_precision=1.0000), causing near-total abstention (r3_mem_emit_rate=0.0633) so R1/R3/R4 collapse onto NoMemory (0.1331-0.1375 / 0.1375 / 0.0675-0.0688; Blind8 R0_P1=0.1125, R4_P4=0.0688). Removing the gate in always-on R2 poisons GenChat catastrophically (-17.7838%, TurnRAG=-31.1002%). POST_POOL_AUDIT=VERIFIED_CLEAN. public_beat_claim=false. is_general_model=false.

Key numbers: imm_r0_p1=0.139375, imm_r0_p2=0.1175, imm_r0_p4=0.138125, gdn_r0_p1=0.15875, gdn_r0_p2=0.11875, gdn_r0_p4=0.16125, imm_r2_p4=0.08375, imm_r2_gen_chat_drift_pct=-17.783758, turnrag_gen_chat_drift_pct=-31.100244, imm_r1_r3_r4_gen_chat_drift_pct=0.0, imm_tau_val_mean=1.007, imm_r3_mem_emit_rate=0.063333, nomem_p1=0.1375, lex_p1=0.19375, repeat_gap=0.0, max_recompute_err=0.0, gates_passed=False, public_beat_claim=False, is_general_model=False.

| Arm | Verdict | Note |
|---|---|---|
| 0p-Lexical-Empirical | SURVIVE | 0 trainable; P1=0.1938, P2=0.1313 |
| 1.13-Qwen3-NoMemory | SURVIVE | 0 trainable; P1=0.1375, P2=0.1375, P4=0.0688, GenChat drift=+0.0000% |
| 1.13-Qwen3-TurnRAG-Top4 | FAIL | 0 trainable; P1=0.1625, P2=0.0563, P4=0.0500, GenChat drift=-31.1002% |
| 1.13-GatedDeltaNet-Sidecar-R0/R1/R3 | FAIL | 414,322 trainable; R0 P1/P2/P4=0.1588/0.1187/0.1613; R1/R3 P1/P2/P4=0.1375/0.1375/0.0675-0.0688, drift=+0.0000% |
| 1.13-IMM-Sidecar-R0 | FAIL | 414,635 trainable, 12,264 B/ent; P1/P2/P4=0.1394/0.1175/0.1381 (ties GDN-R0 p>=0.1602) |
| 1.13-IMM-Sidecar-R2 (Always-On Tag) | FAIL | P1/P2/P4=0.1250/0.1369/0.0838, GenChat drift=-17.7838% (poison rate 1.0) |
| 1.13-IMM-Sidecar-R1/R3/R4 (Gated) | FAIL | tau_val=1.007; drift=+0.0000%, mem_emit=0.0633; P1/P2/P4=0.1331-0.1375/0.1375/0.0675-0.0688 |

Code: `python/imm_v1_13_wu_sidecar/models.py` 1-500 `IMMSidecar113 / GatedDeltaNetSidecar113` (cursor/v1.13-wu-sidecar); `python/imm_v1_13_wu_sidecar/train_and_knockout.py` 1015-1221 `_eval_readouts (R0..R4)` (cursor/v1.13-wu-sidecar).

Links: branch `cursor/v1.13-wu-sidecar`. store `docs/v1.13-wu-sidecar-numbers.json`, `docs/v1.13-core-and-sidecar-atlas.md`, `VERIFY_V1_13.md`, `public/data/verify_v1_13_1_prepool.json`, `public/data/verify_v1_13_2_postpool.json`.

#### Stage 1.14:1-Hazard-Monitor — read-only pre-failure hazard monitor on locked T4+F0

**PARTIAL**. Verify: VERIFIED_CLEAN. Version: `1.14:1`.

Read-only pre-failure hazard monitor on locked T4+F0 across 10 pooled seeds 51-60 + 51_repeat + blind seed 8 (gate_hash 989436fef4d4..., readonly_logits_max_diff=0.0, prepool_1_14_1=PASS with 0 violations, eta_haz_val=1.7500 +- 1.3591). Lead-1 pooled AUROC reaches h_combined=0.5744 +- 0.0122 (h_fliplock=0.5207, h_amnesia=0.5270, h_octant_split=0.5550; S1=0.5353, S2=0.5858, S3=0.5691, S4=0.5191; Blind8 h_combined=0.5813). Hazard variance scaling consistently improves calibration (hazard_ece_delta=-0.0095 +- 0.0074, hazard_nll_delta=-0.0042 +- 0.0033, Blind8 ece_delta=-0.0160), while staying modest (<0.60 AUROC). POST_POOL_AUDIT=VERIFIED_CLEAN. public_beat_claim=false. is_general_model=false.

Key numbers: readonly_logits_max_diff=0.0, pooled_h_fliplock_auroc=0.520727, pooled_h_amnesia_auroc=0.527033, pooled_h_octant_split_auroc=0.554986, pooled_h_combined_auroc=0.574354, s2_h_combined_auroc=0.585833, s3_h_combined_auroc=0.569067, hazard_ece_delta=-0.009496, hazard_nll_delta=-0.004161, blind8_h_combined_auroc=0.581345, blind8_hazard_ece_delta=-0.015967, repeat_gap=0.0, max_recompute_err=0.0, gates_passed=False, public_beat_claim=False, is_general_model=False.

| Arm | Verdict | Note |
|---|---|---|
| 1.14:1-HazardMonitor (T4+F0 Read-Only) | PARTIAL | pooled h_combined AUROC=0.5744 (Blind8 0.5813), ece_delta=-0.0095, nll_delta=-0.0042, readonly_diff=0.0 |

Code: `python/imm_v1_14_native/hazard_1_14_1.py` 1-173 `run_hazard_monitor_1_14_1` (cursor/v1.14-native-core-and-hazard).

Links: branch `cursor/v1.14-native-core-and-hazard`. store `docs/v1.14-native-verdict.md`, `docs/v1.14-native-numbers.json`, `docs/v1.14-hazard-and-native-core-atlas.md`, `VERIFY_V1_14.md`, `public/data/verify_v1_14_1_prepool.json`, `public/data/verify_v1_14_2_postpool.json`.

#### Stage 1.14:2-Cabinet-Filters — O(1) streaming filters F0..F6 on locked T4 (Sherman-Morrison, voting & lag)

**PARTIAL**. Verify: VERIFIED_CLEAN. Version: `1.14:2`.

Strict O(1) cabinet filter knockout F0..F6 on locked T4 (U0) across 10 seeds 51-60 + 51_repeat + blind seed 8 (1,708 B/entity invariant at T=1, 12, 48; Sherman-Morrison SPD min_eigval >= 0.2538, max_asymmetry=0.0, core_repeat_gap=0.0, max_recompute_err=0.0). F1+F2 shows super-additive s1_post_flip_gain synergy (F1=-0.0027, F2=+0.0021 -> F5=+0.0104, F6=+0.0124) and F6 (N9) wins pooled val (0.3119 vs F0 0.3029; s2_swap_shift_gain=+0.0024). However, no filter beats F0 on held test (F5=0.3224 p=0.5566 NS; F6=0.3141 p=0.3750 NS) and octant_wall_collision_rate stays 0.9646..0.9680. POST_POOL_AUDIT=VERIFIED_CLEAN. public_beat_claim=false. is_general_model=false.

Key numbers: f_best_pool_val=F6, f0_test_composite=0.320599, f2_test_composite=0.321904, f5_test_composite=0.322434, f6_test_composite=0.314121, f6_val_composite=0.311859, f6_p_vs_f0=0.375, f1_s1_post_flip_gain=-0.002673, f2_s1_post_flip_gain=0.002055, f5_s1_post_flip_gain=0.010357, f6_s1_post_flip_gain=0.012379, f6_s2_swap_shift_gain=0.002361, f6_octant_wall_collision_rate=0.967979, repeat_gap=0.0, max_recompute_err=0.0, gates_passed=False, public_beat_claim=False, is_general_model=False.

| Arm | Verdict | Note |
|---|---|---|
| U0+F0 | PASS | val=0.3029, test=0.3206 (+0.0000, p=1.0000), post_flip_gain=+0.0000, wall_coll=0.9646 |
| U0+F1 | PARTIAL | val=0.3022, test=0.3204 (-0.0002, p=0.3750), post_flip_gain=-0.0027, wall_coll=0.9642 |
| U0+F2 | PARTIAL | val=0.3050, test=0.3219 (+0.0013, p=0.6250), post_flip_gain=+0.0021, wall_coll=0.9662 |
| U0+F3 | PARTIAL | val=0.2977, test=0.3209 (+0.0003, p=1.0000), post_flip_gain=+0.0046, wall_coll=0.9642 |
| U0+F4 | PARTIAL | val=0.2999, test=0.3137 (-0.0069, p=0.2324), post_flip_gain=-0.0057, wall_coll=0.9670 |
| U0+F5 | PARTIAL | val=0.3054, test=0.3224 (+0.0018, p=0.5566), post_flip_gain=+0.0104, wall_coll=0.9661 |
| U0+F6 | PARTIAL | val=0.3119, test=0.3141 (-0.0065, p=0.3750), post_flip_gain=+0.0124, wall_coll=0.9680 |

Code: `python/imm_v1_14_native/filters_1_14_2.py` 1-792 `CabinetStateO1 / F0..F6` (cursor/v1.14-native-core-and-hazard).

Links: branch `cursor/v1.14-native-core-and-hazard`. store `docs/v1.14-native-verdict.md`, `docs/v1.14-native-numbers.json`, `docs/v1.14-hazard-and-native-core-atlas.md`, `VERIFY_V1_14.md`, `public/data/verify_v1_14_1_prepool.json`, `public/data/verify_v1_14_2_postpool.json`.

#### Stage 1.14:3-Native-Trunks — U0..U5 x {F0, F_best} native trunks & KEEP_U0_F0 promotion gate

**PARTIAL**. Verify: VERIFIED_CLEAN. Version: `1.14:3`.

12-cell native trunk knockout U0..U5 x {F0, F_best=F6} + rivals/0p floors on RTX 5070 (87,888-88,024 non-emb parity, 1,708 B/entity strict O(1), peak_vram=2967.23 MiB, repeat_gap=0.0, max_recompute_err=0.0). U1 (Meta-Cluster Codebook) posts top raw held composite (U1+F0=0.3273, s2_irrev_cluster_entropy=0.922, p=0.7695 NS), while val-selected U3+F6 (0.3364) fails strict Do-No-Harm held-test promotion -> KEEP_U0_F0 (U3+F6=0.3228 vs U0+F0=0.3206, diff=+0.0022, p=1.0000, min_slice=-0.009375 on S4, Blind8 0.2952 vs 0.3053). U2 ticket_retention_norm=1.860, U4/U5 inverse_action_acc=0.1372/0.1393, and U0+F0 continues beating 1.11-GatedDeltaNet-Fair (0.2251, p=0.00195), CausalTF (0.1818, p=0.00195), ActionMarginal (0.2032, p=0.00195), and Majority (0.1263, p=0.00195). POST_POOL_AUDIT=VERIFIED_CLEAN. public_beat_claim=false. is_general_model=false.

Key numbers: decision=KEEP_U0_F0, u0_f0_test_composite=0.320599, u1_f0_test_composite=0.327337, u1_fbest_test_composite=0.327166, u2_f0_test_composite=0.304266, u3_fbest_val_composite=0.33644, u3_fbest_test_composite=0.322795, u3_fbest_diff_vs_u0_f0=0.002196, u3_fbest_p_vs_u0_f0=1.0, u4_fbest_test_composite=0.32149, u5_fbest_test_composite=0.311868, u4_inv_action_acc=0.137192, u5_inv_action_acc=0.139343, gdn_fair_test_composite=0.225055, ctf_fair_test_composite=0.18179, blind8_u0_f0=0.305262, blind8_u3_fbest=0.29518, repeat_gap=0.0, max_recompute_err=0.0, gates_passed=False, public_beat_claim=False, is_general_model=False.

| Arm | Verdict | Note |
|---|---|---|
| U0+F0 (Incumbent T4+N7) | PASS | 87,988 non-emb; val=0.3029, test=0.3206, Blind8=0.3053; beats rivals/0p p=0.00195 |
| U1+F0 / U1+F6 (Meta-Cluster Codebook) | PARTIAL | test=0.3273/0.3272 (p=0.7695 NS), cluster_entropy=0.922 |
| U2+F0 / U2+F6 (Ticket Register) | FAIL | test=0.3043/0.3148, ticket_norm=1.860, ECE=0.0920/0.0760 |
| U3+F6 (1st-Order + Horizon, Val Winner) | PARTIAL | val=0.3364, test=0.3228 (+0.0022, p=1.0000 NS), Blind8=0.2952 -> KEEP_U0_F0 |
| U4+F6 / U5+F6 (Inverse-Detail / Unified) | PARTIAL | U4=0.3215, U5=0.3119; inv_acc=0.1372/0.1393 |
| 1.11-GatedDeltaNet-Fair / CausalTF-RoPE-Fair | FAIL | GDN=0.2251, CausalTF=0.1818 (lose to U0+F0 p=0.00195) |

Code: `python/imm_v1_14_native/trunks_1_14_3.py` 1-685 `U1..U5 / parallel_affine_scan` (cursor/v1.14-native-core-and-hazard); `python/imm_v1_14_native/runner_1_14.py` 1-450 `run_core_1_14` (cursor/v1.14-native-core-and-hazard).

Links: branch `cursor/v1.14-native-core-and-hazard`. store `docs/v1.14-native-verdict.md`, `docs/v1.14-native-numbers.json`, `docs/v1.14-hazard-and-native-core-atlas.md`, `VERIFY_V1_14.md`, `public/data/verify_v1_14_1_prepool.json`, `public/data/verify_v1_14_2_postpool.json`.

#### Stage 1.14:4-Active-S5 — active EIG scientist-mode intervention sandbox (S5, budgets B=1..6)

**PARTIAL**. Verify: VERIFIED_CLEAN. Version: `1.14:4`.

Active Scientist-Mode S5 on RTX 3060 across 10 pooled seeds 51-60 + 51_repeat + blind seed 8 (s5_repeat_gap=0.0, s5_future_peek_max=0.0, s5_scramble_gap=0.0, session2_torch_equal_all=True). At B=3 probes, 1.14-IMM-ActiveEIG reaches 0.2923 +- 0.0303 (curve B=1..6: 0.2849 -> 0.2882 -> 0.2923 -> 0.2958 -> 0.2978), matching PassiveRandom@B=6 (0.2901, diff=+0.0022, p=0.6719) at half probe budget, decisively beating CausalTF-EntropyExplore@B=3 (0.1707, diff=+0.1216, p=0.00195) and GatedDeltaNet-EntropyExplore@B=3 (0.1940, diff=+0.0983, p=0.00195), while trending +0.0129 over PassiveRandom@B=3 (0.2794, p=0.08398 NS; Blind8 0.3008 vs 0.2865, Passive@B6=0.3451) and trailing 0p-ActionMarginal@B=6 (0.3105). POST_POOL_AUDIT=VERIFIED_CLEAN. public_beat_claim=false. is_general_model=false.

Key numbers: active_eig_b1_acc=0.284896, active_eig_b2_acc=0.288151, active_eig_b3_acc=0.292318, active_eig_b4_acc=0.295833, active_eig_b6_acc=0.297786, passive_random_b3_acc=0.279427, passive_random_b6_acc=0.290104, causaltf_b3_acc=0.170703, gdn_b3_acc=0.19401, action_marginal_b3_acc=0.263411, action_marginal_b6_acc=0.310547, majority_b3_acc=0.154036, eig_b3_vs_random_b3_diff=0.012891, eig_b3_vs_random_b3_p=0.083984375, eig_b3_vs_causaltf_b3_p=0.001953125, eig_b3_vs_gdn_b3_p=0.001953125, blind8_eig_b3=0.300781, blind8_random_b3=0.286458, s5_repeat_gap=0.0, max_recompute_err=0.0, gates_passed=False, public_beat_claim=False, is_general_model=False.

| Arm | Verdict | Note |
|---|---|---|
| 0p-Majority | SURVIVE | B=1..6 constant 0.1540 |
| 0p-ActionMarginal | PASS | B=3: 0.2634, B=6: 0.3105 |
| 1.14-CausalTF-EntropyExplore | FAIL | B=3: 0.1707 (loses -0.1216 to ActiveEIG p=0.00195) |
| 1.14-GatedDeltaNet-EntropyExplore | FAIL | B=3: 0.1940 (loses -0.0983 to ActiveEIG p=0.00195) |
| 1.14-IMM-PassiveRandom | PARTIAL | B=3: 0.2794, B=6: 0.2901 |
| 1.14-IMM-ActiveEIG | PARTIAL | B=3: 0.2923 (matches Random@B6 p=0.6719, +0.0129 vs Random@B3 p=0.0840 NS, Blind8=0.3008) |

Code: `python/imm_v1_14_native/active_s5.py` 1-1176 `run_s5_sandbox` (cursor/v1.14-native-core-and-hazard).

Links: branch `cursor/v1.14-native-core-and-hazard`. store `docs/v1.14-native-verdict.md`, `docs/v1.14-native-numbers.json`, `docs/v1.14-hazard-and-native-core-atlas.md`, `VERIFY_V1_14.md`, `public/data/verify_v1_14_1_prepool.json`, `public/data/verify_v1_14_2_postpool.json`.

#### Stage 1.15:1-Bayes-Ceiling — zero-retrain exact causal Bayes-oracle ceiling & headroom scoreboard (S1..S5)

**VERIFIED**. Verify: VERIFIED_CLEAN. Version: `1.15:1`.

Zero-retrain exact causal Bayes-oracle ceiling across all 10 canonical slices (S1..S4 + S5 B=1..6) on 10 pooled seeds 51-60 + 51_repeat + blind seed 8 (gate_hash 208674205b11..., dominance_passed_all=True, repeat_gap=0.0, max_recompute_err=0.0, prepool_1_15_1=PASS with 0 violations). Bayes_Unbounded dominates every slice (p=0.001953 vs T4+N7): S4_query=87.92% (T4+N7 13.65%, rem headroom 74.27 pp, captured 3.91%), S5@B=3=99.79% (100.00% at B=4/6 vs T4+N7 31.58%, rem 68.22 pp), S2_swap_shift=96.50% (rem 66.63 pp), S2_irrev=96.91% (rem 64.64 pp), S3_ctx=99.87% (rem 57.99 pp), S2_abelian=97.84% (U1+F0 66.88%, T4+N7 62.20%), S1_all=46.42% (Bayes_8Drawer 46.24%, T4+N7 31.53%, rem 14.89 pp). Analytical S4 noisy-step bound predicts 13.52% vs actual T4+N7 13.65%. POST_POOL_AUDIT=VERIFIED_CLEAN. public_beat_claim=false. is_general_model=false.

Key numbers: dominance_passed_all=True, s4_bayes_unb_pct=87.9167, s4_t4_n7_pct=13.6458, s4_rem_headroom_pp=74.2708, s4_predicted_bound_pct=13.5224, s5_b3_bayes_unb_pct=99.7917, s5_b3_t4_n7_pct=31.5755, s5_b3_u1_f0_pct=32.8906, s3_ctx_bayes_unb_pct=99.8698, s2_abelian_u1_f0_pct=66.8838, s1_all_bayes_unb_pct=46.4227, repeat_gap=0.0, max_recompute_err=0.0, gates_passed=True, public_beat_claim=False, is_general_model=False.

| Arm | Verdict | Note |
|---|---|---|
| Bayes-Unbounded (Exact Causal Oracle) | PASS | S1=46.42%, S2_ab=97.84%, S3_ctx=99.87%, S4=87.92%, S5@B3=99.79% (100% @B=4,6) |
| T4+N7 (Locked 1.12/1.14 Champion) | VERIFIED | Beats GDN on 9/10 slices (p<=0.0195), trails Bayes on all 10 (p=0.00195); S4_query=13.65% vs 13.52% bound |
| U1+F0 (Meta-Cluster) | VERIFIED | S2_abelian=66.88%, S3_hop8=59.90%, S5@B3=32.89% |

Code: `python/imm_v1_15_diagnostics/ceiling_1_15_1.py` 1-650 `causal_bayes_s1..s5 / build_headroom_scoreboard` (cursor/v1.15-ceiling-and-long-horizon).

Links: branch `cursor/v1.15-ceiling-and-long-horizon`. store `docs/v1.15-diagnostics-verdict.md`, `docs/v1.15-diagnostics-numbers.json`, `docs/v1.15-bayes-ceiling-and-long-horizon-atlas.md`, `VERIFY_V1_15.md`, `public/data/verify_v1_15_1_prepool.json`, `public/data/verify_v1_15_2_postpool.json`.

#### Stage 1.15:2-Long-Horizon-Hump — T=32..2048 stream, H=4..32 hops, & L_silent=1..24 rollout audit

**PARTIAL**. Verify: VERIFIED_CLEAN. Version: `1.15:2`.

Zero-retrain scaling audit across continuous stream T=32..2048, wiped-context transitive hops H=4..32, and silent rollout depth L_silent=1..24 (RTX 5070, 10 seeds 51-60 + 51_repeat + blind seed 8). 2A (T=32..2048): T4+N7 preserves exact O(1) 22,374 B/stream invariance across T=1..2048 & H=32 (byte_diff=0), nan_inf_count=0, min_eig_lambda=0.3000, flat ms_per_step (45.70->46.77 ms), and beats GatedDeltaNet/CausalTF/ActionMarginal at every horizon (p=0.001953), yet displays an interior hump peaking at T=512 (overall 44.72%, final_qtr 44.98%) -> T=2048 (overall 43.44%, final_qtr 42.30%, Blind8 41.51% vs Bayes-Oracle 76.61%). 2B (H=4..32): T4+N7 holds flat core/ctx accuracy (H=4: 50.89%/44.43% -> H=32: 51.15%/41.51%) vs Bayes 88.23%/100.00%. 2C (L_silent=1..24): catastrophic silent rollout drop from L_silent=1 (T4+N7 48.12%, U1+F0 52.81%) to L_silent=2 (18.91%/19.38%) and L_silent=4..24 (12.50%..12.19%) vs Bayes-Oracle 89.06%. POST_POOL_AUDIT=VERIFIED_CLEAN. public_beat_claim=false. is_general_model=false.

Key numbers: o1_state_bytes=22374, t2048_nan_inf_count=0, t2048_min_eig_lambda=0.3, t2048_cond_lambda_max_worst=659.36, t32_t4_overall_pct=40.7812, t512_t4_overall_pct=44.7192, t2048_t4_overall_pct=43.4414, t2048_t4_final_qtr_pct=42.299, t2048_bayes_overall_pct=76.6087, h32_t4_core_pct=51.1458, h32_t4_ctx_pct=41.5104, lsilent_1_t4_pct=48.125, lsilent_2_t4_pct=18.9062, lsilent_24_t4_pct=12.1875, lsilent_24_bayes_pct=89.0625, repeat_gap=0.0, max_recompute_err=0.0, gates_passed=False, public_beat_claim=False, is_general_model=False.

| Arm | Verdict | Note |
|---|---|---|
| T4+N7 (2A Stream T=32..2048) | PARTIAL | 22,374 B O(1), 0 NaN; T=32 40.78% -> T=512 44.72% -> T=2048 43.44% (beats GDN/CTF p=0.00195) |
| T4+N7 (2B Wiped Hops H=4..32) | PARTIAL | H=32 core 51.15% / ctx 41.51% (beats GDN/CTF p<=0.00391) |
| T4+N7 / U1+F0 (2C Silent L=1..24) | FAIL | L=1 48.12%/52.81% collapses at L=2 (18.91%/19.38%) -> L=24 (12.19%/12.50%) |

Code: `python/imm_v1_15_diagnostics/horizon_1_15_2.py` 1-650 `run_long_horizon_audit_1_15_2` (cursor/v1.15-ceiling-and-long-horizon).

Links: branch `cursor/v1.15-ceiling-and-long-horizon`. store `docs/v1.15-diagnostics-verdict.md`, `docs/v1.15-diagnostics-numbers.json`, `docs/v1.15-bayes-ceiling-and-long-horizon-atlas.md`, `VERIFY_V1_15.md`, `public/data/verify_v1_15_1_prepool.json`, `public/data/verify_v1_15_2_postpool.json`.

#### Stage 1.15:3-DeadZone-Action-XRay — dt=0..11 interior contraction, wall collision & action blindness

**VERIFIED**. Verify: VERIFIED_CLEAN. Version: `1.15:3`.

Mechanistic localization of S4 dead-zone collapse & S2 action blindness on locked T4+N7 across 10 pooled seeds 51-60 + 51_repeat + blind seed 8. Across silent steps dt=0..11, state_norm contracts exponentially (2.748 -> 0.598 at dt=2 -> 0.079 at dt=9 -> 0.088 at dt=11) despite near-constant mean_rho (0.0318..0.0364), driving eff_rank from 18.82 (peak 23.31) down to 7.74, octant_wall_collision_rate 99.8%->100.0% (8D readout 85.9%->94.6%), s0_retention_acc 62.29%->11.98%, and st_linear_probe/readout 52.08%/53.85% -> 9.87%/12.09%. Post-hoc sphere renormalization rescues eff_rank (S4: 16.69->22.74, p=0.001953; S2: 18.63->22.71, p=0.001953) and lifts S2_acc (41.19%->41.88%, p=0.03906), yet fails to restore S4 (13.65%->11.98%, p=0.15039 NS). On S2 action blindness, linear probes decode action a_t at 100.00% from u_t and 100.00% from dv_t (82.04% Kronecker) vs Bayes marginal P(a|s_t,s_{t+1})=33.10%. POST_POOL_AUDIT=VERIFIED_CLEAN. public_beat_claim=false. is_general_model=false.

Key numbers: dt0_state_norm=2.747827, dt9_state_norm=0.078575, dt11_eff_rank=7.741084, dt0_s0_retention_pct=62.2917, dt11_st_readout_pct=12.0931, s4_sphere_renorm_acc_pct=11.9792, s4_sphere_renorm_p=0.150390625, s2_sphere_renorm_acc_pct=41.8811, s2_sphere_renorm_p=0.0390625, probe_u_to_action_pct=100.0, probe_linear_dv_action_pct=100.0, probe_kronecker_vv_pct=82.0401, bayes_marginal_action_pct=33.1044, repeat_gap=0.0, max_recompute_err=0.0, gates_passed=True, public_beat_claim=False, is_general_model=False.

| Arm | Verdict | Note |
|---|---|---|
| S4 Silent Trajectory (dt=0..11) | VERIFIED | norm 2.748->0.079, eff_rank 18.82->7.74, s0_ret 62.29%->14.10% |
| Sphere Renorm vs Raw | VERIFIED | eff_rank +6.05 p=0.00195; S2 acc 41.19%->41.88% p=0.03906; S4 NS p=0.15039 |
| S2 Action Probes | VERIFIED | u_t=100.00%, dv_t=100.00%, Kronecker=82.04% vs Bayes marginal 33.10% |

Code: `python/imm_v1_15_diagnostics/deadzone_1_15_3.py` 1-550 `run_deadzone_and_action_xray_1_15_3` (cursor/v1.15-ceiling-and-long-horizon).

Links: branch `cursor/v1.15-ceiling-and-long-horizon`. store `docs/v1.15-diagnostics-verdict.md`, `docs/v1.15-diagnostics-numbers.json`, `docs/v1.15-bayes-ceiling-and-long-horizon-atlas.md`, `VERIFY_V1_15.md`, `public/data/verify_v1_15_1_prepool.json`, `public/data/verify_v1_15_2_postpool.json`.

#### Stage 1.16:1-Endomorphic-Riccati-Core — 7-arm G0..G6 knockout & KEEP_G0_CONTROL promotion gate

**PARTIAL**. Verify: VERIFIED_CLEAN. Version: `1.16:1`.

7-arm ~88k active non-emb knockout (G0..G6) on 10 pooled seeds 51-60 + 51_repeat + blind seed 8 (gate_hash abf167705a48..., repeat_gap_core=0.0, max_recompute_err=0.0, 393 leaves, prepool_1_16_1=PASS 0 violations, 73/73 baseline SHA-256 unchanged). Val-selected G*=G3 (Val=0.3404 vs G0=0.3029) hits Held-Test=0.3137 vs G0=0.3206 (diff=-0.0069, Wilcoxon p=0.921875, +6/-4; 4-slice min_slice_diff=-0.0198 at S4_query; 10-slice min=-0.0807 at S3_hop8; Blind seed=8 diff=+0.0095) -> KEEP_G0_CONTROL (retains T4+N7 as canonical symbolic champion). G4 (+mid_xattn) reaches #1 Held-Test=0.3340 (#2 Val=0.3269, +0.0134 vs G0 p=0.2324 NS) with 0 unsolved-cabinet leak across 840 checks. POST_POOL_AUDIT=VERIFIED_CLEAN. public_beat_claim=false. is_general_model=false.

Key numbers: g_star_val=G3, g_test_argmax=G4, g0_test_composite=0.320599, g3_val_composite=0.340433, g3_test_composite=0.313742, g4_val_composite=0.326918, g4_test_composite=0.334031, gstar_minus_g0_test=-0.006857, wilcoxon_p=0.921875, min_slice_diff_4slice=-0.019792, min_slice_diff_10slice=-0.080729, blind_seed8_diff=0.009509, unsolved_leak_max=0.0, repeat_gap_core=0.0, max_recompute_err=0.0, gates_passed=False, public_beat_claim=False, is_general_model=False.

| Arm | Verdict | Note |
|---|---|---|
| G0 (Incumbent T4+N7 Control) | PASS | Val=0.3029, Test=0.3206 -> KEEP_G0_CONTROL |
| G1 (+Endomorphic Sphere) | FAIL | Val=0.2766, Test=0.2674 |
| G2 (+M=8 Meta-Modes) | PARTIAL | Val=0.3070, Test=0.3091 |
| G3 (+Riccati q, Val-Selected G*) | PARTIAL | Val=0.3404, Test=0.3137 (-0.0069, p=0.921875, min4=-0.0198) |
| G4 (+Mid-Trunk X-Attn, Test Argmax) | PARTIAL | Val=0.3269, Test=0.3340 (+0.0134 vs G0 p=0.2324 NS, 0 leak) |
| G5 (Endo + Modes + Riccati) | PARTIAL | Val=0.3186, Test=0.3011 |
| G6 (Endo + Modes + Riccati + Mid-XAttn) | PARTIAL | Val=0.3117, Test=0.2992 |

Code: `python/imm_v1_16_core/models_1_16.py` 1-1036 `EndomorphicRiccatiTrunkModel / train_arm_1_16` (cursor/v1.16-endomorphic-riccati-core); `python/imm_v1_16_core/runner_1_16_1_2.py` 1-410 `run_seed_1_16_core` (cursor/v1.16-endomorphic-riccati-core).

Links: branch `cursor/v1.16-endomorphic-riccati-core`. store `docs/v1.16-core-verdict.md`, `docs/v1.16-core-numbers.json`, `docs/v1.16-endomorphic-and-riccati-atlas.md`, `VERIFY_V1_16.md`, `public/data/verify_v1_16_1_prepool.json`, `public/data/verify_v1_16_2_postpool.json`.

#### Stage 1.16:2-Endomorphic-Closure — S4 dt=0..11 sphere norm / E_obs closure & L_silent=1..24 rollout

**PARTIAL**. Verify: VERIFIED_CLEAN. Version: `1.16:2`.

Endomorphic coordinate closure & silent rollout audit across 10 pooled seeds 51-60 + 51_repeat (repeat_gap_core=0.0, max_recompute_err=0.0). On S4 dt=0..11, G1 enforces exact sqrt(32)=5.6569 norm across dt=0..11 (G1/G5/G6 mode norm err <=1.050e-6) and orthogonal E_obs subspace closure (mean eobs_subspace_closure_residual <=2.45e-7; pre-pool worst-case <3.6e-6: G1=3.51e-06, G5=3.27e-06, G6=3.48e-06), while non-endomorphic G0/G3 collapse state_norm 2.748/2.800 -> 0.088/0.077 with eobs residual 0.339..0.537. Yet L_silent=1..24 rollout proves norm closure alone does not solve S4: L_silent=1 (43.44% G0, 48.91% G4, 27.19% G1) still collapses at L_silent=2 (19.84%..22.97%) and L_silent=24 (9.53%..14.22% vs Bayes-Oracle 88.44%). POST_POOL_AUDIT=VERIFIED_CLEAN. public_beat_claim=false. is_general_model=false.

Key numbers: g1_state_norm_dt0_11=5.656854, g1_eobs_orth_closure_max=3.508e-06, g5_eobs_orth_closure_max=3.269e-06, g6_eobs_orth_closure_max=3.476e-06, g0_dt0_state_norm=2.747827, g0_dt11_state_norm=0.088036, lsilent_1_g4_pct=48.9062, lsilent_1_g1_pct=27.1875, lsilent_24_g0_pct=9.5312, lsilent_24_g1_pct=14.2188, lsilent_24_bayes_pct=88.4375, gates_passed=False, public_beat_claim=False, is_general_model=False.

| Arm | Verdict | Note |
|---|---|---|
| G1 / G5 / G6 (Endomorphic & E_obs Closure dt=0..11) | VERIFIED | G1 norm=5.6569 across dt=0..11; eobs_orth_closure_max <3.6e-6 |
| G0 / G2 / G3 / G4 (Non-Endomorphic Norm Decay) | FAIL | G0 norm 2.748->0.088, G3 2.800->0.077, eobs_res 0.337..0.551 |
| G0..G6 (Silent Rollout L_silent=2..24) | FAIL | L=2 collapses to 14.84-22.97%, L=24 9.53-14.22% vs Bayes 88.44% |

Code: `python/imm_v1_16_core/cabinets_1_16.py` 1-935 `CabinetStateO1_116 / run_o1_cabinet_1_16` (cursor/v1.16-endomorphic-riccati-core); `python/imm_v1_16_core/runner_1_16_1_2.py` 160-212 `_compute_s4_silent_trajectory_1_16` (cursor/v1.16-endomorphic-riccati-core).

Links: branch `cursor/v1.16-endomorphic-riccati-core`. store `docs/v1.16-core-verdict.md`, `docs/v1.16-core-numbers.json`, `docs/v1.16-endomorphic-and-riccati-atlas.md`, `VERIFY_V1_16.md`, `public/data/verify_v1_16_1_prepool.json`, `public/data/verify_v1_16_2_postpool.json`.

#### Stage 1.16:3-GuessWho-S5-Modes — active probing B=1..6 & discrete M=8 mode entropy reduction

**PARTIAL**. Verify: VERIFIED_CLEAN. Version: `1.16:3`.

Guess Who? S5 active scientist-mode across B=1,2,3,4,6 on RTX 3060 (10 seeds 51-60 + 51_ext_repeat + blind seed 8; repeat_gap_ext=0.0, max_recompute_err=0.0). Discrete M=8 meta-mode posterior entropy drops monotonically across probes B=0..6 (test: G2 2.0794->1.5671, G5 2.0794->1.6230, G6 2.0794->1.5733). At B=3, ActiveEIG reaches G0=0.3039, G2=0.2908, G3=0.2966, G4=0.2948, beating CausalTF (0.1707) & GDN (0.1940), yet ActiveEIG gives no consistent lift over PassiveRandom (G2 +1.42 pp p=0.0996 NS; G0 +0.92 pp p=0.3594 NS; G4 -1.95 pp p=0.0137), 0p-ActionMarginal@B=6 (0.3105) beats G1/G3/G5/G6@B=6, and Bayes-Oracle hits 0.9979@B=3 (1.0000@B=4,6). POST_POOL_AUDIT=VERIFIED_CLEAN. public_beat_claim=false. is_general_model=false.

Key numbers: g0_s5_b3_eig=0.303906, g3_s5_b3_eig=0.296615, g4_s5_b3_eig=0.294792, g4_s5_b3_passive=0.314323, g4_eig_minus_passive_b3_p=0.013671875, g2_eig_minus_passive_b3_pp=1.4193, g2_mode_entropy_b0=2.0794, g2_mode_entropy_b6=1.5671, g6_mode_entropy_b6=1.5733, action_marginal_b6=0.310547, bayes_oracle_b3=0.997917, repeat_gap_ext=0.0, gates_passed=False, public_beat_claim=False, is_general_model=False.

| Arm | Verdict | Note |
|---|---|---|
| G2 / G5 / G6 (Mode Entropy B=0..6) | VERIFIED | Test entropy drops 2.0794 -> 1.5671/1.6230/1.5733 |
| G0..G6 ActiveEIG vs PassiveRandom (S5@B=3) | PARTIAL | Beats GDN/CTF (0.1940/0.1707); ActiveEIG vs Random NS on G0/G2/G3/G5/G6 and -1.95 pp on G4 (p=0.0137) |
| 0p-ActionMarginal (S5 B=1..6) | PASS | B=3: 0.2634, B=6: 0.3105 |

Code: `python/imm_v1_16_core/eval_s5_and_2048.py` 175-628 `_eval_stage_1_16_3_s5` (cursor/v1.16-endomorphic-riccati-core).

Links: branch `cursor/v1.16-endomorphic-riccati-core`. store `docs/v1.16-core-verdict.md`, `docs/v1.16-core-numbers.json`, `docs/v1.16-endomorphic-and-riccati-atlas.md`, `VERIFY_V1_16.md`, `public/data/verify_v1_16_1_prepool.json`, `public/data/verify_v1_16_2_postpool.json`.

#### Stage 1.16:4-Riccati-Long-Horizon — learned Riccati q, T=32..2048 equilibrium & H=4..32 hops

**PARTIAL**. Verify: VERIFIED_CLEAN. Version: `1.16:4`.

Long-horizon scaling audit (2A T=32..2048, 2B H=4..32) on RTX 3060 (10 seeds 51-60 + 51_ext_repeat + blind seed 8; O(1)=31,449 B byte_diff=0, 0 NaN/Inf, repeat_gap_ext=0.0, max_recompute_err=0.0). Learned Riccati q_riccati=softplus(theta_q) converges with 0 clamps (G3=0.1816+-0.0024, G5=0.1899, G6=0.1938), slashing T=2048 mean cond(Lambda_e) from 91.43 (G0) / 110.85 (G4) down to 10.02 (G3) / 21.04 (G6) and flipping T=2048 - T=512 final-quarter slope positive (G3=+0.412 pp, 3/10 neg, overall 47.58% / fq 48.19%; G6=+0.675 pp, 4/10 neg) vs G0 (-1.351 pp, 7/10 neg) & G4 (-2.227 pp, 8/10 neg). On 2B H=32, G0..G6 beat GDN/CTF yet trail Bayes-Oracle (86.93% / 100.00%). POST_POOL_AUDIT=VERIFIED_CLEAN. public_beat_claim=false. is_general_model=false.

Key numbers: o1_state_bytes=31449, riccati_clamps=0, g3_q_riccati_mean=0.181607, g5_q_riccati_mean=0.189908, g6_q_riccati_mean=0.193786, g3_t2048_cond_mean=10.0165, g0_t2048_cond_mean=91.4273, g3_t2048_overall_pct=47.5753, g3_t2048_fq_pct=48.1885, g3_slope_pp=0.4118, g6_slope_pp=0.6746, g0_slope_pp=-1.3509, g4_slope_pp=-2.2266, h32_g3_ctx_pct=50.2083, h32_bayes_ctx_pct=100.0, repeat_gap_ext=0.0, gates_passed=False, public_beat_claim=False, is_general_model=False.

| Arm | Verdict | Note |
|---|---|---|
| G3 / G6 (2A T=32..2048 Riccati Equilibrium) | PASS | G3 +0.412 pp (T2048=47.58%, cond=10.02), G6 +0.675 pp (cond=21.04), 0 clamps |
| G0 / G1 / G2 / G4 / G5 (2A T=2048-T=512 Slope) | PARTIAL | G0 -1.351 pp, G4 -2.227 pp, G1 -0.904 pp, G5 -0.403 pp, G2 -0.299 pp |
| G0..G6 (2B Wiped Hops H=4..32) | PARTIAL | Beats GDN/CTF across H=4..32; H=32 G0 55.00%/43.44%, G3 49.32%/50.21% vs Bayes 86.93%/100.00% |

Code: `python/imm_v1_16_core/eval_s5_and_2048.py` 629-931 `_eval_stage_1_16_4_long_horizon` (cursor/v1.16-endomorphic-riccati-core).

Links: branch `cursor/v1.16-endomorphic-riccati-core`. store `docs/v1.16-core-verdict.md`, `docs/v1.16-core-numbers.json`, `docs/v1.16-endomorphic-and-riccati-atlas.md`, `VERIFY_V1_16.md`, `public/data/verify_v1_16_1_prepool.json`, `public/data/verify_v1_16_2_postpool.json`.

#### Stage 1.17:1-Zero-Scaffold-Core — 6-arm H0..H5 knockout & KEEP_H0_CONTROL promotion gate

**PARTIAL**. Verify: VERIFIED_CLEAN. Version: `1.17:1`.

6-arm ~88k active non-emb zero-scaffold knockout (H0..H5) on 10 pooled seeds 51-60 + 51_repeat + blind seed 8 (gate_hash 632361b4cfb6..., repeat_gap_core=0.0, max_recompute_err=0.0, 4333 leaves, prepool_1_17_1=PASS 0 violations 11/11 laws, Law 3 AST 0 scaffolds, 94/94 baseline SHA-256 unchanged, O(1)=20,057 B byte_diff=0). Val-selected H*=H5 (Val=0.3430 vs H0=0.3029) hits Held-Test=0.3378 vs H0=0.3207 (diff=+0.0171, Wilcoxon p=0.193359, +7/-3; 4-slice & 10-slice min_slice_diff=-0.0125 at S4_query; Blind seed=8 diff=+0.0173) -> KEEP_H0_CONTROL (retains T4+N7). Scaffold-free H3 (0.3374), H4 (0.3378 Test argmax), and H5 (0.3378, 25.92% pooled Bayes-Oracle headroom) exceed v1.16 G4 (0.3340) without masks/clamps/detaches yet remain NS vs H0. POST_POOL_AUDIT=VERIFIED_CLEAN. public_beat_claim=false. is_general_model=false.

Key numbers: h_star_val=H5, h_test_argmax=H4, h0_test_composite=0.320715, h2_test_composite=0.321695, h3_test_composite=0.33745, h4_test_composite=0.337787, h5_val_composite=0.342988, h5_test_composite=0.337785, hstar_minus_h0_test=0.01707, wilcoxon_p=0.193359375, min_slice_diff_4slice=-0.0125, min_slice_diff_10slice=-0.0125, blind_seed8_diff=0.017296, h5_pooled_headroom_pct=25.9224, o1_state_bytes=20057, law3_ast_violations=0, repeat_gap_core=0.0, max_recompute_err=0.0, gates_passed=False, public_beat_claim=False, is_general_model=False.

| Arm | Verdict | Note |
|---|---|---|
| H0 (Incumbent T4+N7 Control) | PASS | Val=0.3029, Test=0.3207 -> KEEP_H0_CONTROL; legacy CI min_eig_eff=-0.9204 |
| H1 (+Congruent SPD CI) | PARTIAL | Val=0.3040, Test=0.3189; min_eig_eff=0.3000 |
| H2 (+U1 Sinks + Unmasked Mid-XAttn) | PARTIAL | Val=0.3290, Test=0.3217; gamma_attn=0.1647, 0 masks |
| H3 (H2 + Static Vector Riccati Q) | PARTIAL | Val=0.3355, Test=0.3374; min_eig_eff=0.2981, 0 clamps |
| H4 (H1 + Multi-Step Rollout Loss) | PARTIAL | Val=0.3270, Test=0.3378 (Test argmax) |
| H5 (Full Combo, Val-Selected H*) | PARTIAL | Val=0.3430, Test=0.3378 (+0.0171 vs H0, p=0.1934, min4=-0.0125) |

Code: `python/imm_v1_17_core/models_1_17.py` 143-928 `ZeroScaffoldTrunkModel / train_arm_1_17` (cursor/v1.17-scaffold-free-and-cuda); `python/imm_v1_17_core/runner_1_17.py` 256-686 `run_seed_1_17_core` (cursor/v1.17-scaffold-free-and-cuda).

Links: branch `cursor/v1.17-scaffold-free-and-cuda`. store `docs/v1.17-core-verdict.md`, `docs/v1.17-core-numbers.json`, `docs/v1.17-zero-scaffold-and-cuda-atlas.md`, `VERIFY_V1_17.md`, `public/data/verify_v1_17_1_prepool.json`, `public/data/verify_v1_17_2_postpool.json`.

#### Stage 1.17:2-SPD-Riccati-Horizon — Congruent SPD CI, 8D vector Riccati Q, L_silent=1..24, T=32..2048 & H=4..32

**PARTIAL**. Verify: VERIFIED_CLEAN. Version: `1.17:2`.

Congruent SPD CI, 8D vector Riccati Q=diag(q_i^2), L_silent=1..24 rollout, 2A (T=32..2048), and 2B (H=4..32) audits across 10 pooled seeds 51-60 + 51_repeat (O(1)=20,057 B byte_diff=0, 0 NaN/Inf, repeat_gap_core=0.0, max_recompute_err=0.0). Congruent SPD CI eliminates H0's indefinite CI eigenvalues (H0 min_eig_lam_eff=-0.9204 on S1..S4, -0.7071 on 2B H=32) vs H1..H5 >=0.2981 everywhere. 8D vector Riccati q_vec=softplus(theta_q) converges with 0 clamps (torus 0.0434-0.0442 vs root 0.0483-0.0502), slashing T=2048 cond(Lambda) from 91.97 (H0) / 111.01 (H4) to 28.15 (H3) / 31.62 (H5) and flipping T=2048-T=512 final-quarter slope positive (H3 +1.137 pp 3/10 neg, T2048=48.84%/49.97%; H5 +0.612 pp 3/10 neg, T2048=50.03%/50.84%) vs H0/H1 (-1.935 pp 9/10 neg) & H4 (-1.701 pp 8/10 neg). On 2B H=32, H3 (54.01%/51.25% ctx) and H5 (53.12%/51.72% ctx) beat GDN (24.97%) & CausalTF (15.10%) yet trail Bayes-Oracle (94.11%/100.00% ctx). On L_silent=1..24, H5 lifts L=1 to 54.84% (+10.00 pp vs H0 44.84%) yet all neural arms collapse by L=2 (20.62-23.91%) and L=24 (12.03-14.06% vs Bayes 88.75%). POST_POOL_AUDIT=VERIFIED_CLEAN. public_beat_claim=false. is_general_model=false.

Key numbers: o1_state_bytes=20057, h0_min_eig_lam_eff_s1_s4=-0.920432, h0_min_eig_lam_eff_2b_h32=-0.707124, h1_h5_min_eig_lam_eff_floor=0.298087, h3_t2048_cond_mean=28.1523, h5_t2048_cond_mean=31.6197, h0_t2048_cond_mean=91.9659, h3_t2048_overall_pct=48.8365, h3_t2048_fq_pct=49.9683, h5_t2048_overall_pct=50.0332, h5_t2048_fq_pct=50.8431, h3_slope_pp=1.1369, h5_slope_pp=0.612, h0_slope_pp=-1.9352, h4_slope_pp=-1.7008, lsilent_1_h5_pct=54.8438, lsilent_24_h5_pct=13.4375, lsilent_24_bayes_pct=88.75, h32_h5_ctx_pct=51.7188, h32_bayes_ctx_pct=100.0, repeat_gap_core=0.0, gates_passed=False, public_beat_claim=False, is_general_model=False.

| Arm | Verdict | Note |
|---|---|---|
| Congruent SPD CI (H1..H5 vs H0) | PASS | min_eig_lam_eff >=0.2981 across S1..S4/2A/2B vs H0 -0.9204/-0.7071 |
| H3 / H5 (2A T=32..2048 Vector Riccati) | PASS | H3 +1.137 pp (T2048=48.84%, cond=28.15), H5 +0.612 pp (T2048=50.03%, cond=31.62), 0 clamps |
| H0 / H1 / H4 (2A T=2048-T=512 Slope) | PARTIAL | H0/H1 -1.935 pp (9/10 neg), H4 -1.701 pp (8/10 neg) |
| H0..H5 (Silent Rollout L_silent=2..24) | FAIL | L=1 44.84-54.84%, L=2 20.62-23.91%, L=24 12.03-14.06% vs Bayes 88.75% |
| H0..H5 (2B Wiped Hops H=4..32) | PARTIAL | Beats GDN/CTF; H=32 H3 56.77%/51.25%, H5 54.53%/51.72% vs Bayes 88.23%/100.00% |

Code: `python/imm_v1_17_core/cabinets_1_17.py` 194-617 `CabinetStateO1_117 / run_o1_cabinet_1_17` (cursor/v1.17-scaffold-free-and-cuda); `python/imm_v1_17_core/runner_1_17.py` 440-660 `run_seed_1_17_core (1.17:2 2C/2A/2B)` (cursor/v1.17-scaffold-free-and-cuda).

Links: branch `cursor/v1.17-scaffold-free-and-cuda`. store `docs/v1.17-core-verdict.md`, `docs/v1.17-core-numbers.json`, `docs/v1.17-zero-scaffold-and-cuda-atlas.md`, `VERIFY_V1_17.md`, `public/data/verify_v1_17_1_prepool.json`, `public/data/verify_v1_17_2_postpool.json`.

#### Stage 1.17:3-Persistent-CUDA-Kernel — Warp-group-per-stream strict FP32 CUDA parity & RTX 3060 speed

**VERIFIED**. Verify: VERIFIED_CLEAN. Version: `1.17:3`.

Persistent warp-group-per-stream CUDA C++ kernel (NVRTC libnvrtc.so.13 CUBIN + CUDA Driver API via torch.utils.cpp_extension.load_inline, strict IEEE FP32 allow_tf32=False, no --use_fast_math, algebraic Schur-chain fusion, <28 KB static smem, 1 launch for t=0..T-1, O(1)=20,057 B byte_diff=0) audited across 10 seeds 51-60 + 51_repeat + blind seed 8 + smoke 209 on RTX 3060 (repeat_gap_cuda_deterministic=0.0, 0 NaN/Inf). All parity gates pass: 10-seed max_mean_logit_diff=6.967e-05 (<=1e-4), worst per-seed acc_diff=-2.428e-04 (>=-1e-3; seed_58 H1 S1 1 tie-break, all 9 non-zero tie-breaks across 10 seeds + blind_8 logged), chol8 & monoid unit tests <=7.868e-06. On 2A_T2048 (RTX 3060), H1_cuda=231.69+-4.95 ms (367.18x vs eager, 10.95x vs GDN 2526.95 ms, 1.24x of CausalTF 187.61 ms) and H5_cuda=275.56+-6.92 ms (274.53x vs eager, 9.20x vs GDN, 1.47x of CausalTF). POST_POOL_AUDIT=VERIFIED_CLEAN. public_beat_claim=false. is_general_model=false.

Key numbers: o1_state_bytes=20057, max_mean_logit_diff=6.96708e-05, worst_seed_acc_diff=-0.0002427774, nan_inf_count_total=0, chol8_inv_max_diff=7.868e-06, h5_v_max_diff=1.788e-06, h1_cuda_s1_s4_ms=48.557, h5_cuda_s1_s4_ms=54.397, h1_cuda_2a_t512_ms=60.001, h5_cuda_2a_t512_ms=70.648, h1_cuda_2a_t2048_ms=231.693, h5_cuda_2a_t2048_ms=275.557, ctf_2a_t2048_ms=187.614, gdn_2a_t2048_ms=2526.952, h1_speedup_vs_eager_t2048=367.18, h5_speedup_vs_eager_t2048=274.53, h1_speedup_vs_gdn_t2048=10.95, h5_speedup_vs_gdn_t2048=9.2, h1_ratio_vs_ctf_t2048=1.236, h5_ratio_vs_ctf_t2048=1.469, repeat_gap_cuda_deterministic=0.0, gates_passed=True, public_beat_claim=False, is_general_model=False.

| Arm | Verdict | Note |
|---|---|---|
| H1_cuda (RTX 3060 Persistent Kernel) | VERIFIED | T2048=231.69+-4.95 ms (367.18x vs eager, 10.95x vs GDN, 1.24x CTF); max mean_logit_diff=6.967e-05 |
| H5_cuda (RTX 3060 Persistent Kernel) | VERIFIED | T2048=275.56+-6.92 ms (274.53x vs eager, 9.20x vs GDN, 1.47x CTF); max mean_logit_diff=6.258e-05 |
| Monoid & Chol8 Unit Parity | VERIFIED | chol8_inv=7.868e-06, H1_j=4.053e-06, H5_j=3.815e-06; 0 NaN/Inf; repeat_gap_det=0.0 |

Code: `python/imm_kernels/persistent_cabinet_cuda.py` 54-2968 `persistent_cabinet_kernel / run_o1_cabinet_cuda` (cursor/v1.17-scaffold-free-and-cuda); `python/imm_v1_17_core/bench_cuda_1_17_3.py` 140-440 `run_cuda_bench_seed_1_17` (cursor/v1.17-scaffold-free-and-cuda).

Links: branch `cursor/v1.17-scaffold-free-and-cuda`. store `docs/v1.17-core-verdict.md`, `docs/v1.17-core-numbers.json`, `docs/v1.17-zero-scaffold-and-cuda-atlas.md`, `VERIFY_V1_17.md`, `public/data/verify_v1_17_1_prepool.json`, `public/data/verify_v1_17_2_postpool.json`.

#### Stage 1.18:1-Bilinear-And-Uncollapsed — 5-arm I0..I4 knockout & KEEP_H0_CONTROL promotion gate

**PARTIAL**. Verify: VERIFIED_CLEAN. Version: `1.18:1`.

5-arm ~88k active non-emb zero-scaffold knockout (I0..I4) on 10 pooled seeds 51-60 + 51_repeat + blind seed 8 (gate_hash 9080d449503a..., repeat_gap_core=0.0, max_recompute_err=0.0, 6315 leaves, prepool_1_18_1=PASS 0 violations 11/11 laws, Law 3 AST 0 scaffolds, 104/104 baseline SHA-256 unchanged, O(1)=26,201 B byte_diff=0). Val-selected I*=I1 (Val=0.3430 vs I0=0.3029) hits Held-Test=0.3378 vs I0=0.3207 (diff=+0.0171, Wilcoxon p=0.193359, +7/-3; 4-slice & 10-slice min_slice_diff=-0.0125 at S4_query; Blind seed=8 diff=+0.0173) -> KEEP_H0_CONTROL (retains T4+N7). Bilinear I3 (Test argmax=0.3388, +0.0181 vs I0 p=0.2754 +8/-2, +0.0010 vs I1 p=1.0 +4/-6, 27.89% pooled Bayes-Oracle headroom) lifts S2_swap_shift to 0.3331 (+3.38 pp vs I0 / +2.85 pp vs I1) and S3_hop8 to 0.6826 (+10.18 pp vs I0 / +5.49 pp vs I1), while uncollapsed I2 (0.2989) and I4 (0.2941) trail. POST_POOL_AUDIT=VERIFIED_CLEAN. public_beat_claim=false. is_general_model=false.

Key numbers: i_star_val=I1, i_test_argmax=I3, i0_test_composite=0.320715, i1_val_composite=0.342988, i1_test_composite=0.337785, i2_test_composite=0.298937, i3_val_composite=0.341998, i3_test_composite=0.338792, i4_test_composite=0.294066, istar_minus_i0_test=0.01707, i3_minus_i0_test=0.018077, i3_minus_i1_test=0.001006, wilcoxon_p=0.193359375, i3_vs_i0_wilcoxon_p=0.275390625, min_slice_diff_4slice=-0.012499999999999997, min_slice_diff_10slice=-0.012499999999999997, i3_s2_swap_shift=0.333148, i3_s3_hop8=0.682552, blind_seed8_diff=0.017296, i1_pooled_headroom_pct=25.9224, i3_pooled_headroom_pct=27.8907, o1_state_bytes=26201, law3_ast_violations=0, repeat_gap_core=0.0, max_recompute_err=0.0, gates_passed=False, public_beat_claim=False, is_general_model=False.

| Arm | Verdict | Note |
|---|---|---|
| I0 (Incumbent T4+N7 Control) | PASS | Val=0.3029, Test=0.3207 -> KEEP_H0_CONTROL; legacy CI min_eig_eff=-0.9204 |
| I1 (v1.17 H5 Ref, Val-Selected I*) | PARTIAL | Val=0.3430, Test=0.3378 (+0.0171 vs I0, p=0.1934, min4=-0.0125) |
| I2 (I1 + Uncollapsed Octants) | PARTIAL | Val=0.2973, Test=0.2989; min_eig_eff=0.2998 |
| I3 (I1 + Bilinear Coupling, Test Argmax) | PARTIAL | Val=0.3420, Test=0.3388 (+0.0181 vs I0, S2_swap=0.3331, S3_hop8=0.6826; +0.0010 vs I1, p=1.0) |
| I4 (I1 + Uncollapsed + Bilinear) | PARTIAL | Val=0.3080, Test=0.2941; min_eig_eff=0.2996 |

Code: `python/imm_v1_18_core/models_1_18.py` 182-1288 `ZeroScaffoldTrunkModel118 / train_arm_1_18` (cursor/v1.18-bilinear-and-silent-rollout); `python/imm_v1_18_core/runner_1_18.py` 404-867 `run_seed_1_18_core` (cursor/v1.18-bilinear-and-silent-rollout).

Links: branch `cursor/v1.18-bilinear-and-silent-rollout`. store `docs/v1.18-core-verdict.md`, `docs/v1.18-core-numbers.json`, `docs/v1.18-bilinear-and-silent-rollout-atlas.md`, `VERIFY_V1_18.md`, `public/data/verify_v1_18_1_prepool.json`, `public/data/verify_v1_18_2_postpool.json`.

#### Stage 1.18:2-Silent-Rollout-And-Horizon — S4 norm preservation, L_silent=1..24, 2A (T=32..2048) & 2B (H=4..32)

**PARTIAL**. Verify: VERIFIED_CLEAN. Version: `1.18:2`.

Silent rollout (dt=0..11 & L_silent=1..24), 2A (T=32..2048), and 2B (H=4..32) audits across 10 pooled seeds 51-60 + 51_repeat + blind seed 8 (O(1)=26,201 B byte_diff=0, 0 NaN/Inf, repeat_gap_core=0.0, max_recompute_err=0.0). Uncollapsed spherical RMS transport in I2/I4 preserves S4 silent per-octant norm across dt=0..11 (I2 4.0074->4.0019, I4 4.0327->4.0361; seed 209 4.0473->4.0378 / 4.0126->4.0111) vs exponential collapse in I0/I1/I3 (2.7477->0.0880 / 3.0394->0.1206 / 3.1973->0.1207), yet does not prevent semantic collapse at L_silent>=2 (L=1: I3 55.78%, I1 54.22%, I2 32.50%, I4 38.75%; L=2: 15.31-26.72%; L=24: 9.53-13.12% vs Bayes-Oracle 87.19%). On 2A (T=32..2048), I3 leads at T=2048 (51.47% overall / 51.64% fq, +0.466 pp, 1/10 neg, cond=19.27), while I2 (+2.323 pp, cond=18.89) and I4 (+2.218 pp, cond=16.54) show the steepest positive T=512->T=2048 slopes vs I0 (-3.831 pp, 10/10 neg, cond=91.58). Congruent SPD CI holds min_eig_lam_eff>=0.2984 across all splits vs I0 (-0.9204 / -1.2327). On 2B H=32, I3 (54.40% all, 58.91%/49.90%) and I1 (53.78% all, 53.80%/53.75%) beat GDN (26.17%) & CTF (15.55%) yet trail Bayes-Oracle (93.41%). POST_POOL_AUDIT=VERIFIED_CLEAN. public_beat_claim=false. is_general_model=false.

Key numbers: o1_state_bytes=26201, i0_min_eig_lam_eff_s1_s4=-0.920432, i0_min_eig_lam_eff_2b_h32=-1.232696, i1_i4_min_eig_lam_eff_floor=0.298351, i2_dt0_per_oct_norm=4.0074, i2_dt11_per_oct_norm=4.0019, i4_dt0_per_oct_norm=4.0327, i4_dt11_per_oct_norm=4.0361, i0_dt0_per_oct_norm=2.7477, i0_dt11_per_oct_norm=0.088, i1_dt0_per_oct_norm=3.0394, i1_dt11_per_oct_norm=0.1206, i3_t2048_overall_pct=51.4742, i3_t2048_fq_pct=51.6382, i1_t2048_overall_pct=49.9776, i3_t2048_cond_mean=19.2671, i4_t2048_cond_mean=16.5407, i0_t2048_cond_mean=91.5838, i0_slope_pp=-3.8306, i1_slope_pp=0.0553, i2_slope_pp=2.3234, i3_slope_pp=0.4663, i4_slope_pp=2.2184, lsilent_1_i3_pct=55.7813, lsilent_24_i1_pct=12.9688, lsilent_24_bayes_pct=87.1875, h32_i3_all_pct=54.401, h32_i1_ctx_pct=53.75, h32_bayes_all_pct=93.4115, repeat_gap_core=0.0, gates_passed=False, public_beat_claim=False, is_general_model=False.

| Arm | Verdict | Note |
|---|---|---|
| Silent Norm Preservation (I2 / I4 vs I0 / I1 / I3) | PASS | S4 dt=0..11 per-octant norm preserved [4.01->4.00 / 4.03->4.04] vs collapse [2.75->0.09 / 3.04->0.12] |
| I1..I4 (2A T=32..2048 & Slope) | PASS | I3 T2048=51.47%/51.64% (+0.466 pp), I2 +2.323 pp, I4 +2.218 pp, I1 +0.055 pp vs I0 -3.831 pp (10/10 neg) |
| I0..I4 (Silent Rollout L_silent=2..24) | FAIL | L=1 32.50-55.78%, L=2 15.31-26.72%, L=24 9.53-13.12% vs Bayes 87.19% |
| I0..I4 (2B Wiped Hops H=4..32) | PARTIAL | Beats GDN/CTF; H=32 I3 54.40% (58.91%/49.90%) & I1 53.78% (53.80%/53.75%) vs Bayes 93.41% |
| Congruent SPD CI (I1..I4 vs I0) | PASS | min_eig_lam_eff >=0.2984 across S1..S4/2A/2B vs I0 -0.9204/-1.2327 |

Code: `python/imm_v1_18_core/cabinets_1_18.py` 42-784 `CabinetStateO1_118 / run_o1_cabinet_1_18` (cursor/v1.18-bilinear-and-silent-rollout); `python/imm_v1_18_core/runner_1_18.py` 646-867 `run_seed_1_18_core (1.18:2 L_silent/2A/2B)` (cursor/v1.18-bilinear-and-silent-rollout).

Links: branch `cursor/v1.18-bilinear-and-silent-rollout`. store `docs/v1.18-core-verdict.md`, `docs/v1.18-core-numbers.json`, `docs/v1.18-bilinear-and-silent-rollout-atlas.md`, `VERIFY_V1_18.md`, `public/data/verify_v1_18_1_prepool.json`, `public/data/verify_v1_18_2_postpool.json`.

#### Stage 1.18:3-Persistent-CUDA-T4096 — Strict FP32 CUDA parity (I1 & I4) & T=4096 RTX 3060 crossover

**VERIFIED**. Verify: VERIFIED_CLEAN. Version: `1.18:3`.

Persistent warp-group-per-stream CUDA C++ kernel extended to I1 & I4 (uncollapsed RMS transport + bilinear coupling, NVRTC libnvrtc.so.13 CUBIN + CUDA Driver API, strict IEEE FP32 allow_tf32=False, no --use_fast_math, chunked cuBLAS encode, 1 launch for t=0..T-1, O(1)=26,201 B byte_diff=0) audited across 10 seeds 51-60 + 51_repeat + blind seed 8 + smoke 209 on RTX 3060 (repeat_gap_cuda_deterministic=0.0, builder_cuda_repeat_gap=0.0, 0 NaN/Inf). All parity gates pass with zero accuracy drop: 10-seed max_mean_logit_diff=8.537e-05 (<=1e-4), worst per-seed acc_diff=+0.000e+00 (11 tie-breaks across 12 pool + 1 smoke logged), chol8 & monoid unit tests <=1.025e-05. At 2A_T4096 (RTX 3060), I1_cuda crosses over CausalTF-RoPE-Fair in BOTH speed and VRAM: I1_cuda=574.16+-10.19 ms (0.91x of CausalTF 629.68+-11.31 ms, 6.82x faster than GDN 3904.48 ms, 270.83x vs eager) at 1977.14 MiB (0.318x / 3.14x less VRAM than CausalTF 6217.46 MiB); I4_cuda=748.56+-16.18 ms (1.19x CTF, 5.24x vs GDN, 283.91x vs eager) at 1897.16 MiB (0.305x / 3.28x less VRAM than CTF). POST_POOL_AUDIT=VERIFIED_CLEAN. public_beat_claim=false. is_general_model=false.

Key numbers: o1_state_bytes=26201, max_mean_logit_diff=8.537e-05, worst_seed_acc_diff=0.0, tie_break_rows=11, nan_inf_count_total=0, chol8_inv_max_diff=7.868e-06, i1_j_max_diff=6.676e-06, i4_j_max_diff=1.0252e-05, i1_cuda_s1_s4_ms=56.315, i4_cuda_s1_s4_ms=68.57, i1_cuda_2a_t512_ms=75.071, i4_cuda_2a_t512_ms=96.101, i1_cuda_2a_t2048_ms=289.946, i4_cuda_2a_t2048_ms=377.929, i1_cuda_2a_t4096_ms=574.162, i4_cuda_2a_t4096_ms=748.564, ctf_2a_t4096_ms=629.681, gdn_2a_t4096_ms=3904.479, i1_cuda_t4096_vram_mib=1977.14, i4_cuda_t4096_vram_mib=1897.16, ctf_t4096_vram_mib=6217.46, gdn_t4096_vram_mib=1201.96, i1_ratio_vs_ctf_t4096=0.9121, i1_vram_ratio_vs_ctf_t4096=0.318, i1_speedup_vs_gdn_t4096=6.816, i4_ratio_vs_ctf_t4096=1.189, i4_vram_ratio_vs_ctf_t4096=0.3051, repeat_gap_cuda_deterministic=0.0, gates_passed=True, public_beat_claim=False, is_general_model=False.

| Arm | Verdict | Note |
|---|---|---|
| I1_cuda (RTX 3060 Persistent Kernel, T=4096 Crossover) | VERIFIED | T4096=574.16+-10.19 ms (0.91x CTF 629.68 ms, 6.82x GDN, 270.83x eager), 1977.14 MiB (0.318x CTF 6217.46 MiB) |
| I4_cuda (RTX 3060 Persistent Kernel, Uncollapsed+Bilinear) | VERIFIED | T4096=748.56+-16.18 ms (1.19x CTF, 5.24x GDN, 283.91x eager), 1897.16 MiB (0.305x CTF); max mean_logit_diff=8.537e-05 |
| Monoid & Chol8 Unit Parity + Strict Zero Acc Drop | VERIFIED | chol8_inv=7.868e-06, I1_j=6.676e-06, I4_j=1.025e-05; worst seed acc_diff=+0.000e+00; 11 tie-breaks; repeat_gap_det=0.0 |

Code: `python/imm_kernels/persistent_cabinet_cuda.py` 54-3813 `persistent_cabinet_kernel / run_o1_cabinet_cuda` (cursor/v1.18-bilinear-and-silent-rollout); `python/imm_v1_18_core/bench_cuda_1_18_3.py` 180-475 `run_cuda_bench_seed_1_18` (cursor/v1.18-bilinear-and-silent-rollout).

Links: branch `cursor/v1.18-bilinear-and-silent-rollout`. store `docs/v1.18-core-verdict.md`, `docs/v1.18-core-numbers.json`, `docs/v1.18-bilinear-and-silent-rollout-atlas.md`, `VERIFY_V1_18.md`, `public/data/verify_v1_18_1_prepool.json`, `public/data/verify_v1_18_2_postpool.json`.
#### Stage 1.19:1-External-StateBench — Upstream StateBench (1x -> 4x -> 16x) zero-shot length extrapolation

**PARTIAL**. Verify: VERIFIED_CLEAN. Version: `1.19:1`.

External allenai/state-bench (8 configs: 4 integer-code-modular structured + 4 spreadsheet-cells-modular prose; 1840 train / 400 val / 400 test_1x / 400 test_4x / 400 test_16x; max BPE len 512->3952->14448; 0 overlaps) evaluated across N=6 seeds 51..56 + 51_repeat + blind seed 8 + smoke 209 (449/449 dataset SHA-256, 129/129 baseline SHA-256, prepool 10/10 PASS, repeat_gap_train=0.0, repeat_gap_eval_deterministic=0.0, max_recompute_err=0.0 across 3413 leaves, O(1)=25,896 B byte_diff=0, ~250k active non-emb with identical E_tok=131,072). At test_1x, CausalTF-RoPE-Fair (0.2287+-0.0331) leads neural arms and beats IMM-ZeroScaffold (0.1888+-0.0237, p=0.03125), while 0p-LastMention hits 0.2725 and 0p-Majority 0.2475. At test_4x: GatedDeltaNet-Fair 0.1967, IMM-Control 0.1954, IMM-ZeroScaffold 0.1933 (p=0.84375 vs IMM-Control), CausalTF 0.1792, 0p-Majority 0.2150, 0p-LastMention 0.1800. At test_16x: 0p-LastMention (0.2125) & 0p-Majority (0.2050) lead all neural ~250k arms (IMM-Control 0.1842 at 17.90 ms/q / 3298.0 MiB, IMM-ZeroScaffold 0.1771 at 19.97 ms/q / 3776.6 MiB, GatedDeltaNet-Fair 0.1754 at 57.73 ms/q, CausalTF-RoPE-Fair 0.1687 at 9.30 ms/q bs=1). Blind seed=8 16x: IMM-ZeroScaffold 0.2050, IMM-Control 0.1950, CausalTF 0.2000, GDN 0.1775. POST_POOL_AUDIT=VERIFIED_CLEAN. public_beat_claim=false. is_general_model=false.

Key numbers: sb_1x_0p_majority=0.2475, sb_1x_0p_lastmention=0.2725, sb_1x_causaltf=0.22875, sb_1x_gdn=0.19875, sb_1x_imm_ctrl=0.212917, sb_1x_imm_zs=0.18875, sb_4x_0p_majority=0.215, sb_4x_0p_lastmention=0.18, sb_4x_causaltf=0.179167, sb_4x_gdn=0.196667, sb_4x_imm_ctrl=0.195417, sb_4x_imm_zs=0.193333, sb_16x_0p_majority=0.205, sb_16x_0p_lastmention=0.2125, sb_16x_causaltf=0.16875, sb_16x_gdn=0.175417, sb_16x_imm_ctrl=0.184167, sb_16x_imm_zs=0.177083, sb_16x_imm_zs_structured=0.190833, sb_16x_imm_zs_prose=0.163333, sb_16x_imm_ctrl_ms_q=17.8981, sb_16x_imm_zs_ms_q=19.9698, sb_16x_gdn_ms_q=57.7318, sb_16x_ctf_ms_q=9.2951, sb_16x_imm_zs_vram_mib=3776.62, o1_state_bytes=25896, wilcoxon_p_1x_zs_vs_ctf=0.03125, wilcoxon_p_16x_zs_vs_ctrl=0.9375, wilcoxon_p_16x_zs_vs_lastmention=0.03125, repeat_gap_train=0.0, repeat_gap_eval_deterministic=0.0, max_recompute_err=0.0, public_beat_claim=False, is_general_model=False.

| Arm | Verdict | Note |
|---|---|---|
| 0p-Majority | PARTIAL | 1x=0.2475, 4x=0.2150, 16x=0.2050 |
| 0p-LastMention | PASS | 1x=0.2725, 4x=0.1800, 16x=0.2125 (beats neural at 16x, p=0.03125) |
| CausalTF-RoPE-Fair | PARTIAL | 1x=0.2287 (beats IMM-ZS p=0.03125), 4x=0.1792, 16x=0.1687 (9.30 ms/q bs=1) |
| GatedDeltaNet-Fair | PARTIAL | 1x=0.1988, 4x=0.1967, 16x=0.1754 (57.73 ms/q) |
| IMM-Control | PARTIAL | 1x=0.2129, 4x=0.1954, 16x=0.1842 (17.90 ms/q, O(1)=25896 B) |
| IMM-ZeroScaffold | PARTIAL | 1x=0.1888, 4x=0.1933, 16x=0.1771 (struct 0.1908 / prose 0.1633, 19.97 ms/q, O(1)=25896 B) |

Code: `python/imm_v1_19_ext/datasets_1_19.py` 102-645 `verify_dataset_integrity / load_v1_19_datasets` (cursor/v1.19-external-statebench-babilong); `python/imm_v1_19_ext/models_1_19.py` 364-1530 `IMMCabinetExt / IMMControlExt / IMMZeroScaffoldExt` (cursor/v1.19-external-statebench-babilong); `python/imm_v1_19_ext/eval_ext_cuda_1_19.py` 555-645 `eval_imm_statebench_cuda / _summarize_sb_metrics_ext` (cursor/v1.19-external-statebench-babilong).

Links: branch `cursor/v1.19-external-statebench-babilong`. store `docs/v1.19-ext-verdict.md`, `docs/v1.19-ext-numbers.json`, `docs/v1.19-external-statebench-and-babilong-atlas.md`, `VERIFY_V1_19.md`, `public/data/verify_v1_19_1_prepool.json`, `public/data/verify_v1_19_2_postpool.json`, `public/data/v1_19_ext/dataset_manifest_sha256.json`.

#### Stage 1.19:2-External-BABILong-CUDA — Upstream BABILong (0k -> 32k, qa1/qa2/qa3) & persistent FP32 CUDA parity

**PARTIAL**. Verify: VERIFIED_CLEAN. Version: `1.19:2`.

External RMT-team/babilong (qa1/qa2/qa3; 4500 train / 600 val / 300 per split 0k..32k; max BPE len 512->84696; 0 overlaps) and persistent IEEE FP32 CUDA kernel parity on RTX 3060 across N=6 seeds 51..56 + 51_repeat + blind seed 8 + smoke 209. At 0k: GatedDeltaNet-Fair 0.3506, CausalTF-RoPE-Fair 0.3450, IMM-ZeroScaffold 0.3167, IMM-Control 0.3017, 0p-LastMention 0.3467. At 4k: IMM-ZeroScaffold wins all neural rivals at 0.2039+-0.0129 (qa1=0.1950, qa2=0.1967, qa3=0.2200), beating IMM-Control (0.1544, p=0.03125, +6/-0), GDN (0.1700, p=0.06250, +5/-1), and CausalTF (0.1856, p=0.31250), while trailing 0p-LastMention (0.3067, p=0.03125). By 16k/32k, all ~250k neural models decay to near-chance floor (32k: IMM-Control 0.1717, CausalTF 0.1706, IMM-ZeroScaffold 0.1678, GDN 0.1500 vs 0p-LastMention 0.2533). On 32k RTX 3060 throughput, IMM-Control runs at 51.07 ms/q (3175.9 MiB, bs=128) and IMM-ZeroScaffold at 63.08 ms/q (3667.9 MiB, bs=128) — 8.89x-10.98x faster than GDN (560.76 ms/q, 2605.7 MiB, bs=16). Strict IEEE FP32 CUDA parity across 8 eval + smoke: max_mean_logit_diff=2.072e-05, max_logit_diff=2.575e-04, min_acc_diff=+0.000000e+00, future_peek_max=0.0, o1_state_bytes=25896 (diff=0), min_eig_lam_eff_zs=0.299826, nan_inf=0. POST_POOL_AUDIT=VERIFIED_CLEAN. public_beat_claim=false. is_general_model=false.

Key numbers: bb_0k_0p_lastmention=0.346667, bb_0k_causaltf=0.345, bb_0k_gdn=0.350556, bb_0k_imm_ctrl=0.301667, bb_0k_imm_zs=0.316667, bb_1k_imm_zs=0.205556, bb_4k_0p_lastmention=0.306667, bb_4k_causaltf=0.185556, bb_4k_gdn=0.17, bb_4k_imm_ctrl=0.154444, bb_4k_imm_zs=0.203889, bb_16k_imm_zs=0.179444, bb_32k_0p_lastmention=0.253333, bb_32k_causaltf=0.170556, bb_32k_gdn=0.15, bb_32k_imm_ctrl=0.171667, bb_32k_imm_zs=0.167778, bb_32k_imm_ctrl_ms_q=51.0742, bb_32k_imm_zs_ms_q=63.0839, bb_32k_ctf_ms_q=59.364, bb_32k_gdn_ms_q=560.7632, bb_32k_imm_ctrl_vram_mib=3175.87, bb_32k_imm_zs_vram_mib=3667.89, bb_32k_gdn_vram_mib=2605.66, bb_32k_ctf_vram_mib=183.79, wilcoxon_p_4k_zs_vs_ctrl=0.03125, wilcoxon_p_4k_zs_vs_gdn=0.0625, wilcoxon_p_32k_zs_vs_ctrl=0.90625, max_mean_logit_diff=2.072392962872982e-05, max_logit_diff=0.0002575218677520752, min_acc_diff=0.0, min_eig_lam_eff_zs=0.29982614517211914, o1_state_bytes=25896, nan_inf_count_total=0, public_beat_claim=False, is_general_model=False.

| Arm | Verdict | Note |
|---|---|---|
| IMM-ZeroScaffold (BABILong 0k..32k) | PARTIAL | 0k=0.3167, 1k=0.2056, 4k=0.2039 (neural best, p=0.03125 vs Ctrl), 16k=0.1794, 32k=0.1678 (63.08 ms/q, 8.89x GDN) |
| IMM-Control (BABILong 0k..32k) | PARTIAL | 0k=0.3017, 4k=0.1544, 32k=0.1717 (51.07 ms/q, 10.98x GDN) |
| CausalTF-RoPE-Fair (BABILong 0k..32k) | PARTIAL | 0k=0.3450, 4k=0.1856, 32k=0.1706 (59.36 ms/q bs=1) |
| GatedDeltaNet-Fair (BABILong 0k..32k) | PARTIAL | 0k=0.3506, 4k=0.1700, 32k=0.1500 (560.76 ms/q bs=16) |
| 0p-LastMention (BABILong 0k..32k) | PASS | 0k=0.3467, 4k=0.3067, 32k=0.2533 (beats neural 1k..32k, p=0.03125) |
| Persistent IEEE FP32 CUDA Parity (RTX 3060) | VERIFIED | max_mean_logit_diff=2.072e-05, min_acc_diff=+0.000000e+00, future_peek=0.0, O(1)=25896 B (diff=0), min_eig_zs=0.299826 |

Code: `python/imm_kernels/persistent_cabinet_cuda.py` 54-3813 `persistent_cabinet_kernel / run_o1_cabinet_cuda` (cursor/v1.19-external-statebench-babilong); `python/imm_v1_19_ext/eval_ext_cuda_1_19.py` 473-1156 `run_ext_cabinet_cuda / run_seed_1_19_eval_cuda` (cursor/v1.19-external-statebench-babilong); `python/imm_v1_19_ext/pool_jobs.py` 189-523 `run_pool / aggregate_and_judge` (cursor/v1.19-external-statebench-babilong).

Links: branch `cursor/v1.19-external-statebench-babilong`. store `docs/v1.19-ext-verdict.md`, `docs/v1.19-ext-numbers.json`, `docs/v1.19-external-statebench-and-babilong-atlas.md`, `VERIFY_V1_19.md`, `public/data/verify_v1_19_1_prepool.json`, `public/data/verify_v1_19_2_postpool.json`, `public/data/v1_19_ext/dataset_manifest_sha256.json`.
#### Stage 1.20:1-Backward-CUDA-Autograd — Segment-checkpointed IEEE FP32 forward+backward CUDA C++ autograd.Function

**VERIFIED**. Verify: VERIFIED_CLEAN. Version: `1.20:1`.

Segment-checkpointed strict IEEE FP32 forward+backward CUDA C++ torch.autograd.Function ops (PersistentCabinetAutograd + HybridKVRingAutograd via NVRTC CUBIN, allow_tf32=False, zero --use_fast_math, SRAM chunk rematerialization with analytic warp_chol8 / Riccati / Real-Schur Daleckii-Krein / 8-stage affine monoid / HybridKV reverse-mode, zero cross-block atomicAdd via per-stream [B,...] FP64 deterministic reduction) verified on RTX 5070. Raw op gradient parity (T=16,64,256): max_rel_grad_err<=3.451e-05 (I3_T256), BZS_T256=3.281e-05 (min_cos=0.999999999462), HybridKV_T256=3.683e-07 (min_cos=0.999999999999933). End-to-end model parity (86/95/103 tensors): max_rel_grad_err<=1.598e-04 (I3_T256<=2e-4 tol), IMM-BilinearZeroScaffold_T256=1.050e-05 (min_cos=0.999999999972). Deterministic loss.backward() repeat (B=8, T=128): raw_op_repeat_max_abs_diff=0.0, full_model_repeat_max_abs_diff=0.0 across 103 tensors. no_grad() ckpt_buf audit (B=16, T=4096): cabinet_C8_minus_C32_bytes=0, kv_C8_minus_C32_bytes=0. POST_POOL_AUDIT=VERIFIED_CLEAN. public_beat_claim=false. is_general_model=false.

Key numbers: raw_bzs_t16_max_rel_err=8.474e-07, raw_bzs_t64_max_rel_err=1.4715e-06, raw_bzs_t256_max_rel_err=3.28143e-05, raw_hybridkv_t256_max_rel_err=3.683e-07, e2e_bzs_t16_max_rel_err=4.2959e-06, e2e_bzs_t64_max_rel_err=4.88537e-05, e2e_bzs_t256_max_rel_err=1.05041e-05, e2e_i3_t256_max_rel_err=0.0001598156, raw_op_repeat_max_abs_diff=0.0, full_model_repeat_max_abs_diff=0.0, nograd_cabinet_c8_minus_c32_bytes=0, nograd_kv_c8_minus_c32_bytes=0, o1_state_bytes=12705, gates_passed=True, public_beat_claim=False, is_general_model=False.

| Arm | Verdict | Note |
|---|---|---|
| PersistentCabinetAutograd (Raw & E2E T=16,64,256) | VERIFIED | Raw BZS max_rel=3.281e-05 (cos>=0.999999999462); E2E BZS 103 tensors max_rel=4.885e-05 (T64) / 1.050e-05 (T256) |
| HybridKVRingAutograd (Raw T=16,64,256) | VERIFIED | max_rel=2.540e-07 (T16), 3.055e-07 (T64), 3.683e-07 (T256); min_cos=0.999999999999933 |
| Deterministic Backward & no_grad() Buffer Audit | VERIFIED | raw_op & full_model repeat_max_abs_diff=0.0 (103 tensors); no_grad ckpt_buf C8-C32=0 B |

Code: `python/imm_kernels/persistent_cabinet_autograd_cuda.py` 4486-4998 `PersistentCabinetAutograd / HybridKVRingAutograd` (cursor/v1.20-backward-cuda-and-grok); `python/verify_v1_20_1_prepool.py` 1-1400 `law2_ieee_fp32_backward_gradient_parity / law3_deterministic_backward_repeatability` (cursor/v1.20-backward-cuda-and-grok).

Links: branch `cursor/v1.20-backward-cuda-and-grok`. store `docs/v1.20-bwd-verdict.md`, `docs/v1.20-bwd-numbers.json`, `docs/v1.20-backward-cuda-and-external-grok-atlas.md`, `VERIFY_V1_20.md`, `public/data/verify_v1_20_1_prepool.json`, `public/data/verify_v1_20_2_postpool.json`, `public/data/v1_20_bwd/dataset_manifest_sha256.json`, `public/data/v1_20_bwd/distractor_manifest_sha256.json`, `public/data/v1_20_bwd/bench_bwd_1_20_2_rtx5070.json`, `public/data/v1_20_bwd/bench_bwd_1_20_2_rtx3060.json`.
#### Stage 1.20:2-Dual-GPU-Training-Throughput — RTX 5070/3060 step sweep, stride C=8/16/32 scaling & S1..S4 equivalence

**VERIFIED**. Verify: VERIFIED_CLEAN. Version: `1.20:2`.

Dual-GPU strict IEEE FP32 (allow_tf32=False) training benchmark sweep across T_blk in {64, 512, 2048, 4096}, checkpoint stride C in {8, 16, 32} scaling, and 100-step S1..S4 CUDA vs Eager training equivalence. On RTX 5070, IMM-BilinearZeroScaffold_cuda hits 35.630 ms (T64_B8, 67.79x vs eager), 172.372 ms (T512_B8, 150.87x vs eager, 16.83x vs GDN 2901.562 ms), 651.695 ms (T2048_B4, 179.88x vs eager, 10.23x vs GDN), and 1285.483 ms (T4096_B2, 192.14x vs eager 246996.023 ms, 12.75x vs GDN 16385.650 ms, 334.80 vs 2433.96 MiB, 0.09x vs CausalTF 121.532 ms). On RTX 3060, IMM-BilinearZeroScaffold_cuda hits 46.869 ms (T64_B8, 88.97x), 270.464 ms (T512_B8, 96.35x, 6.12x vs GDN), 1007.329 ms (T2048_B4, 104.35x, 9.68x vs GDN), and 1951.085 ms (T4096_B2, 123.55x vs eager 241063.394 ms, 10.59x vs GDN 20659.861 ms, 0.11x vs CausalTF 211.280 ms). Stride scaling (B=16, T=512) drops activation bytes monotonically (318,406,656 -> 312,573,952 -> 310,099,968 B) with fwd_max_diff=0.0 and bwd_min_cos>=0.999999989982. 100-step S1..S4 equivalence: param_cosine_sim=0.9999999960 (5070, 50.28x) / 0.9999999961 (3060, 34.31x), final_loss_abs_diff=2.890e-04 / 3.684e-03, max_acc_diff=0.010417. POST_POOL_AUDIT=VERIFIED_CLEAN. public_beat_claim=false. is_general_model=false.

Key numbers: rtx5070_t4096_bzs_cuda_step_ms=1285.483, rtx5070_t4096_bzs_speedup_vs_eager=192.14, rtx5070_t4096_bzs_speedup_vs_gdn=12.75, rtx5070_t4096_bzs_ratio_vs_ctf=0.09, rtx5070_t512_bzs_speedup_vs_gdn=16.83, rtx3060_t4096_bzs_cuda_step_ms=1951.085, rtx3060_t4096_bzs_speedup_vs_eager=123.55, rtx3060_t4096_bzs_speedup_vs_gdn=10.59, rtx3060_t4096_bzs_ratio_vs_ctf=0.11, stride_c8_act_bytes=318406656, stride_c16_act_bytes=312573952, stride_c32_act_bytes=310099968, rtx5070_s1_s4_train_speedup=50.28, rtx5070_s1_s4_param_cosine_sim=0.999999995962, rtx3060_s1_s4_train_speedup=34.31, rtx3060_s1_s4_param_cosine_sim=0.999999996087, gates_passed=True, public_beat_claim=False, is_general_model=False.

| Arm | Verdict | Note |
|---|---|---|
| IMM-BilinearZeroScaffold_cuda (RTX 5070 T64..T4096) | VERIFIED | T4096=1285.48 ms (192.14x vs eager, 12.75x vs GDN, 0.09x vs CausalTF), 334.80 MiB |
| IMM-BilinearZeroScaffold_cuda (RTX 3060 T64..T4096) | VERIFIED | T4096=1951.09 ms (123.55x vs eager, 10.59x vs GDN, 0.11x vs CausalTF), 334.80 MiB |
| Stride C=8/16/32 Scaling (B=16, T=512) | VERIFIED | act_bytes monotonic 318.41M -> 312.57M -> 310.10M; fwd_max_diff=0.0, bwd_min_cos>=0.999999989982 |
| S1..S4 100-Step CUDA vs Eager Equivalence | VERIFIED | 50.28x (5070) / 34.31x (3060) train speedup; param_cos=0.9999999960 / 0.9999999961; max_acc_diff=0.010417 |

Code: `python/imm_v1_20_bwd/bench_bwd_1_20_2.py` 136-433 `_bench_stride_scaling / _bench_s1_s4_training_equivalence / run_bench_1_20_2` (cursor/v1.20-backward-cuda-and-grok).

Links: branch `cursor/v1.20-backward-cuda-and-grok`. store `docs/v1.20-bwd-verdict.md`, `docs/v1.20-bwd-numbers.json`, `docs/v1.20-backward-cuda-and-external-grok-atlas.md`, `VERIFY_V1_20.md`, `public/data/verify_v1_20_1_prepool.json`, `public/data/verify_v1_20_2_postpool.json`, `public/data/v1_20_bwd/dataset_manifest_sha256.json`, `public/data/v1_20_bwd/distractor_manifest_sha256.json`, `public/data/v1_20_bwd/bench_bwd_1_20_2_rtx5070.json`, `public/data/v1_20_bwd/bench_bwd_1_20_2_rtx3060.json`.
#### Stage 1.20:3-Dedicated-60ep-External-Grok — Unthrottled 60-epoch StateBench (1x->16x) & distractor-aware BABILong (0k->32k)

**PARTIAL**. Verify: VERIFIED_CLEAN. Version: `1.20:3`.

Separate 60-epoch ~250k active non-emb models (E_tok=131,072, non_emb in [248,009..249,895], max_train_seq_len=512, 2,465/435 zero-overlap PG-19 distractors mixed at p=0.75 into BABILong) trained on RTX 5070 & evaluated in IEEE FP32 CUDA on RTX 3060 across N=6 seeds 51..56 + 51_repeat + blind seed 8 + smoke 209 (148/148 baseline SHA-256, 449/449 dataset SHA-256, 12/12 prepool PASS, repeat_gap_train=0.0, repeat_gap_eval_deterministic=0.0, max_recompute_err=0.0 across 3532 leaves, O(1)=12,705 B byte_diff=0). On StateBench: 1x 0p-LastMention 0.2725 beats neural arms (GDN 0.2054, CausalTF 0.2042, IMM-Control 0.2025, IMM-BilinearZeroScaffold 0.1963 p=0.03125 vs LastMention); 4x BZS leads neural at 0.2008 (vs Ctrl 0.1792 p=0.0625, GDN 0.1862, CTF 0.1829, 0p-LastMention 0.1800, 0p-Majority 0.2150); 16x BZS leads neural at 0.1921 (15.00 ms/q, 384.1 MiB) vs CTF 0.1775, GDN 0.1758, Ctrl 0.1742, trailing 0p-LastMention 0.2125 & 0p-Majority 0.2050. On BABILong vs v1.19, IMM-BilinearZeroScaffold gains +7.56/+13.83/+8.72 pp at 0k/1k/4k (0k=0.3922 neural best, 1k=0.3439, 4k=0.2911, 16k=0.2083, 32k=0.2056) with learned beta_t separation (+0.2296+-0.2013: fact 0.8626 vs distractor 0.6331), while GatedDeltaNet-Fair leads neural 1k..32k (0.3944/0.3389/0.2672/0.2294) and 0p-LastMention leads 16k/32k (0.2667/0.2533, p=0.03125 vs BZS). CUDA parity: max_mean_logit_diff=4.396e-05, min_acc_diff=+0.000000e+00, min_eig_lam_eff_zs=0.299939, nan_inf=0. POST_POOL_AUDIT=VERIFIED_CLEAN. public_beat_claim=false. is_general_model=false.

Key numbers: sb_1x_0p_lastmention=0.2725, sb_1x_imm_bzs=0.19625, sb_4x_imm_bzs=0.200833, sb_4x_imm_ctrl=0.179167, sb_16x_0p_lastmention=0.2125, sb_16x_imm_bzs=0.192083, sb_16x_imm_bzs_ms_q=14.9961, sb_16x_imm_bzs_vram_mib=384.13, bb_0k_imm_bzs=0.392222, bb_1k_imm_bzs=0.343889, bb_4k_imm_bzs=0.291111, bb_16k_imm_bzs=0.208333, bb_32k_imm_bzs=0.205556, bb_0k_gdn=0.375556, bb_1k_gdn=0.394444, bb_4k_gdn=0.338889, bb_16k_gdn=0.267222, bb_32k_gdn=0.229444, bb_32k_0p_lastmention=0.253333, bb_32k_imm_bzs_ms_q=291.6856, bb_32k_gdn_ms_q=629.4184, beta_fact_mean=0.862645, beta_distractor_mean=0.633075, beta_diff_mean=0.22957, wilcoxon_p_sb_4x_bzs_vs_ctrl=0.0625, wilcoxon_p_bb_32k_bzs_vs_lastmention=0.03125, o1_state_bytes=12705, max_mean_logit_diff=4.3964385986328126e-05, min_eig_lam_eff_zs=0.29993918538093567, repeat_gap_train=0.0, repeat_gap_eval_deterministic=0.0, max_recompute_err=0.0, public_beat_claim=False, is_general_model=False.

| Arm | Verdict | Note |
|---|---|---|
| IMM-BilinearZeroScaffold (60ep + PG-19 Mix) | PARTIAL | SB 1x/4x/16x=0.1963/0.2008/0.1921 (neural best 4x,16x); BB 0k..32k=0.3922/0.3439/0.2911/0.2083/0.2056 (+7.56..+13.83 pp vs v1.19 0k..4k); beta_diff=+0.2296; O(1)=12705 B |
| IMM-Control (60ep + PG-19 Mix) | PARTIAL | SB 1x/4x/16x=0.2025/0.1792/0.1742; BB 0k..32k=0.3550/0.3006/0.2333/0.1983/0.1950; O(1)=12705 B |
| GatedDeltaNet-Fair (60ep + PG-19 Mix) | PARTIAL | SB 1x/4x/16x=0.2054/0.1862/0.1758; BB 0k..32k=0.3756/0.3944/0.3389/0.2672/0.2294 (neural best 1k..32k, 629.42 ms/q at 32k) |
| CausalTF-RoPE-Fair (60ep + PG-19 Mix) | PARTIAL | SB 1x/4x/16x=0.2042/0.1829/0.1775; BB 0k..32k=0.3617/0.3244/0.2672/0.1967/0.1939 |
| 0p-LastMention (Zero-Param Floor) | PASS | SB 1x/4x/16x=0.2725/0.1800/0.2125; BB 0k..32k=0.3467/0.3500/0.3067/0.2667/0.2533 (beats BZS at SB 1x & BB 16k/32k, p=0.03125) |
| Strict IEEE FP32 CUDA & Repeat Audits | VERIFIED | max_mean_logit_diff=4.396e-05, min_acc_diff=0.0, future_peek=0.0, O(1)=12705 B (diff=0), repeat_gap=0.0, 3532 leaves |

Code: `python/imm_v1_20_bwd/datasets_1_20.py` 217-465 `_assemble_distractor_example / build_babilong_distractor_epoch / load_v1_20_datasets` (cursor/v1.20-backward-cuda-and-grok); `python/imm_v1_20_bwd/models_1_20.py` 417-924 `HybridKVAutogradBlock / IMMCabinetAutogradExt` (cursor/v1.20-backward-cuda-and-grok); `python/imm_v1_20_bwd/train_ext_1_20_3.py` 241-743 `_train_dedicated_sb / _train_dedicated_bb / run_seed_1_20_train` (cursor/v1.20-backward-cuda-and-grok); `python/imm_v1_20_bwd/eval_ext_1_20_3.py` 205-632 `_compute_beta_diagnostic / run_seed_1_20_eval_cuda` (cursor/v1.20-backward-cuda-and-grok).

Links: branch `cursor/v1.20-backward-cuda-and-grok`. store `docs/v1.20-bwd-verdict.md`, `docs/v1.20-bwd-numbers.json`, `docs/v1.20-backward-cuda-and-external-grok-atlas.md`, `VERIFY_V1_20.md`, `public/data/verify_v1_20_1_prepool.json`, `public/data/verify_v1_20_2_postpool.json`, `public/data/v1_20_bwd/dataset_manifest_sha256.json`, `public/data/v1_20_bwd/distractor_manifest_sha256.json`, `public/data/v1_20_bwd/bench_bwd_1_20_2_rtx5070.json`, `public/data/v1_20_bwd/bench_bwd_1_20_2_rtx3060.json`.
#### Stage 1.21:1-Discrete-Snap-Core — Cayley-Schur, Congruent SPD, Josephson ST4 Snap & Fused GDN C++ (N=10, RTX 3060)

**PARTIAL**. Verify: VERIFIED_CLEAN. Version: `1.21:1`.

4-arm ~88k active non-emb core knockout (J0..J3; non_emb 88,137..88,508, O(1)=12,705 B byte_diff=0) evaluated across N=10 pooled seeds 51..60 + 51_repeat + blind seed 8 + smoke 209 (336/336 baseline SHA-256 unchanged, 10/10 prepool PASS, repeat_gap_core=0.0, max_recompute_err=0.0, min_eig>=0.2991). Val-selected J*=J2 (Cayley-Schur + Congruent SPD, n_iters=1) achieves Val=0.3657+-0.0242 and Test=0.3502+-0.0296 (S1=0.2789, S2=0.5362, S3_ctx=0.4565, S4=0.1292), +0.0108 vs J0 (0.3394, Wilcoxon p=0.845703, +4/-6/0, min_slice_diff_4slice=-0.0021) and +0.0264 vs J1 (0.3238, p=0.130859, +8/-2/0; Blind8 J*=0.3670: diff_vs_J0=-0.0035, diff_vs_J1=+0.0686). J3 (+Josephson kappa_ek=0.1570/xray=0.1575, b_beta=-0.9434, mean_s_t4=0.7950) hits Val=0.3527, Test=0.3368 (S1=0.2843, S2=0.5434). On L_silent=1..24, L=1 reaches 0.5188 (J2) / 0.5156 (J3) before collapsing by L=2 (0.1266..0.1516) to L=24 (0.1156..0.1375 vs Bayes-Oracle 0.8891). On 2A T=32..2048, T=2048 overall/fq holds 0.3653/0.3581 (J3) & 0.3572/0.3472 (J2) with O(1)=12,705 B (diff=0) and 0 NaN/Inf. On RTX 3060 T2048_B4 step latency, J2=932.29 ms (4.46x faster vs J1=4154.80 ms) and J3=947.14 ms (4.39x vs J1), while GatedDeltaNet-Fair (C++) runs at 32.92 ms (130.00x-272.44x vs ref on RTX 3060) and CausalTF-RoPE-Fair at 51.06 ms. POST_POOL_AUDIT=VERIFIED_CLEAN. public_beat_claim=false. is_general_model=false.

Key numbers: val_selected_j_star=J2, j0_test_composite=0.339406, j1_test_composite=0.323761, j2_val_composite=0.365683, j2_test_composite=0.35019, j3_val_composite=0.352728, j3_test_composite=0.336805, j2_minus_j0_test=0.010784, j2_vs_j0_wilcoxon_p=0.845703125, j2_vs_j1_wilcoxon_p=0.130859375, min_slice_diff_4slice_vs_j0=-0.002083, j3_kappa_ek_train=0.15699, j3_kappa_ek_xray=0.157539, j3_b_beta=-0.94335, j3_mean_s_t4=0.794973, lsilent_1_j2=0.51875, lsilent_24_j2=0.1375, lsilent_24_bayes=0.8890625, t2048_j3_overall=0.365306, rtx3060_t2048_b4_j1_step_ms=4154.8, rtx3060_t2048_b4_j2_step_ms=932.29, rtx3060_t2048_b4_j3_step_ms=947.14, rtx3060_t2048_b4_j1_over_j2=4.46, rtx3060_t2048_b4_gdn_cuda_step_ms=32.92, rtx3060_t2048_b4_ctf_step_ms=51.06, gdn_cpp_t4096_speedup_rtx3060=272.44, snap_j1_over_j3_self_test_rtx3060=4.65, o1_state_bytes=12705, core_j0_j2_j3_mld_max=1.5778932720422745e-06, core_all_mld_max=0.0001576741041472732, repeat_gap_core=0.0, max_recompute_err=0.0, public_beat_claim=False, is_general_model=False.

| Arm | Verdict | Note |
|---|---|---|
| J2 (Cayley-Schur + Congruent SPD, Val-Selected J*) | PARTIAL | 88,317 non-emb; Val=0.3657, Test=0.3502 (+0.0108 vs J0 p=0.8457, +0.0264 vs J1 p=0.1309); T2048_B4=932.29 ms (4.46x vs J1) |
| J3 (J2 + Josephson kappa_ek + Discrete ST4) | PARTIAL | 88,354 non-emb; Val=0.3527, Test=0.3368; kappa_ek=0.1570, b_beta=-0.9434, s_t4=0.7950; T2048_B4=947.14 ms |
| J0 (v1.20 Control) & J1 (v1.20-style n_iters=1/eval=3) | PARTIAL | J0 Test=0.3394, J1 Test=0.3238 (T2048_B4 J1=4154.80 ms) |
| GatedDeltaNet-Fair (C++) & CausalTF-RoPE-Fair | VERIFIED | RTX 3060 T2048_B4: GDN_cuda=32.92 ms (self-test 130.00x-272.44x vs ref), CausalTF=51.06 ms; core refs 0.2251 / 0.1818 |
| Silent Rollout (L_silent=2..24) & Pre/Post Audits | FAIL | L=1 0.5188 (J2) collapses at L=2 (0.1281) -> L=24 (0.1375 vs Bayes 0.8891); O(1)=12,705 B (diff=0), repeat_gap=0.0 |

Code: `python/imm_kernels/persistent_cabinet_snap_cuda.py` 4698-5295 `PersistentCabinetSnapAutograd / HybridKVRingSnapAutograd` (cursor/v1.21-discrete-snap-and-algebra); `python/imm_kernels/gated_deltanet_autograd_cuda.py` 510-670 `GatedDeltaNetStepAutograd / gated_deltanet_step_autograd` (cursor/v1.21-discrete-snap-and-algebra); `python/imm_v1_21_snap/models_1_21.py` 91-166 `core_arm_cfg / compute_kappa_ek` (cursor/v1.21-discrete-snap-and-algebra); `python/imm_v1_21_snap/core_1_21_1.py` 451-947 `run_seed_1_21_core / run_core_hardware_bench` (cursor/v1.21-discrete-snap-and-algebra).

Links: branch `cursor/v1.21-discrete-snap-and-algebra`. store `docs/v1.21-discrete-snap-and-algebra-atlas.md`, `VERIFY_V1_21.md`, `public/data/verify_v1_21_1_prepool.json`, `public/data/verify_v1_21_2_postpool.json`, `public/data/v1_21_snap/v1_21_summary.json`, `public/data/v1_21_snap/kernel_self_test_snap.json`, `public/data/v1_21_snap/kernel_self_test_gdn.json`.
#### Stage 1.21:2-External-Snap-Grok — Dedicated 60-epoch StateBench (1x->16x) & Distractor-Aware BABILong (0k->32k, N=6)

**PARTIAL**. Verify: VERIFIED_CLEAN. Version: `1.21:2`.

Separate 60-epoch ~250k active non-emb models (E_tok=131,072, non_emb in [249,386..249,895], max_train_seq_len=512, statebench_phase_jitter_max=7, statebench_weight_decay=0.05, ext_beta_sparsity_weight=0.005, 2,465/435 zero-overlap PG-19 distractors at p=0.75) trained on RTX 5070 & evaluated in IEEE FP32 CUDA on RTX 3060 across N=6 seeds 51..56 + 51_repeat + blind seed 8 + smoke 209 (336/336 baseline SHA-256, 449/449 dataset SHA-256, 10/10 prepool PASS, repeat_gap_train=0.0, repeat_gap_eval=0.0, max_recompute_err=0.0 across 4444 leaves, O(1)=12,705 B byte_diff=0). On StateBench: 1x IMM-Snap-v121=0.2104 (vs IMM-Analog-v120 0.2050, CausalTF 0.2038, GDN 0.1996, 0p-LastMention 0.2725 p=0.03125); 4x GDN=0.2038, IMM-Analog=0.1908, CausalTF=0.1896, IMM-Snap=0.1883; 16x 0p-LastMention=0.2125 (p=0.03125 vs Snap) & 0p-Majority=0.2050 lead GDN=0.1783, CTF=0.1758, Analog=0.1662, Snap=0.1596 (16x Cal-NLL: CTF=1.6431, GDN=1.7278, Analog=3.7282, Snap=4.0524; 16x Cal-ECE15: 0.0713/0.1187/0.3576/0.3393). On BABILong: IMM-Snap-v121 leads 0k at 0.3911 vs IMM-Analog-v120 0.3378 (+0.0533, +6/-0/0, exact Wilcoxon p=0.03125), 1k=0.3350, 4k=0.2761 (p=0.09375 vs Analog 0.2239), 16k=0.2161, 32k=0.1972 (Cal-NLL 1.8786, Cal-ECE15 0.1438). In symmetric C++-vs-C++ 32k timing, GatedDeltaNet-Fair (C++) runs at 11.26 ms/q (2619.1 MiB) vs CausalTF 60.41 ms/q, 0p-LastMention 70.41 ms/q, IMM-Snap 267.71 ms/q (1081.7 MiB), IMM-Analog 328.75 ms/q. Transparent beta_distractor diagnostic (N=6 val_short_haystack): mean=0.2898+-0.2600 (seed 52=0.0003, 55=0.0357, 51=0.1792, 56=0.3840, 53=0.4926, 54=0.6467), mean_beta_fact=0.4641, diff=+0.1743, mean_kappa_ek=0.1193 (target_mean_le_0_10=False, target_max_le_0_25=False). POST_POOL_AUDIT=VERIFIED_CLEAN. public_beat_claim=false. is_general_model=false.

Key numbers: sb_1x_imm_snap=0.210417, sb_1x_imm_analog=0.205, sb_4x_imm_snap=0.188333, sb_4x_gdn=0.20375, sb_16x_imm_snap=0.159583, sb_16x_gdn=0.178333, sb_16x_0p_lastmention=0.2125, sb_16x_imm_snap_cal_nll=4.052436, sb_16x_imm_snap_cal_ece15=0.339312, bb_0k_imm_snap=0.391111, bb_0k_imm_analog=0.337778, bb_0k_wilcoxon_snap_vs_analog_p=0.03125, bb_1k_imm_snap=0.335, bb_4k_imm_snap=0.276111, bb_16k_imm_snap=0.216111, bb_32k_imm_snap=0.197222, bb_32k_gdn=0.195556, bb_32k_0p_lastmention=0.253333, bb_32k_imm_snap_cal_nll=1.878613, bb_32k_imm_snap_cal_ece15=0.143832, bb_32k_gdn_cpp_ms_q=11.2573, bb_32k_imm_snap_ms_q=267.7056, bb_32k_imm_analog_ms_q=328.7515, beta_distractor_mean=0.289757, beta_distractor_seed52=0.000304, beta_distractor_seed55=0.035695, beta_fact_mean=0.464066, beta_diff_mean=0.174309, kappa_ek_mean=0.119268, o1_state_bytes=12705, ext_max_mean_logit_diff=5.369186401367187e-05, ext_rel_mean_logit_diff=1.722574234008789e-06, repeat_gap_train=0.0, repeat_gap_eval=0.0, max_recompute_err=0.0, public_beat_claim=False, is_general_model=False.

| Arm | Verdict | Note |
|---|---|---|
| IMM-Snap-v121 (Cayley-Schur + Congruent SPD + ST4) | PARTIAL | SB 1x/4x/16x=0.2104/0.1883/0.1596; BB 0k..32k=0.3911/0.3350/0.2761/0.2161/0.1972 (beats Analog at 0k 0.3911 vs 0.3378 p=0.03125); beta_dist=0.2898 (seed52=0.0003, 55=0.0357); O(1)=12705 B |
| IMM-Analog-v120 (v1.20 Bilinear Sigmoid Control) | PARTIAL | SB 1x/4x/16x=0.2050/0.1908/0.1662; BB 0k..32k=0.3378/0.2889/0.2239/0.1956/0.2056; 32k=328.75 ms/q; O(1)=12705 B |
| GatedDeltaNet-Fair (Fused C++ Autograd) | PARTIAL | SB 1x/4x/16x=0.1996/0.2038/0.1783; BB 0k..32k=0.3650/0.3311/0.2883/0.2333/0.1956 (C++ 11.26 ms/q at 32k, 2619.1 MiB) |
| CausalTF-RoPE-Fair (4-Layer RoPE) | PARTIAL | SB 1x/4x/16x=0.2038/0.1896/0.1758 (16x Cal-NLL 1.6431); BB 0k..32k=0.3761/0.3139/0.2450/0.1956/0.1983 |
| 0p-LastMention (Zero-Param Floor) | PASS | SB 1x/4x/16x=0.2725/0.1800/0.2125 (beats Snap at 1x & 16x p=0.03125); BB 0k..32k=0.3467/0.3500/0.3067/0.2667/0.2533 |
| Strict IEEE FP32 CUDA & Repeat Audits | VERIFIED | ext_max_mld=5.369e-05, min_acc_diff=0.0, O(1)=12705 B (diff=0), repeat_gap=0.0, 4444 leaves, 35/35 Wilcoxon |

Code: `python/imm_v1_21_snap/models_1_21.py` 1234-1667 `IMMSnapExtModel / GatedDeltaNetFairExt / build_ext_model_1_21` (cursor/v1.21-discrete-snap-and-algebra); `python/imm_v1_21_snap/ext_1_21_2.py` 700-1339 `run_ext_train_seed / extract_beta_diagnostic / run_ext_eval_seed` (cursor/v1.21-discrete-snap-and-algebra); `python/verify_v1_21_2_postpool.py` 1-1462 `Agent-V external post-pool audit (4,444 leaves)` (cursor/v1.21-discrete-snap-and-algebra).

Links: branch `cursor/v1.21-discrete-snap-and-algebra`. store `docs/v1.21-discrete-snap-and-algebra-atlas.md`, `VERIFY_V1_21.md`, `public/data/verify_v1_21_1_prepool.json`, `public/data/verify_v1_21_2_postpool.json`, `public/data/v1_21_snap/v1_21_summary.json`, `public/data/v1_21_snap/kernel_self_test_snap.json`, `public/data/v1_21_snap/kernel_self_test_gdn.json`.
#### Stage 1.22:1-IMM-Snap-Scaling-Proof — 7 Hard Scaling Gates (S1..S7) across 250k -> 1M -> 4M -> 10M (N=6, RTX 3060)

**FALSIFIED**. Verify: VERIFIED_CLEAN. Version: `1.22:1`.

Hard scaling-law proof audit for IMM-Snap across 250k -> 1M -> 4M -> 10M active non-emb tiers (H_cab=1->2->4->8, N=6 seeds 51..56 + 51_repeat + blind seed 8 + smoke 209; 370/370 baseline SHA-256 unchanged, 8/8 prepool PASS, max_recompute_err=0.0 across 9,989 leaves, repeat_gap_train=0.0, repeat_gap_eval=0.0, 144/144 Wilcoxon verified). Gates S1 (param parity -0.25%..+1.76%, pos_emb=0, identical E_tok), S2 (449/449 dataset SHA-256, 4,775 SB + 13,650 BB + 2,465/435 PG-19, <=512 BPE cap, 0 overlaps), and S7 (allow_tf32=False, min_eig>=0.2960, 0 AST violations, honest flags) PASS. Hard scaling gates S3..S6 FALSIFY the IMM-Snap scaling claim (scaling_law_verified=False): S3 fails because IMM-Snap composite Cal-NLL is non-monotonic (1.6907 -> 1.7046 -> 1.6804 -> 1.6916; alpha=+0.00111, R^2=0.0942 < 0.90); S4 fails because IMM-Snap trails 0p-LastMention significantly on all 5 required splits at both 4M and 10M (p=0.03125, +0/-6/0); S5 fails because IMM-Snap 32k accuracy slope is negative (-0.00867/dec: 0.1744 -> 0.1756 -> 0.1744 -> 0.1606, vs CausalTF +0.04265, GDN +0.01734, IMM-Analog +0.00832) and trails CausalTF (0.2422, p=0.03125) and GDN (0.2483, p=0.03125) on 10M BABILong 32k; S6 passes O(1) invariance (12,705 -> 25,410 -> 50,820 -> 101,640 B, byte_diff=0) and 10M 32k B=1 VRAM (1111.0 < 1299.2 MiB) yet fails 32k latency vs GatedDeltaNet-Fair C++ (B=1: 669.37 vs 109.03 ms/q; bs=4: 244.30 vs 94.33 ms/q). POST_POOL_AUDIT=VERIFIED_CLEAN. public_beat_claim=false. is_general_model=false.

Key numbers: scaling_law_verified=False, s1_param_parity_pass=True, s2_zero_leak_pass=True, s3_power_law_cal_nll_pass=False, s4_beats_0p_lastmention_pass=False, s5_beats_rivals_and_32k_slope_pass=False, s6_strict_o1_vram_speed_pass=False, s7_determinism_audits_pass=True, imm_snap_comp_cal_nll_250k=1.690735, imm_snap_comp_cal_nll_1m=1.704612, imm_snap_comp_cal_nll_4m=1.680364, imm_snap_comp_cal_nll_10m=1.691602, imm_snap_comp_alpha=0.001114, imm_snap_comp_r2=0.094229, imm_snap_32k_acc_250k=0.174444, imm_snap_32k_acc_10m=0.160556, imm_snap_32k_slope_per_dec=-0.008669, xl_10m_32k_b1_snap_ms_q=669.366, xl_10m_32k_b1_gdn_ms_q=109.0267, xl_10m_32k_b1_snap_vram_mib=1110.9546, xl_10m_32k_b1_ctf_vram_mib=1299.2437, xl_10m_o1_state_bytes=101640, o1_byte_diff_max=0, repeat_gap_train=0.0, repeat_gap_eval=0.0, max_recompute_err=0.0, public_beat_claim=False, is_general_model=False.

| Arm | Verdict | Note |
|---|---|---|
| Gates S1, S2 & S7 (Parity, Zero-Leak <=512, Determinism & Honesty) | PASS | All 4 tiers in [-0.25%, +1.76%], pos_emb=0, 449/449 dataset SHA-256, 0 PG-19 overlaps, repeat_gap=0.0, min_eig>=0.2960, 0 AST violations |
| Gate S3 (Power-Law Cal-NLL alpha>0, R^2>=0.90) & Gate S4 (vs 0p-LastMention) | FALSIFIED | IMM-Snap Cal-NLL non-monotonic (1.6907->1.7046->1.6804->1.6916, R^2=0.0942); negative diff vs 0p-LastMention on all 5 splits at 4M/10M (p=0.03125) |
| Gate S5 (10M IMM-Snap vs Rivals & Positive 32k Slope) | FALSIFIED | IMM-Snap 32k slope=-0.00867/dec (< CTF +0.04265, GDN +0.01734, Analog +0.00832); loses to CTF & GDN on 10M BB 32k (p=0.03125) |
| Gate S6 (O(1) State, 10M 32k VRAM < CausalTF, ms/q < GDN C++) | PARTIAL | PASS O(1) (12,705..101,640 B, diff=0) & B=1 VRAM (1111.0 < 1299.2 MiB); FAIL speed vs GDN C++ (B=1: 669.37 vs 109.03 ms/q; bs=4: 244.30 vs 94.33 ms/q) |
| Post-Pool Agent-V Independent Audit (1.22.2) | VERIFIED | 9,989 summary leaves max_recompute_err=0.0, 144/144 exact Wilcoxon agreement, scaling_law_verified=False |

Code: `python/imm_v1_22_scale/models_1_22.py` 526-1283 `IMMMultiHeadScaleModel / CausalTFRoPEFairScale / GatedDeltaNetFairScale / build_scale_model` (cursor/v1.22-multiscale-10m-scaling); `python/imm_v1_22_scale/aggregate_1_22.py` 206-597 `_aggregate_tier / aggregate_and_judge` (cursor/v1.22-multiscale-10m-scaling); `python/verify_v1_22_2_postpool.py` 1-1900 `Agent-V strict post-pool audit (9,989 leaves, 144 Wilcoxon, S1..S7)` (cursor/v1.22-multiscale-10m-scaling).

Links: https://github.com/Mrpoink/Inventive-Machine-Model/pull/142. branch `cursor/v1.22-multiscale-10m-scaling`. store `docs/v1.22-multiscale-10m-scaling-law-atlas.md`, `VERIFY_V1_22.md`, `public/data/verify_v1_22_1_prepool.json`, `public/data/verify_v1_22_2_postpool.json`, `public/data/v1_22_scale/v1_22_summary.json`, `public/data/v1_22_scale/v1_22_smoke_summary.json`.

#### Stage 1.22:2-MultiScale-10M-Campaign — 6-Arm Scaling Across StateBench (1x->16x) & BABILong (0k->32k, N=6)

**PARTIAL**. Verify: VERIFIED_CLEAN. Version: `1.22:2`.

Full 4-tier (S_250k, M_1M, L_4M, XL_10M) x 6-arm scaling comparison on expanded zero-leak StateBench (4,775 train + 0..7 BPE jitter, 10 epochs) & PG-19 distractor-mixed BABILong (13,650 train + 2,465/435 PG-19 at p=0.75, 7 epochs, <=512 BPE) across N=6 seeds 51..56 + 51_repeat + blind seed 8 + smoke 209 (RTX 5070 train -> RTX 3060 IEEE FP32 CUDA eval). GatedDeltaNet-Fair (C++) scales strongly across all BABILong lengths from 250k -> 10M (0k: 0.3967 -> 0.4400; 1k: 0.4033 -> 0.4389; 4k: 0.3300 -> 0.3928; 16k: 0.2572 -> 0.2956; 32k: 0.2206 -> 0.2506 [4M] / 0.2483 [10M], slope +0.01734/dec, comp Cal-NLL 1.6606 -> 1.5750) at 94.33 ms/q (bs=4, 4332.1 MiB) / 109.03 ms/q (B=1). CausalTF-RoPE-Fair scales monotonically in composite Cal-NLL (1.8112 -> 1.6314, alpha=+0.02588, R^2=0.8821) and 32k acc (0.1739 -> 0.2422, +0.04265/dec). IMM-Analog-Base scales positively on BABILong 0k (0.3144 -> 0.3856), 1k (0.2517 -> 0.3422), and 32k (0.1856 -> 0.1989, +0.00832/dec) while keeping positive beta_t fact-vs-distractor separation (+0.0648 -> +0.1320 -> +0.1456 -> +0.1038), whereas IMM-Snap loses beta_t separation as H_cab scales 1->2->4->8 (+0.1103 -> +0.0834 -> -0.0108 -> +0.0150; distractor write 0.4392 -> 0.5946; kappa_ek 0.1291 -> 0.1326) and decays to 0.1606 at 10M 32k. On StateBench 1x/16x, 0p-LastMention (0.2725 / 0.2125) and 0p-Majority (16x=0.2675) still lead all neural arms. POST_POOL_AUDIT=VERIFIED_CLEAN. public_beat_claim=false. is_general_model=false.

Key numbers: gdn_bb_0k_10m=0.44, gdn_bb_1k_10m=0.438889, gdn_bb_4k_10m=0.392778, gdn_bb_16k_10m=0.295556, gdn_bb_32k_4m=0.250556, gdn_bb_32k_10m=0.248333, gdn_32k_slope_per_dec=0.017339, gdn_comp_cal_nll_250k=1.660636, gdn_comp_cal_nll_10m=1.574962, ctf_bb_32k_250k=0.173889, ctf_bb_32k_10m=0.242222, ctf_32k_slope_per_dec=0.042653, ctf_comp_cal_nll_250k=1.81116, ctf_comp_cal_nll_10m=1.631414, imm_analog_bb_0k_10m=0.385556, imm_analog_bb_1k_10m=0.342222, imm_analog_bb_32k_10m=0.198889, imm_analog_32k_slope_per_dec=0.008323, imm_analog_beta_diff_10m=0.103836, imm_snap_beta_diff_250k=0.110277, imm_snap_beta_diff_1m=0.083402, imm_snap_beta_diff_4m=-0.010835, imm_snap_beta_diff_10m=0.014991, imm_snap_kappa_ek_10m=0.132644, eval_max_mean_logit_diff=2.0968914031982423e-05, blind8_10m_gdn_32k=0.296667, blind8_10m_snap_32k=0.19, public_beat_claim=False, is_general_model=False.

| Arm | Verdict | Note |
|---|---|---|
| GatedDeltaNet-Fair (C++, 250k -> 10M) | PARTIAL | Scales on BABILong 0k..32k to 0.4400/0.4389/0.3928/0.2956/0.2483 (4M 32k=0.2506, +0.01734/dec, comp Cal-NLL 1.6606->1.5750); 10M 32k=94.33 ms/q (bs=4); trails 0p-Majority on SB 16x |
| CausalTF-RoPE-Fair (250k -> 10M) | PARTIAL | Monotonic comp Cal-NLL (1.8112->1.6314, alpha=+0.02588, R^2=0.8821) & 32k acc (0.1739->0.2422, +0.04265/dec); 10M 32k=568.78 ms/q (B=1) |
| IMM-Analog-Base (Sigmoid Control, 250k -> 10M) | PARTIAL | Positive scaling on BB 0k (0.3144->0.3856), 1k (0.2517->0.3422), 32k (0.1856->0.1989, +0.00832/dec); beta_diff=+0.0648..+0.1456; O(1)=12,705..101,640 B |
| IMM-Snap (Multi-Head Cayley-Schur + ST4, 250k -> 10M) | FALSIFIED | Fails S3..S5 & S6 speed; beta_diff fades at 4M/10M (+0.1103->+0.0834->-0.0108->+0.0150); BB 32k=0.1744->0.1606 (-0.00867/dec); SB 16x=0.1675 (10M) |
| 0p-LastMention & 0p-Majority (Zero-Param Floors) | PASS | 0p-LastMention SB 1x/16x=0.2725/0.2125, BB 0k..32k=0.3467/0.3500/0.3067/0.2667/0.2533; 0p-Majority SB 16x=0.2675 |
| 1.22.1 Pre-Pool (8/8) & 1.22.2 Post-Pool (9,989 leaves) | VERIFIED | mld<=2.097e-05, min_acc_diff=0.0, future_peek=0.0, O(1) diff=0, repeat_gap=0.0, max_recompute_err=0.0, 144/144 Wilcoxon |

Code: `python/imm_v1_22_scale/datasets_1_22.py` 77-545 `_load_expanded_statebench_train / _load_expanded_babilong_train / load_v1_22_datasets` (cursor/v1.22-multiscale-10m-scaling); `python/imm_v1_22_scale/train_1_22.py` 354-985 `_train_dedicated_sb / _train_dedicated_bb / run_train_tier_seed` (cursor/v1.22-multiscale-10m-scaling); `python/imm_v1_22_scale/eval_1_22.py` 150-622 `extract_beta_diagnostic / _bench_single_query_32k / run_eval_tier_seed` (cursor/v1.22-multiscale-10m-scaling).

Links: https://github.com/Mrpoink/Inventive-Machine-Model/pull/142. branch `cursor/v1.22-multiscale-10m-scaling`. store `docs/v1.22-multiscale-10m-scaling-law-atlas.md`, `VERIFY_V1_22.md`, `public/data/verify_v1_22_1_prepool.json`, `public/data/verify_v1_22_2_postpool.json`, `public/data/v1_22_scale/v1_22_summary.json`, `public/data/v1_22_scale/v1_22_smoke_summary.json`.

#### Stage 1.23:1-Stat-Funnel-MicroPools — Napkin Probes 1–3 & N=10 Micro-Pools (1A, 1A_d256, 1B, 1C)

**PARTIAL**. Verify: VERIFIED_CLEAN. Version: `1.23:1`.

Statistical funnel Stage 0 (Napkin Probes 1–3) + Stage 1 (N=10 seeds 51..60 + 51_repeat, RTX 3060 IEEE FP32 CUDA) testing 3 interventions over v1.21 J2: (A) muP width-invariant s_t^2 write-hazard gate, (B) coarse block_size=32, and (C) causal next-token LM aux (weight=0.2). Probe 1 PASS (width spreads 1.28%..7.08% < 15%, 0/1000 locked, 0 saturated heads); Probe 2 PASS (bs=32 gives 3.233x B=1 [93.60 vs 302.60 ms/q] and 2.928x B=4 [36.09 vs 105.66 ms/q] vs v122 bs=8, >=2.2x); Probe 3 PASS (future_peek_max=0.0, all 3 arms LM loss dropped). Gate 1B PASS: IMM-v123-bs32 beats IMM-v123-bs8 on 10/10 seeds (0.2423 vs 0.2086, +0.0337, exact Wilcoxon p=0.001953). Gate 1A FAIL: on S_250k BABILong 0k..32k, IMM-v123 (0.2397) beats IMM-v122-Snap (0.1965, +0.0432, p=0.001953) yet loses on all 10/10 seeds to GatedDeltaNet-Fair (0.3297, -0.0899), 0p-LastMention (0.3047, -0.0649), and CausalTF-RoPE-Fair (0.2889, -0.0491) (all p=0.001953); on L_4M 1A_d256 (H_cab=4), hard_gate_1a_pass=False (only 1/10 seeds beta_diff>=0.15, mean +0.0719+-0.0877; 1k..32k acc p=0.1113..0.5098 vs v122). Gate 1C FAIL: on S_250k StateBench 1x..16x, IMM-v123-LM (0.1864) shows no gain vs NoLM (0.1892, -0.0028, p=0.539062) and trails 0p-Majority (0.2292) & 0p-LastMention (0.2217) (p=0.001953). public_beat_claim=false. is_general_model=false.

Key numbers: chosen_block_size=32, probe1_max_spread_pct=7.080662301759055, probe1_locked_total=0, probe2_speedup_b1=3.232861385660053, probe2_speedup_b4=2.9277084469560726, probe3_future_peek_max=0.0, pool_1a_imm_v123_comp=0.23973333333333335, pool_1a_imm_v122_comp=0.19653333333333334, pool_1a_gdn_comp=0.32966666666666666, pool_1a_ctf_comp=0.28886666666666666, pool_1a_0p_lastmention_comp=0.30466666666666675, pool_1a_d256_hard_gate_pass=False, pool_1a_d256_beta_diff_mean=0.07191457392802167, pool_1a_d256_beta_ge_015_count=1, pool_1b_bs32_comp=0.2422666666666667, pool_1b_bs8_comp=0.20859999999999998, pool_1b_diff=0.03366666666666668, pool_1b_p=0.001953125, pool_1c_lm_comp=0.18641666666666662, pool_1c_nolm_comp=0.18916666666666665, pool_1c_diff=-0.0027500000000000163, pool_1c_p=0.5390625, o1_bytes_s250k=12705, o1_bytes_l4m=50820, public_beat_claim=False, is_general_model=False.

| Arm | Verdict | Note |
|---|---|---|
| Stage 0 Napkin Probes 1–3 (muP beta_t, 32k Speedup, LM Aux Zero-Leak) | PASS | Spreads 1.28%..7.08% (<15%), 0/1000 locked, bs=32 3.233x B=1 / 2.928x B=4 (>=2.2x), future_peek=0.0 |
| Gate 1A (Pool 1A S_250k + Pool 1A_d256 L_4M, N=10) | FAIL | S_250k 0.2397 trails GDN 0.3297 / 0p-LastMention 0.3047 / CTF 0.2889 (p=0.001953); L_4M hard_gate_1a_pass=False (1/10 beta_diff>=0.15, mean +0.0719) |
| Gate 1B (Pool 1B S_250k bs=32 vs bs=8, N=10) | PASS | IMM-v123-bs32 0.2423 vs bs8 0.2086 (+0.0337, p=0.001953, 10/10 seeds) + 3.233x/2.928x 32k speedup |
| Gate 1C (Pool 1C S_250k StateBench LM Aux vs NoLM, N=10) | FAIL | IMM-v123-LM 0.1864 vs NoLM 0.1892 (-0.0028, p=0.539062); trails 0p-Majority 0.2292 & 0p-LastMention 0.2217 |

Code: `python/imm_v1_23_funnel/models_1_23.py` 623-1532 `IMMMultiHeadV123Model / build_mup_optimizer / build_v123_model` (cursor/v1.23-stat-funnel-and-mup-scale); `python/imm_v1_23_funnel/napkin_probes_1_23.py` 64-450 `run_probe1_mup_beta / run_probe2_32k_latency / run_probe3_lm_aux` (cursor/v1.23-stat-funnel-and-mup-scale); `python/imm_v1_23_funnel/micro_pools_1_23.py` 614-824 `run_pool_seed / aggregate_pool` (cursor/v1.23-stat-funnel-and-mup-scale); `python/imm_v1_23_funnel/micro_pool_1a_d256_1_23.py` 481-666 `run_seed_1a_d256 / aggregate_1a_d256` (cursor/v1.23-stat-funnel-and-mup-scale).

Links: branch `cursor/v1.23-stat-funnel-and-mup-scale`. store `docs/v1.23-stat-funnel-and-mup-scaling-atlas.md`, `VERIFY_V1_23.md`, `public/data/verify_v1_23_1_micropool.json`, `public/data/v1_23_funnel/napkin_probes_1_23.json`, `public/data/v1_23_funnel/micro_pool_1A_summary.json`, `public/data/v1_23_funnel/micro_pool_1A_d256_summary.json`, `public/data/v1_23_funnel/micro_pool_1B_summary.json`, `public/data/v1_23_funnel/micro_pool_1C_summary.json`.

#### Stage 1.23.1-Kill-Switch-1-Audit — Agent-V Independent Micro-Pool Audit & Hard Stop (Stages 2 & 3 Skipped)

**FAIL**. Verify: VERIFIED_CLEAN. Version: `1.23.1`.

Independent Agent-V audit (verify_v1_23_1_micropool.py) across all 49 JSONs (40 main seeds 51..60 + 4 repeats + 4 summaries + napkin_probes_1_23.json): POST_POOL_AUDIT=VERIFIED_CLEAN (failures=0, max_recompute_err=0.0 across 892 summary leaves, exact 2^10 Wilcoxon agreement 27/27, repeat_gap_strict_max=0.0, repeat_gap_builder_max=0.0, 370/370 baseline SHA-256 manifest intact, 0 AST violations across 6 files, nan_inf_count=0, oom_hits=0, future_peek_max=0.0, y_test_scramble_gap=0.0, O(1)=12,705 B [1A/1B/1C] & 50,820 B [1A_d256]). Funnel promotion gates score Gate 1A=FAIL, Gate 1B=PASS, Gate 1C=FAIL -> funnel_decision=KILL_SWITCH_1_HARD_STOP. Stages 2 & 3 were skipped as pre-registered, preserving v1.22 (PR #142/#143 OPEN, scaling_law_verified=false) as negative control. public_beat_claim=false. is_general_model=false.

Key numbers: post_pool_audit_failures=0, max_recompute_err=0.0, summary_leaves_compared=892, wilcoxon_impl_checks=27, wilcoxon_impl_mismatches=0, repeat_gap_strict_max=0.0, repeat_gap_builder_max=0.0, baseline_verified=370, baseline_expected=370, ast_violations=0, nan_inf_count=0, oom_hits=0, future_peek_max=0.0, y_test_scramble_gap=0.0, stages_2_3_skipped=True, public_beat_claim=False, is_general_model=False.

| Arm | Verdict | Note |
|---|---|---|
| Kill-Switch 1 Promotion Gate (1A=FAIL, 1B=PASS, 1C=FAIL) | FAIL | funnel_decision=KILL_SWITCH_1_HARD_STOP; Stages 2 & 3 skipped without post-hoc rescue |
| Agent-V Independent Audit (892 leaves, 27/27 Wilcoxon, 370/370 manifest) | VERIFIED | VERIFIED_CLEAN: failures=0, max_recompute_err=0.0, repeat_gap=0.0, 0 AST violations, 0 NaN/Inf/OOM |

Code: `python/verify_v1_23_1_micropool.py` 1-1008 `Agent-V independent micro-pool & Kill-Switch 1 audit (892 leaves, 27/27 Wilcoxon)` (cursor/v1.23-stat-funnel-and-mup-scale).

Links: branch `cursor/v1.23-stat-funnel-and-mup-scale`. store `docs/v1.23-stat-funnel-and-mup-scaling-atlas.md`, `VERIFY_V1_23.md`, `public/data/verify_v1_23_1_micropool.json`.

#### Stage 1.24:0-Ringless-Probes-CUDA-Parity — Stage 0 Napkin Probes 1–4 & Dual-GPU Kernel Parity

**PASS**. Verify: VERIFIED_CLEAN. Version: `1.24:0`.

Stage 0 Napkin Probes 1–4 (napkin_probes_1_24.json, all_probes_passed=true) + live dual-GPU IEEE FP32 CUDA parity (persistent_cabinet_v124_cuda.py, --maxrregcount=128, ckpt_stride=16, 3328 B/head/layer, bwd_smem=18144B, 0B no_grad ckpt): Probe 1 PASS (T=4096 no-op drift 0.0 at beta=0 and 0.004163 at beta=1e-6, min_eig_lam=0.300000 vs v1.23 ungated_decay_frac=1.0); Probe 2 PASS (dlam_pred_dbeta=166.05, dlam_pred_droute=93.84, width spreads 0.08%..6.10%, 0 saturated heads, 0/1000 locked); Probe 3 PASS (two-entity overwrite best_val_acc=0.96875 in 120 steps); Probe 4 PASS (O(1) bytes 6,656 B [S_250k/Core_88k] & 26,624 B [L_4M], byte_diff=0, future_peek_max=0.0, repeat_diff=0.0, cuda_vs_eager=5.228e-07); Dual-GPU parity PASS across 12 cases on cuda:0 RTX 5070 (max_fwd=5.75e-06, max_rel=6.87e-06, min_cos=1.00000000, repeat_diff=0.0) and cuda:1 RTX 3060 (max_fwd=5.75e-06, max_rel=5.67e-06, min_cos=1.00000000, repeat_diff=0.0). public_beat_claim=false. is_general_model=false.

Key numbers: all_probes_passed=True, probe1_zero_noop_drift=0.0, probe1_1e6_noop_drift=0.004162553697824478, probe1_min_eig_lam=0.30000001192092896, probe2_max_spread_pct=6.099023207698311, probe2_locked_total=0, probe3_best_val_acc=0.96875, probe3_steps_to_gt_95=120, probe4_o1_bytes_s250k=6656, probe4_o1_bytes_l4m=26624, probe4_future_peek_max=0.0, gpu0_max_fwd_diff=5.751848220825195e-06, gpu0_max_rel_grad_err=6.869561659244056e-06, gpu1_max_fwd_diff=5.751848220825195e-06, gpu1_max_rel_grad_err=5.67485528372335e-06, o1_bytes_per_head_layer=3328, bwd_smem_bytes=18144, public_beat_claim=False, is_general_model=False.

| Arm | Verdict | Note |
|---|---|---|
| Stage 0 Napkin Probes 1–4 (No-Op Persistence, muP Grads, 2-Entity Overwrite, O(1)/32k) | PASS | T=4096 drift=0.0/0.004163, spreads<=6.10%, 0/1000 locked, 2-entity=0.96875, O(1)=6656/26624B, future_peek=0.0 |
| Dual-GPU IEEE FP32 CUDA Parity (RTX 5070 cuda:0 & RTX 3060 cuda:1, --maxrregcount=128) | PASS | 12/12 cases parity PASS on both GPUs (fwd<=5.75e-06, rel<=6.87e-06, cos=1.00000000, repeat_diff=0.0, 3328B/head/layer) |

Code: `python/imm_kernels/persistent_cabinet_v124_cuda.py` 1-3264 `persistent_cabinet_v124_autograd / reference_cabinet_v124_rollout` (cursor/v1.24-ringless-gated-decay-stack); `python/imm_v1_24_stack/napkin_probes_1_24.py` 92-724 `run_probe1_noop_persistence .. run_probe4_parity_o1_and_32k` (cursor/v1.24-ringless-gated-decay-stack).

Links: branch `cursor/v1.24-ringless-gated-decay-stack`. store `docs/v1.24-ringless-gated-decay-stack-atlas.md`, `VERIFY_V1_24.md`, `public/data/verify_v1_24_1_micropool.json`, `public/data/v1_24_stack/napkin_probes_1_24.json`.

#### Stage 1.24:1-Ringless-Gated-Decay-MicroPools — N=10 Micro-Pools (1A S_250k, 1B L_4M, 1C Core_88k)

**PARTIAL**. Verify: VERIFIED_CLEAN. Version: `1.24:1`.

Stage 1 N=10 micro-pools (seeds 51..60 + 51_repeat, strict IEEE FP32 CUDA) testing L_cab=2 ringless gated-decay cabinet stack: Gate 1A FAIL (strict in VERIFY_V1_24): on S_250k BABILong 0k..32k, IMM-v124 (6sp 0.3918, 5sp 0.3700, 4k..32k 0.3063) beats IMM-v123-Control (5sp +0.1145, p=0.001953), CausalTF-RoPE-Fair (5sp +0.0488, p=0.001953), 0p-LastMention composite (5sp +0.0653, p=0.001953), and GatedDeltaNet-Fair Cal-NLL (6sp -0.1857, p=0.001953) with 10/10 beta_diff>=0.15 (+0.4208), and holds 4k..32k +0.0124 >= -0.015 vs GDN, yet fails strict significance vs GatedDeltaNet-Fair on acc (6sp +0.0037 p=0.492188, 5sp +0.0058 p=0.416016, 4k..32k +0.0124 p=0.054688) and trails 0p-LastMention at 32k (0.2473 < 0.2533). Gate 1B PASS: on L_4M BABILong, IMM-v124 (6sp 0.4132, 16k=0.3323, 32k=0.2917) scales over S_250k (6sp +0.0214, 5sp +0.0225, Cal-NLL -0.0797, all p=0.001953), achieves 10/10 beta_diff>=0.15 (0/10 negative, mean=+0.4480), beats GatedDeltaNet-Fair (6sp +0.0152 p=0.001953, 5sp +0.0194 p=0.003906, 4k..32k +0.0292 p=0.005859), and beats 0p-LastMention at 16k (+0.0657, p=0.001953) & 32k (+0.0383, p=0.001953). Gate 1C FAIL: on Core_88k StateBench S1..S4+2A, IMM-v124-Core (0.1854+-0.0171) passes min_eig>=0.25 (0.3000) yet trails J2-Ref (0.3594, diff=-0.1740, p=0.001953) and GatedDeltaNetCoreSnapModel (0.2188, diff=-0.0334, p=0.001953). public_beat_claim=false. is_general_model=false.

Key numbers: pool_1a_v124_6sp_acc=0.3917777777777778, pool_1a_v123_ctrl_6sp_acc=0.2768611111111111, pool_1a_gdn_6sp_acc=0.38811111111111113, pool_1a_v124_vs_gdn_4k32k_diff=0.012444444444444452, pool_1a_v124_vs_gdn_4k32k_p=0.0546875, pool_1a_beta_diff_mean=0.4208056293507588, pool_1a_beta_ge_015_count=10, pool_1b_v124_6sp_acc=0.41322222222222227, pool_1b_v124_16k_acc=0.3323333333333334, pool_1b_v124_32k_acc=0.29166666666666663, pool_1b_4m_vs_250k_6sp_diff=0.021444444444444412, pool_1b_4m_vs_250k_6sp_p=0.001953125, pool_1b_4m_vs_250k_5sp_diff=0.02246666666666667, pool_1b_vs_gdn_6sp_diff=0.015249999999999958, pool_1b_vs_gdn_6sp_p=0.001953125, pool_1b_beta_diff_mean=0.44795330377971787, pool_1b_beta_ge_015_count=10, pool_1c_core_test_comp=0.1853858199452813, pool_1c_j2_ref_test_comp=0.3593605846695799, pool_1c_gdn_test_comp=0.21880129892535907, pool_1c_diff_vs_j2=-0.17397476472429857, pool_1c_diff_vs_gdn=-0.03341547898007774, pool_1c_p_vs_gdn=0.001953125, pool_1c_min_eig_worst=0.2999995946884155, public_beat_claim=False, is_general_model=False.

| Arm | Verdict | Note |
|---|---|---|
| Gate 1A (Pool 1A S_250k BABILong 0k..32k, N=10) | FAIL | Beats v123-Control/CTF/LastMention-comp/GDN-NLL (p=0.001953) & 4k..32k +0.0124>=-0.015, but fails strict p<=0.05 vs GDN acc (p=0.0547..0.4922) & 32k<LastMention |
| Gate 1B (Pool 1B L_4M BABILong 0k..32k + 4M > 250k Scaling, N=10) | PASS | 10/10 beta_diff>=0.15 (+0.4480), 4M>250k p=0.001953, 16k=0.3323 & 32k=0.2917 beat both GDN (p=0.001953) & 0p-LastMention (p=0.001953) |
| Gate 1C (Pool 1C Core_88k StateBench S1..S4 + 2A, N=10) | FAIL | min_eig=0.3000>=0.25 PASS, yet Core=0.1854 trails J2-Ref=0.3594 (-0.1740, p=0.001953) & GDN=0.2188 (-0.0334, p=0.001953) |

Code: `python/imm_v1_24_stack/models_1_24.py` 288-1152 `IMMStackedCabinetLayerV124 / IMMStackedV124Model / IMMCoreV124Model / build_v124_model` (cursor/v1.24-ringless-gated-decay-stack); `python/imm_v1_24_stack/micro_pools_1_24.py` 362-1306 `run_pool_seed / _run_pool_1c_core_seed / aggregate_pool` (cursor/v1.24-ringless-gated-decay-stack).

Links: branch `cursor/v1.24-ringless-gated-decay-stack`. store `docs/v1.24-ringless-gated-decay-stack-atlas.md`, `VERIFY_V1_24.md`, `public/data/verify_v1_24_1_micropool.json`, `public/data/v1_24_stack/micro_pool_1A_summary.json`, `public/data/v1_24_stack/micro_pool_1B_summary.json`, `public/data/v1_24_stack/micro_pool_1C_summary.json`.

#### Stage 1.24.1-Kill-Switch-1-Audit — Agent-V Independent Micro-Pool Audit & Hard Stop (Stages 2 & 3 Skipped)

**FAIL**. Verify: VERIFIED_CLEAN. Version: `1.24.1`.

Independent Agent-V audit (verify_v1_24_1_micropool.py) across all 37 JSONs (30 main seeds 51..60 + 3 repeats + 3 summaries + napkin_probes_1_24.json): POST_POOL_AUDIT=VERIFIED_CLEAN (failures=0, max_recompute_err=0.0 across 960 summary leaves, exact 2^10 Wilcoxon agreement 38/38, repeat_gap_strict_max=0.0, repeat_gap_builder_max=0.0, 370/370 baseline SHA-256 manifest intact, 0 kernel / 0 models AST violations across 7 files, live dual-GPU parity PASS on cuda:0 RTX 5070 & cuda:1 RTX 3060, nan_inf_count=0, oom_hits=0, future_peek_max=0.0, y_test_scramble_gap=0.0, O(1)=6,656 B [1A/1C] & 26,624 B [1B]). Funnel promotion gates score Gate 1A=FAIL, Gate 1B=PASS, Gate 1C=FAIL -> stage2_3_unlocked=false, funnel_decision=KILL_SWITCH_1_HARD_STOP. Preserves v1.22 (#142/#143) & v1.23 (#144/#145) OPEN controls. public_beat_claim=false. is_general_model=false.

Key numbers: post_pool_audit_failures=0, max_recompute_err=0.0, summary_leaves_compared=960, wilcoxon_impl_checks=38, wilcoxon_impl_mismatches=0, repeat_gap_strict_max=0.0, repeat_gap_builder_max=0.0, baseline_verified=370, baseline_expected=370, ast_violations=0, nan_inf_count=0, oom_hits=0, future_peek_max=0.0, y_test_scramble_gap=0.0, stage2_3_unlocked=False, public_beat_claim=False, is_general_model=False.

| Arm | Verdict | Note |
|---|---|---|
| Kill-Switch 1 Promotion Gate (1A=FAIL, 1B=PASS, 1C=FAIL) | FAIL | stage2_3_unlocked=False, funnel_decision=KILL_SWITCH_1_HARD_STOP; Stages 2 & 3 skipped without post-hoc rescue |
| Agent-V Independent Audit (960 leaves, 38/38 Wilcoxon, Dual-GPU Parity, 370/370 Manifest) | VERIFIED | VERIFIED_CLEAN: failures=0, max_recompute_err=0.0, repeat_gap=0.0, 0 AST violations, 0 NaN/Inf/OOM |

Code: `python/verify_v1_24_1_micropool.py` 1-1303 `Agent-V independent micro-pool, dual-GPU parity & Kill-Switch 1 audit (960 leaves, 38/38 Wilcoxon)` (cursor/v1.24-ringless-gated-decay-stack).

Links: branch `cursor/v1.24-ringless-gated-decay-stack`. store `docs/v1.24-ringless-gated-decay-stack-atlas.md`, `VERIFY_V1_24.md`, `public/data/verify_v1_24_1_micropool.json`.

#### Stage 1.25:0-Homotopy-Probes-8Warp-CUDA — Stage 0 Napkin Probes 1, 2, 3A, 3B, 4 & Dual-GPU 8-Warp Parity

**PASS**. Verify: VERIFIED_CLEAN. Version: `1.25:0`.

Stage 0 Napkin Probes 1, 2, 3A, 3B, 4 (napkin_probes_1_25.json, all_probes_passed=true) + live dual-GPU 8-warp IEEE FP32 CUDA parity (persistent_cabinet_v125_cuda.py, blockDim.x=256, ckpt_stride=16, 3328 B/head/layer, fwd_smem=12224B, bwd_smem=20384B, 0B no_grad ckpt): Probe 1 PASS (T=4096 no-op drift 0.0 at beta=0 and 0.002429 at beta=1e-5, min_eig_lam=0.300000, q_eff_ortho_max_err=9.537e-07); Probe 2 PASS (all 7 homotopy grad channels nonzero, width spreads 3.04%..10.62% across 250k..10M, 0 saturated heads, 0/1000 locked); Probe 3A PASS (two-entity sparse best_val_acc=0.96875 in 100 steps); Probe 3B PASS (dense non-abelian S_3 8-hop best_val_acc=0.8672 in 315 steps; Core_88k L_cab=2 0.8086 vs L_cab=1 0.5508); Probe 4 PASS (O(1) bytes 6,656 B [Core_88k], 13,312 B [S_250k], 26,624 B [M_1M], 39,936 B [L_4M], 53,248 B [XL_10M], byte_diff=0, future_peek_max=0.0, repeat_diff=0.0, L4M 32k B1=128.53ms/q = 2.99x speedup vs v1.24); Dual-GPU parity PASS across 9 cases on cuda:0 RTX 5070 (max_fwd=3.28e-07, max_rel=9.44e-06, min_cos=1.00000000, repeat_diff=0.0) and cuda:1 RTX 3060 (max_fwd=3.28e-07, max_rel=9.23e-06, min_cos=1.00000000, repeat_diff=0.0). public_beat_claim=false. is_general_model=false.

Key numbers: all_probes_passed=True, probe1_zero_noop_drift=0.0, probe1_1e5_noop_drift=0.002429113257676363, probe1_min_eig_lam=0.30000001192092896, probe1_q_eff_ortho_max_err=9.5367431640625e-07, probe2_max_spread_pct=10.621342190563714, probe2_locked_total=0, probe3a_best_val_acc=0.96875, probe3a_steps_to_gt_95=100, probe3b_best_val_acc=0.8671875, probe3b_steps_to_gt_80=315, probe4_o1_bytes_core_88k=6656, probe4_o1_bytes_s250k=13312, probe4_o1_bytes_l4m=39936, probe4_l4m_b1_ms_per_query=128.52816976374015, probe4_l4m_b1_speedup_vs_v124=2.9884499305175725, probe4_future_peek_max=0.0, gpu0_max_fwd_diff=3.2782554626464844e-07, gpu0_max_rel_grad_err=9.442488135697653e-06, gpu1_max_fwd_diff=3.2782554626464844e-07, gpu1_max_rel_grad_err=9.22553345913782e-06, o1_bytes_per_head_layer=3328, bwd_smem_bytes=20384, public_beat_claim=False, is_general_model=False.

| Arm | Verdict | Note |
|---|---|---|
| Stage 0 Napkin Probes 1, 2, 3A, 3B, 4 (No-Op, muP 250k..10M, 2-Entity, S_3 8-Hop, O(1)/32k 2.99x) | PASS | all_probes_passed=True; 0/1000 locked, S_3 8-hop 0.8672, L4M 32k B1=128.53ms/q (2.99x vs v1.24), future_peek=0.0, repeat_diff=0.0 |
| Dual-GPU 8-Warp IEEE FP32 CUDA Parity (RTX 5070 cuda:0 & RTX 3060 cuda:1) | PASS | 9 cases on cuda:0 (fwd=3.28e-07, rel=9.44e-06, cos=1.00000000) & cuda:1 (fwd=3.28e-07, rel=9.23e-06, cos=1.00000000), 0B no_grad ckpt, rep=0.0 |

Code: `python/imm_kernels/persistent_cabinet_v125_cuda.py` 1-1924 `persistent_cabinet_v125_autograd / reference_cabinet_v125_rollout / verify_kernel_parity_v125` (cursor/v1.25-unified-lie-homotopy-cabinet); `python/imm_v1_25_homotopy/napkin_probes_1_25.py` 1-945 `run_probe1_noop_persistence .. run_probe4_parity_o1_and_32k` (cursor/v1.25-unified-lie-homotopy-cabinet).

Links: branch `cursor/v1.25-unified-lie-homotopy-cabinet`. store `docs/v1.25-unified-lie-homotopy-atlas.md`, `VERIFY_V1_25_1.md`, `public/data/verify_v1_25_1_micropool.json`, `public/data/v1_25_homotopy/napkin_probes_1_25.json`.

#### Stage 1.25:1-Unified-Lie-Homotopy-MicroPools — N=10 Micro-Pools (1A S_250k, 1B L_4M, 1C Core_88k)

**FAIL**. Verify: VERIFIED_CLEAN. Version: `1.25:1`.

Stage 1 N=10 paired micro-pools (seeds 51..60 + 51_repeat, exact 2^10 Wilcoxon, beta_sparsity_weight=0.0): ALL THREE GATES FAIL. Gate 1A FAIL (S_250k BABILong 0k..32k): IMM-v125 6sp=0.3859+-0.0113 (5sp=0.3597) beats IMM-v123-Control (+0.0981, p=0.001953), CausalTF (+0.0385, p=0.001953), 0p-Majority (+0.1817, p=0.001953), 0p-LastMention (+0.0551, p=0.001953), and GDN 5sp Cal-NLL (-0.1456, p=0.009766), but fails 4k..32k acc vs GDN (-0.0071, p=0.105469) and 16k/32k vs 0p-LastMention (16k +0.0003 p=0.824219; 32k 0.2363 < 0.2533); g_eff_diff>0 in 10/10 seeds (+0.1381) while beta_diff>0 in only 5/10 (mean_beta_dist=0.6427). Gate 1B FAIL (L_4M BABILong 0k..32k + 4M>250k scaling): IMM-v125 L_4M 6sp=0.3907 (16k=0.2750, 32k=0.2383) fails 4M>250k scaling (5sp +0.0052 p=0.695312; 5sp Cal-NLL -0.0416 p=0.130859), trails GDN (5sp -0.0081 p=0.322266; 4k..32k -0.0146 p=0.375000) & 0p-LastMention at 32k (-0.0150, p=0.078125), and fails 1B(c) selectivity (beta_diff>=0.15 in 1/10, 5 negative, mean=+0.0308; g_eff_diff>=0.15 in 0/10, max=+0.1424). Gate 1C FAIL (Core_88k StateBench S1..S4+2A): IMM-v125-Core (0.2231+-0.0147) improves over v1.24-Core (0.1854) and passes min_eig>=0.25 (0.3000) & beats CausalTF (+0.0408, p=0.001953), yet trails J2-Ref (0.3594, diff=-0.1362, p=0.001953), is non-significant vs GDN (0.2188, +0.0043, p=0.375000), and collapses on 2A-2048 FQ (0.1920, slope=-0.0819 vs GDN -0.1394 p=0.001953). public_beat_claim=false. is_general_model=false.

Key numbers: pool_1a_v125_6sp_acc=0.3858611111111111, pool_1a_v125_5sp_acc=0.35973333333333335, pool_1a_v123_ctrl_6sp_acc=0.28633333333333333, pool_1a_gdn_6sp_acc=0.38811111111111113, pool_1a_vs_gdn_4k32k_diff=-0.007111111111111096, pool_1a_vs_gdn_4k32k_p=0.10546875, pool_1a_beta_diff_mean=0.10089040053245087, pool_1a_g_eff_diff_mean=0.1381395498590004, pool_1b_v125_6sp_acc=0.3906944444444444, pool_1b_v125_16k_acc=0.275, pool_1b_v125_32k_acc=0.23833333333333334, pool_1b_4m_vs_250k_5sp_diff=0.005199999999999988, pool_1b_4m_vs_250k_5sp_p=0.6953125, pool_1b_vs_gdn_5sp_diff=-0.008133333333333343, pool_1b_vs_gdn_5sp_p=0.322265625, pool_1b_beta_diff_mean=0.030820018864694237, pool_1b_beta_ge_015_count=1, pool_1b_g_eff_diff_mean=0.11991046936051249, pool_1b_g_eff_ge_015_count=0, pool_1c_core_test_comp=0.22312168952860043, pool_1c_j2_ref_test_comp=0.3593605846695799, pool_1c_gdn_test_comp=0.21880129892535907, pool_1c_causaltf_test_comp=0.18233592403548202, pool_1c_diff_vs_j2=-0.13623889514097948, pool_1c_diff_vs_gdn=0.004320390603241362, pool_1c_p_vs_gdn=0.375, pool_1c_2a_slope=-0.08191731770833334, pool_1c_min_eig_worst=0.29999956488609314, public_beat_claim=False, is_general_model=False.

| Arm | Verdict | Note |
|---|---|---|
| Gate 1A (Pool 1A S_250k BABILong 0k..32k, N=10) | FAIL | 1A(a) & 1A(d) PASS, but 1A(b) FAIL (4k..32k vs GDN -0.0071, p=0.1055) & 1A(c) FAIL (16k +0.0003 p=0.8242; 32k 0.2363 < 0.2533) |
| Gate 1B (Pool 1B L_4M BABILong 0k..32k + 4M > 250k Scaling, N=10) | FAIL | ALL sub-gates FAIL: 4M>250k 5sp +0.0052 (p=0.6953), trails GDN (-0.0081, p=0.3223) & 32k LastMention (-0.0150), beta_diff>=0.15 in 1/10 (5 neg), g_eff>=0.15 in 0/10 |
| Gate 1C (Pool 1C Core_88k StateBench S1..S4 + 2A, N=10) | FAIL | min_eig=0.3000>=0.25 PASS, yet Core=0.2231 trails J2-Ref=0.3594 (-0.1362, p=0.001953), ties GDN (+0.0043, p=0.3750), & 2A-2048 FQ collapses (0.1920, slope=-0.0819) |

Code: `python/imm_v1_25_homotopy/models_1_25.py` 314-1213 `IMMHomotopyCabinetLayerV125 / IMMUnifiedV125Model / IMMCoreV125Model / build_v125_model` (cursor/v1.25-unified-lie-homotopy-cabinet); `python/imm_v1_25_homotopy/micro_pools_1_25.py` 393-1340 `run_pool_seed / _run_pool_1c_core_seed / aggregate_pool` (cursor/v1.25-unified-lie-homotopy-cabinet).

Links: branch `cursor/v1.25-unified-lie-homotopy-cabinet`. store `docs/v1.25-unified-lie-homotopy-atlas.md`, `VERIFY_V1_25_1.md`, `public/data/verify_v1_25_1_micropool.json`, `public/data/v1_25_homotopy/micro_pool_1A_summary.json`, `public/data/v1_25_homotopy/micro_pool_1B_summary.json`, `public/data/v1_25_homotopy/micro_pool_1C_summary.json`.

#### Stage 1.25.1-Kill-Switch-1-Audit — Agent-V Independent Micro-Pool Audit & Hard Stop (Stage 2 Skipped)

**FAIL**. Verify: VERIFIED_CLEAN. Version: `1.25.1`.

Independent Agent-V audit (verify_v1_25_1_micropool.py) across all 37 JSONs (30 main seeds 51..60 + 3 repeats + 3 summaries + napkin_probes_1_25.json): POST_POOL_AUDIT=VERIFIED_CLEAN (failures=0, max_recompute_err=0.0 across 1,069 summary leaves, exact 2^10 Wilcoxon agreement 41/41, repeat_gap_strict_max=0.0, repeat_gap_builder_max=0.0, 370/370 baseline SHA-256 manifest intact, 0 kernel / 0 models AST violations across 8 files, structural_unification_passed=True, live dual-GPU parity PASS on cuda:0 RTX 5070 & cuda:1 RTX 3060, nan_inf_count=0, oom_hits=0, future_peek_max=0.0, y_test_scramble_gap=0.0, O(1)=13,312 B [1A], 39,936 B [1B], 6,656 B [1C]). Funnel promotion gates score Gate 1A=FAIL, Gate 1B=FAIL, Gate 1C=FAIL -> stage2_unlocked=false, funnel_decision=KILL_SWITCH_1_HARD_STOP (Stage 2 skipped). Preserves v1.22 (#142/#143), v1.23 (#144/#145), & v1.24 (#146/#147) OPEN controls. public_beat_claim=false. is_general_model=false.

Key numbers: post_pool_audit_failures=0, max_recompute_err=0.0, summary_leaves_compared=1069, wilcoxon_impl_checks=41, wilcoxon_impl_mismatches=0, repeat_gap_strict_max=0.0, repeat_gap_builder_max=0.0, baseline_verified=370, baseline_expected=370, ast_violations=0, structural_unification_passed=True, nan_inf_count=0, oom_hits=0, future_peek_max=0.0, y_test_scramble_gap=0.0, stage2_unlocked=False, public_beat_claim=False, is_general_model=False.

| Arm | Verdict | Note |
|---|---|---|
| Kill-Switch 1 Promotion Gate (1A=FAIL, 1B=FAIL, 1C=FAIL) | FAIL | stage2_unlocked=False, funnel_decision=KILL_SWITCH_1_HARD_STOP; Stage 2 skipped without post-hoc rescue |
| Agent-V Independent Audit (1,069 leaves, 41/41 Wilcoxon, Dual-GPU Parity, 370/370 Manifest) | VERIFIED | VERIFIED_CLEAN: failures=0, max_recompute_err=0.0, repeat_gap=0.0, 0 AST violations, unified=True, 0 NaN/Inf/OOM |

Code: `python/verify_v1_25_1_micropool.py` 1-1478 `Agent-V independent micro-pool, dual-GPU parity & Kill-Switch 1 audit (1,069 leaves, 41/41 Wilcoxon)` (cursor/v1.25-unified-lie-homotopy-cabinet).

Links: branch `cursor/v1.25-unified-lie-homotopy-cabinet`. store `docs/v1.25-unified-lie-homotopy-atlas.md`, `VERIFY_V1_25_1.md`, `public/data/verify_v1_25_1_micropool.json`.
#### Stage 1.26:0-J2-Lie-KV-MicroRing-Stage0 — Stage-0 Dual-GPU Parity, Napkin Probes 1A..5 & Hard Stop (Stages 1 & 2 Skipped)

**FAIL**. Verify: VERIFIED_CLEAN. Version: `1.26:0`.

Stage 0 Unified J2-Lie + KV-Drawer + R_local=4 Micro-Ring diagnostic (IMMUnifiedCabinetLayerV126 shared across Core_88k L_cab=1 [5,953 B] and S_250k..XL_10M L_cab=2 [23,812..95,248 B], b_beta_init=0.0, beta_sparsity_weight=0.005, p_ring_drop=0.5) & independent Agent-V audit (verify_v1_26_0_stage0.py: POST_STAGE0_AUDIT=VERIFIED_CLEAN, failures=0, 370/370 baseline SHA-256 intact, 0 AST violations across 8 files, structural_unification_passed=True, val_only_zero_test_access=True, 0 Stage-1/2 pool files). Dual-GPU IEEE FP32 CUDA parity PASS on cuda:0 RTX 5070 (Op1 fwd=7.63e-06, Op2 fwd=4.17e-07, J2 fwd=9.37e-06, 0 B no_grad ckpt, rep=0.0) & cuda:1 RTX 3060 (Op1 fwd=7.63e-06, Op2 fwd=4.17e-07, J2 fwd=9.37e-06, rep=0.0). Probe 1A PASS (T=4096 beta=0 drift 0.0, beta=1e-5 drift 0.002023, min_eig=0.3000); Probe 1B PASS (J2 beta=1.0 max_fwd=6.676e-06, rel_grad=9.473e-07); Probe 2 FAIL (init_beta_mean=0.3356 & 0/1000 locked, all 9 Op1 grad channels nonzero, but grads_512_tok_ok=False with kv_wk_grad_norms[0]=0.0 across all 4 tiers and width_pass=False with grad_norm_spread=13.68% & h_out_rms_spread=16.86%); Probe 3 PASS (5-tier non_emb in +-3%, o1_byte_diff=0, future_peek=0.0, L4M 32k B1=159.53 ms/q / B4=48.99 ms/q); Probe 4 FAIL (4A sparse 2-entity PASS 0.9531 in 170 steps, g_sum_sep=0.2961; 4B dense S_3 8-hop FAIL S_250k=0.3594 & Core_88k=0.2109 < 0.80); Probe 5 VAL-ONLY (seed=209) FAIL: Probe 5b S_250k BABILong PASS (val_short=0.5067 >= 0.480, beta_dist=0.0543 <= 0.20, beta_diff=+0.4876 >= +0.25), whereas Probe 5a Core_88k StateBench S1..S4 val_composite=0.2363 < 0.350 (S1=0.2699, S2=0.3509, S3=0.1992, S4=0.1250) triggered STAGE0_HARD_STOP (stage1_unlocked=False, Stages 1 & 2 skipped, ~3 GPU hours saved). Preserves PRs #142..#149 OPEN. public_beat_claim=false. is_general_model=false.

Key numbers: all_probes_passed=False, stage1_unlocked=False, probe1a_zero_noop_drift=0.0, probe1a_leak_max_drift=0.0020234098192304373, probe1a_min_eig_lam=0.30000001192092896, probe1b_max_fwd_diff=6.67572021484375e-06, probe1b_max_rel_grad_err=9.473100703871751e-07, probe2_init_beta_mean=0.3355654251426458, probe2_locked_total=0, probe2_grad_norm_spread_pct=13.684289297669508, probe2_h_out_rms_spread_pct=16.860834921587863, probe3_o1_bytes_core_88k=5953, probe3_o1_bytes_s250k=23812, probe3_o1_bytes_l4m=47624, probe3_l4m_32k_b1_ms_per_q=159.5289297401905, probe3_future_peek_max=0.0, probe4a_best_val_acc=0.953125, probe4a_g_sum_sep=0.2960890233516693, probe4b_s250k_best_val_acc=0.359375, probe4b_core88k_best_val_acc=0.2109375, probe5a_core88k_val_composite=0.23626679660043137, probe5b_s250k_val_short_acc=0.5066666666666667, probe5b_s250k_mean_beta_distractor=0.05431773094597509, probe5b_s250k_beta_diff=0.4876435661571154, baseline_verified=370, baseline_expected=370, ast_violations=0, post_stage0_audit_failures=0, public_beat_claim=False, is_general_model=False.

| Arm | Verdict | Note |
|---|---|---|
| Dual-GPU CUDA Kernel Parity (Op1 12 cases, Op2 10 cases, J2 beta=1.0 on RTX 5070 & RTX 3060) | PASS | cuda:0 RTX 5070 op1_fwd=7.63e-06, op2_fwd=4.17e-07, j2_fwd=9.37e-06, rep=0.0, nograd=0B; cuda:1 RTX 3060 op1_fwd=7.63e-06, op2_fwd=4.17e-07, j2_fwd=9.37e-06, rep=0.0 |
| Probe 1A & 1B (T=4096 No-Op Persistence & J2 beta=1.0 Limit) | PASS | 1A: beta=0 drift=0.0, beta=1e-5 drift=0.002023, min_eig=0.3000; 1B: fwd=6.68e-06 < 1e-5, rel=9.47e-07 < 1e-5, cos=0.99999988 |
| Probe 2 (muP Width-Invariance 250k..10M, 512-Tok Grads & 1,000-Init Sweep) | FAIL | Op1 grad channels=9/9 nonzero & 0/1000 locked (mean=0.3356), yet grads_512_tok_ok=False (kv_wk[0]=0.0 in all 4 tiers) & width_pass=False (grad_norm=13.68%, h_out_rms=16.86% >= 12%) |
| Probe 3 (5-Tier Iso-Param Parity, O(1) State Bytes & 32k Throughput) | PASS | 5-tier non_emb in +-3%, o1_byte_diff=0 (5,953..95,248 B), future_peek=0.0, repeat_diff=0.0, L4M 32k B1=159.53 ms/q (B4=48.99 ms/q) |
| Probe 4 (4A Sparse 2-Entity vs 4B Dense Non-Abelian S_3 8-Hop) | FAIL | 4A PASS (val_acc=0.9531 in 170 steps, g_sum_sep=+0.2961); 4B FAIL (S_250k=0.3594, Core_88k=0.2109 < 0.80, steps_to_gt_80=-1) |
| Probe 5a (Core_88k StateBench S1..S4 VAL-ONLY, seed=209 -> STAGE0_HARD_STOP) | FAIL | val_composite=0.2363 < 0.350 (S1=0.2699, S2=0.3509, S3=0.1992, S4=0.1250); triggered STAGE0_HARD_STOP (Stages 1 & 2 skipped, ~3 GPUh saved) |
| Probe 5b (S_250k BABILong val_short_haystack VAL-ONLY, seed=209) | PASS | val_short_acc=0.5067 >= 0.480 (val_0k=0.5583), mean_beta_distractor=0.0543 <= 0.20, beta_diff=+0.4876 >= +0.25 |
| Agent-V Independent Stage-0 Audit (370/370 Manifest, 0 AST Violations, Stage 1 & 2 Skipped) | VERIFIED | POST_STAGE0_AUDIT=VERIFIED_CLEAN (failures=0, 0 Stage-1/2 files, val_only_zero_test_access=True, stage1_unlocked=False, STAGE0_HARD_STOP) |

Code: `python/imm_kernels/persistent_cabinet_v126_cuda.py` 383-4906 `reference_cabinet_v126_rollout / persistent_cabinet_v126_autograd / micro_ring_v126_autograd / verify_kernel_parity_v126` (cursor/v1.26-j2-lie-kv-unification); `python/imm_v1_26_unify/models_1_26.py` 471-1470 `MicroRingHeadBlockV126 / IMMUnifiedCabinetLayerV126 / IMMUnifiedV126Model / IMMCoreV126Model / build_v126_model` (cursor/v1.26-j2-lie-kv-unification); `python/imm_v1_26_unify/napkin_probes_1_26.py` 141-1189 `run_probe1a_noop_persistence .. run_probe5_val_only_benchmark` (cursor/v1.26-j2-lie-kv-unification); `python/verify_v1_26_0_stage0.py` 1-1073 `Agent-V independent Stage-0 audit & dual-GPU parity verifier` (cursor/v1.26-j2-lie-kv-unification).

Links: branch `cursor/v1.26-j2-lie-kv-unification`. store `docs/v1.26-j2-lie-kv-unification-atlas.md`, `VERIFY_V1_26.md`, `public/data/verify_v1_26_0_stage0.json`, `public/data/v1_26_unify/napkin_probes_1_26.json`.
#### Stage 1.27:0-Single-Kernel-J2-Assoc-Stage0 — Single-Kernel Parity, Napkin Probes 1A..5, Pathway Forensics & Hard Stop (Stages 1 & 2 Skipped)

**FAIL**. Verify: VERIFIED_CLEAN. Version: `1.27:0`.

Stage 0 Single-Kernel J2-Ref + 8-slot Cayley KV associative diagnostic (IMMUnifiedSingleKernelLayerV127 shared across Core_88k L_cab=1 [2,080 B] and S_250k..XL_10M L_cab=2 [8,320..33,280 B], Op2 absent, open-init b_a_head=0.20 + 0.75, alpha_kv_init=0.10, beta_sparsity_weight=0.003; rev_0=382.08s -> rev_1=384.22s, cumulative=766.30s / 900.0s) & independent Agent-V audit (verify_v1_27_0_stage0.py: POST_STAGE0_AUDIT=VERIFIED_CLEAN, failures=0, 370/370 baseline SHA-256 intact, 0 AST violations across 9 files, op2_absent=True, block_dim_x_256=True, shared_layer_unified=True, val_only_zero_test_access=True, 0 Stage-1/2 pool files). Dual-GPU IEEE FP32 CUDA parity PASS on cuda:0 RTX 5070 (fp64_fwd=2.027e-06, rel_grad=5.632e-06, 0 B no_grad ckpt, rep=0.0) & cuda:1 RTX 3060 (fp64_fwd=2.027e-06, rel_grad=5.632e-06, rep=0.0). Probe 1A PASS (T=4096 a=0 drift=0.0, a=1e-5 drift=0.002525, min_eig=0.4089); Probe 1B FAIL (a=1, alpha_kv=0, T=32: v_hat=5.215e-07, rel_grad=6.288e-07, cos=0.99999988, but lam_T=2.289e-05 > 1e-5); Probe 2 PASS (init_a=0.7003, 0/1000 locked, grads_step0_ok=True, spreads 1.27%/4.38%/9.25%/1.50% < 12%); Probe 3 FAIL (5-tier non_emb in +-3%, o1_byte_diff=0, future_peek=0.0, but L4M 32k B1=139.62 ms/q > 125 ms/q [B4=45.22 ms/q] vs GDN 18.27 ms/q); Probe 4 FAIL (4A sparse 2-ent+50 collapsed to best_val_acc=0.3281, a_sep=0.0054; 4B dense S_3 8-hop S_250k=0.4062, Core_88k=0.1875 < 0.80); Probe 5 VAL-ONLY (seed=209) FAIL: Probe 5a Core_88k StateBench val_composite=0.2452 < 0.350 (S1=0.2721, S2=0.3453, S3=0.2070, S4=0.1562; lie/kv RMS=6.070x, lie/kv_wk grad=55.78x) and Probe 5b S_250k BABILong val_short_acc=0.3550 < 0.485 (val_0k=0.4750, a_dist=0.4189 > 0.20, a_diff=+0.0358 < +0.25, lie/kv RMS=5.519x, max_slot_write_share=0.8295, dead_slots=0.50, write_retention_miss=0.0, read_composition_miss=1.0) triggered STAGE0_HARD_STOP (stage1_unlocked=False, Stages 1 & 2 skipped). Preserves PRs #142..#151 OPEN. public_beat_claim=false. is_general_model=false.

Key numbers: all_probes_passed=False, stage1_unlocked=False, cumulative_gpu_wall_s=766.295595114585, probe1a_zero_noop_drift=0.0, probe1a_leak_max_drift=0.002524581039324403, probe1a_min_eig_lam=0.4089279770851135, probe1b_max_fwd_diff=2.288818359375e-05, probe1b_max_rel_grad_err=6.288223062256293e-07, probe2_init_a_mean=0.7003418649435044, probe2_locked_total=0, probe2_grad_norm_spread_pct=9.251693259284012, probe2_h_out_rms_spread_pct=1.4959167927455992, probe3_o1_bytes_core_88k=2080, probe3_o1_bytes_s250k=8320, probe3_o1_bytes_l4m=16640, probe3_l4m_32k_b1_ms_per_q=139.62187396828085, probe3_future_peek_max=0.0, probe4a_best_val_acc=0.328125, probe4a_a_sep=0.005421042442321777, probe4b_s250k_best_val_acc=0.40625, probe4b_core88k_best_val_acc=0.1875, probe5a_core88k_val_composite=0.24516517240324848, probe5a_lie_to_kv_rms_ratio=6.069652916824195, probe5b_s250k_val_short_acc=0.355, probe5b_s250k_mean_a_distractor=0.4189005612495518, probe5b_s250k_a_diff=0.03576964738145838, probe5b_s250k_dead_slots_frac=0.5, probe5b_s250k_max_slot_write_share=0.8294886361565801, probe5b_s250k_read_comp_miss_frac=1.0, baseline_verified=370, baseline_expected=370, ast_violations=0, post_stage0_audit_failures=0, public_beat_claim=False, is_general_model=False.

| Arm | Verdict | Note |
|---|---|---|
| Dual-GPU CUDA Kernel & Model Parity (FP64, J2 a=1, S_250k & Core_88k on RTX 5070 & RTX 3060) | PASS | cuda:0 RTX 5070 fp64_fwd=2.027e-06, rel_grad=5.632e-06, rep=0.0, nograd=0B; cuda:1 RTX 3060 fp64_fwd=2.027e-06, rel_grad=5.632e-06, rep=0.0 |
| Probe 1A (T=4096 No-Op Persistence) | PASS | a=0 drift=0.0, a=1e-5 drift=0.002525 < 0.005, min_eig=0.4089 >= 0.30 |
| Probe 1B (J2 a=1, alpha_kv=0 Limit, T=32) | FAIL | v_hat=5.22e-07, rel_grad=6.29e-07, cos=0.99999988, but lam_T=2.289e-05 > 1e-5 |
| Probe 2 (muP Width-Invariance 250k..10M, Step-0 Grads & 1,000-Init Sweep) | PASS | init_a=0.7003, 0/1000 locked, grads_step0_ok=True, spreads 1.27%/4.38%/9.25%/1.50% < 12% |
| Probe 3 (5-Tier Iso-Param Parity, O(1) State Bytes & 32k Throughput) | FAIL | 5-tier non_emb in +-3%, o1_byte_diff=0 (2,080..33,280 B), future_peek=0.0, rep=0.0, but L4M 32k B1=139.62 ms/q > 125 ms/q (B4=45.22 ms/q) |
| Probe 4 (4A Sparse 2-Entity vs 4B Dense Non-Abelian S_3 8-Hop) | FAIL | 4A FAIL (best_val_acc=0.3281, a_sep=0.0054); 4B FAIL (S_250k=0.4062, Core_88k=0.1875 < 0.80) |
| Probe 5a (Core_88k StateBench S1..S4 VAL-ONLY, seed=209 -> STAGE0_HARD_STOP) | FAIL | val_composite=0.2452 < 0.350 (S1=0.2721, S2=0.3453, S3=0.2070, S4=0.1562); lie/kv_rms=6.070x, alpha_kv=0.1157, dead_slots=0.0 |
| Probe 5b (S_250k BABILong val_short_haystack VAL-ONLY, seed=209 -> STAGE0_HARD_STOP) | FAIL | val_short=0.3550 < 0.485 (val_0k=0.4750), a_dist=0.4189 > 0.20, a_diff=+0.0358 < +0.25; dead_slots=0.50, max_write_share=0.8295, read_comp_miss=1.0 |
| Agent-V Independent Stage-0 Audit (370/370 Manifest, 0 AST Violations, Stage 1 & 2 Skipped) | VERIFIED | POST_STAGE0_AUDIT=VERIFIED_CLEAN (failures=0, 0 Stage-1/2 files, val_only_zero_test_access=True, stage1_unlocked=False, STAGE0_HARD_STOP) |

Code: `python/imm_kernels/persistent_cabinet_v127_cuda.py` 80-4867 `reference_cabinet_v127_rollout / persistent_cabinet_v127_autograd / check_ast_zero_scaffold_v127 / verify_kernel_parity_v127` (cursor/v1.27-single-kernel-j2-assoc); `python/imm_v1_27_single/models_1_27.py` 219-1373 `IMMUnifiedSingleKernelLayerV127 / IMMUnifiedV127Model / IMMCoreV127Model / build_v127_model` (cursor/v1.27-single-kernel-j2-assoc); `python/imm_v1_27_single/diagnostics_1_27.py` 46-550 `extract_babilong_diagnostics_v127 / extract_core_diagnostics_v127 / probe_grad_rms_babilong_v127 / probe_grad_rms_core_v127` (cursor/v1.27-single-kernel-j2-assoc); `python/imm_v1_27_single/napkin_probes_1_27.py` 125-1332 `run_probe1a_noop_persistence .. run_probe5b_s250k_val / append_revision_ledger` (cursor/v1.27-single-kernel-j2-assoc); `python/verify_v1_27_0_stage0.py` 1-842 `Independent Stage-0 audit (C1..C4) & dual-GPU parity verifier` (cursor/v1.27-single-kernel-j2-assoc).

Links: branch `cursor/v1.27-single-kernel-j2-assoc`. store `docs/v1.27-single-kernel-j2-assoc-atlas.md`, `VERIFY_V1_27.md`, `public/data/verify_v1_27_0_stage0.json`, `public/data/v1_27_single_kernel/napkin_probes_1_27.json`, `public/data/v1_27_single_kernel/stage0_revision_ledger.json`.
#### Stage 1.28:0-Serial-KV-J2-Single-Kernel-Stage0 — Serial KV->W_kv2lie->J2 Parity, Napkin Probes 1A..5, 3-Bucket Forensics & Hard Stop (Stages 1 & 2 Skipped)

**FAIL**. Verify: VERIFIED_CLEAN. Version: `1.28:0`.

Stage 0 Serial KV->W_kv2lie->J2-Ref single-kernel diagnostic (IMMSerialSingleKernelLayerV128 shared across Core_88k L_cab=1 [2,084 B] and S_250k..XL_10M L_cab=2 [8,336..33,344 B], Op2 absent, Fix 1 g_wa_init=1.35 + b_a_head_init=0.0 + 0.15 [Core ba3.0], Fix 2 Phase-pointer Cayley KV theta_rho=0.75/kappa_ptr=1.5/gamma_rot_bias=0.10 + W_kv2lie, Fix 3 balanced 1:1 HeadRMSNorm readout + res0.75; rev_0=389.37s -> rev_1=360.54s, cumulative=749.91s / 900.0s) & independent Agent-V audit (verify_v1_28_0_stage0.py: POST_STAGE0_AUDIT=VERIFIED_CLEAN, failures=0, 370/370 baseline SHA-256 intact, 0 AST violations across 8 files, op2_absent=True, block_dim_x_256=True, shared_layer_unified=True, val_only_zero_test_access=True, 0 Stage-1/2 pool files). Dual-GPU IEEE FP32 CUDA parity PASS on cuda:0 RTX 5070 (fp64_fwd=3.278e-06, rel_grad=1.072e-05, 0 B no_grad ckpt, rep=0.0) & cuda:1 RTX 3060 (fp64_fwd=3.278e-06, rel_grad=7.392e-06, rep=0.0). Probe 1A FAIL (T=4096 a=0 drift=0.0, a=1e-5 V_mem leak=0.007041 >= 0.005, min_eig=0.8831); Probe 1B PASS (J2 a=1, W_kv2lie=0, T=32: v_hat=5.215e-07, mu_T=7.153e-07, lam_rel=2.116e-06, rel_grad=6.288e-07, cos=0.99999988); Probe 2 FAIL (init_a=0.5356, 0/1000 locked, grads_step0_ok=True, but grad_norm_w_a spread=25.93% >= 12%); Probe 3 PASS (5-tier non_emb in +-3%, o1_byte_diff=0 [2,084..33,344 B], future_peek=0.0, L4M 32k B1=137.97 ms/q <= 140 [B4=43.99 ms/q <= 48]); Probe 4 FAIL (4A sparse 2-ent+50 best_val_acc=0.3984, a_sep=-0.2279; 4B dense S_3 8-hop Core_88k=0.8828 PASS vs S_250k=0.7070 < 0.80 FAIL); Probe 5 VAL-ONLY (seed=209) FAIL: Probe 5a Core_88k StateBench val_composite=0.3342 < 0.350 (S1=0.2867, S2=0.4094, S3=0.5156, S4=0.1250; a_fact=0.9731, a_dist=0.9737, lie/kv_rms=1.2608x, kv2lie_rms=0.1340) and Probe 5b S_250k BABILong cleared val_short_acc=0.4867 >= 0.485 (val_0k=0.5583), a_dist=0.0843 <= 0.20, and a_diff=+0.3410 >= +0.25, yet failed dead_slots_frac=0.34375 > 0.125 (max_slot_write_share=0.6272, 3-bucket n_err=308/600: unwritten=0.1721, collision_smear=0.7760, isolated_readout=0.0519), triggering STAGE0_HARD_STOP (stage1_unlocked=False, Stages 1 & 2 skipped). Preserves PRs #142..#153 OPEN. public_beat_claim=false. is_general_model=false.

Key numbers: all_probes_passed=False, stage1_unlocked=False, cumulative_gpu_wall_s=749.906417230377, probe1a_zero_noop_drift=0.0, probe1a_leak_max_drift=0.007041120436042547, probe1a_min_eig_lam=0.8830760717391968, probe1b_lam_rel=2.115964889526367e-06, probe1b_max_rel_grad_err=6.288223062256293e-07, probe2_init_a_mean=0.5355581679642201, probe2_locked_total=0, probe2_grad_norm_spread_pct=25.934843100820398, probe2_h_out_rms_spread_pct=3.90163420075154, probe3_o1_bytes_core_88k=2084, probe3_o1_bytes_s250k=8336, probe3_o1_bytes_l4m=16672, probe3_l4m_32k_b1_ms_per_q=137.97126547433436, probe3_l4m_32k_b4_ms_per_q=43.98579649569001, probe3_future_peek_max=0.0, probe4a_best_val_acc=0.3984375, probe4a_a_sep=-0.22791671752929688, probe4b_s250k_best_val_acc=0.70703125, probe4b_core88k_best_val_acc=0.8828125, probe5a_core88k_val_composite=0.3341911467019033, probe5a_val_s1=0.2867056245434624, probe5a_val_s2=0.40943396226415096, probe5a_val_s3=0.515625, probe5a_val_s4=0.125, probe5a_lie_to_kv_rms_ratio=1.2607720628025925, probe5a_kv_to_lie_coupling_rms=0.13403554636459925, probe5b_s250k_val_short_acc=0.4866666666666667, probe5b_s250k_mean_a_distractor=0.0842879099456265, probe5b_s250k_a_diff=0.3409759490708104, probe5b_s250k_dead_slots_frac=0.34375, probe5b_s250k_max_slot_write_share=0.6272487688374996, probe5b_s250k_err_unwritten_or_evicted_frac=0.17207792207792208, probe5b_s250k_err_slot_collision_smear_frac=0.775974025974026, probe5b_s250k_err_isolated_readout_miss_frac=0.05194805194805195, baseline_verified=370, baseline_expected=370, ast_violations=0, post_stage0_audit_failures=0, public_beat_claim=False, is_general_model=False.

| Arm | Verdict | Note |
|---|---|---|
| Dual-GPU CUDA Kernel & Model Parity (FP64, J2 a=1, S_250k & Core_88k on RTX 5070 & RTX 3060) | PASS | cuda:0 RTX 5070 fp64_fwd=3.278e-06, rel_grad=1.072e-05, rep=0.0, nograd=0B; cuda:1 RTX 3060 fp64_fwd=3.278e-06, rel_grad=7.392e-06, rep=0.0 |
| Probe 1A (T=4096 No-Op Persistence) | FAIL | a=0 drift=0.0, min_eig=0.8831 >= 0.30, but a=1e-5 V_mem leak=0.007041 >= 0.005 |
| Probe 1B (J2 a=1, W_kv2lie=0 Limit, T=32) | PASS | v_hat=5.215e-07, mu_T=7.153e-07, lam_rel=2.116e-06, rel_grad=6.288e-07, cos=0.99999988 |
| Probe 2 (muP Width-Invariance 250k..10M, Step-0 Grads & 1,000-Init Sweep) | FAIL | init_a=0.5356, 0/1000 locked, grads_step0_ok=True, spreads 3.19%/1.94%/3.90%, but grad_norm_w_a=25.93% >= 12% |
| Probe 3 (5-Tier Iso-Param Parity, O(1) State Bytes & 32k Throughput) | PASS | 5-tier non_emb in +-3%, o1_byte_diff=0 (2,084..33,344 B), future_peek=0.0, rep=0.0, L4M 32k B1=137.97 ms/q <= 140 (B4=43.99 ms/q <= 48) |
| Probe 4 (4A Sparse 2-Entity vs 4B Dense Non-Abelian S_3 8-Hop) | FAIL | 4A FAIL (best_val_acc=0.3984, a_sep=-0.2279); 4B Core_88k PASS (0.8828 > 0.80) vs S_250k FAIL (0.7070 < 0.80) |
| Probe 5a (Core_88k StateBench S1..S4 VAL-ONLY, seed=209 -> STAGE0_HARD_STOP) | FAIL | val_composite=0.3342 < 0.350 (S1=0.2867, S2=0.4094, S3=0.5156, S4=0.1250); lie/kv_rms=1.2608x, kv2lie_rms=0.1340, a_fact=0.9731/a_dist=0.9737 |
| Probe 5b (S_250k BABILong val_short_haystack VAL-ONLY, seed=209 -> STAGE0_HARD_STOP) | FAIL | val_short=0.4867 >= 0.485 (val_0k=0.5583), a_dist=0.0843 <= 0.20, a_diff=+0.3410 >= +0.25 PASS, but dead_slots=0.34375 > 0.125 (max_write_share=0.6272, collision_smear=0.7760) |
| Agent-V Independent Stage-0 Audit (370/370 Manifest, 0 AST Violations, Stage 1 & 2 Skipped) | VERIFIED | POST_STAGE0_AUDIT=VERIFIED_CLEAN (failures=0, 0 Stage-1/2 files, val_only_zero_test_access=True, stage1_unlocked=False, STAGE0_HARD_STOP) |

Code: `python/imm_kernels/persistent_cabinet_v128_cuda.py` 502-4912 `reference_cabinet_v128_rollout / persistent_cabinet_v128_autograd / check_ast_zero_scaffold_v128 / verify_kernel_parity_v128` (cursor/v1.28-serial-kv-j2-single-kernel); `python/imm_v1_28_serial/models_1_28.py` 250-1360 `IMMSerialSingleKernelLayerV128 / IMMSerialV128Model / IMMCoreV128Model / build_v128_model` (cursor/v1.28-serial-kv-j2-single-kernel); `python/imm_v1_28_serial/diagnostics_1_28.py` 176-586 `extract_babilong_diagnostics_v128 / extract_core_diagnostics_v128 / probe_grad_rms_babilong_v128 / probe_grad_rms_core_v128` (cursor/v1.28-serial-kv-j2-single-kernel); `python/imm_v1_28_serial/napkin_probes_1_28.py` 125-1288 `run_probe1a_noop_persistence .. run_probe5b_s250k_val / append_revision_ledger` (cursor/v1.28-serial-kv-j2-single-kernel); `python/verify_v1_28_0_stage0.py` 1-979 `Independent Stage-0 audit (C1..C4) & dual-GPU parity verifier` (cursor/v1.28-serial-kv-j2-single-kernel).

Links: branch `cursor/v1.28-serial-kv-j2-single-kernel`. store `docs/v1.28-serial-kv-j2-single-kernel-atlas.md`, `VERIFY_V1_28.md`, `public/data/verify_v1_28_0_stage0.json`, `public/data/v1_28_serial_kernel/napkin_probes_1_28.json`, `public/data/v1_28_serial_kernel/stage0_revision_ledger.json`.
#### Stage 1.29:0-Fire-Marshal-Occupancy-Clicker-Stage0 — Fire-Marshal Backpressure + VIP Shielding Parity, Napkin Probes 1A..5, 3-Bucket Forensics & Hard Stop (Stages 1 & 2 Skipped)

**FAIL**. Verify: VERIFIED_CLEAN. Version: `1.29:0`.

Stage 0 Fire-Marshal Occupancy Clicker + VIP Booth Shielding + Turnover Decay single-kernel diagnostic (IMMMarshalSingleKernelLayerV129 shared across Core_88k L_cab=1 [2,116 B] and S_250k..XL_10M L_cab=2 [8,464..33,856 B], Op2 absent, c_marshal_init=3.50, kappa_marshal_init=1.20, gamma_vip_init=1.50, b_open_init=0.25, z_patron_offset=0.70, g_wa_init=1.20, w_a_head std=0.55; rev_0=328.67s -> rev_1=326.65s -> rev_2=230.86s, cumulative=886.19s / 900.0s) & independent Agent-V audit (verify_v1_29_0_stage0.py: POST_STAGE0_AUDIT=VERIFIED_CLEAN, failures=0, 370/370 baseline SHA-256 intact, 0 kernel/model AST violations, op2_absent=True, block_dim_x_256=True, shared_layer_unified=True, val_only_zero_test_access=True, 0 Stage-1/2 pool files). Dual-GPU IEEE FP32 CUDA parity PASS on cuda:0 RTX 5070 (fp64_fwd=1.132e-06, rel_grad=1.907e-05, 0 B no_grad ckpt, rep=0.0) & cuda:1 RTX 3060 (fp64_fwd=1.132e-06, rel_grad=1.737e-05, rep=0.0). Probe 1A PASS (T=4096 a=0 drift=0.0, a=1e-5 V_mem leak=1.909e-08 < 0.005, min_eig=0.8622, occ_in_0_1=True); Probe 1B PASS (J2 a=1, W_kv2lie=0, T=32: v_hat=5.215e-07, mu_T=7.153e-07, lam_rel=2.116e-06, rel_grad=6.180e-07, cos=0.99999994); Probe 2 FAIL (init_a=0.4775, 0/1000 locked, grads_step0_ok=True, spreads 7.46%/4.74%/5.83%, but grad_norm_w_a spread=19.49% >= 12%); Probe 3 FAIL (5-tier non_emb in +-3%, o1_byte_diff=0 [2,116..33,856 B], future_peek=0.0, L4M 32k B4=45.13 ms/q <= 50, yet B1=145.73 ms/q > 145); Probe 4 FAIL (4A sparse 2-ent+50 best_val_acc=0.3516, a_sep=-0.1035, vip_fact=0.2452 > vip_dist=0.1515; 4B dense S_3 8-hop PASS S_250k=0.8047 & Core_88k=0.8516); Probe 5 VAL-ONLY (seed=209) FAIL: Probe 5a Core_88k StateBench val_composite=0.3362 < 0.350 (S1=0.2885, S2=0.5094, S3=0.3750, S4=0.1719; occ_total=2.855, backpressure_p=0.386, corpus_dead=0.0, per_trace_active=1.0) and Probe 5b S_250k BABILong cleared val_short_acc=0.5033 >= 0.485 (val_0k=0.5317), a_diff=+0.2976 >= +0.25, corpus_dead_slots_frac=0.0 <= 0.125 (write_entropy=0.9150, per_trace_active=0.9990, vip_fact=0.7602 > vip_dist=0.5377, unwritten=0.0), yet failed mean_a_distractor=0.5915 > 0.20 (occ_total=2.253, backpressure_p=0.303, 3-bucket n_err=298/600: unwritten=0.0, collision_smear=0.9765, isolated_readout=0.0235, sum=1.0), triggering STAGE0_HARD_STOP (stage1_unlocked=False, Stages 1 & 2 skipped). Preserves PRs #142..#155 OPEN. public_beat_claim=false. is_general_model=false.

Key numbers: all_probes_passed=False, stage1_unlocked=False, cumulative_gpu_wall_s=886.1863324064761, probe1a_zero_noop_drift=0.0, probe1a_leak_max_drift=1.909036839720102e-08, probe1a_min_eig_lam=0.8622182011604309, probe1b_lam_rel=2.115964889526367e-06, probe1b_max_rel_grad_err=6.179543561302125e-07, probe2_init_a_mean=0.47746131965517996, probe2_locked_total=0, probe2_grad_norm_spread_pct=19.485581385931162, probe2_h_out_rms_spread_pct=5.826551806239997, probe3_o1_bytes_core_88k=2116, probe3_o1_bytes_s250k=8464, probe3_o1_bytes_l4m=16928, probe3_l4m_32k_b1_ms_per_q=145.73344471864402, probe3_l4m_32k_b4_ms_per_q=45.13443150790408, probe3_future_peek_max=0.0, probe4a_best_val_acc=0.3515625, probe4a_a_sep=-0.10347440838813782, probe4b_s250k_best_val_acc=0.8046875, probe4b_core88k_best_val_acc=0.8515625, probe5a_core88k_val_composite=0.3362101843206031, probe5a_val_s1=0.2885317750182615, probe5a_val_s2=0.5094339622641509, probe5a_val_s3=0.375, probe5a_val_s4=0.171875, probe5a_occ_total_mean=2.855170585892417, probe5a_backpressure_p_mean=0.38562309916821935, probe5b_s250k_val_short_acc=0.5033333333333333, probe5b_s250k_mean_a_distractor=0.5915079313110102, probe5b_s250k_a_diff=0.29756244496182516, probe5b_s250k_corpus_dead_slots_frac=0.0, probe5b_s250k_per_trace_active_slots_mean=0.9990104166666667, probe5b_s250k_occ_total_mean=2.2533002516875666, probe5b_s250k_backpressure_p_mean=0.30319799425183, probe5b_s250k_vip_score_fact_mean=0.7601838787030294, probe5b_s250k_vip_score_distractor_mean=0.5377015776080933, probe5b_s250k_err_unwritten_or_evicted_frac=0.0, probe5b_s250k_err_slot_collision_smear_frac=0.9765100671140939, probe5b_s250k_err_isolated_readout_miss_frac=0.02348993288590604, baseline_verified=370, baseline_expected=370, ast_violations=0, post_stage0_audit_failures=0, public_beat_claim=False, is_general_model=False.

| Arm | Verdict | Note |
|---|---|---|
| Dual-GPU CUDA Kernel & Model Parity (FP64, Marshal Grads, J2 a=1, S_250k & Core_88k on RTX 5070 & RTX 3060) | PASS | cuda:0 RTX 5070 fp64_fwd=1.132e-06, rel_grad=1.907e-05, rep=0.0, nograd=0B; cuda:1 RTX 3060 fp64_fwd=1.132e-06, rel_grad=1.737e-05, rep=0.0 |
| Probe 1A (T=4096 No-Op Persistence) | PASS | a=0 drift=0.0 across all 7 states, a=1e-5 V_mem leak=1.909e-08 < 0.005, min_eig=0.8622 >= 0.30, occ_in_0_1=True |
| Probe 1B (J2 a=1, W_kv2lie=0 Limit, T=32) | PASS | v_hat=5.215e-07, mu_T=7.153e-07, lam_rel=2.116e-06, rel_grad=6.180e-07, cos=0.99999994 |
| Probe 2 (muP Width-Invariance 250k..10M, Step-0 Grads & 1,000-Init Sweep) | FAIL | init_a=0.4775, 0/1000 locked, grads_step0_ok=True, spreads 7.46%/4.74%/5.83%, but grad_norm_w_a=19.49% >= 12% |
| Probe 3 (5-Tier Iso-Param Parity, O(1) State Bytes & 32k Throughput) | FAIL | 5-tier non_emb in +-3%, o1_byte_diff=0 (2,116..33,856 B), future_peek=0.0, rep=0.0, L4M 32k B4=45.13 ms/q <= 50, but B1=145.73 ms/q > 145 |
| Probe 4 (4A Sparse 2-Entity vs 4B Dense Non-Abelian S_3 8-Hop) | FAIL | 4A FAIL (best_val_acc=0.3516, a_sep=-0.1035, vip_fact=0.2452 > vip_dist=0.1515); 4B PASS (S_250k=0.8047 in 255 steps, Core_88k=0.8516 in 375 steps) |
| Probe 5a (Core_88k StateBench S1..S4 VAL-ONLY, seed=209 -> STAGE0_HARD_STOP) | FAIL | val_composite=0.3362 < 0.350 (S1=0.2885, S2=0.5094, S3=0.3750, S4=0.1719); occ_total=2.855, backpressure_p=0.386, a_fact=0.7832/a_dist=0.7962 |
| Probe 5b (S_250k BABILong val_short_haystack VAL-ONLY, seed=209 -> STAGE0_HARD_STOP) | FAIL | val_short=0.5033 >= 0.485 (val_0k=0.5317), a_diff=+0.2976 >= +0.25, corpus_dead=0.0 <= 0.125, per_trace_active=0.9990 PASS, but a_dist=0.5915 > 0.20 (collision_smear=0.9765, unwritten=0.0) |
| Agent-V Independent Stage-0 Audit (370/370 Manifest, 0 AST Violations, Stage 1 & 2 Skipped) | VERIFIED | POST_STAGE0_AUDIT=VERIFIED_CLEAN (failures=0, 0 Stage-1/2 files, val_only_zero_test_access=True, stage1_unlocked=False, STAGE0_HARD_STOP) |

Code: `python/imm_kernels/persistent_cabinet_v129_cuda.py` 272-5408 `reference_cabinet_v129_rollout / persistent_cabinet_v129_autograd / check_ast_zero_scaffold_v129 / verify_kernel_parity_v129` (cursor/v1.29-fire-marshal-occupancy-clicker); `python/imm_v1_29_marshal/models_1_29.py` 255-1639 `IMMMarshalSingleKernelLayerV129 / IMMMarshalV129Model / IMMCoreV129Model / build_v129_model` (cursor/v1.29-fire-marshal-occupancy-clicker); `python/imm_v1_29_marshal/diagnostics_1_29.py` 153-797 `extract_babilong_diagnostics_v129 / extract_core_diagnostics_v129 / probe_grad_rms_babilong_v129 / probe_grad_rms_core_v129` (cursor/v1.29-fire-marshal-occupancy-clicker); `python/imm_v1_29_marshal/napkin_probes_1_29.py` 127-1409 `run_probe1a_noop_persistence .. run_probe5b_s250k_val / append_revision_ledger` (cursor/v1.29-fire-marshal-occupancy-clicker); `python/verify_v1_29_0_stage0.py` 1-790 `Independent Stage-0 audit (C1..C4) & dual-GPU parity verifier` (cursor/v1.29-fire-marshal-occupancy-clicker).

Links: branch `cursor/v1.29-fire-marshal-occupancy-clicker`. store `docs/v1.29-fire-marshal-occupancy-clicker-atlas.md`, `VERIFY_V1_29.md`, `public/data/verify_v1_29_0_stage0.json`, `public/data/v1_29_marshal_clicker/napkin_probes_1_29.json`, `public/data/v1_29_marshal_clicker/stage0_revision_ledger.json`.
#### Stage 1.30:0-Headcount-Clicker-Bar-Sink-Stage0 — True +1 Clicker + Standing-Room Bar Sink Parity, Napkin Probes 1A..5, 3-Bucket Forensics & Hard Stop (Stages 1 & 2 Skipped)

**FAIL**. Verify: VERIFIED_CLEAN. Version: `1.30:0`.

Stage 0 True +1 Headcount Occupancy Clicker + 9-Way Standing-Room Bar Sink (+0 B state) + muP Spherical Gate single-kernel diagnostic (IMMBarMarshalSingleKernelLayerV130 shared across Core_88k L_cab=1 [2,116 B] and S_250k..XL_10M L_cab=2 [8,464..33,856 B], Op2 absent, c_marshal_init=5.50, kappa_marshal_init=1.60, gamma_vip_init=2.20, eta_vip_init=1.50, b_bar_init=0.85, b_open_init=0.90, z_patron_offset=0.0, g_wa_init=1.35; rev_0=305.63s -> rev_1=277.86s -> rev_2=244.38s, cumulative=827.88s / 900.0s) & independent Agent-V audit (verify_v1_30_0_stage0.py: POST_STAGE0_AUDIT=VERIFIED_CLEAN, failures=0, 370/370 baseline SHA-256 intact, 0 kernel/model AST violations, op2_absent=True, block_dim_x_256=True, shared_layer_unified=True, val_only_zero_test_access=True, 0 Stage-1/2 pool files). Dual-GPU IEEE FP32 CUDA parity PASS on cuda:0 RTX 5070 (fp64_fwd=1.252e-06, rel_grad=1.703e-05, 0 B no_grad ckpt, rep=0.0) & cuda:1 RTX 3060 (fp64_fwd=1.252e-06, rel_grad=9.765e-06, rep=0.0). Probe 1A PASS (T=4096 a=0 drift=0.0, a=1e-5 V_mem leak=1.063e-08 < 0.005, min_eig=0.8619, occ_in_0_1=True); Probe 1B PASS (J2 a=1, W_kv2lie=0, T=32: v_hat=5.215e-07, mu_T=7.153e-07, lam_rel=2.116e-06, rel_grad=6.180e-07, cos=0.99999994); Probe 2 FAIL (init_a=0.4730, 0/1000 locked, grads_step0_ok=True, spreads 4.07%/2.27%/4.83%, but grad_norm_w_a spread=14.78% >= 12%); Probe 3 PASS (5-tier non_emb in +-3%, o1_byte_diff=0 [2,116..33,856 B], future_peek=0.0, RTX 3060 L4M 32k B1=142.44 ms/q <= 145, B4=44.26 ms/q <= 50); Probe 4 FAIL (4A sparse 2-ent+50 best_val_acc=0.2969, a_sep=+0.0926, bar_sink_fact=0.2344 < bar_sink_dist=0.3618; 4B dense S_3 8-hop Core_88k=0.8281 PASS vs S_250k=0.6602 FAIL); Probe 5 VAL-ONLY (seed=209) FAIL: Probe 5a Core_88k StateBench val_composite=0.2481 < 0.350 (S1=0.2798, S2=0.3962, S3=0.2383, S4=0.0781; occ_total=4.9529, backpressure_p=0.4747, a_diff=-0.2151, bar_sink_fact=0.3633/dist=0.3666, b_bar=0.8557, eta_vip=1.6710, corpus_dead=0.0, per_trace_active=1.0) and Probe 5b S_250k BABILong cleared a_diff=+0.3886 >= +0.25, corpus_dead_slots_frac=0.0 <= 0.125 (write_entropy=0.9952, per_trace_active=0.9956, bar_sink_share_fact=0.2511 vs bar_sink_share_distractor=0.4194, b_bar=0.6856, eta_vip=1.6969, vip_fact=0.5963 > vip_dist=0.3400, unwritten=0.0), yet failed val_short_acc=0.4767 < 0.485 (val_0k=0.4933) and mean_a_distractor=0.5260 > 0.20 (occ_total=3.0141, backpressure_p=0.0748, b_open=1.0758, 3-bucket n_err=314/600: unwritten=0.0, collision_smear=0.9586, isolated_readout=0.0414, sum=1.0), triggering STAGE0_HARD_STOP (stage1_unlocked=False, Stages 1 & 2 skipped). Preserves PRs #142..#157 OPEN. public_beat_claim=false. is_general_model=false.

Key numbers: all_probes_passed=False, stage1_unlocked=False, cumulative_gpu_wall_s=827.8757696670946, probe1a_zero_noop_drift=0.0, probe1a_leak_max_drift=1.0630359703611703e-08, probe1a_min_eig_lam=0.8618795871734619, probe1b_lam_rel=2.115964889526367e-06, probe1b_max_rel_grad_err=6.179543561302125e-07, probe2_init_a_mean=0.47302749839425084, probe2_locked_total=0, probe2_grad_norm_spread_pct=14.781578823206582, probe2_h_out_rms_spread_pct=4.8331309396375435, probe3_o1_bytes_core_88k=2116, probe3_o1_bytes_s250k=8464, probe3_o1_bytes_l4m=16928, probe3_l4m_32k_b1_ms_per_q=142.4403707496822, probe3_l4m_32k_b4_ms_per_q=44.26225263159722, probe3_future_peek_max=0.0, probe4a_best_val_acc=0.296875, probe4a_a_sep=0.09264302253723145, probe4a_bar_sink_share_fact_mean=0.2343961000442505, probe4a_bar_sink_share_distractor_mean=0.3617847263813019, probe4b_s250k_best_val_acc=0.66015625, probe4b_core88k_best_val_acc=0.828125, probe5a_core88k_val_composite=0.24809972945839134, probe5a_val_s1=0.27976625273922573, probe5a_val_s2=0.39622641509433965, probe5a_val_s3=0.23828125, probe5a_val_s4=0.078125, probe5a_occ_total_mean=4.952907238042716, probe5a_backpressure_p_mean=0.4746889252123424, probe5a_bar_sink_share_fact_mean=0.36334847999635594, probe5a_bar_sink_share_distractor_mean=0.3666208364005782, probe5a_b_bar_mean=0.8557306528091431, probe5a_eta_vip_mean=1.6709938049316406, probe5b_s250k_val_short_acc=0.4766666666666667, probe5b_s250k_mean_a_distractor=0.5260052061957317, probe5b_s250k_a_diff=0.38856073727556106, probe5b_s250k_corpus_dead_slots_frac=0.0, probe5b_s250k_per_trace_active_slots_mean=0.9955729166666667, probe5b_s250k_occ_total_mean=3.014128251535197, probe5b_s250k_backpressure_p_mean=0.07476979698258032, probe5b_s250k_vip_score_fact_mean=0.5963391716761549, probe5b_s250k_vip_score_distractor_mean=0.3399567068137882, probe5b_s250k_bar_sink_share_fact_mean=0.2511199061947769, probe5b_s250k_bar_sink_share_distractor_mean=0.41939202041568957, probe5b_s250k_b_bar_mean=0.6855632662773132, probe5b_s250k_eta_vip_mean=1.696934461593628, probe5b_s250k_err_unwritten_or_evicted_frac=0.0, probe5b_s250k_err_slot_collision_smear_frac=0.9585987261146497, probe5b_s250k_err_isolated_readout_miss_frac=0.041401273885350316, baseline_verified=370, baseline_expected=370, ast_violations=0, post_stage0_audit_failures=0, public_beat_claim=False, is_general_model=False.

| Arm | Verdict | Note |
|---|---|---|
| Dual-GPU CUDA Kernel & Model Parity (FP64, Bar/Marshal Grads, J2 a=1, S_250k & Core_88k on RTX 5070 & RTX 3060) | PASS | cuda:0 RTX 5070 fp64_fwd=1.252e-06, rel_grad=1.703e-05, rep=0.0, nograd=0B; cuda:1 RTX 3060 fp64_fwd=1.252e-06, rel_grad=9.765e-06, rep=0.0 |
| Probe 1A (T=4096 No-Op Persistence) | PASS | a=0 drift=0.0 across all 7 states, a=1e-5 V_mem leak=1.063e-08 < 0.005, min_eig=0.8619 >= 0.30, occ_in_0_1=True |
| Probe 1B (J2 a=1, W_kv2lie=0 Limit, T=32) | PASS | v_hat=5.215e-07, mu_T=7.153e-07, lam_rel=2.116e-06, rel_grad=6.180e-07, cos=0.99999994 |
| Probe 2 (muP Width-Invariance 250k..10M, Step-0 Grads & 1,000-Init Sweep) | FAIL | init_a=0.4730, 0/1000 locked, grads_step0_ok=True, spreads 4.07%/2.27%/4.83%, but grad_norm_w_a=14.78% >= 12% |
| Probe 3 (5-Tier Iso-Param Parity, O(1) State Bytes & 32k Throughput) | PASS | 5-tier non_emb in +-3%, o1_byte_diff=0 (2,116..33,856 B), future_peek=0.0, rep=0.0, RTX 3060 L4M 32k B1=142.44 ms/q <= 145, B4=44.26 ms/q <= 50 |
| Probe 4 (4A Sparse 2-Entity vs 4B Dense Non-Abelian S_3 8-Hop) | FAIL | 4A FAIL (best_val_acc=0.2969, a_sep=+0.0926, bar_sink_fact=0.2344 < dist=0.3618); 4B FAIL (Core_88k=0.8281 PASS in 405 steps, S_250k=0.6602 < 0.80 FAIL) |
| Probe 5a (Core_88k StateBench S1..S4 VAL-ONLY, seed=209 -> STAGE0_HARD_STOP) | FAIL | val_composite=0.2481 < 0.350 (S1=0.2798, S2=0.3962, S3=0.2383, S4=0.0781); occ_total=4.9529, backpressure_p=0.4747, a_fact=0.5897/a_dist=0.8048 |
| Probe 5b (S_250k BABILong val_short_haystack VAL-ONLY, seed=209 -> STAGE0_HARD_STOP) | FAIL | a_diff=+0.3886 >= +0.25, corpus_dead=0.0 <= 0.125, per_trace_active=0.9956, bar_sink_fact=0.2511/dist=0.4194, yet val_short=0.4767 < 0.485 & a_dist=0.5260 > 0.20 (collision_smear=0.9586, unwritten=0.0) |
| Agent-V Independent Stage-0 Audit (370/370 Manifest, 0 AST Violations, Stage 1 & 2 Skipped) | VERIFIED | POST_STAGE0_AUDIT=VERIFIED_CLEAN (failures=0, 0 Stage-1/2 files, val_only_zero_test_access=True, stage1_unlocked=False, STAGE0_HARD_STOP) |

Code: `python/imm_kernels/persistent_cabinet_v130_cuda.py` 273-5970 `reference_cabinet_v130_rollout / persistent_cabinet_v130_autograd / check_ast_zero_scaffold_v130 / verify_kernel_parity_v130` (cursor/v1.30-headcount-clicker-bar-sink); `python/imm_v1_30_bar_marshal/models_1_30.py` 250-1724 `IMMBarMarshalSingleKernelLayerV130 / IMMBarMarshalV130Model / IMMCoreV130Model / build_v130_model` (cursor/v1.30-headcount-clicker-bar-sink); `python/imm_v1_30_bar_marshal/diagnostics_1_30.py` 157-833 `extract_babilong_diagnostics_v130 / extract_core_diagnostics_v130 / probe_grad_rms_babilong_v130 / probe_grad_rms_core_v130` (cursor/v1.30-headcount-clicker-bar-sink); `python/imm_v1_30_bar_marshal/napkin_probes_1_30.py` 156-1693 `run_probe1a_noop_persistence .. run_probe5b_s250k_val / append_revision_ledger` (cursor/v1.30-headcount-clicker-bar-sink); `python/verify_v1_30_0_stage0.py` 1-798 `Independent Stage-0 audit (C1..C4) & dual-GPU parity verifier` (cursor/v1.30-headcount-clicker-bar-sink).

Links: branch `cursor/v1.30-headcount-clicker-bar-sink`. store `docs/v1.30-headcount-clicker-bar-sink-atlas.md`, `VERIFY_V1_30.md`, `public/data/verify_v1_30_0_stage0.json`, `public/data/v1_30_bar_marshal/napkin_probes_1_30.json`, `public/data/v1_30_bar_marshal/stage0_revision_ledger.json`.
#### Stage 1.31:0-DualSpeed-And-10M-Scaling-Stage0 — L0_fast / L1_slow vs IMM-Standard Parity, muP Width-Spread Fix, Napkin Probes 1A..5, 3-Bucket Forensics & Hard Stop (Stages 1 & 2 Skipped)

**FAIL**. Verify: VERIFIED_CLEAN. Version: `1.31:0`.

Stage 0 Dual-Speed (L0 fast_working + L1 slow_archival) vs homogeneous IMM-Standard (standard_archival) single-kernel diagnostic (IMMDualSpeedSingleKernelLayerV131 shared across Core_88k L_cab=2 [4,232 B] and S_250k..XL_10M L_cab=2 [8,464..33,856 B], 2,116 B/head/layer, Op2 absent, muP width-normalized z_patron + build_mup_optimizer_v131; rev_0=437.25s -> rev_1=438.90s, cumulative=876.1523s / 900.0s) & independent Agent-V audit (verify_v1_31_0_stage0.py: POST_STAGE0_AUDIT=VERIFIED_CLEAN, failures=0, 370/370 baseline SHA-256 intact, 449/449 dataset shards intact, 2,900 PG-19 distractors with 0 train/val overlap, 0 kernel/model AST violations, op2_absent=True, block_dim_x_256=True, shared_layer_unified=True, val_only_zero_test_access=True, zero_eager_training=True, 0 Stage-1/2 pool files). Dual-GPU IEEE FP32 CUDA parity PASS on cuda:0 RTX 5070 (fp64_fwd=1.252e-06, rel_grad=1.703e-05, 0 B no_grad ckpt, rep=0.0) & cuda:1 RTX 3060 (fp64_fwd=1.252e-06, rel_grad=9.765e-06, rep=0.0). Probe 1A PASS (T=4096 a=0 drift=0.0, a=1e-5 V_mem leak=1.071e-08 < 0.005, min_eig=0.8623, occ_in_0_1=True); Probe 1B PASS (J2 a=1, W_kv2lie=0, T=32: v_hat=5.215e-07, mu_T=7.153e-07, lam_rel=2.116e-06, rel_grad=6.180e-07, cos=0.99999994); Probe 2 PASS (muP width-spread fix: DualSpeed max spread 6.53% [grad_norm_w_a=3.94% vs v1.30 14.78%], Standard max spread 7.14% [grad_norm_w_a=5.23%], init_a=0.3816, 0/1000 locked, 0 saturated heads, live per-role L1_mean_abs_z_patron=9.84% < 12%); Probe 3 PASS (5-tier non_emb in +-3%, o1_byte_diff=0 [4,232..33,856 B], future_peek=0.0, RTX 3060 L4M 32k B1=142.35 ms/q <= 145, B4=44.38 ms/q <= 50); Probe 4 FAIL (4A sparse 2-ent+50 best_val_acc=0.4688, a_sep_L0=-0.1672, a_sep_L1=+0.1395, bar_sink_fact_L1=0.1148 < dist_L1=0.1921; 4B dense S_3 8-hop S_250k=0.2695 < 0.80, Core_88k=0.2031 < 0.80); Probe 5 VAL-ONLY (seed=209) FAIL: Probe 5a Core_88k StateBench rev_0 DualSpeed=0.3114 vs rev_1 DualSpeed=0.2352 (S1=0.2593, S2=0.3377, S3=0.2656, S4=0.0781; a_fact_L0=0.8533, a_dist_L0=0.7772, a_fact_L1=0.0322, a_dist_L1=0.0250) vs Standard=0.2221 (missed >= 0.345); Probe 5b S_250k BABILong DualSpeed cleared val_short_acc=0.4917 >= 0.485 (val_0k=0.5267, best_val_comp=0.5092), a_dist_L1=0.0065 <= 0.20, corpus_dead_slots_frac=0.0 <= 0.125, per_trace_active=0.7566 >= 0.05, yet missed a_diff_L1=0.0851 < 0.25 (a_fact_L1=0.0917, L0=0.7593/0.0806, occ_total=2.4384 [L0=4.1210, L1=0.7557], backpressure_p_L1=0.3677, b_bar=-4.1981, bar_sink_dist_L1=0.0462, 3-bucket n_err=305/600: unwritten=0.2393, collision_smear=0.7049, isolated_readout=0.0557, sum=1.0) vs Standard val_short_acc=0.4667 < 0.485 (a_dist_L1=0.0291, a_diff_L1=0.1405 < 0.25, bar_sink_dist_L1=0.3681, unwritten=0.3438, collision_smear=0.5875), enforcing STAGE0_HARD_STOP (stage1_unlocked=False, stage2_4tier_scaling_unlocked=False, Stages 1 & 2 skipped). Preserves PRs #142..#159 OPEN. public_beat_claim=false. is_general_model=false.

Key numbers: all_probes_passed=False, unification_stage0_pass=False, scaling_stage0_pass=False, stage1_unlocked=False, stage2_4tier_scaling_unlocked=False, cumulative_gpu_wall_s=876.1522973906249, probe1a_zero_noop_drift=0.0, probe1a_leak_max_drift=1.0707467801296389e-08, probe1a_min_eig_lam=0.8622873425483704, probe1b_lam_rel=2.115964889526367e-06, probe1b_max_rel_grad_err=6.179543561302125e-07, probe2_init_a_mean=0.38159548592567444, probe2_locked_total=0, probe2_dualspeed_grad_norm_spread_pct=3.9446657334448307, probe2_dualspeed_h_out_rms_spread_pct=6.534472053115644, probe2_standard_grad_norm_spread_pct=5.231648786462636, probe2_standard_h_out_rms_spread_pct=7.1419618245089325, probe2_live_dualspeed_max_role_spread_pct=9.84452714591696, probe3_o1_bytes_core_88k=4232, probe3_o1_bytes_s250k=8464, probe3_o1_bytes_l4m=16928, probe3_l4m_32k_b1_ms_per_q=142.34677830245346, probe3_l4m_32k_b4_ms_per_q=44.382717183907516, probe3_future_peek_max=0.0, probe4a_best_val_acc=0.46875, probe4a_a_sep_l0=-0.16721254587173462, probe4a_a_sep_l1=0.13947106897830963, probe4a_bar_sink_share_fact_l1=0.11475849151611328, probe4a_bar_sink_share_distractor_l1=0.19211620092391968, probe4b_s250k_best_val_acc=0.26953125, probe4b_core88k_best_val_acc=0.203125, probe5a_rev0_core88k_dualspeed_val_composite=0.3114227758004052, probe5a_core88k_dualspeed_val_composite=0.23519980411951982, probe5a_core88k_standard_val_composite=0.222125323129574, probe5a_dualspeed_val_s1=0.25931336742147554, probe5a_dualspeed_val_s2=0.33773584905660375, probe5a_dualspeed_val_s3=0.265625, probe5a_dualspeed_val_s4=0.078125, probe5b_s250k_dualspeed_val_short_acc=0.49166666666666664, probe5b_s250k_standard_val_short_acc=0.4666666666666667, probe5b_s250k_dualspeed_a_fact_l0=0.7592759911477561, probe5b_s250k_dualspeed_a_dist_l0=0.0805684389295894, probe5b_s250k_dualspeed_a_fact_l1=0.09169234669142816, probe5b_s250k_dualspeed_a_dist_l1=0.006545573212758549, probe5b_s250k_dualspeed_a_diff_l1=0.08514677347866961, probe5b_s250k_standard_a_dist_l1=0.029102150148043075, probe5b_s250k_standard_a_diff_l1=0.14051063709517242, probe5b_s250k_dualspeed_corpus_dead_slots_frac=0.0, probe5b_s250k_dualspeed_per_trace_active_slots_mean=0.7565625, probe5b_s250k_dualspeed_occ_total_l0=4.121030178318421, probe5b_s250k_dualspeed_occ_total_l1=0.7556779031494227, probe5b_s250k_dualspeed_backpressure_p_l1=0.3676717365021632, probe5b_s250k_dualspeed_bar_sink_dist_l1=0.046172310837583275, probe5b_s250k_dualspeed_err_unwritten_or_evicted_frac=0.23934426229508196, probe5b_s250k_dualspeed_err_slot_collision_smear_frac=0.7049180327868853, probe5b_s250k_dualspeed_err_isolated_readout_miss_frac=0.05573770491803279, baseline_verified=370, baseline_expected=370, ast_violations=0, post_stage0_audit_failures=0, public_beat_claim=False, is_general_model=False.

| Arm | Verdict | Note |
|---|---|---|
| Dual-GPU CUDA Kernel & Model Parity (FP64 + DualSpeed Preset, J2 a=1, S_250k & Core_88k on RTX 5070 & RTX 3060) | PASS | cuda:0 RTX 5070 fp64_fwd=1.252e-06, rel_grad=1.703e-05, rep=0.0, nograd=0B; cuda:1 RTX 3060 fp64_fwd=1.252e-06, rel_grad=9.765e-06, rep=0.0 |
| Probe 1A (T=4096 No-Op Persistence) | PASS | a=0 drift=0.0 across all 7 states, a=1e-5 V_mem leak=1.071e-08 < 0.005, min_eig=0.8623 >= 0.30, occ_in_0_1=True |
| Probe 1B (J2 a=1, W_kv2lie=0 Limit, T=32) | PASS | v_hat=5.215e-07, mu_T=7.153e-07, lam_rel=2.116e-06, rel_grad=6.180e-07, cos=0.99999994 |
| Probe 2 (muP Width-Invariance 250k..10M, Step-0 Grads & 1,000-Init Sweep) | PASS | DualSpeed max spread 6.53% (grad_norm_w_a=3.94% vs v1.30 14.78%), Standard max spread 7.14% (grad_norm_w_a=5.23%), init_a=0.3816, 0/1000 locked, 0 saturated heads |
| Probe 3 (5-Tier Iso-Param Parity, O(1) State Bytes & 32k Throughput) | PASS | 5-tier non_emb in +-3%, o1_byte_diff=0 (4,232..33,856 B), future_peek=0.0, rep=0.0, RTX 3060 L4M 32k B1=142.35 ms/q <= 145, B4=44.38 ms/q <= 50 |
| Probe 4 (4A Sparse 2-Entity vs 4B Dense Non-Abelian S_3 8-Hop) | FAIL | 4A FAIL (best_val_acc=0.4688, a_sep_L0=-0.1672, a_sep_L1=+0.1395); 4B FAIL (S_250k=0.2695 < 0.80, Core_88k=0.2031 < 0.80) |
| Probe 5a (Core_88k Timescale-Symmetry Ablation VAL-ONLY, seed=209 -> STAGE0_HARD_STOP) | FAIL | rev_0 DualSpeed=0.3114; rev_1 DualSpeed=0.2352 (S1=0.2593, S2=0.3377, S3=0.2656, S4=0.0781) vs Standard=0.2221 (< 0.345) |
| Probe 5b (S_250k BABILong L0_fast/L1_slow vs Standard VAL-ONLY, seed=209 -> STAGE0_HARD_STOP) | FAIL | DualSpeed val_short=0.4917 >= 0.485 & a_dist_L1=0.0065 <= 0.20 & corpus_dead=0.0, yet a_diff_L1=0.0851 < 0.25 (unwritten=0.2393, collision_smear=0.7049); Standard val_short=0.4667 < 0.485 |
| Agent-V Independent Stage-0 Audit (370/370 Manifest, 449/449 Shards, 0 AST Violations, Stage 1 & 2 Skipped) | VERIFIED | POST_STAGE0_AUDIT=VERIFIED_CLEAN (failures=0, 0 Stage-1/2 files, val_only_zero_test_access=True, stage1_unlocked=False, STAGE0_HARD_STOP) |

Code: `python/imm_kernels/persistent_cabinet_v131_cuda.py` 275-6224 `reference_cabinet_v131_rollout / persistent_cabinet_v131_autograd / check_ast_zero_scaffold_v131 / verify_kernel_parity_v131` (cursor/v1.31-dualspeed-and-10m-scaling); `python/imm_v1_31_dualspeed/models_1_31.py` 82-1798 `LayerRoleConfig / IMMDualSpeedSingleKernelLayerV131 / IMMDualSpeedV131Model / IMMCoreV131Model / build_mup_optimizer_v131 / build_v131_model` (cursor/v1.31-dualspeed-and-10m-scaling); `python/imm_v1_31_dualspeed/diagnostics_1_31.py` 157-910 `extract_babilong_diagnostics_v131 / extract_core_diagnostics_v131 / probe_grad_rms_babilong_v131 / probe_grad_rms_core_v131` (cursor/v1.31-dualspeed-and-10m-scaling); `python/imm_v1_31_dualspeed/napkin_probes_1_31.py` 156-1860 `run_probe1a_noop_persistence .. run_probe5b_s250k_val / append_revision_ledger` (cursor/v1.31-dualspeed-and-10m-scaling); `python/verify_v1_31_0_stage0.py` 1-1104 `Independent Stage-0 audit (C1..C4) & dual-GPU parity verifier` (cursor/v1.31-dualspeed-and-10m-scaling).

Links: branch `cursor/v1.31-dualspeed-and-10m-scaling`. store `docs/v1.31-dualspeed-and-10m-scaling-atlas.md`, `VERIFY_V1_31.md`, `public/data/verify_v1_31_0_stage0.json`, `public/data/v1_31_dualspeed_scaling/napkin_probes_1_31.json`, `public/data/v1_31_dualspeed_scaling/stage0_revision_ledger.json`.
#### Stage 1.32:0-DualSpeed-10M-Scaling-Stage0 — L0 Skip-Drop + Unnormalized aux_mse, Napkin Probes 1A..5, Agent-V C3 muP Audit (FAILED) & Hard Stop (Stages 1 & 2 Skipped)

**FAIL**. Verify: FAILED. Version: `1.32:0`.

Stage 0 Dual-Speed (L0 fast_working + L1 slow_archival) vs homogeneous IMM-Standard (standard_archival) single-kernel diagnostic with 3 anti-bypass fixes (IMMDualSpeedSingleKernelLayerV132 shared across Core_88k L_cab=2 [4,232 B] and S_250k..XL_10M L_cab=2 [8,464..33,856 B], 2,116 B/head/layer, Op2 absent, algebraic L0 skip-drop p_l0_drop=0.35, unnormalized aux_mse on L0+L1 w=0.20, out_proj_scale=1.0 everywhere; rev_0=611.42s, cumulative=611.4216s / 900.0s) & independent Agent-V audit (verify_v1_32_0_stage0.py: POST_STAGE0_AUDIT=FAILED, failures=1, C1/C2/C4 PASS [370/370 baseline SHA-256 intact, 449/449 dataset shards intact, 2,900 PG-19 distractors with 0 train/val overlap, 0/0/0 AST violations, l0_skip_drop_algebraic_ok=True, op2_absent=True, shared_layer_unified=True, val_only_zero_test_access=True, zero_eager_training=True, 0 Stage-1/2 pool files], C3 FAIL on live per-role muP IMM-DualSpeed L1_mean_abs_z_patron_spread_pct=15.26% >= 12.0%). Dual-GPU IEEE FP32 CUDA parity PASS on cuda:0 RTX 5070 (fp64_fwd=1.907e-06, rel_grad=1.703e-05, 0 B no_grad ckpt, rep=0.0) & cuda:1 RTX 3060 (fp64_fwd=1.907e-06, rel_grad=9.765e-06, rep=0.0). Probe 1A PASS (T=4096 a=0 drift=0.0, a=1e-5 V_mem leak=1.143e-08 < 0.005, min_eig=0.8626, occ_in_0_1=True); Probe 1B PASS (J2 a=1, W_kv2lie=0, T=32: v_hat=5.215e-07, mu_T=7.153e-07, lam_rel=2.116e-06, rel_grad=6.180e-07, cos=0.99999994); Probe 2 PASS in napkin_probes (L0/stack spreads DualSpeed <= 5.92%, Standard <= 6.14%, init_a=0.4431, 0/1000 locked, 0 saturated heads), yet Agent-V C3 live per-role muP FAIL on IMM-DualSpeed (L1_mean_abs_z_patron_spread_pct=15.26% >= 12.0%, L1_std_a_t_spread_pct=10.03%; IMM-Standard max=7.17% <= 7.17% PASS); Probe 3 PASS (5-tier non_emb in +-3%, o1_byte_diff=0 [4,232..33,856 B], future_peek=0.0, RTX 3060 L4M 32k B1=142.46 ms/q <= 145, B4=44.37 ms/q <= 50, RTX 5070 XL_10M 32k B1=508.83 MiB / B4=1765.72 MiB [1.724 GiB]); Probe 4 FAIL (4A sparse 2-ent+50 best_val_acc=0.3828, a_sep_L0=-0.0150, a_sep_L1=-0.3275; 4B dense S_3 8-hop S_250k=0.8359 PASS in 285 steps vs Core_88k=0.2031 < 0.80 FAIL); Probe 5 VAL-ONLY (seed=209) FAIL: Probe 5a Core_88k StateBench DualSpeed=0.2786 (S1=0.2480, S2=0.3547, S3=0.4180, S4=0.0938) vs Standard=0.2502 (missed >= 0.345); Probe 5b S_250k BABILong cleared val_short_acc (DualSpeed=0.5133 >= 0.485 [val_0k=0.5250, best_val_comp=0.5192], Standard=0.4950 >= 0.485 [val_0k=0.5150], corpus_dead_slots_frac=0.0 on both), yet failed on L1 gate saturation (DualSpeed a_fact_L1=0.9410, a_dist_L1=0.9863 > 0.20, a_diff_L1=-0.0453 < 0.18/0.25, 3-bucket n_err=292/600: unwritten=0.0103, collision_smear=0.9589, isolated_readout=0.0308; Standard a_fact_L1=0.9125, a_dist_L1=0.9749 > 0.20, a_diff_L1=-0.0624 < 0.18/0.25, n_err=303/600: unwritten=0.0825, collision_smear=0.8779), enforcing STAGE0_HARD_STOP (stage1_unlocked=False, stage2_4tier_scaling_unlocked=False, scaling_law_verified=False, Stages 1 & 2 skipped). Preserves PRs #142..#162 OPEN. public_beat_claim=false. is_general_model=false.

Key numbers: all_probes_passed=False, unification_stage0_pass=False, scaling_stage0_pass=False, stage1_unlocked=False, stage2_4tier_scaling_unlocked=False, scaling_law_verified=False, cumulative_gpu_wall_s=611.4216243803967, probe1a_zero_noop_drift=0.0, probe1a_leak_max_drift=1.1432099711328192e-08, probe1a_min_eig_lam=0.8625794053077698, probe1b_lam_rel=2.115964889526367e-06, probe1b_max_rel_grad_err=6.179543561302125e-07, probe2_init_a_mean=0.44314208659529686, probe2_locked_total=0, probe2_dualspeed_grad_norm_spread_pct=3.773251062241429, probe2_dualspeed_h_out_rms_spread_pct=5.919469287066475, probe2_standard_grad_norm_spread_pct=3.2396358623283765, probe2_standard_h_out_rms_spread_pct=6.14001647145038, c3_live_dualspeed_l1_mean_abs_z_patron_spread_pct=15.256304591939951, c3_live_dualspeed_l1_std_a_t_spread_pct=10.034138284232167, c3_live_standard_max_spread_pct=7.1740404808710725, probe3_o1_bytes_core_88k=4232, probe3_o1_bytes_s250k=8464, probe3_o1_bytes_l4m=16928, probe3_o1_bytes_xl10m=33856, probe3_l4m_32k_b1_ms_per_q=142.4642880447209, probe3_l4m_32k_b4_ms_per_q=44.37088688428048, probe3_xl10m_32k_b4_peak_vram_mib=1765.7236328125, probe3_future_peek_max=0.0, probe4a_best_val_acc=0.3828125, probe4a_a_sep_l0=-0.015017271041870117, probe4a_a_sep_l1=-0.32747554779052734, probe4b_s250k_best_val_acc=0.8359375, probe4b_s250k_steps_to_gt_80=285, probe4b_core88k_best_val_acc=0.203125, probe5a_core88k_dualspeed_val_composite=0.2786067414024491, probe5a_core88k_standard_val_composite=0.250216316999049, probe5a_dualspeed_val_s1=0.24799123447772095, probe5a_dualspeed_val_s2=0.35471698113207545, probe5a_dualspeed_val_s3=0.41796875, probe5a_dualspeed_val_s4=0.09375, probe5b_s250k_dualspeed_val_short_acc=0.5133333333333333, probe5b_s250k_standard_val_short_acc=0.495, probe5b_s250k_dualspeed_a_fact_l0=0.7979293548701756, probe5b_s250k_dualspeed_a_dist_l0=0.08096887468164174, probe5b_s250k_dualspeed_a_fact_l1=0.9409999684022672, probe5b_s250k_dualspeed_a_dist_l1=0.9863190523467329, probe5b_s250k_dualspeed_a_diff_l1=-0.04531908394446571, probe5b_s250k_standard_a_fact_l1=0.9124992869200186, probe5b_s250k_standard_a_dist_l1=0.9748530724845658, probe5b_s250k_standard_a_diff_l1=-0.06235378556454718, probe5b_s250k_dualspeed_corpus_dead_slots_frac=0.0, probe5b_s250k_dualspeed_per_trace_active_slots_mean=0.9954166666666666, probe5b_s250k_dualspeed_occ_total_l0=4.210623309413592, probe5b_s250k_dualspeed_occ_total_l1=2.660209585328897, probe5b_s250k_dualspeed_backpressure_p_l1=1.3855695192832318, probe5b_s250k_dualspeed_bar_sink_dist_l1=0.11677195440674246, probe5b_s250k_dualspeed_err_unwritten_or_evicted_frac=0.010273972602739725, probe5b_s250k_dualspeed_err_slot_collision_smear_frac=0.958904109589041, probe5b_s250k_dualspeed_err_isolated_readout_miss_frac=0.030821917808219176, baseline_verified=370, baseline_expected=370, ast_violations=0, post_stage0_audit_failures=1, public_beat_claim=False, is_general_model=False.

| Arm | Verdict | Note |
|---|---|---|
| Dual-GPU CUDA Kernel & Model Parity (FP64 + DualSpeed Preset, J2 a=1, S_250k & Core_88k on RTX 5070 & RTX 3060) | PASS | cuda:0 RTX 5070 fp64_fwd=1.907e-06, rel_grad=1.703e-05, rep=0.0, nograd=0B; cuda:1 RTX 3060 fp64_fwd=1.907e-06, rel_grad=9.765e-06, rep=0.0 |
| Probe 1A (T=4096 No-Op Persistence) | PASS | a=0 drift=0.0 across all 7 states, a=1e-5 V_mem leak=1.143e-08 < 0.005, min_eig=0.8626 >= 0.30, occ_in_0_1=True |
| Probe 1B (J2 a=1, W_kv2lie=0 Limit, T=32) | PASS | v_hat=5.215e-07, mu_T=7.153e-07, lam_rel=2.116e-06, rel_grad=6.180e-07, cos=0.99999994 |
| Probe 2 (muP Width-Invariance 250k..10M, Step-0 Grads & 1,000-Init Sweep — L0/Stack Recorded) | PASS | napkin_probes L0/stack spreads DualSpeed <= 5.92%, Standard <= 6.14%, init_a=0.4431, 0/1000 locked, 0 saturated heads (L1 per-role audited by Agent-V C3) |
| Probe 3 (5-Tier Iso-Param Parity, O(1) State Bytes & 32k Throughput) | PASS | 5-tier non_emb in +-3%, o1_byte_diff=0 (4,232..33,856 B), future_peek=0.0, rep=0.0, RTX 3060 L4M 32k B1=142.46 ms/q <= 145, B4=44.37 ms/q <= 50, RTX 5070 XL_10M B4=1765.72 MiB |
| Probe 4 (4A Sparse 2-Entity vs 4B Dense Non-Abelian S_3 8-Hop) | FAIL | 4A FAIL (best_val_acc=0.3828 < 0.95, a_sep_L0=-0.0150, a_sep_L1=-0.3275); 4B S_250k PASS (0.8359 >= 0.80 in 285 steps), Core_88k FAIL (0.2031 < 0.80) |
| Probe 5a (Core_88k Timescale-Symmetry Ablation VAL-ONLY, seed=209 -> STAGE0_HARD_STOP) | FAIL | DualSpeed=0.2786 (S1=0.2480, S2=0.3547, S3=0.4180, S4=0.0938) vs Standard=0.2502 (< 0.345) |
| Probe 5b (S_250k BABILong L0_fast/L1_slow vs Standard VAL-ONLY, seed=209 -> STAGE0_HARD_STOP) | FAIL | DualSpeed val_short=0.5133 >= 0.485 & Standard val_short=0.4950 >= 0.485 & dead_slots=0.0, yet L1 gate saturation: DualSpeed a_dist_L1=0.9863, a_diff_L1=-0.0453 (collision_smear=0.9589); Standard a_dist_L1=0.9749, a_diff_L1=-0.0624 |
| Agent-V Independent Stage-0 Audit (C1/C2/C4 PASS; C3 IMM-DualSpeed L1_mean_abs_z_patron_spread_pct=15.26% >= 12.0% FAIL) | FAIL | POST_STAGE0_AUDIT=FAILED (failures=1, exit 1): C1 (370/370 manifest, 449/449 shards), C2 (0 AST violations, iso-param, O(1)), C4 (ledger) PASS; C3 dual-GPU kernel parity PASS yet live muP IMM-DualSpeed L1_mean_abs_z_patron_spread_pct=15.26% >= 12.0% (IMM-Standard <= 7.17%), stage1_unlocked=False, STAGE0_HARD_STOP |

Code: `python/imm_kernels/persistent_cabinet_v132_cuda.py` 114-6246 `compute_o1_state_bytes_v132 / reference_cabinet_v132_rollout / persistent_cabinet_v132_autograd / check_ast_zero_scaffold_v132 / verify_kernel_parity_v132` (cursor/v1.32-dualspeed-10m-scaling); `python/imm_v1_32_scaling/models_1_32.py` 82-1847 `LayerRoleConfig / IMMDualSpeedSingleKernelLayerV132 / IMMDualSpeedV132Model / IMMCoreV132Model / build_mup_optimizer_v132 / build_v132_model` (cursor/v1.32-dualspeed-10m-scaling); `python/imm_v1_32_scaling/diagnostics_1_32.py` 291-1027 `extract_babilong_diagnostics_v132 / extract_core_diagnostics_v132 / probe_grad_rms_babilong_v132 / probe_grad_rms_core_v132` (cursor/v1.32-dualspeed-10m-scaling); `python/imm_v1_32_scaling/napkin_probes_1_32.py` 249-1903 `run_probe1a_noop_persistence .. run_probe5b_s250k_val / append_revision_ledger` (cursor/v1.32-dualspeed-10m-scaling); `python/verify_v1_32_0_stage0.py` 1-1185 `Independent Stage-0 audit (C1..C4) & dual-GPU parity verifier` (cursor/v1.32-dualspeed-10m-scaling).

Links: branch `cursor/v1.32-dualspeed-10m-scaling`. store `docs/v1.32-dualspeed-10m-scaling-atlas.md`, `VERIFY_V1_32.md`, `public/data/verify_v1_32_0_stage0.json`, `public/data/v1_32_dualspeed_scaling/napkin_probes_1_32.json`, `public/data/v1_32_dualspeed_scaling/stage0_revision_ledger.json`.
#### Stage 1.33:0-Around-L1-DualSpeed-10M-Scaling-Stage0 — Around-L1 Bypass Drop (50%) + L1_aux=0.0, 2x2 Matrix, Napkin Probes 1A..5, Agent-V C3 muP Audit (FAILED) & ARCHITECTURAL_HARD_STOP (Stages 1 & 2 Skipped)

**FAIL**. Verify: FAILED. Version: `1.33:0`.

Stage 0 Around-L1 Dual-Speed (L0 fast_working + L1 slow_archival) vs homogeneous IMM-Standard (standard_archival) single-kernel diagnostic closing out the v1.31-v1.33 2x2 matrix (Skip-Drop x L1_aux) with algebraic around-L1 bypass drop (p_l0_bypass_drop=0.50 per-block, L1 sees clean h_1_clean, aux_mse_weight_L0=0.20 ONLY, aux_mse_weight_L1=0.0, a_t.detach() isolated at micro_pools_1_33.py:207, out_proj_scale=1.0; rev_0=640.87s, cumulative=640.8662s / 900.0s, pre_rev0_hyperparam_sha256=b9c82d5834189590... immutable) & independent Agent-V audit (verify_v1_33_0_stage0.py: POST_STAGE0_AUDIT=FAILED, failures=1, triage_classification=ARCHITECTURAL_HARD_STOP, code_wiring_bugs=0 verified via register_forward_pre_hook + torch.equal [l1_sees_clean_h1=True, empirical drop 0.5781/0.6094]; C1/C2/C4 PASS [370/370 baseline SHA-256, 449/449 dataset shards, 2,900 PG-19 distractors with 0 overlap, 0/0/0 AST violations, op2_absent=True, shared_layer_unified=True, val_only_zero_test_access=True, zero_eager_training=True, 0 Stage-1/2 files]; C3 dual-GPU IEEE FP32 CUDA parity PASS on cuda:0 RTX 5070 [fp64_fwd=1.907e-06, rel_grad=1.703e-05, 0 B no_grad ckpt, rep=0.0] & cuda:1 RTX 3060 [fp64_fwd=1.907e-06, rel_grad=9.765e-06, rep=0.0], yet C3 live per-role muP FAIL on BOTH arms: IMM-DualSpeed L1_mean_abs_z_patron_spread_pct=16.35% [16.3533%] & L1_std_a_t_spread_pct=12.26% [12.2585%] >= 12.0%, and IMM-Standard L1_grad_norm_w_a_spread_pct=12.12% [12.1200%] >= 12.0%). Probe 1A PASS (T=4096 a=0 drift=0.0, a=1e-5 V_mem leak=1.143e-08 < 0.005); Probe 1B PASS (J2 a=1, W_kv2lie=0); Probe 3 PASS (5-tier non_emb in +-3%, o1_byte_diff=0 [4,232..33,856 B], future_peek=0.0, RTX 3060 L4M 32k B1=141.92 ms/q <= 145, B4=43.28 ms/q <= 50, RTX 5070 XL_10M 32k B1=505.66 MiB / B4=1762.55 MiB); Probe 4 FAIL (4A=0.1953 < 0.95; 4B S_250k=0.2695 < 0.80, Core_88k=0.2227 < 0.80); Probe 5 VAL-ONLY (seed=209) FAIL: Probe 5a Core_88k DualSpeed=0.2359 (S1=0.2571, S2=0.3038, S3=0.2734, S4=0.1094) vs Standard=0.2315 (< 0.345); Probe 5b S_250k BABILong IMM-DualSpeed achieved strongest stack selectivity in 2x2 matrix (val_short=0.5367 >= 0.485 [val_0k=0.5467, best_val_comp=0.5417], a_dist_stack=0.0484 <= 0.20, a_diff_stack=+0.3974 >= 0.25, dead=0.0), yet L1 stayed starved under L1_aux=0.0 (a_fact_L1=0.1086 < 0.25, a_dist_L1=0.0107, a_diff_L1=+0.0979 < 0.18, collision_smear=0.9460, unwritten=0.0144; Standard val_short=0.5000, a_fact_L1=0.0270, a_diff_L1=+0.0238), enforcing STAGE0_HARD_STOP (stage1_unlocked=False, stage2_4tier_scaling_unlocked=False, scaling_law_verified=False, Stages 1 & 2 skipped). Preserves PRs #142..#164 OPEN. public_beat_claim=false. is_general_model=false.

Key numbers: all_probes_passed=False, infra_stage0_pass=False, unification_stage0_pass=False, scaling_stage0_pass=False, stage1_unlocked=False, stage2_4tier_scaling_unlocked=False, scaling_law_verified=False, cumulative_gpu_wall_s=640.866158649791, code_wiring_bugs=0, probe1a_zero_noop_drift=0.0, probe1a_leak_max_drift=1.1432099711328192e-08, probe1a_min_eig_lam=0.8625794053077698, probe1b_lam_rel=2.115964889526367e-06, probe1b_max_rel_grad_err=6.179543561302125e-07, probe2_init_a_mean=0.44314208659529686, probe2_locked_total=0, probe2_dualspeed_l1_mean_abs_z_patron_spread_pct=16.35325268377542, probe2_dualspeed_l1_std_a_t_spread_pct=12.258467854655022, probe2_dualspeed_stack_grad_norm_w_a_spread_pct=7.937760496826036, probe2_dualspeed_h_out_rms_spread_pct=4.996155568958408, probe2_standard_l1_grad_norm_w_a_spread_pct=12.120027008384056, probe2_standard_l1_std_a_t_spread_pct=11.612924103002939, probe2_standard_h_out_rms_spread_pct=5.397623265353289, probe3_o1_bytes_core_88k=4232, probe3_o1_bytes_s250k=8464, probe3_o1_bytes_l4m=16928, probe3_o1_bytes_xl10m=33856, probe3_l4m_32k_b1_ms_per_q=141.92462351638824, probe3_l4m_32k_b4_ms_per_q=43.2778366812272, probe3_xl10m_32k_b4_peak_vram_mib=1762.5498046875, probe3_future_peek_max=0.0, probe4a_best_val_acc=0.1953125, probe4a_a_sep_l0=0.00033974647521972656, probe4a_a_sep_l1=0.02419886365532875, probe4b_s250k_best_val_acc=0.26953125, probe4b_core88k_best_val_acc=0.22265625, probe5a_core88k_dualspeed_val_composite=0.23592701793934423, probe5a_core88k_standard_val_composite=0.23147704670982813, probe5a_dualspeed_val_s1=0.25712198685171656, probe5a_dualspeed_val_s2=0.30377358490566037, probe5a_dualspeed_val_s3=0.2734375, probe5a_dualspeed_val_s4=0.109375, probe5b_s250k_dualspeed_val_short_acc=0.5366666666666666, probe5b_s250k_standard_val_short_acc=0.5, probe5b_s250k_dualspeed_a_dist_stack=0.048393887517019216, probe5b_s250k_dualspeed_a_diff_stack=0.397354480929569, probe5b_s250k_dualspeed_a_fact_l0=0.7828982604200088, probe5b_s250k_dualspeed_a_dist_l0=0.086070538572746, probe5b_s250k_dualspeed_a_fact_l1=0.1085984766528404, probe5b_s250k_dualspeed_a_dist_l1=0.010717236466550293, probe5b_s250k_dualspeed_a_diff_l1=0.09788124018629012, probe5b_s250k_standard_a_fact_l1=0.02704011083389769, probe5b_s250k_standard_a_dist_l1=0.003195152995828524, probe5b_s250k_standard_a_diff_l1=0.023844957838069166, probe5b_s250k_dualspeed_corpus_dead_slots_frac=0.0, probe5b_s250k_dualspeed_per_trace_active_slots_mean=0.7445833333333334, probe5b_s250k_dualspeed_occ_total_l0=4.133732641388972, probe5b_s250k_dualspeed_occ_total_l1=0.8389205362884901, probe5b_s250k_dualspeed_backpressure_p_l1=0.3807095679490359, probe5b_s250k_dualspeed_bar_sink_dist_l1=0.1404329467320648, probe5b_s250k_dualspeed_err_unwritten_or_evicted_frac=0.014388489208633094, probe5b_s250k_dualspeed_err_slot_collision_smear_frac=0.9460431654676259, probe5b_s250k_dualspeed_err_isolated_readout_miss_frac=0.039568345323741004, baseline_verified=370, baseline_expected=370, ast_violations=0, post_stage0_audit_failures=1, public_beat_claim=False, is_general_model=False.

| Arm | Verdict | Note |
|---|---|---|
| Dual-GPU CUDA Kernel & Model Parity (FP64 + DualSpeed Preset, J2 a=1, S_250k & Core_88k on RTX 5070 & RTX 3060) | PASS | cuda:0 RTX 5070 fp64_fwd=1.907e-06, rel_grad=1.703e-05, rep=0.0, nograd=0B; cuda:1 RTX 3060 fp64_fwd=1.907e-06, rel_grad=9.765e-06, rep=0.0 |
| Probe 1A (T=4096 No-Op Persistence) | PASS | a=0 drift=0.0 across all 7 states, a=1e-5 V_mem leak=1.143e-08 < 0.005, min_eig=0.8626 >= 0.30, occ_in_0_1=True |
| Probe 1B (J2 a=1, W_kv2lie=0 Limit, T=32) | PASS | v_hat=5.215e-07, mu_T=7.153e-07, lam_rel=2.116e-06, rel_grad=6.180e-07, cos=0.99999994 |
| Probe 2 (Per-Role muP Width-Invariance 250k..10M, Step-0 Grads & 1,000-Init Sweep) | FAIL | IMM-DualSpeed L1_mean_abs_z_patron_spread_pct=16.35% & L1_std_a_t_spread_pct=12.26% >= 12.0%; IMM-Standard L1_grad_norm_w_a_spread_pct=12.12% >= 12.0%; init_a=0.4431, 0/1000 locked, 0 saturated heads |
| Probe 3 (5-Tier Iso-Param Parity, O(1) State Bytes & 32k Throughput) | PASS | 5-tier non_emb in +-3%, o1_byte_diff=0 (4,232..33,856 B), future_peek=0.0, rep=0.0, RTX 3060 L4M 32k B1=141.92 ms/q <= 145, B4=43.28 ms/q <= 50, RTX 5070 XL_10M B4=1762.55 MiB |
| Probe 4 (4A Sparse 2-Entity vs 4B Dense Non-Abelian S_3 8-Hop) | FAIL | 4A FAIL (best_val_acc=0.1953 < 0.95); 4B FAIL (S_250k=0.2695 < 0.80, Core_88k=0.2227 < 0.80) |
| Probe 5a (Core_88k Timescale-Symmetry Ablation VAL-ONLY, seed=209 -> STAGE0_HARD_STOP) | FAIL | DualSpeed=0.2359 (S1=0.2571, S2=0.3038, S3=0.2734, S4=0.1094) vs Standard=0.2315 (< 0.345) |
| Probe 5b (S_250k BABILong Around-L1 DualSpeed vs Standard VAL-ONLY, seed=209 -> STAGE0_HARD_STOP) | FAIL | DualSpeed val_short=0.5367 >= 0.485, a_dist_stack=0.0484, a_diff_stack=+0.3974, dead=0.0, yet L1 starved under L1_aux=0.0 (a_fact_L1=0.1086 < 0.25, a_diff_L1=+0.0979 < 0.18, smear=0.9460); Standard val_short=0.5000, a_fact_L1=0.0270, a_diff_L1=+0.0238 |
| Agent-V Independent Stage-0 Audit (C1/C2/C4 PASS; C3 Both Arms >= 12.0% FAIL; ARCHITECTURAL_HARD_STOP) | FAIL | POST_STAGE0_AUDIT=FAILED (failures=1, exit 1): C1 (370/370 manifest, 449/449 shards), C2 (0 AST violations, 0 wiring bugs via hooks/torch.equal, iso-param, O(1)), C4 (ledger) PASS; C3 dual-GPU kernel parity PASS yet live muP FAIL (DualSpeed 16.35%/12.26%; Standard 12.12%), stage1_unlocked=False, ARCHITECTURAL_HARD_STOP, STAGE0_HARD_STOP |

Code: `python/imm_kernels/persistent_cabinet_v133_cuda.py` 114-6246 `compute_o1_state_bytes_v133 / reference_cabinet_v133_rollout / persistent_cabinet_v133_autograd / check_ast_zero_scaffold_v133 / verify_kernel_parity_v133` (cursor/v1.33-around-l1-dualspeed-scaling); `python/imm_v1_33_scaling/models_1_33.py` 82-1864 `LayerRoleConfig / IMMDualSpeedSingleKernelLayerV133 / IMMDualSpeedV133Model / IMMCoreV133Model / build_mup_optimizer_v133 / build_v133_model` (cursor/v1.33-around-l1-dualspeed-scaling); `python/imm_v1_33_scaling/diagnostics_1_33.py` 294-1272 `extract_babilong_diagnostics_v133 / extract_core_diagnostics_v133 / probe_grad_rms_babilong_v133 / probe_grad_rms_core_v133 / evaluate_per_role_mup_v133` (cursor/v1.33-around-l1-dualspeed-scaling); `python/imm_v1_33_scaling/napkin_probes_1_33.py` 253-1821 `run_probe1a_noop_persistence .. run_probe5b_s250k_val / append_revision_ledger` (cursor/v1.33-around-l1-dualspeed-scaling); `python/verify_v1_33_0_stage0.py` 1-1230 `Independent Stage-0 audit (C1..C4) & dual-GPU parity verifier` (cursor/v1.33-around-l1-dualspeed-scaling).

Links: branch `cursor/v1.33-around-l1-dualspeed-scaling`. store `docs/v1.33-around-l1-dualspeed-10m-scaling-atlas.md`, `VERIFY_V1_33.md`, `public/data/verify_v1_33_0_stage0.json`, `public/data/v1_33_around_l1_scaling/napkin_probes_1_33.json`, `public/data/v1_33_around_l1_scaling/stage0_revision_ledger.json`.
#### Stage 1.34:0-Short-Term-L0-Fade-10M-Scaling-Stage0 — L0 tau=48 Fade + Exact C3 muP + Monotonic 5-Tier H=(1,2,4,6,8), Stage-0 rev_0 & STAGE1_ABORTED_SPEC_AUDIT_INTERCEPT

**FAIL**. Original verdict: STAGE1_ABORTED_SPEC_AUDIT_INTERCEPT. Version: `1.34:0`.

Stage 0 L0 short-term fade (tau=48, rho_persist=0.7165) + Exact C3 muP + monotonic 5-tier H=(1,2,4,6,8) (rev_0=747.28s / 900.0s, pre_rev0_hyperparam_sha256=213bd0c6de5bba7e...) followed by STAGE1_ABORTED_SPEC_AUDIT_INTERCEPT during Stage 1 micro-pools (partial micro_pool_* and pool_* scratch artifacts cleaned; Stage-0 rev_0 ledger and napkin_probes_1_34.json preserved). Dual-GPU CUDA self-test PASS (cuda:0 RTX 5070 max fwd_diff=1.311e-06, max_rel_grad=1.484e-05; cuda:1 RTX 3060 max fwd_diff=1.311e-06, max_rel_grad=1.498e-05; 2,116 B/head; 0 AST violations). Stage-0 Probes 1A/1B/2/3/5b PASS (Probe 2 all muP spreads <= 5.80% < 12.0%, 0 saturated; Probe 3 o1_byte_diff=0 [4,232..33,856 B], RTX 3060 L4M 32k B1=144.50 ms/q <= 145, B4=45.81 ms/q <= 50, RTX 5070 XL_10M B4=1765.17 MiB; Probe 5b S_250k BABILong DualSpeed val_short=0.5083 >= 0.485, a_dist_L1=0.0431, a_fact_L1=0.4033, a_diff_L1=0.3602, dead=0.0; Standard val_short=0.5050), while Probe 4A (0.3750 < 0.95), Probe 4B Core_88k (0.2031 < 0.80; S_250k=0.8477 >= 0.80), and Probe 5a Core_88k VAL-ONLY (DualSpeed=0.2998, Standard=0.2242 < 0.345) FAILED. Stage-1 micro-pools aborted cleanly via STAGE1_ABORTED_SPEC_AUDIT_INTERCEPT before Agent-V audit. Preserves PRs #142..#166 OPEN. public_beat_claim=false. is_general_model=false.

Key numbers: abort_status=STAGE1_ABORTED_SPEC_AUDIT_INTERCEPT, stage0_rev0_preserved=True, all_probes_passed=False, infra_stage0_pass=True, unification_stage0_pass=False, scaling_stage0_pass=True, stage1_unlocked_stage0=True, rev_0_gpu_wall_s=747.2839027007576, probe1a_zero_noop_drift=0.0, probe1a_leak_max_drift=1.1432099711328192e-08, probe1a_min_eig_lam=0.8625794053077698, probe1b_lam_rel=2.115964889526367e-06, probe1b_max_rel_grad_err=6.179543561302125e-07, probe2_max_spread_pct=5.795015076852468, probe2_l0_grad_norm_w_a_spread_pct=5.795015076852468, probe2_l1_mean_abs_z_patron_spread_pct=3.324043818323113, probe2_h_out_rms_spread_pct=4.9830231100064815, probe2_saturated_heads_total=0, probe3_o1_bytes_core_88k=4232, probe3_o1_bytes_s250k=8464, probe3_o1_bytes_l4m=25392, probe3_o1_bytes_xl10m=33856, probe3_l4m_32k_b1_ms_per_q=144.50245449552312, probe3_l4m_32k_b4_ms_per_q=45.80620655906387, probe3_xl10m_32k_b4_peak_vram_mib=1765.1689453125, probe3_future_peek_max=0.0, probe4a_best_val_acc=0.375, probe4b_s250k_best_val_acc=0.84765625, probe4b_core88k_best_val_acc=0.203125, probe5a_core88k_dualspeed_val_composite=0.29976048733668015, probe5a_core88k_standard_val_composite=0.2241983215566727, probe5b_s250k_dualspeed_val_short_acc=0.5083333333333333, probe5b_s250k_standard_val_short_acc=0.505, probe5b_s250k_dualspeed_a_dist_stack=0.05149480507388625, probe5b_s250k_dualspeed_a_diff_stack=0.46997360120658205, probe5b_s250k_dualspeed_a_fact_l1=0.4033049830776589, probe5b_s250k_dualspeed_a_dist_l1=0.04313706639175428, probe5b_s250k_dualspeed_a_diff_l1=0.3601679166859046, probe5b_s250k_dualspeed_corpus_dead_slots_frac=0.0, baseline_verified=370, baseline_expected=370, dataset_shards_verified=449, pg19_distractors_total=2900, public_beat_claim=False, is_general_model=False.

| Arm | Verdict | Note |
|---|---|---|
| Dual-GPU CUDA Kernel Self-Test (RTX 5070 & RTX 3060, AST=0, 2,116 B/head) | PASS | cuda:0 RTX 5070 max fwd_diff=1.311e-06, max_rel_grad=1.484e-05; cuda:1 RTX 3060 max fwd_diff=1.311e-06, max_rel_grad=1.498e-05; ast_violations=0 |
| Probe 1A (T=4096 No-Op Persistence) | PASS | a=0 drift=0.0, a=1e-5 V_mem leak=1.143e-08 < 0.005, min_eig=0.8626 >= 0.30, occ_in_0_1=True |
| Probe 1B (J2 a=1, W_kv2lie=0 Limit, T=32) | PASS | v_hat=5.215e-07, mu_T=7.153e-07, lam_rel=2.116e-06, rel_grad=6.180e-07, cos=0.99999994 |
| Probe 2 (Per-Role Exact C3 muP Width-Invariance 250k..10M) | PASS | All spreads <= 5.80% < 12.0% (L0_grad_norm_w_a=5.80%, L1_z_patron=3.32%, h_out_rms=4.98%), saturated_heads=0 |
| Probe 3 (5-Tier Iso-Param Parity, O(1) State Bytes & 32k Throughput) | PASS | o1_byte_diff=0 (4,232..33,856 B), future_peek=0.0, repeat_diff=0.0, RTX 3060 L4M 32k B1=144.50 ms/q <= 145, B4=45.81 ms/q <= 50, RTX 5070 XL_10M B4=1765.17 MiB |
| Probe 4 (4A Sparse 2-Entity vs 4B Dense Non-Abelian S_3 8-Hop) | FAIL | 4A FAIL (best_val_acc=0.3750 < 0.95); 4B S_250k PASS (0.8477 >= 0.80 in 285 steps), Core_88k FAIL (0.2031 < 0.80) |
| Probe 5 (VAL-ONLY Benchmark: 5a Core_88k FAIL & 5b S_250k BABILong PASS, seed=209) | FAIL | 5a Core_88k FAIL (DualSpeed=0.2998, Standard=0.2242 < 0.345); 5b S_250k PASS (DualSpeed val_short=0.5083 >= 0.485, a_dist_L1=0.0431, a_fact_L1=0.4033, a_diff_L1=0.3602; Standard val_short=0.5050) |
| Stage-1 Micro-Pools (STAGE1_ABORTED_SPEC_AUDIT_INTERCEPT) | FAIL | STAGE1_ABORTED_SPEC_AUDIT_INTERCEPT: Stage-1 micro-pools aborted cleanly; partial scratch micro_pool_* and pool_* files removed; Stage-0 rev_0 ledger and napkin_probes_1_34.json preserved |

Code: `python/imm_kernels/persistent_cabinet_v134_cuda.py` 1-6518 `persistent_cabinet_v134_autograd / reference_cabinet_v134_rollout / check_ast_zero_scaffold_v134` (cursor/v1.34-short-term-l0-fade-10m-scaling); `python/imm_v1_34_fade_scaling/models_1_34.py` 1-1892 `IMMDualSpeedSingleKernelLayerV134 / IMMDualSpeedV134Model / build_mup_optimizer_v134` (cursor/v1.34-short-term-l0-fade-10m-scaling); `python/imm_v1_34_fade_scaling/napkin_probes_1_34.py` 1-1886 `run_probe1a_noop_persistence .. run_probe5b_s250k_val / append_revision_ledger` (cursor/v1.34-short-term-l0-fade-10m-scaling).

Links: branch `cursor/v1.34-short-term-l0-fade-10m-scaling`. store `public/data/v1_34_fade_scaling/v1_34_abort_status.json`, `public/data/v1_34_fade_scaling/napkin_probes_1_34.json`, `public/data/v1_34_fade_scaling/stage0_revision_ledger.json`.
#### Stage 1.35:0-Linear-Key-Fade-10M-Scaling-Stage0 — Linear Key-Write (eta_k) + L0 tau=48 Fade + Exact C3 muP, Agent-V VERIFIED_CLEAN (spec_diff_violations=0) & ARCHITECTURAL_HARD_STOP

**FAIL**. Verify: VERIFIED_CLEAN. Version: `1.35:0`.

Stage 0 Linear Key-Write (eta_k = (1.02*g)/(g+0.02)) + L0 short-term fade (tau=48, rho_persist=0.7165) + Exact C3 muP + un-choked kv_wz lr (std=0.05 init) + Core post_init Fix 4 (rev_0=702.35s / 900.0s, pre_rev0_hyperparam_sha256=78a0d5d72d37f818..., 1/3 revisions, zero Bucket C tuning) & independent Agent-V Gate-0 audit (verify_v1_35_0_stage0.py: POST_STAGE0_AUDIT=VERIFIED_CLEAN, spec_diff_violations=0, failures=0, triage_classification=ARCHITECTURAL_HARD_STOP, code_wiring_bugs=0 verified via register_forward_pre_hook + torch.equal; 370/370 baseline SHA-256, 449/449 shards, 2,900 PG-19 distractors [0 overlap], 0/0/0 AST violations, op2_absent=True, shared_layer_unified=True, p_l0_bypass_drop=0.0, val_only_zero_test_access=True, zero_eager_training=True; dual-GPU IEEE FP32 parity PASS on cuda:0 RTX 5070 [fp64_fwd=2.891e-06, rel_grad=2.796e-05, eta_k_err=3.226e-08, rep=0.0] & cuda:1 RTX 3060 [fp64_fwd=2.891e-06, rel_grad=1.541e-05, eta_k_err=3.226e-08, rep=0.0]). Fix 2 (eta_k linear key-write) collapsed Probe 5b err_unwritten_or_evicted_frac from 0.7661 to 0.0000 (DualSpeed) / 0.0203 (Standard), Probe 1A/1B/3 PASS (o1_byte_diff=0 [4,232..33,856 B], RTX 3060 L4M 32k B1=138.79 ms/q <= 155, B4=43.19 ms/q <= 52, RTX 5070 XL_10M B4=1763.14 MiB), C3 muP width spreads PASS <= 12.0% (DualSpeed=10.74% [10.7354%], Standard=10.10% [10.1029%], 0 saturated heads), DualSpeed L1 achieved a_fact_L1=0.4642, a_dist_L1=0.0553, a_diff_L1=+0.4089, val_short=0.5033, and IMM-Standard PASSED Probe 5b (val_short=0.5067, a_fact_L1=0.2566, a_dist_L1=0.0247, a_diff_L1=+0.2318, dead=0.000, unwritten=0.0203). However, STAGE0_HARD_STOP blockers tripped: DualSpeed Probe 5b corpus_dead_slots_frac=0.1875 > 0.125, Probe 2 XL_10M init_a_0_L0_minus_L1=0.0457 < 0.05, Probe 4A=0.3672 < 0.95, Probe 4B Core_88k=0.2070 < 0.80 (S_250k=0.8164 >= 0.80), and Probe 5a Core_88k VAL-ONLY DualSpeed=0.2341 / Standard=0.2227 < 0.345 (stage1_unlocked=False, Stages 1 & 2 skipped). Preserves PRs #142..#166 OPEN. public_beat_claim=false. is_general_model=false.

Key numbers: post_stage0_audit=VERIFIED_CLEAN, spec_diff_violations=0, audit_failures=0, triage_classification=ARCHITECTURAL_HARD_STOP, funnel_decision=STAGE0_HARD_STOP, all_probes_passed=False, infra_stage0_pass=False, unification_stage0_pass=False, scaling_stage0_pass=False, stage1_unlocked=False, cumulative_gpu_wall_s=702.3547306661494, code_wiring_bugs=0, eta_k_err_cuda0=3.2261882054740454e-08, eta_k_err_cuda1=3.2261882054740454e-08, probe1a_zero_noop_drift=0.0, probe1a_leak_max_drift=1.1432099711328192e-08, probe1a_min_eig_lam=0.8622130155563354, probe1b_lam_rel=2.115964889526367e-06, probe1b_max_rel_grad_err=6.179543561302125e-07, probe2_dualspeed_max_spread_pct=10.735409275049305, probe2_standard_max_spread_pct=10.102900549650522, probe2_xl10m_init_a0_gap=0.0457404013723135, probe2_saturated_heads_total=0, probe3_o1_bytes_core_88k=4232, probe3_o1_bytes_s250k=8464, probe3_o1_bytes_l4m=25392, probe3_o1_bytes_xl10m=33856, probe3_l4m_32k_b1_ms_per_q=138.79164250101894, probe3_l4m_32k_b4_ms_per_q=43.192309865844436, probe3_xl10m_32k_b4_peak_vram_mib=1763.1376953125, probe3_future_peek_max=0.0, probe4a_best_val_acc=0.3671875, probe4b_s250k_best_val_acc=0.81640625, probe4b_core88k_best_val_acc=0.20703125, probe5a_core88k_dualspeed_val_composite=0.23409626709431894, probe5a_core88k_standard_val_composite=0.22270511244607688, probe5b_s250k_dualspeed_val_short_acc=0.5033333333333333, probe5b_s250k_standard_val_short_acc=0.5066666666666667, probe5b_s250k_dualspeed_a_fact_l1=0.4641733291063343, probe5b_s250k_dualspeed_a_dist_l1=0.05528236365712173, probe5b_s250k_dualspeed_a_diff_l1=0.40889096544921255, probe5b_s250k_dualspeed_corpus_dead_slots_frac=0.1875, probe5b_s250k_dualspeed_err_unwritten=0.0, probe5b_s250k_standard_a_fact_l1=0.25656158180054056, probe5b_s250k_standard_a_dist_l1=0.02473813619957587, probe5b_s250k_standard_a_diff_l1=0.23182344560096468, probe5b_s250k_standard_corpus_dead_slots_frac=0.0, probe5b_s250k_standard_err_unwritten=0.02027027027027027, baseline_verified=370, baseline_expected=370, dataset_shards_verified=449, pg19_distractors_total=2900, public_beat_claim=False, is_general_model=False.

| Arm | Verdict | Note |
|---|---|---|
| Dual-GPU CUDA Kernel & Model Parity (eta_k linear key-write + DualSpeed Preset, J2 a=1, S_250k & Core_88k on RTX 5070 & RTX 3060) | PASS | cuda:0 RTX 5070 fp64_fwd=2.891e-06, rel_grad=2.796e-05, eta_k_err=3.226e-08; cuda:1 RTX 3060 fp64_fwd=2.891e-06, rel_grad=1.541e-05, eta_k_err=3.226e-08; 0 AST violations; 0 B no_grad ckpt |
| Probe 1A (T=4096 No-Op Persistence) | PASS | a=0 drift=0.0 across all 7 states, a=1e-5 V_mem leak=1.143e-08 < 0.005, min_eig=0.8622 >= 0.30, occ_in_0_1=True |
| Probe 1B (J2 a=1, W_kv2lie=0 Limit, T=32) | PASS | v_hat=5.215e-07, mu_T=7.153e-07, lam_rel=2.116e-06, rel_grad=6.180e-07, cos=0.99999994 |
| Probe 2 (Per-Role Exact C3 muP Width-Invariance 250k..10M, Step-0 Grads & 1,000-Init Sweep) | FAIL | C3 spreads <= 12.0% (DualSpeed=10.74%, Standard=10.10%, 0 saturated, 0/1000 locked), yet DualSpeed XL_10M init_a_0_L0_minus_L1=0.0457 < 0.05 |
| Probe 3 (5-Tier Iso-Param Parity, O(1) State Bytes & 32k Throughput) | PASS | 5-tier non_emb in +-3%, o1_byte_diff=0 (4,232..33,856 B), future_peek=0.0, rep=0.0, RTX 3060 L4M 32k B1=138.79 ms/q <= 155, B4=43.19 ms/q <= 52, RTX 5070 XL_10M B4=1763.14 MiB |
| Probe 4 (4A Sparse 2-Entity vs 4B Dense Non-Abelian S_3 8-Hop) | FAIL | 4A FAIL (best_val_acc=0.3672 < 0.95); 4B S_250k PASS (0.8164 >= 0.80 in 255 steps), Core_88k FAIL (0.2070 < 0.80) |
| Probe 5a (Core_88k Timescale-Symmetry Ablation VAL-ONLY, seed=209 -> STAGE0_HARD_STOP) | FAIL | DualSpeed=0.2341 (S1=0.2666, S2=0.3377, S3=0.2227, S4=0.1094) vs Standard=0.2227 (< 0.345) |
| Probe 5b (S_250k BABILong Linear Key-Write DualSpeed vs Standard VAL-ONLY, seed=209 -> STAGE0_HARD_STOP) | FAIL | eta_k collapsed err_unwritten 0.7661->0.0000/0.0203; DualSpeed val_short=0.5033, a_fact_L1=0.4642, a_dist_L1=0.0553, a_diff_L1=+0.4089 yet corpus_dead_slots_frac=0.1875 > 0.125; Standard PASS (0.5067, a_diff_L1=+0.2318, dead=0.000) |
| Agent-V Independent Stage-0 Audit (POST_STAGE0_AUDIT=VERIFIED_CLEAN, spec_diff_violations=0, ARCHITECTURAL_HARD_STOP) | VERIFIED | POST_STAGE0_AUDIT=VERIFIED_CLEAN (spec_diff_violations=0, failures=0): 370/370 manifest, 449/449 shards, 0 AST violations, 0 wiring bugs via hooks/torch.equal, dual-GPU parity PASS, stage1_unlocked=False, ARCHITECTURAL_HARD_STOP, STAGE0_HARD_STOP |

Code: `python/imm_kernels/persistent_cabinet_v135_cuda.py` 115-6528 `compute_o1_state_bytes_v135 / reference_cabinet_v135_rollout / persistent_cabinet_v135_autograd / check_ast_zero_scaffold_v135 / verify_kernel_parity_v135` (cursor/v1.35-linear-key-fade-10m-scaling); `python/imm_v1_35_scaling/models_1_35.py` 82-1886 `LayerRoleConfig / IMMDualSpeedSingleKernelLayerV135 / IMMDualSpeedV135Model / IMMCoreV135Model / build_mup_optimizer_v135 / build_v135_model` (cursor/v1.35-linear-key-fade-10m-scaling); `python/imm_v1_35_scaling/diagnostics_1_35.py` 295-1287 `extract_babilong_diagnostics_v135 / extract_core_diagnostics_v135 / probe_grad_rms_babilong_v135 / evaluate_per_role_mup_v135` (cursor/v1.35-linear-key-fade-10m-scaling); `python/imm_v1_35_scaling/napkin_probes_1_35.py` 259-1897 `run_probe1a_noop_persistence .. run_probe5b_s250k_val / append_revision_ledger` (cursor/v1.35-linear-key-fade-10m-scaling); `python/verify_v1_35_0_stage0.py` 1-1756 `Independent Gate-0 audit (spec_diff_violations=0, C1..C4 & dual-GPU parity)` (cursor/v1.35-linear-key-fade-10m-scaling).

Links: branch `cursor/v1.35-linear-key-fade-10m-scaling`. store `docs/v1.35-linear-key-fade-10m-scaling-atlas.md`, `VERIFY_V1_35_STAGE0.md`, `public/data/verify_v1_35_0_stage0.json`, `public/data/v1_35_linear_key_scaling/napkin_probes_1_35.json`, `public/data/v1_35_linear_key_scaling/stage0_revision_ledger.json`.
#### Stage 1.36:0-DualSpeed-2004B-10M-Scaling-Stage0 — DualSpeed L0 VIP + Lossless 2,004 B SPD8 + 4D v0_seq, Gate-0 VERIFIED_CLEAN (Gemini 4 Hydrogen XHigh, spec_diff_violations=0) & ARCHITECTURAL_HARD_STOP

**FAIL**. Verify: VERIFIED_CLEAN. Version: `1.36:0`.

Stage 0 DualSpeed_L0 VIP shielding (b_open=0.75, gamma_vip=1.50 frozen, theta_vip=None, b_bar=-8.0 frozen, tau=48, rho_persist=0.7165) + lossless 2,004 B/head SPD8 upper-triangular packing (pack_spd8_upper / unpack_spd8_upper, lam_utri [...,36]=144 B/head, roundtrip/grad diff=0.0) + 4D v0_seq contraction (grad diff=4.77e-7 [4.768e-07 M_1M, <=9.537e-07 across tiers], VRAM 176.2->50.5 MB, 0 5D tensors) + eta_k=(1.02*g)/(g+0.02) (rev_0=711.825s / 900.0s, pre_rev0_hyperparam_sha256=adf940227afec647..., 1/3 revisions, zero Bucket C tuning) & independent Gate-0 audit by Gemini 4 Hydrogen XHigh (verify_v1_36_0_stage0.py: POST_STAGE0_AUDIT=VERIFIED_CLEAN, spec_diff_violations=0, failures=0, triage_classification=ARCHITECTURAL_HARD_STOP, code_wiring_bugs=0 verified via register_forward_pre_hook + torch.equal; 370/370 baseline SHA-256, 449/449 shards, 2,900 PG-19 distractors [0 overlap], 0/0/0 AST violations, op2_absent=True, shared_layer_unified=True, p_l0_bypass_drop=0.0, val_only_zero_test_access=True, zero_eager_training=True; dual-GPU IEEE FP32 parity PASS on cuda:0 RTX 5070 [fp64_fwd=2.891e-06, rel_grad=2.796e-05, eta_k_err=2.558e-08, rep=0.0] & cuda:1 RTX 3060 [fp64_fwd=2.891e-06, rel_grad=1.541e-05, eta_k_err=2.558e-08, rep=0.0]). Probes 1A, 1B, 2, 3, and 4A ALL PASSED (infra_stage0_pass=True): o1_byte_diff=0 [4,008..32,064 B], Probe 2 C3 spreads <= 12.0% (DualSpeed=9.86% [9.8610%], Standard=10.10% [10.1029%], 0 saturated, XL_10M init_a_0_L0_minus_L1=0.0877>=0.05), Probe 3 RTX 3060 L4M 32k B1=145.52 ms/q <= 155, B4=46.75 ms/q <= 52, Probe 4A=0.9531 >= 0.95 in 80 steps, Probe 4B S_250k=0.8359 >= 0.80. On Probe 5b S_250k BABILong VAL-ONLY (seed=209), DualSpeed lifted val_short=0.5317, held a_fact_L1=0.2913, a_dist_L1=0.0426, a_diff_L1=+0.2486, err_unwritten=0.0107 (err_slot_collision_smear=0.9395, err_isolated_readout=0.0498), and reduced dead slots 0.1875->0.15625 (5/32), while IMM-Standard PASSED Probe 5b (val_short=0.5017, a_fact_L1=0.4147, a_dist_L1=0.1266, a_diff_L1=+0.2881, dead=0.0, unwritten=0.0535). However, STAGE0_HARD_STOP blockers tripped: DualSpeed Probe 5b corpus_dead_slots_frac=0.15625 > 0.125, Probe 4B Core_88k=0.2305 < 0.80, and Probe 5a Core_88k VAL-ONLY DualSpeed=0.2168 / Standard=0.2281 < 0.345 (stage1_unlocked=False, Stages 1 & 2 skipped). Preserves PRs #142..#168 OPEN. public_beat_claim=false. is_general_model=false.

Key numbers: post_stage0_audit=VERIFIED_CLEAN, spec_diff_violations=0, audit_failures=0, triage_classification=ARCHITECTURAL_HARD_STOP, funnel_decision=STAGE0_HARD_STOP, all_probes_passed=False, infra_stage0_pass=True, unification_stage0_pass=False, scaling_stage0_pass=False, stage1_unlocked=False, cumulative_gpu_wall_s=711.8250497137196, code_wiring_bugs=0, eta_k_err_cuda0=2.5578726692288e-08, eta_k_err_cuda1=2.5578726692288e-08, spd8_pack_unpack_diff=0.0, v0_seq_4d_grad_diff_m1m=4.76837158203125e-07, probe1a_zero_noop_drift=0.0, probe1a_leak_max_drift=1.1432099711328192e-08, probe1a_min_eig_lam=0.8622130155563354, probe1b_lam_rel=2.115964889526367e-06, probe1b_max_rel_grad_err=6.179543561302125e-07, probe2_dualspeed_max_spread_pct=9.860955025703982, probe2_standard_max_spread_pct=10.102898692182002, probe2_xl10m_init_a0_gap=0.08767004683613777, probe2_saturated_heads_total=0, probe3_o1_bytes_core_88k=4008, probe3_o1_bytes_s250k=8016, probe3_o1_bytes_m1m=16032, probe3_o1_bytes_l4m=24048, probe3_o1_bytes_xl10m=32064, probe3_l4m_32k_b1_ms_per_q=145.51717095309868, probe3_l4m_32k_b4_ms_per_q=46.74555698875338, probe3_xl10m_32k_b4_peak_vram_mib=1766.06884765625, probe3_future_peek_max=0.0, probe4a_best_val_acc=0.953125, probe4b_s250k_best_val_acc=0.8359375, probe4b_core88k_best_val_acc=0.23046875, probe5a_core88k_dualspeed_val_composite=0.21675565202185867, probe5a_core88k_standard_val_composite=0.22811864185226788, probe5b_s250k_dualspeed_val_short_acc=0.5316666666666666, probe5b_s250k_standard_val_short_acc=0.5016666666666667, probe5b_s250k_dualspeed_a_fact_l1=0.2912552591987877, probe5b_s250k_dualspeed_a_dist_l1=0.04260578036415864, probe5b_s250k_dualspeed_a_diff_l1=0.24864947883462907, probe5b_s250k_dualspeed_corpus_dead_slots_frac=0.15625, probe5b_s250k_dualspeed_err_unwritten=0.010676156583629894, probe5b_s250k_dualspeed_err_collision_smear=0.9395017793594306, probe5b_s250k_dualspeed_err_isolated_readout=0.0498220640569395, probe5b_s250k_standard_a_fact_l1=0.4147180295082237, probe5b_s250k_standard_a_dist_l1=0.12659717481599214, probe5b_s250k_standard_a_diff_l1=0.28812085469223153, probe5b_s250k_standard_corpus_dead_slots_frac=0.0, probe5b_s250k_standard_err_unwritten=0.05351170568561873, baseline_verified=370, baseline_expected=370, dataset_shards_verified=449, pg19_distractors_total=2900, public_beat_claim=False, is_general_model=False.

| Arm | Verdict | Note |
|---|---|---|
| Dual-GPU CUDA Kernel & Model Parity (2,004 B SPD8 utri + 4D v0_seq + DualSpeed L0 VIP, J2 a=1, S_250k & Core_88k on RTX 5070 & RTX 3060) | PASS | cuda:0 RTX 5070 fp64_fwd=2.891e-06, rel_grad=2.796e-05, eta_k_err=2.558e-08; cuda:1 RTX 3060 fp64_fwd=2.891e-06, rel_grad=1.541e-05, eta_k_err=2.558e-08; pack/unpack=0.0; 4D v0_seq grad diff=4.77e-7, VRAM 176.2->50.5 MB; 0 AST violations; 0 B no_grad ckpt |
| Probe 1A (T=4096 No-Op Persistence) | PASS | a=0 drift=0.0 across all 7 states, a=1e-5 V_mem leak=1.143e-08 < 0.005, min_eig=0.8622 >= 0.30, pack_diff=0.0, occ_in_0_1=True |
| Probe 1B (J2 a=1, W_kv2lie=0 Limit, T=32) | PASS | v_hat=5.215e-07, mu_T=7.153e-07, lam_rel=2.116e-06, rel_grad=6.180e-07, cos=0.99999994 |
| Probe 2 (Per-Role Exact C3 muP Width-Invariance 250k..10M, Step-0 Grads & 1,000-Init Sweep) | PASS | C3 spreads <= 12.0% (DualSpeed=9.86%, Standard=10.10%, 0 saturated, 0/1000 locked); DualSpeed XL_10M init_a_0_L0_minus_L1=0.0877 >= 0.05 |
| Probe 3 (5-Tier Iso-Param Parity, 2,004 B/head O(1) State Bytes & 32k Throughput) | PASS | 5-tier non_emb in +-3%, o1_byte_diff=0 (4,008..32,064 B), future_peek=0.0, rep=0.0, RTX 3060 L4M 32k B1=145.52 ms/q <= 155, B4=46.75 ms/q <= 52, RTX 5070 XL_10M B4=1766.07 MiB |
| Probe 4 (4A Sparse 2-Entity vs 4B Dense Non-Abelian S_3 8-Hop) | FAIL | 4A PASS (best_val_acc=0.9531 >= 0.95 in 80 steps, dead=0.0); 4B S_250k PASS (0.8359 >= 0.80 in 330 steps), Core_88k FAIL (0.2305 < 0.80) |
| Probe 5a (Core_88k Timescale-Symmetry Ablation VAL-ONLY, seed=209 -> STAGE0_HARD_STOP) | FAIL | DualSpeed=0.2168 (S1=0.2626, S2=0.3075, S3=0.2031, S4=0.0938) vs Standard=0.2281 (< 0.345) |
| Probe 5b (S_250k BABILong DualSpeed L0 VIP vs Standard VAL-ONLY, seed=209 -> STAGE0_HARD_STOP) | FAIL | DualSpeed val_short=0.5317, a_fact_L1=0.2913, a_dist_L1=0.0426, a_diff_L1=+0.2486, err_unwritten=0.0107, collision_smear=0.9395, isolated=0.0498 yet corpus_dead_slots_frac=0.15625 > 0.125; Standard PASS (0.5017, a_diff_L1=+0.2881, dead=0.0, err_unwritten=0.0535) |
| Independent Stage-0 Audit (Gemini 4 Hydrogen XHigh, POST_STAGE0_AUDIT=VERIFIED_CLEAN, spec_diff_violations=0, ARCHITECTURAL_HARD_STOP) | VERIFIED | POST_STAGE0_AUDIT=VERIFIED_CLEAN (spec_diff_violations=0, failures=0): 370/370 manifest, 449/449 shards, 0 AST violations, 0 wiring bugs via hooks/torch.equal, dual-GPU parity PASS, stage1_unlocked=False, ARCHITECTURAL_HARD_STOP, STAGE0_HARD_STOP |

Code: `python/imm_kernels/persistent_cabinet_v136_cuda.py` 104-6819 `pack_spd8_upper / unpack_spd8_upper / compute_o1_state_bytes_v136 / reference_cabinet_v136_rollout / persistent_cabinet_v136_autograd / check_ast_zero_scaffold_v136 / verify_kernel_parity_v136` (cursor/v1.36-dualspeed-2004b-10m-scaling); `python/imm_v1_36_scaling/models_1_36.py` 99-1909 `LayerRoleConfig / IMMDualSpeedSingleKernelLayerV136 / IMMDualSpeedV136Model / IMMCoreV136Model / build_mup_optimizer_v136 / build_v136_model` (cursor/v1.36-dualspeed-2004b-10m-scaling); `python/imm_v1_36_scaling/diagnostics_1_36.py` 87-1290 `extract_babilong_diagnostics_v136 / extract_core_diagnostics_v136 / probe_grad_rms_babilong_v136 / evaluate_per_role_mup_v136` (cursor/v1.36-dualspeed-2004b-10m-scaling); `python/imm_v1_36_scaling/napkin_probes_1_36.py` 269-1936 `run_probe1a_noop_persistence .. run_probe5b_s250k_val / append_revision_ledger` (cursor/v1.36-dualspeed-2004b-10m-scaling); `python/verify_v1_36_0_stage0.py` 134-2481 `Independent Gate-0 audit (Gemini 4 Hydrogen XHigh: spec_diff_violations=0, C1..C4 & dual-GPU parity)` (cursor/v1.36-dualspeed-2004b-10m-scaling).

Links: branch `cursor/v1.36-dualspeed-2004b-10m-scaling`. store `docs/v1.36-dualspeed-2004b-10m-scaling-atlas.md`, `VERIFY_V1_36_STAGE0.md`, `public/data/verify_v1_36_0_stage0.json`, `public/data/v1_36_dualspeed_2004b_scaling/napkin_probes_1_36.json`, `public/data/v1_36_dualspeed_2004b_scaling/stage0_revision_ledger.json`.
#### Stage 1.37:0-Fused-4Bank-Latency-10M-Scaling-Stage0 — 5D-Free Fused 4-Bank + 135-Way GEMM + Smooth z_slot & gamma_vip=3.00, Gate-0 VERIFIED_CLEAN (Gemini 4 Hydrogen XHigh, spec_diff_violations=0) & ARCHITECTURAL_HARD_STOP

**FAIL**. Verify: VERIFIED_CLEAN. Version: `1.37:0`.

Stage 0 5D-free in-kernel 4-bank fusion (all_5d_step_tensors_count=0 in eval() & train() across S_250k..XL_10M, cuda_atomicAdd_count=0, bwd_static_smem=0 B, bwd_dynamic_smem_c16=42944<=49152 B, repeat_diff=0.0) + 135-way single-GEMM u_seq + 2-to-1 encode_dual (gemm135_fwd<=9.537e-7, gemm135_grad<=7.629e-6, dual_fwd=0.0) + lossless 2,004 B/head SPD8 upper packing (pack/unpack=0.0, o1_byte_diff=0) + smooth (-3, +3) z_slot (unit slope 1.000000 at z_c=0) + DualSpeed_L0 frozen gamma_vip=3.00 (b_open=0.75, theta_vip=None, b_bar=-8.0 frozen, tau=48, rho_persist=0.7165; rev_0=747.390s / 900.0s, pre_rev0_hyperparam_sha256=0443abcffb0f57fb..., 1/3 revisions, zero Bucket C tuning) & independent Gate-0 audit by Gemini 4 Hydrogen XHigh (verify_v1_37_0_stage0.py: POST_STAGE0_AUDIT=VERIFIED_CLEAN, spec_diff_violations=0, failures=0, triage_classification=ARCHITECTURAL_HARD_STOP, code_wiring_bugs=0 verified via register_forward_pre_hook + torch.equal; 370/370 baseline SHA-256, 449/449 shards, 2,900 PG-19 distractors [0 overlap], 0/0/0 AST violations, op2_absent=True, shared_layer_unified=True, p_l0_bypass_drop=0.0, val_only_zero_test_access=True, zero_eager_training=True; dual-GPU IEEE FP32 parity PASS on cuda:0 RTX 5070 [fp64_fwd=5.186e-06, rel_grad=1.328e-05, eta_k_err=2.718e-08/2.975e-08, rep=0.0] & cuda:1 RTX 3060 [fp64_fwd=5.186e-06, rel_grad=1.429e-05, eta_k_err=2.718e-08/2.975e-08, rep=0.0]). Scaling & throughput breakthroughs (scaling_stage0_pass=True): Probe 1A PASS (a=0 drift=0.0, a=1e-5 V_mem=1.324e-08, min_eig=0.4219), Probe 2 C3 PASS (DualSpeed=9.77% [9.7695%], Standard=10.16% [10.1571%], 0 saturated, 0/1000 locked, XL_10M init_a_0_L0_minus_L1=0.0877>=0.05), Probe 3 32k latency PASS (RTX 3060 L4M 32k B1=128.14 ms/q<=155 [vs 145.91 unfused], B4=41.10 ms/q<=52 [vs 46.02 unfused]; RTX 5070 L4M B4 1.16x [33.51->28.96 ms/q], XL_10M B1=1.19x [117.51->98.54 ms/q], T=512 B=64 train 1.04x..1.23x speedup), Probe 4A=0.9922 PASS (dead=0.0000), Probe 4B S_250k=0.8516 PASS, and Probe 5b S_250k BABILong VAL-ONLY (seed=209) PASSED on BOTH arms: DualSpeed val_short=0.5100, a_fact_L1=0.5066, a_dist_L1=0.0814, a_diff_L1=+0.4253, corpus_dead_slots_frac=0.0000, active_write_dead_slots_frac=0.0000, err_unwritten=0.1701 (collision_smear=0.7653, isolated=0.0646); Standard val_short=0.5067, a_fact_L1=0.2766, a_dist_L1=0.0564, a_diff_L1=+0.2202, dead=0.0000, err_unwritten=0.0236. STAGE0_HARD_STOP blockers (0 code bugs): Probe 1B mu0 max_rel_grad_err=2.58e-5 > 1e-5 (cos=0.99999988); Probe 3 T=512 B=64 fused-vs-unfused rel grad diff M_1M=4.44e-5 / L_4M=7.38e-4 / XL_10M=1.66e-3 > 3e-5 (abs<=2.15e-7, cos>=0.999999996, fwd<=9.89e-6<=1e-5; FP32 accumulation order); Probe 4B Core_88k=0.2188 < 0.80; Probe 5a Core_88k VAL-ONLY DualSpeed=0.2752 / Standard=0.2416 < 0.345 (stage1_unlocked=False, Stages 1 & 2 skipped). Preserves PRs #142..#170 OPEN. public_beat_claim=false. is_general_model=false.

Key numbers: post_stage0_audit=VERIFIED_CLEAN, spec_diff_violations=0, audit_failures=0, triage_classification=ARCHITECTURAL_HARD_STOP, funnel_decision=STAGE0_HARD_STOP, all_probes_passed=False, infra_stage0_pass=False, unification_stage0_pass=False, scaling_stage0_pass=True, stage1_unlocked=False, cumulative_gpu_wall_s=747.390420505777, code_wiring_bugs=0, all_5d_step_tensors_count=0, eta_k_err_cuda0_r8=2.718061253847992e-08, eta_k_err_cuda1_r8=2.718061253847992e-08, spd8_pack_unpack_diff=0.0, probe1a_zero_noop_drift=0.0, probe1a_leak_max_drift=1.3239812801657536e-08, probe1a_min_eig_lam=0.4219449758529663, probe1b_lam_rel=2.2590820663026534e-06, probe1b_max_rel_grad_err=2.5824614567682147e-05, probe1b_min_grad_cos=0.9999998807907104, probe2_dualspeed_max_spread_pct=9.769529919862418, probe2_standard_max_spread_pct=10.157107724009666, probe2_xl10m_init_a0_gap=0.08766908757388592, probe2_saturated_heads_total=0, probe3_o1_bytes_core_88k=4008, probe3_o1_bytes_s250k=8016, probe3_o1_bytes_m1m=16032, probe3_o1_bytes_l4m=24048, probe3_o1_bytes_xl10m=32064, probe3_rtx3060_l4m_32k_b1_ms_per_q=128.13518149778247, probe3_rtx3060_l4m_32k_b4_ms_per_q=41.09537063050084, probe3_rtx5070_l4m_32k_b4_speedup_x=1.1570884046176177, probe3_rtx5070_xl10m_32k_b1_fused_ms_per_q=98.53582998039201, probe3_rtx5070_xl10m_32k_b4_fused_ms_per_q=32.666005252394825, probe3_ab_max_fwd_diff_vs_unfused=9.894371032714844e-06, probe3_ab_max_grad_rel_diff_vs_unfused=0.0016613510324520516, probe3_ab_xl10m_near_zero_grad_abs_diff=2.1458981791511178e-07, probe3_future_peek_max=0.0, probe4a_best_val_acc=0.9921875, probe4b_s250k_best_val_acc=0.8515625, probe4b_core88k_best_val_acc=0.21875, probe5a_core88k_dualspeed_val_composite=0.2752486811015822, probe5a_core88k_standard_val_composite=0.2416135923739267, probe5b_s250k_dualspeed_val_short_acc=0.51, probe5b_s250k_standard_val_short_acc=0.5066666666666667, probe5b_s250k_dualspeed_a_fact_l1=0.5066459392194317, probe5b_s250k_dualspeed_a_dist_l1=0.0813738089333133, probe5b_s250k_dualspeed_a_diff_l1=0.4252721302861184, probe5b_s250k_dualspeed_corpus_dead_slots_frac=0.0, probe5b_s250k_dualspeed_active_write_dead_slots_frac=0.0, probe5b_s250k_dualspeed_err_unwritten=0.17006802721088435, probe5b_s250k_dualspeed_err_collision_smear=0.7653061224489796, probe5b_s250k_dualspeed_err_isolated_readout=0.06462585034013606, probe5b_s250k_standard_a_fact_l1=0.2766381511682312, probe5b_s250k_standard_a_dist_l1=0.05644987521708753, probe5b_s250k_standard_a_diff_l1=0.22018827595114368, probe5b_s250k_standard_corpus_dead_slots_frac=0.0, probe5b_s250k_standard_err_unwritten=0.02364864864864865, baseline_verified=370, baseline_expected=370, dataset_shards_verified=449, pg19_distractors_total=2900, public_beat_claim=False, is_general_model=False.

| Arm | Verdict | Note |
|---|---|---|
| Dual-GPU CUDA Kernel & Model Parity (5D-Free 4-Bank Fusion + 135-Way GEMM + 2,004 B SPD8 + Smooth z_slot + gamma_vip=3.00 on RTX 5070 & RTX 3060) | PASS | cuda:0 RTX 5070 fp64_fwd=5.186e-06, rel_grad=1.328e-05, eta_k_err=2.718e-08/2.975e-08; cuda:1 RTX 3060 fp64_fwd=5.186e-06, rel_grad=1.429e-05; all_5d_step_tensors_count=0, atomicAdd=0, bwd_static_smem=0 B, bwd_dyn_c16=42944 B, repeat_diff=0.0; 0 AST violations; 0 B no_grad ckpt |
| Probe 1A (T=4096 No-Op Persistence) | PASS | a=0 drift=0.0 across all 7 states, a=1e-5 V_mem leak=1.324e-08 < 0.005, min_eig=0.4219 >= 0.30, pack_diff=0.0, occ_in_0_1=True |
| Probe 1B (J2 a=1, W_kv2lie=0 Limit, T=32 -> FP32 mu0 Rel Grad) | FAIL | v_hat=1.296e-06, mu_T=9.000e-06, lam_rel=2.259e-06, cos=0.99999988, yet mu0 max_rel_grad_err=2.582e-05 > 1e-5 (FP32 accumulation) |
| Probe 2 (Per-Role Exact C3 muP Width-Invariance 250k..10M, Step-0 Grads & 1,000-Init Sweep) | PASS | C3 spreads <= 12.0% (DualSpeed=9.77%, Standard=10.16%, 0 saturated, 0/1000 locked); DualSpeed XL_10M init_a_0_L0_minus_L1=0.0877 >= 0.05 |
| Probe 3 (5-Tier Iso-Param, 32k Latency & Unfused-vs-Fused A/B Parity) | FAIL | RTX 3060 L4M 32k B1=128.14 <= 155, B4=41.10 <= 52 (vs 145.91/46.02 unfused); RTX 5070 L4M B4 1.16x, XL_10M B1 1.19x, all_5d=0; S_250k grad_rel=1.37e-5 PASS, yet M_1M=4.44e-5 / L_4M=7.38e-4 / XL_10M=1.66e-3 > 3e-5 (abs<=2.15e-7, cos>=0.999999996, fwd<=9.89e-6) |
| Probe 4 (4A Sparse 2-Entity vs 4B Dense Non-Abelian S_3 8-Hop) | FAIL | 4A PASS (best_val_acc=0.9922 >= 0.95 in 100 steps, dead=0.0000); 4B S_250k PASS (0.8516 >= 0.80 in 240 steps), Core_88k FAIL (0.2188 < 0.80) |
| Probe 5a (Core_88k Timescale-Symmetry Ablation VAL-ONLY, seed=209 -> STAGE0_HARD_STOP) | FAIL | DualSpeed=0.2752 (S1=0.2615, S2=0.3434, S3=0.3242, S4=0.1719) vs Standard=0.2416 (< 0.345) |
| Probe 5b (S_250k BABILong DualSpeed L0 gamma_vip=3.00 vs Standard VAL-ONLY, seed=209) | PASS | BOTH arms PASS: DualSpeed val_short=0.5100, a_fact_L1=0.5066, a_dist_L1=0.0814, a_diff_L1=+0.4253, corpus_dead_slots_frac=0.0000, active_write_dead_slots_frac=0.0000, err_unwritten=0.1701, smear=0.7653; Standard val_short=0.5067, a_diff_L1=+0.2202, dead=0.0000, err_unwritten=0.0236 |
| Independent Stage-0 Audit (Gemini 4 Hydrogen XHigh, POST_STAGE0_AUDIT=VERIFIED_CLEAN, spec_diff_violations=0, ARCHITECTURAL_HARD_STOP) | VERIFIED | POST_STAGE0_AUDIT=VERIFIED_CLEAN (spec_diff_violations=0, failures=0): 370/370 manifest, 449/449 shards, 0 AST violations, 0 wiring bugs via hooks/torch.equal, all_5d=0, dual-GPU parity PASS, stage1_unlocked=False, ARCHITECTURAL_HARD_STOP, STAGE0_HARD_STOP |

Code: `python/imm_kernels/persistent_cabinet_v137_cuda.py` 105-7504 `pack_spd8_upper / unpack_spd8_upper / compute_o1_state_bytes_v137 / _verify_indep_frozen_backward / _verify_v137_vs_v136_parity / verify_kernel_parity_v137` (cursor/v1.37-fused-4bank-latency-10m-scaling); `python/imm_v1_37_scaling/models_1_37.py` 111-2240 `LayerRoleConfig / _smooth_bounded_z_slot / IMMDualSpeedSingleKernelLayerV137 / IMMDualSpeedV137Model / IMMCoreV137Model / build_mup_optimizer_v137 / build_v137_model` (cursor/v1.37-fused-4bank-latency-10m-scaling); `python/imm_v1_37_scaling/diagnostics_1_37.py` 87-1297 `extract_babilong_diagnostics_v137 / extract_core_diagnostics_v137 / probe_grad_rms_babilong_v137 / evaluate_per_role_mup_v137` (cursor/v1.37-fused-4bank-latency-10m-scaling); `python/imm_v1_37_scaling/napkin_probes_1_37.py` 111-2306 `run_probe1a_noop_persistence .. run_probe5b_s250k_val / append_revision_ledger` (cursor/v1.37-fused-4bank-latency-10m-scaling); `python/verify_v1_37_0_stage0.py` 143-2911 `Independent Gate-0 audit (Gemini 4 Hydrogen XHigh: spec_diff_violations=0, C1..C4, 5D-free 4-bank fusion & dual-GPU parity)` (cursor/v1.37-fused-4bank-latency-10m-scaling).

Links: branch `cursor/v1.37-fused-4bank-latency-10m-scaling`. store `docs/v1.37-fused-4bank-latency-10m-scaling-atlas.md`, `VERIFY_V1_37_STAGE0.md`, `public/data/verify_v1_37_0_stage0.json`, `public/data/v1_37_fused_latency_scaling/napkin_probes_1_37.json`, `public/data/v1_37_fused_latency_scaling/stage0_revision_ledger.json`.

#### Stage 1.37.1 — Full 55/55 N=10 4-Tier (250k -> 1M -> 4M -> 10M) BABILong + Core_88k Scaling Campaign

**PARTIAL**. Verify: VERIFIED_CLEAN. Version: `1.37.1`.

Completed `55/55` jobs (`N=10` seeds `51..60` + repeats) on the fused 4-bank `2,004 B`/head `SPD8` CUDA kernel. Pre-registered primary arm `IMM-DualSpeed` (serial `L0` `tau=48` fade) was falsified at `N=10` (`public_beat_claim=false`), while homogeneous `IMM-Standard` at `M_1M` achieved `40.70%` composite, `33.63%` at `16k`, and `30.17%` at `32k` (beating `0p-LastMention` `25.33%` and `XL_10M` `GatedDeltaNet-Fair`). See [`docs/v1.37.1-full-10m-campaign-postmortem-atlas.md`](v1.37.1-full-10m-campaign-postmortem-atlas.md) and [`public/data/v1_37_1_scaling/imm_standard_supplementary_wilcoxon.json`](../public/data/v1_37_1_scaling/imm_standard_supplementary_wilcoxon.json).

#### Stage 1.38:C-D — 100% Pure From-Scratch O(1)-State IMM Token-LM Scaling (60/60) & Pretrained Confirmatory Suite (10/10)

**PARTIAL**. Verify: VERIFIED_CLEAN. Version: `1.38:C-D`.

Pure from-scratch $O(1)$-state IMM Token-LM cleared `P1..P4` precursor probes (`Gate V1` + Blinded `Gate V2` `APPROVED_CLEAN`) and completed `60/60` Stage-C scaling runs (`S_250k -> XXL_30M`, `0.0` bit-exact repeats, `o1_byte_diff=0`) plus `10/10` Stage-D pretrained confirmatory runs (`D0..D6`, `strict_load=True`). Verified `0.0` session save/load persistence (`D4a`), `L0`-wipe consolidation into `L1` (`D4_v2`), kinematic velocity graft gains (`D1_v2`), and `SPD8` `trace(Sigma)` selective abstention (`D6`), while `PG-19`-pretrained `D5_v2` remained at `code_pass@1 = 0.0%`. See [`docs/V1_38_STAGE_C_AND_D_FINAL_ATLAS.md`](V1_38_STAGE_C_AND_D_FINAL_ATLAS.md).

#### Stage 1.38:E-D5v3 — Stage E (16,384-BPE General Mixture M_1M 12/12 + XL_10M IMM 200M) & D5_v3 Fair Multi-Epoch Code-SFT

**PARTIAL**. Verify: VERIFIED_CLEAN. Version: `1.38:E-D5v3`.

Zero-contamination `16,384`-BPE general mixture (`0` hits across `212,005,597` tokens; `Gate V1` + Blinded `Gate V2` `APPROVED_CLEAN`). On `M_1M` (`12/12` complete, `20M` tokens, `0.0` bit-exact `s101_repeat` across all 3 arms), `IMM-PureLM` beat both `CausalTF-RoPE-Fair-LM` and `GatedDeltaNet-Fair-LM` across every held-out domain (`val_mixed` `185.66` vs `252.04`/`255.29`, `-26.3%`; `test_math` `54.73` vs `83.01`/`86.73`, `-34.1%`; `test_chat` `95.69` vs `140.19`/`144.51`, `-31.7%`; `test_code` `88.56` vs `114.13`/`121.42`, `-22.4%`) and ranked `#1` on `PIQA` (`52.85%`), `ARC-Easy` (`28.93%`), and `LAMBADA` (`932.3` final-token PPL, `2.1x` lower). Scaling `IMM-PureLM` to `XL_10M` (`200M` tokens, `83,624 B` $O(1)$ state) dropped `val_mixed` PPL to `65.55`, `test_code` to `24.21`, `test_math` to `13.21`, lifted `BLiMP` to `64.80%`, `PIQA` to `56.47%`, `LAMBADA` EM `22.7x` to `3.978%`, and achieved `1.000` AUROC on `SPD8` selective abstention. On `D5_v3` (`XXL_30M`, `max_gen=320`), `IMM` reached `65.6%` AST / `100.0%` `P3` on `s101` (vs `GDN` `48.4%`, `CausalTF` `14.1%`), with `code_pass@1 = 0.0%` across all arms. Marked `PARTIAL` pending `XL_10M` `GDN`/`CausalTF` comparative completion. See [`docs/V1_38_STAGE_E_AND_D5_V3_PROGRESS_ATLAS.md`](V1_38_STAGE_E_AND_D5_V3_PROGRESS_ATLAS.md).

## Repo RESULTS on main

These are the committed `RESULTS*.md` files and the three public JSON artifacts that carry a verdict block. Later store campaigns override a headline when they re-test the same claim. The row says so when that happened.

| File | Verdict | What it actually says |
|---|---|---|
| `RESULTS.md` | PARTIAL | Slotform beats a flat codebook on LM at all five scales. There is no significant LM win against a continuous MLP at M, L, wide, or axes3. |
| `RESULTS_HARD.md` | PARTIAL | Hard sequences support a win versus flat and versus a repeat baseline. They do not support unsupervised diagonal slots or a significant win versus continuous. |
| `RESULTS_HARD_SHARED.md` | PARTIAL | Shared-slot LM after the causal-mask fix is mixed. The file's own label is SHARED_SLOTS_MIXED_HARD_LM. |
| `RESULTS_SHARED_SLOTS.md` | PASS | Residual shared-slot recovery works on synthetic additive data. That is the tokenizer fact, not a public-English win. |
| `RESULTS_STEP2.md` | PASS | Official step-2 verification passed. |
| `RESULTS_STEP3.md` | PASS | Idea-language e = mu + sigma as LM input passed its step gate. |
| `RESULTS_STEP4.md` | PASS | Horizontal LM in idea language passed its step gate. |
| `RESULTS_STEP5.md` | PASS | Decode from idea language back to token embeddings passed its step gate. |
| `RESULTS_POSITIONS.md` | PASS | With known ideas, shared residual drawers prefer the true slot near 1.0. The radial hand is weak, near 0.2. |
| `RESULTS_IDEAS.md` | PARTIAL | Unsupervised idea discovery on messy worlds is progress, not a closed gate. Label IDEA_DISCOVERY_MESSY_PROGRESS. |
| `RESULTS_IDEAS_PEEL.md` | PASS | Peel clustering passed its own gate. |
| `RESULTS_ENCODE_ORDER.md` | PASS | Encode-order fixes the noisy idea-assignment samples. Label ENCODE_ORDER_FIXES_SAMPLES. |
| `RESULTS_TRANSFER.md` | PASS | Leave-one-idea-out sigma transfer matches in-sample on these synthetic worlds. Real embeddings and noisy idea ids were not in this measurement. |
| `RESULTS_AMEND_SUITE.md` | PARTIAL | The suite verified factorized readout. theory-status.md later marks known-t4 as a tautology and gorilla-emit overlap as a soft fail, so the suite is not a clean pass. |
| `RESULTS_CONTROLLED_LOOP3.md` | VOID | PATTERN_TEACH_INVENT_PASS was retracted. Off-ring holdout invent is 0. The head recovers in-distribution ring structure. |
| `RESULTS_CONTROLLED_LOOP4.md` | FAIL | Idea-noise invent and flow-noise both fail. |
| `RESULTS_CONTROLLED_LOOP5.md` | FAIL | Two-mode noise and mode-holdout noise both fail. |
| `RESULTS_CONTROLLED_LOOPS6_9.md` | PASS | Forced flip, low flip, and the curriculum audit verified inside their adversarial policy. |
| `RESULTS_CONTROLLED_LOOP10.md` | PARTIAL | Incomplete demos are partial. The sparse-demo slice verified. |
| `RESULTS_CONTROLLED_LOOP11.md` | PASS | Uncertainty abstain passed. |
| `RESULTS_CONTROLLED_LOOP12.md` | PASS | Toy English round-trip, graded confidence, and ICL passed on that toy. |
| `RESULTS_CONTROLLED_LOOP13.md` | PARTIAL | ICL reuses GeometryTokenizer states and the meta objective fails. |
| `RESULTS_CONTROLLED_LOOP14.md` | PASS | Closed-form map-from-support ICL passed and verified. |
| `RESULTS_DECODER_LAYERS_SUITE.md` | VERIFIED | The decoder-layer combo matches the controlled standards and verified. |
| `RESULTS_DECODE_DISTANCE.md` | PASS | Distance decode from idea embedding to (c, p) to token passed. |
| `RESULTS_EMB_IDEA_EMB_LOOPS.md` | PASS | The three emb-idea-emb loops report spawn, invent-translate, and bridge on their synthetic gates. |
| `RESULTS_EMIT_GAP_FIX.md` | PARTIAL | More epochs and isotropic noise leave the emit gap near 0.25. Mix of gold and y-hat closes it to 0.006 on this setup. Later free-emit gates still fail. |
| `RESULTS_ENCODER_GEOMETRY.md` | PASS | Encoder geometry hunt passed its gate. |
| `RESULTS_FAIR_TF_BENCHMARK.md` | VERIFIED | Matched-capacity Transformer benchmark verified. This is the continuity protocol, not a beat. |
| `RESULTS_FILL_HOLES_REFRAME_RERUN.md` | PARTIAL | Reframe rerun verified and the result is partial. |
| `RESULTS_FILL_HOLES_SEMANTICS_EMIT.md` | PARTIAL | Semantics plus constrained emit verified as a partial fill. |
| `RESULTS_GENERALIZATION_OPTIONS_SUITE.md` | FAIL | The options suite stopped with no best arm. |
| `RESULTS_GENERAL_MODEL_PUSH.md` | VERIFIED | The four-gap push verified its claim labels. It did not produce a general model. |
| `RESULTS_GEOMETRY_MATCH.md` | FAIL | Geometry-match battery is weak. Label GEOM_MATCH_WEAK. |
| `RESULTS_GEOMETRY_TOKENIZER_SCALE.md` | PARTIAL | Scale loops break when the map is included. Fixed packing later reaches a 400k-word pass. The break is part of the result. |
| `RESULTS_GLOVE_TRAJECTORY.md` | FAIL | Corrected verdict is TRAJECTORY_MOSTLY_MUSH. GloVe sentence trajectories are not idea motion. |
| `RESULTS_IDEA_GATED_SOFTMAX.md` | PASS | Idea-gated token softmax passed its local rerun. |
| `RESULTS_IDEA_G_JOINT.md` | PARTIAL | Joint g plus attention wins on seen data. The label is G_JOINT_SEEN_WIN, which is not an unseen pass. |
| `RESULTS_IDEA_PIPELINE.md` | FAIL | Seen-versus-unseen idea pipeline leaves the encoder weak. |
| `RESULTS_MAP_ABLATION.md` | PARTIAL | The map helps deterministic nearest neighbor. Time augmentation adds nothing. |
| `RESULTS_MOTION_EMIT_TRAIN.md` | PASS | Geometric motion-to-emit training passed its own verified gate. Later store gates still refuse free and soft emit. |
| `RESULTS_NEVERSEEN_REMEDIES.md` | PASS | Never-seen remedies passed after the audit fixes, on that protocol. |
| `RESULTS_NEVER_SEEN.md` | PARTIAL | Post-fix never-seen answers are mixed. |
| `RESULTS_NPLUS1_LOOP4.md` | FAIL | Invent is not teachable at this grain. |
| `RESULTS_NPLUS1_LOOP5.md` | PARTIAL | Transition holdout has a little room and the model takes almost none of it. The unused-address proposal is null. |
| `RESULTS_NPLUS1_LOOP6.md` | FAIL | Leak-hardened transition invent shows no gain. |
| `RESULTS_NPLUS1_LOOPS.md` | PARTIAL | Address next-step is weak, several loops show no gain, and a drawer check is ok. Not a single pass. |
| `RESULTS_OPEN_ENGLISH_WALKS.md` | PARTIAL | The walks protocol verified. The +0.017 all-held bump was later voided as a harness leak. |
| `RESULTS_PHASE0_REAL_ABLATION.md` | FAIL | First failure is S0 transition geometry on natural-language next-token. Embedding 1-NN is the wrong data assumption. |
| `RESULTS_PHASE1.md` | PARTIAL | Phase-1 task runs. Ideas do not beat a tied baseline, and raw embeddings win the probe. |
| `RESULTS_PHASE2.md` | FAIL | No idea invent on the phase-2 acquire/define setup. Ideas compete and do not invent. |
| `RESULTS_PHASE_DYNAMICS.md` | FAIL | Dynamics g does not invent on the wiki setup. |
| `RESULTS_PHASE_PHI_EMB_HARDER.md` | PARTIAL | A harder raw-embedding probe shows a signal, not a closed invent gate. |
| `RESULTS_PHASE_PHI_S0.md` | PARTIAL | Frozen GloVe plus context shows a signal at phi S0, not a closed invent gate. |
| `RESULTS_PMI_CABINET_ASSIGN.md` | PASS | PMI and co-occurrence cabinet assignment passed and verified on its gate. |
| `RESULTS_PUBLIC_FEWSHOT_CLASSIFY.md` | VERIFIED | Public few-shot classification bridge verified. It is a protocol check, not a benchmark win. |
| `RESULTS_SEMANTICS_PATH_AB.md` | PASS | Path A passed and path B helps. Verified on that semantics split. |
| `RESULTS_SLOT_ROTATION.md` | FAIL | Content-free slot rotation failed and was not verified. |
| `RESULTS_SUBCABINET_VS_BASIN.md` | PARTIAL | Product sub-cabinets fail the free-path margin. Basin training clears it on the frozen single-block lattice. Composition was not scored. Branch `cursor/subcabinet-vs-basin-encoder-e8e5`, not on main when this row was written. |
| `RESULTS_BASIN_DUAL_STREAM.md` | FAIL | Basin training plus an unsnapped (h, S) leaves held soft mass near the mixture (0.246 against 0.212). The closed-form reader stays at 0.933. Branch `cursor/basin-dual-stream-combo-1d4d`, not on main when this row was written. |
| `RESULTS_RESIDUAL_SLOT_DELTA.md` | SURVIVE | A slot-plane skip clears the pre-registered soft-mass margins on the four slot laws (0.653 against 0.264, 0.2125, and 0.295). The width-64 re-emit stays at 0.236 on held cabinets. Branch `cursor/residual-slot-delta-emission-cf36`, not on main when this row was written. |
| `RESULTS_ENCODER_BRIDGE_STAGE1.md` | FAIL | Disjoint μ/σ heads plus an unsnapped slot delta miss the held-noun role bar (0.315) and the step-2 bar (0.191). Scramble, step-0, and i.i.d. stay inside their bands. Branch `cursor/encoder-bridge-stage1-786f`, not on main when this row was written. |
| `RESULTS_ENCODER_BRIDGE_STAGE1B.md` | FAIL | Init 0.2 and tied row lengths raise the escape rate to 9/10. Role accuracy is 0.636, step 2 is 0.542, and role-from-μ is 0.431. The honest spike agrees at 0.875. Branch `cursor/encoder-bridge-stage1b-dbfb`, not on main when this row was written. |
| `RESULTS_ENCODER_BRIDGE_STAGE1C.md` | FAIL | Staging plus three leak kills miss the stage-1b bars. Adv role 0.460, step 2 0.394, role-from-μ 0.394. Branch `cursor/encoder-bridge-stage1c-e122`, not on main when this row was written. |
| `RESULTS_ENCODER_BRIDGE_STAGE1D.md` | FAIL | Joint 48-ep σ-ring SplitTrunk/PosFree miss the stage-1b bars. PosFree role 0.964, step 2 0.833, inter 0.711; unfactored gap 0.147. Branch `cursor/encoder-bridge-stage1d-6dd6`, not on main when this row was written. |
| `RESULTS_SLOT_SPINE.md` | PARTIAL | Rebuild makes the next address a legal idea. It does not name a new cabinet and it does not move the published English-walk numbers. |
| `RESULTS_STACK_NEVERSEEN.md` | PARTIAL | Never-seen plus spawn on the step-1-to-5 stack is mixed. |
| `RESULTS_TIME_SPACE.md` | VERIFIED | Public-bridge time and space profile. The speed mystery in an earlier number was killed. Quality claims stay with the fair benchmark. |
| `public/data/experiment_ood_results.json` | PARTIAL | Unsupervised slotform matches held-out cluster above chance and does not match held-out slot above chance. |

## Catalogs that are not extra experiments

- `docs/scaffold-rails-compendium.md` maps the load-bearing rails. It is cited from the rails-sticks row.
- `docs/theory-status.md` is an older rollup, written after pooled birth. Where it disagrees with a later verdict, the later verdict wins.
- `docs/motion-and-emit-math.md` and `docs/motion-and-emit-math.html` are the handbook. They should be regenerated from this ledger, not the other way around.
- `docs/modular-imm-directory.md` is the package smoke, included above.

## How a number should be read

Query-only open-k is FAIL. Open naming without an invent-time bind is FAIL. Free and soft emit are FAIL. Fair public continuity is VERIFIED and is not a beat. Ridge and normalized RLS on the half-ICL fold SURVIVE as least squares, and the IMM credit for that fold is VOID.
