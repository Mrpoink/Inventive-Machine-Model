# Gate V2 Clean-Room Adversarial Pre-Launch Verification (`v1.38-precursor-token-lm`)

**LAUNCH_VERDICT:** `APPROVED_CLEAN`  
**Audit Script:** [verify_v1_38_blinded_angry.py](file:///home/mrpoink/Projects/CPA/.worktrees/v1.38-precursor-token-lm/python/verify_v1_38_blinded_angry.py)  
**Machine Report:** [verify_v1_38_blinded_angry.json](file:///home/mrpoink/Projects/CPA/.worktrees/v1.38-precursor-token-lm/public/data/v1_38_precursor/verify_v1_38_blinded_angry.json)  
**Execution Log:** `/tmp/imm_1_38_gate_v2_round4.log` (`total_wall_s = 351.30s`)

## Adversarial Gate Summary

| Check | Scope & Fuzzing | Key Observed Metrics | Verdict |
|---|---|---|---|
| 1. Prime-Offset Causality | `S_250k..XXL_30M`, 3 arms, prime lengths/cuts (`PAD_ID` & clean), fwd + `emb` grad hook | `cases=924`, `future_token_peek_max=0.0`, `future_grad_leak_max=0.0` | PASS |
| 2. 64-Step `.generate()` Parity | `[1,3,7,11,15,16,17,31,32,33,47]`, seeds `[71,72,73]` (`S_250k`), `M_1M..XXL_30M`, post-train weights, `PAD_ID` prompts & rollouts | `cases=333`, `max_logit_diff=4.947e-06` (`<= 1e-5`), `token_mismatches=0` (IMM `2.332e-06`, GDN `4.947e-06`, TF `3.934e-06`) | PASS |
| 3. `4,096`-Token `O(1)` & VRAM | `T=16 vs 4096` & `64 vs 512` across `S_250k..XXL_30M`; `XXL_30M` 4096-infer + train (`seq=512, ga=16, ckpt=True`) | `max_o1_byte_diff=0`, `analytical_exact=True`, `worst_xxl_30m_vram_mib=980.78 MiB` (`< 10,752 MiB`), TF KV scales `256.0x` | PASS |
| 4. Vocab-Permutation Equivariance | Random non-special & non-PAD permutations on `S_250k`, `M_1M` across `forward_lm` & 64-step `generate()` | `max_logit_diff=0.0`, `token_mismatches=0` | PASS |
| 5. Baseline Fairness & PG-19 | Active `non_emb` across `S_250k..XXL_30M`, `d_ff >= d_model`, 2-step grads, `/data/imm_v1_38_pg19_corpus/` memmaps | `max_rel_dev_from_target=1.64%` (`<= 3%`), `pairwise_rel_spread=1.62%`, `missing_grads=0`, PG-19 `train=260,340,995` / `val=10,903,791` / `test=25,242,039`, `SHA-256` match, book overlap `(0,0,0)` | PASS |
| 6. Governance, Multi-GPU & Smoke | AST scan (`models_1_38.py`, `persistent_cabinet_v136_cuda.py`, `gated_deltanet_v138_cuda.py`), `cuda:1` no-`set_device(1)` fwd+bwd, 60-job ckpt disk est., live `--smoke` | `ast_violations=0`, `allow_tf32=False`, `ddof=1`, `60-job disk=13.92 GB` (`< 30 GB`), `cuda:1` pass (`0` missing grads), `--smoke` `82.99s` (`<= 90s`), `resume_loss_diff=0.0`, `repeat_loss_diff=0.0`, all 7 `grad_rms_* > 0`, `/tmp/imm_1_38_v2_smoke` cleaned | PASS |

## Analytical `O(1)` State Bytes Verified (`B=1`)

- `IMM-PureLM` (`arch5_dft64_2rot1stat_bbarneg_par_l1_tied_p1`): `conv_ring` (`6 * d_model * 4`) + `s_rot` (`H_r_w6 * 64 * D_v_rot_w6 * 4`) + `L1_cab` (`3157 * H_cab`, comprising `2004 * H_cab` persistent cabinet state + `1153 * H_cab` IEKF step continuity): `32,426 B` (`S_250k`), `40,276 B` (`M_1M`), `61,950 B` (`L_4M`), `83,624 B` (`XL_10M`), `111,272 B` (`XXL_30M`).
- `GatedDeltaNet-Fair-LM` (`gated_deltanet_fair_lm`): `n_seq * n_head * 16 * 16 * 4`: `16,384 B` (`S_250k`), `40,960 B` (`M_1M`), `98,304 B` (`L_4M`), `172,032 B` (`XL_10M`), `327,680 B` (`XXL_30M`).

## Model Signatures

- **Adversarial Gate V2 Reviewer (`signed_by_model`):** `Gemini 4 Hydrogen XHigh (gemini-4-hydrogen-tiered-xhigh)`
- **Precursor Invariants / Corpus Builder:** `Gemini 4 Hydrogen High (gemini-4-hydrogen-tiered-high)`
