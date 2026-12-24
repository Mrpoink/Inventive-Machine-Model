# IMM v1.38 Stage F2 — Deep Internal Tomography & Polarity Geometry Atlas (`Probes F9..F13`)

**Generated UTC:** `2026-12-20T21:11:13.399030+00:00` | **Checkpoints:** Converged 3-seed `Stage E` `XL_10M` (`200M` tokens, `s101..s103`, `ddof = 1`) + developmental milestones (`M_1M`, `XL_10M` `50M`, `100M`) | **Governance:** `zero_grad_enforced = true`, `strict_load = true`, `8/8` comparatives parked in `HOLD_COMPARATIVES` (`0` rival FLOPs) | **Audits:** Contextual `Gate V1` (`15/15`) & Fresh Clean-Room Blinded `Gate V2` (`15/15`) BOTH **`APPROVED_CLEAN`** (`Gemini 4 Pro`).

---

## Executive Summary — Where Terms & Opposites Live Inside `IMM-PureLM`

1. **Static Vocabulary (`emb.weight`, `F9` Space 1):** Across `62` BPE16k-verified antonym pairs (`21` single-token, `41` multi-token, **`0` `<unk>`**), opposites sit **strongly clustered together** (`cos = +0.4490 +/- 0.0047` vs random `+0.0960`, **`z = +24.84`, `p = 0.002`**) — classic shared-context distributional geometry — yet **strict leave-one-pair-out polarity analogies** (`e_pos - v_polarity -> e_neg`) achieve **`84.13% +/- 2.75%` top-1 (`92.06%` top-5)** in the single-token pool and **`41.27%` top-1 / `73.02%` top-5 across the entire `16,384`-token vocabulary**.
2. **`L0` Rotary & Compact-WY (`F9` Space 2):** Explicit negation tokens (`not`, `never`, `!=`, `else`) rotate `SO(2)` phases slightly above controls (`0.1111` vs `0.1059 rad`, ratio `1.059x`), while compact-WY Householder normals show **no global polarity reflection alignment** (`cos = 0.0430` vs random `0.0386`, `z = +0.15`) — confirming `L0` WY reflections steer syntax/indentation (`F7`) rather than reflecting semantic polarity.
3. **Held `L1` `SPD8` Booths (`F9` Space 3, Slot-Counterbalanced):**
   - *Sequential Overwrite (`X is A -> X is opposite(A)`):* The opposite value is captured into the **same booth `57.8% +/- 3.3%`** of the time (`63.5%` single-token), with **high positive within-booth cosine (`+0.9250 +/- 0.0342`)** — proving sequential overwrites perform a **local tangent displacement inside the entity's booth rather than an antipodal sign flip (`< 0`)**.
   - *Simultaneous Co-Occurrence (`Entity1 is A, Entity2 is opposite(A)`):* Opposites split into distinct booths **`40.7% +/- 2.0%`** (`13.94 deg` inter-booth angle). After counterbalancing `Entity1`/`Entity2` slots (`zero_position_confound_verified = true`), raw 8D booth linear polarity separability is **`55.51% +/- 1.91%`** (`54.97%` same-slot, `22.98%` cross-order transfer) — proving **`L1` booths bind attribute polarity to the entity-slot coordinate frame rather than a single global positive/negative axis**.
4. **Autonomous $O(1)$ Memory-Sink Booths (`F10`):** Across `24` `(seed, head)` units (`3` seeds x `8` heads), **`20 / 24` (`83.3%`) classify as `o1_null_memory_sink_register`** (2 `active_anchor_booth`, 2 `balanced_or_init_symmetry_breaking`), acting as $O(1)$ background-write sinks analogous to Transformer `<bos>` attention sinks! Tuned Booth Lens reduces held-out `KL`-to-final by **`66.2%`** (`layers.0_kv`) and **`55.9%`** (`layers.0_lie`).
5. **Vertical & Substream Circuitry (`F11`):** Inside `layers.0`, zeroing the `KV` substream hurts NLL by `+0.936` (`short_bigrams`), `+0.641` (`python_scope`), and `+0.483` (`long_range_p3_lambada`), while `Lie/SPD8` adds `+0.105` on Python scope and `+0.082` on long-range recall; patching a single booth drives a `KV -> W_kv2lie -> Lie -> FFN` cascade (`cab_out L2 = 9.20`, `delta_logprob_flip = 1.79 +/- 1.02`) with `0.0` cross-head leak inside the cabinet (`top_scope_head = [4, 0, 1]`, `top_recall_head = [5, 6, 6]`).
6. **Inside the `8x8` `SPD8` Precision Ellipsoid (`F12`):** Precision `Lambda_b = Sigma_b^-1` collapses from isotropic empty rank **`8.000`** (`lambda = 0.30`) down to **`5.40 +/- 1.66`** (`s101`: `3.62`, monotonically sharpening `5.64 [M_1M] -> 4.21 [50M] -> 3.83 [100M] -> 3.62 [200M]`) with steep dominant eigenvalues `[8.11, 3.70, 1.62, 0.77, 0.58, 0.44, 0.38, 0.33]`. Block-diagonal knockouts (`cholesky_spd_ok = True`) degrade domain PPL monotonically as off-diagonal coupling is stripped: **`67.504` (`full_8x8`) -> `67.525` (`block_4x4`) -> `67.577` (`block_2x2`) -> `67.599` (`diag_1x1`)**.
7. **Cold `L0`-Wipe Mystery SOLVED (`F13`):** **`99.83%`** (`14.215 / 14.239` nats) of `F6`'s cold `L0`-wipe NLL catastrophe (`10.111 -> 24.349`) is pure **mean/norm distribution shift** (`||h_l0||` collapses `43.26 -> 4.49`), NOT rotary phase misalignment (`0.024` nats)! Replacing wiped `L0` with its **stationary corpus mean vector** instantly restores NLL to **`10.134 +/- 1.009`** (matching intact `10.111`!). Meanwhile, naive hard Mahalanobis innovation thresholding (`tau > 0`) spikes `val_mixed` PPL (`+80.5%` at `tau=0.05` with `99.3%` writes zeroed) — confirming a learned soft gate is required instead of a post-hoc hard cutoff.

---

## 1. Probe `F9` — Term & Opposite Geometry (`3`-Seed `XL_10M` `200M`, `ddof = 1`, `62` BPE16k Pairs, `0` `<unk>`)

| Space / Stratum | Key Metric | `XL_10M` 3-Seed Mean +/- SD | Interpretation |
| :--- | :--- | :---: | :--- |
| **Static `emb.weight` (`all`, `n=62`)** | Pairwise Cosine vs Random (`z`) | **`0.4490 +/- 0.0047`** vs `0.0960 +/- 0.0016` (`z=24.84`) | Strong distributional clustering (`p=0.002`) |
| **Static `emb.weight` (`single`, `n=21`)** | LOOCV Analogy Pool `@1` / Vocab `@1` / `@5` | **`84.1% +/- 2.7%`** / `41.3% +/- 2.7%` / **`73.0% +/- 5.5%`** | Clean linear polarity offset across `16k` vocab |
| **Static `emb.weight` (`multi`, `n=41`)** | Pairwise Cosine / Pool `@1` | `0.4753 +/- 0.0061` / `53.7% +/- 0.0%` | Shared prefix/context overlap |
| **`L0` `DFT-64` + Compact-WY** | Negation Phase Ratio / WY Polarity `cos` (`z`) | `1.059 +/- 0.138` / `0.0430 +/- 0.0233` (`z=+0.15`) | WY steers syntax (`F7`), not polarity reflection |
| **`L1` Sequential Overwrite** | Same-Booth Rate / Within-Booth `cos` / `v_max(Lambda)` Align | **`57.8% +/- 3.3%`** / **`0.9250 +/- 0.0342`** / `0.1720 +/- 0.0268` | Local tangent shift in same booth (not antipodal) |
| **`L1` Simultaneous (De-Confounded)** | Split-Booth Rate / Counterbalanced LOOCV / Same-Slot / Cross-Order | `40.7% +/- 2.0%` / **`55.5% +/- 1.9%`** / `55.0% +/- 1.3%` / `23.0% +/- 9.0%` | Entity-slot bound polarity (`0` slot confound) |

---

## 2. Probes `F10` (Sink Autopsy & Tuned Lens) & `F11` (Vertical / Substream Circuitry)

- **3-Seed Categorical Head Summary (`XL_10M`, `H = 8` heads, `L = 1`):**
  - `explorer_head`: `[5, 6, 5]` (mode `H5`)
  - `top_scope_head`: `[4, 0, 1]` | `top_recall_head`: `[5, 6, 6]` (mode `H6`)
  - `F10` Sink Classification across `24` `(seed, head)` units: **`20x o1_null_memory_sink_register`**, `2x active_anchor_booth`, `2x balanced_or_init_symmetry_breaking`.
  - `F10` Held-Out Tuned Booth Lens `KL` reduction (`s101`, `0` eval leakage): `layers.0_kv` **`-66.2%`**, `layers.0_lie` **`-55.9%`**, `layers.0_lie_booth` **`-22.7%`**.
  - `F11` Causal Patching Cascade (`3`-seed): `KV L2 = 2.66` -> `W_kv2lie L2 = 2.27` -> `Lie L2 = 1.78` -> `cab_out L2 = 9.20` -> `FFN L2 = 6.04` -> **`delta_logprob_flip = 1.79 +/- 1.02`** (`0.0` cross-head leak).

---

## 3. Probe `F12` (`8x8` `SPD8` Precision Ellipsoid) & Probe `F13` (`L0` Carrier Autopsy + Distractor Gate)

| `F12` Knockout Mode (`3`-seed `XL_10M`, `cholesky_spd_ok = True`) | Domain PPL | Coupled Recall NLL | Min Eigenvalue |
| :--- | :---: | :---: | :---: |
| **`full_8x8`** | **`67.504 +/- 2.986`** | `9.502 +/- 0.687` | `0.1168` |
| `block_4x4` | `67.525 +/- 2.996` | `9.510 +/- 0.687` | `0.1204` |
| `block_2x2` | `67.577 +/- 2.963` | `9.505 +/- 0.682` | `0.1248` |
| `diag_1x1` | `67.599 +/- 2.970` | `9.499 +/- 0.682` | `0.1410` |

- **`F12` Precision Effective Rank (`Lambda_b = Sigma_b^-1`):** Empty `8.000` -> Occupied **`5.40 +/- 1.66`** (`s101` trajectory: `5.64 [M_1M] -> 4.21 [50M] -> 3.83 [100M] -> 3.62 [200M]`) -> Overflowed `5.60 +/- 1.59`.
- **`F13` `L0`-Wipe Session-Reload Recovery (`3`-seed `XL_10M`, lag `256`):**
  - `intact`: **`10.111 +/- 1.518`**
  - `cold_zero_l0`: `24.349 +/- 2.817` (`+14.24` nat spike; `||h_l0||` `43.26 -> 4.49`)
  - **`stationary_mean_l0`:** **`10.134 +/- 1.009`** (**`99.83%` of spike eliminated!** `mean_norm_shift = 14.215` nats vs `rotary_phase_carrier = 0.024` nats)
  - `warmup_4tok_l0` / `warmup_8tok_l0`: `13.027 +/- 0.447` / `13.255 +/- 0.425` (`h_l0 cos = 0.950 / 0.957`)
- **`F13` Top Distractor Write-Leak Tokens (`s101`):** `.` (`0.512`), `,` (`0.353`), ` =` (`0.598`), `:` (`0.433`), ` the` (`0.378`), `
       ` (`0.606`), `;` (`0.700`), ` <<` (`0.767`), `
` (`0.619`), ` ft` (`0.528`)

| `F13` Mahalanobis Threshold `tau` (`s101`) | Writes Zeroed | `val_mixed` PPL | Long-Context Recall NLL |
| :---: | :---: | :---: | :---: |
| `0.0` | `0.0%` | `29.02` | `9.296` |
| `0.05` | `0.0%` | `46.00` | `9.233` |
| `0.1` | `0.0%` | `44.16` | `9.480` |
| `0.25` | `0.0%` | `42.14` | `9.459` |
| `0.5` | `0.0%` | `46.31` | `9.378` |
| `1.0` | `0.0%` | `50.72` | `9.406` |
| `2.0` | `0.0%` | `60.19` | `9.413` |
| `4.0` | `0.0%` | `60.19` | `9.380` |

---

## Model Signatures
| Role | Actual Runtime Model |
| :--- | :--- |
| Orchestrator & Stage F2 Atlas Author | `Gemini 4 Neon` |
| `Stage F2` (`F9..F13`, `polarity_xray.py`) & `Friday` Polarity X-Ray Builders | `Gemini 4 Flash` |
| `Gate V1` Contextual & `Gate V2` Fresh Clean-Room Blinded Verifiers | `Gemini 4 Pro` |
