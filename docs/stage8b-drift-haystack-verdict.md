# Stage 8b Non-Stationary Regime Flip (`T=36`) + 160-Clause MDL Haystack + `<IT>` Pronoun Router Verdict

- **Gate Hash:** `e014053e6ecce35ba258edb5c840c63fd4eafa44d716ed3400f2c7bdf5a2dba0`
- **World SHA-256 (`python/imm_latent_physics_world/world.py`):** `31af4fa327d32d9afdec445b462779f7e9f61b1f8e12fb9fe8bcf0ecdf3a888e`
- **Branch / Package:** `cursor/stage8b-drift-haystack-routing` (`python/imm_stage8b_drift_haystack/`)
- **Flags:** `public_beat_claim = false`, `is_general_model = false`
- **Hardware & Runtime:** `NVIDIA GeForce RTX 3060` (`CUDA_VISIBLE_DEVICES=1`, `ProcessPoolExecutor(max_workers=3, mp_context=spawn)`, `OMP/MKL/OPENBLAS/torch_threads=1`, `torch 2.15.0+cu132`, CUDA `13.2`), peak VRAM `524.83 MiB` (`550,326,784` bytes), pool wall-clock `2118.60 s` (`sum_seed_seconds = 6325.27 s` across 12 runs: seeds `51–60` + `51_repeat` + blind seed `8`).
- **Determinism, Causality & Audit:**
  - Seed `51` `repeat_gap = 0.0` (`<= 1e-4`), `future_peek_t36_max = 0.0` across `T=36` for all models, `max_eig_mag = 0.9146` (`<= 1.0`), `ttt_step5_delta_eval_min = 0.8205` (`> 0.0`, verifying active inner fast-weight updates under `eval()`), and `y_test_scramble_gap = 0.0` (verified on seed `209`).

---

## 1. Parameter Parity (`non_emb` in `[81,500, 90,000]`, trained strictly on `T=6` `Seen`)

| Arm | `non_emb` (Core) | `emb` (`cpos` omitted for seq models) | `entity_bank` (Train-only) | `total` |
| --- | ---: | ---: | ---: | ---: |
| `8b-GatedDeltaNet` | 85,784 | 7,552 | 0 | 93,336 |
| `8b-TTT-Linear` | 85,904 | 7,552 | 0 | 93,456 |
| `8b-IMM-ObsFiltered` | 85,872 | 8,576 | 384 | 94,832 |

---

## 2. Protocol 1 — Non-Stationary Regime Flip (`T=36`, Flip 2 Traits at `t=18`)

### 10-Seed Pooled (`51–60`, `Acc / NLL`)

| Split | Arm | `Pre-Flip (t=0..17)` | `Post-Flip All (t=18..35)` | `Post-Flip Settled (t=24..35)` | `All (t=0..35)` |
| --- | --- | --- | --- | --- | --- |
| `Seen` | `8b-GatedDeltaNet` | `0.9999 / 0.0007` | `0.1692 / 24.6814` | `0.1694 / 24.6450` | `0.5845 / 12.3410` |
| `Seen` | `8b-TTT-Linear` | `0.9973 / 0.0138` | `0.1701 / 18.3438` | `0.1701 / 18.2010` | `0.5837 / 9.1788` |
| `Seen` | `RLS-Static` (frozen) | `0.7963 / 0.5137` | `0.3000 / 3.6670` | `0.3450 / 2.7113` | `0.5481 / 2.0904` |
| `Seen` | `RLS-FixedForget` (frozen) | `0.7709 / 0.5798` | **`0.6303 / 1.2336`** | **`0.7444 / 0.6665`** | **`0.7006 / 0.9067`** |
| `Seen` | `RLS-SurpriseForget` (frozen) | **`0.7954 / 0.5157`** | `0.5955 / 1.7701` | `0.6952 / 0.9321` | `0.6954 / 1.1429` |
| `Unseen` | `8b-GatedDeltaNet` | `0.4653 / 1.1479` | `0.4190 / 1.4008` | `0.4341 / 1.2434` | `0.4422 / 1.2743` |
| `Unseen` | `8b-TTT-Linear` | `0.4102 / 1.2668` | `0.2825 / 2.7995` | `0.2913 / 2.6087` | `0.3464 / 2.0331` |
| `Unseen` | `RLS-Static` (frozen) | **`0.7886 / 0.5353`** | `0.3014 / 3.5593` | `0.3486 / 2.6212` | `0.5450 / 2.0473` |
| `Unseen` | `RLS-FixedForget` (frozen) | `0.7569 / 0.6051` | **`0.6270 / 1.2298`** | **`0.7391 / 0.6686`** | **`0.6919 / 0.9174`** |
| `Unseen` | `RLS-SurpriseForget` (frozen) | **`0.7879 / 0.5377`** | `0.5824 / 1.8128` | `0.6807 / 0.9569` | `0.6852 / 1.1752` |

- **Surprise Diagnostics (`RLS-SurpriseForget`):** Pre-flip false-trigger rate `0.0094` (`Seen`) / `0.0063` (`Unseen`); post-flip trigger rate `0.7323 ± 0.2796` (`Seen`) / `0.7234 ± 0.2638` (`Unseen`).
- **Blind Seed `8` (`Unseen`, `Pre-Flip` / `Post-Flip All` / `Post-Flip Settled`):** `8b-GatedDeltaNet` `0.4553 / 0.3967 / 0.4277`; `8b-TTT-Linear` `0.4314 / 0.2795 / 0.2839`; `RLS-Static` `0.8220 / 0.3225 / 0.3763`; `RLS-FixedForget` `0.7752 / 0.6801 / 0.7669`; `RLS-SurpriseForget` **`0.8212 / 0.6615 / 0.7741`**.
- **Exact Paired 10-Seed Wilcoxon Tests (`Unseen`):**
  - `RLS-SurpriseForget` vs `RLS-Static`: `pre_flip` `-0.0007` (`p = 0.0625` NS), `post_flip_all` **`+0.2810`** (`p = 0.00195`, 10/10; NLL `-1.7465`, `p = 0.00195`), `post_flip_settled` **`+0.3321`** (`p = 0.00195`, 10/10; NLL `-1.6644`, `p = 0.00195`).
  - `RLS-SurpriseForget` vs `RLS-FixedForget`: `pre_flip` **`+0.0310`** (`p = 0.00195`, 10/10; NLL `-0.0674`, `p = 0.00195`), `post_flip_all` `-0.0445` (`p = 0.13086` NS), `post_flip_settled` `-0.0584` (`p = 0.02734`).
  - `RLS-SurpriseForget` vs `8b-GatedDeltaNet`: `pre_flip` **`+0.3226`** (`p = 0.00195`, 10/10), `post_flip_all` **`+0.1634`** (`p = 0.01367`, 8/10), `post_flip_settled` **`+0.2466`** (`p = 0.00977`, 8/10).
  - `RLS-SurpriseForget` vs `8b-TTT-Linear`: `pre_flip` **`+0.3777`** (`p = 0.00195`, 10/10), `post_flip_all` **`+0.2999`** (`p = 0.00195`, 10/10), `post_flip_settled` **`+0.3895`** (`p = 0.00195`, 10/10; NLL `-1.6518`, `p = 0.00195`).

---

## 3. Protocol 2 — 160-Clause MDL Haystack (`T_stream=160`, `needle_len=8`)

### 10-Seed Pooled (`51–60`) & Wilcoxon Comparison

| Metric | `Naive-Stage4a-Manager` | `Bonferroni-Mahalanobis-Manager` | Delta (`Bonf - Naive`) | Wilcoxon `p` |
| --- | ---: | ---: | ---: | ---: |
| `Precision` | `0.6355 ± 0.2037` | **`0.8957 ± 0.1855`** | **`+0.2602`** | `0.01953` |
| `Recall` | **`0.5129 ± 0.2608`** | `0.3559 ± 0.1756` | `-0.1570` | `0.00586` |
| `F1` | `0.4942 ± 0.1883` | `0.4932 ± 0.2148` | `-0.0011` | `1.00000` |
| `AUROC` | `0.8989 ± 0.0409` | **`0.9141 ± 0.0382`** | **`+0.0153`** | **`0.00195`** (10/10) |
| `False Alarms / 160 Clauses` | `1.9314 ± 1.8395` | **`0.0817 ± 0.0940`** | **`-1.8497`** | **`0.00781`** |
| `Clean Stream Unfragmented Rate` | `0.4406 ± 0.3555` | **`0.9344 ± 0.0743`** | **`+0.4938`** | **`0.01172`** |
| `Clean Transition Retention` | `0.9883 ± 0.0114` | **`0.9994 ± 0.0006`** | **`+0.0111`** | **`0.00781`** |
| `Clean Follow-up Acc / NLL` | `0.9104 / 0.2704` | **`0.9115 / 0.2661`** | `+0.0010 / -0.0044` | `0.555` / `0.03711` |
| `Clean Trait Probe Bit / Combo Acc` | `0.9367 / 0.7750` | **`0.9375 / 0.7750`** | `+0.0008 / +0.0000` | `1.000` / `1.000` |

- **Blind Seed `8`:** `Naive-Stage4a` (`prec=0.4777, rec=0.7539, f1=0.5848, auroc=0.9467, FA/160=3.4967, unfrag=0.0625`, clean follow-up `0.9427 / 0.2231`) vs `Bonferroni-Mahalanobis` (`prec=0.9048, rec=0.5195, f1=0.6600, auroc=0.9628, FA/160=0.0980, unfrag=0.9375`, clean follow-up `0.9453 / 0.2139`).

---

## 4. Protocol 3 — `<IT>` Pronoun Coreference Router (`Unseen`, `T=32`)

### 10-Seed Pooled (`51–60`, `Acc / NLL`)

| Arm | `<IT> Route Acc` | `<IT> t=1..5` | `<IT> All` | `Distractor Follow-up` | `Referent Follow-up` | `Post-Intro (t=14..31)` | `All (t=0..31)` |
| --- | ---: | --- | --- | --- | --- | --- | --- |
| `8b-GatedDeltaNet` | — | `0.4155 / 1.8859` | `0.3771 / 2.8984` | `0.2638 / 11.2816` | `0.2622 / 10.9649` | `0.3010 / 8.3817` | `0.2829 / 9.5762` |
| `8b-TTT-Linear` | — | `0.3917 / 1.3516` | `0.3729 / 1.4110` | `0.2419 / 10.0150` | `0.2681 / 9.2457` | `0.2943 / 6.8906` | `0.2793 / 8.6130` |
| `RLS-NoRouter` | `0.0000` | `0.5662 / 1.2444` | `0.5349 / 1.3652` | `0.3736 / 2.0901` | `0.5059 / 1.3950` | `0.4714 / 1.6168` | `0.4556 / 1.8444` |
| `RLS-RecencyHeuristic` | `0.0000` | `0.2417 / 3.4354` | `0.2216 / 3.8856` | `0.6267 / 0.9943` | `0.8457 / 0.4064` | `0.5647 / 1.7621` | `0.5992 / 1.3716` |
| **`RLS-E_obs-<IT>-Router`** | **`0.9883`** | **`0.8303 / 0.5626`** | **`0.7366 / 0.7231`** | **`0.8533 / 0.3799`** | **`0.8750 / 0.3410`** | **`0.8216 / 0.4813`** | **`0.7437 / 0.6512`** |

- **`E_obs-<IT>-Router` Step-by-Step `<IT>` Routing Accuracy (`t=15..19`):** `0.8766 -> 0.9539 -> 0.9758 -> 0.9875 -> 0.9883`.
- **Blind Seed `8`:** `RLS-E_obs-<IT>-Router` reaches `it_routing_acc_final = 1.0000`, `it_t1_5 = 0.8750 / 0.5366`, `distractor_all = 0.8581 / 0.4138`, `referent_all = 0.9036 / 0.3681`, `post_intro_all = 0.8468 / 0.4946` vs `RecencyHeuristic` (`it_t1_5 = 0.2469 / 4.0215`, `distractor_all = 0.6602 / 1.0691`).
- **Exact Paired 10-Seed Wilcoxon Tests (`RLS-E_obs-<IT>-Router` vs Rivals):**
  - vs `RLS-RecencyHeuristic`: `it_t1_5` **`+0.5886`** (`p = 0.00195`, 10/10; NLL `-2.8729`, `p = 0.00195`), `distractor_all` **`+0.2266`** (`p = 0.00195`, 10/10; NLL `-0.6144`, `p = 0.00195`), `post_intro_all` **`+0.2569`** (`p = 0.00195`, 10/10; NLL `-1.2808`, `p = 0.00195`).
  - vs `RLS-NoRouter`: `it_t1_5` **`+0.2641`**, `distractor_all` **`+0.4797`**, `post_intro_all` **`+0.3502`** (all `p = 0.00195`, 10/10).
  - vs `8b-GatedDeltaNet` & `8b-TTT-Linear`: `post_intro_all` **`+0.5206`** / **`+0.5273`** (`p = 0.00195`, 10/10).

---

## 5. Verdict

1. **Protocol 1 (Non-Stationary Regime Flip `T=36`):** Sequential fast-weight rivals (`8b-GatedDeltaNet`, `8b-TTT-Linear`) trained on `T=6` cannot recover from a latent regime flip at `t=18` (`Seen` collapses from `~0.998` to `0.169-0.170`; `Unseen` lags at `0.434` / `0.291` settled), and `RLS-Static` locks onto pre-flip history (`0.349` settled). `RLS-SurpriseForget` (closed-form Bonferroni Mahalanobis + `E_obs` trigger) preserves stationary pre-flip precision (`0.7879` vs `RLS-FixedForget` `0.7569`, `p = 0.00195`, 10/10) and adapts post-flip (`+0.3321` settled over `RLS-Static`, `p = 0.00195`), though on lower-SNR seeds (`54, 57, 60`) its conservative `alpha=0.05/36` threshold triggers less often (`mean post_trig = 0.723`), leaving `RLS-FixedForget` ahead in pooled post-flip settled mean (`0.7391` vs `0.6807`, `p = 0.0273`).
2. **Protocol 2 (160-Clause MDL Haystack):** Unadjusted `Naive-Stage4a-Manager` suffers `1.93` false alarms per 160 clauses (`0.4406` unfragmented clean streams, `0.6355` precision). `Bonferroni-Mahalanobis-Manager` cuts false alarms by **23.6x** (`0.0817 / 160`, `p = 0.00781`), lifts precision to `0.8957` (`p = 0.01953`), preserves `0.9344` unfragmented clean streams (`p = 0.01172`), and improves AUROC (`0.9141` vs `0.8989`, `p = 0.00195`, 10/10) and follow-up NLL (`0.2661` vs `0.2704`, `p = 0.03711`) with conservative per-step recall (`0.3559` vs `0.5129`).
3. **Protocol 3 (`<IT>` Pronoun Coreference Router):** Closed-form `E_obs` Bayesian posterior routing resolves `<IT>` anaphora back to the true referent with **`98.83%`** accuracy (`100%` on blind seed `8`), beating `RecencyHeuristic` by `+58.9` points on `<IT>` (`0.8303` vs `0.2417`, `p = 0.00195`, 10/10) and preventing distractor state corruption (`0.8533` vs `0.6267`, `p = 0.00195`, 10/10).
