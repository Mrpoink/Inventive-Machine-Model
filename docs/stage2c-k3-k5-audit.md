---
cursor:
  subagentId: "bc-3eb97239-788e-5fe5-b6d1-5a90b9654b82"
---

# Stage 2c K3 / K5 audit — future_peek + catastrophic NLL

Read-only audit of Worker B (`cursor/stage2c-knockouts-k3-k4-6977` → `python/imm_stage2c_knockouts_b/`) and Worker A (`cursor/stage2c-knockouts-k1-k2-k5-e173` → `python/imm_stage2c_knockouts_a/`), plus store numbers. Zero scored-seed retraining. Plumbing seed **209** used for one-batch shapes/logit magnitudes only. `public_beat_claim=false`. `is_general_model=false`. Written 2026-12-02, America/Indianapolis.

**Audit verdict: `VALID_ARCHITECTURAL_COLLAPSE`.**

---

## 1) K3 `future_peek` hard-fail — exact cause

### Where the check lives

| Piece | Path | Lines |
|---|---|---:|
| Eval helper used at score time | `…/imm_stage2c_knockouts_b/campaign.py` `future_ok` | 698–706 |
| Hard-fail aggregation | `…/imm_stage2c_knockouts_b/campaign.py` `_judge_arm` | 1242–1243 |
| Unused twin helper | `…/imm_stage2c_knockouts_b/model.py` `future_stable_factored` | 1385–1392 |
| Rollout emission | `…/imm_stage2c_knockouts_b/model.py` `rollout_factored` | 1299–1337 |
| Thought features (empty at step 0) | `…/imm_stage2c_knockouts_b/thought.py` `empty_map` / `thought_features` | 30–36 / 70–79 |

Exact failing check (`campaign.py` 698–706):

```python
base = rollout_factored(...)["emission"][0]
tokens[1] = tokens[3].copy()          # perturb clause t=1 with clause t=3 tokens
alt = rollout_factored(...)["emission"][0]
return max(|base[0] - alt[0]|) < 1e-6  # ONLY step-0 emission must be unchanged
```

Hard-fail (`campaign.py` 1242–1243): if `future_stable` is false on any scored seed → append `"future_peek"`.

### Failing seed(s) and logged flag

From `public/data/stage2c_knockouts_b/seed_*.json` (Worker B worktree):

| Seed | K3 `future_stable` | held hard-next | held NLL |
|---:|---|---:|---:|
| 51–57, 59–60, 8 | **True** | ~0.03–0.10 | ~4.3–25.9 |
| **58** | **False** | 0.1608 | 19.613 |

So the campaign-level `hard_fails: ["future_peek"]` is a **single-seed** flag (seed **58** only). K4 is `future_stable=True` on all scored seeds.

### Numeric delta / leak vs helper

Structural dependence at step 0:

1. `rollout_factored` (model.py 1317–1325) starts from `empty_map()`; step-0 emission uses only `sigma[0,:2]` + empty thought features; `write_map(..., sigma[step], sigma[step+1])` runs **after** `emit[step]`.
2. Encoder path is clause-local (`embed_factored` → `encoder(token_batch)` per clause list). Mutating `tokens[1]` cannot change `sigma[0]` except float noise.

Plumbing seed **209** one-batch forward (untrained K3 modules, `cuda:0`, deterministic flags):

| Quantity | Value |
|---|---:|
| `max\|base[0]−alt[0]\|` after `tokens[1]←tokens[3]` | **0.0** (pass ≪ 1e-6) |
| `sigma[0]` max\|Δ\| | **9.3e-10** |
| `sigma[1]` max\|Δ\| | **1.50e-2** (expected) |
| per-step emission max\|Δ\| | `[0.0, 8.7e-3, 7.0e-4, 5.2e-4]` |
| double-roll identical episode max\|Δ\| | **0.0** |

**Conclusion:** K3 did **not** leak future tokens into step-0 emission. The helper compares a quantity that is structurally independent of clause t+1 at step 0. Seed-58 `future_stable=False` is a **one-seed flake** (threshold / residual numeric), not evidence of future peek. It still correctly trips the campaign hard-fail bit because `_judge_arm` ORs any seed.

---

## 2) Exact cause of NLL 13.75 (K3) and 18.04 (K5) vs ln 16 ≈ 2.77

### Train logits (NextRoleHead CE)

| Arm | Path | Lines | What is trained |
|---|---|---:|---|
| K3 | `imm_stage2c_knockouts_b/model.py` `factored_parts` | 919–930 | `logits = role_head(plane[t]+delta(·))`; `F.cross_entropy(logits, roles[:, t+1])` for t=0..2. `infonce_sigma=commit_sigma=0`; **no** GT σ-ring delta MSE. |
| K5 | `imm_stage2c_knockouts_a/model.py` `factored_parts` | 863–875 | Same NextRoleHead next-role CE; current-clause InfoNCE/commit zeroed; free prototypes. |

`NextRoleHead` = bias-free `Linear(2 → 16)` (`model.py` ~357–365 B / ~325 A).

Logged train loss still moves (head is alive), e.g. K3 seed 51 `loss_first=9.883` → `loss_last=3.930` (`seed_51.json`).

### Eval hard-next / 16-way NLL (different head)

| Piece | Path | Lines |
|---|---|---:|
| Distance-softmax instrument | `imm_stage2c_knockouts_b/campaign.py` `score_latent` | 366–427 |
| Temperature | `gates.json` `legacy_softmax_temp` | **0.25** |
| Decoder note | `campaign.py` | 757: `"decoder": "nearest_role_frozen_qr"` |

Exact eval (`score_latent` 388–399):

```python
diffs = plane_codes - emission          # frozen QR role ring[:, :2]
scores = -(diffs * diffs).sum(axis=1) / legacy_temp   # temp=0.25
probs = softmax(scores)
nll = -log(probs[true_next])
hard = argmax(probs) == true_next
```

**Train-vs-eval head mismatch: YES.** Train optimizes a free linear NextRoleHead over `(h,S)` emission. Eval / hard-next / NLL / role-acc all use **unaligned emission vs fixed QR ring distance-softmax**, not `role_head`.

### Plumbing 209 logit magnitudes (untrained; shapes only)

| Instrument | mean / std / min / max |
|---|---|
| NextRoleHead logits | ≈0 / 2.4e-4 / −7.8e-4 / 6.3e-4 |
| NextRoleHead CE | **2.773** ≈ ln 16 |
| Distance scores (temp 0.25) | −4.001 / 0.067 / −4.127 / −3.875 |
| `‖emission‖` mean vs `‖code‖` mean | **0.011** vs **1.0** |
| Eval NLL @ init | **2.715** (near chance) |

After K3/K5 training, plane leaves the unit ring while eval still demands ring landing → squared distances ≫ 1, temp 0.25 amplifies → **NLL ≫ ln 16**.

### Train-template vs held (same collapse)

Pooled seeds 51–60 from scorecards:

| Arm | held hard / NLL | train_template hard / NLL |
|---|---:|---:|
| **K3** | 0.073 / **14.31** (numbers pooled 13.75) | 0.074 / **14.60** |
| **K5** | 0.067 / **17.28** (numbers pooled 18.04) | 0.071 / **17.42** |
| K4 (control) | 0.566 / 1.311 | 0.618 / 1.216 |

Train hard-next/NLL **also collapsed** for K3/K5. This is not held-only OOD; the shared ring instrument is incompatible with next-role-CE-only training that never anchors σ to the QR ring.

---

## 3) Missing K3 representation probes (pooled 51–60)

From `docs/stage2c-knockouts-b-numbers.json` `pooled` (and seed regimes for Adv hard-next):

| Probe | K3-NoDirectRoleSup | K4-NoFixedOrthoM | Notes |
|---|---:|---:|---|
| role-from-σ | **0.1367** | **0.9695** | K3 ≪ BoW floor **0.250**; K5 was **0.2578** |
| role-from-μ | 0.0703 | 0.0742 | both low (guardrail OK) |
| noun-from-σ | 0.1461 | 0.1320 | |
| inter | 0.0033 | 0.0100 | |
| μ-intra | 0.9058 | 0.8826 | |
| Step-2 hard-next | 0.0740 | 0.6299 | |
| Adv hard-next (overall) | **0.0737** | **0.5333** | from seed regimes |
| Adv hard-next\|MOD vs no-MOD | **not logged** | **not logged** | only **role**\|MOD / no-MOD logged |
| Adv Role\|MOD / no-MOD | 0.0847 / 0.0863 | 0.7862 / 0.8328 | |
| M_learned off-diag \|cos\| mean / max | n/a (frozen QR) | **0.0934 / 0.9941** | |
| M_learned effective rank | n/a | **24.0** | |

K3 role-from-σ **0.137** is below BoW 0.250 and below K5’s **0.258** — σ carries essentially no role after ablating current-clause role CE.

---

## 4) Audit verdict

### `VALID_ARCHITECTURAL_COLLAPSE`

Why not `INVALIDATED_BY_WIRING_BUG`:

1. **future_peek** is not a real step-0 leak; one-seed flake does not invent a false architectural win for K3 (K3 already FAIL on Gate 0 / role / NLL).
2. **NLL 13.75 / 18.04** is the honest signature of judging next-role-CE-only arms with the Coupled **frozen-ring distance-softmax**. Representation probes (role-from-σ, Gate 0, train+held hard-next) independently show collapse.
3. Loss curves show NextRoleHead CE trained, but that head is **not** the Coupled claim instrument — removing direct role CE / GT σ-ring is load-bearing **for ring-aligned SplitTrunk**, which is the knockout question.

### Optional clean K3 re-run (fair vs Causal TF only; not required to keep this verdict)

Minimal diff if a follow-up wants TF-fair metrics **without** changing the Coupled knockout claim:

1. In `score_latent` / `regime_report`, when `knockout == "k3_no_direct_role_sup"` (and K5), compute hard-next/NLL from `role_head(emission)` softmax **in addition to** ring distance-softmax.
2. Keep ring metrics as the Coupled-knockout primary; report head metrics as a side table.
3. Soften `future_peek` to require fail on ≥2/10 seeds, or log `max|Δ|` instead of bool-only.

No scored retrain performed here.

---

## Flags

- `public_beat_claim=false`
- `is_general_model=false`
- Soft talk / do not merge
- Workers A/B also locked Causal TF from **blind seed 8** (0.576 / 1.991) — corrected in `stage2c-3a-synthesis.md`
