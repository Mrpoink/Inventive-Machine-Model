"""Frozen gates for the verified repair campaign.

Change these only before evaluation seeds 0–3 run. Seed 100 is debug-only
and is excluded from every pooled and blind aggregate.
"""

from __future__ import annotations

import hashlib
import json

SEEDS_PUBLISH = (0, 1)
SEEDS_BLIND = (2, 3)
SEEDS_EVAL = SEEDS_PUBLISH + SEEDS_BLIND
SEED_DEBUG = 100

# --- Lattice ICL vs NRLS ----------------------------------------------------
LAT_D = 32
LAT_N_CAB = 64
LAT_N_SLOTS = 8
LAT_N_WALKS = 8
LAT_NOISE = 0.02
LAT_K = 16
LAT_N_VAL = 128
LAT_N_TEST = 256
LAT_N_PER_ADDR = 3
LAT_RIDGE = 1e-2
LAT_GD_T = 8
LAT_GD_LRS = (0.05, 0.2, 0.5, 1.0)
LAT_MARGIN = 0.02
LAT_TRAP_MAX = 0.05
LAT_CONTROL_MIN = 0.90
LAT_NATIVE_SIGMA = 0.35

# IMM components that may not be relabelled onto textbook least squares.
IMM_COMPONENTS = (
    "lattice_output_snap",
    "lattice_input_snap",
    "law_bank",
    "address_transition",
)
LAT_IMM_ARMS = IMM_COMPONENTS
LAT_TIE_BREAK = LAT_IMM_ARMS

# --- CES without law-id -----------------------------------------------------
CES_D_MU = 24
CES_D_SLOT = 8
CES_N_SLOTS = 12
CES_N_FIT = 12
CES_N_VAL = 4
CES_N_HELD = 8
CES_K = 4
CES_T = 4
CES_M = 4
CES_EPOCHS = 25
CES_HIDDEN = 64
CES_LR = 1e-3
CES_BATCH = 64
CES_N_TRAIN = 2048
CES_NOISE = 0.01
CES_SIGMA = 0.35
CES_TAU = 0.05
CES_RHO_TARGET = 0.40
CES_RHO_COEF = 0.1
CES_RHO_MAX = 0.70
CES_T4_MIN = 0.75
CES_GAP_MAX = 0.15
CES_TRAP_MAX = 0.25
CES_HARD_MIN = 0.99
CES_SANITY_MIN = 0.99
CES_LAWS = ("plus1", "plus3", "mirror", "hypernym")
CES_CONTEXT_ARMS = ("context_es_structured",)

# --- Gorilla ----------------------------------------------------------------
GO_D_MU = 24
GO_D_SLOT = 4
GO_N_SLOTS = 16
GO_N_TRAIN = 12
GO_N_HELD = 8
GO_NOISE = 0.01
GO_SIGMA = 0.35
GO_TRANSFER_MIN = 0.90
GO_TRAP_MAX = 0.25
GO_MU_SWAP_MAX = 0.15
GO_GOLD_INJECT_MIN = 0.90
GO_ANNEAL_STEPS = 80
GO_ANNEAL_LR = 0.05
GO_ANNEAL_DELTA_MIN = 1e-2
GO_ANNEAL_LIFT_MIN = 0.05
GO_SANITY_MIN = 0.95


def gate_blob() -> dict:
    """Every numeric gate, in one json-stable object."""
    return {
        "seeds_eval": list(SEEDS_EVAL),
        "seed_debug_excluded": SEED_DEBUG,
        "lattice": {
            "d": LAT_D,
            "n_cab": LAT_N_CAB,
            "n_slots": LAT_N_SLOTS,
            "n_walks": LAT_N_WALKS,
            "noise": LAT_NOISE,
            "k": LAT_K,
            "n_val": LAT_N_VAL,
            "n_test": LAT_N_TEST,
            "ridge": LAT_RIDGE,
            "gd_T": LAT_GD_T,
            "gd_lrs": list(LAT_GD_LRS),
            "margin": LAT_MARGIN,
            "trap_max": LAT_TRAP_MAX,
            "control_min_addr": LAT_CONTROL_MIN,
            "imm_arms": list(LAT_IMM_ARMS),
            "headline": "acc_cos_0.8",
            "selection": "max val acc among IMM arms, tie break LAT_TIE_BREAK order",
            "bar": "max(test NRLS, test ridge)",
        },
        "ces": {
            "d_mu": CES_D_MU,
            "d_slot": CES_D_SLOT,
            "n_slots": CES_N_SLOTS,
            "n_fit": CES_N_FIT,
            "n_val": CES_N_VAL,
            "n_held": CES_N_HELD,
            "k": CES_K,
            "T": CES_T,
            "M": CES_M,
            "epochs": CES_EPOCHS,
            "hidden": CES_HIDDEN,
            "lr": CES_LR,
            "batch": CES_BATCH,
            "n_train": CES_N_TRAIN,
            "rho_max": CES_RHO_MAX,
            "rho_coef": CES_RHO_COEF,
            "t4_min": CES_T4_MIN,
            "gap_max": CES_GAP_MAX,
            "trap_max": CES_TRAP_MAX,
            "hard_min": CES_HARD_MIN,
            "laws": list(CES_LAWS),
            "min_over_laws": CES_T4_MIN,
        },
        "gorilla": {
            "d_mu": GO_D_MU,
            "d_slot": GO_D_SLOT,
            "n_slots": GO_N_SLOTS,
            "n_train": GO_N_TRAIN,
            "n_held": GO_N_HELD,
            "noise": GO_NOISE,
            "sigma": GO_SIGMA,
            "transfer_min": GO_TRANSFER_MIN,
            "trap_max": GO_TRAP_MAX,
            "mu_swap_max": GO_MU_SWAP_MAX,
            "anneal_steps": GO_ANNEAL_STEPS,
            "anneal_lr": GO_ANNEAL_LR,
            "anneal_delta_min": GO_ANNEAL_DELTA_MIN,
            "anneal_lift_min": GO_ANNEAL_LIFT_MIN,
        },
    }


def prereg_hash() -> str:
    raw = json.dumps(gate_blob(), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode()).hexdigest()[:16]


def render_prereg_md() -> str:
    h = prereg_hash()
    return f"""# Verified repair campaign — pre-registered gates

Written **before** evaluation seeds 0–3. Debug seed {SEED_DEBUG} is excluded from every gate.
Gate hash `{h}`. A result JSON with a different hash was not scored under this document.

Device: CPU. No GPU is present on this machine, and no external API model is used.

A claim is **SURVIVE** only if every numeric test below holds on the pooled seeds 0–3 **and** on the blind seeds 2–3 alone. A failed **protocol** gate **VOIDs** every claim in that experiment. A failed **hypothesis** gate **FALSIFIES** that claim. Thresholds are not moved after the eval seeds run.

## 1. Lattice ICL vs textbook NRLS

World: synthetic lattice walks. `d={LAT_D}`, `{LAT_N_CAB}` cabinets, `{LAT_N_SLOTS}` slots, `{LAT_N_WALKS}` walks. `μ` rows are unit Gaussians. Walk `w` owns cabinets `c ≡ w (mod {LAT_N_WALKS})`. Linear law `y = normalize(W_w x)` with `W_w = 0.75 Q_w + 0.25 I` on the **noisy** `x` (`noise={LAT_NOISE}`). Train walks are even ids. Held walks are odd ids. Episodes have `K={LAT_K}` demos. Validation uses {LAT_N_VAL} episodes from train walks. Test uses {LAT_N_TEST} episodes from held walks. Row pools are disjoint. Demos that share the query address are dropped.

Textbook arms, which are **not** IMM: ridge (`λ={LAT_RIDGE}`) and normalized RLS (unit keys, Sherman–Morrison, `P0 = I/λ`, `β=1`). TF-family peer: {LAT_GD_T} steps of in-context gradient descent on least squares. Step size is chosen on validation from {list(LAT_GD_LRS)}.

IMM arms, in tie-break order: output lattice snap of the ridge prediction, input lattice snap then ridge, a law bank of **train-walk** maps, and an address-transition arm (majority cabinet and slot delta from decoded demos, then emit the lattice point). The law bank is fit on the train-walk pool, not on the episode, and is keyed by the decoded cabinet. Held walk ids are absent from the bank. The address arm sees demo vectors only. No IMM arm receives the walk id.

Native control, same address arm, different law: `y` is the lattice point of slot `s+1` (circle radius {LAT_NATIVE_SIGMA}). This only checks that the arm is not a strawman.

### Protocol
- **HI-P-HONEST.** Same-address demo count is 0.
- **HI-P-CREDIT.** The selected arm's family is IMM and its component is one of {list(LAT_IMM_ARMS)}. Ridge or NRLS tagged as IMM fails this gate.
- **HI-P-SELECT.** The selected arm is the validation winner. Tie break is the order above. Test episodes are held walks only.
- **HI-P-CONTROL.** Address accuracy of `address_transition` on the native slot+1 world is ≥ {LAT_CONTROL_MIN}.

### Hypotheses
- **HI-LATTICE-BEATS-NRLS.** Selected IMM acc@0.8 − max(NRLS, ridge) ≥ {LAT_MARGIN}.
- **HI-TF-PEER.** Selected IMM acc@0.8 − GD-{LAT_GD_T} ≥ {LAT_MARGIN}.
- **HI-TRAPS.** Noise demos and wrong-walk demos each score acc@0.8 ≤ {LAT_TRAP_MAX} for ridge, NRLS, and the selected IMM arm.

Headline metric is acc@0.8 (cosine ≥ 0.8). Address accuracy is reported and is the control metric. NRLS or ridge winning is textbook, not IMM.

## 2. CES without a law id

Block lattice. `μ` is `{CES_N_FIT + CES_N_VAL + CES_N_HELD}` orthogonal cabinets in `d_μ={CES_D_MU}` (`{CES_N_FIT}` fit, `{CES_N_VAL}` val, `{CES_N_HELD}` held). Slot circle radius {CES_SIGMA} in `d_σ={CES_D_SLOT}`, `{CES_N_SLOTS}` slots. Noise {CES_NOISE}. Laws, equal weight: {list(CES_LAWS)}. Hypernym is a cycle **inside** the fit set, inside the val set, and inside the held set. It does not point from fit cabinets at held cabinets.

No arm that is scored as CES receives an integer law id or a law embedding. Context, when present, is `K={CES_K}` one-step pairs from **other slots of the same cabinet**. The query slot is not a demo.

Context candidate `context_es_structured`: from the demos, a μ delta and a 2×2 Procrustes map on the slot plane (reflections allowed), then a residual MLP (hidden {CES_HIDDEN}) trained with energy score `β=1`, `M={CES_M}`, basin scale {CES_TAU}, plus a contraction penalty of weight {CES_RHO_COEF} toward ρ≤{CES_RHO_TARGET}. {CES_EPOCHS} epochs, batch {CES_BATCH}, `{CES_N_TRAIN}` fit samples, Adam lr {CES_LR}, grad clip 5. Rollout is {CES_T} free steps. Demos stay frozen. Address is read only at the end. Nothing snaps onto the lattice between steps.

Unconditioned candidate: the same residual MLP on `x` alone, trained on mixed laws.

Hard law+rebuild: the true address table and the true lattice. It is the baseline, not a CES arm.

Closed-form (correction set to 0) is a baseline, not a CES arm.

### Protocol
- **CE-P-HELD.** Fit, val, and held cabinet sets are pairwise disjoint.
- **CE-P-NOLAW.** Unconditioned `W1` has `{CES_D_MU + CES_D_SLOT}` input rows. Structured features have no law-id channel. A one-hot law id concatenated into the features fails this gate.
- **CE-P-HARD.** Hard law+rebuild t4 address ≥ {CES_HARD_MIN}.
- **CE-P-SANITY.** Noiseless closed form on fit cabinets, plus1, t1 address ≥ {CES_SANITY_MIN}.

### Hypotheses
- **CE-UNCOND-HELD.** Unconditioned t4 ≥ {CES_T4_MIN}, hard − uncond ≤ {CES_GAP_MAX}, and the minimum over the four laws ≥ {CES_T4_MIN}. Also ρ < {CES_RHO_MAX}.
- **CE-CONTEXT-HELD.** The same three accuracy tests for the structured ES arm, ρ < {CES_RHO_MAX}, shuffle-demo t4 ≤ {CES_TRAP_MAX}, and wrong-law-demo t4 ≤ {CES_TRAP_MAX}.

A slot rotation is an isometry. ρ < {CES_RHO_MAX} and a faithful rotation are in tension. Both gates are required. Passing only one is not a survive.

## 3. Gorilla, per-cabinet σ, no gold cabinet

`d_μ={GO_D_MU}` orthogonal cabinets, `{GO_N_TRAIN}` ducks and `{GO_N_HELD}` gorillas, `{GO_N_SLOTS}` slots, slot dimension {GO_D_SLOT}, circle radius {GO_SIGMA}, noise {GO_NOISE}.

**Frame world (the claim).** Each cabinet has its own proper rotation `Q_c`. Slot vectors are `Q_c` applied to a shared regular polygon. The successor is index +1 in that polygon. A shared linear map does not transfer.

**Phase world (diagnostic only).** The same circle, phase-shifted per cabinet. Not a claim.

**Gaussian cloud (trap).** Independent Gaussian slot vectors. Index +1 has no geometry.

The scorer is joint nearest neighbour of the full predicted vector against the catalog of every cabinet and slot. It does not insert the gold cabinet.

The frame arm may see an **unlabeled** census of every slot's `x` in the cabinet (no `y`). Zero-shot uses no gorilla `y`. One-bit uses one labeled pair on slot 0, and that slot is not scored. The sign of the step is the sign of that pair's angle in the cabinet PCA plane. Zero-shot fixes the sign at +1.

μ-swap replaces the predicted μ block with the **negative of the gold μ**, then re-scores with the joint neighbour. Gold-cabinet injection (score slot inside the gold cabinet) is a mutation, not an arm.

Anneal: per-duck codebook `σ_p`, initialized at 0, Adam lr {GO_ANNEAL_LR} for {GO_ANNEAL_STEPS} steps, loss `‖σ_p[c, s+1] − y_σ‖²`. Duck slot indices may be used. Gorilla labels may not. Transfer applies nearest-next in the duck codebooks to gorilla `σ`.

### Protocol
- **GO-P-SCORER.** Joint-scorer address after μ-swap ≤ {GO_MU_SWAP_MAX} on the one-bit frame arm.
- **GO-P-NOSIGN.** The zero-shot and one-bit arms do not read the gold successor except the single labeled pair.
- **GO-P-CENSUS.** With the census replaced by the query alone, one-bit frame address ≤ {GO_TRAP_MAX}.
- **GO-P-GAUSS.** One-bit address on the Gaussian cloud ≤ {GO_TRAP_MAX}.
- **GO-P-GRAD.** Anneal gradient norm of `σ_p` at step 0 is > 0.
- **GO-P-SANITY.** One-bit address on **train** ducks in the frame world ≥ {GO_SANITY_MIN}. If this fails the arm is broken.

### Hypotheses
- **GO-ZERO-SHOT.** Zero-shot frame arm, gorilla address ≥ {GO_TRANSFER_MIN}.
- **GO-ONE-BIT.** One-bit frame arm, gorilla address ≥ {GO_TRANSFER_MIN}, and the scorer protocol gates hold.
- **GO-ANNEAL.** max `|σ_final − σ_init|` ≥ {GO_ANNEAL_DELTA_MIN:g} and duck address lift ≥ {GO_ANNEAL_LIFT_MIN}.
- **GO-ANNEAL-TRANSFER.** Duck codebooks, zero-shot on frame gorillas, address ≥ {GO_TRANSFER_MIN}.

Full-x ridge trained on ducks is a textbook baseline. It is not an IMM arm. The phase world is not a claim.

## Verdict rule

Campaign status, separate from the claim table:

- **VERIFIED** — every hypothesis above is SURVIVE, and the verify script catches every re-injected defect.
- **PARTIAL** — the verify script catches every re-injected defect and reproduces the saved numbers, and at least one hypothesis is not SURVIVE.
- **NOT_VERIFIED** — reproduction fails, a re-injected defect is not caught, or a protocol gate VOIDs an experiment whose hypothesis was scored as SURVIVE.

## Re-injected defects the verify script must catch

| Defect | Real run | Mutated run |
|---|---|---|
| Same-address demos kept | HI-P-HONEST passes | fails |
| Ridge labelled IMM | HI-P-CREDIT passes | fails |
| Law-id one-hot on the CES features | CE-P-NOLAW passes | fails |
| Gold cabinet inserted in the gorilla address | GO-P-SCORER passes | μ-swap stays high, gate fails |
| `σ_p` detached from the anneal loss | GO-P-GRAD passes and Δσ clears | gradient 0 and Δσ fails |
"""


if __name__ == "__main__":
    print(prereg_hash())
    print(render_prereg_md())
