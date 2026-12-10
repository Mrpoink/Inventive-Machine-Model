# Geometric invent — exhaustive ledger, Mythbusters protocol, piece-wise goals

**Companion:** [`ENCODER_CONTRACT.md`](ENCODER_CONTRACT.md) (encoder = translation only).  
**Product invent goal:** Wiki type-holdout invent via open decode; holdout **not** train targets; FP controlled.  
**Status:** Mechanism OK on `det_nn`. Wiki invent **not found**. Encoder vs NTP were conflated in CE/ctx runs — corrected below.

---

## A. Research goal → movable pieces

Do **not** score one blob metric and shrug. Each piece has its own bar.

| Piece | Question | Primary metrics | Pass invent-relevant? |
|-------|----------|-----------------|------------------------|
| **P0 World** | Is next local in this space? | S0-in-\(\mathcal{X}\), mean rank of gold next | Needed high for geometric invent |
| **P1 Encoder** | Translation only — Idea/state faithful? | E1–E5 in `ENCODER_CONTRACT.md` | Required gate; **≠ invent** |
| **P2 Dynamics \(g\)** | Does a step predict next **state**? | state_mse, open decode from \(\hat x\) | After P0/P1 |
| **P3 Decoder** | Given right point, recover token? | NN recover on `det_nn` / oracle points | Must stay green |
| **P4 Invent** | Holdout types via open decode? | `acc_hold`, `fp_hold`, multi/swap if used | **The claim** |
| **P5 Sequencing** | Does order packaging help P0/P2? | Δ seen / Δ S0 / Δ hold vs ablate position | Helper, not the claim |

**Dependency:** P3 green → P1 green → watch P0 → only then escalate P2/P5 → judge P4.  
Skipping to P4 CE-NTP without P1 is how we lied to ourselves.

---

## B. Mythbusters protocol (every method)

For **each** method \(M\):

### B1. Standard case
Ship \(M\) at the **default / literature-simple** setting. Record all piece metrics in §A.

### B2. Escalation ladder (achieve the goal — how far?)
Change **one axis at a time** until **piece bar** hits or **resource ceiling**.

Example — CE next-point predictor (this is **P2/NTP**, not encoder):

| Rung | Change | Stop if |
|------|--------|---------|
| 0 | Standard: ctx=4, h=256, epochs=30, V=1000 | — |
| 1 | width 512 → 1024 → 2048 | hold≥0.05 or OOM/time ceiling |
| 2 | depth +1,+2 blocks | same |
| 3 | ctx 4→8→16→32 | same |
| 4 | epochs 30→100→300 | same |
| 5 | vocab/data 1k→5k→full wiki windows | same |

**Report always:**
- Best Wiki `acc_hold` on ladder  
- **Smallest** config that would hit hold≥0.05 **if any**  
- Or: **UNREACHABLE under ceiling** \(C\) (state \(C\): GPU-hours, max width, …)

Same ladder shape for encoder methods (rungs = cabinets, pca dim, learned \(\mu\sigma\), …) but bars = **E1–E5**, not hold.

### B3. Break-the-method / controls
- Shuffle next labels (must kill P0/P2 signal)  
- `det_nn` (must keep P3/P4 if geometric)  
- Holdout CE **on** (must raise hold — proves decode table can represent \(h\); **disqualifies invent claim**)

### B4. Log
Append §G. Update §D/E. Never delete rows; mark superseded.

---

## C. Non-negotiables

| Rule | Detail |
|------|--------|
| Worlds | `det_nn` + `wiki` |
| Holdout | Masked from **train targets**; stay in decode table |
| Splits | Train/eval windows; no train-pair scoring |
| Metrics | Piece metrics in §A; always `acc_seen`, `acc_hold`, `fp_hold` when scoring decode |
| Label runs | `ENCODER` \| `DYNAMICS` \| `NTP_POINTER` \| `MAP` \| `SEQ` so NTP ≠ encoder |
| Ceiling | Declare before ladder (default: width≤2048, ctx≤32, epochs≤300, ≤2 seeds on ladder peak) |

**Forbidden as invent evidence:** closed CE on holdout; recall-only; coverage alone; NTP accuracy called “encoder works.”

---

## D. Inventory — done (exhaustive for this leg)

### D1. Maps / Idea encode (ENCODER-ish / MAP)

| ID | Method | Standard result | Escalated? | Piece moves | Invent |
|----|--------|-----------------|------------|-------------|--------|
| M1 | peel k-means Idea | codec OK-ish; Wiki S0 low | partial (cs sweeps in older phases) | P1 mixed; P0 fail | no |
| M2 | pca_grid | no Wiki invent | no full myth ladder | P0 fail | no |
| M3 | pca_kmeans | cov~0.8; Wiki S0 worse/equal | no | P1 partial; P0 fail | no |
| M4 | time-aug → Idea | `TIME_NO_GAIN` | β reduced once | P5 null | no |

### D2. Dynamics \(g\) (DYNAMICS) — GPU full

| ID | Method | Standard | Escalated? | Piece moves | Invent |
|----|--------|----------|------------|-------------|--------|
| G0 | nn1 / raw | det hold=1; wiki S0~0.01 | n/a baseline | P3/P4 ok on det; P0 wiki fail | wiki no |
| G1 | velocity | fail det+wiki | no | P2 wrong physics | no |
| G2 | newton_secant | fail | no | P2 fail | no |
| G3 | convex_blend | fail | no | P2 fail | no |
| G4 | residual_mlp | det strong; wiki seen~0.08 hold~0 | no width ladder | P2 fits det | no |
| G5 | linear_ss | like G4 | no | P2 fits det | no |
| G6 | soft_idea | weaker | no | P2 weak | no |

Verdict: `DYN_NO_WIKI_INVENT`.

### D3. Next-point predictors (NTP_POINTER) — **not encoder**

| ID | Method | Standard | Escalated? | Piece moves | Invent |
|----|--------|----------|------------|-------------|--------|
| N1 | ctx MLP + MSE | seen~0.09 | no | P2/NTP seen SIGNAL | no |
| N2 | ctx MLP + CE-into-E | seen~0.12 | **partial:** richer ctx/width **hurt** | CE > MSE; P4 flat | no |
| N3 | residual ctx + CE | seen~0.07 | no | weaker than N2 | no |

**Gap (your Mythbusters ask):** N2 never ran width/depth/epoch ladder to “how big for hold≥0.05.” Status: **open → U-N2-LADDER**.

### D4. Sequencing (SEQ)

| ID | Method | Result | Notes |
|----|--------|--------|-------|
| S0 | context window \(k\) | helps NTP vs raw | already in N1/N2 |
| S1 | time scalar aug | TIME_NO_GAIN | absolute time |
| S2 | RoPE on context | **not run** | backlog U1 |

---

## E. Positive fragments (compose later)

1. Open NN decode + holdout-masked train is valid (**det_nn**).  
2. CE-into-\(E\) > MSE for Wiki **seen**.  
3. Short ctx (≈4) beat long ctx at fixed epochs for NTP.  
4. Idea coverage ≠ Wiki local next.  
5. Encoder gates ≠ NTP metrics (`ENCODER_CONTRACT.md`).

---

## F. Backlog — must not silently skip

Status: `open` | `running` | `done` | `skipped(reason)`.

### Encoder (translation)

| ID | Item | Mythbusters | Status |
|----|------|-------------|--------|
| U-E1 | Re-measure peel/pca_kmeans on **E1–E5 only** | Standard + escalate cabinets/pca dim until E-gates or ceiling | open |
| U-E2 | **Learn** \(\mu,\sigma\) for recon/roundtrip (no NTP) | Ladder capacity | open |
| U-E3 | Soft→hard Idea assign | Standard vs escalate | open |
| U-E4 | Own tokenizer + emb trained for E-gates only | Large | open |

### P0 geometry / positions

| ID | Item | Mythbusters | Status |
|----|------|-------------|--------|
| U-P0a | Finetune row positions / offsets for S0-in-X (holdout masked) | Ladder LR/epochs/dim | open |
| U-P0b | Learned metric (Mahalanobis) on frozen E | Ladder rank | open |

### Dynamics / NTP (labeled correctly)

| ID | Item | Mythbusters | Status |
|----|------|-------------|--------|
| **U-N2-LADDER** | CE pointer: how big for hold≥0.05? | Width/depth/ctx/epochs/data until hit or UNREACHABLE | open **(priority)** |
| U-G4-LADDER | residual_mlp size ladder on Wiki hold | same | open |
| U1 | RoPE context → CE pointer | Standard RoPE vs no-pos; then escalate | open |
| U6 | Mixture / probabilistic \(g\) | Standard then escalate components | open |

### Product-adjacent (out of geometric invent claim)

| ID | Item | Status |
|----|------|--------|
| U-MEM | Memory / inject path | open (separate claim) |

**Composition:** New run cites IDs reused + piece bars watched.

---

## G. Mythbusters report template (paste into RESULTS)

```text
Method: <name>   Track: ENCODER|DYNAMICS|NTP_POINTER|MAP|SEQ
Hypothesis: ...
Pieces watched: P0/P1/P2/P3/P4/P5
Standard: <config> → <metrics>
Ladder:
  rung k: <change> → hold=... seen=... (or E1=...)
Ceiling: <...>
Farthest point: <best metric>
Goal hit? YES at <config> | NO — UNREACHABLE under ceiling
Controls: shuffle=... det_nn=... holdout_CE_probe=...
Ledger IDs: ...
```

---

## H. Encoder verification (answer in one place)

**Q: Is the encoder doing next-token prediction?**  
**A: It must not.** Encoder = translation (E1–E5). Next-token = \(g\) / NTP_POINTER.

**Q: Test that encoder does its job?**  
**A:** E1 roundtrip recover, E2 coverage, E3 recon, E4 stability, E5 holdout still encodable — see `ENCODER_CONTRACT.md`.  
**Not** Wiki next-token acc.

---

## I. Log (append-only)

| Date | Run | Track | Verdict | Note |
|------|-----|-------|---------|------|
| 2026-11-22 | Dynamics GPU | DYNAMICS | DYN_NO_WIKI_INVENT | G0–G6 |
| 2026-11-22 | Phi S0 | NTP_POINTER | PHI_S0_SIGNAL | was mis-sold as geometry fix |
| 2026-11-22 | Emb harder | NTP_POINTER | EMB_HARDER_SIGNAL | CE>MSE; no invent; no size ladder |
| 2026-11-22 | Ledger+contract | META | — | Exhaustive + Mythbusters + encoder split |
| 2026-11-22 | Idea pipeline | ARCH | PIPELINE_ENCODER_WEAK | Wiki tok\|idea **seen~0.46** unseen=0; E1 weak; not inverse |
| 2026-11-22 | Geom match battery | MAP | GEOM_MATCH_WEAK | 8 techniques; S0 still ~0.01 |
| 2026-11-22 | Encoder geometry hunt | ENCODER | **ENCODER_GEOM_PASS** | E1a=1.0; cos~0.97 at peel 512×16; token-E1 was wrong bar |
| 2026-11-22 | Joint g + attn decoder | ARCH | **G_JOINT_SEEN_WIN** | Friday: compose/g ≫ free_emb (0.89 vs 0.55); unseen=0 |
| 2026-11-22 | Proj auto gen1–3 | ARCH | **STOP proj-invent** | MSE hurts; residual preserves; no unseen; compose+attn is seen ceiling |
| 2026-11-22 | Emb↔Idea↔Emb L1–3 | ENCODER | **SEAMLESS_BRIDGE** | Spawn/unused invent emb cos=1; compose canonical; token invent still separate |
| 2026-11-22 | N+1 loops 1–3 | DYNAMICS | **MIDDLE_BOTTLENECK** | Teacher tok\|compose ~0.88; Wiki next-addr ~0.13; residual compose fails Wiki |
| 2026-11-22 | N+1 reverify + middle scale | DYNAMICS | **VERIFIED + NO_GAIN** | Fresh seeds confirm teacher/addr/pipe; scale-up TF/GRU no addr lift |
| 2026-11-22 | Opus adversarial N+1 verify | DYNAMICS | **NUMBERS OK / STORY OVERSTATED** | Middle≈mode collapse; teacher≈drawer lookup; L3 mask leak; invent=0 by construction |
| 2026-11-23 | N+1 L4 many2one+invent | DYNAMICS | **INVENT_NOT_TEACHABLE** | Drawers many-to-one OK; oracle holdout-addr bigram≈0.007; invent addr≈0.01 |
| 2026-11-23 | N+1 L5 invent reform | DYNAMICS | **TRANS_PARTIAL / UNUSED_NULL** | Withheld-edge room 0.17, middle 0.03; unused proposals ≤ random |
| 2026-11-23 | N+1 L6 leak-hard scale | DYNAMICS | **NO_GAIN (L5 DEFLATED)** | Integrity OK; room≈uni≈0.06; scale hurts; beat-restricted≠invent |

### D5. Architecture / geom-match (added)

| ID | Method | Seen | Unseen | Note |
|----|--------|------|--------|------|
| A1 | next-idea + token\|idea decode | wiki tf ~0.46 | 0 | Encoder E1 fail; seen OK |
| GM1–8 | identity…sinkhorn align X↔Y | recover~0.4 | — | S0 no lift |
