# Controlled embeddings — Loops 6–9 (forced flip unlock)

Adversarial policy: shuffle-after-recompute, wrong-recompute, scramble-z, plain ≈ always-\(f_0\), large \(n\).

World: train clear mode-0 only; eval clear mode-1. \(x=\mu_c+\sigma_s+\varepsilon\); \(f\) is mode-gated linear map on context; mode from \(\bar z\).

## Loop 6 — Forced mode-flip → `FORCED_FLIP_PASS`
Force \(z\) into mode-1 on fraction \(p\) of batch, **recompute** \(y'=f(x')\).

| condition | mode-1 cos | mode match |
|-----------|------------|------------|
| Plain | ~0.05 | 0 |
| flip \(p=0.25\) | ~0.86 | high |
| flip \(p=0.50\) | ~0.89 | high |
| flip \(p=0.75\) | ~0.92 | ~1.0 |
| c-noise only | ~0.05 | 0 |
| shuffle | ~0 | — |
| ceiling | ~0.997 | 1.0 |

**Unlock:** experiencing recomputed cross-mode pairs. Soft z-noise (L5b) was not enough.

## Loop 7 — Adversarial audit → `FORCED_FLIP_VERIFIED`
| check | result |
|-------|--------|
| natural mode-1 still high | ~0.89 |
| scramble \(z\to\) mode-0 on mode-1 inputs | gold cos ~0.03; follows \(f_0\) ~0.997 |
| wrong-recompute (flip \(z\), keep \(y=f_0\)) | ~0.05 fail |
| weak mode-1 | ~0.81 OK |

Model **uses \(z\)**; not memorizing force_mode constants alone.

## Loop 8 — ModeMoE + low flip → `LOW_FLIP_VERIFIED`
| | flip 0.15 cos | flip 0.50 cos |
|--|---------------|---------------|
| MLP | ~0.84 | ~0.89 |
| ModeMoE | **~0.999** | **~1.00** |

Shuffle / wrong-recompute still dead. Explicit mode head is more flip-efficient.

## Loop 9 — Curriculum + final audit → `CURRICULUM_AUDIT_PASS`
Schedules at mean flip ≈ 0.15 (const / ramp / frontload / backload):

| | MoE cos | MLP cos |
|--|---------|---------|
| const | **0.999** | 0.84 |
| ramp | **0.999** | 0.80 |
| frontload | **0.995** | 0.71 |
| backload | **0.999** (flip~0.10) | 0.78 |

Adversarial: plain stuck, shuffle dead, wrong-recompute fails. Curriculum shape is **secondary**; MoE + any schedule that supplies recomputed flips passes.

## Locked claim
Forced mode-flip **with correct recompute** is necessary and sufficient to unlock held mode-1 on this world. ModeMoE reaches ceiling at ~15% flip; MLP needs more. Soft idea-noise without mode-crossing pairs does not unlock.

Artifacts: `public/data/experiment_controlled_emb_loop{6,7,8,9}_*.json`
