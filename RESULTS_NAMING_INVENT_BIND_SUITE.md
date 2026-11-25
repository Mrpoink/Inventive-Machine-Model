# Invent+bind naming suite (IMM-23)

**Overall: `PASS`.** Adversarial verify: **`VERIFIED`**.  
IMM-21 winners (`birth_beta_bind`, `birth_thin_register`) hold on the dedicated naming gate suite. Public `fair_budget_walks`: **SIMILAR** / `public_beat_claim=false`. **Naming stack does not change public headlines.**

## A) Own naming gates

| Arm | Role | Verdict | held soft | held reg | known | shuffle | birth |
|-----|------|:-------:|----------:|---------:|------:|--------:|------:|
| birth_beta_bind | winner | **PASS** | **1.000** | **1.000** | **1.000** | **0.000** | 1.000 |
| birth_thin_register | winner | **PASS** | **1.000** | **1.000** | **1.000** | 0.094 | 1.000 |
| beta_from_mu_sigma | neg | **FAIL** | 0.000 | 0.000 | 0.000 | 0.000 | 1.000 |
| lexicon_register | baseline | **FAIL** | 0.000 | 0.000 | **1.000** | 0.000 | 0.000 |

Gates: held≥0.40, known≥0.70, shuffle≤0.15, μ/σ frozen. Fresh seed 7 matches; scramble-β shuffle dies.

## B) Public fair_budget_walks

`naming_stack_changes_public_headlines=false` — invent+bind writes β/thin register at invent time; fair TF + walks never call invent/bind.

| Metric | Published | Now | Status |
|--------|----------:|----:|:------:|
| fair all_sup geom acc@0.8 | 0.941217 | 0.941217 | SIMILAR |
| fair all_sup tf acc@0.8 | 0.918265 | 0.918265 | SIMILAR |
| walks all_held cos | 0.872582… | 0.872582… | SIMILAR |
| walks half_held cos | 0.064156… | 0.064156… | SIMILAR |
| walks half+ICL held | 0.796558… | 0.794823… | SIMILAR |
| walks leak 12k/25ep all_held | — | +0.0172 | IMPROVED_LEAK (refused) |

`continuity_with_published=true`. `public_beat_claim=false`.

## Caveat

PASS = invent-time observe+bind. Does **not** close unsupervised string→(c,s) without bind (hole-campaign still FAIL on that stricter hole). No public beat.

## Reproduce

```bash
PYTHONPATH=python python3 python/experiment_naming_invent_bind_suite.py --skip-public-runs
PYTHONPATH=python python3 python/verify_naming_invent_bind_suite.py
```

(`--skip-public-runs` recomputes continuity from committed fair_budget_walks JSON; invent+bind cannot move those headlines.)

## Artifacts

- `public/data/experiment_naming_invent_bind_suite.json`
- `public/data/verify_naming_invent_bind_suite.json`
- `python/experiment_naming_invent_bind_suite.py`
- `python/verify_naming_invent_bind_suite.py`
