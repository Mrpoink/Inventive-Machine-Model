# Crutch options campaign (IMM-37)

**Overall verify: `VERIFIED`.** `public_beat_claim=false`. Mode bits not open-k.

Five mechanisms per crutch. Winner = best PASS; drop-crutch replacement = NONE for all five.

| Crutch | Winner | Notes |
|--------|--------|-------|
| law+rebuild emit | `hard_law_rebuild` | free/soft/Procrustes FAIL; `law_id_table` peer PASS |
| frozen shared σ | `shared_frozen` | per-cab/thaw/μ-only/VQ FAIL |
| invent+bind | `birth_beta_bind` | thin/hash/delayed PASS; `char_cs` FAIL |
| text traj / k cues | `ft_text_demo_vote` | text ICL + prefix PASS; unlabeled/soft FAIL |
| pooled birth | `pooled_k3_mean` | attn/median/K=5 PASS; single spikes |

## Combined stack

`hard_law_rebuild` + `shared_frozen` + `birth_beta_bind` + `ft_text_demo_vote` + `pooled_k3_mean`.

Remaining holes: open naming without invent+bind; query-only open-k.

## Reproduce

```bash
export PYTHONPATH=python
python3 python/experiment_crutch_emit_lock.py
python3 python/experiment_crutch_frozen_sigma.py
python3 python/experiment_crutch_invent_bind.py
python3 python/experiment_crutch_text_traj_k.py
python3 python/experiment_crutch_pooled_birth.py
python3 python/verify_crutch_options_campaign.py
```

## Artifacts

- `public/data/experiment_crutch_*.json`
- `public/data/verify_crutch_options_campaign.json`
- `python/experiment_crutch_*.py`
- `python/verify_crutch_options_campaign.py`
