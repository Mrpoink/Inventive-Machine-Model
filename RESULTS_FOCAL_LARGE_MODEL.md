# Focal CE on the large EmbMiddle

Overall `PARTIAL`. Winner `law_scorer`. Beats rebuild-fit: no. Beats plain CE: no. Query-only open-k: `FAIL`. Verify: `VERIFIED`. Not a general model.

Scale point `large`: frame d=256, hidden=1024, reference EmbMiddle 1,575,168 parameters, step head 1,580,037 parameters, AdamW 2e-3, weight decay 0.01, batch 128, 20 epochs. Mode bits stay banned at test. Gate `3c368af77d8c3d2a301a8463f5b62527801e9424ff0d871742271617e06740e3`.

| Arm | Verdict | Pooled | Pooled k | Margin | Fresh | Fresh k | Fresh margin |
|---|---|---:|---:|---:|---:|---:|---:|
| law_scorer | SURVIVE | 4003/4096 | 0.977 | 0.955 | 994/1024 | 0.971 | 0.945 |
| plain_ce | SURVIVE | 2250/4096 | 0.549 | 0.630 | 624/1024 | 0.609 | 0.732 |
| focal_emb | FALSIFIED | 2018/4096 | 0.493 | 0.503 | 673/1024 | 0.657 | 0.551 |
| no_step_ce | FALSIFIED | 828/4096 | 0.202 | 0.011 | 206/1024 | 0.201 | 0.004 |

Focal misses pooled k (0.493) and pooled within-isometry (0.581). Plain CE survives and still loses to rebuild-fit. The tiny sidecar citation is plain CE 2432/4096 and focal 2661/4096. Those counts are not gates on this trunk.

Rerun: `cd python && python3 verify_focal_large_model.py`.
