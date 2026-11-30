# Best methods with the two-step history chooser

**SURVIVE**, scoped to the rails below. Query-only open-k stays open (640/3200). This is not a general model and not a public beat.

Seeds 11, 12, 13, 14, 17. Same lattice as the two-step history campaign: x = μ + σ, ‖μ‖ = 1, ‖σ‖ = 0.08, cabinets 0–23 train and 24–31 held, five laws. The history chooser reads x_{t-2}, x_{t-1}, and x_t. It does not read x_{t+1}.

| Arm | Held k | Emit | Non-tie |
|---|---:|---:|---:|
| composed two-step | 3120/3200 | 3200/3200 | 3040/3040 |
| one-step factorized | 3120/3200 | 3200/3200 | 3040/3040 |
| rebuild-fit (after known) | 3120/3200 | 3200/3200 | 3040/3040 |
| frozen unroll | 3120/3200 | 3200/3200 | 3040/3040 |
| known-law emit T=4 | — | 3200/3200 | — |
| demo vote | 3200/3200 | 3200/3200 | 3040/3040 |
| single frame | 640/3200 | 685/3200 | 595/3040 |
| raw three frames | 613/3200 | 652/3200 | 574/3040 |
| i.i.d. law | 640/3200 | 677/3200 | 631/3124 |
| free ridge emit | 640/3200 | 237/3200 | 603/3040 |
| demo ridge map | 901/3200 | 23/3200 | 867/3040 |
| no demo | 640/3200 | 640/3200 | 640/3040 |

Bind is 160/160 with the invent-time write and 0/160 without it. A private σ plane recovers the slot on 270/3200 rows. The full monitor, including failure tags, is in the run JSON.

Run it with:

```
cd python && python3 -m imm_best_methods_suite --out /tmp/out.json
python3 -m unittest imm_best_methods_suite.test_invariants
```

Numbers: `public/data/experiment_best_methods_two_step_suite.json`.
