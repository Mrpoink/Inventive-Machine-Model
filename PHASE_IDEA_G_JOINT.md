# Joint \(g\) (Friday suggestion)

**Goal:** Deterministic learnable \(g(\text{idea compose}) \rightarrow\) decoder space, trained **with** attention decoder — vs free `Embedding`.

| Variant | \(g\) |
|---------|--------|
| `free_emb` | `nn.Embedding(idea_id)` |
| `compose_raw` | identity on \(\mu_c+\sigma_s\) |
| `g_linear` | Linear on compose (+ light MSE to gold token emb) |
| `g_mlp` | MLP on compose (+ light MSE to gold token emb) |

Encoder: frozen peel lattice. Holdout tokens masked from CE. Metrics always **seen / unseen**.

```bash
cd python
python3 experiment_idea_g_joint_decoder.py \
  --max-vocab 1000 --n-seeds 2 --max-epochs 15 --fixed-cs 256,16
```
