# Geometry match battery — unclear geometry techniques

Align GloVe rows \(X\) with Idea-composed vectors \(Y=\mathrm{compose}(\Phi(X))\).

## Techniques
`identity`, `center`, `procrustes`, `linear_lstsq`, `cca`, `mlp`, `infonce`, `sinkhorn`

## Metrics (seen vs unseen tokens)
- **recover_*** — mapped \(x_i\) NN to aligned table recovers \(i\)
- **s0_*** — Wiki next-token via NN in aligned space

## Run
```bash
cd python
python3 experiment_geometry_match_ablation.py \
  --max-vocab 1000 --n-seeds 2 --max-epochs 25 \
  --max-windows 2000 --fixed-cs 64,8
```
