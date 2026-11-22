# Encoder geometry hunt

Focus: **translation geometry** (token ↔ Idea lattice), not NTP.

## Corrected bars (`ENCODER_CONTRACT.md`)
- **E1a** address roundtrip ≥ 0.95  
- **E3** recon cos ≥ 0.85  
- Many-to-one: token-unique NN recover is **not** required  

## Ladder
peel / pca_kmeans / **learned_additive** μ+σ · escalate \(C,S\) through capacity ≥ V.

```bash
cd python
python3 experiment_encoder_geometry_hunt.py --max-vocab 1000 --n-seeds 2 --learned-epochs 40
# smoke:
python3 experiment_encoder_geometry_hunt.py --smoke --max-vocab 400 --n-seeds 1
```
