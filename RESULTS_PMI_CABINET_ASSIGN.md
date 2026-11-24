# PMI / co-occurrence → cabinet assignment (compose \(x\))

**Overall: `PMI_ASSIGN_PASS` / `PMI_ASSIGN_VERIFIED`**

Co-occurrence drives **only** word→\((c,s)\). Vectors stay \(x=\mu_c+\sigma_s+\varepsilon\) (not GloVe-as-\(x\)).

| Arm | related cos | gap vs random pairs | same-cabinet |
|-----|-------------|---------------------|--------------|
| structured | 0.036 | 0.018 | 2% |
| random | 0.041 | 0.006 | 0% |
| **pmi_cluster (1st-order)** | 0.004 | **−0.030** | 2% |
| **pmi_second_order** | **0.081** | **0.052** | **12%** |
| glove_cluster (labels only) | 0.265 | 0.243 | 37% |

### Takeaways
1. **Raw window PMI fails** for synonymy — associates, not synonyms.
2. **Second-order PMI** (shared-neighbor / row geometry) **does** beat random/structured on the related-pair meter — modest but real.
3. **GloVe→cabinets** (still compose \(x\)) is stronger: pretrained synonym geometry as a *labeler*, not as the motion space. Different from past “GloVe trajectories as \(x\)” mush.
4. Round-trip encode = 1.0 on all arms — lattice law intact.
