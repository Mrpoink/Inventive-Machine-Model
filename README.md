# SLOTFORM

A from-scratch **cluster + shared-position** encoder: the model invents embeddings by choosing a cluster, then a within-cluster slot from a **global** discrete code — the same slot geometry for every cluster.

## Idea

```
input → front MLP → cluster head (SoftDiscrete)
                  → 5 axes × 5 options (Gumbel-Softmax, shared across clusters)
embedding = ClusterEmbed[c] + SharedPositionEmbed[(s,s,s,s,s)]
```

- Front layers pick the cluster.
- The bottleneck picks a position **inside** that cluster.
- Slot `s` always uses the diagonal code `(s,s,s,s,s)` for **all** clusters.
- New clusters can appear later without inventing new slot codes.

This is close in spirit to hierarchical / product vector quantization, but with an explicit shared within-cluster layout and a transformer that consumes the invented embeddings.

## Verdict

**Yes** — a transformer-like stack can create its own embeddings this way. You do not need a pretrained tokenizer; you need a training signal (token recovery, commitment to diagonal codes, and optionally language-model loss).

## Run the web demo

```bash
npm install
npm run dev
```

Open the app, then scroll to the lab for the trained embedding scatter, curves, and slot table.

`npm run dev` uses webpack (not Turbopack) so client hydration and the cluster filter chips work reliably. For a production preview: `npm run preview`.

## Retrain the model

```bash
pip install -r python/requirements.txt
python python/train.py
```

Writes `public/data/results.json` consumed by the UI.

## Layout

| Path | Role |
|------|------|
| `python/cluster_position_encoder.py` | Encoder, Gumbel bottleneck, tiny transformer |
| `python/train.py` | Synthetic world + training + JSON export |
| `src/components/demo/*` | Interactive lab UI |
| `public/data/results.json` | Latest trained artifact |
