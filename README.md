# Inventive Machine Model

Controlled **idea geometry** for language: English surfaces wear a synthetic compose lattice, motion happens in idea space, and emit stays glued to that geometry.

\[
x = \mu_c + \sigma_s + \varepsilon
\quad\rightarrow\quad
\hat y \approx W x
\quad\rightarrow\quad
\text{address / word}
\]

This is **not** a free-embedding Transformer and **not** GloVe-as-motion. Conventional / co-occurrence signals may **label drawers** only.

## Start here

| Doc | Why |
|-----|-----|
| [`docs/INDEX.md`](docs/INDEX.md) | Full documentation map |
| [`docs/CURRENT_STATUS.md`](docs/CURRENT_STATUS.md) | Verified state, holes, next priority |
| [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) | How the stack works |
| [`docs/WORKING_WITH_ME.md`](docs/WORKING_WITH_ME.md) | How to work with the project owner |
| [`docs/AGENT_HANDOFF.md`](docs/AGENT_HANDOFF.md) | Short checklist for a new local agent |
| [`docs/EXPERIMENT_MAP.md`](docs/EXPERIMENT_MAP.md) | Experiments ↔ verify scripts |
| [`MOTION_EMIT_HARD_EXAMPLE.md`](MOTION_EMIT_HARD_EXAMPLE.md) | Whiteboard numerical walkthrough |
| [`TRANSFER_TO_GITHUB.md`](TRANSFER_TO_GITHUB.md) | Copy to personal private GitHub |
| [`AUDIT.md`](AUDIT.md) | Older validity audit (defer on conflicts with early RESULTS) |

## Current status (short)

**Spine works** (compose → motion → mix emit; ablations die).  
**Semantics clothing** can stack (WordNet+PMI hybrid / pair buckets).  
**Not a general model yet** — push **constrained multi-step emit** next; then horizon; then less lexicon-heavy labeling; then real transfer.

Latest suite: `GENERAL_PUSH_VERIFIED` — see `RESULTS_GENERAL_MODEL_PUSH.md`.

## Setup

```bash
pip install -r python/requirements.txt
# optional NLP deps used by recent semantics / general push:
pip install nltk datasets
python3 -c "import nltk; nltk.download('wordnet'); nltk.download('omw-1.4')"
```

Data expected under `data/` (WikiText-2 raw, GloVe 6B 50d for labeler contrast). Word lists often via `/tmp/words_alpha.txt`.

## Re-verify latest claims

```bash
cd python
python3 verify_general_model_push.py --reuse   # or omit --reuse to rerun
python3 verify_semantics_path_ab.py --reuse
python3 verify_motion_emit_train.py --reuse
```

## Usable toy API (synthetic lattice)

```bash
cd python && python3 train_usable.py
python3 -m slotform generate --start 0 --steps 8
python3 -m slotform spawn-cluster
```

## Web demo (if present)

```bash
npm install
npm run dev
```

## Layout

| Path | Role |
|------|------|
| `docs/` | Status, architecture, working preferences, experiment map |
| `python/geometry_tokenizer/` | Compose lattice tokenizer |
| `python/slotform/` | Earlier CPA / structural LM package |
| `python/experiment_*.py` | Research experiments |
| `python/verify_*.py` | Adversarial / gate verification |
| `public/data/*.json` | Machine-readable results |
| `RESULTS_*.md` / `VERIFY_*.md` | Human writeups (prefer recent + CURRENT_STATUS) |

## Naming

Product / research name: **Inventive Machine Model**.  
Suggested private GitHub repo: `Inventive-Machine-Model` (see `TRANSFER_TO_GITHUB.md`).  
Legacy names in older docs: Slotform, CPA, GeometryTokenizer, controlled emb loops — same research line.
