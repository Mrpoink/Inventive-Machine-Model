# GeometryTokenizer

English surfaces that **wear** the controlled compose law — not GloVe/BPE co-occurrence geometry.

```text
x = μ_c + σ_s + ε
a = c * n_slots + s
encode(x) = nearest catalog row
```

## API

```bash
cd python && python3 -m geometry_tokenizer
```

```python
from geometry_tokenizer import GeometryTokenizer
tok = GeometryTokenizer(d=32, seed=0)
tok.encode_text("duck walk gorilla")
tok.embed_tokens(["duck", "gorilla"])          # compose vectors
tok.decode_addr(tok.encode_vec(x))
tok.invent(c=1, s=2)                           # on-manifold unused pair
tok.self_check()                               # geometry gates
```

## Self-check gates (PASS)
catalog identity, noisy compose hit ≥ 0.95, lexicon complete, word→compose→addr, invent on-manifold, shuffled catalog breaks identity, drawer synonyms, unknown tokens rejected.

## Not yet
Wiki-scale vocab, learned subword pieces, or motion in English vector space. Motion middle still runs on compose `x` / addresses.
