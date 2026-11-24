"""
GeometryTokenizer — English surfaces that wear the synthetic compose law.

Constraints (hard):
  x = μ_c + σ_s + ε
  address a = c * n_slots + s
  encode(x) = nearest catalog row (L2)
  many surface strings → one address (drawers)
  unused (c,s) still has legal compose x = μ+σ

This is NOT a GloVe/BPE co-occurrence tokenizer. Motion stays on addresses / x.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable

import numpy as np


DEFAULT_CABINETS: dict[int, list[str]] = {
    0: ["duck", "mallard", "drake"],
    1: ["gorilla", "ape", "silverback"],
    2: ["walk", "step", "stride"],
    3: ["breathe", "inhale", "exhale"],
    4: ["hand", "palm", "fist"],
    5: ["foot", "paw", "sole"],
    6: ["water", "pond", "lake"],
    7: ["tree", "canopy", "branch"],
}


@dataclass
class LexiconSpec:
    cabinets: dict[int, list[str]] = field(default_factory=lambda: dict(DEFAULT_CABINETS))
    n_slots: int = 4
    seed: int = 0


class GeometryTokenizer:
    def __init__(
        self,
        d: int = 32,
        n_cabinets: int | None = None,
        n_slots: int = 4,
        noise: float = 0.05,
        seed: int = 0,
        lexicon: LexiconSpec | None = None,
    ):
        self.d = d
        self.n_slots = n_slots
        self.noise = noise
        self.seed = seed
        self.lexicon_spec = lexicon or LexiconSpec(n_slots=n_slots, seed=seed)
        cab = self.lexicon_spec.cabinets
        self.n_cabinets = n_cabinets or (max(cab.keys()) + 1)
        assert self.n_cabinets >= 1 and self.n_slots >= 1
        self.n_addr = self.n_cabinets * self.n_slots

        rng = np.random.default_rng(seed)
        self.mu = rng.normal(0, 1, size=(self.n_cabinets, d)).astype(np.float32)
        self.mu /= np.linalg.norm(self.mu, axis=1, keepdims=True) + 1e-8
        self.sigma = rng.normal(0, 0.35, size=(self.n_slots, d)).astype(np.float32)
        self.catalog = np.zeros((self.n_addr, d), dtype=np.float32)
        for c in range(self.n_cabinets):
            for s in range(self.n_slots):
                self.catalog[c * self.n_slots + s] = self.mu[c] + self.sigma[s]

        self.word_to_addr: dict[str, int] = {}
        self.addr_to_words: dict[int, list[str]] = {a: [] for a in range(self.n_addr)}
        self.addr_to_canonical: dict[int, str] = {}
        self._build_lexicon(rng)

    # --- lattice -------------------------------------------------------------

    def addr(self, c: int, s: int) -> int:
        return int(c) * self.n_slots + int(s)

    def split_addr(self, a: int) -> tuple[int, int]:
        return int(a) // self.n_slots, int(a) % self.n_slots

    def compose(self, addr: int | np.ndarray, *, add_noise: bool = False, rng: np.random.Generator | None = None) -> np.ndarray:
        a = np.asarray(addr, dtype=np.int64)
        if self.catalog is not None:
            x = self.catalog[a].copy()
        else:
            c = a // self.n_slots
            s = a % self.n_slots
            x = (self.mu[c] + self.sigma[s]).astype(np.float32)
        if add_noise:
            rng = rng or np.random.default_rng(self.seed + 99)
            x = x + rng.normal(0, self.noise, size=x.shape).astype(np.float32)
        return x

    def encode_vec(self, x: np.ndarray, *, method: str = "catalog") -> np.ndarray:
        """Nearest address. method='catalog' (exact CS) or 'factorized' (O(C+S), scalable)."""
        x = np.asarray(x, dtype=np.float32)
        single = x.ndim == 1
        if single:
            x = x[None, :]
        if method == "factorized" or self.catalog is None:
            # nearest μ, then nearest σ on residual — avoids CS catalog NN at scale
            x2 = (x ** 2).sum(-1, keepdims=True)
            m2 = (self.mu ** 2).sum(-1)[None, :]
            c = (x2 + m2 - 2 * (x @ self.mu.T)).argmin(-1)
            resid = x - self.mu[c]
            r2 = (resid ** 2).sum(-1, keepdims=True)
            s2 = (self.sigma ** 2).sum(-1)[None, :]
            s = (r2 + s2 - 2 * (resid @ self.sigma.T)).argmin(-1)
            a = (c * self.n_slots + s).astype(np.int64)
        elif method == "catalog":
            x2 = (x ** 2).sum(-1, keepdims=True)
            c2 = (self.catalog ** 2).sum(-1)[None, :]
            dist = x2 + c2 - 2 * (x @ self.catalog.T)
            a = dist.argmin(-1).astype(np.int64)
        else:
            raise ValueError(method)
        return a[0] if single else a

    def invent(self, c: int, s: int) -> np.ndarray:
        """On-manifold embedding for any (c,s), including unused surfaces."""
        return self.mu[c] + self.sigma[s]

    # --- lexicon / English surface ------------------------------------------

    def _build_lexicon(self, rng: np.random.Generator) -> None:
        cab = self.lexicon_spec.cabinets
        for c in range(self.n_cabinets):
            words = cab.get(c, [f"cab{c}"])
            for s in range(self.n_slots):
                a = self.addr(c, s)
                if s < len(words):
                    w = words[s]
                    if w in self.word_to_addr:
                        w = f"{words[s]}_c{c}"
                else:
                    w = f"cab{c}_s{s}"
                self._register(w, a, canonical=True)
                # drawer synonym
                if len(words) > 1:
                    alt = f"{words[(s + 1) % len(words)]}_syn{a}"
                    self._register(alt, a, canonical=False)

    def _register(self, word: str, addr: int, *, canonical: bool) -> None:
        w = word.lower().strip()
        if w in self.word_to_addr and self.word_to_addr[w] != addr:
            raise ValueError(f"word collision: {w}")
        self.word_to_addr[w] = addr
        bucket = self.addr_to_words.setdefault(addr, [])
        if w not in bucket:
            bucket.append(w)
        if canonical or addr not in self.addr_to_canonical:
            self.addr_to_canonical[addr] = w

    def add_word(self, word: str, c: int, s: int, *, canonical: bool = False) -> int:
        a = self.addr(c, s)
        self._register(word, a, canonical=canonical)
        return a

    @property
    def vocab(self) -> list[str]:
        return sorted(self.word_to_addr.keys())

    def tokenize(self, text: str) -> list[str]:
        """Whitespace tokenize; unknown tokens kept as raw (no address)."""
        return [t.lower() for t in text.strip().split() if t.strip()]

    def encode_tokens(self, tokens: Iterable[str]) -> list[int | None]:
        out: list[int | None] = []
        for t in tokens:
            out.append(self.word_to_addr.get(t.lower()))
        return out

    def encode_text(self, text: str) -> list[int | None]:
        return self.encode_tokens(self.tokenize(text))

    def decode_addr(self, addr: int | np.ndarray, *, canonical: bool = True) -> str | list[str]:
        def one(a: int) -> str:
            a = int(a)
            if canonical and a in self.addr_to_canonical:
                return self.addr_to_canonical[a]
            words = self.addr_to_words.get(a) or []
            return words[0] if words else f"<addr{a}>"

        if isinstance(addr, (int, np.integer)):
            return one(int(addr))
        return [one(int(a)) for a in np.asarray(addr).tolist()]

    def embed_tokens(self, tokens: Iterable[str], *, add_noise: bool = False) -> np.ndarray:
        """Map known tokens → compose vectors; unknowns → NaN rows."""
        toks = list(tokens)
        x = np.full((len(toks), self.d), np.nan, dtype=np.float32)
        rng = np.random.default_rng(self.seed + 7)
        for i, t in enumerate(toks):
            a = self.word_to_addr.get(t.lower())
            if a is not None:
                x[i] = self.compose(a, add_noise=add_noise, rng=rng)
        return x

    def roundtrip_text(self, text: str) -> dict:
        toks = self.tokenize(text)
        addrs = self.encode_tokens(toks)
        known = [a for a in addrs if a is not None]
        if not known:
            return {"tokens": toks, "addrs": addrs, "decoded": [], "addr_hit": 0.0, "surface_hit": 0.0}
        x = self.compose(np.array(known, dtype=np.int64), add_noise=True)
        rec = self.encode_vec(x)
        decoded = self.decode_addr(rec)
        if isinstance(decoded, str):
            decoded = [decoded]
        # surface hit: recovered addr matches intended
        addr_hit = float((rec == np.array(known)).mean())
        surface_hit = float(
            np.mean([
                self.word_to_addr.get(d, -1) == a for d, a in zip(decoded, known)
            ])
        )
        return {
            "tokens": toks,
            "addrs": addrs,
            "decoded": decoded,
            "addr_hit": addr_hit,
            "surface_hit": surface_hit,
        }

    # --- gates ---------------------------------------------------------------

    def self_check(self, n_noise: int = 2000) -> dict:
        """Adversarial-ish geometry gates for the tokenizer itself."""
        rng = np.random.default_rng(self.seed + 123)
        # 1. catalog identity
        id_hit = float((self.encode_vec(self.catalog) == np.arange(self.n_addr)).mean())
        # 2. noisy compose → same addr
        addrs = rng.integers(0, self.n_addr, size=n_noise)
        x = self.compose(addrs, add_noise=True, rng=rng)
        noise_hit = float((self.encode_vec(x) == addrs).mean())
        # 2b. factorized encode agrees with catalog encode (scalability path)
        fac = self.encode_vec(x, method="factorized")
        cat = self.encode_vec(x, method="catalog")
        factorized_agree = float((fac == cat).mean())
        # 3. lexicon coverage: every addr has canonical
        cov = float(len(self.addr_to_canonical) == self.n_addr)
        # 4. word → addr → compose → encode → addr
        words = self.vocab
        w_addrs = np.array([self.word_to_addr[w] for w in words])
        xw = self.compose(w_addrs, add_noise=True, rng=rng)
        wr = float((self.encode_vec(xw) == w_addrs).mean())
        # 5. invent unused pair still on manifold (encode recovers)
        # pick (c,s) and invent without requiring a unique word
        inv = np.stack([self.invent(c, s) for c in range(self.n_cabinets) for s in range(self.n_slots)])
        inv_hit = float((self.encode_vec(inv) == np.arange(self.n_addr)).mean())
        # 6. shuffle catalog rows vs labels must destroy identity (sanity)
        perm = rng.permutation(self.n_addr)
        shuf_cat = self.catalog[perm]
        # encoding with shuffled catalog as if it were ours — compare to identity
        # (external check): nearest in shuf_cat != original addr ordering
        x2 = (self.catalog ** 2).sum(-1, keepdims=True)
        c2 = (shuf_cat ** 2).sum(-1)[None, :]
        dist = x2 + c2 - 2 * (self.catalog @ shuf_cat.T)
        shuf_pred = dist.argmin(-1)
        shuffle_breaks = float((shuf_pred == np.arange(self.n_addr)).mean()) < 0.3

        passes = (
            id_hit >= 0.99
            and noise_hit >= 0.95
            and factorized_agree >= 0.90
            and cov >= 1.0
            and wr >= 0.95
            and inv_hit >= 0.99
            and shuffle_breaks
        )
        return {
            "catalog_identity": id_hit,
            "noisy_compose_hit": noise_hit,
            "factorized_agree": factorized_agree,
            "lexicon_complete": cov,
            "word_roundtrip_addr": wr,
            "invent_on_manifold": inv_hit,
            "shuffle_breaks_identity": shuffle_breaks,
            "n_vocab": len(words),
            "n_addr": self.n_addr,
            "passes": passes,
        }
