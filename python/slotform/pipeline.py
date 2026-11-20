"""Train / save / load / generate with Slotform."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from slotform.lattice import SharedSlotLattice
from slotform.model import StructuralSlotLM, cosine_logits
from train import make_synthetic_world, set_seed


class SlotformSystem:
    """
    Usable end-to-end system:
      lattice (extensible μ,σ) + structural LM (jump + Δslot) + compose decode.
    """

    def __init__(
        self,
        n_clusters: int = 8,
        n_slots: int = 5,
        feature_dim: int = 32,
        embed_dim: int = 64,
        hidden_dim: int = 128,
        max_len: int = 32,
        lattice_kind: str = "true",
        device: str | torch.device | None = None,
    ):
        self.n_slots = n_slots
        self.feature_dim = feature_dim
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.lattice = SharedSlotLattice(n_clusters, n_slots, kind=lattice_kind)
        self.model = StructuralSlotLM(
            n_clusters, n_slots, feature_dim, embed_dim, hidden_dim, max_len
        ).to(self.device)
        self.meta: dict[str, Any] = {
            "n_clusters": n_clusters,
            "n_slots": n_slots,
            "feature_dim": feature_dim,
            "embed_dim": embed_dim,
            "hidden_dim": hidden_dim,
            "max_len": max_len,
            "lattice_kind": lattice_kind,
        }

    def _tables(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        assert self.lattice.token_emb is not None
        emb = torch.tensor(self.lattice.token_emb, device=self.device, dtype=torch.float32)
        c = torch.tensor(self.lattice.token_c, device=self.device, dtype=torch.long)
        s = torch.tensor(self.lattice.token_s, device=self.device, dtype=torch.long)
        return emb, c, s

    def fit_lattice_from_world(self, world: dict) -> None:
        feats = world["features"].astype(np.float32)
        clusters = np.array([t["true_cluster"] for t in world["tokens"]], dtype=np.int64)
        slots = np.array([t["true_slot"] for t in world["tokens"]], dtype=np.int64)
        self.lattice.fit_from_labeled_features(feats, clusters, slots)
        self.meta["n_clusters"] = self.lattice.n_clusters
        self.meta["feature_dim"] = self.lattice.feature_dim

    def fit_lattice_unsupervised(self, features: np.ndarray, seed: int = 0) -> None:
        self.lattice.fit_unsupervised(features, seed=seed)
        if self.lattice.n_clusters != self.model.n_clusters:
            self.model.expand_cluster_head(self.lattice.n_clusters)
        self.meta["n_clusters"] = self.lattice.n_clusters

    def train_lm(
        self,
        sequences: torch.Tensor,
        epochs: int = 8,
        batch_size: int = 64,
        lr: float = 2e-3,
        holdout: set[int] | None = None,
    ) -> dict[str, float]:
        """
        Train structural LM. If holdout is set, emb/InfoNCE are masked on those
        targets; jump+Δ still train (compositional rule).
        """
        if self.lattice.token_emb is None:
            raise RuntimeError("fit lattice before train_lm")
        holdout = holdout or set()
        hold_t = torch.tensor(sorted(holdout), device=self.device, dtype=torch.long)
        emb_table, c_table, s_table = self._tables()
        train_ids = [i for i in range(self.lattice.n_tokens) if i not in holdout]
        train_bank = emb_table[torch.tensor(train_ids, device=self.device)]
        tid_to_bank = {tid: i for i, tid in enumerate(train_ids)}
        opt = torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=1e-4)
        loader = DataLoader(TensorDataset(sequences), batch_size=batch_size, shuffle=True)
        self.model.train()
        last_loss = 0.0
        for _ in range(epochs):
            for (batch,) in loader:
                batch = batch.to(self.device)
                inp, tgt = batch[:, :-1], batch[:, 1:]
                ctx = emb_table[inp]
                c_prev, s_prev = c_table[inp], s_table[inp]
                jump_log, c_log, d_log, e_hat = self.model(ctx, s_prev)
                c_gold, s_gold = c_table[tgt], s_table[tgt]
                jump_gold = (c_gold != c_prev).long()
                delta_gold = (s_gold - s_prev) % self.n_slots
                b, t, _ = e_hat.shape
                flat_tgt = tgt.reshape(-1)
                allowed = ~torch.isin(flat_tgt, hold_t) if len(holdout) else torch.ones_like(
                    flat_tgt, dtype=torch.bool
                )
                loss = F.cross_entropy(jump_log.reshape(b * t, -1), jump_gold.reshape(-1))
                loss = loss + F.cross_entropy(d_log.reshape(b * t, -1), delta_gold.reshape(-1))
                jump_flat = jump_gold.reshape(-1) == 1
                if int(jump_flat.sum().item()) > 0:
                    # cluster head may be smaller than lattice after spawn — clamp
                    n_out = c_log.size(-1)
                    cg = c_gold.reshape(-1)[jump_flat].clamp(max=n_out - 1)
                    loss = loss + F.cross_entropy(c_log.reshape(b * t, -1)[jump_flat], cg)
                if int(allowed.sum().item()) > 0:
                    loss = loss + F.mse_loss(
                        e_hat.reshape(b * t, -1)[allowed],
                        emb_table[tgt].reshape(b * t, -1)[allowed],
                    )
                    logits = cosine_logits(e_hat.reshape(b * t, -1)[allowed], train_bank)
                    pos = torch.tensor(
                        [tid_to_bank[int(x)] for x in flat_tgt[allowed].cpu().tolist()],
                        device=self.device,
                        dtype=torch.long,
                    )
                    loss = loss + 0.5 * F.cross_entropy(logits, pos)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                opt.step()
                last_loss = float(loss.item())
        return {"loss": last_loss}

    @torch.no_grad()
    def generate_next(self, context_ids: list[int] | torch.Tensor) -> dict[str, Any]:
        """Predict next token via jump/Δ → compose → NN over lattice."""
        if self.lattice.token_emb is None:
            raise RuntimeError("lattice not fitted")
        if isinstance(context_ids, list):
            ctx_ids = torch.tensor([context_ids], device=self.device, dtype=torch.long)
        else:
            ctx_ids = context_ids.to(self.device)
            if ctx_ids.dim() == 1:
                ctx_ids = ctx_ids.unsqueeze(0)
        emb_table, c_table, s_table = self._tables()
        self.model.eval()
        # Grow cluster head if lattice grew
        if self.lattice.n_clusters > self.model.n_clusters:
            self.model.expand_cluster_head(self.lattice.n_clusters)
            self.model.to(self.device)
        jump_log, c_log, d_log, _ = self.model(emb_table[ctx_ids], s_table[ctx_ids])
        jump = jump_log[:, -1].argmax(-1) == 1
        c_prev = c_table[ctx_ids[:, -1]]
        c_hat = torch.where(jump, c_log[:, -1].argmax(-1), c_prev)
        # Clamp if head larger than lattice somehow
        c_hat = c_hat.clamp(max=self.lattice.n_clusters - 1)
        delta = d_log[:, -1].argmax(-1)
        s_hat = (s_table[ctx_ids[:, -1]] + delta) % self.n_slots
        composed = self.lattice.compose(
            c_hat.cpu().numpy(), s_hat.cpu().numpy()
        )
        pred = torch.tensor(composed, device=self.device, dtype=torch.float32)
        # NN only among current lattice tokens
        nn_id = int(cosine_logits(pred, emb_table, temp=1.0).argmax(-1)[0].item())
        return {
            "token_id": nn_id,
            "cluster": int(c_hat[0].item()),
            "slot": int(s_hat[0].item()),
            "delta": int(delta[0].item()),
            "jumped": bool(jump[0].item()),
            "embedding": composed[0].tolist(),
        }

    def generate(self, start_ids: list[int], steps: int = 8) -> list[int]:
        ids = list(start_ids)
        for _ in range(steps):
            out = self.generate_next(ids)
            ids.append(out["token_id"])
        return ids

    def spawn_cluster(self, center: np.ndarray | None = None, seed: int = 0) -> int:
        """Create a new cluster centroid; reuse shared slots. Extends embedding store."""
        rng = np.random.default_rng(seed)
        if center is None:
            assert self.lattice.feature_dim is not None
            center = rng.normal(0, 1, size=(self.lattice.feature_dim,)).astype(np.float32)
        new_id = self.lattice.spawn_cluster(center)
        self.model.expand_cluster_head(self.lattice.n_clusters)
        self.model.to(self.device)
        self.meta["n_clusters"] = self.lattice.n_clusters
        return new_id

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "meta": self.meta,
            "lattice": self.lattice.state_dict(),
            "model": self.model.state_dict(),
        }
        torch.save(payload, path)

    @classmethod
    def load(cls, path: str | Path, device: str | None = None) -> "SlotformSystem":
        payload = torch.load(path, map_location="cpu", weights_only=False)
        meta = payload["meta"]
        sys = cls(
            n_clusters=meta["n_clusters"],
            n_slots=meta["n_slots"],
            feature_dim=meta["feature_dim"],
            embed_dim=meta["embed_dim"],
            hidden_dim=meta["hidden_dim"],
            max_len=meta["max_len"],
            lattice_kind=meta.get("lattice_kind", "true"),
            device=device,
        )
        sys.lattice.load_state_dict(payload["lattice"])
        # cluster head may match grown lattice
        if sys.lattice.n_clusters != sys.model.n_clusters:
            sys.model.expand_cluster_head(sys.lattice.n_clusters)
        sys.model.load_state_dict(payload["model"])
        sys.model.to(sys.device)
        sys.meta = meta
        return sys

    def export_demo_json(self, path: str | Path, world: dict | None = None) -> None:
        """Write a small artifact for the web demo."""
        assert self.lattice.token_emb is not None
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tokens = []
        for tid in range(self.lattice.n_tokens):
            tokens.append(
                {
                    "token_id": tid,
                    "cluster": int(self.lattice.token_c[tid]),
                    "slot": int(self.lattice.token_s[tid]),
                    "embedding": self.lattice.token_emb[tid].tolist(),
                }
            )
        demo = {
            "title": "Slotform usable system",
            "meta": self.meta,
            "tokens": tokens,
            "n_clusters": self.lattice.n_clusters,
            "n_slots": self.n_slots,
        }
        if world is not None:
            demo["world_n_tokens"] = world["n_tokens"]
        path.write_text(json.dumps(demo, indent=2))


def make_rotate_sequences(
    n_clusters: int, n_slots: int, n_seq: int, seq_len: int, seed: int
) -> torch.Tensor:
    rng = np.random.default_rng(seed)
    seqs = np.zeros((n_seq, seq_len), dtype=np.int64)
    for i in range(n_seq):
        c = int(rng.integers(0, n_clusters))
        s = int(rng.integers(0, n_slots))
        for t in range(seq_len):
            seqs[i, t] = c * n_slots + s
            r = rng.random()
            if r < 0.80:
                s = (s + 1) % n_slots
            elif r < 0.92:
                c = int(rng.integers(0, n_clusters))
                s = (s + 1) % n_slots
            else:
                c = int(rng.integers(0, n_clusters))
                s = int(rng.integers(0, n_slots))
    return torch.tensor(seqs)


def train_default_artifact(
    out_path: str | Path = "artifacts/slotform_model.pt",
    demo_json: str | Path = "public/data/slotform_usable.json",
    seed: int = 0,
    scale: str = "S",
) -> SlotformSystem:
    set_seed(seed)
    if scale == "S":
        n_clusters, n_slots, feat, ed, hd = 8, 5, 32, 64, 128
        n_seq, seq_len, epochs = 3072, 16, 8
    else:
        n_clusters, n_slots, feat, ed, hd = 24, 5, 64, 96, 192
        n_seq, seq_len, epochs = 4096, 20, 10
    world = make_synthetic_world(n_clusters, n_slots, feat, seed=seed)
    sys = SlotformSystem(
        n_clusters=n_clusters,
        n_slots=n_slots,
        feature_dim=feat,
        embed_dim=ed,
        hidden_dim=hd,
        max_len=seq_len,
        lattice_kind="true",
    )
    sys.fit_lattice_from_world(world)
    seqs = make_rotate_sequences(n_clusters, n_slots, n_seq, seq_len, seed + 101)
    stats = sys.train_lm(seqs, epochs=epochs)
    sys.save(out_path)
    sys.export_demo_json(demo_json, world)
    print(f"trained loss={stats['loss']:.4f} saved={out_path}")
    # smoke: generate from token 0
    gen = sys.generate([0], steps=5)
    print(f"sample generate from [0]: {gen}")
    return sys
