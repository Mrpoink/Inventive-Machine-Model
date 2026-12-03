"""Stage 8b matched neural backbones (T=6 trained, position-free T=36/T=160 extrapolation)."""

from __future__ import annotations

import math
import os
import time
from typing import Any

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
torch.set_num_threads(1)

from imm_latent_physics_world.world import (  # noqa: E402
    ENT_ID_START,
    N_STATES,
    PAD,
    UNK_ENT,
)
from imm_stage4a_rls.model import (  # noqa: E402
    D_MODEL,
    EMB_STD,
    N_HEAD,
    OTHER_STD,
    AffineStableRLSModel,
    Trunk,
    assert_param_band,
    get_device,
    seed_torch,
    train_rls_model,
)
from imm_stage4d_sequential_rivals.model import (  # noqa: E402
    D_HEAD,
    FF_DN,
    FF_TRUNK,
    FF_TTT,
    GatedDeltaNetBlock,
    TTTLinearBlock,
)


def _init_posfree_seq_model(module: nn.Module) -> None:
    """Initialize position-free sequence models cleanly while preserving LayerNorm and TTT scales."""
    for name, param in module.named_parameters():
        if "ttt_ln_w" in name or ("ln" in name and name.endswith("weight")):
            nn.init.ones_(param)
        elif "ttt_ln_b" in name or "b_0" in name or ("ln" in name and name.endswith("bias")):
            nn.init.zeros_(param)
        elif "W_0" in name:
            nn.init.normal_(param, mean=0.0, std=1.0 / math.sqrt(float(D_HEAD)))
        elif name.startswith("emb."):
            nn.init.normal_(param, mean=0.0, std=EMB_STD)
        elif param.dim() >= 2:
            nn.init.normal_(param, mean=0.0, std=OTHER_STD)
        else:
            nn.init.zeros_(param)


def _encode_clauses_posfree(emb: nn.Embedding, trunk: Trunk, seq: torch.Tensor) -> torch.Tensor:
    """Encode arbitrary-length clause sequences [B, K, L] without any fixed cpos embedding."""
    b, k, l = seq.shape
    hidden = emb(seq).view(b * k, l, D_MODEL)
    pad_mask = (seq == PAD).view(b * k, l)
    return trunk(hidden, pad_mask).view(b, k, D_MODEL)


class PosFreeGatedDeltaNetModel(nn.Module):
    """8b-GatedDeltaNet: position-free Trunk(ff=128) + 2 causal multi-head Gated DeltaNet blocks."""

    def __init__(self, vocab_size: int, ff_trunk: int = FF_TRUNK, ff_dn: int = FF_DN) -> None:
        super().__init__()
        self.emb = nn.Embedding(int(vocab_size), D_MODEL, padding_idx=PAD)
        self.trunk = Trunk(ff=ff_trunk)
        self.blocks = nn.ModuleList([GatedDeltaNetBlock(ff=ff_dn), GatedDeltaNetBlock(ff=ff_dn)])
        self.readout = nn.Linear(D_MODEL, N_STATES, bias=True)
        _init_posfree_seq_model(self)

    def param_breakdown(self) -> dict[str, int]:
        total = sum(int(p.numel()) for p in self.parameters())
        emb = int(self.emb.weight.numel())
        return {"total": total, "emb": emb, "non_emb": total - emb}

    def forward_clauses(self, seq: torch.Tensor) -> torch.Tensor:
        h = _encode_clauses_posfree(self.emb, self.trunk, seq)
        for blk in self.blocks:
            h = blk(h)
        return self.readout(h)


class PosFreeTTTLinearModel(nn.Module):
    """8b-TTT-Linear: position-free Trunk(ff=128) + 2 causal multi-head TTT-Linear blocks."""

    def __init__(self, vocab_size: int, ff_trunk: int = FF_TRUNK, ff_ttt: int = FF_TTT) -> None:
        super().__init__()
        self.emb = nn.Embedding(int(vocab_size), D_MODEL, padding_idx=PAD)
        self.trunk = Trunk(ff=ff_trunk)
        self.blocks = nn.ModuleList([TTTLinearBlock(ff=ff_ttt), TTTLinearBlock(ff=ff_ttt)])
        self.readout = nn.Linear(D_MODEL, N_STATES, bias=True)
        _init_posfree_seq_model(self)

    def param_breakdown(self) -> dict[str, int]:
        total = sum(int(p.numel()) for p in self.parameters())
        emb = int(self.emb.weight.numel())
        return {"total": total, "emb": emb, "non_emb": total - emb}

    def forward_clauses(self, seq: torch.Tensor) -> torch.Tensor:
        h = _encode_clauses_posfree(self.emb, self.trunk, seq)
        for blk in self.blocks:
            h = blk(h)
        return self.readout(h)

    @torch.no_grad()
    def fast_weight_delta_step5(self, seq: torch.Tensor) -> list[float]:
        """Returns mean ||W_5 - W_0||_F per block during eval() under torch.no_grad()."""
        h = _encode_clauses_posfree(self.emb, self.trunk, seq)
        deltas = []
        for blk in self.blocks:
            h, d = blk(h, return_step5_delta=True)
            deltas.append(float(d))
        return deltas


def train_seq_t6(
    model: PosFreeGatedDeltaNetModel | PosFreeTTTLinearModel,
    label: str,
    p1_tok_gpu: torch.Tensor,
    p2_tok_gpu: torch.Tensor,
    p1_tgt_gpu: torch.Tensor,
    p2_tgt_gpu: torch.Tensor,
    seed: int,
    seed_offset: int,
    epochs: int = 80,
    batch_size: int = 64,
    lr: float = 0.003,
    lr_min: float = 0.0003,
    weight_decay: float = 0.001,
    mask_prob: float = 0.5,
) -> dict[str, float]:
    """Train sequential rival strictly on T=6 Seen trajectories (4800 x 6)."""
    dev = get_device()
    model = model.to(dev)
    assert_param_band(model.param_breakdown(), label)

    seq_all = torch.cat([p1_tok_gpu, p2_tok_gpu], dim=0)  # [2N, 6, L]
    tgt_all = torch.cat([p1_tgt_gpu, p2_tgt_gpu], dim=0)  # [2N, 6]
    n = seq_all.shape[0]

    opt = torch.optim.AdamW(model.parameters(), lr=float(lr), weight_decay=float(weight_decay))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=int(epochs), eta_min=float(lr_min))
    gen = torch.Generator(device="cpu").manual_seed(int(seed) + int(seed_offset))

    t0 = time.perf_counter()
    loss_first = 0.0
    loss_last = 0.0
    model.train()
    for ep in range(int(epochs)):
        perm = torch.randperm(n, generator=gen).to(dev)
        ep_loss = 0.0
        nb = 0
        for s0 in range(0, n, int(batch_size)):
            idx = perm[s0 : s0 + int(batch_size)]
            xb = seq_all[idx].clone()
            yb = tgt_all[idx]
            mask_ep = torch.rand((xb.shape[0], 1, 1), generator=gen).to(dev) < float(mask_prob)
            xb = torch.where(mask_ep & (xb >= ENT_ID_START), torch.full_like(xb, UNK_ENT), xb)
            opt.zero_grad(set_to_none=True)
            logits = model.forward_clauses(xb)
            loss = F.cross_entropy(logits.reshape(-1, N_STATES), yb.reshape(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            ep_loss += float(loss.item())
            nb += 1
        sched.step()
        if ep == 0:
            loss_first = ep_loss / max(nb, 1)
        loss_last = ep_loss / max(nb, 1)

    return {
        "loss_first": float(loss_first),
        "loss_last": float(loss_last),
        "wall_clock_s": float(time.perf_counter() - t0),
    }


__all__ = [
    "AffineStableRLSModel",
    "PosFreeGatedDeltaNetModel",
    "PosFreeTTTLinearModel",
    "assert_param_band",
    "train_rls_model",
    "train_seq_t6",
]
