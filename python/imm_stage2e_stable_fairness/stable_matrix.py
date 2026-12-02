"""Stable-Matrix K3 transition: full-rank σ, learned unitary-stable bank, aligned readout.

Replaces the Stage-2c K3 2D cyclic ring + (h, S) plane SlotDelta emission path.
Core inference params target Causal TF-85k ± 5%.
"""

from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn

from imm_nonmultiset_world.world import D_MU, D_SIGMA, MAX_LEN, N_SLOTS, PAD, VOCAB

R_OPS = 8
H_DIM = 16  # keeps encoder+stable core inside 85k ± 5%
S_INIT = 2.0
RECON_WEIGHT = 0.25
OTHER_STD = 0.02


def _init_matrix(param: torch.Tensor, std: float) -> None:
    if param.dim() >= 2:
        nn.init.normal_(param, mean=0.0, std=std)
    else:
        nn.init.zeros_(param)


class StableOperatorBank(nn.Module):
    """R basis operators A_r = diag(sigmoid(s_r)) @ matrix_exp(K_r - K_r^T)."""

    def __init__(self, d_sigma: int = D_SIGMA, n_ops: int = R_OPS) -> None:
        super().__init__()
        self.d_sigma = int(d_sigma)
        self.n_ops = int(n_ops)
        self.K = nn.Parameter(torch.zeros(self.n_ops, self.d_sigma, self.d_sigma))
        self.s = nn.Parameter(torch.full((self.n_ops, self.d_sigma), float(S_INIT)))
        _init_matrix(self.K, OTHER_STD)

    def generators(self) -> torch.Tensor:
        skew = self.K - self.K.transpose(-1, -2)
        return skew

    def operators(self) -> torch.Tensor:
        skew = self.generators()
        ortho = torch.matrix_exp(skew)
        damp = torch.sigmoid(self.s).unsqueeze(-1)  # (R, d, 1)
        return damp * ortho  # broadcast diag(sigmoid) · exp

    def spectral_report(self, mixed: torch.Tensor | None = None) -> dict:
        """Eigenvalue / spectral-norm diagnostics for A_r and optional A(h)."""
        with torch.no_grad():
            ops = self.operators()
            eigs = torch.linalg.eigvals(ops)
            mags = eigs.abs()
            # Spectral norms via largest singular value.
            svals = torch.linalg.svdvals(ops)
            report = {
                "mean_spectral_norm": float(svals[:, 0].mean().item()),
                "max_spectral_norm": float(svals[:, 0].max().item()),
                "mean_eig_mag": float(mags.mean().item()),
                "max_eig_mag": float(mags.max().item()),
                "frac_near_unitary": float((mags >= 0.95).float().mean().item()),
                "max_eig_mag_ops": float(mags.max().item()),
            }
            if mixed is not None:
                me = torch.linalg.eigvals(mixed).abs()
                ms = torch.linalg.svdvals(mixed)
                report["mixed_max_eig_mag"] = float(me.max().item())
                report["mixed_mean_eig_mag"] = float(me.mean().item())
                report["mixed_max_spectral_norm"] = float(ms[0].item())
            return report

    def assert_stable(self, mixed: torch.Tensor | None = None, tol: float = 1e-5) -> None:
        with torch.no_grad():
            ops = self.operators()
            mags = torch.linalg.eigvals(ops).abs()
            if float(mags.max()) > 1.0 + tol:
                raise RuntimeError(f"A_r unstable: max|λ|={float(mags.max())}")
            if mixed is not None:
                flat = mixed.reshape(-1, mixed.shape[-2], mixed.shape[-1])
                mm = torch.linalg.eigvals(flat).abs()
                if float(mm.max()) > 1.0 + tol:
                    raise RuntimeError(f"A(h) unstable: max|λ|={float(mm.max())}")


class AlignedReadoutHead(nn.Module):
    """nn.Linear(d_sigma, 16) with bias — train CE and eval hard-next/NLL share this."""

    def __init__(self, d_sigma: int = D_SIGMA, n_roles: int = N_SLOTS) -> None:
        super().__init__()
        self.proj = nn.Linear(int(d_sigma), int(n_roles), bias=True)
        _init_matrix(self.proj.weight, OTHER_STD)
        nn.init.zeros_(self.proj.bias)

    def forward(self, sigma_hat: torch.Tensor) -> torch.Tensor:
        return self.proj(sigma_hat)


class ReconHead(nn.Module):
    """Train-only position-conditioned clause reconstruction head: (μ, σ, pos) → vocab logits."""

    def __init__(
        self,
        in_dim: int = D_MU + D_SIGMA,
        pos_dim: int = 16,
        hidden: int = 64,
        n_vocab: int = VOCAB,
        max_len: int = MAX_LEN,
    ) -> None:
        super().__init__()
        self.max_len = int(max_len)
        self.pos = nn.Embedding(self.max_len, int(pos_dim))
        self.net = nn.Sequential(
            nn.Linear(int(in_dim) + int(pos_dim), int(hidden)),
            nn.GELU(),
            nn.Linear(int(hidden), int(n_vocab)),
        )
        for param in self.parameters():
            _init_matrix(param, OTHER_STD)

    def forward(self, features: torch.Tensor, length: int) -> torch.Tensor:
        """features: (B, D_MU + D_SIGMA) -> (B, length, VOCAB)."""
        bsz = features.shape[0]
        positions = torch.arange(int(length), device=features.device).clamp(max=self.max_len - 1)
        pos_emb = self.pos(positions).unsqueeze(0).expand(bsz, -1, -1)
        feat_exp = features.unsqueeze(1).expand(bsz, int(length), -1)
        return self.net(torch.cat([feat_exp, pos_emb], dim=-1))


class StableTransition(nn.Module):
    """Causal GRU belief + mixed stable step + aligned readout."""

    def __init__(self, d_sigma: int = D_SIGMA, h_dim: int = H_DIM, n_ops: int = R_OPS) -> None:
        super().__init__()
        self.d_sigma = int(d_sigma)
        self.h_dim = int(h_dim)
        self.bank = StableOperatorBank(d_sigma=self.d_sigma, n_ops=n_ops)
        self.gru = nn.GRUCell(2 * self.d_sigma, self.h_dim)
        self.w_alpha = nn.Linear(self.h_dim, n_ops, bias=True)
        self.readout = AlignedReadoutHead(d_sigma=self.d_sigma)
        _init_matrix(self.gru.weight_ih, OTHER_STD)
        _init_matrix(self.gru.weight_hh, OTHER_STD)
        nn.init.zeros_(self.gru.bias_ih)
        nn.init.zeros_(self.gru.bias_hh)
        _init_matrix(self.w_alpha.weight, OTHER_STD)
        nn.init.zeros_(self.w_alpha.bias)

    def operators(self) -> torch.Tensor:
        return self.bank.operators()

    def mix(self, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (A(h) [B,d,d], alpha [B,R])."""
        alpha = torch.softmax(self.w_alpha(h), dim=-1)
        ops = self.operators()  # (R,d,d)
        # A = Σ_r α_r A_r
        mixed = torch.einsum("br,rij->bij", alpha, ops)
        return mixed, alpha

    def step(
        self,
        sigma_t: torch.Tensor,
        h_prev: torch.Tensor,
        sigma_hat_t: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """One causal stable step.

        Returns sigma_hat_{t+1}, h_t, logits_{t+1}, alpha_t, A(h_t).
        """
        residual = sigma_t - sigma_hat_t
        inp = torch.cat([sigma_t, residual], dim=-1)
        h_t = self.gru(inp, h_prev)
        mixed, alpha = self.mix(h_t)
        # σ̂_{t+1} = A(h_t) σ_t
        sigma_hat_next = torch.bmm(mixed, sigma_t.unsqueeze(-1)).squeeze(-1)
        logits = self.readout(sigma_hat_next)
        return sigma_hat_next, h_t, logits, alpha, mixed

    def forward_episode(
        self,
        sigma: torch.Tensor,
        n_predict: int | None = None,
    ) -> dict[str, torch.Tensor]:
        """σ: (B, S, d). Predict next-role logits for steps 0..n_predict-1 (default S)."""
        batch, steps, dim = sigma.shape
        if dim != self.d_sigma:
            raise RuntimeError(f"sigma dim {dim} != {self.d_sigma}")
        if n_predict is None:
            n_predict = steps
        device = sigma.device
        h = torch.zeros(batch, self.h_dim, device=device, dtype=sigma.dtype)
        sigma_hat = torch.zeros(batch, self.d_sigma, device=device, dtype=sigma.dtype)
        logits_list = []
        alpha_list = []
        hat_list = []
        mixed_list = []
        for t in range(int(n_predict)):
            sigma_hat, h, logits, alpha, mixed = self.step(sigma[:, t, :], h, sigma_hat)
            logits_list.append(logits)
            alpha_list.append(alpha)
            hat_list.append(sigma_hat)
            mixed_list.append(mixed)
        return {
            "logits": torch.stack(logits_list, dim=1),  # (B, n_predict, 16)
            "alphas": torch.stack(alpha_list, dim=1),  # (B, n_predict, R)
            "sigma_hat": torch.stack(hat_list, dim=1),  # (B, n_predict, d)
            "mixed": torch.stack(mixed_list, dim=1),  # (B, n_predict, d, d)
        }

    def entropy_alphas(self, alphas: torch.Tensor) -> torch.Tensor:
        """Mean entropy H(α_t) over batch. alphas: (..., R)."""
        p = alphas.clamp_min(1e-12)
        return -(p * p.log()).sum(dim=-1)


def core_inference_params(encoder: nn.Module, transition: StableTransition) -> int:
    """Core inference = encoder + stable transition (excludes train-only recon)."""
    n = sum(p.numel() for p in encoder.parameters())
    n += sum(p.numel() for p in transition.parameters())
    return int(n)


def recon_param_count(recon: ReconHead | None) -> int:
    if recon is None:
        return 0
    return int(sum(p.numel() for p in recon.parameters()))


def active_grad_param_count(modules: list[nn.Module]) -> int:
    """Count parameters with strictly nonzero grad norm after a backward pass."""
    active = 0
    seen: set[int] = set()
    for mod in modules:
        if mod is None:
            continue
        for param in mod.parameters():
            pid = id(param)
            if pid in seen:
                continue
            seen.add(pid)
            if param.grad is not None and float(param.grad.detach().norm().item()) > 0.0:
                active += int(param.numel())
    return int(active)


def clause_recon_loss(
    recon: ReconHead,
    mu: torch.Tensor,
    sigma_feat: torch.Tensor,
    tokens: torch.Tensor,
    *,
    mask_subject: torch.Tensor | None = None,
) -> torch.Tensor:
    """Position-conditioned token-level CE from (μ, σ, pos) to clause tokens.

    tokens: (B, L). Optional mask_subject True marks positions to ignore
    (used for next-clause non-subject/syntax reconstruction).
    """
    bsz, length = tokens.shape
    feats = torch.cat([mu, sigma_feat], dim=-1)
    logits = recon(feats, length)  # (B, L, V)
    logits_flat = logits.reshape(bsz * length, -1)
    targets = tokens.clone()
    if mask_subject is not None:
        targets = targets.masked_fill(mask_subject, PAD)
    flat_targets = targets.reshape(-1)
    if bool(flat_targets.eq(PAD).all()):
        return feats.sum() * 0.0
    return nn.functional.cross_entropy(logits_flat, flat_targets, reduction="mean", ignore_index=PAD)


def mixing_entropy_by_step(alphas: torch.Tensor) -> list[float]:
    """alphas (B, T, R) → mean H(α) per step."""
    p = alphas.clamp_min(1e-12)
    h = -(p * p.log()).sum(dim=-1)  # (B,T)
    return [float(h[:, t].mean().item()) for t in range(h.shape[1])]


def spectral_autopsy(transition: StableTransition, mixed_sample: torch.Tensor | None = None) -> dict:
    report = transition.bank.spectral_report(mixed=None)
    if mixed_sample is not None:
        with torch.no_grad():
            if mixed_sample.dim() >= 3:
                flat = mixed_sample.reshape(-1, mixed_sample.shape[-2], mixed_sample.shape[-1])
                mags = torch.linalg.eigvals(flat).abs()
                svals = torch.linalg.svdvals(flat)
                report["mixed_max_eig_mag"] = float(mags.max().item())
                report["mixed_mean_eig_mag"] = float(mags.mean().item())
                report["mixed_max_spectral_norm"] = float(svals[:, 0].max().item())
                report["mixed_mean_spectral_norm"] = float(svals[:, 0].mean().item())
            else:
                extra = transition.bank.spectral_report(mixed=mixed_sample)
                report.update({k: v for k, v in extra.items() if k.startswith("mixed_")})
    return report
