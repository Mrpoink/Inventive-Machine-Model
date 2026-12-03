"""Stage 8a Models: CausalTF-RoPE, Mamba2-SSD, DeltaProduct, IMM-PureStable, IMM-HybridKV."""

from __future__ import annotations

import math
import os
from typing import Any, Literal

import torch
from torch import nn
import torch.nn.functional as F

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
torch.set_num_threads(1)

from imm_stage8a_mq_niah.world import N_VALS, PAD, VOCAB_SIZE  # noqa: E402

ModelName = Literal[
    "8a-CausalTF-RoPE",
    "8a-Mamba2-SSD",
    "8a-DeltaProduct",
    "8a-IMM-PureStable",
    "8a-IMM-HybridKV",
]

MODEL_NAMES: tuple[ModelName, ...] = (
    "8a-CausalTF-RoPE",
    "8a-Mamba2-SSD",
    "8a-DeltaProduct",
    "8a-IMM-PureStable",
    "8a-IMM-HybridKV",
)

D_MODEL = 64
N_HEAD = 4
D_HEAD = D_MODEL // N_HEAD  # 16
S_INIT = 2.0
EMB_STD = 0.2
OTHER_STD = 0.02

NON_EMB_LO = 95000
NON_EMB_HI = 105000
NON_EMB_TARGET = 100000

_DEVICE = torch.device("cpu")
_DEVICE_NAME = "cpu"


def configure_cuda_determinism() -> None:
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    if not torch.cuda.is_available():
        return
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    try:
        torch.use_deterministic_algorithms(True, warn_only=True)
    except TypeError:
        torch.use_deterministic_algorithms(True)


def set_device(device: str | torch.device = "cuda:0") -> torch.device:
    global _DEVICE, _DEVICE_NAME
    dev = torch.device(str(device))
    if dev.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(f"CUDA unavailable for {dev}")
        configure_cuda_determinism()
        torch.cuda.set_device(dev)
        _DEVICE_NAME = str(torch.cuda.get_device_name(dev))
    else:
        _DEVICE_NAME = "cpu"
    _DEVICE = dev
    return _DEVICE


def get_device() -> torch.device:
    return _DEVICE


def device_report() -> dict[str, Any]:
    rep: dict[str, Any] = {
        "device": str(_DEVICE),
        "gpu_name": str(_DEVICE_NAME),
        "torch": torch.__version__,
        "cuda_version": str(torch.version.cuda) if torch.version.cuda else None,
        "cuda_available": bool(torch.cuda.is_available()),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        "threads": int(torch.get_num_threads()),
    }
    if _DEVICE.type == "cuda" and torch.cuda.is_available():
        rep["cuda_device_index"] = int(_DEVICE.index or 0)
        rep["gpu_name"] = str(torch.cuda.get_device_name(_DEVICE))
    return rep


def seed_torch(seed: int) -> None:
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))


def assert_param_band(breakdown: dict[str, int], label: str) -> None:
    ne = int(breakdown["non_emb"])
    if not (NON_EMB_LO <= ne <= NON_EMB_HI):
        raise AssertionError(
            f"{label} non_emb={ne} outside [{NON_EMB_LO}, {NON_EMB_HI}] (target {NON_EMB_TARGET})"
        )


def _init_model_weights(module: nn.Module) -> None:
    model_name = getattr(module, "model_name", "")
    for name, param in module.named_parameters():
        if name.endswith(".s") or name == "s":
            continue
        if "ln" in name and name.endswith("weight"):
            nn.init.ones_(param)
        elif "ln" in name and name.endswith("bias"):
            nn.init.zeros_(param)
        elif name.startswith("emb."):
            nn.init.normal_(param, mean=0.0, std=EMB_STD)
        elif ".K" in name:
            nn.init.normal_(param, mean=0.0, std=OTHER_STD)
        elif param.dim() >= 2:
            nn.init.xavier_uniform_(param)
        else:
            nn.init.zeros_(param)
        if ("w_a.bias" in name or "w_alpha.bias" in name) and (
            "Mamba2" in model_name or "DeltaProduct" in model_name
        ):
            param.data.fill_(2.5)
        if "kv_gate_bias_init" in name or name.endswith("w_g.2.bias"):
            param.data.fill_(-2.0)


# ---------------------------------------------------------------------------
# 1. 8a-CausalTF-RoPE
# ---------------------------------------------------------------------------
def _rope_cos_sin(t_len: int, d_head: int, device: torch.device, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
    half = d_head // 2
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, half, device=device, dtype=torch.float32) / float(half)))
    pos = torch.arange(t_len, device=device, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)
    cos = torch.cos(freqs).to(dtype=dtype).unsqueeze(0).unsqueeze(0)
    sin = torch.sin(freqs).to(dtype=dtype).unsqueeze(0).unsqueeze(0)
    return cos, sin


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    x_e = x[..., 0::2]
    x_o = x[..., 1::2]
    out_e = x_e * cos - x_o * sin
    out_o = x_e * sin + x_o * cos
    return torch.stack([out_e, out_o], dim=-1).flatten(-2)


class CausalTFRoPEBlock(nn.Module):
    """Causal multi-head Transformer block with RoPE + SwiGLU FFN."""

    def __init__(self, ff: int = 171) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(D_MODEL)
        self.wq = nn.Linear(D_MODEL, D_MODEL, bias=False)
        self.wk = nn.Linear(D_MODEL, D_MODEL, bias=False)
        self.wv = nn.Linear(D_MODEL, D_MODEL, bias=False)
        self.wo = nn.Linear(D_MODEL, D_MODEL, bias=False)
        self.ln2 = nn.LayerNorm(D_MODEL)
        self.w1 = nn.Linear(D_MODEL, int(ff), bias=False)
        self.w3 = nn.Linear(D_MODEL, int(ff), bias=False)
        self.w2 = nn.Linear(int(ff), D_MODEL, bias=False)

    def forward(
        self, hidden: torch.Tensor, causal_mask: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
    ) -> torch.Tensor:
        b, t_len, _ = hidden.shape
        x = self.ln1(hidden)
        q = _apply_rope(self.wq(x).view(b, t_len, N_HEAD, D_HEAD).transpose(1, 2), cos, sin)
        k = _apply_rope(self.wk(x).view(b, t_len, N_HEAD, D_HEAD).transpose(1, 2), cos, sin)
        v = self.wv(x).view(b, t_len, N_HEAD, D_HEAD).transpose(1, 2)

        attn = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(float(D_HEAD))
        attn = attn.masked_fill(causal_mask, -1e9)
        w = torch.softmax(attn, dim=-1)
        out = torch.matmul(w, v).transpose(1, 2).contiguous().view(b, t_len, D_MODEL)
        hidden = hidden + self.wo(out)
        y = self.ln2(hidden)
        hidden = hidden + self.w2(F.silu(self.w1(y)) * self.w3(y))
        return hidden


# ---------------------------------------------------------------------------
# 2. 8a-Mamba2-SSD
# ---------------------------------------------------------------------------
class Mamba2SSDBlock(nn.Module):
    """Selective scalar-identity diagonal SSM + causal Conv1d(k=4) + gated proj + FFN."""

    def __init__(self, d_state: int = 16, ff: int = 217, chunk: int = 16) -> None:
        super().__init__()
        self.d_state = int(d_state)
        self.chunk = int(chunk)
        self.ln1 = nn.LayerNorm(D_MODEL)
        self.w_x = nn.Linear(D_MODEL, D_MODEL, bias=False)
        self.w_z = nn.Linear(D_MODEL, D_MODEL, bias=False)
        self.conv = nn.Conv1d(D_MODEL, D_MODEL, kernel_size=4, groups=D_MODEL, bias=True)
        self.w_B = nn.Linear(D_MODEL, N_HEAD * self.d_state, bias=False)
        self.w_C = nn.Linear(D_MODEL, N_HEAD * self.d_state, bias=False)
        self.w_a = nn.Linear(D_MODEL, N_HEAD, bias=True)
        self.D_skip = nn.Parameter(torch.zeros(N_HEAD, D_HEAD))
        self.ln_out = nn.LayerNorm(D_MODEL)
        self.wo = nn.Linear(D_MODEL, D_MODEL, bias=False)
        self.ln2 = nn.LayerNorm(D_MODEL)
        self.ff1 = nn.Linear(D_MODEL, int(ff), bias=False)
        self.ff2 = nn.Linear(int(ff), D_MODEL, bias=False)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        b, t_len, _ = hidden.shape
        u = self.ln1(hidden)
        z = self.w_z(u)
        x_in = self.w_x(u).transpose(1, 2)
        x_conv = F.silu(self.conv(F.pad(x_in, (3, 0))).transpose(1, 2))

        x_h = x_conv.view(b, t_len, N_HEAD, D_HEAD)
        b_proj = self.w_B(x_conv).view(b, t_len, N_HEAD, self.d_state)
        c_proj = self.w_C(x_conv).view(b, t_len, N_HEAD, self.d_state)
        a_gate = torch.sigmoid(self.w_a(x_conv)).clamp_min(1e-6)

        chunk = self.chunk
        pad = (chunk - (t_len % chunk)) % chunk
        x_p, B_p, C_p, a_p = x_h, b_proj, c_proj, a_gate
        if pad > 0:
            x_p = F.pad(x_p, (0, 0, 0, 0, 0, pad))
            B_p = F.pad(B_p, (0, 0, 0, 0, 0, pad))
            C_p = F.pad(C_p, (0, 0, 0, 0, 0, pad))
            a_p = F.pad(a_p, (0, 0, 0, pad), value=1.0)
        nc = x_p.shape[1] // chunk
        bh = b * N_HEAD

        xc = x_p.permute(0, 2, 1, 3).reshape(bh, nc, chunk, D_HEAD)
        Bc = B_p.permute(0, 2, 1, 3).reshape(bh, nc, chunk, self.d_state)
        Cc = C_p.permute(0, 2, 1, 3).reshape(bh, nc, chunk, self.d_state)
        ac = a_p.permute(0, 2, 1).reshape(bh, nc, chunk)

        cs = torch.cumsum(torch.log(ac), dim=-1)
        tril = torch.tril(torch.ones(chunk, chunk, device=hidden.device, dtype=torch.bool))
        L = torch.exp((cs.unsqueeze(-1) - cs.unsqueeze(-2)).masked_fill(~tril, -1e9)) * tril.to(hidden.dtype)
        y_intra = torch.matmul(torch.matmul(Cc, Bc.transpose(-1, -2)) * L, xc)

        x_scaled = xc * torch.exp(cs[:, :, -1:] - cs).unsqueeze(-1)
        chunk_B_x = torch.matmul(x_scaled.transpose(-1, -2), Bc)
        chunk_decay = torch.exp(cs[:, :, -1])

        state = torch.zeros(bh, D_HEAD, self.d_state, device=hidden.device, dtype=hidden.dtype)
        states = []
        cd_u = chunk_decay.unbind(1)
        cbx_u = chunk_B_x.unbind(1)
        for c_idx in range(nc):
            states.append(state)
            state = cd_u[c_idx].unsqueeze(-1).unsqueeze(-1) * state + cbx_u[c_idx]
        prev_states = torch.stack(states, dim=1)
        y_inter = torch.matmul(Cc, prev_states.transpose(-1, -2)) * torch.exp(cs).unsqueeze(-1)

        inv_sqrt_ds = 1.0 / math.sqrt(float(self.d_state))
        y_h = (y_intra + y_inter).reshape(b, N_HEAD, nc * chunk, D_HEAD).permute(0, 2, 1, 3)[:, :t_len] * inv_sqrt_ds
        y_h = y_h + x_h * self.D_skip.unsqueeze(0).unsqueeze(0)
        y_seq = self.ln_out(y_h.reshape(b, t_len, D_MODEL)) * F.silu(z)
        hidden = hidden + self.wo(y_seq)
        hidden = hidden + self.ff2(F.gelu(self.ff1(self.ln2(hidden))))
        return hidden


# ---------------------------------------------------------------------------
# 3. 8a-DeltaProduct
# ---------------------------------------------------------------------------
class DeltaProductBlock(nn.Module):
    """Multi-head n_h=2 Householder reflection recurrence (beta in (0, 2), ||k||_2=1)."""

    def __init__(self, n_h: int = 2, ff: int = 184, chunk: int = 8) -> None:
        super().__init__()
        self.n_h = int(n_h)
        self.chunk = int(chunk)
        self.ln1 = nn.LayerNorm(D_MODEL)
        self.wq = nn.Linear(D_MODEL, D_MODEL, bias=False)
        self.wk = nn.Linear(D_MODEL, self.n_h * D_MODEL, bias=False)
        self.wv = nn.Linear(D_MODEL, self.n_h * D_MODEL, bias=False)
        self.w_alpha = nn.Linear(D_MODEL, N_HEAD, bias=True)
        self.w_beta = nn.Linear(D_MODEL, self.n_h * N_HEAD, bias=True)
        self.ln_out = nn.LayerNorm(D_MODEL)
        self.wo = nn.Linear(D_MODEL, D_MODEL, bias=False)
        self.ln2 = nn.LayerNorm(D_MODEL)
        self.ff1 = nn.Linear(D_MODEL, int(ff), bias=False)
        self.ff2 = nn.Linear(int(ff), D_MODEL, bias=False)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        b, t_len, _ = hidden.shape
        x = self.ln1(hidden)
        q = self.wq(x).view(b, t_len, N_HEAD, D_HEAD)
        k = F.normalize(self.wk(x).view(b, t_len, self.n_h, N_HEAD, D_HEAD), p=2, dim=-1, eps=1e-6)
        v = self.wv(x).view(b, t_len, self.n_h, N_HEAD, D_HEAD)
        alpha = torch.sigmoid(self.w_alpha(x)).clamp_min(1e-6)
        beta = 2.0 * torch.sigmoid(self.w_beta(x).view(b, t_len, self.n_h, N_HEAD))

        chunk = self.chunk
        pad = (chunk - (t_len % chunk)) % chunk
        if pad > 0:
            q = F.pad(q, (0, 0, 0, 0, 0, pad))
            k = F.pad(k, (0, 0, 0, 0, 0, 0, 0, pad))
            v = F.pad(v, (0, 0, 0, 0, 0, 0, 0, pad))
            alpha = F.pad(alpha, (0, 0, 0, pad), value=1.0)
            beta = F.pad(beta, (0, 0, 0, 0, 0, pad))

        nc = q.shape[1] // chunk
        m = chunk * self.n_h
        bh = b * N_HEAD

        K = k.permute(0, 3, 1, 2, 4).reshape(bh, nc, m, D_HEAD)
        V = v.permute(0, 3, 1, 2, 4).reshape(bh, nc, m, D_HEAD)
        B_m = beta.permute(0, 3, 1, 2).reshape(bh, nc, m)
        gam = torch.stack([alpha, torch.ones_like(alpha)], dim=-1).permute(0, 2, 1, 3).reshape(bh, nc, m)
        cs_g = torch.cumsum(torch.log(gam), dim=-1)
        g_m = torch.exp(cs_g)
        g_end = g_m[:, :, -1]

        tril_strict = torch.tril(torch.ones(m, m, device=hidden.device, dtype=torch.bool), diagonal=-1)
        tril_incl = torch.tril(torch.ones(m, m, device=hidden.device, dtype=torch.bool), diagonal=0)
        ratio = torch.exp((cs_g.unsqueeze(-1) - cs_g.unsqueeze(-2)).masked_fill(~tril_incl, -1e9)) * tril_incl.to(
            hidden.dtype
        )
        A = B_m.unsqueeze(-1) * (ratio * tril_strict.to(hidden.dtype)) * torch.matmul(K, K.transpose(-1, -2))
        eye = torch.eye(m, device=hidden.device, dtype=hidden.dtype).view(1, 1, m, m).expand(bh, nc, m, m)
        T_inv = torch.linalg.solve_triangular(eye + A, eye, upper=False)
        U_base = torch.matmul(T_inv, B_m.unsqueeze(-1) * V)
        W_k = torch.matmul(T_inv, (B_m * g_m).unsqueeze(-1) * K)

        Qc = q.transpose(1, 2).reshape(bh, nc, chunk, D_HEAD)
        g_q = g_m[:, :, 1::self.n_h]
        QK = torch.matmul(Qc, K.transpose(-1, -2)) * ratio[:, :, 1::self.n_h, :]
        y_intra = torch.matmul(QK, U_base)
        K_end = K * (g_end.unsqueeze(-1) / g_m).unsqueeze(-1)

        state = torch.zeros(bh, D_HEAD, D_HEAD, device=hidden.device, dtype=hidden.dtype)
        outs = []
        QK_u = QK.unbind(1)
        y_intra_u = y_intra.unbind(1)
        Qc_u = Qc.unbind(1)
        gq_u = g_q.unbind(1)
        Wk_u = W_k.unbind(1)
        Ub_u = U_base.unbind(1)
        Ke_u = K_end.unbind(1)
        ge_u = g_end.unbind(1)

        for c_idx in range(nc):
            SW = torch.bmm(state, Wk_u[c_idx].transpose(-1, -2)).transpose(-1, -2)
            U_c = Ub_u[c_idx] - SW
            SQ = torch.bmm(state, Qc_u[c_idx].transpose(-1, -2)).transpose(-1, -2)
            outs.append(gq_u[c_idx].unsqueeze(-1) * SQ + y_intra_u[c_idx] - torch.bmm(QK_u[c_idx], SW))
            state = ge_u[c_idx].unsqueeze(-1).unsqueeze(-1) * state + torch.bmm(U_c.transpose(-1, -2), Ke_u[c_idx])

        inv_sqrt_dh = 1.0 / math.sqrt(float(D_HEAD))
        out = (torch.cat(outs, dim=1)[:, :t_len] * inv_sqrt_dh).view(b, N_HEAD, t_len, D_HEAD).transpose(1, 2)
        r_seq = self.ln_out(out.reshape(b, t_len, D_MODEL))
        hidden = hidden + self.wo(r_seq)
        hidden = hidden + self.ff2(F.gelu(self.ff1(self.ln2(hidden))))
        return hidden


# ---------------------------------------------------------------------------
# 4. Shared StableOperatorBank + 8a-IMM-PureStable
# ---------------------------------------------------------------------------
class StableOperatorBank(nn.Module):
    """Contractive orthogonal operator bank: ||A_r||_2 <= 1 via skew-exp + sigmoid damping."""

    def __init__(self, d_sigma: int = 32, n_ops: int = 12, s_init: float = S_INIT) -> None:
        super().__init__()
        self.d_sigma = int(d_sigma)
        self.n_ops = int(n_ops)
        self.K = nn.Parameter(torch.zeros(self.n_ops, self.d_sigma, self.d_sigma))
        self.s = nn.Parameter(torch.full((self.n_ops, self.d_sigma), float(s_init)))
        nn.init.normal_(self.K, mean=0.0, std=OTHER_STD)

    def operators(self) -> torch.Tensor:
        skew = self.K - self.K.transpose(-1, -2)
        ortho = torch.matrix_exp(skew)
        damp = torch.sigmoid(self.s).unsqueeze(-1)
        return damp * ortho

    def max_eig_mag(self) -> float:
        with torch.no_grad():
            ops = self.operators()
            return float(torch.linalg.eigvals(ops).abs().max().item())

    def spectral_report(self) -> dict[str, float]:
        with torch.no_grad():
            ops = self.operators()
            mags = torch.linalg.eigvals(ops).abs()
            svals = torch.linalg.svdvals(ops)
            return {
                "mean_spectral_norm": float(svals[:, 0].mean().item()),
                "max_spectral_norm": float(svals[:, 0].max().item()),
                "mean_eig_mag": float(mags.mean().item()),
                "max_eig_mag": float(mags.max().item()),
            }


class IMMStableMatrixBlock(nn.Module):
    """Contractive StableOperatorBank + causal GRUCell controller + FFN."""

    def __init__(self, d_sigma: int = 32, n_ops: int = 12, h_dim: int = 32, ff: int = 175) -> None:
        super().__init__()
        self.d_sigma = int(d_sigma)
        self.n_ops = int(n_ops)
        self.h_dim = int(h_dim)
        self.ln1 = nn.LayerNorm(D_MODEL)
        self.w_u = nn.Linear(D_MODEL, self.d_sigma, bias=True)
        self.bank = StableOperatorBank(d_sigma=self.d_sigma, n_ops=self.n_ops, s_init=S_INIT)
        self.gru = nn.GRUCell(2 * self.d_sigma, self.h_dim)
        self.w_alpha = nn.Linear(self.h_dim, self.n_ops, bias=True)
        self.ln_out = nn.LayerNorm(self.d_sigma)
        self.wo = nn.Linear(self.d_sigma, D_MODEL, bias=False)
        self.ln2 = nn.LayerNorm(D_MODEL)
        self.ff1 = nn.Linear(D_MODEL, int(ff), bias=False)
        self.ff2 = nn.Linear(int(ff), D_MODEL, bias=False)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        b, t_len, _ = hidden.shape
        x = self.ln1(hidden)
        u_seq = self.w_u(x)
        ops_flat = self.bank.operators().view(self.n_ops, self.d_sigma * self.d_sigma)

        sigma = torch.zeros(b, self.d_sigma, device=hidden.device, dtype=hidden.dtype)
        h = torch.zeros(b, self.h_dim, device=hidden.device, dtype=hidden.dtype)
        u_u = u_seq.unbind(1)
        outs = []
        for t in range(t_len):
            u_t = u_u[t]
            h = self.gru(torch.cat([u_t, sigma], dim=-1), h)
            alpha_t = torch.softmax(self.w_alpha(h), dim=-1)
            a_t = torch.matmul(alpha_t, ops_flat).view(b, self.d_sigma, self.d_sigma)
            sigma = torch.bmm(a_t, sigma.unsqueeze(-1)).squeeze(-1) + u_t
            outs.append(sigma)

        s_seq = self.ln_out(torch.stack(outs, dim=1))
        hidden = hidden + self.wo(s_seq)
        hidden = hidden + self.ff2(F.gelu(self.ff1(self.ln2(hidden))))
        return hidden


# ---------------------------------------------------------------------------
# 5. 8a-IMM-HybridKV (StableMatrix + M_kv=16 Gate-Written KV Tape)
# ---------------------------------------------------------------------------
class IMMHybridKVBlock(nn.Module):
    """Contractive StableMatrix + M_kv=16 Differentiable Gate-Written KV Tape.

    Causal 2-token local context h_in_t = cat([x_t, x_{t-1}], dim=-1) (x_{-1}=0) drives
    write gate g_t = sigmoid(W_g(h_in_t)), writing (W_k x_{t-1}, W_v x_t) into an
    M_kv=16-slot soft circular KV tape; queries q_t = W_q(x_t) read causally via
    scaled dot-product attention over the written tape combined with StableMatrix state.
    """

    def __init__(
        self,
        d_sigma: int = 32,
        n_ops: int = 12,
        h_dim: int = 32,
        m_kv: int = 16,
        d_kv: int = 32,
        ff: int = 78,
    ) -> None:
        super().__init__()
        self.d_sigma = int(d_sigma)
        self.n_ops = int(n_ops)
        self.h_dim = int(h_dim)
        self.m_kv = int(m_kv)
        self.d_kv = int(d_kv)

        self.ln1 = nn.LayerNorm(D_MODEL)
        self.w_u = nn.Linear(D_MODEL, self.d_sigma, bias=True)
        self.bank = StableOperatorBank(d_sigma=self.d_sigma, n_ops=self.n_ops, s_init=S_INIT)
        self.gru = nn.GRUCell(2 * self.d_sigma, self.h_dim)
        self.w_alpha = nn.Linear(self.h_dim, self.n_ops, bias=True)
        self.ln_out = nn.LayerNorm(self.d_sigma)
        self.wo = nn.Linear(self.d_sigma, D_MODEL, bias=False)

        # Causal 2-token local gate & M_kv=16 KV tape projections
        self.w_g = nn.Sequential(
            nn.Linear(2 * D_MODEL, 32, bias=True),
            nn.GELU(),
            nn.Linear(32, 1, bias=True),
        )
        self.wk_tape = nn.Linear(D_MODEL, self.d_kv, bias=False)
        self.wv_tape = nn.Linear(D_MODEL, self.d_kv, bias=False)
        self.wq_tape = nn.Linear(D_MODEL, self.d_kv, bias=False)
        self.ln_kv = nn.LayerNorm(self.d_kv)
        self.wo_kv = nn.Linear(self.d_kv, D_MODEL, bias=False)

        self.ln2 = nn.LayerNorm(D_MODEL)
        self.ff1 = nn.Linear(D_MODEL, int(ff), bias=False)
        self.ff2 = nn.Linear(int(ff), D_MODEL, bias=False)

    def forward(
        self, hidden: torch.Tensor, return_gate_stats: bool = False
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        b, t_len, _ = hidden.shape
        x = self.ln1(hidden)

        # 1) StableMatrix recurrence
        u_seq = self.w_u(x)
        ops_flat = self.bank.operators().view(self.n_ops, self.d_sigma * self.d_sigma)

        # 2) Causal 2-token local context for KV tape write gate & projections
        x_prev = F.pad(x[:, :-1, :], (0, 0, 1, 0))  # x_{-1} = 0
        h_in = torch.cat([x, x_prev], dim=-1)       # [B, T, 2*D_MODEL]
        g_all = torch.sigmoid(self.w_g(h_in))       # [B, T, 1]
        k_all = self.wk_tape(x_prev)                # [B, T, D_KV]
        v_all = self.wv_tape(x)                     # [B, T, D_KV]
        q_all = self.wq_tape(x)                     # [B, T, D_KV]

        sigma = torch.zeros(b, self.d_sigma, device=hidden.device, dtype=hidden.dtype)
        h = torch.zeros(b, self.h_dim, device=hidden.device, dtype=hidden.dtype)

        k_tape = torch.zeros(b, self.m_kv, self.d_kv, device=hidden.device, dtype=hidden.dtype)
        v_tape = torch.zeros(b, self.m_kv, self.d_kv, device=hidden.device, dtype=hidden.dtype)
        filled = torch.zeros(b, self.m_kv, device=hidden.device, dtype=hidden.dtype)
        ptr = torch.zeros(b, self.m_kv, device=hidden.device, dtype=hidden.dtype)
        ptr[:, 0] = 1.0

        inv_sqrt_dkv = 1.0 / math.sqrt(float(self.d_kv))
        u_u = u_seq.unbind(1)
        g_u = g_all.unbind(1)
        k_u = k_all.unbind(1)
        v_u = v_all.unbind(1)
        q_u = q_all.unbind(1)

        s_outs = []
        kv_outs = []
        for t in range(t_len):
            # StableMatrix update
            u_t = u_u[t]
            h = self.gru(torch.cat([u_t, sigma], dim=-1), h)
            alpha_t = torch.softmax(self.w_alpha(h), dim=-1)
            a_t = torch.matmul(alpha_t, ops_flat).view(b, self.d_sigma, self.d_sigma)
            sigma = torch.bmm(a_t, sigma.unsqueeze(-1)).squeeze(-1) + u_t
            s_outs.append(sigma)

            # Read causally from written tape before current-step write
            scores = torch.bmm(q_u[t].unsqueeze(1), k_tape.transpose(-1, -2)).squeeze(1) * inv_sqrt_dkv
            scores = scores + torch.log(filled.clamp_min(1e-8))
            attn = torch.softmax(scores, dim=-1)
            kv_t = torch.bmm(attn.unsqueeze(1), v_tape).squeeze(1)
            kv_outs.append(kv_t)

            # Gated write of (W_k x_{t-1}, W_v x_t) into soft circular M_kv=16 tape
            g_t = g_u[t]  # [B, 1]
            w_t = g_t * ptr  # [B, M_kv]
            w_exp = w_t.unsqueeze(-1)
            k_tape = k_tape * (1.0 - w_exp) + w_exp * k_u[t].unsqueeze(1)
            v_tape = v_tape * (1.0 - w_exp) + w_exp * v_u[t].unsqueeze(1)
            filled = filled * (1.0 - w_t) + w_t
            ptr = (1.0 - g_t) * ptr + g_t * torch.roll(ptr, shifts=1, dims=-1)

        s_seq = self.ln_out(torch.stack(s_outs, dim=1))
        kv_seq = self.ln_kv(torch.stack(kv_outs, dim=1))
        hidden = hidden + self.wo(s_seq) + self.wo_kv(kv_seq)
        hidden = hidden + self.ff2(F.gelu(self.ff1(self.ln2(hidden))))
        if return_gate_stats:
            return hidden, g_all.squeeze(-1)
        return hidden


# ---------------------------------------------------------------------------
# Unified Causal Sequence Wrapper (ZERO pos_emb)
# ---------------------------------------------------------------------------
class Stage8aCausalModel(nn.Module):
    """Unified 2-layer causal sequence model wrapper with zero absolute positional embeddings."""

    def __init__(
        self,
        model_name: ModelName,
        vocab_size: int = VOCAB_SIZE,
        out_dim: int = N_VALS,
        pad_id: int = PAD,
    ) -> None:
        super().__init__()
        self.model_name: ModelName = model_name
        self.vocab_size = int(vocab_size)
        self.out_dim = int(out_dim)
        self.emb = nn.Embedding(self.vocab_size, D_MODEL, padding_idx=int(pad_id))

        if model_name == "8a-CausalTF-RoPE":
            self.blocks = nn.ModuleList([CausalTFRoPEBlock(), CausalTFRoPEBlock()])
        elif model_name == "8a-Mamba2-SSD":
            self.blocks = nn.ModuleList([Mamba2SSDBlock(), Mamba2SSDBlock()])
        elif model_name == "8a-DeltaProduct":
            self.blocks = nn.ModuleList([DeltaProductBlock(), DeltaProductBlock()])
        elif model_name == "8a-IMM-PureStable":
            self.blocks = nn.ModuleList([IMMStableMatrixBlock(), IMMStableMatrixBlock()])
        elif model_name == "8a-IMM-HybridKV":
            self.blocks = nn.ModuleList([IMMHybridKVBlock(), IMMHybridKVBlock()])
        else:
            raise ValueError(f"Unknown model_name: {model_name}")

        self.ln_f = nn.LayerNorm(D_MODEL)
        self.readout = nn.Linear(D_MODEL, self.out_dim, bias=True)
        _init_model_weights(self)

    def param_breakdown(self) -> dict[str, int]:
        total = sum(int(p.numel()) for p in self.parameters())
        emb = int(self.emb.weight.numel())
        return {"total": total, "emb": emb, "pos_emb": 0, "non_emb": total - emb}

    def forward_from_emb(
        self, h: torch.Tensor, return_gates: bool = False
    ) -> torch.Tensor | tuple[torch.Tensor, list[torch.Tensor]]:
        if self.model_name == "8a-CausalTF-RoPE":
            t_len = h.shape[1]
            causal = torch.triu(
                torch.ones(t_len, t_len, device=h.device, dtype=torch.bool), diagonal=1
            ).unsqueeze(0).unsqueeze(0)
            cos, sin = _rope_cos_sin(t_len, D_HEAD, h.device, h.dtype)
            for blk in self.blocks:
                h = blk(h, causal, cos, sin)
            logits = self.readout(self.ln_f(h))
            return (logits, []) if return_gates else logits

        gates_list: list[torch.Tensor] = []
        for blk in self.blocks:
            if return_gates and isinstance(blk, IMMHybridKVBlock):
                h, g = blk(h, return_gate_stats=True)
                gates_list.append(g)
            else:
                h = blk(h)
        logits = self.readout(self.ln_f(h))
        return (logits, gates_list) if return_gates else logits

    def forward_all(
        self, tokens: torch.Tensor, return_gates: bool = False
    ) -> torch.Tensor | tuple[torch.Tensor, list[torch.Tensor]]:
        return self.forward_from_emb(self.emb(tokens), return_gates=return_gates)

    @torch.no_grad()
    def imm_spectral_report(self) -> dict[str, Any]:
        if self.model_name not in ("8a-IMM-PureStable", "8a-IMM-HybridKV"):
            raise RuntimeError("imm_spectral_report called on non-IMM model")
        reports = [blk.bank.spectral_report() for blk in self.blocks]
        return {
            "layer0": reports[0],
            "layer1": reports[1],
            "max_eig_mag": max(r["max_eig_mag"] for r in reports),
            "max_spectral_norm": max(r["max_spectral_norm"] for r in reports),
        }


def build_model(
    model_name: ModelName,
    vocab_size: int = VOCAB_SIZE,
    out_dim: int = N_VALS,
    pad_id: int = PAD,
) -> Stage8aCausalModel:
    model = Stage8aCausalModel(model_name=model_name, vocab_size=vocab_size, out_dim=out_dim, pad_id=pad_id)
    assert_param_band(model.param_breakdown(), model_name)
    return model
