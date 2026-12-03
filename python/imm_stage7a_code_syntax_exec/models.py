"""Six matched causal sequence models (~100k non_emb, zero pos_emb) for Stage 7a."""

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

ModelName = Literal[
    "7a-Phase3-Ring2D",
    "7a-CausalTF-RoPE",
    "7a-Mamba2-SSD",
    "7a-DeltaProduct",
    "7a-TTT-Linear",
    "7a-IMM-StableMatrix",
]

MODEL_NAMES: tuple[ModelName, ...] = (
    "7a-Phase3-Ring2D",
    "7a-CausalTF-RoPE",
    "7a-Mamba2-SSD",
    "7a-DeltaProduct",
    "7a-TTT-Linear",
    "7a-IMM-StableMatrix",
)

D_MODEL = 64
N_HEAD = 4
D_HEAD = D_MODEL // N_HEAD  # 16
N_LAYERS = 2

NON_EMB_TARGET = 100000
NON_EMB_LO = 95000
NON_EMB_HI = 105000

EMB_STD = 0.2
OTHER_STD = 0.02
S_INIT = 3.0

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
        if "ttt_ln_w" in name or ("ln" in name and name.endswith("weight")):
            nn.init.ones_(param)
        elif "ttt_ln_b" in name or "b_0" in name or ("ln" in name and name.endswith("bias")):
            nn.init.zeros_(param)
        elif "W_0" in name:
            nn.init.normal_(param, mean=0.0, std=1.0 / math.sqrt(float(D_HEAD)))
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


# ---------------------------------------------------------------------------
# 1. 7a-Phase3-Ring2D (exact chunked 2x2 damped SO(2) scan)
# ---------------------------------------------------------------------------
class Phase3Ring2DBlock(nn.Module):
    """Input-dependent commutative block-diagonal 2x2 SO(2) rotations + FFN."""

    def __init__(self, d_sigma: int = 64, ff: int = 299, s_init: float = S_INIT, chunk: int = 16) -> None:
        super().__init__()
        assert d_sigma % 2 == 0
        self.d_sigma = int(d_sigma)
        self.n_rot = self.d_sigma // 2
        self.chunk = int(chunk)
        self.ln1 = nn.LayerNorm(D_MODEL)
        self.w_theta = nn.Linear(D_MODEL, self.n_rot, bias=True)
        self.w_u = nn.Linear(D_MODEL, self.d_sigma, bias=True)
        self.s = nn.Parameter(torch.full((self.n_rot,), float(s_init)))
        self.ln_out = nn.LayerNorm(self.d_sigma)
        self.wo = nn.Linear(self.d_sigma, D_MODEL, bias=False)
        self.ln2 = nn.LayerNorm(D_MODEL)
        self.ff1 = nn.Linear(D_MODEL, int(ff), bias=False)
        self.ff2 = nn.Linear(int(ff), D_MODEL, bias=False)

    def rotation_matrices(self, theta: torch.Tensor) -> torch.Tensor:
        """Build explicit block-diagonal 2x2 damped SO(2) matrices [..., d_sigma, d_sigma]."""
        lam = torch.sigmoid(self.s)
        c = torch.cos(theta) * lam
        s = torch.sin(theta) * lam
        lead = theta.shape[:-1]
        mat = torch.zeros(*lead, self.d_sigma, self.d_sigma, device=theta.device, dtype=theta.dtype)
        idx = torch.arange(self.n_rot, device=theta.device)
        e = 2 * idx
        o = e + 1
        mat[..., e, e] = c
        mat[..., e, o] = -s
        mat[..., o, e] = s
        mat[..., o, o] = c
        return mat

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        b, t_len, _ = hidden.shape
        x = self.ln1(hidden)
        theta = self.w_theta(x)  # [B, T, n_rot]
        u = self.w_u(x)  # [B, T, d_sigma]

        chunk = self.chunk
        pad = (chunk - (t_len % chunk)) % chunk
        if pad > 0:
            theta = F.pad(theta, (0, 0, 0, pad))
            u = F.pad(u, (0, 0, 0, pad))
        nc = theta.shape[1] // chunk
        bn = b * self.n_rot

        th = theta.permute(0, 2, 1).reshape(bn, nc, chunk)
        ue = u[..., 0::2].permute(0, 2, 1).reshape(bn, nc, chunk)
        uo = u[..., 1::2].permute(0, 2, 1).reshape(bn, nc, chunk)

        log_lam = torch.log(torch.sigmoid(self.s).clamp_min(1e-6)).repeat(b).view(bn, 1, 1)
        cs_th = torch.cumsum(th, dim=-1)
        pos = torch.arange(chunk, device=hidden.device, dtype=hidden.dtype)
        cs_ll = (pos + 1.0).view(1, 1, chunk) * log_lam

        tril = torch.tril(torch.ones(chunk, chunk, device=hidden.device, dtype=torch.bool))
        dth = cs_th.unsqueeze(-1) - cs_th.unsqueeze(-2)
        dll = (cs_ll.unsqueeze(-1) - cs_ll.unsqueeze(-2)).masked_fill(~tril, -1e9)
        amp = torch.exp(dll) * tril.to(dtype=hidden.dtype)
        mc = amp * torch.cos(dth)
        ms = amp * torch.sin(dth)
        ye_intra = torch.matmul(mc, ue.unsqueeze(-1)).squeeze(-1) - torch.matmul(ms, uo.unsqueeze(-1)).squeeze(-1)
        yo_intra = torch.matmul(ms, ue.unsqueeze(-1)).squeeze(-1) + torch.matmul(mc, uo.unsqueeze(-1)).squeeze(-1)

        ce = ye_intra[:, :, -1].unbind(1)
        co = yo_intra[:, :, -1].unbind(1)
        end_c = (torch.exp(cs_ll[:, :, -1]) * torch.cos(cs_th[:, :, -1])).unbind(1)
        end_s = (torch.exp(cs_ll[:, :, -1]) * torch.sin(cs_th[:, :, -1])).unbind(1)

        se = torch.zeros(bn, device=hidden.device, dtype=hidden.dtype)
        so = torch.zeros(bn, device=hidden.device, dtype=hidden.dtype)
        prev_e = []
        prev_o = []
        for c_idx in range(nc):
            prev_e.append(se)
            prev_o.append(so)
            ne = end_c[c_idx] * se - end_s[c_idx] * so + ce[c_idx]
            no = end_s[c_idx] * se + end_c[c_idx] * so + co[c_idx]
            se, so = ne, no

        pe = torch.stack(prev_e, dim=1).unsqueeze(-1)
        po = torch.stack(prev_o, dim=1).unsqueeze(-1)
        amp_p = torch.exp(cs_ll)
        pc = amp_p * torch.cos(cs_th)
        ps = amp_p * torch.sin(cs_th)
        ye = ye_intra + pc * pe - ps * po
        yo = yo_intra + ps * pe + pc * po
        out = (
            torch.stack([ye, yo], dim=-1)
            .reshape(b, self.n_rot, nc * chunk, 2)
            .permute(0, 2, 1, 3)
            .reshape(b, nc * chunk, self.d_sigma)[:, :t_len]
        )

        r_seq = self.ln_out(out)
        hidden = hidden + self.wo(r_seq)
        hidden = hidden + self.ff2(F.gelu(self.ff1(self.ln2(hidden))))
        return hidden


# ---------------------------------------------------------------------------
# 2. 7a-CausalTF-RoPE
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

    def __init__(self, ff: int = 169) -> None:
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
# 3. 7a-Mamba2-SSD (exact chunked SSD duality scan)
# ---------------------------------------------------------------------------
class Mamba2SSDBlock(nn.Module):
    """Selective scalar-identity diagonal SSM + causal Conv1d(k=4) + gated proj + FFN."""

    def __init__(self, d_state: int = 16, ff: int = 215, chunk: int = 16) -> None:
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
# 4. 7a-DeltaProduct (exact chunkwise WY n_h=2 Householder recurrence)
# ---------------------------------------------------------------------------
class DeltaProductBlock(nn.Module):
    """Multi-head n_h=2 Householder reflection recurrence (beta in (0, 2), ||k||_2=1)."""

    def __init__(self, n_h: int = 2, ff: int = 182, chunk: int = 8) -> None:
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
# 5. 7a-TTT-Linear
# ---------------------------------------------------------------------------
class TTTLinearBlock(nn.Module):
    """Multi-head analytical inner-loop LayerNorm-Linear gradient recurrence (dual-form chunked, active in train & eval)."""

    def __init__(self, ff: int = 241, chunk: int = 8) -> None:
        super().__init__()
        self.eps = 1e-5
        self.chunk = int(chunk)
        self.ln1 = nn.LayerNorm(D_MODEL)
        self.wq = nn.Linear(D_MODEL, D_MODEL, bias=False)
        self.wk = nn.Linear(D_MODEL, D_MODEL, bias=False)
        self.wv = nn.Linear(D_MODEL, D_MODEL, bias=False)
        self.wo = nn.Linear(D_MODEL, D_MODEL, bias=False)

        self.W_0 = nn.Parameter(torch.empty(N_HEAD, D_HEAD, D_HEAD))
        self.b_0 = nn.Parameter(torch.zeros(N_HEAD, D_HEAD))
        self.ttt_ln_w = nn.Parameter(torch.ones(N_HEAD, D_HEAD))
        self.ttt_ln_b = nn.Parameter(torch.zeros(N_HEAD, D_HEAD))
        self.w_eta = nn.Linear(D_MODEL, N_HEAD, bias=True)

        self.ln2 = nn.LayerNorm(D_MODEL)
        self.ff1 = nn.Linear(D_MODEL, int(ff), bias=False)
        self.ff2 = nn.Linear(int(ff), D_MODEL, bias=False)

    def forward(
        self, hidden: torch.Tensor, return_final_delta: bool = False
    ) -> torch.Tensor | tuple[torch.Tensor, float]:
        b, t_len, _ = hidden.shape
        x = self.ln1(hidden)
        q = F.normalize(self.wq(x).view(b, t_len, N_HEAD, D_HEAD), p=2, dim=-1, eps=1e-6)
        k = F.normalize(self.wk(x).view(b, t_len, N_HEAD, D_HEAD), p=2, dim=-1, eps=1e-6)
        v = self.wv(x).view(b, t_len, N_HEAD, D_HEAD)
        eta = torch.sigmoid(self.w_eta(x))

        chunk = self.chunk
        pad = (chunk - (t_len % chunk)) % chunk
        if pad > 0:
            q = F.pad(q, (0, 0, 0, 0, 0, pad))
            k = F.pad(k, (0, 0, 0, 0, 0, pad))
            v = F.pad(v, (0, 0, 0, 0, 0, pad))
            eta = F.pad(eta, (0, 0, 0, pad))

        nc = q.shape[1] // chunk
        bh = b * N_HEAD
        qc = q.transpose(1, 2).reshape(bh, nc, chunk, D_HEAD)
        kc = k.transpose(1, 2).reshape(bh, nc, chunk, D_HEAD)
        vc = v.transpose(1, 2).reshape(bh, nc, chunk, D_HEAD)
        ec = eta.transpose(1, 2).reshape(bh, nc, chunk, 1)

        w_fast = self.W_0.unsqueeze(0).expand(b, -1, -1, -1).reshape(bh, D_HEAD, D_HEAD).clone()
        b_fast = self.b_0.unsqueeze(0).expand(b, -1, -1).reshape(bh, D_HEAD).clone()
        lw = self.ttt_ln_w.unsqueeze(0).expand(b, -1, -1).reshape(bh, 1, D_HEAD)
        lb = self.ttt_ln_b.unsqueeze(0).expand(b, -1, -1).reshape(bh, 1, D_HEAD)

        tril = torch.tril(torch.ones(chunk, chunk, device=hidden.device, dtype=hidden.dtype))
        inv_dh = 1.0 / float(D_HEAD)
        qc_u = qc.unbind(1)
        kc_u = kc.unbind(1)
        vc_u = vc.unbind(1)
        ec_u = ec.unbind(1)
        outs = []
        for c_idx in range(nc):
            kc_i = kc_u[c_idx]
            vc_i = vc_u[c_idx]
            qc_i = qc_u[c_idx]
            ec_i = ec_u[c_idx]

            zk = torch.bmm(kc_i, w_fast.transpose(-1, -2)) + b_fast.unsqueeze(1)
            diff = zk - zk.mean(dim=-1, keepdim=True)
            inv_std = torch.rsqrt((diff * diff).mean(dim=-1, keepdim=True) + self.eps)
            zhat = diff * inv_std
            yk = zhat * lw + lb
            gzhat = ((yk - vc_i) * inv_dh) * lw
            gz = inv_std * (
                gzhat - gzhat.mean(dim=-1, keepdim=True) - zhat * (gzhat * zhat).mean(dim=-1, keepdim=True)
            )
            egz = ec_i * gz

            qk_tril = torch.bmm(qc_i, kc_i.transpose(-1, -2)) * tril + tril
            zq = torch.bmm(qc_i, w_fast.transpose(-1, -2)) + b_fast.unsqueeze(1) - torch.bmm(qk_tril, egz)
            oq = F.layer_norm(zq, (D_HEAD,), eps=self.eps) * lw + lb
            outs.append(oq)

            w_fast = w_fast - torch.bmm(egz.transpose(-1, -2), kc_i)
            b_fast = b_fast - egz.sum(dim=1)

        final_delta = 0.0
        if return_final_delta:
            with torch.no_grad():
                diff_w = w_fast.view(b, N_HEAD, D_HEAD, D_HEAD) - self.W_0.unsqueeze(0)
                final_delta = float(torch.linalg.vector_norm(diff_w, dim=(-2, -1)).mean().item())

        o_seq = (
            torch.cat(outs, dim=1)[:, :t_len]
            .view(b, N_HEAD, t_len, D_HEAD)
            .transpose(1, 2)
            .reshape(b, t_len, D_MODEL)
        )
        hidden = hidden + self.wo(o_seq)
        hidden = hidden + self.ff2(F.gelu(self.ff1(self.ln2(hidden))))
        if return_final_delta:
            return hidden, final_delta
        return hidden


# ---------------------------------------------------------------------------
# 6. 7a-IMM-StableMatrix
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
                "frac_contractive_lt_090": float((mags < 0.90).float().mean().item()),
                "frac_near_unitary_ge_095": float((mags >= 0.95).float().mean().item()),
            }


class IMMStableMatrixBlock(nn.Module):
    """Contractive StableOperatorBank + causal GRUCell controller + FFN."""

    def __init__(self, d_sigma: int = 32, n_ops: int = 12, h_dim: int = 32, ff: int = 173) -> None:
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
        u_u = self.w_u(x).unbind(1)  # pre-projected outside token loop
        ops_flat = self.bank.operators().view(self.n_ops, self.d_sigma * self.d_sigma)  # once per batch

        h = torch.zeros(b, self.h_dim, device=hidden.device, dtype=hidden.dtype)
        sigma = torch.zeros(b, self.d_sigma, device=hidden.device, dtype=hidden.dtype)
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
# Unified Causal Sequence Wrapper (ZERO pos_emb)
# ---------------------------------------------------------------------------
class Stage7aCausalModel(nn.Module):
    """Unified 2-layer causal sequence model wrapper with zero absolute positional embeddings."""

    def __init__(self, model_name: ModelName, vocab_size: int, out_dim: int, pad_id: int = 0) -> None:
        super().__init__()
        self.model_name: ModelName = model_name
        self.vocab_size = int(vocab_size)
        self.out_dim = int(out_dim)
        self.emb = nn.Embedding(self.vocab_size, D_MODEL, padding_idx=int(pad_id))

        if model_name == "7a-Phase3-Ring2D":
            self.blocks = nn.ModuleList([Phase3Ring2DBlock(), Phase3Ring2DBlock()])
        elif model_name == "7a-CausalTF-RoPE":
            self.blocks = nn.ModuleList([CausalTFRoPEBlock(), CausalTFRoPEBlock()])
        elif model_name == "7a-Mamba2-SSD":
            self.blocks = nn.ModuleList([Mamba2SSDBlock(), Mamba2SSDBlock()])
        elif model_name == "7a-DeltaProduct":
            self.blocks = nn.ModuleList([DeltaProductBlock(), DeltaProductBlock()])
        elif model_name == "7a-TTT-Linear":
            self.blocks = nn.ModuleList([TTTLinearBlock(), TTTLinearBlock()])
        elif model_name == "7a-IMM-StableMatrix":
            self.blocks = nn.ModuleList([IMMStableMatrixBlock(), IMMStableMatrixBlock()])
        else:
            raise ValueError(f"Unknown model_name: {model_name}")

        self.ln_f = nn.LayerNorm(D_MODEL)
        self.readout = nn.Linear(D_MODEL, self.out_dim, bias=True)
        _init_model_weights(self)

    def param_breakdown(self) -> dict[str, int]:
        total = sum(int(p.numel()) for p in self.parameters())
        emb = int(self.emb.weight.numel())
        return {"total": total, "emb": emb, "pos_emb": 0, "non_emb": total - emb}

    def forward_all(self, tokens: torch.Tensor) -> torch.Tensor:
        h = self.emb(tokens)
        if self.model_name == "7a-CausalTF-RoPE":
            t_len = tokens.shape[1]
            causal = torch.triu(
                torch.ones(t_len, t_len, device=tokens.device, dtype=torch.bool), diagonal=1
            ).unsqueeze(0).unsqueeze(0)
            cos, sin = _rope_cos_sin(t_len, D_HEAD, tokens.device, h.dtype)
            for blk in self.blocks:
                h = blk(h, causal, cos, sin)
        else:
            for blk in self.blocks:
                h = blk(h)
        return self.readout(self.ln_f(h))

    def forward_last(self, tokens: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        logits = self.forward_all(tokens)
        idx = (lengths - 1).view(-1, 1, 1).expand(-1, 1, logits.shape[-1])
        return logits.gather(dim=1, index=idx).squeeze(1)

    @torch.no_grad()
    def ttt_eval_fast_weight_deltas(self, tokens: torch.Tensor) -> list[float]:
        if self.model_name != "7a-TTT-Linear":
            raise RuntimeError("ttt_eval_fast_weight_deltas called on non-TTT model")
        h = self.emb(tokens)
        deltas = []
        for blk in self.blocks:
            h, d = blk(h, return_final_delta=True)
            deltas.append(float(d))
        return deltas

    @torch.no_grad()
    def imm_max_eig_mag(self) -> float:
        if self.model_name != "7a-IMM-StableMatrix":
            raise RuntimeError("imm_max_eig_mag called on non-IMM model")
        return max(blk.bank.max_eig_mag() for blk in self.blocks)

    @torch.no_grad()
    def imm_spectral_report(self) -> dict[str, Any]:
        if self.model_name != "7a-IMM-StableMatrix":
            raise RuntimeError("imm_spectral_report called on non-IMM model")
        reports = [blk.bank.spectral_report() for blk in self.blocks]
        return {
            "layer0": reports[0],
            "layer1": reports[1],
            "max_eig_mag": max(r["max_eig_mag"] for r in reports),
            "max_spectral_norm": max(r["max_spectral_norm"] for r in reports),
        }

    @torch.no_grad()
    def ring2d_commutativity_err(self, tokens_a: torch.Tensor, tokens_b: torch.Tensor) -> float:
        if self.model_name != "7a-Phase3-Ring2D":
            raise RuntimeError("ring2d_commutativity_err called on non-Ring2D model")
        blk = self.blocks[0]
        xa = blk.ln1(self.emb(tokens_a))
        xb = blk.ln1(self.emb(tokens_b))
        ra = blk.rotation_matrices(blk.w_theta(xa))
        rb = blk.rotation_matrices(blk.w_theta(xb))
        diff = torch.matmul(ra, rb) - torch.matmul(rb, ra)
        return float(diff.abs().max().item())


def build_model(model_name: ModelName, vocab_size: int, out_dim: int, pad_id: int = 0) -> Stage7aCausalModel:
    model = Stage7aCausalModel(model_name=model_name, vocab_size=vocab_size, out_dim=out_dim, pad_id=pad_id)
    assert_param_band(model.param_breakdown(), model_name)
    return model
