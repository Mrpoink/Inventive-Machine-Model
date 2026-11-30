"""Query-only decompose features. Every function here reads x and the frozen lattice, never y."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from imm_query_cue_decompose.gates import GATES, N_LAWS
from imm_query_cue_decompose.world import World, apply_law, decode, rebuild


@dataclass(frozen=True)
class LawAxes:
    """Top principal directions of each law's displacement over the training vocabulary."""

    bases: tuple[np.ndarray, ...]


def fit_law_axes(world: World) -> LawAxes:
    rank = int(GATES["axis_rank"])
    occ = world.occupied[world.train_cabs]
    cc, ss = np.nonzero(occ)
    c = world.train_cabs[cc]
    s = ss.astype(np.int64)
    x = rebuild(world, c, s)
    bases = []
    for law in range(N_LAWS):
        c2, s2 = apply_law(world, c, s, np.full(len(c), law, dtype=np.int64))
        disp = rebuild(world, c2, s2) - x
        _, sv, vt = np.linalg.svd(disp, full_matrices=False)
        basis = vt[:rank].T.copy()
        basis[:, sv[:rank] <= 1e-9] = 0.0
        bases.append(basis)
    return LawAxes(bases=tuple(bases))


def law_axis_projection(world: World, axes: LawAxes, x: np.ndarray) -> np.ndarray:
    """Per law: x on its action subspace, |Δ_k(x)|, and x·Δ_k(x), with Δ_k from lattice arithmetic."""
    c, s = decode_lattice(world, x)
    cols = []
    for law in range(N_LAWS):
        c2, s2 = apply_law(world, c, s, np.full(len(c), law, dtype=np.int64))
        delta = rebuild(world, c2, s2) - x
        cols.append(x @ axes.bases[law])
        cols.append(np.linalg.norm(delta, axis=1, keepdims=True))
        cols.append((x * delta).sum(axis=1, keepdims=True))
    return np.concatenate(cols, axis=1)


def neighbor_jump(world: World, x: np.ndarray) -> np.ndarray:
    """Per law: does the jump land in the vocabulary, does it move, how full is the target cabinet."""
    c, s = decode(world, x)
    fill = world.occupied.mean(axis=1)
    cols = [fill[c][:, None]]
    for law in range(N_LAWS):
        c2, s2 = apply_law(world, c, s, np.full(len(c), law, dtype=np.int64))
        cols.append(world.occupied[c2, s2].astype(np.float64)[:, None])
        cols.append(((c2 != c) | (s2 != s)).astype(np.float64)[:, None])
        cols.append(fill[c2][:, None])
    return np.concatenate(cols, axis=1)


def decode_lattice(world: World, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Nearest cabinet and nearest slot independently, ignoring which points are in the vocabulary."""
    d_mu = world.d_mu
    mu_part, sg_part = x[:, :d_mu], x[:, d_mu:]
    c = (mu_part @ world.mu.T).argmax(axis=1)
    d2 = ((sg_part[:, None, :] - world.sigma[None, :, :]) ** 2).sum(axis=-1)
    return c.astype(np.int64), d2.argmin(axis=1).astype(np.int64)


def arm_features(arm: str, world: World, axes: LawAxes, x: np.ndarray) -> np.ndarray:
    if arm == "law_axis_projection":
        return law_axis_projection(world, axes, x)
    if arm == "neighbor_jump":
        return neighbor_jump(world, x)
    if arm == "decompose_both":
        return np.concatenate((law_axis_projection(world, axes, x), neighbor_jump(world, x)), axis=1)
    if arm == "raw_x":
        return x.copy()
    raise ValueError(f"no feature map for arm {arm!r}")


@dataclass(frozen=True)
class Standardizer:
    mean: np.ndarray
    scale: np.ndarray

    def __call__(self, f: np.ndarray) -> np.ndarray:
        return (f - self.mean) / self.scale


def fit_standardizer(f: np.ndarray) -> Standardizer:
    mean = f.mean(axis=0)
    std = f.std(axis=0)
    scale = np.where(std > 1e-8, std, 1.0)
    return Standardizer(mean=mean, scale=scale)
