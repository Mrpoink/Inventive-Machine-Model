"""Rails that the earlier suites kept: demo vote, known-law emit, bind, birth, frozen σ.

Each gauge is deterministic given the seed. None of them is a query-only reader.
"""

from __future__ import annotations

import numpy as np

from imm_best_methods_suite.score import law_energies, lowest_energy, nearest_address, rollout_address
from imm_best_methods_suite.world import STAY, World, embed


def demo_pool(train_laws: np.ndarray, before_slots: np.ndarray, law: int, tie_slots: np.ndarray) -> np.ndarray:
    return np.flatnonzero((train_laws == law) & ~np.isin(before_slots, tie_slots))


def build_demos(
    train_x: np.ndarray,
    train_y: np.ndarray,
    train_laws: np.ndarray,
    before_slots: np.ndarray,
    query_laws: np.ndarray,
    seed: int,
    n_demos: int,
    tie_slots: np.ndarray,
    rng_offset: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Train-cabinet steps of the same law. The before slot is not a mirror/stay fixed point."""
    rng = np.random.default_rng([int(seed), int(rng_offset)])
    d = train_x.shape[1]
    demos_x = np.empty((len(query_laws), n_demos, d), dtype=np.float64)
    demos_y = np.empty_like(demos_x)
    for i, law in enumerate(query_laws):
        pool = demo_pool(train_laws, before_slots, int(law), tie_slots)
        if len(pool) < n_demos:
            raise RuntimeError("not enough non-tie demos for this law")
        pick = rng.choice(pool, size=n_demos, replace=False)
        demos_x[i] = train_x[pick]
        demos_y[i] = train_y[pick]
    return demos_x, demos_y


def vote_from_demos(demos_x: np.ndarray, demos_y: np.ndarray, world: World) -> np.ndarray:
    """Lowest total rebuild error across the demo steps. Does not read the query future."""
    n, m, _ = demos_x.shape
    flat_x = demos_x.reshape(n * m, -1)
    flat_y = demos_y.reshape(n * m, -1)
    cabinets, slots = nearest_address(flat_x, world)
    energies = law_energies(cabinets, slots, flat_y, world).reshape(n, m, -1)
    return lowest_energy(energies.sum(axis=1))


def ridge_map(src: np.ndarray, dst: np.ndarray, l2: float) -> np.ndarray:
    """Least-squares map src -> dst. Returns (d, d)."""
    dim = src.shape[1]
    gram = src.T @ src + float(l2) * np.eye(dim)
    return np.linalg.solve(gram, src.T @ dst)


def ridge_apply(weight: np.ndarray, frames: np.ndarray) -> np.ndarray:
    return frames @ weight


def per_query_ridge(demos_x: np.ndarray, demos_y: np.ndarray, query_x: np.ndarray, l2: float) -> np.ndarray:
    n, _, dim = demos_x.shape
    out = np.empty((n, dim), dtype=np.float64)
    eye = np.eye(dim)
    for i in range(n):
        gram = demos_x[i].T @ demos_x[i] + float(l2) * eye
        weight = np.linalg.solve(gram, demos_x[i].T @ demos_y[i])
        out[i] = query_x[i] @ weight
    return out


def address_hit(c_hat: np.ndarray, s_hat: np.ndarray, c_true: np.ndarray, s_true: np.ndarray) -> np.ndarray:
    return (c_hat == c_true) & (s_hat == s_true)


def copy_stay_frames(frames: np.ndarray, world: World) -> np.ndarray:
    """Rebuild the stay image of the decoded frame. Stay leaves the address alone."""
    cabinets, slots = nearest_address(frames, world)
    laws = np.full(len(frames), STAY, dtype=np.int64)
    return embed(*rollout_address(cabinets, slots, laws, world, 1), world)


def _unit_rows(raw: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(raw, axis=1, keepdims=True)
    norm = np.maximum(norm, 1e-12)
    return raw / norm


def fresh_vectors(rng: np.random.Generator, n: int, bank: np.ndarray, novel_max: float) -> np.ndarray:
    """Unit vectors whose nearest cabinet cosine stays at or below novel_max."""
    dim = bank.shape[1]
    out = np.empty((n, dim), dtype=np.float64)
    filled = 0
    while filled < n:
        draw = _unit_rows(rng.normal(size=(n, dim)))
        nearest = (draw @ bank.T).max(axis=1)
        keep = draw[nearest <= novel_max]
        take = min(len(keep), n - filled)
        if take:
            out[filled : filled + take] = keep[:take]
            filled += take
    return out


def bind_hits(names: np.ndarray, contents: np.ndarray, write: bool) -> np.ndarray:
    """Thin register keyed by the name. A hit is cosine at least 0.99 with the planted vector.

    The write stores each vector under its name. The probe looks the name up.
    An empty register returns zeros, so a missing write cannot hit.
    """
    register: dict[bytes, np.ndarray] = {}
    if write:
        for name, content in zip(names, contents):
            register[name.tobytes()] = np.asarray(content, dtype=np.float64)
    recovered = np.zeros_like(contents)
    for i, name in enumerate(names):
        found = register.get(name.tobytes())
        if found is not None:
            recovered[i] = found
    content_norm = np.linalg.norm(contents, axis=1)
    hat_norm = np.linalg.norm(recovered, axis=1)
    denom = np.maximum(content_norm * hat_norm, 1e-12)
    cosine = (recovered * contents).sum(axis=1) / denom
    return cosine >= 0.99


def birth_decision(tokens: np.ndarray, bank: np.ndarray, novel_max: float, consistent_min: float) -> bool:
    """K normalized tokens birth only when every token agrees and the pool is new."""
    norms = np.linalg.norm(tokens, axis=1)
    alive = norms > 1e-8
    if not bool(alive.all()):
        return False
    units = tokens / norms[:, None]
    pool = units.mean(axis=0)
    pool_norm = float(np.linalg.norm(pool))
    if pool_norm < 1e-12:
        return False
    pool = pool / pool_norm
    novel = float((bank @ pool).max()) <= novel_max
    consistent = float((units @ pool).min()) >= consistent_min
    return bool(novel and consistent)


def birth_rates(
    rng: np.random.Generator,
    bank: np.ndarray,
    n_each: int,
    novel_max: float,
    consistent_min: float,
) -> dict[str, float]:
    far = fresh_vectors(rng, n_each, bank, novel_max)
    spike_src = fresh_vectors(rng, n_each, bank, novel_max)
    dim = bank.shape[1]
    far_hits = 0
    spike_hits = 0
    near_hits = 0
    for i in range(n_each):
        triple = np.stack([far[i], far[i], far[i]], axis=0)
        far_hits += int(birth_decision(triple, bank, novel_max, consistent_min))
        spike = np.zeros((3, dim), dtype=np.float64)
        spike[0] = spike_src[i]
        spike_hits += int(birth_decision(spike, bank, novel_max, consistent_min))
        cabinet = bank[i % bank.shape[0]]
        near = np.stack([cabinet, cabinet, cabinet], axis=0)
        near_hits += int(birth_decision(near, bank, novel_max, consistent_min))
    return {
        "far": far_hits / n_each,
        "spike": spike_hits / n_each,
        "near": near_hits / n_each,
    }


def per_cabinet_slot_hits(
    cabinets: np.ndarray,
    slots: np.ndarray,
    world: World,
    seed: int,
    radius: float,
    rng_offset: int,
) -> int:
    """Frames built with a private σ plane per cabinet, decoded on the shared ring."""
    rng = np.random.default_rng(int(seed) + int(rng_offset))
    dim = world.mu.shape[1]
    n_slots = world.sigma.shape[0]
    theta = 2.0 * np.pi * np.arange(n_slots, dtype=np.float64) / n_slots
    circle = np.stack([np.cos(theta), np.sin(theta)], axis=1) * float(radius)
    private = []
    for _ in range(world.mu.shape[0]):
        basis, _ = np.linalg.qr(rng.normal(size=(dim, 2)), mode="reduced")
        private.append(circle @ basis.T)
    private_sigma = np.stack(private, axis=0)
    frames = world.mu[cabinets] + private_sigma[cabinets, slots]
    _, s_hat = nearest_address(frames, world)
    return int((s_hat == slots).sum())
