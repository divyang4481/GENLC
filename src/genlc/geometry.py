"""Unit-weight abstract graph baselines, not physical phonon spectra."""
import numpy as np


def _random_regular_adjacency(n: int, degree: int, seed: int) -> np.ndarray:
    """Construct a deterministic connected simple d-regular graph via configuration model."""
    if degree >= n or (n * degree) % 2 != 0:
        raise ValueError(f"Cannot build {degree}-regular simple graph on {n} nodes")
    rng = np.random.default_rng(seed)
    stubs = np.repeat(np.arange(n), degree)
    for _ in range(10000):
        perm = rng.permutation(stubs)
        pairs = perm.reshape(-1, 2)
        if np.any(pairs[:, 0] == pairs[:, 1]):
            continue
        a = np.zeros((n, n))
        valid = True
        for u, v in pairs:
            if a[u, v] != 0:
                valid = False
                break
            a[u, v] = a[v, u] = 1.0
        if not valid:
            continue
        # Verify connectivity via algebraic connectivity (lambda_1 > 0)
        evals = np.linalg.eigvalsh(laplacian(a))
        if evals[1] > 1e-10:
            return a
    raise RuntimeError(f"Failed to sample connected {degree}-regular graph for n={n}, seed={seed}")


def adjacency(kind: str, side: int, seed: int = 42) -> np.ndarray:
    if side < 2:
        raise ValueError("grid_side must be at least 2")
    n = side ** 2
    a = np.zeros((n, n))

    def edge(i, j):
        a[i, j] = a[j, i] = 1

    if kind in ("line", "ring"):
        for i in range(n - 1):
            edge(i, i + 1)
        if kind == "ring":
            edge(n - 1, 0)
    elif kind == "square":
        for i in range(side):
            for j in range(side):
                v = i * side + j
                if j + 1 < side:
                    edge(v, v + 1)
                if i + 1 < side:
                    edge(v, v + side)
    elif kind == "torus":
        if side < 3:
            raise ValueError("torus requires grid_side >= 3 for simple 4-regular connectivity")
        for i in range(side):
            for j in range(side):
                v = i * side + j
                edge(v, i * side + (j + 1) % side)
                edge(v, ((i + 1) % side) * side + j)
    elif kind == "random_4reg":
        return _random_regular_adjacency(n, degree=4, seed=seed)
    else:
        raise ValueError(f"Unsupported geometry: {kind}")
    return a


def site_index(kind: str, side: int, role: str = "interior") -> int:
    """Return a deterministic representative site index for local impurity embedding."""
    if side < 2:
        raise ValueError("grid_side must be at least 2")
    n = side ** 2
    if kind in ("ring", "torus", "random_4reg"):
        return 0
    if kind == "line":
        if role == "corner":
            return 0
        if role == "edge":
            return 1
        if role == "interior":
            return n // 2
    elif kind == "square":
        if role == "corner":
            return 0
        if role == "edge":
            return side // 2
        if role == "interior":
            return (side // 2) * side + (side // 2)
    raise ValueError(f"Unsupported geometry/role combination: {kind}, {role}")


def laplacian(a: np.ndarray) -> np.ndarray:
    return np.diag(a.sum(axis=1)) - a


def neighbor_at_distance(kind: str, side: int, start: int, dist: int, seed: int = 42) -> int:
    """Deterministically return the lowest-index node at exact shortest-path distance `dist` from `start`."""
    if dist < 0:
        raise ValueError("dist must be non-negative")
    a = adjacency(kind, side, seed=seed)
    n = len(a)
    if not (0 <= start < n):
        raise ValueError(f"start index {start} out of range [0, {n})")
    if dist == 0:
        return int(start)
    visited = {start}
    frontier = [start]
    for _ in range(dist):
        next_frontier = []
        for u in frontier:
            for v in np.flatnonzero(a[u] > 0):
                vi = int(v)
                if vi not in visited:
                    visited.add(vi)
                    next_frontier.append(vi)
        frontier = sorted(next_frontier)
        if not frontier:
            raise ValueError(f"No node at distance {dist} from {start} in {kind} (side={side})")
    return int(frontier[0])


def spectrum(kind: str, side: int, seed: int = 42) -> dict:
    a = adjacency(kind, side, seed=seed)
    values = np.linalg.eigvalsh(laplacian(a))
    return {"nodes": int(len(a)), "mean_degree": float(a.sum(axis=1).mean()),
            "spectral_gap": float(values[1]), "eigenvalues": values.tolist()}
