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


def _honeycomb_adjacency(n: int) -> np.ndarray:
    """Periodic 3-regular bipartite honeycomb lattice on `n` sites (n must be even, n >= 6)."""
    if n < 6 or n % 2 != 0:
        raise ValueError(f"honeycomb requires even n >= 6, got {n}")
    n_cells = n // 2
    # Choose (lx, ly) close to sqrt(n_cells) with lx >= 2, ly >= 2 if possible
    lx = int(np.sqrt(n_cells))
    while lx > 1 and n_cells % lx != 0:
        lx -= 1
    ly = n_cells // lx
    if lx < 2 or ly < 2:
        # Handle e.g. n_cells=4 -> 2x2; n_cells=6 -> 2x3; prime n_cells falls back to periodic ladder (3-regular)
        a = np.zeros((n, n), dtype=float)
        for i in range(n_cells):
            u = 2 * i
            v = 2 * i + 1
            a[u, v] = a[v, u] = 1.0
            v_next = 2 * ((i + 1) % n_cells) + 1
            a[u, v_next] = a[v_next, u] = 1.0
            v_skip = 2 * ((i + 2) % n_cells) + 1
            if v_skip != v and v_skip != v_next:
                a[u, v_skip] = a[v_skip, u] = 1.0
        return a
    a = np.zeros((n, n), dtype=float)

    def idx(ix: int, iy: int, sub: int) -> int:
        return 2 * ((ix % lx) * ly + (iy % ly)) + sub

    for ix in range(lx):
        for iy in range(ly):
            u = idx(ix, iy, 0)
            for v in (idx(ix, iy, 1), idx(ix - 1, iy, 1), idx(ix, iy - 1, 1)):
                a[u, v] = a[v, u] = 1.0
    return a


def _kagome_adjacency(n: int) -> np.ndarray:
    """Periodic 4-regular corner-sharing kagome lattice on `n` sites (n divisible by 3, n >= 12)."""
    if n < 12 or n % 3 != 0:
        raise ValueError(f"kagome requires n >= 12 divisible by 3, got {n}")
    n_cells = n // 3
    lx = int(np.sqrt(n_cells))
    while lx > 1 and n_cells % lx != 0:
        lx -= 1
    ly = n_cells // lx
    if lx < 2 or ly < 2:
        raise ValueError(f"kagome unit-cell count {n_cells} cannot form a >=2x2 periodic tiling")
    a = np.zeros((n, n), dtype=float)

    def idx(ix: int, iy: int, sub: int) -> int:
        return 3 * ((ix % lx) * ly + (iy % ly)) + sub

    for ix in range(lx):
        for iy in range(ly):
            s0 = idx(ix, iy, 0)
            s1 = idx(ix, iy, 1)
            s2 = idx(ix, iy, 2)
            # Up-pointing triangle inside cell (ix, iy)
            for u, v in ((s0, s1), (s1, s2), (s2, s0)):
                a[u, v] = a[v, u] = 1.0
            # Down-pointing triangle linking neighboring cells
            s1_nx = idx(ix + 1, iy, 0)
            s2_ny = idx(ix, iy + 1, 0)
            s2_diag = idx(ix - 1, iy + 1, 1)
            for u, v in ((s1, s1_nx), (s2, s2_ny), (s2, s2_diag)):
                a[u, v] = a[v, u] = 1.0
    return a


def adjacency_by_nodes(kind: str, n_nodes: int, seed: int = 42) -> np.ndarray:
    """Build adjacency matrix specified directly by node count `n_nodes` (for matched-size controls)."""
    if n_nodes < 3:
        raise ValueError(f"n_nodes must be >= 3, got {n_nodes}")
    a = np.zeros((n_nodes, n_nodes), dtype=float)

    def edge(i: int, j: int) -> None:
        a[i, j] = a[j, i] = 1.0

    if kind in ("line", "ring"):
        for i in range(n_nodes - 1):
            edge(i, i + 1)
        if kind == "ring":
            edge(n_nodes - 1, 0)
        return a
    if kind == "random_3reg":
        return _random_regular_adjacency(n_nodes, degree=3, seed=seed)
    if kind == "random_4reg":
        return _random_regular_adjacency(n_nodes, degree=4, seed=seed)
    if kind == "honeycomb":
        return _honeycomb_adjacency(n_nodes)
    if kind == "kagome":
        return _kagome_adjacency(n_nodes)
    side = int(round(np.sqrt(n_nodes)))
    if side * side == n_nodes and kind in ("square", "torus"):
        return adjacency(kind, side, seed=seed)
    raise ValueError(f"Unsupported geometry/size combination: kind={kind}, n_nodes={n_nodes}")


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
    elif kind == "random_3reg":
        return _random_regular_adjacency(n, degree=3, seed=seed)
    elif kind == "honeycomb":
        return _honeycomb_adjacency(n)
    elif kind == "kagome":
        return _kagome_adjacency(n)
    else:
        raise ValueError(f"Unsupported geometry: {kind}")
    return a


def site_index(kind: str, side: int, role: str = "interior") -> int:
    """Return a deterministic representative site index for local impurity embedding."""
    if side < 2:
        raise ValueError("grid_side must be at least 2")
    n = side ** 2
    if kind in ("ring", "torus", "random_4reg", "random_3reg", "honeycomb", "kagome"):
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
