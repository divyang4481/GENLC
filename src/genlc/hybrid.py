"""Dimensionless one-excitation model, not a microscopic nuclear model."""
import numpy as np

def hamiltonian(frequencies, couplings) -> np.ndarray:
    f = np.asarray(frequencies, dtype=float)
    g = np.asarray(couplings, dtype=float)
    if f.shape != (3,) or g.shape != (3,) or not np.isfinite(f).all() or not np.isfinite(g).all():
        raise ValueError("Expected three finite frequencies and three finite couplings")
    en, ep, np_ = g
    return np.array([[f[0], en, ep], [en, f[1], np_], [ep, np_, f[2]]])

def eigenmodes(frequencies, couplings) -> dict:
    h = hamiltonian(frequencies, couplings)
    vals, vecs = np.linalg.eigh(h)
    weights = np.abs(vecs.T) ** 2
    participation = 27 * np.prod(weights, axis=1)
    return {"eigenvalues": vals.tolist(), "weights": weights.tolist(),
            "p3": participation.tolist(),
            "residual": float(np.linalg.norm(h @ vecs - vecs * vals)),
            "orthogonality_error": float(np.linalg.norm(vecs.T @ vecs - np.eye(3)))}
