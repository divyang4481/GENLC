import unittest
import numpy as np
from genlc.geometry import adjacency, laplacian, neighbor_at_distance, site_index, spectrum

class GeometryTests(unittest.TestCase):
    def test_invariants(self):
        for kind in ("line", "ring", "square", "torus", "random_4reg"):
            a = adjacency(kind, 4)
            l = laplacian(a)
            values = np.linalg.eigvalsh(l)
            np.testing.assert_allclose(l, l.T)
            self.assertGreaterEqual(values.min(), -1e-10)
            self.assertAlmostEqual(values[0], 0)
            self.assertGreater(values[1], 0)
            self.assertAlmostEqual(values.sum(), np.trace(l))
        for kind in ("torus", "random_4reg"):
            a = adjacency(kind, 4, seed=42)
            np.testing.assert_allclose(a.sum(axis=1), 4.0)
            np.testing.assert_allclose(np.diag(a), 0.0)
    def test_analytic(self):
        n = 16
        for kind, factor in (("line", 1), ("ring", 2)):
            expected = np.sort(2 - 2*np.cos(factor*np.pi*np.arange(n)/n))
            actual = spectrum(kind, 4)["eigenvalues"]
            np.testing.assert_allclose(actual, expected, atol=1e-12)
    def test_validation(self):
        with self.assertRaises(ValueError):
            adjacency("unknown", 4)
    def test_neighbor_distance(self):
        for kind in ("line", "ring", "square", "torus", "random_4reg"):
            s0 = site_index(kind, 4, role="interior")
            s1 = neighbor_at_distance(kind, 4, s0, 1, seed=42)
            s2 = neighbor_at_distance(kind, 4, s0, 2, seed=42)
            self.assertNotEqual(s0, s1)
            self.assertNotEqual(s0, s2)
            self.assertNotEqual(s1, s2)
