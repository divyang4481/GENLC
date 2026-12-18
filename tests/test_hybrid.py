import unittest
import numpy as np
from genlc.hybrid import hamiltonian, eigenmodes

class HybridTests(unittest.TestCase):
    def test_invariants(self):
        f, g = [1.15,1,1.1], [.25,.4,.12]
        h = hamiltonian(f,g)
        r = eigenmodes(f,g)
        np.testing.assert_allclose(h,h.T)
        np.testing.assert_allclose(np.sum(r["weights"], axis=1), 1)
        self.assertLess(r["residual"], 1e-12)
        self.assertLess(r["orthogonality_error"], 1e-12)
        self.assertTrue(all(-1e-12 <= p <= 1+1e-12 for p in r["p3"]))
    def test_decoupled(self):
        f=[1.15,1,1.1]
        r=eigenmodes(f,[0,0,0])
        np.testing.assert_allclose(r["eigenvalues"],sorted(f))
        np.testing.assert_allclose(r["p3"],0)
    def test_pair_only(self):
        for coupling in ([.25,0,0],[0,.4,0],[0,0,.12]):
            np.testing.assert_allclose(eigenmodes([1.15,1,1.1],coupling)["p3"],0,atol=1e-12)
    def test_validation(self):
        with self.assertRaises(ValueError):
            hamiltonian([1,2],[0,0,0])
