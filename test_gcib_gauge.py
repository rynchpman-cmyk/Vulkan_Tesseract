"""Analytic checks for the sign, normal split, axis parity."""
import unittest

import numpy as np

from gcib_gauge import Sphere, characteristics


class GaugeTests(unittest.TestCase):
    def setUp(self):
        self.s = s = Sphere(96)
        self.p = np.flatnonzero((s.r >= s.radius) & (s.r < s.radius + 2*s.h))
        self.normal = np.column_stack((s.x, 0*s.z, s.z))/s.r[:, None]
        self.u = np.zeros((len(s.r), 31))

    def test_incoming_longitudinal(self):
        # beta = (x,0,z), d_r beta = n. A wave moving to increasing r
        # has B = -c_L d_r beta, so the outgoing combination vanishes.
        u, s, p = self.u, self.s, self.p
        u[:, 25], u[:, 27] = s.x, s.z
        u[:, 28:31] = -np.sqrt(4/3)*self.normal
        wi, wo = characteristics(s, p, u)
        np.testing.assert_allclose(wi, 2*u[p, 28:31], atol=2e-14)
        np.testing.assert_allclose(wo, 0, atol=2e-14)
        self.assertTrue((p % (s.n//2) == 0).any())

    def test_outgoing_transverse(self):
        u, s, p = self.u, self.s, self.p
        u[:, 26] = s.x
        u[:, 29] = self.normal[:, 0]
        wi, wo = characteristics(s, p, u)
        np.testing.assert_allclose(wi, 0, atol=2e-14)
        np.testing.assert_allclose(wo, 2*u[p, 28:31], atol=2e-14)

    def test_constant_z_shift(self):
        self.u[:, 27] = 2
        np.testing.assert_allclose(characteristics(self.s, self.p, self.u), 0, atol=2e-14)


if __name__ == '__main__':
    unittest.main()
