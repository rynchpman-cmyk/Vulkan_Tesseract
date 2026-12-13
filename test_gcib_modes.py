"""Analytic parity and low multipole checks. No GPU required."""
import unittest

import numpy as np

from gcib_modes import Sphere, operators


class ModalTests(unittest.TestCase):
    def test_angular_reproduction(self):
        for n in (96, 144, 192):
            s = Sphere(n)
            d = (s.r-s.radius)/s.h
            band = np.flatnonzero((d >= 0) & (d < 2))
            donors = np.flatnonzero((d >= 0) & (d < 6))
            mu = s.z/s.r
            p2 = (3*mu**2-1)/2
            for src, dst in ((band,band), (donors,s.ghost)):
                even, odd = operators(s,src,dst,2,4)
                for j in range(3):
                    for matrix, v in ((even, p2), (even, mu*p2), (odd, s.x/s.r*p2)):
                        f = d**j*v
                        np.testing.assert_allclose(matrix@f[src],f[dst],atol=1e-10,rtol=0)
                if src is dst:
                    for matrix in (even,odd):
                        np.testing.assert_allclose(matrix@matrix,matrix,atol=1e-12,rtol=0)


if __name__ == '__main__':
    unittest.main()
