"""CPU regressions for the static experiment. No Vulkan device is opened."""
import unittest

import numpy as np

from gcib_static import Sphere
from gcib_wave import wave


class StaticTests(unittest.TestCase):
    def test_stencil_coverage(self):
        for n in (96, 144, 192):
            s = Sphere(n)
            assert not s.inside[s.donor].any()
            deep = s.inside.copy()
            deep[s.ghost] = False
            # Repeated first differences and cross derivatives, axis included.
            active = (~s.inside).reshape(n, -1)
            halo = np.pad(deep.reshape(n, -1), 4, mode='symmetric')
            for i in range(-4, 5):
                for j in range(-4, 5):
                    if abs(i)+abs(j) <= 4:
                        self.assertFalse(halo[4+i:4+i+n, 4+j:4+j+n//2][active].any())

    def test_tensor(self):
        s = Sphere(144)
        q = np.stack((s.x, np.zeros_like(s.x), s.z), axis=1)
        t = q[:, :, None]*q[:, None, :]*(1+s.z**3)[:, None, None]
        t -= np.eye(3)*np.trace(t, axis1=1, axis2=2)[:, None, None]/3
        u = t.copy()
        u[s.inside] = np.nan
        s.fill(u)
        np.testing.assert_allclose(u[s.ghost], t[s.ghost], atol=1e-11, rtol=0)
        self.assertLess(abs(np.trace(u[s.ghost], axis1=1, axis2=2)).max(), 1e-11)
        np.testing.assert_array_equal(u[~s.inside], t[~s.inside])

    def test_reflection(self):
        rows = [wave(n) for n in (96, 144)]
        self.assertLess(rows[1]['relative'], rows[0]['relative'])
        for row in rows:
            self.assertLess(abs(row['reflected']-1), .01)
            self.assertLess(row['peak'], 3)


if __name__ == '__main__':
    unittest.main()
