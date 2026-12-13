"""CPU regression tests for the initial rate expansion and ghost timing."""
import unittest
import numpy as np
from gcib_driver import band_time, initial_coefficients


class DriverTests(unittest.TestCase):
    def test_coupled_coefficients(self):
        # u' = A u. The first three rate coefficients are exact for linear F.
        matrix = np.array([[0., 2.], [-1., -.5]])
        u = np.array([1., .7])
        a,j,q = initial_coefficients(lambda v: matrix @ v, u)
        np.testing.assert_allclose(a,matrix@u)
        np.testing.assert_allclose(j,matrix@a)
        np.testing.assert_allclose(q,.5*matrix@j,atol=1e-9)

    def test_nonlinear_rate(self):
        # u' = u^2 gives u(t) = 1/(1-t) for initial value 1.
        a,j,q = initial_coefficients(np.square, np.array([1.]))
        np.testing.assert_allclose([a[0],j[0],q[0]],[1,2,3],atol=5e-6)

    def test_rk_output_sampling(self):
        frames = 169
        self.assertEqual(band_time(0,frames),(0,0.))
        for step in range(4*(frames-1)):
            for k,phase in enumerate((1.,.5,1.)):
                first,x = band_time(3*step+k+1,frames)
                self.assertGreaterEqual(first,0)
                self.assertLess(first+3,frames)
                self.assertEqual(4*(first+x),step+phase)
                self.assertTrue(0<=x<=3)


if __name__=='__main__':
    unittest.main()
