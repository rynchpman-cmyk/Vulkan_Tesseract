"""CPU tests for the native (rho, z) MOTS finder (tesseract_nr.cartoon_mots)."""

from __future__ import annotations

import unittest

import numpy as np

from tesseract_nr.cartoon_mots import (
    CartoonMOTSFinder, CartoonPlaneSampler, brill_lindquist_plane, plane_state_from_ccz4,
)
from tesseract_nr.kkt_horizon import DirectBrillLindquistMOTSFinder
from tesseract_nr.vulkan_mots import _parameters

SEP = 0.76


def bl_psi(p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """psi and grad psi of equal-mass Brill-Lindquist data (total bare mass 1)."""
    psi = np.ones(len(p))
    grad = np.zeros_like(p)
    for zc in (0.5 * SEP, -0.5 * SEP):
        d = p - np.array([0.0, 0.0, zc])
        r = np.linalg.norm(d, axis=1)
        psi += 0.25 / r
        grad += -0.25 * d / r[:, None] ** 3
    return psi, grad


def plane(n: int):
    data = brill_lindquist_plane(n, 3.0, SEP)
    return plane_state_from_ccz4(data["ccz4_state"], data["shape"], data["lengths"], data["origins"])


class SamplerTests(unittest.TestCase):
    def test_metric_and_connection_off_plane_match_analytic(self):
        rng = np.random.default_rng(3)
        r = rng.uniform(0.3, 0.6, 400)
        th = np.arccos(rng.uniform(-1, 1, 400))
        ph = rng.uniform(-np.pi, np.pi, 400)  # all azimuths: rotation and parity are exercised
        pts = np.stack([r * np.sin(th) * np.cos(ph), r * np.sin(th) * np.sin(ph), r * np.cos(th)], 1)
        # Horizons stay well clear of the punctures (z = +/- SEP/2), where psi diverges.
        far = np.min([np.linalg.norm(pts - [0, 0, zc], axis=1) for zc in (0.5 * SEP, -0.5 * SEP)], axis=0) > 0.25
        pts = pts[far]
        psi, g = bl_psi(pts)
        h_exact = (psi ** 4)[None, None] * np.eye(3)[:, :, None]
        d = np.eye(3)
        conn_exact = 2 / psi * (np.einsum("ki,nj->kijn", d, g) + np.einsum("kj,ni->kijn", d, g)
                                - np.einsum("ij,nk->kijn", d, g))
        h_err, c_err = [], []
        for n in (96, 192):
            s = CartoonPlaneSampler(plane(n))
            h = s.sample(s.plane.h, pts)
            c = s.sample(s.plane.connection, pts)
            # Conformally flat: exact tensor structure at every azimuth.
            self.assertLess(float(np.abs(h - np.einsum("ij,n->ijn", np.eye(3), h[0, 0])).max()), 1e-12)
            h_err.append(np.abs(h - h_exact).max() / np.abs(h_exact).max())
            c_err.append(np.abs(c - conn_exact).max() / np.abs(conn_exact).max())
        # Sixth-order interpolation of h, fourth-order differences in the connection.
        self.assertGreater(h_err[0] / h_err[1], 40.0)
        self.assertGreater(c_err[0] / c_err[1], 12.0)
        self.assertLess(h_err[1], 1e-5)
        self.assertLess(c_err[1], 5e-4)


class FinderTests(unittest.TestCase):
    def test_outer_horizon_matches_exact_solution(self):
        st = plane(144)
        params = _parameters(CartoonPlaneSampler(st), 16, True, 1e-10, 200)
        exact = DirectBrillLindquistMOTSFinder(params).find(SEP, 0.6)
        found = CartoonMOTSFinder(params).find(st, 0.6, (0.0, 0.0, 0.0), exact.coefficients)
        self.assertTrue(found.found)
        self.assertLess(abs(found.area / exact.area - 1), 1e-5)
        self.assertLess(np.abs(found.coefficients - exact.coefficients).max(), 5e-3)


if __name__ == "__main__":
    unittest.main()
