"""Vulkan tests for folded, cell-centred axisymmetric vacuum evolution."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from tesseract_nr.cartoon import observer_layout, reconstruct
from tesseract_nr.vulkan_ccz4_vacuum import VulkanCCZ4VacuumEvolutionBackend
from tesseract_nr.vulkan_mots import brill_lindquist_puncture_ccz4


class CartoonTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.b = VulkanCCZ4VacuumEvolutionBackend(
            (16, 32), lengths=(1., 2.), origins=(0., -1.), cartoon=True,
        )

    def test_analytic_derivatives(self):
        b = self.b
        module = b.spy.Module.load_from_file(
            b.device, str(Path(__file__).with_name("test_cartoon.slang").resolve())
        )
        errors = []
        for n in (8, 16, 32):
            r = (np.arange(2*n*n) % n + .5) / n
            u = np.zeros((len(r), 31), np.float32)
            u[:, 25] = r**3
            u[:, 0] = u[:, 24] = r*r
            u[:, 18] = r**6
            result = b.spy.Tensor.empty(b.device, shape=(len(r), 7), dtype=b.module.float)
            module.cartoonProbe(point=b.spy.grid(shape=(len(r),)), nx=n, nz=2*n,
                                ih=float(n), state=b.spy.Tensor.from_numpy(b.device, u),
                                result=result)
            values = result.to_numpy()[n:2*n-1]
            x = r[n:2*n-1]
            expected = np.stack([x*x, x, 2+0*x, 2*x, 2*x, 6*x], axis=1)
            np.testing.assert_allclose(values[:, :6], expected, atol=2e-4)
            k = n//2
            errors.append(np.max(abs(values[:k, 6] - 6*x[:k]**5)))
        self.assertGreater(min(errors[0]/errors[1], errors[1]/errors[2]), 10)

    def test_flat_and_restart(self):
        b = self.b
        u = np.zeros((b.points, 31), np.float32)
        u[:, [0, 4, 8, 18, 24]] = 1
        s = b.initialize(u)
        for _ in range(10):
            b.step(s, .001)
        np.testing.assert_allclose(b.snapshot(s).ccz4_state, u, atol=1e-6)
        s = b.initialize(brill_lindquist_puncture_ccz4(b))
        b.step(s, .001)
        with TemporaryDirectory() as tmp:
            path = b.save_checkpoint(s, Path(tmp) / "test.npz")
            b.step(s, .001)
            expected = b.snapshot(s).ccz4_state
            restored = b.load_checkpoint(path)
            b.step(restored, .001)
            self.assertEqual(restored.steps, 2)
            np.testing.assert_allclose(b.snapshot(restored).ccz4_state, expected, atol=2e-6)

    def test_cartesian_rotation(self):
        b = self.b
        u = np.zeros((b.points, 31), np.float32)
        r = (np.arange(b.points) % 16 + .5) / 16
        u[:, 0] = u[:, 4] = u[:, 8] = u[:, 18] = u[:, 24] = 1
        u[:, 25] = r
        u[:, 9] = r*r
        u[:, 17] = -r*r
        snap = b.snapshot(b.initialize(u))
        layout = observer_layout(32, 2.)
        side = layout.shape[0]
        v = reconstruct(snap, layout).ccz4_state.reshape(32, side, side, 31)[0]
        x, y = np.meshgrid(*[(np.arange(side)+.5-side/2)/16]*2)
        for j, target in ((25, x), (26, y), (9, x*x), (10, x*y), (13, y*y)):
            np.testing.assert_allclose(v[:, :, j], target, atol=1e-6)


    def test_single_puncture_reflection(self):
        b = self.b
        u = np.zeros((b.points, 31), np.float32)
        r = (np.arange(b.points) % 16 + .5) / 16
        z = (np.arange(b.points) // 16 + .5) / 16 - 1
        u[:, [0, 4, 8]] = 1
        u[:, 18] = u[:, 24] = (1 + .5 / np.hypot(r, z)) ** -2
        state = b.initialize(u)
        for _ in range(50):
            b.step(state, .0025)
        self.assertEqual(state.host_reads, 0)
        data = b.snapshot(state).ccz4_state.reshape(32, 16, 31)
        self.assertTrue(np.isfinite(data).all())
        self.assertGreater(data[:, :, 24].min(), 0)
        np.testing.assert_allclose(data[:, :, 24], data[::-1, :, 24], atol=1e-5)
        np.testing.assert_allclose(data[:, :, 27], -data[::-1, :, 27], atol=1e-5)

    def test_stationary_monopole_boundary_rates(self):
        # psi = 1 + M/(2r) has zero Sommerfeld residual. In the initial
        # time-symmetric slice W and alpha have zero bulk time derivatives.
        b = self.b
        i = np.arange(b.points)
        r = np.hypot((i % 16 + .5)/16, (i // 16 + .5)/16 - 1)
        u = np.zeros((b.points, 31), np.float32)
        u[:, [0, 4, 8]] = 1
        u[:, 18] = u[:, 24] = (1 + .5/r) ** -2
        state = b.initialize(u)
        b._evaluate_rhs(state.tensor)
        edge = (i % 16 == 15) | (i // 16 == 0) | (i // 16 == 31)
        rates = b._rhs.to_numpy()[edge][:, [18, 24]]
        np.testing.assert_allclose(rates, 0, atol=2e-4)
