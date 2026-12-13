"""Run the N=120 pulse check in its own Vulkan process."""
import unittest

import numpy as np

from tesseract_nr.vulkan_ccz4_vacuum import VulkanCCZ4VacuumEvolutionBackend
from tesseract_nr.vulkan_mots import brill_lindquist_puncture_ccz4


class CartoonBoundaryTests(unittest.TestCase):
    def test_collision_boundary_pulse(self):
        # Check the raw half-plane before interpolation or constraint masks.
        b = VulkanCCZ4VacuumEvolutionBackend(
            (60, 120), lengths=(1.5, 3.), origins=(0., -1.5), cartoon=True,
        )
        state = b.initialize(brill_lindquist_puncture_ccz4(b))
        for step in range(1, 1001):
            b.step(state, .001)
            if step % 50 == 0:
                data = b.snapshot(state).ccz4_state.reshape(120, 60, 31)
                self.assertTrue(np.isfinite(data).all())
                boundary = np.concatenate((data[:4].reshape(-1, 31),
                                           data[-4:].reshape(-1, 31),
                                           data[:, -4:].reshape(-1, 31)))
                self.assertLess(np.abs(boundary[:, 20]).max(), .02, msg=f"step {step}")
