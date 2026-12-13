"""One Vulkan backend per child process, including restart tests."""
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from tesseract_nr.vulkan_ccz4_vacuum import VulkanCCZ4VacuumEvolutionBackend
from tesseract_nr.vulkan_mots import brill_lindquist_puncture_ccz4


def exercise(mode, folder):
    b = VulkanCCZ4VacuumEvolutionBackend(
        (16, 32), lengths=(1., 2.), origins=(0., -1.), cartoon=True, precision=mode,
    )
    dtype = np.float32 if mode == "fp32" else np.float64
    flat = np.zeros((b.points, 31), dtype=dtype)
    flat[:, [0, 4, 8, 18, 24]] = 1
    state = b.initialize(flat)
    for _ in range(10):
        b.step(state, .001)
    assert state.host_reads == 0
    tolerance = 2e-6 if mode == "fp32" else 2e-13
    sample = b.snapshot(state)
    assert sample.ccz4_state.dtype == dtype
    np.testing.assert_allclose(sample.ccz4_state, flat, rtol=0, atol=tolerance)
    expected = {"fp32":1124, "mixed":2128, "fp64":2248}
    assert b.resident_storage_bytes == expected[mode]*b.points
    for old in folder.glob("*.npz"):
        try:
            b.load_checkpoint(old)
        except ValueError as error:
            assert "schema" in str(error)
        else:
            raise AssertionError("accepted another mode's checkpoint")
    initial = brill_lindquist_puncture_ccz4(b)
    assert initial.dtype == dtype
    state = b.initialize(initial)
    for _ in range(5):
        b.step(state, .001)
    path = b.save_checkpoint(state, folder / f"{mode}.npz")
    with np.load(path) as data:
        assert data["ccz4_state"].dtype == dtype
    b.step(state, .001)
    expected = b.snapshot(state).ccz4_state
    restored = b.load_checkpoint(path)
    b.step(restored, .001)
    snap = b.snapshot(restored)
    assert restored.steps == 6
    assert np.all(snap.projection_audit[:, 2] > .5)
    np.testing.assert_allclose(snap.ccz4_state, expected, rtol=0, atol=tolerance)
    print(f"{mode} flat state, storage and restart passed", flush=True)


class PrecisionTests(unittest.TestCase):
    def test_serial_backends(self):
        with tempfile.TemporaryDirectory() as folder:
            for mode in ("fp32", "mixed", "fp64"):
                subprocess.run([sys.executable, __file__, mode, folder], check=True)

    def test_invalid_configuration(self):
        with self.assertRaises(ValueError):
            VulkanCCZ4VacuumEvolutionBackend((16, 16, 16), precision="mixed")
        with self.assertRaises(ValueError):
            VulkanCCZ4VacuumEvolutionBackend((16, 32), cartoon=True, precision="half")


if __name__ == "__main__":
    if len(sys.argv) == 3:
        exercise(sys.argv[1], Path(sys.argv[2]))
    else:
        unittest.main()
