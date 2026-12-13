"""Compare vacuum solvers at t=0.03 in the same smooth physical region."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from tesseract_nr.cartoon import observer_layout, reconstruct
from tesseract_nr.vulkan_ccz4_vacuum import VulkanCCZ4VacuumEvolutionBackend
from tesseract_nr.vulkan_mots import (
    VulkanPunctureMOTSObserver, VulkanPunctureMOTSParameters,
    brill_lindquist_puncture_ccz4,
)


def evolve(n, cartoon):
    # Wait for the worker and its Vulkan device to exit before the next run.
    with ProcessPoolExecutor(max_workers=1, mp_context=get_context("spawn")) as worker:
        return worker.submit(_evolve, n, cartoon).result()


def _evolve(n, cartoon):
    backend = VulkanCCZ4VacuumEvolutionBackend(
        (n // 2, n) if cartoon else (n,) * 3,
        lengths=(1.5, 3.) if cartoon else (3.,) * 3,
        origins=(0., -1.5) if cartoon else None, cartoon=cartoon,
    )
    state = backend.initialize(brill_lindquist_puncture_ccz4(backend))
    backend.step(state, .12 / n)
    backend.snapshot(state)
    start = perf_counter()
    for _ in range(1, n // 4):
        backend.step(state, .12 / n)
    snap = backend.snapshot(state)
    print(f"N={n} cartoon={cartoon} warm steps + readback {perf_counter()-start:.4f}s")
    return snap


def compare(n, reference=None):
    layout = observer_layout(n, 3.)
    side = layout.shape[0]
    cut = (n - side) // 2
    ref = evolve(n, False).ccz4_state if reference is None else np.load(reference)
    ref = ref.reshape(n, n, n, 31)[:, cut:-cut, cut:-cut].reshape(-1, 31)
    ct = reconstruct(evolve(n, True), layout).ccz4_state
    z, y, x = np.meshgrid(*[(np.arange(k) + .5 - k/2) * 3/n
                            for k in (n, side, side)], indexing="ij")
    radius2 = x*x + y*y
    mask = ((radius2 < .7**2) & (abs(z) < .85)
            & (radius2 + (abs(z) - .39)**2 > .35**2)).ravel()
    diff = ct[mask].astype(float) - ref[mask]
    if not np.all(np.isfinite(diff)):
        raise FloatingPointError("non-finite comparison")
    result = {"N": n, "time": .03, "rms_all": np.sqrt(np.mean(diff**2)),
              "rms_lapse": np.sqrt(np.mean(diff[:, 24]**2)),
              "max_abs": np.max(abs(diff))}
    for name, data in (("reference", ref), ("cartoon", ct)):
        observer = VulkanPunctureMOTSObserver(layout, VulkanPunctureMOTSParameters(
            track_individual=False, maximum_degree=4, maximum_iterations=10,
            compute_constraints=True, mask_cells=.35*n/3, boundary_mask_cells=.38*n/3,
        ))
        obs = observer.observe_packed(data, time=.03, steps=n//4)
        result[name] = dict(separation=obs["coordinate_separation"],
                            H=obs["constraints"]["hamiltonian_l2_interior"],
                            M=obs["constraints"]["momentum_l2_interior"],
                            horizons=[key for key, val in obs["common_classified"].items()
                                      if key.startswith("common_") and val is not None])
    print(json.dumps(result), flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("runs/cartoon_comparison.json"))
    args = parser.parse_args()
    rows = [compare(n) for n in (32, 48, 64)]
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(rows, indent=2) + "\n")
