"""Measure common MOTS on aligned snapshots using the Cartesian FD4 observer."""
import argparse
from dataclasses import replace
import json
import numpy as np

from run_cartoon_ladder import ROOT
from tesseract_nr.cartoon import reconstruct, observer_layout
from tesseract_nr.vulkan_ccz4_vacuum import VulkanCCZ4VacuumEvolutionSnapshot
from tesseract_nr.vulkan_mots import (
    VulkanCCZ4Layout, VulkanPunctureMOTSObserver, VulkanPunctureMOTSParameters,
    unpack_ccz4_state,
)


def load(n, frame, width=.55, height=1.1, slab=False, root=ROOT, observer_dtype=None):
    # Only the centred patch needed by the surfaces. Preserve the original
    # Cartesian cell centres, z extent of the search and FD4 stencil padding.
    dx = 3/n
    nr = int(np.ceil(width/dx))
    nz = int(np.ceil(height/dx))
    shape = (2*nr, 10 if slab else 2*nr, 2*nz)
    layout = VulkanCCZ4Layout(shape, tuple(k*dx for k in shape))
    raw = np.load(root / str(n) / f"{frame:03d}.npy").reshape(n, n//2, 31)
    raw = raw[n//2-nz:n//2+nz].reshape(-1, 31)
    snap = VulkanCCZ4VacuumEvolutionSnapshot(
        raw, None, (n//2, 1, 2*nz), (1.5, 1., 2*nz*dx), (0., -.5, -nz*dx),
        4, frame*.004, frame*n//30,
    )
    return layout, unpack_ccz4_state(reconstruct(snap, layout, dtype=observer_dtype).ccz4_state,
                                      layout, time=snap.time)


def search(n, frame, seed, degree=16, iterations=12, root=ROOT, observer_dtype=None):
    layout, state = load(n, frame, root=root, observer_dtype=observer_dtype)
    obs = VulkanPunctureMOTSObserver(layout, VulkanPunctureMOTSParameters(
        maximum_degree=degree, maximum_iterations=iterations, expansion_tolerance=1.e-7,
        track_individual=False, compute_constraints=False,
    ))
    finder = obs.common.finder
    finder.parameters = replace(finder.parameters, maximum_radius=.46*min(observer_layout(n,3.).lengths))
    adm = obs.ccz4.to_adm(state)
    result = finder.find(adm, .44, initial_coefficients=seed)
    stab = finder.normal_stability(adm, result) if result.found else None
    mode = stab.principal_eigenvalue if stab and stab.valid else None
    cells = result.coordinate_radius_mean * n/3
    row = dict(n=n, frame=frame, t=frame*.004, found=result.found,
               reason=result.reason, residual=result.spectral_residual_norm,
               area=result.area, radius=result.coordinate_radius_mean, cells=cells,
               coeff=result.coefficients.tolist(),
               eigenvalue=mode.real if mode is not None else None,
               qualified=bool(mode is not None and mode.real >= .005
                              and abs(mode.imag) <= .005 and cells >= 16))
    print(n, frame, row['t'], result.reason, row['residual'], row['area'],
          row['eigenvalue'], cells, flush=True)
    return row


def ladder(n):
    path = ROOT / str(n) / "outer.json"
    rows = {}
    seed = np.zeros(9)
    seed[:3] = [-.835, .718, .013]
    def sample(f, guess):
        row = search(n, f, guess)
        rows[f] = row
        path.write_text(json.dumps(rows, indent=2, sort_keys=True, default=float))
        return row['eigenvalue'] is not None and row['eigenvalue'] > 0
    assert sample(125, seed)
    high = 125
    for f in (115, 105, 95, 85, 75, 65, 55, 45, 35, 25, 15, 5, 0):
        if sample(f, rows[high]['coeff']):
            high = f
        else:
            low = f
            break
    else:
        raise ValueError("outer surface present at initial time")
    while high-low > 1:
        f = (high+low)//2
        if sample(f, rows[high]['coeff']):
            high = f
        else:
            low = f
    print('bracket', n, low, high, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("resolutions", nargs="*", type=int, default=[120, 150, 180])
    for resolution in parser.parse_args().resolutions:
        ladder(resolution)
