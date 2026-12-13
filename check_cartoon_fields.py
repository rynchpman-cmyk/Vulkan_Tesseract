"""Independent field comparison at common physical points, no MOTS interpolation."""
import argparse
import json
from pathlib import Path
import numpy as np
from run_cartoon_ladder import ROOT


def stencil(grid_index):
    nodes = np.floor(grid_index).astype(int)[:, None] + np.arange(-2, 4)
    weights = np.ones_like(nodes, dtype=float)
    for j in range(6):
        for k in range(6):
            if j != k:
                weights[:, j] *= (grid_index - nodes[:, k]) / (j - k)
    return nodes, weights


def sample(n, frame, r, z, root=ROOT):
    x = np.load(root / str(n) / f"{frame:03d}.npy").reshape(n, n//2, 31)
    i, wi = stencil(r*n/3 - .5)
    k, wk = stencil((z+1.5)*n/3 - .5)
    assert i.min() >= 0 and k.min() >= 0 and i.max() < n//2 and k.max() < n
    return np.einsum("ij,ik,ijkc->ic", wk, wi, x[k[:, :, None], i[:, None, :]])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    root = parser.parse_args().root
    r, z = np.meshgrid(np.arange(.08, .7, .02), np.arange(-.99, 1, .02))
    mask = np.hypot(r, abs(z)-.39) >= .20
    r, z = r[mask], z[mask]
    results = []
    for f in (0, 35, 40, 45, 75, 125):
        fine = sample(240, f, r, z, root)
        for n in (120, 150, 180, 210):
            delta = sample(n, f, r, z, root) - fine
            rms = np.sqrt(np.average(delta**2, axis=0, weights=r))
            results.append(dict(n=n, t=.004*f, lapse=rms[24], W=rms[18],
                                all_rms=np.sqrt(np.mean(rms**2))))
            print(n, .004*f, rms[24], rms[18], results[-1]['all_rms'])
    (root / "fields.json").write_text(json.dumps(results, indent=2))
