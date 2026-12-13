"""Volume-weighted vacuum constraint checks on a thin Cartesian FD4 slab."""
import argparse
import json
from pathlib import Path
import numpy as np
from measure_cartoon_ladder import ROOT, load
from tesseract_nr.vulkan_mots import VulkanPunctureMOTSObserver


def check(n, frame, root=ROOT, observer_dtype=np.float32):
    layout, state = load(n, frame, .85, 1.15, slab=True, root=root, observer_dtype=observer_dtype)
    observer = VulkanPunctureMOTSObserver(layout)
    h, m = observer.ccz4.constraints(state)
    # Two nested centred FD4 derivatives need four neighbours on either side.
    # The y=+/-dx/2 pair in a ten-row slab meets that requirement.
    x, y, z = observer.grid.coordinates()
    r = np.hypot(x, y)
    mask = ((abs(y) < 3/n) & (r < .7) & (abs(z) < 1.)
            & (np.hypot(r, abs(z)-.39) >= .20))
    weights = abs(x[mask])
    H = np.sqrt(np.average(h[mask]**2, weights=weights))
    M = np.sqrt(np.average((m[:, mask]**2).sum(axis=0), weights=weights))
    print(n, frame*.004, H, M, flush=True)
    return dict(n=n, t=frame*.004, H=H, M=M)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--observer-fp64", action="store_true")
    args = parser.parse_args()
    root = args.root
    dtype = np.float64 if args.observer_fp64 else np.float32
    filename = "constraints64.json" if args.observer_fp64 else "constraints.json"
    results = []
    for n in (120, 150, 180, 210, 240):
        for f in (0, 35, 40, 45, 75, 125):
            results.append(check(n, f, root, dtype))
            (root / filename).write_text(json.dumps(results, indent=2))
