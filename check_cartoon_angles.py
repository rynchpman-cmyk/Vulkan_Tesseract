"""Probe angular sensitivity at fixed spatial resolution and slice."""
import json
import sys
import numpy as np
from measure_cartoon_ladder import ROOT, search

if __name__ == "__main__":
    for arg in sys.argv[1:]:
        n = int(arg)
        folder = ROOT / str(n)
        old = json.loads((folder / "outer.json").read_text())
        seed = np.pad(old["45"]["coeff"], (0, 2))
        results = []
        for frame in (45, 38):
            row = search(n, frame, seed, degree=20, iterations=10)
            results.append(row)
            (folder / "angles.json").write_text(json.dumps(results, indent=2, default=float))
            seed = row["coeff"]
