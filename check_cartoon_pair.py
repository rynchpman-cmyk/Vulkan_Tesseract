"""Test for the companion inner MOTS and refine marginal detections."""
import sys
import json
import numpy as np
from measure_cartoon_ladder import ROOT, search


def pair(n):
    folder = ROOT / str(n)
    outer = {int(k): v for k,v in json.loads((folder/"outer.json").read_text()).items()}
    first = min(k for k,v in outer.items() if (v['eigenvalue'] or 0) > 0)
    turn = np.array(outer[first-1]['coeff'])
    results = {}
    for f in sorted(set([first, 45, first+1])):
        if f not in outer:
            outer[f] = search(n, f, outer[first]['coeff'])
        # Reflect the outer root about the previous near-minimum. A slightly
        # smaller monopole gives the inner basin a separate starting point.
        seed = 2*turn - np.array(outer[f]['coeff'])
        seed[0] -= .005
        other = search(n, f, seed)
        results[f] = dict(outer=outer[f], inner=other)
        (folder/"pair.json").write_text(json.dumps(results, indent=2, default=float))


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        pair(int(arg))
