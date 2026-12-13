"""Cross-check precision ladders using fixed physical masks and matched slices.

Run after run_cartoon_ladder.py --precision fp64 (or mixed).
This diagnostic is CPU-only. The FP32 horizon fits supply initial guesses.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from check_cartoon_constraints import check
from measure_cartoon_ladder import ROOT, search

GRIDS = (120, 150, 180, 210, 240)
FRAMES = (0, 35, 40, 45, 75, 125)


def verify(root):
    rows = []
    for n in GRIDS:
        for f in FRAMES:
            rows.append(check(n, f, root, np.float64))
        if n in (120, 240):
            folder = root / str(n)
            original = json.loads((ROOT / str(n) / "outer.json").read_text())
            surfaces = [
                search(n, f, original[str(f)]["coeff"], root=root, observer_dtype=np.float64)
                for f in (45, 125)
            ]
            if not all(row["found"] and (row["eigenvalue"] or 0) > 0 for row in surfaces):
                raise RuntimeError(f"outer MOTS not confirmed at N={n}")
            (folder / "spot.json").write_text(json.dumps(surfaces, indent=2, default=float))
    (root / "constraints64.json").write_text(json.dumps(rows, indent=2, allow_nan=False))


def orders(rows):
    output = []
    for f in FRAMES:
        subset = sorted((r for r in rows if r["t"] == .004*f), key=lambda r:r["n"])
        if [r["n"] for r in subset] != list(GRIDS):
            raise ValueError("Incomplete or duplicate grid samples")
        row = {"t": .004*f}
        for key in ("H", "M"):
            values = np.array([r[key] for r in subset])
            if not np.isfinite(values).all():
                raise ValueError("Non-finite constraints")
            if f == 0 and key == "M":
                continue  # time-symmetric data
            row[key] = float(-np.polyfit(np.log(GRIDS), np.log(values), 1)[0])
            row[key+"_decreasing"] = bool((np.diff(values) < 0).all())
        output.append(row)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--precision", choices=("mixed", "fp64"), default="fp64")
    parser.add_argument("--summarize-only", action="store_true")
    args = parser.parse_args()
    root = Path("runs") / f"cartoon_{args.precision}"
    if not args.summarize_only:
        verify(root)
    summary = orders(json.loads((root/"constraints64.json").read_text()))
    text = json.dumps(summary, indent=2, allow_nan=False)
    (root / "orders.json").write_text(text)
    print(text)
