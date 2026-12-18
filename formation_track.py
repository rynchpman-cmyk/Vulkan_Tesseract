r"""Track both common-horizon branches backwards in time through saved frames.

CPU only: reads raw Cartoon frames (run_vulkan_puncture_mots.py --frame-cadence,
optionally --frame-window), reconstructs each onto the Cartesian observer patch
and runs the campaign's own MOTS observer on them in *reverse* time order. Both
branches exist well after formation, so continuation from late times follows
the outer and inner branches down to the fold at t*, where the forward tracker
has nothing to continue from.

  .venv-slang\Scripts\python formation_track.py runs/formation/n120 --tolerance 1e-6

Writes <run>/formation.json (schema forgeplotlib.formation.v1).
"""

from __future__ import annotations

import argparse
import json
import sys
import time as clock
from pathlib import Path

import numpy as np

from tesseract_nr.cartoon import observer_layout, reconstruct
from tesseract_nr.vulkan_ccz4_vacuum import VulkanCCZ4VacuumEvolutionSnapshot
from tesseract_nr.vulkan_mots import VulkanPunctureMOTSObserver, VulkanPunctureMOTSParameters

BRANCHES = ("common_outer", "common_inner")


def load_frame(path: Path) -> VulkanCCZ4VacuumEvolutionSnapshot:
    with np.load(path, allow_pickle=False) as z:
        state = np.asarray(z["ccz4_state"], np.float64)
        audit = np.zeros((state.shape[0], 3))
        audit[:, 2] = 1.0  # frames are saved from valid states; audit is not stored
        return VulkanCCZ4VacuumEvolutionSnapshot(
            ccz4_state=state, projection_audit=audit,
            shape=tuple(int(v) for v in z["shape"]), lengths=tuple(float(v) for v in z["lengths"]),
            origins=tuple(float(v) for v in z["origins"]), derivative_order=int(z["derivative_order"]),
            time=float(z["time"]), steps=int(z["steps"]))


def branch_summary(value: dict) -> dict:
    stab = value.get("normal_stability") or {}
    keep = ("found", "area", "irreducible_mass", "coordinate_radius_mean", "coordinate_radius_minimum",
            "coordinate_radius_maximum", "rms_expansion", "maximum_expansion", "iterations", "reason",
            "spectral_residual_norm", "response_condition_number")
    out = {k: value.get(k) for k in keep}
    out["coefficients"] = value.get("coefficients")
    out["modes"] = value.get("modes")
    out["center"] = value.get("center")
    out["lambda0"] = stab.get("principal_eigenvalue_real")
    out["stability_valid"] = stab.get("valid")
    return out


class NativeTracker:
    """Backward continuation with the native (rho, z) finder.

    Same rules as the campaign observer: both branches share the puncture
    midpoint as centre, each continues from its last solution, and a branch
    lost while the other survives is re-seeded from the survivor, offset by
    --split in log radius on the side its stability sign says it belongs.
    Output records use the campaign observer's field names.
    """

    def __init__(self, a, seeds: dict[str, np.ndarray]) -> None:
        self.a = a
        self.seeds = dict(seeds)
        self.finder = None

    def observe(self, snap) -> dict:
        from tesseract_nr.cartoon_mots import (CartoonMOTSFinder, CartoonPlaneSampler, plane_state_from_ccz4,
                                               puncture_centers_plane)
        from tesseract_nr.vulkan_mots import _parameters
        plane = plane_state_from_ccz4(snap.ccz4_state, snap.shape, snap.lengths, snap.origins, snap.time)
        if self.finder is None:
            self.finder = CartoonMOTSFinder(_parameters(CartoonPlaneSampler(plane), self.a.degree, True,
                                                        self.a.tolerance, self.a.iterations))
        lower, upper = puncture_centers_plane(plane)
        centre = (0.0, 0.0, 0.5 * (lower + upper))
        out, found = {}, {}
        for b, r0 in (("common_outer", 0.58), ("common_inner", 0.32)):
            res = self.finder.find(plane, r0, centre, self.seeds.get(b))
            if not res.found:
                out[b] = None
                continue
            stab = self.finder.normal_stability(plane, res)
            self.seeds[b] = res.coefficients.copy()
            d = res.diagnostics()
            d["normal_stability"] = {"principal_eigenvalue_real": float(stab.principal_eigenvalue.real),
                                     "valid": bool(stab.valid)}
            out[b] = d
            found[b] = res
        if len(found) == 1:  # re-seed the lost branch from the survivor
            (name, res), = found.items()
            other = "common_inner" if name == "common_outer" else "common_outer"
            seed = res.coefficients.copy()
            seed[0] += self.a.split if other == "common_outer" else -self.a.split
            self.seeds[other] = seed
        return out


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run", type=Path)
    p.add_argument("--tolerance", type=float, default=1e-6, help="expansion tolerance (campaign default 5e-4)")
    p.add_argument("--iterations", type=int, default=200)
    p.add_argument("--degree", type=int, default=16)
    p.add_argument("--split", type=float, default=0.02,
                   help="log-radius offset used to re-seed a lost branch from the surviving one")
    p.add_argument("--every", type=int, default=1, help="use every k-th frame")
    p.add_argument("--out", type=Path, help="output file (default <run>/formation.json)")
    p.add_argument("--t-min", type=float, default=0.0)
    p.add_argument("--t-max", type=float, default=float("inf"), help="start from the latest frame at or below this time")
    p.add_argument("--seed-from", type=Path,
                   help="formation.json from another run: seed both branches from its pair nearest the start time")
    p.add_argument("--finder", choices=("campaign", "cartoon"), default="campaign",
                   help="campaign: reconstructed Cartesian patch (qualified); cartoon: native (rho, z) plane")
    p.add_argument("--stop-after", type=int, default=8,
                   help="stop after this many consecutive frames with no common horizon")
    a = p.parse_args()

    cfg = json.loads((a.run / "configuration.json").read_text(encoding="utf-8"))
    n, box = int(cfg["evolution_shape"][2]), float(cfg["evolution_lengths"][2])
    layout = observer_layout(n, box)
    params = VulkanPunctureMOTSParameters(
        separation=float(cfg.get("separation", 0.78)), maximum_degree=a.degree,
        expansion_tolerance=a.tolerance, maximum_iterations=a.iterations,
        branch_split_log_radius=a.split, track_individual=False, compute_constraints=False)
    observer = VulkanPunctureMOTSObserver(layout, params)

    frames = sorted((a.run / "frames").glob("step_*.npz"))[::-1]
    frames = [f for f in frames if load_frame(f).time <= a.t_max + 1e-12][::a.every]
    # Seed both branches from the forward campaign's own solutions nearest the
    # starting (latest) frame; a cold start cannot find the unstable inner branch.
    trajectory = json.loads((a.run / "trajectory.json").read_text(encoding="utf-8"))
    start = load_frame(frames[0]).time
    seeds: dict[str, np.ndarray] = {}
    both = [r for r in trajectory if all((r["common_classified"].get(b) or {}).get("found") for b in BRANCHES)]
    if a.seed_from:
        other = json.loads(a.seed_from.read_text(encoding="utf-8"))["rows"]
        pairs = [r for r in other if all(r["branches"].get(b) for b in BRANCHES)]
        ref = min(pairs, key=lambda r: abs(float(r["time"]) - start))
        both = [{"time": ref["time"], "common_classified": {b: dict(ref["branches"][b], found=True) for b in BRANCHES}}]
    if both:
        ref = min(both, key=lambda r: abs(float(r["time"]) - start))
        for b in BRANCHES:
            seed = np.zeros(a.degree // 2 + 1)  # even m = 0 modes; pad or truncate the forward solution
            c = np.asarray(ref["common_classified"][b]["coefficients"], float)[: seed.size]
            seed[: c.size] = c
            seeds[b] = seed
            observer.common.seed_branch(b, seed)
        print(f"seeded both branches from the forward record at t={float(ref['time']):.4f}")
    else:
        print("no forward record with both branches; using default seeds")

    native = NativeTracker(a, seeds) if a.finder == "cartoon" else None
    rows, missing = [], 0
    t0 = clock.perf_counter()
    for i, path in enumerate(frames):
        snap = load_frame(path)
        if snap.time < a.t_min:
            break
        if native is not None:
            cc = native.observe(snap)
        else:
            record = observer.observe_snapshot(reconstruct(snap, layout, dtype=np.float64))
            cc = record["common_classified"]
        row = {"time": snap.time, "step": snap.steps,
               "branches": {b: branch_summary(cc[b]) if cc.get(b) else None for b in BRANCHES}}
        rows.append(row)
        found = [b for b in BRANCHES if cc.get(b)]
        desc = "  ".join(f"{b.split('_')[1]} A={cc[b]['area']:.6f} λ0={cc[b]['normal_stability']['principal_eigenvalue_real']:+.4e}"
                         for b in found) or "-"
        print(f"[{i + 1}/{len(frames)}] t={snap.time:.6f} {desc}  ({clock.perf_counter() - t0:.0f}s)", flush=True)
        missing = 0 if found else missing + 1
        if missing >= a.stop_after:
            break
        if i % 10 == 0:
            write(a, cfg, rows)
    write(a, cfg, rows)


def write(a, cfg, rows) -> None:
    payload = {"schema": "forgeplotlib.formation.v1", "run": str(a.run), "resolution": int(cfg["evolution_shape"][2]),
               "dt": cfg.get("dt"), "precision": cfg.get("precision"),
               "tracker": {"direction": "backward", "tolerance": a.tolerance, "iterations": a.iterations,
                           "degree": a.degree, "split": a.split, "every": a.every,
                           "finder": a.finder},
               "rows": sorted(rows, key=lambda r: r["time"])}
    (a.out or a.run / "formation.json").write_text(json.dumps(payload, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
