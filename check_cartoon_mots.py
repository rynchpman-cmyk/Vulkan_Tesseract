r"""Exact-horizon benchmark: Cartesian-patch finder vs native (rho, z) finder.

Time-symmetric Brill-Lindquist data has an analytic MOTS equation, solved by
DirectBrillLindquistMOTSFinder. Both grid finders run on the same Cartoon
(rho, z) data at several N; the error is max |log r - log r_exact| over the
surface and the relative area error. CPU only.

  .venv-slang\Scripts\python check_cartoon_mots.py --n 96 120 144 192 --degree 24
"""

from __future__ import annotations

import argparse
import json
import sys
import time as clock

import numpy as np

from tesseract_nr.cartoon import observer_layout, reconstruct
from tesseract_nr.cartoon_mots import CartoonMOTSFinder, brill_lindquist_plane, plane_state_from_ccz4
from tesseract_nr.kkt_horizon import DirectBrillLindquistMOTSFinder, real_spherical_harmonic
from tesseract_nr.vulkan_ccz4_vacuum import VulkanCCZ4VacuumEvolutionSnapshot
from tesseract_nr.vulkan_mots import VulkanPunctureMOTSObserver, VulkanPunctureMOTSParameters, _parameters

THETA = np.linspace(0.0, np.pi, 721)


def log_r(modes, coefficients) -> np.ndarray:
    return sum(c * real_spherical_harmonic(tuple(m), THETA, 0.0) for m, c in zip(modes, coefficients))


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--n", type=int, nargs="+", default=[96, 120, 144, 192])
    p.add_argument("--degree", type=int, default=24)
    p.add_argument("--separation", type=float, default=0.76)
    p.add_argument("--inner-split", type=float, default=0.1)
    p.add_argument("--length", type=float, default=3.0)
    p.add_argument("--json")
    a = p.parse_args()

    # Exact reference: outer and inner common MOTS of the analytic data.
    probe = brill_lindquist_plane(a.n[0], a.length, a.separation)
    plane0 = plane_state_from_ccz4(probe["ccz4_state"], probe["shape"], probe["lengths"], probe["origins"])
    from tesseract_nr.cartoon_mots import CartoonPlaneSampler
    params = _parameters(CartoonPlaneSampler(plane0), a.degree, True, 1e-10, 300)
    exact_finder = DirectBrillLindquistMOTSFinder(params)
    exact = {}
    for name, r0 in (("outer", 0.6), ("inner", 0.4)):
        seed = None
        if name == "inner":  # seed below the outer surface, as the campaign observer does
            seed = exact["outer"].coefficients.copy()
            seed[0] -= a.inner_split
        res = exact_finder.find(a.separation, r0, seed)
        stab = exact_finder.normal_stability(a.separation, res) if res.found else None
        exact[name] = res
        print(f"exact {name}: found={res.found} area={res.area:.8f} r_mean={res.coordinate_radius_mean:.6f} "
              f"λ0={stab.principal_eigenvalue.real if stab else float('nan'):+.4e}")
    if exact["outer"].found and exact["inner"].found and \
            np.allclose(exact["outer"].coefficients, exact["inner"].coefficients, atol=1e-8):
        print("warning: inner seed converged to the outer surface")

    rows = []
    for n in a.n:
        data = brill_lindquist_plane(n, a.length, a.separation)
        # Native (rho, z) finder.
        t0 = clock.perf_counter()
        plane = plane_state_from_ccz4(data["ccz4_state"], data["shape"], data["lengths"], data["origins"])
        cf = CartoonMOTSFinder(_parameters(CartoonPlaneSampler(plane), a.degree, True, 1e-10, 300))
        native = {k: cf.find(plane, v.coordinate_radius_mean, (0.0, 0.0, 0.0), v.coefficients) for k, v in exact.items()}
        t_native = clock.perf_counter() - t0
        # Qualified Cartesian-patch path, seeded the same way.
        t0 = clock.perf_counter()
        layout = observer_layout(n, a.length)
        audit = np.zeros((len(data["ccz4_state"]), 3)); audit[:, 2] = 1
        snap = VulkanCCZ4VacuumEvolutionSnapshot(data["ccz4_state"], audit, data["shape"], data["lengths"],
                                                 data["origins"], 4, 0.0, 0)
        obs = VulkanPunctureMOTSObserver(layout, VulkanPunctureMOTSParameters(
            separation=a.separation, maximum_degree=a.degree, expansion_tolerance=1e-10, maximum_iterations=300,
            track_individual=False, compute_constraints=False))
        from tesseract_nr.vulkan_mots import snapshot_from_backend, unpack_ccz4_state
        host = snapshot_from_backend(reconstruct(snap, layout, dtype=np.float64), layout)
        adm = obs.ccz4.to_adm(unpack_ccz4_state(host.ccz4_state, layout, time=0.0))
        finder = obs.common.finder
        cart = {k: finder.find(adm, v.coordinate_radius_mean, (0.0, 0.0, 0.0), v.coefficients) for k, v in exact.items()}
        t_cart = clock.perf_counter() - t0
        row = {"n": n, "h": a.length / n, "seconds": {"native": t_native, "cartesian": t_cart}}
        for name in exact:
            ref = log_r(exact[name].modes, exact[name].coefficients)
            for label, res in (("native", native[name]), ("cartesian", cart[name])):
                if not res.found:
                    row[f"{label}_{name}"] = {"found": False, "reason": res.reason}
                    continue
                err = float(np.max(np.abs(log_r(res.modes, res.coefficients) - ref)))
                row[f"{label}_{name}"] = {"found": True, "max_log_r_error": err,
                                          "area_rel_error": abs(res.area / exact[name].area - 1),
                                          "rms_expansion": res.rms_expansion}
        rows.append(row)
        line = "  ".join(f"{k}: " + (f"Δlog r={v['max_log_r_error']:.2e} ΔA/A={v['area_rel_error']:.2e} rmsΘ={v['rms_expansion']:.1e}"
                                     if v.get("found") else f"FAILED ({v['reason']})")
                         for k, v in row.items() if isinstance(v, dict) and "found" in v)
        print(f"N={n} (native {t_native:.1f}s, cartesian {t_cart:.1f}s)\n   {line}", flush=True)
    if a.json:
        json.dump({"separation": a.separation, "degree": a.degree, "rows": rows}, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
