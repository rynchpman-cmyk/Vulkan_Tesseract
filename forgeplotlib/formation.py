"""Common-horizon formation: the fold of Xie & Prasad (arXiv:2609.11819).

At first formation the MOTS stability operator has a zero mode, and the outer
and inner common branches separate as

    Q_out/in = Q* + B tau  +/-  A tau^(1/2)  +/-  C tau^(3/2) + ...,  tau = t - t*

for any smooth quasilocal scalar Q with nonzero first variation along the zero
mode. With E = (Q_out + Q_in)/2 and O = (Q_out - Q_in)/2, E is an ordinary
Taylor series in tau and O^2 = A^2 tau + 2AC tau^2 + ... is smooth, so t* is the
root of a polynomial fit to O^2. The paper's "leading order" fit is linear,
"next order" quadratic; free-exponent fits test the 1/2 directly.

Input: formation.json written by formation_track.py (backward tracking).
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from .axes import CYCLE, fmt
from .geometry import Horizon
from .render import Norm, apply_colormap, colormap_lut

QUANTITIES = {
    "geometry": "⟨O²⟩ of log r(θ)",
    "area": "area",
    "lambda0": "principal eigenvalue λ₀",
    "radius": "mean coordinate radius",
}
_THETA = np.linspace(0.0, np.pi, 721)
_W = np.sin(_THETA) / np.trapezoid(np.sin(_THETA), _THETA)


def _log_r(branch: dict) -> np.ndarray:
    h = Horizon("", tuple(branch["center"]), tuple(tuple(m) for m in branch["modes"]),
                np.asarray(branch["coefficients"], float), True, 0.0, 0.0, 0.0)
    return np.log(h.radius(_THETA))


@dataclass
class FormationData:
    path: Path
    resolution: int
    dt: float
    t: np.ndarray  # times with both branches, distinct
    even: dict[str, np.ndarray]
    odd: dict[str, np.ndarray]
    o2: dict[str, np.ndarray]  # smooth O^2 used for t*
    outer: dict[str, np.ndarray]
    inner: dict[str, np.ndarray]
    rows: list[dict] = field(repr=False, default_factory=list)
    last_missing: float | None = None
    degree: int = 16  # latest time before the pair with no common horizon

    @property
    def label(self) -> str:
        return f"N = {self.resolution}"


def load_formation(path: str | Path, *, merge_tol: float = 1e-7) -> FormationData:
    path = Path(path)
    if path.is_dir():
        path = path / "formation.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    rows = data["rows"]
    keep, missing = [], None
    for r in rows:
        o, i = r["branches"]["common_outer"], r["branches"]["common_inner"]
        if not (o and i):
            if not (o or i):
                missing = r["time"]
            continue
        # A pair that converged to the same surface is not two branches.
        if np.max(np.abs(np.subtract(o["coefficients"], i["coefficients"]))) < merge_tol:
            continue
        keep.append(r)
    t = np.array([r["time"] for r in keep])
    vals = {"outer": {}, "inner": {}}
    geo = []
    for r in keep:
        o, i = r["branches"]["common_outer"], r["branches"]["common_inner"]
        geo.append(0.5 * (_log_r(o) - _log_r(i)))
    geo = np.array(geo)
    for side, key in (("outer", "common_outer"), ("inner", "common_inner")):
        b = [r["branches"][key] for r in keep]
        vals[side] = {"area": np.array([x["area"] for x in b]),
                      "lambda0": np.array([x["lambda0"] for x in b]),
                      "radius": np.array([x["coordinate_radius_mean"] for x in b])}
    even, odd, o2 = {}, {}, {}
    for q in ("area", "lambda0", "radius"):
        even[q] = 0.5 * (vals["outer"][q] + vals["inner"][q])
        odd[q] = 0.5 * (vals["outer"][q] - vals["inner"][q])
        o2[q] = odd[q] ** 2
    o2["geometry"] = (geo ** 2) @ _W * (_THETA[1] - _THETA[0]) if len(geo) else np.array([])
    odd["geometry"] = np.sqrt(o2["geometry"])
    even["geometry"] = np.zeros_like(odd["geometry"])
    before = [r["time"] for r in rows if not (r["branches"]["common_outer"] or r["branches"]["common_inner"])
              and (not len(t) or r["time"] < t.min())]
    return FormationData(path, int(data["resolution"]), float(data.get("dt") or 0.0), t, even, odd, o2,
                         vals["outer"], vals["inner"], rows, max(before) if before else None,
                         int(data.get("tracker", {}).get("degree", 16)))


# -- fits -------------------------------------------------------------------

@dataclass
class Fit:
    quantity: str
    order: int  # 1 leading (linear O^2), 2 next order (quadratic O^2)
    t_star: float
    A: float  # O ~ A tau^(1/2)
    coeffs: np.ndarray  # polynomial in tau for O^2 (highest first)
    window: tuple[float, float]
    rms: float


def fit_o2(t: np.ndarray, o2: np.ndarray, order: int = 2, *, quantity: str = "") -> Fit:
    """Polynomial fit of O^2 in t; t* is its root just below the data."""
    t0 = float(t.min())
    s = t - t0
    scale = float(np.max(o2)) or 1.0
    c = np.polyfit(s, o2 / scale, order)
    roots = np.roots(c)
    real = roots[np.isreal(roots)].real
    below = real[real <= 1e-12]
    if below.size == 0:
        root = float(real[np.argmin(np.abs(real))]) if real.size else float("nan")
    else:
        root = float(below.max())
    t_star = t0 + root
    if not np.isfinite(t_star):
        return Fit(quantity, order, float("nan"), float("nan"), np.full(order + 1, np.nan),
                   (float(t.min()), float(t.max())), float("nan"))
    tau = t - t_star
    # O^2 as a polynomial in tau: shift the fitted polynomial.
    p = np.poly1d(c * scale)
    shifted = np.poly1d(np.polyfit(tau, p(s), order))
    slope = shifted.deriv()(0.0)
    A = math.sqrt(max(float(slope), 0.0))
    rms = float(np.sqrt(np.mean((p(s) - o2) ** 2)))
    return Fit(quantity, order, t_star, A, shifted.coeffs, (float(t.min()), float(t.max())), rms)


def free_exponent(t: np.ndarray, odd: np.ndarray, t_star_guess: float, *, span: float | None = None,
              grid: int = 121, correction: bool = True) -> dict[str, float]:
    """|O| = A tau^p (1 + c tau): search t* and p, linear solve for A and A c.

    Returns the best t*, p, A and the residual. No external optimiser: a
    two-stage grid in (t*, p) with exact linear least squares inside.
    """
    y = np.abs(odd)
    if not np.isfinite(t_star_guess) or t_star_guess >= t.min():
        t_star_guess = float(t.min()) - 0.5 * float(np.min(np.diff(t))) if t.size > 1 else float(t.min()) - 1e-3
    span = span or 0.5 * (t.min() - t_star_guess if t.min() > t_star_guess else (t.max() - t.min()) * 0.05) + 1e-6
    best = None
    lo_t, hi_t = t_star_guess - 3 * span, min(t_star_guess + 3 * span, t.min() - 1e-9)
    lo_p, hi_p = 0.25, 1.0
    for _ in range(3):
        for ts in np.linspace(lo_t, hi_t, grid):
            tau = t - ts
            if np.any(tau <= 0):
                continue
            for pexp in np.linspace(lo_p, hi_p, grid):
                base = tau ** pexp
                M = np.stack([base, base * tau], 1) if correction else base[:, None]
                coef, *_ = np.linalg.lstsq(M, y, rcond=None)
                r = float(np.sum((M @ coef - y) ** 2))
                if best is None or r < best[0]:
                    best = (r, ts, pexp, float(coef[0]))
        _, ts, pexp, _ = best
        dt_, dp = (hi_t - lo_t) / grid * 4, (hi_p - lo_p) / grid * 4
        lo_t, hi_t = ts - dt_, min(ts + dt_, t.min() - 1e-9)
        lo_p, hi_p = pexp - dp, pexp + dp
    r, ts, pexp, A = best
    return {"t_star": ts, "p": pexp, "A": A, "rms": math.sqrt(r / len(t))}


def analyse(data: FormationData, *, window: float | None = None) -> dict[str, Any]:
    """All estimators for one run. window: use t <= t_min + window only."""
    t = data.t
    sel = np.ones_like(t, bool) if window is None else t <= t.min() + window
    out: dict[str, Any] = {"resolution": data.resolution, "n_points": int(sel.sum()),
                           "t_first_pair": float(t.min()) if t.size else None,
                           "t_last_missing": data.last_missing, "fits": {}}
    for q in QUANTITIES:
        lead = fit_o2(t[sel], data.o2[q][sel], 1, quantity=q)
        nxt = fit_o2(t[sel], data.o2[q][sel], 2, quantity=q)
        free = free_exponent(t[sel], data.odd[q][sel], nxt.t_star)
        ref_t = nxt.t_star if np.isfinite(nxt.t_star) else free["t_star"]
        drift = np.polyfit(t[sel] - ref_t, data.even[q][sel], 2) if q != "geometry" else None
        out["fits"][q] = {"leading": {"t_star": lead.t_star, "A": lead.A, "rms": lead.rms},
                          "next": {"t_star": nxt.t_star, "A": nxt.A, "rms": nxt.rms,
                                   "o2_poly_tau": [float(v) for v in nxt.coeffs]},
                          "free": free,
                          "B": float(drift[-2]) if drift is not None else None}
    return out


def window_scan(data: FormationData, widths: list[float]) -> dict[str, list[tuple[float, float, float]]]:
    """t* (leading, next) per quantity as the fit window grows."""
    res: dict[str, list] = {q: [] for q in QUANTITIES}
    for w in widths:
        sel = data.t <= data.t.min() + w
        if sel.sum() < 5:
            continue
        for q in QUANTITIES:
            res[q].append((w, fit_o2(data.t[sel], data.o2[q][sel], 1).t_star,
                           fit_o2(data.t[sel], data.o2[q][sel], 2).t_star))
    return res


def fixed_t_star_coefficients(data: FormationData, t_star: float, window: float) -> dict[str, tuple[float, float]]:
    """O = A tau^(1/2) + C tau^(3/2) with t* held fixed, per quantity."""
    sel = (data.t <= data.t.min() + window) & (data.t > t_star)
    tau = data.t[sel] - t_star
    M = np.stack([tau ** 0.5, tau ** 1.5], 1)
    out = {}
    for q in QUANTITIES:
        (A, C), *_ = np.linalg.lstsq(M, data.odd[q][sel], rcond=None)
        out[q] = (float(A), float(C))
    return out


def area_suppression(data: FormationData, t_star: float, window: float) -> dict[str, float]:
    """How far the area's first variation along the zero mode is from that of a
    plain radial rescaling (2 O_geo x area). Small means near-stationary area."""
    co = fixed_t_star_coefficients(data, t_star, window)
    k = int(np.argmin(np.abs(data.t - t_star)))
    area = float(data.even["area"][k])
    return {"ratio": abs(co["area"][0]) / (2 * abs(co["geometry"][0]) * area), "A_area": co["area"][0],
            "A_geometry": co["geometry"][0], "k_ratio": data_k_ratio(data, t_star)}


def data_k_ratio(data: FormationData, t_star: float) -> float | None:
    """Mean |K| in the horizon band of the frame nearest t*, over 2/r."""
    frames = sorted((data.path.parent / "frames").glob("step_*.npz"))
    if not frames:
        return None
    best = min(frames, key=lambda f: abs(float(np.load(f)["time"]) - t_star))
    with np.load(best) as z:
        nr, _, nz = (int(v) for v in z["shape"])
        lengths, origins = z["lengths"], z["origins"]
        K = z["ccz4_state"].reshape(nz, nr, 31)[..., 19]
    h = lengths[0] / nr
    X, Z = np.meshgrid(origins[0] + (np.arange(nr) + 0.5) * h, origins[2] + (np.arange(nz) + 0.5) * h)
    r = np.hypot(X, Z)
    rmean = float(np.mean([r_["branches"]["common_outer"]["coordinate_radius_mean"] for r_ in data.rows
                           if r_["branches"]["common_outer"]][-1:] or [0.5]))
    band = np.abs(r - rmean) < 0.1
    return float(np.abs(K[band]).mean()) / (2.0 / rmean)


# -- sheet ---------------------------------------------------------------------

def formation_sheet(runs: list[FormationData], *, primary: int | None = None, window: float = 0.06,
                    dpi: float = 300, width_in: float = 10.0, title: str | None = None,
                    ladder_by: str = "resolution"):
    """Diagnostic plate for the horizon-formation fold."""
    from .sheet import Page

    page = Page(width_in, width_in * 0.96, dpi)
    st = page.style
    key = (lambda r: r.degree) if ladder_by == "degree" else (lambda r: r.resolution)
    runs = sorted(runs, key=key)
    d = next((r for r in runs if key(r) == primary), runs[-1])
    res = analyse(d, window=window)
    fits = res["fits"]
    ts = fits["geometry"]["free"]["t_star"]  # shape estimator: robust to the area's near-stationarity
    W = width_in * 72
    page.text(36, 22, title or "Common-horizon formation · the fold at t*  (Xie & Prasad, arXiv:2609.11819)", 13,
              bold=True)
    finder = json.loads(d.path.read_text(encoding="utf-8")).get("tracker", {}).get("finder", "campaign")
    page.text(36, 38, (f"{d.path.parent.name}   N = {d.resolution}   MOTS degree {d.degree}   "
                       f"{'native (ρ, z) finder' if finder == 'cartoon' else 'Cartesian-patch finder'}   dt = {fmt(d.dt)}   "
                       f"{res['n_points']} branch pairs in the fit window t ≤ t_first + {fmt(window)}   "
                       f"backward tracking from late times"), 6.5)
    page.text(36, 48, ("E = (Q_out + Q_in)/2 is smooth in τ = t − t*;  O = (Q_out − Q_in)/2 ∝ τ^½, so O² is a "
                       "smooth function that reaches zero at t*.  Next order: quadratic O², leading: linear O²."),
              6.0, colour=(0.35, 0.35, 0.35, 1))
    size_w, size_h, gap = 150.0, 120.0, 70.0
    col = [52.0, 52.0 + size_w + 74, 52.0 + 2 * (size_w + 74)]
    row_a, row_b = 74.0, 74.0 + size_h + gap
    tmin, tmax = ts - 0.004, d.t.min() + window
    co = fixed_t_star_coefficients(d, ts, window)
    sel = d.t <= d.t.min() + window
    tau = np.linspace(0, tmax - ts, 400)

    def model(q: str) -> tuple[np.ndarray, np.ndarray]:
        A, C = co[q]
        E = np.polyval(np.polyfit(d.t[sel] - ts, d.even[q][sel], 2), tau)
        return E, A * tau ** 0.5 + C * tau ** 1.5

    # -- A1: branch areas (sideways parabola) ------------------------------------
    for slot, (q, ylabel, ttl, labels) in enumerate((
            ("area", "area", "A1  branch areas: a tilted parabola",
             ("outer", "inner")),
            ("lambda0", "λ₀", "A2  stability operator: the zero mode",
             ("outer (stable)", "inner (unstable)")))):
        o, i = d.outer[q][sel], d.inner[q][sel]
        E, O = model(q)
        lo, hi = min(o.min(), i.min(), (E - O).min()), max(o.max(), i.max(), (E + O).max())
        pad = 0.08 * (hi - lo)
        ax = page.axes(col[slot], row_a, size_w, size_h, (tmin, tmax), (lo - pad, hi + pad))
        if q == "lambda0":
            ax.hline(0.0, (0, 0, 0, 0.5), 0.5)
        ax.plot(ts + tau, E + O, (0, 0, 0, 0.5), 0.7)
        ax.plot(ts + tau, E - O, (0, 0, 0, 0.5), 0.7)
        ax.plot(d.t[sel], o, CYCLE[0], 0.9, marker=0.7, label=labels[0])
        ax.plot(d.t[sel], i, CYCLE[1], 0.9, marker=0.7, label=labels[1])
        ax.vline(ts, (0.8, 0.1, 0.1, 0.8), 0.6)
        ax.decorate(xlabel="t / M", ylabel=ylabel, title=ttl, grid=True)
        ax.legend("ul" if q == "area" else "ll")
        A, C = co[q]
        page.notes(ax, f"grey: E ± (A τ^½ + C τ^(3/2)) with t* = {ts:.5f} (red, geometric)",
                   f"A = {fmt(A)}   C = {fmt(C)}   one step dt = {fmt(d.dt)}")

    # -- A3: the zero mode itself: O(θ) = (log r_out − log r_in)/2 ------------------------
    pairs = [r for r in d.rows if r["branches"]["common_outer"] and r["branches"]["common_inner"]
             and r["time"] <= tmax]
    pairs = pairs[:: max(1, len(pairs) // 9)]
    ax = page.axes(col[2], row_a, size_w, size_h, (0.0, 180.0), (-0.15, 1.1))
    tn = Norm("linear", ts, tmax)
    lut = colormap_lut("viridis")
    ratios, profiles = [], []
    for r in pairs:
        prof = 0.5 * (_log_r(r["branches"]["common_outer"]) - _log_r(r["branches"]["common_inner"]))
        ratios.append(float(prof.min() / prof.max()))
        profiles.append(prof / prof.max())
        colour = tuple(apply_colormap(tn(np.array([r["time"]])), lut)[0])
        ax.plot(np.degrees(_THETA), prof / prof.max(), colour, 0.8)
    ax.hline(0.0, (0, 0, 0, 0.5), 0.5)
    ax.fixed_ticks["x"] = [0.0, 45.0, 90.0, 135.0, 180.0]
    ax.decorate(xlabel="θ (deg)", ylabel="O(θ) / max", title="A3  the zero mode: branch separation", grid=True)
    page.colorbar(ax, tn, "viridis", "t / M")
    page.notes(ax, "(log r_out − log r_in)/2 along the surface, each time normalised",
               f"min/max {min(ratios):.3f}–{max(ratios):.3f}, never negative;",
               f"normalised shapes differ by ≤ {max(np.abs(q - profiles[0]).max() for q in profiles):.1e}",
               "theory: a positive principal eigenfunction, the same at every t")

    # -- B1: O^2 for all four estimators, normalised -----------------------------
    ax = page.axes(col[0], row_b, size_w, size_h, (tmin, d.t.min() + window), (-0.05, 1.05))
    for k, q in enumerate(QUANTITIES):
        y = d.o2[q][sel]
        sc = y.max() or 1.0
        f = fits[q]["next"]
        tt = np.linspace(f["t_star"], d.t[sel].max(), 200)
        ax.plot(tt, np.poly1d(f["o2_poly_tau"])(tt - f["t_star"]) / sc, CYCLE[k % len(CYCLE)], 0.6, dash=(2, 1.2))
        ax.plot(d.t[sel], y / sc, CYCLE[k % len(CYCLE)], 0.9, marker=0.6, label=q)
    ax.hline(0.0, (0, 0, 0, 0.5), 0.5)
    ax.decorate(xlabel="t / M", ylabel="O² / max", title="B1  O² is smooth and hits zero at t*", grid=True)
    ax.legend("ul")
    page.notes(ax, "dashed: next-order (quadratic) fits;", "each estimator normalised to its window maximum")

    # -- B2: log-log |O| vs tau -------------------------------------------------------
    taus = d.t[sel] - ts
    good = taus > 0
    ys = {q: d.odd[q][sel][good] for q in QUANTITIES}
    xlo, xhi = taus[good].min() / 1.5, taus[good].max() * 1.5
    ax = page.axes(col[1], row_b, size_w, size_h, (xlo, xhi), (1e-3, 2.0), xscale="log", yscale="log")
    for k, q in enumerate(QUANTITIES):
        y = ys[q] / ys[q].max()
        ax.plot(taus[good], y, CYCLE[k % len(CYCLE)], 0.9, marker=0.6, label=q)
    ref = (np.array([xlo, xhi]) / taus[good].max()) ** 0.5
    ax.plot([xlo, xhi], ref, (0, 0, 0, 0.6), 0.7, dash=(3, 2), label="slope ½")
    ax.decorate(xlabel="τ = t − t*  (t* from geometry)", ylabel="|O| / max", title="B2  the square-root law")
    ax.legend("lr")
    page.notes(ax, "one t* for all four curves: the geometric free-exponent estimate")

    # -- B3: free exponents and t* by estimator ------------------------------------------
    ax_x = col[2]
    page.text(ax_x, row_b - 4, "B3  estimators (fit window shown above)", st.title, bold=True)
    y0 = row_b + 10
    head = f"{'estimator':<11}{'t* free':>10}{'p free':>8}{'t* next':>10}{'t* lead':>10}"
    page.text(ax_x, y0, head, 6.2, bold=True, mono=True)
    plausible = lambda v: d.t.min() - 0.03 <= v <= d.t.min()
    shown = lambda v: f"{v:>10.5f}" if plausible(v) else f"{'fails':>10}"
    for k, q in enumerate(QUANTITIES):
        f = fits[q]
        page.text(ax_x, y0 + 11 * (k + 1),
                  f"{q:<11}{shown(f['free']['t_star'])}{f['free']['p']:>8.3f}{shown(f['next']['t_star'])}"
                  f"{shown(f['leading']['t_star'])}", 6.2, mono=True, colour=CYCLE[k % len(CYCLE)])
    shape = [fits[q][kind]["t_star"] for q in ("geometry", "radius") for kind in ("free", "next")]
    page.text(ax_x, y0 + 11 * 5.4, f"shape estimators agree on t* within {fmt(max(shape) - min(shape))} M "
                                  f"({(max(shape) - min(shape)) / d.dt:.2g} dt)", 6.2)
    if d.last_missing is not None:
        page.text(ax_x, y0 + 11 * 6.4, f"tracker: no pair at t = {d.last_missing:.4f}, first pair at {d.t.min():.4f}",
                  6.2)
    sup = area_suppression(d, ts, window)
    page.text(ax_x, y0 + 11 * 7.6, f"area: A_area / (2 A_geo · area) = {sup['ratio']:.1e};  "
                                   f"|K|/(2/r) ≈ {sup['k_ratio']:.1e}", 6.2)
    page.text(ax_x, y0 + 11 * 8.6, "near time symmetry the MOTS is almost minimal: the area's τ^½", 5.6,
              colour=(0.35, 0.35, 0.35, 1))
    page.text(ax_x, y0 + 11 * 9.4, "term is suppressed, so area needs a finder accurate well below", 5.6,
              colour=(0.35, 0.35, 0.35, 1))
    page.text(ax_x, y0 + 11 * 10.2, "that ratio to show the law", 5.6,
              colour=(0.35, 0.35, 0.35, 1))

    # -- C: resolution ladder ----------------------------------------------------------
    row_c = row_b + size_h + gap
    cw, ch = (W - 52 - 66 - 3 * 42) / 4, 110.0
    ladder = [(key(r), r, analyse(r, window=window)) for r in runs]
    axis_name = "MOTS spectral degree" if ladder_by == "degree" else "N"
    if len(ladder) >= 2:
        ns = np.array([n for n, _, _ in ladder], float)
        shape_q = ("geometry", "radius")
        panels = [("t* (free fit)", lambda f, q: f["fits"][q]["free"]["t_star"]),
                  ("free exponent p", lambda f, q: f["fits"][q]["free"]["p"]),
                  ("A (O ≈ A τ^½)", lambda f, q: f["fits"][q]["free"]["A"])]
        for i, (name, get) in enumerate(panels):
            vals = {q: np.array([get(f, q) for _, _, f in ladder]) for q in shape_q}
            if name.startswith("A"):
                vals = {q: v / v[-1] for q, v in vals.items()}
                name = "A / A(last)"
            allv = np.concatenate(list(vals.values()))
            lo, hi = float(np.nanmin(allv)), float(np.nanmax(allv))
            if name.startswith("free"):
                lo, hi = min(lo, 0.4), max(hi, 0.6)
            pad = 0.15 * (hi - lo or 1e-3)
            ax = page.axes(52 + i * (cw + 42), row_c, cw, ch, (ns.min() - 0.08 * np.ptp(ns), ns.max() + 0.08 * np.ptp(ns)),
                           (lo - pad, hi + pad))
            ax.fixed_ticks["x"] = [float(v) for v in ns]
            for k, q in enumerate(shape_q):
                ax.plot(ns, vals[q], CYCLE[(0, 3)[k]], 0.9, marker=1.0, label=q if i == 0 else None,
                        dash=(2, 1.2) if k else None)
            if name.startswith("free"):
                ax.hline(0.5, (0, 0, 0, 0.6), 0.6)
            if name.startswith("t*"):
                for n_, r_, _ in ladder:
                    ax.marker(n_, r_.t.min(), (0.6, 0.6, 0.6, 1), 1.0, cross=True)
            ax.decorate(xlabel=axis_name, ylabel=name, title=f"C{i + 1}  {name}", grid=True)
            if i == 0:
                ax.legend("ur")
        ax_x = 52 + 3 * (cw + 42)
        page.text(ax_x, row_c - 4, f"C4  by {axis_name.split()[-1]} (geometry)", st.title, bold=True)
        page.text(ax_x, row_c + 10, f"{'':>4}{'pairs':>6}{'first':>8}{'t*':>9}{'p':>7}{'res.':>8}", 6.2,
                  bold=True, mono=True)
        for k, (n, r_, f) in enumerate(ladder):
            fa = f["fits"]["geometry"]
            rms = np.median([x["branches"]["common_inner"]["rms_expansion"] for x in r_.rows
                             if x["branches"]["common_inner"]][:20])
            page.text(ax_x, row_c + 10 + 11 * (k + 1),
                      f"{int(n):>4}{f['n_points']:>6}{r_.t.min():>8.4f}{fa['free']['t_star']:>9.5f}"
                      f"{fa['free']['p']:>7.3f}{rms:>8.1e}", 6.2, mono=True)
        page.text(ax_x, row_c + 10 + 11 * (len(ladder) + 1.4), "res.: median inner-branch rms expansion", 5.4,
                  colour=(0.35, 0.35, 0.35, 1))
        page.text(ax_x, row_c + 10 + 11 * (len(ladder) + 2.2), "grey ×: first tracked pair (C1)", 5.4,
                  colour=(0.35, 0.35, 0.35, 1))

    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    page.text(36, row_c + ch + 40, f"ForgePlotLib formation sheet · {stamp} · sources: "
              + "; ".join(str(r.path) for r in runs), 5.0, colour=(0.4, 0.4, 0.4, 1))
    return page, {int(n): f for n, _, f in ladder} if len(ladder) >= 2 else {key(d): res}
