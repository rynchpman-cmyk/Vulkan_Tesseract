"""Experiment sheets: one headless call turns run directories into a
print-ready diagnostic plate.

The puncture sheet is the first template. Layout is in points (1/72 in) and
the pixel size follows from the chosen dpi and paper width.
"""

from __future__ import annotations

import math
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from .axes import CYCLE, Axes, Style, colorbar, describe_norm, fmt
from .draw import Surface
from .flow import render_lic, render_split, strain_glyphs
from .geometry import constraint_masks, draw_cells, draw_horizons, draw_masks, draw_punctures, horizons
from .render import Norm, apply_colormap, auto_norm, colormap_lut, render_field, sample
from .runs import Run


class Page:
    def __init__(self, width_in: float, height_in: float, dpi: float) -> None:
        self.style = Style(scale=dpi / 72)
        self.dpi = dpi
        self.surface = Surface(round(width_in * dpi), round(height_in * dpi))

    def px(self, pt: float) -> int:
        return int(round(pt * self.style.scale))

    def axes(self, x_pt, y_pt, w_pt, h_pt, xlim, ylim, **kw) -> Axes:
        return Axes(self.surface, (self.px(x_pt), self.px(y_pt), self.px(w_pt), self.px(h_pt)),
                    xlim, ylim, style=self.style, **kw)

    def colorbar(self, ax: Axes, norm: Norm, cmap: str, label: str) -> None:
        st = self.style
        colorbar(self.surface, (ax.x + ax.w + st.px(4), ax.y, st.px(6), ax.h), norm, cmap, label=label, style=st)

    def notes(self, ax: Axes, *lines: str) -> None:
        """Small print under a panel, below its axis label."""
        st = self.style
        for i, line in enumerate(lines):
            self.surface.text(ax.x, ax.y + ax.h + st.px(25 + 7 * i), line, st.px(5.2), st.ink, anchor="la")

    def text(self, x_pt, y_pt, string, size_pt, **kw) -> None:
        self.surface.text(self.px(x_pt), self.px(y_pt), string, self.style.px(size_pt), **kw)


def _halves_label(ax: Axes, left: str, right: str) -> None:
    st = ax.style
    for text, anchor, x in ((left, "la", ax.x + st.px(4)), (right, "ra", ax.x + ax.w - st.px(4))):
        w, h = ax.s.text_size(text, st.px(st.small), bold=True)
        x0 = x if anchor == "la" else x - w
        ax.s.fill_rect(x0 - st.px(2), ax.y + st.px(2.5), x0 + w + st.px(2), ax.y + st.px(4) + h + st.px(2),
                       (0, 0, 0, 0.55))
        ax.s.text(x, ax.y + st.px(4), text, st.px(st.small), (1, 1, 1, 1), anchor=anchor, bold=True)


def puncture_sheet(primary: Run, *, compare: Run | None = None, ladder: list[Run] | None = None,
                   time: float | None = None, inset: tuple[float, float, float, float] | None = None,
                   dpi: float = 300, width_in: float = 10.0, title: str | None = None) -> Page:
    """Diagnostic plate for a Brill-Lindquist Modified Cartoon campaign."""

    page = Page(width_in, width_in * 0.96, dpi)
    st = page.style
    frame = primary.frame_at(time if time is not None else primary.frame_times[-1])
    t = frame.time
    record = primary.record_at(t)
    domain = (-frame.grid.extent(0)[1], frame.grid.extent(0)[1])
    zlim = frame.grid.extent(1)
    W = width_in * 72

    # -- header -----------------------------------------------------------
    cfg = primary.config
    page.text(36, 22, title or "Modified Cartoon · Brill–Lindquist head-on collision", 13, bold=True)
    page.text(36, 38, (f"{primary.path.name}   t = {t:.4g}   N = {primary.resolution}   {primary.precision}   "
                       f"dt = {cfg.get('dt')}   CFL = {cfg.get('cfl')}   slicing {cfg.get('slicing')}   "
                       f"separation {cfg.get('separation')}   boundary {cfg.get('boundary_closure')}"), 6.5)
    git = frame.provenance.get("git", {})
    page.text(36, 48, (f"solver {git.get('commit', '?')[:10]}{' (modified tree)' if git.get('dirty') else ''}   "
                       "coordinates in units of the total bare mass M   ρ ≥ 0 evolved; x < 0 is the "
                       "half-turn image"), 6.0, colour=(0.35, 0.35, 0.35, 1))

    size = 150.0
    gap = 74.0
    col = [40.0, 40.0 + size + 78, 40.0 + 2 * (size + 78)]
    row_a, row_b = 70.0, 70.0 + size + gap

    if inset is None:  # around the upper puncture, straddling the axis
        z0 = max(abs(z) for z in (record.get("puncture_z") or [0.39]))
        inset = (-0.3, 0.3, z0 - 0.3, z0 + 0.3)

    # -- A1: lapse with exact geometry --------------------------------------
    ax = page.axes(col[0], row_a, size, size, domain, zlim)
    r = render_field(frame, "lapse", ax.view())
    ax.image(r.rgba)
    masks = constraint_masks(record, cfg)
    if masks:
        draw_masks(ax, masks)
    drawn = draw_horizons(ax, record)
    draw_punctures(ax, record)
    if inset:
        ax.frame_box(inset[0], inset[1], inset[2], inset[3], (1, 1, 1, 1), 0.8)
        ax.text(inset[1], inset[3], " B4", colour=(1, 1, 1, 1), anchor="ld", size=6)
    ax.scalebar()
    ax.decorate(xlabel="x  (ρ for x > 0)", ylabel="z", title="A1  lapse α, horizons, H/M masks")
    page.colorbar(ax, r.norm, r.colormap, "α")
    cap = "colour: " + describe_norm(r.norm)
    short = {"common_outer": "outer", "common_inner": "inner", "individual_plus": "z+", "individual_minus": "z−"}
    names = ", ".join(f"{short.get(h.name, h.name)} {h.area:.4g}" for h in drawn) or "none found"
    page.notes(ax, f"exact MOTS areas: {names}", "hatched: excluded from interior H, M norms", cap)

    # -- A2: split meridional comparison -------------------------------------
    ax = page.axes(col[1], row_a, size, size, domain, zlim)
    if compare is not None:
        other = compare.frame_at(t)
        r = render_split(other, frame, "Theta", ax.view(), percentile=0.1)
        ax.image(r.rgba)
        orec = compare.record_at(t)
        for rec, side in ((orec, -1), (record, 1)):
            for h in horizons(rec):
                for curve in h.meridian(mirrored=True):
                    keep = np.sign(curve[:, 0]) == side
                    pts = np.where(keep[:, None], curve, np.nan)
                    ax.plot(pts[:, 0], pts[:, 1], (1, 1, 1, 1), 1.0)
        ax.vline(0.0, (1, 1, 1, 0.9), 0.6, dash=(2, 1.5))
        _halves_label(ax, compare.label, primary.label)
        title = f"A2  Θ split: {compare.precision} | {primary.precision}"
    else:
        r = render_field(frame, "Theta", ax.view(), percentile=0.1)
        ax.image(r.rgba)
        title = "A2  Θ"
    ax.decorate(xlabel="x", title=title, yticklabels=False)
    page.colorbar(ax, r.norm, r.colormap, "Θ")
    cap = "colour: " + describe_norm(r.norm, 0.1)
    page.notes(ax, "one colour range for both halves; the axis is the seam", cap)

    # -- A3: shift LIC ----------------------------------------------------------
    ax = page.axes(col[2], row_a, size, size, domain, zlim)
    r = render_lic(frame, "shift_x", "shift_z", ax.view(), length=st.px(7))
    ax.image(r.rgba)
    draw_horizons(ax, record, colour=(1, 1, 1, 0.9))
    ax.decorate(xlabel="x", title="A3  shift β: LIC on |β|", yticklabels=False)
    page.colorbar(ax, r.norm, r.colormap, "|β| in plane")
    cap = "colour: " + describe_norm(r.norm)
    page.notes(ax, "β^φ (azimuthal) is zero for this head-on case", cap)

    # -- B4: zoom inset at native re-render with cells -------------------------
    ax = page.axes(col[0], row_b, size, size, inset[:2], inset[2:])
    r = render_field(frame, "K", ax.view())
    ax.image(r.rgba)
    draw_cells(ax, frame.grid)
    draw_horizons(ax, record)
    draw_punctures(ax, record)
    ax.vline(0.0, (1, 1, 1, 0.9), 0.6, dash=(2, 1.5))
    ax.decorate(xlabel="x", ylabel="z", title="B4  K near the puncture, cell grid")
    page.colorbar(ax, r.norm, r.colormap, "K")
    cap = "colour: " + describe_norm(r.norm)
    h = frame.grid.spacing[0]
    page.notes(ax, f"rendered at this size from the grid (h = {fmt(h)}), not enlarged", cap)

    # -- B5: strain glyphs ------------------------------------------------------
    win = (-0.9, 0.9)
    ax = page.axes(col[1], row_b, size, size, win, win)
    base = render_field(frame, "W", ax.view(), colormap="Greys_r")
    base.rgba[..., :3] = 0.55 + 0.45 * base.rgba[..., :3]
    ax.image(base.rgba)
    info = strain_glyphs(ax, frame, spacing_px=st.px(13))
    draw_horizons(ax, record, colour=(0, 0, 0, 0.9), halo=None)
    ax.decorate(xlabel="x", title="B5  conformal-metric strain glyphs", yticklabels=True)
    page.colorbar(ax, info["norm"], "coolwarm", "γ̃_yy − 1  (φφ)")
    cap = "colour: " + describe_norm(info["norm"])
    page.notes(ax, f"ellipse axes 1 + g·λ(γ̃_ab − δ_ab), in-plane x–z block, g = {info['gain']:.3g}",
               f"largest in-plane |λ| = {fmt(info['peak'])}; background W", cap)

    # -- B6: exact horizon growth -------------------------------------------------
    ax = page.axes(col[2], row_b, size, size, (-0.9, 0.9), (-0.9, 0.9))
    ax.s.fill_rect(ax.x, ax.y, ax.x + ax.w, ax.y + ax.h, (0.97, 0.97, 0.97, 1))
    found = [(float(rec["time"]), rec) for rec in primary.records if horizons(rec)]
    tnorm = Norm("linear", 0.0, max(primary.frame_times[-1], 1e-9))
    lut = colormap_lut("viridis")
    for k, (tt, rec) in enumerate(found):
        colour = tuple(apply_colormap(np.array([tnorm(np.array([tt]))[0]]), lut)[0])
        last = k == len(found) - 1
        which = None if last else ("common_outer", "individual_plus", "individual_minus")
        draw_horizons(ax, rec, colour=colour, halo=None, which=which)
    for z in (record.get("puncture_z") or []):
        ax.marker(0.0, z, (0, 0, 0, 1), 1.6, cross=True)
    ax.decorate(xlabel="x", title="B6  MOTS surfaces at each observation", yticklabels=True, grid=True)
    page.colorbar(ax, tnorm, "viridis", "t / M")
    cap = "colour: " + "observation time"
    first = primary.first_horizon_time()
    page.notes(ax, f"common outer horizon first found at t = {fmt(first) if first else '—'}; dashed: inner (last time only)", cap)

    # -- C: time series and convergence -------------------------------------------
    runs = ladder or [primary]
    series_runs = runs + ([compare] if compare is not None and compare not in runs else [])
    row_c = row_b + size + gap
    cw, ch = (W - 40 - 30 - 3 * 42) / 4, 120.0
    panels = [("H", "‖H‖₂ interior"), ("M", "‖M‖₂ interior"), ("theta_max", "max |Θ|")]
    tmax = max(float(r_.series("H")[0].max()) for r_ in series_runs if r_.series("H")[0].size)
    for i, (key, label) in enumerate(panels):
        data = [(r_, *r_.series(key)) for r_ in series_runs]
        values = np.concatenate([v[v > 0] for _, _, v in data if v.size])
        ylim = (10 ** math.floor(math.log10(values.min())), 10 ** math.ceil(math.log10(values.max())))
        ax = page.axes(40 + i * (cw + 42), row_c, cw, ch, (0.0, tmax), ylim, yscale="log")
        for j, (r_, tt, vv) in enumerate(data):
            dash = (3, 1.5) if r_ is compare else None
            ax.plot(tt, vv, CYCLE[j % len(CYCLE)], 1.0, dash=dash, label=r_.label, marker=0.9)
        first = primary.first_horizon_time()
        if first:
            ax.vline(first, (0, 0, 0, 0.5), 0.5)
        ax.decorate(xlabel="t / M", ylabel=label, title=f"C{i + 1}  {label}", grid=True)
        if i == 0:
            ax.legend("lr")

    # Convergence of H at the sheet time
    pts = []
    for r_ in runs:
        tt, vv = r_.series("H")
        if tt.size:
            k = int(np.argmin(np.abs(tt - t)))
            pts.append((r_.resolution, vv[k], tt[k]))
    ax_x = 40 + 3 * (cw + 42)
    # A convergence order is only meaningful if every resolution measured the same region.
    mask_sets = {(round(float(r_.records[-1]["constraints"]["puncture_mask_radius"]), 9),
                  round(float(r_.records[-1]["constraints"]["boundary_mask_radius"]), 9))
                 for r_ in runs if r_.records and r_.records[-1].get("constraints")}
    matched = len(mask_sets) == 1
    if len(pts) >= 2:
        n = np.array([p[0] for p in pts], float)
        hv = np.array([p[1] for p in pts])
        slope = -np.polyfit(np.log(n), np.log(hv), 1)[0]
        ax = page.axes(ax_x, row_c, cw, ch, (n.min() / 1.15, n.max() * 1.15),
                       (10 ** math.floor(math.log10(hv.min() / 2)), 10 ** math.ceil(math.log10(hv.max() * 2))),
                       xscale="log", yscale="log")
        ax.fixed_ticks["x"] = [float(v) for v in n]
        ref = hv[0] * (n / n[0]) ** -4
        ax.plot(n, ref, (0, 0, 0, 0.45), 0.7, dash=(3, 2), label="slope 4 reference")
        measured = f"measured, order {slope:.2f}" if matched else "measured (masks differ)"
        ax.plot(n, hv, CYCLE[0], 1.2, marker=1.6, label=measured)
        ax.decorate(xlabel="N (cells across z)", ylabel="‖H‖₂ interior", title=f"C4  convergence at t ≈ {t:.3g}")
        ax.legend("lr")
        if matched:
            pm, bm = next(iter(mask_sets))
            ax.text(0.03, 0.96, f"masks at every N: {fmt(pm)} / {fmt(bm)}",
                    data=False, size=5.0, anchor="la")
        else:
            ax.text(0.03, 0.96, "NOT A CONVERGENCE TEST: mask radii", data=False, size=5.2,
                    colour=(0.8, 0.1, 0.1, 1), anchor="la", bold=True)
            ax.text(0.03, 0.89, "scale with h, so each N measures", data=False, size=5.2,
                    colour=(0.8, 0.1, 0.1, 1), anchor="la")
            ax.text(0.03, 0.82, "a different region (" + ", ".join(fmt(m[0]) for m in sorted(mask_sets)) + ")",
                    data=False, size=5.2, colour=(0.8, 0.1, 0.1, 1), anchor="la")
    else:
        page.text(ax_x, row_c + ch / 2, "C4: needs --ladder runs", 6.0)

    # -- footer ---------------------------------------------------------------
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    sources = "; ".join(str(r_.path) for r_ in series_runs)
    page.text(36, row_c + ch + 36, f"ForgePlotLib puncture sheet · {stamp} · sources: {sources}", 5.0,
              colour=(0.4, 0.4, 0.4, 1))
    return page
