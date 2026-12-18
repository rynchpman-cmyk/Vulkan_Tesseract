"""Two-current Carter stars on folded Cartoon CCZ4 (run_carter_toroidal.py).

The Carter toroidal runner is still in the experimental lab and is not yet
part of this repository; this module reads the run folders it writes.

Run-folder contract (written with --frame-cadence):
  star<N>.json              scalar rows per case (the runner's diagnostics)
  equilibrium<N>.npz        balanced TOV background: geom (31), matter (9),
                            ring profile, cross, hc, surface (isotropic r), amp
  frames<N>_<case>/step_*.npz
                            raw geom (31), matter (9), cache (16), stress (13)

Folded layout: row p is (x, z) = (p % (N/2), p // (N/2)); grid (N/2) x N
over x in [0, L/2], z in [-L/2, L/2]. y = 0 is the meridional plane, so the
third direction is phi: velocities carry x/y parity -1, z parity +1, and the
toroidal field (an azimuthal quantity) is a scalar under the half turn.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from datetime import datetime, timezone
from functools import cached_property
from pathlib import Path
from typing import Any

import numpy as np

from .axes import CYCLE, Axes, fmt
from .flow import isolines, render_lic, render_split, strain_glyphs
from .frame import FieldFrame, FieldSpec, Grid2D
from .render import Norm, Raster, apply_colormap, auto_norm, colormap_lut, render_field, sample
from .sheet import Page, _halves_label
from .sources import _git_state, ccz4_catalogue

CASES = {
    "sc": "type II",
    "half": "type II, half label",
    "reverse": "type II, reversed",
    "normal": "normal, same label",
    "normal_half": "normal, half label",
    "normal_equal": "normal, matched energy",
    "zero": "zero field",
}
CARTER_DEFAULT_FIELDS = ["U", "dDp", "dDn", "slip", "anisotropy", "dlapse", "Theta"]
SHELL_RADIUS = 0.70  # runner's surface-shell diagnostic: active cells with r > 0.70
RING_CUTOFF = 0.68  # compact support of the initial ring label
SPONGE_WIDTH = 0.55  # runner sponge: max(|x|, |z|) > L/2 - 0.55


def _matter_specs() -> list[tuple[str, int, int, FieldSpec]]:
    """(array, column, parity-source, spec) for raw matter and cache columns."""
    out = []
    for name, base, sym in (("n", 0, "neutron"), ("p", 4, "charged")):
        out.append(("matter", base, 0, FieldSpec(f"D{name}", f"D_{name}  ({sym} √γ N)", norm="log",
                                                  colormap="magma", group="matter")))
        for axis, ax in ((0, "x"), (2, "z")):
            parity = -1.0 if ax == "x" else 1.0
            out.append(("matter", base + 1 + axis, 0, FieldSpec(
                f"S{name}_{ax}", f"S^{name}_{ax}  (canonical momentum)", parity=parity,
                norm="symlog", colormap="coolwarm", group="matter")))
            out.append(("cache", base + 1 + axis, 0, FieldSpec(
                f"v{name}_{ax}", f"v_{name}^{ax}  (coordinate velocity)", parity=parity,
                norm="symlog", colormap="coolwarm", group="flow")))
        out.append(("cache", 8 + (name == "p"), 0, FieldSpec(
            f"lorentz_{name}", f"Γ_{name} − 1", norm="log", colormap="viridis", group="flow")))
    out += [
        ("matter", 8, 0, FieldSpec("F", "F = √γ B^φ  (flux density)", norm="symlog", colormap="RdBu_r",
                                   group="magnetic")),
        ("cache", 12, 0, FieldSpec("label", "q  (advected field label)", norm="symlog", colormap="RdBu_r",
                                   group="magnetic")),
        ("cache", 14, 0, FieldSpec("b", "b = n_p R |q|  (comoving field)", norm="linear", colormap="inferno",
                                   group="magnetic")),
        ("cache", 15, 0, FieldSpec("U", "U  (magnetic energy density)", norm="linear", colormap="inferno",
                                   group="magnetic")),
    ]
    return out


@dataclass
class CarterRun:
    """One case of a run_carter_toroidal.py folder."""

    folder: Path
    case: str
    n: int | None = None
    _cache: dict[int, FieldFrame] = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        self.folder = Path(self.folder)
        if self.n is None:
            found = sorted(self.folder.glob(f"frames*_{self.case}"))
            if not found:
                raise FileNotFoundError(f"no frames*_{self.case} in {self.folder}")
            self.n = int(found[-1].name[len("frames"):].split("_")[0])

    @property
    def label(self) -> str:
        return CASES.get(self.case, self.case)

    @cached_property
    def summary(self) -> dict[str, Any]:
        return json.loads((self.folder / f"star{self.n}.json").read_text(encoding="utf-8"))

    @cached_property
    def rows(self) -> list[dict[str, Any]]:
        return self.summary[self.case]["rows"]

    @cached_property
    def equilibrium(self) -> dict[str, Any]:
        with np.load(self.folder / f"equilibrium{self.n}.npz", allow_pickle=False) as z:
            eq = {k: z[k] for k in z.files}
        if "surface" not in eq:  # older folders: recompute the TOV surface (CPU only)
            from carter_ns import profile
            eq["surface"] = np.array(profile(float(eq["cross"]))["surface"])
        return eq

    @property
    def surface(self) -> float:
        return float(self.equilibrium["surface"])

    @property
    def length(self) -> float:
        return float(self.equilibrium["length"])

    @cached_property
    def frame_paths(self) -> list[Path]:
        return sorted((self.folder / f"frames{self.n}_{self.case}").glob("step_*.npz"))

    @cached_property
    def frame_times(self) -> np.ndarray:
        out = []
        for p in self.frame_paths:
            with np.load(p, allow_pickle=False) as z:
                out.append(float(z["time"]))
        return np.array(out)

    @property
    def grid(self) -> Grid2D:
        h = self.length / self.n
        return Grid2D(shape=(self.n // 2, self.n), origins=(0.0, -self.length / 2), spacing=(h, h),
                      axis_names=("x", "z"), symmetry_axis=0.0)

    def frame(self, index: int) -> FieldFrame:
        if index not in self._cache:
            self._cache[index] = self._load(self.frame_paths[index])
        return self._cache[index]

    def frame_at(self, time: float) -> FieldFrame:
        return self.frame(int(np.argmin(np.abs(self.frame_times - time))))

    def series(self, key: str) -> tuple[np.ndarray, np.ndarray]:
        rows = [r for r in self.rows if key in r]
        return np.array([r["t"] for r in rows]), np.array([r[key] for r in rows], float)

    def _load(self, path: Path) -> FieldFrame:
        n, half = self.n, self.n // 2
        with np.load(path, allow_pickle=False) as z:
            arrays = {k: np.asarray(z[k], np.float64) for k in ("geom", "matter", "cache")}
            time, step = float(z["time"]), int(z["step"])
        eq = self.equilibrium
        fold = lambda a, c: np.ascontiguousarray(a[:, c].reshape(n, half))
        fields: dict[str, np.ndarray] = {}
        specs: dict[str, FieldSpec] = {}
        for column, spec in ccz4_catalogue():
            fields[spec.key] = fold(arrays["geom"], column)
            specs[spec.key] = spec
        for src, column, _, spec in _matter_specs():
            fields[spec.key] = fold(arrays[src], column)
            specs[spec.key] = spec
        for s in ("n", "p"):
            fields[f"lorentz_{s}"] = fields[f"lorentz_{s}"] - 1.0
        support = fold(eq["matter"], 4) > 0
        fields["support"] = support.astype(float)
        specs["support"] = FieldSpec("support", "fixed stellar support", colormap="Greys", group="geometry")
        # Fractional density change against the balanced equilibrium (0 outside the star).
        for s, c in (("n", 0), ("p", 4)):
            d0 = fold(eq["matter"], c)
            with np.errstate(invalid="ignore", divide="ignore"):
                fields[f"dD{s}"] = np.where(support, fields[f"D{s}"] / np.where(support, d0, 1) - 1, 0.0)
            specs[f"dD{s}"] = FieldSpec(f"dD{s}", f"δD_{s}/D_{s}  (vs equilibrium)", norm="symlog",
                                        colormap="RdBu_r", group="matter")
        for ax, parity in (("x", -1.0), ("z", 1.0)):
            fields[f"slip_{ax}"] = fields[f"vp_{ax}"] - fields[f"vn_{ax}"]
            specs[f"slip_{ax}"] = FieldSpec(f"slip_{ax}", f"(v_p − v_n)^{ax}  counterflow", parity=parity,
                                            norm="symlog", colormap="coolwarm", group="flow")
        fields["slip"] = np.hypot(fields["slip_x"], fields["slip_z"])
        specs["slip"] = FieldSpec("slip", "|v_p − v_n|  in plane", norm="linear", colormap="cividis", group="flow")
        fields["anisotropy"] = fields["gamma_tilde_xx"] - fields["gamma_tilde_yy"]
        specs["anisotropy"] = FieldSpec("anisotropy", "γ̃_xx − γ̃_yy  (ρρ − φφ)", norm="symlog",
                                        colormap="PuOr_r", group="metric response")
        fields["dlapse"] = fields["lapse"] - fold(eq["geom"], 24)
        specs["dlapse"] = FieldSpec("dlapse", "α − α_eq", norm="symlog", colormap="BrBG", group="metric response")
        repo = Path(__file__).resolve().parent.parent
        return FieldFrame(self.grid, fields, specs, time=time, step=step,
                          title=f"{self.folder.name} {self.case} t={time:.4g}",
                          provenance={"source": str(path), "solver": "Carter toroidal (FP64 Cartoon)",
                                      "case": self.case, "git": _git_state(repo),
                                      "equilibrium": {"cross": float(eq["cross"]), "hc": float(eq["hc"]),
                                                      "surface": self.surface}})


# -- exact geometry -----------------------------------------------------------

def _circle(r: float, samples: int = 721) -> tuple[np.ndarray, np.ndarray]:
    t = np.linspace(0, 2 * np.pi, samples)
    return r * np.sin(t), r * np.cos(t)


def draw_star(ax: Axes, run: CarterRun, colour=(1, 1, 1, 1), *, shell: bool = True, ring: bool = True,
              sponge: bool = True) -> None:
    """Exact stellar surface (isotropic TOV radius), shell and ring support,
    and the hatched sponge layer."""
    if sponge:
        inner = run.length / 2 - SPONGE_WIDTH
        X, Y = ax.view().coordinates()
        d = inner - np.maximum(np.abs(X), np.abs(Y))
        cov = np.clip(0.5 - d * ax.w / (ax.xlim[1] - ax.xlim[0]), 0, 1)
        if cov.any():
            ax.s.hatch(cov, ax.x, ax.y, (colour[0], colour[1], colour[2], 0.45),
                       spacing=ax.style.px(2.2), width=ax.style.px(0.35))
    if ring:
        ax.plot(*_circle(RING_CUTOFF), (colour[0], colour[1], colour[2], 0.7), 0.5, dash=(0.8, 1.2))
    if shell:
        ax.plot(*_circle(SHELL_RADIUS), (colour[0], colour[1], colour[2], 0.7), 0.5, dash=(2.5, 1.5))
    ax.plot(*_circle(run.surface), colour, 0.9)


def draw_support_edges(ax: Axes, grid: Grid2D, support: np.ndarray, colour=(0, 0, 0, 1),
                       width: float = 0.6) -> None:
    """Cell-exact staircase where the solver's fixed support ends (mirrored)."""
    h = grid.spacing[0]
    z0 = grid.origins[1]
    nz, nx = support.shape
    full = np.concatenate([support[:, ::-1], support], axis=1)  # x from -nx*h to nx*h
    x0 = -nx * h
    segs = []
    # vertical edges between columns i-1 and i
    diff = full[:, 1:] != full[:, :-1]
    for j, i in zip(*np.nonzero(diff)):
        x = x0 + (i + 1) * h
        segs.append(((x, z0 + j * h), (x, z0 + (j + 1) * h)))
    diff = full[1:, :] != full[:-1, :]
    for j, i in zip(*np.nonzero(diff)):
        z = z0 + (j + 1) * h
        segs.append(((x0 + i * h, z), (x0 + (i + 1) * h, z)))
    xl, zl = ax.xlim, ax.ylim
    for (a, b) in segs:
        if max(a[0], b[0]) < xl[0] or min(a[0], b[0]) > xl[1] or max(a[1], b[1]) < zl[0] or min(a[1], b[1]) > zl[1]:
            continue
        ax.plot([a[0], b[0]], [a[1], b[1]], colour, width)


def _masked(r: Raster, frame: FieldFrame, view) -> Raster:
    """Transparent outside the fixed support (nearest-cell, as the solver sees it)."""
    s, _ = sample(frame.fields["support"], frame.grid, 1.0, view)
    r.rgba[..., 3] *= (s >= 0.5)
    return r


def render_species_split(frame: FieldFrame, view, *, length: float, decades: float = 3.0) -> Raster:
    """LIC of the neutron velocity (x < 0) beside the charged velocity (x > 0),
    one shared colour range for both speeds."""
    peak = max(float(np.hypot(frame.fields["vn_x"], frame.fields["vn_z"]).max()),
               float(np.hypot(frame.fields["vp_x"], frame.fields["vp_z"]).max())) or 1.0
    # Log scale: the neutron flow is typically an order of magnitude slower.
    norm = Norm("log", peak * 10 ** -decades, peak)
    left = render_lic(frame, "vn_x", "vn_z", view, norm=norm, length=length)
    right = render_lic(frame, "vp_x", "vp_z", view, norm=norm, length=length)
    X, _ = view.coordinates()
    rgba = np.where((X < 0)[..., None], left.rgba, right.rgba)
    return Raster("vn|vp", "species velocities", rgba, np.where(X < 0, left.values, right.values),
                  left.coverage, norm, left.colormap, view)


# -- kymograph ---------------------------------------------------------------

def equator_kymograph(ax: Axes, run: CarterRun, key: str, *, norm: Norm | None = None,
                      colormap: str | None = None) -> tuple[Norm, str]:
    """x-t image of `key` on the equator (average of the two rows straddling
    z = 0). Each frame is a horizontal band: no interpolation in time."""
    rows = []
    for i in range(len(run.frame_paths)):
        f = run.frame(i)
        a = f.fields[key]
        n = a.shape[0]
        rows.append(0.5 * (a[n // 2 - 1] + a[n // 2]))
    data = np.array(rows)
    spec = run.frame(0).specs[key]
    norm = norm or auto_norm(data, spec)
    cmap = colormap or spec.colormap
    h = run.grid.spacing[0]
    X, T = ax.view().coordinates()
    xs = (np.arange(data.shape[1]) + 0.5) * h
    times = run.frame_times
    edges = np.r_[times[0] - 1e-12, 0.5 * (times[1:] + times[:-1]), times[-1] + 1e-12]
    k = np.clip(np.searchsorted(edges, T[:, 0]) - 1, 0, len(times) - 1)
    img = np.stack([np.interp(X[0], xs, data[kk]) for kk in k])
    rgba = apply_colormap(norm(img), colormap_lut(cmap))
    eq_support = 0.5 * (run.frame(0).fields["support"][n // 2 - 1] + run.frame(0).fields["support"][n // 2])
    edge = xs[eq_support > 0].max() + 0.5 * h
    rgba[..., 3] = np.where((X >= 0) & (X <= edge) & (T >= times[0]) & (T <= times[-1]), 1.0, 0.0)
    ax.image(rgba)
    return norm, cmap


# -- sheet --------------------------------------------------------------------

def carter_sheet(primary: CarterRun, *, compare: CarterRun | None = None, control: CarterRun | None = None,
                 time: float | None = None, dpi: float = 300, width_in: float = 10.0,
                 title: str | None = None) -> Page:
    """Diagnostic plate for a two-current Carter star with toroidal flux."""

    page = Page(width_in, width_in * 0.96, dpi)
    st = page.style
    frame = primary.frame_at(time if time is not None else primary.frame_times[-1])
    t = frame.time
    eq = primary.equilibrium
    R = primary.surface
    win = (-1.2, 1.2)
    W = width_in * 72

    page.text(36, 22, title or "Two-current Carter star · toroidal flux on live Cartoon CCZ4", 13, bold=True)
    amp = float(eq["amp"]) if "amp" in eq else float(primary.summary["sc"]["amplitude"]) if "sc" in primary.summary else float("nan")
    page.text(36, 38, (f"{primary.folder.name}   t = {t:.4g}   N = {primary.n}   FP64 SSP-RK3   "
                       f"entrainment (cross) {float(eq['cross']):g}   h_c = {float(eq['hc']):g}   "
                       f"label amplitude {amp:g}   surface r = {R:.6f}"), 6.5)
    git = frame.provenance.get("git", {})
    page.text(36, 48, (f"solver {git.get('commit', '?')[:10]}{' (modified tree)' if git.get('dirty') else ''}   "
                       "x ≥ 0 evolved (x = cylindrical radius); x < 0 is the half-turn image   "
                       "white circle: exact TOV surface; dashed: shell r = 0.70; dotted: ring support r = 0.68"),
              6.0, colour=(0.35, 0.35, 0.35, 1))

    size, gap = 150.0, 74.0
    col = [40.0, 40.0 + size + 78, 40.0 + 2 * (size + 78)]
    row_a, row_b = 70.0, 70.0 + size + gap

    # -- A1: magnetic energy density with field-label isolines -------------------
    ax = page.axes(col[0], row_a, size, size, win, win)
    r = _masked(render_field(frame, "U", ax.view(), colormap="inferno"), frame, ax.view())
    ax.s.fill_rect(ax.x, ax.y, ax.x + ax.w, ax.y + ax.h, (0.08, 0.08, 0.1, 1))
    ax.image(r.rgba)
    q = frame.fields["label"]
    qmax = float(np.abs(q).max()) or 1.0
    isolines(ax, frame, "label", [qmax * f for f in (0.1, 0.3, 0.5, 0.7, 0.9)], (0.6, 0.9, 1.0, 0.8), 0.45)
    draw_star(ax, primary)
    ax.scalebar(unit="")
    ax.decorate(xlabel="x", ylabel="z", title=f"A1  magnetic energy U, {primary.label}")
    page.colorbar(ax, r.norm, r.colormap, "U")
    page.notes(ax, f"cyan: label isolines q = 0.1 … 0.9 × max ({fmt(qmax)})",
               "flux is frozen into the charged flow; hatched: sponge",
               "colour: linear " + f"[{fmt(r.norm.vmin)}, {fmt(r.norm.vmax)}]")

    # -- A2: metric anisotropy split: compare | primary --------------------------
    ax = page.axes(col[1], row_a, size, size, win, win)
    if compare is not None:
        other = compare.frame_at(t)
        r = render_split(other, frame, "anisotropy", ax.view())
        ax.image(r.rgba)
        ax.vline(0.0, (0, 0, 0, 0.8), 0.6, dash=(2, 1.5))
        _halves_label(ax, compare.label, primary.label)
        peaks = (float(np.abs(other.fields["anisotropy"]).max()), float(np.abs(frame.fields["anisotropy"]).max()))
        ratio = f"peak |anisotropy| ratio at this t: {peaks[0] / peaks[1]:.3g}" if peaks[1] else ""
        ttl = "A2  metric anisotropy, split"
    else:
        r = render_field(frame, "anisotropy", ax.view())
        ax.image(r.rgba)
        ratio, ttl = "", "A2  metric anisotropy"
    draw_star(ax, primary, colour=(0, 0, 0, 1), sponge=False, ring=False)
    ax.decorate(xlabel="x", title=ttl, yticklabels=False)
    page.colorbar(ax, r.norm, r.colormap, "γ̃_xx − γ̃_yy")
    page.notes(ax, "one colour range for both halves; coordinate diagnostic, not a strain",
               ratio, "colour: " + _describe(r.norm))

    # -- A3: counterflow LIC --------------------------------------------------------
    ax = page.axes(col[2], row_a, size, size, (-R * 1.08, R * 1.08), (-R * 1.08, R * 1.08))
    peak = float(frame.fields["slip"].max()) or 1.0
    r = _masked(render_lic(frame, "slip_x", "slip_z", ax.view(), length=st.px(7),
                           norm=Norm("log", peak * 1e-3, peak)), frame, ax.view())
    ax.s.fill_rect(ax.x, ax.y, ax.x + ax.w, ax.y + ax.h, (0.12, 0.12, 0.14, 1))
    ax.image(r.rgba)
    isolines(ax, frame, "label", [qmax * 0.5], (1, 0.55, 0.2, 0.9), 0.6)
    draw_star(ax, primary, sponge=False, shell=False)
    ax.decorate(xlabel="x", title="A3  counterflow v_p − v_n", yticklabels=True)
    page.colorbar(ax, r.norm, r.colormap, "|v_p − v_n|")
    page.notes(ax, "LIC streamlines of the slip; orange: q = ½ max (ring core)",
               "colour: " + _describe(r.norm))

    # -- B4: surface zoom with cells and the support staircase ----------------------
    zoom = (0.62, 0.90, -0.14, 0.14)
    ax = page.axes(col[0], row_b, size, size, zoom[:2], zoom[2:])
    r = _masked(render_field(frame, "dDp", ax.view()), frame, ax.view())
    ax.s.fill_rect(ax.x, ax.y, ax.x + ax.w, ax.y + ax.h, (0.85, 0.85, 0.85, 1))
    ax.image(r.rgba)
    from .geometry import draw_cells
    draw_cells(ax, frame.grid, colour=(0, 0, 0, 0.25))
    draw_support_edges(ax, frame.grid, frame.fields["support"] > 0, colour=(0, 0, 0, 1), width=0.9)
    ax.plot(*_circle(R, 4001), (1, 1, 1, 1), 1.1)
    ax.plot(*_circle(R, 4001), (0, 0, 0, 1), 0.5, dash=(1.5, 1.5))
    ax.plot(*_circle(SHELL_RADIUS, 4001), (0, 0, 0, 0.7), 0.5, dash=(2.5, 1.5))
    ax.decorate(xlabel="x", ylabel="z", title="B4  equatorial surface, δD_p/D_p")
    page.colorbar(ax, r.norm, r.colormap, "δD_p / D_p")
    h = frame.grid.spacing[0]
    page.notes(ax, f"black staircase: fixed support, no flux through it; h = {fmt(h)}",
               "white/black circle: exact TOV surface; dashed: shell r = 0.70",
               "colour: " + _describe(r.norm))

    # -- B5: two species, two halves ------------------------------------------------
    ax = page.axes(col[1], row_b, size, size, (-R * 1.08, R * 1.08), (-R * 1.08, R * 1.08))
    r = _masked(render_species_split(frame, ax.view(), length=st.px(7)), frame, ax.view())
    ax.s.fill_rect(ax.x, ax.y, ax.x + ax.w, ax.y + ax.h, (0.12, 0.12, 0.14, 1))
    ax.image(r.rgba)
    ax.vline(0.0, (1, 1, 1, 0.9), 0.6, dash=(2, 1.5))
    _halves_label(ax, "neutrons v_n", "charged v_p")
    draw_star(ax, primary, sponge=False, shell=False, ring=False)
    ax.decorate(xlabel="x", title="B5  the two currents, one per half", yticklabels=True)
    page.colorbar(ax, r.norm, r.colormap, "|v| in plane")
    vn = float(np.hypot(frame.fields["vn_x"], frame.fields["vn_z"]).max())
    vp = float(np.hypot(frame.fields["vp_x"], frame.fields["vp_z"]).max())
    page.notes(ax, f"shared log speed scale; peaks |v_n| = {fmt(vn)}, |v_p| = {fmt(vp)}",
               "entrainment couples the momenta", "colour: " + _describe(r.norm))

    # -- B6: strain glyphs ------------------------------------------------------------
    ax = page.axes(col[2], row_b, size, size, (-R * 1.08, R * 1.08), (-R * 1.08, R * 1.08))
    base = render_field(frame, "U", ax.view(), colormap="Greys")
    base.rgba[..., :3] = 0.6 + 0.4 * base.rgba[..., :3]
    ax.image(base.rgba)
    info = strain_glyphs(ax, frame, spacing_px=st.px(13))
    draw_star(ax, primary, colour=(0, 0, 0, 1), sponge=False, shell=False, ring=False)
    ax.decorate(xlabel="x", title="B6  conformal-metric strain glyphs", yticklabels=True)
    page.colorbar(ax, info["norm"], "coolwarm", "γ̃_yy − 1  (φφ)")
    page.notes(ax, f"ellipse axes 1 + g·λ(γ̃_ab − δ_ab), x–z block, g = {info['gain']:.3g}",
               f"largest in-plane |λ| = {fmt(info['peak'])}; background U (grey)")

    # -- C: time series + kymograph --------------------------------------------------------
    row_c = row_b + size + gap
    cw, ch = (W - 40 - 66 - 3 * 42) / 4, 120.0
    runs = [r_ for r_ in (primary, compare, control) if r_ is not None]
    panels = [("slip", "RMS slip", "abs"), ("charged", "|charged projection|", "abs"),
              ("anisotropy", "max |γ̃_xx − γ̃_yy|", "abs")]
    tmax = max(float(r_.series("t")[1].max()) for r_ in runs)
    for i, (key, label, _) in enumerate(panels):
        ax_x = 40 + i * (cw + 42)
        data = []
        for r_ in runs:
            tt, vv = r_.series(key)
            vv = np.abs(vv)
            keep = vv > 0
            data.append((r_, tt[keep], vv[keep]))
        values = np.concatenate([v for _, _, v in data if v.size])
        ylim = (10 ** math.floor(math.log10(values.min())), 10 ** (math.ceil(math.log10(values.max())) + (5 if i == 0 else 2)))
        ax = page.axes(ax_x, row_c, cw, ch, (0.0, tmax), ylim, yscale="log")
        for j, (r_, tt, vv) in enumerate(data):
            colour = (0.55, 0.55, 0.55, 1) if r_ is control else CYCLE[j % len(CYCLE)]
            ax.plot(tt, vv, colour, 0.9, label=r_.label)
        ax.vline(t, (0, 0, 0, 0.5), 0.5)
        ax.decorate(xlabel="t", ylabel=label, title=f"C{i + 1}  {label}", grid=True)
        if i == 0:
            ax.legend("ur")

    ax = page.axes(40 + 3 * (cw + 42), row_c, cw, ch, (0.0, R * 1.02), (primary.frame_times[0], primary.frame_times[-1]))
    norm, cmap = equator_kymograph(ax, primary, "dDp")
    ax.vline(SHELL_RADIUS, (0, 0, 0, 0.6), 0.5, dash=(2.5, 1.5))
    ax.vline(R, (0, 0, 0, 1), 0.7, dash=None)
    ax.decorate(xlabel="x on the equator", ylabel="t", title="C4  δD_p/D_p, equator vs time")
    cb = (ax.x + ax.w + st.px(4), ax.y, st.px(5), ax.h)
    from .axes import colorbar as _cbar
    _cbar(page.surface, cb, norm, cmap, label="", style=st)
    page.notes(ax, f"one band per saved frame ({len(primary.frame_paths)}); no interpolation in time",
               "colour: " + _describe(norm))

    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    sources = "; ".join(f"{r_.folder}:{r_.case}" for r_ in runs)
    page.text(36, row_c + ch + 40, f"ForgePlotLib Carter sheet · {stamp} · sources: {sources}", 5.0,
              colour=(0.4, 0.4, 0.4, 1))
    return page


def _describe(norm: Norm) -> str:
    from .axes import describe_norm
    return describe_norm(norm)
