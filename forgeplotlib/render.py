"""Turn FieldFrame arrays into float RGBA rasters at a chosen size.

The raster size is always an explicit choice of the caller: nothing here
ties it to the solver grid or to any canvas size.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .frame import FieldFrame, FieldSpec, Grid2D

VIEWS = ("meridian", "mirrored")


@dataclass(frozen=True)
class View:
    """Physical window and pixel size of a raster.

    Pixel (px, py) has its centre at
    x = x0 + (px + 0.5) * (x1 - x0) / width,  y = y1 - (py + 0.5) * (y1 - y0) / height
    (vertical axis points up, as in a plot).
    """

    x0: float
    x1: float
    y0: float
    y1: float
    width: int
    height: int

    def coordinates(self) -> tuple[np.ndarray, np.ndarray]:
        xs = self.x0 + (np.arange(self.width) + 0.5) * (self.x1 - self.x0) / self.width
        ys = self.y1 - (np.arange(self.height) + 0.5) * (self.y1 - self.y0) / self.height
        return np.meshgrid(xs, ys)

    def to_json(self) -> dict[str, Any]:
        return {"x0": self.x0, "x1": self.x1, "y0": self.y0, "y1": self.y1,
                "width": self.width, "height": self.height,
                "pixel_centre": "x = x0 + (px + 0.5)(x1 - x0)/width; y = y1 - (py + 0.5)(y1 - y0)/height"}

    @staticmethod
    def from_json(data: dict[str, Any]) -> "View":
        return View(data["x0"], data["x1"], data["y0"], data["y1"], data["width"], data["height"])


def make_view(grid: Grid2D, kind: str = "mirrored", *, width: int | None = None,
              height: int | None = None, window: tuple[float, float, float, float] | None = None) -> View:
    """Choose a window and size. Give width, height or both; a missing one keeps square pixels."""

    if kind not in VIEWS:
        raise ValueError(f"view must be one of {VIEWS}")
    if window is None:
        a0, a1 = grid.extent(0)
        b0, b1 = grid.extent(1)
        if kind == "mirrored":
            if grid.symmetry_axis is None:
                raise ValueError("a mirrored view needs a grid with a symmetry axis")
            s = grid.symmetry_axis
            a0, a1 = 2 * s - a1, a1
        window = (a0, a1, b0, b1)
    x0, x1, y0, y1 = window
    aspect = (x1 - x0) / (y1 - y0)
    if width is None and height is None:
        raise ValueError("choose a raster width or height")
    if width is None:
        width = max(1, round(height * aspect))
    if height is None:
        height = max(1, round(width / aspect))
    return View(x0, x1, y0, y1, int(width), int(height))


def sample(values: np.ndarray, grid: Grid2D, parity: float, view: View) -> tuple[np.ndarray, np.ndarray]:
    """Bilinear samples at the view's pixel centres, and a coverage mask.

    Across a symmetry axis the field is extended with its parity image,
    exactly as the cartoon derivative stencils see it. Outside the grid the
    mask is False.
    """

    array = np.asarray(values, dtype=np.float64)
    origin_x, (hx, hy) = grid.origins[0], grid.spacing
    if grid.symmetry_axis is not None:
        if abs(origin_x - grid.symmetry_axis) > 1e-9 * max(1.0, abs(origin_x)):
            raise ValueError("symmetry axis must coincide with the grid's inner edge")
        array = np.concatenate([parity * array[:, ::-1], array], axis=1)
        origin_x = origin_x - grid.shape[0] * hx
    rows, cols = array.shape
    X, Y = view.coordinates()
    fx = (X - origin_x) / hx - 0.5
    fy = (Y - grid.origins[1]) / hy - 0.5
    inside = (fx >= -0.5) & (fx <= cols - 0.5) & (fy >= -0.5) & (fy <= rows - 0.5)
    fx = np.clip(fx, 0.0, cols - 1.0)
    fy = np.clip(fy, 0.0, rows - 1.0)
    ix = np.minimum(fx.astype(int), cols - 2) if cols > 1 else np.zeros_like(fx, dtype=int)
    iy = np.minimum(fy.astype(int), rows - 2) if rows > 1 else np.zeros_like(fy, dtype=int)
    tx, ty = fx - ix, fy - iy
    x1 = np.minimum(ix + 1, cols - 1)
    y1 = np.minimum(iy + 1, rows - 1)
    out = ((1 - ty) * ((1 - tx) * array[iy, ix] + tx * array[iy, x1])
           + ty * ((1 - tx) * array[y1, ix] + tx * array[y1, x1]))
    return out, inside


@dataclass(frozen=True)
class Norm:
    kind: str
    vmin: float
    vmax: float
    center: float = 0.0
    linthresh: float = 0.0

    def __call__(self, values: np.ndarray) -> np.ndarray:
        v = np.asarray(values, dtype=np.float64)
        if self.kind == "log":
            lo, hi = np.log10(self.vmin), np.log10(self.vmax)
            t = (np.log10(np.maximum(v, self.vmin)) - lo) / max(hi - lo, 1e-300)
        elif self.kind == "symlog":
            f = lambda u: np.sign(u) * np.log10(1.0 + np.abs(u) / self.linthresh)
            span = max(f(np.array(self.vmax - self.center)), 1e-300)
            t = 0.5 + 0.5 * f(v - self.center) / span
        else:  # linear, diverging (diverging has vmin/vmax symmetric about centre)
            t = (v - self.vmin) / max(self.vmax - self.vmin, 1e-300)
        return np.clip(t, 0.0, 1.0)

    def to_json(self) -> dict[str, Any]:
        return {"kind": self.kind, "vmin": self.vmin, "vmax": self.vmax,
                "center": self.center, "linthresh": self.linthresh}


def auto_norm(values: np.ndarray, spec: FieldSpec, *, percentile: float | None = None) -> Norm:
    """Range from the data. percentile clips both tails (e.g. 0.5) for spiky fields."""

    finite = np.asarray(values)[np.isfinite(values)]
    if finite.size == 0:
        return Norm("linear", 0.0, 1.0)
    lo_q, hi_q = (percentile, 100 - percentile) if percentile else (0.0, 100.0)
    if spec.norm in ("diverging", "symlog"):
        dev = np.abs(finite - spec.center)
        half = float(np.percentile(dev, hi_q)) or 1.0
        if spec.norm == "symlog":
            # Adaptive threshold: the linear core covers the quietest tenth of
            # the field, so small waves sit in the log range instead of
            # vanishing into it. describe_norm prints the value on the bar.
            nonzero = dev[dev > 0]
            linthresh = float(np.percentile(nonzero, 10)) if nonzero.size else half * 1e-3
            linthresh = min(max(linthresh, half * 1e-8), half * 0.1)
            return Norm("symlog", spec.center - half, spec.center + half, spec.center, linthresh)
        return Norm("diverging", spec.center - half, spec.center + half, spec.center)
    if spec.norm == "log":
        positive = finite[finite > 0]
        if positive.size == 0:
            return Norm("linear", float(finite.min()), float(finite.max()) or 1.0)
        return Norm("log", float(np.percentile(positive, lo_q)), float(np.percentile(positive, hi_q)))
    lo, hi = float(np.percentile(finite, lo_q)), float(np.percentile(finite, hi_q))
    return Norm("linear", lo, hi if hi > lo else lo + 1.0)


def colormap_lut(name: str, size: int = 1024) -> np.ndarray:
    """(size, 4) float RGBA. Uses matplotlib's tables when available."""

    try:
        from matplotlib import colormaps
        return np.asarray(colormaps[name].resampled(size)(np.linspace(0, 1, size)), dtype=np.float64)
    except (ImportError, KeyError):
        ramp = np.linspace(0, 1, size)
        return np.stack([ramp, ramp, ramp, np.ones(size)], axis=1)


def apply_colormap(t: np.ndarray, lut: np.ndarray) -> np.ndarray:
    position = np.clip(t, 0, 1) * (len(lut) - 1)
    low = np.floor(position).astype(int)
    high = np.minimum(low + 1, len(lut) - 1)
    frac = (position - low)[..., None]
    return lut[low] * (1 - frac) + lut[high] * frac


@dataclass
class Raster:
    key: str
    label: str
    rgba: np.ndarray  # (H, W, 4) float in [0, 1], straight alpha
    values: np.ndarray  # sampled physical values (H, W)
    coverage: np.ndarray  # bool (H, W)
    norm: Norm
    colormap: str
    view: View


def render_field(frame: FieldFrame, key: str, view: View, *, norm: Norm | None = None,
                 colormap: str | None = None, percentile: float | None = None) -> Raster:
    spec = frame.specs[key]
    values, coverage = sample(frame.fields[key], frame.grid, spec.parity, view)
    if norm is None:
        norm = auto_norm(frame.fields[key], spec, percentile=percentile)
    cmap = colormap or spec.colormap
    rgba = apply_colormap(norm(values), colormap_lut(cmap))
    rgba[..., 3] = np.where(coverage, rgba[..., 3], 0.0)
    return Raster(key, spec.label, rgba, values, coverage, norm, cmap, view)


def axis_overlay(frame: FieldFrame, view: View, *, colour=(1.0, 1.0, 1.0, 0.85),
                 dash: int = 8) -> np.ndarray:
    """Transparent RGBA with a dashed line on the symmetry axis and the grid outline."""

    out = np.zeros((view.height, view.width, 4), dtype=np.float64)
    px_per_x = view.width / (view.x1 - view.x0)
    py_per_y = view.height / (view.y1 - view.y0)

    def column(x: float) -> int | None:
        c = int(np.floor((x - view.x0) * px_per_x))
        return c if 0 <= c < view.width else None

    def row(y: float) -> int | None:
        r = int(np.floor((view.y1 - y) * py_per_y))
        return r if 0 <= r < view.height else None

    if frame.grid.symmetry_axis is not None:
        c = column(frame.grid.symmetry_axis)
        if c is not None:
            on = (np.arange(view.height) // dash) % 2 == 0
            out[on, c] = colour
    a0, a1 = frame.grid.extent(0)
    if frame.grid.symmetry_axis is not None and view.x0 < frame.grid.symmetry_axis:
        a0 = 2 * frame.grid.symmetry_axis - a1
    b0, b1 = frame.grid.extent(1)
    edge = (colour[0], colour[1], colour[2], colour[3] * 0.5)
    for x in (a0, a1):
        c = column(x - 1e-12 if x == a1 else x)
        if c is not None:
            out[:, c] = edge
    for y in (b0, b1):
        r = row(y + 1e-12 if y == b0 else y)
        if r is not None:
            out[r, :] = edge
    return out
