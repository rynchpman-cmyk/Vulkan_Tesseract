"""Exact geometry from run metadata: MOTS surfaces, punctures, constraint
masks and the grid's own cells.

Horizons are evaluated from their stored spectral coefficients with the
solver's own basis (tesseract_nr.kkt_horizon.real_spherical_harmonic), so
the drawn curve is the surface the finder converged to, not a contour
guess on the grid.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .axes import Axes
from .frame import Grid2D

HORIZON_STYLE = {
    "common_outer": dict(width=1.3, dash=None),
    "common_inner": dict(width=1.0, dash=(3.0, 1.6)),
    "individual_plus": dict(width=0.9, dash=None),
    "individual_minus": dict(width=0.9, dash=None),
}


@dataclass(frozen=True)
class Horizon:
    name: str
    center: tuple[float, float, float]
    modes: tuple[tuple[int, int], ...]
    coefficients: np.ndarray
    found: bool
    area: float
    irreducible_mass: float
    mean_radius: float

    def radius(self, theta: np.ndarray, phi: float | np.ndarray = 0.0) -> np.ndarray:
        from tesseract_nr.kkt_horizon import real_spherical_harmonic
        log_r = np.zeros_like(np.asarray(theta, dtype=float))
        for mode, c in zip(self.modes, self.coefficients):
            log_r = log_r + c * real_spherical_harmonic(mode, theta, phi)
        return np.exp(log_r)

    def meridian(self, samples: int = 1441, mirrored: bool = True) -> list[np.ndarray]:
        """(x, z) curves in the y = 0 plane: phi = 0 gives x = +r sin(theta),
        phi = pi gives the x < 0 half (the same surface, by axisymmetry,
        unless the stored modes carry m != 0 terms)."""

        theta = np.linspace(0.0, np.pi, samples)
        cx, _, cz = self.center
        curves = []
        for phi, sign in ((0.0, 1.0), (np.pi, -1.0)) if mirrored else ((0.0, 1.0),):
            r = self.radius(theta, phi)
            curves.append(np.stack([cx + sign * r * np.sin(theta), cz + r * np.cos(theta)], axis=1))
        return curves


def horizons(record: dict[str, Any], *, found_only: bool = True) -> list[Horizon]:
    out = []
    for group in ("common", "individual"):
        for name, h in (record.get(group) or {}).items():
            if not isinstance(h, dict) or "coefficients" not in h:
                continue
            if found_only and not h.get("found"):
                continue
            out.append(Horizon(
                name, tuple(h["center"]), tuple(tuple(m) for m in h["modes"]),
                np.asarray(h["coefficients"], dtype=float), bool(h.get("found")),
                float(h.get("area", np.nan)), float(h.get("irreducible_mass", np.nan)),
                float(h.get("coordinate_radius_mean", np.nan)),
            ))
    return out


def punctures(record: dict[str, Any]) -> list[float]:
    return [float(z) for z in record.get("puncture_z") or []]


@dataclass(frozen=True)
class ConstraintMasks:
    """The masks the observer used for the H and M norms (Cartesian patch)."""

    patch: tuple[float, float, float, float]  # x0, x1, z0, z1 of the observer patch
    boundary: float
    puncture: float
    puncture_z: tuple[float, ...]


def constraint_masks(record: dict[str, Any], config: dict[str, Any]) -> ConstraintMasks | None:
    c = record.get("constraints")
    layout = config.get("layout")
    if not c or not layout:
        return None
    (x0, _, z0), (lx, _, lz) = layout["origins"], layout["lengths"]
    return ConstraintMasks((x0, x0 + lx, z0, z0 + lz), float(c["boundary_mask_radius"]),
                           float(c["puncture_mask_radius"]), tuple(punctures(record)))


# -- drawing ----------------------------------------------------------------

def _pixel_coverage(axes: Axes, inside_distance) -> np.ndarray:
    """Analytic coverage from a signed distance (negative inside), in pixels."""
    X, Y = axes.view().coordinates()
    px = axes.w / (axes.xlim[1] - axes.xlim[0])
    return np.clip(0.5 - inside_distance(X, Y) * px, 0.0, 1.0)


def draw_masks(axes: Axes, masks: ConstraintMasks, colour=(1, 1, 1, 0.55)) -> None:
    """Hatch exactly the regions excluded from the interior constraint norms."""

    x0, x1, z0, z1 = masks.patch
    b = masks.boundary

    def excluded(X, Y):
        # distance to the interior rectangle shrunk by the boundary band (negative = excluded band/outside)
        inner = np.maximum.reduce([x0 + b - X, X - (x1 - b), z0 + b - Y, Y - (z1 - b)])
        d = -inner  # >0 inside the interior, <0 in the band
        for z in masks.puncture_z:
            d = np.minimum(d, np.hypot(X, Y - z) - masks.puncture)
        return d

    cov = _pixel_coverage(axes, excluded)
    axes.s.hatch(cov, axes.x, axes.y, colour, spacing=axes.style.px(2.2), width=axes.style.px(0.35))
    axes.frame_box(x0, x1, z0, z1, colour, 0.5)


def draw_horizons(axes: Axes, record: dict[str, Any], *, colour=(1, 1, 1, 1), mirrored: bool = True,
                  halo=(0, 0, 0, 0.55), which: tuple[str, ...] | None = None) -> list[Horizon]:
    drawn = []
    for h in horizons(record):
        if which and h.name not in which:
            continue
        style = HORIZON_STYLE.get(h.name, dict(width=0.9, dash=None))
        for curve in h.meridian(mirrored=mirrored):
            if halo:
                axes.plot(curve[:, 0], curve[:, 1], halo, style["width"] + 1.2, dash=style["dash"])
            axes.plot(curve[:, 0], curve[:, 1], colour, style["width"], dash=style["dash"])
        drawn.append(h)
    return drawn


def draw_punctures(axes: Axes, record: dict[str, Any], colour=(1, 1, 1, 1)) -> None:
    for z in punctures(record):
        axes.marker(0.0, z, (0, 0, 0, 0.6), 2.6, cross=True)
        axes.marker(0.0, z, colour, 2.0, cross=True)


def draw_cells(axes: Axes, grid: Grid2D, colour=(1, 1, 1, 0.35), *, mirrored: bool = True,
               minimum_pixels: float = 5.0) -> bool:
    """Grid-aligned cell boundaries, when cells are at least minimum_pixels wide."""

    hx, hz = grid.spacing
    if axes.w / (axes.xlim[1] - axes.xlim[0]) * hx < minimum_pixels:
        return False
    a0, a1 = grid.extent(0)
    if mirrored and grid.symmetry_axis is not None:
        a0 = 2 * grid.symmetry_axis - a1
    b0, b1 = grid.extent(1)
    xs = np.arange(np.ceil((max(axes.xlim[0], a0) - a0) / hx), np.floor((min(axes.xlim[1], a1) - a0) / hx) + 1)
    zs = np.arange(np.ceil((max(axes.ylim[0], b0) - b0) / hz), np.floor((min(axes.ylim[1], b1) - b0) / hz) + 1)
    for i in xs:
        x = a0 + i * hx
        axes.plot([x, x], list(axes.ylim), colour, 0.35)
    for j in zs:
        z = b0 + j * hz
        axes.plot(list(axes.xlim), [z, z], colour, 0.35)
    return True
