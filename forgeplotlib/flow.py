"""Vector and tensor primitives: line integral convolution, split
meridional views and metric strain glyphs."""

from __future__ import annotations

import numpy as np

from .axes import Axes
from .frame import FieldFrame
from .render import Norm, Raster, View, apply_colormap, auto_norm, colormap_lut, sample


def _bilinear(image: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    h, w = image.shape[:2]
    x = np.clip(x - 0.5, 0, w - 1.001)
    y = np.clip(y - 0.5, 0, h - 1.001)
    i, j = x.astype(int), y.astype(int)
    tx, ty = x - i, y - j
    if image.ndim == 3:
        tx, ty = tx[..., None], ty[..., None]
    return ((1 - ty) * ((1 - tx) * image[j, i] + tx * image[j, i + 1])
            + ty * ((1 - tx) * image[j + 1, i] + tx * image[j + 1, i + 1]))


def lic(vx: np.ndarray, vy: np.ndarray, *, length: float = 24.0, step: float = 0.5,
        seed: int = 7, mask: np.ndarray | None = None) -> np.ndarray:
    """Line integral convolution of white noise along a pixel-space field.

    vx, vy are in pixel axes (y down). Returns intensity in [0, 1] with the
    noise's mean removed and contrast normalised.
    """

    h, w = vx.shape
    rng = np.random.default_rng(seed)
    noise = rng.random((h, w))
    mag = np.hypot(vx, vy)
    with np.errstate(invalid="ignore", divide="ignore"):
        ux = np.where(mag > 0, vx / mag, 0.0)
        uy = np.where(mag > 0, vy / mag, 0.0)
    field = np.stack([ux, uy], axis=-1)
    X0, Y0 = np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5)
    steps = int(length / step)
    total = noise.copy()
    weight = np.ones_like(noise)
    for direction in (1.0, -1.0):
        X, Y = X0.copy(), Y0.copy()
        for k in range(1, steps + 1):
            # midpoint (RK2) step along the unit field
            d1 = _bilinear(field, X, Y)
            d2 = _bilinear(field, X + 0.5 * step * direction * d1[..., 0], Y + 0.5 * step * direction * d1[..., 1])
            X = X + step * direction * d2[..., 0]
            Y = Y + step * direction * d2[..., 1]
            wk = 0.5 * (1 + np.cos(np.pi * k / (steps + 1)))  # Hann taper
            total += wk * _bilinear(noise, X, Y)
            weight += wk
    out = total / weight
    valid = mask if mask is not None else np.ones_like(out, bool)
    lo, hi = np.percentile(out[valid], [1, 99]) if valid.any() else (0, 1)
    return np.clip((out - lo) / max(hi - lo, 1e-12), 0, 1)


def render_lic(frame: FieldFrame, vx_key: str, vz_key: str, view: View, *, colour_key: str | None = None,
               norm: Norm | None = None, colormap: str = "cividis", length: float = 24.0,
               contrast: float = 0.65) -> Raster:
    """LIC texture of the in-plane (x, z) vector, tinted by colour_key
    (default: the in-plane magnitude). On the meridian plane the azimuthal
    component is invisible to LIC, so pass it as colour_key to show it."""

    vx, cov = sample(frame.fields[vx_key], frame.grid, frame.specs[vx_key].parity, view)
    vz, _ = sample(frame.fields[vz_key], frame.grid, frame.specs[vz_key].parity, view)
    texture = lic(vx, -vz, length=length, mask=cov)  # pixel y points down
    if colour_key:
        values, _ = sample(frame.fields[colour_key], frame.grid, frame.specs[colour_key].parity, view)
        spec = frame.specs[colour_key]
        norm = norm or auto_norm(frame.fields[colour_key], spec)
    else:
        values = np.hypot(vx, vz)
        from .frame import FieldSpec
        spec = FieldSpec("in_plane", "in-plane magnitude", norm="linear")
        norm = norm or auto_norm(np.hypot(frame.fields[vx_key], frame.fields[vz_key]), spec)
    base = apply_colormap(norm(values), colormap_lut(colormap))
    shade = (1 - contrast) + contrast * texture
    rgba = base.copy()
    rgba[..., :3] *= shade[..., None]
    rgba[..., 3] = np.where(cov, 1.0, 0.0)
    label = f"({frame.specs[vx_key].label.split()[0]}, {frame.specs[vz_key].label.split()[0]}) streamlines"
    return Raster(f"{vx_key}+{vz_key}", label, rgba, values, cov, norm, colormap, view)


def render_split(left: FieldFrame, right: FieldFrame, key: str, view: View, *, norm: Norm | None = None,
                 colormap: str | None = None, percentile: float | None = None) -> Raster:
    """One field from two runs: left (x < axis) shows `left` as its parity
    image, right shows `right`. Both halves always share one colour range."""

    spec = right.specs[key]
    axis = right.grid.symmetry_axis or 0.0
    lv, lc = sample(left.fields[key], left.grid, spec.parity, view)
    rv, rc = sample(right.fields[key], right.grid, spec.parity, view)
    X, _ = view.coordinates()
    use_left = X < axis
    values = np.where(use_left, lv, rv)
    coverage = np.where(use_left, lc, rc)
    if norm is None:
        both = np.concatenate([left.fields[key].ravel(), right.fields[key].ravel()])
        norm = auto_norm(both, spec, percentile=percentile)
    cmap = colormap or spec.colormap
    rgba = apply_colormap(norm(values), colormap_lut(cmap))
    rgba[..., 3] = np.where(coverage, 1.0, 0.0)
    return Raster(key, spec.label, rgba, values, coverage, norm, cmap, view)


def strain_glyphs(axes: Axes, frame: FieldFrame, *, spacing_px: float = 34.0, gain: float | None = None,
                  colormap: str = "coolwarm", outline=(0, 0, 0, 0.85), mirrored: bool = True) -> dict:
    """Ellipses for the in-plane conformal metric block [[xx, xz], [xz, zz]].

    At y = 0 the plane spans (x = rho, z); the third direction is phi, so
    gamma_tilde_yy is the phi-phi stretch and cannot be drawn as in-plane
    geometry. It fills each ellipse with colour instead. Returns the gain
    and the colour norm so the caller can label them.
    """

    view = axes.view()
    nx = max(1, int(axes.w / spacing_px))
    nz = max(1, int(axes.h / spacing_px))
    xs = axes.xlim[0] + (np.arange(nx) + 0.5) * (axes.xlim[1] - axes.xlim[0]) / nx
    zs = axes.ylim[0] + (np.arange(nz) + 0.5) * (axes.ylim[1] - axes.ylim[0]) / nz
    probe = View(axes.xlim[0], axes.xlim[1], axes.ylim[0], axes.ylim[1], nx, nz)

    def at(key: str) -> np.ndarray:
        v, _ = sample(frame.fields[key], frame.grid, frame.specs[key].parity, probe)
        return v[::-1]  # probe rows run top-down; flip to ascending z

    xx, xz, zz, yy = at("gamma_tilde_xx"), at("gamma_tilde_xz"), at("gamma_tilde_zz"), at("gamma_tilde_yy")
    dev = np.stack([np.stack([xx - 1, xz], -1), np.stack([xz, zz - 1], -1)], -2)
    lam, vec = np.linalg.eigh(dev)
    peak = float(np.abs(lam).max()) or 1.0
    gain = gain or 0.6 / peak
    norm = Norm("diverging", -float(np.abs(yy - 1).max() or 1), float(np.abs(yy - 1).max() or 1), 0.0)
    lut = colormap_lut(colormap)
    radius = 0.36 * min((axes.xlim[1] - axes.xlim[0]) / nx, (axes.ylim[1] - axes.ylim[0]) / nz)
    t = np.linspace(0, 2 * np.pi, 49)
    circle = np.stack([np.cos(t), np.sin(t)], 1)
    for j, z in enumerate(zs):
        for i, x in enumerate(xs):
            if not mirrored and x < 0:
                continue
            axes_len = radius * np.clip(1 + gain * lam[j, i], 0.1, 3.0)
            shape = (circle * axes_len) @ vec[j, i].T
            fill = apply_colormap(norm(np.array([yy[j, i] - 1])), lut)[0]
            pts = axes.to_px(x + shape[:, 0], z + shape[:, 1])
            _fill_polygon(axes, pts, fill)
            axes.plot(x + shape[:, 0], z + shape[:, 1], outline, 0.5, closed=True)
    return {"gain": gain, "norm": norm, "peak": peak}


def _fill_polygon(axes: Axes, pts: np.ndarray, colour) -> None:
    """Small convex polygon fill with 4x4 supersampled coverage."""
    lo = np.floor(pts.min(0)).astype(int)
    hi = np.ceil(pts.max(0)).astype(int) + 1
    if (hi - lo).min() <= 0:
        return
    sub = 4
    xs = lo[0] + (np.arange((hi[0] - lo[0]) * sub) + 0.5) / sub
    ys = lo[1] + (np.arange((hi[1] - lo[1]) * sub) + 0.5) / sub
    X, Y = np.meshgrid(xs, ys)
    inside = np.ones_like(X, bool)
    edges = np.roll(pts, -1, 0) - pts
    orientation = np.sign(np.sum(pts[:, 0] * np.roll(pts[:, 1], -1) - np.roll(pts[:, 0], -1) * pts[:, 1])) or 1
    for p, e in zip(pts, edges):
        inside &= orientation * (e[0] * (Y - p[1]) - e[1] * (X - p[0])) >= 0
    cov = inside.reshape(hi[1] - lo[1], sub, hi[0] - lo[0], sub).mean(axis=(1, 3))
    axes.s.coverage_over(cov, colour, int(lo[0]), int(lo[1]))


def isolines(axes: Axes, frame: FieldFrame, key: str, levels, colour, width: float = 0.5) -> None:
    """Antialiased contour lines in one vectorised pass.

    Coverage comes from the first-order distance |f - c| / |grad f| in pixels,
    so every line has the same width wherever the gradient is resolved.
    Lines are clipped to the grid's coverage. Max-combined, so crossings and
    nearby levels never double the alpha.
    """

    view = axes.view()
    values, cov = sample(frame.fields[key], frame.grid, frame.specs[key].parity, view)
    gy, gx = np.gradient(values)
    grad = np.hypot(gx, gy)
    half = 0.5 * axes.style.px(width)
    total = np.zeros_like(values)
    for c in levels:
        with np.errstate(invalid="ignore", divide="ignore"):
            d = np.where(grad > 0, np.abs(values - c) / grad, np.inf)
        total = np.maximum(total, np.clip(half + 0.5 - d, 0.0, 1.0))
    total *= cov
    axes.s.coverage_over(total, colour, axes.x, axes.y)
