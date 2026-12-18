"""Axes, ticks, colour bars and scale bars on a Surface.

One Axes class serves field panels (linear, equal-aspect, image underneath)
and line plots (linear or log scales). Field images are rendered at the
exact pixel size of the axes rectangle, never resampled afterwards.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .draw import BLACK, Surface, rgba
from .render import Norm, View, apply_colormap, colormap_lut

SUPERSCRIPT = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")

# Okabe-Ito: distinguishable for common colour-vision deficiencies.
CYCLE = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#000000"]


@dataclass
class Style:
    """Sizes in points; scale = pixels per point (dpi / 72)."""

    scale: float = 300 / 72
    font: float = 8.0
    small: float = 6.5
    title: float = 9.0
    line: float = 1.0
    frame: float = 0.7
    tick: float = 3.0
    ink: tuple = BLACK
    grid: tuple = (0.0, 0.0, 0.0, 0.12)

    def px(self, points: float) -> float:
        return points * self.scale


def nice_step(span: float, target: int = 5) -> float:
    raw = span / max(target, 1)
    if raw <= 0 or not math.isfinite(raw):
        return 1.0
    power = 10 ** math.floor(math.log10(raw))
    for m in (1, 2, 2.5, 5, 10):
        if m * power >= raw:
            return m * power
    return 10 * power


def nice_ticks(lo: float, hi: float, target: int = 5) -> list[float]:
    step = nice_step(hi - lo, target)
    first = math.ceil(lo / step - 1e-9) * step
    ticks = []
    v = first
    while v <= hi + step * 1e-9:
        ticks.append(0.0 if abs(v) < step * 1e-9 else v)
        v += step
    return ticks


def log_ticks(lo: float, hi: float, target: int = 6) -> list[float]:
    a, b = math.ceil(math.log10(lo) - 1e-9), math.floor(math.log10(hi) + 1e-9)
    every = max(1, math.ceil((b - a + 1) / target))
    return [10.0 ** e for e in range(a, b + 1) if (e - a) % every == 0]


def decade(value: float) -> str:
    e = int(round(math.log10(abs(value))))
    return ("−" if value < 0 else "") + "10" + str(e).translate(SUPERSCRIPT)


def fmt(value: float, step: float | None = None) -> str:
    """Compact tick label; uses a×10ⁿ outside [1e-3, 1e4)."""

    if value == 0:
        return "0"
    a = abs(value)
    if 1e-3 <= a < 1e4:
        decimals = 0
        if step is not None:  # fewest decimals that represent the tick step exactly
            while decimals < 6 and abs(step * 10 ** decimals - round(step * 10 ** decimals)) > 1e-6:
                decimals += 1
        text = f"{value:.{min(decimals, 6)}f}" if step is not None else f"{value:.4g}"
        return text.replace("-", "−")
    e = math.floor(math.log10(a))
    m = value / 10 ** e
    if abs(abs(m) - 1) < 1e-9:
        return decade(value)
    return f"{m:.3g}".replace("-", "−") + "×10" + str(e).translate(SUPERSCRIPT)


def _is_decade(value: float) -> bool:
    return value > 0 and abs(math.log10(value) - round(math.log10(value))) < 1e-9


class Axes:
    def __init__(self, surface: Surface, rect: tuple[int, int, int, int],
                 xlim: tuple[float, float], ylim: tuple[float, float], *,
                 xscale: str = "linear", yscale: str = "linear", style: Style | None = None) -> None:
        self.s = surface
        self.x, self.y, self.w, self.h = (int(round(v)) for v in rect)
        self.xlim, self.ylim = xlim, ylim
        self.xscale, self.yscale = xscale, yscale
        self.style = style or Style()
        self.legend_items: list[tuple[str, str, float, tuple | None]] = []
        self.fixed_ticks: dict[str, list[float]] = {}

    # -- transforms ----------------------------------------------------
    def _t(self, v: np.ndarray, lim: tuple[float, float], scale: str) -> np.ndarray:
        v = np.asarray(v, dtype=np.float64)
        if scale == "log":
            with np.errstate(divide="ignore", invalid="ignore"):
                v = np.where(v > 0, np.log10(v), np.nan)
            lim = (math.log10(lim[0]), math.log10(lim[1]))
        return (v - lim[0]) / (lim[1] - lim[0])

    def to_px(self, x, y) -> np.ndarray:
        u = self._t(x, self.xlim, self.xscale)
        v = self._t(y, self.ylim, self.yscale)
        return np.stack([self.x + u * self.w, self.y + (1 - v) * self.h], axis=-1)

    @property
    def clip(self) -> tuple[float, float, float, float]:
        return (self.x, self.y, self.x + self.w, self.y + self.h)

    def view(self) -> View:
        """Exact View for an image filling this axes."""
        return View(self.xlim[0], self.xlim[1], self.ylim[0], self.ylim[1], self.w, self.h)

    # -- content -------------------------------------------------------
    def image(self, image_rgba: np.ndarray) -> None:
        if image_rgba.shape[:2] != (self.h, self.w):
            raise ValueError(f"image {image_rgba.shape[:2]} does not match axes {(self.h, self.w)}")
        self.s.blit(image_rgba, self.x, self.y)

    def plot(self, x, y, colour="#0072B2", width: float | None = None, *, dash=None,
             label: str | None = None, marker: float | None = None, closed: bool = False) -> None:
        pts = self.to_px(x, y)
        lw = self.style.px(width or self.style.line)
        dash_px = tuple(self.style.px(d) for d in dash) if dash else None
        self.s.polyline(pts, colour, lw, dash=dash_px, clip=self.clip, closed=closed)
        if marker:
            for px, py in pts[np.isfinite(pts).all(axis=1)]:
                if self.clip[0] <= px <= self.clip[2] and self.clip[1] <= py <= self.clip[3]:
                    self.s.disc(px, py, self.style.px(marker), colour)
        if label:
            self.legend_items.append((label, colour, width or self.style.line, dash))

    def marker(self, x: float, y: float, colour, size: float = 2.0, *, ring: bool = False,
               cross: bool = False) -> None:
        px, py = self.to_px(x, y)
        r = self.style.px(size)
        if cross:
            lw = self.style.px(0.8)
            self.s.polyline(np.array([[px - r, py], [px + r, py]]), colour, lw, clip=self.clip)
            self.s.polyline(np.array([[px, py - r], [px, py + r]]), colour, lw, clip=self.clip)
        else:
            self.s.disc(px, py, r, colour, ring=self.style.px(0.7) if ring else None)

    def hline(self, y: float, colour, width: float = 0.6, dash=(3, 2)) -> None:
        self.plot(list(self.xlim), [y, y], colour, width, dash=dash)

    def vline(self, x: float, colour, width: float = 0.6, dash=(3, 2)) -> None:
        self.plot([x, x], list(self.ylim), colour, width, dash=dash)

    def text(self, x: float, y: float, string: str, *, size: float | None = None, colour=None,
             anchor: str = "la", bold: bool = False, data: bool = True) -> None:
        px, py = self.to_px(x, y) if data else (self.x + x * self.w, self.y + (1 - y) * self.h)
        self.s.text(px, py, string, self.style.px(size or self.style.small), colour or self.style.ink,
                    anchor=anchor, bold=bold)

    # -- decoration ----------------------------------------------------
    def ticks(self, axis: str) -> list[float]:
        lim, scale = (self.xlim, self.xscale) if axis == "x" else (self.ylim, self.yscale)
        if axis in self.fixed_ticks:
            return self.fixed_ticks[axis]
        if scale == "log":
            return log_ticks(*lim)
        target = max(3, int((self.w if axis == "x" else self.h) / self.style.px(30)))
        return [t for t in nice_ticks(*lim, target) if lim[0] - 1e-12 <= t <= lim[1] + 1e-12]

    def decorate(self, *, xlabel: str = "", ylabel: str = "", title: str = "", grid: bool = False,
                 xticklabels: bool = True, yticklabels: bool = True, frame_colour=None) -> None:
        st, s = self.style, self.s
        ink = frame_colour or st.ink
        tick = st.px(st.tick)
        lw = st.px(st.frame)
        xt, yt = self.ticks("x"), self.ticks("y")
        xstep = (xt[1] - xt[0]) if len(xt) > 1 and self.xscale == "linear" else None
        ystep = (yt[1] - yt[0]) if len(yt) > 1 and self.yscale == "linear" else None
        if grid:
            for t in xt:
                self.plot([t, t], list(self.ylim), st.grid, 0.5)
            for t in yt:
                self.plot(list(self.xlim), [t, t], st.grid, 0.5)
        x0, y0, x1, y1 = self.x, self.y, self.x + self.w, self.y + self.h
        s.polyline(np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], float), ink, lw, closed=True)
        fs = st.px(st.font)
        for t in xt:
            px = float(self.to_px(t, self.ylim[0])[0])
            s.polyline(np.array([[px, y1], [px, y1 + tick]]), ink, lw)
            if xticklabels:
                label = decade(t) if self.xscale == "log" and _is_decade(t) else fmt(t, xstep)
                s.text(px, y1 + tick * 1.6, label, fs * 0.9, ink, anchor="ma")
        widest = 0
        for t in yt:
            py = float(self.to_px(self.xlim[0], t)[1])
            s.polyline(np.array([[x0 - tick, py], [x0, py]]), ink, lw)
            if yticklabels:
                label = decade(t) if self.yscale == "log" and _is_decade(t) else fmt(t, ystep)
                w, _ = s.text(x0 - tick * 1.6, py, label, fs * 0.9, ink, anchor="rm")
                widest = max(widest, w)
        if xlabel:
            s.text((x0 + x1) / 2, y1 + tick * 1.6 + fs * 1.35, xlabel, fs, ink, anchor="ma")
        if ylabel:
            s.text(x0 - tick * 1.6 - widest - fs * 0.45, (y0 + y1) / 2, ylabel, fs, ink, anchor="md", rotate=90)
        if title:
            s.text(x0, y0 - st.px(4), title, st.px(st.title), ink, anchor="ld", bold=True)

    def legend(self, where: str = "ur") -> None:
        if not self.legend_items:
            return
        st, s = self.style, self.s
        fs = st.px(st.small)
        row = fs * 1.45
        sample = st.px(14)
        width = sample + fs * 0.6 + max(s.text_size(l, fs)[0] for l, *_ in self.legend_items) + fs
        height = row * len(self.legend_items) + fs * 0.5
        pad = st.px(4)
        x = self.x + self.w - width - pad if where[1] == "r" else self.x + pad
        y = self.y + pad if where[0] == "u" else self.y + self.h - height - pad
        s.fill_rect(x, y, x + width, y + height, (1, 1, 1, 0.85))
        for i, (label, colour, width_pt, dash) in enumerate(self.legend_items):
            cy = y + fs * 0.25 + row * (i + 0.5)
            dash_px = tuple(st.px(d) for d in dash) if dash else None
            s.polyline(np.array([[x + fs * 0.5, cy], [x + fs * 0.5 + sample, cy]]), colour,
                       st.px(width_pt), dash=dash_px)
            s.text(x + fs + sample, cy, label, fs, st.ink, anchor="lm")

    def scalebar(self, length: float | None = None, unit: str = "M", colour=(1, 1, 1, 1)) -> None:
        span = self.xlim[1] - self.xlim[0]
        length = length or nice_step(span * 0.2, 1)
        st = self.style
        x = self.x + st.px(6)
        y = self.y + self.h - st.px(7)
        w = length / span * self.w
        self.s.fill_rect(x, y - st.px(1.2), x + w, y, colour)
        self.s.text(x + w / 2, y - st.px(2.5), f"{fmt(length)} {unit}".strip(), st.px(st.small), colour,
                    anchor="md")

    def frame_box(self, x0: float, x1: float, y0: float, y1: float, colour, width: float = 0.8) -> None:
        self.plot([x0, x1, x1, x0], [y0, y0, y1, y1], colour, width, closed=True)


# -- colour bars -----------------------------------------------------------

def colorbar_ticks(norm: Norm) -> list[float]:
    if norm.kind == "log":
        return log_ticks(norm.vmin, norm.vmax, 5)
    if norm.kind == "symlog":
        top = norm.vmax - norm.center
        ticks = [norm.center]
        e0 = math.ceil(math.log10(norm.linthresh))
        e1 = math.floor(math.log10(top))
        exps = list(range(e0, e1 + 1))
        if len(exps) > 3:
            exps = exps[::math.ceil(len(exps) / 3)]
        for e in exps:
            ticks += [norm.center + 10.0 ** e, norm.center - 10.0 ** e]
        return sorted(ticks)
    return nice_ticks(norm.vmin, norm.vmax, 5)


def describe_norm(norm: Norm, percentile: float | None = None) -> str:
    """Every mapping is printed on its bar: nothing is chosen silently."""

    clip = f", clip p{percentile:g}" if percentile else ""
    if norm.kind == "symlog":
        return f"symlog · linear |v−{fmt(norm.center)}| < {fmt(norm.linthresh)}{clip}"
    if norm.kind == "log":
        return f"log [{fmt(norm.vmin)}, {fmt(norm.vmax)}]{clip}"
    if norm.kind == "diverging":
        return f"diverging about {fmt(norm.center)}{clip}"
    return f"linear{clip}"


def colorbar(surface: Surface, rect: tuple[int, int, int, int], norm: Norm, colormap: str, *,
             label: str = "", caption: str | None = None, style: Style | None = None) -> None:
    """Vertical colour bar; label on the right, mapping caption underneath."""

    st = style or Style()
    x, y, w, h = (int(round(v)) for v in rect)
    t = np.linspace(1, 0, h)[:, None] * np.ones((1, w))
    if norm.kind == "symlog":
        pass  # t is already the normalised coordinate
    image = apply_colormap(t, colormap_lut(colormap))
    surface.blit(image, x, y)
    ink = st.ink
    lw = st.px(st.frame)
    surface.polyline(np.array([[x, y], [x + w, y], [x + w, y + h], [x, y + h]], float), ink, lw, closed=True)
    fs = st.px(st.small)
    widest = 0
    ticks = [v for v in colorbar_ticks(norm) if norm.vmin - 1e-12 <= v <= norm.vmax + 1e-12]
    step = (ticks[1] - ticks[0]) if norm.kind in ("linear", "diverging") and len(ticks) > 1 else None
    # Thin labels that would collide: keep the centre, then the largest magnitudes first.
    kept: list[tuple[float, float]] = []
    for value in sorted(ticks, key=lambda v: (v != norm.center, -abs(v - norm.center))):
        py = y + (1 - float(norm(np.array([value]))[0])) * h
        if all(abs(py - q) >= fs * 1.25 for _, q in kept):
            kept.append((value, py))
    for value, py in sorted(kept, key=lambda item: item[1]):
        surface.polyline(np.array([[x + w, py], [x + w + st.px(2), py]]), ink, lw)
        text = decade(value) if norm.kind in ("log", "symlog") and value != norm.center else fmt(value, step)
        tw, _ = surface.text(x + w + st.px(3), py, text, fs, ink, anchor="lm")
        widest = max(widest, tw)
    if label:
        surface.text(x + w + st.px(4) + widest + fs * 0.9, y + h / 2, label, st.px(st.font), ink,
                     anchor="ma", rotate=90)
    if caption:
        surface.text(x, y + h + st.px(3), caption, fs * 0.9, ink, anchor="la")
