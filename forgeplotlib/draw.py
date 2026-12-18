"""ForgePlotLib's own rasterizer: a float RGBA surface with antialiased
lines, curves, discs, hatching and FreeType text.

Coordinates are pixels with (0, 0) at the top-left corner of the first
pixel, so pixel (i, j) has its centre at (i + 0.5, j + 0.5). Coverage is
computed analytically from the distance to each primitive (a one-pixel
box filter), so curves stay crisp at any resolution.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

import numpy as np

Colour = tuple[float, float, float] | tuple[float, float, float, float]

BLACK = (0.0, 0.0, 0.0, 1.0)
WHITE = (1.0, 1.0, 1.0, 1.0)


def rgba(colour: Colour | str) -> np.ndarray:
    if isinstance(colour, str):
        text = colour.lstrip("#")
        values = [int(text[i:i + 2], 16) / 255 for i in range(0, len(text), 2)]
        colour = tuple(values)  # type: ignore[assignment]
    c = np.asarray(colour, dtype=np.float64)
    return c if c.size == 4 else np.append(c, 1.0)


class Surface:
    """Premultiplied float RGBA image."""

    def __init__(self, width: int, height: int, background: Colour | None = WHITE) -> None:
        self.width, self.height = int(width), int(height)
        self.p = np.zeros((self.height, self.width, 4), dtype=np.float64)
        if background is not None:
            c = rgba(background)
            self.p[:] = np.append(c[:3] * c[3], c[3])

    # -- compositing ---------------------------------------------------
    def _over(self, region: tuple[slice, slice], colour: np.ndarray, coverage: np.ndarray) -> None:
        a = (coverage * colour[3])[..., None]
        src = np.concatenate([np.broadcast_to(colour[:3], a.shape[:-1] + (3,)) * a, a], axis=-1)
        self.p[region] = src + self.p[region] * (1.0 - a)

    def blit(self, image: np.ndarray, x: int, y: int, *, premultiplied: bool = False) -> None:
        """Composite a straight-alpha (H, W, 4) float image with its top-left at (x, y)."""

        h, w = image.shape[:2]
        x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + w, self.width), min(y + h, self.height)
        if x0 >= x1 or y0 >= y1:
            return
        src = image[y0 - y:y1 - y, x0 - x:x1 - x]
        if not premultiplied:
            src = np.concatenate([src[..., :3] * src[..., 3:4], src[..., 3:4]], axis=-1)
        self.p[y0:y1, x0:x1] = src + self.p[y0:y1, x0:x1] * (1.0 - src[..., 3:4])

    def coverage_over(self, coverage: np.ndarray, colour: Colour | str, x: int = 0, y: int = 0) -> None:
        h, w = coverage.shape
        x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + w, self.width), min(y + h, self.height)
        if x0 < x1 and y0 < y1:
            self._over((slice(y0, y1), slice(x0, x1)), rgba(colour), coverage[y0 - y:y1 - y, x0 - x:x1 - x])

    def straight(self) -> np.ndarray:
        a = self.p[..., 3:4]
        rgb = np.divide(self.p[..., :3], a, out=np.zeros_like(self.p[..., :3]), where=a > 0)
        return np.concatenate([rgb, a], axis=-1)

    # -- primitives ----------------------------------------------------
    def fill_rect(self, x0: float, y0: float, x1: float, y1: float, colour: Colour | str,
                  clip: tuple[float, float, float, float] | None = None) -> None:
        """Antialiased axis-aligned rectangle (fractional edges get partial coverage)."""

        if clip is not None:
            x0, y0, x1, y1 = max(x0, clip[0]), max(y0, clip[1]), min(x1, clip[2]), min(y1, clip[3])
        if x1 <= x0 or y1 <= y0:
            return
        ix0, iy0 = max(int(np.floor(x0)), 0), max(int(np.floor(y0)), 0)
        ix1, iy1 = min(int(np.ceil(x1)), self.width), min(int(np.ceil(y1)), self.height)
        if ix0 >= ix1 or iy0 >= iy1:
            return
        cx = np.clip(np.minimum(np.arange(ix0, ix1) + 1, x1) - np.maximum(np.arange(ix0, ix1), x0), 0, 1)
        cy = np.clip(np.minimum(np.arange(iy0, iy1) + 1, y1) - np.maximum(np.arange(iy0, iy1), y0), 0, 1)
        self._over((slice(iy0, iy1), slice(ix0, ix1)), rgba(colour), cy[:, None] * cx[None, :])

    def polyline(self, points: np.ndarray, colour: Colour | str, width: float = 1.0, *,
                 dash: tuple[float, float] | None = None, closed: bool = False,
                 clip: tuple[float, float, float, float] | None = None) -> None:
        """Antialiased polyline. Overlapping segments of one call share coverage
        (max, not sum), so joins never double in alpha."""

        pts = np.asarray(points, dtype=np.float64)
        pts = pts[np.isfinite(pts).all(axis=1)]
        if len(pts) < 2:
            return
        if closed:
            pts = np.vstack([pts, pts[:1]])
        segments = _dash(pts, dash) if dash else [pts]
        half = width / 2.0
        pad = half + 1.0
        lo = np.floor(pts.min(axis=0) - pad).astype(int)
        hi = np.ceil(pts.max(axis=0) + pad).astype(int)
        lo = np.maximum(lo, 0)
        hi = np.minimum(hi, (self.width, self.height))
        if clip is not None:
            lo = np.maximum(lo, np.floor(clip[:2]).astype(int))
            hi = np.minimum(hi, np.ceil(clip[2:]).astype(int))
        if (hi <= lo).any():
            return
        cov = np.zeros((hi[1] - lo[1], hi[0] - lo[0]))
        for run in segments:
            for a, b in zip(run[:-1], run[1:]):
                bx0 = max(int(np.floor(min(a[0], b[0]) - pad)), lo[0])
                by0 = max(int(np.floor(min(a[1], b[1]) - pad)), lo[1])
                bx1 = min(int(np.ceil(max(a[0], b[0]) + pad)), hi[0])
                by1 = min(int(np.ceil(max(a[1], b[1]) + pad)), hi[1])
                if bx0 >= bx1 or by0 >= by1:
                    continue
                X, Y = np.meshgrid(np.arange(bx0, bx1) + 0.5, np.arange(by0, by1) + 0.5)
                d = _segment_distance(X, Y, a, b)
                c = np.clip(half + 0.5 - d, 0.0, 1.0) if width >= 1 else np.clip(1.0 - d, 0, 1) * width
                view = cov[by0 - lo[1]:by1 - lo[1], bx0 - lo[0]:bx1 - lo[0]]
                np.maximum(view, c, out=view)
        if clip is not None:
            cov *= _clip_coverage(lo, hi, clip)
        self._over((slice(lo[1], hi[1]), slice(lo[0], hi[0])), rgba(colour), cov)

    def disc(self, cx: float, cy: float, radius: float, colour: Colour | str, *,
             ring: float | None = None) -> None:
        """Filled disc, or a ring of the given width when ring is set."""

        pad = radius + (ring or 0) + 1.5
        x0, y0 = max(int(cx - pad), 0), max(int(cy - pad), 0)
        x1, y1 = min(int(cx + pad) + 1, self.width), min(int(cy + pad) + 1, self.height)
        if x0 >= x1 or y0 >= y1:
            return
        X, Y = np.meshgrid(np.arange(x0, x1) + 0.5, np.arange(y0, y1) + 0.5)
        d = np.hypot(X - cx, Y - cy)
        cov = np.clip(ring / 2 + 0.5 - np.abs(d - radius), 0, 1) if ring else np.clip(radius + 0.5 - d, 0, 1)
        self._over((slice(y0, y1), slice(x0, x1)), rgba(colour), cov)

    def hatch(self, mask: np.ndarray, x: int, y: int, colour: Colour | str, *,
              spacing: float = 6.0, width: float = 1.2, angle: float = 45.0) -> None:
        """Hatch the pixels where mask (coverage in [0, 1]) is set."""

        h, w = mask.shape
        X, Y = np.meshgrid(np.arange(w) + x + 0.5, np.arange(h) + y + 0.5)
        t = np.radians(angle)
        u = (X * np.cos(t) + Y * np.sin(t)) / spacing
        d = np.abs(u - np.round(u)) * spacing
        self.coverage_over(np.clip(width / 2 + 0.5 - d, 0, 1) * mask, colour, x, y)

    # -- text ----------------------------------------------------------
    def text(self, x: float, y: float, string: str, size: float, colour: Colour | str = BLACK, *,
             anchor: str = "la", bold: bool = False, rotate: int = 0, mono: bool = False) -> tuple[int, int]:
        """FreeType text. anchor is PIL's two-letter anchor (l/m/r + a/m/s/d).
        rotate=90 draws bottom-to-top text (for vertical axis labels). Returns (w, h)."""

        from PIL import Image, ImageDraw

        if not string:
            return 0, 0
        font = _font(int(round(size)), bold, mono)
        left, top, right, bottom = font.getbbox(string, anchor=anchor)  # relative to the anchor point
        pad = 2
        image = Image.new("L", (right - left + 2 * pad, bottom - top + 2 * pad), 0)
        ax, ay = pad - left, pad - top  # anchor point inside the image
        ImageDraw.Draw(image).text((ax, ay), string, fill=255, font=font, anchor=anchor)
        cov = np.asarray(image, dtype=np.float64) / 255.0
        if rotate == 90:  # counter-clockwise: (row, col) -> (W - 1 - col, row)
            ax, ay = ay, image.width - ax
            cov = np.rot90(cov)
        self.coverage_over(cov, colour, int(round(x - ax)), int(round(y - ay)))
        return (right - left, bottom - top) if rotate == 0 else (bottom - top, right - left)

    def text_size(self, string: str, size: float, *, bold: bool = False) -> tuple[int, int]:
        font = _font(int(round(size)), bold, False)
        left, top, right, bottom = font.getbbox(string or " ")
        return right - left, bottom - top

    # -- output --------------------------------------------------------
    def save(self, path: str | Path, bits: int = 8, *, dpi: float | None = None) -> Path:
        from .png import encode_png, quantize
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(encode_png(quantize(self.straight(), bits), dpi=dpi))
        return destination


def _segment_distance(X: np.ndarray, Y: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    d = b - a
    length2 = float(d @ d)
    if length2 == 0.0:
        return np.hypot(X - a[0], Y - a[1])
    t = np.clip(((X - a[0]) * d[0] + (Y - a[1]) * d[1]) / length2, 0.0, 1.0)
    return np.hypot(X - (a[0] + t * d[0]), Y - (a[1] + t * d[1]))


def _dash(pts: np.ndarray, pattern: tuple[float, float]) -> list[np.ndarray]:
    on, off = pattern
    seg = np.diff(pts, axis=0)
    lengths = np.hypot(seg[:, 0], seg[:, 1])
    s = np.concatenate([[0.0], np.cumsum(lengths)])
    period = on + off
    runs: list[np.ndarray] = []
    start = 0.0
    while start < s[-1]:
        stop = min(start + on, s[-1])
        inner = (s > start) & (s < stop)
        piece = np.vstack([_at(pts, s, start), pts[inner], _at(pts, s, stop)])
        runs.append(piece)
        start += period
    return runs


def _at(pts: np.ndarray, s: np.ndarray, value: float) -> np.ndarray:
    return np.array([np.interp(value, s, pts[:, 0]), np.interp(value, s, pts[:, 1])])


def _clip_coverage(lo: np.ndarray, hi: np.ndarray, clip: tuple[float, float, float, float]) -> np.ndarray:
    xs = np.arange(lo[0], hi[0])
    ys = np.arange(lo[1], hi[1])
    cx = np.clip(np.minimum(xs + 1, clip[2]) - np.maximum(xs, clip[0]), 0, 1)
    cy = np.clip(np.minimum(ys + 1, clip[3]) - np.maximum(ys, clip[1]), 0, 1)
    return cy[:, None] * cx[None, :]


def _font_dir() -> Path | None:
    try:
        import matplotlib  # used only as a source of the DejaVu font files
        return Path(matplotlib.__file__).parent / "mpl-data" / "fonts" / "ttf"
    except ImportError:
        return None


@lru_cache(maxsize=64)
def _font(size: int, bold: bool, mono: bool):
    from PIL import ImageFont

    name = "DejaVuSans" + ("Mono" if mono else "") + ("-Bold" if bold else "") + ".ttf"
    candidates = []
    folder = _font_dir()
    if folder:
        candidates.append(folder / name)
    windows = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"
    candidates += [windows / ("consola.ttf" if mono else ("segoeuib.ttf" if bold else "segoeui.ttf"))]
    for path in candidates:
        if path.exists():
            return ImageFont.truetype(str(path), size)
    return ImageFont.load_default(size)
