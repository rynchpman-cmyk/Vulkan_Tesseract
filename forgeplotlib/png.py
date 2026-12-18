"""Minimal PNG encoder for float RGBA rasters (8- or 16-bit, straight alpha)."""

from __future__ import annotations

import struct
import zlib
from pathlib import Path

import numpy as np


def quantize(rgba: np.ndarray, bits: int = 8, *, dither: bool = True, seed: int = 0) -> np.ndarray:
    """Float [0, 1] RGBA to uint8/uint16. 8-bit gets triangular dither so
    smooth fields do not band; 16-bit is rounded plainly."""

    if bits not in (8, 16):
        raise ValueError("bits must be 8 or 16")
    top = (1 << bits) - 1
    scaled = np.clip(rgba, 0.0, 1.0) * top
    if bits == 8 and dither:
        rng = np.random.default_rng(seed)
        noise = rng.random(scaled.shape) - rng.random(scaled.shape)
        noise[..., 3] = 0.0  # keep alpha exact so coverage edges stay crisp
        scaled = scaled + noise
    return np.clip(np.rint(scaled), 0, top).astype(np.uint8 if bits == 8 else ">u2")


def encode_png(pixels: np.ndarray, dpi: float | None = None) -> bytes:
    """pixels: (H, W, 4) uint8 or big-endian uint16. dpi adds a pHYs chunk."""

    if pixels.ndim != 3 or pixels.shape[2] != 4:
        raise ValueError("expected (H, W, 4) RGBA")
    bits = 16 if pixels.dtype.itemsize == 2 else 8
    data = np.ascontiguousarray(pixels.astype(">u2" if bits == 16 else np.uint8))
    height, width = data.shape[:2]
    rows = data.reshape(height, -1).view(np.uint8).reshape(height, -1)
    raw = np.concatenate([np.zeros((height, 1), np.uint8), rows], axis=1).tobytes()

    def chunk(kind: bytes, body: bytes) -> bytes:
        return struct.pack(">I", len(body)) + kind + body + struct.pack(">I", zlib.crc32(kind + body) & 0xFFFFFFFF)

    header = struct.pack(">IIBBBBB", width, height, bits, 6, 0, 0, 0)
    phys = b""
    if dpi:
        per_metre = int(round(dpi / 0.0254))
        phys = chunk(b"pHYs", struct.pack(">IIB", per_metre, per_metre, 1))
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + phys
            + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))


def write_png(path: str | Path, rgba: np.ndarray, bits: int = 16, *, dither: bool = True) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(encode_png(quantize(rgba, bits, dither=dither)))
    return destination
