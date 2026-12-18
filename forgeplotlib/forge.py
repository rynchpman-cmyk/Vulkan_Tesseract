"""Write and read .forge archives that carry FieldFrames.

One file serves two readers:

* Forge Canvas opens it as an ordinary document: manifest.json plus one
  canvas-sized PNG per layer (format forge-canvas v1, index 0 = top layer).
* ForgePlotLib read the forgeplotlib/ entries: the raw float grids, the
  field specs, and for each image layer the exact view, norm and colormap
  that produced it. Canvas ignores these entries when opening.

Canvas re-saves only its own entries, so keep the exporter's file as the
master copy of the data.
"""

from __future__ import annotations

import io
import json
import zipfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from .frame import FieldFrame, FieldSpec, Grid2D
from .png import encode_png, quantize
from .render import Norm, View, axis_overlay, render_field

BUNDLE_SCHEMA = "forgeplotlib.forge-bundle.v1"


@dataclass
class LayerPlan:
    """One field image: which frame and field, and optional overrides."""

    frame: int
    key: str
    norm: Norm | None = None
    colormap: str | None = None
    visible: bool = False


def _layer(id_: str, name: str, *, kind: str = "raster", visible: bool = True,
           parent: str | None = None, blend: str = "source-over", opacity: float = 1.0) -> dict[str, Any]:
    layer: dict[str, Any] = {
        "id": id_, "name": name, "kind": kind, "visible": visible, "locked": False,
        "opacity": opacity, "blendMode": blend, "alphaLocked": False, "clipping": False,
        "file": f"layers/{id_}.png",
    }
    if parent:
        layer["parentId"] = parent
    return layer


def write_forge(path: str | Path, frames: list[FieldFrame], view: View, *,
                fields: list[str] | None = None, plans: list[LayerPlan] | None = None,
                title: str | None = None, overlay: bool = True, percentile: float | None = None,
                shared_norms: bool = True,
                extra_layers: dict[int, list[tuple[str, np.ndarray]]] | None = None) -> Path:
    """Render frames into a .forge archive.

    fields picks the same fields from every frame (default: all). With
    shared_norms a field uses one range across all frames, so a time series
    compares honestly. Each frame becomes a layer group, newest on top.
    extra_layers maps a frame index to (name, straight RGBA image) pairs
    drawn above that frame's fields, e.g. exact horizon curves.
    """

    if not frames:
        raise ValueError("no frames to export")
    if plans is None:
        keys = fields or list(frames[0].fields)
        plans = [LayerPlan(i, k) for i in range(len(frames)) for k in keys]
    if shared_norms:
        from .render import auto_norm
        ranges: dict[str, Norm] = {}
        for plan in plans:
            if plan.norm is None and plan.key not in ranges:
                stacked = np.concatenate([f.fields[plan.key].ravel() for f in frames if plan.key in f.fields])
                ranges[plan.key] = auto_norm(stacked, frames[plan.frame].specs[plan.key], percentile=percentile)
        for plan in plans:
            plan.norm = plan.norm or ranges[plan.key]

    blank = encode_png(np.zeros((view.height, view.width, 4), np.uint8))
    files: dict[str, bytes] = {}
    layers: list[dict[str, Any]] = []
    bundle_layers: list[dict[str, Any]] = []

    if overlay:
        layers.append(_layer("ff-overlay", "Axis and domain"))
        files["layers/ff-overlay.png"] = encode_png(quantize(axis_overlay(frames[0], view), 8, dither=False))

    for index in reversed(range(len(frames))):  # newest frame on top
        frame = frames[index]
        group_id = f"ff-frame-{index:03d}"
        layers.append(_layer(group_id, f"t = {frame.time:.6g}  (step {frame.step})", kind="group",
                             visible=index == len(frames) - 1))
        files[f"layers/{group_id}.png"] = blank
        for n, (name, image) in enumerate((extra_layers or {}).get(index, [])):
            layer_id = f"ff-{index:03d}-extra{n}"
            layers.append(_layer(layer_id, name, parent=group_id))
            files[f"layers/{layer_id}.png"] = encode_png(quantize(image, 8, dither=False))
        frame_plans = [p for p in plans if p.frame == index]
        if frame_plans and not any(p.visible for p in frame_plans):
            frame_plans[0].visible = True
        for plan in frame_plans:
            raster = render_field(frame, plan.key, view, norm=plan.norm, colormap=plan.colormap,
                                  percentile=percentile)
            layer_id = f"ff-{index:03d}-{plan.key}"
            layers.append(_layer(layer_id, raster.label, visible=plan.visible, parent=group_id))
            files[f"layers/{layer_id}.png"] = encode_png(quantize(raster.rgba, 8, seed=len(bundle_layers)))
            bundle_layers.append({
                "layer_id": layer_id, "frame": index, "field": plan.key,
                "norm": raster.norm.to_json(), "colormap": raster.colormap,
            })

    for index, frame in enumerate(frames):
        buffer = io.BytesIO()
        np.savez_compressed(buffer, **frame.fields)
        files[f"forgeplotlib/frame_{index:03d}.npz"] = buffer.getvalue()

    now = datetime.now(timezone.utc).isoformat()
    manifest = {
        "format": "forge-canvas", "version": 1,
        "title": title or frames[-1].title or "ForgePlotLib export",
        "width": view.width, "height": view.height, "createdAt": now, "updatedAt": now,
        "layers": layers, "findings": [],
    }
    bundle = {
        "schema": BUNDLE_SCHEMA, "created": now, "view": view.to_json(),
        "frames": [{**f.metadata(), "file": f"forgeplotlib/frame_{i:03d}.npz"} for i, f in enumerate(frames)],
        "layers": bundle_layers,
    }
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(destination, "w") as archive:
        archive.writestr("manifest.json", json.dumps(manifest, indent=2, ensure_ascii=False),
                         compress_type=zipfile.ZIP_DEFLATED)
        archive.writestr("forgeplotlib/bundle.json", json.dumps(bundle, indent=2, ensure_ascii=False, default=float),
                         compress_type=zipfile.ZIP_DEFLATED)
        for name, data in files.items():
            stored = name.endswith(".png") or name.endswith(".npz")  # already compressed
            archive.writestr(name, data, compress_type=zipfile.ZIP_STORED if stored else zipfile.ZIP_DEFLATED)
    return destination


@dataclass
class ForgeBundle:
    frames: list[FieldFrame]
    view: View
    layers: list[dict[str, Any]]
    manifest: dict[str, Any]


def read_forge(path: str | Path) -> ForgeBundle:
    """Recover the frames and render settings from a ForgePlotLib .forge."""

    with zipfile.ZipFile(path) as archive:
        manifest = json.loads(archive.read("manifest.json"))
        if "forgeplotlib/bundle.json" not in archive.namelist():
            raise ValueError(f"{path} has no ForgePlotLib data (re-saved by Canvas, or not an export)")
        bundle = json.loads(archive.read("forgeplotlib/bundle.json"))
        if bundle.get("schema") != BUNDLE_SCHEMA:
            raise ValueError(f"unsupported bundle schema {bundle.get('schema')!r}")
        frames = []
        for meta in bundle["frames"]:
            with np.load(io.BytesIO(archive.read(meta["file"])), allow_pickle=False) as arrays:
                fields = {spec["key"]: np.asarray(arrays[spec["key"]]) for spec in meta["fields"]}
            frames.append(FieldFrame(
                Grid2D.from_json(meta["grid"]), fields,
                {spec["key"]: FieldSpec.from_json(spec) for spec in meta["fields"]},
                meta["time"], meta["step"], meta["title"], meta["provenance"],
            ))
    return ForgeBundle(frames, View.from_json(bundle["view"]), bundle["layers"], manifest)
