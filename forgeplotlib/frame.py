"""Solver-neutral container for named 2D fields on a cell-centred grid.

A FieldFrame is the shared foundation of the .forge exporter and the PNG
visualizer. Loaders turn solver output into frames; renderers turn frames
into images; sinks write images (and the raw frame) to disk. Nothing here
knows about Vulkan, so exporting never touches the GPU.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass(frozen=True)
class FieldSpec:
    """How to read and, by default, how to draw one field.

    parity is the sign a value takes under the cartoon half turn about the
    symmetry axis (+1 scalar or axial component, -1 for an odd number of
    transverse Cartesian indices). It is what makes a mirrored view correct.
    """

    key: str
    label: str
    parity: float = 1.0
    norm: str = "linear"  # linear | diverging | log | symlog
    center: float = 0.0
    colormap: str = "viridis"
    group: str = "fields"
    description: str = ""

    def to_json(self) -> dict[str, Any]:
        return {
            "key": self.key, "label": self.label, "parity": self.parity,
            "norm": self.norm, "center": self.center, "colormap": self.colormap,
            "group": self.group, "description": self.description,
        }

    @staticmethod
    def from_json(data: dict[str, Any]) -> "FieldSpec":
        return FieldSpec(**{k: data[k] for k in (
            "key", "label", "parity", "norm", "center", "colormap", "group", "description"
        ) if k in data})


@dataclass(frozen=True)
class Grid2D:
    """Cell-centred grid. Arrays are indexed [row, column] = [axis1, axis0].

    axis0 is horizontal, axis1 vertical. For the cartoon grid axis0 = rho,
    axis1 = z. symmetry_axis names the axis0 coordinate of a parity mirror
    (rho = 0) or None when the grid has no symmetry axis.
    """

    shape: tuple[int, int]  # (n_axis0, n_axis1)
    origins: tuple[float, float]
    spacing: tuple[float, float]
    axis_names: tuple[str, str] = ("x", "y")
    symmetry_axis: float | None = None

    def centres(self, axis: int) -> np.ndarray:
        return self.origins[axis] + (np.arange(self.shape[axis]) + 0.5) * self.spacing[axis]

    def extent(self, axis: int) -> tuple[float, float]:
        start = self.origins[axis]
        return start, start + self.shape[axis] * self.spacing[axis]

    def to_json(self) -> dict[str, Any]:
        return {
            "shape": list(self.shape), "origins": list(self.origins),
            "spacing": list(self.spacing), "axis_names": list(self.axis_names),
            "symmetry_axis": self.symmetry_axis,
        }

    @staticmethod
    def from_json(data: dict[str, Any]) -> "Grid2D":
        return Grid2D(
            tuple(data["shape"]), tuple(data["origins"]), tuple(data["spacing"]),
            tuple(data["axis_names"]), data.get("symmetry_axis"),
        )


@dataclass
class FieldFrame:
    """One time slice: named float64 arrays of shape (n_axis1, n_axis0)."""

    grid: Grid2D
    fields: dict[str, np.ndarray]
    specs: dict[str, FieldSpec]
    time: float = 0.0
    step: int = 0
    title: str = ""
    provenance: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        expected = (self.grid.shape[1], self.grid.shape[0])
        for key, values in self.fields.items():
            if values.shape != expected:
                raise ValueError(f"field {key!r} has shape {values.shape}, grid wants {expected}")
            if key not in self.specs:
                raise ValueError(f"field {key!r} has no FieldSpec")

    def select(self, keys: list[str]) -> "FieldFrame":
        missing = [k for k in keys if k not in self.fields]
        if missing:
            raise KeyError(f"unknown fields {missing}; available: {sorted(self.fields)}")
        return FieldFrame(
            self.grid, {k: self.fields[k] for k in keys}, {k: self.specs[k] for k in keys},
            self.time, self.step, self.title, dict(self.provenance),
        )

    def metadata(self) -> dict[str, Any]:
        return {
            "schema": "forgeplotlib.frame.v1", "title": self.title, "time": self.time,
            "step": self.step, "grid": self.grid.to_json(),
            "fields": [self.specs[k].to_json() for k in self.fields],
            "provenance": self.provenance,
        }
