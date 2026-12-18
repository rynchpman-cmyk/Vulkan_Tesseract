"""The run-output contract: what ForgePlotLib reads from a run directory.

A plottable Cartoon run directory holds

  configuration.json   solver settings (grid, dt, precision, observer layout)
  trajectory.json      one record per observation: time, constraints,
                       health, puncture_z, MOTS surfaces (modes,
                       coefficients, center, found, area, ...)
  frames/step_*.npz    raw (rho, z) Cartoon states (--frame-cadence)
  final_checkpoint.npz last state (always written)

Everything drawn as exact geometry comes from these files: no position,
radius or mask size is ever typed into plotting code.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from typing import Any

import numpy as np

from .frame import FieldFrame
from .sources import load_cartoon_checkpoint

SERIES = {
    "H": ("constraints", "hamiltonian_l2_interior"),
    "M": ("constraints", "momentum_l2_interior"),
    "H_full": ("constraints", "hamiltonian_l2_full"),
    "theta_max": ("cartoon", "max_abs_theta"),
    "A_max": ("cartoon", "max_abs_A"),
    "min_lapse": ("health", "minimum_lapse"),
    "separation": ("coordinate_separation",),
}


@dataclass
class Run:
    path: Path
    label: str = ""
    _frames: dict[int, FieldFrame] = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        self.path = Path(self.path)
        if not self.label:
            self.label = f"N={self.resolution} {self.precision}"

    @cached_property
    def config(self) -> dict[str, Any]:
        return json.loads((self.path / "configuration.json").read_text(encoding="utf-8"))

    @cached_property
    def records(self) -> list[dict[str, Any]]:
        path = self.path / "trajectory.json"
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else []

    @property
    def resolution(self) -> int:
        return int(self.config["evolution_shape"][2])

    @property
    def precision(self) -> str:
        return str(self.config.get("precision", "fp32"))

    @cached_property
    def frame_paths(self) -> list[Path]:
        paths = sorted((self.path / "frames").glob("step_*.npz"))
        return paths or [self.path / "final_checkpoint.npz"]

    @cached_property
    def frame_times(self) -> np.ndarray:
        times = []
        for p in self.frame_paths:
            with np.load(p, allow_pickle=False) as a:
                times.append(float(a["time"]))
        return np.asarray(times)

    def frame(self, index: int) -> FieldFrame:
        index = index % len(self.frame_paths)
        if index not in self._frames:
            frame = load_cartoon_checkpoint(self.frame_paths[index])
            frame.title = f"{self.path.name} t={frame.time:.4g}"
            frame.provenance["run"] = str(self.path)
            self._frames[index] = frame
        return self._frames[index]

    def frame_at(self, time: float) -> FieldFrame:
        return self.frame(int(np.argmin(np.abs(self.frame_times - time))))

    def record_at(self, time: float) -> dict[str, Any]:
        if not self.records:
            raise ValueError(f"{self.path} has no trajectory records")
        return min(self.records, key=lambda r: abs(float(r["time"]) - time))

    def series(self, name: str) -> tuple[np.ndarray, np.ndarray]:
        """Time series from the trajectory. Horizon series: 'outer_area', 'outer_mass', 'outer_radius'."""

        t, v = [], []
        for r in self.records:
            if name.startswith("outer_"):
                h = (r.get("common") or {}).get("common_outer") or {}
                key = {"outer_area": "area", "outer_mass": "irreducible_mass",
                       "outer_radius": "coordinate_radius_mean"}[name]
                value = h.get(key) if h.get("found") else None
            else:
                value: Any = r
                for part in SERIES[name]:
                    value = value.get(part) if isinstance(value, dict) else None
            if value is not None and np.isfinite(value):
                t.append(float(r["time"]))
                v.append(float(value))
        return np.asarray(t), np.asarray(v)

    def first_horizon_time(self) -> float | None:
        t, _ = self.series("outer_area")
        return float(t[0]) if t.size else None
