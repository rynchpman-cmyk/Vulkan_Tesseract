"""Loaders that turn Vulkan Tesseract solver output into FieldFrames."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import numpy as np

from .frame import FieldFrame, FieldSpec, Grid2D

AXES = "xyz"


def _transverse_sign(index: int) -> float:
    """ctSign in ccz4_cartoon_derivatives.slang: the half turn flips x and y."""
    return 1.0 if index == 2 else -1.0


def ccz4_catalogue() -> list[tuple[int, FieldSpec]]:
    """Column index and spec for each of the 31 resident CCZ4 columns.

    Layout from tesseract_nr.vulkan_mots.pack_ccz4_state: 0-8 conformal
    metric, 9-17 conformal A, 18 W, 19 K, 20 Theta, 21-23 Gamma-hat,
    24 lapse, 25-27 shift, 28-30 shift driver B.
    """

    entries: list[tuple[int, FieldSpec]] = []
    for base, key, symbol, group, centre_diag in (
        (0, "gamma_tilde", "γ̃", "conformal metric", 1.0),
        (9, "A_tilde", "Ã", "conformal A", 0.0),
    ):
        for i in range(3):
            for j in range(3):
                name = f"{key}_{AXES[i]}{AXES[j]}"
                entries.append((base + 3 * i + j, FieldSpec(
                    name, f"{symbol}_{AXES[i]}{AXES[j]}",
                    parity=_transverse_sign(i) * _transverse_sign(j),
                    norm="diverging", center=centre_diag if i == j else 0.0,
                    colormap="coolwarm", group=group,
                )))
    entries += [
        (18, FieldSpec("W", "W (conformal factor)", norm="linear", colormap="magma",
                       group="scalars", description="W = det(γ)^(-1/6); ψ^-2 on the initial slice")),
        (19, FieldSpec("K", "K (trace of extrinsic curvature)", norm="symlog", colormap="berlin",
                       group="scalars")),
        (20, FieldSpec("Theta", "Θ (CCZ4 constraint scalar)", norm="symlog", colormap="berlin",
                       group="scalars")),
        (24, FieldSpec("lapse", "α (lapse)", norm="linear", colormap="viridis", group="gauge")),
    ]
    for axis in range(3):
        sign = _transverse_sign(axis)
        entries += [
            (21 + axis, FieldSpec(f"Gamma_hat_{AXES[axis]}", f"Γ̂^{AXES[axis]}", parity=sign,
                                  norm="diverging", colormap="coolwarm", group="conformal connection")),
            (25 + axis, FieldSpec(f"shift_{AXES[axis]}", f"β^{AXES[axis]} (shift)", parity=sign,
                                  norm="diverging", colormap="coolwarm", group="gauge")),
            (28 + axis, FieldSpec(f"B_{AXES[axis]}", f"B^{AXES[axis]} (shift driver)", parity=sign,
                                  norm="diverging", colormap="coolwarm", group="gauge")),
        ]
    return sorted(entries, key=lambda item: item[0])


DEFAULT_CARTOON_FIELDS = ["W", "lapse", "K", "Theta", "shift_x", "shift_z", "psi"]


def _git_state(root: Path) -> dict[str, Any]:
    try:
        commit = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"],
                                capture_output=True, text=True, check=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "-C", str(root), "status", "--porcelain"],
                                    capture_output=True, text=True, check=True).stdout.strip())
        return {"commit": commit, "dirty": dirty}
    except (OSError, subprocess.CalledProcessError):
        return {}


def load_cartoon_checkpoint(path: str | Path) -> FieldFrame:
    """Read a Modified Cartoon (rho, z) checkpoint into a FieldFrame.

    Accepts a checkpoint .npz or a run directory holding final_checkpoint.npz.
    The resident layout is x-fastest over shape (n_rho, 1, n_z), so row p of
    ccz4_state is (rho, z) = (p % n_rho, p // n_rho).
    """

    source = Path(path)
    run_dir = source if source.is_dir() else source.parent
    if source.is_dir():
        source = source / "final_checkpoint.npz"
    with np.load(source, allow_pickle=False) as archive:
        schema = str(archive["schema"])
        if "cartoon" not in schema:
            raise ValueError(f"{source} is not a cartoon checkpoint (schema {schema!r})")
        shape = tuple(int(v) for v in archive["shape"])
        lengths = tuple(float(v) for v in archive["lengths"])
        origins = tuple(float(v) for v in archive["origins"])
        state = np.asarray(archive["ccz4_state"], dtype=np.float64)
        time = float(archive["time"])
        steps = int(archive["steps"])
    n_rho, n_y, n_z = shape
    if n_y != 1 or state.shape != (n_rho * n_z, 31):
        raise ValueError(f"unexpected cartoon state {state.shape} for shape {shape}")
    columns = state.reshape(n_z, n_rho, 31)
    grid = Grid2D(
        shape=(n_rho, n_z), origins=(origins[0], origins[2]),
        spacing=(lengths[0] / n_rho, lengths[2] / n_z),
        axis_names=("rho", "z"), symmetry_axis=0.0,
    )
    fields: dict[str, np.ndarray] = {}
    specs: dict[str, FieldSpec] = {}
    for column, spec in ccz4_catalogue():
        fields[spec.key] = np.ascontiguousarray(columns[:, :, column])
        specs[spec.key] = spec

    # Derived fields. All are scalars under the half turn.
    w = np.maximum(fields["W"], 1e-12)
    fields["psi"] = w ** -0.5
    specs["psi"] = FieldSpec("psi", "ψ = W^(-1/2)", norm="log", colormap="inferno", group="derived",
                             description="conformal factor of the Brill-Lindquist data")
    fields["shift_norm"] = np.sqrt(sum(fields[f"shift_{a}"] ** 2 for a in AXES))
    specs["shift_norm"] = FieldSpec("shift_norm", "|β| (flat norm)", colormap="cividis", group="derived")
    fields["A_tilde_norm"] = np.sqrt(sum(fields[f"A_tilde_{a}{b}"] ** 2 for a in AXES for b in AXES))
    specs["A_tilde_norm"] = FieldSpec("A_tilde_norm", "|Ã| (flat contraction)", norm="log",
                                      colormap="magma", group="derived")

    configuration: dict[str, Any] = {}
    config_path = run_dir / "configuration.json"
    if config_path.exists():
        configuration = json.loads(config_path.read_text(encoding="utf-8"))
    repo = Path(__file__).resolve().parent.parent
    return FieldFrame(
        grid, fields, specs, time=time, step=steps,
        title=f"{run_dir.name} t={time:.4g}",
        provenance={
            "source": str(source), "schema": schema, "solver": "Vulkan Tesseract Modified Cartoon",
            "git": _git_state(repo), "configuration": configuration,
        },
    )
