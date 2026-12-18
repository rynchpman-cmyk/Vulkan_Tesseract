"""Export Modified Cartoon checkpoints to a .forge file for Forge Canvas.

CPU only: reads saved checkpoints, never starts Vulkan.

  .venv-slang\\Scripts\\python export_forge.py runs/cartoon_boundary_v2 out.forge --height 1080
  .venv-slang\\Scripts\\python export_forge.py a.npz b.npz out.forge --fields W lapse --view meridian --width 720
  .venv-slang\\Scripts\\python export_forge.py runs/fpl_carter128 star.forge --carter sc --every 4 --height 1080
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from forgeplotlib import DEFAULT_CARTOON_FIELDS, CarterRun, Run, Surface, load_cartoon_checkpoint, make_view, write_forge
from forgeplotlib.carter import CARTER_DEFAULT_FIELDS, draw_star
from forgeplotlib.flow import isolines
from forgeplotlib.axes import Axes, Style
from forgeplotlib.geometry import draw_horizons, draw_punctures


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("inputs", nargs="+", type=Path, help="checkpoints or run directories, oldest first")
    parser.add_argument("output", type=Path)
    parser.add_argument("--fields", nargs="+", default=DEFAULT_CARTOON_FIELDS)
    parser.add_argument("--all-fields", action="store_true", help="all 31 CCZ4 columns plus derived fields")
    parser.add_argument("--view", choices=["mirrored", "meridian"], default="mirrored")
    parser.add_argument("--width", type=int)
    parser.add_argument("--height", type=int)
    parser.add_argument("--window", nargs=4, type=float, metavar=("X0", "X1", "Y0", "Y1"))
    parser.add_argument("--percentile", type=float, help="clip both tails of each range, e.g. 0.5")
    parser.add_argument("--no-overlay", action="store_true")
    parser.add_argument("--list-fields", action="store_true")
    parser.add_argument("--every", type=int, default=0,
                        help="with one run directory: export every Nth saved frame as a time series")
    parser.add_argument("--no-horizons", action="store_true", help="skip the exact MOTS curve layers")
    parser.add_argument("--carter", metavar="CASE",
                        help="read a run_carter_toroidal.py folder (sc, normal_equal, zero, ...)")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # Greek field labels on cp1252 consoles
    if args.width is None and args.height is None:
        parser.error("choose --width and/or --height")

    if args.carter:
        export_carter(args)
        return
    run = Run(args.inputs[0]) if len(args.inputs) == 1 and args.inputs[0].is_dir() else None
    if run is not None and args.every > 0:
        frames = [run.frame(i) for i in range(0, len(run.frame_paths), args.every)]
        if frames[-1].time != run.frame(-1).time:
            frames.append(run.frame(-1))
    else:
        frames = [load_cartoon_checkpoint(p) for p in args.inputs]
    if args.list_fields:
        for key, spec in frames[0].specs.items():
            print(f"{key:16s} {spec.group:22s} {spec.label}")
        return
    keys = list(frames[0].fields) if args.all_fields else args.fields
    frames = [f.select(keys) for f in frames]
    view = make_view(frames[0].grid, args.view, width=args.width, height=args.height,
                     window=tuple(args.window) if args.window else None)
    extra = {}
    if run is not None and run.records and not args.no_horizons:
        for i, frame in enumerate(frames):
            record = run.record_at(frame.time)
            if abs(float(record["time"]) - frame.time) > 1e-9:
                continue  # horizons only where the finder actually ran
            surface = Surface(view.width, view.height, background=None)
            ax = Axes(surface, (0, 0, view.width, view.height), (view.x0, view.x1), (view.y0, view.y1),
                      style=Style(scale=view.height / 400))
            draw_horizons(ax, record)
            draw_punctures(ax, record)
            extra[i] = [(f"MOTS horizons t = {float(record['time']):.4g} (exact)", surface.straight())]
    out = write_forge(args.output, frames, view, percentile=args.percentile, overlay=not args.no_overlay,
                      extra_layers=extra)
    print(f"wrote {out} ({view.width}x{view.height}, {len(frames)} frame(s), {len(keys)} field(s), "
          f"{out.stat().st_size / 1e6:.2f} MB)")


def export_carter(args) -> None:
    run = CarterRun(args.inputs[0], args.carter)
    every = max(args.every, 1)
    indices = list(range(0, len(run.frame_paths), every))
    if indices[-1] != len(run.frame_paths) - 1:
        indices.append(len(run.frame_paths) - 1)
    frames = [run.frame(i) for i in indices]
    if args.list_fields:
        for key, spec in frames[0].specs.items():
            print(f"{key:16s} {spec.group:22s} {spec.label}")
        return
    keys = list(frames[0].fields) if args.all_fields else (
        args.fields if args.fields != DEFAULT_CARTOON_FIELDS else CARTER_DEFAULT_FIELDS)
    frames = [f.select(keys + (["label"] if "label" not in keys else [])) for f in frames]
    view = make_view(frames[0].grid, args.view, width=args.width, height=args.height,
                     window=tuple(args.window) if args.window else (-1.2, 1.2, -1.2, 1.2))
    extra = {}
    if not args.no_horizons:
        for i, frame in enumerate(frames):
            surface = Surface(view.width, view.height, background=None)
            ax = Axes(surface, (0, 0, view.width, view.height), (view.x0, view.x1), (view.y0, view.y1),
                      style=Style(scale=view.height / 400))
            qmax = float(abs(frame.fields["label"]).max()) or 1.0
            isolines(ax, frame, "label", [qmax * f for f in (0.1, 0.3, 0.5, 0.7, 0.9)], (0.6, 0.9, 1.0, 0.9), 0.5)
            draw_star(ax, run)
            extra[i] = [(f"Star surface, shell, ring, sponge + q isolines t = {frame.time:.4g} (exact)",
                         surface.straight())]
    if "label" not in keys:
        frames = [f.select(keys) for f in frames]
    out = write_forge(args.output, frames, view, percentile=args.percentile, overlay=not args.no_overlay,
                      extra_layers=extra, title=f"{run.folder.name} {run.label}")
    print(f"wrote {out} ({view.width}x{view.height}, {len(frames)} frame(s), {len(keys)} field(s), "
          f"{out.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
