r"""ForgePlotLib command line (CPU only; never starts Vulkan).

  .venv-slang\Scripts\python fpl.py sheet runs/fpl_testbed/m_n120_fp64 --compare runs/fpl_testbed/n120_fp32 ^
      --ladder runs/fpl_testbed/n096_fp64 runs/fpl_testbed/m_n120_fp64 runs/fpl_testbed/n144_fp64 --out sheet.png
  .venv-slang\Scripts\python fpl.py field runs/fpl_testbed/m_n120_fp64 K --time 0.3 --height 1200 --out k.png
  .venv-slang\Scripts\python fpl.py carter runs/fpl_carter128 --case sc --compare normal_equal --control zero --out star.png
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from forgeplotlib import Run, Style, Surface, colorbar, describe_norm, draw_horizons, make_view, puncture_sheet
from forgeplotlib.axes import Axes


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    s = sub.add_parser("sheet", help="puncture experiment sheet")
    s.add_argument("run", type=Path)
    s.add_argument("--compare", type=Path, help="second run for the split-meridional panel")
    s.add_argument("--ladder", nargs="+", type=Path, help="runs at several resolutions")
    s.add_argument("--time", type=float)
    s.add_argument("--inset", nargs=4, type=float, metavar=("X0", "X1", "Z0", "Z1"))
    s.add_argument("--dpi", type=float, default=300)
    s.add_argument("--width-in", type=float, default=10.0)
    s.add_argument("--out", type=Path, required=True)
    c = sub.add_parser("carter", help="two-current Carter star sheet (run_carter_toroidal.py folder)")
    c.add_argument("folder", type=Path)
    c.add_argument("--case", default="sc")
    c.add_argument("--compare", default="normal_equal", help="case for the split panel ('' for none)")
    c.add_argument("--control", default="zero", help="grey reference case in the time series ('' for none)")
    c.add_argument("--n", type=int, help="resolution, if the folder holds several")
    c.add_argument("--time", type=float)
    c.add_argument("--dpi", type=float, default=300)
    c.add_argument("--width-in", type=float, default=10.0)
    c.add_argument("--out", type=Path, required=True)
    h = sub.add_parser("formation", help="common-horizon formation fold (formation_track.py output)")
    h.add_argument("runs", nargs="+", type=Path, help="formation.json files or run folders")
    h.add_argument("--ladder-by", choices=("resolution", "degree"), default="resolution",
                   help="what the C row compares across the inputs")
    h.add_argument("--primary", type=int, help="resolution for the A/B panels (default: highest)")
    h.add_argument("--window", type=float, default=0.06, help="fit window above the first pair (M)")
    h.add_argument("--dpi", type=float, default=300)
    h.add_argument("--out", type=Path, required=True)
    h.add_argument("--json", type=Path, help="also write every estimate to this file")
    f = sub.add_parser("field", help="one field, mirrored, with exact horizons and a colour bar")
    f.add_argument("run", type=Path)
    f.add_argument("field")
    f.add_argument("--time", type=float)
    f.add_argument("--height", type=int, default=1080)
    f.add_argument("--percentile", type=float)
    f.add_argument("--bits", type=int, choices=(8, 16), default=8)
    f.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    if args.command == "formation":
        import json
        from forgeplotlib.formation import formation_sheet, load_formation
        page, estimates = formation_sheet([load_formation(p) for p in args.runs], primary=args.primary,
                                          window=args.window, dpi=args.dpi, ladder_by=args.ladder_by)
        out = page.surface.save(args.out, dpi=args.dpi)
        if args.json:
            args.json.write_text(json.dumps(estimates, indent=1, default=float), encoding="utf-8")
    elif args.command == "carter":
        from forgeplotlib import CarterRun, carter_sheet
        get = lambda case: CarterRun(args.folder, case, args.n) if case else None
        page = carter_sheet(get(args.case), compare=get(args.compare), control=get(args.control),
                            time=args.time, dpi=args.dpi, width_in=args.width_in)
        out = page.surface.save(args.out, dpi=args.dpi)
    elif args.command == "sheet":
        primary = Run(args.run)
        ladder = [primary if p.resolve() == args.run.resolve() else Run(p) for p in args.ladder or []]
        page = puncture_sheet(primary, compare=Run(args.compare) if args.compare else None, ladder=ladder or None,
                              time=args.time, inset=tuple(args.inset) if args.inset else None,
                              dpi=args.dpi, width_in=args.width_in)
        out = page.surface.save(args.out, dpi=args.dpi)
    else:
        from forgeplotlib import render_field
        run = Run(args.run)
        frame = run.frame_at(args.time if args.time is not None else run.frame_times[-1])
        st = Style(scale=args.height / 400)
        margin_l, margin_r, margin_t, margin_b = st.px(40), st.px(70), st.px(18), st.px(34)
        side = args.height - margin_t - margin_b
        surface = Surface(int(margin_l + side + margin_r), args.height)
        rho = frame.grid.extent(0)[1]
        ax = Axes(surface, (margin_l, margin_t, side, side), (-rho, rho), frame.grid.extent(1), style=st)
        r = render_field(frame, args.field, ax.view(), percentile=args.percentile)
        ax.image(r.rgba)
        if run.records:
            draw_horizons(ax, run.record_at(frame.time))
        ax.decorate(xlabel="x", ylabel="z", title=f"{r.label}   t = {frame.time:.4g}   {run.label}")
        colorbar(surface, (ax.x + ax.w + st.px(5), ax.y, st.px(7), ax.h), r.norm, r.colormap,
                 label=args.field, caption=describe_norm(r.norm, args.percentile), style=st)
        out = surface.save(args.out, bits=args.bits)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
