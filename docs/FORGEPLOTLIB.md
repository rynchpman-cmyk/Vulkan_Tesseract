# ForgePlotLib

ForgePlotLib is a plotting library built for this solver's output. It works
on the Modified Cartoon grid itself: it applies the axis parity rules, reads
exact surface descriptors from the run files, and lays out experiment sheets
from run directories. It runs on the CPU and never starts Vulkan, so it can
run next to a solver campaign.

Status: experimental. Developed in the experimental lab copy of this
repository and moved here on 2026-12-17.

## Commands

From the repository root:

```powershell
# Test bed: four isolated solver runs, one process at a time (about 20 minutes)
bash run_fpl_testbed.sh   # matched physical masks (use these for convergence)

# Diagnostic plate (300 dpi, 10 inches wide)
.\.venv-slang\Scripts\python fpl.py sheet runs/fpl_testbed/m_n120_fp64 `
    --compare runs/fpl_testbed/m_n120_fp32 `
    --ladder runs/fpl_testbed/m_n096_fp64 runs/fpl_testbed/m_n120_fp64 runs/fpl_testbed/m_n144_fp64 `
    --out runs/fpl_out/puncture_sheet.png

# One field with exact horizons and a colour bar
.\.venv-slang\Scripts\python fpl.py field runs/fpl_testbed/m_n120_fp64 K --time 0.3 --height 1600 --out k.png

# Forge Canvas document: one layer group per time, with exact horizon layers
.\.venv-slang\Scripts\python export_forge.py runs/fpl_testbed/m_n120_fp64 out.forge --height 1080 --every 10

.\.venv-slang\Scripts\python -m unittest test_forgeplotlib
```

## Run-output contract

A run directory needs the following files. Everything drawn as geometry
comes from them, so plot code never contains a typed-in position, radius or
mask size.

| File | Contents |
|---|---|
| `configuration.json` | Grid shape, dt, CFL, precision, separation, observer patch layout |
| `trajectory.json` | One record per observation, described below |
| `frames/step_*.npz` | Raw (ρ, z) states, schema `vulkan-tesseract.cartoon-rz-frame.v1`, written with `--frame-cadence N` |
| `final_checkpoint.npz` | Last state, used when there are no frames |

Each trajectory record holds the time, the constraint norms and the mask
radii used to compute them, health values, `puncture_z`, and one entry per
MOTS branch. A MOTS entry stores `modes`, `coefficients`, `center`, `found`,
`area` and the coordinate radii.

The `--frame-cadence` option of `run_vulkan_puncture_mots.py` saves the
state read back from the GPU before Cartesian reconstruction, without
running the horizon finder. Frames are therefore much cheaper than
observations.

## Exact geometry

- **MOTS horizons.** The radius is r(θ, φ) = exp(Σ cₘ Yₘ(θ, φ)), evaluated
  with the solver's own `tesseract_nr.kkt_horizon.real_spherical_harmonic`.
  The x > 0 half of the plot uses φ = 0 and the x < 0 half uses φ = π.
  A test checks that the dense curve encloses the finder's own minimum
  and maximum radii.
- **Constraint masks.** The hatched regions are exactly what the interior
  H and M norms exclude: the boundary band and the puncture discs inside
  the observer's Cartesian patch, plus everything outside that patch.
- **Cell grid.** Zoomed panels are rendered from the grid at their own pixel
  size, and the cell boundaries are drawn once a cell is at least 5 pixels
  wide.

## Tone mapping

The norms are linear, diverging, log and symlog. The symlog threshold is
chosen automatically: its linear core covers the quietest tenth of the
field's values. Every panel prints its mapping, including the threshold and
any percentile clip, so no choice is hidden. Diverging fields use
`coolwarm`; symlog fields (K, Θ) use `berlin`.

## Views and flow primitives

- **Mirrored view.** The x < 0 half is the image of the x > 0 half under a
  half turn about the axis. Each Cartesian component changes sign once for
  every transverse index (`ctSign` in `ccz4_cartoon_derivatives.slang`).
- **Split-meridional view.** Two runs share one image, one on each side of
  the axis. Both halves always use the same colour range.
- **LIC.** The in-plane (x, z) vector field is drawn as a line integral
  convolution texture over a colour map. The plane cannot show the
  azimuthal component, so pass it as the colour field when it matters.
- **Isolines.** Contours are drawn in one vectorised pass from the
  first-order distance |f − c| / |∇f| in pixels, so every line has the same
  width. Where the gradient is zero no line is drawn.
- **Kymograph.** One quantity along the equator against time, one band per
  saved frame, with no interpolation in time.
- **Strain glyphs.** Each ellipse shows the eigenvalues of the in-plane
  [[xx, xz], [xz, zz]] block of the conformal metric. The φφ stretch,
  γ̃_yy, fills the ellipse as colour, because it points out of the plane.

## Code layout

| Module | Role |
|---|---|
| `frame` | FieldFrame, FieldSpec (parity, norm, colour map), Grid2D |
| `sources` | Checkpoints and frames to FieldFrame (31 CCZ4 columns plus derived fields) |
| `runs` | Run-directory contract and time series |
| `render` | Sampling with axis parity, norms, colour maps |
| `draw` | Own rasterizer: analytic antialiased curves, discs, hatching, FreeType text |
| `axes` | Axes, ticks, colour bars, scale bars, legends |
| `geometry` | MOTS curves, punctures, masks, cell grid |
| `flow` | LIC, split views, strain glyphs, isolines |
| `carter` | Two-current Carter star runs: loader, exact star geometry, equator kymograph, sheet |
| `sheet` | Experiment-sheet templates |
| `forge` | `.forge` archives for Forge Canvas |
| `png` | 8- and 16-bit PNG encoder with DPI metadata |

Text uses FreeType through Pillow with the DejaVu fonts. Labels are plain
Unicode (γ̃_xx, β^z, 10⁻³); there is no LaTeX.

The `.forge` files open in Forge Canvas without any Canvas changes. They
also carry `forgeplotlib/bundle.json` and the raw grids, so `read_forge`
can recover the data. Canvas drops these entries when it re-saves the file.

## Test-bed results (2026-12-14)

- **Convergence.** With masks fixed at 0.35 (punctures) and 0.38 (boundary)
  at every N, interior ‖H‖₂ at t = 0.5 converges at order 4.01 over
  N = 96, 120 and 144. The per-step orders are 3.96 and 4.09. This agrees
  with [CARTOON_PRECISION.md](CARTOON_PRECISION.md).
- **Mask trap.** The original ladder in `runs/fpl_testbed/n*` used the
  default 5-cell masks, which shrink with h. It gives an apparent order of
  0.71. The sheet detects mismatched masks and prints a warning instead of
  an order.
- **Precision.** fp32 ‖H‖ grows tenfold by t = 0.5 while fp64 stays flat.
  In the split Θ panel the fp32 half shows banded rounding structure in the
  outgoing waves.

## Carter two-current stars (2026-12-15)

The Carter toroidal runner (`run_carter_toroidal.py`) is still in the
experimental lab and is not yet in this repository. `forgeplotlib.carter`
and the commands below read the run folders it writes.

`run_carter_toroidal.py --frame-cadence K` (off by default) saves raw frames
to `frames<N>_<case>/` and the balanced background, including the exact TOV
surface radius, to `equilibrium<N>.npz`. N = 128, three cases to t = 16.384,
takes about 5 minutes and 237 MB.

```
.venv-slang\Scripts\python run_carter_toroidal.py 128 sc normal_equal zero --frames 512 --frame-cadence 8 --folder runs/fpl_carter128
.venv-slang\Scripts\python fpl.py carter runs/fpl_carter128 --out runs/fpl_out/carter_sheet.png
.venv-slang\Scripts\python export_forge.py runs/fpl_carter128 runs/fpl_out/carter_sc_series.forge --carter sc --every 8 --height 1080
```

What the sheet showed:
- The matched-energy anisotropy ratio reproduces at N = 128: 2.175 for the
  peak to t = 4.096, against 2.14 at N = 96. Over the full run to t = 16.384
  the ratio rises to 5.42, because the normal model keeps growing while the
  type-II response levels off (C3). This ratio depends on the observation
  window.
- The largest surface excursion, |δD_p/D_p| = 6.7% at t = 16.38, sits in the
  grid-aligned cells at the pole and the equator. Their centres lie at
  r = 0.812596, 7e-6 inside the exact surface at 0.812603. In B4 it appears
  as one cell outside the support staircase. The kymograph (C4) shows
  disturbances moving inward from this cell after t ≈ 6.
- Neutron speeds stay about ten times below the charged speeds (B5). The
  counterflow is concentrated at the surface band and at the axis (A3).

## Common-horizon formation: the fold of Xie & Prasad (2026-12-18)

Full report: [HORIZON_FORMATION_FOLD.md](HORIZON_FORMATION_FOLD.md). Tooling:

- `formation_track.py RUN --finder cartoon|campaign --degree 24 [--seed-from other/formation.json]`
  tracks both common branches backwards through saved frames (CPU only).
  `cartoon` uses the native (ρ, z) MOTS finder in `tesseract_nr/cartoon_mots.py`.
  `campaign` uses the qualified finder on the reconstructed Cartesian patch.
- `forgeplotlib.formation` reads formation.json and provides the E/O split,
  fits to O² (leading and next order), the free-exponent fit, the area
  first-variation diagnostic and `formation_sheet`.
- `fpl.py formation FILES --ladder-by resolution|degree --primary N --window 0.05 --out plate.png`
  draws the plate.
- `check_cartoon_mots.py` benchmarks both finders against exact Brill–Lindquist horizons.
- `run_vulkan_puncture_mots.py --frame-window T0 T1` saves frames only inside the window.
