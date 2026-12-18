# Square-root separation of the common horizon branches at formation

**The outer and inner common horizons separate as the square root of the time since formation, as Xie and Prasad predict, and the formation time converges at fourth order.** With a new MOTS finder that works directly on the evolved (ρ, z) grid, all four estimators give an exponent of 0.500 on every grid. They agree on the formation time t* to within 10⁻⁵ M. Over N = 120 to 240, t* converges with observed orders 4.12 and 4.04, and N = 240 lands within 6 × 10⁻⁶ M of the fourth-order prediction. The extrapolated formation time is **t* = 0.1439 M** for this slicing. The positive zero mode the theory requires is seen directly.

This is a test of a published theoretical prediction on our head-on Modified Cartoon runs. The formation time depends on the slicing, and only one configuration was tested.

[Compact measurements](HORIZON_FORMATION_FOLD.json) · [Earlier formation study](CARTOON_HORIZONS.md) · [ForgePlotLib](FORGEPLOTLIB.md)

![Formation plate, N = 240: branch areas, stability eigenvalue, zero-mode profile, O² fits, square-root law and the resolution ladder](HORIZON_FORMATION_FOLD.png)

## The prediction

Yu-Cun Xie and Vaishak Prasad, *Universal Structure of Horizon Formation in Generic Binary Black Hole Mergers*, arXiv:2609.11819v2 (November 2026).

A marginally outer trapped surface (MOTS) is a closed surface with zero outgoing expansion; an apparent horizon is the outermost one. When a common apparent horizon first appears, the MOTS stability operator has a zero eigenvalue with a positive eigenfunction. A Lyapunov–Schmidt reduction then gives two branches, outer and inner, that meet at the formation time t*.

For a smooth scalar Q on the horizon whose first variation along the zero mode is nonzero:
- Q_out/in = E(τ) ± O(τ), where τ = t − t*.
- E = (Q_out + Q_in)/2 is an ordinary Taylor series in τ.
- O = (Q_out − Q_in)/2 = A τ^½ + C τ^(3/2) + …, so O² is smooth and reaches zero at t*.

The paper estimates t* from polynomial fits to O² (linear at leading order, quadratic at next order) and confirms the exponent with free-exponent fits. In three Einstein Toolkit binaries (eccentric, precessing and unequal mass) it recovers ½ to within half a percent, and its estimators agree on t* to within 5 × 10⁻⁵ M. None of those runs is head-on.

## Setup

The initial data match the [earlier formation study](CARTOON_HORIZONS.md):
- equal-mass, time-symmetric Brill–Lindquist punctures at separation 0.78, in a box of length 3
- Modified Cartoon v2: the axisymmetric problem evolved on a two-dimensional (ρ, z) grid
- FD4 differencing, CFL 0.04, 1+log slicing, FP64

The evolutions saved a frame every step in the formation window (`--frame-window`). The horizons were then found offline, walking the frames backwards in time. Both branches exist well after formation, so continuation from late times follows them down to the fold. Going forward, the campaign tracker first found the inner branch only at t = 0.25.

### A native (ρ, z) MOTS finder

The campaign finder works on a reconstructed three-dimensional Cartesian patch:
1. It interpolates the evolved fields radially onto that patch.
2. It takes FD4 Christoffel symbols there.
3. It samples the metric, the extrinsic curvature and the connection at the surface points *trilinearly*.

The new finder (`tesseract_nr/cartoon_mots.py`) reads the same three fields straight from the evolved plane:
- **Fields:** γ_ij = γ̃_ij / W² and K_ij = (Ã_ij + γ̃_ij K/3) / W².
- **Derivatives:** ∂_ρ and ∂_z by fourth-order differences, using the solver's parity rule across the axis. ∂_y is exact from axisymmetry: (G T + T Gᵀ)/x, where G generates rotations about z.
- **Values at a surface point:** sixth-order Lagrange interpolation in (ρ, z), then a rotation to the point's azimuth.

Everything else is the campaign code, unchanged: the spectral surface, the KKT solver, the stability operator and the branch tracker. The original finder is untouched. A type-dispatched sampler routes only plane samplers to the new path.

### Benchmark against exact horizons

Time-symmetric Brill–Lindquist data has an analytic MOTS equation, solved by `DirectBrillLindquistMOTSFinder`. At separation 0.76 a common pair already exists at t = 0, with λ₀ = +0.067 (outer) and −0.089 (inner). Both finders were run on the same Cartoon data at MOTS degree 24 (`check_cartoon_mots.py`). The table gives max |Δ log r| (outer / inner) and the relative area error (outer).

| N | Native shape error | Cartesian shape error | Native area error | Cartesian area error |
|---:|---:|---:|---:|---:|
| 96 | 1.4e-2 / 2.4e-2 | 2.1e-2 / 4.4e-2 | 1.7e-5 | 1.8e-3 |
| 120 | 5.4e-3 / 8.9e-3 | 1.3e-2 / 1.9e-2 | 3.5e-6 | 1.2e-3 |
| 144 | 2.5e-3 / 4.2e-3 | 6.0e-3 / 1.5e-2 | 1.1e-6 | 8.9e-4 |
| 192 | 7.7e-4 / 1.3e-3 | 4.4e-3 / 6.8e-3 | 1.7e-7 | 4.2e-4 |

- **The native finder converges at fourth order in shape.** Error ratios between neighbouring grids give orders of 4.4, 4.2 and 4.1. Area converges faster still.
- **The Cartesian path converges irregularly.** Its area error levels off near 10⁻³.
- **The native finder costs about the same.** It is slower on small grids but faster at N = 192, because it skips the 3D reconstruction.
- **The tests confirm the sampler and finder.** `test_cartoon_mots.py` checks the sampler against the analytic metric and connection at arbitrary azimuths: sixth-order interpolation, fourth-order connection, exact tensor structure. It also checks that the finder reproduces the exact outer horizon.

### Estimators

Four estimators are fitted over a window of 0.05 M above the first tracked pair:
- **geometry:** the sin θ–weighted angular mean of O² for log r(θ). Both branches share one centre, so O(θ) is a pointwise difference.
- **radius:** the mean coordinate radius.
- **λ₀:** the principal eigenvalue of the stability operator.
- **area.**

Three fits are made for each estimator:
- **free:** |O| = A τ^p (1 + c τ), with t*, p, A and c all free
- **next order:** a quadratic fit to O²
- **leading order:** a linear fit to O²

Tracker settings: MOTS degree 24, expansion tolerance 10⁻⁶, and 200 iterations. When one branch is lost, it is re-seeded from the survivor with an offset of 0.02 in log r.

## Results

### Resolution ladder

All four grids pass the repository's gate of at least 16 cells per mean horizon radius ([CARTOON_HORIZONS](CARTOON_HORIZONS.md#when-the-branches-appeared)). The forward-run seeds for N = 240 were unavailable by t = 0.21, so its tracker was seeded from the N = 192 solution at that time.

| N | Last miss | First pair | t* (geometry) | Spread of t* over 4 estimators | p: geometry / radius / λ₀ / area | A (geometry) |
|---:|---:|---:|---:|---:|---|---:|
| 120 | 0.14900 | 0.15000 | 0.149828 | 1.6e-6 | 0.500 / 0.502 / 0.500 / 0.500 | 0.40185 |
| 144 | 0.14667 | 0.14750 | 0.146721 | 4.2e-6 | 0.500 / 0.499 / 0.500 / 0.500 | 0.40155 |
| 192 | 0.14437 | 0.14500 | 0.144794 | 7.5e-7 | 0.500 / 0.500 / 0.500 / 0.500 | 0.40151 |
| 240 | 0.14400 | 0.14450 | 0.144274 | 5.5e-7 | 0.500 / 0.501 / 0.500 / 0.500 | 0.40142 |

A last miss is the latest frame before the first pair in which the tracker found no common surface. A failed solve does not prove that no surface existed. The last tracked pair lies 1.7 × 10⁻⁴ to 7.9 × 10⁻⁴ M after the fitted t*, which is 0.2 to 0.9 timestep.

### Fourth-order convergence of t*

| Grids | Observed order | Extrapolated t* |
|---|---:|---:|
| 120, 144, 192 | 4.12 | 0.14395 |
| 144, 192, 240 | 4.04 | 0.14392 |
| All four, order fixed at 4 | — | 0.14389 (RMS residual 1.6e-5) |

Fourth-order convergence from N = 144 and 192 predicts t* = 0.144268 at N = 240; the measurement is 0.144274. That matches the evolution's FD4 order (4.08 in [CARTOON_PRECISION](CARTOON_PRECISION.md); 4.01 for the interior constraints). The amplitude A converges to 0.4014, and the τ^(3/2) correction is only 0.2–0.3% of the leading term at the edge of the window.

### The zero mode

The separation profile ½(log r_out − log r_in)(θ) never changes sign. Its minimum, at the poles, is 0.095 of its maximum, at the waist, and once normalised it has the same shape at every time to within 2.2 × 10⁻³. This is the positive principal eigenfunction the reduction assumes. λ₀ passes through zero smoothly on both branches, positive (stable) outside and negative (unstable) inside.

### Area near time symmetry

The area's first variation along a normal deformation ψ is ∫ ψ H dA. On a MOTS, H = −q^{ab} K_ab. Brill–Lindquist data is time-symmetric, and near t ≈ 0.14 the slice is still close to it, so the horizon is almost a minimal surface and its area is almost stationary:
- **Size of A_area:** with t* fixed, A_area is 3.4 × 10⁻³ of the value a pure radial rescaling would give (2 A_geo × area).
- **Size of K:** mean |K| near the horizon divided by 2/r is 7.4 × 10⁻⁴. Both ratios are of order 10⁻³.

The law still holds for area (p = 0.500), but only because the native finder's area error, about 10⁻⁷, is far below that suppressed signal. With the Cartesian finder (area error about 10⁻³) the area exponent scattered between 0.22 and 0.49. On near time-symmetric data, area is a fragile estimator that needs a highly accurate finder. The paper does not discuss this case.

## What the exponent does and does not test

Any smooth fold opens as a square root, including the fold of a discretised MOTS problem. So an exponent of ½ shows that the finder tracks a genuine fold rather than noise. On its own it does not test general relativity.

The informative results are these:
- the fold converges with resolution at the solver's order, to a finite t* and A
- all four independent estimators agree on t* to within 10⁻⁵ M
- the zero mode has the positive, time-independent shape the theory requires

## Why the first attempt failed

With the campaign's Cartesian-patch finder at degree 24, t* fell from 0.166 to 0.149 between N = 96 and 192 with no consistent order. At N = 120 it also moved by up to 3.5 × 10⁻³ M as the spectral degree went from 16 to 32. The fitted exponent scattered between 0.41 and 0.60 (geometry and radius; λ₀ ranged down to 0.24).

The finder's residual expansion leveled off at about 9 × 10⁻⁴. The exact benchmark traces this to the reconstruction and trilinear sampling path. A fold amplifies horizon errors into t* (Δt* ≈ 2 O δO / A²), so a 10⁻³ error in the inner surface moves t* by 10⁻³ to 5 × 10⁻³ M. On the same frames, the native finder removes the scatter. Those Cartesian measurements are kept in the [JSON](HORIZON_FORMATION_FOLD.json) under `cartesian_finder_ladder_superseded`.

## Limits

- **One configuration, one gauge.** The data is equal mass, head-on and time-symmetric, evolved with 1+log slicing. t* is a property of the slicing, not a spacetime invariant.
- **Seeding.** N = 240 was seeded from N = 192, because its forward run ended before both branches were present.
- **Truncation floor.** At degree 24, the native finder's inner branch keeps an RMS residual expansion of about 3 × 10⁻⁴, which reflects spectral truncation of the pinched surface. Degree 24 was chosen from the Cartesian degree study. The native finder's own degree dependence was not swept.

## Next steps

1. Run a degree sweep with the native finder, to confirm that degree 24 does not limit t*.
2. Use a boosted or non-time-symmetric configuration, where the area's first variation is not suppressed.
3. Run an independent analytic check: the exact Brill–Lindquist family has a fold in the separation d at about 0.766, so the same estimators should recover |O| ∝ (d* − d)^½ with no evolution involved.

## Reproduction

Run from the G: test repository. Evolutions use one Vulkan process at a time. Tracking, the benchmark and the plate run on the CPU only and can run in parallel.

~~~powershell
$py = '.\.venv-slang\Scripts\python'
bash run_formation_ladder.sh                  # N = 96, 120, 144, 192 (48 minutes, frames for t in [0.14, 0.32])
bash run_formation_n240.sh                    # N = 240 to t = 0.21, then native tracking (about 70 minutes)
foreach ($n in 120, 144, 192) {
  & $py formation_track.py runs/formation/n$n --finder cartoon --degree 24 --t-max 0.21 --out runs/formation/n$n/formation_native.json
}
& $py fpl.py formation runs/formation/n120/formation_native.json runs/formation/n144/formation_native.json `
    runs/formation/n192/formation_native.json runs/formation/n240/formation_native.json --primary 240 --window 0.05 `
    --out docs/HORIZON_FORMATION_FOLD.png
& $py check_cartoon_mots.py --n 96 120 144 192 --degree 24 --separation 0.76   # exact-horizon benchmark
& $py -m unittest test_cartoon_mots test_forgeplotlib
~~~

The frames were deleted after the study to save space. The scripts above regenerate them.
