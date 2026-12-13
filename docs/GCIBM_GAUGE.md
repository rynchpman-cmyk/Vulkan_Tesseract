# Incoming shift modes at a static immersed boundary

## What changed

This follow-up to [Phase 1](GCIBM_PHASE1.md) keeps the cut at r = 0.30, the quadratic background-subtracted ghosts, the live Gamma driver, CFL 0.04 and the FP64 Schwarzschild setup. The control and cut pairs advance to t = 0.72. [Numerical records](GCIBM_GAUGE.json) include the failed radial fit, driver comparison and time series. No binary or moving cut was used.

Let n point from the cut toward increasing radius. In the initially flat conformal metric, the shift driver with unit coefficient has a Laplacian and one third of a gradient of divergence. In the one-dimensional normal principal block the transverse speed is 1 and the longitudinal speed is sqrt(4/3). Write C = I + (sqrt(4/3) - 1) n n^T. The combinations tested are

- Incoming to the retained grid, W_in = B - C d_n beta.
- Outgoing toward the cut, W_out = B + C d_n beta.

The sign follows by substituting a wave f(r - ct) and B = partial_t beta. FD4 evaluates d_n on the folded grid with the existing axis parity. These are frozen-coefficient shift diagnostics. Advection, evolving metric, lapse, constraint and other couplings prevent interpreting them as the full CCZ4 characteristic basis.

After each RHS evaluation, add -4 (1 - (r - R)/(2h)) (W_in - target)/h to the driver rate in the first 2h outside R. The paired version adds the same term to the evolved conformal connection rate, leaving the direct penalty on B minus Gamma zero. It can affect outgoing fields and constraints. This is a numerical penalty, with no proof of constraint preservation.

## Where the target comes from

1. **Prescribed control (4c).** Sample W_in from the corresponding uncut trajectory every four steps, then interpolate at SSP-RK3 times 0, 1 and 1/2 within each step. This requires a reference solution and tests the response to supplied data. The characteristic samples stay in memory.
2. **Autonomous filter (4ca).** In the 2h band, measure W_in on the filled state. Fit the scalar n dot W_in by unweighted least squares in 1, d, d^2 with d = (r - R)/h. Multiply the fit by n. This damps departures from a smooth radial profile but leaves its mean undetermined. The filter uses no reference data. It assumes spherical symmetry, a stronger restriction than axisymmetry.
3. **Failed control (4cr).** Independently fit radial shift and driver components across 6h and differentiate the fitted shift. At N = 96 the peak edge difference grew from 0.000126 at t = 0.12 to 0.639 at 0.36. The finite-state or magnitude guard tripped at 0.48. This case is excluded from convergence fits.

## Why correct both rates?

At N = 144 and t = 0.48 the same prescribed input and gain give the following results. The driver-only penalty improves the exterior but raises the peak edge error. Pairing the two corrections avoids that increase. Both incoming and outgoing differences change.

| Treatment | Edge | Exterior RMS | Incoming RMS | Outgoing RMS |
| --- | ---: | ---: | ---: | ---: |
| No penalty | 1.429e-3 | 4.526e-6 | 9.419e-4 | 5.840e-4 |
| Driver only | 2.963e-3 | 2.027e-7 | 2.282e-5 | 2.450e-5 |
| Paired | 6.795e-5 | 2.028e-7 | 2.273e-5 | 2.448e-5 |

H and M use the Phase 1 Cartesian constraint diagnostic. Exterior RMS is the absolute RMS difference across all 31 fields for 0.56 < r < 1. Edge is the maximum absolute component difference within 2h of the cut. Incoming RMS compares the three W_in components in that band to the corresponding uncut values, including the effect of the ghost fill. Orders fit log residual against log spacing over three resolutions.

## Comparison at t = 0.48

| N | Method | H | M | Edge | Exterior-RMS | Incoming-RMS |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 96 | Phase-1 | 0.00016558 | 8.218e-07 | 0.0015702 | 8.0156e-06 | - |
| 96 | Uncut | 0.00016554 | 8.1892e-07 | - | - | - |
| 96 | Filter | 0.00016546 | 8.194e-07 | 0.00056603 | 7.4306e-06 | 0.00064865 |
| 96 | Prescribed | 0.00016549 | 8.2064e-07 | 8.2634e-05 | 7.1518e-07 | 4.8693e-05 |
| 144 | Phase-1 | 3.6762e-05 | 1.8864e-07 | 0.0014289 | 4.526e-06 | - |
| 144 | Uncut | 3.3561e-05 | 1.6484e-07 | - | - | - |
| 144 | Filter | 3.3603e-05 | 1.6546e-07 | 8.9515e-05 | 2.565e-06 | 0.00010533 |
| 144 | Prescribed | 3.3597e-05 | 1.6563e-07 | 6.7946e-05 | 2.0276e-07 | 2.2729e-05 |
| 192 | Phase-1 | 1.5181e-05 | 8.1025e-08 | 0.0092807 | 4.4892e-06 | - |
| 192 | Uncut | 1.0433e-05 | 5.1485e-08 | - | - | - |
| 192 | Filter | 1.0448e-05 | 5.1632e-08 | 0.00027252 | 1.1101e-06 | 0.00035166 |
| 192 | Prescribed | 1.0445e-05 | 5.1587e-08 | 7.364e-05 | 4.0167e-08 | 1.4405e-05 |

| Method | H-order | M-order |
| ---: | ---: | ---: |
| Uncut | 3.9846 | 3.989 |
| Filter | 3.9816 | 3.9854 |
| Prescribed | 3.9824 | 3.9887 |

## Comparison at t = 0.72

| N | Method | H | M | Edge | Exterior-RMS | Incoming-RMS |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 96 | Uncut | 0.00016509 | 1.222e-06 | - | - | - |
| 96 | Filter | 0.00016488 | 1.2289e-06 | 0.00072261 | 2.2954e-05 | 0.00084635 |
| 96 | Prescribed | 0.00016511 | 1.2398e-06 | 0.00030202 | 1.091e-06 | 8.8922e-05 |
| 144 | Uncut | 3.3572e-05 | 2.4647e-07 | - | - | - |
| 144 | Filter | 3.4124e-05 | 2.5448e-07 | 0.00027854 | 5.3529e-06 | 0.00029988 |
| 144 | Prescribed | 3.407e-05 | 2.5414e-07 | 0.00026206 | 3.2706e-07 | 4.5143e-05 |
| 192 | Uncut | 1.064e-05 | 7.757e-08 | - | - | - |
| 192 | Filter | 1.0888e-05 | 7.8812e-08 | 0.00038757 | 1.2544e-05 | 0.00057585 |
| 192 | Prescribed | 1.0826e-05 | 7.8487e-08 | 0.00026832 | 8.8553e-08 | 2.8985e-05 |

| Method | H-order | M-order |
| ---: | ---: | ---: |
| Uncut | 3.9539 | 3.9757 |
| Filter | 3.9182 | 3.9576 |
| Prescribed | 3.9284 | 3.9767 |

## Decision

**Keep the paired penalty as an experiment. Hold moving excision.** At N = 192 and t = 0.48 the autonomous filter reduces the excess in H from 45.5% to 0.15% and in M from 57.4% to 0.29%. The peak cut discrepancy falls by a factor of 34. The earlier loss of fourth-order constraint convergence is largely removed over the measured interval.

This does not ensure field convergence. At t = 0.72, the filtered exterior RMS rises from 5.35e-6 at N = 144 to 1.25e-5 at N = 192. Even at t = 0.48 its edge discrepancy is higher on the finest grid than on the middle grid. The prescribed control reaches 8.86e-8 exterior RMS at N = 192 and t = 0.72, about 142 times smaller than the filter. Its peak edge difference also flattens between the two finest grids. The two methods differ in their incoming target. This identifies target accuracy as a concrete limitation. It does not prove the cause of all remaining error.

The next static test should supply an independently evolved radial incoming mode and measure the residual by angular component. The spherical filter would suppress real angular structure in a binary. Before using moving boundaries, require a nonspherical test and account for characteristic speeds relative to the moving surface, including the other CCZ4 modes.

## Reproduction

Run serially in the test checkout. The first campaign measures all reported final pairs. The other two reproduce the rate comparison and unstable fit. The uncut control runs first in each process. Only prescribed modes read its characteristic samples. The command writes compact JSON, with no snapshot files.

```powershell
$py = '.\.venv-slang\Scripts\python.exe'
& $py -m unittest test_gcib_static test_gcib_gauge
foreach ($n in 96,144,192) {
    & $py gcib_gauge.py $n 4ca 4c --measure --end 6 --folder runs/gauge_final
    if ($LASTEXITCODE) { throw "Campaign failed at $n" }
}
& $py gcib_gauge.py 144 0 4 4c 1c --folder runs/gauge_pilot
& $py gcib_gauge.py 96 4cr 4c --measure --end 6 --folder runs/gauge_long
```
