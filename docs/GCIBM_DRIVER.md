# Static GCIBM | Predicting the incoming quadrupole

**The previous 9.5-fold excess at N = 144 and t = 0.72 fell to a 0.66% underestimate.** Independent prediction and direct ghost filling reproduce the sign at all 21 nonzero-time samples across three perturbation tests. The price is a second pass with approximate interior dynamics. Exterior discrepancies plateau under refinement. Keep this as a short-time static experiment.

See the [angular failure case](GCIBM_MODES.md), [frozen characteristic definitions](GCIBM_GAUGE.md) and [measured time series](GCIBM_DRIVER.json). The comparison uses the same mass-one Schwarzschild puncture, radius 0.30, length 3, folded FD4 grid, live shift, FP64 and CFL 0.04. Amplitude multiplies the lapse perturbation exp(-((r-0.5)/0.16)^2) P2(z/r) relative to the original lapse.

## Independent prediction

The old filter leaves a resolved angular mode unchanged even if its amplitude is wrong. This experiment supplies time-dependent interior information from initial data. It requires regularized initial values inside the cut and does not implement pure outflow excision.

1. Evaluate the projected semi-discrete RHS F at the initial state u. With e = 0.002, compute a = F(u), j = [F(u+ea) - F(u-ea)]/(2e), y = u + e^2 j/2, and q = [F(y+ea) + F(y-ea) - 2a]/(2e^2). These five evaluations require no reference trajectory.
2. Predictor 3 advances the ordinary exterior and continues the shift, driver, conformal connections, metric, W and lapse inside the sphere. Replace the interior traceless curvature, K and Theta rates by the corresponding components of a + t j + t^2 q at each RK stage. This Taylor approximation is local to the initial slice. Interior values are auxiliary. The dense kernels still calculate rates before replacement.
3. Record all 31 components on the 4.01h interior stencil shell every four steps, in GPU memory. Run the masked solver again with zero interior rates. Mode 5 uses four-frame cubic interpolation to supply ghost data before algebraic projection at stage output times 1, 1/2 and 1 in step units. This supplies more than the incoming characteristic alone. It requires future predictor samples, so it is a two-pass calculation.
4. Score against a separate uncut run (key 0). The N = 96 positive-amplitude repeat with scoring disabled matched all recorded angular coefficients and measured constraint norms to relative tolerance 1e-10 and absolute tolerance 1e-14.

## Controls

At N = 96, positive amplitude and t = 0.72 the raw uncut P2 coefficient was 0.002242. Freezing the metric and lapse with initial curvature rates gave 0.002036 (1). Letting the metric and lapse evolve gave 0.002158 (2). The quadratic rate predictor gave 0.002229 (3). Feeding its incoming combination through the previous gain-four penalty gave 0.004148 (4). Direct ghost filling recovered 0.002229 (5). These are raw pilot values. The table below subtracts the matching spherical background for each method as in the original study.

## Induced radial P2 coefficient of the incoming shift

Delta is 100 times (ghost / uncut - 1). At t = 0.60 the signal is close to zero. The largest relative error there is 9.37%, an absolute difference of about 6.8e-6.

| N | Amplitude | t | Uncut | Predictor | Ghost | Delta(%) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 96 | 0.05 | 0.12 | 0.000239435 | 0.000239434 | 0.000239433 | -0.000806155 |
| 96 | 0.05 | 0.24 | 0.000423945 | 0.000423868 | 0.000423871 | -0.0172811 |
| 96 | 0.05 | 0.36 | 0.000973996 | 0.000973548 | 0.000973542 | -0.0466217 |
| 96 | 0.05 | 0.48 | 0.00112525 | 0.0011233 | 0.0011233 | -0.173431 |
| 96 | 0.05 | 0.6 | -7.43393e-05 | -7.99885e-05 | -7.99882e-05 | 7.59871 |
| 96 | 0.05 | 0.72 | 0.002243 | 0.00223108 | 0.00223108 | -0.531397 |
| 96 | 0.05 | 0.84 | 0.00107008 | 0.00105058 | 0.00105058 | -1.82229 |
| 144 | 0.05 | 0.12 | 0.00024232 | 0.000242319 | 0.000242318 | -0.000766369 |
| 144 | 0.05 | 0.24 | 0.000427059 | 0.000426973 | 0.000426975 | -0.0195135 |
| 144 | 0.05 | 0.36 | 0.000987389 | 0.000986891 | 0.000986888 | -0.0507816 |
| 144 | 0.05 | 0.48 | 0.00113902 | 0.00113677 | 0.00113677 | -0.19761 |
| 144 | 0.05 | 0.6 | -7.23675e-05 | -7.91446e-05 | -7.91452e-05 | 9.36574 |
| 144 | 0.05 | 0.72 | 0.0023052 | 0.00229001 | 0.00229001 | -0.658979 |
| 144 | 0.05 | 0.84 | 0.00108254 | 0.00105492 | 0.00105493 | -2.55116 |
| 96 | -0.05 | 0.12 | -0.000237793 | -0.000237792 | -0.000237791 | -0.000812776 |
| 96 | -0.05 | 0.24 | -0.000423398 | -0.000423327 | -0.000423331 | -0.0159725 |
| 96 | -0.05 | 0.36 | -0.000964779 | -0.000964351 | -0.000964345 | -0.0449978 |
| 96 | -0.05 | 0.48 | -0.00110363 | -0.00110169 | -0.00110169 | -0.176099 |
| 96 | -0.05 | 0.6 | 9.24851e-05 | 9.80779e-05 | 9.80776e-05 | 6.04695 |
| 96 | -0.05 | 0.72 | -0.00218663 | -0.00217498 | -0.00217498 | -0.532728 |
| 96 | -0.05 | 0.84 | -0.00105356 | -0.0010349 | -0.0010349 | -1.7706 |

## Exterior checks

Exterior RMS and peak edge discrepancy use the original masks and all 31 fields. H and M give percentage changes in the weighted Hamiltonian and momentum norms from the same uncut control.

| N | Amplitude | t | Exterior | Edge | Delta-H(%) | Delta-M(%) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 96 | 0.05 | 0.72 | 1.45732e-07 | 2.93589e-05 | 0.000542419 | -0.000682933 |
| 96 | 0.05 | 0.84 | 4.36227e-07 | 5.58779e-05 | 0.00377779 | -0.000856764 |
| 144 | 0.05 | 0.72 | 1.58493e-07 | 3.31876e-05 | 0.01752 | -0.00264912 |
| 144 | 0.05 | 0.84 | 4.71044e-07 | 6.31325e-05 | 0.135145 | 0.00234865 |
| 96 | -0.05 | 0.72 | 1.27198e-07 | 2.61236e-05 | -0.0104538 | -0.000603352 |
| 96 | -0.05 | 0.84 | 3.76683e-07 | 4.77927e-05 | -0.0295165 | -0.00200657 |
| 96 | 0 | 0.72 | 1.3285e-07 | 2.33313e-05 | -0.0047494 | -0.00763892 |
| 96 | 0 | 0.84 | 3.95976e-07 | 4.22539e-05 | -0.01207 | -0.0161525 |
| 144 | 0 | 0.72 | 1.42817e-07 | 2.39811e-05 | 0.018941 | -0.00448266 |
| 144 | 0 | 0.84 | 4.20382e-07 | 4.36815e-05 | 0.132496 | 0.0148726 |

## Interpretation and cost

At N = 144 and t = 0.72, positive-amplitude exterior RMS falls from 7.406e-5 in the previous spherical-background test to 1.585e-7. The N = 96 value is 1.457e-7. The small increase with refinement, including in the spherical runs, is consistent with a model error floor. These results do not demonstrate exterior convergence. By t = 0.84 the N = 144 quadrupole underestimate grows to 2.55%. No long-time, moving-surface or binary claim follows.

For the positive N = 144 case the measured pass times including diagnostics were 25.35 s for the predictor and 26.43 s for ghost evolution versus 26.26 s for the uncut control. This excludes setup. The 253 frames of 158 cells at 31 doubles require 9,913,552 bytes of GPU storage (about 9.9 MB). No snapshot files were written. Predictor 3 alone agrees closely with the replay and is a useful cheaper control. It continues auxiliary fields throughout the interior, whereas the replay masks the interior. Neither is an exterior-only boundary condition.

Before a moving-cut test, investigate the time-dependent bias by varying predictor order or refresh interval with independent interior data. Check that a proposed refresh does not obtain its input from a reference evolution.

## Reproduction

Run in the test repo, sequentially. The first two loops include scoring. Use a fresh folder for each campaign.

```powershell
$py = '.\.venv-slang\Scripts\python.exe'
& $py -m unittest test_gcib_driver test_gcib_static test_gcib_gauge test_gcib_modes
foreach ($n in 96,144) {
    foreach ($amp in 0.0,0.05) {
        & $py gcib_driver.py $n 3 5 --amp $amp --end 7 --measure --folder runs/driver5
        if ($LASTEXITCODE) { throw "Run failed at $n" }
    }
}
& $py gcib_driver.py 96 3 5 --amp=-0.05 --end 7 --measure --folder runs/driver5
& $py gcib_driver.py 96 3 5 --no-reference --end 7 --measure --folder runs/driver_free
& $py gcib_driver.py 96 1 2 3 4 --end 7 --folder runs/driver_controls
```
