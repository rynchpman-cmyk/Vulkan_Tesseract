# Static GCIBM | Refreshing the interior predictor

**Decision: proceed to controlled Phase 2 moving-mask tests.** Use a refresh interval of 16 complete steps with stage-matched ghost values for the static reference configuration. This clears the static temporal-error check only. A moving boundary, exposed cells, changing characteristic speeds and mergers have not been validated.

[Previous investigation](GCIBM_DRIVER.md) | [Numerical records](GCIBM_REFRESH.json) | [Regression checks](../check_gcib_refresh.py)

## What changed

- Keep the prior Schwarzschild sphere at radius 0.30, FP64 folded grid, CFL 0.04, live shift, and the same Gaussian quadrupolar lapse perturbation. The rate expansion for interior traceless curvature, K and Theta is now local in time. At the beginning of each block use the predictor's own current state and reset the expansion age. The five projected RHS evaluations use the previous centered coefficient formulas with epsilon = 2 dt. Six spare RK buffers supply the scratch space. The coefficient updates stay on the GPU.
- Apply the quadratic rate expansion at SSP-RK3 times 0, 1 and 1/2 relative to the current step. A refresh every 16 steps adds five full-grid RHS evaluations per 48 ordinary predictor evaluations. This cost includes evaluating the coupled equations inside the cut. It requires interior data and is not exterior-only excision.
- For each predictor step save the three unprojected stage outputs on the inner stencil shell. Run the masked step immediately afterward using the corresponding shell for each stage, then project once. The masked rates inside the cut are zero. This removes whole-run storage and cubic time interpolation. The two solutions advance on one backend with separate current states and shared workspace.
- The uncut control is used for scoring only. A separate N = 96 run skips it. Identical exterior values between the coupled predictor and masked update are expected for this static geometry. That check tests the transfer of shell data. Accuracy is measured separately against the uncut control.

## Does refreshing explain the improvement?

N = 96, positive perturbation. All three cases use the new stage transfer and the same coefficient probe spacing. The once-only control uses one expansion for all 960 steps. Entries are RMS differences from the same-grid uncut evolution across 31 fields for 0.56 < r < 1. The 32 versus 16 comparison changes the refresh interval alone.



| t | Once | Every-32 | Every-16 |
| ---: | ---: | ---: | ---: |
| 0.48 | 3.7717e-09 | 4.9209e-11 | 6.9351e-12 |
| 0.72 | 1.4572e-07 | 1.7642e-10 | 2.2302e-11 |
| 0.84 | 4.3625e-07 | 1.7729e-10 | 2.2027e-11 |
| 0.96 | 9.9112e-07 | 1.652e-10 | 2.0559e-11 |
| 1.08 | 1.8725e-06 | 2.1276e-10 | 2.8062e-11 |
| 1.2 | 3.1047e-06 | 2.581e-10 | 3.2194e-11 |

At t = 1.20 the once-only control reached 3.105e-6 versus 3.219e-11 for 16 steps, a factor of about 96,400. Changing 32 to 16 steps gave another comparison at fixed spatial resolution, reducing the discrepancy by a factor of 8.02. This isolates the benefit of re-expanding independently of the new shell transfer.

## Refinement with the positive perturbation

| N | t | Exterior | Edge | Incoming | H | M | Delta-H(%) | Delta-M(%) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 96 | 0.72 | 2.2302e-11 | 1.3553e-09 | 4.0227e-10 | 0.00016531 | 3.5764e-06 | 4.2057e-07 | 9.1207e-08 |
| 120 | 0.72 | 1.1679e-11 | 6.7208e-10 | 2.271e-10 | 7.1546e-05 | 1.4896e-06 | 1.4671e-06 | -1.4977e-07 |
| 144 | 0.72 | 7.0146e-12 | 4.5638e-10 | 1.3359e-10 | 3.3593e-05 | 7.2714e-07 | 1.0973e-06 | 2.3508e-08 |
| 96 | 0.84 | 2.2027e-11 | 3.0027e-09 | 4.8567e-10 | 0.00016506 | 4.0471e-06 | 6.8542e-07 | 7.0438e-08 |
| 120 | 0.84 | 1.1492e-11 | 1.5458e-09 | 2.7967e-10 | 7.1583e-05 | 1.6799e-06 | 3.0769e-06 | 2.4754e-07 |
| 144 | 0.84 | 6.9387e-12 | 1.1126e-09 | 1.6499e-10 | 3.3741e-05 | 8.1942e-07 | 3.8773e-06 | 2.5319e-07 |
| 96 | 1.2 | 3.2194e-11 | 1.5157e-08 | 1.3273e-09 | 0.00016441 | 2.9172e-06 | -5.0016e-07 | -1.281e-05 |
| 120 | 1.2 | 1.7512e-11 | 9.2048e-09 | 8.8245e-10 | 7.2523e-05 | 1.2772e-06 | 2.0598e-05 | -1.1595e-05 |
| 144 | 1.2 | 1.0855e-11 | 6.9883e-09 | 5.7447e-10 | 3.5722e-05 | 6.3711e-07 | 4.3101e-05 | -3.0556e-06 |

## Angular response after subtracting the spherical background

| N | Amplitude | t | Uncut | Refreshed | Absolute-difference |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 96 | 0.05 | 0.6 | -7.4339e-05 | -7.4339e-05 | 7.5306e-11 |
| 96 | 0.05 | 0.72 | 0.002243 | 0.002243 | 2.8925e-10 |
| 96 | 0.05 | 0.84 | 0.0010701 | 0.0010701 | 2.2994e-09 |
| 96 | 0.05 | 1.2 | 0.0018183 | 0.0018183 | 4.7875e-09 |
| 144 | 0.05 | 0.6 | -7.2367e-05 | -7.2368e-05 | 6.6628e-11 |
| 144 | 0.05 | 0.72 | 0.0023052 | 0.0023052 | 8.823e-12 |
| 144 | 0.05 | 0.84 | 0.0010825 | 0.0010825 | 5.8477e-10 |
| 144 | 0.05 | 1.2 | 0.0018498 | 0.0018498 | 1.5827e-09 |
| 96 | -0.05 | 0.6 | 9.2485e-05 | 9.2485e-05 | 7.8384e-11 |
| 96 | -0.05 | 0.72 | -0.0021866 | -0.0021866 | 3.643e-10 |
| 96 | -0.05 | 0.84 | -0.0010536 | -0.0010536 | 2.1397e-09 |
| 96 | -0.05 | 1.2 | -0.0018225 | -0.0018225 | 4.4621e-09 |

All 30 nonzero-time induced quadrupole samples retained the correct sign. The largest absolute difference was 4.79e-9. The standalone N = 96 angular coefficients matched the scored run within relative 1e-10 and absolute 1e-14. The stage transfer reproduced the predictor at all retained points at every sampled time within the 1e-11 test tolerance.

## Execution and storage

| N | Control-seconds | Paired-seconds | Shell-bytes |
| ---: | ---: | ---: | ---: |
| 96 | 15.984 | 29.685 | 69936 |
| 120 | 24.149 | 46.015 | 89280 |
| 144 | 36.752 | 70.129 | 117552 |

Timings include the diagnostics in these campaigns and exclude device initialization. Paired time includes the predictor and the masked replay. Shell bytes count only the three samples, excluding the extra current state, coefficients and existing solver buffers. At N = 144 the old 0.84 run allocated 9,913,552 shell bytes. The new buffer uses 117,552 bytes at any duration for this cut.

## Reading the results

Edge is the largest absolute component discrepancy in the first 2h outside the cut. Incoming compares the frozen incoming shift combination there. H and M are the original Cartesian weighted constraint norms. Percentages measure their change from the uncut run. Angular values use the original radial Legendre fit, subtracting the corresponding unperturbed trajectory for each method.

All reported differences compare numerical solutions on matching grids. They do not measure absolute physical error. Refining N shortens the physical refresh interval as well as reducing h. The comparison cannot isolate spatial order. The final-time discrepancy is small but nonzero. Stability beyond t = 1.20 is untested.

## Static regression criteria

The project checks in this experiment are regression thresholds chosen for these runs. They are not general stability bounds. Require decreasing exterior and edge discrepancy at t = 0.72, 0.84 and 1.20 for the positive ladder, RMS below 1e-8, edge below 1e-6, H and M within 1% of the corresponding control, correct signs and absolute induced P2 discrepancies below 1e-6. Compare 16 and 32 steps and check the no-control run. The replay mismatch limit is 1e-11. The checker also verifies the reversed perturbation at N = 96.

## Phase 2 handoff

First translate a prescribed spherical mask through cell centres and compare to a matched control. Rebuild the active, ghost and newly uncovered sets at stage times, seed uncovered cells from the predictor, and check coverage of all nested stencils. Recompute relative characteristic speeds with the surface velocity. The static index list, fixed shell allocation and fixed interior coefficients in this experiment cannot move unchanged. Keep the static case as a regression before attempting a binary or topology change.

## Reproduce

Run from the test checkout, one Vulkan process at a time. Without 0 in the interval list the uncut control is omitted. Without --replay only the coupled predictor advances. Each duration unit is 0.12.

```powershell
$py = '.\.venv-slang\Scripts\python.exe'
& $py gcib_refresh.py 96 0 32 16 --replay --folder runs/rolling_pilot
& $py gcib_refresh.py 96 0 960 --replay --folder runs/rolling_once
foreach ($n in 96,120,144) {
    & $py gcib_refresh.py $n 0 16 --replay --measure --folder runs/rolling_verify
    if ($LASTEXITCODE) { throw "Positive run failed at $n" }
}
foreach ($n in 96,144) {
    & $py gcib_refresh.py $n 0 16 --amp 0 --folder runs/rolling_verify
    if ($LASTEXITCODE) { throw "Background failed at $n" }
}
& $py gcib_refresh.py 96 0 16 --amp=-0.05 --replay --measure --folder runs/rolling_verify
& $py gcib_refresh.py 96 16 --replay --folder runs/rolling_free
& $py check_gcib_refresh.py --runs runs --output runs/rolling_checked.json
& $py -m unittest test_gcib_static test_gcib_gauge test_gcib_modes test_gcib_driver test_gcib_refresh
```
