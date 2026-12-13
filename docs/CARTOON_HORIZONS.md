# Common horizon formation across five resolutions

**The three finest grids resolved both common horizon branches by t = 0.152.** The outer surface area became more consistent under refinement. The [constraint measurements](CARTOON_CONSTRAINTS.md) still show increasing error in the evolved fields, so the evidence supports convergence of the area only.

The study used equal-mass, time-symmetric punctures at separation 0.78 in a box of length 3. All five runs used Modified Cartoon v2, FD4 and CFL 0.04. The runs advanced 3,750 steps in total and saved 630 snapshots at intervals of 0.004 through t = 0.5.

## When the branches appeared

The tracker followed the outer marginally outer trapped surface (MOTS) backward from t = 0.5. A separate search found the inner surface. The principal stability eigenvalue λ distinguishes the branches by sign. The table gives the first detected pair and the preceding time when the outer solve failed. A failed solve cannot establish that a surface was absent.

| N | Prior miss | First pair | Outer cells/radius | Outer λ | Inner λ |
| :--- | ---: | ---: | ---: | ---: | ---: |
| 120 | 0.160 | 0.164 | 14.80 | +0.01671 | -0.01684 |
| 150 | 0.152 | 0.156 | 18.43 | +0.01561 | -0.01700 |
| 180 | 0.144 | 0.148 | 21.74 | +0.00134 | -0.00156 |
| 210 | 0.148 | 0.152 | 25.87 | +0.01902 | -0.02284 |
| 240 | 0.144 | 0.148 | 29.32 | +0.01254 | -0.00895 |

The repo requires at least 16 cells per mean radius and a real eigenvalue magnitude of at least 0.005 for a resolved sign, with imaginary magnitude at most 0.005.

- **N = 120** fell below the spatial threshold at the first detection.
- **N = 180** had two marginal signs at t = 0.148. At t = 0.152 the eigenvalues were +0.02109 and −0.02473.
- **N = 150, 210 and 240** cleared both checks on their first detected pairs.

The three finest grids first cleared both checks at t = 0.152, 0.152 and 0.148, respectively. This one-snapshot spread describes detection times. It is not a confidence interval for the exact formation time.

## Outer area at matched times

| Time | N = 120 | N = 150 | N = 180 | N = 210 | N = 240 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| 0.180 | 49.02624 | 49.00123 | 49.00074 | 48.98979 | 48.99409 |
| 0.220 | 49.04623 | 49.02475 | 49.01876 | 49.00884 | 49.00464 |
| 0.260 | 49.04580 | 49.03536 | 49.02547 | 49.01935 | 49.01798 |
| 0.300 | 49.05679 | 49.04616 | 49.03598 | 49.03586 | 49.03030 |
| 0.340 | 49.07751 | 49.05422 | 49.04638 | 49.04690 | 49.04116 |
| 0.380 | 49.08722 | 49.06457 | 49.06002 | 49.05590 | 49.05170 |
| 0.420 | 49.09202 | 49.07982 | 49.07530 | 49.06821 | 49.06641 |
| 0.460 | 49.09940 | 49.09620 | 49.08558 | 49.08044 | 49.08002 |
| 0.500 | 49.11935 | 49.10474 | 49.09383 | 49.09283 | 49.09072 |

The root-mean-square (RMS) difference uses all nine rows above, weighting each time equally.

| Grid pair | RMS area difference |
| :--- | ---: |
| 120 → 150 | 0.017440 |
| 150 → 180 | 0.007972 |
| 180 → 210 | 0.006244 |
| 210 → 240 | 0.003761 |

At t = 0.5 the three finest areas span 0.00311, about **0.0063%** of the finest value. The grid ratios vary, and differences in the coordinate radius and stability eigenvalue do not decrease consistently. These measurements do not establish a formal order of convergence.

## Sensitivity to angular resolution

Increasing the maximum even harmonic degree from 16 to 20 also increased angular quadrature from 64 × 32 to 80 × 40. All three fine grids retained a positive outer eigenvalue at t = 0.152.

| N | Area at 0.18, ℓ ≤ 16 | Area at 0.18, ℓ ≤ 20 | Outer λ at 0.152, ℓ ≤ 20 |
| :--- | ---: | ---: | ---: |
| 180 | 49.000745 | 49.003535 | 0.01186 |
| 210 | 48.989792 | 48.996585 | 0.01807 |
| 240 | 48.994086 | 48.993349 | 0.01712 |

The solver used a spectral residual tolerance of 10⁻⁷, tighter than the campaign default of 5 × 10⁻⁴. The observer reconstructed centered Cartesian patches at native spacing with six-point radial interpolation, computed the FD4 connection and sampled the surface by trilinear interpolation. The N = 120 endpoint array matched the earlier v2 checkpoint exactly. A matched full 3D comparison through formation remains outstanding.

[Combined measurements](cartoon-results/cartoon_ladder/measurements.json) · [HTML plots](cartoon-results/cartoon_ladder/report.html)

[Horizon formation](CARTOON_HORIZONS.md) · [Constraint and field errors](CARTOON_CONSTRAINTS.md) · [Boundary correction](CARTOON_BOUNDARY.md) · [Run instructions](MODIFIED_CARTOON.md#matched-v2-horizon-study)
