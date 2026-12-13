# Static immersed boundary | Angular modes and late-time field error

**Decision.** The static spherical exterior reversal is resolved through the tested endpoint. Keep moving excision on hold. A quadrupolar lapse disturbance reveals a large bias in the angular incoming signal.

**Scope.** This follow-up to the [incoming shift study](GCIBM_GAUGE.md) tests the reversal between N = 144 and 192 at t = 0.72. See [numerical records](GCIBM_MODES.json) for every sampled time, the control variants and the perturbed trajectories. Only static cuts were tested.

## What changed

Use the same sphere of radius R = 0.30, the same SSP-RK3 FP64 Cartoon solver, CFL 0.04 and the same gain-four paired driver and connection correction. The previous spherical filter forced the target to a radial vector. The new method fits Cartesian components separately on the folded grid. It estimates the incoming signal from the evolving retained solution at every stage. It does not evolve an auxiliary interior or read uncut data. The uncut run provides comparison values only.

For d = (r - R)/h and mu = z/r, fit products of 1, d, d^2 with Legendre polynomials in mu. Even components use degrees 0 to 4. Odd components use degrees 0 to 3 times rho/r, respecting half-turn parity. NumPy computes the least-squares maps once. The Slang kernels apply them on the GPU.

- For the ghost fill use exterior centres in 0 <= d < 6. Subtract the known initial spherical profile for W and lapse before fitting and add it back at the ghost location. Project the state algebraically as before.
- For the penalty target fit the measured vector B - C d_n beta over 0 <= d < 2, with the same frozen normal-speed matrix C as in the previous report. Apply the fit on that same band. Only deviations from the retained modes are penalized.
- The matrix for the incoming target is a projector. The test suite checks this and exact reproduction of low angular polynomials of both parities. The finite angular cutoff can attenuate higher modes. Dense shell maps cost extra work and memory.

## Isolating the change

Exterior RMS is the absolute difference from the matching uncut calculation over all 31 fields and folded cells with 0.56 < r < 1. Values below are at t = 0.72. Previous refers to the old spherical filter. Shift-only uses the new vector projection with the old directional ghost fill. Joint-fit also replaces the directional ghost fill. A cubic radial ghost fit at N = 96 gave 7.44e-5, worse than the quadratic, so refinement tests use the quadratic.



| N | Previous | Shift-only | Joint-fit |
| ---: | ---: | ---: | ---: |
| 96 | 2.2954e-05 | 2.1814e-05 | 3.4698e-05 |
| 144 | 5.3529e-06 | 1.1433e-05 | 1.0636e-05 |
| 192 | 1.2544e-05 | 1.666e-05 | 3.2732e-06 |

Changing only the incoming projection leaves the reversal intact. Changing the ghost reconstruction as well reduces the N = 192 difference by 3.83 times relative to the previous method. There is a cost. At N = 96 and 144 the new t = 0.72 differences are larger, and even at N = 192 the t = 0.48 difference rises from 1.11e-6 to 3.11e-6. The goal here is consistent refinement, not uniform error reduction.

## Four-grid check

H and M are volume-weighted Hamiltonian and momentum constraint norms. The percentages give changes from the same-grid uncut trajectory. Edge is the maximum component difference in the 2h band, and Incoming is the RMS difference in the three frozen incoming shift components there.

| t | N | Exterior | Edge | Incoming | H | Delta-H(%) | M | Delta-M(%) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.48 | 96 | 1.0059e-05 | 0.00083551 | 0.0009804 | 0.00016552 | -0.012713 | 8.194e-07 | 0.05913 |
| 0.48 | 120 | 7.1258e-06 | 0.0004583 | 0.00058001 | 7.1522e-05 | -0.05643 | 3.5029e-07 | -0.026013 |
| 0.48 | 144 | 5.006e-06 | 0.00025622 | 0.00032234 | 3.3562e-05 | 0.0032362 | 1.6496e-07 | 0.067912 |
| 0.48 | 192 | 3.1132e-06 | 5.3057e-05 | 6.994e-05 | 1.0435e-05 | 0.027529 | 5.1518e-08 | 0.064347 |
| 0.72 | 96 | 3.4698e-05 | 0.0010916 | 0.0012943 | 0.00016499 | -0.063279 | 1.2255e-06 | 0.28072 |
| 0.72 | 120 | 1.966e-05 | 0.00059816 | 0.00071385 | 7.1338e-05 | -0.15329 | 5.2359e-07 | 0.030578 |
| 0.72 | 144 | 1.0636e-05 | 0.00037864 | 0.00036137 | 3.3535e-05 | -0.11019 | 2.4739e-07 | 0.37193 |
| 0.72 | 192 | 3.2732e-06 | 0.00017392 | 4.6196e-05 | 1.067e-05 | 0.2811 | 7.7751e-08 | 0.23338 |
| 0.84 | 96 | 4.6457e-05 | 0.0015291 | 0.00094275 | 0.00016471 | -0.081282 | 1.4308e-06 | 0.65793 |
| 0.84 | 120 | 2.6759e-05 | 0.00081699 | 0.00037166 | 7.1318e-05 | -0.20425 | 6.1117e-07 | 0.27484 |
| 0.84 | 144 | 1.5244e-05 | 0.00048728 | 5.2341e-05 | 3.3639e-05 | -0.22122 | 2.8959e-07 | 0.78071 |
| 0.84 | 192 | 5.4227e-06 | 0.00030463 | 0.00028237 | 1.1072e-05 | 0.48554 | 9.1595e-08 | 0.42756 |

Log-log slopes against h over all four grids. The exterior and edge columns describe differences between methods. These are empirical fits over a finite range.

| t | Exterior | Edge | H-cut | H-uncut | M-cut | M-uncut |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.48 | 1.7091 | 3.9712 | 4.0024 | 4.0032 | 4.0039 | 4.0044 |
| 0.72 | 3.4281 | 2.6411 | 3.9661 | 3.9712 | 3.9901 | 3.9907 |
| 0.84 | 3.1156 | 2.341 | 3.9111 | 3.9191 | 3.9767 | 3.9754 |

At all three tabulated times both exterior and peak edge differences fall on every refinement. At t = 0.84 the N = 192 constraint differences remain below 0.5%. The incoming diagnostic itself rises from 5.23e-5 to 2.82e-4 between the last two grids at that time. This limits extrapolation to later times. The uncut comparison is numerical and is not an exact solution.

## Angular response

Perturb only the initial lapse by multiplying it by 1 + 0.05 exp(-((r-0.5)/0.16)^2) P2(z/r). The spacetime initial data remain Schwarzschild. Regress the radial incoming signal against Legendre degrees 0 through 4 and radial powers 0 through 2 in the 2h band and evaluate at the cut. Subtract the corresponding spherical run to isolate the induced quadrupole coefficient. This probes an angular gauge perturbation on a spherical cut.

| t | N | Uncut-P2 | Cut-P2 | Abs-difference | Exterior |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.24 | 96 | 0.00042394 | 0.012672 | 0.012248 | 7.1522e-07 |
| 0.48 | 96 | 0.0011253 | 0.017822 | 0.016697 | 8.9423e-05 |
| 0.72 | 96 | 0.002243 | 0.022805 | 0.020562 | 0.00018363 |
| 0.24 | 144 | 0.00042706 | 0.0044056 | 0.0039785 | 1.4954e-07 |
| 0.48 | 144 | 0.001139 | 0.0085349 | 0.0073959 | 2.7564e-05 |
| 0.72 | 144 | 0.0023052 | 0.021841 | 0.019536 | 7.4056e-05 |

The table uses the original spherical background for ghost subtraction. At t = 0.72 the N = 144 quadrupole is 9.5 times the reference amplitude despite smaller exterior differences under refinement. In a second control, subtracting the actual perturbed initial lapse profile rather than its spherical part reduces exterior RMS to 1.6381e-4 and 6.7664e-5 at N = 96 and 144 respectively. The N = 144 induced quadrupole is still about 0.0219. This isolates a limitation of estimating incoming data by fitting the measured signal itself. The penalty vanishes on exactly represented modes, even if their amplitude is wrong. An independent model of the incoming angular signal is needed before extending this treatment to mergers.

## Limits and reproduction

The fit assumes a fixed spherical surface centred at the origin. There is no proof of stability, no complete CCZ4 characteristic decomposition, and no test of binary topology or moving boundaries. An angular lapse perturbation tests gauge response only. Neither an independent interior evolution nor uncut characteristics are needed for the fitted target.

Use the test repo root and one Vulkan process at a time. The first number in each mode is radial ghost degree (0 selects the previous directional fill). The second is the maximum even Legendre degree. The driver writes compact JSON, with reference states held only in memory.

```powershell
$py = '.\.venv-slang\Scripts\python.exe'
& $py -m unittest test_gcib_static test_gcib_gauge test_gcib_modes
foreach ($n in 96,120,144,192) {
    & $py gcib_modes.py $n 2-4 --measure --end 7 --folder runs/mode_check
    if ($LASTEXITCODE) { throw "Static run failed at $n" }
}
foreach ($n in 96,144) {
    & $py gcib_modes.py $n 2-4 --amp 0.05 --spherical-bg --folder runs/mode_quad
    if ($LASTEXITCODE) { throw "Spherical background run failed at $n" }
    & $py gcib_modes.py $n 2-4 --amp 0.05 --folder runs/mode_bg
    if ($LASTEXITCODE) { throw "Quadrupole run failed at $n" }
}
& $py gcib_modes.py 96 2-4 3-4 0-4 --folder runs/modes
foreach ($n in 144,192) {
    & $py gcib_modes.py $n 2-4 0-4 --folder runs/modes
}
```
