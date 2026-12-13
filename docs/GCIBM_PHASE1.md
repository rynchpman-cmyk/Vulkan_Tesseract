# Phase 1 | Static immersed boundaries in Modified Cartoon

**Decision: keep the static prototype experimental.** The near-cut derivative and reflected-wave tests support further work. The moving-puncture gauge loses convergence order and amplifies edge errors on the fine grid. Hold dynamic excision until incoming gauge data are controlled. [Compact numerical records](GCIBM_PHASE1.json) include failed controls and all completed time series.

## Design

All tests use positive cell-centred rho, both signs of z, length 3, spacing h = 3/N and a spherical cut at coordinate radius 0.30. The signed distance is r - 0.30. The 4.01h interior shell covers the nested FD4 dependencies. Each ghost selects the larger of rho and |z|, marches outward along that coordinate and uses only exterior centres. The CPU builds the donor list once. This is directional extrapolation, not interpolation along a general surface normal. Direction changes at 45 degrees deserve particular attention.

The isolated Vulkan subclass fills all 31 components before the existing algebraic projection, including initialization and all SSP-RK3 stages. It zeros interior rates after the ordinary dense RHS. The auxiliary geometry cache is recomputed from filled data. This is a numerical test, with no claim of GPU work saved. The deep core uses finite placeholders. Changing deep W and lapse from 1 to 0.05 avoided a nonpositive Cartesian interpolation in an early observer test. No exterior diagnostic stencil reaches the core. CPU regressions check coverage, trace-free symmetric polynomial reconstruction and wave reflection.

## Manufactured fields

Set f = exp(-4 r^2), T_ij = x_i x_j f. Start with NaNs inside, compare the degree-five Vulkan fill (12 donors) with NumPy, and evaluate the actual FP64 Cartoon kernels on the first 4h outside the cut. Report unweighted RMS over that band. The expected derivatives are -8 rho f, (64 z^2 - 8) f, rho z (64 rho^2 - 24) f and rho f for the suppressed derivative of T_xy. That final check isolates the SO(2) generator and does not differentiate across the cut.

| N | Ghost-max | d_rho(f) | d_zz(f) | d_rhorho(T_xz) | d_y(T_xy) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 96 | 0.0050972 | 0.00042906 | 0.028308 | 0.00039863 | 9.531e-18 |
| 144 | 0.00047295 | 5.6342e-05 | 0.0056182 | 0.00032677 | 1.71e-17 |
| 192 | 7.7517e-05 | 1.3028e-05 | 0.001798 | 0.00015661 | 1.3229e-17 |
| 288 | 6.6919e-06 | 1.6507e-06 | 0.00030029 | 3.8515e-05 | 1.8052e-17 |
| 384 | 1.3682e-06 | 3.6224e-07 | 9.1737e-05 | 1.4662e-05 | 1.1362e-17 |
| 576 | 1.0753e-07 | 4.7961e-08 | 1.601e-05 | 3.0322e-06 | 1.9176e-17 |
| 768 | 1.7896e-08 | 1.1821e-08 | 4.8018e-06 | 1.0134e-06 | 1.1756e-17 |
| Order | 6.0739 | 5.0285 | 4.2296 | 3.7348 | - |

Orders fit the four finest points against h in log space. The tensor second derivative approaches fourth order only on fine grids. The manufactured closure and the stabilized evolution closure are different.

## Reflected wave

A separate NumPy RK4 test solves the axisymmetric flat wave equation with centered fourth-order spatial differences and dt = 0.24h. A homogeneous Dirichlet sphere intentionally reflects the pulse. The exact field is [F(r+t) - F(0.6-r+t)]/r for F(s) = exp(-((s-0.66)/0.10)^2). The outside edge stays fixed beyond the pulse. Compare at t = 0.72 after reflection over 0.30 <= r < 1.25, weighting squared errors by rho. The target peak of -r u is one.

| N | Quintic relative L2 | Quadratic relative L2 | Quadratic reflected peak |
| ---: | ---: | ---: | ---: |
| 96 | 1.452 | 0.019182 | 1.00135 |
| 144 | 3.935 | 0.008225 | 1.00292 |
| 192 | 0.001442 | 0.003352 | 1.00077 |
| 288 | 183.72 | 0.001167 | 1.00014 |

Pin the polynomial at the actual intersection and fit either eight exterior samples (quintic) or four (quadratic). The first choice failed badly despite an excellent N=192 result. The second reduced error monotonically. This validates one reflection over this time window only. A reflecting scalar wall supplies no physical boundary condition for a black hole.

## Single Schwarzschild puncture

Time-symmetric mass-one isotropic data have W = lapse = (1 + 0.5/r)^-2, zero shift and a throat at r = 0.5. The cut lies on the other side of the throat. The coordinates of the cut are fixed while the gauge and fields evolve. Use 1+log, CFL 0.04, FP64 and a separate identical uncut control at each resolution.

**Characteristic check.** Increasing r points into the retained grid. Initially the radial null speeds are +/- lapse W = +/-0.0197754 at the cut. The 1+log lapse principal speeds are +/- W sqrt(2 lapse), about +/-0.07458. The flat conformal shift block in the shader uses Laplacian plus one third gradient of divergence with driver coefficient one. Its transverse and longitudinal speeds are +/-1 and +/-sqrt(4/3). These are initial principal-part checks, not a full evolving CCZ4 characteristic decomposition. A positive speed already rules out pure outflow. The fast shift sector can traverse the 0.26 gap to the measuring shell in about 0.225 time units. A cut inside the coordinate throat cannot be treated as causally isolated.

Raw quintic extrapolation failed the finite-state / magnitude guard at N=96 by t=0.48. A separate N=144 pilot lost the Vulkan device, so it is excluded. Completed runs wait on the device every 16 steps. The revised closure extrapolates degree-two fits over six donors after subtracting the initial radial profile from W and lapse, then restores that profile. Both degree and background changed, so their separate effects are unresolved.

H and M are rho-weighted RMS Hamiltonian and momentum-vector norms on the two central y planes of the Cartesian FD4 observer for 0.56 < r < 1. Field RMS is unweighted across 31 components and folded cells in the same spherical interval, relative to the matched uncut state by subtraction. Edge is the largest absolute component difference in the first 2h of active cells.

| N | t | H-base | H-cut | M-base | M-cut | Field-RMS | Edge |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 96 | 0.12 | 0.00016597 | 0.00016597 | 2.0588e-07 | 2.0588e-07 | 4.3626e-10 | 4.1957e-05 |
| 144 | 0.12 | 3.3641e-05 | 3.3641e-05 | 4.1436e-08 | 4.1436e-08 | 5.7121e-11 | 2.0758e-05 |
| 192 | 0.12 | 1.0448e-05 | 1.0448e-05 | 1.2924e-08 | 1.2924e-08 | 1.1018e-11 | 1.9895e-05 |
| 96 | 0.24 | 0.00016587 | 0.00016587 | 4.1121e-07 | 4.1122e-07 | 6.4266e-08 | 0.00027832 |
| 144 | 0.24 | 3.3621e-05 | 3.3623e-05 | 8.2742e-08 | 8.2747e-08 | 3.0178e-08 | 0.00025405 |
| 192 | 0.24 | 1.0442e-05 | 1.0442e-05 | 2.5801e-08 | 2.5804e-08 | 1.9438e-08 | 0.0003993 |
| 96 | 0.48 | 0.00016554 | 0.00016558 | 8.1892e-07 | 8.218e-07 | 8.0156e-06 | 0.0015702 |
| 144 | 0.48 | 3.3561e-05 | 3.6762e-05 | 1.6484e-07 | 1.8864e-07 | 4.526e-06 | 0.0014289 |
| 192 | 0.48 | 1.0433e-05 | 1.5181e-05 | 5.1485e-08 | 8.1025e-08 | 4.4892e-06 | 0.0092807 |

## Interpretation

- The wave error fit gives order 2.58 across the four grids. The manufactured degree-five fit cannot be used as evidence of fourth-order wave or CCZ4 evolution.
- At t = 0.48, fitted H and M orders across N = 96, 144, 192 drop from 3.985 and 3.989 without the cut to 3.465 and 3.361 with it. Both norms decrease, but at N = 192 they exceed the control by 45.5% and 57.4%. Exterior field differences plateau and the peak edge discrepancy rises to 0.00928. These are short-time measurements, with no demonstrated long-time stability.
- At N = 144, disabling shift evolution in **both** runs reduces the endpoint exterior RMS difference from 4.5260e-6 to 6.3763e-12. Fixed-shift H is 3.35204435e-5 uncut and 3.35204429e-5 cut. M is 1.64742383e-7 and 1.64742959e-7 respectively. Edge disagreement remains 1.003e-4. This strongly implicates the shift sector. It also changes the gauge and signal travel time. The small exterior error alone cannot validate the inner boundary.
- Before moving the cut, test prescribed incoming shift characteristics against a known exterior solution. Require bounded near-cut error under refinement, recovery of the uncut constraint orders and a longer observation window. Keep the fixed-shift pair as a diagnostic.

## Reproduction

From the test repo root, use one Vulkan process at a time. Each command below waits for the preceding process. The vacuum driver writes small JSON files and keeps comparison states only in memory. The raw quintic case is a failure control.

```powershell
$py = '.\.venv-slang\Scripts\python.exe'
& $py -m unittest test_gcib_static
& $py gcib_wave.py
& $py -c "from gcib_wave import wave; print([wave(n,5) for n in (96,144,192,288)])"
foreach ($n in 96,144,192) { & $py gcib_vacuum.py $n runs/gcib1 2 }
foreach ($n in 288,384,576,768) { & $py gcib_vacuum.py $n runs/gcib1 probe }
& $py gcib_vacuum.py 144 runs/gcib1 2 --fixed-shift
& $py gcib_vacuum.py 96 runs/gcib1 5
```
