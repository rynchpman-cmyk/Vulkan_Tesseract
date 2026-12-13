# Constraint and field errors through horizon formation

**The original FP32 runs do not show consistent constraint convergence.** The initial Hamiltonian error fell with every refinement, but by t = 0.5 its value at N = 240 was more than twice the N = 120 value. The outer area trend should therefore be interpreted separately from solver-wide accuracy.

## Vacuum constraints

These measurements use the same five v2 runs as the [horizon study](CARTOON_HORIZONS.md). Each entry is a cylindrical volume-weighted L2 norm. Smaller values indicate closer agreement with the vacuum constraints.

### Hamiltonian

| Time | N = 120 | N = 150 | N = 180 | N = 210 | N = 240 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| 0.000 | 3.7857e-03 | 1.5000e-03 | 7.2701e-04 | 4.3422e-04 | 3.4553e-04 |
| 0.140 | 3.8967e-03 | 2.4801e-03 | 2.8255e-03 | 3.3402e-03 | 4.2016e-03 |
| 0.160 | 3.9249e-03 | 2.8949e-03 | 3.0913e-03 | 3.6071e-03 | 4.6601e-03 |
| 0.180 | 3.9565e-03 | 3.2357e-03 | 3.1836e-03 | 3.7637e-03 | 4.7679e-03 |
| 0.300 | 4.1986e-03 | 4.0153e-03 | 3.6856e-03 | 4.7834e-03 | 6.1997e-03 |
| 0.500 | 4.2346e-03 | 4.5267e-03 | 4.5072e-03 | 7.4253e-03 | 9.4533e-03 |

### Momentum

| Time | N = 120 | N = 150 | N = 180 | N = 210 | N = 240 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| 0.000 | 0.0000e+00 | 0.0000e+00 | 0.0000e+00 | 0.0000e+00 | 0.0000e+00 |
| 0.140 | 7.2909e-05 | 1.2658e-04 | 1.9861e-04 | 2.8555e-04 | 3.9981e-04 |
| 0.160 | 9.4931e-05 | 1.8301e-04 | 2.5520e-04 | 3.6647e-04 | 5.0790e-04 |
| 0.180 | 1.1494e-04 | 2.5315e-04 | 3.1506e-04 | 4.5149e-04 | 6.1284e-04 |
| 0.300 | 3.4003e-04 | 9.0714e-04 | 7.2738e-04 | 8.4956e-04 | 1.0515e-03 |
| 0.500 | 3.6579e-04 | 7.6976e-04 | 7.7657e-04 | 2.1031e-03 | 1.7857e-03 |

The observer reconstructed a ten-row Cartesian slab and evaluated the two central y planes. Four neighboring rows on either side support two nested FD4 derivatives. The region has ρ < 0.7, absolute z < 1 and distance of at least 0.20 from both initial punctures. The [boundary investigation](CARTOON_BOUNDARY.md) uses a different five-cell mask over the larger observer volume, so its norms are not directly comparable.

## Field differences relative to N = 240

RMS differences use six-point interpolation in each direction on common meridional points in the same region with ρ ≥ 0.08. The comparison uses the finest numerical run as a reference. Its own discretization errors remain present.

| Time | N | Lapse RMS | W RMS | All 31 fields RMS |
| :--- | ---: | ---: | ---: | ---: |
| 0.000 | 120 | 1.6835e-08 | 1.6835e-08 | 4.2761e-09 |
| 0.000 | 150 | 1.0398e-08 | 1.0398e-08 | 2.6412e-09 |
| 0.000 | 180 | 9.3824e-09 | 9.3824e-09 | 2.3831e-09 |
| 0.000 | 210 | 9.7424e-09 | 9.7424e-09 | 2.4746e-09 |
| 0.140 | 120 | 1.6844e-06 | 3.0764e-06 | 9.1896e-06 |
| 0.140 | 150 | 1.3268e-06 | 2.5153e-06 | 8.5067e-06 |
| 0.140 | 180 | 8.2972e-07 | 1.9857e-06 | 8.3185e-06 |
| 0.140 | 210 | 4.3481e-07 | 1.2186e-06 | 8.7714e-06 |
| 0.160 | 120 | 1.9260e-06 | 3.3664e-06 | 1.3171e-05 |
| 0.160 | 150 | 1.5154e-06 | 2.7381e-06 | 1.2211e-05 |
| 0.160 | 180 | 9.4394e-07 | 2.1537e-06 | 1.2410e-05 |
| 0.160 | 210 | 4.9366e-07 | 1.3376e-06 | 1.3499e-05 |
| 0.180 | 120 | 2.1672e-06 | 3.6337e-06 | 1.7576e-05 |
| 0.180 | 150 | 1.7094e-06 | 2.9830e-06 | 1.6447e-05 |
| 0.180 | 180 | 1.0578e-06 | 2.3552e-06 | 1.7031e-05 |
| 0.180 | 210 | 5.4824e-07 | 1.4767e-06 | 1.8746e-05 |
| 0.300 | 120 | 3.6467e-06 | 4.9918e-06 | 4.0709e-05 |
| 0.300 | 150 | 2.8825e-06 | 4.4719e-06 | 4.9176e-05 |
| 0.300 | 180 | 1.7310e-06 | 3.4937e-06 | 4.5820e-05 |
| 0.300 | 210 | 8.6342e-07 | 2.3303e-06 | 4.8647e-05 |
| 0.500 | 120 | 6.2032e-06 | 7.0653e-06 | 6.0630e-05 |
| 0.500 | 150 | 4.8887e-06 | 5.7455e-06 | 6.7952e-05 |
| 0.500 | 180 | 2.8075e-06 | 3.9432e-06 | 7.5585e-05 |
| 0.500 | 210 | 1.4086e-06 | 2.4195e-06 | 7.2059e-05 |

At t = 0.5, the lapse and conformal factor W move closer to the finest run with each refinement. The combined RMS does not. It weights the 31 packed components equally without normalizing their scales.

## Precision follow-up

The [controlled precision study](CARTOON_PRECISION.md) repeated the five grids with mixed and double precision. Full double precision restored approximately fourth-order convergence in both local constraints through t = 0.5.

[Combined measurements](cartoon-results/cartoon_ladder/measurements.json) · [HTML plots](cartoon-results/cartoon_ladder/report.html)

[Horizon formation](CARTOON_HORIZONS.md) · [Constraint and field errors](CARTOON_CONSTRAINTS.md) · [Boundary correction](CARTOON_BOUNDARY.md) · [Run instructions](MODIFIED_CARTOON.md#matched-v2-horizon-study)
