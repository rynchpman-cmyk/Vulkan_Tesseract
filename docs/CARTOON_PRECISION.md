# Fine-grid constraint growth in Modified Cartoon

**Use FP64 for convergence studies.** At N = 240 and t = 0.5, full double precision reduced the Hamiltonian L2 residual by 42.5× and the momentum L2 residual by 2,882× against the original FP32 campaign. Both residuals decreased with every refinement on every sampled evolved slice. The slope of the endpoint error against grid spacing was 4.078 for Hamiltonian and 4.092 for momentum.

## Matched endpoint comparison

The physical domain, CFL, initial parameters, v2 boundary treatment and diagnostic region were fixed across all runs. H is the Hamiltonian constraint and M is the norm of the momentum constraint. See the [original FP32 study](CARTOON_CONSTRAINTS.md) for the masks and component conventions.

| N | FP32 H | Mixed H | FP64 H | FP32 M | Mixed M | FP64 M |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 120 | 0.0042346 | 0.0037685 | 0.0037685 | 0.00036579 | 1.0664e-05 | 1.0624e-05 |
| 150 | 0.0045267 | 0.0014906 | 0.0014906 | 0.00076976 | 4.4364e-06 | 4.1314e-06 |
| 180 | 0.0045072 | 0.0007091 | 0.000709 | 0.00077657 | 3.2867e-06 | 1.9715e-06 |
| 210 | 0.0074253 | 0.00038236 | 0.00038185 | 0.0021031 | 4.0925e-06 | 1.062e-06 |
| 240 | 0.0094533 | 0.00022413 | 0.00022259 | 0.0017857 | 5.5354e-06 | 6.1952e-07 |

Mixed precision tracks the FP64 Hamiltonian closely. Its momentum error bottoms out at N = 180 and then rises, so use FP64 to study refinement. Across all 31 fields at t = 0.5, the [FP64 RMS difference relative to N = 240](cartoon-results/cartoon_fp64/fields.json) fell from 2.28e-6 at N = 120 to 1.94e-7 at N = 210. The finest grid is a numerical reference.

## Where the growth came from

In the original N = 240 endpoint, 66.7% of the weighted squared Hamiltonian error came from ρ > 0.25 and |z| < 0.65 within the measurement region. The band ρ < 0.1 accounted for 0.4%. At N = 120, 76.6% came from within 0.30 of the punctures after the standard 0.20 exclusion. This change in the spatial distribution prompted the precision tests.

The following N = 240 controls used the same endpoint and physical mask. The first four rows retain FP32 initial data and FP32 reconstruction. The initial double pilot used a refined inverse cube root during projection. The two native runs start from double precision Brill–Lindquist data and retain double precision through Cartesian reconstruction.

| Precision experiment | H | M |
| :--- | ---: | ---: |
| FP32 baseline | 0.0094533 | 0.0017857 |
| FP32 increment-form RK pilot | 0.0070234 | 0.0012363 |
| Mixed stages, original input and observer | 0.00034483 | 2.1095e-05 |
| Double pilot, original input and observer | 0.00034339 | 2.0211e-05 |
| FP32 baseline, double reconstruction only | 0.0094567 | 0.0017857 |
| Double pilot, FP32 input, double reconstruction | 0.00024787 | 2.0211e-05 |
| Mixed, native input and reconstruction | 0.00022413 | 5.5354e-06 |
| FP64, native input and reconstruction | 0.00022259 | 6.1952e-07 |

Changing reconstruction alone left the original error essentially unchanged. Preserving the state through RK updates and projection eliminated most of the growth even with FP32 spatial derivatives. Initial data rounding then limited the remaining momentum accuracy. The tests isolate these groups of operations, without assigning a separate share to each individual kernel.

## FP64 convergence by time

For each time and constraint, fit log(error) against log(N) across all five grids. The reported order is the negative slope, since the spacing is 3/N. The time-symmetric initial data have exactly zero momentum residual, so that order is undefined.

| t | H order | M order | N = 240 H | N = 240 M |
| :--- | ---: | ---: | ---: | ---: |
| 0.000 | 4.078 | — | 0.00022348 | 0 |
| 0.140 | 4.078 | 4.094 | 0.00022344 | 1.7438e-07 |
| 0.160 | 4.078 | 4.094 | 0.00022342 | 1.9926e-07 |
| 0.180 | 4.078 | 4.094 | 0.00022341 | 2.2414e-07 |
| 0.300 | 4.078 | 4.094 | 0.00022327 | 3.7318e-07 |
| 0.500 | 4.078 | 4.092 | 0.00022259 | 6.1952e-07 |

The observer measures cylindrical volume-weighted L2 norms in a central Cartesian slab with ρ < 0.7, |z| < 1 and distance at least 0.20 from either initial puncture. These are local constraint orders. They do not establish the order of the horizon finder, global boundary convergence or agreement with a full 3D simulation.

## Outer horizon checks

The same Cartesian observer was initialized from the saved FP32 outer solutions. Positive stability eigenvalues identify the outer branch. The N = 120 detection at t = 0.18 falls below the 16-cell resolution threshold. These checks do not remeasure formation time.

| N | t | FP32 area | Mixed area | FP64 area | FP64 λ |
| :--- | ---: | ---: | ---: | ---: | ---: |
| 120 | 0.18 | 49.026241 | 49.027190 | 49.027190 | 0.035177 |
| 120 | 0.5 | 49.119351 | 49.120765 | 49.120765 | 0.13284 |
| 240 | 0.18 | 48.994086 | 48.995259 | 48.995259 | 0.046828 |
| 240 | 0.5 | 49.090719 | 49.093803 | 49.093803 | 0.13616 |

## Running the solver

The default remains FP32. Select precision explicitly with the Cartoon runner. Each mode uses its own checkpoint schema and output directory. Use one Vulkan backend per process and let each process exit before starting another.

```powershell
.\.venv-slang\Scripts\python run_vulkan_puncture_mots.py --cartoon --precision fp64 --resolution 120 --steps 500
```

- **fp32** uses 8.09 MB of explicit evolution buffers at N = 120.
- **mixed** uses FP64 input, state, projection and output. It evaluates the spatial operator on a rounded FP32 copy and uses 15.32 MB at N = 120.
- **fp64** uses double throughout the state and spatial operator. The determinant projection uses an FP32 inverse cube root seed followed by two FP64 Newton refinements. Explicit buffers occupy 16.19 MB at N = 120 and 64.74 MB at N = 240.

The following commands regenerate the ladders and their CPU diagnostics. The outer horizon checks require the [original FP32 fits](MODIFIED_CARTOON.md#matched-v2-horizon-study). Re-running these commands replaces same-mode diagnostic outputs.

```powershell
foreach ($mode in 'mixed', 'fp64') {
    .\.venv-slang\Scripts\python run_cartoon_ladder.py --precision $mode --resolutions 120 150 180 210 240
    if ($LASTEXITCODE -ne 0) { throw "Evolution failed" }
    .\.venv-slang\Scripts\python verify_cartoon_precision.py --precision $mode
    if ($LASTEXITCODE -ne 0) { throw "Verification failed" }
}
```

[FP32 data](cartoon-results/cartoon_ladder/constraints.json) · [Mixed data](cartoon-results/cartoon_mixed/constraints64.json) · [FP64 data](cartoon-results/cartoon_fp64/constraints64.json) · [FP64 orders](cartoon-results/cartoon_fp64/orders.json)
