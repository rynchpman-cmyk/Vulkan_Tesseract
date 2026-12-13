# GCIBM Phase 2 | Moving cuts and a head-on merger

**All three grids transitioned from two excision masks to one and reached t = 0.50.** The masked solver and its uncut control tracked the same common outer marginally outer trapped surface (MOTS) to the numerical precision shown below. This is an experimental validation for a reflection-symmetric vacuum binary. The predictor still needs regularized interior fields.

[Measurements](GCIBM_PHASE2.json) / [Validation script](../check_gcib_phase2.py) / [Static predictor](GCIBM_REFRESH.md)

![N = 144 measured horizons and actual mirrored grid masks](GCIBM_PHASE2.svg)

## Moving mask and exposed cells

A prescribed single sphere of radius 0.30 moved along z by 0.065 sin(2 pi t / 0.48) around a stationary mass-one puncture at N = 96. The grid stayed fixed. Over 384 steps the mask and shell changed 188 times. The cycle exposed 86 cells and covered 86, counting repeated crossings. At eight observations the maximum discrepancy between the predictor and masked solution on retained cells was 0. The largest exterior RMS difference from the uncut control in 0.56 < r < 1 was 1.91e-13.

The driver chooses the upcoming step's mask before its first RHS evaluation and freezes that discrete mask through all three RK stages. On changes it restores all newly exposed cells and the full interior stencil shell (4.01h) from the predictor before evaluating derivatives. The shell is also copied before each algebraic projection. Coefficients are refreshed on reclassification or every 16 steps. The auxiliary and masked states share scratch storage. The equality check tests handoff. The independent uncut comparison tests accuracy.

## Horizon-triggered topology change

Equal-mass Brill-Lindquist data, total bare mass one, separation 0.78, length 3, h = 3/N, FP64 Cartoon FD4, SSP-RK3 with CFL 0.04. The driver starts with radius 0.12 balls at z = +/-0.39. It solves for the upper individual surface at t = 0 and 0.12, inferring the other by symmetry. At 0.12 both radii become 62% of the upper surface's minimum radius. The individual surfaces span fewer than 16 cells per mean radius. Their geometric clearance is exploratory. Their stability signs are not treated as qualified.

The common solve at 0.12 reached the iteration limit. The next check at 0.18 met the outer-branch criteria on each grid. This schedule brackets a change in solver detection only. See the [finer-cadence horizon study](CARTOON_HORIZONS.md) for formation estimates. The trigger uses a degree-16 axisymmetric fit, expansion tolerance 1e-7, at least 16 cells per mean radius, principal real eigenvalue >= 0.005 and imaginary magnitude <= 0.005. The uncut run never supplies the trigger.

For a joined mask, define clearance as the minimum distance from the sampled surface to the axis segment connecting the punctures, using 2,049 polar angles. Require clearance >= 0.16. The capsule radius is the smaller of 54% of clearance and 0.17. Updates take effect on the next step. The outer MOTS is rechecked at 0.34 and 0.50. The final proposed radius is logged only. Mask positions are fixed between updates.

| N | Individual-cells | Common-cells | Eigenvalue | Clearance | Radius | Before | After | Exposed |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 144 | 9.18727 | 18.3741 | 0.0473218 | 0.26138 | 0.141145 | 88 | 336 | 14 |
| 162 | 10.3529 | 20.6734 | 0.0459487 | 0.261496 | 0.141208 | 112 | 428 | 16 |
| 180 | 11.5022 | 23.0198 | 0.0436958 | 0.261752 | 0.141346 | 138 | 488 | 24 |

Before and after are folded interior cell counts at the transition. Positive characteristic speeds remain present. The frozen normal estimates in the JSON include the translation velocity in the single-hole case. Binary speeds describe the fixed mask between updates. No continuous surface speed is assigned at the topology jump. This method supplies interior information and cannot be interpreted as pure outflow.

## Common horizon area

| N | t=0.18 | t=0.34 | t=0.50 | Max-abs-control-difference |
| ---: | ---: | ---: | ---: | ---: |
| 144 | 49.01389084 | 49.05689205 | 49.10710894 | 9.45022e-12 |
| 162 | 49.00704685 | 49.05921013 | 49.09842615 | 1.32658e-11 |
| 180 | 49.00286410 | 49.04740138 | 49.09578534 | 2.38742e-12 |

Adjacent-grid RMS differences across these times are 0.0065219 (144 to 162) and 0.0073918 (162 to 180). Endpoint spread is 0.02306%. The area does not vary monotonically at every sampled time. Agreement with the control does not establish a formal area convergence order.

## Exterior and constraints

For the binary, exterior RMS compares all 31 fields on folded cells in 0.72 < r < 1. Edge is the peak component difference within 2h outside the current cut. H and M use the Cartesian FD4 observer on the two central y planes of the same radial shell, with absolute x weights. Percentages give differences relative to same-grid controls. The shell stays away from the transition. The separate edge diagnostic probes the immediate boundary.

| N | t | Exterior | Edge | H | M | Delta-H(%) | Delta-M(%) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 144 | 0.18 | 8.12895e-14 | 1.26921e-09 | 9.07562e-05 | 1.75774e-07 | 1.05328e-08 | 6.78904e-08 |
| 162 | 0.18 | 4.6088e-14 | 1.09112e-09 | 5.42402e-05 | 1.05873e-07 | 2.47984e-09 | -2.94457e-08 |
| 180 | 0.18 | 3.89519e-14 | 7.94518e-10 | 3.61741e-05 | 6.97325e-08 | -1.67401e-08 | 3.3909e-07 |
| 144 | 0.5 | 9.95224e-12 | 8.56626e-10 | 9.00014e-05 | 4.83083e-07 | 6.57818e-08 | 7.3539e-07 |
| 162 | 0.5 | 6.52951e-12 | 5.95873e-10 | 5.38012e-05 | 2.90908e-07 | -6.80634e-08 | 2.10873e-07 |
| 180 | 0.5 | 5.11186e-12 | 4.27259e-10 | 3.58809e-05 | 1.91759e-07 | 1.3832e-09 | -1.0155e-06 |

Empirical slopes from fitting log RMS against log h over three grids follow. Mask membership and physical refresh interval also change with resolution.

| t | H-control | H-dynamic | M-control | M-dynamic |
| ---: | ---: | ---: | ---: | ---: |
| 0.18 | 4.12702 | 4.12702 | 4.14637 | 4.14637 |
| 0.5 | 4.12604 | 4.12604 | 4.14385 | 4.14385 |

## Cost

| N | Steps | Control-s | Dynamic-s | Ratio | Refreshes |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 144 | 600 | 15.2354 | 31.2343 | 2.05011 | 40 |
| 162 | 675 | 26.1028 | 49.7235 | 1.90491 | 46 |
| 180 | 750 | 34.5566 | 63.6354 | 1.84148 | 50 |

Times are one measurement of the stepping loops in seconds including mask updates and scheduled waits. They exclude device setup, snapshot readback, horizon solves and constraint diagnostics. These kernels still dispatch across the dense grid. Paired evolution includes both the rolling predictor and the masked replica. This tests a boundary algorithm and provides no speed advantage over uncut Cartoon.

## Limits

This is a head-on vacuum puncture experiment. The code changes numerical masks, not spacetime topology. The common trigger tracks the outer branch only. The two initial masks share the same field evolution and use reflection symmetry. There is no independent qualification of two fully resolved individual horizons, no continuous tracking between observation times and no long ringdown test. The observer reconstructs a Cartesian patch from the masked state including its ghost data. Same-grid agreement is a regression check against the existing method. It does not independently validate the continuum solution.

## Reproduction

Use one Vulkan backend per process and run the commands sequentially in the experimental checkout. The campaign stores scalar tables and surface coefficients only. Reference states stay in memory. The checker uses the recorded data if no runs folder is supplied. Its numerical thresholds are regression checks for this campaign.

```powershell
$py = '.\.venv-slang\Scripts\python.exe'
& $py gcib_dynamic.py 96
if ($LASTEXITCODE) { throw "Translation failed" }
foreach ($n in 144,162,180) {
    & $py gcib_merger.py $n --folder runs/gcib2_live
    if ($LASTEXITCODE) { throw "Merger failed at $n" }
}
& $py check_gcib_phase2.py --runs runs --output runs/phase2_checked.json
& $py -m unittest discover -p 'test_gcib*.py'
```
