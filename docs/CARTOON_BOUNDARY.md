# Modified Cartoon outer-boundary correction

**At N = 120, the corrected boundary reduced the interior Hamiltonian residual by 53× and the momentum residual by 124×.** The common outer horizon area changed by about one part in 47 million. Both measurements used the same five-cell masks.

## What went wrong

On the time-symmetric initial slice, the bulk evolution gave zero initial rates for the conformal factor W and lapse. The original outgoing boundary formula applied a 1/r falloff directly to both fields. At the outer corner, this produced initial rates of 0.04461 and 0.06309. The mismatch launched a pulse into the grid.

For this initial data, both fields start as ψ⁻². Version 2 applies the outgoing falloff to the inverse square root of each field and transforms the rate back. For a field u, this replaces the tail term u − 1 with 2u(√u − 1). The corrected initial corner rates were 4.35 × 10⁻⁶ and 6.15 × 10⁻⁶.

The solver also estimates the outgoing condition’s residual one cell inside each face. At corners it steps diagonally so the sample comes from an interior cell. It scales the correction by the cube of the inner-to-outer radius ratio. A two-cell extrapolation grew unstable after step 500 and was rejected.

## Controlled comparison at t = 0.5

The main runs used 60 × 120 evolved cells, spacing 0.025, time step 0.001 and 500 steps. The standard observer used an 84 × 84 × 120 Cartesian patch. The puncture and boundary mask radii were both 0.125.

| Boundary treatment | Hamiltonian L2 | Momentum L2 |
|:---|---:|---:|
| Original | 0.442143 | 0.121371 |
| One-cell correction alone | 0.010215 | 0.001960 |
| One-cell correction and transformed falloff, v2 | 0.008345 | 0.000981 |
| Larger box, one-cell correction alone | 0.007836 | 0.000642 |

The larger box used 100 × 200 cells and length 5 at the same spacing and time step. Cropping it to the original domain before reconstruction let us compare the same physical region. Across all 31 fields, the RMS difference from that reference dropped from 0.01625 to 0.000150. This measures sensitivity to the outer boundary within the reduced solver.

## Horizon and grid checks

| Endpoint diagnostic | Original | Corrected |
|:---|---:|---:|
| Common outer area | 49.11935356 | 49.11935251 |
| Mean coordinate radius | 0.44332480 | 0.44332473 |
| Peak absolute Θ on the evolved grid | 0.151673 | 0.008462 |
| Invalid projected geometries | 0 | 0 |
| Outer stability sign check | Passed | Passed |

Both runs observed only the initial and final slices. The [five-resolution study](CARTOON_HORIZONS.md) examines formation time with finer sampling.

## Longer runs and restart compatibility

Isolated v2 stress tests reached t = 1.5 at N = 120 and 180. Peak absolute Θ over the outer four radial rows and lower four axial rows at that time was 0.00715 and 0.02563, respectively. The increase at higher resolution warrants further testing. The [constraint study](CARTOON_CONSTRAINTS.md) also found increasing errors in the evolved interior.

Use one Vulkan backend per process and run the processes serially. Earlier overlapping tests with multiple backends reported device loss. The isolated stress tests synchronized every 25 steps. The v2 checkpoint schema prevents an accidental restart from a v1 checkpoint.

## Evidence

- [Original trajectory](cartoon-results/cartoon_verified/trajectory.json) and [corrected trajectory](cartoon-results/cartoon_boundary_v2/trajectory.json)
- [Corrected campaign summary](cartoon-results/cartoon_boundary_v2/summary.json)
- [One-cell correction experiment](cartoon-results/boundary/residual.txt) and [larger-box comparison](cartoon-results/boundary/wide.txt)
- [N = 120 stress test](cartoon-results/boundary/psilong.txt) and [N = 180 stress test](cartoon-results/boundary/psi180.txt)
- [Implementation and reproduction guide](MODIFIED_CARTOON.md)
