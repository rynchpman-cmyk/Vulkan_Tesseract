# Experimental axisymmetric vacuum evolution

Use `--cartoon --precision fp64` for the head-on puncture convergence study.
The standard runner defaults to 3D and FP32. The experimental solver assumes
axial symmetry and cannot represent orbital motion or symmetry breaking.
See the [precision study](CARTOON_PRECISION.md) for the measured accuracy and limits.

## Study reports

- [Precision comparison and convergence results](CARTOON_PRECISION.md)
- [Horizon formation across five resolutions](CARTOON_HORIZONS.md)
- [Constraint and field errors](CARTOON_CONSTRAINTS.md)
- [Outer-boundary correction](CARTOON_BOUNDARY.md)

Run from the repository root in PowerShell. Wait for each Vulkan process to exit before starting the next. Use one backend per process.

```powershell
.\.venv-slang\Scripts\python -m unittest test_vulkan_cartoon
.\.venv-slang\Scripts\python -m unittest test_cartoon_boundary
.\.venv-slang\Scripts\python -m unittest test_vulkan_mots
.\.venv-slang\Scripts\python test_cartoon_precision.py
.\.venv-slang\Scripts\python run_cartoon_comparison.py
.\.venv-slang\Scripts\python run_vulkan_puncture_mots.py --cartoon --precision fp32 --resolution 120 --steps 500 --observation-cadence 500 --checkpoint-cadence 50 --output-directory runs/cartoon_endpoints
```

Omitting the observation cadence restores the usual 10-step interval.
Choose a fresh output directory for each independent campaign. The original
3D path remains the default. The live observatory is unavailable in this mode.
Saved observer snapshots use Cartesian coordinates. Restart from the reduced
checkpoint and its paired observer JSON with matching campaign settings.

## Domain and numerical choices

The supported case is an even-resolution, cell-centred, nonorbiting
Brillâ€“Lindquist pair on the z axis with radiative boundaries. The driver
maintains the original spacing and timestep. The grid covers positive rho
and the full z range. Reflected samples rotate by pi about z. All 31 Cartesian
fields remain present. The GPU stores 27 physical connection components and
three Z components in a separate pass before each RHS evaluation.

At y=0 the suppressed derivative is J/rho, with the SO(2) generator J
acting on every Cartesian index. The lapse and shift Hessians include
the radial and J-squared terms. The physical metric derivative uses the
product rule on the conformal metric and W. Centered FD4 stencils shift
inward near the outer boundary. At each RK stage, before projection,
the first cell's transverse trace-free tensor components are reconstructed
by quadratic extrapolation of their coefficients in rho squared.
See [Cook et al., section IV and appendices](https://arxiv.org/abs/1603.00362)
for the symmetry method. The CCZ4 specialization and closure need independent
validation.

The observer rotates six-point radial interpolants onto the largest
inscribed even Cartesian square with unchanged spacing. This costs CPU
time and host memory. At N=120 the patch is 84 by 84 by 120. Its boundary
and constraint masks differ from those of the production cube. Projection
audits and the cartoon health fields refer to the actual reduced grid.

## Original v1 measurements on the RTX 3060

At N=120 one state is 892,800 bytes and explicit resident buffers occupy
8,092,800 bytes including the cache. The normal 3D backend uses
1,734,912,000 bytes. These figures exclude Vulkan and host allocations.

The short matched runs compare at t=0.03, with CFL 0.04. The field RMS
uses rho below 0.7, absolute z below 0.85 and distance over 0.35 from
each initial puncture. Both constraint evaluations use the same cropped
Cartesian patch with physical masks of 0.35 and 0.38.

| N | RMS over 31 fields | 3D H L2 | Cartoon H L2 | 3D momentum L2 | Cartoon momentum L2 |
|---|---:|---:|---:|---:|---:|
| 32 | 1.138e-4 | 0.09638 | 0.10531 | 1.941e-3 | 1.115e-4 |
| 48 | 2.014e-5 | 0.009194 | 0.009160 | 7.334e-5 | 6.074e-6 |
| 64 | 6.622e-6 | 0.003217 | 0.003218 | 2.232e-5 | 2.122e-6 |

The [original N=120 endpoint run](cartoon-results/cartoon_verified/trajectory.json) took 69.59 seconds
through summary preparation with two observations and ten checkpoints.
A separate warm 500-step evolution with one final readback took 3.84 seconds.
No matched 3D timing at N=120 was taken. The endpoint common outer surface
had coordinate mean radius 0.443325 and area 49.11935. The sign gate passed.
Two samples cannot establish formation time.

## Boundary correction v2

The original 1/r Sommerfeld tail applied directly to W and lapse injected a
pulse even on the time-symmetric initial slice. At the N=120 outer corner
their initial rates were 0.04461 and 0.06309 while the bulk rates were zero.
For W and the pre-collapsed lapse u, apply the falloff to u^(-1/2).
Dividing the transformed equation by the derivative of u^(-1/2) replaces
u-1 with 2u(sqrt(u)-1). This cancels the stationary monopole analytically.

For each component estimate the residual of the outgoing condition one cell
inside the active face, using the already computed CCZ4 RHS. Scale it by
(r_inner/r_outer)^3 before adding it to the outgoing rate. This power is a
numerical approximation for the near field. At corners step diagonally so
the sample is never another boundary thread's output. Keep the incoming
constraint correction after that operation. The axis is a symmetry surface.
The v2 corner rates were 4.35e-6 and 6.15e-6. A two-sample extrapolation
was rejected because it grew unstable past the endpoint.

The [v2 endpoint summary](cartoon-results/cartoon_boundary_v2/summary.json) records the campaign settings. Reproduce with the
command above using a fresh output directory. The v2 checkpoint schema
prevents mixing solver versions. Existing v1 files remain intact.

| N=120 at t=0.5, default five-cell masks | H interior L2 | Momentum interior L2 |
|---|---:|---:|
| Original | 0.442143 | 0.121371 |
| Interior correction alone | 0.010215 | 0.001960 |
| Interior correction and transformed falloff | 0.008345 | 0.000981 |
| Wider-box check | 0.007836 | 0.000642 |

The wider check used the one-cell correction alone on 100 by 200 cells
with box length 5, matching dx=0.025 and dt=0.001. Crop to the original
60 by 120 cells before Cartesian reconstruction and mask evaluation.
Across the entire raw crop the 31-field RMS difference from that check
was 0.01625 for v1 and 0.000150 for v2. This is a domain sensitivity test
within the reduced solver. It cannot establish agreement with full 3D.

For longer stress runs use one process per resolution and synchronize the
device every 25 steps. An earlier multi-resolution stress process reported
Vulkan device loss. Isolated v2 runs with CFL 0.04 reached t=1.5 at N=120
and N=180. The maximum absolute Theta sampled in the outer four radial
rows and lower four axial rows at that time was 0.00715 and 0.02563,
respectively. This growth with resolution merits investigation before
longer campaigns. Retain experimental status pending late-time convergence
and matched 3D horizon and constraint comparisons.

## Matched v2 horizon study

Run from the repository root. The first command waits for each Vulkan
worker to exit before launching another. All later commands use CPU
diagnostics on the saved arrays. Use the same resolutions throughout.

```powershell
.\.venv-slang\Scripts\python run_cartoon_ladder.py --resolutions 120 150 180 210 240
$env:OPENBLAS_NUM_THREADS = "1"
.\.venv-slang\Scripts\python measure_cartoon_ladder.py 120 150 180 210 240
.\.venv-slang\Scripts\python check_cartoon_pair.py 120 150 180 210 240
.\.venv-slang\Scripts\python check_cartoon_angles.py 180 210 240
.\.venv-slang\Scripts\python check_cartoon_constraints.py
.\.venv-slang\Scripts\python check_cartoon_fields.py
.\.venv-slang\Scripts\python report_cartoon_ladder.py
```

Open runs/cartoon_ladder/report.html for the plots and
runs/cartoon_ladder/measurements.json for the combined data. In surface
records, qualified indicates a resolved positive outer mode. For the
inner branch check the negative eigenvalue and cells per radius directly.
Use only successful roots with valid stability for physical comparisons.
The raw arrays are diagnostic snapshots, unsuitable for restarting.

At t=0.5 the N=120 raw array matched the earlier v2 checkpoint exactly.
The three finest grids resolved both signs by t=0.152. Successive RMS
differences in outer area decreased over nine shared times from 0.18 to
0.50. The original FP32 run did not show convergence in the evolved constraints
or combined field differences. The [precision follow-up](CARTOON_PRECISION.md)
reports the results with double precision.

## Immersed boundary experiments

The experimental ghost-cell immersed boundary method (GCIBM) uses the FP64
Cartoon backend through separate drivers. The standard puncture runner keeps
its existing defaults. A rolling predictor supplies the ghost fields at each
Runge-Kutta stage. It needs regularized interior data and roughly doubles
the stepping cost in the measured merger runs.

Run these checks from the source checkout. They use the included measurements
and do not open a Vulkan device.

```powershell
$py = '.\.venv-slang\Scripts\python.exe'
& $py -m unittest discover -p 'test_gcib*.py'
& $py check_gcib_refresh.py
& $py check_gcib_phase2.py
```

For a live translation and one head-on collision, run sequentially on an
FP64-capable Vulkan device. Choose a fresh output directory for each campaign.
The translation writes runs/gcib2/move96.json. The merger writes a compact
JSON summary under the specified folder. Repeating the same paths overwrites
those results.

```powershell
& $py gcib_dynamic.py 96
& $py gcib_merger.py 144 --folder runs/gcib2_live
```

Read the studies in order to follow the boundary changes and failed controls.

1. [Phase 1 static validation](GCIBM_PHASE1.md)
2. [Incoming shift characteristics](GCIBM_GAUGE.md)
3. [Angular reconstruction](GCIBM_MODES.md)
4. [Independent interior predictor](GCIBM_DRIVER.md)
5. [Refreshing the predictor and matching stages](GCIBM_REFRESH.md)
6. [Phase 2 moving cuts and merger](GCIBM_PHASE2.md)
