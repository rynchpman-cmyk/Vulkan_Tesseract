"""Run the production head-on puncture/MOTS campaign on resident Vulkan CCZ4."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any
from time import perf_counter

import numpy as np

from tesseract_nr.vulkan_ccz4_vacuum import (
    VulkanCCZ4VacuumEvolutionBackend,
    VulkanCCZ4VacuumEvolutionSnapshot,
)
from tesseract_nr.vulkan_mots import (
    VulkanCCZ4Layout,
    VulkanPunctureMOTSObserver,
    VulkanPunctureMOTSParameters,
    brill_lindquist_puncture_ccz4,
)


def atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(path.suffix + ".pending")
    pending.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    pending.replace(path)


def save_snapshot(
    path: Path, snapshot: VulkanCCZ4VacuumEvolutionSnapshot
) -> None:
    """Save an observation readback without performing a second transfer."""

    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        schema=np.array("vulkan-tesseract.ccz4-observer-snapshot.v1"),
        shape=np.asarray(snapshot.shape, dtype=np.int64),
        lengths=np.asarray(snapshot.lengths, dtype=np.float64),
        origins=np.asarray(snapshot.origins, dtype=np.float64),
        derivative_order=np.array(
            snapshot.derivative_order, dtype=np.int64
        ),
        ccz4_state=snapshot.ccz4_state,
        time=np.array(snapshot.time),
        steps=np.array(snapshot.steps, dtype=np.int64),
    )


def save_cartoon_frame(path: Path, snapshot: Any) -> None:
    """Raw (rho, z) Cartoon state for ForgePlotLib, before Cartesian reconstruction."""

    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        schema=np.array("vulkan-tesseract.cartoon-rz-frame.v1"),
        shape=np.asarray(snapshot.shape, dtype=np.int64),
        lengths=np.asarray(snapshot.lengths, dtype=np.float64),
        origins=np.asarray(snapshot.origins, dtype=np.float64),
        derivative_order=np.array(snapshot.derivative_order, dtype=np.int64),
        ccz4_state=snapshot.ccz4_state,
        time=np.array(snapshot.time),
        steps=np.array(snapshot.steps, dtype=np.int64),
    )


def classified_names(record: dict[str, object]) -> list[str]:
    classified = record["common_classified"]
    assert isinstance(classified, dict)
    return [
        name
        for name in ("common_outer", "common_inner")
        if classified.get(name) is not None
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cartoon", action="store_true",
                        help="experimental folded axisymmetric FD4 vacuum evolution")
    parser.add_argument("--precision", choices=("fp32", "mixed", "fp64"), default="fp32",
                        help="Cartoon precision. Mixed keeps the spatial operator in FP32.")
    parser.add_argument("--resolution", type=int, default=120)
    parser.add_argument("--box-length", type=float, default=3.0)
    parser.add_argument("--separation", type=float, default=0.78)
    parser.add_argument("--total-bare-mass", type=float, default=1.0)
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--cfl", type=float, default=0.04)
    parser.add_argument("--observation-cadence", type=int, default=10)
    parser.add_argument("--checkpoint-cadence", type=int, default=50)
    parser.add_argument("--maximum-degree", type=int, default=16)
    parser.add_argument("--individual-maximum-degree", type=int, default=8)
    parser.add_argument("--maximum-iterations", type=int, default=60)
    parser.add_argument("--expansion-tolerance", type=float, default=5.0e-4)
    parser.add_argument("--branch-split-log-radius", type=float, default=0.2)
    parser.add_argument("--mask-cells", type=float, default=5.0)
    parser.add_argument("--boundary-mask-cells", type=float, default=5.0)
    parser.add_argument("--skip-individual", action="store_true")
    parser.add_argument("--skip-constraints", action="store_true")
    parser.add_argument("--save-snapshots", action="store_true")
    parser.add_argument("--frame-cadence", type=int, default=0,
                        help="Cartoon only: save raw (rho, z) frames to frames/ every N steps (0 = off)")
    parser.add_argument("--frame-window", type=float, nargs=2, metavar=("T0", "T1"),
                        help="with --frame-cadence: save frames only for T0 <= t <= T1")
    parser.add_argument(
        "--observatory",
        action="store_true",
        help="stream compact GPU-derived fields into a live .tessviz scene",
    )
    parser.add_argument("--visualization-cadence", type=int, default=10)
    parser.add_argument("--visualization-maximum-axis", type=int, default=64)
    parser.add_argument("--restart-from", type=Path)
    parser.add_argument(
        "--observer-restart",
        type=Path,
        help="observer JSON; defaults to final_observer.json beside restart",
    )
    parser.add_argument(
        "--output-directory",
        type=Path,
        default=None,
    )
    parser.add_argument(
        "--plan-only",
        action="store_true",
        help="validate and write the production contract without allocating Vulkan",
    )
    args = parser.parse_args()
    start_time = perf_counter()
    if args.precision != "fp32" and not args.cartoon:
        parser.error("non-default precision requires --cartoon")

    if args.resolution < 16 or args.box_length <= 0.0:
        parser.error("resolution and box length must be positive")
    if args.separation <= 0.0 or args.total_bare_mass <= 0.0:
        parser.error("separation and total bare mass must be positive")
    if args.steps < 0 or args.cfl <= 0.0:
        parser.error("steps and CFL are invalid")
    if args.observation_cadence < 1 or args.checkpoint_cadence < 1:
        parser.error("cadences must be positive")
    if args.visualization_cadence < 1:
        parser.error("visualization cadence must be positive")
    if args.visualization_maximum_axis < 8:
        parser.error("visualization maximum axis must be at least eight")

    layout = VulkanCCZ4Layout(
        (args.resolution,) * 3,
        (args.box_length,) * 3,
        derivative_order=4,
    )
    if args.cartoon:
        from tesseract_nr.cartoon import observer_layout, reconstruct

        if args.resolution % 2 or args.observatory:
            parser.error("Cartoon requires even resolution and no live observatory")
        layout = observer_layout(args.resolution, args.box_length)
    observer_parameters = VulkanPunctureMOTSParameters(
        separation=args.separation,
        maximum_degree=args.maximum_degree,
        individual_maximum_degree=args.individual_maximum_degree,
        expansion_tolerance=args.expansion_tolerance,
        maximum_iterations=args.maximum_iterations,
        branch_split_log_radius=args.branch_split_log_radius,
        track_individual=not args.skip_individual,
        mask_cells=args.mask_cells,
        boundary_mask_cells=args.boundary_mask_cells,
        compute_constraints=not args.skip_constraints,
    )
    dt = args.cfl * min(layout.spacing)
    layout_report = layout.diagnostics()
    resident_bytes = VulkanCCZ4VacuumEvolutionBackend.storage_bytes(
        args.resolution**2 // 2 if args.cartoon else layout.points,
        args.cartoon, args.precision,
    )
    configuration = {
        "schema": "vulkan-tesseract.puncture-mots-campaign.v1",
        "layout": layout_report,
        "separation": args.separation,
        "total_bare_mass": args.total_bare_mass,
        "steps": args.steps,
        "dt": dt,
        "cfl": args.cfl,
        "observation_cadence": args.observation_cadence,
        "checkpoint_cadence": args.checkpoint_cadence,
        "maximum_degree": args.maximum_degree,
        "individual_maximum_degree": args.individual_maximum_degree,
        "maximum_iterations": args.maximum_iterations,
        "expansion_tolerance": args.expansion_tolerance,
        "branch_split_log_radius": args.branch_split_log_radius,
        "track_individual": not args.skip_individual,
        "compute_constraints": not args.skip_constraints,
        "boundary_mode": "radiative_outflow",
        "slicing": "1+log",
        "precollapsed_lapse": "alpha=W=psi^-2",
        "resident_storage_bytes": resident_bytes,
        "resident_storage_gib": resident_bytes / 1024**3,
        "evolution_readback_policy": (
            "none between explicit observation/checkpoint requests"
        ),
    }
    if args.cartoon:
        configuration.update(
            evolution="experimental-modified-cartoon",
            boundary_closure="cartoon-sommerfeld-psi-residual-v2",
            evolution_shape=[args.resolution // 2, 1, args.resolution],
            evolution_lengths=[args.box_length / 2, 1.0, args.box_length],
            layout_role="inscribed Cartesian observer patch",
        )
    if args.precision != "fp32":
        configuration["precision"] = args.precision
        layout_report["packed_snapshot_bytes"] = layout.points * 31 * 8
    prefix = "cartoon" if args.precision == "fp32" else f"cartoon_{args.precision}"
    output = args.output_directory or Path(
        f"runs/{prefix}_n{args.resolution}" if args.cartoon
        else "runs/vulkan_ccz4_puncture_mots_n120"
    )
    output.mkdir(parents=True, exist_ok=True)
    atomic_json(output / "configuration.json", configuration)
    if args.plan_only:
        print(
            f"N={args.resolution} L={args.box_length:g} "
            f"dx={layout.spacing[0]:.8f} "
            f"reference_cells/r="
            f"{layout_report['reference_cells_per_radius']:.3f}"
        )
        print(
            "reference 16-cell gate="
            f"{layout_report['reference_resolution_gate_passed']}"
        )
        print(f"resident buffers={resident_bytes / 1024**3:.3f} GiB")
        print(f"wrote {output / 'configuration.json'}")
        return

    backend = VulkanCCZ4VacuumEvolutionBackend(
        (args.resolution // 2, args.resolution) if args.cartoon else layout.shape,
        lengths=(args.box_length / 2, args.box_length) if args.cartoon else layout.lengths,
        origins=(0.0, -args.box_length / 2) if args.cartoon else layout.origins,
        cartoon=args.cartoon,
        precision=args.precision,
        boundary_mode="radiative_outflow",
        slicing="1+log",
        evolve_shift=True,
        derivative_order=layout.derivative_order,
    )
    observer = VulkanPunctureMOTSObserver(layout, observer_parameters)
    trajectory_path = output / "trajectory.json"
    records: list[dict[str, object]] = []

    if args.restart_from is None:
        packed = brill_lindquist_puncture_ccz4(
            backend if args.cartoon else layout,
            dtype=backend.state_dtype,
            separation=args.separation,
            total_bare_mass=args.total_bare_mass,
        )
        state = backend.initialize(packed)
        starting_step = 0
    else:
        state = backend.load_checkpoint(args.restart_from)
        starting_step = state.steps
        observer_restart = args.observer_restart or (
            args.restart_from.parent / "final_observer.json"
        )
        payload = json.loads(observer_restart.read_text(encoding="utf-8"))
        if int(payload.get("step", -1)) != starting_step:
            raise ValueError(
                "evolution and observer restart steps do not match"
            )
        if payload.get("configuration") != configuration:
            raise ValueError("restart campaign configuration does not match")
        observer_payload = payload.get("observer")
        if not isinstance(observer_payload, dict):
            raise ValueError("restart is missing observer continuation")
        observer.restore(observer_payload)
        if trajectory_path.exists():
            records = json.loads(
                trajectory_path.read_text(encoding="utf-8")
            )

    observation_ring = None
    scene_writer = None
    scene_sink = None
    if args.observatory:
        from tesseract_nr.scene import LiveSceneWriter
        from tesseract_nr.vulkan_observatory import (
            AsyncLiveSceneSink,
            VulkanCCZ4ObservationRing,
        )

        observation_ring = VulkanCCZ4ObservationRing(
            backend, maximum_axis=args.visualization_maximum_axis
        )
        scene_writer = LiveSceneWriter(
            output / "observatory" / "live.tessviz",
            shape=observation_ring.shape,
            lengths=observation_ring.lengths,
            origins=observation_ring.origins,
            derivative_order=observation_ring.derivative_order,
        )
        scene_sink = AsyncLiveSceneSink(scene_writer)

    def pump_observatory(*, capture: bool = False) -> None:
        if observation_ring is None or scene_sink is None:
            return
        frame = observation_ring.poll()
        if frame is not None:
            scene_sink.submit(frame)
        scene_sink.poll()
        if capture:
            observation_ring.capture(state)

    def observe() -> None:
        snapshot = backend.snapshot(state)
        if args.cartoon:
            raw = snapshot.ccz4_state
            if (not np.isfinite(raw).all() or np.any(raw[:, [18, 24]] <= 0)
                    or np.any(snapshot.projection_audit[:, 2] < 0.5)):
                raise FloatingPointError(f"invalid Cartoon state at step {state.steps}")
            snapshot = reconstruct(
                snapshot, layout, dtype=backend.state_dtype
            )
        record = observer.observe_snapshot(snapshot)
        record["vulkan"] = {
            "maximum_determinant_residual": float(
                np.max(snapshot.projection_audit[:, 0])
            ),
            "maximum_trace_a_residual": float(
                np.max(snapshot.projection_audit[:, 1])
            ),
            "invalid_projected_geometries": int(
                np.count_nonzero(snapshot.projection_audit[:, 2] < 0.5)
            ),
            "host_reads": state.host_reads,
            "resident_steps": state.steps,
        }
        if args.cartoon:
            record["cartoon"] = {
                "min_lapse": float(np.min(raw[:, 24])),
                "max_abs_A": float(np.max(np.abs(raw[:, 9:18]))),
                "max_abs_theta": float(np.max(np.abs(raw[:, 20]))),
            }
        records.append(record)
        atomic_json(trajectory_path, records)
        if args.save_snapshots:
            save_snapshot(
                output / "snapshots" / f"step_{state.steps:07d}.npz",
                snapshot,
            )
        found = classified_names(record)
        constraints = record["constraints"]
        hamiltonian = (
            "disabled"
            if constraints is None
            else f"{constraints['hamiltonian_l2_interior']:.3e}"
        )
        health = record["health"]
        print(
            f"step={state.steps} t={state.time:.8f} "
            f"puncture_d={record['coordinate_separation']:.8f} "
            f"common={found or '-'} Hint={hamiltonian} "
            f"alpha_min={health['minimum_lapse']:.3e}"
        )
        classified = record["common_classified"]
        for name in found:
            value = classified[name]
            stability = value["normal_stability"]
            qualification = value["cartesian_qualification"]
            print(
                f"  {name}: r={value['coordinate_radius_mean']:.6f} "
                f"lambda0={stability['principal_eigenvalue_real']:.6e} "
                f"cells/r={qualification['cells_per_mean_radius']:.2f} "
                "sign_gate="
                f"{qualification['principal_mode_sign_gate_passed']}"
            )
        if (
            not health["finite"]
            or health["minimum_lapse"] <= 0.0
            or health["minimum_conformal_factor"] <= 0.0
            or health["minimum_conformal_metric_eigenvalue"] <= 0.0
        ):
            raise FloatingPointError(
                f"CCZ4 health gate failed at step {state.steps}: {health}"
            )

    def checkpoint() -> None:
        backend.save_checkpoint(state, output / "final_checkpoint.npz")
        atomic_json(
            output / "final_observer.json",
            {
                "format": (
                    "vulkan-tesseract.puncture-mots-restart-pair.v1"
                ),
                "step": state.steps,
                "time": state.time,
                "configuration": configuration,
                "observer": observer.checkpoint(),
            },
        )

    def save_frame() -> None:
        if args.cartoon and args.frame_cadence > 0:
            save_cartoon_frame(output / "frames" / f"step_{state.steps:07d}.npz", backend.snapshot(state))

    if not records or int(records[-1]["step"]) < starting_step:
        observe()
    if args.frame_window is None or args.frame_window[0] <= state.time:
        save_frame()
    pump_observatory(capture=True)
    for step in range(starting_step + 1, args.steps + 1):
        backend.step(state, dt)
        if args.frame_cadence > 0 and (step % args.frame_cadence == 0 or step == args.steps) and (
                args.frame_window is None
                or args.frame_window[0] - 0.5 * dt <= state.time <= args.frame_window[1] + 0.5 * dt):
            save_frame()
        pump_observatory(
            capture=(
                step % args.visualization_cadence == 0
                or step == args.steps
            )
        )
        if step % args.observation_cadence == 0 or step == args.steps:
            observe()
        if step % args.checkpoint_cadence == 0 or step == args.steps:
            checkpoint()

    if observation_ring is not None and scene_sink is not None:
        final_frame = observation_ring.wait()
        if final_frame is not None:
            scene_sink.wait()
            scene_sink.submit(final_frame)
        scene_sink.close()
        observation_ring.close()
        assert scene_writer is not None
        scene_writer.sync_trajectory(trajectory_path)

    summary = {
        "format": "vulkan-tesseract.puncture-mots-summary.v1",
        "configuration": configuration,
        "completed_steps": state.steps,
        "final_time": state.time,
        "records": len(records),
        "host_reads": state.host_reads,
        "visualization": {
            "enabled": args.observatory,
            "cadence": args.visualization_cadence,
            "maximum_axis": args.visualization_maximum_axis,
            "derived_restart_capable": False,
        },
        "observatory_frames": (
            0 if scene_sink is None else scene_sink.written
        ),
        "observatory_dropped": (
            0
            if observation_ring is None or scene_sink is None
            else observation_ring.dropped + scene_sink.dropped
        ),
        "qualified_sign_observations": sum(
            int(
                value is not None
                and value["cartesian_qualification"][
                    "principal_mode_sign_gate_passed"
                ]
            )
            for record in records
            for value in (
                record["common_classified"].get("common_outer"),
                record["common_classified"].get("common_inner"),
            )
        ),
    }
    if args.cartoon:
        summary["elapsed_seconds"] = perf_counter() - start_time
    atomic_json(output / "summary.json", summary)
    print(f"wrote {output}")


if __name__ == "__main__":
    main()
