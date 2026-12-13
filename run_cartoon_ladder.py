"""Generate time-aligned vacuum snapshots. Each resolution gets a fresh process."""
from pathlib import Path
import argparse
import subprocess
import sys

ROOT = Path("runs/cartoon_ladder")


def evolve(n, precision="fp32"):
    import numpy as np
    from tesseract_nr.vulkan_ccz4_vacuum import VulkanCCZ4VacuumEvolutionBackend
    from tesseract_nr.vulkan_mots import brill_lindquist_puncture_ccz4

    if n < 30 or n % 30:
        raise ValueError("use multiples of 30 for common t=0.004 intervals")
    b = VulkanCCZ4VacuumEvolutionBackend(
        (n//2, n), lengths=(1.5, 3.), origins=(0., -1.5), cartoon=True, precision=precision,
    )
    state = b.initialize(brill_lindquist_puncture_ccz4(b, dtype=b.state_dtype))
    folder = (ROOT if precision == "fp32" else Path(f"runs/cartoon_{precision}")) / str(n)
    folder.mkdir(parents=True, exist_ok=True)
    for frame in range(126):
        if frame:
            for _ in range(n//30):
                b.step(state, .12/n)
        snap = b.snapshot(state)
        x = snap.ccz4_state
        if (not np.isfinite(x).all() or np.any(x[:, [18, 24]] <= 0)
                or np.any(snap.projection_audit[:, 2] < .5)):
            raise FloatingPointError((n, frame))
        np.save(folder / f"{frame:03d}.npy", x)
    print(f"N={n} steps={state.steps} time={state.time:.9f}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", type=int)
    parser.add_argument("--resolutions", nargs="+", type=int, default=[120, 150, 180, 210, 240])
    parser.add_argument("--precision", choices=("fp32", "mixed", "fp64"), default="fp32")
    args = parser.parse_args()
    if args.worker:
        evolve(args.worker, args.precision)
    else:
        for n in args.resolutions:
            command = [sys.executable, __file__, "--worker", str(n)]
            command.extend(["--precision", args.precision])
            subprocess.run(command, check=True)
