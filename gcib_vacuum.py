"""Single-process, single-resolution Vulkan FP64 static-cut experiment."""
import argparse
import json
from pathlib import Path
import numpy as np
from gcib_static import Sphere
from tesseract_nr.vulkan_ccz4_vacuum import VulkanCCZ4VacuumEvolutionBackend
from tesseract_nr.cartoon import reconstruct
from tesseract_nr.vulkan_mots import VulkanCCZ4Layout, VulkanPunctureMOTSObserver, unpack_ccz4_state


class Trial(VulkanCCZ4VacuumEvolutionBackend):
    enabled = False

    def __init__(self, s, frozen=False):
        super().__init__((s.n//2, s.n), lengths=(1.5, 3.), origins=(0., -1.5),
                         cartoon=True, precision="fp64", evolve_shift=not frozen)
        self.gc = self.spy.Module.load_from_file(self.device, str(Path(__file__).with_name("gcib_static.slang")))
        self.shell = self.spy.grid(shape=(len(s.ghost),))
        self.core = self.spy.grid(shape=(int(s.inside.sum()),))
        self.cells = self.upload(np.column_stack((s.ghost, s.donor)).astype(np.int32))
        self.background = self.upload(np.zeros_like(s.r))
        self.weights = self.upload(s.weights)
        self.inactive = self.upload(np.flatnonzero(s.inside).astype(np.int32))

    def upload(self, u):
        return self.spy.Tensor.from_numpy(self.device, np.ascontiguousarray(u))

    def fill(self, field):
        self.gc.fillShell(row=self.shell, cells=self.cells, weights=self.weights, background=self.background, field=field)

    def _project(self, source, target):
        if self.enabled:
            self.fill(source)
        super()._project(source, target)

    def _evaluate_rhs(self, state):
        super()._evaluate_rhs(state)
        if self.enabled:
            self.gc.maskRate(row=self.core, inactive=self.inactive, rate=self._rhs)


def probe(b, s):
    x, z = s.x, s.z
    f = np.exp(-4*s.r**2)
    u = np.zeros((len(x), 31))
    u[:, 24] = f
    u[:, 0] = x*x*f
    u[:, 2] = u[:, 6] = x*z*f
    u[:, 8] = z*z*f
    exact = np.column_stack((-8*x*f, (64*z*z-8)*f, z*x*(64*x*x-24)*f, x*f))
    g = s.ghost
    expected = u[g].copy()
    u[s.inside] = np.nan
    field = b.upload(u)
    b.fill(field)
    s.fill(u)
    delta = field.to_numpy()[g]-u[g]
    np.testing.assert_allclose(delta, 0, atol=1e-11)
    out = b.upload(np.zeros_like(exact))
    b.gc.gcProbe(point=b.grid, nx=s.n//2, nz=s.n, ih=1/s.h, state=field, result=out)
    band = (~s.inside) & (s.r < s.radius+4*s.h)
    err = out.to_numpy()[band]-exact[band]
    assert np.isfinite(err).all()
    return dict(ghost_max=float(abs(u[g]-expected).max()), rms=np.sqrt((err**2).mean(0)).tolist(),
                peak=abs(err).max(0).tolist(), ghosts=len(g))


def constraints(s, snap):
    shape = (2*int(1.2/s.h), 10, s.n)
    layout = VulkanCCZ4Layout(shape, tuple(k*s.h for k in shape))
    obs = VulkanPunctureMOTSObserver(layout)
    u = unpack_ccz4_state(reconstruct(snap, layout).ccz4_state, layout, time=snap.time)
    H, M = obs.ccz4.constraints(u)
    x, y, z = obs.grid.coordinates()
    r = np.sqrt(x*x+y*y+z*z)
    keep = (r > .56) & (r < 1.) & (abs(y) < s.h)
    def rms(a):
        return float(np.sqrt(np.average(a[keep], weights=abs(x[keep]))))
    return dict(H=rms(H**2), M=rms((M**2).sum(0)))


def run(n, folder, mode="2", frozen=False):
    s = Sphere(n)
    b = Trial(s, frozen)
    result = dict(n=n, probe=probe(b, s))
    print(result, flush=True)
    if folder is None or mode == 'probe':
        if folder is not None:
            (folder/f'probe{n}.json').write_text(json.dumps(result, indent=2, allow_nan=False))
        return
    u = np.zeros((b.points, 31))
    u[:, [0, 4, 8]] = 1
    u[:, 18] = u[:, 24] = (1+.5/s.r)**-2
    degree = int(mode)
    suffix = '_fixed' if frozen else ''
    if frozen:
        result['fixed_shift'] = True
    result['degree'] = degree
    if degree != 5:
        b.background = b.upload(u[:,18].copy())
        weights = np.zeros_like(s.weights)
        weights[:, :6] = np.vander(-np.ceil(s.cut), degree+1, increasing=True) @ np.linalg.pinv(
            np.vander(np.arange(6), degree+1, increasing=True))
        b.weights = b.upload(weights)
    ref = {}
    exterior = (s.r > .56) & (s.r < 1.)
    band = (s.r >= s.radius) & (s.r < s.radius+2*s.h)
    for mode in ('baseline', 'cut'):
        b.enabled = mode == 'cut'
        if b.enabled:
            u[s.inside, 18] = u[s.inside, 24] = .05
        state = b.initialize(u)
        result[mode] = rows = []
        for step in range(4*n+1):
            if step:
                b.step(state, .04*s.h)
            if step % 16 == 0:
                b.device.wait()
            if step not in (0, n//2, n, 2*n, 4*n):
                continue
            snap = b.snapshot(state)
            a = snap.ccz4_state
            row = dict(t=step*.04*s.h)
            rows.append(row)
            if not np.isfinite(a).all() or abs(a[~s.inside]).max()>100:
                row['stopped'] = True
                break
            try:
                row.update(constraints(s, snap))
            except FloatingPointError as exc:
                row['stopped'] = str(exc)
                break
            if b.enabled:
                e = a-ref[step]
                row.update(rms=float(np.sqrt(np.mean(e[exterior]**2))),
                           peak=float(abs(e[exterior]).max()), edge=float(abs(e[band]).max()))
            else:
                ref[step] = a.copy()
            print(mode, row, flush=True)
        (folder/f'vacuum{n}_d{degree}{suffix}.json').write_text(json.dumps(result, indent=2, allow_nan=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('n', type=int)
    parser.add_argument('folder', type=Path)
    parser.add_argument('mode', choices=('probe', '2', '5'), nargs='?', default='2',
                        help='derivatives only, quadratic perturbations, or raw quintic')
    parser.add_argument('--fixed-shift', action='store_true')
    args = parser.parse_args()
    args.folder.mkdir(parents=True, exist_ok=True)
    run(args.n, args.folder, args.mode, args.fixed_shift)
