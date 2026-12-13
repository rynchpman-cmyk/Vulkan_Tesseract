"""Rolling Taylor approximation and stage-matched ghosts on a static sphere."""
import argparse
import json
from pathlib import Path
import time

import numpy as np

from gcib_modes import Sphere, characteristics, constraints, radial_modes, rms
from gcib_vacuum import Trial, VulkanCCZ4VacuumEvolutionBackend as Base


class Rolling(Trial):
    role = 'control'

    def __init__(self, s):
        super().__init__(s)
        self.ops = self.spy.Module.load_from_file(
            self.device, str(Path(__file__).with_suffix('.slang')))
        self.ghosts = self.upload(s.ghost.astype(np.int32))
        self.band = self.upload(np.zeros((3, len(s.ghost), 31)))
        self.coeff = [self.upload(np.zeros((s.inside.sum(), 21))) for _ in range(3)]
        self.p = np.flatnonzero((s.r >= s.radius) & (s.r < s.radius+2*s.h))
        self.dt = .04*s.h

    def refresh(self, state):
        # Borrow the six unused RK buffers between complete steps.
        a, plus, minus, shifted, raw, projected = [
            self._buffers[(self._current+i)%7] for i in range(1,7)]
        eps = 2*self.dt
        Base._evaluate_rhs(self, state.tensor)
        self.ops.keepRate(point=self.grid, value=self._rhs, saved=a)
        for i, saved in enumerate((plus, minus, shifted, None)):
            self.ops.probeState(point=self.grid, delta=(-eps if i%2 else eps),
                second=int(i>=2), base=state.tensor, a=a,
                plusRate=plus if i>=2 else a, minusRate=minus if i>=2 else a, output=raw)
            Base._project(self, raw, projected)
            Base._evaluate_rhs(self, projected)
            if saved is not None:
                self.ops.keepRate(point=self.grid, value=self._rhs, saved=saved)
        self.ops.localRates(row=self.core, idx=self.inactive, eps=eps, a=a,
            plusRate=plus, minusRate=minus, shiftedPlus=shifted, shiftedMinus=self._rhs,
            initial=self.coeff[0], linear=self.coeff[1], quadratic=self.coeff[2])
        self.age = 0

    def _evaluate_rhs(self, state):
        Base._evaluate_rhs(self,state)
        if self.role == 'cut':
            self.gc.maskRate(row=self.core, inactive=self.inactive, rate=self._rhs)
        elif self.role == 'predict':
            tau = (self.age+(0,1,.5)[self.substage])*self.dt
            self.ops.driverRates(row=self.core, inactive=self.inactive,
                initial=self.coeff[0], linear=self.coeff[1], quadratic=self.coeff[2],
                tau=tau, model=3, rate=self._rhs)

    def _project(self, source, target):
        # Copy before projection so both sides see exactly one projection.
        if self.role == 'predict' and self.replay:
            self.ops.copyBand(row=self.shell, frame=self.substage, idx=self.ghosts,
                              field=source, samples=self.band)
        if self.role == 'cut':
            self.ops.useStage(row=self.shell, frame=self.substage, idx=self.ghosts,
                              field=source, samples=self.band)
        Base._project(self,source,target)
        if self.role != 'control':
            self.substage += 1

    def start(self, u, s, replay):
        self.role = 'control'
        self.replay = replay
        self.cut = None
        if replay:
            ic = u.copy()
            deep = s.inside.copy()
            deep[s.ghost] = False
            ic[deep,18] = ic[deep,24] = .05
            self.cut = self.initialize(ic)
            # Detach the initialized buffer before reusing the workspace.
            self._buffers[self._current] = self.upload(np.zeros_like(u))
        return self.initialize(u.copy())

    def advance(self, state, interval):
        if not interval:
            self.step(state,self.dt)
            return
        if state.steps%interval == 0:
            self.refresh(state)
        self.role = 'predict'
        self.substage = 0
        self.step(state,self.dt)
        self.age += 1
        if self.replay:
            # One independent current state per system, six shared scratch buffers.
            self._buffers[self._current] = self.cut.tensor
            self.role = 'cut'
            self.substage = 0
            self.step(self.cut,self.dt)
            self._buffers[self._current] = state.tensor


def run(n, amp, intervals, end, folder, measure, replay):
    s = Sphere(n)
    b = Rolling(s)
    u = np.zeros((b.points,31))
    u[:,[0,4,8]] = 1
    u[:,18] = u[:,24] = (1+.5/s.r)**-2
    u[:,24] *= 1+amp*np.exp(-((s.r-.5)/.16)**2)*(.5*(3*(s.z/s.r)**2-1))
    exterior = (s.r>.56)&(s.r<1.)
    ref = {}
    result = dict(n=n,amp=amp,staged=replay,eps=2*b.dt)
    for interval in intervals:
        start = time.perf_counter()
        state = b.start(u,s,replay and interval>0)
        result[str(interval)] = rows = []
        for step in range(n*end+1):
            if step:
                b.advance(state,interval)
            if step%16==0:
                b.device.wait()
            if step%n:
                continue
            snap = b.snapshot(b.cut if b.replay else state)
            a = snap.ccz4_state
            if not np.isfinite(a).all() or abs(a[~s.inside]).max()>100:
                raise FloatingPointError((n,amp,interval,step))
            wi = characteristics(s,b.p,a)[0]
            row = dict(t=.12*(step//n),modes=radial_modes(s,b.p,wi))
            rows.append(row)
            if b.replay:
                gap = abs(a[~s.inside]-state.tensor.to_numpy()[~s.inside]).max()
                row['stage_gap'] = float(gap)
                if gap>1e-11:
                    raise AssertionError(row)
            if not interval:
                ref[step] = a.copy()
            elif ref:
                e = a-ref[step]
                row.update(edge=float(abs(e[b.p]).max()),rms=rms(e[exterior]),
                           incoming=rms(characteristics(s,b.p,e)[0]))
            if measure and step in (6*n,7*n,n*end):
                row.update(constraints(s,snap))
            if step>=6*n:
                print(interval,row['t'],row['modes'][2],row.get('rms'),flush=True)
        result.setdefault('seconds',{})[str(interval)] = time.perf_counter()-start
        (folder/f'rolling{n}_{amp}.json').write_text(json.dumps(result,indent=2,allow_nan=False))


if __name__=='__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('n',type=int)
    ap.add_argument('intervals',nargs='+',type=int,help='refresh every K steps, 0 first for scoring')
    ap.add_argument('--end',type=int,default=10)
    ap.add_argument('--amp',type=float,default=.05)
    ap.add_argument('--measure',action='store_true')
    ap.add_argument('--replay',action='store_true')
    ap.add_argument('--folder',type=Path,default=Path('runs/rolling'))
    args = ap.parse_args()
    if (args.n<96 or args.n%4 or args.end<1 or not abs(args.amp)<1 or
            min(args.intervals)<0 or 0 in args.intervals[1:] or len(set(args.intervals))!=len(args.intervals)):
        ap.error('use N >= 96 divisible by four, positive end, |amp| < 1 and distinct positive intervals after any control')
    args.folder.mkdir(exist_ok=True,parents=True)
    run(args.n,args.amp,args.intervals,args.end,args.folder,args.measure,args.replay)
