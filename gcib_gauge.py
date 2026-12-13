"""Incoming Gamma-driver control on a fixed Schwarzschild cut, FP64 only."""
import argparse
import json
from pathlib import Path

import numpy as np

from gcib_vacuum import Sphere, Trial, constraints


def characteristics(s, p, u):
    """Return incoming and outgoing frozen shift combinations, independent CPU FD4."""
    n = s.n//2
    beta = u[:, 25:28]
    x, z = s.x[p]/s.r[p], s.z[p]/s.r[p]
    normal = np.column_stack((x, 0*x, z))
    d = np.zeros_like(normal)
    for j, w in ((-2,1),(-1,-8),(1,8),(2,-1)):
        i = p%n+j
        q = np.where(i<0, p-2*(p%n)-1-j, p+j)
        radial = beta[q].copy()
        radial[i<0,:2] *= -1
        d += w*(x[:,None]*radial+z[:,None]*beta[p+n*j])/(12*s.h)
    cd = d+(np.sqrt(4/3)-1)*normal*np.sum(normal*d, axis=1, keepdims=True)
    return u[p,28:31]-cd, u[p,28:31]+cd


class Gauge(Trial):
    def __init__(self, s):
        super().__init__(s)
        self.bc = self.spy.Module.load_from_file(
            self.device, str(Path(__file__).with_name('gcib_gauge.slang')))
        self.background = self.upload((1+.5/s.r)**-2)
        w = np.zeros_like(s.weights)
        w[:, :6] = np.vander(-np.ceil(s.cut), 3, increasing=True) @ np.linalg.pinv(
            np.vander(np.arange(6), 3, increasing=True))
        self.weights = self.upload(w)
        self.p = p = np.flatnonzero((s.r>=s.radius)&(s.r<s.radius+2*s.h))
        self.rows = self.spy.grid(shape=(len(p),))
        self.idx = self.upload(p.astype(np.int32))
        self.normals = self.upload(np.column_stack((s.x[p]/s.r[p], s.r[p]*0,
            s.z[p]/s.r[p], 1-(s.r[p]-s.radius)/(2*s.h))))
        self.h = s.h
        self.n = s.n
        d = (s.r-s.radius)/s.h
        q = np.flatnonzero((d>=0)&(d<6))
        self.donors = self.upload(q.astype(np.int32))
        self.count = len(q)
        self.radial = self.upload(np.column_stack((s.x[q]/s.r[q], s.z[q]/s.r[q])))
        self.pinv = self.upload(np.linalg.pinv(np.vander(d[q],5,increasing=True)))
        self.coeff = self.upload(np.zeros((2,3*len(p))))
        self.band_count = len(p)
        self.measured = self.upload(np.zeros(len(p)))
        fit = np.zeros((5,len(p)))
        fit[:3] = np.linalg.pinv(np.vander(d[p],3,increasing=True))
        self.fit = self.upload(fit)
        self.fit_grid = self.spy.grid(shape=(5,))

    def _evaluate_rhs(self, state):
        super()._evaluate_rhs(state)
        if self.enabled and self.gain:
            # SSP-RK3 evaluates at t, t+dt and t+dt/2. Reference frames
            # span four steps, including a repeated frame at the end.
            t = (self.stage//3 + (0,1,.5)[self.stage%3])/4
            self.stage += 1
            if self.angular:
                self.bc.measureShift(row=self.rows,nx=self.n//2,nz=self.n,ih=1/self.h,
                    points=self.idx,normals=self.normals,state=state,measured=self.measured)
                self.bc.projectShift(k=self.fit_grid,count=self.band_count,fit=self.fit,
                    measured=self.measured,coeff=self.coeff)
                t = 0.
            elif self.local:
                self.bc.fitIncoming(k=self.fit_grid, count=self.count, ih=1/self.h,
                    pinv=self.pinv, donors=self.donors, radial=self.radial, state=state,
                    coeff=self.coeff)
                t = 0.
            self.bc.shiftPenalty(row=self.rows, nx=self.n//2, nz=self.n,
                ih=1/self.h, gain=float(self.gain), coupled=float(self.coupled), points=self.idx, normals=self.normals,
                localFit=int(self.local), target=self.coeff if self.local else self.tape, frame=int(t), fraction=t-int(t), state=state, rate=self._rhs)


def rms(x):
    return float(np.sqrt(np.mean(x*x)))


def run(n, modes, end, folder, measure):
    s = Sphere(n)
    b = Gauge(s)
    u = np.zeros((b.points,31))
    u[:,[0,4,8]]=1
    u[:,18]=u[:,24]=(1+.5/s.r)**-2
    exterior = (s.r>.56)&(s.r<1.)
    ref, tape = {}, []
    record = any("a" not in m and "r" not in m and m!="0" for m in modes)
    result = dict(n=n)
    for mode in ['base']+modes:
        b.enabled = mode!='base'
        b.stage = 0
        if b.enabled:
            b.coupled = 'c' in mode
            b.angular = 'a' in mode
            b.local = 'r' in mode or b.angular
            b.gain = float(mode.strip('cra'))
            u[s.inside,18]=u[s.inside,24]=.05
        state = b.initialize(u)
        result[mode] = rows = []
        for step in range(n*end+1):
            if step:
                b.step(state,.04*s.h)
            if step%16==0:
                b.device.wait()
            if record and not b.enabled and step%4==0:
                tape.append(characteristics(s,b.p,state.tensor.to_numpy())[0].ravel())
            if step%n:
                continue
            snap = b.snapshot(state)
            a = snap.ccz4_state
            row = dict(t=step*.12/n)
            rows.append(row)
            if not np.isfinite(a).all() or abs(a[~s.inside]).max()>100:
                if not b.enabled:
                    raise FloatingPointError('invalid uncut trajectory')
                row['failed']=True
                break
            if b.enabled:
                e = a-ref[step]
                wi,wo = characteristics(s,b.p,e)
                row.update(edge=float(abs(e[b.p]).max()), component=int(abs(e[b.p]).max(0).argmax()),
                           rms=rms(e[exterior]), incoming=rms(wi), outgoing=rms(wo),
                           shift=rms(e[exterior,25:31]))
            else:
                ref[step] = a.copy()
            if measure and step in (4*n,n*end):
                row.update(constraints(s,snap))
            if step>=4*n:
                print(mode,row,flush=True)
        if record and not b.enabled:
            b.tape = b.upload(np.array(tape+[tape[-1]]))
        (folder/f'gauge{n}.json').write_text(json.dumps(result,indent=2,allow_nan=False))


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('n',type=int)
    ap.add_argument('modes', nargs='+', choices=('0','1','4','1c','4c','1ca','4ca','4cr'),
                    help='0 disables the penalty. 1/4 give its gain. c pairs the rates, '
                         'a filters the measured mode, r reproduces the failed radial fit. '
                         'Without a or r the target comes from an uncut reference.')
    ap.add_argument('--end',type=int,default=4)
    ap.add_argument('--measure',action='store_true')
    ap.add_argument('--folder',type=Path,default=Path('runs/gauge'))
    args=ap.parse_args()
    if args.n < 64 or args.n % 4 or args.end < 1:
        ap.error('use N >= 64 divisible by four and a positive duration in units of 0.12')
    if len(set(args.modes)) != len(args.modes):
        ap.error('duplicate mode')
    args.folder.mkdir(exist_ok=True,parents=True)
    run(args.n,args.modes,args.end,args.folder,args.measure)
