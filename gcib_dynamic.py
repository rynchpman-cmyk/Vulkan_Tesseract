"""Step-aligned moving excision masks. One GPU backend per process."""
from dataclasses import dataclass
from pathlib import Path
import json
import time

import numpy as np
from gcib_refresh import Rolling
from gcib_modes import Sphere, rms


@dataclass
class Cut:
    inside: np.ndarray
    ghost: np.ndarray
    phi: np.ndarray
    nz: np.ndarray
    nr: np.ndarray


def mask(s, half, radius, joined=False, center=0.):
    """Two balls or a capsule around [-half,half], shifted along the axis."""
    z = s.z-center
    dz = z-(np.clip(z,-half,half) if joined else np.where(z>0,half,-half))
    r = np.hypot(s.x,dz)
    phi = r-radius
    inside = phi<0
    return Cut(inside,np.flatnonzero(inside & (phi>=-4.01*s.h)),phi,dz/r,s.x/r)


def transfer(previous, current):
    exposed = previous.inside & ~current.inside
    covered = current.inside & ~previous.inside
    # Refresh the whole stencil shell, including cells that were deep core.
    copy = exposed.copy()
    copy[current.ghost] = True
    return np.flatnonzero(copy),int(exposed.sum()),int(covered.sum())


def speeds(s, cut, a, velocity=0.):
    """Frozen radial principal speeds relative to a signed normal speed."""
    p = np.flatnonzero((cut.phi>=0)&(cut.phi<1.5*s.h))
    normal = np.stack([cut.nr[p],np.zeros(len(p)),cut.nz[p]],axis=1)
    ginv = np.linalg.inv(a[p,:9].reshape(-1,3,3))
    length = np.sqrt(np.einsum('ij,ijk,ik->i',normal,ginv,normal))
    advection = -np.sum(a[p,25:28]*normal,axis=1)-np.broadcast_to(velocity,s.r.shape)[p]
    alpha = a[p,24]
    modes = {'light':alpha*a[p,18]*length,'lapse':np.sqrt(2*alpha)*a[p,18]*length,
             'transverse':length,'longitudinal':np.sqrt(4/3)*length}
    return {k:[float((advection-v).min()),float((advection+v).max())] for k,v in modes.items()}


class Moving(Rolling):
    def __init__(self,s):
        super().__init__(s)
        self.s = s

    def install(self,new,state=None):
        if state is not None and np.array_equal(new.inside,self.mask.inside) and np.array_equal(new.ghost,self.mask.ghost):
            self.mask = new
            return
        if state is not None:
            idx,exposed,covered = transfer(self.mask,new)
            gather = self.upload(idx.astype(np.int32))
            grid = self.spy.grid(shape=(len(idx),))
            # Stage zero is free after the preceding complete step.
            if len(idx)>self.capacity:
                self.resize(len(idx))
            self.ops.copyBand(row=grid,frame=0,idx=gather,field=state.tensor,samples=self.band)
            self.ops.useStage(row=grid,frame=0,idx=gather,field=self.cut.tensor,samples=self.band)
            self.counts['exposed'] += exposed
            self.counts['covered'] += covered
            self.counts['updates'] += 1
        self.mask = new
        n = int(new.inside.sum())
        if not n or not len(new.ghost):
            raise ValueError('empty mask')
        if len(new.ghost)>self.capacity:
            self.resize(len(new.ghost))
        self.ghosts = self.upload(new.ghost.astype(np.int32))
        self.inactive = self.upload(np.flatnonzero(new.inside).astype(np.int32))
        self.core = self.spy.grid(shape=(n,))
        self.shell = self.spy.grid(shape=(len(new.ghost),))
        if n>self.max_core:
            self.max_core = 2*n
            self.coeff = [self.upload(np.zeros((self.max_core,21))) for _ in range(3)]
        self.dirty = True

    def resize(self,n):
        self.capacity = 2*n
        self.band = self.upload(np.zeros((3,self.capacity,31)))

    def begin(self,u,cut):
        self.capacity = self.max_core = 0
        self.counts = dict(exposed=0,covered=0,updates=0,refreshes=0)
        self.install(cut)
        return self.start(u,cut,True)

    def refresh(self,state):
        super().refresh(state)
        self.counts['refreshes'] += 1
        self.dirty = False

    def march(self,state,cut):
        self.install(cut,state)
        if self.dirty and state.steps%16:
            self.refresh(state)
        self.advance(state,16)
        if state.steps%16==0:
            self.device.wait()

    def observe(self,state,ref,region):
        snap = self.snapshot(self.cut)
        a = snap.ccz4_state
        pred = state.tensor.to_numpy()
        active = ~self.mask.inside
        if not np.isfinite(a).all() or not np.isfinite(pred).all():
            raise FloatingPointError('nonfinite field')
        gap = float(abs(a[active]-pred[active]).max())
        if gap>1e-11:
            raise AssertionError((state.steps,gap))
        e = a-ref
        edge = active & (self.mask.phi<2*self.s.h)
        stats = dict(t=round(state.time,10),gap=gap,edge=float(abs(e[edge]).max()),
                     exterior=rms(e[active & region]),active_max=float(abs(e[active]).max()),
                     cells=int(self.mask.inside.sum()),ghosts=len(self.mask.ghost))
        return snap,stats


def translation(n,folder):
    s = Sphere(n)
    b = Moving(s)
    u = np.zeros((b.points,31))
    u[:,[0,4,8]]=1
    u[:,18]=u[:,24]=(1+.5/s.r)**-2
    period = .48
    omega = 2*np.pi/period
    def moving(t):
        return mask(s,0.,.30,center=.065*np.sin(omega*t))
    ref = {}
    state = b.start(u,s,False)
    for i in range(4*n+1):
        if i:
            b.advance(state,0)
        if i%16==0:
            b.device.wait()
        if i%(n//2)==0:
            ref[i]=state.tensor.to_numpy().copy()
    state = b.begin(u,moving(0))
    rows = []
    for i in range(1,4*n+1):
        b.march(state,moving(i*b.dt))
        if i in ref:
            snap,row = b.observe(state,ref[i],(s.r>.56)&(s.r<1))
            row['speeds']=speeds(s,b.mask,snap.ccz4_state,.065*omega*np.cos(omega*state.time)*b.mask.nz)
            rows.append(row)
            print(i,row['gap'],row['exterior'],b.counts,flush=True)
    result = dict(n=n,rows=rows,**b.counts)
    (folder/f'move{n}.json').write_text(json.dumps(result,indent=2,allow_nan=False))


if __name__=='__main__':
    import sys
    folder=Path('runs/gcib2')
    folder.mkdir(parents=True,exist_ok=True)
    translation(int(sys.argv[1]),folder)
