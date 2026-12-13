"""Static modal boundary, independent of the reference evolution."""
import argparse
import json
from pathlib import Path
import numpy as np
from gcib_gauge import Gauge, Sphere, Trial, characteristics, constraints, rms


def operators(s, source, target, degree, ell):
    def basis(p, odd):
        mu = s.z[p]/s.r[p]
        radial = np.vander((s.r[p]-s.radius)/s.h,degree+1,increasing=True)
        angular = np.polynomial.legendre.legvander(mu,ell-odd)
        if odd:
            angular *= (s.x[p]/s.r[p])[:,None]
        return (radial[:,:,None]*angular[:,None,:]).reshape(len(p),-1)
    return np.stack([basis(target,j) @ np.linalg.pinv(basis(source,j)) for j in (0,1)])


def radial_modes(s,p,v):
    """Radial vector component, fit angular Legendre modes at the cut."""
    mu = s.z[p]/s.r[p]
    d = (s.r[p]-s.radius)/s.h
    radial = v[:,0]*s.x[p]/s.r[p]+v[:,2]*mu
    angular = np.polynomial.legendre.legvander(mu,4)
    basis = (np.vander(d,3,increasing=True)[:,:,None]*angular[:,None,:]).reshape(len(p),-1)
    return np.linalg.lstsq(basis,radial,rcond=None)[0][:5].tolist()


class Modal(Gauge):
    def __init__(self,s):
        super().__init__(s)
        self.mod = self.spy.Module.load_from_file(self.device,str(Path(__file__).with_suffix('.slang')))
        self.vectors = self.upload(np.zeros((len(self.p),3)))
        self.ghosts = self.upload(s.ghost.astype(np.int32))

    def configure(self,s,degree,ell):
        self.degree = degree
        q = np.flatnonzero((s.r>=s.radius)&(s.r<s.radius+6*s.h))
        self.q = self.upload(q.astype(np.int32))
        self.size = len(q)
        self.matrix = self.upload(operators(s,q,s.ghost,degree,ell))
        self.projection = self.upload(operators(s,self.p,self.p,2,ell))

    def fill(self,field):
        if self.degree == 0:
            return super().fill(field)
        self.mod.modalFill(row=self.shell,count=self.size,donors=self.q,ghosts=self.ghosts,
                           weights=self.matrix,background=self.profiles,state=field)

    def _evaluate_rhs(self,state):
        Trial._evaluate_rhs(self,state)
        if self.enabled:
            self.mod.vectorMode(row=self.rows,nx=self.n//2,nz=self.n,ih=1/self.h,
                points=self.idx,normals=self.normals,state=state,measured=self.vectors)
            self.mod.filterMode(row=self.rows,count=self.band_count,scale=4/self.h,
                points=self.idx,normals=self.normals,projection=self.projection,
                measured=self.vectors,rate=self._rhs)


def run(n,modes,end,folder,measure,amp,spherical_bg):
    s = Sphere(n)
    b = Modal(s)
    u = np.zeros((b.points,31))
    u[:,[0,4,8]]=1
    u[:,18]=u[:,24]=(1+.5/s.r)**-2
    u[:,24] *= 1+amp*np.exp(-((s.r-.5)/.16)**2)*(.5*(3*(s.z/s.r)**2-1))
    # Subtract each field's own initial profile. The zero column is for
    # all fields without a spatially varying initial background.
    b.profiles = b.upload(np.column_stack((0*s.r,u[:,18],u[:,18 if spherical_bg else 24])))
    exterior = (s.r>.56)&(s.r<1.)
    ref = {}
    result = dict(n=n,amp=amp,spherical_bg=spherical_bg)
    for mode in ['base']+modes:
        b.enabled = mode!='base'
        if b.enabled:
            b.configure(s,*map(int,mode.split('-')))
            u[s.inside,18]=u[s.inside,24]=.05
        state = b.initialize(u)
        result[mode] = rows = []
        for step in range(n*end+1):
            if step:
                b.step(state,.04*s.h)
            if step%16==0:
                b.device.wait()
            if step%n:
                continue
            snap = b.snapshot(state)
            a = snap.ccz4_state
            row = dict(t=.12*(step//n))
            rows.append(row)
            if not np.isfinite(a).all() or abs(a[~s.inside]).max()>100:
                if not b.enabled:
                    raise FloatingPointError("invalid uncut trajectory")
                row['failed']=True
                break
            row['radial_modes'] = radial_modes(s,b.p,characteristics(s,b.p,a)[0])
            if b.enabled:
                e = a-ref[step]
                wi,wo = characteristics(s,b.p,e)
                row.update(edge=float(abs(e[b.p]).max()),component=int(abs(e[b.p]).max(0).argmax()),
                    rms=rms(e[exterior]),incoming=rms(wi),outgoing=rms(wo),shift=rms(e[exterior,25:31]))
            else:
                ref[step]=a.copy()
            if measure and step in (4*n,6*n,n*end):
                row.update(constraints(s,snap))
            if step>=4*n:
                print(mode,row,flush=True)
        (folder/f'modes{n}.json').write_text(json.dumps(result,indent=2,allow_nan=False))


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('n',type=int)
    ap.add_argument('modes',nargs='+')
    ap.add_argument('--end',type=int,default=6)
    ap.add_argument('--amp',type=float,default=0.)
    ap.add_argument('--spherical-bg',action='store_true',help='original spherical-only lapse subtraction')
    ap.add_argument('--measure',action='store_true')
    ap.add_argument('--folder',type=Path,default=Path('runs/modes'))
    args=ap.parse_args()
    if args.n < 96 or args.n%2 or args.end<1 or not abs(args.amp)<1:
        ap.error('use even N >= 96, a positive endpoint and |amp| < 1')
    args.folder.mkdir(exist_ok=True,parents=True)
    run(args.n,args.modes,args.end,args.folder,args.measure,args.amp,args.spherical_bg)
