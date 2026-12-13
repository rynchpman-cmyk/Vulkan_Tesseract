"""Auxiliary fast shift evolution inside a static Schwarzschild sphere."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
from gcib_modes import Modal, Sphere, characteristics, constraints, radial_modes, rms
from gcib_vacuum import Trial, VulkanCCZ4VacuumEvolutionBackend


def initial_coefficients(rhs, u, eps=.002):
    """Estimate F, dF/dt and half d^2F/dt^2 for u' = F(u) at t = 0."""
    a = rhs(u)
    j = (rhs(u+eps*a)-rhs(u-eps*a))/(2*eps)
    y = u+(.5*eps**2)*j
    q = (rhs(y+eps*a)+rhs(y-eps*a)-2*a)/(2*eps**2)
    return a,j,q


def band_time(stage, frames):
    """First of four adjacent sample frames and fractional offset."""
    t = 0. if stage == 0 else ((stage-1)//3 + (1,.5,1)[(stage-1)%3])/4
    frame = max(0,min(int(t)-1,frames-4))
    return frame,t-frame


class Driver(Modal):
    model = 0

    def __init__(self, s):
        super().__init__(s)
        self.driver = self.spy.Module.load_from_file(self.device,str(Path(__file__).with_suffix('.slang')))
        self.configure(s,2,4)

    def setup(self,s,u):
        # Derivatives of the projected method of lines at the initial slice.
        # No forward integration or trajectory data used for the coefficients.
        def rhs(v):
            state = self.initialize(v.copy())
            VulkanCCZ4VacuumEvolutionBackend._evaluate_rhs(self,state.tensor)
            return self._rhs.to_numpy().copy()
        self.profiles=self.upload(np.column_stack((0*s.r,u[:,18],u[:,24])))
        self.dt = .04*s.h
        a,j,q = initial_coefficients(rhs,u)
        self.initial,self.linear,self.quadratic = [self.upload(x[s.inside,:21]) for x in (a,j,q)]

    def fill(self,field):
        if self.model!=5:
            return super().fill(field)
        # Projected SSP-RK3 outputs occur at 1, 1/2 and 1 times dt.
        frame,x = band_time(self.stage,self.frames)
        self.driver.imposeBand(row=self.shell,frame=frame,x=x,
                               idx=self.ghosts,samples=self.samples,field=field)

    def _evaluate_rhs(self,state):
        if self.enabled:
            Trial._evaluate_rhs(self,state)
            t = (self.stage//3 + (0,1,.5)[self.stage%3])/4
            self.stage += 1
            if self.model==5:
                return
            self.bc.shiftPenalty(row=self.rows, nx=self.n//2, nz=self.n,
                ih=1/self.h, gain=4., coupled=1., points=self.idx, normals=self.normals,
                localFit=0, target=self.tape, frame=int(t), fraction=t-int(t), state=state, rate=self._rhs)
            return
        VulkanCCZ4VacuumEvolutionBackend._evaluate_rhs(self,state)
        if self.model:
            t = (self.stage//3 + (0,1,.5)[self.stage%3])*self.dt
            self.stage += 1
            self.driver.driverRates(row=self.core,inactive=self.inactive,initial=self.initial,
                                    linear=self.linear,quadratic=self.quadratic,tau=t,model=self.model,rate=self._rhs)


def run(n,amp,models,end,folder,measure,score=True):
    s = Sphere(n)
    b = Driver(s)
    u = np.zeros((b.points,31))
    u[:,[0,4,8]]=1
    u[:,18]=u[:,24]=(1+.5/s.r)**-2
    u[:,24] *= 1+amp*np.exp(-((s.r-.5)/.16)**2)*(.5*(3*(s.z/s.r)**2-1))
    exterior = (s.r>.56)&(s.r<1.)
    b.setup(s,u)
    if 5 in models:
        b.frames=n*end//4+1
        b.samples=b.upload(np.zeros((b.frames,len(s.ghost),31)))
    ref = {}
    result = dict(n=n,amp=amp)
    for model in ([0] if score else [])+models:
        start=time.perf_counter()
        b.model=model
        b.stage=0
        b.enabled = model in (4,5)
        ic = u.copy()
        if b.enabled:
            ic[s.inside,18]=ic[s.inside,24]=.05
        tape=[]
        state = b.initialize(ic)
        result[str(model)] = rows = []
        for step in range(n*end+1):
            if step:
                b.step(state,.04*s.h)
            if step%16==0:
                b.device.wait()
            if model==3 and 5 in models and step%4==0:
                b.driver.copyBand(row=b.shell,frame=step//4,idx=b.ghosts,
                                      field=state.tensor,samples=b.samples)
            if model==3 and 4 in models and step%4==0:
                tape.append(characteristics(s,b.p,state.tensor.to_numpy())[0].ravel())
            if step%n:
                continue
            snap = b.snapshot(state)
            a = snap.ccz4_state
            row = dict(t=.12*(step//n))
            rows.append(row)
            if not np.isfinite(a).all() or abs(a[~s.inside]).max()>100:
                raise FloatingPointError(f'model {model} failed at step {step}')
            row['radial_modes'] = radial_modes(s,b.p,characteristics(s,b.p,a)[0])
            if model and score:
                e = a-ref[step]
                wi,wo = characteristics(s,b.p,e)
                row.update(edge=float(abs(e[b.p]).max()),component=int(abs(e[b.p]).max(0).argmax()),
                    rms=rms(e[exterior]),incoming=rms(wi),outgoing=rms(wo),shift=rms(e[exterior,25:31]))
            elif not model:
                ref[step]=a.copy()
            if measure and step in (4*n,6*n,n*end):
                row.update(constraints(s,snap))
            if step:
                print(model,row['t'],row['radial_modes'][2],row.get('edge'),row.get('rms'),flush=True)
        if model==3 and 4 in models:
            b.tape=b.upload(np.array(tape+[tape[-1]]))
        result.setdefault('wall_seconds',{})[str(model)]=time.perf_counter()-start
        (folder/f'driver{n}_{amp}.json').write_text(json.dumps(result,indent=2,allow_nan=False))


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('n',type=int)
    ap.add_argument('models',nargs='+',type=int,choices=range(1,6),
        help='1 fixed background, 2 linear slow fields, 3 coupled predictor, '
             '4 penalty replay, 5 ghost replay. Replay requires 3 first.')
    ap.add_argument('--no-reference',action='store_true',
                    help='skip the uncut scoring run, omitting comparative diagnostics')
    ap.add_argument('--end',type=int,default=6)
    ap.add_argument('--amp',type=float,default=.05)
    ap.add_argument('--measure',action='store_true')
    ap.add_argument('--folder',type=Path,default=Path('runs/driver'))
    args=ap.parse_args()
    if args.n<96 or args.n%4 or args.end<1 or not abs(args.amp)<1:
        ap.error('need N >= 96 divisible by four, positive duration and |amp| < 1')
    for replay in (4,5):
        if replay in args.models and 3 not in args.models[:args.models.index(replay)]:
            ap.error('supply predictor 3 before replay')
    if len(set(args.models))!=len(args.models):
        ap.error('duplicate model')
    args.folder.mkdir(exist_ok=True,parents=True)
    run(args.n,args.amp,args.models,args.end,args.folder,args.measure,not args.no_reference)
