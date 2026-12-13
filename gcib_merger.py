"""Symmetric head-on vacuum test with a live common-MOTS transition."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import time
import numpy as np

from gcib_dynamic import Moving, Sphere, mask, speeds
from tesseract_nr.cartoon import reconstruct, observer_layout
from tesseract_nr.kkt_horizon import evaluate_basis
from tesseract_nr.vulkan_mots import (VulkanCCZ4Layout,VulkanPunctureMOTSObserver,
    VulkanPunctureMOTSParameters,unpack_ccz4_state,brill_lindquist_puncture_ccz4)

HALF = .39


def observer(s,snap,slab=False):
    # Crop only in z before the standard FP64 Cartoon reconstruction.
    nr = int(np.ceil((1.16 if slab else .48)/s.h))
    nz = int(np.ceil((1.14 if slab else .94)/s.h))
    shape = (2*nr,10 if slab else 2*nr,2*nz)
    layout = VulkanCCZ4Layout(shape,tuple(k*s.h for k in shape))
    mid = s.n//2
    raw = snap.ccz4_state.reshape(s.n,mid,31)[mid-nz:mid+nz].reshape(-1,31)
    crop = replace(snap,ccz4_state=raw,shape=(mid,1,2*nz),
                   lengths=(1.5,1.,2*nz*s.h),origins=(0.,-.5,-nz*s.h))
    obs = VulkanPunctureMOTSObserver(layout,VulkanPunctureMOTSParameters(
        maximum_degree=16,maximum_iterations=14,expansion_tolerance=1e-7,
        track_individual=True,compute_constraints=False))
    state = unpack_ccz4_state(reconstruct(crop,layout).ccz4_state,layout,time=snap.time)
    return obs,state


def shell_constraints(s,snap):
    obs,u = observer(s,snap,True)
    H,M = obs.ccz4.constraints(u)
    x,y,z = obs.grid.coordinates()
    r = np.sqrt(x*x+y*y+z*z)
    p = (abs(y)<s.h)&(r>.72)&(r<1.)
    def norm(v):
        return float(np.sqrt(np.average(v[p],weights=abs(x[p]))))
    return dict(H=norm(H**2),M=norm((M**2).sum(0)))


def horizon(s,snap,individual=False,seed=None):
    obs,u = observer(s,snap)
    finder = (obs.individual if individual else obs.common).finder
    finder.parameters = replace(finder.parameters,maximum_radius=.46*min(observer_layout(s.n,3.).lengths))
    adm = obs.ccz4.to_adm(u)
    if seed is None and not individual:
        seed = np.zeros(9)
        seed[:3]=[-.835,.718,.013]
    center=(0.,0.,HALF if individual else 0.)
    res=finder.find(adm,.18 if individual else .44,center=center,initial_coefficients=seed)
    row=dict(found=bool(res.found),reason=res.reason,qualified=False)
    if res.found:
        stab=finder.normal_stability(adm,res)
        eig=stab.principal_eigenvalue if stab.valid else None
        theta=np.linspace(0,np.pi,2049)
        rad=np.exp(res.coefficients @ evaluate_basis(res.modes,theta,np.zeros_like(theta)))
        # Minimum meridional distance from the MOTS to the centre segment.
        gap = rad if individual else np.hypot(rad*np.sin(theta),np.maximum(0,abs(rad*np.cos(theta))-HALF))
        cells=res.coordinate_radius_mean/s.h
        row.update(area=float(res.area),residual=float(res.spectral_residual_norm),
            cells=float(cells),clearance=float(gap.min()),coeff=res.coefficients.tolist(),
            eig=float(eig.real) if eig is not None else None,
            qualified=bool(eig is not None and eig.real>=.005 and abs(eig.imag)<=.005 and cells>=16))
    print('individual' if individual else 'common',s.n,round(snap.time,4),
          {k:v for k,v in row.items() if k!='coeff'},flush=True)
    return row


def join_radius(row):
    if not row.get('qualified') or row['clearance']<.16:
        return None
    return min(.17,.54*row['clearance'])


def run(n,folder):
    s=Sphere(n)
    b=Moving(s)
    u=brill_lindquist_puncture_ccz4(b,dtype=np.float64)
    end=25*n//6
    ticks={round(t/b.dt):t for t in (0.,.12,.18,.24,.34,.5)}
    region=(s.r>.72)&(s.r<1.)
    result=dict(n=n,control=[],dynamic=[])
    path=folder/f'merger{n}.json'
    def save():
        path.write_text(json.dumps(result,indent=2,allow_nan=False))
    refs={}
    for live in (False,True):
        joined=False
        radius=.12
        section='dynamic' if live else 'control'
        state=b.begin(u,mask(s,HALF,radius)) if live else b.start(u,s,False)
        seed=None
        elapsed=0.
        for step in range(end+1):
            if step:
                start=time.perf_counter()
                if live:
                    b.march(state,mask(s,HALF,radius,joined))
                else:
                    b.advance(state,0)
                if step%16==0 or step in ticks:
                    b.device.wait()
                elapsed+=time.perf_counter()-start
            if step not in ticks:
                continue
            t=ticks[step]
            if live:
                snap,row=b.observe(state,refs[step],region)
                row.update(joined=joined,radius=radius,speeds=speeds(s,b.mask,snap.ccz4_state))
            else:
                snap=b.snapshot(state)
                refs[step]=snap.ccz4_state.copy()
                row=dict(t=round(state.time,10))
            if t in (0.,.12) and live:
                ind=horizon(s,snap,individual=True)
                row['individual']=ind
                if not ind['found'] or ind['clearance']<=radius:
                    raise RuntimeError('individual cut not enclosed')
                if t==.12:
                    radius=.62*ind['clearance']
                    row['next_radius']=radius
            if t in (.12,.18,.34,.5) or (t==.24 and not joined and live):
                h=horizon(s,snap,seed=seed)
                row['horizon']=h
                if h['qualified']:
                    seed=np.array(h['coeff'])
                if live:
                    r=join_radius(h)
                    if joined and (r is None or h['clearance']<=radius):
                        raise RuntimeError('lost qualified enclosing MOTS')
                    if r is not None:
                        if not joined:
                            result['transition']=dict(t=row['t'],before=int(b.mask.inside.sum()),
                                after=int(mask(s,HALF,r,True).inside.sum()))
                        joined=True
                        radius=r
                        row['next_radius']=radius
            if t in (.18,.5):
                row.update(shell_constraints(s,snap))
            result[section].append(row)
            result[section+'_seconds']=elapsed
            if live:
                result['motion']=b.counts
            save()
            print(section,n,t,elapsed,row.get('exterior'),row.get('gap'),flush=True)
    if not joined:
        raise RuntimeError('no qualified common MOTS')


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('n',type=int)
    ap.add_argument('--folder',type=Path,default=Path('runs/gcib2'))
    args=ap.parse_args()
    if args.n<132 or args.n%6:
        ap.error('use N >= 132 divisible by 6')
    args.folder.mkdir(exist_ok=True,parents=True)
    run(args.n,args.folder)
