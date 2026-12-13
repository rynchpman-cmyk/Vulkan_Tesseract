"""Independent CPU wave test. Dirichlet sphere, not a black-hole boundary."""
import json
from pathlib import Path
import numpy as np
from gcib_static import Sphere


def wave(n, degree=2):
    s = Sphere(n)
    # Pin polynomial to zero at the actual intersection. Fit remaining
    # coefficients to exterior values, including subcell cut offsets.
    count = {2: 4, 5: 8}[degree]
    d = np.ceil(s.cut)[:, None]+np.arange(count)-s.cut[:, None]
    powers = np.arange(1, degree+1)
    A = (d[:, :, None]/8)**powers
    w = np.einsum('ij,ijk->ik', (-s.cut[:, None]/8)**powers, np.linalg.pinv(A))
    x, r, h = s.x, s.r, s.h
    i = np.arange(r.size)
    p = i[(~s.inside) & (i%(n//2)<n//2-2) & (abs(s.z)<1.5-2*h)]
    def pulse(a):
        return np.exp(-((a-.66)/.10)**2)
    def exact(t):
        return (pulse(r+t)-pulse(2*s.radius-r+t))/r
    def rhs(y):
        u,v = y
        u[s.ghost] = np.einsum('ij,ij->i', w, u[s.donor[:, :w.shape[1]]])
        f = u.reshape(n, n//2)
        a = np.pad(f, 2, mode='symmetric')
        lp = -60*f
        for axis in (0, 1):
            for j, c in ((-2,-1),(-1,16),(1,16),(2,-1)):
                block = [slice(2,-2), slice(2,-2)]
                block[axis] = slice(2+j,2+j+f.shape[axis])
                lp += c*a[tuple(block)]
        dr = (a[2:-2,:-4]-8*a[2:-2,1:-3]+8*a[2:-2,3:-1]-a[2:-2,4:])
        out = np.zeros_like(y)
        out[0,p] = v[p]
        out[1,p] = (lp.ravel()[p]+h*dr.ravel()[p]/x[p])/(12*h*h)
        return out
    y = np.array([exact(0), (exact(1e-6)-exact(-1e-6))/2e-6])
    dt = .24*h
    peak = 0.
    for j in range(n):
        k1 = rhs(y)
        k2 = rhs(y+dt*k1/2)
        k3 = rhs(y+dt*k2/2)
        k4 = rhs(y+dt*k3)
        y += dt*(k1+2*k2+2*k3+k4)/6
        peak = max(peak, abs(y[0,p]).max())
    q = p[r[p]<1.25]
    e = exact(n*dt)[q]
    return dict(n=n, peak=float(peak), relative=float(np.sqrt(
        np.average((y[0,q]-e)**2, weights=x[q])/np.average(e**2, weights=x[q]))),
        reflected=float(np.max(-r[q]*y[0,q])))


if __name__ == '__main__':
    Path("runs/gcib1").mkdir(parents=True, exist_ok=True)
    rows = []
    for n in (96,144,192,288):
        rows.append(wave(n))
        print(rows[-1], flush=True)
    Path('runs/gcib1/wave.json').write_text(json.dumps(rows, indent=2, allow_nan=False))
