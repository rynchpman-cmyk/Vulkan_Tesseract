"""Static sphere on a cell-centred half plane. No matter or gauge dependencies."""
import numpy as np


class Sphere:
    def __init__(self, n, radius=.3, length=3., samples=12):
        if n % 2 or n < 32 or radius <= 0 or samples < 6 or length <= 0:
            raise ValueError("need an even grid, positive dimensions and six or more donors")
        self.n, self.radius, self.h = n, radius, length/n
        p = np.arange(n*n//2)
        self.x = (p % (n//2)+.5)*self.h
        self.z = (p // (n//2)+.5-n/2)*self.h
        self.r = np.hypot(self.x, self.z)
        self.inside = self.r < radius
        # D4 of D4 reaches as far as four cells, including diagonal paths.
        self.ghost = g = p[self.inside & (self.r >= radius-4.01*self.h)]
        if not len(g):
            raise ValueError("unresolved sphere")
        radial = self.x[g] >= abs(self.z[g])
        step = np.where(radial, 1, np.sign(self.z[g]).astype(int)*(n//2))
        along = np.where(radial, self.x[g], abs(self.z[g]))
        across = np.where(radial, self.z[g], self.x[g])
        self.cut = (np.sqrt(radius**2-across**2)-along)/self.h
        d = np.ceil(self.cut).astype(int)[:, None]+np.arange(samples)
        self.donor = g[:, None]+step[:, None]*d
        if np.any(along+(d[:, -1])*self.h >= length/2) or self.inside[self.donor].any():
            raise ValueError("insufficient exterior donors")
        # Least squares degree five, extrapolated to offset zero.
        self.weights = np.linalg.pinv(np.vander(np.arange(samples), 6, increasing=True))
        self.weights = np.vander(-d[:, 0], 6, increasing=True) @ self.weights

    def fill(self, u):
        u[self.ghost] = np.einsum('ij,ij...->i...', self.weights, u[self.donor])
