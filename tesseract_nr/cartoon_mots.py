"""Native (rho, z) MOTS finding for Modified Cartoon states.

The campaign finder (``ParametricAxisymmetricMOTSFinder``) reads only three
fields at its surface quadrature points: the physical metric gamma_ij, the
extrinsic curvature K_ij and the Cartesian connection Gamma^k_ij. It gets them
from a reconstructed 3D Cartesian patch: radial interpolation, FD4 Christoffels
on that patch, then trilinear sampling. This module supplies the same three
fields straight from the evolved (rho, z) plane:

* gamma_ij = gtilde_ij / W^2 and K_ij = (Atilde_ij + gtilde_ij K / 3) / W^2
  on the plane y = 0, x = rho > 0 (cell centres).
* d/dx and d/dz by fourth-order centred differences, using parity ghosts across
  the axis (component sign s_i s_j with s = (-1, -1, +1), as in ctSign).
* d/dy at y = 0 exactly from axisymmetry: a lower-index tensor field obeys
  T(phi) = R T R^T, so d_y T = (G T + T G^T) / x with G = dR/dphi.
* Values at a surface point (x, y, z) come from sixth-order Lagrange
  interpolation in (rho, z) over the parity-extended plane, then rotation by
  phi = atan2(y, x); Gamma^i_jk rotates as a (1,2) tensor.

Everything else (spectral surface, KKT solver, stability operator, tracker) is
the qualified code, unchanged. The connection to it is a type-dispatched
sampler: Cartesian grids still go through the original trilinear sampler.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import kkt_horizon as _kh
from .kkt_horizon import (
    ParametricAxisymmetricMOTSFinder,
    SpectralMOTSParameters,
    _ParametricAxisymmetricSurfaceEvaluator,
    sphere_quadrature,
    _surface_basis_derivatives,
)

_SIGN = np.array([-1.0, -1.0, 1.0])  # half-turn about z: x, y flip
_G = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
_ORDER = 6  # Lagrange points per axis
_GHOST = 4  # parity ghost columns (covers FD4 and the 6-point stencil)


def _fd4(a: np.ndarray, axis: int, h: float) -> np.ndarray:
    """Fourth-order centred first derivative; second order on the outer two layers."""
    a = np.moveaxis(a, axis, -1)
    d = np.empty_like(a)
    d[..., 2:-2] = (a[..., :-4] - 8 * a[..., 1:-3] + 8 * a[..., 3:-1] - a[..., 4:]) / (12 * h)
    d[..., 1] = (a[..., 2] - a[..., 0]) / (2 * h)
    d[..., -2] = (a[..., -1] - a[..., -3]) / (2 * h)
    d[..., 0] = (a[..., 1] - a[..., 0]) / h
    d[..., -1] = (a[..., -1] - a[..., -2]) / h
    return np.moveaxis(d, -1, axis)


def _lagrange_weights(frac: np.ndarray) -> np.ndarray:
    """Weights for nodes -2..3 at fractional offset frac in [0, 1). Shape (n, 6)."""
    nodes = np.arange(-2, 4, dtype=float)
    w = np.ones(frac.shape + (_ORDER,))
    for j, xj in enumerate(nodes):
        for m, xm in enumerate(nodes):
            if m != j:
                w[..., j] *= (frac - xm) / (xj - xm)
    return w


@dataclass
class CartoonPlaneState:
    """Physical geometry on the evolved (rho, z) plane, ready for sampling."""

    h: np.ndarray  # (3, 3, nz, nx) physical metric
    K: np.ndarray  # (3, 3, nz, nx) extrinsic curvature
    connection: np.ndarray  # (3, 3, 3, nz, nx) Gamma^i_jk
    W: np.ndarray  # (nz, nx) conformal factor, for puncture location
    x0: float  # first cell centre in rho
    z0: float  # first cell centre in z
    spacing: float
    time: float = 0.0


def plane_state_from_ccz4(state: np.ndarray, shape, lengths, origins, time: float = 0.0) -> CartoonPlaneState:
    """Build the plane geometry from a resident Cartoon CCZ4 state (rows x-fastest)."""
    nr, ny, nz = (int(v) for v in shape)
    if ny != 1:
        raise ValueError("expected a Cartoon (rho, 1, z) state")
    hx, hz = lengths[0] / nr, lengths[2] / nz
    if abs(hx - hz) > 1e-12 * max(hx, hz):
        raise ValueError("native Cartoon finder assumes square cells")
    a = np.asarray(state, np.float64).reshape(nz, nr, 31)
    gt = np.moveaxis(a[..., 0:9], -1, 0).reshape(3, 3, nz, nr)
    At = np.moveaxis(a[..., 9:18], -1, 0).reshape(3, 3, nz, nr)
    W = a[..., 18]
    trK = a[..., 19]
    inv_w2 = 1.0 / (W * W)
    h = gt * inv_w2
    K = (At + gt * (trK / 3.0)) * inv_w2
    x = (np.arange(nr) + 0.5) * hx + origins[0]
    if abs(origins[0]) > 1e-12:
        raise ValueError("plane must start on the axis (rho origin 0)")
    # Derivatives d_x, d_y, d_z of h_ij on the plane.
    par = (_SIGN[:, None] * _SIGN[None, :])[:, :, None, None]
    ext = np.concatenate([par * h[..., :_GHOST][..., ::-1], h], axis=-1)
    dx = _fd4(ext, -1, hx)[..., _GHOST:]
    dz = _fd4(h, -2, hz)
    dy = (np.einsum("ia,ajzx->ijzx", _G, h) + np.einsum("iazx,ja->ijzx", h, _G)) / x
    dh = np.stack([dx, dy, dz])  # dh[l, i, j] = d_l h_ij
    hinv = np.linalg.inv(np.moveaxis(h, (0, 1), (-2, -1)))  # (nz, nx, 3, 3)
    hinv = np.moveaxis(hinv, (-2, -1), (0, 1))
    # Gamma^k_ij = 1/2 h^kl (d_i h_jl + d_j h_il - d_l h_ij)
    lower = 0.5 * (np.einsum("ijlzx->lijzx", dh) + np.einsum("jilzx->lijzx", dh) - dh)
    conn = np.einsum("klzx,lijzx->kijzx", hinv, lower)
    return CartoonPlaneState(h, K, conn, W, x0=0.5 * hx, z0=origins[2] + 0.5 * hz, spacing=hx, time=time)


class CartoonPlaneSampler:
    """Stands in for a CartesianGrid inside the qualified evaluator."""

    ndim = 3

    def __init__(self, plane: CartoonPlaneState) -> None:
        self.plane = plane
        h = plane.spacing
        nz, nx = plane.W.shape
        self.spacing = (h, h, h)
        self.lengths = (2 * nx * h, 2 * nx * h, nz * h)
        self.origin = (-nx * h, -nx * h, plane.z0 - 0.5 * h)
        self.shape = (2 * nx, 2 * nx, nz)
        self._fields: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        for name in ("h", "K", "connection"):
            a = getattr(plane, name)
            rank = a.ndim - 2
            sign = np.ones((1,) * rank)
            for axis in range(rank):
                shape = [1] * rank
                shape[axis] = 3
                sign = sign * _SIGN.reshape(shape)
            ext = np.concatenate([sign[..., None, None] * a[..., :_GHOST][..., ::-1], a], axis=-1)
            self._fields[id(a)] = (a, ext)

    def inside(self, points: np.ndarray) -> bool:
        rho = np.hypot(points[:, 0], points[:, 1])
        p = self.plane
        nz, nx = p.W.shape
        zmin = p.z0 + 2 * p.spacing
        zmax = p.z0 + (nz - 4) * p.spacing
        return bool(np.all(rho <= p.x0 + (nx - 4) * p.spacing) and np.all(points[:, 2] >= zmin)
                    and np.all(points[:, 2] <= zmax))

    def sample(self, field: np.ndarray, points: np.ndarray) -> np.ndarray:
        """Component-leading values at Cartesian points (N, 3), like trilinear_sample."""
        try:
            _, ext = self._fields[id(field)]
        except KeyError as exc:
            raise ValueError("field is not one of this plane's h, K or connection") from exc
        p = self.plane
        rank = field.ndim - 2
        x, y, z = points[:, 0], points[:, 1], points[:, 2]
        rho = np.hypot(x, y)
        phi = np.arctan2(y, x)
        # Fractional cell coordinates on the ghost-extended plane.
        fx = (rho - p.x0) / p.spacing + _GHOST
        fz = (z - p.z0) / p.spacing
        ix = np.floor(fx).astype(int)
        iz = np.floor(fz).astype(int)
        wx = _lagrange_weights(fx - ix)
        wz = _lagrange_weights(fz - iz)
        nz, nxe = ext.shape[-2:]
        values = np.zeros(ext.shape[:-2] + (len(points),))
        for a in range(_ORDER):
            jz = np.clip(iz + a - 2, 0, nz - 1)
            for b in range(_ORDER):
                jx = np.clip(ix + b - 2, 0, nxe - 1)
                values += ext[..., jz, jx] * (wz[:, a] * wx[:, b])
        # Rotate from the plane (phi = 0) to the point's azimuth.
        c, s = np.cos(phi), np.sin(phi)
        R = np.zeros((len(points), 3, 3))
        R[:, 0, 0], R[:, 0, 1], R[:, 1, 0], R[:, 1, 1], R[:, 2, 2] = c, -s, s, c, 1.0
        if rank == 2:
            return np.einsum("nia,njb,abn->ijn", R, R, values)
        if rank == 3:
            return np.einsum("nia,njb,nkc,abcn->ijkn", R, R, R, values)
        raise ValueError("unsupported tensor rank")


_ORIGINAL_SAMPLE = _kh.trilinear_sample


def _dispatch_sample(grid, field, points):
    if isinstance(grid, CartoonPlaneSampler):
        return grid.sample(field, points)
    return _ORIGINAL_SAMPLE(grid, field, points)


# The qualified evaluator samples through the module-level name; route plane
# samplers to the native path and everything else to the original function.
_kh.trilinear_sample = _dispatch_sample


class _CartoonSurfaceEvaluator(_ParametricAxisymmetricSurfaceEvaluator):
    def __init__(self, sampler: CartoonPlaneSampler, center, parameters: SpectralMOTSParameters) -> None:
        # Mirror the parent's set-up without its Cartesian Christoffel pass.
        self.grid = sampler
        self.state = sampler.plane
        self.connection = sampler.plane.connection
        self.center = np.asarray(center, dtype=float)
        self.parameters = parameters
        self.modes = parameters.modes
        q = sphere_quadrature(1.0, (0.0, 0.0, 0.0), parameters.n_theta, parameters.n_phi)
        self.directions, self.weights, self.theta, self.phi = q.normals, q.weights, q.theta, q.phi
        (self.surface_basis, self.surface_basis_theta, self.surface_basis_phi, self.surface_basis_theta2,
         self.surface_basis_theta_phi, self.surface_basis_phi2) = _surface_basis_derivatives(
            self.modes, q.theta, q.phi)
        sine, cosine = np.sin(self.theta), np.cos(self.theta)
        cp, sp = np.cos(self.phi), np.sin(self.phi)
        self.sine, self.cosine = sine, cosine
        self.theta_direction = np.stack((cosine * cp, cosine * sp, -sine), axis=1)
        self.phi_direction = np.stack((-sp, cp, np.zeros_like(sine)), axis=1)

    def _inside_patch(self, points: np.ndarray) -> bool:
        return self.grid.inside(points)


class CartoonMOTSFinder(ParametricAxisymmetricMOTSFinder):
    """The campaign's axisymmetric MOTS finder, reading the (rho, z) plane."""

    def __init__(self, parameters: SpectralMOTSParameters) -> None:
        # The parent only needs a grid for its parameter checks; keep ours None
        # and bind the plane per call.
        self.grid = None
        self.parameters = parameters
        self._cached_state = None
        self._cached_connection = None
        self._sampler: CartoonPlaneSampler | None = None
        if any(m != 0 for _, m in parameters.modes):
            raise ValueError("Cartoon finder requires m = 0 modes")

    def evaluator(self, state: CartoonPlaneState, center=(0.0, 0.0, 0.0)):  # type: ignore[override]
        if self._sampler is None or self._sampler.plane is not state:
            self._sampler = CartoonPlaneSampler(state)
            self.grid = self._sampler
        return _CartoonSurfaceEvaluator(self._sampler, center, self.parameters)


def puncture_centers_plane(plane: CartoonPlaneState) -> tuple[float, float]:
    """Axial minima of W on the column next to the axis, refined quadratically."""
    from .vulkan_mots import quadratic_minimum

    col = plane.W[:, 0]
    z = plane.z0 + np.arange(len(col)) * plane.spacing
    lower = quadratic_minimum(z[z < 0], col[z < 0])
    upper = quadratic_minimum(z[z > 0], col[z > 0])
    return lower, upper


def brill_lindquist_plane(n: int, length: float, separation: float, total_bare_mass: float = 1.0) -> dict:
    """Analytic time-symmetric Brill-Lindquist data on a Cartoon (rho, z) grid.

    Returns the same fields a saved frame has: ccz4_state (rows x-fastest),
    shape, lengths, origins. W = psi^-2, conformal metric flat, A = K = 0.
    """
    nr = n // 2
    h = length / n
    x = (np.arange(nr) + 0.5) * h
    z = (np.arange(n) + 0.5) * h - 0.5 * length
    X, Z = np.meshgrid(x, z)
    m = 0.5 * total_bare_mass
    psi = 1.0 + m / (2 * np.hypot(X, Z - 0.5 * separation)) + m / (2 * np.hypot(X, Z + 0.5 * separation))
    state = np.zeros((n, nr, 31))
    state[..., 0] = state[..., 4] = state[..., 8] = 1.0
    state[..., 18] = psi ** -2
    state[..., 24] = 1.0
    return {"ccz4_state": state.reshape(-1, 31), "shape": (nr, 1, n), "lengths": (length / 2, 1.0, length),
            "origins": (0.0, -0.5, -0.5 * length), "time": 0.0}
