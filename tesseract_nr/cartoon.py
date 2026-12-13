"""Read-only Cartesian reconstruction for the existing MOTS/constraint oracle."""
from dataclasses import replace

import numpy as np

from .vulkan_mots import VulkanCCZ4Layout


def observer_layout(n: int, length: float) -> VulkanCCZ4Layout:
    """Largest even square with cell centres inside the last radial sample."""
    side = 2 * int((n / 2 - 0.5) / np.sqrt(2) + 0.5)
    width = side * length / n
    return VulkanCCZ4Layout((side, side, n), (width, width, length))


def reconstruct(snapshot, layout, *, dtype=None):
    """Interpolate on signed radii, then rotate all Cartesian indices.

    Process one z plane at a time. Keep the projection audit on the evolved
    grid so invalid counts and maxima are never interpolated.
    """
    if dtype is None:
        dtype = snapshot.ccz4_state.dtype
    nr, _, nz = snapshot.shape
    nx, ny, depth = layout.shape
    if depth != nz:
        raise ValueError("observer and evolution must have the same axial depth")
    x, y = np.meshgrid(np.arange(nx) + .5 - nx/2, np.arange(ny) + .5 - ny/2)
    plane = nx * ny
    r = np.hypot(x, y).ravel()
    if r.max() > nr - 0.5 + 1e-10:
        raise ValueError("observer grid extends outside evolved cylinder")
    c, s = x.ravel() / r, y.ravel() / r
    rot = np.zeros((plane, 3, 3))
    rot[:, 0, 0] = rot[:, 1, 1] = c
    rot[:, 0, 1], rot[:, 1, 0], rot[:, 2, 2] = -s, s, 1
    parity = np.array([-1, -1, 1])
    signs = np.ones(31)
    signs[:18] = np.tile(np.outer(parity, parity).ravel(), 2)
    for j in (21, 25, 28):
        signs[j:j+3] = parity
    nodes = np.minimum(np.floor(r - 0.5).astype(int) - 2, nr - 6)
    nodes = nodes[:, None] + np.arange(6)
    weights = np.ones_like(nodes, dtype=float)
    for k in range(6):
        for j in range(6):
            if j != k:
                weights[:, k] *= (r - 0.5 - nodes[:, j]) / (k - j)
    indices = np.where(nodes < 0, -1 - nodes, nodes)
    weights = weights[:, :, None] * np.where(nodes[:, :, None] < 0, signs, 1)
    packed = np.empty((nz, plane, 31), dtype=dtype)
    for z, line in enumerate(snapshot.ccz4_state.reshape(nz, nr, 31)):
        v = np.einsum("ijk,ijk->ik", weights, line[indices])
        for j in (0, 9):
            tensor = v[:, j:j+9].reshape(-1, 3, 3)
            tensor[:] = rot @ tensor @ rot.transpose(0, 2, 1)
        for j in (21, 25, 28):
            v[:, j:j+3] = np.einsum("ijk,ik->ij", rot, v[:, j:j+3])
        packed[z] = v
    return replace(snapshot, shape=layout.shape, lengths=layout.lengths,
                   origins=layout.origins, ccz4_state=packed.reshape(-1, 31))
