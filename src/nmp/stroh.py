"""Straight dislocation in an anisotropic crystal (Stroh's method), with the line along y.

Coordinates: x across the line in the interface plane, z along the c axis (normal to the
interface), line along y. The crystal is hexagonal with c along z, so its elastic constants are the
same for every line direction in the basal plane. The Burgers vector b = (b_x, b_y, b_z): b_x is the
in-plane edge part (it relieves misfit), b_y the screw part, b_z the part along c (the c part of an
a + c dislocation).

Stroh's solution (Stroh, Philos. Mag. 3, 625 (1958); Ting, Anisotropic Elasticity (1996), Ch. 8):
with the 2D coordinates (X1, X2) = (x, z) and X3 = -y (right handed), the eigenproblem
N [a; l] = p [a; l] gives three roots p with Im p > 0; for a dislocation with Burgers vector b and no
line force the displacement is u = (1 / pi) Im sum_k a_k ln(X1 + p_k X2) q_k with q = L^T b, when the
eigenvectors are normalised to 2 a_k . l_k = 1. The sign convention is fixed in the checks by
matching the isotropic field of Hirth and Lothe used in run_line_strain.py.

The Fourier transform along x at depth z of 1 / (x + w), w = p z, is -2 pi i theta(q) e^{i q w} for
Im w > 0 and 2 pi i theta(-q) e^{i q w} for Im w < 0 (convention f(q) = int f(x) e^{-i q x} dx).
"""

import numpy as np


def hex_voigt(C11, C12, C13, C33, C44):
    C = np.zeros((6, 6))
    C[0, 0] = C[1, 1] = C11
    C[0, 1] = C[1, 0] = C12
    C[0, 2] = C[2, 0] = C[1, 2] = C[2, 1] = C13
    C[2, 2] = C33
    C[3, 3] = C[4, 4] = C44
    C[5, 5] = 0.5 * (C11 - C12)
    return C


def full_tensor(V):
    idx = {(0, 0): 0, (1, 1): 1, (2, 2): 2, (1, 2): 3, (2, 1): 3, (0, 2): 4, (2, 0): 4, (0, 1): 5, (1, 0): 5}
    C = np.zeros((3, 3, 3, 3))
    for i in range(3):
        for j in range(3):
            for k in range(3):
                for l in range(3):
                    C[i, j, k, l] = V[idx[(i, j)], idx[(k, l)]]
    return C


# crystal axes (x, y, z) -> Stroh axes (X1, X2, X3) = (x, z, -y)
ROT = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]])


class Dislocation:
    def __init__(self, Cvoigt, b):
        """Cvoigt: 6x6 elastic constants in the crystal frame (Pa); b = (b_x, b_y, b_z) in metres."""
        C = full_tensor(Cvoigt)
        Cs = np.einsum("ai,bj,ck,dl,ijkl->abcd", ROT, ROT, ROT, ROT, C)
        Q = Cs[:, 0, :, 0]
        R = Cs[:, 0, :, 1]
        T = Cs[:, 1, :, 1]
        Ti = np.linalg.inv(T)
        N1 = -Ti @ R.T
        N2 = Ti
        N3 = R @ Ti @ R.T - Q
        N = np.block([[N1, N2], [N3, N1.T]])
        w, v = np.linalg.eig(N)
        keep = np.argsort(-w.imag)[:3]
        self.p = w[keep]
        A = v[:3, keep]
        L = v[3:, keep]
        nrm = np.sqrt(2 * np.sum(A * L, axis=0))
        self.A, self.L = A / nrm, L / nrm
        self.bs = ROT @ np.asarray(b, float)                     # Burgers vector in Stroh axes
        self.qv = self.L.T @ self.bs
        self.Cs = Cs

    # ---- real space
    def grad_u(self, x, z):
        """du_i/dx and du_i/dz in the crystal frame at points (x, z) (arrays)."""
        x, z = np.broadcast_arrays(np.asarray(x, float), np.asarray(z, float))
        zk = x[..., None] + self.p * z[..., None]
        d1 = np.imag(np.einsum("ik,...k->...i", self.A, self.qv / zk)) / np.pi
        d2 = np.imag(np.einsum("ik,...k->...i", self.A, self.p * self.qv / zk)) / np.pi
        # back to crystal axes: u_crystal = ROT^T u_stroh; d/dx = d/dX1, d/dz = d/dX2
        return np.einsum("ji,...j->...i", ROT, d1), np.einsum("ji,...j->...i", ROT, d2)

    def strain(self, x, z):
        """eps_xx, eps_zz, eps_xz, eps_xy, eps_yz at (x, z)."""
        ux, uz = self.grad_u(x, z)
        return ux[..., 0], uz[..., 2], 0.5 * (ux[..., 2] + uz[..., 0]), 0.5 * ux[..., 1], 0.5 * uz[..., 1]

    def displacement(self, x, z):
        x, z = np.broadcast_arrays(np.asarray(x, float), np.asarray(z, float))
        zk = x[..., None] + self.p * z[..., None]
        us = np.imag(np.einsum("ik,...k->...i", self.A, self.qv * np.log(zk))) / np.pi
        return np.einsum("ji,...j->...i", ROT, us)

    # ---- Fourier transform along x
    def _ft_inv(self, q, z):
        """FT along x of 1 / (x + p_k z) for each root: array (..., 3), complex."""
        q, z = np.broadcast_arrays(np.asarray(q, float), np.asarray(z, float))
        w = self.p * z[..., None]
        ph = np.exp(1j * q[..., None] * w)
        up = (z[..., None] > 0)
        return np.where(up, np.where(q[..., None] > 0, -2j * np.pi * ph, 0.0),
                        np.where(q[..., None] < 0, 2j * np.pi * ph, 0.0))

    def _ft_imag(self, G_plus, G_minus):
        """FT of Im F from G(q) = FT F (q) and G(-q): (G(q) - conj(G(-q))) / 2i."""
        return (G_plus - np.conj(G_minus)) / 2j

    def strain_q(self, q, z):
        """Fourier transforms along x (complex) of eps_xx, eps_zz, eps_xz, eps_xy, eps_yz at depth z."""
        def grads(qq):
            f = self._ft_inv(qq, z)
            d1 = np.einsum("ik,...k->...i", self.A, self.qv * f) / np.pi
            d2 = np.einsum("ik,...k->...i", self.A, self.p * self.qv * f) / np.pi
            return d1, d2
        d1p, d2p = grads(q)
        d1m, d2m = grads(-np.asarray(q, float))
        d1 = np.einsum("ji,...j->...i", ROT, self._ft_imag(d1p, d1m))
        d2 = np.einsum("ji,...j->...i", ROT, self._ft_imag(d2p, d2m))
        return d1[..., 0], d2[..., 2], 0.5 * (d1[..., 2] + d2[..., 0]), 0.5 * d1[..., 1], 0.5 * d2[..., 1]

    def stress(self, x, z, Cvoigt):
        exx, ezz, exz, exy, eyz = self.strain(x, z)
        v = np.stack([exx, np.zeros_like(exx), ezz, 2 * eyz, 2 * exz, 2 * exy], axis=-1)
        return np.einsum("ij,...j->...i", Cvoigt, v)


def edge_energy_factor_orthotropic(C11, C13, C33, C44, along="x"):
    """K of an edge dislocation in an orthotropic medium (Hirth and Lothe, Theory of Dislocations,
    Sec. 13-4): shear stress on the glide plane sigma = K b / (2 pi r). along = "x": b in the basal
    plane (glide plane z = 0); along = "z": b along c (glide plane x = 0)."""
    Cb = np.sqrt(C11 * C33)
    Cn = C33 if along == "x" else C11
    return (Cb + C13) * np.sqrt(C44 * (Cb - C13) / (Cn * (Cb + C13 + 2 * C44)))
