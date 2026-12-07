"""Składanie macierzy MES P2/P1 (wektoryzowane, numpy/scipy)."""
import numpy as np
import scipy.sparse as sp

# kwadratura Dunavanta stopnia 5 (7 punktów), wagi sumują się do 1
_a1, _b1, _w1 = 0.059715871789770, 0.470142064105115, 0.132394152788506
_a2, _b2, _w2 = 0.797426985353087, 0.101286507323456, 0.125939180544827
QL = np.array([[1 / 3, 1 / 3, 1 / 3],
               [_a1, _b1, _b1], [_b1, _a1, _b1], [_b1, _b1, _a1],
               [_a2, _b2, _b2], [_b2, _a2, _b2], [_b2, _b2, _a2]])
QW = np.array([0.225, _w1, _w1, _w1, _w2, _w2, _w2])


def p2_basis(L):
    """Wartości (nq,6) i pochodne po współrzędnych barycentrycznych (nq,6,3)."""
    l0, l1, l2 = L[:, 0], L[:, 1], L[:, 2]
    phi = np.stack([l0 * (2 * l0 - 1), l1 * (2 * l1 - 1), l2 * (2 * l2 - 1),
                    4 * l1 * l2, 4 * l2 * l0, 4 * l0 * l1], 1)
    z = np.zeros_like(l0)
    d = np.stack([
        np.stack([4 * l0 - 1, z, z], 1),
        np.stack([z, 4 * l1 - 1, z], 1),
        np.stack([z, z, 4 * l2 - 1], 1),
        np.stack([z, 4 * l2, 4 * l1], 1),
        np.stack([4 * l2, z, 4 * l0], 1),
        np.stack([4 * l1, 4 * l0, z], 1)], 1)
    return phi, d


class FEM:
    def __init__(self, mesh):
        self.m = mesh
        X = mesh.X1[mesh.tri]                     # (nel,3,2)
        d1 = X[:, 1] - X[:, 0]
        d2 = X[:, 2] - X[:, 0]
        det = d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]
        assert np.all(det > 0)
        self.area = 0.5 * det
        # gradienty współrzędnych barycentrycznych (nel,3,2)
        g1 = np.stack([d2[:, 1], -d2[:, 0]], 1) / det[:, None]
        g2 = np.stack([-d1[:, 1], d1[:, 0]], 1) / det[:, None]
        self.glam = np.stack([-g1 - g2, g1, g2], 1)
        self.phi, dphi = p2_basis(QL)                      # (nq,6), (nq,6,3)
        self.phi1 = QL.copy()                              # P1 = barycentryczne
        self.G = np.einsum("qik,ekd->eqid", dphi, self.glam)  # (nel,nq,6,2)
        self.W = QW[None, :] * self.area[:, None]          # (nel,nq)
        self.d2 = mesh.dofs2
        self.d1 = mesh.tri
        # wzorce indeksów do składania
        self._rc22 = (np.repeat(self.d2, 6, axis=1).ravel(), np.tile(self.d2, (1, 6)).ravel())
        self._rc12 = (np.repeat(self.d1, 6, axis=1).ravel(), np.tile(self.d2, (1, 3)).ravel())
        # tablice pomocnicze do szybkiego składania (mnożenia macierzowe zamiast einsum)
        self.PP = np.einsum("qi,qj->qij", self.phi, self.phi).reshape(len(QW), 36)   # (nq,36)
        self.Wphi = self.W[:, :, None] * self.phi[None]                              # (nel,nq,6)
        self.Gt = np.ascontiguousarray(self.G.transpose(0, 1, 3, 2))                # (nel,nq,2,6)

    # ---------- składanie ----------
    def _asm22(self, loc):
        N = self.m.N2
        return sp.csr_matrix((loc.ravel(), self._rc22), shape=(N, N))

    def mass(self):
        return self._asm22(np.einsum("eq,qi,qj->eij", self.W, self.phi, self.phi))

    def stiff(self):
        return self._asm22(np.einsum("eq,eqid,eqjd->eij", self.W, self.G, self.G))

    def div(self):
        """Bx, By: (N1 x N2), B_k,i = -int psi_k d_x phi_i  (B u = -int psi div u)."""
        out = []
        for d in range(2):
            loc = -np.einsum("eq,qk,eqi->eki", self.W, self.phi1, self.G[..., d])
            out.append(sp.csr_matrix((loc.ravel(), self._rc12), shape=(self.m.N1, self.m.N2)))
        return out

    def at_q(self, f):
        """Wartości pola P2 w punktach kwadratury (nel,nq)."""
        return f[self.d2] @ self.phi.T

    def grad_q(self, f):
        """Gradient pola P2 w punktach kwadratury (nel,nq,2)."""
        return (self.Gt @ f[self.d2][:, None, :, None])[..., 0]

    def conv(self, ax, ay):
        """C(a)_ij = int phi_i (a . grad phi_j)  (blok skalarny, test i)."""
        v = self.at_q(ax)[..., None] * self.Gt[:, :, 0, :] + self.at_q(ay)[..., None] * self.Gt[:, :, 1, :]
        loc = self.Wphi.transpose(0, 2, 1) @ v          # (nel,6,6)
        return self._asm22(loc)

    def grad_blocks(self, bx, by):
        """Bloki G_cd = int phi_i phi_j d_d b_c : pochodna (a.grad)b po a.
        Zwraca [[G_xx, G_xy],[G_yx, G_yy]] (wiersz: składowa testowa c, kolumna: składowa a_d)."""
        gb = [self.grad_q(bx), self.grad_q(by)]
        return [[self._asm22((self.W * gb[c][..., d]) @ self.PP) for d in range(2)] for c in range(2)]

    def scalar_grad_blocks(self, th):
        """E_d = int psi_i phi_j d_d theta : pochodna (a.grad theta) po a_d."""
        gt = self.grad_q(th)
        return [self._asm22((self.W * gt[..., d]) @ self.PP) for d in range(2)]

    # ---------- brzeg (P2 na odcinkach) ----------
    def bvec(self, name):
        """int_S phi_i dS."""
        from .mesh import TAGS
        m = self.m
        sel = m.btag == TAGS[name]
        e, L = m.bedges[sel], m.blen[sel]
        v = np.zeros(m.N2)
        np.add.at(v, e[:, 0], L / 6)
        np.add.at(v, e[:, 1], L / 6)
        np.add.at(v, e[:, 2], 2 * L / 3)
        return v

    def bmass(self, name):
        """int_S phi_i phi_j dS (kolejność lokalna a, b, mid)."""
        from .mesh import TAGS
        m = self.m
        sel = m.btag == TAGS[name]
        e, L = m.bedges[sel], m.blen[sel]
        Ml = np.array([[4, -1, 2], [-1, 4, 2], [2, 2, 16]]) / 30.0
        loc = L[:, None, None] * Ml[None]
        r = np.repeat(e, 3, axis=1).ravel()
        c = np.tile(e, (1, 3)).ravel()
        return sp.csr_matrix((loc.ravel(), (r, c)), shape=(m.N2, m.N2))
