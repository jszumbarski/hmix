"""Strukturalna siatka trójkątna mieszalnika typu H oraz numeracja P2/P1.

Geometria (Rys. 1 artykułu): kanał dolny y in [0,1], kanał górny y in [3,4],
oba o długości 12; łącznik pionowy x in [CX0, CX1], y in [1,3].
Brzegi:  S1 (x=0, dolny wlot), S2 (x=0, górny wlot),
         S3 (x=12, górny wylot - sterowanie P(t)), S4 (x=12, dolny wylot - pomiar Q),
         Gamma - ściany.
"""
import numpy as np

LX, LY = 12.0, 4.0
CX0, CX1 = 3.0, 4.0

TAGS = {"S1": 1, "S2": 2, "S3": 3, "S4": 4, "Gamma": 0}


def _inside(xc, yc, cx0, cx1):
    return (yc < 1.0) | (yc > 3.0) | ((xc > cx0) & (xc < cx1))


class Mesh:
    """Siatka P2 (prędkość, skalar) i P1 (ciśnienie)."""

    def __init__(self, n=8, cx0=CX0, cx1=CX1):
        self.n = n
        h = 1.0 / n
        nx, ny = int(round(LX * n)), int(round(LY * n))
        I, J = np.meshgrid(np.arange(nx), np.arange(ny), indexing="ij")
        I, J = I.ravel(), J.ravel()
        keep = _inside((I + 0.5) * h, (J + 0.5) * h, cx0, cx1)
        I, J = I[keep], J[keep]

        def gid(i, j):
            return i * (ny + 1) + j

        v00, v10, v11, v01 = gid(I, J), gid(I + 1, J), gid(I + 1, J + 1), gid(I, J + 1)
        alt = ((I + J) % 2 == 0)[:, None]   # naprzemienne przekątne - brak kierunku uprzywilejowanego
        t1 = np.where(alt, np.stack([v00, v10, v11], 1), np.stack([v00, v10, v01], 1))
        t2 = np.where(alt, np.stack([v00, v11, v01], 1), np.stack([v10, v11, v01], 1))
        tri_g = np.vstack([t1, t2])
        used, inv = np.unique(tri_g.ravel(), return_inverse=True)
        tri = inv.reshape(-1, 3)
        Xv = np.stack([(used // (ny + 1)) * h, (used % (ny + 1)) * h], 1)
        nv = len(Xv)

        # krawędzie: lokalnie e0=(1,2), e1=(2,0), e2=(0,1)
        loc = np.array([[1, 2], [2, 0], [0, 1]])
        E = np.sort(tri[:, loc].reshape(-1, 2), axis=1)
        edges, einv, ecount = np.unique(E, axis=0, return_inverse=True, return_counts=True)
        einv = einv.ravel().reshape(-1, 3)
        ne = len(edges)

        self.h = h
        self.tri = tri                                   # (nel,3) dofy P1
        self.dofs2 = np.hstack([tri, nv + einv])         # (nel,6) dofy P2
        self.nv, self.ne, self.nel = nv, ne, len(tri)
        self.N1, self.N2 = nv, nv + ne
        self.X1 = Xv
        self.X2 = np.vstack([Xv, 0.5 * (Xv[edges[:, 0]] + Xv[edges[:, 1]])])

        # krawędzie brzegowe: (a, b, mid) + tag
        bmask = ecount == 1
        be = edges[bmask]
        bmid = nv + np.nonzero(bmask)[0]
        xm = 0.5 * (Xv[be[:, 0]] + Xv[be[:, 1]])
        tag = np.full(len(be), TAGS["Gamma"])
        eps = 1e-9
        tag[(xm[:, 0] < eps) & (xm[:, 1] < 1)] = TAGS["S1"]
        tag[(xm[:, 0] < eps) & (xm[:, 1] > 3)] = TAGS["S2"]
        tag[(xm[:, 0] > LX - eps) & (xm[:, 1] > 3)] = TAGS["S3"]
        tag[(xm[:, 0] > LX - eps) & (xm[:, 1] < 1)] = TAGS["S4"]
        self.bedges = np.column_stack([be, bmid])        # (nb,3): a, b, mid
        self.btag = tag
        self.blen = np.linalg.norm(Xv[be[:, 1]] - Xv[be[:, 0]], axis=1)

    def bnodes(self, name):
        """Wszystkie węzły P2 leżące na brzegu o danej nazwie (z końcami)."""
        return np.unique(self.bedges[self.btag == TAGS[name]].ravel())

    def info(self):
        return f"Mesh n={self.n}: nel={self.nel}, N2={self.N2}, N1={self.N1}"
