"""Problem prosty i sprzężony dla optymalnego dozowania w mieszalniku H.

Dyskretyzacja w czasie (krok dt, n = 1..N), schemat 'be' (Euler wstecz) lub 'bdf2':
  przepływ (Oseen, pół-niejawnie):
     M (a0 u^n + a1 u^{n-1} + a2 u^{n-2}) + C(u*) u^n + nu K u^n + B^T p^n + P^n b_S3 = 0,  B u^n = 0
     be  : a0 = 1/dt,     a1 = -1/dt,  a2 = 0,         u* = u^{n-1}
     bdf2: a0 = 3/(2dt),  a1 = -2/dt,  a2 = 1/(2dt),   u* = 2u^{n-1} - u^{n-2}   (krok 1: be)
  skalar (prędkość u^n, ten sam schemat BDF):
     M (a0 th^n + a1 th^{n-1} + a2 th^{n-2}) + C(u^n) th^n + D K th^n = 0
  funkcjonał:  J = dt/2 * sum_n ( F(u^n, th^n) - Q^n )^2 ,  F = int_S4 u_x th dS

Warunek na S3 w postaci słabej:  p n - nu du/dn = P n  ->  człon +P int_S3 n.v po lewej stronie.

Adjoint:
  'discrete'   - dokładny adjoint dyskretny (gradient zgodny z J do precyzji maszynowej);
                 człon (grad u)^T w pojawia się jawnie z nowszych kroków - tak jak w artykule.
  'continuous' - adjoint ciągły (12)-(14) zdyskretyzowany tym samym schematem
                 (prędkość unosząca u^n zamiast u*); gradient przybliżony.
"""
import os
import time
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from .mesh import Mesh
from .fem import FEM
from .linsolve import StaleLU


# profil napływu na S1, S2: "poiseuille" (domyślny od 30.11.2026) albo "plug" (jak w [Gorecki2017];
# niezgodny z przyleganiem w narożach - dyskretny wydatek 1 - h/3, zbieżność O(h))
DEFAULT_INFLOW = os.environ.get("HMIX_INFLOW", "poiseuille")


class HMixer:
    def __init__(self, n=8, nu=0.02, D=0.05, T=100.0, N=500, u_in=1.0,
                 adjoint="discrete", verbose=False, rtol=1e-12, lu_max_it=12, direct=False,
                 scheme="be", inflow=None):
        self.mesh = Mesh(n)
        self.fem = FEM(self.mesh)
        self.nu, self.D, self.T, self.N = nu, D, T, N
        self.dt = T / N
        self.t = self.dt * np.arange(1, N + 1)        # chwile P^n, F^n
        self.adjoint_mode = adjoint
        self.scheme = scheme
        # współczynniki BDF i ekstrapolacji prędkości unoszącej, indeks n = 0..N+2 (poza 1..N zera)
        dt = self.dt
        self.a0, self.a1, self.a2 = np.zeros(N + 3), np.zeros(N + 3), np.zeros(N + 3)
        self.c1, self.c2 = np.zeros(N + 3), np.zeros(N + 3)
        for k in range(1, N + 1):
            if scheme == "bdf2" and k >= 2:
                self.a0[k], self.a1[k], self.a2[k] = 1.5 / dt, -2.0 / dt, 0.5 / dt
                self.c1[k], self.c2[k] = 2.0, -1.0
            elif scheme in ("be", "bdf2"):
                self.a0[k], self.a1[k] = 1.0 / dt, -1.0 / dt
                self.c1[k] = 1.0
            else:
                raise ValueError(scheme)
        self.verbose = verbose
        m, f = self.mesh, self.fem
        N2, N1 = m.N2, m.N1
        self.N2, self.N1 = N2, N1
        self.nflow = 2 * N2 + N1

        self.M = f.mass().tocsr()
        self.K = f.stiff().tocsr()
        self.Bx, self.By = f.div()
        self.bS3 = f.bvec("S3")
        self.MS4 = f.bmass("S4").tocsr()

        # --- Dirichlet: prędkość ---
        wall = m.bnodes("Gamma")
        inl = np.union1d(m.bnodes("S1"), m.bnodes("S2"))
        dnodes = np.union1d(wall, inl)
        ux = np.zeros(N2)
        inflow = inflow or DEFAULT_INFLOW
        if inflow == "plug":            # profil jednorodny (jak w [Gorecki2017]); w narożach 0
            ux[np.setdiff1d(inl, wall)] = u_in
        elif inflow == "poiseuille":    # profil parabol. o średniej u_in (dokładny w P2)
            yy = m.X2[inl, 1]
            yl = np.where(yy < 2.0, yy, yy - 3.0)
            ux[inl] = 6.0 * u_in * yl * (1.0 - yl)
        else:
            raise ValueError(inflow)
        self.inflow = inflow
        self.u_dir_idx = np.concatenate([dnodes, N2 + dnodes])
        self.u_dir_val = np.concatenate([ux[dnodes], np.zeros(len(dnodes))])
        mask = np.ones(self.nflow, bool)
        mask[self.u_dir_idx] = False
        self.fu = np.nonzero(mask)[0]
        self.fuvel = self.fu[self.fu < 2 * N2]
        # --- Dirichlet: skalar ---
        s1, s2 = m.bnodes("S1"), m.bnodes("S2")
        self.th_dir_idx = np.concatenate([s1, s2])
        self.th_dir_val = np.concatenate([np.zeros(len(s1)), np.ones(len(s2))])
        mt = np.ones(N2, bool)
        mt[self.th_dir_idx] = False
        self.ft = np.nonzero(mt)[0]

        # wektor sterowania w przestrzeni przepływu
        self.bflow = np.zeros(self.nflow)
        self.bflow[:N2] = self.bS3                    # n = (1,0) na S3
        self._BxT, self._ByT = self.Bx.T.tocsr(), self.By.T.tocsr()
        self.u0 = None
        self.ls_flow = StaleLU(rtol=rtol, max_it=lu_max_it, direct=direct)
        self.ls_scal = StaleLU(rtol=rtol, max_it=lu_max_it, direct=direct)

    # ------------------------------------------------------------------
    def flow_matrix(self, ax, ay, a0):
        """a0 - współczynnik BDF przy u^n (None: stan ustalony)."""
        Av = self.nu * self.K + self.fem.conv(ax, ay)
        if a0 is not None:
            Av = Av + a0 * self.M
        return sp.bmat([[Av, None, self._BxT], [None, Av, self._ByT],
                        [self.Bx, self.By, None]], format="csr")

    def scalar_matrix(self, ax, ay, a0):
        return (a0 * self.M + self.D * self.K + self.fem.conv(ax, ay)).tocsr()

    @staticmethod
    def _split(A, f, d):
        Af = A[f]
        return Af[:, f].tocsr(), Af[:, d]

    def steady_state(self, P=0.0, tol=1e-10, maxit=50):
        """Stan ustalony NS (iteracje Picarda) przy stałym P."""
        N2 = self.N2
        x = np.zeros(self.nflow)
        x[self.u_dir_idx] = self.u_dir_val
        for it in range(maxit):
            A = self.flow_matrix(x[:N2], x[N2:2 * N2], None)
            Aff, Afd = self._split(A, self.fu, self.u_dir_idx)
            rhs = -P * self.bflow[self.fu] - Afd @ self.u_dir_val
            xn = x.copy()
            xn[self.fu] = spla.spsolve(Aff.tocsc(), rhs)
            err = np.linalg.norm(xn[:2 * N2] - x[:2 * N2]) / np.linalg.norm(xn[:2 * N2])
            x = xn
            if err < tol:
                break
        return x

    def initial(self):
        if self.u0 is None:
            self.u0 = self.steady_state(0.0)
            th = np.zeros(self.N2)
            th[self.th_dir_idx] = self.th_dir_val
            self.th0 = th
        return self.u0.copy(), self.th0.copy()

    def flux_S4(self, x, th):
        return x[:self.N2] @ (self.MS4 @ th)

    # ------------------------------------------------------------------
    def forward(self, P, keep=True, snap=None):
        """Zwraca (F, stan). F[n-1] = F(u^n, th^n), n=1..N.
        snap: opcjonalny zbiór numerów kroków n, dla których stan (x, th) trafia do self.snapshots."""
        self.snapshots = {}
        snap = set(snap or ())
        P = np.asarray(P, float)
        assert P.shape == (self.N,)
        N2 = self.N2
        x, th = self.initial()
        xm, thm = x, th                      # stan n-2
        X = [x] if keep else None
        TH = [th] if keep else None
        F = np.zeros(self.N)
        t0 = time.time()
        self.ls_flow.reset(); self.ls_scal.reset()
        self.ls_flow.keep = self.ls_scal.keep = keep
        for n in range(1, self.N + 1):
            a0, a1, a2 = self.a0[n], self.a1[n], self.a2[n]
            us = self.c1[n] * x + self.c2[n] * xm          # prędkość unosząca u*
            A = self.flow_matrix(us[:N2], us[N2:2 * N2], a0)
            Aff, Afd = self._split(A, self.fu, self.u_dir_idx)
            hist = a1 * x + a2 * xm
            rhs = np.zeros(self.nflow)
            rhs[:N2] = -(self.M @ hist[:N2])
            rhs[N2:2 * N2] = -(self.M @ hist[N2:2 * N2])
            rhs = rhs[self.fu] - P[n - 1] * self.bflow[self.fu] - Afd @ self.u_dir_val
            xn = np.empty(self.nflow)
            xn[self.u_dir_idx] = self.u_dir_val
            xn[self.fu] = self.ls_flow.solve(Aff, rhs)
            S = self.scalar_matrix(xn[:N2], xn[N2:2 * N2], a0)
            Sff, Sfd = self._split(S, self.ft, self.th_dir_idx)
            rt = -(self.M @ (a1 * th + a2 * thm))[self.ft] - Sfd @ self.th_dir_val
            thn = np.empty(N2)
            thn[self.th_dir_idx] = self.th_dir_val
            thn[self.ft] = self.ls_scal.solve(Sff, rt)
            xm, thm, x, th = x, th, xn, thn
            F[n - 1] = self.flux_S4(x, th)
            if n in snap:
                self.snapshots[n] = (x.copy(), th.copy())
            if keep:
                X.append(x)
                TH.append(th)
        if self.verbose:
            print(f"  forward: {time.time() - t0:.1f}s, LU: {self.ls_flow.nfact}+{self.ls_scal.nfact}, "
                  f"GMRES it: {self.ls_flow.nit}+{self.ls_scal.nit}")
        return F, (X, TH)

    def objective(self, F, Q):
        return 0.5 * self.dt * np.sum((F - Q) ** 2)

    # ------------------------------------------------------------------
    def gradient(self, state, F, Q):
        """dJ/dP^n metodą sprzężoną. Zwraca wektor (N,)."""
        return self.gradient_r(state, F - Q)

    def gradient_r(self, state, r):
        """Gradient funkcjonału dt/2 sum r_n^2 przy zadanym wektorze residuów r.
        Dla r = e_k/dt zwraca wiersz k jakobianu dF_k/dP (używane w analizie SVD)."""
        X, TH = state
        N2, dt, Nn = self.N2, self.dt, self.N
        z = np.zeros(self.nflow)
        lam1, lam2 = z, z                 # lambda^{n+1}, lambda^{n+2} (zera w węzłach Dirichleta)
        mu1, mu2 = np.zeros(N2), np.zeros(N2)
        g = np.zeros(Nn)
        disc = self.adjoint_mode == "discrete"
        a0, a1, a2, c1, c2 = self.a0, self.a1, self.a2, self.c1, self.c2
        t0 = time.time()
        nz = np.nonzero(r)[0]
        nstart = (nz.max() + 1) if len(nz) else 0   # dla r = e_k zaczynamy od kroku k
        for n in range(nstart, 0, -1):
            x, th = X[n], TH[n]
            # --- skalar sprzężony:
            # A_th(u^n)^T mu^n = -M (a1_{n+1} mu^{n+1} + a2_{n+2} mu^{n+2}) - dt r_n M_S4 u_x^n
            S = self.scalar_matrix(x[:N2], x[N2:2 * N2], a0[n])
            Sff = S[self.ft][:, self.ft].tocsr()
            rhs = -(self.M @ (a1[n + 1] * mu1 + a2[n + 2] * mu2)) - dt * r[n - 1] * (self.MS4 @ x[:N2])
            mu = np.zeros(N2)
            mu[self.ft] = self.ls_scal.solve_T(Sff, rhs[self.ft], n - 1)
            # --- przepływ sprzężony
            if disc:
                xc = c1[n] * X[n - 1] + (c2[n] * X[n - 2] if n >= 2 else 0.0)
            else:
                xc = x
            A = self.flow_matrix(xc[:N2], xc[N2:2 * N2], a0[n])
            Aff = A[self.fu][:, self.fu].tocsr()
            hl = a1[n + 1] * lam1 + a2[n + 2] * lam2
            rhs = np.zeros(self.nflow)
            rhs[:N2] = -(self.M @ hl[:N2]) - dt * r[n - 1] * (self.MS4 @ th)
            rhs[N2:2 * N2] = -(self.M @ hl[N2:2 * N2])
            # człon (grad u)^T w - jawny, z nowszych kroków:
            #   d/du^n [C(u*_{k}) u^k] = c_{k-n}(k) G(u^k),  k = n+1, n+2
            terms = [(n + 1, c1[n + 1], lam1), (n + 2, c2[n + 2], lam2)] if disc else \
                    [(n, 1.0, lam1)]
            for k, c, lk in terms:
                if not getattr(self, "atc", True) or c == 0.0 or k > Nn or not lk.any():
                    continue
                xg = X[k]
                Gb = self.fem.grad_blocks(xg[:N2], xg[N2:2 * N2])
                lx, ly = c * lk[:N2], c * lk[N2:2 * N2]
                rhs[:N2] -= Gb[0][0].T @ lx + Gb[1][0].T @ ly
                rhs[N2:2 * N2] -= Gb[0][1].T @ lx + Gb[1][1].T @ ly
            Eb = self.fem.scalar_grad_blocks(th)   # sprzężenie eta grad theta
            rhs[:N2] -= Eb[0].T @ mu
            rhs[N2:2 * N2] -= Eb[1].T @ mu
            lam = np.zeros(self.nflow)
            lam[self.fu] = self.ls_flow.solve_T(Aff, rhs[self.fu], n - 1)
            g[n - 1] = lam @ self.bflow
            lam2, lam1 = lam1, lam
            mu2, mu1 = mu1, mu
        if self.verbose:
            print(f"  adjoint: {time.time() - t0:.1f}s")
        return g
