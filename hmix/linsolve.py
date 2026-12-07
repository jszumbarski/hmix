"""Rozwiązywanie ciągu układów o wolno zmiennej macierzy.

LU liczone rzadko ("nieaktualne") jest preconditionerem dla GMRES; gdy liczba iteracji
przekroczy próg, LU jest odświeżane. Rozkłady są zapamiętywane (indeks dla każdego kroku),
żeby adjoint mógł użyć ich transpozycji (lu.solve(trans='T')).
"""
import numpy as np
import scipy.sparse.linalg as spla


class StaleLU:
    def __init__(self, rtol=1e-12, max_it=12, keep=True, direct=False, max_keep=None):
        self.rtol, self.max_it, self.keep, self.direct = rtol, max_it, keep, direct
        # ograniczenie liczby zapamiętanych rozkładów (pamięć!). Po jego przekroczeniu nowe LU
        # służy tylko krokowi prostemu, a w kroku sprzężonym preconditionerem jest ostatni
        # zapamiętany rozkład (GMRES; w razie braku zbieżności - rozkład bezpośredni).
        # Wynik nie zależy od tego ustawienia (dokładność rtol), zmienia się tylko koszt.
        import os
        self.max_keep = max_keep if max_keep is not None else int(os.environ.get("HMIX_MAX_LU", "12"))
        self.lus = []          # zapamiętane rozkłady
        self.step_lu = []      # indeks LU użytego w danym kroku
        self.cur = None
        self.nfact = 0
        self.nit = 0

    def reset(self):
        self.lus, self.step_lu, self.cur, self._live = [], [], None, None
        self._adj_lu = None
        self.nfact = self.nit = 0

    def _factor(self, A):
        lu = spla.splu(A.tocsc(), permc_spec="COLAMD")
        self.nfact += 1
        if self.keep and len(self.lus) < self.max_keep:
            self.lus.append(lu)
            self.cur = len(self.lus) - 1
            self._live = None
        elif self.keep:
            self._live = lu                      # bieżący, niezapamiętany
            self.cur = len(self.lus) - 1         # krok sprzężony użyje ostatniego zapamiętanego
        else:
            self.lus = [lu]
            self.cur = 0
        return lu

    def _krylov(self, A, b, lu, trans):
        n = len(b)
        if trans:
            Aop = spla.LinearOperator((n, n), matvec=lambda v: A.T @ v)
            Mop = spla.LinearOperator((n, n), matvec=lambda v: lu.solve(v, trans="T"))
        else:
            Aop = A
            Mop = spla.LinearOperator((n, n), matvec=lu.solve)
        it = [0]

        def cb(_):
            it[0] += 1
        x0 = Mop @ b
        x, info = spla.gmres(Aop, b, x0=x0, M=Mop, rtol=self.rtol, atol=0.0,
                             restart=self.max_it, maxiter=1, callback=cb,
                             callback_type="pr_norm")
        res = np.linalg.norm(b - Aop @ x) / max(np.linalg.norm(b), 1e-300)
        return x, it[0], res

    def solve(self, A, b):
        """Krok prosty: A x = b (A w formacie csr)."""
        if self.direct or self.cur is None:
            lu = self._factor(A)
            self.step_lu.append(self.cur)
            return lu.solve(b)

        lu_now = getattr(self, "_live", None) or self.lus[self.cur]
        x, it, res = self._krylov(A, b, lu_now, False)
        self.nit += it
        if res > 10 * self.rtol or it >= self.max_it:
            lu = self._factor(A)
            x = lu.solve(b)
        self.step_lu.append(self.cur)
        return x

    def solve_T(self, A, b, step):
        """Krok sprzężony: A^T x = b, z LU zapamiętanym dla kroku 'step'."""
        lu = self.lus[self.step_lu[step]] if self.keep else None
        if lu is None:
            return spla.splu(A.tocsc(), permc_spec="COLAMD").solve(b, trans="T")
        x, it, res = self._krylov(A, b, lu, True)
        self.nit += it
        if res > 10 * self.rtol:
            adj = getattr(self, "_adj_lu", None)          # rozkład z wcześniejszego kroku sprzężonego
            if adj is not None:
                x, it, res = self._krylov(A, b, adj, True)
                self.nit += it
            if adj is None or res > 10 * self.rtol:
                self._adj_lu = spla.splu(A.tocsc(), permc_spec="COLAMD")
                x = self._adj_lu.solve(b, trans="T")
                self.nfact += 1
        return x
