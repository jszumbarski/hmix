"""Analiza zbieżności po siatce i kroku czasowym (dane z verify_primal.py).

  python scripts/verify_analysis.py [--dir results/verify] [--space 8,13,18,26] [--time-n 13]

Wypisuje tabele i zapisuje verify_summary.json:
  - F(t): błąd względny w L2(0,T) i Linf(0,T), F_max, t_max, int F dt;
  - pola u, p, theta: błąd względny w L2(Omega), u także w H1-seminormie, w chwilach tsnap
    (rozwiązanie z siatki rzadszej interpolowane do punktów kwadratury siatki referencyjnej);
  - obserwowany rząd i GCI (Celik i in. 2008) dla wielkości skalarnych na trzech najdrobniejszych.
"""
import argparse
import glob
import json
import os
import re
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from matplotlib.tri import Triangulation
from hmix.common import RESULTS
from hmix.fem import FEM, QL, p2_basis
from hmix.mesh import Mesh

_cache = {}


def mesh_fem(n):
    if n not in _cache:
        m = Mesh(n)
        _cache[n] = (m, FEM(m), Triangulation(m.X1[:, 0], m.X1[:, 1], m.tri).get_trifinder())
    return _cache[n]


class Evaluator:
    """Ewaluacja pól P2 i P1 z siatki n w dowolnych punktach."""

    def __init__(self, n, pts):
        m, f, finder = mesh_fem(n)
        h = 1.0 / n
        e = finder(pts[:, 0], pts[:, 1])
        bad = e < 0
        if bad.any():                      # punkty na brzegu - lekkie przesunięcie do wnętrza
            c = pts[bad] + 1e-9 * np.sign(np.array([6.0, 2.0]) - pts[bad])
            e[bad] = finder(c[:, 0], c[:, 1])
        assert (e >= 0).all(), "punkt poza siatką"
        X = m.X1[m.tri[e]]
        d1, d2 = X[:, 1] - X[:, 0], X[:, 2] - X[:, 0]
        det = d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]
        r = pts - X[:, 0]
        l1 = (r[:, 0] * d2[:, 1] - r[:, 1] * d2[:, 0]) / det
        l2 = (d1[:, 0] * r[:, 1] - d1[:, 1] * r[:, 0]) / det
        L = np.clip(np.stack([1 - l1 - l2, l1, l2], 1), 0, 1)
        self.phi, dphi = p2_basis(L)                                  # (np,6), (np,6,3)
        self.dphi = np.einsum("pik,pkd->pid", dphi, f.glam[e])        # (np,6,2)
        self.L, self.d2, self.d1 = L, m.dofs2[e], m.tri[e]
        self.N2, self.N1 = m.N2, m.N1

    def val(self, v):
        return np.sum(v[self.d2] * self.phi, 1)

    def grad(self, v):
        return np.einsum("pi,pid->pd", v[self.d2], self.dphi)

    def val1(self, v):
        return np.sum(v[self.d1] * self.L, 1)


def fields_at(ev, x, th):
    N2 = ev.N2
    ux, uy, p = x[:N2], x[N2:2 * N2], x[2 * N2:]
    return dict(ux=ev.val(ux), uy=ev.val(uy), p=ev.val1(p), th=ev.val(th),
                gux=ev.grad(ux), guy=ev.grad(uy))


def field_errors(nc, xc, thc, nf, xf, thf):
    """Względne błędy pól (siatka nc) względem siatki nf, całkowane kwadraturą siatki nf."""
    m, f, _ = mesh_fem(nf)
    pts = np.einsum("qk,ekd->eqd", QL, m.X1[m.tri]).reshape(-1, 2)
    W = f.W.ravel()
    A = fields_at(Evaluator(nf, pts), xf, thf)
    B = fields_at(Evaluator(nc, pts), xc, thc)

    def nrm(*a):
        return np.sqrt(np.sum(W * sum((v ** 2).sum(-1) if v.ndim > 1 else v ** 2 for v in a)))

    return dict(
        u_L2=nrm(B["ux"] - A["ux"], B["uy"] - A["uy"]) / nrm(A["ux"], A["uy"]),
        u_H1=nrm(B["gux"] - A["gux"], B["guy"] - A["guy"]) / nrm(A["gux"], A["guy"]),
        p_L2=nrm(B["p"] - A["p"]) / nrm(A["p"]),
        th_L2=nrm(B["th"] - A["th"]) / nrm(A["th"]),
    )


def flux_metrics(t, F, tr, Fr):
    """Błędy F względem odniesienia (Fr na siatce czasu tr)."""
    Fi = np.interp(tr, t, F) if len(t) != len(tr) else F
    return dict(L2=np.sqrt(np.sum((Fi - Fr) ** 2) / np.sum(Fr ** 2)),
                Linf=np.max(np.abs(Fi - Fr)) / np.max(np.abs(Fr)))


def scalars(t, F):
    k = int(np.argmax(F))
    # parabola przez 3 punkty wokół maksimum - t_max i F_max niezależne od siatki czasu
    if 0 < k < len(F) - 1:
        y0, y1, y2 = F[k - 1], F[k], F[k + 1]
        den = y0 - 2 * y1 + y2
        s = 0.5 * (y0 - y2) / den if den != 0 else 0.0
        Fmax, tmax = y1 - 0.25 * (y0 - y2) * s, t[k] + s * (t[1] - t[0])
    else:
        Fmax, tmax = F[k], t[k]
    return dict(Fmax=Fmax, tmax=tmax, intF=(t[1] - t[0]) * F.sum())


def celik(h, phi):
    """Rząd obserwowany, wartość ekstrapolowana i GCI_fine (Celik i in., J. Fluids Eng. 2008).
    h = (h1, h2, h3) rosnąco (h1 najdrobniejsza), phi = (phi1, phi2, phi3)."""
    h1, h2, h3 = h
    f1, f2, f3 = phi
    r21, r32 = h2 / h1, h3 / h2
    e21, e32 = f2 - f1, f3 - f2
    if e21 == 0 or e32 == 0:
        return dict(p=np.nan, ext=f1, gci=0.0, monotone=True)
    s = np.sign(e32 / e21)
    p = 2.0
    for _ in range(200):
        q = np.log((r21 ** p - s) / (r32 ** p - s))
        pn = abs(np.log(abs(e32 / e21)) + q) / np.log(r21)
        if abs(pn - p) < 1e-10:
            break
        p = pn
    ext = (r21 ** p * f1 - f2) / (r21 ** p - 1)
    gci = 1.25 * abs((f1 - f2) / f1) / (r21 ** p - 1)
    return dict(p=p, ext=ext, gci=gci, monotone=bool(s > 0))


def load(d, case, n, N, scheme):
    fn = os.path.join(d, f"{case}_n{n}_N{N}_{scheme}.npz")
    return np.load(fn) if os.path.exists(fn) else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=os.path.join(RESULTS, "verify"))
    ap.add_argument("--space", default="8,13,18,26")
    ap.add_argument("--Nspace", type=int, default=1000)
    ap.add_argument("--time-n", type=int, default=13)
    ap.add_argument("--Ntime", default="250,500,1000,2000,4000")
    ap.add_argument("--scheme", default="bdf2")
    a = ap.parse_args()
    ns = [int(x) for x in a.space.split(",")]
    Ns = [int(x) for x in a.Ntime.split(",")]
    out = {}
    for case in ("smooth", "step"):
        oc = out[case] = {"space": {}, "time": {}}
        # ---------------- siatka ----------------
        sol = {n: load(a.dir, case, n, a.Nspace, a.scheme) for n in ns}
        sol = {n: s for n, s in sol.items() if s is not None}
        if len(sol) >= 2:
            nref = max(sol)
            R = sol[nref]
            tsnap = [float(x) for x in R["tsnap"]]
            print(f"\n=== {case}: siatka (N={a.Nspace}), odniesienie n={nref} ===")
            print(f"{'n':>4} {'F L2':>9} {'F Linf':>9} {'Fmax':>9} {'tmax':>8} {'intF':>9}  "
                  + "  ".join(f"t={ts:g}: u_L2 u_H1 p_L2 th_L2" for ts in tsnap))
            for n in sorted(sol):
                S = sol[n]
                row = dict(scal=scalars(S["t"], S["F"]))
                if n != nref:
                    row["flux"] = flux_metrics(S["t"], S["F"], R["t"], R["F"])
                    row["fields"] = {ts: field_errors(n, S[f"x_{ts:g}"], S[f"th_{ts:g}"],
                                                      nref, R[f"x_{ts:g}"], R[f"th_{ts:g}"])
                                     for ts in tsnap}
                oc["space"][n] = row
                sc = row["scal"]
                fl = row.get("flux", {})
                fe = "  ".join("%.1e %.1e %.1e %.1e" % tuple(row["fields"][ts][k] for k in
                                                         ("u_L2", "u_H1", "p_L2", "th_L2"))
                               for ts in tsnap) if "fields" in row else ""
                print(f"{n:4d} {fl.get('L2', 0):9.2e} {fl.get('Linf', 0):9.2e} {sc['Fmax']:9.5f} "
                      f"{sc['tmax']:8.3f} {sc['intF']:9.5f}  {fe}")
            # rzędy z kolejnych par (błąd wzgl. odniesienia)
            nn = sorted(n for n in sol if n != nref)
            for k in range(len(nn) - 1):
                n1, n2 = nn[k], nn[k + 1]
                r = np.log(n2 / n1)
                e1, e2 = oc["space"][n1], oc["space"][n2]
                ords = {"F_L2": np.log(e1["flux"]["L2"] / e2["flux"]["L2"]) / r,
                        "F_Linf": np.log(e1["flux"]["Linf"] / e2["flux"]["Linf"]) / r}
                for ts in tsnap:
                    for key in ("u_L2", "u_H1", "p_L2", "th_L2"):
                        ords[f"{key}@{ts:g}"] = np.log(e1["fields"][ts][key] / e2["fields"][ts][key]) / r
                oc["space"][f"order_{n1}_{n2}"] = ords
                print(f"  rząd {n1}->{n2}: " + ", ".join(f"{k}={v:.2f}" for k, v in ords.items()))
            # GCI na trzech najdrobniejszych
            n3 = sorted(sol)[-3:]
            if len(n3) == 3:
                h = tuple(1.0 / n for n in n3[::-1])
                for key in ("Fmax", "tmax", "intF"):
                    g = celik(h, tuple(oc["space"][n]["scal"][key] for n in n3[::-1]))
                    oc["space"][f"gci_{key}"] = g
                    print(f"  GCI {key} (n={n3}): p={g['p']:.2f}, ext={g['ext']:.6f}, "
                          f"GCI_fine={100 * g['gci']:.3f}%, monotoniczna={g['monotone']}")
        # ---------------- czas ----------------
        solt = {N: load(a.dir, case, a.time_n, N, a.scheme) for N in Ns}
        solt = {N: s for N, s in solt.items() if s is not None}
        if len(solt) >= 2:
            Nref = max(solt)
            R = solt[Nref]
            tsnap = [float(x) for x in R["tsnap"]]
            print(f"\n=== {case}: krok czasowy (n={a.time_n}), odniesienie N={Nref} ===")
            for N in sorted(solt):
                S = solt[N]
                row = dict(scal=scalars(S["t"], S["F"]))
                if N != Nref:
                    # porównanie w chwilach wspólnych z siatką czasu N
                    k = np.arange(Nref // N - 1, Nref, Nref // N)
                    row["flux"] = flux_metrics(S["t"], S["F"], R["t"][k], R["F"][k])
                    row["fields"] = {ts: field_errors(a.time_n, S[f"x_{ts:g}"], S[f"th_{ts:g}"],
                                                      a.time_n, R[f"x_{ts:g}"], R[f"th_{ts:g}"])
                                     for ts in tsnap}
                oc["time"][N] = row
                sc, fl = row["scal"], row.get("flux", {})
                fe = "  ".join("%.1e %.1e %.1e %.1e" % tuple(row["fields"][ts][k] for k in
                                                         ("u_L2", "u_H1", "p_L2", "th_L2"))
                               for ts in tsnap) if "fields" in row else ""
                print(f"{N:5d} {fl.get('L2', 0):9.2e} {fl.get('Linf', 0):9.2e} {sc['Fmax']:9.5f} "
                      f"{sc['tmax']:8.3f} {sc['intF']:9.5f}  {fe}")
            NN = sorted(N for N in solt if N != Nref)
            for k in range(len(NN) - 1):
                N1, N2 = NN[k], NN[k + 1]
                r = np.log(N2 / N1)
                e1, e2 = oc["time"][N1], oc["time"][N2]
                ords = {"F_L2": np.log(e1["flux"]["L2"] / e2["flux"]["L2"]) / r,
                        "F_Linf": np.log(e1["flux"]["Linf"] / e2["flux"]["Linf"]) / r}
                for ts in tsnap:
                    for key in ("u_L2", "p_L2", "th_L2"):
                        ords[f"{key}@{ts:g}"] = np.log(e1["fields"][ts][key] / e2["fields"][ts][key]) / r
                oc["time"][f"order_{N1}_{N2}"] = ords
                print(f"  rząd {N1}->{N2}: " + ", ".join(f"{k}={v:.2f}" for k, v in ords.items()))
            N3 = sorted(solt)[-3:]
            if len(N3) == 3:
                h = tuple(100.0 / N for N in N3[::-1])
                for key in ("Fmax", "tmax", "intF"):
                    g = celik(h, tuple(oc["time"][N]["scal"][key] for N in N3[::-1]))
                    oc["time"][f"gci_{key}"] = g
                    print(f"  GCI {key} (N={N3}): p={g['p']:.2f}, ext={g['ext']:.6f}, "
                          f"GCI_fine={100 * g['gci']:.3f}%, monotoniczna={g['monotone']}")
    with open(os.path.join(a.dir, "verify_summary.json"), "w") as fh:
        json.dump(out, fh, indent=1, default=lambda o: float(o) if np.isscalar(o) else str(o))


if __name__ == "__main__":
    main()
