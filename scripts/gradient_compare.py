"""Porównanie dokładności gradientu: adjoint dyskretny (dokładny) vs ciągły, z członem ATC
(grad u)^T w i bez niego.

  python scripts/gradient_compare.py --n 8 --scheme bdf2 --T 40 --N 100
Miary względem gradientu dyskretnego g_d (dokładnego dla dyskretnego J):
  rel = |g - g_d| / |g_d|,  cos = (g . g_d)/(|g||g_d|),
  dla kierunku losowego i kierunku -g_d: błąd pochodnej kierunkowej wzgl. różnicy skończonej.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from hmix.solver import HMixer
from hmix.controls import P_smooth, P_step


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--scheme", default="bdf2")
    ap.add_argument("--T", type=float, default=40.0)
    ap.add_argument("--N", type=int, default=100)
    ap.add_argument("--case", default="smooth")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    Pf = {"smooth": P_smooth, "step": P_step}[a.case]
    res = {}
    pb = HMixer(n=a.n, T=a.T, N=a.N, scheme=a.scheme, adjoint="discrete")
    t = pb.t
    Q, _ = pb.forward(Pf(t * 100.0 / a.T), keep=False)
    P0 = 1.0 + 0.5 * np.sin(2 * np.pi * t / (0.15 * a.T))
    F, st = pb.forward(P0)
    J0 = pb.objective(F, Q)
    G = {}
    for mode in ("discrete", "continuous"):
        pb.adjoint_mode = mode
        for atc in (True, False):
            pb.atc = atc
            G[(mode, atc)] = pb.gradient(st, F, Q)
    pb.adjoint_mode, pb.atc = "discrete", True
    gd = G[("discrete", True)]
    rng = np.random.default_rng(0)
    dirs = {"random": rng.standard_normal(a.N), "descent": -gd / np.linalg.norm(gd) * np.sqrt(a.N)}
    fd = {}
    for name, d in dirs.items():                     # różnica centralna, eps małe
        eps = 1e-4
        Jp = pb.objective(pb.forward(P0 + eps * d, keep=False)[0], Q)
        Jm = pb.objective(pb.forward(P0 - eps * d, keep=False)[0], Q)
        fd[name] = (Jp - Jm) / (2 * eps)
    print(f"n={a.n} {a.scheme} T={a.T} N={a.N} case={a.case}  J0={J0:.4e}")
    print(f"{'adjoint':12s} {'ATC':4s} {'|g-gd|/|gd|':>12s} {'cos':>10s} "
          + " ".join(f"{'dd err '+k:>16s}" for k in dirs))
    for (mode, atc), g in G.items():
        rel = np.linalg.norm(g - gd) / np.linalg.norm(gd)
        cos = g @ gd / np.linalg.norm(g) / np.linalg.norm(gd)
        dd = {k: abs(g @ d - fd[k]) / abs(fd[k]) for k, d in dirs.items()}
        res[f"{mode}_{'atc' if atc else 'noatc'}"] = dict(rel=rel, cos=cos, dd=dd)
        print(f"{mode:12s} {str(atc):4s} {rel:12.3e} {cos:10.6f} "
              + " ".join(f"{dd[k]:16.3e}" for k in dirs))
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
