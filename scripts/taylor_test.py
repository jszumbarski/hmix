"""Test Taylora: |J(P+eps dP) - J(P) - eps g.dP| = O(eps^2) dla gradientu sprzężonego."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from hmix.solver import HMixer
from hmix.controls import P_smooth

n = int(sys.argv[1]) if len(sys.argv) > 1 else 4
scheme = sys.argv[2] if len(sys.argv) > 2 else "be"
print(f"schemat czasowy: {scheme}, siatka n={n}")
T, N = 40.0, 100
pass

for mode in ["discrete", "continuous"]:
    rng = np.random.default_rng(0)
    pb = HMixer(n=n, T=T, N=N, adjoint=mode, scheme=scheme)
    t = pb.t
    Q, _ = pb.forward(P_smooth(t * 2.5), keep=False)     # dane: P* ściśnięte do T=40
    P0 = 1.0 + 0.5 * np.sin(2 * np.pi * t / 15)
    F, st = pb.forward(P0)
    J0 = pb.objective(F, Q)
    g = pb.gradient(st, F, Q)
    print(f"\n=== adjoint = {mode},  J0 = {J0:.6e}")
    for name, dP in [("losowy", rng.standard_normal(N)),
                     ("garb t=15", np.exp(-((t - 15) / 2) ** 2)),
                     ("stała", np.ones(N))]:
        dJ = g @ dP
        print(f"  kierunek: {name:10s}  g.dP = {dJ:+.6e}")
        prev = None
        for eps in [1e-1, 1e-2, 1e-3, 1e-4]:
            Fe, _ = pb.forward(P0 + eps * dP, keep=False)
            Je = pb.objective(Fe, Q)
            fd = (Je - J0) / eps
            res = abs(Je - J0 - eps * dJ)
            rate = "" if prev is None else f"  rząd={np.log10(prev / res):.2f}"
            print(f"    eps={eps:.0e}  FD={fd:+.6e}  błąd wzgl.={abs(fd - dJ) / abs(dJ):.2e}{rate}")
            prev = res
