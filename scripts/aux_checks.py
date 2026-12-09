"""Etap 11: obliczenia uzupełniające do wersji po recenzji (7.12.2026).

  python scripts/aux_checks.py gc_dt        # tablica 3: |g_c - g_d| / |g_d| dla kilku Δt (n=8, T=40)  ~1 h
  python scripts/aux_checks.py pwc_best     # §5.6: najlepsze przybliżenie pwc (Ts=0.5, 1) i jego J/J0     ~3 min
  python scripts/aux_checks.py theta        # §4.1: zakres stężenia theta (n=13, N=1000)                  ~15 min
  python scripts/aux_checks.py steady       # §4.4: przepływ ustalony dla P=4 na siatkach 8,13,18,26,36  ~10 min
  python scripts/aux_checks.py all

Wyniki: results/aux/<nazwa>.json (oraz wydruk na ekran).
"""
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
import scipy.sparse.linalg as spla

from hmix.common import RESULTS, make_target
from hmix.controls import P_smooth, P_step
from hmix.parametrization import make_param
from hmix.solver import HMixer

OUT = os.path.join(RESULTS, "aux")


def save(name, obj):
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, name + ".json"), "w") as f:
        json.dump(obj, f, indent=1)
    print(f"-> {os.path.join(OUT, name + '.json')}", flush=True)


def gc_dt():
    """Gradient ciągły vs dyskretny dla N = 50, 100, 200, 400 (Δt = 0.8 ... 0.1), BE i BDF2."""
    res = []
    for scheme in ("be", "bdf2"):
        for N in (50, 100, 200, 400):
            pb = HMixer(n=8, T=40.0, N=N, scheme=scheme, adjoint="discrete")
            t = pb.t
            Q, _ = pb.forward(P_smooth(t * 100 / 40.0), keep=False)   # cel: P* ściśnięte do T=40
            P0 = 1.0 + 0.5 * np.sin(2 * np.pi * t / 6.0)
            F, st = pb.forward(P0)
            pb.adjoint_mode = "discrete"
            gd = pb.gradient(st, F, Q)
            pb.adjoint_mode = "continuous"
            gc = pb.gradient(st, F, Q)
            rng = np.random.default_rng(0)
            d = rng.standard_normal(N)
            loc = np.exp(-(t - 15) ** 2 / 2)
            con = np.ones(N)
            r = dict(scheme=scheme, N=N, dt=40 / N,
                     rel=float(np.linalg.norm(gc - gd) / np.linalg.norm(gd)),
                     dir_random_localised_constant=[float(abs((gc - gd) @ v) / abs(gd @ v))
                                                    for v in (d, loc, con)])
            print(r, flush=True)
            res.append(r)
    save("gc_dt", res)


def pwc_best():
    """Rzut L2 gładkiego P* na przestrzenie pwc (siatka n=8, N=500, BDF2) i J/J0 tego rzutu."""
    Q, Pt = make_target("smooth", 8, 100.0, 500, scheme="bdf2")
    pb = HMixer(n=8, T=100.0, N=500, scheme="bdf2")
    t, dt = pb.t, pb.dt
    J = lambda F: 0.5 * dt * np.sum((F - Q) ** 2)
    F0, _ = pb.forward(np.zeros(500), keep=False)
    J0 = J(F0)
    res = []
    for Ts in (0.5, 1.0, 2.0, 4.0):
        Phi = make_param(f"pwc:{Ts:g}", t, dt)
        z = np.linalg.solve((Phi.T @ Phi).toarray(), Phi.T @ Pt)
        Pp = Phi @ z
        F, _ = pb.forward(Pp, keep=False)
        r = dict(Ts=Ts, err_rel_L2=float(np.linalg.norm(Pp - Pt) / np.linalg.norm(Pt)),
                 Jrel=float(J(F) / J0))
        print(r, flush=True)
        res.append(r)
    save("pwc_best", res)


def theta():
    """Zakres theta w całym przebiegu (n=13, N=1000) i miejsce/czas maksimum."""
    res = {}
    for case, f in (("step", P_step), ("smooth", P_smooth)):
        pb = HMixer(n=13, T=100.0, N=1000, scheme="bdf2")
        t = pb.t
        _, (X, TH) = pb.forward(f(t), keep=True)
        TH = np.array(TH[1:])
        del X
        mx = TH.max(axis=1)
        i = int(mx.argmax())
        j = int(TH[i].argmax())
        k1 = np.searchsorted(t, 1.0)
        res[case] = dict(min=float(TH.min()), max=float(TH.max()), t_of_max=float(t[i]),
                         x_of_max=[float(v) for v in pb.mesh.X2[j]],
                         max_for_t_ge_1=float(TH[k1:].max()))
        print(case, res[case], flush=True)
        del TH
    save("theta_bounds", res)


def steady():
    """Przepływ ustalony dla P=4 (oraz P=0): strumień F i natężenia przez S3, S4."""
    res = []
    for n in (8, 13, 18, 26, 36):
        t0 = time.time()
        pb = HMixer(n=n, N=10, scheme="bdf2", inflow="poiseuille")
        for P in (0.0, 4.0):
            x = pb.steady_state(P)
            S = (pb.D * pb.K + pb.fem.conv(x[:pb.N2], x[pb.N2:2 * pb.N2])).tocsr()
            Sff, Sfd = pb._split(S, pb.ft, pb.th_dir_idx)
            th = np.zeros(pb.N2)
            th[pb.th_dir_idx] = pb.th_dir_val
            th[pb.ft] = spla.spsolve(Sff.tocsc(), -Sfd @ pb.th_dir_val)
            r = dict(n=n, P=P, F=float(pb.flux_S4(x, th)),
                     Q4=float(x[:pb.N2] @ pb.fem.bvec("S4")), Q3=float(x[:pb.N2] @ pb.fem.bvec("S3")),
                     seconds=round(time.time() - t0, 1))
            print(r, flush=True)
            res.append(r)
    save("steady_P4", res)


if __name__ == "__main__":
    jobs = dict(gc_dt=gc_dt, pwc_best=pwc_best, theta=theta, steady=steady)
    sel = sys.argv[1:] or ["all"]
    for name in (jobs if sel == ["all"] else sel):
        print(f"===== {name}  {time.ctime()} =====", flush=True)
        jobs[name]()
