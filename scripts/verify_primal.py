"""Przebiegi prymalne do weryfikacji (zbieżność po siatce i po kroku czasowym).

Zapisuje F(t) oraz pola (u, p, theta) w chwilach --tsnap dla P* smooth i step.
  python scripts/verify_primal.py --space 8,13,18,26 --Nspace 1000 --time-n 13 --Ntime 250,500,1000,2000,4000
Wyniki: results/verify/{case}_n{n}_N{N}_{scheme}.npz  (pomija istniejące)
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from hmix.common import RESULTS, run_parallel
from hmix.controls import P_smooth, P_step


def fname(od, j):
    return os.path.join(od, f"{j['case']}_n{j['n']}_N{j['N']}_{j['scheme']}.npz")


def one(j):
    from hmix.solver import HMixer
    fn = fname(j["od"], j)
    if os.path.exists(fn):
        return fn
    t0 = time.time()
    pb = HMixer(n=j["n"], T=100.0, N=j["N"], scheme=j["scheme"])
    P = {"smooth": P_smooth, "step": P_step}[j["case"]](pb.t)
    steps = [int(round(ts / pb.dt)) for ts in j["tsnap"]]
    F, _ = pb.forward(P, keep=False, snap=steps)
    out = dict(t=pb.t, F=F, P=P, tsnap=np.array(j["tsnap"]), wall=time.time() - t0)
    for ts, k in zip(j["tsnap"], steps):
        x, th = pb.snapshots[k]
        out[f"x_{ts:g}"], out[f"th_{ts:g}"] = x, th
    np.savez(fn + ".tmp.npz", **out)
    os.replace(fn + ".tmp.npz", fn)
    print(f"{os.path.basename(fn)}: {time.time() - t0:.0f} s", flush=True)
    return fn


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--space", default="8,13,18,26")
    ap.add_argument("--Nspace", type=int, default=1000)
    ap.add_argument("--time-n", type=int, default=13)
    ap.add_argument("--Ntime", default="250,500,1000,2000,4000")
    ap.add_argument("--scheme", default="bdf2")
    ap.add_argument("--tsnap", default="20,54,100")
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    od = os.path.join(RESULTS, "verify")
    os.makedirs(od, exist_ok=True)
    ts = [float(x) for x in a.tsnap.split(",")]
    jobs = set()
    for c in ("smooth", "step"):
        for n in a.space.split(","):
            jobs.add((c, int(n), a.Nspace))
        for N in a.Ntime.split(","):
            jobs.add((c, a.time_n, int(N)))
    jobs = [dict(case=c, n=n, N=N, scheme=a.scheme, tsnap=ts, od=od) for c, n, N in jobs]
    jobs.sort(key=lambda j: -(j["n"] ** 2.3) * j["N"])          # najdłuższe najpierw
    run_parallel(one, jobs, a.workers, fresh=True)


if __name__ == "__main__":
    main()
