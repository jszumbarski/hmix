"""Zbieżność siatkowa i czasowa odpowiedzi Q(t) dla P*(t).

  python scripts/mesh_convergence.py --n 8,13,18 --N 250,500,1000
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from hmix.common import RESULTS, run_parallel, physical_cores
from hmix.controls import P_smooth, P_step


def one(job):
    from hmix.solver import HMixer
    pb = HMixer(n=job["n"], T=100.0, N=job["N"], scheme=job["scheme"])
    P = {"smooth": P_smooth, "step": P_step}[job["case"]](pb.t)
    F, _ = pb.forward(P, keep=False)
    return dict(job, t=pb.t, F=F, info=pb.mesh.info())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", default="8,13,18")
    ap.add_argument("--N", default="500")
    ap.add_argument("--scheme", default="be")
    ap.add_argument("--workers", type=int, default=0)
    a = ap.parse_args()
    jobs = [dict(case=c, n=int(n), N=int(N), scheme=a.scheme) for c in ("smooth", "step")
            for n in a.n.split(",") for N in a.N.split(",")]
    res = run_parallel(one, jobs, a.workers or min(len(jobs), physical_cores()))
    od = os.path.join(RESULTS, f"convergence_{a.scheme}")
    os.makedirs(od, exist_ok=True)
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
    for k, case in enumerate(("smooth", "step")):
        rr = [r for r in res if r["case"] == case]
        ref = max(rr, key=lambda r: (r["n"], r["N"]))
        for r in rr:
            ax[k].plot(r["t"], r["F"], lw=1, label=f"n={r['n']}, N={r['N']}")
            Fi = np.interp(ref["t"], r["t"], r["F"])
            err = np.linalg.norm(Fi - ref["F"]) / np.linalg.norm(ref["F"])
            print(f"{case}: n={r['n']:3d} N={r['N']:5d}  max Q={r['F'].max():.5f}  "
                  f"błąd wzgl. vs (n={ref['n']},N={ref['N']}) = {err:.2e}   [{r['info']}]")
        ax[k].set_title(case); ax[k].legend(fontsize=7); ax[k].grid(alpha=.3)
        np.savez(os.path.join(od, f"conv_{case}.npz"),
                 **{f"n{r['n']}_N{r['N']}": r["F"] for r in rr})
    fig.tight_layout(); fig.savefig(os.path.join(od, "convergence.png"), dpi=130)


if __name__ == "__main__":
    main()
