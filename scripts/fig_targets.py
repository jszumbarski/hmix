"""Rys. 2 artykułu: sterowania P*(t) (gładkie, nieciągłe) i odpowiadające im strumienie F(t).

  python scripts/fig_targets.py --n 13 --N 1000 --scheme bdf2 --out ../article/fig_targets.pdf
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from hmix.common import make_target, run_parallel


def one(job):
    Q, P = make_target(job["case"], job["n"], 100.0, job["N"], scheme=job["scheme"])
    t = (100.0 / job["N"]) * np.arange(1, job["N"] + 1)
    return job["case"], t, P, Q


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=13)
    ap.add_argument("--N", type=int, default=1000)
    ap.add_argument("--scheme", default="bdf2")
    ap.add_argument("--out", default="fig_targets.pdf")
    ap.add_argument("--res", default=None,
                    help="katalog results/opt: Q wzięte z gotowych wyników (bez liczenia od nowa)")
    a = ap.parse_args()
    if a.res:
        from hmix.controls import P_smooth, P_step
        res = {}
        for c, Pf in (("smooth", P_smooth), ("step", P_step)):
            d = np.load(os.path.join(a.res, f"{c}_none_full_n{a.n}_{a.scheme}N{a.N}_lbfgsb_disc.npz"))
            res[c] = (d["t"], Pf(d["t"]), d["Q"])
    else:
        jobs = [dict(case=c, n=a.n, N=a.N, scheme=a.scheme) for c in ("smooth", "step")]
        res = {c: (t, P, Q) for c, t, P, Q in run_parallel(one, jobs, 2)}

    from hmix import figstyle as fs
    plt = fs.setup()
    fig, ax2 = fs.figure(2, 1, height_per_row=1.6)
    ax = ax2[:, 0]
    sty = {"smooth": dict(color="C0", ls="-", label="smooth"),
           "step": dict(color="C3", ls="--", label="discontinuous")}
    for c in ("smooth", "step"):
        t, P, Q = res[c]
        tt = np.concatenate([[0.0], t])
        ax[0].plot(tt, np.concatenate([[0.0], P]), **sty[c])
        ax[1].plot(tt, np.concatenate([[0.0], Q]), **sty[c])
    ax[0].set_ylabel(r"$P_\ast(t)$"); ax[1].set_ylabel(r"$F(t)$")
    for k, (x, lab) in enumerate(zip(ax, ("control pressure at $S_3$", "scalar flux at $S_4$"))):
        x.set_xlabel(r"$t$"); x.set_xlim(0, 100)
        fs.panel_title(x, k, lab)
    ax[0].legend(loc="upper right")
    fig.savefig(a.out)
    for c in ("smooth", "step"):
        t, P, Q = res[c]
        print(f"{c}: max F = {Q.max():.4f} przy t = {t[Q.argmax()]:.1f}, F(T) = {Q[-1]:.4f}")


if __name__ == "__main__":
    main()
