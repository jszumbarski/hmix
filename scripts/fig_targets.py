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
    a = ap.parse_args()
    jobs = [dict(case=c, n=a.n, N=a.N, scheme=a.scheme) for c in ("smooth", "step")]
    res = {c: (t, P, Q) for c, t, P, Q in run_parallel(one, jobs, 2)}

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "cm", "font.size": 9,
                         "axes.linewidth": 0.6, "lines.linewidth": 1.2})
    fig, ax = plt.subplots(1, 2, figsize=(6.3, 2.6))
    sty = {"smooth": dict(color="C0", ls="-", label="smooth"),
           "step": dict(color="C3", ls="--", label="discontinuous")}
    for c in ("smooth", "step"):
        t, P, Q = res[c]
        tt = np.concatenate([[0.0], t])
        ax[0].plot(tt, np.concatenate([[0.0], P]), **sty[c])
        ax[1].plot(tt, np.concatenate([[0.0], Q]), **sty[c])
    ax[0].set_ylabel(r"$P_\ast(t)$"); ax[1].set_ylabel(r"$F(t)$")
    for x, lab in zip(ax, ("(a)", "(b)")):
        x.set_xlabel(r"$t$"); x.set_xlim(0, 100); x.grid(alpha=0.3, lw=0.4)
        x.text(0.02, 0.93, lab, transform=x.transAxes, va="top")
    h, l = ax[0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, loc="upper center", ncol=2)
    fig.tight_layout(pad=0.3, w_pad=1.5, rect=(0, 0, 1, 0.9))
    fig.savefig(a.out)
    for c in ("smooth", "step"):
        t, P, Q = res[c]
        print(f"{c}: max F = {Q.max():.4f} przy t = {t[Q.argmax()]:.1f}, F(T) = {Q[-1]:.4f}")


if __name__ == "__main__":
    main()
