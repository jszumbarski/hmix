"""Rysunek do §5.1: rekonstrukcja sterowań P* na siatce produkcyjnej (etap 2).

Kolumny: smooth, step. Wiersze:
  (a,b) historia J/J0 w funkcji liczby ewaluacji (L-BFGS-B / MMA x adjoint dyskretny / ciągły),
  (c,d) sterowanie P(t) wobec P*(t) (L-BFGS-B, adjoint dyskretny),
  (e,f) F(t) - Q(t).
Historia z plików .log (obejmuje wznowienia z punktów kontrolnych; numeracja ewaluacji
jest sklejana).

  python scripts/fig_reconstruction.py --res results/opt --n 13 --out ../article/fig_reconstruction.pdf
"""
import argparse
import json
import os
import re
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from hmix.controls import P_smooth, P_step

PSTAR = {"smooth": P_smooth, "step": P_step}
VARIANTS = (("lbfgsb", "disc", "C0", "-", "L-BFGS-B, discrete"),
            ("lbfgsb", "cont", "C0", ":", "L-BFGS-B, continuous"),
            ("mma", "disc", "C3", "-", "MMA, discrete"),
            ("mma", "cont", "C3", ":", "MMA, continuous"))
LINE = re.compile(r"\[\s*(\d+)\]\s+f=\S+\s+J/J0=(\S+)")


def read_history(log):
    """Zwraca tablicę J/J0 po kolejnych ewaluacjach, sklejając segmenty po wznowieniu."""
    out = []
    if not os.path.exists(log):
        return np.array(out)
    for line in open(log):
        m = LINE.search(line)
        if m:
            out.append(float(m.group(2)))
    return np.array(out)


def name(case, n, scheme, N, method, adj):
    sfx = "" if (scheme == "be" and N == 500) else f"_{scheme}N{N}"
    return f"{case}_none_full_n{n}{sfx}_{method}_{adj}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", default=os.path.join(os.environ.get("HMIX_RESULTS", "results"), "opt"))
    ap.add_argument("--n", type=int, default=13)
    ap.add_argument("--scheme", default="bdf2")
    ap.add_argument("--N", type=int, default=1000)
    ap.add_argument("--out", default="fig_reconstruction.pdf")
    a = ap.parse_args()
    from hmix import figstyle as fs
    plt = fs.setup()
    fig, ax = fs.figure(3, 2, height_per_row=1.9)
    report = {}
    for c, case in enumerate(("smooth", "step")):
        a0, a1, a2 = ax[0, c], ax[1, c], ax[2, c]
        for method, adj, col, ls, lab in VARIANTS:
            nm = name(case, a.n, a.scheme, a.N, method, adj)
            h = read_history(os.path.join(a.res, nm + ".log"))
            if len(h):
                a0.semilogy(np.arange(1, len(h) + 1), np.minimum.accumulate(h), color=col, ls=ls,
                            label=lab)
            fj = os.path.join(a.res, nm + ".json")
            if os.path.exists(fj):
                j = json.load(open(fj))
                report[nm] = dict(Jrel=j["Jrel"], err=j.get("P_err_rel_L2"), nfev=j.get("nfev"),
                                  nlog=len(h))
        a0.set_xlabel("evaluations")
        a0.set_ylabel(r"$\min J/J_0$")
        nm = name(case, a.n, a.scheme, a.N, "lbfgsb", "disc")
        fz = os.path.join(a.res, nm + ".npz")
        if os.path.exists(fz):
            d = np.load(fz)
            t = np.concatenate([[0.0], d["t"]])
            P = np.concatenate([[0.0], d["P"]])
            a1.plot(t, PSTAR[case](t), label=r"$P_\ast$", **fs.PSTAR_STYLE)
            a1.plot(t, P, color="C0", lw=0.9, label="optimal (L-BFGS-B, discrete)")
            r = d["F"] - d["Q"]
            ex = int(np.floor(np.log10(np.abs(r).max())))
            a2.plot(d["t"], r / 10.0**ex, color="C0", lw=0.8)
            a2.set_ylabel(r"$(F-Q_{\mathrm{d}})\times10^{%d}$" % (-ex))
        a1.set_xlabel(r"$t$"); a1.set_ylabel(r"$P$"); a1.set_xlim(0, 100)
        a2.set_xlabel(r"$t$"); a2.set_xlim(0, 100)
        for r_, x in enumerate((a0, a1, a2)):
            fs.panel_title(x, 2 * r_ + c, fs.CASE_TITLE[case])
    h1, l1 = ax[0, 0].get_legend_handles_labels()
    h2, l2 = ax[1, 0].get_legend_handles_labels()
    fig.legend(h1 + h2, l1 + l2, loc="outside upper center", ncol=3)
    fig.savefig(a.out)
    for k, v in report.items():
        print(k, json.dumps(v))


if __name__ == "__main__":
    main()
