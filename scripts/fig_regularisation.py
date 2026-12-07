"""Rysunki do podrozdziałów o regularyzacji (dane bez szumu) i danych zaszumionych.

Czyta wyniki skanów (etapy 3 i 6) z katalogu results/opt i tworzy dwa rysunki:
  fig_regularisation.pdf - dane z tej samej siatki (n_data = n), L2/H1/TV, gamma = 1e-6..1e-2
  fig_noise.pdf          - dane z siatki n_data (np. 18), bez szumu i z szumem 1%

  python scripts/fig_regularisation.py --res results/opt --n 8 --nd 18 --outdir ../article
"""
import argparse
import glob
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from hmix.controls import P_smooth, P_step

PSTAR = {"smooth": P_smooth, "step": P_step}
REGS = ("L2", "H1", "TV")
COL = {"L2": "C2", "H1": "C0", "TV": "C3", "none": "k"}
MRK = {"L2": "s", "H1": "o", "TV": "^"}
BEST = {"smooth": "H1", "step": "TV"}
SCHEME, NSTEP = "bdf2", 500                     # ustawiane z linii poleceń          # regularyzacja dopasowana do klasy sterowania


def collect(res, case, n, nd=None, noise=0.0):
    """Zwraca {reg: [(gamma, json, npz_path), ...]} dla wariantu full, L-BFGS-B, adjoint dyskretny."""
    out = {}
    for fj in glob.glob(os.path.join(res, f"{case}_*_full_n{n}_*lbfgsb_disc.json")):
        j = json.load(open(fj))
        if j.get("tag") or j.get("scheme", "be") != SCHEME or j.get("N") != NSTEP or j.get("method") != "lbfgsb":
            continue
        if (j.get("n_data") or n) != (nd or n) or abs(j.get("noise", 0.0) - noise) > 1e-12:
            continue
        out.setdefault(j["reg"], []).append((j["gamma"], j, fj[:-5] + ".npz"))
    for v in out.values():
        v.sort(key=lambda r: r[0])
    return out


def load_P(path):
    d = np.load(path)
    t = np.concatenate([[0.0], d["t"]])
    return t, np.concatenate([[0.0], d["P"]]), d


def setup():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "cm", "font.size": 8.5,
                         "axes.linewidth": 0.6, "lines.linewidth": 1.1, "lines.markersize": 3.5,
                         "legend.fontsize": 7.5, "legend.frameon": False})
    return plt


def label(ax, s):
    ax.set_title(s, loc="left", fontsize=8.5, pad=3)


def plain_log_y(ax):
    from matplotlib.ticker import FuncFormatter, LogLocator
    ax.yaxis.set_major_locator(LogLocator(subs=(1, 2, 3, 5)))
    ax.yaxis.set_minor_formatter(FuncFormatter(lambda v, p: ""))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, p: f"{v:g}"))


def fig_regularisation(res, n, out):
    plt = setup()
    fig, ax = plt.subplots(2, 3, figsize=(6.5, 4.3))
    for i, case in enumerate(("smooth", "step")):
        data = collect(res, case, n)
        none = data["none"][0][1]
        a = ax[i, 0]
        for r in REGS:
            g = [x[0] for x in data[r]]
            e = [100 * x[1]["P_err_rel_L2"] for x in data[r]]
            a.loglog(g, e, marker=MRK[r], color=COL[r], label=r)
        a.axhline(100 * none["P_err_rel_L2"], color="k", ls="--", lw=0.8, label="none")
        a.set_xlabel(r"$\gamma$"); a.set_ylabel(r"$\|P-P_\ast\|/\|P_\ast\|$ [%]")
        a = ax[i, 1]
        for r in REGS:
            J = [x[1]["Jrel"] for x in data[r]]
            tv = [x[1]["rough"]["TV"] for x in data[r]]
            a.semilogx(J, tv, marker=MRK[r], color=COL[r], label=r)
        a.semilogx([none["Jrel"]], [none["rough"]["TV"]], "k*", ms=6, label="none")
        a.axhline(TV_true(case), color="0.5", lw=0.7, ls=":")
        a.set_xlabel(r"$J/J_0$"); a.set_ylabel(r"$\mathrm{TV}(P)$")
        plain_log_y(ax[i, 0])
        a = ax[i, 2]
        t, P0, _ = load_P(data["none"][0][2])
        a.plot(t, P0 - PSTAR[case](t), color="k", lw=0.7)
        rb = BEST[case]
        g, j, p = data[rb][0]                          # najmniejsza gamma
        t, Pr, _ = load_P(p)
        a.plot(t, Pr - PSTAR[case](t), color=COL[rb], lw=1.0, ls="--")
        a.text(0.97, 0.06, rf"{rb}, $\gamma=10^{{{int(round(np.log10(g)))}}}$", color=COL[rb],
               transform=a.transAxes, ha="right")
        a.set_xlim(0, 100); a.set_xlabel(r"$t$"); a.set_ylabel(r"$P(t)-P_\ast(t)$")
        for k, x in enumerate(ax[i]):
            x.grid(alpha=0.3, lw=0.4)
            label(x, "(%s) %s" % ("abcdef"[3 * i + k], "smooth" if case == "smooth" else "discontinuous"))
    h, l = ax[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=4)
    fig.tight_layout(pad=0.3, h_pad=0.8, w_pad=0.8, rect=(0, 0, 1, 0.94))
    fig.savefig(out)


def TV_true(case):
    t = np.linspace(0, 100, 200001)
    return np.abs(np.diff(PSTAR[case](t))).sum()


def fig_noise(res, n, nd, out, gsel=1e-5):
    plt = setup()
    fig, ax = plt.subplots(2, 3, figsize=(6.5, 4.3))
    report = {}
    for i, case in enumerate(("smooth", "step")):
        clean = collect(res, case, n, nd, 0.0)
        noisy = collect(res, case, n, nd, 0.01)
        # poziom szumu: delta^2 = J(Q_szum - Q_czysty)/J0
        _, _, dn = load_P(noisy["none"][0][2])
        _, _, dc = load_P(clean["none"][0][2])
        J0 = noisy["none"][0][1]["J0"]
        dt = float(dn["t"][1] - dn["t"][0])
        delta2 = 0.5 * dt * np.sum((dn["Q"] - dc["Q"]) ** 2) / J0
        rep = report.setdefault(case, {"delta2": delta2})
        a, b = ax[i, 0], ax[i, 1]
        for r in ("H1", "TV"):
            for dat, ls, mfc, tag in ((noisy, "-", None, "1%"), (clean, ":", "none", "0%")):
                g = [x[0] for x in dat[r]]
                a.loglog(g, [100 * x[1]["P_err_rel_L2"] for x in dat[r]], ls=ls, marker=MRK[r],
                         color=COL[r], mfc=mfc, label=f"{r}, noise {tag}")
                if dat is noisy:
                    b.semilogx(g, [1e3 * x[1]["Jrel"] for x in dat[r]], marker=MRK[r], color=COL[r], label=r)
            # zasada rozbieżności: największa gamma z J <= delta^2
            ok = [x for x in noisy[r] if x[1]["Jrel"] <= delta2]
            if ok:
                gd, jd, _ = ok[-1]
                rep[r] = dict(gamma_dp=gd, err_dp=jd["P_err_rel_L2"])
                a.plot([gd], [100 * jd["P_err_rel_L2"]], "o", ms=8, mfc="none", mec=COL[r], mew=0.9)
            best = min(noisy[r], key=lambda x: x[1]["P_err_rel_L2"])
            rep[r + "_best"] = dict(gamma=best[0], err=best[1]["P_err_rel_L2"])
        nn = noisy["none"][0][1]
        rep["none"] = dict(err=nn["P_err_rel_L2"], J=nn["Jrel"], TV=nn["rough"]["TV"])
        a.axhline(100 * nn["P_err_rel_L2"], color="k", ls="--", lw=0.8, label="none, noise 1%")
        a.set_xlabel(r"$\gamma$"); a.set_ylabel(r"$\|P-P_\ast\|/\|P_\ast\|$ [%]")
        b.axhline(1e3 * delta2, color="0.4", ls="-.", lw=0.8)
        b.text(1.1e-6, 1e3 * delta2 + 0.04, r"$\delta^2$", color="0.3", va="bottom")
        b.axhline(1e3 * nn["Jrel"], color="k", ls="--", lw=0.8)
        b.set_xlabel(r"$\gamma$"); b.set_ylabel(r"$10^3\,J/J_0$")
        plain_log_y(a)
        c = ax[i, 2]
        t, Pn, _ = load_P(noisy["none"][0][2])
        c.plot(t, Pn, color="k", lw=0.5)
        c.plot(t, PSTAR[case](t), color="0.55", lw=2.0, label=r"$P_\ast$")
        rb = BEST[case]
        g, j, p = min(noisy[rb], key=lambda x: abs(np.log(x[0] / gsel)))
        t, Pr, _ = load_P(p)
        c.plot(t, Pr, color=COL[rb], lw=1.0, ls="--")
        c.text(0.04, 0.92, rf"{rb}, $\gamma=10^{{{int(round(np.log10(g)))}}}$", color=COL[rb],
               transform=c.transAxes, ha="left", va="top")
        c.set_xlim(0, 100); c.set_xlabel(r"$t$"); c.set_ylabel(r"$P(t)$")
        for k, x in enumerate(ax[i]):
            x.grid(alpha=0.3, lw=0.4)
            label(x, "(%s) %s" % ("abcdef"[3 * i + k], "smooth" if case == "smooth" else "discontinuous"))
    h, l = ax[0, 0].get_legend_handles_labels()
    h2, l2 = ax[0, 2].get_legend_handles_labels()
    fig.legend(h + h2, l + l2, loc="upper center", ncol=6)
    fig.tight_layout(pad=0.3, h_pad=0.8, w_pad=0.8, rect=(0, 0, 1, 0.94))
    fig.savefig(out)
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", default=os.path.join(os.environ.get("HMIX_RESULTS", "results"), "opt"))
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--nd", type=int, default=18)
    ap.add_argument("--outdir", default=".")
    ap.add_argument("--scheme", default="bdf2")
    ap.add_argument("--N", type=int, default=500)
    a = ap.parse_args()
    global SCHEME, NSTEP
    SCHEME, NSTEP = a.scheme, a.N
    fig_regularisation(a.res, a.n, os.path.join(a.outdir, "fig_regularisation.pdf"))
    rep = fig_noise(a.res, a.n, a.nd, os.path.join(a.outdir, "fig_noise.pdf"))
    for c in ("smooth", "step"):
        print(c, "TV(P*) =", round(TV_true(c), 2), json.dumps(rep[c], default=float))


if __name__ == "__main__":
    main()
