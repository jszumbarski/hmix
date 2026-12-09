"""Rysunki do §5.4–5.5: parametryzacje sterowania (fig_param.pdf) i SVD jakobianu (fig_svd.pdf).

  python scripts/fig_param_svd.py --res results/opt --svd results/svd --outdir ../article
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from hmix.controls import P_smooth, P_step

TAG = "_n8_bdf2N500_lbfgsb_disc"


def setup():
    from hmix import figstyle as fs
    return fs.setup()


def mosaic(plt, layout, height):
    from hmix import figstyle as fs
    fig, d = plt.subplot_mosaic(layout, figsize=(fs.TEXTWIDTH, height), layout="constrained")
    return fig, [d[k] for k in sorted(d)]


def J(res, name):
    f = os.path.join(res, name + ".json")
    return json.load(open(f)) if os.path.exists(f) else None


def P(res, name):
    d = np.load(os.path.join(res, name + ".npz"))
    return np.concatenate([[0.0], d["t"]]), np.concatenate([[0.0], d["P"]])


def title(ax, s):
    ax.set_title(s, loc="left", pad=3)


def fig_param(res, out):
    plt = setup()
    fig, ax = mosaic(plt, [["a", "b"], ["c", "c"]], 4.1)
    Ts = [0.5, 1, 2, 4]
    # (a) błąd rekonstrukcji vs liczba zmiennych: smooth / step, pwc i pwl
    a = ax[0]
    for case, mk, col in (("smooth", "o", "C0"), ("step", "s", "C3")):
        for kind, ls in (("pwc", "-"), ("pwl", "--")):
            xs, ys = [], []
            for T in Ts:
                j = J(res, f"{case}_none_{kind}{T:g}{TAG}")
                if j:
                    xs.append(100 / T); ys.append(100 * j["P_err_rel_L2"])
            if xs:
                a.loglog(xs, ys, ls=ls, marker=mk, color=col, mfc="none" if kind == "pwl" else col,
                         label=f"{case}, {kind}")
        jf = J(res, f"{case}_none_full{TAG}")
        if jf:
            a.loglog([500], [100 * jf["P_err_rel_L2"]], marker="*", ms=8, color=col, ls="none")
    from matplotlib.ticker import FixedLocator, FixedFormatter, NullLocator
    a.xaxis.set_major_locator(FixedLocator([25, 50, 100, 200, 500]))
    a.xaxis.set_major_formatter(FixedFormatter(["25", "50", "100", "200", "500"]))
    a.xaxis.set_minor_locator(NullLocator())
    a.set_xlabel("number of control variables"); a.set_ylabel(r"$\|P-P_\ast\|/\|P_\ast\|$ [%]")
    a.legend(loc="lower right")
    title(a, "(a)")
    # (b) step: J/J0 dla siatki zgodnej i przesuniętej o Ts/2
    b = ax[1]
    for sfx, lab, col, mk in (("", "aligned", "C0", "o"), ("+half", r"shifted by $T_s/2$", "C3", "s")):
        xs, ys = [], []
        for T in Ts:
            nm = f"step_none_pwc{T:g}" + (f"+{T / 2:g}" if sfx else "") + TAG
            j = J(res, nm)
            if j:
                xs.append(T); ys.append(max(j["Jrel"], 1e-13))
        b.loglog(xs, ys, marker=mk, color=col, label=lab)
    b.xaxis.set_major_locator(FixedLocator(Ts))
    b.xaxis.set_major_formatter(FixedFormatter([f"{x:g}" for x in Ts]))
    b.xaxis.set_minor_locator(NullLocator())
    b.set_xlabel(r"switching period $T_s$"); b.set_ylabel(r"$J/J_0$")
    b.legend(loc="lower left")
    title(b, "(b) discontinuous target")
    # (c) przebiegi P dla Ts=4: zgodna i przesunięta
    c = ax[2]
    t = np.linspace(0, 100, 2001)
    from hmix import figstyle as fs
    c.plot(t, P_step(t), label=r"$P_\ast$", **fs.PSTAR_STYLE)
    for nm, col, lab in ((f"step_none_pwc4{TAG}", "C0", "aligned"),
                         (f"step_none_pwc4+2{TAG}", "C3", "shifted")):
        if os.path.exists(os.path.join(res, nm + ".npz")):
            tt, PP = P(res, nm)
            c.step(tt, PP, where="post", color=col, lw=0.9, label=lab)
    c.set_xlim(0, 80); c.set_xlabel(r"$t$"); c.set_ylabel(r"$P(t)$")
    c.legend(loc="upper right")
    title(c, r"(c) $T_s=4$")
    fig.savefig(out)


def fig_svd(svd, res, out, flux=None):
    """SVD jakobianu G = dF/dP (n=8, N=500, w P = P*): trzy grupy kierunków."""
    plt = setup()
    from hmix import figstyle as fs
    fig, ax = mosaic(plt, [["a", "b"], ["c", "d"]], 4.3)
    t = 0.2 * np.arange(1, 501)
    K1, K2 = 390, 434                      # granice grup (i)/(ii)/(iii)
    GC = ("C0", "C1", "C3")
    GL = (r"(i) $k<390$", r"(ii) $390\leq k<434$", r"(iii) $k\geq434$")
    rep = {}
    for case, col in (("smooth", "0.55"), ("step", "k")):
        d = np.load(os.path.join(svd, f"svd_TRUE_{case}_n8_bdf2N500.npz"))
        s = d["sig"]; Vt = d["Vt"]; G = d["S"]
        ax[0].semilogy(np.arange(len(s)), s / s[0], color=col, lw=1.0,
                       label=fs.CASE_TITLE[case])
        sens = np.linalg.norm(G, axis=0)
        ax[3].plot(t, sens / sens.max(), color=col, label=r"$\|\mathsf{G}\boldsymbol{e}_n\|$, " + ("disc." if case == "step" else case))
        if case != "step":
            continue
        # (b) lokalizacja w czasie: gęstość energii wektorów v_k każdej grupy
        for g, (a, b) in enumerate(((0, K1), (K1, K2), (K2, len(s)))):
            w = (Vt[a:b] ** 2).sum(0) / (b - a)
            ax[1].plot(t, w / 0.2, color=GC[g], lw=1.0, label=GL[g])
        # (c) błąd rekonstrukcji bez regularyzacji rozłożony na grupy
        dd = np.load(os.path.join(res, f"step_none_full{TAG}.npz"))
        e = dd["P"] - P_step(dd["t"])
        c = Vt @ e
        tot = np.sum(e ** 2)
        for g, (a, b) in enumerate(((0, K1), (K1, K2), (K2, len(s)))):
            eg = Vt[a:b].T @ c[a:b]
            fr = float(np.sum(c[a:b] ** 2) / tot)
            rep[f"err_group{g + 1}"] = fr
            ax[2].plot(t, eg, color=GC[g], lw=0.9, label=GL[g] + f": {100 * fr:.0f}%")
        rep["k_first_below_1e-6"] = int(np.where(s / s[0] < 1e-6)[0][0])
    for k in (K1, K2):
        ax[0].axvline(k, color="0.5", ls=":", lw=0.8)
    ax[0].text(190, 3e-9, "(i)", ha="center"); ax[0].text(412, 3e-9, "(ii)", ha="center")
    ax[0].text(468, 3e-9, "(iii)", ha="center")
    ax[0].set_ylim(1e-17, 3); ax[0].set_xlim(0, 500)
    ax[0].set_xlabel(r"$k$"); ax[0].set_ylabel(r"$\sigma_k/\sigma_0$"); ax[0].legend(loc="lower left")
    title(ax[0], "(a) singular values")
    for a_ in (ax[1], ax[2], ax[3]):
        for a, b in ((16, 24), (48, 60)):          # impulsy P* (cel nieciągły)
            a_.axvspan(a, b, color="0.92", lw=0, zorder=0)
        a_.set_xlim(0, 100); a_.set_xlabel(r"$t$")
    ax[1].set_ylabel("mean energy density of $v_k(t)$")
    ax[1].set_yscale("log"); ax[1].set_ylim(1e-4, 1e1)
    ax[1].legend(loc="upper center", ncol=1)
    title(ax[1], "(b) time localisation of the groups")
    ax[2].set_ylabel(r"component of $P-P_\ast$")
    ax[2].set_ylim(-2.3, 3.4); ax[2].legend(loc="upper center", ncol=1)
    title(ax[2], "(c) reconstruction error by group")
    if flux is not None:
        tf, Ff = flux
        ax[3].plot(tf, Ff / Ff.max(), color="C2", ls="--", lw=1.0, label=r"target $Q_{\mathrm{d}}$, disc.")
    ax[3].set_ylim(0, 1.45)
    ax[3].set_xlabel(r"$t$"); ax[3].set_ylabel("normalised")
    ax[3].legend(loc="upper center", ncol=2, columnspacing=1.0)
    title(ax[3], "(d) sensitivity and target flux")
    fig.savefig(out)
    return rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", default=os.path.join(os.environ.get("HMIX_RESULTS", "results"), "opt"))
    ap.add_argument("--svd", default=os.path.join(os.environ.get("HMIX_RESULTS", "results"), "svd"))
    ap.add_argument("--outdir", default=".")
    ap.add_argument("--flux", default=None, help="plik celu Q_step_*.npz (t, Q) do panelu (d)")
    a = ap.parse_args()
    fig_param(a.res, os.path.join(a.outdir, "fig_param.pdf"))
    flux = None
    if a.flux and os.path.exists(a.flux):
        d = np.load(a.flux); flux = (d["t"], d["Q"])
    print(json.dumps(fig_svd(a.svd, a.res, os.path.join(a.outdir, "fig_svd.pdf"), flux)))


if __name__ == "__main__":
    main()
