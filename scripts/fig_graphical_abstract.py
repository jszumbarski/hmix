"""Graficzny abstrakt (Elsevier: czytelny przy 13 x 5 cm; min. 1328 x 531 px).

  python scripts/fig_graphical_abstract.py --res results --opt results/opt --out graphical_abstract

Panel lewy: stężenie theta w kanale H podczas impulsu sterowania (t = 22) z liniami prądu,
oznaczenie sterowania P(t) na S3 i strumienia F(t) na S4.
Panel środkowy: P* (nieciągłe) i sterowanie odtworzone z danych zaszumionych (TV, gamma=1e-5).
Panel prawy: strumień zadany i uzyskany.
Zapisuje <out>.pdf (wektorowy) i <out>.png (600 dpi).
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from matplotlib.tri import Triangulation

from hmix.controls import P_step
from hmix.mesh import Mesh
from hmix import figstyle as fs

sys.path.insert(0, os.path.dirname(__file__))
from fig_snapshots import p2_subtri, streamlines, walls  # noqa: E402

CASE = "step_TV_g1e-05_full_n13_nd18_noise0.01_bdf2N1000_lbfgsb_disc.npz"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", default="results", help="katalog z snapshots_n13.npz")
    ap.add_argument("--opt", default="results/opt")
    ap.add_argument("--out", default="graphical_abstract")
    a = ap.parse_args()

    plt = fs.setup()
    plt.rcParams.update({"font.size": 7, "axes.labelsize": 7, "xtick.labelsize": 6,
                         "ytick.labelsize": 6, "legend.fontsize": 6})
    fig = plt.figure(figsize=(13 / 2.54, 5 / 2.54), constrained_layout=True)
    gs = fig.add_gridspec(1, 3, width_ratios=[2.1, 1, 1])
    ax0, ax1, ax2 = (fig.add_subplot(gs[0, i]) for i in range(3))

    # --- lewy panel: theta w t = 22 -------------------------------------------------------
    d = np.load(os.path.join(a.res, "snapshots_n13.npz"))
    dt = float(d["dt"]); s = int(round(22.0 / dt))
    mesh = Mesh(13)
    tri = Triangulation(mesh.X2[:, 0], mesh.X2[:, 1], p2_subtri(mesh.dofs2))
    ax0.tripcolor(tri, np.clip(d[f"th_{s}"], 0, 1), shading="gouraud", cmap="YlOrRd", vmin=0, vmax=1,
                  rasterized=True)
    streamlines(ax0, tri, d[f"ux_{s}"], d[f"uy_{s}"], "0.35", lw=0.25)
    walls(ax0, mesh)
    ax0.set_xlim(-0.6, 13.9); ax0.set_ylim(-0.2, 4.2); ax0.set_aspect("equal"); ax0.axis("off")
    kw = dict(fontsize=7, va="center")
    ax0.annotate("", xy=(12.9, 3.5), xytext=(12.05, 3.5), arrowprops=dict(arrowstyle="->", lw=0.8))
    ax0.text(13.0, 3.5, "$P(t)$", ha="left", color="C3", **kw)
    ax0.annotate("", xy=(12.9, 0.5), xytext=(12.05, 0.5), arrowprops=dict(arrowstyle="->", lw=0.8))
    ax0.text(13.0, 0.5, "$F(t)$", ha="left", color="C0", **kw)
    ax0.text(-0.15, 3.5, r"$\theta=1$", ha="right", fontsize=6, va="center")
    ax0.text(-0.15, 0.5, r"$\theta=0$", ha="right", fontsize=6, va="center")
    ax0.set_title("pressure-controlled dosing", fontsize=7, pad=2)

    # --- środek i prawo: sterowanie i strumień ---------------------------------------------
    r = np.load(os.path.join(a.opt, CASE))
    t, P, F, Q = r["t"], r["P"], r["F"], r["Q"]
    tt = np.linspace(0, 100, 2001)
    ax1.plot(tt, P_step(tt), color="0.6", lw=1.6, label=r"$P^\ast$")
    ax1.plot(t, P, color="C3", lw=0.8, label="optimal")
    ax1.set_xlim(0, 100); ax1.set_ylim(-0.3, 5.6); ax1.set_xlabel("$t$", labelpad=0)
    ax1.set_title("control $P(t)$", fontsize=7, pad=2)
    ax1.legend(loc="upper right", frameon=False, handlelength=1.2)
    ax2.plot(t, Q, ".", color="0.6", ms=0.8, label="noisy target")
    ax2.plot(t, F, color="C0", lw=0.8, label="achieved")
    ax2.set_xlim(0, 100); ax2.set_xlabel("$t$", labelpad=0)
    ax2.set_title("dosing flux $F(t)$", fontsize=7, pad=2)
    ax2.legend(loc="upper right", frameon=False, handlelength=1.2, markerscale=4)
    for ax in (ax1, ax2):
        ax.tick_params(length=2, pad=1)

    fig.savefig(a.out + ".pdf")
    fig.savefig(a.out + ".png", dpi=600)


if __name__ == "__main__":
    main()
