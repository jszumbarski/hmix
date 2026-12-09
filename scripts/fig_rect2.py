"""Rysunek do §5.4: cel nieosiągalny rect2 - dopasowanie strumienia i sterowania dla alpha = 0 i -4.

  python scripts/fig_rect2.py --res results/opt --out ../article/fig_rect2.pdf [--tag _n8_bdf2N500]
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", default=os.path.join(os.environ.get("HMIX_RESULTS", "results"), "opt"))
    ap.add_argument("--tag", default="_n8_bdf2N500")
    ap.add_argument("--out", default="fig_rect2.pdf")
    a = ap.parse_args()
    from hmix import figstyle as fs
    plt = fs.setup()
    fig, ax2 = fs.figure(2, 1, height_per_row=1.75)
    ax = ax2[:, 0]
    runs = ((f"rect2_TV_g1e-05_full{a.tag}_lbfgsb_disc", "C0", r"$\alpha=0$"),
            (f"rect2_TV_g1e-05_full{a.tag}_lbfgsb_disc_am4", "C3", r"$\alpha=-4$"))
    first = True
    for nm, col, lab in runs:
        d = np.load(os.path.join(a.res, nm + ".npz"))
        t = d["t"]
        if first:
            ax[0].plot(t, d["Q"], label=r"target $Q_{\mathrm{d}}$", **fs.PSTAR_STYLE)
            first = False
        ax[0].plot(t, d["F"], color=col, lw=1.0, label=lab)
        ax[1].plot(np.concatenate([[0], t]), np.concatenate([[0], d["P"]]), color=col, lw=0.9, label=lab)
    ax[0].set_xlabel(r"$t$"); ax[0].set_ylabel(r"$F(t)$"); ax[0].set_xlim(0, 100); ax[0].legend(loc="upper left")
    ax[1].set_xlabel(r"$t$"); ax[1].set_ylabel(r"$P(t)$"); ax[1].set_xlim(0, 100); ax[1].legend(loc="lower right")
    ax[1].axhline(0, color="0.5", lw=0.5)
    fs.panel_title(ax[0], 0, "scalar flux at $S_4$")
    fs.panel_title(ax[1], 1, "control pressure at $S_3$")
    fig.savefig(a.out)


if __name__ == "__main__":
    main()
