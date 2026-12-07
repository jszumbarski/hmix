"""Rysunek siatki (TYMCZASOWY do szkicu): zbliżenie okolicy łącznika dla n=8, 13, 18.

  python scripts/fig_mesh.py --out ../article/fig_mesh.pdf
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from hmix.mesh import Mesh, TAGS


def draw(ax, m, lw):
    ax.triplot(m.X1[:, 0], m.X1[:, 1], m.tri, color="0.35", lw=lw)
    col = {TAGS["Gamma"]: "k", TAGS["S1"]: "b", TAGS["S2"]: "b", TAGS["S3"]: "r", TAGS["S4"]: "r"}
    for t, c in col.items():
        for a, b in m.bedges[m.btag == t][:, :2]:
            ax.plot(m.X1[[a, b], 0], m.X1[[a, b], 1], color=c, lw=1.0, solid_capstyle="round")
    ax.set_aspect("equal"); ax.axis("off")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="fig_mesh.pdf")
    a = ap.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "cm", "font.size": 8.5})
    fig, ax = plt.subplots(1, 3, figsize=(6.5, 3.0))
    for k, (x, n) in enumerate(zip(ax, (8, 13, 18))):
        draw(x, Mesh(n), 0.3)
        x.set_xlim(2.0, 5.0); x.set_ylim(-0.05, 4.05); x.set_aspect("equal")
        x.text(3.5, -0.25, f"({'abc'[k]}) $n={n}$", ha="center", va="top")
    fig.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.08, wspace=0.05)
    fig.savefig(a.out)


if __name__ == "__main__":
    main()
