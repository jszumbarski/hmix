"""Rysunek do §5.4: cel nieosiągalny rect2 — zanik drugiego impulsu dla alpha=0 i alpha=-4.

  python scripts/fig_suction.py --res results/opt --out ../article/fig_suction.pdf
Wiersze: t = 80 (maksimum podciśnienia dla alpha=-4), t = 84 (ogon wymywania).
Kolumny: alpha = 0, alpha = -4 (sterowania optymalne z karą TV, gamma=1e-5, siatka robocza).
Kolor: theta; linie: izolinie funkcji prądu.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
from matplotlib.tri import Triangulation

from hmix.solver import HMixer
from hmix.mesh import Mesh
from hmix import figstyle as fs
from fig_snapshots import p2_subtri, streamfunction, walls, frame

TIMES = (80.0, 84.0)
CASES = (("rect2_TV_g1e-05_full_n13_bdf2N1000_lbfgsb_disc", r"$\alpha=0$"),
         ("rect2_TV_g1e-05_full_n13_bdf2N1000_lbfgsb_disc_am4", r"$\alpha=-4$"))


def closed_levels(xs, ys, psi, wall, right, frac=(0.35, 0.7)):
    """Poziomy zamkniętych linii prądu w strefach recyrkulacji łącznika (3<x<4, 1<y<3):
    lokalne ekstrema psi leżące poza przedziałem [wall, right] przepływu tranzytowego."""
    from scipy.ndimage import maximum_filter, minimum_filter
    X, Y = np.meshgrid(xs, ys)
    inside = (X > 3.02) & (X < 3.98) & (Y > 1.02) & (Y < 2.98)
    lo, hi = min(wall, right), max(wall, right)
    out = []
    for ext, filt in ((psi.max, maximum_filter), (psi.min, minimum_filter)):
        loc = (psi == filt(psi, size=9)) & inside
        for e in psi[loc]:
            if e > hi + 1e-3:
                out += [hi + f * (e - hi) for f in frac]
            elif e < lo - 1e-3:
                out += [lo - f * (lo - e) for f in frac]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", required=True)
    ap.add_argument("--cache", default="snapshots_suction_n13.npz")
    ap.add_argument("--out", default="fig_suction.pdf")
    a = ap.parse_args()
    if not os.path.exists(a.cache):
        out = {}
        for name, _ in CASES:
            d = np.load(os.path.join(a.res, name + ".npz"))
            m = HMixer(n=13, N=len(d["P"]), scheme="bdf2")
            steps = [int(round(tt / m.dt)) for tt in TIMES]
            F, _ = m.forward(d["P"], keep=False, snap=steps)
            print(name, "max|F - F_zapis| =", np.abs(F - d["F"]).max())
            for s in steps:
                x, th = m.snapshots[s]
                out[f"{name}_ux_{s}"] = x[:m.N2]; out[f"{name}_uy_{s}"] = x[m.N2:2 * m.N2]
                out[f"{name}_th_{s}"] = th
                out[f"{name}_P_{s}"] = d["P"][s - 1]
            out["dt"] = m.dt
        np.savez(a.cache, **out)
    c = np.load(a.cache)
    dt = float(c["dt"])
    mesh = Mesh(13)
    tri = Triangulation(mesh.X2[:, 0], mesh.X2[:, 1], p2_subtri(mesh.dofs2))
    plt = fs.setup()
    fig, ax = plt.subplots(2, 2, figsize=(fs.TEXTWIDTH, 3.15), layout="constrained")
    for r, tt in enumerate(TIMES):
        s = int(round(tt / dt))
        for k, (name, lab) in enumerate(CASES):
            x = ax[r, k]
            ux, uy, th = c[f"{name}_ux_{s}"], c[f"{name}_uy_{s}"], np.clip(c[f"{name}_th_{s}"], 0, 1)
            h = x.tripcolor(tri, th, shading="gouraud", cmap="magma", vmin=0, vmax=1, rasterized=True)
            xs, ys, psi = streamfunction(tri, ux, uy)
            lev = np.linspace(0.125, 1.875, 15)
            wall = float(psi[np.argmin(abs(ys - 1.0)), 0])
            # psi na lewej (x<3) i prawej (x>4) części wewnętrznej ścianki kanału dolnego; ich różnica
            # to natężenie przepływu przez łącznik - dokładamy linie prądu wewnątrz łącznika
            right = float(psi[np.argmin(abs(ys - 1.0)), -1])
            extra = [wall + e for e in (-0.01, -0.003, 0.003, 0.01)]
            if abs(right - wall) > 0.02:
                extra += list(np.linspace(wall, right, 7)[1:-1])
            extra += closed_levels(xs, ys, psi, wall, right)
            lev = sorted(set(np.round(list(lev) + extra, 6)))
            x.contour(xs, ys, psi, levels=lev, colors="0.8", linewidths=0.45)
            frame(x); walls(x, mesh)
            Pv = float(c[f"{name}_P_{s}"])
            fs.panel_title(x, 2 * r + k, f"{lab},  $t={tt:g}$,  $P={Pv:.1f}$")
            q4 = float(psi[np.argmin(abs(ys - 1.0)), -1])
            print(f"{name[-4:]} t={tt}: P={Pv:.2f}, Q4={q4:.3f}")
    fig.colorbar(h, ax=ax, shrink=0.6, aspect=20, pad=0.01, label=r"$\theta$")
    fig.savefig(a.out, dpi=400)
    print("zapisano", a.out)


if __name__ == "__main__":
    main()
