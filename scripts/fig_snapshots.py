"""Migawki przepływu i skalara dla sterowania schodkowego P* (siatka robocza).

  python scripts/fig_snapshots.py --n 13 --N 1000 --outdir ../article
Tworzy:
  fig_flowstates.pdf   - (a,b) |u| dla P=0 i P=4, (c,d) wirowość; linie prądu
  fig_scalar.pdf       - stężenie theta w chwilach t = 12, 22, 30, 58, układ 2x2
Dane migawek zapisywane w results/snapshots_n{n}.npz (ponowne rysowanie bez liczenia).
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from matplotlib.tri import Triangulation, LinearTriInterpolator

from hmix.solver import HMixer
from hmix.controls import P_step
from hmix import figstyle as fs

T_FLOW = (12.0, 23.9)                 # P=0, P=4 (koniec impulsu: stan prawie ustalony)
T_SCAL = (12.0, 22.0, 30.0, 58.0)


def p2_subtri(dofs2):
    v0, v1, v2, e0, e1, e2 = dofs2.T
    return np.vstack([np.stack(s, 1) for s in ((v0, e2, e1), (e2, v1, e0), (e1, e0, v2), (e0, e1, e2))])


def vorticity(mesh, ux, uy):
    """omega = dv/dx - du/dy w węzłach P2 (średnia z elementów przylegających)."""
    X = mesh.X1
    T = mesh.tri
    x0, x1, x2 = X[T[:, 0]], X[T[:, 1]], X[T[:, 2]]
    det = (x1[:, 0] - x0[:, 0]) * (x2[:, 1] - x0[:, 1]) - (x2[:, 0] - x0[:, 0]) * (x1[:, 1] - x0[:, 1])
    # gradienty współrzędnych barycentrycznych
    g = np.empty((len(T), 3, 2))
    g[:, 0] = np.stack([x1[:, 1] - x2[:, 1], x2[:, 0] - x1[:, 0]], 1) / det[:, None]
    g[:, 1] = np.stack([x2[:, 1] - x0[:, 1], x0[:, 0] - x2[:, 0]], 1) / det[:, None]
    g[:, 2] = np.stack([x0[:, 1] - x1[:, 1], x1[:, 0] - x0[:, 0]], 1) / det[:, None]
    # współrzędne barycentryczne 6 węzłów lokalnych
    L = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [0, .5, .5], [.5, 0, .5], [.5, .5, 0]])

    def grad_shape(l):
        # gradienty 6 funkcji P2 w punkcie o współrz. l: (nel, 6, 2)
        out = np.empty((len(T), 6, 2))
        for i in range(3):
            out[:, i] = (4 * l[i] - 1) * g[:, i]
        out[:, 3] = 4 * (l[1] * g[:, 2] + l[2] * g[:, 1])
        out[:, 4] = 4 * (l[2] * g[:, 0] + l[0] * g[:, 2])
        out[:, 5] = 4 * (l[0] * g[:, 1] + l[1] * g[:, 0])
        return out

    D = mesh.dofs2
    acc = np.zeros(mesh.N2)
    cnt = np.zeros(mesh.N2)
    for k, l in enumerate(L):
        G = grad_shape(l)
        dvdx = np.einsum("ej,ej->e", uy[D], G[:, :, 0])
        dudy = np.einsum("ej,ej->e", ux[D], G[:, :, 1])
        np.add.at(acc, D[:, k], dvdx - dudy)
        np.add.at(cnt, D[:, k], 1)
    return acc / cnt


def compute(n, N, cache):
    m = HMixer(n=n, N=N, scheme="bdf2")
    t = m.dt * np.arange(1, N + 1)
    steps = sorted({int(round(tt / m.dt)) for tt in T_FLOW + T_SCAL})
    m.forward(P_step(t), keep=False, snap=steps)
    out = {}
    for s in steps:
        x, th = m.snapshots[s]
        out[f"ux_{s}"] = x[:m.N2]; out[f"uy_{s}"] = x[m.N2:2 * m.N2]; out[f"th_{s}"] = th
    np.savez(cache, steps=np.array(steps), dt=m.dt, **out)
    return np.load(cache)


def streamfunction(tri_lin, ux, uy, nx=961, ny=321):
    """Funkcja prądu psi na siatce regularnej: całkowanie u_x po y w każdej kolumnie (psi=0 na
    dolnej ściance). Wewnętrzna ścianka (y=1 -> łącznik -> y=3) jest jedną linią prądu, więc dla
    kolumn poza łącznikiem psi w górnym kanale startuje z wartości na y=1."""
    xs, ys = np.linspace(0, 12, nx), np.linspace(0, 4, ny)
    Xg, Yg = np.meshgrid(xs, ys)
    U = LinearTriInterpolator(tri_lin, ux)(Xg, Yg)
    inside = ~U.mask
    U = U.filled(0.0)
    dy = ys[1] - ys[0]
    psi = np.zeros_like(U)
    j1 = np.argmin(abs(ys - 1.0)); j3 = np.argmin(abs(ys - 3.0))
    for k in range(nx):
        col = U[:, k]
        c = np.concatenate([[0.0], np.cumsum(0.5 * (col[1:] + col[:-1]) * dy)])
        if not inside[(j1 + j3) // 2, k]:          # kolumna z przerwą między kanałami
            c[j3:] = c[j1] + (c[j3:] - c[j3])
        psi[:, k] = c
    return xs, ys, np.ma.array(psi, mask=~inside)


def streamlines(ax, tri_lin, ux, uy, color, lw=0.5):
    xs, ys, psi = streamfunction(tri_lin, ux, uy)
    lev = list(np.linspace(0.125, 1.875, 15))
    wall = float(psi[np.argmin(abs(ys - 1.0)), 0])          # psi na wewnętrznej ściance
    lev += [wall + d for d in (-0.01, -0.003, 0.003, 0.01)]  # wiry w łączniku
    ax.contour(xs, ys, psi, levels=sorted(set(np.round(lev, 6))), colors=color, linewidths=lw)
    return float(psi.min()), float(psi.max()), wall


def walls(ax, mesh):
    from matplotlib.collections import LineCollection
    X = mesh.X1
    segs = np.stack([X[mesh.bedges[:, 0]], X[mesh.bedges[:, 1]]], 1)
    ax.add_collection(LineCollection(segs, colors="k", linewidths=0.6))


def frame(ax):
    ax.set_xlim(0, 12); ax.set_ylim(0, 4); ax.set_aspect("equal")
    ax.set_xticks(range(0, 13, 2)); ax.set_yticks([0, 1, 3, 4])
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=2, pad=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=13)
    ap.add_argument("--N", type=int, default=1000)
    ap.add_argument("--res", default=os.path.join(os.path.dirname(__file__), "..", "results"))
    ap.add_argument("--outdir", default=".")
    a = ap.parse_args()
    os.makedirs(a.res, exist_ok=True)
    cache = os.path.join(a.res, f"snapshots_n{a.n}.npz")
    d = np.load(cache) if os.path.exists(cache) else compute(a.n, a.N, cache)
    dt = float(d["dt"])
    from hmix.mesh import Mesh
    mesh = Mesh(a.n)
    tri = Triangulation(mesh.X2[:, 0], mesh.X2[:, 1], p2_subtri(mesh.dofs2))
    plt = fs.setup()
    st = lambda tt: int(round(tt / dt))

    # --- rysunek A: stany przepływu
    fig, ax = plt.subplots(2, 2, figsize=(fs.TEXTWIDTH, 3.15), layout="constrained")
    speeds = [np.hypot(d[f"ux_{st(tt)}"], d[f"uy_{st(tt)}"]) for tt in T_FLOW]
    vmax = max(s.max() for s in speeds)
    oms = [vorticity(mesh, d[f"ux_{st(tt)}"], d[f"uy_{st(tt)}"]) for tt in T_FLOW]
    wlim = np.percentile(np.abs(np.concatenate(oms)), 99)
    for c, tt in enumerate(T_FLOW):
        ux, uy = d[f"ux_{st(tt)}"], d[f"uy_{st(tt)}"]
        Pv = P_step(np.array([tt]))[0]
        h0 = ax[0, c].tripcolor(tri, speeds[c], shading="gouraud", cmap="viridis", vmin=0, vmax=vmax,
                                rasterized=True)
        streamlines(ax[0, c], tri, ux, uy, "w")
        h1 = ax[1, c].tripcolor(tri, oms[c], shading="gouraud", cmap="RdBu_r", vmin=-wlim, vmax=wlim,
                                rasterized=True)
        for r in range(2):
            frame(ax[r, c]); walls(ax[r, c], mesh)
            fs.panel_title(ax[r, c], 2 * r + c, ("$|\\mathbf{u}|$" if r == 0 else "$\\omega$")
                           + f",  $P={Pv:g}$")
        print(f"P={Pv:g}: max|u|={speeds[c].max():.3f}, |omega|_99={np.percentile(np.abs(oms[c]), 99):.2f}")
    fig.colorbar(h0, ax=ax[0, :], shrink=0.9, aspect=12, pad=0.01, label="$|\\mathbf{u}|$")
    fig.colorbar(h1, ax=ax[1, :], shrink=0.9, aspect=12, pad=0.01, label="$\\omega$", extend="both")
    fig.savefig(os.path.join(a.outdir, "fig_flowstates.pdf"), dpi=400)

    # --- rysunek B: skalar
    fig, ax2 = plt.subplots(2, 2, figsize=(fs.TEXTWIDTH, 3.15), layout="constrained")
    ax = ax2.reshape(-1, 1)
    for k, tt in enumerate(T_SCAL):
        x = ax[k, 0]
        th = np.clip(d[f"th_{st(tt)}"], 0, 1)
        h = x.tripcolor(tri, th, shading="gouraud", cmap="magma", vmin=0, vmax=1, rasterized=True)
        frame(x); walls(x, mesh)
        Pv = P_step(np.array([tt]))[0]
        fs.panel_title(x, k, f"$t={tt:g}$,  $P={Pv:g}$")
    fig.colorbar(h, ax=ax2, shrink=0.6, aspect=20, pad=0.01, label="$\\theta$")
    fig.savefig(os.path.join(a.outdir, "fig_scalar.pdf"), dpi=400)
    print("zapisano", a.outdir)


if __name__ == "__main__":
    main()
