"""Miary jakości rekonstrukcji sterowania nieciągłego (P* odcinkowo stałe).

edge_shifts(t, P, edges) - przesunięcie zbocza „równoważne powierzchniowo”:
    dla skoku o wysokości H w chwili t_j:  delta_j = (1/H) * całka_{t_j-w}^{t_j+w} [P_skok(t) - P(t)] dt,
    gdzie P_skok to idealny skok. delta_j > 0 oznacza zbocze opóźnione (dla skoku w górę),
    wartość jest odporna na oscylacje wokół zbocza (liczy się pole, nie przecięcia).
plateau_error(t, P, Pstar, edges, w) - względny błąd L2 poza otoczeniami |t - t_j| < w.
"""
import numpy as np

STEP_EDGES = ((16.0, 0.0, 4.0), (24.0, 4.0, 0.0), (48.0, 0.0, 4.8), (60.0, 4.8, 0.0))


def edge_shifts(t, P, edges=STEP_EDGES, w=3.0):
    dt = t[1] - t[0]
    out = []
    for tj, a, b in edges:
        m = np.abs(t - tj) < w
        ideal = np.where(t[m] >= tj, b, a)
        out.append(float(np.sum(ideal - P[m]) * dt / (b - a)))
    return out


def plateau_error(t, P, Pstar, edges=STEP_EDGES, w=1.0):
    m = np.ones_like(t, bool)
    for tj, _, _ in edges:
        m &= np.abs(t - tj) >= w
    return float(np.linalg.norm((P - Pstar)[m]) / np.linalg.norm(Pstar[m]))
