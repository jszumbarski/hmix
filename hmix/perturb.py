"""Uproszczone / zaburzone realizacje sterowania P(t) - analiza robustness.

Każda funkcja przyjmuje (P, t, dt, parametr) i zwraca P_realizowane na tej samej siatce t.
Odcięcie do [alpha, beta] robi wywołujący (clip), jeśli trzeba.
"""
import numpy as np


def polyline(P, t, dt, Ts):
    """Łamana przez punkty P(t_i) co Ts (jak w artykule, Ts = 1 s)."""
    tt = np.concatenate([[0.0], t]); PP = np.concatenate([[0.0], P])
    nodes = np.arange(0.0, t[-1] + 1e-9, Ts)
    return np.interp(t, nodes, np.interp(nodes, tt, PP))


def hat_smooth(P, t, dt, width):
    """Splot z funkcją kapelusz o szerokości nośnika 'width' (artykuł: 1 s)."""
    m = max(int(round(0.5 * width / dt)), 1)
    k = np.concatenate([np.arange(1, m + 1), np.arange(m - 1, 0, -1)]).astype(float)
    k /= k.sum()
    Pp = np.concatenate([np.zeros(len(k)), P, np.full(len(k), P[-1])])
    return np.convolve(Pp, k, mode="same")[len(k):-len(k)]


def zoh(P, t, dt, Ts):
    """Sterownik cyfrowy: wartość stała na przedziałach długości Ts (średnia P z przedziału)."""
    idx = np.floor((t - dt) / Ts + 1e-9).astype(int)
    out = np.empty_like(P)
    for k in np.unique(idx):
        sel = idx == k
        out[sel] = P[sel].mean()
    return out


def delay(P, t, dt, tau):
    """Opóźnienie transportowe tau."""
    return np.interp(t - tau, np.concatenate([[0.0], t]), np.concatenate([[0.0], P]), left=0.0)


def lag(P, t, dt, tau):
    """Aktuator pierwszego rzędu: tau dPa/dt = P - Pa (dokładna dyskretyzacja ZOH)."""
    a = np.exp(-dt / tau)
    out = np.empty_like(P); y = 0.0
    for i, p in enumerate(P):
        y = a * y + (1 - a) * p
        out[i] = y
    return out


def quantize(P, t, dt, dq):
    return dq * np.round(P / dq)


def noise(P, t, dt, sigma, corr=0.5, seed=0):
    """Szum gaussowski o odchyleniu sigma i czasie korelacji corr (proces AR(1))."""
    rng = np.random.default_rng(seed)
    a = np.exp(-dt / corr) if corr > 0 else 0.0
    e = np.empty_like(P); y = 0.0
    for i in range(len(P)):
        y = a * y + np.sqrt(1 - a * a) * rng.standard_normal()
        e[i] = y
    return P + sigma * e


PERTURBATIONS = {
    "polyline": polyline, "hat": hat_smooth, "zoh": zoh, "delay": delay,
    "lag": lag, "quant": quantize, "noise": noise,
}

# domyślny zestaw parametrów do skanów
DEFAULT_SCAN = {
    "polyline": [0.5, 1.0, 2.0, 4.0],
    "hat": [0.5, 1.0, 2.0, 4.0],
    "zoh": [0.5, 1.0, 2.0, 4.0],
    "delay": [0.2, 0.5, 1.0, 2.0],
    "lag": [0.2, 0.5, 1.0, 2.0],
    "quant": [0.1, 0.25, 0.5, 1.0],
    "noise": [0.05, 0.1, 0.2, 0.5],
}
