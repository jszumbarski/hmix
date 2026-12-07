"""Parametryzacje sterowania P = Phi z.

  full        - P_n niezależne (N zmiennych, jak w artykule)
  pwc:Ts      - odcinkowo stałe (zero-order hold) z okresem Ts  -> sterownik cyfrowy
  pwc:Ts+o    - jw., chwile przełączeń przesunięte o o (k Ts + o); test niezgodności siatki
                przełączeń z nieznanymi chwilami skoków sterowania
  pwl:Ts      - odcinkowo liniowe (łamana) o węzłach co Ts, P(0) = 0
"""
import numpy as np
import scipy.sparse as sp


def make_param(spec, t, dt):
    N = len(t)
    if spec == "full":
        return sp.identity(N, format="csr")
    kind, Ts = spec.split(":")
    off = 0.0
    if "+" in Ts:
        Ts, off = Ts.split("+")
        off = float(off)
    Ts = float(Ts)
    if kind == "pwc":
        # z_k obowiązuje dla poziomów czasowych t_n z [k Ts, (k+1) Ts) - tak samo jak próbkowanie
        # P*(t_n) przedziałów lewostronnie domkniętych (skoki P* w chwilach k Ts są odwzorowane
        # dokładnie); ostatni poziom t_N = T dołączony do ostatniego przedziału.
        # (Do 1.12.2026: k = floor((t_n - dt)/Ts) - przesunięcie o jeden krok względem P*.)
        if off:
            # przedziały [o + (k-1)Ts, o + k Ts); pierwszy [0, o), ostatni do T
            k = np.floor((t - off) / Ts + 1e-9).astype(int) + 1
            k = np.minimum(k, k.max())
            k -= k.min()
            nz = k.max() + 1
        else:
            nz = max(int(round(t[-1] / Ts)), 1)
            k = np.minimum(np.floor(t / Ts + 1e-9).astype(int), nz - 1)
        return sp.csr_matrix((np.ones(N), (np.arange(N), k)), shape=(N, nz))
    if kind == "pwl":
        nodes = np.arange(Ts, t[-1] + Ts - 1e-9, Ts)   # węzeł t=0 ma P=0 (stan początkowy)
        nodes = np.concatenate([[0.0], nodes])
        rows, cols, vals = [], [], []
        for i, ti in enumerate(t):
            j = min(np.searchsorted(nodes, ti, side="right") - 1, len(nodes) - 2)
            a = (ti - nodes[j]) / (nodes[j + 1] - nodes[j])
            for jj, w in ((j, 1 - a), (j + 1, a)):
                if jj > 0 and w != 0:
                    rows.append(i); cols.append(jj - 1); vals.append(w)
        return sp.csr_matrix((vals, (rows, cols)), shape=(N, len(nodes) - 1))
    raise ValueError(spec)
