"""Człony regularyzujące R(P) i ich gradienty (dyskretne, siatka czasowa dt).

  L2 : gamma/2 * dt * sum P_n^2
  H1 : gamma/2 * dt * sum ((P_{n+1}-P_n)/dt)^2          (półnorma H1, z P_0 = P(0) = 0)
  TV : gamma   * dt * sum sqrt(((P_{n+1}-P_n)/dt)^2 + eps^2)   (wygładzona wariacja całkowita)

Różnice liczymy z P_0 = 0 (stan początkowy przy P=0), więc skok na starcie też jest karany.
"""
import numpy as np


def _diff(P, dt):
    return np.diff(np.concatenate([[0.0], P])) / dt


def _diffT(v, dt):
    """Transpozycja operatora _diff (bez P_0)."""
    out = v.copy()
    out[:-1] -= v[1:]
    return out / dt


def reg_value_grad(P, dt, kind="none", gamma=0.0, eps=1e-2):
    if kind == "none" or gamma == 0.0:
        return 0.0, np.zeros_like(P)
    if kind == "L2":
        return 0.5 * gamma * dt * P @ P, gamma * dt * P
    d = _diff(P, dt)
    if kind == "H1":
        return 0.5 * gamma * dt * d @ d, gamma * dt * _diffT(d, dt)
    if kind == "TV":
        s = np.sqrt(d * d + eps * eps)
        return gamma * dt * np.sum(s), gamma * dt * _diffT(d / s, dt)
    raise ValueError(kind)


def roughness(P, dt):
    """Miary nieregularności sterowania do raportów."""
    d = _diff(P, dt)
    return {"L2": np.sqrt(dt * P @ P), "H1semi": np.sqrt(dt * d @ d), "TV": dt * np.abs(d).sum()}
