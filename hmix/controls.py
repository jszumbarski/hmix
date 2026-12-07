"""Sygnały sterujące P*(t) odtworzone z Rys. 2 i 3 artykułu.

Uwaga: dokładne wzory z 2018 r. zaginęły; parametry odczytano z rysunków
(piki 4.0 przy t~20 i 4.8 przy t~54; impulsy prostokątne 4.0 na [16,24] i 4.8 na [48,60]).
"""
import numpy as np


def P_smooth(t, a=(4.0, 4.8), t0=(20.0, 54.0), s=(2.0, 3.0)):
    t = np.asarray(t, float)
    return sum(ai * np.exp(-0.5 * ((t - ti) / si) ** 2) for ai, ti, si in zip(a, t0, s))


def P_step(t, a=(4.0, 4.8), iv=((16.0, 24.0), (48.0, 60.0))):
    t = np.asarray(t, float)
    out = np.zeros_like(t)
    for ai, (t1, t2) in zip(a, iv):
        out += ai * ((t >= t1) & (t < t2))
    return out
