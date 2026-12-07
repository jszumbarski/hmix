"""Rzędy zbieżności po siatce z różnic KOLEJNYCH siatek (bez rozwiązania odniesienia).

  python scripts/verify_cauchy.py [--space 8,13,18,26] [--Nspace 1000]

Dla siatek h1 > h2 > h3 różnice d12 = |u(h1) - u(h2)|, d23 = |u(h2) - u(h3)| (pole z siatki
rzadszej interpolowane do punktów kwadratury siatki drobniejszej) spełniają przy rzędzie p:
  d12 / d23 = (h1^p - h2^p) / (h2^p - h3^p),
skąd p wyznacza się bez znajomości rozwiązania dokładnego. Normy względne (jak w verify_analysis).
Wynik: results/verify/cauchy_orders.json + tabela na ekranie.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
from scipy.optimize import brentq
from hmix.common import RESULTS
from verify_analysis import field_errors, flux_metrics


def order(d, ns):
    """Rzędy p z kolejnych trójek siatek."""
    out = []
    for i in range(len(d) - 1):
        h1, h2, h3 = 1.0 / ns[i], 1.0 / ns[i + 1], 1.0 / ns[i + 2]
        f = lambda p: np.log(d[i] / d[i + 1]) - np.log((h1 ** p - h2 ** p) / (h2 ** p - h3 ** p))
        try:
            out.append(brentq(f, 0.02, 8.0))
        except ValueError:
            out.append(float("nan"))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=os.path.join(RESULTS, "verify"))
    ap.add_argument("--space", default="8,13,18,26")
    ap.add_argument("--Nspace", type=int, default=1000)
    ap.add_argument("--scheme", default="bdf2")
    a = ap.parse_args()
    ns = [int(x) for x in a.space.split(",")]
    res = {}
    for case in ("smooth", "step"):
        sol = {n: np.load(os.path.join(a.dir, f"{case}_n{n}_N{a.Nspace}_{a.scheme}.npz")) for n in ns}
        tsnap = [float(x) for x in sol[ns[-1]]["tsnap"]]
        d = {}
        for n1, n2 in zip(ns[:-1], ns[1:]):
            A, B = sol[n1], sol[n2]
            fl = flux_metrics(A["t"], A["F"], B["t"], B["F"])
            row = {"F_L2": fl["L2"], "F_Linf": fl["Linf"]}
            for ts in tsnap:
                fe = field_errors(n1, A[f"x_{ts:g}"], A[f"th_{ts:g}"], n2, B[f"x_{ts:g}"], B[f"th_{ts:g}"])
                for k, v in fe.items():
                    row[f"{k}@{ts:g}"] = v
            d[f"{n1}-{n2}"] = row
        keys = list(next(iter(d.values())).keys())
        print(f"\n=== {case}: różnice kolejnych siatek i rzędy (N={a.Nspace}) ===")
        print(f"{'wielkość':12s} " + " ".join(f"{p:>10s}" for p in d) + "   rzędy z trójek")
        rc = res[case] = {}
        for k in keys:
            v = [d[p][k] for p in d]
            p = order(v, ns)
            rc[k] = dict(diff=v, order=p)
            print(f"{k:12s} " + " ".join(f"{x:10.2e}" for x in v) + "   " + " ".join(f"{x:5.2f}" for x in p))
    with open(os.path.join(a.dir, "cauchy_orders.json"), "w") as fh:
        json.dump(res, fh, indent=1)


if __name__ == "__main__":
    main()
