"""Rysunek do §5.6: odporność sterowań na niedoskonałości realizacji (etap 7).

Kolumny: smooth, step. Wiersze:
  (a,b) błędy czasowe: opóźnienie i dynamika 1. rzędu dla P* (pasmo: rozrzut po strategiach
        dobrze dopasowanych do danych bez szumu) oraz prosta 0.024 tau^2,
  (c,d) szum sterowania (Monte Carlo): średnia i zakres min-max dla P*,
  (e,f) uproszczenie przebiegu (łamana przez próbki co Ts) dla wybranych strategii.

  python scripts/fig_robustness.py --csv results/robustness_n13/robustness.csv --n 13 --N 1000 \
         --out ../article/fig_robustness.pdf
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
import pandas as pd
from hmix import figstyle as fs
from matplotlib.ticker import FixedLocator, FixedFormatter, NullLocator



def ticks(ax, xt):
    ax.xaxis.set_major_locator(FixedLocator(xt))
    ax.xaxis.set_major_formatter(FixedFormatter([f"{x:g}" for x in xt]))
    ax.xaxis.set_minor_locator(NullLocator())


def strategies(case, tag):
    reg = "H1" if case == "smooth" else "TV"
    return [
        (f"TRUE_{case}_{tag}", r"$P_*$", "k", "-", "o"),
        (f"{case}_none_full_{tag.split('_')[0]}_nd18_{tag.split('_')[1]}_lbfgsb_disc",
         "no reg., exact data", "C0", "-", "s"),
        (f"{case}_none_full_{tag.split('_')[0]}_nd18_noise0.01_{tag.split('_')[1]}_lbfgsb_disc",
         "no reg., noisy data", "C3", "-", "v"),
        (f"{case}_{reg}_g1e-05_full_{tag.split('_')[0]}_nd18_noise0.01_{tag.split('_')[1]}_lbfgsb_disc",
         "regularised, noisy data", "C2", "-", "^"),
        (f"{case}_none_pwc1_{tag}_lbfgsb_disc", r"pwc, $T_s=1$", "C1", "--", "D"),
    ]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--n", type=int, default=13)
    ap.add_argument("--N", type=int, default=1000)
    ap.add_argument("--out", default="fig_robustness.pdf")
    a = ap.parse_args()
    tag = f"n{a.n}_bdf2N{a.N}"
    d = pd.read_csv(a.csv)
    mean = d.groupby(["strategy", "pert", "value"]).Jrel.mean()

    plt = fs.setup()
    fig, axs = fs.figure(3, 2, height_per_row=1.9)
    for row, case in enumerate(("smooth", "step")):
        lab_case = {"smooth": "smooth", "step": "discontinuous"}[case]
        S = strategies(case, tag)
        true = S[0][0]
        # pasmo: strategie dobrze dopasowane (J/J0 bez zaburzeń < 1e-4), bez szumu w danych
        clean = [s for s in d.strategy.unique() if (s.startswith(case) or s == true)
                 and "noise" not in s and mean[(s, "none", 0.0)] < 1e-4]
        print(case, "strategii w paśmie:", len(clean))
        # (a) błędy czasowe
        ax = axs[0, row]
        for pert, lab, mk in (("delay", "delay", "o"), ("lag", "first-order lag", "s")):
            v = np.array(sorted(d[(d.strategy == true) & (d.pert == pert)].value.unique()))
            y = [mean[(true, pert, x)] for x in v]
            lo = [min(mean[(s, pert, x)] for s in clean) for x in v]
            hi = [max(mean[(s, pert, x)] for s in clean) for x in v]
            ax.loglog(v, y, "k" + mk + "-", mfc="w" if pert == "lag" else "k", label=lab)
            ax.fill_between(v, lo, hi, color="0.8", lw=0)
            print(case, pert, "rozrzut po strategiach (max/min):",
                  np.round(np.array(hi) / np.array(lo), 2), "P*/tau^2:", np.round(np.array(y) / v**2, 4))
        tt = np.array([0.15, 2.5])
        ax.loglog(tt, 0.024 * tt**2, ":", color="0.4", label=r"$0.024\,\tau^2$")
        ax.set_xlabel(r"$\tau$"); ax.set_ylabel(r"$J/J_0$")
        fs.panel_title(ax, row, f"{fs.CASE_TITLE[case]}: timing errors")
        if row == 0:
            ax.legend(loc="upper left")
        ticks(ax, [0.2, 0.5, 1, 2])
        # (b) szum sterowania
        ax = axs[1, row]
        q = d[(d.strategy == true) & (d.pert == "noise")].groupby("value").Jrel
        v = np.array(sorted(q.groups)); m = q.mean().values
        ax.fill_between(v, q.min().values, q.max().values, color="0.8", lw=0, label="min-max")
        ax.loglog(v, m, "ko-", label="mean")
        print(case, "noise: mean/sigma^2", np.round(m / v**2, 4))
        ax.set_xlabel(r"$\sigma$"); ax.set_ylabel(r"$J/J_0$")
        fs.panel_title(ax, 2 + row, f"{fs.CASE_TITLE[case]}: actuator noise")
        if row == 0:
            ax.legend(loc="upper left")
        ticks(ax, [0.05, 0.1, 0.2, 0.5])
        # (c) uproszczenie przebiegu
        ax = axs[2, row]
        for name, lab, c, ls, mk in S:
            if name not in d.strategy.values:
                print("brak", name); continue
            v = np.array(sorted(d[(d.strategy == name) & (d.pert == "polyline")].value.unique()))
            y = [mean[(name, "polyline", x)] for x in v]
            ax.loglog(v, y, color=c, ls=ls, marker=mk, label=lab)
            print(case, lab, "none:", "%.2e" % mean[(name, "none", 0.0)],
                  "polyline:", " ".join("%.2e" % x for x in y))
        ax.set_xlabel(r"$T_s$"); ax.set_ylabel(r"$J/J_0$")
        fs.panel_title(ax, 4 + row, f"{fs.CASE_TITLE[case]}: polyline sampling")
        
        ticks(ax, [0.5, 1, 2, 4])
        if row == 0:
            handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=3)
    fig.savefig(a.out)
    print("zapisano", a.out)


if __name__ == "__main__":
    main()
