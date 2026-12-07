"""Zestawienie wyników optymalizacji: tabela, krzywe L, porównania sterowań i strumieni.

  python scripts/summarize.py --pattern "*_n13_*"
Wynik: results/summary/*.png, results/summary/table.csv
"""
import argparse
import csv
import glob
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from hmix.common import RESULTS, load_result, make_target


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pattern", default="*")
    a = ap.parse_args()
    files = sorted(f for f in glob.glob(os.path.join(RESULTS, "opt", a.pattern + ".npz"))
                   if not f.endswith("_checkpoint.npz"))
    R = [load_result(f) for f in files]
    if not R:
        sys.exit("brak wyników")
    od = os.path.join(RESULTS, "summary")
    os.makedirs(od, exist_ok=True)

    keys = ["name", "case", "reg", "gamma", "param", "n", "N", "scheme", "method", "adjoint", "Jrel", "Rrel",
            "flux_rel_L2", "P_err_rel_L2", "nfev", "wall"]
    with open(os.path.join(od, "table.csv"), "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(keys + ["TV(P)", "H1semi(P)"])
        for r in R:
            s = r["summary"]
            wr.writerow([s.get(k, "") for k in keys] + [s["rough"]["TV"], s["rough"]["H1semi"]])

    for case in sorted({r["summary"]["case"] for r in R}):
        RC = [r for r in R if r["summary"]["case"] == case]
        Ptrue = None
        if case in ("smooth", "step"):
            s0 = RC[0]["summary"]
            _, Ptrue = make_target(case, s0["n"], s0["T"], s0["N"], s0.get("n_data"),
                                   scheme=s0.get("scheme", "be"))
        # --- krzywe L: dopasowanie vs nieregularność
        fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
        for reg in ["L2", "H1", "TV"]:
            rr = sorted([r for r in RC if r["summary"]["reg"] == reg and r["summary"]["param"] == "full"],
                        key=lambda r: r["summary"]["gamma"])
            if not rr:
                continue
            x = [r["summary"]["rough"]["TV"] for r in rr]
            y = [r["summary"]["Jrel"] for r in rr]
            ax[0].loglog(x, y, "o-", label=reg)
            for r, xi, yi in zip(rr, x, y):
                ax[0].annotate(f"{r['summary']['gamma']:g}", (xi, yi), fontsize=6)
            if Ptrue is not None:
                ax[1].semilogx([r["summary"]["gamma"] for r in rr],
                               [r["summary"].get("P_err_rel_L2", np.nan) for r in rr], "o-", label=reg)
        for r in RC:
            s = r["summary"]
            if s["reg"] == "none":
                ax[0].loglog(s["rough"]["TV"], s["Jrel"], "k*", ms=10,
                             label=f"bez reg. ({s['param']})")
        ax[0].set_xlabel("TV(P)  [nieregularność]"); ax[0].set_ylabel("J/J0"); ax[0].grid(alpha=.3, which="both")
        ax[0].legend(fontsize=7); ax[0].set_title(f"krzywa L - {case}")
        ax[1].set_xlabel("gamma"); ax[1].set_ylabel("|P - P*| / |P*|"); ax[1].grid(alpha=.3, which="both")
        ax[1].set_title("błąd rekonstrukcji sterowania"); ax[1].legend(fontsize=7)
        fig.tight_layout(); fig.savefig(os.path.join(od, f"Lcurve_{case}.png"), dpi=130); plt.close(fig)

        # --- sterowania i strumienie: najlepszy (wg P_err lub J) z każdej rodziny
        fam = {}
        for r in RC:
            s = r["summary"]
            k = (s["reg"], s["param"])
            crit = s.get("P_err_rel_L2", s["Jrel"]) if s["reg"] != "none" else -1
            if k not in fam or crit < fam[k][0]:
                fam[k] = (crit, r)
        fig, ax = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
        t = RC[0]["t"]
        if Ptrue is not None:
            ax[0].plot(t, Ptrue, "k-", lw=2, label="P*")
        ax[1].plot(t, RC[0]["Q"], "k-", lw=2, label="Q zadane")
        for (reg, param), (_, r) in sorted(fam.items()):
            s = r["summary"]
            lab = f"{reg} {param}" + ("" if reg == "none" else f" g={s['gamma']:g}") + f"  J/J0={s['Jrel']:.1e}"
            ax[0].plot(t, r["P"], lw=1, label=lab)
            ax[1].plot(t, r["F"], lw=1, label=lab)
        ax[0].set_ylabel("P(t)"); ax[1].set_ylabel("Q(t)"); ax[1].set_xlabel("t")
        for x in ax:
            x.grid(alpha=.3); x.legend(fontsize=7)
        fig.suptitle(f"Sterowania i odpowiedzi - {case}")
        fig.tight_layout(); fig.savefig(os.path.join(od, f"controls_{case}.png"), dpi=130); plt.close(fig)

        # --- historia zbieżności
        fig, ax = plt.subplots(figsize=(7, 4))
        for r in RC:
            h = r["hist"]
            ax.semilogy([x["it"] for x in h], [x["f"] for x in h], lw=1, label=r["summary"]["name"][:40])
        ax.set_xlabel("wywołanie f+g"); ax.set_ylabel("f"); ax.grid(alpha=.3, which="both")
        ax.legend(fontsize=5); ax.set_title(f"zbieżność - {case}")
        fig.tight_layout(); fig.savefig(os.path.join(od, f"convergence_{case}.png"), dpi=130); plt.close(fig)
    print("zapisano", od)


if __name__ == "__main__":
    main()
