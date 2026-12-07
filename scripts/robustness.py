"""Analiza robustness: jak uproszczona/zaburzona realizacja sterowania psuje dozowanie.

Dla każdego wyniku optymalizacji (results/opt/*.npz pasującego do --pattern) i każdej
perturbacji z hmix.perturb.DEFAULT_SCAN liczy J(P_pert)/J0 oraz błąd strumienia.
Szum: Monte Carlo (--mc realizacji). Dla przypadków z P* liczy też odporność samego P*.

  python scripts/robustness.py --pattern "smooth_*_n13_*" --mc 20
Wynik: results/robustness/robustness.csv + wykresy.
"""
import argparse
import csv
import glob
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from hmix.common import RESULTS, make_target, run_parallel, load_result, single_thread, physical_cores
from hmix.perturb import PERTURBATIONS, DEFAULT_SCAN

_cache = {}


def _problem(n, T, N, scheme="be"):
    key = (n, T, N, scheme)
    if key not in _cache:
        from hmix.solver import HMixer
        _cache[key] = HMixer(n=n, T=T, N=N, scheme=scheme)
    return _cache[key]


def run_one(job):
    single_thread()
    pb = _problem(job["n"], job["T"], job["N"], job["scheme"])
    P = np.asarray(job["P"])
    if job["pert"] == "none":
        Pp = P
    else:
        kw = {"seed": job["seed"]} if job["pert"] == "noise" else {}
        Pp = PERTURBATIONS[job["pert"]](P, pb.t, pb.dt, job["value"], **kw)
    Pp = np.clip(Pp, job["alpha"], job["beta"])
    F, _ = pb.forward(Pp, keep=False)
    Q = np.asarray(job["Q"])
    J = pb.objective(F, Q)
    out = {k: job[k] for k in ("strategy", "case", "pert", "value", "seed")}
    out.update(Jrel=J / job["J0"], flux_rel_L2=float(np.linalg.norm(F - Q) / np.linalg.norm(Q)),
               dP_rel_L2=float(np.linalg.norm(Pp - P) / max(np.linalg.norm(P), 1e-30)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pattern", default="*")
    ap.add_argument("--mc", type=int, default=20, help="liczba realizacji szumu")
    ap.add_argument("--perts", default=",".join(DEFAULT_SCAN), help="lista perturbacji")
    ap.add_argument("--no-true", action="store_true", help="nie analizuj P*")
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--out", default="robustness")
    a = ap.parse_args()

    files = sorted(f for f in glob.glob(os.path.join(RESULTS, "opt", a.pattern + ".npz"))
                   if not f.endswith("_checkpoint.npz"))
    if not files:
        sys.exit("brak wyników pasujących do wzorca")
    strategies = {}
    for f in files:
        r = load_result(f)
        s = r["summary"]
        strategies[s["name"]] = dict(P=r["P"], Q=r["Q"], J0=s["J0"], case=s["case"], n=s["n"],
                                     T=s["T"], N=s["N"], alpha=s["alpha"], beta=s["beta"],
                                     scheme=s.get("scheme", "be"))
        if not a.no_true and s["case"] in ("smooth", "step"):
            sch = s.get("scheme", "be")
            Q, Ptrue = make_target(s["case"], s["n"], s["T"], s["N"], s.get("n_data"), scheme=sch)
            strategies.setdefault(f"TRUE_{s['case']}_n{s['n']}_{sch}N{s['N']}",
                                  dict(strategies[s["name"]], P=Ptrue, Q=Q))
    jobs = []
    for name, st in strategies.items():
        base = dict(st, strategy=name, P=st["P"].tolist(), Q=st["Q"].tolist())
        jobs.append(dict(base, pert="none", value=0.0, seed=0))
        for p in a.perts.split(","):
            for v in DEFAULT_SCAN[p]:
                seeds = range(a.mc) if p == "noise" else [0]
                for sd in seeds:
                    jobs.append(dict(base, pert=p, value=v, seed=sd))
    w = a.workers or physical_cores()
    print(f"{len(strategies)} strategii, {len(jobs)} symulacji, {w} procesów", flush=True)
    rows = run_parallel(run_one, jobs, w, fresh=False)

    od = os.path.join(RESULTS, a.out)
    os.makedirs(od, exist_ok=True)
    with open(os.path.join(od, "robustness.csv"), "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    plot(rows, od)
    print("zapisano", od)


def plot(rows, od):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    perts = [p for p in DEFAULT_SCAN if any(r["pert"] == p for r in rows)]
    strategies = sorted({r["strategy"] for r in rows})
    base = {r["strategy"]: r["Jrel"] for r in rows if r["pert"] == "none"}
    for case in sorted({r["case"] for r in rows}):
        fig, axs = plt.subplots(2, (len(perts) + 1) // 2, figsize=(4.2 * ((len(perts) + 1) // 2), 7),
                                squeeze=False)
        for ax, p in zip(axs.ravel(), perts):
            for s in strategies:
                rr = [r for r in rows if r["strategy"] == s and r["pert"] == p and r["case"] == case]
                if not rr:
                    continue
                vals = sorted({r["value"] for r in rr})
                m = [np.mean([r["Jrel"] for r in rr if r["value"] == v]) for v in vals]
                ax.loglog(vals, m, "o-", label=s.replace(f"{case}_", "")[:38])
                ax.axhline(base[s], ls=":", lw=0.8, color=ax.lines[-1].get_color())
            ax.set_title(p); ax.set_xlabel("parametr"); ax.set_ylabel("J/J0"); ax.grid(alpha=.3, which="both")
        axs.ravel()[0].legend(fontsize=6)
        for ax in axs.ravel()[len(perts):]:
            ax.axis("off")
        fig.suptitle(f"Robustness - przypadek {case} (linie kropkowane: bez zaburzeń)")
        fig.tight_layout()
        fig.savefig(os.path.join(od, f"robustness_{case}.png"), dpi=130)
        plt.close(fig)


if __name__ == "__main__":
    main()
