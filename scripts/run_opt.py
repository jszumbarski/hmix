"""Optymalizacja sterowania - pojedynczy przypadek lub siatka przypadków liczona równolegle.

Przykłady:
  # odtworzenie artykułu (bez regularyzacji, 500 zmiennych):
  python scripts/run_opt.py --case smooth,step --reg none --n 13
  # skan regularyzacji (krzywa L), 12 procesów:
  python scripts/run_opt.py --case step --reg L2,H1,TV --gamma 1e-4,1e-3,1e-2,1e-1 --workers 12
  # sterowanie realizowalne (cyfrowe, okres 1 s):
  python scripts/run_opt.py --case smooth,step,rect --param pwc:1,pwc:2 --reg none
Listy po przecinku tworzą iloczyn kartezjański. Gotowe wyniki (.json) są pomijane.
"""
import argparse
import itertools
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from hmix.common import RESULTS, make_target, default_workers, run_parallel, single_thread


def lst(s, f=str):
    return [f(x) for x in s.split(",") if x != ""]


def job_name(j):
    g = "" if j["reg"] == "none" else f"_g{j['gamma']:g}"
    nd = "" if j["n_data"] in (None, j["n"]) else f"_nd{j['n_data']}"
    nz = "" if j["noise"] == 0 else f"_noise{j['noise']:g}"
    if j["noise"] != 0 and j.get("seed", 1) != 1:
        nz += f"_s{j['seed']}"
    tm = "" if (j["scheme"] == "be" and j["N"] == 500) else f"_{j['scheme']}N{j['N']}"
    return (f"{j['case']}_{j['reg']}{g}_{j['param'].replace(':', '')}_n{j['n']}{nd}{nz}{tm}"
            f"_{j['method']}_{j['adjoint'][:4]}{j['tag']}")


def run_job(j):
    single_thread()
    import numpy as np
    from hmix.solver import HMixer
    from hmix.optimize import ControlProblem
    out = os.path.join(RESULTS, "opt", job_name(j))
    if os.path.exists(out + ".json"):
        return out + " (pominięto - istnieje)"
    # blokada: ten sam przypadek nie może liczyć się w dwóch procesach (np. ręczne uruchomienie
    # etapu równolegle z łańcuchem run_all.sh); blokada znika sama po zakończeniu procesu
    import fcntl
    lockf = open(out + ".lock", "w")
    try:
        fcntl.flock(lockf, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        return out + " (pominięto - liczy się w innym procesie)"
    logf = open(out + ".log", "a")          # dopisywanie: historia przetrwa wznowienia
    logf.write(f"===== start {time.strftime('%Y-%m-%d %H:%M:%S')} =====\n")

    def log(s):
        logf.write(s + "\n"); logf.flush()
        if j["verbose"]:
            print(s, flush=True)
    t0 = time.time()
    Q, Ptrue = make_target(j["case"], j["n"], j["T"], j["N"], j["n_data"], j["noise"],
                           seed=j.get("seed", 1), scheme=j["scheme"])
    pb = HMixer(n=j["n"], T=j["T"], N=j["N"], adjoint=j["adjoint"], scheme=j["scheme"])
    cp = ControlProblem(pb, Q, reg=j["reg"], gamma=j["gamma"], eps=j["eps"], param=j["param"],
                        bounds=(j["alpha"], j["beta"]), out=out, log=log,
                        stall=j.get("stall") or None)
    z0 = None
    if j.get("init_n"):      # start z rozwiązania na innej siatce (np. n=8, BE, N=500)
        src = dict(j, n=j["init_n"], scheme=j["init_scheme"], N=j["init_N"], method="lbfgsb",
                   adjoint="discrete")
        fn = os.path.join(RESULTS, "opt", job_name(src) + ".npz")
        if os.path.exists(fn):
            d = np.load(fn)
            P0 = np.interp(pb.t, np.concatenate([[0.0], d["t"]]), np.concatenate([[0.0], d["P"]]))
            z0 = np.linalg.lstsq(cp.Phi.toarray(), P0, rcond=None)[0]
            z0 = np.clip(z0, j["alpha"], j["beta"])
            log(f"start z {fn}")
        else:
            log(f"brak {fn} - start od P=0")
    ck = out + "_checkpoint.npz"
    if j["resume"] and os.path.exists(ck):
        z0 = np.load(ck)["z"]
        log(f"wznowienie z {ck}")
    log(f"{job_name(j)}: J0={cp.J0:.4e}, zmiennych={cp.Phi.shape[1]}, {pb.mesh.info()}")
    z, msg = cp.run(z0=z0, method=j["method"], maxiter=j["maxiter"])
    meta = dict(j, name=job_name(j), wall=time.time() - t0, inflow=pb.inflow)
    if Ptrue is not None:
        P = cp.P_of(z)
        meta["P_err_rel_L2"] = float(np.linalg.norm(P - Ptrue) / np.linalg.norm(Ptrue))
    s = cp.save(z, msg, meta)
    log(f"KONIEC: J/J0={s['Jrel']:.3e}, czas {s['wall'] / 60:.1f} min, {msg}")
    logf.close()
    return f"{job_name(j)}: J/J0={s['Jrel']:.3e}  ({s['wall'] / 60:.1f} min)"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--case", default="smooth", help="smooth,step,rect")
    ap.add_argument("--reg", default="none", help="none,L2,H1,TV")
    ap.add_argument("--gamma", default="1e-3", help="waga względna regularyzacji (lista)")
    ap.add_argument("--eps", type=float, default=0.05, help="wygładzenie TV [jednostki P/s]")
    ap.add_argument("--param", default="full", help="full,pwc:Ts,pwl:Ts")
    ap.add_argument("--n", default="13", help="gęstość siatki (lista)")
    ap.add_argument("--n-data", type=int, default=None, help="siatka do generacji danych (unikanie 'inverse crime')")
    ap.add_argument("--noise", default="0", help="szum w danych Q, ułamek max|Q| (lista)")
    ap.add_argument("--seed", default="1", help="ziarno szumu danych (lista); 1 = dotychczasowe wyniki")
    ap.add_argument("--T", type=float, default=100.0)
    ap.add_argument("--N", type=int, default=500, help="liczba kroków czasowych (= liczba zmiennych P dla 'full')")
    ap.add_argument("--scheme", default="bdf2", help="bdf2 (2. rząd, domyślny) | be (Euler wstecz, 1. rząd)")
    ap.add_argument("--alpha", type=float, default=0.0)
    ap.add_argument("--beta", type=float, default=8.0)
    ap.add_argument("--method", default="lbfgsb", help="lbfgsb,mma")
    ap.add_argument("--adjoint", default="discrete", help="discrete,continuous")
    ap.add_argument("--maxiter", type=int, default=200)
    ap.add_argument("--workers", type=int, default=0, help="0 = automatycznie wg RAM")
    ap.add_argument("--tag", default="")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--init-n", type=int, default=0, help="start z wyniku na siatce init_n")
    ap.add_argument("--init-scheme", default="bdf2", help="schemat wyniku startowego")
    ap.add_argument("--init-N", type=int, default=500, help="liczba kroków wyniku startowego")
    ap.add_argument("--stall", type=float, default=0.0,
                    help="zatrzymaj, gdy względny spadek f w 15 ewaluacjach < stall (np. 1e-3); 0 = wyłączone")
    a = ap.parse_args()

    os.makedirs(os.path.join(RESULTS, "opt"), exist_ok=True)
    jobs = []
    for case, reg, param, n, noise, method, adj, seed in itertools.product(
            lst(a.case), lst(a.reg), lst(a.param), lst(a.n, int), lst(a.noise, float),
            lst(a.method), lst(a.adjoint), lst(a.seed, int)):
        if noise == 0 and seed != 1:
            continue
        for g in ([0.0] if reg == "none" else lst(a.gamma, float)):
            jobs.append(dict(case=case, reg=reg, gamma=g, eps=a.eps, param=param, n=n,
                             n_data=a.n_data, noise=noise, T=a.T, N=a.N, alpha=a.alpha,
                             beta=a.beta, method=method, adjoint=adj, maxiter=a.maxiter,
                             tag=a.tag, resume=a.resume, verbose=False, scheme=a.scheme,
                             init_n=a.init_n, init_scheme=a.init_scheme, init_N=a.init_N,
                             stall=a.stall, seed=seed))
    # targety liczone raz, sekwencyjnie (unikamy wyścigu przy zapisie cache)
    for key in {(j["case"], j["n"], j["n_data"]) for j in jobs}:
        make_target(key[0], key[1], a.T, a.N, key[2], scheme=a.scheme)
    w = a.workers or default_workers(max(j["n"] for j in jobs), N=a.N)
    w = min(w, len(jobs))
    if w == 1:
        for j in jobs:
            j["verbose"] = True
    print(f"{len(jobs)} zadań, {w} procesów; logi: {os.path.join(RESULTS, 'opt', '*.log')}", flush=True)
    for r in run_parallel(run_job, jobs, w):
        print(r, flush=True)


if __name__ == "__main__":
    main()
