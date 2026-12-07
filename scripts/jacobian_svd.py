"""Jakobian odpowiedzi S = dF/dP (N x N) w punkcie P i jego SVD.

Hesjan Gaussa-Newtona funkcjonału J = dt/2 |F-Q|^2 to H = dt S^T S, więc wartości
osobliwe S mówią, które kierunki zmian P(t) są 'widoczne' w strumieniu Q, a które
(zwykle wysokoczęstotliwościowe) są tłumione przez lepkość i dyfuzję. Rozkład
P_opt - P* w bazie prawych wektorów osobliwych pokazuje, gdzie leży błąd rekonstrukcji,
a rozkład perturbacji (np. wygładzania) - dlaczego nie psują one dozowania.

  python scripts/jacobian_svd.py --result results/opt/smooth_none_full_n13_lbfgsb_disc.npz
  python scripts/jacobian_svd.py --true smooth --n 13          # w punkcie P*
Wiersz k jakobianu = jeden przebieg adjointu z r = e_k/dt; wiersze liczone równolegle.
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from hmix.common import RESULTS, make_target, run_parallel, load_result, default_workers

_state = {}


def rows_chunk(job):
    from hmix.solver import HMixer
    key = (job["n"], job["T"], job["N"], job["scheme"])
    if key not in _state:
        pb = HMixer(n=job["n"], T=job["T"], N=job["N"], scheme=job["scheme"])
        F, st = pb.forward(np.asarray(job["P"]))
        _state.clear()
        _state[key] = (pb, st)
    pb, st = _state[key]
    out = []
    for k in job["rows"]:
        r = np.zeros(pb.N)
        r[k] = 1.0 / pb.dt
        out.append((k, pb.gradient_r(st, r)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--result", help="plik .npz z results/opt")
    ap.add_argument("--true", help="smooth|step: jakobian w punkcie P*")
    ap.add_argument("--n", type=int, default=13)
    ap.add_argument("--T", type=float, default=100.0)
    ap.add_argument("--N", type=int, default=500)
    ap.add_argument("--scheme", default="bdf2")
    ap.add_argument("--workers", type=int, default=0)
    a = ap.parse_args()

    Ptrue = None
    if a.result:
        r = load_result(a.result)
        s = r["summary"]
        P, n, T, N, name, case = r["P"], s["n"], s["T"], s["N"], s["name"], s["case"]
        scheme = s.get("scheme", "be")
        if case in ("smooth", "step"):
            _, Ptrue = make_target(case, n, T, N, s.get("n_data"), scheme=scheme)
    else:
        n, T, N, scheme = a.n, a.T, a.N, a.scheme
        _, P = make_target(a.true, n, T, N, scheme=scheme)
        Ptrue, name = P, f"TRUE_{a.true}_n{n}_{scheme}N{N}"
    w = a.workers or default_workers(n, N=N)
    # równoważenie obciążenia: wiersz k kosztuje ~k kroków -> przeplatamy
    chunks = [list(range(N))[i::w] for i in range(w)]
    jobs = [dict(n=n, T=T, N=N, scheme=scheme, P=P.tolist(), rows=c) for c in chunks]
    t0 = time.time()
    print(f"jakobian {N}x{N}, {w} procesów ...", flush=True)
    S = np.zeros((N, N))
    for part in run_parallel(rows_chunk, jobs, w, fresh=True):
        for k, row in part:
            S[k] = row
    print(f"  gotowe w {(time.time() - t0) / 60:.1f} min")
    U, sig, Vt = np.linalg.svd(S)
    od = os.path.join(RESULTS, "svd")
    os.makedirs(od, exist_ok=True)
    np.savez(os.path.join(od, f"svd_{name}.npz"), S=S, U=U, sig=sig, Vt=Vt, P=P,
             Ptrue=Ptrue if Ptrue is not None else np.zeros(0))
    plot(od, name, sig, Vt, P, Ptrue, T, N)


def plot(od, name, sig, Vt, P, Ptrue, T, N):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    t = (T / N) * np.arange(1, N + 1)
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.2))
    ax[0].semilogy(sig / sig[0], ".")
    ax[0].set_title("wartości osobliwe dF/dP (znormalizowane)"); ax[0].set_xlabel("k"); ax[0].grid(alpha=.3)
    for k in [0, 1, 2, 10, 50, 200]:
        if k < N:
            ax[1].plot(t, Vt[k] + 0 * k, lw=1, label=f"v_{k}")
    ax[1].set_title("prawe wektory osobliwe (kierunki P)"); ax[1].legend(fontsize=7); ax[1].grid(alpha=.3)
    if Ptrue is not None and len(Ptrue):
        c = Vt @ (P - Ptrue)
        ax[2].semilogy(np.abs(c), ".", ms=3, label="|<v_k, P_opt - P*>|")
    ax[2].semilogy(sig / sig[0] * (np.abs(Vt @ P).max()), "-", lw=0.8, label="sigma_k (skala)")
    ax[2].set_title("błąd rekonstrukcji w bazie v_k"); ax[2].set_xlabel("k"); ax[2].legend(); ax[2].grid(alpha=.3)
    fig.suptitle(name)
    fig.tight_layout()
    fig.savefig(os.path.join(od, f"svd_{name}.png"), dpi=130)


if __name__ == "__main__":
    main()
