"""Wspólne: przypadki testowe (dane Q), równoległość, pamięć."""
import os
import json
import numpy as np

from .controls import P_smooth, P_step

RESULTS = os.environ.get("HMIX_RESULTS", os.path.join(os.path.dirname(__file__), "..", "results"))


def single_thread():
    """Jeden wątek BLAS na proces - przy wielu procesach równoległych."""
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(v, "1")


def trapezoids(t):
    """Dwa 'trapezy' strumienia: +0.10 na [25,45] i +0.25 na [60,80], zbocza 4 s."""
    def trap(t, a, t1, t2, r):
        return a * np.clip(np.minimum((t - t1) / r, (t2 - t) / r), 0, 1)
    return trap(t, 0.10, 25, 45, 4) + trap(t, 0.25, 60, 80, 4)


def P_rect_target_flux(t):
    """[wersja 1, etap 3] Profil dozowania niewygenerowany przez żadne P: stała 0.025 + trapezy.
    Uwaga: przy t ~ 0 niewykonalny (strumień startuje od 0) - patrz 'rect2'."""
    def trap(t, a, t1, t2, r):
        return a * np.clip(np.minimum((t - t1) / r, (t2 - t) / r), 0, 1)
    return 0.025 + trap(t, 0.10, 25, 45, 4) + trap(t, 0.25, 60, 80, 4)


def make_target(case, n, T=100.0, N=500, n_data=None, noise=0.0, seed=1, scheme="be"):
    """Zwraca (Q, P_true lub None). Dane liczone na siatce n_data (domyślnie = n) i cache'owane."""
    from .solver import HMixer, DEFAULT_INFLOW
    n_data = n_data or n
    os.makedirs(os.path.join(RESULTS, "targets"), exist_ok=True)
    sch = "" if scheme == "be" else f"_{scheme}"
    fn = os.path.join(RESULTS, "targets", f"Q_{case}_n{n_data}_T{T:g}_N{N}{sch}_{DEFAULT_INFLOW}.npz")
    t = (T / N) * np.arange(1, N + 1)
    if case == "rect":
        Q, Ptrue = P_rect_target_flux(t), None
    elif case == "rect2":
        # odpowiedź własna układu przy P=0 + trapezy: zgodne z warunkiem początkowym
        if os.path.exists(fn):
            Q = np.load(fn)["Q"]
        else:
            Q0, _ = HMixer(n=n_data, T=T, N=N, scheme=scheme).forward(np.zeros(N), keep=False)
            Q = Q0 + trapezoids(t)
            np.savez(fn, t=t, Q=Q, Q0=Q0, P=np.zeros(N))
        Ptrue = None
    elif os.path.exists(fn):
        d = np.load(fn)
        Q, Ptrue = d["Q"], d["P"]
    else:
        Ptrue = {"smooth": P_smooth, "step": P_step}[case](t)
        Q, _ = HMixer(n=n_data, T=T, N=N, scheme=scheme).forward(Ptrue, keep=False)
        np.savez(fn, t=t, Q=Q, P=Ptrue)
    if noise > 0:
        Q = Q + noise * np.abs(Q).max() * np.random.default_rng(seed).standard_normal(len(Q))
    return Q, Ptrue


def mem_per_job_gb(n, stored=True, N=500):
    """Zgrubne oszacowanie pamięci jednego procesu (zmierzone dla n=8 i n=13)."""
    base = 0.25 * (n / 8) ** 2
    if stored:
        base += 2.2 * (n / 13) ** 2.4 + 0.5 * (n / 13) ** 2 * (N / 500)   # LU + trajektoria
    return base


def physical_cores():
    """Liczba rdzeni fizycznych (SMT nie pomaga przy rzadkich LU - ograniczenie pasmem pamięci)."""
    try:
        cores = set()
        phys = core = None
        sib = ncc = None
        with open("/proc/cpuinfo") as fh:
            for line in fh:
                if line.startswith("physical id"):
                    phys = line.split(":")[1].strip()
                elif line.startswith("core id"):
                    core = line.split(":")[1].strip()
                    cores.add((phys, core))
                elif line.startswith("siblings"):
                    sib = int(line.split(":")[1])
                elif line.startswith("cpu cores"):
                    ncc = int(line.split(":")[1])
        n = len(cores)
        # WSL2 potrafi podawać różne 'core id' dla wątków SMT; 'siblings'/'cpu cores' to korygują
        if sib and ncc and sib > ncc:
            n = min(n or 10**6, max(1, (os.cpu_count() or 2) * ncc // sib))
        if n:
            return n
    except Exception:
        pass
    return max(1, (os.cpu_count() or 2) // 2)


def default_workers(n, stored=True, reserve_gb=4.0, N=500):
    try:
        with open("/proc/meminfo") as fh:
            info = {l.split(":")[0]: float(l.split()[1]) for l in fh}
        avail = info.get("MemAvailable", info["MemTotal"]) / 1e6
    except Exception:
        avail = 8.0
    by_mem = int(max(avail - reserve_gb, 1.0) / mem_per_job_gb(n, stored, N))
    return max(1, min(physical_cores(), by_mem))


def run_parallel(func, jobs, workers, fresh=True):
    """Uruchamia func(job) dla listy zadań; zwraca listę wyników w kolejności zadań."""
    if workers <= 1 or len(jobs) <= 1:
        return [func(j) for j in jobs]
    import multiprocessing as mp
    ctx = mp.get_context("fork")
    with ctx.Pool(workers, initializer=single_thread, maxtasksperchild=1 if fresh else None) as pool:
        return pool.map(func, jobs, chunksize=1)


def load_result(path):
    d = np.load(path, allow_pickle=False)
    out = {k: d[k] for k in d.files}
    out["summary"] = json.loads(str(out["summary"]))
    out["hist"] = json.loads(str(out["hist"]))
    return out
