"""Optymalizacja sterowania P(t): J_track/J0 + R(P)/J0, ograniczenia alpha <= P <= beta.

Optymalizatory: L-BFGS-B (scipy) lub MMA (NLopt, jeśli zainstalowany - jak w artykule).
Każda iteracja zapisuje punkt kontrolny (wznowienie przez --resume).
"""
import json
import os
import time
import numpy as np
from scipy.optimize import minimize

from .regularization import reg_value_grad, roughness
from .parametrization import make_param


class Stalled(Exception):
    """Optymalizacja utknęła na plateau (względny spadek f poniżej progu przez 'window' ewaluacji)."""


class ControlProblem:
    def __init__(self, pb, Q, reg="none", gamma=0.0, eps=1e-2, param="full",
                 bounds=(0.0, 8.0), out=None, log=print, stall=None, window=15):
        self.pb, self.Q = pb, np.asarray(Q)
        self.reg, self.gamma, self.eps = reg, gamma, eps
        self.Phi = make_param(param, pb.t, pb.dt)
        self.param = param
        self.bounds = bounds
        self.out = out
        self.log = log
        F0, _ = pb.forward(np.zeros(pb.N), keep=False)
        self.J0 = pb.objective(F0, self.Q)            # normalizacja: J(P=0), jak w artykule
        if not self.J0 > 0:                            # cel osiągnięty już przy P=0 - normalizacja 1
            log("  uwaga: J(P=0)=0, normalizacja J0=1")
            self.J0 = 1.0
        # gamma podajemy względnie: f = J/J0 + gamma * R_jednostkowe(P)
        self.gamma_abs = gamma * self.J0
        self.hist = []
        self.stall, self.window = stall, window
        self.nfev = 0
        self.best = (np.inf, None)

    def P_of(self, z):
        return self.Phi @ z

    def fg(self, z):
        t0 = time.time()
        P = self.P_of(z)
        F, st = self.pb.forward(P)
        J = self.pb.objective(F, self.Q)
        gP = self.pb.gradient(st, F, self.Q)
        R, gR = reg_value_grad(P, self.pb.dt, self.reg, self.gamma_abs, self.eps)
        f = (J + R) / self.J0
        g = self.Phi.T @ (gP + gR) / self.J0
        self.nfev += 1
        rec = dict(it=self.nfev, f=f, Jrel=J / self.J0, Rrel=R / self.J0,
                   gnorm=float(np.linalg.norm(g)), time=time.time() - t0)
        self.hist.append(rec)
        self.log(f"  [{self.nfev:4d}] f={f:.6e}  J/J0={J / self.J0:.6e}  R/J0={R / self.J0:.3e}  "
                 f"|g|={rec['gnorm']:.2e}  ({rec['time']:.0f}s)")
        if f < self.best[0]:
            self.best = (f, z.copy())
            if self.out:
                np.savez(self.out + "_checkpoint.npz", z=z, P=P, F=F)
        if self.stall and self.nfev > 2 * self.window:
            fb = [h["f"] for h in self.hist]
            old, new = min(fb[:-self.window]), min(fb)
            if old - new < self.stall * old:
                raise Stalled(f"plateau: spadek {100 * (old - new) / old:.3f}% w {self.window} ewaluacjach")
        return f, g

    def run(self, z0=None, method="lbfgsb", maxiter=200, ftol=1e-12):
        nz = self.Phi.shape[1]
        z0 = np.zeros(nz) if z0 is None else z0
        lo, hi = self.bounds
        if method == "lbfgsb":
            # skalowanie y = z / s: krok jednostkowy w y ~ zmiana P rzędu 1 w każdej składowej
            s = np.sqrt(nz)

            def fgy(y):
                f, g = self.fg(s * y)
                return f, s * g
            try:
                res = minimize(fgy, z0 / s, jac=True, method="L-BFGS-B",
                               bounds=[(lo / s, hi / s)] * nz,
                               options=dict(maxiter=maxiter, maxfun=int(1.5 * maxiter),
                                            ftol=ftol, gtol=1e-12, maxcor=20))
                z, msg = s * res.x, str(res.message)
            except Stalled as e:
                z, msg = self.best[1], str(e)
        elif method == "mma":
            import nlopt
            opt = nlopt.opt(nlopt.LD_MMA, nz)

            def f_nl(x, grad):
                f, g = self.fg(x)
                if grad.size > 0:
                    grad[:] = g
                return f
            opt.set_min_objective(f_nl)
            opt.set_lower_bounds(np.full(nz, lo))
            opt.set_upper_bounds(np.full(nz, hi))
            opt.set_maxeval(maxiter)
            opt.set_ftol_rel(ftol)
            try:
                z = opt.optimize(z0)
                msg = f"nlopt code {opt.last_optimize_result()}"
            except Stalled as e:
                z, msg = self.best[1], str(e)
        else:
            raise ValueError(method)
        if self.best[1] is not None:      # zwracamy najlepszy oceniony punkt
            z = self.best[1]
        return z, msg

    def save(self, z, msg, meta):
        P = self.P_of(z)
        F, _ = self.pb.forward(P, keep=False)
        J = self.pb.objective(F, self.Q)
        R, _ = reg_value_grad(P, self.pb.dt, self.reg, self.gamma_abs, self.eps)
        summary = dict(meta, Jrel=J / self.J0, Rrel=R / self.J0, J0=self.J0, nfev=self.nfev,
                       message=msg, rough=roughness(P, self.pb.dt),
                       flux_rel_L2=float(np.linalg.norm(F - self.Q) / np.linalg.norm(self.Q)))
        np.savez(self.out + ".npz", t=self.pb.t, P=P, z=z, F=F, Q=self.Q,
                 hist=json.dumps(self.hist), summary=json.dumps(summary))
        with open(self.out + ".json", "w") as fh:
            json.dump(summary, fh, indent=2, default=float)
        ck = self.out + "_checkpoint.npz"
        if os.path.exists(ck):
            os.remove(ck)
        return summary
