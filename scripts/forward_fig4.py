"""Odtworzenie Rys. 2-4: Q(t) dla P*(t) gładkiego i nieciągłego; zbieżność siatkowa."""
import sys, os, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from hmix.solver import HMixer
from hmix.controls import P_smooth, P_step

ns = [int(a) for a in sys.argv[1:]] or [6, 8]
out = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(out, exist_ok=True)
fig, ax = plt.subplots(1, 3, figsize=(15, 4))
for n in ns:
    pb = HMixer(n=n, T=100, N=500)
    t = pb.t
    for k, (name, Pf) in enumerate([("smooth", P_smooth), ("step", P_step)]):
        t0 = time.time()
        F, (X, TH) = pb.forward(Pf(t))
        np.savez(os.path.join(out, f"Q_{name}_n{n}.npz"), t=t, Q=F, P=Pf(t))
        # przepływ objętościowy przez S3 (czy jest napływ wsteczny?)
        q3 = np.array([pb.bS3 @ x[:pb.N2] for x in X[1:]])
        print(f"n={n} {name}: {time.time()-t0:.0f}s, max Q={F.max():.4f} przy t={t[F.argmax()]:.1f}, "
              f"min przepływu S3={q3.min():+.4f} przy t={t[q3.argmin()]:.1f}")
        ax[k + 1].plot(t, F, label=f"n={n}")
        if n == ns[-1]:
            ax[0].plot(t, Pf(t), label=name)
            ax[k + 1].plot(t, q3 * 0.1, "--", label=f"0.1 x przepływ S3 (n={n})")
ax[0].set_title("P*(t)"); ax[1].set_title("Q(t) - gładkie"); ax[2].set_title("Q(t) - nieciągłe")
for a in ax:
    a.grid(alpha=.3); a.legend(); a.set_xlabel("t")
plt.tight_layout()
plt.savefig(os.path.join(out, "fig4_reproduction.png"), dpi=120)
