# hmix — adjoint-based optimal dosing of a passive scalar in an H-shaped micromixer

Code accompanying the article

> B. Górecki, J. Szumbarski, *Adjoint-based optimal dosing of a passive scalar in an H-shaped
> micromixer: gradient consistency, regularisation and realisable controls*, submitted to
> Computers & Fluids.

The pressure history P(t) at one outlet of a two-dimensional H-shaped duct is optimised so that
the flux of a passive scalar through the other outlet follows a prescribed history. The package
contains a Taylor–Hood finite element solver for the unsteady Navier–Stokes equations coupled with
an advection–diffusion equation, the exact discrete adjoint and the discretised continuous adjoint,
the optimisation drivers (L-BFGS-B, MMA), regularisation, realisable control parametrisations, and
all scripts used to produce the results, tables and figures of the article.

Pure Python: NumPy, SciPy, Matplotlib; NLopt for MMA.

## Installation

Tested on Ubuntu 24.04 (also under WSL2) with Python 3.12.3, NumPy 2.5.5, SciPy 1.18.1,
Matplotlib 3.11.2 and NLopt 2.11.0.

```bash
git clone <repository-url> hmix && cd hmix
./run_all.sh 0            # creates .venv and installs requirements.txt (+ nlopt)
```

Results are written to `results/` (override with the environment variable `HMIX_RESULTS`).

## Reproducing the results

All computations are organised in stages of `run_all.sh`. Each stage can be interrupted and
restarted: finished cases are skipped and interrupted optimisations resume from checkpoints.

| stage | content | article |
|---|---|---|
| `0` | installation | |
| `1` | verification: time-step and mesh convergence, Taylor test, gradient comparison | §4.4, Tables 1, 2, 4 |
| `2` | reconstruction of the manufactured controls at the working resolution (n=13, N=1000): L-BFGS-B vs MMA, discrete vs continuous adjoint | §5.1, Table 5, Fig. 6 |
| `3` | regularisation scans (L2, H1, TV) on the coarse mesh (n=8, N=500) | §5.3, Fig. 8 |
| `6` | non-synthetic data (targets from n=18), with and without 1% noise | §5.4, Fig. 9 |
| `4` | realisable controls: piecewise-constant and piecewise-linear | §5.6, Fig. 12 |
| `5` | selected cases at the working resolution, incl. the unattainable target | §5.4–5.6, Figs. 10, 11 |
| `7` | robustness to actuator imperfections | §5.7, Fig. 13 |
| `8` | singular value decomposition of the control-to-flux Jacobian | §5.2, Fig. 7, Table 6 |
| `10` | further noise realisations (seeds 2–5) and noise levels 0.5%, 2% | §5.4 |
| `11` | auxiliary checks: continuous vs discrete gradient for several time steps, best piecewise-constant approximation, scalar bounds, steady flow on five meshes; Fig. 7 | Table 3, §4.1, §4.4, §5.6 |
| `9` | summary tables | |

Recommended order: `1`, then `3 6 4`, then `5 2`, then `7 8 10 11 9`. For example

```bash
tmux new -s hmix
./run_all.sh 3 6 4 2>&1 | tee log_346.txt
```

Variables: `N_PROD` (working mesh, 13), `N_SCAN` (coarse mesh, 8), `W`, `W_PROD`, `W_VER`
(numbers of parallel processes; `W=0` chooses automatically from the physical cores and free
memory), `MAXIT_SCAN` / `MAXIT` (iteration limits, 100 / 150). One process at the working
resolution needs about 3.5 GB of memory; each process uses one BLAS thread.

Approximate cost: one evaluation of the objective and its gradient takes about 1.5 min on mesh
n=8 (N=500) and about 7 min on mesh n=13 (N=1000) on a laptop core; an optimisation needs
100–230 evaluations. The complete set of stages takes a few days on a 12-core laptop.

### Figures

| figure | script | input |
|---|---|---|
| 1 (geometry) | drawn by the authors | — |
| 2 (manufactured controls and targets) | `scripts/fig_targets.py` | `results/targets` |
| 3, 4 (flow states, scalar) | `scripts/fig_snapshots.py` | forward runs (cached in `results/snapshots_n13.npz`) |
| 5 (meshes) | drawn by the authors from `scripts/mesh_bln.py` output (also `scripts/mesh_figure_svg.py`) | mesh |
| 6 (reconstruction) | `scripts/fig_reconstruction.py` | `results/opt` (stage 2) |
| 7 (SVD) | `scripts/fig_param_svd.py` | `results/svd`, `results/opt` (stages 8, 3) |
| 8, 9 (regularisation, noise) | `scripts/fig_regularisation.py` | `results/opt` (stages 3, 6) |
| 10 (unattainable target) | `scripts/fig_rect2.py` | `results/opt` (stage 5) |
| 11 (suction) | `scripts/fig_suction.py` | `results/opt` (stage 5) + forward runs |
| 12 (realisable controls) | `scripts/fig_param_svd.py` | `results/opt` (stage 4) |
| 13 (robustness) | `scripts/fig_robustness.py` | `results/robustness_n13` (stage 7) |

Each script documents its options (`--help`). Common figure style: `hmix/figstyle.py`.

## Model and numerics (summary)

* Domain: channels y∈[0,1] and [3,4] of length 12, connecting channel x∈[3,4]; lengths scaled
  by the channel width H, velocities by the mean inflow velocity U; Re = 50, Pe = 20.
* Inlets S1, S2: Poiseuille profile, θ = 0 and θ = 1. Outlet S3: pn − ν∂u/∂n = P(t)n (control).
  Outlet S4: P = 0; the dosing flux is F(t) = ∫_S4 θ u·n dS.
* Taylor–Hood P2/P1 elements (scalar P2) on structured triangular meshes of spacing 1/n;
  semi-implicit BDF2 time stepping (Oseen linearisation with extrapolated convecting velocity,
  backward Euler start-up step).
* Objective J = ½∫(F − Q_d)² dt, normalised by its value for P ≡ 0; bounds α ≤ P ≤ β; optional
  penalties γR with R ∈ {L2, H1, TV}.
* Gradients: exact discrete adjoint of the fully discrete scheme (`--adjoint discrete`, default),
  or the continuous adjoint equations discretised by the same scheme (`--adjoint continuous`).
* Linear systems: sparse LU (SuperLU) reused over many steps, with GMRES; the adjoint reuses the
  transposed factorisations.

## Package structure

```
hmix/mesh.py            H-shaped mesh, P2/P1 numbering, boundary tags
hmix/fem.py             assembly: mass, stiffness, divergence, convection, boundary terms
hmix/solver.py          HMixer: forward run, discrete and continuous adjoint gradients
hmix/linsolve.py        LU factorisations with reuse + GMRES
hmix/optimize.py        control problem, L-BFGS-B / MMA drivers, checkpoints
hmix/regularization.py  L2 / H1 / TV penalties
hmix/parametrization.py full / piecewise-constant / piecewise-linear controls
hmix/perturb.py         actuator perturbations (delay, lag, noise, quantisation, sampling)
hmix/controls.py        manufactured controls P*(t)
hmix/metrics.py         error measures (edge shifts, plateau errors)
hmix/common.py          targets, parallel execution, paths
hmix/figstyle.py        common figure style
scripts/                drivers for all stages and figures (see above)
run_all.sh              the stages
```

## Data

The `results/` directory is not part of the repository. The complete results (about 130 MB) are
attached to the GitHub release `v1.0` as `hmix-results.tar.gz`; unpack it in the repository root
(`tar xzf hmix-results.tar.gz`). An archived version with a DOI will be added upon acceptance of
the article.

## Licence

The code is released under the BSD 3-Clause License (see `LICENSE`). If you use it, please cite
the article above. The results archive is released under CC BY 4.0.

## Acknowledgement of AI assistance

The code was written with the assistance of Claude (Anthropic); see the declaration in the
article. All computations were run and checked by the authors.
