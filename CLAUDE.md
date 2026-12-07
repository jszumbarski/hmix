# hmix — optymalne dozowanie skalara w mieszalniku H (adjoint)

Projekt: artykuł B. Górecki, J. Szumbarski, „Adjoint-based optimal flow control with coupled passive
scalar transport” (wersja ulepszona, cel: Computers & Fluids). Kod: pakiet Python `hmix`.
Użytkownik: Jacek Szumbarski (PW, MEiL). Komunikacja po polsku; tekst artykułu po angielsku.

## Środowisko
- WSL2 Ubuntu 24 na laptopie (12 wątków, 26 GB RAM, 8 GB swap); użytkownik `Jacek` (nie root).
- Python: zawsze `.venv/bin/python` (Python 3.12, NumPy 2.5, SciPy 1.18, NLopt 2.11, Matplotlib 3.11).
- **Przed każdym ręcznym uruchomieniem obliczeń:**
  `export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1`
  (bez tego jeden proces zajmuje wszystkie rdzenie). `run_all.sh` robi to sam.
- Długie obliczenia (> kilka minut) uruchamiać w **tmux**, nigdy w pierwszym planie sesji Claude Code.
- Pamięć: optymalizacja n=13: ~3.5–4 GB/proces (najwyżej 6 równolegle); n=8: ~1.5 GB;
  robustness (tylko w przód): ~0.3 GB. `HMIX_MAX_LU` ogranicza liczbę zapamiętanych faktoryzacji LU.
- Po OOM-kill pracownika pula Pythona wisi — przerwać i wznowić z `--resume`.

## Model i dyskretyzacja (skrót)
- Kanał H: dwa kanały szer. 1 (y∈[0,1], [3,4]), długość 12, łącznik x∈[3,4]. ν=0.02, D=0.05, T=100.
- Brzegi: S1 dolny wlot (θ=0), S2 górny wlot (θ=1), napływ Poiseuille 6η(1−η);
  S3 górny wylot — sterowanie ciśnieniem P(t); S4 dolny wylot — mierzony strumień F(t); Γ ściany.
- Taylor–Hood P2/P1, siatki strukturalne h=1/n: n=8 (skany, BDF2 N=500), n=13 (robocza, BDF2 N=1000),
  n=18 (referencyjna / dane). Adjoint dyskretny (dokładny) i ciągły (z członem ATC).
- Konwencja: (∇u)_ij = ∂u_i/∂x_j, człon konwekcyjny (∇u)u.

## Struktura
- `hmix/` — solver, linsolve (StaleLU), parametrization (pwc, pwl, pwc:Ts+o), metrics, common.
- `scripts/run_opt.py` — sterownik optymalizacji (opcje: --case --reg --gamma --param --n --N --scheme
  --method lbfgsb|mma --adjoint --n-data --noise --seed --maxiter --stall --workers --resume).
  Blokady fcntl na przypadek (`*.lock`), logi dopisywane (`*.log`), checkpointy (`*_checkpoint.npz`).
- `scripts/verify_*.py`, `taylor_test.py`, `gradient_compare.py`, `mesh_convergence.py`, `jacobian_svd.py`,
  `robustness.py`, `summarize.py`.
- `scripts/fig_*.py` — rysunki artykułu (generowane wyłącznie z danych).
- `run_all.sh` — etapy 1 → 3 6 4 → 5 2 → 7 8 9 (+ 10: ziarna szumu i poziomy szumu).
- `results/opt/` — wyniki (json, npz, log); `results/targets/`; `results/robustness_n8|n13/`;
  `results/summary*/`; logi `run_all_stage*.log`. Nazwy przypadków:
  `{case}_{reg}[_g{gamma}]_{param}_n{n}[_nd{n_data}][_noise{x}[_s{seed}]]_{scheme}N{N}_{method}_{adj}`.

## Zasady
- **Nie usuwać ani nie nadpisywać niczego w `results/`** bez wyraźnej zgody. Stan na 7.12.2026:
  wszystkie obliczenia zakończone i zarchiwizowane (`/mnt/c/Users/jszum/Documents/hmix_archiwum`).
- Nie modyfikować `run_all.sh`, gdy jakiś etap jest w toku (bash czyta skrypt w trakcie działania).
- Każda zmiana konwencji (np. parametryzacji) = nowe obliczenia; stare wyniki przenosić do osobnego
  katalogu, nie mieszać.
- Bez „dirty tricks” (np. pomijania członu ATC) — ich wpływ tylko kwantyfikujemy.
- Po każdej zmianie solvera lub adjointu: `scripts/taylor_test.py` na małej siatce musi dawać rząd 2.
