# hmix — optymalne dozowanie skalara w mieszalniku H (adjoint)

Odtworzenie i rozszerzenie obliczeń z artykułu *Adjoint-based optimal flow control with coupled
passive scalar transport* (B. Górecki, J. Szumbarski). Czysty Python: numpy, scipy, matplotlib
(opcjonalnie NLopt dla MMA).

## Instalacja (Ubuntu 24 / WSL2)

```bash
unzip hmix.zip && cd hmix
./run_all.sh 0          # venv + pakiety (+ nlopt, jeśli się da)
```

Wyniki trafiają do `results/` (zmienna `HMIX_RESULTS` zmienia katalog).

## Etapy obliczeń

```bash
./run_all.sh 1          # weryfikacja: test Taylora gradientu + zbieżność siatkowa/czasowa (Euler wstecz)
./run_all.sh 1b         # weryfikacja schematu produkcyjnego BDF2 (test Taylora + zbieżność czasowa)
./run_all.sh 2          # odtworzenie artykułu (bez regularyzacji), n=13, L-BFGS-B vs MMA, adjoint dyskr. vs ciągły
./run_all.sh 3 4        # skan regularyzacji L2/H1/TV (krzywe L) + sterowania realizowalne pwc/pwl, n=8
./run_all.sh 5          # wybrane warianty na siatce produkcyjnej (GAMMA_PROD=... po obejrzeniu krzywych L)
./run_all.sh 6          # dane z drobniejszej siatki + szum 1% (bez "inverse crime")
./run_all.sh 7 8 9      # robustness, SVD jakobianu, zestawienia
```

Najlepiej w `tmux` lub z `nohup ./run_all.sh 3 4 > log34.txt 2>&1 &`. Przerwany etap można
uruchomić ponownie: gotowe przypadki (`results/opt/*.json`) są pomijane, a niedokończony można
wznowić z punktu kontrolnego przez `scripts/run_opt.py ... --resume`.

Zmienne: `N_PROD` (13), `N_SCAN` (8), `MAXIT` (100), `W` (liczba procesów skanów; 0 = automatycznie:
rdzenie fizyczne, ograniczone przez wolny RAM), `W_PROD` (10 – produkcja n=13, BDF2, N=1000,
ok. 1.5–2 GB na proces), `GAMMA_PROD` (1e-4).

### Orientacyjne czasy (1 proces, mierzone na 2-rdzeniowej maszynie w chmurze)

| siatka | niewiadome przepływu | krok prosty + adjoint (500 kroków) | pamięć / proces |
|---|---|---|---|
| n=8  | 16 tys. | ~1 min  | ~0.6 GB |
| n=13 | 41 tys. | ~3 min  | ~1.5 GB |

Jedna optymalizacja = 40–100 takich ewaluacji. Na Ryzenie z 12 procesami etap 3 (48 przypadków
na n=8) to rząd kilku godzin, etap 2 na n=13 – noc.

## Pojedyncze uruchomienia

```bash
.venv/bin/python scripts/run_opt.py --case step --reg TV --gamma 1e-5,1e-4 --n 8
.venv/bin/python scripts/run_opt.py --case rect --param pwc:1 --n 13 --method mma
.venv/bin/python scripts/robustness.py --pattern "step_*_n8_*" --mc 10
.venv/bin/python scripts/jacobian_svd.py --true smooth --n 8
.venv/bin/python scripts/summarize.py --pattern "*_n8_*"
```

Przypadki (`--case`): `smooth`, `step` – dane Q z P*(t) z Rys. 2/3 (parametry odczytane z rysunków);
`rect` – zadany profil dozowania (dwa trapezy), którego nie generuje żadne znane P.

## Model i numeryka

* Geometria: kanały y∈[0,1] i [3,4], długość 12, łącznik x∈[3,4]; S1/S2 wloty (u=(1,0), θ=0/1),
  S3 – wylot sterowany (pn − ν∂u/∂n = P(t)n), S4 – wylot pomiarowy (P=0). ν=0.02, D=0.05, T=100, N=500.
* MES Taylora–Hooda P2/P1 (skalar P2) na siatce strukturalnej o kroku 1/n (n=13 ≈ siatka z 2018 r.:
  8396 trójkątów, 17401 węzłów P2, 4503 węzłów P1).
* Czas: schemat pół-niejawny (Oseen), `--scheme be` (Euler wstecz, unosząca u^{n-1}) lub
  `--scheme bdf2` (BDF2, unosząca 2u^{n-1}-u^{n-2}, pierwszy krok Euler); skalar z u^n.
  Skany (etapy 3, 4, 6, 8): be, N=500. Produkcja (etapy 2, 5): bdf2, N=1000 (dt=0.1).
  Zbieżność czasowa (n=8, wzgl. N=4000): BDF2 przy dt=0.1 – 0.08% (smooth), 0.5% (step: 1. rząd
  przez skoki P* między węzłami czasu); Euler wstecz przy dt=0.2 – ok. 4% i zaniżony pik Q o ~5%.
* Stan początkowy: przepływ ustalony przy P=0, θ=0 (poza wlotem S2).
* Funkcjonał: J = dt/2 Σ (∫_S4 u_x θ − Q)², normalizowany przez J(P=0) jak w artykule.
* Regularyzacja (waga względna: f = J/J0 + γ·R): L2, H1 (∫P'²), TV (∫√(P'²+ε²)).
* Ograniczenia: 0 ≤ P ≤ 8 (`--alpha/--beta`).
* Układy liniowe: LU (SuperLU) odświeżane rzadko + GMRES; te same rozkłady (transponowane) w adjoincie.

### Adjoint

* `--adjoint discrete` (domyślnie): dokładny adjoint dyskretny – gradient zgodny z J do precyzji
  maszynowej (test Taylora: rząd 2.00). Ma strukturę równań (8)–(14) z artykułu: najpierw skalar
  sprzężony, potem przepływ ze źródłem η∇θ; człon (∇u)ᵀw pojawia się jawnie z nowszego kroku.
* `--adjoint continuous`: równania ciągłe (12)–(14) zdyskretyzowane tym samym schematem – jak w
  artykule; błąd gradientu ~1e-5–1e-4 (do raportu jako wynik).
* Gradient: dJ/dP(t) = ∫_**S3** w·n dS (w artykule błędnie S4); znak spójny z formą słabą z +∫_S3 P n·v
  po lewej stronie (w (16) jest odwrotnie).

## Struktura

```
hmix/mesh.py            siatka H, numeracja P2/P1, tagi brzegów
hmix/fem.py             składanie macierzy (masa, sztywność, dywergencja, konwekcja, bloki gradientów)
hmix/solver.py          HMixer: forward(), gradient(), gradient_r()
hmix/linsolve.py        LU + GMRES z zapamiętywaniem rozkładów
hmix/optimize.py        ControlProblem: L-BFGS-B / MMA, punkty kontrolne
hmix/regularization.py  L2/H1/TV;   hmix/parametrization.py  full / pwc:Ts / pwl:Ts
hmix/perturb.py         zaburzenia realizacji: polyline, hat, zoh, delay, lag, quant, noise
hmix/controls.py        P*(t) gładkie i nieciągłe;   hmix/common.py  dane Q, równoległość
scripts/                taylor_test, forward_fig4, mesh_convergence, run_opt, robustness,
                        jacobian_svd, summarize
```

## Co odesłać do analizy

`results/summary*/`, `results/robustness*/`, `results/svd/`, `results/convergence/`,
`results/opt/*.json` i `results/taylor_n8.txt` (pliki `.npz` są większe – w razie potrzeby).
```bash
tar czf wyniki.tgz results/summary* results/robustness* results/svd results/convergence results/opt/*.json results/*.txt
```
