#!/usr/bin/env bash
# Pełny zestaw obliczeń do artykułu (wersja 2: napływ Poiseuille'a na S1, S2; od 30.11.2026).
# Uruchamiaj etapami:  ./run_all.sh 1   (albo: ./run_all.sh 3 6 4)
# Każdy etap można przerwać i wznowić - gotowe wyniki są pomijane, przerwane optymalizacje
# wznawiają się z punktów kontrolnych.
#
# Kolejność:  1 (weryfikacja)  ->  3 6 4 (skany n=8)  ->  5 2 (produkcja n=13)  ->  7 8 9
#
# Zmienne:  N_PROD - siatka produkcyjna (13), N_SCAN - siatka skanów (8),
#           W - procesy dla skanów (0 = automatycznie wg RAM), W_PROD - dla produkcji (6),
#           W_VER - dla weryfikacji (6), MAXIT_SCAN / MAXIT - limity iteracji (100 / 150).
# Wszystko schematem BDF2. Skany: N=500 (dt=0.2). Produkcja: N=1000 (dt=0.1).
# Pamięć: proces produkcyjny (n=13, N=1000) ~3.5 GB w szczycie -> przy 26 GB najwyżej 6 procesów.
set -euo pipefail
# jeden wątek BLAS na proces: przy wielu procesach równoległych unika przeciążenia rdzeni
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "$(dirname "$0")"
N_PROD=${N_PROD:-13}
N_SCAN=${N_SCAN:-8}
MAXIT=${MAXIT:-150}
MAXIT_SCAN=${MAXIT_SCAN:-100}
W=${W:-0}
W_PROD=${W_PROD:-6}
W_VER=${W_VER:-6}
PROD="--scheme bdf2 --N 1000"
SCAN="--scheme bdf2 --N 500"
PY=".venv/bin/python"
[ -x "$PY" ] || PY=python3

stage() {
case "$1" in
0)  # instalacja (Ubuntu 24 / WSL2)
    sudo apt-get install -y python3-venv python3-pip
    python3 -m venv .venv
    .venv/bin/pip install -U pip
    .venv/bin/pip install -r requirements.txt
    .venv/bin/pip install nlopt || echo "nlopt niedostępny - MMA pominięte, zostaje L-BFGS-B"
    ;;
1)  # weryfikacja (~2 h przy W_VER=6):
    # (a) zbieżność po siatce (n=8,13,18,26; N=1000) i po kroku czasowym (n=13; N=250..4000)
    $PY scripts/verify_primal.py --space 8,13,18,26 --Nspace 1000 --time-n 13 \
        --Ntime 250,500,1000,2000,4000 --workers "$W_VER"
    $PY scripts/verify_analysis.py | tee results/verify_analysis.txt
    # (b) test Taylora (BE i BDF2) i porównanie gradientów (dyskretny/ciągły, z ATC i bez)
    $PY scripts/taylor_test.py 8 be   | tee results/taylor_n8_be.txt
    $PY scripts/taylor_test.py 8 bdf2 | tee results/taylor_n8_bdf2.txt
    for s in be bdf2; do
        $PY scripts/gradient_compare.py --n 8 --scheme $s --T 40 --N 100 \
            --out results/gradcmp_n8_${s}.json | tee results/gradcmp_n8_${s}.txt
    done
    $PY scripts/gradient_compare.py --n "$N_PROD" --scheme bdf2 --T 100 --N 1000 \
        --out results/gradcmp_n${N_PROD}_bdf2.json | tee results/gradcmp_n${N_PROD}_bdf2.txt
    ;;
2)  # odtworzenie artykułu (bez regularyzacji, dane z tej samej siatki): L-BFGS-B vs MMA, adjoint dyskretny vs ciągły
    METH=lbfgsb; $PY -c "import nlopt" 2>/dev/null && METH=lbfgsb,mma
    $PY scripts/run_opt.py --case smooth,step --reg none --n "$N_PROD" $PROD --method "$METH" \
        --adjoint discrete,continuous --init-n "$N_SCAN" --init-scheme bdf2 --init-N 500 --stall 1e-3 --maxiter "$MAXIT" --workers "$W_PROD" --resume
    ;;
3)  # skan regularyzacji (krzywe L) na siatce N_SCAN
    $PY scripts/run_opt.py --case smooth,step --reg L2,H1,TV --gamma 1e-6,1e-5,1e-4,1e-3,1e-2 \
        --n "$N_SCAN" $SCAN --maxiter "$MAXIT_SCAN" --workers "$W" --resume
    $PY scripts/run_opt.py --case smooth,step --reg none --n "$N_SCAN" $SCAN --maxiter "$MAXIT_SCAN" \
        --workers "$W" --resume
    ;;
4)  # sterowania realizowalne: odcinkowo stałe (cyfrowe) i łamane, optymalizowane wprost
    $PY scripts/run_opt.py --case smooth,step,rect2 --reg none --param pwc:0.5,pwc:1,pwc:2,pwc:4,pwl:1,pwl:2 \
        --n "$N_SCAN" $SCAN --maxiter "$MAXIT_SCAN" --workers "$W" --resume
    # rect2 (odpowiedź przy P=0 + trapezy): granice osiągalności; alpha=0 vs alpha=-4 (podciśnienie na S3)
    $PY scripts/run_opt.py --case rect2 --reg none,H1,TV --gamma 1e-5 --n "$N_SCAN" $SCAN --maxiter "$MAXIT_SCAN" --workers "$W" --resume
    $PY scripts/run_opt.py --case rect2 --reg none,H1,TV --gamma 1e-5 --alpha -4 --tag _am4 \
        --n "$N_SCAN" $SCAN --maxiter "$MAXIT_SCAN" --workers "$W" --resume
    ;;
5)  # produkcja: n=13, BDF2, N=1000, start z rozwiązań n=8, zatrzymanie na plateau
    G=${GAMMA_PROD:-1e-5}
    # (a) dane z siatki n=18, bez szumu i z szumem 1%; bez regularyzacji, H1, TV
    $PY scripts/run_opt.py --case smooth,step --reg none,H1,TV --gamma "$G" --n "$N_PROD" $PROD \
        --n-data 18 --noise 0,0.01 --init-n "$N_SCAN" --init-scheme bdf2 --init-N 500 --stall 1e-3 --maxiter "$MAXIT" --workers "$W_PROD" --resume
    # (b) cel nieosiągalny rect2: alpha=0 i alpha=-4
    $PY scripts/run_opt.py --case rect2 --reg none,TV --gamma "$G" --n "$N_PROD" $PROD \
        --init-n "$N_SCAN" --init-scheme bdf2 --init-N 500 --stall 1e-3 --maxiter "$MAXIT" --workers "$W_PROD" --resume
    $PY scripts/run_opt.py --case rect2 --reg none,TV --gamma "$G" --alpha -4 --tag _am4 --n "$N_PROD" $PROD \
        --init-n "$N_SCAN" --init-scheme bdf2 --init-N 500 --stall 1e-3 --maxiter "$MAXIT" --workers "$W_PROD" --resume
    # (c) sterowanie cyfrowe (odcinkowo stałe, Ts=1)
    $PY scripts/run_opt.py --case smooth,step,rect2 --reg none --param pwc:1 --n "$N_PROD" $PROD \
        --init-n "$N_SCAN" --init-scheme bdf2 --init-N 500 --stall 1e-3 --maxiter "$MAXIT" --workers "$W_PROD" --resume
    ;;
6)  # uczciwe dane: Q z drobniejszej siatki (n=18), bez i z szumem 1% - tu regularyzacja ma sens,
    # krzywe L powinny mieć wyraźny "narożnik" (wybór gamma do produkcji)
    $PY scripts/run_opt.py --case smooth,step --reg none,H1,TV --gamma 1e-6,1e-5,1e-4,1e-3 \
        --n "$N_SCAN" $SCAN --n-data 18 --noise 0,0.01 --maxiter "$MAXIT_SCAN" --workers "$W" --resume
    ;;
7)  # robustness wszystkich strategii
    $PY scripts/robustness.py --pattern "*_n${N_SCAN}_*" --mc 10 --out "robustness_n${N_SCAN}" --workers "$W"
    $PY scripts/robustness.py --pattern "*_n${N_PROD}_*" --mc 10 --out "robustness_n${N_PROD}" --workers "$W_PROD"
    ;;
8)  # SVD jakobianu w P* i w rozwiązaniach bez regularyzacji
    $PY scripts/jacobian_svd.py --true smooth --n "$N_SCAN" $SCAN --workers "$W"
    $PY scripts/jacobian_svd.py --true step --n "$N_SCAN" $SCAN --workers "$W"
    for f in results/opt/smooth_none_full_n${N_SCAN}_bdf2N500_lbfgsb_disc.npz \
             results/opt/step_none_full_n${N_SCAN}_bdf2N500_lbfgsb_disc.npz; do
        [ -f "$f" ] && $PY scripts/jacobian_svd.py --result "$f" --workers "$W"
    done
    ;;
10) # uzupełnienie (5.12): (a) inne realizacje szumu 1% (ziarna 2-5), (b) inne poziomy szumu (0.5%, 2%)
    $PY scripts/run_opt.py --case smooth,step --reg none,H1,TV --gamma 1e-6,1e-5 --n "$N_SCAN" $SCAN \
        --n-data 18 --noise 0.01 --seed 2,3,4,5 --maxiter "$MAXIT_SCAN" --workers "$W" --resume
    $PY scripts/run_opt.py --case smooth,step --reg none,H1,TV --gamma 1e-6,1e-5,1e-4,1e-3 \
        --n "$N_SCAN" $SCAN --n-data 18 --noise 0.005,0.02 --maxiter "$MAXIT_SCAN" --workers "$W" --resume
    ;;
11) # uzupełnienie po recenzji (7.12.2026): tablica 3, §4.1, §4.4, §5.6 + rys. 7 z danych lokalnych
    mkdir -p results/figs
    $PY scripts/aux_checks.py steady pwc_best theta gc_dt
    $PY scripts/fig_param_svd.py --res results/opt --svd results/svd --outdir results/figs \
        --flux results/targets/Q_step_n${N_SCAN}_T100_N500_bdf2_poiseuille.npz
    ;;
9)  # zestawienia i wykresy
    $PY scripts/summarize.py --pattern "*_n${N_SCAN}_*"
    cp -r results/summary "results/summary_n${N_SCAN}"
    $PY scripts/summarize.py --pattern "*_n${N_PROD}_*" || echo "(brak wynikow n=${N_PROD} - pomijam)"
    ;;
*)  echo "nieznany etap $1"; exit 1 ;;
esac
}

mkdir -p results
for s in "$@"; do
    echo "===== etap $s  $(date) ====="
    stage "$s" 2>&1 | tee -a "results/run_all_stage$s.log"
done
