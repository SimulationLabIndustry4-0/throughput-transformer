#!/bin/bash
# Metodi analitici di confronto e loro validazione (CPU). Richiede data/v4/v4.npz (scripts/collect.sh v4) e, per il
# confronto sulle stesse linee BAS, le predizioni del modello finale (scripts/evaluate.sh final).
#
# Uso:   scripts/baselines.sh [passo ...]      (senza argomenti: tutti, nell'ordine)
#   hs     MVA approssimata di Hopp-Spearman: controllo sulla tabella della fonte, poi righe CONWIP dei test
#   bas    decomposizione BAS (Bierbooms et al.): catena esatta esponenziale, griglia di validazione di 800 casi e
#          varianti, decomposizione sulle righe BAS dei test (al piu' 1.000 linee per ruolo), variante AOR 2013 sulle
#          stesse linee (in NSHARD fette), modello finale sulle stesse linee
#   ddx    DDX contro Gershwin (1987), Tab. III-IV; validazione della MFM (model/valida_mfm.py)
# La DDX e la MFM sulle griglie di linee transfer stanno in scripts/evaluate.sh grids.

source "$(dirname "$0")/env.sh"

STEPS=("$@"); [ ${#STEPS[@]} -gt 0 ] || STEPS=(hs bas ddx)
NSHARD=8                           # fette della variante AOR (model/bas_aor_analisi.py ne legge 8)
mkdir -p results/v4 results/revisione

hs() {
    py model/baseline_hs.py
    py model/baseline_hs.py data/v4/v4.npz results/v4/baseline_hs.json
}

bas() {
    py model/esatta_esponenziale.py > results/revisione/bas_esatta_esponenziale.txt
    py model/valida_bas.py --workers "$WORKERS"
    for a2 in scv aor; do
        for pnff in cond unc; do py model/valida_bas_varianti.py --a2 $a2 --pnff $pnff --workers "$WORKERS"; done
    done
    py model/baseline_bas_dataset.py data/v4/v4.npz results/v4/baseline_bas.json --workers "$WORKERS" --max-lines 1000 \
        --roles test_short,test_iid,test_long,test_bn,test_perm,test_family
    for ((i = 0; i < NSHARD; i++)); do
        py model/bas_aor_dataset.py run --shard $i --nshard "$NSHARD" --workers "$WORKERS"
    done
    py model/bas_aor_dataset.py merge --nshard "$NSHARD" > results/revisione/bas_aor_merge.txt
    py model/bas_aor_analisi.py > results/revisione/bas_aor_analisi.txt
    py model/bas_stesse_linee.py results/v4/baseline_bas > results/revisione/bas_stesse_linee.txt
    py model/bas_stesse_linee.py results/v4/baseline_bas_aor > results/revisione/bas_stesse_linee_aor.txt
}

ddx() {
    mkdir -p results/guasti
    py model/verifica_g87.py > results/revisione/ddx_gershwin87.txt
    py model/valida_mfm.py
}

for st in "${STEPS[@]}"; do
    case $st in
        hs|bas|ddx) echo "== $st $(date +%T)"; $st ;;
        *) echo "passo sconosciuto: $st" >&2; exit 1 ;;
    esac
done
