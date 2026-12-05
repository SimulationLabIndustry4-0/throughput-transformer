#!/bin/bash
# Valutazione: modello finale sui set di test, griglie DDX (simulazione, DDX, MFM, Transformer), analisi delle ablazioni.
#
# Uso:   scripts/evaluate.sh [passo ...]       (senza argomenti: final grids ablations)
#   final      modello finale M sulle righe di test di data/v6c/v6c.npz -> results/v6c/v6c_s{0,1}_eval/{metrics.json,
#              preds.npz}; con i pesi pubblicati (models/seed*.pt) se non c'e' un checkpoint addestrato in
#              results/v6c/M_alibi_360k_s{0,1}/model.pt (scripts/train.sh v6c). Poi results/v6c/righe_test.csv.gz (metadati
#              delle righe) e i numeri della Tab. 1 (model/numeri_tab1.py -> results/v6c/numeri_tab1.txt).
#   grids      griglie di linee transfer (DDX): reticolo (results/guasti, 600 linee + 98 a tre macchine), griglia casuale
#              indipendente (results/guasti2, 500 linee, K 3-80), casi di letteratura (results/benchmark_lett);
#              simulazione BBS + DDX, predizioni del Transformer (modello finale, e M_gen sul reticolo se addestrato), MFM, riassunti,
#              numeri della Tab. 2 (model/numeri_tab2_ddx.py -> results/v6c/numeri_tab2_ddx.txt).
#   ablations  analisi dei modelli v4 (M_gen e ablazioni, scripts/train.sh v4): tabelle, coppie test_bn, pavimenti
#              del rumore.

source "$(dirname "$0")/env.sh"

STEPS=("$@"); [ ${#STEPS[@]} -gt 0 ] || STEPS=(final grids ablations)

ckpt() {   # checkpoint del seme $1 del modello finale: addestrato se c'e', altrimenti pubblicato
    if [ -f "results/v6c/M_alibi_360k_s$1/model.pt" ]; then echo "results/v6c/M_alibi_360k_s$1/model.pt"
    else echo "models/seed$1.pt"; fi
}

final() {
    for s in 0 1; do
        OUT=results/v6c/v6c_s${s}_eval
        mkdir -p "$OUT"
        pygpu model/train_v3.py --data data/v6c/v6c.npz --out "$OUT" --eval-only "$(ckpt $s)"
    done
    py model/estrai_righe.py data/v6c/v6c.npz results/v6c/righe_test.csv.gz
    py model/numeri_tab1.py
}

grids() {
    py model/test_guasti.py --set reticolo --workers "$WORKERS" --out results/guasti
    py model/test_guasti.py --set casuale --workers "$WORKERS" --out results/guasti2
    py model/test_guasti.py --set benchmark --workers $(( WORKERS < 6 ? WORKERS : 6 )) --out results/benchmark_lett
    py model/valida_ddx.py
    for g in results/guasti results/guasti2 results/benchmark_lett; do
        for s in 0 1; do pygpu model/predici.py "$(ckpt $s)" $g/casi.json v6c_M_alibi_360k_s$s; done
    done
    # M_gen (v4, scripts/train.sh v4; nessun ingresso BBS, buffer BAS con b = N - 2), se addestrato: solo sul reticolo,
    # come nel paper
    for s in 0 1; do
        if [ -f results/v4/M_alibi_240k_s$s/model.pt ]; then
            pygpu model/predici.py results/v4/M_alibi_240k_s$s/model.pt results/guasti/casi.json
        fi
    done
    for g in results/guasti2 results/guasti results/benchmark_lett; do
        py model/test_mfm.py $g --workers "$WORKERS"
    done
    py model/analisi_guasti.py results/guasti
    py model/analisi_guasti.py results/guasti2
    py model/analisi_benchmark.py > results/benchmark_lett/analisi.txt
    py model/numeri_tab2_ddx.py
}

ablations() {
    mkdir -p results/revisione results/v4
    py model/analisi_v4.py
    py model/analisi_lstm.py > results/v4/ablazione_lstm.txt
    py model/analisi_gnn.py > results/v4/ablazione_gnn.txt
    py model/analisi_token.py > results/v4/ablazione_token.txt
    py model/coppie_test_bn.py data/v4/v4.npz results/v4/coppie_test_bn.csv.gz M_alibi_240k_s0 M_alibi_240k_s1 M_none_240k_s0
    py model/floor_family.py
}

for st in "${STEPS[@]}"; do
    case $st in
        final|grids|ablations) echo "== $st $(date +%T)"; $st ;;
        *) echo "passo sconosciuto: $st" >&2; exit 1 ;;
    esac
done
