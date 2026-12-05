#!/bin/bash
# Generazione degli split del dataset con sim/gen_v3.py, a blocchi (scripts/blocks/<campagna>.txt).
#
# Uso:   scripts/generate.sh <campagna> [TASK NTASKS]
#   campagna  v3   griglia del 2023 (grid), train K 5-20, test_long K 21-40, test_perm      -> data/v3
#             v3b  test a 20 repliche: test_iid, test_short, test_xlong, test_bn          -> data/v3
#             v4   train4 (1M linee generali, K 2-40), test_xxlong K 81-100             -> data/v4
#             v5   train5 (600k linee: BBS, guasti, buffer fino a 40), test5               -> data/v5
#             v6   train6 (500k linee, 40% linee transfer, K 2-60), test6 K 2-80          -> data/v6
#             v6c  train6c (40k linee transfer BBS: buffer 1-4, riparazioni lunghe), test6c -> data/v6c
#   TASK NTASKS   facoltativi: esegue solo i blocchi TASK, TASK+NTASKS, TASK+2*NTASKS, ... (per dividere il lavoro
#                 fra piu' macchine o fra i task di un job array; default: tutti i blocchi, 0 1).
#
# Ogni riga del file dei blocchi e' "split start count reps": le linee start .. start+count-1 dello split, simulate
# con reps repliche. I blocchi gia' scritti si saltano, quindi lo script si puo' rilanciare dopo un'interruzione.
# Ogni linea e' determinata da (split, line_id): il risultato non dipende da come si dividono i blocchi.
#
# Struttura delle cartelle (come per il paper): data/v4, data/v5, data/v6 e data/v6c riusano per link simbolici gli split
# delle campagne precedenti, cosi' scripts/collect.sh raccoglie in ogni .npz esattamente gli split di quella campagna:
#   v4.npz = v3 {grid, test_perm, test_bn, test_short, test_iid, test_long, test_xlong} + train4 + test_xxlong
#   v5.npz = v4.npz + train5 + test5
#   v6.npz = v5.npz + train6 + test6
#   v6c.npz = v6.npz + train6c + test6c        (dati del modello finale: quattro gruppi di linee di addestramento)
# Solo v4.npz (M_gen e ablazioni) e v6c.npz (modello finale) si raccolgono e si usano per l'addestramento: v5 e v6 sono
# tappe della generazione.
# v3 e v3b servono solo ai test (e ai modelli di controllo addestrati su K 5-20); vanno generati prima di v4.
# Ordine: v3, v3b, v4, v5, v6, v6c.
#
# Costo indicativo (somma su tutte le campagne, paper): circa 1.700 ore-core su Intel Xeon Gold 5120 (sugli AMD EPYC 7301
# del cluster del paper la stessa generazione e' circa 4 volte piu' lenta a pieno carico).

source "$(dirname "$0")/env.sh"

C=${1:?campagna: v3 | v3b | v4 | v5 | v6 | v6c}
TASK=${2:-0}; NTASKS=${3:-1}
BLOCKS=scripts/blocks/$C.txt
[ -f "$BLOCKS" ] || { echo "file dei blocchi mancante: $BLOCKS" >&2; exit 1; }

link() {   # link <campagna di destinazione> <campagna di origine> <split...>
    local dst=$1 src=$2; shift 2
    mkdir -p data/$dst
    for sp in "$@"; do ln -sfn ../$src/$sp data/$dst/$sp; done
}

case $C in
    v3|v3b) OUT=data/v3 ;;
    v4) OUT=data/v4; link v4 v3 grid test_perm test_bn test_short test_iid test_long test_xlong ;;
    v5) OUT=data/v5; link v5 v4 grid test_perm test_bn test_short test_iid test_long test_xlong test_xxlong train4 ;;
    v6) OUT=data/v6; link v6 v4 grid test_perm test_bn test_short test_iid test_long test_xlong test_xxlong train4
        link v6 v5 train5 test5 ;;
    v6c) OUT=data/v6c; link v6c v4 grid test_perm test_bn test_short test_iid test_long test_xlong test_xxlong train4
         link v6c v5 train5 test5
         link v6c v6 train6 test6 ;;
    *) echo "campagna sconosciuta: $C" >&2; exit 1 ;;
esac
mkdir -p "$OUT"

echo "campagna $C -> $OUT, blocchi $TASK/$NTASKS di $BLOCKS, $WORKERS worker, inizio $(date +%T)"
T0=$(date +%s)
awk -v t="$TASK" -v N="$NTASKS" 'NF == 4 && (NR - 1) % N == t' "$BLOCKS" | while read -r split start count reps; do
    py sim/gen_v3.py --split "$split" --start "$start" --count "$count" --reps "$reps" \
        --workers "$WORKERS" --out "$OUT" 2>&1 | grep -v "linee, " || true
done
echo "fine $(date +%T), durata $(( $(date +%s) - T0 )) s"
