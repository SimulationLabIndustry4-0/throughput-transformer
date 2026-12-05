#!/bin/bash
# Raccolta dei parquet del generatore in un .npz piatto (model/collect_v3.py): token di stazione, feature globali,
# etichette, ruoli (train / val / test, famiglia esclusa = uniforme). Serve molta memoria per v4 e v6c (ordine 100-200 GB).
#
# Uso:   scripts/collect.sh <campagna>
#   v3   data/v3 -> data/v3/v3.npz              (prima di generare v3b, come nel paper)
#   v3b  data/v3 -> data/v3/v3b.npz e v3bim.npz (famiglia esclusa uniforme / bimodale; tutti gli split di data/v3)
#   v4   data/v4 -> data/v4/v4.npz
#   v6c  data/v6c -> data/v6c/v6c.npz           (dati del modello finale)
# I ruoli si ricavano da (split, line_id) con una funzione di hash: le stesse linee hanno lo stesso ruolo in ogni .npz.

source "$(dirname "$0")/env.sh"

C=${1:?campagna: v3 | v3b | v4 | v6c}
collect() {   # collect <radice> <uscita> <famiglia esclusa>
    rm -f "$2"
    py model/collect_v3.py "$1" "$2" --holdout "$3"
    if [ -f "$2" ] && command -v sha256sum >/dev/null; then sha256sum "$2" > "$2.sha256"; fi
}
case $C in
    v3) collect data/v3 data/v3/v3.npz uniform ;;
    v3b) collect data/v3 data/v3/v3b.npz uniform
         collect data/v3 data/v3/v3bim.npz bimodal ;;
    v4|v6c) collect data/$C data/$C/$C.npz uniform ;;
    *) echo "campagna sconosciuta: $C" >&2; exit 1 ;;
esac
