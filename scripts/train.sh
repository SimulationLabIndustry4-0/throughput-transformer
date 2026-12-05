#!/bin/bash
# Training (model/train_v3.py) su una GPU. Ogni run scrive results/<gruppo>/<run>/{model.pt, metrics.json, preds.npz};
# il checkpoint tenuto e' quello con la MAPE piu' bassa su un campione fisso delle linee di validazione.
#
# Uso:   scripts/train.sh <gruppo> [run ...]          (senza run: tutte le run del gruppo, una dopo l'altra)
#   v6c  modello finale M sui quattro gruppi di linee (v6c.npz): M_alibi_360k_s0, M_alibi_360k_s1 (360.000 passi,
#        ~4 h ciascuno su una V100) = models/seed0.pt e models/seed1.pt
#   v4   M_gen e ablazioni sulle linee generali (v4.npz), 240.000 passi salvo l'MLP:
#        M_alibi_240k_s0/s1 (M_gen), M_none_240k_s0 (i: senza posizione), deepsets_240k_s0 (ii: senza attenzione),
#        lstm_240k_s0/s1 (iii), gnn_240k_s0/s1 e gnn_vn_240k_s0/s1 (iv), mlp_summary (v, 60.000 passi),
#        tok_moments_240k_s0/s1 e tok_q8_240k_s0/s1 (vi), deepsets_d352_240k_s0 (senza attenzione allargato),
#        M_alibi_60k_s0 (M_gen a 60.000 passi)
#   v3b  controlli su un milione di linee K 5-20 (v3b.npz): M_N1M_alibi_240k (3,44 M parametri),
#        L_N1M_alibi_240k (17,9 M parametri, picco del learning rate 3e-4)
# Esempio: scripts/train.sh v6c M_alibi_360k_s1

source "$(dirname "$0")/env.sh"

G=${1:?gruppo: v6c | v4 | v3b}; shift
declare -A ARGS
case $G in
    v6c) DATA=data/v6c/v6c.npz
        ARGS=([M_alibi_360k_s0]="--steps 360000"
              [M_alibi_360k_s1]="--steps 360000 --seed 1") ;;
    v4) DATA=data/v4/v4.npz
        ARGS=([M_alibi_240k_s0]="--steps 240000"
              [M_alibi_240k_s1]="--steps 240000 --seed 1"
              [M_alibi_60k_s0]=""
              [M_none_240k_s0]="--steps 240000 --pos none"
              [deepsets_240k_s0]="--steps 240000 --model deepsets"
              [deepsets_d352_240k_s0]="--steps 240000 --model deepsets --d 352"
              [mlp_summary]="--model mlp_summary --lr 1e-3"
              [lstm_240k_s0]="--steps 240000 --model lstm --layers 2"
              [lstm_240k_s1]="--steps 240000 --model lstm --layers 2 --seed 1"
              [gnn_240k_s0]="--steps 240000 --model gnn --layers 6"
              [gnn_240k_s1]="--steps 240000 --model gnn --layers 6 --seed 1"
              [gnn_vn_240k_s0]="--steps 240000 --model gnn_vn --layers 6"
              [gnn_vn_240k_s1]="--steps 240000 --model gnn_vn --layers 6 --seed 1"
              [tok_moments_240k_s0]="--steps 240000 --token moments"
              [tok_moments_240k_s1]="--steps 240000 --token moments --seed 1"
              [tok_q8_240k_s0]="--steps 240000 --token q8"
              [tok_q8_240k_s1]="--steps 240000 --token q8 --seed 1") ;;
    v3b) DATA=data/v3/v3b.npz
         ARGS=([M_N1M_alibi_240k]="--steps 240000"
               [L_N1M_alibi_240k]="--steps 240000 --d 512 --layers 8 --heads 8 --lr 3e-4") ;;
    *) echo "gruppo sconosciuto: $G" >&2; exit 1 ;;
esac

RUNS=("$@")
[ ${#RUNS[@]} -gt 0 ] || RUNS=($(printf '%s\n' "${!ARGS[@]}" | sort))
for RUN in "${RUNS[@]}"; do
    [ -n "${ARGS[$RUN]+x}" ] || { echo "run sconosciuta per $G: $RUN" >&2; exit 1; }
    OUT=results/$G/$RUN
    mkdir -p "$OUT"
    echo "== $G/$RUN $(date +%T): ${ARGS[$RUN]}"
    # shellcheck disable=SC2086
    pygpu model/train_v3.py --data "$DATA" --out "$OUT" ${ARGS[$RUN]}
done
