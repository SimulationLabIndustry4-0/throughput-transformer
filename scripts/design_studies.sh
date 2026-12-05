#!/bin/bash
# Studi di progetto della Sez. 6 del paper (Transformer come valutatore in una ricerca di buffer). Usano il modello finale
# (caso_buffer/surrogato.py: results/v6c/M_alibi_360k_s{0,1}/model.pt se addestrato, altrimenti i pesi pubblicati
# models/seed{0,1}.pt). Linea a camme: il paper usa i cammini della corsa IN LOTTO (gpu_lotto.py, 9 s su una V100),
# trasformati in un metodo a se' da lotto_come_metodo.py (gpu_v6cL.json): pilota, verifica, simulazione finale e
# riassunto girano con TH_MODEL=v6cL, cosi' che tempo e progetti vengano dalla stessa corsa (uscite *_v6cL.*,
# riassunto_v6cL.txt, frontiere_v6cL.csv). La corsa una configurazione alla volta (gpu.py) serve solo
# al confronto dei cammini dentro gpu_lotto.py. Con TH_MODEL=<cartella> si usa un altro modello addestrato
# (results/<cartella>/M_alibi_360k_s*). Il secondo studio (studio_cpu.py, analisi_studio.py) legge sempre
# gpu_<istanza>.json, cioe' il modello finale. Uscite in results/caso_buffer/.
#
# Uso:   scripts/design_studies.sh [passo ...]   (senza argomenti: tutti i passi, nell'ordine)
#   camshaft-gpu    linea a camme (10 macchine, 128 configurazioni di riparazione): istanze, cammino greedy del
#                   buffer minimo con il Transformer (una configurazione alla volta, poi in lotto: quella del paper)
#   camshaft-cpu    stessa linea: simulazione dei punti dei cammini (pilota), cammini guidati da DDX, MFM e simulazione
#                   (SAA con 2,5e5, 1e6 e 2e7 pezzi), verifica lungo i cammini e simulazione finale dei progetti, riassunti
#   study-gpu       secondo studio, 20 istanze sintetiche (7 linee): ricerca locale con il Transformer
#   study-cpu       secondo studio: verifica, ricerche SAA e DDX, valutazione finale (una istanza alla volta), riassunto
# Costo indicativo: la parte CPU della linea a camme richiede ordini di 10^5 core-secondi (la ricerca SAA con 2e7 pezzi
# da sola ~136 ore-core); il secondo studio ~1.400-50.000 core-secondi per istanza. Le parti in SAA_PARTS / il numero di
# worker non cambiano i risultati (semi fissi per configurazione).

source "$(dirname "$0")/env.sh"

STEPS=("$@"); [ ${#STEPS[@]} -gt 0 ] || STEPS=(camshaft-gpu camshaft-cpu study-gpu study-cpu)
SC=results/caso_buffer/scenario
SAA_PARTS=${SAA_PARTS:-3}          # fette della ricerca SAA con 2e7 pezzi (3 nel paper, una per nodo)
export TH_MODEL=${TH_MODEL:-v6c}   # Transformer degli studi (metodo "v6c" nei riassunti della linea a camme)

cpu() { py caso_buffer/scenario/cpu.py "$@" --workers "$WORKERS"; }
fin() { py caso_buffer/scenario/finale.py "$@" --workers "$WORKERS"; }

camshaft_gpu() {
    mkdir -p $SC
    py caso_buffer/scenario/prepara.py
    pygpu caso_buffer/scenario/gpu.py            # -> gpu_$TH_MODEL.json (fp32)
    pygpu caso_buffer/scenario/gpu_lotto.py      # -> gpu_${TH_MODEL}_lotto.json (valutazioni in lotto, confronto con gpu.py)
    py caso_buffer/scenario/lotto_come_metodo.py --base "$TH_MODEL"   # -> gpu_${TH_MODEL}L.json (metodo del paper)
}

camshaft_cpu() (                                 # sottoshell: TH_MODEL cambia solo qui
    export TH_MODEL=${TH_MODEL}L                 # cammini della corsa in lotto (v6cL): numeri della Sez. 6
    py caso_buffer/scenario/controllo_fonte.py > $SC/controllo_fonte.txt
    cpu pilota                                   # punti dei cammini del Transformer simulati (10 rep x 2e6 pezzi)
    cpu pilota_ana                               # DDX e MFM sugli stessi punti
    # prima corsa (tempi): ricerche fermate 12 passi dopo l'obiettivo piu' alto, come le userebbe un progettista
    for m in ddx mfm; do cpu ana --method $m --extra 12; mv $SC/${m}_0.json $SC/corsa1_${m}_0.json; done
    cpu saa --M 1000000 --extra 12; mv $SC/saa_M1000k_0.json $SC/corsa1_saa_M1000k_0.json
    for ((i = 0; i < SAA_PARTS; i++)); do cpu saa --M 20000000 --extra 12 --part $i/$SAA_PARTS; done
    # seconda corsa: cammini interi fino a N = 40 ovunque, usati dalla verifica lungo il cammino
    for m in ddx mfm; do cpu ana --method $m --extra 400; done
    for r in 0 1 2 3 4; do
        cpu saa --M 1000000 --extra 400 --srep $r
        cpu saa --M 250000 --extra 400 --srep $r
    done
    # verifica lungo i cammini e simulazione finale dei progetti (50 rep x 4e6 pezzi)
    fin --saa 1000,20000,1000r1,1000r2,1000r3,1000r4
    fin --saa 250,250r1,250r2,250r3,250r4,1000 --verify saa250k --out finale_saa250.json
    # costo della sola verifica, un metodo alla volta
    for m in "$TH_MODEL" saa1000k saa20000k mfm ddx; do
        fin --saa 1000,20000 --verify $m --solo-verifica --out verifica_sola_$m.json
    done
    fin --saa 250 --verify saa250k --solo-verifica --out verifica_sola_saa250k.json
    py caso_buffer/scenario/analisi_pilota.py
    py caso_buffer/scenario/analisi.py           # -> riassunto_v6cL.txt, frontiere_v6cL.csv
)

study_gpu() {
    mkdir -p results/caso_buffer/studio
    py caso_buffer/studio_prepara.py
    pygpu caso_buffer/studio_gpu.py
}

study_cpu() {
    N=$(py -c "import json; print(len(json.load(open('results/caso_buffer/studio/istanze.json'))))")
    for ((i = 0; i < N; i++)); do py caso_buffer/studio_cpu.py --idx $i --workers "$WORKERS"; done
    pygpu caso_buffer/pred_soluzioni.py
    py caso_buffer/analisi_studio.py
}

for st in "${STEPS[@]}"; do
    case $st in
        camshaft-gpu) echo "== $st $(date +%T)"; camshaft_gpu ;;
        camshaft-cpu) echo "== $st $(date +%T)"; camshaft_cpu ;;
        study-gpu) echo "== $st $(date +%T)"; study_gpu ;;
        study-cpu) echo "== $st $(date +%T)"; study_cpu ;;
        *) echo "passo sconosciuto: $st" >&2; exit 1 ;;
    esac
done
