# Impostazioni comuni degli script (da includere con: source "$(dirname "$0")/env.sh").
#
# Variabili d'ambiente (tutte facoltative):
#   PYTHON         interprete Python                                   (default: python3)
#   CONTAINER      immagine Apptainer/Singularity per i passi su CPU   (default: nessuna, si usa $PYTHON)
#   GPU_CONTAINER  immagine per i passi su GPU (training, predizioni)  (default: $CONTAINER)
#   RUNTIME        apptainer o singularity                             (default: apptainer)
#   WORKERS        processi paralleli per la simulazione               (default: numero di core - 2, almeno 1)
#
# Tutti i percorsi sono relativi alla radice del repository: i dati stanno in data/, i risultati in results/
# (gli script Python li leggono da li'). Per tenerli altrove basta che data/ e results/ siano link simbolici.

set -euo pipefail
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$REPO"

PYTHON=${PYTHON:-python3}
CONTAINER=${CONTAINER:-}
GPU_CONTAINER=${GPU_CONTAINER:-$CONTAINER}
RUNTIME=${RUNTIME:-apptainer}
NCORES=$(nproc 2>/dev/null || echo 2)
WORKERS=${WORKERS:-$(( NCORES > 3 ? NCORES - 2 : 1 ))}

# un thread per processo (la simulazione parallelizza per linee); cache di numba fuori dal repository
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1} OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-1} MKL_NUM_THREADS=${MKL_NUM_THREADS:-1}
export NUMBA_CACHE_DIR=${NUMBA_CACHE_DIR:-${TMPDIR:-/tmp}/numba-cache-throughput-transformer}

# py: passi su CPU; pygpu: passi su GPU (con --nv se si usa un container)
py() {
    if [ -n "$CONTAINER" ]; then "$RUNTIME" exec "$CONTAINER" python "$@"; else "$PYTHON" "$@"; fi
}
pygpu() {
    if [ -n "$GPU_CONTAINER" ]; then "$RUNTIME" exec --nv "$GPU_CONTAINER" python "$@"; else "$PYTHON" "$@"; fi
}
