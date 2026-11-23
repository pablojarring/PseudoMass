#!/usr/bin/env bash
# Cola de experimentos del 19/10/2026: exp003 (detector), exp004 (transferencia), exp001 (familias).
#
# Pensada para lanzarse y cerrar la sesion: todo queda en tmux y el estado en
# outputs/experiments/_queue/status.json. Cada trabajo espera a que una GPU tenga
# memoria libre suficiente (el servidor es compartido) y se reintenta si falla;
# el detector reanuda desde su ultima epoca.
#
#   bash scripts/exp_queue.sh            # lanza la cola en tmux (sesion exp-queue)
#   tmux attach -t exp-queue             # para mirarla
#   cat outputs/experiments/_queue/status.json
set -u
REPO="$(cd "$(dirname "$0")/.." && pwd)"
Q="$REPO/outputs/experiments/_queue"
STATUS="$Q/status.json"
MASSFEAT="$REPO/.venv/bin/massfeat"
PY="$REPO/.venv/bin/python"
CFG="$REPO/configs/experiments"
mkdir -p "$Q"

report() { "$PY" -m massfeat.utils.gpu "$STATUS" "$1" "$2" "${3:-{\}}"; }

# job LABEL ATTEMPTS COMANDO...   -> ejecuta, reintenta y anota el resultado
job() {
  local label="$1" attempts="$2"; shift 2
  local n
  for n in $(seq 1 "$attempts"); do
    report "$label" "iniciando" "{\"attempt\": $n}"
    "$@" >> "$Q/${label}.log" 2>&1
    local code=$?
    if [ "$code" -eq 0 ]; then
      report "$label" "terminado" "{\"finished\": \"$(date '+%F %T')\"}"
      return 0
    fi
    report "$label" "fallo_reintentando" "{\"exit_code\": $code, \"attempt\": $n, \"at\": \"$(date '+%F %T')\"}"
    sleep 180
  done
  report "$label" "FALLIDO" "{\"finished\": \"$(date '+%F %T')\", \"see\": \"$Q/${label}.log\"}"
  return 1
}

case "${1:-launch}" in
  launch)
    tmux has-session -t exp-queue 2>/dev/null && { echo "ya existe la sesion exp-queue"; exit 1; }
    tmux new-session -d -s exp-queue -n detector "bash $0 detector; bash"
    tmux new-window -t exp-queue -n rapidos "bash $0 rapidos; bash"
    echo "lanzado. Estado: $STATUS"
    ;;
  detector)
    export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=4
    cd "$REPO"
    job exp003 4 "$MASSFEAT" det-train "$CFG/exp003_detector_vindr.yaml" \
        --wait-gpu 5000 --status "$STATUS" --label exp003
    ;;
  rapidos)
    export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=4
    cd "$REPO"
    # Espera a que el detector haya reservado su memoria (primera epoca terminada), maximo 60 min,
    # para que los dos no elijan la misma GPU a la vez.
    for _ in $(seq 1 60); do
      "$PY" - "$STATUS" <<'PY' && break
import json, sys
try:
    s = json.load(open(sys.argv[1]))["exp003"]["state"]
except Exception:
    s = ""
sys.exit(0 if s in ("entrenando", "terminado", "FALLIDO") else 1)
PY
      sleep 60
    done
    job exp004 3 "$MASSFEAT" seg-transfer "$CFG/exp004_transferencia_vindr.yaml" \
        --wait-gpu 3000 --status "$STATUS" --label exp004
    job exp001 3 "$MASSFEAT" families-run "$CFG/exp001_familias_sobre_mascara_anotada.yaml" \
        --wait-gpu 2500 --status "$STATUS" --label exp001
    ;;
esac
