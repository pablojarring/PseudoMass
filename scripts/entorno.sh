# Entorno comun de los guiones: se carga con `source "$(dirname "$0")/../entorno.sh"`.
# Define REPO (raiz del repositorio), PY / PYY (Python general y con Ultralytics), E (experimentos), ESTADO, GPUS y CPUS.
# Las rutas salen de src/pseudomass/rutas.py (configs/paths.yaml o variables PSEUDOMASS_*).
# Lo propio de cada maquina (por ejemplo, que Python usar) va en configs/entorno.local.sh, que no esta en git:
#   PSEUDOMASS_PY=/ruta/.venv/bin/python
#   PSEUDOMASS_PY_YOLO=/ruta/.venv-yolo/bin/python
#   GPUS="0 1 2 3"      GPU que pueden usar los guiones de entrenamiento (por defecto, solo la 0)
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
GPUS_PEDIDAS=${GPUS:-}
[ -f "$REPO/configs/entorno.local.sh" ] && source "$REPO/configs/entorno.local.sh"
GPUS=${GPUS_PEDIDAS:-${GPUS:-0}}
CPUS=${CPUS:-24}
PY=${PSEUDOMASS_PY:-python3}
PYY=${PSEUDOMASS_PY_YOLO:-$PY}
export PYTHONPATH=$REPO/src${PYTHONPATH:+:$PYTHONPATH}
E=$($PY -c "from pseudomass import rutas; print(rutas.experimentos())")
ESTADO=$($PY -c "from pseudomass import rutas; print(rutas.estado())")
cd "$REPO"

# Los cuatro detectores del sistema final (E_4) y los diez del conjunto del que salen (E_V10).
E4="exp042_vd_cut_s11 exp042_vd_cut_s13 exp042_vd_cut_s12 exp042_vd_top3_s4"
E10="exp017_g2_05_5a29ab1d exp017_g3_07_db1f1c00 exp022_top3_s2 exp022_top3_s3 exp042_vd_cut_s11 exp042_vd_cut_s12 exp042_vd_cut_s13 exp042_vd_top3_s4 exp042_vd_top3_s5 exp042_vd_top3_s6"

paso() { echo "=== $(date '+%d/%m %H:%M:%S') $*"; }

# La GPU de $GPUS con mas memoria libre.
gpu_libre() {
  nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | awk -F', ' -v g=" $GPUS " 'index(g, " " $1 " ")' | sort -t, -k2 -nr | sed -n 1p | cut -d, -f1
}

# Lee ordenes de la entrada, una por linea con @GPU@ donde va el numero de GPU, y las reparte: una a la vez en cada GPU de $GPUS.
# Si alguna falla, sigue con las demas y al final devuelve 1.
repartir() {
  local d g pids=() mal=0
  d=$(mktemp -d); grep -v '^[[:space:]]*$' > "$d/cola" || true; : > "$d/fallos"
  for g in $GPUS; do
    ( while orden=$(flock "$d/llave" sh -c 'head -n 1 "$1"; sed -i 1d "$1"' _ "$d/cola") && [ -n "$orden" ]; do
        orden=${orden//@GPU@/$g}
        paso "GPU $g: $orden"
        bash -c "set -o pipefail; $orden" < /dev/null || echo "$orden" >> "$d/fallos"
      done ) & pids+=($!)
  done
  for g in "${pids[@]}"; do wait "$g" || mal=1; done
  if [ -s "$d/fallos" ]; then echo "FALLARON:"; cat "$d/fallos"; mal=1; fi
  rm -rf "$d"
  return $mal
}

# Escribe la orden que entrena un Faster R-CNN con su YAML, sin tocar la prueba; nada si ya esta entrenado.
orden_detector() {  # <nombre>
  local yaml; yaml=$(find configs/experiments -name "$1.yaml" | head -n 1)
  [ -n "$yaml" ] || { echo "No hay YAML de $1" >&2; return 1; }
  [ -f "$E/$1/faster_rcnn_r50_fpn/summary.json" ] && { echo "ya entrenado: $1" >&2; return 0; }
  echo "CUDA_VISIBLE_DEVICES=@GPU@ PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $PY -m pseudomass.cli det-train $yaml --sin-prueba > $E/$1_train.log 2>&1"
}
