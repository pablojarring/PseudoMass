# Entorno comun de los guiones: se carga con `source "$(dirname "$0")/../entorno.sh"`.
# Define REPO (raiz del repositorio), PY / PYY (Python general y con Ultralytics), E (experimentos) y ESTADO.
# Las rutas salen de src/pseudomass/rutas.py (configs/paths.yaml o variables PSEUDOMASS_*).
# Lo propio de cada maquina (por ejemplo, que Python usar) va en configs/entorno.local.sh, que no esta en git:
#   PSEUDOMASS_PY=/ruta/.venv/bin/python
#   PSEUDOMASS_PY_YOLO=/ruta/.venv-yolo/bin/python
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
[ -f "$REPO/configs/entorno.local.sh" ] && source "$REPO/configs/entorno.local.sh"
PY=${PSEUDOMASS_PY:-python3}
PYY=${PSEUDOMASS_PY_YOLO:-$PY}
export PYTHONPATH=$REPO/src${PYTHONPATH:+:$PYTHONPATH}
E=$($PY -c "from pseudomass import rutas; print(rutas.experimentos())")
ESTADO=$($PY -c "from pseudomass import rutas; print(rutas.estado())")
cd "$REPO"
