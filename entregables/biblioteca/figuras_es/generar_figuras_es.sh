#!/bin/bash
# Genera las siete figuras de la tesis con los textos en espanol, con los mismos guiones del repositorio
# (scripts/documento/figuras.sh) y los mismos datos: solo cambia el texto dibujado (ver traducir_figuras.py).
#   bash entregables/biblioteca/figuras_es/generar_figuras_es.sh [carpeta de salida]
# Por defecto deja las figuras en entregables/biblioteca/latex/images/. Usar dentro de tmux (carga modelos en GPU).
set -euo pipefail
AQUI=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$AQUI/../../.." && pwd)   # raiz del repositorio (entregables/biblioteca/figuras_es -> ../../..)
source "$REPO/scripts/entorno.sh"
OUT=$(mkdir -p "${1:-$AQUI/../latex/images}" && cd "${1:-$AQUI/../latex/images}" && pwd)
G=${GPU:-$(gpu_libre)}
T=$AQUI/salida; mkdir -p $T/{a,b,c,d}
export TEXTOS_LOG=$AQUI/textos.log; : > "$TEXTOS_LOG"
TR="$PY $AQUI/traducir_figuras.py"
paso "qualitative";                                   $TR scripts/documento/e3_figuras.py --out $T/a --gpu $G
paso "workflow y differences";                        $TR scripts/documento/e3_figuras2.py --out $T/b --gpu $G
paso "overview";                                      $TR scripts/documento/e3_figura_resumen.py --out $T/c --gpu $G
paso "froc_test, baselines_test y crossdataset_test"; $TR scripts/documento/e3_figuras_test.py --out $T/d --gpu $G
cp $T/a/qualitative.png $T/b/workflow.png $T/b/differences.png $T/c/overview.png $T/d/{froc_test,baselines_test,crossdataset_test}.png "$OUT"/
paso "FIGURAS_ES_OK en $OUT"
