#!/bin/bash
# Genera las siete figuras del documento final desde las salidas guardadas y las compara con las de una carpeta.
#   scripts/documento/figuras.sh <carpeta de salida> [carpeta con las que hay que comparar]
# Las mamografias de ejemplo son de validacion. Las curvas y barras de la prueba se dibujan con sus resultados guardados, no se
# vuelve a inferir sobre ella (aun asi, el guion exige el archivo de desbloqueo, como todo lo que lee salidas de la prueba).
set -euo pipefail
source "$(dirname "$0")/../entorno.sh"
OUT=$(mkdir -p "${1:?uso: figuras.sh <salida> [comparar]}" && cd "$1" && pwd); REF=${2:-}; G=${GPU:-$(gpu_libre)}
T=$OUT/todas; mkdir -p $T/{a,b,c,d}
paso "qualitative";                                        $PY scripts/documento/e3_figuras.py --out $T/a --gpu $G
paso "workflow y differences";                             $PY scripts/documento/e3_figuras2.py --out $T/b --gpu $G
paso "overview";                                           $PY scripts/documento/e3_figura_resumen.py --out $T/c --gpu $G
paso "froc_test, baselines_test y crossdataset_test";      $PY scripts/documento/e3_figuras_test.py --out $T/d --gpu $G
cp $T/a/qualitative.png $T/b/workflow.png $T/b/differences.png $T/c/overview.png $T/d/{froc_test,baselines_test,crossdataset_test}.png $OUT/
[ -z "$REF" ] || $PY - "$OUT" "$REF" <<'PYEOF'
import sys
from pathlib import Path

import numpy as np
from PIL import Image

mal = 0
for f in sorted(Path(sys.argv[1]).glob("*.png")):
    a, b = (np.asarray(Image.open(p / f.name).convert("RGB")).astype(int) for p in (Path(sys.argv[1]), Path(sys.argv[2])))
    igual = a.shape == b.shape and np.array_equal(a, b)
    detalle = "identica" if igual else f"tamanos {a.shape} y {b.shape}" if a.shape != b.shape else f"{100 * (np.abs(a - b).max(2) > 8).mean():.2f} % de pixeles distintos"
    mal += not igual
    print(f"{f.name:24s} {detalle}")
sys.exit(1 if mal else 0)
PYEOF
paso "FIGURAS_OK"
