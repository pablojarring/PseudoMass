#!/bin/bash
# Evalua el sistema final en validacion: los 4 detectores (E_4) con las 4 U-Net (c_saml), y la linea base con las mismas masas.
# E_4 = los 4 Faster R-CNN con VinDr que nunca vieron la prueba de CBIS-DDSM, elegidos por la sensibilidad media de la FROC de su
# validacion (0,25-2 FP/img, tabla de exp041). La regla se fijo el 18/11/2026, antes de ver la evaluacion del sistema.
# No entrena, no congela nada y no lee ninguna particion de prueba. Lanzar en tmux (unos 45 min con una GPU).
#
#   scripts/sistema/e4_saml_val.sh                  escribe en exp064_e4_saml (si ya existe, no hace nada)
#   OUT=/otra/carpeta scripts/sistema/e4_saml_val.sh
#
# Antes: scripts/sistema/entrenar.sh y scripts/sistema/predecir_val.sh. Si las corridas de la linea base ya estan calculadas
# (exp057 y exp059, scripts/sistema/prueba_unica.sh val e inbreast_val.sh), las enlaza; si no, las calcula.
set -euo pipefail
source "$(dirname "$0")/../entorno.sh"   # REPO, PY, PYY, E, ESTADO, E4
SEGP=saml; X=$E/exp054_pseudo_sam; DET=$E/exp048_ultra_digital; CESM=$E/exp047_cdd_cesm; INB=$E/exp059_inbreast
OUT=${OUT:-$E/exp064_e4_saml}; G=${GPU:-$(gpu_libre)}
[ -e $OUT ] && { echo "YA existe $OUT"; exit 5; }
mkdir -p $OUT/val $OUT/inbreast/val $OUT/inbreast/det
ln -s $DET/pred $OUT/inbreast/det/pred; ln -s $INB/ev10 $OUT/inbreast/det/cesm
SEGS="--exp $X --modelos ${SEGP}_s1 ${SEGP}_s2 ${SEGP}_s3 ${SEGP}_s4 --conjuntos c_$SEGP=${SEGP}_s1,${SEGP}_s2,${SEGP}_s3,${SEGP}_s4 --grupos $SEGP=${SEGP}_s1,${SEGP}_s2,${SEGP}_s3,${SEGP}_s4"

evaluar() {  # <carpeta de salida> <regla del umbral> <orden> <opciones...>
  local o=$1 r=$2 orden=$3; shift 3; mkdir -p $o; paso "${o#$OUT/}"
  $PY $orden --rol val --regla $r --borde $SEGS --gpu $G --out $o "$@" > $o/log.txt 2> $o/err.txt
  grep -q '^TERMINADO' $o/log.txt
}
TRES="-m pseudomass.evaluacion.evaluar_seg"; INBREAST=scripts/sistema/inbreast_evaluar_seg.py
for r in cbis propio; do
  hecha=$E/exp057_prueba_unica_saml/val/campeon_$r
  if [ -f $hecha/evaluar_seg.json ]; then ln -s $hecha $OUT/val/campeon_$r; else evaluar $OUT/val/campeon_$r $r "$TRES" --cesm $CESM; fi
  hecha=$INB/val/campeon_$r
  if [ -f $hecha/evaluar_seg.json ]; then ln -s $hecha $OUT/inbreast/val/campeon_$r; else evaluar $OUT/inbreast/val/campeon_$r $r $INBREAST --cesm $INB; fi
  evaluar $OUT/val/ev10_$r $r "$TRES" --cesm $CESM --detecciones $DET --miembros $E4
  evaluar $OUT/inbreast/val/ev10_$r $r $INBREAST --cesm $INB --detecciones $OUT/inbreast/det --miembros $E4
done
$PY -m pseudomass.evaluacion.prueba_unica tabla --out $OUT --rol val --seg $SEGP > $OUT/val/tabla.log
$PY -m pseudomass.evaluacion.prueba_unica tabla --out $OUT/inbreast --rol val --seg $SEGP > $OUT/inbreast/val/tabla.log
echo "TERMINADO_OK $(date -Is)" | tee -a $OUT/val/tabla.log
