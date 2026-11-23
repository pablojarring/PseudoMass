#!/bin/bash
# Entregable 3 (18/11/2026): sistema con 4 detectores (E_4 + c_saml) en validacion, para comparar con el campeon.
# E_4 = los 4 Faster R-CNN con VinDr que nunca vieron CBIS test (exp042), elegidos por la sensibilidad media de la FROC
# de CBIS val (0,25-2 FP/img, tabla de exp041): cut_s11, cut_s13, cut_s12, top3_s4. Regla fijada antes de ver su cascada.
# No entrena, no congela nada y no toca estado/congelado.json ni la prueba. Reutiliza las predicciones guardadas de cada miembro
# y las corridas del campeon de exp057 (CBIS, TOMPEI, CDD-CESM) y exp059 (INbreast). Lanzar en tmux.
set -euo pipefail
REPO=/home/pdjarrin/ProyectoIntegrador/TESIS/AUTONOMO/repo
B=/home/pdjarrin/ProyectoIntegrador/BreastMassFeatureExtraction; E=$B/outputs/experiments; PY=$B/.venv/bin/python
SEGP=saml; X=$E/exp054_pseudo_sam; DET=$E/exp048_ultra_digital; CESM=$E/exp047_cdd_cesm
OUT=$E/exp064_e4_saml; INB=$E/exp059_inbreast
MIEMBROS="exp042_vd_cut_s11 exp042_vd_cut_s13 exp042_vd_cut_s12 exp042_vd_top3_s4"
cd $REPO; export PYTHONPATH=$REPO/src:/home/pdjarrin/ProyectoIntegrador/TESIS/DETECTOR/src
[ -e $OUT ] && { echo "YA existe $OUT"; exit 5; }
mkdir -p $OUT/val $OUT/inbreast/val $OUT/inbreast/det
SEGS="--exp $X --modelos ${SEGP}_s1 ${SEGP}_s2 ${SEGP}_s3 ${SEGP}_s4 --conjuntos c_$SEGP=${SEGP}_s1,${SEGP}_s2,${SEGP}_s3,${SEGP}_s4 --grupos $SEGP=${SEGP}_s1,${SEGP}_s2,${SEGP}_s3,${SEGP}_s4"
for r in cbis propio; do ln -s $E/exp057_prueba_unica_saml/val/campeon_$r $OUT/val/campeon_$r; ln -s $INB/val/campeon_$r $OUT/inbreast/val/campeon_$r; done
ln -s $DET/pred $OUT/inbreast/det/pred; ln -s $INB/ev10 $OUT/inbreast/det/cesm
G=${GPU:-1}
for r in cbis propio; do
  o=$OUT/val/ev10_$r; mkdir -p $o
  $PY -m massfeat.autonomo.evaluar_seg --rol val --regla $r --borde $SEGS --cesm $CESM --gpu $G --out $o \
    --detecciones $DET --miembros $MIEMBROS > $o/log.txt 2> $o/err.txt
  grep -q '^TERMINADO' $o/log.txt
  o=$OUT/inbreast/val/ev10_$r; mkdir -p $o
  $PY scripts/inbreast_evaluar_seg.py --rol val --regla $r --borde $SEGS --cesm $INB --gpu $G --out $o \
    --detecciones $OUT/inbreast/det --miembros $MIEMBROS > $o/log.txt 2> $o/err.txt
  grep -q '^TERMINADO' $o/log.txt
done
$PY -m massfeat.autonomo.prueba_unica tabla --out $OUT --rol val --seg $SEGP > $OUT/val/tabla.log
$PY -m massfeat.autonomo.prueba_unica tabla --out $OUT/inbreast --rol val --seg $SEGP > $OUT/inbreast/val/tabla.log
echo "TERMINADO_OK $(date -Is)" | tee -a $OUT/val/tabla.log
