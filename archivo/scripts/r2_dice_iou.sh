#!/bin/bash
# R2: Dice de cascada con acierto por IoU >= 0,1 / 0,5 (validacion por defecto; docs/r2_dice_iou_tabla2.md). Lanzar en tmux:
#   tmux new-session -d -s r2a "scripts/r2_dice_iou.sh GPU_CAMPEON GPU_EV10 && echo TERMINADO_OK || echo FALLO"
# Tercer argumento opcional `test`: Dice por IoU en la PRUEBA (codigo posterior al congelado; docs/sesion_apertura_prueba.md §0 g). Pasa por la guarda
# unica `roles.activar`: sin estado/PRUEBA_DESBLOQUEADA, `calcular --rol test` aborta antes de leer nada. Umbrales y Platt: los de la corrida de
# VALIDACION (--congelado); referencia de `cascada_top`: la corrida de PRUEBA de evaluar_seg (exp057/test, exp059/test). Salida en exp063.../test.
set -euo pipefail
GC=${1:?gpu del campeon}; GE=${2:?gpu de ev10}; ROL=${3:-val}
[ "$ROL" = val ] || [ "$ROL" = test ] || { echo "rol: val | test" >&2; exit 2; }
REPO=/home/pdjarrin/ProyectoIntegrador/TESIS/AUTONOMO/repo
B=/home/pdjarrin/ProyectoIntegrador/BreastMassFeatureExtraction; E=$B/outputs/experiments; PY=$B/.venv/bin/python
OUT=$E/exp063_r2_dice_iou; if [ "$ROL" = test ]; then OUT=$OUT/test; fi; DET=$E/exp048_ultra_digital; CESM=$E/exp047_cdd_cesm; INB=$E/exp059_inbreast
MIEMBROS="exp017_g2_05_5a29ab1d exp017_g3_07_db1f1c00 exp022_top3_s2 exp022_top3_s3 exp042_vd_cut_s11 exp042_vd_cut_s12 exp042_vd_cut_s13 exp042_vd_top3_s4 exp042_vd_top3_s5 exp042_vd_top3_s6"
cd $REPO; export PYTHONPATH=$REPO/src:/home/pdjarrin/ProyectoIntegrador/TESIS/DETECTOR/src
if [ "$ROL" = test ]; then $PY -c "from massfeat.autonomo import roles as R; R.activar('test')"; fi  # misma guarda: aborta antes de crear nada
mkdir -p $OUT/inbreast
cadena() {  # $1 sistema, $2 gpu
  for regla in cbis propio; do
    local extra=() extra_i=(--ref $INB/val)
    if [ "$ROL" = test ]; then
      extra=(--rol test --congelado $E/exp057_prueba_unica_saml/val/$1_$regla/evaluar_seg.json --ref $E/exp057_prueba_unica_saml/test)
      extra_i=(--rol test --congelado $INB/val/$1_$regla/evaluar_seg.json --ref $INB/test)
    fi
    [ "$1" = ev10 ] && extra+=(--detecciones $DET --miembros $MIEMBROS) && extra_i+=(--detecciones $INB/det --miembros $MIEMBROS)
    mkdir -p $OUT/$1_$regla $OUT/inbreast/$1_$regla
    $PY -m massfeat.autonomo.r2_dice_iou calcular --sistema $1 --regla $regla --cesm $CESM --gpu $2 --out $OUT/$1_$regla "${extra[@]}" \
      > $OUT/$1_$regla/log.txt 2> $OUT/$1_$regla/err.txt
    grep -q '^TERMINADO' $OUT/$1_$regla/log.txt
    $PY -m massfeat.autonomo.r2_dice_iou calcular --sistema $1 --regla $regla --externa inbreast --solo-externa --cesm $INB --gpu $2 \
      --out $OUT/inbreast/$1_$regla "${extra_i[@]}" > $OUT/inbreast/$1_$regla/log.txt 2> $OUT/inbreast/$1_$regla/err.txt
    grep -q '^TERMINADO' $OUT/inbreast/$1_$regla/log.txt
  done
}
cadena campeon $GC & p1=$!
sleep 30
cadena ev10 $GE & p2=$!
wait $p1; wait $p2
echo "TERMINADO_OK $(date -Is)" | tee $OUT/terminado.txt
