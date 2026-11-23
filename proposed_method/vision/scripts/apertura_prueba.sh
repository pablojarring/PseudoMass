#!/bin/bash
# Apertura de la prueba unica (protocolo, enmienda 4, 21/11/2026). UNA sola vez, en tmux. Exige estado/PRUEBA_DESBLOQUEADA.
#  1. scripts/prueba_unica.sh test   -> campeon y E_V10 + c_saml (candidato registrado el 16/11; secundario) en CBIS test,
#                                        TOMPEI test_ext y CDD-CESM test_ext; predice los 10 miembros (superconjunto de E_4).
#  2. E_4 + c_saml (sistema de la tesis) con las mismas predicciones de miembros y los umbrales/Platt de exp064_e4_saml/val.
#  3. INbreast test_ext: campeon, E_V10 (exp059_inbreast) y E_4 (exp064_e4_saml/inbreast), umbrales de su val.
#  4. Fase 1 / Fase 2 por separado (scripts/e3_dice_condicionado.py --rol test).
# Cada paso verifica su congelado antes de leer la prueba; set -e: si algo falla, para.
set -euo pipefail
REPO=/home/pdjarrin/ProyectoIntegrador/TESIS/AUTONOMO/repo
B=/home/pdjarrin/ProyectoIntegrador/BreastMassFeatureExtraction; E=$B/outputs/experiments; PY=$B/.venv/bin/python
ESTADO=/home/pdjarrin/ProyectoIntegrador/TESIS/AUTONOMO/estado
X=$E/exp054_pseudo_sam; DET=$E/exp048_ultra_digital; CESM=$E/exp047_cdd_cesm; INB=$E/exp059_inbreast; O4=$E/exp064_e4_saml
E10="exp017_g2_05_5a29ab1d exp017_g3_07_db1f1c00 exp022_top3_s2 exp022_top3_s3 exp042_vd_cut_s11 exp042_vd_cut_s12 exp042_vd_cut_s13 exp042_vd_top3_s4 exp042_vd_top3_s5 exp042_vd_top3_s6"
E4="exp042_vd_cut_s11 exp042_vd_cut_s13 exp042_vd_cut_s12 exp042_vd_top3_s4"
SEGS="--exp $X --modelos saml_s1 saml_s2 saml_s3 saml_s4 --conjuntos c_saml=saml_s1,saml_s2,saml_s3,saml_s4 --grupos saml=saml_s1,saml_s2,saml_s3,saml_s4"
cd $REPO; export PYTHONPATH=$REPO/src:/home/pdjarrin/ProyectoIntegrador/TESIS/DETECTOR/src
[ -f $ESTADO/PRUEBA_DESBLOQUEADA ] || { echo "BLOQUEADA"; exit 2; }
gpu_libre() { nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | head -4 | sort -t, -k2 -nr | sed -n "1p" | cut -d, -f1; }
paso() { echo "=== $(date -Is) $*"; }

# 0. verificacion de los cuatro congelados (lee solo pesos y JSON de validacion)
$PY -m massfeat.autonomo.prueba_unica verificar --out $E/exp057_prueba_unica_saml --seg saml
$PY -m massfeat.autonomo.prueba_unica verificar --out $O4 --seg saml --congelado $ESTADO/congelado_e4.json
$PY -m massfeat.autonomo.prueba_unica verificar --out $O4/inbreast --seg saml --congelado $ESTADO/congelado_e4_inbreast.json
$PY -m massfeat.autonomo.prueba_unica verificar --out $INB --seg saml --congelado $ESTADO/congelado_ev10_inbreast.json

# 1. prueba registrada (campeon y E_V10)
paso "1. prueba_unica.sh test (campeon y E_V10)"
bash scripts/prueba_unica.sh test

# 2. E_4 en CBIS, TOMPEI y CDD-CESM
paso "2. E_4 + c_saml"
[ -e $O4/test/tabla.json ] && { echo "E_4 ya evaluado en prueba"; exit 3; }
mkdir -p $O4/test
for r in cbis propio; do ln -sfn $E/exp057_prueba_unica_saml/test/campeon_$r $O4/test/campeon_$r; done
{ echo "inicio $(date -Is)"; git rev-parse HEAD; } > $O4/test/procedencia.txt
for r in cbis propio; do
  o=$O4/test/ev10_$r; mkdir -p $o
  $PY -m massfeat.autonomo.evaluar_seg --rol test --regla $r --borde $SEGS --cesm $CESM --gpu $(gpu_libre) --out $o \
    --detecciones $DET --miembros $E4 --congelado $O4/val/ev10_$r/evaluar_seg.json > $o/log.txt 2> $o/err.txt
  grep -q '^TERMINADO' $o/log.txt
done
$PY -m massfeat.autonomo.prueba_unica tabla --out $O4 --rol test --seg saml > $O4/test/tabla.log

# 3. INbreast test_ext
paso "3. INbreast: predicciones del campeon y de los 10 miembros"
G=$(gpu_libre)
$B/.venv-yolo/bin/python -m massfeat.autonomo.externas.inbreast predecir --rol test --out $INB --gpu $G > $INB/pred_campeon_test.log 2>&1
$PY -m massfeat.autonomo.externas.inbreast predecir --rol test --out $INB/ev10 --gpu $G --detectores $E10 > $INB/pred_ev10_test.log 2>&1
ln -sfn $DET/pred_test $INB/det/pred_test
mkdir -p $O4/inbreast/det; ln -sfn $DET/pred_test $O4/inbreast/det/pred_test
for sis in campeon ev10; do for r in cbis propio; do   # E_V10 (exp059_inbreast)
  o=$INB/test/${sis}_$r; mkdir -p $o; extra=()
  [ $sis = ev10 ] && extra+=(--detecciones $INB/det --miembros $E10)
  $PY scripts/inbreast_evaluar_seg.py --rol test --regla $r --borde $SEGS --cesm $INB --gpu $(gpu_libre) --out $o \
    --congelado $INB/val/${sis}_$r/evaluar_seg.json "${extra[@]}" > $o/log.txt 2> $o/err.txt
  grep -q '^TERMINADO' $o/log.txt
done; done
$PY -m massfeat.autonomo.prueba_unica tabla --out $INB --rol test --seg saml > $INB/test/tabla.log
paso "3b. INbreast E_4"
mkdir -p $O4/inbreast/test
for r in cbis propio; do ln -sfn $INB/test/campeon_$r $O4/inbreast/test/campeon_$r; done
for r in cbis propio; do
  o=$O4/inbreast/test/ev10_$r; mkdir -p $o
  $PY scripts/inbreast_evaluar_seg.py --rol test --regla $r --borde $SEGS --cesm $INB --gpu $(gpu_libre) --out $o \
    --congelado $O4/inbreast/val/ev10_$r/evaluar_seg.json --detecciones $O4/inbreast/det --miembros $E4 > $o/log.txt 2> $o/err.txt
  grep -q '^TERMINADO' $o/log.txt
done
$PY -m massfeat.autonomo.prueba_unica tabla --out $O4/inbreast --rol test --seg saml > $O4/inbreast/test/tabla.log

# 4. fases por separado
paso "4. Fase 1 / Fase 2 por separado"
$PY scripts/e3_dice_condicionado.py --rol test > $O4/dice_condicionado_test.log 2>&1
paso "APERTURA_TERMINADA_OK"
