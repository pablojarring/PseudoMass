#!/bin/bash
# Prueba de un sistema REENTRENADO con este repositorio, en CBIS-DDSM, TOMPEI-CMMD, CDD-CESM e INbreast.
#
# Ningun entrenamiento lee una particion de prueba: los modelos se entrenan con las particiones de entrenamiento, y la epoca,
# los umbrales y la calibracion de Platt se eligen en validacion. La prueba se lee una sola vez, al final, con todo congelado.
# La tesis lo hizo el 21-22/11/2026 con sus pesos (scripts/sistema/apertura_prueba.sh, sobre los diez detectores de E_V10 y los
# congelados de estado/congelado*.json). Este guion hace lo mismo con los pesos que produce el reentrenamiento:
#
#   scripts/sistema/evaluar_prueba.sh congelar   despues de e4_saml_val.sh: sha256 de los pesos (E_4, c_saml, linea base y U-Net
#                                                que reajusta sus cajas) y de los JSON de validacion -> estado/congelado_reentrenado.json
#   scripts/sistema/evaluar_prueba.sh ensayo     ensayo general en VALIDACION (no lee la prueba): repite las cuatro cascadas con
#                                                --congelado en exp064_e4_saml/ensayo y exige que los umbrales y Platt recalculados
#                                                coincidan con los congelados y que la tabla salga igual (ensayo/comparacion_val.md)
#   scripts/sistema/evaluar_prueba.sh prueba     UNA vez. Exige estado/PRUEBA_DESBLOQUEADA, que crea a mano quien evalua despues de
#                                                congelar, y que nada haya cambiado desde el congelado
#
# Orden completo: preparar_datos.sh -> entrenar.sh -> linea_base/entrenar.sh -> predecir_val.sh -> e4_saml_val.sh ->
# evaluar_prueba.sh congelar -> evaluar_prueba.sh ensayo -> (touch estado/PRUEBA_DESBLOQUEADA) -> evaluar_prueba.sh prueba.
# Escribe exp064_e4_saml/test y exp064_e4_saml/inbreast/test (tabla.md, tabla.json), dice_condicionado_test.json (Fase 1 y Fase 2
# por separado) y test/comparacion_documento.md, la tabla de la prueba de la tesis al lado de la propia. Lanzar en tmux; con una GPU,
# unas 3 h. set -e: si un paso falla, para, y no se escribe TERMINADO_OK.
set -euo pipefail
ORDEN=${1:?uso: evaluar_prueba.sh congelar|ensayo|prueba}
source "$(dirname "$0")/../entorno.sh"   # REPO, PY, PYY, E, ESTADO, E4, paso, gpu_libre
X=$E/exp054_pseudo_sam; DET=$E/exp048_ultra_digital; CESM=$E/exp047_cdd_cesm; INB=$E/exp059_inbreast
OUT=$E/exp064_e4_saml; CONG=$ESTADO/congelado_reentrenado.json
SEGS="--exp $X --modelos saml_s1 saml_s2 saml_s3 saml_s4 --conjuntos c_saml=saml_s1,saml_s2,saml_s3,saml_s4 --grupos saml=saml_s1,saml_s2,saml_s3,saml_s4"
evaluar() {  # <rol> <carpeta> <regla> <orden> <opciones...>
  local rol=$1 o=$2 r=$3 orden=$4; shift 4; mkdir -p $o; paso "  ${o#$OUT/}"
  $PY $orden --rol $rol --regla $r --borde $SEGS --gpu $(gpu_libre) --out $o "$@" > $o/log.txt 2> $o/err.txt
  grep -q '^TERMINADO' $o/log.txt || { echo "FALLO $o (ver $o/err.txt)"; return 1; }
  [ $rol = test ] || grep -q 'ENSAYO congelado COINCIDE' $o/log.txt || { echo "ENSAYO NO COINCIDE en $o"; return 1; }
}
cascadas() {  # <rol> <carpeta>: las cuatro corridas (linea base y E_4, umbral de CBIS-DDSM y de cada base) con umbrales y Platt congelados
  local rol=$1 d=$2 r TRES="-m pseudomass.evaluacion.evaluar_seg" INBREAST=scripts/sistema/inbreast_evaluar_seg.py
  for r in cbis propio; do
    evaluar $rol $d/$rol/campeon_$r $r "$TRES" --cesm $CESM --congelado $OUT/val/campeon_$r/evaluar_seg.json
    evaluar $rol $d/$rol/ev10_$r $r "$TRES" --cesm $CESM --detecciones $DET --miembros $E4 --congelado $OUT/val/ev10_$r/evaluar_seg.json
    evaluar $rol $d/inbreast/$rol/campeon_$r $r $INBREAST --cesm $INB --congelado $OUT/inbreast/val/campeon_$r/evaluar_seg.json
    evaluar $rol $d/inbreast/$rol/ev10_$r $r $INBREAST --cesm $INB --detecciones $OUT/inbreast/det --miembros $E4 \
      --congelado $OUT/inbreast/val/ev10_$r/evaluar_seg.json
  done
  $PY -m pseudomass.evaluacion.prueba_unica tabla --out $d --rol $rol --seg saml > $d/$rol/tabla.log
  $PY -m pseudomass.evaluacion.prueba_unica tabla --out $d/inbreast --rol $rol --seg saml > $d/inbreast/$rol/tabla.log
}
[ -e $OUT/test ] && { echo "La prueba ya se evaluo ($OUT/test). No se repite."; exit 3; }

if [ "$ORDEN" = congelar ]; then
  [ -f $OUT/val/tabla.json ] && [ -f $OUT/inbreast/val/tabla.json ] || { echo "Falta la validacion: antes, scripts/sistema/e4_saml_val.sh"; exit 4; }
  [ -e $CONG ] && { echo "YA existe $CONG: no se sobrescribe"; exit 5; }
  $PY -m pseudomass.evaluacion.prueba_reentrenada congelar --out $OUT --destino $CONG
  exit 0
fi
[ -f $CONG ] || { echo "Falta $CONG: antes, evaluar_prueba.sh congelar"; exit 4; }
if [ "$ORDEN" = ensayo ]; then
  ENS=$OUT/ensayo
  [ -e $ENS ] && { echo "YA existe $ENS"; exit 5; }
  $PY -m pseudomass.evaluacion.prueba_reentrenada verificar --out $OUT --origen $CONG
  mkdir -p $ENS/val $ENS/inbreast/val
  paso "ensayo general en validacion"
  cascadas val $ENS
  $PY -m pseudomass.evaluacion.prueba_reentrenada comparar --rol val --a $OUT --b $ENS --nombres validacion ensayo \
    --salida $ENS/comparacion_val.md
  $PY -m pseudomass.evaluacion.prueba_reentrenada verificar --out $OUT --origen $CONG
  echo "ENSAYO_OK $(date -Is)" | tee -a $ENS/val/tabla.log
  exit 0
fi
[ "$ORDEN" = prueba ] || { echo "uso: evaluar_prueba.sh congelar|ensayo|prueba"; exit 1; }
[ -f $ESTADO/PRUEBA_DESBLOQUEADA ] || { echo "BLOQUEADA: falta $ESTADO/PRUEBA_DESBLOQUEADA (se crea a mano despues de congelar)"; exit 2; }

paso "0. el congelado coincide con el disco (lee solo pesos y JSON de validacion)"
$PY -m pseudomass.evaluacion.prueba_reentrenada verificar --out $OUT --origen $CONG
mkdir -p $OUT/test $OUT/inbreast/test
{ echo "inicio $(date -Is)"; git rev-parse HEAD 2>/dev/null || echo "sin git"; git status --short 2>/dev/null || true; } > $OUT/test/procedencia.txt
G=$(gpu_libre)

paso "1. linea base: sus doce detectores en las cuatro bases (con Ultralytics, por eso PYY)"
$PYY -m pseudomass.evaluacion.prueba_reentrenada linea_base_cbis --gpu $G > $OUT/test/pred_linea_base_cbis.log 2>&1
$PY -m pseudomass.evaluacion.prueba_reentrenada verificar --out $OUT --origen $CONG   # misma fusion y misma validacion que al congelar
$PYY -m pseudomass.evaluacion.campeon --rol test --gpu $G > $OUT/test/pred_linea_base_tompei.log 2>&1
$PYY -m pseudomass.datos.externas.cdd_cesm predecir --rol test --out $CESM --gpu $G > $OUT/test/pred_linea_base_cesm.log 2>&1
$PYY -m pseudomass.datos.externas.inbreast predecir --rol test --out $INB --gpu $G > $OUT/inbreast/test/pred_linea_base.log 2>&1
for f in $E/exp028_tompei_campeon/pred_test_ext.npz $CESM/pred_test_ext.npz $INB/pred_test_ext.npz; do [ -f $f ] || { echo "FALTA $f"; exit 4; }; done

paso "2. E_4: predicciones de los cuatro detectores"
# `cdd_cesm predecir` calcula tambien la linea base si no la encuentra en su carpeta (y eso pide Ultralytics): se enlaza la del
# paso 1, como hace predecir_val.sh en validacion
mkdir -p $DET/cesm; [ -e $DET/cesm/pred_test_ext.npz ] || ln -sfn $CESM/pred_test_ext.npz $DET/cesm/pred_test_ext.npz
$PY -m pseudomass.deteccion.factores_digital predecir --rol test --out $DET --gpu $G --miembros $E4 > $OUT/test/pred_e4.log 2>&1
$PY -m pseudomass.datos.externas.cdd_cesm predecir --rol test --out $DET/cesm --gpu $G --detectores $E4 > $OUT/test/pred_e4_cesm.log 2>&1
$PY -m pseudomass.datos.externas.inbreast predecir --rol test --out $INB/ev10 --gpu $G --detectores $E4 > $OUT/inbreast/test/pred_e4.log 2>&1
for m in $E4; do
  for f in $DET/pred_test/$m.npz $DET/cesm/pred_test/$m.npz $INB/ev10/pred_test/$m.npz; do [ -f $f ] || { echo "FALTA $f"; exit 4; }; done
done
ln -sfn $DET/pred_test $OUT/inbreast/det/pred_test

paso "3. cascadas completas con los umbrales y Platt de validacion (--congelado)"
cascadas test $OUT

paso "4. Fase 1 y Fase 2 por separado, y comparacion con la prueba de la tesis"
$PY scripts/documento/e3_dice_condicionado.py --rol test > $OUT/dice_condicionado_test.log 2>&1
$PY -m pseudomass.evaluacion.prueba_reentrenada comparar --rol test --a resultados/experiments/exp064_e4_saml --b $OUT \
  --nombres tesis reentrenado --salida $OUT/test/comparacion_documento.md
echo "TERMINADO_OK $(date -Is)" | tee -a $OUT/test/tabla.log
