#!/bin/bash
# Predicciones de validacion de los detectores (cada mamografia y su espejo) en CBIS-DDSM, TOMPEI-CMMD, CDD-CESM e INbreast.
# Son la entrada de `e4_saml_val.sh`. No lee ninguna particion de prueba. Lanzar en tmux (unos 15 min con una GPU).
#
#   scripts/sistema/predecir_val.sh                 los 4 detectores del sistema y la linea base
#   MIEMBROS="$E10" ...  o cualquier lista de detectores entrenados, en vez de los 4
#
# Necesita la linea base (scripts/linea_base/entrenar.sh, o sus salidas en la carpeta `campeon` de configs/paths.yaml).
set -euo pipefail
source "$(dirname "$0")/../entorno.sh"
MIEMBROS=${MIEMBROS:-$E4}; G=$(gpu_libre)
DET=$E/exp048_ultra_digital; BASE=$E/exp041_factores_digital; CESM=$E/exp047_cdd_cesm; INB=$E/exp059_inbreast
mkdir -p $DET/cesm $INB/ev10 $BASE $CESM

paso "detectores en CBIS-DDSM val y TOMPEI-CMMD val"
$PY -m pseudomass.deteccion.factores_digital predecir --out $BASE --gpu $G --miembros $MIEMBROS
mkdir -p $DET/pred; for m in $MIEMBROS; do [ -e $DET/pred/$m.npz ] || ln -sfn $BASE/pred/$m.npz $DET/pred/$m.npz; done
paso "linea base en las tres bases externas"   # sus miembros YOLOv11 y RT-DETR piden el entorno con Ultralytics
[ -f $E/exp028_tompei_campeon/pred_val_ext.npz ] || $PYY -m pseudomass.evaluacion.campeon --gpu $G --sin-referencia
[ -f $CESM/pred_val_ext.npz ] || $PYY -m pseudomass.datos.externas.cdd_cesm predecir --out $CESM --gpu $G
[ -f $INB/pred_val_ext.npz ] || $PYY -m pseudomass.datos.externas.inbreast predecir --out $INB --gpu $G
paso "detectores en CDD-CESM val e INbreast val"
# `cdd_cesm predecir` calcula tambien la linea base si no la encuentra en su carpeta: se enlaza la de arriba
[ -e $DET/cesm/pred_val_ext.npz ] || ln -sfn $CESM/pred_val_ext.npz $DET/cesm/pred_val_ext.npz
$PY -m pseudomass.datos.externas.cdd_cesm predecir --out $DET/cesm --gpu $G --detectores $MIEMBROS
$PY -m pseudomass.datos.externas.inbreast predecir --out $INB/ev10 --gpu $G --detectores $MIEMBROS
paso "PREDICCIONES_OK"
