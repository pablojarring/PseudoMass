#!/bin/bash
# De las bases descargadas a todo lo que leen los entrenamientos y las evaluaciones (carpeta `derived`, unos 45 GB).
# Antes hay que tener las bases en la carpeta de datos (docs/reproducir.md, seccion 2). Es determinista: dos ejecuciones
# dan los mismos archivos. No usa GPU. Si una carpeta ya esta hecha, se la salta.
#
#   scripts/sistema/preparar_datos.sh            lo que usa el sistema propuesto y las tres bases externas
#   scripts/sistema/preparar_datos.sh base       ademas, las imagenes en formato YOLO de la linea base
set -euo pipefail
source "$(dirname "$0")/../entorno.sh"
D=$($PY -c "from pseudomass import rutas; print(rutas.datos())")
cfg=configs/experiments
hecho() { [ -e "$1" ] && echo "ya esta: $1"; }

paso "pesos preentrenados (Mammo-CLIP, SAM)"
$PY -m pseudomass.datos.pesos
paso "CBIS-DDSM: indice, parches de 768 px y particion por paciente"
hecho $D/derived/cbis_ddsm_patches_768_c3/_patches.csv || $PY -m pseudomass.cli seg-prepare
$PY -m pseudomass.cli seg-split $cfg/exp002_segmentacion_roi_cbis.yaml
paso "CBIS-DDSM: mamografias a 1.536 px para los detectores"
hecho $D/derived/cbis_detection_1536/index.csv || $PY -m pseudomass.cli cascade-prepare $cfg/exp009_cascada_cbis.yaml --workers $CPUS
paso "CBIS-DDSM: parches de 1.536 px para la U-Net"
$PY -m pseudomass.segmentacion.entrenar_seg --preparar-hd
paso "VinDr-Mammo: mamografias a 1.280 px con sus cajas"
hecho $D/derived/vindr_detection_1280/index.csv || $PY -m pseudomass.cli det-prepare $cfg/exp003_detector_vindr.yaml --workers $CPUS
paso "VinDr-Mammo: recortes de 1.536 px de las 989 cajas de masa, para SAM"
hecho $D/derived/vindr_parches_1536_c45/parches.npz || $PY -m pseudomass.segmentacion.entrenar_caja preparar
paso "Bases externas: TOMPEI-CMMD, CDD-CESM e INbreast"
hecho $D/derived/tompei_cmmd_1536/index.csv || $PY -m pseudomass.datos.externas.tompei_cmmd --workers $CPUS
hecho $D/derived/cdd_cesm_1536/index.csv || $PY -m pseudomass.datos.externas.cdd_cesm preparar
hecho $D/derived/inbreast_1536/index.csv || $PY -m pseudomass.datos.externas.inbreast preparar
if [ "${1:-}" = base ]; then
  paso "CBIS-DDSM en formato YOLO, para la linea base"
  hecho $D/derived/cbis_yolo_1536/cbis_mass_1536.yaml || $PYY -m pseudomass.deteccion.datos_yolo $D/derived/cbis_yolo_1536
fi
paso "DATOS_OK"
