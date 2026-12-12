#!/bin/bash
# Linea base de la tesis: el conjunto de 12 detectores (8 Faster R-CNN, 3 YOLOv11 y 1 RT-DETR) con la U-Net ConvNeXt-T.
# Dos de los Faster R-CNN (exp017_g2_05_5a29ab1d y exp022_top3_s2) entrenaron tambien con cajas de VinDr-Mammo; los otros diez
# miembros y la U-Net, solo con CBIS-DDSM. Cada paso se salta lo que ya esta hecho. Lanzar en tmux.
#
#   scripts/linea_base/entrenar.sh              todo, en orden (unas 18 horas de GPU H200)
#   scripts/linea_base/entrenar.sh frcnn        los 8 Faster R-CNN
#   scripts/linea_base/entrenar.sh ultralytics  YOLOv11-L (2 semillas), YOLOv11-X y RT-DETR-X
#   scripts/linea_base/entrenar.sh segmentador  la U-Net ConvNeXt-T (la misma que reajusta las cajas del sistema propuesto)
#   scripts/linea_base/entrenar.sh conjunto     predice la validacion de CBIS-DDSM, calibra, funde y reajusta
#
# Las salidas de los miembros Ultralytics y del conjunto van a la carpeta `campeon` de configs/paths.yaml. Nada lee la prueba:
# con ella se midio una vez la linea base congelada, en octubre (`--roles val test` de cada modulo).
# Antes: scripts/sistema/preparar_datos.sh base.
set -euo pipefail
source "$(dirname "$0")/../entorno.sh"
FRCNN="exp017_g2_05_5a29ab1d exp017_g2_07_281b934c exp017_g3_03_5d0fe7e5 exp022_top1_s2 exp022_top1_s3 exp022_top2_s2 exp022_top2_s3 exp022_top3_s2"
ULTRA="yolo11l:0 yolo11l:1 yolo11x:0 rtdetr_x:0"
BASE=$($PY -c "from pseudomass import rutas; print(rutas.campeon())")/outputs
mkdir -p $BASE/logs

frcnn() { for n in $FRCNN; do orden_detector $n; done | repartir; }

ultralytics() {  # se lanzan desde $BASE porque Ultralytics descarga alli los pesos COCO de partida
  local m
  for m in $ULTRA; do
    [ -f $BASE/members/${m%:*}_s${m#*:}/weights/best.pt ] && { echo "ya entrenado: $m" >&2; continue; }
    echo "cd $BASE && $PYY -m pseudomass.deteccion.ultra_entrenar ${m%:*} --seed ${m#*:} --device @GPU@ > $BASE/logs/${m%:*}_s${m#*:}.log 2>&1"
  done | repartir
}

segmentador() { scripts/sistema/entrenar.sh reajuste; }

conjunto() {
  local m g; g=$(gpu_libre)
  $PY -m pseudomass.deteccion.ensemble --miembros $FRCNN --gpu $g
  for m in $ULTRA; do
    [ -f $BASE/predicciones/${m%:*}_s${m#*:}_tta.npz ] || $PYY -m pseudomass.deteccion.ultra_predecir ${m%:*}_s${m#*:} --device $g
  done
  [ -f $BASE/conjunto_heterogeneo/summary.json ] && { echo "ya esta: $BASE/conjunto_heterogeneo"; return 0; }
  $PY -m pseudomass.deteccion.wbf --gpu $g
}

for p in ${@:-frcnn ultralytics segmentador conjunto}; do
  case $p in frcnn|ultralytics|segmentador|conjunto) paso "$p"; $p ;; *) echo "paso desconocido: $p"; exit 2 ;; esac
done
paso "LINEA_BASE_OK"
