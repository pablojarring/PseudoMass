#!/bin/bash
# Entrena el sistema propuesto completo. Cada paso se salta lo que ya esta entrenado. Lanzar en tmux.
#
#   scripts/sistema/entrenar.sh                 los cuatro pasos, en orden (unas 7 horas de GPU H200)
#   scripts/sistema/entrenar.sh detectores      Fase 1: los 4 Faster R-CNN con CBIS-DDSM + cajas de VinDr-Mammo (4 x 67 min)
#   scripts/sistema/entrenar.sh reajuste        la U-Net ConvNeXt-T, solo CBIS-DDSM, que reajusta las cajas (35 min)
#   scripts/sistema/entrenar.sh pseudomascaras  SAM ViT-L dibuja una mascara dentro de cada caja de VinDr-Mammo (3 min)
#   scripts/sistema/entrenar.sh segmentadores   Fase 2: las 4 U-Net con CBIS-DDSM + pseudo-mascaras (4 x 25-35 min)
#
# La epoca se elige siempre con la validacion de CBIS-DDSM; ninguna orden lee una particion de prueba.
set -euo pipefail
source "$(dirname "$0")/../entorno.sh"
X=$E/exp054_pseudo_sam; mkdir -p $X

detectores() { for n in $E4; do orden_detector $n; done | repartir; }

reajuste() {
  [ -f $E/exp005_lab_segmentacion/r1_enc_convnext_t/summary.json ] && { echo "ya entrenada: r1_enc_convnext_t"; return 0; }
  echo "CUDA_VISIBLE_DEVICES=@GPU@ PYTHONUNBUFFERED=1 $PY -m pseudomass.cli lab-run configs/experiments/exp005_lab_segmentacion.yaml --only r1_enc_convnext_t --sin-prueba > $E/r1_enc_convnext_t_train.log 2>&1" | repartir
}

pseudomascaras() {
  [ -f $X/saml/extra_sam.npz ] && { echo "ya estan: $X/saml/extra_sam.npz"; return 0; }
  echo "$PYY -m pseudomass.segmentacion.pseudo_sam --out $X/saml --modelo sam_l --gpu @GPU@ > $X/saml_pseudo.log 2>&1" | repartir
}

segmentadores() {  # el codificador parte de los pesos del detector exp042_vd_top3_s4, con sus 4 primeras etapas congeladas
  local s
  for s in 1 2 3 4; do
    [ -f $X/saml_s$s/summary.json ] && { echo "ya entrenada: saml_s$s" >&2; continue; }
    echo "PYTHONUNBUFFERED=1 $PY -m pseudomass.segmentacion.entrenar_seg --nombre saml_s$s --fuente hd --aug escala --semilla $s --gpu @GPU@ --epochs 60 --encoder efficientnet-b5 --pesos detector:$E/exp042_vd_top3_s4/faster_rcnn_r50_fpn/best.pt --congelar 4 --extra $X/saml/extra_sam.npz --out $X > $X/saml_s${s}_train.log 2>&1"
  done | repartir
}

for p in ${@:-detectores reajuste pseudomascaras segmentadores}; do
  case $p in detectores|reajuste|pseudomascaras|segmentadores) paso "$p"; $p ;; *) echo "paso desconocido: $p"; exit 2 ;; esac
done
paso "ENTRENAMIENTO_OK"
