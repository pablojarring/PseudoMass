#!/bin/bash
# Completa `saml` (U-Net con pseudo-mascaras de SAM ViT-L) de 4 a 6 semillas, con la receta EXACTA de lanzar5.sh / docs/reproducir.md 4.2
# (--fuente hd --aug escala --epochs 60 --encoder efficientnet-b5 --pesos detector:exp042_vd_top3_s4 --congelar 4 --extra saml/extra_sam.npz),
# y reevalua con la misma evaluacion que eval6b/eval7 (cajas de E_V10, tres bases de validacion) en la carpeta NUEVA eval8_ev10.
# NO es un contraste nuevo ni cambia el candidato congelado (estado/congelado.json no se toca). Solo validacion. Lanzar en tmux:
#   tmux new-session -d -s saml56 'bash scripts/saml56.sh && echo TERMINADO_OK || echo FALLO'
set -euo pipefail
REPO=/home/pdjarrin/ProyectoIntegrador/TESIS/AUTONOMO/repo; B=/home/pdjarrin/ProyectoIntegrador/BreastMassFeatureExtraction; E=$B/outputs/experiments; PY=$B/.venv/bin/python
X=$E/exp054_pseudo_sam; cd $REPO; export PYTHONPATH=$REPO/src:/home/pdjarrin/ProyectoIntegrador/TESIS/DETECTOR/src
L=$X/saml56.log; ERR=$X/saml56.err
# n-esima GPU (0-3) por memoria libre decreciente
gpu() { nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | awk -F', *' '$1<4' | sort -t, -k2 -nr | sed -n "${1:-1}p" | cut -d, -f1; }
lista() { local p=$1 s=$2 o=""; for i in $(seq 1 $s); do o+="${o:+,}${p}_s$i"; done; echo $o; }
[ -e $X/eval8_ev10 ] && { echo "FALLO: eval8_ev10 ya existe; no se sobrescribe"; exit 1; }
G5=$(gpu 1); G6=$(gpu 2)
echo "INICIO $(date -Is) GPU saml_s5=$G5 saml_s6=$G6" >> $L
entrenar() { # <semilla> <gpu>
  [ -f $X/saml_s$1/summary.json ] && return 0
  $PY -m massfeat.autonomo.entrenar_seg --nombre saml_s$1 --fuente hd --aug escala --semilla $1 --gpu $2 --epochs 60 --encoder efficientnet-b5 \
    --pesos detector:$E/exp042_vd_top3_s4/faster_rcnn_r50_fpn/best.pt --congelar 4 --extra $X/saml/extra_sam.npz --out $X >> $L 2>> $ERR
}
entrenar 5 $G5 & P5=$!
entrenar 6 $G6 & P6=$!
wait $P5; wait $P6
for s in 5 6; do [ -f $X/saml_s$s/summary.json ] || { echo "FALLO: falta saml_s$s/summary.json"; exit 1; }; done
echo "ENTRENAMIENTO_OK $(date -Is)" >> $L
M="$(lista ev4 6),$(lista sam 6),$(lista saml 6)"
$PY -m massfeat.autonomo.evaluar_seg --exp $X --modelos ${M//,/ } \
  --grupos ev4=$(lista ev4 6) sam=$(lista sam 6) saml=$(lista saml 6) \
  --gpu $(gpu 1) --out $X/eval8_ev10 --cesm $E/exp047_cdd_cesm --detecciones $E/exp048_ultra_digital \
  --miembros exp017_g2_05_5a29ab1d exp017_g3_07_db1f1c00 exp022_top3_s2 exp022_top3_s3 exp042_vd_cut_s11 exp042_vd_cut_s12 exp042_vd_cut_s13 exp042_vd_top3_s4 exp042_vd_top3_s5 exp042_vd_top3_s6 \
  > $X/eval8.log 2> $X/eval8.err
[ "$(grep -c 'saml_s6 *cascada todas' $X/eval8.log)" -eq 3 ] || { echo "FALLO: eval8 sin las tres bases"; exit 1; }
: > $X/eval8_incertidumbre.txt
for par in "saml ev4" "saml sam"; do set -- $par
  $PY -m massfeat.autonomo.incertidumbre_semillas --npz $X/eval8_ev10/dice_por_masa_{tompei_val_ext,cbis_val,cesm_val_ext}.npz --a $1_s{1..6} --b $2_s{1..6} \
    --serie cascada_top oraculo_3 --out $X/eval8_ev10/incertidumbre_$1_$2.json 2>> $X/eval8.err | sed "s/^/[$1 - $2] /" >> $X/eval8_incertidumbre.txt
done
echo "TERMINADO_OK $(date -Is)" >> $X/eval8_incertidumbre.txt
