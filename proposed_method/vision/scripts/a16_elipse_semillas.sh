#!/bin/bash
# Completa a 4 semillas el control de la elipse de A16 (norma del 15/11: ningun brazo con menos de 4 semillas) y lo evalua
# con las cajas de E_V10. Solo validacion. No es un contraste nuevo: es el control ya reportado con 2 semillas. Lanzar en tmux.
set -euo pipefail
REPO=/home/pdjarrin/ProyectoIntegrador/TESIS/AUTONOMO/repo; B=/home/pdjarrin/ProyectoIntegrador/BreastMassFeatureExtraction; E=$B/outputs/experiments; PY=$B/.venv/bin/python
X=$E/exp054_pseudo_sam; cd $REPO; export PYTHONPATH=$REPO/src:/home/pdjarrin/ProyectoIntegrador/TESIS/DETECTOR/src
gpu() { nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | head -4 | sort -t, -k2 -nr | sed -n 1p | cut -d, -f1; }
for s in 3 4; do
  [ -f $X/elipse_s$s/summary.json ] && continue
  $PY -m massfeat.autonomo.entrenar_seg --nombre elipse_s$s --fuente hd --aug escala --semilla $s --gpu $(gpu) --epochs 60 --encoder efficientnet-b5 \
    --pesos detector:$E/exp042_vd_top3_s4/faster_rcnn_r50_fpn/best.pt --congelar 4 --extra $X/extra_elipse.npz --out $X >> $X/elipse34.log 2>> $X/elipse34.err
done
$PY -m massfeat.autonomo.evaluar_seg --exp $X --modelos ev4_s1 ev4_s2 ev4_s3 ev4_s4 sam_s1 sam_s2 sam_s3 sam_s4 elipse_s1 elipse_s2 elipse_s3 elipse_s4 \
  --grupos ev4=ev4_s1,ev4_s2,ev4_s3,ev4_s4 sam=sam_s1,sam_s2,sam_s3,sam_s4 elipse=elipse_s1,elipse_s2,elipse_s3,elipse_s4 \
  --gpu $(gpu) --out $X/eval7_ev10 --cesm $E/exp047_cdd_cesm --detecciones $E/exp048_ultra_digital \
  --miembros exp017_g2_05_5a29ab1d exp017_g3_07_db1f1c00 exp022_top3_s2 exp022_top3_s3 exp042_vd_cut_s11 exp042_vd_cut_s12 exp042_vd_cut_s13 exp042_vd_top3_s4 exp042_vd_top3_s5 exp042_vd_top3_s6 \
  > $X/eval7.log 2> $X/eval7.err
[ "$(grep -c 'elipse_s4 *cascada todas' $X/eval7.log)" -eq 3 ] || { echo "FALLO: eval7 sin las tres bases"; exit 1; }
for par in "elipse ev4" "sam elipse"; do set -- $par
  $PY -m massfeat.autonomo.incertidumbre_semillas --npz $X/eval7_ev10/dice_por_masa_{tompei_val_ext,cbis_val}.npz --a $1_s{1..4} --b $2_s{1..4} --serie cascada_top oraculo_3 \
    --out $X/eval7_ev10/incertidumbre_$1_$2.json 2>> $X/eval7.err | sed "s/^/[$1 - $2] /" >> $X/eval7_incertidumbre.txt
done
echo "TERMINADO_OK $(date -Is)" >> $X/eval7_incertidumbre.txt
