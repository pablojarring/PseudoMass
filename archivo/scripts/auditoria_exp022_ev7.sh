#!/bin/bash
# Complemento de auditoria_exp022.sh: E_V7 = E_V10 sin los TRES miembros con metrica de CBIS test en disco (`exp017_g2_05_5a29ab1d`, `exp022_top3_s2`,
# `exp022_top3_s3`), con c_saml. Escribe en la misma carpeta exp058 (ev7_propio, ev7_cbis). Solo validacion. Lanzar en tmux con `orden && echo TERMINADO_OK || echo FALLO`.
set -euo pipefail
REPO=/home/pdjarrin/ProyectoIntegrador/TESIS/AUTONOMO/repo; B=/home/pdjarrin/ProyectoIntegrador/BreastMassFeatureExtraction; E=$B/outputs/experiments; PY=$B/.venv/bin/python
OUT=$E/exp058_auditoria_exp022; X=$E/exp054_pseudo_sam; DET=$E/exp048_ultra_digital; CESM=$E/exp047_cdd_cesm; REF=$E/exp057_prueba_unica_saml/val
M7="exp017_g3_07_db1f1c00 exp042_vd_cut_s11 exp042_vd_cut_s12 exp042_vd_cut_s13 exp042_vd_top3_s4 exp042_vd_top3_s5 exp042_vd_top3_s6"
cd $REPO; export PYTHONPATH=$REPO/src:/home/pdjarrin/ProyectoIntegrador/TESIS/DETECTOR/src
[ -e $OUT/val/ev7_propio ] && { echo "FALLO: ev7 ya existe"; exit 1; }
gpu() { nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | awk -F', *' '$1<4' | sort -t, -k2 -nr | sed -n "${1:-1}p" | cut -d, -f1; }
corrida() { # <regla> <gpu>
  local o=$OUT/val/ev7_$1; mkdir -p $o
  $PY -m massfeat.autonomo.evaluar_seg --rol val --regla $1 --borde --exp $X --modelos saml_s1 saml_s2 saml_s3 saml_s4 \
    --conjuntos c_saml=saml_s1,saml_s2,saml_s3,saml_s4 --grupos saml=saml_s1,saml_s2,saml_s3,saml_s4 --cesm $CESM --gpu $2 --out $o \
    --detecciones $DET --miembros $M7 > $o/log.txt 2> $o/err.txt
  grep -q '^TERMINADO' $o/log.txt && [ "$(grep -c "c_saml *cascada todas" $o/log.txt)" -eq 3 ] || { echo "FALLO $o"; return 1; }
}
G1=$(gpu 1); G2=$(gpu 2)
corrida propio $G1 & p1=$!
corrida cbis $G2 & p2=$!
wait $p1; wait $p2
$PY -m massfeat.autonomo.auditoria_exp022 --ref $REF --out $OUT --sis ev7 > $OUT/val/tabla_ev7.log 2> $OUT/val/tabla_ev7.err
echo "TERMINADO_OK $(date -Is)" | tee -a $OUT/val/tabla_ev7.log
