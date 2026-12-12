#!/bin/bash
# D4: campeon y candidato (E_V10 + c_saml), ya congelados, en INbreast val_ext. No entrena ni elige nada. Lanzar en tmux.
set -euo pipefail
source "$(dirname "$0")/../entorno.sh"   # REPO, PY, PYY, E, ESTADO
SEGP=saml; OUT=$E/exp059_inbreast; X=$E/exp054_pseudo_sam; DET0=$E/exp048_ultra_digital; DET=$OUT/det
MIEMBROS="exp017_g2_05_5a29ab1d exp017_g3_07_db1f1c00 exp022_top3_s2 exp022_top3_s3 exp042_vd_cut_s11 exp042_vd_cut_s12 exp042_vd_cut_s13 exp042_vd_top3_s4 exp042_vd_top3_s5 exp042_vd_top3_s6"
gpu_libre() { nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | head -4 | sort -t, -k2 -nr | sed -n "1p" | cut -d, -f1; }
mkdir -p $OUT/val $DET
G=$(gpu_libre)
$PYY -m pseudomass.datos.externas.inbreast predecir --out $OUT --gpu $G > $OUT/pred_campeon.log 2>&1
$PY -m pseudomass.datos.externas.inbreast predecir --out $OUT/ev10 --gpu $G --detectores $MIEMBROS > $OUT/pred_ev10.log 2>&1
ln -sfn $DET0/pred $DET/pred; ln -sfn $OUT/ev10 $DET/cesm   # evaluar_seg busca <detecciones>/pred y <detecciones>/cesm/pred
for sis in campeon ev10; do for regla in cbis propio; do
  o=$OUT/val/${sis}_$regla; extra=(); mkdir -p $o
  [ $sis = ev10 ] && extra+=(--detecciones $DET --miembros $MIEMBROS)
  $PY scripts/sistema/inbreast_evaluar_seg.py --rol val --regla $regla --borde --exp $X --modelos ${SEGP}_s1 ${SEGP}_s2 ${SEGP}_s3 ${SEGP}_s4 \
    --conjuntos c_$SEGP=${SEGP}_s1,${SEGP}_s2,${SEGP}_s3,${SEGP}_s4 --grupos $SEGP=${SEGP}_s1,${SEGP}_s2,${SEGP}_s3,${SEGP}_s4 --cesm $OUT --gpu $(gpu_libre) --out $o "${extra[@]}" \
    > $o/log.txt 2> $o/err.txt
  grep -q '^TERMINADO' $o/log.txt
done; done
echo "TERMINADO_OK $(date -Is)"
