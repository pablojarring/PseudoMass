#!/bin/bash
# Prueba unica (docs/protocolo_prueba.md). Uso:
#   scripts/prueba_unica.sh val     ensayo general en validacion; al terminar bien escribe estado/congelado.json (solo con SEGP=saml; la ablacion sam congela en $OUT/congelado.json)
#   scripts/prueba_unica.sh test    UNA sola vez, solo con estado/PRUEBA_DESBLOQUEADA (lo crea Pablo) y el congelado intacto
# Lanzar dentro de tmux. Cada paso sale con codigo != 0 si falla (set -e): solo se escribe TERMINADO_OK si todo acabo bien.
set -euo pipefail
ROL=${1:?uso: prueba_unica.sh val|test}
REPO=/home/pdjarrin/ProyectoIntegrador/TESIS/AUTONOMO/repo
B=/home/pdjarrin/ProyectoIntegrador/BreastMassFeatureExtraction; E=$B/outputs/experiments; PY=$B/.venv/bin/python
PYC=${PYC:-$B/.venv-yolo/bin/python}  # campeon: sus miembros YOLO11/RT-DETR necesitan ultralytics (incidencia del 21/11, protocolo 9.12)
ESTADO=/home/pdjarrin/ProyectoIntegrador/TESIS/AUTONOMO/estado
SEGP=${SEGP:-saml}  # prefijo del segmentador del candidato: saml = SAM ViT-L (oficial, c_saml); SEGP=sam = SAM 2.1 (c_sam, ablacion), en otra carpeta
# OUT=<carpeta> elige la salida (nunca reutilices una existente: se sobrescribiria); por defecto exp057_prueba_unica_$SEGP (D2/D1, 16/11)
OUT=${OUT:-$E/exp057_prueba_unica_$SEGP}; X=$E/exp054_pseudo_sam; DET=$E/exp048_ultra_digital; CESM=$E/exp047_cdd_cesm
MIEMBROS="exp017_g2_05_5a29ab1d exp017_g3_07_db1f1c00 exp022_top3_s2 exp022_top3_s3 exp042_vd_cut_s11 exp042_vd_cut_s12 exp042_vd_cut_s13 exp042_vd_top3_s4 exp042_vd_top3_s5 exp042_vd_top3_s6"
cd $REPO; export PYTHONPATH=$REPO/src:/home/pdjarrin/ProyectoIntegrador/TESIS/DETECTOR/src
[ "$ROL" = val ] && [ -f $OUT/val/tabla.json ] && { echo "YA existe $OUT/val/tabla.json: elige otra carpeta con OUT=..."; exit 5; }
mkdir -p $OUT/$ROL
gpu_libre() { nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | head -4 | sort -t, -k2 -nr | sed -n "${1}p" | cut -d, -f1; }

if [ "$ROL" = test ]; then
  [ -f $ESTADO/PRUEBA_DESBLOQUEADA ] || { echo "BLOQUEADA: falta $ESTADO/PRUEBA_DESBLOQUEADA (solo Pablo lo crea)"; exit 2; }
  [ -f $OUT/test/tabla.json ] && { echo "La prueba YA se ejecuto ($OUT/test/tabla.json). No se repite."; exit 3; }
  $PY -m massfeat.autonomo.prueba_unica verificar --out $OUT --seg $SEGP 2>> $OUT/test/errores.log
  { echo "inicio $(date -Is)"; git rev-parse HEAD; git status --short; } > $OUT/test/procedencia.txt
  G=$(gpu_libre 1 || true)
  # Predicciones (unico paso que infiere sobre la prueba): E_V10 en CBIS test y TOMPEI test_ext; campeon en TOMPEI y CDD-CESM test_ext; E_V10 en CDD-CESM
  $PY -m massfeat.autonomo.factores_digital predecir --rol test --out $DET --gpu $G --miembros $MIEMBROS > $OUT/test/pred_ev10.log 2>> $OUT/test/errores.log
  $PYC -m massfeat.autonomo.externas.evaluar_campeon --rol test --gpu $G > $OUT/test/pred_campeon_tompei.log 2>> $OUT/test/errores.log
  $PYC -m massfeat.autonomo.externas.cdd_cesm predecir --rol test --out $CESM --gpu $G > $OUT/test/pred_campeon_cesm.log 2>> $OUT/test/errores.log
  $PYC -m massfeat.autonomo.externas.cdd_cesm predecir --rol test --out $DET/cesm --gpu $G --detectores $MIEMBROS > $OUT/test/pred_ev10_cesm.log 2>> $OUT/test/errores.log
  for m in $MIEMBROS; do [ -f $DET/pred_test/$m.npz ] && [ -f $DET/cesm/pred_test/$m.npz ] || { echo "FALTA la prediccion de $m"; exit 4; }; done
fi

cadena() {  # $1 = campeon|ev10, $2 = puesto de GPU (1 = la mas libre)
  for regla in cbis propio; do
    local o=$OUT/$ROL/$1_$regla extra=()
    [ "$1" = ev10 ] && extra+=(--detecciones $DET --miembros $MIEMBROS)
    [ "$ROL" = test ] && extra+=(--congelado $OUT/val/$1_$regla/evaluar_seg.json)
    mkdir -p $o
    $PY -m massfeat.autonomo.evaluar_seg --rol $ROL --regla $regla --borde --exp $X --modelos ${SEGP}_s1 ${SEGP}_s2 ${SEGP}_s3 ${SEGP}_s4 \
      --conjuntos c_$SEGP=${SEGP}_s1,${SEGP}_s2,${SEGP}_s3,${SEGP}_s4 --grupos $SEGP=${SEGP}_s1,${SEGP}_s2,${SEGP}_s3,${SEGP}_s4 --cesm $CESM --gpu $(gpu_libre $2) --out $o "${extra[@]}" \
      > $o/log.txt 2> $o/err.txt
    grep -q '^TERMINADO' $o/log.txt && [ "$(grep -c "c_$SEGP *cascada todas" $o/log.txt)" -eq 3 ] || { echo "FALLO $o: no estan las tres bases"; return 1; }
  done
}
cadena campeon 1 & p1=$!
sleep 45  # que la primera ocupe su GPU antes de elegir la segunda
cadena ev10 1 & p2=$!
wait $p1; wait $p2
$PY -m massfeat.autonomo.prueba_unica tabla --out $OUT --rol $ROL --seg $SEGP > $OUT/$ROL/tabla.log 2>> $OUT/$ROL/errores.log
if [ "$ROL" = val ]; then
  $PY -m massfeat.autonomo.prueba_unica congelar --out $OUT --seg $SEGP 2>> $OUT/val/errores.log
fi
echo "TERMINADO_OK $ROL $(date -Is)" | tee -a $OUT/$ROL/tabla.log
