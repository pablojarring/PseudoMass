#!/bin/bash
# Los estudios de validacion que justifican cada decision de diseno del documento. Cada uno entrena lo que falta, evalua y deja el
# resultado donde lo lee scripts/documento/verificar_documento.py. Ninguno lee una particion de prueba. Lanzar en tmux:
#
#   GPUS="0 1 2 3" scripts/estudios/ablaciones.sh <estudio> [...]
#
#   estudio         pregunta que responde                                                salida                    GPU (H200)
#   detectores      que hace que un detector funcione en digital (66 Faster R-CNN)       exp041_factores_digital   ~71 h
#   diez            el sistema con diez detectores en vez de cuatro                      exp057, exp059 (val)      ~2 h
#   ultralytics     lo mismo con YOLOv11 y RT-DETR, con y sin cajas digitales            exp048_ultra_digital      ~5 h
#   dominio         adaptar la imagen o las BatchNorm sin reentrenar                     exp043_apuestas_dominio   ~2 h
#   tamano          cuantos detectores hacen falta (1, 2, 4, 6, 10)                      exp048/p4_*               ~2 h
#   codificador     U-Net con el codificador del detector o con el de ImageNet           exp050_codificador        ~4 h
#   unetpp          U-Net ConvNeXt-T frente a UNet++ ResNet-34                           exp005_lab_segmentacion   ~3 h
#   sam             SAM, SAM 2.1 y MedSAM directamente como segmentadores                exp051_sam_control        ~1 h
#   pseudomascaras  que maestro dibuja las pseudo-mascaras; elipse como control          exp054/eval6b, eval7      ~6 h
#   ventana         tamano de la ventana de segmentacion                                 exp054/eval4              ~1 h
#   techo           cuanto daria entrenar con contornos digitales reales                 exp052_techo_digital      ~6 h
#   sin_vindr       el conjunto de detectores sin cajas de VinDr                         exp062, exp070            ~2 h
#   umbral          validacion cruzada de la regla del umbral (sin GPU)                  exp068_n5_cv_regla_b      0
#   calibracion     sin calibrar, temperatura, Platt o isotonica antes de fundir (sin GPU) exp072_calibracion      0
#
# Antes hacen falta los modelos finales (scripts/sistema/entrenar.sh) y la linea base (scripts/linea_base/entrenar.sh).
# Orden: `detectores` primero, porque los demas usan sus predicciones; y `diez` antes de `umbral`, `sin_vindr` y `calibracion`.
# Todo lo que ya esta hecho se salta.
set -euo pipefail
source "$(dirname "$0")/../entorno.sh"
[ $# -gt 0 ] || { sed -n '2,25p' "$0"; exit 2; }
cfg=configs/experiments
BASE=$E/exp041_factores_digital; DET=$E/exp048_ultra_digital; CESM=$E/exp047_cdd_cesm
A13=$E/exp050_codificador; A15=$E/exp052_techo_digital; A16=$E/exp054_pseudo_sam
DETECTOR=detector:$E/exp042_vd_top3_s4/faster_rcnn_r50_fpn/best.pt

lista() { local s o=""; for s in $(seq 1 ${2:-4}); do o+="${o:+,}$1_s$s"; done; echo $o; }  # lista ev4 -> ev4_s1,ev4_s2,ev4_s3,ev4_s4

unet() {  # <carpeta> <nombre> <semillas> <opciones de entrenar_seg...>   receta comun: U-Net EfficientNet-B5 con parches de 1.536 px
  local x=$1 n=$2 k=$3 s; shift 3; mkdir -p $x
  for s in $(seq 1 $k); do
    [ -e $x/${n}_s$s/summary.json ] && { echo "ya entrenada: ${n}_s$s" >&2; continue; }
    echo "PYTHONUNBUFFERED=1 $PY -m pseudomass.segmentacion.entrenar_seg --nombre ${n}_s$s --aug escala --semilla $s --gpu @GPU@ --epochs 60 --out $x $* > $x/${n}_s${s}_train.log 2>&1"
  done
}
B5="--fuente hd --encoder efficientnet-b5"

evaluar() {  # <carpeta> <salida> <modelos separados por coma...> -- <opciones>   en las tres bases, con las cajas de los 10 detectores
  local x=$1 o=$1/$2 grupos=() modelos=() g; shift 2
  while [ $# -gt 0 ] && [ "$1" != -- ]; do g=$1; grupos+=("${g%%_s1*}=$g"); modelos+=(${g//,/ }); shift; done; shift || true
  [ -f $o/evaluar_seg.json ] && { echo "ya esta: $o"; return 0; }
  mkdir -p $o
  $PY -m pseudomass.evaluacion.evaluar_seg --exp $x --modelos ${modelos[@]} --grupos ${grupos[@]} --gpu $(gpu_libre) --out $o --cesm $CESM \
    --detecciones $DET --miembros $E10 "$@" > $o/log.txt 2> $o/err.txt
}

comparar() {  # <carpeta> <evaluacion> <brazo a> <brazo b>   diferencia con IC que incluye pacientes y semillas
  $PY -m pseudomass.evaluacion.incertidumbre_semillas --npz $1/$2/dice_por_masa_{tompei_val_ext,cbis_val}.npz --a $(lista $3 | tr , ' ') --b $(lista $4 | tr , ' ') \
    --serie cascada_top oraculo_3 --out $1/$2/incertidumbre_$3_$4.json
}

enlazar_ev4() { local s; mkdir -p $A16; for s in 1 2 3 4; do [ -e $A16/ev4_s$s ] || ln -sfn $A13/ev4_s$s $A16/ev4_s$s; done; }

detectores() {
  local n
  # dos detectores solo con VinDr, que son el punto de partida de algunos del estudio
  orden_detector exp003_detector_vindr | repartir; orden_detector exp017_pre_vindr_film | repartir
  for n in $(tail -n +2 resultados/experiments/exp041_factores_digital/tabla.csv | cut -d, -f1); do orden_detector $n; done | repartir
  $PY -m pseudomass.deteccion.factores_digital predecir --out $BASE --gpu $(gpu_libre)
  MIEMBROS="$E10" scripts/sistema/predecir_val.sh   # antes de la tabla, que lee tambien la linea base en TOMPEI-CMMD
  $PY -m pseudomass.deteccion.factores_digital tabla --out $BASE
}

diez() {  # el sistema con los diez detectores, en validacion; la regla del umbral y `sin_vindr` parten de estas salidas
  [ -f $E/exp057_prueba_unica_saml/val/tabla.json ] || scripts/sistema/prueba_unica.sh val
  [ -f $E/exp059_inbreast/val/ev10_propio/evaluar_seg.json ] || scripts/sistema/inbreast_val.sh
  [ -f $E/exp059_inbreast/val/tabla.json ] || $PY -m pseudomass.evaluacion.prueba_unica tabla --out $E/exp059_inbreast --rol val --seg saml
}

ultralytics() {
  local m
  mkdir -p $DET
  $PYY -m pseudomass.estudios.ultra_digital exportar
  for m in yolo11l:0 yolo11l:1 yolo11x:0 rtdetr_x:0; do
    [ -f $DET/members/${m%:*}_vd_s${m#*:}/weights/best.pt ] || echo "$PYY -m pseudomass.estudios.ultra_digital entrenar ${m%:*} --seed ${m#*:} --out $DET --gpu @GPU@ > $DET/${m%:*}_vd_s${m#*:}.log 2>&1"
  done | repartir
  $PYY -m pseudomass.estudios.ultra_digital importar --out $DET    # los cuatro de solo pelicula son los de la linea base
  $PYY -m pseudomass.estudios.ultra_digital predecir yolo11l_vd_s0 yolo11l_vd_s1 yolo11x_vd_s0 rtdetr_x_vd_s0 --out $DET --gpu $(gpu_libre)
  $PYY -m pseudomass.estudios.ultra_digital tabla --out $DET --gpu $(gpu_libre)
  # los cuatro de Ultralytics, con y sin cajas digitales, sumados a los diez Faster R-CNN (fila "Tamano del conjunto" de la Tabla 2)
  local d=${E10// /,} v=ultra_yolo11l_vd_s0,ultra_yolo11l_vd_s1,ultra_yolo11x_vd_s0,ultra_rtdetr_x_vd_s0 p=ultra_yolo11l_s0,ultra_yolo11l_s1,ultra_yolo11x_s0,ultra_rtdetr_x_s0
  [ -f $DET/conjuntos.json ] || $PY -m pseudomass.deteccion.factores_digital conjuntos --out $DET --gpu $(gpu_libre) \
    --conjunto E_V10=$d H14=$d,$v H14p=$d,$p U4V=$v U4P=$p
}

dominio() {
  local o=$E/exp043_apuestas_dominio
  $PY -m pseudomass.estudios.apuestas_dominio predecir --out $o --gpu $(gpu_libre)
  $PY -m pseudomass.estudios.apuestas_dominio tabla --out $o
}

tamano() {
  local args; args=$($PY -m pseudomass.estudios.cuantos_detectores args)
  $PY -m pseudomass.deteccion.factores_digital conjuntos --out $DET --gpu $(gpu_libre) --salida p4_subconjuntos.json --conjunto $args
  $PY -m pseudomass.datos.externas.cdd_cesm conjuntos --out $DET/cesm --gpu $(gpu_libre) --salida p4_subconjuntos.json --conjunto $args
  $PY -m pseudomass.estudios.cuantos_detectores resumen $DET/p4_subconjuntos.json $DET/cesm/p4_subconjuntos.json | tee $DET/p4_resumen.txt
}

codificador() {
  { unet $A13 ev4 4 $B5 --pesos $DETECTOR --congelar 4; unet $A13 in 4 $B5 --pesos imagenet --congelar 0; } | repartir
  evaluar $A13 eval4_ev10 $(lista in) $(lista ev4)
  comparar $A13 eval4_ev10 ev4 in
}

unetpp() {
  local n
  for n in r1_enc_convnext_t r2_convnext_t_s2 r2_convnext_t_s3 b4_unetpp_r34 b4_unetpp_r34_s2 b4_unetpp_r34_s3; do
    [ -f $E/exp005_lab_segmentacion/$n/summary.json ] || echo "CUDA_VISIBLE_DEVICES=@GPU@ $PY -m pseudomass.cli lab-run $cfg/exp005_lab_segmentacion.yaml --only $n --sin-prueba > $E/${n}_train.log 2>&1"
  done | repartir
}

sam() {
  $PYY -m pseudomass.datos.pesos --todos
  $PYY -m pseudomass.segmentacion.sam_control --gpu $(gpu_libre) --out $E/exp051_sam_control --pred $DET --miembros $E10
}

pseudomascaras() {
  local m
  $PYY -m pseudomass.datos.pesos --todos; enlazar_ev4; mkdir -p $A16
  # carpeta del maestro : modelo : nombre de las U-Net. SAM 2.1 escribe en la raiz de exp054 y ademas las elipses de control
  for m in .:sam21_l medsam:medsam saml:sam_l; do
    [ -f $A16/${m%:*}/extra_sam.npz ] || echo "$PYY -m pseudomass.segmentacion.pseudo_sam --out $A16/${m%:*} --modelo ${m#*:} --gpu @GPU@"
  done | repartir
  { unet $A16 sam 4 $B5 --pesos $DETECTOR --congelar 4 --extra $A16/extra_sam.npz
    unet $A16 medsam 4 $B5 --pesos $DETECTOR --congelar 4 --extra $A16/medsam/extra_sam.npz
    unet $A16 saml 4 $B5 --pesos $DETECTOR --congelar 4 --extra $A16/saml/extra_sam.npz
    unet $A16 elipse 4 $B5 --pesos $DETECTOR --congelar 4 --extra $A16/extra_elipse.npz; } | repartir
  evaluar $A16 eval6b_ev10 $(lista ev4) $(lista medsam) $(lista saml) $(lista sam)
  evaluar $A16 eval7_ev10 $(lista ev4) $(lista sam) $(lista elipse)
  comparar $A16 eval7_ev10 elipse ev4; comparar $A16 eval7_ev10 sam elipse
}

ventana() { evaluar $A16 eval4_ev10 $(lista sam) -- --conjuntos c_sam=$(lista sam) --contextos-cascada 2.2 2.5 2.75 3.3; }

techo() {  # un diagnostico, no un metodo: entrena con las mascaras de los otros pliegues de la validacion de TOMPEI-CMMD
  local k
  mkdir -p $A15; [ -f $A15/extra_f0.npz ] || $PY -m pseudomass.estudios.techo_digital preparar --out $A15 --gpu $(gpu_libre)
  { unet $A15 ref 2 --fuente 768; for k in 0 1 2 3 4; do unet $A15 dig_f$k 2 --fuente 768 --extra $A15/extra_f$k.npz; done; } | repartir
  [ -f $A15/eval/evaluar_seg.json ] || $PY -m pseudomass.evaluacion.evaluar_seg --exp $A15 --modelos ref_s1 ref_s2 dig_f{0..4}_s1 dig_f{0..4}_s2 --gpu $(gpu_libre) --out $A15/eval --cesm $CESM
  $PY -m pseudomass.estudios.techo_digital resumir --out $A15
}

sin_vindr() {
  $PY scripts/estudios/r1_sin_vindr.py predecir --out $E/exp062_r1_sin_vindr
  $PY scripts/estudios/r1_sin_vindr.py evaluar --out $E/exp062_r1_sin_vindr
  $PY scripts/estudios/n7_sin_vindr_cascada.py ejecutar --out $E/exp070_n7_sin_vindr_cascada --gpu $(gpu_libre)
  $PY scripts/estudios/n7_sin_vindr_cascada.py resumir --out $E/exp070_n7_sin_vindr_cascada
}

umbral() { $PY scripts/estudios/n5_cv_regla_b.py; }

calibracion() { [ -f $E/exp072_calibracion/calibracion.json ] || $PY scripts/estudios/calibracion.py; }  # cuatro detectores finales, solo validacion

for p in "$@"; do
  case $p in
    detectores|diez|ultralytics|dominio|tamano|codificador|unetpp|sam|pseudomascaras|ventana|techo|sin_vindr|umbral|calibracion) paso "$p"; $p ;;
    *) echo "estudio desconocido: $p"; exit 2 ;;
  esac
done
paso "ESTUDIOS_OK"
