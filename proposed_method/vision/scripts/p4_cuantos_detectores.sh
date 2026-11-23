#!/bin/bash
# P4: subconjuntos de E_V10 (tamano 1, 2, 4, 6, 10) en CBIS val, TOMPEI val_ext y CDD-CESM val_ext. Solo validacion. Lanzar en tmux.
set -euo pipefail
REPO=/home/pdjarrin/ProyectoIntegrador/TESIS/AUTONOMO/repo; B=/home/pdjarrin/ProyectoIntegrador/BreastMassFeatureExtraction; E=$B/outputs/experiments; PY=$B/.venv/bin/python
DET=$E/exp048_ultra_digital; cd $REPO; export PYTHONPATH=$REPO/src:/home/pdjarrin/ProyectoIntegrador/TESIS/DETECTOR/src
G=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | head -4 | sort -t, -k2 -nr | sed -n 1p | cut -d, -f1)
ARGS=$($PY -m massfeat.autonomo.cuantos_detectores args 2>/dev/null)
$PY -m massfeat.autonomo.factores_digital conjuntos --out $DET --gpu $G --salida p4_subconjuntos.json --conjunto $ARGS > $DET/p4_subconjuntos.log 2> $DET/p4_subconjuntos.err
$PY -m massfeat.autonomo.externas.cdd_cesm conjuntos --out $DET/cesm --gpu $G --salida p4_subconjuntos.json --conjunto $ARGS > $DET/cesm/p4_subconjuntos.log 2> $DET/cesm/p4_subconjuntos.err
$PY -m massfeat.autonomo.cuantos_detectores resumen $DET/p4_subconjuntos.json $DET/cesm/p4_subconjuntos.json > $DET/p4_resumen.txt 2>> $DET/p4_subconjuntos.err
echo "TERMINADO_OK $(date -Is)" >> $DET/p4_resumen.txt
