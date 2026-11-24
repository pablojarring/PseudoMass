#!/bin/sh
# Entrena los miembros nuevos del conjunto en la sesion tmux `detector` (sobrevive a desconexiones SSH).
ROOT=/home/pdjarrin/ProyectoIntegrador/TESIS/DETECTOR
PY=/home/pdjarrin/ProyectoIntegrador/BreastMassFeatureExtraction/.venv-yolo/bin/python
LOG=$ROOT/outputs/logs; mkdir -p $LOG
run() { tmux new-window -t detector -n "$1" "cd $ROOT/outputs && PYTHONPATH=$ROOT/src $PY -m detmax.train_ultra $1 --device $2 --seed ${3:-0} 2>&1 | tee $LOG/$1_s${3:-0}.log"; }
tmux has-session -t detector 2>/dev/null || tmux new-session -d -s detector -n main
run yolo11x 0
run rtdetr_x 1
run yolo11l 2
run yolo11l 3 1   # añadido 26/10 13:40
# Predicciones con volteo (val y prueba) de cada miembro:
#   PYTHONPATH=$ROOT/src $PY -m detmax.predict_ultra <run> --device <gpu>
