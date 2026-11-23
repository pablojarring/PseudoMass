#!/usr/bin/env bash
# Bucle 2 (21/10/2026): lanza los detectores de exp011-exp013 escalonados, cada uno en su
# ventana de tmux, esperando memoria libre. Estado en outputs/experiments/bucle2_status.json.
set -u
REPO="$(cd "$(dirname "$0")/.." && pwd)"
CFGS="exp011_curva_det_f25_s0 exp011_curva_det_f25_s2 exp011_curva_det_f50_s0 exp011_curva_det_f50_s2 exp011_curva_det_f75_s0 exp011_curva_det_f75_s2 exp011_curva_det_f100_s2 exp012_det_effb5_mammoclip exp012_det_effb5_imagenet exp013_det_cbis_vindr exp013_det_cbis_vindr_s2"
tmux new-session -d -s bucle2 -n info "echo bucle2; bash"
for c in $CFGS; do
  tmux new-window -t bucle2 -n "$c" "cd $REPO && PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=4 .venv/bin/massfeat det-train configs/experiments/$c.yaml --wait-gpu 14000 --status outputs/experiments/bucle2_status.json --label $c > outputs/experiments/${c}_train.log 2>&1; bash"
  sleep 75
done
