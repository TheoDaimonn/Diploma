#!/bin/bash
# 8 процессов по одному потоку; caffeinate не дает ноутбуку заснуть. Повторный запуск продолжает с места остановки.
cd "$(dirname "$0")/.."
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PY=../.venv/bin/python
$PY run_paper.py recover > paper_run/recover.log 2>&1 &
for w in 0 1 2 3 4 5 6 7; do $PY run_paper.py worker $w 8 >> paper_run/worker.log 2>&1 & done
wait
$PY run_paper.py report
