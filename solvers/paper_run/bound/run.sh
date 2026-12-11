#!/bin/bash
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PY=../.venv/bin/python; O=paper_run/bound; T=420
$PY run_bound.py warm teacher_paper_A.npz $T $O/warm_A.json &
$PY run_bound.py warm teacher_centers_184.npz $T $O/warm_184.json &
i=0
for s in 1 1 5 5 20 20; do $PY run_bound.py cold $s $i $T $O/cold_${s}_$i.json & i=$((i+1)); done
wait
