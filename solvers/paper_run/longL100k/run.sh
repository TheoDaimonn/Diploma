#!/bin/bash
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
while read s j; do ../.venv/bin/python run_longL.py $s 100000 $j paper_run/longL100k/s$s & done < paper_run/longL/seeds.txt
wait
