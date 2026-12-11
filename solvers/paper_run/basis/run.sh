#!/bin/bash
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
i=0
for cfg in "unit 1" "unit 5" "sqrt 1" "sqrt 5" "literal 1" "literal 5" "unit 20" "sqrt 20"; do
  set -- $cfg
  ../.venv/bin/python run_basis.py $1 $2 $((1000*i)) 480 paper_run/basis/$1_$2.jsonl > /dev/null 2>paper_run/basis/$1_$2.err &
  i=$((i+1))
done
wait
