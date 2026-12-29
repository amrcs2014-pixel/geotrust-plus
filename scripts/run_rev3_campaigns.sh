#!/bin/bash
# Revision campaigns rerun with the final watchdog (z=4.5, 2 s window, 10 s hold). Max 3 workers (16 GB).
set -e
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD"
run() { python scripts/run_grid.py --regime "$1" --seeds "$2" --workers "$3" --out "eval/results/grid_$1.parquet" ${4:+--n200 $4}; }
run drones2_sparse 30 3
run drones2_dense 30 3 skip
run onset2_sparse 30 3
run onset2_dense 30 3
run long_sparse 20 3
run long_dense 20 3
run drones2_dense 30 2 only
for r in trust_sparse trust_dense sind_sparse sind_dense; do run $r 20 3; done
echo ALL_DONE
