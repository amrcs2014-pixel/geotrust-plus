#!/bin/bash
# Resume of run_rev3_campaigns.sh after interruption (run_grid skips finished part files).
set -e
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD"
run() { python scripts/run_grid.py --regime "$1" --seeds "$2" --workers "$3" --out "eval/results/grid_$1.parquet" ${4:+--n200 $4}; }
run long_sparse 20 3
run long_dense 20 3
run drones2_dense 30 2 only
for r in trust_sparse trust_dense sind_sparse sind_dense; do run $r 20 3; done
echo ALL_DONE
