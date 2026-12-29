#!/bin/bash
# Drones revision campaigns (strict review): windowed robust watchdog, A16, 60 s missions. Max 3 workers (16 GB).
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
echo ALL_DONE
