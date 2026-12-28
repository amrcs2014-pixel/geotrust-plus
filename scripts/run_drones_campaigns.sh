#!/bin/bash
# MDPI Drones extension campaigns (30 seeds; N=200 with 10 seeds and 2 workers)
cd "$(dirname "$0")/.."
set -e
export PYTHONPATH="$PWD"
python scripts/run_grid.py --regime drones_sparse --seeds 30 --workers 3 --out eval/results/grid_drones_sparse.parquet > eval/results/drones_sparse.out 2>&1
python scripts/run_grid.py --regime drones_dense --seeds 30 --workers 3 --n200 skip --out eval/results/grid_drones_dense.parquet > eval/results/drones_dense.out 2>&1
python scripts/run_grid.py --regime onset_sparse --seeds 30 --workers 3 --out eval/results/grid_onset_sparse.parquet > eval/results/onset_sparse.out 2>&1
python scripts/run_grid.py --regime onset_dense --seeds 30 --workers 3 --out eval/results/grid_onset_dense.parquet > eval/results/onset_dense.out 2>&1
python scripts/run_grid.py --regime drones_dense --seeds 30 --workers 2 --n200 only --out eval/results/grid_drones_dense.parquet > eval/results/drones_dense_n200.out 2>&1
echo ALL_DONE
