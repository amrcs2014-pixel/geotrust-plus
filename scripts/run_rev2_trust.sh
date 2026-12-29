#!/bin/bash
# M4: trust-baseline parameter sweep (20 seeds), after the revision campaigns
set -e
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD"
for r in trust_sparse trust_dense; do
  python scripts/run_grid.py --regime $r --seeds 20 --workers 3 --out eval/results/grid_$r.parquet
done
echo TRUST_DONE
for r in sind_sparse sind_dense; do
  python scripts/run_grid.py --regime $r --seeds 20 --workers 3 --out eval/results/grid_$r.parquet
done
echo SIND_DONE
