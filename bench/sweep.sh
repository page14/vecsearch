#!/usr/bin/env bash
# Parameter sweep: vecsearch and hnswlib on the same random dataset, for M = 8, 16, 32.
# Results go to bench/results.csv; then draw the chart with bench/plot.py.
#
#   bash bench/sweep.sh            # 100k x 128 (takes a few minutes)
#   N=20000 bash bench/sweep.sh    # quick version
set -euo pipefail
cd "$(dirname "$0")/.."

N=${N:-100000}
DATA=data/rand${N}
CSV=bench/results.csv

make -s build/bench_hnsw
[ -f "${DATA}_base.fvecs" ] || python3 bench/gen_random.py --n "$N" --out "$DATA"
rm -f "$CSV"

for M in 8 16 32; do
    echo "=== vecsearch M=$M"
    ./build/bench_hnsw "${DATA}_base.fvecs" "${DATA}_query.fvecs" "${DATA}_groundtruth.ivecs" \
        -M "$M" -efc 200 -csv "$CSV"
    echo "=== hnswlib M=$M"
    python3 bench/compare_hnswlib.py "${DATA}_base.fvecs" "${DATA}_query.fvecs" \
        "${DATA}_groundtruth.ivecs" --M "$M" --efc 200 --csv "$CSV"
done

python3 bench/plot.py "$CSV" --M 16 --out bench/recall_qps.png
