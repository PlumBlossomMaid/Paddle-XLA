#!/usr/bin/env bash
# Runs the full TPU benchmark set and writes JSON + logs under results/.
#
# Usage: bash benchmarks/run_all.sh [tag]
#   tag defaults to a UTC timestamp, e.g. 20261127T1745
set -eo pipefail

HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/.." && pwd)
TAG=${1:-$(date -u +%Y%m%dT%H%M)}
OUT="$HERE/results/$TAG"
mkdir -p "$OUT"

echo "== environment -> $OUT/env.json"
python3 "$HERE/collect_env.py" --json "$OUT/env.json"

echo "== building direct PJRT benchmark"
bash "$HERE/build.sh"

echo "== direct PJRT benchmark (raw TPU)"
"$HERE/build/pjrt_bench" --json "$OUT/pjrt_bench.json" | tee "$OUT/pjrt_bench.log"

echo "== building custom_tpu plugin"
bash "$ROOT/poc/xla-plugin/build.sh" >/dev/null

echo "== Paddle end-to-end benchmark (plugin path)"
CUSTOM_DEVICE_ROOT="$ROOT/poc/xla-plugin" \
  python3 "$HERE/paddle_e2e.py" --json "$OUT/paddle_e2e.json" | tee "$OUT/paddle_e2e.log"

echo
echo "done: $OUT"
ls -1 "$OUT"
