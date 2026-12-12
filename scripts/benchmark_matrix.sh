#!/usr/bin/env bash
# Phase 0G benchmark (run on the host): 1000 battles at each concurrency level,
# while sampling per-container CPU/memory with `docker stats` once per second.
#   usage: scripts/benchmark_matrix.sh [count] [levels]
set -euo pipefail
cd "$(dirname "$0")/.."
COUNT="${1:-1000}"
LEVELS="${2:-1,2,4,8,16}"
STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
OUT="outputs/benchmarks/matrix-${STAMP}"
mkdir -p "$OUT"

for C in ${LEVELS//,/ }; do
  echo "== concurrency ${C}"
  STATS="$OUT/docker_stats_c${C}.csv"
  echo "ts,container,cpu_percent,mem_usage" > "$STATS"
  ( while true; do
      docker stats --no-stream --format '{{.Name}},{{.CPUPerc}},{{.MemUsage}}' \
        alakagross-showdown-1 alakagross-agent-1 2>/dev/null | sed "s/^/$(date +%s.%N),/" >> "$STATS"
      sleep 1
    done ) &
  SAMPLER=$!
  docker compose exec -T agent python -m decision_ai.cli benchmark \
      --count "$COUNT" --concurrency "$C" --timeout 120 \
      > "$OUT/benchmark_c${C}.json" 2> "$OUT/benchmark_c${C}.log" || echo "benchmark c${C} reported failures"
  kill "$SAMPLER"; wait "$SAMPLER" 2>/dev/null || true
done
python3 scripts/summarize_benchmark.py "$OUT" | tee "$OUT/SUMMARY.md"
