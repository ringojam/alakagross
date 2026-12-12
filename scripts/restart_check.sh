#!/usr/bin/env bash
# Phase 0H test 15: re-run after container restarts (run on the host).
#   1. restart showdown -> wait healthy -> healthcheck + integration subset + battles
#   2. restart agent    -> same checks
#   3. restart showdown *during* a battle run -> the run must terminate (no hang),
#      record the failures, and later battles must succeed again.
set -euo pipefail
cd "$(dirname "$0")/.."
DC="docker compose"

wait_healthy() {
  local cid; cid=$($DC ps -q showdown)
  for _ in $(seq 1 60); do
    [ "$(docker inspect -f '{{.State.Health.Status}}' "$cid")" = healthy ] && return 0
    sleep 1
  done
  echo "showdown did not become healthy" >&2; return 1
}

checks() {
  $DC exec -T agent python -m decision_ai.cli healthcheck >/dev/null
  $DC exec -T agent python -m pytest -q -p no:logging tests/integration -k "test_01_03 or test_06_11 or test_14"
  $DC exec -T agent python -m decision_ai.cli battle --count 10 --concurrency 2 --no-protocol --no-decisions 2>/dev/null \
    | python3 -c 'import json,sys; s=json.load(sys.stdin); print("battles_ok",s["battles_ok"],"failed",s["battles_failed"]); sys.exit(s["battles_failed"]!=0)'
}

echo "== [1] restart showdown"; $DC restart showdown; wait_healthy; checks
echo "== [2] restart agent";    $DC restart agent;    wait_healthy; checks

echo "== [3] restart showdown during a run"
$DC exec -T agent python -m decision_ai.cli battle --count 1500 --concurrency 4 --timeout 20 \
    --no-protocol --no-decisions > outputs/restart_during_run.json 2>/dev/null &
RUN_PID=$!
sleep 6
$DC restart showdown
wait_healthy
set +e; wait $RUN_PID; RC=$?; set -e
python3 - <<'PY'
import json
s = json.load(open("outputs/restart_during_run.json"))
print("during-restart run: total", s["battles_total"], "ok", s["battles_ok"], "failed", s["battles_failed"])
print("errors:", s["errors"][:5])
assert s["battles_total"] == 1500, "run must account for every battle (no hang, no loss)"
assert 1 <= s["battles_failed"] <= 8, "restart should hit only the in-flight battles"
assert all(e.startswith("timeout") for e in s["errors"]), s["errors"]
PY
echo "(exit code of interrupted run: $RC; non-zero expected because in-flight battles failed)"
echo "== [3b] after restart"; checks
echo "restart_check: OK"
