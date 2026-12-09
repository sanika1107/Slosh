#!/usr/bin/env bash
# Plumbing check: verifies Kafka and the whole pipeline BEFORE you download any model.
# It starts tests/mock_llm.py, a TEST-ONLY stand-in that answers in Ollama's API format,
# runs a 150-second SLOSH run through your real Kafka broker, and scores it.
# This is not an experiment: for real results, use Ollama as described in README.md.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
PORT=${PORT:-11500}
PY=${PY:-python3}

$PY tests/mock_llm.py --port "$PORT" > runs/mock_llm.log 2>&1 &
MOCK=$!
trap 'kill $MOCK 2>/dev/null || true' EXIT
sleep 2

SET=(--config configs/local-test.yaml
     --set models.tier2.base_url=http://127.0.0.1:$PORT
     --set models.tier3.base_url=http://127.0.0.1:$PORT
     --set dataset.cache_dir=cache/smoke)
$PY -m slosh.calibrate "${SET[@]}"
$PY -m slosh.reference "${SET[@]}" --set models.tier3.concurrency=4
$PY -m slosh.run "${SET[@]}" --set policy.name=slosh --set workload.kind=flash --set run.name=smoke_flash_slosh
echo "smoke test finished: see runs/smoke_flash_slosh/figures/run_overview.png"
