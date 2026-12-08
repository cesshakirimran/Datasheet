#!/usr/bin/env bash
# End-to-end test of every step without models or internet (GitHub Docs example corpus, demo LLM).
# Numbers produced by this profile are NOT research results: the demo LLM injects errors on purpose and the
# annotation labels are synthetic.
set -euo pipefail
cd "$(dirname "$0")/.."
H="python -m harag --config config.offline.yaml"
$H queries-validate > /dev/null
$H ingest
$H ask "How long is the check up period after I configure two-factor authentication?"
$H pilot --fresh
$H run --fresh
$H annotation-export --force
$H synthetic-labels
$H analyse
echo "Pilot report:  results_offline/pilot/pilot_report.md"
echo "Analysis:      results_offline/analysis/report.md"
