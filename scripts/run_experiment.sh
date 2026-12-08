#!/usr/bin/env bash
# Thesis workflow on macOS/Linux (Windows: scripts/run_experiment.ps1). Needs Ollama running with the model pulled.
# Stops after the main run: annotate the workbook by hand, then run the last two commands.
set -euo pipefail
cd "$(dirname "$0")/.."
H="python -m harag"
[ -f data/wos/articles.jsonl ] || $H fetch
[ -f data/index/meta.json ] || $H ingest
$H check
$H queries-validate
$H pilot
echo "Read results/pilot/pilot_report.md before continuing. Press Enter to run the 60 main queries."
read -r
$H run
$H annotation-export
echo "Now annotate results/annotation/annotation_workbook.xlsx, then run:"
echo "  $H annotation-import results/annotation/annotation_workbook.xlsx"
echo "  $H analyse"
