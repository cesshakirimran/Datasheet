#!/usr/bin/env bash
# Full experiment with the real models in config.yaml (Ollama must be running).
set -euo pipefail
cd "$(dirname "$0")/.."
python -m harag check
python -m harag ingest
python -m harag calibrate
python -m harag evaluate          # RQ2 report: results/test/report.md
python -m harag rq1-export        # RQ1: claims to label  -> results/rq1/claims_to_label.csv
python -m harag rq3-export        # RQ3: answers to label -> results/rq3/answers_to_label.csv
pip freeze > results/environment.txt
command -v ollama >/dev/null && ollama list > results/ollama_models.txt || true
echo "RQ2 report: results/test/report.md"
echo "Now label results/rq1/claims_to_label.csv and results/rq3/answers_to_label.csv (or use the app's Annotate tab),"
echo "then run: python -m harag rq1-eval <labels.csv>  and  python -m harag rq3-eval <labels.csv>"
