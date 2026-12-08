# Thesis workflow on Windows (PowerShell). Run from the project folder with the virtual environment active:
#   .\.venv\Scripts\Activate.ps1 ; .\scripts\run_experiment.ps1
# Needs the Ollama app running and the model pulled:  ollama pull qwen2.5:7b-instruct-q4_K_M
$ErrorActionPreference = "Stop"
Set-Location (Join-Path $PSScriptRoot "..")
function H { python -m harag @args; if ($LASTEXITCODE -ne 0) { throw "harag $args failed" } }

if (-not (Test-Path "data\wos\articles.jsonl")) { H fetch }
if (-not (Test-Path "data\index\meta.json")) { H ingest }
H check
H queries-validate
H pilot
Write-Host "Read results\pilot\pilot_report.md before continuing."
Read-Host "Press Enter to run the 60 main queries"
H run
H annotation-export
Write-Host "Now annotate results\annotation\annotation_workbook.xlsx in Excel, then run:"
Write-Host "  python -m harag annotation-import results\annotation\annotation_workbook.xlsx"
Write-Host "  python -m harag analyse"
