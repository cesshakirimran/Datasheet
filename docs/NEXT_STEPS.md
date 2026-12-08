# What to do next: step-by-step guide

This is the checklist for running the thesis experiment on your laptop (Windows 11, i9-13900H, 16 GB RAM,
RTX 4060). Tick the boxes as you go. Each step says what you do, what the system does, and what to check
before moving on.

**What only you can do:** write the queries and reference answers (step 4), annotate the workbook (step 7),
make the pilot decisions (step 5) and write the thesis text. The software does the rest.

---

## Step 0 – Before you start

- [ ] Get supervisor approval for the Chapter 4 configuration (Web of Science Help Center, Qwen2.5-7B, E5-base-v2,
      ChromaDB, 60 + 10 queries, 30 annotated queries).
- [ ] Revise literature review section 2.2.3.2 so the reranking rationale matches the final design
      (no reranking).
- [ ] Check what the faculty requires for documenting AI assistance, and keep a note of how this software was
      developed.

## Step 1 – Install (once, about 30 minutes)

1. Install **Python 3.11** from <https://www.python.org/downloads/>. Tick "Add python.exe to PATH".
2. Install **Ollama** from <https://ollama.com/download> and start it (it runs in the system tray).
3. Install **Git** from <https://git-scm.com/download/win> if you don't have it.
4. Open **PowerShell** and run:

```powershell
ollama pull qwen2.5:7b-instruct-q4_K_M          # about 4.7 GB
git clone https://github.com/cesshakirimran/Datasheet.git
cd Datasheet
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt                  # several minutes (PyTorch, ChromaDB, RAGAS)
```

If PowerShell refuses to run `Activate.ps1`, run this once and try again:
`Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`

Every time you open a new PowerShell window later: `cd Datasheet` and `.\.venv\Scripts\Activate.ps1`.

- [ ] Optional check that nothing is broken: `python -m pytest -q` (all tests pass, no models needed).

## Step 2 – Build the knowledge base (about 10–20 minutes)

```powershell
python -m harag fetch      # downloads the Help Center articles -> data\wos\
python -m harag ingest     # chunks, embeds with E5-base-v2 (downloaded once), stores in ChromaDB -> data\index\
```

- [ ] Write down for the thesis: download date and number of articles (`data\wos\fetch_meta.json`), number of
      chunks and chunk sizes (`data\index\corpus_stats.json`).
- [ ] Do **not** commit `data\wos\` to GitHub (it is Clarivate's content; it is already git-ignored).

## Step 3 – Check the system

```powershell
python -m harag check
python -m harag ask "How do I export records to EndNote?"
streamlit run app.py       # opens the user interface in the browser; Ctrl+C to stop
```

- [ ] `check` shows `[ok]` on every line.
- [ ] The test answer is sensible, and its sources are real Help Center articles.
- [ ] Take screenshots of the Streamlit interface for the implementation chapter.

## Step 4 – Write the queries (your main manual work, 1–2 days)

```powershell
python -m harag queries-template      # creates data\queries\queries.xlsx
```

Open `data\queries\queries.xlsx` in Excel. It has 10 pilot rows (P01–P10) and 60 main rows (Q01–Q60). For each:

| Column | What to write |
| --- | --- |
| query_type | factual, procedural or multi_document (dropdown) |
| query | the question as a Help Center user would ask it |
| reference_answer | the correct answer, written from the official article(s) only |
| source_urls | the article URL(s), one per line (multi_document needs at least two) |
| information_points | what a complete answer must contain, one point per line (used for answer coverage) |

Tips: browse the help centre categories so queries cover different topics; mix the three types (for example
20 / 20 / 20 for the main set); pilot and main queries must be different.

```powershell
python -m harag queries-validate      # fix every ERROR it lists, then run it again until it says OK
```

## Step 5 – Pilot (about 10–30 minutes)

```powershell
python -m harag pilot
```

Open `results\pilot\pilot_report.md` and decide:

- [ ] **RAGAS scores computed** for all 10? If not, set `backend: builtin` under `ragas:` in `config.yaml`
      (same metric definitions, same model) and note the switch in the thesis.
- [ ] **Verification output parsed** for all 10? If not, tell me which queries failed.
- [ ] **Answers stopped at the 400-token limit** or **prompts at risk of truncation** > 0? Report it; raise the
      limit in `config.yaml` only if it happens often.
- [ ] **Post-repair verification**: keep it (`post_repair_verification: true`) or turn it off. Write down why.
- [ ] Note the estimated time for the main run.

If you change `config.yaml`, run `python -m harag pilot --fresh` again. Pilot queries are never used in the
results.

## Step 6 – Main run (roughly 1–3 hours, the pilot report gives the estimate)

```powershell
python -m harag run
```

Keep the laptop plugged in and stop it from sleeping. If it stops, run the same command again: it continues
where it stopped.

## Step 7 – Annotation (your second manual work, 1–2 days)

```powershell
python -m harag annotation-export
```

Open `results\annotation\annotation_workbook.xlsx` in Excel. **Do not open `annotation_key.json`** until you
have finished, because it tells you which system produced each response.

- **Responses** sheet: `correct` = 1 if the response answers the query correctly according to the reference
  answer, otherwise 0.
- **Claims** sheet: label each claim against the **retrieved context** (Contexts sheet, same context_id) as
  supported, unsupported or contradicted. Do not use the reference answer or your own knowledge here.
- **Coverage** sheet: `covered` = 1 if the response contains the information point, otherwise 0.
- Follow the Instructions sheet; use the notes columns for borderline cases.

```powershell
python -m harag annotation-import results\annotation\annotation_workbook.xlsx
```

Fix any cell it reports and import again until there are no problems.

## Step 8 – Analysis (1 minute)

```powershell
python -m harag analyse
```

Everything is in `results\analysis\`:

| File | Use in the thesis |
| --- | --- |
| `report.md` | all RQ1, RQ2, RQ3 and cost/latency tables |
| `rq2_ragas.png`, `rq2_human.png` | RQ2 figures |
| `rq3_reliability.png`, `rq3_roc.png`, `rq3_ablation.png` | RQ3 figures |
| `latency_stages.png` | secondary measures |
| `results.json`, `*.csv` | exact numbers and per-query data for the appendix |

## Step 9 – Write up and archive

- [ ] Results chapter: tables and figures from `report.md`; report counts next to every percentage (n = 30).
- [ ] Discussion: self-evaluation bias (same model everywhere), single annotator, claim lists from the system,
      small sample, one knowledge base.
- [ ] Appendix: prompts (`harag/prompts.py`), configuration (`config.yaml`), hardware and package versions
      (`results\main\run_meta.json`).
- [ ] Optional: keep your queries and results in GitHub:
      `git add data/queries results -f` then `git commit -m "Thesis queries and results"` and `git push`
      (never `data/wos`).

---

## If something goes wrong

| Problem | Fix |
| --- | --- |
| `Ollama not reachable` | start the Ollama app; check <http://localhost:11434> opens in the browser |
| `Model ... not found` | `ollama pull qwen2.5:7b-instruct-q4_K_M` |
| `No index in data\index` | run `python -m harag ingest` |
| `fetch` fails with 403 or 404 | the help centre may block API access from your network; try again later or from another network, and send me the message |
| Very slow answers | check in Task Manager that the GPU is used; close other heavy programs |
| `Index was built with ...` | you changed the embedding settings; run `ingest` again |
| `settings or queries changed` | expected after editing `config.yaml` or the queries: the old run is moved aside and a new one starts |
| Anything else | copy the full error message and send it to me |

Try the whole workflow without models at any time:
`python -m harag --config config.offline.yaml ...` or `bash scripts/run_offline_demo.sh` (Git Bash). Those
numbers are fake and must never be reported.
