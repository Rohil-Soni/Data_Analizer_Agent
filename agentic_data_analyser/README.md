# Agentic Data Analyser

Upload a dataset (CSV, Excel or Parquet), ask a question in plain English — "Why did sales drop
in Q3?", "Show me trends", "Find anything unusual" — and get an answer with a headline, key
findings, charts, tables, caveats and a "How I got this" list of the steps that were run.

An LLM (through a local [freellmapi](https://github.com/tashfeenahmed/freellmapi) router over free
model tiers) plans the analysis and picks tools. **Python does every calculation** on the full data,
and a validation layer checks every number in the answer against the tool outputs before you see it.

> Build log: `LOGBOOK.md` · Plan: `PLAN.md` · Design: `docs/ARCHITECTURE.md`

## How it works

```mermaid
flowchart LR
    Q[Question] --> T[Triage: scope + plan]
    T -- off-topic --> R[Refusal]
    T --> L[Tool loop: LLM picks tools]
    L <--> P[Python tools on the full data]
    L --> F[Fact sheet built by Python]
    F --> C[Composer writes JSON answer]
    C --> V[Validation: numbers, evidence, wording, re-checks]
    V --> A[Answer, charts, tables, steps]
```

The LLM only ever sees a compact dataset card (≤ 6,000 characters), a 5-row sample and compact tool
results, so a 5-row file and a 5-million-row file produce prompts of the same size.

## Setup

Python ≥ 3.11 (developed on 3.14).

```fish
# fish (Arch Linux)
cd agentic_data_analyser
python -m venv .venv
source .venv/bin/activate.fish
pip install -r requirements.txt
cp .env.example .env
python scripts/make_sample_data.py      # (re)creates data/sales_data.xlsx + .csv
```

```bash
# bash / zsh
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt && cp .env.example .env
```

If `pip install` fails with "from versions: none" (PyPI unreachable), use `uv` instead:
`uv pip install -r requirements.txt` (`sudo pacman -S --needed uv`). On Arch you can also install
the system packages and let the venv see them:

```fish
sudo pacman -S --needed python-pandas python-scipy python-plotly python-pyarrow python-openai \
    python-psutil python-httpx python-pytest python-openpyxl python-dotenv python-streamlit
python -m venv --system-site-packages .venv
```

Optional: `python-calamine` (much faster Excel reading), `kaleido` (PNG charts in reports).

## LLM: freellmapi

Follow **[docs/FREELLMAPI_SETUP.md](docs/FREELLMAPI_SETUP.md)** (Docker or from source), add your
free provider keys in its dashboard, and put the unified key in `.env` as `LLM_API_KEY`. Then:

```fish
python scripts/check_llm.py     # connectivity + ranks models by tool-calling reliability
```

Paste the recommended `LLM_MODEL=` line into `.env`.

## Run

```fish
streamlit run app.py            # Chat · Data · Tools tabs
python scripts/demo.py          # 3 showcase questions, headless
python -m pytest -q             # fast suite (FakeLLM, no network)
python -m pytest -m slow        # 5M-row scale benchmark
python -m pytest -m live        # needs freellmapi running
python scripts/run_evals.py --live   # evaluation suite → evals/report.md
```

Files bigger than the browser upload limit: use **Open a file by path** in the sidebar (reads
straight from disk; loaded tables are cached as Parquet under `workspace/cache/`).

## Tools (15)

| Tool | Purpose |
|---|---|
| `list_datasets` | tables in this session (the upload + saved results) |
| `data_quality_report` | issues, missing values, duplicates, outlier counts |
| `column_values` | real values of a column (no guessed filter values) |
| `describe_statistics` | summary statistics, optionally per group |
| `filter_rows` | subset / sort / top-N rows → new dataset |
| `derive_column` | safe computed column (arithmetic, %, date part, bins) — no `eval` |
| `aggregate` | group + aggregate, time buckets, % of total → new dataset |
| `compare_periods` | what drove a change between two periods |
| `trend_analysis` | per-period values, trend (slope, R², p), anomalous periods |
| `compare_groups` | t-test / Mann-Whitney / ANOVA / Kruskal / chi-square + effect size |
| `correlation` | Pearson / Spearman with p-values |
| `detect_outliers` | IQR or z-score outliers, log scale for skewed data |
| `create_chart` | bar / line / scatter / histogram / box / heatmap (Plotly) |
| `get_result` | re-fetch an earlier result (after compaction) |
| `finish_analysis` | the LLM signals it has enough evidence |

## How hallucinations and loops are controlled

- **Numbers:** the composer may only use a numbered fact sheet built by Python. Every number in the
  answer is extracted and matched against the facts (0.5% tolerance or equal after rounding); unknown
  numbers trigger one repair call, then the sentence is removed with a caveat. The answer shows
  "✓ N/N numbers verified".
- **Evidence:** each finding cites result ids; results are re-checked arithmetically.
- **Wording:** causal claims without a driver breakdown get an "association, not cause" caveat.
- **Loops:** at most `AGENT_MAX_STEPS` tool calls, duplicate calls blocked, stops after 2 turns
  without progress, 3 errors in a row, or `AGENT_MAX_SECONDS`; a deterministic answer is used if the
  composer fails twice.
- **Scope:** questions that need anything other than the loaded dataset are refused with a fixed text.

## Data preservation

Every dataset, tool result, chart, LLM message and routed model of a session is saved under
`workspace/<session_id>/` (see `docs/ARCHITECTURE.md`). `workspace/` is runtime data: delete it
whenever you like (`workspace/cache/` holds the Parquet cache of loaded files).

## Limitations

- One table per session; no joins, SQL databases or multi-file analysis.
- More than 10M rows (or files needing over half the free RAM) are refused — sample upstream.
- Free LLM tiers change without notice and have daily caps; answer quality depends on the routed model.
- Statistical tests report associations; nothing here proves causation.
- `.xls` (old Excel) is not supported.

## Layout

```
app.py                      Streamlit UI (Chat, Data, Tools)
analyser/config.py          settings from .env
analyser/ingestion.py       CSV/XLSX/Parquet loading, type cleanup, large-file handling
analyser/profiling.py       column roles, statistics, data-quality report, dataset card
analyser/datastore.py       named tables for chaining (df, df_1, …)
analyser/session.py         session: results, cache, workspace persistence
analyser/tools/             the 15 tools + registry (JSON schemas, safe dispatch)
analyser/llm/               freellmapi client, FakeLLM, payload protocol
analyser/agent/             prompts, triage, tool loop, guards, composer, trace
analyser/validation/        fact sheet + deterministic checks
analyser/ui/                Streamlit helpers
scripts/                    sample/big data, check_llm, run_evals, demo, start_freellmapi.sh
evals/                      evaluation questions + report
docs/                       freellmapi setup, architecture
tests/                      pytest suite
```
