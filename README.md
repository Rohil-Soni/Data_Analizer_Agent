# Agentic Data Analyser

Agentic Data Analyser is an interactive, data-grounded analysis assistant built with Python and Streamlit. It lets a user upload a CSV or Excel/Parquet dataset, ask questions in natural language, and receive verified findings, charts, tables, caveats, and an auditable analysis trail.

The application combines an LLM planning layer with deterministic Python analysis:

- the LLM triages the request and chooses analysis tools;
- Python performs calculations over the complete dataset;
- every reported number is checked against Python-generated facts;
- unsupported or uncertain findings are repaired, removed, or clearly caveated.

For the existing, implementation-focused documentation, see:

- [Application README](agentic_data_analyser/README.md)
- [Architecture](agentic_data_analyser/docs/ARCHITECTURE.md)
- [FreeLLM API setup](agentic_data_analyser/docs/FREELLMAPI_SETUP.md)
- [Project plan](agentic_data_analyser/PLAN.md)
- [Build log](agentic_data_analyser/LOGBOOK.md)

## Table of contents

- [Highlights](#highlights)
- [How it works](#how-it-works)
- [Supported data](#supported-data)
- [Requirements](#requirements)
- [Installation](#installation)
- [Configure the LLM](#configure-the-llm)
- [Run the application](#run-the-application)
- [Using the interface](#using-the-interface)
- [Available analysis tools](#available-analysis-tools)
- [Output and validation](#output-and-validation)
- [Session workspace](#session-workspace)
- [Testing and evaluation](#testing-and-evaluation)
- [Troubleshooting](#troubleshooting)
- [Project structure](#project-structure)
- [Limitations](#limitations)
- [Security and privacy](#security-and-privacy)

## Highlights

- Natural-language questions for descriptive and exploratory analysis
- CSV, Excel (`.xlsx`, `.xlsm`), and Parquet input
- Disk-backed loading for files too large to upload through the browser
- A compact dataset card instead of sending every row to the LLM
- Safe data transformations and named datasets for analysis chaining
- Aggregate, period, trend, group, correlation, and outlier analysis
- Interactive Plotly charts
- Deterministic verification of numerical claims
- Session persistence for datasets, results, figures, traces, and answers
- An offline test mode using `FakeLLM`
- Live model-tool reliability checking

## How it works

```mermaid
flowchart LR
    User[Natural-language question] --> Triage[Triage scope and plan]
    Triage -->|Out of scope| Refusal[Deterministic refusal]
    Triage -->|In scope| Loop[Tool-selection loop]
    Loop --> Tools[Deterministic Python tools]
    Tools --> Loop
    Loop --> Facts[Fact sheet]
    Facts --> Composer[LLM answer composer]
    Composer --> Validation[Python validation]
    Validation --> Answer[Headline, findings, charts, tables, and caveats]
```

The LLM receives a dataset summary and a small sample rather than the entire table. Python receives the full loaded DataFrame and creates compact, structured results. The answer composer may use only those validated results when preparing the response.

The normal question pipeline has approximately:

1. one triage call;
2. up to the configured number of tool-loop turns;
3. one composition call;
4. optional repair and fallback handling.

## Supported data

| Format | Extensions | Notes |
|---|---|---|
| CSV | `.csv` | Automatically sampled for type and encoding cleanup |
| Excel | `.xlsx`, `.xlsm` | Workbook sheets can be selected in the sidebar |
| Parquet | `.parquet` | Efficient loading and caching |

Files are limited by `MAX_UPLOAD_MB` for browser uploads. The default is 1024 MB. Larger or local files can be opened directly from a filesystem path, subject to the application's size and memory guardrails.

Old Excel `.xls` files are not supported.

## Requirements

- Python 3.11 or newer
- A working package environment (`venv`, `uv`, Conda, or system packages)
- An OpenAI-compatible `freellmapi` instance for live natural-language answers
- Optional: Docker if starting `freellmapi` with Docker

Core Python dependencies include pandas, NumPy, SciPy, Plotly, Streamlit, OpenPyXL, PyArrow, OpenAI, HTTPX, and pytest.

## Installation

Run commands from the repository root unless a command explicitly says otherwise.

### Linux, macOS, or Windows using Bash

```bash
cd agentic_data_analyser
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
cp .env.example .env
python scripts/make_sample_data.py
```

### Fish shell

```fish
cd agentic_data_analyser
python -m venv .venv
source .venv/bin/activate.fish
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
cp .env.example .env
python scripts/make_sample_data.py
```

### Arch Linux note

If PyPI is unavailable or package installation is slow, `uv` can be used:

```bash
python -m pip install uv
uv pip install -r requirements.txt
```

The sample data script recreates:

- `data/sales_data.xlsx`
- `data/sales_data.csv`

## Configure the LLM

The application uses a local `freellmapi` OpenAI-compatible API rather than calling a provider directly.

1. Start `freellmapi` on `http://localhost:3001`:

   ```bash
   bash scripts/start_freellmapi.sh docker
   ```

   or:

   ```bash
   bash scripts/start_freellmapi.sh source
   ```

2. Open the `freellmapi` dashboard and configure provider keys.
3. Copy the unified `freellmapi-...` key into `.env`.
4. Rank and choose a model:

   ```bash
   python scripts/check_llm.py
   ```

5. Add the recommended model to `.env`:

   ```dotenv
   LLM_API_KEY=freellmapi-your-unified-key
   LLM_MODEL=the-recommended-model
   ```

Complete setup details are in [FreeLLM API setup](agentic_data_analyser/docs/FREELLMAPI_SETUP.md).

## Environment variables

| Variable | Default | Purpose |
|---|---|---|
| `LLM_BASE_URL` | `http://localhost:3001/v1` | OpenAI-compatible LLM endpoint |
| `LLM_API_KEY` | unset | Unified FreeLLM API key |
| `LLM_MODEL` | `auto:smart` | Routed model or model alias |
| `LLM_TIMEOUT_S` | `60` | Per-request timeout in seconds |
| `LLM_MAX_RETRIES` | `2` | HTTP retry count |
| `LLM_CONTEXT_BUDGET_TOKENS` | `24000` | Approximate tool-history budget before compaction |
| `AGENT_MAX_STEPS` | `8` | Maximum tool calls for one question |
| `AGENT_MAX_SECONDS` | `180` | Maximum wall-clock time for one question |
| `MAX_UPLOAD_MB` | `1024` | Maximum browser upload size |
| `WORKSPACE_DIR` | `workspace` | Session and cache storage location |

Keep `MAX_UPLOAD_MB` consistent with `maxUploadSize` in `.streamlit/config.toml`.

Never commit `.env` or provider credentials.

## Run the application

Start Streamlit from the application directory:

```bash
cd agentic_data_analyser
streamlit run app.py
```

Open the URL printed by Streamlit, normally <http://localhost:8501>.

Run the bundled sample analysis headlessly:

```bash
python scripts/demo.py
```

## Using the interface

### Chat

Use the Chat tab to ask analytical questions. Useful example prompts include:

- “Why did sales drop in Q3?”
- “How did revenue change over 2025?”
- “Compare the regions and explain the largest differences.”
- “Find correlations and unusual periods.”
- “Show the top 10 products by profit.”

Answers include a headline, findings, evidence identifiers, charts and tables when appropriate, caveats, and the steps used.

### Data

The Data tab displays:

- a table preview;
- column types and profile statistics;
- missing values and duplicate checks;
- outlier indicators;
- sheet selection for Excel workbooks.

### Tools

The Tools tab exposes the registered tools as manual forms. It is useful for inspecting intermediate calculations and creating derived datasets.

### Loading a dataset

Use one of these sidebar options:

- upload a file;
- use the bundled sales sample;
- enter a local filesystem path and select **Open**.

Path loading avoids copying a large file through the browser. It can still use a Parquet cache for faster reuse.

## Available analysis tools

| Tool | Purpose |
|---|---|
| `list_datasets` | List the source and derived datasets in the session |
| `data_quality_report` | Find missing values, duplicates, and quality issues |
| `column_values` | Return real values from a column |
| `describe_statistics` | Summarize columns, optionally within groups |
| `filter_rows` | Filter, sort, or select top-N rows |
| `derive_column` | Create arithmetic, percentage, date-part, or bin columns safely |
| `aggregate` | Group, aggregate, bucket time, or calculate percentages |
| `compare_periods` | Compare periods and identify the drivers of change |
| `trend_analysis` | Measure trend, significance, slope, and unusual periods |
| `compare_groups` | Run statistical group comparisons and effect-size checks |
| `correlation` | Calculate Pearson or Spearman correlations |
| `detect_outliers` | Detect IQR or z-score outliers |
| `create_chart` | Create bar, line, scatter, histogram, box, or heatmap charts |
| `get_result` | Re-fetch a previous compacted result |
| `finish_analysis` | Finish the tool loop when sufficient evidence is available |

Tools produce named datasets where relevant. Derived datasets can then be used by later tools in the same session.

## Output and validation

### Answer structure

A final answer can contain:

- a headline;
- a Markdown summary;
- key findings;
- evidence result IDs;
- charts;
- tables;
- caveats;
- a numbered analysis trail;
- a numerical verification summary.

### Numerical verification

The composer receives a numbered fact sheet generated from the tool results. The validator:

- extracts numbers from the answer;
- matches them to facts within rounding/relative tolerances;
- rejects unsupported numbers;
- performs arithmetic reconciliation for totals and percentages;
- adds “association, not cause” wording caveats where causal language is not supported.

If validation fails, the system attempts one repair. It then removes unsupported sentences and can fall back to a deterministic answer.

### Loop protection

The agent stops on:

- the configured tool-step limit;
- duplicate tool calls;
- repeated no-progress turns;
- consecutive tool errors;
- the configured wall-clock limit;
- empty or malformed turn patterns.

## Session workspace

Each session is written below `workspace/<session-id>/`:

```text
workspace/
  cache/
    <sha1>.parquet
  <session_id>/
    session.json
    datasets/
    results/
    figures/
    questions/
      <n>/
        trace.jsonl
        answer.json
```

The workspace contains runtime data and can be deleted when it is no longer needed. Reopening a file by path may reuse a Parquet cache.

The trace includes routed provider/model details and LLM requests and responses where available.

## Testing and evaluation

The default pytest configuration excludes slow benchmarks and live LLM tests.

```bash
# Fast offline suite
python -m pytest -q

# Slow 5-million-row scale tests
python -m pytest -m slow

# Live tests against freellmapi
python -m pytest -m live

# Live evaluation suite
python scripts/run_evals.py --live
```

The evaluation suite can be limited to selected cases:

```bash
python scripts/run_evals.py --live --only q3_drivers,oos_poem
```

The live report is written to `agentic_data_analyser/evals/report.md`.

## Troubleshooting

### Streamlit cannot reach the LLM

- confirm `freellmapi` is running;
- confirm `LLM_BASE_URL` points to `/v1`;
- confirm `LLM_API_KEY` is the unified key;
- run `python scripts/check_llm.py`.

### Package installation fails

- verify Python is 3.11 or newer;
- upgrade pip inside the virtual environment;
- try `uv pip install -r requirements.txt`;
- ensure enough disk space for NumPy, SciPy, PyArrow, and Streamlit.

### A file does not load

- confirm it is `.csv`, `.xlsx`, `.xlsm`, or `.parquet`;
- for very large local files, use **Open a file by path**;
- check available memory;
- inspect the detailed loading error shown by Streamlit.

### An answer is incomplete or conservative

- free-tier providers and routing can change;
- run the model reliability check and select a tool-calling model;
- narrow the question;
- increase `AGENT_MAX_STEPS` if the task needs more tools;
- verify that the relevant column names are present in the Data tab.

## Project structure

```text
agentic_data_analyser/
├── app.py                    # Streamlit entry point
├── analyser/
│   ├── agent/                # Triage, tool loop, prompting, and answer composition
│   ├── llm/                  # FreeLLM API client and protocol
│   ├── tools/                # Data, statistics, analysis, and chart tools
│   ├── validation/           # Fact sheet and deterministic checks
│   ├── ui/                   # Streamlit rendering helpers
│   ├── config.py             # Environment settings
│   ├── ingestion.py          # File loading and size safeguards
│   ├── profiling.py          # Dataset profile and quality summary
│   ├── datastore.py          # Named derived datasets
│   └── session.py            # Session state and workspace persistence
├── scripts/                  # Setup, demo, model check, and evaluation utilities
├── tests/                    # Offline, live, scale, and UI tests
├── docs/                     # Architecture and provider setup
├── evals/                    # Evaluation cases and report
├── data/                     # Bundled sample datasets
└── workspace/                # Runtime session data
```

## Limitations

- The current application analyzes one primary table at a time
- SQL databases and join-based multi-table workflows are not built in
- Files above the configured memory guardrails are refused
- Statistical tests measure association or distribution differences, not causation
- Free LLM models may have rate limits or unavailable provider tiers
- Answer quality depends on the selected model's tool-calling reliability
- Large or highly complex datasets may require narrower questions

## Security and privacy

- Dataset values are processed locally by Python
- Compact summaries are sent to the configured LLM endpoint
- The default setup uses a local `freellmapi` endpoint
- The `.env` file and API key must remain local and uncommitted
- Session files are stored under `WORKSPACE_DIR`
- Delete `workspace/` or a specific session directory to remove local runtime artifacts

## Contributing

Before changing behavior:

1. read [Architecture](agentic_data_analyser/docs/ARCHITECTURE.md);
2. run the smallest relevant pytest target;
3. add or update tests for behavior that changed;
4. run the default offline suite before submitting;
5. avoid committing `.env`, provider keys, caches, or generated workspace data.
