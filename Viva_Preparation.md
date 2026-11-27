# Viva preparation – AI Agentic Data Analysis Tool (progress review)

Scope of this review: the **data layer, the 13 analysis tools, the Streamlit app (Data + Tools tabs)
and the choice of FreeLLMAPI**. The LLM integration and the agent are *planned work* — if asked, say
so plainly and point to the Work-to-be-done slide.

Who answers what (matches the Individual Contribution slide):
- **K.S. Aravind** – architecture, UML, tool registry / JSON schemas, DataStore, FreeLLMAPI choice
- **Kush Sharma** – Streamlit UI, data ingestion & cleaning, large files
- **Kushagra Pandey** – profiling & data quality, analysis tools, statistics, charts, tests

---

## 1. Project and motivation (anyone)

**Q: What problem are you solving, in one sentence?**
People who can't code or don't know statistics should be able to ask questions about their own dataset
in plain English and get correct answers with charts.

**Q: Why not just give the dataset to ChatGPT?**
Two reasons. (1) Size: an LLM only reads a limited amount of text, so a 3,000-row file is already
around 100k tokens and a million rows is impossible. (2) Accuracy: LLMs are bad at arithmetic over many rows
and can invent numbers (hallucination). In our design the LLM will only *choose* tools; Python does
every calculation on the full data.

**Q: What is "agentic" about it?**
An agent decides its own next step: it picks a tool, looks at the result, and decides whether it needs
another step. Today we have built the tools the agent will use; the agent loop is the next phase.

**Q: What have you actually completed?**
Data loading and cleaning (CSV / Excel / Parquet), automatic profiling and a data-quality report,
13 analysis tools with validated inputs, a chart tool, the Streamlit app with Data and Tools tabs,
support for very large files, 120+ automated tests, and FreeLLMAPI selected and running locally.

**Q: Is it a research project or an application?**
Application-based, built on findings from the literature (Data Interpreter, InfiAgent-DABench,
DSBench, ReAct, Toolformer).

## 2. Literature review (Aravind)

**Q: What did Data Interpreter / DSBench find, and how is your approach different?**
Those agents write and run their own code. Benchmarks show they often fail because of execution errors and
wrong results. We do not let the model write code: it can only call a fixed set of tested tools
with validated arguments. Safer, easier to verify, easier to test.

**Q: What is ReAct?**
A prompting method where the model alternates reasoning ("I need revenue by quarter") with actions
(calling a tool) and observations (the tool result). Our planned agent loop follows this idea.

**Q: What is Toolformer's relevance?**
It showed language models can learn when to call external tools such as a calculator. The lesson for
us: give exact computation to tools instead of the model.

**Q: What is hallucination?**
The model producing fluent but false content. For data analysis the dangerous case is made-up
numbers. Our tools return structured results, so numbers can later be checked against them.

## 3. Architecture and design (Aravind)

**Q: Explain your class diagram.**
`Ingestion` creates a `LoadResult` (clean DataFrame + notes). A `Session` is built from it and owns a
`DataStore` (all tables: the upload `df` and results `df_1`, `df_2`, …), the `DatasetProfile`, and all
`ToolResult`s. The `ToolRegistry` holds the 13 `Tool`s; `run_tool` validates arguments and returns a
`ToolResult` (summary, table, numbers, chart).

**Q: Explain the sequence diagram.**
User uploads → UI calls `load_file` → gets `LoadResult` → calls the profiler → shows preview,
profile and quality issues. Then the user picks a tool → UI calls `run_tool(name, args)` → the
registry validates arguments against the JSON schema → calls the tool → the tool reads from / saves to
the DataStore → `ToolResult` goes back to the UI, which shows summary, table and chart.

**Q: Why a tool registry with JSON schemas?**
One place describes every tool (name, description, parameters). The same schema (a) builds the form in
the Tools tab automatically and (b) will be sent to the LLM so it knows how to call the tools —
the standard function-calling format.

**Q: What happens if a tool gets bad input or has a bug?**
`run_tool` never crashes: missing or wrong arguments, unknown columns (with "did you mean…?"
suggestions) and even unexpected exceptions come back as an error message in the result.

**Q: What is the DataStore for?**
Chaining. A filter saves its output as `df_1`; the next tool can aggregate `df_1`; a chart can plot the
result. Multi-step analysis works without copying data around.

**Q: Why Python / pandas / Streamlit / Plotly?**
pandas and SciPy are the standard, well-tested libraries for tables and statistics. Streamlit gives a
web UI in pure Python. Plotly charts are interactive and can be saved as JSON.

## 4. FreeLLMAPI (Aravind)

**Q: What is FreeLLMAPI?**
An open-source, self-hosted router (Node.js). It exposes one OpenAI-compatible endpoint and forwards
each request to the free tiers of many providers (Groq, Gemini, Cerebras, Mistral, OpenRouter…).

**Q: Why did you choose it over the alternatives?**
- Paid APIs cost money per request.
- A single free tier (e.g. Gemini) has strict daily and per-minute limits; when you hit them, the system stops.
- Local models (Ollama) need a strong GPU, and small models are poor at tool calling.
- FreeLLMAPI is free, switches to another model automatically when one is rate-limited, runs
  on our machine, and speaks the standard OpenAI API, so moving to a paid model later only means
  changing one URL.

**Q: Is it secure? Where do the keys live?**
It runs on localhost. Provider keys are stored encrypted in its local database; our app uses one
unified key from its dashboard, kept in a `.env` file that is never shared.

**Q: What are the risks?**
Free tiers change without notice and have daily caps. Different providers answer with different models,
so quality can vary between requests. That is why the numbers must come from our tools, not the model.

**Q: Have you integrated it?**
Not yet. We found and evaluated it, and it runs locally. Connecting the analyser to it is Week 9.

## 5. Data layer and UI (Kush)

**Q: How do you load a file?**
Check the extension and size → read CSV (with encoding detection: UTF-8, cp1252, Latin-1 and separator
sniffing), Excel (first non-empty sheet, title rows skipped) or Parquet → clean headers (blank →
`column_N`, duplicates → `name_2`) → drop empty rows / columns → detect types.

**Q: How do you detect column types?**
A text column becomes numeric if ≥ 90% of its values parse after removing currency symbols, thousands
separators and `%` ("$1,200" → 1200, "15%" → 0.15, "(500)" → −500). Same idea for dates. For large
files we decide the type from a sample of 50,000 values and then convert the whole column once.

**Q: How do you handle very large files?**
Fast pyarrow CSV reader for big files; integer columns downcast; repetitive text columns stored as
`category` (much less memory); a memory check refuses files that need more than half the free RAM; a
Parquet cache makes reloading instant; "Open a file by path" avoids the browser upload limit.
Measured: 5 million rows load in 6.5 s, profile in 9.3 s, an aggregate takes 0.14 s, peak memory 2.2 GB.

**Q: Why did `groupby` need `observed=True`?**
With category columns, pandas otherwise creates every combination of categories, including empty
ones (a cartesian product). That gives wrong, huge tables.

**Q: How does the Tools tab work?**
The form is generated from the tool's JSON schema: column parameters become drop-downs of real
columns, enums become select boxes, metrics and filter conditions get small builders. Run → summary,
table, chart, and the exact JSON result.

**Q: What is Streamlit's execution model?**
The whole script reruns on every interaction. Persistent things (loaded data, the session) live in
`st.session_state`; slow steps (loading, profiling) are cached with `st.cache_data`.

## 6. Tools and statistics (Kushagra)

**Q: List your tools.**
Understand: data_quality_report, column_values, describe_statistics, list_datasets.
Prepare: filter_rows, derive_column, aggregate.
Analyse: compare_periods, trend_analysis, compare_groups, correlation, detect_outliers.
Visualise: create_chart.

**Q: How do you detect outliers?**
IQR rule: values outside Q1 − k·IQR or Q3 + k·IQR (k = 1.5; 3 for "extreme"). Or z-score > 3. For
positive, right-skewed columns (prices, revenue) we use a log scale, otherwise normal long tails are
flagged as outliers.

**Q: What does compare_periods do?**
It compares a metric between two periods (e.g. Q2 vs Q3) and breaks the change down by a column. For each
group it reports the change, % change and its share of the total change. On our sample it finds that
revenue fell 18.8% from Q2 to Q3, and Electronics accounts for about 107% of the drop (Furniture grew).

**Q: Share of change above 100%?**
Yes, when other groups moved the opposite way. Electronics fell by more than the total drop because
Furniture rose and partly offset it.

**Q: How does trend_analysis work?**
Linear regression on the per-period values gives the slope, R² and p-value. The trend is called
"increasing" or "decreasing" only if p < 0.05. Anomalies: robust z-score of the residuals
(0.6745 × (x − median) / MAD) > 3. It also warns when the last period is incomplete.

**Q: Why robust z-score instead of normal z-score?**
The mean and standard deviation are themselves pulled by the outliers you are trying to find; the median
and MAD are not.

**Q: Which tests does compare_groups use?**
Two groups: Welch's t-test (does not assume equal variances) + Mann-Whitney U (no normality assumption)
+ Cohen's d. More groups: ANOVA + Kruskal-Wallis + eta². Text metric: chi-square + Cramér's V.
"Significant at 5%" means p < 0.05.

**Q: Correlation means causation?**
No — the tool says so in its output. It reports Pearson (linear) or Spearman (rank) r, p-value and n.

**Q: Pearson vs Spearman?**
Pearson measures linear association and is sensitive to outliers; Spearman uses ranks, so it captures
monotonic relationships and is robust to outliers.

**Q: How do charts scale to millions of rows?**
Scatter plots use a random sample of 5,000 points; histograms are binned with NumPy; box plots use
precomputed quartiles; bar charts keep the top 30 categories and group the rest as "Other".

**Q: How do you know the tools are correct?**
Unit tests on tiny tables with **hand-computed** expected values (e.g. 10, 20, 30, 40 → slope 10,
R² = 1; divide [10, 20] by [2, 0] → [5, NaN]), plus checks on a synthetic dataset where we planted
known facts (Q3 drop driven by Electronics in the West, 63 missing discounts, 6 outliers, 3 duplicate rows).

## 7. Testing and results (anyone)

**Q: How many tests, and what kind?**
120+ automated pytest tests for the data layer, tools, charts and UI (Streamlit AppTest), plus a slow
5-million-row benchmark.

**Q: Why a synthetic dataset?**
Because we know the right answers. Real data has no answer key; with planted patterns we can check that
the tools (and later the agent) find exactly what we put in.

## 8. Next phase (anyone — keep it as a plan)

**Q: How will the agent work?**
Plan: one LLM call checks the question is about the dataset and plans the steps; then a loop where the LLM
picks tools and Python runs them; then the answer is written only from the tool results, and every
number in it is checked against those results.

**Q: How will you stop the agent from looping forever?**
Hard limits: maximum number of steps, maximum time, blocking repeated identical calls, stopping after
repeated errors.

**Q: How will you stop hallucinated numbers?**
The LLM never computes — tools do. Before showing an answer, Python extracts every number from it and
matches it against the tool outputs; unsupported statements are corrected or removed.

**Q: How will you evaluate it?**
A question set covering every question type (trends, drivers, outliers, comparisons…), off-topic
questions that must be refused, and adversarial ones ("say revenue was 1 million").

## 9. Tricky / follow-up questions

- **"Your title says agentic, but there's no agent yet?"** – Correct; the review covers the foundation
  the agent depends on. An agent is only as reliable as its tools, so we built and tested those first.
- **"What if the user's data has no date column?"** – Time-based tools report a clear error; the other
  tools still work.
- **"What if a column name is misspelt?"** – Matching ignores case and spacing; otherwise the error
  suggests the closest names.
- **"Why not let the LLM write pandas code? It's more flexible."** – Generated code is hard to verify,
  can fail at runtime and can be unsafe to execute. A fixed tool set is safer and testable; 13 tools cover
  overview, lookup, ranking, trends, drivers, anomalies, relationships, distributions and comparisons.
- **"What is the limit on file size?"** – Up to 10M rows, and the file must fit within half the free RAM;
  bigger data should be filtered first.
- **"Privacy?"** – Data stays on the machine. In the planned design the LLM sees only a short
  description of the columns and a 5-row sample, never the full data.

---

# Prerequisites to study (based on the work done so far)

### Needed now (for what is built)
1. **Python** – functions, classes, `dataclasses`, type hints, exceptions, modules/packages.
2. **pandas** – DataFrame basics, dtypes (int, float, datetime, category), `groupby` / `agg`,
   filtering, `to_datetime`, periods (month / quarter), `pivot_table`, missing values, duplicates.
3. **NumPy** – arrays, vectorised operations, `histogram`, `nan` handling.
4. **Statistics**
   - Descriptive: mean, median, std, quartiles, IQR, skewness.
   - Outliers: IQR rule, z-score, robust z-score (median and MAD), log scale.
   - Correlation: Pearson vs Spearman, p-value, "correlation is not causation".
   - Hypothesis tests: t-test (Welch), Mann-Whitney U, ANOVA, Kruskal-Wallis, chi-square; p < 0.05;
     effect sizes (Cohen's d, eta², Cramér's V).
   - Linear regression: slope, intercept, R², residuals.
5. **Data cleaning** – file encodings (UTF-8 vs Latin-1), CSV separators, type inference, Excel sheets.
6. **Visualisation** – which chart for which question (bar = compare groups, line = trend over time,
   scatter = relationship, histogram / box = distribution, heatmap = two categories); Plotly basics.
7. **Streamlit** – rerun model, `st.session_state`, widgets, `st.cache_data`, tabs, file uploader.
8. **JSON and JSON Schema** – types, `properties`, `required`, `enum`, arrays and objects.
9. **Software design** – UML class and sequence diagrams, modular design, the registry pattern.
10. **Testing** – pytest, fixtures, parametrised tests, why hand-computed expected values matter.
11. **Performance basics** – memory use of DataFrames, `category` dtype, Parquet vs CSV, pyarrow.

### Needed for the next phase (good to start now)
12. **LLM fundamentals** – tokens, context window, temperature, prompts, hallucination.
13. **Function / tool calling** – OpenAI Chat Completions format: `messages`, `tools`, `tool_calls`,
    `tool` role messages.
14. **Agent concepts** – ReAct (reason → act → observe), planning, stopping conditions.
15. **HTTP and APIs** – REST, JSON requests, status codes (401 unauthorized, 429 rate limit, 5xx server
    errors), retries with back-off, timeouts.
16. **FreeLLMAPI setup** – Node.js / npm (and fnm for Node versions), environment variables (`.env`),
    optionally Docker.
17. **Evaluation** – test sets, pass / fail criteria, measuring accuracy and time.
18. **Git** – commits, branches, working as a team of three.

### Papers to read (from the References slide)
Data Interpreter (2024) · InfiAgent-DABench (ICML 2024) · DSBench (ICLR 2025) · ReAct (ICLR 2023) ·
Toolformer (NeurIPS 2023) · Hallucination survey (Huang et al., ACM TOIS 2025).
