# Major Project Review — Likely Examiner Questions & Prerequisites

**Project:** AI Agentic Data Analysis Tool · K.S. Aravind (231B156), Kush Sharma (231B176), Kushagra Pandey (231B180) · Supervisor: Dr. Rahul Pachauri

Scope of this review: everything **up to choosing FreeLLMAPI**: data ingestion, profiling, the 13 analysis/data tools, charts, the Streamlit Data and Tools tabs, the tool registry, tests, and the LLM-gateway survey. LLM integration and the agent itself are **work to be done**.

Short answers are given so all three of you say the same thing. The person most likely to be asked is in brackets.

---

## 1. Project idea and motivation

**Q1. What is an "agentic" system, and how is it different from a chatbot?** *(Aravind)*
A chatbot answers in one step from what it already knows. An agent works towards a goal in several steps. It plans, calls tools, looks at their results, and decides the next step until the goal is met. In our system the LLM will plan and pick tools, and Python tools do the actual work on the data.

**Q2. Why not just give the whole dataset to ChatGPT and ask the question?** *(Aravind)*
There are three reasons:
- **Size:** a 3,000-row file is about 100k tokens, and a million rows will not fit at all.
- **Accuracy:** LLMs make arithmetic mistakes and can invent numbers (hallucinate).
- **Privacy and cost.**

So the LLM only sees a short summary of the dataset (column names, types, statistics, under 6,000 characters), and Python computes every number on the full data.

**Q3. Who is the end user, and what problem does it solve for them?** *(Kush)*
Managers, students, analysts: anyone with a spreadsheet who cannot write pandas/SQL. They ask "Why did sales drop in Q3?" and get numbers, charts and an explanation without writing code.

**Q4. How is your work different from Data Interpreter [1]?** *(Aravind)*
Data Interpreter lets the LLM **write and run its own code**. That is flexible, but the code can be wrong or unsafe, and the results are not verified. We use a **fixed set of tested tools** (no code generation), and we plan to **check every number** in the answer against the tool outputs before showing it. We trade some flexibility for reliability.

**Q5. What gap in the literature are you addressing?** *(Aravind)*
The benchmarks (InfiAgent-DABench, DSBench) show that agents are still unreliable on multi-step analysis, and the hallucination survey shows that LLMs produce unsupported numbers. Our gap: **reliable, verifiable answers** from free LLMs, built from tested tools.

---

## 2. Data layer — ingestion and cleaning *(Kush)*

**Q6. Which file formats do you support, and how do you detect the delimiter and encoding?**
CSV, Excel (.xlsx/.xlsm) and Parquet. Encoding: we try UTF-8, then UTF-8-with-BOM, cp1252 and latin-1. The delimiter is detected with Python's `csv.Sniffer` from `, ; tab |`.

**Q7. How do you handle messy data, e.g. "$1,200", "15%" or blank headers?**
- Blank headers become `column_N`, and duplicate headers become `name_2`.
- Text columns are converted when at least 90% of values parse: currency and thousands separators become numbers, "(1,200)" becomes −1200, "15%" becomes 0.15, and date-like text becomes datetime.
- Completely empty rows and columns are dropped, and the user is told what was changed.

**Q8. How does it handle very large files?**
- CSVs over 20 MB use the **pyarrow** engine.
- Column types are decided from a 50,000-value sample, then the whole column is converted once.
- Integers are downcast, and repetitive text becomes the `category` type.
- A Parquet cache means reloading the same file is fast.
- A memory guard refuses files that would need more than half the free RAM, and files over 10 million rows are refused.

Measured on 5 million rows: **load 6.5 s, profile 9.3 s, aggregate 0.14 s, peak memory 2.2 GB**.

**Q9. Why did you choose Streamlit instead of React/Flask?**
It is pure Python, so the same team writes the UI and the analysis. It has ready widgets (file upload, tables, Plotly charts), and it is fast to build with. It is a local single-user tool, so we don't need a separate backend.

**Q10. How does "Open a file by path" help?**
Browser uploads have a size limit and keep a second copy of the file in memory. Reading from disk avoids both.

---

## 3. Profiling and data quality *(Kushagra)*

**Q11. How do you decide whether a column is numeric, categorical, a date, an ID or text?**
By rules:
- Datetime type → datetime.
- Only 0/1 or yes/no values → boolean.
- An integer column with an ID-like name (id, code, sku) where ≥ 90% of values are unique → identifier.
- Text with ≥ 90% unique values → identifier, or free text if the average length is over 50.
- Otherwise text → categorical, and numbers → numeric.

**Q12. Which data-quality problems do you detect?**
Exact duplicate rows, missing values per column, constant and empty columns, extreme outliers, high cardinality, and labels that differ only by case or spacing ("North" vs "north ").

**Q13. How do you detect outliers? Why a log scale?**
The IQR rule: values outside Q1 − k·IQR to Q3 + k·IQR. The profile uses k = 3 (extreme), and the tool defaults to 1.5; a z-score option is also available. Money-like columns (always positive, long right tail) are judged on a **log scale**. Otherwise normal large orders get flagged: plain 1.5×IQR flagged 340 normal revenue rows. With the log scale, the report flags exactly the 6 planted outliers.

**Q14. Why did you create a synthetic dataset?**
To have **known answers** for testing. It contains planted facts:
- a Q3 revenue drop of −18.8%, mainly from Electronics in the West;
- 63 missing discounts;
- 6 extreme unit values;
- 3 duplicate rows.

If our tools find exactly these, we know they are correct.

---

## 4. Tools and the registry *(Kushagra / Aravind)*

**Q15. List your tools. Why tools instead of letting the LLM write code?** *(Kushagra)*
The tools are `data_quality_report`, `column_values`, `describe_statistics`, `filter_rows`, `derive_column`, `aggregate`, `compare_periods`, `trend_analysis`, `compare_groups`, `correlation`, `detect_outliers`, `create_chart` and `list_datasets`. Fixed tools are **tested, safe (no arbitrary code execution) and predictable**, and their outputs can be verified.

**Q16. How does `compare_periods` answer "why did sales drop?"** *(Kushagra)*
It computes the metric in two periods (e.g. 2025Q2 vs 2025Q3), broken down by columns such as category and region. For each group it gives the change, the % change and its **share of the total change**. On the sample data Electronics accounts for −94,418 (≈107% of the −88,276 drop), and Furniture's +9,435 partly offsets it.

**Q17. What do `trend_analysis` and `compare_groups` do statistically?** *(Kushagra)*
- **Trend:** a linear regression over periods (slope, R², p-value) gives the direction. Anomalous periods are found with a **robust z-score**: 0.6745·(x − median)/MAD on the residuals, where |z| > 3 is anomalous.
- **Groups:** for 2 groups, the Welch t-test and Mann-Whitney U with Cohen's d. For more than 2 groups, one-way ANOVA and Kruskal-Wallis with η². For a categorical metric, chi-square with Cramér's V. It reports "significant at 5%: yes/no".

**Q18. Why both a parametric and a non-parametric test?** *(Kushagra)*
Welch's t-test and ANOVA assume roughly normal data. Mann-Whitney and Kruskal-Wallis don't, so they are robust to skewed data such as revenue. If both agree, the conclusion is stronger.

**Q19. Correlation is not causation. How do you handle that?** *(Kushagra)*
The correlation tool always adds that note. The planned answer checker will flag causal words ("because", "caused") without a driver breakdown and add an "association, not proven cause" caveat.

**Q20. What is the tool registry, and why JSON schemas?** *(Aravind)*
Every tool has a name, a description and a JSON schema of its parameters. LLM APIs accept exactly this format for "function calling", so the LLM can choose a tool and fill in its arguments. Our `run_tool()` validates the arguments against the schema, fixes small mistakes (e.g. a single string where a list is expected), and **never crashes**: errors come back as a readable message the LLM can fix.

**Q21. How do tools chain together?** *(Aravind)*
Every tool that produces a table saves it in the DataStore as `df_1`, `df_2`, … and returns that name. The next tool can use `dataset: "df_1"`, e.g. filter → aggregate → chart.

**Q22. How do you know the tools are correct?** *(Kushagra)*
About 122 automated tests (pytest) use **hand-computed values** on tiny tables, e.g. series 10, 20, 30, 40 → slope 10, R² = 1; 10/0 → NaN. Further tests check the planted facts in the sample data.

**Q23. Why can't charts with millions of points crash the browser?** *(Kushagra)*
- Scatter plots are sampled down to 5,000 points (with a note).
- Histograms are binned with NumPy before plotting.
- Box plots use precomputed quartiles.
- Bar charts keep the top 30 categories plus "Other".

---

## 5. Design / UML *(Aravind)*

**Q24. Explain the class diagram.**
- `Session` is the centre. It **owns** a `DataStore` (all tables), a `DatasetProfile` and the `ToolResult`s.
- `LoadResult` comes from ingestion and creates the Session.
- `ToolRegistry` contains 15 `Tool`s, each pointing to a function that returns a `ToolResult`.
- Diamonds mean composition: the part does not exist without the whole.

**Q25. Explain the sequence diagram.**
The user uploads a file. The UI calls `load_file`, which returns a clean table. The UI then calls the profiler, which returns the profile and issues, and shows the Data tab. The user picks a tool, and the UI calls `Session.run_tool`. The session validates the arguments, calls the tool function, gets a `ToolResult`, saves it as r1 (and df_1), and the UI shows the summary, table and chart.

**Q26. What is saved to disk, and why?**
Every dataset, tool result, chart and (later) LLM message is saved under `workspace/<session_id>/`. This makes the work reproducible and auditable: we can show exactly how an answer was produced.

**Q27. Is it a structural or a behavioural diagram?**
The class diagram is structural (static parts and relationships). The sequence diagram is behavioural (interactions over time).

---

## 6. FreeLLMAPI and the LLM choice *(Aravind)*

**Q28. What is FreeLLMAPI?**
An open-source, **self-hosted** router (Node.js) that runs on our laptop. It exposes **one OpenAI-compatible endpoint** (`/v1/chat/completions`) and forwards each request to the free tiers of many providers (Groq, Google Gemini, Cerebras, Mistral, OpenRouter, …) using our own API keys.

**Q29. Why not just use the Gemini or OpenAI API directly?**
- OpenAI costs money per token.
- A single free tier (Gemini alone) has rate limits and daily caps, so the agent would stop mid-analysis.

FreeLLMAPI pools many free tiers and **automatically falls back** to the next provider when one is rate-limited (HTTP 429) or down.

**Q30. Why not run a local model with Ollama?**
It needs a good GPU. Small local models are weak at **tool calling** (choosing the right function and producing valid JSON arguments), which our agent depends on.

**Q31. Isn't depending on free tiers risky?**
Yes. Free tiers change without notice and have daily caps. That is why we kept the integration **provider-agnostic**: because the API is OpenAI-compatible, switching to a paid model later just means changing the base URL and key. Our design also limits LLM calls per question.

**Q32. Is it secure? Where are the API keys?**
Provider keys are stored encrypted (with an encryption key in FreeLLMAPI's own `.env`) on our machine. The server listens on localhost only, and our project uses one local "unified" key. No data leaves the laptop except the short summary sent to the LLM provider.

**Q33. What is "OpenAI-compatible", and what is function/tool calling?**
OpenAI's Chat Completions request/response format has become a de facto standard. In tool calling we send the tool schemas with the request. The model then replies with `tool_calls` (a tool name and JSON arguments) instead of text, our code runs the tool and sends the result back.

---

## 7. Future work and evaluation

**Q34. What remains, and who does what?**
1. FreeLLMAPI integration and the LLM client (Aravind).
2. Query understanding / triage (Kush).
3. The agent tool loop with limits (Aravind).
4. Answer generation with number verification (Kushagra).
5. The chat interface (Kush).
6. Evaluation and the final report (Kushagra).

**Q35. How will you stop the agent from looping forever?**
With hard guards:
- a maximum of 8 tool calls per question;
- duplicate calls blocked;
- a stop after 2 turns without progress or 3 errors in a row;
- a time limit;
- a fallback answer built from tool results if the LLM fails.

**Q36. How will you stop the LLM from hallucinating numbers?**
The LLM writes the answer only from a numbered **fact sheet** built by Python. Every number in the answer is then extracted and matched against the facts (0.5% tolerance). Unsupported numbers get one repair attempt, then the sentence is removed and a caveat added.

**Q37. How will you evaluate the system?**
About 25 test questions with known answers from the planted facts, covering ranking, trends, drivers, anomalies, relationships, off-topic questions and adversarial prompts. We measure correct mentions (target ≥ 85%), off-topic refusal (100%), unverified numbers (0), tool calls per question (≤ 8) and median time (≤ 45 s).

**Q38. What are the limitations?**
- One table at a time (no joins or SQL databases).
- Results depend on free-tier model quality and availability.
- Statistics show associations, not causes.
- Over 10M rows must be sampled first.

**Q39. What if the user asks something unrelated, like "write a poem"?**
A first "triage" LLM call checks scope. Off-topic questions get a fixed polite refusal with suggested questions about the dataset.

**Q40. What happens if the LLM picks a wrong column or value?**
Column names are matched case-insensitively with "Did you mean …" suggestions. The `column_values` tool lets the agent look up real values before filtering. Errors return as messages the agent can correct.

---

## 8. Quick-fire questions

| Question | Short answer |
|---|---|
| Language / main libraries? | Python 3; pandas, NumPy, SciPy, Plotly, Streamlit, pyarrow; pytest for testing |
| Why pandas and not SQL? | In-memory analysis of uploaded files; rich statistics; no database setup |
| What is IQR? | Q3 − Q1, the spread of the middle 50% of the data |
| What is a p-value? | The probability of results at least this extreme if there were no real effect; < 0.05 → "significant" |
| What is R²? | The share of variance explained by the trend line (0–1) |
| What is MAD? | The median absolute deviation from the median; a robust measure of spread |
| What is Parquet? | A columnar, compressed file format; much faster to read than CSV |
| What is a token? | The unit of text an LLM processes (~4 characters of English) |
| What is temperature? | Randomness of the LLM's output; we plan to use 0 for tool selection (deterministic) |
| What is a rate limit / 429? | The provider refusing more requests per minute/day; HTTP status 429 |
| Why JSON schema? | A standard way to describe tool inputs that LLM APIs understand |
| Why tests with hand-computed values? | To prove correctness independently of the code being tested |

---

## 9. Prerequisites to study (based on the work done so far)

### Must know (everyone)
1. **Python**: functions, classes and dataclasses, type hints, exceptions, modules/packages, virtual environments.
2. **pandas**: DataFrame/Series, `read_csv`/`read_excel`, dtypes, `groupby`/`agg`, filtering with boolean masks, `pivot_table`, missing values (NaN), datetime handling (`to_datetime`, `dt.to_period`), `value_counts`, `duplicated`.
3. **Basic statistics**: mean/median/std, quartiles and IQR, outliers, z-score, correlation (Pearson vs Spearman), linear regression (slope, R²), p-values and the 5% significance level.
4. **Project structure**: what each module does (ingestion → profiling → datastore → tools → registry → session → app), and the class and sequence diagrams on the slides.
5. **LLM basics**: tokens, context window, temperature, hallucination, prompt, and what tool/function calling is.

### By area
| Person | Topics to revise |
|---|---|
| **K.S. Aravind** (research & design, registry, FreeLLMAPI) | UML class and sequence diagrams (composition vs association, multiplicity); the 6 papers on the reference slide; JSON and JSON Schema; OpenAI Chat Completions format and tool calling; REST APIs and HTTP status codes (200, 400, 401, 429, 5xx); FreeLLMAPI (what a router/gateway is, fallback chain, self-hosting, Node.js basics); ReAct (reason–act loop) |
| **Kush Sharma** (frontend & data layer) | Streamlit (widgets, `session_state`, reruns, `st.cache_data`, tabs, file uploader); file formats (CSV encodings, Excel sheets, Parquet / pyarrow); data cleaning and type inference; memory (dtypes, `category`, downcasting, why large CSVs need more RAM); caching with a file hash (SHA-1) |
| **Kushagra Pandey** (tools, statistics & charts) | Hypothesis tests (t-test vs Welch, Mann-Whitney U, ANOVA, Kruskal-Wallis, chi-square) and effect sizes (Cohen's d, η², Cramér's V); robust statistics (median, MAD, robust z-score); linear regression with `scipy.stats.linregress`; outlier methods (IQR, z-score, log scale); Plotly chart types and when to use each; pytest and test design |

### Good to know (for the next phase)
- The agent loop (plan → act → observe → repeat) and stopping conditions.
- Prompt engineering for JSON outputs.
- Token budgeting and compaction of long conversations.
- Retries and backoff for API errors.
- How to evaluate an LLM system (test sets, accuracy, refusal rate, latency).

---

### Before the review
- **Check the Week Plan slide against your weekly reports.** I assumed weeks 1–7 are completed and week 8 (FreeLLMAPI integration) is in progress. Change the wording or status if your reports differ.
- Each person should be able to **demo their own part**: Kush loads a file and shows the Data tab, Kushagra runs a tool and a chart in the Tools tab, and Aravind explains the class diagram and the FreeLLMAPI choice.
- Start the app with:
```bash
cd ~/Code_Repo/Kush_Sir_Major/agentic_data_analyser && .venv/bin/streamlit run app.py
```
