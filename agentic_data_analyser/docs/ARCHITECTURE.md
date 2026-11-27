# Architecture

## Why the flow looks like this (feasibility adjustments)

| Naive idea | What we do | Why |
|---|---|---|
| Send the data to the LLM | Send a **dataset card** (schema, per-column stats, quality notes, ≤ 6,000 chars) plus a 5-row sample | A 3k-row file is ~100k tokens and 1M rows is impossible; LLMs doing arithmetic over rows hallucinate. Python sees the full data, the LLM sees summaries — so dataset size never reaches the prompt. |
| LLM verifies the tool output | **Python** validates every number deterministically | LLMs are unreliable arithmetic checkers. |
| Separate scope and planning calls | One **triage** call (scope + intent + plan + output preferences) | Saves a call per question under free-tier rate limits. |
| Loop until done | Hard guards: 8 tool calls, duplicate blocking, no-progress stop, error streak, wall clock, deterministic fallback answer | Free models sometimes loop. |
| LLM writes the answer freely | JSON answer from a **numbered fact sheet** built by Python, citing result ids | Stops hallucinated numbers. |

Typical question: 1 triage + 1–8 tool-loop turns + 1 compose (+ ≤ 1 repair) ≈ 4–6 LLM calls.

```mermaid
flowchart LR
    U[User question] --> T[Triage<br/>1 LLM call, JSON]
    T -- out of scope --> R[Deterministic refusal]
    T -- unclear --> C[Clarifying question]
    T -- plan --> L[Tool loop<br/>LLM picks tools]
    L -- tool call --> P[Python tools<br/>full data] --> L
    L -- finish / guard --> F[Fact sheet<br/>built by Python]
    F --> W[Composer<br/>1 LLM call, JSON]
    W --> V[Validation<br/>numbers · evidence · wording · re-checks]
    V -- problems --> X[1 repair call → strip → fallback]
    V --> A[Answer + charts + tables + steps]
```

## Agent ↔ freellmapi protocol (`analyser/llm/`)

- `openai.OpenAI(base_url=LLM_BASE_URL, max_retries=0)` used only as an HTTP client; calls go through
  `with_raw_response` so the `X-Routed-Via` header (which provider/model answered) is logged.
- Tool loop messages: `system` = executor rules + dataset card + 5-row sample + session datasets;
  `user` = question + triage plan + output preferences; then assistant `tool_calls` / `tool` replies.
- Tool results go back as compact JSON (`result_id`, `tool`, summary, key numbers, ≤ 15 table rows,
  floats at 6 significant figures, `None` dropped). Errors are `{"ok": false, "error", "hint"}`.
- Compaction: when the conversation passes `LLM_CONTEXT_BUDGET_TOKENS` (≈ chars / 4), the oldest tool
  messages (never the last 2) shrink to `{result_id, tool, summary, output_dataset, compacted: true}`.
  Full results stay in the session and on disk; the model can re-fetch them with `get_result`.
- Result ids `r1, r2, …` are session-wide and never reused; the UI and composer refer to results by
  id, so tables and charts are never resent to the LLM.
- Caching: `(tool, canonical args, dataset fingerprint)` → result; the dataset card per dataset.
- Retries: timeouts / 5xx / connection errors retried with 1 s and 3 s backoff; a 429 waits 5 s once;
  unreachable endpoint → `LLMUnavailable` → friendly message. JSON mode falls back to parsing text
  when a provider rejects `response_format`. Text replies containing a fenced JSON tool call are parsed
  strictly.

## Session workspace (`analyser/session.py`)

```
workspace/
  cache/<sha1>.parquet                 loaded files, reused across sessions
  <session_id>/
    session.json                       source, sheet, created_at, settings snapshot
    datasets/df.parquet, df_1.parquet  every derived table
    results/r1.json (+ r1.parquet)     each tool result (1,000 rows) + args + timing (+ full table)
    figures/r4.json                    Plotly JSON
    questions/<n>/trace.jsonl          every event and LLM request/response
    questions/<n>/answer.json          final composed + validated answer
```

Writes are best-effort: a failed write is logged and never breaks a run.

## Loop guards (`analyser/agent/guards.py`)

| Guard | Rule | On trigger |
|---|---|---|
| Step cap | ≤ `AGENT_MAX_STEPS` tool executions | stop, compose from what's verified, caveat |
| Duplicate call | same tool + canonical args already run | not re-run; "already computed as rN" |
| No progress | 2 turns in a row with only failed/duplicate calls | stop |
| Error streak | 3 failed calls in a row | stop |
| Wall clock | > `AGENT_MAX_SECONDS` | stop |
| Empty turn | neither tool calls nor text, twice | stop |
| Composer repair | at most 1 repair call | then strip, then deterministic answer |
| Output length | `max_tokens` loop 800, triage 600, compose 1,500 | — |
| Repetition | repeated sentences / 8-word runs seen ≥ 3 times | dropped |

## Hallucination control (`analyser/validation/`)

1. The LLM never sees enough raw data to invent numbers and is told to use only tool results.
2. `column_values` lets it look up real filter values; unknown columns are rejected with suggestions.
3. The composer gets a numbered **fact sheet** built by Python from the cited result ids.
4. **Number check**: every number in the answer (`1,234.5`, `18.8%`, `−94k`, `$1.2M`, `(1,200)`) must
   match a fact within 0.5%, or equal it after rounding to the written precision; a percentage may
   match the fact × 100. Years, list numbering and numbers from the question are allowed.
5. **Evidence check**: every key finding cites at least one OK result id.
6. **Arithmetic re-checks**: aggregate totals reconcile with the source; per-group changes add up to
   the total change; `pct_of_total` adds up to 100. A failure adds a caveat.
7. **Wording check**: causal words without a driver breakdown get the caveat "association, not cause".
8. **Failure path**: unsupported numbers → 1 repair call → remove offending sentences + caveat → if
   nothing is left, the deterministic answer built from the tool summaries.
