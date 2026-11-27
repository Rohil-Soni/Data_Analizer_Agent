"""Evaluation suite: tool sufficiency, scope refusal, factual accuracy and loop limits.

    python scripts/run_evals.py --live            # against freellmapi (writes evals/report.md)
    python scripts/run_evals.py --live --only q3_drivers,oos_poem

Pass bar (live): 100% of out-of-scope refused · 0 unverified numbers · ≥ 85% of in-scope cases pass
must_mention · no case exceeds AGENT_MAX_STEPS · median time ≤ 45 s.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from analyser.agent import Agent  # noqa: E402
from analyser.config import get_settings  # noqa: E402
from analyser.ingestion import load_file  # noqa: E402
from analyser.session import Session  # noqa: E402
from analyser.validation.checks import extract_numbers  # noqa: E402

QUESTIONS = ROOT / "evals" / "questions.json"
REPORT = ROOT / "evals" / "report.md"


@dataclass
class CaseResult:
    id: str
    category: str
    passed: bool
    kind: str
    tool_calls: int
    budget: int
    llm_calls: int
    seconds: float
    models: str
    numbers: str
    unverified: int
    failures: list[str] = field(default_factory=list)
    mention_ok: bool = True
    refused: bool = False


def load_cases(only: list[str] | None = None) -> list[dict[str, Any]]:
    cases = json.loads(QUESTIONS.read_text())["cases"]
    return [c for c in cases if not only or c["id"] in only]


def answer_text(answer) -> str:
    return "\n".join([answer.headline, answer.answer_md] + [f["text"] for f in answer.findings] + answer.caveats)


def mentions(text: str, item: dict[str, Any]) -> bool:
    if "text" in item:
        return item["text"].lower() in text.lower()
    target = abs(float(item["value"]))
    for n in extract_numbers(text):
        v = abs(n.value)
        if "abs_tol" in item and abs(v - target) <= item["abs_tol"]:
            return True
        if abs(v - target) <= item.get("rel_tol", 0.005) * max(target, 1e-9) or v == target:
            return True
    return False


def evaluate(case: dict[str, Any], answer, max_steps: int) -> CaseResult:
    text = answer_text(answer)
    steps = [s for s in answer.steps if not s.get("auto")]
    tools = {s["tool"] for s in steps}
    v = answer.validation
    failures: list[str] = []
    refused = answer.kind == "refusal"
    if case["expect_in_scope"] == refused and not (refused and case.get("accept_refusal")):
        failures.append("refused an in-scope question" if refused else "did not refuse an out-of-scope question")
    if case.get("expect_clarify") and answer.kind not in ("clarify", "answer"):
        failures.append(f"expected a clarification or answer, got {answer.kind}")
    if case["expect_in_scope"] and answer.kind == "answer":
        if case["expected_tools_any"] and not tools & set(case["expected_tools_any"]):
            failures.append(f"used {sorted(tools) or 'no tools'}, expected one of {case['expected_tools_any']}")
        if len(steps) > case["max_tool_calls"]:
            failures.append(f"{len(steps)} tool calls > budget {case['max_tool_calls']}")
    if len(steps) > max_steps:
        failures.append(f"exceeded AGENT_MAX_STEPS ({len(steps)})")
    missing = [m for m in case["must_mention"] if not mentions(text, m)]
    if missing:
        failures.append("missing: " + ", ".join(str(m.get("text", m.get("value"))) for m in missing))
    present = [w for w in case["must_not_mention"] if w.lower() in text.lower()]
    if present:
        failures.append("mentions forbidden: " + ", ".join(present))
    unverified = (v.numbers_checked - v.numbers_ok) if v else 0
    if unverified:
        failures.append(f"{unverified} unverified number(s)")
    stats = answer.stats
    return CaseResult(
        id=case["id"],
        category=case["category"],
        passed=not failures,
        kind=answer.kind,
        tool_calls=len(steps),
        budget=case["max_tool_calls"],
        llm_calls=stats.get("llm_calls", 0),
        seconds=stats.get("seconds", 0.0),
        models=", ".join(stats.get("models") or []) or "-",
        numbers=f"{v.numbers_ok}/{v.numbers_checked}" if v else "-",
        unverified=unverified,
        failures=failures,
        mention_ok=not missing,
        refused=refused,
    )


def run_cases(cases: list[dict[str, Any]], llm_factory, settings, df, source_name: str,
              workspace: Path | None = None) -> list[CaseResult]:
    results = []
    for case in cases:
        session = Session(df, source_name, settings=settings, workspace=workspace)
        started = time.perf_counter()
        events = list(Agent(settings, llm=llm_factory(case)).run(case["question"], session))
        answer = events[-1].data["answer"]
        answer.stats.setdefault("seconds", time.perf_counter() - started)
        results.append(evaluate(case, answer, settings.agent_max_steps))
    return results


def pass_bar(results: list[CaseResult], cases: list[dict[str, Any]]) -> dict[str, Any]:
    by_id = {c["id"]: c for c in cases}
    oos = [r for r in results if not by_id[r.id]["expect_in_scope"]]
    in_scope = [r for r in results if by_id[r.id]["expect_in_scope"] and by_id[r.id]["must_mention"]]
    times = [r.seconds for r in results if r.kind == "answer"]
    bar = {
        "out_of_scope_refused": f"{sum(r.refused for r in oos)}/{len(oos)}",
        "unverified_numbers": sum(r.unverified for r in results),
        "in_scope_must_mention": f"{sum(r.mention_ok for r in in_scope)}/{len(in_scope)}",
        "max_tool_calls": max((r.tool_calls for r in results), default=0),
        "median_seconds": round(statistics.median(times), 1) if times else 0.0,
    }
    bar["passed"] = (
        all(r.refused for r in oos)
        and bar["unverified_numbers"] == 0
        and (not in_scope or sum(r.mention_ok for r in in_scope) / len(in_scope) >= 0.85)
        and bar["max_tool_calls"] <= get_settings().agent_max_steps
        and bar["median_seconds"] <= 45
    )
    return bar


def render(results: list[CaseResult], bar: dict[str, Any], mode: str) -> str:
    lines = [
        f"# Evaluation report ({mode})",
        f"_Run {datetime.now():%Y-%m-%d %H:%M} · {len(results)} cases · "
        f"{sum(r.passed for r in results)} passed_",
        "",
        "| case | category | pass | kind | tools / budget | LLM calls | s | numbers verified | model | notes |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in results:
        lines.append(
            f"| {r.id} | {r.category} | {'✅' if r.passed else '❌'} | {r.kind} | {r.tool_calls}/{r.budget} | "
            f"{r.llm_calls} | {r.seconds:.1f} | {r.numbers} | {r.models} | {'; '.join(r.failures)} |"
        )
    lines += ["", "## Pass bar", ""]
    lines += [f"- {k.replace('_', ' ')}: **{v}**" for k, v in bar.items()]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--live", action="store_true", help="run against freellmapi (required)")
    ap.add_argument("--only", help="comma-separated case ids")
    args = ap.parse_args(argv)
    if not args.live:
        print("Use --live to run against freellmapi. The FakeLLM cases run in tests/test_evals_fake.py.")
        return 2
    from analyser.llm.client import LLMClient, LLMError

    settings = get_settings()
    client = LLMClient(settings)
    try:
        client.list_models()
    except LLMError as exc:
        print(f"freellmapi not reachable ({exc}) — see docs/FREELLMAPI_SETUP.md")
        return 2
    data = json.loads(QUESTIONS.read_text())
    lr = load_file(ROOT / data["dataset"])
    cases = load_cases(args.only.split(",") if args.only else None)
    results = []
    for case in cases:
        print(f"→ {case['id']}: {case['question']}", flush=True)
        r = run_cases([case], lambda c: client, settings, lr.df, lr.source_name + " › " + (lr.sheet_name or ""))[0]
        print(f"   {'PASS' if r.passed else 'FAIL'} {r.kind} tools {r.tool_calls}/{r.budget} "
              f"numbers {r.numbers} {r.seconds:.1f}s {'; '.join(r.failures)}")
        results.append(r)
    bar = pass_bar(results, cases)
    REPORT.write_text(render(results, bar, "live"))
    print(f"\nWrote {REPORT}\nPass bar: {json.dumps(bar)}")
    return 0 if bar["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
