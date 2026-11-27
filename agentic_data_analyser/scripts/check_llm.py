"""Check the freellmapi connection and rank models by how reliably they call our tools.

    python scripts/check_llm.py                      # LLM_MODEL, auto:smart, auto + top chat models
    python scripts/check_llm.py --models a,b,c       # specific models

Exit codes: 0 ranking printed · 2 endpoint not reachable · 1 other failure.
"""

from __future__ import annotations

import argparse
import re
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from analyser.config import get_settings  # noqa: E402
from analyser.llm.client import LLMClient, LLMError, LLMUnavailable  # noqa: E402
from analyser.llm.protocol import build_dataset_card, tools_for_openai  # noqa: E402
from analyser.tools import tool_declarations  # noqa: E402
from analyser.tools.registry import TOOLS, _validate  # noqa: E402

PROBES = [
    ("What was the total revenue per quarter?", {"aggregate", "trend_analysis"}),
    ("Why did sales drop in Q3 2025 compared with Q2?", {"compare_periods", "trend_analysis"}),
    ("Which regions exist in the data?", {"column_values"}),
]
NOT_CHAT = re.compile(r"embed|whisper|tts|image|vision-only|moderation|rerank|audio|guard", re.I)
SETUP_DOC = "docs/FREELLMAPI_SETUP.md"


def probe_system(card: str) -> str:
    return (
        "You are a data analyst agent. Answer questions about the dataset below by calling exactly one tool. "
        "Use column names exactly as written.\n\nDATASET\n" + card
    )


def score_model(client: LLMClient, model: str, system: str, tools: list) -> dict:
    points, latencies, routed = 0, [], set()
    details = []
    for question, good_tools in PROBES:
        try:
            resp = client.chat(
                [{"role": "system", "content": system}, {"role": "user", "content": question}],
                tools=tools, model=model, max_tokens=400,
            )
        except LLMError as exc:
            details.append(f"error: {exc}")
            continue
        latencies.append(resp.latency_ms)
        if resp.routed_via:
            routed.add(resp.routed_via)
        if not resp.tool_calls:
            details.append("no tool call")
            continue
        call = resp.tool_calls[0]
        if call.parse_error or call.name not in TOOLS:
            details.append(f"invalid call {call.name}")
            continue
        problems, _, _ = _validate(TOOLS[call.name].parameters, call.arguments)
        if call.name in good_tools and not problems:
            points += 1
            details.append(f"ok {call.name}")
        else:
            details.append(f"{call.name}: {'; '.join(problems) or 'unexpected tool'}")
    return {
        "model": model,
        "score": points,
        "latency_ms": statistics.mean(latencies) if latencies else None,
        "routed_via": ", ".join(sorted(routed)) or "-",
        "details": details,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", help="comma-separated model ids to probe")
    ap.add_argument("--top", type=int, default=8, help="how many models from /v1/models to probe")
    args = ap.parse_args(argv)
    settings = get_settings()
    client = LLMClient(settings.with_overrides(llm_max_retries=0))

    print(f"1. GET {settings.llm_base_url}/models")
    try:
        models = client.list_models()
    except LLMUnavailable:
        print(f"   ✗ not reachable — see {SETUP_DOC} (is freellmapi running on {settings.llm_base_url}?)")
        return 2
    except LLMError as exc:
        print(f"   ✗ {exc}\n   Check LLM_API_KEY in .env (see {SETUP_DOC}).")
        return 2
    print(f"   ✓ {len(models)} models available")

    print("2. Plain chat call")
    try:
        resp = client.chat([{"role": "user", "content": "Reply with the single word: pong"}], max_tokens=10)
        print(f"   ✓ '{(resp.content or '').strip()[:40]}' via {resp.routed_via or resp.model} in {resp.latency_ms:.0f} ms")
    except LLMError as exc:
        print(f"   ✗ {exc}")
        return 1

    print("3. Tool-calling probe (3 questions about the sample dataset, 15 tool schemas)")
    from make_sample_data import build_dataset

    from analyser.session import Session

    session = Session(build_dataset(), "sales_data.xlsx", settings=settings, persist=False)
    system = probe_system(build_dataset_card(session))
    tools = tools_for_openai(tool_declarations())
    if args.models:
        candidates = [m.strip() for m in args.models.split(",") if m.strip()]
    else:
        candidates = [settings.llm_model, "auto:smart", "auto"]
        candidates += [m for m in models if not NOT_CHAT.search(m)][: args.top]
    candidates = list(dict.fromkeys(candidates))

    rows = []
    for model in candidates:
        print(f"   probing {model} …", flush=True)
        rows.append(score_model(client, model, system, tools))
    rows.sort(key=lambda r: (-r["score"], r["latency_ms"] or 1e9))

    print(f"\n{'model':40} {'score':>5} {'avg ms':>8}  routed via")
    for r in rows:
        lat = f"{r['latency_ms']:.0f}" if r["latency_ms"] is not None else "-"
        print(f"{r['model'][:40]:40} {r['score']:>3}/3 {lat:>8}  {r['routed_via']}")
        print(f"{'':40}   {' | '.join(r['details'])}")
    best = rows[0]
    if best["score"] == 0:
        print("\nNo model produced a valid tool call. Add more providers on the freellmapi Keys page.")
        return 1
    print(f"\nRecommended: put this line in .env →  LLM_MODEL={best['model']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
