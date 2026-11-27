"""Run 3 showcase questions headless against freellmapi and print the answers.

    python scripts/demo.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from analyser.agent import Agent  # noqa: E402
from analyser.config import SAMPLE_DATASET, get_settings  # noqa: E402
from analyser.ingestion import load_file  # noqa: E402
from analyser.session import Session  # noqa: E402
from analyser.ui.events import done_label, event_line  # noqa: E402

QUESTIONS = [
    "Why did sales drop in Q3?",
    "How did revenue change over 2025?",
    "Find anything unusual in this data",
]


def main() -> int:
    settings = get_settings()
    session = Session.from_load_result(load_file(SAMPLE_DATASET), settings=settings)
    agent = Agent(settings)
    print(f"Dataset: {session.source_name} ({len(session.df):,} rows) · workspace {session.dir}\n")
    for q in QUESTIONS:
        print("=" * 100 + f"\nQ: {q}\n")
        answer = None
        for ev in agent.run(q, session):
            if ev.kind == "final":
                answer = ev.data["answer"]
            else:
                line = event_line(ev)
                if line:
                    print("   " + line.replace("\n", "\n   "))
        if answer is None:
            continue
        print(f"\n{answer.headline}\n")
        if answer.answer_md:
            print(answer.answer_md + "\n")
        for f in answer.findings:
            print(f" • {f['text']}  [{', '.join(f['evidence'])}]")
        for c in answer.caveats:
            print(f" ⚠ {c}")
        if answer.validation:
            v = answer.validation
            print(f"\n ✓ {v.numbers_ok}/{v.numbers_checked} numbers verified")
        if answer.kind == "answer":
            print(" " + done_label(answer.stats))
        if answer.kind == "error":
            return 2
        print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
