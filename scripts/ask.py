"""Ask a question from the command line.

    python -m scripts.ask "Mera Hb kaise badla hai?" --patient P101 --config dual
    python -m scripts.ask "What does HbA1c show?" --config general
    python -m scripts.ask "..." --patient P101 --compare   # A, B and C side by side

Uses the configured database; with MEDRAG_DATABASE_URL=memory the synthetic patients
are loaded automatically.
"""

from __future__ import annotations

import argparse
import sys

from app.core.config import get_settings
from app.database.repository import get_repository
from app.generation.rag import CONFIG_LETTER, RAGService
from app.synthetic.histories import seed_repository


def show(answer) -> None:
    letter = CONFIG_LETTER[answer.configuration]
    print(
        f"\n=== {letter}: {answer.configuration} | language: {answer.language} | "
        f"{answer.model} | {answer.latency_ms:.0f} ms ==="
    )
    print(answer.answer)
    for c in answer.citations:
        print(f"  [{c.citation}] {c.source}")
    for w in answer.warnings:
        print(f"  ! {w}")
    print(f"  ({answer.disclaimer})")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("question")
    parser.add_argument("--patient", default=None)
    parser.add_argument("--config", choices=["general", "patient", "dual"], default="dual")
    parser.add_argument("--compare", action="store_true", help="run A, B and C")
    args = parser.parse_args(argv)
    settings = get_settings()
    repo = get_repository(settings)
    if settings.database_url == "memory":
        seed_repository(repo)
    service = RAGService.from_settings(settings, repo=repo)
    configs = ["general", "patient", "dual"] if args.compare else [args.config]
    for config in configs:
        if config != "general" and args.patient is None:
            print(f"(skipping {config}: --patient is required)")
            continue
        show(service.answer(args.question, args.patient, config))
    return 0


if __name__ == "__main__":
    sys.exit(main())
