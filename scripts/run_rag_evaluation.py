"""Run the RAG research evaluation: configurations A, B and C on the fixed question set.

Real run (the results to report) - needs Ollama running with the model pulled:

    ollama pull llama3.1:8b
    python -m scripts.run_rag_evaluation --backend ollama --embedder sentence-transformers

Offline pipeline check (no model; answers are evidence restated, NOT results):

    python -m scripts.run_rag_evaluation --backend extractive --embedder hashing

Outputs go to results/rag/<run-name>/: report.md, CSV tables, PNG figures,
records.jsonl (every answer with its scores), failures.json and run_info.json.
The patients are the synthetic histories in app/synthetic/histories.py, stored in a
fresh in-memory repository (or the database given with --database-url).
"""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from app.core.config import Settings
from app.database.repository import get_repository
from app.evaluation.dataset import DEFAULT_QUESTIONS, load_questions
from app.evaluation.report import write_report
from app.evaluation.runner import run
from app.generation.rag import RAGService
from app.synthetic.histories import seed_repository


def git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except Exception:
        return "unknown"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--backend", choices=["ollama", "extractive"], default="ollama")
    parser.add_argument("--model", default=None, help="Ollama model (default from settings)")
    parser.add_argument(
        "--embedder", choices=["sentence-transformers", "hashing"], default="sentence-transformers"
    )
    parser.add_argument(
        "--index",
        choices=["faiss", "numpy"],
        default=None,
        help="default: faiss with sentence-transformers, numpy with hashing",
    )
    parser.add_argument("--questions", type=Path, default=DEFAULT_QUESTIONS)
    parser.add_argument(
        "--configs",
        nargs="+",
        default=["general", "patient", "dual"],
        choices=["general", "patient", "dual"],
    )
    parser.add_argument(
        "--languages", nargs="+", default=["en", "hi", "hinglish"], choices=["en", "hi", "hinglish"]
    )
    parser.add_argument("--k", type=int, default=4, help="top-K for retrieval metrics")
    parser.add_argument(
        "--judge",
        action="store_true",
        help="also score faithfulness with the Ollama model as a judge",
    )
    parser.add_argument("--database-url", default="memory")
    parser.add_argument("--out", type=Path, default=Path("results/rag"))
    parser.add_argument("--run-name", default=None)
    args = parser.parse_args(argv)

    index = args.index or ("faiss" if args.embedder == "sentence-transformers" else "numpy")
    overrides = dict(
        llm_backend=args.backend,
        embedding_backend=args.embedder,
        vector_index_backend=index,
        database_url=args.database_url,
        retrieval_top_k=args.k,
    )
    if args.model:
        overrides["ollama_model"] = args.model
    settings = Settings(**overrides)

    repo = get_repository(settings)
    if hasattr(repo, "create_all"):
        repo.create_all()
    if not repo.list_patients():
        seed_repository(repo)
    service = RAGService.from_settings(settings, repo=repo)

    questions = [q for q in load_questions(args.questions) if q.language in args.languages]
    judge = service.llm if args.judge and args.backend == "ollama" else None
    standin = args.backend == "extractive" or args.embedder == "hashing"
    run_name = args.run_name or (
        f"{'standin' if standin else 'ollama'}-{datetime.now():%Y%m%d-%H%M%S}"
    )
    print(
        f"Evaluating {len(questions)} questions x {len(args.configs)} configurations "
        f"with {service.llm.name} / {settings.embedding_model if not standin else 'stand-ins'}"
    )
    records = run(service, questions, args.configs, k=args.k, judge=judge, progress=True)

    run_info = {
        "run_name": run_name,
        "started_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "llm": service.llm.name,
        "embedder": service.knowledge.embedder.name,
        "vector_index": service.knowledge.index.name,
        "top_k": args.k,
        "questions": len(questions),
        "configurations": args.configs,
        "languages": args.languages,
        "llm_judge": bool(judge),
        "git_commit": git_commit(),
        "python": platform.python_version(),
        "standin": standin,
    }
    out_dir = args.out / run_name
    tables = write_report(records, out_dir, run_info)
    print(f"\nWrote {out_dir}/report.md")
    for row in tables["by_configuration"]:
        print(
            f"  {row['configuration']:>8}: accuracy={row['correct']:.3f} "
            f"faithfulness={row['faithfulness']:.3f} recall@{args.k}={row['recall_at_k']:.3f}"
        )
    if standin:
        print("\nNOTE: stand-in backends were used - these numbers check the pipeline only.")
    (out_dir / "summary.json").write_text(json.dumps(tables, indent=1, default=str), "utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
