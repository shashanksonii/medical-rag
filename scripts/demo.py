"""End-to-end demonstration of the whole system (Milestone 11).

    python -m scripts.demo                    # Ollama + sentence-transformers (normal)
    python -m scripts.demo --offline          # no model needed (stand-in answer writer)

Steps: store synthetic longitudinal reports -> show validation results -> describe trends
-> answer the same question with configurations A, B and C in English, Hindi and Hinglish.
"""

from __future__ import annotations

import argparse
import sys

from app.core.config import Settings
from app.database import InMemoryRepository
from app.generation.rag import RAGService
from app.longitudinal import analyse_patient
from app.synthetic.histories import seed_repository
from scripts.ask import show

QUESTIONS = [
    ("P101", "Is my haemoglobin within range now, and what does low haemoglobin generally mean?"),
    ("P102", "मेरा HbA1c समय के साथ कैसे बदला है?"),
    ("P103", "Mera TSH time ke saath kaise badla hai?"),
    ("P103", "What was my vitamin D level in 2019?"),
]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args(argv)
    overrides = {"database_url": "memory"}
    if args.offline:
        overrides |= {
            "llm_backend": "extractive",
            "embedding_backend": "hashing",
            "vector_index_backend": "numpy",
        }
    settings = Settings(**overrides)

    print("1. Storing synthetic reports (ingestion -> extraction -> validation -> storage)")
    repo = InMemoryRepository()
    reports = seed_repository(repo)
    for patient in repo.list_patients():
        docs = repo.list_documents(patient.patient_id)
        counts: dict[str, int] = {}
        for d in docs:
            for k, v in d.status_counts.items():
                counts[k] = counts.get(k, 0) + v
        print(f"   {patient.patient_id}: {len(docs)} reports, observations {counts}")
    print(f"   total reports: {reports}")

    print("\n2. Descriptive trends (valid, dated observations only)")
    for pid in ("P101", "P102", "P103", "P104"):
        for trend in analyse_patient(pid, repo.list_observations(pid)).trends:
            print(
                f"   {pid} {trend.test_name:<18} {trend.direction.value:<18} "
                f"{trend.range_pattern.value}"
            )

    print("\n3. Questions answered by configurations A (general), B (patient), C (dual)")
    service = RAGService.from_settings(settings, repo=repo)
    if args.offline:
        print("   (offline stand-in: answers restate evidence; run without --offline for the LLM)")
    for pid, question in QUESTIONS:
        print(f"\n--- {pid}: {question}")
        for config in ("general", "patient", "dual"):
            show(service.answer(question, pid, config))
    return 0


if __name__ == "__main__":
    sys.exit(main())
