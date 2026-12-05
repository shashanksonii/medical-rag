"""Milestone 11: the whole system in one flow.

report files -> ingestion (OCR) -> extraction + validation -> storage -> trends ->
retrieval -> answers from configurations A, B and C in three languages -> evaluation.

Runs on the in-memory store and, when SQLAlchemy is installed, on SQLite as well.
"""

from __future__ import annotations

import pytest

from app.database import InMemoryRepository
from app.generation.llm import ExtractiveLLM
from app.generation.rag import RAGService
from app.longitudinal import Direction, RangePattern, analyse_patient
from app.pipeline import process_report
from app.retrieval import KnowledgeRetriever
from app.retrieval.chunking import load_corpus
from app.retrieval.embeddings import HashingEmbedder
from tests import factories as f

VISITS = [
    ("10/01/2025", "10.8 L"),
    ("14/06/2025", "11.4 L"),
    ("20/11/2025", "12.6"),
    ("18/05/2026", "13.2"),
]


def report_lines(day: str, hb: str) -> list[str]:
    return [
        "CITY DIAGNOSTICS - SYNTHETIC LABORATORY REPORT",
        "Patient ID: P900",
        f"Collection Date: {day}",
        "Test  Result  Unit  Reference Range",
        f"Haemoglobin  {hb}  g/dL  12.0 - 15.5",
        "Serum Ferritin  20  ng/mL  15 - 150",
    ]


def make_repo(kind: str, tmp_path):
    if kind == "memory":
        return InMemoryRepository()
    pytest.importorskip("sqlalchemy")
    from app.database.sql import SqlAlchemyRepository

    repo = SqlAlchemyRepository.from_url(f"sqlite:///{tmp_path / 'it.db'}")
    repo.create_all()
    return repo


@pytest.mark.parametrize("kind", ["memory", "sqlite"])
def test_full_system(kind, tmp_path, settings):
    repo = make_repo(kind, tmp_path)
    repo.add_patient("P900", "Integration test patient")

    # 1-3. Upload four image reports (OCR is faked so the text is known exactly).
    for i, (day, hb) in enumerate(VISITS):
        image = f.png_bytes(f.render_report_image(header=[f"SYNTHETIC VISIT {i}"]))
        processed = process_report(
            image,
            f"visit{i}.png",
            "P900",
            repo,
            settings=settings,
            ocr=f.FakeOCR(report_lines(day, hb), confidence=93.0),
        )
        assert processed.document.status_counts == {"valid": 2, "needs_review": 0, "invalid": 0}

    # 4. Trends.
    trends = analyse_patient("P900", repo.list_observations("P900"))
    hb = next(t for t in trends.trends if t.test_name == "hemoglobin")
    assert hb.direction is Direction.INCREASING and hb.n_points == 4
    assert hb.range_pattern is RangePattern.WITHIN_RANGE
    ferritin = next(t for t in trends.trends if t.test_name == "ferritin")
    assert ferritin.direction is Direction.STABLE

    # 5-6. Retrieval + answers.
    embedder = HashingEmbedder()
    knowledge = KnowledgeRetriever.build(load_corpus(settings.knowledge_dir), embedder)
    rag = RAGService(repo, knowledge, ExtractiveLLM(), embedder)

    patient = rag.answer("How has my haemoglobin changed over time?", "P900", "patient")
    assert not patient.abstained
    assert "10.8" in patient.answer and "13.2" in patient.answer
    assert all(c.kind == "R" for c in patient.citations)

    general = rag.answer("What does haemoglobin do in the body?", "P900", "general")
    assert "oxygen" in general.answer and all(c.kind == "K" for c in general.citations)

    dual = rag.answer("मेरा हीमोग्लोबिन कैसे बदला है?", "P900", "dual")
    assert dual.language == "hi" and {c.kind for c in dual.citations} == {"R", "K"}
    assert dual.answer.startswith("आपकी रिपोर्टों से:")

    unanswerable = rag.answer("2019 mein mera vitamin D kitna tha?", "P900", "dual")
    assert unanswerable.abstained and unanswerable.language == "hinglish"

    # Provenance: every R citation leads back to a stored report line.
    first_r = next(e for e in patient.evidence if e.kind == "R" and e.document_id)
    stored = repo.list_observations("P900", document_id=first_r.document_id)
    assert any(o.source_line_number == first_r.source_line_number for o in stored)
