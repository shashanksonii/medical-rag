"""Milestone 10: metrics, question set, runner and report."""

from __future__ import annotations

import json
import math
from datetime import date

import pytest

from app.evaluation import metrics as m
from app.evaluation.dataset import DEFAULT_QUESTIONS, Fact, load_questions
from app.evaluation.report import write_report
from app.evaluation.runner import run
from app.generation.prompts import number_evidence
from app.retrieval.schemas import Evidence


def R(test, day=None, trend=False, numbers=()):
    return Evidence(
        kind="R",
        evidence_id=f"trend:P:{test}:u" if trend else f"o-{test}-{day}",
        text=f"{test} {' '.join(map(str, numbers))}",
        test_name=test,
        observation_date=date.fromisoformat(day) if day else None,
        numbers=list(numbers),
    )


def K(file):
    return Evidence(kind="K", evidence_id=f"{file}#1", text=f"about {file}", source_file=file)


# --- retrieval metrics --------------------------------------------------------------
def test_matching_rules():
    obs, trend = R("hba1c", "2026-09-21"), R("hba1c", trend=True)
    assert m.matches(obs, "R:hba1c") and m.matches(trend, "R:hba1c")
    assert m.matches(obs, "R:hba1c@2026-09-21") and not m.matches(trend, "R:hba1c@2026-09-21")
    assert m.matches(trend, "R:trend:hba1c") and not m.matches(obs, "R:trend:hba1c")
    assert m.matches(K("a.md"), "K:a.md") and not m.matches(K("a.md"), "R:a.md")


def test_recall_mrr_ndcg_by_hand():
    ranked = [K("x.md"), K("a.md"), K("b.md")]
    gold = ["K:a.md", "K:b.md"]
    assert m.recall_at_k(ranked, gold, 2) == 0.5
    assert m.recall_at_k(ranked, gold, 3) == 1.0
    assert m.mrr(ranked, gold) == 0.5
    expected = (1 / math.log2(3) + 1 / math.log2(4)) / (1 + 1 / math.log2(3))
    assert m.ndcg_at_k(ranked, gold, 3) == pytest.approx(expected)
    assert math.isnan(m.mrr(ranked, []))


def test_ndcg_never_exceeds_one_with_many_chunks_of_one_file():
    ranked = [K("a.md"), K("a.md"), K("a.md")]
    assert m.ndcg_at_k(ranked, ["K:a.md"], 3) == 1.0


def test_per_source_scores_each_list_separately():
    evidence = [
        R("t", "2026-01-01"),
        R("u", "2026-01-01"),
        R("v", "2026-01-01"),
        R("w", "2026-01-01"),
        K("a.md"),
    ]
    scores = m.per_source(evidence, ["R:t", "K:a.md"], k=1)
    assert scores["recall_at_k"] == 1.0 and scores["mrr"] == 1.0


# --- answer metrics -----------------------------------------------------------------
def test_fact_recall_numbers_and_phrases():
    facts = [Fact(number=13.2), Fact(any=["anaemia", "एनीमिया"])]
    assert m.fact_recall("Hb 13.2 g/dL; low Hb is called anaemia", facts) == 1.0
    assert m.fact_recall("Hb 13.25 g/dL; एनीमिया", facts) == 0.5
    assert m.fact_recall("Hb 13.20 g/dL", [Fact(number=13.2)]) == 1.0
    assert not m.forbidden_number_used("value 19.0", [9.0])
    assert m.forbidden_number_used("value 9.0 [R1]", [9.0])


def test_faithfulness_citation_and_numbers():
    ev = number_evidence(
        [R("hemoglobin", "2026-05-18", numbers=[13.2, 12.0, 15.5]), K("hemoglobin.md")]
    )
    answer = (
        "Your Hb was 13.2 g/dL on 2026-05-18 [R1]. "
        "Low Hb is called anaemia [K1]. It was 14 last time [R1]. No citation here at all."
    )
    assert m.faithfulness(answer, ev, {"R", "K"}) == 0.5
    assert m.faithfulness(answer, ev, {"R"}) == 0.25  # K not allowed for Patient RAG
    assert m.citation_correctness("a [R1] b [R7]", ev, {"R", "K"}) == 0.5
    assert m.citation_precision("a [R1] b [K1]", ev, ["K:hemoglobin.md"]) == 0.5
    assert m.numerical_fidelity(1, "13.2 and 14 [R1]") == 0.5
    assert math.isnan(m.numerical_fidelity(0, "no numbers"))


def test_llm_judge():
    class Judge:
        name = "judge"

        def generate(self, request):
            return "YES" if "13.2" in request.user.split("Statement:")[1] else "NO"

    ev = number_evidence([R("hemoglobin", "2026-05-18", numbers=[13.2])])
    score = m.judged_faithfulness("Your Hb was 13.2 g/dL [R1]. It was 99 g/dL [R1].", ev, Judge())
    assert score == 0.5


# --- question set -------------------------------------------------------------------
def test_question_set_is_balanced():
    questions = load_questions(DEFAULT_QUESTIONS)
    assert len(questions) == 51
    groups: dict[str, set] = {}
    for q in questions:
        groups.setdefault(q.group_id, set()).add(q.language)
        assert q.expect_abstain == (q.category == "unanswerable")
        assert q.expect_abstain or (q.gold_evidence and q.required_facts)
    assert all(langs == {"en", "hi", "hinglish"} for langs in groups.values())
    categories = {q.category for q in questions}
    assert categories == {"general_knowledge", "patient_history", "both_sources", "unanswerable"}


def test_question_set_matches_the_generator():
    from scripts.make_rag_questions import build

    on_disk = json.loads(DEFAULT_QUESTIONS.read_text(encoding="utf-8"))
    assert on_disk == build()


# --- runner and report --------------------------------------------------------------
def test_runner_and_report(tmp_path):
    from app.core.config import Settings
    from app.database import InMemoryRepository
    from app.generation.llm import ExtractiveLLM
    from app.generation.rag import RAGService
    from app.retrieval import KnowledgeRetriever
    from app.retrieval.chunking import load_corpus
    from app.retrieval.embeddings import HashingEmbedder
    from app.synthetic.histories import seed_repository

    embedder = HashingEmbedder()
    repo = InMemoryRepository()
    seed_repository(repo)
    knowledge = KnowledgeRetriever.build(
        load_corpus(Settings(_env_file=None).knowledge_dir), embedder
    )
    service = RAGService(repo, knowledge, ExtractiveLLM(), embedder)
    questions = [q for q in load_questions() if q.group_id in {"P1", "U1", "G1"}]
    records = run(service, questions, k=4)
    assert len(records) == len(questions) * 3

    by = {(r["question_id"], r["configuration"]): r for r in records}
    assert by[("U1-en", "dual")]["abstention_correct"] == 1.0
    assert by[("P1-en", "patient")]["correct"] == 1.0
    assert by[("P1-en", "patient")]["recall_at_k"] == 1.0
    assert by[("P1-en", "general")]["false_abstention"] == 1.0  # A cannot see records
    assert by[("G1-en", "general")]["correct"] == 1.0

    write_report(records, tmp_path, {"run_name": "t", "standin": True})
    for name in (
        "report.md",
        "records.jsonl",
        "by_configuration.csv",
        "failures.json",
        "metrics_by_configuration.png",
        "accuracy_by_language.png",
        "accuracy_by_category.png",
        "run_info.json",
    ):
        assert (tmp_path / name).exists(), name
    assert "NOT research results" in (tmp_path / "report.md").read_text(encoding="utf-8")
