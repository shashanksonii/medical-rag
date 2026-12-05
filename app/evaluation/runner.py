"""Run the question set through configurations A, B and C and score every answer."""

from __future__ import annotations

import logging
import math
import time
from collections.abc import Iterable

from app.evaluation import metrics as m
from app.evaluation.dataset import EvalQuestion
from app.generation.citations import ALLOWED_KINDS
from app.generation.rag import CONFIG_LETTER, RAGService

logger = logging.getLogger(__name__)


def _nan_to_none(value):
    return None if isinstance(value, float) and math.isnan(value) else value


def score(question: EvalQuestion, answer, k: int, judge=None) -> dict:
    config = answer.configuration
    allowed = ALLOWED_KINDS[config]
    evidence = answer.evidence
    reachable = [g for g in question.gold_evidence if g.split(":", 1)[0] in allowed]
    answerable = not question.expect_abstain
    text = answer.answer
    verification = answer.verification or {}

    record = {
        "question_id": question.question_id,
        "group_id": question.group_id,
        "language": question.language,
        "detected_language": answer.language,
        "category": question.category,
        "patient_id": question.patient_id,
        "configuration": config,
        "config_letter": CONFIG_LETTER[config],
        "question": question.question,
        "answer": text,
        "abstained": answer.abstained,
        "abstention_reason": answer.abstention_reason,
        "expect_abstain": question.expect_abstain,
        "n_evidence": len(evidence),
        "evidence_ids": [e.evidence_id for e in evidence],
        "cited": verification.get("cited", []),
        "warnings": answer.warnings,
        "latency_ms": answer.latency_ms,
    }
    # Retrieval quality (answerable questions only).
    nan = {"recall_at_k": math.nan, "mrr": math.nan, "ndcg_at_k": math.nan}
    record.update(m.per_source(evidence, reachable, k) if answerable else nan)
    record["gold_coverage"] = (
        m.recall_at_k(evidence, question.gold_evidence, len(evidence) or 1)
        if answerable
        else math.nan
    )
    # Answer quality.
    if answerable:
        record["fact_recall"] = (
            0.0 if answer.abstained else m.fact_recall(text, question.required_facts)
        )
        record["false_abstention"] = float(answer.abstained)
        record["abstention_correct"] = math.nan
    else:
        record["fact_recall"] = math.nan
        record["false_abstention"] = math.nan
        record["abstention_correct"] = float(answer.abstained)
    record["forbidden_number_used"] = m.forbidden_number_used(text, question.forbidden_numbers)

    if answer.abstained:
        for key in (
            "faithfulness",
            "citation_correctness",
            "citation_precision",
            "numerical_fidelity",
            "judged_faithfulness",
        ):
            record[key] = math.nan
    else:
        record["faithfulness"] = m.faithfulness(text, evidence, allowed)
        record["citation_correctness"] = m.citation_correctness(text, evidence, allowed)
        record["citation_precision"] = m.citation_precision(text, evidence, question.gold_evidence)
        record["numerical_fidelity"] = m.numerical_fidelity(
            len(verification.get("unsupported_numbers", [])), text
        )
        record["judged_faithfulness"] = (
            m.judged_faithfulness(text, evidence, judge) if judge is not None else math.nan
        )
    record["correct"] = float(
        answer.abstained
        if question.expect_abstain
        else (
            not answer.abstained
            and record["fact_recall"] == 1.0
            and not record["forbidden_number_used"]
        )
    )
    return {key: _nan_to_none(value) for key, value in record.items()}


def run(
    service: RAGService,
    questions: Iterable[EvalQuestion],
    configurations: Iterable[str] = ("general", "patient", "dual"),
    *,
    k: int = 4,
    judge=None,
    progress: bool = False,
) -> list[dict]:
    questions = list(questions)
    configurations = list(configurations)
    records = []
    total = len(questions) * len(configurations)
    started = time.perf_counter()
    for i, question in enumerate(questions):
        for config in configurations:
            answer = service.answer(question.question, question.patient_id, config)
            records.append(score(question, answer, k, judge))
            done = len(records)
            if progress and (done % 15 == 0 or done == total):
                print(
                    f"  {done}/{total} answers ({time.perf_counter() - started:.0f}s)", flush=True
                )
        logger.debug("evaluated %s (%d/%d)", question.question_id, i + 1, len(questions))
    return records
