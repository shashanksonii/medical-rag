"""Loading and validating the RAG evaluation question set."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, model_validator

DEFAULT_QUESTIONS = Path("data/evaluation/rag/questions.json")


class Fact(BaseModel):
    number: float | None = None
    any: list[str] | None = None

    @model_validator(mode="after")
    def _one_kind(self) -> Fact:
        if (self.number is None) == (self.any is None):
            raise ValueError("a fact needs exactly one of 'number' or 'any'")
        return self


class EvalQuestion(BaseModel):
    question_id: str
    group_id: str
    language: Literal["en", "hi", "hinglish"]
    category: Literal["general_knowledge", "patient_history", "both_sources", "unanswerable"]
    patient_id: str
    question: str
    expect_abstain: bool
    gold_evidence: list[str] = Field(default_factory=list)
    required_facts: list[Fact] = Field(default_factory=list)
    forbidden_numbers: list[float] = Field(default_factory=list)


def load_questions(path: str | Path = DEFAULT_QUESTIONS) -> list[EvalQuestion]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    questions = [EvalQuestion(**q) for q in data]
    ids = [q.question_id for q in questions]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate question_id in the evaluation set")
    return questions
