"""Evidence items shared by retrieval, generation and evaluation.

Two kinds of evidence, cited differently in answers:

* ``R`` - the patient's own records: one stored observation, or a trend computed from
  several of them. Always carries document/page/line provenance.
* ``K`` - a chunk of the curated medical knowledge base, with its file and section.
"""

from __future__ import annotations

from datetime import date
from typing import Literal

from pydantic import BaseModel, Field


class KnowledgeChunk(BaseModel):
    chunk_id: str  # e.g. "hemoglobin.md#2"
    source_file: str
    title: str
    section: str
    text: str


class Evidence(BaseModel):
    """One citable item. ``citation`` (R1, K2, ...) is assigned when the prompt is built."""

    kind: Literal["R", "K"]
    evidence_id: str  # stable: observation_id, "trend:<patient>:<test>:<unit>" or chunk_id
    text: str  # what the model sees
    score: float = 0.0
    citation: str | None = None
    # Patient provenance (kind R)
    patient_id: str | None = None
    test_name: str | None = None
    observation_date: date | None = None
    document_id: str | None = None
    source_page: int | None = None
    source_line_number: int | None = None
    observation_ids: list[str] = Field(default_factory=list)
    numbers: list[float] = Field(default_factory=list)  # values a correct answer may quote
    # Knowledge provenance (kind K)
    source_file: str | None = None
    section: str | None = None

    def label(self) -> str:
        if self.kind == "K":
            return f"{self.source_file} > {self.section}"
        where = f"{self.document_id}, page {self.source_page}, line {self.source_line_number}"
        return where if self.document_id else f"trend over {len(self.observation_ids)} reports"
