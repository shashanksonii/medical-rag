"""The three RAG configurations behind one interface (Milestones 8-9).

    answer_question(question, patient_id, configuration="general" | "patient" | "dual")

* A - ``general``: medical knowledge only ([K] citations); blind to the patient's records.
* B - ``patient``: the patient's own records only ([R] citations).
* C - ``dual``:    both, kept apart in the answer ([R] then [K]).

Same retrieval components, same prompt rules, same model for all three, so the comparison
in Milestone 10 measures the effect of the evidence source and nothing else.

Safety behaviour:
1. If the configuration's evidence is empty, the fixed abstention is returned without
   calling the model.
2. After generation the answer is verified (citations, numbers). An answer with no valid
   citation, or with citations to evidence that does not exist / is not allowed, is
   withheld and replaced by the abstention. Other problems are returned as warnings.
"""

from __future__ import annotations

import logging
import time
from functools import lru_cache
from typing import Literal

from pydantic import BaseModel, Field

from app.core.config import Settings, get_settings
from app.database.repository import Repository, get_repository
from app.generation.citations import Verification, is_abstention, verify_answer
from app.generation.language import ABSTAIN, ABSTAIN_REASONS, DISCLAIMER, text
from app.generation.llm import LLM, GenerationRequest, get_llm
from app.generation.prompts import build_system_prompt, build_user_prompt, number_evidence
from app.retrieval.embeddings import Embedder, get_embedder
from app.retrieval.knowledge import KnowledgeRetriever
from app.retrieval.patient import PatientRetriever
from app.retrieval.query import analyse_query
from app.retrieval.schemas import Evidence

logger = logging.getLogger(__name__)

Configuration = Literal["general", "patient", "dual"]
CONFIGURATIONS: tuple[str, ...] = ("general", "patient", "dual")
CONFIG_LETTER = {"general": "A", "patient": "B", "dual": "C"}


class CitationOut(BaseModel):
    citation: str
    kind: Literal["R", "K"]
    source: str
    evidence_id: str
    text: str


class RAGAnswer(BaseModel):
    question: str
    patient_id: str | None
    configuration: Configuration
    language: str
    answer: str
    abstained: bool
    abstention_reason: str | None = None
    citations: list[CitationOut] = Field(default_factory=list)
    evidence: list[Evidence] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    verification: dict = Field(default_factory=dict)
    raw_answer: str | None = None
    retrieval: dict = Field(default_factory=dict)
    model: str
    latency_ms: float
    disclaimer: str


class RAGService:
    def __init__(
        self,
        repo: Repository,
        knowledge: KnowledgeRetriever,
        llm: LLM,
        embedder: Embedder | None = None,
        *,
        top_k: int = 4,
        stable_tolerance: float = 0.05,
    ) -> None:
        self.repo = repo
        self.knowledge = knowledge
        self.llm = llm
        self.patients = PatientRetriever(repo, embedder, stable_tolerance=stable_tolerance)
        self.top_k = top_k

    @classmethod
    def from_settings(cls, settings: Settings, repo: Repository | None = None) -> RAGService:
        embedder = get_embedder(settings)
        return cls(
            repo or get_repository(settings),
            KnowledgeRetriever.from_settings(settings),
            get_llm(settings),
            embedder,
            top_k=settings.retrieval_top_k,
            stable_tolerance=settings.trend_stable_tolerance,
        )

    # --- retrieval ------------------------------------------------------------------
    def retrieve(
        self, question: str, patient_id: str | None, configuration: str
    ) -> tuple[list[Evidence], dict, str]:
        query = analyse_query(question)
        info: dict = {
            "language": query.language,
            "tests": query.tests,
            "time_focus": query.time_focus.value,
            "years": query.years,
        }
        records: list[Evidence] = []
        knowledge: list[Evidence] = []
        if configuration in ("patient", "dual"):
            if patient_id is None:
                raise ValueError("patient_id is required for the patient and dual configurations")
            found = self.patients.retrieve(patient_id, query, k=self.top_k + 2)
            records = found.evidence
            info["patient_method"] = found.method
            info["patient_note"] = found.note
        if configuration in ("general", "dual"):
            knowledge = self.knowledge.search(query.expanded or question, self.top_k)
        info["n_records"], info["n_knowledge"] = len(records), len(knowledge)
        # Purely personal questions ("What was my vitamin D in 2019?") need records; mixed
        # ones ("... and what does it mean?") can still get the general part answered.
        info["asks_personal_value"] = query.asks_personal_value and not query.asks_general_meaning
        return records + knowledge, info, query.language

    # --- answering ------------------------------------------------------------------
    def answer(
        self, question: str, patient_id: str | None, configuration: str = "dual"
    ) -> RAGAnswer:
        if configuration not in CONFIGURATIONS:
            raise ValueError(f"configuration must be one of {', '.join(CONFIGURATIONS)}")
        question = question.strip()
        if not question:
            raise ValueError("question must not be empty")
        started = time.perf_counter()
        evidence, info, language = self.retrieve(question, patient_id, configuration)
        evidence = number_evidence(evidence)

        def done(
            answer: str,
            *,
            abstained: bool,
            reason: str | None,
            verification: Verification | None = None,
            raw: str | None = None,
            warnings: list[str] | None = None,
        ):
            cited = set(verification.cited) if verification else set()
            result = RAGAnswer(
                question=question,
                patient_id=patient_id,
                configuration=configuration,  # type: ignore[arg-type]
                language=language,
                answer=answer,
                abstained=abstained,
                abstention_reason=reason,
                citations=[
                    CitationOut(
                        citation=e.citation,
                        kind=e.kind,
                        source=e.label(),
                        evidence_id=e.evidence_id,
                        text=e.text,
                    )
                    for e in evidence
                    if e.citation in cited
                ],
                evidence=evidence,
                warnings=warnings or [],
                verification=verification.as_dict() if verification else {},
                raw_answer=raw,
                retrieval=info,
                model=self.llm.name,
                latency_ms=round((time.perf_counter() - started) * 1000, 1),
                disclaimer=text(DISCLAIMER, language),
            )
            logger.info(
                "RAG answer config=%s lang=%s evidence=%d abstained=%s reason=%s",
                configuration,
                language,
                len(evidence),
                abstained,
                reason,
            )
            return result

        reason = self._missing_evidence(evidence, configuration, info["asks_personal_value"])
        if reason:
            message = f"{text(ABSTAIN, language)} {text(ABSTAIN_REASONS[reason], language)}"
            return done(message, abstained=True, reason=reason)

        request = GenerationRequest(
            system=build_system_prompt(configuration, language),
            user=build_user_prompt(question, evidence),
            evidence=evidence,
            language=language,
            configuration=configuration,
        )
        raw = self.llm.generate(request)
        verification = verify_answer(raw, evidence, configuration, question)
        if verification.abstained:
            return done(
                text(ABSTAIN, language),
                abstained=True,
                reason="model_abstained",
                verification=verification,
                raw=raw,
            )
        if not verification.grounded:
            message = (
                f"{text(ABSTAIN, language)} {text(ABSTAIN_REASONS['unsupported_answer'], language)}"
            )
            return done(
                message,
                abstained=True,
                reason="unsupported_answer",
                verification=verification,
                raw=raw,
            )

        warnings = []
        if configuration == "dual" and info.get("n_records") == 0 and patient_id is not None:
            warnings.append("no matching patient records; answer uses general knowledge only")
        if verification.uncited_sentences:
            warnings.append(f"{len(verification.uncited_sentences)} sentence(s) without a citation")
        if verification.unsupported_numbers:
            warnings.append(
                "numbers not found in the cited evidence: "
                + ", ".join(verification.unsupported_numbers)
            )
        return done(
            raw, abstained=False, reason=None, verification=verification, raw=raw, warnings=warnings
        )

    @staticmethod
    def _missing_evidence(
        evidence: list[Evidence], configuration: str, asks_personal_value: bool = False
    ) -> str | None:
        has_r = any(e.kind == "R" for e in evidence)
        has_k = any(e.kind == "K" for e in evidence)
        # "What was MY value ...?" needs the patient's records; general text cannot answer it.
        if asks_personal_value and not has_r:
            return "needs_patient_records" if configuration == "general" else "no_patient_records"
        if configuration == "patient" and not has_r:
            return "no_patient_records"
        if configuration == "general" and not has_k:
            return "no_knowledge"
        if configuration == "dual" and not (has_r or has_k):
            return "no_evidence"
        return None


@lru_cache(maxsize=1)
def _default_service() -> RAGService:
    return RAGService.from_settings(get_settings())


def answer_question(
    question: str,
    patient_id: str | None,
    configuration: Configuration = "dual",
    *,
    service: RAGService | None = None,
) -> RAGAnswer:
    """The project's single question-answering interface for configurations A, B and C."""
    return (service or _default_service()).answer(question, patient_id, configuration)


__all__ = ["CONFIGURATIONS", "RAGAnswer", "RAGService", "answer_question", "is_abstention"]
