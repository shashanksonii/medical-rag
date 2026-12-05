"""Checking an answer against its evidence (Milestone 9).

* citations: every [R#]/[K#] must refer to an evidence item that was actually given, and
  of a kind the configuration allows (General may not cite R, Patient may not cite K);
* uncited sentences: factual sentences without any citation;
* numbers: every number in the answer must appear in the cited evidence (or in the
  question), which catches invented or mis-copied values;
* abstention: whether the answer is the fixed "not enough evidence" sentence.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from app.generation.language import ABSTAIN, SECTION_HEADERS
from app.retrieval.schemas import Evidence

CITATION = re.compile(r"\[((?:[RK]\d+)(?:\s*[,;]\s*[RK]\d+)*)\]")
_SINGLE = re.compile(r"[RK]\d+")
_NUMBER = re.compile(r"(?<![A-Za-z\d.])\d+(?:[.,]\d+)*(?![A-Za-z\d])")
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?।])\s+|\n+")

ALLOWED_KINDS = {"general": {"K"}, "patient": {"R"}, "dual": {"R", "K"}}
_HEADERS = {h for table in SECTION_HEADERS.values() for h in table.values()}


@dataclass
class Verification:
    cited: list[str] = field(default_factory=list)  # valid citations, in order of first use
    invalid_citations: list[str] = field(default_factory=list)
    disallowed_citations: list[str] = field(default_factory=list)
    uncited_sentences: list[str] = field(default_factory=list)
    unsupported_numbers: list[str] = field(default_factory=list)
    abstained: bool = False
    sentence_count: int = 0

    @property
    def grounded(self) -> bool:
        """At least one valid citation and no invalid or disallowed ones."""
        return bool(self.cited) and not self.invalid_citations and not self.disallowed_citations

    def as_dict(self) -> dict:
        return {
            "cited": self.cited,
            "invalid_citations": self.invalid_citations,
            "disallowed_citations": self.disallowed_citations,
            "uncited_sentences": self.uncited_sentences,
            "unsupported_numbers": self.unsupported_numbers,
            "abstained": self.abstained,
            "grounded": self.grounded,
        }


def is_abstention(answer: str) -> bool:
    flat = " ".join(answer.split())
    return any(phrase in flat for phrase in ABSTAIN.values())


def citations_in(text: str) -> list[str]:
    out: list[str] = []
    for group in CITATION.findall(text):
        for label in _SINGLE.findall(group):
            if label not in out:
                out.append(label)
    return out


def sentences(answer: str) -> list[str]:
    parts = [s.strip() for s in _SENTENCE_SPLIT.split(answer) if s and s.strip()]
    return [p for p in parts if p not in _HEADERS]


def _to_float(token: str) -> float | None:
    token = token.replace(",", "")
    try:
        return float(token)
    except ValueError:
        return None


def numbers_in(text: str) -> list[str]:
    stripped = CITATION.sub(" ", text)
    return _NUMBER.findall(stripped)


def _allowed_numbers(evidence: list[Evidence], question: str) -> set[float]:
    allowed: set[float] = set()
    for item in evidence:
        allowed.update(round(n, 6) for n in item.numbers)
        for token in numbers_in(item.text):
            value = _to_float(token)
            if value is not None:
                allowed.add(round(value, 6))
        if item.observation_date:
            d = item.observation_date
            allowed.update({d.year, d.month, d.day})
    for token in numbers_in(question):
        value = _to_float(token)
        if value is not None:
            allowed.add(round(value, 6))
    return allowed


def verify_answer(
    answer: str, evidence: list[Evidence], configuration: str, question: str = ""
) -> Verification:
    result = Verification(abstained=is_abstention(answer))
    by_label = {e.citation: e for e in evidence if e.citation}
    allowed_kinds = ALLOWED_KINDS[configuration]

    for label in citations_in(answer):
        if label not in by_label:
            result.invalid_citations.append(label)
        elif label[0] not in allowed_kinds:
            result.disallowed_citations.append(label)
        else:
            result.cited.append(label)

    body = sentences(answer)
    result.sentence_count = len(body)
    if not result.abstained:
        for sentence in body:
            if len(sentence) >= 25 and not CITATION.search(sentence):
                result.uncited_sentences.append(sentence)

    cited_evidence = [by_label[c] for c in result.cited]
    allowed = _allowed_numbers(cited_evidence, question)
    for token in numbers_in(answer):
        value = _to_float(token)
        if value is None:
            continue
        if round(value, 6) not in allowed:
            result.unsupported_numbers.append(token)
    return result
