"""Patient-history retrieval (Milestone 7).

Three retrieval methods, used in this order:

1. **Structured lookup** - tests named in the question (any language, see query.py) are
   fetched from the repository by their standard name.
2. **Temporal selection** - years in the question filter by date; "latest", "first",
   "highest", "lowest" and trend words choose which measurements are returned.
3. **Semantic search** - when no test is named, the patient's own observations and trend
   summaries are embedded and ranked by similarity to the question.

Isolation: every repository query is made with the requested ``patient_id`` and every
returned item is checked again; anything from another patient raises an error instead of
being used. Only ``valid`` observations are used (needs-review/invalid never reach answers).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from app.database.repository import Repository
from app.extraction.schemas import Observation, ValidationStatus
from app.longitudinal.schemas import TestTrend
from app.longitudinal.trends import DEFAULT_STABLE_TOLERANCE, analyse_patient
from app.retrieval.embeddings import Embedder
from app.retrieval.query import QueryAnalysis, TimeFocus, refers_to_self
from app.retrieval.schemas import Evidence

_SELF_WORDS = re.compile(
    r"\b(my|me|i|mine|mera|meri|mere|mujhe|mujhko|maine)\b|मेरा|मेरी|मेरे|मुझे|मैं", re.I
)


_OUTSIDE_NOW = re.compile(r"(latest|only) value is outside|both outside")


class PatientIsolationError(RuntimeError):
    """Raised if data of another patient ever reaches the retriever."""


@dataclass
class PatientRetrieval:
    evidence: list[Evidence]
    method: str  # "structured", "semantic", "overview" or "none"
    tests: list[str] = field(default_factory=list)
    note: str | None = None


def _name(test: str | None) -> str:
    return (test or "unrecognised test").replace("_", " ")


def observation_evidence(obs: Observation) -> Evidence:
    if obs.value is not None:
        value = f"{obs.value_operator or ''}{obs.value:g}"
        unit = f" {obs.normalized_unit or obs.unit}" if (obs.normalized_unit or obs.unit) else ""
    else:
        value, unit = obs.value_text or obs.value_raw, ""
    when = obs.observation_date.isoformat() if obs.observation_date else "an unknown date"
    parts = [f"{_name(obs.test_name_normalized)} was {value}{unit} on {when}"]
    if obs.reference_text:
        parts.append(f"printed reference range {obs.reference_text}")
    if obs.abnormal_flag_as_printed:
        word = "high" if obs.abnormal_flag_as_printed == "H" else "low"
        parts.append(f"marked {obs.abnormal_flag_as_printed} ({word}) by the laboratory")
    numbers = [n for n in (obs.value, obs.reference_low, obs.reference_high) if n is not None]
    return Evidence(
        kind="R",
        evidence_id=obs.observation_id,
        text="; ".join(parts) + f'. Source line: "{obs.evidence_snippet}"',
        patient_id=obs.patient_id,
        test_name=obs.test_name_normalized,
        observation_date=obs.observation_date,
        document_id=obs.document_id,
        source_page=obs.source_page,
        source_line_number=obs.source_line_number,
        observation_ids=[obs.observation_id],
        numbers=numbers,
    )


def trend_evidence(patient_id: str, trend: TestTrend) -> Evidence:
    values = "; ".join(
        f"{p.value_operator or ''}{p.value:g} on {p.observation_date.isoformat()}"
        if p.value is not None
        else f"{p.value_text} on {p.observation_date.isoformat()}"
        for p in trend.points
    )
    numbers = [p.value for p in trend.points if p.value is not None]
    if trend.absolute_change is not None:
        numbers.append(round(abs(trend.absolute_change), 6))
    if trend.percent_change is not None:
        numbers.append(abs(trend.percent_change))
    return Evidence(
        kind="R",
        evidence_id=f"trend:{patient_id}:{trend.test_name}:{trend.unit}",
        text=f"Trend of {_name(trend.test_name)} ({trend.unit}): {trend.summary} "
        f"All values: {values}.",
        patient_id=patient_id,
        test_name=trend.test_name,
        observation_date=trend.latest.observation_date if trend.latest else None,
        observation_ids=[p.observation_id for p in trend.points],
        numbers=numbers,
    )


def _check(patient_id: str, items: list[Observation]) -> list[Observation]:
    for obs in items:
        if obs.patient_id != patient_id:
            raise PatientIsolationError("Retrieved an observation of another patient.")
    return items


class PatientRetriever:
    def __init__(
        self,
        repo: Repository,
        embedder: Embedder | None = None,
        *,
        stable_tolerance: float = DEFAULT_STABLE_TOLERANCE,
        semantic_min_score: float = 0.2,
    ) -> None:
        self.repo = repo
        self.embedder = embedder
        self.stable_tolerance = stable_tolerance
        self.semantic_min_score = semantic_min_score

    def retrieve(self, patient_id: str, query: QueryAnalysis, k: int = 6) -> PatientRetrieval:
        if self.repo.get_patient(patient_id) is None:
            return PatientRetrieval([], "none", note="unknown patient")
        start, end = query.date_range
        valid = [ValidationStatus.VALID.value]

        if query.tests:
            available = set(self.repo.list_test_names(patient_id))
            tests = [t for t in query.tests if t in available]
            observations = (
                _check(
                    patient_id,
                    self.repo.list_observations(
                        patient_id, test_names=tests, statuses=valid, start=start, end=end
                    ),
                )
                if tests
                else []
            )
            if not observations:
                reason = "no matching valid records" + (" in that period" if query.years else "")
                return PatientRetrieval([], "structured", tests=query.tests, note=reason)
            return PatientRetrieval(
                self._select(patient_id, observations, query.time_focus)[:k],
                "structured",
                tests=tests,
            )
        return self._semantic(patient_id, query, k, start, end)

    def _select(
        self, patient_id: str, observations: list[Observation], focus: TimeFocus
    ) -> list[Evidence]:
        dated = [o for o in observations if o.observation_date is not None]
        trends = analyse_patient(patient_id, dated, stable_tolerance=self.stable_tolerance).trends
        by_test: dict[str, list[Observation]] = {}
        for obs in dated:
            by_test.setdefault(obs.test_name_normalized or "", []).append(obs)

        chosen: list[Observation] = []
        for items in by_test.values():
            numeric = [o for o in items if o.value is not None and o.value_operator is None]
            if focus is TimeFocus.LATEST:
                chosen.append(items[-1])
            elif focus is TimeFocus.FIRST:
                chosen.append(items[0])
            elif focus is TimeFocus.HIGHEST and numeric:
                chosen.append(max(numeric, key=lambda o: o.value))
            elif focus is TimeFocus.LOWEST and numeric:
                chosen.append(min(numeric, key=lambda o: o.value))
            else:  # trend / any: the most recent few, newest first
                chosen.extend(reversed(items[-3:]))

        evidence = [observation_evidence(o) for o in chosen]
        trend_items = [trend_evidence(patient_id, t) for t in trends]
        # Trend questions lead with the trend; point questions lead with the point.
        if focus in (TimeFocus.TREND, TimeFocus.ANY):
            return trend_items + evidence
        return evidence + trend_items

    def _semantic(self, patient_id, query, k, start, end) -> PatientRetrieval:
        observations = _check(
            patient_id,
            self.repo.list_observations(
                patient_id, statuses=[ValidationStatus.VALID.value], start=start, end=end
            ),
        )
        observations = [o for o in observations if o.observation_date is not None]
        if not observations or self.embedder is None:
            return PatientRetrieval([], "semantic", note="no valid records")
        items = [observation_evidence(o) for o in observations] + [
            trend_evidence(patient_id, t)
            for t in analyse_patient(
                patient_id, observations, stable_tolerance=self.stable_tolerance
            ).trends
        ]
        vectors = self.embedder.embed([e.text for e in items])
        scores = vectors @ self.embedder.embed([query.expanded or query.text])[0]
        ranked = sorted(zip(scores.tolist(), range(len(items)), strict=True), key=lambda p: -p[0])
        hits = []
        for score, i in ranked[:k]:
            if score < self.semantic_min_score:
                break
            hits.append(items[i].model_copy(update={"score": round(score, 4)}))
        if hits:
            return PatientRetrieval(hits, "semantic")
        if refers_to_self(query.text) and not query.asks_personal_value:
            # "How am I doing?" names no test: give an overview of the patient's trends,
            # values outside the printed range first.
            trends = [e for e in items if e.evidence_id.startswith("trend:")]
            trends.sort(key=lambda e: (not _OUTSIDE_NOW.search(e.text), e.test_name or ""))
            return PatientRetrieval(trends[:k], "overview")
        return PatientRetrieval([], "semantic", note="nothing similar")
