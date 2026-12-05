"""Metrics for retrieval and answers (Milestone 10).

Retrieval (answerable questions; each source's ranked list is scored separately and the
results combined - see ``per_source``; only gold keys the configuration can reach count):
    Recall@K - share of gold evidence keys found in the top K items
    MRR      - 1 / rank of the first relevant item (0 if none)
    nDCG@K   - rank-discounted gain with binary relevance:
               DCG = sum(rel_i / log2(i + 1)), normalised by the ideal ordering

Answers:
    fact recall          - share of required facts present in the answer
    faithfulness         - share of answer sentences that carry a valid citation and whose
                           numbers all appear in the cited evidence (a citation-based,
                           reference-free check; an optional LLM judge is also provided)
    citation correctness - share of citations that point to evidence actually provided and
                           allowed for the configuration
    citation precision   - share of cited evidence items that are gold evidence
    numerical fidelity   - share of numbers in the answer found in the cited evidence
    abstention           - correct abstention on unanswerable questions; false abstention
                           on answerable ones
"""

from __future__ import annotations

import math
import re
from collections.abc import Sequence

from app.generation.citations import CITATION, citations_in, numbers_in, sentences
from app.retrieval.schemas import Evidence


# --- relevance ----------------------------------------------------------------------
def matches(evidence: Evidence, key: str) -> bool:
    kind, _, rest = key.partition(":")
    if kind != evidence.kind:
        return False
    if kind == "K":
        return evidence.source_file == rest
    if rest.startswith("trend:"):
        return evidence.evidence_id.startswith("trend:") and evidence.test_name == rest[6:]
    test, _, day = rest.partition("@")
    if evidence.test_name != test:
        return False
    if not day:
        return True
    return (
        not evidence.evidence_id.startswith("trend:")
        and evidence.observation_date is not None
        and evidence.observation_date.isoformat() == day
    )


def relevance(evidence: Sequence[Evidence], gold: Sequence[str]) -> list[int]:
    """Binary relevance per rank. Each gold key counts once (at its first match), so
    several chunks of one relevant file cannot push nDCG above 1."""
    unused = list(gold)
    rels = []
    for item in evidence:
        hit = next((g for g in unused if matches(item, g)), None)
        if hit is not None:
            unused.remove(hit)
        rels.append(int(hit is not None))
    return rels


def per_source(evidence: Sequence[Evidence], gold: Sequence[str], k: int) -> dict[str, float]:
    """Recall@K, MRR and nDCG@K computed within each source's own ranked list (R and K),
    then combined: recall over all gold keys, MRR and nDCG averaged over sources.
    Used for the dual configuration, which returns two separate ranked lists."""
    hits = 0
    mrrs, ndcgs = [], []
    for kind in ("R", "K"):
        keys = [g for g in gold if g.startswith(kind + ":")]
        if not keys:
            continue
        ranked = [e for e in evidence if e.kind == kind]
        hits += round(recall_at_k(ranked, keys, k) * len(keys))
        mrrs.append(mrr(ranked, keys))
        ndcgs.append(ndcg_at_k(ranked, keys, k))
    if not mrrs:
        return {"recall_at_k": float("nan"), "mrr": float("nan"), "ndcg_at_k": float("nan")}
    return {
        "recall_at_k": hits / len(gold),
        "mrr": sum(mrrs) / len(mrrs),
        "ndcg_at_k": sum(ndcgs) / len(ndcgs),
    }


def recall_at_k(evidence: Sequence[Evidence], gold: Sequence[str], k: int) -> float:
    if not gold:
        return float("nan")
    top = evidence[:k]
    return sum(any(matches(e, g) for e in top) for g in gold) / len(gold)


def mrr(evidence: Sequence[Evidence], gold: Sequence[str]) -> float:
    if not gold:
        return float("nan")
    for rank, rel in enumerate(relevance(evidence, gold), start=1):
        if rel:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(evidence: Sequence[Evidence], gold: Sequence[str], k: int) -> float:
    if not gold:
        return float("nan")
    rels = relevance(evidence[:k], gold)
    dcg = sum(rel / math.log2(i + 2) for i, rel in enumerate(rels))
    ideal = sum(1 / math.log2(i + 2) for i in range(min(len(gold), k)))
    return dcg / ideal if ideal else 0.0


# --- answers ------------------------------------------------------------------------
def _floats(text: str) -> list[float]:
    out = []
    for token in numbers_in(text):
        try:
            out.append(float(token.replace(",", "")))
        except ValueError:
            pass
    return out


def _has_number(text: str, number: float) -> bool:
    return any(math.isclose(v, number, rel_tol=0, abs_tol=1e-6) for v in _floats(text))


def fact_recall(answer: str, facts: Sequence) -> float:
    if not facts:
        return float("nan")
    lowered = answer.lower()
    hits = 0
    for fact in facts:
        if fact.number is not None:
            hits += _has_number(answer, fact.number)
        else:
            hits += any(alt.lower() in lowered for alt in fact.any)
    return hits / len(facts)


def forbidden_number_used(answer: str, numbers: Sequence[float]) -> bool:
    return any(_has_number(answer, n) for n in numbers)


def faithfulness(answer: str, evidence: Sequence[Evidence], allowed_kinds: set[str]) -> float:
    """Share of sentences with a valid citation whose numbers are in the cited evidence."""
    by_label = {e.citation: e for e in evidence if e.citation}
    body = sentences(answer)
    if not body:
        return float("nan")
    supported = 0
    for sentence in body:
        labels = [c for c in citations_in(sentence) if c in by_label and c[0] in allowed_kinds]
        if not labels:
            continue
        cited_text = " ".join(by_label[c].text for c in labels)
        allowed = set(_floats(cited_text))
        for c in labels:
            allowed.update(by_label[c].numbers)
            d = by_label[c].observation_date
            if d:
                allowed.update({d.year, d.month, d.day})
        numbers = _floats(CITATION.sub(" ", sentence))
        if all(any(math.isclose(n, a, abs_tol=1e-6) for a in allowed) for n in numbers):
            supported += 1
    return supported / len(body)


def citation_correctness(answer: str, evidence: Sequence[Evidence], allowed: set[str]) -> float:
    labels = citations_in(answer)
    if not labels:
        return float("nan")
    valid = {e.citation for e in evidence if e.citation}
    return sum(label in valid and label[0] in allowed for label in labels) / len(labels)


def citation_precision(answer: str, evidence: Sequence[Evidence], gold: Sequence[str]) -> float:
    by_label = {e.citation: e for e in evidence if e.citation}
    cited = [by_label[c] for c in citations_in(answer) if c in by_label]
    if not cited or not gold:
        return float("nan")
    return sum(any(matches(e, g) for g in gold) for e in cited) / len(cited)


def numerical_fidelity(unsupported: int, answer: str) -> float:
    total = len(_floats(CITATION.sub(" ", answer)))
    if total == 0:
        return float("nan")
    return 1 - unsupported / total


# --- optional LLM judge (same idea as RAGAs faithfulness, run on the local model) ----
JUDGE_PROMPT = """You check whether a statement is supported by evidence.
Evidence:
{evidence}

Statement: {statement}

Reply with one word: YES if the evidence fully supports the statement, otherwise NO."""


def judged_faithfulness(answer: str, evidence: Sequence[Evidence], llm) -> float:
    from app.generation.llm import GenerationRequest

    body = [s for s in sentences(answer) if len(s) >= 15]
    if not body:
        return float("nan")
    joined = "\n".join(f"[{e.citation}] {e.text}" for e in evidence)
    yes = 0
    for sentence in body:
        reply = llm.generate(
            GenerationRequest(
                system="You are a strict fact checker.",
                user=JUDGE_PROMPT.format(evidence=joined, statement=CITATION.sub("", sentence)),
                evidence=list(evidence),
                language="en",
                configuration="dual",
            )
        )
        yes += bool(re.match(r"\s*yes\b", reply, re.I))
    return yes / len(body)
