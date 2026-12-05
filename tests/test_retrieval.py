"""Milestones 6-7: chunking, embeddings, index, knowledge and patient retrieval."""

from __future__ import annotations

import numpy as np
import pytest

from app.core.config import Settings
from app.database import InMemoryRepository
from app.retrieval import KnowledgeRetriever, PatientRetriever, TimeFocus, analyse_query
from app.retrieval.chunking import chunk_markdown, load_corpus, window
from app.retrieval.embeddings import HashingEmbedder
from app.retrieval.patient import PatientIsolationError
from app.retrieval.query import detect_language, detect_tests
from app.retrieval.vector_index import NumpyIndex
from app.synthetic.histories import seed_repository

KNOWLEDGE = Settings(_env_file=None).knowledge_dir


@pytest.fixture(scope="module")
def embedder():
    return HashingEmbedder()


@pytest.fixture(scope="module")
def knowledge(embedder):
    return KnowledgeRetriever.build(load_corpus(KNOWLEDGE), embedder, "numpy")


@pytest.fixture(scope="module")
def patients(embedder):
    repo = InMemoryRepository()
    seed_repository(repo)
    return repo, PatientRetriever(repo, embedder)


# --- chunking -----------------------------------------------------------------------
def test_window_overlap():
    words = [str(i) for i in range(10)]
    assert window(words, 4, 1) == [words[0:4], words[3:7], words[6:10]]
    assert window(words, 20, 5) == [words]
    with pytest.raises(ValueError):
        window(words, 4, 4)


def test_chunks_keep_title_and_section():
    md = "# Iron\n\n## Low iron\nOne two three.\n\n## High iron\nFour five."
    chunks = chunk_markdown(md, "iron.md")
    assert [c.section for c in chunks] == ["Low iron", "High iron"]
    assert chunks[0].chunk_id == "iron.md#1"
    assert chunks[1].text.startswith("Iron - High iron:")


def test_corpus_loads_every_file_except_readme():
    chunks = load_corpus(KNOWLEDGE)
    files = {c.source_file for c in chunks}
    assert "README.md" not in files and "hemoglobin.md" in files
    assert len({c.chunk_id for c in chunks}) == len(chunks)


# --- embeddings and index -----------------------------------------------------------
def test_hashing_embedder_is_normalised_and_deterministic(embedder):
    a = embedder.embed(["haemoglobin carries oxygen", "thyroid"])
    assert a.shape[0] == 2 and np.allclose(np.linalg.norm(a, axis=1), 1.0, atol=1e-5)
    assert np.array_equal(a, embedder.embed(["haemoglobin carries oxygen", "thyroid"]))


def test_numpy_index_search_and_round_trip(tmp_path):
    vectors = np.eye(3, dtype=np.float32)
    index = NumpyIndex(3)
    index.add(vectors)
    scores, ids = index.search(np.array([[0.1, 0.9, 0.0]]), 2)
    assert ids[0].tolist() == [1, 0]
    index.save(tmp_path / "v.npy")
    assert NumpyIndex.load(tmp_path / "v.npy").search(vectors[2], 1)[1][0][0] == 2


def test_faiss_and_numpy_agree():
    faiss = pytest.importorskip("faiss")  # noqa: F841
    from app.retrieval.vector_index import FaissIndex

    rng = np.random.default_rng(0)
    vectors = rng.normal(size=(50, 16)).astype(np.float32)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    a, b = NumpyIndex(16), FaissIndex(16)
    a.add(vectors)
    b.add(vectors)
    assert a.search(vectors[:5], 3)[1].tolist() == b.search(vectors[:5], 3)[1].tolist()


# --- knowledge retrieval ------------------------------------------------------------
@pytest.mark.parametrize(
    "question, expected_file",
    [
        ("What does haemoglobin do in the body?", "hemoglobin.md"),
        ("What does a high TSH mean?", "thyroid.md"),
        ("Why is vitamin D often low?", "vitamins.md"),
        ("What does HbA1c show?", "glucose_diabetes.md"),
        ("What is creatinine?", "kidney.md"),
        ("हीमोग्लोबिन क्या करता है?", "hemoglobin.md"),  # via query expansion
        ("HbA1c kya batata hai?", "glucose_diabetes.md"),
    ],
)
def test_knowledge_top_hit(knowledge, question, expected_file):
    hits = knowledge.search(analyse_query(question).expanded, 3)
    assert hits and hits[0].source_file == expected_file
    assert all(h.kind == "K" for h in hits)


def test_unrelated_question_finds_no_knowledge(knowledge):
    assert knowledge.search("What is the capital of France?", 4) == []


def test_index_is_cached_and_rebuilt_when_corpus_changes(tmp_path):
    corpus = tmp_path / "kb"
    corpus.mkdir()
    (corpus / "a.md").write_text("# A\n\n## S\nAlpha beta gamma.", encoding="utf-8")
    settings = Settings(
        _env_file=None,
        embedding_backend="hashing",
        vector_index_backend="numpy",
        knowledge_dir=corpus,
        data_dir=tmp_path,
    )
    first = KnowledgeRetriever.from_settings(settings)
    assert len(first.chunks) == 1
    assert (tmp_path / "indexes" / "knowledge" / "manifest.json").exists()
    (corpus / "b.md").write_text("# B\n\n## S\nDelta.", encoding="utf-8")
    assert len(KnowledgeRetriever.from_settings(settings).chunks) == 2


# --- query understanding ------------------------------------------------------------
@pytest.mark.parametrize(
    "text, lang",
    [
        ("What is my haemoglobin?", "en"),
        ("Mera Hb kaise badla hai?", "hinglish"),
        ("मेरा हीमोग्लोबिन कैसा है?", "hi"),
        ("Tell me about HbA1c", "en"),
    ],
)
def test_language(text, lang):
    assert detect_language(text) == lang


def test_tests_in_three_languages():
    assert set(detect_tests("my Hb and HbA1c")) == {"hemoglobin", "hba1c"}
    assert detect_tests("मेरा हीमोग्लोबिन") == ["hemoglobin"]
    assert "hba1c" in detect_tests("meri sugar kaisi hai")
    assert detect_tests("Is it na or not") == []  # "na" (no) is not sodium


def test_time_and_years():
    q = analyse_query("What was my highest glucose in 2025?")
    assert q.time_focus is TimeFocus.HIGHEST and q.years == [2025]
    assert analyse_query("Mera Hb kaise badla").time_focus is TimeFocus.TREND
    assert analyse_query("मेरी आखिरी रिपोर्ट").time_focus is TimeFocus.LATEST


# --- patient retrieval --------------------------------------------------------------
def test_highest_value_is_returned_with_provenance(patients):
    _, retriever = patients
    result = retriever.retrieve("P102", analyse_query("What was my highest fasting glucose?"))
    top = result.evidence[0]
    assert result.method == "structured"
    assert top.kind == "R" and top.numbers[0] == 112
    assert top.document_id == "DOC-P102-04" and top.source_page == 1 and top.source_line_number
    assert "Glucose Fasting  112 H" in top.text


def test_trend_question_leads_with_trend(patients):
    _, retriever = patients
    result = retriever.retrieve("P101", analyse_query("Mera Hb kaise badla?"))
    assert result.evidence[0].evidence_id.startswith("trend:P101:hemoglobin")
    assert len(result.evidence[0].observation_ids) == 4


def test_latest_and_first(patients):
    _, retriever = patients
    latest = retriever.retrieve("P103", analyse_query("What is my latest TSH?")).evidence[0]
    first = retriever.retrieve("P103", analyse_query("What was my first TSH?")).evidence[0]
    assert latest.numbers[0] == 3.0 and first.numbers[0] == 2.1


def test_year_filter_without_data_returns_nothing(patients):
    _, retriever = patients
    result = retriever.retrieve("P103", analyse_query("What was my vitamin D level in 2019?"))
    assert result.evidence == [] and "period" in result.note


def test_needs_review_values_are_never_used(patients):
    _, retriever = patients
    result = retriever.retrieve("P104", analyse_query("What is my haemoglobin?"))
    assert all(9.0 not in e.numbers for e in result.evidence)
    assert any(14.1 in e.numbers for e in result.evidence)


def test_patient_isolation(patients):
    _, retriever = patients
    for pid in ("P101", "P105"):
        result = retriever.retrieve(pid, analyse_query("What is my haemoglobin trend?"))
        assert result.evidence and {e.patient_id for e in result.evidence} == {pid}
    assert retriever.retrieve("NOBODY", analyse_query("my haemoglobin")).evidence == []


def test_isolation_violation_is_an_error():
    class LeakyRepo(InMemoryRepository):
        def list_observations(self, patient_id, **kw):
            return super().list_observations("P105", **kw)

    repo = LeakyRepo()
    seed_repository(repo)
    with pytest.raises(PatientIsolationError):
        PatientRetriever(repo).retrieve("P101", analyse_query("my haemoglobin"))


def test_overview_and_unrelated(patients):
    _, retriever = patients
    overview = retriever.retrieve("P102", analyse_query("How am I doing overall?"))
    assert overview.method == "overview" and overview.evidence[0].test_name == "glucose_fasting"
    assert retriever.retrieve("P102", analyse_query("Capital of France?")).evidence == []
