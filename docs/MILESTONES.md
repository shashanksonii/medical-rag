# Project milestone checklist

Status legend: `[x]` implemented and verified, `[~]` in progress, `[ ]` not started.

- [x] **Milestone 1 - Project foundation** (repo structure, dependencies, FastAPI app, config, logging, `/health`, tests, README)
- [x] **Milestone 2 - Document ingestion** (PyMuPDF, Tesseract OCR + Pillow, page-level provenance)
- [x] **Milestone 3 - Structured extraction** (Pydantic schemas, parsing, normalisation, validation, evaluation script)
- [x] **Milestone 4 - Database** (PostgreSQL, SQLAlchemy, Alembic, repositories, endpoints)
- [x] **Milestone 5 - Longitudinal analysis** (descriptive trends, insufficient-data handling)
- [x] **Milestone 6 - General medical knowledge retrieval** (chunking, embeddings, FAISS)
- [x] **Milestone 7 - Patient-history retrieval** (patient-level filtering, provenance)
- [x] **Milestone 8 - Three RAG configurations** (general / patient / dual) via one interface, Ollama
- [x] **Milestone 9 - Evidence-grounded answers and multilingual support** (English, Hindi, Hinglish)
- [x] **Milestone 10 - Research evaluation** (metrics, tables, plots, failure cases)
- [x] **Milestone 11 - Final integration** (integration tests, diagrams, demo, report support)

The final RQ3/RQ4 numbers come from running `python -m scripts.run_rag_evaluation` with Ollama
(see docs/EVALUATION.md); they are produced on the team's machine and are not stored in git.

## Documented defaults (Milestone 1)

| Decision | Choice | Reason |
|---|---|---|
| Config library | `pydantic-settings` | Official Pydantic companion; typed, validated settings. Only dependency added beyond the locked stack table. |
| Env var prefix | `MEDRAG_` | Avoids collisions with generic `HOST` / `PORT` variables. |
| App entry point | `uvicorn app.main:create_app --factory` | No import-time side effects, so tests never load a developer's `.env`. |
| Logging | stdlib `logging`, optional rotating file | No extra dependency. Logs method/path/status/duration/request-ID only - never bodies, query strings or report text. |
| Python version | 3.10+ (3.11 or 3.12 recommended) | Matches the stack; all pinned libraries support it. |
| Test client dependency | `httpx2` | Starlette 1.x deprecates `httpx` for its `TestClient`. |
| PyMuPDF version | `>=1.26,<2` | PyMuPDF 2.x adds onnxruntime, networkx, pymupdf-layout, pymupdf4llm and more; the core 1.x library has no dependencies and ships `abi3` wheels for Python 3.10+. |
| OCR wrapper | `pytesseract` | Thin wrapper over the Tesseract executable (stack: Tesseract + Pillow). |
| OCR page segmentation | `--psm 6` | In calibration `--psm 4` dropped a decimal point (`7.5` -> `75`); 3 and 6 kept it. |
| Text row reconstruction | Words grouped by vertical position | Native PDF/OCR text splits table cells onto separate lines; grouping keeps value, unit and range in one row. |
| Column gaps | Two spaces | Preserved through cleaning so Milestone 3 can split table cells. |
| OCR "correction" | None | A guessed fix could silently change a clinical value. Low confidence is flagged instead. |
| Scanned-page detection | < 30 letters/digits **and** page has images/graphics | Blank pages are not OCR'd; short digital cover pages keep their text layer. |
| Upload endpoint | Not in Milestone 2 | Needs patient/document storage (Milestone 4). Ingestion is a Python API + CLI for now. |

## Handed to Milestone 3

`IngestedDocument.pages[i].clean_text` (and `.lines` with bounding boxes), plus `document_id`,
`patient_id`, `filename`, `sha256`, `page_number`, `method` and `ocr_confidence` as provenance.

## Documented defaults (Milestone 3)

| Decision | Choice | Reason |
|---|---|---|
| Extraction approach | Rule-based (regex + Pydantic), no LLM | Deterministic and testable; an LLM must never invent missing values. Ollama arrives in Milestone 8. |
| New dependencies | None | Standard library + Pydantic are enough. |
| Table cells | Split on two or more spaces | Matches the Milestone 2 column-gap convention. A single-line fallback handles `Hemoglobin: 13.2 g/dL (12.0-16.0)` and OCR output that lost its gaps. |
| Numeric dates | Day/month/year (`12/08/2026` = 12 August) | Indian convention. `date_order="MDY"` is available. Impossible dates become `None`; the order is never swapped silently. |
| Which date | Collection date > report date > other labelled date | Collection date is when the sample was taken. Conflicting dates in the best group -> `ambiguous_date`, no date chosen. |
| Comparison operators | Kept in `value_operator` (`<5` -> 5 with `<`) | Dropping the operator changes the meaning. |
| Reference ranges | Only as printed; one-sided ranges fill one side | Never insert a "standard" range. |
| Units | Spelling normalised only (`g/dl` -> `g/dL`, `/cumm` -> `/µL`) | No unit conversion in this milestone - conversions are a source of silent errors. |
| H/L flags | Stored as printed (`abnormal_flag_as_printed`) | We never calculate normal/abnormal ourselves. |
| Plausibility limits | Very wide physical limits per test+unit | Only to catch reading errors (lost decimal point). Not clinical ranges. |
| Validation result | `valid` / `needs_review` / `invalid` + flag codes | Problems are reported, never auto-corrected. |
| Observation ID | Hash of document ID + page + line | Re-running extraction gives the same IDs. |

## Handed to Milestone 4

`app.extraction.extract_observations(doc) -> ExtractionResult`, whose `observations` are
`Observation` models (see `app/extraction/schemas.py`) with patient/document IDs, original and
normalised test names, value/operator/text, units, reference range, observation date and its
source, page/line/evidence provenance, flags and `validation_status`. Suggested rule for storage:
store every observation with its status and flags, but only use `valid` ones for trends and answers
unless a person has reviewed the others. A `patient_id_mismatch` flag must never be ignored.

## Documented defaults (Milestone 4)

| Decision | Choice | Reason |
|---|---|---|
| Tables | `patients`, `documents`, `observations` | One row per stored value; flags and status kept with it. |
| Observation storage | All statuses stored | Nothing is dropped; later stages filter to `valid`. |
| `patient_id` on observations | Stored again (denormalised) and indexed | Every query filters by patient directly; isolation does not depend on a join. |
| Duplicate upload | Unique (`patient_id`, `sha256`) | The same file twice would double-count values in trends. |
| Deletion | Deleting a document cascades to its observations | No orphan values. |
| Repository contract | One `Repository` protocol, in-memory + SQLAlchemy implementations | The same contract tests run on memory, SQLite and PostgreSQL. |
| Migrations | Alembic `0001_initial_schema`; URL from `MEDRAG_DATABASE_URL` | No credentials in `alembic.ini`. A test checks migration == ORM models. |
| Upload endpoint | `POST /patients/{id}/reports`, OCR in a worker thread | OCR is blocking; errors map to 404/409/413/415/503. |

## Documented defaults (Milestone 5)

| Decision | Choice | Reason |
|---|---|---|
| Input | `valid` observations with a date | Unchecked or undated values must not shape a timeline. |
| Series | One test in one unit | Units are never converted; a second unit is a separate series with a note. |
| Range position | Printed H/L flag first, else printed range, else unknown | Never invent a range. |
| Censored values (`<5`) | Shown, not used for direction/change | Their exact value is unknown. |
| Stable tolerance | 5% of the first value (configurable) | Step changes below it are treated as noise. |
| Fluctuating | Significant steps in both directions | Distinguishes up-and-down from a steady trend. |
| Fewer than 2 values | `insufficient_data` | No extrapolation. |
| Range patterns | within / newly outside / repeatedly outside / returned / single outside | Matches the project's trend labels. |

## Documented defaults (Milestones 6-7)

| Decision | Choice | Reason |
|---|---|---|
| Knowledge base | 12 curated markdown files written for the project | Small, checkable, non-diagnostic; README states it is not clinician-reviewed. |
| Chunking | Per `##` section, 120-word windows, 30-word overlap, title + section prefixed | A chunk never mixes topics; `[K]` cites file and section. |
| Embedding model | `paraphrase-multilingual-MiniLM-L12-v2` (CPU) | English, Hindi and Hinglish in one vector space. |
| Index | FAISS `IndexFlatIP` on normalised vectors (cosine), exact | Corpus is small; exact search keeps results reproducible. |
| Index cache | `data/indexes/knowledge/` + manifest (model, chunking, corpus hash) | Rebuilt automatically when anything changes. |
| Knowledge threshold | Similarity >= 0.25 | Off-topic questions get no `[K]` evidence, which triggers abstention. |
| Patient retrieval | 1) structured by test name, 2) date/"latest/first/highest/lowest/trend" selection, 3) semantic search over the patient's own items | Exact lookup when a test is named; semantic only as fallback. |
| Query understanding | Rule-based language detection; Hindi/Hinglish test terms; English expansion for knowledge search | Deterministic and testable. |
| Isolation | Patient filter in every query + re-check of every item (`PatientIsolationError`) | Defence in depth. |
| Offline stand-ins | Hashing char-n-gram embedder, NumPy index | Tests run without model downloads. |

## Documented defaults (Milestones 8-9)

| Decision | Choice | Reason |
|---|---|---|
| Interface | `answer_question(question, patient_id, configuration)` | One entry point for A/B/C (and the `/ask` endpoint). |
| Fair comparison | Same retrievers, prompt template, model and temperature 0 for A, B, C | Only the evidence source differs. |
| LLM | Ollama `llama3.1:8b` via LangChain `ChatOllama` (HTTP API fallback) | Local, private, free. |
| Citations | `[R#]` patient records, `[K#]` knowledge, numbered per answer | The reader can tell personal facts from general information. |
| Post-check | Citations must exist and be allowed; numbers must appear in cited evidence | Catches hallucinated sources and mis-copied values. |
| Ungrounded answer | Replaced by the fixed abstention (raw text kept for audit) | Never show an answer that cannot be traced to evidence. |
| Abstention | Fixed sentence per language; no model call when evidence is missing | Exact, detectable, cannot hallucinate. |
| Purely personal questions | Need patient records in every configuration | General text cannot answer "what was *my* value in 2019". |
| Languages | Answer in the question's language; numbers/units copied from evidence | Hindi in Devanagari; Hinglish in Latin script. |
| Safety | No diagnosis, medicines or doses; disclaimer on every answer | Educational prototype. |

## Documented defaults (Milestones 10-11)

| Decision | Choice | Reason |
|---|---|---|
| Question set | 17 groups x 3 languages = 51, in `data/evaluation/rag/questions.json` | Same meaning, patient and gold evidence across languages. |
| Gold evidence | `K:<file>`, `R:<test>`, `R:<test>@<date>`, `R:trend:<test>` | Independent of chunk numbering. |
| Retrieval metrics | Recall@K, MRR, nDCG@K per source list, only gold the configuration can reach | Dual returns two lists; each is ranked on its own. |
| Answer metrics | Accuracy, fact recall, faithfulness, citation correctness/precision, numerical fidelity, abstention | Covers the four research questions. |
| Faithfulness | Citation-based check (default) + optional local-LLM judge (`--judge`) | Reference-free and reproducible; judge mirrors RAGAs faithfulness. |
| Stand-in runs | Marked "pipeline check only - NOT research results" in every report | Prevents stand-in numbers being reported. |
| CI | GitHub Actions: Tesseract + PostgreSQL 16 + all dependencies, migration up/down, tests, demo | Everything runs on every pull request. |
