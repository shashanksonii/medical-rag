# Intelligent Longitudinal Medical Record Analysis and Evidence-Grounded Clinical RAG

Final-year B.Tech CSE project (Delhi Technological University).


A Python-first, CPU-friendly system that ingests medical reports, extracts structured
observations with provenance, analyses repeated measurements descriptively over time, and
answers questions with evidence from both a patient's own history and a curated medical
knowledge base. Three RAG configurations (General, Patient-History, Dual-Source Longitudinal)
are compared in a controlled experiment, in English, Hindi and Hinglish.

> **Disclaimer.** This software is for medical-information organisation and educational support
> only. It does not diagnose, recommend treatment, or replace a qualified medical professional.
> Use only synthetic, de-identified or properly authorised data.

## Status

All eleven milestones are implemented (see [docs/MILESTONES.md](docs/MILESTONES.md)):
ingestion (PDF text layer + OCR), validated extraction, PostgreSQL storage, descriptive trends,
knowledge and patient-history retrieval, three RAG configurations behind one interface, evidence
citations with abstention in English / Hindi / Hinglish, the research evaluation, and the
integrated demo. Architecture diagrams: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md). Evaluation
protocol and how to produce the reported results: [docs/EVALUATION.md](docs/EVALUATION.md).

## Technology stack

Python, FastAPI + Uvicorn, Pydantic, PyMuPDF, Tesseract + Pillow, PostgreSQL, SQLAlchemy, Alembic,
pandas + NumPy, Sentence Transformers, FAISS, LangChain + Ollama, scikit-learn, pytest + Ruff,
matplotlib. Every heavy component sits behind a small interface with a lightweight stand-in
(in-memory store, hashing embedder, NumPy index, extractive answer writer), so the full test suite
runs on any laptop; the stand-ins are never used for reported results.

## Project layout

```text
medical-rag/
├── app/
│   ├── main.py              # create_app() factory: /health, /patients/..., /ask
│   ├── pipeline.py          # file -> ingestion -> extraction -> storage (upload pipeline)
│   ├── api/                 # health.py, patients.py (M4-M5), ask.py (M8), deps.py
│   ├── core/                # config, logging, request middleware (M1)
│   ├── ingestion/           # M2: PyMuPDF text layer, Tesseract OCR, row reconstruction
│   ├── extraction/          # M3: parsing, normalisation, validation, extraction metrics
│   ├── database/            # M4: SQLAlchemy models, repositories (SQL + in-memory), records
│   ├── longitudinal/        # M5: descriptive trends (direction, range pattern, summaries)
│   ├── retrieval/           # M6-M7: chunking, embeddings, FAISS index, knowledge + patient retrieval,
│   │                        #        query understanding (language, tests, time) in 3 languages
│   ├── generation/          # M8-M9: prompts, Ollama/LangChain client, RAG A/B/C, citation checks,
│   │                        #        abstention, fixed Hindi/Hinglish phrases
│   ├── evaluation/          # M10: question set loader, metrics, runner, tables/plots/failures
│   └── synthetic/           # synthetic longitudinal patients P101-P105 (made-up values)
├── alembic/ + alembic.ini   # database migrations (M4)
├── data/
│   ├── synthetic_reports/   # synthetic sample reports
│   ├── curated_knowledge/   # 12 short markdown files: the [K] knowledge base (M6)
│   └── evaluation/          # extraction ground truth (M3), rag/questions.json (M10)
├── docs/                    # MILESTONES.md, ARCHITECTURE.md, EVALUATION.md
├── scripts/                 # CLIs: ingest, extract, init_db, seed, ask, demo, evaluations
└── tests/                   # 300+ tests; one shared contract for every storage backend
```

## Setup (Windows PowerShell)

Requires Python 3.10 or newer (3.11/3.12 recommended). Check with `py --version`.

```powershell
cd medical-rag

# 1. Create and activate a virtual environment
py -m venv .venv
.\.venv\Scripts\Activate.ps1
# If activation is blocked, allow scripts for this session only, then retry:
#   Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass

# 2. Install dependencies (CPU-only PyTorch first keeps the download small)
python -m pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-dev.txt

# 3. Create your local configuration (optional - defaults work without it)
Copy-Item .env.example .env
```

## Install Tesseract OCR (Windows) - needed for scanned PDFs and images

Digital PDFs work without it; scanned PDFs and JPG/PNG images need the Tesseract program.

1. Download the 64-bit Windows installer from <https://github.com/UB-Mannheim/tesseract/wiki>
   and run it. Keep the default folder `C:\Program Files\Tesseract-OCR` and make sure the
   English language data (`eng`) is selected.
2. Open a **new** PowerShell window and check: `& "C:\Program Files\Tesseract-OCR\tesseract.exe" --version`
3. Either add `C:\Program Files\Tesseract-OCR` to your `PATH`, or set the full path in `.env`:
   `MEDRAG_TESSERACT_CMD=C:\Program Files\Tesseract-OCR\tesseract.exe`
   (the app also auto-detects the default install folder).
4. Optional, for later Hindi work: tick the Hindi (`hin`) language data in the installer and set
   `MEDRAG_OCR_LANGUAGES=eng+hin`.

If Tesseract is missing, the app raises `OCRUnavailableError` with these instructions instead of
failing silently.

## Run the API

```powershell
uvicorn app.main:create_app --factory --reload
```

Then open:

- Interactive API docs (Swagger UI): <http://127.0.0.1:8000/docs>
- Health check: <http://127.0.0.1:8000/health>

or from a second PowerShell window:

```powershell
Invoke-RestMethod http://127.0.0.1:8000/health
```

Expected response:

```json
{
  "status": "ok",
  "service": "Medical Record RAG API",
  "version": "0.1.0",
  "environment": "development",
  "timestamp": "2026-01-01T12:00:00.000000Z"
}
```

## Try document ingestion (Milestone 2)

```powershell
pip install -r requirements-dev.txt          # once, to pick up the new libraries
python -m scripts.make_sample_reports        # optional: regenerate synthetic samples
python -m scripts.ingest_file data\synthetic_reports\sample_digital.pdf
python -m scripts.ingest_file data\synthetic_reports\sample_scanned.pdf   # needs Tesseract
python -m scripts.ingest_file data\synthetic_reports\sample_report.png --json out.json
```

From Python:

```python
from app.ingestion import ingest_file

doc = ingest_file("report.pdf", patient_id="P001")
for page in doc.pages:
    print(page.page_number, page.method, page.ocr_confidence)
    print(page.clean_text)  # cleaned text, table rows kept on one line
    # page.raw_text, page.lines[i].bbox, doc.sha256, doc.document_id ... = provenance
```

How it works: each PDF page is read from its text layer with PyMuPDF. A page with fewer than
`MEDRAG_PDF_MIN_TEXT_CHARS` letters/digits that contains images or graphics is rendered at
`MEDRAG_OCR_DPI` and OCR'd. JPG/PNG files are always OCR'd. Words are regrouped into visual rows,
so a table row such as `Hemoglobin  13.2  g/dL  12.0 - 16.0` stays on one line, with two spaces
marking column gaps. Cleaning never changes digits, decimal points, dates, signs, units or `µ`.

**OCR can misread characters** (for example `P001` -> `POO1`, or a lost decimal point under some
Tesseract settings). The pipeline never "corrects" text; it records a per-page confidence and warns
when it is low. Structured extraction (Milestone 3) must validate values, and the research
evaluation (Milestone 10) measures OCR-induced errors.

## Try structured extraction (Milestone 3)

```powershell
python -m scripts.extract_file data\synthetic_reports\sample_digital.pdf --patient-id P001
python -m scripts.extract_file data\synthetic_reports\sample_report.png --patient-id P001 --json obs.json

# Evaluation on the synthetic ground-truth set (precision, recall, F1, numeric/unit/date accuracy)
python -m scripts.make_extraction_dataset
python -m scripts.evaluate_extraction            # add --skip-ocr if Tesseract is not installed
```

From Python:

```python
from app.ingestion import ingest_file
from app.extraction import extract_observations

result = extract_observations(ingest_file("report.pdf", patient_id="P001"))
for obs in result.observations:
    print(obs.test_name_normalized, obs.value, obs.normalized_unit, obs.validation_status.value)
```

Each table row becomes an `Observation` with the original and normalised test name, the value
(keeping operators such as `<5` and text results such as `Negative`), unit, the printed reference
range, the observation date (collection date preferred, `DD/MM/YYYY` by default), and provenance
(page, line and the exact source line). Every observation is validated: problems such as a missing
unit, an unrecognised test, a conflicting date, a patient-ID mismatch or a value that is physically
implausible (for example a lost decimal point) are listed in `flags`, and `validation_status` is
`valid`, `needs_review` or `invalid`. Nothing is guessed or auto-corrected. Add test-name spellings in
`app/extraction/normalizer.py` (`TEST_ALIASES`).

## Database (Milestone 4)

PostgreSQL is the normal store. Create a database and user once (psql or pgAdmin):

```sql
CREATE USER medrag WITH PASSWORD 'medrag';
CREATE DATABASE medrag OWNER medrag;
```

Then set `MEDRAG_DATABASE_URL` in `.env` (default:
`postgresql+psycopg://medrag:medrag@localhost:5432/medrag`) and create the tables:

```powershell
alembic upgrade head                  # or: python -m scripts.init_db
python -m scripts.seed_synthetic      # load synthetic patients P101-P105 (15 reports)
```

No PostgreSQL at hand? Use `MEDRAG_DATABASE_URL=sqlite:///data/medrag.db` (tables are created
automatically) or `MEDRAG_DATABASE_URL=memory` (lost when the process stops).

Tables: `patients`, `documents` (one per uploaded file; the same file cannot be stored twice for a
patient) and `observations` (every extracted value with its provenance, flags and status). Every
observation query filters by `patient_id`. All statuses are stored; only `valid` observations
are used for trends and answers.

## Web app

```powershell
uvicorn app.main:create_app --factory --reload
```

Open **<http://127.0.0.1:8000>**. Click **Load demo patients** (or add your own patient ID), drop
PDF/JPG/PNG reports on the **Reports** tab (click a report to see every extracted value with its
status, flags and source line), see **Trends** (charts with the printed reference band), and
**Ask a question** in English, Hindi or Hinglish with configuration A, B, C or all three side
by side. Click an `R1`/`K1` chip to highlight its source. The page is one file,
`app/static/index.html`, with no build step and no internet needed.

## API (Milestones 4, 5, 8)

Interactive API documentation: <http://127.0.0.1:8000/docs>

| Method and path | What it does |
|---|---|
| `POST /patients` | Register a pseudonymous patient (`{"patient_id": "P001"}`) |
| `GET /patients`, `GET /patients/{id}` | List / get patients |
| `POST /patients/{id}/reports` | Upload a PDF/JPG/PNG: ingest, extract, validate, store |
| `GET /patients/{id}/reports[/{document_id}]` | Reports, or one report with all its observations |
| `DELETE /patients/{id}/reports/{document_id}` | Delete a report and its observations |
| `GET /patients/{id}/observations?test=&status=&start=&end=` | Stored observations |
| `GET /patients/{id}/trends?test=` | Descriptive trends (Milestone 5) |
| `POST /ask` | `{"question", "patient_id", "configuration": "general"/"patient"/"dual"}` |
| `GET /system` | Configured model, embedder and database |
| `POST /demo/seed-synthetic` | Load synthetic patients P101-P105 (skips reports already stored) |
| `GET /` | The web app |

Example upload: `curl -F "file=@data/synthetic_reports/sample_digital.pdf" http://127.0.0.1:8000/patients/P001/reports`
(`python -m scripts.make_history_pdfs` writes the synthetic histories as PDFs to upload.)

## Trends (Milestone 5)

For each test (one series per unit; units are never converted) the system describes the
direction (`increasing`, `decreasing`, `stable`, `fluctuating`, `insufficient_data`) and the
position against the printed range (`within_range`, `newly_outside_range`,
`repeatedly_outside_range`, `returned_to_range`, ...), using the lab's printed H/L flag first.
Fewer than two dated valid values -> `insufficient_data`. Descriptive only, never a diagnosis.

## Ask questions: the three RAG configurations (Milestones 6-9)

Install Ollama from <https://ollama.com>, then:

```powershell
ollama pull llama3.1:8b
python -m scripts.build_knowledge_index             # downloads the embedding model once
python -m scripts.ask "Mera Hb kaise badla hai?" --patient P101 --compare
```

```python
from app.generation import answer_question

answer = answer_question("मेरा HbA1c कैसे बदला?", "P102", configuration="dual")
print(answer.answer)  # cites [R1] (patient record) and [K1] (knowledge)
for c in answer.citations:
    print(c.citation, c.source)  # e.g. R1 -> DOC-P102-04, page 1, line 5
```

* **A - general**: curated knowledge only, `[K]` citations; cannot see the patient's records.
* **B - patient**: the patient's own valid observations and trends only, `[R]` citations.
* **C - dual**: both, kept apart ("From your reports" then "General medical information").

Every answer is checked after generation: citations must point to evidence that was really
given and allowed for the configuration, and numbers must appear in the cited evidence.
Without evidence, or when the answer cannot be matched to it, the system abstains with a fixed
sentence in the question's language. Questions in Hindi (Devanagari) and Hinglish are detected
automatically and answered in the same language.

## Research evaluation (Milestone 10)

```powershell
python -m scripts.run_rag_evaluation --backend ollama --embedder sentence-transformers
```

51 questions (17 groups x English/Hindi/Hinglish; general knowledge, patient history, both
sources, unanswerable) x 3 configurations. Results go to `results/rag/<run>/`: `report.md`,
CSV tables, three figures, every answer with its scores, and failure cases. See
[docs/EVALUATION.md](docs/EVALUATION.md). `--backend extractive --embedder hashing` runs the same
pipeline without a model; it checks the code only and is labelled "not research results".

## End-to-end demo (Milestone 11)

```powershell
python -m scripts.demo            # with Ollama
python -m scripts.demo --offline  # without a model
```

## Run the tests and lint checks

```powershell
python -m pytest
ruff check .
ruff format --check .
```

Tests that need Tesseract, SQLAlchemy, FastAPI or FAISS are skipped automatically when those
are not installed (`python -m pytest -rs` shows which). To also run the repository contract
tests against PostgreSQL, point `MEDRAG_TEST_POSTGRES_URL` at an empty test database (its tables
are recreated). GitHub Actions runs everything, including PostgreSQL, on every pull request.

## Configuration

All settings are environment variables with the `MEDRAG_` prefix, or entries in `.env`
(see `.env.example`).

| Variable | Default | Description |
|---|---|---|
| `MEDRAG_APP_NAME` | `Medical Record RAG API` | Service name shown in docs and `/health` |
| `MEDRAG_ENVIRONMENT` | `development` | `development`, `testing` or `production` |
| `MEDRAG_DEBUG` | `false` | FastAPI debug mode |
| `MEDRAG_HOST` / `MEDRAG_PORT` | `127.0.0.1` / `8000` | Bind address (used by your run command, see below) |
| `MEDRAG_LOG_LEVEL` | `INFO` | `CRITICAL`, `ERROR`, `WARNING`, `INFO`, `DEBUG` |
| `MEDRAG_LOG_FILE` | *(blank)* | Optional rotating log file path; blank = console only |
| `MEDRAG_DATA_DIR` | `data` | Root folder for datasets |
| `MEDRAG_INGESTION_MAX_FILE_MB` | `25` | Maximum upload size |
| `MEDRAG_INGESTION_MAX_PDF_PAGES` | `200` | Maximum PDF pages |
| `MEDRAG_PDF_MIN_TEXT_CHARS` | `30` | Below this many letters/digits a page is considered to lack a text layer |
| `MEDRAG_TESSERACT_CMD` | *(blank)* | Full path to `tesseract.exe`; blank = PATH, then default Windows folders |
| `MEDRAG_OCR_LANGUAGES` | `eng` | Tesseract languages, e.g. `eng+hin` |
| `MEDRAG_OCR_DPI` | `300` | Render resolution for scanned PDF pages |
| `MEDRAG_OCR_PSM` | `6` | Tesseract page segmentation mode (6 kept decimals reliably in testing) |
| `MEDRAG_OCR_TIMEOUT_SECONDS` | `120` | Per-page OCR time limit |

| `MEDRAG_DATABASE_URL` | PostgreSQL on localhost | `postgresql+psycopg://...`, `sqlite:///...` or `memory` |
| `MEDRAG_TREND_STABLE_TOLERANCE` | `0.05` | Changes below this share of the first value count as stable |
| `MEDRAG_EMBEDDING_BACKEND` | `sentence-transformers` | Or `hashing` (offline stand-in) |
| `MEDRAG_EMBEDDING_MODEL` | `paraphrase-multilingual-MiniLM-L12-v2` | Multilingual sentence-transformers model |
| `MEDRAG_VECTOR_INDEX_BACKEND` | `faiss` | Or `numpy` (exact search without FAISS) |
| `MEDRAG_CHUNK_SIZE_WORDS` / `_OVERLAP_WORDS` | `120` / `30` | Knowledge chunking |
| `MEDRAG_RETRIEVAL_TOP_K` | `4` | Evidence items per source |
| `MEDRAG_KNOWLEDGE_MIN_SCORE` | `0.25` | Knowledge chunks below this similarity are not used |
| `MEDRAG_LLM_BACKEND` | `ollama` | Or `extractive` (offline stand-in, not a language model) |
| `MEDRAG_OLLAMA_BASE_URL` / `_MODEL` | `http://localhost:11434` / `llama3.1:8b` | Local model |
| `MEDRAG_LLM_TEMPERATURE` | `0.0` | Deterministic answers for the evaluation |

`MEDRAG_HOST` and `MEDRAG_PORT` are read into the settings object but uvicorn takes its bind
address from the command line. To use a different port, run
`uvicorn app.main:create_app --factory --reload --port 8100`.

## Privacy and safety conventions

- Use synthetic, de-identified or authorised data only; real data folders are git-ignored.
- Logs contain method, path, status, duration and a request ID - never request bodies, query
  strings or report text. Keep it that way in later milestones.
- Ingestion logs only the document ID, type and page counts - never filenames or text.
- Patient identifiers must be pseudonymous (for example `P001`).
- `.env` is git-ignored; never commit credentials.
- Answers are descriptive and carry a disclaimer; prompts forbid diagnoses, medicines and doses.
