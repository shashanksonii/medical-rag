# Architecture

GitHub renders the diagrams below (Mermaid). They can be copied into the project report.

## End-to-end flow

```mermaid
flowchart LR
    U[PDF / JPG / PNG report] --> I[Ingestion<br/>PyMuPDF text layer<br/>Tesseract OCR]
    I --> E[Extraction<br/>parse, normalise]
    E --> V{Validation}
    V -->|valid / needs_review / invalid<br/>+ flags + provenance| DB[(PostgreSQL<br/>patients, documents,<br/>observations)]
    DB --> T[Trends<br/>valid, dated values]
    DB --> PR[Patient retrieval<br/>structured, temporal,<br/>semantic]
    T --> PR
    KB[Curated knowledge<br/>markdown] --> CH[Chunking +<br/>embeddings] --> FX[(FAISS index)]
    FX --> KR[Knowledge retrieval]
    Q[Question<br/>EN / HI / Hinglish] --> QA[Query analysis<br/>language, tests, time]
    QA --> PR
    QA --> KR
    PR -->|R evidence| G[RAG A / B / C<br/>prompt + Ollama LLM]
    KR -->|K evidence| G
    G --> C{Citation and<br/>number check}
    C -->|grounded| A[Answer with R and K<br/>citations + disclaimer]
    C -->|not grounded / no evidence| AB[Fixed abstention<br/>in the same language]
```

## The three configurations

```mermaid
flowchart TB
    Q[Question + patient_id] --> A & B & C
    subgraph A[A: General RAG]
        KA[Knowledge only] --> LA[LLM] --> OA[K citations]
    end
    subgraph B[B: Patient RAG]
        RB[Patient records only] --> LB[LLM] --> OB[R citations]
    end
    subgraph C[C: Dual-source RAG]
        RC[Patient records] --> LC[LLM]
        KC[Knowledge] --> LC
        LC --> OC[R then K citations,<br/>kept apart]
    end
```

Same retrievers, same prompt rules, same model and temperature for A, B and C; only the allowed
evidence differs.

## Database schema

```mermaid
erDiagram
    patients ||--o{ documents : has
    patients ||--o{ observations : has
    documents ||--o{ observations : contains
    patients {
        string patient_id PK
        string display_name
        timestamptz created_at
    }
    documents {
        string document_id PK
        string patient_id FK
        string sha256 "unique per patient"
        string source_type
        date observation_date
        string date_source
        json warnings
        json status_counts
    }
    observations {
        string observation_id PK
        string document_id FK
        string patient_id FK
        string test_name_normalized
        float value
        string value_operator
        string normalized_unit
        float reference_low
        float reference_high
        string abnormal_flag_as_printed
        date observation_date
        int source_page
        int source_line_number
        text evidence_snippet
        json flags
        string validation_status
    }
```

## Answering one question

```mermaid
sequenceDiagram
    participant User
    participant API as /ask
    participant QA as Query analysis
    participant PR as Patient retriever
    participant KR as Knowledge retriever
    participant LLM as Ollama
    participant Check as Citation check
    User->>API: "Mera Hb kaise badla?" (P101, dual)
    API->>QA: language=hinglish, tests=[hemoglobin], focus=trend
    API->>PR: valid hemoglobin observations of P101 only
    PR-->>API: R1 trend, R2-R4 latest values (page/line provenance)
    API->>KR: "Mera Hb kaise badla? haemoglobin hemoglobin Hb anaemia"
    KR-->>API: K1-K2 haemoglobin.md sections
    API->>LLM: system rules + numbered evidence + question
    LLM-->>API: answer with [R1] [K1]
    API->>Check: citations exist? allowed? numbers in evidence?
    Check-->>API: grounded
    API-->>User: answer + citations + disclaimer (Hinglish)
```

## Module map

| Package | Milestone | Main entry points |
|---|---|---|
| `app.ingestion` | 2 | `ingest_bytes`, `ingest_file` |
| `app.extraction` | 3 | `extract_observations` |
| `app.database` | 4 | `get_repository`, `Repository`, `SqlAlchemyRepository` |
| `app.pipeline` | 4 | `process_report`, `store_extraction` |
| `app.longitudinal` | 5 | `analyse_patient`, `analyse_series` |
| `app.retrieval` | 6-7 | `KnowledgeRetriever`, `PatientRetriever`, `analyse_query` |
| `app.generation` | 8-9 | `answer_question`, `RAGService`, `verify_answer` |
| `app.evaluation` | 10 | `run`, `write_report`, `metrics` |
| `scripts.demo` | 11 | end-to-end demonstration |
