# Research evaluation (Milestone 10)

## Research questions

| RQ | Question | Measured by |
|---|---|---|
| RQ1 | Can observations be extracted accurately from digital and scanned reports? | `scripts.evaluate_extraction` (Milestone 3) |
| RQ2 | Does validation catch extraction errors instead of passing them on? | `scripts.evaluate_extraction` (Milestone 3) |
| RQ3 | Which evidence source (A general, B patient, C dual) gives the most accurate, faithful and well-cited answers, per question type? | `scripts.run_rag_evaluation` |
| RQ4 | Does answer quality hold in Hindi and Hinglish compared with English? | `scripts.run_rag_evaluation`, by-language tables |

## Protocol (RQ3, RQ4)

* **Patients:** synthetic histories P101-P105 (`app/synthetic/histories.py`), stored through
  the real extraction and validation code. P104 includes an undated report (needs_review) that
  must never be used; P105 exists to check patient isolation.
* **Questions:** `data/evaluation/rag/questions.json`, 17 groups x English/Hindi/Hinglish = 51:
  4 general knowledge, 7 patient history (values and trends), 3 needing both sources,
  3 unanswerable. Each question lists its gold evidence and the facts a correct answer must
  contain (numbers, or phrases with alternatives in all three languages).
* **Controlled comparison:** every question is answered by A, B and C with the same embedding
  model, index, prompt rules, LLM and temperature 0 (seed 42). Only the evidence source changes.
* **Runs:** one run = 51 x 3 = 153 answers. Record the model and commit (written to
  `run_info.json`). To show stability, run twice and report both if they differ.

## Metrics

| Metric | Definition |
|---|---|
| Answer accuracy | Answerable: not abstained, every required fact present, no forbidden value. Unanswerable: abstained. |
| Fact recall | Share of required facts present (0 if the system abstained). |
| Faithfulness | Share of answer sentences that carry a valid citation and whose numbers all appear in the cited evidence. `--judge` adds an LLM-judge score (each sentence checked against the evidence), as in RAGAs faithfulness. |
| Citation correctness | Share of citations that refer to evidence actually given and allowed for the configuration. |
| Citation precision | Share of cited items that are gold evidence. |
| Numerical fidelity | Share of numbers in the answer found in the cited evidence. |
| Recall@K, MRR, nDCG@K | Retrieval quality per source list (R and K), against the gold evidence the configuration can reach. |
| Correct abstention / false abstention | On unanswerable / answerable questions. |

## How to produce the results

```powershell
ollama pull llama3.1:8b
python -m scripts.run_rag_evaluation --backend ollama --embedder sentence-transformers
python -m scripts.run_rag_evaluation --backend ollama --embedder sentence-transformers --judge   # slower
```

Output in `results/rag/<run>/`:

| File | Use in the report |
|---|---|
| `report.md` | All tables + figure links + failure cases |
| `by_configuration.csv` | Main RQ3 table (A vs B vs C) |
| `by_configuration_category.csv` | RQ3 by question type |
| `by_configuration_language.csv` | RQ4 table |
| `metrics_by_configuration.png`, `accuracy_by_language.png`, `accuracy_by_category.png` | Figures |
| `failures.json` | Failure-case analysis |
| `records.jsonl` | Every answer, for appendix examples |

`--backend extractive --embedder hashing` runs the identical pipeline with offline stand-ins.
Its report is headed "Pipeline check only - NOT research results" and must not be reported.

## Expected behaviour to discuss (hypotheses, not results)

* A should do well on general questions and abstain on purely personal ones.
* B should do well on value and trend questions but cannot explain meaning.
* C should do best on questions needing both, with a risk of leading with personal records on
  purely general questions (visible in the failure cases).
* Hindi and Hinglish depend on the multilingual embedding model and on the LLM's Hindi ability;
  the by-language table measures that gap.
