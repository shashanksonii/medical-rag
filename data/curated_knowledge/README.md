# Curated medical knowledge base

Short, general explanations of common laboratory tests, written for this project as
educational text for the General and Dual-source RAG configurations (Milestone 6).

* Purpose: explain what a test measures and what high or low values *generally* mean.
* Not included on purpose: dosing, treatment plans, or diagnostic rules.
* Reference ranges differ between laboratories, methods, age and sex. The knowledge base
  therefore never gives a single "normal range"; answers must use the range printed on the
  patient's own report.
* Each file has a title (`#`) and sections (`##`). The chunker keeps the file and section
  name with every chunk, so a `[K]` citation points to a specific section.
* Content was written from widely taught, general medical-education material. It has not
  been reviewed by a clinician and must not be used for medical decisions.
