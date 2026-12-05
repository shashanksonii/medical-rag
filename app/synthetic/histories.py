"""Synthetic longitudinal patient histories (all values are made up).

Each patient has several reports over time, written as the text a laboratory report
would contain. They go through the real extraction and validation code, so the stored
observations are exactly what the system would produce from real-looking reports.

The patients are designed to exercise specific behaviours:

* P101 - haemoglobin and ferritin rising back into range ("returned to range")
* P102 - fasting glucose and HbA1c rising, newly then repeatedly outside range
* P103 - stable creatinine, fluctuating TSH, vitamin D repeatedly low but rising
* P104 - single report only (every trend must be "insufficient data") plus one report
         with no date (stored as needs_review, never used for trends or answers)
* P105 - a second patient with haemoglobin values, used to test patient isolation
"""

from __future__ import annotations

from dataclasses import dataclass, field

from app.extraction.schemas import ExtractionResult
from app.extraction.service import extract_observations
from app.ingestion.schemas import IngestedDocument
from app.synthetic.textdoc import text_document


@dataclass(frozen=True)
class Visit:
    date: str | None  # dd/mm/yyyy as printed; None = report without a date
    lab: str
    rows: tuple[tuple[str, str, str, str], ...]  # name, result, unit, reference range


@dataclass(frozen=True)
class SyntheticPatient:
    patient_id: str
    display_name: str
    visits: tuple[Visit, ...] = field(default_factory=tuple)


HB = ("Haemoglobin", "g/dL", "12.0 - 15.5")
FERRITIN = ("Serum Ferritin", "ng/mL", "15 - 150")

PATIENTS: tuple[SyntheticPatient, ...] = (
    SyntheticPatient(
        "P101",
        "Synthetic patient A (recovering haemoglobin)",
        (
            Visit(
                "10/01/2025",
                "City Diagnostics",
                (
                    (HB[0], "10.8 L", HB[1], HB[2]),
                    (FERRITIN[0], "8 L", FERRITIN[1], FERRITIN[2]),
                    ("WBC Count", "6.9", "10^3/uL", "4.0 - 11.0"),
                ),
            ),
            Visit(
                "14/06/2025",
                "Metro Labs",
                (
                    ("Hb", "11.4 L", "g/dl", HB[2]),
                    (FERRITIN[0], "15", FERRITIN[1], FERRITIN[2]),
                ),
            ),
            Visit(
                "20/11/2025",
                "City Diagnostics",
                (
                    (HB[0], "12.6", HB[1], HB[2]),
                    (FERRITIN[0], "32", FERRITIN[1], FERRITIN[2]),
                    ("WBC Count", "7.2", "10^3/uL", "4.0 - 11.0"),
                ),
            ),
            Visit(
                "18/05/2026",
                "Metro Labs",
                (
                    ("Hemoglobin", "13.2", "g/dL", HB[2]),
                    ("Vitamin B12", "410", "pg/mL", "200 - 900"),
                ),
            ),
        ),
    ),
    SyntheticPatient(
        "P102",
        "Synthetic patient B (rising glucose)",
        (
            Visit(
                "05/02/2025",
                "City Diagnostics",
                (
                    ("Fasting Blood Sugar", "92", "mg/dL", "70 - 99"),
                    ("HbA1c", "5.4", "%", "< 5.7"),
                    ("Total Cholesterol", "185", "mg/dL", "< 200"),
                ),
            ),
            Visit(
                "12/08/2025",
                "City Diagnostics",
                (
                    ("Fasting Blood Sugar", "98", "mg/dL", "70 - 99"),
                    ("HbA1c", "5.8 H", "%", "< 5.7"),
                    ("Total Cholesterol", "204 H", "mg/dL", "< 200"),
                ),
            ),
            Visit(
                "03/03/2026",
                "Metro Labs",
                (
                    ("Glucose Fasting", "104 H", "mg/dL", "70 - 99"),
                    ("HbA1c", "6.1 H", "%", "< 5.7"),
                    ("Total Cholesterol", "198", "mg/dL", "< 200"),
                ),
            ),
            Visit(
                "21/09/2026",
                "Metro Labs",
                (
                    ("Glucose Fasting", "112 H", "mg/dL", "70 - 99"),
                    ("HbA1c", "6.3 H", "%", "< 5.7"),
                ),
            ),
        ),
    ),
    SyntheticPatient(
        "P103",
        "Synthetic patient C (stable kidney, fluctuating thyroid)",
        (
            Visit(
                "15/01/2025",
                "City Diagnostics",
                (
                    ("Serum Creatinine", "0.90", "mg/dL", "0.6 - 1.2"),
                    ("TSH", "2.1", "µIU/mL", "0.4 - 4.0"),
                    ("Vitamin D (25-OH)", "14 L", "ng/mL", "30 - 100"),
                ),
            ),
            Visit(
                "10/07/2025",
                "City Diagnostics",
                (
                    ("Serum Creatinine", "0.94", "mg/dL", "0.6 - 1.2"),
                    ("TSH", "5.2 H", "µIU/mL", "0.4 - 4.0"),
                    ("Vitamin D (25-OH)", "22 L", "ng/mL", "30 - 100"),
                ),
            ),
            Visit(
                "08/01/2026",
                "Metro Labs",
                (
                    ("Creatinine", "0.92", "mg/dL", "0.6 - 1.2"),
                    ("TSH", "3.0", "µIU/mL", "0.4 - 4.0"),
                    ("Vitamin D (25-OH)", "27 L", "ng/mL", "30 - 100"),
                ),
            ),
        ),
    ),
    SyntheticPatient(
        "P104",
        "Synthetic patient D (single report)",
        (
            Visit(
                "02/04/2026",
                "City Diagnostics",
                (
                    ("Haemoglobin", "14.1", "g/dL", "13.0 - 17.0"),
                    ("Serum Creatinine", "1.0", "mg/dL", "0.7 - 1.3"),
                ),
            ),
            Visit(None, "Unknown Lab", (("Haemoglobin", "9.0 L", "g/dL", "13.0 - 17.0"),)),
        ),
    ),
    SyntheticPatient(
        "P105",
        "Synthetic patient E (isolation check)",
        (
            Visit(
                "11/03/2025", "City Diagnostics", (("Haemoglobin", "15.9", "g/dL", "13.0 - 17.0"),)
            ),
            Visit(
                "11/03/2026", "City Diagnostics", (("Haemoglobin", "16.4", "g/dL", "13.0 - 17.0"),)
            ),
        ),
    ),
)


def report_lines(patient: SyntheticPatient, visit: Visit) -> list[str]:
    lines = [
        f"{visit.lab.upper()} - SYNTHETIC LABORATORY REPORT",
        f"Patient ID: {patient.patient_id}",
    ]
    if visit.date:
        lines.append(f"Collection Date: {visit.date}")
    lines.append("Test  Result  Unit  Reference Range")
    lines.extend("  ".join(row) for row in visit.rows)
    lines.append("This is a synthetic report generated for testing.")
    return lines


def document_id(patient: SyntheticPatient, index: int) -> str:
    return f"DOC-{patient.patient_id}-{index:02d}"


def build_documents(
    patients: tuple[SyntheticPatient, ...] = PATIENTS,
) -> list[tuple[SyntheticPatient, IngestedDocument, ExtractionResult]]:
    """Return (patient, ingested document, extraction result) for every synthetic report."""
    out = []
    for patient in patients:
        for i, visit in enumerate(patient.visits, start=1):
            doc = text_document(
                report_lines(patient, visit),
                document_id=document_id(patient, i),
                patient_id=patient.patient_id,
                filename=f"{patient.patient_id.lower()}_report_{i:02d}.pdf",
            )
            out.append((patient, doc, extract_observations(doc)))
    return out


def seed_repository(
    repo, patients: tuple[SyntheticPatient, ...] = PATIENTS, *, skip_existing: bool = False
) -> int:
    """Store every synthetic patient and report in ``repo``. Returns the number of reports
    added. With ``skip_existing`` reports already stored are skipped instead of raising."""
    from app.database.errors import AlreadyExistsError, DuplicateDocumentError
    from app.pipeline import store_extraction

    for patient in patients:
        if repo.get_patient(patient.patient_id) is None:
            repo.add_patient(patient.patient_id, patient.display_name)
    count = 0
    for _patient, doc, result in build_documents(patients):
        try:
            store_extraction(repo, doc, result)
        except (AlreadyExistsError, DuplicateDocumentError):
            if not skip_existing:
                raise
            continue
        count += 1
    return count
