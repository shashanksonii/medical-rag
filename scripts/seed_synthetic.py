"""Load the synthetic longitudinal patients (P101-P105) into the configured database.

    python -m scripts.seed_synthetic

Patients that already exist are kept; their reports are not added twice.
"""

from __future__ import annotations

import sys

from app.core.config import get_settings
from app.database.errors import DuplicateDocumentError
from app.database.repository import get_repository
from app.pipeline import store_extraction
from app.synthetic.histories import PATIENTS, build_documents


def main() -> int:
    settings = get_settings()
    repo = get_repository(settings)
    if settings.database_url.startswith("sqlite") and hasattr(repo, "create_all"):
        repo.create_all()
    for patient in PATIENTS:
        if repo.get_patient(patient.patient_id) is None:
            repo.add_patient(patient.patient_id, patient.display_name)
    added = skipped = 0
    for _patient, doc, result in build_documents():
        try:
            store_extraction(repo, doc, result)
            added += 1
        except DuplicateDocumentError:
            skipped += 1
    print(
        f"Synthetic patients: {len(PATIENTS)}; reports added: {added}; already present: {skipped}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
