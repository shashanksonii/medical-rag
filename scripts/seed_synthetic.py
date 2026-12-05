"""Load the synthetic longitudinal patients (P101-P105) into the configured database.

    python -m scripts.seed_synthetic

Patients that already exist are kept; their reports are not added twice.
"""

from __future__ import annotations

import sys

from app.core.config import get_settings
from app.database.repository import get_repository
from app.synthetic.histories import PATIENTS, build_documents, seed_repository


def main() -> int:
    settings = get_settings()
    repo = get_repository(settings)
    if settings.database_url.startswith("sqlite") and hasattr(repo, "create_all"):
        repo.create_all()
    added = seed_repository(repo, skip_existing=True)
    skipped = len(build_documents()) - added
    print(
        f"Synthetic patients: {len(PATIENTS)}; reports added: {added}; already present: {skipped}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
