"""Storage of patients, documents and observations (Milestone 4).

``get_repository(settings)`` returns the configured store:

* PostgreSQL (normal use) or SQLite through SQLAlchemy - ``SqlAlchemyRepository``
* an in-memory store (``database_url="memory"``) for quick demos and tests

Both implement the same ``Repository`` contract and pass the same test suite.
"""

from app.database.errors import (
    AlreadyExistsError,
    DuplicateDocumentError,
    NotFoundError,
    RepositoryError,
)
from app.database.records import DocumentRecord, PatientRecord
from app.database.repository import InMemoryRepository, Repository, get_repository

__all__ = [
    "AlreadyExistsError",
    "DocumentRecord",
    "DuplicateDocumentError",
    "InMemoryRepository",
    "NotFoundError",
    "PatientRecord",
    "Repository",
    "RepositoryError",
    "get_repository",
]
