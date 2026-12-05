"""Errors raised by repositories. Messages never contain report text."""

from __future__ import annotations


class RepositoryError(Exception):
    code = "repository_error"


class NotFoundError(RepositoryError):
    code = "not_found"


class AlreadyExistsError(RepositoryError):
    code = "already_exists"


class DuplicateDocumentError(RepositoryError):
    """The same file (same SHA-256) was already stored for this patient."""

    code = "duplicate_document"

    def __init__(self, message: str, existing_document_id: str) -> None:
        super().__init__(message)
        self.existing_document_id = existing_document_id
