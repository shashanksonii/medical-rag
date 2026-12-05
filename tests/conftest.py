"""Shared pytest fixtures.

Tests build ``Settings`` with ``_env_file=None`` so a developer's local ``.env``
can never change test results. FastAPI is imported lazily, so the pure-logic tests
(extraction, trends, retrieval, RAG, evaluation) also run where FastAPI is absent.
"""

from __future__ import annotations

import pytest

from app.core.config import Settings


@pytest.fixture
def settings() -> Settings:
    return Settings(
        _env_file=None,
        environment="testing",
        app_name="Test API",
        database_url="memory",
        embedding_backend="hashing",
        vector_index_backend="numpy",
        llm_backend="extractive",
    )


@pytest.fixture
def client(settings: Settings):
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    from app.main import create_app

    return TestClient(create_app(settings))
