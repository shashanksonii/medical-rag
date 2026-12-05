"""The Alembic migration creates exactly the tables and columns of the ORM models."""

from __future__ import annotations

import pytest

pytest.importorskip("sqlalchemy")
pytest.importorskip("alembic")

from alembic import command  # noqa: E402
from alembic.config import Config  # noqa: E402
from sqlalchemy import create_engine, inspect  # noqa: E402

from app.database.models import Base  # noqa: E402


def test_migration_matches_models(tmp_path):
    url = f"sqlite:///{tmp_path / 'm.db'}"
    config = Config("alembic.ini")
    config.set_main_option("sqlalchemy.url", url)
    command.upgrade(config, "head")

    inspector = inspect(create_engine(url))
    migrated = set(inspector.get_table_names()) - {"alembic_version"}
    assert migrated == set(Base.metadata.tables)
    for name, table in Base.metadata.tables.items():
        got = {c["name"]: c["nullable"] for c in inspector.get_columns(name)}
        want = {c.name: c.nullable for c in table.columns}
        assert got == want, name
        got_indexes = {i["name"] for i in inspector.get_indexes(name)}
        want_indexes = {i.name for i in table.indexes}
        assert want_indexes <= got_indexes, name

    command.downgrade(config, "base")
    assert set(inspect(create_engine(url)).get_table_names()) <= {"alembic_version"}
