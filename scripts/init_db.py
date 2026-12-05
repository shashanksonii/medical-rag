"""Create (or upgrade) the database tables.

    python -m scripts.init_db              # alembic upgrade head (PostgreSQL)
    python -m scripts.init_db --create-all # create tables directly (quick SQLite demos)

The database URL comes from MEDRAG_DATABASE_URL (see .env.example).
"""

from __future__ import annotations

import argparse
import sys

from app.core.config import get_settings


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--create-all", action="store_true", help="create tables with SQLAlchemy instead of Alembic"
    )
    args = parser.parse_args(argv)
    settings = get_settings()
    if settings.database_url == "memory":
        print("MEDRAG_DATABASE_URL=memory: nothing to create.")
        return 0
    if args.create_all:
        from app.database.sql import SqlAlchemyRepository

        SqlAlchemyRepository.from_url(settings.database_url).create_all()
        print("Tables created.")
        return 0
    from alembic import command
    from alembic.config import Config

    command.upgrade(Config("alembic.ini"), "head")
    print("Database is at the latest migration.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
