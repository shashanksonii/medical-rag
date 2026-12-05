"""Initial schema: patients, documents, observations (Milestone 4).

Revision ID: 0001
Revises:
Create Date: 2026-12-05
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0001"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "patients",
        sa.Column("patient_id", sa.String(64), primary_key=True),
        sa.Column("display_name", sa.String(200), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_table(
        "documents",
        sa.Column("document_id", sa.String(64), primary_key=True),
        sa.Column(
            "patient_id",
            sa.String(64),
            sa.ForeignKey("patients.patient_id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("filename", sa.String(255), nullable=False),
        sa.Column("file_type", sa.String(16), nullable=False),
        sa.Column("source_type", sa.String(32), nullable=False),
        sa.Column("sha256", sa.String(64), nullable=False),
        sa.Column("size_bytes", sa.Integer, nullable=False),
        sa.Column("page_count", sa.Integer, nullable=False),
        sa.Column("observation_date", sa.Date, nullable=True),
        sa.Column("date_source", sa.String(32), nullable=False),
        sa.Column("report_patient_ids", sa.JSON, nullable=False),
        sa.Column("warnings", sa.JSON, nullable=False),
        sa.Column("status_counts", sa.JSON, nullable=False),
        sa.Column("uploaded_at", sa.DateTime(timezone=True), nullable=False),
        sa.UniqueConstraint("patient_id", "sha256", name="uq_documents_patient_sha256"),
    )
    op.create_index("ix_documents_patient_id", "documents", ["patient_id"])
    op.create_table(
        "observations",
        sa.Column("observation_id", sa.String(64), primary_key=True),
        sa.Column(
            "document_id",
            sa.String(64),
            sa.ForeignKey("documents.document_id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column(
            "patient_id",
            sa.String(64),
            sa.ForeignKey("patients.patient_id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("test_name_original", sa.String(200), nullable=False),
        sa.Column("test_name_normalized", sa.String(64), nullable=True),
        sa.Column("value", sa.Float, nullable=True),
        sa.Column("value_operator", sa.String(2), nullable=True),
        sa.Column("value_text", sa.String(200), nullable=True),
        sa.Column("value_raw", sa.String(100), nullable=False),
        sa.Column("abnormal_flag_as_printed", sa.String(1), nullable=True),
        sa.Column("unit", sa.String(50), nullable=True),
        sa.Column("normalized_unit", sa.String(50), nullable=True),
        sa.Column("reference_low", sa.Float, nullable=True),
        sa.Column("reference_high", sa.Float, nullable=True),
        sa.Column("reference_text", sa.String(200), nullable=True),
        sa.Column("observation_date", sa.Date, nullable=True),
        sa.Column("date_source", sa.String(32), nullable=False),
        sa.Column("source_page", sa.Integer, nullable=False),
        sa.Column("source_line_number", sa.Integer, nullable=False),
        sa.Column("evidence_snippet", sa.Text, nullable=False),
        sa.Column("extraction_method", sa.String(16), nullable=False),
        sa.Column("ocr_confidence", sa.Float, nullable=True),
        sa.Column("flags", sa.JSON, nullable=False),
        sa.Column("validation_status", sa.String(16), nullable=False),
    )
    op.create_index("ix_observations_document_id", "observations", ["document_id"])
    op.create_index("ix_observations_patient_id", "observations", ["patient_id"])
    op.create_index("ix_observations_validation_status", "observations", ["validation_status"])
    op.create_index(
        "ix_observations_patient_test_date",
        "observations",
        ["patient_id", "test_name_normalized", "observation_date"],
    )


def downgrade() -> None:
    op.drop_table("observations")
    op.drop_table("documents")
    op.drop_table("patients")
