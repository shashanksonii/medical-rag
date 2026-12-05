"""SQLAlchemy ORM tables (PostgreSQL; SQLite also works for local tests).

The Alembic migration in ``alembic/versions/0001_initial_schema.py`` creates exactly
these tables. Keep both in step when the schema changes.
"""

from __future__ import annotations

from datetime import date, datetime

from sqlalchemy import (
    JSON,
    Date,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


class Base(DeclarativeBase):
    pass


class PatientRow(Base):
    __tablename__ = "patients"

    patient_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    display_name: Mapped[str | None] = mapped_column(String(200))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))

    documents: Mapped[list[DocumentRow]] = relationship(
        back_populates="patient", cascade="all, delete-orphan"
    )


class DocumentRow(Base):
    __tablename__ = "documents"
    __table_args__ = (UniqueConstraint("patient_id", "sha256", name="uq_documents_patient_sha256"),)

    document_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    patient_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("patients.patient_id", ondelete="CASCADE"), index=True
    )
    filename: Mapped[str] = mapped_column(String(255))
    file_type: Mapped[str] = mapped_column(String(16))
    source_type: Mapped[str] = mapped_column(String(32))
    sha256: Mapped[str] = mapped_column(String(64))
    size_bytes: Mapped[int] = mapped_column(Integer)
    page_count: Mapped[int] = mapped_column(Integer)
    observation_date: Mapped[date | None] = mapped_column(Date)
    date_source: Mapped[str] = mapped_column(String(32))
    report_patient_ids: Mapped[list] = mapped_column(JSON, default=list)
    warnings: Mapped[list] = mapped_column(JSON, default=list)
    status_counts: Mapped[dict] = mapped_column(JSON, default=dict)
    uploaded_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))

    patient: Mapped[PatientRow] = relationship(back_populates="documents")
    observations: Mapped[list[ObservationRow]] = relationship(
        back_populates="document", cascade="all, delete-orphan"
    )


class ObservationRow(Base):
    __tablename__ = "observations"
    __table_args__ = (
        Index(
            "ix_observations_patient_test_date",
            "patient_id",
            "test_name_normalized",
            "observation_date",
        ),
    )

    observation_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    document_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("documents.document_id", ondelete="CASCADE"), index=True
    )
    # Stored again here (denormalised) so every observation query filters by patient
    # directly - patient isolation does not depend on a join being written correctly.
    patient_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("patients.patient_id", ondelete="CASCADE"), index=True
    )
    test_name_original: Mapped[str] = mapped_column(String(200))
    test_name_normalized: Mapped[str | None] = mapped_column(String(64))
    value: Mapped[float | None] = mapped_column(Float)
    value_operator: Mapped[str | None] = mapped_column(String(2))
    value_text: Mapped[str | None] = mapped_column(String(200))
    value_raw: Mapped[str] = mapped_column(String(100))
    abnormal_flag_as_printed: Mapped[str | None] = mapped_column(String(1))
    unit: Mapped[str | None] = mapped_column(String(50))
    normalized_unit: Mapped[str | None] = mapped_column(String(50))
    reference_low: Mapped[float | None] = mapped_column(Float)
    reference_high: Mapped[float | None] = mapped_column(Float)
    reference_text: Mapped[str | None] = mapped_column(String(200))
    observation_date: Mapped[date | None] = mapped_column(Date)
    date_source: Mapped[str] = mapped_column(String(32))
    source_page: Mapped[int] = mapped_column(Integer)
    source_line_number: Mapped[int] = mapped_column(Integer)
    evidence_snippet: Mapped[str] = mapped_column(Text)
    extraction_method: Mapped[str] = mapped_column(String(16))
    ocr_confidence: Mapped[float | None] = mapped_column(Float)
    flags: Mapped[list] = mapped_column(JSON, default=list)
    validation_status: Mapped[str] = mapped_column(String(16), index=True)

    document: Mapped[DocumentRow] = relationship(back_populates="observations")
