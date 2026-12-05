"""Models for descriptive trends.

These describe how values changed; they never diagnose or interpret clinically.
"""

from __future__ import annotations

from datetime import date
from enum import Enum

from pydantic import BaseModel, Field


class RangeStatus(str, Enum):
    BELOW = "below"
    WITHIN = "within"
    ABOVE = "above"
    UNKNOWN = "unknown"  # no printed range or flag, or a censored value such as "<5"


class Direction(str, Enum):
    INCREASING = "increasing"
    DECREASING = "decreasing"
    STABLE = "stable"
    FLUCTUATING = "fluctuating"
    INSUFFICIENT_DATA = "insufficient_data"  # fewer than two usable dated values
    NOT_NUMERIC = "not_numeric"  # textual results such as "Negative"


class RangePattern(str, Enum):
    WITHIN_RANGE = "within_range"  # latest value within the printed range
    NEWLY_OUTSIDE_RANGE = "newly_outside_range"  # latest outside, previous within
    REPEATEDLY_OUTSIDE_RANGE = "repeatedly_outside_range"  # latest two or more outside
    RETURNED_TO_RANGE = "returned_to_range"  # latest within, previous outside
    SINGLE_OUTSIDE_RANGE = "single_outside_range"  # only one value, and it is outside
    UNKNOWN = "unknown"  # not enough range information


class TrendPoint(BaseModel):
    observation_date: date
    value: float | None
    value_operator: str | None = None
    value_text: str | None = None
    unit: str | None
    reference_low: float | None = None
    reference_high: float | None = None
    abnormal_flag_as_printed: str | None = None
    range_status: RangeStatus
    observation_id: str
    document_id: str
    source_page: int
    source_line_number: int


class TestTrend(BaseModel):
    test_name: str
    unit: str | None
    points: list[TrendPoint]
    direction: Direction
    range_pattern: RangePattern
    n_points: int
    first: TrendPoint | None = None
    latest: TrendPoint | None = None
    minimum: TrendPoint | None = None
    maximum: TrendPoint | None = None
    absolute_change: float | None = None
    percent_change: float | None = None
    notes: list[str] = Field(default_factory=list)
    summary: str


class PatientTrends(BaseModel):
    patient_id: str
    trends: list[TestTrend]
    excluded_undated: int = 0
    excluded_not_valid: int = 0
    disclaimer: str = (
        "Descriptive summary of recorded values only. It is not a diagnosis; "
        "please discuss results with a qualified clinician."
    )
