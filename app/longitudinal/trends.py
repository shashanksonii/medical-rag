"""Descriptive trend analysis over a patient's stored observations.

Rules (documented in docs/MILESTONES.md):

* Only ``valid`` observations with a date are used (others are counted, never used).
* A series is one test in one unit. Different units are kept apart and noted - values
  are never converted.
* Position relative to range uses the laboratory's printed H/L flag first, then the
  printed reference range. No range is ever invented; without one the status is unknown.
* Censored values such as "<5" are shown but not used to compute direction or change.
* Direction: changes smaller than ``stable_tolerance`` x |first value| are ignored as
  noise. If the remaining step-to-step changes go both up and down the series is
  "fluctuating"; otherwise the net change decides increasing/decreasing/stable.
* Fewer than two usable values -> "insufficient_data". Nothing is extrapolated.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable

from app.extraction.schemas import Observation, ValidationStatus
from app.longitudinal.schemas import (
    Direction,
    PatientTrends,
    RangePattern,
    RangeStatus,
    TestTrend,
    TrendPoint,
)

DEFAULT_STABLE_TOLERANCE = 0.05


def range_status(obs: Observation) -> RangeStatus:
    if obs.value is None:
        return RangeStatus.UNKNOWN
    if obs.abnormal_flag_as_printed == "H":
        return RangeStatus.ABOVE
    if obs.abnormal_flag_as_printed == "L":
        return RangeStatus.BELOW
    if obs.value_operator is not None:
        return RangeStatus.UNKNOWN  # "<5" cannot be placed exactly
    low, high = obs.reference_low, obs.reference_high
    if low is None and high is None:
        return RangeStatus.UNKNOWN
    if low is not None and obs.value < low:
        return RangeStatus.BELOW
    if high is not None and obs.value > high:
        return RangeStatus.ABOVE
    return RangeStatus.WITHIN


def _point(obs: Observation) -> TrendPoint:
    assert obs.observation_date is not None
    return TrendPoint(
        observation_date=obs.observation_date,
        value=obs.value,
        value_operator=obs.value_operator,
        value_text=obs.value_text,
        unit=obs.normalized_unit or obs.unit,
        reference_low=obs.reference_low,
        reference_high=obs.reference_high,
        abnormal_flag_as_printed=obs.abnormal_flag_as_printed,
        range_status=range_status(obs),
        observation_id=obs.observation_id,
        document_id=obs.document_id,
        source_page=obs.source_page,
        source_line_number=obs.source_line_number,
    )


def _direction(values: list[float], tolerance: float) -> Direction:
    if len(values) < 2:
        return Direction.INSUFFICIENT_DATA
    threshold = tolerance * abs(values[0]) if values[0] != 0 else tolerance
    steps = [b - a for a, b in zip(values, values[1:], strict=False)]
    significant = [s for s in steps if abs(s) > threshold]
    if any(s > 0 for s in significant) and any(s < 0 for s in significant):
        return Direction.FLUCTUATING
    net = values[-1] - values[0]
    if abs(net) <= threshold:
        return Direction.STABLE
    return Direction.INCREASING if net > 0 else Direction.DECREASING


def _range_pattern(points: list[TrendPoint]) -> RangePattern:
    known = [p.range_status for p in points if p.range_status is not RangeStatus.UNKNOWN]
    if not known:
        return RangePattern.UNKNOWN
    latest = known[-1]
    outside = {RangeStatus.BELOW, RangeStatus.ABOVE}
    if len(known) == 1:
        return RangePattern.SINGLE_OUTSIDE_RANGE if latest in outside else RangePattern.WITHIN_RANGE
    previous = known[-2]
    if latest in outside:
        return (
            RangePattern.REPEATEDLY_OUTSIDE_RANGE
            if previous in outside
            else RangePattern.NEWLY_OUTSIDE_RANGE
        )
    return RangePattern.RETURNED_TO_RANGE if previous in outside else RangePattern.WITHIN_RANGE


def _fmt(value: float) -> str:
    return f"{value:g}"


def _describe(point: TrendPoint) -> str:
    if point.value is None:
        return f"{point.value_text} on {point.observation_date.isoformat()}"
    op = point.value_operator or ""
    unit = f" {point.unit}" if point.unit else ""
    return f"{op}{_fmt(point.value)}{unit} on {point.observation_date.isoformat()}"


_PATTERN_TEXT = {
    RangePattern.WITHIN_RANGE: "The latest value is within the printed reference range.",
    RangePattern.NEWLY_OUTSIDE_RANGE: (
        "The latest value is outside the printed reference range; the previous one was not."
    ),
    RangePattern.REPEATEDLY_OUTSIDE_RANGE: (
        "The latest value and the one before it are both outside the printed reference range."
    ),
    RangePattern.RETURNED_TO_RANGE: (
        "The latest value is back within the printed reference range after being outside it."
    ),
    RangePattern.SINGLE_OUTSIDE_RANGE: "The only value is outside the printed reference range.",
    RangePattern.UNKNOWN: "No printed reference range is available to compare with.",
}


def _summary(trend: TestTrend) -> str:
    name = trend.test_name.replace("_", " ")
    if trend.direction is Direction.NOT_NUMERIC:
        values = "; ".join(_describe(p) for p in trend.points)
        return f"{name}: textual results ({values})."
    if trend.direction is Direction.INSUFFICIENT_DATA:
        only = f" The only value is {_describe(trend.latest)}." if trend.latest else ""
        return (
            f"{name}: not enough dated values to describe a trend "
            f"({trend.n_points} measurement{'s' if trend.n_points != 1 else ''}).{only} "
            + _PATTERN_TEXT[trend.range_pattern]
        )
    assert trend.first and trend.latest and trend.minimum and trend.maximum
    verb = {
        Direction.INCREASING: "increased",
        Direction.DECREASING: "decreased",
        Direction.STABLE: "stayed about the same",
        Direction.FLUCTUATING: "went up and down",
    }[trend.direction]
    text = (
        f"{name} {verb} across {trend.n_points} measurements, from {_describe(trend.first)} "
        f"to {_describe(trend.latest)}"
    )
    if trend.direction is Direction.FLUCTUATING:
        text += f" (lowest {_describe(trend.minimum)}, highest {_describe(trend.maximum)})"
    return text + ". " + _PATTERN_TEXT[trend.range_pattern]


def analyse_series(
    test_name: str,
    observations: list[Observation],
    *,
    stable_tolerance: float = DEFAULT_STABLE_TOLERANCE,
) -> TestTrend:
    """Describe one test in one unit. Observations must be dated; order does not matter."""
    obs = sorted(
        observations, key=lambda o: (o.observation_date, o.document_id, o.source_line_number)
    )
    points = [_point(o) for o in obs]
    unit = points[0].unit if points else None
    notes: list[str] = []

    numeric = [p for p in points if p.value is not None]
    if points and not numeric:
        trend = TestTrend(
            test_name=test_name,
            unit=unit,
            points=points,
            direction=Direction.NOT_NUMERIC,
            range_pattern=RangePattern.UNKNOWN,
            n_points=len(points),
            first=points[0],
            latest=points[-1],
            summary="",
        )
        trend.summary = _summary(trend)
        return trend

    exact = [p for p in numeric if p.value_operator is None]
    if len(exact) < len(numeric):
        notes.append(
            f"{len(numeric) - len(exact)} censored value(s) such as '<5' are shown but not "
            "used for direction or change."
        )
    values = [p.value for p in exact]
    direction = _direction(values, stable_tolerance)
    trend = TestTrend(
        test_name=test_name,
        unit=unit,
        points=points,
        direction=direction,
        range_pattern=_range_pattern(points),
        n_points=len(exact),
        first=exact[0] if exact else None,
        latest=exact[-1] if exact else (points[-1] if points else None),
        minimum=min(exact, key=lambda p: p.value) if exact else None,
        maximum=max(exact, key=lambda p: p.value) if exact else None,
        notes=notes,
        summary="",
    )
    if direction is not Direction.INSUFFICIENT_DATA:
        change = values[-1] - values[0]
        trend.absolute_change = round(change, 6)
        if values[0] != 0:
            trend.percent_change = round(100 * change / abs(values[0]), 2)
    trend.summary = _summary(trend)
    return trend


def analyse_patient(
    patient_id: str,
    observations: Iterable[Observation],
    *,
    stable_tolerance: float = DEFAULT_STABLE_TOLERANCE,
    tests: Iterable[str] | None = None,
) -> PatientTrends:
    """Trends for every test (or the given tests) of one patient."""
    wanted = set(tests) if tests is not None else None
    series: dict[tuple[str, str | None], list[Observation]] = defaultdict(list)
    undated = not_valid = 0
    for obs in observations:
        if obs.patient_id != patient_id:
            raise ValueError("Observations from another patient were passed in.")
        if obs.test_name_normalized is None:
            continue
        if wanted is not None and obs.test_name_normalized not in wanted:
            continue
        if obs.validation_status is not ValidationStatus.VALID:
            not_valid += 1
            continue
        if obs.observation_date is None:
            undated += 1
            continue
        series[(obs.test_name_normalized, obs.normalized_unit or obs.unit)].append(obs)

    units_per_test: dict[str, int] = defaultdict(int)
    for test, _unit in series:
        units_per_test[test] += 1

    trends = []
    for (test, unit), items in sorted(series.items(), key=lambda kv: (kv[0][0], kv[0][1] or "")):
        trend = analyse_series(test, items, stable_tolerance=stable_tolerance)
        if units_per_test[test] > 1:
            trend.notes.append(
                f"This test was reported in more than one unit; values in {unit} are shown "
                "separately and were not converted."
            )
        trends.append(trend)
    return PatientTrends(
        patient_id=patient_id,
        trends=trends,
        excluded_undated=undated,
        excluded_not_valid=not_valid,
    )
