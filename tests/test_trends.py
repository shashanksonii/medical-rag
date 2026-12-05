"""Milestone 5: descriptive trends."""

from __future__ import annotations

import itertools
from datetime import date

import pytest

from app.database import InMemoryRepository
from app.extraction.schemas import Observation, ValidationStatus
from app.longitudinal import Direction, RangePattern, RangeStatus, analyse_patient, analyse_series
from app.synthetic.histories import seed_repository

_COUNTER = itertools.count(1)


def obs(
    value,
    day,
    *,
    flag=None,
    low=12.0,
    high=16.0,
    unit="g/dL",
    op=None,
    text=None,
    status=ValidationStatus.VALID,
    test="hemoglobin",
    pid="P1",
):
    n = next(_COUNTER)
    return Observation(
        observation_id=f"O{n}",
        patient_id=pid,
        document_id=f"D{n}",
        test_name_original=test,
        test_name_normalized=test,
        value=value,
        value_operator=op,
        value_text=text,
        value_raw=str(value),
        abnormal_flag_as_printed=flag,
        unit=unit,
        normalized_unit=unit,
        reference_low=low,
        reference_high=high,
        observation_date=day,
        source_page=1,
        source_line_number=1,
        evidence_snippet="x",
        extraction_method="pdf_text",
        validation_status=status,
    )


D = [date(2025, m, 1) for m in range(1, 13)]


@pytest.mark.parametrize(
    "values, expected",
    [
        ([10.0, 11.0, 12.0], Direction.INCREASING),
        ([12.0, 11.0, 10.0], Direction.DECREASING),
        ([10.0, 10.2, 10.1], Direction.STABLE),  # all steps within 5% of 10
        ([10.0, 14.0, 10.3], Direction.FLUCTUATING),
        ([10.0], Direction.INSUFFICIENT_DATA),
    ],
)
def test_direction(values, expected):
    trend = analyse_series("hemoglobin", [obs(v, D[i]) for i, v in enumerate(values)])
    assert trend.direction is expected


def test_change_and_extremes():
    trend = analyse_series("hemoglobin", [obs(v, D[i]) for i, v in enumerate([10, 13, 12])])
    assert trend.absolute_change == 2
    assert trend.percent_change == 20.0
    assert trend.minimum.value == 10 and trend.maximum.value == 13
    assert trend.first.observation_date == D[0] and trend.latest.observation_date == D[2]


def test_input_order_does_not_matter():
    items = [obs(12, D[2]), obs(10, D[0]), obs(11, D[1])]
    assert [p.value for p in analyse_series("hemoglobin", items).points] == [10, 11, 12]


@pytest.mark.parametrize(
    "values, flags, expected",
    [
        ([13, 14], [None, None], RangePattern.WITHIN_RANGE),
        ([13, 18], [None, None], RangePattern.NEWLY_OUTSIDE_RANGE),
        ([17, 18], [None, None], RangePattern.REPEATEDLY_OUTSIDE_RANGE),
        ([10, 13], ["L", None], RangePattern.RETURNED_TO_RANGE),
        ([18], [None], RangePattern.SINGLE_OUTSIDE_RANGE),
    ],
)
def test_range_patterns(values, flags, expected):
    items = [obs(v, D[i], flag=f) for i, (v, f) in enumerate(zip(values, flags, strict=True))]
    assert analyse_series("hemoglobin", items).range_pattern is expected


def test_printed_flag_wins_and_no_range_is_unknown():
    assert (
        analyse_series("t", [obs(13, D[0], flag="H")]).points[0].range_status is RangeStatus.ABOVE
    )
    no_range = analyse_series("t", [obs(13, D[0], low=None, high=None)])
    assert no_range.points[0].range_status is RangeStatus.UNKNOWN
    assert no_range.range_pattern is RangePattern.UNKNOWN
    one_sided = analyse_series("t", [obs(6.1, D[0], low=None, high=5.7)])
    assert one_sided.points[0].range_status is RangeStatus.ABOVE


def test_censored_values_are_not_used_for_direction():
    items = [obs(5, D[0], op="<", low=None, high=None), obs(8, D[1]), obs(9, D[2])]
    trend = analyse_series("crp", items)
    assert trend.points[0].range_status is RangeStatus.UNKNOWN
    assert trend.n_points == 2 and trend.first.value == 8
    assert any("censored" in note for note in trend.notes)


def test_textual_results():
    items = [
        obs(None, D[0], text="Negative", low=None, high=None),
        obs(None, D[1], text="Negative", low=None, high=None),
    ]
    trend = analyse_series("hbsag", items)
    assert trend.direction is Direction.NOT_NUMERIC and "Negative" in trend.summary


def test_only_valid_dated_observations_are_used():
    items = [
        obs(10, D[0]),
        obs(30, D[1], status=ValidationStatus.NEEDS_REVIEW),
        obs(50, None),
        obs(11, D[2]),
    ]
    result = analyse_patient("P1", items)
    (trend,) = result.trends
    assert [p.value for p in trend.points] == [10, 11]
    assert result.excluded_not_valid == 1 and result.excluded_undated == 1


def test_units_are_never_mixed_or_converted():
    items = [
        obs(100, D[0], unit="mg/dL", low=70, high=99, test="glucose"),
        obs(5.6, D[1], unit="mmol/L", low=3.9, high=5.5, test="glucose"),
    ]
    result = analyse_patient("P1", items)
    assert len(result.trends) == 2
    assert all(t.direction is Direction.INSUFFICIENT_DATA for t in result.trends)
    assert all(any("not converted" in n for n in t.notes) for t in result.trends)


def test_other_patients_data_is_rejected():
    with pytest.raises(ValueError):
        analyse_patient("P1", [obs(10, D[0], pid="P2")])


def test_synthetic_patients_end_to_end():
    repo = InMemoryRepository()
    seed_repository(repo)

    def trend(pid, test):
        result = analyse_patient(pid, repo.list_observations(pid))
        return next(t for t in result.trends if t.test_name == test)

    hb = trend("P101", "hemoglobin")
    assert hb.direction is Direction.INCREASING and hb.n_points == 4
    assert [p.range_status for p in hb.points][:2] == [RangeStatus.BELOW, RangeStatus.BELOW]
    assert trend("P102", "hba1c").range_pattern is RangePattern.REPEATEDLY_OUTSIDE_RANGE
    tsh = trend("P103", "tsh")
    assert tsh.direction is Direction.FLUCTUATING
    assert tsh.range_pattern is RangePattern.RETURNED_TO_RANGE
    assert trend("P103", "creatinine").direction is Direction.STABLE
    assert trend("P103", "vitamin_d").range_pattern is RangePattern.REPEATEDLY_OUTSIDE_RANGE
    p104 = analyse_patient("P104", repo.list_observations("P104"))
    assert all(t.direction is Direction.INSUFFICIENT_DATA for t in p104.trends)
    assert p104.excluded_not_valid == 1  # the undated report, stored as needs_review
    assert "not a diagnosis" in p104.disclaimer


def test_summary_is_descriptive():
    trend = analyse_series("hemoglobin", [obs(10.8, D[0], flag="L"), obs(13.2, D[5])])
    assert "10.8 g/dL" in trend.summary and "13.2 g/dL" in trend.summary
    assert "back within" in trend.summary
