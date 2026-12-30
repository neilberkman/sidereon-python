"""`locate_source_batch` gives the rows that `locate_source` gives, bit for bit."""

import inspect

import numpy as np
import pytest
import sidereon as s

SPEED = 343.0
CORNERS = np.array(
    [[0.0, 0.0], [410.0, 5.0], [395.0, 300.0], [-10.0, 320.0], [180.0, 140.0]]
)
SENSORS = [s.Sensor(corner) for corner in CORNERS]
BAD = {
    3: "wrong length",
    9: "NaN",
    14: "empty",
    21: "overflow",
    28: "infinity",
    35: "one time too many",
}


def good_events(count=40):
    events = []
    for index in range(count):
        source = np.array([37.0 + 7.5 * index, 281.0 - 6.25 * index])
        times = 0.25 * index + np.linalg.norm(CORNERS - source, axis=1) / SPEED
        # Timing errors, so that the residuals are not zero.
        events.append(times + 1.0e-4 * np.sin(np.arange(5) + index))
    return events


def mixed_events():
    events = good_events()
    events[3] = events[3][:4]
    events[9][2] = np.nan
    events[14] = np.array([])
    events[21] = np.array([1.0e200, -1.0e200, 3.0e200, 0.0, 1.0])
    events[28][4] = np.inf
    events[35] = np.append(events[35], 1.0)
    return events


def bits(value):
    """Every public field of ``value``, with the bits of its numbers."""
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return np.float64(value).tobytes()
    if isinstance(value, np.ndarray):
        return value.dtype.str, value.shape, value.tobytes()
    if isinstance(value, list):
        return [bits(item) for item in value]
    kind = type(value)
    fields = [
        name
        for name in dir(kind)
        if not name.startswith("_") and inspect.isgetsetdescriptor(getattr(kind, name))
    ]
    return kind.__name__, repr(value), {n: bits(getattr(value, n)) for n in fields}


def single_row(sensors, times, speed, options):
    try:
        return bits(s.locate_source(sensors, times, speed, options))
    except s.SourceLocalizationError as error:
        return type(error), error.args


def batch_row(row):
    assert type(row) is s.SourceLocateBatchResult
    if row.is_ok:
        assert row.error is None
        assert bits(row.unwrap()) == bits(row.value)
        return bits(row.value)
    assert row.value is None
    with pytest.raises(s.SourceLocalizationError) as caught:
        row.unwrap()
    assert caught.value.args == row.error.args
    return type(row.error), row.error.args


def assert_rows_are_single_calls(sensors, events, speed, options):
    expected = [single_row(sensors, times, speed, options) for times in events]
    for choice in ({}, {"parallel": True}, {"parallel": False}):
        rows = s.locate_source_batch(sensors, events, speed, options, **choice)
        assert isinstance(rows, list)
        assert [batch_row(row) for row in rows] == expected
    return rows


def options(**changes):
    return s.SourceLocateOptions(timing_sigma_s=1.0e-4, **changes)


@pytest.mark.parametrize("influence", [True, False])
@pytest.mark.parametrize("mode", [s.SourceSolveMode.toa(), s.SourceSolveMode.tdoa(2)])
def test_rows_are_the_single_calls(mode, influence):
    chosen = options(mode=mode, include_influence=influence)
    rows = assert_rows_are_single_calls(SENSORS, mixed_events(), SPEED, chosen)
    assert {i for i, row in enumerate(rows) if not row.is_ok} == set(BAD)
    assert len({str(rows[i].error) for i in BAD}) >= 3
    assert all(bool(r.value.per_sensor_influence) is influence for r in rows if r.is_ok)


def test_without_options_the_defaults_are_those_of_the_single_call():
    rows = assert_rows_are_single_calls(SENSORS, mixed_events(), SPEED, None)
    assert rows[0].value.per_sensor_influence


@pytest.mark.parametrize(
    "layout",
    [
        np.ascontiguousarray,
        np.asfortranarray,
        lambda events: np.repeat(events, 2, axis=1)[:, ::2],
    ],
    ids=["rows", "columns", "strided"],
)
def test_a_2d_array_has_an_event_per_row(layout):
    events = good_events()
    events[9][2] = np.nan
    expected = [single_row(SENSORS, times, SPEED, None) for times in events]
    rows = s.locate_source_batch(SENSORS, layout(np.array(events)), SPEED)
    assert [batch_row(row) for row in rows] == expected
    assert [i for i, row in enumerate(rows) if not row.is_ok] == [9]


@pytest.mark.parametrize(
    ("sensors", "speed", "chosen"),
    [
        (SENSORS, SPEED, s.SourceLocateOptions(timing_sigma_s=-1.0)),
        (SENSORS, SPEED, options(mode=s.SourceSolveMode.tdoa(5))),
        (SENSORS, 0.0, None),
        (SENSORS[:2], SPEED, None),
        ([], SPEED, None),
    ],
    ids=["timing sigma", "reference sensor", "speed", "two sensors", "no sensors"],
)
def test_a_fault_of_the_shared_arguments_is_in_every_row(sensors, speed, chosen):
    events = [times[: len(sensors)] for times in good_events(6)]
    rows = assert_rows_are_single_calls(sensors, events, speed, chosen)
    assert len(rows) == 6
    assert not any(row.is_ok for row in rows)


@pytest.mark.parametrize("parallel", [True, False])
@pytest.mark.parametrize("events", [[], (), np.empty((0, 5))])
def test_no_events_give_no_rows(events, parallel):
    assert s.locate_source_batch(SENSORS, events, SPEED, parallel=parallel) == []
    assert s.locate_source_batch([], events, 0.0, parallel=parallel) == []


def test_arguments_that_cannot_be_read_fail_the_call():
    events = good_events(3)
    with pytest.raises(ValueError, match="f_scale_s"):
        s.locate_source_batch(SENSORS, events, SPEED, options(f_scale_s=2.0))
    for call in (s.locate_source, s.locate_source_batch):
        times = events[0] if call is s.locate_source else events
        with pytest.raises(TypeError):
            call(SENSORS, times, SPEED, {"timing_sigma_s": 1.0})
        with pytest.raises(TypeError):
            call(SENSORS, times, "fast")
        with pytest.raises(TypeError):
            call([[0.0, 0.0]], times, SPEED)
        with pytest.raises(TypeError):
            call(SENSORS, times, SPEED, unknown=1)
    for unreadable in (
        events[0],
        [events[0], [0.0] * 5],
        [events[0], events[1].astype(np.float32)],
        np.zeros((2, 2, 5)),
    ):
        with pytest.raises(TypeError):
            s.locate_source_batch(SENSORS, unreadable, SPEED)
    with pytest.raises(TypeError):
        s.locate_source_batch(SENSORS, events, SPEED, None, False)


def test_a_row_describes_itself():
    good, bad = s.locate_source_batch(SENSORS, mixed_events()[2:4], SPEED)
    assert repr(good) == f"SourceLocateBatchResult(ok=True, value={good.value!r})"
    assert repr(bad) == f'SourceLocateBatchResult(ok=False, error="{bad.error}")'
