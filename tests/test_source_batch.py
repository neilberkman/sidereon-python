"""`locate_source_batch` gives the rows that `locate_source` gives, bit for bit."""

import inspect

import numpy as np
import pytest
import sidereon as s
from _helpers import assert_views_cost_as_separate_arrays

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


def test_the_speed_of_a_sensor_the_loss_and_the_subproblem_are_used():
    slow = [*SENSORS[:4], s.Sensor(CORNERS[4], 300.0)]
    robust = {"loss": s.Loss.SOFT_L1, "f_scale_s": 5.0e-5}
    scipy = {**robust, "subproblem": s.TrustRegionSubproblem.SCIPY}
    cases = [
        (SENSORS, {}),
        (slow, {}),
        (SENSORS, robust),
        (SENSORS, scipy),
        (slow, scipy),
    ]
    found = []
    for sensors, changes in cases:
        chosen = options(**changes)
        rows = assert_rows_are_single_calls(sensors, mixed_events(), SPEED, chosen)
        found.append([batch_row(row) for row in rows])
    # Each of them changes the rows.
    assert all(a != b for i, a in enumerate(found) for b in found[:i])


def test_three_dimensions():
    corners = np.array(
        [[0, 0, 0], [1200, 0, 10], [0, 900, 30], [15, 0, 700], [1100, 800, 600.0]]
    )
    events = [
        np.linalg.norm(corners - [320.0 + 9.0 * i, 260.0, 180.0], axis=1) / SPEED
        for i in range(6)
    ]
    events[2] = events[2][:3]
    sensors = [s.Sensor(corner) for corner in corners]
    rows = assert_rows_are_single_calls(sensors, events, SPEED, options())
    assert [i for i, row in enumerate(rows) if not row.is_ok] == [2]


def layouts(values):
    """``values`` in arrays that are not contiguous."""
    packed = np.zeros(len(values), dtype=[("flag", "u1"), ("value", "f8")])
    packed["value"] = values
    table = np.zeros((len(values), 3))
    table[:, 1] = values
    arrays = [
        np.repeat(values, 2)[::2],
        np.array(values)[::-1].copy()[::-1],
        table[:, 1],
        packed["value"],
    ]
    assert not any(array.flags.c_contiguous for array in arrays)
    assert all(np.array_equal(array, values) for array in arrays)
    return arrays


def test_arrays_that_are_not_contiguous():
    times = good_events(1)[0]
    located = bits(s.locate_source(SENSORS, times, SPEED))
    seed = bits(s.closed_form_initial_guess(SENSORS, times, SPEED))
    for array in layouts(times):
        assert bits(s.locate_source(SENSORS, array, SPEED)) == located
        assert batch_row(s.locate_source_batch(SENSORS, [array], SPEED)[0]) == located
        assert bits(s.closed_form_initial_guess(SENSORS, array, SPEED)) == seed
    source = np.array([37.0, 281.0])
    dop = bits(s.source_dop(SENSORS, source, SPEED))
    crlb = bits(s.source_crlb(SENSORS, source, SPEED, 1.0e-4))
    for array in layouts(source):
        assert bits(s.source_dop(SENSORS, array, SPEED)) == dop
        assert bits(s.source_crlb(SENSORS, array, SPEED, 1.0e-4)) == crlb


def test_the_rows_of_one_array_cost_as_much_as_separate_arrays():
    def call(events):
        # Nothing is solved at speed 0.
        rows = s.locate_source_batch(SENSORS, events, 0.0, parallel=False)
        assert len(rows) == 20_000

    events = np.random.default_rng(1).random((20_000, 5))
    assert_views_cost_as_separate_arrays(call, events, [row.copy() for row in events])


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
