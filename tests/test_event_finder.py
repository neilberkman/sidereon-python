"""Events of a function of the caller."""

import math

import pytest
import sidereon as s

FINDER = s.EventFinder(0.0, 7.0, 0.5, 1e-9)


def test_crossings():
    rising, falling, again = FINDER.find_crossings(
        lambda time: math.sin(time + 0.1), 0.5
    )
    assert again.time_seconds - rising.time_seconds == pytest.approx(math.tau)
    assert rising.direction == s.CrossingDirection.RISING
    assert falling.direction == s.CrossingDirection.FALLING
    assert rising.time_seconds == pytest.approx(math.pi / 6 - 0.1, abs=1e-9)
    assert falling.time_seconds == pytest.approx(5 * math.pi / 6 - 0.1, abs=1e-9)
    assert rising.value == pytest.approx(0.5, abs=1e-9)
    assert rising.threshold == 0.5


def test_extrema():
    high, low = FINDER.find_extrema(math.sin)
    assert (high.kind, low.kind) == (s.ExtremumKind.MAXIMUM, s.ExtremumKind.MINIMUM)
    assert high.time_seconds == pytest.approx(math.pi / 2, abs=1e-6)
    assert low.time_seconds == pytest.approx(3 * math.pi / 2, abs=1e-6)
    assert (high.value, low.value) == pytest.approx((1.0, -1.0))


def test_state_changes():
    on, off = FINDER.find_state_changes(lambda time: 1.25 <= time < 3.6)
    assert (on.previous_state, on.next_state) == (False, True)
    assert (off.previous_state, off.next_state) == (True, False)
    assert on.time_seconds == pytest.approx(1.25, abs=1e-9)
    assert off.time_seconds == pytest.approx(3.6, abs=1e-9)
    assert repr(on).endswith("previous_state=False, next_state=True)")


def test_a_window_of_one_instant_and_wrong_windows():
    assert s.EventFinder(1.0, 1.0, 1.0, 1e-3).find_crossings(math.sin, 0.0) == []
    for window in (
        (1.0, 0.0, 1.0, 1e-3),
        (0.0, 1.0, 0.0, 1e-3),
        (0.0, 1.0, 1.0, 0.0),
        (0.0, math.nan, 1.0, 1e-3),
    ):
        with pytest.raises(ValueError):
            s.EventFinder(*window)


def test_what_the_function_raises():
    calls = []

    def fail(time):
        calls.append(time)
        if len(calls) == 3:
            raise KeyError("third")
        return time - 10.0

    searches = (
        lambda: FINDER.find_crossings(fail, 0.0),
        lambda: FINDER.find_extrema(fail),
        lambda: FINDER.find_state_changes(lambda time: fail(time) > 0),
        lambda: s.bisect_crossing(lambda time: fail(time) + 9.0, 0.0, 7.0, 1e-9),
        lambda: s.bisect_crossing_by_iterations(
            lambda time: fail(time) + 9.0, 0.0, 7.0, 40
        ),
    )
    for search in searches:
        calls.clear()
        with pytest.raises(KeyError, match="third"):
            search()
        assert len(calls) == 3


def test_what_the_function_returns():
    with pytest.raises(TypeError):
        FINDER.find_crossings(lambda time: "high", 0.0)
    with pytest.raises(TypeError):
        FINDER.find_state_changes(lambda time: 1.0)
    with pytest.raises(ValueError, match="finite"):
        FINDER.find_crossings(lambda time: math.nan, 0.0)
    with pytest.raises(TypeError, match="callable"):
        FINDER.find_extrema(1.0)
    with pytest.raises(ValueError, match="threshold"):
        FINDER.find_crossings(math.sin, math.inf)


def test_bisection():
    root = math.sqrt(2.0)
    assert s.bisect_crossing(lambda x: x * x - 2.0, 0.0, 2.0, 1e-12) == pytest.approx(
        root, abs=1e-12
    )
    assert abs(s.bisect_crossing(lambda x: 2.0 - x * x, 0.0, 2.0, 0.0) - root) < 1e-15
    assert s.bisect_crossing_by_iterations(lambda x: x - 0.3, 0.0, 1.0, 0) == 0.5
    assert s.bisect_crossing_by_iterations(lambda x: x - 0.3, 0.0, 1.0, 2) == 0.375
    for arguments in (
        (math.cos, 0.0, 1.0, 1e-3),
        (math.sin, 1.0, -1.0, 1e-3),
        (math.sin, -1.0, 1.0, -1e-3),
        (math.sin, -math.inf, 1.0, 1e-3),
        (lambda x: math.nan, -1.0, 1.0, 1e-3),
    ):
        with pytest.raises(ValueError):
            s.bisect_crossing(*arguments)


def test_sign_change():
    assert s.sign_change_bracketed(-1.0, 2.0)
    assert s.sign_change_bracketed(-1.0, 0.0)
    assert not s.sign_change_bracketed(0.0, 2.0)
    with pytest.raises(ValueError):
        s.sign_change_bracketed(math.nan, 1.0)
