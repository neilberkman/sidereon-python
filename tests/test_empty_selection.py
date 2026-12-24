"""An empty list of satellites or systems selects nothing; None selects all."""

import datetime
import json
from pathlib import Path

import numpy as np
import pytest
import sidereon as s
from _helpers import CORE_FIXTURES
from sidereon import data
from test_nequick_arithmetic import OBS, navigation, observations, sp3
from test_reference_models import _galileo_msm
from test_relpos import _epoch, _options

GAL = "GAL    2.8250e+01"
START = 646_228_800.0
STATION = np.array([3_582_105.0, 532_589.0, 5_232_754.0])


@pytest.mark.parametrize("name", ["satellites", "systems"])
@pytest.mark.parametrize(
    "dop",
    [
        lambda **kept: s.gnss_dop_at_epoch(sp3(), STATION, _time(), **kept),
        lambda **kept: s.gnss_dop_series(sp3(), STATION, np.array([_time()]), **kept),
        lambda **kept: s.gnss_dop_series_uniform(
            sp3(), STATION, _time(), _time() + 300.0, 300, **kept
        ),
    ],
)
def test_dilution_of_precision_refuses_an_empty_selection(dop, name):
    with pytest.raises(ValueError, match=f"^{name} must not be empty"):
        dop(**{name: []})
    assert dop(**{name: None})


def _time():
    return float(sp3().epochs_j2000_seconds[80])


def test_visible_shows_no_satellite_of_no_system():
    assert s.visible(sp3(), STATION, _time(), 5.0, []) == []
    assert s.visible(sp3(), STATION, _time(), 5.0, None)


def test_visibility_series_counts_no_satellite_of_no_system():
    def counts(systems):
        end = _time() + 300.0
        rows = s.visibility_series(sp3(), STATION, _time(), end, 300, 5.0, systems)
        return [row.n_visible for row in rows]

    assert counts([]) == [0, 0]
    assert min(counts(None)) > 0


def test_passes_has_no_pass_of_no_system():
    end = _time() + 1800.0
    assert s.passes(sp3(), STATION, _time(), end, 300, 5.0, []) == []
    assert s.passes(sp3(), STATION, _time(), end, 300, 5.0, None)


@pytest.mark.parametrize("solve", [s.spp_inputs_from_rinex_obs, None])
def test_no_epoch_is_assembled_from_no_satellite(solve):
    solve = solve or s.solve_spp_from_rinex_obs
    obs, nav = observations(OBS), navigation(GAL)
    assert solve(nav, obs, s.RinexSppOptions(obs, satellites=[])) == []
    assert solve(nav, obs, s.RinexSppOptions(obs, satellites=None))


def test_no_epoch_is_assembled_from_no_satellite_of_a_message():
    def assemble(satellites):
        options = s.RinexSppOptions(
            signal_policy=s.SignalPolicy.default_for(3.05), satellites=satellites
        )
        time = START, s.ObsEpochTime(2020, 6, 25)
        return s.spp_inputs_from_rtcm_msm(
            navigation(GAL), [_galileo_msm(1, 5)], options, lambda *_: time
        )

    assert assemble([]) == []
    assert len(assemble(None)) == 1


@pytest.mark.parametrize("rows", ["observation_values", "carrier_phase_rows"])
def test_an_observation_filter_of_no_system_has_no_row(rows):
    read = getattr(observations(OBS), rows)
    assert read(0, s.ObservationFilter([])).satellites == []
    with pytest.raises(ValueError):
        read(10**6, s.ObservationFilter([]))
    everything = set(read(0).satellites)
    assert set(read(0, s.ObservationFilter(None)).satellites) == everything
    assert set(read(0, s.ObservationFilter.all()).satellites) == everything
    gps = read(0, s.ObservationFilter([(s.GnssSystem.GPS, [])])).satellites
    assert set(gps) == {name for name in everything if name[0] == "G"}


def test_a_signal_policy_of_no_system_has_no_pseudorange():
    obs, nav = observations(OBS), navigation(GAL)
    policy = s.SignalPolicy([])
    assert obs.pseudoranges(0, policy).satellites == []
    assert obs.pseudoranges(0, None).satellites
    options = s.RinexSppOptions(obs, signal_policy=policy)
    assert s.spp_inputs_from_rinex_obs(nav, obs, options) == []


def test_a_merge_refuses_an_empty_list_of_systems():
    with pytest.raises(ValueError, match="^systems must not be empty"):
        s.Sp3MergeOptions(systems=[])
    assert s.Sp3MergeOptions(systems=None).systems is None


@pytest.mark.parametrize(
    "fetch",
    [
        data.fetch_merged_sp3,
        lambda *args, **kept: data.fetch_merged_sp3_file(*args, "out.sp3", **kept),
    ],
)
def test_a_merged_fetch_refuses_an_empty_list_of_systems(fetch, tmp_path):
    day = datetime.date(2020, 6, 25)
    kept = {"offline": True, "cache_dir": tmp_path}
    with pytest.raises(ValueError, match="^systems must not be empty"):
        fetch(day, ["cod"], systems=[], **kept)
    with pytest.raises(data.NoProducts):
        fetch(day, ["cod"], systems=None, **kept)


@pytest.mark.parametrize(
    "examine",
    [
        lambda chosen: s.sp3_orbit_events(
            [sp3()], s.Sp3OrbitEventOptions(satellites=chosen)
        ),
        lambda chosen: s.sp3_clock_events(
            [sp3()], s.ClockJumpOptions(satellites=chosen)
        ),
        lambda chosen: s.broadcast_events(
            navigation(GAL), s.BroadcastEventOptions(satellites=chosen)
        ),
    ],
)
def test_events_of_no_satellite_are_empty(examine):
    choose = s.SatelliteSelection.satellites
    assert dict(examine(choose([])).satellites) == {}
    assert list(examine(choose(["G05"])).satellites) == ["G05"]


def test_relative_positioning_uses_no_satellite_of_no_system():
    path = Path(CORE_FIXTURES) / "rtk" / "relpos" / "wtzz_static.json"
    fixture = json.loads(path.read_text())
    record = fixture["epochs"][0]

    def update(systems):
        options = _options("wtzz_static", fixture, systems=systems)
        solver = s.RtklibRelpos(options)
        assert solver.update(_epoch(record))
        return solver.status

    assert update([]) == s.RelposStatus.NONE
    assert update([s.GnssSystem.GPS]) == s.RelposStatus.FLOAT


@pytest.mark.parametrize("validity", ["", "_with_validity"])
@pytest.mark.parametrize(
    ("fit", "source"),
    [
        ("fit_sp3_precise_orbits", sp3),
        ("fit_sp3_ecef_precise_orbits", sp3),
        ("fit_precise_ephemeris_sample_orbits", list),
        ("fit_precise_ephemeris_state_sample_orbits", list),
    ],
)
def test_an_orbit_fit_refuses_an_empty_selection(fit, source, validity):
    with pytest.raises(ValueError, match="^no satellites selected"):
        getattr(s, fit + validity)(source(), [])


def test_no_state_is_sampled_for_no_satellite():
    end = _time() + 300.0
    assert s.ephemeris_sample(sp3(), [], _time(), end, 300.0) == []
    batch = s.observable_states_at_j2000_s(sp3(), [], np.array([]))
    assert len(batch.positions_ecef_m) == 0
    batch = s.observable_states_at_shared_j2000_s(sp3(), [], _time())
    assert len(batch.positions_ecef_m) == 0


def test_a_broadcast_comparison_of_no_satellite_is_empty():
    nav, end = navigation(GAL), _time() + 300.0
    epochs = [_time(), end]
    days, seconds = divmod(_time() + 43_200.0, 86_400.0)
    anchor = 2_451_544.5 + days, seconds / 86_400.0
    for report in (
        s.broadcast_comparison(nav, sp3(), [], epochs, 300.0),
        s.broadcast_comparison_window(nav, sp3(), [], *epochs, *anchor, 300.0),
    ):
        assert report.overall.count == 0
        assert report.per_satellite == []


@pytest.mark.parametrize("assess", [s.assess_prediction, s.prediction_continuity])
def test_a_prediction_of_no_satellite_has_no_row(assess):
    span = s.PredictionSpan(_time(), _time() + 900.0, 900.0)
    assert assess(sp3(), sp3(), [], span).per_satellite == []


def test_an_orbit_score_of_no_satellite_scores_no_epoch():
    options = s.OrbitScoreOptions(
        [-1.0, 0.0, 1800.0],
        epochs=s.ScoreEpochs.instants(sp3().epoch_instants[:2]),
        triad=s.TriadVelocity.EARTH_FIXED,
        gaps=s.OrbitScoreGapPolicy.REFUSE,
    )
    source = s.PredictedSp3.with_cutoff(sp3(), sp3().epoch_instants[0])
    for score in (s.score_orbit, s.score_orbit_with_hermite_reference):
        assert score(source, sp3(), [], options).coverage.scored == 0


def test_a_filter_goes_back_into_its_constructor():
    codes = [(s.GnssSystem.GPS, ["C1C"])]
    for entries in (None, [], codes, [(s.GnssSystem.GPS, [])]):
        kept = s.ObservationFilter(entries)
        assert kept.entries == entries
    assert s.ObservationFilter.all().entries is None


def test_a_signal_policy_without_entries_is_the_default_for_the_file():
    default = s.SignalPolicy()
    assert default.entries is None
    assert s.SignalPolicy(None).entries is None
    assert s.SignalPolicy([]).entries == []
    stated = s.SignalPolicy.default_for(3.05)
    assert s.SignalPolicy(stated.entries).entries == stated.entries

    path = f"{CORE_FIXTURES}/obs/ESBC00DNK_R_20201770000_01D_30S_MO_trim.rnx"
    obs = s.load_rinex_obs(path)

    def rows(*policy):
        series = obs.pseudoranges(0, *policy)
        return list(zip(series.satellites, series.ranges_m))

    omitted = rows()
    assert omitted
    assert rows(default) == omitted
    assert rows(s.SignalPolicy.default_for(obs.header.version)) == omitted
    assert rows(s.SignalPolicy([])) == []
    with pytest.raises(ValueError, match="default_for"):
        default.with_override(s.GnssSystem.GPS, ["C1W"])
    with pytest.raises(ValueError, match="signal_policy with entries"):
        s.RinexSppOptions(signal_policy=default)
