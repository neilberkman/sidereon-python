"""An empty selection is refused where None selects all."""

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


@pytest.mark.parametrize(
    "geometry",
    [
        lambda systems: s.visible(sp3(), STATION, _time(), 5.0, systems),
        lambda systems: s.visibility_series(
            sp3(), STATION, _time(), _time() + 300.0, 300, 5.0, systems
        ),
        lambda systems: s.passes(
            sp3(), STATION, _time(), _time() + 1800.0, 300, 5.0, systems
        ),
    ],
)
def test_the_geometry_functions_refuse_an_empty_list_of_systems(geometry):
    with pytest.raises(ValueError, match="^systems must not be empty"):
        geometry([])
    assert geometry(None)


@pytest.mark.parametrize("solve", [s.spp_inputs_from_rinex_obs, None])
def test_the_epochs_of_a_file_take_every_satellite_without_a_list(solve):
    solve = solve or s.solve_spp_from_rinex_obs
    obs, nav = observations(OBS), navigation(GAL)
    with pytest.raises(ValueError, match="^satellites must not be empty"):
        s.RinexSppOptions(obs, satellites=[])
    assert solve(nav, obs, s.RinexSppOptions(obs, satellites=None))


def test_the_epochs_of_a_message_take_every_satellite_without_a_list():
    def assemble(satellites):
        options = s.RinexSppOptions(
            signal_policy=s.SignalPolicy.default_for(3.05), satellites=satellites
        )
        time = START, s.ObsEpochTime(2020, 6, 25)
        return s.spp_inputs_from_rtcm_msm(
            navigation(GAL), [_galileo_msm(1, 5)], options, lambda *_: time
        )

    with pytest.raises(ValueError, match="^satellites must not be empty"):
        assemble([])
    assert len(assemble(None)) == 1


@pytest.mark.parametrize("rows", ["observation_values", "carrier_phase_rows"])
def test_an_observation_filter_refuses_an_empty_list(rows):
    read = getattr(observations(OBS), rows)
    with pytest.raises(ValueError, match="^entries must not be empty"):
        s.ObservationFilter([])
    everything = set(read(0).satellites)
    assert set(read(0, s.ObservationFilter(None)).satellites) == everything
    assert set(read(0, s.ObservationFilter.all()).satellites) == everything
    gps = read(0, s.ObservationFilter([(s.GnssSystem.GPS, [])])).satellites
    assert set(gps) == {name for name in everything if name[0] == "G"}


def test_a_signal_policy_refuses_an_empty_list():
    with pytest.raises(ValueError, match="^entries must not be empty"):
        s.SignalPolicy([])
    assert observations(OBS).pseudoranges(0, None).satellites


def test_a_static_epoch_refuses_empty_weights():
    rows = [s.SppObservation("G01", 2.2e7)]
    config = s.SppConfig(rows, _time(), 0.0, 177.0, [0.0] * 4)
    with pytest.raises(ValueError, match="^weights must not be empty"):
        s.StaticEpoch(config, [])
    assert s.StaticEpoch(config, None).weights is None
    assert s.StaticEpoch(config, [2.0]).weights == [2.0]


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
def test_an_event_search_refuses_an_empty_selection(examine):
    choose = s.SatelliteSelection.satellites
    with pytest.raises(ValueError, match="^satellites must not be empty"):
        choose([])
    assert list(examine(choose(["G05"])).satellites) == ["G05"]


def test_relative_positioning_refuses_an_empty_list_of_systems():
    path = Path(CORE_FIXTURES) / "rtk" / "relpos" / "wtzz_static.json"
    fixture = json.loads(path.read_text())
    record = fixture["epochs"][0]

    def update(systems):
        options = _options("wtzz_static", fixture, systems=systems)
        solver = s.RtklibRelpos(options)
        assert solver.update(_epoch(record))
        return solver.status

    with pytest.raises(ValueError, match="^systems must not be empty"):
        update([])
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
    for entries in (None, codes, [(s.GnssSystem.GPS, [])]):
        kept = s.ObservationFilter(entries)
        assert kept.entries == entries
    assert s.ObservationFilter.all().entries is None


def test_a_signal_policy_without_entries_is_the_default_for_the_file():
    default = s.SignalPolicy()
    assert default.entries is None
    assert s.SignalPolicy(None).entries is None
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
    changed = default.with_override(s.GnssSystem.GPS, ["C1W"])
    assert changed.entries == [(s.GnssSystem.GPS, ["C1W"])]
    kept = [row for row in omitted if row[0][0] != "G"]
    assert [row for row in rows(changed) if row[0][0] != "G"] == kept
    assert s.SignalPolicy.rtcm_default().entries
    s.RinexSppOptions(signal_policy=default)
    s.RinexSppOptions()


@pytest.mark.parametrize(
    ("entries", "message"),
    [
        ([(s.GnssSystem.GPS, [])], "Gps"),
        ([(s.GnssSystem.GPS, ["L1C"])], "L1C"),
        ([(s.GnssSystem.GPS, ["C1C", "C1C"])], "twice"),
        ([(s.GnssSystem.GPS, ["C1C"]), (s.GnssSystem.GPS, ["C1W"])], "twice"),
    ],
    ids=["empty", "no_pseudorange", "code_twice", "system_twice"],
)
def test_a_signal_policy_refuses_lists_that_state_nothing_clear(entries, message):
    with pytest.raises(ValueError, match=message):
        s.SignalPolicy(entries)


def test_an_empty_list_of_available_issues_has_no_issue():
    target = datetime.datetime(2026, 7, 14, 12, 0)
    newest = data.ops_ultra_sp3("igs_ult", target)
    listed = [(newest.date, newest.issue)]
    assert data.ops_ultra_sp3("igs_ult", target, available_issues=None) == newest
    assert data.ops_ultra_sp3("igs_ult", target, available_issues=listed) == newest
    with pytest.raises(data.UnsupportedProduct, match="no available ultra issue"):
        data.ops_ultra_sp3("igs_ult", target, available_issues=[])
