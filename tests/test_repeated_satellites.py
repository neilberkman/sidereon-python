"""A satellite that is named twice where a call takes each one once is refused."""

import math

import numpy as np
import pytest
import sidereon as s
import test_015_bindings as budget
import test_ppp as ppp
import test_qc as qc
import test_rtk as rtk
from test_empty_selection import START, STATION
from test_nequick_arithmetic import sp3
from test_ppp_kinematic import empty_epoch, source


def with_observations(epoch, observations):
    return s.PppEpoch(
        s.PppCivilDateTime(
            *(epoch["civil"][k] for k in ("year", "month", "day", "hour", "minute")),
            epoch["civil"]["second"],
        ),
        epoch["jd_whole"],
        epoch["jd_fraction"],
        epoch["t_rx_j2000_s"],
        observations,
    )


def ppp_rows(epoch):
    names = ("satellite_id", "ambiguity_id", "code_m", "phase_m")
    return [
        {name: row[name] for name in (*names, "freq1_hz", "freq2_hz")}
        for row in epoch["observations"]
    ]


def solve_ppp(change):
    """The float solution with `change` applied to the rows of the first epoch."""
    fx = ppp._load_fixture()
    epochs = ppp._epochs(fx)
    rows = ppp_rows(fx["epochs"][0])
    change(rows)
    epochs[0] = with_observations(
        fx["epochs"][0], [s.PppObservation(**row) for row in rows]
    )
    return s.solve_ppp_float(
        ppp._load_sp3(fx), epochs, ppp._state(fx), ppp._float_config(fx)
    )


@pytest.mark.parametrize("renamed", [False, True])
def test_a_ppp_epoch_takes_one_observation_of_a_signal(renamed):
    second = {}

    def repeat(rows):
        second.update(rows[0])
        if renamed:
            second["ambiguity_id"] += "#2"
        rows.append(dict(second))

    with pytest.raises(s.SolveError, match="names it or its satellite twice") as error:
        solve_ppp(repeat)
    assert error.value.detail["kind"] == "missing_ambiguity"
    assert error.value.detail["ambiguity_id"] == second["ambiguity_id"]


def test_a_kinematic_epoch_and_a_velocity_take_a_satellite_once():
    row = s.PppObservation("G01", "G01", 2.2e7, 2.2e7)
    config = s.PppKinematicConfig.default()
    with pytest.raises(s.SolveError) as error:
        s.solve_kinematic_ppp(source(), [empty_epoch([row, row])], config)
    assert error.value.detail["field"] == "kinematic PPP epoch observations"

    time = float(sp3().epochs_j2000_seconds[80])
    names = [v.satellite for v in s.visible(sp3(), STATION, time, 5.0, ["G"])]
    rows = [s.VelocityObservation(name, 100.0, 1_575_420_000.0) for name in names]
    s.solve_velocity(sp3(), rows, STATION, time)
    with pytest.raises(s.SolveError, match=names[0]):
        s.solve_velocity(sp3(), [*rows, rows[0]], STATION, time)

    row = s.PppVelocityObservation("G01", [2.0e7, 0.0, 0.0], [0.0] * 3, 0.0, 1.0, 0.0)
    with pytest.raises(s.SolveError, match="must not name a satellite twice"):
        s.solve_velocity_least_squares([row] * 4, [6.4e6, 0.0, 0.0])


@pytest.mark.parametrize("side", ["base", "rover"])
@pytest.mark.parametrize("static", [False, True])
def test_an_rtk_arc_takes_a_satellite_once_at_each_receiver(side, static):
    fx = rtk._fixture()
    first = fx["epochs"][0]
    row = (first["references"] + first["nonref"])[0]
    observation = s.RtkArcObservation(
        row["sat"],
        row["sd_ambiguity_id"],
        row[f"{side}_code_m"],
        row[f"{side}_phase_m"],
    )
    epochs = rtk._arc_epochs(fx)
    rows = first["references"] + first["nonref"]

    def side_rows(name):
        listed = [
            s.RtkArcObservation(
                r["sat"],
                r["sd_ambiguity_id"],
                r[f"{name}_code_m"],
                r[f"{name}_phase_m"],
            )
            for r in rows
        ]
        return [*listed, observation] if name == side else listed

    epochs[0] = s.RtkArcEpoch(
        base=side_rows("base"),
        rover=side_rows("rover"),
        satellite_positions_m={r["sat"]: r["pos"] for r in rows},
    )
    config = rtk._arc_config(fx)
    with pytest.raises(s.SolveError, match=f"names satellite {row['sat']} twice"):
        if static:
            s.solve_static_rtk_arc(epochs, s.RtkStaticArcConfig(config))
        else:
            s.solve_rtk_arc(epochs, config)


def test_the_rows_of_an_integrity_test_have_their_own_names():
    rows = qc._clean_rows()
    with pytest.raises(ValueError):
        s.qc_raim_fde_design([*rows, rows[0]])
    row = s.RangeReliabilityRow("G01", [1.0], 1.0)
    with pytest.raises(s.QualityError) as error:
        s.reliability_design([row, s.RangeReliabilityRow("G02", [1.0], 1.0), row])
    assert error.value.kind == "invalid_design"

    directions = [
        (15.0, 15.0),
        (80.0, 70.0),
        (155.0, 25.0),
        (230.0, 55.0),
        (310.0, 35.0),
    ]
    geometry = budget._protection_geometry_from_az_el(directions)
    model = budget._sbas_model_from_sigmas([2.0, 1.0, 1.5, 1.2, 1.8])
    s.sbas_protection_levels(geometry, model)
    twice = s.ProtectionGeometry(
        [*geometry.rows, geometry.rows[0]], geometry.receiver, geometry.clock_systems
    )
    with pytest.raises(ValueError) as refused:
        s.sbas_protection_levels(twice, model)
    assert refused.value.detail["kind"] == "insufficient_geometry"

    receiver = s.Wgs84Geodetic(0.0, 0.0, 0.0)
    lines = [
        s.AraimRow(
            f"G{index:02d}",
            budget._los_from_az_el_deg(azimuth, elevation, receiver),
            math.radians(elevation),
        )
        for index, (azimuth, elevation) in enumerate(directions, start=1)
    ]
    satellite = s.SatelliteIsmModel(1.0, 0.5, 0.0, 1.0e-5, 1.0, 0.5)
    ism = s.Ism([s.ConstellationIsm(s.GnssSystem.GPS, 1.0e-4, satellite)], [])

    def reliability(rows):
        return s.reliability_araim(
            s.AraimGeometry(rows, receiver, [s.GnssSystem.GPS]), ism
        )

    assert len(reliability(lines).per_observation) == 5
    with pytest.raises(ValueError) as refused:
        reliability([*lines, lines[0]])
    assert refused.value.detail["kind"] == "insufficient_geometry"


@pytest.mark.parametrize(
    "look",
    [
        lambda **k: s.visible(sp3(), STATION, START, 5.0, **k),
        lambda **k: s.visibility_series(
            sp3(), STATION, START, START + 600.0, 300, 5.0, **k
        ),
        lambda **k: s.passes(sp3(), STATION, START, START + 600.0, 300, 5.0, **k),
        lambda **k: s.gnss_dop_at_epoch(sp3(), STATION, START, **k),
        lambda **k: s.gnss_dop_series(sp3(), STATION, np.array([START]), **k),
        lambda **k: s.gnss_dop_series_uniform(
            sp3(), STATION, START, START + 600.0, 300, **k
        ),
    ],
)
def test_a_list_of_satellites_names_each_once(look):
    with pytest.raises((s.SolveError, ValueError), match="G05 is named twice"):
        look(satellites=["G01", "G05", "G10", "G12", "G05"])
