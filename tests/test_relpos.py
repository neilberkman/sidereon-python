"""Sequential float and fixed solutions against RTKLIB demo5 records."""

import json
import math
import struct
from pathlib import Path

import numpy as np
import pytest
import sidereon as s
from _helpers import CORE_FIXTURES, hex_to_f64


def _epoch_time(parts):
    return s.RtklibEpoch(parts[0] - 946_728_000, hex_to_f64(parts[1]))


def _values(words):
    return [hex_to_f64(word) for word in words]


def _observation(row, states, i):
    system, prn = s.rtklib_satellite_system(row["sat"])
    assert s.rtklib_satellite_number(system, prn) == row["sat"]
    receiver = s.RelposReceiver.ROVER if row["rcv"] == 1 else s.RelposReceiver.BASE
    padding = [0] * (3 - len(row["code"]))
    satellite = {}
    if states is not None:
        satellite = {
            "satellite_position_m": _values(states["rs"][i][:3]),
            "satellite_clock_s": hex_to_f64(states["dts"][i]),
            "ephemeris_variance_m2": hex_to_f64(states["var"][i]),
            "satellite_health": states["svh"][i],
        }
    return s.RelposObservation(
        system,
        prn,
        receiver,
        _epoch_time(row["time"]),
        codes=row["code"] + padding,
        lli=row["lli"] + padding,
        frequency_hz=_values(row["freq"]) + padding,
        carrier_phase_cycles=_values(row["L"]) + padding,
        pseudorange_m=_values(row["P"]) + padding,
        **satellite,
    )


def _epoch(record):
    obs = [
        _observation(row, record["satposs"], i) for i, row in enumerate(record["obs"])
    ]
    spp = record["spp"]
    azel = _values(spp["azel"])
    fix = s.RelposRoverFix(
        bool(spp["result"]),
        _epoch_time(spp["time"]),
        _values(spp["rr"][:3]),
        status=s.RelposStatus.from_rtklib_code(spp["status"]),
        satellites=spp["ns"],
        ratio=struct.unpack(">f", bytes.fromhex(spp["ratio"]))[0],
        azimuth_elevation_rad=list(zip(azel[::2], azel[1::2], strict=True)),
    )
    return s.RelposEpoch(obs, fix)


def _bits(values):
    return np.asarray(values, dtype=np.float64).view(np.uint64)


def _options(profile, data, *, min_lock=None, systems=None):
    pasa = profile.startswith("pasa")
    multi = profile.startswith("wtzz_grec")
    dual = profile == "pasa_l1l2"
    if systems is None:
        systems = [s.GnssSystem.GPS]
        if multi:
            systems.extend(
                [s.GnssSystem.GLONASS, s.GnssSystem.GALILEO, s.GnssSystem.BEIDOU]
            )
    return s.RelposOptions(
        mode=(
            s.RelposMode.KINEMATIC
            if profile == "wtzz_kinematic"
            else s.RelposMode.STATIC
        ),
        dynamics=False,
        min_lock=min_lock,
        frequencies=2 if dual else 1,
        systems=systems,
        beidou_ambiguities=multi,
        glonass_ambiguity_mode=s.RelposGlonassAmbiguityMode.ON,
        ambiguity_mode=(
            s.RelposAmbiguityMode.CONTINUOUS
            if dual
            else s.RelposAmbiguityMode.FIX_AND_HOLD
        ),
        base_ecef_m=(
            [4639940.429559, -136224.81156, 4359552.50278]
            if pasa
            else [4075580.3566, 931854.0647, 4801568.3343]
        ),
        elevation_mask_rad=math.radians(15 if pasa else 10),
        solid_earth_tide=pasa,
        antenna_offset_enu_m=[
            [_values(v) for v in rows[:3]] for rows in data["antenna_offset"]
        ],
        antenna_delta_enu_m=[_values(v) for v in data["antenna_delta"]],
    )


@pytest.mark.parametrize(
    "profile",
    [
        "wtzz_static",
        "wtzz_kinematic",
        "wtzz_precise",
        "wtzz_grec",
        "wtzz_grec_sentinel",
        "pasa_l1",
        "pasa_l1l2",
    ],
)
def test_relative_positioning_every_epoch(profile):
    path = Path(CORE_FIXTURES) / "rtk" / "relpos" / f"{profile}.json"
    data = json.loads(path.read_text())
    assert data["epochs"]
    options = _options(profile, data)
    filt = s.RtklibRelpos(options)
    count = 0
    for record in data["epochs"]:
        epoch = _epoch(record)
        assert filt.update(epoch) is bool(record["result"])
        count += record["result"]
        assert filt.relative_epochs == count
        assert filt.satellites == record["ns"]
        assert filt.status.rtklib_code() == record["status"]
        assert filt.fix_count == record["nfix"]
        assert struct.pack(">f", filt.ratio).hex() == record["ratio"]
        for actual, key in (
            (filt.position_ecef_m, "rr"),
            (filt.base_ecef_m, "rb"),
            (filt.fixed_state, "xa"),
            (filt.fixed_covariance.ravel(order="F"), "Pa"),
        ):
            np.testing.assert_array_equal(_bits(actual), _bits(_values(record[key])))
        fixed_count = len(record["xa"])
        reference_maxsat = (record["nx"] - fixed_count) // options.frequencies
        added_slots = s.RTKLIB_MAXSAT - reference_maxsat
        # Each carrier's ambiguity block includes the additional BeiDou slots.
        index = np.asarray(record["indices"], dtype=np.intp)
        carrier = np.maximum(index - fixed_count, 0) // reference_maxsat
        active = index + carrier * added_slots
        n = fixed_count + s.RTKLIB_MAXSAT * options.frequencies
        expected_x = np.zeros(n)
        expected_p = np.zeros((n, n))
        expected_x[active] = _values(record["x"])
        expected_p[np.ix_(active, active)] = np.array(_values(record["P"])).reshape(
            (len(active), len(active)), order="F"
        )
        np.testing.assert_array_equal(_bits(filt.state), _bits(expected_x))
        np.testing.assert_array_equal(_bits(filt.covariance), _bits(expected_p))
        valid = {}
        for sat in range(1, s.RTKLIB_MAXSAT + 1):
            mask = sum(filt.valid_satellite(sat, f) << f for f in range(3))
            if mask:
                system, prn = s.rtklib_satellite_system(sat)
                valid[f"{system.letter}{prn:02}"] = mask
        assert valid == record["vsat"]


def test_failed_update_keeps_the_previous_solution():
    path = Path(CORE_FIXTURES) / "rtk" / "relpos" / "wtzz_static.json"
    data = json.loads(path.read_text())
    filt = s.RtklibRelpos(_options("wtzz_static", data))
    epoch = _epoch(data["epochs"][0])
    assert filt.update(epoch)
    expected_x, expected_p = filt.state, filt.covariance
    fix = epoch.rover_fix
    missing = s.RelposRoverFix(True, fix.time, fix.ecef_m)
    with pytest.raises(s.RelposError) as failure:
        filt.update(s.RelposEpoch(epoch.observations, missing))
    assert failure.value.detail == {
        "kind": "rover_angles",
        "expected": len(fix.azimuth_elevation_rad),
        "found": 0,
    }
    bad = s.RelposRoverFix(
        True,
        fix.time,
        [math.nan, 0, 0],
        azimuth_elevation_rad=fix.azimuth_elevation_rad,
    )
    with pytest.raises(s.RelposError) as failure:
        filt.update(s.RelposEpoch(epoch.observations, bad))
    assert failure.value.detail["kind"] == "non_finite_rover_fix"
    assert filt.relative_epochs == 1
    np.testing.assert_array_equal(_bits(filt.state), _bits(expected_x))
    np.testing.assert_array_equal(_bits(filt.covariance), _bits(expected_p))


def test_relpos_lock_counter_first_fix():
    # With no lock delay the first fix increments the counter on epoch six.
    path = Path(CORE_FIXTURES) / "rtk" / "relpos" / "wtzz_static.json"
    data = json.loads(path.read_text())
    options = _options("wtzz_static", data, min_lock=-(1 << 31) + 1)
    filt = s.RtklibRelpos(options)
    for record in data["epochs"][:6]:
        assert filt.update(_epoch(record))
        assert filt.status.rtklib_code() == record["status"]
        np.testing.assert_array_equal(
            _bits(filt.position_ecef_m), _bits(_values(record["rr"]))
        )
    assert filt.status == s.RelposStatus.FIXED


def test_relpos_rejects_unnegatable_lock():
    options = s.RelposOptions(
        dynamics=False,
        glonass_ambiguity_mode=s.RelposGlonassAmbiguityMode.OFF,
        base_ecef_m=[4075580.3566, 931854.0647, 4801568.3343],
        min_lock=-(1 << 31),
    )
    with pytest.raises(s.RelposError) as failure:
        s.RtklibRelpos(options)
    assert failure.value.detail["kind"] == "invalid_options"
    assert "min_lock" in failure.value.detail["reason"]


def test_relpos_options_and_satellite_numbers():
    defaults = s.RelposOptions.default()
    assert not defaults.dynamics
    assert defaults.glonass_ambiguity_mode == s.RelposGlonassAmbiguityMode.OFF
    s.RtklibRelpos(defaults)
    for refused in (
        s.RelposOptions(dynamics=True),
        s.RelposOptions(
            glonass_ambiguity_mode=s.RelposGlonassAmbiguityMode.FIX_AND_HOLD
        ),
    ):
        with pytest.raises(s.RelposError) as failure:
            s.RtklibRelpos(refused)
        assert failure.value.detail["kind"] == "invalid_options"
    for sat in range(1, s.RTKLIB_MAXSAT + 1):
        assert s.rtklib_satellite_number(*s.rtklib_satellite_system(sat)) == sat
    assert s.rtklib_satellite_system(s.RTKLIB_MAXSAT + 1) is None
    assert s.rtklib_satellite_number(s.GnssSystem.GPS, 0) is None
    assert s.RelposStatus.from_rtklib_code(3) is None
