"""Typed Compact RINEX records, station records, clock jumps and multipath."""

import math
import pathlib

import pytest
import sidereon as s
from _helpers import FIXTURES

OBS = pathlib.Path(FIXTURES) / "obs"
V3 = "ESBC00DNK_R_20201770000_01D_30S_MO_trim"
V1 = "algo0010_2015001_v1_trim"


def text(name):
    return (OBS / name).read_text("utf-8")


@pytest.mark.parametrize(
    ("name", "version"), [(V1, s.CrinexVersion.V1), (V3, s.CrinexVersion.V3)]
)
def test_a_stream_holds_the_records_of_the_file(name, version):
    stream = s.CrinexStream.parse(text(f"{name}.crx"))
    assert stream.version == version
    assert stream.header[-1].rstrip().endswith("END OF HEADER")
    obs = s.parse_rinex_obs(text(f"{name}.rnx"))
    assert len(stream) == len(stream.epochs) == obs.epoch_count
    assert stream.header == text(f"{name}.rnx").splitlines()[: len(stream.header)]
    for record, epoch in zip(stream.epochs, obs.epochs):
        satellites = [x.satellite.replace(" ", "0") for x in record.satellites]
        assert sorted(satellites) == sorted(epoch.satellites)


def test_the_values_are_thousandths():
    stream = s.CrinexStream.parse(text(f"{V3}.crx"))
    epoch = s.parse_rinex_obs(text(f"{V3}.rnx")).epoch(0)
    for satellite in stream.epochs[0].satellites:
        values = [x.value for x in epoch.sats[satellite.satellite]]
        found = [x and x / 1000 for x in satellite.values]
        assert found[: len(values)] == values
        assert len(satellite.flags) <= 2 * len(satellite.values)


@pytest.mark.parametrize("name", [V1, V3])
def test_a_stream_is_written_and_read_back(name):
    stream = s.CrinexStream.parse(text(f"{name}.crx"))
    written = stream.encode()
    assert s.CrinexStream.parse(written) == stream
    assert s.decode_crinex(written) == s.decode_crinex(text(f"{name}.crx"))
    built = s.CrinexStream(stream.version, stream.header, stream.epochs)
    assert built == stream


def test_a_value_of_a_stream_can_be_changed():
    stream = s.CrinexStream.parse(text(f"{V3}.crx"))
    first = stream.epochs[0]
    old = first.satellites[0]
    index = next(i for i, value in enumerate(old.values) if value is not None)
    values = list(old.values)
    values[index] += 1000
    changed = s.CrinexEpoch(
        first.descriptor,
        [s.CrinexSatellite(old.satellite, values, old.flags), *first.satellites[1:]],
        first.clock,
        first.picoseconds,
    )
    built = s.CrinexStream(stream.version, stream.header, [changed, *stream.epochs[1:]])
    obs = s.parse_rinex_obs(s.decode_crinex(built.encode()))
    before = s.parse_rinex_obs(text(f"{V3}.rnx"))
    difference = (
        obs.epoch(0).sats[old.satellite][index].value
        - before.epoch(0).sats[old.satellite][index].value
    )
    assert difference == pytest.approx(1.0, abs=1e-7)


def test_a_stream_that_cannot_be_written_is_refused():
    stream = s.CrinexStream.parse(text(f"{V3}.crx"))
    first = stream.epochs[0]
    fewer = s.CrinexEpoch(first.descriptor, first.satellites[1:])
    with pytest.raises(ValueError, match="cannot hold this stream"):
        s.CrinexStream(stream.version, stream.header, [fewer])
    with pytest.raises(ValueError, match="cannot hold this stream"):
        s.CrinexStream(stream.version, [], stream.epochs)
    with pytest.raises(TypeError, match="CrinexEpoch or CrinexEvent"):
        s.CrinexStream(stream.version, stream.header, ["epoch"])
    with pytest.raises(s.CrinexParseError):
        s.CrinexStream.parse("no file")


def test_an_edited_header_leaves_the_product_as_it_was():
    obs = s.parse_rinex_obs(text(f"{V3}.rnx"))
    old = obs.header.marker_name
    edited, edits = obs.edit_header(
        marker_name="NEWMARK",
        receiver=("1", "RECEIVER", "2.0"),
        antenna=("7", "ANTENNA"),
        antenna_height_m=1.5,
        antenna_eccentricity_en_m=(0.1, 0.2),
        approx_position_m=[3582105.0, 532590.0, 5232755.0],
    )
    assert obs.header.marker_name == old
    assert edited.header.marker_name == "NEWMARK"
    assert edited.header.antenna_delta_hen_m.tolist() == [1.5, 0.1, 0.2]
    assert [edit.field for edit in edits] == [
        "MARKER NAME",
        "REC # / TYPE / VERS",
        "ANT # / TYPE",
        "APPROX POSITION XYZ",
        "ANTENNA: DELTA H/E/N",
    ]
    assert (edits[0].old_value, edits[0].new_value) == (old, "NEWMARK")
    again = s.parse_rinex_obs(edited.to_rinex_string())
    assert again.header.marker_name == "NEWMARK"
    assert again.epoch_count == obs.epoch_count


def test_a_marker_number_is_set_and_removed():
    obs = s.parse_rinex_obs(text(f"{V3}.rnx"))
    numbered, _ = obs.edit_header(marker_number="10118M001")
    assert numbered.header.marker_number == "10118M001"
    removed, [edit] = numbered.edit_header(clear_marker_number=True)
    assert removed.header.marker_number is None
    assert (edit.old_value, edit.new_value) == ("10118M001", None)
    assert removed.edit_header(clear_marker_number=True)[1] == []


def test_an_unusual_marker_type_has_a_warning():
    obs = s.parse_rinex_obs(text(f"{V3}.rnx"))
    [edit] = obs.edit_header(marker_type="BALLOON-LIKE")[1]
    assert "marker type" in edit.warning


@pytest.mark.parametrize(
    ("records", "message"),
    [
        ({}, "at least one"),
        ({"marker_number": "1", "clear_marker_number": True}, "exclude each other"),
        ({"marker_name": "x" * 61}, "MARKER NAME"),
        ({"observer": ""}, "OBSERVER"),
        ({"approx_position_m": [1.0, 2.0, 3.0]}, "APPROX POSITION"),
        ({"antenna_height_m": math.nan}, "ANTENNA HEIGHT"),
    ],
)
def test_a_header_edit_that_does_not_fit_is_refused(records, message):
    obs = s.parse_rinex_obs(text(f"{V3}.rnx"))
    with pytest.raises(ValueError, match=message):
        obs.edit_header(**records)


def with_clock_offsets(offsets_s):
    header, body = text(f"{V3}.rnx").split("END OF HEADER", 1)
    end = body.index("\n") + 1
    epoch = body[end:].splitlines()
    satellites = epoch[1 : 1 + int(epoch[0][32:35])]
    lines = [header + "END OF HEADER" + body[: end - 1]]
    for index, offset in enumerate(offsets_s):
        minute, second = divmod(30 * index, 60)
        stamp = f"> 2020 06 25 00 {minute:02d} {second:10.7f}  0{len(satellites):3d}"
        lines.append(f"{stamp}      {offset:15.12f}")
        lines.extend(satellites)
    return s.parse_rinex_obs("\n".join(lines) + "\n")


def test_a_millisecond_step_of_the_clock_is_a_jump():
    obs = with_clock_offsets([0.0, 0.000_010, 0.001_020, 0.001_030])
    [jump] = s.detect_clock_jumps(obs)
    assert jump.epoch_index == 2
    assert jump.delta_s == pytest.approx(1e-3, abs=1e-12)
    assert [x.epoch_index for x in s.observation_qc(obs).clock_jumps] == [2]


def test_the_threshold_of_a_jump_can_be_stated():
    # 1.1 ms is within 0.25 ms of a whole millisecond, and not within 0.05 ms.
    obs = with_clock_offsets([0.0, 0.0, 0.001_1, 0.001_1])
    assert len(s.detect_clock_jumps(obs, 0.000_5)) == 1
    assert s.detect_clock_jumps(obs, 0.000_1) == []
    report = s.observation_qc(obs, clock_jump_threshold_s=0.000_1)
    assert report.clock_jumps == []
    for threshold in (0.0, -1.0, math.nan):
        with pytest.raises(ValueError, match="threshold"):
            s.detect_clock_jumps(obs, threshold)
        with pytest.raises(ValueError, match="threshold"):
            s.observation_qc(obs, clock_jump_threshold_s=threshold)


def test_the_multipath_combination_removes_range_and_ionosphere():
    f1, f2 = 1575.42e6, 1227.60e6
    distance, delay, multipath = 2.2e7, 4.0, 0.7
    code = distance + delay + multipath
    phase_1 = distance - delay
    phase_2 = distance - delay * (f1 / f2) ** 2
    found = s.multipath_combination(code, phase_1, phase_2, f1, f2)
    assert found == pytest.approx(multipath, abs=1e-7)
    for bad in [(math.nan, 0, 0, f1, f2), (0, 0, 0, f1, f1), (0, 0, 0, 0.0, f2)]:
        with pytest.raises(ValueError):
            s.multipath_combination(*bad)


def test_the_multipath_of_an_arc_is_about_its_mean():
    assert s.multipath_arc_rms_m([10.0, 12.0]) == 1.0
    assert s.multipath_arc_rms_m([5.0]) == 0.0
    for bad in ([], [1.0, math.inf]):
        with pytest.raises(ValueError, match="series_m"):
            s.multipath_arc_rms_m(bad)
