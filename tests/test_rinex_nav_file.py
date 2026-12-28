"""A navigation file as one object, and the selection of records in a store."""

import math
import pathlib

import numpy as np
import pytest
import sidereon as s
from _helpers import CORE_FIXTURES

NAV = pathlib.Path(__file__).parent / "fixtures" / "nav"
V4 = NAV / "KMS300DNK_R_20221591000_01H_MN.rnx"
V3 = NAV / "BRDC00GOP_R_20210010000_01D_MN.rnx"
MODERN = pathlib.Path(CORE_FIXTURES) / "rinex_nav_modern"
LNAV = s.NavMessage.GPS_LNAV


def text_of(path):
    return path.read_bytes().decode()


@pytest.fixture(scope="module")
def v4():
    return s.RinexNavFile.parse(text_of(V4))


@pytest.fixture
def store():
    return s.load_rinex_nav(V4)


def header(version=(4, 2), **values):
    return s.RinexNavHeader(version, **values)


def written(entries, **values):
    text = s.RinexNavFile(header(**values), entries).encode()
    return s.RinexNavFile.parse(text)


# --- The whole file -----------------------------------------------------------


@pytest.mark.parametrize("path", [V3, V4])
@pytest.mark.parametrize("end", ["\n", "\r\n"])
def test_a_file_is_written_as_it_was_read(path, end):
    text = text_of(path).replace("\r\n", "\n").replace("\n", end)
    file = s.RinexNavFile.parse(text)
    assert file.crlf is (end == "\r\n")
    assert file.final_newline is True
    assert file.encode() == text
    short = s.RinexNavFile.parse(text[: -len(end)])
    assert short.final_newline is False
    assert short.encode() == text[: -len(end)]


def test_every_line_is_in_the_header_or_in_an_entry(v4):
    lines = v4.header.text + [line for entry in v4.entries for line in entry.text]
    assert lines == text_of(V4).splitlines()
    assert len(v4) == len(v4.entries) == text_of(V4).count("\n> ")
    starts = [entry.line for entry in v4.entries]
    assert starts == [
        number
        for number, line in enumerate(text_of(V4).splitlines(), 1)
        if line.startswith("> ")
    ]


def test_the_entries_hold_what_the_other_readers_return(v4):
    kinds = s.RinexNavEntryKind
    found = {}
    for entry in v4.entries:
        found.setdefault(type(entry.item), []).append(entry)
    assert len(found[s.BroadcastRecord]) == len(s.parse_rinex_nav_records(text_of(V4)))
    assert len(found[s.GlonassRecord]) == 24
    frames = s.parse_rinex_nav_frames(text_of(V4))
    assert len(found[s.SbasRecord]) == len(frames.sbas_records) == 158
    offsets = found[s.SystemTimeOffset]
    assert [entry.item.a0_s for entry in offsets] == [
        offset.a0_s for offset in frames.system_time_offsets
    ]
    assert all(entry.kind == kinds.SYSTEM_TIME_OFFSET for entry in offsets)
    models = {entry.item.model: entry for entry in found[s.RinexNavIonosphereFrame]}
    assert set(models) == {"klobuchar", "nequick_g"}
    assert models["nequick_g"].system == s.GnssSystem.GALILEO
    assert models["nequick_g"].kind == kinds.IONOSPHERE


def test_the_header_gives_each_record():
    file = s.RinexNavFile.parse(text_of(V3))
    head = file.header
    assert head.version == (3, 4)
    assert (head.file_type, head.satellite_system) == ("N", "M")
    assert head.text == text_of(V3).splitlines()[: len(head.text)]
    labels = [line[60:].strip() for line in head.text]
    assert len(head.iono_rows) == labels.count("IONOSPHERIC CORR")
    assert len(head.time_system_corrections) == labels.count("TIME SYSTEM CORR")
    rows = {row.label: row.values for row in head.iono_rows}
    assert head.iono.gps.alpha.tolist() == rows["GPSA"]
    assert head.iono.gps.beta.tolist() == rows["GPSB"]
    galileo = head.iono.galileo
    assert [galileo.ai0, galileo.ai1, galileo.ai2] == rows["GAL"][:3]
    assert s.load_rinex_nav(V3).header.text == head.text


def test_a_header_value_is_replaced_and_the_entries_stay(v4):
    changed = v4.replace(header=v4.header.replace(comments=["one", "two"]))
    back = s.RinexNavFile.parse(changed.encode())
    assert back.header.comments == ["one", "two"]
    assert back.header.leap_seconds.current == 18
    assert back.header.program == v4.header.program
    assert [entry.text for entry in back.entries] == [
        entry.text for entry in v4.entries
    ]
    assert v4.header.comments == []
    assert v4.replace().encode() == v4.encode()
    assert v4.header.replace().text == v4.header.text


def test_entries_can_be_left_out(v4):
    galileo = [e for e in v4.entries if e.system == s.GnssSystem.GALILEO]
    back = s.RinexNavFile.parse(v4.replace(entries=galileo).encode())
    assert [entry.text for entry in back.entries] == [entry.text for entry in galileo]


def test_a_built_header_reads_back():
    built = header(
        (3, 4),
        satellite_system="G",
        program=("maker", "agency", "20220608 100000 UTC"),
        comments=["a comment"],
        iono_rows=[
            s.RinexNavIonoRow("GPSA", [1e-8, 2e-8, -6e-8, 0.0]),
            s.RinexNavIonoRow("GPSB", [9e4, 0.0, -2e5, 0.0]),
            s.RinexNavIonoRow("GAL", [28.25, 0.0078, 0.01, None]),
        ],
        time_system_corrections=[
            s.RinexNavTimeSystemCorrection(
                "GPUT", 9.3e-10, 0.0, reference_time_s=61440, reference_week=2138
            )
        ],
        leap_seconds=s.ObsLeapSeconds(18, delta_future=18, week=1929, day=7),
        other_records=[f"{'doi:10.0/0':<60}DOI"],
    )
    assert built.text == []
    back = s.RinexNavFile.parse(s.RinexNavFile(built, []).encode()).header
    for name in (
        "version",
        "file_type",
        "satellite_system",
        "program",
        "comments",
        "iono_rows",
        "time_system_corrections",
        "other_records",
    ):
        assert getattr(back, name) == getattr(built, name), name
    leap = back.leap_seconds
    assert (leap.current, leap.delta_future, leap.week, leap.day) == (18, 18, 1929, 7)
    assert back.iono.galileo.ai0 == 28.25
    assert back.iono.beidou is None


@pytest.mark.parametrize(
    "values",
    [
        {"comments": ["x" * 61]},
        {"comments": ["two\nlines"]},
        {"program": ("x" * 21, "", "")},
        {"iono_rows": [s.RinexNavIonoRow("GPSAX", [1.0, 2.0, 3.0, 4.0])]},
        {"iono_rows": [s.RinexNavIonoRow("GAL", [1.0, math.nan, 3.0, None])]},
        {"other_records": ["two\nlines"]},
        {"other_records": [f"{'text':<60}COMMENT"]},
        {"time_system_corrections": [s.RinexNavTimeSystemCorrection("LONGER", 0.0)]},
    ],
)
def test_a_header_value_without_room_is_refused(values):
    with pytest.raises(ValueError):
        header((3, 4), **values)


def test_a_row_without_a_coefficient_is_refused():
    rows = [
        s.RinexNavIonoRow("GPSA", [1e-8, 2e-8, -6e-8, 0.0]),
        s.RinexNavIonoRow("GPSB", [9e4, None, -2e5, 0.0]),
    ]
    with pytest.raises(ValueError, match=r"row 2 \(GPSB\) lacks a coefficient"):
        header((3, 4), iono_rows=rows)
    # A row of a label without a set is kept, and an empty list leaves no coefficients.
    other = s.RinexNavIonoRow("XYZ", [1.0, None, None, None])
    assert header((3, 4), iono_rows=[other]).iono_rows == [other]
    head = s.RinexNavFile.parse(text_of(V3)).header.replace(iono_rows=[])
    assert head.iono_rows == [] and head.iono.gps is None


def test_a_header_value_with_an_unknown_name_is_refused():
    with pytest.raises(TypeError, match="colour"):
        header(colour="red")
    with pytest.raises(TypeError, match="iono"):
        header().replace(iono=None)


def test_records_are_written_in_another_version(v4):
    records = [e for e in v4.entries if type(e.item) is s.BroadcastRecord]
    gps = [e for e in records if e.item.message == LNAV]
    file = v4.replace(header=v4.header.replace(version=(3, 4)), entries=gps)
    back = s.RinexNavFile.parse(file.encode())
    assert [e.item.elements for e in back.entries] == [e.item.elements for e in gps]
    with pytest.raises(s.RinexNavWriteError) as caught:
        v4.replace(header=v4.header.replace(version=(3, 4))).encode()
    assert caught.value.detail["kind"] == "not_representable"


# --- Built entries ------------------------------------------------------------


def test_built_frames_read_back():
    epoch = s.NavEpoch(2022, 6, 8, 10, 0, 0)
    offset = s.SystemTimeOffset(
        "G02", "LNAV", epoch, "GPUT", 295200.0, 1e-9, 2e-15, utc_id="UTC(USNO)"
    )
    earth = s.RinexNavEarthOrientation(
        "G02",
        "CNVX",
        epoch,
        transmission_time_sow=295200.0,
        xp=[0.5, 0.25, None],
        yp=[0.125, 0.0, None],
        dut1=[-0.0625, 0.0, None],
    )
    bdgim = s.RinexNavIonosphereFrame(
        "C20", "CNVX", epoch, [float(i) for i in range(9)]
    )
    back = [
        e.item
        for e in written([s.RinexNavEntry(x) for x in (offset, earth, bdgim)]).entries
    ]
    assert back[0].reference_epoch == offset.reference_epoch == epoch
    assert (back[0].a0_s, back[0].a1_s_s, back[0].a2_s_s2) == (1e-9, 2e-15, None)
    assert (back[0].offset_code, back[0].utc_id) == ("GPUT", "UTC(USNO)")
    assert (back[1].xp, back[1].yp, back[1].dut1) == (earth.xp, earth.yp, earth.dut1)
    assert back[1].transmission_time_sow == 295200.0
    assert back[2] == bdgim
    assert back[2].model == "bdgim"


def test_built_records_read_back(v4):
    kinds = (s.BroadcastRecord, s.GlonassRecord, s.SbasRecord)
    items = [next(e.item for e in v4.entries if type(e.item) is kind) for kind in kinds]
    back = written([s.RinexNavEntry(item) for item in items]).entries
    assert back[0].item.elements == items[0].elements
    assert back[1].item.toe_utc_j2000_s == items[1].toe_utc_j2000_s
    np.testing.assert_array_equal(back[1].item.position_m, items[1].position_m)
    np.testing.assert_array_equal(back[2].item.position_m, items[2].position_m)


@pytest.mark.parametrize("name", ["beidou.rnx", "navic.rnx"])
def test_modern_records_are_entries(name):
    path = MODERN / name
    file = s.RinexNavFile.parse(text_of(path))
    records = s.parse_rinex_nav_modern(text_of(path))
    modern = [e for e in file.entries if type(e.item) is s.ModernBroadcastRecord]
    assert records and [e.item for e in modern] == records
    assert [
        e.item for e in written([s.RinexNavEntry(r) for r in records]).entries
    ] == records


def test_blocks_that_do_not_read_are_kept(v4):
    lines = text_of(V4).splitlines(keepends=True)
    first = v4.entries[0].line - 1
    lines[first + 1] = lines[first + 1].replace("2022", "20x2")
    file = s.RinexNavFile.parse("".join(lines))
    block = file.entries[0].item
    assert type(block) is s.RinexNavUndecodedBlock
    assert (block.satellite, block.message_token) == ("G02", "LNAV")
    assert block.reason == "malformed" and block.error
    assert file.encode() == "".join(lines)


def test_a_record_is_refused_where_a_field_has_no_place(v4):
    record = next(
        e.item
        for e in v4.entries
        if type(e.item) is s.GlonassRecord and e.item.status_flags is not None
    )
    fields = [
        name
        for name in (
            "status_flags",
            "l1_l2_group_delay_field_s",
            "urai",
            "health_flags",
        )
        if getattr(record, name) is not None
    ]
    entry = s.RinexNavEntry(record)
    for version in ((3, 2), (3, 4)):
        with pytest.raises(
            s.RinexNavWriteError, match=r"entries\[0\].*status_flags"
        ) as e:
            s.RinexNavFile(header(version), [entry])
        assert e.value.detail["entry"] == 0
        assert "status_flags" in e.value.detail["reason"]
        for count in range(1, len(fields)):
            left = s.RinexNavEntry(record.without(*fields[:count]))
            with pytest.raises(s.RinexNavWriteError, match=fields[count]):
                s.RinexNavFile(header(version), [left])
        cleared = s.RinexNavEntry(record.without(*fields))
        (back,) = written([cleared], version=version).entries
        assert back.item.status_flags is None
        np.testing.assert_array_equal(back.item.position_m, record.position_m)
    (back,) = written([entry], version=(3, 5)).entries
    assert [getattr(back.item, name) for name in fields] == [
        getattr(record, name) for name in fields
    ]
    assert record.status_flags is not None


def test_the_flags_of_a_cnav_record_need_the_latest_version():
    path = pathlib.Path(CORE_FIXTURES) / "nav/BRD400DLR_S_20261800000_01H_MN_trim.rnx"
    entry = next(
        e
        for e in s.RinexNavFile.parse(text_of(path)).entries
        if type(e.item) is s.BroadcastRecord
        and e.item.cnav is not None
        and e.item.cnav.flags is not None
    )
    record = entry.item
    for version in ((4, 0), (4, 1)):
        with pytest.raises(s.RinexNavWriteError, match=r"entries\[0\].*cnav\.flags"):
            s.RinexNavFile(header(version), [entry])
        fewer = record.without("cnav.flags")
        (back,) = written([s.RinexNavEntry(fewer)], version=version).entries
        assert back.item.cnav.flags is None
        assert back.item.cnav.adot_m_s == record.cnav.adot_m_s
    (back,) = written([s.RinexNavEntry(record)], version=(4, 2)).entries
    assert back.item.cnav.flags == record.cnav.flags


def test_a_record_without_cnav_parameters_has_no_flags(store):
    with pytest.raises(ValueError, match="cnav.flags"):
        gps_record(store).without("cnav.flags")


def test_the_frame_time_is_in_the_unit_of_the_version(v4):
    # 2022-06-08 is a Wednesday, the third day of the week.
    record = next(
        e.item
        for e in v4.entries
        if type(e.item) is s.GlonassRecord and e.item.message_frame_time_s is not None
    )
    bare = record.without(
        "status_flags", "l1_l2_group_delay_field_s", "urai", "health_flags"
    )
    entry = s.RinexNavEntry(bare)
    week = record.message_frame_time_s
    assert week // 86_400 == 3
    day = s.RinexNavFile.parse(
        s.RinexNavFile(header((2, 11), file_type="G"), [entry]).encode()
    )
    assert day.entries[0].item.message_frame_time_s == week - 3 * 86_400
    back = written(day.entries, version=(3, 4))
    assert back.entries[0].item.message_frame_time_s == week
    assert entry.item.message_frame_time_s == week


def test_a_message_of_a_later_version_is_read_and_not_added():
    epoch = s.NavEpoch(2025, 9, 1, 8, 0, 0)
    offset = s.RinexNavEntry(s.SystemTimeOffset("I10", "L1NV", epoch, "INGP", 0.0, 0.0))
    file = s.RinexNavFile(header((4, 2)), [offset])
    with pytest.raises(s.RinexNavWriteError, match="L1NV needs RINEX 4.02"):
        s.RinexNavFile(header((4, 0)), [offset])
    text = file.encode().replace("4.02", "4.00", 1)
    old = s.RinexNavFile.parse(text)
    assert old.encode() == text
    assert len(old.departures) == 1
    # The strict readers take the file too.
    s.parse_rinex_nav_modern(text)
    assert len(s.parse_rinex_nav_frames(text).system_time_offsets) == 1


def test_the_area_of_a_qzss_frame():
    epoch = s.NavEpoch(2025, 9, 1, 8, 0, 0)

    def frame(token, *code):
        values = [1e-8] * 8 + list(code)
        return s.RinexNavEntry(s.RinexNavIonosphereFrame("J02", token, epoch, values))

    # The ninth value up to 4.01, and the subtype of the marker in 4.02.
    japan = frame("CNVX", 1.0)
    old = s.RinexNavFile(header((4, 1)), [japan]).encode()
    new = s.RinexNavFile(header((4, 2)), [japan]).encode()
    assert "JAPN" in new and "JAPN" not in old
    for text in (old, new):
        (back,) = s.RinexNavFile.parse(text).entries
        assert back.item.region_code == 1.0
    # A LNAV frame of 4.02 states no area.
    with pytest.raises(s.RinexNavWriteError, match="region_code"):
        s.RinexNavFile(header((4, 2)), [frame("LNAV", 0.0)])
    file = s.RinexNavFile.parse(
        s.RinexNavFile(header((4, 2)), [frame("LNAV")]).encode()
    )
    assert file.entries[0].item.region_code is None
    with pytest.raises(s.RinexNavWriteError, match="region_code"):
        file.replace(header=file.header.replace(version=(4, 1)))


def test_fields_of_a_record_can_be_left_out(v4, store):
    record = gps_record(store)
    fewer = record.without("fit_interval_s", "group_delays.gps_tgd_s")
    assert fewer.fit_interval_s is None and fewer.group_delays.gps_tgd_s is None
    assert fewer.elements == record.elements
    assert record.group_delays.gps_tgd_s is not None
    stated = [name for name, value in record.stated_fields.items() if value is not None]
    fewer = record.without(*(f"stated.{name}" for name in stated))
    assert set(fewer.stated_fields.values()) == {None}
    sbas = next(e.item for e in v4.entries if type(e.item) is s.SbasRecord)
    assert sbas.without("iodn", "ura_m").ura_m is None
    for item in (record, sbas):
        with pytest.raises(ValueError, match="colour"):
            item.without("colour")
        with pytest.raises(ValueError, match="at least one"):
            item.without()


def test_frames_of_a_system_without_a_satellite():
    epoch = s.NavEpoch(2025, 9, 1, 8, 0, 0)
    glonass, qzss = s.GnssSystem.GLONASS, s.GnssSystem.QZSS
    items = [
        s.SystemTimeOffset(None, "FDMA", epoch, "GLUT", 0.0, 1e-9, system=glonass),
        s.RinexNavEarthOrientation(
            None,
            "CNVX",
            epoch,
            transmission_time_sow=0.0,
            xp=[0.5, 0.0, None],
            yp=[0.125, 0.0, None],
            dut1=[0.0, 0.0, None],
            system=qzss,
        ),
        s.RinexNavIonosphereFrame(None, "LNAV", epoch, [1e-8] * 8, system=qzss),
    ]
    file = s.RinexNavFile(header(), [s.RinexNavEntry(item) for item in items])
    text = file.encode()
    for marker in ("> STO R   FDMA", "> EOP J   CNVX", "> ION J   LNAV"):
        assert marker in text
    back = s.RinexNavFile.parse(text)
    assert [e.item.satellite_id for e in back.entries] == [None] * 3
    assert [e.item.system for e in back.entries] == [glonass, qzss, qzss]
    assert "satellite='J'" in repr(back.entries[2]).replace('"', "'")
    with pytest.raises(ValueError, match="state its system"):
        s.RinexNavIonosphereFrame(None, "LNAV", epoch, [1e-8] * 8)
    with pytest.raises(ValueError, match="G01 is not of the stated system"):
        s.RinexNavIonosphereFrame("G01", "LNAV", epoch, [1e-8] * 8, system=qzss)
    stated = s.RinexNavIonosphereFrame(
        "G01", "LNAV", epoch, [1e-8] * 8, system=s.GnssSystem.GPS
    )
    assert (stated.satellite_id, stated.system) == ("G01", s.GnssSystem.GPS)


NAVIC_SET = [1e-8, 1e-8, -6e-8, -1e-7, 9e4, 1e5, -7e4, -5e5]


def test_the_navic_l1_ionosphere_frames():
    navic = s.GnssSystem.NAVIC
    epoch = s.NavEpoch(2025, 9, 1, 8, 0, 0)
    values = [2.0, None, None, *NAVIC_SET, 60.0, 100.0, 0.0, 40.0]
    frame = s.RinexNavIonosphereFrame(None, "L1NV", epoch, values, system=navic)
    assert frame.model == "klobuchar" and frame.issue_of_data == 2.0
    assert frame.area == s.KlobucharArea([60.0, 100.0], [0.0, 40.0])
    regions = [
        s.NavicNequickRegion(
            [12.0 + i, 0.5, 0.01], [30.0, 90.0], [-80.0, 40.0], disturbance_flag=flag
        )
        for i, flag in enumerate((1.0, 0.0, None))
    ]
    nequick = s.NavicNequick(epoch, regions, satellite_id="I10", issue_of_data=3.0)
    entries = [s.RinexNavEntry(frame), s.RinexNavEntry(nequick)]
    text = s.RinexNavFile(header(), entries).encode()
    assert "> ION I   L1NV KLOB" in text and "> ION I10 L1NV NEQN" in text
    back = [e.item for e in s.RinexNavFile.parse(text).entries]
    assert back == [frame, nequick]
    assert back[1].regions == regions and back[1].satellite_id == "I10"
    assert back[1].issue_of_data == 3.0

    # The set is in the ionosphere of a store with its area.
    without_limit = s.RinexNavIonosphereFrame("I10", "L1NV", epoch, values[:-1])
    assert without_limit.area is None
    other = s.RinexNavIonosphereFrame("G01", "LNAV", epoch, [1e-8] * 8)
    assert other.area is None and other.issue_of_data is None
    with pytest.raises(ValueError, match="blank"):
        s.RinexNavIonosphereFrame("I10", "L1NV", epoch, [2.0, 1.0, *values[2:]])
    with pytest.raises(ValueError, match="at most 15"):
        s.RinexNavIonosphereFrame("I10", "L1NV", epoch, [*values, 1.0])
    with pytest.raises(ValueError, match="stated system"):
        s.NavicNequick(epoch, regions, satellite_id="G01")
    with pytest.raises(ValueError, match="longitude_deg must be the least"):
        s.NavicNequickRegion([1.0, 0.0, 0.0], [90.0, 30.0], [-80.0, 40.0])
    with pytest.raises(ValueError, match="coefficients must be finite"):
        s.NavicNequickRegion([math.nan, 0.0, 0.0], [30.0, 90.0], [-80.0, 40.0])


def test_what_a_file_cannot_hold_is_refused(v4):
    epoch = s.NavEpoch(2022, 6, 8, 10, 0, 0)
    frame = s.RinexNavEntry(
        s.RinexNavIonosphereFrame("E01", "IFNV", epoch, [28.25, 0.0078, 0.01])
    )
    with pytest.raises(s.RinexNavWriteError):
        s.RinexNavFile(header((3, 4)), [frame])
    # An entry that was read is checked where it is added too.
    read = next(e for e in v4.entries if isinstance(e.item, type(frame.item)))
    with pytest.raises(s.RinexNavWriteError, match=r"entries\[1\]"):
        s.RinexNavFile(header((3, 4)), [v4.entries[0], read])
    with pytest.raises(s.RinexNavWriteError, match=r"entries\["):
        v4.replace(header=v4.header.replace(version=(3, 4)))
    with pytest.raises(ValueError, match=r"entries\[1\].*offset_code"):
        long = s.SystemTimeOffset("G02", "LNAV", epoch, "x" * 30, 0.0, 0.0)
        s.RinexNavFile(header(), [frame, s.RinexNavEntry(long)])
    with pytest.raises(TypeError, match="item must be"):
        s.RinexNavEntry("G01")
    with pytest.raises(ValueError, match=r"values\[2\]"):
        s.RinexNavIonosphereFrame("E01", "IFNV", epoch, [1.0, 2.0])
    with pytest.raises(ValueError, match="at most 4"):
        s.RinexNavIonosphereFrame("E01", "IFNV", epoch, [1.0] * 5)
    with pytest.raises(ValueError, match="message_token"):
        s.RinexNavIonosphereFrame("R01", "LNAV", epoch, [1.0] * 8)


def test_a_frame_takes_only_finite_values():
    epoch = s.NavEpoch(2022, 6, 8, 10, 0, 0)

    def ionosphere(value):
        return s.RinexNavIonosphereFrame("E01", "IFNV", epoch, [28.25, value, 0.01])

    def offset(name, value):
        stated = {"transmission_time_sow": 0.0, "a0_s": 0.0, name: value}
        return s.SystemTimeOffset("G02", "LNAV", epoch, "GPUT", **stated)

    def earth(name, value):
        stated = {"transmission_time_sow": 0.0}
        stated.update(dict.fromkeys(("xp", "yp", "dut1"), [0.0, None, None]))
        stated[name] = value
        return s.RinexNavEarthOrientation("G02", "CNVX", epoch, **stated)

    for value in (math.nan, math.inf, -math.inf):
        with pytest.raises(ValueError, match="values must be finite"):
            ionosphere(value)
        for name in ("transmission_time_sow", "a0_s", "a1_s_s", "a2_s_s2"):
            with pytest.raises(ValueError, match=f"{name} must be finite"):
                offset(name, value)
        with pytest.raises(ValueError, match="transmission_time_sow must be finite"):
            earth("transmission_time_sow", value)
        for name in ("xp", "yp", "dut1"):
            with pytest.raises(ValueError, match=f"{name} must be finite"):
                earth(name, [0.0, value, None])


def test_text_without_a_header_is_refused():
    with pytest.raises(s.RinexNavParseError):
        s.RinexNavFile.parse("")


# --- The store ----------------------------------------------------------------


def test_the_store_has_the_ionosphere_of_every_system(v4, store):
    frame = next(
        e.item
        for e in v4.entries
        if type(e.item) is s.RinexNavIonosphereFrame and e.item.model == "nequick_g"
    )
    sets = store.iono_corrections
    assert [sets.galileo.ai0, sets.galileo.ai1, sets.galileo.ai2] == frame.values[:3]
    assert sets.gps is not None and sets.beidou is not None
    assert sets.qzss is None and sets.navic is None and sets.beidou_bdgim is None
    parsed = s.parse_rinex_iono_corrections(text_of(V4)).galileo
    assert parsed.ai0 == sets.galileo.ai0
    sent = frame.transmission_gpst_j2000_s
    assert store.iono_corrections_at(sent).galileo.ai0 == sets.galileo.ai0
    assert store.iono_corrections_at(sent - 1.0).galileo is None
    with pytest.raises(ValueError, match="finite"):
        store.iono_corrections_at(float("nan"))


def gps_record(store):
    return next(r for r in store.records if r.message == LNAV)


def time_of(record):
    j2000_gps_s = 630_763_200
    return record.toe_week * 604_800 + record.toe_tow_s - j2000_gps_s


def test_retain_keeps_what_the_condition_accepts(store):
    before = store.records
    glonass = store.glonass_record_count
    store.retain(lambda record: record.satellite.startswith("G"))
    assert [r.satellite for r in store.records] == [
        r.satellite for r in before if r.satellite.startswith("G")
    ]
    assert store.glonass_record_count == glonass


def test_a_condition_that_raises_leaves_the_store(store):
    before = store.record_count
    calls = []

    def fails(record):
        calls.append(record)
        if len(calls) == 3:
            raise KeyError("stop")
        return False

    with pytest.raises(KeyError, match="stop"):
        store.retain(fails)
    assert len(calls) == 3
    assert store.record_count == before
    with pytest.raises(TypeError):
        store.retain(lambda record: None)
    with pytest.raises(RuntimeError):
        store.retain(lambda record: store.retain(lambda other: True))
    assert store.record_count == before


def test_a_record_is_selected_by_time_and_by_issue(store):
    record = gps_record(store)
    satellite = record.satellite
    time = time_of(record)
    selected = store.select_record_at(satellite, time)
    assert selected.satellite == satellite
    iode = selected.issue
    same = store.select_by_issue_at(satellite, iode, LNAV, time)
    assert same.elements == selected.elements
    assert store.select_by_issue_at(satellite, (iode + 1) % 256, LNAV, time) is None
    position, clock = store.state_by_iode_at(satellite, iode, time)
    state = store.try_position_optional_clock_selected_at_j2000_s(satellite, time)
    assert position == state.position_ecef_m
    assert clock == state.clock_s
    assert store.state_by_iode_at(satellite, (iode + 1) % 256, time) is None
    assert store.select_record_at("G33", time) is None
    with pytest.raises(ValueError, match="GPS"):
        store.state_by_iode_at("E01", 1, time)


def test_a_store_of_records_has_no_header(store):
    assert store.header.version == (4, 0)
    assert s.BroadcastEphemeris.from_records(store.records).header is None


def test_the_geostationary_satellites_of_beidou():
    geo = [n for n in range(1, 64) if s.is_beidou_geo(f"C{n:02d}")]
    assert geo == [1, 2, 3, 4, 5, 59, 60, 61, 62, 63]
    assert not s.is_beidou_geo("G01")
    with pytest.raises(ValueError):
        s.is_beidou_geo("nope")
