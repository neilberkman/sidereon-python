"""A navigation file as one object, and the selection of records in a store."""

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
        {"other_records": ["two\nlines"]},
        {"other_records": [f"{'text':<60}COMMENT"]},
        {"time_system_corrections": [s.RinexNavTimeSystemCorrection("LONGER", 0.0)]},
    ],
)
def test_a_header_value_without_room_is_refused(values):
    with pytest.raises(ValueError):
        header((3, 4), **values)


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


def test_what_a_file_cannot_hold_is_refused(v4):
    epoch = s.NavEpoch(2022, 6, 8, 10, 0, 0)
    frame = s.RinexNavEntry(
        s.RinexNavIonosphereFrame("E01", "IFNV", epoch, [28.25, 0.0078, 0.01])
    )
    with pytest.raises(s.RinexNavWriteError):
        s.RinexNavFile(header((3, 4)), [frame])
    with pytest.raises(ValueError, match=r"entries\[1\]"):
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
