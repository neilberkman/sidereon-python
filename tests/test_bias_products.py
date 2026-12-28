"""Header, lines, receiver lookups and written headers of bias products."""

import math
import pathlib

import pytest
import sidereon as s
from _helpers import CORE_FIXTURES

BIAS = pathlib.Path(CORE_FIXTURES) / "bias"
GPS = s.GnssSystem.GPS
DAY = (2020, 1, 0)
NS = 1e-9

HEAD = """%=BIA 1.00 TST 2020:001:00000 TST 2020:001:00000 2020:004:00000 A 00000005
+FILE/REFERENCE
 DESCRIPTION EDGE CASE PRODUCT
-FILE/REFERENCE
+BIAS/DESCRIPTION
 BIAS_MODE ABSOLUTE
 TIME_SYSTEM G
 SATELLITE_CLOCK_REFERENCE_OBSERVABLES G C1W C2W
 SATELLITE_CLOCK_REFERENCE_OBSERVABLES E C1C C5Q
-BIAS/DESCRIPTION
+BIAS/SOLUTION
*BIAS SVN_ PRN STATION__ OBS1 OBS2 BIAS_START____ BIAS_END______ UNIT
"""
VALID = "2020:001:00000 2020:002:00000 ns  "
ROWS = [
    f" OSB       G   ALGO      C1C       {VALID}    3.100000000000E+00 5.00000E-02",
    f" OSB       E   ALGO      C1C       {VALID}    4.200000000000E+00 6.00000E-02",
    f" OSB  G063 G01 ALGO      C1C       {VALID}    9.900000000000E+00 7.00000E-02",
    f" DSB       G   ALGO      C1C  C1W  {VALID}   -1.500000000000E+00 5.00000E-02",
    f" DSB  G063 G01 ALGO      C1C  C1W  {VALID}    2.500000000000E+00 5.00000E-02",
]


def product():
    text = HEAD + "\n".join(ROWS) + "\n-BIAS/SOLUTION\n%=ENDBIA\n"
    return s.parse_bias_sinex(text.encode())


def test_the_header_holds_every_row_in_file_order():
    header = product().header
    assert header.sinex.version == "1.00"
    assert header.sinex.file_agency == header.sinex.data_agency == "TST"
    assert header.sinex.creation_time == "2020:001:00000"
    assert header.sinex.creation_epoch == DAY
    assert header.sinex.end == "2020:004:00000"
    assert header.sinex.mode == "A"
    assert header.sinex.estimate_count == 5
    assert [row.keyword for row in header.description] == [
        "BIAS_MODE",
        "TIME_SYSTEM",
        "SATELLITE_CLOCK_REFERENCE_OBSERVABLES",
        "SATELLITE_CLOCK_REFERENCE_OBSERVABLES",
    ]
    assert header.description[0].value == "ABSOLUTE"
    assert header.description[0].line == 6
    references = header.description_values("SATELLITE_CLOCK_REFERENCE_OBSERVABLES")
    assert [value.split()[0] for value in references] == ["G", "E"]
    assert header.file_reference_values("DESCRIPTION") == ["EDGE CASE PRODUCT"]
    assert header.description_values("NOTHING") == []
    assert header.dcb_meta is None


def test_every_line_is_counted_once():
    path = BIAS / "made_up_osb_202606.bia"
    products = s.load_bias_sinex(path)
    counts = products.line_counts
    parts = [name for name in dir(counts) if not name.startswith("_")]
    parts.remove("lines")
    assert sum(getattr(counts, name) for name in parts) == counts.lines
    assert counts.records == products.record_count == 400
    lines = products.source_lines
    assert len(lines) == counts.lines
    assert b"".join(x.raw + x.terminator.encode() for x in lines) == path.read_bytes()
    record = next(line for line in lines if line.role == "record")
    assert record.index == 0
    assert products.records[0].line == record.number
    assert lines[0].role == "header" and lines[0].index is None


def test_a_skipped_row_is_given_as_it_was_read():
    text = HEAD + ROWS[0] + "\n OSB  damaged\n-BIAS/SOLUTION\n%=ENDBIA\n"
    products = s.parse_bias_sinex_lossy(
        text.encode(), policy=s.BiasReadPolicy.LENIENT
    ).value
    [line] = products.skipped_lines
    assert line.text == " OSB  damaged"
    assert line.role == "skipped"
    assert products.line_counts.skipped == products.skipped_records == 1


@pytest.mark.parametrize(
    ("whose", "osb_ns", "dsb_ns"),
    [({"system": GPS}, 3.1, -1.5), ({"satellite": "G01"}, 9.9, 2.5)],
)
def test_a_receiver_bias_is_found_with_a_satellite_or_without(whose, osb_ns, dsb_ns):
    products = product()
    osb = products.receiver_code_osb_seconds("ALGO", "C1C", *DAY, **whose)
    assert osb.value == pytest.approx(osb_ns * NS, rel=1e-15)
    dsb = products.receiver_code_dsb_seconds("ALGO", "C1C", "C1W", *DAY, **whose)
    assert dsb.value == pytest.approx(dsb_ns * NS, rel=1e-15)
    reverse = products.receiver_code_dsb_seconds("algo", "C1W", "C1C", *DAY, **whose)
    assert reverse.value == -dsb.value


def test_a_receiver_bias_belongs_to_its_system_and_station():
    products = product()
    galileo = products.receiver_code_osb_seconds(
        "ALGO", "C1C", *DAY, system=s.GnssSystem.GALILEO
    )
    assert galileo.value == pytest.approx(4.2 * NS, rel=1e-15)
    other = products.receiver_code_osb_seconds("BRUX", "C1C", *DAY, system=GPS)
    assert other.status == "absent"


@pytest.mark.parametrize("whose", [{}, {"system": GPS, "satellite": "G01"}])
def test_a_receiver_bias_belongs_to_a_system_or_a_satellite(whose):
    products = product()
    with pytest.raises(ValueError, match="either satellite or system"):
        products.receiver_code_osb_seconds("ALGO", "C1C", *DAY, **whose)
    with pytest.raises(ValueError, match="either satellite or system"):
        products.receiver_code_dsb_seconds("ALGO", "C1C", "C1W", *DAY, **whose)


def test_a_dcb_product_is_written_as_bias_sinex_with_a_stated_header():
    # The names of its stations are longer than those of Bias-SINEX.
    lines = (BIAS / "made_up_p1c1_202606.dcb").read_text("utf-8").splitlines(True)
    satellites = "".join(line for line in lines if "M00" not in line)
    dcb = s.parse_code_dcb(satellites.encode(), None)
    meta = dcb.header.dcb_meta
    assert (meta.obs1, meta.obs2, meta.year, meta.month) == ("P1", "C1", 2026, 6)
    with pytest.raises(s.BiasError):
        s.write_bias_sinex(dcb)
    header = s.BiasSinexHeader("TST", (2026, 182, 0), "TST", start=(2026, 152, 0))
    assert header.end == "0000:000:00000"
    assert header.mode is header.estimate_count is None
    dcb.set_sinex_header(header)
    assert dcb.header.sinex == header
    written = s.write_bias_sinex(dcb)
    assert written.startswith("%=BIA 1.00 TST 2026:182:00000 TST 2026:152:00000")
    again = s.parse_bias_sinex(written.encode())
    assert again.header.sinex.estimate_count == dcb.record_count == again.record_count


def test_a_header_that_does_not_fit_changes_nothing():
    dcb = s.load_code_dcb(BIAS / "made_up_p1c1_202606.dcb", None)
    with pytest.raises(s.BiasError):
        dcb.set_sinex_header(s.BiasSinexHeader("TOOLONG", (2026, 182, 0), "TST"))
    assert dcb.header.sinex is None
    with pytest.raises(s.BiasError):
        dcb.set_dcb_meta(s.CodeDcbOptions("P1", "C1", 2026, 7))
    assert dcb.header.dcb_meta.month == 6
    sinex = product()
    with pytest.raises(s.BiasError):
        sinex.set_sinex_header(s.BiasSinexHeader("TST", DAY, "TST"))
    with pytest.raises(s.BiasError):
        sinex.set_dcb_meta(s.CodeDcbOptions("P1", "C1", 2020, 1))
    with pytest.raises(s.BiasError):
        s.BiasSinexHeader("TST", (2026, 400, 0), "TST")


def test_the_ionosphere_free_factors_remove_a_delay():
    f1, f2 = 1575.42e6, 1227.60e6
    alpha, beta = s.ionosphere_free_coefficients(f1, f2)
    assert alpha + beta == pytest.approx(1.0, abs=1e-15)
    assert alpha / f1**2 + beta / f2**2 == pytest.approx(0.0, abs=1e-33)
    for pair in [(f1, f1), (0.0, f2), (f1, -f2), (math.nan, f2), (f1, math.inf)]:
        with pytest.raises(ValueError, match="f1_hz and f2_hz"):
            s.ionosphere_free_coefficients(*pair)
