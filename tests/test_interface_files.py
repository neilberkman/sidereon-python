"""The check of interface/coverage.tsv and the runner of the shared cases."""

import importlib.util
import json
import struct

import interface_files
import pytest
from _interface_calls import _bias_time
from _interface_cases import CaseError, load_cases, run_all
from interface_files import InterfaceFileError


def _check_module():
    path = interface_files.ROOT / "scripts" / "check-interface.py"
    spec = importlib.util.spec_from_file_location("check_interface", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


CHECK = _check_module()
PUBLIC = CHECK.PublicNames()


def _row(feature="sp3.merge", digest="0" * 12, status="full", names="", reason=""):
    names = names or ("" if status == "absent" else "merge_sp3")
    values = (feature, digest, status, names, reason)
    return dict(zip(interface_files.COVERAGE_COLUMNS, values))


FEATURES = [{"feature": "sp3.merge", "digest": "0" * 12}]


@pytest.mark.parametrize(
    ("rows", "problem"),
    [
        ([], "no row"),
        ([_row(), _row("sp3.none")], "no such feature"),
        ([_row(digest="1" * 12)], "look at the feature again"),
        ([_row(status="done")], "unknown status"),
        ([_row(reason="Why.")], "a reason stands with status full"),
        ([_row(status="partial")], "without a reason"),
        ([_row(status="absent")], "without a reason"),
        ([_row(status="absent", names="merge_sp3", reason="Why.")], "with names"),
        ([_row(names=" ")], "without a name"),
        ([_row(names="merge_sp4")], "is not in the built package"),
        ([_row(names="Sp3.no_member")], "is not in the built package"),
        ([_row(names="_sidereon")], "is not a public name"),
        ([_row(names="data.fetch_nothing")], "is not in the built package"),
        ([_row(names="Sp3.state.x")], "has too many parts"),
    ],
)
def test_the_check_names_each_problem(rows, problem):
    problems = CHECK.check(FEATURES, rows, PUBLIC.problem)
    assert len(problems) == 1
    assert problem in problems[0]


def test_the_check_accepts_public_names():
    names = "merge_sp3 Sp3 Sp3.epoch_count TimeScale.GPST SolveError"
    names += " data.fetch_merged_sp3 ntrip.NtripClient"
    assert CHECK.check(FEATURES, [_row(names=names)], PUBLIC.problem) == []
    partial = _row(status="partial", reason="Not available yet: the report.")
    absent = _row(status="absent", reason="Not available yet: the merge.")
    for row in (partial, absent):
        assert CHECK.check(FEATURES, [row], PUBLIC.problem) == []


def test_a_name_has_to_be_in_the_stub():
    public = CHECK.PublicNames()
    stub = public.modules[""][1]
    stub.names.remove("merge_sp3")
    stub.classes["Sp3"][0].remove("state")
    assert public.problem("merge_sp3") == "is not in the stub"
    assert public.problem("Sp3.state") == "is not in the stub"


def test_an_engine_without_features_is_a_problem():
    assert CHECK.check([], [], None) == ["the engine lists no feature"]


@pytest.mark.parametrize(
    "text",
    [
        "",
        "case\twhat\n",
        "case\twhat\treason\na\tb\n",
        "case\twhat\treason\nb\tx\ty\na\tx\ty\n",
    ],
)
def test_a_damaged_table_is_refused(tmp_path, text):
    path = tmp_path / "table.tsv"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(InterfaceFileError):
        interface_files.read_table(path, interface_files.EXCEPTION_COLUMNS)


def test_a_stated_core_folder_has_to_be_right(tmp_path, monkeypatch):
    monkeypatch.setenv("SIDEREON_CORE_DIR", str(tmp_path))
    with pytest.raises(InterfaceFileError):
        interface_files.core_dir()
    (tmp_path / "interface").mkdir()
    assert interface_files.core_dir() == tmp_path


def _f64(value):
    return f"f64:{struct.pack('>d', value).hex()}"


def _case(name="a.sum", expect=None, **changes):
    case = {
        "format": 1,
        "id": name,
        "feature": "a",
        "title": "Two numbers are added.",
        "call": "sum",
        "input": {"left": 0.1, "right": 0.2},
        "expect": expect or {"values": {"sum": _f64(0.1 + 0.2)}},
    }
    return {**case, **changes}


def _sum(given, options, folder):
    if options.get("limit") == 0:
        raise CaseError("invalid_input", "limit must be positive")
    return {"sum": given["left"] + given["right"], "count": 2}


def _run(*cases, exceptions=()):
    rows = [
        dict(zip(interface_files.EXCEPTION_COLUMNS, exception))
        for exception in exceptions
    ]
    named = {case["id"]: case for case in cases}
    adapters = {"sum": _sum}
    return run_all(
        named, adapters, rows, interface_files.ROOT, lambda text, field: field in text
    )


def _error(kind, **field):
    return {"error": {"kind": kind, **field}}


def test_cases_that_agree_have_no_problem():
    refused = _case(
        "a.limit", _error("invalid_input", field="limit"), options={"limit": 0}
    )
    assert _run(_case(), refused) == (2, [])


@pytest.mark.parametrize(
    ("case", "problem"),
    [
        (_case(expect={"values": {"sum": _f64(0.3)}}), "expected 0.3"),
        (_case(expect={"values": {"count": 3}}), "expected 3"),
        (_case(expect={"values": {"count": _f64(2.0)}}), "expected 2.0"),
        (_case(expect={"values": {"rest": 1}}), "no such value"),
        (_case(expect=_error("parse")), "got a result"),
        (_case(call="product"), "no adapter"),
        (_case(options={"limit": 0}), "failed with invalid_input"),
        (_case(options={"mode": 1}), "does not use options.mode"),
        (
            _case(
                expect=_error("invalid_input", field="limit"),
                options={"limit": 0, "mode": 1},
            ),
            "does not use options.mode",
        ),
        (_case(expect=_error("parse"), options={"limit": 0}), "expected parse"),
        (
            _case(expect=_error("invalid_input", field="mode"), options={"limit": 0}),
            "does not name mode",
        ),
    ],
)
def test_a_case_that_differs_is_a_problem(case, problem):
    _ran, problems = _run(_case("a.right"), case)
    assert len(problems) == 1
    assert problem in problems[0]


def test_an_input_of_a_refused_call_is_one_that_another_case_uses():
    def refused(**inputs):
        expect = _error("invalid_input", field="limit")
        return _case("a.limit", expect, input=inputs, options={"limit": 0})

    assert _run(_case(), refused(left=0.1, right=0.2)) == (2, [])
    problem = "a.limit: the adapter does not use input."
    assert _run(_case(), refused(left=0.1, rest=1))[1] == [problem + "rest"]
    assert _run(refused(left=0.1))[1] == [problem + "left"]


def test_a_result_in_place_of_an_error_does_not_hide_an_unread_input():
    case = _case(expect=_error("parse"), options={"mode": 1})
    _ran, problems = _run(_case("a.right"), case)
    assert len(problems) == 2
    assert "got a result" in problems[0]
    assert "does not use options.mode" in problems[1]


def test_a_bias_time_has_whole_seconds():
    def bias_time(second):
        time = {"civil": [2020, 6, 25, 1, 2], "second": second}
        return _bias_time({"time": time}, {})

    assert bias_time(3.0)[0] == (2020, 177, 3723)
    with pytest.raises(CaseError, match="whole seconds"):
        bias_time(3.5)


def test_nan_agrees_only_with_the_same_bits():
    quiet, negative = "f64:7ff8000000000000", "f64:fff8000000000000"
    for stated, count in ((quiet, 0), (negative, 1)):
        case = _case(
            expect={"values": {"sum": stated}}, input={"left": quiet, "right": 0.0}
        )
        assert len(_run(case)[1]) == count


def test_an_exception_covers_only_what_it_names():
    case = _case(expect={"values": {"sum": _f64(0.3), "rest": 1}})
    reason = "Not available yet."
    both = [("a.sum", "rest", reason), ("a.sum", "sum", reason)]
    assert _run(case, exceptions=both) == (1, [])
    assert len(_run(case, exceptions=both[:1])[1]) == 1
    for unused in (("a.sum", "count", reason), ("a.other", "sum", reason)):
        assert len(_run(case, exceptions=[*both, unused])[1]) == 1
    assert len(_run(case, exceptions=[both[0], ("a.sum", "sum", " ")])[1]) == 1


def test_no_case_is_a_problem(tmp_path):
    assert load_cases(tmp_path) == {}
    assert _run() == (0, ["the engine has no case"])


@pytest.mark.parametrize(
    "changes", [{"format": 2}, {"note": ""}, {"expect": {"values": {}, "error": {}}}]
)
def test_a_case_of_another_format_is_refused(tmp_path, changes):
    folder = tmp_path / "interface" / "cases" / "a"
    folder.mkdir(parents=True)
    path = folder / "sum.json"
    path.write_text(json.dumps(_case()), encoding="utf-8")
    assert list(load_cases(tmp_path)) == ["a.sum"]
    path.write_text(json.dumps(_case(**changes)), encoding="utf-8")
    with pytest.raises(InterfaceFileError):
        load_cases(tmp_path)
