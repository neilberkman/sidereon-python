"""Run the shared cases of the engine through this package's public interface.

A case names a call, its input and options, and the expected values or error. For
each call `_interface_calls.py` has one adapter. Floats are compared bit for bit.
"""

import json
import re
import struct

import numpy as np
from interface_files import InterfaceFileError

CASE_KEYS = {"format", "id", "feature", "title", "call", "input", "options", "expect"}


class CaseError(Exception):
    """The error an adapter maps an exception of the package to."""

    def __init__(self, kind, message):
        super().__init__(message)
        self.kind = kind


class Fields(dict):
    """An object of a case. It notes which of its entries an adapter has read."""

    def __init__(self, values):
        super().__init__(values)
        self._read = set()

    def __getitem__(self, key):
        self._read.add(key)
        return super().__getitem__(key)

    def get(self, key, default=None):
        self._read.add(key)
        return super().get(key, default)

    def items(self):
        self._read.update(self)
        return super().items()

    def values(self):
        self._read.update(self)
        return super().values()

    def unread(self, path):
        for key, value in super().items():
            if key not in self._read:
                yield f"{path}.{key}"
            else:
                yield from _unread(value, f"{path}.{key}")

    def read(self, path):
        for key in self._read & set(self):
            yield f"{path}.{key}"
            yield from _read(super().__getitem__(key), f"{path}.{key}")


def _read(value, path):
    if isinstance(value, Fields):
        yield from value.read(path)
    elif isinstance(value, list):
        for item in value:
            yield from _read(item, f"{path}[]")


def _unread(value, path):
    if isinstance(value, Fields):
        yield from value.unread(path)
    elif isinstance(value, list):
        for index, item in enumerate(value):
            yield from _unread(item, f"{path}[{index}]")


def _bits(text):
    digits = text[len("f64:") :]
    if len(digits) != 16:
        raise InterfaceFileError(f"{text!r} is not a 64-bit float")
    return struct.unpack(">d", bytes.fromhex(digits))[0]


def decode_input(value):
    """An input of a case with its floats decoded and its objects as `Fields`."""
    if isinstance(value, dict):
        return Fields({key: decode_input(item) for key, item in value.items()})
    if isinstance(value, list):
        return [decode_input(item) for item in value]
    if isinstance(value, str) and value.startswith("f64:"):
        return _bits(value)
    return value


def _plain(value):
    if isinstance(value, np.ndarray):
        return [_plain(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


def differences(expected, actual, path=""):
    """Where a result differs from the expected value, one text for each place."""
    actual = _plain(actual)
    if isinstance(expected, dict):
        if not isinstance(actual, dict) or set(actual) != set(expected):
            keys = sorted(actual) if isinstance(actual, dict) else actual
            return [f"{path}: expected the entries {sorted(expected)}, got {keys!r}"]
        return [
            text
            for key, item in expected.items()
            for text in differences(item, actual[key], f"{path}.{key}")
        ]
    if isinstance(expected, list):
        if not isinstance(actual, (list, tuple)) or len(actual) != len(expected):
            return [f"{path}: expected {len(expected)} entries, got {actual!r}"]
        return [
            text
            for index, item in enumerate(expected)
            for text in differences(item, actual[index], f"{path}[{index}]")
        ]
    if isinstance(expected, float):
        raise InterfaceFileError(f"{path}: an expected float is not given as f64")
    if isinstance(expected, str) and expected.startswith("f64:"):
        value = _bits(expected)
        got = struct.pack(">d", actual).hex() if isinstance(actual, float) else None
        if got != struct.pack(">d", value).hex():
            return [f"{path}: expected {value!r} ({expected}), got {actual!r} ({got})"]
        return []
    if type(expected) is not type(actual) or expected != actual:
        return [f"{path}: expected {expected!r}, got {actual!r}"]
    return []


def load_cases(folder):
    """All cases of the engine folder, by id."""
    cases = {}
    for path in sorted((folder / "interface" / "cases").glob("*/*.json")):
        case = json.loads(path.read_text(encoding="utf-8"))
        name = case.get("id", str(path))
        if case.get("format") != 1:
            raise InterfaceFileError(f"{path}: format {case.get('format')!r}")
        if set(case) - CASE_KEYS or CASE_KEYS - {"options"} - set(case):
            raise InterfaceFileError(f"{path}: entries {sorted(case)}")
        if set(case["expect"]) not in ({"values"}, {"error"}):
            raise InterfaceFileError(f"{path}: expects {sorted(case['expect'])}")
        if name in cases:
            raise InterfaceFileError(f"{path}: the id {name} occurs twice")
        cases[name] = case
    return cases


def _unused(names):
    """A problem for each input and option of a case that the adapter did not read."""
    return [("call", f"the adapter does not use {name}") for name in names]


def run_case(case, adapter, folder, names_field, used, skipped):
    """The places in which a case differs, as pairs of what and text.

    Adds the inputs and options that the adapter read to `used`. A call that is refused
    may leave some unread; those are added to `skipped`.
    """
    given = decode_input(case["input"])
    options = decode_input(case.get("options", {}))
    try:
        return _run_case(case, given, options, adapter, folder, names_field, skipped)
    finally:
        used.update(given.read("input"), options.read("options"))


def _run_case(case, given, options, adapter, folder, names_field, skipped):
    expect = case["expect"]
    try:
        result = adapter(given, options, folder / "interface")
    except CaseError as error:
        if "values" in expect:
            return [("call", f"failed with {error.kind}: {error}")]
        wanted = expect["error"]
        problems = []
        if error.kind != wanted["kind"]:
            text = f"expected {wanted['kind']}, got {error.kind}: {error}"
            problems.append(("error", text))
        if "field" in wanted and not names_field(str(error), wanted["field"]):
            text = f"the error does not name {wanted['field']}: {error}"
            problems.append(("field", text))
        skipped += [*given.unread("input"), *options.unread("options")]
        return problems
    except Exception as error:
        return [("call", f"failed with {type(error).__name__}: {error}")]
    unused = _unused([*given.unread("input"), *options.unread("options")])
    if "error" in expect:
        return [("error", f"expected {expect['error']}, got a result"), *unused]
    problems = unused
    for name, wanted in expect["values"].items():
        if name not in result:
            problems.append((name, f"{name}: no such value"))
            continue
        problems += [(name, t) for t in differences(wanted, result[name], name)]
    return problems


def run_all(cases, adapters, exceptions, folder, names_field):
    """Run the cases. Gives the number that ran and the problems."""
    problems = []
    if not cases:
        problems.append("the engine has no case")
    allowed = {}
    for row in exceptions:
        key = (row["case"], row["what"])
        if row["case"] not in cases:
            problems.append(f"{row['case']}: an exception for an unknown case")
        if not row["reason"].strip():
            problems.append(f"{row['case']}: an exception without a reason")
        if key in allowed:
            problems.append(f"{row['case']}: two exceptions for {row['what']}")
        allowed[key] = False
    ran = 0
    used = {case["call"]: set() for case in cases.values()}
    skipped = {name: [] for name in cases}
    found = {}
    for name, case in cases.items():
        call = case["call"]
        if call not in adapters:
            found[name] = [("call", f"no adapter for the call {call}")]
            continue
        ran += 1
        found[name] = run_case(
            case, adapters[call], folder, names_field, used[call], skipped[name]
        )
    for name, case in cases.items():
        # What a refused call leaves unread has to be read in another case of the call.
        unknown = [
            entry
            for entry in skipped[name]
            if re.sub(r"\[\d+\]", "[]", entry) not in used[case["call"]]
        ]
        for what, text in found[name] + _unused(unknown):
            if (name, what) in allowed:
                allowed[name, what] = True
            else:
                problems.append(f"{name}: {text}")
    for (name, what), needed in allowed.items():
        if not needed and name in cases:
            problems.append(f"{name}: the exception for {what} is not needed")
    return ran, problems
