"""Arrays of every memory layout give the bits of their plain copy.

numpy has arrays whose elements do not lie whole elements apart, such as a field of a
packed structured array, and arrays that start at any byte. The calls are in
`_array_calls.py`.
"""

import ast
from pathlib import Path

import numpy as np
import pytest
from _array_calls import CALLS, LEFT_OUT
from _helpers import bits

STUB = Path(__file__).resolve().parents[1] / "python" / "sidereon" / "__init__.pyi"


def field(values, before, after, align=False):
    """``values`` as a field between others of a structured array."""
    names = [("before", before), ("value", values.dtype), ("after", after)]
    table = np.zeros(values.shape, dtype=np.dtype(names, align=align))
    table["before"], table["after"] = 3, 7
    table["value"] = values
    return table["value"]


def wide(values):
    """Every second element of an array along each axis."""
    table = np.full([2 * n for n in values.shape], 1, dtype=values.dtype)
    every = tuple(slice(None, None, 2) for _ in values.shape)
    table[every] = values
    return table[every]


def reverse(values):
    back = tuple(slice(None, None, -1) for _ in values.shape)
    return values[back].copy()[back]


def unaligned(values):
    data = b"\1" + values.tobytes()
    return np.frombuffer(data, values.dtype, offset=1).reshape(values.shape)


LAYOUTS = {
    # Elements 12, 9 and 16 bytes apart where one has 8 bytes.
    "packed": lambda values: field(values, "S0", "i4"),
    "packed_unaligned": lambda values: field(values, "u1", "S0"),
    "aligned_field": lambda values: field(values, "S0", "i4", align=True),
    "unaligned": unaligned,
    "reversed": reverse,
    "columns": np.asfortranarray,
    "every_second": wide,
    "byte_order": lambda values: values.astype(values.dtype.newbyteorder()),
}


def outcomes(call, layouts=LAYOUTS):
    """The outcome of ``call`` with each array in turn in each layout."""
    count = 0

    def plain(values, dtype=np.float64):
        nonlocal count
        count += 1
        return np.array(values, dtype=dtype)

    expected = bits(call(plain))
    assert count > 0
    # A call that changes something or depends on more than its arguments shows here.
    assert bits(call(plain)) == expected
    count //= 2
    found = {}
    for position in range(count):
        for name in layouts:
            seen = 0

            def one(values, dtype=np.float64, name=name, position=position):
                nonlocal seen
                seen += 1
                values = np.array(values, dtype=dtype)
                if seen - 1 != position:
                    return values
                array = layouts[name](values)
                assert array.shape == values.shape
                assert np.array_equal(array, values)
                return array

            try:
                found[position, name] = bits(call(one)) == expected
            except Exception as error:
                found[position, name] = f"{type(error).__name__}: {error}"
    return found


def refused_as_documented(name, outcome):
    """A refusal: of an array that has to be contiguous, or of the other byte order."""
    if name == "byte_order":
        return outcome.startswith("TypeError: ")
    return name not in ("unaligned", "columns") and "not contiguous" in outcome


@pytest.mark.parametrize("name", CALLS)
def test_every_layout_gives_the_bits_of_the_plain_copy(name):
    wrong = {
        key: outcome
        for key, outcome in outcomes(CALLS[name]).items()
        if outcome is not True
        and not (isinstance(outcome, str) and refused_as_documented(key[1], outcome))
    }
    assert wrong == {}


def stub_functions():
    """Names of the stub's functions and methods with an array among the arguments."""

    def takes_arrays(node):
        arguments = [*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs]
        notes = [ast.unparse(a.annotation) for a in arguments if a.annotation]
        # A callable argument can take an array without the function taking one.
        notes = [note for note in notes if not note.startswith("Callable")]
        return any("NDArray" in note or "ArrayLike" in note for note in notes)

    found = set()
    for node in ast.parse(STUB.read_text(encoding="utf-8")).body:
        members = node.body if isinstance(node, ast.ClassDef) else [node]
        prefix = f"{node.name}." if isinstance(node, ast.ClassDef) else ""
        for member in members:
            if isinstance(member, ast.FunctionDef) and takes_arrays(member):
                found.add(prefix + member.name)
    return found


def test_every_function_with_an_array_argument_has_a_call():
    called = {name.split("#")[0] for name in CALLS}
    assert called.isdisjoint(LEFT_OUT)
    assert called | set(LEFT_OUT) == stub_functions()
