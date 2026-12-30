"""Arrays of every memory layout give the bits of their plain copy.

numpy has arrays whose elements do not lie whole elements apart, such as a field of a
packed structured array, and arrays that start at any byte. The calls are in
`_array_calls.py`.
"""

import ast
from pathlib import Path

import numpy as np
import pytest
import sidereon as s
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


# Functions whose calls make another number of arrays than the stub has for them:
# the number made and the number in the stub.
OTHER_NUMBER = {
    "TecGrid.__init__": (5, 6),  # One argument takes arrays of two element types.
    "least_squares": (6, 4),  # Two calls take `t` and `y`.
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


def refused_as_documented(name, position, layout, outcome):
    """A refusal: of the other byte order, or of outputs that are not aligned."""
    if layout == "byte_order":
        return outcome.startswith("TypeError: ")
    return (
        name == "ppp_filter_update"
        and position in (0, 1)
        and layout in ("packed", "packed_unaligned", "unaligned")
        and outcome == "PppFilterError: expected aligned float64 outputs"
    )


@pytest.mark.parametrize("name", CALLS)
def test_every_layout_gives_the_bits_of_the_plain_copy(name):
    wrong = {
        key: outcome
        for key, outcome in outcomes(CALLS[name]).items()
        if outcome is not True
        and not (
            isinstance(outcome, str) and refused_as_documented(name, *key, outcome)
        )
    }
    assert wrong == {}


@pytest.mark.parametrize("byte", [2, 128, 254, 255])
@pytest.mark.parametrize(
    "name",
    ["TecGrid.__init__", "TecGridSamples.__init__", "TecGridSamples.__init__#valid"],
)
def test_every_byte_of_a_mask_but_zero_is_true(name, byte):
    masks = []

    def of_bytes(values, dtype=np.float64):
        values = np.array(values, dtype=dtype)
        if values.dtype != bool:
            return values
        masks.append((values.astype(np.uint8) * byte).astype(np.uint8).view(bool))
        assert masks[-1].astype(int).tolist() == values.astype(int).tolist()
        return masks[-1]

    assert bits(CALLS[name](of_bytes)) == bits(CALLS[name](np.array))
    assert masks


# Functions that check a shape, with the position of the array.
CHECKED = [
    ("dcm_to_quaternion", 0),
    ("covariance6_km_to_m", 0),
    ("error_ellipse_2x2", 0),
    ("error_ellipse_2x2_unit", 0),
    ("geodetic_to_ecef", 0),
    ("egm96_undulations_deg", 0),
    ("DtedTerrain.height_batch", 0),
    ("DtedTerrain.height_batch_with_validity", 0),
    ("MmapTerrain.height_batch", 0),
    ("leap_seconds_batch", 0),
    ("ReceiverGrid.from_ecef_m", 0),
    ("screen_catalog_pairs", 0),
    ("geometry_cofactor_from_design_rows", 0),
    ("correlate", 0),
    ("solve_dense_qp", 0),
    ("solve_dense_qp", 1),
    ("solve_dense_qp", 2),
    ("solve_dense_qp", 3),
    ("Dop.from_az_el", 0),
    ("Dop.from_az_el", 1),
    ("Dop.from_az_el", 2),
    ("gnss_dop", 1),
    ("geometry_cofactor", 1),
    ("sun_angle", 0),
    ("phase_angle", 2),
    ("gcrs_to_itrs", 1),
    ("teme_to_gcrs", 2),
    ("observe_batch", 1),
    ("predict_batch", 1),
    ("TecGrid.__init__", 3),
    ("TecGrid.__init__", 4),
    *(("TecGridSamples.__init__", position) for position in range(9)),
]


@pytest.mark.parametrize("name, position", CHECKED)
def test_a_wrong_shape_is_refused_before_the_array_is_copied(name, position):
    """An array of one element in memory whose copy would take terabytes."""
    count, shapes = 0, []

    def huge(values, dtype=np.float64):
        nonlocal count
        count += 1
        values = np.array(values, dtype=dtype)
        if count - 1 != position:
            return values
        data = b"\1" * (values.itemsize + 1)
        one = np.frombuffer(data, values.dtype, count=1, offset=1)
        shapes.append([2**42, 2**21, 2**14][values.ndim - 1 :][:1] * values.ndim)
        return np.broadcast_to(one.reshape([1] * values.ndim), shapes[0])

    with pytest.raises((ValueError, s.SidereonError)):
        CALLS[name](huge)
    assert shapes


def stub_functions():
    """The number of array arguments of the stub's functions that have any."""

    def arrays(node):
        arguments = [*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs]
        notes = [ast.unparse(a.annotation) for a in arguments if a.annotation]
        # A callable argument can take an array without the function taking one.
        notes = [note for note in notes if not note.startswith("Callable")]
        return sum(note.count("NDArray") + note.count("ArrayLike") for note in notes)

    found = {}
    for node in ast.parse(STUB.read_text(encoding="utf-8")).body:
        members = node.body if isinstance(node, ast.ClassDef) else [node]
        prefix = f"{node.name}." if isinstance(node, ast.ClassDef) else ""
        for member in members:
            if isinstance(member, ast.FunctionDef) and arrays(member):
                name = prefix + member.name
                found[name] = max(found.get(name, 0), arrays(member))
    return found


def test_every_array_argument_has_a_call():
    called = {}
    for name, call in CALLS.items():
        made = []

        def counted(values, dtype=np.float64, made=made):
            made.append(np.array(values, dtype=dtype))
            return made[-1]

        call(counted)
        name = name.split("#")[0]
        called[name] = called.get(name, 0) + len(made)
    assert set(called).isdisjoint(LEFT_OUT)
    wanted = stub_functions()
    assert set(called) | set(LEFT_OUT) == set(wanted)
    differ = {n: (k, wanted[n]) for n, k in called.items() if k != wanted[n]}
    assert differ == OTHER_NUMBER
