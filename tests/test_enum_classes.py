"""The members of the enum classes as keys of a dict and members of a set."""

import pytest
import sidereon


def _members(cls):
    return [value for value in vars(cls).values() if type(value) is cls]


def _enum_classes():
    found = {}
    for name in sidereon.__all__:
        cls = getattr(sidereon, name)
        if isinstance(cls, type) and hasattr(cls, "__int__") and _members(cls):
            found[name] = cls
    return found


ENUMS = _enum_classes()


def test_the_enum_classes_are_found():
    assert len(ENUMS) > 190
    assert {"GnssSystem", "ScreenKind", "AppliedIonosphere", "RelposStatus"} <= set(
        ENUMS
    )


@pytest.mark.parametrize("name", sorted(ENUMS))
def test_equal_members_have_equal_hashes(name):
    members = _members(ENUMS[name])
    assert len(set(members)) == len({int(member) for member in members})
    for member in members:
        for other in (*members, int(member)):
            if member == other:
                assert hash(member) == hash(other)


def test_an_integer_that_equals_a_member_finds_it():
    counts = {sidereon.GnssSystem.GPS: 7, sidereon.GnssSystem.GALILEO: 5}
    assert counts[sidereon.GnssSystem.GALILEO] == 5
    assert counts[int(sidereon.GnssSystem.GPS)] == 7
