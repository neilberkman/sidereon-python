"""The netrc file of the Earthdata login."""

import base64
import os

import pytest
from sidereon._netrc import (
    MalformedNetrc,
    basic_credentials,
    netrc_login,
    read_netrc,
)

HOST = "urs.earthdata.nasa.gov"
# HOST stands for the login host.
FILES = [
    (
        "a missing password at the end of the entry",
        ("machine HOST login bob\nmachine other login o password p\n"),
        ("bob", ""),
    ),
    (
        "a password without a value before another host",
        ("machine HOST login bob password\nmachine other login o password secretp\n"),
        MalformedNetrc,
    ),
    (
        "a login without a value before the default entry",
        ("machine HOST password p login\ndefault login o password secretp\n"),
        MalformedNetrc,
    ),
    (
        "a password without a value at the end",
        "machine HOST login bob password\n",
        MalformedNetrc,
    ),
    (
        "a commented entry before",
        (
            "# machine HOST login old password oldpw\n"
            "machine HOST login bob password new\n"
        ),
        ("bob", "new"),
    ),
    (
        "a commented entry after",
        (
            "machine HOST login bob password new\n"
            "#machine HOST login old password oldpw\n"
        ),
        ("bob", "new"),
    ),
    (
        "a commented entry behind an empty line",
        (
            "machine HOST login bob password new\n"
            "\n"
            "# machine HOST login old password oldpw\n"
        ),
        ("bob", "new"),
    ),
    (
        "a comment behind an entry",
        ("machine HOST # the archive\n login bob # me\n password new\n"),
        ("bob", "new"),
    ),
    (
        "two entries",
        ("machine HOST login a password b\nmachine HOST login c password d\n"),
        ("c", "d"),
    ),
    ("a password in quotes", 'machine HOST login bob password "a b"\n', ("bob", "a b")),
    (
        "a password that is a keyword in quotes",
        'machine HOST login bob password "machine"\n',
        ("bob", "machine"),
    ),
    ("a backslash", "machine HOST login bob password a\\b\n", ("bob", "ab")),
    (
        "a quote in a word",
        'machine HOST login bob password \\"a"b\r\n',
        ("bob", '"a"b'),
    ),
    (
        "a quote that is not closed",
        (
            'machine HOST login bob password "abc\n'
            "machine other login o password secretp\n"
        ),
        MalformedNetrc,
    ),
    (
        "a quote that is closed on another line",
        (
            'machine HOST login bob password "abc\n'
            'machine other login o password "secretp\n'
        ),
        MalformedNetrc,
    ),
    (
        "a commented machine line of another host",
        (
            "machine HOST\n"
            "login bob\n"
            "password b\n"
            "#machine other\n"
            "login o\n"
            "password secretp\n"
        ),
        MalformedNetrc,
    ),
    (
        "a user beside a login",
        "machine HOST login bob user o password secretp\n",
        MalformedNetrc,
    ),
    (
        "a backslash at the end of a line",
        ("machine HOST login bob password abc\\\ndefault login o password secretp\n"),
        MalformedNetrc,
    ),
    (
        "a backslash at the end of the file",
        "machine HOST login bob password abc\\",
        MalformedNetrc,
    ),
    (
        "a comment with a backslash at its end",
        (
            "machine HOST login bob password b #dir\\\n"
            "machine other\n"
            "login o password secretp\n"
        ),
        ("bob", "b"),
    ),
    (
        "empty quotes in the place of a keyword",
        '"" machine HOST login bob password b\n',
        MalformedNetrc,
    ),
    (
        "a macro",
        (
            "macdef init\n"
            "machine HOST login m password m\n"
            "\n"
            "machine HOST login bob password new\n"
        ),
        ("bob", "new"),
    ),
    (
        "user and account",
        "machine HOST user bob account x password new\n",
        ("bob", "new"),
    ),
    ("an unknown word", "machine HOST login bob password a b\n", MalformedNetrc),
    (
        "another host only",
        ("machine other login o password p\ndefault login d password d\n"),
        None,
    ),
    ("nothing", "", None),
]


@pytest.mark.parametrize(
    "text, expected", [f[1:] for f in FILES], ids=[f[0] for f in FILES]
)
def test_the_login_of_a_host(text, expected):
    if expected is MalformedNetrc:
        with pytest.raises(MalformedNetrc) as refused:
            netrc_login(text.replace("HOST", HOST), HOST)
        assert "secretp" not in str(refused.value)
    else:
        assert netrc_login(text.replace("HOST", HOST), HOST) == expected


@pytest.mark.skipif(os.name != "posix", reason="permissions of POSIX")
def test_the_file_in_the_home_directory_belongs_to_its_owner_alone(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("HOME", str(tmp_path))
    path = tmp_path / ".netrc"
    path.write_bytes(b"default login a password \xff\n")
    path.chmod(0o644)
    with pytest.raises(MalformedNetrc):
        read_netrc(None)
    assert read_netrc(str(path)).startswith("default login a")
    path.chmod(0o600)
    assert read_netrc(None).startswith("default login a")


@pytest.mark.parametrize(
    "password", ["p\u00e4ss".encode(), "p\u00e4ss".encode("latin-1")]
)
def test_a_password_is_sent_with_the_bytes_of_the_file(tmp_path, password):
    path = tmp_path / "netrc"
    path.write_bytes(b"machine " + HOST.encode() + b" login bob password " + password)
    login = netrc_login(read_netrc(str(path)), HOST)
    assert login is not None
    assert base64.b64decode(basic_credentials(*login)) == b"bob:" + password
