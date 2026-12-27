"""The netrc file of the Earthdata login."""

from __future__ import annotations

import base64
import os
import re
import stat
from typing import Dict, Optional, Tuple

_BETWEEN = re.compile(r"(?:[ \t\r\n]+|#[^\n]*)*")
_WORD = re.compile(
    r"[ \t\r\n]*(?:"
    r'"((?:[^"\\\r\n]|\\[^\r\n])*)"'
    r'|((?!")(?:[^\\ \t\r\n]|\\[^\r\n])+)(?![^ \t\r\n]))'
)
_MACRO_END = re.compile(r"\r?\n\r?\n")


class MalformedNetrc(ValueError):
    """The file cannot be read. The text contains nothing of it."""


class _Reader:
    def __init__(self, text: str) -> None:
        self.text = text
        self.at = 0

    def keyword(self) -> Optional[str]:
        """The next word in the place of a keyword, where a comment can stand
        too, or None at the end."""
        between = _BETWEEN.match(self.text, self.at)
        assert between is not None  # it matches the empty text
        self.at = between.end()
        return None if self.at == len(self.text) else self._word()[0]

    def value(self) -> str:
        """The word behind a keyword."""
        word, quoted = self._word()
        if not quoted and word in ("machine", "default", "macdef"):
            raise MalformedNetrc("a value is missing before the next entry")
        return word

    def skip_macro(self) -> None:
        end = _MACRO_END.search(self.text, self.at)
        self.at = len(self.text) if end is None else end.end()

    def _word(self) -> Tuple[str, bool]:
        found = _WORD.match(self.text, self.at)
        if found is None:
            raise MalformedNetrc("a word is missing or does not end on its line")
        self.at = found.end()
        quoted = found[1] is not None
        return re.sub(r"\\(.)", r"\1", found[1] if quoted else found[2]), quoted


def netrc_login(text: str, host: str) -> Optional[Tuple[str, str]]:
    """The login and password of the last entry for ``host``, each empty if the
    entry does not state it, or None without an entry.

    A malformed file is refused as a whole, because words at the wrong place can
    belong to another host: a word that is no keyword in the place of one, a
    missing value, a value stated twice in one entry, and a quote or a backslash
    at the end of a line.
    """
    reader, found = _Reader(text), None
    word = reader.keyword()
    while word is not None:
        name = None
        if word == "macdef":
            reader.skip_macro()
            word = reader.keyword()
            continue
        if word == "machine":
            name = reader.value()
        elif word != "default":
            raise MalformedNetrc("a word is no keyword")
        entry: Dict[str, str] = {}
        word = reader.keyword()
        while word in ("login", "user", "password", "account"):
            key = "login" if word == "user" else word
            if key in entry:
                raise MalformedNetrc("an entry states a value twice")
            entry[key] = reader.value()
            word = reader.keyword()
        if name == host:
            found = entry.get("login", ""), entry.get("password", "")
    return found


def read_netrc(path: Optional[str]) -> str:
    """The text of the file, by default ``.netrc`` in the home directory, which
    only its owner may read."""
    default = path is None
    with open(
        os.path.join(os.path.expanduser("~"), ".netrc") if path is None else path, "rb"
    ) as file:
        if default and os.name == "posix":
            status = os.fstat(file.fileno())
            if status.st_uid != os.getuid() or status.st_mode & (
                stat.S_IRWXG | stat.S_IRWXO
            ):
                raise MalformedNetrc("others can read or own the file")
        # Bytes that are not UTF-8 stay as they are, see `basic_credentials`.
        return file.read().decode("utf-8", "surrogateescape")


def basic_credentials(login: str, password: str) -> str:
    """The value of basic authentication, with the bytes of the file."""
    pair = f"{login}:{password}".encode("utf-8", "surrogateescape")
    return base64.b64encode(pair).decode("ascii")
