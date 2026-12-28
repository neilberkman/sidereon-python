"""The interface files of the pinned engine, and the tables of this package.

The engine crate ``sidereon-core`` carries a folder ``interface/`` that lists its
features and holds shared cases. This package keeps no copy of it.
"""

import json
import os
import pathlib
import subprocess

ROOT = pathlib.Path(__file__).resolve().parents[1]
COVERAGE = ROOT / "interface" / "coverage.tsv"
EXCEPTIONS = ROOT / "interface" / "case-exceptions.tsv"
FEATURE_COLUMNS = ("feature", "digest", "title", "items")
COVERAGE_COLUMNS = ("feature", "digest", "status", "names", "reason")
EXCEPTION_COLUMNS = ("case", "what", "reason")


class InterfaceFileError(Exception):
    """A file is missing or does not have the stated format."""


def core_dir():
    """The folder of the crate sidereon-core that this package is built with.

    ``SIDEREON_CORE_DIR`` states it. Without it, Cargo names the folder of the
    locked version.
    """
    stated = os.environ.get("SIDEREON_CORE_DIR")
    if stated is not None:
        folder = pathlib.Path(stated)
    else:
        command = ["cargo", "metadata", "--locked", "--format-version", "1"]
        command += ["--manifest-path", str(ROOT / "Cargo.toml")]
        run = subprocess.run(command, capture_output=True, text=True)
        if run.returncode != 0:
            raise InterfaceFileError(f"cargo metadata failed: {run.stderr.strip()}")
        packages = json.loads(run.stdout)["packages"]
        found = [p for p in packages if p["name"] == "sidereon-core"]
        if len(found) != 1:
            raise InterfaceFileError(f"{len(found)} packages named sidereon-core")
        folder = pathlib.Path(found[0]["manifest_path"]).parent
    if not (folder / "interface").is_dir():
        raise InterfaceFileError(f"{folder} has no folder interface")
    return folder


def read_table(path, columns):
    """The rows of a tab separated file as dictionaries, in the order of the file."""
    try:
        text = path.read_bytes().decode("utf-8")
    except (OSError, UnicodeDecodeError) as error:
        raise InterfaceFileError(f"{path}: {error}") from error
    header = None
    rows = []
    for number, line in enumerate(text.split("\n"), 1):
        if not line or line.startswith("#"):
            continue
        cells = line.split("\t")
        if header is None:
            header = tuple(cells)
            if header != columns:
                raise InterfaceFileError(f"{path}:{number}: header is {header}")
            continue
        if len(cells) != len(columns):
            raise InterfaceFileError(
                f"{path}:{number}: {len(cells)} cells, not {len(columns)}"
            )
        rows.append(dict(zip(columns, cells)))
    if header is None:
        raise InterfaceFileError(f"{path}: no header")
    keys = [row[columns[0]] for row in rows]
    if keys != sorted(keys):
        raise InterfaceFileError(f"{path}: rows are not sorted by {columns[0]}")
    if columns != EXCEPTION_COLUMNS and len(set(keys)) != len(keys):
        raise InterfaceFileError(f"{path}: a {columns[0]} occurs twice")
    return rows
