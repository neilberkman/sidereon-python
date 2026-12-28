"""Check interface/coverage.tsv against the engine and the public names.

    python scripts/check-interface.py

Needs the built package. Every feature of the pinned engine has a row that says
whether this package offers it, and under which names. Exits with 1 and lists
every problem when a row is missing, unknown, out of date or incomplete, or when
one of its names is not public in the built package and in its stub.
"""

import ast
import importlib
import sys

from interface_files import (
    COVERAGE,
    COVERAGE_COLUMNS,
    FEATURE_COLUMNS,
    ROOT,
    InterfaceFileError,
    core_dir,
    read_table,
)

SUBMODULES = (
    "acquisition",
    "data",
    "distribution",
    "exact_cache",
    "exact_sp3",
    "ntrip",
)
STATUSES = ("full", "partial", "absent")


class Stub:
    """The public names that a stub file declares."""

    def __init__(self, path):
        self.names = set()
        self.classes = {}
        self._add(ast.parse(path.read_text(encoding="utf-8")).body)

    def _add(self, body):
        for node in body:
            if isinstance(node, ast.If):
                self._add(node.body)
                self._add(node.orelse)
                continue
            self.names |= _declared(node)
            if isinstance(node, ast.ClassDef):
                members = set().union(*(_declared(item) for item in node.body))
                bases = [ast.unparse(base).split("[")[0] for base in node.bases]
                self.classes[node.name] = (members, bases)

    def has_member(self, class_name, member):
        if class_name not in self.classes:
            return False
        members, bases = self.classes[class_name]
        return member in members or any(self.has_member(b, member) for b in bases)


def _declared(node):
    if isinstance(node, (ast.Import, ast.ImportFrom)):
        return {alias.asname or alias.name for alias in node.names}
    if isinstance(node, ast.Assign):
        return {ast.unparse(target) for target in node.targets}
    if isinstance(node, ast.AnnAssign):
        return {ast.unparse(node.target)}
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        return {node.name}
    return set()


class PublicNames:
    """The names of the built package and of its stub files."""

    def __init__(self):
        self.modules = {}
        for name in ("", *SUBMODULES):
            module = importlib.import_module(f"sidereon.{name}" if name else "sidereon")
            stub = ROOT / "python" / "sidereon" / f"{name or '__init__'}.pyi"
            self.modules[name] = (module, Stub(stub))

    def problem(self, name):
        """What is wrong with a name, or None."""
        parts = name.split(".")
        if any(not part.isidentifier() or part.startswith("_") for part in parts):
            return "is not a public name"
        module_name = parts.pop(0) if parts[0] in SUBMODULES and parts[1:] else ""
        module, stub = self.modules[module_name]
        if len(parts) > 2:
            return "has too many parts"
        if parts[0] not in module.__all__:
            return "is not in the built package"
        if parts[0] not in stub.names:
            return "is not in the stub"
        if len(parts) == 2:
            owner = getattr(module, parts[0])
            if not isinstance(owner, type) or not _has_member(owner, parts[1]):
                return "is not in the built package"
            if not self._stub_has_member(module_name, parts[0], owner, parts[1]):
                return "is not in the stub"
        return None

    def _stub_has_member(self, module_name, class_name, owner, member):
        if self.modules[module_name][1].has_member(class_name, member):
            return True
        # A class that the module takes from another one is declared there.
        return any(
            getattr(module, class_name, None) is owner
            and stub.has_member(class_name, member)
            for module, stub in self.modules.values()
        )


def _has_member(owner, member):
    # A dataclass field without a default is no attribute of the class.
    return hasattr(owner, member) or any(
        member in vars(base).get("__annotations__", {}) for base in owner.__mro__
    )


def check(features, rows, name_problem):
    """The problems of the coverage rows, one text for each."""
    problems = []
    digests = {row["feature"]: row["digest"] for row in features}
    if not digests:
        problems.append("the engine lists no feature")
    covered = {row["feature"] for row in rows}
    for feature in digests:
        if feature not in covered:
            problems.append(f"{feature}: no row in {COVERAGE.name}")
    for row in rows:
        feature, status = row["feature"], row["status"]
        names, reason = row["names"].split(), row["reason"].strip()
        if feature not in digests:
            problems.append(f"{feature}: the engine has no such feature")
        elif row["digest"] != digests[feature]:
            problems.append(
                f"{feature}: digest {row['digest']}, the engine has {digests[feature]}:"
                " look at the feature again"
            )
        if status not in STATUSES:
            problems.append(f"{feature}: unknown status {status!r}")
        elif status == "full" and reason:
            problems.append(f"{feature}: a reason stands with status full")
        elif status != "full" and not reason:
            problems.append(f"{feature}: status {status} without a reason")
        if status in ("full", "partial") and not names:
            problems.append(f"{feature}: status {status} without a name")
        if status == "absent" and names:
            problems.append(f"{feature}: status absent with names")
        for name in names:
            problem = name_problem(name)
            if problem:
                problems.append(f"{feature}: {name} {problem}")
    return problems


def main():
    try:
        features = read_table(core_dir() / "interface/features.tsv", FEATURE_COLUMNS)
        rows = read_table(COVERAGE, COVERAGE_COLUMNS)
    except InterfaceFileError as error:
        print(error, file=sys.stderr)
        return 1
    problems = check(features, rows, PublicNames().problem)
    for problem in problems:
        print(problem, file=sys.stderr)
    counts = ", ".join(
        f"{sum(row['status'] == status for row in rows)} {status}"
        for status in STATUSES
    )
    print(f"{len(features)} features, {len(rows)} rows: {counts}")
    print(f"{len(problems)} problems")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
