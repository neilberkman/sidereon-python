"""Run the shared cases of the engine through this package."""

import _interface_calls_formats  # noqa: F401  registers its calls
import _interface_calls_geometry  # noqa: F401  registers its calls
import interface_files
from _interface_calls import CALLS, names_field
from _interface_cases import load_cases, run_all


def test_every_shared_case_gives_the_result_of_the_engine(capsys):
    folder = interface_files.core_dir()
    exceptions = interface_files.read_table(
        interface_files.EXCEPTIONS, interface_files.EXCEPTION_COLUMNS
    )
    cases = load_cases(folder)
    ran, problems = run_all(cases, CALLS, exceptions, folder, names_field)
    with capsys.disabled():
        print(f"\n{ran} of {len(cases)} shared cases ran, {len(exceptions)} exceptions")
    assert not problems, "\n".join(problems)
