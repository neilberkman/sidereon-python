"""Runtime-vs-stub drift checks for the exported package surface."""

import ast
import datetime as dt
import enum
import importlib
import importlib.util
import inspect
import os
import pathlib
import subprocess
import sys

import numpy as np
import pytest
import sidereon
from _helpers import CORE_FIXTURES, sp3_bytes_for_date

ROOT = pathlib.Path(__file__).resolve().parents[1]
STUB = ROOT / "python" / "sidereon" / "__init__.pyi"
STUB_MODULES = (
    "",
    "acquisition",
    "data",
    "distribution",
    "exact_cache",
    "exact_sp3",
    "ntrip",
)
INSTANCE_ONLY_STUB_ATTRIBUTES = {
    "AlmanacError": {"detail"},
    "EopFileError": {"detail"},
    "ErpError": {"detail"},
    "GeoidLookupError": {"detail"},
    "HorizonMaskError": {"detail"},
    "LambdaSearchLimitError": {"detail"},
    "AnalyticPropagationError": {"detail"},
    "DeError": {"detail"},
    "CoverageError": {"detail"},
    "DopError": {"detail"},
    "PppFilterError": {"detail"},
    "RelposError": {"detail"},
    "GnssAttitudeError": {"detail"},
    "GnssBlockError": {"detail"},
    "IcgemError": {"detail"},
    "OrbitParameterFitError": {"detail"},
    "OrbitScoreError": {"detail"},
    "RtklibSppError": {"detail"},
    "BiasError": {"kind", "details"},
    "ExactSp3ValidationError": {"kind", "detail"},
    "ScenarioError": {"detail"},
    "ShadowGradientError": {"detail"},
}


# inspect reads no signature of these classes before Python 3.10.
needs_class_signatures = pytest.mark.skipif(
    sys.version_info < (3, 10), reason="needs signatures of extension classes"
)


def _stub_module():
    return ast.parse(STUB.read_text(encoding="utf-8"), filename=str(STUB))


def _stub_defs():
    functions = {}
    classes = {}
    variables = set()
    for node in _stub_module().body:
        if isinstance(node, ast.FunctionDef):
            functions[node.name] = _param_names(node)
        elif isinstance(node, ast.ClassDef):
            classes[node.name] = _class_attrs(node)
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    variables.add(target.id)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            variables.add(node.target.id)
    return functions, classes, variables


def _param_names(node):
    params = [arg.arg for arg in [*node.args.posonlyargs, *node.args.args]]
    params.extend(arg.arg for arg in node.args.kwonlyargs)
    return [name for name in params if name not in {"self", "cls"}]


def _class_attrs(node):
    attrs = set()
    for item in node.body:
        if isinstance(item, ast.FunctionDef):
            if item.name != "__init__":
                attrs.add(item.name)
        elif isinstance(item, ast.Assign):
            for target in item.targets:
                if isinstance(target, ast.Name):
                    attrs.add(target.id)
        elif isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name):
            attrs.add(item.target.id)
    return attrs


def _runtime_param_names(obj):
    signature = inspect.signature(obj)
    names = []
    for param in signature.parameters.values():
        if param.kind in {
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        }:
            names.append(param.name)
    return [name for name in names if name not in {"self", "cls"}]


@pytest.mark.parametrize("name", STUB_MODULES)
def test_exported_names_are_stubbed(name):
    module = importlib.import_module(f"sidereon.{name}" if name else "sidereon")
    path = STUB.with_name(f"{name or '__init__'}.pyi")
    declared = set()
    for node in ast.parse(path.read_text(encoding="utf-8")).body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            declared |= {alias.asname or alias.name for alias in node.names}
        elif isinstance(node, ast.Assign):
            declared |= {ast.unparse(target) for target in node.targets}
        elif isinstance(node, ast.AnnAssign):
            declared.add(ast.unparse(node.target))
        else:
            declared.add(getattr(node, "name", None))
    assert not set(module.__all__) - declared


def test_stub_function_parameter_names_match_runtime():
    functions, _classes, _variables = _stub_defs()
    mismatches = []
    for name in sidereon.__all__:
        if name not in functions:
            continue
        obj = getattr(sidereon, name)
        if inspect.isclass(obj):
            continue
        try:
            runtime = _runtime_param_names(obj)
        except (TypeError, ValueError):
            mismatches.append((name, "uninspectable", functions[name]))
            continue
        if runtime != functions[name]:
            mismatches.append((name, runtime, functions[name]))
    assert mismatches == []


def test_stubbed_class_attributes_exist_at_runtime():
    _functions, classes, _variables = _stub_defs()
    missing = []
    for name in sidereon.__all__:
        if name not in classes:
            continue
        cls = getattr(sidereon, name)
        for attr in classes[name]:
            if attr in INSTANCE_ONLY_STUB_ATTRIBUTES.get(name, set()):
                continue
            if not hasattr(cls, attr):
                missing.append(f"{name}.{attr}")
    assert missing == []


@needs_class_signatures
def test_engine_option_constructor_parameters_match_stubs():
    options = {
        "AlmanacParseOptions",
        "AlmanacWriteOptions",
        "AltitudeClamp",
        "BodyObserveOptions",
        "C04ConversionOptions",
        "DopplerVelocityOptions",
        "ErpEvalOptions",
        "FinalsConversionOptions",
        "GeodesicPolygonOptions",
        "GeoidGridSpec",
        "HorizonMaskOptions",
        "InertialFilterConfig",
        "IonexInstantSlantRequest",
        "IonexSlantRequest",
        "LambdaSearchOptions",
        "NmeaParseOptions",
        "OrbitFitOptions",
        "QpOptions",
        "RelposOptions",
        "Sp3ContinuityOptions",
        "SppPlacementOptions",
        "TcaCatalogScreeningOptions",
        "ZwdEpoch",
        "ZwdProfile",
        "ZwdSlantOptions",
    }
    checked = set()
    for node in _stub_module().body:
        if isinstance(node, ast.ClassDef) and node.name in options:
            constructor = next(
                member
                for member in node.body
                if isinstance(member, ast.FunctionDef) and member.name == "__init__"
            )
            assert _runtime_param_names(getattr(sidereon, node.name)) == _param_names(
                constructor
            ), node.name
            checked.add(node.name)
    assert checked == options


def test_request_field_method_parameters_match_stubs():
    methods = {
        "Ionex": {
            "slant_delay",
            "slant_delay_with_policy",
            "slant_delay_at_instant",
            "slant_delay_at_instant_with_policy",
        },
        "IonexSelection": {"slant_delay", "slant_delay_at_instant"},
        "ForceModelKind": {"two_body_j2"},
        "TropoModel": {"saastamoinen", "zwd_altitude_scaled"},
        "Sp3": {"check_continuity", "continuity_verdict"},
    }
    checked = set()
    for node in _stub_module().body:
        if not isinstance(node, ast.ClassDef) or node.name not in methods:
            continue
        for member in node.body:
            if (
                isinstance(member, ast.FunctionDef)
                and member.name in methods[node.name]
            ):
                runtime = getattr(getattr(sidereon, node.name), member.name)
                assert _runtime_param_names(runtime) == _param_names(member), (
                    node.name,
                    member.name,
                )
                checked.add((node.name, member.name))
    assert checked == {(cls, name) for cls, names in methods.items() for name in names}


def test_time_scale_stub_members_match_runtime():
    _functions, classes, _variables = _stub_defs()
    declared = classes["TimeScale"] - {"abbrev", "__hash__", "__repr__"}
    runtime = {
        name
        for name, value in vars(sidereon.TimeScale).items()
        if isinstance(value, sidereon.TimeScale)
    }
    assert declared == runtime


def test_instance_only_stub_attribute_allowlist_is_exact():
    assert INSTANCE_ONLY_STUB_ATTRIBUTES == {
        "AlmanacError": {"detail"},
        "EopFileError": {"detail"},
        "ErpError": {"detail"},
        "GeoidLookupError": {"detail"},
        "HorizonMaskError": {"detail"},
        "LambdaSearchLimitError": {"detail"},
        "AnalyticPropagationError": {"detail"},
        "DeError": {"detail"},
        "CoverageError": {"detail"},
        "DopError": {"detail"},
        "PppFilterError": {"detail"},
        "RelposError": {"detail"},
        "GnssAttitudeError": {"detail"},
        "GnssBlockError": {"detail"},
        "IcgemError": {"detail"},
        "OrbitParameterFitError": {"detail"},
        "OrbitScoreError": {"detail"},
        "RtklibSppError": {"detail"},
        "BiasError": {"kind", "details"},
        "ExactSp3ValidationError": {"kind", "detail"},
        "ScenarioError": {"detail"},
        "ShadowGradientError": {"detail"},
    }
    _functions, classes, _variables = _stub_defs()
    assert INSTANCE_ONLY_STUB_ATTRIBUTES["BiasError"] <= classes["BiasError"]
    assert (
        INSTANCE_ONLY_STUB_ATTRIBUTES["ExactSp3ValidationError"]
        <= classes["ExactSp3ValidationError"]
    )
    assert INSTANCE_ONLY_STUB_ATTRIBUTES["ScenarioError"] <= classes["ScenarioError"]


def test_bias_error_instance_fields_match_stub():
    with pytest.raises(sidereon.BiasError) as captured:
        sidereon.parse_bias_sinex(b"not a SINEX bias file\n")

    assert type(captured.value.kind) is str
    assert type(captured.value.details) is dict


def _sp3_start_mismatch_inputs():
    fixture_path = (
        pathlib.Path(CORE_FIXTURES) / "sp3" / "COD0MGXFIN_20201770000_01D_05M_ORB.SP3"
    )
    sp3_date = dt.date(2026, 6, 25)
    shifted = sp3_bytes_for_date(fixture_path.read_bytes(), sp3_date)
    lines = shifted.decode("ascii").splitlines()
    lines[0] = lines[0].replace("0.00000000", "0.00000001", 1)
    content = ("\n".join(lines) + "\n").encode("ascii")
    request = sidereon.ExactSp3Request(sp3_date, "01D", "05M")
    return content, request


def test_exact_sp3_validation_error_instance_fields_match_stub():
    assert not hasattr(sidereon.ExactSp3ValidationError, "kind")
    assert not hasattr(sidereon.ExactSp3ValidationError, "detail")

    direct = sidereon.ExactSp3ValidationError("untyped validation failure")
    assert direct.kind is None
    assert direct.detail is None
    assert "kind" in direct.__dict__
    assert "detail" in direct.__dict__

    with pytest.raises(sidereon.ExactSp3ValidationError) as default_captured:
        sidereon.ExactSp3Request(
            "not-a-date",
            "01D",
            "05M",  # type: ignore[arg-type]
        )

    default_err = default_captured.value
    assert default_err.kind is None
    assert default_err.detail is None
    assert "kind" in default_err.__dict__
    assert "detail" in default_err.__dict__

    content, request = _sp3_start_mismatch_inputs()
    with pytest.raises(sidereon.ExactSp3ValidationError) as mismatch_captured:
        sidereon.parse_exact_sp3(content, request)

    err = mismatch_captured.value
    assert "kind" in err.__dict__
    assert "detail" in err.__dict__
    assert type(err.kind) is str
    assert err.kind == "declared_start_mismatch"
    assert type(err.detail) is dict
    assert err.detail["kind"] == "declared_start_mismatch"
    assert type(err.detail["requested_j2000_s"]) is float
    assert type(err.detail["declared_j2000_s"]) is float
    assert type(err.detail["requested_tick"]) is str
    assert type(err.detail["declared_tick"]) is str
    assert err.detail["requested_tick"] != err.detail["declared_tick"]


def test_code_dcb_option_requiredness_matches_runtime():
    functions = {
        node.name: node
        for node in _stub_module().body
        if isinstance(node, ast.FunctionDef)
    }
    for name in (
        "parse_code_dcb",
        "parse_code_dcb_lossy",
        "load_code_dcb",
        "load_code_dcb_lossy",
    ):
        runtime_parameter = inspect.signature(getattr(sidereon, name)).parameters[
            "options"
        ]
        assert runtime_parameter.default is inspect.Parameter.empty

        stub = functions[name]
        positional = [*stub.args.posonlyargs, *stub.args.args]
        first_default = len(positional) - len(stub.args.defaults)
        option_index = next(
            index
            for index, parameter in enumerate(positional)
            if parameter.arg == "options"
        )
        assert option_index < first_default


def test_selector_declarations_match_runtime_classes():
    names = (
        "TlePolicy",
        "SlipReason",
        "VelocityObservable",
        "ReducedOrbitModel",
        "ReducedOrbitFrame",
        "OrbitType",
        "ProjVgridshiftArithmetic",
        "SeasonKind",
        "MoonPhaseKind",
        "PlanetaryEventKind",
        "CulminationKind",
        "EclipseKind",
        "Planet",
        "SbasSolveMode",
        "CovarianceFrame",
        "FusionFilterKind",
        "ErrorStateLayout",
        "TimeScale",
        "ObservabilityTier",
        "Ut1ProviderRole",
        "ActiveProvenanceStatus",
        "Technique",
        "BroadcastFitMessage",
        "ComparedSource",
        "EclipseSeasonLimit",
        "SatelliteEventKind",
        "UntestedReason",
        "FitTarget",
        "SatelliteSelection",
    )
    classes = {
        node.name: node
        for node in _stub_module().body
        if isinstance(node, ast.ClassDef)
    }
    for name in names:
        assert not issubclass(getattr(sidereon, name), enum.Enum)
        assert classes[name].bases == []


def test_selector_variant_annotations_match_runtime():
    typed_selectors = (
        "ObservabilityTier",
        "ActiveProvenanceStatus",
        "Ut1ProviderRole",
        "Technique",
        "BroadcastFitMessage",
        "ComparedSource",
        "EclipseSeasonLimit",
        "SatelliteEventKind",
        "UntestedReason",
        "FitTarget",
        "SatelliteSelection",
    )
    classes = {
        node.name: node
        for node in _stub_module().body
        if isinstance(node, ast.ClassDef)
    }
    for name in typed_selectors:
        cls = getattr(sidereon, name)
        runtime_variants = {
            attr for attr, value in vars(cls).items() if isinstance(value, cls)
        }
        assert runtime_variants, f"{name} has no runtime selector variants"

        node = classes[name]
        untyped_assigns = [
            target.id
            for item in node.body
            if isinstance(item, ast.Assign)
            for target in item.targets
            if isinstance(target, ast.Name)
        ]
        assert untyped_assigns == [], (
            f"{name} stub has untyped class assignments: {untyped_assigns}"
        )

        annotated = {
            item.target.id: ast.unparse(item.annotation)
            for item in node.body
            if isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name)
        }
        assert annotated == {attr: name for attr in runtime_variants}, (
            f"{name} stub variant annotations do not match runtime variants"
        )


def test_selector_stub_variants_typecheck_with_mypy(tmp_path: pathlib.Path):
    if importlib.util.find_spec("mypy") is None:
        pytest.skip("mypy is not installed")

    snippet = tmp_path / "check_selector_stubs.py"
    snippet.write_text(
        "\n".join(
            [
                "import sidereon",
                "",
                "def check_typed_calls(",
                "    timeline: sidereon.SatelliteTimeline,",
                "    report: sidereon.SatelliteEventReport,",
                "    event: sidereon.SatelliteEvent,",
                "    untested: sidereon.UntestedInterval,",
                "    record: sidereon.HasCodeBiasIngestionRecord,",
                "    ecc: sidereon.Eccentricity,",
                "    quality: sidereon.GeometryQuality,",
                ") -> None:",
                "    opts_a = sidereon.BroadcastFitOptions(",
                "        message=sidereon.BroadcastFitMessage.GPS_CNAV",
                "    )",
                "    opts_b = sidereon.BroadcastFitOptions.for_message(",
                "        sidereon.BroadcastFitMessage.GPS_LNAV",
                "    )",
                "    msg_lnav = sidereon.BroadcastFitMessage.GPS_LNAV",
                "    msg_cnav = sidereon.BroadcastFitMessage.GPS_CNAV",
                "    _fit_iv: float = msg_lnav.nominal_fit_interval_s()",
                "    _step_s: float = msg_cnav.reference_time_step_s()",
                "    _nav: sidereon.NavMessage = msg_lnav.nav_message()",
                "    _labels: list[str] = [",
                "        sidereon.BroadcastFitMessage.GPS_LNAV.label,",
                "        sidereon.Technique.GNSS.label,",
                "        sidereon.ComparedSource.PREDICTED.label,",
                "        sidereon.Ut1ProviderRole.ORIENTATION.label,",
                "        sidereon.SatelliteEventKind.MANEUVER.label,",
                "        sidereon.UntestedReason.RUN_END.label,",
                "        sidereon.FitTarget.ORBIT.label,",
                "        sidereon.ObservabilityTier.NOMINAL.label,",
                "    ]",
                "    _events = timeline.events_of(",
                "        sidereon.SatelliteEventKind.MANEUVER",
                "    )",
                "    _arcs_a = timeline.event_free_arcs(sidereon.FitTarget.ORBIT)",
                "    _arcs_b = report.event_free_arcs(",
                "        sidereon.FitTarget.ORBIT_AND_CLOCK",
                "    )",
                "    _season_opts = sidereon.SeasonOptions(",
                "        limit=sidereon.EclipseSeasonLimit.PENUMBRA",
                "    )",
                "    _orbit_opts = sidereon.Sp3OrbitEventOptions(",
                "        satellites=sidereon.SatelliteSelection.ALL",
                "    )",
                "    _checks: list[bool] = [",
                "        opts_a.message == sidereon.BroadcastFitMessage.GPS_CNAV,",
                "        opts_b.message == sidereon.BroadcastFitMessage.GPS_LNAV,",
                "        event.kind == sidereon.SatelliteEventKind.MANEUVER,",
                "        untested.reason == sidereon.UntestedReason.GAP_TOO_LONG,",
                "        record.resulting_status",
                "        == sidereon.ActiveProvenanceStatus.ACTIVE_HAS_USABLE,",
                "        ecc.technique == sidereon.Technique.GNSS,",
                "        quality.tier == sidereon.ObservabilityTier.NOMINAL,",
                "        sidereon.ComparedSource.PREDICTED",
                "        != sidereon.ComparedSource.TRUTH,",
                "        sidereon.Ut1ProviderRole.ORIENTATION",
                "        != sidereon.Ut1ProviderRole.PROPAGATION,",
                "        _season_opts.limit == sidereon.EclipseSeasonLimit.PENUMBRA,",
                "        _orbit_opts.satellites == sidereon.SatelliteSelection.ALL,",
                "    ]",
                "    assert _fit_iv > 0.0 and _step_s > 0.0 and _nav is not None",
                "    assert len(_labels) == 8 and _events is not None",
                "    assert _arcs_a is not None and _arcs_b is not None",
                "    assert len(_checks) == 11",
                "",
            ]
        ),
        encoding="utf-8",
    )

    env = os.environ.copy()
    existing_mypypath = env.get("MYPYPATH")
    stub_root = str(ROOT / "python")
    env["MYPYPATH"] = (
        stub_root
        if not existing_mypypath
        else f"{stub_root}{os.pathsep}{existing_mypypath}"
    )

    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "mypy",
            "--strict-equality",
            "--no-incremental",
            "--cache-dir",
            str(tmp_path / ".mypy_cache"),
            str(snippet),
        ],
        cwd=str(ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


KINDS = {
    inspect.Parameter.VAR_POSITIONAL: "*",
    inspect.Parameter.KEYWORD_ONLY: "keyword",
    inspect.Parameter.VAR_KEYWORD: "**",
}


def _stub_functions(body, owner):
    """Every function of a stub with its runtime object and owning class."""
    for node in body:
        value = getattr(owner, node.name, None) if hasattr(node, "name") else None
        if isinstance(node, ast.ClassDef) and value is not None:
            yield from _stub_functions(node.body, value)
        elif isinstance(node, ast.FunctionDef):
            marks = {ast.unparse(mark).split(".")[-1] for mark in node.decorator_list}
            if marks & {"overload", "property", "setter"}:
                continue
            bound = inspect.isclass(owner) and "staticmethod" not in marks
            if node.name == "__init__":
                yield node, owner, owner, bound
            elif not node.name.startswith("__"):
                yield node, value, owner, bound


def _stub_parameters(node, bound):
    args = node.args
    positional = [*args.posonlyargs, *args.args]
    blank = [None] * (len(positional) - len(args.defaults))
    rows = [
        (arg.arg, "", default)
        for arg, default in zip(positional, [*blank, *args.defaults])
    ][bound:]
    if args.vararg:
        rows.append((args.vararg.arg, "*", None))
    rows += [
        (arg.arg, "keyword", default)
        for arg, default in zip(args.kwonlyargs, args.kw_defaults)
    ]
    if args.kwarg:
        rows.append((args.kwarg.arg, "**", None))
    return rows


@needs_class_signatures
@pytest.mark.parametrize("name", STUB_MODULES)
def test_stub_parameters_and_defaults_match_the_runtime(name):
    module = importlib.import_module(f"sidereon.{name}" if name else "sidereon")
    path = STUB.with_name(f"{name or '__init__'}.pyi")
    wrong = []
    for node, function, owner, bound in _stub_functions(
        ast.parse(path.read_text(encoding="utf-8")).body, module
    ):
        where = f"{path.name}:{node.lineno} {node.name}"
        if function is None:
            wrong.append(f"{where} does not exist")
            continue
        try:
            signature = inspect.signature(function)
        except (TypeError, ValueError):
            continue
        runtime = {
            key: (KINDS.get(value.kind, ""), value.default)
            for key, value in signature.parameters.items()
            if key not in ("self", "cls")
        }
        stub = _stub_parameters(node, bound)
        if "**" in {kind for kind, _ in runtime.values()}:
            # The stub names options that the function passes on.
            stub = [row for row in stub if row[0] in runtime]
        if [row[:2] for row in stub] != [(key, runtime[key][0]) for key in runtime]:
            wrong.append(f"{where}: {[row[0] for row in stub]} != {list(runtime)}")
            continue
        for parameter, _, default in stub:
            actual = runtime[parameter][1]
            if (default is None) != (actual is inspect.Parameter.empty):
                wrong.append(f"{where}: {parameter} has a default on one side only")
            elif default is None or ast.unparse(default) == "...":
                continue
            elif actual is ... and node.name == "__init__":
                # The signature cannot show the value, the default object can.
                stated = eval(ast.unparse(default), vars(module))
                if getattr(owner(), parameter) != stated:
                    wrong.append(f"{where}: {parameter} is not {stated!r}")
            elif actual is ... or ast.literal_eval(default) != actual:
                wrong.append(f"{where}: {parameter} = {ast.unparse(default)}")
    assert not wrong, "\n".join(wrong)


def test_enum_declarations_match_runtime_classes():
    enum_claims = (
        node.name
        for node in _stub_module().body
        if isinstance(node, ast.ClassDef)
        and any(
            ast.unparse(base) in {"enum.Enum", "enum.IntEnum"} for base in node.bases
        )
    )
    for name in enum_claims:
        assert issubclass(getattr(sidereon, name), enum.Enum)


def test_fixed_vector_declarations_match_list_runtime_contract():
    expected = {
        "CorrectedImuIncrement": {
            "delta_theta_rad": "list[float]",
            "delta_velocity_mps": "list[float]",
        },
        "EphemerisQueryState": {
            "position_ecef_m": "list[float]",
        },
        "GnssFixMeasurement": {
            "velocity_ecef_mps": "list[float] | None",
        },
        "ImuBias": {
            "accel_mps2": "list[float]",
            "gyro_rps": "list[float]",
        },
        "ImuSample": {
            "angular_rate_rps": "list[float] | None",
            "delta_theta_rad": "list[float] | None",
            "delta_velocity_mps": "list[float] | None",
            "specific_force_mps2": "list[float] | None",
        },
        "InertialFilter": {
            "last_body_rate_wrt_ecef_rps": "list[float]",
        },
        "InertialFilterSnapshot": {
            "last_body_rate_wrt_ecef_rps": "list[float]",
        },
        "LooseCouplingConfig": {
            "lever_arm_body_m": "list[float]",
        },
        "MovingBaselineEpoch": {
            "base_position_m": "list[float]",
        },
        "MovingBaselineEpochSolution": {
            "base_position_m": "list[float]",
            "baseline_m": "list[float]",
        },
        "PppFixedSolution": {
            "position_m": "list[float]",
        },
        "PppFloatSolution": {
            "position_m": "list[float]",
        },
        "PppFloatState": {
            "position_m": "list[float]",
        },
        "PreciseEphemerisAccuracySample": {
            "position_variance_m2": "list[Sp3AccuracyValue]",
        },
        "RinexSppEpochInputs": {
            "initial_guess": "list[float]",
        },
        "RinexWideLaneFixedRtkSolution": {
            "fixed_baseline_m": "list[float]",
            "float_baseline_m": "list[float]",
        },
        "RtcmGlonassCodePhaseBiases": {
            "biases_m": "list[float | None]",
        },
        "RtkArcConfig": {
            "base": "list[float]",
            "initial_baseline_m": "list[float]",
        },
        "RtkArcEpoch": {
            "velocity_mps": "list[float] | None",
        },
        "RtkArcEpochSolution": {
            "float_baseline_m": "list[float]",
            "reported_baseline_m": "list[float]",
        },
        "RtkDualFrequencyArcEpoch": {
            "velocity_mps": "list[float] | None",
        },
        "RtkEpoch": {
            "velocity_mps": "list[float] | None",
        },
        "RtkFilterState": {
            "baseline_m": "list[float]",
        },
        "RtkFixedConfig": {
            "base": "list[float]",
            "initial_baseline_m": "list[float]",
        },
        "RtkFixedSolution": {
            "fixed_baseline_m": "list[float]",
            "float_baseline_m": "list[float]",
        },
        "RtkFloatConfig": {
            "base": "list[float]",
            "initial_baseline_m": "list[float]",
        },
        "RtkFloatSolution": {
            "baseline_m": "list[float]",
        },
        "RtkIonosphereFreeArcConfig": {
            "base": "list[float]",
            "initial_baseline_m": "list[float]",
        },
        "RtkSatMeasurement": {
            "base_tx_pos": "list[float]",
            "pos": "list[float]",
            "rover_tx_pos": "list[float]",
        },
        "RtkStaticArcConfig": {
            "base": "list[float]",
        },
        "RtkWideLaneArcConfig": {
            "base": "list[float]",
        },
        "Sp3AccuracyCodeGroup": {
            "axis_exponents": "list[int | None]",
        },
        "Sp3PositionClockAccuracy": {
            "position_sigma_m": "list[Sp3AccuracyValue]",
        },
        "Sp3VelocityAccuracy": {
            "velocity_sigma_m_s": "list[Sp3AccuracyValue]",
        },
        "SppConfig": {
            "initial_guess": "list[float]",
        },
        "SppKlobucharCoeffs": {
            "alpha": "list[float]",
            "beta": "list[float]",
        },
        "StaticReferenceCarrierSolution": {
            "baseline_vector_m": "list[float]",
            "position_m": "list[float]",
        },
        "StaticReferenceCodeSolution": {
            "baseline_vector_m": "list[float]",
            "position_m": "list[float]",
        },
        "StaticReferenceStationSolution": {
            "baseline_vector_m": "list[float]",
            "position_m": "list[float]",
        },
        "StaticSolveOptions": {
            "initial_position_m": "list[float] | None",
        },
        "StationDisplacement": {
            "ecef_m": "list[float]",
            "ocean_loading_ecef_m": "list[float] | None",
            "pole_tide_ecef_m": "list[float] | None",
            "solid_earth_tide_ecef_m": "list[float] | None",
        },
        "StationDisplacementPosition": {
            "ecef_m": "list[float] | None",
        },
        "TightCouplingConfig": {
            "lever_arm_body_m": "list[float]",
        },
        "VelocityMatchedTrajectory": {
            "endpoint_position_correction_ecef_m": "list[float]",
            "endpoint_velocity_correction_ecef_mps": "list[float]",
        },
        "PositionOptionalClock": {
            "position_ecef_m": "list[float]",
        },
    }
    classes = {
        node.name: node
        for node in _stub_module().body
        if isinstance(node, ast.ClassDef)
    }
    for class_name, properties in expected.items():
        methods = {
            node.name: node
            for node in classes[class_name].body
            if isinstance(node, ast.FunctionDef)
        }
        for property_name, annotation in properties.items():
            assert ast.unparse(methods[property_name].returns) == annotation

    klobuchar = sidereon.SppKlobucharCoeffs()
    bias = sidereon.ImuBias()
    sample = sidereon.ImuSample.rate(1.0, [1.0, 2.0, 3.0], [0.1, 0.2, 0.3])
    corrected = sidereon.CorrectedImuIncrement(
        1.0, [1.0, 2.0, 3.0], [0.1, 0.2, 0.3], 1.0
    )
    measurement = sidereon.GnssFixMeasurement.position_velocity(
        1.0,
        [1.0, 2.0, 3.0],
        [0.1, 0.2, 0.3],
        np.eye(6, dtype=np.float64),
        6,
    )
    position = sidereon.StationDisplacementPosition.from_ecef_m([1.0, 2.0, 3.0])
    ppp_state = sidereon.PppFloatState(
        position_m=[1.0, 2.0, 3.0], clocks_m=[], ambiguities_m={}
    )
    for value in (
        ppp_state.position_m,
        klobuchar.alpha,
        klobuchar.beta,
        bias.accel_mps2,
        bias.gyro_rps,
        sample.specific_force_mps2,
        sample.angular_rate_rps,
        corrected.delta_velocity_mps,
        corrected.delta_theta_rad,
        measurement.velocity_ecef_mps,
        position.ecef_m,
    ):
        assert type(value) is list


def test_error_subclasses_and_detail_match_stub():
    expected_bases = {
        "FrameValueError": ValueError,
        "IntegrityError": ValueError,
        "BroadcastQuantizeError": ValueError,
        "SatMetadataError": sidereon.ParseError,
        "BroadcastFitError": sidereon.SolveError,
        "SeasonError": sidereon.SolveError,
        "PredictionQualityError": sidereon.SolveError,
        "SatelliteEventError": sidereon.SolveError,
        "Iso8601Error": ValueError,
        "CcsdsTimeError": ValueError,
        "BodyFrameError": ValueError,
        "PckError": sidereon.SidereonError,
        "BodyObserveError": sidereon.SidereonError,
        "RinexNavParseError": sidereon.ParseError,
        "RinexNavWriteError": sidereon.SidereonError,
    }
    classes = {
        node.name: node
        for node in _stub_module().body
        if isinstance(node, ast.ClassDef)
    }
    for name, base in expected_bases.items():
        cls = getattr(sidereon, name)
        assert issubclass(cls, base)
        assert name in classes
        assert hasattr(cls, "detail")
    assert hasattr(sidereon.Iso8601Error, "position")

    with pytest.raises(sidereon.Iso8601Error) as iso_err:
        sidereon.ClockInstant.parse_iso8601(
            "2024-13-01T00:00:00Z", sidereon.TimeScale.UTC
        )
    assert iso_err.value.position == 5
    assert isinstance(iso_err.value.detail, dict)
    assert iso_err.value.detail["kind"] == "invalid_date"

    with pytest.raises(sidereon.CcsdsTimeError) as ccsds_err:
        sidereon.decode_ccsds_cds(b"")
    assert isinstance(ccsds_err.value.detail, dict)
    assert ccsds_err.value.detail["kind"] == "empty_input"

    with pytest.raises(sidereon.SatMetadataError) as meta_err:
        sidereon.parse_sat_metadata("not a SINEX metadata file\n")
    assert isinstance(meta_err.value.detail, dict)

    with pytest.raises(sidereon.IntegrityError) as int_err:
        sidereon.error_ellipse_2x2_unit(
            np.array([[1.0, 2.0], [2.0, 1.0]], dtype=np.float64)
        )
    assert isinstance(int_err.value.detail, dict)
    assert int_err.value.detail["kind"] == "not_positive_semidefinite"

    with pytest.raises(sidereon.SatelliteEventError) as ev_err:
        sidereon.sp3_orbit_events([])
    assert isinstance(ev_err.value.detail, dict)
    assert ev_err.value.detail["kind"] == "no_products"


@needs_class_signatures
def test_method_and_constructor_parameter_names_match_stub():
    classes = {
        node.name: node
        for node in _stub_module().body
        if isinstance(node, ast.ClassDef)
    }

    def stub_method_params(class_name: str, method_name: str) -> list[str]:
        for item in classes[class_name].body:
            if isinstance(item, ast.FunctionDef) and item.name == method_name:
                return _param_names(item)
        for base in classes[class_name].bases:
            if isinstance(base, ast.Name) and base.id in classes:
                return stub_method_params(base.id, method_name)
        raise KeyError(f"{class_name}.{method_name}")

    checked_methods = [
        ("Sp3", "try_position_optional_clock_selected_at_j2000_s"),
        (
            "PreciseEphemerisInterpolant",
            "try_position_optional_clock_selected_at_j2000_s",
        ),
        (
            "PreciseInterpolantArtifact",
            "try_position_optional_clock_selected_at_j2000_s",
        ),
        ("Sp3Selection", "try_position_optional_clock_selected_at_j2000_s"),
        ("BroadcastEphemeris", "try_position_optional_clock_selected_at_j2000_s"),
        ("SbasCorrectedEphemeris", "try_position_optional_clock_selected_at_j2000_s"),
        ("SsrCorrectedEphemeris", "try_position_optional_clock_selected_at_j2000_s"),
        ("SsrCorrectionStore", "ingest_has_mt1"),
        ("SsrCorrectionStore", "ingest_has_mt1_with_report"),
        ("GeometryQuality", "classify"),
        ("SatelliteMetadata", "parse"),
        ("SatelliteMetadata", "load"),
        ("SatelliteMetadata", "prn_at"),
        ("SatelliteMetadata", "svn_at"),
        ("SatelliteMetadata", "svn_for_norad_id"),
        ("SatelliteMetadata", "svn_for_cospar_id"),
        ("SatelliteMetadata", "identity_at"),
        ("SatelliteMetadata", "identity_for_prn_at"),
        ("SatelliteMetadata", "prn_reassignments"),
        ("SatelliteMetadata", "satellites_at"),
        ("BroadcastFitOptions", "for_message"),
        ("PredictionSpan", "instant"),
        ("ReceiverGrid", "equal_area"),
        ("ReceiverGrid", "from_ecef_m"),
        ("HasMt1Message", "decode"),
        ("HasMt1Message", "decode_with_context"),
        ("HasMt1Message", "encode"),
        ("HasMt1Message", "encode_with_context"),
        ("SatelliteSelection", "all"),
        ("SatelliteSelection", "system"),
        ("SatelliteSelection", "satellites"),
        ("SatelliteEvent", "size"),
        ("EventFreeArc", "duration_s"),
        ("SatelliteTimeline", "events_of"),
        ("SatelliteTimeline", "clean_history_after_s"),
        ("SatelliteTimeline", "event_free_arcs"),
        ("SatelliteEventReport", "timeline"),
        ("SatelliteEventReport", "events"),
        ("SatelliteEventReport", "event_free_arcs"),
        ("SatelliteEventReport", "combine"),
        ("PostEventSeed", "history_s_at"),
        ("Tle", "find_exact_passes"),
        ("Tle", "find_exact_passes_with_validity"),
        ("Tle", "look_angle_at_instant"),
        ("Tle", "look_angle_at_instant_with_validity"),
        ("Tle", "look_angles_at_instants"),
        ("Tle", "look_angles_at_instants_with_validity"),
        ("Constellation", "exact_passes"),
        ("Constellation", "exact_passes_detailed"),
        ("Constellation", "look_angle_arcs_at_instants"),
        ("Constellation", "look_angle_arcs_at_instants_detailed"),
        ("ExactSatellitePass", "to_utc_pass"),
        ("ExactFleetPass", "to_utc_pass"),
        ("Ionex", "slant_delay_at_rtklib_epoch"),
        ("Ionex", "slant_delay_with_policy_at_rtklib_epoch"),
        ("Instant", "teme_to_gcrs_matrix"),
        ("ResolvedTimeScales", "from_tt_split"),
        ("ResolvedTimeScales", "from_tt_split_validated"),
        ("ResolvedTimeScales", "gmst_radians"),
        ("ResolvedTimeScales", "teme_to_gcrs_matrix"),
        ("ClockInstant", "parse_iso8601"),
        ("ClockInstant", "from_datetime"),
        ("ClockInstant", "to_iso8601"),
        ("ClockInstant", "to_iso8601_full_precision"),
        ("ClockInstant", "to_iso8601_with_options"),
        ("ClockInstant", "from_gps_coord_seconds"),
        ("ClockInstant", "gps_coord_seconds"),
        ("ClockInstant", "from_gps_coord_seconds_split"),
        ("ClockInstant", "gps_coord_seconds_split"),
        ("ClockInstant", "from_gps_coord_days"),
        ("ClockInstant", "gps_coord_days"),
        ("ClockInstant", "from_mjd_split"),
        ("ClockInstant", "mjd_split"),
        ("ClockInstant", "from_ccsds_cds"),
        ("ClockInstant", "to_ccsds_cds"),
        ("ClockInstant", "from_ccsds_cuc"),
        ("ClockInstant", "to_ccsds_cuc"),
        ("Iso8601Options", "rfc3339"),
        ("Iso8601Precision", "fixed"),
        ("Iso8601Precision", "full"),
        ("Iso8601FormatOptions", "fixed"),
        ("Iso8601FormatOptions", "full"),
        ("Iso8601DateTime", "parse"),
        ("Iso8601DateTime", "to_instant"),
        ("Iso8601DateTime", "day_of_year"),
        ("Iso8601DateTime", "to_time_scales"),
        ("GpsCoordSeconds", "from_seconds"),
        ("GpsCoordSeconds", "from_instant"),
        ("GpsCoordDays", "from_instant"),
        ("ModifiedJulianDateSplit", "from_instant"),
        ("CdsEpoch", "standard_1958"),
        ("CdsEpoch", "agency"),
        ("CdsSubmillis", "none"),
        ("CdsSubmillis", "microseconds"),
        ("CdsSubmillis", "picoseconds"),
        ("CcsdsCdsPField", "from_byte"),
        ("CcsdsCdsTime", "from_instant"),
        ("CucEpoch", "standard_1958_tai"),
        ("CucEpoch", "agency"),
        ("CcsdsCucPField", "from_bytes"),
        ("CcsdsCucTime", "from_instant"),
        ("MappingModel", "niell"),
        ("MappingModel", "vmf1"),
        ("ObservableIonosphereCorrection", "klobuchar"),
        ("ObservableIonosphereCorrection", "galileo_nequick_g"),
        ("ObservableIonosphereCorrection", "ionex"),
        ("MmapTerrain", "from_dted_tile_list"),
        ("MmapTerrain", "from_dted_tree"),
        ("IauBody", "all"),
        ("IauBody", "from_naif_id"),
        ("BodyFixedFrame", "iau"),
        ("BodyFixedFrame", "moon_pa"),
        ("BodyFixedFrame", "moon_me"),
        ("BodyFixedFrame", "pck_frame"),
        ("BodyOrientation", "icrf_to_body_fixed_position"),
        ("BodyOrientation", "body_fixed_to_icrf_position"),
        ("BodyOrientation", "icrf_to_body_fixed_state"),
        ("BodyOrientation", "body_fixed_to_icrf_state"),
        ("BinaryPck", "from_bytes"),
        ("BinaryPck", "load"),
        ("BinaryPck", "raw_transform"),
        ("BinaryPck", "orientation"),
        ("BinaryPck", "transform_from_inertial_frame"),
        ("BinaryPckKernels", "push"),
        ("BinaryPckKernels", "push_bytes"),
        ("BinaryPckKernels", "load"),
        ("BinaryPckKernels", "raw_transform"),
        ("BinaryPckKernels", "orientation"),
        ("BinaryPckKernels", "transform_from_inertial_frame"),
        ("BodyEllipsoid", "triaxial"),
        ("BodyEllipsoid", "sphere"),
        ("BodyEllipsoid", "oblate"),
        ("BodyEllipsoid", "from_flattening"),
        ("BodyEllipsoid", "from_iau_body"),
        ("BodyEllipsoid", "surface_normal"),
        ("BodyEllipsoid", "nearest_point"),
        ("BodyEllipsoid", "surface_point_at_direction"),
        ("BodyEllipsoid", "surface_intercept"),
        ("PositiveLongitudeSense", "for_iau_body"),
        ("PlanetocentricPosition", "from_radians"),
        ("PlanetocentricPosition", "from_degrees"),
        ("PlanetographicPosition", "from_radians"),
        ("PlanetographicPosition", "from_degrees"),
        ("BodySurfaceObserver", "from_body_fixed"),
        ("BodySurfaceObserver", "from_planetocentric"),
        ("BodySurfaceObserver", "from_planetographic"),
        ("BodySurfaceObserver", "look_angle_from_body_fixed"),
        ("BodyObserveOptions", "with_light_time"),
        ("BodyObserveOptions", "with_deflection"),
        ("BodyObserveOptions", "with_aberration"),
        ("BodyTarget", "spk"),
        ("BodyTarget", "spk_kernels"),
        ("BodyTarget", "barycentric_state"),
        ("BodyTarget", "direct_barycentric_states"),
        ("ModernNavMessage", "from_rinex"),
        ("BeidouSatelliteType", "from_code"),
        ("ModernNavParameters", "beidou"),
        ("ModernNavParameters", "navic"),
        ("ModernBroadcastRecord", "from_rinex"),
        ("ModernBroadcastRecord", "to_rinex"),
        ("ModernBroadcastRecord", "evaluate"),
        ("ModernBroadcastRecord", "beidou_code_delay_s"),
        ("ModernBroadcastRecord", "beidou_ionosphere_free_delay_s"),
        ("ModernBroadcastRecord", "navic_l1_code_delay_s"),
        ("ModernBroadcastRecord", "navic_l5_code_delay_s"),
        ("BroadcastEphemeris", "from_records"),
        ("BroadcastEphemeris", "extend_modern_records"),
        ("BroadcastEphemeris", "select_modern_record_at"),
        ("BroadcastEphemeris", "select_modern_by_issue_at"),
        ("BroadcastEphemeris", "single_frequency_group_delay_s"),
        ("BroadcastGroupDelays", "try_beidou_code_delay_m"),
    ]
    for class_name, method_name in checked_methods:
        method = getattr(getattr(sidereon, class_name), method_name)
        runtime = _runtime_param_names(method)
        assert runtime == stub_method_params(class_name, method_name), (
            f"{class_name}.{method_name}"
        )

    checked_constructors = [
        "SppConfig",
        "SolutionValidationOptions",
        "GeometryQualityThresholds",
        "RtkArcUpdateOptions",
        "ReceiverAntennaCalibration",
        "ReceiverAntennaCorrections",
        "ItrfPositionM",
        "ItrfVelocityMS",
        "BroadcastFitOptions",
        "SeasonOptions",
        "PredictionSpan",
        "PredictionQualityOptions",
        "OrientedPreciseEphemerisStateSample",
        "HasMt1Header",
        "HasMt1Message",
        "SatelliteSelection",
        "BroadcastIssue",
        "ClockSample",
        "GapFitOptions",
        "Sp3OrbitEventOptions",
        "ClockJumpOptions",
        "BroadcastEventOptions",
        "TcaCandidate",
        "Iso8601Options",
        "Iso8601FormatOptions",
        "GpsCoordSeconds",
        "GpsCoordDays",
        "ModifiedJulianDateSplit",
        "CcsdsCdsPField",
        "CcsdsCdsTime",
        "CcsdsCucPField",
        "CcsdsCucTime",
        "ObservableTroposphereCorrection",
        "BodyFixedPositionKm",
        "BodyFixedStateKm",
        "BodyInertialPositionKm",
        "BodyInertialStateKm",
        "BinaryPckKernels",
        "BodyObserveOptions",
        "NavEpoch",
        "KeplerianElements",
        "ClockPolynomial",
        "BeidouCnavFields",
        "NavicL1Fields",
        "ModernBroadcastRecord",
    ]
    for class_name in checked_constructors:
        runtime = _runtime_param_names(getattr(sidereon, class_name))
        assert runtime == stub_method_params(class_name, "__init__"), class_name
