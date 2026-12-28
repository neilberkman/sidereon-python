"""Named strategies and solvers, and the statistics of residuals."""

import numpy as np
import pytest
import sidereon as s
from test_ppp import _epochs, _fixed_config, _float_config, _load_fixture, _state
from test_ppp import _load_sp3 as _load_ppp_sp3
from test_solve_limits import config, sp3

TECHNIQUE = s.EstimationTechnique
TARGET = s.ReferenceTarget
SPP = s.EstimationStrategy.reference(TECHNIQUE.SPP, TARGET.SKYFIELD)
RTK = s.EstimationStrategy.reference(TECHNIQUE.RTK, TARGET.RTKLIB)
PPP = s.EstimationStrategy.reference(TECHNIQUE.PPP, TARGET.PPP_ORACLE)


def rtk_configs():
    import test_rtk as t

    fx = t._fixture()
    common = {
        "epochs": t._epochs(fx),
        "base": fx["base_arp_m"],
        "ambiguity_ids": fx["ambiguity_ids"],
        "model": t._model(fx),
        "initial_baseline_m": fx["initial_baseline_m"],
    }
    fixed = s.RtkFixedConfig(
        ambiguity_satellites=fx["ambiguity_satellites"],
        wavelengths_m=fx["wavelengths_m"],
        offsets_m=fx["offsets_m"],
        float_options=t._float_options(fx),
        fixed_options=t._fixed_options(fx),
        residual_options=t._residual_options(fx),
        float_only_systems=fx["float_only_systems"],
        **common,
    )
    return s.RtkFloatConfig(options=t._float_options(fx), **common), fixed


def test_the_recipes_of_the_strategies():
    assert (SPP.technique, SPP.target) == (TECHNIQUE.SPP, TARGET.SKYFIELD)
    recipe = SPP.recipe
    assert recipe.range == s.RangeRecipe.RTKLIB_SATPOSS_PSEUDORANGE
    assert recipe.sagnac == s.SagnacRecipe.RTKLIB_FIRST_ORDER_SCALAR
    assert recipe.frame == s.FrameRecipe.SPP_SKYFIELD_AU_THREE_ITER
    assert recipe.normal == s.NormalRecipe.SPP_WEIGHTED_RESIDUAL_FINITE_DIFFERENCE
    assert "SppSkyfieldAuThreeIter" in repr(recipe)

    canonical = s.EstimationStrategy.canonical(TECHNIQUE.SPP)
    assert canonical.target is None and canonical != SPP
    assert canonical.recipe.range == (
        s.RangeRecipe.CANONICAL_LIGHT_TIME_CLOSED_FORM_SAGNAC
    )
    assert canonical.recipe.sagnac == s.SagnacRecipe.CLOSED_FORM_Z_ROTATION
    assert canonical.recipe.frame == s.FrameRecipe.CANONICAL_WGS84
    for technique in (TECHNIQUE.RTK, TECHNIQUE.PPP):
        recipe = s.EstimationStrategy.canonical(technique).recipe
        assert recipe.normal == s.NormalRecipe.CANONICAL_SQUARE_ROOT
        assert recipe.solver == s.SolverRecipe.OWNED_DETERMINISTIC_CHOLESKY

    supported = {
        (TECHNIQUE.SPP, TARGET.SKYFIELD),
        (TECHNIQUE.SPP, TARGET.OWNED_DETERMINISTIC),
        (TECHNIQUE.RTK, TARGET.RTKLIB),
        (TECHNIQUE.PPP, TARGET.PPP_ORACLE),
    }
    targets = [getattr(TARGET, name) for name in dir(TARGET) if name.isupper()]
    assert len(targets) == 5
    for technique in (TECHNIQUE.SPP, TECHNIQUE.RTK, TECHNIQUE.PPP):
        for target in targets:
            if (technique, target) in supported:
                found = s.EstimationStrategy.reference(technique, target)
                assert (found.technique, found.target) == (technique, target)
            else:
                with pytest.raises(ValueError, match="no strategy for"):
                    s.EstimationStrategy.reference(technique, target)


def test_the_screens_and_the_integer_policy():
    norms = s.ResidualNormRecipe
    for strategy, screen, norm in (
        (SPP, s.ScreenKind.RAIM_CHI_SQUARE, None),
        (
            RTK,
            s.ScreenKind.RTK_FIXED_RESIDUAL_VALIDATION,
            norms.RTK_INVERSE_SIGMA_RESIDUAL,
        ),
        (
            PPP,
            s.ScreenKind.PPP_FLOAT_LEAVE_ONE_OUT,
            norms.PPP_INVERSE_SIGMA_MAGNITUDE,
        ),
    ):
        assert strategy.screens == [screen]
        assert screen.residual_norm == norm

    assert SPP.ambiguity_id_policy(3.0, 4) is None
    static = RTK.ambiguity_id_policy(3.0, 4)
    assert static == s.AmbiguityIdPolicy.rtk_static(3.0, 4)
    mode = s.DifferencingMode.DOUBLE_DIFFERENCE_PER_SYSTEM_REFERENCE
    assert static.differencing == mode and static.float_only_gating
    assert (static.partial_min_ambiguities, static.ratio_threshold) == (4, 3.0)
    sequential = s.AmbiguityIdPolicy.rtk_sequential(3.0)
    assert sequential.differencing == mode
    assert sequential.partial_min_ambiguities is None
    ppp = PPP.ambiguity_id_policy(2.5, 4)
    assert ppp == s.AmbiguityIdPolicy.ppp(2.5)
    assert ppp.differencing == s.DifferencingMode.UNDIFFERENCED
    assert not ppp.float_only_gating and ppp.partial_min_ambiguities is None
    # The thresholds of the solves: 0 is no ratio test.
    for make in (
        s.AmbiguityIdPolicy.ppp,
        s.AmbiguityIdPolicy.rtk_sequential,
        lambda ratio: s.AmbiguityIdPolicy.rtk_static(ratio, 4),
        lambda ratio: PPP.ambiguity_id_policy(ratio, 4),
    ):
        assert [make(ratio).ratio_threshold for ratio in (0.0, 1.0)] == [0.0, 1.0]
        for ratio in (0.5, 0.999, -1.0, float("nan"), float("inf")):
            with pytest.raises(ValueError, match="ratio_threshold must be 0"):
                make(ratio)


def test_a_position_solve_takes_a_strategy():
    plain = s.solve_spp(sp3(), config()).position
    np.testing.assert_array_equal(
        s.solve_spp(sp3(), config(), strategy=SPP).position, plain
    )
    trust_region = s.EstimationStrategy.reference(
        TECHNIQUE.SPP, TARGET.OWNED_DETERMINISTIC
    )
    found = s.solve_spp(sp3(), config(), strategy=trust_region).position
    np.testing.assert_allclose(found, plain, atol=1e-3)
    canonical = s.EstimationStrategy.canonical(TECHNIQUE.SPP)
    found = s.solve_spp(sp3(), config(), strategy=canonical).position
    assert 0.0 < np.linalg.norm(found - plain) < 1.0
    with pytest.raises(ValueError, match="strategy is for Rtk, not for Spp"):
        s.solve_spp(sp3(), config(), strategy=RTK)
    limits = s.SolutionValidationOptions(max_converged_residual_rms_m=1e-6)
    with pytest.raises(s.SolveError, match="implausibly large"):
        s.solve_spp(sp3(), config(), strategy=SPP, validation=limits)


def test_a_position_solve_takes_a_solver():
    plain = s.solve_spp(sp3(), config()).position
    solvers = [getattr(s.SolverRecipe, n) for n in dir(s.SolverRecipe) if n.isupper()]
    assert len(solvers) == 6
    for solver in solvers:
        found = s.solve_spp(sp3(), config(), solver=solver).position
        np.testing.assert_allclose(found, plain, atol=1e-3, err_msg=repr(solver))
    with pytest.raises(ValueError, match="state strategy or solver, not both"):
        s.solve_spp(sp3(), config(), strategy=SPP, solver=solvers[0])


def test_a_baseline_takes_a_strategy():
    canonical = s.EstimationStrategy.canonical(TECHNIQUE.RTK)
    for solve, setup, baseline in zip(
        (s.solve_rtk_float, s.solve_rtk_fixed),
        rtk_configs(),
        (lambda x: x.baseline, lambda x: x.fixed_baseline),
        strict=True,
    ):
        plain = baseline(solve(setup))
        np.testing.assert_array_equal(baseline(solve(setup, strategy=RTK)), plain)
        np.testing.assert_allclose(
            baseline(solve(setup, strategy=canonical)), plain, atol=1e-6
        )
        with pytest.raises(ValueError, match="strategy is for Spp, not for Rtk"):
            solve(setup, strategy=SPP)


def test_a_precise_point_position_takes_a_strategy():
    fixture = _load_fixture()
    product, epochs = _load_ppp_sp3(fixture), _epochs(fixture)
    canonical = s.EstimationStrategy.canonical(TECHNIQUE.PPP)

    def solve(**options):
        found = s.solve_ppp_float(
            product, epochs, _state(fixture), _float_config(fixture), **options
        )
        fixed = s.solve_ppp_fixed(
            product, epochs, found, _fixed_config(fixture), **options
        )
        return [*found.position, *fixed.position]

    plain = solve()
    np.testing.assert_array_equal(solve(strategy=PPP), plain)
    np.testing.assert_allclose(solve(strategy=canonical), plain, atol=1e-4)
    with pytest.raises(ValueError, match="strategy is for Rtk, not for Ppp"):
        solve(strategy=RTK)


def test_the_statistics_of_residuals():
    found = s.residual_diagnostics([1.0, -2.0, 2.0], 1, weights=[4.0, 1.0, 0.25])
    assert (found.n_residuals, found.n_parameters) == (3, 1)
    assert found.degrees_of_freedom == 2
    assert found.weighted_sum_squares == 9.0
    assert found.rms_m == np.sqrt(3.0)
    assert found.normalized_residuals.tolist() == [2.0, -2.0, 1.0]
    assert found.worst_index == 0
    assert found.reduced_chi_square == 4.5
    assert found.chi_square_threshold is found.chi_square_consistent is None

    tested = s.residual_diagnostics([1.0, -2.0, 2.0], 1, p_fa=0.05)
    assert tested.weighted_sum_squares == 9.0
    # The upper quantile for two degrees of freedom is -2 ln(p).
    assert tested.chi_square_threshold == pytest.approx(-2.0 * np.log(0.05), rel=1e-12)
    assert tested.chi_square_consistent is False
    assert s.residual_diagnostics([1.0], 1, p_fa=0.05).chi_square_threshold is None

    with pytest.raises(ValueError, match="residuals_m must not be empty"):
        s.residual_diagnostics([], 0)
    with pytest.raises(ValueError, match="weights has 1 values for 2 residuals"):
        s.residual_diagnostics([1.0, 2.0], 0, weights=[1.0])
    for arguments in (
        {"weights": [-1.0, 1.0]},
        {"p_fa": 0.0},
        {"p_fa": 1.0},
    ):
        with pytest.raises(ValueError):
            s.residual_diagnostics([1.0, 2.0], 0, **arguments)
