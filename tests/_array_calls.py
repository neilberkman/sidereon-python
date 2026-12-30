"""A call of every function that takes numpy arrays, for `test_array_layouts.py`.

Each entry of `CALLS` gets `a`, which turns values into an array of the layout under
test. A name that ends in `#` and a word is a further call of the same function.
"""

from functools import lru_cache
from pathlib import Path

import numpy as np
import sidereon as s
import test_fusion_steps as fusion
import test_moving_baseline as moving
import test_nequick_arithmetic as nequick
import test_ppp_corrections as ppp
import test_ssr_biases as ssr
import test_tca as tca
import test_tec_grid as tec
from _helpers import CORE_FIXTURES

FIXTURES = Path(CORE_FIXTURES)
GAL = "GAL    2.8250e+01"

# Metres and kilometres in the earth-fixed frame, and an orbit.
SITE = [4_027_894.0, 307_046.0, 4_919_475.0]
SITES = [SITE, [3_512_900.0, 780_500.0, 5_248_700.0], [4_075_580.0, 931_854.0, 4.8e6]]
FAR = [15_600_000.0, 7_540_000.0, 20_140_000.0]
P, V = [7000.0, 120.0, -340.0], [0.3, 6.1, 4.4]
P2, V2 = [7000.5, 119.0, -341.0], [0.4, -6.0, 4.5]
ROWS_KM = [P, [6900.0, -200.0, 1100.0], [-7100.0, 300.0, 400.0]]
ROWS_KM_S = [V, [0.5, 7.0, -1.0], [-0.2, 7.2, 1.3]]
SUN, MOON = [1.4e8, 4.0e7, 1.7e7], [3.0e5, 2.0e5, 1.0e5]
SUNS = [SUN, [1.3e8, 5.0e7, 2.0e7], [-1.4e8, 3.0e7, 1.0e7]]
EPOCHS = [1_593_000_000_000_000, 1_593_000_060_000_000, 1_593_000_180_000_000]
WINDOW = tca.WINDOW_START, tca.WINDOW_END
SERIES = [0.25, -0.5, 0.75, -1.0, 1.25, 0.4, -0.3, 0.9, 0.1, -0.7, 0.2, 0.6]
LONG = [1.0, 2.5, 2.0, 4.0, 3.5, 5.5, 6.0, 5.0, 8.0, 7.0, 9.5, 9.0]


def spread(n, scale=1.0, off=0.1):
    """A covariance of ``n`` numbers with a different value in every place."""
    lower = np.tril(np.arange(1.0, n * n + 1.0).reshape(n, n)) * off / (n * n)
    factor = lower + np.diag(np.arange(1.0, n + 1.0))
    return factor @ factor.T * scale


COV2, COV3, COV6 = spread(2), spread(3), spread(6)
ORBIT6 = np.diag([1.0e-6, 1.2e-6, 1.4e-6, 1.0e-10, 1.1e-10, 1.2e-10])
TURN = np.array([[0.36, 0.48, -0.8], [-0.8, 0.6, 0.0], [0.48, 0.64, 0.6]])
SKY = [[0.0, 0.0, 1.0], [0.6, 0.0, 0.8], [-0.36, 0.48, 0.8], [-0.36, -0.48, 0.8]]
SKY += [[0.0, 0.8, 0.6]]
WEIGHTS = [1.0, 0.5, 0.8, 0.7, 0.9]
BLQ = [[0.01 * (i + j) for j in range(11)] for i in range(3)]
PHASE = [[10.0 * (i + j) for j in range(11)] for i in range(3)]
DAY = (2020, 6, 24)
FRAMES = s.TerrestrialFrame.ITRF2014, s.TerrestrialFrame.ITRF2020


@lru_cache(maxsize=None)
def made(kind):
    return kind()


def site():
    return s.Wgs84Geodetic(0.88, 0.076, 120.0)


def station():
    return s.GroundStation(55.0, 8.0, 0.0)


def two():
    return [tca.PRIMARY, tca._secondary()]


def fleet():
    return s.Constellation(two())


def sp3():
    return nequick.sp3()


def sat():
    return sp3().satellites[0]


def noon():
    return float(sp3().epochs_j2000_seconds[80])


def times():
    return [noon() + 10.0, noon() + 200.0, noon() + 950.0]


def interpolant():
    return s.PreciseEphemerisInterpolant.from_sp3(sp3())


def artifact():
    return s.PreciseInterpolantArtifact.from_bytes(
        sp3().precise_interpolant_artifact_bytes()
    )


def ranging():
    """Four satellites above the receiver with their Doppler, and its position."""
    config = nequick.precise(GAL, (5, 2))
    receiver = list(config.initial_guess[:3])
    found = []
    for row in config.observations:
        seen = s.observe(sp3(), row.satellite_id, np.array(receiver), noon(), 1.57542e9)
        found.append(
            s.VelocityObservation(row.satellite_id, seen.doppler_hz + 3.0, 1.57542e9)
        )
    return found, receiver


def broadcast_ranging():
    config = nequick.broadcast(GAL, (5, 2))
    receiver, t = list(config.initial_guess[:3]), config.t_rx_j2000_s
    nav, found = nequick.navigation(GAL), []
    for row in config.observations:
        seen = s.observe_broadcast(
            nav, row.satellite_id, np.array(receiver), t, 1.57542e9
        )
        found.append(
            s.VelocityObservation(row.satellite_id, seen.doppler_hz + 3.0, 1.57542e9)
        )
    return nav, found, receiver, t


def attitude():
    orbit = s.EcksteinHechlerPropagator.from_mean_elements(
        0.0,
        s.CircularElements(26560.0, 0.0, 0.0, 0.409, 0.0, 4.9),
        s.ZonalHarmonics.earth(),
    )
    law = s.GnssAttitudeLaw.for_block(s.GnssBlock.GPS_IIR)
    return law, s.OrbitAttitudeTrajectory.from_eckstein_hechler(orbit)


def spk():
    return s.load_spk(FIXTURES / "body_frames" / "moon_mars_de440s_excerpt.bsp")


def terrain():
    return s.DtedTerrain(FIXTURES / "dted" / "tiles")


def store():
    return s.MmapTerrain.from_bytes(s.dted_tree_to_mmap_store(FIXTURES / "dted/tiles"))


def geoid():
    return s.GeoidGrid(0.0, 0.0, 1.0, 1.0, 3, 3, [float(i * i) for i in range(9)])


def track():
    return s.TrackFilter.from_position(
        s.TrackCoordinateFrame.ECEF, 0.0, np.array(P), COV3, 4.0, 0.5
    )


def vtec_store():
    return ssr.store_of("igs_ssr_im201_spec.rtcm3")


def nav_state():
    return fusion.state().nominal


def sensors():
    corners = [[0.0, 0.0], [410.0, 5.0], [395.0, 300.0], [-10.0, 320.0], [180.0, 140.0]]
    return [s.Sensor(corner) for corner in corners]


ARRIVALS = [2.0031, 2.9124, 3.0125, 2.1477, 2.4101]


def candidate(position=(0.03, -0.04, 0.0), velocity=(0.0, 0.1, 7.5)):
    return s.TcaCandidate(
        2_459_033.0, 0.25, 0.0, 0.05, np.array(position), np.array(velocity)
    )


def state_vector(a):
    return s.CatalogStateVector(P, V, a(COV3), 0.02)


def cdm(a):
    return s.CdmObject(
        a(P),
        a(V),
        a([1.0, 0.1, 2.0, 0.2, 0.3, 3.0]),
        velocity_covariance_rtn=a([0.01 * i for i in range(1, 16)]),
        drag_covariance_rtn=a([0.1 * i for i in range(1, 8)]),
        srp_covariance_rtn=a([0.2 * i for i in range(1, 9)]),
        thrust_covariance_rtn=a([0.3 * i for i in range(1, 10)]),
    )


def tec_samples(a):
    values = np.arange(1.0, 13.0).reshape(2, 2, 3)
    mask = np.array([[[1, 0, 1], [1, 1, 0]], [[0, 1, 1], [1, 0, 1]]], dtype=bool)
    return s.TecGridSamples(
        a([0, 7200], np.int64),
        a([10.0, 0.0]),
        a([0.0, 10.0, 20.0]),
        -10.0,
        10.0,
        450.0,
        6371.0,
        -1,
        a(values),
        rms_maps=a(values + 20.0),
        height_maps=a(values + 40.0),
        tec_mask=a(mask, bool),
        rms_mask=a(mask[::-1], bool),
        height_mask=a(mask[:, ::-1], bool),
    )


def tec_valid(a):
    values = np.arange(1.0, 13.0).reshape(2, 2, 3)
    mask = np.array([[[1, 0, 1], [1, 1, 0]], [[0, 1, 1], [1, 0, 1]]], dtype=bool)
    epochs = np.array([0, 7200], dtype=np.int64)
    nodes = np.array([10.0, 0.0]), np.array([0.0, 10.0, 20.0])
    return s.TecGridSamples(
        epochs,
        *nodes,
        -10.0,
        10.0,
        450.0,
        6371.0,
        -1,
        values,
        rms_maps=values,
        height_maps=values,
        tec_valid=a(mask, bool),
        rms_valid=a(mask[::-1], bool),
        height_valid=a(mask[:, ::-1], bool),
    )


def tec_grid(a):
    values = np.arange(1.0, 13.0).reshape(2, 2, 3)
    mask = np.array([[[1, 0, 1], [1, 1, 0]], [[0, 1, 1], [1, 0, 1]]], dtype=bool)
    axes = a([0.0, 10.0]), a([0.0, 10.0]), a([0.0, 10.0, 20.0])
    return s.TecGrid(*axes, a(values), a(mask, bool))


def filter_update(a):
    state, covariance = np.array([1.0, 2.0, 3.0]), spread(3)
    s.ppp_filter_update(
        state,
        covariance,
        a([[1.0, 0.2], [0.1, 0.9], [0.3, 0.4]]),
        a([0.5, -0.25]),
        a([[1.0, 0.2], [0.2, 2.0]]),
    )
    return state, covariance


def drop_one(a):
    line = np.arange(6.0)
    matrix = np.column_stack([np.ones(6), line, line**2])
    return s.least_squares_drop_one(
        "linear", [0.0, 0.0, 0.0], a=a(matrix), b=a([1.0, 3.1, 2.2, 5.9, 4.0, 7.5])
    )


def fit(kind, a, **more):
    x, y = [0.0, 0.5, 1.0, 1.5, 2.0], [1.0, 1.4, 2.1, 2.7, 4.2]
    solve, start = more.pop("solve", s.least_squares), more.pop("start", [1.0, 0.5])
    return solve(kind, start, t=a(x), y=a(y), **more)


def quadratic(a):
    return s.solve_dense_qp(
        a([[4.0, 1.0], [1.0, 2.0]]),
        a([1.0, 1.5]),
        equalities=(a([[1.0, 1.0]]), a([1.0])),
        inequalities=(a([[1.0, 0.0], [0.0, 1.0]]), a([0.2, 0.3])),
        lower=a([0.0, 0.1]),
        upper=a([5.0, 6.0]),
    )


def nnls_from(start):
    return s.nnls(np.array([[1.0, 0.5], [0.2, 2.0]]), np.array([1.0, 1.5]), start=start)


def track_config(a):
    six = a(COV6)
    return s.TrackFilterConfig(s.TrackCoordinateFrame.ECEF, 0.0, a(P), a(V), six, 0.5)


def recorded(gate, a):
    state = track()
    history = s.TrackRtsHistoryBuilder.from_filter(state)
    state.predict_recorded(1.0, history)
    seen = a([p + 1.0 for p in P]), a(COV3)
    if gate:
        result = state.update_position_gated_recorded(*seen, 0.99, history)
    else:
        result = state.update_position_recorded(*seen, history)
    return result, state.state


def updated(call, a, size=3, *more):
    state = track()
    state.predict(1.0)
    seen = [p + 1.0 for p in (P if size == 3 else [*P, 0.0, 0.0, 0.0])]
    result = getattr(state, call)(a(seen), a(spread(size)), *more)
    return result, state.state


def latched(call, a, *arrays):
    satellite = tca.PRIMARY
    return getattr(satellite, call)(*arrays, s.DecayLatch())


def covariance_steps(a):
    initial = s.CartesianState(0.0, P, V)
    return s.propagate_covariance(
        initial, s.LabeledCovariance6(ORBIT6), a([0.0, 30.0, 90.0])
    )


def propagated(a):
    state = s.CartesianState(0.0, P, V)
    options = s.IntegratorOptions()
    kind = s.ForceModelKind.two_body()
    propagator = s.StatePropagator(state, kind, s.Integrator.DP54, options)
    return propagator.propagate_state_with_covariance_with_context(
        a(ORBIT6), 60.0, s.PropagationContext()
    )


def screened(a):
    return s.screen_tca_conjunctions_with_propagated_covariance(
        tca.PRIMARY, a(ORBIT6), [(two()[1], a(ORBIT6 * 1.5))], *WINDOW, 3000.0, 0.02
    )


def moving_epoch(a):
    base = [4_075_580.0, 931_854.0, 4_801_568.0]
    ids = moving.AMBIGUITY_IDS
    return s.MovingBaselineEpoch(
        base_position_m=a(base),
        epoch=moving._epoch(base, [1.2, -0.85, 0.91]),
        ambiguity_ids=ids,
        ambiguity_satellites={i: i for i in ids},
        wavelengths_m={i: moving.LAMBDA for i in ids},
        offsets_m={i: 0.0 for i in ids},
    )


def moving_solve(a):
    model = s.RtkMeasurementModel(
        code_sigma_m=0.3, phase_sigma_m=0.003, sagnac=False, stochastic="simple"
    )
    start = a([1.0, -0.8, 0.9])
    return s.solve_moving_baseline(
        [moving_epoch(np.array)], model, initial_baseline_m=start
    )


def modulation():
    return s.SignalModulation.bpsk(1.0)


def media(call, a, receiver, *rest):
    trop = s.ObservableTroposphereCorrection()
    return call(sp3(), *receiver, *rest, 1.57542e9, troposphere=trop)


def iq(a, count=64):
    phase = np.arange(count) * 0.3
    return a(np.column_stack([np.round(900 * np.cos(phase)), 700 * np.sin(phase)]))


def gauss_rows(a):
    angles = [0.1, 0.15, 0.2], [0.9, 1.0, 1.1]
    dates = [2_456_159.5] * 3, [0.4864, 0.4914, 0.4964]
    sites = [[4054.9, 2748.2, 4074.2], [3956.2, 2888.2, 4074.4], [3905.1, 2956.9, 4074]]
    return s.gauss_angles(*map(a, angles), *map(a, dates), a(sites))


def enu_rows(call, a, *more, **named):
    return call(a(SKY), site(), *more, weights=a(WEIGHTS), **named)


def tides(call, a, *more):
    return call(a(SITE), *DAY, 12.0, a([1.4e11, 4.0e10, 1.7e10]), a([3e8, 2e8, 1e8]))


def polar(call, a, *more, **named):
    return call(a(ROWS_KM), a(EPOCHS, np.int64), *more, **named)


def shadow(call, a, *more):
    return call(a(ROWS_KM), a(SUNS), *more)


def ellipsoid():
    return s.BodyEllipsoid.triaxial(13.0, 11.4, 9.1)


PLATE = s.TectonicPlate.EURASIA, s.PlateMotionModel.ITRF2020_PMM
SEEN = s.ErrorStateLayout.FIFTEEN
POINTS_DEG = [[10.0, 20.0], [-35.5, 140.25], [60.0, -75.0]]
POINTS_RAD = np.radians(POINTS_DEG)
LON_LAT = [[-106.9, 36.0], [-106.5, 36.0], [-105.5, 36.25]]


def epochs(a):
    return a(EPOCHS, np.int64)


def correction():
    return fusion.rows()


CALLS = {
    # Ephemerides
    "Sp3.interpolate": lambda a: sp3().interpolate(sat(), a(times())),
    "PreciseEphemerisSample.__init__": lambda a: s.PreciseEphemerisSample(
        "G01", 0.0, a(FAR)
    ),
    "PreciseEphemerisSample.from_instant": lambda a: (
        s.PreciseEphemerisSample.from_instant(
            "G01",
            s.ClockInstant.from_nanos(s.TimeScale.GPST, 646_272_000 * 10**9),
            a(FAR),
        )
    ),
    "PreciseEphemerisInterpolant.observable_states_at_j2000_s": lambda a: made(
        interpolant
    ).observable_states_at_j2000_s([sat()] * 3, a(times())),
    "PreciseInterpolantArtifact.observable_states_at_j2000_s": lambda a: made(
        artifact
    ).observable_states_at_j2000_s([sat()] * 3, a(times())),
    "observable_states_at_j2000_s": lambda a: s.observable_states_at_j2000_s(
        sp3(), [sat()] * 3, a(times())
    ),
    "emission_media_batch_at_j2000_s": lambda a: s.emission_media_batch_at_j2000_s(
        sp3(), [sat()] * 3, a(times()), a(made(ranging)[1])
    ),
    "ReferenceState.__init__": lambda a: s.ReferenceState(0.0, a(FAR)),
    "SsrCorrectionStore.evaluate_vtec": lambda a: made(vtec_store).evaluate_vtec(
        a(ssr.RECEIVER), a(ssr.SATELLITE), ssr.WEEK, ssr.TOW, 1575.42e6
    ),
    # Observables
    "solve_velocity": lambda a: s.solve_velocity(
        sp3(), made(ranging)[0], a(made(ranging)[1]), noon()
    ),
    "solve_velocity_broadcast": lambda a: s.solve_velocity_broadcast(
        *made(broadcast_ranging)[:2],
        a(made(broadcast_ranging)[2]),
        made(broadcast_ranging)[3],
    ),
    "visible": lambda a: s.visible(sp3(), a(SITE), noon(), 10.0),
    "visibility_series": lambda a: s.visibility_series(
        sp3(), a(SITE), noon(), noon() + 600.0, 300, 10.0
    ),
    "passes": lambda a: s.passes(sp3(), a(SITE), noon(), noon() + 7200.0, 300, 10.0),
    "RangePredictionRequest.__init__": lambda a: s.RangePredictionRequest(
        "G01", a(SITE), 0.0
    ),
    "transmit_time_satellite_state": lambda a: s.transmit_time_satellite_state(
        sp3(), sat(), a(SITE), noon()
    ),
    "pseudorange_transmit_state": lambda a: s.pseudorange_transmit_state(
        sp3(), sat(), a(SITE), noon(), 2.3e7
    ),
    "observe": lambda a: s.observe(sp3(), sat(), a(SITE), noon(), 1.57542e9),
    "observe_broadcast": lambda a: s.observe_broadcast(
        made(broadcast_ranging)[0],
        made(broadcast_ranging)[1][0].satellite_id,
        a(SITE),
        made(broadcast_ranging)[3],
        1.57542e9,
    ),
    "observe_batch": lambda a: s.observe_batch(
        sp3(), [sat()] * 3, a(SITES), a(times()), 1.57542e9
    ),
    "predict_batch": lambda a: s.predict_batch(
        sp3(), [sat()] * 3, a(SITES), a(times()), 1.57542e9
    ),
    "predict_batch_with_media": lambda a: s.predict_batch_with_media(
        sp3(), [sat()] * 3, a(SITES), a(times()), 1.57542e9
    ),
    "predict_with_media": lambda a: s.predict_with_media(
        sp3(), sat(), a(SITE), noon(), 1.57542e9
    ),
    "sagnac_rotate_ecef_m": lambda a: s.sagnac_rotate_ecef_m(a(FAR), 0.075),
    "sagnac_range_m": lambda a: s.sagnac_range_m(a(FAR), a(SITE)),
    "correlate_against": lambda a: s.correlate_against(iq(a), [1, -1, 1], 2.0e6, 1.0e3),
    "correlate": lambda a: s.correlate(iq(a), 5),
    "acquire": lambda a: s.acquire(iq(a, 2046), 5),
    "RaimWeights.by_satellite": lambda a: s.RaimWeights.by_satellite(
        ["G01", "G02", "G03"], a([1.0, 0.5, 0.25])
    ),
    "SatelliteAntennaFrequency.__init__": lambda a: s.SatelliteAntennaFrequency(
        "G01", a([0.1, -0.2, 1.0]), [(0.0, 0.001), (5.0, 0.002)]
    ),
    "ppp_corrections": lambda a: s.ppp_corrections(
        made(ppp._sp3), [ppp._epoch()], a(ppp.RECEIVER_M), True, True
    ),
    "ppp_corrections_with_validity_and_tide_constants": lambda a: (
        s.ppp_corrections_with_validity_and_tide_constants(
            made(ppp._sp3), [ppp._epoch()], a(ppp.RECEIVER_M), True, True
        )
    ),
    "ppp_filter_update": filter_update,
    "MovingBaselineEpoch.__init__": moving_epoch,
    "solve_moving_baseline": moving_solve,
    "multipath_arc_rms_m": lambda a: s.multipath_arc_rms_m(a(SERIES)),
    "RinexObs.edit_header": lambda a: (
        nequick.observations(nequick.OBS)
        .edit_header(approx_position_m=a(SITE))[0]
        .header
    ),
    # Ionosphere and height grids
    "TecGrid.__init__": tec_grid,
    "TecGrid.slant_tec_xyz": lambda a: made(tec.small).slant_tec_xyz(
        tec.EPOCH, a([tec.RADIUS, 10.0, 20.0]), a([2.6e7, 1e6, 2e6]), tec.spherical
    ),
    "TecGrid.slant_delay_xyz": lambda a: made(tec.small).slant_delay_xyz(
        tec.EPOCH,
        a([tec.RADIUS, 10.0, 20.0]),
        a([2.6e7, 1e6, 2e6]),
        1.57542e9,
        tec.spherical,
    ),
    "TecGridSamples.__init__": tec_samples,
    "TecGridSamples.__init__#valid": tec_valid,
    "GeoidGrid.undulations_deg": lambda a: made(geoid).undulations_deg(
        a([[0.5, 0.25], [1.5, 0.75], [1.0, 1.9]])
    ),
    "GeoidGrid.undulations_rad": lambda a: made(geoid).undulations_rad(
        a(np.radians([[0.5, 0.25], [1.5, 0.75], [1.0, 1.9]]))
    ),
    "coarse_geoid_undulations_rad": lambda a: s.coarse_geoid_undulations_rad(
        a(POINTS_RAD)
    ),
    "coarse_geoid_undulations_deg": lambda a: s.coarse_geoid_undulations_deg(
        a(POINTS_DEG)
    ),
    "geoid_undulations_rad": lambda a: s.geoid_undulations_rad(a(POINTS_RAD)),
    "geoid_undulations_deg": lambda a: s.geoid_undulations_deg(a(POINTS_DEG)),
    "egm96_undulations_rad": lambda a: s.egm96_undulations_rad(a(POINTS_RAD)),
    "egm96_undulations_deg": lambda a: s.egm96_undulations_deg(a(POINTS_DEG)),
    "DtedTerrain.height_batch": lambda a: terrain().height_batch(a(LON_LAT)),
    "DtedTerrain.height_batch_with_validity": lambda a: (
        terrain().height_batch_with_validity(a(LON_LAT))
    ),
    "MmapTerrain.height_batch": lambda a: made(store).height_batch(a(LON_LAT)),
    "MmapTerrain.height_batch_with_validity": lambda a: made(
        store
    ).height_batch_with_validity(a(LON_LAT)),
    "MmapTerrain.orthometric_height_batch": lambda a: made(
        store
    ).orthometric_height_batch(a(LON_LAT)),
    # Terrestrial frames and time
    "HelmertParameters.__init__": lambda a: s.HelmertParameters(
        a([1.0, 2.0, 3.0]), 0.5, a([0.1, 0.2, 0.3])
    ),
    "HelmertRates.__init__": lambda a: s.HelmertRates(
        a([1.0, 2.0, 3.0]), 0.5, a([0.1, 0.2, 0.3])
    ),
    "frame_catalog_propagate_position": lambda a: s.frame_catalog_propagate_position(
        a(SITE), a([0.01, 0.02, 0.03]), 2010.0, 2020.0
    ),
    "frame_catalog_transform": lambda a: s.frame_catalog_transform(
        a(SITE), *FRAMES, 2015.0, velocity_m_per_year=a([0.01, 0.02, 0.03])
    ),
    "frame_catalog_transform_from_epoch": lambda a: (
        s.frame_catalog_transform_from_epoch(
            a(SITE), a([0.01, 0.02, 0.03]), 2010.0, *FRAMES, 2020.0
        )
    ),
    "plate_velocity": lambda a: s.plate_velocity(a(SITE), *PLATE),
    "plate_velocity_enu": lambda a: s.plate_velocity_enu(a(SITE), *PLATE),
    "plate_displacement": lambda a: s.plate_displacement(
        a(SITE), *PLATE, 2010.0, 2020.0
    ),
    "propagate_position_on_plate": lambda a: s.propagate_position_on_plate(
        a(SITE), *PLATE, 2010.0, 2020.0
    ),
    "transform_between_epochs": lambda a: s.transform_between_epochs(
        a(SITE), FRAMES[0], 2010.0, FRAMES[1], 2020.0, *PLATE
    ),
    "teme_to_gcrs": lambda a: s.teme_to_gcrs(a(ROWS_KM), a(ROWS_KM_S), epochs(a)),
    "gcrs_to_teme": lambda a: s.gcrs_to_teme(a(ROWS_KM), a(ROWS_KM_S), epochs(a)),
    "gcrs_to_itrs": lambda a: polar(s.gcrs_to_itrs, a),
    "gcrs_to_itrs_with_validity": lambda a: polar(s.gcrs_to_itrs_with_validity, a),
    "itrs_to_gcrs": lambda a: polar(s.itrs_to_gcrs, a),
    "itrs_to_gcrs_with_validity": lambda a: polar(s.itrs_to_gcrs_with_validity, a),
    "geodetic_to_ecef": lambda a: s.geodetic_to_ecef(
        a([[10.0, 20.0, 0.1], [-35.5, 140.25, 0.5]])
    ),
    "ecef_to_geodetic": lambda a: s.ecef_to_geodetic(a(ROWS_KM)),
    "leap_seconds_batch": lambda a: s.leap_seconds_batch(
        a([[1980, 1, 6], [1999, 1, 2], [2020, 6, 24]], np.int64)
    ),
    "sun_moon_eci": lambda a: s.sun_moon_eci(epochs(a)),
    "sun_moon_ecef": lambda a: s.sun_moon_ecef(epochs(a)),
    "teme_to_gcrs_position_covariance": lambda a: s.teme_to_gcrs_position_covariance(
        a(COV3), (2_459_033.0, 0.25)
    ),
    # Orbits
    "Sgp4Satellite.propagate_minutes": lambda a: tca.PRIMARY.propagate_minutes(
        a([0.0, 10.0, 95.0])
    ),
    "Sgp4Satellite.propagate_jd": lambda a: tca.PRIMARY.propagate_jd(
        a([2458303.0, 2458304.0]), a([0.25, 0.5])
    ),
    "Sgp4Satellite.propagate_minutes_with_decay_latch": lambda a: latched(
        "propagate_minutes_with_decay_latch", a, a([0.0, 10.0, 95.0])
    ),
    "Sgp4Satellite.propagate_jd_with_decay_latch": lambda a: latched(
        "propagate_jd_with_decay_latch", a, a([2458303.0, 2458304.0]), a([0.25, 0.5])
    ),
    "Sgp4Satellite.propagate": lambda a: tca.PRIMARY.propagate(epochs(a)),
    "Sgp4Satellite.propagate_with_decay_latch": lambda a: latched(
        "propagate_with_decay_latch", a, epochs(a)
    ),
    "Sgp4Satellite.look_angles": lambda a: tca.PRIMARY.look_angles(
        station(), epochs(a)
    ),
    "Sgp4Satellite.visibility_series": lambda a: tca.PRIMARY.visibility_series(
        station(), epochs(a)
    ),
    "Sgp4Satellite.ground_track": lambda a: tca.PRIMARY.ground_track(epochs(a)),
    "Sgp4Satellite.ground_track_with_validity": lambda a: (
        tca.PRIMARY.ground_track_with_validity(epochs(a))
    ),
    "Constellation.propagate": lambda a: fleet().propagate(epochs(a)),
    "Constellation.propagate_detailed": lambda a: fleet().propagate_detailed(epochs(a)),
    "Constellation.propagate_minutes": lambda a: fleet().propagate_minutes(
        a([0.0, 10.0, 95.0])
    ),
    "Constellation.propagate_minutes_detailed": lambda a: (
        fleet().propagate_minutes_detailed(a([0.0, 10.0, 95.0]))
    ),
    "Constellation.look_angle_arcs": lambda a: fleet().look_angle_arcs(
        station(), epochs(a)
    ),
    "Constellation.look_angle_arcs_detailed": lambda a: (
        fleet().look_angle_arcs_detailed(station(), epochs(a))
    ),
    "Constellation.ground_tracks": lambda a: fleet().ground_tracks(epochs(a)),
    "Constellation.ground_tracks_detailed": lambda a: fleet().ground_tracks_detailed(
        epochs(a)
    ),
    "propagate_batch": lambda a: s.propagate_batch(two(), epochs(a)),
    "look_angles_batch": lambda a: s.look_angles_batch(two(), station(), epochs(a)),
    "ground_tracks_batch": lambda a: s.ground_tracks_batch(two(), epochs(a)),
    "propagate_state": lambda a: s.propagate_state(0.0, a(P), a(V), a([0.0, 60.0])),
    "CartesianState.__init__": lambda a: s.CartesianState(0.0, a(P), a(V)),
    "OemState.__init__": lambda a: s.OemState(
        "2020-06-24T12:00:00", a(P), a(V), acceleration_km_s2=a([0.1, 0.2, 0.3])
    ),
    "OemCovariance.__init__": lambda a: s.OemCovariance(
        "2020-06-24T12:00:00", a([0.5 * i for i in range(1, 22)])
    ),
    "OpmState.__init__": lambda a: s.OpmState("2020-06-24T12:00:00", a(P), a(V)),
    "OpmCovariance.__init__": lambda a: s.OpmCovariance(
        a([0.5 * i for i in range(1, 22)])
    ),
    "OpmManeuver.__init__": lambda a: s.OpmManeuver(
        "2020-06-24T12:00:00", 10.0, -1.0, "RTN", a([0.1, 0.2, 0.3])
    ),
    "CdmObject.__init__": cdm,
    "rv2coe": lambda a: s.rv2coe(a(P), a(V), 398_600.4418),
    "rv2eq": lambda a: s.rv2eq(a(P), a(V), 398_600.4418),
    "rv2mee": lambda a: s.rv2mee(a(P), a(V), 398_600.4418),
    "lambert_battin": lambda a: s.lambert_battin(
        a([15945.34, 0.0, 0.0]),
        a([12214.83, 10249.46, 0.0]),
        a([0.0, 5.0, 0.0]),
        4560.0,
    ),
    "gibbs": lambda a: s.gibbs(
        a([0.0, 0.0, 6378.1363]), a([0.0, -4464.696, -4464.696]), a([0.0, 5740.3, 3189])
    ),
    "hgibbs": lambda a: s.hgibbs(
        a([3419.85564, 6019.82602, 2784.60022]),
        a([2935.91195, 6326.18324, 2660.59584]),
        a([2434.95202, 6597.38674, 2521.52311]),
        0.0,
        76.48 / 86400.0,
        153.04 / 86400.0,
    ),
    "gauss_angles": gauss_rows,
    "GnssAttitudeProvider.attitude_batch": lambda a: s.GnssAttitudeProvider(
        made(attitude)[0]
    ).attitude_batch(made(attitude)[1], a([0.0, 60.0, 300.0])),
    "GnssAttitudeProvider.evaluation_batch": lambda a: s.GnssAttitudeProvider(
        made(attitude)[0]
    ).evaluation_batch(made(attitude)[1], a([0.0, 60.0, 300.0])),
    "OrekitGnssAttitudeProvider.attitude_batch": lambda a: s.OrekitGnssAttitudeProvider(
        made(attitude)[0]
    ).attitude_batch(made(attitude)[1], a([0.0, 60.0, 300.0])),
    "gnss_attitude_batch": lambda a: s.gnss_attitude_batch(
        *made(attitude), a([0.0, 60.0, 300.0])
    ),
    "gnss_attitude_batch_with_turn_timing": lambda a: (
        s.gnss_attitude_batch_with_turn_timing(
            *made(attitude), a([0.0, 60.0, 300.0]), s.TurnTiming.GEOMETRIC
        )
    ),
    # Sun, moon and tides
    "shadow_fraction": lambda a: shadow(s.shadow_fraction, a),
    "shadow_fraction_with_model": lambda a: shadow(
        s.shadow_fraction_with_model, a, s.EarthShadowModel.WGS84_OBLATE
    ),
    "eclipse_status": lambda a: shadow(s.eclipse_status, a),
    "sun_angle": lambda a: shadow(s.sun_angle, a),
    "moon_angle": lambda a: shadow(s.moon_angle, a),
    "sun_elevation": lambda a: shadow(s.sun_elevation, a),
    "phase_angle": lambda a: shadow(s.phase_angle, a, a([SUN, MOON, FAR])),
    "earth_angular_radius": lambda a: s.earth_angular_radius(a(ROWS_KM)),
    "angular_separation": lambda a: s.angular_separation(a(P), a(SUN)),
    "beta_angle": lambda a: s.beta_angle(a(P), a(SUN)),
    "beta_angle_from_state": lambda a: s.beta_angle_from_state(a(P), a(V), a(SUN)),
    "sub_solar_point": lambda a: s.sub_solar_point(a(SUN)),
    "sub_observer_point": lambda a: s.sub_observer_point(a(P), 10.0, 60.0, 30.0),
    "solid_earth_tide": lambda a: tides(s.solid_earth_tide, a),
    "station_tide_displacement": lambda a: tides(s.station_tide_displacement, a),
    "station_displacement_ecef_m": lambda a: s.station_displacement_ecef_m(
        a(SITE), *DAY, 12, 0, 0.0
    ),
    "solid_earth_pole_tide": lambda a: s.solid_earth_pole_tide(
        a(SITE), *DAY, 12.0, 0.1, 0.3
    ),
    "ocean_tide_loading_arg2": lambda a: s.ocean_tide_loading_arg2(
        a(SITE), *DAY, 12.0, BLQ, PHASE
    ),
    "ocean_tide_loading": lambda a: s.ocean_tide_loading(
        a(SITE), *DAY, 12.0, BLQ, PHASE
    ),
    "ocean_tide_loading_rtklib": lambda a: s.ocean_tide_loading_rtklib(
        a(SITE), *DAY, 12.0, BLQ, PHASE
    ),
    "range_rate_and_ratio": lambda a: s.range_rate_and_ratio(
        a(P), a(V), 50.0, 8.0, 0.1, s.Instant.from_utc(*DAY, 12, 0, 0.0)
    ),
    "doppler_shift": lambda a: s.doppler_shift(
        a(P), a(V), 50.0, 8.0, 0.1, s.Instant.from_utc(*DAY, 12, 0, 0.0), 4.0e8
    ),
    "atmosphere_density": lambda a: s.atmosphere_density(
        50.0, 8.0, 400.0, 2020, 176, 43200.0, 150.0, 150.0, 4.0, ap_array=a(LONG[:7])
    ),
    "nrlmsise00": lambda a: s.nrlmsise00(
        50.0,
        8.0,
        400.0,
        doy=176,
        sec=43200.0,
        f107=150.0,
        f107a=150.0,
        ap=4.0,
        ap_array=a(LONG[:7]),
        switches=[1] * 9 + [-1] + [1] * 14,
    ),
    "Target.barycentric_state": lambda a: s.Target.barycentric_state(
        made(spk), a(SUN), a(V)
    ),
    "BodyTarget.barycentric_state": lambda a: s.BodyTarget.barycentric_state(
        made(spk), a(SUN), a(V)
    ),
    "BodyTarget.direct_barycentric_states": lambda a: (
        s.BodyTarget.direct_barycentric_states(
            a(SUN), a(V), a(MOON), a(V2), sun_position_km=a(P)
        )
    ),
    "BodyFixedPositionKm.__init__": lambda a: s.BodyFixedPositionKm(
        s.BodyFixedFrame.pck_frame(10_014, 499), a(P)
    ),
    "BodyFixedStateKm.__init__": lambda a: s.BodyFixedStateKm(
        s.BodyFixedFrame.pck_frame(10_014, 499), a(P), a(V)
    ),
    "BodyInertialPositionKm.__init__": lambda a: s.BodyInertialPositionKm(499, a(P)),
    "BodyInertialStateKm.__init__": lambda a: s.BodyInertialStateKm(499, a(P), a(V)),
    "BodyEllipsoid.surface_normal": lambda a: ellipsoid().surface_normal(
        a(ellipsoid().surface_point_at_direction([0.5, 0.6, 0.7]))
    ),
    "BodyEllipsoid.nearest_point": lambda a: ellipsoid().nearest_point(
        a([20.0, 5.0, 9.0])
    ),
    "BodyEllipsoid.surface_point_at_direction": lambda a: (
        ellipsoid().surface_point_at_direction(a([0.5, 0.6, 0.7]))
    ),
    "BodyEllipsoid.surface_intercept": lambda a: ellipsoid().surface_intercept(
        a([40.0, 1.0, 2.0]), a([-1.0, 0.01, 0.02])
    ),
    # Geometry
    "Dop.from_line_of_sight": lambda a: enu_rows(s.Dop.from_line_of_sight, a),
    "Dop.from_az_el": lambda a: s.Dop.from_az_el(
        a([0.0, 80.0, 170.0, 250.0, 300.0]),
        a([80.0, 30.0, 45.0, 20.0, 55.0]),
        site(),
        a(WEIGHTS),
    ),
    "gnss_dop": lambda a: s.gnss_dop(a(SKY), a(WEIGHTS), site()),
    "gnss_dop_with_convention": lambda a: enu_rows(
        s.gnss_dop_with_convention, a, s.EnuConvention.GEODETIC_NORMAL
    ),
    "geometry_cofactor": lambda a: enu_rows(s.geometry_cofactor, a),
    "geometry_cofactor_from_design_rows": lambda a: (
        s.geometry_cofactor_from_design_rows(
            a([[*row, 1.0] for row in SKY]), a(TURN), a(WEIGHTS)
        )
    ),
    "position_covariance_from_geometry": lambda a: enu_rows(
        s.position_covariance_from_geometry, a, 2.0
    ),
    "error_ellipse_from_geometry": lambda a: enu_rows(
        s.error_ellipse_from_geometry, a, 2.0, 0.95
    ),
    "gnss_dop_series": lambda a: s.gnss_dop_series(sp3(), a(SITE), a(times())),
    "gnss_dop_at_epoch": lambda a: s.gnss_dop_at_epoch(sp3(), a(SITE), noon()),
    "gnss_dop_series_uniform": lambda a: s.gnss_dop_series_uniform(
        sp3(), a(SITE), noon(), noon() + 600.0, 300
    ),
    "horizontal_error_ellipse": lambda a: s.horizontal_error_ellipse(a(COV3), 0.95),
    "rotate_covariance_ecef_to_enu": lambda a: s.rotate_covariance_ecef_to_enu(
        a(COV3), site()
    ),
    "error_ellipse_2x2": lambda a: s.error_ellipse_2x2(a(COV2), 0.95),
    "error_ellipse_2x2_unit": lambda a: s.error_ellipse_2x2_unit(a(COV2)),
    "PositionCovariance.__init__": lambda a: s.PositionCovariance(
        a(COV3), a(COV3 * 2.0)
    ),
    "metrics_from_enu_covariance_m2": lambda a: s.metrics_from_enu_covariance_m2(
        a(COV3)
    ),
    "metrics_from_ecef_covariance_m2": lambda a: s.metrics_from_ecef_covariance_m2(
        a(COV3), site()
    ),
    "error_ellipse_from_enu_m2": lambda a: s.error_ellipse_from_enu_m2(a(COV3)),
    "horizontal_radius_at": lambda a: s.horizontal_radius_at(a(COV3), 0.9),
    "spherical_radius_at": lambda a: s.spherical_radius_at(a(COV3), 0.9),
    "GeofencePositionUncertainty.enu_covariance_m2": lambda a: (
        s.GeofencePositionUncertainty.enu_covariance_m2(a(COV3)).covariance()
    ),
    "GeofencePositionUncertainty.ecef_covariance_m2": lambda a: (
        s.GeofencePositionUncertainty.ecef_covariance_m2(a(COV3)).covariance()
    ),
    "ReceiverGrid.from_ecef_m": lambda a: s.ReceiverGrid.from_ecef_m(
        a(SITES)
    ).positions_ecef_m(),
    "AraimRow.__init__": lambda a: s.AraimRow("G01", a(SKY[1]), 0.7),
    "ProtectionRow.__init__": lambda a: s.ProtectionRow("G01", a(SKY[1]), 0.7),
    "PositionSample.__init__": lambda a: s.PositionSample(2020.0, a(SITE), a(COV3)),
    "KinematicSolution.__init__": lambda a: s.KinematicSolution(a(SITE), a(COV3)),
    # Conjunctions and covariances
    "ConjunctionState.__init__": lambda a: s.ConjunctionState(a(P), a(V), a(COV3)),
    "encounter_frame": lambda a: s.encounter_frame(a(P), a(V), a(P2), a(V2)),
    "encounter_plane_covariance": lambda a: s.encounter_plane_covariance(
        s.encounter_frame(*map(np.array, (P, V, P2, V2))), a(COV3)
    ),
    "rtn_to_eci_covariance": lambda a: s.rtn_to_eci_covariance(a(COV3), a(P), a(V)),
    "covariance_is_symmetric": lambda a: s.covariance_is_symmetric(a(COV3)),
    "covariance_is_positive_semidefinite": lambda a: (
        s.covariance_is_positive_semidefinite(a(COV3))
    ),
    "find_tca_conjunctions": lambda a: s.find_tca_conjunctions(
        *two(),
        *WINDOW,
        0.02,
        primary_covariance_km2=a(COV3),
        secondary_covariance_km2=a(COV3 * 2.0),
        coarse_step_seconds=300.0,
    ),
    "screen_tca_conjunctions": lambda a: s.screen_tca_conjunctions(
        two()[0],
        two()[1:],
        *WINDOW,
        3000.0,
        0.02,
        primary_covariance_km2=a(COV3),
        secondary_covariance_km2=a(COV3 * 2.0),
        coarse_step_seconds=300.0,
    ),
    "find_tca_conjunctions_with_propagated_covariance": lambda a: (
        s.find_tca_conjunctions_with_propagated_covariance(
            *two(), a(ORBIT6), a(ORBIT6 * 1.5), *WINDOW, 0.02
        )
    ),
    "tca_collision_probability_with_propagated_covariance": lambda a: (
        s.tca_collision_probability_with_propagated_covariance(
            *two(),
            s.find_tca_candidates(*two(), *WINDOW)[0],
            a(ORBIT6),
            a(ORBIT6 * 1.5),
            0.02,
        )
    ),
    "screen_tca_conjunctions_with_propagated_covariance": screened,
    "tca_collision_probability": lambda a: s.tca_collision_probability(
        candidate(),
        0.02,
        primary_covariance_km2=a(COV3),
        secondary_covariance_km2=a(COV3 * 2.0),
    ),
    "CatalogStateVector.__init__": state_vector,
    "screen_catalog_pairs": lambda a: s.screen_catalog_pairs(
        a([P, P2, ROWS_KM[1]]), 50.0
    ),
    "LabeledCovariance6.__init__": lambda a: s.LabeledCovariance6(a(COV6)),
    "covariance6_km_to_m": lambda a: s.covariance6_km_to_m(a(COV6)),
    "covariance6_m_to_km": lambda a: s.covariance6_m_to_km(a(COV6)),
    "propagate_covariance6_with_stm": lambda a: s.propagate_covariance6_with_stm(
        a(COV6), a(np.eye(6) + spread(6) * 0.01)
    ),
    "interpolate_covariance6": lambda a: s.interpolate_covariance6(
        a(COV6), a(COV6 * 2.0), 0.25
    ),
    "eci_to_rtn_covariance6": lambda a: s.eci_to_rtn_covariance6(
        a(COV6), s.CartesianState(0.0, P, V)
    ),
    "rtn_to_eci_covariance6": lambda a: s.rtn_to_eci_covariance6(
        a(COV6), s.CartesianState(0.0, P, V)
    ),
    "propagate_covariance": covariance_steps,
    "StatePropagator.propagate_state_with_covariance_with_context": propagated,
    # Estimation
    "least_squares": lambda a: s.least_squares(
        "linear",
        [0.0, 0.0],
        a=a([[1.0, 0.0], [1.0, 1.0], [1.0, 2.5]]),
        b=a([1.0, 2.0, 2.5]),
    ),
    "least_squares#polynomial": lambda a: fit("polynomial", a, degree=1),
    "least_squares#exponential": lambda a: fit("exponential", a, start=[1.0, 1.0, 0.0]),
    "least_squares_drop_one": drop_one,
    "least_squares_drop_one#polynomial": lambda a: fit(
        "polynomial", a, degree=1, solve=s.least_squares_drop_one
    ),
    "normal_covariance": lambda a: s.normal_covariance(
        a([[1.0, 0.0], [1.0, 1.0], [1.0, 2.5]])
    ),
    "hessian_trace": lambda a: s.hessian_trace(a([[1.0, 0.0], [1.0, 1.0], [1.0, 2.5]])),
    "covariance_from_jacobian": lambda a: s.covariance_from_jacobian(
        a([[1.0, 0.0], [1.0, 1.0], [1.0, 2.5]]), 0.5
    ),
    "LeastSquaresStart.parameters": lambda a: nnls_from(
        s.LeastSquaresStart.parameters(a([0.5, 0.25]))
    ),
    "LeastSquaresStart.active_mask": lambda a: nnls_from(
        s.LeastSquaresStart.active_mask(a([-1, 0], np.int8))
    ),
    "lsq_linear_bvls": lambda a: s.lsq_linear_bvls(
        a([[1.0, 0.5], [0.2, 2.0], [0.7, 0.1]]),
        a([1.0, 1.5, 0.3]),
        a([0.0, 0.1]),
        a([0.4, 0.6]),
    ),
    "nnls": lambda a: s.nnls(a([[1.0, 0.5], [0.2, 2.0], [0.7, 0.1]]), a([1, 1.5, 0.3])),
    "solve_dense_qp": quadratic,
    "lambda_ils_search": lambda a: s.lambda_ils_search(a([1.2, 2.7, -3.1]), a(COV3)),
    "lambda_ils_search_with_options": lambda a: s.lambda_ils_search_with_options(
        a([1.2, 2.7, -3.1]), a(COV3)
    ),
    "bounded_ils_search": lambda a: s.bounded_ils_search(a([1.2, 2.7, -3.1]), a(COV3)),
    "mad_spread": lambda a: s.mad_spread(a(SERIES), 1.0e-9),
    "skewness": lambda a: s.skewness(a(LONG)),
    "kurtosis": lambda a: s.kurtosis(a(LONG)),
    "moments": lambda a: s.moments(a(LONG)),
    "jarque_bera": lambda a: s.jarque_bera(a(LONG)),
    "shapiro_wilk": lambda a: s.shapiro_wilk(a(LONG)),
    "sidereal_filter": lambda a: s.sidereal_filter(a(SERIES), 4.0),
    "periodicity_strength": lambda a: s.periodicity_strength(a(SERIES), a([2.0, 3.0])),
    "periodicity_strength_with_sample_interval": lambda a: (
        s.periodicity_strength_with_sample_interval(a(SERIES), a([2.0, 3.0]), 1.0)
    ),
    "AllanSeries.phase_seconds": lambda a: s.compute_allan_deviations(
        s.AllanInput(s.AllanSeries.phase_seconds(a(LONG)), 1.0)
    ),
    "AllanSeries.fractional_frequency": lambda a: s.compute_allan_deviations(
        s.AllanInput(s.AllanSeries.fractional_frequency(a(LONG)), 1.0)
    ),
    "signal_psd": lambda a: s.signal_psd(modulation(), a([0.0, 1.0e5, 7.0e5])),
    "signal_multipath_error_envelope": lambda a: s.signal_multipath_error_envelope(
        modulation(), s.MultipathOptions(0.5, 0.1, 4.0e6), a([0.0, 0.1, 0.2])
    ),
    "Sensor.__init__": lambda a: s.Sensor(a([1.0, 2.0, 3.0])),
    "locate_source": lambda a: s.locate_source(sensors(), a(ARRIVALS), 343.0),
    "locate_source_batch": lambda a: s.locate_source_batch(
        sensors(), a([ARRIVALS, [t + 0.5 for t in ARRIVALS]]), 343.0
    ),
    "locate_source_batch#list": lambda a: s.locate_source_batch(
        sensors(), [a(ARRIVALS)], 343.0
    ),
    "closed_form_initial_guess": lambda a: s.closed_form_initial_guess(
        sensors(), a(ARRIVALS), 343.0
    ),
    "source_dop": lambda a: s.source_dop(sensors(), a([100.0, 90.0]), 343.0),
    "source_crlb": lambda a: s.source_crlb(sensors(), a([100.0, 90.0]), 343.0, 1.0e-4),
    # Tracks and inertial navigation
    "TrackFilterConfig.__init__": lambda a: s.TrackFilter(track_config(a)).state,
    "TrackFilterConfig.from_position": lambda a: (
        s.TrackFilter(
            s.TrackFilterConfig.from_position(
                s.TrackCoordinateFrame.ECEF, 0.0, a(P), a(COV3), 4.0, 0.5
            )
        ).state
    ),
    "TrackState.__init__": lambda a: s.TrackState(
        s.TrackCoordinateFrame.ECEF, 0.0, a(P), a(V), a(COV6)
    ),
    "TrackFilter.from_position": lambda a: (
        s.TrackFilter.from_position(
            s.TrackCoordinateFrame.ECEF, 0.0, a(P), a(COV3), 4.0, 0.5
        ).state
    ),
    "TrackFilter.position_innovation": lambda a: track().position_innovation(
        a([p + 1.0 for p in P]), a(COV3)
    ),
    "TrackFilter.state_innovation": lambda a: track().state_innovation(
        a([*P2, *V]), a(COV6)
    ),
    "TrackFilter.update_position": lambda a: updated("update_position", a),
    "TrackFilter.update_state": lambda a: updated("update_state", a, 6),
    "TrackFilter.update_position_gated": lambda a: updated(
        "update_position_gated", a, 3, 0.99
    ),
    "TrackFilter.update_position_recorded": lambda a: recorded(False, a),
    "TrackFilter.update_position_gated_recorded": lambda a: recorded(True, a),
    "ImuCalibration.__init__": lambda a: s.ImuCalibration(
        accel_scale_misalignment=a(COV3 * 0.01), gyro_scale_misalignment=a(COV3 * 0.02)
    ),
    "NavState.__init__": lambda a: s.NavState(0.0, SITE, V, a(TURN)),
    "dcm_to_quaternion": lambda a: s.dcm_to_quaternion(a(TURN)),
    "attitude_yaw_pitch_roll_rad": lambda a: s.attitude_yaw_pitch_roll_rad(a(TURN)),
    "reorthonormalize_dcm": lambda a: s.reorthonormalize_dcm(
        a(TURN + 1.0e-6 * np.arange(9.0).reshape(3, 3))
    ),
    "InsFilterState.from_covariance": lambda a: s.InsFilterState.from_covariance(
        nav_state(), SEEN, a(spread(15))
    ),
    "InertialFilterConfig.__init__": lambda a: s.InertialFilterConfig(
        fusion.spec(), imu_to_body_dcm=a(TURN)
    ),
    "GnssFixMeasurement.position": lambda a: s.GnssFixMeasurement.position(
        0.0, SITE, a(COV3), 8
    ),
    "GnssFixMeasurement.position_velocity": lambda a: (
        s.GnssFixMeasurement.position_velocity(0.0, SITE, V, a(COV6), 8)
    ),
    "fusion_covariance_is_psd": lambda a: s.fusion_covariance_is_psd(a(COV3)),
    "reproject_covariance_psd": lambda a: s.reproject_covariance_psd(a(COV3)),
    "linearize_error_state": lambda a: s.linearize_error_state(
        nav_state(),
        fusion.FORCE,
        fusion.RATE,
        fusion.spec(),
        0.5,
        SEEN,
        imu_to_body_dcm=a(TURN),
    ),
    "error_state_transition_matrix": lambda a: s.error_state_transition_matrix(
        a(spread(15) * 1.0e-4), 0.5
    ),
    "predict_error_state_covariance": lambda a: s.predict_error_state_covariance(
        a(spread(15)), a(np.eye(15) + spread(15) * 1.0e-4), a(spread(15) * 0.1)
    ),
    "apply_error_state": lambda a: s.apply_error_state(
        nav_state(), a([0.001 * i for i in range(15)]), SEEN
    ),
    "joseph_covariance_update": lambda a: s.joseph_covariance_update(
        a(COV3),
        a([[1.0, 0.2, 0.0], [0.1, 0.9, 0.3]]),
        a([[0.3, 0.1], [0.2, 0.4], [0.05, 0.15]]),
        a(COV2),
    ),
    "ekf_correct": lambda a: s.ekf_correct(fusion.state(), *map(a, correction())),
    "ukf_correct": lambda a: s.ukf_correct(fusion.state(), *map(a, correction())),
}

# Functions without a call above, and why.
LEFT_OUT = {
    "chan_ho_initial_guess": "calls closed_form_initial_guess",
}
