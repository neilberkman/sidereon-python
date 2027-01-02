# sidereon

GNSS and astrodynamics for Python, with answers you can trust.

`sidereon` is the Python interface to the sidereon engine: a single GNSS and
astrodynamics core, written in Rust, exposed here as an idiomatic Python
package. You get orbit propagation, precise positioning, frames and time,
ephemeris handling, and format parsing through plain Python objects and numpy
arrays. The engine is reference-validated (SGP4 is bit-exact to Vallado's
implementation; frames and time check against Skyfield and IERS; the
positioning stack checks against IGS products), so the numbers match the
sources the field already trusts.

The wheel links the published Sidereon 4.19.0 engine statically. Installing
the wheel includes the native extension.

## Install

```
pip install sidereon==4.19.0
```

```python
import sidereon

print(sidereon.__version__)
```

## Example: where is the ISS in the sky right now?

No data files and no setup: give it a two-line element set and a ground
station, and ask for the look angles. The propagation and look-angle
conveniences below take time as unix microseconds (int64) and propagate arrays
in one call; other surfaces carry their own epoch types, and a parsed product
keeps the exact instants its format declared.

```python
import numpy as np
import sidereon

tle = sidereon.Tle(
    "1 25544U 98067A   24001.50000000  .00016717  00000-0  10270-3 0  9009",
    "2 25544  51.6400 208.8657 0002644 250.3037 109.7782 15.49560812999990",
)
station = sidereon.GroundStation(latitude_deg=51.5, longitude_deg=-0.1, altitude_m=10.0)

# Epochs are unix microseconds (int64); arrays propagate in one call.
epochs_us = np.array([1_704_110_400_000_000], dtype=np.int64)
look = tle.look_angles(station, epochs_us)
print(look.azimuth_deg, look.elevation_deg, look.range_km)
```

`Tle` also gives you `propagate()` (TEME state arcs as numpy arrays) and
`find_passes()` (rise/set/peak over a window). The positioning side has the same
pattern: a typed config in, a result object with numpy positions and scalar
attributes out.

For a CCSDS OMM, parse the message and initialize the SGP4/SDP4 satellite
directly. It is a `Sgp4Satellite`, as a `Tle` is, with the same methods for states, look
angles, passes and ground tracks, and every batch, constellation and close
approach search takes both;
incompatible theories or missing `MEAN_MOTION` / `BSTAR` raise
`OmmParseError` with a structured `detail` field.
Use `sidereon.parse_omm_epoch(text)` when you need the `EPOCH` field alone; it
preserves the full 15-digit fractional-second value and UTC-like leap seconds,
accepts a trailing `Z`, and raises `OmmParseError` with typed detail for invalid
input.

```python
import numpy as np
import sidereon

omm = sidereon.parse_omm_json(open("orbit.json").read())
satellite = omm.to_satellite()
epochs_us = np.asarray([1_750_000_000_000_000], dtype=np.int64)
states = satellite.propagate(epochs_us)
print(states.position_km, states.velocity_km_s)
```

```python
import sidereon

sp3 = sidereon.load_sp3(open("igs_product.sp3", "rb").read())
# An SP3 product has no ionosphere coefficients: take those of a navigation file.
gps = sidereon.load_rinex_nav("brdc.rnx").iono_corrections.gps

config = sidereon.SppConfig(
    observations=[
        sidereon.SppObservation("G08", 23_825_519.8),  # PRN, pseudorange (m)
        sidereon.SppObservation("G10", 22_717_690.1),
        # ...more satellites
    ],
    t_rx_j2000_s=646_272_000.0,
    t_rx_second_of_day_s=43_200.0,
    day_of_year=176.5,
    initial_guess=[4_500_000, 500_000, 4_500_000, 0.0],
    corrections=sidereon.SppCorrections(ionosphere=True, troposphere=True),
    klobuchar=sidereon.SppKlobucharCoeffs(gps.alpha, gps.beta),
    with_geodetic=True,
)

solution = sidereon.solve_spp(sp3, config)
print(solution.position)  # numpy [x, y, z] ECEF metres
print(solution.rx_clock_s)  # receiver clock bias, seconds
```

PROJ-compatible EGM96 vertical-grid interpolation is available when bit-level
agreement with a particular PROJ build matters. Load the public
`egm96_15.gtx` grid and select the reference build's floating-point arithmetic
explicitly:

```python
import sidereon

grid = sidereon.GeoidGrid.from_proj_egm96_gtx(open("egm96_15.gtx", "rb").read())
undulation_m = grid.undulation_proj_rad(
    latitude_rad,
    longitude_rad,
    sidereon.ProjVgridshiftArithmetic.FUSED_MULTIPLY_ADD,
)
```

Use `SEPARATE_MULTIPLY_ADD` for a PROJ build that does not contract the
multiply-add operations. Invalid coordinates raise a typed
`ProjVgridshiftError` subclass instead of panicking or extrapolating.

### IONEX ionospheric maps and slant delay

Load global ionospheric maps (IONEX) with non-fatal parser warnings, inspect paired validity masks for missing cells, and evaluate policy-aware slant delay:

```python
import sidereon

# Load IONEX product with structured parser warnings
parsed = sidereon.load_ionex_with_warnings("igs2024176.inx")
ionex = parsed.ionex
for warning in parsed.warnings:
    print(warning.kind, warning.line, warning.message)

# Missing grid nodes render as NaN alongside an explicit boolean mask
tec = (
    ionex.tec_maps
)  # shape: (n_epoch, n_lat, n_lon), float64 with NaN for missing cells
mask = (
    ionex.tec_mask
)  # shape: (n_epoch, n_lat, n_lon), bool (False indicates missing node)

# Policy-aware slant delay evaluation
policy = (
    sidereon.IonexSlantPolicy()
    .with_coverage(sidereon.IonexCoveragePolicy.HOLD)
    .with_missing_nodes(sidereon.IonexMissingNodePolicy.RENORMALIZE)
    .with_mapping(sidereon.IonexMappingPolicy.SINGLE_LAYER)
)
eval_res = ionex.slant_delay_with_policy(
    lat_deg=45.0,
    lon_deg=10.0,
    azimuth_deg=120.0,
    elevation_deg=35.0,
    epoch_j2000_s=646_272_000,
    frequency_hz=1_575_420_000.0,
    policy=policy,
)
print("Slant delay (m):", eval_res.delay_m, "is_valid:", eval_res.status.is_valid)
```

## Capabilities

The Python package mirrors the full breadth of the engine.

- **Orbit propagation:** SGP4/SDP4 from TLE/OMM, numerical propagation with a
  composable force model (spherical-harmonic geopotential to selectable degree
  and order, Sun/Moon third-body, solar radiation pressure, relativistic
  correction, atmospheric drag), NRLMSISE-00 neutral-atmosphere density
  (`atmosphere_density`, supporting both daily Ap and the 7-element 3-hour
  magnetic history `ap_array` returned by `SpaceWeatherTable.ap_array_at` and
  `SpaceWeatherTable.ap_history_at_with_policy`), and orbital-decay estimation
  with a post-decay
  validity latch and selectable gravity and integrator (`estimate_decay`),
  minutes since the epoch or split Julian dates (`Sgp4Satellite.propagate_minutes`,
  `Sgp4Satellite.propagate_jd`), batch and constellation arcs (`propagate_batch`,
  `look_angles_batch`, `look_angles_batch_at_instants`, `ground_tracks_batch`
  returning `BatchGroundTracks`, and `Constellation`), pass prediction
  (microsecond `Tle.find_passes` / `Constellation.passes` and full-precision
  `ExactSatellitePass` / `find_exact_passes` / `Tle.find_exact_passes` /
  `Constellation.exact_passes`,
  with `pass_instant_to_utc_epoch` bridging to `tropo_mapping_at_rtklib_epoch`,
  `tropo_slant_at_rtklib_epoch`, `ionex_slant_delay_at_rtklib_epoch`, and
  `ionex_slant_delay_with_policy_at_rtklib_epoch`), look angles (including
  `look_angle_at_instant`, `look_angle_arc_at_instants`, and
  `Tle.look_angles_at_instants`), ground tracks, and coverage analysis. Pass
  searches sample by orbital period by default and also look for dips below the
  mask that the samples miss; those of at most 0.5 s can stay unseen. A positive
  `time_tolerance_s` selects crossing refinement by bisection, which misses the dips
  between two of its samples.
- **Orbital mechanics:** classical, equinoctial, and modified equinoctial
  elements, anomaly conversions and Kepler propagation, Lambert transfers,
  initial orbit determination (IOD), batch least-squares orbit fitting against
  precise ephemerides (including terrestrial-frame SP3 products through the
  Earth-orientation chain, validity-aware and initial-state fits,
  multi-satellite batch fits, and state-sample fits via
  `PreciseEphemerisStateSample`, `OrientedPreciseEphemerisStateSample`,
  `Ut1ProviderRole`, and the `fit_sp3_*` / `fit_precise_ephemeris_*` helpers)
  with a per-satellite residual ledger, every fit setting on `OrbitFitOptions`
  (trust-region tolerances, integration method, geometry thresholds, and
  propagation context), numerical tolerance constants
  (`PIVOT_EPSILON`, `FREQUENCY_MATCH_EPS_HZ`, and related engine tolerances),
  and relative
  motion in RIC/RTN/LVLH frames with Clohessy-Wiltshire propagation.
- **GNSS positioning:** single-point positioning (SPP) with RTKLIB demo5
  `pntpos` (`estpos`) iteration and `estvel` Doppler velocity, every
  receiver-solution gate on the SPP solves (DOP ceilings, the plausible radius
  band, and the residual ceiling, or one `SolutionValidationOptions`),
  `solve_static` multi-epoch static positioning with covariance,
  RINEX observation assembly and solve helpers (`spp_inputs_from_rinex_obs`,
  `solve_spp_from_rinex_obs`, and `rinex_spp_receive_time_scale`) converting
  non-GPS observation scales into GPS and product time (reporting undefined
  receive epochs via `ValueError` with
  `detail["kind"] == "undefined_receive_time"`), leave-one-out redundancy
  diagnostics, and
  robust weighting, RTK (float and fixed, sequential and static arcs with
  optional receiver antenna PCO/PCV calibration via
  `ReceiverAntennaCalibration` and `ReceiverAntennaCorrections` on
  `RtkArcUpdateOptions`, `RtkFloatConfig` and `RtkFixedConfig`, the steps before a
  solve such as `prepare_rtk_cycle_slips` and `rtk_double_differences`, and wide-lane fixed RTK arcs supporting both
  `RtkArcConfig` and `RtkStaticArcConfig` via
  `solve_wide_lane_fixed_rtk_arc`), PPP (float and fixed, including automatic
  initialization across SP3, interpolant, artifact, broadcast, SBAS, and SSR
  ephemeris sources), static PPP
  temporal-correlation covariance, selectable PPP estimator strategies,
  dual-frequency TEC estimation and cycle-slip-aware epoch preparation,
  snapshot PPP RAIM/FDE and protection levels, and precise range-rate solving
  with calibrated day-length bounds, optional elevation cutoff, optional
  tropospheric-gradient estimation, DGNSS, a Huber-reweighted solve driver, and
  DOP.

  The precise-positioning extensions expose the engine records and operations
  directly:

  - TEC: `PppTecConfig`, `PppTecLevelingSample`, `PppLeveledTecSample`,
    `PppTecLevelingResult`, `PppIonosphericPiercePoint`,
    `PppCodeSlantTecEstimate`, `PppPhaseSlantTecEstimate`, `PppTecObservation`,
    `PppTecEpoch`, `PppTecEstimateSample`, `PppTecSatelliteArc`,
    `PppTecEstimate`, `code_geometry_free_m`, `phase_geometry_free_m`,
    `slant_tec_from_code_geometry_free_m`,
    `slant_tec_from_phase_geometry_free_m`, `estimate_code_slant_tec`,
    `estimate_phase_slant_tec`, `thin_shell_mapping_function`,
    `vertical_tec_from_slant_tec`, `level_slant_tec_arc`,
    `ionospheric_pierce_point`, `estimate_tec`,
    `DEFAULT_IONOSPHERIC_SHELL_HEIGHT_M`, `ELECTRONS_PER_TECU_M2`, and
    `TEC_GROUP_DELAY_COEFFICIENT`.
  - Cycle-slip and preparation: `PppCycleSlipConfig`,
    `PppRunningMeanVariance`, `PppSatelliteCycleSlipState`,
    `PppMelbourneWubbenaUpdate`, `PppGeometryFreeUpdate`,
    `PppDualFrequencyObservation`, `PppDualFrequencyEpoch`,
    `PppCycleSlipFlagObservation`, `PppCycleSlipFlagEpoch`,
    `PppWideLanePrepOptions`, `PppPreparedFloatObservation`,
    `PppPreparedFloatEpoch`, `PppSplitArc`, `PppWideLanePrepResult`,
    `PppFloatCycleSlipObservation`, `PppFloatCycleSlipEpoch`,
    `PppFloatCycleSlipTaggedObservation`, `PppFloatCycleSlipTaggedEpoch`,
    `melbourne_wubbena_cycles`, `ppp_geometry_free_m`,
    `update_melbourne_wubbena`, `update_geometry_free`,
    `ppp_detect_cycle_slips`, `prepare_widelane_fixed_epochs`,
    `split_float_cycle_slip_epochs`, `try_split_float_cycle_slip_epochs`,
    `DEFAULT_MINIMUM_ARC_LENGTH`, and `DEFAULT_RUNNING_STATISTIC_K_FACTOR`.
  - RAIM/FDE: `PppRaimConfig`, `PppRaimStatus`,
    `PppSatelliteTestStatistic`, `PppRaimResult`, `PppRaimGeometryRow`,
    `PppRaimIdentification`, `PppProtectionLevels`, `PppRaimFdeStatus`,
    `PppRaimFdeResult`, `global_test`, `global_test_with_geometry`,
    `per_satellite_statistics`, `protection_levels`, `fde_float_epoch`, and
    `solve_float_epoch_with_raim`. Brown snapshot fault protection levels require
    positive redundancy. Weighted levels use inverse-standard-deviation weights;
    `fault_free_accuracy_bounds` returns the separate K × sigma × DOP fault-free
    accuracy quantity. `SolveError.detail` distinguishes `unsupported_dof`,
    `unsupported_noncentrality`, and `numerical_protection_level` RAIM errors;
    `PppRaimFdeStatus.UNTESTED` identifies a solve without redundancy. The
    checked coverage reductions reject invalid thresholds; the older reductions
    are deprecated. Joint EKF and UKF gate reports expose their NIS, degrees of
    freedom, threshold, false-alarm probability, and acceptance verdict. RTK
    hold releases identify `UNHELD_REFERENCE` and `INCOMPATIBLE_WAVELENGTHS`.
    Tight joint-gate rejection preserves the state and covariance. EKF gates
    belong to the loose or tight `update_options`; UKF gates belong to
    `ukf_update_options`. Non-default options for a different filter kind,
    invalid probabilities, and simultaneous row and joint gates are refused.
    SPP reports `NonFinitePseudorange` and `NonPositivePseudorange`, and accepts
    an optional `max_gdop` ceiling on its RTKLIB single-clock DOP. A GDOP
    refusal has `degenerate_geometry_gdop` detail. The ADD v3.0 constructor
    reports `AraimError` detail `unsupported_constellation` for systems it
    does not cover. Carried RTK updates distinguish `missing_ambiguity_column`
    and `invalid_input` with field `state.fixed_cycles` and reason `missing`.
  - Kinematic PPP: `PppKinematicState`,
    `PppKinematicPositionProcessNoise`, `PppKinematicMotionModel`,
    `PppKinematicProcessNoise`, `PppKinematicConfig`,
    `PppKinematicUpdateSummary`, `PppKinematicEpochStatus`,
    `PppKinematicEpochSolution`, `predict_kinematic_state`,
    `correct_kinematic_state`, and `solve_kinematic_ppp`.

  The names `ppp_detect_cycle_slips` and `ppp_geometry_free_m` carry a `ppp_`
  prefix because the released carrier-phase API already uses
  `detect_cycle_slips` and `geometry_free_m` for different engine functions;
  the released functions retain their original signatures and behavior.
- **Integrity and error bounds:** RAIM fault detection and exclusion,
  multi-constellation ARAIM protection levels, SBAS protection levels
  (DO-229), per-observation reliability (minimal detectable bias,
  internal/external), typed RAIM inputs and RAIM over existing SPP solutions,
  broadcast-ephemeris FDE, observability classification of every solution
  (rank, redundancy, conditioning, plus explicit classification via
  `GeometryQualityThresholds`, `GeometryQuality.classify`, and
  `classify_geometry_quality`), configurable solution validation
  (`SolutionValidationOptions` plausible-radius and residual-RMS gates on FDE
  entry points), and covariance-derived error metrics (CEP, R95, SEP, error
  ellipse, `ErrorEllipse2`, `error_ellipse_2x2_unit`, `metric_sigma`,
  `metric_cross`, `erfc_inv`, `normal_q`, and `normal_q_inv`) that report wide
  or flagged bounds for weak geometry rather than fabricated confidence.
- **GNSS corrections and products:** SBAS, RTCM SSR, and Galileo HAS MT1
  corrections (`HasMt1Message`, `HasMt1Context`,
  `SsrCorrectionStore.ingest_has_mt1`, and
  `SsrCorrectionStore.ingest_has_mt1_with_report`) applied to broadcast
  ephemeris, RTCM 3 broadcast ephemeris decode for GPS (1019),
  GLONASS (1020), Galileo (1045/1046), BeiDou (1042), and QZSS (1044), each
  real-data validated. `RtcmGlonassEphemeris.to_broadcast_record` converts a
  1020 message to a `GlonassRecord` using the reception epoch in GPS seconds
  since J2000. `SsrCorrectionStore.query_phase_bias` gives a bias at a time with
  its status and phase arc, and `evaluate_vtec` the ionosphere delay of the
  stream. Other products include Bias-SINEX code and phase biases
  (DCB/OSB) of satellites and receivers, IGS satellite metadata SINEX (`parse_sat_metadata`,
  `load_sat_metadata`, `SatelliteMetadata`, dated PRN/SVN/COSPAR/NORAD lookups,
  PRN reassignment histories, and epoch-specific constellation catalogs via
  `from_sat_metadata_at`, `merge_sat_metadata_at`, `dated_records`, and
  `DatedCatalog`), Klobuchar (GPS and `beidou_klobuchar` on `SppConfig`),
  SBAS ionospheric grids (`sbas_iono` on `SppConfig`), NeQuick-G ionosphere,
  IONEX maps (single queries take the receiver height `height_m`), regular
  grids of the caller (`TecGrid`),
  troposphere models (Saastamoinen or the exponential ZWD wet profile through
  `TropoModel`, `ZwdProfile`, `zwd_zenith_wet_delay`, and
  `tropo_zwd_delay_xyz`, with Niell or VMF1 mapping), top-level SBAS/SSR
  decode and SSR store helpers, and NTRIP client stream handling.
- **Ephemeris and time:** broadcast ephemeris and precise SP3 products (full
  header descriptors, clocks kept beside missing orbits, optional-clock
  position reads via `try_position_optional_clock_selected_at_j2000_s` across
  all seven ephemeris sources, query time-scale inspection via
  `query_time_scale`, split-epoch velocity queries via
  `velocity_selected_at_epoch_query` and
  `BroadcastEphemeris.record_velocity_at_epoch_query`, GPS LNAV/CNAV broadcast
  ephemeris fitting and quantization via `fit_broadcast_ephemeris`,
  `broadcast_record_fit_accuracy`, and `quantize_broadcast_record`, ephemeris
  prediction quality and continuity assessment over receiver grids via
  `assess_prediction` and `prediction_continuity`, satellite maneuver and
  clock-jump detection, event-free arc splitting, and post-event broadcast
  seeding via `sp3_orbit_events`, `sp3_clock_events`, `clock_series_jumps`,
  `broadcast_events`, `post_event_broadcast_seed`, `SatelliteEventReport`,
  `SatelliteTimeline`, `SatelliteEvent`, and `PostEventSeed`, and a writer that
  raises a typed `Sp3WriteError` rather than round a value; see
  `docs/sp3.md`), RINEX 4 BeiDou-3 CNAV-1/2/3 and NavIC L1 records
  (`ModernBroadcastRecord`, `BeidouCnavFields`, `NavicL1Fields`,
  `parse_rinex_nav_modern`, `encode_rinex_nav_modern`), whole navigation files that
  can be changed and written back line for line (`RinexNavFile`), and code-specific
  BeiDou/NavIC group delays (in `BroadcastEphemeris`, `solve_broadcast`,
  `solve_rtklib`, and `solve_with_placement_pseudoranges`), JPL SPK (DAF/.bsp)
  kernels covering segment types 1, 2, 3, 5, 8, 9, 12, 13, 14, 15, 17, 18, 19,
  and 21 in little- and big-endian files, uniform satellite-state sampling across broadcast and
  precise sources with batched multi-satellite interpolation, configurable
  SP3 gap policy (`gap_threshold_factor`) and window-scoped continuity
  verification (`check_continuity` and `continuity_verdict`, with an
  orbit-class or explicit `max_speed_m_s` speed bound and a residual tolerance
  that follows the orbit), scale-aware time
  (UTC/TAI/TT/TDB/UT1 and the GNSS system times) with leap-second handling,
  ISO 8601 / RFC 3339 parsing and formatting (`Iso8601DateTime`,
  `ClockInstant.parse_iso8601`, `ClockInstant.from_datetime`,
  `ClockInstant.to_iso8601`, `ClockInstant.to_iso8601_full_precision`,
  `Iso8601Error`), calendar fields, day of the year, GNSS week, Julian date and unix
  time of a `ClockInstant`, scale-dependent GPS coordinates and split MJD
  (`GpsCoordSeconds`, `GpsCoordDays`, `ModifiedJulianDateSplit`), CCSDS
  301.0-B-4 CDS and CUC binary codecs (`decode_ccsds_cds`, `encode_ccsds_cds`,
  `decode_ccsds_cuc`, `encode_ccsds_cuc`, `CcsdsCdsTime`, `CcsdsCucTime`,
  `CcsdsTimeError`), split-TT scale resolution
  (`ResolvedTimeScales.from_tt_split`, `time_scales_from_tt_split`), and Earth
  orientation parameters (EOP). Multi-source observable prediction supports
  batched geometric and media-corrected requests via `predict_with_media`,
  `predict_batch`, and `predict_batch_with_media` with
  `ObservableTroposphereCorrection` and `ObservableIonosphereCorrection`, which
  `emission_media_batch_at_j2000_s` also accepts.
  `try_find_leap_seconds` checks the UTC date before returning TAI minus UTC.
  `utc_to_tai_jd` and `tai_to_utc_jd` preserve the order of a two-part Julian
  date across leap seconds.
- **Timing and clocks:** Allan-family stability analysis (ADEV/MDEV/HDEV/TDEV)
  and power-law clock-noise identification with a five-coefficient fit
  (IEEE 1139).
- **Estimation and detection:** scalar Kalman and alpha-beta trackers,
  innovation gating, MAD statistics, CFAR detection thresholds, and
  source localization (ToA/TDOA) from arrival times at known sensors, for one event
  (`locate_source`) or many (`locate_source_batch`).
- **Geodesy and monitoring:** Karney geodesics on WGS84,
  including `geodesic_direct_detailed` and `geodesic_inverse_detailed` for
  auxiliary arc, reduced length and both geodesic scales,
  an epoch-aware terrestrial reference frame catalog with published ITRF and
  ETRF Helmert parameter sets, station velocity (MIDAS), trajectory
  fitting with seasonal terms and offsets, step detection, network motion
  fields with common-mode removal, and repeating-geometry (sidereal)
  filtering.
- **Geometry and events:** reference frames, typed terrestrial vectors and
  geodetic conversions (`ItrfPositionM`, `ItrfVelocityMS`, `geodetic_to_itrf`,
  `itrf_to_geodetic`, `geocentric_up`, `geocentric_east`,
  `geocentric_neu_basis`), look angles, eclipse and GNSS yaw-turn season
  analysis (`season_geometry`, `eclipse_seasons`, `gnss_turn_seasons`,
  `constellation_seasons_serial`, `constellation_seasons_parallel`,
  `yaw_rate_beta_limit_rad`, and `gnss_turn_limits`), conjunction screening
  (Skyfield 1.54 range minima for TCA, Orekit 13.1.10 encounter frames, and
  Foster or `PcMethod.ALFANO_2005` collision probability, defaulting to
  `PcMethod.ALFANO_2005`; `find_tca_conjunctions`,
  `screen_tca_conjunctions`, and `tca_collision_probability` read object
  position covariances in **GCRS**, not TEME—rotate TEME covariances into GCRS
  at the TCA epoch with `teme_to_gcrs_position_covariance` or
  `teme_to_gcrs_matrix`), and angular geometry (separation, position angle,
  phase angle, beta angle).
- **Body-fixed planetary and lunar frames:** frame-tagged body-fixed
  positions, states, and orientations (`BodyFixedFrame`, `BodyFixedPositionKm`,
  `BodyFixedStateKm`, `BodyInertialPositionKm`, `BodyInertialStateKm`,
  `BodyOrientation`, `BodyFrameError`), IAU WGCCRE 2015 orientation models and
  rates across 61 solar-system bodies (`IauBody`, `IauOrientationAngles`,
  `iau_orientation_angles`, `iau_orientation`, `iau_orientation_by_naif_id`),
  NAIF binary PCK readers for types 2, 3, and 20 (`BinaryPck`,
  `BinaryPckKernels`, `PckTransform`, `parse_daf_pck`, `PckError`), lunar
  Principal-Axis and Mean-Earth/Polar-Axis frames for DE421 and DE440
  (`MoonFrameSeries`, `moon_pa_to_me_*`, `moon_me_to_pa_*`,
  `moon_pa_orientation_from_*`, `moon_me_orientation_from_*`), spherical and
  triaxial ellipsoids (`BodyEllipsoid`), planetocentric and planetographic
  coordinates (`PlanetocentricPosition`, `PlanetographicPosition`,
  `PositiveLongitudeSense`), sub-observer points (`sub_observer_point_on_body`,
  `SubPointMethod`), surface illumination angles
  (`surface_illumination_angles`, `IlluminationAngles`), and planetary/lunar
  surface observers with light time, solar deflection, and stellar aberration
  (`BodySurfaceObserver`, `BodyObserveOptions`, `BodyTarget`,
  `BodySurfaceObservation`, `BodyObserveError`, `observe_from_body_surface`).
- **Observation and almanac:** apparent places for the Sun, Moon, and any SPK
  body (astrometric and apparent RA/Dec plus az/el, with refraction and polar
  motion), sub-solar and sub-observer points, the terminator, parallactic
  angle, satellite visual magnitude, sunrise/sunset, moonrise/moonset, seasons, moon phases,
  planetary events, meridian transits, and lunar and solar eclipses. `validity` or a
  `_with_validity` function states the rule for instants outside the UT1 table.
- **Observation quality and integrity:** RINEX observation QC (completeness,
  multipath, cycle slips, clock jumps), post-solve RAIM fault detection, ARAIM protection
  levels, carrier-phase combinations, and Hatch smoothing.
- **Terrain:** DTED elevation lookup with batch probes, a memory-mappable
  terrain store with tile-list and folder builders
  (`MmapTerrain.from_dted_tile_list`, `MmapTerrain.from_dted_tree`) and store
  byte/tile metadata, and geoid height conversion from EGM96 and EGM2008 grids,
  including PROJ 9.3.0 EGM96 GTX interpolation with explicit fused or
  separately rounded arithmetic.
- **RF:** link budget (FSPL, EIRP, C/N0, antenna gain).
- **GNSS/INS fusion:** strapdown mechanization with an error-state EKF (UKF
  option), loose and tight coupling, IGG-III loose updates with an outlier
  guard, an RTS fixed-interval smoother, checkpointed time synchronization,
  a serializable filter state, and field mode: zero-velocity and
  zero-angular-rate updates with a stationarity detector, non-holonomic
  vehicle constraints, per-fix-status measurement weighting, an
  IMU-to-body mounting matrix, and a deterministic IMU bias and calibration
  (`InertialFilterConfig(imu_model=...)`), all off by default.
- **Reference-station static solve:** rover and reference observations across
  epochs in, one station coordinate with covariance and typed per-mode errors
  out, selecting fixed carrier, then code-DGNSS, then float.
- **Scenario simulation:** deterministic synthetic GNSS observables from a
  versioned scenario with a per-term error budget, plus a ground-truth ledger
  attributing solver error to each term; same scenario and seed give identical
  bytes.
- **Signal analysis:** closed-form BPSK/BOC spectra, spectral separation
  coefficients, DLL thermal-noise jitter, and multipath error envelopes,
  validated against published constants.
- **Formats:** parse and serialize TLE/OMM, CCSDS OEM/OPM/CDM/TDM, RINEX,
  CRINEX, SP3, IONEX, ANTEX, Bias-SINEX, SBAS logs, RTCM, NMEA, and
  ocean-loading BLQ. A RINEX clock product keeps the text it was read from,
  restates it byte for byte and is edited through validated setters (see
  `docs/rinex-clock.md`); an ANTEX product keeps every record the format
  defines, including exact validity seconds (see `docs/antex.md`). TDM includes
  policy-aware operations, typed diagnostics, core-derived validation display
  text, and value-comparable result objects (see `docs/tdm.md`).
- **Data acquisition:** the `sidereon.data` module downloads and caches GNSS
  products (SP3 and IONEX from IGS/MGEX analysis centers, including merged
  multi-center SP3) and DTED terrain tiles. The cache of SP3 and IONEX products
  needs Linux or macOS. On Windows these downloads raise `CacheWriteFailure`;
  load files you already have instead. CelesTrak GP catalog functions
  build validated URLs for groups, catalog numbers, launch designators, names,
  and special datasets. `parse_celestrak_gp_response` preserves accepted and
  rejected records and their source bytes; `fetch_celestrak_gp` and
  `fetch_constellation` download and parse GP data with the verified cache,
  whose default freshness period is 7,200 seconds.
  QZSS and NavIC use the combined GNSS group. A repeat-download response raises
  `CelestrakGpNotModified` with the query and last successful download time;
  its `cache_path` identifies any verified cached copy.
  NAVCEN source metadata and a cached constellation-status page fetch are also
  available. Merges from column-grid inputs
  retain SP3-writable records; higher-precision inputs can still need the
  opt-in record rounding writer. The accuracy-aware writer requires an
  explicit conservative policy when encoded standard deviations need column
  adjustment, and reports each maximum absolute SI increase. Agreement metrics use combined values before final
  column quantization. Exact-product requests can select
  direct archives, NASA CDDIS/Earthdata, local files, or caller-provided bytes
  without changing product identity. `ExactSp3Request` validates the declared
  cadence, regular epoch grid, exact half-open or inclusive coverage, producer,
  and SP3 header metadata before bytes are accepted; see
  [Public GNSS distribution sources](docs/public-gnss-distribution-sources.md).
- `horizon_mask` builds local terrain horizons from `DtedTerrain` or
  `MmapTerrain` with `HorizonStation` and `HorizonMaskOptions`.
  `GeoidGrid` reads GTX, NOAA NGS and ISG grids and supports frame-checked
  height conversion. `GeodesicEllipsoid` and `GeodesicPolygon` provide
  geodesics, closed polygon areas and open polyline lengths.
- `PlateMotionModel`, `plate_velocity_enu` and `transform_between_epochs`
  apply the published ITRF plate-motion models.
- `GnssAlmanac` reads and writes SEM and YUMA. `IgsErpFile`, the IERS
  EOP readers, and the leap-second readers expose parsed records and time and
  orientation providers. The source filenames, URLs and cache paths are
  available from `sidereon.data`.
- `parse_nmea_message` and `parse_nmea_messages` read the extended set
  of NMEA records, including proprietary packets. The sentence writers
  include `write_gns`, `write_hdt`, `write_ths`, `write_rot`,
  `write_vtg` and `write_gst`.
- `lunar_solar_eclipses_jd`, `moon_phases_jd`, `moon_phase_deg_jd`
  and `seasons_jd` work with split `JulianDate` values in TT or TDB.
  `screen_tca_catalog_serial` and `screen_tca_catalog_parallel` report
  catalog-wide close approaches and propagation errors.
- `lsq_linear_bvls`, `nnls` and `solve_dense_qp` return NumPy
  solution vectors and diagnostics of the exact minimizer, rounded once.
  If the constraints of `solve_dense_qp` have no common point, all equalities
  and inequalities are relaxed by a small tolerance, and its `status` is then
  `"relaxed"`. `least_squares` and
  `least_squares_drop_one` accept trust-region and finite-difference options.
- `BroadcastSelectionPolicy`, `SppPlacementOptions` and
  `DopplerVelocityOptions` configure signal selection, placement and velocity
  estimation. `SbasIonoVarianceModel` selects the SBAS ionosphere variance.
  `LambdaSearchOptions` caps ambiguity search, `EcksteinHechlerTerms`
  selects the propagation coefficients and `Met.standard` supplies
  troposphere inputs by height.

RAIM residual tests must be weighted with per-satellite residual variances.
The Python API takes inverse-variance weights, so build them from your range
noise model instead of using unit weights on metre-scale residuals:

```python
import math
import sidereon

used_sats = ["G01", "G02", "G03", "G04", "G05", "G06"]
residuals_m = [0.4, -0.6, 0.3, 0.1, -0.2, 0.5]
elevation_deg = {
    "G01": 72.0,
    "G02": 42.0,
    "G03": 35.0,
    "G04": 64.0,
    "G05": 50.0,
    "G06": 28.0,
}
base_sigma_m = 0.8
variances_m2 = {
    sat: (base_sigma_m / max(math.sin(math.radians(el)), 0.2)) ** 2
    for sat, el in elevation_deg.items()
}
weights = {sat: 1.0 / variances_m2[sat] for sat in used_sats}
result = sidereon.raim(used_sats, residuals_m, weights=weights)
```

The binding adds no modeling of its own: every result is exactly what the engine
computes, returned as numpy arrays, typed objects, and real Python exceptions
(`sidereon.SidereonError` and friends). Full signatures live in the bundled type
stubs (`sidereon/__init__.pyi`).

### GNSS attitude and orbit scores

`GnssBlock` identifies IGS/ANTEX spacecraft blocks and `GnssAttitudeLaw`
selects their published yaw laws or accepts explicit parameters, including
`GnssAttitudeLaw.galileo_iov_yaw_rate` for Orekit's orbital-rate-dependent
Galileo IOV law. The law exposes its `variant` and any parameters applicable
to that variant. `gnss_attitude` returns yaw, body axes, and Sun-fixed DYB
axes. Use `gnss_attitude_with_turn_timing` with `TurnTiming` (`GEOMETRIC` or
`OREKIT_SINGLE_EPOCH`) to obtain a `GnssAttitudeEvaluation` whose
`nominal_yaw_rad` and `orbit_angle_rad` are `None` where undefined while the
law still supplies a finite orientation. For sequential evaluations that
retain Orekit's turn-span cache across calls, construct a stateful
`OrekitGnssAttitudeProvider(law)` and call `provider.attitude(trajectory, t_s)`
or `provider.attitude_batch(trajectory, epochs_s)`. For multi-epoch geometric
evaluation with cached turn windows, use `GnssAttitudeProvider(law)`,
`gnss_attitude_batch`, or `gnss_attitude_batch_with_turn_timing`.
Build an `OrbitAttitudeTrajectory` from SP3, broadcast navigation, an orbit-scoring
source, an Eckstein–Hechler or Brouwer–Lyddane propagator, or DP54 dense
output. For dense output, set `dense_output=True` and
`method=IntegrationMethod.DORMAND_PRINCE_54` in `IntegratorOptions` on a
`StatePropagator` and pass `propagate_to(end_tdb_seconds).dense` to
`OrbitAttitudeTrajectory.from_dense_output`. Use `DenseOutput.coverage` for
the earliest and latest covered epochs and `DenseOutput.eval(t)` to
interpolate a Cartesian state.

Both `gnss_attitude` and `OrbitAttitudeTrajectory.sample` take TDB seconds past
J2000. Samples contain GCRF position and velocity in metres and metres per
second and the GCRF Sun position in metres. Analytic and dense-output orbits
must be in GCRF. Earth-fixed sources use the default
TDB Earth-orientation provider or a supplied `Iers2010EarthOrientationProvider`.
Use `with_velocity_half_step_s` to set the velocity difference half step in the
source's time scale. For a node-only source, choose a step that reaches an
adjacent node. The trajectory uses the analytic Sun ephemeris by default.
Use `with_de_ephemeris` to supply a JPL DE ephemeris.

`score_orbit` compares a `PredictedSp3`, `BroadcastOrbit`, or sampled
`OrbitTrajectory` with a reference SP3. With the default inertial triad, it
uses up to 11 SP3 records for Hermite reference velocity and transforms
states to GCRF using IERS 2010 with zero daily EOP corrections and subdaily
tidal corrections. It projects onto Orekit's radial, transverse, and normal
QSW axes and reports R/T/N errors, clock errors, SISRE,
and coverage by prediction horizon, satellite, and constellation. Choose the
evaluation epochs, clock datum, SISRE weights, gap policy, and terrestrial
frame reconciliation through `OrbitScoreOptions`. Supply epochs as scale-aware
`ClockInstant` values. UTC prediction horizons use elapsed SI seconds when the
source supplies the original UTC prediction origin. Use `tnw_components` for
Orekit `LOFType.TNW` projections. Pass an `Iers2010EarthOrientationProvider` to
`score_orbit_with_earth_orientation` to supply Earth orientation for GCRF
scoring. An empty provider with `ValidityMode.PERMISSIVE` supplies zero
daily EOP corrections and matches `score_orbit` bit for bit.
Both functions use finite-difference velocity for the
Earth-fixed triad. Use `score_orbit_with_hermite_reference` to supply a
custom Earth-orientation callback or use Hermite velocity with the
Earth-fixed triad. Orientation failures raise `OrbitScoreError` with kind
`earth_orientation`.

### Force estimation and orbital dynamics

`Ecom1SolarRadiationPressure`, `Ecom2SolarRadiationPressure`,
`EmpiricalRtnAcceleration`, and `EarthRadiationPressure` are force objects.
`IcgemGravityField` reads static and time-variable ICGEM coefficients and
builds `SphericalHarmonicGravity` at a selected degree, order, and tide
system. The gravity model provides body-fixed acceleration and potential at
TT epochs, as well as degree-2+ SI perturbations via
`SphericalHarmonicGravity.body_fixed_perturbation_at_si`.

Force objects report ordered `ForceParameter` values and evaluate acceleration
and derivatives with respect to the Cartesian state and force parameters.
Pass force objects in `additional_forces` to `propagate_state`,
`StatePropagator.propagate_to`, or `StatePropagator.ephemeris_with_context`.
The propagator evaluates the configured gravity and optional drag first, then
sums the additional forces in list order. Supply `DragParameters` for fixed
space weather and add a `space_weather_table` for time-varying conditions.
`atmosphere_density` evaluates NRLMSISE-00 drag-effective neutral density and
temperature directly, either in daily-Ap mode or in 3-hour magnetic history
mode when `ap_array` is supplied as a 7-element sequence or `ApHistorySample`
in the order `[daily_ap, ap_0h, ap_3h, ap_6h, ap_9h, ap_12_33h_avg,
ap_36_57h_avg]`:

```python
import sidereon

table = sidereon.load_space_weather("SW-All.csv")
epoch_j2000_s = 1398 * 86400.0  # 2003-10-30 12:00 UTC
sw = table.space_weather_at(epoch_j2000_s)
ap_history = table.ap_array_at(epoch_j2000_s)
out = sidereon.atmosphere_density(
    g_lat_deg=60.0,
    g_long_deg=-70.0,
    alt_km=400.0,
    year=2003,
    doy=303,
    sec=43200.0,
    f107=sw.f107,
    f107a=sw.f107a,
    ap=sw.ap,
    ap_array=ap_history,
)
```

For example, choose `force_model=ForceModelKind.two_body_j2()` and pass
`additional_forces=[empirical]` to integrate two-body gravity, J2, and an
empirical acceleration together.

Use `CompositeForceModel` to evaluate a sum of force objects directly and
`propagate_variational` with `VariationalEquations` for state-transition and
sensitivity matrices. `IntegratorOptions.method` accepts `IntegrationMethod`
(`AUTOMATIC`, `RUNGE_KUTTA_4`, `DORMAND_PRINCE_54`, `DORMAND_PRINCE_853`).
For state and variational propagation, the default `AUTOMATIC` selects
Dormand–Prince 8(5,3) with `Integrator.DP54` and RK4 with `Integrator.RK4`.
`propagate_state` uses automatic selection when `integrator` is omitted.
An explicit `integrator="dp54"` or `Integrator.DP54` selects the adaptive
5(4) method, and `method` can override either choice. `dense_output=True` does not change the
method. `PropagationResult.dense` is available with
`IntegratorOptions(dense_output=True, method=IntegrationMethod.DORMAND_PRINCE_54)`
and is `None` with the automatic method.
The inertial and SP3 orbit-parameter fits accept `additional_forces` through
`OrbitParameterFitOptions`. State-only precise orbit fits (`OrbitFitOptions`)
select between automatic fallback, Orekit 13.1.10 normalized QR, and damped
trust-region estimation via `OrbitFitEstimator` (`AUTO`, `NORMALIZED_QR`,
`TRUST_REGION`) and `OrbitFitOptions.trust_region(linear_solve=...)`. The default normalized-QR Gauss–Newton
estimator uses Dormand–Prince 8(5,3) (DP853) to reproduce Orekit 13.1.10's
`BatchLSEstimator` with matching force models and ephemerides. Its defaults are
`abs_tol=1.0e-6 / 1000.0` km (a `1.0e-6` m position tolerance),
`min_step=1.0e-3` s, `max_step=300.0` s, and `max_iterations=40`.
`OrbitParameterFit.iterations` counts Gauss–Newton steps.
`FormalOrbitParameterFit.evaluations` gives Orekit's count including the seed
evaluation for normalized QR and is `None` for column-scaled fits.

Fit options leave the integration method unset. Both estimators honour
explicit method choices. With automatic selection,
`integrator=Integrator.RK4` selects RK4. Otherwise the
estimator chooses its own default, DP853 for normalized QR and
Dormand–Prince 5(4) (DP54) for column-scaled. To select the 4.2.0 algorithm, pass
`estimator=OrbitParameterEstimator.column_scaled()`, `integrator=Integrator.DP54`,
`integrator_options=IntegratorOptions(abs_tol=1.0e-9, min_step=1.0e-6,
max_step=3600.0)`, and `max_iterations=25`. A fit keeps its own default for
each integrator option that is not given.
To retrieve the unscaled physical formal covariance alongside the scaled fit
covariance, use `fit_inertial_orbit_parameters_with_formal_covariance`,
`fit_sp3_ecef_orbit_parameters_with_formal_covariance`, and their
`_and_validity` variants, returning `FormalOrbitParameterFit` (with
`FormalOrbitParameterCovariance`, `sigma`, `correlation`, and `evaluations`).

For reduced orbits, default fits and `fit_gcrs_trust_region` run the
trust-region reflective algorithm with netlib numerics (Reference BLAS/LAPACK
3.12.1) and the step of MINPACK's `lmpar`. They have no option for SciPy's step,
which they took up to 4.7.0 and with which they matched SciPy run with netlib.
`least_squares`, `fit_tle` and the options of other fits take it as
`subproblem=TrustRegionSubproblem.SCIPY`. `fit_gcrs_trust_region` fits
`ReducedOrbitElements` to inertial GCRF positions with caller-supplied
parameter scales. The elements' `e`, `raan_rate_j2_rad_s`, `h`, `k`, and
`arg_perigee_rad` are required keyword arguments.
`position_velocity_gcrs_at_offset` evaluates the elements directly in metres
and metres per second.
`BrouwerLyddanePropagator.new_with_orekit_terms`,
`BrouwerLyddanePropagator.from_mean_elements_with_orekit_terms`,
`brouwer_lyddane_mean_elements_with_orekit_terms`, and
`brouwer_lyddane_osculating_elements_with_orekit_terms` expose Orekit's
periodic terms alongside Brouwer's published default.

Numerical propagation integrates in elapsed TT and accepts and returns
absolute TDB epochs. Atmospheric drag uses UT1. Cannonball solar radiation
pressure defaults to apparent-disc occultation with a WGS84 oblate Earth
and the Moon enabled; construct with separate cross-section, mass, and
reference distance via `SolarRadiationPressure.with_pressure_and_spacecraft`
and evaluate SI acceleration with Orekit's eclipse masking via
`acceleration_with_orekit_eclipse_m`. Standalone SI Orekit lighting ratios and
shadow fractions are available as `orekit_earth_lighting_ratio_m`,
`orekit_moon_lighting_ratio_m`, `orekit_earth_moon_lighting_ratio_m`, and
`orekit_earth_moon_shadow_fraction_m`. Earth radiation pressure offers opt-in
lunar occultation for reflected sunlight. Standalone lunar eclipse functions
and shadow-fraction gradients use inertial vectors in kilometres.

### Terrestrial orientation and ephemerides

`Iers2010EarthOrientationProvider` evaluates GCRF–ITRF rotations and rates
from daily EOP samples, including celestial pole offsets and subdaily
corrections; `EarthOrientation.itrf_to_gcrf_position_m` rotates terrestrial
positions directly in metres. `Iau2006Rotation` computes separate GCRS-to-CIRS
and CIRS-to-ITRS matrices from split TT and UT1 Julian dates or bracketing
IERS UTC records. Attach an orientation provider or a JPL DE binary ephemeris
to `PropagationContext` for numerical propagation, covariance transport,
orbit fitting, and decay estimation. For analytic body positions use
`sun_moon_gcrs`, `sun_moon_gcrs_at`, or `sun_moon_gcrs_at_tdb_seconds`.
Mean-of-date vector rotations (`gcrs_to_mean_of_date_vector`,
`mean_of_date_to_gcrs_vector`), Skyfield topocentric geometry
(`itrs_to_topocentric_skyfield`), and TT/TDB functions are available
independently.

### RTKLIB-exact positioning, ARAIM variants, and chi-square quantiles

- **RTKLIB-exact entry points:** `solve_rtklib` runs RTKLIB's single-frequency
  broadcast SPP estimator with `RtklibSppOptions`, `RtklibFaultExclusion`,
  `RtklibSppSolution`, and typed `RtklibSppError`. `RtklibEpoch` preserves
  whole and fractional seconds for `Sp3.position_rtklib` and
  `Sp3.transmit_state_rtklib`. `dop_rtklib`, `azimuth_elevation_rtklib`, and
  `ocean_tide_loading_rtklib` expose RTKLIB's DOP, topocentric angles, and
  HARDISP ocean tide loading. `try_azimuth_elevation_rtklib` raises
  `SolveError` with `invalid_input` detail for undefined angles.
  `try_dop_rtklib` raises `DopError` for invalid, insufficient or singular
  geometry. `ocean_tide_loading` uses HARDISP by default. Use
  `ocean_tide_loading_arg2` for the eleven-constituent IERS model.
- **Galileo code corrections** use NeQuick-G where the navigation product has
  `GAL` coefficients, and the GPS Klobuchar set otherwise. In `RinexSppOptions` this
  is `GalileoIonosphereModel.BROADCAST`, the default. With `NEQUICK_G` as
  `galileo_ionosphere`, missing coefficients raise an error that names the epoch;
  `GPS_KLOBUCHAR` takes the GPS set.
  NeQuick-G is evaluated exactly by default, at about 0.6 ms per ray on an
  Apple M4 core. Pass `nequick_g_arithmetic=NequickGArithmetic.FAST` to the
  solve, or to `nequick_g_stec_tecu` and `nequick_g_delay_m`, for double
  arithmetic at about 0.1 ms per ray. In a million random rays from the ground
  to navigation satellites the largest error found was about `2e-12` relative
  and `3e-11` TECU. Rare special rays have larger errors, up to `7e-3` relative
  and 0.5 TECU, where rounding makes the adaptive integration choose other
  panels. These are the largest errors found, not bounds. The choice has no
  effect with `GPS_KLOBUCHAR` or an SBAS grid. Assembled inputs do not carry
  it: state it again in the call that solves them.
  Both `spp_inputs_from_rinex_obs` and `spp_inputs_from_rtcm_msm` return
  epochs whose `inputs` are ready for an SPP solve. `solve_spp` and
  `solve_spp_batch` retain fractional receive times from RINEX. For RTCM, supply a
  `SignalPolicy` and a `map_epoch(system, epoch_time)` callback returning
  J2000 seconds and an `ObsEpochTime`, or `None` to skip that group. The
  assembler groups messages by receiver station, constellation and time.
  Civil labels retain UTC and GLONASS leap seconds. Invalid dates and
  out-of-range clock fields raise `ValueError`.
- **Sequential positioning** uses `ppp_filter_update` to update a float64 state
  vector and covariance in place. Use aligned, writable outputs with no
  overlapping bytes. Disjoint views of one array are valid. Each design
  column corresponds to one innovation. Packed measurements are accepted.
  A singular innovation covariance raises `PppFilterError` with
  `singular_innovation` detail and leaves both outputs unchanged.
  For static or kinematic RTK, construct `RtklibRelpos` with
  `RelposOptions`, setting `base_ecef_m`. GLONASS ambiguities stay float
  unless `glonass_ambiguity_mode` is `RelposGlonassAmbiguityMode.ON`. Pass each
  `RelposEpoch` to `update` with rover observations first, then base
  observations, and a `RelposRoverFix`. Check `status` before reading the
  fixed solution. The state and covariance arrays are independent copies.
  `rtklib_satellite_number` and `rtklib_satellite_system` convert between a
  system and PRN and the RTKLIB satellite number that `valid_satellite` takes.

  ```python
  import numpy as np
  import sidereon

  state = np.array([2.5, 0.0, -1.25])
  covariance = np.array([[4.0, 0.2, 0.125], [0.2, 1.0, 0.3], [0.125, 0.3, 2.0]])
  design = np.array([[1.0, -0.5], [0.0, 0.0], [-0.25, 1.0]])  # one column per innovation
  innovation = np.array([1.1, -2.3])
  noise = np.array([[1.0, 0.15], [0.15, 0.75]])

  try:
      sidereon.ppp_filter_update(state, covariance, design, innovation, noise)
  except sidereon.PppFilterError as err:
      print(err.detail["kind"])  # state and covariance are unchanged
  else:
      print(state, np.diag(covariance))
  ```
- **ARAIM and chi-square:** `araim_with_algorithm` and `araim_detailed` select
  `AraimAlgorithm.CONSERVATIVE` (the default two-pass EU-US Working Group C
  ARAIM ADD v3.1 algorithm using the caller's `max_fault_order`),
  `AraimAlgorithm.MAAST_AUTOMATIC` (the same two-pass algorithm with fault
  order derived from event probabilities and the unmonitored-risk threshold),
  or `AraimAlgorithm.ADD_FIRST_PASS`. Protection levels and all other numbers are
  exact for the given doubles, rounded once. `araim_detailed` returns an
  `AraimDetailedResult` with per-mode `FaultModeStatus` values. `chi2_inv_accurate`,
  `chi2_isf_accurate`, `chi2_inv_cephes`, and `chi2_isf_cephes` expose the
  compensated extreme-tail and Cephes chi-square quantile routines directly.

## One engine, every language

sidereon is one validated core with first-class interfaces, so the numbers are
the same everywhere:

- [sidereon](https://github.com/neilberkman/sidereon): the Rust core and engine
- [sidereon-c](https://github.com/neilberkman/sidereon-c): C interface
- [sidereon-go](https://github.com/neilberkman/sidereon-go): Go interface
- [sidereon-ex](https://github.com/neilberkman/sidereon-ex): Elixir interface
- [sidereon-wasm](https://github.com/neilberkman/sidereon-wasm): WebAssembly interface

See the live demo and docs at [sidereon.dev](https://sidereon.dev).

## Building from source

For contributors: `pip install maturin`, then `maturin develop` from the repo.
For tests, set `SIDEREON_CORE_FIXTURES` to
`crates/sidereon-core/tests/fixtures` from the [Sidereon 4.19.0 engine release](https://github.com/neilberkman/sidereon/tree/v4.19.0).

## License

MIT.
