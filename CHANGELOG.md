# Changelog

All notable changes to the Sidereon Python interface are documented here.

## [4.19.0] - 2027-01-02

### Changed

- Use the published engine crates `sidereon` 4.19.0 and `sidereon-core` 4.19.0.
- Compared with 4.18.0, the installed arm64 extension shrinks from 45.8 to
  43.7 MB on Linux and from 46.1 to 43.4 MB on macOS. Wheel downloads
  remain about 19 MB on both platforms.
- The README states that the cache of SP3 and IONEX downloads needs Linux or
  macOS. On Windows these downloads raise `CacheWriteFailure`, as before.

## [4.18.0] - 2026-12-31

### Changed

- Use the published engine crates `sidereon` 4.18.0 and `sidereon-core` 4.18.0.
- On arm64, wheel downloads fall from 23.16 to 19.17 MB on Linux and from 21.49 to
  19.17 MB on macOS. On x86-64, they fall from about 22.9 to 20.5 MB on Linux and
  from about 23.0 to 20.8 MB on macOS. Windows download sizes are unchanged.
  With the smaller wheels, operating system crash reports no longer name internal native functions.
  Python exceptions and tracebacks are unchanged, including those from native panics.
- `DegradationParams()` is the case in which the degradation parameters are not applied:
  `eps_fc_m` is 8, where it was 0. ICAO Annex 10 (Volume I, Appendix B, 3.5.5.6.2) adds 8 m to
  the UDRE sigma for a receiver that applies SBAS corrections without these parameters, so the
  former default was too small for everybody who did not compute the terms. It is also the
  default of `degradation` in `SbasErrorModel.from_store`. Default protection levels get
  larger: for UDREI 5 `sbas_sigma_flt_m` gives 8.91 m, where it gave 0.91 m. If you know that
  your terms are zero, pass `DegradationParams.none()`, which keeps the former numbers. If you
  compute the terms, set all of them, `eps_fc_m` too: left out it is 8, also with `rss_udre`
  true.
- `DegradationParams` raises `ValueError` for invalid terms: `delta_udre` has to be positive,
  the other terms non-negative, all finite. The constructor took them, and `sbas_sigma_flt_m`
  and `SbasErrorModel.from_store` raised it later. `sbas_sigma_flt_m` gives `None` only for a
  UDREI without a variance, 14 and 15, and raises `ValueError` for a sigma beyond the range of
  binary64.
- `degradation` of `sbas_sigma_flt_m` can be left out and is then `DegradationParams()`, as in
  `SbasErrorModel.from_store`.
- The delays and variances of `SbasIonoGrid` and position solves with such a grid take less
  time.

### Fixed

- `sbas_sigma_flt_m` (4.16.0 and 4.17.0) and `SbasErrorModel.from_store` (0.15.0 to 4.17.0)
  combine the degradation terms as RTCA DO-229 and ICAO Annex 10 do. With the values of
  `DegradationParams.none()` these sums do not change.
  - With `rss_udre` false `eps_fc_m`, `eps_rrc_m`, `eps_ltc_m` and `eps_er_m` are added to the
    UDRE sigma. Their sum was combined with it as a root sum square, and the sigma was too
    small: 1.35 m instead of 1.91 m for UDREI 5 and one term of 1 m.
  - `delta_udre` multiplies the UDRE sigma, with `rss_udre` false and true. It multiplied the
    variance. If you passed the square of the broadcast factor, pass the factor itself now.
  - `eps_iono_m` is added to the GIVE sigma of each grid point, before the interpolation and
    the obliquity factor. It was added after both, which is too small by up to the obliquity
    factor where the message has `RSS_iono` 0. Where it has `RSS_iono` 1, the old sigma could
    be too small or too large, and the new one is an upper bound.
- `sbas_sigma_flt_m` gives every sigma within the range of binary64. It was `None` where the
  square of a term is beyond that range, as for `eps_fc_m` 1e200.
- `SbasErrorModel.from_store` multiplies the ionospheric sigma of GLONASS satellites by 1.0384,
  the squared ratio of the highest GLONASS L1 carrier to that of GPS. It was up to 3.8 % too
  small. Pierce point and obliquity factor are those at the height of the receiver, no longer
  those on the ground. A receiver at or above the ionospheric shell, 350 km, is refused.
- `SbasIonoGrid.slant_delay_m`, `SbasIonoGrid.slant_variance_m2`,
  `SbasIonoGrid.slant_variance_do229_m2` and `SbasErrorModel.from_store` take the same grid
  points, those that ICAO Annex 10 (3.5.5.5.4) and DO-229 select from the IGP mask. The delays
  followed RTKLIB since 4.4.0, and the error model took the nearest points with a delay,
  whatever their distance, and with three points extrapolated outside their triangle, so a
  sigma could be too small. Position solves with an SBAS ionosphere grid change with them.
  - Between 55 and 85 degrees of latitude the corrections can change, by metres.
  - Between 75 and 85 degrees they are interpolated from two points at 75 and two at 85
    degrees, each pair to the longitude of the pierce point. There are corrections beyond 85
    degrees, up to 55 degrees from a cell of 10 by 10 degrees where there is none of 5 by 5,
    and in the cells across 180 degrees of longitude.
  - There is no delay and no variance, and the error model is refused with `ValueError`, where
    a selected point is "do not use" or had no delay so far, where a selected point is not
    monitored and the other three cannot be used, where the mask has only three points of the
    cell, the pierce point is outside their triangle and no cell of 10 by 10 degrees holds it,
    and where only a larger cell holds the pierce point. There is no variance, and the error
    model is refused, where a point that is used has no valid GIVE variance. Position solves
    leave such a satellite out as `SbasIonoUncovered`.
  - Where the same points up to 75 degrees, four or three, are selected as before with the same
    entries, delays and variances are the same to the last bit. A point that two bands have is
    read from its latest entry; it was read from the lower band.
- `dyb_axes` and `dyb` of the attitudes are orthonormal for every direction of the Sun. With
  the Sun nearly along the radial direction the Y axis was not perpendicular to D: by up to
  1e-13 where the Sun was 1e-3 rad off, more the closer it was, and by any amount below 1e-15
  rad. Below 1e-3 rad the Y axis moves by about 1e-16 divided by the angle in radians. For very
  short and very long vectors the axes were not unit vectors.
- `dyb_axes` and the attitudes have these axes for every Sun that is not exactly along the
  radial direction. Where the product of the unit vectors rounded to zero, `dyb_axes` refused
  such a Sun as degenerate geometry, and `dyb` was `None`. `dyb_axes` also refused nonzero
  vectors shorter than about 1e-162 m.
- `nominal_yaw`, `gnss_attitude`, `gnss_attitude_with_turn_timing`, their batch forms,
  `GnssAttitudeProvider` and `OrekitGnssAttitudeProvider` give orthonormal body axes for a
  velocity nearly parallel to the position. They were off by up to about 1e-8, and by up to
  about 1e-7 with the Sun exactly radial and an angle of 1e-8 rad. For such a Sun the yaw,
  which is undefined there and decided by rounding, can change. Orbits, whose velocity is never
  that close to radial, keep their results.
- `station_displacement_ecef_m`, `station_displacement_ecef_m_at_epoch` and
  `station_displacement_ecef_m_batch` refuse a displacement beyond the range of binary64 with
  the kind `"invalid_input"` and the field `"displacement"`. It was infinite.
- `dop_rtklib` gives zero for every DOP where one is beyond the range of binary64, as for other
  geometries without a DOP. Some were infinite for satellites all within about 1e-308 rad of
  the horizon and for azimuths equal to within about 1e-313 rad. `try_dop_rtklib` refused these
  geometries before.
- `reliability_design` and `reliability_araim` give finite numbers or an error. With a
  noncentrality near the end of the range of binary64 the bias, the bias-to-noise ratio and the
  external effect were infinite. Results within the range are given now, and others are refused
  with `QualityError` of the kind `"invalid_reliability_parameter"`, and `reliability_araim`
  with `ValueError` of the kind `"invalid_allocation"`.
- `SatelliteIsmModel.add_v3_0` refuses range errors and a bias outside [0, 1e30] m and a
  probability that is neither 0 nor in [1e-100, 1) with `ValueError` of the kind
  `"invalid_ism"`. It gave a model with these values, for a range error above about 1e154 m
  with an infinite effective sigma. `araim` refused such a model, but `reliability_araim` took
  one with an invalid bias or probability.

## [4.17.0] - 2026-12-30

### Added

- `locate_source_batch` locates many events with one sensor array, on several threads unless
  `parallel=False`. Each event has a `SourceLocateBatchResult` with the solution or the
  `SourceLocalizationError` that `locate_source` gives for it, and an event that fails does
  not stop the others.

### Changed

- Use the published engine crates `sidereon` 4.17.0 and `sidereon-core` 4.17.0.
- `locate_source`, `source_dop` and `source_crlb` take less time, with the same results to the
  last bit.
- Functions take numpy arrays that are not contiguous, such as `epochs[::2]` or a column of a
  2-D array, and copy them. 51 functions raised `ValueError` for a 1-D array of this kind, among
  them most that take epochs, and `mad_spread` raised `PrimitiveError`, while other functions
  took it. Contiguous arrays are read as before. The outputs of `ppp_filter_update` still have
  to be aligned, and arrays of the other byte order still raise `TypeError`.
- Lengths are compared before the values are read. If an array has both a wrong length and a
  value that is not finite, the `ValueError` now names the length.

### Fixed

- Fields of packed structured arrays are read correctly. **Every version from 0.8.0, the first on
  PyPI, to 4.16.0 reads them from wrong places in memory, and most calls then give wrong numbers
  without an error**; some raise an error about the values, such as a covariance that is not
  positive semidefinite.
  - Affected: an array whose elements do not lie a whole number of elements apart, so that
    `any(s % a.itemsize for s in a.strides)` is true. That is typically a field of a structured
    array without `align=True`, such as `a["p"]` with
    `np.dtype([("p", "f8"), ("k", "i4")])`, where the elements of 8 bytes lie 12 bytes apart.
    Records read from a binary file often have this form.
  - Not affected: ordinary arrays, their slices and columns, reversed and transposed arrays,
    and fields of a structured array with `align=True`.
  - In an older version, pass a copy: `a["p"].copy()`.
  - Over 120 functions and constructors of 4.16.0 are affected, in these groups: frame
    transforms, geodetic coordinates, geoid and terrain heights, sun, moon and eclipse geometry,
    dilution of precision, covariances and error ellipses, conjunctions, orbit determination from
    angles, `observe_batch`, `predict_batch`, `leap_seconds_batch`, `TecGrid`, signal correlation,
    least squares and integer least squares, `TrackFilter`, and the inertial and fusion filters.
- `TecGrid` and `TecGridSamples` take every byte of a mask but 0 as True, as numpy does.
  `TecGridSamples` since 3.0.0 and `TecGrid` since 4.16.0 take even bytes as False and leave out
  the values of these cells without an error. That concerns masks made with `.view(bool)` or
  `np.frombuffer(..., bool)` that hold bytes other than 0 and 1, such as `(flags & 2).view(bool)`;
  the result of a comparison is not affected. In an older version, write `(flags & 2) != 0`.
- `leap_seconds_batch` raises `OverflowError` for a year, month or day that does not fit in
  32 bits, as `leap_seconds` does. The number was cut to its low 32 bits, so that the year
  2**32 + 2020 gave the leap seconds of 2020.
- `locate_source`, `closed_form_initial_guess`, `chan_ho_initial_guess`, `source_dop` and
  `source_crlb` read an array that is not contiguous, such as a column of a 2-D array. They
  raised `SourceLocalizationError`, and a copy with `np.ascontiguousarray` was needed.
- Arrays that start at any byte, such as `np.frombuffer(data, offset=1)`, are copied before
  they are read. Reading them in place was not defined, though 4.16.0 gave the right numbers
  where this was tried.
- `observable_states_at_j2000_s`, `emission_media_batch_at_j2000_s` and `gnss_dop_series` copy
  the epochs before they start. The function of an `EphemerisFunctionSource`, or another
  thread, that wrote to the array during the call changed the epochs of the call, and one that
  resized the array ended the process.
- `screen_tca_conjunctions_with_propagated_covariance` reads covariances that are parts of one
  array in a time that grows with their number. It grew with the square of the number.

## [4.16.0] - 2026-12-29

### Added

- `SppSolution.ionosphere_models` says which model corrected each system, as members of
  the new `AppliedIonosphere`, and `ionosphere_applied` and `troposphere_applied` whether
  the solve made these corrections.
- `SppKlobucharCoeffs.GPS_2004_01_01`, the GPS coefficients RTKLIB takes where it has none.
- `GalileoIonosphereModel.BROADCAST`, the new default of `RinexSppOptions`, and
  `SppConfig(galileo_nequick=GalileoIonosphereModel.GPS_KLOBUCHAR)`, which corrects Galileo
  with the GPS coefficients. `SppConfig.klobuchar` gives the stated GPS coefficients.
- `SignalPolicy.rtcm_default()`. `RinexSppOptions()` without `obs` and `signal_policy` takes
  it; before, it raised `ValueError`.
- `validate_solution` and `validate_solution_values` check a finished solution, or its
  values, against the limits of a `SolutionValidationOptions`.
- Every position, velocity, differential and precise point solve, with fault exclusion or
  without, and the solves over observation files take every ephemeris source: `Sp3`,
  `Sp3Selection`, `PreciseEphemerisSamples`, `PreciseEphemerisInterpolant`,
  `PreciseInterpolantArtifact`, `BroadcastEphemeris`, `SbasCorrectedEphemeris`,
  `SsrCorrectedEphemeris` and two new ones. `solve_with_fallback` takes them as its second
  source. With an `SbasCorrectedEphemeris`, a config without ionosphere coefficients or grid
  takes the grid of the GEO.
- `EphemerisFunctionSource`, a function of the caller that returns an
  `EphemerisFunctionState` for a satellite and a time.
- `IonosphereSetSource`, a source with the ionosphere coefficients of a
  `BroadcastIonosphere`, among them the QZSS and NavIC sets.
- `solve_spp`, `solve_rtk_float`, `solve_rtk_fixed`, `solve_ppp_float` and `solve_ppp_fixed`
  take an `EstimationStrategy`, which describes its `EstimationRecipe`, its residual tests and
  its `AmbiguityIdPolicy`. `solve_spp` also takes a `SolverRecipe` as `solver`.
- `residual_diagnostics`, the statistics of post-fit residuals.
- `SppSolution.residual_rms_m`, `outer_iterations` and `final_robust_scale_m`, and
  `DgnssSolution.solution`, the whole solution of a differential solve.
- The members of every enum class can be keys of a dict and members of a set. Most of them
  had no hash.
- `epoch_states_receive_time` of `RinexSppEpochInputs` and `RtcmSppEpochInputs`.
- `solve_spp_batch_exact` has `parallel`, on by default as in `solve_spp_batch`.
- The visibility, pass and dilution-of-precision functions, `observe`, `observe_batch`, the
  other predictions, the satellite states, `ephemeris_sample`,
  `emission_media_batch_at_j2000_s`, the fault exclusion of a precise point epoch, the
  kinematic precise point solves, `fit_broadcast_ephemeris`, `broadcast_record_fit_accuracy`,
  `assess_prediction` and `prediction_continuity` take every ephemeris source too.
- `visible`, `visibility_series` and `passes` have `satellites`. It is required for an
  `EphemerisFunctionSource`, which lists none, also by the dilution-of-precision functions.
- `transmit_time_satellite_state` and `pseudorange_transmit_state`, the state of a satellite
  at the emission of a signal, from the geometry or from a measured pseudorange.
- `predict_ranges_with_media`, and `observable_media_corrections` for the delays on a signal
  from a stated direction.
- `sagnac_rotate_ecef_m` and `sagnac_range_m`, the rotation of the earth during the flight of
  a signal.
- `geometry_cofactor`, `geometry_cofactor_from_design_rows`,
  `position_covariance_from_geometry` and `error_ellipse_from_geometry`, the accuracy of a
  geometry without a solve, with `line_of_sight_from_az_el_deg`, `ecef_to_enu_rotation`,
  `rotate_covariance_ecef_to_enu` and `horizontal_error_ellipse`.
- `default_spp_carrier` and `default_spp_frequency_hz`, the carrier a position solve assumes
  for a system.
- The steps before a baseline solve as calls of their own: `prepare_rtk_cycle_slips`,
  `prepare_dual_rtk_cycle_slips`, `smooth_rtk_code`, `apply_rtk_elevation_mask`,
  `rtk_reference_satellites` and `rtk_double_differences`, with `RtkObservationEpoch` and
  `RtkDualFrequencyObservationEpoch` for the observations of base and rover.
- `receiver_antenna_corrections` of `RtkFloatConfig`, `RtkFixedConfig` and
  `solve_moving_baseline`.
- `RtkFixedSolution` gives its integers, float ambiguities, residuals, iterations, the
  statistics of its residuals, the test of them as an `RtkResidualValidation`, the integer
  search and the float solution. `RtkFloatSolution` has `residuals`,
  `MovingBaselineEpochSolution` its whole `solution`, and `RtkArcIntegerSearch` the float
  ambiguities, their covariance and the search over a part of them.
- The functions that build or solve a baseline from RINEX files and the tightly coupled
  updates of `InertialFilter` take every ephemeris source. An exception of an
  `EphemerisFunctionSource` leaves the filter as it was.
- The steps of the inertial filter as calls of their own: `linearize_error_state`,
  `error_state_transition_matrix`, `error_state_process_noise`,
  `predict_error_state_covariance`, `ekf_correct` and `ukf_correct` with stated rows,
  `joseph_covariance_update` and `apply_error_state`, and `fusion_covariance_is_psd` and
  `reproject_covariance_psd` for a covariance of any size. `InsFilterState` gives its
  `accel_scale_factor` and `gyro_scale_factor`.
- `RinexNavFile`, a navigation file as one object with its `RinexNavHeader`, its blocks as
  `RinexNavEntry` and every line of its text. `encode` gives the text back as it was, and
  `replace` makes a file with another header or other blocks. Frames of system time offsets,
  Earth orientation and ionosphere coefficients (`RinexNavIonosphereFrame`) can be built and
  written, also for a system without a satellite, and `ObsLeapSeconds` can be built. The
  constructor and `replace` refuse an entry that states a value the version of the file has
  no place for, and name the field.
- `BroadcastRecord.without`, `GlonassRecord.without` and `SbasRecord.without`, a copy of a
  record without the named fields, `cnav.flags` among them, to write it in a version that
  has no place for them.
- The ionosphere frames of the NavIC L1 message: the Klobuchar set with its `KlobucharArea`
  in a `RinexNavIonosphereFrame`, and the NeQuick-N frame as `NavicNequick`. A solve takes
  the Klobuchar set for NavIC satellites inside its area. `BroadcastIonosphere.navic_l1`
  states one as a `NavicL1Klobuchar`.
- `BroadcastEphemeris.header`, and `iono_corrections_at` for the coefficients in effect at a
  time. `IonoCorrections` has `galileo`, `galileo_disturbance_flags`, `qzss`, `navic` and
  `beidou_bdgim` beside the GPS and BeiDou sets.
- `BroadcastEphemeris.select_record_at` and `select_by_issue_at`, the record for a time or
  with a stated issue, `state_by_iode_at` for the state of a GPS satellite from it, and
  `retain`, which keeps the records a function of the caller accepts.
- `to_broadcast_record` of the GPS, QZSS, NavIC, Galileo and BeiDou ephemerides of RTCM.
- `is_beidou_geo`, whether a BeiDou satellite is geostationary.
- `compare_position_series`, the differences between any ephemeris source and a series of
  `ReferenceState`, and `check_sample_continuity`, the check of `Sp3.check_continuity` for
  samples that are not in a product.
- `PreciseInterpolantArtifact.product_epochs`, `product_records` and `is_memory_mapped`.
- `receiver_clock_phase_deviations`, the receiver clock offsets of an observation file as
  phases for `AllanSeries.phase_seconds_with_gaps`.
- `BiasSet.header`, a `BiasSetHeader` with the first line, the rows and the CODE DCB options
  of a bias product, and `set_sinex_header` and `set_dcb_meta`, with which a set of one
  format is written in the other. `source_lines`, `skipped_lines` and `line_counts` account
  for every line. `CodeDcbOptions` gives its values.
- `BiasSet.receiver_code_osb_seconds` and `receiver_code_dsb_seconds`, the biases of a
  receiver for a system or with a satellite, and `ionosphere_free_coefficients`.
- `sbas_udre_variance_m2`, `sbas_give_variance_m2`, `sbas_sigma_flt_m`,
  `sbas_sigma_tropo_m` and `sbas_sigma_air_multipath_m`, the parts of the SBAS error budget,
  and `SbasFastCorrection.udre_variance_m2`.
- `SbasCorrectionStore(allow_partial=True)` corrects satellites that have only a part of
  their corrections, and `max_staleness_s` states the longest age of every correction.
  `has_usable_iono_grid` says whether a solve can use the grid of a GEO.
- `SsrCorrectionStore.query_code_bias` and `query_phase_bias` give a bias at a time with an
  `SsrBiasStatus` and the reason for it. The `PhaseContinuityToken` of a phase bias says
  whether a later one continues its arc.
- `SsrSignal` and `SsrRawSignal`, the physical signal of a bias and its index in an RTCM, IGS
  or Galileo HAS message. `code_bias` and `phase_bias` take them too.
- `SsrCorrectionStore.vtec`, `ingest_vtec` and `evaluate_vtec`, the ionosphere model of a
  store with a check of its age, and the options `max_staleness_s` and
  `max_vtec_staleness_s`.
- `CrinexStream`, a Compact RINEX file as `CrinexEpoch` and `CrinexEvent` records, read and
  written.
- `RinexObs.edit_header`, a copy with other station records and the list of changes as
  `ObsHeaderEdit`.
- `detect_clock_jumps`, and `clock_jump_threshold_s` of `observation_qc`.
  `multipath_combination` and `multipath_arc_rms_m` for observations of the caller.
- `TecGrid`, a regular grid of vertical electron content: `vertical_tec` at a point, and
  `slant_tec_xyz` and `slant_delay_xyz` between two ECEF positions.
- `Sgp4Satellite`, a satellite for SGP4 made from an `ElementSet`. `Tle` and `OmmSatellite`
  are such satellites, so that one read from an OMM has look angles, passes, visibility and
  ground tracks too. Every function and class that takes a satellite for SGP4 takes these
  three and an `ElementSet`: the batches, `Constellation`, `visible_from_satellites`,
  `coverage_look_angles`, the pass searches, the close approaches and the reduced orbits.
- `propagate_minutes` and `propagate_jd` of the satellites, for minutes since the epoch of
  the elements and for split Julian dates, each also with a `DecayLatch`.
  `max_resonance_steps` limits the work for an orbit with a period of 12 or 24 hours.
- `Constellation` has `ids`, `propagate_minutes`, and with one outcome for each satellite
  `propagate_detailed`, `propagate_minutes_detailed` and `visible_detailed`.
  `visible_from_satellites_detailed` is the function for a list.
- `validity`, the rule for epochs outside the UT1 table, of `look_angles`,
  `look_angles_batch`, `ground_tracks_batch`, `coverage_look_angles`,
  `visible_from_satellites` and the look angles, ground tracks and `visible` of
  `Constellation`, with `ut1_degraded` on their results, and
  `Sgp4Satellite.ground_track_with_validity`.
- `CoverageGrid.station_coverage`, `visible_outcomes` and `try_max_elevation`.
- `screen_state_vector_catalog` and `screen_catalog_pairs`, the close pairs of a catalog of
  states at one epoch, with the collision probability of each pair.
- `tca_collision_probability_with_propagated_covariance` for one candidate,
  `TcaCatalogEntry.from_satellite`, and `parallel` of the three screenings of one primary.
- `reduced_orbit_fit_source`, `reduced_orbit_drift_source` and the same two for piecewise
  orbits sample an SP3 product or a satellite. `reduced_orbit_sample_source` gives the
  positions, with the reason for each step without one.
- `validity`, the rule for instants outside the UT1 table, for the reduced orbits:
  `reduced_orbit_fit_with_validity`, `reduced_orbit_fit_source_with_validity`,
  `reduced_orbit_drift_source_with_validity`, the same three for piecewise orbits, and
  `position_with_validity`, `position_velocity_with_validity` and `drift_with_validity` of
  `ReducedOrbit` and `PiecewiseOrbit`. They return the reason beside the result.
- The scenario functions with a declared source take every ephemeris source.
- `max_epochs` of the scenario functions and of `broadcast_comparison_window`, `max_samples`
  of `visibility_series`, `passes`, `gnss_dop_series_uniform` and `replica`, and `max_rows` of
  `ephemeris_sample`, the size above which a call is refused. The limits were fixed.
- `encode_tle`, `tle_line_checksum`, `encode_tle_catalog_number` and
  `decode_tle_catalog_number`. `ElementSet` can be made from its values.
- `ClockInstant` converts to and from calendar fields (the new `CalendarDateTime`), the day
  of the year, a `GnssWeekTow`, a `JulianDate`, seconds since J2000, and unix seconds,
  microseconds and nanoseconds, in its own scale or in UTC. A count of whole units refuses
  an instant between two of them unless `rounding` states a `TimeRounding`, and
  `leap_second` states the `LeapSecondHandling` of an instant inside a leap second.
- `JulianDate.from_j2000_seconds`, `j2000_seconds`, `add_seconds`, `seconds_since` and
  `to_civil`, and `civil_from_j2000_seconds`, `julian_day_number` and
  `civil_from_julian_day_number`.
- `tt_to_tcg_jd`, `tcg_to_tt_jd`, `tdb_to_tcb_jd` and `tcb_to_tdb_jd`, and
  `label_states_time`, whether an epoch label and a count of seconds state one instant.
- `check_ut1_coverage` and `Ut1Coverage.covers_jd_tt` check a date against the UT1 table.
  `TimeTables.embedded` gives the built-in tables, and `TimeTables.ut1_coverage` and
  `leap_second_table` the days that tables cover.
- `gcrs_to_teme`, and `gcrs_to_itrs_matrix`, `itrs_to_gcrs_matrix`,
  `mean_of_date_to_itrs_matrix` and `gcrs_to_true_of_date_matrix` for one epoch.
- `gcrs_to_topocentric` and `itrs_to_topocentric`, the direction and distance from a station
  to a position.
- `polar_motion` and `tables` of `gcrs_to_itrs`, `itrs_to_gcrs` and `sun_moon_ecef`, and
  `tables` of `teme_to_gcrs` and `sun_moon_eci`.
- `validity`, the rule for instants outside the UT1 table, of `sun_az_el`, `moon_az_el`,
  `moon_illumination`, `observe_body`, `observe_spk_body` and `sun_moon_ecef`, whose results
  say in `ut1_degraded` whether it applied. `gcrs_to_itrs_with_validity`,
  `itrs_to_gcrs_with_validity`, `moon_elevation_deg_with_validity`,
  `find_moon_elevation_crossings_with_validity`, `find_moon_transits_with_validity` and
  `meridian_transits_with_validity` return it beside the result. `with_ut1_validity` applies
  the rule to a function of the caller.
- `sun_elevation_deg` and `find_sun_elevation_crossings`, sunrise and sunset, both also
  `_with_validity`.
- `moon_phase_deg`, the phase angle of the Moon at a UTC instant.
- `observe_body_at_time_scales`, `observe_body` at an `Instant` or `ResolvedTimeScales`. The
  mean-of-date functions and `sun_moon_gcrs_at` take both too.
- `EarthOrientation.from_time_scales`, with `time_scales`, `polar_motion` and the rotation of
  positions and states in kilometres.
- `TdbEarthOrientationProvider`, one polar motion for all epochs, and
  `EarthOrientationFunctionProvider`, a function of the caller. A `PropagationContext` and
  the fits to SP3 products take every provider. `OrbitAttitudeTrajectory` and the
  `propagation_context` of a fit refuse one with a function.
- `PolarMotion.from_arcseconds`.
- `status_with_model`, the eclipse status with a stated Earth figure and without the Moon.
- `spk_segment_state`, the state of one segment of an SPK kernel by itself.
- `sidereon.acquisition`, the decisions of a product download for callers with an HTTP client
  of their own. `request_target` and `redirect_target` check an address and say in a
  `CredentialScope` which credentials a request may carry. `failure_from_status`,
  `failure_outcome` and `is_retryable_status` say what a failure means.
  `candidate_walk_step`, `catalog_source_continues` and `deciding_catalog_attempt` give the
  next source or candidate, and `CommonIssuePlan` the newest issue that several centers have.
- `data.ultra_issue_candidates`, `data.ultra_sp3_candidates` and `data.gim_date_candidates`,
  the issues, files and dates to try for a product, newest first, and
  `data.station_observations`, the file name and address of the observations of a station.
- `exact_cache.build_commit_record`, `verify_commit_record` and `identity_sha256`, the record
  that ties stored bytes to a product, for a store of the caller.
- `EventFinder` finds the times at which a function of the caller passes a threshold, has a
  maximum or minimum, or changes between true and false. `bisect_crossing`,
  `bisect_crossing_by_iterations` and `sign_change_bracketed` refine a single zero.
- `ZonalGravity`, `ThirdBodyGravity`, `SchwarzschildRelativity`, `SolidEarthTideGravity` and
  `SolidEarthPoleTideGravity`, single forces with stated constants, degrees and bodies, for
  the `with_` methods of `ForceModelComponents`, for a `CompositeForceModel` and as
  additional forces. The two tides also give their corrections of the gravity coefficients.
- `state_derivative`, the derivative of a whole state under a force, and
  `difference_quotient_partials`, the derivatives of an acceleration of a force or of a
  function of the caller. Both take a `ForceModelKind` too.
- `context` of `propagate_state`, the orientation of the Earth and the ephemeris of the Sun
  and the Moon. With it, `propagate_state` takes spherical harmonics with an order above 0
  and the tides of the Earth, for which only `StatePropagator` had a context.
- `EarthRadiationPressure.albedo_emissivity`, the values at a latitude.
- `propagate_covariance6_with_stm`, a covariance carried by a given transition matrix.
- `nrlmsise00`, the atmosphere model with its composition, its exospheric temperature and its
  switches, as an `AtmosphereComposition`, and `local_solar_time`.
- `SpaceWeatherTable.days`, `monthly` and `day`, the rows of a table as `SpaceWeatherDay`.
- `SignalModulation.cboc_6_1_1_over_11`, the modulation of Galileo E1, and `weighted`, a sum
  of `WeightedComponent` spectra.
- `Geofence.distance_to_boundary_planar_fast`, the fast distance for a small fence.
- `galileo_effective_ionisation_level`, the Az that the Galileo coefficients give.
- `NmeaGga` can be built, and `write_gga_fields` writes it: with a geoid separation, an age
  and station of the corrections, and a stated number of decimals of the minutes.
- `start_date` of `NmeaAccumulator`, the date before the first sentence with one.

### Changed

- Use the published engine crates `sidereon` 4.16.0 and `sidereon-core` 4.16.0.
- The first argument of `solve_spp`, `solve_spp_exact`, `solve_spp_batch`,
  `solve_spp_batch_exact`, `solve_spp_with_doppler_velocity`, `solve_velocity`, `qc_fde`,
  `solve_spp_robust_fde`, `spp_robust_fde_driver`, `dgnss_solve`,
  `dgnss_pseudorange_corrections`, `solve_static_reference_station_rinex`,
  `ppp_extrapolated_sats`, `solve_float_epoch`, `solve_ppp_float`, `solve_ppp_fixed` and the
  `solve_ppp_auto_init` functions is called `source`, not `sp3`, and so is that of `visible`,
  `visibility_series`, `passes`, `gnss_dop_series`, `gnss_dop_at_epoch`,
  `gnss_dop_series_uniform`, `observe` and `observe_batch`. Calls that state it by
  position stay as they are; write `source=` for `sp3=`.
- The first argument of `build_rinex_rtk_arc`, `build_dual_frequency_rinex_rtk_arc`,
  `solve_static_rinex_rtk_baseline` and `solve_wide_lane_fixed_rinex_rtk_baseline` is
  called `source`, not `ephemeris`; write `source=` for `ephemeris=`. They and the tightly
  coupled updates of `InertialFilter` raise `TypeError` for an object that is no ephemeris
  source, as before.
- `solve_spp_from_rinex_obs`, `spp_inputs_from_rinex_obs`, `spp_inputs_from_rtcm_msm` and
  `rinex_spp_receive_time_scale` raise `TypeError`, not `ValueError`, for an object that is
  no ephemeris source, and so does `ephemeris_sample`. Catch `TypeError` for it.
- `SppConfig` with `pseudorange_code=PseudorangeCode.IONOSPHERE_FREE` raises `ValueError`
  for `SppCorrections(ionosphere=True)` too, as it does when that switch is left out. It
  subtracted the Klobuchar delay from a combination that has none left. State
  `SppCorrections(ionosphere=False)`.
- Eight zeros in `SppKlobucharCoeffs`, and a GPS set that is left out, state no set: a
  solve takes the GPS coefficients of the navigation product at reception. Without any
  there it raises `SolveError`, unless every observed system has its own set, and an epoch
  of `solve_spp_from_rinex_obs` has the reason in `error`. A solve over an SP3 product
  alone is such a case. It took RTKLIB's coefficients of 2004-01-01 in both cases, also
  from a navigation product with a set, which moves a position by day by about 6 m. To get
  the old result, state `klobuchar=SppKlobucharCoeffs.GPS_2004_01_01`; for observation
  files, solve over `IonosphereSetSource(source,
  BroadcastIonosphere(gps=SppKlobucharCoeffs.GPS_2004_01_01))`.
- Eight zeros as `beidou_klobuchar` state no set either, and the solve takes that of the
  navigation product. They stood for the coefficients of 2004-01-01. State
  `SppKlobucharCoeffs.GPS_2004_01_01` for these; they go into the BeiDou model, see below.
- Galileo satellites are corrected with NeQuick-G where the navigation product has Galileo
  coefficients, in solves of an `SppConfig` and of files. They took the GPS Klobuchar delay
  unless NeQuick-G was stated. Positions of a station with GPS and Galileo move by 0.47 m
  on average at night. An epoch with 7 Galileo satellites takes about 4 ms instead of
  0.1 ms. To get the old result, state `GalileoIonosphereModel.GPS_KLOBUCHAR` as
  `galileo_nequick` of `SppConfig` or `galileo_ionosphere` of `RinexSppOptions`.
- The BeiDou coefficients give the delay on B1I, from which every solve except
  `solve_rtklib` scales it. It was scaled from L1, 1.8 % too large. No option gives the old
  result.
- The precise solve of `solve_with_fallback` takes the ionosphere coefficients of the
  broadcast product where the config states none, as the broadcast solve does. It took
  RTKLIB's coefficients of 2004-01-01. To get the old result, state
  `klobuchar=SppKlobucharCoeffs.GPS_2004_01_01`.
- `solve_rtklib` takes a `beidou_klobuchar`, `galileo_nequick` and `glonass_channels` that
  equal what the navigation product states, and `sbas_iono` with the ionosphere correction
  off. It raised `ValueError` for each of them. Others, and a stated `met` or `robust`,
  raise `RtklibSppError`, no longer `ValueError`; `troposphere_model`, `qzss_clock` and
  `with_geodetic` raise `ValueError` as before. Leave them out; `solve_spp` applies them.
- `SignalPolicy(entries)` and `with_override` replace the codes of the systems they name and
  keep the default codes of the others, which had no pseudoranges before. To use one
  system only, state its `satellites` in `RinexSppOptions`. An empty list of codes, a code
  that is no pseudorange code of the system, and a system or code that is there twice raise
  `ValueError`.
- `RaimWeights.by_satellite`, or a dict as `weights`, has to hold a weight for every used
  satellite; the test raises `QualityError` otherwise. A satellite without one had the
  weight 1. State 1 for it to get the old result, or use `RaimWeights.unit()`.
- A limit that is stated on its own and in `validation` raises `ValueError` when the two
  differ. The one stated on its own was used; state only that one to get the old result.
- `solve_static` starts at the `initial_guess` of the config of the first epoch when
  `StaticSolveOptions` states no `initial_position_m`; it started at the center of the
  Earth. `StaticSolveOptions.initial_position_m` is `None` then. State
  `initial_position_m=[0.0, 0.0, 0.0]` for the old start.
- `ionosphere_delay_nequick` and `ionosphere_delay_klobuchar` convert the time from the
  stated `time_scale` to that of the model, Galileo time for NeQuick and GPS time for
  Klobuchar. They read the time of day as stated. The delay of a UTC time changes by at
  most about 0.06 % with NeQuick and by up to about 2 cm with Klobuchar. State the scale
  the time is in and do not convert it first. `TimeScale.GST` and `TimeScale.GPST` with
  the same numbers give the result of before.
- An empty `base_satellite_positions_m` or `rover_satellite_positions_m` of `RtkArcEpoch`
  and `RtkDualFrequencyArcEpoch` raises `ValueError`. The shared positions were used, as
  when they are left out. Leave them out.
- Every solve but `solve_rtklib` puts the BeiDou coefficients into the model of the BeiDou
  interface document BDS-SIS-ICD-B1I-3.0, 5.2.4.7. It put them into the GPS form of the
  Klobuchar model. Positions from BeiDou alone move by 0.6 m in Prague, 1 m in Beijing and
  2 m in Singapore by day, on average. No option gives the old form. To correct BeiDou with
  the GPS set, solve over an `IonosphereSetSource` whose `BroadcastIonosphere` states `gps`
  and no `beidou`; a GPS set stated as `beidou_klobuchar` goes into the BeiDou model.
- `seasons`, `moon_phases`, `planetary_events`, `lunar_solar_eclipses`, `meridian_transits`
  and the `_jd` forms find each time to 1 s unless `time_tolerance_seconds` is stated; it
  was 60 s, and 30 s for `meridian_transits`. In 2026 the old tolerance moved a season by up
  to 19.4 s and a phase of the Moon by up to 19.9 s. `meridian_transits` searches in steps
  of 1800 s, no longer 3600 s. State the old values to get the old results.
- `PppMeasurementWeights` takes keywords that say what a number is: `code_sigma_m` and
  `phase_sigma_m` for standard deviations in metres, or `code_weight` and `phase_weight` for
  their inverses. They replace `code` and `phase`, which were the inverses; the attributes
  are `code_weight` and `phase_weight`. Write `PppMeasurementWeights(code_weight=1.0,
  phase_weight=100.0)` for `PppMeasurementWeights(1.0, 100.0)`.
- `GroundStation` requires `altitude_m`. It was 0 when it was left out; state 0.0 to get
  the old result.
- `Tle.propagate_with_decay_latch` gives one result per epoch, as a `DecayLatchPropagation`:
  a failed epoch has NaN states and a text in `errors`, and the others keep their states. It
  raised `SolveError` at the first failure and gave none. Look at `errors` where the
  exception was caught.
- `Sp3OutlierRejectOptions` with one tolerance stated and the other left out raises
  `ValueError`. State both, or none for 0.5 m and 5e-9 s.
- `fetch_merged_sp3` raises `ValueError` for every option that no merge takes before the
  first download. It raised the same error after the downloads.
- A navigation file with a malformed `LEAP SECONDS` row is loaded. The row is in
  `BroadcastEphemeris.departures()` and `leap_seconds` is `None`. `load_rinex_nav` and
  `parse_rinex_nav` raised `RinexNavParseError`. To refuse such a file, look for the row in
  `departures()`.
- `find_tca_candidates`, `find_tca_conjunctions`, `screen_tca_candidates`,
  `screen_tca_conjunctions` and the two functions `_with_propagated_covariance` take
  satellites. They took the two lines of each. Write `Tle(line1, line2)` for the primary,
  for the secondary and for each member of `secondaries`; with propagated covariances a
  member is `(satellite, covariance0)`. A pair of lines that cannot be read raises
  `TleParseError` from `Tle`; it raised `SolveError`.
- The first parameter of `propagate_batch`, `look_angles_batch`, `ground_tracks_batch`,
  `look_angles_batch_at_instants`, its `_with_validity` form and `coverage_look_angles` is
  `satellites`, and that of `look_angle_arc_at_instants` and its `_with_validity` form is
  `satellite`. They were `tles` and `tle`: change the keyword where it is written.
- `opsmode` and `policy` of the batches are `None` unless stated, with the same results as
  before for pairs of lines. Stated beside a satellite that has its own mode, or `policy`
  beside anything but pairs of lines, they raise `ValueError`.
- `CoverageGrid.max_elevation` is deprecated and gives a `DeprecationWarning`. It leaves out
  the satellites without a look angle. Call `try_max_elevation`, which raises an error for
  them, or `station_coverage`, which lists them.
- `reduced_orbit_fit_sp3_source` and `reduced_orbit_drift_sp3_source` are deprecated and
  give a `DeprecationWarning`. Call `reduced_orbit_fit_source` and
  `reduced_orbit_drift_source` with the satellite as the keyword `satellite`.
- `Constellation.visible`, `visible_from_satellites`, `try_visible_mask`,
  `try_access_counts` and the deprecated `visible_mask` and `access_counts` raise
  `SolveError` for the first satellite that fails. They left it out, as if it were below
  the mask. `Constellation.look_angle_arcs`, `look_angle_arcs_at_instants` and
  `ground_tracks` raise it with the `satellite_index` in `detail`; they gave an empty arc or
  track. The `_detailed` forms of all but the grid keep the other satellites, and
  `CoverageGrid.visible_outcomes` and `station_coverage` do so for the grid.
- `reduced_orbit_fit_sp3_source` and `reduced_orbit_drift_sp3_source` raise `SolveError` when
  a step of the window has no position. They used the other steps. Choose a window that the
  product covers.
- `dgnss_apply_corrections` and `dgnss_solve` match the corrections by satellite, not by
  the text of its name: a rover row `G5` takes the correction of `G05`. It was dropped;
  leave the row out to get the old result.
- `PppEpoch` and `PppCorrectionEpoch`: the solves and `ppp_corrections` refuse an epoch
  whose civil time, split Julian date and `t_rx_j2000_s` are not one instant. They read one
  or the other for each correction. State the same instant three times.
- QZSS satellites take the QZSS coefficients of a RINEX 4 navigation file inside the area
  they are for, and NavIC satellites the NavIC coefficients. Both took the GPS set. At noon
  in Tokyo the delays of QZSS satellites change by 1.2 m to 1.7 m. To correct them with the
  GPS set, solve over an `IonosphereSetSource` whose `BroadcastIonosphere` states no set for
  QZSS and NavIC.
- Options without an effect raise an error where they differ from the default. They were
  ignored. Leave them out: `limit`, `earth` and `shadow_passes` of `gnss_turn_seasons`;
  `limit`, `scan_step_s`, `time_tolerance_s` and `shadow_passes` of `season_geometry`;
  `satellites` of `clock_series_jumps` and `post_event_broadcast_seed`; `sisre_weights` of
  `prediction_continuity`; `velocity_half_step_s` of `score_orbit_with_hermite_reference`;
  and the options for observation files in `repair_rinex_nav`.
- `repair_rinex_obs` with `sort_records=False` keeps the order of the epochs. It sorted
  them, as `sort_records=True` does.
- `repair_rinex_obs` puts the epochs in order and joins duplicates in files with event or
  cycle slip records too, among the epochs between two such records, which keep their
  place. It left such a file as it was. `sort_records=False` keeps the order; duplicates
  between two events are joined then as well. To keep them, use the product as parsed.
- `reduced_orbit_drift_sp3_source` raises `ValueError` for an orbit in another time scale
  than the product. It read the epochs of the orbit in the scale of the product, which moves
  the orbit by the difference of the scales. Fit the orbit to samples with times in the scale
  of the product.
- `encode_rinex_nav` raises `RinexNavWriteError` for a record with a value that the file has
  no place for, or would state differently, and names the field. It left the value out or
  changed it. Leave the field out with `BroadcastRecord.without` to write the others.
- `BroadcastEphemeris` reads the message frame time of an SBAS record in a RINEX 2.10 file
  as a second of the day, as that version defines it, when it orders the records. It took
  it for a second of the week, so another record could be chosen around midnight. The
  records give the stated number. `solve_rtklib` and
  `BroadcastSelectionPolicy.RTKLIB_NEAREST_REFERENCE` keep the order of before.
- `sbas_protection_levels` takes an Earth radius of 6378.1363 km for the slant of the
  ionosphere error, as the corrections of an `SbasIonoGrid` do. It took 6371 km. The slant
  factor changes from 3.03918 to 3.04064 at an elevation of 5 degrees. No option gives the
  old result.
- `solve_spp_from_rinex_obs`, `spp_inputs_from_rinex_obs`, `spp_inputs_from_rtcm_msm` and
  `solve_static` over an `SbasCorrectedEphemeris` correct the ionosphere with the grid of
  the GEO, where the store holds a usable one at the receive time and the caller states no
  coefficients. They took the coefficients of the navigation product. Satellites outside the
  grid are left out. To keep the broadcast models, state them: a `GalileoIonosphereModel`
  other than `BROADCAST` in `RinexSppOptions`, the coefficients in `SppConfig`, or an
  `IonosphereSetSource`.
- An ambiguity that is named twice in an epoch, a state or `ambiguity_ids` of an RTK solve
  raises an error with its name. One of the two was taken for both.
- A satellite that is named twice raises an error where each one counts once. Give one row
  for each.
  - An epoch of a precise point solve, unless the two rows are two signals: an
    `ambiguity_id` for each, and different `signals` or carrier frequencies. The solution
    weighted the satellite twice. The same holds for an `ambiguity_id`.
  - An epoch of `solve_rtk_arc`, `solve_static_rtk_arc`, `fix_wide_lane_rtk_arc` and
    `prepare_ionosphere_free_rtk_arc`, at the base or at the rover. The arc solves took the
    last observation.
  - The rows of `solve_velocity_least_squares`, `qc_raim_fde_design` and
    `reliability_design`, and the geometry of `reliability_araim` and
    `sbas_protection_levels`, whose protection levels came out too small.
  - `satellites` of `gnss_dop_at_epoch`, `gnss_dop_series` and `gnss_dop_series_uniform`.
    It counted twice in the dilution of precision.
- `gnss_dop_series` raises `ValueError` for a receiver at the center of the Earth. It
  returned a series without samples.
- `InertialFilter.restore_snapshot` and `restore_encoded_state` leave the filter as it was
  when they refuse a checkpoint. One with a refused clock or covariance of the tightly
  coupled part had already replaced the navigation state.
- The error of `ephemeris_sample` for a grid above the limit names `max_rows` as the
  `field` of its `detail`. It named `step_s`.
- `encode_rinex_nav_modern` and `ModernBroadcastRecord.to_rinex` raise an error for a record
  whose `toc` or `toe` contradicts its clock epoch and its time of week. They wrote the clock
  epoch and the time of week. State the same instants.
- `parse_rinex_iono_corrections`, `parse_rinex_nav_frames` and `load_rinex_nav` read RINEX 4
  frames of time offsets, Earth orientation and ionosphere coefficients that name a system
  without a satellite. They were listed as malformed blocks. `satellite_id` of such a
  `SystemTimeOffset` or `RinexNavEarthOrientation` is `None`, and the new `system` names the
  system.
- `SyntheticObservationSet.to_rinex_string` writes the position, the epochs and the interval
  in the digits of their fields, and leaves out `INTERVAL` for a cadence that the record
  cannot state. The arrays of the set are not rounded.
- `ratio_threshold` of the integer searches and of the fixed PPP and RTK solves is 0,
  which turns the test off, or at least 1. Values between them accepted every result, as 0
  does, and raise an error. RTK refused 0 and takes it now.
- A `broadcast_context` beside a `BroadcastEphemeris` as the source raises `ValueError`. It
  was ignored. Leave it out.
- No download attempt starts once `total_timeout_s` is over, nor when the wait before it
  would last to its end: the download fails as a timeout without that wait. One more
  attempt was started and cut off. State a larger `total_timeout_s` for more attempts.
- `ReceiverAntennaCalibration` without `noazi_pcv_m` and `azi_pcv_m`, or with both empty,
  raises `ValueError`. It was accepted, and every solve with it raised `SolveError`. For an
  antenna with an offset only, state `noazi_pcv_m=[(0.0, 0.0), (90.0, 0.0)]`.
- The hash of a `GnssSystem`, an `AppliedIonosphere` and the other enum members that had one
  is that of the integer they equal, so that a dict finds a member by its integer. The two
  hashes differed. A stored hash of a member has to be made again.
- `gcrs_to_itrs`, `itrs_to_gcrs`, `sun_moon_ecef`, `sun_az_el`, `moon_az_el`,
  `moon_illumination`, `moon_elevation_deg`, `observe_body`, `observe_spk_body` and
  `meridian_transits` raise `Ut1OutsideCoverageError` for an instant outside the UT1 table,
  as the other searches do. They raised a plain `ValueError`, which the new error is too.
  State `validity=ValidityMode.PERMISSIVE`, or take the `_with_validity` function, for a
  result with the long-term UT1.
- `NmeaAccumulator(max_sentences_per_epoch=...)` below 16 raises `ValueError`. It took 16
  instead without a word. State 16 for the old result.

## [4.15.0] - 2026-12-28

### Added

- `interface/coverage.tsv` in the repository lists the features of the engine and says for
  each one whether this package offers it, under which names, and what is missing. It
  replaces `COVERAGE.md`.

### Changed

- Use the published engine crates `sidereon` 4.15.0 and `sidereon-core` 4.15.0.
- `SppCorrections`: a switch that is left out is on, the default of the engine, in every
  call that takes it. `SppConfig` without `corrections` applies both corrections; before,
  it applied none, so the same call gives another position. In an example with six GPS
  satellites it moves by 10.4 m. Before, stating one switch turned the other one off, so
  `SppCorrections(ionosphere=True)` solved without the troposphere correction and
  `SppCorrections()` without both. Only `RinexSppOptions`
  without `corrections` applied both, and still does. State `False` for each correction that
  is not wanted: `SppCorrections(ionosphere=False, troposphere=False)` gives the result of
  before for a config without `corrections`. Coefficients and models of a correction no
  longer need its switch.
- `SppConfig` with `pseudorange_code=PseudorangeCode.IONOSPHERE_FREE` raises `ValueError`
  until `corrections` states the ionosphere switch. Without `corrections` it subtracted
  the Klobuchar delay from a combination that has none left. State
  `SppCorrections(ionosphere=False)`.
- `solve_rtklib` raises `ValueError` for a stated `met`, `robust`, `troposphere_model`,
  `galileo_nequick`, `beidou_klobuchar`, `sbas_iono`, `qzss_clock`, `glonass_channels` or
  `with_geodetic` of its config. It does not read them and ignored them before. Leave them
  out; `solve_spp` applies them.
- `ionosphere_delay_nequick` and `ionosphere_delay_klobuchar` require the keyword
  `time_scale`, the scale of the civil time. Before, they took the time as UTC without a
  word. The models read the time of day as stated, without a conversion, so a time in the
  scale of the model is right: `TimeScale.GST` for NeQuick and `TimeScale.GPST` for
  Klobuchar. `TimeScale.UTC` with the same numbers gives the result of before. A civil
  time that is not valid raises `TimeConversionError`, a `ValueError` as before.
- `Sp3MergeOptions` raises `ValueError` when it is made for a target epoch interval,
  tolerance or continuity option that no merge takes, such as an interval of 0, -1 or NaN.
  Before, `merge_sp3` refused them, and `fetch_merged_sp3` only after the downloads.
- `merge_sp3` and `fetch_merged_sp3` raise `ValueError` for `outlier_reject` with
  `combine` of `MEAN` or `MEDIAN`, where it had no effect. Leave it out, or combine by
  `PRECEDENCE`; the mean and the median leave out outliers by `position_tolerance_m` and
  `clock_tolerance_s`. Reports of merges made before with both are still verified.
- The pass searches raise `SolveError` for elements that SGP4 refuses and when SGP4 gives
  no state in the window, as after a decay: `find_exact_passes`, its batch and
  `_with_validity` forms, `Tle.find_passes` and the pass methods of `Tle` and
  `Constellation`. They returned no passes. `detail` names the refused field, `elements`
  with the SGP4 error as the reason and its number as `sgp4_code`, and in a batch the
  `satellite_index`. `Constellation.passes` left out a satellite whose search failed for any
  reason and raises now as well. To keep the other satellites, call
  `Constellation.passes_detailed` or `Constellation.exact_passes_detailed`, which give each
  satellite its own error.
- `screen_tca_candidates`, `screen_tca_conjunctions` and
  `screen_tca_conjunctions_with_propagated_covariance` name the secondary that fails, in
  the message of the `SolveError` and as `detail["secondary_index"]`. They said only that a
  secondary failed. `screen_tca_catalog_serial` and `screen_tca_catalog_parallel` keep the
  other satellites and list the errors.
- A window that ends before it starts raises an error in every search and sampled series.
  `find_exact_passes`, its batch and `_with_validity` forms, `Constellation.exact_passes`,
  `Constellation.exact_passes_detailed`, `find_moon_elevation_crossings`,
  `find_moon_transits`, `lunar_solar_eclipses`, `gnss_dop_series_uniform`,
  `visibility_series`, `passes` and `ephemeris_sample` returned an empty result.
  `constellation_seasons_serial` and `constellation_seasons_parallel` returned a
  `SeasonError` for each satellite, and an empty list without satellites; they raise
  `SeasonError` for the whole call. Swap the ends if the order was not meant.
- A window with equal ends is one instant: a search finds no event, a sampled series has
  one sample. `eclipse_seasons` and `passes` give the season and the passes under way at
  that instant. `Tle.find_passes`, `Constellation.passes`, `Constellation.passes_detailed` and
  `eclipse_seasons` refused it. `lunar_solar_eclipses` and `lunar_solar_eclipses_jd` could
  return an eclipse whose maximum is at that instant, and now return none.
- A list that is stated and empty raises `ValueError` where leaving it out means all or
  the default, so that a list that comes out empty does not look like a search without a
  result. Leave it out, or state `None`.
  - `systems` of `visible`, `visibility_series` and `passes`: the result was empty or
    counted no satellite.
  - `satellites` of `RinexSppOptions`: no epoch was assembled or solved.
  - `ObservationFilter([])` and `SignalPolicy([])`: the functions that take them returned
    no row. The list of codes of one system may still be empty.
  - `SatelliteSelection.satellites([])`: the report of the event searches was empty.
  - `systems` of `RelposOptions`: no satellite was used.
  - `weights` of `StaticEpoch`: `solve_static` refused them.
- With the ionosphere corrected and no `beidou_klobuchar` stated, a solve over broadcast
  ephemerides takes the BeiDou coefficients of the navigation product for BeiDou
  satellites. It took the GPS coefficients, as it still does when the product has none. To
  get the old result, state the GPS coefficients as `beidou_klobuchar`.
- A Klobuchar set of eight zeros in a navigation file, in the header or in a RINEX 4
  `> ION` frame, counts as not transmitted. The latest earlier frame with coefficients
  gives the set, then the header, and otherwise it is `None`. Before,
  `BroadcastEphemeris.iono_corrections`, `parse_rinex_iono_corrections` and
  `RinexNavRepair.iono_corrections` gave the zeros, and `spp_inputs_from_rinex_obs`,
  `spp_inputs_from_rtcm_msm` and the solves of RINEX observations passed them on. A solve
  takes built-in coefficients of 2004 for a set of zeros; it takes the GPS coefficients
  for BeiDou now. With such a file, a position of a station in Denmark from GPS and BeiDou
  moves by 0.56 m. To get the old result, state the zeros: `SppConfig(...,
  beidou_klobuchar=SppKlobucharCoeffs())`.
- `dgnss_solve` raises `ValueError` for a config whose observations differ from
  `rover_observations`. It ignored them. Pass an empty list or the same observations.
- `solve_float_epoch`, `fde_float_epoch` and `solve_float_epoch_with_raim` raise
  `ValueError` for `residual_screen=True` and for an `ambiguity_tolerance_m` other than the
  default. A solve of one epoch does not read them and ignored them. Leave them out.
- `solve_static` takes a `with_geodetic` that the configs of its epochs state, and raises
  `ValueError` when they state different ones or when the options state another one. It
  ignored the value of the configs.

### Fixed

- `downgrade_to_rinex2`, `data.AbsentCenter`, `data.Contributor` and
  `data.predicted_day_offset` are in `__all__` of their modules, so that an import with
  `*` takes them.

## [4.14.0] - 2026-12-27

### Added

- `total_timeout_s` of every function that downloads limits the time for one address,
  over HTTP and FTP, with all its attempts, redirects and waits. `timeout_s` alone does
  not end a download from which a byte arrives now and then. The default is 15 minutes,
  and `None` states no limit. A download that takes longer fails as a timeout, without
  another attempt. The lookup of the host name and the attempts to connect end by their
  own limits and can pass this one, and so can the response header on a connection that an
  `http_client` of the caller already has.
- `Sp3OrbitEventOptions(orbit_residual_tolerance=...)`: the hold-out tolerance that
  follows the orbit of the satellite, an `Sp3OrbitResidualTolerance` as in the
  continuity checks.
- `UntestedReason.TOLERANCE_ABOVE_MAXIMUM` and `UntestedReason.NO_ORBIT_LIMITS`: spans in
  which `sp3_orbit_events` could not judge the hold-out residual.

### Changed

- Use the published engine crates `sidereon` 4.14.0 and `sidereon-core` 4.14.0.
- `sp3_orbit_events` judges the hold-out residual by `orbit_residual_tolerance`, no longer
  by a flat 1 m. `hold_out_tolerance_m` is `None` by default, and a stated value is used as
  a flat tolerance instead. `orbit_residual_tolerance=None` leaves the check out;
  `hold_out_tolerance_m=None` alone did that before. For the nearly circular GNSS orbits the
  tolerance is lower than 1 m, so smaller discontinuities are found, and an event can begin
  and end a few samples farther out. A satellite without built-in orbit limits, such as one
  of SBAS or NavIC, is listed as untested, until limits are stated in
  `orbit_residual_tolerance` or a flat tolerance in `hold_out_tolerance_m`. At a spacing of
  1800 s the interpolation error is too large for the check for most satellites, and those
  spans are listed as untested as well.
- `fetch_merged_sp3` does not ask a host again for the next center after it was
  unavailable (timeout, no connection, HTTP status 408, 429 or 5xx). The next center
  takes its product from the cache, or has the same failure as its attempt. Before, a
  merge waited for a dead archive once for each center.

### Fixed

- `sp3_orbit_events`: in products with a spacing of 900 s, the Galileo satellites E14 and
  E18 had maneuvers that never took place. Their orbits have an eccentricity of 0.16, and
  the interpolation alone leaves up to 20 m there. These spans are now listed as untested.
- FTP downloads over IPv4 ask with `EPSV` if the server refuses `PASV`. They failed.
- The netrc file of the Earthdata login: in a malformed file the login of another host could
  be sent, for example after a commented line of that host. Such a file is refused: an
  unknown word in the place of a keyword, a missing value, a login or password stated twice
  in one entry, and a quote or a backslash at the end of a line. A line that begins with `#`
  is a comment, a word can stand in double quotes or have characters after a backslash, and
  of two entries for the login host the last one counts. An entry without a login or a
  password is refused with `AuthenticationFailed`; it was sent with an empty password. A
  `default` entry is no longer sent to the Earthdata login.

## [4.13.1] - 2026-12-27

### Changed

- Use the published engine crates `sidereon` 4.13.1 and `sidereon-core` 4.13.1.
- The scenario results and the default NTRIP `User-Agent` contain the engine
  version and change with 4.13.1 for identical inputs.
- `fit_tle` accepts a fraction of any sign and size in an epoch. It refused a fraction
  outside `[0, 1)`.

### Fixed

- `fit_tle`: the epoch in the fitted TLE could be up to 12 hours off without an error. It
  was wrong when the whole part of the split Julian date of the fit epoch was neither a
  midnight (`.5`) nor a noon (`.0`): 6 hours early with `2461208.25`, 6 hours late with
  `2461208.75`, close to 12 hours just beside a midnight. The fit epoch is the time of a
  sample or the epoch stated in the options. `TleFit.omm` and the other elements were
  right, so SGP4 with that TLE gave positions for the wrong time. An affected fit shows
  it: `tle_rms_position_km` of the statistics was thousands of kilometers for a low orbit.
  The epoch is now right for every split.
- `RinexClock.clock_s_at_instant`, `RinexClock.from_instant_series_rows` and
  `RinexClock.from_clock_points`: in UTC, a midnight after a leap second with a negative
  fraction, such as `(2457754.5, -0.25)`, was taken 1 s late, and rows in the right order
  could be refused. At the steps before 1972 the error was the size of the step. The time
  is now the same for every split.
- `RinexClock.to_rinex_string_with_policy`: with epochs at the nearest microsecond
  allowed, a UTC time in the last second before a step shorter than that second, in the
  years before 1972, is written as `23:59:59.x`. It was written as the midnight after it.
- `teme_to_gcrs_position_covariance` and the conjunction functions take a time less than a
  rounding error before a midnight, such as `(2461209.0, 0.49999999999999994)`, as that
  midnight. They refused it as out of range.

## [4.13.0] - 2026-12-26

### Changed

- Use the published engine crates `sidereon` 4.13.0 and `sidereon-core` 4.13.0.
- The scenario results and the default NTRIP `User-Agent` contain the engine
  version and change with 4.13.0 for identical inputs.
- A cache file that is there and cannot be read raises `distribution.CacheReadFailure`, a
  `data.DataError`, in `data.fetch`, `fetch_dted`, `fetch_space_weather`,
  `fetch_celestrak_gp`, `fetch_constellation` and `fetch_navcen_constellation_status`,
  and in `fetch_ionex` and `fetch_merged_sp3` if the product becomes unreadable after it
  was committed or found in the cache. It was a bare `OSError` such as
  `PermissionError`, which is now the `__cause__`. `prefetch_dted_tiles` and
  `prefetch_dted_bbox` list such a tile in `errors` and go on; they ended with the
  `OSError`.

### Fixed

- `data.fetch_merged_sp3` and `data.fetch_ionex`: a delivered product that does not parse
  is a rejected attempt at its source, `product_validation_failure`, and the walk goes on
  by the rule for it. `on_center_error="record"` lists the center as absent with this
  reason. Otherwise the fetch raises `distribution.ProductValidationFailure` with the
  parse error as its `__cause__`. Before, the parse error ended the fetch with either
  policy.
- The same two functions verify the checksum of the product when they read it from the
  cache. A file that has changed since then raises `distribution.CacheReadFailure`.
- A provenance sidecar or a marker of a missing terrain tile that cannot be read raises
  `distribution.CacheReadFailure`. It counted as missing: the result was
  `OfflineCacheMiss` with `offline=True`, and a new download otherwise. A sidecar that is
  JSON but no object, or is nested too deeply to read, counts as missing; it raised
  `AttributeError` or `RecursionError`.
- An entry of the exact cache in the layout of earlier versions whose path cannot be read
  is a `CacheReadFailure`. It was a `CacheWriteFailure` or counted as missing, depending
  on the error and the Python version.
- `fetch_space_weather`, `fetch_celestrak_gp`, `fetch_constellation` and
  `fetch_navcen_constellation_status` read a cached file once and return the content whose
  checksum they verified. They read it a second time after the check.
- `TleFit.omm`: the epoch of a message made from fitted elements states a whole second if
  the split Julian date of the elements is the one nearest to that second. With a split
  from midnight it was up to 8 ps beside the second for one whole second in eight, and for
  half of those in the second before. The epoch is now the shortest decimal that stands
  for the split Julian date, or the nearest femtosecond where that takes more than 15
  digits. SGP4 with a message read back from its text can change. Where the epoch has
  whole microseconds, the message gets the epoch split that python-sgp4 makes of it, less
  than a microsecond from the fitted one, and B\* as stated. With more digits it is read
  as a TLE, with B\* rounded to five digits.

## [4.12.0] - 2026-12-25

### Added

- `distribution.SourceFailure.outcome`: how an attempt counts for the next source and
  the next candidate, `not_published`, `offline_miss`, `retired`, `not_carried`,
  `unavailable`, `rejected`, `login_failed` or `cache_failed`. `to_dict()` states it,
  and `from_dict()` refuses one that does not follow from the failure. Every attempt in
  an error, in the facts of a contributor and at an absent center has it. The record of
  the exact cache stays as it is.

### Changed

- Use the published engine crates `sidereon` 4.12.0 and `sidereon-core` 4.12.0.
- The scenario results and the default NTRIP `User-Agent` contain the engine
  version and change with 4.12.0 for identical inputs.
- `data.fetch_merged_sp3` and `data.fetch_ionex` with `distributors`: a rejected attempt
  (wrong checksum or content, refused redirect, final refusal of an FTP server, any other
  HTTP status except 410) no longer ends the walk of a center if an earlier source
  answered that it does not have the candidate, or without network access its cache lacks
  it. The walk goes on to the next candidate and asks both sources there. An older product
  is returned with the failure in its attempts, and without one the first failure is the
  result. Before, the center lost the older products of the first source. A damaged cache
  entry is a `cache_read_failure` and ends the fetch as before.
- One login at CDDIS serves a whole call of `data.fetch_merged_sp3`, `data.fetch_ionex`,
  `data.fetch` and `distribution.acquire`: its cookies are kept in memory for all
  centers, candidates and retries until the call ends. Before, every download logged in
  anew. A client given as `http_client` keeps its own cookies, as before.
- `data.MergeReport.to_dict()` writes schema 6 of the merge report, in which every
  attempt has its `outcome`. Version 4.11.0 and older refuse it.
  `data.verify_merge_report` reads schemas 1 to 5 by their rules: in schema 5 every
  rejected attempt ends the walk and no attempt states an `outcome`.

## [4.11.0] - 2026-12-25

### Added

- `data.AbsentCenter.source`: the source at which the failure in `reason` happened, or
  `None` if `reason` is not a failure (`no_candidate`, `catalog_unavailable`,
  `offline_cache_miss` and `product_not_published`). With several sources the same
  reason can come from each of them.
- `data.AbsentCenter.attempts`: every attempt at the center in its order, in the form of
  `AcquisitionFacts.attempts`. It has the attempts for all candidates, and with
  `common_issue` for all issues asked for. `NoProducts.reasons` and
  `NoCommonIssue.reasons` have both fields too.

### Changed

- Use the published engine crates `sidereon` 4.11.0 and `sidereon-core` 4.11.0.
- The scenario results and the default NTRIP `User-Agent` contain the engine
  version and change with 4.11.0 for identical inputs.
- `data.MergeReport.to_dict()` writes schema 5 of the merge report, with `source` and
  `attempts` in every absent center. **Version 4.10.0 and older refuse every new
  report**: `data.verify_merge_report` returns `False` there. This version still reads
  schemas 1 to 4 by their rules. In schema 5 `data.verify_merge_report` checks that the
  reason of an absent center follows from its attempts.
- `NoCommonIssue.reasons` names every center with separate issues. A center that has
  every issue it was asked for, or was asked for none, is `no_candidate`. It was left
  out.
- `AbsentCenter.pattern` is `"canonical"` for the only product of a center, as in
  `Contributor`. It was `None`.
- `data.fetch`, `data.fetch_ionex`, `data.fetch_merged_sp3` and
  `data.fetch_merged_sp3_file` raise `ValueError` if `distributors` names a source
  twice. A source is asked once for a product, and `data.verify_merge_report` refused
  the report of a merge with such a list.

### Fixed

- `data.fetch_merged_sp3` with `on_center_error="record"` records a center for whose
  product the catalog has no address at the source that was asked, and goes on with the
  others. An example is `igs` before 2022-11-27, which only CDDIS has. 4.10.0 ended the
  call with `UnsupportedProduct`, although the other centers had delivered.
- `AbsentCenter.url` is the address of the attempt that `reason` speaks of, or else that
  of the catalog at the same source. It is `None` if that source does not carry the
  product (`unsupported_distribution`). 4.10.0 stated the address at the direct archive
  for an attempt at CDDIS, for example for `wum_nrt`. In schema 5
  `data.verify_merge_report` accepts a filename without an address for this reason only,
  and refuses an address that the attempt does not state.
- With `offline=True` and `distributors` a source without an address for the product
  fails with `unsupported_distribution`, as it does with network access. It was
  `offline_cache_miss`. If no listed source carries the product, this is now a failure:
  the default `on_center_error="stop"` ends an offline fetch over several centers that
  4.10.0 went on with, as it does with network access.
- `data.fetch_merged_sp3` lists a center without a naming convention in the catalog for
  the date, such as `wum_nrt` in June 2024, in `report.absent` with the reason
  `catalog_unavailable` and goes on with the others, for both values of
  `on_center_error`. 4.10.0 ended the call with `UnsupportedProduct`. If no center
  delivers, the error is `NoProducts`.

## [4.10.0] - 2026-12-25

### Added

- `report` in every SP3 continuity verdict (`Sp3.continuity_verdict`,
  `Sp3MergeReport.continuity_verdict` and `Sp3MergeContinuityReport.verdict`): the
  whole report of the same check, the dict of `Sp3.check_continuity`, for a merge
  with `violations` and `splices`. A caller who also wants the counts, `attested`
  and every sample that was not judged does not run the check again. `all_defects`
  and `all_splices` stay.
- `influencing_untested` in every SP3 continuity verdict, the name beside
  `influencing_defects` and `influencing_splices`. `untested_influencing` has the
  same content. It is the former name and goes with the next major version.
- `distribution.describe_failure` (also `data.describe_failure`) names the failure an
  exception of a fetch stands for in the words of the reports: `type`, `detail`,
  `url` and `http_status`.
- `exact_cache.CacheOwnershipLost`, an `OSError`: `ExactCacheOwner.heartbeat` and
  `publish` raise it if another process has taken over the cache miss. They raised a
  plain `OSError`.
- `RedirectPolicyFailure`, `MalformedUrl`, `InvalidContentType`, `ErrorDocument` and
  `ContentLengthMismatch` have `url`, and `RedirectPolicyFailure` the `status` of the
  redirect. The attempts of a report state both.

### Changed

- Use the published engine crates `sidereon` 4.10.0 and `sidereon-core` 4.10.0.
- The scenario results and the default NTRIP `User-Agent` contain the engine
  version and change with 4.10.0 for identical inputs.
- `data.MergeReport.to_dict()` writes schema 4 of the merge report. **Version 4.9.0 and
  older refuse every new report**, also one without a failure:
  `data.verify_merge_report` returns `False` there. This version still reads schemas 1
  to 3 by their rules.
- An absent center states the failure of its attempt under the name that attempts have,
  such as `authentication_failed`, `retired_endpoint`, `transport_failure` or
  `error_document`. Until now most of them were `unclassified`, and 401, 403 and 410
  were `http_status`. `unclassified` is now `unclassified_failure`. `transport_failure`
  has a `detail`, in absences and attempts: `timeout`, `connection`, `ftp_perm`,
  `other` or `http_<number>`.
- `data.fetch_merged_sp3` and `data.fetch_ionex` with several sources go on to the
  older product if one source does not have the newest one and another source fails with
  its login, its transport or HTTP status 408, 429 or 5xx. Until now this failure ended
  the fetch. The attempts of the contributor state it, and `fetch_ionex`, which has no
  report, gives a `UserWarning`. A login that fails at the first source leads to the
  next one. The failed source is not asked again for the older products of the center.
  If no product is found, the first failure is the result. A failure of an only source
  still ends the fetch, and so do a wrong checksum or content, a refused redirect and
  other HTTP statuses. `data.fetch` and `distribution.acquire`, which ask for one exact
  product, are unchanged.
- In the search for a common issue a center that lacks an issue stays in the search
  after such a failure. If the selected issue is one it lacks, it is absent with the
  failure as its reason.
- `on_center_error="record"` no longer records a failure of the own cache as an absent
  center: a cache that cannot be locked, read or written raises.
- A time limit that ends at an FTP server is a `TransportFailure` of kind `timeout`,
  as for HTTP, instead of `connection`.
- FTP reply 550 says that a product is not there only as the answer to `RETR` or `LIST`,
  the commands that name the file or directory. A 550 to the login, to `TYPE`, `PASV` or
  `EPSV`, or after the data is a `TransportFailure` of kind `ftp_perm`, which ends the
  fetch. It counted as a missing product, so a fetch of the newest one could return an
  older one although the server had refused the login.
- A first address whose host or port the source does not have is a `MalformedUrl`, was
  a `RedirectPolicyFailure`, which now stands only for a refused redirect. Stored
  reports with the former name stay valid.
- `Sp3OrbitResidualTolerance` refuses limits stated twice for one system or satellite,
  such as `"G"` and `"GPS"`, with `ValueError`. It kept one of them without a word.

### Documentation

- `Sp3MergePrecedenceScope.CELL`, `Sp3OrbitResidualTolerance` and docs/sp3.md
  describe products that alternate between a source with a coarser and one with a
  finer spacing: which order needs no setting, and which `base_m` serves for the
  other, with its price.

## [4.9.0] - 2026-12-24

### Changed

- Use the published engine crates `sidereon` 4.9.0 and `sidereon-core` 4.9.0.
- The scenario results and the default NTRIP `User-Agent` contain the engine
  version and change with 4.9.0 for identical inputs.
- The continuity checks choose the built-in orbit limits of a Galileo satellite by the
  orbit its samples show, not by its number alone. If the samples of E14 or E18 show
  one orbit without published limits, no sample passes, and those without a finding are
  untested with the reason `no_orbit_limits`.
- The largest eccentricity in the limits of the eccentric orbits of E14 and E18 goes by
  the date: 0.17 until the end of 2026, as before, 0.176 until the end of November 2027,
  and 0.21 from then on. From December 2027 both are judged at 300 s and no longer at
  600 s.
- `Sp3OrbitLimits.built_in("E14")` and `("E18")`, which have no date, give an
  eccentricity of 0.21 instead of 0.17.
- The error texts for a missing issue are "no issue at or before target" and "no
  available issue at or before target"; they named ultra-rapid issues. So did those of
  `data.ops_ultra_sp3`, which also serves `wum_nrt`: they are now "... has no SP3
  products with issue times" and "... has no SP3 location for ...". The error codes are
  unchanged.

### Fixed

- The documentation of `common_issue`, `NoCommonIssue`, `ops_ultra_sp3` and
  `sp3_content_start_convention` named only ultra-rapid centers. Every center whose
  catalog entry lists issues takes part, the near-real-time center `wum_nrt` with
  its hourly issues included. Which centers are asked is unchanged.
- `data.verify_merge_report` returned `False` for every report with the center
  `wum_nrt`, whether it took part or was absent, and `AcquisitionFacts.from_dict`
  refused its record, because the center's archive is an FTP server. The address of
  such a center is now compared with the address in the catalog. A report that names
  another scheme, host or path for it is still refused, and so is an FTP address of
  any other center.
- `data.verify_merge_report` accepted a report that stated another archive
  compression than the catalog has for the product at its source. It now returns
  `False` for it. The compression of a local file or of bytes in memory is not in
  the catalog and is not compared.
- `data.verify_merge_report` compared the original address of a contributor with the
  catalog for `wum_nrt` only. It now does so for every center: a report that states
  another address, or none, for a product from the center's archive or from NASA CDDIS
  is refused, and so is one that states an address for a local file or for bytes in
  memory. The final address after a redirect is not compared. The address from
  which 0.31.2 and 0.32.0 fetched the products of `cod`, on `http://ftp.aiub.unibe.ch`,
  is still accepted: their reports have it, and later ones that used their cache.
- A download from an FTP archive, as for `wum_nrt`, raised an error of `ftplib` or an
  `EOFError` when the server refused the connection in its greeting, closed it or sent
  a malformed greeting. It now raises `TransportFailure` as for the later replies, and
  is repeated like them unless the server refuses for good (5xx). So does a reply to
  `EPSV` without a port, which raised `ValueError`.
- An FTP server that never ended a reply could hold a download without end. A whole
  reply now has to arrive within the timeout and has at most 64 KiB.

## [4.8.0] - 2026-12-24

### Added

- `data.fetch`, `data.fetch_ionex`, `data.fetch_merged_sp3` and
  `data.fetch_merged_sp3_file` take `distributors`, the direct archive and NASA
  CDDIS in the order to ask, and `earthdata_auth`. The report names the source
  that served each product. Without the list only the direct archive is asked.
- `data.fetch_merged_sp3` and `data.fetch_merged_sp3_file` take
  `on_center_error="record"`, which lists a failed center in `report.absent` and
  goes on with the others, and `common_issue`, which merges only the newest
  ultra-rapid issue that all centers with separate issues have (`"all"`) or at
  least the given number of them. `AbsentCenter.failed` tells a failure from an
  absent product. `NoCommonIssue` is raised when no issue is found.
- `distribution.cache_path` and `distribution.cache_layout_root`, also in
  `sidereon.data`, give the cache path of an identity and the folder of the
  current layout.
- `exact_cache.prune` removes entries of the exact-product cache by age and total
  size and reports each one (`PruneReport`, `PruneItem`, `PruneUntouched`). An entry
  is retired first; its files are deleted by the first prune after `path_grace_s`,
  one hour by default. Entries that are locked or being fetched are skipped.
- `exact_cache.ExactCacheFlight` coordinates one fetch among several processes by
  polling and never sleeps. `replace_entry` and `replace_unreadable` replace an entry
  the caller does not accept.
- Limits and a coarse search for every receiver solve: `validation` and
  `coarse_search_seeds` of `solve_broadcast`, `solve_with_fallback`,
  `solve_with_placement_pseudoranges`, `solve_spp_with_doppler_velocity`,
  `dgnss_solve`, `StaticSolveOptions` and `solve_static_reference_station_rinex`,
  `coarse_search_seeds` of `qc_fde`, `qc_fde_broadcast`, `fde_broadcast` and
  `solve_spp_robust_fde` (and the deprecated `spp_robust_fde_driver`), and
  `spp_validation` and `spp_coarse_search_seeds` of `PppAutoInitOptions`.
  `SolutionValidationOptions.none()` switches the limits off.
- `solve_with_fallback` takes `broadcast_config`, the config of the broadcast solve,
  for example with the ionosphere coefficients of the navigation file.
- `PppAutoInitOptions.follow_ppp_troposphere`.
- `PropagationResult.points`: the initial and the final state, and with
  `dense_output=True` also the end of every accepted step.
- `subproblem` of `fit_tle`, `BroadcastFitOptions`, `TrajectoryFitOptions`,
  `StaticSolveOptions` and `SourceLocateOptions` selects the trust-region step.
- `with_extrapolate` and `extrapolate` of `Sp3`, `PreciseEphemerisSamples` and
  `PreciseEphemerisInterpolant`, and `extrapolate` of the functions that open a
  `PreciseInterpolantArtifact` and of `observe`, `observe_batch`, `predict_ranges`,
  `predict_batch`, `predict_with_media` and `predict_batch_with_media`, allow states
  outside the records of a precise product.
- `extrapolated_sats` of `SppSolution`, `StaticSolution` and `VelocitySolution`, and
  `ppp_extrapolated_sats`, name the satellites whose state a solve took from outside
  the records.
- `coarse_geoid_undulation`, `coarse_geoid_undulations_rad`,
  `coarse_geoid_undulations_deg`, `coarse_orthometric_height_m` and
  `coarse_ellipsoidal_height_m` read the 30-degree geoid grid.
- `MissingFieldPolicy.KEEP`, and `missing_celestial_pole` of
  `IgsErpFile.to_iers2010_eop_samples` and `to_iers2010_provider`. `lod_s`,
  `dx_arcsec` and `dy_arcsec` of `Iers2010EopSample` can be `None`.
- `orbit_residual_tolerance` of `Sp3ContinuityOptions` and the continuity functions,
  with `Sp3OrbitResidualTolerance` and `Sp3OrbitLimits`, judges a held-out sample by
  the error the interpolation can have on the orbit of the satellite. The reports
  list the samples they did not judge as `untested` and `untested_influencing`
  (`Sp3UntestedContinuitySample`).
- `min_ambiguity_epochs` of `RtkArcPreprocessing`, and defaults for `min_epochs` (10)
  and `tolerance_cycles` (0.5) of `RtkWideLaneOptions` and for `policy`
  (`"split_arc"`) of `RtkDualCycleSlipConfig`.

### Changed

- Use the published engine crates `sidereon` 4.8.0, `sidereon-core` 4.8.0, and
  `trust-region-least-squares` 0.15.0.
- The scenario results and the default NTRIP `User-Agent` contain the engine
  version and change with 4.8.0 for identical inputs.
- Time conversions are those of the engine. Results change in these cases:
  - `tropo_mapping_factors` and `tropo_slant_delay` refuse an epoch before 1960
    with `ValueError`. They counted no leap seconds there.
  - `ut1_jd_split`, `tt_jd_split` and `tdb_jd_split` have a fraction in
    `[0, 1)`. A fraction below zero was returned as it was. It occurred shortly
    after noon UTC, where the Julian day begins, when UT1 was behind UTC. The
    time is the same.
  - `ClockInstant.from_mjd_split` carries a negative fraction into the day
    before, so the fraction is in `[0, 1)`. The time is the same.
  - `Instant.from_utc` with a second such as `59.9999996`, which rounds to 60,
    gives the next minute instead of raising `ValueError`.
  - Seconds since J2000 of SP3 epochs are the nearest double of the time. They
    can differ from earlier results in the last bit.
  - `gps_seconds` of the epoch of a sample built from J2000 seconds with a
    fraction, and the seconds of the GPS week in the NTRIP client, are the
    nearest double too. The NTRIP client refuses a reference time before 1980.
  - `broadcast_comparison` and `broadcast_comparison_window` keep the epoch in
    two parts. One double held it before, to about 18 microseconds, in which a
    satellite moves some centimetres along its track.
- The default SGP4 mode is `OpsMode.IMPROVED` everywhere, the engine's own. It
  was `OpsMode.AFSPC` in `Tle`, `parse_tle_file` and the functions that take
  lists of TLEs. The two differ for some deep-space satellites, for one
  with a period of 5.4 hours by 1.2 km within 30 days; near-earth satellites
  give the same position. State `opsmode=OpsMode.AFSPC` for the earlier results.
- Redirects of product downloads follow one rule. Up to eight are followed; it
  was five in `data.fetch`. A direct archive may redirect within its host over
  HTTPS. A plain-HTTP redirect in the CDDIS login flow is followed as HTTPS, and
  a redirect to another port is refused. A credential goes only to the host it
  belongs to.
- `distribution.validate_exact_product_set` accepts a stated format version on one
  side only when the choice is unique, whatever the order of the lists.
- An exact request finds a verified cache entry that was stored with a format
  version when the request has none, and the other way round when the stored
  bytes have the stated version. It downloaded the product again.
- An option that is not stated has the engine's default, and
  `inspect.signature` still shows its value. These results change:
  - `collision_probability`, `tca_collision_probability`,
    `find_tca_conjunctions`, `screen_tca_conjunctions` and their
    `_with_propagated_covariance` forms: `method` is `PcMethod.ALFANO_2005`,
    which integrates over the circle of the hard body. It was
    `PcMethod.FOSTER_EQUAL_AREA`, which integrates over a square of equal area.
  - `teme_to_gcrs` and `gcrs_to_itrs`: `skyfield_compat` is `False`, was `True`.
    The transforms use the same matrices as their inverses.
  - `sp3_clock_reference_offset` and `align_sp3_clock_reference`: `min_common`
    is 5, was 3, as in `Sp3MergeOptions`.
  - `find_moon_elevation_crossings` and `find_moon_transits`: `step_seconds` is
    300, was 600.
  - `RtkIonosphereFreeArcConfig`: `apply_troposphere` is `True`, was `False`.
  - `PppTecConfig()`: `earth_radius_m` is 6,371,000 m, was 6,371,008.8 m;
    `PppTecConfig.default()` had 6,371,000 m already.
  - `AllanEstimatorSet(...)`: with a stated estimator only the stated ones are
    computed. Those not stated had their own default, so one could not be
    selected alone. `AllanEstimatorSet()` is still the standard set.
  - `predict_batch` and `predict_batch_with_media`: `parallel` is `True`, was
    `False`. The results are the same.
  - `IntegratorOptions(dense_output=True)` no longer selects the 5(4) method;
    dense output does not change the propagated state. With the 8(5,3) method,
    stated or automatic, the accepted steps are in `PropagationResult.points` and
    `PropagationResult.dense` is `None`; the stated 8(5,3) method was refused. State
    `method=IntegrationMethod.DORMAND_PRINCE_54` to get `dense`.
  - The troposphere model of the receiver solves is
    `TroposphereModel.SAASTAMOINEN_NIELL`, was `RTKLIB`, which divides the zenith
    delay by the sine of the elevation. At 5 degrees the delay is 24.25 m, was
    27.84 m, and single-point positions move up by 0.2 to 0.5 m. Without stated
    weather the standard atmosphere at the receiver height applies, not that at sea
    level. Stated weather takes effect: the values 1013.25 hPa, 288.15 K and 0.5
    give the results of 4.7.0 with that model.
  - `pressure_hpa`, `temperature_k` and `relative_humidity` of `SppSurfaceMet`,
    `PppTroposphereOptions` and `PppAutoInitOptions` are `None`, not stated, were
    1013.25, 288.15 and 0.5. The precise point solves take the standard atmosphere at
    the receiver height then, too. The three are stated together: one or two of them
    raise `ValueError`, where the others took those values. Three zeros raise it as
    well; a solve refused them. The attributes of `SppSurfaceMet` and
    `PppTroposphereOptions` are `None` where nothing is stated.
    The constants `SURFACE_MET_DEFAULT_...` keep the values at sea level.
  - Every receiver solve refuses a position whose distance from the center of the
    Earth is below 6,344,752 m or above 8,378,137 m, whose residual RMS is above
    10 km, or whose geometry lacks rank. `solve_spp` had these limits;
    `solve_broadcast`, `solve_with_fallback`, `solve_with_placement_pseudoranges`,
    `solve_spp_with_doppler_velocity`, `dgnss_solve` and `solve_static` returned
    every position. `validation=SolutionValidationOptions.none()` gives it.
  - `solve_with_placement_pseudoranges` with an `SbasCorrectedEphemeris` corrects
    the ionosphere with the grid of the GEO, where the store holds a usable one and
    the config states no coefficients. The correction was off without
    `SppCorrections(ionosphere=True)`. State `SppCorrections(ionosphere=False)` to
    leave it out.
  - The variance of an SBAS ionosphere grid is that of DO-229
    (`SbasIonoVarianceModel.DO229`), was `RTKLIB_AGE_SCALED`, which multiplies it by
    9e-8 times the age of the grid point. A satellite in a cell without a variance is
    rejected.
  - `DopplerEarthRotation.RANGE_DERIVATIVE`, was `RTKLIB_RESDOP`, whose term has the
    opposite sign. The range rate of a GPS satellite changes by 2 to 12 mm/s.
  - `BroadcastSelectionPolicy.LATEST_USABLE`, was `RTKLIB_NEAREST_REFERENCE`. The
    usable record that was transmitted last is taken, not the one with the nearest
    reference epoch, and none before its transmission while an earlier one is usable.
  - The pseudorange solves that start a PPP solve correct the troposphere where the
    PPP solve does. They did not, which left the start several metres off in height.
    `PppAutoInitOptions(follow_ppp_troposphere=False)` or `spp_troposphere=False`
    leaves the correction out. `spp_troposphere` is `None`, was `False`, as argument
    and attribute, and a stated value beside `follow_ppp_troposphere=True` raises
    `ValueError`. `initial_guess_clock_m` can be `None`.
  - `RtkArcPreprocessing()` splits the ambiguities at cycle slips and gaps, and drops
    a part of a single epoch that a slip or gap cut off (`min_ambiguity_epochs` is 2).
    Slips were not looked for, and one ambiguity was kept across them.
    `cycle_slip="off"` gives the earlier solve. `None` is the default, and
    `RtkArcPreprocessing.cycle_slip` is `"off"` without a search, was `None`.
  - `solve_wide_lane_fixed_rinex_rtk_baseline` splits the arc of a satellite at a
    slip (`"split_arc"`); it dropped the satellite (`"drop_satellite"`). A wide-lane
    ambiguity needs 10 epochs, was 2, and shorter parts are left out, where they
    raised an error. The function has no argument for these values;
    `solve_wide_lane_fixed_rtk_arc` takes them for an arc that is built already.
  - `RtkWideLaneOptions`: `skip_short_fragments` is `True`, was `False`.
  - `StaticSolveOptions` and `solve_static_reference_station_rinex`: `with_geodetic`
    is `True`, was `False`. The position is the same.
  - `bounded_ils_search`: `candidate_limit` is 200,000, was 100,000.
  - `geoid_undulation`, `geoid_undulations_rad`, `geoid_undulations_deg`,
    `orthometric_height_m` and `ellipsoidal_height_m` read the EGM96 grid of 1 degree,
    was the grid of 30 degrees. They differ by 20.3 m RMS and up to 78.1 m. The
    functions named `coarse_...` read the grid of 30 degrees.
  - A blank `LOD`, `dX` or `dY` of an EOP file stays missing
    (`MissingFieldPolicy.KEEP`); it was read as zero. The provider takes a missing
    `LOD` from the slope of UT1 and gives nothing next to a row without `dX` and `dY`.
    This includes most IGS ERP files, which have no such columns. State
    `missing_celestial_pole=MissingFieldPolicy.ZERO` for the earlier results; the
    omitted offsets reach about 0.45 mas, 14 mm on the ground.
  - Eclipse seasons use the shadow of the WGS84 ellipsoid
    (`EarthShadowModel.WGS84_OBLATE`), was that of a sphere. The ends of a season move
    by about 1 hour for GPS and 2 hours for geostationary orbits.
  - `estimate_decay` propagates with `ForceModel.TWO_BODY_J2`, was `TWO_BODY`. The
    decay time of low circular orbits changed by -34 to +63 percent in the cases tried.
  - The Eckstein-Hechler functions use `EcksteinHechlerTerms.PUBLISHED`, was `OREKIT`,
    which has a wrong constant and leaves out two terms. Positions move by about 21 m
    at an eccentricity of 0.001.
  - The nonlinear fits use `TrustRegionSubproblem.MINPACK_LMPAR`, was `SCIPY`. The
    minimum is the same, its last digits differ. TLE fits of a geostationary orbit
    move by up to 1 m at a cost that is no higher. The functions `least_squares` and
    `least_squares_drop_one` are included. Receiver positions move too: with
    `robust`, and in `qc_fde`, by up to 0.4 mm for a single epoch and 0.5 mm for
    `solve_static`, otherwise by up to 8e-9 m. Only `StaticSolveOptions` has an option
    for the earlier step; the single-epoch solves and `qc_fde` have none. Reduced
    orbits move by up to 7 mm, and their fits have no such option either. Located
    sources move by up to 0.07 m where the sensors do not determine them well.
  - `TrustRegionSolve.default()` is `OWNED_GAUSSIAN_FIRST_TIE`, was `NALGEBRA_LU`.
    Last bits can change.
  - An orbit fit with a trust-region estimator that states no method integrates with
    the 8(5,3) method, was 5(4). On days of seven GPS satellites the state moves by at
    most 0.3 mm.
  - `Sp3.check_continuity` and merges with continuity options judge a held-out
    sample by its orbit (`Sp3OrbitResidualTolerance()`), was a flat 1.0 m for every
    orbit, so `residual_tolerance_m` is `None`, was 1.0. A stated
    `residual_tolerance_m` applies as before. `residual_tolerance_m=None` alone no
    longer switches the residual check off; state `orbit_residual_tolerance=None`.
  - `cache_lock_timeout_s` of `distribution.acquire` and
    `timeout_s` of `exact_cache.entry_lock` and `ExactProductCache` are 1800 s, were
    30 s. The lock is held during a download, so a waiting process failed while the
    other was still fetching.
- `Sp3.interpolate` and the other functions that return the state of a precise
  product, and the predictions from one, raise `SolveError` for a time before the
  first or after the last record of the satellite. They extrapolated by up to 900 s
  with errors of decimetres. `with_extrapolate(True)` or `extrapolate=True` gives those
  states. The solves extrapolate as before and name the satellites.
- `IntegratorOptions`: an option that the running method does not read raises an error,
  `SolveError` in a propagation, with its name if it is not the default. It had no
  effect. These are `rel_tol` and `initial_step` with the 8(5,3) method, stated or
  automatic, and `abs_tol`, `rel_tol`, `min_step` and `max_step` with RK4. A parameter
  fit refuses `abs_tol` beside `position_tolerance_m`, which replaces it.
- A continuity report is `attested` only when every sample was judged. It was also
  `True` for a series of which nothing had been judged. A window that rests on a
  sample that was not judged is refused. The first or last sample beside a gap is
  not judged when its prediction would extrapolate.
- `SignalPolicy()` and `SignalPolicy(None)` are the default policy for the RINEX
  version of the file they are used with, and their `entries` is `None`. They selected
  no system. `SignalPolicy([])` still selects none. `with_override` raises
  `ValueError` for them, since the lists depend on the version; use
  `SignalPolicy.default_for(version)`.
- `ObservationFilter.all().entries` and `ObservationFilter().entries` are `None`, were
  `[]`, so that `ObservationFilter(filter.entries)` is the same filter.
- `ShadowFunction.CONICAL` together with `with_moon_eclipse(True)` raises
  `ValueError`: that shadow has no lunar occultation. The later call switched the
  earlier one off. Without a stated `with_moon_eclipse`, `CONICAL` switches the Moon
  off as before.
- The type stubs name `cache_lock_timeout_s` of `distribution.acquire`,
  `glonass_channel` of `PppCorrectionObservation`, `SsrCorrectionStore.ingest`,
  `PppCodeBiasOptions.default_system_count`, `data.NominalIssue` and
  `data.next_issue_due`, and the parameters of `Ionex.parse` and
  `TdmMetadata.set_mode_with_policy` and its siblings as the functions do.
- Downloads are repeated for the statuses 408, 429 and 500 to 599. `data.fetch` and
  the CelesTrak functions also repeated them for 600 and above. More than 32 attempts
  raise `ValueError`.
- A count or list size that no memory holds raises an error before the memory is
  taken, in the functions that sample an orbit, a scenario, a DOP, visibility or
  comparison series or a code replica, and in `bounded_ils_search`. It ended the
  process or did not end. `coarse_search_seeds` is at most 10,000.
- `RelposOptions()` is accepted by `RtklibRelpos`, which refused it: `dynamics` is
  `False`, was `True`, and `glonass_ambiguity_mode` is `OFF`, was `FIX_AND_HOLD`.
  `OFF` now uses GLONASS observations and leaves their ambiguities float; it resolved
  them as `ON` does.
- NeQuick-G takes about a fifth of its earlier time and VMF1 about a third, with the
  same results.
- `CoverageGrid.visible_mask` and `CoverageGrid.access_counts` raise
  `ValueError` for a threshold that is not finite. They returned `False` and 0.
- `solve_static` takes a `robust`, `qzss_clock` or `troposphere_model` that the
  configs of the epochs state when `StaticSolveOptions` does not. It left them
  out. It raises `ValueError` when configs state different ones or another one
  than the options, also when a stated value is the default.
- `observation_values` and `carrier_phase_rows` return no row for
  `ObservationFilter([])`. They returned the rows of all systems. `None` and
  `ObservationFilter.all()` keep all.
- `data.fetch_merged_sp3` and `data.fetch_merged_sp3_file` check `systems`,
  `epoch_interval_s` and `merge_options` before they fetch.
- `data.fetch_ionex`, `data.fetch_merged_sp3` and `data.fetch_merged_sp3_file`
  raise `ValueError` for `earthdata_auth` without `distributors`, as
  `data.fetch` does. They asked the direct archive without the login.
- An option that the chosen mode leaves out raises `ValueError` with its name. It
  had no effect. A value equal to the default is accepted. The cases are:
  - the estimates of `PppTroposphereOptions` when the model is off;
  - `f_scale` of `least_squares`, `least_squares_drop_one` and `fit_tle`,
    `f_scale_m` of `TrajectoryFitOptions` and `f_scale_s` of
    `SourceLocateOptions` with the linear loss;
  - `velocity_weight_s` of `fit_tle` with `use_velocity=False`;
  - `max_condition_number` of `OrbitParameterFitOptions` with another estimator
    than the column-scaled one;
  - `polar_motion` of `ObserveOptions` for the analytic Sun and Moon;
  - in a static RTK solve, the options of `RtkArcUpdateOptions` other than
    `receiver_antenna_corrections` and `float_only_systems`, and the prior sigmas
    of the three static RINEX solves;
  - the options of the carrier solve in `solve_static_reference_station_rinex`
    with `enable_carrier_rtk=False`;
  - a `reference_satellite` that is not in the `reference_per_system` beside it;
  - `direction_of_energy` of `lambert_battin` without revolutions;
  - an ionosphere or troposphere correction in the config of `dgnss_solve`. The
    `inputs` of an assembled RINEX or RTCM epoch are accepted as before.
- The data and the model of a correction raise `ValueError` when nothing states
  whether the correction is on. It is off then, and they had no effect. State the
  switch: `True` applies them, `False` keeps them unused. The cases are:
  - in `SppConfig`, `klobuchar`, `beidou_klobuchar`, `galileo_nequick` and
    `sbas_iono` without `SppCorrections(ionosphere=...)`, `met` and
    `troposphere_model` without `SppCorrections(troposphere=...)`. Coefficients
    of zero count as stated, `None` does not;
  - in `RinexSppOptions`, `galileo_ionosphere`, `met` and `troposphere_model` with
    a `corrections` that leaves out the switch;
  - `NequickGArithmetic.FAST` in a solve whose configs do not state the ionosphere
    switch;
  - the surface values of `PppAutoInitOptions` without `spp_troposphere`, and the
    surface values and `vmf1_samples` of `PppTroposphereOptions` without `enabled`.
- Values that nothing reads raise `ValueError`. They had no effect. The cases are:
  - `klobuchar`, `beidou_klobuchar` and `galileo_nequick` beside an `sbas_iono`
    grid that corrects the ionosphere;
  - `met` beside a stated `troposphere_model` of `RTKLIB`, in `SppConfig`,
    `RinexSppOptions` and `solve_static`;
  - `NequickGArithmetic.FAST` in a solve that corrects the ionosphere without
    NeQuick-G;
  - `initial_guess_clock_m` of `PppAutoInitOptions` without
    `initial_guess_position_m`, and `spp_initial_guess` and `spp_troposphere=True`
    beside that position;
  - `troposphere_model` of `StaticSolveOptions` when no epoch corrects the
    troposphere, unless each states that the correction is off;
  - `robust` of the config of `solve_spp_robust_fde` and `spp_robust_fde_driver`
    when it differs from the `robust` argument;
  - `cn0_scale_m2` of `PseudorangeVarianceOptions` with the `ELEVATION` model in
    `pseudorange_variance`, and in `sigmas` and `weight_vector` when no entry has
    its own `cn0_dbhz`;
  - `elevation_weighting` of `RtkMeasurementModel` with the `RTKLIB` model, which
    always weights by elevation;
  - `partial_min_ambiguities` of `RtkFixedOptions` without
    `partial_ambiguity_resolution`;
  - `precedence_scope` of `SATELLITE_ARC` without `combine` of `PRECEDENCE` in
    `merge_sp3`, `data.fetch_merged_sp3` and `data.fetch_merged_sp3_file`;
  - `ztd_tolerance_m` of `PppFloatOptions` in a config that does not estimate the
    zenith delay;
  - `gtol`, `ftol`, `xtol` and `linear_solve` of `OrbitFitOptions` with the
    `NORMALIZED_QR` estimator;
  - the tide constants of `station_displacement_ecef_m`,
    `StationDisplacementOptions` and
    `ppp_corrections_with_validity_and_tide_constants` without
    `solid_earth_tide`.
- `data.prefetch_dted_bbox`, `data.prefetch_dted_tiles` and
  `data.populate_terrain_cache` raise `TypeError` for an option they do not have.
  They ignored it.
- `least_squares` and the other nonlinear fits raise `SolveError` when the cost is
  beyond the range of a double. A result with an infinite cost was returned.
- The message of a failed solve in `solve_broadcast` and `solve_with_fallback` names
  the step before the cause, `SPP solve failed: ...`, as that of `solve_spp` does.
- Two `IntegratorOptions` are equal when their attributes are equal and an orbit
  parameter fit uses the same values for both. `IntegratorOptions()` and one that
  states a general default were equal, though a fit uses its own default for the
  first.
- `Instant.time_scales_with_tables` raises `CoverageError`, a `ValueError`, for an
  instant outside the years 0 to 9999. It raised a plain `ValueError`.

### Fixed

- `solve_spp_batch` and `solve_spp_batch_exact` apply `with_geodetic` of each
  config. That of the first config applied to all.
- Seconds since J2000 of an epoch stored with second 60 were one second early.
  They are those of the following second.
- An epoch of an SP3 or RINEX clock product with second 60, in UTC or GLONASS time,
  has a place of its own between the seconds 59 and 0. It was read as second 59. This
  concerns merges, clock alignment, continuity, exact validation, look angles, orbit
  scoring, `to_iso8601` and the time conversions. Intervals across a leap second are
  measured in elapsed time.
- `UT1 - UTC` of an IGS ERP file, the code bias epochs of the PPP corrections and the
  epochs of GLONASS records in the last 20 microseconds before a leap second used the
  offset of the next day, one second off.
- `PreciseEphemerisSamples.from_cubic_clock_samples` keeps a sample at a fractional
  second at the time it states. It put the sample on the whole second before, 1.4 to
  1.6 km off for a GPS satellite sampled at 0.5 s. An artifact written from such
  samples has to be written again.
- The Saastamoinen troposphere of the receiver, PPP and RTK solves holds from 5000 m
  below the ellipsoid to 84,852 m above it. Below -100 m and above 10,000 m the delay
  was zero, which put a receiver at the Dead Sea about 7 m off in height.
- The default pass search (`time_tolerance_s=0`) of `Tle`, `Constellation` and the
  `find_exact_passes` functions finds dips below the mask that it did not sample. It
  gave two passes as one, or left out a pass that ended before a second one still
  open at the window end. From latitude 0 and longitude 0 with a mask of 10 degrees,
  the six hours from 2026-12-23 00:00 UTC lacked the passes of COSMOS 2476 and
  COSMOS 2485. For satellites of at most six revolutions per day at apogee it also
  finds dips and short passes between two samples. This concerns medium,
  geosynchronous and eccentric orbits; all other passes keep their bits. Dips and
  passes of at most 0.5 s can still be missed, and with a positive `time_tolerance_s`
  those between two samples, which a smaller `step_seconds` finds.
- With a positive `time_tolerance_s` the pass searches of `Tle`, `Constellation` and
  the `find_exact_passes` functions give the crest as culmination where it lies in
  the first or last sampling step of a pass. They gave the start or end of the pass,
  or a lower maximum, mostly for a pass open at the window start with its crest soon
  after. A crest within a second of a window end can still be given about half a
  second off. All other culminations keep their bits.
- PPP float solves with `estimate_residual_ionosphere=True` give one receiver clock.
  The observations do not separate a common shift of the clocks, the states and the
  ambiguities, and the solve returned a shift that depended on the start, up to 8 km,
  or failed. The states of the arcs connected by common epochs now sum to zero, and
  the clocks hold their mean. The position is the same to 0.1 mm where the arc
  determines it. In 7 of 1,783 short arcs, all with a formal error of 300 m or more,
  it moved further: six by up to 38 mm, one that two positions fit equally well by
  465 m. The scaled covariances count one more degree of freedom. An arc whose
  satellites move too little to determine the position raises `SolveError`; rounding
  decided that before.
- PPP fixed solves refuse `estimate_residual_ionosphere=True`, and a float solution
  that estimated these states, with a `SolveError` that names it. The shift moved the
  ambiguities, which are then not integers.
- An RTK arc and the filter updates go on through an epoch with fewer than three
  double differences. Whether such an epoch raised an error depended on rounding.
- Atmospheric drag has a density where the temperature of NRLMSISE-00 leaves its
  range, at high latitudes between about 108 and 119 km with a daily Ap above 200. The
  density fell towards zero there, or the propagation failed.
- The lighting ratio with the Earth and Moon terms of Orekit is never below zero.
- `parse_navcen` counts an active outage of the type `UNUSUFN` that states no time,
  and does not count forecasts without a time.
- A coarse search that finds no solution names the limit that refused the position.
- Cleaning up or pruning the product cache deletes nothing through a symbolic link,
  and a process that waits long for the lock to publish keeps its claim on the fetch.
- `OrbitParameterFitOptions(integrator_options=IntegratorOptions(...))` changes
  only the options that are given. Every option that was not given replaced the
  fit's own default by that of `IntegratorOptions`: `max_step`, 300 s in a fit,
  became 3600 s when only `abs_tol` was stated. An empty
  `IntegratorOptions()` now gives the result of a fit without it.

## [4.7.0] - 2026-12-22

### Added

- `NequickGArithmetic` chooses how NeQuick-G is evaluated: `EXACT`, the default,
  or `FAST`, which is double arithmetic. The keyword `nequick_g_arithmetic`
  takes it in `nequick_g_stec_tecu`, `nequick_g_delay_m`, `solve_spp`,
  `solve_spp_exact`, `solve_spp_batch`, `solve_spp_batch_exact`,
  `solve_with_placement_pseudoranges`, `solve_spp_from_rinex_obs`,
  `solve_spp_with_doppler_velocity`, `solve_broadcast`, `solve_with_fallback`,
  `solve_static`, `qc_fde`, `qc_fde_broadcast`, `fde_broadcast`,
  `solve_spp_robust_fde` and `spp_robust_fde_driver`. `FAST` takes about a fifth
  of the time. Its largest error found in a million random rays from the ground
  to navigation satellites is about `2e-12` relative and `3e-11` TECU; rare
  special rays have larger errors, up to `7e-3` relative and 0.5 TECU. In a
  solve the choice has no effect when Galileo pseudoranges are not corrected
  with NeQuick-G. The inputs that `spp_inputs_from_rinex_obs` and
  `spp_inputs_from_rtcm_msm` assemble do not carry it: state it again in the
  call that solves them; otherwise the solve is exact.
- Terrain horizon masks from DTED directories and mapped terrain stores, with
  explicit unknown coverage, geoid gaps and direction verdicts: `horizon_mask`,
  `HorizonStation`, `HorizonMaskOptions`, `HorizonEarthModel`,
  `HorizonCoveragePolicy`, `HorizonMask`, `HorizonSector`, `HorizonSectorStatus`,
  `HorizonLimitingPoint`, `HorizonVerdict`, `UnknownHorizonReason` and
  `HorizonMaskError`.
- Regional GTX, NOAA NGS and ISG geoid grids with interpolation options, no-data
  results and frame-checked height conversion. `GeoidGrid` is now also built by
  `from_proj_gtx`, `from_ngs_bin`, `from_isg`, `from_samples` and
  `new_cell_centered` (`GeoidGridSpec`, `GridRowOrder`, `GridRegistration`,
  `GeoidLengthUnit`). New lookups in degrees and radians:
  `undulation_checked_deg`, `undulation_checked_rad`, `undulation_or_gap_deg`,
  `undulation_or_gap_rad`, `undulation_biquadratic_deg`,
  `undulation_biquadratic_rad`, `undulation_ngs_intg_deg`,
  `undulation_ngs_intg_rad`, `orthometric_height_checked_deg`,
  `orthometric_height_checked_rad`, `orthometric_height_or_gap_deg`,
  `orthometric_height_or_gap_rad`, `ellipsoidal_height_checked_deg`,
  `ellipsoidal_height_checked_rad`, `ellipsoidal_height_or_gap_deg` and
  `ellipsoidal_height_or_gap_rad`, with `GeoidInterpolation` and
  `GeoidLookupError`. The frame of a grid is a `GeoidReference` of
  `GeoidReferenceFrame` and `GeoidVerticalDatum`: `reference`, `set_reference`,
  `with_reference` and `check_frame_compatibility`. The grid describes itself by
  `registration`, `n_lat`, `n_lon`, `lat_min_deg`, `lon_min_deg`, `dlat_deg`,
  `dlon_deg`, `node_lat_min_deg`, `node_lat_max_deg`, `node_lon_min_deg`,
  `node_lon_max_deg`, `sample_m`, `is_nodata`, `has_nodata` and `nodata_count`.
- Configurable geodesic ellipsoids, polygons with holes and open polylines,
  including tentative vertices and edges: `GeodesicEllipsoid`, `GeodesicPolygon`,
  `GeodesicPolygonOptions`, `GeodesicPolygonResult`,
  `GeodesicPolygonWithHolesResult`, `geodesic_polygon_area_perimeter`,
  `geodesic_polygon_with_holes_area_perimeter` and `geodesic_polyline_length`.
  Published ITRF2014 and ITRF2020 plate-motion models provide velocities and epoch
  transforms: `PlateMotionModel`, `TectonicPlate`, `PlateRotationPole`,
  `OriginRateBias`, `ITRF2014_PMM_POLES`, `ITRF2020_PMM_POLES`,
  `ITRF2020_PMM_ORIGIN_RATE_BIAS`, `plate_motion_poles`, `plate_rotation_pole`,
  `plate_motion_origin_rate_bias`, `plate_velocity`, `plate_velocity_enu`,
  `plate_displacement`, `propagate_position_on_plate` and
  `transform_between_epochs`.
- Extended NMEA GNS, HDT, THS and ROT messages, VTG and GST writers, and
  proprietary sentence passthrough: `parse_nmea_message`, `parse_nmea_messages`,
  `NmeaMessage`, `NmeaMessageLog`, `NmeaParseOptions`, `NmeaChecksumState`,
  `NmeaGns`, `NmeaHdt`, `NmeaThs`, `NmeaRot`, `NmeaVtg`, `NmeaGst`,
  `ProprietarySentence`, `write_gns`, `write_hdt`, `write_ths`, `write_rot`,
  `write_vtg`, `write_gst` and `write_proprietary`.
- SEM and YUMA GNSS almanacs (`GnssAlmanac`, `AlmanacFormat`, `AlmanacRecord`,
  `AlmanacState`, `AlmanacParseOptions`, `AlmanacWriteOptions`, `AlmanacHealth`,
  `GpsAlmanacHealth`, `QzssAlmanacHealth`, `AlmanacError`,
  `resolve_week_rollover`) and IGS ERP files (`IgsErpFile`, `IgsErpHeader`,
  `IgsErpRecord`, `ErpValue`, `ErpCorrelations`, `ErpNutationOffset`,
  `ErpEvalOptions`, `ErpOutOfRangePolicy`, `ErpZonalTidePolicy`,
  `ErpUt1Convention`, `ErpLodConvention`, `ErpError`), including evaluation,
  convention metadata and zonal-tide restoration (`ZonalTideCorrection`,
  `zonal_tide_ut1r_correction`, `zonal_tide_ut1s_correction`,
  `lunisolar_fundamental_arguments`).
- IERS EOP, USNO and leap-second readers (`parse_eop_14_c04`, `parse_eop_20_c04`,
  `C04Table`, `C04Row`, `C04Series`, `C04ConversionOptions`, `parse_finals2000a`,
  `parse_finals_iau1980`, `FinalsTable`, `FinalsRow`, `FinalsValueSource`,
  `FinalsConversionOptions`, `EopFlag`, `CelestialPoleConvention`,
  `MissingFieldPolicy`, `EopFileError`, `parse_leap_seconds_list`,
  `parse_iers_leap_second_dat`, `parse_tai_utc_dat`, `LeapSecondFile`,
  `LeapSecondFileEntry`, `LeapSecondFileFormat`, `LeapSecondExpirationStatus`)
  with data catalog entries (`sidereon.data.EarthOrientationProduct`,
  `sidereon.data.earth_orientation_filename`,
  `sidereon.data.earth_orientation_archive_url`,
  `sidereon.data.earth_orientation_cache_relpath`) and conversions into time
  tables and Earth-orientation providers (`Ut1Entry`, `LeapSecondEntry`,
  `PolarMotionSample`, `PolarMotionSeriesEarthOrientationProvider`,
  `PropagationContext.with_polar_motion_provider`,
  `Instant.time_scales_with_tables`,
  `Iers2010EarthOrientationProvider.new_with_leap_seconds`,
  `Iau2006Rotation.from_utc_with_leap_seconds`,
  `Iau2006Rotation.interpolate_eop_utc`,
  `Iau2006Rotation.interpolate_eop_utc_with_leap_seconds`).
- Split TT and TDB Julian dates for eclipse maxima, Moon phases and seasons
  (`seasons_jd`, `moon_phases_jd`, `moon_phase_deg_jd` and
  `lunar_solar_eclipses_jd`, with `AlmanacTimeScale`, `SeasonEventJd`,
  `MoonPhaseEventJd` and `EclipseEventJd`), and a constructor
  `JulianDate(whole, fraction)`. Without a kernel the four functions take dates
  within two centuries of J2000.0 and raise `ValueError` for others.
- Serial and parallel whole-catalog TCA screening with named satellite errors and
  per-stage counts: `screen_tca_catalog_serial`, `screen_tca_catalog_parallel`,
  `TcaCatalogEntry`, `TcaCatalogScreeningOptions`, `TcaCatalogScreeningReport`,
  `TcaCatalogHit`, `TcaCatalogSatelliteError`, `TcaCatalogStageCounts` and
  `DEFAULT_CATALOG_GRID_MEMORY_BYTES`.
- Broadcast record selection policy (`BroadcastSelectionPolicy`,
  `BroadcastEphemeris.selection_policy`,
  `BroadcastEphemeris.set_selection_policy`), known navigation transmission times
  (`known_message_frame_time_s` on `GlonassRecord` and `SbasRecord`), BeiDou
  signal selection and group delays (`BroadcastEphemeris.set_beidou_spp_signals`,
  `BroadcastEphemeris.beidou_ionosphere_free_code_at`,
  `BroadcastGroupDelays.beidou_ionosphere_free_code_m`,
  `BroadcastGroupDelays.beidou_ionosphere_free_delay_m`), raw SPP placement codes
  (`SppPlacementOptions`), Doppler Earth-rotation conventions
  (`DopplerEarthRotation` and `DopplerVelocityOptions`, the new `options` of
  `solve_spp_with_doppler_velocity`) and SBAS ionosphere variance models
  (`SbasIonoVarianceModel`, `SbasIonoGrid.variance_model`,
  `SbasIonoGrid.set_variance_model`, `SbasIonoGrid.with_variance_model`).
- SBAS navigation records and the system time offset and Earth orientation
  messages of RINEX 4 navigation files: `parse_rinex_nav_frames`,
  `RinexNavFrames`, `SbasRecord`, `SystemTimeOffset`, `RinexNavEarthOrientation`
  and `BroadcastEphemeris.sbas_records`.
- LAMBDA iteration limits (`lambda_ils_search_with_options`,
  `LambdaSearchOptions`, `LambdaSearchLimitError`,
  `MAX_LAMBDA_SEARCH_ITERATIONS`), optional hydrostatic troposphere in relative
  positioning (keyword and getter `hydrostatic_troposphere` of `RelposOptions`)
  and published Eckstein–Hechler terms (`EcksteinHechlerTerms`,
  `eckstein_hechler_mean_elements_with_terms`,
  `eckstein_hechler_osculating_elements_with_terms`, and `terms` on
  `EcksteinHechlerPropagator` and `EcksteinHechlerPropagator.from_mean_elements`).
- Bounded-variable and nonnegative linear least squares with starting points
  (`lsq_linear_bvls`, `nnls`, `LeastSquaresStart`, `BvlsResult`, `NnlsResult`),
  dense quadratic programming (`solve_dense_qp`, `QpConstraint`, `QpOptions`,
  `QpResult`), nonlinear trust-region and finite-difference options
  (`TrustRegionSubproblem`, `DiffStep`, `FiniteDiffScaling`), and standard
  meteorology through `Met.standard`. `lsq_linear_bvls`, `nnls`, and
  `solve_dense_qp` return the results of the exact minimizer for the given
  doubles, each rounded once. Dependent columns give the minimizer of least norm,
  multipliers that are not unique have the least norm, and a `start` changes the
  work and not the result, except where `max_iter` or the limit of work ends a
  solve. `solve_dense_qp` decides infeasible, unbounded and nonconvex problems
  exactly. If the constraints have no common point, often by rounding as with
  `x = 0.1`, `y = 0.2` and `x + y = 0.3`, all equalities and inequalities are
  relaxed by `QpOptions.tolerance`, bounds stay as they are, and the result has
  the `status` `"relaxed"`. Fits of `least_squares` with a `subproblem`,
  `diff_step` or `diff_step_scaling` other than the default return finite numbers
  only and raise `SolveError` for a cost out of range; the default options report
  it as `inf`, as before.
- Full-precision satellite pass search (`ExactSatellitePass`, `ExactFleetPass`,
  `Tle.find_exact_passes`, `Tle.find_exact_passes_with_validity`,
  `VisibilitySeries.exact_passes`, `Constellation.exact_passes`,
  `Constellation.exact_passes_detailed`, `find_exact_passes`,
  `find_exact_passes_with_validity`, `find_exact_passes_batch`,
  `find_exact_passes_batch_with_validity`), instant look angles (`LookAngle`,
  `Tle.look_angle_at_instant`, `Tle.look_angle_at_instant_with_validity`,
  `Tle.look_angles_at_instants`, `Tle.look_angles_at_instants_with_validity`,
  `Constellation.look_angle_arcs_at_instants`,
  `Constellation.look_angle_arcs_at_instants_detailed`, `look_angle_at_instant`,
  `look_angle_at_instant_with_validity`, `look_angle_arc_at_instants`,
  `look_angle_arc_at_instants_with_validity`, `look_angles_batch_at_instants`,
  `look_angles_batch_at_instants_with_validity`), `pass_instant_to_utc_epoch`,
  and `RtklibEpoch` atmospheric delays (`MappingModel`,
  `tropo_mapping_at_rtklib_epoch`, `tropo_slant_at_rtklib_epoch`,
  `Ionex.slant_delay_at_rtklib_epoch`,
  `Ionex.slant_delay_with_policy_at_rtklib_epoch`,
  `ionex_slant_delay_at_rtklib_epoch`,
  `ionex_slant_delay_with_policy_at_rtklib_epoch`).
- TEME-to-GCRS rotation and covariance frame helpers (`teme_to_gcrs_matrix`,
  `Instant.teme_to_gcrs_matrix`, `ResolvedTimeScales.teme_to_gcrs_matrix`,
  `teme_to_gcrs_position_covariance`, `tca_collision_probability`, and direct
  `TcaCandidate` construction), with explicit GCRS covariance documentation on
  `find_tca_conjunctions`, `screen_tca_conjunctions`, and
  `tca_collision_probability`.
- Time format codecs and split-TT scale resolution: ISO 8601 / RFC 3339 parsing
  and formatting (`Iso8601DateTime`, `Iso8601Options`, `Iso8601FormatOptions`,
  `Iso8601DateFormat`, `Iso8601Separator`, `Iso8601UtcSuffix`, `Iso8601Precision`,
  `Iso8601Error` with byte `position` and `detail`,
  `ISO8601_GUARANTEED_FRACTIONAL_DIGITS`,
  `ISO8601_LEAP_SECOND_GUARANTEED_FRACTIONAL_DIGITS`,
  `ISO8601_MAX_FIXED_FRACTIONAL_DIGITS`, `ClockInstant.parse_iso8601`,
  `ClockInstant.from_datetime`, `ClockInstant.to_iso8601`,
  `ClockInstant.to_iso8601_full_precision`,
  `ClockInstant.to_iso8601_with_options`), scale-dependent GPS coordinates and
  split Modified Julian Dates (`GpsCoordSeconds`, `GpsCoordDays`,
  `ModifiedJulianDateSplit`, `GPS_EPOCH_JD`, `GPS_EPOCH_MJD`, `GPS_EPOCH_JDN`,
  `ClockInstant.from_gps_coord_days`, `ClockInstant.from_gps_coord_seconds`,
  `ClockInstant.from_gps_coord_seconds_split`, `ClockInstant.gps_coord_days`,
  `ClockInstant.gps_coord_seconds`, `ClockInstant.gps_coord_seconds_split`,
  `ClockInstant.from_mjd_split`, `ClockInstant.mjd_split`), CCSDS 301.0-B-4 Day
  Segmented and Unsegmented codecs (`CdsEpoch`, `CdsDayWidth`,
  `CdsSubmillisResolution`, `CdsSubmillis`, `CcsdsCdsPField`, `CcsdsCdsTime`,
  `CucEpoch`, `CcsdsCucPField`, `CcsdsCucTime`, `CcsdsTimeError`,
  `CCSDS_EPOCH_MJD`, `CCSDS_EPOCH_JD`, `CCSDS_AGENCY_1950_EPOCH_MJD`,
  `decode_ccsds_cds`, `encode_ccsds_cds`, `decode_ccsds_cuc`, `encode_ccsds_cuc`,
  `ClockInstant.from_ccsds_cds`, `ClockInstant.to_ccsds_cds`,
  `ClockInstant.from_ccsds_cuc`, `ClockInstant.to_ccsds_cuc`), and split
  Terrestrial Time resolution (`ResolvedTimeScales.from_tt_split`,
  `ResolvedTimeScales.from_tt_split_validated`, `time_scales_from_tt_split`,
  `time_scales_from_tt_split_validated`, plus `jd_whole`, `tt_fraction`,
  `ut1_fraction`, `tdb_fraction`, `jd_tt`, `jd_ut1`, `jd_tdb`, `jd_tcg`,
  `tcg_fraction`, `jd_tcb`, `tcb_fraction`, `ut1_degraded`, and `gmst_radians` on
  `ResolvedTimeScales`).
- Multi-source batch observable prediction and optional media delays
  (`predict_with_media`, `predict_batch`, `predict_batch_with_media`,
  `ObservableTroposphereCorrection`, `ObservableIonosphereCorrection`,
  `AppliedMediaCorrections`, `MediaPredictedObservables`) and direct DTED
  terrain store builders (`MmapTerrain.from_dted_tile_list`,
  `MmapTerrain.from_dted_tree`).
- Non-Earth body-fixed frames, IAU WGCCRE 2015 rotational models, NAIF binary
  PCK readers (types 2, 3, and 20), lunar Principal-Axis / Mean-Earth frames
  (DE421 and DE440), triaxial ellipsoid geometry, planetocentric and
  planetographic coordinates, sub-observer points, surface illumination
  angles, and planetary/lunar surface observers: `BodyFixedFrame`,
  `BodyFixedPositionKm`, `BodyFixedStateKm`, `BodyInertialPositionKm`,
  `BodyInertialStateKm`, `BodyOrientation`, `BodyFrameError`, `IauBody`,
  `IauOrientationAngles`, `iau_orientation_angles`, `iau_orientation`,
  `iau_orientation_by_naif_id`, `DafByteOrder`, `DafFileRecord`,
  `PckSegmentDescriptor`, `DafPck`, `PckTransform`, `BinaryPck`,
  `BinaryPckKernels`, `PckError`, `parse_daf_pck`, `MoonFrameSeries`,
  `NAIF_MOON_ID`, `MOON_MEAN_RADIUS_KM`, `MOON_PA_DE421_FRAME_ID`,
  `MOON_ME_DE421_FRAME_ID`, `MOON_PA_DE440_FRAME_ID`,
  `MOON_ME_DE440_ME421_FRAME_ID`, `moon_pa_to_me_matrix`,
  `moon_me_to_pa_matrix`, `moon_pa_to_me_position`, `moon_me_to_pa_position`,
  `moon_pa_to_me_state`, `moon_me_to_pa_state`, `moon_pa_to_me_orientation`,
  `moon_me_to_pa_orientation`, `moon_pa_orientation_from_pck`,
  `moon_me_orientation_from_pck`, `moon_pa_orientation_from_kernels`,
  `moon_me_orientation_from_kernels`, `BodyEllipsoid`,
  `PositiveLongitudeSense`, `PlanetocentricPosition`,
  `PlanetographicPosition`, `SubPointMethod`, `SubPointResult`,
  `IlluminationAngles`, `LocalEnuBasis`, `BodySurfaceLookAngle`,
  `BodySurfaceObserver`, `BodyObserveOptions`, `BodyTarget`,
  `BodySurfaceObservation`, `BodyObserveError`,
  `planetocentric_to_body_fixed`, `body_fixed_to_planetocentric`,
  `planetocentric_surface_to_body_fixed`, `planetographic_to_body_fixed`,
  `body_fixed_to_planetographic`, `sub_observer_point_on_body`,
  `surface_illumination_angles`, and `observe_from_body_surface`.
- RINEX 4 BeiDou-3 CNAV-1/2/3 and NavIC L1 navigation records (`NavEpoch`,
  `ModernNavMessage`, `BeidouSatelliteType`, `BeidouCnavFields`,
  `NavicL1Fields`, `ModernNavParameters`, `ModernBroadcastEvaluation`,
  `ModernBroadcastRecord`, `parse_rinex_nav_modern`, `encode_rinex_nav_modern`,
  and direct constructors on `KeplerianElements` and `ClockPolynomial`),
  modern record access and construction on `BroadcastEphemeris`
  (`from_records`, `modern_records`, `modern_record_count`,
  `extend_modern_records`, `select_modern_record_at`,
  `select_modern_by_issue_at`, `single_frequency_group_delay_s`, `skipped`,
  and `departures`), modern BeiDou code variants on `BeidouSppSignal`
  (`B1C_DATA`, `B1C_PILOT`, `B2A_DATA`, `B2A_PILOT`, `B2B_I`), checked legacy
  group-delay lookup (`BroadcastGroupDelays.try_beidou_code_delay_m`), and
  code-specific modern group delays in positioning with typed missing-delay
  errors (`missing_broadcast_group_delay`, `SppError` `invalid_input` with
  reason `missing`, and `RtklibSppError` `missing_group_delay`).
- SPK evaluation through `Spk` and `SpkKernels` (`load_spk`, `state`, and
  `state_in_frame`) supports segment types 1, 5, 8, 9, 12, 13, 14, 15, 17, 18
  (subtypes 0 and 1), and 19 (subtypes 0, 1, and 2) in both little- and
  big-endian DAF kernels.
- `RinexNavParseError` and `RinexNavWriteError` attach structured `detail`
  dictionaries matching the engine's `NavParseError` and `NavWriteError`
  variants (with `detail = None` on hand-built instances).
- Receiver height on the single IONEX queries: keyword `height_m` (default
  `0.0`, the height these calls used before) on `Ionex.slant_delay`,
  `Ionex.slant_delay_with_policy`, `Ionex.slant_delay_at_instant`,
  `Ionex.slant_delay_at_instant_with_policy`, `ionex_slant_delay`,
  `ionex_slant_delay_with_policy`, `ionex_slant_delay_at_instant`,
  `ionex_slant_delay_at_instant_with_policy`, `IonexSelection.slant_delay`,
  and `IonexSelection.slant_delay_at_instant`. For a receiver at 3 km the L1
  delay at 10 degrees elevation in the CODE 2024-01-01 map rises by 0.037 m,
  and at 10 km by 0.124 m.
- `emission_media_batch_at_j2000_s` takes an `ObservableTroposphereCorrection`
  as `troposphere` (surface meteorology and `MappingModel.vmf1`, besides
  `True` for the standard atmosphere) and any `ObservableIonosphereCorrection`
  as `ionosphere` (GPS Klobuchar, Galileo NeQuick-G, or IONEX with an
  `IonexSlantPolicy`). Passing both `ionex` and `ionosphere` raises
  `ValueError`.
- The remaining receiver-solution gates on the SPP solves `solve_spp`,
  `solve_spp_exact`, `solve_spp_batch`, `solve_spp_batch_exact`, and
  `solve_spp_from_rinex_obs`: `min_plausible_radius_m`,
  `max_plausible_radius_m`, `max_converged_residual_rms_m`, and `validation`
  (a `SolutionValidationOptions`; a gate given on its own replaces that
  field). A receiver outside the default radius band, such as one in low Earth
  orbit, solves with a wider band; malformed gates raise `SolveError` with the
  engine's `invalid_options` detail.
- The ZWD troposphere model: `AltitudeClamp`, `ZwdProfile`, `TropoModel`
  (`saastamoinen`, `zwd_altitude_scaled`), `ZwdEpoch`, `ZwdSlantOptions`,
  `zwd_zenith_wet_delay`, and `tropo_zwd_delay_xyz`, with the keyword `model`
  on `tropo_zenith_delay` (a `TropoModel`) and on `tropo_mapping_factors` (a
  `MappingModel`, such as `MappingModel.vmf1`).
- Covariance transport settings: keyword `method` on `propagate_covariance`
  and `integration_method` on `find_tca_conjunctions_with_propagated_covariance`
  and `screen_tca_conjunctions_with_propagated_covariance`; both TCA calls take
  a `ForceModelKind` (custom J2 constants or a composite model) as
  `force_model`; and `ForceModelKind.two_body_j2` takes `re_km` and `j2`.
- Gravity and integrator settings on `estimate_decay`,
  `estimate_decay_with_context`, and `estimate_decay_with_source_and_context`:
  `force_model`, `mu_km3_s2`, `integrator`, `method`, `abs_tol`, `rel_tol`,
  `initial_step_s`, `min_step_s`, `max_step_s`, `max_steps`, and
  `dense_output`. Omitting `integrator` keeps the engine's automatic method.
- `OrbitFitOptions` takes the remaining fit settings as keywords: the
  trust-region tolerances and evaluation budget (`gtol`, `ftol`, `xtol`,
  `max_nfev`), the integration `method` and `dense_output`,
  `geometry_thresholds` (a `GeometryQualityThresholds`), and
  `propagation_context` (a `PropagationContext`), with getters for each. A
  changed tolerance selects the trust region under `OrbitFitEstimator.AUTO`,
  and an explicit method runs the trust region with the current propagation
  arithmetic.
- `InertialFilterConfig` takes keyword `imu_model` (an `ImuErrorModel`), the
  deterministic IMU bias and scale/misalignment calibration the filter applies
  to each sample before mechanization, with an `imu_model` getter. Omitted, it
  is the zero bias and identity calibration the filter used before.
- `Sp3.check_continuity`, `Sp3.continuity_verdict`, and `Sp3ContinuityOptions`
  take keyword `max_speed_m_s`, an explicit earth-fixed speed bound in meters
  per second in place of an orbit-class bound, with a `max_speed_m_s` getter on
  `Sp3ContinuityOptions`. It is refused with `ValueError` together with an
  `orbit_class` argument; a bound that is not finite or is negative raises the
  `continuity_options` error. An SP3 merge policy that asks for it records it
  as `max_speed_m_s` in `verify_continuity`.
- `predict_with_media`, `predict_batch`, and `predict_batch_with_media` default
  to `light_time=True` and `sagnac=True`, the engine's defaults, and
  `look_angles_batch_at_instants` and
  `look_angles_batch_at_instants_with_validity` default to
  `OpsMode.IMPROVED`, as `find_exact_passes` and `look_angle_at_instant` do.
- `atmosphere_density` accepts an optional 7-element 3-hour magnetic Ap history
  `ap_array` (a numeric sequence or `ApHistorySample`, as returned by
  `SpaceWeatherTable.ap_array_at` and
  `SpaceWeatherTable.ap_history_at_with_policy`) to evaluate NRLMSISE-00
  drag-effective density with switch 9 set to `-1`, keeping the daily-Ap result
  unchanged when omitted.

### Changed

- Use the published engine crates `sidereon` 4.7.0, `sidereon-core` 4.7.0, and
  `trust-region-least-squares` 0.14.0.
- The scenario results and the default NTRIP `User-Agent` contain the engine
  version and change with 4.7.0 for identical inputs.
- Long calls let other Python threads run while the engine works: position,
  static, PPP and RTK solves, FDE and ARAIM, orbit fits, SP3 merges, conjunction
  screening, almanac event searches, and reading or writing large files, long
  propagations and long pass searches. Shorter calls keep the GIL. A solve that
  is running keeps the `BroadcastEphemeris`, `SsrCorrectionStore` or
  `SbasCorrectionStore` it started with when another thread changes it; later
  calls see the change. A change from a callback of a call that reads the
  ephemeris raises `RuntimeError`, as before.
- The text of the `SolveError` of a nonlinear fit that ends because a cost, the
  gradient, a sum of squared parameters or another number inside a step is beyond the
  range of binary64 says so. Residuals or parameters above about `1e154` have squares
  beyond that range, higher powers inside a step can leave it earlier, and such a fit
  can be refused although its minimum is in range.
- Each `os.fork` waits up to 0.3 s for the long calls of other threads to end, so
  starting a pool of four processes by forking can take 1.2 s longer beside a
  longer call. Long calls that start meanwhile wait up to 0.3 s for the fork.
  Other Python threads keep running, except those that need a lock that another
  fork hook holds, such as that of `logging` in `logging.getLogger` when `logging`
  was imported after `sidereon`. Signal handlers run during the wait; an
  exception from one, such as `KeyboardInterrupt`, ends the wait and is raised
  when `os.fork` has returned. As before, Python ignores an exception that
  reaches a hook of `os.register_at_fork` written in Python, such as that of
  `logging`, during the fork itself. The exception of a signal that arrives in the
  wait is raised after all hooks, which run to their end.
- The wait is there because the engine builds some tables on first use, such as
  the index of an SP3 product, and a child that is forked while another thread
  builds one hangs when it needs that table. A child can still hang this way when
  a long call builds a table at the moment of the fork: after the 0.3 s, after an
  exception from a signal handler has ended the wait, or when C code forks
  without `os.fork`. As in 4.6.0, a child also hangs in a call that works in
  parallel, such as `propagate_batch` or `solve_spp_batch` with `parallel=True`,
  when the parent made such a call before the fork. The `spawn` start method of
  `multiprocessing` avoids both.
- A daemon thread that is inside a long call, such as `solve_spp_batch`, or in a
  call that raises, when the interpreter exits no longer crashes the process on
  Linux with Python before 3.14. A crash is still possible while the call runs
  Python code, such as a callback, or reports an argument of a wrong type.
- Apparent-disc penumbra and annular occultation use the engine's revised
  two-disc overlap calculation. Lighting, shadow fractions and solar
  radiation pressure values can change in these geometries.
- Relative positioning includes BeiDou PRNs 47–63. `RTKLIB_MAXSAT` increases
  from 204 to 221, adding 17 ambiguity entries per carrier in the filter
  state and covariance.
- TLE assumed-decimal decoding of `B*` and the second mean-motion derivative
  scales with `libm::pow`, shifting exponent `-5` by 1 ULP and changing
  decoded values and dependent SGP4 propagations across `Tle`,
  `parse_tle_file`, `TleElements.to_element_set`, `Omm.from_tle`, and
  `Omm.to_satellite`.
- SGP4 element-set bridges and propagators (`Tle`, `parse_tle_file`,
  `propagate_batch`, `TleElements.to_element_set`, `Omm.from_tle`,
  `Omm.to_satellite`, and TCA screening) refuse non-SGP4 `ephemeris_type`
  values outside blank, `0`, or `2` (including `4` for SGP4-XP) with a typed
  error instead of silently propagating them.
- Post-decay rebound states are refused in `Tle.propagate_with_decay_latch`,
  `Tle.find_passes`, `Tle.visibility_series`, `Tle.look_angles`, coverage
  functions, `find_tca_candidates`, `find_tca_conjunctions`, and catalog TCA
  screening, while `Tle.propagate` keeps the reference SGP4 output unchanged.
- BeiDou ionosphere-free broadcast SPP (positions, clocks, residuals,
  covariances, static solutions, PPP initialization, DGNSS/SBAS/SSR
  differential code corrections, and scenario transcripts) accounts for the
  B3I broadcast clock datum and configured BeiDou carrier. Precise SP3 clocks
  with broadcast context retain their product clock datum, and exact-epoch
  BeiDou broadcast selection in `BroadcastEphemeris` applies the 14 s
  GPST/BDT offset.
- LAMBDA's default search budget increases from 10,000 to 1,000,000
  iterations in `lambda_ils_search` and `RtklibRelpos`, allowing larger
  ambiguity sets to fix where they previously failed or remained float.
- `RtklibRelpos` masks caller-supplied `RelposObservation.lli` values to the
  two standard loss-of-lock bits (`0x03`).
- Gravitational light deflection inside a deflecting body's apparent disk
  follows ERFA 2.0.1's limiter in `observe_body` and almanac apparent-place
  reductions (`seasons`, `moon_phases`, `lunar_solar_eclipses`,
  `planetary_events`, `meridian_transits`, and the split-date `*_jd`
  functions).
- Pre-1972 UTC time-scale conversions in `Instant.from_utc` and `TimeTables`
  keep rubber-second offsets and subseconds separate (evaluating `:60` at day
  fraction `1.0`), and `TimeTables` extends UT1 coverage into 1960–1971 when
  paired with a standard post-1972 leap-second table starting at MJD 41317.
- RINEX `.9999E+09` unknown transmission-time sentinels are treated as
  unknown on `BroadcastRecord` and `BroadcastEphemeris` rather than adding
  `9.999e8` s to the week start (retaining the stated value for writing), and
  GLONASS and SBAS selectors in `BroadcastEphemeris` refuse non-finite query
  epochs.
- `qc_raim_fde_design` computes its global chi-square threshold via
  `chi2_isf` (shifting default thresholds by up to 1 ULP and accepting
  `p_fa <= 5e-17`), and `qc_fde` and `qc_fde_broadcast` admit
  `DegenerateGeometryGdop` to leave-one-out exclusion search.
- Multi-satellite orbit determination (`fit_sp3_precise_orbits`,
  `fit_sp3_ecef_precise_orbits`, `fit_precise_ephemeris_sample_orbits`,
  `fit_precise_ephemeris_state_sample_orbits`, and their `_with_validity`
  variants) deduplicates and orders requested satellite IDs before fitting.
- Existing `GeoidGrid` constructors (`from_egm96_dac`, `from_proj_egm96_gtx`,
  `from_egm2008_raster`, `from_egm2008_raster_window`) attach their published
  `GeoidReference` metadata.
- `sidereon.data.allowed_hosts()` adds `datacenter.iers.org`,
  `hpiers.obspm.fr`, `maia.usno.navy.mil`, and `data.iana.org`.
- `qc_fde_broadcast` places broadcast satellites and selects broadcast records
  at `SppConfig.t_rx_j2000_s` instead of shifting placement to
  `t_rx_second_of_day_s`, and `solve_broadcast`, `solve_with_fallback`,
  `solve_with_placement_pseudoranges`, and `qc_fde_broadcast` retain
  `t_rx_second_of_day_s`'s sub-second fraction when the refined epoch rounds
  back identically to `t_rx_j2000_s`.
- `dgnss_pseudorange_corrections`, `dgnss_apply_corrections`, and `dgnss_solve`
  refuse duplicate base observations or correction entries whose tokens parse
  to the same satellite (including distinct spellings such as `"G05"` and
  `"G5"`) with `ValueError` carrying `DgnssError` `detail`, regardless of input
  order, instead of keeping the last entry.
- `BroadcastEphemeris` (`parse_rinex_nav`, `load_rinex_nav`) retains RINEX 4
  BeiDou-3 CNAV-1/2/3 and NavIC L1 records alongside legacy records; legacy
  records remain the default unless `NavMessagePreference.PREFER_MODERN` or a
  modern BeiDou code (`B1C_DATA`, `B1C_PILOT`, `B2A_DATA`, `B2A_PILOT`,
  `B2B_I`) is configured.
- `BroadcastGroupDelays.beidou_code_delay_m` refuses modern BeiDou CNAV-only
  signals (`B1C_DATA`, `B1C_PILOT`, `B2A_DATA`, `B2A_PILOT`, `B2B_I`) with a
  typed `ValueError`; use `ModernBroadcastRecord.beidou_code_delay_s` for
  modern records or `BroadcastGroupDelays.try_beidou_code_delay_m` for checked
  legacy lookups.
- **Protection levels could be too small.** With several constellations or very
  uneven fault probabilities, `araim`, `araim_with_algorithm`, and
  `araim_detailed` (`AraimAlgorithm.CONSERVATIVE` and
  `AraimAlgorithm.MAAST_AUTOMATIC`) left out fault modes that the EU-US Working
  Group C ARAIM ADD v3.1 algorithm keeps, leaving integrity risk above the
  allocation by up to `3` % and vertical protection levels up to `2` m and
  horizontal levels up to `0.3` m too small; those modes are now kept, and
  levels that were larger than needed tighten by up to `0.05` m.
- `araim`, `araim_with_algorithm`, and `araim_detailed` change the effective
  monitor threshold (`emt_m`) by up to `0.2` m, count second-pass removed modes
  in `p_unmonitored`, and no longer depend on satellite row order (shifting
  `AraimAlgorithm.ADD_FIRST_PASS` levels by less than `0.0001` m).
- **ARAIM results are exact for the given doubles and rounded once.** With
  `AraimAlgorithm.CONSERVATIVE` and `AraimAlgorithm.MAAST_AUTOMATIC`, `vpl_m` is
  the smallest double at which the integrity equation holds, and `hpl_m` is the
  exact root of the sum of squares of both horizontal levels, rounded up. The
  levels of `AraimAlgorithm.ADD_FIRST_PASS` and all other numbers, the priors of
  `enumerate_fault_modes` included, are rounded to the nearest double. Levels for
  budgets that the unmonitored probability or the fault priors almost use up could
  be too small. A level that exists is also found when the fault priors take
  exactly a target or leave far less of it than a double can show.
- An ARAIM solution takes about as long as before for ordinary inputs: tens of
  microseconds for ten satellites, a few milliseconds for several hundred fault
  modes. Levels that lie exactly at the jump of a fault mode, jumps that nearly
  agree, and satellites placed symmetrically take longer, up to about 50 ms with a
  few fault modes, and up to 0.5 s if line-of-sight components or nominal biases
  are below `1e-120` but not zero. Long lists of such modes take up to about ten
  times as long as before, such as 75 ms instead of 27 ms for 4,300 fault modes of
  a symmetric sky. A list of fault modes that no memory can be reserved for raises
  `ValueError` (`numerical_failure`); a system that promises more memory than it
  has can still end the process.
- ARAIM has one rule for ties in the second pass. Where the level of an axis is
  the point at which the tail of a fault mode jumps from 1 to 1/2, the mode counts
  1/2 there. A mode whose tails add up to exactly 1 is removed.
- `araim`, `araim_with_algorithm`, and `araim_detailed` refuse range sigmas
  outside `1e-30` to `1e30` m, sigma ratios across the geometry above `1e15`,
  nominal biases above `1e30` m, nonzero probabilities below `1e-100`, and
  allocations with both `phmi_vert` and `phmi_hor` zero with `ValueError`
  carrying `AraimError` `detail` (`invalid_ism` or `invalid_allocation`), and
  accept zero `pfa_vert` or `pfa_hor` on an active axis when no fault modes are
  monitored. `enumerate_fault_modes` refuses out-of-range ISM sigmas, biases,
  and fault probabilities (`invalid_ism`) and invalid `p_threshold_unmonitored`
  (`invalid_allocation`). `reliability_araim` refuses per-row effective range
  sigmas outside `[1e-30, 1e30]` m (or accuracy sigma above integrity sigma)
  with `invalid_ism` and invalid `ReliabilityOptions` with `invalid_allocation`.
- `cw_stm` and `cw_propagate` evaluate the closed-form Hill / Clohessy-Wiltshire
  equations without small-angle, near-root, or large-phase cancellation. Across
  LEO through GEO orbits from one second to one year, `cw_stm` changes by up to
  `7e-13` relative in matrix norm (`5e-8` on non-root entries) and
  `cw_propagate` changes by up to `2e-11` relative in position norm (`4e-12` in
  velocity norm), returning the exact state at zero elapsed time and raising
  `ValueError` on overflowing states.
- Site-wise VMF1 mapping (`MappingModel.vmf1`, `tropo_mapping_factors`,
  `tropo_mapping_at_rtklib_epoch`, `predict_with_media`,
  `predict_batch_with_media`, `emission_media_batch_at_j2000_s`, and PPP
  troposphere paths using VMF1) returns the exact value of the published VMF1
  equations for the given doubles and epoch, rounded once. For `ah` up to
  `0.0014`, `aw` up to `0.0012` and elevations from 3 to 90 degrees, hydrostatic
  mapping factors change by up to `6e-10` relative (`9e-9` absolute) and wet
  mapping factors by up to `2e-9` relative (`3e-8` absolute). Coefficients near
  the end of the binary64 range give the finite value of the continued fraction
  instead of `0.0`. A mapping takes about 0.4 microseconds instead of 0.05.
- `shapiro_wilk` returns the exact `statistic` and `p_value` of the published
  Shapiro-Wilk equations for the given sample, each rounded once. For ordinary
  residual samples of size 3 to 6000, `statistic` changes by up to `7e-9` and
  `p_value` by up to `2e-6`. Scaling a sample with a power of two, reversing it
  or changing its sign does not change a bit. A sample of three with two equal
  values gives exactly `0.75` and `0.0`. A call takes about 3.3 times as long as
  before for three to five values, 1.7 times for 100 and 1.1 times from 500 on.
- `RtcmSsrVtecMessage.evaluate` returns the exact value of the equations of IGS
  SSR Format Version 1.00, section 4.5.1, for the given doubles, rounded once,
  in every output. In 570,000 random cases with receivers on the ground,
  satellites above 5 degrees of elevation, pierce points up to 85 degrees of
  latitude and one layer of degree 4 to 16, 99.9% of the angles change by less
  than `2e-13` rad. With coefficients other than the constant term up to 5 TECU,
  99.9% of the changes are below `4e-10` TECU for VTEC, `7e-10` TECU for STEC
  and `2e-10` m for the delay. Single cases change more: up to `1e-10` rad,
  `4e-7` TECU and `1e-7` m were seen. Next to the poles, the horizon or a layer,
  and for extreme inputs, the changes are larger. With positive STEC, a
  frequency whose square overflows while the delay underflows to zero returns a
  delay of `0.0` m instead of raising.
- `nequick_g_stec_tecu` and `nequick_g_delay_m` (and SPP/positioning, FDE,
  static, Doppler, and loosely coupled fusion calls using
  `GalileoIonosphereModel.NEQUICK_G` or `SppConfig.galileo_nequick`) give the
  exact value of the published Galileo Open Service NeQuick-G equations for the
  given doubles, rounded once. Across 12,000 rays from the ground to satellites
  slant TEC changes by up to `4e-7` TECU, and 99% of them change by less than
  `7e-12` TECU (`2e-12` m on E1). Wrong delays for a receiver at a pole are
  fixed, by up to `500` TECU (`80` m on E1). One ray takes about 0.6 ms instead
  of 0.1 ms; `NequickGArithmetic.FAST` keeps the speed. A solve keeps its delays
  until it ends and evaluates a ray that it needs again only once, as long as it
  has at most 114,688 different rays; the two tables take at most 15 MB each.
  Rays with very large finite longitudes and unobstructed limb rays between two
  high points, which were refused, are accepted. A ray that dips below the
  reference sphere between two points at its surface is refused, and so is a ray
  from height 0 to a satellite that is below the horizon only by rounding, where
  4.6.0 returned a slant TEC.
- `atmosphere_density` and NRLMSISE-00 drag (`DragForce`, `SourcedDragForce`,
  `estimate_decay`, `estimate_decay_with_context`, and
  `estimate_decay_with_source_and_context`) give the results of the NRL Fortran
  source of the model bit for bit. At exactly 200 km altitude helium gets its
  turbopause and chemistry correction, which changes the total mass density by
  up to `2e-6` relative. At other altitudes, with an explicit `lst`, results
  are unchanged. The local solar time derived when `lst` is omitted no longer
  loses digits near midnight: densities change by up to `3e-14` relative, and
  by up to `1e-7` right at local midnight. Drag and decay results change
  accordingly.
- `atmosphere_density` refuses `doy` outside `1..=366` and `g_lat_deg` outside
  `-90..=90` with `SolveError` carrying structured `AtmosphereError` `detail`,
  and gives a result for an `ap` above about 590 below 62.5 km altitude, which
  it refused before.
- `solve_kepler`, `mean_to_eccentric`, `mean_to_true`, `eccentric_to_mean`,
  `eccentric_to_true`, `true_to_eccentric`, `true_to_mean`, and
  `propagate_kepler` return the double nearest to the exact result, also near
  the parabola, at large angles, and near the asymptote of an open orbit. On
  realistic inputs `solve_kepler` and `mean_to_eccentric` change by up to
  `2e-10` rad for ellipses and `2e-7` relative for open orbits, the other
  conversions by up to `3e-14` rad, and `propagate_kepler` by up to `2e-13` rad.
  `KeplerSolution.iterations` is still the count of iterations until
  convergence, and `0` for parabolic and exactly circular orbits, but the count
  itself can differ because the starting values and steps differ:
  `solve_kepler(0.0, 1.5)` takes 1 iteration where it took 6. An orbit with an
  eccentricity above zero and up to `1e-10`, which gave `0`, has a count.
- `true_to_eccentric`, `true_to_mean`, `propagate_kepler`, and `coe2eq` accept
  every true anomaly of an open orbit up to the last double before the
  asymptote, where 4.6.0 lost digits and refused the last few doubles. At or
  beyond the asymptote they raise `ValueError`; the double nearest to `pi`
  counts as the asymptote of a parabola.
- `rv2coe`, `coe2rv`, and `ClassicalElements` no longer lose digits on
  near-circular, near-equatorial, and near-parabolic orbits. On realistic orbits
  `rv2coe` changes by up to `2e-8` rad in angles, `3e-14` relative in `a`, and
  `2e-15` relative in `p`, `coe2rv` by up to `4e-15` relative in position, and
  `mean_motion_from_state` in the last bits. `ClassicalElements.a` is `nan` when
  `p` or `ecc` is outside the accepted range.
- `rv2coe` returns an infinite `a` only for an orbital energy of exactly zero,
  where it did for every energy within `1e-10` km^2/s^2 of zero.
  `mean_motion_from_state` therefore accepts the ellipses among these states.
- Two-body conversions accept some inputs that 4.6.0 refused:
  - `rv2coe`, `rv2eq`, `rv2mee`, and `mean_motion_from_state` accept positions
    from `1e-9` km, where the limit was `1e-8` km, and every angular momentum of
    position and velocity more than `1e-15` rad away from one line, where it had to
    reach `1e-8` km^2/s.
  - `rv2eq` and `rv2mee` accept states for which 4.6.0 lost `a` or `raan` on the
    way. `rv2eq` accepts open orbits next to the asymptote.
  - `coe2mee` no longer reads `a`. `propagate_kepler` accepts circular and
    equatorial elements built with `ClassicalElements(...)`.
- Two-body conversions refuse some inputs that 4.6.0 accepted, with `ValueError`:
  - `coe2rv`, `coe2eq`, and `coe2mee` refuse a circular orbit type with an
    eccentricity of `1e-10` or more.
  - `coe2rv` and `coe2mee` refuse a negative eccentricity. `coe2eq` refused it
    already, and does so for circular orbit types too.
  - `coe2eq` and `coe2mee` refuse an inclination that does not fit the orbit type
    or lies outside `[0, pi]`, and `propagate_kepler` one that lies `1e-10` rad or
    more outside `[0, pi]`. `coe2eq` refuses an `a` whose sign does not fit the
    eccentricity.
  - `coe2mee` and `mee2coe` refuse open orbits at or beyond the asymptote.
    `coe2rv` and `mee2rv` refuse them too, and parabolas within `1e-15` rad of
    it, where `1 + ecc * cos(nu)` is below `5e-31`; 4.6.0 returned `nan`.
- Pass searches refuse more than `1e8` sampling steps with "too many samples",
  where they could run without end: `Tle.find_passes`, `Tle.visibility_series`,
  `find_exact_passes`, and `Constellation.exact_passes` raise `SolveError`,
  `Constellation.passes` returns no pass for the satellite, and the `*_detailed`
  forms report the error in the row of the satellite. `Tle.find_passes` accepts
  searches below that limit that it refused before, such as 9 days in steps of 0.7
  s.
- `rv2eq`, `eq2rv`, `rv2mee`, `mee2rv`, `coe2eq`, `eq2coe`, `coe2mee`, and
  `mee2coe` keep their digits at large longitudes and on near-circular,
  near-parabolic, and hyperbolic orbits. On realistic orbits `rv2eq` and
  `rv2mee` change by up to `6e-10` rad in longitude and `7e-9` in the
  inclination components, `eq2rv` and `mee2rv` by up to `2e-10` relative, and
  the conversions between element sets by up to `2e-10` rad. `eq2coe` takes
  `arglat` and `truelon` of a circular orbit from the true longitude instead of
  the mean longitude, and the hyperbolic mean longitude of `rv2eq` and `coe2eq`
  no longer has an offset of `2*pi` when `raan + argp >= 2*pi`. `eq2coe`,
  `eq2rv`, `mee2coe`, and `mee2rv` refuse elements at the singular inclination
  of their retrograde factor, as the other conversions do.
- `gibbs`, `hgibbs`, and `gauss_angles` return, in every output, the double
  nearest to the exact value of the published equations for the given inputs. On
  arcs of 20 seconds to 50 minutes between orbits of 6,600 to 50,000 km, the
  median change of the velocity is `6e-14` relative for `gibbs`, `8e-15` for
  `hgibbs`, and `3e-11` for `gauss_angles`, and the median change of the
  position of `gauss_angles` is `3e-13`. Short arcs change more: up to `4e-9`
  relative was seen for `gibbs`. Inputs next to the 5 degree limit of `gibbs`
  and `hgibbs` or to the line-of-sight limit of `gauss_angles` can change
  between accepted and refused. `gauss_angles` accepts orbits beyond
  geostationary altitude, observations in any order, and arcs shorter than a
  kilometer. `gibbs` refuses two positions on the same ray and near-straight
  orbits with `SolveError` (`orbit_not_possible`).
- `lambert_battin` returns the exact solution of the transfer: every velocity
  component is the exact value for the given doubles, rounded once. On random
  transfers between radii of 6,600 and 45,000 km, velocities change by up to 4%
  without a complete revolution (by `2e-5` relative in the median) and by up to
  `3e-8` relative with one to five. Fast hyperbolic transfers, which 4.6.0 could
  get entirely wrong, change by more. Next to the least time for a revolution
  count, some transfers that were refused are solved, and some that do not exist
  are refused. Parallel positions raise `SolveError`, and a 180-degree transfer
  takes its plane from `v1`. The size of `v1` is checked only for a 180-degree
  transfer, the only one that uses it.
- The two-body, initial-orbit, and Lambert calls above refuse inputs far beyond
  any physical orbit with the errors they already raise (`ValueError`, or
  `SolveError` for `gibbs`, `hgibbs`, `gauss_angles`, and `lambert_battin`). The
  documentation of each call states its range. Negligible vector components and
  angles count as zero, and a position nearly parallel to the velocity is
  refused.
- `fit_tle` and the precise orbit fits (`fit_sp3_precise_orbit`,
  `fit_sp3_precise_orbits`, and their variants) start from initial states of the
  revised conversions, so fitted elements and states can change in the last
  digits.

### Fixed

- **ARAIM could use a set of satellites that gives no position.** When the
  satellites that remain without one fault mode all lie on one cone, for example at
  one elevation, they do not determine a position. Rounding decided whether
  `araim`, `araim_with_algorithm`, and `araim_detailed` noticed this. With seven
  satellites, six of them at the same elevation, they returned a horizontal level
  of 18.4 m and a vertical level of 27.5 m as available, although no level exists.
  The result is now unavailable with infinite levels. A fault mode is monitorable
  when the line-of-sight components of the remaining satellites, taken per receiver
  clock, differ from their mean by more than `2^-46` (root sum of squares) along
  every direction. Levels for satellites close to one cone were too small as well.
- `observe`, `observe_broadcast`, and `observe_batch` default to
  `light_time=True`, the engine's default. With the previous default
  (`light_time=False`) the satellite was evaluated at the receive time instead
  of the transmit time, and the default `sagnac=True` had no effect. At the
  GRG0MGXFIN 2020-06-24 test epoch the geometric range of the GPS satellites
  above the horizon changes by up to 74 m (2.2 m for G10); pass
  `light_time=False` for the previous result.
- `propagate_covariance`, `find_tca_conjunctions_with_propagated_covariance`,
  and `screen_tca_conjunctions_with_propagated_covariance` run Dormand-Prince
  5(4) when `integrator=Integrator.DP54` is passed, using `rel_tol` and
  `initial_step_s`. They ran the automatic Dormand-Prince 8(5,3) method, which
  ignores both, for every call. Omitting `integrator` keeps the automatic
  method and its results. For a 7000 km orbit with J2 over 120 s the explicit
  DP54 position moves by 7.5e-10 km and the covariance diagonal by 2.7e-8
  relative; the TCA encounter-plane sigmas of the test conjunctions move by up
  to 8.2e-10 relative.
- IONEX batch requests accept the receiver's ellipsoidal height. The default
  remains zero metres.
- Standalone Niell troposphere evaluations build exact integer-nanosecond
  GPST instants for post-1972 UTC stamps (retaining the split-JD fallback
  before 1972) and accept UTC observations across the Julian day boundary.
- Split `JulianDate` values returned by `Instant` and `ResolvedTimeScales`
  carry whole days whenever the scale fraction leaves `[-1, 1]`, keeping
  `tt_jd_split`, `ut1_jd_split`, and `tdb_jd_split` valid across the daily
  `11:58:51`–`11:59:22` UTC boundary.
- Timezone-aware `datetime` inputs to `sidereon.data` catalog helpers
  (`published_issue_age`, `ops_ultra_sp3`, `fetch_ionex`, SP3 fetch helpers,
  and date-accepting product builders) convert non-UTC offsets to UTC instead
  of reading wall-clock fields.
- `BroadcastGroupDelays.beidou` and `BroadcastGroupDelays.beidou_code_delay_m`
  refuse non-finite group delays and metre conversions that overflow to
  infinity with a typed `ValueError`.
- `Ionex.slant_delay_at_instant`, `Ionex.slant_delay_at_instant_with_policy`,
  `Ionex.slant_delays_at_instants_batch_results`,
  `ionex_slant_delay_at_instant`, `ionex_slant_delay_at_instant_with_policy`,
  and `ionex_slant_delay_results_at_instants` convert fractional-second
  split-Julian-date `ClockInstant` queries through exact split seconds instead
  of collapsing through a single binary64 J2000 second.
- Large opposite-sign split Julian dates no longer trigger unbounded search
  loops in `Sp3` interpolation, `tropo_mapping_factors`, `tropo_slant_delay`,
  `ionosphere_delay_klobuchar`, and `Ionex` instant queries.
- `TimeTables.from_scale` accepts valid labels at the start of year `0000` in
  `TimeScale.TAI`, `TimeScale.TT`, and `TimeScale.TDB`, and evaluates pre-1972
  TAI-to-UTC lookups on split dates so TT no longer jumps before the
  1961-08-01 and 1968-02-01 negative UTC steps.
- `score_orbit`, `score_orbit_with_earth_orientation`, and
  `score_orbit_with_hermite_reference` resolve split-Julian-date UTC or
  GLONASST epochs within half an ULP of `60.0` s before a positive leap second
  to `23:59:60.0` UTC instead of jumping forward to the following midnight.
- `smooth_code` evaluates `L - L_prev` in exact rational arithmetic when
  `phase_meters` overflows binary64, recovering finite Hatch-smoothed code for
  window `n = 1` and finite phase changes.
- `closed_form_initial_guess` and `locate_source` scale ToA/TDOA residual sums
  by a power of two when `sse / count` is not normal and compute overflow-safe
  scaled travel times for extreme sensor coordinates.
- `locate_source` refuses a solution whose cost, optimality, condition number, or
  GDOP is beyond the range of binary64 with `SourceLocalizationError`.
- `periodicity_strength` and `periodicity_strength_with_sample_interval` take
  memory only for the phase bins that hold samples. 4.6.0 allocated every bin of a
  period, so a period of very many sample intervals raised `PanicException` or
  ended the process. Where a sum, median, spread or residual of samples near the
  largest binary64 value is beyond the range of binary64, the whole score is
  computed with 53 bits and an unbounded exponent range; 4.6.0 could return NaN, a
  wrong score or an error there. All other scores are unchanged.
- `sidereal_filter` refuses a period of more than `2^32` sample intervals, and one
  for whose phase bins the allocator refuses the memory, with `ValueError`, where
  4.6.0 raised `PanicException` or ended the process. Where the system grants more
  memory than it can provide, a long period below that limit can still end the
  process. The mean of samples whose sum is beyond the range of binary64 is the
  exact mean rounded once. `SiderealTemplateMethod.robust_mad` rejects outliers,
  and `SiderealTemplateMethod.ewma` forms its template, also where a difference of
  two samples is beyond that range. A series with a filtered sample beyond it is
  refused. 4.6.0 returned infinite, NaN or, with `robust_mad`, wrong finite values
  in such cases.
- `mad_spread` gives the spread of samples of about `1e307` and more also where a sum
  or a deviation is beyond the range of binary64, and refuses a spread that is itself
  beyond it with `PrimitiveError`, where 4.6.0 could return infinity.
  `ewma_update` and `ewma_update_power_of_two` give the exact update rounded once
  where the difference of their arguments is beyond the range, where 4.6.0 returned
  an infinite or NaN value.
- `SbasIonoGrid.slant_delay_m` returns `None` for a delay beyond the range of
  binary64, where 4.6.0 returned an infinite one. A delay within that range is
  returned also where a squared frequency ratio or a sum is beyond it, such as a zero
  delay at `4e-148` Hz, where 4.6.0 returned a NaN or infinite delay. The new
  `slant_variance_m2` and `slant_variance_do229_m2` do the same for the variance.
- `spp_inputs_from_rinex_obs` and `solve_spp_from_rinex_obs` roll receive-time
  civil labels whose exact second rounds to `60.0` onto the start of the next
  minute instead of refusing them with `undefined_receive_time`.
- `spp_inputs_from_rtcm_msm` falls back to the next preferred signal code when
  a higher-priority cell carries an invalid or missing pseudorange.
- `dgnss_solve` refuses solutions whose doubled differential covariance or
  baseline vector overflows binary64 and computes `baseline_m` with overflow-
  and underflow-safe nested `hypot`.
- `spp_residual_rms_m` scales subnormal or extreme finite residual sums by a
  power of two instead of underflowing to `0.0` or overflowing.
- SPK Type 21 evaluation (`Spk.state`, `Spk.state_in_frame`,
  `SpkKernels.state`, and `SpkKernels.state_in_frame`) recovers exact finite
  states in rational arithmetic when binary64 intermediates overflow, leaving
  previously finite results unchanged.
- `sp3_orbit_events` raises `SatelliteEventError`
  (`detail["kind"] == "gap_fit_options"`, with the cause in `detail["source"]`)
  for `GapFitOptions.fit` that no samples can be fitted with, such as a
  space-weather table without drag, a tide force without a body-fixed frame
  provider, or `min_ledger_samples=0`, with or without a gap in the series.
  Every gap ended as `UntestedReason.FIT_FAILED` before, and a maneuver in it was
  not reported. A fit that fails on the samples of one gap still lists that gap
  with `FIT_FAILED`.
- `sp3_orbit_events` refuses non-finite or non-positive `cond_cutoff` and
  `gdop_cutoff` in `GapFitOptions.fit.geometry_thresholds` with
  `SatelliteEventError` (`detail["kind"] == "invalid_option"`), and
  `reliability_araim` attaches structured `AraimError` `detail` to its
  `ValueError` refusals.

## [4.6.0] - 2026-12-19

### Added

- Satellite metadata SINEX parsing and dated constellation lookup:
  `parse_sat_metadata`, `load_sat_metadata`, `SatelliteMetadata`, `Svn`,
  `MetadataEpoch`, `Validity`, `Technique`, `SinexHeader`,
  `SatelliteIdentifier`, `PrnAssignment`, `OrbitalSlot`, `FrequencyChannel`,
  `SatelliteMass`, `CenterOfMass`, `Eccentricity`, `TransmitPower`, `RawBlock`,
  `PrnReassignment`, `SatelliteIdentity`, `SatMetadataError`,
  `SatMetadataSource`, `DatedRecord`, `DatedCatalog`, `dated_records`,
  `from_sat_metadata_at`, and `merge_sat_metadata_at`.
- Broadcast ephemeris fitting and quantization for GPS LNAV and CNAV:
  `fit_broadcast_ephemeris`, `broadcast_record_fit_accuracy`,
  `quantize_broadcast_record`, `BroadcastFitMessage`, `BroadcastFitOptions`,
  `BroadcastFitAccuracy`, `BroadcastFitSolution`, `BroadcastFit`,
  `BroadcastFitError`, `BroadcastQuantizeError`, `GPS_CNAV_A_REF_M`, and
  `GPS_CNAV_OMEGA_DOT_REF_SEMICIRCLES_S`.
- Orbit eclipse seasons and GNSS yaw-turn seasons: `season_geometry`,
  `eclipse_seasons`, `gnss_turn_seasons`, `constellation_seasons_serial`,
  `constellation_seasons_parallel`, `yaw_rate_beta_limit_rad`,
  `gnss_turn_limits`, `SeasonError`, `EclipseSeasonLimit`, `SeasonOptions`,
  `SeasonSpan`, `ShadowPass`, `EclipseSeason`, `SeasonGeometry`, `BetaLimit`,
  `TurnLimit`, `GnssTurnLimits`, `YawTurnSeason`, `GnssTurnSeasons`, and
  `SatelliteSeasons`.
- Ephemeris prediction quality and continuity assessment over receiver grids:
  `assess_prediction`, `prediction_continuity`, `PredictionQualityError`,
  `ComparedSource`, `PredictionSpan`, `ReceiverGrid`,
  `PredictionQualityOptions`, `LineOfSightErrorStats`,
  `PredictionEpochQuality`, `PredictionCoverage`, `SatellitePredictionQuality`,
  `PredictionQualityReport`, `PredictionContinuity`,
  `PredictionContinuityReport`, `MAX_SPAN_EPOCHS`,
  `DEFAULT_GRID_LATITUDE_BANDS`, `DEFAULT_GRID_LONGITUDES`, and
  `MAX_GRID_RECEIVERS`.
- Satellite maneuver and clock-jump detection, event-free arc splitting, and
  post-event broadcast seeding: `sp3_orbit_events`, `sp3_clock_events`,
  `clock_series_jumps`, `broadcast_events`, `post_event_broadcast_seed`,
  `SatelliteEventError`, `SatelliteEventKind`, `UntestedReason`, `FitTarget`,
  `SatelliteSelection`, `BroadcastIssue`, `EventEvidence`, `EventSize`,
  `ClockSample`, `GapFitOptions`, `Sp3OrbitEventOptions`, `ClockJumpOptions`,
  `BroadcastEventOptions`, `SatelliteEvent`, `UntestedInterval`,
  `EventFreeArc`, `SatelliteTimeline`, `SatelliteEventReport`, and
  `PostEventSeed`.
- `try_position_optional_clock_selected_at_j2000_s` returning
  `PositionOptionalClock` on `Sp3`, `PreciseEphemerisInterpolant`,
  `PreciseInterpolantArtifact`, `Sp3Selection`, `BroadcastEphemeris`,
  `SbasCorrectedEphemeris`, and `SsrCorrectedEphemeris`.
- Galileo High Accuracy Service (HAS) MT1 decoding, encoding, validation, and
  SSR store ingestion: `HasMt1Header`, `HasGnssMask`, `HasMaskBlock`,
  `HasOrbitCorrection`, `HasOrbitBlock`, `HasClockSystem`,
  `HasClockCorrection`, `HasClockBlock`, `HasCodeBias`, `HasCodeBiasBlock`,
  `HasPhaseBiasConversion`, `HasPhaseBias`, `HasPhaseBiasBlock`,
  `HasMt1Context`, `HasMt1Message`, `has_mt1_reference_j2000_s`,
  `has_validity_interval_s`, `dcm_multiplier`, `HAS_ORBIT_RADIAL_INVALID`,
  `HAS_ORBIT_ALONG_CROSS_INVALID`, `HAS_CLOCK_INVALID`,
  `HAS_CLOCK_DO_NOT_USE`, `HAS_CODE_BIAS_INVALID`, `HAS_PHASE_BIAS_INVALID`,
  `ActiveProvenanceStatus`, `HasCodeBiasIngestionRecord`,
  `HasPhaseBiasIngestionRecord`, `HasIngestionReport`,
  `SsrCorrectionStore.ingest_has_mt1`, and
  `SsrCorrectionStore.ingest_has_mt1_with_report`.
- Engine frame, integrity, tolerance, and orbit-determination additions:
  `FrameValueError`, `ItrfPositionM`, `ItrfVelocityMS`, `geodetic_to_itrf`,
  `itrf_to_geodetic`, `geocentric_up`, `geocentric_east`,
  `geocentric_neu_basis`; `IntegrityError`, `ErrorEllipse2`,
  `error_ellipse_2x2_unit`, `metric_sigma`, `metric_cross`, `erfc_inv`,
  `normal_q`, `normal_q_inv`; the numerical tolerance constants
  (`PIVOT_EPSILON`, `FREQUENCY_MATCH_EPS_HZ`, `FREQUENCY_DENOMINATOR_EPS_HZ`,
  `WHOLE_SECOND_EPS_S`, `ECCENTRICITY_ZERO_EPS`, `VECTOR_NORM_ZERO_EPS`,
  `YAW_SINGULARITY_EPS_RAD`, `GLONASS_TIME_EPS_S`, `DOPPLER_GRID_EDGE_EPS_HZ`,
  `SBAS_IGP_COORD_EPS_DEG`, `PPP_FREQUENCY_REL_EPS`,
  `PPP_FREQUENCY_ABS_EPS_HZ`, `LAMBDA_REDUCTION_EPS`,
  `REDUCED_ORBIT_SOLVER_TOL`, `REDUCED_ORBIT_KEPLER_STEP_EPS_RAD`);
  `Ut1ProviderRole`, `PreciseEphemerisStateSample`,
  `OrientedPreciseEphemerisStateSample`, `Sp3.precise_ephemeris_state_samples`,
  optional `orientation_provider` on `fit_sp3_ecef_precise_orbit`,
  `fit_sp3_ecef_precise_orbits`, and `fit_all_sp3_ecef_precise_orbits`, and the
  validity, initial-state, multi-satellite, and state-sample
  orbit-determination fit helpers (`fit_sp3_precise_orbit_with_validity`,
  `fit_sp3_precise_orbit_with_initial_state`,
  `fit_sp3_precise_orbit_with_initial_state_with_validity`,
  `fit_sp3_precise_orbits`, `fit_sp3_precise_orbits_with_validity`,
  `fit_all_sp3_precise_orbits`, `fit_all_sp3_precise_orbits_with_validity`,
  `fit_sp3_ecef_precise_orbit_with_validity`,
  `fit_sp3_ecef_precise_orbits_with_validity`,
  `fit_all_sp3_ecef_precise_orbits_with_validity`,
  `fit_precise_ephemeris_sample_orbit_with_validity`,
  `fit_precise_ephemeris_sample_orbit_with_initial_state`,
  `fit_precise_ephemeris_sample_orbit_with_initial_state_with_validity`,
  `fit_precise_ephemeris_sample_orbits`,
  `fit_precise_ephemeris_sample_orbits_with_validity`,
  `fit_precise_ephemeris_state_sample_orbit`,
  `fit_precise_ephemeris_state_sample_orbit_with_validity`,
  `fit_precise_ephemeris_state_sample_orbits`, and
  `fit_precise_ephemeris_state_sample_orbits_with_validity`).
- Positioning configuration, quality classification, and RTK arc options:
  optional `beidou_klobuchar` and `sbas_iono` on `SppConfig`;
  `SolutionValidationOptions` plus `min_plausible_radius_m`,
  `max_plausible_radius_m`, `max_converged_residual_rms_m`, and `validation`
  keyword options on `qc_fde`, `qc_fde_broadcast`, `fde_broadcast`,
  `solve_spp_robust_fde`, and `spp_robust_fde_driver`;
  `GeometryQualityThresholds`, `GeometryQuality.classify`, and
  `classify_geometry_quality`; support for `PreciseEphemerisInterpolant`,
  `PreciseInterpolantArtifact`, `BroadcastEphemeris`,
  `SbasCorrectedEphemeris`, and `SsrCorrectedEphemeris` alongside `Sp3` in
  `solve_ppp_auto_init_float`, `solve_ppp_auto_init_fixed`,
  `solve_ppp_auto_init_float_with_strategy`, and
  `solve_ppp_auto_init_fixed_with_strategy`; `ReceiverAntennaCalibration`,
  `ReceiverAntennaCorrections`, and `receiver_antenna_corrections` on
  `RtkArcUpdateOptions` for sequential and static RTK arcs; and
  `RtkStaticArcConfig` support returning `RtkWideLaneFixedStaticArcSolution` in
  `solve_wide_lane_fixed_rtk_arc`.

### Changed

- Use the published engine crates `sidereon` 4.6.0, `sidereon-core` 4.6.0, and
  `trust-region-least-squares` 0.13.1.
- Two outputs contain the engine version and change with 4.6.0 for identical
  inputs: the scenario results (the engine version and, through it, the
  determinism fingerprint), and the default NTRIP `User-Agent`, now
  `sidereon/4.6.0`.

### Fixed

- Annotate `ObservabilityTier` variant attributes in
  `python/sidereon/__init__.pyi` with the enclosing class type so static type
  checkers resolve them as `ObservabilityTier` instances.

## [4.5.1] - 2026-12-18

### Changed

- Use the published engine crates `sidereon` 4.5.1, `sidereon-core` 4.5.1, and
  `trust-region-least-squares` 0.13.1.

### Fixed

- Windows builds now evaluate runtime integer powers by repeated
  multiplication rather than calling the C library's `pow`. Previously,
  Windows wheels could differ from Linux and macOS by one or two units in the
  last place per term in zonal gravity and orbit fits that use it, and in the
  last bits of robust-loss fits. Linux and macOS outputs are unchanged.

## [4.5.0] - 2026-12-18

### Added

- `query_time_scale()` on `Sp3`, `PreciseEphemerisInterpolant`,
  `PreciseInterpolantArtifact`, `Sp3Selection`, `BroadcastEphemeris`,
  `SbasCorrectedEphemeris`, and `SsrCorrectedEphemeris` returns the `TimeScale`
  in which the source is queried (or `None`).
- `rinex_spp_receive_time_scale()` on `Sp3` and `BroadcastEphemeris`, plus
  top-level `rinex_spp_receive_time_scale(source, *, broadcast_context=None)`
  reporting the receive-time scale supplied by RINEX SPP assembly.
- `ValueError` exceptions raised by `spp_inputs_from_rinex_obs` and
  `solve_spp_from_rinex_obs` (with `detail["family"] == "RinexSppError"`) now
  report `detail["kind"] == "undefined_receive_time"` (with `epoch_index`,
  `observation_scale`, and `target_scale`) when a RINEX receive epoch has no
  representable label in GPS time or the ephemeris scale.
- Multi-epoch GNSS attitude APIs with cached turn windows:
  `GnssAttitudeProvider` (`law`, `clear_cache`, `attitude`, `evaluation`,
  `attitude_batch`, `evaluation_batch`), `gnss_attitude_batch`,
  `gnss_attitude_batch_with_turn_timing`, and
  `OrekitGnssAttitudeProvider.attitude_batch`. Batch entry points accept Python
  sequences and strided 1D float64 NumPy arrays.
- `OrbitFitEstimator` (`AUTO`, `NORMALIZED_QR`, `TRUST_REGION`, `default()`),
  `TrustRegionSolve` (`NALGEBRA_LU`, `OWNED_GAUSSIAN_FIRST_TIE`, `default()`),
  `OrbitFitOptions.estimator`, `OrbitFitOptions.linear_solve`, and
  `OrbitFitOptions.trust_region(linear_solve=...)` to select automatic
  fallback, normalized QR, or damped finite-difference trust-region orbit
  fitting.
- Split-epoch velocity queries:
  `velocity_selected_at_epoch_query(satellite, epoch, selection_j2000_s)` on
  `Sp3`, `PreciseEphemerisSamples`, `PreciseEphemerisInterpolant`,
  `PreciseInterpolantArtifact`, and `BroadcastEphemeris`;
  `velocity_selected_at_epoch_query(satellite_id, epoch, selection_j2000_s)` on
  `SbasCorrectedEphemeris` and `SsrCorrectedEphemeris`; and
  `BroadcastEphemeris.record_velocity_at_epoch_query(satellite, iode, epoch, selection_epoch)`.

### Changed

- Use the published engine crates `sidereon` 4.5.0, `sidereon-core` 4.5.0, and
  `trust-region-least-squares` 0.13.0.
- Default single-point positioning (`solve_spp`, `solve_spp_exact`,
  `solve_spp_batch`, `solve_spp_batch_exact`, `solve_broadcast`,
  `solve_with_fallback`, `solve_spp_from_rinex_obs`,
  `solve_spp_with_doppler_velocity`, solves built from
  `spp_inputs_from_rtcm_msm`, and dependent validation, fusion, and PPP
  initialization paths) uses RTKLIB demo5 `pntpos` (`estpos`) iteration with
  `satposs` placement for broadcast ephemerides, RTKLIB `valsol` single-clock
  GDOP checking (`<= 30`) on native broadcast and precise placement, pre-update
  DOP reporting, and RTKLIB precise placement (`EPHOPT_PREC`) when solving SP3
  products with broadcast context.
- Without robust reweighting (`config.robust` omitted or `max_outer == 1`),
  `qc_fde_broadcast` and `fde_broadcast` directly use RTKLIB demo5 `estpos` and
  `raim_fde` for the full solve and leave-one-out search.
- `raim_for_solution` under `RaimWeights.solution()` matches the last pre-update
  residuals by satellite ID, whitens them with the current variances, and uses
  RTKLIB `valsol`'s reverse-order dot product.
- `solve_spp_with_doppler_velocity` uses RTKLIB demo5 `estvel` with
  single-precision Doppler, a 1 Hz error model, Earth-rotation terms in
  range-rate residuals, and split-epoch satellite velocities (also inherited by
  engine Doppler solves across broadcast, SP3, SBAS, and SSR sources).
- RINEX SPP assembly (`spp_inputs_from_rinex_obs` and helpers built on it)
  converts receive epochs whose observation time system differs from GPS time
  or the ephemeris scale into GPS time for broadcast, ionosphere, and seasonal
  model arguments and into the source's query scale for ephemeris queries,
  while keeping each row's `epoch` label in the observation file's own scale.
  `RinexSppEpochInputs.exact_receive_epoch` returns `None` when scale
  conversion moves by non-integer seconds (such as TT, TDB, TCG, or TCB).
- Single-epoch unweighted non-robust `solve_static` with `BroadcastEphemeris`
  uses `estpos` and RTKLIB's GDOP check; multi-epoch `solve_static` uses
  SciPy 1.18.0 dense trust-region reflective iteration with netlib built
  without FMA contraction, SVD-based unweighted GDOP, and `lstsq`/thin-SVD
  settling. The default trust-region stage of SPP and FDE (`qc_fde`,
  `qc_fde_broadcast`, `fde_broadcast`, and `solve_spp_robust_fde`) uses the
  same non-contracted netlib arithmetic.
- `locate_source`, `closed_form_initial_guess`, `chan_ho_initial_guess`,
  `source_dop`, and `source_crlb` follow SciPy 1.18.0 `least_squares` with
  Jacobian column scaling, non-contracted netlib arithmetic,
  bounding-box-midpoint seed scoring, and column-scaled SVD rank tests.
- `dgnss_solve` and `solve_static_reference_station_rinex` place base codes
  with RTKLIB `satposs` two-step `timeadd` arithmetic; in
  `solve_static_reference_station_rinex`, multi-epoch code mode places rover
  satellites from raw rover codes, carrier baselines use Skyfield 1.54 geodetic
  coordinates and RTKLIB `covenu` covariance rotation, and per-epoch residual
  RMS sums squared residuals pairwise.
- State-only precise orbit fits (`fit_sp3_precise_orbit`,
  `fit_sp3_ecef_precise_orbit`, and `fit_sp3_ecef_precise_orbits`) default to
  Orekit 13.1.10 `BatchLSEstimator` normalized QR with Dormand–Prince 8(5,3)
  and nine-point velocity seeding, falling back to trust-region estimation on
  error. Normalized QR fits use per-sample TDB epochs, retain split TT in drag
  partials, and allow 1 s probe buffering inside available frame and weather
  coverage.
- `encounter_frame`, `encounter_plane_covariance`, and `collision_probability`
  (plus the conjunction probabilities returned by `find_tca_conjunctions`,
  `find_tca_conjunctions_with_propagated_covariance`, `screen_tca_conjunctions`,
  and `screen_tca_conjunctions_with_propagated_covariance`) follow Orekit
  13.1.10 `DefaultEncounterLOF`, Hipparchus 4.0.3 matrix products and
  eigensolver, and Orekit's dispersion-dependent `PcMethod.ALFANO_2005` Simpson
  order. Python conjunction and TCA functions taking `method` keep
  `PcMethod.FOSTER_EQUAL_AREA` as their default.
- `coarse_step_seconds` and `time_tolerance_seconds` now default to `0.0` in
  `find_tca_candidates`, `find_tca_conjunctions`,
  `find_tca_conjunctions_with_propagated_covariance`, `screen_tca_candidates`,
  `screen_tca_conjunctions`, and
  `screen_tca_conjunctions_with_propagated_covariance`, selecting Skyfield 1.54
  TEME range minima (passing a positive `coarse_step_seconds` or
  `time_tolerance_seconds` selects the fixed-step scan, where `0.0` step uses
  `60.0` s and `0.0` tolerance uses `1.0e-3` s).
- `smooth_code` and `smooth_iono_free_code` evaluate Hatch updates with
  Orekit 13.1.10's single-division numerator order.
- `sbas_protection_levels` evaluates weighted gain, ENU projection, covariance,
  and horizontal eigendecomposition matching NumPy 2.5.5 and SciPy 1.18.0 on
  netlib BLAS/LAPACK 3.12.1.
- `spp_inputs_from_rtcm_msm` applies the `RinexSppOptions(satellites=...)`
  allow-list before skipping empty epochs and before checking Galileo NeQuick-G
  coefficients.
- Newly written version 3 mapped SP3 stores
  (`Sp3.precise_interpolant_artifact_bytes` and
  `build_precise_interpolant_artifact_bytes`) for GPS-labelled SP3 products
  with default interpolation use time-scale tag 12 and require a reader newer
  than 4.4.0; earlier stores remain readable.
- SP3 interpolation beside a satellite outage falls back to an earlier complete
  eleven-node run ending within one nominal spacing when the preferred later
  run is too short, affecting interpolants, continuity checks, and observables.
- `ionex_slant_delay`, `ionex_slant_delay_with_policy`,
  `ionex_slant_delay_results`, their `*_at_instant*` variants, and the
  corresponding `Ionex.slant_delay*` methods serve finite delays on carriers
  below ~1.2e-145 Hz; `klobuchar_native` and `ionosphere_delay_klobuchar` match
  RTKLIB's squared-ratio overflow check.
- Time-scale conversions (`Instant`, `ClockInstant`, `utc_to_tai_jd`,
  `tai_to_utc_jd`, `try_find_leap_seconds`), `EarthOrientation`,
  `Iau2006Rotation`, bias queries, and RINEX clock lookups refine leap-second
  handling for UTC and GLONASST (preserving fractional seconds across the +3 h
  shift), custom leap tables, and extreme DUT1, polar-motion, carrier-phase,
  Helmert, covariance, and matrix arithmetic.
- Geometric GNSS attitude avoids querying the preceding half orbit once more
  than 1800 s into the current half orbit.

### Fixed

- Inherited engine fixes for TT-labelled RINEX precise SPP fractional offsets,
  trust-region SPP overflow and underflow recovery, RINEX `TIME OF FIRST OBS`
  time-scale conversion across leap seconds, RTCM MSM satellite allow-list
  filtering, Doppler velocity rank-deficiency and overflow reporting,
  normalized QR covariance and TDB/UTC leap-second preservation,
  source-localization coincident-sensor rejection and overflow recovery,
  `solve_static` weight scaling and ENU covariance validation,
  `encounter_frame` and `collision_probability` overflow scaling, IONEX
  low-frequency slant delay, SP3 outage-gap interpolation fallback, multi-epoch
  DGNSS raw-code rover placement, `sbas_protection_levels` exact
  rank-deficiency detection, Hatch smoother numerator overflow recovery, and
  `ClockInstant`, UTC, GLONASST, and polar-motion validation.

## [4.4.0] - 2026-12-14

### Added

- RTKLIB demo5 relative positioning for static and kinematic arcs:
  `RtklibRelpos` (`update`, `valid_satellite`, `state`, `covariance`,
  `fixed_state`, `fixed_covariance`, `position_ecef_m`, `status`,
  `satellites`, `ratio`, `fix_count`, `base_ecef_m`, `relative_epochs`),
  `RelposOptions`, `RelposEpoch`, `RelposObservation`, `RelposRoverFix`,
  `RelposMode`, `RelposAmbiguityMode`, `RelposGlonassAmbiguityMode`,
  `RelposReceiver`, `RelposStatus`, and `RelposError`. `RTKLIB_MAXSAT`,
  `rtklib_satellite_number`, and `rtklib_satellite_system` convert between a
  system and PRN and RTKLIB's satellite number.
- `ppp_filter_update` applies the RTKLIB demo5 PPP measurement update to a
  float64 state vector and covariance in place. `PppFilterError` carries the
  failure in `detail`.
- `try_split_float_cycle_slip_epochs` raises the first carrier-phase detector
  error when tagging float PPP ambiguity arcs.
- `GalileoIonosphereModel` (`GPS_KLOBUCHAR`, `NEQUICK_G`) for RINEX and RTCM
  solves, selected with the `galileo_ionosphere` argument and property of
  `RinexSppOptions` or `RinexSppOptions.with_galileo_ionosphere`.
  `GalileoNequickCoeffs` carries broadcast `GAL` coefficients through the
  `galileo_nequick` argument and property of `SppConfig`.
- `spp_inputs_from_rtcm_msm` prepares RTCM MSM pseudoranges and correction
  inputs for SPP using a caller-supplied epoch mapping and returns
  `RtcmSppEpochInputs` (`epoch_index`, `epoch`, `inputs`). `RinexSppOptions`
  accepts `obs=None` for RTCM assembly.
- `RinexSppEpochInputs.exact_receive_epoch` and `SppConfig.observations`.
- `RtcmGlonassEphemeris.to_broadcast_record` converts an RTCM 1020 message to
  a `GlonassRecord` from the reception epoch in GPS seconds since J2000.
- `try_dop_rtklib` raises `DopError` for invalid input, fewer than four
  eligible satellites, or singular geometry.
- `geodesic_direct_detailed` and `geodesic_inverse_detailed` return
  `GeodesicDirectResult` and `GeodesicInverseResult` with the auxiliary arc
  (`a12_deg`), reduced length (`m12_m`), and both geodesic scales (`scale12`,
  `scale21`).
- `ocean_tide_loading_arg2` evaluates the IERS eleven-constituent ARG2 model
  that `ocean_tide_loading` used in 4.3.0.
- `try_find_leap_seconds` returns TAI minus UTC for UTC Julian dates on or
  after 1960-01-01 and raises `CoverageError` otherwise. `utc_to_tai_jd` and
  `tai_to_utc_jd` convert two-part Julian dates with ERFA 2.0.1 arithmetic,
  keeping the order of the parts.
- `IntegrationMethod.AUTOMATIC` and the `method` keyword on `propagate_state`.
- `PreciseEphemerisInterpolant.from_sp3_samples` builds a cached orbit and
  linear clock interpolant from extracted records, including UTC and GLONASS
  leap labels. `PreciseEphemerisSamples.from_cubic_clock_samples` and
  `from_cubic_clock_samples_with_accuracy` select whole-second orbit nodes
  and cubic clocks.
- `Sp3.precise_ephemeris_positioning_accuracy_samples` exports the RTKLIB
  positioning variances used to reproduce parsed-product weights with
  `PreciseEphemerisSamples.from_samples_with_accuracy`.

### Changed

- Use the published engine crates `sidereon` and `sidereon-core` 4.4.0 and
  `trust-region-least-squares` 0.12.0.
- Pass searches in `Tle` and `Constellation` default to
  Skyfield 1.54's orbital-period sampling and half-second event refinement,
  with exterior samples one step beyond the requested endpoints. A positive
  `time_tolerance_s` selects bisection. Rise, set, and culmination times and
  peak elevations can change. (Core: `find_passes`; "Default pass searches
  use exterior samples".)
- `visible`, `visibility_series`, `passes`, `gnss_dop_at_epoch`, and
  `gnss_dop_series` form azimuth and elevation in RTKLIB's receiver geodetic
  frame from satellite positions at reception alone. A receiver at or
  below a geodetic height of minus the WGS84 equatorial radius has no local
  frame: `azimuth_elevation_rtklib` returns two NaNs and the checked entry
  points raise. (Core: `geometry::visible`; "A receiver whose RTKLIB
  geodetic height".)
- Unit-weight, reception-time `gnss_dop_at_epoch` and `gnss_dop_series` now
  use RTKLIB's checked ENU normal-matrix calculation. The five DOP scalars
  can change, and full-rank geometries can succeed where the old check
  rejected them.
- `teme_to_gcrs` and satellite look angles rotate positions and velocities
  in astronomical units and days. IAU 1982 sidereal angles, IAU 2000A
  nutation, and Delta T follow Skyfield 1.54's arithmetic. (Core:
  "The default TEME/GCRS transforms"; "IAU 1982 Greenwich sidereal angles";
  "The IAU 2000A nutation angles"; "Delta T within the UT1 table".)
- `observe` and `observe_spk_body` use split TDB for Chebyshev interpolation
  and light time and Skyfield 1.54's deflection, aberration, and
  true-of-date rotation. `seasons`, `moon_phases`, `planetary_events`,
  `lunar_solar_eclipses`, and `meridian_transits` use Skyfield 1.54's
  discrete searches. (Core: "Full SPK and supplied-state observations";
  `almanac::seasons`; `almanac::lunar_solar_eclipses`;
  `almanac::meridian_transits`.)
- `angular_separation`, `angular_separation_coords`, `position_angle`, and
  `parallactic_angle_deg` follow ERFA 2.0.1. `parallactic_angle_deg` returns
  +0° where both `atan2` arguments are zero, which can change the result by
  180° at the zenith. (Core: `angles::angular_separation`;
  `parallactic_angle_deg`.)
- `range_rate_and_ratio` and `doppler_shift` follow Skyfield 1.54's
  `frame_latlon_and_rates` for a WGS84 station. `itrs_to_topocentric_skyfield`
  takes the displacement in kilometres where the astronomical-unit offset
  vanishes or overflows. (Core: `range_rate_and_ratio`; "Where the
  astronomical-unit offset vanishes or overflows".)
- Pre-1972 TAI minus UTC in `tai_utc_offset_s`, `gps_utc_offset_s`, and the
  time-scale conversions follows ERFA 2.0.1 `eraDat`. UTC and GLONASST labels
  before 1960-01-01 are rejected. (Core: "Pre-1972 TAI-UTC";
  `TimeScales::from_utc`.)
- Automatic adaptive state and variational propagation uses Orekit 13.1.10's
  Dormand–Prince 8(5,3) configuration in SI units. This changes
  `StatePropagator`, `propagate_state`, `propagate_variational`,
  `propagate_covariance`, covariance ephemerides, and `estimate_decay`
  results, including state-transition matrices and parameter sensitivities.
  Explicit DP54 and DP54 dense output remain available. (Core:
  `IntegratorOptions::default().method`; "An explicit
  `IntegrationMethod::DormandPrince853`"; "The default integration also
  changes state-transition matrices".)
- `propagate_covariance` and `find_tca_conjunctions_with_propagated_covariance`
  form `Φ (P Φᵀ)` as Orekit 13.1.10 does, without averaging mirrored entries.
  `collision_probability` and `encounter_plane_covariance` accept 3×3
  covariances whose mirrored entries differ by up to `1e-9` times the largest
  absolute entry. (Core: `Covariance6::propagate_with_stm`;
  `encounter_plane_covariance`.)
- `rtn_to_inertial_rotation`, `ric_to_inertial_rotation`,
  `rsw_to_inertial_rotation`, `lvlh_to_inertial_rotation`,
  `eci_to_rtn_covariance6`, `rtn_to_eci_covariance6`, `relative_state`, and
  `absolute_from_relative` follow Orekit 13.1.10's `LOFType.QSW` transforms.
  `cw_propagate` and `cw_stm` evaluate Vallado's `hillsr` directly. (Core:
  `rtn_to_eci_rotation`; `eci_to_rtn_covariance6`; `relative_state`;
  `cw_propagate`.)
- Reduced-orbit ECEF states rotate the metre-based state directly. This also
  changes ECEF-fed fits and drift statistics in `ReducedOrbit` and piecewise
  and source-backed orbit evaluations. RMS drift uses pairwise summation.
- `rv2coe`, `coe2rv`, `solve_kepler`, `mean_to_eccentric`, `mean_to_true`,
  `eccentric_to_mean`, `eccentric_to_true`, `true_to_eccentric`,
  `true_to_mean`, `propagate_kepler`, `coe2eq`, `rv2eq`, `coe2mee`, and
  `rv2mee` follow Vallado's Python reference code. `lambert_battin`, `gibbs`,
  `hgibbs`, and `gauss_angles` use Vallado's arithmetic order with Netlib
  products. `fit_tle` seeds from the same `rv2eq` algebra and sums Jacobian
  columns pairwise, so fitted elements can change. (Core: `rv2coe`;
  `solve_kepler`; `eccentric_to_mean`; `propagate_kepler`; `coe2eq`;
  `lambert::battin`; `iod::gibbs`; `fit_tle`; "The `fit_tle` seed".)
- `sun_moon_eci` matches RTKLIB demo5 `sunpos_eci` and `moonpos_eci`.
  Third-body accelerations, eclipse fractions, solar radiation pressure,
  `station_displacement_ecef_m`, and PPP wind-up, antenna, and tide
  corrections inherit the change. Lunar contact times, ECOM1 and ECOM2
  accelerations, and Earth radiation pressure with lunar occultation can
  change as well. (Core: `sun_moon_eci`; "Solid Earth tide
  displacements"; "The revised Earth-fixed analytic Sun and Moon
  positions".)
- `SpaceWeatherTable.ap_array_at`, `ap_history_at_with_policy`, `sample_at`,
  `sample_at_with_policy`, and `space_weather_at` follow Orekit 13.1.10
  `CssiSpaceWeatherData` for daily and monthly predictions, which can change
  table-driven drag. (Core: `SpaceWeatherTable::ap_array_at`; "After midnight
  on the last daily prediction"; "All `SpaceWeatherTable` flux and Ap
  lookups".)
- `geodesic_direct` and `geodesic_inverse` follow GeographicLib 2.2 on WGS84.
  (Core: `geodesic_direct`.)
- `Geofence.distance_to_boundary` uses the revised GeographicLib 2.2
  geodesics for edge searches. Containment probabilities can also change
  because both the boundary geometry and covariance eigensolves feed the
  estimate.
- `GeoidGrid`, `egm96_undulation`, `geoid_undulation`, their batch forms, and
  the orthometric and ellipsoidal height conversions interpolate as PROJ
  9.3.0's vertical-grid shift does. Bilinear `DtedTerrain` and `MmapTerrain`
  heights follow GDAL 3.10.3. `gravity_ecef_mps2` evaluates normal gravity
  directly on the rotation axis. Default EGM2008 window lookups and height
  conversions can change with radian indexing and the order of the four
  bilinear terms. (Core: "`GeoidGrid` values loaded from NGA
  EGM2008 rasters"; "Every other geoid grid"; "Bilinear DTED heights";
  `gravity_ecef_mps2`.)
- `ocean_tide_loading` uses RTKLIB HARDISP. The eleven-constituent IERS model
  is available through `ocean_tide_loading_arg2`. `solid_earth_pole_tide`
  evaluates RTKLIB demo5 `tide_pole` with the IERS 2018 secular pole. (Core:
  `tides::ocean_tide_loading`; `solid_earth_pole_tide`.)
- HARDISP and ARG2 retain longitude near the rotation axis. ECEF
  displacement can change there, and both models recover finite
  displacements for stations whose squared radius overflows.
- `mad_spread` follows SciPy 1.18's `median_abs_deviation` with normal
  scaling, which feeds `detect_steps`, `velocity_midas`, `sidereal_filter`,
  `fit_power_law_noise`, `periodicity_strength`, and `network_field`.
  `moments` and the normality tests follow NumPy and SciPy 1.18.
  `observation_qc` forms signal-strength means and deviations with
  compensated sums. (Core: `estimation::mad_spread`; `quality::normality`;
  `observation_qc`.)
- `least_squares` accepts underdetermined problems with fewer residuals than
  parameters and uses SciPy's trust-region reflective iteration with
  Reference BLAS/LAPACK. Parameters, residuals, costs, termination status,
  and evaluation counts can change.
  `normal_covariance`, `covariance_from_jacobian`, and `hessian_trace` use
  SciPy's SVD covariance arithmetic and netlib dot products. The thin SVD
  path changes default SPP solutions and reduced-orbit fits for some
  residual counts. (Core: `astro::math::least_squares::solve_trf`;
  `astro::math::least_squares::cost`; "`NetlibNumerics` thin SVD".)
- `Dop.from_az_el`, `gnss_dop`, `gnss_dop_with_convention`, `source_dop`,
  `source_crlb`, `protection_levels`, and `protection_levels_with_weights` invert the
  weighted normal matrix as NumPy's `linalg.inv` does and accept full-rank
  geometry with small elimination pivots. GDOP, PDOP, HDOP, VDOP and TDOP
  can change. `dop_rtklib` returns zero DOPs for
  a NaN elevation mask. (Core: "Multi-system positioning DOP"; "Single-clock
  DOP inverts"; "Single-clock DOP and cofactors"; `dop_rtklib`.)
- Confidence ellipses, including `error_ellipse_2x2`, follow NumPy's
  `linalg.eigh`. Circular horizontal error ellipses report an
  orientation of π/2 radians. `horizontal_radius_at`, `vertical_radius_at`,
  `spherical_radius_at`, and `sep_m` can change in their last bits. (Core:
  "The confidence ellipses in `dop` and `integrity`"; "`error_metrics` 3x3
  symmetric eigensolves"; `error_metrics::vertical_radius_at`.)
- `araim`, `araim_with_algorithm`, and `araim_detailed` report an infinite
  protection level on an axis whose integrity allocation is zero. (Core:
  "ARAIM protection levels".)
- `lambda_ils_search` reports RTKLIB's decorrelated best and runner-up
  residuals and tie ordering. The ratio and fix verdict follow, including
  in RTK and PPP ambiguity resolution. (Core: `ils::lambda_ils_search`.)
- SP3 orbit interpolation, clock interpolation, and variance weights follow
  RTKLIB `pephpos` and `peph2pos` in `Sp3.position`,
  `Sp3.position_at_j2000_seconds`, `Sp3.position_at_epoch_query`,
  `ephemeris_variance_m2`, `ephemeris_variance_at_epoch_query`,
  `PreciseEphemerisInterpolant`, and `PreciseEphemerisSamples`. (Core:
  "Parsed SP3 products evaluate positions"; "Parsed SP3 product clocks";
  "`Sp3`, `PreciseEphemerisInterpolant` and
  `MmapPreciseEphemerisInterpolant` use RTKLIB"; "`PreciseEphemerisSamples`,
  sample-built".)
- Default sources rebuilt from SP3 samples use the shared product epoch axis
  and RTKLIB linear clocks. They reproduce parsed positions, clocks and
  predicted ranges when the contributing records and gap policy match.
  A missing clock at either end of an interval, or a clock event at its
  end, leaves the clock unavailable. Extraction omits clock-only records,
  position sentinels and epochs without position samples. Build directly
  from the parsed product to preserve those records and its weights.
- UTC and GLO SP3 products keep a leap-second label distinct from the
  following civil boundary. `Sp3.epochs_j2000_seconds` stays ascending
  through leap labels, `Sp3.declared_start_j2000_s` reads the header label
  under the product's time system, and `check_continuity` retains
  fractional-second record epochs. (Core: "UTC SP3 products keep a
  leap-second label"; "SP3 GLO epochs"; `Sp3::epochs_j2000_seconds`; "SP3
  continuity inspection".)
- New precise-interpolant artifacts use format 3 for continuous time
  scales and format 6 for UTC and GLONASS to preserve the scalar epoch
  lookup. Cached and reopened stores preserve the parsed orbit and linear
  clocks, including gaps, outages and supported extrapolation. Earlier
  versions remain readable. Versions 1 and 2 retain per-arc cubic clocks
  and refit irregular clock arcs with the corrected spline endpoints.
- Parsed, cached and mapped SP3 queries use a continuous axis for pre-1972
  UTC adjustments. Exact queries keep fractional UTC and GLONASS seconds
  through leap boundaries. Positions, clocks and variances can change.
  `score_orbit` uses that continuous axis for Earth-fixed GLONASS reference
  differences and keeps the original civil labels for prediction horizons.
- External-product scenario digests change with the ephemeris query
  sequence and RTKLIB variances. Recompute stored digests with
  `scenario_source_transcript_fingerprint` to clear
  `external_source_mismatch` for the same inputs. (Core:
  `scenario_source_transcript_fingerprint`.)
- `RinexClock.clock_s`, `clock_s_at_instant`, and `clock_s_at_gps_seconds`
  use RTKLIB `pephclk` linear interpolation with boundary samples held for
  up to 900 seconds. (Core: `RinexClock::clock_s`.)
- GPS and QZSS CNAV positions and clocks follow Orekit 13.1.10. Other
  broadcast velocities difference RTKLIB `ephpos` positions 1 ms apart.
  Broadcast records from RTCM 1019, 1041, 1042, 1044, 1045, and 1046 use
  RTKLIB's scale constants. (Core: "GPS and QZSS CNAV/CNAV-2 positions";
  "The CNAV/CNAV-2 clock"; "Broadcast satellite velocities"; "RTCM 1019,
  1041".)
- `predict`, `predict_ranges`, and their batch and media forms use RTKLIB's
  geometric range, `satazel` angles, record selection, and precise-product
  velocities. (Core: "`predict` and its batch forms"; "The geometric range
  of `predict`"; "The azimuth and elevation of those predictions"; "`Sp3`,
  `PreciseEphemerisInterpolant`, `MmapPreciseEphemerisInterpolant` and
  `PreciseEphemerisSamples` return RTKLIB `peph2pos`'s satellite velocity".)
- `klobuchar` and `klobuchar_native` are RTKLIB `ionmodel` bit for bit and
  use its 2004-01-01 coefficients when all eight coefficients are zero.
  `nequick_g_stec_tecu` and `nequick_g_delay_m` follow the JRC NeQuick-G 0.1
  reference and cover both legs of a ray that passes its closest point to
  the Earth. (Core: "The broadcast Klobuchar delay"; "When all eight
  Klobuchar coefficients are zero"; `nequick_g_stec_tecu`; "NeQuick-G slant
  TEC and group delay".)
- `ionex_slant_delay`, `ionex_slant_delay_with_policy`, and `Ionex`
  slant-delay methods follow RTKLIB demo5 `iontec` and use the receiver's
  height. (Core: "The IONEX slant delay follows RTKLIB demo5 `iontec`";
  "The IONEX slant delay uses the receiver's height".)
- `RtcmSsrVtecMessage` and `SsrCorrectionStore` VTEC evaluation follows BNC
  2.13.7. Changes include the pierce-point longitude at the pole and
  elevation near the horizon and zenith. `SsrCorrectedEphemeris` holds one
  high-rate clock per satellite and applies it when its issue of data
  matches the clock correction.
  (Core: `SsrVtecMessage::evaluate`; "An RTCM or IGS SSR high-rate clock
  correction".)
- `SbasIonoGrid.slant_delay_m`, `SbasCorrectionStore`, and
  `SbasCorrectedEphemeris` follow RTKLIB `sbsioncorr`, `sbssatcorr`,
  `sbsfastcorr`, and `sbslongcorr`. Fast corrections expire after 30 s and
  long-term corrections after 1800 s by default, and each IGP band keeps its
  own IODI. A type 6 integrity message can restore a satellite temporarily
  marked unavailable. (Core: `SbasIonoGrid::slant_delay_m`;
  `SbasCorrectionStore::ingest`;
  "An SBAS-corrected satellite clock"; "By default fast and long-term SBAS
  corrections expire".)
- `tropo_zenith_delay`, `tropo_mapping_factors`, and `tropo_slant_delay`
  follow RTKLIB `tropmodel` and `tropmapf` for Saastamoinen and Niell. (Core:
  `tropo_zenith`; `tropo_mapping`; "Through those zenith terms and mapping
  factors".)
- `Antenna.pcv` interpolates zenith-only rows as RTKLIB `interpvar` does.
  (Core: `Antenna::pcv`.)
- `solve_spp`, `solve_spp_batch`, and `solve_static` whiten the settled
  satellite selection by pseudorange standard deviation and apply RTKLIB's
  least-squares step, with RTKLIB `geodist` ranges, `satazel` angles,
  `ionmodel` Klobuchar delays, and `timeadd` transmit epochs. Positions,
  clocks, iteration counts, residuals, and covariances can change. (Core:
  "Single-point positioning and single-epoch static positioning"; "The
  single-point measurement model takes the broadcast Klobuchar delay";
  "The single-point measurement model's azimuth and elevation"; "The
  single-point measurement model's geometric range"; "SPP, static
  positioning, scenario generation".)
- Galileo broadcast code corrections default to GPS Klobuchar. Select
  `NEQUICK_G` to use the broadcast `GAL` coefficients and Galileo equation
  202 to convert slant TEC to group delay. A supplied SBAS grid takes
  precedence when ionosphere correction is enabled.
- `spp_inputs_from_rtcm_msm` converts the whole-millisecond, fractional and
  fine pseudorange terms to metres before adding them in RTKLIB's order.
  MSM4–7 pseudoranges and the solutions they feed can change in the last bits.
- RINEX and RTCM MSM SPP inputs bound `t_rx_second_of_day_s` and `day_of_year`
  to the labelled civil day. During a positive UTC leap second, these fields
  report the largest float below 86,400 and the largest float below the next
  integral day of year, respectively. The receive epoch retains the leap label.
- Receiver velocity uses the RTKLIB normal equations and reports the full
  covariance for velocity and clock drift. Velocity and drift estimates
  can change in `solve_velocity_least_squares` and
  `solve_spp_with_doppler_velocity`. (Core: "Standalone velocity least
  squares".)
- Exact-epoch DGNSS base corrections in `dgnss_pseudorange_corrections` and
  `dgnss_solve` use the same range arithmetic as placed pseudorange
  geometry, which can change correction and solve results in the low bits.
  (Core: "Exact-epoch DGNSS base corrections".)
- Carrier slip detection follows RTKLIB's geometry-free and
  Melbourne–Wübbena arithmetic. Ionosphere-free Hatch smoothing uses
  RTKLIB's squared-frequency coefficients. (Core: "Melbourne–Wübbena
  meters"; "Ionosphere-free code and meter-valued phase".)
- Integrators, SGP4, SPK queries, element conversions, and geoid
  interpolation can return finite results where an intermediate previously
  left the binary64 range. (Core: "Dormand–Prince 8(5,3), Dormand–Prince
  5(4), and Runge–Kutta 4 recover"; "SGP4 propagation"; "SPK Type 2 position
  queries"; "Circular and Keplerian elements"; "Scalar and batch geoid
  interpolation".)

### Fixed

- In-place PPP updates accept disjoint views and packed measurements and
  reject overlapping outputs before writing. Station coordinates,
  propagation initial conditions and one-dimensional epoch arrays respect
  byte strides.
- `ObsEpochTime` reports invalid civil clock and calendar fields as
  `ValueError` and preserves valid UTC and GLONASS leap-second labels.
- `SppConfig` from a RINEX observation epoch preserves the fractional receive
  time in single and batch SPP solves and when the Doppler solver is called
  without Doppler observations.
- RTCM MSM assembly keeps receivers separate and preserves the last ordinary
  instant before midnight as a valid second of day. It rejects skipped UTC
  labels and accepts valid positive leap seconds.
- Scalar precise ephemeris samples preserve exact nanosecond epochs and
  retain fractional seconds when checking the 900-second extrapolation limit.
  Position and accuracy samples report the supplied J2000 seconds, including
  after reconstruction from their `epoch`. Their GPST and QZSST epochs also
  report GPS seconds.
- RTCM 1020 broadcast conversion rejects orbit and clock values, age and
  accuracy outside their field widths. `RtcmConversionError` includes the
  field, value and width.
- Checked DOP rejects singular geometry. PPP rejects singular innovations
  and negative posterior variances before updating either output.
  `PppFilterError.detail` includes the state index for a negative variance.
  RTK validates ambiguity lock limits, and ARG2 accepts finite station radii
  whose squares overflow.
- Dense DP54 queries report `non_finite_epoch` or `non_finite_state` for
  non-finite query epochs or states. Explicit DP853 requests for a
  `PropagationResult` dense interpolant raise `SolveError` with
  `invalid_input` detail. Use `StatePropagator.ephemeris_with_context`
  to sample DP853 between steps.

## [4.3.0] - 2026-12-03

### Added

- RTKLIB-exact entry points: `solve_rtklib`, `RtklibSppOptions`,
  `RtklibSppSolution`, `RtklibSppError`, `RtklibFaultExclusion`, `RtklibEpoch`,
  `Sp3.position_rtklib`, `Sp3.transmit_state_rtklib`, `dop_rtklib`,
  `azimuth_elevation_rtklib`, and `ocean_tide_loading_rtklib`.
  `try_azimuth_elevation_rtklib` raises `SolveError` with input details when
  the angles are undefined.
- ARAIM algorithm selection and per-mode status inspection: `AraimAlgorithm`,
  `FaultModeStatus`, `AraimDetailedResult`, `araim_with_algorithm`, and
  `araim_detailed`. `AraimAlgorithm.MAAST_AUTOMATIC` derives the maximum fault
  order from event probabilities and the unmonitored-risk threshold.
- Compensated extreme-tail and Cephes chi-square quantile functions:
  `chi2_inv_accurate`, `chi2_isf_accurate`, `chi2_inv_cephes`, and
  `chi2_isf_cephes`.
- GNSS attitude turn timing and stateful Orekit evaluation: `TurnTiming`,
  `gnss_attitude_with_turn_timing`, `GnssAttitudeEvaluation` (with optional
  `nominal_yaw_rad` and `orbit_angle_rad`), stateful
  `OrekitGnssAttitudeProvider`, and `GnssAttitudeLaw.galileo_iov_yaw_rate`.
- Orekit SI eclipse and cannonball SRP entry points:
  `orekit_earth_lighting_ratio_m`, `orekit_moon_lighting_ratio_m`,
  `orekit_earth_moon_lighting_ratio_m`, `orekit_earth_moon_shadow_fraction_m`,
  `SolarRadiationPressure.with_pressure_and_spacecraft`, and
  `SolarRadiationPressure.acceleration_with_orekit_eclipse_m`.
- Frame and Earth-orientation additions: `gcrs_to_mean_of_date_vector`,
  `mean_of_date_to_gcrs_vector`, `itrs_to_topocentric_skyfield`,
  `Iau2006Rotation` (`from_utc`, `gcrs_to_cirs_matrix`, `cirs_to_itrs_matrix`,
  `to_itrs`, `to_gcrs`), and `EarthOrientation.itrf_to_gcrf_position_m`.
- Brouwer–Lyddane Orekit periodic terms:
  `BrouwerLyddanePropagator.new_with_orekit_terms`,
  `BrouwerLyddanePropagator.from_mean_elements_with_orekit_terms`,
  `brouwer_lyddane_mean_elements_with_orekit_terms`, and
  `brouwer_lyddane_osculating_elements_with_orekit_terms`.
- Degree-2+ SI spherical-harmonic perturbation evaluation via
  `SphericalHarmonicGravity.body_fixed_perturbation_at_si`.
- Orbit scoring adds `tnw_components` and GCRF Hermite scoring with an
  `Iers2010EarthOrientationProvider` through
  `score_orbit_with_earth_orientation`. The callback form is available through
  `score_orbit_with_hermite_reference`. Orientation failures report
  `OrbitScoreError` detail `earth_orientation`.
- Orbit-parameter fit estimator selection and formal covariance APIs:
  `IntegrationMethod`, `IntegratorOptions.method`, `NormalizedQrOptions`,
  `OrbitParameterEstimator`, `OrbitParameterFitOptions.estimator`,
  `FormalOrbitParameterCovariance`, `FormalOrbitParameterFit` (`sigma`,
  `correlation`, `evaluations`),
  `fit_inertial_orbit_parameters_with_formal_covariance`,
  `fit_inertial_orbit_parameters_with_formal_covariance_and_validity`,
  `fit_sp3_ecef_orbit_parameters_with_formal_covariance`, and
  `fit_sp3_ecef_orbit_parameters_with_formal_covariance_and_validity`.
- Reduced-orbit trust-region fitting and direct GCRS evaluation:
  `ReducedOrbitElements` (all fields required, with `e`, `raan_rate_j2_rad_s`,
  `h`, `k`, and `arg_perigee_rad` as required keyword arguments),
  `ReducedOrbit.elements`, `fit_gcrs_trust_region` (running SciPy's
  trust-region reflective algorithm with netlib numerics), and
  `position_velocity_gcrs_at_offset`, plus typed `SolveError.detail` payloads
  for all `ReducedOrbitError` variants across reduced-orbit entry points.

### Changed

- Upgrade the underlying Rust engine to `sidereon` and `sidereon-core` 4.3.0.
- GCRS, mean-of-date, and true-of-date rotations and the analytic Sun and Moon
  ephemerides use split TT epochs with EME2000 bias and IAU 2006 precession.
  GCRS-to-ITRS uses Skyfield's celestial factors.
- Eckstein–Hechler follows Orekit 13.1.10 arithmetic, preserves supplied
  inclinations, and accepts mean semi-major axes below the reference radius.
- Spherical-harmonic gravity and solid Earth tides follow Orekit 13.1.10 SI
  recursion and summation order.
- `rtn_components` uses Orekit's `LOFType.QSW` quaternion rotation.
- `score_orbit` with the default inertial triad uses up to 11 SP3 records for
  Hermite reference velocity and the IERS 2010 transformation to GCRF with zero
  daily EOP corrections and subdaily tidal corrections. UTC sources with an
  original prediction origin use elapsed SI seconds for prediction horizons.
- `chi2_inv` and `chi2_isf` default to portable Cephes incomplete-gamma
  inverses with compensated fallback, updating downstream RAIM/FDE, PPP RAIM,
  and EKF, UKF, and fusion gates. ADD monitor thresholds and Baarda w-tests use
  the Cephes normal quantile, updating reliability MDBs.
- `araim` defaults to the MAAST 0.4 baseline MHSS algorithm
  (`AraimAlgorithm.CONSERVATIVE`) and honours `IntegrityAllocation.max_fault_order`.
  `AraimAlgorithm.ADD_FIRST_PASS` selects the ADD v3.0 equations. The reported
  `p_unmonitored` includes unenumerated and geometrically unmonitorable modes.
- `AraimResult` now compares by value (`==` / `!=`) and is unhashable.
- GNSS nominal yaw uses Orekit 13.1.10 vector-pair rotation in `[-pi, pi]`,
  and selected default yaw constants use Hipparchus `FastMath.toRadians`
  values. `gnss_attitude` keeps geometric turn timing.
- Ground-observer topocentric geometry in `sun_az_el`, `moon_az_el`,
  `observe`, `observe_spk_body`, `moon_elevation_deg`,
  `find_moon_elevation_crossings`, and `find_moon_transits` (Moon rise, set,
  and transit) uses Skyfield's station coordinates and angle formulas, with
  zero azimuth at the zenith and nadir.
- Default SPP solves and reduced-orbit fits run SciPy's trust-region
  reflective algorithm with netlib numerics (Reference BLAS/LAPACK 3.12.1),
  so results match SciPy run with netlib.
- Reduced-orbit GCRS position and velocity are evaluated directly in metres
  and metres per second.
- `OrbitParameterFitOptions` defaults to normalized-QR Gauss–Newton with
  Dormand–Prince 8(5,3) (DP853), reproducing Orekit 13.1.10's
  `BatchLSEstimator` with matching force models and ephemerides. The defaults
  set `abs_tol=1.0e-6 / 1000.0` km (a `1.0e-6` m position tolerance),
  `min_step=1.0e-3` s, `max_step=300.0` s, and `max_iterations=40`.
  `OrbitParameterFit.iterations` counts Gauss–Newton steps.
  `FormalOrbitParameterFit.evaluations` gives Orekit's count including the
  seed for normalized QR and is `None` for column-scaled fits. Both estimators
  honour any explicit `integrator_options.method`, which defaults to `None`. If unset,
  `integrator=Integrator.RK4` selects RK4. Otherwise normalized QR selects
  DP853 and the column-scaled estimator selects Dormand–Prince 5(4) (DP54).
  To select the 4.2.0 algorithm, pass
  `estimator=OrbitParameterEstimator.column_scaled()`, `integrator=Integrator.DP54`,
  `integrator_options=IntegratorOptions()`, and `max_iterations=25`.

### Fixed

- Cannonball solar radiation pressure and J2 gravity preserve finite values and
  exponent-separated overflow recovery.
- Site-wise VMF1 mapping factors, solid Earth station tides, and
  `tropo_zwd_delay_xyz` follow reference arithmetic order.
- `chi2_inv(0, k)` and `chi2_isf(1, k)` return `0.0` for positive degrees of
  freedom across all variants.
- Orbit scoring reports a positive-zero clock bin mean when all samples are `-0.0`.

## [4.2.0] - 2026-11-26

### Added

- GNSS block identification, inspectable yaw laws, body axes, and Sun-fixed
  DYB axes. `OrbitAttitudeTrajectory` supports SP3, broadcast navigation,
  orbit-scoring sources, analytic propagators, and DP54 dense output in GCRF.
  Queries use TDB seconds past J2000.
- Single-epoch `StatePropagator.propagate_to` returns the final state and optional
  DP54 dense output with interpolation and epoch coverage.
- `propagate_state`, `StatePropagator.propagate_to`, and
  `StatePropagator.ephemeris_with_context` accept an ordered
  `additional_forces` list after the configured gravity and drag.
- ECOM1 and ECOM2 solar radiation pressure, Earth radiation pressure, and
  empirical RTN acceleration. Force objects expose estimable parameters and
  state and parameter derivatives.
- Variational propagation and joint estimation of orbital state and force
  parameters from inertial positions or SP3 products.
- ICGEM gravity fields, time-variable geopotential evaluation, and the
  Eckstein–Hechler and Brouwer–Lyddane analytic propagators.
- Prediction-horizon orbit and clock scoring with SP3, broadcast, and sampled
  orbit sources.
- Lunar eclipses and shadow gradients, geocentric GCRS Sun and Moon positions,
  GCRS and mean-of-date rotations, and TT/TDB conversion.
- IERS 2010 Earth orientation, JPL DE ephemerides, and propagation contexts
  for covariance transport and orbital decay.

### Fixed

- `GnssAttitudeLaw.variant` raises `ValueError` for unsupported variants.
- `estimate_decay` and `SourcedDragForce.acceleration` include typed details
  on their `ValueError` exceptions.
- Force evaluations return finite values or typed errors, validate the inputs
  they read, and recover representable results when intermediates overflow.

### Changed

- Upgrade the underlying Rust engine to `sidereon` / `sidereon-core` 4.2.0.
- Numerical integration uses elapsed TT and drag uses UT1. Solar radiation
  pressure defaults to apparent-disc occultation with a WGS84 oblate Earth
  and lunar eclipses.
- Numerical force evaluation uses GCRS Sun and Moon positions. Spherical
  harmonic gravity uses the Holmes–Featherstone evaluation.
- J2 gravity uses the Orekit evaluation order.

## [4.1.0] - 2026-11-19

### Added

- Add `ground_tracks_batch` and `BatchGroundTracks` for batched WGS84
  sub-satellite ground tracks (`latitude_deg`, `longitude_deg`, `altitude_km`)
  over a fleet of TLEs and a shared epoch grid, with parallel execution and
  bit-identical results to `Tle.ground_track`.

### Changed

- Upgrade the underlying Rust engine to `sidereon` / `sidereon-core` 4.1.0.
- Route `Constellation.look_angle_arcs`, `Constellation.look_angle_arcs_detailed`,
  `Constellation.ground_tracks`, and `Constellation.ground_tracks_detailed`
  through the engine's parallel batch look-angle and ground-track paths with the
  GIL released, sharing epoch frame matrices across satellites in a single native
  call while keeping exact result shapes and per-satellite error payloads.

### Fixed

- `Instant` time-scale properties and methods, batched frame transforms,
  `sun_moon_eci`, `sun_moon_ecef`, Doppler and troposphere helpers raise
  `ValueError` or `SolveError` for instants outside UTC years 0 through 9999
  instead of a `PanicException`.
- `coverage_look_angles`, `look_angles_batch`, `ground_tracks_batch`,
  `Constellation` batch and pass methods, `Tle.find_passes`,
  `Tle.visibility_series`, `visible_from_satellites`, almanac event searches,
  ground-site Sun/Moon helpers and `observe_body` report the typed
  invalid-datetime error (`field="datetime"`, `reason="invalid UTC instant"`)
  for instants outside UTC years 0 through 9999, instead of panicking,
  returning an empty pass list, or reporting a time-window error.

## [4.0.0] - 2026-11-16

### Added

- Expose Brown snapshot RAIM fault protection levels, weighted levels, separate
  fault-free accuracy bounds, the untested FDE status, and distinct RAIM errors.
- Expose PPP variance-estimation flags, joint EKF/UKF gate options and reports,
  checked coverage reductions, `chi2_isf`, ADD v3.0 satellite models, the
  single-clock DOP, and the optional GDOP ceiling.
- Expose RTK epoch mask and hold-release diagnostics, carried-state updates,
  and the combined multi-constellation wide-lane sequential arc driver.

- Add OMM lenient KVN and XML writers, `Omm.from_tle`, and
  `Omm.with_ccsds_header`.
- Add CelesTrak GP source and URL builders, response parsing and cached fetches;
  NAVCEN source metadata and cached constellation-status page fetch;
  `OmmArray.spans` and TLE conversion through `TleElements` and `ElementSet`;
  `Tle.elements`, `TleParseError.detail`, and `FitOmmHeader` for fitted OMMs.
- Add precise-positioning TEC APIs: `PppTecConfig`, `PppTecLevelingSample`,
  `PppLeveledTecSample`, `PppTecLevelingResult`,
  `PppIonosphericPiercePoint`, `PppCodeSlantTecEstimate`,
  `PppPhaseSlantTecEstimate`, `PppTecObservation`, `PppTecEpoch`,
  `PppTecEstimateSample`, `PppTecSatelliteArc`, and `PppTecEstimate`;
  `code_geometry_free_m`, `phase_geometry_free_m`, the code/phase slant-TEC
  functions, `thin_shell_mapping_function`, `vertical_tec_from_slant_tec`,
  `level_slant_tec_arc`, `ionospheric_pierce_point`, `estimate_tec`, and the
  `DEFAULT_IONOSPHERIC_SHELL_HEIGHT_M`, `ELECTRONS_PER_TECU_M2`, and
  `TEC_GROUP_DELAY_COEFFICIENT`.
- Add dual-frequency cycle-slip and epoch preparation APIs:
  `PppCycleSlipConfig`, `PppRunningMeanVariance`,
  `PppSatelliteCycleSlipState`, `PppMelbourneWubbenaUpdate`,
  `PppGeometryFreeUpdate`, `PppDualFrequencyObservation`,
  `PppDualFrequencyEpoch`, `PppCycleSlipFlagObservation`,
  `PppCycleSlipFlagEpoch`, `PppWideLanePrepOptions`,
  `PppPreparedFloatObservation`, `PppPreparedFloatEpoch`, `PppSplitArc`,
  `PppWideLanePrepResult`, `PppFloatCycleSlipObservation`,
  `PppFloatCycleSlipEpoch`, `PppFloatCycleSlipTaggedObservation`,
  `PppFloatCycleSlipTaggedEpoch`, `melbourne_wubbena_cycles`,
  `ppp_geometry_free_m`, `update_melbourne_wubbena`, `update_geometry_free`,
  `ppp_detect_cycle_slips`, `prepare_widelane_fixed_epochs`,
  `split_float_cycle_slip_epochs`, `DEFAULT_MINIMUM_ARC_LENGTH`, and
  `DEFAULT_RUNNING_STATISTIC_K_FACTOR`.
- Add PPP RAIM/FDE APIs: `PppRaimConfig`, `PppRaimStatus`,
  `PppSatelliteTestStatistic`, `PppRaimResult`, `PppRaimGeometryRow`,
  `PppRaimIdentification`, `PppProtectionLevels`, `PppRaimFdeStatus`,
  `PppRaimFdeResult`, `global_test`, `global_test_with_geometry`,
  `per_satellite_statistics`, `protection_levels`, `fde_float_epoch`, and
  `solve_float_epoch_with_raim`.
- Add kinematic PPP APIs: `PppKinematicState`,
  `PppKinematicPositionProcessNoise`, `PppKinematicMotionModel`,
  `PppKinematicProcessNoise`, `PppKinematicConfig`,
  `PppKinematicUpdateSummary`, `PppKinematicEpochStatus`,
  `PppKinematicEpochSolution`, `predict_kinematic_state`,
  `correct_kinematic_state`, and `solve_kinematic_ppp`.
- Name the precise-positioning collision functions `ppp_detect_cycle_slips`
  and `ppp_geometry_free_m` because the released carrier-phase functions
  `detect_cycle_slips` and `geometry_free_m` already represent different core
  operations; the released functions are unchanged.
- Add `PppAutoInitStrategy` with `solve_ppp_auto_init_float_with_strategy` and
  `solve_ppp_auto_init_fixed_with_strategy`; `solve_float_epoch`,
  `build_ppp_lookup` and `build_ppp_lookup_with_validity`; `PppAmbiguitySearch`
  with the integer candidate scores on `PppFixedSolution`; the range-rate
  velocity model (`PppVelocityConfig`, `PppVelocityRobustConfig`,
  `PppReceiverVelocityState`, `PppVelocityObservation`,
  `PppRangeRatePrediction`, `PppVelocitySolution`, `predict_range_rate_m_s`,
  `solve_velocity_least_squares`); `VMF_SITE_MAX_SAMPLES` and
  `VMF_SITE_SINGLE_SAMPLE_CLAMP_DAYS`. Solve-error detail dicts, including the
  new velocity errors, compare by value.
- Expose core display text through `str(TdmInputErrorKind)` and value equality
  for policy-aware TDM result objects.

### Changed

- **Breaking:** PPP protection levels use Brown snapshot RAIM fault bounds and
  require positive redundancy; use `fault_free_accuracy_bounds` for fault-free
  accuracy bounds.
- **Breaking:** Carried RTK states require complete fixed-cycle and ambiguity
  data; invalid states are refused with typed errors.
- **Breaking:** Non-default fusion options require their matching filter kind;
  per-row and joint innovation gates are mutually exclusive.

- Tight EKF joint innovation gates now report acceptance and rejection and coast on rejection.
- Rejected loose updates preserve tight filter cross-covariance.
- Loose updates with all rows removed by IGG III coast and report gate outcomes.
- Filter configurations reject options for a different filter kind, invalid gate probabilities, and simultaneous row and joint gates.

- Deprecate `CoverageGrid.visible_mask` and `access_counts` in favor of their
  checked forms.

- **Breaking:** OMM KVN and XML writers require the CCSDS header and mandatory fields; use
  the explicit lenient writers for partial records.
- **Breaking:** `OmmArray` and `OmmSkippedRecord` compare by value and are unhashable.
- **Breaking:** The PPP value, configuration and result classes now compare by engine value
  with `==` instead of by identity, which makes them unhashable, as Python
  requires for mutable value types: `PppAutoInitOptions`,
  `PppCorrectionLookup`, `PppEpoch`, `PppFixedAmbiguityOptions`,
  `PppFixedConfig`, `PppFixedSolution`, `PppFloatConfig`, `PppFloatOptions`,
  `PppFloatSolution`, `PppFloatState`, `PppMeasurementWeights`,
  `PppObservation`, `PppPcvSample`, `PppRangeCorrections`,
  `PppReceiverAntennaFrequency`, `PppReceiverAntennaOptions`,
  `PppSatelliteClockCorrections`, `PppSsrBiasExclusion`,
  `PppSsrObservationApplication`, `PppSsrSignalReport`,
  `PppSsrTransmitTimeFailure`, `PppTemporalCorrelationSummary`,
  `PppTroposphereOptions` and `PppUnplacedObservation`.

## [3.0.6] - 2026-10-30

### Added

- Adds an explicit conservative accuracy-sigma rounding policy alongside the
  existing record-value writer, with detailed SI change reports and an atomic
  file writer.

## [3.0.5] - 2026-10-30

### Added

- Add opt-in SP3 column rounding writers that report maximum absolute SI changes; strict writers remain unchanged.
- Preserve strictly writable SP3 columns for grid-aligned merge and alignment products.

### Fixed

- Normalize extreme-scale quaternions robustly while preserving ordinary quaternion rounding.
- Reject zero probability values where probability inputs must be strictly between zero and one.
- Describe the seven raw LNAV broadcast angular fields as semicircles or
  semicircles/second, matching their unchanged transmitted-integer scaling.

## [3.0.4] - 2026-10-18

### Fixed

- Reject RINEX 2 observation and cycle-slip epochs before an observation-type
  declaration takes effect, including empty epochs written with version 3 record
  layout.

## [3.0.3] - 2026-10-12

### Fixed

- Align all public PyO3 class declarations with their runtime inheritance, retaining `enum.Enum` only for the actual Python enum.
- Preserve RTCM message numbers on order/degree and short-record departure diagnostics.
- Align selector declarations with their runtime PyO3 classes instead of promising `enum.Enum` behavior they do not provide.
- Declare fixed-vector getters, including PPP float-state positions, as lists matching
  their existing runtime containers.
- Declare the existing `TimeScale.TCG` and `TimeScale.TCB` runtime members and its
  runtime PyO3 class inheritance in the public stub.
- Declare GNSS fix velocity as a list, matching its existing runtime container.

## [3.0.2] - 2026-10-05

### Changed

- Use the coordinated 3.0.2 Rust engine release, including NaN-safe Portable ULP comparisons.
- Retain the existing Python API while keeping package versions and shipped source disclosures aligned across all libraries.

## [3.0.1] - 2026-10-04

### Added

- Opt-in `acquire(..., http_client_exception_diagnostics=callback)` reports
  the class and bounded module/function metadata of unexpected exceptions
  from caller-supplied HTTP transports. Diagnostics omit messages, arguments,
  URLs and request/response data; observer failures leave the original terminal
  exception unchanged.

## [3.0.0] - 2026-10-04

### Added

- Exact `ExactEpoch` and `ExactEpochQuery` entry points now reach precise, broadcast, SBAS-corrected and SSR-corrected ephemeris source hooks for selected state, transmit-clock placement, variance and state-aware clock relativity. `EphemerisQueryState` preserves group delay and accepted UT1 degradation; strict UT1 and SSR correction-size refusals remain typed.
- `ClockInstant` can be constructed from integer nanoseconds or split Julian-date components. Precise position and accuracy samples accept and return this native instant alongside their compatibility J2000-seconds properties.
- `solve_spp_batch_exact` solves aligned configuration and exact-epoch batches. RTCM legacy, system, text, network, transformation, NavIC and GLONASS code/phase-bias payloads support construction and message encoding.
- IONEX serialization refusals raise `IonexWriteError` with the writer detail. SP3 accuracy conversions are checked against exact rational expectations.
- The inertial surface includes IMU error-model correction and validation, per-spec Gauss-Markov helpers, Rodrigues/DCM/quaternion conversions, and both simulation constants. Station tide bindings expose typed position/epoch/polar-motion/options inputs, scalar and row-preserving batch evaluations, ocean constituent labels/order, and nested typed tide failure details. Composite propagation accepts `TideSystem` for solid-Earth gravity and zonal coefficients; embedded EGM96 spherical harmonics remain tide-free.
- SPP, RINEX SPP assembly, and static positioning expose `QzssClock` and `TroposphereModel` selectors, including exact and batch solve forwarding. PPP correction precompute accepts explicit station-tide constants and UT1 validity, reports degradation metadata, and raises structured `PppCorrectionsError` refusals.

- `FieldErrorKind`, `FieldError`, `FormatRecordRef`, `FormatSkipReasonKind`, `FormatSkipReason`, `FormatSkip`, `FormatWarningKind`, `FormatWarning` and `FormatDiagnostics` expose typed parser diagnostics. `BiasParsed` and `SpaceWeatherTable` gain `diagnostics` returning `FormatDiagnostics`.

- `PppPcvSample`, `PppReceiverAntennaFrequency`, `PppReceiverAntennaOptions`, `PppSatelliteClockCorrections`, `PppCorrectionLookup`, `PppCorrectionsOptions` and `PppRangeCorrections`. `PppCorrections` gains `code_bias_m` and `diagnostics`. `PppFloatConfig` and `PppFixedConfig` take a `corrections` argument and gain a `corrections` getter.
- `Ut1OutsideCoverageError`, a subclass of `SidereonError` and `ValueError` with a `reason` of `before_coverage` or `after_coverage`, and `ValidityMode` (`STRICT`, `PERMISSIVE`). `SppSolution`, `StaticSolutionMetadata`, `AraimGeometry`, `ProtectionGeometry`, `FusionUpdate` and the static reference-station solutions gain `ut1_degraded`; `StaticReferenceModeError` gains the kind `ut1_outside_coverage` with `ut1_reason`; `SbasPlError` gains `UT1_OUTSIDE_COVERAGE`. `SsrCorrectedEphemeris` takes `ut1_validity` and gains `corrected_state_checked`, which raises `Ut1OutsideCoverageError` where `position_clock_at_j2000_s` declines the satellite.
- `BiasReadPolicy` and a `policy` argument on every Bias-SINEX and CODE DCB reader; `BiasLookup`; `BiasRecord.family`, `unit`, `svn`, `valid_from`, `valid_until`, `raw_epochs`, `slope`, `slope_sigma` and `line`; `BiasSet.mode`, `time_system_label`, `clock_reference` and `notices`. `BiasSet.phase_osb_cycles` takes `carrier_hz`.
- `TlePolicy` and a `policy` argument on `Tle`, `parse_tle_file`, `propagate_batch` and `look_angles_batch`. `TleFile.rejected` lists every rejected record, stray line and orphan name line as a `RejectedTleRecord`; `NamedTle.line_number`; `Tle.elset_number`, `ephemeris_type`, `bstar_text` and `mean_motion_double_dot_text`. `ChecksumWarning.kind` and `found`.
- OMM: `OmmComments`, `OmmSpacecraft`, `OmmCovariance`, and on `Omm` the `classification`, `message_id`, `ref_frame_epoch`, `semi_major_axis_km`, `gm_km3_s2`, `spacecraft`, `bterm_m2_kg`, `agom_m2_kg`, `covariance`, `user_defined` and `comments` items. `parse_omm_xml_all`, `parse_omm_json_array`, `parse_omm_csv`, `parse_omm_csv_array`, `encode_omm_json_array`, `encode_omm_csv`, their `_discarding_comments` forms and `Omm.to_json_string_discarding_comments`; `OmmArray` and `OmmSkippedRecord`.
- `Omm.to_satellite()` creates a nonconstructible `OmmSatellite` through the core OMM-to-SGP4 bridge; `OmmSatellite.propagate()` returns `TlePropagation` TEME states for UTC unix-microsecond epochs.
- `parse_omm_epoch()` parses an OMM epoch directly, preserving 15-digit fractional seconds and UTC-like leap seconds; `OmmEpoch.iso8601` retains a present femtosecond remainder.
- OPM and OEM: the header `comments`, `classification` and `message_id`, `ref_frame_epoch` and block comments, OPM `user_defined` parameters and their comments, OEM `data_comments` and `covariance_comments` as `(position, text)`, and `OemSkippedState`. `OpmCovariance.to_covariance6` and `OemCovariance.to_covariance6` validate the matrix on request.
- CDM: `CdmOdParameters`, `CdmAdditionalParameters`, and every other item of CCSDS 508.0-B-1 tables 3-1 to 3-4 with its comments: `ccsds_cdm_vers`, `message_for`, the relative state vector, the screening period, volume and times, and the drag, SRP and thrust covariance rows. `CdmObject.to_covariance_rtn` returns the validated matrix of the rows the object holds.
- RTCM: `RtcmPolicy` and `RtcmDeparture`; a `policy` argument on `decode_rtcm_stream`, `decode_rtcm_message`, `RtcmMessage.encode`, `SsrMessage.encode`, `decode_ssr_message` and `decode_ssr`; `decode_rtcm_message_with_policy` and `RtcmMessage.encode_with_policy`, which return the departures. `trailing_bits` on the station, antenna, ephemeris and MSM payloads; `RtcmMsmMessage.signal_mask`; `RtcmGlonassEphemeris.negative_zero` with the `RTCM_GLONASS_NEGATIVE_ZERO_*` constants; the `RTCM_MSM*_INVALID` constants; `RtcmStreamDiagnostics.crc_failures`, `departures` and `is_clean`; `RtcmFrameSkip.departure`; `SsrMessage.padding_bits`.
- SSR: `ssr_store_from_rtcm_strict`, `SsrRtcmIngest` and `SsrIngestRefusal`; `transmitted_epoch_j2000_s` and `nav_message` on the orbit and clock corrections.
- SBAS: `SbasPolicy`, `SbasDeparture`, `SbasBlock.pad_bits` and `encode_with_policy`, `decode_sbas_block_with_policy`, and a `policy` argument on `decode_sbas_block`, `decode_sbas_message`, `SbasBlock.encode` and `SbasLogBlock.decode`. `parse_sbas_ems_log` and `parse_sbas_rtklib_log` return an `SbasLog` of blocks, skipped lines, `SbasRefusedLine`s and departures. `SbasLogBlock.declared_message_type` and `message_type`; `SbasIonoGrid.unavailable_igps` as `SbasUnavailableIgp`.
- RINEX NAV: `BroadcastRecord.iodc`, `l2_codes`, `l2p_data_flag`, `galileo_data_sources`, `beidou_aodc`, `transmission_time_sow` and `stated_fields`; `GlonassRecord.epoch_utc_j2000_s`, `toe_gpst_j2000_s`, `stated_freq_channel`, `message_frame_time_s`, `age_days`, the fourth-orbit-line fields with their word readings, `is_healthy`, `single_frequency_group_delay_s` and `clock_bias_at`; `SkippedNavBlock.line`; `RinexNavParse.departures` and `other` (`NavDiagnostic`, `OtherNavBlock`); `RinexNavWriteError`.
- SPK: `Spk.state_in_frame`, `SpkKernels`, `spk_inertial_frame_name` and `spk_inertial_frame_rotation`.
- Space weather: `ObservationClass.NOT_OBSERVED`, `allow_not_observed` on the policy arguments, `SpaceWeatherTable.ap_history_at_with_policy` returning `ApHistorySample`, and `with_drag_policy` and `drag_policy`, the policy drag reads the table under.
- `PseudorangeCode` and `SppConfig(pseudorange_code=...)`, also read by `StaticEpoch.pseudorange_code`. `PppObservation(signals=...)` carries the tracking codes of its two pseudoranges and two carrier phases. `PppFloatSolution` and `PppFixedSolution` gain `epoch_clocks_m`, `solved_epoch_indices` and `unplaced_observations` (`PppUnplacedObservation`); `PppFloatSolution` gains `residual_screen` and `residual_screen_removals`.
- `SppSolution.status`, `converged` and `iterations` report how the whole SPP solve ended. `SelectionUnsettledError`, a subclass of `SolveError` with `passes`, is raised when an SPP or static solve's satellite selection does not settle within 10 passes, as RTKLIB `estpos` fails an epoch after `MAXITR` iterations.
- `SppSolution.rejected_sats_with_details` and `StaticSolution.rejected_sats_with_details` retain per-epoch SSR orbit and clock correction sizes alongside the rejection reason; the label-only properties remain available.
- `PppFloatSolution` and `PppFixedSolution` gain `residuals_m` (`PppFloatResidual` rows with the epoch index, satellite, ambiguity id, code and phase residuals and both row weights), `status` (`PppFloatStatus`: `STATE_TOLERANCE` or `MAX_ITERATIONS`) and `ssr_bias_exclusions` (`PppSsrBiasExclusion`, with its `PppSsrTransmitTimeFailure` and its `PppSsrObservationApplication` and `PppSsrSignalReport` rows); `PppFloatSolution` gains `solve_options`, the `PppFloatOptions` the solve ran with. `PppUnplacedObservation.message` states the reason in words.
- Labels read from a core enumeration that a newer core may extend (`BiasLookup.status`, `SbasDeparture.kind`, `SbasRefusedLine.reason`, `RtcmDeparture.kind`, `TdmWarning.kind`, `TdmDeparture.kind`, `TdmErrorDetail.kind`, `IonexWarning.kind`, `PppUnplacedObservation.reason`) give a variant this binding does not name its own name in the same case, where they gave `other` or `unknown`. `TdmErrorDetail.input_error_kind_name` names a `TdmInputErrorKind` the same way.
- IONEX: `Ionex.parse`, `Ionex.parse_str`, `Ionex.parse_with_warnings`, `Ionex.parse_str_with_warnings` and `load_ionex_with_warnings`. The `_with_warnings` forms return an `IonexParseResult` holding the product and an `IonexWarning` for each header record that summarizes the maps and disagrees with them or is absent (`EPOCH OF FIRST MAP`, `EPOCH OF LAST MAP`, `# OF MAPS IN FILE`, `INTERVAL`, an `IONEX VERSION / TYPE` that is not the first record, a missing mandatory record), for an `EXPONENT` carried from an earlier map into a map that does not restate it, and for a value field reading `nan`, which reads as non-available. `IonexDiagnosticEpoch` carries a warning's epochs without rounding. `Ionex.skipped_records` counts the records the reader passed over, `AUX DATA` blocks and unrecognized header records included.
- IONEX: `IonexHeader`, from `Ionex.header` and `TecGridSamples.header`, holds the descriptive header records (version, satellite system, `PGM / RUN BY / DATE`, `DESCRIPTION`, `COMMENT`, `INTERVAL`, `ELEVATION CUTOFF`, `OBSERVABLES USED`, `# OF STATIONS`, `# OF SATELLITES`, `# OF MAPS IN FILE` and `MAPPING FUNCTION` as an `IonexMappingFunction`), and the writer writes them back. `IonexHeader.mapping_declaration` and `Ionex.mapping_declaration` return an `IonexMappingDeclaration` separating a declared function from an absent record. `TecGridSamples(header=...)` and `Ionex.from_node_samples(..., header=...)` take a header.
- IONEX: `START OF HEIGHT MAP` blocks are read into `Ionex.height_maps`, `TecGridSamples.height_maps` and `TecSample.height_offset_km`, in kilometres above `HGT1`. `tec_mask`, `rms_mask` and `height_mask` on `Ionex` and `TecGridSamples` (with the aliases `tec_valid`, `rms_valid` and `height_valid`) mark the nodes that hold a value, and `has_rms` and `has_height` say whether the product carries those maps. `TecGridSamples` takes the masks as constructor arguments.
- IONEX slant delays: `IonexSlantPolicy`, made of an `IonexCoveragePolicy`, an `IonexMissingNodePolicy` (`STRICT`, or `RENORMALIZE`, which interpolates around non-available nodes with the weights of the nodes and maps that hold values renormalized and marks the value degraded) and an `IonexMappingPolicy` (`SINGLE_LAYER`, or `DECLARED`, which maps only with the factor the product declares). `Ionex.slant_delay_with_policy` and `ionex_slant_delay_with_policy` return an `IonexSlantDelayEvaluation` with its `IonexSlantDelayStatus` (`held`, `degraded` as an `IonexNodeGap` of `IonexMissingNodes`, `assumed_mapping` as an `IonexAssumedMapping`). `Ionex.slant_delays_batch_results` and `ionex_slant_delay_results` evaluate a list of `IonexSlantRequest`s and return one `IonexSlantBatchResult` per request, holding the evaluation or an `IonexSlantRefusal`. `ionex_slant_delay` is the module-level form of `Ionex.slant_delay`.
- TDM: `parse_tdm_kvn_with_policy` reads a message under a `TdmPolicy` and returns a `TdmParseResult` with the `TdmWarning` for each departure from CCSDS 503.0-B-2 the policy forgave; `Tdm.to_kvn_string_with_policy` and `encode_tdm_kvn_with_policy` write under a `TdmWritePolicy` and return a `TdmWriteResult` with each `TdmDeparture` written. Each policy axis is a `TdmLeniency` (`STRICT` or `FORGIVE`); `TdmWritePolicy.as_read` gives the matching reader policy. `encode_tdm_kvn` and `Tdm.to_kvn` are the strict writer.
- TDM: `TdmComment` keeps a comment's text with its place among the fields or records of its block. `TdmMetadata.from_raw`, `from_raw_with_policy`, `replace_raw` and `replace_raw_with_policy` build or replace metadata from ordered raw fields and positioned comments, the policy forms returning a `TdmMetadataResult` with every departure; `set_field`, `insert_field`, `append_field`, `remove_field`, `remove_field_at`, `add_comment` and the property setters edit metadata, each with a `_with_policy` form returning its departures. `TdmDataSection` gains `add_record`, `insert_record`, `remove_record` and record and comment setters; `Tdm` gains setters for its header items and segments, `set_segment` and `replace_segment`; `TdmSegment` and `TdmField` gain setters.
- TDM: `TdmWriteError` and `TdmValidationError`, subclasses of `TdmParseError`, and `TdmParseError.detail`, a `TdmErrorDetail` carrying the core error's kind, line, keyword, column, character, section, segment, epoch and the other fields it names, with `input_error_kind` as a `TdmInputErrorKind`. `TdmError` is an alias of `TdmErrorDetail`.
- RINEX OBS: `ObsHeader` exposes the rest of the header: `marker_number`, `marker_type`, `observer`, `agency`, the receiver and antenna numbers, types and version, `program`, `run_by`, `program_date`, `comments`, `n_satellites`, `declared_systems`, `rinex2_types`, `rinex2_system`, `signal_strength_unit`, `time_of_last_obs`, `prn_obs_counts`, `unretained_header_labels`, `scale_factors` (`ObsScaleFactor`), `leap_seconds` (`ObsLeapSeconds`, whose `time_system` is the identifier as written, `None` where the record leaves it out, with `BDS` and `BDT` kept apart) and `glonass_cod_phs_bis`, with a blank bias as `None`. `ObsHeader.declared_obs_codes` gives the lists that header declares, and `ObsHeader.glonass_code_phase_bias` returns a `GlonassBiasResult` whose `status` is `available`, `none`, `unknown` or `ambiguous`, with every conflicting bias in `corrections`.
- RINEX OBS: `RinexObs.header_at` and `RinexObs.header_timeline` (`ObsHeaderTimeline`) give the header in effect at an epoch, with the header records of every event at or before it laid over the file header. `RinexObs.skipped_records` counts the records and header contradictions the reader kept out. `ObsEpoch` gains `sats` and `cycle_slips` as `ObsValue`s with their LLI and SSI, `special_records`, `declared_record_count`, `rcv_clock_offset_s`, `epoch_picoseconds`, `cycle_slip_satellites` and `cycle_slip_count`; `CYCLE_SLIP_FLAG` names flag 6.
- RINEX OBS: `CarrierPhaseSeries.phase_shift_results` (`PhaseShiftResult`, with `status` `available`, `unknown` or `ambiguous`), `phase_shift_statuses` and `phase_shift_valid`. `ObsPhaseShift` gains `unrepresentable_satellites`, `covers_every_satellite` and `satellite_count`.
- RINEX OBS: `RinexObs.downgrade_to_rinex2` and `downgrade_to_rinex2` return a product a version 2 file states exactly with every `ObsDowngradeChange` made to reach it. `RinexObsWriteError`, a subclass of `RinexObsParseError`, carries the core refusal as a `RinexObsWriteErrorDetail`. See `docs/observations.md`.
- `Sp3.header` returns an `Sp3Header` with every header field the core retains, including the line-1 data-used descriptor, the `%c` file type and the first `%f` line's position/velocity and clock/rate bases, each `None` when its columns are blank. `Sp3.comments` and `Sp3.skipped_records` expose the retained comment text and the count of skipped entries.
- `Sp3.clock_record(satellite, epoch_index)` and `Sp3.clock_records_at(epoch_index)` return `Sp3ClockRecord` for a valid clock beside the missing-orbit sentinel, with its clock in seconds and in the file's microseconds, the paired `V` record's velocity and clock rate, and the record flags. Such a record is not a state and is never an interpolation node.
- `Sp3State.clock_rate_s_s` carries the clock rate of a velocity product through `Sp3.state`, the interpolant queries and the staleness selection.
- `Sp3WriteErrorDetail` carries the core `Sp3WriteError` variant name and every field of the refusal; see `docs/sp3.md`.
- `RinexClock` exposes the lossless clock model: `header_records` (`ClockHeaderRecord` with its exact text, label, reading and typed `ClockHeaderField`), `records` (`ClockRecord` of every type with its declared values, `surplus_values`, source line and reading), `version`, `layout`, `satellite_system`, `time_system`, `time_system_status`, `notices`, `record_count`, `source_line`, `series_rows` and `instant_series_rows`. `RinexClock.from_series_rows`, `from_instant_series_rows` and `from_clock_points` build products, and `ClockPoint` and `ClockRecord` can be constructed. `set_time_system`, `set_record_values`, `insert_record`, `remove_record`, `retain_records` and `edit_records` edit a product after the core validates the whole change. `to_rinex_string_with_policy` takes a `ClockWritePolicy` and returns a `ClockWriteResult` with each `ClockWriteDeparture`. See `docs/rinex-clock.md`.
- ANTEX products expose every retained record: `Antex.header` (`AntexHeader` with `AntexVersion` and the `AntexPcvTypeRecord` calibration type and reference antenna), `outer_comments`, `antenna_blocks`, `skipped_records`, `antenna_intervals` and `antenna_at`; `Antenna.leading_comments`, `calibrations`, `zenith_grid`, `has_frequency_count`, `comments`, `frequency_sections` and `frequency`; `AntexFrequency` with its PCV samples and RMS section. `AntexDateTime` keeps the exact validity fraction as `fraction_digits` and `fraction_scale` and as a `decimal.Decimal`. See `docs/antex.md`.
- `SppSolution.rejected_sats` lists the satellites an SPP solve excluded, with the core `RejectionReason` name.
- `RinexRtkArc.unresolved_carriers` and `RinexDualFrequencyRtkArc.unresolved_carriers` report, as `RtkRinexUnresolvedCarrier` with its `RtkRinexReceiver`, each measurement left out of an epoch because its phase observable has no carrier frequency; `RtkStaticArcSolution` and `RinexWideLaneFixedRtkSolution` carry the list for a solve made directly from RINEX.
- `SbasCorrectionStore.unassigned_mask_corrections` counts the corrections a GEO addressed to PRN-mask bits that name no satellite.
- `DtedTile.horizontal_datum` returns the DSI datum as a `DtedHorizontalDatum`. `TERRAIN_STORE_NULL_POSTING` is the stored value of a DTED null posting. `DtedTerrain.height_batch_with_validity` and `MmapTerrain.height_batch_with_validity` return heights with NaN, and a False validity mask entry, at each unknown elevation.
- `parse_ocean_loading_blq_block`, `parse_ocean_loading_blq_blocks`, `write_ocean_loading_blq_blocks`, `OceanLoadingBlqBlock` and `OceanLoadingBlqComment` read and write BLQ station blocks with their comment and column-order header lines in place. `OceanLoadingBlq` gains `amplitude_m` and `phase_deg`.
- `SppSolution` and `DgnssSolution` gain `pseudorange_variances_m2`, the RTKLIB `rescode` variance the solve weighted each used satellite by, and `weights`, the weight each carried in the reported solve. `RaimInput` takes and returns `variances_m2`, and `raim` and `qc_raim` take `variances_m2`. `RaimWeights.solution()` and `RaimWeights.is_solution`; the RAIM and FDE `weights` argument also takes a `RaimWeights` or the label `"solution"` or `"unit"`. `FdeResult` gains `raim`, the accepted solution's detection test, and `solution`. `FdeFaultUnresolvedError`, a subclass of `SolveError`, with `reason` (`exclusion_budget_exhausted` or `no_admissible_exclusion`), the last `solution`, the `excluded` satellites and its `raim`. The FDE entry points take `max_exclusions` and `max_exclusion_rms_m`, and `qc_raim_fde_design` takes `max_exclusion_rms_m`. `RAIM_DEFAULT_P_FA`, `FDE_DEFAULT_MAX_EXCLUSION_RMS_M`, `FDE_MIN_OBSERVATIONS` and `FDE_MIN_CANDIDATE_SATELLITES`.
- SP3 merge audit trail: `Sp3MergeReport` gains `omitted_epochs` (as `ClockInstant`s) and `omitted_epochs_j2000_seconds`, `arc_withheld`, `clock_omissions` (`Sp3ClockOmission`, with `reason` and `preferred_source`), `dropped_input_epochs` (`Sp3DroppedInputEpoch`), `single_source_fraction`, `provenance` and `continuity`, and `splices_influencing`. `Sp3MergeOptions` takes `provenance` (`Sp3ProvenanceMode` `SUMMARY` or `FULL`) and `verify_continuity` (`Sp3ContinuityOptions`, whose residual tolerance must be finite and non-negative); neither changes the merged product. Provenance is an `Sp3MergeProvenance` of `Sp3CellProvenance` cells with their `Sp3CellSelection`, `Sp3PrecedenceTransition`s and `Sp3ContributorCoverage`. The continuity post-condition is an `Sp3MergeContinuityReport` with its `Sp3ContinuityDefect`s (every field of each kind), `Sp3MergeContinuityViolation`s with their `Sp3MergeContinuityCell`s and sources, the merged product's `Sp3InterpolationNodes` and window-scoped `violations_influencing`, `splices_influencing` and `verdict`. `Sp3InterpolationNodes.for_sp3` and `selected_nodes` give the nodes an evaluation window's interpolations select. `Sp3MergeFlag.epoch` is the exact epoch. The continuity defect and violation dicts `Sp3.check_continuity` and the verdicts return carry each defect kind's own fields, and a violation's `cells` and `sources`.
- `Sp3.satellite_coverage()` returns an `Sp3Coverage`: the `Sp3EpochGrid` the product's epochs lie on and, for every satellite, an `Sp3SatelliteCoverage` with the `Sp3ChannelCoverage` of its positions and of its clocks as `Sp3CoverageSpan`s and `Sp3CoverageGap`s. `Sp3.epoch_instants` lists the product's epochs exactly.

### Changed

- **Breaking.** FDE (`qc_fde`, `qc_fde_broadcast`, `fde_broadcast`, `solve_spp_robust_fde`) chooses each exclusion by RTKLIB demo5 `raim_fde`'s leave-one-out rule, as the core does: each satellite of the flagged solution is left out in turn and the rest re-solved, and the re-solve with the smallest unweighted residual RMS, no larger than `max_exclusion_rms_m` (default 100 m) and using at least five satellites, is kept. It no longer removes the satellite with the largest residual, which removed healthy satellites when the fault sat on a satellite the geometry leans on. The budget is `max_exclusions`, default 1, RTKLIB's single exclusion, the core's name for it; the `max_iterations` argument is removed. `p_fa` defaults to `1e-3`, RTKLIB's `chisqr` alpha. A fault still detected when the loop stops raises `FdeFaultUnresolvedError`, where a `SolveError` carried only the statistic in its message. `qc_raim_fde_design` applies the same rule, and its `max_exclusions` defaults to 1 (`None` is unbounded).
- **Breaking.** RAIM tests residuals against the variances the solve weighted them by by default (`RaimWeights.solution()`), RTKLIB `valsol`'s `sum (v / sigma)^2`, where it assumed sigma = 1 m. `raim_for_solution` and FDE read the solution's `pseudorange_variances_m2` and clock count; `raim` and `qc_raim` refuse residuals without `variances_m2` with `ValueError` unless `weights` selects `"unit"` or per-satellite weights. `RaimWeights()` is the solution weighting. `RaimResult.reduced_chi_square` is `test_statistic / dof` in every mode.
- **Breaking.** Merged-SP3 report schema 3 records acquisition failures in one vocabulary shared with the Elixir interface, and `data.verify_merge_report` refuses any other spelling there; schemas 1 and 2 are still read with their earlier spellings. `data.AbsentCenter.reason` is `offline_cache_miss`, `product_not_published`, `checksum_mismatch` or `http_status` for a failed candidate (it was `offline_miss`, `candidate_not_found`, `checksum` or `http_status:<status>`), with the status in `http_status`, and `no_candidate` or `catalog_unavailable` when none was tried. A candidate failure no canonical reason describes is `unclassified`, with its raw text in the new `AbsentCenter.detail`, and a source failure no canonical type describes is `unclassified_failure`, with its raw type and text in the new `SourceFailure.detail`; the record carries `detail` exactly for those. An HTTP status (100-599) with no more specific failure raises `distribution.HttpStatusFailure`, a `TransportFailure` subclass whose code is `http_status`, where it raised a `TransportFailure` recorded as `transport_failure`. A response status outside 100-599 is no HTTP status (RFC 9110 section 15): it raises a `TransportFailure` of kind `http_<value>` with no `status`, and a recorded `status` or `http_status` is always 100-599, which `data.verify_merge_report` requires in every schema.
- `data.verify_merge_report` accepts a UTC `23:59:60.x` epoch in the spelling the core writes since 3.0.0, on the next day's boundary with a fraction in [-1/86400, 0) after a day that ends with a positive leap second, and a single-product schema 2 or 3 report holding a clock-only record, which it refused. It also refuses a continuity record with more findings than the pairs or residuals it checked, and a continuity gap threshold factor that is not greater than 1.
- `Sp3MergeOptions` no longer refuses a `target_epoch_interval_s` that is not a whole number of seconds. The merge takes any interval a whole number of 10-nanosecond ticks states and the core refuses the rest; the persisted merge-input identity still binds whole seconds only, and the core refuses a fractional interval there.
- **Breaking.** The robust (Huber) reweighting runs until it settles: `SPP_DEFAULT_ROBUST_MAX_OUTER`, the default `SppRobustConfig.max_outer`, is 100 instead of 5, a safeguard rather than a working budget. A reweighting that cycles stops with the new status `outer_oscillation`.

- Engine update: sidereon and sidereon-core 3.0.0, at core revision `e2fb3dfdc392d23087ed8aa1ee028a0056b4021b`. Every core breaking change below reaches Python as the core states it; the core CHANGELOG gives the reason for each.
- **Breaking.** `NmeaDiagnostics.skips` and `warnings` are lists of `FormatSkip` and `FormatWarning` instead of strings, and `NmeaDiagnostics` is `FormatDiagnostics`.
- **Breaking.** `BiasSet.code_osb_seconds`, `phase_osb_cycles`, `code_dsb_seconds` and `code_bias_model_m` return a `BiasLookup` whose `status` names the outcome (`available`, `absent`, `unsupported_scale`, `ambiguous`, `carrier_frequency_required`, `invalid_carrier_frequency`, `carrier_frequency_unknown`, `undefined_slope_reference`, `invalid_epoch`) instead of a float or `None`. A phase bias stated in nanoseconds needs `carrier_hz`. `BiasSet.time_scale` is `None` for a product with no usable time scale, and a lookup on such a product needs `time_scale`. `BiasRecord.is_phase` follows the observable code, so a phase bias stated in nanoseconds is a phase bias.
- **Breaking.** The Bias-SINEX readers are strict by default and raise `ValueError` for a file that departs from Bias-SINEX 1.00 or states another version; `BiasReadPolicy.LENIENT` reads it and reports each departure in `BiasSet.notices`. A CODE DCB title whose time-system label names no known scale is refused likewise.
- **Breaking.** TLE reading is strict by default: a column-69 digit that disagrees with the checksum, or a column 69 that is not a digit, raises `TleParseError` from `Tle`, `propagate_batch` and `look_angles_batch`, and `parse_tle_file` lists the record in `TleFile.rejected`. `TlePolicy.LENIENT` reads it and reports it in `checksum_warnings`. `ChecksumWarning.expected` is `None` except for a mismatching digit. `TleFile.skipped` counts every rejected entry, stray lines and orphan name lines included. `Tle.rev_number` is `None` for a blank field. `TleFit.catalog_number`, `mean_motion_dot` and `mean_motion_double_dot` are `None` when the fitted element set states none.
- **Breaking.** `Omm.mean_motion`, `norad_cat_id`, `ephemeris_type`, `classification_type`, `element_set_no`, `rev_at_epoch`, `bstar`, `mean_motion_dot`, `mean_motion_ddot` and `ccsds_omm_vers` are `None` when the message does not state them; the constructor no longer fills in `0`, `U`, `999`, `2.0` or zero derivatives. `parse_omm_json` and `parse_omm_xml` read one message and raise `OmmParseError` for a document holding several. `Omm.to_kvn_string`, `to_xml_string` and `to_json_string` raise `OmmParseError` for text the reader would not return unchanged; GP JSON carries one header comment, so any other comment raises. `SkippedOmm.norad_id` is `None` for a record without `NORAD_CAT_ID`.
- **Breaking.** `OpmCovariance` and `OemCovariance` hold the 21 lower-triangle values as read: they are built from `lower_triangle` and expose it, and `to_covariance6()` replaces the `matrix` property, since a matrix printed to a few digits can fall short of positive semidefinite while every value reads correctly. `Oem.skipped_states` is a list of `OemSkippedState` instead of a count. The OPM, OEM and CDM writers raise their parse error for text their reader would not return unchanged.
- **Breaking.** `decode_rtcm` reads a byte stream in full or raises `RtcmParseError` naming the first stray byte, CRC-24Q failure, trailing partial frame or undecodable frame; `decode_rtcm_stream` reads a noisy stream and reports each skip. The strict decoders refuse frame reserved bits that are not zero, trailing bits after a message's last field and an MSM cell mask over 64 bits. The RTCM encoders refuse every value they would otherwise truncate, fill or drop. `RtcmFrameSkip.reason` is also `departure`.
- **Breaking.** `ssr_store_from_rtcm` reads every readable frame under the lenient policy and returns an `SsrRtcmIngest` holding the store and an account of what was not read or not applied; `ssr_store_from_rtcm_strict` returns the store and refuses anything it cannot read and apply in full.
- **Breaking.** `SsrCorrectionStore.code_bias` and `phase_bias` take the signal as a RINEX 3 band and attribute (`"1C"`) or observation code (`"C1C"`) of the satellite's system, or a raw index with its `source`, instead of a bare index: biases are keyed by physical signal, so a Galileo HAS and an RTCM SSR record of different signals at one index no longer share an entry.
- **Breaking.** `SbasBlock.encode` raises `RtcmEncodeError` for a value the wire form cannot carry as held, and under the strict policy for a preamble other than 0x53, 0x9A and 0xC6, where it truncated or filled it. `decode_sbas_block` refuses such a preamble by default. `SbasCorrectionStore.ingest` refuses a message the wire form cannot carry. The SBAS log readers refuse a record whose declared message type differs from the type its message carries.
- **Breaking.** `BroadcastRecord.sv_accuracy_m` is `None` for a blank, unreadable or no-prediction accuracy, and `issue` and `issue_message` are `None` for a CNAV-family record, which states no issue of data. `encode_rinex_nav` writes `PGM / RUN BY / DATE` and raises `RinexNavWriteError` for a set holding both a CNAV-family record and an unclassified Galileo record. `NavMessage` gains `NAVIC_LNAV` and `GALILEO_UNCLASSIFIED`.
- **Breaking.** `SpkState.velocity_km_s` is always an array: Type 2 segments return the derivative of the position Chebyshev expansion, as CSPICE `SPKE02` does. `Spk.state` selects segments and joins chains as CSPICE `SPKSFS` and `SPKGEO` do, and a query whose target equals its center returns the zero state.
- **Breaking.** `SpaceWeatherTable.sample_at_with_policy` defaults to `require_geomagnetic=True`, the core default: an Ap value the file does not state is refused unless the caller allows it. A row whose F10.7 flux qualifier states no observation reads as `ObservationClass.NOT_OBSERVED` and is refused unless `allow_not_observed` is set. Drag reads a table under the same default policy.
- **Breaking.** Event searches and DGNSS raise `Ut1OutsideCoverageError` for an instant outside the UT1 table; SBAS protection levels raise it for a satellite position refused that way.
- **Breaking.** `PppFloatSolution.epoch_clocks_m` and `PppFixedSolution.epoch_clocks_m` hold one clock per solved epoch, in `solved_epoch_indices` order. A PPP observation whose code is zero or negative is left out before the solve and listed in `unplaced_observations`.
- **Breaking.** SPP, the static solve, DGNSS, the tightly coupled fusion code, carrier-phase and range-rate rows, PPP and the RINEX RTK arc builders place each satellite at the transmission epoch its pseudorange gives, `t_tx = (t_rx - P / c) - dts`, as RTKLIB `satposs` places it, and range the unrotated state there with the first-order Sagnac term, as RTKLIB `geodist` does. Solutions move by the receiver clock times each satellite's range rate: nothing measurable on a steered receiver clock of about 10 ns, and decimetres of range on an epoch whose receiver clock is 0.48 ms. The broadcast clock a positioning model reads no longer carries the single-frequency group delay, which the SPP, DGNSS and fusion code models subtract from single-frequency code, as RTKLIB `prange` does, so a single-frequency broadcast SPP solution is unchanged; SPP on ionosphere-free code applies none.
- **Breaking.** SPP, DGNSS, the static solve and the tightly coupled fusion code rows add the relativistic clock term `-2 r·v / c²` to a precise (SP3 or interpolated) satellite clock, as RTKLIB `peph2pos` does; they used the clock as written. Solutions on precise sources move by metres to tens of metres: the SPP trace solve in `tests/test_spp.py` moves by 19.75 m, and the three-epoch static solve in `tests/test_017_domain_exposure.py` by 13.2, -2.5 and 14.5 m in ECEF with its residual RMS going from 0 to 3.01 m, because the trace inputs came from a model without the term. A satellite within 1 ms of the end of the product's coverage, where the term cannot be formed, is declined.
- **Breaking.** `build_rinex_rtk_arc` and `build_dual_frequency_rinex_rtk_arc` place each receiver's satellites from that receiver's own pseudoranges, as RTKLIB `rtkpos` calls `satposs` per receiver, where they took the reception epoch less the pseudorange over `c` rounded to whole microseconds with no satellite clock. A satellite is left out of an epoch where the source has no clock for it or its pseudorange is not a positive distance. The elevation mask is taken at the base, from the satellite placed from the base's pseudorange, as RTKLIB `selsat` masks.
- **Breaking.** `dgnss_solve` places each rover satellite from the rover's raw pseudorange, as RTKLIB `rtkpos` calls `satposs` with the rover's own observations, and forms the residual from the corrected pseudorange.
- **Breaking.** The fusion range-rate rows add the rate of the first-order Sagnac term the code rows' ranges carry, from the placed satellite position and velocity and the receiver position and velocity.
- **Breaking.** `solve_spp_with_doppler_velocity` reads each Doppler satellite at the transmission epoch of its pseudorange, the state the position solve used, with the same Sagnac rate term, as RTKLIB `estvel` forms its rows from the `satposs` states. A Doppler satellite without a pseudorange has no row. `solve_velocity`, which has no pseudoranges, keeps the geometric light-time prediction at the reception epoch.
- **Breaking.** `broadcast_comparison` and `broadcast_comparison_window` add the relativistic term to the precise clock they compare a broadcast clock with, and compare against a broadcast clock without the group delay, so their clock statistics move by both.
- **Breaking.** SPP and the static solve select, mask and weight the satellites at every iterate, as RTKLIB `estpos` re-runs `rescode` at every iteration, where they selected once at the initial guess. A pass whose selection is the one the last pass used takes RTKLIB's least-squares step, and the solve ends with the first such step below 1e-4 m, so the position is a fixed point of the RTKLIB iteration; a solve that has not ended after 10 passes raises `SelectionUnsettledError`. `SppSolution.status` and `StaticSolutionMetadata.status` read `selection_settled` for such a solve and `outer_budget_exhausted` for a robust solve whose reweighting budget ran out, with `converged` false; they describe how the whole solve ended, not its last trust-region solve, and `iterations` counts the trust-region iterations of every solve plus one per step. `used_sats`, `rejected_sats`, the residuals, DOP, covariance and geometry diagnostics are those of the last selection at the reported position. A cold start from the geocentre keeps every satellite with an ephemeris on its first pass and masks from the next, so the coarse search lands on the warm-start solution. Solves whose initial guess was not their solution move: the SPP goldens by about 1e-5 m, a coarse-search solve by up to 0.88 m. The broadcast ionosphere delay is not applied for a receiver more than 1 km below the ellipsoid or a satellite at or below its horizon, and the augmentation-grid delay not more than 100 m below it.
- The SPP seed of `solve_ppp_auto_init_float` and `solve_ppp_auto_init_fixed` takes each GLONASS observation's frequency channel, where it took none.
- **Breaking.** `Tle.to_lines` and the TLE writers spell B* and the second mean-motion derivative as python-sgp4's `export_tle` does: the five significant digits correctly rounded with ties to even (3.21675e-9 is `" 32168-8"`, where it was `" 32167-8"`), a zero B* as `" 00000+0"` and a negative-zero B* as `"-00000+0"`, a second derivative at exponent zero with a `-0` exponent, and below 1e-10 the digits at exponent -9 rounded from the exact value. A negative value whose digits round to zero, and a negative-zero first derivative, keep their sign. An OMM's B* and second derivative are quantized with the same digits; a value no TLE field holds passes through unquantized, and only the TLE writer refuses it.
- **Breaking.** An OMM whose epoch is a whole number of microseconds is initialised as python-sgp4 2.22's `sgp4.omm.initialize` initialises it, which Skyfield's `EarthSatellite.from_omm` uses: the epoch as python-sgp4 gives it (NAVSTAR 43 and GALAXY 15 move by about 0.3 microseconds), the mean motion converted as `n / 720 * pi`, and B* and the second derivative as stated. An OMM with a finer epoch, or with an exact SGP4 epoch, is bridged as a TLE as before.
- **Breaking.** Pass prediction and look angles propagate SGP4 at the split Julian date Skyfield 1.54 uses for the same UTC instant, bit for bit, where they split at civil midnight; the fixtures `pass_finder.json` and `sgp4_topocentric.json` move with it. TLE propagation accepts that split, whose fraction is negative for the seconds before each UTC noon.
- **Breaking.** The 1997 and 1999 leap seconds are dated 1997-07-01 and 1999-01-01, as IERS Bulletin C dates them; they were dated 1997-01-01 and 1998-01-01, so every UTC conversion from 1997-01-01 to 1997-06-30 and from 1998-01-01 to 1998-12-31 was one second off, and `23:59:60` was accepted on the wrong days.
- RINEX clock GPS seconds (`ClockPoint.gps_seconds`, `RinexClock.series_rows`, `civil_to_gps_seconds`) are the `f64` nearest the GPS second count a tag states, rounded once; they missed it by one unit in the last place for about one microsecond epoch in seven from 2014 to 2048. `ClockRecord` civil epochs are the `f64` nearest the stated second, and a writer allowed to round a sub-microsecond second rounds to the nearest microsecond. NMEA epoch instants take the `f64` nearest the stated seconds.
- The RTK fixture `tests/fixtures/rtk_wtzr.json`, the CDM fixture `cdm.json`, the OMM fixture `omm.json`, the pass-finder fixture `pass_finder.json` and the PPP fixture `ppp_esbc.json` are regenerated from the core. The SPP, QC, static, velocity, SPP-Doppler, RTK reference-station, fusion, DGNSS, PPP, PPP-correction and scenario tests compare with `tests/fixtures/core_goldens.json` and the `expected` blocks of `ppp_esbc.json`, which the new `scripts/core_goldens` and `scripts/ppp_esbc_expected` programs write from the core, in place of bit patterns and tolerances written into the tests. Both programs pin the core by git revision and write it into their output as `core_revision`.
- **Breaking.** An IONEX value a file gives as `9999`, which IONEX 1 defines as non-available, is `NaN` in `Ionex.tec_maps`, `rms_maps` and `height_maps` and in the matching `TecGridSamples` arrays, with `False` in the mask, and `TecSample.vtec_tecu` and `rms_tecu` are `None` for it; it read as 999.9 TECU at the default exponent and the slant delay interpolated it. `TecSample(vtec_tecu=...)` is optional. `TecGridSamples` refuses a `NaN` or infinite value that no mask marks as absent. A slant delay whose interpolation weights a non-available node raises `SolveError` under the default `IonexMissingNodePolicy.STRICT`.
- **Breaking.** An IONEX slant delay maps vertical TEC with the single-layer `1/cos(z')` whatever the product's `MAPPING FUNCTION` declares, and reports a product declaring anything but `COSZ` in `IonexSlantDelayStatus.assumed_mapping`; the CODE, ESA, JPL, UPC and EMR final GIMs declare `NONE` or `MOD`. Under `IonexMappingPolicy.DECLARED`, a product whose code defines no factor raises `SolveError`, and so does a product whose height maps give different heights or a non-available height, under either mapping policy. A product whose height maps give every node one height uses `HGT1` plus that height.
- **Breaking.** An IONEX axis is read in the direction its step gives, so `Ionex.lat_nodes_deg`, `lon_nodes_deg` and the `TecGridSamples` axes hold an ascending latitude axis as the file gives it, where such a file was refused. A slant delay interpolates across the longitude seam of a grid that closes the circle, where a query past the last longitude was refused or held.
- **Breaking.** `Ionex.to_ionex_string` raises `ValueError` for a value, axis or header field its IONEX field cannot hold exactly, where it rounded values to the header exponent and wrote fields past their columns. It writes the header records the product holds, `EPOCH OF FIRST MAP`, `EPOCH OF LAST MAP`, `# OF MAPS IN FILE` (as the file stated it, for a product read from one), `MAP DIMENSION` and `END OF FILE`, and lays records out in the IONEX 1 columns.
- **Breaking.** The IONEX reader reads values in their `16I5` columns and places each band by its own `LAT/LON1/LON2/DLON/H` record, and refuses with `IonexParseError` a band off the header grid, a node given twice or left without a value, a map numbered out of order, an RMS or height map naming no TEC map, a `MAP DIMENSION 3` product, and a non-ASCII character in a data record. An epoch at hour 24 with a zero minute and second reads as 00:00 of the next day.
- **Breaking.** `parse_tdm_kvn` reads the lines and characters CCSDS 503.0-B-2 defines and refuses, with `TdmParseError` and its `detail`, a character outside printable ASCII, a line over 254 characters, a last line without a terminator, a missing mandatory keyword (`CCSDS_TDM_VERS`, `CREATION_DATE`, `ORIGINATOR`, `TIME_SYSTEM`, a `PARTICIPANT_n`), an empty data section, an empty value, a version outside `x.y`, a keyword outside its section's table or out of table order, an indexed keyword outside its range, a keyword repeated with different values, a `PATH` naming an undefined participant, records out of time order, a repeated record, and a timetag outside the 4.3.9 forms. `TdmPolicy` forgives the departures that change no value; nothing that changes what the message says is forgiven.
- **Breaking.** `Tdm.comments`, `TdmMetadata.comments` and `TdmDataSection.comments` are lists of `TdmComment` instead of `str`, and a comment is written back where it was read instead of at the top of its block. The constructors take a `TdmComment`, a `str`, or a `(text, before_record)` pair.
- **Breaking.** `TdmMetadata(fields, comments=None)` builds metadata from its ordered raw fields and raises `TdmValidationError` for fields the writer would refuse; `participants`, `mode`, `paths`, `timetag_ref`, `time_system` and `range_units` are read from those fields and are no longer constructor arguments.
- **Breaking.** `Tdm.to_kvn_string` raises `TdmWriteError`, a subclass of `TdmParseError`, for a message the reader would refuse or read back as another message, including a field or comment the KVN form cannot carry, where it wrote it. The writer terminates the last line.
- **Breaking.** `RinexObs.to_rinex_string` and `SyntheticObservationSet.to_rinex_string` raise `RinexObsWriteError` and return text only when reading it back gives the product, field by field. They dropped, rounded, wrapped or truncated what a file could not carry and returned the text anyway. A version 2 product whose code lists no version 2 names read as, or which carries `SYS / SCALE FACTOR` records, is refused; `downgrade_to_rinex2` writes it.
- **Breaking.** `ObsEpoch.epoch` is `None` for an event whose epoch fields are blank, which RINEX 2.11 and 3.05 allow and the reader refused. A flag 6 epoch's cycle slips are read into `ObsEpoch.cycle_slips` and never into the observation rows.
- **Breaking.** The header records an event epoch carries take effect for the epochs after it. `ObsHeader.obs_codes` is the union of every list the file declares for a constellation, and epoch values are index-aligned to it; `carrier_phase_rows` uses the header in effect at its epoch.
- **Breaking.** `ObsPhaseShift.code` is `None` for a record naming only its constellation, which RINEX 3.05 section 5.2.12 gives where the alignment is unknown, and `correction_cycles` is `None` for a blank correction. `CarrierPhaseSeries.phase_shift_cycles` is `NaN` where the header states no one correction: a constellation-only record, or one header block giving the code different corrections. From RINEX 4.00, which says the records should be ignored, every row reads 0 cycles and every GLONASS bias `none`.
- **Breaking.** A header block giving one value two different readings is refused, naming the label, for `INTERVAL`, the marker, position, antenna, receiver, observer and signal-strength records, two scale factors for one code, and two channels for one GLONASS slot; phase shifts and GLONASS biases that disagree are kept and read as `ambiguous`. A `LEAP SECONDS` time-system identifier the file's version does not permit is refused.
- **Breaking.** `Sp3.to_sp3_string` raises `Sp3WriteError`, a subclass of `Sp3ParseError` and `ValueError`, when a value cannot be stated in its fixed columns without changing it, instead of rounding it. A mean or median merge usually holds positions finer than the millimetre record column. `data.write_sp3` and `data.fetch_merged_sp3_file` write nothing in that case.
- **Breaking.** SP3 merges keep a clock-only record where a satellite's orbit is missing or quarantined but its clock reached a consensus. Its `Sp3AgreementMetric` has `position_members` 0 and `position_rms_m` and `position_max_m` `None`. `Sp3EpochAgreement.position_rms_m`, `position_max_m` and the matching `per_epoch_agreement` tuple entries cover only the epoch's multi-source position cells and are `None` for an epoch with none, which previously reported 0.0. `Sp3MergeReport.position_agreement_max_m` covers the cells that carry an orbit.
- **Breaking.** `data.MergeReport.to_dict()` writes merged-SP3 report schema 3. It keeps schema 2's agreement, with those `None` values, and adds what the merge did not write (`dropped_input_epochs`, `omitted_epochs`, `arc_withheld`, `clock_omissions`) and the `continuity` and `provenance` records, each `None` when the merge was not asked for it; its merge policy is policy schema 2, which records the `verify_continuity` and `provenance` options (they change neither the product nor the stable input identity). `data.verify_merge_report` verifies each new field against the agreement and the policy (for example an omitted epoch holds no accepted cell, a withheld cell only arises under satellite-arc precedence, a clock omission states whether its cell has a clock as the agreement does, a continuity record holds one violation per defect with the cells the defect rests on, and full provenance accounts for every accepted cell, each source's coverage and every transition), and still verifies schema 2 and schema 1 records, each with exactly its own fields, by the rules they were written under.
- **Breaking.** `RinexClock.to_rinex_string` restates a product read from text byte for byte, line terminators included, where it wrote a three-line header and the `AS` series only; `AR`, `CR`, `DR` and `MS` records, every header record, and after a lossy read the lines that did not read are kept and written. `RinexClock.time_scale` is `None` when the time system resolves to no scale, and a `GLO` product is UTC. Record epochs keep every digit of their seconds field, and QZSST samples project to GPS seconds.
- **Breaking.** `RinexClock.clock_s` raises `RinexClockQueryError`, now a subclass of `RinexClockParseError` and `ValueError`, so the catch it had still holds. `RinexClockWriteError` also subclasses `SidereonError`. Record, point, construction and edit refusals raise the new `RinexClockEditError`. GPS seconds outside the civil years 1 through 9999 raise `RinexClockQueryError` instead of `PanicException`.
- **Breaking.** `ClockEpoch` accepts a `23:59:60` label on a day that ends with a positive leap second, which a UTC or `GLO` product answers; it refused every label that names no GPS-time epoch. `ClockEpoch.gps_seconds` is `None` for such a label.
- **Breaking.** `Antex.to_antex_string` raises `AntexWriteError`, a subclass of `AntexParseError` and `ValueError`, when the core refuses to write the product without loss, with the core error as `detail` and its `field` and `reason` on the exception. Parse refusals set `detail` on `AntexParseError`. `Antenna.pco`, `pcv` and `frequency` raise `AntexQueryError`, a `ValueError`, with `detail`; a label with differing sections is refused as `AmbiguousFrequency`.
- **Breaking.** `Antenna.dazi_deg`, `zenith_start_deg`, `zenith_end_deg` and `zenith_step_deg` are `None` for a block without the record, where they were `0.0`. `Antenna.frequencies` lists section labels in file order, repeats included. ANTEX millimetres become metres as `mm * 1e-3`, as RTKLIB reads them, which moves about one value in seven by one unit in the last place. A `VALID FROM` or `VALID UNTIL` second of 60 is refused.
- **Breaking.** An ionosphere-corrected SPP or static solve excludes a satellite it has no carrier frequency for - a GLONASS satellite with no channel or a channel outside `-7..=6` - and reports it as `IonosphereCarrierUnresolved` instead of failing the solve with `SolveError`. RINEX RTK arcs leave such a satellite out of its epoch instead of failing the arc.
- **Breaking.** `RtcmMessage.encode`, `RtcmMessage.to_frame` and `SsrMessage.encode` raise `RtcmEncodeError`, a subclass of `RtcmParseError` and `ValueError`, for fields the message's bit layout cannot state, such as an MSM satellite id outside the 64-bit mask; these were written as a different mask or satellite.
- **Breaking.** Terrain lookups that weight a DTED null posting raise `TerrainError`, a subclass of `SidereonError` and `ValueError`, naming the tile and posting in a `TerrainErrorDetail`, and so does a lookup from a tile on a horizontal datum other than WGS84. Other terrain lookup and DTED tile refusals raise `TerrainError` with the same messages as before; a batch lookup sets `point_index`. `data.hgt_to_dted` writes SRTM voids as the DTED null instead of 0 m, and `data.fetch_dted` fetches and converts again a cached tile whose provenance names the converter that wrote voids as 0 m.
- **Breaking.** Satellite tokens take the shared `01`..`99` range for every constellation, so `satellite_id_to_sbas_prn` returns `None` for `S59`..`S99` instead of raising.

### Fixed

- `TdmPath.participants`, `SbasFastCorrections.udrei`, `SbasIntegrity.iodf`, `SbasIntegrity.udrei`, `SbasFastDegradation.ai` and `SbasMixedFastCorrections.udrei` return a `list[int]`, as their stubs declare. They returned `bytes`.

## [2.1.1] - 2026-09-22

### Fixed

- CODE predicted ionosphere maps resolve to the archive AIUB now serves them
  from. `cod_prd1` is `CODE/IONO/PRD/COD0OPSP0D_<date>0000_01D_01H_GIM.INX.gz`
  and `cod_prd2` is `CODE/IONO/PRD/COD0OPSP1D_<date>0000_01D_01H_GIM.INX.gz`;
  the `CODE/IONO/P1/<year>` and `CODE/IONO/P2/<year>` `COD0OPSPRD` trees they
  were read from stopped receiving issues after 2026-09-21 and are now empty,
  so every predicted-IONEX request (`predicted_ionex`, `fetch_ionex` with
  `cod_prd1`/`cod_prd2`, the cross-line walk) returned not-published. For the
  dates both layouts carried the objects decompress to the same bytes. The two
  lines now carry distinct official filenames, so their identities and cache
  paths differ by name as well as by prediction horizon. Publication status
  counts only objects under `CODE/IONO/PRD/`, not the rolling copies CODE keeps
  at the tree root.

### Changed

- Engine update: sidereon 2.1.1 / sidereon-core 2.1.1.

## [2.1.0] - 2026-09-05

### Added

- Configurable SP3 coverage-gap interpolation policy (`gap_threshold_factor`, default 1.5):
  - `load_sp3(..., gap_threshold_factor=None)` loads SP3 products with an explicit gap threshold factor.
  - `Sp3.gap_threshold_factor` reads the active factor; `Sp3.with_interpolation_options(factor)` returns a copy with the updated policy.
  - `Sp3.check_continuity(..., gap_threshold_factor=None)` and `Sp3.continuity_verdict(..., gap_threshold_factor=None)` accept an optional gap threshold factor override.
  - `PreciseEphemerisSamples.from_samples(..., gap_threshold_factor=None)` preserves or overrides the factor; `PreciseEphemerisSamples.gap_threshold_factor` and `with_interpolation_options(factor)` inspect and update it.
  - `PreciseEphemerisInterpolant.from_sp3(..., gap_threshold_factor=None)`, `from_samples(..., gap_threshold_factor=None)`, and `from_precise_ephemeris_samples(..., gap_threshold_factor=None)` accept an optional factor; `PreciseEphemerisInterpolant.gap_threshold_factor` and `with_interpolation_options(factor)` inspect and update it.
  - `Sp3.precise_interpolant_artifact_bytes(gap_threshold_factor=None)`, `build_precise_interpolant_artifact_bytes(sp3, gap_threshold_factor=None)`, and `PreciseInterpolantArtifact.gap_threshold_factor` serialize, build, and inspect precomputed artifacts with the interpolation policy.

### Changed

- Engine update: sidereon 2.1.0 / sidereon-core 2.1.0. Additive upstream release: the SP3 coverage-gap threshold is now a validated, product-carried policy (`Sp3InterpolationOptions`, default 1.5 and bit-identical to before), the SP3 window-scoped continuity reach is derived from the interpolator's actual selectable node spans, and RINEX 4 CNAV week/TOW round trips are stable at the week boundary.

## [2.0.0] - 2026-09-03

### Changed

- Engine update: sidereon 2.0.0 / sidereon-core 2.0.0.
  - Core options and configuration structs are now marked `#[non_exhaustive]`;
    all struct initializations in the Python binding now use explicit
    constructor functions (`::new(...)` or `::default()`) followed by field
    assignments to ensure forward compatibility against future field additions.
  - Core error handling transitioned to typed error enums (including
    `terrain::DtedTileError`, `ionex::tec_grid::TecGridError`, and
    `astro::propagator::dense_output::DenseOutputError`), with error strings
    preserved across the Python interface boundary.

### Changed

- Engine update: sidereon 1.4.1 / sidereon-core 1.4.1 uses portable numerical
  kernels for bit-identical results across x86_64 and arm64. It preserves the
  1.3.3 optimality diagnostics and evaluation counts while iterative-fit
  outputs move only within the documented last-bit differences.

## [1.3.3] - 2026-08-30

### Fixed

- `parse_archive_listing` no longer holds the interpreter lock while it works,
  so other threads keep running during a large parse. Against the previous
  engine a 400k-row body held the lock for ~183 s.

### Changed

- Engine update: sidereon 1.3.3 / sidereon-core 1.3.3. Archive-listing parsing
  is no longer quadratic (154 s to 0.23 s on AIUB's ~426k-row listing), and
  transcendental math is bit-identical across x86_64 and arm64.

## [1.3.1] - 2026-08-29

### Changed

- Engine update: sidereon 1.3.1 / sidereon-core 1.3.1. This release keeps the
  shared release number across the language interfaces, which ships the Go
  interface relicense from Apache-2.0 to MIT. No interface API changes.

## [1.3.0] - 2026-08-29

### Changed

- Engine update: sidereon 1.3.0 / sidereon-core 1.3.0. This release keeps the
  shared release number across the language interfaces, which now include a Go
  interface. No interface API changes.

## [1.2.0] - 2026-08-28

### Changed

- Engine update: sidereon 1.2.0 / sidereon-core 1.2.0, which corrects lenient
  RINEX 4 CNAV decoding and RTKLIB SBAS wire-form preservation. No interface
  API changes.

## [1.1.1] - 2026-08-26

### Changed

- Engine update: sidereon 1.1.1 / sidereon-core 1.1.1, the coordination
  release restoring the shared release number across the language interfaces.
  No numerical, algorithmic, or API changes.

## [1.1.0] - 2026-08-24

### Added

- Source localization now exposes `SourceLocateOptions(include_influence=...)`;
  setting it to `False` skips per-sensor leave-one-out solves and returns an
  empty influence list while preserving the primary solution exactly.
- `closed_form_initial_guess()` names the source-localization seed accurately.
  `chan_ho_initial_guess()` remains available as a deprecated Python alias.

### Changed

- `SourceSensorInfluence.score` is now the larger absolute value of the full
  and leave-one-out residuals divided by the timing sigma; robust downweighting
  is reported separately by `loss_weight`.

## [1.0.1] - 2026-08-22

### Changed

- engine update: sidereon-core 1.0.1 with trust-region-least-squares 0.10.0 (unified fail-closed HostNumerics backend seam; host power dispatch reproduces NumPy's stride-0 scalar-exponent fast paths bit-for-bit). No interface API changes.

## [1.0.0] - 2026-08-21

Sidereon 1.0.0 across every interface; additions arrive without breaking
existing callers from here.

### Added

- Exact-cache single-flight coalescing on the cache surface: Hit/Owner
  outcomes, owner heartbeat and publish, typed timeout errors.
- Window-scoped continuity verdicts: `Sp3.stencil_extent()`,
  `Sp3.continuity_verdict(...)`, and the merge-report equivalent, with
  the stencil reach derived from the interpolator itself.
- `sidereon.data.next_issue_due()`: network-free next nominal issue for
  cataloged product lines.

### Changed

- Engine pinned to `sidereon-core` 1.0.0.

## [0.39.1] - 2026-08-11

### Fixed

- DTED terrain lookups compute the grid cell and intra-cell fraction in
  exact integer arithmetic (engine fix): the binary64 scaling product
  rounded away up to 4096 ULP of the fraction and could flip a
  coordinate strictly below a posting into the next cell's stencil.
  No API change; heights at dyadic-exact coordinates are byte-identical.

### Changed

- Engine pinned to `sidereon-core` 0.39.1.

## [0.39.0] - 2026-08-10

### Added

- `MmapTerrain.from_path_attested()` and
  `PreciseInterpolantArtifact.from_path_attested()`: open a large mapped
  artifact with a caller-attested content checksum instead of the
  O(payload) hash pass, for callers who already hold a trustworthy
  measurement (fs-verity, signed manifest, content-addressed store).
  `digest_provenance()` reports `"verified"` or `"attested"` and
  `verify()` escalates to the full hash on demand. A malformed claim
  raises `ValueError`; it never silently falls back to hashing.

### Changed

- Engine pinned to `sidereon-core` 0.39.0.

## [0.38.0] - 2026-08-09

### Changed

- `MmapTerrain.from_path()` and `PreciseInterpolantArtifact.from_path()`
  now memory-map the file read-only instead of reading it into memory, so
  opening a 30+ GB terrain store no longer costs its size in process
  memory. No API change: existing callers get this by upgrading. Verified
  to return identical heights to the byte-based constructors.

  `from_bytes()` still copies, and deliberately so: a `#[pyclass]` cannot
  borrow from an object whose lifetime Python controls. For a large
  artifact, use `from_path()`.

- Engine pinned to `sidereon-core` 0.38.0 with its `mmap` feature enabled.

## [0.37.0] - 2026-08-09

### Added

- `Sp3.check_continuity()` attests that a parsed or merged product is
  physically continuous, or reports each violation with its epochs and
  magnitude. Two checks with different jobs: a physical earth-fixed speed
  gate whose bound is a true upper bound for the orbit class, so it cannot
  false-positive and catches gross corruption; and a hold-out
  interpolation residual, which supplies the sensitivity a speed gate
  structurally cannot - adjacent GNSS MEO epochs are hundreds of
  kilometres apart, so a metre-scale splice moves the implied speed by a
  fraction of a percent. Reports rather than refuses.

### Changed

- Engine pinned to `sidereon-core` 0.37.0.

## [0.36.3] - 2026-08-04

### Fixed

- Updated `sidereon` and `sidereon-core` to 0.36.3: `parse_archive_listing`
  accepts AIUB whole-tree CSV rows with spaces in unrelated object paths
  instead of rejecting the entire live 426k-row listing over one such row.
  Found by downstream 0.36.1 verification.

## [0.36.2] - 2026-08-04

### Added

- Anonymous-FTP transport (stdlib `ftplib`, no new dependency) for cataloged
  `ftp://` archives, at parity with the Elixir interface: the same bounded
  semantics as HTTP (connect timeout, streamed byte cap surfacing as the
  same typed validation failure, FTP 550 mapped to archive absence like an
  HTTP 404), directory URLs fetching `LIST` text for the core's
  closed-dialect listing parser, and the same retry policy. This makes the
  Wuhan `wum_nrt` hourly line acquirable from Python through the exact
  cache-first acquisition path, with full provenance.

### Changed

- Updated `sidereon` and `sidereon-core` to 0.36.2 (version-alignment engine
  release; no engine changes).

## [0.36.1] - 2026-08-04

### Fixed

- Caller-built product identities now accept the `WUM` publisher token and
  the `near_real_time` solution class introduced by core 0.36.0, so
  `wum_nrt` artifacts round-trip through exact acquisition and merge
  provenance. 0.36.0 rejected them at identity parsing.

## [0.36.0] - 2026-08-04

### Added

- Publication-lag resilience surface over core 0.36.0:
  `data.predicted_ionex_line_candidates` (the opt-in CODE `P1`/`P2`
  cross-line walk for one map date, never a neighboring day's map, each
  candidate keeping its own line identity), `data.parse_archive_listing`
  (closed dialect detection - an unrecognizable listing body raises rather
  than reading as "nothing published"), `data.newest_published_product`,
  `data.publication_listing_urls`, `data.published_issue_age`,
  `data.resolve_first_published`, and the `PublishedObject` /
  `PublishedProduct` dataclasses. `observed_at` is the archive-reported
  modification text, verbatim.
- `data.fetch_ionex(..., cross_line=True)` walks the sibling predicted line
  for the same map date before falling back a day, cache-first, with
  provenance naming the line actually served. Off by default; the
  single-line request stays fail-closed.
- The Wuhan MGEX near-real-time orbit line (`wum_nrt`, hourly
  `WUM0MGXNRT` 02D/05M over anonymous FTP, archive-verified from
  2024-07-03) flows through the catalog surface: `centers()`,
  `ops_ultra_sp3`, ultra-issue selection, and the `near_real_time`
  solution class.

### Changed

- Updated `sidereon` and `sidereon-core` to 0.36.0.

## [0.35.0] - 2026-07-24

### Added

- Observation QC reports now expose their compact core lint findings through
  `ObservationQcReport.lint_findings` and `ObservationQcFinding`, matching the
  lint information already present in the serialized report.

### Fixed

- Default observation QC now treats a RINEX `INTERVAL` of zero as the
  standards-defined unavailable value, reports `OBS-H19` at informational
  severity, and infers cadence from body epochs when possible. Negative parsed
  values, and non-finite values in programmatically constructed core headers,
  report `OBS-H20` as invalid metadata. Neither kind is used for calculations;
  an unresolved cadence remains explicit when the body cannot supply one.
  Explicit caller interval overrides must still be finite and positive.
- Opt-in interval repair replaces unavailable or invalid source metadata when
  cadence can be inferred and removes it when cadence is unresolved. Default
  repair continues to preserve source `INTERVAL` metadata.

### Changed

- Updated `sidereon` and `sidereon-core` to 0.35.0.

### Compatibility

- This is an additive report surface and a source-metadata compatibility fix.
  Existing Python call signatures and explicit option validation are unchanged.
  Positioning, orbit, and other solver numerical kernels are unaffected.

## [0.34.0] - 2026-07-21

### Added

- Added `data.sp3_content_start_convention`, returning the core-backed
  `Sp3ContentStartConvention` value and its exact offset in seconds. The query
  enforces each center's issue schedule and exposes the historical GFZ
  ultra-rapid transition without duplicating catalog policy in Python.
- Added `data.supported_samples`, a product-, date-, and issue-aware query for
  officially cataloged sampling tokens. Explicit product construction enforces
  the same result before deriving a filename, URL, identity, or cache key.

### Fixed

- Exact SP3 parsing and acquisition now accept a complete `EOF` logical record
  padded with ASCII spaces through the 80-column interoperability limit,
  including LF and CRLF line endings. Malformed EOF-like records, nonblank
  trailing data, and missing terminal records continue to fail closed in the
  shared Rust core. Python acquisition also continues to reject truncated
  compressed products before exact parsing or cache publication.
- Python's bounded gzip decoder now accepts complete RFC 1952 multi-member
  archives, applies one cumulative decompressed-byte cap, and verifies every
  member's end marker, CRC32, and ISIZE. Truncated or corrupt later members and
  non-member trailing bytes remain terminal integrity failures. Exact-product
  acquisition and the legacy fetch path now use this same decoder.
- Built-in exact and legacy HTTP download paths now retain at most the
  compressed-input limit plus one probe byte, even when a transport supplies
  one oversized chunk. Network reads also request bounded chunks explicitly;
  local-file reads retain the same limit-plus-one policy.
- Exact requests derived from historical GFZ ultra-rapid identities now apply
  the core's cataloged filename-epoch/content-start relationship while keeping
  declared-start, header-metadata, first-epoch, cadence, grid, and span checks
  strict.
- Ultra-rapid exact candidates now contain only dated span/cadence variants
  evidenced for the exact center, date, and issue. CODE's moving latest-product
  snapshot is excluded because it is not the dated one-day product; the
  documented GFZ `2021-05-15 0000` dual-cadence overlap remains the only
  two-candidate issue. Caller-built identities must use the cataloged span.

### Changed

- Updated `sidereon` and `sidereon-core` to 0.34.0.

### Compatibility

- The new catalog query is additive; existing Python call signatures and all
  numerical calculations are unchanged. Ultra-SP3 candidate lists can be
  shorter because unsupported alternate spans/cadences and the non-exact CODE
  moving snapshot are no longer returned. Reports or cache entries that claimed
  that snapshot as a dated identity no longer verify. This is a minor release
  because the catalog API is public and identity-derived historical GFZ and
  span validation are newly enforced. Valid concatenated gzip members are newly
  accepted; incomplete or corrupt archives remain rejected. Terminal-record
  behavior is inherited from the same core used by every Sidereon interface.

## [0.33.1] - 2026-07-20

### Added

- Added product-aware `data.product_solution_class` and date-aware
  `data.default_sample_for_date` catalog queries.
- Added `ExactSp3Request`, `ExactSp3Coverage`, `parse_exact_sp3`, and
  `validate_exact_sp3`. Parsed `Sp3` values now expose the epoch count and start
  declared by header line 1.
- Added historical IGS final-orbit identity and CDDIS `.Z` routing, including
  bounded Unix-compress decoding for local, in-memory, and CDDIS acquisition.

### Changed

- Catalog identity and distributor locations now come from the Rust core, so
  IGS final SP3 naming switches at GPS week 2238, GFZ rapid defaults retain the
  historical `15M`/`05M` cadence boundary, and CODE SP3, clock, final IONEX,
  rapid IONEX, and predicted tiers keep product-specific AIUB HTTPS routes.
- Catalog derivation now enforces the verified publication floors for ESA
  final, GFZ rapid, and IGS/ESA/GFZ ultra-rapid SP3. ESA and GFZ ultra-rapid
  defaults follow their historical cadence eras, including ESA's intraday
  transition between the 2025-02-02 0600 and 1200 issues. CDDIS rejects
  pre-week-2238 long-name SP3 and IONEX identities instead of inventing
  archive paths. ESA `ESA0MGNFIN` final SP3 stays on its verified direct archive
  rather than being assigned an unverified CDDIS mapping.
- Exact SP3 acquisition now enforces the full core structural, start, agency,
  cadence, regular-grid, count, span, and format-version contract. Both the
  288-epoch half-open and 289-epoch inclusive representations of a one-day
  five-minute product are accepted.
- Multi-distributor acquisition advances after ordinary publication absence,
  retired endpoints, and exhausted source-local transport availability only.
  Parsing, digest, cadence, span, identity, policy, cache, and caller errors are
  terminal and preserve the first integrity failure.
- Unix-compress acquisition now rejects partial terminal codes and invalid
  terminal padding before product parsing. The wheel and source distribution
  include the corresponding third-party attribution notice and the full
  Apache-2.0 and ISC terms required by compiled Rust dependencies. Release
  artifacts also include the exact SciPy 1.18.0 and ERFA 2.0.1 licenses, the
  full IERS license, and the public 0.33.1 tide sources corresponding to the
  IERS-derived routines in the extension.
- Warm-cache and cold-acquisition caller checksum mismatches now expose the
  same typed integrity failure. Local-file archives are read only through the
  configured compressed-byte bound, and caller/configuration HTTP failures no
  longer authorize another distributor while explicit transient failures do.
- Exact product-set comparison now enforces a caller-declared format version
  while retaining the normal unresolved-request to validated-result workflow.
  The CODE DCB stubs now correctly require the native API's explicit options
  argument (which may be `None`).
- Known unsupported center/product pairs now fail before HTTP instead of being
  reported as an absent merge contributor.
- Updated `sidereon` and `sidereon-core` to 0.33.1 and
  `trust-region-least-squares` to 0.9.2.

### Compatibility

- Existing public call signatures remain available. The new APIs are additive.
  Historical CODE dates before GPS week 2238 and dates before each verified
  ESA/GFZ/IGS ultra-rapid publication floor are now rejected instead of being
  assigned unsupported current long filenames. Callers that depended on
  fallback after corrupt bytes must handle the integrity failure. These
  Exact-set callers that declare a format version must now provide a matching
  resolved version. These observable corrections belong in the 0.33 minor
  line; 0.33.1 also incorporates the core source-package compliance patch.

## [0.32.0] - 2026-07-18

### Added

- Added `parse_navcen_at` and `merge_navcen_at`, plus `NavcenAssessment`, for
  deterministic NAVCEN usability decisions at explicit UTC Unix microseconds.
  Assessments expose the raw NANU notice, Outage Start cell, evaluation instant,
  parsed interval, and explicit unparseable/not-applicable timing state.

### Compatibility

- Existing `parse_navcen` and `merge_navcen` behavior is unchanged. Operational
  callers should use the explicit-time API so a future or completed forecast is
  not treated as a current outage. The time-aware path additionally recognizes
  active `UNUSUFN` notices as immediately unusable; the legacy parser's
  pre-existing behavior remains unchanged.

### Changed

- Updated `sidereon` and `sidereon-core` to 0.32.0.

## [0.31.2] - 2026-07-16

### Fixed

- Alias acquisition now proves the parsed SP3 epoch grid and complete coverage
  duration match the exact catalog span before publishing artifact provenance.
- Persisted merged-SP3 verification now enforces the complete versioned schema
  without coercions, validates every nested record, checks catalog-facing
  contributor fields, and requires contributors and absent centers to exactly
  partition the requested center set.
- The merged-SP3 identity API now returns the canonical contributor order and
  the distinct ordered precedence contributors alongside the stable ID, while
  preserving two-value unpacking compatibility.
- Merge-policy validation now matches the core's executable domain, including
  whole-second target spacing and canonical equivalence of negative zero.
- Updated `sidereon` and `sidereon-core` to 0.31.2.

## [0.31.0] - 2026-07-16

### Added

- Merged-SP3 reports now retain each contributor's exact artifact identity and
  separate observational acquisition facts. Reports carry the core-backed,
  versioned `stable_input_identity`; `fetch_merged_sp3_file(...,
  return_report=True)` preserves the same report while writing the product.
- Added `data.sp3_merge_input_identity` for deterministic identity of a
  complete verified artifact set and merge policy. Mean and median contributor
  order is canonicalized; precedence order remains identity-bearing priority.
- Added `data.verify_merge_report` to restore and core-verify the exact
  artifacts, effective policy, precedence order, and stable identity from a
  persisted `MergeReport.to_dict()` value.

### Changed

- Merged-SP3 acquisition now requires complete exact-cache provenance for every
  contributor. A legacy path plus the older digest-only sidecar is no longer an
  acceptable merged input; acquire it once through the exact path to populate
  the transactional cache and the parsed SP3 format revision.
- SP3 merge position and clock tolerances now accept zero, matching the shared
  core's finite, non-negative policy contract.
- Updated `sidereon` and `sidereon-core` to 0.31.0.

## [0.30.0] - 2026-07-16

### Fixed

- Publishes exact-product cache entries as immutable payload/archive/provenance
  transactions selected by one atomic digest-bound commit record. Cache hits
  cannot observe a mixed three-file update after concurrent processes or a
  process death at a write boundary.
- Delegates cache-first acquisition to the shared Rust transaction
  implementation. Its bounded advisory lock coordinates Linux and macOS
  processes; dead owners release automatically, duplicate downloads are
  avoided, and abandoned transactions are removed only while the entry lock is
  held.
- Revalidates and atomically migrates valid 0.29.0-0.29.2 cache triples without
  downloading them again. Cache lock/write failures are terminal and never
  authorize distributor substitution.

### Added

- Added the optional `cache_lock_timeout_s` acquisition argument, defaulting to
  30 seconds.
- Added the public `sidereon.exact_cache` module for native locked publication,
  locked and unlocked verified reads, and abandoned-entry cleanup.

### Changed

- Updated `sidereon` and `sidereon-core` to 0.30.0. Full identity hashing now
  uses the same golden canonical key in all five interfaces.

## [0.29.2]

### Added

- Added `validate_exact_product_set` and structured
  `ExactProductSetError` diagnostics. Multi-product workflows can now require
  the complete declared identity inventory before dependent processing starts;
  empty declarations, duplicates, missing products, and undeclared products
  fail closed.
- Exact-set comparison preserves prediction-tier identity even when official
  filenames match. SP3 observed/predicted timing remains sourced from
  `Sp3.prediction_summary()` record flags rather than inferred metadata.

### Changed

- Updated `sidereon` and `sidereon-core` to 0.29.2.

## [0.29.1]

### Fixed

- Fetches CODE predicted IONEX P1 and P2 products from their current official
  tier-specific HTTPS directories, retaining the requested identity year and
  exact filename across validated AIUB redirects.
- Routes the legacy IONEX helper through exact acquisition so downloaded and
  cached bytes receive the same date, issue, and cadence validation. Explicit
  legacy lookback continues only after typed not-published or offline-miss
  results; validation and transport failures remain terminal.
- Keeps P1 and P2 cache identities isolated even when their filenames match.

### Changed

- Updated `sidereon` and `sidereon-core` to 0.29.1.

## [0.29.0]

### Added

- Added an exact GNSS acquisition API that separates product identity from its
  ordered, caller-selected distributors: direct archives, NASA CDDIS/Earthdata,
  local files, and in-memory bytes.
- Added caller-supplied Earthdata bearer-token and netrc authentication,
  structured source failures, secret-free provenance, validated source-specific
  caches, original archive retention, and parsed SP3/IONEX semantic checks.

### Changed

- Updated `sidereon` and `sidereon-core` to 0.29.0.

## [0.28.1]

### Fixed

- Updated CODE ultra-rapid SP3 retrieval to AIUB's official HTTPS endpoint,
  including narrowly validated redirects to AIUB's public object store.
- Candidate-URL 404 results now retain the attempted URL, HTTP status,
  filename, center, and candidate pattern without claiming authoritative
  publication status. Access and transport failures remain typed errors.

### Changed

- Updated `sidereon` and `sidereon-core` to 0.28.1. Sequential RTK updates
  inherit the core's exact information-matrix symmetry enforcement when
  process noise is enabled; the zero-process-noise path and Python API are
  unchanged.

## [0.28.0]

### Added

- Added per-cell SP3 precedence, optional deterministic outlier rejection,
  clock-outlier provenance, and observed/predicted epoch summaries.
- Added current/alternate ultra-rapid product probing and complete merge-policy
  forwarding through `data.fetch_merged_sp3`.

### Fixed

- Fixed sibling Rust fixture discovery in the standard multi-repository
  development layout.

## [0.27.1]

### Fixed

- Updated `sidereon` and `sidereon-core` to 0.27.1 so LAMBDA integer
  ambiguity searches reject finite values outside the `i64` result domain
  instead of returning saturated integers with non-finite scores.

## [0.27.0]

### Added

- Added `GeoidGrid.from_proj_egm96_gtx` and
  `GeoidGrid.undulation_proj_rad` for PROJ 9.3.0-compatible interpolation of
  the public EGM96 15-arcminute GTX grid.
- Added the required `ProjVgridshiftArithmetic` policy so callers explicitly
  select fused or separately rounded multiply-add evaluation to match their
  reference PROJ build.
- Added typed `ProjVgridshiftError` subclasses for non-finite and outside-grid
  lookup coordinates.

### Changed

- Updated `sidereon` and `sidereon-core` to 0.27.0.

## [0.26.1]

### Security

- Updated `sidereon` and `sidereon-core` to 0.26.1, which rejects RINEX 2
  observation epoch headers that declare an oversized satellite count before
  processing continuation records. Malicious input could otherwise request an
  enormous allocation and terminate the Python process. Sidereon Python
  versions 0.11.1 through 0.26.0 are affected; upgrade to 0.26.1.

## [0.26.0]

### Breaking

- Removed the unsound sequential-RTK innovation-screen surface in step with
  `sidereon-core` 0.26.0: the `innovation_threshold_sigma` and
  `innovation_min_rows` arguments on `RtkArcUpdateOptions`, the
  `RtkArcInnovationScreen` class, and the `RtkArcEpochSolution.innovation_screen`
  property.

### Changed

- Updated the `sidereon` and `sidereon-core` engine dependencies to 0.26.0.

### Fixed

- Near-polar ionospheric pierce-point calculations now inherit the core 0.26.0
  finiteness correction.
