"""Range predictions for parsed SP3 products and extracted precise samples."""

import hashlib
import os
import struct

import numpy as np
import pytest
import sidereon

try:
    from _helpers import CORE_FIXTURES, core_goldens

    SP3_PATH = os.path.join(
        CORE_FIXTURES, "sp3", "GRG0MGXFIN_20201760000_01D_15M_ORB.SP3"
    )
    _HAVE_SP3 = os.path.exists(SP3_PATH)
except Exception:
    _HAVE_SP3 = False

pytestmark = pytest.mark.skipif(
    not _HAVE_SP3, reason="core SP3 fixture unavailable (set SIDEREON_CORE_FIXTURES)"
)

# A spread of static ECEF receivers, matching the core parity grid.
RECEIVERS = [
    [4027894.0, 307046.0, 4919474.0],
    [1130000.0, -4830000.0, 3994000.0],
    [-2700000.0, -4290000.0, 3855000.0],
]


def _sp3():
    with open(SP3_PATH, "rb") as handle:
        return sidereon.load_sp3(handle.read())


def _query_grid(sp3):
    """Node epochs plus interior midpoints."""
    epochs = sp3.epochs_j2000_seconds
    queries = []
    for a, b in zip(epochs[:-1], epochs[1:]):
        queries.append(float(a))
        queries.append(0.5 * (float(a) + float(b)))
    queries.append(float(epochs[-1]))
    return queries


def _bits_equal(a, b):
    """True when two numpy float64 arrays are byte-for-byte identical."""
    return np.asarray(a).tobytes() == np.asarray(b).tobytes()


def test_extracted_samples_round_trip_shape():
    sp3 = _sp3()
    samples = sp3.precise_ephemeris_samples()
    assert len(samples) > 0
    s0 = samples[0]
    assert s0.satellite in sp3.satellites
    assert s0.time_scale == sidereon.TimeScale.GPST
    assert s0.position_ecef_m.shape == (3,)

    source = sidereon.PreciseEphemerisSamples.from_samples(samples)
    assert source.time_scale == sidereon.TimeScale.GPST
    # Every extracted satellite is interpolatable by the rebuilt source.
    assert set(source.satellites) == set(sp3.satellites)


def test_sp3_rebuilt_sources_preserve_parsed_midpoint(tmp_path):
    sp3 = _sp3()
    samples = sp3.precise_ephemeris_samples()
    accuracy = sp3.precise_ephemeris_positioning_accuracy_samples()
    source = sidereon.PreciseEphemerisSamples.from_samples(samples)
    weighted = sidereon.PreciseEphemerisInterpolant.from_samples_with_accuracy(
        samples, accuracy
    )
    artifact_path = tmp_path / "ephemeris.bin"
    artifact_path.write_bytes(sp3.precise_interpolant_artifact_bytes())
    artifact = sidereon.PreciseInterpolantArtifact.from_path(artifact_path)
    epochs = sp3.epochs_j2000_seconds
    midpoint = float((epochs[6] + epochs[7]) / 2.0)
    request = sidereon.RangePredictionRequest("E01", RECEIVERS[0], midpoint)
    (parsed,) = sidereon.predict_ranges(sp3, [request], light_time=False, sagnac=False)
    (sampled,) = sidereon.predict_ranges(
        source, [request], light_time=False, sagnac=False
    )
    assert parsed.sat_clock_s is not None
    assert sampled.sat_clock_s.hex() == parsed.sat_clock_s.hex()
    assert _bits_equal(sampled.sat_pos_ecef_m, parsed.sat_pos_ecef_m)
    assert sampled.geometric_range_m.hex() == parsed.geometric_range_m.hex()

    for interpolant in (
        weighted,
        sidereon.PreciseEphemerisInterpolant.from_sp3_samples(samples),
        sidereon.PreciseEphemerisInterpolant.from_sp3(sp3),
        artifact,
    ):
        state = interpolant.position_at_j2000_seconds("E01", midpoint)
        assert state.clock_s.hex() == parsed.sat_clock_s.hex()
        assert _bits_equal(state.position_m, parsed.sat_pos_ecef_m)

    epoch = sidereon.ExactEpochQuery.from_binary_j2000_seconds(midpoint)
    assert (
        weighted.ephemeris_variance_at_epoch_query("E01", epoch, epoch).hex()
        == sp3.ephemeris_variance_at_epoch_query("E01", epoch, epoch).hex()
    )

    cubic = (
        sidereon.PreciseEphemerisSamples.from_cubic_clock_samples(samples),
        sidereon.PreciseEphemerisSamples.from_cubic_clock_samples_with_accuracy(
            samples, accuracy
        ),
    )
    for product in cubic:
        (rebuilt,) = sidereon.predict_ranges(
            product, [request], light_time=False, sagnac=False
        )
        assert rebuilt.sat_clock_s.hex() != parsed.sat_clock_s.hex()


def test_range_grid_for_parsed_and_sample_clocks():
    """Compare every range, transmit time, satellite position and clock to core."""
    sp3 = _sp3()
    source = sidereon.PreciseEphemerisSamples.from_samples(
        sp3.precise_ephemeris_samples()
    )
    queries = _query_grid(sp3)[12:80]
    expected = core_goldens()["measurements"]["ranges"]
    assert expected["parsed"] == expected["samples"]
    for key, product in (("parsed", sp3), ("samples", source)):
        digest = hashlib.sha256()
        for sat in list(sp3.satellites)[:8]:
            for rx in RECEIVERS:
                requests = [
                    sidereon.RangePredictionRequest(sat, rx, q) for q in queries
                ]
                for options in (dict(light_time=False, sagnac=False), dict()):
                    results = sidereon.predict_ranges(product, requests, **options)
                    assert len(results) == len(requests)
                    for row in results:
                        digest.update(
                            struct.pack(
                                ">5d?",
                                row.geometric_range_m,
                                row.transmit_time_j2000_s,
                                *row.sat_pos_ecef_m,
                                row.sat_clock_s is not None,
                            )
                        )
                        if row.sat_clock_s is not None:
                            digest.update(struct.pack(">d", row.sat_clock_s))
        assert digest.hexdigest() == expected[key]


def test_batch_equals_per_request_single_call():
    """The batch is amortization of the call boundary only: entry ``i`` must be
    bit-for-bit identical to a single-request call for request ``i``, on both an
    SP3 source and a rebuilt sample source."""
    sp3 = _sp3()
    source = sidereon.PreciseEphemerisSamples.from_samples(
        sp3.precise_ephemeris_samples()
    )
    sats = list(sp3.satellites)[:6]
    queries = _query_grid(sp3)[12:40]
    reqs = [
        sidereon.RangePredictionRequest(sat, RECEIVERS[i % len(RECEIVERS)], q)
        for i, sat in enumerate(sats)
        for q in queries
    ]

    for src in (sp3, source):
        batch = sidereon.predict_ranges(src, reqs)
        assert len(batch) == len(reqs)
        for req, got in zip(reqs, batch):
            (single,) = sidereon.predict_ranges(src, [req])
            assert got.geometric_range_m == single.geometric_range_m
            assert got.transmit_time_j2000_s == single.transmit_time_j2000_s
            assert got.sat_clock_s == single.sat_clock_s
            assert _bits_equal(got.sat_pos_ecef_m, single.sat_pos_ecef_m)


def _sample(prn, j2000_s, pos=(2.0e7, 1.4e7, 2.1e7), clock_s=1.0e-6, scale=None):
    kwargs = {} if scale is None else {"time_scale": scale}
    return sidereon.PreciseEphemerisSample(
        f"G{prn:02d}", j2000_s, list(pos), clock_s, **kwargs
    )


def test_from_samples_rejects_empty():
    with pytest.raises(ValueError):
        sidereon.PreciseEphemerisSamples.from_samples([])


def test_from_samples_rejects_single_sample_satellite():
    with pytest.raises(ValueError):
        sidereon.PreciseEphemerisSamples.from_samples([_sample(21, 0.0)])


def test_from_samples_rejects_non_monotonic_epochs():
    # Repeated epoch is not strictly increasing.
    with pytest.raises(ValueError):
        sidereon.PreciseEphemerisSamples.from_samples(
            [_sample(21, 900.0), _sample(21, 900.0)]
        )
    # Descending epochs.
    with pytest.raises(ValueError):
        sidereon.PreciseEphemerisSamples.from_samples(
            [_sample(7, 1800.0), _sample(7, 900.0)]
        )


def test_from_samples_rejects_mixed_time_scales():
    with pytest.raises(ValueError):
        sidereon.PreciseEphemerisSamples.from_samples(
            [
                _sample(21, 0.0, scale=sidereon.TimeScale.GPST),
                _sample(21, 900.0, scale=sidereon.TimeScale.UTC),
            ]
        )


def test_from_samples_rejects_non_finite_sample():
    with pytest.raises(ValueError):
        sidereon.PreciseEphemerisSamples.from_samples(
            [_sample(21, 0.0, pos=(np.nan, 2.0e7, 3.0e7)), _sample(21, 900.0)]
        )


def test_out_of_range_query_errors():
    """An out-of-coverage query through the shared predict_ranges hot path is a
    structured ephemeris failure (SolveError), matching the SP3 / observe_batch
    convention rather than being masked."""
    source = sidereon.PreciseEphemerisSamples.from_samples(
        [_sample(21, 0.0), _sample(21, 900.0)]
    )
    req = sidereon.RangePredictionRequest("G21", RECEIVERS[0], 1_000_000.0)
    with pytest.raises(sidereon.SolveError):
        sidereon.predict_ranges(source, [req])
