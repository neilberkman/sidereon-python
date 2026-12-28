"""Signals, bias queries, phase arcs and the ionosphere model of an SSR store."""

import math
import pathlib

import pytest
import sidereon as s
from _helpers import CORE_FIXTURES

RTCM = pathlib.Path(CORE_FIXTURES) / "rtcm"
GPS = s.GnssSystem.GPS
STATUS = s.SsrBiasStatus
WEEK, TOW = 2425, 226_860.0


def store_of(name, **options):
    store = s.SsrCorrectionStore(**options)
    for message in s.decode_rtcm((RTCM / name).read_bytes()):
        store.ingest(message, WEEK, TOW)
    return store


def ssr_store(**options):
    return store_of("families/spec_encoded_ssr.rtcm3", **options)


def has_message(pdi, toh_s):
    kinds = {"orbit": False, "clock_full_set": False, "clock_subset": False}
    return s.HasMt1Message(
        header=s.HasMt1Header(
            toh_s=toh_s,
            mask=True,
            code_bias=False,
            phase_bias=True,
            reserved=0,
            mask_id=2,
            iod_set_id=5,
            **kinds,
        ),
        mask=s.HasMaskBlock(
            systems=[
                s.HasGnssMask(
                    system=GPS,
                    satellites=[1],
                    signals=[0],
                    cell_mask=None,
                    nav_message=0,
                )
            ],
            reserved=0,
        ),
        phase_bias=s.HasPhaseBiasBlock(
            validity_interval=5, records=[s.HasPhaseBias("G01", 0, 1.25, pdi)]
        ),
    )


def test_the_index_of_a_signal_depends_on_its_source():
    galileo = s.GnssSystem.GALILEO
    has = s.SsrRawSignal(s.SsrSource.GALILEO_HAS, galileo, 0)
    rtcm = s.SsrRawSignal(s.SsrSource.RTCM_SSR, galileo, 0)
    assert (has.signal.code, rtcm.signal.code) == ("1B", "1A")
    assert has.signal == s.SsrSignal(galileo, "C1B")
    assert has.signal.raw is None
    assert len({has.signal, s.SsrSignal(galileo, "1B"), rtcm.signal}) == 2
    assert (has.source, has.system, has.index) == (
        s.SsrSource.GALILEO_HAS,
        galileo,
        0,
    )


def test_an_unassigned_index_names_no_signal():
    raw = s.SsrRawSignal(s.SsrSource.IGS_SSR, GPS, 9)
    assert raw.signal.code is None
    assert raw.signal.raw == raw
    assert raw.signal.system == GPS
    assert raw.signal.carrier_frequency_hz() is None
    assert s.SsrRawSignal(s.SsrSource.RTCM_SSR, GPS, 9).signal.code is not None


def test_a_signal_is_read_from_observation_files_and_msm():
    beidou = s.GnssSystem.BEIDOU
    assert s.SsrSignal.from_rinex(beidou, "C1I", 3.02).code == "2I"
    assert s.SsrSignal.from_rinex(beidou, "C2I", 3.04).code == "2I"
    assert s.SsrSignal.from_msm_signal(GPS, 2) == s.SsrSignal(GPS, "1C")
    assert s.SsrSignal.from_msm_signal(GPS, 1) is None
    with pytest.raises(ValueError, match="names no signal"):
        s.SsrSignal.from_rinex(GPS, "C1", 2.11)
    with pytest.raises(ValueError, match="not a RINEX 3"):
        s.SsrSignal(GPS, "C1")


def test_the_carrier_of_a_glonass_signal_depends_on_its_channel():
    assert s.SsrSignal(GPS, "1C").carrier_frequency_hz() == 1575.42e6
    signal = s.SsrSignal(s.GnssSystem.GLONASS, "1C")
    assert signal.carrier_frequency_hz() is None
    assert signal.carrier_frequency_hz(0) == 1602.0e6


def test_a_code_bias_has_a_status_and_a_reason():
    store = ssr_store()
    signal = s.SsrSignal(GPS, "1C")
    late = store.query_code_bias("G01", signal, 1e9)
    assert late.status == STATUS.EXPIRED
    assert late.details.kind == "epoch_expired"
    assert late.bias_m is None
    time = late.ref_epoch_j2000_s
    now = store.query_code_bias("G01", signal, time)
    assert now.status == STATUS.AVAILABLE
    assert now.details.kind == "available"
    assert now.bias_m == store.code_bias("G01", "1C") == store.code_bias("G01", signal)
    assert now.signal == signal
    assert now.source_signal == s.SsrRawSignal(s.SsrSource.RTCM_SSR, GPS, 0)
    assert now.solution.source == s.SsrSource.RTCM_SSR
    assert now.update_interval_s > 0.0
    assert now.validity_interval_s is None
    for other in ("C1C", now.source_signal):
        assert store.query_code_bias("G01", other, time) == now
    raw = store.query_code_bias("G01", 0, time, source=s.SsrSource.RTCM_SSR)
    assert raw == now
    missing = store.query_code_bias("G01", "9Z", time)
    assert (missing.status, missing.details.kind) == (STATUS.MISSING, "no_record")


def test_the_longest_age_of_a_bias_can_be_stated():
    signal = s.SsrSignal(GPS, "1C")
    time = ssr_store().query_code_bias("G01", signal, 1e9).ref_epoch_j2000_s + 20.0
    assert ssr_store().query_code_bias("G01", signal, time).status == STATUS.AVAILABLE
    short = ssr_store(max_staleness_s=10.0)
    assert short.max_staleness_s == short.max_vtec_staleness_s == 10.0
    late = short.query_code_bias("G01", signal, time)
    assert late.status == STATUS.EXPIRED
    assert late.details.expiry_epoch_j2000_s == time - 10.0


def test_a_query_that_cannot_be_answered_is_refused():
    store = ssr_store()
    for query in (store.query_code_bias, store.query_phase_bias):
        with pytest.raises(ValueError, match="t_j2000_s must be finite"):
            query("G01", "1C", math.nan)
        with pytest.raises(ValueError, match="not of the system of G01"):
            query("G01", s.SsrSignal(s.GnssSystem.GALILEO, "1C"), 0.0)
        with pytest.raises(ValueError, match="source applies only"):
            query("G01", s.SsrSignal(GPS, "1C"), 0.0, source=s.SsrSource.RTCM_SSR)
        with pytest.raises(ValueError, match="needs source"):
            query("G01", 0, 0.0)


def test_a_phase_arc_goes_on_until_its_indicator_changes():
    store = s.SsrCorrectionStore()
    first_time = s.GnssWeekTow(s.TimeScale.GST, WEEK, 3620.0)
    store.ingest_has_mt1(has_message(1, 10), first_time)
    begin = s.has_mt1_reference_j2000_s(first_time, 10)
    first = store.query_phase_bias("G01", "1C", begin)
    assert first.status == STATUS.AVAILABLE
    assert first.bias_cycles == 1.25
    assert first.discontinuity.kind == "initial_token_established"
    assert first.discontinuity_indicator == 1
    assert first.update_interval_s is None
    assert first.validity_interval_s == s.has_validity_interval_s(5)
    token = first.continuity_token
    assert (token.satellite, token.signal.code) == ("G01", "1C")
    assert token.source == s.SsrSource.GALILEO_HAS
    assert token.raw_indicator == 1
    assert token.continuity_ref_epoch_j2000_s == begin

    second_time = s.GnssWeekTow(s.TimeScale.GST, WEEK, 3630.0)
    store.ingest_has_mt1(has_message(1, 20), second_time)
    same = store.query_phase_bias("G01", "1C", begin + 10.0, acknowledged_token=token)
    assert same.status == STATUS.AVAILABLE
    assert same.discontinuity.kind == "continuous"
    assert same.continuity_token == token
    assert hash(same.continuity_token) == hash(token)

    third_time = s.GnssWeekTow(s.TimeScale.GST, WEEK, 3640.0)
    store.ingest_has_mt1(has_message(2, 30), third_time)
    broken = store.query_phase_bias("G01", "1C", begin + 20.0, acknowledged_token=token)
    assert broken.status == STATUS.PHASE_DISCONTINUITY_NEEDS_RESET
    assert broken.details.kind == "phase_discontinuity"
    assert broken.details.discontinuity == broken.discontinuity
    assert broken.discontinuity.kind == "has_pdi_changed"
    assert broken.discontinuity.previous_indicator == 1
    assert broken.discontinuity.current_indicator == 2
    assert broken.continuity_token != token
    renewed = store.query_phase_bias(
        "G01", "1C", begin + 20.0, acknowledged_token=broken.continuity_token
    )
    assert renewed.status == STATUS.AVAILABLE


def test_a_has_bias_is_not_valid_before_its_time():
    store = s.SsrCorrectionStore()
    time = s.GnssWeekTow(s.TimeScale.GST, WEEK, 3620.0)
    store.ingest_has_mt1(has_message(1, 10), time)
    begin = s.has_mt1_reference_j2000_s(time, 10)
    early = store.query_phase_bias("G01", "1C", begin - 1.0)
    assert early.status == STATUS.NOT_YET_VALID
    assert early.details.ref_epoch_j2000_s == begin


RECEIVER = [4_027_894.0, 307_046.0, 4_919_475.0]
SATELLITE = [15_600_000.0, 7_540_000.0, 20_140_000.0]


def delay(store, tow_s):
    return store.evaluate_vtec(RECEIVER, SATELLITE, WEEK, tow_s, 1575.42e6)


def test_the_ionosphere_model_is_used_for_its_update_interval():
    empty = s.SsrCorrectionStore()
    assert empty.vtec is None
    assert empty.max_vtec_staleness_s is None
    assert delay(empty, TOW).status == s.SsrVtecStatus.NO_MODEL

    store = store_of("igs_ssr_im201_spec.rtcm3")
    model = store.vtec
    epoch = float(model.epoch_time_s)
    fresh = delay(store, epoch)
    assert fresh.status == s.SsrVtecStatus.EVALUATED
    assert fresh.age_s == 0.0
    direct = model.evaluate(RECEIVER, SATELLITE, epoch % 86_400.0, 1575.42e6)
    assert fresh.evaluation.pseudorange_delay_m == direct.pseudorange_delay_m > 0.0
    before = delay(store, epoch - 3.0)
    assert (before.status, before.age_s) == (s.SsrVtecStatus.BEFORE_MODEL, -3.0)
    stale = delay(store, epoch + 1000.0)
    assert (stale.status, stale.age_s) == (s.SsrVtecStatus.STALE, 1000.0)
    assert stale.evaluation is None
    assert delay(store, epoch + stale.max_age_s).status == s.SsrVtecStatus.EVALUATED


def test_the_longest_age_of_the_model_can_be_stated():
    name = "igs_ssr_im201_spec.rtcm3"
    store = store_of(name, max_staleness_s=30.0, max_vtec_staleness_s=2000.0)
    assert (store.max_staleness_s, store.max_vtec_staleness_s) == (30.0, 2000.0)
    epoch = float(store.vtec.epoch_time_s)
    assert delay(store, epoch + 1000.0).status == s.SsrVtecStatus.EVALUATED
    copy = s.SsrCorrectionStore()
    copy.ingest_vtec(store.vtec, WEEK, TOW)
    assert copy.vtec.epoch_time_s == store.vtec.epoch_time_s
    with pytest.raises(ValueError, match="max_vtec_staleness_s"):
        s.SsrCorrectionStore(max_vtec_staleness_s=-1.0)
    with pytest.raises(ValueError, match="max_staleness_s"):
        s.SsrCorrectionStore(max_staleness_s=math.nan)
