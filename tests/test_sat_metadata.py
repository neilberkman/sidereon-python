"""Bit-exact tests for sat_metadata SINEX reader and dated constellation catalog."""

from __future__ import annotations

from pathlib import Path

import pytest
import sidereon
from _helpers import CORE_FIXTURES, core_goldens, hex_to_f64


def _fx():
    return core_goldens()["api_460"]["sat_metadata"]


def test_svn_and_metadata_epoch_value_types():
    svn = sidereon.Svn(sidereon.GnssSystem.GPS, 74)
    assert str(svn) == "G074"
    assert svn.system == sidereon.GnssSystem.GPS
    assert svn.number == 74
    assert sidereon.Svn.parse("G074") == svn
    assert hash(svn) == hash(sidereon.Svn.parse("G074"))
    assert sidereon.Svn.parse("G036") < svn

    with pytest.raises(sidereon.SatMetadataError) as exc_info:
        sidereon.Svn(sidereon.GnssSystem.SBAS, 1)
    assert exc_info.value.detail["kind"] == "invalid_svn"

    ep = sidereon.MetadataEpoch.from_calendar(2024, 1, 1, 0)
    assert str(ep) == "2024:001:00000"
    assert ep.year == 2024
    assert ep.day_of_year == 1
    assert ep.second_of_day == 0
    assert ep.calendar_date() == (2024, 1, 1)
    assert sidereon.MetadataEpoch.parse("2024:001:00000") == ep
    assert sidereon.MetadataEpoch(2023, 365, 86400) == ep

    inst = ep.to_utc_instant()
    assert isinstance(inst, sidereon.Instant)
    assert sidereon.MetadataEpoch.from_utc_instant(inst) == ep
    assert sidereon.MetadataEpoch.from_utc_instant(ep.to_unix_microseconds()) == ep

    with pytest.raises(sidereon.SatMetadataError) as ep_err:
        sidereon.MetadataEpoch.parse("0000:000:00000")
    assert ep_err.value.detail["kind"] == "invalid_epoch"


def test_igs_satellite_metadata_matches_engine_bits():
    fx = _fx()
    snx_path = Path(CORE_FIXTURES) / "sat_metadata" / "igs_satellite_metadata.snx"
    meta = sidereon.load_sat_metadata(snx_path)
    assert meta == sidereon.SatelliteMetadata.load(snx_path.read_bytes())
    assert meta == sidereon.parse_sat_metadata(snx_path.read_text("utf-8"))

    assert meta.header.version == fx["header_version"]
    assert meta.header.file_agency == fx["header_file_agency"]
    assert (str(meta.header.created) if meta.header.created else None) == fx[
        "header_created"
    ]

    assert len(meta.identifiers) == fx["identifier_count"]
    assert len(meta.orbital_slots) == fx["orbital_slot_count"]
    assert len(meta.prn_assignments) == fx["prn_assignment_count"]
    assert len(meta.frequency_channels) == fx["frequency_channel_count"]
    assert len(meta.masses) == fx["mass_count"]
    assert len(meta.centers_of_mass) == fx["com_count"]
    assert len(meta.eccentricities) == fx["eccentricity_count"]
    assert len(meta.transmit_powers) == fx["tx_power_count"]
    assert len(meta.other_blocks) == fx["other_block_count"]

    epoch_2024 = sidereon.MetadataEpoch.from_calendar(2024, 1, 1, 0)
    g074 = sidereon.Svn.parse("G074")

    assert str(meta.svn_at("G04", epoch_2024)) == fx["g04_svn_2024"]
    assert meta.prn_at(g074, epoch_2024) == fx["g074_prn_2024"]
    assert meta.prn_at("G074", "2024:001:00000") == fx["g074_prn_2024"]
    assert meta.norad_id(g074) == fx["g074_norad_id"]
    assert meta.cospar_id(g074) == fx["g074_cospar_id"]
    assert meta.block(g074) == fx["g074_block"]
    assert meta.svn_for_norad_id(fx["g074_norad_id"]) == g074
    assert meta.svn_for_cospar_id(fx["g074_cospar_id"]) == g074
    assert str(meta.launch_date(g074)) == fx["g074_launch_date"]
    assert (
        str(meta.decommission_epoch(g074))
        if meta.decommission_epoch(g074) is not None
        else None
    ) == fx["g074_decommission_epoch"]

    g074_ident = meta.identifier(g074)
    assert g074_ident is not None
    assert g074_ident.svn == g074

    g074_id = meta.identity_at(g074, epoch_2024)
    assert g074_id is not None
    assert float(g074_id.mass_kg).hex() == hex_to_f64(fx["g074_mass_kg"]).hex()
    assert g074_id.tx_power_w == fx["g074_tx_power_w"]
    assert (
        float(meta.mass_kg_at(g074, epoch_2024)).hex()
        == hex_to_f64(fx["g074_mass_kg"]).hex()
    )
    assert meta.tx_power_w_at(g074, epoch_2024) == fx["g074_tx_power_w"]

    com = meta.center_of_mass_at(g074, epoch_2024)
    assert com is not None
    assert [float(v).hex() for v in com] == [
        hex_to_f64(h).hex() for h in fx["g074_com_m"]
    ]

    slot = meta.orbital_slot_at(g074, epoch_2024)
    assert slot is not None
    assert slot.plane == fx["g074_plane"]
    assert slot.slot == fx["g074_slot"]
    assert slot.validity.contains(epoch_2024)

    eccs = meta.eccentricities_of(g074)
    assert len(eccs) == len(fx["g074_eccentricities"])
    for actual, expected in zip(eccs, fx["g074_eccentricities"], strict=True):
        assert actual.equipment == expected["equipment"]
        assert actual.line == expected["line"]
        assert isinstance(actual.technique, sidereon.Technique)
        assert [float(v).hex() for v in actual.position_m] == [
            hex_to_f64(h).hex() for h in expected["position_m"]
        ]

    g04_id = meta.identity_for_prn_at("G04", epoch_2024)
    assert g04_id is not None
    assert str(g04_id.svn) == fx["g04_identity_svn"]

    assert meta.frequency_channel_at("R802", epoch_2024) == fx["r802_channel_2024"]
    assert len(meta.prn_history("G04")) == fx["g04_history_len"]

    changes = meta.prn_reassignments(
        sidereon.MetadataEpoch(2019, 1, 0),
        sidereon.MetadataEpoch(2020, 1, 0),
    )
    assert len(changes) == fx["reassignments_2019_len"]
    first = changes[0]
    exp_first = fx["reassignments_2019_first"]
    assert first.prn == exp_first["prn"]
    assert str(first.epoch) == exp_first["epoch"]
    assert str(first.from_svn) == exp_first["from_svn"]
    assert str(first.from_end) == exp_first["from_end"]
    assert str(first.to_svn) == exp_first["to_svn"]

    assert len(meta.satellites_at(epoch_2024)) == fx["satellites_2024_count"]


def test_dated_constellation_catalog_matches_engine():
    fx = _fx()
    snx_path = Path(CORE_FIXTURES) / "sat_metadata" / "igs_satellite_metadata.snx"
    gps_path = Path(CORE_FIXTURES) / "constellation" / "gps_ops_sample.json"
    meta = sidereon.load_sat_metadata(snx_path)
    epoch_2024 = sidereon.MetadataEpoch.from_calendar(2024, 1, 1, 0)

    gps_dated = sidereon.from_sat_metadata_at(sidereon.GnssSystem.GPS, meta, epoch_2024)
    assert gps_dated.epoch == epoch_2024
    assert len(gps_dated.records) == fx["gps_dated_count"]
    assert [str(s) for s in gps_dated.without_norad_id] == fx["gps_dated_without_norad"]
    plain = sidereon.dated_records(gps_dated.records)
    assert len(plain) == fx["gps_dated_plain_count"]
    assert gps_dated.records[0].record.sp3_id == fx["gps_dated_first_sp3_id"]
    assert gps_dated.records[0].record.svn == fx["gps_dated_first_svn"]

    glo_dated = sidereon.from_sat_metadata_at(
        sidereon.GnssSystem.GLONASS, meta, epoch_2024
    )
    assert len(glo_dated.records) == fx["glo_dated_count"]
    for actual, expected in zip(
        glo_dated.records[:5], fx["glo_dated_fdma_channels"], strict=True
    ):
        assert actual.record.sp3_id == expected["sp3_id"]
        assert actual.record.fdma_channel == expected["fdma_channel"]
        assert actual.metadata is not None
        assert actual.metadata.frequency_channel == expected["raw_channel"]

    base = sidereon.from_celestrak_json(
        gps_path.read_text("utf-8"), sidereon.GnssSystem.GPS
    )
    overlaid_2024 = sidereon.merge_sat_metadata_at(base, meta, epoch_2024)
    assert (
        sum(1 for r in overlaid_2024 if r.metadata is not None)
        == fx["overlaid_2024_matched"]
    )
    assert (
        sum(1 for r in overlaid_2024 if r.metadata_conflict is not None)
        == fx["overlaid_2024_conflicts"]
    )

    overlaid_2015 = sidereon.merge_sat_metadata_at(
        base, meta, sidereon.MetadataEpoch.from_calendar(2015, 1, 1, 0)
    )
    assert (
        sum(1 for r in overlaid_2015 if r.metadata is not None)
        == fx["overlaid_2015_matched"]
    )
    assert (
        sum(1 for r in overlaid_2015 if r.metadata_conflict is not None)
        == fx["overlaid_2015_conflicts"]
    )


def test_sat_metadata_parse_error_detail():
    with pytest.raises(sidereon.SatMetadataError) as exc_info:
        sidereon.parse_sat_metadata("not a sinex header\n")
    assert isinstance(exc_info.value, sidereon.ParseError)
    assert exc_info.value.detail["kind"] == "missing_header"

    with pytest.raises(sidereon.SatMetadataError) as hdr_info:
        sidereon.parse_sat_metadata("%=SNX bad\n")
    assert hdr_info.value.detail["kind"] == "invalid_header"
