//! Skyfield pass events and single-clock GNSS geometry.

use std::path::Path;

use serde_json::{json, Value};
use sidereon_core::astro::passes::{
    find_passes_for_satellite, GroundStation, PassFinderOptions, UtcInstant,
};
use sidereon_core::astro::sgp4::{OpsMode, Satellite};
use sidereon_core::geometry::{
    dop, dop_at_epoch, line_of_sight_from_az_el_deg, Dop, DopOptions, DopWeighting, Wgs84Geodetic,
};
use sidereon_core::GnssSystem;

use crate::{from_hex, hex, hexes, load_sp3};

fn geoid(fixtures: &Path) -> Value {
    use sidereon_core::geoid::{Egm2008GridSpacing, Egm2008RasterWindow, GeoidGrid};
    let window =
        Egm2008RasterWindow::new(Egm2008GridSpacing::TwoPointFiveMinute, 37.0, -123.0, 25, 25)
            .unwrap();
    let bytes = std::fs::read(fixtures.join("geoid/egm2008_25_norcal_crop.bin")).unwrap();
    let grid = GeoidGrid::from_egm2008_raster_window(&bytes, window).unwrap();
    hexes(
        &[
            (37.7749, -122.4194),
            (37.5, -122.75),
            (37.875, -122.125),
            (38.0, -122.0),
            (37.0, -123.0),
        ]
        .map(|(lat, lon)| grid.undulation_deg(lat, lon)),
    )
}

fn geofence() -> Value {
    use sidereon_core::geofence::{
        containment_probability, containment_probability_with_options, distance_to_boundary, Fence,
        PositionUncertainty, ProbabilityMethod, ProbabilityOptions,
    };
    let point =
        |lat: f64, lon: f64| Wgs84Geodetic::new(lat.to_radians(), lon.to_radians(), 0.0).unwrap();
    let fence = Fence::new(vec![
        point(-0.01, -0.01),
        point(-0.01, 0.01),
        point(0.01, 0.01),
        point(0.01, -0.01),
    ])
    .unwrap();
    let near = point(0.0, 0.0095);
    let uncertainty =
        PositionUncertainty::EnuCovarianceM2([[100., 0., 0.], [0., 225., 0.], [0., 0., 9.]]);
    let mut options = ProbabilityOptions::default();
    options.method = ProbabilityMethod::PlanarQuadrature;
    json!({
        "distances": hexes(&[point(0.0,0.0),point(0.0,0.03),near].map(|p| distance_to_boundary(p,&fence).unwrap())),
        "probability": hex(containment_probability(near, uncertainty,&fence).unwrap()),
        "quadrature": hex(containment_probability_with_options(near,uncertainty,&fence,options).unwrap()),
    })
}

fn precise_store(fixtures: &Path) -> Value {
    let product = load_sp3(fixtures, "IGS0OPSFIN_20261200945_02H30M_15M_ORB.SP3");
    let bytes = product.precise_interpolant_store_bytes().unwrap();
    let state = product
        .position_at_j2000_seconds("G01".parse().unwrap(), 830_818_800.0)
        .unwrap();
    json!({
        "version": u16::from_le_bytes(bytes[8..10].try_into().unwrap()),
        "length": bytes.len(),
        "position": hexes(&state.position.as_array()),
        "clock": hex(state.clock_s.unwrap()),
    })
}

fn passes(fixtures: &Path) -> Value {
    let inputs: Value =
        serde_json::from_slice(&std::fs::read(fixtures.join("pass_finder.json")).unwrap()).unwrap();
    let sat = Satellite::from_tle_with_opsmode(
        inputs["tle"]["line1"].as_str().unwrap(),
        inputs["tle"]["line2"].as_str().unwrap(),
        OpsMode::Afspc,
    )
    .unwrap();
    let station = GroundStation {
        latitude_deg: inputs["station"]["latitude_deg"].as_f64().unwrap(),
        longitude_deg: inputs["station"]["longitude_deg"].as_f64().unwrap(),
        altitude_m: inputs["station"]["altitude_m"].as_f64().unwrap(),
    };
    let instant =
        |key: &str| UtcInstant::from_unix_microseconds(inputs["window"][key].as_i64().unwrap());
    let events = find_passes_for_satellite(
        &sat,
        station,
        instant("start_unix_us"),
        instant("end_unix_us"),
        PassFinderOptions::default(),
    )
    .unwrap();
    Value::Array(
        events
            .iter()
            .map(|event| {
                json!({
                    "aos": event.aos.unix_microseconds(),
                    "los": event.los.unix_microseconds(),
                    "peak": event.culmination.unix_microseconds(),
                    "elevation": hex(event.max_elevation_deg),
                })
            })
            .collect(),
    )
}

fn scalars(d: &Dop) -> Value {
    json!({
        "gdop": hex(d.gdop),
        "pdop": hex(d.pdop),
        "hdop": hex(d.hdop),
        "vdop": hex(d.vdop),
        "tdop": hex(d.tdop),
    })
}

pub fn section(core: &Path, fixtures: &Path) -> Value {
    let receiver = Wgs84Geodetic::new(0.0, 0.0, 0.0).unwrap();
    let el = 35.264389682754654;
    let rows = [(45.0, el), (225.0, el), (135.0, -el), (315.0, -el)]
        .map(|(az, el)| line_of_sight_from_az_el_deg(az, el, receiver).unwrap());
    let symmetric = dop(&rows, &[1.0; 4], receiver).unwrap();
    let trace: Value =
        serde_json::from_slice(&std::fs::read(core.join("spp_trace_L2_tropo.json")).unwrap())
            .unwrap();
    let xyz = std::array::from_fn(|i| from_hex(&trace["fixture"]["final_solution"]["truth_x"][i]));
    let sp3 = load_sp3(core, crate::VEL_SP3);
    let mut options = DopOptions::default();
    options.visibility.elevation_mask_deg = 5.0;
    options.visibility.systems = Some([GnssSystem::Gps].into_iter().collect());
    options.weighting = DopWeighting::Unit;
    options.light_time = false;
    let start = (2459024.5 - 2451545.0) * 86400.0 + 43200.0;
    let series: Vec<_> = (0..13)
        .map(|index| {
            let time = start + f64::from(index) * 300.0;
            let epoch = dop_at_epoch(&sp3, sp3.satellites(), None, xyz, time, &options).unwrap();
            scalars(&epoch.dop)
        })
        .collect();
    json!({
        "circle_orientation": hex(sidereon_core::error_metrics::error_ellipse_from_enu_m2(
            [[3.25*3.25,0.,0.],[0.,3.25*3.25,0.],[0.,0.,3.25*3.25]]
        ).unwrap().orientation_rad),
        "geoid": geoid(fixtures),
        "geofence": geofence(),
        "precise_store": precise_store(fixtures),
        "passes": passes(fixtures),
        "symmetric": scalars(&symmetric),
        "series": series,
    })
}
