use sim_core::{persistence::LaunchCheckpoint, CareerState, SimWorld, WorldSnapshot};
use sim_data::GameCatalog;
use std::{collections::BTreeMap, path::Path, sync::Arc};

fn start() -> SimWorld {
    let c = GameCatalog::load_from_dir(Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data"))
        .unwrap();
    SimWorld::new_on_launchpad(c.clone(), &c.vessels["orbital_starter"]).unwrap()
}

fn fleet(w: &mut SimWorld) -> WorldSnapshot {
    let design = w.catalog.vessels["orbital_starter"].clone();
    w.autopilot.target_orbit_alt_m = 300_000.0;
    w.launch_into(&design).unwrap();
    w.autopilot.target_orbit_alt_m = 120_000.0;
    w.set_maneuver_node(75., 21., 0., 0.);
    w.enqueue_burn(135., 14., 0., 0.).unwrap();
    let mut career = CareerState::default();
    career.funds = 12_345.0;
    let mut snap = w.campaign_snapshot(&career);
    snap.checkpoint = Some(Box::new(LaunchCheckpoint {
        before: Some(snap.clone()),
        after: snap.clone(),
        design,
        career,
    }));
    snap
}

#[test]
fn every_launch_and_background_rejects_all_three_corruptions() {
    let mut w = start();
    let original = fleet(&mut w);
    original.validate_catalog(&w.catalog).unwrap();
    let control = w.to_snapshot().to_toml_string().unwrap();
    for scope in ["slot", "before", "after"] {
        for background in [false, true] {
            for reason in ["Cycle", "symmetry_count", "volume"] {
                let mut candidate = original.clone();
                let snapshot = match scope {
                    "before" => candidate
                        .checkpoint
                        .as_mut()
                        .unwrap()
                        .before
                        .as_mut()
                        .unwrap(),
                    "after" => &mut candidate.checkpoint.as_mut().unwrap().after,
                    _ => &mut candidate,
                };
                let parts = if background {
                    &mut snapshot.fleet.as_mut().unwrap().background[0].vessel.parts
                } else {
                    &mut snapshot.vessel.parts
                };
                match reason {
                    "Cycle" => parts[1].parent_uid = Some(2),
                    "symmetry_count" => parts[0].symmetry_count = 9,
                    _ => *parts[3].resources_m3.get_mut("ch4").unwrap() = 3.78,
                }
                let message = candidate.validate().unwrap_err();
                assert!(message.contains(reason), "{message}");
                assert!(
                    message.contains(if background { "background" } else { "active" }),
                    "{message}"
                );
                if scope != "slot" {
                    assert!(message.contains(scope), "{message}");
                }
                assert!(candidate.to_toml_string().is_err());
                assert!(
                    WorldSnapshot::from_toml_str(&toml::to_string(&candidate).unwrap()).is_err()
                );
                assert!(SimWorld::from_snapshot(w.catalog.clone(), candidate).is_err());
            }
        }
    }
    assert_eq!(w.to_snapshot().to_toml_string().unwrap(), control);
}

#[test]
fn parent_chains_catalog_limits_and_revert_design_are_checked() {
    let mut w = start();
    let original = fleet(&mut w);
    let mut bad = original.clone();
    bad.vessel.parts[2].parent_uid = Some(4);
    assert!(bad.validate().unwrap_err().contains("Cycle"));
    let mut bad = original.clone();
    bad.vessel.parts[2].parent_uid = Some(9000);
    assert!(bad.validate().unwrap_err().contains("parent_uid"));
    let mut bad = original.clone();
    bad.vessel.parts[2].uid = 1;
    assert!(bad.validate().unwrap_err().contains("Duplicate"));
    let mut bad = original.clone();
    bad.checkpoint.as_mut().unwrap().design.parts[0].fuel_fill_ratio = 1.1;
    assert!(bad.validate().unwrap_err().contains("design"));
    let mut bad = original.clone();
    bad.fleet.as_mut().unwrap().runtime.aero_overstress_timer_s = f64::NAN;
    assert!(bad.validate().is_err());
    let mut bad = original;
    let tank = &mut bad
        .checkpoint
        .as_mut()
        .unwrap()
        .after
        .fleet
        .as_mut()
        .unwrap()
        .background[0]
        .vessel
        .parts[3];
    for map in [&mut tank.resources_m3, &mut tank.capacities_m3] {
        *map.get_mut("ch4").unwrap() = 3.78;
    }
    bad.validate().unwrap();
    assert!(bad
        .validate_catalog(&w.catalog)
        .unwrap_err()
        .contains("catalog capacity"));
}

#[test]
fn explicit_mod_migration_preserves_fleet_credits_queue_and_revert() {
    let mut w = start();
    let snap = fleet(&mut w);
    let source = snap
        .to_toml_string()
        .unwrap()
        .replace("pod_mk1", "mod_v1_pod");
    let decode = || WorldSnapshot::from_toml_str(&source).unwrap();
    let mut cat = w.catalog.clone();
    let c = Arc::make_mut(&mut cat);
    let mut part = c.parts["pod_mk1"].clone();
    part.id = "mod_v2_pod".into();
    c.parts.insert(part.id.clone(), part);
    let empty = BTreeMap::new();
    let error = decode().prepare_for_catalog(&cat, &empty).unwrap_err();
    assert!(error.contains("mod_v1_pod"), "{error}");
    let aliases = BTreeMap::from([("mod_v1_pod".to_string(), "mod_v2_pod".to_string())]);
    assert!(decode().prepare_for_catalog(&w.catalog, &aliases).is_err());
    let (mapped, notes) = decode().prepare_for_catalog(&cat, &aliases).unwrap();
    assert_eq!(notes.len(), 1);
    assert!(notes[0].contains("mod_v1_pod") && notes[0].contains("mod_v2_pod"));
    assert_eq!(mapped.career.as_ref().unwrap().funds, 12_345.);
    let cp = mapped.checkpoint.as_ref().unwrap();
    assert_eq!(cp.design.parts[0].part_id, "mod_v2_pod");
    for s in [&mapped, cp.before.as_ref().unwrap(), &cp.after] {
        let f = s.fleet.as_ref().unwrap();
        assert_eq!(f.active, 2);
        assert_eq!(f.background[0].vessel.parts[0].part_id, "mod_v2_pod");
        assert_eq!(s.vessel.parts[0].part_id, "mod_v2_pod");
        assert_eq!(s.vessel.parts.len(), w.vessel.parts.len());
        assert_eq!(f.runtime.queue[0].dv_prograde_m_s, 14.);
    }
    let mut restored = SimWorld::from_snapshot(cat, mapped).unwrap();
    assert_eq!(restored.universe.vessels.len(), 2);
    assert_eq!(restored.universe.active_vessel_id, 2);
    assert_eq!(restored.autopilot.target_orbit_alt_m, 120_000.);
    restored.advance_burn();
    assert_eq!(
        restored.maneuver_node.as_ref().unwrap().dv_prograde_m_s,
        14.
    );
    restored.switch_to_vessel(1).unwrap();
    assert_eq!(restored.autopilot.target_orbit_alt_m, 300_000.);
}

#[test]
fn legacy_v1_has_one_node_and_explicit_recovery_limits() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/legacy_v1.toml");
    let original = std::fs::read(&path).unwrap();
    let w = start();
    let (snap, notes) =
        WorldSnapshot::load_for_catalog(&path, &w.catalog, &BTreeMap::new()).unwrap();
    assert_eq!(std::fs::read(path).unwrap(), original);
    assert!(snap.career.is_none() && snap.fleet.is_none());
    let report = notes.join(" ");
    assert!(report.contains("V1") && report.contains("funds") && report.contains("queue"));
    let mut missing = snap.clone();
    missing.vessel.parts[0].capacities_m3.clear();
    let (with_caps, notes) = missing
        .prepare_for_catalog(&w.catalog, &BTreeMap::new())
        .unwrap();
    assert!(notes.iter().any(|n| n.contains("capacities")));
    assert_eq!(with_caps.vessel.parts[0].resources_m3["ec"], 75.);
    let restored = SimWorld::from_snapshot(w.catalog, snap).unwrap();
    assert_eq!(restored.vessel.parts.len(), 1);
    assert_eq!(restored.universe.active_vessel_id, 1);
    assert_eq!(restored.universe.vessels.len(), 1);
    assert_eq!(restored.autopilot.target_orbit_alt_m, 70_000.);
    assert_eq!(restored.maneuver_node.as_ref().unwrap().burn_time_s, 980.);
    assert!(restored
        .universe
        .active_vessel()
        .unwrap()
        .runtime
        .queue
        .is_empty());
    assert_eq!(restored.to_snapshot().format_version, 2);
}

#[test]
fn training_survives_launch_switch_dock_and_reload() {
    let mut w = start();
    w.set_practice();
    let design = w.catalog.vessels["orbital_starter"].clone();
    let id = w.launch_into(&design).unwrap();
    let target = w.spawn_leo_station(135000., 0.1).unwrap();
    assert!(w.universe.target_vessel().unwrap().runtime.service);
    w.switch_to_vessel(target).unwrap();
    assert!(w.practice);
    w.switch_to_vessel(id).unwrap();
    let station = w.universe.get_vessel(target).unwrap();
    w.vessel.pos = station.vessel.pos + glam::DVec3::Z * 5.;
    w.vessel.vel = station.vessel.vel;
    w.vessel.landed = false;
    w.select_target(target).unwrap();
    w.try_dock_with_target().unwrap();
    let saved = w.to_snapshot().to_toml_string().unwrap();
    let mut restored =
        SimWorld::from_snapshot(w.catalog, WorldSnapshot::from_toml_str(&saved).unwrap()).unwrap();
    assert!(restored.practice);
    assert_eq!(restored.undock().unwrap(), target);
    restored.switch_to_vessel(target).unwrap();
    assert!(restored.universe.active_vessel().unwrap().runtime.service);
    assert!(restored.practice);
}

#[test]
fn quickload_fifty_ms_before_breakup_matches_uninterrupted_flight() {
    use sim_core::FlightEventKind;
    let mut flight = start();
    let station = flight.spawn_leo_station(135_000., 0.5).unwrap();
    flight.autopilot.target_orbit_alt_m = 300_000.0;
    flight.vessel.landed = false;
    flight.vessel.pos += flight.vessel.pos.normalize() * 4_000.;
    flight.vessel.vel += flight.vessel.rot * glam::DVec3::X * 450.;
    let dt = 1. / 60.;
    for _ in 0..18 {
        flight.step_physics_tick(dt);
    }
    let saved = flight.to_snapshot();
    let timer = saved
        .fleet
        .as_ref()
        .unwrap()
        .runtime
        .aero_overstress_timer_s;
    assert!((timer - 0.30).abs() < 1e-10, "timer = {timer}");
    let encoded = saved.to_toml_string().unwrap();
    let mut restored = SimWorld::from_snapshot(
        flight.catalog.clone(),
        WorldSnapshot::from_toml_str(&encoded).unwrap(),
    )
    .unwrap();
    assert_eq!(
        restored.aero_state.dynamic_pressure_pa,
        flight.aero_state.dynamic_pressure_pa
    );
    restored.switch_to_vessel(station).unwrap();
    restored.autopilot.target_orbit_alt_m = 120_000.;
    assert_eq!(
        restored
            .to_snapshot()
            .fleet
            .unwrap()
            .runtime
            .aero_overstress_timer_s,
        0.
    );
    restored.switch_to_vessel(1).unwrap();
    assert_eq!(restored.autopilot.target_orbit_alt_m, 300_000.);
    let first_break = |world: &mut SimWorld| {
        for step in 1..=8 {
            world.step_physics_tick(dt);
            if let Some(e) = world
                .events
                .iter()
                .find(|e| e.kind == FlightEventKind::StructuralFailure)
            {
                return (step, e.time_s, e.message.clone(), world.vessel.parts.len());
            }
        }
        panic!("Overstressed craft did not break");
    };
    let expected = first_break(&mut flight);
    assert!((3..=4).contains(&expected.0));
    assert_eq!(first_break(&mut restored), expected);
}

#[test]
fn old_fleet_without_new_fields_preserves_its_active_state() {
    fn strip_new_fields(value: &mut toml::Value) {
        match value {
            toml::Value::Table(t) => {
                for key in [
                    "practice",
                    "service",
                    "active_is_booster",
                    "aero_overstress_timer_s",
                    "last_aero_stress_ratio",
                    "aero_state",
                    "encounter_check_accum_s",
                    "orbit_sample_accum_s",
                ] {
                    t.remove(key);
                }
                for (_, item) in t.iter_mut() {
                    strip_new_fields(item);
                }
            }
            toml::Value::Array(items) => {
                for item in items {
                    strip_new_fields(item);
                }
            }
            _ => {}
        }
    }
    let mut w = start();
    let mut old: toml::Value = toml::from_str(&fleet(&mut w).to_toml_string().unwrap()).unwrap();
    strip_new_fields(&mut old);
    let snap = WorldSnapshot::from_toml_str(&toml::to_string(&old).unwrap()).unwrap();
    let (snap, notes) = snap
        .prepare_for_catalog(&w.catalog, &BTreeMap::new())
        .unwrap();
    assert!(notes.is_empty());
    assert_eq!(snap.career.as_ref().unwrap().funds, 12_345.);
    let restored = SimWorld::from_snapshot(w.catalog, snap).unwrap();
    assert!(!restored.practice);
    let active = restored.universe.active_vessel().unwrap();
    assert_eq!(active.id, 2);
    assert_eq!(active.runtime.queue.len(), 1);
    assert_eq!(active.runtime.aero_overstress_timer_s, 0.);
    assert_eq!(restored.autopilot.target_orbit_alt_m, 120_000.);
    assert_eq!(
        restored
            .universe
            .get_vessel(1)
            .unwrap()
            .runtime
            .autopilot
            .target_orbit_alt_m,
        300_000.
    );
}

#[test]
fn archived_v1_ecf200d_is_readable_without_inventing_a_campaign() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/legacy_ecf200d.toml");
    let original = std::fs::read(&path).unwrap();
    let w = start();
    let (snap, notes) =
        WorldSnapshot::load_for_catalog(&path, &w.catalog, &BTreeMap::new()).unwrap();
    assert!(snap.fleet.is_none() && snap.career.is_none());
    assert!(notes.iter().any(|n| n.contains("funds")));
    let loaded = SimWorld::from_snapshot(w.catalog, snap).unwrap();
    assert_eq!(loaded.vessel.parts.len(), 5);
    assert_eq!(loaded.universe.active_vessel_id, 1);
    assert_eq!(loaded.mission_time_s, 387.29373556100154);
    assert_eq!(loaded.autopilot.target_orbit_alt_m, 135000.);
    assert_eq!(std::fs::read(&path).unwrap(), original);
}
