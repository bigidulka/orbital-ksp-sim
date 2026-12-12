use glam::{DQuat, DVec3};
use sim_core::{SimWorld, WorldSnapshot};
use sim_data::GameCatalog;
use std::path::Path;

fn start() -> SimWorld {
    let c = GameCatalog::load_from_dir(Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data"))
        .unwrap();
    SimWorld::new_on_launchpad(c.clone(), &c.vessels["orbital_starter"]).unwrap()
}
fn reload(w: &SimWorld) -> SimWorld {
    let text = w.to_snapshot().to_toml_string().unwrap();
    SimWorld::from_snapshot(
        w.catalog.clone(),
        WorldSnapshot::from_toml_str(&text).unwrap(),
    )
    .unwrap()
}
#[test]
fn legacy_snapshot_and_fleet_ids_survive_a_round_trip() {
    let mut w = start();
    let mut old = w.to_snapshot();
    old.fleet = None;
    old.format_version = 1;
    let input = old.to_toml_string().unwrap();
    let old = WorldSnapshot::from_toml_str(&input).unwrap();
    w = SimWorld::from_snapshot(w.catalog.clone(), old).unwrap();
    w.set_maneuver_node(75., 21., 0., 0.);
    w.enqueue_burn(135., 14., 0., 0.).unwrap();
    w.physics.wind = true;
    for i in 1..30 {
        w.spawn_leo_station(140000., (i as f64) * 0.1).unwrap();
    }
    let mut w = reload(&w);
    assert_eq!(w.universe.vessels.len(), 30);
    assert_eq!(w.universe.target_vessel_id, Some(30));
    let before = w.universe.get_vessel(30).unwrap().vessel.pos;
    w.switch_to_vessel(30).unwrap();
    assert!(w.maneuver_node.is_none());
    w.switch_to_vessel(1).unwrap();
    w.step_physics_tick(0.01);
    assert!(before.distance(w.universe.get_vessel(30).unwrap().vessel.pos) > 1.);
    assert_eq!(w.maneuver_node.as_ref().unwrap().dv_prograde_m_s, 21.);
    w.advance_burn();
    assert_eq!(w.maneuver_node.unwrap().dv_prograde_m_s, 14.);
    assert!(w.physics.wind);
}
#[test]
fn stage_with_flight_computer_is_selectable_and_uncrewed() {
    let mut w = start();
    let mut bp = w.catalog.vessels["orbital_starter"].clone();
    let mut computer = bp.parts[1].clone();
    computer.part_id = "probe_octo".into();
    computer.parent_uid = Some(7);
    computer.uid = 100;
    computer.stage_index = 2;
    bp.parts.push(computer);
    w = SimWorld::new_on_launchpad(w.catalog.clone(), &bp).unwrap();
    w.trigger_stage();
    w.trigger_stage();
    let mut w = reload(&w);
    let id = w.universe.vessels.iter().find(|v| v.is_booster).unwrap().id;
    w.switch_to_vessel(id).unwrap();
    assert!(w.vessel.parts.iter().any(|p| p.uid == 100));
    assert!(w.universe.active_vessel().unwrap().runtime.crew.is_empty());
    assert!(w.spawn_eva_astronaut().is_err());
}
#[test]
fn engine_mount_rotation_and_symmetric_copies_drive_force() {
    for copies in [1, 2] {
        let mut w = start();
        let bp = &mut w.vessel;
        let p = bp
            .parts
            .iter_mut()
            .find(|p| p.part_id == "eng_kestrel_sl")
            .unwrap();
        p.local_rotation_deg = [90., 0., 0.];
        p.symmetry_count = copies;
        p.engine_active = true;
        bp.throttle = 1.;
        let (f, torque) = bp.step_propulsion(&w.catalog, 0., DVec3::ZERO, 0.02);
        let f = bp.rot.inverse() * f;
        assert!(bp.current_thrust_n > 100. && f.y.abs() < 0.001 && torque.is_finite());
        if copies == 1 {
            assert!(f.z > 100. && torque.length() > 10.);
        } else {
            assert!(f.length() < 0.001);
        }
    }
}
#[test]
fn bad_background_rotation_cannot_replace_a_save() {
    let mut w = start();
    w.spawn_leo_station(130000., 0.1).unwrap();
    let mut snap = w.to_snapshot();
    snap.fleet.as_mut().unwrap().background[0].vessel.rot = DQuat::from_xyzw(0., 0., 0., 0.);
    assert!(snap.validate().is_err());
}
#[test]
fn undock_restores_identity_and_fuel_after_reload() {
    let mut w = start();
    w.vessel.landed = false;
    w.vessel.pos = DVec3::X * (w.body().radius_m + 135000.);
    let mut other = w.vessel.clone();
    other.pos += DVec3::Z * 5.;
    let id = w
        .universe
        .spawn_background_vessel(w.body_id.clone(), other, false);
    w.select_target(id).unwrap();
    let mass = w.vessel.mass_props.total_mass_kg;
    w.try_dock_with_target().unwrap();
    assert!(w.transfer_crew(true).is_err());
    let mut w = reload(&w);
    assert_eq!(w.undock().unwrap(), id);
    assert_eq!(w.universe.vessels.len(), 2);
    assert!((w.vessel.mass_props.total_mass_kg - mass).abs() < 0.001);
    assert!(
        (w.universe
            .get_vessel(id)
            .unwrap()
            .vessel
            .mass_props
            .total_mass_kg
            - mass)
            .abs()
            < 0.001
    );
}
