use glam::DVec3;
use sim_core::{
    analyze_staging, sample_atmosphere, AscentPhase, KeplerianElements, SimWorld, Vessel, G0,
};
use sim_data::{AttachMode, GameCatalog, PartInstance, VesselBlueprint};
use std::path::PathBuf;
use std::time::Instant;

fn data_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .join("data")
}

#[test]
fn tsiolkovsky_vacuum_burn_matches_analytical() {
    let catalog = GameCatalog::load_from_dir(data_dir()).unwrap();
    // Single-stage vacuum test craft: pod + medium methalox tank + Vesper vacuum engine
    let bp = VesselBlueprint {
        name: "Tsiolkovsky Test Rig".into(),
        description: String::new(),
        target_body_id: "terran".into(),
        parts: vec![
            PartInstance {
                uid: 1,
                part_id: "pod_mk1".into(),
                parent_uid: None,
                attach_mode: AttachMode::Root,
                local_offset: [0.0, 0.0, 0.0],
                symmetry_count: 1,
                stage_index: 0,
                fuel_fill_ratio: 1.0,
            },
            PartInstance {
                uid: 2,
                part_id: "tank_methalox_med".into(),
                parent_uid: Some(1),
                attach_mode: AttachMode::Bottom,
                local_offset: [0.0, -2.275, 0.0],
                symmetry_count: 1,
                stage_index: 1,
                fuel_fill_ratio: 1.0,
            },
            PartInstance {
                uid: 3,
                part_id: "eng_raptor_vac".into(),
                parent_uid: Some(2),
                attach_mode: AttachMode::Bottom,
                local_offset: [0.0, -2.30, 0.0],
                symmetry_count: 1,
                stage_index: 1,
                fuel_fill_ratio: 1.0,
            },
        ],
    };

    let mut vessel = Vessel::from_blueprint(&bp, &catalog).unwrap();
    let m0 = vessel.mass_props.total_mass_kg;
    let prop_expected = vessel.mass_props.propellant_mass_kg;
    assert!(prop_expected > 3000.0);

    // Get engine Isp_vac from catalog (zero hardcoded constants!)
    let eng_def = catalog.part("eng_raptor_vac").unwrap();
    let (_, _, isp_vac, _, _, _, _) = sim_core::craft::extract_engine_spec(eng_def).unwrap();

    // Activate stage 1 and burn in zero-gravity pure vacuum until propellant is exhausted
    let mut debris_id = 0;
    vessel.activate_next_stage(&catalog, 0.0, &mut debris_id);
    vessel.throttle = 1.0;

    let dt = 1.0 / 120.0;
    let mut speed_num = 0.0;
    for _ in 0..40_000 {
        let m_before = vessel.mass_props.total_mass_kg;
        let (f_world, _) = vessel.step_propulsion(&catalog, 0.0, DVec3::ZERO, dt);
        let m_after = vessel.mass_props.total_mass_kg;
        if f_world.length() <= 1e-6 {
            break;
        }
        // Midpoint mass for clean numerical dv integration
        let m_mid = 0.5 * (m_before + m_after);
        speed_num += (f_world.length() / m_mid) * dt;
    }

    let m1 = vessel.mass_props.total_mass_kg;
    let dv_analytical = isp_vac * G0 * (m0 / m1).ln();
    let rel_err = (speed_num - dv_analytical).abs() / dv_analytical;

    assert!(
        rel_err < 1e-3,
        "Tsiolkovsky mismatch: num={speed_num:.3} m/s vs analytical={dv_analytical:.3} m/s (rel_err={rel_err:.6})"
    );
}

#[test]
fn kepler_orbit_energy_and_angular_momentum_conserved_over_10_orbits() {
    let catalog = GameCatalog::load_from_dir(data_dir()).unwrap();
    let body = catalog.body("terran").unwrap();
    let mu = body.mu_m3_s2;

    // Elliptical orbit: periapsis 150 km, apoapsis 650 km
    let r_pe = body.radius_m + 150_000.0;
    let r_ap = body.radius_m + 650_000.0;
    let a = 0.5 * (r_pe + r_ap);
    let v_pe = (mu * (2.0 / r_pe - 1.0 / a)).sqrt();

    let pos0 = DVec3::new(r_pe, 0.0, 0.0);
    let vel0 = DVec3::new(0.0, 0.0, -v_pe);
    let elem0 = KeplerianElements::from_state(pos0, vel0, mu, body.radius_m);
    let e0 = elem0.specific_energy_j_kg;
    let h0 = elem0.angular_momentum_mag;
    let period = elem0.period_s;

    // 1. Verify exact analytical on-rails propagation over 10 full orbits
    let mut pos = pos0;
    let mut vel = vel0;
    let rail_steps = 400;
    let rail_dt = (10.0 * period) / (rail_steps as f64);
    for _ in 0..rail_steps {
        (pos, vel) = KeplerianElements::propagate_two_body(pos, vel, mu, rail_dt);
    }
    let elem_rail = KeplerianElements::from_state(pos, vel, mu, body.radius_m);
    let rail_e_drift = ((elem_rail.specific_energy_j_kg - e0) / e0).abs();
    let rail_h_drift = ((elem_rail.angular_momentum_mag - h0) / h0).abs();
    assert!(
        rail_e_drift < 1e-10 && rail_h_drift < 1e-10,
        "On-rails drift too large: dE={rail_e_drift:e}, dH={rail_h_drift:e}"
    );

    // 2. Verify RK4 numerical integrator (J2=0 two-body) over 10 full orbits at dt=0.5s
    let mut p_rk = pos0;
    let mut v_rk = vel0;
    let dt_rk = 0.5;
    let rk_steps = ((10.0 * period) / dt_rk).ceil() as usize;
    for _ in 0..rk_steps {
        (p_rk, v_rk) = sim_core::world::rk4_translate(p_rk, v_rk, DVec3::ZERO, mu, body.radius_m, 0.0, dt_rk);
    }
    let elem_rk = KeplerianElements::from_state(p_rk, v_rk, mu, body.radius_m);
    let rk_e_drift = ((elem_rk.specific_energy_j_kg - e0) / e0).abs();
    let rk_h_drift = ((elem_rk.angular_momentum_mag - h0) / h0).abs();
    assert!(
        rk_e_drift < 1e-6 && rk_h_drift < 1e-6,
        "RK4 10-orbit drift exceeded 1e-6: dE={rk_e_drift:e}, dH={rk_h_drift:e}"
    );
}

#[test]
fn decoupler_splits_stage_updates_com_and_spawns_debris() {
    let catalog = GameCatalog::load_from_dir(data_dir()).unwrap();
    let starter = catalog.vessels.get("orbital_starter").unwrap();
    let mut world = SimWorld::new_on_launchpad(catalog.clone(), starter).unwrap();

    let parts_before = world.vessel.parts.len();
    let mass_before = world.vessel.mass_props.total_mass_kg;
    let com_before = world.vessel.mass_props.com_body.y;

    // Stage 2: ignite first stage
    world.trigger_stage();
    assert_eq!(world.debris.len(), 0);
    assert_eq!(world.vessel.parts.len(), parts_before);

    // Stage 1: fire interstage decoupler + ignite upper stage
    world.trigger_stage();
    assert_eq!(world.debris.len(), 1, "decoupler must spawn 1 detached booster debris body");
    assert!(
        world.vessel.parts.len() < parts_before,
        "vessel part count should shrink after decoupling"
    );
    assert!(
        world.vessel.mass_props.total_mass_kg < mass_before * 0.5,
        "dropping first stage should drastically reduce vessel mass"
    );
    assert!(
        world.vessel.mass_props.com_body.y > com_before,
        "CoM should shift upward after dropping heavy lower booster"
    );
    assert!(
        world.debris[0].mass_kg > 5000.0,
        "detached first stage debris should carry its real mass"
    );
}

#[test]
fn atmosphere_monotonicity_and_pressure_thrust_interpolation() {
    let catalog = GameCatalog::load_from_dir(data_dir()).unwrap();
    let body = catalog.body("terran").unwrap();
    let atmo = body.atmosphere.as_ref().unwrap();

    let mut prev_p = f64::INFINITY;
    let mut prev_rho = f64::INFINITY;
    for alt_km in 0..=75 {
        let s = sample_atmosphere(Some(atmo), (alt_km as f64) * 1000.0);
        assert!(s.pressure_pa <= prev_p + 1e-6);
        assert!(s.density_kg_m3 <= prev_rho + 1e-9);
        prev_p = s.pressure_pa;
        prev_rho = s.density_kg_m3;
    }
    let vac = sample_atmosphere(Some(atmo), atmo.max_altitude_m + 1000.0);
    assert_eq!(vac.pressure_pa, 0.0);
    assert_eq!(vac.density_kg_m3, 0.0);

    // Verify sea-level vs vacuum thrust interpolation on Vesper engine
    let starter = catalog.vessels.get("orbital_starter").unwrap();
    let mut v_sl = Vessel::from_blueprint(starter, &catalog).unwrap();
    let mut v_vac = Vessel::from_blueprint(starter, &catalog).unwrap();
    let mut did = 0;
    v_sl.activate_next_stage(&catalog, 101325.0, &mut did);
    v_vac.activate_next_stage(&catalog, 0.0, &mut did);
    v_sl.throttle = 1.0;
    v_vac.throttle = 1.0;
    let (f_sl, _) = v_sl.step_propulsion(&catalog, 1.0, DVec3::ZERO, 0.01);
    let (f_vac, _) = v_vac.step_propulsion(&catalog, 0.0, DVec3::ZERO, 0.01);
    assert!(
        f_vac.length() > f_sl.length() * 1.10,
        "Vacuum thrust ({:.0} N) must exceed sea-level thrust ({:.0} N)",
        f_vac.length(),
        f_sl.length()
    );
}

#[test]
fn end_to_end_launchpad_to_stable_orbit_insertion() {
    let catalog = GameCatalog::load_from_dir(data_dir()).unwrap();
    let starter = catalog.vessels.get("orbital_starter").unwrap();
    let body = catalog.body("terran").unwrap();

    // Verify pre-launch Delta-V analysis agrees with orbital capability
    let dv_summary = analyze_staging(starter, &catalog, body.surface_gravity_m_s2());
    assert!(
        dv_summary.total_dv_vac_m_s > 3600.0,
        "Starter launcher needs >3600 m/s vac dV, got {:.1}",
        dv_summary.total_dv_vac_m_s
    );
    assert!(
        dv_summary.stages.first().map(|s| s.twr_sl).unwrap_or(0.0) > 1.35,
        "First-stage TWR must be >1.35"
    );

    let mut world = SimWorld::new_on_launchpad(catalog.clone(), starter).unwrap();
    world.autopilot.enabled = true;
    world.autopilot.target_orbit_alt_m = 135_000.0;

    let dt = 1.0 / 60.0;
    let max_sim_time_s = 900.0;
    let max_ticks = (max_sim_time_s / dt) as usize;
    let mut achieved = false;

    for _ in 0..max_ticks {
        world.step_physics_tick(dt);
        if world.autopilot.phase == AscentPhase::OrbitAchieved {
            achieved = true;
            break;
        }
    }

    let telem = world.telemetry();
    eprintln!(
        "[ASCENT-TO-ORBIT] t={:.1}s phase={:?} alt={:.1}km Ap={:.1}km Pe={:.1}km ecc={:.5} MaxQ={:.1}kPa rem_dV={:.1}m/s (init_dV={:.1}m/s, prop_left={:.1}kg, wet={:.1}kg) debris={}",
        telem.mission_time_s,
        telem.autopilot_phase,
        telem.altitude_m / 1000.0,
        telem.orbit.apoapsis_alt_m / 1000.0,
        telem.orbit.periapsis_alt_m / 1000.0,
        telem.orbit.eccentricity,
        telem.aero.max_q_pa / 1000.0,
        telem.remaining_dv_vac_m_s,
        dv_summary.total_dv_vac_m_s,
        telem.propellant_mass_kg,
        telem.wet_mass_kg,
        telem.debris_count,
    );

    assert!(achieved, "Autopilot failed to achieve orbit within 900s (phase={:?}, Ap={:.1}km, Pe={:.1}km)",
        telem.autopilot_phase, telem.orbit.apoapsis_alt_m / 1000.0, telem.orbit.periapsis_alt_m / 1000.0);
    assert!(
        telem.orbit.periapsis_alt_m > 100_000.0,
        "Periapsis {:.1} km must be > 100 km",
        telem.orbit.periapsis_alt_m / 1000.0
    );
    assert!(
        telem.orbit.apoapsis_alt_m > 100_000.0,
        "Apoapsis {:.1} km must be > 100 km",
        telem.orbit.apoapsis_alt_m / 1000.0
    );
    assert!(
        telem.orbit.eccentricity < 0.05,
        "Eccentricity {:.5} must be < 0.05",
        telem.orbit.eccentricity
    );
    assert!(telem.aero.max_q_pa > 5_000.0, "Rocket should have flown through real Max-Q");
}

#[test]
fn physics_tick_performance_microbenchmark() {
    let catalog = GameCatalog::load_from_dir(data_dir()).unwrap();
    let starter = catalog.vessels.get("orbital_starter").unwrap();
    let mut world = SimWorld::new_on_launchpad(catalog.clone(), starter).unwrap();
    world.autopilot.enabled = true;

    // Warm up into active atmospheric powered flight
    let dt = 1.0 / 60.0;
    for _ in 0..600 {
        world.step_physics_tick(dt);
    }

    let iters = 10_000;
    let t0 = Instant::now();
    for _ in 0..iters {
        world.step_physics_tick(dt);
    }
    let elapsed = t0.elapsed();
    let us_per_tick = (elapsed.as_secs_f64() * 1e6) / (iters as f64);
    let ticks_per_sec = (iters as f64) / elapsed.as_secs_f64();
    eprintln!(
        "[PERF] sim_core physics tick: {:.2} us/tick ({:.0} ticks/sec)",
        us_per_tick, ticks_per_sec
    );

    // Release target: < 20 us/tick (> 50,000 ticks/sec). Allow debug builds headroom.
    let limit_us = if cfg!(debug_assertions) { 250.0 } else { 20.0 };
    assert!(
        us_per_tick < limit_us,
        "Physics tick too slow: {:.2} us/tick (limit {:.1} us/tick)",
        us_per_tick,
        limit_us
    );
}
