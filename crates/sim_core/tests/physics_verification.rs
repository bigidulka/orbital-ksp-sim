use glam::{DQuat, DVec3};
use sim_core::{
    analyze_staging, sample_atmosphere, terrain_height_at, AscentPhase, FlightEventKind,
    KeplerianElements, SasMode, SimWorld, Vessel, G0,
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
                radius_scale: 1.0,
                height_scale: 1.0,
                local_rotation_deg: [0.0; 3],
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
                radius_scale: 1.0,
                height_scale: 1.0,
                local_rotation_deg: [0.0; 3],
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
                radius_scale: 1.0,
                height_scale: 1.0,
                local_rotation_deg: [0.0; 3],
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

#[test]
fn stack_shielding_reduces_drag_under_nosecone() {
    let catalog = GameCatalog::load_from_dir(data_dir()).unwrap();

    // 1. Blunt exposed 2.5 m stack: flat top of tank_methalox_heavy directly facing airflow
    let blunt_bp = VesselBlueprint {
        name: "Blunt Flat-Top Stack".into(),
        description: String::new(),
        target_body_id: "terran".into(),
        parts: vec![
            PartInstance {
                uid: 1,
                part_id: "tank_methalox_heavy".into(),
                parent_uid: None,
                attach_mode: AttachMode::Root,
                local_offset: [0.0, 0.0, 0.0],
                symmetry_count: 1,
                stage_index: 1,
                fuel_fill_ratio: 1.0,
                radius_scale: 1.0,
                height_scale: 1.0,
                local_rotation_deg: [0.0; 3],
            },
            PartInstance {
                uid: 2,
                part_id: "tank_methalox_heavy".into(),
                parent_uid: Some(1),
                attach_mode: AttachMode::Bottom,
                local_offset: [0.0, -7.50, 0.0],
                symmetry_count: 1,
                stage_index: 1,
                fuel_fill_ratio: 1.0,
                radius_scale: 1.0,
                height_scale: 1.0,
                local_rotation_deg: [0.0; 3],
            },
            PartInstance {
                uid: 3,
                part_id: "eng_titan_heavy".into(),
                parent_uid: Some(2),
                attach_mode: AttachMode::Bottom,
                local_offset: [0.0, -4.625, 0.0],
                symmetry_count: 1,
                stage_index: 1,
                fuel_fill_ratio: 1.0,
                radius_scale: 1.0,
                height_scale: 1.0,
                local_rotation_deg: [0.0; 3],
            },
        ],
    };

    // 2. Identical stack capped with a 2.5 m aerodynamic payload fairing nosecone
    let mut faired_parts = blunt_bp.parts.clone();
    faired_parts.push(PartInstance {
        uid: 4,
        part_id: "fairing_nose_250".into(),
        parent_uid: Some(1),
        attach_mode: AttachMode::Top,
        local_offset: [0.0, 5.05, 0.0], // 3.75 (tank half) + 1.30 (fairing half)
        symmetry_count: 1,
        stage_index: 0,
        fuel_fill_ratio: 1.0,
        radius_scale: 1.0,
        height_scale: 1.0,
        local_rotation_deg: [0.0; 3],
    });
    let faired_bp = VesselBlueprint {
        name: "Faired Nosecone Stack".into(),
        description: String::new(),
        target_body_id: "terran".into(),
        parts: faired_parts,
    };

    let v_blunt = Vessel::from_blueprint(&blunt_bp, &catalog).unwrap();
    let v_faired = Vessel::from_blueprint(&faired_bp, &catalog).unwrap();

    // Fairing dramatically reduces effective frontal drag area and transonic wave-drag form factor
    assert!(
        v_faired.mass_props.effective_drag_area < v_blunt.mass_props.effective_drag_area * 0.5,
        "Faired drag area ({:.3}) should be < 50% of blunt flat-top drag area ({:.3})",
        v_faired.mass_props.effective_drag_area,
        v_blunt.mass_props.effective_drag_area
    );
    assert!(
        v_faired.mass_props.wave_drag_factor < v_blunt.mass_props.wave_drag_factor * 0.6,
        "Faired wave_drag_factor ({:.2}) should be sharply lower than blunt cylinder ({:.2})",
        v_faired.mass_props.wave_drag_factor,
        v_blunt.mass_props.wave_drag_factor
    );

    // Compare actual transonic aerodynamic drag force at Mach ~1.05
    let body = catalog.body("terran").unwrap();
    let atmo = sample_atmosphere(body.atmosphere.as_ref(), 6000.0);
    let v_mach105 = DVec3::new(0.0, atmo.speed_of_sound_m_s * 1.05, 0.0);

    let f_blunt = sim_core::aero::compute_aero_forces_full(
        atmo,
        v_mach105,
        DQuat::IDENTITY,
        v_blunt.mass_props.com_body,
        v_blunt.mass_props.cop_body,
        v_blunt.mass_props.effective_drag_area,
        v_blunt.mass_props.wave_drag_factor,
        v_blunt.mass_props.effective_lift_coeff,
        0.0,
        DVec3::ZERO,
        v_blunt.mass_props.nose_radius_m,
        0.0,
        DVec3::ZERO,
    );
    let f_faired = sim_core::aero::compute_aero_forces_full(
        atmo,
        v_mach105,
        DQuat::IDENTITY,
        v_faired.mass_props.com_body,
        v_faired.mass_props.cop_body,
        v_faired.mass_props.effective_drag_area,
        v_faired.mass_props.wave_drag_factor,
        v_faired.mass_props.effective_lift_coeff,
        0.0,
        DVec3::ZERO,
        v_faired.mass_props.nose_radius_m,
        0.0,
        DVec3::ZERO,
    );

    assert!(
        f_faired.force_world.length() < f_blunt.force_world.length() * 0.45,
        "Transonic drag under fairing ({:.0} N) must be much smaller than blunt flat top ({:.0} N)",
        f_faired.force_world.length(),
        f_blunt.force_world.length()
    );
}

#[test]
fn engine_spool_up_and_asymmetric_thrust_torque() {
    let catalog = GameCatalog::load_from_dir(data_dir()).unwrap();

    // 1. Liquid engine smooth turbopump spool-up (~2.8/s -> ~0.35s) & spool-down
    let liq_bp = VesselBlueprint {
        name: "Liquid Spool Rig".into(),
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
                radius_scale: 1.0,
                height_scale: 1.0,
                local_rotation_deg: [0.0; 3],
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
                radius_scale: 1.0,
                height_scale: 1.0,
                local_rotation_deg: [0.0; 3],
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
                radius_scale: 1.0,
                height_scale: 1.0,
                local_rotation_deg: [0.0; 3],
            },
        ],
    };

    let mut v_liq = Vessel::from_blueprint(&liq_bp, &catalog).unwrap();
    let mut did = 0;
    v_liq.activate_next_stage(&catalog, 0.0, &mut did);
    v_liq.throttle = 1.0;

    let dt = 0.05;
    let (f_t0, _) = v_liq.step_propulsion(&catalog, 0.0, DVec3::ZERO, dt);
    let thr_005 = v_liq.parts[2].current_throttle;
    assert!(
        thr_005 > 0.05 && thr_005 < 0.30,
        "Liquid engine should spool smoothly at t=0.05s, got throttle={thr_005:.3}"
    );
    // Advance another 0.45 s -> should reach full 1.0 throttle
    for _ in 0..9 {
        v_liq.step_propulsion(&catalog, 0.0, DVec3::ZERO, dt);
    }
    let thr_full = v_liq.parts[2].current_throttle;
    assert!(
        (thr_full - 1.0).abs() < 1e-6 && v_liq.current_thrust_n > f_t0.length() * 5.0,
        "Liquid engine should reach 100% throttle by t=0.5s, got {thr_full:.3}"
    );

    // 2. SRB ignites fast (~12/s) and CANNOT be throttled down once lit
    let srb_bp = catalog.vessels.get("sounding_hop").unwrap();
    let mut v_srb = Vessel::from_blueprint(srb_bp, &catalog).unwrap();
    v_srb.activate_next_stage(&catalog, 101325.0, &mut did);
    v_srb.throttle = 0.0; // pilot cuts throttle to zero after SRB ignition!
    v_srb.step_propulsion(&catalog, 1.0, DVec3::ZERO, 0.05);
    let srb_thr_005 = v_srb
        .parts
        .iter()
        .find(|p| p.part_id == "srb_hammer_radial")
        .unwrap()
        .current_throttle;
    assert!(
        srb_thr_005 > 0.55,
        "SRB must spool rapidly (~12/s) even with pilot throttle=0, got {srb_thr_005:.3}"
    );
    v_srb.step_propulsion(&catalog, 1.0, DVec3::ZERO, 0.10);
    let srb_thr_015 = v_srb
        .parts
        .iter()
        .find(|p| p.part_id == "srb_hammer_radial")
        .unwrap()
        .current_throttle;
    assert!(
        (srb_thr_015 - 1.0).abs() < 1e-6,
        "SRB must burn at 100% and ignore throttle=0 once ignited, got {srb_thr_015:.3}"
    );

    // 3. Asymmetric off-center single radial engine generates real pitch/yaw torque `r × F`,
    // whereas symmetric radial pair (`symmetry_count = 2`) produces zero net lateral torque!
    let make_radial_bp = |sym: u8| VesselBlueprint {
        name: format!("Radial Sym {sym}"),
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
                radius_scale: 1.0,
                height_scale: 1.0,
                local_rotation_deg: [0.0; 3],
            },
            PartInstance {
                uid: 2,
                part_id: "tank_rp1_large".into(),
                parent_uid: Some(1),
                attach_mode: AttachMode::Bottom,
                local_offset: [0.0, -3.675, 0.0],
                symmetry_count: 1,
                stage_index: 1,
                fuel_fill_ratio: 1.0,
                radius_scale: 1.0,
                height_scale: 1.0,
                local_rotation_deg: [0.0; 3],
            },
            PartInstance {
                uid: 3,
                part_id: "srb_hammer_radial".into(),
                parent_uid: Some(2),
                attach_mode: AttachMode::Radial,
                local_offset: [1.45, -1.0, 0.0],
                symmetry_count: sym,
                stage_index: 1,
                fuel_fill_ratio: 1.0,
                radius_scale: 1.0,
                height_scale: 1.0,
                local_rotation_deg: [0.0; 3],
            },
        ],
    };

    let mut v_asym = Vessel::from_blueprint(&make_radial_bp(1), &catalog).unwrap();
    let mut v_sym = Vessel::from_blueprint(&make_radial_bp(2), &catalog).unwrap();
    v_asym.activate_next_stage(&catalog, 0.0, &mut did);
    v_sym.activate_next_stage(&catalog, 0.0, &mut did);
    v_asym.throttle = 1.0;
    v_sym.throttle = 1.0;

    // Step until spooled up with zero gimbal command
    let mut torque_asym = DVec3::ZERO;
    let mut torque_sym = DVec3::ZERO;
    for _ in 0..5 {
        let (_, ta) = v_asym.step_propulsion(&catalog, 0.0, DVec3::ZERO, 0.05);
        let (_, ts) = v_sym.step_propulsion(&catalog, 0.0, DVec3::ZERO, 0.05);
        torque_asym = ta;
        torque_sym = ts;
    }

    // Single booster offset at +X thrusting in +Y produces torque around +Z: (dx, dy, 0) × (0, Fy, 0) = (0, 0, dx * Fy)
    assert!(
        torque_asym.z > 100_000.0,
        "Unbalanced off-center radial engine must generate massive yaw/pitch torque (>100 kN·m), got {:?}",
        torque_asym
    );
    assert!(
        torque_sym.length() < 1e-3,
        "Symmetric radial booster pair (sym=2) must cancel lateral thrust torque to ~0, got {:?}",
        torque_sym
    );
}

#[test]
fn reentry_heatshield_ablation_and_overheat_destruction() {
    let catalog = GameCatalog::load_from_dir(data_dir()).unwrap();
    let body = catalog.body("terran").unwrap().clone();

    // Helper to spawn a capsule in fiery hypersonic reentry at 32 km altitude, 2550 m/s
    let spawn_reentry = |bp: &VesselBlueprint, retrograde: bool| -> SimWorld {
        let mut world = SimWorld::new_on_launchpad(catalog.clone(), bp).unwrap();
        let r = body.radius_m + 32_000.0;
        let up = DVec3::X;
        let east = DVec3::Y.cross(up).normalize(); // -Z
        let north = up.cross(east).normalize(); // +Y
        let omega = DVec3::new(0.0, body.angular_velocity_rad_s(), 0.0);

        // Steep orbital reentry trajectory (2550 m/s downward-eastward)
        let v_srf = east * 2420.0 - up * 780.0;
        let pos = up * r;
        let vel = v_srf + omega.cross(pos);

        // Orient vessel either retrograde (heat shield facing airflow, +Y = -v_srf) or prograde (+Y = +v_srf)
        let nose_dir = if retrograde {
            (-v_srf).normalize()
        } else {
            v_srf.normalize()
        };
        let side = nose_dir.cross(north).normalize_or(east);
        let z_axis = side.cross(nose_dir).normalize();
        let rot = DQuat::from_mat3(&glam::DMat3::from_cols(side, nose_dir, z_axis)).normalize();

        world.vessel.pos = pos;
        world.vessel.vel = vel;
        world.vessel.rot = rot;
        world.vessel.ang_vel = DVec3::ZERO;
        world.vessel.landed = false;
        world.sas.set_mode(
            if retrograde {
                SasMode::Retrograde
            } else {
                SasMode::Prograde
            },
            nose_dir,
        );
        world
    };

    // 1. Shielded capsule (pod_mk1 + heat_shield_125) entering retrograde survives & burns ablator
    let shielded_bp = VesselBlueprint {
        name: "Shielded Reentry Pod".into(),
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
                radius_scale: 1.0,
                height_scale: 1.0,
                local_rotation_deg: [0.0; 3],
            },
            PartInstance {
                uid: 2,
                part_id: "heat_shield_125".into(),
                parent_uid: Some(1),
                attach_mode: AttachMode::Bottom,
                local_offset: [0.0, -0.685, 0.0],
                symmetry_count: 1,
                stage_index: 0,
                fuel_fill_ratio: 1.0,
                radius_scale: 1.0,
                height_scale: 1.0,
                local_rotation_deg: [0.0; 3],
            },
        ],
    };

    let mut w_shield = spawn_reentry(&shielded_bp, true);
    let ablator_start = w_shield.telemetry().ablator_remaining_kg;
    assert!(ablator_start > 100.0);

    let dt = 1.0 / 60.0;
    let mut peak_flux = 0.0_f64;
    for _ in 0..1800 {
        w_shield.step_physics_tick(dt);
        peak_flux = peak_flux.max(w_shield.aero_state.heat_flux_w_m2);
        if w_shield.vessel.landed || w_shield.vessel.destroyed {
            break;
        }
    }
    let telem_shield = w_shield.telemetry();
    let ablator_burned = ablator_start - telem_shield.ablator_remaining_kg;
    assert!(
        peak_flux > 100_000.0,
        "Reentry should experience heavy convective heating (>100 kW/m^2), got {peak_flux:.0}"
    );
    assert!(
        ablator_burned > 0.25,
        "Heat shield must burn ablator during hot reentry, burned={ablator_burned:.3} kg"
    );
    assert!(
        !telem_shield.vessel_destroyed,
        "Shielded capsule must survive reentry without thermal destruction (max_temp={:.0} K)",
        telem_shield.aero.max_part_temp_k
    );
    assert_eq!(w_shield.vessel.parts.len(), 2);

    // 2. Unshielded fragile probe entering nose-first at extreme reentry speed overheats & is destroyed
    let unshielded_bp = VesselBlueprint {
        name: "Unshielded Probe".into(),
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
                radius_scale: 1.0,
                height_scale: 1.0,
                local_rotation_deg: [0.0; 3],
            },
            PartInstance {
                uid: 2,
                part_id: "probe_octo".into(),
                parent_uid: Some(1),
                attach_mode: AttachMode::Top,
                local_offset: [0.0, 0.785, 0.0],
                symmetry_count: 1,
                stage_index: 0,
                fuel_fill_ratio: 1.0,
                radius_scale: 1.0,
                height_scale: 1.0,
                local_rotation_deg: [0.0; 3],
            },
        ],
    };

    let mut w_burn = spawn_reentry(&unshielded_bp, false);
    // Steep interplanetary/lunar-return hypersonic entry (20 km, 5200 m/s) where stagnation heating overwhelms an unshielded probe
    let omega = DVec3::new(0.0, body.angular_velocity_rad_s(), 0.0);
    let burn_pos = DVec3::X * (body.radius_m + 20_000.0);
    let east = DVec3::Y.cross(DVec3::X).normalize();
    let v_burn_srf = east * 5000.0 - DVec3::X * 1400.0;
    w_burn.vessel.pos = burn_pos;
    w_burn.vessel.vel = v_burn_srf + omega.cross(burn_pos);

    for _ in 0..1200 {
        w_burn.step_physics_tick(dt);
        if w_burn.vessel.parts.len() < 2 || w_burn.vessel.destroyed {
            break;
        }
    }

    let has_overheat_event = w_burn
        .drain_recent_events()
        .iter()
        .any(|e| e.kind == FlightEventKind::Overheat || e.kind == FlightEventKind::PartDestroyed);
    assert!(
        has_overheat_event,
        "Unshielded high-speed reentry must trigger Overheat / PartDestroyed flight event (max_temp={:.0} K, flux={:.0})",
        w_burn.aero_state.max_part_temp_k,
        w_burn.aero_state.heat_flux_w_m2
    );
    assert!(
        w_burn.vessel.parts.len() < 2 || w_burn.vessel.destroyed,
        "At least the exposed unshielded probe must be destroyed by thermal overheat"
    );
}

#[test]
fn parachute_descent_and_soft_touchdown_vs_hard_impact() {
    let catalog = GameCatalog::load_from_dir(data_dir()).unwrap();
    let body = catalog.body("terran").unwrap().clone();

    // 0. Verify deterministic terrain_height_at: flat KSC plateau (0..1800m), ocean east (0m), hills inland (>0m)
    let pad_dir = DVec3::X;
    let east = DVec3::Y.cross(pad_dir).normalize();
    let west = -east;
    let h_pad = terrain_height_at(&body, pad_dir, pad_dir);
    let h_apron = terrain_height_at(
        &body,
        (pad_dir + west * (1200.0 / body.radius_m)).normalize(),
        pad_dir,
    );
    let h_ocean = terrain_height_at(
        &body,
        (pad_dir + east * (8000.0 / body.radius_m)).normalize(),
        pad_dir,
    );
    let h_inland = terrain_height_at(
        &body,
        (pad_dir + west * (10000.0 / body.radius_m)).normalize(),
        pad_dir,
    );
    assert!(
        (h_pad - 10.0).abs() < 1e-6 && (h_apron - 10.0).abs() < 1e-6,
        "KSC plateau (0..1800 m) must be flat at site_alt=10 m, got pad={h_pad:.2}, apron={h_apron:.2}"
    );
    assert!(
        h_ocean.abs() < 1e-6,
        "Eastern ocean must be at 0 m sea level, got {h_ocean:.3}"
    );
    assert!(
        h_inland > 15.0,
        "Inland terrain west of KSC must rise into rolling hills (>15 m), got {h_inland:.2}"
    );

    // 1. Parachute capsule dropped from 1800 m altitude, tipped 60 deg off-vertical:
    //    canopy smoothly inflates (0 -> 1 over ~2.5s), pendulum torque rights the capsule upright,
    //    terminal descent slows below 10 m/s, and vessel achieves safe Touchdown!
    let chute_bp = VesselBlueprint {
        name: "Recovery Capsule".into(),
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
                radius_scale: 1.0,
                height_scale: 1.0,
                local_rotation_deg: [0.0; 3],
            },
            PartInstance {
                uid: 2,
                part_id: "parachute_mk16".into(),
                parent_uid: Some(1),
                attach_mode: AttachMode::Top,
                local_offset: [0.0, 0.805, 0.0],
                symmetry_count: 1,
                stage_index: 0,
                fuel_fill_ratio: 1.0,
                radius_scale: 1.0,
                height_scale: 1.0,
                local_rotation_deg: [0.0; 3],
            },
        ],
    };

    let mut w_soft = SimWorld::new_on_launchpad(catalog.clone(), &chute_bp).unwrap();
    let omega = DVec3::new(0.0, body.angular_velocity_rad_s(), 0.0);
    let drop_pos = DVec3::X * (body.radius_m + 1800.0);
    w_soft.vessel.pos = drop_pos;
    w_soft.vessel.vel = omega.cross(drop_pos) - DVec3::X * 85.0; // falling at 85 m/s
    // Tilt 60 deg away from upright and turn SAS OFF to prove parachute pendulum torque rights the capsule!
    w_soft.vessel.rot = (w_soft.vessel.rot * DQuat::from_rotation_z(60.0_f64.to_radians())).normalize();
    w_soft.vessel.landed = false;
    w_soft.sas.set_mode(SasMode::Off, DVec3::X);

    // Stage parachute
    w_soft.trigger_stage();

    let dt = 1.0 / 60.0;
    let mut mid_deploy_seen = false;
    let mut full_deploy_seen = false;
    let mut pre_touchdown_upright_dot = 0.0_f64;
    let mut pre_touchdown_vspeed = -999.0_f64;

    for _ in 0..18_000 {
        w_soft.step_physics_tick(dt);
        let frac = w_soft.max_parachute_deploy_frac();
        if frac > 0.1 && frac < 0.9 {
            mid_deploy_seen = true;
        }
        if !w_soft.vessel.landed && frac >= 0.99 {
            let up = w_soft.vessel.pos.normalize();
            let v_srf = w_soft.vessel.vel - omega.cross(w_soft.vessel.pos);
            let vs = v_srf.dot(up);
            if vs < -0.5 {
                full_deploy_seen = true;
                let nose = (w_soft.vessel.rot * DVec3::Y).normalize();
                pre_touchdown_upright_dot = nose.dot(up);
                pre_touchdown_vspeed = vs;
            }
        }
        if w_soft.vessel.landed {
            break;
        }
    }

    assert!(
        mid_deploy_seen && full_deploy_seen,
        "Parachute must inflate smoothly through intermediate fractions to 1.0"
    );
    assert!(
        pre_touchdown_upright_dot > 0.85,
        "Parachute pendulum torque must right tilted capsule upright (dot={pre_touchdown_upright_dot:.3})"
    );
    assert!(
        pre_touchdown_vspeed > -13.5 && pre_touchdown_vspeed < 0.0,
        "Full parachute must slow capsule to safe terminal descent speed (<13.5 m/s), got {pre_touchdown_vspeed:.2} m/s"
    );
    assert!(
        w_soft.vessel.landed && !w_soft.vessel.destroyed,
        "Parachute capsule must land safely intact"
    );
    assert!(
        w_soft
            .drain_recent_events()
            .iter()
            .any(|e| e.kind == FlightEventKind::Touchdown),
        "Safe landing must emit FlightEventKind::Touchdown"
    );

    // 2. Hard impact without parachute (> 22 m/s into surface) destroys vessel & emits Impact/VesselDestroyed
    let mut w_crash = SimWorld::new_on_launchpad(catalog.clone(), &chute_bp).unwrap();
    let crash_pos = DVec3::X * (body.radius_m + 350.0);
    w_crash.vessel.pos = crash_pos;
    w_crash.vessel.vel = omega.cross(crash_pos) - DVec3::X * 90.0; // slamming into ground at 90 m/s
    w_crash.vessel.landed = false;

    for _ in 0..600 {
        w_crash.step_physics_tick(dt);
        if w_crash.vessel.destroyed {
            break;
        }
    }

    assert!(
        w_crash.vessel.destroyed,
        "High-speed unbraked ground impact must mark vessel.destroyed = true"
    );
    assert!(
        w_crash
            .drain_recent_events()
            .iter()
            .any(|e| e.kind == FlightEventKind::Impact || e.kind == FlightEventKind::VesselDestroyed),
        "Hard impact must record Impact / VesselDestroyed event"
    );
    // Stepping after total destruction must remain completely panic-free
    for _ in 0..30 {
        w_crash.step_physics_tick(dt);
    }
}

#[test]
fn aerodynamic_breakup_snaps_long_rocket_on_broadside_max_q() {
    let catalog = GameCatalog::load_from_dir(data_dir()).unwrap();
    let starter = catalog.vessels.get("orbital_starter").unwrap();
    let body = catalog.body("terran").unwrap().clone();
    let omega = DVec3::new(0.0, body.angular_velocity_rad_s(), 0.0);
    let dt = 1.0 / 60.0;

    // Helper: spawn full 2-stage Orbital Starter flying at 7 km altitude, 390 m/s (~28-35 kPa Max-Q)
    let spawn_max_q = |aoa_deg: f64| -> SimWorld {
        let mut world = SimWorld::new_on_launchpad(catalog.clone(), starter).unwrap();
        let alt_m = 7_000.0;
        let up = DVec3::X;
        let east = DVec3::Y.cross(up).normalize(); // -Z
        let north = up.cross(east).normalize(); // +Y

        let pos = up * (body.radius_m + alt_m);
        let v_air = up * 390.0; // vertical supersonic climb at Max-Q
        world.vessel.pos = pos;
        world.vessel.vel = v_air + omega.cross(pos);

        // Rotate nose by `aoa_deg` away from velocity vector (+X -> tilt toward east)
        let aoa_rad = aoa_deg.to_radians();
        let nose = (up * aoa_rad.cos() + east * aoa_rad.sin()).normalize();
        let side = nose.cross(north).normalize_or(east);
        let z_axis = side.cross(nose).normalize();
        let rot = DQuat::from_mat3(&glam::DMat3::from_cols(side, nose, z_axis)).normalize();

        world.vessel.rot = rot;
        world.vessel.ang_vel = DVec3::ZERO;
        world.vessel.landed = false;
        world.sas.set_mode(SasMode::Off, nose);
        world
    };

    // 1. Normal prograde flight at Max-Q (0 deg AoA): stays completely intact, stress_ratio << 1.0
    let mut w_prograde = spawn_max_q(0.0);
    let parts_init = w_prograde.vessel.parts.len();
    for _ in 0..60 {
        w_prograde.step_physics_tick(dt);
    }
    assert_eq!(
        w_prograde.vessel.parts.len(),
        parts_init,
        "Normal prograde Max-Q flight must NOT break the rocket"
    );
    assert!(
        w_prograde.last_aero_stress_ratio < 0.25,
        "Prograde Max-Q stress ratio should be tiny, got {:.3}",
        w_prograde.last_aero_stress_ratio
    );
    assert!(
        w_prograde.explosions.is_empty(),
        "Prograde Max-Q must not emit explosions"
    );

    // 2. Violent broadside 45° AoA at supersonic Max-Q for > 0.35 s: snaps structurally + emits explosion!
    let mut w_snap = spawn_max_q(45.0);
    let mut snapped = false;
    let mut peak_stress = 0.0_f64;
    for _ in 0..60 {
        // Hold violent 45° broadside orientation against the airflow to sustain Max-Q bending load
        let up = w_snap.vessel.pos.normalize();
        let east = DVec3::Y.cross(up).normalize();
        let north = up.cross(east).normalize();
        let v_air = up * 390.0;
        w_snap.vessel.vel = v_air + omega.cross(w_snap.vessel.pos);
        let aoa_rad = 45.0_f64.to_radians();
        let nose = (up * aoa_rad.cos() + east * aoa_rad.sin()).normalize();
        let side = nose.cross(north).normalize_or(east);
        let z_axis = side.cross(nose).normalize();
        w_snap.vessel.rot = DQuat::from_mat3(&glam::DMat3::from_cols(side, nose, z_axis)).normalize();
        w_snap.vessel.ang_vel = DVec3::ZERO;

        w_snap.step_physics_tick(dt);
        peak_stress = peak_stress.max(w_snap.last_aero_stress_ratio);
        if w_snap.vessel.parts.len() < parts_init {
            snapped = true;
            break;
        }
    }

    assert!(
        peak_stress >= 1.0,
        "Broadside 45° supersonic Max-Q must push aero_stress_ratio >= 1.0, got {peak_stress:.3}"
    );
    assert!(
        snapped && w_snap.vessel.parts.len() < parts_init,
        "Broadside 45° supersonic Max-Q must snap a non-root structural part"
    );
    assert!(
        w_snap
            .drain_recent_events()
            .iter()
            .any(|e| e.kind == FlightEventKind::StructuralFailure),
        "Aerodynamic breakup must record FlightEventKind::StructuralFailure"
    );
    assert!(
        !w_snap.explosions.is_empty(),
        "Aerodynamic breakup must emit an ExplosionRecord at the snapped joint"
    );
    assert!(
        w_snap.mission_stats.parts_lost > 0,
        "MissionStats.parts_lost must increment on structural breakup"
    );
}

#[test]
fn landing_legs_toggle_changes_touchdown_envelope() {
    let catalog = GameCatalog::load_from_dir(data_dir()).unwrap();
    let body = catalog.body("terran").unwrap().clone();
    let omega = DVec3::new(0.0, body.angular_velocity_rad_s(), 0.0);
    let dt = 1.0 / 60.0;

    // Compact lander with 4 radial landing legs
    let lander_bp = VesselBlueprint {
        name: "Leg Envelope Lander".into(),
        description: String::new(),
        target_body_id: "terran".into(),
        parts: vec![
            PartInstance {
                uid: 1,
                part_id: "pod_lander_can".into(),
                parent_uid: None,
                attach_mode: AttachMode::Root,
                local_offset: [0.0, 0.0, 0.0],
                symmetry_count: 1,
                stage_index: 0,
                fuel_fill_ratio: 1.0,
                radius_scale: 1.0,
                height_scale: 1.0,
                local_rotation_deg: [0.0; 3],
            },
            PartInstance {
                uid: 2,
                part_id: "tank_methalox_med".into(),
                parent_uid: Some(1),
                attach_mode: AttachMode::Bottom,
                local_offset: [0.0, -2.325, 0.0],
                symmetry_count: 1,
                stage_index: 1,
                fuel_fill_ratio: 0.2,
                radius_scale: 1.0,
                height_scale: 1.0,
                local_rotation_deg: [0.0; 3],
            },
            PartInstance {
                uid: 3,
                part_id: "landing_leg_lt1".into(),
                parent_uid: Some(2),
                attach_mode: AttachMode::Radial,
                local_offset: [0.625, -1.25, 0.0],
                symmetry_count: 4,
                stage_index: 1,
                fuel_fill_ratio: 1.0,
                radius_scale: 1.0,
                height_scale: 1.0,
                local_rotation_deg: [0.0; 3],
            },
        ],
    };

    // Helper: drop lander cleanly onto the flat KSC plateau at ~12 m/s touchdown velocity
    let drop_at_12ms = |deploy_legs: bool| -> SimWorld {
        let mut world = SimWorld::new_on_launchpad(catalog.clone(), &lander_bp).unwrap();
        assert!(world.vessel.has_landing_legs());
        assert!(
            world.vessel.landing_legs_deployed,
            "Vessel with legs should start deployed on launchpad"
        );
        let drag_deployed = world.vessel.mass_props.effective_drag_area;
        if !deploy_legs {
            let new_state = world.toggle_landing_legs();
            assert!(!new_state, "toggle_landing_legs should retract legs");
            let drag_retracted = world.vessel.mass_props.effective_drag_area;
            assert!(
                drag_deployed > drag_retracted + 0.30,
                "Deployed legs must add +0.35 m^2 drag (deployed={drag_deployed:.3}, retracted={drag_retracted:.3})"
            );
            assert!(
                world
                    .drain_recent_events()
                    .iter()
                    .any(|e| e.kind == FlightEventKind::LandingGear),
                "Toggling landing legs must record FlightEventKind::LandingGear"
            );
        }

        let com_above =
            (world.vessel.mass_props.com_body.y - world.vessel.mass_props.bottom_extent_m).max(0.5);
        let pad_alt = body.launch_site.as_ref().map(|s| s.altitude_m).unwrap_or(10.0);
        // Drop from 0.25 m above deck at 12.0 m/s downward so impact occurs at ~12.0-12.2 m/s
        let drop_r = body.radius_m + pad_alt + com_above + 0.25;
        let up = DVec3::X;
        world.vessel.pos = up * drop_r;
        world.vessel.vel = omega.cross(world.vessel.pos) - up * 12.0;
        world.vessel.landed = false;

        for _ in 0..300 {
            world.step_physics_tick(dt);
            if world.vessel.landed || world.vessel.parts.len() < 3 {
                break;
            }
        }
        world
    };

    // 1. Retracted legs at 12 m/s -> exceeds 9.0 m/s bare hull limit and breaks bottom part!
    let w_retracted = drop_at_12ms(false);
    assert!(
        w_retracted.vessel.parts.len() < 3 || w_retracted.vessel.destroyed,
        "Retracted landing legs at 12 m/s must fail (limit 9.0 m/s), parts={}",
        w_retracted.vessel.parts.len()
    );
    assert!(
        w_retracted
            .drain_recent_events()
            .iter()
            .any(|e| e.kind == FlightEventKind::Impact),
        "Retracted 12 m/s touchdown must record FlightEventKind::Impact"
    );

    // 2. Deployed legs at 12 m/s -> safely within 14.5 m/s leg limit, lands intact with Touchdown!
    let w_deployed = drop_at_12ms(true);
    assert_eq!(
        w_deployed.vessel.parts.len(),
        3,
        "Deployed landing legs must survive 12 m/s touchdown completely intact"
    );
    assert!(
        w_deployed.vessel.landed && !w_deployed.vessel.destroyed,
        "Deployed landing legs must settle cleanly into landed state"
    );
    assert!(
        w_deployed
            .drain_recent_events()
            .iter()
            .any(|e| e.kind == FlightEventKind::Touchdown),
        "Deployed 12 m/s landing must emit FlightEventKind::Touchdown"
    );
    let telem = w_deployed.telemetry();
    assert!(telem.has_landing_legs && telem.landing_legs_deployed);
}

#[test]
fn ocean_splashdown_sets_splashed_and_tracks_mission_stats() {
    let catalog = GameCatalog::load_from_dir(data_dir()).unwrap();
    let body = catalog.body("terran").unwrap().clone();
    let omega = DVec3::new(0.0, body.angular_velocity_rad_s(), 0.0);
    let dt = 1.0 / 60.0;

    let chute_bp = VesselBlueprint {
        name: "Ocean Splashdown Capsule".into(),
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
                radius_scale: 1.0,
                height_scale: 1.0,
                local_rotation_deg: [0.0; 3],
            },
            PartInstance {
                uid: 2,
                part_id: "parachute_mk16".into(),
                parent_uid: Some(1),
                attach_mode: AttachMode::Top,
                local_offset: [0.0, 0.805, 0.0],
                symmetry_count: 1,
                stage_index: 0,
                fuel_fill_ratio: 1.0,
                radius_scale: 1.0,
                height_scale: 1.0,
                local_rotation_deg: [0.0; 3],
            },
        ],
    };

    let mut world = SimWorld::new_on_launchpad(catalog.clone(), &chute_bp).unwrap();
    // Place capsule 8.0 km east of launchpad (well past the ~4.2 km coastline, over 0.0 m ocean)
    let pad_dir = world.launchpad_up_body_fixed;
    let east = DVec3::Y.cross(pad_dir).normalize();
    let ocean_dir = (pad_dir + east * (8_000.0 / body.radius_m)).normalize();
    let h_ocean = terrain_height_at(&body, ocean_dir, pad_dir);
    assert!(
        h_ocean <= 0.05,
        "Expected ocean at 0.0 m 8 km east of KSC, got {h_ocean:.3} m"
    );

    let drop_alt_m = 1_200.0;
    let drop_pos = ocean_dir * (body.radius_m + drop_alt_m);
    world.vessel.pos = drop_pos;
    world.vessel.vel = omega.cross(drop_pos) - ocean_dir * 65.0;
    let north = ocean_dir.cross(east).normalize();
    world.vessel.rot = DQuat::from_mat3(&glam::DMat3::from_cols(east, ocean_dir, -north)).normalize();
    world.vessel.ang_vel = DVec3::ZERO;
    world.vessel.landed = false;

    // Stage recovery parachute
    world.trigger_stage();

    for _ in 0..18_000 {
        world.step_physics_tick(dt);
        if world.vessel.landed || world.vessel.destroyed {
            break;
        }
    }

    let telem = world.telemetry();
    assert!(
        world.vessel.landed && world.vessel.splashed && !world.vessel.destroyed,
        "Capsule over eastern ocean under parachute must safely splash down (landed={}, splashed={}, destroyed={})",
        world.vessel.landed,
        world.vessel.splashed,
        world.vessel.destroyed
    );
    assert!(telem.splashed, "FlightTelemetry.splashed must be true after splashdown");
    assert!(
        world
            .drain_recent_events()
            .iter()
            .any(|e| e.kind == FlightEventKind::Splashdown),
        "Ocean landing must record FlightEventKind::Splashdown"
    );
    assert!(
        world.event_seq >= 2,
        "event_seq must monotonically increment across stage + splashdown events, got {}",
        world.event_seq
    );
    assert!(
        world.mission_stats.max_altitude_m >= 1_150.0,
        "MissionStats.max_altitude_m must record drop altitude (~1200 m), got {:.1}",
        world.mission_stats.max_altitude_m
    );
    assert!(
        world.mission_stats.max_speed_m_s >= 60.0,
        "MissionStats.max_speed_m_s must track peak flight speed, got {:.1}",
        world.mission_stats.max_speed_m_s
    );
    assert!(
        world.mission_stats.stages_fired >= 1,
        "MissionStats.stages_fired must record parachute stage activation"
    );
    assert_eq!(
        world.mission_stats.parts_lost, 0,
        "Clean splashdown must lose 0 parts"
    );
}

#[test]
fn lunar_transfer_maneuver_and_selene_soi_transition_end_to_end() {
    let catalog = GameCatalog::load_from_dir(data_dir()).unwrap();
    let bp = catalog.vessels.get("orbital_starter").unwrap();
    let mut world = SimWorld::new_on_launchpad(catalog.clone(), bp).unwrap();
    let body = world.body().clone();

    // Place upper-stage-capable spacecraft in clean 135 km equatorial LEO around Terran
    let r = body.radius_m + 135_000.0;
    let v_circ = (body.mu_m3_s2 / r).sqrt();
    world.vessel.pos = DVec3::new(r, 0.0, 0.0);
    world.vessel.vel = DVec3::new(0.0, 0.0, -v_circ);
    world.vessel.landed = false;
    world.orbit = sim_core::KeplerianElements::from_state(
        world.vessel.pos,
        world.vessel.vel,
        body.mu_m3_s2,
        body.radius_m,
    );

    // 1. Plan one-click Hohmann lunar transfer to Selene
    let node = world
        .plan_lunar_transfer("selene")
        .expect("must find Selene transfer window from 135 km LEO");
    let pred = world
        .maneuver_prediction
        .clone()
        .expect("maneuver prediction must exist");
    let enc = pred
        .encounter
        .expect("planned lunar transfer must intercept Selene SOI");
    assert_eq!(enc.target_body_id, "selene");
    assert!(
        node.total_dv_m_s() > 750.0 && node.total_dv_m_s() < 980.0,
        "Selene TLI dv should be ~810-900 m/s, got {:.1}",
        node.total_dv_m_s()
    );

    // 2. Test F5/F9 Quicksave -> Quickload roundtrip preserving the planned maneuver node!
    let snap = world.to_snapshot();
    let toml_str = snap.to_toml_string().expect("serialize snapshot");
    let restored = SimWorld::from_snapshot(
        catalog.clone(),
        sim_core::WorldSnapshot::from_toml_str(&toml_str).expect("parse snapshot"),
    )
    .expect("restore world");
    assert!(restored.maneuver_node.is_some());
    assert!((restored.vessel.pos - world.vessel.pos).length() < 1e-3);

    // 3. Apply the impulsive TLI burn at node.burn_time_s and warp on rails until entering Selene SOI!
    let mut world = restored;
    let dt_to_burn = (node.burn_time_s - world.mission_time_s).max(0.0);
    if dt_to_burn > 0.0 {
        let (p, v) = sim_core::KeplerianElements::propagate_two_body(
            world.vessel.pos,
            world.vessel.vel,
            body.mu_m3_s2,
            dt_to_burn,
        );
        world.vessel.pos = p;
        world.vessel.vel = v;
        world.mission_time_s = node.burn_time_s;
    }
    world.vessel.vel += node.dv_vector_inertial(world.vessel.pos, world.vessel.vel);
    world.clear_maneuver_node();
    world.orbit = sim_core::KeplerianElements::from_state(
        world.vessel.pos,
        world.vessel.vel,
        body.mu_m3_s2,
        body.radius_m,
    );
    world.refresh_maneuver_prediction();
    assert!(
        world.current_encounter.is_some(),
        "Post-TLI coasting trajectory must predict live Selene SOI encounter"
    );

    // On-rails warp at 1000x should automatically clamp and transition cleanly into Selene SOI!
    world.warp_index = 6; // 1000x
    let mut entered_selene = false;
    for _ in 0..800 {
        world.step_on_rails(60.0);
        if world.body_id == "selene" {
            entered_selene = true;
            break;
        }
    }
    assert!(
        entered_selene,
        "Spacecraft on TLI trajectory must cleanly transition into Selene SOI (still at '{}')",
        world.body_id
    );
    assert_eq!(
        world.warp_index, 0,
        "Time warp must auto-drop to 1x upon SOI crossing (anti-overshoot invariant)"
    );
    assert!(
        world
            .drain_recent_events()
            .iter()
            .any(|e| e.kind == FlightEventKind::SoiTransition),
        "SOI crossing must emit FlightEventKind::SoiTransition"
    );
}
