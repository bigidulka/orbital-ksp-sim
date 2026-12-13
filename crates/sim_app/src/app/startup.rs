use crate::app::{AppScene, OrbitalSimApp, StartupScene};
use crate::scene::{OrbitCamera, SceneGeometry};
use sim_core::{AscentPhase, SimWorld};

pub(super) fn integrate_to_scene(world: &mut SimWorld, orbit: bool) {
    let dt = 1. / 60.;
    if orbit {
        world.autopilot.enabled = true;
        let mut ticks = 0usize;
        while ticks < 54_000 {
            world.step_physics_tick(dt);
            ticks += 1;
            if world.autopilot.phase == AscentPhase::OrbitAchieved {
                break;
            }
        }
        world.step_frame(dt);
        // Top up all EC batteries to 100% and deploy solar panels in Orbit/Map/SolarMap
        // so starting in orbit has ~100% battery and SAS/WASD never brown out!
        for part in &mut world.vessel.parts {
            if let Some(&cap) = part.capacities_m3.get("ec") {
                if cap > 0.0 {
                    part.resources_m3.insert("ec".to_string(), cap);
                }
            }
        }
        world.solar_deployed = true;
        world.step_frame(0.001);
    } else {
        world.autopilot.enabled = true;
        let mut ticks = 0usize;
        while ticks < 6_000 && world.mission_time_s < 55.0 {
            world.step_physics_tick(dt);
            ticks += 1;
        }
        world.step_frame(dt);
    }
}

impl OrbitalSimApp {
    /// Apply CLI `--start-scene` preset cleanly (Hangar, Pad, Liftoff, Ascent, Orbit, Reentry, Map, SolarMap).
    pub(super) fn apply_startup_scene(&mut self, startup: StartupScene) -> Result<(), String> {
        if startup == StartupScene::Hangar {
            return Ok(());
        }

        if self.catalog.vessels.contains_key("orbital_starter") {
            self.hangar.load_preset("orbital_starter", &self.catalog);
        }
        let mut world = SimWorld::new_on_launchpad(self.catalog.clone(), &self.hangar.blueprint)?;
        world.autopilot.target_orbit_alt_m = self.target_orbit_alt_m;
        let body_r = world.body().radius_m;
        self.map_cam = OrbitCamera::map_default(body_r);
        self.flight_cam = OrbitCamera::flight_default();
        self.map_focus_body_id = None;
        self.fx_solver.reset();

        let dt = 1.0 / 60.0;
        match startup {
            StartupScene::Hangar => {}
            StartupScene::Pad => {
                world.step_frame(dt);
                self.scene = AppScene::Flight;
                self.toast_message =
                    "On Launchpad — press Space to stage or G for Auto-Orbit".into();
            }
            StartupScene::Liftoff => {
                world.vessel.throttle = 1.0;
                world.trigger_stage();
                let mut tmp_geo = SceneGeometry::default();
                for step_i in 0..85 {
                    world.step_physics_tick(dt);
                    crate::scene::build_flight_scene_with_fx_into(
                        &world,
                        &self.flight_cam,
                        16.0 / 9.0,
                        (step_i as f32) * (dt as f32),
                        Some(&mut self.fx_solver),
                        dt as f32,
                        &mut tmp_geo,
                    );
                }
                world.step_frame(dt);
                self.flight_cam.yaw = 0.14;
                self.flight_cam.pitch = 0.20;
                self.flight_cam.distance = 36.0;
                self.flight_cam.target = glam::Vec3::new(0.0, -3.5, 0.0);
                self.scene = AppScene::Flight;
                self.flight_paused = true;
                self.toast_message =
                    "Liftoff — engines at full thrust! [Paused for inspection]".into();
            }
            StartupScene::Ascent => {
                self.prepare_burn_scene(&mut world, false);
                world.autopilot.enabled = false;
                let ascent_nose = (world.vessel.rot * glam::DVec3::Y).normalize();
                world.sas.set_mode(sim_core::SasMode::Hold, ascent_nose);
                self.flight_cam.yaw = 1.15;
                self.flight_cam.pitch = 0.16;
                self.flight_cam.distance = 22.0;
                self.scene = AppScene::Flight;
                self.toast_message = format!(
                    "Ascent T+{:.0}s · Alt {:.1} km",
                    world.mission_time_s,
                    world.telemetry().altitude_m / 1000.0
                );
            }
            StartupScene::Orbit | StartupScene::Map | StartupScene::SolarMap => {
                self.prepare_burn_scene(&mut world, true);
                // Hand control back to SAS HOLD once the startup scene reaches stable orbit
                // so the player can immediately steer with WASD or click any SAS mode!
                world.autopilot.enabled = false;
                let orbit_nose = (world.vessel.rot * glam::DVec3::Y).normalize();
                world.sas.set_mode(sim_core::SasMode::Hold, orbit_nose);
                self.flight_cam.yaw = 0.72;
                self.flight_cam.pitch = 0.42;
                self.flight_cam.distance = 13.5;
                self.scene = if startup == StartupScene::Map || startup == StartupScene::SolarMap {
                    let _ = world.plan_lunar_transfer("selene");
                    self.show_ascent_helper = false;
                    self.ascent_helper_user_toggled = true;
                    if startup == StartupScene::SolarMap {
                        self.map_focus_body_id = Some("sol".to_string());
                        self.map_cam.yaw = 0.75;
                        self.map_cam.pitch = 0.56;
                        self.map_cam.distance = 95_000.0;
                        self.show_maneuver_planner = false;
                    } else {
                        self.map_cam.distance = (body_r as f32 / 1000.0) * 32.0;
                        self.show_maneuver_planner = true;
                    }
                    AppScene::Map
                } else {
                    AppScene::Flight
                };
                self.toast_message = format!(
                    "Stable Orbit · Ap {:.0} km / Pe {:.0} km",
                    world.orbit.apoapsis_alt_m / 1000.0,
                    world.orbit.periapsis_alt_m / 1000.0
                );
            }
            StartupScene::Reentry => {
                // High-energy 32 km hypersonic Mach 6.8 reentry directly into dense atmosphere
                // so the 3D GPU Plasma Shell, per-part directional heating, and ablation sparks shine!
                let up = glam::DVec3::X;
                let east = glam::DVec3::NEG_Z;
                world.vessel.pos = up * (body_r + 32_500.0);
                world.vessel.vel = east * 2_250.0 - up * 240.0;
                world.vessel.landed = false;
                world.vessel.throttle = 0.0;
                if world.vessel.next_stage.is_some() {
                    world.trigger_stage();
                }
                let v_dir = world.vessel.vel.normalize();
                let reentry_nose = (-v_dir * 0.85 + up * 0.52).normalize();
                world.vessel.rot = glam::DQuat::from_rotation_arc(glam::DVec3::Y, reentry_nose);
                world.sas.set_mode(sim_core::SasMode::Hold, reentry_nose);
                world.autopilot.enabled = false;
                let mut tmp_geo = SceneGeometry::default();
                for step_i in 0..95 {
                    world.step_physics_tick(dt);
                    crate::scene::build_flight_scene_with_fx_into(
                        &world,
                        &self.flight_cam,
                        16.0 / 9.0,
                        (step_i as f32) * (dt as f32),
                        Some(&mut self.fx_solver),
                        dt as f32,
                        &mut tmp_geo,
                    );
                }
                for part in &mut world.vessel.parts {
                    if let Some(&cap) = part.capacities_m3.get("ec") {
                        if cap > 0.0 {
                            part.resources_m3.insert("ec".to_string(), cap);
                        }
                    }
                }
                world.step_frame(dt);
                // Start broadside so both the heat shield and the separated streams
                // at the fins remain visible. P freezes the actual flow for inspection.
                self.flight_cam.yaw = 1.57;
                self.flight_cam.pitch = 0.1;
                self.flight_cam.distance = 22.0;
                self.scene = AppScene::Flight;
                self.flight_paused = false;
                self.toast_message = format!(
                    "Atmospheric entry · Mach {:.1} · {:.1} kW/m² · P to pause",
                    world.aero_state.mach,
                    world.aero_state.heat_flux_w_m2 / 1000.0
                );
            }
        }

        self.prev_active_engines = world
            .vessel
            .parts
            .iter()
            .filter(|p| p.engine_active && !p.engine_flameout && p.current_throttle > 0.01)
            .count();
        self.prev_stage_count = world.vessel.parts.len();
        self.prev_orbit_achieved = world.autopilot.phase == AscentPhase::OrbitAchieved;
        self.last_event_seq = world.event_seq;
        self.was_airborne = !world.vessel.landed;
        self.mission_summary_open = false;
        self.mission_summary_dismissed = false;
        world.set_practice();
        self.checkpoint=None;
        self.world = Some(world);
        self.refresh_flight_dv_cache();
        Ok(())
    }
}
