use crate::aero::{compute_aero_forces, step_part_temperature, AeroState};
use crate::atmosphere::{sample_atmosphere, AtmoSample};
use crate::autopilot::{AscentPhase, GravityTurnAutopilot, SasMode, SasPid};
use crate::craft::{DebrisBody, Vessel};
use crate::orbit::{body_orbit_state_at, KeplerianElements, OrbitPoint};
use crate::staging::{analyze_staging, VesselDeltaVSummary};
use glam::{DQuat, DVec3};
use sim_data::{BodyDef, GameCatalog, PartModule, VesselBlueprint};
use std::sync::Arc;

/// Time warp mode: physics substepped (1x..4x) vs analytical Keplerian on-rails (10x..10000x).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WarpMode {
    Physics,
    OnRails,
}

/// Complete real-time flight telemetry snapshot for HUD, navball, and tests.
#[derive(Debug, Clone)]
pub struct FlightTelemetry {
    pub mission_time_s: f64,
    pub altitude_m: f64,
    pub vertical_speed_m_s: f64,
    pub surface_speed_m_s: f64,
    pub orbital_speed_m_s: f64,
    pub heading_deg: f64,
    pub pitch_deg: f64,
    pub roll_deg: f64,
    pub prograde_pitch_deg: f64,
    pub prograde_heading_deg: f64,
    pub thrust_n: f64,
    pub isp_s: f64,
    pub twr_current: f64,
    pub wet_mass_kg: f64,
    pub propellant_mass_kg: f64,
    pub active_stage_fuel_frac: f64,
    pub remaining_dv_vac_m_s: f64,
    pub atmo: AtmoSample,
    pub aero: AeroState,
    pub orbit: KeplerianElements,
    pub warp_factor: f64,
    pub warp_mode: WarpMode,
    pub sas_mode: SasMode,
    pub autopilot_enabled: bool,
    pub autopilot_phase: AscentPhase,
    pub landed: bool,
    pub debris_count: usize,
}

/// Complete deterministic `f64` orbital + atmospheric simulation world.
pub struct SimWorld {
    pub catalog: Arc<GameCatalog>,
    pub body_id: String,
    pub vessel: Vessel,
    pub debris: Vec<DebrisBody>,
    pub mission_time_s: f64,
    pub fixed_dt: f64,
    pub warp_levels: Vec<f64>,
    pub warp_index: usize,
    pub sas: SasPid,
    pub autopilot: GravityTurnAutopilot,
    pub manual_attitude_input: DVec3,
    pub aero_state: AeroState,
    pub last_atmo: AtmoSample,
    pub orbit: KeplerianElements,
    pub orbit_points: Vec<OrbitPoint>,
    pub launchpad_pos_body_fixed: DVec3,
    pub launchpad_up_body_fixed: DVec3,
    next_debris_id: u64,
    orbit_sample_accum_s: f64,
    pub last_step_us: f64,
}

impl SimWorld {
    /// Construct a simulation world with the given vessel standing on the home body's launchpad.
    pub fn new_on_launchpad(
        catalog: Arc<GameCatalog>,
        blueprint: &VesselBlueprint,
    ) -> Result<Self, String> {
        let body_id = if catalog.body(&blueprint.target_body_id).is_some() {
            blueprint.target_body_id.clone()
        } else {
            catalog
                .home_body()
                .map(|b| b.id.clone())
                .ok_or_else(|| "No celestial bodies in catalog".to_string())?
        };
        let body = catalog
            .body(&body_id)
            .ok_or_else(|| format!("Body '{}' not found", body_id))?
            .clone();

        let mut vessel = Vessel::from_blueprint(blueprint, &catalog)?;

        let (lat_deg, lon_deg, site_alt) = body
            .launch_site
            .as_ref()
            .map(|s| (s.latitude_deg, s.longitude_deg, s.altitude_m))
            .unwrap_or((0.0, 0.0, 10.0));

        let lat = lat_deg.to_radians();
        let lon = lon_deg.to_radians();
        // Body-fixed unit normal at launch site (at t=0 body-fixed coincides with inertial frame):
        // Equator lon=0 -> +X, lon=90E -> -Z (matches +Y right-handed eastward rotation!)
        let up_fixed = DVec3::new(
            lat.cos() * lon.cos(),
            lat.sin(),
            -lat.cos() * lon.sin(),
        )
        .normalize();

        let pad_radius = body.radius_m + site_alt;
        let pad_pos_fixed = up_fixed * pad_radius;

        // Place rocket so its bottom extent rests cleanly on the pad deck
        let com_above_bottom = vessel.mass_props.com_body.y - vessel.mass_props.bottom_extent_m;
        let vessel_pos = up_fixed * (pad_radius + com_above_bottom.max(0.5));
        let omega = DVec3::new(0.0, body.angular_velocity_rad_s(), 0.0);
        let pad_vel = omega.cross(vessel_pos);

        // Align rocket +Y (nose) with local Up, and rocket +X/+Z cleanly with North/East
        let east = DVec3::Y.cross(up_fixed).normalize_or(DVec3::NEG_Z);
        let north = up_fixed.cross(east).normalize_or(DVec3::Y);
        // Body basis: +X = East, +Y = Up (nose), +Z = -North -> right-handed: East × Up = -North!
        // Verify: X × Y = east × up = -north. So Z = -north gives det = +1!
        let rot_mat = glam::DMat3::from_cols(east, up_fixed, -north);
        let vessel_rot = DQuat::from_mat3(&rot_mat).normalize();

        vessel.pos = vessel_pos;
        vessel.vel = pad_vel;
        vessel.rot = vessel_rot;
        vessel.ang_vel = DVec3::ZERO;
        vessel.landed = true;

        let orbit = KeplerianElements::from_state(vessel.pos, vessel.vel, body.mu_m3_s2, body.radius_m);
        let last_atmo = sample_atmosphere(body.atmosphere.as_ref(), site_alt);

        let mut sas = SasPid::default();
        sas.set_mode(SasMode::Hold, up_fixed);

        Ok(Self {
            catalog,
            body_id,
            vessel,
            debris: Vec::new(),
            mission_time_s: 0.0,
            fixed_dt: 1.0 / 60.0,
            warp_levels: vec![1.0, 2.0, 4.0, 10.0, 50.0, 250.0, 1000.0, 10000.0],
            warp_index: 0,
            sas,
            autopilot: GravityTurnAutopilot::default(),
            manual_attitude_input: DVec3::ZERO,
            aero_state: AeroState::default(),
            last_atmo,
            orbit,
            orbit_points: Vec::new(),
            launchpad_pos_body_fixed: pad_pos_fixed,
            launchpad_up_body_fixed: up_fixed,
            next_debris_id: 0,
            orbit_sample_accum_s: 0.0,
            last_step_us: 0.0,
        })
    }

    /// Hot-swap the declarative `GameCatalog` while preserving live flight kinematics!
    pub fn hot_reload_catalog(&mut self, new_catalog: Arc<GameCatalog>) {
        self.catalog = new_catalog;
        self.vessel.mark_mass_dirty();
        self.vessel.recompute_mass_properties(&self.catalog);
    }

    pub fn body(&self) -> &BodyDef {
        self.catalog
            .body(&self.body_id)
            .or_else(|| self.catalog.home_body())
            .expect("catalog validated to contain at least one body")
    }

    pub fn current_warp_factor(&self) -> f64 {
        self.warp_levels.get(self.warp_index).copied().unwrap_or(1.0)
    }

    pub fn can_on_rails_warp(&self) -> bool {
        let body = self.body();
        let alt = self.vessel.pos.length() - body.radius_m;
        let atmo_max = body
            .atmosphere
            .as_ref()
            .map(|a| a.max_altitude_m)
            .unwrap_or(0.0);
        !self.vessel.landed
            && alt > atmo_max
            && self.vessel.current_thrust_n < 1.0
            && self.vessel.throttle < 1e-4
    }

    pub fn effective_warp_mode(&self) -> WarpMode {
        let wf = self.current_warp_factor();
        if wf > 4.5 && self.can_on_rails_warp() {
            WarpMode::OnRails
        } else {
            WarpMode::Physics
        }
    }

    pub fn effective_warp_factor(&self) -> f64 {
        let wf = self.current_warp_factor();
        if wf > 4.5 && !self.can_on_rails_warp() {
            4.0
        } else {
            wf
        }
    }

    pub fn increase_warp(&mut self) {
        if self.warp_index + 1 < self.warp_levels.len() {
            let next_wf = self.warp_levels[self.warp_index + 1];
            if next_wf <= 4.5 || self.can_on_rails_warp() {
                self.warp_index += 1;
            }
        }
    }

    pub fn decrease_warp(&mut self) {
        if self.warp_index > 0 {
            self.warp_index -= 1;
        }
    }

    pub fn reset_warp(&mut self) {
        self.warp_index = 0;
    }

    /// Fire the next stage (Spacebar).
    pub fn trigger_stage(&mut self) {
        let p_amb = self.last_atmo.pressure_pa;
        let spawned = self
            .vessel
            .activate_next_stage(&self.catalog, p_amb, &mut self.next_debris_id);
        self.debris.extend(spawned);
    }

    /// Current planet rotation angle (radians around +Y) at `mission_time_s`.
    pub fn planet_rotation_rad(&self) -> f64 {
        self.body().angular_velocity_rad_s() * self.mission_time_s
    }

    /// Current inertial position and normal of the launchpad (rotates with planet).
    pub fn launchpad_world_pose(&self) -> (DVec3, DVec3) {
        let q = DQuat::from_rotation_y(self.planet_rotation_rad());
        (
            q * self.launchpad_pos_body_fixed,
            (q * self.launchpad_up_body_fixed).normalize(),
        )
    }

    /// Inertial positions of all child bodies (e.g., Moon) at current `mission_time_s`.
    pub fn child_body_positions(&self) -> Vec<(String, String, DVec3, f64, [f32; 3])> {
        let parent_mu = self.body().mu_m3_s2;
        let mut res = Vec::new();
        for b in self.catalog.bodies.values() {
            if b.parent_id.as_deref() == Some(self.body_id.as_str()) {
                if let Some(orb) = &b.orbit {
                    let (pos, _) = body_orbit_state_at(orb, parent_mu, self.mission_time_s);
                    res.push((b.id.clone(), b.name.clone(), pos, b.radius_m, b.surface_color));
                }
            }
        }
        res
    }

    /// Advance the world by one real-time frame `real_dt_s` respecting current time warp.
    pub fn step_frame(&mut self, real_dt_s: f64) {
        let clamped_dt = real_dt_s.clamp(0.0, 0.05);
        let mode = self.effective_warp_mode();
        let warp = self.effective_warp_factor();
        let total_sim_dt = clamped_dt * warp;

        if mode == WarpMode::OnRails {
            self.step_on_rails(total_sim_dt);
        } else {
            // Substep at fixed_dt for rock-solid RK4 + PID stability
            let substeps = ((total_sim_dt / self.fixed_dt).ceil() as usize).clamp(1, 16);
            let dt = total_sim_dt / (substeps as f64);
            for _ in 0..substeps {
                self.step_physics_tick(dt);
            }
        }

        // Refresh sampled orbital trajectory line cleanly
        self.orbit_sample_accum_s += clamped_dt;
        if self.orbit_points.is_empty() || self.orbit_sample_accum_s >= 0.05 {
            self.orbit_sample_accum_s = 0.0;
            self.orbit_points = self.orbit.sample_trajectory(192);
        }
    }

    /// Analytical Keplerian on-rails warp (exact two-body propagation, zero numerical drift!).
    pub fn step_on_rails(&mut self, dt: f64) {
        let body = self.body().clone();
        let (new_pos, new_vel) =
            KeplerianElements::propagate_two_body(self.vessel.pos, self.vessel.vel, body.mu_m3_s2, dt);
        self.vessel.pos = new_pos;
        self.vessel.vel = new_vel;
        self.vessel.ang_vel = DVec3::ZERO;

        // Also propagate any debris on rails
        for d in &mut self.debris {
            let (dp, dv) = KeplerianElements::propagate_two_body(d.pos, d.vel, body.mu_m3_s2, dt);
            d.pos = dp;
            d.vel = dv;
            d.age_s += dt;
        }

        self.mission_time_s += dt;
        let alt = self.vessel.pos.length() - body.radius_m;
        self.last_atmo = sample_atmosphere(body.atmosphere.as_ref(), alt);
        self.orbit = KeplerianElements::from_state(self.vessel.pos, self.vessel.vel, body.mu_m3_s2, body.radius_m);

        // Drop back to 1x physics if entering atmosphere!
        let atmo_max = body.atmosphere.as_ref().map(|a| a.max_altitude_m).unwrap_or(0.0);
        if alt <= atmo_max + 2000.0 && self.warp_index > 2 {
            self.warp_index = 0;
        }
    }

    /// Execute a single fixed-dt physics tick (RK4 translational + attitude + propulsion + aero + heating).
    pub fn step_physics_tick(&mut self, dt: f64) {
        let body = self.body().clone();
        let mu = body.mu_m3_s2;
        let r_body = body.radius_m;
        let j2 = body.j2;
        let omega_vec = DVec3::new(0.0, body.angular_velocity_rad_s(), 0.0);

        self.vessel.recompute_mass_properties(&self.catalog);

        let r_mag = self.vessel.pos.length().max(1.0);
        let alt = r_mag - r_body;
        let atmo = sample_atmosphere(body.atmosphere.as_ref(), alt);
        self.last_atmo = atmo;

        let v_atmo = omega_vec.cross(self.vessel.pos);
        let v_surface = self.vessel.vel - v_atmo;

        // Update osculating elements before autopilot decision
        self.orbit = KeplerianElements::from_state(self.vessel.pos, self.vessel.vel, mu, r_body);

        // 1. Autopilot or SAS attitude/throttle computation
        let next_stage_recovery_only = self.next_stage_is_recovery_only();
        let est_accel = if self.vessel.current_thrust_n > 1.0 {
            self.vessel.current_thrust_n / self.vessel.mass_props.total_mass_kg
        } else {
            self.estimate_active_stage_max_accel(atmo.pressure_ratio)
        };

        let pilot_cmd_body = if self.autopilot.enabled {
            let atmo_max = body.atmosphere.as_ref().map(|a| a.max_altitude_m).unwrap_or(0.0);
            let ap_cmd = self.autopilot.update(
                dt,
                &self.sas,
                self.vessel.pos,
                self.vessel.vel,
                v_surface,
                self.vessel.rot,
                self.vessel.ang_vel,
                alt,
                atmo_max,
                mu,
                r_body,
                &self.orbit,
                self.vessel.has_active_burning_engines(),
                self.vessel.active_engines_depleted(),
                self.vessel.next_stage.is_some(),
                next_stage_recovery_only,
                est_accel,
                self.aero_state.dynamic_pressure_pa,
            );
            if let Some(thr) = ap_cmd.desired_throttle {
                self.vessel.throttle = thr.clamp(0.0, 1.0);
            }
            if ap_cmd.request_stage {
                self.trigger_stage();
            }
            ap_cmd.torque_cmd_body
        } else {
            self.sas.update(
                self.vessel.rot,
                self.vessel.ang_vel,
                self.vessel.pos,
                self.vessel.vel,
                v_surface,
                alt,
                self.manual_attitude_input,
            )
        };

        // 2. Propulsion burn (Tsiolkovsky mass flow + pressure-interpolated thrust + TVG gimbal)
        let (thrust_world, gimbal_torque_body) =
            self.vessel
                .step_propulsion(&self.catalog, atmo.pressure_ratio, pilot_cmd_body, dt);

        // 3. Aerodynamic drag, lift, stability torque, and Sutton-Graves convective aeroheating
        let aero = compute_aero_forces(
            atmo,
            v_surface,
            self.vessel.rot,
            self.vessel.mass_props.com_body,
            self.vessel.mass_props.cop_body,
            self.vessel.mass_props.effective_drag_area,
            self.vessel.mass_props.effective_lift_coeff,
            self.vessel.mass_props.parachute_drag_area,
            self.vessel.mass_props.nose_radius_m,
            self.vessel.mass_props.fin_control_torque_scale,
            pilot_cmd_body,
        );

        let mut max_temp = 288.15_f64;
        if aero.heat_flux_w_m2 > 1.0 || self.aero_state.max_part_temp_k > 310.0 {
            for p in &mut self.vessel.parts {
                if let Some(def) = self.catalog.part(&p.part_id) {
                    let mut emiss = 0.72;
                    for m in &def.modules {
                        if let PartModule::HeatShield { emissivity, .. } = m {
                            emiss = *emissivity;
                        }
                    }
                    // Leading/nose parts get higher convective exposure
                    let exposure = if p.vessel_pos.y > self.vessel.mass_props.com_body.y {
                        1.0
                    } else {
                        0.45
                    };
                    let thermal_mass = (def.dry_mass_kg * 900.0).max(20_000.0);
                    p.temperature_k = step_part_temperature(
                        p.temperature_k,
                        atmo.temperature_k,
                        aero.heat_flux_w_m2 * exposure,
                        emiss,
                        thermal_mass,
                        def.cross_section_m2,
                        dt,
                    );
                    max_temp = max_temp.max(p.temperature_k);
                }
            }
        }

        self.aero_state.dynamic_pressure_pa = aero.dynamic_pressure_pa;
        self.aero_state.mach = aero.mach;
        self.aero_state.aoa_rad = aero.aoa_rad;
        self.aero_state.heat_flux_w_m2 = aero.heat_flux_w_m2;
        self.aero_state.max_part_temp_k = max_temp;
        if aero.dynamic_pressure_pa > self.aero_state.max_q_pa {
            self.aero_state.max_q_pa = aero.dynamic_pressure_pa;
        }

        // 4. Check launchpad hold vs liftoff
        let mass = self.vessel.mass_props.total_mass_kg.max(10.0);
        let grav_now = gravity_accel(self.vessel.pos, mu, r_body, j2);
        let up_now = self.vessel.pos / r_mag;

        if self.vessel.landed {
            let net_up_accel = (thrust_world / mass + grav_now).dot(up_now);
            let pad_surface_r = r_body
                + body
                    .launch_site
                    .as_ref()
                    .map(|s| s.altitude_m)
                    .unwrap_or(10.0)
                + (self.vessel.mass_props.com_body.y - self.vessel.mass_props.bottom_extent_m).max(0.5);

            if net_up_accel > 0.15 {
                // Liftoff!
                self.vessel.landed = false;
            } else {
                // Stay cleanly clamped to rotating launchpad surface
                let rot_step = DQuat::from_rotation_y(body.angular_velocity_rad_s() * dt);
                self.vessel.pos = (rot_step * self.vessel.pos).normalize() * pad_surface_r;
                self.vessel.vel = omega_vec.cross(self.vessel.pos);
                self.vessel.rot = (rot_step * self.vessel.rot).normalize();
                self.vessel.ang_vel = DVec3::ZERO;
                self.mission_time_s += dt;
                self.orbit = KeplerianElements::from_state(self.vessel.pos, self.vessel.vel, mu, r_body);
                return;
            }
        }

        // 5. RK4 Translational Integration (gravity + J2 + thrust + aero)
        let non_grav_accel = (thrust_world + aero.force_world) / mass;
        let (new_pos, new_vel) = rk4_translate(
            self.vessel.pos,
            self.vessel.vel,
            non_grav_accel,
            mu,
            r_body,
            j2,
            dt,
        );
        self.vessel.pos = new_pos;
        self.vessel.vel = new_vel;

        // 6. Rigid-body Attitude Integration (reaction wheels + TVG gimbal + aero torque)
        let rw_torque = pilot_cmd_body * self.vessel.mass_props.reaction_torque_nm;
        let total_torque_body = rw_torque + gimbal_torque_body + aero.torque_body;

        // Euler's rigid body equations in principal axes:
        // I * w_dot + w × (I * w) = tau
        let i_diag = self.vessel.mass_props.inertia_diag_body;
        let inv_i = self.vessel.mass_props.inv_inertia_diag_body;
        let w = self.vessel.ang_vel;
        let iw = i_diag * w;
        let gyro = w.cross(iw);
        let alpha_body = (total_torque_body - gyro) * inv_i;

        self.vessel.ang_vel = (w + alpha_body * dt).clamp(DVec3::splat(-4.5), DVec3::splat(4.5));
        let dq_axis = self.vessel.ang_vel * dt;
        let angle = dq_axis.length();
        if angle > 1e-12 {
            let dq = DQuat::from_axis_angle(dq_axis / angle, angle);
            self.vessel.rot = (self.vessel.rot * dq).normalize();
        }

        // 7. Surface collision / touchdown check
        let com_above_bottom =
            (self.vessel.mass_props.com_body.y - self.vessel.mass_props.bottom_extent_m).max(0.5);
        let min_r = r_body + com_above_bottom;
        let r_after = self.vessel.pos.length();
        if r_after <= min_r {
            let up_after = self.vessel.pos / r_after.max(1.0);
            self.vessel.pos = up_after * min_r;
            let v_surf_after = self.vessel.vel - omega_vec.cross(self.vessel.pos);
            if v_surf_after.dot(up_after) < 0.0 {
                self.vessel.vel = omega_vec.cross(self.vessel.pos);
                self.vessel.ang_vel = DVec3::ZERO;
                self.vessel.landed = true;
            }
        }

        // 8. Step detached stage debris independently
        self.step_debris(dt, &body, omega_vec);

        self.mission_time_s += dt;
        self.orbit = KeplerianElements::from_state(self.vessel.pos, self.vessel.vel, mu, r_body);
    }

    fn step_debris(&mut self, dt: f64, body: &BodyDef, omega_vec: DVec3) {
        let mu = body.mu_m3_s2;
        let r_body = body.radius_m;
        let j2 = body.j2;

        for d in &mut self.debris {
            d.age_s += dt;
            let r_mag = d.pos.length().max(1.0);
            let alt = r_mag - r_body;
            let atmo = sample_atmosphere(body.atmosphere.as_ref(), alt);
            let v_air = d.vel - omega_vec.cross(d.pos);
            let v_len = v_air.length();
            let drag_accel = if atmo.density_kg_m3 > 1e-12 && v_len > 1e-3 {
                let q = 0.5 * atmo.density_kg_m3 * v_len * v_len;
                -(v_air / v_len) * (q * d.drag_area / d.mass_kg.max(10.0))
            } else {
                DVec3::ZERO
            };
            let (np, nv) = rk4_translate(d.pos, d.vel, drag_accel, mu, r_body, j2, dt);
            d.pos = np;
            d.vel = nv;

            let ang = d.ang_vel.length() * dt;
            if ang > 1e-9 {
                d.rot = (d.rot * DQuat::from_axis_angle(d.ang_vel.normalize(), ang)).normalize();
            }
        }
        // Despawn debris that impacted the surface
        self.debris.retain(|d| d.pos.length() > r_body && d.age_s < 1800.0);
    }

    fn next_stage_is_recovery_only(&self) -> bool {
        let Some(ns) = self.vessel.next_stage else {
            return false;
        };
        let mut has_any = false;
        let mut has_propulsion_or_decoupler = false;
        for p in &self.vessel.parts {
            if p.stage_index == ns {
                if let Some(def) = self.catalog.part(&p.part_id) {
                    if def.is_engine() || def.is_decoupler() {
                        has_propulsion_or_decoupler = true;
                    }
                    if def.is_parachute() {
                        has_any = true;
                    }
                }
            }
        }
        has_any && !has_propulsion_or_decoupler
    }

    fn estimate_active_stage_max_accel(&self, pressure_ratio: f64) -> f64 {
        let mut f_sum = 0.0;
        for p in &self.vessel.parts {
            if p.engine_active && !p.engine_flameout {
                if let Some(def) = self.catalog.part(&p.part_id) {
                    if let Some((f_vac, f_sl, _, _, _, _, _)) = crate::craft::extract_engine_spec(def) {
                        let sym = p.symmetry_count.max(1) as f64;
                        f_sum += (f_vac - (f_vac - f_sl) * pressure_ratio.clamp(0.0, 1.0)) * sym;
                    }
                }
            }
        }
        f_sum / self.vessel.mass_props.total_mass_kg.max(10.0)
    }

    /// Estimate remaining vacuum Delta-V of all remaining fuel on the active vessel.
    pub fn remaining_vessel_dv_vac(&self) -> f64 {
        // Construct a live snapshot blueprint from remaining runtime parts with their live fill ratios
        let mut live_parts = Vec::with_capacity(self.vessel.parts.len());
        for p in &self.vessel.parts {
            let mut has_propellant_tank = false;
            let mut cap_sum = 0.0;
            let mut cur_sum = 0.0;
            for (rid, &c) in &p.capacities_m3 {
                let dens = self.catalog.resource(rid).map(|r| r.density_kg_per_m3).unwrap_or(0.0);
                if dens > 0.0 {
                    has_propellant_tank = true;
                    cap_sum += c * dens;
                    cur_sum += p.resources_m3.get(rid).copied().unwrap_or(0.0) * dens;
                }
            }
            let fill = if has_propellant_tank && cap_sum > 1e-6 {
                (cur_sum / cap_sum).clamp(0.0, 1.0)
            } else {
                0.0
            };
            live_parts.push(sim_data::PartInstance {
                uid: p.uid,
                part_id: p.part_id.clone(),
                parent_uid: p.parent_uid,
                attach_mode: p.attach_mode,
                local_offset: p.vessel_pos.to_array(),
                symmetry_count: p.symmetry_count,
                stage_index: p.stage_index,
                fuel_fill_ratio: fill,
            });
        }
        let bp = VesselBlueprint {
            name: self.vessel.name.clone(),
            description: String::new(),
            target_body_id: self.body_id.clone(),
            parts: live_parts,
        };
        let summary: VesselDeltaVSummary =
            analyze_staging(&bp, &self.catalog, self.body().surface_gravity_m_s2());
        summary.total_dv_vac_m_s
    }

    /// Snapshot rich flight telemetry for HUD, Navball, and automated assertions.
    pub fn telemetry(&self) -> FlightTelemetry {
        let body = self.body();
        let r = self.vessel.pos.length().max(1.0);
        let alt = r - body.radius_m;
        let up = self.vessel.pos / r;
        let east = DVec3::Y.cross(up).normalize_or(DVec3::NEG_Z);
        let north = up.cross(east).normalize_or(DVec3::Y);

        let omega = DVec3::new(0.0, body.angular_velocity_rad_s(), 0.0);
        let v_srf = self.vessel.vel - omega.cross(self.vessel.pos);
        let v_orb = self.vessel.vel;
        let vertical_speed = v_srf.dot(up);

        let nose = (self.vessel.rot * DVec3::Y).normalize();
        let right = (self.vessel.rot * DVec3::X).normalize();
        let (pitch_deg, heading_deg) = dir_to_pitch_heading_deg(nose, up, north, east);

        // Roll relative to local horizon
        let horiz_right = (right - up * right.dot(up)).normalize_or(east);
        let roll_deg = up.dot(right).asin().to_degrees();
        let _ = horiz_right;

        let pro_ref = if alt < 30_000.0 && v_srf.length() > 5.0 {
            v_srf.normalize()
        } else if v_orb.length() > 5.0 {
            v_orb.normalize()
        } else {
            up
        };
        let (prograde_pitch_deg, prograde_heading_deg) =
            dir_to_pitch_heading_deg(pro_ref, up, north, east);

        let g_local = body.mu_m3_s2 / (r * r);
        let twr = self.vessel.current_thrust_n / (self.vessel.mass_props.total_mass_kg * g_local).max(1.0);

        FlightTelemetry {
            mission_time_s: self.mission_time_s,
            altitude_m: alt,
            vertical_speed_m_s: vertical_speed,
            surface_speed_m_s: v_srf.length(),
            orbital_speed_m_s: v_orb.length(),
            heading_deg,
            pitch_deg,
            roll_deg,
            prograde_pitch_deg,
            prograde_heading_deg,
            thrust_n: self.vessel.current_thrust_n,
            isp_s: self.vessel.current_isp_s,
            twr_current: twr,
            wet_mass_kg: self.vessel.mass_props.total_mass_kg,
            propellant_mass_kg: self.vessel.mass_props.propellant_mass_kg,
            active_stage_fuel_frac: self.vessel.active_stage_fuel_fraction(&self.catalog),
            remaining_dv_vac_m_s: self.remaining_vessel_dv_vac(),
            atmo: self.last_atmo,
            aero: self.aero_state,
            orbit: self.orbit,
            warp_factor: self.effective_warp_factor(),
            warp_mode: self.effective_warp_mode(),
            sas_mode: self.sas.mode,
            autopilot_enabled: self.autopilot.enabled,
            autopilot_phase: self.autopilot.phase,
            landed: self.vessel.landed,
            debris_count: self.debris.len(),
        }
    }
}

#[inline]
fn dir_to_pitch_heading_deg(dir: DVec3, up: DVec3, north: DVec3, east: DVec3) -> (f64, f64) {
    let pitch = dir.dot(up).clamp(-1.0, 1.0).asin().to_degrees();
    let n = dir.dot(north);
    let e = dir.dot(east);
    let mut hdg = e.atan2(n).to_degrees();
    if hdg < 0.0 {
        hdg += 360.0;
    }
    (pitch, hdg)
}

/// Inverse-square gravity plus J2 oblateness perturbation (spin axis = +Y).
#[inline]
pub fn gravity_accel(pos: DVec3, mu: f64, r_eq: f64, j2: f64) -> DVec3 {
    let r2 = pos.length_squared().max(1.0);
    let r = r2.sqrt();
    let inv_r3 = 1.0 / (r2 * r);
    let mut acc = -mu * inv_r3 * pos;

    if j2.abs() > 1e-12 {
        let sin_lat_sq = (pos.y * pos.y) / r2;
        let factor = 1.5 * j2 * mu * (r_eq * r_eq) / (r2 * r2 * r);
        let xz_mult = 5.0 * sin_lat_sq - 1.0;
        let y_mult = 5.0 * sin_lat_sq - 3.0;
        acc.x += factor * pos.x * xz_mult;
        acc.y += factor * pos.y * y_mult;
        acc.z += factor * pos.z * xz_mult;
    }
    acc
}

/// 4th-order Runge-Kutta translational step in `f64` inertial coordinates.
#[inline]
pub fn rk4_translate(
    pos: DVec3,
    vel: DVec3,
    const_non_grav_accel: DVec3,
    mu: f64,
    r_eq: f64,
    j2: f64,
    dt: f64,
) -> (DVec3, DVec3) {
    let k1_v = gravity_accel(pos, mu, r_eq, j2) + const_non_grav_accel;
    let k1_r = vel;

    let k2_v = gravity_accel(pos + 0.5 * dt * k1_r, mu, r_eq, j2) + const_non_grav_accel;
    let k2_r = vel + 0.5 * dt * k1_v;

    let k3_v = gravity_accel(pos + 0.5 * dt * k2_r, mu, r_eq, j2) + const_non_grav_accel;
    let k3_r = vel + 0.5 * dt * k2_v;

    let k4_v = gravity_accel(pos + dt * k3_r, mu, r_eq, j2) + const_non_grav_accel;
    let k4_r = vel + dt * k3_v;

    let new_pos = pos + (dt / 6.0) * (k1_r + 2.0 * k2_r + 2.0 * k3_r + k4_r);
    let new_vel = vel + (dt / 6.0) * (k1_v + 2.0 * k2_v + 2.0 * k3_v + k4_v);
    (new_pos, new_vel)
}
