use std::sync::Arc;
use super::contact::terrain_height_at;
use super::{FlightEventKind, SimWorld, WarpMode};
use crate::aero::compute_aero_forces_full;
use crate::atmosphere::sample_atmosphere;
use crate::autopilot::SasMode;
use crate::electrical::{step_asparagus_crossfeed, step_electrical_system};
use crate::maneuver::ManeuverNode;
use crate::nbody::{compute_suicide_burn, step_yoshida4_nbody};
use crate::orbit::KeplerianElements;
use glam::{DQuat, DVec3};
use sim_data::BodyDef;

impl SimWorld {
    /// Advance the world by one real-time frame `real_dt_s` respecting current time warp.
    pub fn step_frame(&mut self, real_dt_s: f64) {
        self.advance_quantum(real_dt_s, f64::INFINITY, |_| {});
    }

    /// The scheduler selects the craft which needs the full solver. A user
    /// selecting another craft does not itself execute or cancel a burn.
    fn armed_handover(&self) -> Option<(u64, u64)> {
        if self.maneuver_auto_execute { return None; }
        self.universe.vessels.iter()
            .filter(|v| v.id != self.universe.active_vessel_id && v.runtime.auto_burn && !v.vessel.destroyed)
            .filter_map(|v| v.runtime.node.as_ref().filter(|n| n.body_id == v.body_id)
                .map(|n| (n.burn_time_s, v.id, n.id)))
            .filter(|(t,_,_)| *t <= self.mission_time_s + 25.00001)
            .min_by(|a,b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)))
            .map(|(_,id,node)| (id,node))
    }

    /// Advance at most max_met seconds. Emit observations at each physical tick,
    /// including transient milestones between rendered frames.
    pub fn advance_quantum(&mut self, real_dt_s:f64, max_met:f64, mut observe:impl FnMut(&Self)) {
        if real_dt_s <= 0. || max_met <= 0. {return;}
        if let Some((id,node)) = self.armed_handover() {
            if self.switch_to_vessel(id).is_ok() {
                self.record_event(FlightEventKind::ManeuverHandover,
                    format!("Automatic burn #{node}: vessel #{id} needs the flight solver"));
            }
        }
        let clamped_dt = real_dt_s.clamp(0.0, 0.05);
        let mut warp_clamp_rem = None;
        if let Some(tgt) = self.warp_target_met_s {
            let rem = tgt - self.mission_time_s;
            if rem <= 0.5 || !self.can_on_rails_warp() {
                self.warp_target_met_s = None;
                self.warp_index = 0;
            } else {
                let ideal_idx = if rem > 600.0 {
                    6
                } else if rem > 120.0 {
                    5
                } else if rem > 25.0 {
                    4
                } else if rem > 5.0 {
                    3
                } else if rem > 1.0 {
                    2
                } else {
                    0
                };
                self.warp_index = ideal_idx.min(self.warp_levels.len().saturating_sub(1));
                warp_clamp_rem = Some(rem);
            }
        }
        let mode = self.effective_warp_mode();
        let warp = self.effective_warp_factor();
        let mut total_sim_dt = clamped_dt * warp;
        if max_met + 1e-8 < total_sim_dt {total_sim_dt = max_met;}
        if let Some(rem) = warp_clamp_rem {
            total_sim_dt = total_sim_dt.min(rem);
        }

        if mode == WarpMode::OnRails {
            self.step_on_rails(total_sim_dt);
            observe(self);
        } else {
            // Substep at fixed_dt for rock-solid RK4 + PID stability
            let substeps = ((total_sim_dt / self.fixed_dt).ceil() as usize).clamp(1, 32);
            let dt = total_sim_dt / (substeps as f64);
            for _ in 0..substeps {
                self.step_physics_tick(dt);
                observe(self);
            }
        }

        if let Some(tgt) = self.warp_target_met_s {
            if tgt - self.mission_time_s <= 0.5 {
                self.warp_target_met_s = None;
                self.warp_index = 0;
            }
        }

        // Refresh sampled orbital trajectory line & Patched Conics prediction cleanly
        self.orbit_sample_accum_s += clamped_dt;
        self.encounter_check_accum_s += clamped_dt;
        if self.orbit_points.is_empty() || self.orbit_sample_accum_s >= 0.05 {
            self.orbit_sample_accum_s = 0.0;
            self.orbit_points = self.orbit.sample_trajectory(192);
        }
        if self.encounter_check_accum_s >= 0.20 {
            self.encounter_check_accum_s = 0.0;
            self.refresh_maneuver_prediction();
            if self.universe.target_vessel_id.is_some() {
                self.refresh_rendezvous();
            }
        }
        self.refresh_remaining_dv_cache_if_stale();
    }

    fn charge_on_rails(&mut self,dt:f64){
        let sun=self.sun_direction_world();
        let r=self.body().radius_m;
        self.power_state=step_electrical_system(&mut self.vessel,&self.catalog,sun,r,false,0.0,self.solar_deployed,dt);
        self.step_environment_heat(self.last_atmo,dt);
    }

    /// Analytical Keplerian on-rails warp (exact two-body propagation, zero numerical drift!).
    /// Automatically clamps step & drops warp to 1× right before an SOI crossing or maneuver burn!
    pub fn step_on_rails(&mut self, mut dt: f64) {
        // The analytic propagator skips step_thermal_and_overheat. Do not retain
        // the final atmospheric frame's visibility or ablation during warp.
        for part in &mut self.vessel.parts {
            part.flow_exposure = [0.0; 8];
            part.flow_ablation = [0.;8];
            part.windward_exposure = 0.0;
            part.ablation_rate_kg_s = 0.0;
        }
        let catalog = Arc::clone(&self.catalog);
        let body = catalog
            .body(&self.body_id)
            .or_else(|| catalog.home_body())
            .expect("catalog validated to contain at least one body");

        let until_event=self.universe.vessels.iter()
            .filter(|v|v.id!=self.universe.active_vessel_id)
            .filter_map(|v|v.runtime.node.as_ref())
            .map(|n|n.burn_time_s-self.mission_time_s-25.)
            .filter(|&left|left>0. && left<=dt).min_by(f64::total_cmp);
        if let Some(left)=until_event {dt=left;self.reset_warp();}
        if self.vessel.landed {
            self.charge_on_rails(dt);
            // Exact landed on-rails planetary rotation: fast-forward day/night & launch windows cleanly.
            let omega_rad_s = body.angular_velocity_rad_s();
            let omega_vec = DVec3::new(0.0, omega_rad_s, 0.0);
            let rot_step = DQuat::from_rotation_y(omega_rad_s * dt);
            self.vessel.pos = rot_step * self.vessel.pos;
            self.vessel.rot = (rot_step * self.vessel.rot).normalize();
            self.vessel.vel = omega_vec.cross(self.vessel.pos);
            self.vessel.ang_vel = DVec3::ZERO;
            self.mission_time_s += dt;
            self.step_fleet(dt);
            self.sync_active_kinematics_to_universe();
            let alt = self.vessel.pos.length() - body.radius_m;
            self.last_atmo = sample_atmosphere(body.atmosphere.as_ref(), alt);
            self.orbit = KeplerianElements::from_state(
                self.vessel.pos,
                self.vessel.vel,
                body.mu_m3_s2,
                body.radius_m,
            );
            self.prune_explosions();
            return;
        }

        // Guard 1: Auto-drop warp smoothly 25s before a planned maneuver node burn
        if let Some(node) = &self.maneuver_node {
            let t_to_node = node.burn_time_s - self.mission_time_s;
            let lead_s = 25.0;
            if t_to_node > lead_s && dt > (t_to_node - lead_s) {
                dt = (t_to_node - lead_s).max(0.0);
                self.warp_index = 0;
            }
        }

        // Guard 2: Auto-drop warp right before predicted child SOI entry so high warp NEVER overshoots Selene!
        if let Some(enc) = &self.current_encounter {
            let t_to_soi = enc.enter_time_s - self.mission_time_s;
            if t_to_soi > 2.0 && dt > t_to_soi {
                dt = dt.min(t_to_soi + 1.0);
                self.warp_index = 0;
            }
        }

        let (new_pos, new_vel) =
            KeplerianElements::propagate_two_body(self.vessel.pos, self.vessel.vel, body.mu_m3_s2, dt);
        self.vessel.pos = new_pos;
        self.vessel.vel = new_vel;
        self.vessel.ang_vel = DVec3::ZERO;

        self.charge_on_rails(dt);
        // Also propagate any debris on rails
        for d in &mut self.debris {
            let (dp, dv) = KeplerianElements::propagate_two_body(d.pos, d.vel, body.mu_m3_s2, dt);
            d.pos = dp;
            d.vel = dv;
            d.age_s += dt;
        }

        self.mission_time_s += dt;
        // Propagate all background persistent vessels cleanly on rails / in atmo
        self.step_fleet(dt);
        self.sync_active_kinematics_to_universe();
        let alt = self.vessel.pos.length() - body.radius_m;
        self.last_atmo = sample_atmosphere(body.atmosphere.as_ref(), alt);
        self.orbit =
            KeplerianElements::from_state(self.vessel.pos, self.vessel.vel, body.mu_m3_s2, body.radius_m);
        self.update_mission_stats(body, alt, self.vessel.vel.length(), 0.0);
        self.prune_explosions();

        // Apply Patched Conics SOI entry/exit cleanly if crossed during warp
        if self.check_and_apply_soi_transition() {
            return;
        }

        // Drop back to 1x physics if entering atmosphere!
        let atmo_max = body.atmosphere.as_ref().map(|a| a.max_altitude_m).unwrap_or(0.0);
        if alt <= atmo_max + 2000.0 && self.warp_index > 2 {
            self.warp_index = 0;
        }
    }

    /// Execute a single fixed-dt physics tick (RK4 translational + attitude + propulsion + aero + heating).
    pub fn step_physics_tick(&mut self, dt: f64) {
        let catalog = Arc::clone(&self.catalog);
        let body = catalog
            .body(&self.body_id)
            .or_else(|| catalog.home_body())
            .expect("catalog validated to contain at least one body");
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

        // 1. Autopilot, Maneuver Node Auto-Executor, or SAS attitude/throttle computation
        let next_stage_recovery_only = self.next_stage_is_recovery_only();
        let est_accel = if self.vessel.current_thrust_n > 1.0 {
            self.vessel.current_thrust_n / self.vessel.mass_props.total_mass_kg
        } else {
            self.estimate_active_stage_max_accel(atmo.pressure_ratio)
        };

        // Compute current maneuver burn direction if a maneuver node is active
        let maneuver_dir_world = self.maneuver_node.as_ref().and_then(|node| {
            if node.body_id != self.body_id || node.total_dv_m_s() < 0.05 {
                return None;
            }
            if let Some(pred) = &self.maneuver_prediction {
                pred.burn_dir_inertial.try_normalize()
            } else {
                node.dv_vector_inertial(self.vessel.pos, self.vessel.vel)
                    .try_normalize()
            }
        });

        let pilot_cmd_body = if self.suicide_burn_enabled && !self.vessel.landed {
            let body_rot_inv = DQuat::from_rotation_y(-self.planet_rotation_rad());
            let up_now_sb = self.vessel.pos / r_mag;
            let dir_bf = (body_rot_inv * up_now_sb).normalize_or(DVec3::X);
            let ground_h = terrain_height_at(body, dir_bf, self.launchpad_up_body_fixed);
            let com_bot =
                (self.vessel.mass_props.com_body.y - self.vessel.mass_props.bottom_extent_m)
                    .max(0.5);
            let agl = (alt - ground_h - com_bot).max(0.0);
            let v_vert = v_surface.dot(up_now_sb);
            let local_g = mu / (r_mag * r_mag);
            let max_accel = self
                .estimate_active_stage_max_accel(atmo.pressure_ratio)
                .max(local_g + 1.0);
            let sb = compute_suicide_burn(agl, v_vert, v_surface.length(), max_accel, local_g);
            if sb.should_ignite {
                if !self.vessel.has_active_burning_engines() && self.vessel.next_stage.is_some() {
                    self.trigger_stage();
                }
                self.vessel.throttle = sb.target_throttle;
            } else {
                self.vessel.throttle = 0.0;
            }
            let target_dir = if v_surface.length() > 6.0 && v_vert < -2.0 {
                (-v_surface).normalize_or(up_now_sb)
            } else {
                up_now_sb
            };
            self.sas.track_direction(self.vessel.rot, self.vessel.ang_vel, target_dir)
        } else if let Some((burn_time_s, prograde_dv_m_s, normal_dv_m_s, radial_dv_m_s)) =
            if self.maneuver_auto_execute {
                self.maneuver_node.as_ref().map(|n| {
                    (
                        n.burn_time_s,
                        n.dv_prograde_m_s,
                        n.dv_normal_m_s,
                        n.dv_radial_m_s,
                    )
                })
            } else {
                None
            }
        {
            let rem_dv = (prograde_dv_m_s * prograde_dv_m_s
                + normal_dv_m_s * normal_dv_m_s
                + radial_dv_m_s * radial_dv_m_s)
                .sqrt();
            if rem_dv <= 0.6 {
                self.vessel.throttle = 0.0;
                self.maneuver_auto_execute = false;
                self.advance_burn();
                self.record_event(FlightEventKind::ManeuverComplete, "Maneuver burn complete!");
                DVec3::ZERO
            } else {
                let max_accel = est_accel.max(0.5);
                let vessel_mass_kg = self.vessel.mass_props.total_mass_kg;
                let max_thrust_n = max_accel * vessel_mass_kg;
                let isp_s = self.vessel.current_isp_s.max(320.0);
                let est_burn_s = if rem_dv > 0.0 && vessel_mass_kg > 0.0 && max_thrust_n > 0.0 {
                    let ve = isp_s * crate::G0;
                    let mdot = max_thrust_n / ve;
                    if mdot > 0.0 {
                        (vessel_mass_kg / mdot) * (1.0 - (-rem_dv / ve).exp())
                    } else {
                        0.0
                    }
                } else {
                    0.0
                };
                let t_to_start = (burn_time_s - 0.5 * est_burn_s) - self.mission_time_s;
                let burn_dir = if t_to_start <= 2.0 {
                    let (p_hat, n_hat, r_hat) =
                        ManeuverNode::compute_burn_frame(self.vessel.pos, self.vessel.vel);
                    (p_hat * prograde_dv_m_s + n_hat * normal_dv_m_s + r_hat * radial_dv_m_s)
                        .normalize_or(DVec3::Y)
                } else {
                    maneuver_dir_world.unwrap_or_else(|| {
                        let (p_hat, n_hat, r_hat) =
                            ManeuverNode::compute_burn_frame(self.vessel.pos, self.vessel.vel);
                        (p_hat * prograde_dv_m_s + n_hat * normal_dv_m_s + r_hat * radial_dv_m_s)
                            .normalize_or(DVec3::Y)
                    })
                };
                let nose_w = (self.vessel.rot * DVec3::Y).normalize();
                let align_cos = nose_w.dot(burn_dir).clamp(-1.0, 1.0);

                if t_to_start <= 0.0 {
                    if (!self.vessel.has_active_burning_engines()
                        || self.vessel.active_engines_depleted())
                        && self.vessel.next_stage.is_some()
                        && !next_stage_recovery_only
                    {
                        self.trigger_stage();
                    }
                    if align_cos > 0.96 {
                        self.vessel.throttle = (rem_dv / 18.0).clamp(0.06, 1.0);
                    } else {
                        self.vessel.throttle = 0.0;
                    }
                } else {
                    self.vessel.throttle = 0.0;
                }
                self.sas.track_direction(self.vessel.rot, self.vessel.ang_vel, burn_dir)
            }
        } else if self.autopilot.enabled {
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
            self.sas.update_with_maneuver(
                self.vessel.rot,
                self.vessel.ang_vel,
                self.vessel.pos,
                self.vessel.vel,
                v_surface,
                alt,
                self.manual_attitude_input,
                maneuver_dir_world,
            )
        };

        // 2. Propulsion burn (with optional radial-to-core Asparagus fuel crossfeed!)
        if self.crossfeed_enabled && self.vessel.throttle > 0.01 {
            step_asparagus_crossfeed(&mut self.vessel, &self.catalog);
        }
        let (thrust_world, gimbal_torque_body) =
            self.vessel
                .step_propulsion(&self.catalog, atmo.pressure_ratio, pilot_cmd_body, dt);

        // 2-elec. Electrical system (solar arrays in sunlight vs Earth umbral eclipse + reaction wheel drain)
        let sun_world = self.sun_direction_world();
        let sas_active =
            self.sas.mode != SasMode::Off || self.autopilot.enabled || self.maneuver_auto_execute;
        self.power_state = step_electrical_system(
            &mut self.vessel,
            &self.catalog,
            sun_world,
            r_body,
            sas_active,
            pilot_cmd_body.length().clamp(0.0, 1.0),
            self.solar_deployed,
            dt,
        );

        // 2a. 6DOF RCS Linear Translation (H/N/I/J/K/L) on MonoPropellant
        let (rcs_force_world, rcs_act) =
            self.vessel
                .step_rcs_translation(self.manual_rcs_translation, dt, &self.catalog);
        self.last_rcs_activity = rcs_act;

        // Track remaining Δv on active maneuver node during burn!
        let net_prop_force = thrust_world + rcs_force_world;
        let mut completed_auto_maneuver = false;
        if net_prop_force.length_squared() > 1.0 {
            if let Some(node) = &mut self.maneuver_node {
                if node.body_id == self.body_id {
                    let dv_applied_w =
                        (net_prop_force / self.vessel.mass_props.total_mass_kg.max(10.0)) * dt;
                    let (p_hat, n_hat, r_hat) =
                        ManeuverNode::compute_burn_frame(self.vessel.pos, self.vessel.vel);
                    let cur_vec = p_hat * node.dv_prograde_m_s
                        + n_hat * node.dv_normal_m_s
                        + r_hat * node.dv_radial_m_s;
                    let rem_vec = cur_vec - dv_applied_w;
                    let t_diff = (self.mission_time_s - node.burn_time_s).abs();
                    if self.maneuver_auto_execute || t_diff < 120.0 {
                        if rem_vec.dot(cur_vec) <= 0.0 {
                            node.dv_prograde_m_s = 0.0;
                            node.dv_normal_m_s = 0.0;
                            node.dv_radial_m_s = 0.0;
                            if self.maneuver_auto_execute {
                                completed_auto_maneuver = true;
                            }
                        } else {
                            node.dv_prograde_m_s = rem_vec.dot(p_hat);
                            node.dv_normal_m_s = rem_vec.dot(n_hat);
                            node.dv_radial_m_s = rem_vec.dot(r_hat);
                            if self.maneuver_auto_execute && rem_vec.length() <= 0.6 {
                                completed_auto_maneuver = true;
                            }
                        }
                    }
                }
            }
        }
        if completed_auto_maneuver {
            self.vessel.throttle = 0.0;
            self.maneuver_auto_execute = false;
            self.advance_burn();
            self.record_event(FlightEventKind::ManeuverComplete, "Maneuver burn complete!");
        }

        // 2b. Smooth parachute canopy inflation (drogue -> full canopy over ~2.5 s)
        let up_now = self.vessel.pos / r_mag;
        let vertical_speed_now = v_surface.dot(up_now);
        let v_air=v_surface-self.wind_velocity(atmo);
        let mach_est = if atmo.speed_of_sound_m_s > 1.0 {
            v_air.length() / atmo.speed_of_sound_m_s
        } else {
            0.0
        };
        if self.vessel.step_parachutes(
            &self.catalog,
            atmo.pressure_pa,
            mach_est,
            vertical_speed_now,
            dt,
        ) {
            self.vessel.recompute_mass_properties(&self.catalog);
        }

        // 3. Aerodynamic drag, lift, stability torque, parachute pendulum torque, and Sutton-Graves heating
        let mut aero = compute_aero_forces_full(
            atmo,
            v_air,
            self.vessel.rot,
            self.vessel.mass_props.com_body,
            self.vessel.mass_props.cop_body,
            self.vessel.mass_props.effective_drag_area,
            self.vessel.mass_props.wave_drag_factor,
            if self.physics.advanced_aero {0.0} else {self.vessel.mass_props.effective_lift_coeff},
            self.vessel.mass_props.parachute_drag_area,
            self.vessel.mass_props.parachute_anchor_body,
            self.vessel.mass_props.nose_radius_m,
            if self.physics.advanced_aero {0.0} else {self.vessel.mass_props.fin_control_torque_scale},
            pilot_cmd_body,
        );

        // 3b. Heat-shield ablation, thermal integration, and overheat destruction
        self.step_environment_heat(atmo,dt);
        let max_temp = self.step_thermal_and_overheat(atmo, v_air, &aero, dt);

        // Use the exposure of each copy from this tick, including after staging.
        self.apply_wing_forces(atmo, v_air, pilot_cmd_body, &mut aero);

        // 3c. Analytical aerodynamic structural breakup (Max-Q * sin(AoA) * slenderness)
        self.step_aerodynamic_breakup(&aero, dt);

        self.aero_state.dynamic_pressure_pa = aero.dynamic_pressure_pa;
        self.aero_state.mach = aero.mach;
        self.aero_state.aoa_rad = aero.aoa_rad;
        self.aero_state.heat_flux_w_m2 = aero.heat_flux_w_m2;
        self.aero_state.max_part_temp_k = max_temp;
        if aero.dynamic_pressure_pa > self.aero_state.max_q_pa {
            self.aero_state.max_q_pa = aero.dynamic_pressure_pa;
        }

        // If vessel is already completely destroyed, keep coasting safely without panicking
        if self.vessel.destroyed {
            let (new_pos, new_vel) = rk4_translate(
                self.vessel.pos,
                self.vessel.vel,
                DVec3::ZERO,
                mu,
                r_body,
                j2,
                dt,
            );
            let min_r = r_body + 1.0;
            if new_pos.length() <= min_r {
                let up_clamped = new_pos.normalize_or(up_now);
                self.vessel.pos = up_clamped * min_r;
                self.vessel.vel = omega_vec.cross(self.vessel.pos);
                self.vessel.landed = true;
            } else {
                self.vessel.pos = new_pos;
                self.vessel.vel = new_vel;
            }
            self.step_debris(dt, body, omega_vec);
            self.mission_time_s += dt;
            self.step_fleet(dt);
            self.orbit = KeplerianElements::from_state(self.vessel.pos, self.vessel.vel, mu, r_body);
            let alt_now = self.vessel.pos.length() - r_body;
            let spd_now = (self.vessel.vel - omega_vec.cross(self.vessel.pos)).length();
            self.update_mission_stats(body, alt_now, spd_now, 0.0);
            self.prune_explosions();
            return;
        }

        // 4. Check launchpad / ground hold vs liftoff
        let mass = self.vessel.mass_props.total_mass_kg.max(10.0);
        let grav_now = gravity_accel(self.vessel.pos, mu, r_body, j2);

        if self.vessel.landed {
            let net_up_accel = (thrust_world / mass + grav_now).dot(up_now);
            let body_rot_inv = DQuat::from_rotation_y(-self.planet_rotation_rad());
            let dir_body_fixed = (body_rot_inv * up_now).normalize();
            let ground_h = terrain_height_at(body, dir_body_fixed, self.launchpad_up_body_fixed);
            let pad_surface_r = r_body
                + ground_h
                + (self.vessel.mass_props.com_body.y - self.vessel.mass_props.bottom_extent_m)
                    .max(0.5);

            if net_up_accel > 0.15 {
                // Liftoff!
                self.vessel.landed = false;
                self.vessel.splashed = false;
                self.record_event(FlightEventKind::Liftoff, format!("{} liftoff!", self.vessel.name));
            } else {
                if self.step_landed_surface(body, omega_vec, dt) {
                    self.mission_time_s += dt;
                    self.orbit = KeplerianElements::from_state(self.vessel.pos, self.vessel.vel, mu, r_body);
                    self.update_mission_stats(body, ground_h, (self.vessel.vel - omega_vec.cross(self.vessel.pos)).length(), 1.0);
                    self.prune_explosions();
                    self.step_fleet(dt);
                    self.step_debris(dt,body,omega_vec);
                    return;
                }
                // Stay cleanly clamped to rotating planetary surface
                let rot_step = DQuat::from_rotation_y(body.angular_velocity_rad_s() * dt);
                self.vessel.pos = (rot_step * self.vessel.pos).normalize() * pad_surface_r;
                self.vessel.vel = omega_vec.cross(self.vessel.pos);
                self.vessel.rot = (rot_step * self.vessel.rot).normalize();
                self.vessel.ang_vel = DVec3::ZERO;
                self.mission_time_s += dt;
                self.orbit =
                    KeplerianElements::from_state(self.vessel.pos, self.vessel.vel, mu, r_body);
                self.step_fleet(dt);
                self.step_debris(dt,body,omega_vec);
                self.update_mission_stats(body, ground_h, 0.0, 1.0);
                self.prune_explosions();
                return;
            }
        }

        // 5. Translational Integration: RK4 (default 2-body + J2) OR Symplectic Yoshida-4 N-Body!
        let non_grav_accel = (thrust_world + rcs_force_world + aero.force_world) / mass;
        let (new_pos, new_vel) = if self.use_nbody_integrator {
            step_yoshida4_nbody(
                self.vessel.pos,
                self.vessel.vel,
                non_grav_accel,
                self.mission_time_s,
                dt,
                body,
                &self.catalog,
            )
        } else {
            rk4_translate(
                self.vessel.pos,
                self.vessel.vel,
                non_grav_accel,
                mu,
                r_body,
                j2,
                dt,
            )
        };
        self.vessel.pos = new_pos;
        self.vessel.vel = new_vel;

        // 6. Rigid-body Attitude Integration (reaction wheels disabled if battery dead! + RCS + TVG gimbal + aero + chute)
        let rcs_att_nm = self.vessel.rcs_attitude_torque_nm(&self.catalog);
        let rw_eff = if self.power_state.powered {
            self.vessel.mass_props.reaction_torque_nm
        } else {
            0.0
        };
        let rw_torque = pilot_cmd_body * (rw_eff + rcs_att_nm);
        let chute_damp_torque = if self.vessel.mass_props.parachute_drag_area > 1.0 {
            // Aerodynamic canopy shroud damping prevents perpetual pendulum swinging under the chute
            -self.vessel.ang_vel * (self.vessel.mass_props.inertia_diag_body * 3.5)
        } else {
            DVec3::ZERO
        };
        let total_torque_body = rw_torque + gimbal_torque_body + aero.torque_body + chute_damp_torque;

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

        // 7. Realistic surface terrain contact, landing-leg spring-damper settling, and impact destruction
        self.resolve_surface_contact(body, omega_vec, dt);

        // 8. Step detached stage debris independently
        self.step_debris(dt, body, omega_vec);

        self.mission_time_s += dt;
        if self.universe.vessels.len() > 1 {
            self.step_fleet(dt);
        }
        self.orbit = KeplerianElements::from_state(self.vessel.pos, self.vessel.vel, mu, r_body);
        let alt_end = self.vessel.pos.length() - r_body;
        let v_srf_end = (self.vessel.vel - omega_vec.cross(self.vessel.pos)).length();
        let speed_for_stats = v_srf_end.max(self.vessel.vel.length());
        let felt_gee = non_grav_accel.length() / crate::G0;
        self.update_mission_stats(body, alt_end, speed_for_stats, felt_gee);
        self.prune_explosions();

        // 9. Check Patched Conics SOI entry/exit (e.g., Terran <-> Selene)
        self.check_and_apply_soi_transition();
    }

    pub(super) fn step_debris(&mut self, dt: f64, body: &BodyDef, omega_vec: DVec3) {
        let mu = body.mu_m3_s2;
        let r_body = body.radius_m;
        let j2 = body.j2;

        let inv_planet = DQuat::from_rotation_y(
            -body.angular_velocity_rad_s() * (self.mission_time_s + dt),
        );
        let pad_up = self.launchpad_up_body_fixed;
        let mut destroyed_positions = Vec::new();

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

            // Light ground / ocean contact for debris (bounce, damping, buoyancy, destruction)
            let nr = d.pos.length().max(1.0);
            let up = d.pos / nr;
            let dir_bf = inv_planet * up;
            let sample = crate::terrain::terrain_sample_at(body, dir_bf, pad_up);
            let is_water = body.atmosphere.is_some() && sample.ocean_depth_m > 0.0;
            let surf_h = if is_water {
                let (wh, _) = crate::terrain::wave_height_and_normal(
                    body,
                    inv_planet * d.pos,
                    self.mission_time_s + dt,
                );
                sample.height_m + wh
            } else {
                sample.height_m
            };
            let min_r = r_body + surf_h + 0.5;
            if nr <= min_r {
                let v_rel = d.vel - omega_vec.cross(d.pos);
                let vn = v_rel.dot(up);
                let vt = v_rel - up * vn;
                let impact_speed = (-vn).max(0.0);
                if impact_speed > 28.0 {
                    destroyed_positions.push(d.pos);
                    d.age_s = 9999.0;
                    continue;
                }
                d.pos = up * min_r;
                if is_water {
                    let buoy = 1.15 * (mu / (nr * nr)).max(0.1) * dt;
                    let vn_new = (vn + buoy).max(0.0) * (-2.5 * dt).exp();
                    let vt_new = vt * (-1.8 * dt).exp();
                    d.vel = omega_vec.cross(d.pos) + up * vn_new + vt_new;
                    d.ang_vel *= (-2.0 * dt).exp();
                } else {
                    let vn_new = if impact_speed > 1.2 { impact_speed * 0.25 } else { 0.0 };
                    let vt_new = vt * 0.65;
                    d.vel = omega_vec.cross(d.pos) + up * vn_new + vt_new;
                    d.ang_vel *= 0.6;
                }
            }
        }
        for pos in destroyed_positions {
            self.record_explosion(pos, 2.2);
        }
        // Despawn expired or destroyed debris
        self.debris.retain(|d| d.age_s < 1800.0);
    }

    pub(super) fn next_stage_is_recovery_only(&self) -> bool {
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

    pub(super) fn estimate_active_stage_max_accel(&self, pressure_ratio: f64) -> f64 {
        let mut f_sum = 0.0;
        for p in &self.vessel.parts {
            if p.engine_active && !p.engine_flameout {
                if let Some(def) = self.catalog.part(&p.part_id) {
                    if let Some((f_vac, f_sl, _, _, _, _, _)) = crate::craft::extract_engine_spec(def)
                    {
                        let sym = p.symmetry_count.max(1) as f64;
                        f_sum += (f_vac - (f_vac - f_sl) * pressure_ratio.clamp(0.0, 1.0)) * sym;
                    }
                }
            }
        }
        f_sum / self.vessel.mass_props.total_mass_kg.max(10.0)
    }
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
