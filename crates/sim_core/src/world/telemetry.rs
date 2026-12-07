use super::{FlightTelemetry, SimWorld};
use crate::craft::extract_engine_spec;
use crate::G0;
use glam::DVec3;
use sim_data::{BodyDef, PartModule};

/// Retention window (mission seconds) for explosion records before pruning.
const EXPLOSION_RETENTION_S: f64 = 8.0;
/// Minimum mission-time interval between full remaining-Δv cache recomputations (seconds).
const DV_CACHE_INTERVAL_S: f64 = 0.15;

impl SimWorld {
    /// Recompute cached remaining vacuum Δv if the cache is uninitialized, older than 0.15 s,
    /// or if the vessel's part count / active stage changed.
    pub(super) fn refresh_remaining_dv_cache_if_stale(&self) -> f64 {
        let cached_t = self.cached_dv_mission_time_s.get();
        let stale = cached_t < 0.0
            || self.cached_dv_part_count.get() != self.vessel.parts.len()
            || self.cached_dv_next_stage.get() != self.vessel.next_stage
            || (self.mission_time_s - cached_t).abs() >= DV_CACHE_INTERVAL_S;
        if stale {
            let dv = self.remaining_vessel_dv_vac();
            self.cached_remaining_dv_vac_m_s.set(dv);
            self.cached_dv_mission_time_s.set(self.mission_time_s);
            self.cached_dv_part_count.set(self.vessel.parts.len());
            self.cached_dv_next_stage.set(self.vessel.next_stage);
            dv
        } else {
            self.cached_remaining_dv_vac_m_s.get()
        }
    }

    pub(super) fn update_mission_stats(&mut self, body: &BodyDef, alt_m: f64, speed_m_s: f64, gee: f64) {
        if alt_m > self.mission_stats.max_altitude_m {
            self.mission_stats.max_altitude_m = alt_m;
        }
        if speed_m_s > self.mission_stats.max_speed_m_s {
            self.mission_stats.max_speed_m_s = speed_m_s;
        }
        if gee > self.mission_stats.max_gee {
            self.mission_stats.max_gee = gee;
        }
        if self.aero_state.dynamic_pressure_pa > self.mission_stats.max_q_pa {
            self.mission_stats.max_q_pa = self.aero_state.dynamic_pressure_pa;
        }
        if self.aero_state.max_part_temp_k > self.mission_stats.max_temp_k {
            self.mission_stats.max_temp_k = self.aero_state.max_part_temp_k;
        }
        let atmo_max = body
            .atmosphere
            .as_ref()
            .map(|a| a.max_altitude_m)
            .unwrap_or(0.0);
        if alt_m > atmo_max {
            self.mission_stats.reached_space = true;
        }
        if self.orbit.periapsis_alt_m > atmo_max && self.orbit.eccentricity < 1.0 {
            self.mission_stats.achieved_orbit = true;
        }
    }

    pub(super) fn prune_explosions(&mut self) {
        let cutoff = self.mission_time_s - EXPLOSION_RETENTION_S;
        self.explosions.retain(|e| e.time_s >= cutoff);
    }

    /// Estimate remaining vacuum Delta-V of all remaining fuel on the active vessel directly from
    /// live `RuntimePart`s without cloning `VesselBlueprint`, `PartInstance`s, or `String`s.
    pub fn remaining_vessel_dv_vac(&self) -> f64 {
        let parts = &self.vessel.parts;
        let n = parts.len();
        if n == 0 {
            return 0.0;
        }

        let mut max_stage = 0u32;
        let mut attached = vec![true; n];
        let mut part_dry = vec![0.0_f64; n];
        let mut part_prop_rem = vec![0.0_f64; n];
        let mut part_fill = vec![0.0_f64; n];

        for (i, p) in parts.iter().enumerate() {
            if p.stage_index > max_stage {
                max_stage = p.stage_index;
            }
            let Some(def) = self.catalog.part(&p.part_id) else {
                continue;
            };
            let sym = p.symmetry_count.max(1) as f64;
            part_dry[i] = p.group_dry_mass_kg(def);

            let mut cap_sum = 0.0;
            let mut cur_sum = 0.0;
            for (rid, &c) in &p.capacities_m3 {
                let dens = self
                    .catalog
                    .resource(rid)
                    .map(|r| r.density_kg_per_m3)
                    .unwrap_or(0.0);
                if dens > 0.0 {
                    cap_sum += c * dens;
                    cur_sum += p.resources_m3.get(rid).copied().unwrap_or(0.0) * dens;
                }
            }
            let fill = if cap_sum > 1e-6 {
                (cur_sum / cap_sum).clamp(0.0, 1.0)
            } else {
                0.0
            };
            // Catalog capacities below are 1:1, so fold the procedural tank volume into the fill.
            part_fill[i] = fill * p.scale().volume();
            part_prop_rem[i] =
                self.catalog.part_propellant_mass_kg(def, fill) * p.scale().volume() * sym;
        }

        let mut total_dv_vac = 0.0;
        let mut stack: Vec<usize> = Vec::new();
        let mut required_props: Vec<&str> = Vec::new();

        for s in (0..=max_stage).rev() {
            // Fire decouplers assigned to stage `s` and drop their descendant subtrees.
            for (i, p) in parts.iter().enumerate() {
                if p.stage_index == s
                    && attached[i]
                    && self.catalog.part(&p.part_id).is_some_and(|d| d.is_decoupler())
                {
                    stack.clear();
                    stack.push(i);
                    while let Some(u_idx) = stack.pop() {
                        if !attached[u_idx] {
                            continue;
                        }
                        attached[u_idx] = false;
                        let u_uid = parts[u_idx].uid;
                        for (j, cand) in parts.iter().enumerate() {
                            if attached[j] && cand.parent_uid == Some(u_uid) {
                                stack.push(j);
                            }
                        }
                    }
                }
            }

            // Sum thrust & mass flow of engines assigned to stage `s` that remain attached.
            let mut thrust_vac = 0.0;
            let mut mdot_vac_sum = 0.0;
            required_props.clear();

            for (i, p) in parts.iter().enumerate() {
                if !attached[i] || p.stage_index != s {
                    continue;
                }
                if let Some(def) = self.catalog.part(&p.part_id) {
                    let sym = p.symmetry_count.max(1) as f64;
                    if let Some((f_vac, _f_sl, isp_vac, _isp_sl, _, _, mixture)) =
                        extract_engine_spec(def)
                    {
                        thrust_vac += f_vac * sym;
                        mdot_vac_sum += (f_vac * sym) / (isp_vac * G0);
                        for res_id in mixture.keys() {
                            let r = res_id.as_str();
                            if !required_props.contains(&r) {
                                required_props.push(r);
                            }
                        }
                    }
                }
            }

            let mut stage_prop_kg = 0.0;
            if thrust_vac > 0.0 && !required_props.is_empty() {
                for (i, p) in parts.iter().enumerate() {
                    if !attached[i] || p.stage_index != s {
                        continue;
                    }
                    if let Some(def) = self.catalog.part(&p.part_id) {
                        let sym = p.symmetry_count.max(1) as f64;
                        let fill = part_fill[i];
                        for m in &def.modules {
                            if let PartModule::Tank { capacities } = m {
                                for (res_id, &vol) in capacities {
                                    if required_props.contains(&res_id.as_str()) {
                                        if let Some(res) = self.catalog.resource(res_id) {
                                            stage_prop_kg +=
                                                vol * fill * sym * res.density_kg_per_m3;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }

            let mut wet_mass = 0.0;
            for i in 0..n {
                if attached[i] {
                    wet_mass += part_dry[i] + part_prop_rem[i];
                }
            }

            if thrust_vac > 0.0 && stage_prop_kg > 1e-3 && mdot_vac_sum > 1e-9 {
                let dry_mass = (wet_mass - stage_prop_kg).max(1.0);
                let isp_vac = thrust_vac / (mdot_vac_sum * G0);
                let ln_mr = (wet_mass / dry_mass).max(1.0).ln();
                total_dv_vac += isp_vac * G0 * ln_mr;

                for (i, p) in parts.iter().enumerate() {
                    if p.stage_index == s && attached[i] {
                        part_prop_rem[i] = 0.0;
                    }
                }
            }
        }

        total_dv_vac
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
        let twr =
            self.vessel.current_thrust_n / (self.vessel.mass_props.total_mass_kg * g_local).max(1.0);

        let (m_rem_dv, m_t_node, m_burn_s, m_pitch, m_hdg) = if let Some(node) = &self.maneuver_node {
            if node.body_id == self.body_id && node.total_dv_m_s() > 0.1 {
                let burn_dir = self
                    .maneuver_prediction
                    .as_ref()
                    .and_then(|p| p.burn_dir_inertial.try_normalize())
                    .unwrap_or_else(|| {
                        node.dv_vector_inertial(self.vessel.pos, self.vessel.vel)
                            .normalize_or(up)
                    });
                let (mp, mh) = dir_to_pitch_heading_deg(burn_dir, up, north, east);
                let max_accel = self.estimate_active_stage_max_accel(0.0).max(0.5);
                let max_f = max_accel * self.vessel.mass_props.total_mass_kg;
                let bt = node.estimate_burn_time_s(
                    self.vessel.mass_props.total_mass_kg,
                    max_f,
                    self.vessel.current_isp_s.max(320.0),
                );
                (
                    Some(node.total_dv_m_s()),
                    Some(node.burn_time_s - self.mission_time_s),
                    Some(bt),
                    Some(mp),
                    Some(mh),
                )
            } else {
                (None, None, None, None, None)
            }
        } else {
            (None, None, None, None, None)
        };

        let remaining_dv_vac_m_s = self.refresh_remaining_dv_cache_if_stale();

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
            remaining_dv_vac_m_s,
            atmo: self.last_atmo,
            aero: self.aero_state,
            orbit: self.orbit,
            warp_factor: self.effective_warp_factor(),
            warp_mode: self.effective_warp_mode(),
            sas_mode: self.sas.mode,
            autopilot_enabled: self.autopilot.enabled,
            autopilot_phase: self.autopilot.phase,
            landed: self.vessel.landed,
            splashed: self.vessel.splashed,
            landing_legs_deployed: self.vessel.landing_legs_deployed,
            has_landing_legs: self.vessel.has_landing_legs(),
            rcs_enabled: self.vessel.rcs_enabled,
            rcs_activity: self.last_rcs_activity,
            monoprop_kg: self.vessel.monoprop_remaining_kg(&self.catalog),
            aero_stress_ratio: self.last_aero_stress_ratio,
            debris_count: self.debris.len(),
            parachute_deploy_frac: self.vessel.max_parachute_deploy_frac(),
            ablator_remaining_kg: self.vessel.total_ablator_kg(),
            vessel_destroyed: self.vessel.destroyed,
            body_id: body.id.clone(),
            body_name: body.name.clone(),
            maneuver_remaining_dv_m_s: m_rem_dv,
            maneuver_time_to_node_s: m_t_node,
            maneuver_burn_time_s: m_burn_s,
            maneuver_pitch_deg: m_pitch,
            maneuver_heading_deg: m_hdg,
            power: self.power_state,
            rendezvous: self.rendezvous,
            tracked_vessel_count: self.universe.vessels.len(),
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
