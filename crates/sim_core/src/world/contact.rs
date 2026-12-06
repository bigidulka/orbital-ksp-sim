use super::{FlightEventKind, SimWorld};
use glam::{DQuat, DVec3};
use sim_data::{BodyDef, PartModule};

impl SimWorld {
    /// Resolve surface terrain contact, landing-leg spring-damper settling, ocean splashdown,
    /// and impact destruction after translational and rotational integration.
    pub(super) fn resolve_surface_contact(&mut self, body: &BodyDef, omega_vec: DVec3, dt: f64) {
        let mu = body.mu_m3_s2;
        let r_body = body.radius_m;

        let com_above_bottom =
            (self.vessel.mass_props.com_body.y - self.vessel.mass_props.bottom_extent_m).max(0.5);
        let r_after = self.vessel.pos.length().max(1.0);
        let up_after = self.vessel.pos / r_after;
        let body_rot_after =
            DQuat::from_rotation_y(-(body.angular_velocity_rad_s() * (self.mission_time_s + dt)));
        let dir_body_fixed = (body_rot_after * up_after).normalize();
        let ground_height = terrain_height_at(body, dir_body_fixed, self.launchpad_up_body_fixed);
        let min_r = r_body + ground_height + com_above_bottom;

        if r_after > min_r {
            return;
        }

        let penetration = (min_r - r_after).max(0.0);
        let v_ground = omega_vec.cross(self.vessel.pos);
        let v_surf_after = self.vessel.vel - v_ground;
        let v_vert = v_surf_after.dot(up_after);
        let impact_speed = (-v_vert).max(0.0);

        let has_active_legs = self.vessel.has_active_landing_legs();
        let has_chute = self.vessel.max_parachute_deploy_frac() > 0.25;
        let is_water = ground_height <= 0.05 && body.atmosphere.is_some();

        let base_safe_v = if has_active_legs {
            14.5
        } else if has_chute {
            14.0
        } else {
            9.0
        };
        let safe_v_limit = if is_water {
            base_safe_v + 3.0
        } else {
            base_safe_v
        };

        if impact_speed > safe_v_limit {
            // Hard impact (ground or water): destroy bottom-most impacting part (or whole vessel if root pod > 22 m/s)
            let bottom_part = self
                .vessel
                .parts
                .iter()
                .min_by(|a, b| {
                    a.vessel_pos
                        .y
                        .partial_cmp(&b.vessel_pos.y)
                        .unwrap_or(std::cmp::Ordering::Equal)
                })
                .map(|p| (p.uid, p.parent_uid.is_none(), p.part_id.clone()));

            let catalog = self.catalog.clone();
            if let Some((uid, is_root, part_id)) = bottom_part {
                let exp_pos = self.vessel.part_world_pos(uid);
                let exp_radius = catalog
                    .part(&part_id)
                    .map(|d| (d.dimensions.max_radius().max(d.dimensions.height * 0.5) * 2.4) as f32)
                    .unwrap_or(2.5);
                let part_name = catalog
                    .part(&part_id)
                    .map(|d| d.name.clone())
                    .unwrap_or(part_id);
                let surface_label = if is_water { "water" } else { "surface" };
                if is_root && impact_speed > 22.0 {
                    let removed = self.vessel.destroy_part(uid, &catalog);
                    self.mission_stats.parts_lost = self
                        .mission_stats
                        .parts_lost
                        .saturating_add(removed.len() as u32);
                    self.vessel.destroyed = true;
                    self.vessel.pos = up_after * (r_body + ground_height + 0.5);
                    self.vessel.vel = omega_vec.cross(self.vessel.pos);
                    self.vessel.ang_vel = DVec3::ZERO;
                    self.vessel.landed = true;
                    self.record_explosion(exp_pos, exp_radius.max(5.5));
                    self.record_event(
                        FlightEventKind::Impact,
                        format!(
                            "Catastrophic {surface_label} impact at {impact_speed:.1} m/s: {part_name} destroyed"
                        ),
                    );
                    self.record_event(
                        FlightEventKind::VesselDestroyed,
                        format!("{} destroyed on {surface_label} impact", self.vessel.name),
                    );
                } else {
                    let removed = self.vessel.destroy_part(uid, &catalog);
                    if !removed.is_empty() {
                        self.mission_stats.parts_lost = self
                            .mission_stats
                            .parts_lost
                            .saturating_add(removed.len() as u32);
                        self.record_explosion(exp_pos, exp_radius);
                    }
                    self.record_event(
                        FlightEventKind::Impact,
                        format!(
                            "Hard {surface_label} impact at {impact_speed:.1} m/s (limit {safe_v_limit:.1} m/s)"
                        ),
                    );
                    if !removed.is_empty() {
                        self.record_event(
                            FlightEventKind::PartDestroyed,
                            format!("Impact destroyed: {}", removed.join(", ")),
                        );
                    }
                    // Energy-dissipating inelastic crush bounce + friction on remaining structure
                    let new_com_above = (self.vessel.mass_props.com_body.y
                        - self.vessel.mass_props.bottom_extent_m)
                        .max(0.5);
                    self.vessel.pos = up_after * (r_body + ground_height + new_com_above);
                    let v_horiz = v_surf_after - up_after * v_vert;
                    let residual_up = (impact_speed * 0.12).min(2.5);
                    self.vessel.vel = omega_vec.cross(self.vessel.pos)
                        + up_after * residual_up
                        + v_horiz * 0.45;
                    self.vessel.ang_vel *= 0.5;
                    if self.vessel.destroyed {
                        self.vessel.vel = omega_vec.cross(self.vessel.pos);
                        self.vessel.ang_vel = DVec3::ZERO;
                        self.vessel.landed = true;
                        self.record_explosion(self.vessel.pos, 5.5);
                        self.record_event(
                            FlightEventKind::VesselDestroyed,
                            format!("{} destroyed on {surface_label} impact", self.vessel.name),
                        );
                    }
                }
            }
        } else if v_vert <= 0.5 {
            // Safe landing / ocean splashdown envelope
            let v_horiz = v_surf_after - up_after * v_vert;
            let horiz_speed = v_horiz.length();
            let g_local = mu / (r_after * r_after);

            if is_water {
                // Hydrodynamic buoyancy + heavy water damping + strong horizontal water drag
                let k_buoy = 16.0;
                let c_water = 14.0;
                let a_norm = (k_buoy * penetration + c_water * impact_speed).min(5.0 * g_local);
                let new_v_vert = (v_vert + a_norm * dt).min(0.45);
                let water_horiz_damp = (1.0 - 4.5 * dt).clamp(0.0, 1.0);
                let new_v_horiz = v_horiz * water_horiz_damp;

                self.vessel.pos = up_after * min_r;
                self.vessel.vel = omega_vec.cross(self.vessel.pos)
                    + up_after * new_v_vert.max(0.0)
                    + new_v_horiz;
                self.vessel.ang_vel *= (1.0 - 7.5 * dt).clamp(0.0, 1.0);

                if new_v_vert.abs() < 0.75 && new_v_horiz.length() < 0.85 {
                    self.vessel.vel = omega_vec.cross(self.vessel.pos);
                    self.vessel.ang_vel = DVec3::ZERO;
                    self.vessel.landed = true;
                    self.vessel.splashed = true;
                    let mut had_chutes = false;
                    for p in &mut self.vessel.parts {
                        if p.parachute_deploy_frac > 0.0 {
                            p.parachute_deploy_frac = 0.0;
                            had_chutes = true;
                        }
                    }
                    if had_chutes {
                        self.vessel.mark_mass_dirty();
                        self.vessel.recompute_mass_properties(&self.catalog);
                    }
                    self.record_event(
                        FlightEventKind::Splashdown,
                        format!("Safe splashdown at {impact_speed:.1} m/s!"),
                    );
                }
            } else {
                // Dry terrain: damped spring-damper settling + surface friction braking
                // Deployed landing legs provide softer spring stiffness + hydraulic damping
                let (k_spring, c_damp, mu_fric) = if has_active_legs {
                    (24.0, 11.5, 0.85)
                } else {
                    (36.0, 14.0, 0.95)
                };

                // Spring-damper normal acceleration (clamped so thin dt stays rock-solid)
                let a_norm = (k_spring * penetration + c_damp * impact_speed).min(6.0 * g_local);
                let new_v_vert = (v_vert + a_norm * dt).min(0.6);

                // Coulomb surface friction smoothly brakes horizontal speed to rest
                let decel_fric = (mu_fric * g_local * dt).max(0.0);
                let new_v_horiz = if horiz_speed > decel_fric {
                    v_horiz * ((horiz_speed - decel_fric) / horiz_speed)
                } else {
                    DVec3::ZERO
                };

                // Clamp position onto ground deck so vessel never sinks beneath terrain
                self.vessel.pos = up_after * min_r;
                self.vessel.vel = omega_vec.cross(self.vessel.pos)
                    + up_after * new_v_vert.max(0.0)
                    + new_v_horiz;
                // Damp tipping angular velocity smoothly on surface contact
                self.vessel.ang_vel *= (1.0 - 6.0 * dt).clamp(0.0, 1.0);

                // Settle cleanly into landed state once vertical + horizontal motion is absorbed
                if new_v_vert.abs() < 0.75 && new_v_horiz.length() < 0.85 {
                    self.vessel.vel = omega_vec.cross(self.vessel.pos);
                    self.vessel.ang_vel = DVec3::ZERO;
                    self.vessel.landed = true;
                    self.vessel.splashed = false;
                    // Collapse parachutes upon touchdown
                    let mut had_chutes = false;
                    for p in &mut self.vessel.parts {
                        if p.parachute_deploy_frac > 0.0 {
                            p.parachute_deploy_frac = 0.0;
                            had_chutes = true;
                        }
                    }
                    if had_chutes {
                        self.vessel.mark_mass_dirty();
                        self.vessel.recompute_mass_properties(&self.catalog);
                    }
                    self.record_event(
                        FlightEventKind::Touchdown,
                        format!(
                            "Safe touchdown at {impact_speed:.1} m/s (ground alt {ground_height:.1} m)"
                        ),
                    );
                }
            }
        }
    }

    /// Pick the weakest stressed non-root structural joint for aerodynamic Max-Q breakup:
    /// prefers an inline decoupler or mid/lower stack tank with children or below CoM.
    pub(super) fn pick_stressed_structural_joint(&self) -> Option<(u64, String, f32)> {
        let com_y = self.vessel.mass_props.com_body.y;
        let mut child_counts: std::collections::HashMap<u64, usize> =
            std::collections::HashMap::new();
        for p in &self.vessel.parts {
            if let Some(pid) = p.parent_uid {
                *child_counts.entry(pid).or_insert(0) += 1;
            }
        }

        let mut best: Option<(f64, u64, String, f32)> = None;
        for p in &self.vessel.parts {
            if p.parent_uid.is_none() {
                continue;
            }
            let Some(def) = self.catalog.part(&p.part_id) else {
                continue;
            };
            let has_children = child_counts.get(&p.uid).copied().unwrap_or(0) > 0;
            let below_com = p.vessel_pos.y <= com_y + 0.5;
            let dist_from_com = (p.vessel_pos.y - com_y).abs();

            // Priority score: inline decouplers with children are classic bending weakpoints,
            // followed by mid/lower-stack tanks/parts carrying lower subtrees.
            let mut score = 0.0;
            if def.is_decoupler() && p.attach_mode != sim_data::AttachMode::Radial {
                score += 100.0;
            } else if def.is_decoupler() {
                score += 65.0;
            } else if def.modules.iter().any(|m| matches!(m, PartModule::Tank { .. })) {
                score += 50.0;
            } else {
                score += 20.0;
            }
            if has_children {
                score += 35.0;
            }
            if below_com {
                score += 15.0;
            }
            // Prefer joints near peak bending moment (closer to mid-stack / slightly below CoM)
            score += (12.0 - dist_from_com).max(0.0);

            let radius =
                (def.dimensions.max_radius().max(def.dimensions.height * 0.5) * 2.5) as f32;
            if best.as_ref().map_or(true, |b| score > b.0) {
                best = Some((score, p.uid, def.name.clone(), radius.max(2.0)));
            }
        }
        best.map(|(_, uid, name, r)| (uid, name, r))
    }
}

#[inline]
fn smoothstep(edge0: f64, edge1: f64, x: f64) -> f64 {
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Deterministic surface terrain height (meters above sea level) at unit `body_fixed_dir` relative
/// to the Space Center launchpad `pad_dir`:
/// - Flat Space Center plateau within `0..1800 m` of `pad_dir` at `site_alt` (default 10 m)
/// - Coastal ocean to the east (`0.0 m` sea level)
/// - Gentle rolling hills inland to the west/north/south
/// - On airless bodies (no atmosphere/launch site), smooth low-relief craters & mare plains.
pub fn terrain_height_at(body: &BodyDef, body_fixed_dir: DVec3, pad_dir: DVec3) -> f64 {
    let dir = body_fixed_dir.normalize_or(DVec3::X);
    let pad = pad_dir.normalize_or(DVec3::X);
    let site_alt = body
        .launch_site
        .as_ref()
        .map(|s| s.altitude_m)
        .unwrap_or(0.0);

    // Local tangent-plane East/North coordinates (meters) around `pad_dir`
    let east_hat = DVec3::Y.cross(pad).normalize_or(DVec3::NEG_Z);
    let north_hat = pad.cross(east_hat).normalize_or(DVec3::Y);
    let cos_ang = dir.dot(pad).clamp(-1.0, 1.0);
    let arc_dist_m = cos_ang.acos() * body.radius_m;

    // Fast exact plateau return right around the launchpad (0..1800 m flat at site_alt)
    if body.launch_site.is_some() && arc_dist_m <= 1800.0 {
        return site_alt;
    }

    let tangent = dir - pad * cos_ang;
    let tang_len = tangent.length();
    let (e_m, n_m) = if tang_len > 1e-12 {
        let dir_t = tangent / tang_len;
        (dir_t.dot(east_hat) * arc_dist_m, dir_t.dot(north_hat) * arc_dist_m)
    } else {
        (0.0, 0.0)
    };

    if body.launch_site.is_none() {
        // Airless moon/body: gentle deterministic sinusoidal crater/mare relief (always >= 0)
        let h = 35.0
            + 28.0 * (dir.x * 19.0 + dir.z * 13.0).sin() * (dir.y * 17.0).cos()
            + 14.0 * (dir.x * 47.0 - dir.y * 31.0).sin();
        return h.max(0.0);
    }

    // Winding coastline ~4.2 km east of the launchpad (matches planet_gfx.rs terrain layout)
    let coast_e = 4200.0 + 850.0 * (n_m * 0.00024).sin() + 420.0 * (n_m * 0.00068 + 1.1).cos();
    let inland_m = coast_e - e_m; // > 0 inland, < 0 ocean

    // Eastern ocean clamps cleanly to 0.0 m sea level
    if inland_m <= -60.0 {
        return 0.0;
    }

    // Coastal rise from sea level beach to coastal plain at site_alt
    let plain_h = smoothstep(-60.0, 1200.0, inland_m) * site_alt;

    // Gentle deterministic rolling hills inland starting beyond the KSC apron
    let hills_env = smoothstep(1800.0, 6500.0, arc_dist_m) * smoothstep(200.0, 3200.0, inland_m);
    let hill_wave = 0.5
        + 0.30 * (e_m * 0.00042 + 0.7).sin() * (n_m * 0.00037 - 0.4).cos()
        + 0.20 * (e_m * 0.00091 - n_m * 0.00073).sin();
    let rolling_hills = hills_env * hill_wave.max(0.0) * 260.0;

    let raw_h = plain_h + rolling_hills;
    // Smooth blend from the 1800 m flat Space Center plateau out into surrounding terrain
    let flat_blend = 1.0 - smoothstep(1800.0, 2400.0, arc_dist_m);
    let h = raw_h * (1.0 - flat_blend) + site_alt * flat_blend;
    h.max(0.0)
}
