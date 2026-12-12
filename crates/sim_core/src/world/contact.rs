use super::{FlightEventKind, SimWorld};
use crate::{
    craft::RuntimePart,
    terrain::{terrain_sample_at, TerrainSample},
};
use glam::{DQuat, DVec2, DVec3};
use sim_data::{BodyDef, PartModule};

const WATER_DENSITY: f64 = 1025.0;
const MAX_STROKE_M: f64 = 0.14;

fn ocean_depth(body: &BodyDef, sample: TerrainSample) -> f64 {
    if body.terrain.is_none() && sample.height_m <= 0.05 && body.atmosphere.is_some() {
        100.0 // Legacy terrain has no seabed field.
    } else {
        sample.ocean_depth_m
    }
}

fn wheel_force_n(id: &str) -> f64 {
    match id {
        "wheel_rover" => 370.0,
        "wheel_heavy" => 1050.0,
        _ => 0.0,
    }
}

/// Mirrors the renderer's symmetry and user rotation, including radial groups
/// whose original attachment isn't on the +X meridian.
pub(super) fn part_copies(p: &RuntimePart) -> impl Iterator<Item = (DVec3, DQuat)> + '_ {
    let count = p.symmetry_count.max(1);
    let [x, y, z] = p.local_rotation_deg.map(|v| (v as f64).to_radians());
    let local = DQuat::from_euler(glam::EulerRot::YXZ, y, x, z);
    let base = if count > 1 {
        p.vessel_pos.z.atan2(p.vessel_pos.x)
    } else {
        0.0
    };
    (0..count).map(move |k| {
        let az = -(k as f64) * std::f64::consts::TAU / count as f64;
        (
            DQuat::from_rotation_y(az) * p.vessel_pos,
            DQuat::from_rotation_y(az - base) * local,
        )
    })
}

#[derive(Clone, Copy)]
struct Foot {
    plane: DVec2, // gravity projection relative to COM, in the local tangent frame
    height: f64,
    support_r: f64,
    motor_n: f64,
}

struct GearContact {
    radius: f64,
    normal: DVec3,
    tipping: DVec3,
    motor_n: f64,
    legs: bool,
}

/// Least-squares plane under the feet. A slope in a diagonal direction must
/// not depend on vessel heading. A lone wheel or collinear pair has no plane.
fn ground_gradient(feet: &[Foot]) -> DVec2 {
    let n = feet.len().max(1) as f64;
    let c = feet.iter().map(|p| p.plane).sum::<DVec2>() / n;
    let h = feet.iter().map(|p| p.height).sum::<f64>() / n;
    let (mut xx, mut xy, mut yy) = (0.0, 0.0, 0.0);
    let mut rhs = DVec2::ZERO;
    for f in feet {
        let d = f.plane - c;
        xx += d.x * d.x;
        xy += d.x * d.y;
        yy += d.y * d.y;
        rhs += d * (f.height - h);
    }
    let det = xx * yy - xy * xy;
    if det < 1e-10 {
        DVec2::ZERO
    } else {
        DVec2::new(yy * rhs.x - xy * rhs.y, xx * rhs.y - xy * rhs.x) / det
    }
}

/// The projected COM lies outside the convex hull iff all feet fit in an
/// open half-plane through it. Return the downhill direction of free fall.
fn tipping_direction(feet: &[Foot]) -> DVec2 {
    if feet
        .iter()
        .any(|f| f.plane.length_squared() < 0.04_f64.powi(2))
    {
        return DVec2::ZERO;
    }
    let mut angles: Vec<_> = feet.iter().map(|f| f.plane.y.atan2(f.plane.x)).collect();
    angles.sort_unstable_by(f64::total_cmp);
    let mut fall = DVec2::ZERO;
    for (i, &a) in angles.iter().enumerate() {
        let b = angles
            .get(i + 1)
            .copied()
            .unwrap_or(angles[0] + std::f64::consts::TAU);
        if b - a > std::f64::consts::PI + 1e-3 {
            let (y, x) = ((a + b) * 0.5).sin_cos();
            fall = DVec2::new(x, y);
            break;
        }
    }
    fall
}

/// Volume of a partially immersed frustum. Aligned parts use the exact
/// truncated-cone integral. At other attitudes integrate circular segments
/// across the inclined axis so the displaced volume is continuous in roll.
fn wet_volume(h: f64, bottom: f64, top: f64, center_alt: f64, axis_y: f64) -> f64 {
    let cos = axis_y.clamp(-1.0, 1.0);
    let sin = (1.0 - cos * cos).sqrt();
    let extent = cos.abs() * h * 0.5 + sin * bottom.max(top);
    if center_alt >= extent {
        return 0.0;
    }
    let cone =
        |length: f64, a: f64, b: f64| std::f64::consts::PI * length * (a * a + a * b + b * b) / 3.0;
    if center_alt <= -extent {
        return cone(h, bottom, top);
    }
    if sin < 1e-3 {
        let (a, b) = if cos > 0.0 {
            (bottom, top)
        } else {
            (top, bottom)
        };
        let t = (0.5 - center_alt / h.max(1e-6)).clamp(0.0, 1.0);
        return cone(h * t, a, a + (b - a) * t);
    }
    const N: usize = 16;
    let mut sum = 0.0;
    for i in 0..N {
        let t = (i as f64 + 0.5) / N as f64;
        let r = bottom + (top - bottom) * t;
        let y = center_alt + (t - 0.5) * h * cos;
        let x = (-y / (sin * r).max(1e-9)).clamp(-1.0, 1.0);
        sum += r * r * ((-x).acos() + x * (1.0 - x * x).sqrt());
    }
    sum * h / N as f64
}

impl SimWorld {
    fn has_surface_gear(&self) -> bool {
        self.vessel.parts.iter().any(|p| {
            wheel_force_n(&p.part_id) > 0.0
                || (self.vessel.landing_legs_deployed && p.part_id.contains("landing_leg"))
        })
    }

    /// The highest terrain/foot pair fixes first contact. The remaining
    /// wheels add traction only where their suspension can reach the ground.
    fn gear_contact(
        &self,
        body: &BodyDef,
        up: DVec3,
        inv_planet: DQuat,
        ground_h: f64,
    ) -> Option<GearContact> {
        let mp = &self.vessel.mass_props;
        let center_r = body.radius_m + ground_h;
        let east = DVec3::Y.cross(up).normalize_or(DVec3::X);
        let north = up.cross(east);
        let mut feet = Vec::with_capacity(4);
        let mut hull_r = center_r;
        let mut max_support = f64::NEG_INFINITY;
        for p in &self.vessel.parts {
            let Some(def) = self.catalog.part(&p.part_id) else {
                continue;
            };
            let dims = p.dimensions(def);
            let motor_n = wheel_force_n(&p.part_id);
            let leg = self.vessel.landing_legs_deployed && p.part_id.contains("landing_leg");
            let gear = leg || motor_n > 0.0;
            let deployed =
                gear && p.vessel_pos.y - 0.5 * dims.height <= mp.bottom_extent_m + MAX_STROKE_M;
            for (pos, local) in part_copies(p) {
                let center = self.vessel.rot * (pos - mp.com_body);
                let rot = self.vessel.rot * local;
                if !deployed {
                    // Cylinder support under tilted bodywork prevents it
                    // disappearing into the ground after overturning.
                    let axial = (rot * DVec3::Y).dot(up).clamp(-1.0, 1.0);
                    let half = 0.5 * dims.height * axial.abs()
                        + dims.max_radius() * (1.0 - axial * axial).sqrt();
                    hull_r = hull_r.max(center_r + half - center.dot(up));
                    continue;
                }
                let reach = if leg {
                    (dims.radius_bottom * 1.45).max(0.42)
                } else {
                    0.0
                };
                let point = center + rot * DVec3::new(reach, -0.5 * dims.height, 0.0);
                let dir = inv_planet * (up * center_r + point).normalize();
                let h = terrain_height_at(body, dir, self.launchpad_up_body_fixed);
                let support_r = body.radius_m + h - point.dot(up);
                max_support = max_support.max(support_r);
                feet.push(Foot {
                    plane: DVec2::new(point.dot(east), point.dot(north)),
                    height: h,
                    support_r,
                    motor_n,
                });
            }
        }
        if feet.is_empty() {
            return None;
        }
        let gradient = ground_gradient(&feet);
        let normal = (up - east * gradient.x - north * gradient.y).normalize();
        let tip = tipping_direction(&feet);
        let radius = hull_r.max(max_support);
        let loaded = feet.iter().filter(|f| radius - f.support_r <= MAX_STROKE_M);
        let motor_n = loaded.clone().map(|f| f.motor_n).sum();
        let legs = loaded.into_iter().any(|f| f.motor_n == 0.0);
        Some(GearContact {
            radius,
            normal,
            tipping: east * tip.x + north * tip.y,
            motor_n,
            legs,
        })
    }

    fn immersed_volume_m3(&self, up: DVec3, com_alt: f64) -> f64 {
        let mut volume = 0.0;
        for p in &self.vessel.parts {
            let Some(def) = self.catalog.part(&p.part_id) else {
                continue;
            };
            let dims = p.dimensions(def);
            for (pos, rot) in part_copies(p) {
                let center = self.vessel.rot * (pos - self.vessel.mass_props.com_body);
                let axis = self.vessel.rot * rot * DVec3::Y;
                volume += wet_volume(
                    dims.height,
                    dims.radius_bottom,
                    dims.radius_top,
                    com_alt + center.dot(up),
                    axis.dot(up),
                );
            }
        }
        volume
    }

    /// Wheel load is drawn from actual batteries, including symmetry groups.
    /// Power telemetry stays consistent with the EC resource snapshot.
    fn motor_fraction(&mut self, watts: f64, dt: f64) -> f64 {
        if watts <= 0.0 || dt <= 0.0 || !self.power_state.powered {
            return 0.0;
        }
        let desired = watts * dt;
        let mut need = desired;
        for part in &mut self.vessel.parts {
            if let Some(ec) = part.resources_m3.get_mut("ec") {
                let take = need.min((*ec).max(0.0));
                *ec -= take;
                need -= take;
                if need <= 1e-10 {
                    break;
                }
            }
        }
        let used = desired - need;
        self.power_state.ec_stored = (self.power_state.ec_stored - used).max(0.0);
        self.power_state.ec_consumption_w += used / dt;
        self.power_state.ec_net_w -= used / dt;
        used / desired
    }

    /// Called only while held by a surface. Returning false leaves the
    /// standard launch-pad clamp in effect for vehicles without exposed gear.
    pub(super) fn step_landed_surface(&mut self, body: &BodyDef, omega: DVec3, dt: f64) -> bool {
        let spin = DQuat::from_rotation_y(body.angular_velocity_rad_s() * dt);
        if self.vessel.splashed {
            // Keep the solved waterline when following the rotating ocean.
            self.vessel.pos = spin * self.vessel.pos;
            self.vessel.rot = (spin * self.vessel.rot).normalize();
            self.vessel.vel = omega.cross(self.vessel.pos);
            self.vessel.ang_vel = DVec3::ZERO;
            return true;
        }
        if !self.has_surface_gear() {
            return false;
        }
        let up = self.vessel.pos.normalize();
        let fixed = DQuat::from_rotation_y(-body.angular_velocity_rad_s() * self.mission_time_s);
        let sample = terrain_sample_at(body, fixed * up, self.launchpad_up_body_fixed);
        let Some(gear) = self.gear_contact(body, up, fixed, sample.height_m) else {
            return false;
        };
        if ocean_depth(body, sample) > 0.0 {
            self.vessel.landed = false;
            return true;
        }
        let rel_v = self.vessel.vel - omega.cross(self.vessel.pos);
        let g = body.mu_m3_s2 / self.vessel.pos.length_squared().max(1.0);
        let nose = self.vessel.rot * DVec3::Y;
        let tilt = nose.dot(up).clamp(-1.0, 1.0).acos();
        let mut forward_speed = 0.0;
        let mut forward = self.vessel.rot * DVec3::NEG_Z;
        let falling = gear.tipping.length_squared() > 0.5 || tilt > 1.45;
        if falling {
            let axis = up
                .cross(gear.tipping)
                .normalize_or(up.cross(nose).normalize_or(DVec3::X));
            let left = (std::f64::consts::FRAC_PI_2 - tilt).max(0.0);
            let arm = (gear.radius - body.radius_m - sample.height_m).max(0.25);
            let rate = ((self.vessel.rot * self.vessel.ang_vel).dot(axis)
                + g * (tilt.sin().max(0.12)) / arm * dt)
                .clamp(0.0, 2.2);
            let dtheta = (rate * dt).min(left);
            self.vessel.rot = (DQuat::from_axis_angle(axis, dtheta) * self.vessel.rot).normalize();
            self.vessel.ang_vel = if dtheta < left {
                self.vessel.rot.inverse() * axis * rate
            } else {
                DVec3::ZERO
            };
        } else {
            // Loaded bogies and legs progressively align the chassis to the
            // plane actually sampled under the support polygon.
            let align = DQuat::from_rotation_arc(nose, gear.normal);
            let correction = DQuat::IDENTITY.slerp(align, 1.0 - (-6.5 * dt).exp());
            self.vessel.rot = (correction * self.vessel.rot).normalize();
            self.vessel.ang_vel = DVec3::ZERO;
            if gear.motor_n > 0.0 {
                let drive = (-self.manual_attitude_input.x).clamp(-1.0, 1.0);
                let steer = self.manual_attitude_input.z.clamp(-1.0, 1.0);
                let speed = rel_v.dot(forward);
                let request = gear.motor_n * (drive.abs() * 0.003 + steer.abs() * 0.0007);
                let power = self.motor_fraction(request, dt);
                let traction =
                    (gear.motor_n / self.vessel.mass_props.total_mass_kg.max(1.0)).min(0.82 * g);
                let slope = -g * forward.dot(up);
                let push = drive
                    * power
                    * traction
                    * (1.0 - speed * drive.signum() / 22.0).clamp(0.0, 1.4);
                let free = speed + (push + slope) * dt;
                let brake = if drive.abs() < 0.01 { 0.22 } else { 0.035 };
                forward_speed = free.signum() * (free.abs() - brake * g * dt).max(0.0);
                let yaw = steer * power * (forward_speed / 3.5).clamp(-1.0, 1.0) * dt;
                self.vessel.rot =
                    (DQuat::from_axis_angle(gear.normal, yaw) * self.vessel.rot).normalize();
                forward = self.vessel.rot * DVec3::NEG_Z;
            }
        }
        let moved = (self.vessel.pos + forward * (forward_speed * dt)).normalize_or(up);
        let h = if forward_speed.abs() > 1e-8 {
            terrain_height_at(body, fixed * moved, self.launchpad_up_body_fixed)
        } else {
            sample.height_m
        };
        let radius = self
            .gear_contact(body, moved, fixed, h)
            .map_or(gear.radius, |g| g.radius);
        // Finite-travel damped strut, including the static load. Use the
        // analytic critical-damping solution even on large timewarp ticks.
        let rate = if gear.motor_n > 0.0 { 17.0 } else { 22.0 };
        let target = radius - (g / (rate * rate)).min(MAX_STROKE_M * 0.55);
        let delta = self.vessel.pos.length() - target;
        let vertical = rel_v.dot(up);
        let k = vertical + rate * delta;
        let damp = (-rate * dt).exp();
        let y = target + (delta + k * dt) * damp;
        let clamped = y.clamp(radius - MAX_STROKE_M, radius + MAX_STROKE_M);
        let vy = if clamped == y {
            (vertical - rate * k * dt) * damp
        } else {
            0.0
        };
        let tangent = (forward - moved * forward.dot(moved)).normalize_or_zero();
        self.vessel.pos = spin * moved * clamped;
        self.vessel.rot = (spin * self.vessel.rot).normalize();
        self.vessel.vel =
            omega.cross(self.vessel.pos) + spin * (tangent * forward_speed + moved * vy);
        true
    }

    fn collapse_chutes(&mut self) {
        let mut dirty = false;
        for p in &mut self.vessel.parts {
            if p.parachute_deploy_frac > 0.0 {
                p.parachute_deploy_frac = 0.0;
                dirty = true;
            }
        }
        if dirty {
            self.vessel.mark_mass_dirty();
            self.vessel.recompute_mass_properties(&self.catalog);
        }
    }

    fn resolve_water(&mut self, body: &BodyDef, omega: DVec3, sample: TerrainSample, dt: f64) {
        let up = self.vessel.pos.normalize();
        let r = self.vessel.pos.length();
        let sea = body.radius_m + sample.height_m;
        let alt = r - sea;
        let displaced = self.immersed_volume_m3(up, alt) * WATER_DENSITY;
        if displaced > 0.0 && self.vessel.max_parachute_deploy_frac() > 0.0 {
            // Release the lines on water contact, before the suspension
            // point can submerge. Keep the canopy from reinflating next tick.
            for p in &mut self.vessel.parts {
                p.parachute_deployed = false;
            }
            self.collapse_chutes();
        }
        let mp = &self.vessel.mass_props;
        let mass = mp.total_mass_kg.max(1.0);
        let draft_limit = mp.com_body.y - mp.bottom_extent_m - ocean_depth(body, sample);
        let g = body.mu_m3_s2 / (r * r).max(1.0);
        let relative = self.vessel.vel - omega.cross(self.vessel.pos);
        let vy = relative.dot(up);
        let lift = (displaced / mass).min(6.0);
        // Flight already integrated gravity. Add buoyancy, then damp the
        // remaining relative velocity, including upward travel after entry.
        // The hull initially displaces little water but presents its full
        // bottom area. Integrate quadratic entry drag analytically to avoid
        // reversing velocity on larger steps. Cd includes the slamming load.
        let area = std::f64::consts::PI * mp.max_radius_m.powi(2);
        let impact_drag = if vy < 0.0 && displaced > 0.0 {
            (0.5 * WATER_DENSITY * 2.8 * area / mass).min(3.0)
        } else {
            0.0
        };
        let drag = (lift * 5.75 + 1.8).min(8.0);
        let mut vertical =
            (vy + lift * g * dt) * (-drag * dt).exp() / (1.0 + impact_drag * vy.abs() * dt);
        let lateral = (relative - up * vy) * (-0.9 * drag * dt).exp();
        self.vessel.ang_vel *= (-1.6 * drag * dt).exp();
        let seabed = alt <= draft_limit;
        if seabed {
            self.vessel.pos = up * (sea + draft_limit);
            vertical = vertical.max(0.0);
        }
        self.vessel.vel = omega.cross(self.vessel.pos) + up * vertical + lateral;
        if vertical.abs() > 0.25 || lateral.length() > 0.45 || (!seabed && lift < 0.96) {
            return;
        }
        // Bracket and solve the waterline once at rest. A negatively buoyant
        // stack continues sinking until it actually reaches the seabed.
        let mut low = draft_limit;
        let mut high = mp.top_extent_m - mp.bottom_extent_m + 2.0 * mp.max_radius_m;
        let floats = self.immersed_volume_m3(up, low) * WATER_DENSITY >= mass;
        if floats {
            for _ in 0..28 {
                let mid = 0.5 * (low + high);
                if self.immersed_volume_m3(up, mid) * WATER_DENSITY > mass {
                    low = mid;
                } else {
                    high = mid;
                }
            }
        } else if !seabed {
            return;
        }
        self.vessel.pos = up * (sea + low);
        self.vessel.vel = omega.cross(self.vessel.pos);
        self.vessel.ang_vel = DVec3::ZERO;
        self.vessel.landed = true;
        self.vessel.splashed = true;
        self.collapse_chutes();
        let outcome = if floats {
            "Afloat"
        } else {
            "Resting on seabed"
        };
        self.record_event(
            FlightEventKind::Splashdown,
            format!(
                "{outcome}, displaced {:.1} kg of water",
                self.immersed_volume_m3(up, low) * WATER_DENSITY
            ),
        );
    }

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
        let ground = terrain_sample_at(body, dir_body_fixed, self.launchpad_up_body_fixed);
        let ground_height = ground.height_m;
        let clearance = r_after - r_body - ground_height;
        let mp = &self.vessel.mass_props;
        if clearance
            > (mp.top_extent_m - mp.bottom_extent_m + 2.0 * mp.max_radius_m + 2.0)
                .max(com_above_bottom)
        {
            return;
        }
        let is_water = ocean_depth(body, ground) > 0.0;
        let gear = if !is_water && self.has_surface_gear() {
            self.gear_contact(body, up_after, body_rot_after, ground_height)
        } else {
            None
        };
        let min_r = gear
            .as_ref()
            .map_or(r_body + ground_height + com_above_bottom, |g| g.radius);

        if r_after > min_r {
            return;
        }

        let penetration = (min_r - r_after).max(0.0);
        let v_ground = omega_vec.cross(self.vessel.pos);
        let v_surf_after = self.vessel.vel - v_ground;
        let v_vert = v_surf_after.dot(up_after);
        let impact_speed = (-v_vert).max(0.0);

        let has_active_legs = gear.as_ref().is_some_and(|g| g.legs);
        let has_chute = self.vessel.max_parachute_deploy_frac() > 0.25;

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
                    .map(|d| {
                        (d.dimensions.max_radius().max(d.dimensions.height * 0.5) * 2.4) as f32
                    })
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
                    self.vessel.vel =
                        omega_vec.cross(self.vessel.pos) + up_after * residual_up + v_horiz * 0.45;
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
        } else if is_water {
            self.resolve_water(body, omega_vec, ground, dt);
        } else if v_vert <= 0.5 {
            // Safe landing on dry terrain
            let v_horiz = v_surf_after - up_after * v_vert;
            let horiz_speed = v_horiz.length();
            let g_local = mu / (r_after * r_after);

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
            self.vessel.vel =
                omega_vec.cross(self.vessel.pos) + up_after * new_v_vert.max(0.0) + new_v_horiz;
            // Damp tipping angular velocity smoothly on surface contact
            self.vessel.ang_vel *= (1.0 - 6.0 * dt).clamp(0.0, 1.0);

            // Settle cleanly into landed state once vertical + horizontal motion is absorbed
            if new_v_vert.abs() < 0.75 && new_v_horiz.length() < 0.85 {
                self.vessel.vel = omega_vec.cross(self.vessel.pos);
                self.vessel.ang_vel = DVec3::ZERO;
                self.vessel.landed = true;
                self.vessel.splashed = false;
                self.collapse_chutes();
                self.record_event(
                    FlightEventKind::Touchdown,
                    format!(
                        "Safe touchdown at {impact_speed:.1} m/s (ground alt {ground_height:.1} m)"
                    ),
                );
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
            } else if def
                .modules
                .iter()
                .any(|m| matches!(m, PartModule::Tank { .. }))
            {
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

/// Deterministic surface terrain height (meters above sea level) at unit `body_fixed_dir` relative
/// to the Space Center launchpad `pad_dir`. Delegates to [`crate::terrain::terrain_height_at`].
pub fn terrain_height_at(body: &BodyDef, body_fixed_dir: DVec3, pad_dir: DVec3) -> f64 {
    crate::terrain::terrain_height_at(body, body_fixed_dir, pad_dir)
}

#[cfg(test)]
mod surface_tests {
    use super::*;
    use sim_data::GameCatalog;

    fn scout(max_uid: u64) -> SimWorld {
        let catalog = GameCatalog::load_from_dir(
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data"),
        )
        .unwrap();
        let mut bp = catalog.vessels["moraine_scout"].clone();
        bp.parts.retain(|p| p.uid <= max_uid);
        if max_uid == 1 {
            bp.parts[0].part_id = "pod_mk1".into();
        }
        SimWorld::new_on_launchpad(catalog, &bp).unwrap()
    }

    #[test]
    fn wet_volume_is_monotone_and_accounts_for_attitude() {
        let pi = std::f64::consts::PI;
        assert!((wet_volume(2.0, 1.0, 1.0, 0.0, 0.0) - pi).abs() < 1e-10);
        assert!(wet_volume(2.0, 1.0, 0.3, 0.0, 1.0) > wet_volume(2.0, 1.0, 0.3, 0.0, -1.0));
        for axis in [-1.0, -0.5, 0.0, 0.5, 1.0] {
            let mut last = 0.0;
            for k in -20..=20 {
                let v = wet_volume(2.0, 1.0, 0.3, -k as f64 / 10.0, axis);
                assert!(v + 1e-10 >= last);
                last = v;
            }
        }
    }

    #[test]
    fn splashdown_sustains_a_physical_waterline() {
        let mut w = scout(1);
        let body = w.catalog.body("terran").unwrap().clone();
        let pad = w.launchpad_up_body_fixed;
        let up = (pad + DVec3::Y.cross(pad) * 8000.0 / body.radius_m).normalize();
        let omega = DVec3::Y * body.angular_velocity_rad_s();
        w.vessel.pos = up * (body.radius_m + 0.65);
        w.vessel.vel = omega.cross(w.vessel.pos) - up;
        w.vessel.rot = DQuat::from_rotation_arc(pad, up) * w.vessel.rot;
        w.vessel.landed = false;
        for _ in 0..900 {
            w.step_physics_tick(1.0 / 60.0);
            if w.vessel.landed {
                break;
            }
        }
        assert!(w.vessel.splashed && w.vessel.landed);
        let draft = w.vessel.pos.length() - body.radius_m;
        let lifted_mass = w.immersed_volume_m3(w.vessel.pos.normalize(), draft) * WATER_DENSITY;
        assert!((lifted_mass - w.vessel.mass_props.total_mass_kg).abs() < 0.5);
        for _ in 0..60 {
            w.step_physics_tick(1.0 / 60.0);
        }
        assert!((w.vessel.pos.length() - body.radius_m - draft).abs() < 1e-5);
    }

    #[test]
    fn recovery_capsule_keeps_freeboard_and_releases_lines_on_water_entry() {
        let catalog = GameCatalog::load_from_dir(
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data"),
        )
        .unwrap();
        let mut bp = catalog.vessels["orbital_starter"].clone();
        bp.parts.retain(|p| p.uid <= 3);
        let mut w = SimWorld::new_on_launchpad(catalog, &bp).unwrap();
        let body = w.body().clone();
        let up = DQuat::from_rotation_y(0.025) * DVec3::X;
        let omega = DVec3::Y * body.angular_velocity_rad_s();
        w.vessel.pos = up * (body.radius_m + 6.0);
        w.vessel.vel = omega.cross(w.vessel.pos) - up * 3.0;
        w.vessel.rot = DQuat::from_rotation_arc(DVec3::Y, up);
        w.vessel.landed = false;
        for p in &mut w.vessel.parts {
            if p.part_id.starts_with("parachute") {
                p.parachute_deployed = true;
                p.parachute_deploy_frac = 1.0;
            }
        }
        w.vessel.mark_mass_dirty();
        for _ in 0..360 {
            w.step_physics_tick(1.0 / 60.0);
            let alt = w.vessel.pos.length() - body.radius_m;
            assert!(alt > -0.5, "capsule deeply submerged, com={alt}");
            if alt < 0.0 {
                assert_eq!(w.vessel.max_parachute_deploy_frac(), 0.0);
            }
            if w.vessel.landed {
                break;
            }
        }
        assert!(w.vessel.splashed && w.vessel.landed && !w.vessel.destroyed);
    }

    #[test]
    fn support_plane_and_tipping_respond_to_projected_center_of_mass() {
        let mut feet = [DVec2::X, DVec2::Y, DVec2::NEG_X, DVec2::NEG_Y].map(|plane| Foot {
            plane,
            height: 30.0 + 0.3 * plane.x - 0.1 * plane.y,
            support_r: 0.0,
            motor_n: 0.0,
        });
        assert!((ground_gradient(&feet) - DVec2::new(0.3, -0.1)).length() < 1e-8);
        assert_eq!(tipping_direction(&feet), DVec2::ZERO);
        for foot in &mut feet {
            foot.plane.x -= 1.5;
        }
        assert!(tipping_direction(&feet).x > 0.95);
        let mut w = scout(5);
        w.vessel.rot *= DQuat::from_rotation_x(1.2);
        for _ in 0..120 {
            w.step_physics_tick(1.0 / 60.0);
        }
        assert!(
            (w.vessel.rot * DVec3::Y)
                .dot(w.vessel.pos.normalize())
                .abs()
                < 0.05
        );
    }

    #[test]
    fn vehicle_drives_steers_and_consumes_ec_only_with_wheels_on_the_ground() {
        let mut w = scout(5);
        let start = w.vessel.pos;
        let forward = w.vessel.rot * DVec3::NEG_Z;
        let before = w.power_state.ec_stored;
        w.manual_attitude_input = DVec3::NEG_X;
        for _ in 0..120 {
            w.step_physics_tick(1.0 / 60.0);
        }
        assert!((w.vessel.pos - start).dot(forward) > 2.0);
        assert!(w.power_state.ec_stored < before && w.vessel.landed);
        assert!(w.vessel.pos.length() < start.length() - 0.01);
        w.manual_attitude_input.z = 1.0;
        for _ in 0..60 {
            w.step_physics_tick(1.0 / 60.0);
        }
        assert!((w.vessel.rot * DVec3::NEG_Z).dot(forward) < 0.92);
        let mut boosted = scout(9);
        let dir = boosted.launchpad_up_body_fixed;
        let body = boosted.catalog.body("terran").unwrap().clone();
        let ground_h = terrain_height_at(&body, dir, dir);
        assert!(boosted
            .gear_contact(&body, dir, DQuat::IDENTITY, ground_h)
            .is_none());
        boosted.manual_attitude_input = DVec3::NEG_X;
        for _ in 0..90 {
            boosted.step_physics_tick(1.0 / 60.0);
        }
        assert!((boosted.vessel.pos - start).dot(forward).abs() < 1e-3);
    }
}
