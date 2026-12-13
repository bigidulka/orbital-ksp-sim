use crate::orbit::KeplerianElements;
use glam::{DQuat, DVec3};

/// Stability Augmentation System modes (matches KSP 1-6 hotkeys + T toggle).
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum SasMode {
    Off,
    Hold,
    Prograde,
    Retrograde,
    RadialOut,
    Normal,
    Maneuver,
}

impl SasMode {
    pub fn label(self) -> &'static str {
        match self {
            SasMode::Off => "OFF",
            SasMode::Hold => "HOLD",
            SasMode::Prograde => "PROGRADE",
            SasMode::Retrograde => "RETROGRADE",
            SasMode::RadialOut => "RADIAL OUT",
            SasMode::Normal => "NORMAL",
            SasMode::Maneuver => "MANEUVER",
        }
    }

    pub fn to_tag(self) -> &'static str {
        match self {
            SasMode::Off => "Off",
            SasMode::Hold => "Hold",
            SasMode::Prograde => "Prograde",
            SasMode::Retrograde => "Retrograde",
            SasMode::RadialOut => "RadialOut",
            SasMode::Normal => "Normal",
            SasMode::Maneuver => "Maneuver",
        }
    }

    pub fn from_tag(tag: &str) -> Self {
        match tag {
            "Off" => SasMode::Off,
            "Hold" => SasMode::Hold,
            "Prograde" => SasMode::Prograde,
            "Retrograde" => SasMode::Retrograde,
            "RadialOut" => SasMode::RadialOut,
            "Normal" => SasMode::Normal,
            "Maneuver" => SasMode::Maneuver,
            _ => SasMode::Hold,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AutopilotMode {
    Manual,
    GravityTurnOrbit,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum AscentPhase {
    Standby,
    VerticalClimb,
    GravityTurn,
    CoastToApoapsis,
    Circularize,
    OrbitAchieved,
}

impl AscentPhase {
    pub fn label(self) -> &'static str {
        match self {
            AscentPhase::Standby => "STANDBY",
            AscentPhase::VerticalClimb => "VERTICAL CLIMB",
            AscentPhase::GravityTurn => "GRAVITY TURN",
            AscentPhase::CoastToApoapsis => "COAST TO AP",
            AscentPhase::Circularize => "CIRCULARIZE",
            AscentPhase::OrbitAchieved => "ORBIT ACHIEVED",
        }
    }
}

/// Unified attitude & throttle command vector in body coordinates (each axis in [-1, 1]).
#[derive(Debug, Clone, Copy, Default)]
pub struct ControlCommand {
    /// Pitch/roll/yaw normalized torque request in body axes (`x` = pitch, `y` = roll, `z` = yaw).
    pub torque_cmd_body: DVec3,
    pub desired_throttle: Option<f64>,
    pub request_stage: bool,
}

/// PID attitude controller aligning the vessel's nose (+Y body) to a target inertial direction
/// and damping angular velocity smoothly.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct SasPid {
    pub mode: SasMode,
    pub hold_dir_world: Option<DVec3>,
    pub kp: f64,
    pub kd: f64,
}

impl Default for SasPid {
    fn default() -> Self {
        Self {
            mode: SasMode::Hold,
            hold_dir_world: None,
            kp: 4.5,
            kd: 3.2,
        }
    }
}

impl SasPid {
    pub fn set_mode(&mut self, mode: SasMode, current_nose_world: DVec3) {
        self.mode = mode;
        if mode == SasMode::Hold {
            self.hold_dir_world = Some(current_nose_world.normalize_or(DVec3::Y));
        } else {
            self.hold_dir_world = None;
        }
    }

    /// Compute normalized `[-1, 1]` body-frame torque command to track `target_dir_world`
    /// (with nose = +Y in body frame).
    pub fn track_direction(
        &self,
        rot_body_to_world: DQuat,
        ang_vel_body: DVec3,
        target_dir_world: DVec3,
    ) -> DVec3 {
        let target_world = target_dir_world.normalize_or(DVec3::Y);
        let target_body = (rot_body_to_world.conjugate() * target_world).normalize_or(DVec3::Y);
        let nose_body = DVec3::Y;

        // Rotation vector from nose_body (+Y) to target_body in body frame
        let cross = nose_body.cross(target_body);
        let dot = nose_body.dot(target_body).clamp(-1.0, 1.0);
        let sin_angle = cross.length();

        let err_vec = if sin_angle > 1e-6 {
            let angle = sin_angle.atan2(dot);
            (cross / sin_angle) * angle
        } else if dot < 0.0 {
            // Exactly opposite: pitch around +X
            DVec3::new(std::f64::consts::PI, 0.0, 0.0)
        } else {
            DVec3::ZERO
        };

        // PD torque command (roll axis `y` purely damped so rocket doesn't spin)
        let cmd_x = (self.kp * err_vec.x - self.kd * ang_vel_body.x).clamp(-1.0, 1.0);
        let cmd_y = (-self.kd * ang_vel_body.y).clamp(-1.0, 1.0);
        let cmd_z = (self.kp * err_vec.z - self.kd * ang_vel_body.z).clamp(-1.0, 1.0);
        DVec3::new(cmd_x, cmd_y, cmd_z)
    }

    /// Compute SAS command given flight vectors, optional maneuver burn direction, and manual override.
    ///
    /// Matches real KSP 1 SAS behavior:
    /// - In `Hold` mode, manual `WASD`/`QE` smoothly overrides ONLY the axes being pressed while
    ///   SAS keeps damping untouched axes, and after releasing keys `hold_dir_world` locks to the
    ///   settled heading (not snapping back!).
    /// - If pilot holds `WASD`/`QE` while in a tracking mode (`Prograde`, `Retrograde`, etc.),
    ///   manual torque still responds cleanly (instead of fighting or snapping unexpectedly).
    #[allow(clippy::too_many_arguments)]
    pub fn update_with_maneuver(
        &mut self,
        rot_body_to_world: DQuat,
        ang_vel_body: DVec3,
        pos_world: DVec3,
        vel_orbit_world: DVec3,
        vel_surface_world: DVec3,
        altitude_m: f64,
        manual_input_body: DVec3,
        maneuver_dir_world: Option<DVec3>,
    ) -> DVec3 {
        if self.mode == SasMode::Off {
            return manual_input_body;
        }
        // Manual pilot steering override (KSP 1-style per-axis blending + rate damping):
        // - Axes with active pilot input apply pilot torque + gentle rate limit damping so the ship
        //   turns crisply and stops cleanly without whipping past your target!
        // - Untouched axes remain damped by SAS (no unwanted roll/yaw drift while pitching!).
        // - In HOLD mode, clear `hold_dir_world` while turning so after releasing keys SAS damps
        //   rotation to a stop and locks onto the exact direction where the nose settles!
        if manual_input_body.length_squared() > 0.01 {
            if self.mode == SasMode::Hold {
                self.hold_dir_world = None;
            }
            let steer_axis = |cmd: f64, rate: f64| -> f64 {
                if cmd.abs() > 0.05 {
                    // Target angular rate ~1.1 rad/s (~63 deg/s) with responsive torque
                    let target_rate = cmd * 1.1;
                    (cmd * 0.85 + (target_rate - rate) * 1.2).clamp(-1.0, 1.0)
                } else {
                    (-self.kd * rate).clamp(-1.0, 1.0)
                }
            };
            return DVec3::new(
                steer_axis(manual_input_body.x, ang_vel_body.x),
                steer_axis(manual_input_body.y, ang_vel_body.y),
                steer_axis(manual_input_body.z, ang_vel_body.z),
            );
        }

        let up = pos_world.normalize_or(DVec3::X);
        // Use surface velocity below 30 km and orbital velocity above 30 km (just like KSP!)
        let ref_vel = if altitude_m < 30_000.0 && vel_surface_world.length() > 15.0 {
            vel_surface_world
        } else {
            vel_orbit_world
        };

        let target = match self.mode {
            SasMode::Off => return DVec3::ZERO,
            SasMode::Hold => {
                // If pilot just released WASD, damp residual spin FIRST until angular speed settles
                // below ~0.08 rad/s, and ONLY THEN lock `hold_dir_world` — zero rubber-band snapback!
                if self.hold_dir_world.is_none() {
                    if ang_vel_body.length_squared() > 0.08 * 0.08 {
                        return (-ang_vel_body * (self.kd * 1.35)).clamp(DVec3::splat(-1.0), DVec3::splat(1.0));
                    }
                    self.hold_dir_world = Some((rot_body_to_world * DVec3::Y).normalize());
                }
                self.hold_dir_world.unwrap()
            }
            SasMode::Prograde => {
                if ref_vel.length() > 5.0 {
                    ref_vel.normalize()
                } else {
                    up
                }
            }
            SasMode::Retrograde => {
                if ref_vel.length() > 5.0 {
                    -ref_vel.normalize()
                } else {
                    up
                }
            }
            SasMode::RadialOut => up,
            SasMode::Normal => {
                let h = pos_world.cross(vel_orbit_world);
                if h.length() > 1.0 {
                    h.normalize()
                } else {
                    DVec3::Y
                }
            }
            SasMode::Maneuver => {
                if let Some(m_dir) = maneuver_dir_world.and_then(|d| d.try_normalize()) {
                    m_dir
                } else if ref_vel.length() > 5.0 {
                    ref_vel.normalize()
                } else {
                    up
                }
            }
        };

        self.track_direction(rot_body_to_world, ang_vel_body, target)
    }

    /// Backwards-compatible SAS update without a maneuver target.
    pub fn update(
        &mut self,
        rot_body_to_world: DQuat,
        ang_vel_body: DVec3,
        pos_world: DVec3,
        vel_orbit_world: DVec3,
        vel_surface_world: DVec3,
        altitude_m: f64,
        manual_input_body: DVec3,
    ) -> DVec3 {
        self.update_with_maneuver(
            rot_body_to_world,
            ang_vel_body,
            pos_world,
            vel_orbit_world,
            vel_surface_world,
            altitude_m,
            manual_input_body,
            None,
        )
    }
}

/// One-click Gravity-Turn Ascent Autopilot for reproducible launchpad-to-orbit insertion.
/// Uses closed-loop pitch schedule + automatic staging + apoapsis coast + circularization burn!
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct GravityTurnAutopilot {
    pub enabled: bool,
    pub target_orbit_alt_m: f64,
    pub phase: AscentPhase,
    pub heading_deg: f64, // 90 deg = due East (prograde equatorial launch bonus!)
    pub(crate) stage_cooldown_s: f64,
}

impl Default for GravityTurnAutopilot {
    fn default() -> Self {
        Self {
            enabled: false,
            target_orbit_alt_m: 135_000.0,
            phase: AscentPhase::Standby,
            heading_deg: 90.0,
            stage_cooldown_s: 0.0,
        }
    }
}

impl GravityTurnAutopilot {
    pub fn reset(&mut self) {
        self.phase = AscentPhase::Standby;
        self.stage_cooldown_s = 0.0;
    }

    #[allow(clippy::too_many_arguments)]
    pub fn update(
        &mut self,
        dt: f64,
        sas_pid: &SasPid,
        pos_world: DVec3,
        vel_orbit_world: DVec3,
        vel_surface_world: DVec3,
        rot_body_to_world: DQuat,
        ang_vel_body: DVec3,
        altitude_m: f64,
        atmo_max_alt_m: f64,
        mu: f64,
        body_radius_m: f64,
        orbit: &KeplerianElements,
        has_burning_engines: bool,
        active_engines_depleted: bool,
        has_next_stage: bool,
        next_stage_is_recovery_only: bool,
        current_accel_m_s2: f64,
        dynamic_pressure_pa: f64,
    ) -> ControlCommand {
        if !self.enabled {
            return ControlCommand::default();
        }
        self.stage_cooldown_s = (self.stage_cooldown_s - dt).max(0.0);

        let up = pos_world.normalize_or(DVec3::X);
        // Right-handed spin around +Y: east = +Y × up
        let east = DVec3::Y.cross(up).normalize_or(DVec3::NEG_Z);
        let north = up.cross(east).normalize_or(DVec3::Y);
        let hdg_rad = self.heading_deg.to_radians();
        let downrange = (north * hdg_rad.cos() + east * hdg_rad.sin()).normalize();

        let mut cmd = ControlCommand::default();

        // Ignition & auto-staging (never fire final parachute recovery stage during ascent!)
        if self.phase != AscentPhase::OrbitAchieved && self.stage_cooldown_s <= 0.0 && has_next_stage && !next_stage_is_recovery_only {
            if !has_burning_engines && (self.phase == AscentPhase::Standby || active_engines_depleted) {
                cmd.request_stage = true;
                self.stage_cooldown_s = 0.6;
            }
        }

        let safe_min_alt = (atmo_max_alt_m + 5_000.0).max(15_000.0);
        let target_eff = self.target_orbit_alt_m.max(safe_min_alt + 2_000.0);
        let pe_target = (target_eff - 12_000.0).max(safe_min_alt);

        // Phase transitions
        match self.phase {
            AscentPhase::Standby => {
                self.phase = AscentPhase::VerticalClimb;
            }
            AscentPhase::VerticalClimb => {
                if altitude_m > 1200.0 || vel_surface_world.length() > 90.0 {
                    self.phase = AscentPhase::GravityTurn;
                }
            }
            AscentPhase::GravityTurn => {
                if orbit.valid && orbit.apoapsis_alt_m >= target_eff {
                    self.phase = AscentPhase::CoastToApoapsis;
                }
            }
            AscentPhase::CoastToApoapsis => {
                // If atmospheric drag pulled apoapsis down while still inside atmosphere, give a gentle boost
                if altitude_m < atmo_max_alt_m && orbit.apoapsis_alt_m < target_eff - 2_000.0 {
                    self.phase = AscentPhase::GravityTurn;
                } else if altitude_m > atmo_max_alt_m * 0.92 {
                    // Estimate circularization burn time
                    let r_ap = body_radius_m + orbit.apoapsis_alt_m.max(altitude_m);
                    let v_circ = (mu / r_ap).sqrt();
                    let v_ap = if orbit.semi_major_axis_m > 0.0 && !orbit.is_hyperbolic {
                        (mu * (2.0 / r_ap - 1.0 / orbit.semi_major_axis_m)).max(0.0).sqrt()
                    } else {
                        vel_orbit_world.length()
                    };
                    let dv_needed = (v_circ - v_ap).max(0.0);
                    let est_accel = current_accel_m_s2.max(12.0);
                    let half_burn = 0.55 * (dv_needed / est_accel);
                    let lead_time = half_burn.clamp(12.0, 55.0);
                    if orbit.time_to_apoapsis_s <= lead_time || orbit.time_to_apoapsis_s > orbit.period_s * 0.85 {
                        self.phase = AscentPhase::Circularize;
                    }
                }
            }
            AscentPhase::Circularize => {
                if orbit.valid
                    && !orbit.is_hyperbolic
                    && orbit.periapsis_alt_m >= pe_target
                    && (orbit.eccentricity < 0.02 || orbit.apoapsis_alt_m >= target_eff + 8_000.0)
                {
                    self.phase = AscentPhase::OrbitAchieved;
                }
            }
            AscentPhase::OrbitAchieved => {}
        }

        // Compute steering direction & throttle per phase
        let (target_dir, throttle) = match self.phase {
            AscentPhase::Standby | AscentPhase::VerticalClimb => (up, 1.0),
            AscentPhase::GravityTurn => {
                // Smooth power-law pitchover from 90° (vertical) at 1.2 km to ~5° at 62 km
                let h_norm = ((altitude_m - 1200.0) / 60_000.0).clamp(0.0, 1.0);
                let pitch_deg = 90.0 * (1.0 - h_norm.powf(0.62));
                let pitch_rad = pitch_deg.clamp(4.0, 90.0).to_radians();
                let mut desired = (up * pitch_rad.sin() + downrange * pitch_rad.cos()).normalize();

                // In dense atmosphere (high dynamic pressure), blend toward surface prograde to keep AoA small
                if dynamic_pressure_pa > 3000.0 && vel_surface_world.length() > 60.0 {
                    let srf_pro = vel_surface_world.normalize();
                    let blend = ((dynamic_pressure_pa - 3000.0) / 18_000.0).clamp(0.0, 0.55);
                    desired = (desired * (1.0 - blend) + srf_pro * blend).normalize();
                }

                // Softly throttle down right as Apoapsis nears target to prevent overshoot
                let ap_err = target_eff - orbit.apoapsis_alt_m;
                let thr = if ap_err < 12_000.0 {
                    (ap_err / 12_000.0).clamp(0.18, 1.0)
                } else {
                    1.0
                };
                (desired, thr)
            }
            AscentPhase::CoastToApoapsis => {
                // Point along horizontal prograde to be pre-aligned for circularization
                let horiz_vel = vel_orbit_world - up * vel_orbit_world.dot(up);
                let dir = if horiz_vel.length() > 10.0 {
                    horiz_vel.normalize()
                } else {
                    downrange
                };
                (dir, 0.0)
            }
            AscentPhase::Circularize => {
                // Burn along orbital horizontal prograde with gentle vertical rate damping so
                // periapsis rises cleanly without pushing apoapsis too high.
                let horiz_vel = vel_orbit_world - up * vel_orbit_world.dot(up);
                let pro_horiz = if horiz_vel.length() > 10.0 {
                    horiz_vel.normalize()
                } else {
                    downrange
                };
                let vr = vel_orbit_world.dot(up);
                // Small radial pitch bias to keep radial velocity near zero at apoapsis
                let pitch_bias = (-vr * 0.0022).clamp(-0.22, 0.22);
                let dir = (pro_horiz + up * pitch_bias).normalize();

                // Fine throttle taper as periapsis approaches circular target
                let r_now = pos_world.length();
                let v_circ = (mu / r_now).sqrt();
                let v_horiz = horiz_vel.length();
                let dv_left = (v_circ - v_horiz).max(0.0);

                if orbit.valid && !orbit.is_hyperbolic && orbit.periapsis_alt_m >= safe_min_alt && dv_left < 2.0 {
                    self.phase = AscentPhase::OrbitAchieved;
                    (dir, 0.0)
                } else {
                    // If we passed apoapsis or are close, burn proportional to remaining dV
                    let thr = if dv_left < 80.0 {
                        (dv_left / 80.0).clamp(0.08, 1.0)
                    } else {
                        1.0
                    };
                    (dir, thr)
                }
            }
            AscentPhase::OrbitAchieved => {
                let dir = if vel_orbit_world.length() > 10.0 {
                    vel_orbit_world.normalize()
                } else {
                    downrange
                };
                (dir, 0.0)
            }
        };

        cmd.torque_cmd_body = sas_pid.track_direction(rot_body_to_world, ang_vel_body, target_dir);
        cmd.desired_throttle = Some(throttle);
        cmd
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::world::SimWorld;
    use sim_data::GameCatalog;
    use std::path::PathBuf;

    fn test_data_dir() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .parent()
            .unwrap()
            .join("data")
    }

    #[test]
    fn target_85km_circularizes_cleanly_without_hyperbolic_runaway() {
        let catalog = GameCatalog::load_from_dir(test_data_dir()).expect("load catalog");
        let starter = catalog
            .vessels
            .get("orbital_starter")
            .expect("orbital_starter");
        let mut world =
            SimWorld::new_on_launchpad(catalog.clone(), starter).expect("new_on_launchpad");
        world.autopilot.enabled = true;
        world.autopilot.target_orbit_alt_m = 85_000.0;

        let dt = 1.0 / 60.0;
        let max_ticks = (900.0 / dt) as usize;
        let mut achieved = false;
        for _ in 0..max_ticks {
            world.step_physics_tick(dt);
            if world.autopilot.phase == AscentPhase::OrbitAchieved {
                achieved = true;
                break;
            }
        }

        assert!(
            achieved,
            "85 km autopilot must exit Circularize into OrbitAchieved (phase={:?}, Ap={:.1}km, Pe={:.1}km, ecc={:.4})",
            world.autopilot.phase,
            world.orbit.apoapsis_alt_m / 1000.0,
            world.orbit.periapsis_alt_m / 1000.0,
            world.orbit.eccentricity
        );
        assert!(world.orbit.valid && !world.orbit.is_hyperbolic);
        assert!(
            world.orbit.periapsis_alt_m >= 75_000.0,
            "85 km target orbit periapsis {:.1} km must clear atmosphere safely (>= 75 km)",
            world.orbit.periapsis_alt_m / 1000.0
        );
        assert!(
            world.orbit.apoapsis_alt_m < 140_000.0,
            "85 km target orbit apoapsis {:.1} km should not run away",
            world.orbit.apoapsis_alt_m / 1000.0
        );
        assert!(
            world.orbit.eccentricity < 0.05,
            "85 km orbit eccentricity {:.4} must stay low",
            world.orbit.eccentricity
        );
        assert!(
            world.vessel.throttle <= 1e-6,
            "Throttle must cut to 0 on OrbitAchieved, got {}",
            world.vessel.throttle
        );
    }
}
