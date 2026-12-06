use glam::DVec3;
use sim_data::KeplerianInit;

/// Live osculating Keplerian orbital elements in planet-centered inertial coordinates
/// (+Y = North pole, XZ = equatorial plane).
#[derive(Debug, Clone, Copy, Default)]
pub struct KeplerianElements {
    pub semi_major_axis_m: f64,
    pub eccentricity: f64,
    pub inclination_rad: f64,
    pub lan_rad: f64,
    pub arg_periapsis_rad: f64,
    pub true_anomaly_rad: f64,
    pub apoapsis_radius_m: f64,
    pub periapsis_radius_m: f64,
    pub apoapsis_alt_m: f64,
    pub periapsis_alt_m: f64,
    pub period_s: f64,
    pub time_to_apoapsis_s: f64,
    pub time_to_periapsis_s: f64,
    pub specific_energy_j_kg: f64,
    pub angular_momentum_mag: f64,
    pub is_hyperbolic: bool,
    pub valid: bool,
    /// Perifocal unit basis in inertial world coordinates (`p_hat` toward periapsis, `q_hat` 90 deg prograde).
    pub p_hat: DVec3,
    pub q_hat: DVec3,
    pub h_hat: DVec3,
    pub semi_latus_rectum_m: f64,
}

#[derive(Debug, Clone, Copy)]
pub struct OrbitPoint {
    pub pos_m: DVec3,
    pub true_anomaly_rad: f64,
}

impl KeplerianElements {
    /// Compute exact osculating Keplerian elements from planet-centered inertial `(r, v)`.
    pub fn from_state(pos: DVec3, vel: DVec3, mu: f64, body_radius_m: f64) -> Self {
        let r = pos.length();
        let v_sq = vel.length_squared();
        if r < 1.0 || mu <= 0.0 || !r.is_finite() || !v_sq.is_finite() {
            return Self::default();
        }

        let h_vec = pos.cross(vel);
        let h_mag = h_vec.length();
        let specific_energy = 0.5 * v_sq - mu / r;

        // Degenerate nearly-radial trajectory (e.g. straight up on launchpad)
        if h_mag < 1e-3 {
            let max_r = if specific_energy < -1e-6 {
                -mu / specific_energy
            } else {
                r
            };
            return Self {
                apoapsis_radius_m: max_r.max(r),
                periapsis_radius_m: 0.0,
                apoapsis_alt_m: (max_r.max(r) - body_radius_m),
                periapsis_alt_m: -body_radius_m,
                specific_energy_j_kg: specific_energy,
                angular_momentum_mag: h_mag,
                valid: false,
                ..Self::default()
            };
        }

        let h_hat = h_vec / h_mag;
        // Eccentricity vector: e = (v × h)/mu - r_hat
        let e_vec = vel.cross(h_vec) / mu - pos / r;
        let ecc = e_vec.length();
        let p_semi = (h_mag * h_mag) / mu;

        // Perifocal basis
        let (p_hat, q_hat) = if ecc > 1e-7 {
            let p = e_vec / ecc;
            let q = h_hat.cross(p).normalize();
            (p, q)
        } else {
            // Circular orbit: choose p_hat along current radial direction
            let p = pos / r;
            let q = h_hat.cross(p).normalize();
            (p, q)
        };

        // Inclination relative to equatorial plane (pole = +Y)
        let pole = DVec3::Y;
        let inclination_rad = h_hat.y.clamp(-1.0, 1.0).acos();

        // Node vector: n = pole × h
        let n_vec = pole.cross(h_vec);
        let n_mag = n_vec.length();
        let lan_rad = if n_mag > 1e-7 {
            // Right-handed around +Y: +X -> -Z is prograde; use atan2(-n.z, n.x)
            let mut lan = (-n_vec.z).atan2(n_vec.x);
            if lan < 0.0 {
                lan += std::f64::consts::TAU;
            }
            lan
        } else {
            0.0
        };

        let arg_periapsis_rad = if n_mag > 1e-7 && ecc > 1e-7 {
            let n_hat = n_vec / n_mag;
            let cos_w = n_hat.dot(p_hat).clamp(-1.0, 1.0);
            let mut w = cos_w.acos();
            if p_hat.y < 0.0 {
                w = std::f64::consts::TAU - w;
            }
            w
        } else {
            0.0
        };

        // True anomaly in [0, 2pi)
        let cos_nu = (pos.dot(p_hat) / r).clamp(-1.0, 1.0);
        let sin_nu = pos.dot(q_hat) / r;
        let mut true_anomaly_rad = sin_nu.atan2(cos_nu);
        if true_anomaly_rad < 0.0 {
            true_anomaly_rad += std::f64::consts::TAU;
        }

        let is_hyperbolic = ecc >= 0.999999 || specific_energy >= 0.0;
        let semi_major_axis_m = if specific_energy.abs() > 1e-9 {
            -mu / (2.0 * specific_energy)
        } else {
            f64::INFINITY
        };

        let periapsis_radius_m = p_semi / (1.0 + ecc);
        let apoapsis_radius_m = if !is_hyperbolic {
            p_semi / (1.0 - ecc)
        } else {
            f64::INFINITY
        };

        let (period_s, time_to_apoapsis_s, time_to_periapsis_s) = if !is_hyperbolic && semi_major_axis_m > 0.0 {
            let period = std::f64::consts::TAU * (semi_major_axis_m.powi(3) / mu).sqrt();
            let mean_motion = std::f64::consts::TAU / period;
            let e_anom = true_to_eccentric_anomaly(true_anomaly_rad, ecc);
            let mut m_anom = e_anom - ecc * e_anom.sin();
            if m_anom < 0.0 {
                m_anom += std::f64::consts::TAU;
            }
            let t_since_pe = m_anom / mean_motion;
            let t_to_pe = (period - t_since_pe).rem_euclid(period);
            let half_p = 0.5 * period;
            let t_to_ap = if t_since_pe <= half_p {
                half_p - t_since_pe
            } else {
                period - t_since_pe + half_p
            };
            (period, t_to_ap, t_to_pe)
        } else {
            (f64::INFINITY, f64::INFINITY, f64::INFINITY)
        };

        Self {
            semi_major_axis_m,
            eccentricity: ecc,
            inclination_rad,
            lan_rad,
            arg_periapsis_rad,
            true_anomaly_rad,
            apoapsis_radius_m,
            periapsis_radius_m,
            apoapsis_alt_m: apoapsis_radius_m - body_radius_m,
            periapsis_alt_m: periapsis_radius_m - body_radius_m,
            period_s,
            time_to_apoapsis_s,
            time_to_periapsis_s,
            specific_energy_j_kg: specific_energy,
            angular_momentum_mag: h_mag,
            is_hyperbolic,
            valid: true,
            p_hat,
            q_hat,
            h_hat,
            semi_latus_rectum_m: p_semi,
        }
    }

    /// Analytical position at apoapsis (only finite for elliptical orbits).
    pub fn apoapsis_pos(&self) -> Option<DVec3> {
        if !self.valid || self.is_hyperbolic || !self.apoapsis_radius_m.is_finite() {
            return None;
        }
        Some(-self.p_hat * self.apoapsis_radius_m)
    }

    /// Analytical position at periapsis.
    pub fn periapsis_pos(&self) -> Option<DVec3> {
        if !self.valid || !self.periapsis_radius_m.is_finite() {
            return None;
        }
        Some(self.p_hat * self.periapsis_radius_m)
    }

    /// Sample `n_points` along the exact Keplerian ellipse or hyperbola for map rendering.
    pub fn sample_trajectory(&self, n_points: usize) -> Vec<OrbitPoint> {
        if !self.valid || n_points < 8 {
            return Vec::new();
        }
        let mut out = Vec::with_capacity(n_points + 1);
        if !self.is_hyperbolic {
            for i in 0..=n_points {
                let nu = std::f64::consts::TAU * (i as f64) / (n_points as f64);
                let r = self.semi_latus_rectum_m / (1.0 + self.eccentricity * nu.cos());
                let pos_m = self.p_hat * (r * nu.cos()) + self.q_hat * (r * nu.sin());
                out.push(OrbitPoint {
                    pos_m,
                    true_anomaly_rad: nu,
                });
            }
        } else {
            let max_nu = (-1.0 / self.eccentricity).clamp(-1.0, 1.0).acos() * 0.85;
            for i in 0..=n_points {
                let t = (i as f64) / (n_points as f64);
                let nu = -max_nu + 2.0 * max_nu * t;
                let denom = 1.0 + self.eccentricity * nu.cos();
                if denom > 1e-4 {
                    let r = self.semi_latus_rectum_m / denom;
                    let pos_m = self.p_hat * (r * nu.cos()) + self.q_hat * (r * nu.sin());
                    out.push(OrbitPoint {
                        pos_m,
                        true_anomaly_rad: nu,
                    });
                }
            }
        }
        out
    }

    /// Exact analytical two-body Kepler propagation by `dt` seconds (used for on-rails time warp
    /// `10x..10000x` with machine-precision energy & angular momentum conservation!).
    pub fn propagate_two_body(pos: DVec3, vel: DVec3, mu: f64, dt: f64) -> (DVec3, DVec3) {
        if dt.abs() < 1e-12 {
            return (pos, vel);
        }
        let elem = Self::from_state(pos, vel, mu, 0.0);
        if !elem.valid || elem.is_hyperbolic || elem.semi_major_axis_m <= 0.0 {
            // Fallback to sub-stepped RK4 for hyperbolic/degenerate trajectories
            return rk4_two_body_fallback(pos, vel, mu, dt);
        }

        let a = elem.semi_major_axis_m;
        let e = elem.eccentricity;
        let n = (mu / a.powi(3)).sqrt();

        let e0 = true_to_eccentric_anomaly(elem.true_anomaly_rad, e);
        let m0 = e0 - e * e0.sin();
        let m1 = (m0 + n * dt).rem_euclid(std::f64::consts::TAU);
        let e1 = solve_kepler_elliptic(m1, e);

        let cos_e = e1.cos();
        let sin_e = e1.sin();
        let sqrt_one_minus_e2 = (1.0 - e * e).max(0.0).sqrt();

        // Position in perifocal frame
        let x_pf = a * (cos_e - e);
        let y_pf = a * sqrt_one_minus_e2 * sin_e;

        // Velocity in perifocal frame
        let r1 = a * (1.0 - e * cos_e);
        let fac = (mu * a).sqrt() / r1.max(1e-6);
        let vx_pf = -fac * sin_e;
        let vy_pf = fac * sqrt_one_minus_e2 * cos_e;

        let new_pos = elem.p_hat * x_pf + elem.q_hat * y_pf;
        let new_vel = elem.p_hat * vx_pf + elem.q_hat * vy_pf;
        (new_pos, new_vel)
    }
}

/// Evaluate analytical position & velocity of a child body (e.g., Moon) at mission time `t_s`.
pub fn body_orbit_state_at(orbit: &KeplerianInit, parent_mu: f64, t_s: f64) -> (DVec3, DVec3) {
    let a = orbit.semi_major_axis_m;
    let e = orbit.eccentricity.clamp(0.0, 0.99);
    let inc = orbit.inclination_deg.to_radians();
    let lan = orbit.lan_deg.to_radians();
    let argp = orbit.arg_periapsis_deg.to_radians();
    let m0 = orbit.mean_anomaly_epoch_deg.to_radians();

    let n = (parent_mu / a.powi(3)).sqrt();
    let m = (m0 + n * t_s).rem_euclid(std::f64::consts::TAU);
    let ea = solve_kepler_elliptic(m, e);

    let cos_e = ea.cos();
    let sin_e = ea.sin();
    let sq = (1.0 - e * e).max(0.0).sqrt();
    let x_pf = a * (cos_e - e);
    let y_pf = a * sq * sin_e;

    let r = a * (1.0 - e * cos_e);
    let fac = (parent_mu * a).sqrt() / r.max(1.0);
    let vx_pf = -fac * sin_e;
    let vy_pf = fac * sq * cos_e;

    // Equatorial plane is XZ with +Y north pole; prograde rotation is +X -> -Z
    let rot = glam::DQuat::from_rotation_y(lan)
        * glam::DQuat::from_rotation_x(inc)
        * glam::DQuat::from_rotation_y(argp);
    // In orbital plane, p_hat = +X, q_hat = -Z (so p × q = +Y north pole!)
    let pos_local = DVec3::new(x_pf, 0.0, -y_pf);
    let vel_local = DVec3::new(vx_pf, 0.0, -vy_pf);
    (rot * pos_local, rot * vel_local)
}

#[inline]
pub fn true_to_eccentric_anomaly(nu: f64, e: f64) -> f64 {
    let half = 0.5 * nu;
    let factor = ((1.0 - e) / (1.0 + e)).max(0.0).sqrt();
    let mut ea = 2.0 * (factor * half.tan()).atan();
    if ea < 0.0 {
        ea += std::f64::consts::TAU;
    }
    ea
}

/// Solve Kepler's equation `M = E - e sin(E)` to `< 1e-13` rad via Newton-Raphson.
#[inline]
pub fn solve_kepler_elliptic(mean_anom: f64, ecc: f64) -> f64 {
    let m = mean_anom.rem_euclid(std::f64::consts::TAU);
    let mut ea = if ecc < 0.8 { m } else { std::f64::consts::PI };
    for _ in 0..12 {
        let f = ea - ecc * ea.sin() - m;
        let fp = 1.0 - ecc * ea.cos();
        let delta = f / fp;
        ea -= delta;
        if delta.abs() < 1e-13 {
            break;
        }
    }
    ea
}

fn rk4_two_body_fallback(mut pos: DVec3, mut vel: DVec3, mu: f64, dt: f64) -> (DVec3, DVec3) {
    let steps = ((dt.abs() / 0.5).ceil() as usize).clamp(1, 256);
    let h = dt / (steps as f64);
    let acc = |p: DVec3| -> DVec3 {
        let r2 = p.length_squared().max(1.0);
        -mu / (r2 * r2.sqrt()) * p
    };
    for _ in 0..steps {
        let k1_v = acc(pos);
        let k1_r = vel;
        let k2_v = acc(pos + 0.5 * h * k1_r);
        let k2_r = vel + 0.5 * h * k1_v;
        let k3_v = acc(pos + 0.5 * h * k2_r);
        let k3_r = vel + 0.5 * h * k2_v;
        let k4_v = acc(pos + h * k3_r);
        let k4_r = vel + h * k3_v;
        pos += (h / 6.0) * (k1_r + 2.0 * k2_r + 2.0 * k3_r + k4_r);
        vel += (h / 6.0) * (k1_v + 2.0 * k2_v + 2.0 * k3_v + k4_v);
    }
    (pos, vel)
}
