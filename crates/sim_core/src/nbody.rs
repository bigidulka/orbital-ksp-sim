//! Symplectic 4th-order Yoshida N-body integrator, exact Lagrange points (`L1`, `L2`, `L4`, `L5`),
//! and closed-loop propulsive landing ("Suicide Burn" / hover-slam) guidance solver.
//!
//! All coordinates are in the primary-body-centered inertial frame (`f64` meters, `+Y` North pole,
//! `XZ` equatorial plane, prograde rotation `+X -> -Z`).

use crate::orbit::body_orbit_state_at;
use crate::world::gravity_accel;
use glam::DVec3;
use sim_data::{BodyDef, GameCatalog};

/// Exact 4th-order Yoshida / Forest-Ruth symplectic splitting constants:
/// - `CBRT_2 = 2^(1/3)`
/// - `W1 = 1 / (2 - 2^(1/3))`
/// - `W0 = -2^(1/3) / (2 - 2^(1/3))`
/// - `C1 = C4 = W1 / 2`, `C2 = C3 = (W0 + W1) / 2`
/// - `D1 = D3 = W1`, `D2 = W0`
const CBRT_2: f64 = 1.259_921_049_894_873_2; // 2^(1/3)
const W1: f64 = 1.0 / (2.0 - CBRT_2);
const W0: f64 = -CBRT_2 / (2.0 - CBRT_2);

const C1: f64 = 0.5 * W1;
const C2: f64 = 0.5 * (W0 + W1);
const C3: f64 = C2;
const C4: f64 = C1;

const D1: f64 = W1;
const D2: f64 = W0;
const D3: f64 = W1;

/// Safety margin factor on stopping distance for propulsive landing ignition (12%).
const SUICIDE_BURN_MARGIN: f64 = 1.12;
/// Target gentle touchdown descent speed (m/s).
const TARGET_TOUCHDOWN_SPEED_M_S: f64 = 1.5;

/// Inertial positions of the `L1`, `L2`, `L4`, and `L5` Lagrange points for a primary + moon pair,
/// expressed in the primary-body-centered inertial frame (meters).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LagrangePoints {
    /// Inner collinear Lagrange point between `primary` and `moon`.
    pub l1: DVec3,
    /// Outer collinear Lagrange point beyond `moon`.
    pub l2: DVec3,
    /// Leading equilateral (Trojan) Lagrange point, +60 deg ahead of `moon` in its orbital plane.
    pub l4: DVec3,
    /// Trailing equilateral (Trojan) Lagrange point, -60 deg behind `moon` in its orbital plane.
    pub l5: DVec3,
}

/// Output of the propulsive landing ("Suicide Burn" / hover-slam) guidance solver.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SuicideBurnGuidance {
    /// Whether the main landing engine should be ignited right now.
    pub should_ignite: bool,
    /// Closed-loop throttle command in `0.0..=1.0`.
    pub target_throttle: f64,
    /// Estimated ballistic time to surface impact (seconds, `f64::INFINITY` if ascending).
    pub time_to_impact_s: f64,
    /// Required stopping distance including the 12% safety margin (meters).
    pub burn_distance_m: f64,
    /// Current altitude above ground level passed into the solver (meters).
    pub altitude_agl_m: f64,
}

/// Evaluate exact multi-body gravitational acceleration (m/s^2) in the primary-body-centered
/// inertial frame at mission time `t_s`.
///
/// Includes:
/// 1. Central `primary` inverse-square gravity + `J2` oblateness perturbation.
/// 2. All child bodies orbiting `primary` (via `body_orbit_state_at`), including both the direct
///    pull `mu_m * (r_m - r) / |r_m - r|^3` AND the indirect non-inertial frame acceleration
///    `-mu_m * r_m / |r_m|^3` (exact restricted N-body equations in a primary-centered frame).
/// 3. If `primary` itself has a parent body in `catalog`, includes that parent's direct + indirect
///    tidal perturbation so multi-body physics remains accurate inside a moon's SOI as well.
pub fn nbody_gravity_accel(
    pos_primary_m: DVec3,
    t_s: f64,
    primary: &BodyDef,
    catalog: &GameCatalog,
) -> DVec3 {
    // 1. Central primary body gravity + J2 oblateness
    let mut acc = gravity_accel(pos_primary_m, primary.mu_m3_s2, primary.radius_m, primary.j2);

    // 2. Perturbations from all child bodies orbiting `primary`
    for body in catalog.bodies.values() {
        if body.id == primary.id {
            continue;
        }
        if body.parent_id.as_deref() == Some(primary.id.as_str()) {
            if let Some(orbit) = &body.orbit {
                let (r_m, _) = body_orbit_state_at(orbit, primary.mu_m3_s2, t_s);
                acc += third_body_accel(pos_primary_m, r_m, body.mu_m3_s2);
            }
        }
    }

    // 3. If `primary` is itself a child body, include its parent's direct + indirect tidal pull
    if let (Some(parent_id), Some(primary_orbit)) = (&primary.parent_id, &primary.orbit) {
        if let Some(parent) = catalog.body(parent_id) {
            // `primary` sits at `r_primary_rel_parent` relative to `parent`, so in `primary`'s
            // frame the parent sits at `r_parent = -r_primary_rel_parent`.
            let (r_primary_rel_parent, _) =
                body_orbit_state_at(primary_orbit, parent.mu_m3_s2, t_s);
            let r_parent = -r_primary_rel_parent;
            acc += third_body_accel(pos_primary_m, r_parent, parent.mu_m3_s2);
        }
    }

    acc
}

/// Direct + indirect third-body gravitational acceleration in a primary-centered frame:
/// `a_3b = mu_k * ( (r_k - r) / |r_k - r|^3 - r_k / |r_k|^3 )`.
#[inline]
fn third_body_accel(pos: DVec3, body_pos: DVec3, body_mu: f64) -> DVec3 {
    let diff = body_pos - pos;
    let d2 = diff.length_squared().max(1.0);
    let direct = body_mu / (d2 * d2.sqrt()) * diff;

    let rm2 = body_pos.length_squared().max(1.0);
    let indirect = -body_mu / (rm2 * rm2.sqrt()) * body_pos;

    direct + indirect
}

/// Advance `(pos, vel)` by `dt` seconds using the 4th-order symplectic Yoshida (Forest-Ruth)
/// drift-kick-drift-kick-drift-kick-drift splitting in the primary-body inertial frame.
///
/// The time `t_s` is advanced cleanly across the 4 drift sub-steps (`c1, c2, c3, c4`) so
/// time-dependent perturbing bodies (e.g. `selene`) are evaluated at the exact sub-step epochs.
/// `non_grav_accel` (thrust, RCS, drag) is treated as constant across `dt`.
pub fn step_yoshida4_nbody(
    pos: DVec3,
    vel: DVec3,
    non_grav_accel: DVec3,
    t_s: f64,
    dt: f64,
    primary: &BodyDef,
    catalog: &GameCatalog,
) -> (DVec3, DVec3) {
    if dt.abs() < 1e-15 {
        return (pos, vel);
    }

    // Drift 1
    let mut r = pos + (C1 * dt) * vel;
    let t1 = t_s + C1 * dt;

    // Kick 1
    let a1 = nbody_gravity_accel(r, t1, primary, catalog) + non_grav_accel;
    let mut v = vel + (D1 * dt) * a1;

    // Drift 2
    r += (C2 * dt) * v;
    let t2 = t1 + C2 * dt;

    // Kick 2
    let a2 = nbody_gravity_accel(r, t2, primary, catalog) + non_grav_accel;
    v += (D2 * dt) * a2;

    // Drift 3
    r += (C3 * dt) * v;
    let t3 = t2 + C3 * dt;

    // Kick 3
    let a3 = nbody_gravity_accel(r, t3, primary, catalog) + non_grav_accel;
    v += (D3 * dt) * a3;

    // Drift 4
    r += (C4 * dt) * v;

    (r, v)
}

/// Compute exact primary-centered inertial positions of `L1`, `L2`, `L4`, and `L5` for a
/// `(primary, moon)` pair at mission time `t_s`.
///
/// Returns `None` if `moon` has no orbit, has invalid gravitational parameters, or its instantaneous
/// orbital state is degenerate.
///
/// - `L1` and `L2` solve the exact collinear restricted 3-body quintic equation via Newton-Raphson
///   using the instantaneous primary-to-moon separation `R = |r_m|` and mass ratio
///   `q = mu_moon / (mu_primary + mu_moon)`.
/// - `L4` and `L5` sit at exact `+60 deg` (leading) and `-60 deg` (trailing) from `r_m` in the
///   moon's instantaneous orbital plane (`h_hat = normalize(r_m × v_m)`).
pub fn compute_lagrange_l1_l2_l4_l5(
    primary: &BodyDef,
    moon: &BodyDef,
    t_s: f64,
) -> Option<LagrangePoints> {
    let orbit = moon.orbit.as_ref()?;
    if primary.mu_m3_s2 <= 0.0 || moon.mu_m3_s2 <= 0.0 {
        return None;
    }

    let (r_m, v_m) = body_orbit_state_at(orbit, primary.mu_m3_s2, t_s);
    let dist = r_m.length();
    if !dist.is_finite() || dist <= 1.0 {
        return None;
    }

    let h_vec = r_m.cross(v_m);
    let h_mag = h_vec.length();
    if !h_mag.is_finite() || h_mag <= 1e-6 {
        return None;
    }

    let r_hat = r_m / dist;
    let h_hat = h_vec / h_mag;
    // In-plane unit vector 90 deg ahead of `r_hat` along the moon's prograde orbital motion
    let t_hat = h_hat.cross(r_hat).normalize();

    let mu_ratio = moon.mu_m3_s2 / (primary.mu_m3_s2 + moon.mu_m3_s2);
    let gamma_1 = solve_collinear_l1(mu_ratio);
    let gamma_2 = solve_collinear_l2(mu_ratio);

    let l1 = r_hat * (dist * (1.0 - gamma_1));
    let l2 = r_hat * (dist * (1.0 + gamma_2));

    let cos60 = 0.5;
    let sin60 = 0.5 * 3.0_f64.sqrt();
    let l4 = (r_hat * cos60 + t_hat * sin60) * dist;
    let l5 = (r_hat * cos60 - t_hat * sin60) * dist;

    Some(LagrangePoints { l1, l2, l4, l5 })
}

/// Solve the exact dimensionless `L1` collinear equation for `gamma = d(moon, L1) / R in (0, 1)`:
/// `(1 - mu) / (1 - gamma)^2 - mu / gamma^2 - (1 - gamma - mu) = 0`.
fn solve_collinear_l1(mu: f64) -> f64 {
    let mut g = (mu / 3.0).cbrt().clamp(1e-6, 0.99);
    for _ in 0..32 {
        let one_minus_g = 1.0 - g;
        let f = (1.0 - mu) / (one_minus_g * one_minus_g)
            - mu / (g * g)
            - (one_minus_g - mu);
        let df = 2.0 * (1.0 - mu) / (one_minus_g * one_minus_g * one_minus_g)
            + 2.0 * mu / (g * g * g)
            + 1.0;
        let step = f / df;
        g = (g - step).clamp(1e-9, 1.0 - 1e-9);
        if step.abs() < 1e-14 {
            break;
        }
    }
    g
}

/// Solve the exact dimensionless `L2` collinear equation for `gamma = d(moon, L2) / R > 0`:
/// `(1 - mu) / (1 + gamma)^2 + mu / gamma^2 - (1 + gamma - mu) = 0`.
fn solve_collinear_l2(mu: f64) -> f64 {
    let mut g = (mu / 3.0).cbrt().clamp(1e-6, 1.0);
    for _ in 0..32 {
        let one_plus_g = 1.0 + g;
        let f = (1.0 - mu) / (one_plus_g * one_plus_g)
            + mu / (g * g)
            - (one_plus_g - mu);
        let df = -2.0 * (1.0 - mu) / (one_plus_g * one_plus_g * one_plus_g)
            - 2.0 * mu / (g * g * g)
            - 1.0;
        let step = f / df;
        g = (g - step).max(1e-9);
        if step.abs() < 1e-14 {
            break;
        }
    }
    g
}

/// Closed-loop propulsive booster / lunar lander "Suicide Burn" (hover-slam) guidance solver.
///
/// Sign convention matches `FlightTelemetry::vertical_speed_m_s`:
/// - `vertical_speed_m_s < 0.0` means descending toward the surface.
/// - `surface_speed_m_s >= 0.0` is total surface-relative speed magnitude (including horizontal).
/// - `max_accel_m_s2` is maximum available thrust-to-mass acceleration (`F_max / m`).
/// - `local_g_m_s2` is local gravitational acceleration (`mu / r^2 > 0`).
///
/// Computes exact stopping distance `d_stop = v_desc^2 / (2 * (a_max - g))` with a 12% safety
/// margin (`SUICIDE_BURN_MARGIN`), then outputs closed-loop throttle `0.0..=1.0` to bring the
/// vehicle smoothly to a `~1.5 m/s` touchdown.
pub fn compute_suicide_burn(
    altitude_agl_m: f64,
    vertical_speed_m_s: f64,
    surface_speed_m_s: f64,
    max_accel_m_s2: f64,
    local_g_m_s2: f64,
) -> SuicideBurnGuidance {
    let alt = altitude_agl_m.max(0.0);
    let g = local_g_m_s2.max(0.0);
    let a_max = max_accel_m_s2.max(0.0);
    let v_down = (-vertical_speed_m_s).max(0.0);
    let v_surf = surface_speed_m_s.max(v_down);

    // Ballistic time to impact: solve alt = v_down * t + 0.5 * g * t^2
    let time_to_impact_s = if alt <= 1e-6 {
        0.0
    } else if g > 1e-6 {
        // Works both when descending (v_down > 0) and when ascending (vertical_speed_m_s > 0)
        // since h(t) = alt + v_z * t - 0.5 * g * t^2 = 0 => t = (v_z + sqrt(v_z^2 + 2*g*alt)) / g
        let vz = vertical_speed_m_s;
        let disc = (vz * vz + 2.0 * g * alt).max(0.0);
        (vz + disc.sqrt()) / g
    } else if v_down > 1e-6 {
        alt / v_down
    } else {
        f64::INFINITY
    };

    // Not descending meaningfully or already touched down gently
    if v_down < 0.05 && v_surf < 1.0 {
        return SuicideBurnGuidance {
            should_ignite: false,
            target_throttle: 0.0,
            time_to_impact_s,
            burn_distance_m: 0.0,
            altitude_agl_m: alt,
        };
    }

    // Effective descent speed incorporates horizontal velocity when braking near the ground
    let v_eff = v_down.hypot((v_surf * v_surf - v_down * v_down).max(0.0).sqrt() * 0.5);
    let net_max_decel = a_max - g;

    // Cannot hover or decelerate (TWR <= 1): command emergency full throttle once descending
    if net_max_decel <= 1e-3 {
        let should_ignite = v_down > TARGET_TOUCHDOWN_SPEED_M_S && alt > 0.1;
        return SuicideBurnGuidance {
            should_ignite,
            target_throttle: if should_ignite && a_max > 1e-6 { 1.0 } else { 0.0 },
            time_to_impact_s,
            burn_distance_m: f64::INFINITY,
            altitude_agl_m: alt,
        };
    }

    // Exact stopping distance with 12% safety margin (target stopping down to TARGET_TOUCHDOWN_SPEED_M_S)
    let v_excess_sq = (v_eff * v_eff - TARGET_TOUCHDOWN_SPEED_M_S * TARGET_TOUCHDOWN_SPEED_M_S).max(0.0);
    let burn_distance_m = SUICIDE_BURN_MARGIN * v_excess_sq / (2.0 * net_max_decel);

    // Terminal soft-touchdown zone: hold a gentle ~1.5 m/s vertical descent rate down to the ground
    if alt <= 30.0 && v_down > 0.0 {
        let h_term = (alt - 3.0).max(0.0);
        let desired_v_down =
            (TARGET_TOUCHDOWN_SPEED_M_S * TARGET_TOUCHDOWN_SPEED_M_S
                + 2.0 * 0.45 * net_max_decel * h_term)
                .sqrt();
        // Feedforward deceleration to follow the terminal glide slope + proportional velocity trim
        let a_ff = if h_term > 0.5 && v_down > TARGET_TOUCHDOWN_SPEED_M_S {
            ((v_down * v_down - TARGET_TOUCHDOWN_SPEED_M_S * TARGET_TOUCHDOWN_SPEED_M_S)
                / (2.0 * h_term))
                .min(net_max_decel)
        } else {
            0.0
        };
        let kp = 2.0;
        let a_cmd = g + a_ff.max(0.0) + kp * (v_down - desired_v_down);
        let throttle = (a_cmd / a_max).clamp(0.0, 1.0);
        let should_ignite = alt > 0.15 && (throttle > 0.02 || v_down > TARGET_TOUCHDOWN_SPEED_M_S);
        return SuicideBurnGuidance {
            should_ignite,
            target_throttle: if should_ignite { throttle } else { 0.0 },
            time_to_impact_s,
            burn_distance_m,
            altitude_agl_m: alt,
        };
    }

    // Coast until altitude reaches the margined stopping distance (or near-zero margin)
    if alt > burn_distance_m || vertical_speed_m_s >= 0.0 {
        return SuicideBurnGuidance {
            should_ignite: false,
            target_throttle: 0.0,
            time_to_impact_s,
            burn_distance_m,
            altitude_agl_m: alt,
        };
    }

    // Active suicide burn closed-loop deceleration law:
    // Required net deceleration to reach TARGET_TOUCHDOWN_SPEED_M_S at alt = 3.0 m:
    //   a_net_req = (v_eff^2 - v_td^2) / (2 * h_rem)
    // Plus a small proportional velocity-profile correction for smooth asymptotic convergence.
    let h_rem = (alt - 3.0).max(0.5);
    let a_net_req = v_excess_sq / (2.0 * h_rem);
    let v_ref = (TARGET_TOUCHDOWN_SPEED_M_S * TARGET_TOUCHDOWN_SPEED_M_S
        + 2.0 * (net_max_decel / SUICIDE_BURN_MARGIN) * h_rem)
        .sqrt();
    let a_cmd = g + a_net_req + 0.8 * (v_down - v_ref);
    let target_throttle = (a_cmd / a_max).clamp(0.0, 1.0);

    SuicideBurnGuidance {
        should_ignite: target_throttle > 0.01,
        target_throttle,
        time_to_impact_s,
        burn_distance_m,
        altitude_agl_m: alt,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use sim_data::KeplerianInit;
    use std::collections::BTreeMap;
    use std::path::PathBuf;

    fn make_body(
        id: &str,
        radius_m: f64,
        mu_m3_s2: f64,
        j2: f64,
        parent_id: Option<&str>,
        orbit: Option<KeplerianInit>,
    ) -> BodyDef {
        BodyDef {
            id: id.into(),
            name: id.into(),
            radius_m,
            mu_m3_s2,
            j2,
            rotation_period_s: 21_600.0,
            surface_color: [0.2, 0.4, 0.7],
            land_color: [0.3, 0.5, 0.3],
            atmo_color: [0.0, 0.0, 0.0],
            parent_id: parent_id.map(str::to_string),
            orbit,
            launch_site: None,
            atmosphere: None,
            terrain: None,
        }
    }

    fn make_catalog(bodies: Vec<BodyDef>) -> GameCatalog {
        let mut map = BTreeMap::new();
        for b in bodies {
            map.insert(b.id.clone(), b);
        }
        GameCatalog {
            data_root: PathBuf::new(),
            resources: BTreeMap::new(),
            bodies: map,
            parts: BTreeMap::new(),
            vessels: BTreeMap::new(),
            revision: 1,
        }
    }

    fn terran_selene_catalog(selene_ecc: f64, selene_inc_deg: f64, terran_j2: f64) -> GameCatalog {
        let terran = make_body("terran", 600_000.0, 3.5316e12, terran_j2, None, None);
        let selene = make_body(
            "selene",
            200_000.0,
            6.5138e10,
            0.0,
            Some("terran"),
            Some(KeplerianInit {
                semi_major_axis_m: 12_000_000.0,
                eccentricity: selene_ecc,
                inclination_deg: selene_inc_deg,
                lan_deg: 30.0,
                arg_periapsis_deg: 0.0,
                mean_anomaly_epoch_deg: 45.0,
            }),
        );
        make_catalog(vec![terran, selene])
    }

    #[test]
    fn yoshida4_conserves_two_body_energy_over_ten_orbits() {
        // Pure two-body central force (j2 = 0, no child bodies) on an eccentric orbit (e = 0.25)
        let terran = make_body("terran", 600_000.0, 3.5316e12, 0.0, None, None);
        let catalog = make_catalog(vec![terran.clone()]);

        let r_p = 750_000.0;
        let ecc = 0.25;
        let a = r_p / (1.0 - ecc);
        let mu = terran.mu_m3_s2;
        let v_p = (mu * (1.0 + ecc) / r_p).sqrt();
        let period = std::f64::consts::TAU * (a.powi(3) / mu).sqrt();

        let mut pos = DVec3::new(r_p, 0.0, 0.0);
        let mut vel = DVec3::new(0.0, 0.0, -v_p);

        let energy = |p: DVec3, v: DVec3| 0.5 * v.length_squared() - mu / p.length();
        let e0 = energy(pos, vel);

        let total_time = 10.0 * period;
        let steps = 20_000usize;
        let dt = total_time / (steps as f64);

        let mut max_rel_err = 0.0_f64;
        for i in 0..steps {
            let t = (i as f64) * dt;
            (pos, vel) = step_yoshida4_nbody(pos, vel, DVec3::ZERO, t, dt, &terran, &catalog);
            let rel_err = ((energy(pos, vel) - e0) / e0).abs();
            if rel_err > max_rel_err {
                max_rel_err = rel_err;
            }
        }

        assert!(
            max_rel_err < 1e-9,
            "Yoshida 4 relative energy drift over 10 eccentric orbits was {max_rel_err:.3e}, expected < 1e-9"
        );
    }

    #[test]
    fn l4_trojan_stays_bounded_near_equilateral_equilibrium_over_5000s() {
        // Circular, planar restricted 3-body system (Terran + Selene) where L4 is linearly stable
        // since mu_s / (mu_t + mu_s) = 0.01811 < Routh critical value 0.03852!
        let catalog = terran_selene_catalog(0.0, 0.0, 0.0);
        let terran = catalog.body("terran").unwrap();
        let selene = catalog.body("selene").unwrap();
        let selene_orbit = selene.orbit.as_ref().unwrap();

        let lp0 = compute_lagrange_l1_l2_l4_l5(terran, selene, 0.0)
            .expect("Lagrange points should exist");
        let (r_m0, v_m0) = body_orbit_state_at(selene_orbit, terran.mu_m3_s2, 0.0);

        // Co-orbital velocity at L4: omega_vec × r_L4 where omega_vec = (r_m × v_m) / |r_m|^2
        let omega_vec = r_m0.cross(v_m0) / r_m0.length_squared();
        let mut pos = lp0.l4;
        let mut vel = omega_vec.cross(pos);

        let dt = 2.0;
        let steps = 2500usize; // 5000 s
        let mut max_drift_m = 0.0_f64;

        for i in 0..steps {
            let t = (i as f64) * dt;
            (pos, vel) = step_yoshida4_nbody(pos, vel, DVec3::ZERO, t, dt, terran, &catalog);

            let t_next = t + dt;
            let lp_now = compute_lagrange_l1_l2_l4_l5(terran, selene, t_next).unwrap();
            let drift = (pos - lp_now.l4).length();
            if drift > max_drift_m {
                max_drift_m = drift;
            }
        }

        // Because Selene's analytical orbit uses `parent_mu` (not `parent_mu + moon_mu`), the
        // angular rate differs by O(mu_ratio / 2) ~ 0.9%, causing a small bounded libration around L4.
        // Over 5000 s (~3.6% of an orbit) drift stays a tiny fraction of the 12,000 km orbit radius.
        assert!(
            max_drift_m < 250_000.0,
            "L4 Trojan drifted {max_drift_m:.1} m from instantaneous L4 over 5000 s (expected < 250 km)"
        );
    }

    #[test]
    fn l1_and_l2_lie_accurately_between_and_beyond_terran_and_selene() {
        // Real Terran + Selene parameters from data/bodies/solar_lite.toml
        let catalog = terran_selene_catalog(0.01, 2.5, 0.00108263);
        let terran = catalog.body("terran").unwrap();
        let selene = catalog.body("selene").unwrap();
        let selene_orbit = selene.orbit.as_ref().unwrap();

        let t = 12_345.0;
        let (r_m, _) = body_orbit_state_at(selene_orbit, terran.mu_m3_s2, t);
        let dist = r_m.length();
        let r_hat = r_m / dist;

        let lp = compute_lagrange_l1_l2_l4_l5(terran, selene, t)
            .expect("Lagrange points should compute for Terran-Selene");

        // Collinearity check
        let l1_dist = lp.l1.length();
        let l2_dist = lp.l2.length();
        assert!((lp.l1.normalize().dot(r_hat) - 1.0).abs() < 1e-12);
        assert!((lp.l2.normalize().dot(r_hat) - 1.0).abs() < 1e-12);

        // L1 strictly between Terran and Selene, L2 strictly beyond Selene
        assert!(l1_dist > 0.5 * dist && l1_dist < dist);
        assert!(l2_dist > dist && l2_dist < 1.5 * dist);

        // Exact force balance in the co-rotating frame around barycenter:
        // omega^2 * (r - r_bary) = mu_t / r^2 + sign * mu_s / (r - R)^2
        let mu_t = terran.mu_m3_s2;
        let mu_s = selene.mu_m3_s2;
        let omega2 = (mu_t + mu_s) / (dist * dist * dist);
        let r_bary = dist * mu_s / (mu_t + mu_s);

        // At L1 (r < dist): primary pulls inward, moon pulls outward
        let d_l1_moon = dist - l1_dist;
        let residual_l1 = (mu_t / (l1_dist * l1_dist) - mu_s / (d_l1_moon * d_l1_moon))
            - omega2 * (l1_dist - r_bary);
        assert!(
            residual_l1.abs() < 1e-11,
            "L1 rotating-frame force residual {residual_l1:.3e} too large"
        );

        // At L2 (r > dist): both primary and moon pull inward
        let d_l2_moon = l2_dist - dist;
        let residual_l2 = (mu_t / (l2_dist * l2_dist) + mu_s / (d_l2_moon * d_l2_moon))
            - omega2 * (l2_dist - r_bary);
        assert!(
            residual_l2.abs() < 1e-11,
            "L2 rotating-frame force residual {residual_l2:.3e} too large"
        );

        // Equilateral geometry check for L4 and L5: equidistant from both Terran and Selene
        assert!((lp.l4.length() - dist).abs() < 1e-6);
        assert!(((lp.l4 - r_m).length() - dist).abs() < 1e-6);
        assert!((lp.l5.length() - dist).abs() < 1e-6);
        assert!(((lp.l5 - r_m).length() - dist).abs() < 1e-6);
    }

    #[test]
    fn suicide_burn_lands_selene_lander_from_1500m_gently() {
        // Selene surface gravity: mu / R^2 = 6.5138e10 / 200_000^2 = 1.62845 m/s^2
        let g = 6.5138e10 / (200_000.0_f64 * 200_000.0_f64);
        let max_accel = 6.5; // TWR ~ 4.0 on Selene

        let mut alt = 1500.0_f64;
        let mut vz = -45.0_f64; // falling at 45 m/s from 1500 m AGL
        let dt = 0.02;
        let mut ignited_at_alt = None;

        for _ in 0..10_000 {
            if alt <= 0.0 {
                break;
            }
            let guidance = compute_suicide_burn(alt, vz, vz.abs(), max_accel, g);
            if guidance.should_ignite && ignited_at_alt.is_none() {
                ignited_at_alt = Some(alt);
            }
            let throttle = if guidance.should_ignite {
                guidance.target_throttle
            } else {
                0.0
            };
            let acc_z = throttle * max_accel - g;
            vz += acc_z * dt;
            alt += vz * dt;
        }

        let ign_alt = ignited_at_alt.expect("suicide burn should ignite before ground impact");
        assert!(
            ign_alt < 1200.0 && ign_alt > 150.0,
            "expected delayed suicide-burn ignition between 150m and 1200m, got {ign_alt:.1} m"
        );
        assert!(alt <= 0.0, "lander should have reached the surface, alt={alt:.2} m");
        let touchdown_speed = -vz;
        assert!(
            touchdown_speed > 0.0 && touchdown_speed < 2.5,
            "touchdown vertical speed was {touchdown_speed:.2} m/s, expected < 2.5 m/s"
        );
    }
}
