//! Maneuver node planning, Laplace Sphere of Influence (SOI) calculations,
//! and analytical patched-conics encounter prediction.
//!
//! All coordinates use the `sim_core` planet-centered inertial convention:
//! - Origin at the current primary body center (`f64` meters).
//! - `+Y` = North spin axis, `XZ` = equatorial plane, prograde motion `+X -> -Z`.

use crate::orbit::{body_orbit_state_at, KeplerianElements, OrbitPoint};
use crate::G0;
use glam::DVec3;
use serde::{Deserialize, Serialize};
use sim_data::{BodyDef, GameCatalog};

/// Default maximum lookahead window for patched-conics SOI scanning (seconds).
const MAX_SOI_SCAN_WINDOW_S: f64 = 180_000.0;
/// Number of coarse time intervals for SOI encounter scanning.
const SOI_COARSE_STEPS: usize = 120;
/// Root-finding convergence tolerance (seconds) for SOI boundary crossing.
const SOI_ROOT_TOL_S: f64 = 0.25;
/// Default number of sampled trajectory points for post-maneuver and child-body orbits.
const DEFAULT_TRAJECTORY_SAMPLES: usize = 128;

/// Exact Laplace Sphere of Influence radius:
/// `R_SOI = a * (mu_child / mu_parent)^(2/5)`.
///
/// Returns `f64::INFINITY` for root/home bodies with `body.orbit.is_none()`.
pub fn body_soi_radius_m(body: &BodyDef, parent: &BodyDef) -> f64 {
    let Some(orbit) = &body.orbit else {
        return f64::INFINITY;
    };
    if parent.mu_m3_s2 <= 0.0 || body.mu_m3_s2 <= 0.0 || orbit.semi_major_axis_m <= 0.0 {
        return 0.0;
    }
    orbit.semi_major_axis_m * (body.mu_m3_s2 / parent.mu_m3_s2).powf(0.4)
}

/// 6-axis impulsive maneuver node defined in the vessel's orbital RTN frame at `burn_time_s`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ManeuverNode {
    pub id: u64,
    pub body_id: String,
    /// Mission time (seconds) when the impulsive maneuver is centered.
    pub burn_time_s: f64,
    /// Delta-v components in the node's orbital RTN frame (m/s):
    /// prograde (`+vel`), normal (`+h_hat`), radial_out (`+prograde × h_hat`).
    pub dv_prograde_m_s: f64,
    pub dv_normal_m_s: f64,
    pub dv_radial_m_s: f64,
}

impl ManeuverNode {
    /// Total scalar delta-v magnitude (m/s): `sqrt(p^2 + n^2 + r^2)`.
    pub fn total_dv_m_s(&self) -> f64 {
        (self.dv_prograde_m_s * self.dv_prograde_m_s
            + self.dv_normal_m_s * self.dv_normal_m_s
            + self.dv_radial_m_s * self.dv_radial_m_s)
            .sqrt()
    }

    /// Right-handed orthonormal orbital maneuver triad `(prograde_hat, normal_hat, radial_out_hat)`:
    /// - `prograde_hat = vel.normalize()`
    /// - `normal_hat   = pos.cross(vel).normalize()` (`+h_hat`, angular momentum direction)
    /// - `radial_out   = prograde_hat.cross(normal_hat).normalize()` (points outward for circular orbits)
    pub fn compute_burn_frame(pos: DVec3, vel: DVec3) -> (DVec3, DVec3, DVec3) {
        let prograde = if vel.length_squared() > 1e-12 {
            vel.normalize()
        } else {
            DVec3::NEG_Z
        };

        let h_vec = pos.cross(vel);
        let normal = if h_vec.length_squared() > 1e-12 {
            h_vec.normalize()
        } else {
            // Degenerate nearly-radial trajectory: build deterministic perpendicular normal
            let ref_axis = if prograde.y.abs() < 0.9 {
                DVec3::Y
            } else {
                DVec3::X
            };
            prograde.cross(ref_axis).normalize()
        };

        let radial_raw = prograde.cross(normal);
        let radial_out = if radial_raw.length_squared() > 1e-12 {
            radial_raw.normalize()
        } else if pos.length_squared() > 1e-12 {
            pos.normalize()
        } else {
            DVec3::X
        };

        (prograde, normal, radial_out)
    }

    /// Convert node RTN delta-v components into an inertial delta-v vector (m/s)
    /// at the predicted node orbital state `(pos_at_node, vel_at_node)`.
    pub fn dv_vector_inertial(&self, pos_at_node: DVec3, vel_at_node: DVec3) -> DVec3 {
        let (prograde, normal, radial_out) = Self::compute_burn_frame(pos_at_node, vel_at_node);
        prograde * self.dv_prograde_m_s
            + normal * self.dv_normal_m_s
            + radial_out * self.dv_radial_m_s
    }

    /// Exact Tsiolkovsky finite-burn duration (seconds):
    /// `t_b = (m_0 * v_e / F) * (1 - exp(-dv / v_e))`, where `v_e = isp_s * G0`.
    ///
    /// Falls back to constant-mass approximation `m_0 * dv / F` when `isp_s <= 0.0`.
    /// Returns `0.0` for zero delta-v or non-positive mass/thrust.
    pub fn estimate_burn_time_s(&self, vessel_mass_kg: f64, max_thrust_n: f64, isp_s: f64) -> f64 {
        let dv = self.total_dv_m_s();
        if dv <= 0.0 || vessel_mass_kg <= 0.0 || max_thrust_n <= 0.0 {
            return 0.0;
        }
        if !dv.is_finite() || !vessel_mass_kg.is_finite() || !max_thrust_n.is_finite() {
            return 0.0;
        }
        if isp_s <= 0.0 || !isp_s.is_finite() {
            return (vessel_mass_kg * dv) / max_thrust_n;
        }
        let ve = isp_s * G0;
        let mass_flow_rate = max_thrust_n / ve;
        if mass_flow_rate <= 0.0 {
            return 0.0;
        }
        (vessel_mass_kg / mass_flow_rate) * (1.0 - (-dv / ve).exp())
    }
}

/// Predicted entry into a child celestial body's Sphere of Influence (e.g. Selene intercept).
#[derive(Debug, Clone)]
pub struct SoiEncounter {
    pub target_body_id: String,
    pub target_body_name: String,
    pub enter_time_s: f64,
    /// Vessel state relative to target child body at SOI entry!
    pub rel_pos_entry_m: DVec3,
    pub rel_vel_entry_m_s: DVec3,
    /// Hyperbolic / elliptic elements around the child body!
    pub child_orbit: KeplerianElements,
    /// Sampled trajectory points in target-body-centered coordinates (for 3D map preview!).
    pub child_points: Vec<OrbitPoint>,
    /// Sampled trajectory points shifted into parent-body inertial frame at `enter_time_s`
    /// (so 3D map can draw the lunar flyby hyperbola right beside Selene!).
    pub parent_frame_points: Vec<OrbitPoint>,
    pub periapsis_alt_m: f64,
    pub closest_approach_m: f64,
}

/// Full analytical trajectory prediction for an active maneuver node.
#[derive(Debug, Clone)]
pub struct ManeuverPrediction {
    pub node_pos_m: DVec3,
    pub node_vel_pre_m_s: DVec3,
    pub node_vel_post_m_s: DVec3,
    pub burn_dir_inertial: DVec3,
    pub post_orbit: KeplerianElements,
    pub post_points: Vec<OrbitPoint>,
    /// First predicted child-body SOI encounter (e.g., Selene intercept!) along the post-maneuver orbit!
    pub encounter: Option<SoiEncounter>,
    /// Nearest approach distance (m) to the primary moon even if outside SOI
    /// `(body_id, dist_m, time_s)`.
    pub closest_moon_dist_m: Option<(String, f64, f64)>,
}

/// Predict the post-maneuver trajectory, burn direction, and any child-body SOI encounter.
pub fn predict_maneuver(
    pos_now: DVec3,
    vel_now: DVec3,
    mission_time_s: f64,
    body: &BodyDef,
    catalog: &GameCatalog,
    node: &ManeuverNode,
) -> Option<ManeuverPrediction> {
    if !pos_now.is_finite() || !vel_now.is_finite() || body.mu_m3_s2 <= 0.0 {
        return None;
    }

    let dt_to_node = (node.burn_time_s - mission_time_s).max(0.0);
    let effective_burn_time_s = mission_time_s + dt_to_node;
    let (node_pos_m, node_vel_pre_m_s) = if dt_to_node > 1e-9 {
        KeplerianElements::propagate_two_body(pos_now, vel_now, body.mu_m3_s2, dt_to_node)
    } else {
        (pos_now, vel_now)
    };

    if !node_pos_m.is_finite() || !node_vel_pre_m_s.is_finite() {
        return None;
    }

    let dv_vec = node.dv_vector_inertial(node_pos_m, node_vel_pre_m_s);
    let burn_dir_inertial = if dv_vec.length_squared() > 1e-12 {
        dv_vec.normalize()
    } else if node_vel_pre_m_s.length_squared() > 1e-12 {
        node_vel_pre_m_s.normalize()
    } else {
        DVec3::NEG_Z
    };

    let node_vel_post_m_s = node_vel_pre_m_s + dv_vec;
    let post_orbit =
        KeplerianElements::from_state(node_pos_m, node_vel_post_m_s, body.mu_m3_s2, body.radius_m);

    let max_lookahead_s = if post_orbit.valid
        && !post_orbit.is_hyperbolic
        && post_orbit.period_s.is_finite()
        && post_orbit.period_s > 0.0
    {
        post_orbit.period_s.min(MAX_SOI_SCAN_WINDOW_S)
    } else {
        MAX_SOI_SCAN_WINDOW_S
    };

    let (encounter, closest_moon_dist_m) = predict_soi_encounter(
        node_pos_m,
        node_vel_post_m_s,
        effective_burn_time_s,
        body,
        catalog,
        max_lookahead_s,
    );

    let post_points = if let Some(enc) = &encounter {
        let dur = (enc.enter_time_s - effective_burn_time_s).max(0.0);
        sample_propagated_arc(
            node_pos_m,
            node_vel_post_m_s,
            body.mu_m3_s2,
            &post_orbit,
            dur,
            DEFAULT_TRAJECTORY_SAMPLES,
        )
    } else if post_orbit.valid {
        post_orbit.sample_trajectory(DEFAULT_TRAJECTORY_SAMPLES)
    } else {
        Vec::new()
    };

    Some(ManeuverPrediction {
        node_pos_m,
        node_vel_pre_m_s,
        node_vel_post_m_s,
        burn_dir_inertial,
        post_orbit,
        post_points,
        encounter,
        closest_moon_dist_m,
    })
}

/// Scan forward along a coasting two-body trajectory from `(pos_t0, vel_t0)` at `t0`
/// for the earliest child-body SOI encounter within `max_lookahead_s` seconds.
///
/// Uses 120 coarse time steps followed by Brent/bisection root refinement to `< 0.5 s`
/// accuracy so both maneuver previews and Time Warp SOI auto-deceleration remain exact.
///
/// Returns `(earliest_encounter, closest_child_approach)` where `closest_child_approach`
/// is `Some((body_id, min_distance_m, time_at_min_s))` whenever `body` has child bodies.
pub fn predict_soi_encounter(
    pos_t0: DVec3,
    vel_t0: DVec3,
    t0: f64,
    body: &BodyDef,
    catalog: &GameCatalog,
    max_lookahead_s: f64,
) -> (Option<SoiEncounter>, Option<(String, f64, f64)>) {
    if !pos_t0.is_finite()
        || !vel_t0.is_finite()
        || body.mu_m3_s2 <= 0.0
        || max_lookahead_s <= 0.0
        || !max_lookahead_s.is_finite()
    {
        return (None, None);
    }

    let children: Vec<&BodyDef> = catalog
        .bodies
        .values()
        .filter(|b| b.parent_id.as_deref() == Some(body.id.as_str()) && b.orbit.is_some())
        .collect();
    if children.is_empty() {
        return (None, None);
    }

    let scan_window_s = max_lookahead_s.min(MAX_SOI_SCAN_WINDOW_S);
    let orbit_elem = KeplerianElements::from_state(pos_t0, vel_t0, body.mu_m3_s2, body.radius_m);
    let vessel_prop = FastTwoBodyPropagator::new(pos_t0, vel_t0, body.mu_m3_s2, &orbit_elem);

    let step_dt = scan_window_s / (SOI_COARSE_STEPS as f64);

    // Precompute vessel positions at all coarse samples once (shared across all child bodies).
    let mut vessel_samples: Vec<(f64, DVec3)> = Vec::with_capacity(SOI_COARSE_STEPS + 1);
    for i in 0..=SOI_COARSE_STEPS {
        let dt = step_dt * (i as f64);
        let (v_pos, _) = vessel_prop.state_at(dt);
        vessel_samples.push((dt, v_pos));
    }

    let mut earliest_encounter: Option<SoiEncounter> = None;
    let mut best_closest: Option<(String, f64, f64)> = None;

    for child in children {
        let Some(child_orbit_init) = &child.orbit else {
            continue;
        };
        let soi_r = body_soi_radius_m(child, body);
        if soi_r <= 0.0 || !soi_r.is_finite() {
            continue;
        }

        // Evaluate signed distance f(dt) = |r_vessel(dt) - r_child(t0 + dt)| - R_SOI.
        let mut prev_dt = 0.0;
        let (child_pos_0, _) = body_orbit_state_at(child_orbit_init, body.mu_m3_s2, t0);
        let mut prev_dist = (vessel_samples[0].1 - child_pos_0).length();
        let mut prev_f = prev_dist - soi_r;

        let mut child_min_dist = prev_dist;
        let mut child_min_dt = 0.0;
        let mut child_min_idx = 0usize;

        let mut entry_bracket: Option<(f64, f64)> = None;

        for (i, &(dt, v_pos)) in vessel_samples.iter().enumerate().skip(1) {
            let (c_pos, _) = body_orbit_state_at(child_orbit_init, body.mu_m3_s2, t0 + dt);
            let dist = (v_pos - c_pos).length();
            let f_val = dist - soi_r;

            if dist < child_min_dist {
                child_min_dist = dist;
                child_min_dt = dt;
                child_min_idx = i;
            }

            // Detect first inward crossing from outside SOI (prev_f > 0) to inside SOI (f_val <= 0).
            if entry_bracket.is_none() && prev_f > 0.0 && f_val <= 0.0 {
                entry_bracket = Some((prev_dt, dt));
            } else if entry_bracket.is_none() && prev_f > 0.0 && f_val > 0.0 {
                // Guard against thin grazing chords that dip inside SOI between two coarse samples.
                let min_possible = prev_dist.min(dist);
                if min_possible < soi_r * 1.65 {
                    let mid_dt = refine_minimum_golden(prev_dt, dt, 10, |s| {
                        let (vp, _) = vessel_prop.state_at(s);
                        let (cp, _) = body_orbit_state_at(child_orbit_init, body.mu_m3_s2, t0 + s);
                        (vp - cp).length()
                    });
                    let (vp_mid, _) = vessel_prop.state_at(mid_dt);
                    let (cp_mid, _) =
                        body_orbit_state_at(child_orbit_init, body.mu_m3_s2, t0 + mid_dt);
                    let mid_dist = (vp_mid - cp_mid).length();
                    if mid_dist < child_min_dist {
                        child_min_dist = mid_dist;
                        child_min_dt = mid_dt;
                    }
                    if mid_dist <= soi_r {
                        entry_bracket = Some((prev_dt, mid_dt));
                    }
                }
            }

            prev_dt = dt;
            prev_dist = dist;
            prev_f = f_val;
        }

        // Refine closest approach distance around the coarse minimum for accurate UI tuning feedback.
        let lo_min = if child_min_idx > 0 {
            vessel_samples[child_min_idx - 1].0
        } else {
            0.0
        };
        let hi_min = if child_min_idx + 1 < vessel_samples.len() {
            vessel_samples[child_min_idx + 1].0
        } else {
            scan_window_s
        };
        let refined_min_dt = refine_minimum_golden(lo_min, hi_min, 24, |s| {
            let (vp, _) = vessel_prop.state_at(s);
            let (cp, _) = body_orbit_state_at(child_orbit_init, body.mu_m3_s2, t0 + s);
            (vp - cp).length()
        });
        let (vp_min, _) = vessel_prop.state_at(refined_min_dt);
        let (cp_min, _) =
            body_orbit_state_at(child_orbit_init, body.mu_m3_s2, t0 + refined_min_dt);
        let refined_min_dist = (vp_min - cp_min).length();
        if refined_min_dist < child_min_dist {
            child_min_dist = refined_min_dist;
            child_min_dt = refined_min_dt;
        }

        // Also catch grazing encounter revealed by the fine minimum search.
        if entry_bracket.is_none() && child_min_dist <= soi_r {
            let f0 = (vessel_samples[0].1 - child_pos_0).length() - soi_r;
            if f0 > 0.0 && child_min_dt > 0.0 {
                entry_bracket = Some((lo_min.min(child_min_dt), child_min_dt));
            }
        }

        let replace_closest = match &best_closest {
            None => true,
            Some((_, d, _)) => child_min_dist < *d,
        };
        if replace_closest {
            best_closest = Some((child.id.clone(), child_min_dist, t0 + child_min_dt));
        }

        // Refine SOI crossing root with Brent/bisection to < 0.25 s (< 0.5 s required).
        if let Some((a_dt, b_dt)) = entry_bracket {
            let enter_dt = refine_root_brent(a_dt, b_dt, SOI_ROOT_TOL_S, |s| {
                let (vp, _) = vessel_prop.state_at(s);
                let (cp, _) = body_orbit_state_at(child_orbit_init, body.mu_m3_s2, t0 + s);
                (vp - cp).length() - soi_r
            });
            let enter_time_s = t0 + enter_dt;

            let is_earlier = match &earliest_encounter {
                None => true,
                Some(prev) => enter_time_s < prev.enter_time_s,
            };
            if is_earlier {
                let (v_pos, v_vel) = vessel_prop.state_at(enter_dt);
                let (c_pos, c_vel) =
                    body_orbit_state_at(child_orbit_init, body.mu_m3_s2, enter_time_s);
                let rel_pos_entry_m = v_pos - c_pos;
                let rel_vel_entry_m_s = v_vel - c_vel;
                let child_orbit = KeplerianElements::from_state(
                    rel_pos_entry_m,
                    rel_vel_entry_m_s,
                    child.mu_m3_s2,
                    child.radius_m,
                );

                let child_points = sample_child_soi_trajectory(
                    &child_orbit,
                    rel_pos_entry_m,
                    rel_vel_entry_m_s,
                    soi_r,
                    child.mu_m3_s2,
                    DEFAULT_TRAJECTORY_SAMPLES,
                );
                let parent_frame_points = child_points
                    .iter()
                    .map(|pt| OrbitPoint {
                        pos_m: pt.pos_m + c_pos,
                        true_anomaly_rad: pt.true_anomaly_rad,
                    })
                    .collect();

                let closest_approach_m = if child_orbit.valid
                    && child_orbit.periapsis_radius_m.is_finite()
                    && child_orbit.periapsis_radius_m > 0.0
                {
                    // If inbound (r · v < 0), vessel will pass through periapsis inside the SOI.
                    if rel_pos_entry_m.dot(rel_vel_entry_m_s) < 0.0 {
                        child_orbit.periapsis_radius_m
                    } else {
                        rel_pos_entry_m.length()
                    }
                } else {
                    child_min_dist
                };
                let periapsis_alt_m = closest_approach_m - child.radius_m;

                earliest_encounter = Some(SoiEncounter {
                    target_body_id: child.id.clone(),
                    target_body_name: child.name.clone(),
                    enter_time_s,
                    rel_pos_entry_m,
                    rel_vel_entry_m_s,
                    child_orbit,
                    child_points,
                    parent_frame_points,
                    periapsis_alt_m,
                    closest_approach_m,
                });
            }
        }
    }

    (earliest_encounter, best_closest)
}

/// Compute a Hohmann-like prograde transfer maneuver from the current orbit around `body`
/// to intercept `target_child`'s Sphere of Influence (e.g. Terran LEO -> Selene).
///
/// Computes the analytical Hohmann prograde delta-v to `target_child`'s semi-major axis
/// and scans the next 1.5 orbits to locate the exact departure `burn_time_s` (and finely
/// tuned prograde delta-v if needed) that achieves a genuine SOI intercept.
pub fn create_lunar_transfer_node(
    pos_now: DVec3,
    vel_now: DVec3,
    mission_time_s: f64,
    body: &BodyDef,
    target_child: &BodyDef,
    node_id: u64,
) -> Option<ManeuverNode> {
    let child_orbit = target_child.orbit.as_ref()?;
    if !pos_now.is_finite()
        || !vel_now.is_finite()
        || body.mu_m3_s2 <= 0.0
        || child_orbit.semi_major_axis_m <= 0.0
    {
        return None;
    }

    let mu = body.mu_m3_s2;
    let current_orbit = KeplerianElements::from_state(pos_now, vel_now, mu, body.radius_m);
    if !current_orbit.valid || current_orbit.is_hyperbolic || !current_orbit.period_s.is_finite() {
        return None;
    }

    let r1 = current_orbit.semi_major_axis_m;
    let r2 = child_orbit.semi_major_axis_m;
    if r2 <= r1 * 1.05 {
        return None;
    }

    let soi_r = body_soi_radius_m(target_child, body);
    if soi_r <= 0.0 || !soi_r.is_finite() {
        return None;
    }

    // Analytical Hohmann transfer delta-v and half-period time of flight.
    let a_transfer = 0.5 * (r1 + r2);
    let t_tof = std::f64::consts::PI * (a_transfer.powi(3) / mu).sqrt();
    let v_circ = (mu / r1).sqrt();
    let v_transfer_pe = (mu * (2.0 / r1 - 1.0 / a_transfer)).sqrt();
    let dv_hohmann = v_transfer_pe - v_circ;

    let vessel_prop = FastTwoBodyPropagator::new(pos_now, vel_now, mu, &current_orbit);

    // Search the next 1.5 vessel orbits for the departure time that minimizes miss distance
    // to `target_child` along the transfer trajectory.
    let search_horizon_s = 1.5 * current_orbit.period_s;
    let coarse_burn_samples: usize = 96;
    let lookahead_s = (t_tof * 1.45).min(MAX_SOI_SCAN_WINDOW_S);

    let eval_miss_distance = |burn_dt: f64, dv_prograde: f64| -> f64 {
        let (b_pos, b_vel) = vessel_prop.state_at(burn_dt);
        let (prograde, _, _) = ManeuverNode::compute_burn_frame(b_pos, b_vel);
        let post_vel = b_vel + prograde * dv_prograde;
        let post_elem = KeplerianElements::from_state(b_pos, post_vel, mu, body.radius_m);
        if !post_elem.valid {
            return f64::INFINITY;
        }
        let post_prop = FastTwoBodyPropagator::new(b_pos, post_vel, mu, &post_elem);
        let t_burn = mission_time_s + burn_dt;

        // Focus samples around transfer apoapsis/intercept window [0.45*t_tof, lookahead_s].
        let t_start = 0.35 * t_tof;
        let n_steps = 40usize;
        let mut best_d = f64::INFINITY;
        let mut best_idx = 0usize;
        let dt_step = (lookahead_s - t_start) / (n_steps as f64);

        for k in 0..=n_steps {
            let tau = t_start + dt_step * (k as f64);
            let (vp, _) = post_prop.state_at(tau);
            let (cp, _) = body_orbit_state_at(child_orbit, mu, t_burn + tau);
            let d = (vp - cp).length();
            if d < best_d {
                best_d = d;
                best_idx = k;
            }
        }

        let lo = t_start + dt_step * (best_idx.saturating_sub(1) as f64);
        let hi = t_start + dt_step * ((best_idx + 1).min(n_steps) as f64);
        let tau_min = refine_minimum_golden(lo, hi, 14, |tau| {
            let (vp, _) = post_prop.state_at(tau);
            let (cp, _) = body_orbit_state_at(child_orbit, mu, t_burn + tau);
            (vp - cp).length()
        });
        let (vp, _) = post_prop.state_at(tau_min);
        let (cp, _) = body_orbit_state_at(child_orbit, mu, t_burn + tau_min);
        (vp - cp).length()
    };

    // Start scan slightly ahead of `mission_time_s` so the burn is always in the future
    // (at least 10 s lead time when possible).
    let lead_s = (current_orbit.period_s * 0.02).clamp(10.0, 60.0);
    let dt_burn_step = (search_horizon_s - lead_s) / (coarse_burn_samples as f64);

    let mut best_miss = f64::INFINITY;
    let mut best_i = 0usize;

    for i in 0..=coarse_burn_samples {
        let burn_dt = lead_s + dt_burn_step * (i as f64);
        let miss = eval_miss_distance(burn_dt, dv_hohmann);
        if miss < best_miss {
            best_miss = miss;
            best_i = i;
        }
    }

    // Refine departure time via golden-section search around the coarse optimum.
    let lo_b = lead_s + dt_burn_step * (best_i.saturating_sub(1) as f64);
    let hi_b = lead_s + dt_burn_step * ((best_i + 1).min(coarse_burn_samples) as f64);
    let mut best_burn_dt =
        refine_minimum_golden(lo_b, hi_b, 20, |bdt| eval_miss_distance(bdt, dv_hohmann));
    best_miss = eval_miss_distance(best_burn_dt, dv_hohmann);

    // Lightly tune prograde dv (within +/- 5% of Hohmann) if eccentricity/inclination
    // causes a marginal miss or to center the flyby well inside the SOI.
    let mut best_dv = dv_hohmann;
    if best_miss > soi_r * 0.45 {
        let dv_lo = dv_hohmann * 0.95;
        let dv_hi = dv_hohmann * 1.05;
        let tuned_dv =
            refine_minimum_golden(dv_lo, dv_hi, 14, |dv| eval_miss_distance(best_burn_dt, dv));
        let tuned_miss = eval_miss_distance(best_burn_dt, tuned_dv);
        if tuned_miss < best_miss {
            best_dv = tuned_dv;
            best_miss = tuned_miss;
        }

        // One final departure-time polish with the tuned dv.
        let polish_span = (dt_burn_step * 0.6).max(30.0);
        let p_lo = (best_burn_dt - polish_span).max(lead_s);
        let p_hi = (best_burn_dt + polish_span).min(search_horizon_s);
        let polished_dt =
            refine_minimum_golden(p_lo, p_hi, 14, |bdt| eval_miss_distance(bdt, best_dv));
        if eval_miss_distance(polished_dt, best_dv) < best_miss {
            best_burn_dt = polished_dt;
        }
    }

    Some(ManeuverNode {
        id: node_id,
        body_id: body.id.clone(),
        burn_time_s: mission_time_s + best_burn_dt,
        dv_prograde_m_s: best_dv,
        dv_normal_m_s: 0.0,
        dv_radial_m_s: 0.0,
    })
}

/// Complete heliocentric Hohmann interplanetary transfer plan from a parking orbit
/// around `origin_body` to `target_planet` (both orbiting `star_body`).
#[derive(Debug, Clone)]
pub struct InterplanetaryTransferPlan {
    pub origin_body_id: String,
    pub target_body_id: String,
    pub target_body_name: String,
    pub current_phase_deg: f64,
    pub ideal_phase_deg: f64,
    pub wait_to_window_s: f64,
    pub transfer_tof_s: f64,
    pub ejection_dv_m_s: f64,
    pub capture_dv_est_m_s: f64,
    pub v_infinity_m_s: f64,
    pub ejection_angle_deg: f64,
    pub node: ManeuverNode,
}

/// Wrap an angle in radians into `(-PI, PI]`.
fn wrap_angle_signed_rad(angle_rad: f64) -> f64 {
    let mut a = (angle_rad + std::f64::consts::PI).rem_euclid(std::f64::consts::TAU)
        - std::f64::consts::PI;
    if a <= -std::f64::consts::PI {
        a += std::f64::consts::TAU;
    }
    a
}

/// Plan an analytical patched-conics interplanetary Hohmann transfer from the vessel's
/// current parking orbit around `origin_body` to `target_planet` around `star_body`.
///
/// Supports both outer transfers (`r2 > r1`, e.g. Terran -> Ares / Jovian, departing along
/// `+v_origin`) and inner transfers (`r2 < r1`, e.g. Terran -> Cythera / Pyros, departing
/// along `-v_origin`).
pub fn plan_interplanetary_transfer(
    vessel_pos: DVec3,
    vessel_vel: DVec3,
    mission_time_s: f64,
    origin_body: &BodyDef,
    target_planet: &BodyDef,
    star_body: &BodyDef,
    node_id: u64,
) -> Option<InterplanetaryTransferPlan> {
    if !vessel_pos.is_finite()
        || !vessel_vel.is_finite()
        || !mission_time_s.is_finite()
        || origin_body.parent_id.is_none()
        || origin_body.parent_id != target_planet.parent_id
        || origin_body.parent_id.as_deref() != Some(star_body.id.as_str())
        || origin_body.id == target_planet.id
        || star_body.mu_m3_s2 <= 0.0
        || origin_body.mu_m3_s2 <= 0.0
        || target_planet.mu_m3_s2 <= 0.0
    {
        return None;
    }

    let origin_orbit = origin_body.orbit.as_ref()?;
    let target_orbit = target_planet.orbit.as_ref()?;
    let r1 = origin_orbit.semi_major_axis_m;
    let r2 = target_orbit.semi_major_axis_m;
    if r1 <= 0.0 || r2 <= 0.0 || (r2 - r1).abs() < 1e-3 * r1.max(r2) {
        return None;
    }

    let park_orbit = KeplerianElements::from_state(
        vessel_pos,
        vessel_vel,
        origin_body.mu_m3_s2,
        origin_body.radius_m,
    );
    if !park_orbit.valid
        || park_orbit.is_hyperbolic
        || !park_orbit.period_s.is_finite()
        || park_orbit.period_s <= 0.0
        || park_orbit.semi_major_axis_m <= 0.0
    {
        return None;
    }

    let mu_star = star_body.mu_m3_s2;
    let mu_origin = origin_body.mu_m3_s2;
    let mu_target = target_planet.mu_m3_s2;

    // 1. Heliocentric Hohmann transfer geometry around `star_body`.
    let a_transfer = 0.5 * (r1 + r2);
    let transfer_tof_s = std::f64::consts::PI * (a_transfer.powi(3) / mu_star).sqrt();

    let n1 = (mu_star / r1.powi(3)).sqrt();
    let n2 = (mu_star / r2.powi(3)).sqrt();
    let ideal_phase_rad = wrap_angle_signed_rad(std::f64::consts::PI - n2 * transfer_tof_s);

    // 2. Current heliocentric phase angle: target longitude minus origin longitude
    //    in the prograde XZ plane (+X -> -Z, so lon = atan2(-z, x)).
    let (origin_pos_now, _) = body_orbit_state_at(origin_orbit, mu_star, mission_time_s);
    let (target_pos_now, _) = body_orbit_state_at(target_orbit, mu_star, mission_time_s);
    let lon_origin = (-origin_pos_now.z).atan2(origin_pos_now.x);
    let lon_target = (-target_pos_now.z).atan2(target_pos_now.x);
    let current_phase_rad = wrap_angle_signed_rad(lon_target - lon_origin);

    // 3. Synodic wait time until `phase(t) = phase_now + (n2 - n1) * wait == ideal_phase (mod 2pi)`.
    let rel_rate = n2 - n1;
    let wait_to_window_s = if rel_rate.abs() > 1e-15 {
        let delta_phase = if rel_rate < 0.0 {
            // Outer planet (n2 < n1): phase decreases over time.
            (current_phase_rad - ideal_phase_rad).rem_euclid(std::f64::consts::TAU)
        } else {
            // Inner planet (n2 > n1): phase increases over time.
            (ideal_phase_rad - current_phase_rad).rem_euclid(std::f64::consts::TAU)
        };
        delta_phase / rel_rate.abs()
    } else {
        0.0
    };

    // 4. Hyperbolic excess speed v_infinity at departure and arrival.
    let v_origin_circ = (mu_star / r1).sqrt();
    let v_transfer_dep = (mu_star * (2.0 / r1 - 1.0 / a_transfer)).sqrt();
    let v_infinity_m_s = (v_transfer_dep - v_origin_circ).abs();

    let v_target_circ = (mu_star / r2).sqrt();
    let v_transfer_arr = (mu_star * (2.0 / r2 - 1.0 / a_transfer)).sqrt();
    let v_inf_arr = (v_transfer_arr - v_target_circ).abs();

    // 5. Exact vis-viva ejection burn from parking orbit radius r_p.
    let r_p = park_orbit.semi_major_axis_m;
    let v_park = (mu_origin / r_p).sqrt();
    let v_ej = (v_infinity_m_s * v_infinity_m_s + 2.0 * mu_origin / r_p).sqrt();
    let ejection_dv_m_s = (v_ej - v_park).max(0.0);

    // 6. Estimated circularization capture burn at target low orbit (1.2 * R_target).
    let r_cap = (1.2 * target_planet.radius_m).max(1.0);
    let v_cap_circ = (mu_target / r_cap).sqrt();
    let v_cap_hyp = (v_inf_arr * v_inf_arr + 2.0 * mu_target / r_cap).sqrt();
    let capture_dv_est_m_s = (v_cap_hyp - v_cap_circ).max(0.0);

    // 7. Exact hyperbolic turning angle and departure asymptote alignment.
    //    e_hyp = 1 + r_p * v_inf^2 / mu_origin
    //    theta_ej = acos(-1 / e_hyp) is the angle from periapsis (burn radial r_burn)
    //    to the outgoing asymptote (+v_origin for outer, -v_origin for inner).
    let e_hyp = 1.0 + (r_p * v_infinity_m_s * v_infinity_m_s) / mu_origin;
    let theta_ej_rad = (-1.0 / e_hyp).clamp(-1.0, 1.0).acos();
    let ejection_angle_deg = theta_ej_rad.to_degrees();

    let window_time_s = mission_time_s + wait_to_window_s;
    let (_, origin_vel_win) = body_orbit_state_at(origin_orbit, mu_star, window_time_s);
    let origin_vel_dir = if origin_vel_win.length_squared() > 1e-12 {
        origin_vel_win.normalize()
    } else {
        DVec3::NEG_Z
    };
    let asymptote_dir = if r2 > r1 {
        origin_vel_dir
    } else {
        -origin_vel_dir
    };

    // Project target asymptote into the vessel's orbital plane so the burn aligns the
    // hyperbolic exit velocity vector with `asymptote_dir`.
    let h_hat = park_orbit.h_hat;
    let asym_in_plane = asymptote_dir - h_hat * asymptote_dir.dot(h_hat);
    let asym_hat = if asym_in_plane.length_squared() > 1e-12 {
        asym_in_plane.normalize()
    } else {
        park_orbit.p_hat
    };

    // Outgoing asymptote is rotated +theta_ej_rad ahead of the burn radial direction around h_hat,
    // so the desired burn radial direction is rotated -theta_ej_rad from asym_hat around h_hat.
    let desired_r_hat = (glam::DQuat::from_axis_angle(h_hat, -theta_ej_rad) * asym_hat).normalize();

    // Compute the exact burn epoch near `window_time_s` (and always >= mission_time_s)
    // where the vessel's orbital phase reaches `desired_r_hat`.
    let vessel_prop = FastTwoBodyPropagator::new(vessel_pos, vessel_vel, mu_origin, &park_orbit);
    let dt_to_window = (window_time_s - mission_time_s).max(0.0);
    let (v_pos_win, _) = vessel_prop.state_at(dt_to_window);
    let r_hat_win = if v_pos_win.length_squared() > 1e-12 {
        v_pos_win.normalize()
    } else {
        park_orbit.p_hat
    };

    let cos_d = r_hat_win.dot(desired_r_hat).clamp(-1.0, 1.0);
    let sin_d = h_hat.dot(r_hat_win.cross(desired_r_hat));
    let phase_advance_rad = sin_d.atan2(cos_d).rem_euclid(std::f64::consts::TAU);

    let mut burn_time_s =
        window_time_s + (phase_advance_rad / std::f64::consts::TAU) * park_orbit.period_s;

    // Fine 1-orbit polish using exact propagated position (handles mild parking eccentricity).
    let base_dt = (burn_time_s - mission_time_s).max(0.0);
    let search_half = 0.25 * park_orbit.period_s;
    let lo = (base_dt - search_half).max(0.0);
    let hi = base_dt + search_half;
    let best_dt = refine_minimum_golden(lo, hi, 24, |dt| {
        let (p, _) = vessel_prop.state_at(dt);
        let rh = if p.length_squared() > 1e-12 {
            p.normalize()
        } else {
            return f64::INFINITY;
        };
        1.0 - rh.dot(desired_r_hat)
    });
    burn_time_s = mission_time_s + best_dt;

    let node = ManeuverNode {
        id: node_id,
        body_id: origin_body.id.clone(),
        burn_time_s,
        dv_prograde_m_s: ejection_dv_m_s,
        dv_normal_m_s: 0.0,
        dv_radial_m_s: 0.0,
    };

    Some(InterplanetaryTransferPlan {
        origin_body_id: origin_body.id.clone(),
        target_body_id: target_planet.id.clone(),
        target_body_name: target_planet.name.clone(),
        current_phase_deg: current_phase_rad.to_degrees(),
        ideal_phase_deg: ideal_phase_rad.to_degrees(),
        wait_to_window_s,
        transfer_tof_s,
        ejection_dv_m_s,
        capture_dv_est_m_s,
        v_infinity_m_s,
        ejection_angle_deg,
        node,
    })
}

/// Fast reusable analytical propagator for an orbit evaluated at many timestamps.
/// Uses exact perifocal Kepler solution for elliptic orbits (matching `KeplerianElements::propagate_two_body`)
/// and falls back to `KeplerianElements::propagate_two_body` (RK4) for hyperbolic/degenerate trajectories.
struct FastTwoBodyPropagator {
    pos0: DVec3,
    vel0: DVec3,
    mu: f64,
    elliptic: Option<EllipticCache>,
}

struct EllipticCache {
    a: f64,
    e: f64,
    sqrt_one_minus_e2: f64,
    mean_motion: f64,
    m0: f64,
    sqrt_mu_a: f64,
    p_hat: DVec3,
    q_hat: DVec3,
}

impl FastTwoBodyPropagator {
    fn new(pos0: DVec3, vel0: DVec3, mu: f64, elem: &KeplerianElements) -> Self {
        let elliptic = if elem.valid && !elem.is_hyperbolic && elem.semi_major_axis_m > 0.0 {
            let a = elem.semi_major_axis_m;
            let e = elem.eccentricity;
            let e0 = crate::orbit::true_to_eccentric_anomaly(elem.true_anomaly_rad, e);
            let m0 = e0 - e * e0.sin();
            Some(EllipticCache {
                a,
                e,
                sqrt_one_minus_e2: (1.0 - e * e).max(0.0).sqrt(),
                mean_motion: (mu / a.powi(3)).sqrt(),
                m0,
                sqrt_mu_a: (mu * a).sqrt(),
                p_hat: elem.p_hat,
                q_hat: elem.q_hat,
            })
        } else {
            None
        };
        Self {
            pos0,
            vel0,
            mu,
            elliptic,
        }
    }

    fn state_at(&self, dt: f64) -> (DVec3, DVec3) {
        if dt.abs() < 1e-12 {
            return (self.pos0, self.vel0);
        }
        let Some(c) = &self.elliptic else {
            return KeplerianElements::propagate_two_body(self.pos0, self.vel0, self.mu, dt);
        };

        let m1 = (c.m0 + c.mean_motion * dt).rem_euclid(std::f64::consts::TAU);
        let e1 = crate::orbit::solve_kepler_elliptic(m1, c.e);
        let cos_e = e1.cos();
        let sin_e = e1.sin();

        let x_pf = c.a * (cos_e - c.e);
        let y_pf = c.a * c.sqrt_one_minus_e2 * sin_e;

        let r1 = c.a * (1.0 - c.e * cos_e);
        let fac = c.sqrt_mu_a / r1.max(1e-6);
        let vx_pf = -fac * sin_e;
        let vy_pf = fac * c.sqrt_one_minus_e2 * cos_e;

        let pos = c.p_hat * x_pf + c.q_hat * y_pf;
        let vel = c.p_hat * vx_pf + c.q_hat * vy_pf;
        (pos, vel)
    }
}

/// Sample a time-capped trajectory arc from `dt = 0` to `dt = duration_s`.
fn sample_propagated_arc(
    pos0: DVec3,
    vel0: DVec3,
    mu: f64,
    elem: &KeplerianElements,
    duration_s: f64,
    n_points: usize,
) -> Vec<OrbitPoint> {
    if n_points < 2 {
        return Vec::new();
    }
    let prop = FastTwoBodyPropagator::new(pos0, vel0, mu, elem);
    let mut pts = Vec::with_capacity(n_points + 1);
    for i in 0..=n_points {
        let frac = (i as f64) / (n_points as f64);
        let dt = duration_s * frac;
        let (pos_m, _) = prop.state_at(dt);
        let true_anomaly_rad = if elem.valid {
            let r = pos_m.length().max(1e-6);
            let cos_nu = (pos_m.dot(elem.p_hat) / r).clamp(-1.0, 1.0);
            let sin_nu = pos_m.dot(elem.q_hat) / r;
            let mut nu = sin_nu.atan2(cos_nu);
            if nu < 0.0 {
                nu += std::f64::consts::TAU;
            }
            nu
        } else {
            0.0
        };
        pts.push(OrbitPoint {
            pos_m,
            true_anomaly_rad,
        });
    }
    pts
}

/// Sample the child-body-centered trajectory clipped cleanly to the child SOI sphere.
fn sample_child_soi_trajectory(
    child_orbit: &KeplerianElements,
    rel_pos_entry: DVec3,
    rel_vel_entry: DVec3,
    soi_r: f64,
    child_mu: f64,
    n_points: usize,
) -> Vec<OrbitPoint> {
    if !child_orbit.valid || n_points < 8 {
        return Vec::new();
    }

    if !child_orbit.is_hyperbolic {
        return child_orbit.sample_trajectory(n_points);
    }

    // For a hyperbolic flyby entering at radius ~soi_r:
    // r(nu) = p / (1 + e cos(nu)) <= soi_r  =>  cos(nu) >= (p / soi_r - 1) / e.
    let e = child_orbit.eccentricity.max(1.0 + 1e-9);
    let p = child_orbit.semi_latus_rectum_m;
    let cos_bound = ((p / soi_r.max(1.0)) - 1.0) / e;
    let asymp_nu = (-1.0 / e).clamp(-1.0, 1.0).acos() * 0.98;
    let soi_nu = if cos_bound.abs() <= 1.0 {
        cos_bound.acos().min(asymp_nu)
    } else {
        asymp_nu * 0.85
    };

    // Convert entry true anomaly to signed [-pi, pi].
    let mut entry_nu = child_orbit.true_anomaly_rad;
    if entry_nu > std::f64::consts::PI {
        entry_nu -= std::f64::consts::TAU;
    }

    let (nu_start, nu_end) = if rel_pos_entry.dot(rel_vel_entry) < 0.0 {
        // Inbound toward periapsis (nu = 0) and back out to SOI exit (+soi_nu).
        let start = entry_nu.clamp(-soi_nu, 0.0);
        (start, soi_nu)
    } else {
        // Already outbound from entry point to SOI exit.
        let start = entry_nu.clamp(0.0, soi_nu);
        (start, soi_nu)
    };

    if (nu_end - nu_start).abs() < 1e-6 {
        // Fallback: short propagated arc if grazing right at SOI boundary.
        let fallback_dur = (soi_r / rel_vel_entry.length().max(1.0)).clamp(60.0, 3600.0);
        return sample_propagated_arc(
            rel_pos_entry,
            rel_vel_entry,
            child_mu,
            child_orbit,
            fallback_dur,
            n_points,
        );
    }

    let mut pts = Vec::with_capacity(n_points + 1);
    for i in 0..=n_points {
        let frac = (i as f64) / (n_points as f64);
        let nu = nu_start + (nu_end - nu_start) * frac;
        let denom = 1.0 + e * nu.cos();
        if denom > 1e-5 {
            let r = p / denom;
            let pos_m = child_orbit.p_hat * (r * nu.cos()) + child_orbit.q_hat * (r * nu.sin());
            pts.push(OrbitPoint {
                pos_m,
                true_anomaly_rad: nu,
            });
        }
    }
    pts
}

/// Brent's root-finding algorithm with guaranteed bisection fallback on bracket `[a, b]`
/// where `f(a)` and `f(b)` have opposite signs (or `f(b) <= 0 < f(a)`).
/// Converges to bracket width `<= tol_x`.
fn refine_root_brent<F: Fn(f64) -> f64>(
    mut a: f64,
    mut b: f64,
    tol_x: f64,
    f: F,
) -> f64 {
    let mut fa = f(a);
    let mut fb = f(b);

    if fa.abs() < 1e-9 {
        return a;
    }
    if fb.abs() < 1e-9 {
        return b;
    }
    if fa * fb > 0.0 {
        // Bracket did not straddle zero; return closer endpoint.
        return if fa.abs() < fb.abs() { a } else { b };
    }

    let mut c = a;
    let mut fc = fa;
    let mut d = b - a;
    let mut e = d;

    for _ in 0..64 {
        if (fb > 0.0 && fc > 0.0) || (fb < 0.0 && fc < 0.0) {
            c = a;
            fc = fa;
            d = b - a;
            e = d;
        }
        if fc.abs() < fb.abs() {
            a = b;
            b = c;
            c = a;
            fa = fb;
            fb = fc;
            fc = fa;
        }

        let tol1 = 2.0 * f64::EPSILON * b.abs() + 0.5 * tol_x;
        let xm = 0.5 * (c - b);
        if xm.abs() <= tol1 || fb.abs() < 1e-9 {
            return b;
        }

        if e.abs() >= tol1 && fa.abs() > fb.abs() {
            let s = fb / fa;
            let (p, q) = if (a - c).abs() < 1e-15 {
                // Linear secant interpolation
                (2.0 * xm * s, 1.0 - s)
            } else {
                // Inverse quadratic interpolation
                let q1 = fa / fc;
                let r1 = fb / fc;
                let p_val = s * (2.0 * xm * q1 * (q1 - r1) - (b - a) * (r1 - 1.0));
                let q_val = (q1 - 1.0) * (r1 - 1.0) * (s - 1.0);
                (p_val, q_val)
            };
            let (p, q) = if p > 0.0 { (p, -q) } else { (-p, q) };
            let cond1 = 2.0 * p < (3.0 * xm * q - (tol1 * q).abs()).min((e * q).abs());
            if cond1 && q.abs() > 1e-15 {
                e = d;
                d = p / q;
            } else {
                d = xm;
                e = d;
            }
        } else {
            d = xm;
            e = d;
        }

        a = b;
        fa = fb;
        if d.abs() > tol1 {
            b += d;
        } else if xm >= 0.0 {
            b += tol1;
        } else {
            b -= tol1;
        }
        fb = f(b);
    }

    b
}

/// Golden-section 1D minimization on `[lo, hi]` for unimodal scalar objectives.
fn refine_minimum_golden<F: Fn(f64) -> f64>(
    mut lo: f64,
    mut hi: f64,
    iterations: usize,
    f: F,
) -> f64 {
    if hi <= lo {
        return lo;
    }
    const INV_PHI: f64 = 0.618_033_988_749_894_9;
    const INV_PHI2: f64 = 0.381_966_011_250_105_1;

    let mut h = hi - lo;
    let mut c = lo + INV_PHI2 * h;
    let mut d = lo + INV_PHI * h;
    let mut fc = f(c);
    let mut fd = f(d);

    for _ in 0..iterations {
        if fc < fd {
            hi = d;
            d = c;
            fd = fc;
            h = hi - lo;
            c = lo + INV_PHI2 * h;
            fc = f(c);
        } else {
            lo = c;
            c = d;
            fc = fd;
            h = hi - lo;
            d = lo + INV_PHI * h;
            fd = f(d);
        }
    }

    if fc < fd { c } else { d }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn load_test_catalog() -> std::sync::Arc<GameCatalog> {
        let data_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .parent()
            .unwrap()
            .join("data");
        GameCatalog::load_from_dir(data_dir).expect("load solar_lite catalog")
    }

    #[test]
    fn selene_soi_radius_matches_laplace_formula() {
        let catalog = load_test_catalog();
        let terran = catalog.body("terran").expect("terran body");
        let selene = catalog.body("selene").expect("selene body");

        let soi_selene = body_soi_radius_m(selene, terran);
        let expected = 12_000_000.0 * (6.5138e10_f64 / 3.5316e12_f64).powf(0.4);
        assert!(
            (soi_selene - expected).abs() < 1e-3,
            "SOI mismatch: got {soi_selene}, expected {expected}"
        );
        assert!(
            (soi_selene - 2_429_559.0).abs() < 50.0,
            "Expected ~2,429,559 m for Selene SOI, got {soi_selene}"
        );

        // Root body (`sol`) has infinite SOI; `terran` has finite Laplace SOI inside `sol`.
        let sol = catalog.body("sol").expect("sol root body");
        assert!(body_soi_radius_m(sol, sol).is_infinite());
        let soi_terran = body_soi_radius_m(terran, sol);
        assert!(
            soi_terran > 80_000_000.0 && soi_terran < 90_000_000.0,
            "Expected ~84,160 km for Terran SOI around Sol, got {soi_terran}"
        );
    }

    #[test]
    fn prograde_maneuver_node_raises_apoapsis_accurately() {
        let catalog = load_test_catalog();
        let terran = catalog.body("terran").expect("terran body");
        let mu = terran.mu_m3_s2;

        // Circular 100 km LEO around Terran (r0 = 700,000 m), prograde along -Z.
        let r0 = terran.radius_m + 100_000.0;
        let v_circ = (mu / r0).sqrt();
        let pos0 = DVec3::new(r0, 0.0, 0.0);
        let vel0 = DVec3::new(0.0, 0.0, -v_circ);

        // Target apoapsis = 1,400,000 m (800 km altitude): exact vis-viva burn at periapsis.
        let r_ap_target = 1_400_000.0;
        let a_target = 0.5 * (r0 + r_ap_target);
        let v_needed = (mu * (2.0 / r0 - 1.0 / a_target)).sqrt();
        let dv_prograde = v_needed - v_circ;

        let node = ManeuverNode {
            id: 1,
            body_id: "terran".into(),
            burn_time_s: 120.0,
            dv_prograde_m_s: dv_prograde,
            dv_normal_m_s: 0.0,
            dv_radial_m_s: 0.0,
        };

        let pred = predict_maneuver(pos0, vel0, 0.0, terran, &catalog, &node)
            .expect("maneuver prediction");
        assert!(pred.post_orbit.valid);
        assert!(!pred.post_orbit.is_hyperbolic);
        assert!(
            (pred.post_orbit.apoapsis_radius_m - r_ap_target).abs() < 10.0,
            "Expected apoapsis {r_ap_target} m, got {} m",
            pred.post_orbit.apoapsis_radius_m
        );
        assert!(
            (pred.post_orbit.periapsis_radius_m - r0).abs() < 10.0,
            "Expected periapsis {r0} m, got {} m",
            pred.post_orbit.periapsis_radius_m
        );
        assert!(!pred.post_points.is_empty());
    }

    #[test]
    fn create_lunar_transfer_node_intercepts_selene_soi() {
        let catalog = load_test_catalog();
        let terran = catalog.body("terran").expect("terran body");
        let selene = catalog.body("selene").expect("selene body");
        let mu = terran.mu_m3_s2;

        // 135 km circular equatorial LEO around Terran.
        let r0 = terran.radius_m + 135_000.0;
        let v_circ = (mu / r0).sqrt();
        let pos0 = DVec3::new(r0, 0.0, 0.0);
        let vel0 = DVec3::new(0.0, 0.0, -v_circ);
        let mission_time_s = 600.0;

        let node = create_lunar_transfer_node(pos0, vel0, mission_time_s, terran, selene, 42)
            .expect("lunar transfer node");

        let total_dv = node.total_dv_m_s();
        assert!(
            (800.0..=950.0).contains(&total_dv),
            "Expected lunar transfer dv in 800..950 m/s, got {total_dv:.2} m/s"
        );
        assert!(
            node.burn_time_s > mission_time_s,
            "Burn time should be in the future"
        );

        let pred = predict_maneuver(pos0, vel0, mission_time_s, terran, &catalog, &node)
            .expect("transfer maneuver prediction");
        let enc = pred
            .encounter
            .expect("lunar transfer must intercept Selene SOI");

        assert_eq!(enc.target_body_id, "selene");
        assert!(enc.enter_time_s > node.burn_time_s);
        assert!(enc.child_orbit.valid);
        assert!(enc.child_orbit.periapsis_radius_m.is_finite());
        assert!(enc.closest_approach_m.is_finite());
        assert!(enc.closest_approach_m < body_soi_radius_m(selene, terran));
        assert!(!enc.child_points.is_empty());
        assert_eq!(enc.child_points.len(), enc.parent_frame_points.len());

        // Verify SOI crossing root accuracy (< 0.5 s => radial error well under 1 km).
        let soi_r = body_soi_radius_m(selene, terran);
        let entry_r = enc.rel_pos_entry_m.length();
        assert!(
            (entry_r - soi_r).abs() < 1_000.0,
            "Entry radius {entry_r:.1} m should match SOI {soi_r:.1} m"
        );
    }

    #[test]
    fn burn_time_matches_tsiolkovsky_equation() {
        let node = ManeuverNode {
            id: 7,
            body_id: "terran".into(),
            burn_time_s: 500.0,
            dv_prograde_m_s: 850.0,
            dv_normal_m_s: 0.0,
            dv_radial_m_s: 0.0,
        };

        let m0 = 12_000.0;
        let thrust = 60_000.0;
        let isp = 345.0;
        let ve = isp * G0;
        let expected_tb = (m0 * ve / thrust) * (1.0 - (-850.0_f64 / ve).exp());
        let actual_tb = node.estimate_burn_time_s(m0, thrust, isp);

        assert!(
            (actual_tb - expected_tb).abs() < 1e-9,
            "Tsiolkovsky burn time mismatch: got {actual_tb}, expected {expected_tb}"
        );

        // Fallback when isp <= 0 should equal m0 * dv / F.
        let fallback_tb = node.estimate_burn_time_s(m0, thrust, 0.0);
        let expected_fallback = (m0 * 850.0) / thrust;
        assert!(
            (fallback_tb - expected_fallback).abs() < 1e-9,
            "Zero-Isp fallback mismatch: got {fallback_tb}, expected {expected_fallback}"
        );
    }

    #[test]
    fn interplanetary_transfer_plan_terran_to_ares_and_cythera_matches_vis_viva() {
        let catalog = load_test_catalog();
        let sol = catalog.body("sol").expect("sol");
        let terran = catalog.body("terran").expect("terran");
        let ares = catalog.body("ares").expect("ares");
        let cythera = catalog.body("cythera").expect("cythera");

        // 100 km circular equatorial parking orbit around Terran.
        let r_p = terran.radius_m + 100_000.0;
        let v_park = (terran.mu_m3_s2 / r_p).sqrt();
        let vessel_pos = DVec3::new(r_p, 0.0, 0.0);
        let vessel_vel = DVec3::new(0.0, 0.0, -v_park);
        let t0 = 1_200.0;

        // 1. Outer transfer: Terran -> Ares.
        let plan_ares = plan_interplanetary_transfer(
            vessel_pos, vessel_vel, t0, terran, ares, sol, 101,
        )
        .expect("Terran -> Ares transfer plan");

        assert_eq!(plan_ares.origin_body_id, "terran");
        assert_eq!(plan_ares.target_body_id, "ares");
        assert_eq!(plan_ares.target_body_name, "Ares");
        assert!(plan_ares.current_phase_deg > -180.0 && plan_ares.current_phase_deg <= 180.0);
        assert!(plan_ares.ideal_phase_deg > -180.0 && plan_ares.ideal_phase_deg <= 180.0);
        assert!(plan_ares.wait_to_window_s >= 0.0 && plan_ares.wait_to_window_s.is_finite());

        // Exact analytical vis-viva verification for Terran -> Ares.
        let r1 = terran.orbit.as_ref().unwrap().semi_major_axis_m;
        let r2_ares = ares.orbit.as_ref().unwrap().semi_major_axis_m;
        let a_t_ares = 0.5 * (r1 + r2_ares);
        let expected_tof_ares = std::f64::consts::PI * (a_t_ares.powi(3) / sol.mu_m3_s2).sqrt();
        let expected_vinf_ares =
            ((sol.mu_m3_s2 * (2.0 / r1 - 1.0 / a_t_ares)).sqrt() - (sol.mu_m3_s2 / r1).sqrt()).abs();
        let expected_dv_ares =
            (expected_vinf_ares.powi(2) + 2.0 * terran.mu_m3_s2 / r_p).sqrt() - v_park;

        assert!((plan_ares.transfer_tof_s - expected_tof_ares).abs() < 1e-3);
        assert!((plan_ares.v_infinity_m_s - expected_vinf_ares).abs() < 1e-6);
        assert!((plan_ares.ejection_dv_m_s - expected_dv_ares).abs() < 1e-6);
        assert!((plan_ares.node.dv_prograde_m_s - expected_dv_ares).abs() < 1e-6);
        assert!(plan_ares.capture_dv_est_m_s > 0.0 && plan_ares.capture_dv_est_m_s.is_finite());
        assert!(plan_ares.ejection_angle_deg > 90.0 && plan_ares.ejection_angle_deg < 180.0);
        assert!(plan_ares.node.burn_time_s >= t0);

        // Verify the post-burn escape asymptote actually aligns with +v_terran (outer transfer).
        let (b_pos, b_vel) = KeplerianElements::propagate_two_body(
            vessel_pos,
            vessel_vel,
            terran.mu_m3_s2,
            plan_ares.node.burn_time_s - t0,
        );
        let dv_vec = plan_ares.node.dv_vector_inertial(b_pos, b_vel);
        let post_elem = KeplerianElements::from_state(
            b_pos,
            b_vel + dv_vec,
            terran.mu_m3_s2,
            terran.radius_m,
        );
        assert!(post_elem.valid && post_elem.is_hyperbolic);
        let theta_inf = (-1.0 / post_elem.eccentricity).clamp(-1.0, 1.0).acos();
        let outgoing_asym = (post_elem.p_hat * theta_inf.cos() + post_elem.q_hat * theta_inf.sin())
            .normalize();
        let (_, terran_vel_win) = body_orbit_state_at(
            terran.orbit.as_ref().unwrap(),
            sol.mu_m3_s2,
            t0 + plan_ares.wait_to_window_s,
        );
        assert!(
            outgoing_asym.dot(terran_vel_win.normalize()) > 0.999,
            "Outer ejection asymptote should align with +v_terran, dot={}",
            outgoing_asym.dot(terran_vel_win.normalize())
        );

        // 2. Inner transfer: Terran -> Cythera.
        let plan_cyth = plan_interplanetary_transfer(
            vessel_pos, vessel_vel, t0, terran, cythera, sol, 102,
        )
        .expect("Terran -> Cythera transfer plan");

        assert_eq!(plan_cyth.target_body_id, "cythera");
        let r2_cyth = cythera.orbit.as_ref().unwrap().semi_major_axis_m;
        let a_t_cyth = 0.5 * (r1 + r2_cyth);
        let expected_vinf_cyth =
            ((sol.mu_m3_s2 * (2.0 / r1 - 1.0 / a_t_cyth)).sqrt() - (sol.mu_m3_s2 / r1).sqrt()).abs();
        let expected_dv_cyth =
            (expected_vinf_cyth.powi(2) + 2.0 * terran.mu_m3_s2 / r_p).sqrt() - v_park;

        assert!((plan_cyth.v_infinity_m_s - expected_vinf_cyth).abs() < 1e-6);
        assert!((plan_cyth.ejection_dv_m_s - expected_dv_cyth).abs() < 1e-6);
        assert!(plan_cyth.ideal_phase_deg < 0.0, "Inner transfer phase should be negative");

        // Verify inner transfer escape asymptote aligns with -v_terran!
        let (b_pos_c, b_vel_c) = KeplerianElements::propagate_two_body(
            vessel_pos,
            vessel_vel,
            terran.mu_m3_s2,
            plan_cyth.node.burn_time_s - t0,
        );
        let dv_vec_c = plan_cyth.node.dv_vector_inertial(b_pos_c, b_vel_c);
        let post_elem_c = KeplerianElements::from_state(
            b_pos_c,
            b_vel_c + dv_vec_c,
            terran.mu_m3_s2,
            terran.radius_m,
        );
        assert!(post_elem_c.valid && post_elem_c.is_hyperbolic);
        let theta_inf_c = (-1.0 / post_elem_c.eccentricity).clamp(-1.0, 1.0).acos();
        let outgoing_asym_c =
            (post_elem_c.p_hat * theta_inf_c.cos() + post_elem_c.q_hat * theta_inf_c.sin())
                .normalize();
        let (_, terran_vel_win_c) = body_orbit_state_at(
            terran.orbit.as_ref().unwrap(),
            sol.mu_m3_s2,
            t0 + plan_cyth.wait_to_window_s,
        );
        assert!(
            outgoing_asym_c.dot(-terran_vel_win_c.normalize()) > 0.999,
            "Inner ejection asymptote should align with -v_terran, dot={}",
            outgoing_asym_c.dot(-terran_vel_win_c.normalize())
        );
    }

    #[test]
    fn plan_interplanetary_rejects_non_siblings() {
        let catalog = load_test_catalog();
        let sol = catalog.body("sol").expect("sol");
        let terran = catalog.body("terran").expect("terran");
        let selene = catalog.body("selene").expect("selene");
        let ares = catalog.body("ares").expect("ares");

        let r_p = terran.radius_m + 150_000.0;
        let v_p = (terran.mu_m3_s2 / r_p).sqrt();
        let pos = DVec3::new(r_p, 0.0, 0.0);
        let vel = DVec3::new(0.0, 0.0, -v_p);

        // Terran -> Selene (planet to its own moon) is NOT interplanetary around Sol
        assert!(
            plan_interplanetary_transfer(pos, vel, 0.0, terran, selene, sol, 201).is_none(),
            "Must reject moon target from parent planet"
        );
        // Selene -> Ares (moon to another planet) is NOT sibling around Sol
        let r_s = selene.radius_m + 40_000.0;
        let v_s = (selene.mu_m3_s2 / r_s).sqrt();
        assert!(
            plan_interplanetary_transfer(
                DVec3::new(r_s, 0.0, 0.0),
                DVec3::new(0.0, 0.0, -v_s),
                0.0,
                selene,
                ares,
                sol,
                202,
            )
            .is_none(),
            "Must reject planet target from a moon"
        );
        // Passing wrong central star (terran instead of sol for terran->ares) must also reject
        assert!(
            plan_interplanetary_transfer(pos, vel, 0.0, terran, ares, terran, 203).is_none(),
            "Must reject mismatched star_body"
        );
    }
}
