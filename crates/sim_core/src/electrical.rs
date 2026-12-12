//! Electrical power simulation (ElectricCharge generation/consumption), planetary umbral eclipse
//! cone geometry, and intra-vessel propellant crossfeed / Asparagus fuel balancing.

use crate::craft::Vessel;
use glam::DVec3;
use serde::{Deserialize, Serialize};
use sim_data::{AttachMode, GameCatalog};
use std::collections::HashMap;

/// Live electrical power telemetry for a vessel (EC stored, generation/load balance, eclipse state).
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
pub struct PowerState {
    pub ec_stored: f64,
    pub ec_capacity: f64,
    pub ec_generation_w: f64,
    pub ec_consumption_w: f64,
    pub ec_net_w: f64,
    pub in_eclipse: bool,
    pub solar_deployed: bool,
    /// `false` when `ec_stored <= 0.01 && ec_capacity > 0.0` (and generation cannot cover load) ->
    /// SAS/avionics disabled!
    pub powered: bool,
}

/// Zero-allocation ASCII case-insensitive substring match (`haystack` contains `needle`).
#[inline]
fn contains_ascii_icase(haystack: &str, needle: &str) -> bool {
    let h = haystack.as_bytes();
    let n = needle.as_bytes();
    if n.is_empty() {
        return true;
    }
    if n.len() > h.len() {
        return false;
    }
    h.windows(n.len())
        .any(|w| w.eq_ignore_ascii_case(n))
}

/// Update an existing resource entry in-place without allocating a `String`, inserting only if absent.
#[inline]
fn set_resource_in_place(
    map: &mut std::collections::BTreeMap<String, f64>,
    key: &str,
    val: f64,
) {
    if let Some(slot) = map.get_mut(key) {
        *slot = val;
    } else {
        map.insert(key.to_string(), val);
    }
}

/// Exact geometric cylinder umbral shadow test against a spherical planetary body centered at origin.
///
/// - `vessel_pos_m`: vessel position in planet-centered inertial coordinates (meters).
/// - `sun_dir_unit`: unit vector pointing **from** the planet **toward** the Sun.
/// - `body_radius_m`: occulting planet radius (meters).
///
/// Returns `true` iff the vessel lies on the anti-solar side (`proj < 0.0`) inside the body's
/// cylindrical umbral shadow (`perp_sq < body_radius_m^2`).
#[inline]
pub fn is_in_planet_shadow(vessel_pos_m: DVec3, sun_dir_unit: DVec3, body_radius_m: f64) -> bool {
    if body_radius_m <= 0.0 || !vessel_pos_m.is_finite() || !sun_dir_unit.is_finite() {
        return false;
    }
    let sun_hat = match sun_dir_unit.try_normalize() {
        Some(v) => v,
        None => return false,
    };
    let proj = vessel_pos_m.dot(sun_hat);
    if proj >= 0.0 {
        return false;
    }
    let perp_sq = (vessel_pos_m.length_squared() - proj * proj).max(0.0);
    perp_sq < body_radius_m * body_radius_m
}

/// Step a vessel's ElectricCharge (EC) subsystem by `dt` seconds.
///
/// Models:
/// - **Planetary umbral shadow:** zero solar input whenever [`is_in_planet_shadow`] is true.
/// - **Solar power generation:**
///   - Sunlit passive trickle: `0.6 W` per command pod even when solar panels are stowed.
///   - Sunlit deployed generation: `8.0 W` per command module and `24.0 W` per dedicated solar part
///     (parts whose id contains `"solar"`), scaled by incidence factor
///     `0.35 + 0.65 * |sin(angle between vessel +Y nose axis and sun_dir)|`.
/// - **Avionics & reaction-wheel loads:**
///   - Base avionics: `0.35 W` per command part.
///   - SAS stabilization overhead: `+0.45 W` when `sas_active` is true.
///   - Reaction wheel slewing load: `+4.5 W * torque_cmd_mag.clamp(0.0, 1.0)`.
/// - **Proportional battery charging/draining:** updates `resources_m3["ec"]` across all EC-storing
///   parts cleanly in `[0.0, capacity]` without underflow or overflow.
#[allow(clippy::too_many_arguments)]
pub fn step_electrical_system(
    vessel: &mut Vessel,
    catalog: &GameCatalog,
    sun_dir: DVec3,
    body_radius_m: f64,
    sas_active: bool,
    torque_cmd_mag: f64,
    solar_deployed: bool,
    dt: f64,
) -> PowerState {
    let sun_hat = sun_dir.normalize_or(DVec3::X);
    let in_eclipse = is_in_planet_shadow(vessel.pos, sun_hat, body_radius_m);

    // Incidence scaling: solar arrays extend laterally from the cylindrical hull (+Y = nose),
    // so peak illumination occurs when sun_dir is perpendicular to the vessel nose axis (+Y).
    let nose_world = (vessel.rot * DVec3::Y).normalize_or(DVec3::Y);
    let cos_angle = nose_world.dot(sun_hat).clamp(-1.0, 1.0);
    let sin_angle_abs = (1.0 - cos_angle * cos_angle).max(0.0).sqrt();
    let incidence_factor = 0.35 + 0.65 * sin_angle_abs;

    let mut ec_stored = 0.0_f64;
    let mut ec_capacity = 0.0_f64;
    let mut ec_generation_w = 0.0_f64;
    let mut command_part_count = 0.0_f64;

    for p in &vessel.parts {
        let sym = p.symmetry_count.max(1) as f64;
        let cap = p.capacities_m3.get("ec").copied().unwrap_or(0.0).max(0.0);
        let stored = p
            .resources_m3
            .get("ec")
            .copied()
            .unwrap_or(0.0)
            .clamp(0.0, cap);
        ec_capacity += cap;
        ec_stored += stored;

        let is_command = catalog
            .part(&p.part_id)
            .map(|d| d.has_command())
            .unwrap_or(false);
        if p.part_id=="rtg_compact" { ec_generation_w+=5.0*sym; }
        let is_dedicated_solar = contains_ascii_icase(&p.part_id, "solar");

        if is_command {
            command_part_count += sym;
        }

        if !in_eclipse {
            if is_dedicated_solar {
                if solar_deployed {
                    ec_generation_w += (if p.part_id=="solar_large" {60.0} else {24.0}) * sym * incidence_factor;
                }
            } else if is_command {
                if solar_deployed {
                    ec_generation_w += 8.0 * sym * incidence_factor;
                } else {
                    ec_generation_w += 0.6 * sym;
                }
            }
        }
    }

    let torque_mag = if torque_cmd_mag.is_finite() {
        torque_cmd_mag.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let mut ec_consumption_w = 0.35 * command_part_count;
    if sas_active && command_part_count > 0.0 {
        ec_consumption_w += 0.45;
    }
    if torque_mag > 1e-6 && command_part_count > 0.0 {
        ec_consumption_w += 4.5 * torque_mag;
    }

    let ec_net_w = ec_generation_w - ec_consumption_w;
    let dt_pos = if dt.is_finite() && dt > 0.0 { dt } else { 0.0 };

    if dt_pos > 0.0 && ec_capacity > 1e-9 && ec_net_w.abs() > 1e-12 {
        let delta_ec = ec_net_w * dt_pos;
        if delta_ec > 0.0 {
            let total_headroom = (ec_capacity - ec_stored).max(0.0);
            if total_headroom > 1e-12 {
                let to_add = delta_ec.min(total_headroom);
                for p in &mut vessel.parts {
                    let cap = p.capacities_m3.get("ec").copied().unwrap_or(0.0).max(0.0);
                    if cap <= 0.0 {
                        continue;
                    }
                    let cur = p
                        .resources_m3
                        .get("ec")
                        .copied()
                        .unwrap_or(0.0)
                        .clamp(0.0, cap);
                    let headroom = (cap - cur).max(0.0);
                    if headroom > 0.0 {
                        let add = to_add * (headroom / total_headroom);
                        let updated = (cur + add).clamp(0.0, cap);
                        set_resource_in_place(&mut p.resources_m3, "ec", updated);
                    }
                }
            }
        } else {
            let need = (-delta_ec).min(ec_stored);
            if ec_stored > 1e-12 && need > 0.0 {
                for p in &mut vessel.parts {
                    let cap = p.capacities_m3.get("ec").copied().unwrap_or(0.0).max(0.0);
                    if cap <= 0.0 {
                        continue;
                    }
                    let cur = p
                        .resources_m3
                        .get("ec")
                        .copied()
                        .unwrap_or(0.0)
                        .clamp(0.0, cap);
                    if cur > 0.0 {
                        let take = need * (cur / ec_stored);
                        let updated = (cur - take).clamp(0.0, cap);
                        set_resource_in_place(&mut p.resources_m3, "ec", updated);
                    }
                }
            }
        }

        // Re-sum post-step EC accurately to eliminate any floating-point rounding drift.
        ec_stored = 0.0;
        for p in &vessel.parts {
            let cap = p.capacities_m3.get("ec").copied().unwrap_or(0.0).max(0.0);
            if cap > 0.0 {
                ec_stored += p
                    .resources_m3
                    .get("ec")
                    .copied()
                    .unwrap_or(0.0)
                    .clamp(0.0, cap);
            }
        }
    }

    let powered = (ec_capacity <= 0.0)
        || (ec_stored > 0.01)
        || (ec_generation_w >= ec_consumption_w);

    PowerState {
        ec_stored,
        ec_capacity,
        ec_generation_w,
        ec_consumption_w,
        ec_net_w,
        in_eclipse,
        solar_deployed,
        powered,
    }
}

/// Safely transfer up to `amount_m3` of `resource_id` from part `from_uid` to part `to_uid`.
///
/// - Clamps cleanly by source availability and target headroom (`capacity - current`).
/// - Marks `vessel.mark_mass_dirty()` whenever a non-zero transfer occurs.
/// - Returns the actual transferred volume in `m^3` (or EC units for massless `"ec"`).
pub fn transfer_propellant(
    vessel: &mut Vessel,
    from_uid: u64,
    to_uid: u64,
    resource_id: &str,
    amount_m3: f64,
) -> f64 {
    if from_uid == to_uid || !amount_m3.is_finite() || amount_m3 <= 0.0 {
        return 0.0;
    }

    let Some(from_idx) = vessel.parts.iter().position(|p| p.uid == from_uid) else {
        return 0.0;
    };
    let Some(to_idx) = vessel.parts.iter().position(|p| p.uid == to_uid) else {
        return 0.0;
    };

    let src_cap = vessel.parts[from_idx]
        .capacities_m3
        .get(resource_id)
        .copied()
        .unwrap_or(0.0)
        .max(0.0);
    let src_avail = vessel.parts[from_idx]
        .resources_m3
        .get(resource_id)
        .copied()
        .unwrap_or(0.0)
        .clamp(0.0, src_cap.max(0.0));
    if src_avail <= 1e-12 {
        return 0.0;
    }

    let dst_cap = vessel.parts[to_idx]
        .capacities_m3
        .get(resource_id)
        .copied()
        .unwrap_or(0.0)
        .max(0.0);
    if dst_cap <= 1e-12 {
        return 0.0;
    }
    let dst_cur = vessel.parts[to_idx]
        .resources_m3
        .get(resource_id)
        .copied()
        .unwrap_or(0.0)
        .clamp(0.0, dst_cap);
    let dst_headroom = (dst_cap - dst_cur).max(0.0);
    if dst_headroom <= 1e-12 {
        return 0.0;
    }

    let moved = amount_m3.min(src_avail).min(dst_headroom);
    if moved <= 1e-12 {
        return 0.0;
    }

    set_resource_in_place(
        &mut vessel.parts[from_idx].resources_m3,
        resource_id,
        (src_avail - moved).max(0.0),
    );
    set_resource_in_place(
        &mut vessel.parts[to_idx].resources_m3,
        resource_id,
        (dst_cur + moved).min(dst_cap),
    );
    vessel.mark_mass_dirty();
    moved
}

/// Automatically crossfeed propellants from radially attached outer booster tanks into their
/// parent core tank (or parent's parent across a radial decoupler) whenever the outer tank has
/// propellant and the inner core tank of the same propellant type has headroom.
///
/// Preserves total propellant mass identically and supports Asparagus staging topologies where
/// outer tanks are mounted either directly via `AttachMode::Radial` on a core tank or attached to
/// a radial decoupler mounted on the core tank.
pub fn step_asparagus_crossfeed(vessel: &mut Vessel, catalog: &GameCatalog) {
    if vessel.destroyed || vessel.parts.len() < 2 {
        return;
    }
    // Zero-allocation fast path: only run crossfeed when at least one radial part
    // (or a part mounted beneath a radial decoupler) actually carries propellant capacity!
    // In particular, if no radial part has propellant capacity AND no part is a child of a radial
    // part that has propellant capacity, skip all HashMap allocations completely.
    let mut has_radial_propellant = false;
    let mut has_radial_non_prop = false;
    for p in &vessel.parts {
        if p.attach_mode == AttachMode::Radial {
            let has_prop = p.capacities_m3.iter().any(|(res_id, &cap)| {
                cap > 1e-9
                    && catalog
                        .resource(res_id)
                        .is_some_and(|r| r.density_kg_per_m3 > 0.0)
            });
            if has_prop {
                has_radial_propellant = true;
                break;
            } else {
                has_radial_non_prop = true;
            }
        }
    }
    if !has_radial_propellant {
        if !has_radial_non_prop {
            return;
        }
        // Check zero-alloc whether any part with propellant capacity has a radial ancestor
        // (e.g. a stack tank hanging under a radial decoupler). Core rockets with radial fins
        // exit right here with zero allocations!
        let mut any_tank_under_radial = false;
        for p in &vessel.parts {
            let has_prop = p.capacities_m3.iter().any(|(res_id, &cap)| {
                cap > 1e-9
                    && catalog
                        .resource(res_id)
                        .is_some_and(|r| r.density_kg_per_m3 > 0.0)
            });
            if !has_prop {
                continue;
            }
            let mut cur_parent = p.parent_uid;
            for _ in 0..16 {
                let Some(pid) = cur_parent else {
                    break;
                };
                if let Some(parent) = vessel.parts.iter().find(|q| q.uid == pid) {
                    if parent.attach_mode == AttachMode::Radial {
                        any_tank_under_radial = true;
                        break;
                    }
                    cur_parent = parent.parent_uid;
                } else {
                    break;
                }
            }
            if any_tank_under_radial {
                break;
            }
        }
        if !any_tank_under_radial {
            return;
        }
    }

    // Build quick lookup uid -> (parent_uid, attach_mode, has_propellant_capacity)
    let mut parent_of: HashMap<u64, Option<u64>> = HashMap::with_capacity(vessel.parts.len());
    let mut mode_of: HashMap<u64, AttachMode> = HashMap::with_capacity(vessel.parts.len());
    let mut has_prop_tank: HashMap<u64, bool> = HashMap::with_capacity(vessel.parts.len());

    for p in &vessel.parts {
        parent_of.insert(p.uid, p.parent_uid);
        mode_of.insert(p.uid, p.attach_mode);
        let prop_cap = p.capacities_m3.iter().any(|(res_id, &cap)| {
            cap > 1e-9
                && catalog
                    .resource(res_id)
                    .map(|r| r.density_kg_per_m3 > 0.0)
                    .unwrap_or(false)
        });
        has_prop_tank.insert(p.uid, prop_cap);
    }

    // Collect (outer_uid, core_uid, resource_id, amount_m3) transfers so we avoid aliasing borrows.
    let mut planned: Vec<(u64, u64, String, f64)> = Vec::new();

    for p in &vessel.parts {
        if !has_prop_tank.get(&p.uid).copied().unwrap_or(false) {
            continue;
        }
        // Determine if this tank belongs to a radial branch (either mounted radially itself, or
        // mounted under a radial decoupler/tank chain). Walk up to the nearest ancestor core tank
        // separated by a radial attachment.
        let mut cur = p.uid;
        let mut crossed_radial = false;
        let mut target_core_uid = None;
        for _ in 0..16 {
            let mode = mode_of.get(&cur).copied().unwrap_or(AttachMode::Root);
            if mode == AttachMode::Radial {
                crossed_radial = true;
            }
            let Some(Some(parent)) = parent_of.get(&cur) else {
                break;
            };
            if crossed_radial && has_prop_tank.get(parent).copied().unwrap_or(false) {
                target_core_uid = Some(*parent);
                break;
            }
            cur = *parent;
        }

        let Some(core_uid) = target_core_uid else {
            continue;
        };

        for (res_id, &stored) in &p.resources_m3 {
            if stored <= 1e-12 {
                continue;
            }
            let is_propellant = catalog
                .resource(res_id)
                .map(|r| r.density_kg_per_m3 > 0.0)
                .unwrap_or(false);
            if !is_propellant {
                continue;
            }
            planned.push((p.uid, core_uid, res_id.clone(), stored));
        }
    }

    for (from_uid, to_uid, res_id, avail) in planned {
        let _ = transfer_propellant(vessel, from_uid, to_uid, &res_id, avail);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::DQuat;
    use sim_data::{AttachMode, GameCatalog, PartInstance, VesselBlueprint};
    use std::path::PathBuf;
    use std::sync::Arc;

    fn test_catalog() -> Arc<GameCatalog> {
        let data_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .parent()
            .unwrap()
            .join("data");
        GameCatalog::load_from_dir(data_dir).expect("load game catalog")
    }

    fn make_pod_vessel(catalog: &GameCatalog) -> Vessel {
        let bp = VesselBlueprint {
            name: "Electrical Test Pod".into(),
            description: String::new(),
            target_body_id: "terran".into(),
            parts: vec![PartInstance {
                uid: 1,
                part_id: "pod_mk1".into(),
                parent_uid: None,
                attach_mode: AttachMode::Root,
                local_offset: [0.0, 0.0, 0.0],
                symmetry_count: 1,
                stage_index: 0,
                fuel_fill_ratio: 1.0,
                radius_scale: 1.0,
                height_scale: 1.0,
                local_rotation_deg: [0.0; 3],
            }],
        };
        let mut v = Vessel::from_blueprint(&bp, catalog).expect("build pod vessel");
        v.landed = false;
        v.rot = DQuat::IDENTITY;
        v
    }

    #[test]
    fn sunlit_solar_charging_restores_battery() {
        let catalog = test_catalog();
        let mut vessel = make_pod_vessel(&catalog);
        // Place vessel on sunlit +X side at 120 km altitude above Terran (R = 600 km)
        let r_body = 600_000.0;
        vessel.pos = DVec3::new(r_body + 120_000.0, 0.0, 0.0);
        // Drain battery halfway so charging is observable
        vessel.parts[0].resources_m3.insert("ec".into(), 75.0);

        let sun_dir = DVec3::X;
        let state = step_electrical_system(&mut vessel, &catalog, sun_dir, r_body, true, 0.0, true, 10.0);

        assert!(!state.in_eclipse, "sunlit side must not be in eclipse");
        assert!(state.solar_deployed);
        assert!(state.powered);
        // Nose is +Y, sun is +X -> perpendicular -> sin(angle) = 1.0 -> incidence = 1.0 -> 8.0 W
        assert!(
            (state.ec_generation_w - 8.0).abs() < 1e-6,
            "expected 8.0 W generation, got {}",
            state.ec_generation_w
        );
        // Consumption = 0.35 (base) + 0.45 (SAS) = 0.80 W -> net = +7.20 W -> +72.0 EC over 10 s
        assert!((state.ec_consumption_w - 0.80).abs() < 1e-6);
        assert!((state.ec_net_w - 7.20).abs() < 1e-6);
        assert!(
            (state.ec_stored - 147.0).abs() < 1e-6,
            "expected 147.0 EC stored, got {}",
            state.ec_stored
        );
        assert!((state.ec_capacity - 150.0).abs() < 1e-6);
    }

    #[test]
    fn earth_umbral_shadow_eclipse_geometry() {
        let r_body = 600_000.0;
        let sun_dir = DVec3::X;

        // Sunlit day side -> never in shadow
        assert!(!is_in_planet_shadow(
            DVec3::new(r_body + 120_000.0, 0.0, 0.0),
            sun_dir,
            r_body
        ));
        // Terminator plane (proj == 0) -> sunlit
        assert!(!is_in_planet_shadow(
            DVec3::new(0.0, r_body + 120_000.0, 0.0),
            sun_dir,
            r_body
        ));
        // Deep behind planet inside umbral cylinder (perp = 200 km < 600 km) -> in eclipse
        assert!(is_in_planet_shadow(
            DVec3::new(-(r_body + 120_000.0), 200_000.0, 0.0),
            sun_dir,
            r_body
        ));
        // Behind planet but outside umbral cylinder (perp = 650 km > 600 km) -> sunlit
        assert!(!is_in_planet_shadow(
            DVec3::new(-(r_body + 120_000.0), 650_000.0, 0.0),
            sun_dir,
            r_body
        ));

        // Verify step_electrical_system produces 0 W solar generation in eclipse
        let catalog = test_catalog();
        let mut vessel = make_pod_vessel(&catalog);
        vessel.pos = DVec3::new(-(r_body + 120_000.0), 0.0, 0.0);
        let state = step_electrical_system(&mut vessel, &catalog, sun_dir, r_body, true, 0.5, true, 5.0);
        assert!(state.in_eclipse);
        assert_eq!(state.ec_generation_w, 0.0);
        assert!(state.ec_net_w < 0.0);
        assert!(state.ec_stored < 150.0);
    }

    #[test]
    fn battery_depletion_in_eclipse_disables_powered() {
        let catalog = test_catalog();
        let mut vessel = make_pod_vessel(&catalog);
        let r_body = 600_000.0;
        // Put craft deep in umbral shadow with low battery and heavy reaction-wheel torque load
        vessel.pos = DVec3::new(-(r_body + 120_000.0), 0.0, 0.0);
        vessel.parts[0].resources_m3.insert("ec".into(), 2.0);

        // Load = 0.35 + 0.45 + 4.5*1.0 = 5.30 W -> 2.0 EC drains completely within 1.0 s
        let state = step_electrical_system(
            &mut vessel,
            &catalog,
            DVec3::X,
            r_body,
            true,
            1.0,
            true,
            1.0,
        );
        assert!(state.in_eclipse);
        assert!(state.ec_stored <= 1e-9, "EC must clamp cleanly to 0, got {}", state.ec_stored);
        assert!(
            !state.powered,
            "vessel with depleted EC in eclipse must report powered == false"
        );
    }

    #[test]
    fn propellant_crossfeed_and_asparagus_conserve_mass() {
        let catalog = test_catalog();
        let bp = VesselBlueprint {
            name: "Asparagus Crossfeed Rocket".into(),
            description: String::new(),
            target_body_id: "terran".into(),
            parts: vec![
                PartInstance {
                    uid: 1,
                    part_id: "pod_mk1".into(),
                    parent_uid: None,
                    attach_mode: AttachMode::Root,
                    local_offset: [0.0, 0.0, 0.0],
                    symmetry_count: 1,
                    stage_index: 0,
                    fuel_fill_ratio: 1.0,
                    radius_scale: 1.0,
                    height_scale: 1.0,
                    local_rotation_deg: [0.0; 3],
                },
                PartInstance {
                    uid: 2,
                    part_id: "tank_rp1_large".into(),
                    parent_uid: Some(1),
                    attach_mode: AttachMode::Bottom,
                    local_offset: [0.0, -3.675, 0.0],
                    symmetry_count: 1,
                    stage_index: 1,
                    fuel_fill_ratio: 0.5, // Core tank half empty -> has headroom
                    radius_scale: 1.0,
                    height_scale: 1.0,
                    local_rotation_deg: [0.0; 3],
                },
                PartInstance {
                    uid: 3,
                    part_id: "decoupler_radial".into(),
                    parent_uid: Some(2),
                    attach_mode: AttachMode::Radial,
                    local_offset: [0.90, 0.0, 0.0],
                    symmetry_count: 2,
                    stage_index: 2,
                    fuel_fill_ratio: 1.0,
                    radius_scale: 1.0,
                    height_scale: 1.0,
                    local_rotation_deg: [0.0; 3],
                },
                PartInstance {
                    uid: 4,
                    part_id: "tank_rp1_radial".into(),
                    parent_uid: Some(3),
                    attach_mode: AttachMode::Radial,
                    local_offset: [0.66, 0.0, 0.0],
                    symmetry_count: 2,
                    stage_index: 2,
                    fuel_fill_ratio: 1.0, // Outer radial booster tanks full
                    radius_scale: 1.0,
                    height_scale: 1.0,
                    local_rotation_deg: [0.0; 3],
                },
            ],
        };
        let mut vessel = Vessel::from_blueprint(&bp, &catalog).expect("build asparagus rocket");
        vessel.recompute_mass_properties(&catalog);
        let initial_mass = vessel.mass_props.total_mass_kg;
        let initial_lox: f64 = vessel
            .parts
            .iter()
            .map(|p| p.resources_m3.get("lox").copied().unwrap_or(0.0))
            .sum();
        let initial_rp1: f64 = vessel
            .parts
            .iter()
            .map(|p| p.resources_m3.get("rp1").copied().unwrap_or(0.0))
            .sum();

        // Manual transfer of 0.5 m^3 LOX from outer (4) to core (2)
        let moved = transfer_propellant(&mut vessel, 4, 2, "lox", 0.5);
        assert!((moved - 0.5).abs() < 1e-9);
        vessel.recompute_mass_properties(&catalog);
        assert!(
            (vessel.mass_props.total_mass_kg - initial_mass).abs() < 1e-6,
            "manual propellant transfer must conserve total vessel mass"
        );

        // Automatic Asparagus crossfeed fills the remaining headroom of core tank (2) from radial tank (4)
        step_asparagus_crossfeed(&mut vessel, &catalog);
        vessel.recompute_mass_properties(&catalog);

        let final_lox: f64 = vessel
            .parts
            .iter()
            .map(|p| p.resources_m3.get("lox").copied().unwrap_or(0.0))
            .sum();
        let final_rp1: f64 = vessel
            .parts
            .iter()
            .map(|p| p.resources_m3.get("rp1").copied().unwrap_or(0.0))
            .sum();

        assert!((final_lox - initial_lox).abs() < 1e-9);
        assert!((final_rp1 - initial_rp1).abs() < 1e-9);
        assert!(
            (vessel.mass_props.total_mass_kg - initial_mass).abs() < 1e-6,
            "asparagus crossfeed must conserve total vessel mass identically"
        );

        // Core tank (uid=2) should now be completely topped off to capacity!
        let core = vessel.parts.iter().find(|p| p.uid == 2).unwrap();
        assert!(
            (core.resources_m3["lox"] - core.capacities_m3["lox"]).abs() < 1e-9,
            "core LOX tank should be filled by radial crossfeed"
        );
        assert!(
            (core.resources_m3["rp1"] - core.capacities_m3["rp1"]).abs() < 1e-9,
            "core RP-1 tank should be filled by radial crossfeed"
        );
    }
}
