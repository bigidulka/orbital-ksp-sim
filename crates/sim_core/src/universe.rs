//! Persistent multi-vessel universe, parallel atmospheric booster recovery (zero 2.3 km physics
//! bubble deletion), orbital rendezvous closest-approach solver, and momentum-conserving magnetic
//! docking / undocking.

use crate::atmosphere::sample_atmosphere;
use crate::craft::{RuntimePart, Vessel};
use crate::orbit::KeplerianElements;
use crate::world::rk4_translate;
use glam::{DQuat, DVec3};
use serde::{Deserialize, Serialize};
use sim_data::{AttachMode, BodyDef, GameCatalog, PartInstance, VesselBlueprint};
use std::collections::{HashMap, HashSet};

/// Maximum separation distance (meters) allowed for magnetic docking capture.
pub const DOCKING_MAX_DISTANCE_M: f64 = 25.0;
/// Maximum relative velocity (m/s) allowed for magnetic docking capture.
pub const DOCKING_MAX_REL_SPEED_M_S: f64 = 2.0;
/// Recommended relative velocity (m/s) for the "docking ready" HUD indicator.
pub const DOCKING_READY_REL_SPEED_M_S: f64 = 1.5;
/// Gentle linear separation impulse (m/s) applied between vessels on undocking.
pub const UNDOCK_SEPARATION_DV_M_S: f64 = 0.45;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CrewMember {
    #[serde(default)] pub samples: Vec<crate::world::expedition::SurfaceSample>,
    pub id: u64,
    pub name: String,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct VesselRuntimeState {
    /// Origin markers survive docking, undocking and switching craft.
    #[serde(default)]
    pub practice: bool,
    #[serde(default)]
    pub service: bool,
    pub aero_overstress_timer_s: f64,
    pub last_aero_stress_ratio: f64,
    pub aero_state: crate::AeroState,
    pub encounter_check_accum_s: f64,
    pub orbit_sample_accum_s: f64,
    pub paid_launch_cost:f64,
    pub node: Option<crate::ManeuverNode>,
    pub queue: Vec<crate::ManeuverNode>,
    pub sas: crate::SasPid,
    pub autopilot: crate::GravityTurnAutopilot,
    pub groups: crate::ActionGroupBank,
    pub crossfeed_off: bool,
    pub auto_burn: bool,
    pub landing_assist: bool,
    pub stats: crate::MissionStats,
    pub crew: Vec<CrewMember>,
    pub eva_parent: Option<u64>,
    pub docked: Vec<DockedModule>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DockedModule {
    #[serde(default)] pub capacity: usize,
    pub root: u64,
    pub id: u64,
    pub name: String,
    pub runtime: VesselRuntimeState,
}

pub fn seats(v: &Vessel) -> usize {
    v.parts.iter().map(|p| match p.part_id.as_str() {
        "pod_mk1" | "pod_return" => 1,
        "pod_lander_can" => 2,
        "pod_heavy_orbital" => 3,
        "pod_habitat" | "pod_starship_nose" => 4,
        _ => 0,
    }).sum()
}

impl VesselRuntimeState {
    fn new(v: &Vessel, id: u64) -> Self {
        let mut state = Self::default();
        if seats(v) > 0 {
            state.crew.push(CrewMember { samples:Vec::new(),id, name: format!("Pilot {id}") });
        }
        state
    }
}

/// One persistent spacecraft, orbital station, or reusable booster tracked in the universe.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrackedVessel {
    #[serde(default)]
    pub runtime: VesselRuntimeState,
    pub id: u64,
    pub body_id: String,
    pub vessel: Vessel,
    pub is_booster: bool,
    pub solar_deployed: bool,
}

/// Complete persistent multi-vessel state holding the active player vessel, optional rendezvous
/// target, and all background craft / reusable boosters across the system.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UniverseState {
    pub active_vessel_id: u64,
    pub target_vessel_id: Option<u64>,
    pub vessels: Vec<TrackedVessel>,
    pub next_vessel_id: u64,
}

/// Live orbital rendezvous solution between the active spacecraft and a targeted vessel.
#[derive(Debug, Clone, Copy)]
pub struct RendezvousInfo {
    pub target_vessel_id: u64,
    pub current_distance_m: f64,
    pub relative_speed_m_s: f64,
    pub closest_approach_m: f64,
    pub time_to_closest_s: f64,
    /// `true` when `current_distance_m < 25.0 && relative_speed_m_s < 1.5`.
    pub docking_ready: bool,
}

impl UniverseState {
    /// Initialize a persistent universe with a single active vessel (assigned `id = 1`).
    pub fn new_with_active(body_id: String, vessel: Vessel) -> Self {
        let tracked = TrackedVessel {
            runtime: VesselRuntimeState::new(&vessel,1),
            id: 1,
            body_id,
            vessel,
            is_booster: false,
            solar_deployed: false,
        };
        Self {
            active_vessel_id: 1,
            target_vessel_id: None,
            vessels: vec![tracked],
            next_vessel_id: 2,
        }
    }

    /// Borrow the currently active `TrackedVessel`.
    pub fn active_vessel(&self) -> Option<&TrackedVessel> {
        self.vessels.iter().find(|v| v.id == self.active_vessel_id)
    }

    /// Mutably borrow the currently active `TrackedVessel`.
    pub fn active_vessel_mut(&mut self) -> Option<&mut TrackedVessel> {
        self.vessels
            .iter_mut()
            .find(|v| v.id == self.active_vessel_id)
    }

    /// Borrow any tracked vessel by ID.
    pub fn get_vessel(&self, id: u64) -> Option<&TrackedVessel> {
        self.vessels.iter().find(|v| v.id == id)
    }

    /// Borrow the currently targeted vessel (if any).
    pub fn target_vessel(&self) -> Option<&TrackedVessel> {
        let tid = self.target_vessel_id?;
        self.get_vessel(tid)
    }

    /// Spawn a persistent background vessel (station, probe, or detached reusable first-stage
    /// booster) and return its unique vessel ID.
    pub fn spawn_background_vessel(
        &mut self,
        body_id: String,
        vessel: Vessel,
        is_booster: bool,
    ) -> u64 {
        let practice = self.active_vessel().is_some_and(|active| active.runtime.practice);
        let id = self.next_vessel_id;
        self.next_vessel_id = self.next_vessel_id.saturating_add(1);
        self.vessels.push(TrackedVessel {
            runtime: VesselRuntimeState {
                practice,
                ..VesselRuntimeState::new(&vessel, id)
            },
            id,
            body_id,
            vessel,
            is_booster,
            solar_deployed: !is_booster,
        });
        id
    }

    /// Spawn a persistent circular-LEO rendezvous target (`"Orbital Station Alpha"`) built from
    /// real catalog parts (`pod_heavy_orbital` + `tank_methalox_small` + `decoupler_125`, falling
    /// back gracefully if a pod variant is absent) in the equatorial XZ plane at altitude `alt_m`
    /// and angular phase `phase_offset_rad` (prograde `+X -> -Z`).
    pub fn spawn_target_station_in_leo(
        &mut self,
        catalog: &GameCatalog,
        body: &BodyDef,
        alt_m: f64,
        phase_offset_rad: f64,
    ) -> Result<u64, String> {
        if !alt_m.is_finite() || alt_m <= 0.0 {
            return Err(format!("Station orbital altitude must be positive, got {alt_m}"));
        }

        // Select verified catalog parts for Orbital Station Alpha.
        let pod_id = if catalog.part("pod_heavy_orbital").is_some() {
            "pod_heavy_orbital"
        } else if catalog.part("pod_mk1").is_some() {
            "pod_mk1"
        } else {
            return Err("No command pod part available in catalog for target station".to_string());
        };
        let tank_id = if catalog.part("tank_methalox_small").is_some() {
            "tank_methalox_small"
        } else {
            return Err("Missing 'tank_methalox_small' part in catalog for target station".to_string());
        };
        let decoupler_id = if catalog.part("decoupler_125").is_some() {
            "decoupler_125"
        } else {
            return Err("Missing 'decoupler_125' part in catalog for target station".to_string());
        };

        let pod_h = catalog.part(pod_id).unwrap().dimensions.height;
        let tank_h = catalog.part(tank_id).unwrap().dimensions.height;
        let dec_h = catalog.part(decoupler_id).unwrap().dimensions.height;

        let bp = VesselBlueprint {
            name: "Orbital Station Alpha".to_string(),
            description: "Persistent circular-LEO research & docking station.".to_string(),
            target_body_id: body.id.clone(),
            parts: vec![
                PartInstance {
                    uid: 1,
                    part_id: pod_id.to_string(),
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
                    part_id: tank_id.to_string(),
                    parent_uid: Some(1),
                    attach_mode: AttachMode::Bottom,
                    local_offset: [0.0, -0.5 * (pod_h + tank_h), 0.0],
                    symmetry_count: 1,
                    stage_index: 0,
                    fuel_fill_ratio: 1.0,
                    radius_scale: 1.0,
                    height_scale: 1.0,
                    local_rotation_deg: [0.0; 3],
                },
                PartInstance {
                    uid: 3,
                    part_id: decoupler_id.to_string(),
                    parent_uid: Some(2),
                    attach_mode: AttachMode::Bottom,
                    local_offset: [0.0, -0.5 * (tank_h + dec_h), 0.0],
                    symmetry_count: 1,
                    stage_index: 0,
                    fuel_fill_ratio: 1.0,
                    radius_scale: 1.0,
                    height_scale: 1.0,
                    local_rotation_deg: [0.0; 3],
                },
            ],
        };

        let mut station = Vessel::from_blueprint(&bp, catalog)?;
        station.landed = false;
        station.splashed = false;
        station.rcs_enabled = true;

        // Equatorial circular prograde orbit (+Y = North pole, prograde moves +X -> -Z):
        // At angle phi, r_hat = (cos phi, 0, -sin phi), t_hat = (-sin phi, 0, -cos phi).
        let r_orb = body.radius_m + alt_m;
        let v_circ = (body.mu_m3_s2 / r_orb).sqrt();
        let (sin_p, cos_p) = phase_offset_rad.sin_cos();
        let r_hat = DVec3::new(cos_p, 0.0, -sin_p);
        let t_hat = DVec3::new(-sin_p, 0.0, -cos_p);

        station.pos = r_hat * r_orb;
        station.vel = t_hat * v_circ;
        // Align station +Y nose prograde along orbital velocity vector.
        station.rot = DQuat::from_rotation_arc(DVec3::Y, t_hat).normalize();
        station.ang_vel = DVec3::ZERO;
        station.recompute_mass_properties(catalog);

        let id = self.spawn_background_vessel(body.id.clone(), station, false);
        self.vessels.last_mut().unwrap().runtime.service = true;
        Ok(id)
    }

    /// Cleanly switch player control to any persistent vessel (e.g. a detached reusable booster or
    /// an orbital station). Returns a reference to the newly active `TrackedVessel` and its
    /// `body_id`. If the new active vessel was previously set as `target_vessel_id`, clears the
    /// self-target automatically.
    pub fn switch_active_vessel(&mut self, target_id: u64) -> Option<(&TrackedVessel, String)> {
        let idx = self.vessels.iter().position(|v| v.id == target_id)?;
        self.active_vessel_id = target_id;
        if self.target_vessel_id == Some(target_id) {
            self.target_vessel_id = None;
        }
        let body_id = self.vessels[idx].body_id.clone();
        Some((&self.vessels[idx], body_id))
    }

    /// Propagate all non-active persistent vessels (`id != active_vessel_id`) by `dt` seconds.
    ///
    /// - **Exoatmospheric flight (`alt >= atmo_max`):** exact analytical two-body Kepler
    ///   propagation ([`KeplerianElements::propagate_two_body`]) with machine-precision energy and
    ///   angular-momentum conservation (zero orbital drift!).
    /// - **Atmospheric flight (`alt < atmo_max` and `!landed`):** lightweight RK4 translational
    ///   integration with real atmospheric drag + body-rotation surface airspeed, preserving
    ///   detached reusable boosters at *any* distance from the active craft (no 2.3 km deletion
    ///   bubble!) and settling them safely on the ground when they touch down.
    /// - **Landed vessels:** rotate smoothly with the parent planet surface.
    pub fn step_background_vessels(&mut self, catalog: &GameCatalog, dt: f64) {
        if !dt.is_finite() || dt <= 0.0 {
            return;
        }

        let active_id = self.active_vessel_id;
        for tv in &mut self.vessels {
            if tv.id == active_id || tv.vessel.destroyed {
                continue;
            }
            let Some(body) = catalog.body(&tv.body_id) else {
                continue;
            };

            let r_body = body.radius_m;
            let mu = body.mu_m3_s2;
            let omega = body.angular_velocity_rad_s();
            let omega_vec = DVec3::new(0.0, omega, 0.0);

            if tv.vessel.landed {
                // Keep landed background vessels rotating cleanly with the planetary surface.
                let rot_step = DQuat::from_rotation_y(omega * dt);
                tv.vessel.pos = rot_step * tv.vessel.pos;
                tv.vessel.vel = omega_vec.cross(tv.vessel.pos);
                tv.vessel.rot = (rot_step * tv.vessel.rot).normalize();
                tv.vessel.ang_vel = DVec3::ZERO;
                continue;
            }

            let r_mag = tv.vessel.pos.length().max(1.0);
            let alt_m = r_mag - r_body;
            let atmo_max = body
                .atmosphere
                .as_ref()
                .map(|a| a.max_altitude_m)
                .unwrap_or(0.0);

            if alt_m >= atmo_max {
                // Analytical on-rails Kepler propagation above atmosphere (zero drift!).
                let (new_pos, new_vel) =
                    KeplerianElements::propagate_two_body(tv.vessel.pos, tv.vessel.vel, mu, dt);
                tv.vessel.pos = new_pos;
                tv.vessel.vel = new_vel;

                // Keep free-drifting attitude smooth without numerical blowup.
                let ang = tv.vessel.ang_vel.length() * dt;
                if ang > 1e-9 {
                    let axis = tv.vessel.ang_vel.normalize();
                    tv.vessel.rot =
                        (tv.vessel.rot * DQuat::from_axis_angle(axis, ang)).normalize();
                }
            } else {
                // Inside atmosphere: sub-stepped RK4 with real gravity + J2 + aerodynamic drag
                // so detached reusable boosters fly true ballistic/reentry arcs and never vanish!
                tv.vessel.recompute_mass_properties(catalog);
                let mass = tv.vessel.mass_props.total_mass_kg.max(10.0);
                let drag_area = (tv.vessel.mass_props.effective_drag_area
                    + tv.vessel.mass_props.parachute_drag_area)
                    .max(0.08);
                let com_above_bottom =
                    (tv.vessel.mass_props.com_body.y - tv.vessel.mass_props.bottom_extent_m)
                        .max(0.5);

                let sub_steps = ((dt / 0.25).ceil() as usize).clamp(1, 32);
                let h = dt / (sub_steps as f64);

                for _ in 0..sub_steps {
                    let cur_r = tv.vessel.pos.length().max(1.0);
                    let cur_alt = cur_r - r_body;
                    let atmo = sample_atmosphere(body.atmosphere.as_ref(), cur_alt);
                    let v_air = tv.vessel.vel - omega_vec.cross(tv.vessel.pos);
                    let v_air_len = v_air.length();

                    let drag_accel = if atmo.density_kg_m3 > 1e-12 && v_air_len > 1e-3 {
                        let q = 0.5 * atmo.density_kg_m3 * v_air_len * v_air_len;
                        -(v_air / v_air_len) * (q * drag_area / mass)
                    } else {
                        DVec3::ZERO
                    };

                    let (np, nv) = rk4_translate(
                        tv.vessel.pos,
                        tv.vessel.vel,
                        drag_accel,
                        mu,
                        r_body,
                        body.j2,
                        h,
                    );
                    tv.vessel.pos = np;
                    tv.vessel.vel = nv;

                    let ang = tv.vessel.ang_vel.length() * h;
                    if ang > 1e-9 {
                        let axis = tv.vessel.ang_vel.normalize();
                        tv.vessel.rot =
                            (tv.vessel.rot * DQuat::from_axis_angle(axis, ang)).normalize();
                    }

                    // Surface touchdown / contact check for atmospheric background craft.
                    let min_r = r_body + com_above_bottom;
                    let new_r = tv.vessel.pos.length();
                    if new_r <= min_r {
                        let up = tv.vessel.pos.normalize_or(DVec3::X);
                        let srf_vel = tv.vessel.vel - omega_vec.cross(tv.vessel.pos);
                        let impact_speed = srf_vel.length();
                        tv.vessel.pos = up * min_r;
                        tv.vessel.vel = omega_vec.cross(tv.vessel.pos);
                        tv.vessel.ang_vel = DVec3::ZERO;
                        tv.vessel.landed = true;
                        // High-energy uncontrolled impact (> 45 m/s) destroys unbraked booster;
                        // soft/parachute/powered touchdown lands intact for recovery!
                        if impact_speed > 45.0 {
                            tv.vessel.destroyed = true;
                        }
                        break;
                    }
                }
            }
        }
    }

    /// Perform physical magnetic docking between the active vessel and the currently targeted
    /// vessel (`target_vessel_id`).
    ///
    /// Preconditions:
    /// - Both active and target vessels exist, are distinct, intact, and orbit the same `body_id`.
    /// - Distance `< 25.0 m` and relative speed `< 2.0 m/s`.
    ///
    /// Physics & topology guarantees:
    /// - Exact linear momentum conservation: `v_new = (m1 * v1 + m2 * v2) / (m1 + m2)` and
    ///   mass-weighted barycenter position `p_new = (m1 * p1 + m2 * p2) / (m1 + m2)`.
    /// - All target parts are remapped to non-colliding UIDs and cleanly stacked above the active
    ///   vessel's top-most part (the docked target's root attaches via `AttachMode::Top` so it
    ///   can later be cleanly split off via [`Self::undock_subtree`]).
    /// - Recomputes combined `MassProperties` (CoM, inertia, total propellant), removes the merged
    ///   target from `self.vessels`, and clears `self.target_vessel_id`.
    pub fn try_dock_active_with_target(&mut self, catalog: &GameCatalog) -> Result<String, String> {
        let target_id = self
            .target_vessel_id
            .ok_or_else(|| "No target vessel selected for docking".to_string())?;
        if target_id == self.active_vessel_id {
            return Err("Cannot dock a vessel with itself".to_string());
        }

        let active_idx = self
            .vessels
            .iter()
            .position(|v| v.id == self.active_vessel_id)
            .ok_or_else(|| "Active vessel not found in universe".to_string())?;
        let target_idx = self
            .vessels
            .iter()
            .position(|v| v.id == target_id)
            .ok_or_else(|| format!("Target vessel #{target_id} not found in universe"))?;

        if self.vessels[active_idx].body_id != self.vessels[target_idx].body_id {
            return Err(format!(
                "Cannot dock across different SOI bodies ('{}' vs '{}')",
                self.vessels[active_idx].body_id, self.vessels[target_idx].body_id
            ));
        }
        if self.vessels[active_idx].vessel.destroyed || self.vessels[target_idx].vessel.destroyed {
            return Err("Cannot dock with a destroyed vessel".to_string());
        }

        let rel_pos = self.vessels[target_idx].vessel.pos - self.vessels[active_idx].vessel.pos;
        let dist_m = rel_pos.length();
        if dist_m >= DOCKING_MAX_DISTANCE_M {
            return Err(format!(
                "Target too far to dock ({dist_m:.1} m >= {DOCKING_MAX_DISTANCE_M:.1} m)"
            ));
        }

        let rel_vel = self.vessels[target_idx].vessel.vel - self.vessels[active_idx].vessel.vel;
        let rel_speed = rel_vel.length();
        if rel_speed >= DOCKING_MAX_REL_SPEED_M_S {
            return Err(format!(
                "Relative docking speed too high ({rel_speed:.2} m/s >= {DOCKING_MAX_REL_SPEED_M_S:.2} m/s)"
            ));
        }

        // Ensure up-to-date mass properties for exact momentum conservation.
        self.vessels[active_idx]
            .vessel
            .recompute_mass_properties(catalog);
        self.vessels[target_idx]
            .vessel
            .recompute_mass_properties(catalog);

        let target_tracked = self.vessels.remove(target_idx);
        // Active index shifts left by 1 if target preceded it in the Vec.
        let active_idx = if target_idx < active_idx {
            active_idx - 1
        } else {
            active_idx
        };

        let active_tracked = &mut self.vessels[active_idx];
        let active_vessel = &mut active_tracked.vessel;
        let target_vessel = target_tracked.vessel;
        let target_name = target_vessel.name.clone();

        let m1 = active_vessel.mass_props.total_mass_kg.max(10.0);
        let m2 = target_vessel.mass_props.total_mass_kg.max(10.0);
        let m_tot = m1 + m2;

        // Exact inelastic momentum-conserving merge + barycentric position.
        let v_new = (active_vessel.vel * m1 + target_vessel.vel * m2) / m_tot;
        let p_new = (active_vessel.pos * m1 + target_vessel.pos * m2) / m_tot;
        let w_new = (active_vessel.ang_vel * m1 + target_vessel.ang_vel * m2) / m_tot;

        active_vessel.pos = p_new;
        active_vessel.vel = v_new;
        active_vessel.ang_vel = w_new;

        // Find the top-most stack attachment anchor on the active vessel.
        let (attach_parent_uid, active_top_y) = find_top_stack_anchor(active_vessel, catalog);
        let target_bottom_y = target_vessel.mass_props.bottom_extent_m;
        let y_shift = active_top_y - target_bottom_y;

        // Remap all target part UIDs strictly above the active vessel's maximum UID.
        let uid_offset = active_vessel
            .parts
            .iter()
            .map(|p| p.uid)
            .max()
            .unwrap_or(0)
            + 1;
        let mut uid_map: HashMap<u64, u64> = HashMap::with_capacity(target_vessel.parts.len());
        for (i, tp) in target_vessel.parts.iter().enumerate() {
            uid_map.insert(tp.uid, uid_offset + i as u64);
        }

        // Identify the docked subtree's root part (first part with parent_uid == None, else first).
        let target_root_old_uid = target_vessel
            .parts
            .iter()
            .find(|p| p.parent_uid.is_none())
            .or_else(|| target_vessel.parts.first())
            .map(|p| p.uid);

        let mut docked_root_new_uid = uid_offset;
        for mut tp in target_vessel.parts {
            let old_uid = tp.uid;
            let new_uid = uid_map[&old_uid];
            tp.uid = new_uid;

            if Some(old_uid) == target_root_old_uid {
                docked_root_new_uid = new_uid;
                tp.parent_uid = Some(attach_parent_uid);
                tp.attach_mode = AttachMode::Top;
            } else {
                tp.parent_uid = tp.parent_uid.and_then(|old_p| uid_map.get(&old_p).copied());
            }

            tp.vessel_pos.y += y_shift;
            tp.engine_active = false;
            tp.current_throttle = 0.0;
            active_vessel.parts.push(tp);
        }

        active_vessel.mark_mass_dirty();
        active_vessel.recompute_mass_properties(catalog);
        self.target_vessel_id = None;

        Ok(format!(
            "Docked with {target_name} (docked root UID #{docked_root_new_uid}, combined mass {:.0} kg)",
            active_vessel.mass_props.total_mass_kg
        ))
    }

    /// Split `root_uid` and all of its descendant parts off the active vessel into a new
    /// independent `TrackedVessel`, applying an exact momentum-conserving gentle separation
    /// impulse (`0.45 m/s` relative speed along the docking axis) and recomputing `MassProperties`
    /// for both vessels. Returns the newly spawned vessel's ID.
    pub fn undock_subtree(
        &mut self,
        root_uid: u64,
        catalog: &GameCatalog,
    ) -> Result<u64, String> {
        let active_idx = self
            .vessels
            .iter()
            .position(|v| v.id == self.active_vessel_id)
            .ok_or_else(|| "Active vessel not found in universe".to_string())?;

        if self.vessels[active_idx].vessel.destroyed {
            return Err("Cannot undock from a destroyed vessel".to_string());
        }

        let target_part = self.vessels[active_idx]
            .vessel
            .parts
            .iter()
            .find(|p| p.uid == root_uid)
            .ok_or_else(|| format!("Part UID #{root_uid} not found on active vessel"))?;
        if target_part.parent_uid.is_none() {
            return Err("Cannot undock the root part of the active vessel".to_string());
        }

        // Collect `root_uid` and all descendant UIDs in the active vessel's part tree.
        let mut children_map: HashMap<u64, Vec<u64>> = HashMap::new();
        for p in &self.vessels[active_idx].vessel.parts {
            if let Some(pid) = p.parent_uid {
                children_map.entry(pid).or_default().push(p.uid);
            }
        }
        let mut split_uids: HashSet<u64> = HashSet::new();
        let mut stack = vec![root_uid];
        while let Some(u) = stack.pop() {
            if split_uids.insert(u) {
                if let Some(ch) = children_map.get(&u) {
                    stack.extend(ch.iter().copied());
                }
            }
        }

        if split_uids.len() >= self.vessels[active_idx].vessel.parts.len() {
            return Err("Undocking subtree would leave active vessel with zero parts".to_string());
        }

        // Snapshot pre-undock combined state for exact momentum and CoM preservation.
        self.vessels[active_idx]
            .vessel
            .recompute_mass_properties(catalog);
        let pre_pos = self.vessels[active_idx].vessel.pos;
        let pre_vel = self.vessels[active_idx].vessel.vel;
        let pre_rot = self.vessels[active_idx].vessel.rot;
        let pre_ang_vel = self.vessels[active_idx].vessel.ang_vel;
        let pre_com_body = self.vessels[active_idx].vessel.mass_props.com_body;
        let body_id = self.vessels[active_idx].body_id.clone();
        let parent_name = self.vessels[active_idx].vessel.name.clone();
        let landed = self.vessels[active_idx].vessel.landed;
        let solar_deployed = self.vessels[active_idx].solar_deployed;

        // Partition parts cleanly into remaining active parts and detached child parts.
        let mut keep_parts: Vec<RuntimePart> = Vec::new();
        let mut detached_parts: Vec<RuntimePart> = Vec::new();
        for mut p in self.vessels[active_idx].vessel.parts.drain(..) {
            if split_uids.contains(&p.uid) {
                if p.uid == root_uid {
                    p.parent_uid = None;
                    p.attach_mode = AttachMode::Root;
                }
                p.engine_active = false;
                p.current_throttle = 0.0;
                detached_parts.push(p);
            } else {
                keep_parts.push(p);
            }
        }

        // Preserve original local coordinates of detached parts relative to the old combined CoM,
        // then normalize detached vessel-local coordinates around its new root while offsetting
        // world positions accurately from their respective sub-body CoMs.
        let active_vessel = &mut self.vessels[active_idx].vessel;
        active_vessel.parts = keep_parts;
        active_vessel.mark_mass_dirty();
        active_vessel.recompute_mass_properties(catalog);
        let m_active = active_vessel.mass_props.total_mass_kg.max(10.0);
        let com_active_old_frame = active_vessel.mass_props.com_body;

        // Build the new detached vessel using `Vessel::from_blueprint`-compatible runtime struct.
        let mut detached_vessel = active_vessel.clone();
        detached_vessel.name = format!("{parent_name} (Undocked #{root_uid})");
        detached_vessel.parts = detached_parts;
        detached_vessel.throttle = 0.0;
        detached_vessel.landed = landed;
        detached_vessel.splashed = false;
        detached_vessel.destroyed = false;
        detached_vessel.current_thrust_n = 0.0;
        detached_vessel.current_isp_s = 0.0;
        detached_vessel.current_mdot_kg_s = 0.0;
        detached_vessel.mark_mass_dirty();
        detached_vessel.recompute_mass_properties(catalog);

        let m_detached = detached_vessel.mass_props.total_mass_kg.max(10.0);
        let com_detached_old_frame = detached_vessel.mass_props.com_body;

        // Place both vessels at their exact physical CoM world positions (m1*r1 + m2*r2 = M*R).
        let active_pos = pre_pos + pre_rot * (com_active_old_frame - pre_com_body);
        let detached_pos = pre_pos + pre_rot * (com_detached_old_frame - pre_com_body);

        // Re-center detached parts around the detached root's origin so local geometry stays tidy.
        let root_local_shift = detached_vessel
            .parts
            .iter()
            .find(|p| p.uid == root_uid)
            .map(|p| p.vessel_pos)
            .unwrap_or(DVec3::ZERO);
        for p in &mut detached_vessel.parts {
            p.vessel_pos -= root_local_shift;
        }
        detached_vessel.mark_mass_dirty();
        detached_vessel.recompute_mass_properties(catalog);

        // Separation direction: from active CoM toward detached CoM (defaulting to +Y nose).
        let sep_dir_body = (com_detached_old_frame - com_active_old_frame).normalize_or(DVec3::Y);
        let sep_dir_world = (pre_rot * sep_dir_body).normalize_or(DVec3::Y);

        // Exact momentum-conserving separation impulse:
        //   v_det - v_act = UNDOCK_SEPARATION_DV_M_S * sep_dir_world
        //   m_act * dv_act + m_det * dv_det = 0
        // => dv_det = +dv * m_act / (m_act + m_det)
        //    dv_act = -dv * m_det / (m_act + m_det)
        let m_total = m_active + m_detached;
        let dv_detached = UNDOCK_SEPARATION_DV_M_S * (m_active / m_total);
        let dv_active = -UNDOCK_SEPARATION_DV_M_S * (m_detached / m_total);

        active_vessel.pos = active_pos;
        active_vessel.vel = pre_vel + sep_dir_world * dv_active;
        active_vessel.rot = pre_rot;
        active_vessel.ang_vel = pre_ang_vel;
        active_vessel.next_stage = refresh_next_stage(active_vessel, catalog);

        detached_vessel.pos = detached_pos;
        detached_vessel.vel = pre_vel + sep_dir_world * dv_detached;
        detached_vessel.rot = pre_rot;
        detached_vessel.ang_vel = pre_ang_vel;
        detached_vessel.next_stage = refresh_next_stage(&detached_vessel, catalog);

        let new_id = self.next_vessel_id;
        self.next_vessel_id = self.next_vessel_id.saturating_add(1);
        self.vessels.push(TrackedVessel {
            runtime: VesselRuntimeState::default(),
            id: new_id,
            body_id,
            vessel: detached_vessel,
            is_booster: false,
            solar_deployed,
        });

        Ok(new_id)
    }
}

/// Compute orbital rendezvous telemetry and closest-approach prediction between `active` and
/// `target` orbiting the same celestial body `body` over `[0, max_lookahead_s]`.
///
/// Uses a 96-step uniform Keplerian scan via [`KeplerianElements::propagate_two_body`] followed by
/// golden-section refinement around the best bracket (and its immediate neighbors) to pinpoint
/// `closest_approach_m` and `time_to_closest_s` to sub-second precision.
pub fn compute_rendezvous_info(
    active: &TrackedVessel,
    target: &TrackedVessel,
    body: &BodyDef,
    max_lookahead_s: f64,
) -> Option<RendezvousInfo> {
    if active.id == target.id
        || active.body_id != target.body_id
        || active.vessel.destroyed
        || target.vessel.destroyed
    {
        return None;
    }

    let mu = body.mu_m3_s2;
    if mu <= 0.0 {
        return None;
    }

    let p_a0 = active.vessel.pos;
    let v_a0 = active.vessel.vel;
    let p_t0 = target.vessel.pos;
    let v_t0 = target.vessel.vel;

    let current_distance_m = (p_t0 - p_a0).length();
    let relative_speed_m_s = (v_t0 - v_a0).length();
    let docking_ready = current_distance_m < DOCKING_MAX_DISTANCE_M
        && relative_speed_m_s < DOCKING_READY_REL_SPEED_M_S;

    let horizon = if max_lookahead_s.is_finite() && max_lookahead_s > 0.0 {
        max_lookahead_s
    } else {
        0.0
    };

    if horizon <= 1e-6 {
        return Some(RendezvousInfo {
            target_vessel_id: target.id,
            current_distance_m,
            relative_speed_m_s,
            closest_approach_m: current_distance_m,
            time_to_closest_s: 0.0,
            docking_ready,
        });
    }

    let dist_at = |t: f64| -> f64 {
        let (pa, _) = KeplerianElements::propagate_two_body(p_a0, v_a0, mu, t);
        let (pt, _) = KeplerianElements::propagate_two_body(p_t0, v_t0, mu, t);
        (pt - pa).length()
    };

    const SCAN_STEPS: usize = 96;
    let dt_step = horizon / (SCAN_STEPS as f64);

    let mut best_idx: usize = 0;
    let mut best_dist = current_distance_m;
    let mut samples = [0.0_f64; SCAN_STEPS + 1];
    samples[0] = current_distance_m;

    for (i, slot) in samples.iter_mut().enumerate().skip(1) {
        let t = (i as f64) * dt_step;
        let d = dist_at(t);
        *slot = d;
        if d < best_dist {
            best_dist = d;
            best_idx = i;
        }
    }

    // Refine the winning bracket `[lo, hi]` via golden-section search (32 iterations -> ~2e-7 of bracket width).
    let lo = if best_idx == 0 {
        0.0
    } else {
        ((best_idx - 1) as f64) * dt_step
    };
    let hi = if best_idx == SCAN_STEPS {
        horizon
    } else {
        ((best_idx + 1) as f64) * dt_step
    };

    let (mut best_t, mut closest_m) = golden_section_min(&dist_at, lo, hi, 32);

    // Also check any secondary local minima discovered in the coarse scan so multi-orbit sweeps
    // cannot miss a sharp close-pass sitting between two grid points.
    for i in 1..SCAN_STEPS {
        if i == best_idx {
            continue;
        }
        if samples[i] <= samples[i - 1] && samples[i] <= samples[i + 1] {
            let local_lo = ((i - 1) as f64) * dt_step;
            let local_hi = ((i + 1) as f64) * dt_step;
            let (cand_t, cand_d) = golden_section_min(&dist_at, local_lo, local_hi, 24);
            if cand_d < closest_m {
                closest_m = cand_d;
                best_t = cand_t;
            }
        }
    }

    // Guard t = 0 endpoint cleanly against any tiny numerical overshoot.
    if current_distance_m <= closest_m {
        closest_m = current_distance_m;
        best_t = 0.0;
    }

    Some(RendezvousInfo {
        target_vessel_id: target.id,
        current_distance_m,
        relative_speed_m_s,
        closest_approach_m: closest_m,
        time_to_closest_s: best_t,
        docking_ready,
    })
}

/// Golden-section minimization of a 1D unimodal objective `f` on `[a, b]`.
fn golden_section_min<F: Fn(f64) -> f64>(f: &F, mut a: f64, b: f64, iters: usize) -> (f64, f64) {
    // inv_phi = (sqrt(5) - 1) / 2
    const INV_PHI: f64 = 0.618_033_988_749_894_9;
    const INV_PHI2: f64 = 0.381_966_011_250_105_1;

    let mut h = b - a;
    if h <= 1e-12 {
        let mid = 0.5 * (a + b);
        return (mid, f(mid));
    }

    let mut c = a + INV_PHI2 * h;
    let mut d = a + INV_PHI * h;
    let mut fc = f(c);
    let mut fd = f(d);

    for _ in 0..iters {
        if fc < fd {
            d = c;
            fd = fc;
            h *= INV_PHI;
            c = a + INV_PHI2 * h;
            fc = f(c);
        } else {
            a = c;
            c = d;
            fc = fd;
            h *= INV_PHI;
            d = a + INV_PHI * h;
            fd = f(d);
        }
    }

    if fc < fd {
        (c, fc)
    } else {
        (d, fd)
    }
}

/// Find the top-most coaxial part on `vessel` to serve as the docking attachment parent and its
/// top-most Y extent in vessel-local coordinates.
fn find_top_stack_anchor(vessel: &Vessel, catalog: &GameCatalog) -> (u64, f64) {
    let mut best_uid = vessel.parts.first().map(|p| p.uid).unwrap_or(1);
    let mut best_top_y = f64::NEG_INFINITY;

    for p in &vessel.parts {
        let half_h = catalog
            .part(&p.part_id)
            .map(|d| 0.5 * p.dimensions(d).height)
            .unwrap_or(0.5);
        let top_y = p.vessel_pos.y + half_h;
        // Prefer centerline parts over radial attachments when picking the docking collar.
        let is_centerline = p.attach_mode != AttachMode::Radial && p.symmetry_count == 1;
        let score_y = if is_centerline { top_y } else { top_y - 100.0 };
        if score_y > best_top_y {
            best_top_y = top_y;
            best_uid = p.uid;
        }
    }

    if !best_top_y.is_finite() {
        best_top_y = vessel.mass_props.top_extent_m;
    }
    (best_uid, best_top_y)
}

/// Recompute the next activatable stage index for a vessel after splitting/merging parts.
fn refresh_next_stage(vessel: &Vessel, catalog: &GameCatalog) -> Option<u32> {
    vessel
        .parts
        .iter()
        .filter(|p| {
            catalog
                .part(&p.part_id)
                .map(|d| {
                    (d.is_engine() && !p.engine_active)
                        || (d.is_decoupler() && !p.decoupler_fired)
                        || (d.is_parachute() && !p.parachute_deployed)
                })
                .unwrap_or(false)
        })
        .map(|p| p.stage_index)
        .max()
}

#[cfg(test)]
mod tests {
    use super::*;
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

    fn make_simple_craft(name: &str, catalog: &GameCatalog) -> Vessel {
        let bp = VesselBlueprint {
            name: name.to_string(),
            description: String::new(),
            target_body_id: "terran".to_string(),
            parts: vec![
                PartInstance {
                    uid: 1,
                    part_id: "pod_mk1".to_string(),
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
                    part_id: "tank_methalox_small".to_string(),
                    parent_uid: Some(1),
                    attach_mode: AttachMode::Bottom,
                    local_offset: [0.0, -1.5, 0.0],
                    symmetry_count: 1,
                    stage_index: 0,
                    fuel_fill_ratio: 1.0,
                    radius_scale: 1.0,
                    height_scale: 1.0,
                    local_rotation_deg: [0.0; 3],
                },
            ],
        };
        let mut v = Vessel::from_blueprint(&bp, catalog).expect("build craft");
        v.landed = false;
        v
    }

    #[test]
    fn background_kepler_propagation_and_booster_atmospheric_survival() {
        let catalog = test_catalog();
        let body = catalog.body("terran").expect("terran body");
        let r_orb = body.radius_m + 120_000.0;
        let v_circ = (body.mu_m3_s2 / r_orb).sqrt();

        // Active ship in circular 120 km LEO
        let mut active_ship = make_simple_craft("Active Orbiter", &catalog);
        active_ship.pos = DVec3::new(r_orb, 0.0, 0.0);
        active_ship.vel = DVec3::new(0.0, 0.0, -v_circ);
        let mut universe = UniverseState::new_with_active("terran".into(), active_ship);

        // Background station in circular 150 km LEO
        let station_id = universe
            .spawn_target_station_in_leo(&catalog, body, 150_000.0, 0.25)
            .expect("spawn target station");
        let station_r0 = universe.get_vessel(station_id).unwrap().vessel.pos.length();
        let station_v0 = universe.get_vessel(station_id).unwrap().vessel.vel.length();

        // Detached reusable booster inside the atmosphere at 35 km altitude (> 85 km away from
        // active craft — far outside KSP 1's 2.3 km deletion bubble!)
        let mut booster = make_simple_craft("Stage 1 Booster", &catalog);
        let r_boost0 = body.radius_m + 35_000.0;
        booster.pos = DVec3::new(r_boost0, 0.0, 0.0);
        booster.vel = DVec3::new(120.0, 0.0, -650.0);
        let booster_id = universe.spawn_background_vessel("terran".into(), booster, true);

        // Step background vessels for 20 seconds
        for _ in 0..20 {
            universe.step_background_vessels(&catalog, 1.0);
        }

        // 1. Exoatmospheric station preserves exact circular radius & orbital speed (zero drift!)
        let station_after = universe.get_vessel(station_id).unwrap();
        assert!(
            (station_after.vessel.pos.length() - station_r0).abs() < 1e-3,
            "Keplerian propagation must conserve circular radius"
        );
        assert!(
            (station_after.vessel.vel.length() - station_v0).abs() < 1e-6,
            "Keplerian propagation must conserve orbital speed"
        );

        // 2. Atmospheric reusable booster is NEVER deleted, remains tracked & intact, and
        //    physically decelerates / falls under gravity + drag!
        let booster_after = universe
            .get_vessel(booster_id)
            .expect("booster must survive beyond 2.3 km bubble");
        assert!(!booster_after.vessel.destroyed);
        assert!(booster_after.is_booster);
        let dist_from_active =
            (booster_after.vessel.pos - universe.active_vessel().unwrap().vessel.pos).length();
        assert!(dist_from_active > 50_000.0);
        // Velocity changed under gravity + atmospheric drag
        assert!(
            (booster_after.vessel.vel - DVec3::new(120.0, 0.0, -650.0)).length() > 50.0,
            "booster must evolve physically under RK4 + drag"
        );
    }

    #[test]
    fn switch_active_vessel_cleanly_transfers_control() {
        let catalog = test_catalog();
        let body = catalog.body("terran").expect("terran body");
        let ship = make_simple_craft("Ship One", &catalog);
        let mut universe = UniverseState::new_with_active("terran".into(), ship);

        let station_id = universe
            .spawn_target_station_in_leo(&catalog, body, 120_000.0, 0.1)
            .expect("spawn station");
        universe.target_vessel_id = Some(station_id);

        // Switching to the targeted station updates active_vessel_id and clears self-target.
        let (switched, switched_body) = universe
            .switch_active_vessel(station_id)
            .expect("switch to station");
        assert_eq!(switched.id, station_id);
        assert_eq!(switched.vessel.name, "Orbital Station Alpha");
        assert_eq!(switched_body, "terran");
        assert_eq!(universe.active_vessel_id, station_id);
        assert_eq!(universe.target_vessel_id, None);

        // Switching to a nonexistent ID returns None and leaves active_vessel_id unchanged.
        assert!(universe.switch_active_vessel(9999).is_none());
        assert_eq!(universe.active_vessel_id, station_id);
    }

    #[test]
    fn rendezvous_closest_approach_solver_finds_exact_intercept() {
        let catalog = test_catalog();
        let body = catalog.body("terran").expect("terran body");
        let mu = body.mu_m3_s2;

        // Construct an exact intercept at t = 180.0 s in the future:
        // Pick two intersecting circular/slightly-elliptic orbits that meet at the exact same
        // point (r_meet) at t = 180.0 s, then back-propagate both by -180.0 s to t = 0!
        let r_meet = DVec3::new(body.radius_m + 140_000.0, 0.0, 0.0);
        let v_circ = (mu / r_meet.length()).sqrt();
        // Orbit A: circular equatorial; Orbit B: slightly inclined (1.5 deg) at same crossing point
        let v_a_meet = DVec3::new(0.0, 0.0, -v_circ);
        let inc = 1.5_f64.to_radians();
        let v_b_meet = DVec3::new(0.0, v_circ * inc.sin(), -v_circ * inc.cos());

        let t_intercept = 180.0;
        let (p_a0, v_a0) = KeplerianElements::propagate_two_body(r_meet, v_a_meet, mu, -t_intercept);
        let (p_b0, v_b0) = KeplerianElements::propagate_two_body(r_meet, v_b_meet, mu, -t_intercept);

        let mut ship_a = make_simple_craft("Chaser", &catalog);
        ship_a.pos = p_a0;
        ship_a.vel = v_a0;
        let mut ship_b = make_simple_craft("Target", &catalog);
        ship_b.pos = p_b0;
        ship_b.vel = v_b0;

        let mut universe = UniverseState::new_with_active("terran".into(), ship_a);
        let target_id = universe.spawn_background_vessel("terran".into(), ship_b, false);

        let info = compute_rendezvous_info(
            universe.active_vessel().unwrap(),
            universe.get_vessel(target_id).unwrap(),
            body,
            400.0,
        )
        .expect("compute rendezvous info");

        assert_eq!(info.target_vessel_id, target_id);
        assert!(
            info.current_distance_m > 500.0,
            "vessels should start separated at t=0, got {} m",
            info.current_distance_m
        );
        assert!(
            info.closest_approach_m < 1.0,
            "solver must pinpoint exact intercept (< 1 m), got {} m",
            info.closest_approach_m
        );
        assert!(
            (info.time_to_closest_s - t_intercept).abs() < 0.05,
            "time_to_closest_s={} expected ~{t_intercept}",
            info.time_to_closest_s
        );
        assert!(!info.docking_ready);
    }

    #[test]
    fn momentum_conserving_dock_and_undock_cycle() {
        let catalog = test_catalog();
        let body = catalog.body("terran").expect("terran body");
        let r_orb = body.radius_m + 130_000.0;
        let v_circ = (body.mu_m3_s2 / r_orb).sqrt();

        // Active chaser approaching target station within 12 m at 0.8 m/s closing speed
        let mut chaser = make_simple_craft("Chaser Mk1", &catalog);
        chaser.pos = DVec3::new(r_orb, 0.0, 0.0);
        chaser.vel = DVec3::new(0.0, 0.0, -v_circ);
        chaser.recompute_mass_properties(&catalog);
        let m1 = chaser.mass_props.total_mass_kg;
        let v1 = chaser.vel;
        let p1 = chaser.pos;
        let parts_chaser = chaser.parts.len();

        let mut universe = UniverseState::new_with_active("terran".into(), chaser);
        let station_id = universe
            .spawn_target_station_in_leo(&catalog, body, 130_000.0, 0.0)
            .expect("spawn station");
        // Move station 12 m ahead with 0.8 m/s relative drift
        {
            let st = universe
                .vessels
                .iter_mut()
                .find(|v| v.id == station_id)
                .unwrap();
            st.vessel.pos = p1 + DVec3::new(0.0, 0.0, -12.0);
            st.vessel.vel = v1 + DVec3::new(0.2, 0.1, 0.75);
            st.vessel.recompute_mass_properties(&catalog);
        }
        let st_ref = universe.get_vessel(station_id).unwrap();
        let m2 = st_ref.vessel.mass_props.total_mass_kg;
        let v2 = st_ref.vessel.vel;
        let parts_station = st_ref.vessel.parts.len();

        let total_momentum_before = v1 * m1 + v2 * m2;
        universe.target_vessel_id = Some(station_id);

        // Verify docking_ready indicator is true before capture
        let rv = compute_rendezvous_info(
            universe.active_vessel().unwrap(),
            universe.get_vessel(station_id).unwrap(),
            body,
            60.0,
        )
        .unwrap();
        assert!(rv.docking_ready);

        // 1. Dock!
        let msg = universe
            .try_dock_active_with_target(&catalog)
            .expect("docking should succeed");
        assert!(msg.contains("Orbital Station Alpha"));
        assert_eq!(universe.vessels.len(), 1);
        assert_eq!(universe.target_vessel_id, None);

        let docked = &universe.active_vessel().unwrap().vessel;
        assert_eq!(docked.parts.len(), parts_chaser + parts_station);
        assert!(
            (docked.mass_props.total_mass_kg - (m1 + m2)).abs() < 1e-6,
            "combined mass must equal m1 + m2"
        );
        let momentum_after_dock = docked.vel * docked.mass_props.total_mass_kg;
        assert!(
            (momentum_after_dock - total_momentum_before).length() < 1e-6,
            "docking must conserve exact linear momentum"
        );

        // Find the docked station root UID (first part beyond original chaser parts that attached via Top)
        let docked_root_uid = docked.parts[parts_chaser].uid;

        // 2. Undock the docked station subtree!
        let undocked_id = universe
            .undock_subtree(docked_root_uid, &catalog)
            .expect("undocking should succeed");
        assert_eq!(universe.vessels.len(), 2);

        let active_post = &universe.active_vessel().unwrap().vessel;
        let undocked_post = &universe.get_vessel(undocked_id).unwrap().vessel;

        assert_eq!(active_post.parts.len(), parts_chaser);
        assert_eq!(undocked_post.parts.len(), parts_station);
        assert!((active_post.mass_props.total_mass_kg - m1).abs() < 1e-6);
        assert!((undocked_post.mass_props.total_mass_kg - m2).abs() < 1e-6);

        // Exact separation speed (0.45 m/s) and exact linear momentum conservation!
        let sep_speed = (undocked_post.vel - active_post.vel).length();
        assert!(
            (sep_speed - UNDOCK_SEPARATION_DV_M_S).abs() < 1e-9,
            "expected separation dv={UNDOCK_SEPARATION_DV_M_S}, got {sep_speed}"
        );
        let momentum_after_undock = active_post.vel * active_post.mass_props.total_mass_kg
            + undocked_post.vel * undocked_post.mass_props.total_mass_kg;
        assert!(
            (momentum_after_undock - total_momentum_before).length() < 1e-6,
            "undocking must conserve exact total linear momentum"
        );
    }
}
