use super::{FlightEventKind, MissionStats, SimWorld};
use crate::action_groups::ActionGroupBank;
use crate::aero::AeroState;
use crate::atmosphere::sample_atmosphere;
use crate::autopilot::{GravityTurnAutopilot, SasMode, SasPid};
use crate::electrical::PowerState;
use crate::maneuver::{
    body_soi_radius_m, create_lunar_transfer_node, predict_maneuver, predict_soi_encounter,
    ManeuverNode,
};
use crate::orbit::{body_orbit_state_at, KeplerianElements};
use crate::persistence::WorldSnapshot;
use crate::universe::UniverseState;
use glam::DVec3;
use sim_data::{BodyDef, GameCatalog};
use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

impl SimWorld {
    /// Create or replace the active maneuver node and immediately refresh its Patched Conics forecast.
    pub fn set_maneuver_node(
        &mut self,
        burn_time_s: f64,
        dv_prograde_m_s: f64,
        dv_normal_m_s: f64,
        dv_radial_m_s: f64,
    ) {
        self.next_maneuver_id = self.next_maneuver_id.saturating_add(1);
        self.maneuver_node = Some(ManeuverNode {
            id: self.next_maneuver_id,
            body_id: self.body_id.clone(),
            burn_time_s: burn_time_s.max(self.mission_time_s),
            dv_prograde_m_s,
            dv_normal_m_s,
            dv_radial_m_s,
        });
        self.maneuver_auto_execute = false;
        self.refresh_maneuver_prediction();
    }

    /// Adjust the active maneuver node's 6 axes & burn time cleanly.
    pub fn adjust_maneuver_node(
        &mut self,
        delta_time_s: f64,
        delta_prograde: f64,
        delta_normal: f64,
        delta_radial: f64,
    ) {
        if let Some(node) = &mut self.maneuver_node {
            node.burn_time_s = (node.burn_time_s + delta_time_s).max(self.mission_time_s + 5.0);
            node.dv_prograde_m_s += delta_prograde;
            node.dv_normal_m_s += delta_normal;
            node.dv_radial_m_s += delta_radial;
            self.refresh_maneuver_prediction();
        }
    }

    /// Clear active maneuver node and stop any auto-execution.
    pub fn clear_maneuver_node(&mut self) {
        self.maneuver_node = None;
        self.maneuver_prediction = None;
        self.maneuver_auto_execute = false;
        if self.sas.mode == SasMode::Maneuver {
            let nose = (self.vessel.rot * DVec3::Y).normalize();
            self.sas.set_mode(SasMode::Hold, nose);
        }
    }

    /// One-click Hohmann transfer planner to a child moon (e.g. `"selene"`).
    pub fn plan_lunar_transfer(&mut self, target_body_id: &str) -> Result<ManeuverNode, String> {
        let body = self.body().clone();
        let target = self
            .catalog
            .body(target_body_id)
            .ok_or_else(|| format!("Target body '{target_body_id}' not found"))?
            .clone();
        if target.parent_id.as_deref() != Some(body.id.as_str()) {
            return Err(format!(
                "'{}' is not orbiting current primary '{}'",
                target.name, body.name
            ));
        }
        self.next_maneuver_id = self.next_maneuver_id.saturating_add(1);
        let node = create_lunar_transfer_node(
            self.vessel.pos,
            self.vessel.vel,
            self.mission_time_s,
            &body,
            &target,
            self.next_maneuver_id,
        )
        .ok_or_else(|| "Unable to compute transfer trajectory from current orbit".to_string())?;
        self.maneuver_node = Some(node.clone());
        self.maneuver_auto_execute = false;
        self.refresh_maneuver_prediction();
        self.record_event(
            FlightEventKind::Stage,
            format!(
                "Planned transfer to {}: Δv {:.0} m/s in T-{:.0}s",
                target.name,
                node.total_dv_m_s(),
                (node.burn_time_s - self.mission_time_s).max(0.0)
            ),
        );
        Ok(node)
    }

    /// Recompute `maneuver_prediction` and current-orbit `current_encounter` (Patched Conics).
    pub fn refresh_maneuver_prediction(&mut self) {
        let body = self.body().clone();
        if let Some(node) = &self.maneuver_node {
            if node.body_id != self.body_id {
                self.maneuver_prediction = None;
            } else {
                self.maneuver_prediction = predict_maneuver(
                    self.vessel.pos,
                    self.vessel.vel,
                    self.mission_time_s,
                    &body,
                    &self.catalog,
                    node,
                );
            }
        } else {
            self.maneuver_prediction = None;
        }

        if !self.vessel.landed && self.orbit.valid {
            let lookahead = if self.orbit.is_hyperbolic || !self.orbit.period_s.is_finite() {
                120_000.0
            } else {
                (self.orbit.period_s * 1.15).clamp(1_200.0, 180_000.0)
            };
            let (enc, closest) = predict_soi_encounter(
                self.vessel.pos,
                self.vessel.vel,
                self.mission_time_s,
                &body,
                &self.catalog,
                lookahead,
            );
            self.current_encounter = enc;
            self.current_closest_moon = closest;
        } else {
            self.current_encounter = None;
            self.current_closest_moon = None;
        }
    }

    /// Build a full serializable `WorldSnapshot` for `F5` Quicksave.
    pub fn to_snapshot(&self) -> WorldSnapshot {
        let (m_time, m_dv, m_body) = match &self.maneuver_node {
            Some(n) => (
                Some(n.burn_time_s),
                [n.dv_prograde_m_s, n.dv_normal_m_s, n.dv_radial_m_s],
                Some(n.body_id.clone()),
            ),
            None => (None, [0.0, 0.0, 0.0], None),
        };
        WorldSnapshot {
            format_version: 1,
            saved_at_mission_time_s: self.mission_time_s,
            body_id: self.body_id.clone(),
            vessel: self.vessel.clone(),
            debris: self.debris.clone(),
            mission_time_s: self.mission_time_s,
            warp_index: self.warp_index,
            sas_mode_tag: self.sas.mode.to_tag().to_string(),
            sas_hold_dir: self.sas.hold_dir_world.unwrap_or(DVec3::Y),
            autopilot_enabled: self.autopilot.enabled,
            target_orbit_alt_m: self.autopilot.target_orbit_alt_m,
            launchpad_pos_body_fixed: self.launchpad_pos_body_fixed,
            launchpad_up_body_fixed: self.launchpad_up_body_fixed,
            mission_max_altitude_m: self.mission_stats.max_altitude_m,
            mission_max_speed_m_s: self.mission_stats.max_speed_m_s,
            mission_max_gee: self.mission_stats.max_gee,
            mission_max_q_pa: self.mission_stats.max_q_pa,
            mission_max_temp_k: self.mission_stats.max_temp_k,
            mission_stages_fired: self.mission_stats.stages_fired,
            mission_parts_lost: self.mission_stats.parts_lost,
            mission_reached_space: self.mission_stats.reached_space,
            mission_achieved_orbit: self.mission_stats.achieved_orbit,
            maneuver_burn_time_s: m_time,
            maneuver_dv_rtn: m_dv,
            maneuver_body_id: m_body,
        }
    }

    /// Restore a live `SimWorld` from a `WorldSnapshot` (`F9` Quickload).
    pub fn from_snapshot(catalog: Arc<GameCatalog>, snap: WorldSnapshot) -> Result<Self, String> {
        snap.validate()?;
        let body = catalog
            .body(&snap.body_id)
            .ok_or_else(|| format!("Saved body '{}' not found in catalog", snap.body_id))?
            .clone();

        let mut vessel = snap.vessel;
        vessel.mark_mass_dirty();
        vessel.recompute_mass_properties(&catalog);

        let orbit = KeplerianElements::from_state(vessel.pos, vessel.vel, body.mu_m3_s2, body.radius_m);
        let alt = (vessel.pos.length() - body.radius_m).max(0.0);
        let last_atmo = sample_atmosphere(body.atmosphere.as_ref(), alt);

        let mut sas = SasPid::default();
        sas.mode = SasMode::from_tag(&snap.sas_mode_tag);
        if sas.mode == SasMode::Hold {
            sas.hold_dir_world = Some(snap.sas_hold_dir.normalize_or(DVec3::Y));
        }

        let mut autopilot = GravityTurnAutopilot::default();
        autopilot.enabled = snap.autopilot_enabled;
        autopilot.target_orbit_alt_m = snap.target_orbit_alt_m.max(80_000.0);

        let maneuver_node = snap.maneuver_burn_time_s.map(|t| ManeuverNode {
            id: 1,
            body_id: snap.maneuver_body_id.unwrap_or_else(|| snap.body_id.clone()),
            burn_time_s: t,
            dv_prograde_m_s: snap.maneuver_dv_rtn[0],
            dv_normal_m_s: snap.maneuver_dv_rtn[1],
            dv_radial_m_s: snap.maneuver_dv_rtn[2],
        });

        let universe = UniverseState::new_with_active(snap.body_id.clone(), vessel.clone());
        let mut world = Self {
            catalog,
            body_id: snap.body_id,
            vessel,
            debris: snap.debris,
            events: Vec::new(),
            event_seq: 0,
            mission_stats: MissionStats {
                max_altitude_m: snap.mission_max_altitude_m,
                max_speed_m_s: snap.mission_max_speed_m_s,
                max_gee: snap.mission_max_gee,
                max_q_pa: snap.mission_max_q_pa,
                max_temp_k: snap.mission_max_temp_k,
                stages_fired: snap.mission_stages_fired,
                parts_lost: snap.mission_parts_lost,
                reached_space: snap.mission_reached_space,
                achieved_orbit: snap.mission_achieved_orbit,
            },
            explosions: Vec::new(),
            last_aero_stress_ratio: 0.0,
            mission_time_s: snap.mission_time_s,
            fixed_dt: 1.0 / 60.0,
            warp_levels: vec![1.0, 2.0, 4.0, 10.0, 50.0, 250.0, 1000.0, 10000.0],
            warp_index: snap.warp_index.min(7),
            sas,
            autopilot,
            manual_attitude_input: DVec3::ZERO,
            manual_rcs_translation: DVec3::ZERO,
            last_rcs_activity: 0.0,
            maneuver_node,
            maneuver_prediction: None,
            maneuver_auto_execute: false,
            current_encounter: None,
            current_closest_moon: None,
            next_maneuver_id: 2,
            encounter_check_accum_s: 0.0,
            universe,
            solar_deployed: false,
            crossfeed_enabled: true,
            use_nbody_integrator: false,
            suicide_burn_enabled: false,
            action_groups: ActionGroupBank::default_aerospace(),
            power_state: PowerState {
                powered: true,
                ..PowerState::default()
            },
            rendezvous: None,
            aero_state: AeroState::default(),
            last_atmo,
            orbit,
            orbit_points: Vec::new(),
            launchpad_pos_body_fixed: snap.launchpad_pos_body_fixed,
            launchpad_up_body_fixed: snap.launchpad_up_body_fixed,
            next_debris_id: 100,
            next_explosion_id: 0,
            aero_overstress_timer_s: 0.0,
            orbit_sample_accum_s: 0.0,
            last_step_us: 0.0,
            cached_remaining_dv_vac_m_s: std::cell::Cell::new(0.0),
            cached_dv_mission_time_s: std::cell::Cell::new(-1.0),
            cached_dv_part_count: std::cell::Cell::new(usize::MAX),
            cached_dv_next_stage: std::cell::Cell::new(None),
        };
        world.orbit_points = world.orbit.sample_trajectory(192);
        world.refresh_maneuver_prediction();
        world.record_event(
            FlightEventKind::Stage,
            format!(
                "Quickloaded state at T+{:.0}s ({})",
                world.mission_time_s,
                world.body().name
            ),
        );
        Ok(world)
    }

    /// Convenience helper: save current world state atomically to `path` (`F5`).
    pub fn quicksave_to_path(&self, path: &Path) -> Result<(), String> {
        self.to_snapshot().save_to_path(path)
    }

    /// Convenience helper: load world state from `path` (`F9`).
    pub fn quickload_from_path(catalog: Arc<GameCatalog>, path: &Path) -> Result<Self, String> {
        let snap = WorldSnapshot::load_from_path(path)?;
        Self::from_snapshot(catalog, snap)
    }

    /// Check & perform Patched Conics Sphere-of-Influence (SOI) transition:
    /// - Entering a child moon's SOI (e.g., Terran -> Selene)
    /// - Exiting a moon's SOI back into its parent body (e.g., Selene -> Terran)
    /// Automatically drops Time Warp to 1× at every SOI crossing so periapsis is never skipped!
    ///
    /// Zero-allocation fast path on ALL bodies (both stars and planets/moons with a parent):
    /// performs radial band & SOI boundary checks purely by reference and only clones `BodyDef`s
    /// on the rare tick when an SOI crossing actually occurs.
    pub fn check_and_apply_soi_transition(&mut self) -> bool {
        if self.vessel.landed || self.vessel.destroyed {
            return false;
        }
        let Some(cur_body) = self.catalog.body(&self.body_id) else {
            return false;
        };
        let cur_r = self.vessel.pos.length();

        // 1. Check entry into any child body's SOI by reference (e.g., Terran -> Selene)
        let mut entered_child: Option<(BodyDef, DVec3, DVec3)> = None;
        for child in self.catalog.bodies.values() {
            if child.parent_id.as_deref() != Some(self.body_id.as_str()) {
                continue;
            }
            let Some(child_orb) = &child.orbit else {
                continue;
            };
            let soi_r = body_soi_radius_m(child, cur_body);
            // Cheap radial band precheck: skip Kepler solver when vessel is far from child's orbital shell!
            let radial_band = child_orb.semi_major_axis_m * child_orb.eccentricity + soi_r * 1.15;
            if (cur_r - child_orb.semi_major_axis_m).abs() >= radial_band {
                continue;
            }
            let (c_pos, c_vel) =
                body_orbit_state_at(child_orb, cur_body.mu_m3_s2, self.mission_time_s);
            let rel_pos = self.vessel.pos - c_pos;
            let rel_vel = self.vessel.vel - c_vel;
            let dist = rel_pos.length();
            if dist < soi_r * 0.995 && (rel_pos.dot(rel_vel) < 0.0 || dist < soi_r * 0.97) {
                entered_child = Some((child.clone(), rel_pos, rel_vel));
                break;
            }
        }

        if let Some((child, rel_pos, rel_vel)) = entered_child {
            self.body_id = child.id.clone();
            self.vessel.pos = rel_pos;
            self.vessel.vel = rel_vel;
            self.vessel.ang_vel = DVec3::ZERO;
            self.debris.clear();
            self.warp_index = 0; // Anti-SOI-overshoot invariant!
            self.orbit = KeplerianElements::from_state(
                self.vessel.pos,
                self.vessel.vel,
                child.mu_m3_s2,
                child.radius_m,
            );
            self.orbit_points = self.orbit.sample_trajectory(192);
            self.last_atmo = sample_atmosphere(
                child.atmosphere.as_ref(),
                self.vessel.pos.length() - child.radius_m,
            );
            self.clear_maneuver_node();
            self.refresh_maneuver_prediction();
            self.record_event(
                FlightEventKind::SoiTransition,
                format!(
                    "Entered {} SOI! Pe {:.1} km",
                    child.name,
                    self.orbit.periapsis_alt_m / 1000.0
                ),
            );
            return true;
        }

        // 2. Check exit from current child body back to its parent body by reference (e.g., Selene -> Terran)
        let exited_parent: Option<(String, BodyDef, DVec3, DVec3)> =
            if let Some(parent_id) = &cur_body.parent_id {
                if let (Some(parent), Some(cur_orb)) =
                    (self.catalog.body(parent_id), &cur_body.orbit)
                {
                    let soi_r = body_soi_radius_m(cur_body, parent);
                    if cur_r > soi_r * 1.005 && self.vessel.pos.dot(self.vessel.vel) > 0.0 {
                        let (b_pos, b_vel) =
                            body_orbit_state_at(cur_orb, parent.mu_m3_s2, self.mission_time_s);
                        Some((cur_body.name.clone(), parent.clone(), b_pos, b_vel))
                    } else {
                        None
                    }
                } else {
                    None
                }
            } else {
                None
            };

        if let Some((cur_name, parent, b_pos, b_vel)) = exited_parent {
            self.body_id = parent.id.clone();
            self.vessel.pos += b_pos;
            self.vessel.vel += b_vel;
            self.vessel.ang_vel = DVec3::ZERO;
            self.debris.clear();
            self.warp_index = 0;
            self.orbit = KeplerianElements::from_state(
                self.vessel.pos,
                self.vessel.vel,
                parent.mu_m3_s2,
                parent.radius_m,
            );
            self.orbit_points = self.orbit.sample_trajectory(192);
            self.last_atmo = sample_atmosphere(
                parent.atmosphere.as_ref(),
                self.vessel.pos.length() - parent.radius_m,
            );
            self.clear_maneuver_node();
            self.refresh_maneuver_prediction();
            self.record_event(
                FlightEventKind::SoiTransition,
                format!("Exited {} SOI -> returned to {}", cur_name, parent.name),
            );
            return true;
        }

        false
    }

    /// Inertial positions of all child bodies (e.g., Moon) at current `mission_time_s`.
    pub fn child_body_positions(&self) -> Vec<(String, String, DVec3, f64, [f32; 3])> {
        let parent_mu = self.body().mu_m3_s2;
        let mut res = Vec::new();
        for b in self.catalog.bodies.values() {
            if b.parent_id.as_deref() == Some(self.body_id.as_str()) {
                if let Some(orb) = &b.orbit {
                    let (pos, _) = body_orbit_state_at(orb, parent_mu, self.mission_time_s);
                    res.push((b.id.clone(), b.name.clone(), pos, b.radius_m, b.surface_color));
                }
            }
        }
        res
    }

    /// Recursive heliocentric (root-body-centered) positions of all bodies in the catalog at `mission_time_s`.
    pub fn body_heliocentric_positions(&self) -> HashMap<String, DVec3> {
        fn resolve(
            id: &str,
            catalog: &GameCatalog,
            t: f64,
            cache: &mut HashMap<String, DVec3>,
            depth: usize,
        ) -> DVec3 {
            if let Some(&pos) = cache.get(id) {
                return pos;
            }
            if depth > 16 {
                return DVec3::ZERO;
            }
            let pos = match catalog.body(id) {
                Some(body) => match (&body.parent_id, &body.orbit) {
                    (Some(parent_id), Some(orb)) => {
                        let parent_pos = resolve(parent_id, catalog, t, cache, depth + 1);
                        let parent_mu = catalog
                            .body(parent_id)
                            .map(|p| p.mu_m3_s2)
                            .unwrap_or(0.0);
                        let (rel_pos, _) = body_orbit_state_at(orb, parent_mu, t);
                        parent_pos + rel_pos
                    }
                    _ => DVec3::ZERO,
                },
                None => DVec3::ZERO,
            };
            cache.insert(id.to_string(), pos);
            pos
        }

        let mut cache = HashMap::with_capacity(self.catalog.bodies.len());
        for id in self.catalog.bodies.keys() {
            resolve(id, &self.catalog, self.mission_time_s, &mut cache, 0);
        }
        cache
    }
}
