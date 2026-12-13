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

pub(crate) fn eva_propellant_volume(catalog: &GameCatalog) -> f64 {
    let mono_density = catalog
        .resource("monoprop")
        .map(|r| r.density_kg_per_m3)
        .filter(|&d| d > 0.0)
        .unwrap_or(1004.0);
    let target_prop_kg = 115.0 * (1.0 - (-400.0 / (crate::craft::RCS_ISP_S * crate::G0)).exp());
    target_prop_kg / mono_density
}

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

    /// Append a burn to this vessel's timeline in the current sphere of influence.
    pub fn enqueue_burn(&mut self, time:f64, prograde:f64, normal:f64, radial:f64)->Result<u64,String>{
        if ![time,prograde,normal,radial].iter().all(|n|n.is_finite()) || time <= self.mission_time_s {
            return Err("Burn must be in the future with finite components".into());
        }
        let Some(node)=&self.maneuver_node else {
            self.set_maneuver_node(time,prograde,normal,radial);
            return Ok(self.next_maneuver_id);
        };
        let queue=&mut self.universe.active_vessel_mut().unwrap().runtime.queue;
        if time <= queue.last().unwrap_or(node).burn_time_s {return Err("Choose a time after the last burn".into());}
        self.next_maneuver_id=self.next_maneuver_id.saturating_add(1);
        queue.push(ManeuverNode{id:self.next_maneuver_id,body_id:self.body_id.clone(),burn_time_s:time,
            dv_prograde_m_s:prograde,dv_normal_m_s:normal,dv_radial_m_s:radial});
        Ok(self.next_maneuver_id)
    }

    pub fn advance_burn(&mut self) {
        self.clear_maneuver_node();
        let queue=&mut self.universe.active_vessel_mut().unwrap().runtime.queue;
        if !queue.is_empty() && queue[0].body_id==self.body_id {
            self.maneuver_node=Some(queue.remove(0));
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
    pub fn campaign_snapshot(&self,career:&crate::CareerState)->WorldSnapshot{
        let mut s=self.to_snapshot();
        s.career=Some(career.clone());
        s
    }
    /// Physics-only export. The game uses campaign_snapshot for saves with progression.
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
            practice: self.practice,
            format_version: crate::persistence::SNAPSHOT_FORMAT_VERSION,
            checkpoint:None,
            fleet: Some(self.fleet_snapshot()),
            career: None,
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
            solar_deployed: self.solar_deployed,
            use_nbody_integrator: self.use_nbody_integrator,
            suicide_burn_enabled: self.suicide_burn_enabled,
        }
    }

    /// Restore a live `SimWorld` from a `WorldSnapshot` (`F9` Quickload).
    pub fn from_snapshot(catalog: Arc<GameCatalog>, snap: WorldSnapshot) -> Result<Self, String> {
        snap.validate_catalog(&catalog)?;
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
        autopilot.target_orbit_alt_m = snap.target_orbit_alt_m;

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
            practice: snap.practice,
            physics: super::PhysicsOptions::default(),
            catalog,
            body_id: snap.body_id,
            vessel,
            next_debris_id: snap.debris.iter().map(|d| d.id).max().unwrap_or(0).max(100),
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
            warp_target_met_s: None,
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
            solar_deployed: snap.solar_deployed,
            crossfeed_enabled: true,
            use_nbody_integrator: snap.use_nbody_integrator,
            suicide_burn_enabled: snap.suicide_burn_enabled,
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
            next_explosion_id: 0,
            aero_overstress_timer_s: 0.0,
            orbit_sample_accum_s: 0.0,
            last_step_us: 0.0,
            cached_remaining_dv_vac_m_s: std::cell::Cell::new(0.0),
            cached_dv_mission_time_s: std::cell::Cell::new(-1.0),
            cached_dv_part_count: std::cell::Cell::new(usize::MAX),
            cached_dv_next_stage: std::cell::Cell::new(None),
        };
        if let Some(av) = world.universe.active_vessel_mut() {
            av.solar_deployed = world.solar_deployed;
            av.runtime.practice = world.practice;
        }
        if let Some(fleet) = snap.fleet {
            world.restore_fleet(fleet)?;
        }
        world.orbit_points = world.orbit.sample_trajectory(192);
        world.refresh_power_state();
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
        let renames = WorldSnapshot::load_part_renames(&catalog)?;
        let (snap, _) = WorldSnapshot::load_for_catalog(path, &catalog, &renames)?;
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
        let Some((body,pos,vel))=Self::transition_for(&self.catalog,&self.body_id,&self.vessel,self.mission_time_s) else {return false;};
        let previous=std::mem::replace(&mut self.body_id,body.id.clone());
        self.vessel.pos=pos;
        self.vessel.vel=vel;
        self.vessel.ang_vel=DVec3::ZERO;
        self.debris.clear();
        self.reset_warp();
        self.orbit=KeplerianElements::from_state(pos,vel,body.mu_m3_s2,body.radius_m);
        self.orbit_points=self.orbit.sample_trajectory(192);
        self.last_atmo=sample_atmosphere(body.atmosphere.as_ref(),pos.length()-body.radius_m);
        self.clear_maneuver_node();
        self.refresh_maneuver_prediction();
        self.record_event(FlightEventKind::SoiTransition,format!("{} → {} SOI · Pe {:.1} km", previous,body.name,self.orbit.periapsis_alt_m/1000.));
        true
    }

    pub(super) fn transition_for(catalog:&GameCatalog, body_id:&str, vessel:&crate::Vessel, met:f64)->Option<(BodyDef,DVec3,DVec3)> {
        let cur_body=catalog.body(body_id)?;
        let cur_r = vessel.pos.length();

        // 1. Check entry into any child body's SOI by reference (e.g., Terran -> Selene)
        let mut entered_child: Option<(BodyDef, DVec3, DVec3)> = None;
        for child in catalog.bodies.values() {
            if child.parent_id.as_deref() != Some(body_id) {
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
                body_orbit_state_at(child_orb, cur_body.mu_m3_s2, met);
            let rel_pos = vessel.pos - c_pos;
            let rel_vel = vessel.vel - c_vel;
            let dist = rel_pos.length();
            if dist < soi_r * 0.995 && (rel_pos.dot(rel_vel) < 0.0 || dist < soi_r * 0.97) {
                entered_child = Some((child.clone(), rel_pos, rel_vel));
                break;
            }
        }

        if entered_child.is_some(){return entered_child;}
        // 2. Check exit from current child body back to its parent body by reference (e.g., Selene -> Terran)
        let exited_parent: Option<(String, BodyDef, DVec3, DVec3)> =
            if let Some(parent_id) = &cur_body.parent_id {
                if let (Some(parent), Some(cur_orb)) =
                    (catalog.body(parent_id), &cur_body.orbit)
                {
                    let soi_r = body_soi_radius_m(cur_body, parent);
                    if cur_r > soi_r * 1.005 && vessel.pos.dot(vessel.vel) > 0.0 {
                        let (b_pos, b_vel) =
                            body_orbit_state_at(cur_orb, parent.mu_m3_s2, met);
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

        exited_parent.map(|(_,parent,b_pos,b_vel)|(parent,vessel.pos+b_pos,vessel.vel+b_vel))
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

    /// True heliocentric direction vector from the current body (or vessel when orbiting `sol`)
    /// toward the root star `sol` in planet-centered inertial world coordinates (zero allocation).
    pub fn sun_direction_world(&self) -> DVec3 {
        Self::sun_at(&self.catalog,&self.body_id,self.vessel.pos,self.mission_time_s)
    }
    pub(super) fn sun_at(catalog:&GameCatalog,body_id:&str,pos:DVec3,met:f64)->DVec3{
        let mut cur_id = body_id;
        let mut helio_pos = DVec3::ZERO;
        let mut is_root_star = true;

        for _ in 0..8 {
            let Some(body) = catalog.body(cur_id) else {
                break;
            };
            match (&body.parent_id, &body.orbit) {
                (Some(parent_id), Some(orb)) => {
                    is_root_star = false;
                    let parent_mu = catalog
                        .body(parent_id)
                        .map(|p| p.mu_m3_s2)
                        .unwrap_or(0.0);
                    let (rel_pos, _) = body_orbit_state_at(orb, parent_mu, met);
                    helio_pos += rel_pos;
                    cur_id = parent_id.as_str();
                }
                _ => break,
            }
        }

        if is_root_star {
            return (-pos).normalize_or(DVec3::X);
        }

        let to_sol = -helio_pos;
        if to_sol.length_squared() > 1.0 {
            let dir = to_sol.normalize();
            // Subtle ~11.5 deg axial obliquity so polar caps & continents sculpt cleanly while
            // preserving true sunrise, high noon, sunset, and starry night every rotation.
            (dir + DVec3::Y * 0.20).normalize()
        } else {
            DVec3::new(1.0, 0.20, 0.0).normalize()
        }
    }

    /// Spawn a compact 115 kg EVA astronaut jetpack beside the active vessel and switch control to it.
    pub fn spawn_eva_astronaut(&mut self) -> Result<u64, String> {
        if self.vessel.destroyed {
            return Err("Cannot start EVA from a destroyed spacecraft".to_string());
        }
        let pilot = self.universe.active_vessel()
            .filter(|v| v.runtime.eva_parent.is_none())
            .and_then(|v|v.runtime.crew.first().cloned())
            .ok_or("EVA requires an occupied cabin")?;
        let body_id = self.body_id.clone();
        let parent_pos = self.vessel.pos;
        let parent_vel = self.vessel.vel;
        let parent_rot = self.vessel.rot;
        let parent_landed = self.vessel.landed;
        let parent_splashed = self.vessel.splashed;

        let part_id = if self.catalog.part("probe_octo").is_some() {
            "probe_octo"
        } else if self.catalog.part("pod_mk1").is_some() {
            "pod_mk1"
        } else {
            return Err("No base command part available in catalog for EVA suit".to_string());
        };
        let bp = sim_data::VesselBlueprint {
            name: "EVA Astronaut (Jetpack)".to_string(),
            description: "Compact 115 kg EVA pressure suit with 400 m/s monopropellant jetpack."
                .to_string(),
            target_body_id: body_id.clone(),
            parts: vec![sim_data::PartInstance {
                uid: 1,
                part_id: part_id.to_string(),
                parent_uid: None,
                attach_mode: sim_data::AttachMode::Root,
                local_offset: [0.0, 0.0, 0.0],
                local_rotation_deg: [0.0, 0.0, 0.0],
                symmetry_count: 1,
                stage_index: 0,
                fuel_fill_ratio: 1.0,
                radius_scale: 1.0,
                height_scale: 1.0,
            }],
        };
        let mut eva = crate::craft::Vessel::from_blueprint(&bp, &self.catalog)?;
        let mono_vol_m3 = eva_propellant_volume(&self.catalog);
        if let Some(root) = eva.parts.first_mut() {
            root.capacities_m3.insert("monoprop".to_string(), mono_vol_m3);
            root.resources_m3.insert("monoprop".to_string(), mono_vol_m3);
            let ec_cap = root.capacities_m3.get("ec").copied().unwrap_or(0.0).max(50.0);
            root.capacities_m3.insert("ec".to_string(), ec_cap);
            root.resources_m3.insert("ec".to_string(), ec_cap);
        }
        let side_dir = if parent_landed {
            let up = parent_pos.normalize_or(DVec3::Y);
            DVec3::Y.cross(up).normalize_or(DVec3::X)
        } else {
            (parent_rot * DVec3::X).normalize_or(DVec3::X)
        };
        eva.pos = parent_pos + side_dir * 3.5;
        eva.vel = if parent_landed {
            DVec3::new(0.0, self.body().angular_velocity_rad_s(), 0.0).cross(eva.pos)
        } else {
            parent_vel
        };
        eva.rot = parent_rot;
        eva.ang_vel = DVec3::ZERO;
        eva.landed = parent_landed;
        eva.splashed = parent_splashed;
        eva.rcs_enabled = true;
        eva.recompute_mass_properties(&self.catalog);

        let parent_vessel_id = self.universe.active_vessel_id;
        self.sync_active_to_universe();
        let eva_id = self.universe.spawn_background_vessel(body_id, eva, false);
        self.universe.active_vessel_mut().unwrap().runtime.crew.remove(0);
        let rt = &mut self.universe.vessels.last_mut().unwrap().runtime;
        rt.crew = vec![pilot];
        rt.eva_parent = Some(parent_vessel_id);
        self.switch_to_vessel(eva_id)?;
        self.universe.target_vessel_id = Some(parent_vessel_id);
        self.refresh_power_state();
        self.refresh_rendezvous();
        self.record_event(
            FlightEventKind::Stage,
            format!("EVA started! Astronaut #{eva_id} ready (U + H/N/I/J/K/L jetpack)"),
        );
        Ok(eva_id)
    }

    /// Start smart auto-warp to a future mission elapsed time `target_met_s` (smooth ramp-down, zero overshoot).
    pub fn start_warp_to(&mut self, target_met_s: f64) -> Result<(), String> {
        if let Some(reason) = self.on_rails_block_reason() {
            return Err(reason.to_string());
        }
        if !target_met_s.is_finite() || target_met_s <= self.mission_time_s + 2.0 {
            return Err("Целевое время варпа уже достигнуто или слишком близко".to_string());
        }
        self.warp_target_met_s = Some(target_met_s);
        Ok(())
    }

    /// Auto-warp to 15 s before Apoapsis (requires valid elliptic orbit with T-Ap > 20 s).
    pub fn warp_to_apoapsis(&mut self) -> Result<(), String> {
        if !self.orbit.valid || self.orbit.is_hyperbolic || !self.orbit.time_to_apoapsis_s.is_finite()
        {
            return Err("Нет замкнутой эллиптической орбиты для варпа к апоцентру".to_string());
        }
        if self.orbit.time_to_apoapsis_s <= 20.0 {
            return Err("Апоцентр уже ближе 20 с".to_string());
        }
        let target = self.mission_time_s + self.orbit.time_to_apoapsis_s - 15.0;
        self.start_warp_to(target)
    }

    /// Auto-warp to 30 s before the active maneuver node (requires node > 35 s away).
    pub fn warp_to_maneuver_node(&mut self) -> Result<(), String> {
        let Some(node) = &self.maneuver_node else {
            return Err("Нет активного узла манёвра".to_string());
        };
        let t_to_node = node.burn_time_s - self.mission_time_s;
        if t_to_node <= 35.0 {
            return Err("Узел манёвра уже ближе 35 с".to_string());
        }
        let target = node.burn_time_s - 30.0;
        self.start_warp_to(target)
    }

    /// Cancel any active smart auto-warp and return immediately to 1× real-time.
    pub fn cancel_warp_to(&mut self) {
        self.warp_target_met_s = None;
        self.warp_index = 0;
    }
}
