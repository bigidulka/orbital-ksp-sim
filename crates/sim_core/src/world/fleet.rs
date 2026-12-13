use super::*;
use crate::{
    persistence::FleetSave,
    universe::{seats, VesselRuntimeState},
};

impl SimWorld {
    /// Practice is a property of the whole universe, including later launches.
    pub fn set_practice(&mut self) {
        self.practice = true;
        for tv in &mut self.universe.vessels {
            tv.runtime.practice = true;
        }
    }

    /// Background vessels use the same ephemeris for SOI boundaries, lighting and charge.
    pub(super) fn step_fleet(&mut self, dt: f64) {
        if self.universe.vessels.len() < 2 {
            return;
        }
        self.universe.step_background_vessels(&self.catalog, dt);
        let mut crossing = None;
        for tv in &mut self.universe.vessels {
            if tv.id == self.universe.active_vessel_id || tv.vessel.destroyed {
                continue;
            }
            if !tv.vessel.landed {
                if let Some((body, pos, vel)) = Self::transition_for(
                    &self.catalog,
                    &tv.body_id,
                    &tv.vessel,
                    self.mission_time_s,
                ) {
                    tv.body_id = body.id;
                    tv.vessel.pos = pos;
                    tv.vessel.vel = vel;
                    tv.runtime.node = None;
                    tv.runtime.auto_burn = false;
                    crossing = Some(tv.id);
                }
            }
            if let Some(body) = self.catalog.body(&tv.body_id) {
                let sun = Self::sun_at(
                    &self.catalog,
                    &tv.body_id,
                    tv.vessel.pos,
                    self.mission_time_s,
                );
                crate::electrical::step_electrical_system(
                    &mut tv.vessel,
                    &self.catalog,
                    sun,
                    body.radius_m,
                    false,
                    0.,
                    tv.solar_deployed,
                    dt,
                );
            }
        }
        if let Some(id) = crossing {
            self.reset_warp();
            self.record_event(
                FlightEventKind::SoiTransition,
                format!("Fleet #{id} crossed a sphere of influence"),
            );
        }
    }

    pub(super) fn runtime(&self) -> VesselRuntimeState {
        let mut r = self
            .universe
            .active_vessel()
            .expect("active vessel")
            .runtime
            .clone();
        r.practice |= self.practice;
        r.aero_overstress_timer_s = self.aero_overstress_timer_s;
        r.last_aero_stress_ratio = self.last_aero_stress_ratio;
        r.aero_state = self.aero_state;
        r.encounter_check_accum_s = self.encounter_check_accum_s;
        r.orbit_sample_accum_s = self.orbit_sample_accum_s;
        r.node = self.maneuver_node.clone();
        r.sas = self.sas.clone();
        r.autopilot = self.autopilot.clone();
        r.groups = self.action_groups.clone();
        r.crossfeed_off = !self.crossfeed_enabled;
        r.auto_burn = self.maneuver_auto_execute;
        r.landing_assist = self.suicide_burn_enabled;
        r.stats = self.mission_stats.clone();
        r
    }

    pub(super) fn set_runtime(&mut self, r: VesselRuntimeState) {
        self.practice |= r.practice;
        self.aero_overstress_timer_s = r.aero_overstress_timer_s;
        self.last_aero_stress_ratio = r.last_aero_stress_ratio;
        self.aero_state = r.aero_state;
        self.encounter_check_accum_s = r.encounter_check_accum_s;
        self.orbit_sample_accum_s = r.orbit_sample_accum_s;
        self.maneuver_node = r.node;
        self.sas = r.sas;
        self.autopilot = r.autopilot;
        self.action_groups = r.groups;
        self.crossfeed_enabled = !r.crossfeed_off;
        self.maneuver_auto_execute = r.auto_burn;
        self.suicide_burn_enabled = r.landing_assist;
        self.mission_stats = r.stats;
        self.manual_attitude_input = DVec3::ZERO;
        self.manual_rcs_translation = DVec3::ZERO;
        self.cached_dv_mission_time_s.set(-1.0);
    }

    pub(super) fn fleet_snapshot(&self) -> FleetSave {
        let u = &self.universe;
        FleetSave {
            active: u.active_vessel_id,
            active_is_booster: u.active_vessel().is_some_and(|v| v.is_booster),
            next: u.next_vessel_id,
            target: u.target_vessel_id,
            runtime: self.runtime(),
            background: u
                .vessels
                .iter()
                .filter(|v| v.id != u.active_vessel_id)
                .cloned()
                .collect(),
            next_debris: self.next_debris_id,
            next_node: self.next_maneuver_id,
            warp_target: self.warp_target_met_s,
            physics: self.physics.clone(),
        }
    }

    pub(super) fn restore_fleet(&mut self, f: FleetSave) -> Result<(), String> {
        self.next_debris_id = f.next_debris;
        self.next_maneuver_id = f.next_node;
        self.warp_target_met_s = f.warp_target;
        self.physics = f.physics;
        let u = &mut self.universe;
        u.vessels[0].id = f.active;
        u.vessels[0].is_booster = f.active_is_booster;
        u.vessels[0].runtime = f.runtime.clone();
        u.vessels[0].solar_deployed = self.solar_deployed;
        u.active_vessel_id = f.active;
        u.target_vessel_id = f.target;
        u.next_vessel_id = f.next;
        u.vessels.extend(f.background);
        u.vessels.sort_by_key(|v| v.id);
        let mut pilots = std::collections::HashSet::new();
        for v in &mut u.vessels {
            if self.catalog.body(&v.body_id).is_none()
                || v.vessel
                    .parts
                    .iter()
                    .any(|p| self.catalog.part(&p.part_id).is_none())
                || v.runtime.crew.iter().any(|p| !pilots.insert(p.id))
            {
                return Err(format!(
                    "Missing body, part or duplicate crew on vessel #{}",
                    v.id
                ));
            }
            v.vessel.mark_mass_dirty();
            v.vessel.recompute_mass_properties(&self.catalog);
        }
        self.set_runtime(f.runtime);
        if self.practice || self.universe.vessels.iter().any(|tv| tv.runtime.practice) {
            self.set_practice();
        }
        self.refresh_rendezvous();
        Ok(())
    }

    /// Keep a single planetary ephemeris when launching into an existing save.
    pub fn launch_into(&mut self, bp: &VesselBlueprint) -> Result<u64, String> {
        let mut craft = Self::new_on_launchpad(self.catalog.clone(), bp)?;
        let q = DQuat::from_rotation_y(craft.body().angular_velocity_rad_s() * self.mission_time_s);
        craft.vessel.pos = q * craft.vessel.pos;
        craft.vessel.vel = q * craft.vessel.vel;
        craft.vessel.rot = q * craft.vessel.rot;
        self.sync_active_to_universe();
        let id = self
            .universe
            .spawn_background_vessel(craft.body_id, craft.vessel, false);
        let launched = self.universe.vessels.last_mut().unwrap();
        launched.solar_deployed = false;
        launched.runtime.practice = self.practice;
        self.switch_to_vessel(id)?;
        self.universe.target_vessel_id = None;
        self.rendezvous = None;
        self.record_event(FlightEventKind::Stage, format!("New launch #{id}"));
        Ok(id)
    }

    pub fn select_target(&mut self, id: u64) -> Result<(), String> {
        if id == self.universe.active_vessel_id || self.universe.get_vessel(id).is_none() {
            return Err("Select another tracked vessel".into());
        }
        self.universe.target_vessel_id = Some(id);
        self.refresh_rendezvous();
        Ok(())
    }

    pub fn board(&mut self) -> Result<u64, String> {
        let eva = self.universe.active_vessel().ok_or("Missing astronaut")?;
        let home = eva.runtime.eva_parent.ok_or("Not on EVA")?;
        let id = self.universe.target_vessel_id.unwrap_or(home);
        let ship = self
            .universe
            .get_vessel(id)
            .ok_or("Select a nearby cabin")?;
        if ship.vessel.destroyed
            || ship.body_id != self.body_id
            || ship.vessel.pos.distance(self.vessel.pos) > 12.0
            || ship.vessel.vel.distance(self.vessel.vel) > 2.0
            || ship.runtime.crew.len() >= seats(&ship.vessel)
        {
            return Err("Board within 12 m at <2 m/s with a free seat".into());
        }
        let pilot = eva.runtime.crew.first().ok_or("Empty suit")?.clone();
        let suit = eva.id;
        self.switch_to_vessel(id)?;
        self.universe.vessels.retain(|v| v.id != suit);
        self.universe
            .active_vessel_mut()
            .unwrap()
            .runtime
            .crew
            .push(pilot);
        self.universe.target_vessel_id = None;
        self.refresh_rendezvous();
        Ok(id)
    }

    pub fn undock(&mut self) -> Result<u64, String> {
        self.sync_active_to_universe();
        let link = self
            .universe
            .active_vessel()
            .and_then(|v| v.runtime.docked.last())
            .ok_or("No docked module")?
            .clone();
        self.universe.undock_subtree(link.root, &self.catalog)?;
        let av = self.universe.active_vessel_mut().unwrap();
        av.runtime.docked.pop();
        self.vessel = av.vessel.clone();
        let detached = self.universe.vessels.last_mut().unwrap();
        detached.id = link.id;
        detached.runtime = link.runtime;
        detached.vessel.name = link.name;
        self.select_target(link.id)?;
        Ok(link.id)
    }

    pub fn transfer_crew(&mut self, outbound: bool) -> Result<String, String> {
        let v = self.universe.active_vessel_mut().unwrap();
        let home_seats =
            seats(&self.vessel).saturating_sub(v.runtime.docked.iter().map(|m| m.capacity).sum());
        let m = v.runtime.docked.last_mut().ok_or("Dock first")?;
        let (from, to) = if outbound {
            (&mut v.runtime.crew, &mut m.runtime.crew)
        } else {
            (&mut m.runtime.crew, &mut v.runtime.crew)
        };
        if to.len() >= if outbound { m.capacity } else { home_seats } {
            return Err("No free seat in destination".into());
        }
        let p = from.pop().ok_or("No crew in origin cabin")?;
        let msg = format!("{} transferred", p.name);
        to.push(p);
        Ok(msg)
    }

    pub(super) fn process_detached(&mut self, spawned: Vec<DebrisBody>) {
        for d in spawned {
            if !d.parts.iter().any(|p| {
                self.catalog
                    .part(&p.part_id)
                    .is_some_and(|def| def.has_command())
            }) {
                self.debris.push(d);
                continue;
            }
            let mut v = self.vessel.clone();
            v.name = format!("Recovery #{}", d.id);
            v.parts = d.parts;
            let ids: Vec<_> = v.parts.iter().map(|p| p.uid).collect();
            for p in &mut v.parts {
                if p.parent_uid.is_some_and(|id| !ids.contains(&id)) {
                    p.parent_uid = None;
                    p.attach_mode = sim_data::AttachMode::Root;
                }
            }
            v.next_stage = v
                .parts
                .iter()
                .filter(|p| {
                    self.catalog
                        .part(&p.part_id)
                        .is_some_and(|def| def.is_engine() || def.is_parachute())
                })
                .map(|p| p.stage_index)
                .max();
            v.throttle = 0.0;
            v.current_thrust_n = 0.0;
            v.destroyed = false;
            v.pos = d.pos;
            v.vel = d.vel;
            v.rot = d.rot;
            v.ang_vel = d.ang_vel;
            v.mark_mass_dirty();
            v.recompute_mass_properties(&self.catalog);
            let id = self
                .universe
                .spawn_background_vessel(self.body_id.clone(), v, true);
            self.universe
                .vessels
                .last_mut()
                .unwrap()
                .runtime
                .crew
                .clear();
            self.record_event(
                FlightEventKind::Stage,
                format!("Recovery vehicle #{id} available in Fleet"),
            );
        }
    }
}
