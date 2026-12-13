//! Validate the same invariants before saving and before restoring any world in a slot.
//! Catalog-dependent constraints also run on the direct SimWorld::from_snapshot path.
use super::WorldSnapshot;
use crate::{universe::VesselRuntimeState, CareerState, RuntimePart, Vessel};
use sim_data::{
    GameCatalog, PartCategory, PartModule, TANK_HEIGHT_SCALE_RANGE, TANK_RADIUS_SCALE_RANGE,
};
use std::collections::{BTreeMap, HashMap, HashSet};

type Check = Result<(), String>;

fn nonnegative(x: f64) -> bool {
    x.is_finite() && x >= 0.0
}

fn body(id: &str, catalog: Option<&GameCatalog>) -> Check {
    if id.trim().is_empty() || catalog.is_some_and(|c| c.body(id).is_none()) {
        return Err(format!("Missing body_id '{id}'"));
    }
    Ok(())
}

#[derive(Clone, Copy, PartialEq)]
enum Tree {
    Craft,
    Booster,
    Debris,
}

/// Linear, iterative parent walk. A fragment can still name the parent it broke
/// off from. Multiple recovered branches may share one booster body.
fn tree(parts: impl Iterator<Item = (u64, Option<u64>)>, kind: Tree) -> Check {
    let mut parents = HashMap::new();
    let mut roots = 0;
    for (uid, parent) in parts {
        if parents.insert(uid, parent).is_some() {
            return Err(format!("Duplicate part UID {uid}"));
        }
        if parent.is_none() {
            roots += 1;
        }
    }
    // A node visited from a previous starting UID already ends in a validated
    // chain. Revisiting a node from this same starting UID proves a cycle.
    let mut origin = HashMap::with_capacity(parents.len());
    for &uid in parents.keys() {
        let mut next = Some(uid);
        while let Some(p) = next {
            if let Some(&via) = origin.get(&p) {
                if via == uid {
                    return Err(format!("Cycle at part UID {p}"));
                }
                break;
            }
            origin.insert(p, uid);
            match parents.get(&p) {
                Some(&parent) => next = parent,
                None if kind == Tree::Debris => break,
                None => return Err(format!("Part UID {uid}: missing parent_uid {p}")),
            }
        }
    }
    if kind == Tree::Craft && roots != 1 {
        return Err(format!("Expected one root part, found {roots}"));
    }
    Ok(())
}

fn geometry(id: &str, sym: u8, radius: f64, height: f64) -> Check {
    if id.trim().is_empty() {
        return Err("Empty part_id".into());
    }
    if !(1..=8).contains(&sym) {
        return Err(format!("Invalid symmetry_count {sym}"));
    }
    if !TANK_RADIUS_SCALE_RANGE.contains(&radius) || !TANK_HEIGHT_SCALE_RANGE.contains(&height) {
        return Err(format!(
            "Invalid radius_scale {radius} or height_scale {height}"
        ));
    }
    Ok(())
}

/// Catalog volume is per copy. A save contains totals for a whole symmetry group.
pub(super) fn capacities(
    p: &RuntimePart,
    catalog: &GameCatalog,
    suit: bool,
) -> Result<BTreeMap<String, f64>, String> {
    let def = catalog
        .part(&p.part_id)
        .ok_or_else(|| format!("Missing part_id '{}'", p.part_id))?;
    if def.category != PartCategory::Tank && (p.radius_scale != 1.0 || p.height_scale != 1.0) {
        return Err("Only tanks can be scaled".into());
    }
    let mut limits = BTreeMap::new();
    for m in &def.modules {
        if let PartModule::Tank { capacities } = m {
            for (id, cap) in capacities {
                *limits.entry(id.clone()).or_insert(0.0) +=
                    cap * p.scale().volume() * f64::from(p.symmetry_count);
            }
        }
    }
    if suit {
        limits.insert(
            "monoprop".into(),
            crate::world::eva_propellant_volume(catalog),
        );
        let ec = limits.entry("ec".into()).or_insert(0.0);
        *ec = ec.max(50.0);
    }
    Ok(limits)
}

fn part(p: &RuntimePart, catalog: Option<&GameCatalog>, suit: bool) -> Check {
    geometry(&p.part_id, p.symmetry_count, p.radius_scale, p.height_scale)?;
    if !p.vessel_pos.is_finite()
        || p.local_rotation_deg.iter().any(|a| !a.is_finite())
        || !nonnegative(p.temperature_k)
        || !nonnegative(p.ablator_kg)
        || !(0.0..=1.0).contains(&p.current_throttle)
        || !(0.0..=1.0).contains(&p.parachute_deploy_frac)
        || p.flow_exposure
            .iter()
            .chain([&p.windward_exposure])
            .any(|x| !(0.0..=1.0).contains(x))
        || p.flow_ablation
            .iter()
            .chain([&p.ablation_rate_kg_s])
            .any(|x| !nonnegative((*x).into()))
    {
        return Err("Invalid transform, thermal state, throttle or canopy".into());
    }
    for (id, &cap) in &p.capacities_m3 {
        if id.trim().is_empty() || !nonnegative(cap) {
            return Err(format!("Invalid capacity {id}={cap}"));
        }
    }
    for (id, &vol) in &p.resources_m3 {
        let &cap = p
            .capacities_m3
            .get(id)
            .ok_or_else(|| format!("Missing capacity for {id}"))?;
        if !nonnegative(vol) || vol > cap + cap * 1e-10 {
            return Err(format!("Invalid volume {id}={vol}, capacity {cap}"));
        }
    }
    if let Some(catalog) = catalog {
        let limits = capacities(p, catalog, suit)?;
        for (id, &cap) in &p.capacities_m3 {
            let &limit = limits.get(id).ok_or_else(|| format!("No tank for {id}"))?;
            if catalog.resource(id).is_none() || !nonnegative(limit) || cap > limit + limit * 1e-10
            {
                return Err(format!(
                    "Invalid catalog capacity {id}={cap}, limit {limit}"
                ));
            }
        }
    }
    Ok(())
}

fn parts(list: &[RuntimePart], kind: Tree, catalog: Option<&GameCatalog>, suit: bool) -> Check {
    tree(list.iter().map(|p| (p.uid, p.parent_uid)), kind)?;
    for p in list {
        part(p, catalog, suit).map_err(|e| format!("UID {} '{}': {e}", p.uid, p.part_id))?;
    }
    Ok(())
}

fn vessel(v: &Vessel, booster: bool, catalog: Option<&GameCatalog>, suit: bool) -> Check {
    if !v.pos.is_finite()
        || !v.vel.is_finite()
        || !v.ang_vel.is_finite()
        || !v.rot.is_finite()
        || !v.rot.length_squared().is_finite()
        || v.rot.length_squared() < 1e-12
        || !(0.0..=1.0).contains(&v.throttle)
        || ![
            v.current_thrust_n,
            v.current_isp_s,
            v.current_mdot_kg_s,
            v.total_dv_expended_m_s,
        ]
        .into_iter()
        .all(nonnegative)
    {
        return Err("Invalid vessel kinematics or propulsion".into());
    }
    if v.destroyed && v.parts.is_empty() {
        return Ok(());
    }
    if v.parts.is_empty() || (suit && v.parts.len() != 1) {
        return Err("Invalid part count".into());
    }
    parts(
        &v.parts,
        if booster { Tree::Booster } else { Tree::Craft },
        catalog,
        suit,
    )
}

fn career(c: &CareerState) -> Check {
    if !c.funds.is_finite()
        || !c.science_points.is_finite()
        || c.contracts.iter().any(|k| {
            !k.reward_funds.is_finite() || !k.reward_science.is_finite() || !k.threshold.is_finite()
        })
        || c.tech_tree.iter().any(|t| !t.cost_science.is_finite())
        || c.completed_reports
            .iter()
            .any(|r| !r.science_earned.is_finite())
        || c.flags.iter().any(|f| {
            !f.altitude_m.is_finite()
                || !nonnegative(f.mission_time_s)
                || f.body_fixed_dir.iter().any(|x| !x.is_finite())
        })
    {
        return Err("Invalid career balances, reward or record".into());
    }
    Ok(())
}

#[derive(Default)]
struct Ids {
    ships: HashSet<u64>,
    crew: HashSet<u64>,
    nodes: HashSet<u64>,
}

impl Ids {
    fn runtime(&mut self, r: &VesselRuntimeState, catalog: Option<&GameCatalog>) -> Check {
        let a = &r.aero_state;
        let s = &r.stats;
        if ![
            r.paid_launch_cost,
            r.aero_overstress_timer_s,
            r.last_aero_stress_ratio,
            r.encounter_check_accum_s,
            r.orbit_sample_accum_s,
            r.autopilot.target_orbit_alt_m,
            a.dynamic_pressure_pa,
            a.mach,
            a.heat_flux_w_m2,
            a.max_part_temp_k,
            a.max_q_pa,
            s.max_speed_m_s,
            s.max_gee,
            s.max_q_pa,
            s.max_temp_k,
        ]
        .into_iter()
        .all(nonnegative)
            || !s.max_altitude_m.is_finite()
            || !a.aoa_rad.is_finite()
            || !r.autopilot.heading_deg.is_finite()
            || !nonnegative(r.autopilot.stage_cooldown_s)
            || !r.sas.kp.is_finite()
            || !r.sas.kd.is_finite()
            || r.sas.hold_dir_world.is_some_and(|v| !v.is_finite())
        {
            return Err("Invalid flight timer, guidance or telemetry".into());
        }
        for n in r.node.iter().chain(&r.queue) {
            body(&n.body_id, catalog)?;
            if !self.nodes.insert(n.id)
                || !nonnegative(n.burn_time_s)
                || ![n.dv_prograde_m_s, n.dv_normal_m_s, n.dv_radial_m_s]
                    .iter()
                    .all(|n| n.is_finite())
            {
                return Err(format!("Invalid or duplicate maneuver #{}", n.id));
            }
        }
        for pilot in &r.crew {
            if !self.crew.insert(pilot.id) {
                return Err(format!("Duplicate crew #{}", pilot.id));
            }
            for sample in &pilot.samples {
                body(&sample.body_id, catalog)?;
                if !sample.altitude_m.is_finite()
                    || !nonnegative(sample.mission_time_s)
                    || sample.body_fixed_dir.iter().any(|v| !v.is_finite())
                {
                    return Err(format!("Invalid sample on crew #{}", pilot.id));
                }
            }
        }
        for m in &r.docked {
            if !self.ships.insert(m.id) {
                return Err(format!("Duplicate docked vessel #{}", m.id));
            }
            self.runtime(&m.runtime, catalog)
                .map_err(|e| format!("docked #{}: {e}", m.id))?;
        }
        Ok(())
    }
}

impl WorldSnapshot {
    pub fn validate(&self) -> Check {
        self.check(None)
    }
    pub fn validate_catalog(&self, catalog: &GameCatalog) -> Check {
        self.check(Some(catalog))
    }

    fn check(&self, catalog: Option<&GameCatalog>) -> Check {
        if !matches!(self.format_version, 1 | super::SNAPSHOT_FORMAT_VERSION) {
            return Err(format!(
                "Unsupported quicksave format_version {}",
                self.format_version
            ));
        }
        if let Some(cp) = &self.checkpoint {
            for (name, snap) in [("before", cp.before.as_ref()), ("after", Some(&cp.after))] {
                if let Some(s) = snap {
                    if s.checkpoint.is_some() {
                        return Err(format!("Nested checkpoint in {name}"));
                    }
                    s.check(catalog)
                        .map_err(|e| format!("checkpoint.{name}: {e}"))?;
                }
            }
            career(&cp.career).map_err(|e| format!("checkpoint: {e}"))?;
            let design = &cp.design;
            body(&design.target_body_id, catalog)?;
            tree(
                design.parts.iter().map(|p| (p.uid, p.parent_uid)),
                Tree::Craft,
            )
            .map_err(|e| format!("checkpoint.design: {e}"))?;
            for p in &design.parts {
                geometry(&p.part_id, p.symmetry_count, p.radius_scale, p.height_scale)
                    .map_err(|e| format!("checkpoint.design UID {}: {e}", p.uid))?;
                if !p.local_offset.iter().all(|n| n.is_finite())
                    || !p.local_rotation_deg.iter().all(|n| n.is_finite())
                    || !(0.0..=1.0).contains(&p.fuel_fill_ratio)
                    || catalog.is_some_and(|c| c.part(&p.part_id).is_none())
                {
                    return Err(format!(
                        "Invalid checkpoint.design UID {} '{}'",
                        p.uid, p.part_id
                    ));
                }
            }
        }
        if let Some(c) = &self.career {
            career(c)?;
        }
        body(&self.body_id, catalog)?;
        if let Some(id) = &self.maneuver_body_id {
            body(id, catalog)?;
        }
        if ![
            self.mission_time_s,
            self.saved_at_mission_time_s,
            self.target_orbit_alt_m,
            self.mission_max_speed_m_s,
            self.mission_max_gee,
            self.mission_max_q_pa,
            self.mission_max_temp_k,
        ]
        .into_iter()
        .all(nonnegative)
            || !self.mission_max_altitude_m.is_finite()
            || self.warp_index > 7
            || !self.sas_hold_dir.is_finite()
            || !self.launchpad_pos_body_fixed.is_finite()
            || !self.launchpad_up_body_fixed.is_finite()
            || self.maneuver_dv_rtn.iter().any(|v| !v.is_finite())
            || self.maneuver_burn_time_s.is_some_and(|v| !nonnegative(v))
        {
            return Err("Invalid mission time, warp, launchpad, guidance or telemetry".into());
        }
        let mut debris_ids = HashSet::new();
        for d in &self.debris {
            if !debris_ids.insert(d.id)
                || !d.pos.is_finite()
                || !d.vel.is_finite()
                || !d.ang_vel.is_finite()
                || !d.rot.length_squared().is_finite()
                || d.rot.length_squared() < 1e-12
                || ![d.age_s, d.mass_kg, d.drag_area]
                    .into_iter()
                    .all(nonnegative)
            {
                return Err(format!("Invalid debris #{}", d.id));
            }
            parts(&d.parts, Tree::Debris, catalog, false)
                .map_err(|e| format!("debris #{}: {e}", d.id))?;
        }
        let Some(f) = &self.fleet else {
            if self.format_version != 1 {
                return Err("Missing fleet in format 2".into());
            }
            return vessel(
                &self.vessel,
                false,
                catalog,
                self.vessel.name == "EVA Astronaut (Jetpack)",
            );
        };
        let mut ids = Ids::default();
        ids.ships.insert(f.active);
        for b in &f.background {
            if !ids.ships.insert(b.id) {
                return Err(format!("Duplicate fleet vessel #{}", b.id));
            }
            body(&b.body_id, catalog)?;
            vessel(
                &b.vessel,
                b.is_booster,
                catalog,
                b.runtime.eva_parent.is_some(),
            )
            .and_then(|_| ids.runtime(&b.runtime, catalog))
            .map_err(|e| format!("background #{}: {e}", b.id))?;
        }
        if f.target
            .is_some_and(|t| t == f.active || !f.background.iter().any(|v| v.id == t))
        {
            return Err("Invalid fleet target".into());
        }
        vessel(
            &self.vessel,
            f.active_is_booster,
            catalog,
            f.runtime.eva_parent.is_some(),
        )
        .and_then(|_| ids.runtime(&f.runtime, catalog))
        .map_err(|e| format!("active #{}: {e}", f.active))?;
        if ids.ships.iter().any(|id| *id == 0 || *id >= f.next)
            || ids.nodes.iter().any(|id| *id > f.next_node)
            || debris_ids.iter().any(|id| *id > f.next_debris)
            || f.warp_target.is_some_and(|v| !nonnegative(v))
        {
            return Err("Invalid fleet, debris or maneuver IDs or warp target".into());
        }
        Ok(())
    }
}
