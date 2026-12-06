use crate::G0;
use glam::{DMat3, DQuat, DVec3};
use sim_data::{AttachMode, GameCatalog, PartDef, PartInstance, PartModule, VesselBlueprint};
use std::collections::{BTreeMap, HashMap, HashSet};

/// Dynamic composite mass properties in vessel local frame (+Y = nose).
#[derive(Debug, Clone, Copy)]
pub struct MassProperties {
    pub total_mass_kg: f64,
    pub dry_mass_kg: f64,
    pub propellant_mass_kg: f64,
    pub com_body: DVec3,
    pub cop_body: DVec3,
    pub inertia_diag_body: DVec3,
    pub inv_inertia_diag_body: DVec3,
    pub effective_drag_area: f64,
    pub effective_lift_coeff: f64,
    pub parachute_drag_area: f64,
    pub nose_radius_m: f64,
    pub fin_control_torque_scale: f64,
    pub reaction_torque_nm: f64,
    pub sas_capable: bool,
    pub bottom_extent_m: f64,
    pub top_extent_m: f64,
}

impl Default for MassProperties {
    fn default() -> Self {
        Self {
            total_mass_kg: 1000.0,
            dry_mass_kg: 1000.0,
            propellant_mass_kg: 0.0,
            com_body: DVec3::ZERO,
            cop_body: DVec3::ZERO,
            inertia_diag_body: DVec3::splat(1000.0),
            inv_inertia_diag_body: DVec3::splat(1e-3),
            effective_drag_area: 1.0,
            effective_lift_coeff: 0.2,
            parachute_drag_area: 0.0,
            nose_radius_m: 0.5,
            fin_control_torque_scale: 0.0,
            reaction_torque_nm: 0.0,
            sas_capable: false,
            bottom_extent_m: -1.0,
            top_extent_m: 1.0,
        }
    }
}

/// Live runtime state of a single part (or radial symmetry group) on an active vessel.
#[derive(Debug, Clone)]
pub struct RuntimePart {
    pub uid: u64,
    pub part_id: String,
    pub parent_uid: Option<u64>,
    pub attach_mode: AttachMode,
    /// Cumulative position in vessel-local frame (+Y = nose).
    pub vessel_pos: DVec3,
    pub symmetry_count: u8,
    pub stage_index: u32,
    /// Resource volumes (m^3) currently stored across this part's symmetry group.
    pub resources_m3: BTreeMap<String, f64>,
    pub capacities_m3: BTreeMap<String, f64>,
    pub engine_active: bool,
    pub engine_flameout: bool,
    pub decoupler_fired: bool,
    pub parachute_deployed: bool,
    pub temperature_k: f64,
    pub ablator_kg: f64,
    /// Current engine throttle output [0..1] (for exhaust plume rendering).
    pub current_throttle: f64,
}

/// Active multi-stage spacecraft with rigid-body kinematics, real propellant flow, and staging.
#[derive(Debug, Clone)]
pub struct Vessel {
    pub name: String,
    pub parts: Vec<RuntimePart>,
    /// Position in planet-centered inertial frame (m).
    pub pos: DVec3,
    /// Velocity in planet-centered inertial frame (m/s).
    pub vel: DVec3,
    /// Body-to-inertial orientation quaternion (+Y body = nose).
    pub rot: DQuat,
    /// Angular velocity in body frame (rad/s).
    pub ang_vel: DVec3,
    /// Next stage index to activate when Space is pressed (counts down from max_stage -> 0).
    pub next_stage: Option<u32>,
    pub throttle: f64,
    pub landed: bool,
    pub mass_props: MassProperties,
    mass_dirty: bool,
    /// Last computed net thrust magnitude (N) and active specific impulse (s).
    pub current_thrust_n: f64,
    pub current_isp_s: f64,
    pub current_mdot_kg_s: f64,
    pub total_dv_expended_m_s: f64,
}

/// Detached spent booster / debris body simulated independently after staging.
#[derive(Debug, Clone)]
pub struct DebrisBody {
    pub id: u64,
    pub name: String,
    pub parts: Vec<RuntimePart>,
    pub pos: DVec3,
    pub vel: DVec3,
    pub rot: DQuat,
    pub ang_vel: DVec3,
    pub mass_kg: f64,
    pub drag_area: f64,
    pub age_s: f64,
}

impl Vessel {
    /// Instantiate a flight-ready vessel from a declarative `VesselBlueprint` and `GameCatalog`.
    pub fn from_blueprint(blueprint: &VesselBlueprint, catalog: &GameCatalog) -> Result<Self, String> {
        let positions = compute_vessel_local_positions(blueprint);
        let mut parts = Vec::with_capacity(blueprint.parts.len());

        for inst in &blueprint.parts {
            let def = catalog
                .part(&inst.part_id)
                .ok_or_else(|| format!("Unknown part_id '{}'", inst.part_id))?;
            let sym = inst.symmetry_count.max(1) as f64;
            let fill = inst.fuel_fill_ratio.clamp(0.0, 1.0);
            let mut capacities_m3 = BTreeMap::new();
            let mut resources_m3 = BTreeMap::new();
            let mut ablator_kg = 0.0;

            for m in &def.modules {
                match m {
                    PartModule::Tank { capacities } => {
                        for (res_id, &cap) in capacities {
                            let total_cap = cap * sym;
                            *capacities_m3.entry(res_id.clone()).or_insert(0.0) += total_cap;
                            *resources_m3.entry(res_id.clone()).or_insert(0.0) += total_cap * fill;
                        }
                    }
                    PartModule::HeatShield { ablator_kg: ab, .. } => {
                        ablator_kg += ab * sym;
                    }
                    _ => {}
                }
            }

            let vessel_pos = positions.get(&inst.uid).copied().unwrap_or(DVec3::ZERO);
            parts.push(RuntimePart {
                uid: inst.uid,
                part_id: inst.part_id.clone(),
                parent_uid: inst.parent_uid,
                attach_mode: inst.attach_mode,
                vessel_pos,
                symmetry_count: inst.symmetry_count.max(1),
                stage_index: inst.stage_index,
                resources_m3,
                capacities_m3,
                engine_active: false,
                engine_flameout: false,
                decoupler_fired: false,
                parachute_deployed: false,
                temperature_k: 288.15,
                ablator_kg,
                current_throttle: 0.0,
            });
        }

        let next_stage = parts
            .iter()
            .filter(|p| {
                catalog
                    .part(&p.part_id)
                    .map(|d| d.is_engine() || d.is_decoupler() || d.is_parachute())
                    .unwrap_or(false)
            })
            .map(|p| p.stage_index)
            .max();

        let mut vessel = Self {
            name: blueprint.name.clone(),
            parts,
            pos: DVec3::ZERO,
            vel: DVec3::ZERO,
            rot: DQuat::IDENTITY,
            ang_vel: DVec3::ZERO,
            next_stage,
            throttle: 0.0,
            landed: true,
            mass_props: MassProperties::default(),
            mass_dirty: true,
            current_thrust_n: 0.0,
            current_isp_s: 0.0,
            current_mdot_kg_s: 0.0,
            total_dv_expended_m_s: 0.0,
        };
        vessel.recompute_mass_properties(catalog);
        Ok(vessel)
    }

    pub fn mark_mass_dirty(&mut self) {
        self.mass_dirty = true;
    }

    /// Recompute total mass, CoM, CoP, inertia tensor, drag/lift areas only when `mass_dirty` is set.
    pub fn recompute_mass_properties(&mut self, catalog: &GameCatalog) {
        if !self.mass_dirty {
            return;
        }
        self.mass_dirty = false;

        let mut total_mass = 0.0;
        let mut dry_mass = 0.0;
        let mut prop_mass = 0.0;
        let mut weighted_com = DVec3::ZERO;
        let mut weighted_cop = DVec3::ZERO;
        let mut cop_weight = 0.0;
        let mut drag_area = 0.0;
        let mut lift_coeff = 0.0;
        let mut parachute_drag_area = 0.0;
        let mut fin_control_torque_scale = 0.0;
        let mut reaction_torque_nm = 0.0;
        let mut sas_capable = false;
        let mut bottom_extent = f64::INFINITY;
        let mut top_extent = f64::NEG_INFINITY;
        let mut nose_radius = 0.6;
        let mut highest_y = f64::NEG_INFINITY;

        // First pass: mass, CoM, extents, aero areas
        let mut part_masses = Vec::with_capacity(self.parts.len());
        for p in &self.parts {
            let Some(def) = catalog.part(&p.part_id) else {
                part_masses.push(0.0);
                continue;
            };
            let sym = p.symmetry_count.max(1) as f64;
            let p_dry = def.dry_mass_kg * sym;
            let mut p_prop = 0.0;
            for (res_id, &vol) in &p.resources_m3 {
                if let Some(res) = catalog.resource(res_id) {
                    p_prop += vol.max(0.0) * res.density_kg_per_m3;
                }
            }
            let p_total = p_dry + p_prop;
            part_masses.push(p_total);

            total_mass += p_total;
            dry_mass += p_dry;
            prop_mass += p_prop;

            // Symmetry group's centroid lies on the centerline if sym > 1
            let centroid = if p.symmetry_count > 1 {
                DVec3::new(0.0, p.vessel_pos.y, 0.0)
            } else {
                p.vessel_pos
            };
            weighted_com += centroid * p_total;

            let half_h = 0.5 * def.dimensions.height;
            bottom_extent = bottom_extent.min(p.vessel_pos.y - half_h);
            top_extent = top_extent.max(p.vessel_pos.y + half_h);
            if p.vessel_pos.y + half_h > highest_y {
                highest_y = p.vessel_pos.y + half_h;
                nose_radius = def.dimensions.radius_bottom.max(0.3);
            }

            // Stack shielding: inline parts contribute reduced profile drag compared to nose/wide parts
            let part_cd_a = def.drag_cd * def.cross_section_m2 * sym;
            let mut part_aero_weight = part_cd_a * 0.45;
            let mut is_fin = false;

            for m in &def.modules {
                match m {
                    PartModule::Command {
                        reaction_torque_nm: t,
                        sas_capable: sas,
                    } => {
                        reaction_torque_nm += t * sym;
                        if *sas {
                            sas_capable = true;
                        }
                    }
                    PartModule::AeroSurface {
                        lift_coeff: cl,
                        drag_coeff: cd_s,
                        control_authority,
                    } => {
                        lift_coeff += cl * sym * 0.25;
                        part_aero_weight += (cl * 1.4 + cd_s) * def.cross_section_m2 * sym;
                        if *control_authority > 0.0 {
                            is_fin = true;
                            fin_control_torque_scale +=
                                control_authority * def.cross_section_m2 * sym * 1.5;
                        }
                    }
                    PartModule::Parachute {
                        deployed_cd,
                        deploy_area_m2,
                        ..
                    } => {
                        if p.parachute_deployed {
                            parachute_drag_area += deployed_cd * deploy_area_m2 * sym;
                        }
                    }
                    _ => {}
                }
            }

            // Use realistic frontal drag blending so tall cylindrical stacks don't sum drag linearly
            let stack_drag_factor = if is_fin || p.attach_mode == AttachMode::Radial {
                0.65
            } else {
                0.28
            };
            drag_area += part_cd_a * stack_drag_factor;

            weighted_cop += centroid * part_aero_weight;
            cop_weight += part_aero_weight;
        }

        let total_mass = total_mass.max(10.0);
        let com_body = weighted_com / total_mass;
        let cop_body = if cop_weight > 1e-6 {
            weighted_cop / cop_weight
        } else {
            com_body
        };

        // Second pass: parallel-axis inertia tensor diagonal in body frame
        let mut ixx = 0.0;
        let mut iyy = 0.0;
        let mut izz = 0.0;
        for (p, &m) in self.parts.iter().zip(part_masses.iter()) {
            let Some(def) = catalog.part(&p.part_id) else {
                continue;
            };
            let r = def.dimensions.max_radius();
            let h = def.dimensions.height;
            // Solid cylinder approximation around local center
            let local_iyy = 0.5 * m * r * r;
            let local_ixx = (1.0 / 12.0) * m * (3.0 * r * r + h * h);

            let sym = p.symmetry_count.max(1);
            let radial_r = if sym > 1 {
                (p.vessel_pos.x * p.vessel_pos.x + p.vessel_pos.z * p.vessel_pos.z).sqrt()
            } else {
                0.0
            };
            let dy = p.vessel_pos.y - com_body.y;
            let dx = if sym > 1 { 0.0 } else { p.vessel_pos.x - com_body.x };
            let dz = if sym > 1 { 0.0 } else { p.vessel_pos.z - com_body.z };

            ixx += local_ixx + m * (dy * dy + dz * dz + 0.5 * radial_r * radial_r);
            izz += local_ixx + m * (dy * dy + dx * dx + 0.5 * radial_r * radial_r);
            iyy += local_iyy + m * (dx * dx + dz * dz + radial_r * radial_r);
        }

        let inertia_diag = DVec3::new(ixx.max(25.0), iyy.max(12.0), izz.max(25.0));
        let inv_inertia = DVec3::new(
            1.0 / inertia_diag.x,
            1.0 / inertia_diag.y,
            1.0 / inertia_diag.z,
        );

        self.mass_props = MassProperties {
            total_mass_kg: total_mass,
            dry_mass_kg: dry_mass,
            propellant_mass_kg: prop_mass,
            com_body,
            cop_body,
            inertia_diag_body: inertia_diag,
            inv_inertia_diag_body: inv_inertia,
            effective_drag_area: drag_area.max(0.15),
            effective_lift_coeff: lift_coeff,
            parachute_drag_area,
            nose_radius_m: nose_radius,
            fin_control_torque_scale,
            reaction_torque_nm,
            sas_capable,
            bottom_extent_m: if bottom_extent.is_finite() {
                bottom_extent
            } else {
                -1.0
            },
            top_extent_m: if top_extent.is_finite() {
                top_extent
            } else {
                1.0
            },
        };
    }

    /// True if any currently active engine still has fuel (not flamed out).
    pub fn has_active_burning_engines(&self) -> bool {
        self.parts.iter().any(|p| p.engine_active && !p.engine_flameout)
    }

    /// True if all active engines have flamed out (useful for auto-staging).
    pub fn active_engines_depleted(&self) -> bool {
        let any_active = self.parts.iter().any(|p| p.engine_active);
        any_active && !self.has_active_burning_engines()
    }

    /// Fraction of propellant remaining in the currently active stage [0..1].
    pub fn active_stage_fuel_fraction(&self, catalog: &GameCatalog) -> f64 {
        let mut active_stage = None;
        for p in &self.parts {
            if p.engine_active {
                active_stage = Some(active_stage.map_or(p.stage_index, |s: u32| s.max(p.stage_index)));
            }
        }
        let target_stage = active_stage.or(self.next_stage).unwrap_or(0);
        let mut cur = 0.0;
        let mut cap = 0.0;
        for p in &self.parts {
            if p.stage_index == target_stage {
                for (res_id, &max_v) in &p.capacities_m3 {
                    let dens = catalog.resource(res_id).map(|r| r.density_kg_per_m3).unwrap_or(0.0);
                    if dens > 0.0 {
                        cap += max_v * dens;
                        cur += p.resources_m3.get(res_id).copied().unwrap_or(0.0) * dens;
                    }
                }
            }
        }
        if cap > 1e-6 {
            (cur / cap).clamp(0.0, 1.0)
        } else {
            0.0
        }
    }

    /// Activate the next stage in sequence: ignites engines, fires decouplers (splitting detached
    /// child subtrees into independent `DebrisBody` entities with real separation impulse!),
    /// and deploys parachutes if atmospheric pressure is sufficient.
    pub fn activate_next_stage(
        &mut self,
        catalog: &GameCatalog,
        ambient_pressure_pa: f64,
        next_debris_id: &mut u64,
    ) -> Vec<DebrisBody> {
        let Some(stage) = self.next_stage else {
            return Vec::new();
        };

        let mut decouplers_to_fire = Vec::new();
        for p in &mut self.parts {
            if p.stage_index != stage {
                continue;
            }
            let Some(def) = catalog.part(&p.part_id) else {
                continue;
            };
            for m in &def.modules {
                match m {
                    PartModule::Engine { .. } => {
                        p.engine_active = true;
                        p.engine_flameout = false;
                    }
                    PartModule::Decoupler {
                        ejection_impulse_ns,
                    } => {
                        if !p.decoupler_fired {
                            p.decoupler_fired = true;
                            decouplers_to_fire.push((p.uid, *ejection_impulse_ns));
                        }
                    }
                    PartModule::Parachute {
                        min_pressure_pa, ..
                    } => {
                        if ambient_pressure_pa >= *min_pressure_pa {
                            p.parachute_deployed = true;
                        }
                    }
                    _ => {}
                }
            }
        }

        // Split detached subtrees below fired decouplers into independent DebrisBody entities
        let mut spawned_debris = Vec::new();
        if !decouplers_to_fire.is_empty() {
            // Map parent -> children
            let mut children_map: HashMap<u64, Vec<u64>> = HashMap::new();
            for p in &self.parts {
                if let Some(pid) = p.parent_uid {
                    children_map.entry(pid).or_default().push(p.uid);
                }
            }

            let mut all_detached = HashSet::new();
            let mut total_impulse_ns = 0.0;

            for (dec_uid, impulse) in decouplers_to_fire {
                let mut stack = vec![dec_uid];
                let mut subtree_uids = HashSet::new();
                while let Some(u) = stack.pop() {
                    if subtree_uids.insert(u) {
                        if let Some(ch) = children_map.get(&u) {
                            stack.extend(ch.iter().copied());
                        }
                    }
                }
                if !subtree_uids.is_empty() {
                    total_impulse_ns += impulse;
                    all_detached.extend(subtree_uids);
                }
            }

            if !all_detached.is_empty() {
                let mut debris_parts = Vec::new();
                let mut keep_parts = Vec::new();
                for mut p in self.parts.drain(..) {
                    if all_detached.contains(&p.uid) {
                        p.engine_active = false;
                        p.current_throttle = 0.0;
                        debris_parts.push(p);
                    } else {
                        keep_parts.push(p);
                    }
                }
                self.parts = keep_parts;
                self.mark_mass_dirty();
                self.recompute_mass_properties(catalog);

                // Compute debris mass & centroid
                let mut d_mass = 0.0;
                let mut d_com_local = DVec3::ZERO;
                let mut d_drag = 0.0;
                for dp in &debris_parts {
                    if let Some(def) = catalog.part(&dp.part_id) {
                        let sym = dp.symmetry_count.max(1) as f64;
                        let mut m = def.dry_mass_kg * sym;
                        for (rid, &vol) in &dp.resources_m3 {
                            if let Some(res) = catalog.resource(rid) {
                                m += vol * res.density_kg_per_m3;
                            }
                        }
                        d_mass += m;
                        d_com_local += dp.vessel_pos * m;
                        d_drag += def.drag_cd * def.cross_section_m2 * sym * 0.35;
                    }
                }
                let d_mass = d_mass.max(10.0);
                d_com_local /= d_mass;

                // Apply real equal-and-opposite separation impulse along vessel axis (+Y forward)
                let axis_world = self.rot * DVec3::Y;
                let dv_vessel = total_impulse_ns / self.mass_props.total_mass_kg.max(10.0);
                let dv_debris = total_impulse_ns / d_mass;
                self.vel += axis_world * dv_vessel;

                let debris_world_pos = self.pos + self.rot * (d_com_local - self.mass_props.com_body);
                *next_debris_id += 1;
                spawned_debris.push(DebrisBody {
                    id: *next_debris_id,
                    name: format!("{} Stage {} Debris", self.name, stage),
                    parts: debris_parts,
                    pos: debris_world_pos,
                    vel: self.vel - axis_world * (dv_vessel + dv_debris),
                    rot: self.rot,
                    ang_vel: self.ang_vel + DVec3::new(0.08, 0.0, -0.05),
                    mass_kg: d_mass,
                    drag_area: d_drag.max(0.4),
                    age_s: 0.0,
                });
            }
        }

        // Advance next_stage to next lower stage that contains any activatable part
        self.next_stage = self
            .parts
            .iter()
            .filter(|p| p.stage_index < stage)
            .filter(|p| {
                catalog
                    .part(&p.part_id)
                    .map(|d| d.is_engine() || d.is_decoupler() || d.is_parachute())
                    .unwrap_or(false)
            })
            .map(|p| p.stage_index)
            .max();

        self.mark_mass_dirty();
        self.recompute_mass_properties(catalog);
        spawned_debris
    }

    /// Evaluate and burn active engines for `dt` seconds.
    /// Returns `(thrust_force_world, gimbal_torque_body)` using exact pressure-interpolated
    /// thrust/Isp and real stage-aware propellant draw.
    pub fn step_propulsion(
        &mut self,
        catalog: &GameCatalog,
        pressure_ratio: f64,
        gimbal_cmd_body: DVec3,
        dt: f64,
    ) -> (DVec3, DVec3) {
        let p_ratio = pressure_ratio.clamp(0.0, 1.5);
        let throttle = self.throttle.clamp(0.0, 1.0);
        let com = self.mass_props.com_body;

        // Collect indices of active engines first so we can draw fuel from connected tanks cleanly.
        let mut engine_indices = Vec::new();
        for (idx, p) in self.parts.iter().enumerate() {
            if p.engine_active {
                engine_indices.push(idx);
            }
        }

        let mut total_thrust_body = DVec3::ZERO;
        let mut total_torque_body = DVec3::ZERO;
        let mut total_thrust_mag = 0.0;
        let mut total_mdot = 0.0;
        let mut burned_any = false;

        for idx in engine_indices {
            let (part_id, sym, stage_idx, eng_pos) = {
                let p = &self.parts[idx];
                (p.part_id.clone(), p.symmetry_count.max(1) as f64, p.stage_index, p.vessel_pos)
            };
            let Some(def) = catalog.part(&part_id) else {
                continue;
            };
            let Some((thrust_vac, thrust_sl, isp_vac, _isp_sl, gimbal_deg, min_thr, mixture)) =
                extract_engine_spec(def)
            else {
                continue;
            };

            if throttle <= 1e-5 {
                self.parts[idx].current_throttle = 0.0;
                continue;
            }

            let eff_throttle = min_thr + (1.0 - min_thr) * throttle;
            // Exact rocket equation mass flow rate is determined by chamber pressure & throat area
            // (proportional to F_vac / (Isp_vac * g0)), while net thrust varies with ambient pressure:
            // F(P_atm) = F_vac - (F_vac - F_sl) * (P_atm / P_0)
            let mdot_full = (thrust_vac * sym) / (isp_vac * G0);
            let mdot_req = mdot_full * eff_throttle;
            let mass_req = mdot_req * dt;

            // Draw propellant from tanks in same stage first, then crossfeed from connected upper tanks
            // only if same-stage tanks are empty (never crossfeed across an unfired decoupler).
            let burn_frac = self.consume_propellant(catalog, stage_idx, mixture, mass_req);
            if burn_frac <= 1e-6 {
                self.parts[idx].engine_flameout = true;
                self.parts[idx].current_throttle = 0.0;
                continue;
            }

            burned_any = true;
            self.parts[idx].engine_flameout = false;
            self.parts[idx].current_throttle = eff_throttle * burn_frac;

            let f_engine = (thrust_vac - (thrust_vac - thrust_sl) * p_ratio).max(0.0)
                * sym
                * eff_throttle
                * burn_frac;
            let mdot_actual = mdot_req * burn_frac;
            total_thrust_mag += f_engine;
            total_mdot += mdot_actual;

            // TVG gimbal deflection: gimbal_cmd_body.x pitches around +X, .z pitches around +Z
            let max_gimbal_rad = gimbal_deg.to_radians();
            // To create positive torque around +X when nozzle is at -Y:
            // r = (0, -L, 0), F = (fx, fy, fz) -> r × F = (-L*fz, 0, L*fx)
            // So for desired torque (+tx, 0, +tz), we want fz = -sin(cmd.x * max_g), fx = +sin(cmd.z * max_g)!
            let gx = (gimbal_cmd_body.z.clamp(-1.0, 1.0)) * max_gimbal_rad;
            let gz = (-gimbal_cmd_body.x.clamp(-1.0, 1.0)) * max_gimbal_rad;
            let thrust_dir_body = DVec3::new(gx.sin(), (gx.cos() * gz.cos()).max(0.5), gz.sin()).normalize();
            let f_vec_body = thrust_dir_body * f_engine;

            total_thrust_body += f_vec_body;
            let lever = DVec3::new(0.0, eng_pos.y - com.y, 0.0);
            total_torque_body += lever.cross(f_vec_body);
        }

        if burned_any {
            let m0 = self.mass_props.total_mass_kg;
            self.mark_mass_dirty();
            self.recompute_mass_properties(catalog);
            let m1 = self.mass_props.total_mass_kg;
            if total_mdot > 1e-9 && m1 > 0.0 && m0 > m1 {
                let eff_isp = total_thrust_mag / (total_mdot * G0);
                self.total_dv_expended_m_s += eff_isp * G0 * (m0 / m1).ln();
            }
        }

        self.current_thrust_n = total_thrust_mag;
        self.current_mdot_kg_s = total_mdot;
        self.current_isp_s = if total_mdot > 1e-9 {
            total_thrust_mag / (total_mdot * G0)
        } else {
            0.0
        };

        let thrust_world = self.rot * total_thrust_body;
        (thrust_world, total_torque_body)
    }

    /// Consume propellant according to `mixture` mass fractions from tanks belonging to `stage_index`.
    /// Returns fraction `[0..1]` of requested burn achieved (1.0 = full burn, 0.0 = flameout).
    fn consume_propellant(
        &mut self,
        catalog: &GameCatalog,
        stage_index: u32,
        mixture: &BTreeMap<String, f64>,
        total_mass_kg: f64,
    ) -> f64 {
        if total_mass_kg <= 1e-12 {
            return 1.0;
        }

        // Compute maximum achievable fraction across all propellants in the mixture
        // from tanks in `stage_index` (strict stage isolation so first-stage engines never drain
        // upper-stage tanks!).
        let mut avail_frac = 1.0_f64;
        for (res_id, &frac) in mixture {
            let Some(res) = catalog.resource(res_id) else {
                return 0.0;
            };
            if res.density_kg_per_m3 <= 0.0 {
                continue;
            }
            let req_vol = (total_mass_kg * frac) / res.density_kg_per_m3;
            let mut available_vol = 0.0;
            for p in &self.parts {
                if p.stage_index == stage_index {
                    available_vol += p.resources_m3.get(res_id).copied().unwrap_or(0.0);
                }
            }
            if available_vol <= 1e-12 {
                return 0.0;
            }
            avail_frac = avail_frac.min((available_vol / req_vol).clamp(0.0, 1.0));
        }

        if avail_frac <= 1e-9 {
            return 0.0;
        }

        // Deduct proportionally from all stage tanks holding each propellant
        for (res_id, &frac) in mixture {
            let Some(res) = catalog.resource(res_id) else {
                continue;
            };
            if res.density_kg_per_m3 <= 0.0 {
                continue;
            }
            let mut to_draw = (total_mass_kg * frac * avail_frac) / res.density_kg_per_m3;
            for p in &mut self.parts {
                if p.stage_index == stage_index && to_draw > 1e-12 {
                    if let Some(stored) = p.resources_m3.get_mut(res_id) {
                        let take = stored.min(to_draw);
                        *stored = (*stored - take).max(0.0);
                        to_draw -= take;
                    }
                }
            }
        }

        avail_frac
    }

    /// Compute the 3x3 world-frame inertia matrix (useful for diagnostics/tests).
    pub fn inertia_matrix_body(&self) -> DMat3 {
        DMat3::from_diagonal(self.mass_props.inertia_diag_body)
    }
}

/// Resolve cumulative vessel-local coordinates for every part in a blueprint tree.
pub fn compute_vessel_local_positions(blueprint: &VesselBlueprint) -> HashMap<u64, DVec3> {
    let by_uid: HashMap<u64, &PartInstance> = blueprint.parts.iter().map(|p| (p.uid, p)).collect();
    let mut cache: HashMap<u64, DVec3> = HashMap::new();

    fn resolve(
        uid: u64,
        by_uid: &HashMap<u64, &PartInstance>,
        cache: &mut HashMap<u64, DVec3>,
        depth: usize,
    ) -> DVec3 {
        if let Some(&pos) = cache.get(&uid) {
            return pos;
        }
        if depth > 64 {
            return DVec3::ZERO;
        }
        let Some(inst) = by_uid.get(&uid) else {
            return DVec3::ZERO;
        };
        let local = DVec3::from_array(inst.local_offset);
        let pos = match inst.parent_uid {
            Some(pid) => resolve(pid, by_uid, cache, depth + 1) + local,
            None => local,
        };
        cache.insert(uid, pos);
        pos
    }

    for inst in &blueprint.parts {
        resolve(inst.uid, &by_uid, &mut cache, 0);
    }
    cache
}

pub fn extract_engine_spec(
    def: &PartDef,
) -> Option<(f64, f64, f64, f64, f64, f64, &BTreeMap<String, f64>)> {
    for m in &def.modules {
        if let PartModule::Engine {
            thrust_vac_n,
            thrust_sl_n,
            isp_vac_s,
            isp_sl_s,
            gimbal_deg,
            min_throttle,
            mixture,
            ..
        } = m
        {
            return Some((
                *thrust_vac_n,
                *thrust_sl_n,
                *isp_vac_s,
                *isp_sl_s,
                *gimbal_deg,
                *min_throttle,
                mixture,
            ));
        }
    }
    None
}
