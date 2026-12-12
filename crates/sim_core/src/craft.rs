use crate::G0;
use glam::{DMat3, DQuat, DVec3, EulerRot};
use serde::{Deserialize, Serialize};
use sim_data::{
    AttachMode, AttachNodeKind, GameCatalog, PartCategory, PartDef, PartInstance, PartModule,
    PartScale, PartShape, ShapeKind, VesselBlueprint,
};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::f64::consts::PI;

/// Nominal hydrazine / cold-gas RCS specific impulse (seconds).
pub const RCS_ISP_S: f64 = 240.0;
/// Base linear RCS thrust per command pod / RCS thruster block (Newtons).
pub const RCS_BASE_THRUST_N: f64 = 1_200.0;
/// Bonus attitude control torque (N·m) provided when RCS is active with monopropellant.
pub const RCS_ATTITUDE_TORQUE_NM: f64 = 2_500.0;
/// Default monopropellant density fallback (kg/m^3) if catalog lookup is unavailable.
const DEFAULT_MONOPROP_DENSITY_KG_M3: f64 = 1004.0;

fn default_true() -> bool {
    true
}

fn default_one_u8() -> u8 {
    1
}

fn default_one_f64() -> f64 {
    1.0
}

fn default_ambient_temp_k() -> f64 {
    288.15
}

/// Detected axial aerodynamic cross-section expansion shoulder along the vessel body axis (+Y = nose).
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
pub struct MachShoulder {
    pub y_body_m: f32,
    pub radius_m: f32,
    pub step_strength: f32,
}

/// Dynamic composite mass properties in vessel local frame (+Y = nose).
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(default)]
pub struct MassProperties {
    pub total_mass_kg: f64,
    pub dry_mass_kg: f64,
    pub propellant_mass_kg: f64,
    pub com_body: DVec3,
    pub cop_body: DVec3,
    pub inertia_diag_body: DVec3,
    pub inv_inertia_diag_body: DVec3,
    pub effective_drag_area: f64,
    /// Transonic wave-drag form multiplier derived from top-most leading geometry
    /// (< 1.0 for sleek nosecones/fairings/conical pods, > 1.0 for blunt flat tank tops).
    pub wave_drag_factor: f64,
    pub effective_lift_coeff: f64,
    pub parachute_drag_area: f64,
    /// Average body-frame attachment point of actively inflating/deployed parachutes.
    pub parachute_anchor_body: DVec3,
    pub nose_radius_m: f64,
    pub fin_control_torque_scale: f64,
    pub reaction_torque_nm: f64,
    pub sas_capable: bool,
    pub bottom_extent_m: f64,
    pub top_extent_m: f64,
    /// Top aerodynamic cross-section expansion shoulders (sorted by `step_strength` descending)
    /// used to anchor physically sized transonic Mach condensation cones.
    pub mach_shoulders: [MachShoulder; 4],
    pub mach_shoulder_count: u8,
    /// Maximum outer body envelope radius (m) across attached structural/radial parts.
    pub max_radius_m: f64,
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
            wave_drag_factor: 1.0,
            effective_lift_coeff: 0.2,
            parachute_drag_area: 0.0,
            parachute_anchor_body: DVec3::new(0.0, 1.0, 0.0),
            nose_radius_m: 0.5,
            fin_control_torque_scale: 0.0,
            reaction_torque_nm: 0.0,
            sas_capable: false,
            bottom_extent_m: -1.0,
            top_extent_m: 1.0,
            mach_shoulders: [MachShoulder::default(); 4],
            mach_shoulder_count: 0,
            max_radius_m: 0.625,
        }
    }
}

/// Live runtime state of a single part (or radial symmetry group) on an active vessel.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RuntimePart {
    pub uid: u64,
    pub part_id: String,
    #[serde(default)]
    pub parent_uid: Option<u64>,
    pub attach_mode: AttachMode,
    /// Cumulative position in vessel-local frame (+Y = nose).
    pub vessel_pos: DVec3,
    #[serde(default = "default_one_u8")]
    pub symmetry_count: u8,
    #[serde(default)]
    pub stage_index: u32,
    /// Local Euler rotation in degrees `[pitch_x, roll_y, yaw_z]` copied from blueprint.
    #[serde(default)]
    pub local_rotation_deg: [f32; 3],
    /// True once a payload fairing module on this part has been jettisoned during staging.
    #[serde(default)]
    pub fairing_jettisoned: bool,
    /// Resource volumes (m^3) currently stored across this part's symmetry group.
    #[serde(default)]
    pub resources_m3: BTreeMap<String, f64>,
    #[serde(default)]
    pub capacities_m3: BTreeMap<String, f64>,
    #[serde(default)]
    pub engine_active: bool,
    #[serde(default)]
    pub engine_flameout: bool,
    #[serde(default)]
    pub decoupler_fired: bool,
    #[serde(default)]
    pub parachute_deployed: bool,
    /// Smooth canopy inflation fraction `[0.0..=1.0]` (0.15 drogue -> 1.0 full main canopy).
    #[serde(default)]
    pub parachute_deploy_frac: f64,
    #[serde(default = "default_ambient_temp_k")]
    pub temperature_k: f64,
    #[serde(default)]
    pub ablator_kg: f64,
    /// Current engine throttle output [0..1] (smoothly spooled; used for thrust & plume rendering).
    #[serde(default)]
    pub current_throttle: f64,
    /// Instantaneous 3D airflow windward exposure [0.0 = shadowed in wake, 1.0 = fully exposed].
    #[serde(default)]
    pub windward_exposure: f32,
    /// Direct geometric visibility of the air for each copy in part_copies order.
    /// Unused slots, vacuum and legacy snapshots default to zero.
    #[serde(default)]
    pub flow_exposure: [f32; 8],
    /// Local mass loss in kg/s. Symmetric copies can ablate at different rates.
    #[serde(default)]
    pub flow_ablation: [f32; 8],
    /// Live ablator burn rate on this tick (kg/s) for GPU ablation sparks & plume coupling.
    #[serde(default)]
    pub ablation_rate_kg_s: f32,
    /// Procedural tank diameter multiplier (already clamped; always `1.0` on non-tank parts).
    #[serde(default = "default_one_f64")]
    pub radius_scale: f64,
    /// Procedural tank length multiplier (already clamped; always `1.0` on non-tank parts).
    #[serde(default = "default_one_f64")]
    pub height_scale: f64,
}

impl RuntimePart {
    #[inline]
    pub fn scale(&self) -> PartScale {
        PartScale {
            radius: self.radius_scale,
            height: self.height_scale,
        }
    }

    /// Actual outer dimensions of this part after procedural tank scaling.
    #[inline]
    pub fn dimensions(&self, def: &PartDef) -> PartShape {
        self.scale().apply(def.dimensions)
    }

    /// Structural dry mass (kg) of the whole symmetry group after procedural tank scaling.
    #[inline]
    pub fn group_dry_mass_kg(&self, def: &PartDef) -> f64 {
        def.dry_mass_kg * self.scale().dry_mass() * self.symmetry_count.max(1) as f64
    }

    /// Reference frontal area (m²) of one copy after procedural tank scaling.
    #[inline]
    pub fn cross_section_m2(&self, def: &PartDef) -> f64 {
        def.cross_section_m2 * self.scale().area()
    }
}

/// Active multi-stage spacecraft with rigid-body kinematics, real propellant flow, and staging.
#[derive(Debug, Clone, Serialize, Deserialize)]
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
    #[serde(default)]
    pub next_stage: Option<u32>,
    #[serde(default)]
    pub throttle: f64,
    #[serde(default)]
    pub landed: bool,
    /// True when the vessel has safely splashed down (or come to rest) on an ocean surface.
    #[serde(default)]
    pub splashed: bool,
    /// Deployable landing-leg extension state (`L` key). True = extended for touchdown (+drag, softer/higher safe touchdown speed).
    #[serde(default)]
    pub landing_legs_deployed: bool,
    /// Reaction Control System (6DOF linear translation + attitude assist) armed state.
    #[serde(default)]
    pub rcs_enabled: bool,
    /// True when the vessel has been completely destroyed (root pod or all parts lost).
    #[serde(default)]
    pub destroyed: bool,
    #[serde(default)]
    pub mass_props: MassProperties,
    #[serde(default = "default_true")]
    mass_dirty: bool,
    /// Last computed net thrust magnitude (N) and active specific impulse (s).
    #[serde(default)]
    pub current_thrust_n: f64,
    #[serde(default)]
    pub current_isp_s: f64,
    #[serde(default)]
    pub current_mdot_kg_s: f64,
    #[serde(default)]
    pub total_dv_expended_m_s: f64,
}

/// Detached spent booster / debris body simulated independently after staging.
#[derive(Debug, Clone, Serialize, Deserialize)]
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
    #[serde(default)]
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
            let scale = inst.scale_for(def);
            let mut capacities_m3 = BTreeMap::new();
            let mut resources_m3 = BTreeMap::new();
            let mut ablator_kg = 0.0;

            for m in &def.modules {
                match m {
                    PartModule::Tank { capacities } => {
                        for (res_id, &cap) in capacities {
                            let total_cap = cap * scale.volume() * sym;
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
                local_rotation_deg: inst.local_rotation_deg,
                fairing_jettisoned: false,
                resources_m3,
                capacities_m3,
                engine_active: false,
                engine_flameout: false,
                decoupler_fired: false,
                parachute_deployed: false,
                parachute_deploy_frac: 0.0,
                temperature_k: 288.15,
                ablator_kg,
                current_throttle: 0.0,
                windward_exposure: 0.0,
                flow_exposure: [0.0; 8],
                flow_ablation: [0.0; 8],
                ablation_rate_kg_s: 0.0,
                radius_scale: scale.radius,
                height_scale: scale.height,
            });
        }

        let next_stage = parts
            .iter()
            .filter(|p| {
                catalog
                    .part(&p.part_id)
                    .map(|d| d.is_engine() || d.is_decoupler() || d.is_parachute() || d.is_fairing())
                    .unwrap_or(false)
            })
            .map(|p| p.stage_index)
            .max();

        let has_legs = parts.iter().any(|p| p.part_id.contains("landing_leg"));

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
            splashed: false,
            landing_legs_deployed: has_legs,
            rcs_enabled: false,
            destroyed: false,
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

    /// Fast O(N) zero-allocation mass/CoM/inertia update used during propellant burning.
    ///
    /// Updates `total_mass_kg`, `dry_mass_kg`, `propellant_mass_kg`, `com_body`,
    /// `inertia_diag_body`, and `inv_inertia_diag_body` in two linear passes without any heap
    /// allocation and without rerunning the O(N²) aerodynamic stack-shielding pass.
    pub fn recompute_mass_and_inertia_fast(&mut self, catalog: &GameCatalog) {
        self.mass_dirty = false;
        if self.parts.is_empty() {
            self.mass_props = MassProperties::default();
            return;
        }

        let mut total_mass = 0.0;
        let mut dry_mass = 0.0;
        let mut prop_mass = 0.0;
        let mut weighted_com = DVec3::ZERO;

        let dry_override_kg = if self.name.starts_with("EVA Astronaut") && self.parts.len() == 1 {
            Some(97.0_f64)
        } else {
            None
        };
        for p in &self.parts {
            let Some(def) = catalog.part(&p.part_id) else {
                continue;
            };
            let p_dry = dry_override_kg.unwrap_or_else(|| p.group_dry_mass_kg(def));
            let mut p_prop = 0.0;
            for (res_id, &vol) in &p.resources_m3 {
                if let Some(res) = catalog.resource(res_id) {
                    p_prop += vol.max(0.0) * res.density_kg_per_m3;
                }
            }
            let p_total = p_dry + p_prop;
            total_mass += p_total;
            dry_mass += p_dry;
            prop_mass += p_prop;

            let centroid = if p.symmetry_count > 1 {
                DVec3::new(0.0, p.vessel_pos.y, 0.0)
            } else {
                p.vessel_pos
            };
            weighted_com += centroid * p_total;
        }

        let total_mass = total_mass.max(10.0);
        let com_body = weighted_com / total_mass;

        let mut ixx = 0.0;
        let mut iyy = 0.0;
        let mut izz = 0.0;
        for p in &self.parts {
            let Some(def) = catalog.part(&p.part_id) else {
                continue;
            };
            let sym_u8 = p.symmetry_count.max(1);
            let mut m = dry_override_kg.unwrap_or_else(|| p.group_dry_mass_kg(def));
            for (res_id, &vol) in &p.resources_m3 {
                if let Some(res) = catalog.resource(res_id) {
                    m += vol.max(0.0) * res.density_kg_per_m3;
                }
            }
            let dims = p.dimensions(def);
            let r = dims.max_radius();
            let h = dims.height;
            let local_iyy = 0.5 * m * r * r;
            let local_ixx = (1.0 / 12.0) * m * (3.0 * r * r + h * h);

            let radial_r = if sym_u8 > 1 {
                (p.vessel_pos.x * p.vessel_pos.x + p.vessel_pos.z * p.vessel_pos.z).sqrt()
            } else {
                0.0
            };
            let dy = p.vessel_pos.y - com_body.y;
            let dx = if sym_u8 > 1 {
                0.0
            } else {
                p.vessel_pos.x - com_body.x
            };
            let dz = if sym_u8 > 1 {
                0.0
            } else {
                p.vessel_pos.z - com_body.z
            };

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

        self.mass_props.total_mass_kg = total_mass;
        self.mass_props.dry_mass_kg = dry_mass;
        self.mass_props.propellant_mass_kg = prop_mass;
        self.mass_props.com_body = com_body;
        self.mass_props.inertia_diag_body = inertia_diag;
        self.mass_props.inv_inertia_diag_body = inv_inertia;
    }

    /// Recompute total mass, CoM, CoP, inertia tensor, stack-shielded drag/lift areas only when `mass_dirty` is set.
    pub fn recompute_mass_properties(&mut self, catalog: &GameCatalog) {
        if !self.mass_dirty {
            return;
        }
        self.mass_dirty = false;

        if self.parts.is_empty() {
            self.mass_props = MassProperties::default();
            return;
        }

        let mut total_mass = 0.0;
        let mut dry_mass = 0.0;
        let mut prop_mass = 0.0;
        let mut weighted_com = DVec3::ZERO;
        let mut weighted_cop = DVec3::ZERO;
        let mut cop_weight = 0.0;
        let mut drag_area = 0.0;
        let mut lift_coeff = 0.0;
        let mut parachute_drag_area = 0.0;
        let mut weighted_chute_anchor = DVec3::ZERO;
        let mut fin_control_torque_scale = 0.0;
        let mut reaction_torque_nm = 0.0;
        let mut sas_capable = false;
        let mut bottom_extent = f64::INFINITY;
        let mut top_extent = f64::NEG_INFINITY;
        let mut nose_radius = 0.6;
        let mut highest_y = f64::NEG_INFINITY;
        let mut top_wave_drag_factor = 1.0_f64;

        // Precompute vertical stack shielding radii: for each non-fin part, find the widest
        // coaxial part stacked immediately above it (within lateral distance <= 0.35 m and above in +Y).
        // Using a simple O(N^2) scan over the tiny part count (typically 3..25 parts) avoids heap allocations!
        let n_parts = self.parts.len();
        let mut part_masses = Vec::with_capacity(n_parts);

        // Pre-scan intact (non-jettisoned) payload fairings for aerodynamic payload shielding.
        let mut active_fairings: [(usize, DVec3, f64, f64); 8] = [(0, DVec3::ZERO, 0.0, 0.0); 8];
        let mut fairing_count = 0usize;
        for (fi, fp) in self.parts.iter().enumerate() {
            if fp.fairing_jettisoned || fairing_count >= active_fairings.len() {
                continue;
            }
            if let Some(fdef) = catalog.part(&fp.part_id) {
                for m in &fdef.modules {
                    if let PartModule::Fairing {
                        fairing_radius_m,
                        fairing_height_m,
                        ..
                    } = m
                    {
                        active_fairings[fairing_count] =
                            (fi, fp.vessel_pos, *fairing_radius_m, *fairing_height_m);
                        fairing_count += 1;
                        break;
                    }
                }
            }
        }

        let eva_dry_override_kg = if self.name.starts_with("EVA Astronaut") && self.parts.len() == 1
        {
            Some(97.0_f64)
        } else {
            None
        };
        for (i, p) in self.parts.iter().enumerate() {
            let Some(def) = catalog.part(&p.part_id) else {
                part_masses.push(0.0);
                continue;
            };
            let sym = p.symmetry_count.max(1) as f64;
            let dims = p.dimensions(def);
            let cross_section_m2 = p.cross_section_m2(def);
            let p_dry = eva_dry_override_kg.unwrap_or_else(|| p.group_dry_mass_kg(def));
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

            let half_h = 0.5 * dims.height;
            let part_top_y = p.vessel_pos.y + half_h;
            let part_bot_y = p.vessel_pos.y - half_h;
            bottom_extent = bottom_extent.min(part_bot_y);
            top_extent = top_extent.max(part_top_y);

            let is_fin_shape = dims.kind == ShapeKind::Fin;
            if !is_fin_shape && part_top_y > highest_y {
                highest_y = part_top_y;
                nose_radius = dims.radius_bottom.max(0.3);
                top_wave_drag_factor = classify_nose_wave_drag_factor(def);
            }

            let mut is_fin = is_fin_shape;
            let mut part_aero_weight = def.drag_cd * cross_section_m2 * sym * 0.45;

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
                        part_aero_weight += (cl * 1.4 + cd_s) * cross_section_m2 * sym;
                        if *control_authority > 0.0 {
                            is_fin = true;
                            fin_control_torque_scale +=
                                control_authority * cross_section_m2 * sym * 1.5;
                        }
                    }
                    PartModule::Parachute {
                        deployed_cd,
                        deploy_area_m2,
                        ..
                    } if p.parachute_deployed && p.parachute_deploy_frac > 1e-4 => {
                        let chute_cd_a =
                            deployed_cd * deploy_area_m2 * p.parachute_deploy_frac * sym;
                        parachute_drag_area += chute_cd_a;
                        weighted_chute_anchor += centroid * chute_cd_a;
                    }
                    _ => {}
                }
            }

            let is_landing_leg = p.part_id.contains("landing_leg");

            // Check if this part is aerodynamically shielded inside any intact payload fairing shell.
            let mut fairing_drag_mult = 1.0_f64;
            for &(fi, fpos, frad, fheight) in &active_fairings[..fairing_count] {
                if fi == i {
                    continue;
                }
                if p.vessel_pos.y >= fpos.y && p.vessel_pos.y <= fpos.y + fheight {
                    let dx = p.vessel_pos.x - fpos.x;
                    let dz = p.vessel_pos.z - fpos.z;
                    let radial = (dx * dx + dz * dz).sqrt();
                    if radial < frad {
                        fairing_drag_mult = 0.22;
                        break;
                    }
                }
            }

            // Realistic vertical stack aerodynamic shielding:
            // Find the part immediately above this one in the same vertical column (or parent/child stack).
            let part_drag_contrib = if is_landing_leg {
                // Retracted landing legs stow flush (0 extra drag); deployed legs add +0.35 m^2 below.
                0.0
            } else if is_fin {
                def.drag_cd * fairing_drag_mult * cross_section_m2 * sym * 0.65
            } else {
                let r_self = dims.max_radius().max(0.05);
                let area_self = (PI * r_self * r_self).max(cross_section_m2 * 0.5);

                // Search for the closest coaxial part directly above `p` (covering its frontal face)
                let mut r_above = 0.0_f64;
                let mut best_gap = f64::INFINITY;
                let mut has_streamlined_cap_above = false;

                for (j, other) in self.parts.iter().enumerate() {
                    if i == j {
                        continue;
                    }
                    let Some(odef) = catalog.part(&other.part_id) else {
                        continue;
                    };
                    let odims = other.dimensions(odef);
                    if odims.kind == ShapeKind::Fin {
                        continue;
                    }
                    // Radial symmetry groups on the same lateral offset shield each other; centerline shields centerline.
                    let dx = other.vessel_pos.x - p.vessel_pos.x;
                    let dz = other.vessel_pos.z - p.vessel_pos.z;
                    let lat_dist = (dx * dx + dz * dz).sqrt();
                    if lat_dist > 0.35 * r_self.max(odims.max_radius()).max(0.4) {
                        continue;
                    }
                    let other_bot_y = other.vessel_pos.y - 0.5 * odims.height;
                    let gap = other_bot_y - part_top_y;
                    // Part `other` sits above `p` (allow small overlap/node gap tolerance)
                    if other.vessel_pos.y > p.vessel_pos.y + 0.05 && (-0.45..1.25).contains(&gap) {
                        let r_o_bottom = odims.radius_bottom.max(odims.radius_top * 0.8);
                        if gap < best_gap || r_o_bottom > r_above {
                            best_gap = gap;
                            r_above = r_above.max(r_o_bottom);
                            if is_streamlined_nose(odef) {
                                has_streamlined_cap_above = true;
                            }
                        }
                    }
                }

                // Exposed frontal annulus + realistic skin-friction drag along cylinder wall
                let frontal_exposed = (area_self - PI * r_above * r_above).max(0.0);
                // Wetted cylinder/cone wall area * turbulent skin friction coeff (~0.005..0.008)
                let avg_r = 0.5 * (dims.radius_top + dims.radius_bottom);
                let wetted_area = 2.0 * PI * avg_r * dims.height;
                let skin_friction_area = wetted_area * 0.0085;

                // Blunt-top penalty if this part's top face is a flat exposed cylinder with nothing above it!
                let form_mult = if r_above <= 1e-4 {
                    if is_streamlined_nose(def) {
                        // Sleek nosecone / fairing / conical pod cuts frontal pressure drag sharply!
                        0.48
                    } else if dims.kind == ShapeKind::Cylinder {
                        // Blunt flat top exposed to freestream has high stagnation pressure drag (~1.85x)
                        1.85
                    } else {
                        1.0
                    }
                } else if has_streamlined_cap_above {
                    // Directly beneath a nosecone/fairing/conical pod: attached smooth boundary layer
                    0.78
                } else {
                    0.92
                };

                let cd_eff = def.drag_cd * fairing_drag_mult * form_mult;
                (frontal_exposed * cd_eff + skin_friction_area) * sym
            };

            drag_area += part_drag_contrib;
            weighted_cop += centroid * (part_aero_weight * fairing_drag_mult);
            cop_weight += part_aero_weight * fairing_drag_mult;
        }

        // Deployed landing legs protrude into the airstream and add +0.35 m^2 drag area (zero when retracted).
        if self.has_active_landing_legs() {
            drag_area += 0.35;
        }

        let total_mass = total_mass.max(10.0);
        let com_body = weighted_com / total_mass;
        let cop_body = if cop_weight > 1e-6 {
            weighted_cop / cop_weight
        } else {
            com_body
        };
        let parachute_anchor_body = if parachute_drag_area > 1e-6 {
            weighted_chute_anchor / parachute_drag_area
        } else {
            DVec3::new(com_body.x, top_extent.max(com_body.y + 0.5), com_body.z)
        };

        // Second pass: parallel-axis inertia tensor diagonal in body frame
        let mut ixx = 0.0;
        let mut iyy = 0.0;
        let mut izz = 0.0;
        for (p, &m) in self.parts.iter().zip(part_masses.iter()) {
            let Some(def) = catalog.part(&p.part_id) else {
                continue;
            };
            let dims = p.dimensions(def);
            let r = dims.max_radius();
            let h = dims.height;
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

        let (mach_shoulders, mach_shoulder_count, max_radius_m) =
            extract_mach_shoulders(&self.parts, catalog, bottom_extent, top_extent);

        self.mass_props = MassProperties {
            total_mass_kg: total_mass,
            dry_mass_kg: dry_mass,
            propellant_mass_kg: prop_mass,
            com_body,
            cop_body,
            inertia_diag_body: inertia_diag,
            inv_inertia_diag_body: inv_inertia,
            effective_drag_area: drag_area.max(0.08),
            wave_drag_factor: top_wave_drag_factor,
            effective_lift_coeff: lift_coeff,
            parachute_drag_area,
            parachute_anchor_body,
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
            mach_shoulders,
            mach_shoulder_count,
            max_radius_m,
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
        let mut fairings_to_jettison = Vec::new();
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
                    PartModule::Fairing {
                        fairing_radius_m,
                        fairing_height_m,
                        ejection_impulse_ns,
                    } => {
                        if !p.fairing_jettisoned {
                            p.fairing_jettisoned = true;
                            fairings_to_jettison.push((
                                p.clone(),
                                *fairing_radius_m,
                                *fairing_height_m,
                                *ejection_impulse_ns,
                                def.dry_mass_kg,
                            ));
                        }
                    }
                    PartModule::Parachute { .. } => {
                        // Staging arms/deploys the parachute; actual canopy inflation waits for
                        // safe ambient pressure >= min_pressure_pa and subsonic descent in `step_parachutes`.
                        p.parachute_deployed = true;
                        let _ = ambient_pressure_pa;
                    }
                    _ => {}
                }
            }
        }

        // Split detached subtrees below fired decouplers into independent DebrisBody entities
        let mut spawned_debris = Vec::new();
        for (mut fpart, frad, fheight, impulse_ns, base_dry_mass) in fairings_to_jettison {
            // Spawn 2 separating clamshell fairing halves with symmetric lateral ejection impulses.
            let half_mass = (base_dry_mass * 0.35).max(18.0);
            let lateral_dv = (impulse_ns / half_mass).clamp(2.5, 28.0);
            let shell_drag = (0.85 * frad * fheight).max(0.6);
            fpart.engine_active = false;
            fpart.current_throttle = 0.0;
            for (half_idx, side_sign) in [(1u8, 1.0_f64), (2u8, -1.0_f64)] {
                let side_body = DVec3::new(side_sign, 0.15, 0.0).normalize();
                let side_world = self.rot * side_body;
                let half_local_pos =
                    fpart.vessel_pos + DVec3::new(side_sign * frad * 0.55, fheight * 0.45, 0.0);
                let half_world_pos =
                    self.pos + self.rot * (half_local_pos - self.mass_props.com_body);
                let mut half_part = fpart.clone();
                half_part.vessel_pos = DVec3::ZERO;
                *next_debris_id += 1;
                spawned_debris.push(DebrisBody {
                    id: *next_debris_id,
                    name: format!("{} Fairing Half {}", self.name, half_idx),
                    parts: vec![half_part],
                    pos: half_world_pos,
                    vel: self.vel + side_world * lateral_dv,
                    rot: self.rot,
                    ang_vel: self.ang_vel + DVec3::new(0.0, 0.0, -side_sign * 1.15),
                    mass_kg: half_mass,
                    drag_area: shell_drag,
                    age_s: 0.0,
                });
            }
            self.mark_mass_dirty();
        }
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
                if self.parts.is_empty() {
                    self.destroyed = true;
                    self.throttle = 0.0;
                    self.current_thrust_n = 0.0;
                    self.next_stage = None;
                }
                self.mark_mass_dirty();
                self.recompute_mass_properties(catalog);

                // Compute debris mass & centroid
                let mut d_mass = 0.0;
                let mut d_com_local = DVec3::ZERO;
                let mut d_drag = 0.0;
                for dp in &debris_parts {
                    if let Some(def) = catalog.part(&dp.part_id) {
                        let sym = dp.symmetry_count.max(1) as f64;
                        let mut m = dp.group_dry_mass_kg(def);
                        for (rid, &vol) in &dp.resources_m3 {
                            if let Some(res) = catalog.resource(rid) {
                                m += vol * res.density_kg_per_m3;
                            }
                        }
                        d_mass += m;
                        d_com_local += dp.vessel_pos * m;
                        d_drag += def.drag_cd * dp.cross_section_m2(def) * sym * 0.35;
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
                    .map(|d| d.is_engine() || d.is_decoupler() || d.is_parachute() || d.is_fairing())
                    .unwrap_or(false)
            })
            .map(|p| p.stage_index)
            .max();

        self.mark_mass_dirty();
        self.recompute_mass_properties(catalog);
        spawned_debris
    }

    /// Smoothly inflate any staged/deployed parachutes when ambient pressure >= min_pressure_pa
    /// and the craft is subsonic (`mach < 1.2`) and descending (or low-speed atmospheric flight).
    /// Transitions through drogue phase (`0.15`) -> full main canopy (`1.0`) over ~2.5 s.
    /// Returns true if any canopy inflation fraction changed (marking mass/drag props dirty).
    pub fn step_parachutes(
        &mut self,
        catalog: &GameCatalog,
        ambient_pressure_pa: f64,
        mach: f64,
        vertical_speed_m_s: f64,
        dt: f64,
    ) -> bool {
        if self.landed || self.destroyed {
            let mut changed = false;
            for p in &mut self.parts {
                if p.parachute_deploy_frac > 0.0 {
                    p.parachute_deploy_frac = 0.0;
                    changed = true;
                }
            }
            if changed {
                self.mark_mass_dirty();
            }
            return changed;
        }

        let mut changed = false;
        for p in &mut self.parts {
            if !p.parachute_deployed {
                continue;
            }
            let Some(def) = catalog.part(&p.part_id) else {
                continue;
            };
            let min_pressure_pa = def.modules.iter().find_map(|m| match m {
                PartModule::Parachute { min_pressure_pa, .. } => Some(*min_pressure_pa),
                _ => None,
            });
            let Some(min_p) = min_pressure_pa else {
                continue;
            };

            if ambient_pressure_pa >= min_p && mach < 1.2 && vertical_speed_m_s < 5.0 {
                let prev = p.parachute_deploy_frac;
                // Two-stage realistic canopy opening over ~2.5 s:
                // - Fast drogue pop (0.0 -> 0.15 in ~0.35 s, rate ~0.43/s)
                // - Smooth main canopy inflation (0.15 -> 1.0 in ~2.15 s, rate ~0.40/s)
                let rate = if prev < 0.15 { 0.45 } else { 0.40 };
                let next = (prev + rate * dt).min(1.0);
                if (next - prev).abs() > 1e-9 {
                    p.parachute_deploy_frac = next;
                    changed = true;
                }
            }
        }
        if changed {
            self.mark_mass_dirty();
        }
        changed
    }

    /// Maximum canopy deployment fraction `[0..1]` across all parachutes on the vessel.
    pub fn max_parachute_deploy_frac(&self) -> f64 {
        self.parts
            .iter()
            .map(|p| p.parachute_deploy_frac)
            .fold(0.0_f64, f64::max)
    }

    /// Total remaining heat-shield ablator mass (kg) across all parts.
    pub fn total_ablator_kg(&self) -> f64 {
        self.parts.iter().map(|p| p.ablator_kg.max(0.0)).sum()
    }

    /// True if the vessel carries at least one intact landing leg part.
    pub fn has_landing_legs(&self) -> bool {
        self.parts.iter().any(|p| p.part_id.contains("landing_leg"))
    }

    /// True if the vessel carries intact landing legs AND they are currently deployed.
    pub fn has_active_landing_legs(&self) -> bool {
        self.landing_legs_deployed && self.has_landing_legs()
    }

    /// Deploy or retract landing legs, invalidating cached aerodynamic drag properties.
    pub fn set_landing_legs_deployed(&mut self, deployed: bool) {
        if self.landing_legs_deployed != deployed {
            self.landing_legs_deployed = deployed;
            self.mark_mass_dirty();
        }
    }

    /// Compute the current inertial world position of a part by UID (relative to vessel CoM).
    pub fn part_world_pos(&self, uid: u64) -> DVec3 {
        if let Some(p) = self.parts.iter().find(|p| p.uid == uid) {
            self.pos + self.rot * (p.vessel_pos - self.mass_props.com_body)
        } else {
            self.pos
        }
    }

    /// Structurally snap a non-root part under excessive lateral aerodynamic bending load:
    /// detaches any intact child parts hanging beneath it as a tumbling `DebrisBody`,
    /// destroys the snapped joint (and removes the subtree from the vessel), and returns
    /// `(removed_part_names, optional_detached_debris)`.
    pub fn snap_structural_part(
        &mut self,
        uid: u64,
        catalog: &GameCatalog,
        next_debris_id: &mut u64,
    ) -> (Vec<String>, Option<DebrisBody>) {
        // Gather strictly descendant UIDs (children below the snapped joint) for debris spawning
        let mut children_map: HashMap<u64, Vec<u64>> = HashMap::new();
        for p in &self.parts {
            if let Some(pid) = p.parent_uid {
                children_map.entry(pid).or_default().push(p.uid);
            }
        }
        let mut descendant_uids = HashSet::new();
        if let Some(direct_children) = children_map.get(&uid) {
            let mut stack: Vec<u64> = direct_children.clone();
            while let Some(u) = stack.pop() {
                if descendant_uids.insert(u) {
                    if let Some(ch) = children_map.get(&u) {
                        stack.extend(ch.iter().copied());
                    }
                }
            }
        }

        let snapped_name = self
            .parts
            .iter()
            .find(|p| p.uid == uid)
            .and_then(|p| catalog.part(&p.part_id).map(|d| d.name.clone()))
            .unwrap_or_else(|| format!("Part #{uid}"));

        let detached_debris = if !descendant_uids.is_empty() {
            let mut debris_parts = Vec::new();
            let mut d_mass = 0.0;
            let mut d_com_local = DVec3::ZERO;
            let mut d_drag = 0.0;

            for p in &self.parts {
                if descendant_uids.contains(&p.uid) {
                    let mut dp = p.clone();
                    dp.engine_active = false;
                    dp.current_throttle = 0.0;
                    if let Some(def) = catalog.part(&dp.part_id) {
                        let sym = dp.symmetry_count.max(1) as f64;
                        let mut m = dp.group_dry_mass_kg(def);
                        for (rid, &vol) in &dp.resources_m3 {
                            if let Some(res) = catalog.resource(rid) {
                                m += vol * res.density_kg_per_m3;
                            }
                        }
                        d_mass += m;
                        d_com_local += dp.vessel_pos * m;
                        d_drag += def.drag_cd * dp.cross_section_m2(def) * sym * 0.45;
                    }
                    debris_parts.push(dp);
                }
            }

            if !debris_parts.is_empty() {
                let d_mass = d_mass.max(10.0);
                d_com_local /= d_mass;
                let debris_world_pos = self.pos + self.rot * (d_com_local - self.mass_props.com_body);
                let lateral_kick = self.rot * DVec3::new(3.5, -2.0, 1.5);
                *next_debris_id += 1;
                Some(DebrisBody {
                    id: *next_debris_id,
                    name: format!("{} Breakup Debris ({})", self.name, snapped_name),
                    parts: debris_parts,
                    pos: debris_world_pos,
                    vel: self.vel + lateral_kick,
                    rot: self.rot,
                    ang_vel: self.ang_vel + DVec3::new(0.85, 0.25, -0.65),
                    mass_kg: d_mass,
                    drag_area: d_drag.max(0.5),
                    age_s: 0.0,
                })
            } else {
                None
            }
        } else {
            None
        };

        let removed = self.destroy_part(uid, catalog);
        (removed, detached_debris)
    }

    /// Destroy and remove a part by UID (along with any child parts hanging strictly beneath it
    /// if it's not the root, or mark the entire vessel destroyed if it's the root/last command pod).
    /// Recomputes mass/CoM/inertia cleanly and refreshes `next_stage`.
    pub fn destroy_part(&mut self, uid: u64, catalog: &GameCatalog) -> Vec<String> {
        let Some(target) = self.parts.iter().find(|p| p.uid == uid) else {
            return Vec::new();
        };
        let is_root = target.parent_uid.is_none();

        // Collect the destroyed part and any orphaned descendants
        let mut children_map: HashMap<u64, Vec<u64>> = HashMap::new();
        for p in &self.parts {
            if let Some(pid) = p.parent_uid {
                children_map.entry(pid).or_default().push(p.uid);
            }
        }
        let mut to_remove = HashSet::new();
        let mut stack = vec![uid];
        while let Some(u) = stack.pop() {
            if to_remove.insert(u) {
                if let Some(ch) = children_map.get(&u) {
                    stack.extend(ch.iter().copied());
                }
            }
        }

        let mut removed_names = Vec::new();
        self.parts.retain(|p| {
            if to_remove.contains(&p.uid) {
                let name = catalog
                    .part(&p.part_id)
                    .map(|d| d.name.clone())
                    .unwrap_or_else(|| p.part_id.clone());
                removed_names.push(name);
                false
            } else {
                true
            }
        });

        if is_root || self.parts.is_empty() {
            self.destroyed = true;
            self.throttle = 0.0;
            self.current_thrust_n = 0.0;
            self.current_mdot_kg_s = 0.0;
            self.current_isp_s = 0.0;
        }

        // Refresh next_stage to avoid pointing at removed stages
        self.next_stage = self
            .parts
            .iter()
            .filter(|p| {
                catalog
                    .part(&p.part_id)
                    .map(|d| {
                        (d.is_engine() && !p.engine_active)
                            || (d.is_decoupler() && !p.decoupler_fired)
                            || (d.is_parachute() && !p.parachute_deployed)
                            || (d.is_fairing() && !p.fairing_jettisoned)
                    })
                    .unwrap_or(false)
            })
            .map(|p| p.stage_index)
            .max();

        self.mark_mass_dirty();
        self.recompute_mass_properties(catalog);
        removed_names
    }

    /// Evaluate and burn active engines for `dt` seconds.
    /// Includes realistic turbopump spool-up/down lag (liquid ~2.8/s, SRB ~12/s non-throttleable),
    /// exact pressure-interpolated thrust/Isp, stage-aware propellant draw, TVG gimbal, and
    /// real off-center lever-arm torque `r_nozzle_rel_com × F_engine`.
    pub fn step_propulsion(
        &mut self,
        catalog: &GameCatalog,
        pressure_ratio: f64,
        gimbal_cmd_body: DVec3,
        dt: f64,
    ) -> (DVec3, DVec3) {
        if self.destroyed || self.parts.is_empty() {
            self.current_thrust_n = 0.0;
            self.current_mdot_kg_s = 0.0;
            self.current_isp_s = 0.0;
            return (DVec3::ZERO, DVec3::ZERO);
        }

        let p_ratio = pressure_ratio.clamp(0.0, 1.5);
        let cmd_throttle = self.throttle.clamp(0.0, 1.0);
        let com = self.mass_props.com_body;

        let mut total_thrust_body = DVec3::ZERO;
        let mut total_torque_body = DVec3::ZERO;
        let mut total_thrust_mag = 0.0;
        let mut total_mdot = 0.0;
        let mut burned_any = false;

        let n_parts = self.parts.len();
        for idx in 0..n_parts {
            if !self.parts[idx].engine_active {
                continue;
            }
            let (sym_u8, stage_idx, eng_pos, prev_thr, engine_cfg) = {
                let p = &self.parts[idx];
                let Some(def) = catalog.part(&p.part_id) else {
                    continue;
                };
                let Some((thrust_vac, thrust_sl, isp_vac, _isp_sl, gimbal_deg, min_thr, mixture)) =
                    extract_engine_spec(def)
                else {
                    continue;
                };
                (
                    p.symmetry_count.max(1),
                    p.stage_index,
                    p.vessel_pos,
                    p.current_throttle,
                    (
                        thrust_vac,
                        thrust_sl,
                        isp_vac,
                        gimbal_deg,
                        min_thr,
                        is_solid_rocket_booster(def, min_thr),
                        def.dimensions.height,
                        mixture,
                    ),
                )
            };
            let (thrust_vac, thrust_sl, isp_vac, gimbal_deg, min_thr, is_srb, part_height, mixture) =
                engine_cfg;
            let sym = sym_u8 as f64;

            // Compute target throttle & turbopump/grain spool-up/down rate:
            // - Liquid engines spool smoothly at ~2.8/s (0 -> 100% in ~0.36 s).
            // - SRBs ignite almost instantly (~12.0/s) and once lit CANNOT be throttled down!
            let target_thr = if is_srb {
                1.0
            } else if cmd_throttle <= 1e-5 {
                0.0
            } else {
                min_thr + (1.0 - min_thr) * cmd_throttle
            };

            let spool_rate = if is_srb { 12.0 } else { 2.8 };
            let max_delta = (spool_rate * dt).max(0.0);
            let spooled_thr = if is_srb {
                (prev_thr + max_delta).min(1.0)
            } else if target_thr > prev_thr {
                (prev_thr + max_delta).min(target_thr)
            } else {
                (prev_thr - max_delta).max(target_thr)
            };

            // Reserve available EC before consuming propellant. Draw only the fraction actually burnt.
            let electric = self.parts[idx].part_id == "eng_ion_hall";
            let spooled_thr = if electric && dt>0.0 {
                let ec: f64=self.parts.iter().filter_map(|p|p.resources_m3.get("ec")).sum();
                spooled_thr.min(ec.max(0.)/(32.0*sym*dt))
            } else {spooled_thr};
            if spooled_thr <= 1e-6 {
                if electric && target_thr>1e-6 {self.parts[idx].engine_flameout=true;}
                self.parts[idx].current_throttle = 0.0;
                continue;
            }

            // Exact rocket equation mass flow rate holds identically at every throttle level during spool-up:
            // mdot = (F_vac * sym / (Isp_vac * g0)) * spooled_thr
            let mdot_full = (thrust_vac * sym) / (isp_vac * G0);
            let mdot_req = mdot_full * spooled_thr;
            let mass_req = mdot_req * dt;

            // Draw propellant from tanks in same stage (strict stage isolation).
            let burn_frac = self.consume_propellant(catalog, stage_idx, mixture, mass_req);
            if burn_frac <= 1e-6 {
                self.parts[idx].engine_flameout = true;
                self.parts[idx].current_throttle = 0.0;
                continue;
            }

            burned_any = true;
            self.parts[idx].engine_flameout = false;
            let actual_thr = spooled_thr * burn_frac;
            self.parts[idx].current_throttle = actual_thr;
            if electric {
                let mut need=32.*sym*actual_thr*dt;
                for storage in &mut self.parts {
                    if let Some(ec)=storage.resources_m3.get_mut("ec") {
                        let amount=need.min((*ec).max(0.)); *ec-=amount;need-=amount;
                        if need<1e-12 {break;}
                    }
                }
            }

            let f_engine = (thrust_vac - (thrust_vac - thrust_sl) * p_ratio).max(0.0)
                * sym
                * actual_thr;
            let mdot_actual = mdot_req * burn_frac;
            total_thrust_mag += f_engine;
            total_mdot += mdot_actual;

            // TVG gimbal deflection: gimbal_cmd_body.x pitches around +X, .z pitches around +Z
            let max_gimbal_rad = gimbal_deg.to_radians();
            // To create positive torque around +X when nozzle is at -Y:
            // r = (0, -L, 0), F = (fx, fy, fz) -> r × F = (-L*fz, 0, L*fx)
            let gx = (gimbal_cmd_body.z.clamp(-1.0, 1.0)) * max_gimbal_rad;
            let gz = (-gimbal_cmd_body.x.clamp(-1.0, 1.0)) * max_gimbal_rad;
            let [x,y,z] = self.parts[idx].local_rotation_deg.map(|a| (a as f64).to_radians());
            let mount = DQuat::from_euler(glam::EulerRot::YXZ,y,x,z);
            let local_dir = DVec3::new(gx.sin(), (gx.cos() * gz.cos()).max(0.5), gz.sin()).normalize();
            // The gimbal command is shared in vehicle coordinates. Rotate each mount,
            // including the application point, around the symmetry axis.
            for copy in 0..sym_u8 {
                let ring = DQuat::from_rotation_y(std::f64::consts::TAU * copy as f64 / sym);
                let frame = ring * mount * ring.conjugate();
                let force = (frame * local_dir) * (f_engine / sym);
                let lever = ring * eng_pos - frame * DVec3::Y * (0.5 * part_height) - com;
                total_thrust_body += force;
                total_torque_body += lever.cross(force);
            }
        }

        if burned_any {
            let m0 = self.mass_props.total_mass_kg;
            self.recompute_mass_and_inertia_fast(catalog);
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

    /// True if any intact part on the vessel still holds usable monopropellant.
    pub fn has_monoprop(&self) -> bool {
        self.parts.iter().any(|p| {
            p.resources_m3
                .get("monoprop")
                .copied()
                .unwrap_or(0.0)
                > 1e-9
        })
    }

    /// Total remaining monopropellant mass (kg) across all intact parts on the vessel.
    pub fn monoprop_remaining_kg(&self, catalog: &GameCatalog) -> f64 {
        let density = catalog
            .resource("monoprop")
            .map(|r| r.density_kg_per_m3)
            .filter(|&d| d > 0.0)
            .unwrap_or(DEFAULT_MONOPROP_DENSITY_KG_M3);
        let total_vol: f64 = self
            .parts
            .iter()
            .map(|p| p.resources_m3.get("monoprop").copied().unwrap_or(0.0).max(0.0))
            .sum();
        total_vol * density
    }

    /// Bonus attitude control torque (N·m) contributed by the RCS thrusters when armed with monopropellant.
    pub fn rcs_attitude_torque_nm(&self, catalog: &GameCatalog) -> f64 {
        if !self.rcs_enabled || self.destroyed || self.monoprop_remaining_kg(catalog) <= 1e-6 {
            return 0.0;
        }
        let block_count = self.rcs_thruster_block_count(catalog);
        if block_count == 0 {
            return 0.0;
        }
        RCS_ATTITUDE_TORQUE_NM * (block_count as f64).min(4.0)
    }

    /// Count command pods and dedicated RCS thruster/monoprop blocks contributing linear RCS authority.
    fn rcs_thruster_block_count(&self, catalog: &GameCatalog) -> usize {
        let mut count = 0usize;
        for p in &self.parts {
            let sym = p.symmetry_count.max(1) as usize;
            let is_block = if let Some(def) = catalog.part(&p.part_id) {
                def.has_command()
                    || p.part_id.contains("rcs")
                    || p.capacities_m3.get("monoprop").copied().unwrap_or(0.0) > 1e-6
            } else {
                p.part_id.contains("rcs")
                    || p.capacities_m3.get("monoprop").copied().unwrap_or(0.0) > 1e-6
            };
            if is_block {
                count += sym;
            }
        }
        count
    }

    /// Execute one physics step of 6DOF RCS linear translation (`H/N/I/J/K/L`).
    ///
    /// `cmd_body` is the pilot linear translation command in vessel body axes:
    /// - `+Y` = forward (`H`), `-Y` = aft (`N`)
    /// - `+X` = right (`L`), `-X` = left (`J`)
    /// - `+Z` = up (`I`), `-Z` = down (`K`)
    ///
    /// Each component is clamped to `[-1, 1]` and the command norm is capped at `1.0`.
    /// Consumes `monoprop` from any intact part carrying it at `Isp = 240 s` and returns
    /// `(rcs_force_world, rcs_activity_norm)`. Marks mass properties dirty whenever propellant is burned.
    pub fn step_rcs_translation(
        &mut self,
        cmd_body: DVec3,
        dt: f64,
        catalog: &GameCatalog,
    ) -> (DVec3, f64) {
        if !self.rcs_enabled
            || self.landed
            || self.destroyed
            || dt <= 0.0
            || !cmd_body.is_finite()
            || cmd_body.length_squared() <= 1e-4
        {
            return (DVec3::ZERO, 0.0);
        }

        let clamped_cmd = cmd_body.clamp(DVec3::splat(-1.0), DVec3::splat(1.0));
        let cmd_len = clamped_cmd.length();
        if cmd_len <= 1e-2 {
            return (DVec3::ZERO, 0.0);
        }
        let throttle_cmd = if cmd_len > 1.0 {
            clamped_cmd / cmd_len
        } else {
            clamped_cmd
        };
        let cmd_norm = throttle_cmd.length();

        let density = catalog
            .resource("monoprop")
            .map(|r| r.density_kg_per_m3)
            .filter(|&d| d > 0.0)
            .unwrap_or(DEFAULT_MONOPROP_DENSITY_KG_M3);

        let avail_vol: f64 = self
            .parts
            .iter()
            .map(|p| p.resources_m3.get("monoprop").copied().unwrap_or(0.0).max(0.0))
            .sum();
        if avail_vol <= 1e-12 {
            return (DVec3::ZERO, 0.0);
        }

        // Scale thrust smoothly with command pod / RCS thruster blocks and vessel mass so
        // orbital rendezvous/docking accelerations remain crisp & controllable in ~0.15..1.5 m/s^2.
        let blocks = self.rcs_thruster_block_count(catalog).max(1) as f64;
        let mass = self.mass_props.total_mass_kg.max(10.0);
        let raw_max_thrust = RCS_BASE_THRUST_N * blocks;
        let min_ctrl_thrust = 0.15 * mass;
        let max_ctrl_thrust = 1.5 * mass;
        let effective_max_thrust = raw_max_thrust.clamp(min_ctrl_thrust, max_ctrl_thrust);

        let thrust_req_n = effective_max_thrust * cmd_norm;
        let mdot_req = thrust_req_n / (RCS_ISP_S * G0);
        let req_vol = (mdot_req * dt) / density;
        if req_vol <= 1e-15 {
            return (DVec3::ZERO, 0.0);
        }

        let burn_frac = (avail_vol / req_vol).clamp(0.0, 1.0);
        if burn_frac <= 1e-9 {
            return (DVec3::ZERO, 0.0);
        }

        let mut to_draw = req_vol * burn_frac;
        for p in &mut self.parts {
            if to_draw <= 1e-15 {
                break;
            }
            if let Some(stored) = p.resources_m3.get_mut("monoprop") {
                if *stored > 0.0 {
                    let take = stored.min(to_draw);
                    *stored = (*stored - take).max(0.0);
                    to_draw -= take;
                }
            }
        }

        self.mark_mass_dirty();

        let force_body = throttle_cmd * (effective_max_thrust * burn_frac);
        let force_world = self.rot * force_body;
        let activity_norm = (cmd_norm * burn_frac).clamp(0.0, 1.0);
        (force_world, activity_norm)
    }

    /// Compute the 3x3 world-frame inertia matrix (useful for diagnostics/tests).
    pub fn inertia_matrix_body(&self) -> DMat3 {
        DMat3::from_diagonal(self.mass_props.inertia_diag_body)
    }
}

/// Move a child's stored `local_offset` so it stays flush with its parent when either side of the
/// joint changes scale. `parent` / `child` are `(definition, old scale, new scale)`.
///
/// Works by deltas, so manual nudges away from the canonical node are preserved. Stack joints slide
/// along the parent's axis; radial joints follow the wall outward and keep their relative height.
pub fn rescale_attach_offset(
    offset: [f64; 3],
    mode: AttachMode,
    parent_rotation_deg: [f32; 3],
    parent: (&PartDef, PartScale, PartScale),
    child: (&PartDef, PartScale, PartScale),
) -> [f64; 3] {
    let (parent_def, p0, p1) = parent;
    let (child_def, c0, c1) = child;
    if p0 == p1 && c0 == c1 {
        return offset;
    }
    let off = DVec3::from_array(offset);
    let [pitch, roll, yaw] = parent_rotation_deg.map(|d| (d as f64).to_radians());
    let parent_axis = DQuat::from_euler(EulerRot::YXZ, roll, pitch, yaw) * DVec3::Y;

    let moved = match mode {
        AttachMode::Root => return offset,
        AttachMode::Top | AttachMode::Bottom => {
            let (parent_node, child_node, side) = if mode == AttachMode::Top {
                (AttachNodeKind::Top, AttachNodeKind::Bottom, 1.0)
            } else {
                (AttachNodeKind::Bottom, AttachNodeKind::Top, -1.0)
            };
            // Parts snapped onto a tilted parent still stack along vessel +Y, while subassemblies
            // rotated as a whole stack along the parent's own axis: follow whichever matches.
            let along = side * off.length();
            let axis = if off.distance(parent_axis * along) + 1e-6 < off.distance(DVec3::Y * along) {
                parent_axis
            } else {
                DVec3::Y
            };
            off + axis
                * (parent_def.stack_node_y(parent_node) * (p1.height - p0.height)
                    - child_def.stack_node_y(child_node) * (c1.height - c0.height))
        }
        AttachMode::Radial => {
            let axial = off.dot(parent_axis);
            let lateral = off - parent_axis * axial;
            let wall_r = parent_def.dimensions.outer_radius_at(axial / p0.height);
            let outward = wall_r * (p1.radius - p0.radius)
                + child_def.radial_mount_radius() * (c1.radius - c0.radius);
            parent_axis * (axial * p1.height / p0.height)
                + lateral
                + lateral.normalize_or(parent_axis.any_orthonormal_vector()) * outward
        }
    };
    moved.to_array()
}

/// Resize a procedural tank inside a blueprint, re-seating it on its parent and every direct child
/// on its new end caps / wall so the stack stays gap-free (deeper descendants follow their parents).
///
/// Returns `false` and leaves the blueprint untouched if `uid` is missing, is not a tank, the scale
/// is non-finite, or nothing would change.
pub fn set_tank_scale(
    blueprint: &mut VesselBlueprint,
    uid: u64,
    radius_scale: f64,
    height_scale: f64,
    catalog: &GameCatalog,
) -> bool {
    if !radius_scale.is_finite() || !height_scale.is_finite() {
        return false;
    }
    let Some(idx) = blueprint.parts.iter().position(|p| p.uid == uid) else {
        return false;
    };
    let tank = blueprint.parts[idx].clone();
    let Some(tank_def) = catalog
        .part(&tank.part_id)
        .filter(|d| d.category == PartCategory::Tank)
    else {
        return false;
    };
    let old = tank.scale_for(tank_def);
    let new = PartScale::clamped(radius_scale, height_scale);
    if (new.radius - old.radius).abs() < 1e-6 && (new.height - old.height).abs() < 1e-6 {
        return false;
    }

    let parent = tank
        .parent_uid
        .and_then(|pid| blueprint.parts.iter().find(|p| p.uid == pid))
        .and_then(|p| Some((p.local_rotation_deg, catalog.part(&p.part_id)?, p)));
    if let Some((parent_rot, parent_def, parent_inst)) = parent {
        let ps = parent_inst.scale_for(parent_def);
        blueprint.parts[idx].local_offset = rescale_attach_offset(
            tank.local_offset,
            tank.attach_mode,
            parent_rot,
            (parent_def, ps, ps),
            (tank_def, old, new),
        );
    }
    for child in blueprint.parts.iter_mut().filter(|p| p.parent_uid == Some(uid)) {
        if let Some(child_def) = catalog.part(&child.part_id) {
            let cs = child.scale_for(child_def);
            child.local_offset = rescale_attach_offset(
                child.local_offset,
                child.attach_mode,
                tank.local_rotation_deg,
                (tank_def, old, new),
                (child_def, cs, cs),
            );
        }
    }
    blueprint.parts[idx].radius_scale = new.radius;
    blueprint.parts[idx].height_scale = new.height;
    true
}

/// Resolve cumulative vessel-local coordinates for every part in a blueprint tree.
///
/// `local_offset` is stored for the already scaled geometry (see `set_tank_scale`), so summing the
/// offset chain is exact for procedural tanks too.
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

/// Build the axial outer radius envelope `R(y)` from attached parts (nose `+Y` -> tail `-Y`)
/// and detect up to 4 real aerodynamic cross-section expansion shoulders (nosecone base, capsule
/// shoulder, fairing/stage radius jump, radial booster nose, or fin root), sorted by
/// `step_strength` descending. Always emits at least 1 shoulder for any non-empty craft so every
/// flyable vessel has physically sized Mach condensation anchors.
fn extract_mach_shoulders(
    parts: &[RuntimePart],
    catalog: &GameCatalog,
    bottom_extent: f64,
    top_extent: f64,
) -> ([MachShoulder; 4], u8, f64) {
    let mut shoulders = [MachShoulder::default(); 4];
    if parts.is_empty() || !bottom_extent.is_finite() || !top_extent.is_finite() {
        return (shoulders, 0, 0.625);
    }

    const BINS: usize = 64;
    let span = (top_extent - bottom_extent).max(0.1);
    let dy = span / BINS as f64;
    let mut envelope = [0.0_f64; BINS];
    let mut max_radius_m = 0.0_f64;
    let mut widest_y = 0.5 * (top_extent + bottom_extent);
    let mut widest_r = 0.0_f64;

    // 1. Rasterize each part's axial radius profile R(y) into the 64-bin envelope
    //    (bin 0 = top/nose, bin BINS-1 = bottom/tail, marching nose -> tail).
    for p in parts {
        let Some(def) = catalog.part(&p.part_id) else {
            continue;
        };
        if p.part_id.contains("landing_leg") {
            continue;
        }
        let dims = p.dimensions(def);
        let h = dims.height.max(0.05);
        let y_top = p.vessel_pos.y + 0.5 * h;
        let y_bot = p.vessel_pos.y - 0.5 * h;
        let lat_offset = (p.vessel_pos.x * p.vessel_pos.x + p.vessel_pos.z * p.vessel_pos.z).sqrt();
        let is_fin = dims.kind == ShapeKind::Fin;

        // Effective radial reach from the vessel centerline:
        // - Centerline/radial bodies: lateral offset + local cone/frustum radius R(t).
        // - Fins: root offset + span contribution (scaled conservatively for 3D condensation collar).
        let r_top_outer = if is_fin {
            lat_offset + dims.radius_top * 0.45
        } else {
            lat_offset + dims.radius_top
        };
        let r_bot_outer = if is_fin {
            lat_offset + dims.radius_bottom * 0.65
        } else {
            lat_offset + dims.radius_bottom
        };
        let part_max_r = r_top_outer.max(r_bot_outer);
        if part_max_r > max_radius_m {
            max_radius_m = part_max_r;
        }
        if part_max_r > widest_r {
            widest_r = part_max_r;
            widest_y = if r_bot_outer >= r_top_outer {
                y_bot + 0.15 * h
            } else {
                y_top - 0.15 * h
            };
        }

        let b_start = (((top_extent - y_top) / dy).floor() as isize).clamp(0, (BINS - 1) as isize)
            as usize;
        let b_end = (((top_extent - y_bot) / dy).ceil() as isize).clamp(0, (BINS - 1) as isize)
            as usize;
        for b in b_start..=b_end {
            let y_bin = top_extent - (b as f64 + 0.5) * dy;
            let t = ((y_top - y_bin) / h).clamp(0.0, 1.0);
            let r_local = r_top_outer + (r_bot_outer - r_top_outer) * t;
            if r_local > envelope[b] {
                envelope[b] = r_local;
            }
        }
    }

    let max_radius_m = max_radius_m.max(0.25);

    // 2. Collect candidate expansion shoulders from both:
    //    (a) Discrete part transitions (tapered cone/frustum bases, stage radius jumps, radial booster
    //        noses, and fin roots)
    //    (b) Continuous R(y) envelope upward jumps marching nose -> tail
    let mut candidates: Vec<MachShoulder> = Vec::with_capacity(16);

    for p in parts {
        let Some(def) = catalog.part(&p.part_id) else {
            continue;
        };
        if p.part_id.contains("landing_leg") {
            continue;
        }
        let dims = p.dimensions(def);
        let h = dims.height.max(0.05);
        let y_top = p.vessel_pos.y + 0.5 * h;
        let y_bot = p.vessel_pos.y - 0.5 * h;
        let lat_offset = (p.vessel_pos.x * p.vessel_pos.x + p.vessel_pos.z * p.vessel_pos.z).sqrt();
        let is_fin = dims.kind == ShapeKind::Fin;

        if is_fin {
            // Swept fin leading-edge / root expansion shoulder
            let fin_r = lat_offset + dims.radius_bottom * 0.60;
            let dr = (dims.radius_bottom - dims.radius_top).max(0.15);
            let sym_boost = (p.symmetry_count.max(1) as f64 / 4.0).clamp(0.5, 1.25);
            let strength = ((dr / max_radius_m) * 0.85 * sym_boost).clamp(0.08, 1.0);
            candidates.push(MachShoulder {
                y_body_m: (p.vessel_pos.y - 0.15 * h) as f32,
                radius_m: fin_r as f32,
                step_strength: strength as f32,
            });
            continue;
        }

        // Tapered nosecone / capsule / interstage frustum expanding downward (r_bottom > r_top)
        if dims.radius_bottom > dims.radius_top + 0.06 {
            let dr = dims.radius_bottom - dims.radius_top;
            let r_outer = lat_offset + dims.radius_bottom;
            let slope = (dr / h).clamp(0.12, 2.5);
            let strength =
                ((dr / max_radius_m) * (0.65 + 0.55 * slope.min(1.5))).clamp(0.12, 1.2);
            candidates.push(MachShoulder {
                y_body_m: (y_bot + 0.12 * h) as f32,
                radius_m: r_outer as f32,
                step_strength: strength as f32,
            });
        }

        // Radial side-mounted booster/tank nose protruding outside the core at its top station
        if lat_offset > 0.25 {
            let b_above = (((top_extent - (y_top + 0.15)) / dy).floor() as isize)
                .clamp(0, (BINS - 1) as isize) as usize;
            let r_outer = lat_offset + dims.max_radius();
            let r_prev = envelope[b_above];
            if r_outer > r_prev + 0.08 {
                let dr = r_outer - r_prev;
                let strength = ((dr / max_radius_m) * 1.1).clamp(0.15, 1.2);
                candidates.push(MachShoulder {
                    y_body_m: (y_top - 0.10 * h) as f32,
                    radius_m: r_outer as f32,
                    step_strength: strength as f32,
                });
            }
        }
    }

    // Scan envelope R(y) nose -> tail for step jumps between stacked stages (e.g. 1.25m -> 1.8m/2.5m tank)
    let mut running_prev_r = envelope[0];
    for b in 1..BINS {
        let r_now = envelope[b];
        let dr = r_now - running_prev_r;
        if dr > 0.05 * max_radius_m && dr > 0.04 {
            let y_here = top_extent - (b as f64 + 0.5) * dy;
            let local_step = (r_now - envelope[b - 1]).max(0.0);
            let sharpness = if local_step > 0.03 { 1.15 } else { 0.75 };
            let strength = ((dr / max_radius_m) * sharpness).clamp(0.10, 1.2);
            candidates.push(MachShoulder {
                y_body_m: y_here as f32,
                radius_m: r_now as f32,
                step_strength: strength as f32,
            });
        }
        // Track a lightly damped upstream envelope so gradual tapers still accumulate a shoulder
        running_prev_r = running_prev_r.max(r_now);
    }

    // 3. Sort strongest first, then deduplicate shoulders closer than min_sep_m along Y
    candidates.sort_by(|a, b| {
        b.step_strength
            .partial_cmp(&a.step_strength)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| {
                b.radius_m
                    .partial_cmp(&a.radius_m)
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
    });

    let min_sep_m = (span * 0.09).clamp(0.45, 2.2) as f32;
    let mut count = 0usize;
    for cand in candidates {
        if count >= 4 {
            break;
        }
        if !cand.y_body_m.is_finite() || !cand.radius_m.is_finite() || cand.radius_m <= 0.05 {
            continue;
        }
        let too_close = shoulders[..count]
            .iter()
            .any(|s| (s.y_body_m - cand.y_body_m).abs() < min_sep_m);
        if too_close {
            continue;
        }
        shoulders[count] = cand;
        count += 1;
    }

    // Guarantee at least 1 shoulder at the craft's widest station (even for a single cylinder/pod).
    if count == 0 {
        shoulders[0] = MachShoulder {
            y_body_m: widest_y as f32,
            radius_m: max_radius_m as f32,
            step_strength: 0.65,
        };
        count = 1;
    }

    (shoulders, count as u8, max_radius_m)
}

/// True if a part has a streamlined aerodynamic nose profile (cone/frustum aero fairing or conical pod).
#[inline]
fn is_streamlined_nose(def: &PartDef) -> bool {
    let tapered = matches!(def.dimensions.kind, ShapeKind::Cone | ShapeKind::Frustum)
        && def.dimensions.radius_top < def.dimensions.radius_bottom * 0.85;
    (def.category == PartCategory::Aero && tapered)
        || (def.category == PartCategory::Pod && tapered)
        || (def.is_parachute() && tapered)
}

/// Classify transonic wave-drag form factor from the leading top-most part geometry.
#[inline]
fn classify_nose_wave_drag_factor(def: &PartDef) -> f64 {
    let r_bot = def.dimensions.radius_bottom.max(0.05);
    let taper_ratio = (def.dimensions.radius_top / r_bot).clamp(0.0, 1.5);
    match (def.category, def.dimensions.kind) {
        (PartCategory::Aero, ShapeKind::Cone) => 0.62,
        (PartCategory::Aero, ShapeKind::Frustum) => 0.72 + 0.25 * taper_ratio.min(1.0),
        (PartCategory::Pod, ShapeKind::Cone) => 0.68,
        (PartCategory::Pod, ShapeKind::Frustum) => 0.82 + 0.15 * taper_ratio.min(1.0),
        (_, ShapeKind::Cone) => 0.72,
        (_, ShapeKind::Frustum) if taper_ratio < 0.8 => 0.88,
        (_, ShapeKind::Cylinder) => 1.50,
        _ => 1.0,
    }
}

/// Identify solid rocket boosters (integral grain / non-throttleable once ignited).
#[inline]
fn is_solid_rocket_booster(def: &PartDef, min_throttle: f64) -> bool {
    let has_integral_tank = def
        .modules
        .iter()
        .any(|m| matches!(m, PartModule::Tank { .. }));
    def.id.contains("srb") || (has_integral_tank && min_throttle >= 0.25)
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

    fn rcs_test_vessel(catalog: &GameCatalog) -> Vessel {
        let bp = VesselBlueprint {
            name: "RCS Test Craft".into(),
            description: String::new(),
            target_body_id: "terran".into(),
            parts: vec![
                PartInstance {
                    uid: 1,
                    part_id: "pod_mk1".into(),
                    parent_uid: None,
                    attach_mode: AttachMode::Root,
                    local_offset: [0.0, 0.0, 0.0],
                    local_rotation_deg: [0.0, 0.0, 0.0],
                    symmetry_count: 1,
                    stage_index: 0,
                    fuel_fill_ratio: 1.0,
                    radius_scale: 1.0,
                    height_scale: 1.0,
                },
                PartInstance {
                    uid: 2,
                    part_id: "tank_monoprop_ion".into(),
                    parent_uid: Some(1),
                    attach_mode: AttachMode::Bottom,
                    local_offset: [0.0, -1.2, 0.0],
                    local_rotation_deg: [0.0, 0.0, 0.0],
                    symmetry_count: 1,
                    stage_index: 0,
                    fuel_fill_ratio: 1.0,
                    radius_scale: 1.0,
                    height_scale: 1.0,
                },
            ],
        };
        let mut vessel = Vessel::from_blueprint(&bp, catalog).expect("build test vessel");
        vessel.landed = false;
        vessel.rot = DQuat::from_rotation_y(std::f64::consts::FRAC_PI_2);
        vessel
    }

    #[test]
    fn rcs_translation_respects_disabled_and_landed() {
        let catalog = test_catalog();
        let mut vessel = rcs_test_vessel(&catalog);
        let mono_before = vessel.monoprop_remaining_kg(&catalog);
        assert!(vessel.has_monoprop());
        assert!(mono_before > 700.0);
        assert!(!vessel.rcs_enabled);
        assert_eq!(vessel.rcs_attitude_torque_nm(&catalog), 0.0);

        // Disabled -> zero thrust, zero consumption
        let (f_off, act_off) = vessel.step_rcs_translation(DVec3::Y, 1.0, &catalog);
        assert_eq!(f_off, DVec3::ZERO);
        assert_eq!(act_off, 0.0);
        assert!((vessel.monoprop_remaining_kg(&catalog) - mono_before).abs() < 1e-12);

        // Enabled while landed -> zero thrust
        vessel.rcs_enabled = true;
        vessel.landed = true;
        let (f_landed, act_landed) = vessel.step_rcs_translation(DVec3::Y, 1.0, &catalog);
        assert_eq!(f_landed, DVec3::ZERO);
        assert_eq!(act_landed, 0.0);
        assert!((vessel.monoprop_remaining_kg(&catalog) - mono_before).abs() < 1e-12);
    }

    #[test]
    fn rcs_translation_exact_thrust_isp_and_exhaustion() {
        let catalog = test_catalog();
        let mut vessel = rcs_test_vessel(&catalog);
        vessel.rcs_enabled = true;
        assert!(vessel.rcs_attitude_torque_nm(&catalog) >= RCS_ATTITUDE_TORQUE_NM);

        let mass = vessel.mass_props.total_mass_kg;
        // 2 blocks (pod_mk1 + tank_monoprop_ion) -> raw 2400 N, clamped to [0.15*m, 1.5*m]
        let expected_thrust = (RCS_BASE_THRUST_N * 2.0).clamp(0.15 * mass, 1.5 * mass);
        let dt = 2.0;
        let mono_before = vessel.monoprop_remaining_kg(&catalog);

        let (f_world, act) = vessel.step_rcs_translation(DVec3::Y, dt, &catalog);
        assert!((act - 1.0).abs() < 1e-9);
        assert!((f_world.length() - expected_thrust).abs() < 1e-6);

        // Direction matches vessel.rot * +Y
        let expected_dir = vessel.rot * DVec3::Y;
        assert!((f_world.normalize() - expected_dir).length() < 1e-9);

        // Mass flow matches exact rocket equation: mdot = F / (Isp * g0)
        let mono_after = vessel.monoprop_remaining_kg(&catalog);
        let burned_kg = mono_before - mono_after;
        let expected_burned_kg = (expected_thrust / (RCS_ISP_S * G0)) * dt;
        assert!(
            (burned_kg - expected_burned_kg).abs() < 1e-6,
            "burned={burned_kg}, expected={expected_burned_kg}"
        );
        assert!(vessel.mass_dirty, "RCS burn must mark mass_dirty");

        // Drain tank completely and verify clean stop
        for p in &mut vessel.parts {
            if let Some(v) = p.resources_m3.get_mut("monoprop") {
                *v = 0.0;
            }
        }
        assert!(!vessel.has_monoprop());
        assert_eq!(vessel.rcs_attitude_torque_nm(&catalog), 0.0);
        let (f_empty, act_empty) = vessel.step_rcs_translation(DVec3::X, 1.0, &catalog);
        assert_eq!(f_empty, DVec3::ZERO);
        assert_eq!(act_empty, 0.0);
    }

    #[test]
    fn vessel_toml_serde_roundtrip() {
        let catalog = test_catalog();
        let mut vessel = rcs_test_vessel(&catalog);
        vessel.rcs_enabled = true;
        vessel.pos = DVec3::new(6_500_000.0, 12_345.0, -98_765.0);
        vessel.vel = DVec3::new(100.0, -50.0, -7_700.0);
        vessel.ang_vel = DVec3::new(0.01, -0.02, 0.03);
        vessel.throttle = 0.42;
        vessel.total_dv_expended_m_s = 1234.5;

        let encoded = toml::to_string_pretty(&vessel).expect("serialize Vessel to TOML");
        let mut decoded: Vessel = toml::from_str(&encoded).expect("deserialize Vessel from TOML");
        decoded.recompute_mass_properties(&catalog);

        assert_eq!(decoded.name, vessel.name);
        assert_eq!(decoded.parts.len(), vessel.parts.len());
        assert!(decoded.rcs_enabled);
        assert!((decoded.pos - vessel.pos).length() < 1e-6);
        assert!((decoded.vel - vessel.vel).length() < 1e-6);
        assert!((decoded.ang_vel - vessel.ang_vel).length() < 1e-9);
        assert!((decoded.throttle - vessel.throttle).abs() < 1e-9);
        assert!(
            (decoded.monoprop_remaining_kg(&catalog) - vessel.monoprop_remaining_kg(&catalog))
                .abs()
                < 1e-6
        );
    }

    #[test]
    fn mach_shoulders_extract_real_geometry_from_blueprint() {
        let catalog = test_catalog();

        // 1. Multi-stage rocket (`orbital_starter`): nose parachute cone -> Mk1 pod shoulder ->
        //    1.25m-to-1.8m decoupler/booster jump -> delta fin roots.
        let starter_bp = catalog
            .vessels
            .get("orbital_starter")
            .expect("orbital_starter blueprint");
        let starter = Vessel::from_blueprint(starter_bp, &catalog).expect("build orbital_starter");
        let mp = starter.mass_props;
        assert!(
            mp.mach_shoulder_count >= 2 && mp.mach_shoulder_count <= 4,
            "multi-stage orbital_starter should detect 2..=4 shoulders, got {}",
            mp.mach_shoulder_count
        );
        assert!(
            mp.max_radius_m >= 0.90,
            "orbital_starter max_radius_m should reflect wide booster/fins (>=0.90m), got {}",
            mp.max_radius_m
        );
        let active = &mp.mach_shoulders[..mp.mach_shoulder_count as usize];
        for w in active.windows(2) {
            assert!(
                w[0].step_strength >= w[1].step_strength - 1e-6,
                "mach_shoulders must be sorted by step_strength descending: {:?}",
                active
            );
        }
        for s in active {
            assert!(
                (s.y_body_m as f64) >= mp.bottom_extent_m - 0.1
                    && (s.y_body_m as f64) <= mp.top_extent_m + 0.1,
                "shoulder y={} outside vessel bounds [{}..{}]",
                s.y_body_m,
                mp.bottom_extent_m,
                mp.top_extent_m
            );
            assert!(s.radius_m > 0.25 && s.step_strength > 0.05);
        }

        // 2. Minimal single-part cylinder (`probe_octo`): still emits at least 1 shoulder at widest station
        let single_bp = VesselBlueprint {
            name: "Single Probe".into(),
            description: String::new(),
            target_body_id: "terran".into(),
            parts: vec![PartInstance {
                uid: 1,
                part_id: "probe_octo".into(),
                parent_uid: None,
                attach_mode: AttachMode::Root,
                local_offset: [0.0, 0.0, 0.0],
                local_rotation_deg: [0.0, 0.0, 0.0],
                symmetry_count: 1,
                stage_index: 0,
                fuel_fill_ratio: 1.0,
                radius_scale: 1.0,
                height_scale: 1.0,
            }],
        };
        let probe = Vessel::from_blueprint(&single_bp, &catalog).expect("build single probe");
        assert!(
            probe.mass_props.mach_shoulder_count >= 1,
            "even a single cylindrical probe must have >=1 Mach shoulder"
        );
        assert!(
            (probe.mass_props.max_radius_m - 0.50).abs() < 0.05,
            "probe_octo max_radius_m should be ~0.50 m, got {}",
            probe.mass_props.max_radius_m
        );
        assert!(
            (probe.mass_props.mach_shoulders[0].radius_m - 0.50).abs() < 0.08,
            "fallback shoulder radius should match widest station (~0.50 m), got {}",
            probe.mass_props.mach_shoulders[0].radius_m
        );
    }

    #[test]
    fn part_local_rotation_and_fairing_shielding_and_jettison() {
        let catalog = test_catalog();
        let bp = VesselBlueprint {
            name: "Fairing Payload Rocket".into(),
            description: String::new(),
            target_body_id: "terran".into(),
            parts: vec![
                PartInstance {
                    uid: 1,
                    part_id: "fairing_125".into(),
                    parent_uid: None,
                    attach_mode: AttachMode::Root,
                    local_offset: [0.0, 0.0, 0.0],
                    local_rotation_deg: [0.0, 45.0, 0.0],
                    symmetry_count: 1,
                    stage_index: 1,
                    fuel_fill_ratio: 1.0,
                    radius_scale: 1.0,
                    height_scale: 1.0,
                },
                PartInstance {
                    uid: 2,
                    part_id: "probe_octo".into(),
                    parent_uid: Some(1),
                    attach_mode: AttachMode::Top,
                    local_offset: [0.0, 0.65, 0.0],
                    local_rotation_deg: [15.0, 90.0, 0.0],
                    symmetry_count: 1,
                    stage_index: 0,
                    fuel_fill_ratio: 1.0,
                    radius_scale: 1.0,
                    height_scale: 1.0,
                },
                PartInstance {
                    uid: 3,
                    part_id: "sci_thermometer".into(),
                    parent_uid: Some(2),
                    attach_mode: AttachMode::Radial,
                    local_offset: [0.52, 0.0, 0.0],
                    local_rotation_deg: [0.0, 180.0, 0.0],
                    symmetry_count: 1,
                    stage_index: 0,
                    fuel_fill_ratio: 1.0,
                    radius_scale: 1.0,
                    height_scale: 1.0,
                },
            ],
        };

        let mut vessel = Vessel::from_blueprint(&bp, &catalog).expect("build fairing vessel");
        assert_eq!(vessel.parts[0].local_rotation_deg, [0.0, 45.0, 0.0]);
        assert_eq!(vessel.parts[1].local_rotation_deg, [15.0, 90.0, 0.0]);
        assert!(!vessel.parts[0].fairing_jettisoned);
        assert_eq!(vessel.next_stage, Some(1));

        let shielded_drag = vessel.mass_props.effective_drag_area;

        let mut next_debris_id = 0;
        let debris = vessel.activate_next_stage(&catalog, 0.0, &mut next_debris_id);
        assert!(vessel.parts[0].fairing_jettisoned);
        assert_eq!(debris.len(), 2, "fairing staging must spawn 2 clamshell halves");
        // Verify opposite lateral ejection velocities
        let dv0 = debris[0].vel - vessel.vel;
        let dv1 = debris[1].vel - vessel.vel;
        assert!(dv0.length() > 2.0 && dv1.length() > 2.0);
        assert!(
            dv0.x * dv1.x < 0.0,
            "fairing halves must separate laterally in opposite directions"
        );

        let exposed_drag = vessel.mass_props.effective_drag_area;
        assert!(
            exposed_drag > shielded_drag * 1.15,
            "intact fairing must reduce payload drag: shielded={shielded_drag}, exposed={exposed_drag}"
        );
    }

    #[test]
    fn landed_on_rails_warp_warp_to_sun_dir_and_eva_jetpack() {
        let catalog = test_catalog();
        let starter_bp = catalog
            .vessels
            .get("orbital_starter")
            .expect("orbital_starter blueprint");
        let mut world = crate::SimWorld::new_on_launchpad(catalog.clone(), starter_bp)
            .expect("launch world");

        // 1. Landed on-rails warp is allowed when throttle == 0, blocked when throttle > 0
        assert!(world.vessel.landed);
        assert!(world.can_on_rails_warp());
        assert_eq!(world.on_rails_block_reason(), None);

        let pos0 = world.vessel.pos;
        let rot0 = world.vessel.rot;
        let r0 = pos0.length();
        world.start_warp_to(1800.0).expect("warp on launchpad");
        for _ in 0..400 {
            world.step_frame(0.05);
            if world.warp_target_met_s.is_none() {
                break;
            }
        }
        assert_eq!(world.warp_target_met_s, None);
        assert_eq!(world.warp_index, 0);
        assert!(
            (world.mission_time_s - 1800.0).abs() <= 0.6,
            "smart warp-to must stop at target MET without overshoot, got {}",
            world.mission_time_s
        );
        assert!(
            (world.vessel.pos.length() - r0).abs() < 1e-4,
            "landed on-rails rotation must preserve exact surface radius"
        );
        let expected_q = DQuat::from_rotation_y(world.body().angular_velocity_rad_s() * world.mission_time_s);
        assert!(
            (world.vessel.pos - expected_q * pos0).length() < 1e-3,
            "landed position must match exact planetary rotation"
        );
        assert!(
            world.vessel.rot.dot((expected_q * rot0).normalize()).abs() > 0.999999,
            "landed attitude must rotate cleanly with planet"
        );

        // Throttle blocks on-rails warp with Russian message
        world.vessel.throttle = 0.5;
        assert!(!world.can_on_rails_warp());
        assert_eq!(
            world.on_rails_block_reason(),
            Some("Работает двигатель (X — сброс тяги)")
        );
        world.vessel.throttle = 0.0;

        // 2. True heliocentric Sol direction (non-zero, normalized, matches -helio_pos + obliquity)
        let sun_dir = world.sun_direction_world();
        assert!((sun_dir.length() - 1.0).abs() < 1e-9);
        assert!(sun_dir.y > 0.15 && sun_dir.y < 0.25);

        // 3. EVA Astronaut Jetpack spawn & switch
        let ship_id = world.universe.active_vessel_id;
        let ship_pos = world.vessel.pos;
        let eva_id = world.spawn_eva_astronaut().expect("spawn EVA");
        assert_ne!(eva_id, ship_id);
        assert_eq!(world.universe.active_vessel_id, eva_id);
        assert!(world.vessel.rcs_enabled);
        assert!(
            (world.vessel.mass_props.total_mass_kg - 115.0).abs() < 1.5,
            "EVA suit total mass should be ~115 kg, got {}",
            world.vessel.mass_props.total_mass_kg
        );
        assert!((world.vessel.pos - ship_pos).length() > 3.0);
        assert!((world.vessel.pos - ship_pos).length() < 4.0);
        assert!(world.vessel.monoprop_remaining_kg(&catalog) > 15.0);
        assert_eq!(
            world.universe.target_vessel_id,
            Some(ship_id),
            "EVA astronaut must immediately target parent ship for rendezvous/docking"
        );
        assert!(
            world.power_state.ec_capacity > 0.0
                && (world.power_state.ec_stored - world.power_state.ec_capacity).abs() < 1e-6,
            "EVA suit must start with 100% EC immediately upon spawn"
        );

        // Switch back to main spacecraft cleanly
        world.switch_to_vessel(ship_id).expect("switch back to ship");
        assert_eq!(world.universe.active_vessel_id, ship_id);

        // 4. Warp-to-Apoapsis & Warp-to-Maneuver-Node in eccentric orbit
        let body = world.body().clone();
        let r_pe = body.radius_m + 100_000.0;
        let r_ap = body.radius_m + 300_000.0;
        let a = 0.5 * (r_pe + r_ap);
        let v_pe = (body.mu_m3_s2 * (2.0 / r_pe - 1.0 / a)).sqrt();
        world.vessel.landed = false;
        world.vessel.pos = DVec3::new(r_pe, 0.0, 0.0);
        world.vessel.vel = DVec3::new(0.0, 0.0, -v_pe);
        world.orbit = crate::orbit::KeplerianElements::from_state(
            world.vessel.pos,
            world.vessel.vel,
            body.mu_m3_s2,
            body.radius_m,
        );
        assert!(world.orbit.time_to_apoapsis_s > 600.0);
        world.warp_to_apoapsis().expect("warp to Ap");
        let tgt_ap = world.warp_target_met_s.expect("target set");
        for _ in 0..400 {
            world.step_frame(0.05);
            if world.warp_target_met_s.is_none() {
                break;
            }
        }
        assert!(
            (world.mission_time_s - tgt_ap).abs() <= 0.6,
            "warp_to_apoapsis stopped at {}, expected {}",
            world.mission_time_s,
            tgt_ap
        );

        let node_time = world.mission_time_s + 200.0;
        world.set_maneuver_node(node_time, 120.0, 0.0, 0.0);
        world.warp_to_maneuver_node().expect("warp to node");
        for _ in 0..400 {
            world.step_frame(0.05);
            if world.warp_target_met_s.is_none() {
                break;
            }
        }
        assert!(
            (world.mission_time_s - (node_time - 30.0)).abs() <= 0.6,
            "warp_to_maneuver_node stopped at {}, expected {}",
            world.mission_time_s,
            node_time - 30.0
        );
    }

    #[test]
    fn single_decoupler_vessel_marks_destroyed_when_emptied() {
        let catalog = test_catalog();
        let bp = VesselBlueprint {
            name: "Single Decoupler".into(),
            description: String::new(),
            target_body_id: "terran".into(),
            parts: vec![PartInstance {
                uid: 1,
                part_id: "decoupler_125".into(),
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
        let mut vessel = Vessel::from_blueprint(&bp, &catalog).expect("build decoupler vessel");
        let mut next_debris_id = 0;
        let debris = vessel.activate_next_stage(&catalog, 101_325.0, &mut next_debris_id);
        assert_eq!(debris.len(), 1);
        assert!(vessel.parts.is_empty());
        assert!(
            vessel.destroyed,
            "Emptying vessel.parts via decoupler must mark vessel.destroyed = true immediately"
        );
    }

    #[test]
    fn maneuver_auto_execute_uses_live_burn_frame_and_cuts_off_cleanly() {
        let catalog = test_catalog();
        let starter = catalog
            .vessels
            .get("orbital_starter")
            .expect("orbital_starter");
        let mut world =
            crate::world::SimWorld::new_on_launchpad(catalog.clone(), starter).expect("world");

        // Place rocket in 150 km circular orbit around Terran with active engine ready
        let body = world.body().clone();
        let r_orb = body.radius_m + 150_000.0;
        let v_circ = (body.mu_m3_s2 / r_orb).sqrt();
        world.vessel.landed = false;
        world.vessel.pos = DVec3::new(r_orb, 0.0, 0.0);
        world.vessel.vel = DVec3::new(0.0, 0.0, -v_circ);
        // Align nose (+Y) with orbital prograde (-Z)
        let prograde = world.vessel.vel.normalize();
        let up = world.vessel.pos.normalize();
        let side = prograde.cross(up).normalize();
        world.vessel.rot = DQuat::from_mat3(&glam::DMat3::from_cols(side, prograde, up)).normalize();
        world.vessel.ang_vel = DVec3::ZERO;
        world.trigger_stage(); // ignite first stage engine
        world.vessel.throttle = 0.0;

        // Schedule a small 25 m/s prograde burn right now with a deliberately STALE prediction
        // pointing OPPOSITE to prograde so we prove live burn_frame overrides stale prediction!
        world.set_maneuver_node(world.mission_time_s + 1.0, 25.0, 0.0, 0.0);
        if let Some(pred) = world.maneuver_prediction.as_mut() {
            pred.burn_dir_inertial = -prograde;
        }
        world.maneuver_auto_execute = true;

        let dt = 1.0 / 60.0;
        let v_before = world.vessel.vel.length();
        for _ in 0..600 {
            world.step_physics_tick(dt);
            if !world.maneuver_auto_execute && world.maneuver_node.is_none() {
                break;
            }
        }
        let v_after = world.vessel.vel.length();
        assert!(
            !world.maneuver_auto_execute && world.maneuver_node.is_none(),
            "Maneuver auto-execute must cut off and clear node cleanly"
        );
        assert!(
            world.vessel.throttle <= 1e-6,
            "Throttle must be zero after maneuver completion"
        );
        let dv_gain = v_after - v_before;
        assert!(
            dv_gain > 20.0 && dv_gain < 30.0,
            "Expected ~25 m/s prograde speed gain using live burn frame, got {:.2} m/s",
            dv_gain
        );
    }

    /// Largest distance between mating stack nodes / radial walls over every joint of `bp`.
    fn max_joint_gap(bp: &VesselBlueprint, catalog: &GameCatalog) -> f64 {
        let pos = compute_vessel_local_positions(bp);
        let mut worst = 0.0_f64;
        for child in &bp.parts {
            let Some(parent) = bp.parts.iter().find(|p| Some(p.uid) == child.parent_uid) else {
                continue;
            };
            let (pd, cd) = (
                catalog.part(&parent.part_id).unwrap(),
                catalog.part(&child.part_id).unwrap(),
            );
            let (ps, cs) = (parent.scale_for(pd), child.scale_for(cd));
            let rel = pos[&child.uid] - pos[&parent.uid];
            let gap = match child.attach_mode {
                AttachMode::Top => {
                    rel.y + cd.stack_node_y(AttachNodeKind::Bottom) * cs.height
                        - pd.stack_node_y(AttachNodeKind::Top) * ps.height
                }
                AttachMode::Bottom => {
                    rel.y + cd.stack_node_y(AttachNodeKind::Top) * cs.height
                        - pd.stack_node_y(AttachNodeKind::Bottom) * ps.height
                }
                AttachMode::Radial => {
                    rel.x.hypot(rel.z)
                        - ps.apply(pd.dimensions).outer_radius_at(rel.y)
                        - cd.radial_mount_radius() * cs.radius
                }
                AttachMode::Root => 0.0,
            };
            worst = worst.max(gap.abs());
        }
        worst
    }

    /// Burn every reachable drop of propellant in vacuum and return the real expended delta-v.
    fn burn_to_depletion(mut vessel: Vessel, catalog: &GameCatalog) -> f64 {
        vessel.landed = false;
        vessel.throttle = 1.0;
        vessel.activate_next_stage(catalog, 0.0, &mut 0);
        for _ in 0..200_000 {
            vessel.step_propulsion(catalog, 0.0, DVec3::ZERO, 0.05);
            if vessel.active_engines_depleted() {
                return vessel.total_dv_expended_m_s;
            }
        }
        panic!("vessel never ran dry");
    }

    #[test]
    fn scaled_tank_multiplies_capacity_keeps_stack_flush_and_boosts_dv() {
        let catalog = test_catalog();
        let base_bp = catalog.vessels.get("orbital_starter").expect("starter").clone();
        assert!(max_joint_gap(&base_bp, &catalog) < 1e-9, "reference stack must be flush");

        let mut bp = base_bp.clone();
        assert!(set_tank_scale(&mut bp, 7, 1.5, 2.0, &catalog));
        let gap = max_joint_gap(&bp, &catalog);
        assert!(gap < 1e-9, "scaled stack must have zero gaps, got {gap} m");

        // The booster tank (h = 6.2 m) doubles in length: its centre drops by half the growth and
        // the engine below it by all of it; everything above stays put.
        let (p0, p1) = (
            compute_vessel_local_positions(&base_bp),
            compute_vessel_local_positions(&bp),
        );
        assert!((p1[&6] - p0[&6]).length() < 1e-12);
        assert!((p1[&7].y - p0[&7].y + 3.1).abs() < 1e-9);
        assert!((p1[&8].y - p0[&8].y + 6.2).abs() < 1e-9);
        assert!((p1[&9].x - 0.9 * 1.5).abs() < 1e-9, "fins must follow the wider wall");

        let base = Vessel::from_blueprint(&base_bp, &catalog).unwrap();
        let big = Vessel::from_blueprint(&bp, &catalog).unwrap();
        let tank = |v: &Vessel| v.parts.iter().find(|p| p.uid == 7).unwrap().clone();
        let (t0, t1) = (tank(&base), tank(&big));
        assert_eq!((t1.radius_scale, t1.height_scale), (1.5, 2.0));
        for res in ["lox", "rp1"] {
            assert!((t1.capacities_m3[res] / t0.capacities_m3[res] - 4.5).abs() < 1e-12);
            assert!((t1.resources_m3[res] / t0.resources_m3[res] - 4.5).abs() < 1e-12);
        }
        let def = catalog.part(&t1.part_id).unwrap();
        let extra_dry = def.dry_mass_kg * (0.15 + 0.85 * 4.5_f64.powf(0.85) - 1.0);
        let dry_delta = big.mass_props.dry_mass_kg - base.mass_props.dry_mass_kg;
        assert!((dry_delta - extra_dry).abs() < 1e-6);
        assert!((t1.cross_section_m2(def) - def.cross_section_m2 * 2.25).abs() < 1e-12);
        assert!((big.mass_props.bottom_extent_m - base.mass_props.bottom_extent_m + 6.2).abs() < 1e-9);
        assert!(big.mass_props.max_radius_m > base.mass_props.max_radius_m + 0.4);
        assert!(big.mass_props.effective_drag_area > base.mass_props.effective_drag_area);
        assert!(big.mass_props.inertia_diag_body.x > 4.0 * base.mass_props.inertia_diag_body.x);

        // Per-tick fast path and the full rebuild must agree on scaled mass & inertia.
        let mut fast = big.clone();
        fast.recompute_mass_and_inertia_fast(&catalog);
        assert!((fast.mass_props.total_mass_kg - big.mass_props.total_mass_kg).abs() < 1e-6);
        let di = fast.mass_props.inertia_diag_body - big.mass_props.inertia_diag_body;
        assert!(di.length() < 1e-6 * big.mass_props.inertia_diag_body.length());

        // Real propellant burn of the booster stage, not just the rocket equation on paper.
        let (dv0, dv1) = (
            burn_to_depletion(base, &catalog),
            burn_to_depletion(big, &catalog),
        );
        assert!(dv1 > dv0 * 1.4, "bigger tank must boost stage dv: {dv0:.0} -> {dv1:.0} m/s");
    }

    #[test]
    fn tank_rescale_is_reversible_preserves_nudges_and_rejects_non_tanks() {
        let catalog = test_catalog();
        let mut bp = catalog.vessels.get("orbital_starter").expect("starter").clone();
        let engine = bp.parts.iter().position(|p| p.uid == 8).unwrap();
        bp.parts[engine].local_offset[0] += 0.3;
        bp.parts[engine].local_offset[1] -= 0.2;
        let before = bp.clone();

        assert!(!set_tank_scale(&mut bp, 8, 1.5, 1.5, &catalog), "engines are not procedural");
        assert!(!set_tank_scale(&mut bp, 999, 1.5, 1.5, &catalog));
        assert!(!set_tank_scale(&mut bp, 7, f64::NAN, 1.5, &catalog));
        assert!(!set_tank_scale(&mut bp, 7, 1.0, 1.0, &catalog), "no-op must report false");

        assert!(set_tank_scale(&mut bp, 7, 9.0, 9.0, &catalog));
        let tank = bp.parts.iter().find(|p| p.uid == 7).unwrap();
        assert_eq!((tank.radius_scale, tank.height_scale), (2.0, 3.0), "scales must clamp");
        assert!((bp.parts[engine].local_offset[0] - 0.3).abs() < 1e-12);

        assert!(set_tank_scale(&mut bp, 7, 0.7, 0.45, &catalog));
        assert!(set_tank_scale(&mut bp, 7, 1.0, 1.0, &catalog));
        for (a, b) in bp.parts.iter().zip(&before.parts) {
            let d = DVec3::from_array(a.local_offset) - DVec3::from_array(b.local_offset);
            assert!(d.length() < 1e-9, "part #{} drifted by {}", a.uid, d.length());
        }

        // Stray scale fields on a non-tank (hand-edited TOML) must not change its physics.
        bp.parts[engine].radius_scale = 2.0;
        let stray = Vessel::from_blueprint(&bp, &catalog).unwrap();
        let clean = Vessel::from_blueprint(&before, &catalog).unwrap();
        assert!((stray.mass_props.total_mass_kg - clean.mass_props.total_mass_kg).abs() < 1e-9);
    }

    #[test]
    fn tank_rescale_follows_axis_of_rotated_subassembly() {
        let catalog = test_catalog();
        let tank = catalog.part("tank_methalox_med").unwrap();
        let (from, to) = (PartScale::UNIT, PartScale::clamped(1.5, 2.0));
        let child = (catalog.part("eng_raptor_vac").unwrap(), from, from);
        let fin = (catalog.part("fin_delta").unwrap(), from, from);
        // Yaw +90° about Z maps the tank's +Y axis onto vessel -X.
        let rot = [0.0, 0.0, 90.0];

        let rotated = rescale_attach_offset([2.3, 0.0, 0.0], AttachMode::Bottom, rot, (tank, from, to), child);
        assert!((DVec3::from_array(rotated) - DVec3::new(4.0, 0.0, 0.0)).length() < 1e-6);
        let upright = rescale_attach_offset([0.0, -2.3, 0.0], AttachMode::Bottom, rot, (tank, from, to), child);
        assert!((DVec3::from_array(upright) - DVec3::new(0.0, -4.0, 0.0)).length() < 1e-6);
        let wall = rescale_attach_offset([1.0, 0.625, 0.0], AttachMode::Radial, rot, (tank, from, to), fin);
        assert!((DVec3::from_array(wall) - DVec3::new(2.0, 0.9375, 0.0)).length() < 1e-6);
    }

    #[test]
    fn runtime_part_scale_survives_save_and_defaults_for_old_saves() {
        let catalog = test_catalog();
        let mut bp = catalog.vessels.get("orbital_starter").expect("starter").clone();
        assert!(set_tank_scale(&mut bp, 7, 1.5, 2.0, &catalog));
        let vessel = Vessel::from_blueprint(&bp, &catalog).unwrap();
        let text = toml::to_string_pretty(&vessel).unwrap();
        let mut reloaded: Vessel = toml::from_str(&text).unwrap();
        reloaded.mark_mass_dirty();
        reloaded.recompute_mass_properties(&catalog);
        let dm = reloaded.mass_props.total_mass_kg - vessel.mass_props.total_mass_kg;
        assert!(dm.abs() < 1e-6);

        let old_save: String = text
            .lines()
            .filter(|l| !l.starts_with("radius_scale") && !l.starts_with("height_scale"))
            .map(|l| format!("{l}\n"))
            .collect();
        let legacy: Vessel = toml::from_str(&old_save).unwrap();
        assert!(legacy.parts.iter().all(|p| p.scale() == PartScale::UNIT));
    }
}
