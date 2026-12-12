use super::{contact::part_copies, FlightEventKind, SimWorld};
use crate::aero::{step_heatshield_ablation, step_part_temperature, AeroForces};
use crate::atmosphere::AtmoSample;
use glam::{DMat3, DVec3};
use sim_data::{PartModule, ShapeKind};
use std::f64::consts::TAU;

const STRUCTURAL_BREAK_STRESS_PA: f64 = 52_000.0;
const STRUCTURAL_BREAK_SUSTAIN_S: f64 = 0.35;
const STACK_PART_CAP: usize = 64;

/// Coordinates in the flow frame. +Z points upstream, X/Y span its cross-section.
/// Circular bodies use exact end radii; slender fins use oriented span/chord boxes.
#[derive(Clone, Copy, Default)]
struct FlowBody {
    center: DVec3,
    axes: DMat3,
    half: DVec3,
    bottom: f64,
    top: f64,
    fin: bool,
    shield: bool,
    emissivity: f64,
    local_r: f64,
    bounds: DVec3,
    absorbed: f64,
}

impl FlowBody {
    /// Does the half-ray from an actual surface sample towards the air hit this
    /// solid? Clip to end planes first. Over the remaining segment the squared
    /// radius margin of a cone is quadratic; its maximum gives the union test
    /// without subtracting nearly equal roots at grazing incidence.
    #[inline]
    fn blocks(&self, sample: DVec3, expansion: f64) -> bool {
        let delta = sample - self.center;
        if delta.z >= self.bounds.z
            || delta.x.abs() > self.bounds.x
            || delta.y.abs() > self.bounds.y
        {
            return false;
        }
        let inverse = self.axes.transpose();
        let p = inverse * delta;
        let v = inverse.z_axis;
        let mut lo = 1e-6;
        let mut hi = self.bounds.z - delta.z;
        let mut clip = |x: f64, dx: f64, r: f64| {
            if dx.abs() < 1e-10 {
                return x.abs() <= r;
            }
            let a = (-r - x) / dx;
            let b = (r - x) / dx;
            lo = f64::max(lo, a.min(b));
            hi = hi.min(a.max(b));
            lo <= hi
        };
        if !clip(p.y, v.y, self.half.y) {
            return false;
        }
        if self.fin {
            return clip(p.x, v.x, self.half.x) && clip(p.z, v.z, self.half.z);
        }
        let slope = (self.top - self.bottom) * expansion / (2.0 * self.half.y);
        let r = self.bottom * expansion + slope * (p.y + self.half.y);
        let dr = slope * v.y;
        let a = dr * dr - v.x * v.x - v.z * v.z;
        let b = r * dr - p.x * v.x - p.z * v.z;
        let c = r * r - p.x * p.x - p.z * p.z;
        let margin = |t: f64| (a * t + 2.0 * b) * t + c;
        margin(lo) >= 0.0
            || margin(hi) >= 0.0
            || (a < -1e-14 && -b / a > lo && -b / a < hi && margin(-b / a) >= 0.0)
    }

    /// Deterministic local quadrature. Samples move continuously with the part;
    /// each weight is dA × max(0, normal · wind). No global raster can miss a fin.
    fn sample(&self, coarse: bool, mut emit: impl FnMut(DVec3, f64)) {
        let v = self.axes.transpose().z_axis;
        let h = self.half;
        if self.fin {
            let n = if coarse { 3 } else { 5 };
            for i in 0..3 {
                let j = (i + 1) % 3;
                let k = (i + 2) % 3;
                let weight = v[i].abs() * h[j] * h[k];
                if weight < 1e-12 {
                    continue;
                }
                let mut p = DVec3::ZERO;
                p[i] = v[i].signum() * h[i];
                for a in 0..n {
                    p[j] = h[j] * ((2 * a + 1) as f64 / n as f64 - 1.0);
                    for b in 0..n {
                        p[k] = h[k] * ((2 * b + 1) as f64 / n as f64 - 1.0);
                        emit(self.center + self.axes * p, weight);
                    }
                }
            }
            return;
        }
        let layers = if coarse { 2 } else { 4 };
        let spokes = if coarse { 8 } else { 12 };
        let end = if v.y >= 0.0 { self.top } else { self.bottom };
        let cap = 0.5 * end * end * v.y.abs();
        for j in 0..spokes {
            let (z, x) = (TAU * (j as f64 + 0.5) / spokes as f64).sin_cos();
            let radial = self.axes.x_axis * x + self.axes.z_axis * z;
            let side = (v.x * x + v.z * z) * 2.0 * h.y - v.y * (self.top - self.bottom);
            for k in 0..layers {
                let t = (k as f64 + 0.5) / layers as f64;
                if cap > 1e-12 {
                    let p = self.center
                        + self.axes.y_axis * (v.y.signum() * h.y)
                        + radial * (end * t.sqrt());
                    emit(p, cap);
                }
                if side > 1e-12 {
                    let r = self.bottom + t * (self.top - self.bottom);
                    let p = self.center + self.axes.y_axis * ((2.0 * t - 1.0) * h.y) + radial * r;
                    emit(p, r * side);
                }
            }
        }
    }
}

/// A flow-aligned bounding volume hierarchy for large craft. Prune entire
/// branches in the wake or outside the current projected ray. Small craft
/// instead use a stack slice, avoiding all tree allocation on normal launches.
struct FlowTree {
    low: DVec3,
    high: DVec3,
    children: Option<Box<[FlowTree; 2]>>,
    start: usize,
    end: usize,
}

impl FlowTree {
    fn build(bodies: &[FlowBody], indices: &mut [usize], start: usize) -> Self {
        let mut low = DVec3::splat(f64::INFINITY);
        let mut high = DVec3::splat(f64::NEG_INFINITY);
        for &idx in indices.iter() {
            low = low.min(bodies[idx].center - bodies[idx].bounds);
            high = high.max(bodies[idx].center + bodies[idx].bounds);
        }
        let end = start + indices.len();
        let children = if indices.len() > 6 {
            let d = high - low;
            let axis = if d.z >= d.x.max(d.y) {
                2
            } else {
                usize::from(d.y > d.x)
            };
            let mid = indices.len() / 2;
            indices.select_nth_unstable_by(mid, |&i, &j| {
                bodies[j].center[axis].total_cmp(&bodies[i].center[axis])
            });
            let (left, right) = indices.split_at_mut(mid);
            Some(Box::new([
                Self::build(bodies, left, start),
                Self::build(bodies, right, start + mid),
            ]))
        } else {
            None
        };
        Self {
            low,
            high,
            children,
            start,
            end,
        }
    }

    fn hit(&self, p: DVec3, order: &[usize], test: &impl Fn(usize) -> bool) -> bool {
        if p.z >= self.high.z
            || p.x < self.low.x
            || p.x > self.high.x
            || p.y < self.low.y
            || p.y > self.high.y
        {
            return false;
        }
        if let Some(children) = &self.children {
            children.iter().any(|c| c.hit(p, order, test))
        } else {
            order[self.start..self.end].iter().copied().any(test)
        }
    }
}

struct FlowIndex {
    order: Vec<usize>,
    tree: Option<FlowTree>,
}

impl FlowIndex {
    fn new(bodies: &[FlowBody]) -> Self {
        let mut order = Vec::new();
        let tree = if bodies.len() > STACK_PART_CAP {
            order.extend(0..bodies.len());
            Some(FlowTree::build(bodies, &mut order, 0))
        } else {
            None
        };
        Self { order, tree }
    }

    /// Each point counts once, even when multiple upstream silhouettes coincide.
    /// The wake of an ablating shield extends beyond its physical outline.
    fn exposure(&self, bodies: &[FlowBody], idx: usize, wake: bool) -> f64 {
        let mut open = 0.0;
        let mut total = 0.0;
        bodies[idx].sample(self.tree.is_some(), |p, w| {
            let test = |j: usize| {
                j != idx
                    && (!wake || bodies[j].absorbed > 0.0)
                    && bodies[j].blocks(p, if wake { 1.18 } else { 1.0 })
            };
            let blocked = if let Some(tree) = &self.tree {
                tree.hit(p, &self.order, &test)
            } else {
                (0..bodies.len()).any(test)
            };
            total += w;
            if !blocked {
                open += w;
            }
        });
        if total > 1e-12 {
            open / total
        } else {
            0.0
        }
    }
}

impl SimWorld {
    /// Per-copy silhouette visibility, ablation and group-mean convective heating.
    /// Returns the maximum part temperature observed this tick.
    pub(super) fn step_thermal_and_overheat(
        &mut self,
        atmo: AtmoSample,
        v_surface: DVec3,
        aero: &AeroForces,
        dt: f64,
    ) -> f64 {
        let mut max_temp = 288.15_f64;
        let mut overheated_uids: Vec<(u64, String, f64, f64)> = Vec::new();

        if self.vessel.destroyed {
            return max_temp;
        }

        // Subsonic flow can be visible even when stagnation heating is negligible.
        // In still air or vacuum clear both live telemetry channels.
        if atmo.density_kg_m3 <= 1e-12
            || v_surface.length_squared() < 1e-6
            || (aero.heat_flux_w_m2 <= 1.0 && aero.dynamic_pressure_pa <= 0.0)
        {
            let still_hot = self.aero_state.max_part_temp_k > 310.0;
            for p in &mut self.vessel.parts {
                p.windward_exposure = 0.0;
                p.flow_exposure = [0.0; 8];
                p.flow_ablation = [0.; 8];
                p.ablation_rate_kg_s = 0.0;
                if still_hot {
                    if let Some(def) = self.catalog.part(&p.part_id) {
                        let mut emiss = 0.65;
                        let mut is_shield = false;
                        for m in &def.modules {
                            if let PartModule::HeatShield { emissivity, .. } = m {
                                emiss = *emissivity;
                                is_shield = true;
                            }
                        }
                        let thermal_mass = if is_shield {
                            (def.dry_mass_kg * 120.0).max(12_000.0)
                        } else {
                            (def.dry_mass_kg * p.scale().dry_mass() * 22.0).max(2_200.0)
                        };
                        p.temperature_k = step_part_temperature(
                            p.temperature_k,
                            atmo.temperature_k,
                            0.0,
                            emiss,
                            thermal_mass,
                            p.cross_section_m2(def),
                            dt,
                        );
                        max_temp = max_temp.max(p.temperature_k);
                    }
                } else {
                    max_temp = max_temp.max(p.temperature_k);
                }
            }
            return max_temp;
        }

        let wind = (self.vessel.rot.conjugate() * v_surface).normalize();
        let reference = if wind.y.abs() < 0.9 {
            DVec3::Y
        } else {
            DVec3::X
        };
        let u = wind.cross(reference).normalize();
        let frame = DMat3::from_cols(u, wind.cross(u), wind).transpose();
        let count = self
            .vessel
            .parts
            .iter()
            .map(|p| p.symmetry_count.clamp(1, 8) as usize)
            .sum::<usize>();
        let mut stack = [FlowBody::default(); STACK_PART_CAP];
        let mut heap;
        let bodies = if count <= STACK_PART_CAP {
            &mut stack[..count]
        } else {
            heap = vec![FlowBody::default(); count];
            heap.as_mut_slice()
        };
        let mut n = 0;
        // The shroud encloses the payload until separation. Its two panels in
        // axial section use the same dimensions as the procedural fairing mesh.
        let mut shrouds = Vec::new();
        for p in &mut self.vessel.parts {
            p.flow_exposure = [0.0; 8];
            p.flow_ablation = [0.; 8];
            p.windward_exposure = 0.0;
            p.ablation_rate_kg_s = 0.0;
            let Some(def) = self.catalog.part(&p.part_id) else {
                continue;
            };
            let emiss = def.modules.iter().find_map(|m| match m {
                PartModule::HeatShield { emissivity, .. } => Some(*emissivity),
                _ => None,
            });
            let dims = p.dimensions(def);
            let fin = dims.kind == ShapeKind::Fin;
            let r = dims.max_radius().max(0.01);
            let h = dims.height.max(0.01);
            let half = if fin {
                DVec3::new(r * 0.5, h * 0.5, (h * 0.046).clamp(0.034, 0.095))
            } else {
                DVec3::new(r, h * 0.5, r)
            };
            for (pos, rot) in part_copies(p).take(8) {
                let axes = frame * DMat3::from_quat(rot);
                let center = frame * pos
                    + if fin {
                        axes.x_axis * half.x
                    } else {
                        DVec3::ZERO
                    };
                let cos = axes.y_axis.z.abs().min(1.0);
                let sin = (1.0 - cos * cos).sqrt();
                let local_r = if fin {
                    (r * 0.22).clamp(0.10, 0.35)
                } else if emiss.is_some() {
                    r.max(0.55)
                } else {
                    (r * cos + (r + 0.25 * h) * sin).max(0.18)
                };
                let expansion = if emiss.is_some() { 1.18 } else { 1.0 };
                let bounds = axes.x_axis.abs() * (half.x * expansion)
                    + axes.y_axis.abs() * half.y
                    + axes.z_axis.abs() * (half.z * expansion);
                bodies[n] = FlowBody {
                    center,
                    axes,
                    half,
                    fin,
                    local_r,
                    bounds,
                    top: dims.outer_radius_at(half.y),
                    bottom: dims.outer_radius_at(-half.y),
                    emissivity: emiss.unwrap_or(0.65),
                    shield: emiss.is_some(),
                    absorbed: 0.0,
                };
                if !p.fairing_jettisoned {
                    for module in &def.modules {
                        if let PartModule::Fairing {
                            fairing_radius_m: fr,
                            fairing_height_m: fh,
                            ..
                        } = module
                        {
                            for (start, fraction, tip) in [(0., 0.62, *fr), (0.62, 0.38, 0.08)] {
                                let hh = 0.5 * fh * fraction;
                                let radius = fr.max(tip);
                                shrouds.push((
                                    n,
                                    FlowBody {
                                        axes,
                                        center: center + axes.y_axis * (half.y + start * fh + hh),
                                        bottom: *fr,
                                        top: tip,
                                        half: DVec3::new(radius, hh, radius),
                                        bounds: (axes.x_axis.abs() + axes.z_axis.abs()) * radius
                                            + axes.y_axis.abs() * hh,
                                        ..Default::default()
                                    },
                                ));
                            }
                        }
                    }
                }
                n += 1;
            }
        }
        let mut extended;
        let bodies = if shrouds.is_empty() {
            &mut bodies[..n]
        } else {
            extended = bodies[..n].to_vec();
            extended.extend(shrouds.iter().map(|(_, b)| *b));
            extended.as_mut_slice()
        };
        let index = FlowIndex::new(bodies);
        let mut shroud_idx = 0;
        let mut active_wake = false;
        let mut start = 0;
        for p in &mut self.vessel.parts {
            let Some(def) = self.catalog.part(&p.part_id) else {
                continue;
            };
            let copies = p.symmetry_count.clamp(1, 8) as usize;
            let mut burned = 0.0;
            for k in 0..copies {
                let i = start + k;
                let mut visible = index.exposure(bodies, i, false);
                while shrouds
                    .get(shroud_idx)
                    .is_some_and(|(owner, _)| *owner == i)
                {
                    visible = visible.max(index.exposure(bodies, n + shroud_idx, false));
                    shroud_idx += 1;
                }
                p.flow_exposure[k] = visible as f32;
                // Divide the shared reservoir by physical copies. A hidden shield
                // cannot activate a detached wake just because its twin did.
                if bodies[i].shield && p.ablator_kg > 1e-6 {
                    let flux = aero.heat_flux_w_m2 * visible;
                    let (loss, net) = step_heatshield_ablation(
                        p.ablator_kg / copies as f64,
                        flux,
                        p.cross_section_m2(def),
                        dt,
                    );
                    if loss > 0.0 {
                        bodies[i].absorbed = (1.0 - net / flux).clamp(0.0, 0.75);
                        active_wake = true;
                        if dt > 1e-9 {
                            p.flow_ablation[k] = (loss / dt) as f32;
                        }
                        burned += loss;
                    }
                }
            }
            p.windward_exposure = p.flow_exposure[..copies].iter().sum::<f32>() / copies as f32;
            p.ablator_kg = (p.ablator_kg - burned).max(0.0);
            if dt > 1e-9 {
                p.ablation_rate_kg_s = (burned / dt) as f32;
            }
            start += copies;
        }

        let vessel_nose_r = self.vessel.mass_props.nose_radius_m.max(0.30);
        let mut start = 0;
        for p in &mut self.vessel.parts {
            let Some(def) = self.catalog.part(&p.part_id) else {
                continue;
            };
            let copies = p.symmetry_count.clamp(1, 8) as usize;
            let mut flux_factor = 0.0;
            for k in 0..copies {
                let i = start + k;
                let body = &bodies[i];
                let sg_scale = (vessel_nose_r / body.local_r.max(0.08))
                    .sqrt()
                    .clamp(0.70, 2.15);
                let wake = if active_wake && body.absorbed == 0.0 {
                    1.0 - index.exposure(bodies, i, true)
                } else {
                    0.0
                };
                // The old residual heating floor represents recirculation. Keep
                // it out of the geometric exposure and out of ablation.
                let visible = (p.flow_exposure[k] as f64).max(0.08);
                flux_factor += visible * sg_scale * (1.0 - body.absorbed) * (1.0 - 0.72 * wake);
            }
            flux_factor /= copies as f64;
            let pi = bodies[start];
            start += copies;
            // The environment integrator already handles cold skin radiation.
            if aero.heat_flux_w_m2 <= 1.0 && self.aero_state.max_part_temp_k <= 310.0 {
                max_temp = max_temp.max(p.temperature_k);
                continue;
            }
            let thermal_mass = if pi.shield {
                (def.dry_mass_kg * 120.0).max(12_000.0)
            } else {
                (def.dry_mass_kg * p.scale().dry_mass() * 22.0).max(2_200.0)
            };

            p.temperature_k = step_part_temperature(
                p.temperature_k,
                atmo.temperature_k,
                if aero.heat_flux_w_m2 > 1.0 {
                    aero.heat_flux_w_m2 * flux_factor
                } else {
                    0.0
                },
                pi.emissivity,
                thermal_mass,
                p.cross_section_m2(def),
                dt,
            );
            max_temp = max_temp.max(p.temperature_k);

            if p.temperature_k > def.max_temp_k {
                overheated_uids.push((p.uid, def.name.clone(), p.temperature_k, def.max_temp_k));
            }
        }

        if !overheated_uids.is_empty() {
            let catalog = self.catalog.clone();
            for (uid, part_name, temp_k, max_t) in overheated_uids {
                let exp_pos = self.vessel.part_world_pos(uid);
                let exp_radius = self
                    .vessel
                    .parts
                    .iter()
                    .find(|p| p.uid == uid)
                    .and_then(|p| catalog.part(&p.part_id))
                    .map(|d| {
                        (d.dimensions.max_radius().max(d.dimensions.height * 0.5) * 2.2) as f32
                    })
                    .unwrap_or(2.2);
                let removed = self.vessel.destroy_part(uid, &catalog);
                if !removed.is_empty() {
                    self.mission_stats.parts_lost = self
                        .mission_stats
                        .parts_lost
                        .saturating_add(removed.len() as u32);
                    self.record_explosion(exp_pos, exp_radius);
                    self.record_event(
                        FlightEventKind::Overheat,
                        format!(
                            "{part_name} overheated ({temp_k:.0} K > {max_t:.0} K) and was destroyed"
                        ),
                    );
                    self.record_event(
                        FlightEventKind::PartDestroyed,
                        format!("Destroyed: {}", removed.join(", ")),
                    );
                }
            }
            if self.vessel.destroyed {
                self.record_explosion(self.vessel.pos, 6.0);
                self.record_event(
                    FlightEventKind::VesselDestroyed,
                    format!("{} lost to thermal overheat", self.vessel.name),
                );
            }
        }

        max_temp
    }

    /// Check analytical aerodynamic bending stress (`Max-Q * sin(AoA) * slenderness`) and snap the
    /// weakest structural joint when overloaded past `STRUCTURAL_BREAK_SUSTAIN_S`.
    pub(super) fn step_aerodynamic_breakup(&mut self, aero: &AeroForces, dt: f64) {
        if !self.vessel.destroyed && !self.vessel.landed && aero.dynamic_pressure_pa > 12_000.0 {
            let lateral_q = aero.dynamic_pressure_pa * aero.aoa_rad.sin().abs();
            let slenderness = ((self.vessel.mass_props.top_extent_m
                - self.vessel.mass_props.bottom_extent_m)
                / 3.0)
                .clamp(1.0, 8.0);
            let bend_stress_pa = lateral_q * slenderness;
            let stress_ratio = bend_stress_pa / STRUCTURAL_BREAK_STRESS_PA;
            self.last_aero_stress_ratio = stress_ratio;

            if stress_ratio >= 1.0 {
                self.aero_overstress_timer_s += dt;
                if self.aero_overstress_timer_s >= STRUCTURAL_BREAK_SUSTAIN_S {
                    self.aero_overstress_timer_s = 0.0;
                    if let Some((snap_uid, snap_name, snap_radius)) =
                        self.pick_stressed_structural_joint()
                    {
                        let snap_pos = self.vessel.part_world_pos(snap_uid);
                        let catalog = self.catalog.clone();
                        let (removed, detached_debris) = self.vessel.snap_structural_part(
                            snap_uid,
                            &catalog,
                            &mut self.next_debris_id,
                        );
                        if let Some(deb) = detached_debris {
                            self.debris.push(deb);
                        }
                        if !removed.is_empty() {
                            self.mission_stats.parts_lost = self
                                .mission_stats
                                .parts_lost
                                .saturating_add(removed.len() as u32);
                            self.record_explosion(snap_pos, snap_radius);
                            self.record_event(
                                FlightEventKind::StructuralFailure,
                                format!(
                                    "Aerodynamic breakup at Max-Q (q={:.1} kPa, AoA={:.1}°): {} snapped!",
                                    aero.dynamic_pressure_pa / 1000.0,
                                    aero.aoa_rad.to_degrees(),
                                    snap_name
                                ),
                            );
                            self.record_event(
                                FlightEventKind::PartDestroyed,
                                format!("Structural breakup lost: {}", removed.join(", ")),
                            );
                        }
                        if self.vessel.destroyed {
                            self.record_explosion(self.vessel.pos, 6.0);
                            self.record_event(
                                FlightEventKind::VesselDestroyed,
                                format!("{} broke apart at Max-Q", self.vessel.name),
                            );
                        }
                    }
                }
            } else {
                self.aero_overstress_timer_s = (self.aero_overstress_timer_s - dt * 2.0).max(0.0);
            }
        } else {
            self.last_aero_stress_ratio = 0.0;
            self.aero_overstress_timer_s = 0.0;
        }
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

    fn hot_atmo_sample() -> AtmoSample {
        AtmoSample {
            pressure_pa: 1_200.0,
            density_kg_m3: 0.018,
            temperature_k: 226.5,
            speed_of_sound_m_s: 302.0,
            pressure_ratio: 1_200.0 / 101_325.0,
        }
    }

    #[test]
    fn heatshield_3d_occlusion_protects_narrow_capsule_while_protruding_fin_heats_faster() {
        let catalog = test_catalog();
        // Retrograde capsule: heat_shield_125 at bottom (uid 2) shielding pod_mk1 (uid 1),
        // plus a radial fin_delta (uid 3) protruding outside the heatshield's shadow radius!
        let bp = VesselBlueprint {
            name: "Shield + Protruding Fin".into(),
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
                    part_id: "heat_shield_125".into(),
                    parent_uid: Some(1),
                    attach_mode: AttachMode::Bottom,
                    local_offset: [0.0, -0.685, 0.0],
                    symmetry_count: 1,
                    stage_index: 0,
                    fuel_fill_ratio: 1.0,
                    radius_scale: 1.0,
                    height_scale: 1.0,
                    local_rotation_deg: [0.0; 3],
                },
                PartInstance {
                    uid: 3,
                    part_id: "fin_delta".into(),
                    parent_uid: Some(1),
                    attach_mode: AttachMode::Radial,
                    local_offset: [0.625, 0.15, 0.0],
                    symmetry_count: 4,
                    stage_index: 0,
                    fuel_fill_ratio: 1.0,
                    radius_scale: 1.0,
                    height_scale: 1.0,
                    local_rotation_deg: [0.0; 3],
                },
            ],
        };

        let mut world = SimWorld::new_on_launchpad(catalog, &bp).expect("create world");
        world.vessel.landed = false;
        world.vessel.rot = DQuat::IDENTITY;
        let atmo = hot_atmo_sample();
        // Retrograde airflow: craft moving in -Y so heat_shield_125 hits air first
        let v_surface = DVec3::new(0.0, -2600.0, 0.0);
        let aero = AeroForces {
            heat_flux_w_m2: 320_000.0,
            dynamic_pressure_pa: 60_000.0,
            mach: 8.6,
            ..AeroForces::default()
        };

        let dt = 1.0 / 60.0;
        for _ in 0..180 {
            world.step_thermal_and_overheat(atmo, v_surface, &aero, dt);
        }

        let pod = world.vessel.parts.iter().find(|p| p.uid == 1).expect("pod");
        let shield = world
            .vessel
            .parts
            .iter()
            .find(|p| p.uid == 2)
            .expect("shield");
        let fin = world.vessel.parts.iter().find(|p| p.uid == 3).expect("fin");

        assert!(
            shield.windward_exposure > 0.95,
            "leading heat shield should be fully exposed, got {}",
            shield.windward_exposure
        );
        assert!(
            shield.ablation_rate_kg_s > 0.01,
            "exposed heat shield must ablate (>0.01 kg/s), got {}",
            shield.ablation_rate_kg_s
        );
        assert!(
            pod.windward_exposure < 0.25,
            "narrow pod stacked directly behind wider heat shield must be shadowed (<0.25), got {}",
            pod.windward_exposure
        );
        assert!(
            fin.windward_exposure > 0.70,
            "protruding radial fin outside heat shield wake must stay exposed (>0.70), got {}",
            fin.windward_exposure
        );
        assert!(
            fin.temperature_k > pod.temperature_k + 150.0,
            "protruding sharp fin ({:.1} K) must heat far faster than shielded pod ({:.1} K)",
            fin.temperature_k,
            pod.temperature_k
        );

        // Clean zeroing when heat flux drops below 1.0 W/m^2
        let cold_aero = AeroForces {
            heat_flux_w_m2: 0.0,
            ..AeroForces::default()
        };
        world.step_thermal_and_overheat(atmo, DVec3::new(0.0, -10.0, 0.0), &cold_aero, dt);
        for p in &world.vessel.parts {
            assert_eq!(p.windward_exposure, 0.0);
            assert_eq!(p.ablation_rate_kg_s, 0.0);
        }
    }

    #[test]
    fn broadside_reentry_exposes_windward_parts_and_shadows_leeward() {
        let catalog = test_catalog();
        // Broadside (+X airflow) craft: wide central tank (uid 1) with a windward side probe at +X (uid 2)
        // and an identical leeward side probe tucked behind the tank at -X (uid 3).
        let bp = VesselBlueprint {
            name: "Broadside Shadow Craft".into(),
            description: String::new(),
            target_body_id: "terran".into(),
            parts: vec![
                PartInstance {
                    uid: 1,
                    part_id: "tank_methalox_heavy".into(),
                    parent_uid: None,
                    attach_mode: AttachMode::Root,
                    local_offset: [0.0, 0.0, 0.0],
                    symmetry_count: 1,
                    stage_index: 0,
                    fuel_fill_ratio: 0.2,
                    radius_scale: 1.0,
                    height_scale: 1.0,
                    local_rotation_deg: [0.0; 3],
                },
                PartInstance {
                    uid: 2,
                    part_id: "probe_octo".into(),
                    parent_uid: Some(1),
                    attach_mode: AttachMode::Radial,
                    local_offset: [1.60, 0.0, 0.0],
                    symmetry_count: 1,
                    stage_index: 0,
                    fuel_fill_ratio: 1.0,
                    radius_scale: 1.0,
                    height_scale: 1.0,
                    local_rotation_deg: [0.0; 3],
                },
                PartInstance {
                    uid: 3,
                    part_id: "probe_octo".into(),
                    parent_uid: Some(1),
                    attach_mode: AttachMode::Radial,
                    local_offset: [-1.60, 0.0, 0.0],
                    symmetry_count: 1,
                    stage_index: 0,
                    fuel_fill_ratio: 1.0,
                    radius_scale: 1.0,
                    height_scale: 1.0,
                    local_rotation_deg: [0.0; 3],
                },
            ],
        };

        let mut world = SimWorld::new_on_launchpad(catalog, &bp).expect("create world");
        world.vessel.landed = false;
        world.vessel.rot = DQuat::IDENTITY;
        let atmo = hot_atmo_sample();
        // Pure sideways/broadside entry moving along +X body axis
        let v_surface = DVec3::new(2500.0, 0.0, 0.0);
        let aero = AeroForces {
            heat_flux_w_m2: 260_000.0,
            dynamic_pressure_pa: 50_000.0,
            mach: 8.2,
            ..AeroForces::default()
        };

        let dt = 1.0 / 60.0;
        for _ in 0..300 {
            world.step_thermal_and_overheat(atmo, v_surface, &aero, dt);
        }

        let windward = world
            .vessel
            .parts
            .iter()
            .find(|p| p.uid == 2)
            .expect("windward probe");
        let leeward = world
            .vessel
            .parts
            .iter()
            .find(|p| p.uid == 3)
            .expect("leeward probe");

        assert!(
            windward.windward_exposure > 0.95,
            "windward side probe must have ~1.0 exposure in +X broadside flow, got {}",
            windward.windward_exposure
        );
        assert!(
            leeward.windward_exposure <= 0.15,
            "leeward side probe tucked behind wide tank must be deeply shadowed (<=0.15), got {}",
            leeward.windward_exposure
        );
        assert!(
            windward.temperature_k > leeward.temperature_k + 250.0,
            "windward probe ({:.1} K) must heat much hotter than leeward probe ({:.1} K)",
            windward.temperature_k,
            leeward.temperature_k
        );
    }
    fn flow_world(parts: &[(&str, [f64; 3], u8)]) -> SimWorld {
        let bp = VesselBlueprint {
            name: "Flow fixture".into(),
            description: String::new(),
            target_body_id: "terran".into(),
            parts: parts
                .iter()
                .enumerate()
                .map(|(i, &(id, pos, count))| PartInstance {
                    uid: i as u64 + 1,
                    part_id: id.into(),
                    parent_uid: (i != 0).then_some(1),
                    attach_mode: if i == 0 {
                        AttachMode::Root
                    } else {
                        AttachMode::Radial
                    },
                    local_offset: pos,
                    symmetry_count: count,
                    stage_index: 0,
                    fuel_fill_ratio: 1.0,
                    radius_scale: 1.0,
                    height_scale: 1.0,
                    local_rotation_deg: [0.0; 3],
                })
                .collect(),
        };
        let mut world = SimWorld::new_on_launchpad(test_catalog(), &bp).unwrap();
        world.vessel.rot = DQuat::IDENTITY;
        world.vessel.landed = false;
        world
    }

    fn heat(world: &mut SimWorld, axis: DVec3) {
        let aero = AeroForces {
            heat_flux_w_m2: 320_000.0,
            dynamic_pressure_pa: 50_000.0,
            ..Default::default()
        };
        world.step_thermal_and_overheat(hot_atmo_sample(), axis * 2500.0, &aero, 1.0 / 60.0);
    }

    #[test]
    fn copy_order_tracks_airflow_reversal_and_vacuum() {
        let mut world = flow_world(&[
            ("tank_methalox_heavy", [0.0; 3], 1),
            ("probe_octo", [0.0, 0.0, 2.0], 4),
        ]);
        heat(&mut world, DVec3::Z);
        let side = &world.vessel.parts[1];
        assert_eq!(side.flow_exposure, [1.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0]);
        assert_eq!(side.windward_exposure, 0.75);
        world.vessel.rot = DQuat::from_rotation_y(std::f64::consts::PI);
        heat(&mut world, DVec3::Z);
        assert_eq!(
            world.vessel.parts[1].flow_exposure[..4],
            [0.0, 1.0, 1.0, 1.0]
        );
        let vacuum = AtmoSample {
            density_kg_m3: 0.0,
            ..hot_atmo_sample()
        };
        world.step_thermal_and_overheat(vacuum, DVec3::X * 2000.0, &AeroForces::default(), 0.01);
        assert_eq!(world.vessel.parts[1].flow_exposure, [0.0; 8]);
    }

    #[test]
    fn repeated_shadow_does_not_double_count_and_rotation_changes_outline() {
        let mut world = flow_world(&[
            ("probe_octo", [0.0; 3], 1),
            ("probe_octo", [0.55, 1.0, 0.0], 1),
            ("probe_octo", [0.55, 2.0, 0.0], 1),
        ]);
        heat(&mut world, DVec3::Y);
        let partial = world.vessel.parts[0].windward_exposure;
        assert!(partial > 0.1 && partial < 0.95);
        world.vessel.parts.pop();
        heat(&mut world, DVec3::Y);
        assert_eq!(world.vessel.parts[0].windward_exposure, partial);
        world.vessel.parts[1].local_rotation_deg[2] = 90.0;
        heat(&mut world, DVec3::Y);
        assert!(world.vessel.parts[0].windward_exposure > partial);
    }

    #[test]
    fn shadowed_twin_does_not_burn_and_active_wake_reduces_heating() {
        let mut world = flow_world(&[
            ("probe_octo", [0.0; 3], 1),
            ("heat_shield_125", [1.5, 0.0, 0.0], 2),
        ]);
        world.vessel.parts[1].local_rotation_deg[2] = 90.0;
        let mut single = flow_world(&[
            ("probe_octo", [0.0; 3], 1),
            ("heat_shield_125", [1.5, 0.0, 0.0], 1),
        ]);
        single.vessel.parts[1].local_rotation_deg[2] = 90.0;
        heat(&mut world, DVec3::X);
        heat(&mut single, DVec3::X);
        let pair = &world.vessel.parts[1];
        assert_eq!(pair.flow_exposure[..2], [1.0, 0.0]);
        assert!(pair.ablation_rate_kg_s > 0.0);
        assert_eq!(pair.flow_ablation[..2], [pair.ablation_rate_kg_s, 0.]);
        assert_eq!(
            pair.ablation_rate_kg_s,
            single.vessel.parts[1].ablation_rate_kg_s
        );
        let protected = single.vessel.parts[0].temperature_k;
        single.vessel.parts[1].ablator_kg = 0.0;
        single.vessel.parts[0].temperature_k = 288.15;
        heat(&mut single, DVec3::X);
        assert_eq!(single.vessel.parts[1].ablation_rate_kg_s, 0.0);
        assert!(single.vessel.parts[0].temperature_k > protected);
    }
    #[test]
    fn fairing_protects_payload_until_jettison() {
        let mut w = flow_world(&[
            ("fairing_125", [0.; 3], 1),
            ("probe_octo", [0., 1.2, 0.], 1),
        ]);
        heat(&mut w, DVec3::Y);
        assert!(w.vessel.parts[0].windward_exposure > 0.95);
        assert_eq!(w.vessel.parts[1].flow_exposure[0], 0.);
        w.vessel.parts[0].fairing_jettisoned = true;
        heat(&mut w, DVec3::Y);
        assert!(w.vessel.parts[1].flow_exposure[0] > 0.95);
    }

    #[test]
    fn large_craft_tree_finds_cover_in_either_half() {
        let cylinder = |center| FlowBody {
            center,
            axes: DMat3::IDENTITY,
            half: DVec3::ONE,
            bounds: DVec3::ONE,
            bottom: 1.0,
            top: 1.0,
            ..FlowBody::default()
        };
        let mut bodies: Vec<_> = (0..100)
            .map(|i| cylinder(DVec3::X * (i as f64 * 3.0)))
            .collect();
        for i in [0, 99] {
            bodies.push(cylinder(bodies[i].center + DVec3::Z * 3.0));
        }
        let index = FlowIndex::new(&bodies);
        assert!(index.tree.is_some());
        assert_eq!(index.exposure(&bodies, 0, false), 0.0);
        assert_eq!(index.exposure(&bodies, 99, false), 0.0);
        assert_eq!(index.exposure(&bodies, 50, false), 1.0);
        assert_eq!(index.exposure(&bodies, 100, false), 1.0);
    }

    #[test]
    fn cold_airflow_updates_visibility_without_extra_skin_cooling() {
        let mut world = flow_world(&[("probe_octo", [0.0; 3], 1)]);
        let aero = AeroForces {
            dynamic_pressure_pa: 100.0,
            ..Default::default()
        };
        world.aero_state.max_part_temp_k = 288.15;
        let temp = world.vessel.parts[0].temperature_k;
        world.step_thermal_and_overheat(hot_atmo_sample(), DVec3::Y * 40.0, &aero, 0.01);
        assert_eq!(world.vessel.parts[0].windward_exposure, 1.0);
        assert_eq!(world.vessel.parts[0].temperature_k, temp);
        world.vessel.landed = true;
        world.step_on_rails(1.0);
        assert_eq!(world.vessel.parts[0].flow_exposure, [0.0; 8]);
        assert_eq!(world.vessel.parts[0].windward_exposure, 0.0);
    }
}
