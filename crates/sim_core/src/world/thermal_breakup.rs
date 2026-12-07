use super::{FlightEventKind, SimWorld};
use crate::aero::{step_heatshield_ablation, step_part_temperature, AeroForces, ABLATION_THRESHOLD_W_M2};
use crate::atmosphere::AtmoSample;
use glam::DVec3;
use sim_data::{PartModule, ShapeKind};
use std::f64::consts::{PI, TAU};

/// Analytical lateral aerodynamic bending stress threshold (Pa) for structural breakup.
const STRUCTURAL_BREAK_STRESS_PA: f64 = 52_000.0;
/// Sustained overload duration (seconds) required above `STRUCTURAL_BREAK_STRESS_PA` before snapping.
const STRUCTURAL_BREAK_SUSTAIN_S: f64 = 0.35;
/// Stack-allocated scratch capacity for zero-alloc per-part aerothermodynamics on normal craft.
const STACK_PART_CAP: usize = 64;

/// Per-part geometry projected onto the 3D incoming airflow frame `(u_perp, w_perp, s_axial)`.
#[derive(Clone, Copy, Default)]
struct PartFlowProj {
    /// Coordinate along `u_perp` perpendicular to incoming airflow (m).
    u: f64,
    /// Coordinate along `w_perp` perpendicular to incoming airflow (m).
    w: f64,
    /// Axial coordinate along incoming airflow `pos · v_hat_body` (m; higher = more windward).
    s: f64,
    /// Effective projected cross-section radius perpendicular to airflow (m).
    radius: f64,
    /// Local bluntness radius used for Sutton-Graves `sqrt(R_nose / R_local)` scaling (m).
    local_r: f64,
    /// Thermal emissivity of the part's outer surface.
    emissivity: f64,
    /// True if the part carries a `PartModule::HeatShield`.
    is_shield: bool,
    /// Expanded detached bow-shock wake radius when this shield is actively ablating (0.0 otherwise).
    active_shield_wake_r: f64,
    /// Fraction of incoming heat flux absorbed by active ablation on this shield `[0..0.75]`.
    shield_absorbed_frac: f64,
}

/// Exact analytical area of intersection of two circles of radii `r1`, `r2` whose centers are
/// separated by Euclidean distance `dist`.
#[inline]
fn circle_overlap_area(r1: f64, r2: f64, dist: f64) -> f64 {
    if r1 <= 1e-9 || r2 <= 1e-9 || dist >= r1 + r2 {
        return 0.0;
    }
    let r_min = r1.min(r2);
    let r_max = r1.max(r2);
    if dist <= r_max - r_min {
        return PI * r_min * r_min;
    }
    let d2 = dist * dist;
    let r1_2 = r1 * r1;
    let r2_2 = r2 * r2;
    let cos1 = ((d2 + r1_2 - r2_2) / (2.0 * dist * r1)).clamp(-1.0, 1.0);
    let cos2 = ((d2 + r2_2 - r1_2) / (2.0 * dist * r2)).clamp(-1.0, 1.0);
    let tri = 0.5 * ((-dist + r1 + r2) * (dist + r1 - r2) * (dist - r1 + r2) * (dist + r1 + r2)).max(0.0).sqrt();
    r1_2 * cos1.acos() + r2_2 * cos2.acos() - tri
}

/// Build an orthonormal basis `(u_perp, w_perp)` perpendicular to unit vector `v_hat`.
#[inline]
fn orthonormal_flow_plane(v_hat: DVec3) -> (DVec3, DVec3) {
    let ref_axis = if v_hat.y.abs() < 0.9 { DVec3::Y } else { DVec3::X };
    let u = v_hat.cross(ref_axis).normalize();
    let w = v_hat.cross(u).normalize();
    (u, w)
}

/// Choose the representative 3D body-frame position for a part (or radial symmetry group):
/// for `sym >= 2`, analytically select the clone angle around the vessel +Y axis that maximizes
/// `pos_clone · v_hat_body` (windward-most clone in broadside airflow).
#[inline]
fn representative_windward_pos(pos: DVec3, sym: u8, v_hat_body: DVec3) -> DVec3 {
    if sym <= 1 {
        return pos;
    }
    let radial_r = (pos.x * pos.x + pos.z * pos.z).sqrt();
    if radial_r <= 1e-5 {
        return pos;
    }
    let v_lat_sq = v_hat_body.x * v_hat_body.x + v_hat_body.z * v_hat_body.z;
    if v_lat_sq <= 1e-10 {
        return pos;
    }
    let base_phi = pos.z.atan2(pos.x);
    let target_phi = v_hat_body.z.atan2(v_hat_body.x);
    let step = TAU / (sym as f64);
    let k = ((target_phi - base_phi) / step).round();
    let best_phi = base_phi + k * step;
    DVec3::new(radial_r * best_phi.cos(), pos.y, radial_r * best_phi.sin())
}

/// Compute fractional shadow coverage `[0..1]` cast onto part `idx` by all parts strictly windward
/// of it (`s_j > s_i + 0.08`), plus fractional coverage from actively ablating heatshield wakes.
#[inline]
fn compute_part_occlusion(projs: &[PartFlowProj], idx: usize) -> (f64, f64) {
    let pi = projs[idx];
    let area_i = PI * pi.radius * pi.radius;
    if area_i <= 1e-9 {
        return (0.0, 0.0);
    }
    let mut occ_area = 0.0_f64;
    let mut shield_area = 0.0_f64;

    for (j, pj) in projs.iter().enumerate() {
        if j == idx || pj.s <= pi.s + 0.08 || pj.radius <= 1e-6 {
            continue;
        }
        let du = pj.u - pi.u;
        let dw = pj.w - pi.w;
        let dist = (du * du + dw * dw).sqrt();

        let body_overlap = circle_overlap_area(pi.radius, pj.radius, dist);
        occ_area += body_overlap;

        if pj.active_shield_wake_r > 0.0 {
            let wake_overlap = circle_overlap_area(pi.radius, pj.active_shield_wake_r, dist);
            shield_area += wake_overlap;
        }
    }

    (
        (occ_area / area_i).clamp(0.0, 1.0),
        (shield_area / area_i).clamp(0.0, 1.0),
    )
}

impl SimWorld {
    /// Step 3D airflow-aligned heat-shield ablation, per-part circle-circle shadow occlusion,
    /// local-radius Sutton-Graves thermal integration, and overheat destruction.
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

        // Fast zero-alloc path when aeroheating is negligible (subsonic / vacuum / launchpad):
        // cleanly zero live windward exposure & ablation rate, and cool down only if still hot.
        if aero.heat_flux_w_m2 <= 1.0 {
            let still_hot = self.aero_state.max_part_temp_k > 310.0;
            for p in &mut self.vessel.parts {
                p.windward_exposure = 0.0;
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

        // Active aeroheating (`aero.heat_flux_w_m2 > 1.0`):
        // Compute true 3D incoming airflow direction in body frame (+v_hat_body points into the air).
        let v_air_len = v_surface.length();
        let v_hat_body = if v_air_len > 1e-3 {
            (self.vessel.rot.conjugate() * (v_surface / v_air_len)).normalize()
        } else {
            DVec3::Y
        };
        let (u_perp, w_perp) = orthonormal_flow_plane(v_hat_body);
        // sin(theta) where theta is angle between vessel +Y axis and v_hat_body (0 axial, 1 broadside)
        let sin_theta = (1.0 - v_hat_body.y * v_hat_body.y).max(0.0).sqrt();
        let cos_theta = v_hat_body.y.abs();

        let n_parts = self.vessel.parts.len();
        let mut stack_buf = [PartFlowProj::default(); STACK_PART_CAP];
        let mut heap_buf: Vec<PartFlowProj> = Vec::new();
        let projs: &mut [PartFlowProj] = if n_parts <= STACK_PART_CAP {
            &mut stack_buf[..n_parts]
        } else {
            heap_buf.resize(n_parts, PartFlowProj::default());
            &mut heap_buf[..]
        };

        // 1. Project every part into the 3D airflow frame `(u_perp, w_perp, s_axial)`
        for (i, p) in self.vessel.parts.iter_mut().enumerate() {
            p.ablation_rate_kg_s = 0.0;
            let Some(def) = self.catalog.part(&p.part_id) else {
                continue;
            };
            let mut emiss = 0.65;
            let mut is_shield = false;
            for m in &def.modules {
                if let PartModule::HeatShield { emissivity, .. } = m {
                    emiss = *emissivity;
                    is_shield = true;
                }
            }

            let rep_pos = representative_windward_pos(p.vessel_pos, p.symmetry_count, v_hat_body);
            let dims = p.dimensions(def);
            let is_fin = dims.kind == ShapeKind::Fin;
            let r_max = dims.max_radius().max(0.06);
            let h = dims.height.max(0.05);

            // Effective cross-section radius perpendicular to incoming airflow:
            // axial bodies project `r_max` nose-on and `r_max + 0.5*h*sin(theta)` broadside;
            // radial fins stay slim in chord/span so they cannot falsely shadow the core stack.
            let r_proj = if is_fin {
                (r_max * 0.35 + 0.25 * h * sin_theta).max(0.10)
            } else {
                r_max + 0.5 * h * sin_theta
            };

            // Local nose/leading-edge radius for Sutton-Graves `sqrt(R_nose / R_local)` scaling:
            // thin fins & small probes have small `local_r` (intense stagnation edge heating),
            // while blunt wide shields have large `local_r` (detached bow shock, lower flux).
            let local_r = if is_fin {
                (r_max * 0.22).clamp(0.10, 0.35)
            } else if is_shield {
                r_max.max(0.55)
            } else {
                (r_max * cos_theta + (r_max + 0.25 * h) * sin_theta).max(0.18)
            };

            // For radial fins, place their representative point slightly outward along their span
            // so protruding fins extend cleanly outside the parent body / heatshield wake!
            let effective_pos = if is_fin {
                let lat = DVec3::new(rep_pos.x, 0.0, rep_pos.z);
                let lat_len = lat.length();
                if lat_len > 1e-4 {
                    rep_pos + (lat / lat_len) * (r_max * 0.55)
                } else {
                    rep_pos
                }
            } else {
                rep_pos
            };

            projs[i] = PartFlowProj {
                u: effective_pos.dot(u_perp),
                w: effective_pos.dot(w_perp),
                s: effective_pos.dot(v_hat_body),
                radius: r_proj,
                local_r,
                emissivity: emiss,
                is_shield,
                active_shield_wake_r: 0.0,
                shield_absorbed_frac: 0.0,
            };
        }

        // 2. Step A — Active Heat-Shield Ablation:
        //    Any heat shield with remaining ablator whose geometric occlusion is `< 0.85` ablates
        //    proportionally to `(1.0 - occlusion)`, records live `ablation_rate_kg_s`, and creates
        //    an expanded detached bow-shock wake shadow (`wake_radius = r_shield * 1.18`) behind it.
        for i in 0..n_parts {
            if !projs[i].is_shield || self.vessel.parts[i].ablator_kg <= 1e-6 {
                continue;
            }
            let (occ_frac, _) = compute_part_occlusion(projs, i);
            if occ_frac >= 0.85 {
                continue;
            }
            let exposed_frac = (1.0 - occ_frac).clamp(0.0, 1.0);
            let effective_flux = aero.heat_flux_w_m2 * exposed_frac;
            if effective_flux <= ABLATION_THRESHOLD_W_M2 {
                continue;
            }
            let p = &mut self.vessel.parts[i];
            let Some(def) = self.catalog.part(&p.part_id) else {
                continue;
            };
            let sym = p.symmetry_count.max(1) as f64;
            let shield_area = def.cross_section_m2 * sym;
            let (burned_kg, net_flux) =
                step_heatshield_ablation(p.ablator_kg, effective_flux, shield_area, dt);
            if burned_kg > 0.0 {
                p.ablator_kg = (p.ablator_kg - burned_kg).max(0.0);
                p.ablation_rate_kg_s = if dt > 1e-9 {
                    (burned_kg / dt) as f32
                } else {
                    0.0
                };
                projs[i].active_shield_wake_r = projs[i].radius * 1.18;
                projs[i].shield_absorbed_frac =
                    (1.0 - net_flux / effective_flux.max(1.0)).clamp(0.0, 0.75);
            }
        }

        // 3. Step B — Exact Circle-Circle Shadow Occlusion + Local-Radius Sutton-Graves Heating
        let vessel_nose_r = self.vessel.mass_props.nose_radius_m.max(0.30);

        for i in 0..n_parts {
            let p = &mut self.vessel.parts[i];
            let Some(def) = self.catalog.part(&p.part_id) else {
                continue;
            };
            let pi = projs[i];
            let (occ_frac, shield_shadow_frac) = compute_part_occlusion(projs, i);
            let exposure_i = (1.0 - occ_frac).clamp(0.08, 1.0);
            p.windward_exposure = exposure_i as f32;

            // Local-radius Sutton-Graves scaling: sharper parts heat faster, blunt shields slower
            let sg_scale = (vessel_nose_r / pi.local_r.max(0.08)).sqrt().clamp(0.70, 2.15);

            // Effective thermal flux reaching this part's skin:
            // - Actively ablating heat shield absorbs `shield_absorbed_frac` of its incoming flux.
            // - Parts inside an actively ablating heatshield's detached bow-shock wake receive
            //   additional thermal wake protection `(1.0 - 0.72 * shield_shadow_frac)`.
            let mut flux_factor = exposure_i * sg_scale;
            if pi.is_shield && pi.shield_absorbed_frac > 0.0 {
                flux_factor *= 1.0 - pi.shield_absorbed_frac;
            } else if shield_shadow_frac > 0.0 {
                flux_factor *= 1.0 - 0.72 * shield_shadow_frac;
            }

            let thermal_mass = if pi.is_shield {
                (def.dry_mass_kg * 120.0).max(12_000.0)
            } else {
                (def.dry_mass_kg * p.scale().dry_mass() * 22.0).max(2_200.0)
            };

            p.temperature_k = step_part_temperature(
                p.temperature_k,
                atmo.temperature_k,
                aero.heat_flux_w_m2 * flux_factor,
                pi.emissivity,
                thermal_mass,
                p.cross_section_m2(def),
                dt,
            );
            max_temp = max_temp.max(p.temperature_k);

            if p.temperature_k > def.max_temp_k {
                overheated_uids.push((
                    p.uid,
                    def.name.clone(),
                    p.temperature_k,
                    def.max_temp_k,
                ));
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
                    .map(|d| (d.dimensions.max_radius().max(d.dimensions.height * 0.5) * 2.2) as f32)
                    .unwrap_or(2.2);
                let removed = self.vessel.destroy_part(uid, &catalog);
                if !removed.is_empty() {
                    self.mission_stats.parts_lost =
                        self.mission_stats.parts_lost.saturating_add(removed.len() as u32);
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
            let slenderness =
                ((self.vessel.mass_props.top_extent_m - self.vessel.mass_props.bottom_extent_m) / 3.0)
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
        let shield = world.vessel.parts.iter().find(|p| p.uid == 2).expect("shield");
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

        let windward = world.vessel.parts.iter().find(|p| p.uid == 2).expect("windward probe");
        let leeward = world.vessel.parts.iter().find(|p| p.uid == 3).expect("leeward probe");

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
}
