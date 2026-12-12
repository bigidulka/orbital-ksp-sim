//! Optional local environment for the active craft. World coordinates are inertial.
//! Uses mission time for weather, so a save/reload does not change the gust phase.
use super::SimWorld;
use crate::{AeroForces, AtmoSample, STEFAN_BOLTZMANN};
use glam::{DQuat, DVec3};
use sim_data::{PartModule, ShapeKind};
use std::f64::consts::PI;

/// Attached flow up to ~15 degrees, blending into separated flow over the next 15.
/// Squared sine drag also damps broadside motion when lift goes to zero.
fn section(alpha: f64, lift_slope: f64, drag: f64) -> (f64, f64) {
    let a = (alpha + PI / 2.0).rem_euclid(PI) - PI / 2.0;
    let x = ((a.abs().to_degrees() - 15.0) / 15.0).clamp(0.0, 1.0);
    let stalled = x * x * (3.0 - 2.0 * x);
    let cl =
        lift_slope * (a.clamp(-0.262, 0.262) * (1.0 - stalled) + 0.085 * (2.0 * a).sin() * stalled);
    let cd = drag.max(0.0) * cl * cl + 1.4 * stalled * a.sin().powi(2);
    (cl, cd)
}

/// Exact exchange over one joint of two thermal masses. This never overshoots,
/// even on a long warp step, and leaves the combined energy unchanged.
fn exchange(t1: f64, t2: f64, c1: f64, c2: f64, conductance: f64, dt: f64) -> f64 {
    let reduced = c1 * c2 / (c1 + c2);
    (t1 - t2) * reduced * (-(-conductance * dt / reduced).exp_m1())
}

impl SimWorld {
    /// Tangent wind in the inertial frame, excluding rigid atmospheric rotation.
    pub fn wind_velocity(&self, atmo: AtmoSample) -> DVec3 {
        if !self.physics.wind || atmo.density_kg_m3 <= 1e-10 {
            return DVec3::ZERO;
        }
        let Some(profile) = self.body().atmosphere.as_ref() else {
            return DVec3::ZERO;
        };
        let up = self.vessel.pos.normalize_or(DVec3::X);
        let east = DVec3::Y.cross(up);
        let north = up.cross(east);
        let altitude = (self.vessel.pos.length() - self.body().radius_m).max(0.0);
        let h = altitude / profile.scale_height_m.max(1.0);
        let top = (1.0 - altitude / profile.max_altitude_m.max(1.0)).clamp(0.0, 1.0);
        let local = DQuat::from_rotation_y(-self.planet_rotation_rad()) * up;
        let phase = local.dot(DVec3::new(4.0, 7.0, -3.0)) + h * 0.8;
        let t = self.mission_time_s;
        let gust = (0.45 * t + phase).sin() + 0.35 * (2.15 * t - 2.0 * phase).cos();
        let jet = 18.0 * (-((h - 1.6) / 0.82).powi(2)).exp();
        let zonal = 3.0 + jet + 1.8 * gust;
        let meridional = 3.4 * (phase + 0.07 * t).sin() + 0.8 * gust;
        (east * zonal + north * meridional) * (top * 5.0).min(1.0)
    }

    /// This replaces the lumped lift and fin-control terms. The hull and chute
    /// retain their normal force and drag in compute_aero_forces_full.
    pub(super) fn apply_wing_forces(
        &self,
        atmo: AtmoSample,
        velocity: DVec3,
        command: DVec3,
        aero: &mut AeroForces,
    ) {
        if !self.physics.advanced_aero || atmo.density_kg_m3 <= 1e-10 || self.vessel.destroyed {
            return;
        }
        let craft = &self.vessel;
        let air = craft.rot.conjugate() * velocity;
        let mut total = DVec3::ZERO;
        for p in &craft.parts {
            let Some(def) = self.catalog.part(&p.part_id) else {
                continue;
            };
            if def.dimensions.kind != ShapeKind::Fin {
                continue;
            }
            for module in &def.modules {
                let PartModule::AeroSurface {
                    lift_coeff,
                    drag_coeff,
                    control_authority,
                } = module
                else {
                    continue;
                };
                for (i, (center, axes)) in super::contact::part_copies(p).enumerate() {
                    // Local dynamic pressure in the wake. Even in deep shadow a small
                    // residual cross-flow remains for the lifting surface.
                    let exposed = p
                        .flow_exposure
                        .get(i)
                        .copied()
                        .unwrap_or(p.windward_exposure);
                    let pressure_ratio = 0.12 + 0.88 * f64::from(exposed.clamp(0., 1.));
                    let span = axes * DVec3::X;
                    let chord = axes * DVec3::Y;
                    let normal = axes * DVec3::Z;
                    let lever = center + span * (0.42 * p.dimensions(def).max_radius())
                        - craft.mass_props.com_body;
                    let local = air + craft.ang_vel.cross(lever);
                    // Ignore flow along the span when evaluating the section.
                    let flow = local - span * local.dot(span);
                    let speed2 = flow.length_squared();
                    if speed2 < 1e-6 {
                        continue;
                    }
                    let direction = flow / speed2.sqrt();
                    let lift_axis = span.cross(direction);
                    let incidence = (-flow.dot(normal)).atan2(flow.dot(chord));
                    let control = lever
                        .cross(lift_axis)
                        .normalize_or_zero()
                        .dot(command)
                        .clamp(-1.0, 1.0);
                    let alpha = incidence + 0.38 * control * (*control_authority).clamp(0.0, 1.0);
                    let (cl, cd) = section(alpha, *lift_coeff, *drag_coeff);
                    let force = (lift_axis * cl - direction * cd)
                        * (0.5
                            * atmo.density_kg_m3
                            * speed2
                            * p.cross_section_m2(def)
                            * pressure_ratio);
                    total += force;
                    aero.torque_body += lever.cross(force);
                }
            }
        }
        aero.force_world += craft.rot * total;
    }

    /// Exchange heat along real attachment links, radiate from installed fins
    /// and evaporate cryogens. Existing re-entry skin heating remains separate.
    pub(super) fn step_environment_heat(&mut self, atmo: AtmoSample, dt: f64) {
        if !self.physics.thermal || self.vessel.destroyed || !dt.is_finite() || dt <= 0.0 {
            return;
        }
        let ambient = if atmo.density_kg_m3 > 1e-5 {
            atmo.temperature_k.max(3.0)
        } else {
            3.0
        };
        let sunlight = if self.power_state.in_eclipse {
            0.0
        } else {
            1.0
        };
        let skin_cooling_active = self.effective_warp_mode() == super::WarpMode::Physics
            && (self.aero_state.max_part_temp_k > 310.0 || self.aero_state.heat_flux_w_m2 > 1.0);
        let parts = &mut self.vessel.parts;
        let sorted = parts.windows(2).all(|pair| pair[0].uid < pair[1].uid);
        for i in 0..parts.len() {
            let Some(parent) = parts[i].parent_uid else {
                continue;
            };
            let j = if sorted {
                parts.binary_search_by_key(&parent, |p| p.uid).ok()
            } else {
                parts.iter().position(|p| p.uid == parent)
            };
            let Some(j) = j else {
                continue;
            };
            let (a, b) = (&parts[i], &parts[j]);
            let (Some(da), Some(db)) =
                (self.catalog.part(&a.part_id), self.catalog.part(&b.part_id))
            else {
                continue;
            };
            let ca = a.group_dry_mass_kg(da).max(1.0) * 780.0;
            let cb = b.group_dry_mass_kg(db).max(1.0) * 780.0;
            let cooling = a.part_id.starts_with("radiator_") || b.part_id.starts_with("radiator_");
            let g = if cooling { 360.0 } else { 26.0 };
            let heat = exchange(
                a.temperature_k,
                b.temperature_k,
                ca,
                cb,
                g * f64::from(a.symmetry_count.max(1)),
                dt,
            );
            parts[i].temperature_k -= heat / ca;
            parts[j].temperature_k += heat / cb;
        }
        let mut mass_changed = false;
        for part in parts.iter_mut() {
            let Some(def) = self.catalog.part(&part.part_id) else {
                continue;
            };
            let capacity = 780.0 * part.group_dry_mass_kg(def).max(1.0);
            let count = f64::from(part.symmetry_count.max(1));
            let section_area = part.cross_section_m2(def) * count;
            let radiator = part.part_id.starts_with("radiator_");
            let temp = part.temperature_k.clamp(3.0, 6000.0);
            // Extra surface on radiators. The normal skin already cools in
            // step_thermal_and_overheat, so its radiation isn't charged here twice.
            let surface = section_area * if radiator { 16.0 } else { 1.0 };
            let solar_w = section_area * sunlight * if radiator { 44.0 } else { 95.0 };
            let waste_w = if part.engine_active {
                part.current_throttle * count * 1600.0
            } else {
                0.0
            };
            let loss_w_k = if radiator {
                0.88 * STEFAN_BOLTZMANN
                    * surface
                    * (temp + ambient)
                    * (temp * temp + ambient * ambient)
            } else if !skin_cooling_active {
                let sink = ambient.max(185.0);
                0.65 * STEFAN_BOLTZMANN * surface * (temp + sink) * (temp * temp + sink * sink)
            } else {
                0.0
            };
            let sink = if radiator {
                ambient
            } else {
                ambient.max(185.0)
            };
            let lambda = loss_w_k * dt / capacity;
            let heat_w = solar_w + waste_w;
            let change = (heat_w + loss_w_k * (sink - temp)) * dt / capacity / (1.0 + lambda);
            part.temperature_k = (temp + change).clamp(3.0, 6000.0);
            // A covered tank boils off a small fraction of its contents per day.
            // Account for heat of vaporization and bound long time-warp steps.
            for (resource, boiling_k, day_fraction, latent_j_kg) in [
                ("lh2", 20.3, 0.035, 446_000.),
                ("ch4", 111.7, 0.006, 510_000.),
                ("lox", 90.2, 0.004, 213_000.),
            ] {
                let Some(volume) = part.resources_m3.get_mut(resource) else {
                    continue;
                };
                if *volume <= 0.0 || part.temperature_k <= boiling_k {
                    continue;
                }
                let Some(res) = self.catalog.resource(resource) else {
                    continue;
                };
                let excess = part.temperature_k - boiling_k;
                let rate = day_fraction * excess / (288.15 - boiling_k) / 86400.0;
                let requested = *volume * (-(-rate * dt).exp_m1());
                let latent_j_m3 = latent_j_kg * res.density_kg_per_m3.max(1.0);
                let lost = requested.min(capacity * excess / latent_j_m3);
                *volume -= lost;
                part.temperature_k -= lost * latent_j_m3 / capacity;
                mass_changed |= lost > 0.0;
            }
        }
        if mass_changed {
            self.vessel.recompute_mass_properties(&self.catalog);
            self.vessel.recompute_mass_and_inertia_fast(&self.catalog);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use sim_data::GameCatalog;
    fn starter() -> SimWorld {
        let catalog = GameCatalog::load_from_dir(
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data"),
        )
        .unwrap();
        let bp = catalog.vessels["orbital_starter"].clone();
        SimWorld::new_on_launchpad(catalog, &bp).unwrap()
    }
    #[test]
    fn gusts_are_tangent_deterministic_and_vanish_in_vacuum() {
        let mut world = starter();
        let air = world.last_atmo;
        assert_eq!(world.wind_velocity(air), DVec3::ZERO);
        world.physics.wind = true;
        let v = world.wind_velocity(air);
        assert!(v.length() > 0.0 && v.dot(world.vessel.pos.normalize()).abs() < 1e-10);
        assert_eq!(v, world.wind_velocity(air));
        world.mission_time_s += 7.0;
        assert!((v - world.wind_velocity(air)).length() > 1e-4);
        assert_eq!(world.wind_velocity(AtmoSample::default()), DVec3::ZERO);
    }

    #[test]
    fn control_surfaces_restore_and_stall() {
        let peak = section(15.0_f64.to_radians(), 3.0, 0.12);
        let stalled = section(40.0_f64.to_radians(), 3.0, 0.12);
        assert!(stalled.0 < peak.0 && stalled.1 > peak.1);
        let mut world = starter();
        let mut aero = AeroForces::default();
        let v = world.vessel.rot * DVec3::new(0.0, 85.0, 7.0);
        world.apply_wing_forces(world.last_atmo, v, DVec3::ZERO, &mut aero);
        assert_eq!(aero.force_world, DVec3::ZERO);
        world.physics.advanced_aero = true;
        world.apply_wing_forces(world.last_atmo, v, DVec3::ZERO, &mut aero);
        let local = world.vessel.rot.conjugate() * aero.force_world;
        assert!(local.z < 0.0);
        assert!(aero.force_world.dot(v) < 0.0);
        assert!(aero.torque_body.x > 0.0);
        let mut clear = AeroForces::default();
        for part in &mut world.vessel.parts {
            part.flow_exposure = [1.; 8];
        }
        world.apply_wing_forces(world.last_atmo, v, DVec3::ZERO, &mut clear);
        assert!(clear.force_world.length() > aero.force_world.length() * 5.);
        assert!(clear.torque_body.x > aero.torque_body.x * 5.);
        let mut controlled = AeroForces::default();
        world.apply_wing_forces(
            world.last_atmo,
            world.vessel.rot * DVec3::Y * 85.0,
            DVec3::Y,
            &mut controlled,
        );
        assert!(controlled.torque_body.y > 0.0);
        let mut vacuum = AeroForces::default();
        world.apply_wing_forces(AtmoSample::default(), v, DVec3::Y, &mut vacuum);
        assert_eq!(vacuum.force_world, DVec3::ZERO);
        assert_eq!(vacuum.torque_body, DVec3::ZERO);
    }

    #[test]
    fn joint_exchange_conserves_energy_even_at_high_warp() {
        let q = exchange(700., 200., 2000., 8000., 180., 1e6);
        let a = 700. - q / 2000.;
        let b = 200. + q / 8000.;
        assert!((a - b).abs() < 1e-8);
        assert!((a * 2000. + b * 8000. - 3_000_000.).abs() < 1e-6);
    }

    #[test]
    fn parked_craft_loses_cryogens_but_keeps_storable_fuel() {
        let mut world = starter();
        let before = world.vessel.mass_props.total_mass_kg;
        let tank = |world: &SimWorld, id: &str| {
            world
                .vessel
                .parts
                .iter()
                .find(|p| p.uid == 7)
                .unwrap()
                .resources_m3[id]
        };
        let lox = tank(&world, "lox");
        let rp1 = tank(&world, "rp1");
        world.step_environment_heat(world.last_atmo, 86400.);
        assert_eq!(tank(&world, "lox"), lox);
        world.physics.thermal = true;
        world.step_environment_heat(world.last_atmo, 86400.);
        let remaining = tank(&world, "lox");
        assert!(remaining > 0.0 && remaining < lox);
        assert_eq!(tank(&world, "rp1"), rp1);
        assert!(world.vessel.mass_props.total_mass_kg < before);
        assert!(world
            .vessel
            .parts
            .iter()
            .all(|p| p.temperature_k.is_finite() && p.temperature_k > 0.0));
    }

    #[test]
    fn installed_radiator_draws_heat_from_parent_and_rejects_it() {
        let mut world = starter();
        world.physics.thermal = true;
        world.power_state.in_eclipse = true;
        world.vessel.parts.truncate(2);
        world.vessel.parts[0].temperature_k = 550.0;
        world.vessel.parts[1].part_id = "radiator_large".to_string();
        world.vessel.parts[1].temperature_k = 300.0;
        world.step_environment_heat(AtmoSample::default(), 1.0);
        assert!(world.vessel.parts[0].temperature_k < 550.0);
        assert!(world.vessel.parts[1].temperature_k > 300.0);
        world.vessel.parts.remove(0);
        let warm = world.vessel.parts[0].temperature_k;
        world.step_environment_heat(AtmoSample::default(), 120.0);
        assert!(world.vessel.parts[0].temperature_k < warm);
    }
}
