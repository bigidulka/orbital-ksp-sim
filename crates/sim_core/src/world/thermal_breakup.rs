use super::{FlightEventKind, SimWorld};
use crate::aero::{step_heatshield_ablation, step_part_temperature, AeroForces, ABLATION_THRESHOLD_W_M2};
use crate::atmosphere::AtmoSample;
use glam::DVec3;
use sim_data::PartModule;

/// Analytical lateral aerodynamic bending stress threshold (Pa) for structural breakup.
const STRUCTURAL_BREAK_STRESS_PA: f64 = 52_000.0;
/// Sustained overload duration (seconds) required above `STRUCTURAL_BREAK_STRESS_PA` before snapping.
const STRUCTURAL_BREAK_SUSTAIN_S: f64 = 0.35;

impl SimWorld {
    /// Step heat-shield ablation, per-part convective/radiative thermal integration, and overheat destruction.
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
        if !self.vessel.destroyed
            && (aero.heat_flux_w_m2 > 1.0 || self.aero_state.max_part_temp_k > 310.0)
        {
            let v_air_len = v_surface.length();
            let v_hat_body = if v_air_len > 1e-3 {
                self.vessel.rot.conjugate() * (v_surface / v_air_len)
            } else {
                DVec3::Y
            };
            // Retrograde / heat-shield-first orientation when airflow enters from -Y (v_hat_body.y < -0.25)
            // OR when a heat shield is integrated into the nose (e.g. Starship nose).
            let com_y = self.vessel.mass_props.com_body.y;

            // First check active heat shields facing the airflow so they can ablate and shield parts behind them!
            let mut shield_protection_frac = 0.0_f64;
            let mut shield_y_threshold = f64::NEG_INFINITY;
            let mut shield_blocks_above = true;

            for p in &mut self.vessel.parts {
                let Some(def) = self.catalog.part(&p.part_id) else {
                    continue;
                };
                let is_shield = def
                    .modules
                    .iter()
                    .any(|m| matches!(m, PartModule::HeatShield { .. }));
                if !is_shield || p.ablator_kg <= 1e-6 {
                    continue;
                }
                let at_bottom = p.vessel_pos.y <= com_y + 0.25;
                let facing_airflow = if at_bottom {
                    // Bottom-mounted shield protects during retrograde / blunt reentry (v_hat_body.y < 0.2)
                    v_hat_body.y <= 0.25
                } else {
                    // Nose-mounted integral shield protects during prograde reentry
                    v_hat_body.y >= -0.25
                };
                if facing_airflow && aero.heat_flux_w_m2 > ABLATION_THRESHOLD_W_M2 {
                    let sym = p.symmetry_count.max(1) as f64;
                    let shield_area = def.cross_section_m2 * sym;
                    let (burned_kg, net_flux) =
                        step_heatshield_ablation(p.ablator_kg, aero.heat_flux_w_m2, shield_area, dt);
                    if burned_kg > 0.0 {
                        p.ablator_kg = (p.ablator_kg - burned_kg).max(0.0);
                        let absorbed_frac =
                            (1.0 - net_flux / aero.heat_flux_w_m2.max(1.0)).clamp(0.0, 0.75);
                        if absorbed_frac > shield_protection_frac {
                            shield_protection_frac = absorbed_frac;
                            shield_y_threshold = p.vessel_pos.y;
                            shield_blocks_above = at_bottom;
                        }
                    }
                }
            }

            // Compute leading windward thermal boundary layer amplification:
            // Unshielded exposed parts lack a blunt detached bow shock & phenolic TPS coating,
            // so their local stagnation-edge heating scales up on small nose radii (`probe_octo` etc.).
            for p in &mut self.vessel.parts {
                if let Some(def) = self.catalog.part(&p.part_id) {
                    let mut emiss = 0.65;
                    let mut is_shield = false;
                    for m in &def.modules {
                        if let PartModule::HeatShield { emissivity, .. } = m {
                            emiss = *emissivity;
                            is_shield = true;
                        }
                    }

                    // Determine convective exposure based on airflow direction (prograde vs retrograde)
                    let is_windward = if v_hat_body.y < -0.25 {
                        p.vessel_pos.y <= com_y + 0.1
                    } else {
                        p.vessel_pos.y >= com_y - 0.1
                    };
                    let mut exposure = if is_windward { 1.0 } else { 0.45 };

                    // Active heat-shield ablation absorbs up to 75% of incoming flux on the shield itself
                    // and wakes/protects the capsule stacked directly behind it!
                    if shield_protection_frac > 0.0 {
                        let behind_shield = if shield_blocks_above {
                            p.vessel_pos.y >= shield_y_threshold - 0.05
                        } else {
                            p.vessel_pos.y <= shield_y_threshold + 0.05
                        };
                        if is_shield {
                            exposure *= 1.0 - shield_protection_frac;
                        } else if behind_shield {
                            exposure *= (1.0 - shield_protection_frac) * 0.50;
                        }
                    }

                    // Outer skin thermal mass (~2.5% of dry mass for thin aluminum/composite skins,
                    // heavier carbon-phenolic tile mass on dedicated HeatShields)
                    let thermal_mass = if is_shield {
                        (def.dry_mass_kg * 120.0).max(12_000.0)
                    } else {
                        (def.dry_mass_kg * 22.0).max(2_200.0)
                    };
                    p.temperature_k = step_part_temperature(
                        p.temperature_k,
                        atmo.temperature_k,
                        aero.heat_flux_w_m2 * exposure,
                        emiss,
                        thermal_mass,
                        def.cross_section_m2,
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
