use crate::craft::extract_engine_spec;
use crate::G0;
use sim_data::{GameCatalog, PartModule, VesselBlueprint};
use std::collections::{BTreeMap, HashMap, HashSet};

/// Engineering metrics for one stage in the staging sequence.
#[derive(Debug, Clone)]
pub struct StageDeltaV {
    pub stage_index: u32,
    pub wet_mass_kg: f64,
    pub dry_mass_kg: f64,
    pub propellant_kg: f64,
    pub thrust_sl_n: f64,
    pub thrust_vac_n: f64,
    pub isp_sl_s: f64,
    pub isp_vac_s: f64,
    pub twr_sl: f64,
    pub twr_vac: f64,
    pub dv_sl_m_s: f64,
    pub dv_vac_m_s: f64,
    pub burn_time_s: f64,
}

/// Complete Hangar / Flight engineering breakdown of a vessel blueprint.
#[derive(Debug, Clone, Default)]
pub struct VesselDeltaVSummary {
    pub stages: Vec<StageDeltaV>,
    pub total_dv_sl_m_s: f64,
    pub total_dv_vac_m_s: f64,
    pub total_wet_mass_kg: f64,
    pub total_dry_mass_kg: f64,
    pub total_propellant_kg: f64,
}

/// Compute stage-by-stage Tsiolkovsky Delta-V (SL & Vac), TWR, and burn time for any blueprint.
/// Accurately accounts for decoupler mass drop when transitioning from stage `s` to `s - 1`.
pub fn analyze_staging(
    blueprint: &VesselBlueprint,
    catalog: &GameCatalog,
    surface_gravity_m_s2: f64,
) -> VesselDeltaVSummary {
    let g_surf = surface_gravity_m_s2.max(0.01);
    let max_stage = blueprint.max_stage();

    // Parent -> children adjacency to determine what each decoupler drops
    let mut children_map: HashMap<u64, Vec<u64>> = HashMap::new();
    for p in &blueprint.parts {
        if let Some(pid) = p.parent_uid {
            children_map.entry(pid).or_default().push(p.uid);
        }
    }

    // Track which part UIDs are still attached as we burn from max_stage down to 0
    let mut attached: HashSet<u64> = blueprint.parts.iter().map(|p| p.uid).collect();
    let mut total_wet = 0.0;
    let mut total_dry = 0.0;
    let mut total_prop = 0.0;

    // Precompute per-part dry & prop mass
    let mut part_dry: HashMap<u64, f64> = HashMap::new();
    let mut part_prop: HashMap<u64, f64> = HashMap::new();
    for p in &blueprint.parts {
        if let Some(def) = catalog.part(&p.part_id) {
            let sym = p.symmetry_count.max(1) as f64;
            let scale = p.scale_for(def);
            let dry = def.dry_mass_kg * scale.dry_mass() * sym;
            let prop =
                catalog.part_propellant_mass_kg(def, p.fuel_fill_ratio) * scale.volume() * sym;
            part_dry.insert(p.uid, dry);
            part_prop.insert(p.uid, prop);
            total_wet += dry + prop;
            total_dry += dry;
            total_prop += prop;
        }
    }

    let mut stage_prop_remaining: BTreeMap<u64, f64> = part_prop.iter().map(|(&k, &v)| (k, v)).collect();
    let mut stages = Vec::new();
    let mut total_dv_sl = 0.0;
    let mut total_dv_vac = 0.0;

    for s in (0..=max_stage).rev() {
        // First fire any decouplers assigned to stage `s` (KSP pattern: decouple previous spent stage
        // and ignite current stage simultaneously).
        let mut to_drop = HashSet::new();
        for p in &blueprint.parts {
            if p.stage_index == s && attached.contains(&p.uid) {
                if let Some(def) = catalog.part(&p.part_id) {
                    if def.is_decoupler() {
                        let mut stack = vec![p.uid];
                        while let Some(u) = stack.pop() {
                            if to_drop.insert(u) {
                                if let Some(ch) = children_map.get(&u) {
                                    stack.extend(ch.iter().copied());
                                }
                            }
                        }
                    }
                }
            }
        }
        for u in to_drop {
            attached.remove(&u);
        }

        // Sum thrust & mass flow of engines assigned to stage `s` that remain attached
        let mut thrust_sl = 0.0;
        let mut thrust_vac = 0.0;
        let mut mdot_vac_sum = 0.0;
        let mut stage_prop_kg = 0.0;
        let mut required_props: HashSet<String> = HashSet::new();

        for p in &blueprint.parts {
            if !attached.contains(&p.uid) || p.stage_index != s {
                continue;
            }
            if let Some(def) = catalog.part(&p.part_id) {
                let sym = p.symmetry_count.max(1) as f64;
                if let Some((f_vac, f_sl, isp_vac, _isp_sl, _, _, mixture)) = extract_engine_spec(def) {
                    thrust_vac += f_vac * sym;
                    thrust_sl += f_sl * sym;
                    mdot_vac_sum += (f_vac * sym) / (isp_vac * G0);
                    for res_id in mixture.keys() {
                        required_props.insert(res_id.clone());
                    }
                }
            }
        }

        if thrust_vac > 0.0 && !required_props.is_empty() {
            // Check how much of each stage tank's mass matches the engine's required propellant
            // (and remember we can't burn more than the available mixture ratio allows!)
            let mut stage_prop_by_res: BTreeMap<String, f64> = BTreeMap::new();
            for p in &blueprint.parts {
                if !attached.contains(&p.uid) || p.stage_index != s {
                    continue;
                }
                if let Some(def) = catalog.part(&p.part_id) {
                    let sym = p.symmetry_count.max(1) as f64;
                    let fill = p.fuel_fill_ratio.clamp(0.0, 1.0) * p.scale_for(def).volume();
                    for m in &def.modules {
                        if let PartModule::Tank { capacities } = m {
                            for (res_id, &vol) in capacities {
                                if required_props.contains(res_id) {
                                    if let Some(res) = catalog.resource(res_id) {
                                        *stage_prop_by_res.entry(res_id.clone()).or_insert(0.0) +=
                                            vol * fill * sym * res.density_kg_per_m3;
                                    }
                                }
                            }
                        }
                    }
                }
            }
            stage_prop_kg = stage_prop_by_res.values().sum();
        }

        let mut wet_mass = 0.0;
        for &u in &attached {
            wet_mass += part_dry.get(&u).copied().unwrap_or(0.0);
            wet_mass += stage_prop_remaining.get(&u).copied().unwrap_or(0.0);
        }

        if thrust_vac > 0.0 && stage_prop_kg > 1e-3 && mdot_vac_sum > 1e-9 {
            // Only subtract mass that is ACTUALLY present in wet_mass (stage_prop_kg is already clamped)
            let dry_mass = (wet_mass - stage_prop_kg).max(1.0);
            let isp_vac = thrust_vac / (mdot_vac_sum * G0);
            let isp_sl = thrust_sl / (mdot_vac_sum * G0);
            let ln_mr = (wet_mass / dry_mass).max(1.0).ln();
            let dv_vac = isp_vac * G0 * ln_mr;
            let dv_sl = isp_sl * G0 * ln_mr;
            let twr_sl = thrust_sl / (wet_mass * g_surf);
            let twr_vac = thrust_vac / (wet_mass * g_surf);
            let burn_time_s = stage_prop_kg / mdot_vac_sum;

            total_dv_vac += dv_vac;
            total_dv_sl += dv_sl;

            stages.push(StageDeltaV {
                stage_index: s,
                wet_mass_kg: wet_mass,
                dry_mass_kg: dry_mass,
                propellant_kg: stage_prop_kg,
                thrust_sl_n: thrust_sl,
                thrust_vac_n: thrust_vac,
                isp_sl_s: isp_sl,
                isp_vac_s: isp_vac,
                twr_sl,
                twr_vac,
                dv_sl_m_s: dv_sl,
                dv_vac_m_s: dv_vac,
                burn_time_s,
            });

            // Mark stage tanks empty for subsequent upper-stage analysis
            for p in &blueprint.parts {
                if p.stage_index == s && attached.contains(&p.uid) {
                    stage_prop_remaining.insert(p.uid, 0.0);
                }
            }
        }
    }

    VesselDeltaVSummary {
        stages,
        total_dv_sl_m_s: total_dv_sl,
        total_dv_vac_m_s: total_dv_vac,
        total_wet_mass_kg: total_wet,
        total_dry_mass_kg: total_dry,
        total_propellant_kg: total_prop,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::craft::set_tank_scale;
    use crate::SimWorld;
    use std::path::PathBuf;

    #[test]
    fn scaled_tank_staging_matches_runtime_vessel_mass_and_flight_dv() {
        let data_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../data");
        let catalog = GameCatalog::load_from_dir(data_dir).expect("load catalog");
        let mut bp = catalog.vessels.get("orbital_starter").expect("starter").clone();
        let base = analyze_staging(&bp, &catalog, 9.81);
        for (uid, r, h) in [(7, 1.5, 2.0), (4, 0.8, 1.4)] {
            assert!(set_tank_scale(&mut bp, uid, r, h, &catalog));
        }
        let scaled = analyze_staging(&bp, &catalog, 9.81);
        assert!(scaled.stages[0].propellant_kg > 4.4 * base.stages[0].propellant_kg);
        assert!(scaled.total_dv_vac_m_s > base.total_dv_vac_m_s * 1.15);

        let world = SimWorld::new_on_launchpad(catalog.clone(), &bp).expect("launch");
        let mp = world.vessel.mass_props;
        assert!((scaled.total_wet_mass_kg - mp.total_mass_kg).abs() < 1e-6);
        assert!((scaled.total_dry_mass_kg - mp.dry_mass_kg).abs() < 1e-6);
        let flight_dv = world.remaining_vessel_dv_vac();
        assert!(
            (flight_dv - scaled.total_dv_vac_m_s).abs() < 1.0,
            "flight {flight_dv:.1} vs VAB {:.1} m/s",
            scaled.total_dv_vac_m_s
        );
    }
}
