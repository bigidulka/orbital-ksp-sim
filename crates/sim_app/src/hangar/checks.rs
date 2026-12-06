use super::{collect_subtree_preorder, HangarState};
use sim_core::craft::extract_engine_spec;
use sim_core::{analyze_staging, Vessel};
use sim_data::{GameCatalog, PartDef, PartInstance, PartModule};
use std::collections::{BTreeMap, HashMap};

/// Severity level for an automated VAB engineering pre-flight check.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum CheckSeverity {
    Ok,
    Info,
    Warn,
    Error,
}

/// One diagnostic line produced by `HangarState::run_engineering_checks`.
#[derive(Debug, Clone)]
pub struct EngineeringCheck {
    pub severity: CheckSeverity,
    pub code: &'static str,
    pub title: String,
    pub detail: String,
}

impl HangarState {
    // -------------------------------------------------------------------------
    // Engineering Pre-Flight Checklist
    // -------------------------------------------------------------------------

    /// Run comprehensive KSP-grade engineering diagnostics on the current blueprint.
    pub fn run_engineering_checks(&self, catalog: &GameCatalog) -> Vec<EngineeringCheck> {
        let mut checks = Vec::new();
        let g_surf = catalog
            .body(&self.blueprint.target_body_id)
            .or_else(|| catalog.home_body())
            .map(|b| b.surface_gravity_m_s2())
            .unwrap_or(9.81);

        // 1. Command Pod / Probe Core check
        let command_parts: Vec<&str> = self
            .blueprint
            .parts
            .iter()
            .filter_map(|p| {
                let d = catalog.part(&p.part_id)?;
                if d.has_command() {
                    Some(d.name.as_str())
                } else {
                    None
                }
            })
            .collect();
        if command_parts.is_empty() {
            checks.push(EngineeringCheck {
                severity: CheckSeverity::Error,
                code: "NO_COMMAND",
                title: "Missing Command Pod or Probe Core".into(),
                detail: "Add a Command Pod or OCTO-9 Avionics Probe for attitude & SAS control."
                    .into(),
            });
        } else {
            checks.push(EngineeringCheck {
                severity: CheckSeverity::Ok,
                code: "COMMAND_OK",
                title: "Command & SAS Ready".into(),
                detail: format!("Controlled by {}.", command_parts[0]),
            });
        }

        // 2. Engine propellant matching check (per stage)
        let mut stage_engines: BTreeMap<u32, Vec<(&PartInstance, &PartDef)>> = BTreeMap::new();
        let mut stage_resources: BTreeMap<u32, HashMap<String, f64>> = BTreeMap::new();
        for p in &self.blueprint.parts {
            let Some(def) = catalog.part(&p.part_id) else {
                continue;
            };
            if def.is_engine() {
                stage_engines.entry(p.stage_index).or_default().push((p, def));
            }
            let sym = p.symmetry_count.max(1) as f64;
            let fill = p.fuel_fill_ratio.clamp(0.0, 1.0);
            for m in &def.modules {
                if let PartModule::Tank { capacities } = m {
                    for (res_id, &vol) in capacities {
                        if let Some(res) = catalog.resource(res_id) {
                            if res.density_kg_per_m3 > 0.0 && vol * fill > 1e-6 {
                                *stage_resources
                                    .entry(p.stage_index)
                                    .or_default()
                                    .entry(res_id.clone())
                                    .or_insert(0.0) += vol * fill * sym * res.density_kg_per_m3;
                            }
                        }
                    }
                }
            }
        }

        if stage_engines.is_empty() {
            checks.push(EngineeringCheck {
                severity: CheckSeverity::Error,
                code: "NO_ENGINES",
                title: "No Engines Installed".into(),
                detail: "Attach at least one rocket engine or SRB to generate thrust.".into(),
            });
        } else {
            let mut propellant_error = false;
            for (&stage, engines) in &stage_engines {
                let avail = stage_resources.get(&stage);
                for &(inst, def) in engines {
                    let Some((_, _, _, _, _, _, mixture)) = extract_engine_spec(def) else {
                        continue;
                    };
                    let mut missing = Vec::new();
                    for res_id in mixture.keys() {
                        let mass = avail.and_then(|m| m.get(res_id)).copied().unwrap_or(0.0);
                        if mass <= 1e-3 {
                            missing.push(res_id.as_str());
                        }
                    }
                    if !missing.is_empty() {
                        propellant_error = true;
                        checks.push(EngineeringCheck {
                            severity: CheckSeverity::Error,
                            code: "MISSING_PROPELLANT",
                            title: format!("Stage {stage}: {} Missing Fuel", def.name),
                            detail: format!(
                                "Part #{} requires [{}] in Stage {stage}, but no matching fueled tank is assigned to Stage {stage}.",
                                inst.uid,
                                missing.join(", ")
                            ),
                        });
                    }
                }
            }
            if !propellant_error {
                checks.push(EngineeringCheck {
                    severity: CheckSeverity::Ok,
                    code: "PROPELLANT_OK",
                    title: "Propellant Plumbing Verified".into(),
                    detail: "All engines have matching fueled propellant tanks in their stage."
                        .into(),
                });
            }
        }

        // 3. Staging analysis: Launchpad TWR & Total Vacuum Delta-V
        let dv = analyze_staging(&self.blueprint, catalog, g_surf);
        if let Some(first_stage) = dv.stages.first() {
            if first_stage.twr_sl < 1.0 {
                checks.push(EngineeringCheck {
                    severity: CheckSeverity::Error,
                    code: "LOW_TWR",
                    title: format!("Launchpad TWR Too Low ({:.2})", first_stage.twr_sl),
                    detail: "Stage cannot lift off (TWR < 1.0). Add boosters, swap to a stronger engine, or reduce fuel fill.".into(),
                });
            } else if first_stage.twr_sl < 1.15 {
                checks.push(EngineeringCheck {
                    severity: CheckSeverity::Warn,
                    code: "MARGINAL_TWR",
                    title: format!("Marginal Launchpad TWR ({:.2})", first_stage.twr_sl),
                    detail: "Recommended launchpad TWR is >= 1.15 to minimize gravity losses."
                        .into(),
                });
            } else {
                checks.push(EngineeringCheck {
                    severity: CheckSeverity::Ok,
                    code: "TWR_OK",
                    title: format!("Launchpad TWR Nominal ({:.2})", first_stage.twr_sl),
                    detail: format!(
                        "First active stage (S{}) lifts off at {:.0} kN SL thrust.",
                        first_stage.stage_index,
                        first_stage.thrust_sl_n / 1000.0
                    ),
                });
            }
        } else if !stage_engines.is_empty() {
            checks.push(EngineeringCheck {
                severity: CheckSeverity::Error,
                code: "NO_ACTIVE_STAGE",
                title: "No Burnable Propulsion Stage".into(),
                detail: "Check engine/tank staging and fuel fill ratios.".into(),
            });
        }

        // Vacuum Delta-V check (target >= 4500 m/s for generous orbit margin, 3500..4500 tight orbit)
        if dv.total_dv_vac_m_s >= 4500.0 {
            checks.push(EngineeringCheck {
                severity: CheckSeverity::Ok,
                code: "DV_ORBIT_READY",
                title: format!("Orbital Δv Capable ({:.0} m/s vac)", dv.total_dv_vac_m_s),
                detail: format!(
                    "Exceeds 4,500 m/s orbital budget across {} propulsion stage(s).",
                    dv.stages.len()
                ),
            });
        } else if dv.total_dv_vac_m_s >= 3500.0 {
            checks.push(EngineeringCheck {
                severity: CheckSeverity::Info,
                code: "DV_TIGHT_ORBIT",
                title: format!("Tight Orbital Δv ({:.0} m/s vac)", dv.total_dv_vac_m_s),
                detail: "Sufficient for low Terran orbit (~3,500–4,500 m/s), but below the 4,500 m/s recommended margin.".into(),
            });
        } else {
            checks.push(EngineeringCheck {
                severity: CheckSeverity::Warn,
                code: "DV_SUBORBITAL",
                title: format!("Suborbital Δv ({:.0} m/s vac)", dv.total_dv_vac_m_s),
                detail: "Below 4,500 m/s orbital target. Add an upper stage or more propellant for orbit.".into(),
            });
        }

        // 4. Aerodynamic stability: CoP below CoM (vessel +Y is nose up, so CoP.y <= CoM.y is stable!)
        if let Ok(vessel) = Vessel::from_blueprint(&self.blueprint, catalog) {
            let com_y = vessel.mass_props.com_body.y;
            let cop_y = vessel.mass_props.cop_body.y;
            let margin = com_y - cop_y;
            if margin < -0.05 {
                checks.push(EngineeringCheck {
                    severity: CheckSeverity::Warn,
                    code: "AERO_UNSTABLE",
                    title: "Aerodynamically Unstable (CoP Above CoM)".into(),
                    detail: format!(
                        "CoP ({cop_y:+.2}m) is {:.2}m above CoM ({com_y:+.2}m). Add radial fins near the base!",
                        -margin
                    ),
                });
            } else {
                checks.push(EngineeringCheck {
                    severity: CheckSeverity::Ok,
                    code: "AERO_STABLE",
                    title: "Aerodynamically Stable".into(),
                    detail: format!(
                        "CoP ({cop_y:+.2}m) sits {:.2}m aft of CoM ({com_y:+.2}m).",
                        margin.max(0.0)
                    ),
                });
            }
        }

        // 5. Decoupler & stage ordering anomalies
        let mut children_map: HashMap<u64, Vec<u64>> = HashMap::new();
        for p in &self.blueprint.parts {
            if let Some(pid) = p.parent_uid {
                children_map.entry(pid).or_default().push(p.uid);
            }
        }
        let by_uid: HashMap<u64, &PartInstance> =
            self.blueprint.parts.iter().map(|p| (p.uid, p)).collect();

        for p in &self.blueprint.parts {
            let Some(def) = catalog.part(&p.part_id) else {
                continue;
            };
            if !def.is_decoupler() {
                continue;
            }
            let has_children = children_map
                .get(&p.uid)
                .map(|c| !c.is_empty())
                .unwrap_or(false);
            if !has_children {
                checks.push(EngineeringCheck {
                    severity: CheckSeverity::Warn,
                    code: "UNUSED_DECOUPLER",
                    title: format!("Unused Decoupler #{} ({})", p.uid, def.name),
                    detail: "Nothing is attached beneath this decoupler.".into(),
                });
                continue;
            }

            // Warn if any child engine below this decoupler has stage_index <= decoupler.stage_index
            // (meaning the decoupler would jettison the engine BEFORE or AT the same time it fires!)
            let subtree = collect_subtree_preorder(&self.blueprint, p.uid);
            for &sub_uid in subtree.iter().skip(1) {
                let Some(sub_inst) = by_uid.get(&sub_uid) else {
                    continue;
                };
                let Some(sub_def) = catalog.part(&sub_inst.part_id) else {
                    continue;
                };
                if sub_def.is_engine() && sub_inst.stage_index <= p.stage_index {
                    checks.push(EngineeringCheck {
                        severity: CheckSeverity::Warn,
                        code: "STAGE_ORDER_CONFLICT",
                        title: format!(
                            "Staging Order Conflict: Decoupler #{} vs Engine #{}",
                            p.uid, sub_uid
                        ),
                        detail: format!(
                            "Decoupler #{} (S{}) fires before or with lower engine {} (S{}). Run Auto-Stage or increase lower engine stage!",
                            p.uid, p.stage_index, sub_def.name, sub_inst.stage_index
                        ),
                    });
                }
            }
        }

        checks
    }

    // -------------------------------------------------------------------------
    // Catalog search helper
    // -------------------------------------------------------------------------

    /// Filter catalog parts by `selected_category` and `search_query` (case-insensitive substring
    /// match across name, id, and description; when `search_query` is non-empty, searches all
    /// categories so users can jump straight to any part!).
    pub fn filtered_catalog_parts<'a>(&self, catalog: &'a GameCatalog) -> Vec<&'a PartDef> {
        let q = self.search_query.trim().to_ascii_lowercase();
        catalog
            .parts
            .values()
            .filter(|part| {
                if q.is_empty() {
                    part.category == self.selected_category
                } else {
                    part.name.to_ascii_lowercase().contains(&q)
                        || part.id.to_ascii_lowercase().contains(&q)
                        || part.description.to_ascii_lowercase().contains(&q)
                }
            })
            .collect()
    }
}
