//! Career progression engine: Science experiments, progressive Contracts,
//! 6-tier Tech Tree part gating, Surface Flags, and atomic TOML persistence.
//!
//! Defaults to [`CareerMode::Sandbox`] so players can build freely, while allowing
//! seamless toggling to [`CareerMode::Career`] in Settings/VAB.

use serde::{Deserialize, Serialize};
use sim_data::BodyDef;
use std::fs;
use std::path::{Path, PathBuf};

/// Top-level gameplay progression mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum CareerMode {
    #[default]
    Sandbox,
    Career,
}

/// Flight / surface situation used to categorize and score science experiments.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ScienceSituation {
    Landed,
    Splashed,
    FlyingLow,
    FlyingHigh,
    SpaceLow,
    SpaceHigh,
}

impl ScienceSituation {
    /// Human-readable display label for HUD/science log entries.
    pub fn label(self) -> &'static str {
        match self {
            ScienceSituation::Landed => "Landed",
            ScienceSituation::Splashed => "Splashed",
            ScienceSituation::FlyingLow => "Flying Low",
            ScienceSituation::FlyingHigh => "Flying High",
            ScienceSituation::SpaceLow => "Low Space",
            ScienceSituation::SpaceHigh => "High Space",
        }
    }

    /// Canonical lowercase key suffix used for deduplicating science reports.
    pub fn key_str(self) -> &'static str {
        match self {
            ScienceSituation::Landed => "landed",
            ScienceSituation::Splashed => "splashed",
            ScienceSituation::FlyingLow => "flying_low",
            ScienceSituation::FlyingHigh => "flying_high",
            ScienceSituation::SpaceLow => "space_low",
            ScienceSituation::SpaceHigh => "space_high",
        }
    }
}

/// Classify a vessel's current [`ScienceSituation`] relative to `body`.
pub fn classify_situation(
    body: &BodyDef,
    alt_m: f64,
    landed: bool,
    splashed: bool,
) -> ScienceSituation {
    if splashed {
        return ScienceSituation::Splashed;
    }
    if landed {
        return ScienceSituation::Landed;
    }

    let alt = if alt_m.is_finite() { alt_m.max(0.0) } else { 0.0 };
    let atmo_top = body
        .atmosphere
        .as_ref()
        .map(|a| a.max_altitude_m.max(0.0))
        .unwrap_or(0.0);

    if atmo_top > 0.0 && alt < atmo_top {
        return if alt < atmo_top * 0.25 {
            ScienceSituation::FlyingLow
        } else {
            ScienceSituation::FlyingHigh
        };
    }

    let space_high_threshold_m = (body.radius_m * 0.5).max(atmo_top * 2.5);
    if alt < space_high_threshold_m {
        ScienceSituation::SpaceLow
    } else {
        ScienceSituation::SpaceHigh
    }
}

/// Science value multiplier for each [`ScienceSituation`].
pub fn situation_multiplier(sit: ScienceSituation) -> f64 {
    match sit {
        ScienceSituation::Landed => 1.5,
        ScienceSituation::Splashed => 1.3,
        ScienceSituation::FlyingLow => 1.0,
        ScienceSituation::FlyingHigh => 1.2,
        ScienceSituation::SpaceLow => 1.4,
        ScienceSituation::SpaceHigh => 1.8,
    }
}

/// Science value multiplier for each celestial body in `solar_lite.toml`.
pub fn body_science_multiplier(body_id: &str) -> f64 {
    match body_id {
        "terran" => 1.0,
        "selene" => 3.5,
        "glacies" => 4.5,
        "ares" => 6.5,
        "deimos" => 7.0,
        "cythera" => 8.0,
        "pyros" => 9.0,
        "jovian" => 10.0,
        "thalassa" => 12.0,
        "cryon" => 11.0,
        "sol" => 14.0,
        _ => 2.0,
    }
}

/// A unique completed science measurement recorded for `(body, situation, experiment_id)`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ScienceReport {
    pub key: String,
    pub title: String,
    pub body_id: String,
    pub situation: ScienceSituation,
    pub experiment_id: String,
    pub science_earned: f64,
}

/// Milestone contract awarding Funds and Science on first completion.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Contract {
    pub id: String,
    pub title: String,
    pub description: String,
    pub reward_funds: f64,
    pub reward_science: f64,
    pub completed: bool,
}

/// Tech tree node unlocking a curated set of parts in [`CareerMode::Career`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TechNode {
    pub id: String,
    pub title: String,
    pub tier: u8,
    pub cost_science: f64,
    pub unlocked: bool,
    pub part_ids: Vec<String>,
}

/// Persistent surface flag planted on a celestial body in body-fixed unit direction coordinates.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SurfaceFlag {
    pub id: u64,
    pub body_id: String,
    pub body_fixed_dir: [f64; 3],
    pub altitude_m: f64,
    pub title: String,
    pub mission_time_s: f64,
}

fn default_next_flag_id() -> u64 {
    1
}

/// Complete persistent Career/Sandbox progression state.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CareerState {
    #[serde(default)]
    pub mode: CareerMode,
    #[serde(default)]
    pub science_points: f64,
    #[serde(default)]
    pub funds: f64,
    #[serde(default)]
    pub completed_reports: Vec<ScienceReport>,
    #[serde(default)]
    pub contracts: Vec<Contract>,
    #[serde(default)]
    pub tech_tree: Vec<TechNode>,
    #[serde(default)]
    pub flags: Vec<SurfaceFlag>,
    #[serde(default = "default_next_flag_id")]
    pub next_flag_id: u64,
}

impl Default for CareerState {
    fn default() -> Self {
        Self::new_default()
    }
}

impl CareerState {
    /// Construct a fresh progression state in [`CareerMode::Sandbox`] with 8 progressive
    /// contracts, a 6-tier tech tree (Tier 0 Starter unlocked), and starting funds.
    pub fn new_default() -> Self {
        Self {
            mode: CareerMode::Sandbox,
            science_points: 0.0,
            funds: 50_000.0,
            completed_reports: Vec::new(),
            contracts: default_contracts(),
            tech_tree: default_tech_tree(),
            flags: Vec::new(),
            next_flag_id: 1,
        }
    }

    /// Check whether `part_id` is available for VAB construction.
    /// Always returns `true` in [`CareerMode::Sandbox`].
    pub fn is_part_unlocked(&self, part_id: &str) -> bool {
        if self.mode == CareerMode::Sandbox {
            return true;
        }
        let mut found_in_tree = false;
        for node in &self.tech_tree {
            if node.part_ids.iter().any(|p| p == part_id) {
                found_in_tree = true;
                if node.unlocked {
                    return true;
                }
            }
        }
        !found_in_tree
    }

    /// Spend accumulated science points to unlock tech node `node_id`.
    /// Requires the previous tier (`tier - 1`) to be unlocked when `tier > 0`.
    pub fn unlock_tech(&mut self, node_id: &str) -> Result<String, String> {
        let idx = self
            .tech_tree
            .iter()
            .position(|n| n.id == node_id)
            .ok_or_else(|| format!("Unknown tech node '{node_id}'"))?;
        if self.tech_tree[idx].unlocked {
            return Err(format!("Tech node '{}' is already unlocked", self.tech_tree[idx].title));
        }

        let target_tier = self.tech_tree[idx].tier;
        if target_tier > 0 && !self.tech_tree.iter().any(|n| n.tier == target_tier - 1 && n.unlocked)
        {
            return Err(format!(
                "Unlock Tier {} before researching '{}'",
                target_tier - 1,
                self.tech_tree[idx].title
            ));
        }

        let cost = self.tech_tree[idx].cost_science;
        if self.science_points + 1e-6 < cost {
            return Err(format!(
                "Insufficient Science for '{}': need {:.1}, have {:.1}",
                self.tech_tree[idx].title, cost, self.science_points
            ));
        }
        self.science_points = (self.science_points - cost).max(0.0);
        self.tech_tree[idx].unlocked = true;
        Ok(self.tech_tree[idx].title.clone())
    }

    /// Run a science experiment at the vessel's current location.
    /// Returns `None` if already collected for `(body.id, situation, experiment_id)`.
    pub fn run_experiment(
        &mut self,
        body: &BodyDef,
        alt_m: f64,
        landed: bool,
        splashed: bool,
        experiment_id: &str,
        experiment_name: &str,
        base_value: f64,
    ) -> Option<ScienceReport> {
        if !base_value.is_finite() || base_value <= 0.0 || experiment_id.trim().is_empty() {
            return None;
        }
        let situation = classify_situation(body, alt_m, landed, splashed);
        let key = format!("{}@{}:{}", experiment_id, body.id, situation.key_str());
        if self.completed_reports.iter().any(|r| r.key == key) {
            return None;
        }

        let mult = situation_multiplier(situation) * body_science_multiplier(&body.id);
        let science_earned = (base_value * mult * 10.0).round() / 10.0;
        let report = ScienceReport {
            key,
            title: format!("{experiment_name} — {} ({})", body.name, situation.label()),
            body_id: body.id.clone(),
            situation,
            experiment_id: experiment_id.to_string(),
            science_earned,
        };
        self.science_points += science_earned;
        self.completed_reports.push(report.clone());
        Some(report)
    }

    /// Evaluate all incomplete contracts against live telemetry and pay out newly completed ones.
    #[allow(clippy::too_many_arguments)]
    pub fn evaluate_contracts(
        &mut self,
        body_id: &str,
        alt_m: f64,
        periapsis_alt_m: f64,
        orbit_valid: bool,
        is_hyperbolic: bool,
        landed: bool,
        destroyed: bool,
    ) -> Vec<String> {
        if destroyed || !alt_m.is_finite() {
            return Vec::new();
        }
        let mut newly_completed = Vec::new();
        for c in &mut self.contracts {
            if c.completed {
                continue;
            }
            let met = match c.id.as_str() {
                "first_launch" => alt_m > 500.0,
                "escape_atmo" => body_id == "terran" && alt_m > 70_000.0,
                "stable_orbit" => {
                    body_id == "terran"
                        && orbit_valid
                        && !is_hyperbolic
                        && periapsis_alt_m.is_finite()
                        && periapsis_alt_m > 70_000.0
                }
                "selene_soi" => body_id == "selene",
                "selene_land" => body_id == "selene" && landed,
                "glacies_visit" => body_id == "glacies",
                "ares_transfer" => body_id == "ares",
                "jovian_expedition" => matches!(body_id, "jovian" | "thalassa" | "cryon"),
                _ => false,
            };
            if met {
                c.completed = true;
                self.funds += c.reward_funds;
                self.science_points += c.reward_science;
                newly_completed.push(c.title.clone());
            }
        }
        newly_completed
    }

    /// Plant a persistent surface flag on `body_id` at normalized `body_fixed_dir`.
    pub fn plant_flag(
        &mut self,
        body_id: &str,
        body_fixed_dir: [f64; 3],
        altitude_m: f64,
        title: &str,
        mission_time_s: f64,
    ) -> SurfaceFlag {
        let len_sq = body_fixed_dir[0].powi(2) + body_fixed_dir[1].powi(2) + body_fixed_dir[2].powi(2);
        let dir = if len_sq.is_finite() && len_sq > 1e-12 {
            let inv = 1.0 / len_sq.sqrt();
            [body_fixed_dir[0] * inv, body_fixed_dir[1] * inv, body_fixed_dir[2] * inv]
        } else {
            [1.0, 0.0, 0.0]
        };

        let id = self.next_flag_id.max(1);
        self.next_flag_id = id.saturating_add(1);
        let flag = SurfaceFlag {
            id,
            body_id: body_id.to_string(),
            body_fixed_dir: dir,
            altitude_m: if altitude_m.is_finite() { altitude_m } else { 0.0 },
            title: if title.trim().is_empty() { format!("Flag #{id}") } else { title.trim().to_string() },
            mission_time_s: if mission_time_s.is_finite() { mission_time_s.max(0.0) } else { 0.0 },
        };
        self.flags.push(flag.clone());
        flag
    }

    /// Atomically serialize and save this career state to `path` via a sibling temp file + rename.
    pub fn save_atomic(&self, path: &Path) -> Result<(), String> {
        let encoded = toml::to_string_pretty(self)
            .map_err(|e| format!("Failed to serialize CareerState to TOML: {e}"))?;
        if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
            fs::create_dir_all(parent)
                .map_err(|e| format!("Failed to create career directory '{}': {e}", parent.display()))?;
        }
        let file_name = path.file_name().and_then(|n| n.to_str()).unwrap_or("career.toml");
        let tmp_name = format!(".{file_name}.tmp.{}", std::process::id());
        let tmp_path = match path.parent() {
            Some(parent) if !parent.as_os_str().is_empty() => parent.join(tmp_name),
            _ => PathBuf::from(tmp_name),
        };
        fs::write(&tmp_path, encoded.as_bytes())
            .map_err(|e| format!("Failed to write temp career file '{}': {e}", tmp_path.display()))?;
        if let Err(e) = fs::rename(&tmp_path, path) {
            let _ = fs::remove_file(&tmp_path);
            return Err(format!(
                "Failed to atomically move career file '{}' -> '{}': {e}",
                tmp_path.display(),
                path.display()
            ));
        }
        Ok(())
    }

    /// Load a saved `CareerState` from `path`, falling back to [`CareerState::new_default()`].
    pub fn load_or_default(path: &Path) -> Self {
        let Ok(content) = fs::read_to_string(path) else {
            return Self::new_default();
        };
        let Ok(mut state) = toml::from_str::<Self>(&content) else {
            return Self::new_default();
        };
        if !state.science_points.is_finite() || state.science_points < 0.0 {
            state.science_points = 0.0;
        }
        if !state.funds.is_finite() || state.funds < 0.0 {
            state.funds = 50_000.0;
        }
        if state.contracts.is_empty() {
            state.contracts = default_contracts();
        }
        if state.tech_tree.is_empty() {
            state.tech_tree = default_tech_tree();
        }
        let max_flag_id = state.flags.iter().map(|f| f.id).max().unwrap_or(0);
        if state.next_flag_id <= max_flag_id {
            state.next_flag_id = max_flag_id.saturating_add(1);
        }
        state
    }
}

fn contract(id: &str, title: &str, desc: &str, funds: f64, sci: f64) -> Contract {
    Contract {
        id: id.into(),
        title: title.into(),
        description: desc.into(),
        reward_funds: funds,
        reward_science: sci,
        completed: false,
    }
}

fn default_contracts() -> Vec<Contract> {
    vec![
        contract("first_launch", "First Liftoff", "Launch a rocket past 500 m altitude.", 15_000.0, 15.0),
        contract("escape_atmo", "Cross the Karman Line", "Climb above Terran's 70 km atmosphere into space.", 30_000.0, 30.0),
        contract("stable_orbit", "Achieve Stable Terran Orbit", "Establish a closed orbit around Terran with periapsis > 70 km.", 75_000.0, 60.0),
        contract("selene_soi", "Enter Selene Sphere of Influence", "Execute a translunar injection and enter Selene's SOI.", 120_000.0, 100.0),
        contract("selene_land", "Land Safely on Selene", "Touch down intact on the surface of Selene.", 250_000.0, 180.0),
        contract("glacies_visit", "Explore Icy Moon Glacies", "Navigate to Terran's outer icy moon Glacies.", 180_000.0, 140.0),
        contract("ares_transfer", "Reach Red Planet Ares", "Fly an interplanetary transfer and enter Ares's SOI.", 400_000.0, 280.0),
        contract("jovian_expedition", "Jovian System Expedition", "Enter the SOI of Jovian, Thalassa, or Cryon.", 700_000.0, 450.0),
    ]
}

fn tech_node(id: &str, title: &str, tier: u8, cost: f64, unlocked: bool, parts: &[&str]) -> TechNode {
    TechNode {
        id: id.into(),
        title: title.into(),
        tier,
        cost_science: cost,
        unlocked,
        part_ids: parts.iter().map(|s| (*s).to_string()).collect(),
    }
}

fn default_tech_tree() -> Vec<TechNode> {
    vec![
        tech_node(
            "tier0_starter",
            "Starter Rocketry",
            0,
            0.0,
            true,
            &[
                "pod_mk1", "srb_hammer_radial", "eng_kestrel_sl", "tank_rp1_large",
                "tank_methalox_small", "decoupler_125", "fin_delta", "nosecone_aero",
                "parachute_mk16", "sci_thermometer",
            ],
        ),
        tech_node(
            "tier1_survivability",
            "Survivability & Science",
            1,
            25.0,
            false,
            &[
                "heat_shield_125", "landing_leg_lt1", "reaction_wheel_med",
                "tank_methalox_med", "eng_raptor_vac", "sci_spectrometer",
            ],
        ),
        tech_node(
            "tier2_heavy_rocketry",
            "Heavy Rocketry",
            2,
            60.0,
            false,
            &[
                "eng_titan_heavy", "tank_methalox_heavy", "tank_rp1_radial",
                "decoupler_250", "decoupler_radial", "fairing_125",
            ],
        ),
        tech_node(
            "tier3_orbital_docking",
            "Orbital & Docking",
            3,
            110.0,
            false,
            &[
                "pod_heavy_orbital", "pod_lander_can", "probe_octo",
                "eng_terrier_micro", "fairing_250", "fairing_nose_250",
            ],
        ),
        tech_node(
            "tier4_deep_space_methalox",
            "Deep Space & Methalox",
            4,
            200.0,
            false,
            &[
                "pod_starship_nose", "eng_raptor_sl_heavy", "eng_raptor_vac_heavy",
                "tank_methalox_superheavy", "tank_methalox_superheavy_short",
                "decoupler_375", "fin_grid_heavy", "wing_delta_heavy",
            ],
        ),
        tech_node(
            "tier5_interplanetary_ion",
            "Interplanetary & Ion",
            5,
            350.0,
            false,
            &["eng_ion_hall", "tank_monoprop_ion"],
        ),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use sim_data::GameCatalog;

    fn load_test_catalog() -> std::sync::Arc<GameCatalog> {
        let data_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .parent()
            .unwrap()
            .join("data");
        GameCatalog::load_from_dir(data_dir).expect("load solar_lite catalog")
    }

    #[test]
    fn classify_situation_and_multipliers_cover_all_regimes() {
        let catalog = load_test_catalog();
        let terran = catalog.body("terran").expect("terran");
        let selene = catalog.body("selene").expect("selene");

        assert_eq!(classify_situation(terran, 0.0, true, false), ScienceSituation::Landed);
        assert_eq!(classify_situation(terran, 0.0, false, true), ScienceSituation::Splashed);
        assert_eq!(classify_situation(terran, 5_000.0, false, false), ScienceSituation::FlyingLow);
        assert_eq!(classify_situation(terran, 40_000.0, false, false), ScienceSituation::FlyingHigh);
        assert_eq!(classify_situation(terran, 120_000.0, false, false), ScienceSituation::SpaceLow);
        assert_eq!(classify_situation(terran, 500_000.0, false, false), ScienceSituation::SpaceHigh);
        assert_eq!(classify_situation(selene, 15_000.0, false, false), ScienceSituation::SpaceLow);
        assert_eq!(classify_situation(selene, 250_000.0, false, false), ScienceSituation::SpaceHigh);

        assert!((situation_multiplier(ScienceSituation::Landed) - 1.5).abs() < 1e-9);
        assert!((situation_multiplier(ScienceSituation::Splashed) - 1.3).abs() < 1e-9);
        assert!((situation_multiplier(ScienceSituation::FlyingLow) - 1.0).abs() < 1e-9);
        assert!((situation_multiplier(ScienceSituation::FlyingHigh) - 1.2).abs() < 1e-9);
        assert!((situation_multiplier(ScienceSituation::SpaceLow) - 1.4).abs() < 1e-9);
        assert!((situation_multiplier(ScienceSituation::SpaceHigh) - 1.8).abs() < 1e-9);

        for (id, expected) in [
            ("terran", 1.0), ("selene", 3.5), ("glacies", 4.5), ("ares", 6.5),
            ("deimos", 7.0), ("cythera", 8.0), ("pyros", 9.0), ("jovian", 10.0),
            ("thalassa", 12.0), ("cryon", 11.0), ("sol", 14.0),
        ] {
            assert!((body_science_multiplier(id) - expected).abs() < 1e-9);
        }
    }

    #[test]
    fn run_experiment_awards_science_once_per_body_and_situation() {
        let catalog = load_test_catalog();
        let selene = catalog.body("selene").expect("selene");
        let mut career = CareerState::new_default();

        // Base 12 * Landed (1.5) * Selene (3.5) = 63.0 Sci.
        let r1 = career
            .run_experiment(selene, 0.0, true, false, "thermo_baro", "Thermal & Baro", 12.0)
            .expect("first experiment should succeed");
        assert_eq!(r1.body_id, "selene");
        assert_eq!(r1.situation, ScienceSituation::Landed);
        assert!((r1.science_earned - 63.0).abs() < 1e-6);
        assert!(career
            .run_experiment(selene, 0.0, true, false, "thermo_baro", "Thermal & Baro", 12.0)
            .is_none());

        // Different situation on same body succeeds (SpaceLow: 12 * 1.4 * 3.5 = 58.8).
        let r2 = career
            .run_experiment(selene, 20_000.0, false, false, "thermo_baro", "Thermal & Baro", 12.0)
            .expect("different situation should succeed");
        assert!((r2.science_earned - 58.8).abs() < 1e-6);
        assert!((career.science_points - 121.8).abs() < 1e-6);
    }

    #[test]
    fn contracts_evaluate_progressively_and_never_double_pay() {
        let mut career = CareerState::new_default();
        assert_eq!(career.contracts.len(), 8);
        let init_funds = career.funds;

        assert!(career
            .evaluate_contracts("terran", 80_000.0, 75_000.0, true, false, false, true)
            .is_empty());

        let done = career.evaluate_contracts("terran", 120_000.0, 95_000.0, true, false, false, false);
        assert_eq!(done.len(), 3);
        assert!((career.science_points - 105.0).abs() < 1e-6);
        assert!((career.funds - (init_funds + 120_000.0)).abs() < 1e-6);
        assert!(career
            .evaluate_contracts("terran", 120_000.0, 95_000.0, true, false, false, false)
            .is_empty());

        assert_eq!(career.evaluate_contracts("selene", 0.0, -200_000.0, false, false, true, false).len(), 2);
        assert_eq!(career.evaluate_contracts("glacies", 15_000.0, 10_000.0, true, false, false, false).len(), 1);
        assert_eq!(career.evaluate_contracts("ares", 80_000.0, 60_000.0, true, false, false, false).len(), 1);
        assert_eq!(career.evaluate_contracts("thalassa", 90_000.0, 70_000.0, true, false, false, false).len(), 1);
        assert!(career.contracts.iter().all(|c| c.completed));
    }

    #[test]
    fn tech_tree_gating_and_sandbox_override() {
        let mut career = CareerState::new_default();
        assert_eq!(career.mode, CareerMode::Sandbox);
        assert_eq!(career.tech_tree.len(), 6);
        assert!(career.is_part_unlocked("eng_ion_hall"));

        career.mode = CareerMode::Career;
        assert!(career.is_part_unlocked("pod_mk1"));
        assert!(!career.is_part_unlocked("heat_shield_125"));
        assert!(!career.is_part_unlocked("eng_ion_hall"));
        assert!(career.unlock_tech("tier1_survivability").is_err());

        career.science_points = 500.0;
        assert!(career.unlock_tech("tier2_heavy_rocketry").is_err());
        let title = career.unlock_tech("tier1_survivability").expect("unlock tier1");
        assert_eq!(title, "Survivability & Science");
        assert!((career.science_points - 475.0).abs() < 1e-6);
        assert!(career.is_part_unlocked("heat_shield_125"));
    }

    #[test]
    fn plant_flag_and_atomic_toml_roundtrip() {
        let mut career = CareerState::new_default();
        career.mode = CareerMode::Career;
        career.science_points = 142.5;
        career.funds = 210_000.0;

        let flag = career.plant_flag("selene", [3.0, 4.0, 0.0], 12.5, "Tranquility Base", 9876.0);
        assert_eq!(flag.id, 1);
        assert!((flag.body_fixed_dir[0] - 0.6).abs() < 1e-9);
        assert!((flag.body_fixed_dir[1] - 0.8).abs() < 1e-9);

        let home = std::env::var("HOME").unwrap_or_else(|_| ".".to_string());
        let dir = PathBuf::from(home).join("Projects/_tmp/orbital-ksp-v11-career-test");
        let path = dir.join("career.toml");

        career.save_atomic(&path).expect("save_atomic");
        assert!(path.is_file());

        let loaded = CareerState::load_or_default(&path);
        assert_eq!(loaded.mode, CareerMode::Career);
        assert!((loaded.science_points - 142.5).abs() < 1e-6);
        assert_eq!(loaded.flags.len(), 1);
        assert_eq!(loaded.flags[0].title, "Tranquility Base");
        assert_eq!(loaded.next_flag_id, 2);

        let missing = CareerState::load_or_default(&dir.join("does_not_exist.toml"));
        assert_eq!(missing.mode, CareerMode::Sandbox);
        assert_eq!(missing.contracts.len(), 8);

        let _ = fs::remove_dir_all(&dir);
    }
}
