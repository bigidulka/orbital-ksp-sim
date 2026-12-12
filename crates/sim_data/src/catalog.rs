use crate::schema::*;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum CatalogError {
    #[error("I/O error reading {path}: {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("TOML parse error in {path}: {source}")]
    TomlParse {
        path: PathBuf,
        #[source]
        source: toml::de::Error,
    },
    #[error("Validation error: {0}")]
    Validation(String),
}

/// Immutable snapshot of all declarative game data.
/// Wrapped in `Arc<GameCatalog>` for lock-free atomic hot-reloading.
#[derive(Debug, Clone)]
pub struct GameCatalog {
    pub data_root: PathBuf,
    pub resources: BTreeMap<String, ResourceDef>,
    pub bodies: BTreeMap<String, BodyDef>,
    pub parts: BTreeMap<String, PartDef>,
    pub vessels: BTreeMap<String, VesselBlueprint>,
    pub revision: u64,
}

impl GameCatalog {
    /// Load and validate all declarative TOML files under `data_root`.
    pub fn load_from_dir(data_root: impl AsRef<Path>) -> Result<Arc<Self>, CatalogError> {
        Self::load_with_revision(data_root, 1)
    }

    pub fn load_with_revision(
        data_root: impl AsRef<Path>,
        revision: u64,
    ) -> Result<Arc<Self>, CatalogError> {
        let root = data_root.as_ref().to_path_buf();

        // 1. Resources
        let resources_path = root.join("resources.toml");
        let resources_file: ResourcesFile = parse_toml_file(&resources_path)?;
        let mut resources = BTreeMap::new();
        for res in resources_file.resources {
            if resources.contains_key(&res.id) {
                return Err(CatalogError::Validation(format!(
                    "Duplicate resource id '{}'",
                    res.id
                )));
            }
            resources.insert(res.id.clone(), res);
        }

        // 2. Bodies
        let mut bodies = BTreeMap::new();
        for path in collect_toml_files(&root.join("bodies"))? {
            let file: BodiesFile = parse_toml_file(&path)?;
            for body in file.bodies {
                if bodies.contains_key(&body.id) {
                    return Err(CatalogError::Validation(format!(
                        "Duplicate body id '{}' in {}",
                        body.id,
                        path.display()
                    )));
                }
                bodies.insert(body.id.clone(), body);
            }
        }

        // 3. Parts
        let mut parts = BTreeMap::new();
        for path in collect_toml_files(&root.join("parts"))? {
            let file: PartsFile = parse_toml_file(&path)?;
            for part in file.parts {
                if parts.contains_key(&part.id) {
                    return Err(CatalogError::Validation(format!(
                        "Duplicate part id '{}' in {}",
                        part.id,
                        path.display()
                    )));
                }
                parts.insert(part.id.clone(), part);
            }
        }

        // 4. Preset Vessels
        let mut vessels = BTreeMap::new();
        let vessels_dir = root.join("vessels");
        if vessels_dir.exists() {
            for path in collect_toml_files(&vessels_dir)? {
                let vessel: VesselBlueprint = parse_toml_file(&path)?;
                let key = path
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .unwrap_or("vessel")
                    .to_string();
                vessels.insert(key, vessel);
            }
        }

        let catalog = Self {
            data_root: root,
            resources,
            bodies,
            parts,
            vessels,
            revision,
        };
        catalog.validate()?;
        Ok(Arc::new(catalog))
    }

    /// Hot-reload from the same `data_root`, incrementing `revision`.
    pub fn reload(&self) -> Result<Arc<Self>, CatalogError> {
        Self::load_with_revision(&self.data_root, self.revision + 1)
    }

    /// Save a custom or modified blueprint to `data/vessels/<slug>.toml`.
    pub fn save_vessel_blueprint(
        &self,
        slug: &str,
        vessel: &VesselBlueprint,
    ) -> Result<PathBuf, CatalogError> {
        self.validate_vessel(vessel)?;
        let safe_slug: String = slug
            .chars()
            .map(|c| {
                if c.is_ascii_alphanumeric() || c == '_' || c == '-' {
                    c.to_ascii_lowercase()
                } else {
                    '_'
                }
            })
            .collect();
        let safe_slug = if safe_slug.is_empty() {
            "custom_vessel".to_string()
        } else {
            safe_slug
        };
        let dir = self.data_root.join("vessels");
        fs::create_dir_all(&dir).map_err(|source| CatalogError::Io {
            path: dir.clone(),
            source,
        })?;
        let path = dir.join(format!("{safe_slug}.toml"));
        let toml_text = vessel.to_toml_string().map_err(|e| {
            CatalogError::Validation(format!("Failed to serialize vessel '{}': {e}", vessel.name))
        })?;
        fs::write(&path, toml_text).map_err(|source| CatalogError::Io {
            path: path.clone(),
            source,
        })?;
        Ok(path)
    }

    /// Primary launch body (first body with a `launch_site`, or first body overall).
    pub fn home_body(&self) -> Option<&BodyDef> {
        self.bodies
            .values()
            .find(|b| b.launch_site.is_some())
            .or_else(|| self.bodies.values().next())
    }

    pub fn body(&self, id: &str) -> Option<&BodyDef> {
        self.bodies.get(id)
    }

    pub fn part(&self, id: &str) -> Option<&PartDef> {
        self.parts.get(id)
    }

    pub fn resource(&self, id: &str) -> Option<&ResourceDef> {
        self.resources.get(id)
    }

    /// Compute propellant mass (kg) for a single part instance (not multiplied by symmetry).
    pub fn part_propellant_mass_kg(&self, part: &PartDef, fill_ratio: f64) -> f64 {
        let fill = fill_ratio.clamp(0.0, 1.0);
        let mut mass = 0.0;
        for m in &part.modules {
            if let PartModule::Tank { capacities } = m {
                for (res_id, vol) in capacities {
                    if let Some(res) = self.resources.get(res_id) {
                        mass += vol * fill * res.density_kg_per_m3;
                    }
                }
            }
        }
        mass
    }

    /// Strict schema and referential-integrity validation across all loaded data.
    pub fn validate(&self) -> Result<(), CatalogError> {
        if self.resources.is_empty() {
            return Err(CatalogError::Validation(
                "No resources defined in resources.toml".into(),
            ));
        }
        if self.bodies.is_empty() {
            return Err(CatalogError::Validation(
                "No celestial bodies defined in data/bodies/".into(),
            ));
        }
        if self.parts.is_empty() {
            return Err(CatalogError::Validation(
                "No rocket parts defined in data/parts/".into(),
            ));
        }

        // Validate resources
        for res in self.resources.values() {
            if res.density_kg_per_m3 < 0.0 || !res.density_kg_per_m3.is_finite() {
                return Err(CatalogError::Validation(format!(
                    "Resource '{}' has invalid density {}",
                    res.id, res.density_kg_per_m3
                )));
            }
        }

        // Validate bodies
        for body in self.bodies.values() {
            if body.radius_m <= 0.0 || body.mu_m3_s2 <= 0.0 {
                return Err(CatalogError::Validation(format!(
                    "Body '{}' must have positive radius_m and mu_m3_s2",
                    body.id
                )));
            }
            if let Some(parent) = &body.parent_id {
                if !self.bodies.contains_key(parent) {
                    return Err(CatalogError::Validation(format!(
                        "Body '{}' references missing parent_id '{}'",
                        body.id, parent
                    )));
                }
                if parent == &body.id {
                    return Err(CatalogError::Validation(format!(
                        "Body '{}' cannot orbit itself",
                        body.id
                    )));
                }
            }
            if let Some(atmo) = &body.atmosphere {
                if atmo.max_altitude_m <= 0.0 || atmo.scale_height_m <= 0.0 {
                    return Err(CatalogError::Validation(format!(
                        "Body '{}' has invalid atmosphere parameters",
                        body.id
                    )));
                }
                for w in atmo.layers.windows(2) {
                    if w[1].altitude_m <= w[0].altitude_m {
                        return Err(CatalogError::Validation(format!(
                            "Body '{}' atmosphere layers must have strictly increasing altitude_m",
                            body.id
                        )));
                    }
                    if w[1].pressure_pa > w[0].pressure_pa + 1e-6
                        || w[1].density_kg_m3 > w[0].density_kg_m3 + 1e-9
                    {
                        return Err(CatalogError::Validation(format!(
                            "Body '{}' atmosphere pressure/density must be monotonically non-increasing",
                            body.id
                        )));
                    }
                }
            }
        }

        // Validate parts
        for part in self.parts.values() {
            if part.dry_mass_kg <= 0.0 || !part.dry_mass_kg.is_finite() {
                return Err(CatalogError::Validation(format!(
                    "Part '{}' must have positive dry_mass_kg",
                    part.id
                )));
            }
            if part.dimensions.height <= 0.0 || part.dimensions.max_radius() <= 0.0 {
                return Err(CatalogError::Validation(format!(
                    "Part '{}' has invalid dimensions",
                    part.id
                )));
            }
            if part.max_temp_k <= 300.0 {
                return Err(CatalogError::Validation(format!(
                    "Part '{}' max_temp_k must be > 300 K",
                    part.id
                )));
            }
            for module in &part.modules {
                match module {
                    PartModule::Tank { capacities } => {
                        for (res_id, &cap) in capacities {
                            if !self.resources.contains_key(res_id) {
                                return Err(CatalogError::Validation(format!(
                                    "Part '{}' Tank references unknown resource '{}'",
                                    part.id, res_id
                                )));
                            }
                            if cap < 0.0 || !cap.is_finite() {
                                return Err(CatalogError::Validation(format!(
                                    "Part '{}' Tank has negative capacity for '{}'",
                                    part.id, res_id
                                )));
                            }
                        }
                    }
                    PartModule::Engine {
                        thrust_vac_n,
                        thrust_sl_n,
                        isp_vac_s,
                        isp_sl_s,
                        mixture,
                        ..
                    } => {
                        if *thrust_vac_n <= 0.0
                            || *thrust_sl_n < 0.0
                            || *isp_vac_s <= 0.0
                            || *isp_sl_s <= 0.0
                        {
                            return Err(CatalogError::Validation(format!(
                                "Part '{}' Engine has invalid thrust or Isp",
                                part.id
                            )));
                        }
                        if mixture.is_empty() {
                            return Err(CatalogError::Validation(format!(
                                "Part '{}' Engine has empty propellant mixture",
                                part.id
                            )));
                        }
                        let mut sum = 0.0;
                        for (res_id, &frac) in mixture {
                            if !self.resources.contains_key(res_id) {
                                return Err(CatalogError::Validation(format!(
                                    "Part '{}' Engine references unknown propellant '{}'",
                                    part.id, res_id
                                )));
                            }
                            if frac <= 0.0 {
                                return Err(CatalogError::Validation(format!(
                                    "Part '{}' Engine mixture fraction for '{}' must be > 0",
                                    part.id, res_id
                                )));
                            }
                            sum += frac;
                        }
                        if (sum - 1.0).abs() > 0.02 {
                            return Err(CatalogError::Validation(format!(
                                "Part '{}' Engine mixture fractions sum to {:.4}, expected ~1.0",
                                part.id, sum
                            )));
                        }
                    }
                    PartModule::Decoupler {
                        ejection_impulse_ns,
                    } => {
                        if *ejection_impulse_ns < 0.0 {
                            return Err(CatalogError::Validation(format!(
                                "Part '{}' Decoupler impulse must be >= 0",
                                part.id
                            )));
                        }
                    }
                    _ => {}
                }
            }
        }

        // Validate vessels
        for vessel in self.vessels.values() {
            self.validate_vessel(vessel)?;
        }

        Ok(())
    }

    /// Validate a single vessel blueprint (part refs, unique UIDs, no parent cycles, valid root).
    pub fn validate_vessel(&self, vessel: &VesselBlueprint) -> Result<(), CatalogError> {
        if vessel.parts.is_empty() {
            return Err(CatalogError::Validation(format!(
                "Vessel '{}' has no parts",
                vessel.name
            )));
        }
        if !self.bodies.contains_key(&vessel.target_body_id) {
            return Err(CatalogError::Validation(format!(
                "Vessel '{}' references unknown target_body_id '{}'",
                vessel.name, vessel.target_body_id
            )));
        }

        let mut by_uid: HashMap<u64, &PartInstance> = HashMap::new();
        let mut roots = 0usize;
        for inst in &vessel.parts {
            if by_uid.insert(inst.uid, inst).is_some() {
                return Err(CatalogError::Validation(format!(
                    "Vessel '{}' has duplicate part uid {}",
                    vessel.name, inst.uid
                )));
            }
            if !self.parts.contains_key(&inst.part_id) {
                return Err(CatalogError::Validation(format!(
                    "Vessel '{}' references unknown part_id '{}'",
                    vessel.name, inst.part_id
                )));
            }
            if inst.symmetry_count == 0 || inst.symmetry_count > 8 {
                return Err(CatalogError::Validation(format!(
                    "Vessel '{}' part uid {} has invalid symmetry_count {}",
                    vessel.name, inst.uid, inst.symmetry_count
                )));
            }
            if inst.parent_uid.is_none() {
                roots += 1;
            }
        }
        if roots != 1 {
            return Err(CatalogError::Validation(format!(
                "Vessel '{}' must have exactly 1 root part (found {})",
                vessel.name, roots
            )));
        }

        // Check parent references and cycle freedom
        for inst in &vessel.parts {
            let mut visited = HashSet::new();
            let mut cursor = Some(inst.uid);
            while let Some(uid) = cursor {
                if !visited.insert(uid) {
                    return Err(CatalogError::Validation(format!(
                        "Vessel '{}' contains a parent cycle involving uid {}",
                        vessel.name, uid
                    )));
                }
                let node = by_uid.get(&uid).ok_or_else(|| {
                    CatalogError::Validation(format!(
                        "Vessel '{}' references missing parent_uid {}",
                        vessel.name, uid
                    ))
                })?;
                cursor = node.parent_uid;
            }
        }

        Ok(())
    }
}

fn parse_toml_file<T: serde::de::DeserializeOwned>(path: &Path) -> Result<T, CatalogError> {
    let text = fs::read_to_string(path).map_err(|source| CatalogError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    toml::from_str(&text).map_err(|source| CatalogError::TomlParse {
        path: path.to_path_buf(),
        source,
    })
}

fn collect_toml_files(dir: &Path) -> Result<Vec<PathBuf>, CatalogError> {
    let mut files = Vec::new();
    let entries = fs::read_dir(dir).map_err(|source| CatalogError::Io {
        path: dir.to_path_buf(),
        source,
    })?;
    for entry in entries {
        let entry = entry.map_err(|source| CatalogError::Io {
            path: dir.to_path_buf(),
            source,
        })?;
        let path = entry.path();
        if path.extension().and_then(|e| e.to_str()) == Some("toml") {
            files.push(path);
        }
    }
    files.sort();
    Ok(files)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn workspace_data_dir() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .parent()
            .unwrap()
            .join("data")
    }

    #[test]
    fn loads_and_validates_project_data() {
        let catalog = GameCatalog::load_from_dir(workspace_data_dir())
            .expect("project data/ should load and validate cleanly");
        assert!(catalog.resources.len() >= 6);
        assert!(catalog.bodies.contains_key("terran"));
        assert!(catalog.bodies.contains_key("selene"));
        assert!(catalog.parts.len() >= 14);
        assert!(catalog.vessels.contains_key("orbital_starter"));
        assert!(catalog.vessels.contains_key("heavy_ssto_demo"));
        assert_eq!(catalog.revision, 1);

        let reloaded = catalog.reload().expect("hot-reload should succeed");
        assert_eq!(reloaded.revision, 2);
        assert_eq!(reloaded.parts.len(), catalog.parts.len());
    }

    #[test]
    fn expedition_presets_have_command_powered_stages_and_launch_thrust() {
        let catalog = GameCatalog::load_from_dir(workspace_data_dir()).unwrap();
        assert!(catalog.parts.len() >= 75);
        assert!(catalog.vessels.len() >= 12);
        for id in [
            "lark_survey",
            "mica_relay",
            "haven_station",
            "selene_return",
            "cirrus_observer",
            "dawn_ferry",
            "moraine_scout",
        ] {
            let vessel = &catalog.vessels[id];
            let root = vessel
                .parts
                .iter()
                .find(|p| p.parent_uid.is_none())
                .unwrap();
            assert!(
                catalog.parts[&root.part_id].has_command(),
                "{id}: missing command root"
            );
            let body = &catalog.bodies[&vessel.target_body_id];
            let launch_stage = vessel.parts.iter().map(|p| p.stage_index).max().unwrap();
            let mut wet_mass = 0.0;
            let mut thrust = 0.0;
            for part in &vessel.parts {
                let def = &catalog.parts[&part.part_id];
                let mult = f64::from(part.symmetry_count);
                wet_mass += mult
                    * (def.dry_mass_kg
                        + catalog.part_propellant_mass_kg(def, part.fuel_fill_ratio));
                for module in &def.modules {
                    if let PartModule::Engine {
                        mixture,
                        thrust_sl_n,
                        ..
                    } = module
                    {
                        if part.stage_index == launch_stage {
                            thrust += thrust_sl_n * mult;
                        }
                        for prop in mixture.keys() {
                            assert!(vessel.parts.iter().any(|source| {
                                source.stage_index == part.stage_index && source.fuel_fill_ratio > 0.0
                                && catalog.parts[&source.part_id].modules.iter().any(|m| matches!(m,
                                    PartModule::Tank {capacities} if capacities.get(prop).is_some_and(|x| *x > 0.0)))
                            }), "{id}: no {prop} in stage {}", part.stage_index);
                        }
                    }
                }
            }
            assert!(
                thrust > wet_mass * body.surface_gravity_m_s2(),
                "{id} cannot lift off"
            );
            if matches!(id, "haven_station" | "selene_return" | "dawn_ferry") {
                assert!(vessel.parts.iter().any(|p| p.part_id == "dock_125"));
            }
        }
    }

    #[test]
    fn vessel_toml_roundtrip() {
        let catalog = GameCatalog::load_from_dir(workspace_data_dir()).unwrap();
        let starter = catalog.vessels.get("orbital_starter").unwrap();
        let serialized = starter.to_toml_string().expect("serialize");
        let parsed = VesselBlueprint::from_toml_str(&serialized).expect("deserialize");
        assert_eq!(parsed.name, starter.name);
        assert_eq!(parsed.parts.len(), starter.parts.len());
        catalog.validate_vessel(&parsed).expect("roundtrip valid");
    }

    #[test]
    fn detects_cyclic_vessel_and_bad_part() {
        let catalog = GameCatalog::load_from_dir(workspace_data_dir()).unwrap();
        let cyclic = VesselBlueprint {
            name: "Bad Cycle".into(),
            description: String::new(),
            target_body_id: "terran".into(),
            parts: vec![
                PartInstance {
                    uid: 1,
                    part_id: "pod_mk1".into(),
                    parent_uid: None,
                    attach_mode: AttachMode::Root,
                    local_offset: [0.0; 3],
                    symmetry_count: 1,
                    stage_index: 0,
                    fuel_fill_ratio: 1.0,
                    radius_scale: 1.0,
                    height_scale: 1.0,
                    local_rotation_deg: [0.0; 3],
                },
                PartInstance {
                    uid: 2,
                    part_id: "tank_methalox_small".into(),
                    parent_uid: Some(3),
                    attach_mode: AttachMode::Bottom,
                    local_offset: [0.0, -1.0, 0.0],
                    symmetry_count: 1,
                    stage_index: 0,
                    fuel_fill_ratio: 1.0,
                    radius_scale: 1.0,
                    height_scale: 1.0,
                    local_rotation_deg: [0.0; 3],
                },
                PartInstance {
                    uid: 3,
                    part_id: "eng_raptor_vac".into(),
                    parent_uid: Some(2),
                    attach_mode: AttachMode::Bottom,
                    local_offset: [0.0, -2.0, 0.0],
                    symmetry_count: 1,
                    stage_index: 0,
                    fuel_fill_ratio: 1.0,
                    radius_scale: 1.0,
                    height_scale: 1.0,
                    local_rotation_deg: [0.0; 3],
                },
            ],
        };
        let err = catalog.validate_vessel(&cyclic).unwrap_err();
        assert!(err.to_string().contains("cycle"));

        let missing_part = VesselBlueprint {
            name: "Bad Part".into(),
            description: String::new(),
            target_body_id: "terran".into(),
            parts: vec![PartInstance {
                uid: 1,
                part_id: "nonexistent_engine".into(),
                parent_uid: None,
                attach_mode: AttachMode::Root,
                local_offset: [0.0; 3],
                symmetry_count: 1,
                stage_index: 0,
                fuel_fill_ratio: 1.0,
                radius_scale: 1.0,
                height_scale: 1.0,
                local_rotation_deg: [0.0; 3],
            }],
        };
        assert!(catalog.validate_vessel(&missing_part).is_err());
    }

    #[test]
    fn bad_toml_returns_parse_error() {
        let parsed = VesselBlueprint::from_toml_str("name = [not valid");
        assert!(parsed.is_err());
    }
}
