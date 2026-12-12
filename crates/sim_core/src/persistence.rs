use crate::craft::{DebrisBody, Vessel};
use glam::DVec3;
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::{Path, PathBuf};

/// Current on-disk quicksave format version.
pub const SNAPSHOT_FORMAT_VERSION: u32 = 2;

fn default_format_version() -> u32 {
    1
}

fn default_sas_mode_tag() -> String {
    "Hold".to_string()
}

fn default_sas_hold_dir() -> DVec3 {
    DVec3::Y
}

fn default_target_orbit_alt_m() -> f64 {
    135_000.0
}

fn default_launchpad_up() -> DVec3 {
    DVec3::X
}

fn default_max_temp_k() -> f64 {
    288.15
}

/// Complete serializable snapshot of a live `SimWorld` flight state (F5 Quicksave / F9 Quickload).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorldSnapshot {
    #[serde(default)]
    pub checkpoint:Option<Box<LaunchCheckpoint>>,
    #[serde(default)]
    pub fleet: Option<FleetSave>,
    #[serde(default)]
    pub career: Option<crate::CareerState>,
    #[serde(default = "default_format_version")]
    pub format_version: u32,
    #[serde(default)]
    pub saved_at_mission_time_s: f64,
    pub body_id: String,
    pub vessel: Vessel,
    #[serde(default)]
    pub debris: Vec<DebrisBody>,
    #[serde(default)]
    pub mission_time_s: f64,
    #[serde(default)]
    pub warp_index: usize,
    /// Serialized SAS mode label: `"Off" | "Hold" | "Prograde" | "Retrograde" | "RadialOut" | "Normal" | "Maneuver"`.
    #[serde(default = "default_sas_mode_tag")]
    pub sas_mode_tag: String,
    #[serde(default = "default_sas_hold_dir")]
    pub sas_hold_dir: DVec3,
    #[serde(default)]
    pub autopilot_enabled: bool,
    #[serde(default = "default_target_orbit_alt_m")]
    pub target_orbit_alt_m: f64,
    #[serde(default)]
    pub launchpad_pos_body_fixed: DVec3,
    #[serde(default = "default_launchpad_up")]
    pub launchpad_up_body_fixed: DVec3,
    #[serde(default)]
    pub mission_max_altitude_m: f64,
    #[serde(default)]
    pub mission_max_speed_m_s: f64,
    #[serde(default)]
    pub mission_max_gee: f64,
    #[serde(default)]
    pub mission_max_q_pa: f64,
    #[serde(default = "default_max_temp_k")]
    pub mission_max_temp_k: f64,
    #[serde(default)]
    pub mission_stages_fired: u32,
    #[serde(default)]
    pub mission_parts_lost: u32,
    #[serde(default)]
    pub mission_reached_space: bool,
    #[serde(default)]
    pub mission_achieved_orbit: bool,
    /// Optional planned maneuver node epoch (mission time seconds).
    #[serde(default)]
    pub maneuver_burn_time_s: Option<f64>,
    /// Optional planned maneuver delta-V in RTN frame `[prograde/radial/normal or R, T, N]` (m/s).
    #[serde(default)]
    pub maneuver_dv_rtn: [f64; 3],
    /// Optional celestial body id associated with the saved maneuver node.
    #[serde(default)]
    pub maneuver_body_id: Option<String>,
    #[serde(default)]
    pub solar_deployed: bool,
    #[serde(default)]
    pub use_nbody_integrator: bool,
    #[serde(default)]
    pub suicide_burn_enabled: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LaunchCheckpoint {
    pub before:Option<WorldSnapshot>,
    pub after:WorldSnapshot,
    pub career:crate::CareerState,
    pub design:sim_data::VesselBlueprint,
}

#[derive(Debug,Clone,Serialize,Deserialize)]
pub struct FleetSave {
    pub active: u64,
    pub next: u64,
    pub target: Option<u64>,
    pub runtime: crate::universe::VesselRuntimeState,
    pub background: Vec<crate::TrackedVessel>,
    pub next_debris: u64,
    pub next_node: u64,
    pub warp_target: Option<f64>,
    #[serde(default)]
    pub physics: crate::world::PhysicsOptions,
}

fn valid_parts(v:&Vessel)->bool {
    let mut ids=std::collections::HashSet::new();
    (v.destroyed||!v.parts.is_empty()) && v.parts.iter().all(|p|
        ids.insert(p.uid) && !p.part_id.is_empty() && p.temperature_k.is_finite() &&
        p.resources_m3.values().all(|q|q.is_finite() && *q>=0.) && p.vessel_pos.is_finite() &&
        p.local_rotation_deg.iter().all(|a|a.is_finite()))
}

impl WorldSnapshot {
    /// Serialize this world snapshot into human-readable pretty TOML.
    pub fn to_toml_string(&self) -> Result<String, String> {
        self.validate()?;
        toml::to_string_pretty(self)
            .map_err(|e| format!("Failed to serialize WorldSnapshot to TOML: {e}"))
    }

    /// Deserialize and validate a `WorldSnapshot` from TOML text.
    pub fn from_toml_str(s: &str) -> Result<Self, String> {
        let mut snap: Self = toml::from_str(s)
            .map_err(|e| format!("Failed to parse WorldSnapshot TOML: {e}"))?;
        snap.validate()?;
        // Always recompute derived mass/inertia/drag properties cleanly after quickload.
        snap.vessel.mark_mass_dirty();
        Ok(snap)
    }

    /// Validate structural invariants of a snapshot (version, finite kinematics, body id).
    pub fn validate(&self) -> Result<(), String> {
        if let Some(cp)=&self.checkpoint {
            for snap in cp.before.iter().chain(std::iter::once(&cp.after)){
                if snap.checkpoint.is_some(){return Err("Nested launch checkpoint".into());}
                snap.validate()?;
            }
        }
        if let Some(f) = &self.fleet {
            let mut ids = std::collections::HashSet::from([f.active]);
            if f.active == 0 || f.next <= f.active || f.background.iter().any(|b|
                !ids.insert(b.id) || b.id == 0 || b.id >= f.next || !b.vessel.pos.is_finite()
                || !b.vessel.vel.is_finite() || !b.vessel.rot.is_finite() || b.body_id.is_empty()
                || b.vessel.rot.length_squared()<1e-12 || !b.vessel.ang_vel.is_finite()
                || !valid_parts(&b.vessel))
                || f.target.is_some_and(|id| id == f.active || !ids.contains(&id))
            { return Err("Invalid fleet IDs, target or orbital state".into()); }
        } else if self.format_version == 2 {
            return Err("Missing fleet in format 2".into());
        }
        if !matches!(self.format_version, 1 | SNAPSHOT_FORMAT_VERSION) {
            return Err(format!(
                "Unsupported quicksave format_version {} (expected {})",
                self.format_version, SNAPSHOT_FORMAT_VERSION
            ));
        }
        if !valid_parts(&self.vessel){return Err("Invalid vessel part state".into());}
        if self.body_id.trim().is_empty() {
            return Err("Quicksave body_id must not be empty".to_string());
        }
        if !self.mission_time_s.is_finite() || self.mission_time_s < 0.0 {
            return Err(format!(
                "Quicksave mission_time_s must be finite and non-negative, got {}",
                self.mission_time_s
            ));
        }
        if !self.saved_at_mission_time_s.is_finite() {
            return Err("Quicksave saved_at_mission_time_s is not finite".to_string());
        }
        if !self.vessel.pos.is_finite() {
            return Err("Quicksave vessel.pos contains non-finite coordinates".to_string());
        }
        if !self.vessel.vel.is_finite() {
            return Err("Quicksave vessel.vel contains non-finite components".to_string());
        }
        if !self.vessel.ang_vel.is_finite() {
            return Err("Quicksave vessel.ang_vel contains non-finite components".to_string());
        }
        if !self.vessel.rot.is_finite() || self.vessel.rot.length_squared() < 1e-12 {
            return Err("Quicksave vessel.rot quaternion is invalid or degenerate".to_string());
        }
        if !self.sas_hold_dir.is_finite() {
            return Err("Quicksave sas_hold_dir contains non-finite components".to_string());
        }
        if !self.maneuver_dv_rtn.iter().all(|v| v.is_finite()) {
            return Err("Quicksave maneuver_dv_rtn contains non-finite values".to_string());
        }
        if let Some(t) = self.maneuver_burn_time_s {
            if !t.is_finite() {
                return Err("Quicksave maneuver_burn_time_s is not finite".to_string());
            }
        }
        for d in &self.debris {
            if !d.pos.is_finite()
                || !d.vel.is_finite()
                || !d.rot.is_finite()
                || d.rot.length_squared() < 1e-12
            {
                return Err(format!(
                    "Quicksave debris '{}' (id={}) has non-finite or degenerate kinematics",
                    d.name, d.id
                ));
            }
        }
        Ok(())
    }

    /// Atomically write the TOML quicksave to `path` via a sibling temporary file and rename,
    /// creating parent directories if needed.
    pub fn save_to_path(&self, path: &Path) -> Result<(), String> {
        let encoded = self.to_toml_string()?;
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent).map_err(|e| {
                    format!(
                        "Failed to create quicksave directory '{}': {e}",
                        parent.display()
                    )
                })?;
            }
        }

        let file_name = path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("quicksave.toml");
        let tmp_name = format!(".{file_name}.tmp.{}", std::process::id());
        let tmp_path = match path.parent() {
            Some(parent) if !parent.as_os_str().is_empty() => parent.join(tmp_name),
            _ => PathBuf::from(tmp_name),
        };

        fs::write(&tmp_path, encoded.as_bytes()).map_err(|e| {
            format!(
                "Failed to write temporary quicksave '{}': {e}",
                tmp_path.display()
            )
        })?;

        if let Ok(previous) = Self::load_from_path(path) {
            let backup = path.with_extension(if previous.format_version == 1 { "v1.bak" } else { "bak" });
            if previous.format_version != 1 || !backup.exists() {
                let pending = backup.with_extension("bak.pending");
                fs::copy(path, &pending).and_then(|_|fs::rename(pending, backup))
                    .map_err(|e|format!("Cannot back up current save: {e}"))?;
            }
        }
        if let Err(e) = fs::rename(&tmp_path, path) {
            let _ = fs::remove_file(&tmp_path);
            return Err(format!(
                "Failed to atomically move quicksave '{}' -> '{}': {e}",
                tmp_path.display(),
                path.display()
            ));
        }

        Ok(())
    }

    /// Read and validate a TOML quicksave file from disk.
    pub fn load_from_path(path: &Path) -> Result<Self, String> {
        let content = fs::read_to_string(path)
            .map_err(|e| format!("Failed to read quicksave '{}': {e}", path.display()))?;
        Self::from_toml_str(&content)
    }

    /// Resolve the canonical quicksave file path beneath a given base/data directory:
    /// `<base_dir>/saves/quicksave.toml`.
    pub fn quicksave_path(base_dir: &Path) -> PathBuf {
        base_dir.join("saves").join("quicksave.toml")
    }

    /// Resolve a default quicksave path (`data/saves/quicksave.toml` if `./data` exists,
    /// otherwise `<cwd>/saves/quicksave.toml`).
    pub fn default_quicksave_path() -> PathBuf {
        let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
        let data_dir = cwd.join("data");
        if data_dir.is_dir() {
            Self::quicksave_path(&data_dir)
        } else {
            Self::quicksave_path(&cwd)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::DQuat;
    use sim_data::{AttachMode, GameCatalog, PartInstance, VesselBlueprint};
    use std::sync::Arc;

    fn test_catalog() -> Arc<GameCatalog> {
        let data_dir = Path::new(file!())
            .parent()
            .and_then(|p| p.parent())
            .and_then(|p| p.parent())
            .and_then(|p| p.parent())
            .map(|p| p.join("data"))
            .filter(|p| p.is_dir())
            .unwrap_or_else(|| {
                PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                    .parent()
                    .unwrap()
                    .parent()
                    .unwrap()
                    .join("data")
            });
        GameCatalog::load_from_dir(data_dir).expect("load game catalog")
    }

    fn sample_snapshot() -> WorldSnapshot {
        let catalog = test_catalog();
        let bp = VesselBlueprint {
            name: "Quicksave Orbiter".into(),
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
                    part_id: "tank_monoprop_ion".into(),
                    parent_uid: Some(1),
                    attach_mode: AttachMode::Bottom,
                    local_offset: [0.0, -1.2, 0.0],
                    symmetry_count: 1,
                    stage_index: 0,
                    fuel_fill_ratio: 0.75,
                    radius_scale: 1.0,
                    height_scale: 1.0,
                    local_rotation_deg: [0.0; 3],
                },
            ],
        };
        let mut vessel = Vessel::from_blueprint(&bp, &catalog).expect("create sample vessel");
        vessel.pos = DVec3::new(6_521_000.0, 0.0, 0.0);
        vessel.vel = DVec3::new(0.0, 0.0, -7_815.0);
        vessel.rot = DQuat::from_rotation_y(0.35).normalize();
        vessel.ang_vel = DVec3::new(0.01, -0.005, 0.02);
        vessel.landed = false;
        vessel.rcs_enabled = true;
        vessel.throttle = 0.25;

        WorldSnapshot {
            checkpoint: None,
            fleet: Some(FleetSave {
                active: 1, next: 2, target: None, runtime: Default::default(),
                background: vec![], next_debris: 100, next_node: 2, warp_target: None, physics: Default::default(),
            }),
            career: None,
            format_version: SNAPSHOT_FORMAT_VERSION,
            saved_at_mission_time_s: 412.5,
            body_id: "terran".to_string(),
            vessel,
            debris: Vec::new(),
            mission_time_s: 412.5,
            warp_index: 2,
            sas_mode_tag: "Prograde".to_string(),
            sas_hold_dir: DVec3::new(0.0, 0.0, -1.0),
            autopilot_enabled: false,
            target_orbit_alt_m: 150_000.0,
            launchpad_pos_body_fixed: DVec3::new(6_371_010.0, 0.0, 0.0),
            launchpad_up_body_fixed: DVec3::X,
            mission_max_altitude_m: 150_120.0,
            mission_max_speed_m_s: 7_820.0,
            mission_max_gee: 4.1,
            mission_max_q_pa: 21_400.0,
            mission_max_temp_k: 620.0,
            mission_stages_fired: 3,
            mission_parts_lost: 0,
            mission_reached_space: true,
            mission_achieved_orbit: true,
            maneuver_burn_time_s: Some(980.0),
            maneuver_dv_rtn: [0.0, 845.5, -12.25],
            maneuver_body_id: Some("terran".to_string()),
            solar_deployed: true,
            use_nbody_integrator: true,
            suicide_burn_enabled: true,
        }
    }

    #[test]
    fn world_snapshot_toml_roundtrip() {
        let snap = sample_snapshot();
        let encoded = snap.to_toml_string().expect("encode WorldSnapshot");
        let decoded = WorldSnapshot::from_toml_str(&encoded).expect("decode WorldSnapshot");

        assert_eq!(decoded.format_version, SNAPSHOT_FORMAT_VERSION);
        assert_eq!(decoded.body_id, "terran");
        assert_eq!(decoded.sas_mode_tag, "Prograde");
        assert_eq!(decoded.warp_index, 2);
        assert!(decoded.vessel.rcs_enabled);
        assert!((decoded.mission_time_s - 412.5).abs() < 1e-9);
        assert!((decoded.vessel.pos - snap.vessel.pos).length() < 1e-6);
        assert!((decoded.vessel.vel - snap.vessel.vel).length() < 1e-6);
        assert_eq!(decoded.maneuver_burn_time_s, Some(980.0));
        assert!((decoded.maneuver_dv_rtn[1] - 845.5).abs() < 1e-9);
        assert_eq!(decoded.maneuver_body_id.as_deref(), Some("terran"));
        assert!(decoded.solar_deployed);
        assert!(decoded.use_nbody_integrator);
        assert!(decoded.suicide_burn_enabled);
    }

    #[test]
    fn quicksave_preserves_nbody_solar() {
        let catalog = test_catalog();
        let starter = catalog
            .vessels
            .get("orbital_starter")
            .expect("orbital_starter");
        let mut world = crate::world::SimWorld::new_on_launchpad(catalog.clone(), starter)
            .expect("new_on_launchpad");

        // Frame-0 battery must already be 100% before any physics tick!
        assert!(
            world.power_state.ec_capacity > 0.0
                && (world.power_state.ec_stored - world.power_state.ec_capacity).abs() < 1e-6,
            "Frame-0 battery must be 100%, got {}/{}",
            world.power_state.ec_stored,
            world.power_state.ec_capacity
        );

        world.solar_deployed = true;
        world.use_nbody_integrator = true;
        world.suicide_burn_enabled = true;

        let encoded = world
            .to_snapshot()
            .to_toml_string()
            .expect("serialize snapshot");
        let decoded = WorldSnapshot::from_toml_str(&encoded).expect("deserialize snapshot");
        let restored = crate::world::SimWorld::from_snapshot(catalog, decoded)
            .expect("restore world from snapshot");

        assert!(restored.solar_deployed, "solar_deployed must survive quicksave/quickload");
        assert!(
            restored.use_nbody_integrator,
            "use_nbody_integrator must survive quicksave/quickload"
        );
        assert!(
            restored.suicide_burn_enabled,
            "suicide_burn_enabled must survive quicksave/quickload"
        );
        assert!(
            restored.power_state.ec_capacity > 0.0
                && (restored.power_state.ec_stored - restored.power_state.ec_capacity).abs() < 1e-6
        );
    }

    #[test]
    fn world_snapshot_atomic_file_save_and_load() {
        let snap = sample_snapshot();
        let home = std::env::var("HOME").unwrap_or_else(|_| ".".to_string());
        let base_dir = PathBuf::from(home)
            .join("Projects")
            .join("_tmp")
            .join("orbital-ksp-v6-test");
        let save_path = WorldSnapshot::quicksave_path(&base_dir);

        snap.save_to_path(&save_path)
            .expect("atomic save_to_path should succeed");
        assert!(save_path.is_file());

        let loaded = WorldSnapshot::load_from_path(&save_path)
            .expect("load_from_path should succeed");
        assert_eq!(loaded.vessel.name, snap.vessel.name);
        assert_eq!(loaded.mission_stages_fired, 3);
        assert!(loaded.mission_achieved_orbit);

        let _ = fs::remove_dir_all(&base_dir);
    }

    #[test]
    fn world_snapshot_rejects_corrupt_and_invalid_toml() {
        // Syntax error
        assert!(WorldSnapshot::from_toml_str("this = [not valid toml").is_err());

        // Unsupported version
        let mut bad_ver = sample_snapshot();
        bad_ver.format_version = 99;
        let bad_ver_toml = toml::to_string_pretty(&bad_ver).unwrap();
        assert!(WorldSnapshot::from_toml_str(&bad_ver_toml).is_err());

        // Empty body_id
        let mut bad_body = sample_snapshot();
        bad_body.body_id = "   ".to_string();
        let bad_body_toml = toml::to_string_pretty(&bad_body).unwrap();
        assert!(WorldSnapshot::from_toml_str(&bad_body_toml).is_err());

        // Non-finite vessel position (NaN in TOML)
        let snap = sample_snapshot();
        let good_toml = snap.to_toml_string().unwrap();
        let nan_toml = good_toml.replace("6521000.0", "nan");
        assert!(WorldSnapshot::from_toml_str(&nan_toml).is_err());
    }
}
