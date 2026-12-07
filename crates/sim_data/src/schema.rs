use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Resource/propellant definition loaded from `data/resources.toml`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ResourceDef {
    pub id: String,
    pub name: String,
    /// Density in kg / m^3. Zero for massless abstract resources like ElectricCharge.
    pub density_kg_per_m3: f64,
    #[serde(default = "default_specific_heat")]
    pub specific_heat_j_kg_k: f64,
    #[serde(default = "default_rgb")]
    pub color_rgb: [f32; 3],
}

fn default_specific_heat() -> f64 {
    2000.0
}

fn default_rgb() -> [f32; 3] {
    [0.8, 0.8, 0.8]
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ResourcesFile {
    pub resources: Vec<ResourceDef>,
}

/// Launchpad definition on a celestial body.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LaunchSiteDef {
    pub name: String,
    pub latitude_deg: f64,
    pub longitude_deg: f64,
    pub altitude_m: f64,
}

/// Single layer entry for tabular atmosphere interpolation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AtmoLayer {
    pub altitude_m: f64,
    pub pressure_pa: f64,
    pub density_kg_m3: f64,
    pub temperature_k: f64,
}

/// Planetary atmosphere model loaded from TOML.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AtmosphereDef {
    pub sea_level_pressure_pa: f64,
    pub max_altitude_m: f64,
    pub scale_height_m: f64,
    pub molar_mass_kg_mol: f64,
    pub adiabatic_index: f64,
    /// Relative moisture factor (0.0..=1.0) driving Prandtl-Glauert condensation clouds.
    #[serde(default)]
    pub humidity: f64,
    /// Reentry ionization plasma RGB color driven by atmospheric gas composition.
    #[serde(default = "default_plasma_color")]
    pub plasma_color_rgb: [f32; 3],
    #[serde(default)]
    pub layers: Vec<AtmoLayer>,
}

fn default_plasma_color() -> [f32; 3] {
    [1.0, 0.56, 0.16]
}

/// Initial Keplerian orbital elements for a child body (e.g., Moon).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KeplerianInit {
    pub semi_major_axis_m: f64,
    pub eccentricity: f64,
    pub inclination_deg: f64,
    pub lan_deg: f64,
    pub arg_periapsis_deg: f64,
    pub mean_anomaly_epoch_deg: f64,
}

/// Declarative biome color & slope/latitude palette for procedural planetary terrain.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct BiomePalette {
    pub lowland_color: [f32; 3],
    pub highland_color: [f32; 3],
    pub rock_color: [f32; 3],
    pub polar_color: [f32; 3],
    pub polar_cap_lat: f64,
    pub rock_slope_start: f64,
}

impl Default for BiomePalette {
    fn default() -> Self {
        Self {
            lowland_color: [0.28, 0.46, 0.26],
            highland_color: [0.48, 0.44, 0.38],
            rock_color: [0.36, 0.35, 0.34],
            polar_color: [0.92, 0.94, 0.96],
            polar_cap_lat: 72.0,
            rock_slope_start: 0.45,
        }
    }
}

/// Declarative surface scatter (boulders, ice crystals, coastal rocks) specification.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct ScatterDef {
    pub id: String,
    pub style: String,
    pub min_lod_level: u8,
    pub density_per_km2: f32,
    pub scale_min_m: f32,
    pub scale_max_m: f32,
    pub min_alt_m: f64,
    pub max_alt_m: f64,
    pub max_slope_deg: f32,
    pub min_pad_dist_m: f64,
    pub color_tint: [f32; 3],
}

impl Default for ScatterDef {
    fn default() -> Self {
        Self {
            id: "boulder".to_string(),
            style: "rock".to_string(),
            min_lod_level: 5,
            density_per_km2: 8.0,
            scale_min_m: 0.8,
            scale_max_m: 3.5,
            min_alt_m: 1.0,
            max_alt_m: 20_000.0,
            max_slope_deg: 35.0,
            min_pad_dist_m: 250.0,
            color_tint: [0.5, 0.5, 0.5],
        }
    }
}

fn default_freq_2() -> f64 {
    2.0
}
fn default_octaves_4() -> u8 {
    4
}
fn default_lacunarity() -> f64 {
    2.0
}
fn default_gain() -> f64 {
    0.5
}
fn default_min_alt() -> f64 {
    -1.0e9
}
fn default_max_alt() -> f64 {
    1.0e9
}
fn default_crater_radius_min() -> f64 {
    0.15
}
fn default_crater_radius_max() -> f64 {
    0.42
}
fn default_crater_rim_width() -> f64 {
    0.35
}
fn default_crater_floor() -> f64 {
    -0.55
}
fn default_crater_smooth() -> f64 {
    0.18
}
fn default_polar_lat() -> f64 {
    75.0
}
fn default_flat_radius() -> f64 {
    1800.0
}
fn default_blend_radius() -> f64 {
    2400.0
}
fn default_coast_east() -> f64 {
    4200.0
}

/// One declarative PQS terrain height modifier evaluated in stack order.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum TerrainMod {
    Continents {
        #[serde(default = "default_freq_2")]
        frequency: f64,
        #[serde(default = "default_octaves_4")]
        octaves: u8,
        #[serde(default)]
        amplitude_m: f64,
        #[serde(default)]
        sea_bias: f64,
        #[serde(default)]
        ocean_floor_depth_m: f64,
    },
    MareBasins {
        #[serde(default = "default_freq_2")]
        frequency: f64,
        #[serde(default = "default_octaves_4")]
        octaves: u8,
        #[serde(default)]
        amplitude_m: f64,
        #[serde(default)]
        bias: f64,
    },
    Craters {
        #[serde(default = "default_freq_2")]
        cell_frequency: f64,
        #[serde(default = "default_crater_radius_min")]
        radius_min_frac: f64,
        #[serde(default = "default_crater_radius_max")]
        radius_max_frac: f64,
        #[serde(default)]
        depth_m: f64,
        #[serde(default)]
        rim_height_m: f64,
        #[serde(default = "default_crater_rim_width")]
        rim_width: f64,
        #[serde(default = "default_crater_floor")]
        floor_flatness: f64,
        #[serde(default = "default_crater_smooth")]
        smoothness: f64,
        #[serde(default)]
        seed_offset: u64,
    },
    RidgedMountains {
        #[serde(default = "default_freq_2")]
        frequency: f64,
        #[serde(default = "default_octaves_4")]
        octaves: u8,
        #[serde(default = "default_lacunarity")]
        lacunarity: f64,
        #[serde(default = "default_gain")]
        gain: f64,
        #[serde(default)]
        amplitude_m: f64,
        #[serde(default = "default_freq_2")]
        mask_frequency: f64,
        #[serde(default)]
        mask_threshold: f64,
        #[serde(default = "default_min_alt")]
        min_alt_m: f64,
        #[serde(default = "default_max_alt")]
        max_alt_m: f64,
    },
    Canyons {
        #[serde(default = "default_freq_2")]
        frequency: f64,
        #[serde(default = "default_octaves_4")]
        octaves: u8,
        #[serde(default)]
        band_center: f64,
        #[serde(default)]
        band_half_width: f64,
        #[serde(default)]
        depth_m: f64,
        #[serde(default = "default_freq_2")]
        mask_frequency: f64,
        #[serde(default)]
        mask_threshold: f64,
    },
    PolarCaps {
        #[serde(default = "default_polar_lat")]
        start_lat: f64,
        #[serde(default)]
        thickness_m: f64,
        #[serde(default = "default_freq_2")]
        edge_noise_freq: f64,
        #[serde(default)]
        edge_noise_amp: f64,
    },
    FlattenSite {
        #[serde(default = "default_flat_radius")]
        radius_flat_m: f64,
        #[serde(default = "default_blend_radius")]
        radius_blend_m: f64,
        #[serde(default = "default_coast_east")]
        coast_east_m: f64,
    },
}

/// Complete declarative PQS terrain profile attached to a `BodyDef`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct TerrainProfile {
    pub seed: u64,
    pub base_elevation_m: f64,
    pub sea_level_m: f64,
    pub min_elevation_m: f64,
    pub max_elevation_m: f64,
    pub mods: Vec<TerrainMod>,
    pub biomes: BiomePalette,
    pub scatters: Vec<ScatterDef>,
}

impl Default for TerrainProfile {
    fn default() -> Self {
        Self {
            seed: 1,
            base_elevation_m: 0.0,
            sea_level_m: 0.0,
            min_elevation_m: 0.0,
            max_elevation_m: 10_000.0,
            mods: Vec::new(),
            biomes: BiomePalette::default(),
            scatters: Vec::new(),
        }
    }
}

/// Celestial body definition loaded from `data/bodies/*.toml`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BodyDef {
    pub id: String,
    pub name: String,
    pub radius_m: f64,
    /// Standard gravitational parameter GM (m^3 / s^2).
    pub mu_m3_s2: f64,
    #[serde(default)]
    pub j2: f64,
    /// Sidereal rotation period in seconds (positive = prograde eastward).
    pub rotation_period_s: f64,
    #[serde(default = "default_rgb")]
    pub surface_color: [f32; 3],
    #[serde(default = "default_rgb")]
    pub land_color: [f32; 3],
    #[serde(default)]
    pub atmo_color: [f32; 3],
    pub parent_id: Option<String>,
    pub orbit: Option<KeplerianInit>,
    pub launch_site: Option<LaunchSiteDef>,
    pub atmosphere: Option<AtmosphereDef>,
    #[serde(default)]
    pub terrain: Option<TerrainProfile>,
}

impl BodyDef {
    /// Angular velocity rad/s around +Y spin axis.
    pub fn angular_velocity_rad_s(&self) -> f64 {
        if self.rotation_period_s.abs() < 1e-6 {
            0.0
        } else {
            std::f64::consts::TAU / self.rotation_period_s
        }
    }

    /// Surface gravity at equatorial radius (m/s^2).
    pub fn surface_gravity_m_s2(&self) -> f64 {
        self.mu_m3_s2 / (self.radius_m * self.radius_m)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BodiesFile {
    pub bodies: Vec<BodyDef>,
}

/// Category for Hangar/VAB palette organization.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum PartCategory {
    Pod,
    Tank,
    Engine,
    Decoupler,
    Aero,
    Utility,
}

impl PartCategory {
    pub const ALL: [PartCategory; 6] = [
        PartCategory::Pod,
        PartCategory::Tank,
        PartCategory::Engine,
        PartCategory::Decoupler,
        PartCategory::Aero,
        PartCategory::Utility,
    ];

    pub fn label(self) -> &'static str {
        match self {
            PartCategory::Pod => "Pods",
            PartCategory::Tank => "Tanks",
            PartCategory::Engine => "Engines",
            PartCategory::Decoupler => "Staging",
            PartCategory::Aero => "Aero",
            PartCategory::Utility => "Utility",
        }
    }
}

/// Parametric geometry shape for procedural 3D mesh & inertia estimation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ShapeKind {
    Cylinder,
    Cone,
    Frustum,
    Fin,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct PartShape {
    pub kind: ShapeKind,
    pub radius_top: f64,
    pub radius_bottom: f64,
    pub height: f64,
}

impl PartShape {
    pub fn max_radius(&self) -> f64 {
        self.radius_top.max(self.radius_bottom)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum AttachNodeKind {
    Top,
    Bottom,
    Radial,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AttachNodeDef {
    pub id: String,
    pub kind: AttachNodeKind,
    pub offset: [f64; 3],
}

/// Modular capability components attached to a part definition.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type")]
pub enum PartModule {
    Command {
        reaction_torque_nm: f64,
        sas_capable: bool,
    },
    Tank {
        /// Map of resource_id -> capacity in m^3 (or units for massless EC).
        capacities: BTreeMap<String, f64>,
    },
    Engine {
        thrust_vac_n: f64,
        thrust_sl_n: f64,
        isp_vac_s: f64,
        isp_sl_s: f64,
        gimbal_deg: f64,
        #[serde(default)]
        min_throttle: f64,
        /// Propellant mass fractions (must sum to ~1.0).
        mixture: BTreeMap<String, f64>,
        #[serde(default = "default_plume_color")]
        plume_color_rgb: [f32; 3],
        #[serde(default = "default_plume_core")]
        plume_core_rgb: [f32; 3],
        /// Particulate soot density (0.0..=1.0) controlling dark carbon smoke opacity.
        #[serde(default = "default_soot_density")]
        soot_density: f32,
        /// Water-vapor / deluge steam ratio (0.0..=1.0) in exhaust and pad trench clouds.
        #[serde(default = "default_steam_ratio")]
        steam_ratio: f32,
        /// Exhaust smoke tint RGB.
        #[serde(default = "default_smoke_color")]
        smoke_color_rgb: [f32; 3],
        /// Nozzle exit static pressure in Pascals (drives Prandtl-Meyer expansion ratio p_e / p_amb).
        #[serde(default = "default_nozzle_exit_pressure")]
        nozzle_exit_pressure_pa: f64,
    },
    Decoupler {
        ejection_impulse_ns: f64,
    },
    AeroSurface {
        lift_coeff: f64,
        drag_coeff: f64,
        control_authority: f64,
    },
    Parachute {
        deployed_cd: f64,
        deploy_area_m2: f64,
        min_pressure_pa: f64,
    },
    HeatShield {
        ablator_kg: f64,
        emissivity: f64,
    },
    Fairing {
        fairing_radius_m: f64,
        fairing_height_m: f64,
        ejection_impulse_ns: f64,
    },
    Science {
        experiment_id: String,
        base_value: f64,
    },
}

fn default_plume_color() -> [f32; 3] {
    [1.0, 0.65, 0.25]
}

fn default_plume_core() -> [f32; 3] {
    [1.0, 0.96, 0.88]
}

fn default_soot_density() -> f32 {
    0.15
}

fn default_steam_ratio() -> f32 {
    0.55
}

fn default_smoke_color() -> [f32; 3] {
    [0.92, 0.90, 0.87]
}

fn default_nozzle_exit_pressure() -> f64 {
    65_000.0
}

/// Complete declarative rocket part definition from `data/parts/*.toml`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PartDef {
    pub id: String,
    pub name: String,
    pub category: PartCategory,
    #[serde(default)]
    pub description: String,
    pub dry_mass_kg: f64,
    pub dimensions: PartShape,
    #[serde(default)]
    pub attach_nodes: Vec<AttachNodeDef>,
    pub drag_cd: f64,
    pub cross_section_m2: f64,
    pub max_temp_k: f64,
    #[serde(default = "default_rgb")]
    pub color_rgb: [f32; 3],
    #[serde(default = "default_accent")]
    pub accent_rgb: [f32; 3],
    /// Optional flight-hardware PBR material class override (e.g. `"white_paint"`, `"sofi_foam"`,
    /// `"stainless"`, `"aluminum"`, `"nozzle_metal"`, `"heatshield"`, `"gold_foil"`,
    /// `"thermal_blanket"`, `"solar_glass"`). When `None`, `part_meshes` picks sensible defaults.
    #[serde(default)]
    pub material: Option<String>,
    /// Optional external glTF 2.0 binary mesh path (`.glb`, relative to `data/`) for zero-Rust modding!
    #[serde(default)]
    pub mesh: Option<String>,
    /// Uniform scale factor applied to external `.glb` mesh (default `1.0`).
    #[serde(default = "default_mesh_scale")]
    pub mesh_scale: f32,
    #[serde(default)]
    pub modules: Vec<PartModule>,
}

fn default_mesh_scale() -> f32 {
    1.0
}

fn default_accent() -> [f32; 3] {
    [0.25, 0.28, 0.34]
}

impl PartDef {
    pub fn node(&self, kind: AttachNodeKind) -> Option<&AttachNodeDef> {
        self.attach_nodes.iter().find(|n| n.kind == kind)
    }

    pub fn is_engine(&self) -> bool {
        self.modules
            .iter()
            .any(|m| matches!(m, PartModule::Engine { .. }))
    }

    pub fn is_decoupler(&self) -> bool {
        self.modules
            .iter()
            .any(|m| matches!(m, PartModule::Decoupler { .. }))
    }

    pub fn is_parachute(&self) -> bool {
        self.modules
            .iter()
            .any(|m| matches!(m, PartModule::Parachute { .. }))
    }

    pub fn has_command(&self) -> bool {
        self.modules
            .iter()
            .any(|m| matches!(m, PartModule::Command { .. }))
    }

    pub fn is_fairing(&self) -> bool {
        self.modules
            .iter()
            .any(|m| matches!(m, PartModule::Fairing { .. }))
    }

    pub fn is_science(&self) -> bool {
        self.modules
            .iter()
            .any(|m| matches!(m, PartModule::Science { .. }))
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PartsFile {
    pub parts: Vec<PartDef>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum AttachMode {
    Root,
    Top,
    Bottom,
    Radial,
}

/// One placed part (or symmetry group) inside a `VesselBlueprint`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PartInstance {
    pub uid: u64,
    pub part_id: String,
    pub parent_uid: Option<u64>,
    pub attach_mode: AttachMode,
    /// Offset relative to parent part's center in vessel local coordinates (+Y = up/nose).
    pub local_offset: [f64; 3],
    /// Local Euler rotation in degrees `[pitch_x, roll_y, yaw_z]` set via VAB WASD/QE rotation.
    #[serde(default)]
    pub local_rotation_deg: [f32; 3],
    #[serde(default = "default_symmetry")]
    pub symmetry_count: u8,
    #[serde(default)]
    pub stage_index: u32,
    #[serde(default = "default_fill")]
    pub fuel_fill_ratio: f64,
}

fn default_symmetry() -> u8 {
    1
}

fn default_fill() -> f64 {
    1.0
}

/// Complete serializable vessel blueprint loaded from / saved to `data/vessels/*.toml`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VesselBlueprint {
    pub name: String,
    #[serde(default)]
    pub description: String,
    #[serde(default = "default_target_body")]
    pub target_body_id: String,
    pub parts: Vec<PartInstance>,
}

fn default_target_body() -> String {
    "terran".to_string()
}

impl VesselBlueprint {
    pub fn to_toml_string(&self) -> Result<String, toml::ser::Error> {
        toml::to_string_pretty(self)
    }

    pub fn from_toml_str(s: &str) -> Result<Self, toml::de::Error> {
        toml::from_str(s)
    }

    pub fn next_uid(&self) -> u64 {
        self.parts.iter().map(|p| p.uid).max().unwrap_or(0) + 1
    }

    pub fn max_stage(&self) -> u32 {
        self.parts.iter().map(|p| p.stage_index).max().unwrap_or(0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    #[test]
    fn loads_new_fairings_and_science_parts_from_structural_toml() {
        let structural_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .parent()
            .unwrap()
            .join("data/parts/structural.toml");
        let text = std::fs::read_to_string(&structural_path).expect("read structural.toml");
        let parsed: PartsFile = toml::from_str(&text).expect("parse structural.toml");

        let by_id: BTreeMap<&str, &PartDef> =
            parsed.parts.iter().map(|p| (p.id.as_str(), p)).collect();

        let f125 = by_id.get("fairing_125").expect("fairing_125 present");
        assert!(f125.is_fairing());
        assert!(!f125.is_science());
        assert_eq!(f125.category, PartCategory::Aero);

        let f250 = by_id.get("fairing_250").expect("fairing_250 present");
        assert!(f250.is_fairing());
        assert_eq!(f250.category, PartCategory::Aero);

        let thermo = by_id
            .get("sci_thermometer")
            .expect("sci_thermometer present");
        assert!(thermo.is_science());
        assert!(!thermo.is_fairing());
        assert_eq!(thermo.category, PartCategory::Utility);

        let spec = by_id
            .get("sci_spectrometer")
            .expect("sci_spectrometer present");
        assert!(spec.is_science());
        assert_eq!(spec.category, PartCategory::Utility);
    }

    #[test]
    fn part_instance_defaults_local_rotation_deg() {
        let toml_str = r#"
uid = 1
part_id = "pod_mk1"
attach_mode = "Root"
local_offset = [0.0, 0.0, 0.0]
"#;
        let inst: PartInstance = toml::from_str(toml_str).expect("deserialize PartInstance");
        assert_eq!(inst.local_rotation_deg, [0.0, 0.0, 0.0]);
    }
}
