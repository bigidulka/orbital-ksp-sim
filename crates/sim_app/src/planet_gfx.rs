#[path = "planet_gfx/bake.rs"]
mod bake;
#[path = "planet_gfx/mesh.rs"]
mod mesh;
#[path = "planet_gfx/render.rs"]
mod render;

pub use render::PlanetGfx;

use glam::{Mat3, Vec3};

pub(super) const EARTH_TEX_W: i32 = 4096;
pub(super) const EARTH_TEX_H: i32 = 2048;
pub(super) const SPHERE_LON_SEGS: usize = 128;
pub(super) const SPHERE_LAT_SEGS: usize = 64;
pub(super) const CLIPMAP_SECTORS: usize = 64;
pub(super) const CLIPMAP_RINGS: usize = 42;
pub(super) const CLIPMAP_MAX_ALT_M: f32 = 75_000.0;

pub(super) const SKY_VERT_SRC: &str = include_str!("shaders/sky.vert");
pub(super) const SKY_FRAG_SRC: &str = include_str!("shaders/sky.frag");
pub(super) const STAR_VERT_SRC: &str = include_str!("shaders/star.vert");
pub(super) const STAR_FRAG_SRC: &str = include_str!("shaders/star.frag");
pub(super) const EARTH_BAKE_VERT_SRC: &str = include_str!("shaders/earth_bake.vert");
pub(super) const EARTH_BAKE_FRAG_SRC: &str = include_str!("shaders/earth_bake.frag");
pub(super) const EARTH_VERT_SRC: &str = include_str!("shaders/earth.vert");
pub(super) const EARTH_FRAG_SRC: &str = include_str!("shaders/earth.frag");
pub(super) const TERRAIN_VERT_SRC: &str = include_str!("shaders/terrain.vert");
pub(super) const TERRAIN_FRAG_SRC: &str = include_str!("shaders/terrain.frag");
pub(super) const ATMO_VERT_SRC: &str = include_str!("shaders/atmo.vert");
pub(super) const ATMO_FRAG_SRC: &str = include_str!("shaders/atmo.frag");

/// Lightweight, self-contained parameters describing the rendered planet, atmosphere, and sky dome.
#[derive(Debug, Clone, Copy)]
pub struct PlanetRenderParams {
    pub enabled: bool,
    pub center: Vec3,         // planet center in current render coordinates (floating origin in Flight, Vec3::ZERO in Map)
    pub radius: f32,          // planet radius in current render units (meters in Flight, km in Map)
    pub atmo_top_radius: f32, // e.g. radius + atmo_max_alt (or radius * 1.035 visual shell)
    #[allow(dead_code)]
    pub rotation_rad: f32,    // planet spin angle around +Y (encoded in body_basis)
    pub body_basis: Mat3,     // orthonormal transform from planet body-fixed texture space -> render space
    pub sun_dir: Vec3,        // unit vector toward Sun in render space
    pub time_s: f32,          // elapsed seconds for slow cloud drift
    pub altitude_norm: f32,   // 0.0 on launchpad .. 1.0 in deep space (blends sky dome & star visibility!)
    pub draw_stars: bool,     // true in Flight & Map, false in Hangar
    pub is_map_mode: bool,    // true in 3D Orbital Map for ALL 11 bodies (even when enabled == false)
}

impl Default for PlanetRenderParams {
    fn default() -> Self {
        Self {
            enabled: false,
            center: Vec3::ZERO,
            radius: 600_000.0,
            atmo_top_radius: 625_000.0,
            rotation_rad: 0.0,
            body_basis: Mat3::IDENTITY,
            sun_dir: Vec3::new(0.75, 0.35, 0.56).normalize(),
            time_s: 0.0,
            altitude_norm: 0.0,
            draw_stars: false,
            is_map_mode: false,
        }
    }
}

pub(super) struct SkyUniforms {
    pub inv_vp_centered: Option<glow::UniformLocation>,
    pub sun_dir: Option<glow::UniformLocation>,
    pub local_up: Option<glow::UniformLocation>,
    pub altitude_norm: Option<glow::UniformLocation>,
    pub planet_enabled: Option<glow::UniformLocation>,
    pub time_s: Option<glow::UniformLocation>,
}

pub(super) struct StarUniforms {
    pub view_proj: Option<glow::UniformLocation>,
    pub time_s: Option<glow::UniformLocation>,
    pub star_vis: Option<glow::UniformLocation>,
    pub twinkle_amt: Option<glow::UniformLocation>,
}

pub(super) struct EarthUniforms {
    pub view_proj: Option<glow::UniformLocation>,
    pub planet_center: Option<glow::UniformLocation>,
    pub radius: Option<glow::UniformLocation>,
    pub body_basis: Option<glow::UniformLocation>,
    pub albedo_tex: Option<glow::UniformLocation>,
    pub aux_tex: Option<glow::UniformLocation>,
    pub camera_pos: Option<glow::UniformLocation>,
    pub sun_dir: Option<glow::UniformLocation>,
    pub time_s: Option<glow::UniformLocation>,
    pub atmo_strength: Option<glow::UniformLocation>,
}

pub(super) struct TerrainUniforms {
    pub view_proj: Option<glow::UniformLocation>,
    pub planet_center: Option<glow::UniformLocation>,
    pub radius: Option<glow::UniformLocation>,
    pub anchor_up: Option<glow::UniformLocation>,
    pub anchor_east: Option<glow::UniformLocation>,
    pub anchor_north: Option<glow::UniformLocation>,
    pub ksc_offset: Option<glow::UniformLocation>,
    pub alt_m: Option<glow::UniformLocation>,
    pub camera_pos: Option<glow::UniformLocation>,
    pub sun_dir: Option<glow::UniformLocation>,
    pub time_s: Option<glow::UniformLocation>,
    pub fade_alpha: Option<glow::UniformLocation>,
    pub engine_light_pos: Option<glow::UniformLocation>,
    pub engine_light_col: Option<glow::UniformLocation>,
}

pub(super) struct AtmoUniforms {
    pub view_proj: Option<glow::UniformLocation>,
    pub planet_center: Option<glow::UniformLocation>,
    pub radius: Option<glow::UniformLocation>,
    pub atmo_radius: Option<glow::UniformLocation>,
    pub camera_pos: Option<glow::UniformLocation>,
    pub sun_dir: Option<glow::UniformLocation>,
    pub altitude_norm: Option<glow::UniformLocation>,
}

pub(super) unsafe fn compile_program(
    gl: &glow::Context,
    vert_src: &str,
    frag_src: &str,
) -> Result<glow::Program, String> {
    super::compile_program(gl, vert_src, frag_src)
}
