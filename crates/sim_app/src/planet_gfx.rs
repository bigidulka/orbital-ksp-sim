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
pub(super) const PLANET_SURFACE_VERT_SRC: &str = include_str!("shaders/planet_surface.vert");
pub(super) const PLANET_SURFACE_FRAG_SRC: &str = include_str!("shaders/planet_surface.frag");

/// Visual inclination of Jovian's ring plane around body-fixed X (keeps equatorial orbits out of the ring sheet).
pub const JOVIAN_RING_TILT_DEG: f32 = 22.0;

pub(super) const RING_VERT_SRC: &str = r#"#version 330 core
layout (location = 0) in vec2 a_uv;

uniform mat4 u_view_proj;
uniform vec3 u_planet_center;
uniform float u_radius;
uniform mat3 u_body_basis;

out vec2 v_ring_xz;
out vec3 v_world_pos;

void main() {
    // Expand unit quad [-1, 1]^2 to outer ring radius (2.35 * R_planet) in tilted ring XZ plane
    float outer_r = u_radius * 2.35;
    vec3 local_p = vec3(a_uv.x * outer_r, 0.0, a_uv.y * outer_r);
    vec3 world_p = u_planet_center + u_body_basis * local_p;
    v_ring_xz = a_uv * 2.35;
    v_world_pos = world_p;
    gl_Position = u_view_proj * vec4(world_p, 1.0);
}
"#;

pub(super) const RING_FRAG_SRC: &str = r#"#version 330 core
in vec2 v_ring_xz;
in vec3 v_world_pos;

uniform vec3 u_planet_center;
uniform float u_radius;
uniform mat3 u_body_basis;
uniform vec3 u_sun_dir;
uniform vec3 u_camera_pos;
uniform vec3 u_primary_col;
uniform vec3 u_secondary_col;

out vec4 frag_color;

void main() {
    float r = length(v_ring_xz);
    const float R_INNER = 1.28;
    const float R_OUTER = 2.30;
    if (r < R_INNER || r > R_OUTER) {
        discard;
    }

    float t = clamp((r - R_INNER) / (R_OUTER - R_INNER), 0.0, 1.0);
    float inner_fade = smoothstep(R_INNER, R_INNER + 0.07, r);
    float outer_fade = 1.0 - smoothstep(R_OUTER - 0.09, R_OUTER, r);

    // Multi-frequency concentric ice/dust ringlet bands + Cassini-style resonance gap
    float band_a = 0.5 + 0.5 * sin(t * 68.0 + sin(t * 17.0) * 1.4);
    float band_b = 0.5 + 0.5 * sin(t * 175.0 - 0.9);
    float band_c = 0.5 + 0.5 * cos(t * 27.0 + 0.4);
    float cassini_gap = 1.0 - 0.88 * exp(-pow((t - 0.57) / 0.036, 2.0));
    float encke_gap = 1.0 - 0.62 * exp(-pow((t - 0.83) / 0.015, 2.0));
    float inner_c_ring = smoothstep(0.0, 0.16, t) * 0.65 + 0.35;

    float density = (0.34 + 0.38 * band_a + 0.16 * band_b + 0.12 * band_c)
                  * inner_c_ring * cassini_gap * encke_gap;
    float alpha = clamp(density * inner_fade * outer_fade * 0.82, 0.0, 0.88);

    // Smooth near-camera plane fade (< 400 m to ring plane -> translucent ice mist, never an opaque wall)
    vec3 ring_normal = normalize(u_body_basis[1]);
    float dist_to_plane = abs(dot(u_camera_pos - u_planet_center, ring_normal));
    float near_plane_fade = smoothstep(30.0, 400.0, dist_to_plane);
    alpha *= mix(0.14, 1.0, near_plane_fade);
    if (alpha < 0.01) {
        discard;
    }

    // Ring particle albedo palette: warm cream/ochre dust + icy inner ringlets tinted by host planet
    vec3 warm_cream = mix(vec3(0.84, 0.77, 0.64), u_primary_col * 1.15, 0.38);
    vec3 dust_band  = mix(vec3(0.56, 0.47, 0.36), u_secondary_col * 1.05, 0.32);
    vec3 ice_tint   = vec3(0.88, 0.86, 0.82);
    vec3 albedo = mix(dust_band, warm_cream, band_a * 0.72 + band_c * 0.28);
    albedo = mix(albedo, ice_tint, smoothstep(0.62, 0.92, band_b) * 0.35);

    // Analytic planet shadow cylinder cast onto the ring plane
    vec3 rel_p = (v_world_pos - u_planet_center) / max(u_radius, 1e-3);
    vec3 sun_dir = normalize(u_sun_dir);
    float along_sun = dot(rel_p, sun_dir);
    float shadow = 1.0;
    if (along_sun < 0.0) {
        float perp = length(rel_p - sun_dir * along_sun);
        shadow = smoothstep(0.96, 1.04, perp);
    }

    // Forward/backscattering phase brightness for translucent ice crystals
    vec3 view_dir = normalize(u_camera_pos - v_world_pos);
    float cos_phase = dot(-view_dir, sun_dir);
    float fwd_scatter = 1.0 + 0.38 * pow(max(cos_phase, 0.0), 3.0);
    float lit_factor = mix(0.055, 1.08 * fwd_scatter, shadow);

    vec3 col = albedo * lit_factor;
    frag_color = vec4(clamp(col, vec3(0.0), vec3(2.2)), alpha);
}
"#;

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
    pub body_style: u32,      // 0 = Terran 4K baked, 1 = Ares red desert/polar, 2 = Cythera violet-gold clouds, 3 = Jovian banded gas giant, 4 = Thalassa ocean moon, 5 = Cratered regolith/ice
    pub primary_color: [f32; 3],   // body surface_color from TOML
    pub secondary_color: [f32; 3], // body land_color from TOML
    pub atmo_tint: [f32; 3],       // body atmo_color from TOML
    pub has_rings: bool,           // true for Jovian (banded translucent ring disk!)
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
            body_style: 0,
            primary_color: [0.16, 0.42, 0.68],
            secondary_color: [0.24, 0.52, 0.28],
            atmo_tint: [0.35, 0.64, 0.98],
            has_rings: false,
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
    pub atmo_tint: Option<glow::UniformLocation>,
    pub atmo_strength: Option<glow::UniformLocation>,
}

impl SkyUniforms {
    pub(super) unsafe fn query(gl: &glow::Context, p: glow::Program) -> Self {
        use glow::HasContext;
        Self {
            inv_vp_centered: gl.get_uniform_location(p, "u_inv_vp_centered"),
            sun_dir: gl.get_uniform_location(p, "u_sun_dir"),
            local_up: gl.get_uniform_location(p, "u_local_up"),
            altitude_norm: gl.get_uniform_location(p, "u_altitude_norm"),
            planet_enabled: gl.get_uniform_location(p, "u_planet_enabled"),
            time_s: gl.get_uniform_location(p, "u_time_s"),
            atmo_tint: gl.get_uniform_location(p, "u_atmo_tint"),
            atmo_strength: gl.get_uniform_location(p, "u_atmo_strength"),
        }
    }
}

pub(super) struct StarUniforms {
    pub view_proj: Option<glow::UniformLocation>,
    pub time_s: Option<glow::UniformLocation>,
    pub star_vis: Option<glow::UniformLocation>,
    pub twinkle_amt: Option<glow::UniformLocation>,
}

impl StarUniforms {
    pub(super) unsafe fn query(gl: &glow::Context, p: glow::Program) -> Self {
        use glow::HasContext;
        Self {
            view_proj: gl.get_uniform_location(p, "u_view_proj"),
            time_s: gl.get_uniform_location(p, "u_time_s"),
            star_vis: gl.get_uniform_location(p, "u_star_vis"),
            twinkle_amt: gl.get_uniform_location(p, "u_twinkle_amt"),
        }
    }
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
    pub body_style: Option<glow::UniformLocation>,
    pub primary_col: Option<glow::UniformLocation>,
    pub secondary_col: Option<glow::UniformLocation>,
    pub atmo_tint: Option<glow::UniformLocation>,
    pub has_rings: Option<glow::UniformLocation>,
    pub ring_tilt_rad: Option<glow::UniformLocation>,
}

impl EarthUniforms {
    pub(super) unsafe fn query(gl: &glow::Context, p: glow::Program) -> Self {
        use glow::HasContext;
        Self {
            view_proj: gl.get_uniform_location(p, "u_view_proj"),
            planet_center: gl.get_uniform_location(p, "u_planet_center"),
            radius: gl.get_uniform_location(p, "u_radius"),
            body_basis: gl.get_uniform_location(p, "u_body_basis"),
            albedo_tex: gl.get_uniform_location(p, "u_albedo_tex"),
            aux_tex: gl.get_uniform_location(p, "u_aux_tex"),
            camera_pos: gl.get_uniform_location(p, "u_camera_pos"),
            sun_dir: gl.get_uniform_location(p, "u_sun_dir"),
            time_s: gl.get_uniform_location(p, "u_time_s"),
            atmo_strength: gl.get_uniform_location(p, "u_atmo_strength"),
            body_style: gl.get_uniform_location(p, "u_body_style"),
            primary_col: gl.get_uniform_location(p, "u_primary_col"),
            secondary_col: gl.get_uniform_location(p, "u_secondary_col"),
            atmo_tint: gl.get_uniform_location(p, "u_atmo_tint"),
            has_rings: gl.get_uniform_location(p, "u_has_rings"),
            ring_tilt_rad: gl.get_uniform_location(p, "u_ring_tilt_rad"),
        }
    }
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

impl TerrainUniforms {
    pub(super) unsafe fn query(gl: &glow::Context, p: glow::Program) -> Self {
        use glow::HasContext;
        Self {
            view_proj: gl.get_uniform_location(p, "u_view_proj"),
            planet_center: gl.get_uniform_location(p, "u_planet_center"),
            radius: gl.get_uniform_location(p, "u_radius"),
            anchor_up: gl.get_uniform_location(p, "u_anchor_up"),
            anchor_east: gl.get_uniform_location(p, "u_anchor_east"),
            anchor_north: gl.get_uniform_location(p, "u_anchor_north"),
            ksc_offset: gl.get_uniform_location(p, "u_ksc_offset"),
            alt_m: gl.get_uniform_location(p, "u_alt_m"),
            camera_pos: gl.get_uniform_location(p, "u_camera_pos"),
            sun_dir: gl.get_uniform_location(p, "u_sun_dir"),
            time_s: gl.get_uniform_location(p, "u_time_s"),
            fade_alpha: gl.get_uniform_location(p, "u_fade_alpha"),
            engine_light_pos: gl.get_uniform_location(p, "u_engine_light_pos"),
            engine_light_col: gl.get_uniform_location(p, "u_engine_light_col"),
        }
    }
}

pub(super) struct AtmoUniforms {
    pub view_proj: Option<glow::UniformLocation>,
    pub planet_center: Option<glow::UniformLocation>,
    pub radius: Option<glow::UniformLocation>,
    pub atmo_radius: Option<glow::UniformLocation>,
    pub camera_pos: Option<glow::UniformLocation>,
    pub sun_dir: Option<glow::UniformLocation>,
    pub altitude_norm: Option<glow::UniformLocation>,
    pub atmo_tint: Option<glow::UniformLocation>,
}

impl AtmoUniforms {
    pub(super) unsafe fn query(gl: &glow::Context, p: glow::Program) -> Self {
        use glow::HasContext;
        Self {
            view_proj: gl.get_uniform_location(p, "u_view_proj"),
            planet_center: gl.get_uniform_location(p, "u_planet_center"),
            radius: gl.get_uniform_location(p, "u_radius"),
            atmo_radius: gl.get_uniform_location(p, "u_atmo_radius"),
            camera_pos: gl.get_uniform_location(p, "u_camera_pos"),
            sun_dir: gl.get_uniform_location(p, "u_sun_dir"),
            altitude_norm: gl.get_uniform_location(p, "u_altitude_norm"),
            atmo_tint: gl.get_uniform_location(p, "u_atmo_tint"),
        }
    }
}

pub(super) struct RingUniforms {
    pub view_proj: Option<glow::UniformLocation>,
    pub planet_center: Option<glow::UniformLocation>,
    pub radius: Option<glow::UniformLocation>,
    pub body_basis: Option<glow::UniformLocation>,
    pub sun_dir: Option<glow::UniformLocation>,
    pub camera_pos: Option<glow::UniformLocation>,
    pub primary_col: Option<glow::UniformLocation>,
    pub secondary_col: Option<glow::UniformLocation>,
}

impl RingUniforms {
    pub(super) unsafe fn query(gl: &glow::Context, p: glow::Program) -> Self {
        use glow::HasContext;
        Self {
            view_proj: gl.get_uniform_location(p, "u_view_proj"),
            planet_center: gl.get_uniform_location(p, "u_planet_center"),
            radius: gl.get_uniform_location(p, "u_radius"),
            body_basis: gl.get_uniform_location(p, "u_body_basis"),
            sun_dir: gl.get_uniform_location(p, "u_sun_dir"),
            camera_pos: gl.get_uniform_location(p, "u_camera_pos"),
            primary_col: gl.get_uniform_location(p, "u_primary_col"),
            secondary_col: gl.get_uniform_location(p, "u_secondary_col"),
        }
    }
}

pub(super) struct PlanetSurfaceUniforms {
    pub view_proj: Option<glow::UniformLocation>,
    pub light_vp: Option<glow::UniformLocation>,
    pub planet_center: Option<glow::UniformLocation>,
    pub body_basis: Option<glow::UniformLocation>,
    pub camera_pos: Option<glow::UniformLocation>,
    pub sun_dir: Option<glow::UniformLocation>,
    pub sun_vis: Option<glow::UniformLocation>,
    pub time_s: Option<glow::UniformLocation>,
    pub atmo_strength: Option<glow::UniformLocation>,
    pub atmo_tint: Option<glow::UniformLocation>,
    pub primary_col: Option<glow::UniformLocation>,
    pub body_style: Option<glow::UniformLocation>,
    pub alt_m: Option<glow::UniformLocation>,
    pub engine_light_pos: Option<glow::UniformLocation>,
    pub engine_light_col: Option<glow::UniformLocation>,
    pub shadow_map: Option<glow::UniformLocation>,
    pub shadow_enabled: Option<glow::UniformLocation>,
}

impl PlanetSurfaceUniforms {
    pub(super) unsafe fn query(gl: &glow::Context, p: glow::Program) -> Self {
        use glow::HasContext;
        Self {
            view_proj: gl.get_uniform_location(p, "u_view_proj"),
            light_vp: gl.get_uniform_location(p, "u_light_vp"),
            planet_center: gl.get_uniform_location(p, "u_planet_center"),
            body_basis: gl.get_uniform_location(p, "u_body_basis"),
            camera_pos: gl.get_uniform_location(p, "u_camera_pos"),
            sun_dir: gl.get_uniform_location(p, "u_sun_dir"),
            sun_vis: gl.get_uniform_location(p, "u_sun_vis"),
            time_s: gl.get_uniform_location(p, "u_time_s"),
            atmo_strength: gl.get_uniform_location(p, "u_atmo_strength"),
            atmo_tint: gl.get_uniform_location(p, "u_atmo_tint"),
            primary_col: gl.get_uniform_location(p, "u_primary_col"),
            body_style: gl.get_uniform_location(p, "u_body_style"),
            alt_m: gl.get_uniform_location(p, "u_alt_m"),
            engine_light_pos: gl.get_uniform_location(p, "u_engine_light_pos"),
            engine_light_col: gl.get_uniform_location(p, "u_engine_light_col"),
            shadow_map: gl.get_uniform_location(p, "u_shadow_map"),
            shadow_enabled: gl.get_uniform_location(p, "u_shadow_enabled"),
        }
    }
}

pub(super) unsafe fn compile_program(
    gl: &glow::Context,
    vert_src: &str,
    frag_src: &str,
) -> Result<glow::Program, String> {
    super::compile_program(gl, vert_src, frag_src)
}
