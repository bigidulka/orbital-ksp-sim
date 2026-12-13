#[path = "planet_gfx/bake.rs"]
mod bake;
#[path = "planet_gfx/mesh.rs"]
mod mesh;
#[path = "planet_gfx/render.rs"]
mod render;

pub use render::PlanetGfx;
pub(crate) use render::wave_phases;
pub(crate) use bake::{set_atlas_source, surface_key};

use crate::quadtree_planet::{latest_surface_shading_frame, SurfaceShadingFrame};
use glam::{Mat3, Mat4, Vec3};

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
uniform float u_sky_body;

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

    // Sky-neighbour pass (far plane, no depth buffer of its own): hide the ring arc that runs
    // behind the planet by intersecting the view ray with the planet sphere analytically.
    if (u_sky_body > 0.5) {
        vec3 ro = (u_camera_pos - u_planet_center) / max(u_radius, 1e-3);
        vec3 seg = rel_p - ro;
        float seg_len = max(length(seg), 1e-6);
        float bq = dot(ro, seg) / seg_len;
        float disc = bq * bq - (dot(ro, ro) - 1.0);
        if (disc > 0.0) {
            float t_hit = -bq - sqrt(disc);
            if (t_hit > 0.0 && t_hit < seg_len) {
                discard;
            }
        }
    }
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
    pub pad_dir: Vec3,
    pub enabled: bool,
    pub center: Vec3,         // planet center in current render coordinates (floating origin in Flight, Vec3::ZERO in Map)
    pub radius: f32,          // planet radius in current render units (meters in Flight, km in Map)
    pub atmo_top_radius: f32, // e.g. radius + atmo_max_alt (or radius * 1.035 visual shell)
    #[allow(dead_code)]
    pub rotation_rad: f32,    // planet spin angle around +Y (encoded in body_basis)
    pub body_basis: Mat3,     // orthonormal transform from planet body-fixed texture space -> render space
    pub sun_dir: Vec3,        // unit vector toward Sun in render space
    pub time_s: f64,          // elapsed seconds for slow cloud drift
    pub altitude_norm: f32,   // 0.0 on launchpad .. 1.0 in deep space (blends sky dome & star visibility!)
    pub draw_stars: bool,     // true in Flight & Map, false in Hangar
    pub is_map_mode: bool,    // true in 3D Orbital Map for ALL 11 bodies (even when enabled == false)
    pub terrain_key: u64,
    pub body_style: u32,      // 0 = Terran 4K baked, 1 = Ares red desert/polar, 2 = Cythera violet-gold clouds, 3 = Jovian banded gas giant, 4 = Thalassa ocean moon, 5 = Cratered regolith/ice
    pub primary_color: [f32; 3],   // body surface_color from TOML
    pub secondary_color: [f32; 3], // body land_color from TOML
    pub atmo_tint: [f32; 3],       // body atmo_color from TOML
    pub has_rings: bool,           // true for Jovian (banded translucent ring disk!)
}

impl Default for PlanetRenderParams {
    fn default() -> Self {
        Self {
            pad_dir: Vec3::X,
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
            terrain_key: 0,
            body_style: 0,
            primary_color: [0.16, 0.42, 0.68],
            secondary_color: [0.24, 0.52, 0.28],
            atmo_tint: [0.35, 0.64, 0.98],
            has_rings: false,
        }
    }
}

/// A distant neighbouring planet or moon shown in the flight sky (blue `Terran` rising over
/// `Selene`, ringed `Jovian` filling the sky of `Thalassa` & `Cryon`, `Selene` above `Terran`).
#[derive(Debug, Clone, Copy)]
pub struct NeighborBodyRender {
    pub dir: Vec3,           // unit direction from camera in render space
    pub angular_radius: f32, // apparent angular radius in radians
    pub primary_color: [f32; 3],
    pub secondary_color: [f32; 3],
    pub atmo_tint: [f32; 3],
    pub has_atmo: bool,
    pub has_rings: bool,
    pub terrain_key: u64,
    pub body_style: u32,
}

/// Render-space distance at which neighbour bodies are instanced (depth is clamped to the far plane).
const NEIGHBOR_SKY_DISTANCE: f32 = 1.0e6;
/// Smallest drawn angular radius (~1.5 px at 2720x1680): far planets stay crisp star-like discs.
const NEIGHBOR_MIN_ANGULAR_RADIUS: f32 = 9.0e-4;
/// Slow visual spin of neighbour bodies around the shared polar axis (rad / s of render time).
const NEIGHBOR_SPIN_RAD_PER_S: f64 = 0.0012;

/// Map one `NeighborBodyRender` to sphere parameters at `NEIGHBOR_SKY_DISTANCE` that subtend exactly
/// its apparent angular radius. `sky_frame` is the inertial render frame (polar axis = +Y column)
/// captured by `draw_background`, so the body keeps a stable orientation while the vessel moves.
/// Returns `None` for degenerate input (zero direction, non-finite or non-positive size).
pub(super) fn neighbor_render_params(
    n: &NeighborBodyRender,
    camera_pos: Vec3,
    sun_dir: Vec3,
    time_s: f64,
    sky_frame: Mat3,
) -> Option<PlanetRenderParams> {
    let dir = n.dir.try_normalize()?;
    if !n.angular_radius.is_finite() || n.angular_radius <= 0.0 {
        return None;
    }
    let ang = n.angular_radius.clamp(NEIGHBOR_MIN_ANGULAR_RADIUS, 1.35);
    let radius = NEIGHBOR_SKY_DISTANCE * ang.sin();
    let spin = (time_s * NEIGHBOR_SPIN_RAD_PER_S).rem_euclid(std::f64::consts::TAU) as f32
        + n.body_style as f32 * 1.7;
    Some(PlanetRenderParams {
        pad_dir: Vec3::X,
        enabled: true,
        center: camera_pos + dir * NEIGHBOR_SKY_DISTANCE,
        radius,
        atmo_top_radius: if n.has_atmo { radius * 1.05 } else { radius },
        rotation_rad: spin,
        body_basis: sky_frame * Mat3::from_rotation_y(spin),
        sun_dir,
        time_s,
        altitude_norm: 1.0,
        draw_stars: false,
        is_map_mode: false,
        terrain_key: n.terrain_key,
        body_style: n.body_style,
        primary_color: n.primary_color,
        secondary_color: n.secondary_color,
        atmo_tint: if n.has_atmo { n.atmo_tint } else { [0.0; 3] },
        has_rings: n.has_rings,
    })
}

impl PlanetGfx {
    /// Render distant neighbouring planets & moons as crisp lit spheres in the flight sky. Call right
    /// after `draw_background`: every body is drawn at the far plane (`GL_LEQUAL`, no depth writes),
    /// so terrain, the focused planet and the vessel always occlude it, while the focused planet's
    /// atmosphere and rings (drawn later) composite on top. Reuses `earth_program` (surface, clouds,
    /// craters, phases), `atmo_program` (limb halo, auroras) and `ring_program`.
    ///
    /// `neighbors` are drawn in slice order: pass them far-to-near so nearer bodies overlap farther
    /// ones. In a daytime atmosphere the discs are veiled by the sky like the real daytime Moon.
    #[allow(dead_code)]
    pub fn draw_neighbor_bodies(
        &self,
        gl: &glow::Context,
        view_proj: Mat4,
        camera_pos: Vec3,
        sun_dir: Vec3,
        time_s: f64,
        neighbors: &[NeighborBodyRender],
    ) {
        use glow::HasContext;
        if neighbors.is_empty() {
            return;
        }
        let (sky_frame, sky_veil) = self.sky_ctx.get();
        // Camera forward = xyz of the clip-space w row (perspective projections only)
        let forward = Vec3::new(view_proj.x_axis.w, view_proj.y_axis.w, view_proj.z_axis.w).try_normalize();

        unsafe {
            gl.enable(glow::DEPTH_CLAMP);
            gl.depth_range_f32(1.0, 1.0);
            gl.blend_color(sky_veil, sky_veil, sky_veil, sky_veil);
        }
        self.sky_body.set(true);
        for n in neighbors {
            let Some(params) = neighbor_render_params(n, camera_pos, sun_dir, time_s, sky_frame) else {
                continue;
            };
            // Skip bodies entirely behind the camera (generous 83 deg half-frustum + body + ring extent)
            if let Some(fwd) = forward {
                let extent = (params.radius / NEIGHBOR_SKY_DISTANCE).asin() * if n.has_rings { 2.4 } else { 1.1 };
                let to_body = (params.center - camera_pos) / NEIGHBOR_SKY_DISTANCE;
                if to_body.dot(fwd) < (1.45 + extent).min(std::f32::consts::PI).cos() {
                    continue;
                }
            }
            self.draw_earth(gl, view_proj, camera_pos, &params);
            self.draw_atmosphere(gl, view_proj, camera_pos, &params);
            self.draw_rings(gl, view_proj, camera_pos, &params);
        }
        self.sky_body.set(false);
        unsafe {
            gl.depth_range_f32(0.0, 1.0);
            gl.disable(glow::DEPTH_CLAMP);
            gl.disable(glow::BLEND);
            gl.depth_func(glow::LESS);
            gl.depth_mask(true);
        }
    }
}

/// Auroral oval kind per procedural world style: `1.0` emerald (Terran, Thalassa), `2.0` violet
/// (Jovian), `0.0` none.
pub(super) fn aurora_kind(body_style: u32) -> f32 {
    match body_style {
        0 | 4 => 1.0,
        3 => 2.0,
        _ => 0.0,
    }
}

/// Exact body-fixed shading lattice for `planet_surface.frag`. Uses the f64-derived frame stashed by
/// the quadtree builder this frame whenever it describes the same body orientation as `planet`;
/// otherwise reconstructs an (f32-accurate) frame from `planet` itself.
pub(super) fn surface_shading_frame(planet: &PlanetRenderParams) -> SurfaceShadingFrame {
    let bf_from_local = planet.body_basis.transpose();
    if let Some(frame) = latest_surface_shading_frame() {
        let drift = (frame.bf_from_local.x_axis - bf_from_local.x_axis).abs().max_element()
            .max((frame.bf_from_local.y_axis - bf_from_local.y_axis).abs().max_element())
            .max((frame.bf_from_local.z_axis - bf_from_local.z_axis).abs().max_element());
        if drift < 0.01 {
            return frame;
        }
    }
    SurfaceShadingFrame::from_body_frame(
        bf_from_local.as_dmat3(),
        (bf_from_local * -planet.center).as_dvec3(),
    )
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
    pub orbit_phase: Option<glow::UniformLocation>,
    pub view_proj: Option<glow::UniformLocation>,
    pub planet_center: Option<glow::UniformLocation>,
    pub radius: Option<glow::UniformLocation>,
    pub body_basis: Option<glow::UniformLocation>,
    pub albedo_tex: Option<glow::UniformLocation>,
    pub aux_tex: Option<glow::UniformLocation>,
    pub atlas: Option<glow::UniformLocation>,
    pub atlas_ready: Option<glow::UniformLocation>,
    pub planet_seed: Option<glow::UniformLocation>,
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
            atlas: gl.get_uniform_location(p, "u_atlas"),
            atlas_ready: gl.get_uniform_location(p, "u_atlas_ready"),
            orbit_phase: gl.get_uniform_location(p, "u_orbit_phase"),
            planet_seed: gl.get_uniform_location(p, "u_planet_seed"),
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
    pub body_basis: Option<glow::UniformLocation>,
    pub time_s: Option<glow::UniformLocation>,
    pub aurora: Option<glow::UniformLocation>,
    pub sky_body: Option<glow::UniformLocation>,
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
            body_basis: gl.get_uniform_location(p, "u_body_basis"),
            time_s: gl.get_uniform_location(p, "u_time_s"),
            aurora: gl.get_uniform_location(p, "u_aurora"),
            sky_body: gl.get_uniform_location(p, "u_sky_body"),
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
    pub sky_body: Option<glow::UniformLocation>,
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
            sky_body: gl.get_uniform_location(p, "u_sky_body"),
        }
    }
}

pub(super) struct PlanetSurfaceUniforms {
    pub wave_phase: Option<glow::UniformLocation>,
    pub chop_phase: Option<glow::UniformLocation>,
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
    pub bf_from_local: Option<glow::UniformLocation>,
    pub lattice_hi: Option<glow::UniformLocation>,
    pub lattice_lo: Option<glow::UniformLocation>,
    pub planet_seed: Option<glow::UniformLocation>,
    pub pad_dir: Option<glow::UniformLocation>,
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
            bf_from_local: gl.get_uniform_location(p, "u_bf_from_local"),
            lattice_hi: gl.get_uniform_location(p, "u_lattice_hi"),
            lattice_lo: gl.get_uniform_location(p, "u_lattice_lo"),
            planet_seed: gl.get_uniform_location(p, "u_planet_seed"),
            pad_dir: gl.get_uniform_location(p, "u_pad_dir"),
            wave_phase: gl.get_uniform_location(p, "u_wave_phase"),
            chop_phase: gl.get_uniform_location(p, "u_chop_phase"),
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

#[cfg(test)]
mod tests {
    use super::*;

    fn neighbor(dir: Vec3, angular_radius: f32) -> NeighborBodyRender {
        NeighborBodyRender {
            dir,
            angular_radius,
            primary_color: [0.16, 0.42, 0.68],
            secondary_color: [0.24, 0.52, 0.28],
            atmo_tint: [0.35, 0.64, 0.98],
            has_atmo: true,
            has_rings: false,
            terrain_key: 0,
            body_style: 0,
        }
    }

    #[test]
    fn neighbor_params_preserve_direction_and_apparent_size() {
        let cam = Vec3::new(12.0, -3.0, 40.0);
        let sun = Vec3::new(0.6, 0.3, 0.74).normalize();
        let dir = Vec3::new(0.3, 0.8, -0.52);
        for ang in [0.004_f32, 0.03, 0.218, 0.9] {
            let p = neighbor_render_params(&neighbor(dir, ang), cam, sun, 10.0, Mat3::IDENTITY)
                .expect("valid neighbour");
            let to_body = p.center - cam;
            assert!((to_body.normalize() - dir.normalize()).length() < 1e-5);
            // A sphere of radius R at distance D subtends asin(R / D)
            let apparent = (p.radius / to_body.length()).asin();
            assert!((apparent - ang).abs() < 1e-4 * ang.max(0.01), "{apparent} vs {ang}");
            assert!(p.enabled && p.atmo_top_radius > p.radius * 1.0005);
            assert!((p.body_basis.determinant() - 1.0).abs() < 1e-4);
        }
        // Sub-pixel bodies are inflated to a crisp minimum disc instead of flickering
        let tiny = neighbor_render_params(&neighbor(dir, 1.0e-5), cam, sun, 0.0, Mat3::IDENTITY).unwrap();
        assert!((tiny.radius / NEIGHBOR_SKY_DISTANCE).asin() >= NEIGHBOR_MIN_ANGULAR_RADIUS * 0.999);
        // Airless bodies get no atmosphere shell or tint
        let mut moon = neighbor(dir, 0.01);
        moon.has_atmo = false;
        let m = neighbor_render_params(&moon, cam, sun, 0.0, Mat3::IDENTITY).unwrap();
        assert_eq!(m.atmo_top_radius, m.radius);
        assert_eq!(m.atmo_tint, [0.0; 3]);
    }

    #[test]
    fn neighbor_params_reject_degenerate_input() {
        let sun = Vec3::X;
        for bad in [
            neighbor(Vec3::ZERO, 0.01),
            neighbor(Vec3::Y, 0.0),
            neighbor(Vec3::Y, -0.2),
            neighbor(Vec3::Y, f32::NAN),
            neighbor(Vec3::new(f32::NAN, 0.0, 1.0), 0.01),
        ] {
            assert!(neighbor_render_params(&bad, Vec3::ZERO, sun, 0.0, Mat3::IDENTITY).is_none());
        }
    }

    #[test]
    fn aurora_only_on_terran_thalassa_and_jovian() {
        assert_eq!([0, 1, 2, 3, 4, 5].map(aurora_kind), [1.0, 0.0, 0.0, 2.0, 1.0, 0.0]);
    }

    #[test]
    fn fallback_shading_frame_splits_body_origin_on_the_4096_m_lattice() {
        // A planet whose orientation no stashed quadtree frame can match (fresh test thread)
        let basis = Mat3::from_rotation_y(0.7) * Mat3::from_rotation_x(-0.3);
        let planet = PlanetRenderParams {
            enabled: true,
            center: Vec3::new(1_200.0, -203_456.0, 87.0),
            radius: 200_000.0,
            body_basis: basis,
            ..PlanetRenderParams::default()
        };
        let frame = surface_shading_frame(&planet);
        let origin_bf = basis.transpose() * -planet.center;
        assert!((frame.lattice_hi + frame.lattice_lo - origin_bf).length() < 0.05);
        for c in frame.lattice_hi.to_array() {
            assert_eq!(c % 4096.0, 0.0, "lattice_hi must be an exact multiple of 4096 m");
        }
        for c in frame.lattice_lo.to_array() {
            assert!((0.0..4096.0).contains(&c));
        }
        // bf_from_local is the inverse rotation of body_basis
        let round_trip = frame.bf_from_local * basis;
        assert!((round_trip.x_axis - Vec3::X).length() < 1e-5 && (round_trip.z_axis - Vec3::Z).length() < 1e-5);
    }
}
