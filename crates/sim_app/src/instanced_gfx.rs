//! Static GPU Instancing Engine for 500+ Part Megastructures (`KSP_POSTMORTEM_INVARIANTS.md` §1).
//!
//! Eliminates per-frame CPU vertex transformation for spacecraft parts:
//! - Each unique `(part_id, catalog_rev)` mesh is uploaded **once** into a persistent
//!   `GL_STATIC_DRAW` VBO + VAO (per-vertex attributes `loc 0..2`, divisor `0`).
//! - Per-frame part instances stream only compact 80-byte [`PartInstanceGpu`] structs
//!   (`Mat4` column-major transform + `tint_rgba` heat/selection/hover/ghost payload) into a
//!   shared `GL_STREAM_DRAW` instance VBO (per-instance attributes `loc 3..7`, divisor `1`).
//! - Both the 2048×2048 directional shadow pass (`draw_shadow_pass`) and the full PBR / IBL /
//!   PCF-Shadow / Engine-Light color pass (`draw_solid_pass`) execute via
//!   `glDrawArraysInstanced` — rendering a 500-part rocket in ~10–30 draw calls at 100+ FPS.
//! - Stale `catalog_rev` GPU buffers/VAOs are purged automatically on TOML hot-reload (`R`).

use crate::scene::part_meshes::{
    bake_mesh_cavity_ao, build_eva_astronaut_mesh, pack_mat_alpha, EVA_ASTRONAUT_MESH_ID,
    MAT_REGOLITH, MAT_SOLAR_GLASS,
};
use crate::scene::MeshVertex;
use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec3};
use glow::HasContext;
use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::mem::size_of;

/// Tint mode encoded in [`PartInstanceGpu::tint_rgba`]`[3]`: no tint override.
pub const TINT_MODE_NONE: f32 = 0.0;
/// Tint mode: additive / emissive tint (`rgb = glow/tint color`, `a in (0.0, 1.0]` = strength).
#[allow(dead_code)]
pub const TINT_MODE_HEAT_OR_ADDITIVE: f32 = 1.0;
/// Tint mode: VAB warm-gold selection highlight (matches `part_meshes::MeshTint::Selected`).
#[allow(dead_code)]
pub const TINT_MODE_SELECTED: f32 = 2.0;
/// Tint mode: VAB cyan-green hover highlight (matches `part_meshes::MeshTint::Hovered`).
#[allow(dead_code)]
pub const TINT_MODE_HOVERED: f32 = 3.0;
/// Tint mode: VAB placement ghost preview (`rgb` = valid green or invalid red tint, `a = 4.0`).
#[allow(dead_code)]
pub const TINT_MODE_GHOST: f32 = 4.0;
/// Tint mode: 3D surface boulder/crystal scatter (`rgb` = biome albedo tint, `a = 5.0`).
#[allow(dead_code)]
pub const TINT_MODE_SCATTER_TINT: f32 = 5.0;

/// Reserved static GPU mesh keys for deterministic planetary surface boulders/crystals.
#[allow(dead_code)]
pub const SCATTER_MESH_ROCK_ID: &str = "__scatter_boulder_rock";
#[allow(dead_code)]
pub const SCATTER_MESH_ICE_ID: &str = "__scatter_boulder_ice";
#[allow(dead_code)]
pub const SCATTER_MESH_REV: u64 = 0x5CA7_7E20;
/// Mesh revisions at or above this base are reserved for built-in procedural meshes (scatter boulders,
/// ice crystals, EVA astronaut). They are independent of the TOML catalog, so they are never purged on
/// hot-reload and never advance the tracked catalog revision.
pub const RESERVED_MESH_REV_BASE: u64 = 0x5CA7_0000;

/// Is `rev` a built-in procedural mesh revision rather than a TOML catalog revision?
#[inline]
pub fn is_reserved_mesh_rev(rev: u64) -> bool {
    rev >= RESERVED_MESH_REV_BASE
}

/// Build the geometry behind a reserved procedural mesh key, or `None` for ordinary catalog parts.
#[allow(dead_code)]
pub fn build_reserved_mesh(part_id: &str) -> Option<Vec<MeshVertex>> {
    match part_id {
        SCATTER_MESH_ROCK_ID => Some(build_scatter_boulder_mesh(false)),
        SCATTER_MESH_ICE_ID => Some(build_scatter_boulder_mesh(true)),
        EVA_ASTRONAUT_MESH_ID => Some(build_eva_astronaut_mesh()),
        _ => None,
    }
}

/// Per-frame shared lighting environment passed into [`InstancedPartGfx::draw_solid_pass`].
#[derive(Debug, Clone, Copy)]
pub struct InstancedLightEnv {
    pub planet_bounce: Vec3,
    pub sun_vis: f32,
    pub engine_throttle: f32,
    pub spot_pos: [Vec3; 4],
    pub spot_dir: [Vec3; 4],
    pub spot_color: Vec3,
    pub spot_count: i32,
}

impl Default for InstancedLightEnv {
    fn default() -> Self {
        Self {
            planet_bounce: Vec3::new(0.24, 0.54, 0.96),
            sun_vis: 1.0,
            engine_throttle: 0.0,
            spot_pos: [Vec3::ZERO; 4],
            spot_dir: [Vec3::NEG_Y; 4],
            spot_color: Vec3::ZERO,
            spot_count: 0,
        }
    }
}

/// Real-time reentry plasma shell & directional thermal-glow parameters supplied per frame.
#[derive(Debug, Clone, Copy)]
pub struct PlasmaRenderParams {
    /// Incoming airflow direction in local render frame (points INTO velocity vector `v_air_hat`).
    pub airflow_dir: Vec3,
    /// Reentry plasma intensity `[0.0..=1.0]` derived from real Sutton–Graves heat flux (> 25 kW/m²).
    pub intensity: f32,
    /// Current Mach number (drives real Billig shock standoff distance `0.143 * exp(3.24 / M^2)`).
    pub mach: f32,
    /// Atmospheric gas plasma RGB color (from `AtmosphereDef::plasma_color_rgb` in TOML!).
    pub plasma_color: [f32; 3],
    /// Animation time in seconds (for supersonic plasma turbulence streaming downstream).
    pub time_s: f64,
}

impl Default for PlasmaRenderParams {
    fn default() -> Self {
        Self {
            airflow_dir: Vec3::Y,
            intensity: 0.0,
            mach: 1.0,
            plasma_color: [1.0, 0.56, 0.16],
            time_s: 0.0,
        }
    }
}

/// One per-instance GPU transform & tint payload (80 bytes, 16-byte aligned).
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct PartInstanceGpu {
    /// 64 bytes: column-major `Mat4` model matrix (`local part space -> render world space`).
    pub model_cols: [[f32; 4]; 4],
    /// 16 bytes: `rgb` = additive tint/heat/selection glow, `a` = tint mode/strength:
    /// - `a <= 0.0`: no tint
    /// - `0.0 < a <= 1.0`: heat / additive glow with strength `a` (plus subtle albedo heating shift)
    /// - `1.5..2.5` (`TINT_MODE_SELECTED`): VAB warm-gold selection highlight
    /// - `2.5..3.5` (`TINT_MODE_HOVERED`): VAB cyan-green hover highlight
    /// - `a >= 3.5` (`TINT_MODE_GHOST`): translucent-feel green/red VAB placement ghost
    pub tint_rgba: [f32; 4],
}

#[allow(dead_code)]
impl PartInstanceGpu {
    /// Create a plain (untinted) part instance from a model matrix.
    #[inline]
    pub fn from_mat4(model: Mat4) -> Self {
        Self {
            model_cols: model.to_cols_array_2d(),
            tint_rgba: [0.0, 0.0, 0.0, TINT_MODE_NONE],
        }
    }

    /// Create a part instance with explicit model matrix and raw `tint_rgba`.
    #[inline]
    pub fn with_tint(model: Mat4, tint_rgba: [f32; 4]) -> Self {
        Self {
            model_cols: model.to_cols_array_2d(),
            tint_rgba,
        }
    }

    /// Pack aerodynamic / reentry heating glow (`heat_01` clamped to `0.0..=1.0`).
    #[inline]
    pub fn pack_heat_tint(heat_01: f32) -> [f32; 4] {
        let h = if heat_01.is_finite() {
            heat_01.clamp(0.0, 1.0)
        } else {
            0.0
        };
        if h <= 0.02 {
            [0.0, 0.0, 0.0, TINT_MODE_NONE]
        } else {
            // Blazing orange-amber reentry glow scaled cleanly by heat intensity
            [0.75 * h, 0.24 * h, 0.04 * h, h]
        }
    }

    /// Pack VAB warm-gold selection highlight (matches `part_meshes::MeshTint::Selected`).
    #[inline]
    pub fn pack_selected_tint() -> [f32; 4] {
        [0.34, 0.28, 0.08, TINT_MODE_SELECTED]
    }

    /// Pack VAB cyan-green hover highlight (matches `part_meshes::MeshTint::Hovered`).
    #[inline]
    pub fn pack_hovered_tint() -> [f32; 4] {
        [0.14, 0.24, 0.24, TINT_MODE_HOVERED]
    }

    /// Pack VAB placement ghost preview (`valid = true` green, `false` red).
    #[inline]
    pub fn pack_ghost_tint(valid: bool) -> [f32; 4] {
        if valid {
            [0.18, 0.88, 0.42, TINT_MODE_GHOST]
        } else {
            [0.95, 0.20, 0.18, TINT_MODE_GHOST]
        }
    }

    /// Pack biome RGB albedo override for instanced 3D surface boulders / ice crystals (`a = 5.0`).
    #[inline]
    pub fn pack_scatter_tint(rgb: [f32; 3]) -> [f32; 4] {
        [
            rgb[0].clamp(0.02, 1.0),
            rgb[1].clamp(0.02, 1.0),
            rgb[2].clamp(0.02, 1.0),
            TINT_MODE_SCATTER_TINT,
        ]
    }

    /// Pack a custom additive RGB glow with strength `strength_01` in `(0.0..=1.0]`.
    #[inline]
    pub fn pack_additive_tint(rgb: [f32; 3], strength_01: f32) -> [f32; 4] {
        let s = if strength_01.is_finite() {
            strength_01.clamp(0.0, 1.0)
        } else {
            0.0
        };
        if s <= 1e-4 {
            [0.0, 0.0, 0.0, TINT_MODE_NONE]
        } else {
            [rgb[0].max(0.0), rgb[1].max(0.0), rgb[2].max(0.0), s]
        }
    }
}

/// CPU-side batch descriptor passed in `SceneGeometry::instanced_batches`.
#[derive(Debug, Clone)]
pub struct PartInstanceBatch {
    pub part_id: String,
    pub catalog_rev: u64,
    pub instances: Vec<PartInstanceGpu>,
}

/// Group arbitrary `(part_id, catalog_rev, PartInstanceGpu)` entries into `batches`, reusing
/// existing `Vec<PartInstanceBatch>` slots and their inner `Vec<PartInstanceGpu>` capacities!
///
/// - Clears each existing batch's `instances` (preserving its heap capacity and `part_id` `String`).
/// - Uses linear scan directly over `batches` while `batches.len() <= 32` (zero `HashMap`, zero
///   `String::to_owned()` on cache hit!), falling back to a small `HashMap<(&str, u64), usize>`
///   only when > 32 distinct part types appear in one frame.
/// - Preserves unused slots with `instances.is_empty()` across frames (`upload_frame_instances`
///   skips empty batches cleanly, so `part_id` allocations & `Vec` capacities stay warm).
#[allow(dead_code)]
pub fn build_instanced_batches_into<'a, I>(items: I, batches: &mut Vec<PartInstanceBatch>)
where
    I: IntoIterator<Item = (&'a str, u64, PartInstanceGpu)>,
{
    for batch in batches.iter_mut() {
        batch.instances.clear();
    }

    let mut fallback_index: Option<HashMap<(&'a str, u64), usize>> = None;

    for (part_id, catalog_rev, instance) in items {
        if let Some(map) = fallback_index.as_mut() {
            if let Some(&idx) = map.get(&(part_id, catalog_rev)) {
                batches[idx].instances.push(instance);
            } else if let Some(idx) = batches
                .iter()
                .position(|b| b.catalog_rev == catalog_rev && b.part_id == part_id)
            {
                map.insert((part_id, catalog_rev), idx);
                batches[idx].instances.push(instance);
            } else {
                let idx = batches.len();
                batches.push(PartInstanceBatch {
                    part_id: part_id.to_owned(),
                    catalog_rev,
                    instances: vec![instance],
                });
                map.insert((part_id, catalog_rev), idx);
            }
            continue;
        }

        if let Some(batch) = batches
            .iter_mut()
            .find(|b| b.catalog_rev == catalog_rev && b.part_id == part_id)
        {
            batch.instances.push(instance);
        } else {
            let idx = batches.len();
            batches.push(PartInstanceBatch {
                part_id: part_id.to_owned(),
                catalog_rev,
                instances: vec![instance],
            });
            if batches.len() > 32 {
                let mut map: HashMap<(&'a str, u64), usize> =
                    HashMap::with_capacity(batches.len() * 2);
                map.insert((part_id, catalog_rev), idx);
                fallback_index = Some(map);
            }
        }
    }
}

/// Group arbitrary `(part_id, catalog_rev, PartInstanceGpu)` entries into minimal draw batches.
///
/// All instances sharing `(part_id, catalog_rev)` are coalesced into a single [`PartInstanceBatch`],
/// preserving deterministic first-seen order so 500 identical parts collapse into 1 GPU draw call.
#[allow(dead_code)]
pub fn build_instanced_batches<'a, I>(items: I) -> Vec<PartInstanceBatch>
where
    I: IntoIterator<Item = (&'a str, u64, PartInstanceGpu)>,
{
    let mut batches = Vec::new();
    build_instanced_batches_into(items, &mut batches);
    batches
}

// ============================================================================
// GLSL 330 Core Instanced Shaders (Shadow Pass + Full PBR/IBL/PCF Solid Pass)
// ============================================================================

/// Instanced directional shadow-map vertex shader (`glDrawArraysInstanced`).
pub const INSTANCED_SHADOW_VERT_SRC: &str = r#"#version 330 core
layout (location = 0) in vec3 a_pos;
layout (location = 1) in vec3 a_normal;
layout (location = 2) in vec4 a_color;
layout (location = 3) in mat4 a_model;
layout (location = 7) in vec4 a_tint;

uniform mat4 u_light_vp;

void main() {
    gl_Position = u_light_vp * a_model * vec4(a_pos, 1.0);
}
"#;

/// Instanced directional shadow-map fragment shader (depth-only hardware write).
pub const INSTANCED_SHADOW_FRAG_SRC: &str = r#"#version 330 core
void main() {
    // Depth-only pass writes hardware gl_FragDepth automatically
}
"#;

/// Instanced aerospace PBR vertex shader: transforms local-space static part vertices on GPU
/// using per-instance `a_model` (locs 3..6), decodes packed `(mat_id, emissive)` from `a_color.a`,
/// and forwards `a_tint` (loc 7) to the fragment shader.
pub const INSTANCED_SOLID_VERT_SRC: &str = r#"#version 330 core
layout (location = 0) in vec3 a_pos;
layout (location = 1) in vec3 a_normal;
layout (location = 2) in vec4 a_color;
layout (location = 3) in mat4 a_model;
layout (location = 7) in vec4 a_tint;

uniform mat4 u_view_proj;
uniform mat4 u_light_vp;
uniform vec3 u_camera_pos;

out vec3 v_world_pos;
out vec3 v_local_pos;
out vec3 v_normal;
out vec4 v_color;
out vec4 v_tint;
out vec3 v_view_dir;
out vec4 v_light_space_pos;
flat out int v_mat_id;
out float v_emissive;
out vec3 v_local_n;
flat out vec3 v_axis_x;   // world direction of part-local +X
flat out vec3 v_axis_y;   // world direction of part-local +Y (lathe axis)
flat out float v_lathe_r; // exact skin radius at the provoking vertex (constant over a hull band)

void main() {
    vec4 world_pos4 = a_model * vec4(a_pos, 1.0);
    vec3 world_pos = world_pos4.xyz;
    // Exact cofactor/adjugate of upper 3x3 handles uniform & non-uniform scale cleanly
    // (e.g. retracted landing_leg) with zero determinant division (3x cheaper than inverse(mat3)!)
    mat3 m = mat3(a_model);
    vec3 c0 = cross(m[1], m[2]);
    vec3 c1 = cross(m[2], m[0]);
    vec3 c2 = cross(m[0], m[1]);
    mat3 normal_mat = mat3(c0, c1, c2);
    vec3 world_n = normalize(normal_mat * a_normal);

    int mid = clamp(int(floor(a_color.a * 0.5 + 0.0001)), 0, 15);
    v_mat_id = mid;
    v_emissive = clamp(a_color.a - 2.0 * float(mid), 0.0, 1.0);

    v_world_pos = world_pos;
    v_local_pos = a_pos;
    v_local_n = a_normal;
    v_axis_x = normalize(m[0]);
    v_axis_y = normalize(m[1]);
    v_lathe_r = length(a_pos.xz);
    v_normal = world_n;
    v_color = a_color;
    // The wake pass uses the spare RGB slots on atmospheric thermal instances.
    // Reconstruct the blackbody tint for the regular material shader.
    v_tint = a_tint.r <= -1.0 ? vec4(vec3(0.75,0.24,0.04) * a_tint.a, a_tint.a) : a_tint;
    v_view_dir = u_camera_pos - world_pos;
    v_light_space_pos = u_light_vp * world_pos4;
    gl_Position = u_view_proj * world_pos4;
}
"#;

/// Instanced full 15-Material Aerospace PBR / Dynamic Planetshine IBL / 4-Spot Night Floodlights /
/// Rotated 9-Tap Vogel-Disk PCF Shadow / Engine Firelight fragment shader,
/// with GPU-side `v_tint` heat glow, VAB selection/hover highlight, Fresnel hologram ghost,
/// and 3D biome scatter tinting.
pub const INSTANCED_SOLID_FRAG_SRC: &str = r#"#version 330 core
in vec3 v_world_pos;
in vec3 v_local_pos;
in vec3 v_normal;
in vec4 v_color;
in vec4 v_tint;
in vec3 v_view_dir;
in vec4 v_light_space_pos;
flat in int v_mat_id;
in float v_emissive;
in vec3 v_local_n;
flat in vec3 v_axis_x;
flat in vec3 v_axis_y;
flat in float v_lathe_r;

uniform vec3 u_sun_dir;
uniform vec3 u_earth_up;
uniform float u_earthshine_strength;
uniform float u_space_blend; // -1.0 = VAB Hangar interior, 0.0 = low atmosphere, 1.0 = orbital space
uniform vec3 u_engine_light_pos;
uniform vec3 u_engine_light_col;
uniform float u_hdr_enabled;
uniform float u_shadow_enabled;
uniform float u_time_s;
uniform vec3 u_airflow_dir;
uniform float u_heat_dir_strength;
uniform vec3 u_planet_bounce;
uniform float u_sun_vis;
uniform float u_engine_throttle;
uniform vec3 u_spot_pos[4];
uniform vec3 u_spot_dir[4];
uniform vec3 u_spot_color;
uniform int u_spot_count;
uniform sampler2D u_shadow_map;
uniform sampler2D u_detail_map;
uniform float u_has_detail_map;

out vec4 frag_color;

vec3 aces_tonemap(vec3 x) {
    const float a = 2.51;
    const float b = 0.03;
    const float c = 2.43;
    const float d = 0.59;
    const float e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0);
}

// Fast deterministic 2D hash & value noise for procedural aerospace micro-surfaces
float hash21(vec2 p) {
    p = fract(p * vec2(123.34, 456.21));
    p += dot(p, p + 45.32);
    return fract(p.x * p.y);
}

float vnoise2(vec2 p) {
    vec2 i = floor(p);
    vec2 f = fract(p);
    f = f * f * (3.0 - 2.0 * f);
    float a = hash21(i);
    float b = hash21(i + vec2(1.0, 0.0));
    float c = hash21(i + vec2(0.0, 1.0));
    float d = hash21(i + vec2(1.0, 1.0));
    return mix(mix(a, b, f.x), mix(c, d, f.x), f.y);
}

float tri_noise(vec3 p, vec3 bw) {
    float n_x = bw.x > 0.04 ? vnoise2(p.zy) * bw.x : 0.0;
    float n_y = bw.y > 0.04 ? vnoise2(p.xz) * bw.y : 0.0;
    float n_z = bw.z > 0.04 ? vnoise2(p.xy) * bw.z : 0.0;
    return n_x + n_y + n_z;
}

// Triplanar sample of the procedural 512x512 RGBA8 PBR detail atlas:
// xy = tangent-space detail normal [-1, 1], z = roughness micro-variation [-0.5, 0.5], w = seam/rivet AO [0, 1]
vec4 sample_detail_triplanar(vec3 p, vec3 bw, float scale) {
    if (u_has_detail_map < 0.5) {
        return vec4(0.0, 0.0, 0.0, 1.0);
    }
    vec3 sp = p * scale;
    vec4 s = vec4(0.0);
    if (bw.x > 0.04) s += texture(u_detail_map, sp.zy) * bw.x;
    if (bw.y > 0.04) s += texture(u_detail_map, sp.xz) * bw.y;
    if (bw.z > 0.04) s += texture(u_detail_map, sp.xy) * bw.z;
    return vec4(s.rg * 2.0 - 1.0, s.b - 0.5, s.a);
}

// Analytic Procedural IBL Environment Reflection along R = reflect(-V, N)
// Driven by dynamic u_planet_bounce + u_sun_vis so every planet/moon reflects its true albedo!
vec3 sample_env_ibl(
    vec3 r_dir,
    float roughness,
    vec3 sun_dir,
    vec3 up_dir,
    float space_blend,
    vec3 planet_bounce,
    float sun_vis
) {
    float r_up = dot(r_dir, up_dir);
    float r_sun = max(dot(r_dir, sun_dir), 0.0);
    float blur = clamp(roughness, 0.05, 0.96);
    float sv = clamp(sun_vis, 0.0, 1.0);
    vec3 pb = max(planet_bounce, vec3(0.01));

    if (space_blend < -0.5) {
        vec3 floor_col = vec3(0.24, 0.25, 0.27);
        vec3 wall_col  = vec3(0.32, 0.36, 0.42);
        vec3 ceil_col  = vec3(0.42, 0.48, 0.56);
        vec3 env = mix(floor_col, wall_col, smoothstep(-0.25 - blur * 0.25, 0.20 + blur * 0.25, r_up));
        env = mix(env, ceil_col, smoothstep(0.25, 0.85, r_up));

        float sky_band = smoothstep(0.56 - blur * 0.22, 0.84, r_up);
        float strip_x = 0.5 + 0.5 * cos(r_dir.x * 11.0);
        float strip_z = smoothstep(-0.85, -0.35, -abs(r_dir.z));
        env += vec3(1.05, 1.08, 1.14) * sky_band * mix(0.46, 0.98, strip_x * (1.0 - blur * 0.55));
        float back_win = smoothstep(0.32, 0.80, -r_dir.z) * smoothstep(-0.05, 0.45, r_up) * (1.0 - smoothstep(0.55, 0.85, r_up));
        env += vec3(0.98, 1.02, 1.10) * back_win * (1.0 - blur * 0.48) * 0.85 * (0.4 + 0.6 * strip_z);
        float floor_bounce = exp(-abs(r_up + 0.14) * mix(9.0, 2.5, blur));
        env += vec3(0.28, 0.29, 0.30) * floor_bounce * (0.55 - blur * 0.30);
        return env;
    }

    float sp = clamp(space_blend, 0.0, 1.0);
    float sun_lit = smoothstep(-0.22, 0.45, dot(up_dir, sun_dir)) * sv;

    vec3 atmo_env = vec3(0.0);
    if (sp < 0.999) {
        vec3 sky_tint = mix(vec3(0.28, 0.48, 0.80), pb * 0.65 + vec3(0.22), 0.35);
        vec3 atmo_zenith  = sky_tint * (0.12 + 0.88 * sun_lit);
        vec3 atmo_horizon = mix(vec3(0.76, 0.82, 0.90), pb * 0.55 + vec3(0.45), 0.35) * (0.10 + 0.90 * sun_lit);
        vec3 atmo_ground  = mix(vec3(0.26, 0.27, 0.25), pb * 0.35 + vec3(0.16), 0.40) * (0.14 + 0.86 * sun_lit);
        float h_band = exp(-abs(r_up) * mix(11.0, 2.4, blur));
        atmo_env = mix(atmo_ground, atmo_zenith, smoothstep(-0.08 - blur * 0.2, 0.12 + blur * 0.25, r_up));
        atmo_env = mix(atmo_env, atmo_horizon, h_band * (0.82 - blur * 0.28));
    }

    vec3 orbit_env = vec3(0.0);
    if (sp > 0.001) {
        vec3 space_sky = vec3(0.010, 0.015, 0.026);
        float cloud_swirl = smoothstep(0.35, 0.75, 0.5 + 0.5 * sin(r_dir.x * 5.2 + r_dir.z * 3.8));
        vec3 body_base = pb * mix(0.24, 1.12, sun_lit);
        vec3 body_hi   = mix(pb * 1.35 + vec3(0.12), vec3(0.82, 0.88, 0.96), 0.32) * mix(0.22, 1.02, sun_lit);
        vec3 body_hemi = mix(body_base, body_hi, cloud_swirl * (0.36 * (1.0 - blur * 0.6)));
        float limb_glow = exp(-abs(r_up + 0.16) * mix(12.0, 3.0, blur)) * (0.20 + 0.80 * sun_lit);
        orbit_env = mix(body_hemi, space_sky, smoothstep(-0.22 - blur * 0.22, 0.04 + blur * 0.22, r_up));
        orbit_env += (pb * 1.15 + vec3(0.14, 0.18, 0.24)) * limb_glow * (0.78 - blur * 0.35);
    }

    vec3 env = mix(atmo_env, orbit_env, sp);
    float sun_exp = mix(140.0, 10.0, blur);
    env += vec3(1.85, 1.72, 1.54) * pow(r_sun, sun_exp) * mix(1.45, 0.18, blur) * sv;
    return env;
}

// Fast analytical hemisphere diffuse IBL driven by dynamic u_planet_bounce + u_sun_vis
vec3 sample_env_diffuse_hemi(
    vec3 n_dir,
    vec3 sun_dir,
    vec3 up_dir,
    float space_blend,
    vec3 planet_bounce,
    float sun_vis
) {
    float n_up = dot(n_dir, up_dir);
    float t_up = smoothstep(-0.55, 0.65, n_up);
    if (space_blend < -0.5) {
        vec3 floor_col = vec3(0.27, 0.28, 0.30);
        vec3 ceil_col  = vec3(0.56, 0.61, 0.68);
        return mix(floor_col, ceil_col, t_up);
    }
    float sp = clamp(space_blend, 0.0, 1.0);
    float sv = clamp(sun_vis, 0.0, 1.0);
    float sun_lit = smoothstep(-0.22, 0.45, dot(up_dir, sun_dir)) * sv;
    vec3 pb = max(planet_bounce, vec3(0.01));

    vec3 atmo_g = mix(vec3(0.28, 0.29, 0.27), pb * 0.36 + vec3(0.16), 0.38) * (0.14 + 0.86 * sun_lit);
    vec3 atmo_s = mix(vec3(0.50, 0.60, 0.76), pb * 0.55 + vec3(0.32), 0.35) * (0.12 + 0.88 * sun_lit);
    vec3 atmo_d = mix(atmo_g, atmo_s, t_up);

    vec3 body_d = pb * mix(0.18, 1.08, sun_lit);
    vec3 space_d = vec3(0.012, 0.018, 0.032);
    vec3 orbit_d = mix(body_d, space_d, smoothstep(-0.35, 0.35, n_up));
    return mix(atmo_d, orbit_d, sp);
}

// Procedural machined aluminum aerospace panel seams, rivets, and brushed grain on one 2D projection plane
vec4 panel_detail_2d(vec2 uv, float metallic) {
    vec2 cell_uv = uv * vec2(0.85, 0.58);
    vec2 g = fract(cell_uv);
    vec2 cell_id = floor(cell_uv);

    float dx = min(g.x, 1.0 - g.x);
    float dy = min(g.y, 1.0 - g.y);
    float seam_x = 1.0 - smoothstep(0.005, 0.018, dx);
    float seam_y = 1.0 - smoothstep(0.004, 0.016, dy);
    float seam = max(seam_x, seam_y);

    float bevel = (smoothstep(0.010, 0.032, dy) - smoothstep(0.032, 0.068, dy)) * 0.42;

    vec2 riv_uv = fract(cell_uv * 10.0);
    float riv_dot = 1.0 - smoothstep(0.12, 0.24, length(riv_uv - 0.5));
    float near_edge_x = (1.0 - smoothstep(0.035, 0.082, abs(dx - 0.048)));
    float near_edge_y = (1.0 - smoothstep(0.035, 0.082, abs(dy - 0.048)));
    float rivets = riv_dot * max(near_edge_x, near_edge_y);

    float brush = vnoise2(vec2(uv.x * 38.0, uv.y * 5.0)) - 0.5;
    float micro = vnoise2(uv * 20.0) - 0.5;
    float panel_var = (hash21(cell_id) - 0.5) * mix(0.016, 0.038, metallic);
    float grain = mix(micro, brush, metallic) + panel_var;

    return vec4(seam, rivets, grain, bevel);
}

// Machined triangular isogrid: exact interior mapping of bevelled pockets between 0/60/120-degree ribs.
// `uv` = (pockets around the axis, metres up the hull); `vt` / `lt` = view & sun directions in the
// (azimuth, up, outward) hull frame. Yields the relief normal `tn` in that frame, cavity occlusion and
// the pocket's own sun visibility (rib walls cast real shadows onto the pocket floor).
void isogrid_relief(vec2 uv, float pitch, float px, vec3 vt, vec3 lt, out vec3 tn, out float ao, out float lit) {
    float row = pitch * 0.8660254;
    float rib = clamp(pitch * 0.066, 0.005, 0.018); // half rib width
    float depth = pitch * 0.15;

    // Trilinear lattice coordinates; every unit step crosses one rib family
    float cy = uv.y / row;
    float cx = uv.x - 0.5 * cy;
    vec3 f = fract(vec3(cx, cy, cx + cy));
    bool upright = f.x + f.y < 1.0;
    vec3 wall = (upright ? vec3(f.x, f.y, 1.0 - f.z) : vec3(1.0 - f.x, 1.0 - f.y, f.z)) * row - rib;
    float s = upright ? 1.0 : -1.0;
    vec2 g0 = s * vec2(0.8660254, -0.5);
    vec2 g1 = s * vec2(0.0, 1.0);
    vec2 g2 = s * vec2(-0.8660254, -0.5);

    float edge = min(wall.x, min(wall.y, wall.z)); // > 0 inside the pocket mouth
    vec2 g_edge = edge == wall.x ? g0 : (edge == wall.y ? g1 : g2);
    float mouth = smoothstep(-px * 0.6, px * 0.6, edge);

    // Follow the view ray down the pocket to its floor or first rib wall
    vec2 slide = -vt.xy / max(vt.z, 0.14);
    vec3 rate = vec3(dot(g0, slide), dot(g1, slide), dot(g2, slide));
    vec3 hit = max(wall, vec3(0.0)) / max(-rate, vec3(1e-4));
    float first = min(hit.x, min(hit.y, hit.z));
    float z = min(first, depth);
    vec2 g_hit = first == hit.x ? g0 : (first == hit.y ? g1 : g2);
    vec3 gap = max(wall, vec3(0.0)) + rate * z; // distance left to each wall at the hit point
    float near_wall = max(min(gap.x, min(gap.y, gap.z)), 0.0);
    float on_wall = 1.0 - smoothstep(depth * 0.90, depth * 1.02, first);

    // Walk back up towards the sun: shadowed if the ray meets a rib before leaving the mouth
    vec2 climb = lt.xy / max(lt.z, 0.06) * z;
    vec3 exit_gap = gap + vec3(dot(g0, climb), dot(g1, climb), dot(g2, climb));
    float sun = smoothstep(-0.10, 0.10, min(exit_gap.x, min(exit_gap.y, exit_gap.z)) / depth);

    vec2 fillet = g_edge * (1.0 - smoothstep(0.0, depth * 0.45, near_wall)) * 0.55;
    vec3 pocket_n = normalize(mix(vec3(fillet, 1.0), vec3(g_hit * 1.6, 0.45), on_wall));
    float chamfer = smoothstep(-rib * 0.62, -rib * 0.12, edge);
    vec3 rib_n = normalize(vec3(g_edge * chamfer * 0.75, 1.0));

    tn = normalize(mix(rib_n, pocket_n, mouth));
    float cavity = mix(0.50, 0.92, smoothstep(0.0, depth * 1.5, near_wall)) * mix(1.0, 0.82, z / depth);
    ao = mix(1.0, cavity, mouth);
    lit = mix(1.0, sun, mouth);
}

// 3D value noise (cheaper than triplanar, and free of stretching on oblique facets)
float rock_noise(vec3 p) {
    float k = floor(p.z);
    float f = fract(p.z);
    vec2 slice = vec2(37.0, 17.0);
    return mix(vnoise2(p.xy + k * slice), vnoise2(p.xy + (k + 1.0) * slice), f * f * (3.0 - 2.0 * f));
}

// Fractured rock height field: four octaves in two rigidly rotated frames that hide the noise lattice
float rock_height(vec3 p) {
    const mat3 R = mat3(0.00, 0.80, 0.60, -0.80, 0.36, -0.48, -0.60, -0.48, 0.64);
    vec3 q = R * p;
    vec3 r = R * q;
    return rock_noise(q * 3.4) * 0.44 + abs(rock_noise(r * 6.1 + 3.7) - 0.5) * 0.40
        + rock_noise(q * 14.3 + 8.1) * 0.16 + rock_noise(r * 31.0) * 0.075;
}

// Crumpled polyimide film: pillowed facet tilt (xy) that snaps at each crease + crease distance (z)
vec3 foil_facet(vec2 p) {
    vec2 ip = floor(p);
    vec2 fp = p - ip;
    float d1 = 8.0;
    float d2 = 8.0;
    vec2 id = ip;
    vec2 to_core = vec2(0.0);
    for (int j = -1; j <= 1; ++j) {
        for (int i = -1; i <= 1; ++i) {
            vec2 g = vec2(float(i), float(j));
            vec2 r = g + vec2(hash21(ip + g), hash21(ip + g + 17.31)) - fp;
            float d = dot(r, r);
            if (d < d1) {
                d2 = d1;
                d1 = d;
                to_core = r;
                id = ip + g;
            } else {
                d2 = min(d2, d);
            }
        }
    }
    vec2 tilt = vec2(hash21(id + 3.17), hash21(id + 8.71)) * 2.0 - 1.0;
    return vec3(tilt * 0.75 - to_core * 1.15, sqrt(d2) - sqrt(d1));
}

// 9-tap rotated Vogel-disk PCF shadow sampling with tight normal/slope bias & soft frustum border fade
float sample_shadow_pcf(vec4 light_space_pos, vec3 n, vec3 l) {
    if (u_shadow_enabled < 0.5) {
        return 1.0;
    }
    vec3 proj = light_space_pos.xyz / max(light_space_pos.w, 1e-5);
    proj = proj * 0.5 + 0.5;

    if (proj.z > 1.0 || proj.z < 0.0 || proj.x < 0.0 || proj.x > 1.0 || proj.y < 0.0 || proj.y > 1.0) {
        return 1.0;
    }

    float ndotl = max(dot(n, l), 0.0);
    float bias = max(0.00045 * (1.0 - ndotl), 0.00018);

    vec2 texel = 1.0 / vec2(textureSize(u_shadow_map, 0));
    float angle = hash21(gl_FragCoord.xy) * 6.2831853;
    float ca = cos(angle);
    float sa = sin(angle);
    mat2 rot = mat2(ca, -sa, sa, ca);

    float shadow = 0.0;
    const float GOLDEN_ANGLE = 2.39996323;
    const float FILTER_RADIUS = 1.65;

    for (int i = 0; i < 9; ++i) {
        float r = sqrt((float(i) + 0.5) / 9.0) * FILTER_RADIUS;
        float theta = float(i) * GOLDEN_ANGLE;
        vec2 disk = vec2(cos(theta), sin(theta)) * r;
        vec2 offset = (rot * disk) * texel;
        float pcf_depth = texture(u_shadow_map, proj.xy + offset).r;
        shadow += (proj.z - bias <= pcf_depth) ? 1.0 : 0.0;
    }
    shadow /= 9.0;

    vec2 edge_d = min(proj.xy, vec2(1.0) - proj.xy);
    float edge_fade = smoothstep(0.0, 0.06, min(edge_d.x, edge_d.y));
    return mix(1.0, shadow, edge_fade);
}

// GGX microfacet specular BRDF helper (shared by sun + night floodlight spot lights)
vec3 ggx_direct_brdf(
    vec3 albedo,
    float metallic,
    float roughness,
    vec3 f0,
    vec3 n,
    vec3 v,
    vec3 l,
    float ndotv,
    float ndotl,
    float spec_clamp
) {
    vec3 h = normalize(l + v);
    float ndoth = max(dot(n, h), 0.0);
    float vdoth = max(dot(v, h), 0.0);

    float a = roughness * roughness;
    float a2 = a * a;
    float denom = ndoth * ndoth * (a2 - 1.0) + 1.0;
    float d_ggx = a2 / (3.14159265 * denom * denom + 1e-5);
    float k = (roughness + 1.0) * (roughness + 1.0) * 0.125;
    float g_v = ndotv / (ndotv * (1.0 - k) + k);
    float g_l = ndotl / (ndotl * (1.0 - k) + k);
    float g_smith = g_v * g_l;

    float omvh = 1.0 - vdoth;
    float omvh2 = omvh * omvh;
    vec3 fresnel = f0 + (1.0 - f0) * (omvh2 * omvh2 * omvh);

    vec3 spec_brdf = (d_ggx * g_smith * fresnel) / max(4.0 * ndotv * ndotl, 0.015);
    vec3 spec_clamped = min(spec_brdf, vec3(spec_clamp));
    vec3 kd = (vec3(1.0) - fresnel) * (1.0 - metallic * 0.65);
    return kd * albedo * 0.96 + spec_clamped * 0.86;
}

// Apply per-instance GPU tint (scatter tint, Fresnel hologram ghost, selection/hover, or heat glow)
void apply_instance_tint(
    inout vec3 albedo,
    inout float emissive,
    inout int mat_id,
    out vec3 extra_glow,
    out bool is_ghost,
    vec4 tint,
    vec3 n,
    vec3 world_pos,
    float ndotv,
    float time_s
) {
    extra_glow = vec3(0.0);
    is_ghost = false;
    float mode = tint.a;
    if (mode <= 0.001) {
        return;
    }

    if (abs(mode - 5.0) < 0.25) {
        // TINT_MODE_SCATTER_TINT: biome RGB albedo override for 3D boulders / ice crystals
        // modulated by the baked cavity AO / strata luminance carried in the vertex colour
        float baked = dot(albedo, vec3(0.30, 0.59, 0.11)) / (mat_id == 9 ? 0.86 : 0.50);
        albedo = tint.rgb * clamp(baked, 0.35, 1.20);
        if (mat_id != 9) {
            mat_id = 12; // MAT_REGOLITH
        }
        return;
    }

    if (abs(mode - 4.0) < 0.25) {
        // TINT_MODE_GHOST: crisp translucent-feel Fresnel hologram (cyan/emerald valid, coral-red invalid)
        is_ghost = true;
        bool is_valid = tint.g >= tint.r;
        vec3 holo_core = is_valid ? vec3(0.05, 0.34, 0.30) : vec3(0.40, 0.08, 0.07);
        vec3 holo_rim  = is_valid ? vec3(0.18, 1.32, 0.96) : vec3(1.48, 0.28, 0.22);
        float fresnel = pow(1.0 - clamp(ndotv, 0.0, 1.0), 2.15);
        float scan_wave = 0.5 + 0.5 * sin(world_pos.y * 28.0 - time_s * 6.5);
        float scanlines = smoothstep(0.55, 0.95, scan_wave) * (is_valid ? 0.16 : 0.30);
        float pulse = 0.92 + 0.08 * sin(time_s * 5.2);
        float luma = clamp(dot(albedo, vec3(0.30, 0.59, 0.11)), 0.22, 0.95);
        albedo = mix(holo_core * (0.55 + 0.45 * luma), holo_rim, fresnel * 0.65);
        emissive = max(emissive, 0.28 + 0.42 * fresnel);
        extra_glow = holo_rim * (0.16 + 1.15 * fresnel + scanlines) * pulse;
        return;
    }

    if (mode >= 2.5) {
        // VAB Hovered cyan-green highlight
        albedo = clamp(albedo * vec3(0.75, 0.82, 0.85) + tint.rgb, 0.0, 1.0);
        emissive = min(emissive + 0.12, 0.55);
        float fresnel = pow(1.0 - clamp(ndotv, 0.0, 1.0), 2.8);
        extra_glow = tint.rgb * (0.35 + 0.65 * fresnel);
    } else if (mode >= 1.5) {
        // VAB Selected warm-gold highlight
        albedo = clamp(albedo * vec3(0.68, 0.72, 0.52) + tint.rgb, 0.0, 1.0);
        emissive = min(emissive + 0.14, 0.65);
        float fresnel = pow(1.0 - clamp(ndotv, 0.0, 1.0), 2.6);
        extra_glow = tint.rgb * (0.42 + 0.75 * fresnel);
    } else {
        // Directional windward per-part blackbody thermal glow (`mode` in (0.0, 1.0])
        float h = clamp(mode, 0.0, 1.0);
        float windward = mix(
            1.0,
            0.42 + 0.88 * pow(max(dot(n, u_airflow_dir), 0.0), 0.65),
            clamp(u_heat_dir_strength, 0.0, 1.0)
        );
        float eff_h = clamp(h * windward, 0.0, 1.35);

        // Physical blackbody ramp: dull cherry red (h ~ 0.15) -> blazing orange (h ~ 0.5) -> yellow-white (h ~ 0.9+)
        vec3 cherry = vec3(0.78, 0.07, 0.015);
        vec3 orange = vec3(1.18, 0.36, 0.045);
        vec3 yellow_white = vec3(1.85, 1.48, 0.88);
        vec3 bb_col = mix(cherry, orange, smoothstep(0.10, 0.52, eff_h));
        bb_col = mix(bb_col, yellow_white, smoothstep(0.52, 0.98, eff_h));

        // Preserve non-thermal custom additive hues if caller packed non-red tint, else drive pure blackbody
        float tint_max = max(tint.r, max(tint.g, tint.b));
        float is_thermal_tint = smoothstep(0.0, 0.05, tint.r - tint.b) * smoothstep(0.001, 0.04, tint_max);
        vec3 thermal_base = mix(tint.rgb, bb_col * eff_h, is_thermal_tint);

        float albedo_heat = clamp(eff_h, 0.0, 1.0);
        albedo = clamp(
            vec3(
                albedo.r + thermal_base.r * 0.62,
                albedo.g * (1.0 - albedo_heat * 0.36) + thermal_base.g * 0.58,
                albedo.b * (1.0 - albedo_heat * 0.66) + thermal_base.b * 0.45
            ),
            0.0,
            1.0
        );
        emissive = min(emissive + albedo_heat * 0.42, 1.0);
        extra_glow = thermal_base * mix(0.75, 2.05, u_hdr_enabled);
    }
}

void main() {
    vec3 n = normalize(v_normal);
    vec3 view_vec = v_view_dir;
    float cam_dist = length(view_vec);
    vec3 v = view_vec / max(cam_dist, 1e-5);

    vec3 l = normalize(u_sun_dir);
    vec3 up_dir = normalize(u_earth_up);
    vec3 albedo = v_color.rgb;
    float emissive = clamp(v_emissive, 0.0, 1.0);
    int mat_id = v_mat_id;

    // Structural materials never glow: their emissive slot carries the azimuthal detail cell count.
    // Glass uses it to tell clean window panes (0.20) from photovoltaic wafers (0.08) and ice (0.0).
    float cells = 0.0;
    float is_pane = 0.0;
    float is_pv = 0.0;
    if (mat_id >= 2 && mat_id <= 8) {
        cells = floor(emissive * 500.0 + 0.5);
        emissive = 0.0;
    } else if (mat_id == 9) {
        is_pane = step(0.14, emissive);
        is_pv = step(0.03, emissive) * (1.0 - is_pane);
        emissive = 0.0;
    }
    vec3 ln = normalize(v_local_n);
    float px = max(length(fwidth(v_local_pos)) * 0.7, 1e-5); // pixel footprint on the part in metres

    vec3 tint_glow;
    bool is_ghost;
    apply_instance_tint(
        albedo,
        emissive,
        mat_id,
        tint_glow,
        is_ghost,
        v_tint,
        n,
        v_world_pos,
        max(dot(n, v), 0.001),
        u_time_s
    );

    // --- 15-Material Aerospace PBR Lookup (mat_id = 0..14) ---
    float metallic = 0.08;
    float roughness = 0.50;
    float micro_ao = 1.0;
    float micro_sun = 1.0;
    float foil_scatter = 0.0;
    vec3 shaded_n = n;
    vec3 mat_emissive_hdr = vec3(0.0);
    float solar_fresnel_boost = 0.0;

    if (mat_id == 0) {
        metallic = 0.08; roughness = 0.50;
    } else if (mat_id == 1) {
        metallic = 0.00; roughness = 0.42; // MAT_WHITE_PAINT
    } else if (mat_id == 2) {
        metallic = 0.00; roughness = 0.86; // MAT_SOFI_FOAM
    } else if (mat_id == 3) {
        metallic = 1.00; roughness = 0.26; // MAT_STAINLESS
    } else if (mat_id == 4) {
        metallic = 0.92; roughness = 0.36; // MAT_ALUMINUM
    } else if (mat_id == 5) {
        metallic = 0.94; roughness = 0.33; // MAT_NOZZLE_METAL
    } else if (mat_id == 6) {
        metallic = 0.00; roughness = 0.92; // MAT_HEATSHIELD
    } else if (mat_id == 7) {
        metallic = 1.00; roughness = 0.22; // MAT_GOLD_FOIL
    } else if (mat_id == 8) {
        metallic = 0.00; roughness = 0.64; // MAT_THERMAL_BLANKET
    } else if (mat_id == 9) {
        metallic = 0.04; roughness = 0.06; // MAT_SOLAR_GLASS
    } else if (mat_id == 10) {
        metallic = 0.00; roughness = 0.90; // MAT_CONCRETE
    } else if (mat_id == 11) {
        metallic = 0.22; roughness = 0.48; // MAT_TOWER_STEEL
    } else if (mat_id == 12) {
        metallic = 0.00; roughness = 0.95; // MAT_REGOLITH
    } else if (mat_id == 13) {
        metallic = 0.00; roughness = 0.25; // MAT_EMISSIVE_LAMP
    } else if (mat_id == 14) {
        metallic = 0.85; roughness = 0.40; // MAT_NOZZLE_INNER
    }

    // Distance-faded procedural micro-surface detail (skip on emissive lamps & hologram ghosts)
    float detail_lod = (1.0 - smoothstep(18.0, 96.0, cam_dist)) * (is_ghost ? 0.0 : 1.0);
    if (mat_id == 13) {
        detail_lod = 0.0;
    }

    if (detail_lod > 0.01) {
        // Triplanar weights & tangent frame follow the part, so relief stays glued to a tumbling craft
        vec3 bw = abs(mat_id == 10 ? n : ln);
        vec3 bw2 = bw * bw;
        bw = bw2 * bw2;
        bw /= max(bw.x + bw.y + bw.z, 1e-5);

        vec3 t_u = normalize(cross(abs(ln.y) < 0.94 ? v_axis_y : v_axis_x, n));
        vec3 t_v = cross(n, t_u);
        float bump_u = 0.0;
        float bump_v = 0.0;
        float az = atan(v_local_pos.z, v_local_pos.x);
        vec2 face_uv = bw.y > 0.5 ? v_local_pos.xz : (bw.x > 0.5 ? v_local_pos.zy : v_local_pos.xy);
        vec4 tex_det = sample_detail_triplanar(v_local_pos, bw, 0.55);

        if (mat_id == 1) {
            // MAT_WHITE_PAINT: subtle orange-peel grain + rare horizontal tank weld seam (NO brick grid!)
            float peel = (tri_noise(v_local_pos * 18.0, bw) - 0.5) * detail_lod;
            float ring = 1.0 - smoothstep(0.005, 0.016, abs(fract(v_local_pos.y * 0.28 + 0.5) - 0.5));
            float weld = ring * (1.0 - smoothstep(0.65, 0.92, abs(ln.y))) * detail_lod;
            albedo *= 1.0 + peel * 0.025 - weld * 0.045;
            roughness = clamp(roughness + peel * 0.05 + weld * 0.08, 0.28, 0.62);
            micro_ao = 1.0 - weld * 0.06;
            micro_ao *= mix(1.0, tex_det.a, 0.25 * detail_lod);
            roughness = clamp(roughness + tex_det.z * 0.08 * detail_lod, 0.26, 0.65);
            bump_u = peel * 0.04 + tex_det.x * 0.06 * detail_lod;
            bump_v = -weld * 0.055 + tex_det.y * 0.06 * detail_lod;
        } else if (mat_id == 2) {
            // MAT_SOFI_FOAM: rich granular spray-foam roughness & albedo noise (ZERO metal seams!)
            float coarse = tri_noise(v_local_pos * 7.5, bw) - 0.5;
            float fine = tri_noise(v_local_pos * 26.0, bw) - 0.5;
            float granule = (coarse * 0.60 + fine * 0.40) * detail_lod;
            albedo *= 1.0 + granule * 0.14;
            roughness = clamp(roughness + coarse * 0.11 * detail_lod - fine * 0.06 * detail_lod, 0.72, 0.97);
            micro_ao = 1.0 - clamp(-granule, 0.0, 0.5) * 0.18;
            bump_u = fine * 0.14 * detail_lod;
            bump_v = coarse * 0.12 * detail_lod;
        } else if ((mat_id == 3 || mat_id == 4) && cells > 1.5) {
            // Isogrid hull band: milled triangular waffle pockets with bevelled ribs & cast shadows
            float pitch = 6.2831853 * v_lathe_r / cells;
            vec3 t_az = -t_u;
            vec3 tn;
            float cavity;
            float pocket_sun;
            isogrid_relief(
                vec2(az * 0.15915494 * cells, v_local_pos.y),
                pitch,
                px,
                vec3(dot(v, t_az), dot(v, t_v), dot(v, n)),
                vec3(dot(l, t_az), dot(l, t_v), dot(l, n)),
                tn,
                cavity,
                pocket_sun
            );
            // Dissolve into the pocket-averaged response once ribs shrink towards a pixel
            float relief = 1.0 - smoothstep(pitch * 0.040, pitch * 0.150, px);
            float grain = vnoise2(vec2(az * v_lathe_r * 9.0, v_local_pos.y * 140.0)) - 0.5;
            micro_ao = mix(0.80, cavity, relief);
            micro_sun = mix(0.86, pocket_sun, relief);
            albedo *= mix(0.88, 0.70 + 0.30 * cavity, relief) * (1.0 + grain * 0.05 * relief);
            roughness = clamp(mix(0.44, roughness + (1.0 - cavity) * 0.22 - grain * 0.06, relief), 0.16, 0.62);
            bump_u = -tn.x / max(tn.z, 0.2) * relief;
            bump_v = tn.y / max(tn.z, 0.2) * relief;
        } else if (mat_id == 3) {
            // MAT_STAINLESS: brushed circumferential anisotropic sheen + horizontal ring welds + sheet variation
            float ring_id = floor(v_local_pos.y * 0.58);
            float ring_f = fract(v_local_pos.y * 0.58);
            float ring_weld = (1.0 - smoothstep(0.004, 0.015, min(ring_f, 1.0 - ring_f)))
                * (1.0 - smoothstep(0.65, 0.92, abs(ln.y))) * detail_lod;
            float brush_circ = (vnoise2(vec2(az * 5.0, v_local_pos.y * 54.0)) - 0.5) * detail_lod;
            float sheet_var = (hash21(vec2(ring_id, floor(az * 1.91))) - 0.5) * 0.06 * detail_lod;
            albedo *= 1.0 + sheet_var + brush_circ * 0.045 - ring_weld * 0.065;
            roughness = clamp(roughness - brush_circ * 0.075 + ring_weld * 0.14 + sheet_var * 0.45, 0.14, 0.48);
            micro_ao = (1.0 - ring_weld * 0.08) * mix(1.0, tex_det.a, 0.20 * detail_lod);
            roughness = clamp(roughness + tex_det.z * 0.07 * detail_lod, 0.14, 0.48);
            bump_u = brush_circ * 0.055 + tex_det.x * 0.05 * detail_lod;
            bump_v = -ring_weld * 0.085 + brush_circ * 0.025 + tex_det.y * 0.05 * detail_lod;
        } else if (mat_id == 4) {
            // MAT_ALUMINUM: machined aerospace panel seams + subtle rivets in v_local_pos
            vec4 det = vec4(0.0);
            if (bw.x > 0.04) det += panel_detail_2d(v_local_pos.zy, metallic) * bw.x;
            if (bw.y > 0.04) det += panel_detail_2d(v_local_pos.xz, metallic) * bw.y;
            if (bw.z > 0.04) det += panel_detail_2d(v_local_pos.xy, metallic) * bw.z;
            float horiz_damp = 1.0 - smoothstep(0.75, 0.96, abs(ln.y)) * 0.55;
            float seam_scale = detail_lod * horiz_damp;
            float seam = det.x * seam_scale;
            float rivets = det.y * seam_scale;
            float grain = det.z * detail_lod;
            float bevel = det.w * seam_scale;
            albedo *= 1.0 - seam * 0.065 - rivets * 0.032 + bevel * 0.024 + grain * 0.055;
            roughness = clamp(roughness + seam * 0.12 + rivets * 0.05 - grain * 0.06, 0.18, 0.62);
            micro_ao = (1.0 - seam * 0.085 - rivets * 0.035) * mix(1.0, tex_det.a, 0.45 * seam_scale);
            roughness = clamp(roughness + tex_det.z * 0.14 * detail_lod, 0.16, 0.64);
            bump_u = grain * 0.07 + tex_det.x * 0.14 * detail_lod;
            bump_v = (bevel - seam * 0.42) * 0.085 + rivets * 0.06 + tex_det.y * 0.14 * detail_lod;
        } else if (mat_id == 5) {
            // MAT_NOZZLE_METAL: brazed regenerative cooling tubes (`cells` per revolution, measured on the
            // normal so every bell of an off-axis cluster is fluted around its own axis) + heat patina
            float patina = tri_noise(v_local_pos * 3.8, bw) * detail_lod;
            float micro = (tri_noise(v_local_pos * 31.0, bw) - 0.5) * detail_lod;
            float tube = 0.0;
            float groove = 0.0;
            if (cells > 1.5) {
                float phase = atan(ln.z, ln.x) * 0.15915494 * cells;
                float tube_px = px * cells / max(6.2831853 * length(v_local_pos.xz), 0.2);
                float tube_lod = (1.0 - smoothstep(0.18, 0.55, tube_px)) * detail_lod;
                tube = (fract(phase) * 2.0 - 1.0) * tube_lod;
                groove = tube * tube * tube * tube;
            }
            vec3 thermal_tint = mix(vec3(1.0), vec3(0.94, 0.87, 0.82), patina * 0.45);
            albedo *= thermal_tint * (1.0 - patina * 0.05 - groove * 0.42 + micro * 0.05);
            roughness = clamp(roughness + patina * 0.09 + groove * 0.14 + micro * 0.06, 0.18, 0.60);
            micro_ao = 1.0 - groove * 0.50;
            bump_u = -tube * 0.62 + micro * 0.03;
            bump_v = (patina - 0.5) * 0.04;
        } else if (mat_id == 6) {
            // MAT_HEATSHIELD: crisp 18 cm thermal tile grid + dark charcoal tile variation
            // (staggered courses wrapped around the hull when `cells` is tagged)
            vec2 tile_uv = face_uv / 0.18;
            if (cells > 1.5) {
                tile_uv = vec2(az * 0.15915494 * cells, v_local_pos.y / 0.15);
                tile_uv.x += 0.5 * mod(floor(tile_uv.y), 2.0);
            }
            vec2 tile_id = floor(tile_uv);
            tile_id.x = cells > 1.5 ? mod(tile_id.x, cells) : tile_id.x;
            vec2 tf = fract(tile_uv);
            float gap_x = 1.0 - smoothstep(0.035, 0.085, min(tf.x, 1.0 - tf.x));
            float gap_y = 1.0 - smoothstep(0.035, 0.085, min(tf.y, 1.0 - tf.y));
            float tile_gap = max(gap_x, gap_y) * detail_lod;
            float tile_var = (hash21(tile_id) - 0.5) * 0.14 * detail_lod;
            float char_grain = (tri_noise(v_local_pos * 22.0, bw) - 0.5) * 0.08 * detail_lod;
            albedo *= 1.0 + tile_var + char_grain - tile_gap * 0.24;
            roughness = clamp(roughness + tile_gap * 0.06 - tile_var * 0.20, 0.78, 0.98);
            micro_ao = (1.0 - tile_gap * 0.22) * mix(1.0, tex_det.a, 0.30 * detail_lod);
            roughness = clamp(roughness + tex_det.z * 0.10 * detail_lod, 0.76, 0.99);
            bump_u = ((tf.x - 0.5) * tile_gap * 0.12 + char_grain * 0.5) + tex_det.x * 0.10 * detail_lod;
            bump_v = ((tf.y - 0.5) * tile_gap * 0.12 + tile_var * 0.25) + tex_det.y * 0.10 * detail_lod;
        } else if (mat_id == 7) {
            // MAT_GOLD_FOIL: crumpled Kapton MLI (two octaves of Voronoi facets with sharp creases),
            // or an optically polished gold visor when tagged with `cells == 1`
            if (cells > 0.5) {
                roughness = 0.07;
            } else {
                vec2 warp = vec2(vnoise2(face_uv * 7.0), vnoise2(face_uv * 7.0 + 9.7)) - 0.5;
                vec2 flutter = vec2(vnoise2(face_uv * 23.0 + 4.1), vnoise2(face_uv * 23.0 + 31.7)) - 0.5;
                float big_lod = (1.0 - smoothstep(0.018, 0.065, px)) * detail_lod;
                float small_lod = (1.0 - smoothstep(0.006, 0.022, px)) * detail_lod;
                vec2 drape = vec2(face_uv.x + face_uv.y * 0.45, face_uv.y - face_uv.x * 0.30);
                vec3 big = foil_facet(drape * vec2(8.0, 14.0) + warp * 3.2 + flutter * 0.7);
                vec3 small = foil_facet(drape.yx * vec2(24.0, 41.0) - warp * 5.0 + flutter * 1.4);
                float crease = (1.0 - smoothstep(0.0, 0.16, small.z)) * small_lod;
                albedo *= 1.0 - crease * 0.06 + big.x * 0.06 * big_lod;
                roughness = mix(0.38, 0.17 + 0.05 * abs(flutter.x), big_lod);
                micro_ao = 1.0 - (1.0 - smoothstep(0.0, 0.22, big.z)) * 0.12 * big_lod;
                foil_scatter = 0.26;
                roughness = clamp(roughness + tex_det.z * 0.09 * detail_lod, 0.12, 0.44);
                bump_u = (big.x * 0.26 + flutter.x * 0.22) * big_lod + small.x * 0.17 * small_lod + tex_det.x * 0.08 * detail_lod;
                bump_v = (big.y * 0.26 + flutter.y * 0.22) * big_lod + small.y * 0.17 * small_lod + tex_det.y * 0.08 * detail_lod;
            }
        } else if (mat_id == 8) {
            // MAT_THERMAL_BLANKET: quilted diamond thermal stitch pattern
            // (`cells > 1`: wrapped around the hull, `cells == 1`: fine pressure-suit fabric)
            vec2 b_uv = face_uv * (cells > 0.5 ? 7.5 : 4.2);
            if (cells > 1.5) {
                b_uv = vec2(az * 0.15915494 * cells, v_local_pos.y / 0.24);
            }
            vec2 d_uv = vec2(b_uv.x + b_uv.y, b_uv.x - b_uv.y);
            vec2 df = fract(d_uv);
            float sx = 1.0 - smoothstep(0.03, 0.09, min(df.x, 1.0 - df.x));
            float sy = 1.0 - smoothstep(0.03, 0.09, min(df.y, 1.0 - df.y));
            float stitch = max(sx, sy) * detail_lod;
            float puff_x = (df.x - 0.5) * (1.0 - stitch);
            float puff_y = (df.y - 0.5) * (1.0 - stitch);
            float weave = (tri_noise(v_local_pos * 28.0, bw) - 0.5) * 0.05 * detail_lod;
            albedo *= 1.0 - stitch * 0.12 + weave;
            roughness = clamp(roughness + stitch * 0.14, 0.50, 0.85);
            micro_ao = 1.0 - stitch * 0.14;
            bump_u = puff_x * 0.14 * detail_lod;
            bump_v = puff_y * 0.14 * detail_lod;
        } else if (mat_id == 9) {
            // MAT_SOLAR_GLASS: PV wafer cell grid on tagged solar arrays; panes & ice stay optically clean
            vec2 g_uv = face_uv * 11.0;
            vec2 gf = fract(g_uv);
            float bus_x = 1.0 - smoothstep(0.025, 0.06, min(gf.x, 1.0 - gf.x));
            float bus_y = 1.0 - smoothstep(0.025, 0.06, min(gf.y, 1.0 - gf.y));
            float busbar = max(bus_x, bus_y) * detail_lod * is_pv;
            float finger = (1.0 - smoothstep(0.04, 0.11, abs(fract(g_uv.x * 6.0) - 0.5))) * 0.25 * detail_lod * is_pv;
            albedo = mix(albedo, vec3(0.72, 0.78, 0.86), clamp(busbar * 0.42 + finger * 0.18, 0.0, 0.55));
            roughness = clamp(roughness + busbar * 0.24, 0.04, 0.35);
            solar_fresnel_boost = 0.65;
        } else if (mat_id == 10) {
            // MAT_CONCRETE: 6 m expansion joints + scorch/weathering
            vec2 c_uv = v_world_pos.xz / 6.0;
            vec2 cf = fract(c_uv);
            float jx = 1.0 - smoothstep(0.004, 0.013, min(cf.x, 1.0 - cf.x));
            float jy = 1.0 - smoothstep(0.004, 0.013, min(cf.y, 1.0 - cf.y));
            float joint = max(jx, jy) * detail_lod * smoothstep(0.35, 0.85, abs(n.y));
            float weather = (tri_noise(v_world_pos * 0.42, bw) - 0.5) * detail_lod;
            float agg = (tri_noise(v_world_pos * 5.5, bw) - 0.5) * detail_lod;
            albedo *= 1.0 + weather * 0.14 + agg * 0.07 - joint * 0.22;
            roughness = clamp(roughness + weather * 0.06 + joint * 0.06, 0.78, 0.98);
            vec4 conc_det = sample_detail_triplanar(v_world_pos, bw, 0.28);
            micro_ao = (1.0 - joint * 0.18) * mix(1.0, conc_det.a, 0.35 * detail_lod);
            roughness = clamp(roughness + conc_det.z * 0.10 * detail_lod, 0.78, 0.99);
            bump_u = agg * 0.08 + conc_det.x * 0.11 * detail_lod;
            bump_v = weather * 0.06 - joint * 0.08 + conc_det.y * 0.11 * detail_lod;
        } else if (mat_id == 11) {
            // MAT_TOWER_STEEL: painted structural steel grain
            float grain = (tri_noise(v_local_pos * 9.0, bw) - 0.5) * detail_lod;
            float streak = (vnoise2(vec2(v_local_pos.x * 4.0 + v_local_pos.z * 4.0, v_local_pos.y * 1.4)) - 0.5) * detail_lod;
            albedo *= 1.0 + grain * 0.06 + streak * 0.05;
            roughness = clamp(roughness + grain * 0.08 - streak * 0.04, 0.34, 0.68);
            bump_u = grain * 0.055;
            bump_v = streak * 0.04;
        } else if (mat_id == 12) {
            // MAT_REGOLITH: craggy fractured rock relief from a true height gradient, ZERO metal panels!
            vec3 lu = normalize(cross(abs(ln.y) < 0.94 ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0), ln));
            vec3 lv = cross(ln, lu);
            const float E = 0.022;
            float h0 = rock_height(v_local_pos);
            float gu = (rock_height(v_local_pos + lu * E) - h0) / E;
            float gv = (rock_height(v_local_pos + lv * E) - h0) / E;
            float rock_coarse = (h0 - 0.44) * detail_lod;
            albedo *= 1.0 + rock_coarse * 0.55;
            roughness = clamp(roughness + rock_coarse * 0.04, 0.86, 0.99);
            micro_ao = clamp(0.94 + rock_coarse * 0.9, 0.60, 1.0);
            bump_u = clamp(-gu * 0.17, -0.8, 0.8) * detail_lod;
            bump_v = clamp(-gv * 0.17, -0.8, 0.8) * detail_lod;
        } else if (mat_id == 14) {
            // MAT_NOZZLE_INNER: subtle concentric inner-wall machining texture
            float soot = (tri_noise(v_local_pos * 10.0, bw) - 0.5) * detail_lod;
            albedo *= 1.0 + soot * 0.08;
            roughness = clamp(roughness + soot * 0.08, 0.28, 0.60);
        } else {
            // MAT_LEGACY (0): subtle neutral grain without aggressive brick seams
            float micro = (tri_noise(v_local_pos * 14.0, bw) - 0.5) * detail_lod;
            albedo *= 1.0 + micro * 0.045;
            roughness = clamp(roughness + micro * 0.05, 0.20, 0.85);
            bump_u = micro * 0.04;
        }

        albedo = max(albedo, vec3(0.01));
        shaded_n = normalize(n + t_u * bump_u + t_v * bump_v);
    } else if (mat_id == 9) {
        solar_fresnel_boost = 0.65;
    }

    // Material-specific HDR emissive channels (MAT_EMISSIVE_LAMP & MAT_NOZZLE_INNER)
    if (mat_id == 13) {
        // MAT_EMISSIVE_LAMP: crisp HDR floodlight / beacon LED
        mat_emissive_hdr = albedo * (5.0 + emissive * 5.0);
    } else if (mat_id == 14) {
        // MAT_NOZZLE_INNER: incandescent blackbody inner throat glow driven by throttle * emissive
        float throat_t = clamp(u_engine_throttle, 0.0, 1.0) * clamp(emissive, 0.0, 1.0);
        if (throat_t > 0.01) {
            vec3 bb_orange = vec3(1.15, 0.28, 0.03);
            vec3 bb_hot    = vec3(1.55, 1.12, 0.45);
            vec3 bb_white  = vec3(1.85, 1.68, 1.32);
            vec3 throat_col = mix(bb_orange, bb_hot, smoothstep(0.18, 0.68, throat_t));
            throat_col = mix(throat_col, bb_white, smoothstep(0.68, 1.0, throat_t));
            float hdr_power = mix(4.0, 14.0, throat_t * throat_t);
            mat_emissive_hdr = throat_col * (throat_t * hdr_power);
        }
        // Prevent generic legacy emissive blend from washing out unlit dark steel throat when throttle == 0
        emissive = 0.0;
    }

    // Faint warm cabin light behind crew window panes
    mat_emissive_hdr += vec3(0.085, 0.060, 0.034) * is_pane;

    // --- Real-Time 2048x2048 9-Tap Rotated Vogel-Disk PCF Directional Shadow ---
    // (combined with the analytic self-shadowing of machined isogrid pockets)
    float shadow = sample_shadow_pcf(v_light_space_pos, n, l) * micro_sun;
    float sv = clamp(u_sun_vis, 0.0, 1.0);

    float ndotl_raw = dot(shaded_n, l);
    float ndotl = max(ndotl_raw, 0.0);
    float ndotv = max(dot(shaded_n, v), 0.001);

    vec3 f0 = mix(vec3(0.045), albedo * 0.88 + vec3(0.12), metallic);
    if (mat_id == 9) {
        f0 = vec3(0.08, 0.10, 0.14);
    } else if (mat_id == 7) {
        // Vapour-deposited gold / aluminized Kapton reflectance, dimmed by baked AO & creases
        f0 = vec3(1.0, 0.78, 0.32) * clamp(max(albedo.r, albedo.g) / 0.86, 0.0, 1.0);
    }

    // Raised metallic HDR specular peak clamp (24.0) so sun glints sparkle under AgX + bloom
    float spec_peak = mix(3.2, 24.0, u_hdr_enabled);
    vec3 sun_color = vec3(1.08, 1.03, 0.96);
    vec3 sun_brdf = ggx_direct_brdf(
        albedo,
        metallic,
        roughness,
        f0,
        shaded_n,
        v,
        l,
        ndotv,
        ndotl,
        spec_peak
    );
    vec3 direct = sun_brdf * sun_color * ndotl * shadow * sv;
    // Sub-pixel wrinkles of crumpled foil always find some facets aimed at the sun
    direct += f0 * sun_color * (foil_scatter * max(dot(n, l) * 0.8 + 0.2 * ndotl, 0.0) * shadow * sv);

    // --- 4-Spot Night Pad / VAB Floodlight Loop ---
    vec3 spot_lit = vec3(0.0);
    int scount = min(max(u_spot_count, 0), 4);
    if (scount > 0) {
        float spot_spec_peak = mix(2.4, 12.0, u_hdr_enabled);
        for (int i = 0; i < 4; ++i) {
            if (i >= scount) {
                break;
            }
            vec3 to_light = u_spot_pos[i] - v_world_pos;
            float dist2 = dot(to_light, to_light);
            float inv_dist = inversesqrt(max(dist2, 1e-4));
            vec3 l_spot = to_light * inv_dist;
            float s_ndotl = max(dot(shaded_n, l_spot), 0.0);
            if (s_ndotl <= 0.0) {
                continue;
            }
            vec3 s_dir = normalize(u_spot_dir[i]);
            float cos_theta = dot(-l_spot, s_dir);
            float cone = smoothstep(0.42, 0.86, cos_theta);
            if (cone <= 0.001) {
                continue;
            }
            float atten = 1.0 / (1.0 + 0.0012 * dist2);
            vec3 spot_brdf = ggx_direct_brdf(
                albedo,
                metallic,
                roughness,
                f0,
                shaded_n,
                v,
                l_spot,
                ndotv,
                s_ndotl,
                spot_spec_peak
            );
            spot_lit += spot_brdf * u_spot_color * (s_ndotl * cone * atten);
        }
    }

    // --- Dynamic Engine Exhaust Point Light ---
    vec3 engine_lit = vec3(0.0);
    float eng_power = max(u_engine_light_col.r, max(u_engine_light_col.g, u_engine_light_col.b));
    if (eng_power > 0.005) {
        vec3 to_eng = u_engine_light_pos - v_world_pos;
        float dist2 = dot(to_eng, to_eng);
        float atten = 1.0 / (1.0 + dist2 / 220.0);
        if (atten > 0.004) {
            vec3 l_eng = to_eng * inversesqrt(max(dist2, 1e-4));
            float eng_ndotl = clamp(dot(shaded_n, l_eng) * 0.78 + 0.22, 0.0, 1.0);
            vec3 h_eng = normalize(l_eng + v);
            float eng_spec = pow(max(dot(shaded_n, h_eng), 0.0), mix(18.0, 64.0, 1.0 - roughness));
            engine_lit = (albedo * (1.0 - metallic * 0.45) * eng_ndotl + f0 * eng_spec * (0.45 + 0.55 * metallic))
                * u_engine_light_col * atten;
        }
    }

    // Subtle secondary rim highlight along sunlit metallic silhouettes
    float omnv = 1.0 - ndotv;
    float omnv2 = omnv * omnv;
    float fresnel_view = omnv2 * omnv2;
    float rim_sun = smoothstep(-0.25, 0.55, ndotl_raw) * sv;
    vec3 rim_light = mix(u_planet_bounce * 1.15 + vec3(0.10), sun_color, 0.55)
        * fresnel_view * rim_sun * (0.14 + 0.24 * metallic + solar_fresnel_boost * 0.25) * (0.35 + 0.65 * shadow);

    // --- Analytic Procedural IBL Diffuse & Specular Environment Reflections (Dynamic Planetshine!) ---
    vec3 r_dir = reflect(-v, shaded_n);
    vec3 env_diffuse = sample_env_diffuse_hemi(shaded_n, l, up_dir, u_space_blend, u_planet_bounce, sv);
    vec3 env_spec    = sample_env_ibl(r_dir, roughness, l, up_dir, u_space_blend, u_planet_bounce, sv);

    vec3 fresnel_ibl = f0 + (max(vec3(1.0 - roughness), f0) - f0) * (fresnel_view * omnv);
    vec3 ambient = albedo * env_diffuse * (0.58 * (1.0 - metallic * 0.55)) * micro_ao;
    float spec_ibl_weight = mix(0.28, 0.82, metallic) + solar_fresnel_boost * (0.35 + 0.65 * fresnel_view);
    ambient += fresnel_ibl * env_spec * spec_ibl_weight * (1.0 - roughness * 0.55) * micro_ao;

    // Extra crisp downward Planetshine fill in flight/orbit (neutral concrete near pad, vivid Planetshine in orbit)
    float nadir_facing = clamp(dot(shaded_n, -up_dir) * 0.72 + 0.28, 0.0, 1.0);
    float planet_sunlit = smoothstep(-0.22, 0.45, dot(up_dir, l)) * sv;
    vec3 ground_or_planet = mix(vec3(0.34, 0.35, 0.33), max(u_planet_bounce, vec3(0.01)), clamp(u_space_blend, 0.0, 1.0));
    vec3 planet_bounce_tint = ground_or_planet * mix(0.20, 1.02, planet_sunlit);
    vec3 planetshine = albedo * planet_bounce_tint * nadir_facing * u_earthshine_strength * 0.28 * micro_ao;

    // Reentry / aerodynamic heating glow: honor both explicit GPU heat tint & high-alt hot albedo
    // (only untagged legacy meshes or heat-tinted parts: gold foil & hazard paint must not self-glow in orbit)
    float heat_alt = smoothstep(0.06, 0.22, u_space_blend)
        * ((v_mat_id == 0 || (v_tint.a > 0.001 && v_tint.a <= 1.0)) ? 1.0 : 0.0);
    float heat_sig = smoothstep(0.38, 0.72, albedo.r - albedo.b) * smoothstep(0.72, 0.96, albedo.r);
    vec3 heat_emissive = vec3(1.25, 0.42, 0.08) * heat_sig * mix(0.32, 0.95, u_hdr_enabled) * u_earthshine_strength * heat_alt;

    vec3 hdr_lit = (ambient + direct + spot_lit + engine_lit + planetshine + rim_light + heat_emissive + tint_glow) * 1.04 + mat_emissive_hdr;

    if (mat_id == 13) {
        // Pure HDR lamp/LED emission directly (avoid dimming via legacy mix)
        if (u_hdr_enabled > 0.5) {
            frag_color = vec4(max(mat_emissive_hdr + tint_glow * 0.5, vec3(0.0)), 1.0);
        } else {
            frag_color = vec4(aces_tonemap(mat_emissive_hdr + tint_glow * 0.5), 1.0);
        }
        return;
    }

    if (u_hdr_enabled > 0.5) {
        vec3 final_hdr = mix(hdr_lit, albedo * 1.45 + tint_glow * 0.55 + mat_emissive_hdr, emissive);
        frag_color = vec4(max(final_hdr, vec3(0.0)), 1.0);
    } else {
        vec3 lit = aces_tonemap(hdr_lit * 1.06);
        vec3 final_rgb = mix(lit, clamp(albedo * 1.15 + tint_glow * 0.45 + aces_tonemap(mat_emissive_hdr), 0.0, 1.0), emissive);
        frag_color = vec4(clamp(final_rgb, 0.0, 1.0), 1.0);
    }
}
"#;

/// Short windward contact layer. A negative a_tint.r identifies an active
/// atmospheric copy, even when it shares a draw call with other vessels.
pub const PLASMA_SHELL_VERT_SRC: &str = r#"#version 330 core
layout (location = 0) in vec3 a_pos;
layout (location = 1) in vec3 a_normal;
layout (location = 2) in vec4 a_color;
layout (location = 3) in mat4 a_model;
layout (location = 7) in vec4 a_tint;

uniform mat4 u_view_proj;
uniform vec3 u_airflow_dir;
uniform float u_intensity;
uniform float u_mach;
uniform float u_time_s;
uniform float u_layer; // 0.0 = tight bright inner bow sheath, 1.0 = wider turbulent outer ionization sheath

out float v_ndotv;
out float v_load;
out vec3 v_world_pos;
out vec3 v_world_n;
out vec3 v_relative;

void main() {
    float exposure = clamp(-a_tint.r - 1.0, 0.0, 1.0);
    if (exposure < 0.001) {
        gl_Position = vec4(2.0,2.0,2.0,1.0);
        return;
    }
    vec3 world_pos = (a_model * vec4(a_pos, 1.0)).xyz;
    mat3 m = mat3(a_model);
    mat3 normals = mat3(cross(m[1],m[2]),cross(m[2],m[0]),cross(m[0],m[1]));
    vec3 local_radial = normalize(a_pos + vec3(0.0,0.00001,0.0));
    vec3 smooth_dir = normalize(normals * mix(local_radial, a_normal, 0.35));
    vec3 n = normalize(normals * a_normal);
    float ndv = dot(n,u_airflow_dir);
    float m2 = max(u_mach*u_mach, 2.25);
    float radius = clamp(a_tint.g,0.04,8.0);
    float delta = radius*clamp(0.143 * exp(3.24 / m2),0.14,0.42);
    float facing = smoothstep(-0.2,0.85,ndv);
    float depth = mix(0.13,0.49,u_layer)*delta*sqrt(exposure)*(0.4+0.6*u_intensity);
    vec3 offset = (smooth_dir*0.68+u_airflow_dir*(facing-0.42))*depth;
    v_world_pos = world_pos + offset;
    v_relative = v_world_pos-a_model[3].xyz;
    v_world_n = n;
    v_ndotv = ndv;
    v_load = sqrt(exposure)*(0.81 + 0.19*a_tint.a + 0.24*a_tint.b);
    gl_Position = u_view_proj * vec4(v_world_pos,1.0);
}
"#;

pub const PLASMA_SHELL_FRAG_SRC: &str = r#"#version 330 core
in float v_ndotv;
in float v_load;
in vec3 v_world_pos;
in vec3 v_world_n;
in vec3 v_relative;
uniform vec3 u_camera_pos;
uniform vec3 u_airflow_dir;
uniform float u_intensity;
uniform float u_mach;
uniform vec3 u_plasma_color;
uniform float u_time_s;
uniform float u_layer;
uniform float u_hdr_enabled;
out vec4 frag_color;

float plasma_hash21(vec2 p) {
    p.y = mod(p.y,256.0);
    p = fract(p * vec2(127.1, 311.7));
    p += dot(p, p + 34.23);
    return fract(p.x * p.y);
}

float plasma_noise(vec2 p) {
    vec2 i = floor(p);
    vec2 f = fract(p);
    f = f * f * (3.0 - 2.0 * f);
    float a = plasma_hash21(i);
    float b = plasma_hash21(i + vec2(1.0, 0.0));
    float c = plasma_hash21(i + vec2(0.0, 1.0));
    float d = plasma_hash21(i + vec2(1.0, 1.0));
    return mix(mix(a, b, f.x), mix(c, d, f.x), f.y);
}

void main() {
    // Surface heat and the ionised gas are distinct. Hot protected material
    // remains incandescent in the solid pass, but cannot create fresh plasma.
    if (v_ndotv < -0.26 || v_load <= 0.001) discard;
    vec3 n = normalize(v_world_n);
    vec3 view_dir = normalize(u_camera_pos-v_world_pos);
    float rim = pow(1.0-clamp(abs(dot(n,view_dir)),0.0,1.0),1.6);
    float incidence = max(0.0,v_ndotv);
    float compression = incidence*incidence;
    float front = smoothstep(-0.26,0.18,v_ndotv);
    float axial = dot(v_relative,u_airflow_dir);
    vec3 side = v_relative - axial*u_airflow_dir;
    float noise = plasma_noise(vec2(dot(side,vec3(11.0,17.0,8.0)),
        axial*2.7 + u_time_s));
    float strength = v_load*u_intensity*front*(0.78+0.35*noise);
    float alpha = strength*(0.06+0.38*rim+0.37*compression)*mix(1.0,0.57,u_layer);
    vec3 gas = mix(u_plasma_color*vec3(1.48,0.67,0.37),vec3(1.7,1.36,0.93),compression);
    frag_color=vec4(gas*mix(0.92,1.7,u_hdr_enabled),clamp(alpha,0.0,0.92));
}
"#;

// ============================================================================
// Procedural 3D Planetary Surface Rock & Ice Crystal Scatter Mesh Builders
// ============================================================================

/// Build a deterministic craggy boulder or crystalline ice spire from a once-subdivided icosahedron
/// (20 -> 80 flat-shaded faces).
///
/// - `is_ice == false`: fractured planetary boulder (`MAT_REGOLITH`) with chipped cleavage planes,
///   tilted strata ledges and dark indentations
/// - `is_ice == true`: faceted glacial ice crystal (`MAT_SOLAR_GLASS`)
///
/// Vertex colours carry neutral rock/ice luminance times baked cavity AO; `TINT_MODE_SCATTER_TINT`
/// replaces the hue with the biome albedo while keeping that luminance.
pub fn build_scatter_boulder_mesh(is_ice: bool) -> Vec<MeshVertex> {
    let phi = (1.0_f32 + 5.0_f32.sqrt()) * 0.5;
    let mut dirs: Vec<Vec3> = [
        [-1.0, phi, 0.0],
        [1.0, phi, 0.0],
        [-1.0, -phi, 0.0],
        [1.0, -phi, 0.0],
        [0.0, -1.0, phi],
        [0.0, 1.0, phi],
        [0.0, -1.0, -phi],
        [0.0, 1.0, -phi],
        [phi, 0.0, -1.0],
        [phi, 0.0, 1.0],
        [-phi, 0.0, -1.0],
        [-phi, 0.0, 1.0],
    ]
    .iter()
    .map(|&v| Vec3::from_array(v).normalize())
    .collect();

    const ICO_FACES: [[usize; 3]; 20] = [
        [0, 11, 5],
        [0, 5, 1],
        [0, 1, 7],
        [0, 7, 10],
        [0, 10, 11],
        [1, 5, 9],
        [5, 11, 4],
        [11, 10, 2],
        [10, 7, 6],
        [7, 1, 8],
        [3, 9, 4],
        [3, 4, 2],
        [3, 2, 6],
        [3, 6, 8],
        [3, 8, 9],
        [4, 9, 5],
        [2, 4, 11],
        [6, 2, 10],
        [8, 6, 7],
        [9, 8, 1],
    ];

    // One 1 -> 4 subdivision with shared edge midpoints keeps the rock watertight
    let mut midpoints: HashMap<(usize, usize), usize> = HashMap::new();
    let mut mid = |a: usize, b: usize| {
        *midpoints.entry((a.min(b), a.max(b))).or_insert_with(|| {
            dirs.push((dirs[a] + dirs[b]).normalize());
            dirs.len() - 1
        })
    };
    let mut faces: Vec<[usize; 3]> = Vec::with_capacity(80);
    for [a, b, c] in ICO_FACES {
        let (ab, bc, ca) = (mid(a, b), mid(b, c), mid(c, a));
        faces.extend([[a, ab, ca], [b, bc, ab], [c, ca, bc], [ab, bc, ca]]);
    }

    let pts: Vec<Vec3> = dirs.iter().map(|&d| if is_ice { sculpt_ice(d) } else { sculpt_rock(d) }).collect();
    let alpha = pack_mat_alpha(if is_ice { MAT_SOLAR_GLASS } else { MAT_REGOLITH }, 0.0);
    let mean_r = pts.iter().map(|p| p.length()).sum::<f32>() / pts.len() as f32;

    let mut out = Vec::with_capacity(faces.len() * 3);
    for [a, b, c] in faces {
        let n = (pts[b] - pts[a]).cross(pts[c] - pts[a]).normalize_or(Vec3::Y);
        let centre = (pts[a] + pts[b] + pts[c]) / 3.0;
        // Per-facet mineral variation; indentations below the mean radius collect dark dust
        let grain = (centre.dot(Vec3::new(41.3, 17.9, 29.7)).sin() * 43_758.547).fract().abs();
        let facet = 0.94 + 0.12 * grain + 0.06 * n.y;
        for i in [a, b, c] {
            let hollow = ((mean_r - pts[i].length()) / mean_r * 1.9).clamp(0.0, 0.38);
            let k = facet * (1.0 - hollow);
            let base = if is_ice { [0.76, 0.88, 0.96] } else { [0.52, 0.50, 0.48] };
            out.push(MeshVertex {
                pos: pts[i].to_array(),
                normal: n.to_array(),
                color: [base[0] * k, base[1] * k, base[2] * k, alpha],
            });
        }
    }
    bake_mesh_cavity_ao(&mut out);
    out
}

/// Displace a unit direction into a fractured, stratified boulder resting near `y = 0`.
fn sculpt_rock(d: Vec3) -> Vec3 {
    let lump = 0.17 * (d.x * 3.1 + d.y * 2.3 - d.z * 2.7).sin()
        + 0.12 * (d.y * 4.9 + d.z * 3.7 - d.x * 2.1).cos()
        + 0.09 * (d.z * 7.3 - d.x * 6.1 + d.y * 5.2).sin()
        + 0.06 * (d.x * 11.7 + d.y * 13.1 + d.z * 9.4).sin();
    let mut p = d * Vec3::new(1.16, 0.88, 1.02) * (1.0 + lump);

    // Conchoidal cleavage: shear off everything proud of a few fracture planes
    for (n, keep) in [
        (Vec3::new(0.82, 0.48, 0.30), 0.80),
        (Vec3::new(-0.52, 0.66, 0.54), 0.74),
        (Vec3::new(-0.74, -0.06, -0.67), 0.86),
        (Vec3::new(0.20, 0.35, -0.92), 0.78),
        (Vec3::new(0.36, 0.05, 0.93), 0.88),
    ] {
        let n = n.normalize();
        let over = p.dot(n) - keep;
        if over > 0.0 {
            p -= n * over * 0.88;
        }
    }
    // Tilted sedimentary / impact-melt ledges step the flanks in and out
    let bed = Vec3::new(0.22, 0.95, -0.21).normalize();
    let layer = (p.dot(bed) * 4.2).rem_euclid(1.0);
    let side = (1.0 - d.y * d.y).max(0.0).sqrt();
    p += Vec3::new(d.x, 0.0, d.z) * (layer - 0.5) * 0.20 * side;

    // Flattened, slightly buried foot
    if p.y < -0.30 {
        p.y = -0.30 + (p.y + 0.30) * 0.30;
    }
    p + Vec3::Y * 0.24
}

/// Displace a unit direction into an angular vertical ice crystal.
fn sculpt_ice(d: Vec3) -> Vec3 {
    let ridge = 0.80 + 0.24 * (d.x * 3.7 + d.y * 2.3 - d.z * 4.1).sin().abs() + 0.13 * (d.y * 5.3 + d.z * 3.1 - d.x * 2.7).cos();
    let mut p = d * Vec3::new(0.72, 1.34, 0.76) * ridge;
    // Hexagonal prism faces with a cleaved, off-axis tip
    for k in 0..6 {
        let a = std::f32::consts::TAU * k as f32 / 6.0 + 0.3;
        let n = Vec3::new(a.cos(), 0.26, a.sin()).normalize();
        let over = p.dot(n) - 0.56;
        if over > 0.0 {
            p -= n * over * 0.85;
        }
    }
    if p.y < -0.25 {
        p.y = -0.25 + (p.y + 0.25) * 0.35;
    }
    p + Vec3::Y * 0.32
}

// ============================================================================
// GPU Resource Management & Instanced Render Passes
// ============================================================================

struct InstancedShadowUniforms {
    light_vp: Option<glow::UniformLocation>,
}

struct InstancedSolidUniforms {
    view_proj: Option<glow::UniformLocation>,
    light_vp: Option<glow::UniformLocation>,
    camera_pos: Option<glow::UniformLocation>,
    sun_dir: Option<glow::UniformLocation>,
    earth_up: Option<glow::UniformLocation>,
    earthshine_strength: Option<glow::UniformLocation>,
    space_blend: Option<glow::UniformLocation>,
    engine_light_pos: Option<glow::UniformLocation>,
    engine_light_col: Option<glow::UniformLocation>,
    hdr_enabled: Option<glow::UniformLocation>,
    shadow_enabled: Option<glow::UniformLocation>,
    time_s: Option<glow::UniformLocation>,
    airflow_dir: Option<glow::UniformLocation>,
    heat_dir_strength: Option<glow::UniformLocation>,
    planet_bounce: Option<glow::UniformLocation>,
    sun_vis: Option<glow::UniformLocation>,
    engine_throttle: Option<glow::UniformLocation>,
    spot_pos: [Option<glow::UniformLocation>; 4],
    spot_dir: [Option<glow::UniformLocation>; 4],
    spot_color: Option<glow::UniformLocation>,
    spot_count: Option<glow::UniformLocation>,
    shadow_map: Option<glow::UniformLocation>,
    detail_map: Option<glow::UniformLocation>,
    has_detail_map: Option<glow::UniformLocation>,
}

struct PlasmaShellUniforms {
    view_proj: Option<glow::UniformLocation>,
    camera_pos: Option<glow::UniformLocation>,
    airflow_dir: Option<glow::UniformLocation>,
    intensity: Option<glow::UniformLocation>,
    mach: Option<glow::UniformLocation>,
    plasma_color: Option<glow::UniformLocation>,
    time_s: Option<glow::UniformLocation>,
    layer: Option<glow::UniformLocation>,
    hdr_enabled: Option<glow::UniformLocation>,
}

/// Persistent static GPU mesh for one `(part_id, catalog_rev)`.
struct GpuPartMesh {
    vao: glow::VertexArray,
    vbo: glow::Buffer,
    vertex_count: i32,
}

/// Static GPU-instanced spacecraft part renderer.
///
/// Owns:
/// - `shadow_program` + `solid_program` (GLSL 330 core instanced shaders)
/// - `instance_vbo`: shared streaming per-instance buffer (`GL_STREAM_DRAW`, divisor `1`),
///   uploaded ONCE per frame via buffer orphaning with per-batch vertex attribute offsets
///   (zero mid-frame offset-0 overwrites / zero Mesa Intel Iris pipeline stalls!)
/// - `mesh_cache`: O(1) zero-alloc `HashMap<String, (u64, GpuPartMesh)>` with automatic
///   stale-revision eviction on TOML hot-reload.
pub struct InstancedPartGfx {
    shadow_program: glow::Program,
    shadow_uniforms: InstancedShadowUniforms,
    solid_program: glow::Program,
    solid_uniforms: InstancedSolidUniforms,
    plasma_program: glow::Program,
    plasma_uniforms: PlasmaShellUniforms,
    instance_vbo: glow::Buffer,
    instance_vbo_cap: Cell<usize>,
    /// Reusable per-frame staging buffer so all batches upload in ONE orphaned transfer.
    frame_instances: RefCell<Vec<PartInstanceGpu>>,
    /// Per-batch `(batch_idx, byte_offset, instance_count)` slices into `instance_vbo` for the current frame.
    frame_slices: RefCell<Vec<(usize, i32, i32)>>,
    mesh_cache: RefCell<HashMap<String, (u64, GpuPartMesh)>>,
    latest_catalog_rev: Cell<u64>,
    detail_tex: Option<glow::Texture>,
}

impl InstancedPartGfx {
    /// Compile instanced shadow, solid PBR, and 3D plasma-shell programs and allocate the shared streaming instance VBO.
    pub fn new(gl: &glow::Context) -> Result<Self, String> {
        unsafe {
            let shadow_program =
                compile_instanced_program(gl, INSTANCED_SHADOW_VERT_SRC, INSTANCED_SHADOW_FRAG_SRC)?;
            let solid_program = match compile_instanced_program(
                gl,
                INSTANCED_SOLID_VERT_SRC,
                INSTANCED_SOLID_FRAG_SRC,
            ) {
                Ok(p) => p,
                Err(e) => {
                    gl.delete_program(shadow_program);
                    return Err(e);
                }
            };
            let plasma_program = match compile_instanced_program(
                gl,
                PLASMA_SHELL_VERT_SRC,
                PLASMA_SHELL_FRAG_SRC,
            ) {
                Ok(p) => p,
                Err(e) => {
                    gl.delete_program(shadow_program);
                    gl.delete_program(solid_program);
                    return Err(e);
                }
            };

            let instance_vbo = match gl.create_buffer() {
                Ok(b) => b,
                Err(e) => {
                    gl.delete_program(shadow_program);
                    gl.delete_program(solid_program);
                    gl.delete_program(plasma_program);
                    return Err(e.to_string());
                }
            };

            let shadow_uniforms = InstancedShadowUniforms {
                light_vp: gl.get_uniform_location(shadow_program, "u_light_vp"),
            };
            let solid_uniforms = InstancedSolidUniforms {
                view_proj: gl.get_uniform_location(solid_program, "u_view_proj"),
                light_vp: gl.get_uniform_location(solid_program, "u_light_vp"),
                camera_pos: gl.get_uniform_location(solid_program, "u_camera_pos"),
                sun_dir: gl.get_uniform_location(solid_program, "u_sun_dir"),
                earth_up: gl.get_uniform_location(solid_program, "u_earth_up"),
                earthshine_strength: gl.get_uniform_location(solid_program, "u_earthshine_strength"),
                space_blend: gl.get_uniform_location(solid_program, "u_space_blend"),
                engine_light_pos: gl.get_uniform_location(solid_program, "u_engine_light_pos"),
                engine_light_col: gl.get_uniform_location(solid_program, "u_engine_light_col"),
                hdr_enabled: gl.get_uniform_location(solid_program, "u_hdr_enabled"),
                shadow_enabled: gl.get_uniform_location(solid_program, "u_shadow_enabled"),
                time_s: gl.get_uniform_location(solid_program, "u_time_s"),
                airflow_dir: gl.get_uniform_location(solid_program, "u_airflow_dir"),
                heat_dir_strength: gl.get_uniform_location(solid_program, "u_heat_dir_strength"),
                planet_bounce: gl.get_uniform_location(solid_program, "u_planet_bounce"),
                sun_vis: gl.get_uniform_location(solid_program, "u_sun_vis"),
                engine_throttle: gl.get_uniform_location(solid_program, "u_engine_throttle"),
                spot_pos: [
                    gl.get_uniform_location(solid_program, "u_spot_pos[0]"),
                    gl.get_uniform_location(solid_program, "u_spot_pos[1]"),
                    gl.get_uniform_location(solid_program, "u_spot_pos[2]"),
                    gl.get_uniform_location(solid_program, "u_spot_pos[3]"),
                ],
                spot_dir: [
                    gl.get_uniform_location(solid_program, "u_spot_dir[0]"),
                    gl.get_uniform_location(solid_program, "u_spot_dir[1]"),
                    gl.get_uniform_location(solid_program, "u_spot_dir[2]"),
                    gl.get_uniform_location(solid_program, "u_spot_dir[3]"),
                ],
                spot_color: gl.get_uniform_location(solid_program, "u_spot_color"),
                spot_count: gl.get_uniform_location(solid_program, "u_spot_count"),
                shadow_map: gl.get_uniform_location(solid_program, "u_shadow_map"),
                detail_map: gl.get_uniform_location(solid_program, "u_detail_map"),
                has_detail_map: gl.get_uniform_location(solid_program, "u_has_detail_map"),
            };
            let plasma_uniforms = PlasmaShellUniforms {
                view_proj: gl.get_uniform_location(plasma_program, "u_view_proj"),
                camera_pos: gl.get_uniform_location(plasma_program, "u_camera_pos"),
                airflow_dir: gl.get_uniform_location(plasma_program, "u_airflow_dir"),
                intensity: gl.get_uniform_location(plasma_program, "u_intensity"),
                mach: gl.get_uniform_location(plasma_program, "u_mach"),
                plasma_color: gl.get_uniform_location(plasma_program, "u_plasma_color"),
                time_s: gl.get_uniform_location(plasma_program, "u_time_s"),
                layer: gl.get_uniform_location(plasma_program, "u_layer"),
                hdr_enabled: gl.get_uniform_location(plasma_program, "u_hdr_enabled"),
            };

            Ok(Self {
                shadow_program,
                shadow_uniforms,
                solid_program,
                solid_uniforms,
                plasma_program,
                plasma_uniforms,
                instance_vbo,
                instance_vbo_cap: Cell::new(0),
                frame_instances: RefCell::new(Vec::with_capacity(256)),
                frame_slices: RefCell::new(Vec::with_capacity(32)),
                mesh_cache: RefCell::new(HashMap::new()),
                latest_catalog_rev: Cell::new(0),
                detail_tex: create_detail_atlas_texture(gl),
            })
        }
    }

    /// Number of part meshes currently cached in GPU memory.
    #[allow(dead_code)]
    pub fn cached_mesh_count(&self) -> usize {
        self.mesh_cache.borrow().len()
    }

    /// Check whether `(part_id, catalog_rev)` is already uploaded to the GPU cache (O(1) zero-alloc).
    #[allow(dead_code)]
    pub fn has_mesh(&self, part_id: &str, catalog_rev: u64) -> bool {
        let cache = self.mesh_cache.borrow();
        matches!(cache.get(part_id), Some((rev, _)) if *rev == catalog_rev)
    }

    /// Ensure the deterministic procedural 3D surface boulder (`SCATTER_MESH_ROCK_ID`) and
    /// ice crystal (`SCATTER_MESH_ICE_ID`) static GPU meshes are uploaded once with `SCATTER_MESH_REV`.
    #[allow(dead_code)]
    pub fn ensure_scatter_meshes(&mut self, gl: &glow::Context) {
        for (id, is_ice) in [(SCATTER_MESH_ROCK_ID, false), (SCATTER_MESH_ICE_ID, true)] {
            if !self.has_mesh(id, SCATTER_MESH_REV) {
                self.ensure_mesh(gl, id, SCATTER_MESH_REV, &build_scatter_boulder_mesh(is_ice));
            }
        }
    }

    /// Upload a static local-space part mesh to the GPU **once** per `(part_id, catalog_rev)`.
    ///
    /// - Subsequent calls for the same `(part_id, catalog_rev)` are O(1) zero-alloc no-ops.
    /// - When `catalog_rev` advances (TOML hot-reload `R`), all stale-revision VAOs/VBOs are
    ///   automatically destroyed and evicted from GPU memory (preserving reserved procedural meshes).
    pub fn ensure_mesh(
        &self,
        gl: &glow::Context,
        part_id: &str,
        catalog_rev: u64,
        vertices: &[MeshVertex],
    ) {
        if vertices.is_empty() {
            return;
        }

        // Fast-path O(1) zero-alloc check before mutating
        {
            let cache = self.mesh_cache.borrow();
            if matches!(cache.get(part_id), Some((rev, _)) if *rev == catalog_rev) {
                return;
            }
        }

        // Purge stale catalog revisions whenever a newer TOML revision arrives
        // (never advance `latest_catalog_rev` for reserved procedural revisions!)
        if !is_reserved_mesh_rev(catalog_rev) && catalog_rev > self.latest_catalog_rev.get() {
            self.purge_stale_revisions(gl, catalog_rev);
            self.latest_catalog_rev.set(catalog_rev);
        }

        let mut cache = self.mesh_cache.borrow_mut();
        if matches!(cache.get(part_id), Some((rev, _)) if *rev == catalog_rev) {
            return;
        }

        unsafe {
            let Ok(vao) = gl.create_vertex_array() else {
                return;
            };
            let Ok(vbo) = gl.create_buffer() else {
                gl.delete_vertex_array(vao);
                return;
            };

            gl.bind_vertex_array(Some(vao));

            // Per-vertex static geometry (divisor = 0): loc 0 pos, loc 1 normal, loc 2 color
            gl.bind_buffer(glow::ARRAY_BUFFER, Some(vbo));
            gl.buffer_data_u8_slice(
                glow::ARRAY_BUFFER,
                bytemuck::cast_slice(vertices),
                glow::STATIC_DRAW,
            );
            let v_stride = size_of::<MeshVertex>() as i32;
            gl.enable_vertex_attrib_array(0);
            gl.vertex_attrib_pointer_f32(0, 3, glow::FLOAT, false, v_stride, 0);
            gl.vertex_attrib_divisor(0, 0);

            gl.enable_vertex_attrib_array(1);
            gl.vertex_attrib_pointer_f32(1, 3, glow::FLOAT, false, v_stride, 12);
            gl.vertex_attrib_divisor(1, 0);

            gl.enable_vertex_attrib_array(2);
            gl.vertex_attrib_pointer_f32(2, 4, glow::FLOAT, false, v_stride, 24);
            gl.vertex_attrib_divisor(2, 0);

            // Per-instance streaming attributes (divisor = 1) bound to shared `self.instance_vbo`:
            // loc 3..=6 = a_model (mat4 = 4x vec4), loc 7 = a_tint (vec4)
            gl.bind_buffer(glow::ARRAY_BUFFER, Some(self.instance_vbo));
            bind_instance_attribs_at_offset(gl, 0);

            gl.bind_buffer(glow::ARRAY_BUFFER, None);
            gl.bind_vertex_array(None);

            if let Some((_, old_mesh)) = cache.insert(
                part_id.to_owned(),
                (
                    catalog_rev,
                    GpuPartMesh {
                        vao,
                        vbo,
                        vertex_count: vertices.len() as i32,
                    },
                ),
            ) {
                gl.delete_vertex_array(old_mesh.vao);
                gl.delete_buffer(old_mesh.vbo);
            }
        }
    }

    /// Delete and remove all cached GPU meshes whose `catalog_rev != active_rev`
    /// (always preserving built-in procedural meshes, see [`RESERVED_MESH_REV_BASE`]).
    pub fn purge_stale_revisions(&self, gl: &glow::Context, active_rev: u64) {
        let mut cache = self.mesh_cache.borrow_mut();
        unsafe {
            cache.retain(|_, (rev, mesh)| {
                if *rev != active_rev && !is_reserved_mesh_rev(*rev) {
                    gl.delete_vertex_array(mesh.vao);
                    gl.delete_buffer(mesh.vbo);
                    false
                } else {
                    true
                }
            });
        }
    }

    /// Upload ALL instances across all batches for the frame into `instance_vbo` in ONE orphaned
    /// buffer upload. Must be called once at the start of the frame before `draw_shadow_pass` /
    /// `draw_solid_pass` so neither pass ever overwrites `instance_vbo` mid-frame!
    pub fn upload_frame_instances(&self, gl: &glow::Context, batches: &[PartInstanceBatch]) {
        let mut flat = self.frame_instances.borrow_mut();
        let mut slices = self.frame_slices.borrow_mut();
        flat.clear();
        slices.clear();

        if batches.is_empty() {
            return;
        }

        if let Some(max_rev) = batches
            .iter()
            .filter(|b| !is_reserved_mesh_rev(b.catalog_rev))
            .map(|b| b.catalog_rev)
            .max()
        {
            if max_rev > self.latest_catalog_rev.get() {
                self.purge_stale_revisions(gl, max_rev);
                self.latest_catalog_rev.set(max_rev);
            }
        }

        let cache = self.mesh_cache.borrow();
        if cache.is_empty() {
            return;
        }

        let elem_bytes = size_of::<PartInstanceGpu>();
        for (batch_idx, batch) in batches.iter().enumerate() {
            if batch.instances.is_empty() {
                continue;
            }
            let Some((rev, mesh)) = cache.get(batch.part_id.as_str()) else {
                continue;
            };
            if *rev != batch.catalog_rev || mesh.vertex_count <= 0 {
                continue;
            }
            let byte_offset = (flat.len() * elem_bytes) as i32;
            let count = batch.instances.len() as i32;
            flat.extend_from_slice(&batch.instances);
            slices.push((batch_idx, byte_offset, count));
        }

        if !flat.is_empty() {
            unsafe {
                upload_instance_buffer_orphaned(
                    gl,
                    self.instance_vbo,
                    &self.instance_vbo_cap,
                    bytemuck::cast_slice(&flat),
                );
                gl.bind_buffer(glow::ARRAY_BUFFER, None);
            }
        }
    }

    /// Instanced directional shadow-map depth pass.
    ///
    /// Expects the caller (`GlSceneRenderer`) to have bound the shadow FBO, viewport, depth state,
    /// polygon offset, and `color_mask(false, false, false, false)`.
    pub fn draw_shadow_pass(
        &self,
        gl: &glow::Context,
        light_vp: Mat4,
        batches: &[PartInstanceBatch],
    ) {
        if batches.is_empty() {
            return;
        }

        // Fallback upload if caller didn't pre-upload for this frame
        if self.frame_slices.borrow().is_empty() {
            self.upload_frame_instances(gl, batches);
        }

        let slices = self.frame_slices.borrow();
        if slices.is_empty() {
            return;
        }
        let cache = self.mesh_cache.borrow();
        if cache.is_empty() {
            return;
        }

        unsafe {
            gl.use_program(Some(self.shadow_program));
            if let Some(loc) = &self.shadow_uniforms.light_vp {
                let lvp = light_vp.to_cols_array();
                gl.uniform_matrix_4_f32_slice(Some(loc), false, &lvp);
            }

            gl.bind_buffer(glow::ARRAY_BUFFER, Some(self.instance_vbo));
            for &(batch_idx, byte_offset, count) in slices.iter() {
                let Some(batch) = batches.get(batch_idx) else {
                    continue;
                };
                let Some((rev, mesh)) = cache.get(batch.part_id.as_str()) else {
                    continue;
                };
                if *rev != batch.catalog_rev || mesh.vertex_count <= 0 {
                    continue;
                }

                gl.bind_vertex_array(Some(mesh.vao));
                bind_instance_attribs_at_offset(gl, byte_offset);
                gl.draw_arrays_instanced(glow::TRIANGLES, 0, mesh.vertex_count, count);
            }

            gl.bind_vertex_array(None);
            gl.bind_buffer(glow::ARRAY_BUFFER, None);
        }
    }

    /// Instanced opaque PBR / Procedural IBL / Vogel-Disk PCF Shadow / Engine-Light pass
    /// (backwards-compatible wrapper forwarding `InstancedLightEnv::default()`).
    #[allow(dead_code, clippy::too_many_arguments)]
    pub fn draw_solid_pass(
        &self,
        gl: &glow::Context,
        view_proj: Mat4,
        light_vp: Mat4,
        camera_pos: Vec3,
        sun_dir: Vec3,
        earth_up: Vec3,
        earthshine_strength: f32,
        space_blend: f32,
        engine_light_pos: Vec3,
        engine_light_col: Vec3,
        hdr_enabled: bool,
        shadow_enabled: bool,
        shadow_tex: Option<glow::Texture>,
        time_s: f32,
        airflow_dir: Vec3,
        heat_dir_strength: f32,
        batches: &[PartInstanceBatch],
    ) {
        let default_env = InstancedLightEnv::default();
        self.draw_solid_pass_with_env(
            gl,
            view_proj,
            light_vp,
            camera_pos,
            sun_dir,
            earth_up,
            earthshine_strength,
            space_blend,
            engine_light_pos,
            engine_light_col,
            hdr_enabled,
            shadow_enabled,
            shadow_tex,
            time_s,
            airflow_dir,
            heat_dir_strength,
            &default_env,
            batches,
        );
    }

    /// Instanced opaque 15-Material PBR / Dynamic Planetshine IBL / 4-Spot Night Floodlights /
    /// Rotated 9-Tap Vogel-Disk PCF Shadow / Engine-Light pass.
    #[allow(clippy::too_many_arguments)]
    pub fn draw_solid_pass_with_env(
        &self,
        gl: &glow::Context,
        view_proj: Mat4,
        light_vp: Mat4,
        camera_pos: Vec3,
        sun_dir: Vec3,
        earth_up: Vec3,
        earthshine_strength: f32,
        space_blend: f32,
        engine_light_pos: Vec3,
        engine_light_col: Vec3,
        hdr_enabled: bool,
        shadow_enabled: bool,
        shadow_tex: Option<glow::Texture>,
        time_s: f32,
        airflow_dir: Vec3,
        heat_dir_strength: f32,
        env: &InstancedLightEnv,
        batches: &[PartInstanceBatch],
    ) {
        if batches.is_empty() {
            return;
        }

        // Fallback upload if caller didn't pre-upload for this frame (e.g. shadow pass skipped)
        if self.frame_slices.borrow().is_empty() {
            self.upload_frame_instances(gl, batches);
        }

        let slices = self.frame_slices.borrow();
        if slices.is_empty() {
            return;
        }
        let cache = self.mesh_cache.borrow();
        if cache.is_empty() {
            return;
        }

        let sun = sun_dir
            .try_normalize()
            .unwrap_or_else(|| Vec3::new(0.75, 0.35, 0.56).normalize());
        let up = earth_up.try_normalize().unwrap_or(Vec3::Y);
        let air = airflow_dir.try_normalize().unwrap_or(Vec3::Y);
        let dir_strength = if heat_dir_strength.is_finite() {
            heat_dir_strength.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let planet_bounce = Vec3::new(
            if env.planet_bounce.x.is_finite() {
                env.planet_bounce.x.max(0.0)
            } else {
                0.24
            },
            if env.planet_bounce.y.is_finite() {
                env.planet_bounce.y.max(0.0)
            } else {
                0.54
            },
            if env.planet_bounce.z.is_finite() {
                env.planet_bounce.z.max(0.0)
            } else {
                0.96
            },
        );
        let sun_vis = if env.sun_vis.is_finite() {
            env.sun_vis.clamp(0.0, 1.0)
        } else {
            1.0
        };
        let engine_throttle = if env.engine_throttle.is_finite() {
            env.engine_throttle.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let spot_count = env.spot_count.clamp(0, 4);
        let spot_color = Vec3::new(
            if env.spot_color.x.is_finite() {
                env.spot_color.x.max(0.0)
            } else {
                0.0
            },
            if env.spot_color.y.is_finite() {
                env.spot_color.y.max(0.0)
            } else {
                0.0
            },
            if env.spot_color.z.is_finite() {
                env.spot_color.z.max(0.0)
            } else {
                0.0
            },
        );
        let vp = view_proj.to_cols_array();
        let lvp = light_vp.to_cols_array();

        unsafe {
            gl.enable(glow::DEPTH_TEST);
            gl.depth_func(glow::LESS);
            gl.depth_mask(true);
            gl.disable(glow::BLEND);
            gl.disable(glow::CULL_FACE);

            gl.use_program(Some(self.solid_program));
            if let Some(loc) = &self.solid_uniforms.view_proj {
                gl.uniform_matrix_4_f32_slice(Some(loc), false, &vp);
            }
            if let Some(loc) = &self.solid_uniforms.light_vp {
                gl.uniform_matrix_4_f32_slice(Some(loc), false, &lvp);
            }
            if let Some(loc) = &self.solid_uniforms.camera_pos {
                gl.uniform_3_f32(Some(loc), camera_pos.x, camera_pos.y, camera_pos.z);
            }
            if let Some(loc) = &self.solid_uniforms.sun_dir {
                gl.uniform_3_f32(Some(loc), sun.x, sun.y, sun.z);
            }
            if let Some(loc) = &self.solid_uniforms.earth_up {
                gl.uniform_3_f32(Some(loc), up.x, up.y, up.z);
            }
            if let Some(loc) = &self.solid_uniforms.earthshine_strength {
                gl.uniform_1_f32(Some(loc), earthshine_strength);
            }
            if let Some(loc) = &self.solid_uniforms.space_blend {
                gl.uniform_1_f32(Some(loc), space_blend);
            }
            if let Some(loc) = &self.solid_uniforms.engine_light_pos {
                gl.uniform_3_f32(
                    Some(loc),
                    engine_light_pos.x,
                    engine_light_pos.y,
                    engine_light_pos.z,
                );
            }
            if let Some(loc) = &self.solid_uniforms.engine_light_col {
                gl.uniform_3_f32(
                    Some(loc),
                    engine_light_col.x,
                    engine_light_col.y,
                    engine_light_col.z,
                );
            }
            if let Some(loc) = &self.solid_uniforms.hdr_enabled {
                gl.uniform_1_f32(Some(loc), if hdr_enabled { 1.0 } else { 0.0 });
            }
            let use_shadow = shadow_enabled && shadow_tex.is_some();
            if let Some(loc) = &self.solid_uniforms.shadow_enabled {
                gl.uniform_1_f32(Some(loc), if use_shadow { 1.0 } else { 0.0 });
            }
            if let Some(loc) = &self.solid_uniforms.time_s {
                gl.uniform_1_f32(Some(loc), time_s);
            }
            if let Some(loc) = &self.solid_uniforms.airflow_dir {
                gl.uniform_3_f32(Some(loc), air.x, air.y, air.z);
            }
            if let Some(loc) = &self.solid_uniforms.heat_dir_strength {
                gl.uniform_1_f32(Some(loc), dir_strength);
            }
            if let Some(loc) = &self.solid_uniforms.planet_bounce {
                gl.uniform_3_f32(
                    Some(loc),
                    planet_bounce.x,
                    planet_bounce.y,
                    planet_bounce.z,
                );
            }
            if let Some(loc) = &self.solid_uniforms.sun_vis {
                gl.uniform_1_f32(Some(loc), sun_vis);
            }
            if let Some(loc) = &self.solid_uniforms.engine_throttle {
                gl.uniform_1_f32(Some(loc), engine_throttle);
            }
            for i in 0..4 {
                if let Some(loc) = &self.solid_uniforms.spot_pos[i] {
                    let p = env.spot_pos[i];
                    gl.uniform_3_f32(Some(loc), p.x, p.y, p.z);
                }
                if let Some(loc) = &self.solid_uniforms.spot_dir[i] {
                    let d = env.spot_dir[i].try_normalize().unwrap_or(Vec3::NEG_Y);
                    gl.uniform_3_f32(Some(loc), d.x, d.y, d.z);
                }
            }
            if let Some(loc) = &self.solid_uniforms.spot_color {
                gl.uniform_3_f32(Some(loc), spot_color.x, spot_color.y, spot_color.z);
            }
            if let Some(loc) = &self.solid_uniforms.spot_count {
                gl.uniform_1_i32(Some(loc), spot_count);
            }

            // Bind shadow map on TEXTURE3 (matches GlSceneRenderer convention, avoids PlanetGfx TEXTURE0/1)
            gl.active_texture(glow::TEXTURE3);
            gl.bind_texture(glow::TEXTURE_2D, shadow_tex);
            if let Some(loc) = &self.solid_uniforms.shadow_map {
                gl.uniform_1_i32(Some(loc), 3);
            }

            // Bind procedural 512x512 RGBA8 PBR detail atlas on TEXTURE4
            let has_detail = self.detail_tex.is_some();
            gl.active_texture(glow::TEXTURE4);
            gl.bind_texture(glow::TEXTURE_2D, self.detail_tex);
            if let Some(loc) = &self.solid_uniforms.detail_map {
                gl.uniform_1_i32(Some(loc), 4);
            }
            if let Some(loc) = &self.solid_uniforms.has_detail_map {
                gl.uniform_1_f32(Some(loc), if has_detail { 1.0 } else { 0.0 });
            }

            gl.bind_buffer(glow::ARRAY_BUFFER, Some(self.instance_vbo));
            for &(batch_idx, byte_offset, count) in slices.iter() {
                let Some(batch) = batches.get(batch_idx) else {
                    continue;
                };
                let Some((rev, mesh)) = cache.get(batch.part_id.as_str()) else {
                    continue;
                };
                if *rev != batch.catalog_rev || mesh.vertex_count <= 0 {
                    continue;
                }

                gl.bind_vertex_array(Some(mesh.vao));
                bind_instance_attribs_at_offset(gl, byte_offset);
                gl.draw_arrays_instanced(glow::TRIANGLES, 0, mesh.vertex_count, count);
            }

            gl.bind_vertex_array(None);
            gl.bind_buffer(glow::ARRAY_BUFFER, None);
            gl.active_texture(glow::TEXTURE4);
            gl.bind_texture(glow::TEXTURE_2D, None);
            gl.active_texture(glow::TEXTURE3);
            gl.bind_texture(glow::TEXTURE_2D, None);
            gl.active_texture(glow::TEXTURE0);
        }
    }

    /// True 3D Plasma-Shell extrusion pass (2 concentric additive sheaths: tight inner bow shock
    /// + wider turbulent outer ionization sheath) reusing the exact same per-part VAOs and
    /// already-uploaded single-frame `instance_vbo` slices.
    pub fn draw_plasma_shell_pass(
        &self,
        gl: &glow::Context,
        view_proj: Mat4,
        camera_pos: Vec3,
        params: &PlasmaRenderParams,
        hdr_enabled: bool,
        batches: &[PartInstanceBatch],
    ) {
        let intensity = if params.intensity.is_finite() {
            params.intensity.clamp(0.0, 1.0)
        } else {
            0.0
        };
        if intensity <= 0.01 || batches.is_empty() {
            return;
        }

        // Fallback upload if caller didn't pre-upload for this frame
        if self.frame_slices.borrow().is_empty() {
            self.upload_frame_instances(gl, batches);
        }

        let slices = self.frame_slices.borrow();
        if slices.is_empty() {
            return;
        }
        let cache = self.mesh_cache.borrow();
        if cache.is_empty() {
            return;
        }

        let air = params.airflow_dir.try_normalize().unwrap_or(Vec3::Y);
        let mach = if params.mach.is_finite() {
            params.mach.max(0.5)
        } else {
            1.0
        };
        let pcol = [
            if params.plasma_color[0].is_finite() {
                params.plasma_color[0].max(0.0)
            } else {
                1.0
            },
            if params.plasma_color[1].is_finite() {
                params.plasma_color[1].max(0.0)
            } else {
                0.56
            },
            if params.plasma_color[2].is_finite() {
                params.plasma_color[2].max(0.0)
            } else {
                0.16
            },
        ];
        let time_s = if params.time_s.is_finite() {
            params.time_s
        } else {
            0.0
        };
        let vp = view_proj.to_cols_array();

        unsafe {
            gl.enable(glow::DEPTH_TEST);
            gl.depth_func(glow::LESS);
            gl.depth_mask(false);
            gl.enable(glow::BLEND);
            gl.blend_func(glow::SRC_ALPHA, glow::ONE);
            gl.disable(glow::CULL_FACE);

            gl.use_program(Some(self.plasma_program));
            if let Some(loc) = &self.plasma_uniforms.view_proj {
                gl.uniform_matrix_4_f32_slice(Some(loc), false, &vp);
            }
            if let Some(loc) = &self.plasma_uniforms.camera_pos {
                gl.uniform_3_f32(Some(loc), camera_pos.x, camera_pos.y, camera_pos.z);
            }
            if let Some(loc) = &self.plasma_uniforms.airflow_dir {
                gl.uniform_3_f32(Some(loc), air.x, air.y, air.z);
            }
            if let Some(loc) = &self.plasma_uniforms.intensity {
                gl.uniform_1_f32(Some(loc), intensity);
            }
            if let Some(loc) = &self.plasma_uniforms.mach {
                gl.uniform_1_f32(Some(loc), mach);
            }
            if let Some(loc) = &self.plasma_uniforms.plasma_color {
                gl.uniform_3_f32(Some(loc), pcol[0], pcol[1], pcol[2]);
            }
            if let Some(loc) = &self.plasma_uniforms.time_s {
                // A changing Mach changes intensity, not the age of the entire flow.
                gl.uniform_1_f32(Some(loc), (time_s * 13.0).rem_euclid(256.) as f32);
            }
            if let Some(loc) = &self.plasma_uniforms.hdr_enabled {
                gl.uniform_1_f32(Some(loc), if hdr_enabled { 1.0 } else { 0.0 });
            }

            gl.bind_buffer(glow::ARRAY_BUFFER, Some(self.instance_vbo));
            // Two concentric layers: 0.0 = tight bright inner bow sheath, 1.0 = wider turbulent outer ionization sheath
            for layer in [0.0_f32, 1.0_f32] {
                if let Some(loc) = &self.plasma_uniforms.layer {
                    gl.uniform_1_f32(Some(loc), layer);
                }
                for &(batch_idx, byte_offset, count) in slices.iter() {
                    let Some(batch) = batches.get(batch_idx) else {
                        continue;
                    };
                    let Some((rev, mesh)) = cache.get(batch.part_id.as_str()) else {
                        continue;
                    };
                    if *rev != batch.catalog_rev || mesh.vertex_count <= 0 {
                        continue;
                    }

                    gl.bind_vertex_array(Some(mesh.vao));
                    bind_instance_attribs_at_offset(gl, byte_offset);
                    gl.draw_arrays_instanced(glow::TRIANGLES, 0, mesh.vertex_count, count);
                }
            }

            gl.bind_vertex_array(None);
            gl.bind_buffer(glow::ARRAY_BUFFER, None);
            gl.depth_mask(true);
        }
    }

    /// Clear cached per-frame instance slice metadata (called at end of frame so next frame always
    /// uploads fresh transforms even if a caller calls `draw_solid_pass` directly).
    pub fn end_frame(&self) {
        self.frame_slices.borrow_mut().clear();
    }

    /// Cleanly delete all cached GPU mesh VAOs/VBOs, the shared instance VBO, and shader programs.
    pub fn destroy(&self, gl: &glow::Context) {
        let mut cache = self.mesh_cache.borrow_mut();
        unsafe {
            for (_, (_, mesh)) in cache.drain() {
                gl.delete_vertex_array(mesh.vao);
                gl.delete_buffer(mesh.vbo);
            }
            gl.delete_buffer(self.instance_vbo);
            gl.delete_program(self.shadow_program);
            gl.delete_program(self.solid_program);
            gl.delete_program(self.plasma_program);
            if let Some(tex) = self.detail_tex {
                gl.delete_texture(tex);
            }
        }
    }
}

const DETAIL_ATLAS_SIZE: usize = 512;

/// Generate a tileable 512x512 RGBA8 procedural PBR detail atlas:
/// - R, G: tangent-space detail normal (128 = flat)
/// - B: roughness micro-variation (128 = neutral)
/// - A: panel seam / rivet AO (255 = unoccluded)
pub fn build_detail_atlas_rgba8(size: usize) -> Vec<u8> {
    let mut out = vec![0u8; size * size * 4];
    let mut height = vec![0.0_f32; size * size];
    let mut ao = vec![1.0_f32; size * size];
    let mut rough = vec![0.5_f32; size * size];

    let hash_tile = |ix: i32, iy: i32, period: i32| -> f32 {
        let x = ix.rem_euclid(period) as u32;
        let y = iy.rem_euclid(period) as u32;
        let mut h = x.wrapping_mul(374_761_393).wrapping_add(y.wrapping_mul(668_265_263));
        h = (h ^ (h >> 13)).wrapping_mul(1_274_126_177);
        ((h ^ (h >> 16)) & 0x00ff_ffff) as f32 / 16_777_215.0
    };
    let tile_noise = |u: f32, v: f32, period: i32| -> f32 {
        let px = u * period as f32;
        let py = v * period as f32;
        let x0 = px.floor() as i32;
        let y0 = py.floor() as i32;
        let fx = px - x0 as f32;
        let fy = py - y0 as f32;
        let sx = fx * fx * (3.0 - 2.0 * fx);
        let sy = fy * fy * (3.0 - 2.0 * fy);
        let a = hash_tile(x0, y0, period);
        let b = hash_tile(x0 + 1, y0, period);
        let c = hash_tile(x0, y0 + 1, period);
        let d = hash_tile(x0 + 1, y0 + 1, period);
        let ab = a + (b - a) * sx;
        let cd = c + (d - c) * sx;
        ab + (cd - ab) * sy
    };

    let panels = 4.0_f32;
    let rivets_per_edge = 8.0_f32;
    for y in 0..size {
        let v = y as f32 / size as f32;
        for x in 0..size {
            let u = x as f32 / size as f32;
            let idx = y * size + x;

            let n1 = tile_noise(u, v, 8) - 0.5;
            let n2 = tile_noise(u, v, 16) - 0.5;
            let n3 = tile_noise(u, v, 32) - 0.5;
            let grain = n1 * 0.5 + n2 * 0.3 + n3 * 0.2;

            let pu = (u * panels).fract();
            let pv = (v * panels).fract();
            let dx = pu.min(1.0 - pu);
            let dy = pv.min(1.0 - pv);
            let seam_w = 0.022_f32;
            let seam_x = (1.0 - (dx / seam_w).clamp(0.0, 1.0)).powi(2);
            let seam_y = (1.0 - (dy / seam_w).clamp(0.0, 1.0)).powi(2);
            let seam = seam_x.max(seam_y);

            let mut rivet = 0.0_f32;
            if dx > seam_w * 1.1 && dx < seam_w * 3.8 {
                let ry = (v * panels * rivets_per_edge).fract() - 0.5;
                let rx = (dx - seam_w * 2.4) / (seam_w * 1.35);
                let r2 = rx * rx + (ry * 3.2) * (ry * 3.2);
                if r2 < 1.0 {
                    rivet = rivet.max(1.0 - r2);
                }
            }
            if dy > seam_w * 1.1 && dy < seam_w * 3.8 {
                let rx = (u * panels * rivets_per_edge).fract() - 0.5;
                let ry = (dy - seam_w * 2.4) / (seam_w * 1.35);
                let r2 = (rx * 3.2) * (rx * 3.2) + ry * ry;
                if r2 < 1.0 {
                    rivet = rivet.max(1.0 - r2);
                }
            }

            height[idx] = grain * 0.35 - seam * 0.65 - rivet * 0.25;
            ao[idx] = (1.0 - seam * 0.38 - rivet * 0.18 + grain * 0.06).clamp(0.35, 1.0);
            rough[idx] = (0.5 + grain * 0.24 + seam * 0.22 + rivet * 0.10).clamp(0.05, 0.95);
        }
    }

    let strength = 2.6_f32;
    for y in 0..size {
        let ym = (y + size - 1) % size;
        let yp = (y + 1) % size;
        for x in 0..size {
            let xm = (x + size - 1) % size;
            let xp = (x + 1) % size;
            let idx = y * size + x;
            let hx = height[y * size + xp] - height[y * size + xm];
            let hy = height[yp * size + x] - height[ym * size + x];
            let nx = (-hx * strength).clamp(-1.0, 1.0);
            let ny = (-hy * strength).clamp(-1.0, 1.0);
            let nz = (1.0 - nx * nx - ny * ny).max(0.0).sqrt();
            let inv_l = 1.0 / (nx * nx + ny * ny + nz * nz).sqrt().max(1e-5);
            let o = idx * 4;
            out[o] = ((nx * inv_l * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0).round() as u8;
            out[o + 1] = ((ny * inv_l * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0).round() as u8;
            out[o + 2] = (rough[idx].clamp(0.0, 1.0) * 255.0).round() as u8;
            out[o + 3] = (ao[idx].clamp(0.0, 1.0) * 255.0).round() as u8;
        }
    }
    out
}

unsafe fn create_detail_atlas_texture(gl: &glow::Context) -> Option<glow::Texture> {
    let tex = gl.create_texture().ok()?;
    let pixels = build_detail_atlas_rgba8(DETAIL_ATLAS_SIZE);
    gl.bind_texture(glow::TEXTURE_2D, Some(tex));
    gl.tex_parameter_i32(glow::TEXTURE_2D, glow::TEXTURE_WRAP_S, glow::REPEAT as i32);
    gl.tex_parameter_i32(glow::TEXTURE_2D, glow::TEXTURE_WRAP_T, glow::REPEAT as i32);
    gl.tex_parameter_i32(
        glow::TEXTURE_2D,
        glow::TEXTURE_MIN_FILTER,
        glow::LINEAR_MIPMAP_LINEAR as i32,
    );
    gl.tex_parameter_i32(glow::TEXTURE_2D, glow::TEXTURE_MAG_FILTER, glow::LINEAR as i32);
    gl.tex_image_2d(
        glow::TEXTURE_2D,
        0,
        glow::RGBA8 as i32,
        DETAIL_ATLAS_SIZE as i32,
        DETAIL_ATLAS_SIZE as i32,
        0,
        glow::RGBA,
        glow::UNSIGNED_BYTE,
        glow::PixelUnpackData::Slice(Some(&pixels)),
    );
    gl.generate_mipmap(glow::TEXTURE_2D);
    gl.bind_texture(glow::TEXTURE_2D, None);
    Some(tex)
}

/// Bind per-instance attribute pointers (`loc 3..=7`) on the currently bound VAO + `instance_vbo`
/// starting at `base_byte_offset`.
#[inline]
unsafe fn bind_instance_attribs_at_offset(gl: &glow::Context, base_byte_offset: i32) {
    let i_stride = size_of::<PartInstanceGpu>() as i32;
    for col in 0..4_u32 {
        let loc = 3 + col;
        let offset = base_byte_offset + (col as i32) * 16;
        gl.enable_vertex_attrib_array(loc);
        gl.vertex_attrib_pointer_f32(loc, 4, glow::FLOAT, false, i_stride, offset);
        gl.vertex_attrib_divisor(loc, 1);
    }
    gl.enable_vertex_attrib_array(7);
    gl.vertex_attrib_pointer_f32(7, 4, glow::FLOAT, false, i_stride, base_byte_offset + 64);
    gl.vertex_attrib_divisor(7, 1);
}

/// Stream ALL per-instance bytes for the frame into `vbo` using buffer orphaning
/// (`glBufferData(NULL)` + `glBufferSubData`) so Mesa Intel Iris never stalls waiting for
/// the previous frame's draws to retire!
#[inline]
unsafe fn upload_instance_buffer_orphaned(
    gl: &glow::Context,
    vbo: glow::Buffer,
    cap: &Cell<usize>,
    bytes: &[u8],
) {
    let len = bytes.len();
    if len == 0 {
        return;
    }
    gl.bind_buffer(glow::ARRAY_BUFFER, Some(vbo));
    let alloc_bytes = if len <= cap.get() {
        cap.get()
    } else {
        let next = len.next_power_of_two().max(4096);
        cap.set(next);
        next
    };
    gl.buffer_data_size(glow::ARRAY_BUFFER, alloc_bytes as i32, glow::STREAM_DRAW);
    gl.buffer_sub_data_u8_slice(glow::ARRAY_BUFFER, 0, bytes);
}

unsafe fn compile_instanced_program(
    gl: &glow::Context,
    vert_src: &str,
    frag_src: &str,
) -> Result<glow::Program, String> {
    let vs = gl
        .create_shader(glow::VERTEX_SHADER)
        .map_err(|e| e.to_string())?;
    gl.shader_source(vs, vert_src);
    gl.compile_shader(vs);
    if !gl.get_shader_compile_status(vs) {
        let log = gl.get_shader_info_log(vs);
        gl.delete_shader(vs);
        return Err(format!("Instanced vertex shader compile error: {log}"));
    }

    let fs = gl
        .create_shader(glow::FRAGMENT_SHADER)
        .map_err(|e| e.to_string())?;
    gl.shader_source(fs, frag_src);
    gl.compile_shader(fs);
    if !gl.get_shader_compile_status(fs) {
        let log = gl.get_shader_info_log(fs);
        gl.delete_shader(vs);
        gl.delete_shader(fs);
        return Err(format!("Instanced fragment shader compile error: {log}"));
    }

    let program = gl.create_program().map_err(|e| e.to_string())?;
    gl.attach_shader(program, vs);
    gl.attach_shader(program, fs);
    gl.link_program(program);
    gl.delete_shader(vs);
    gl.delete_shader(fs);

    if !gl.get_program_link_status(program) {
        let log = gl.get_program_info_log(program);
        gl.delete_program(program);
        return Err(format!("Instanced shader program link error: {log}"));
    }
    Ok(program)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::{align_of, size_of};

    #[test]
    fn part_instance_gpu_layout_is_80_bytes_and_pod() {
        assert_eq!(size_of::<PartInstanceGpu>(), 80);
        assert_eq!(align_of::<PartInstanceGpu>(), 4);
        assert_eq!(size_of::<[[f32; 4]; 4]>(), 64);
        assert_eq!(size_of::<[f32; 4]>(), 16);

        let mat = Mat4::from_translation(Vec3::new(1.5, -2.25, 3.75));
        let inst = PartInstanceGpu::from_mat4(mat);
        let bytes: &[u8] = bytemuck::bytes_of(&inst);
        assert_eq!(bytes.len(), 80);

        let roundtrip: PartInstanceGpu = *bytemuck::from_bytes(bytes);
        assert_eq!(roundtrip.model_cols, mat.to_cols_array_2d());
        assert_eq!(roundtrip.tint_rgba, [0.0, 0.0, 0.0, TINT_MODE_NONE]);
    }

    #[test]
    fn build_instanced_batches_groups_500_identical_parts_into_single_batch() {
        let mut items = Vec::with_capacity(500);
        for i in 0..500_usize {
            let model = Mat4::from_translation(Vec3::new(0.0, i as f32 * 2.5, 0.0));
            items.push(("tank_methalox_large", 7_u64, PartInstanceGpu::from_mat4(model)));
        }

        let batches = build_instanced_batches(items);
        assert_eq!(batches.len(), 1);
        assert_eq!(batches[0].part_id, "tank_methalox_large");
        assert_eq!(batches[0].catalog_rev, 7);
        assert_eq!(batches[0].instances.len(), 500);
        assert_eq!(
            batches[0].instances[499].model_cols[3],
            [0.0, 499.0 * 2.5, 0.0, 1.0]
        );
    }

    #[test]
    fn tint_packing_encodes_heat_selection_hover_and_ghost_modes() {
        // Below threshold -> untinted
        assert_eq!(
            PartInstanceGpu::pack_heat_tint(0.01),
            [0.0, 0.0, 0.0, TINT_MODE_NONE]
        );
        // Active reentry heat -> strength clamped in (0, 1] with warm orange-red RGB
        let hot = PartInstanceGpu::pack_heat_tint(1.4);
        assert!((hot[3] - 1.0).abs() < 1e-6);
        assert!(hot[0] > hot[1] && hot[1] > hot[2]);

        // Selection & hover pack distinct shader mode tags
        let sel = PartInstanceGpu::pack_selected_tint();
        assert_eq!(sel[3], TINT_MODE_SELECTED);
        assert!(sel[0] > 0.3 && sel[1] > 0.2);

        let hov = PartInstanceGpu::pack_hovered_tint();
        assert_eq!(hov[3], TINT_MODE_HOVERED);
        assert!(hov[1] > hov[0] && hov[2] > hov[0]);

        // Placement ghost valid vs invalid
        let ghost_ok = PartInstanceGpu::pack_ghost_tint(true);
        let ghost_bad = PartInstanceGpu::pack_ghost_tint(false);
        assert_eq!(ghost_ok[3], TINT_MODE_GHOST);
        assert_eq!(ghost_bad[3], TINT_MODE_GHOST);
        assert!(ghost_ok[1] > ghost_ok[0]);
        assert!(ghost_bad[0] > ghost_bad[1]);
    }

    #[test]
    fn build_instanced_batches_into_reuses_capacity_and_handles_large_catalogs() {
        let mut batches = Vec::new();
        let m = Mat4::IDENTITY;
        build_instanced_batches_into(
            [
                ("tank_a", 1, PartInstanceGpu::from_mat4(m)),
                ("eng_b", 1, PartInstanceGpu::from_mat4(m)),
                ("tank_a", 1, PartInstanceGpu::from_mat4(m)),
            ],
            &mut batches,
        );
        assert_eq!(batches.len(), 2);
        assert_eq!(batches[0].instances.len(), 2);
        let ptr_before = batches[0].part_id.as_ptr();
        let cap_before = batches[0].instances.capacity();

        // Second frame with same keys reuses both String allocation and Vec capacity
        build_instanced_batches_into(
            [("tank_a", 1, PartInstanceGpu::from_mat4(m))],
            &mut batches,
        );
        assert_eq!(batches[0].part_id.as_ptr(), ptr_before);
        assert_eq!(batches[0].instances.capacity(), cap_before);
        assert_eq!(batches[0].instances.len(), 1);
        assert!(batches[1].instances.is_empty());

        // >32 distinct part IDs exercises fallback HashMap path cleanly
        let names: Vec<String> = (0..40).map(|i| format!("part_{i}")).collect();
        let mut large_batches = Vec::new();
        build_instanced_batches_into(
            names
                .iter()
                .chain(names.iter())
                .map(|s| (s.as_str(), 2, PartInstanceGpu::from_mat4(m))),
            &mut large_batches,
        );
        assert_eq!(large_batches.len(), 40);
        assert!(large_batches.iter().all(|b| b.instances.len() == 2));
    }

    #[test]
    fn plasma_render_params_default_and_shader_sources_are_well_formed() {
        let p = PlasmaRenderParams::default();
        assert_eq!(p.airflow_dir, Vec3::Y);
        assert_eq!(p.intensity, 0.0);
        assert_eq!(p.mach, 1.0);
        assert_eq!(p.plasma_color, [1.0, 0.56, 0.16]);
        assert_eq!(p.time_s, 0.0);

        assert!(INSTANCED_SOLID_VERT_SRC.contains("flat out int v_mat_id;"));
        assert!(INSTANCED_SOLID_VERT_SRC.contains("out float v_emissive;"));
        assert!(INSTANCED_SOLID_VERT_SRC.contains("out vec3 v_local_pos;"));
        assert!(INSTANCED_SOLID_FRAG_SRC.contains("u_airflow_dir"));
        assert!(INSTANCED_SOLID_FRAG_SRC.contains("u_heat_dir_strength"));
        assert!(INSTANCED_SOLID_FRAG_SRC.contains("u_planet_bounce"));
        assert!(INSTANCED_SOLID_FRAG_SRC.contains("u_sun_vis"));
        assert!(INSTANCED_SOLID_FRAG_SRC.contains("u_engine_throttle"));
        assert!(INSTANCED_SOLID_FRAG_SRC.contains("u_spot_pos[4]"));
        assert!(INSTANCED_SOLID_FRAG_SRC.contains("u_spot_dir[4]"));
        assert!(INSTANCED_SOLID_FRAG_SRC.contains("u_spot_color"));
        assert!(INSTANCED_SOLID_FRAG_SRC.contains("u_spot_count"));
        assert!(INSTANCED_SOLID_FRAG_SRC.contains("abs(mode - 5.0) < 0.25"));
        assert!(INSTANCED_SOLID_FRAG_SRC.contains("abs(mode - 4.0) < 0.25"));
        assert!(INSTANCED_SOLID_FRAG_SRC.contains("mat_id == 14"));
        assert!(INSTANCED_SOLID_FRAG_SRC.contains("0.00045"));
        assert!(PLASMA_SHELL_VERT_SRC.contains("0.143 * exp(3.24 / m2)"));
        assert!(PLASMA_SHELL_VERT_SRC.contains("mix(local_radial, a_normal, 0.35)"));
        assert!(PLASMA_SHELL_VERT_SRC.contains("u_layer"));
        assert!(PLASMA_SHELL_FRAG_SRC.contains("u_plasma_color"));
        assert!(PLASMA_SHELL_FRAG_SRC.contains("u_hdr_enabled"));
    }

    #[test]
    fn detail_cell_encoding_and_relief_shaders_stay_in_sync_with_part_meshes() {
        for needle in [
            "void isogrid_relief(",
            "vec3 foil_facet(",
            "cells = floor(emissive * 500.0 + 0.5);", // part_meshes::mt_cells packs n * 0.002
            "vec3(1.0, 0.78, 0.32)",
            "in vec3 v_local_n;",
            "flat in float v_lathe_r;",
        ] {
            assert!(INSTANCED_SOLID_FRAG_SRC.contains(needle), "fragment shader lost `{needle}`");
        }
        for needle in ["out vec3 v_local_n;", "flat out float v_lathe_r;", "flat out vec3 v_axis_y;"] {
            assert!(INSTANCED_SOLID_VERT_SRC.contains(needle), "vertex shader lost `{needle}`");
        }
    }

    #[test]
    fn reserved_procedural_revisions_survive_catalog_reloads() {
        use crate::scene::part_meshes::EVA_ASTRONAUT_MESH_REV;

        for rev in [SCATTER_MESH_REV, EVA_ASTRONAUT_MESH_REV, RESERVED_MESH_REV_BASE] {
            assert!(is_reserved_mesh_rev(rev));
        }
        // TOML catalog revisions count up from 1 on every hot-reload
        for rev in [0, 1, 2, 10_000] {
            assert!(!is_reserved_mesh_rev(rev));
        }
        for id in [SCATTER_MESH_ROCK_ID, SCATTER_MESH_ICE_ID, EVA_ASTRONAUT_MESH_ID] {
            assert!(build_reserved_mesh(id).is_some_and(|v| !v.is_empty()), "{id}");
        }
        assert!(build_reserved_mesh("tank_methalox_small").is_none());
    }

    #[test]
    fn scatter_boulder_meshes_have_80_craggy_watertight_faces() {
        use crate::scene::part_meshes::unpack_mat_alpha;

        for (is_ice, want) in [(false, MAT_REGOLITH), (true, MAT_SOLAR_GLASS)] {
            let mesh = build_scatter_boulder_mesh(is_ice);
            assert_eq!(mesh.len(), 80 * 3);

            let mut edges: HashMap<[[u32; 3]; 2], i32> = HashMap::new();
            let (mut darkest, mut brightest) = (f32::MAX, 0.0_f32);
            for t in mesh.as_chunks::<3>().0 {
                let p = [0, 1, 2].map(|k| Vec3::from_array(t[k].pos));
                let face = (p[1] - p[0]).cross(p[2] - p[0]);
                assert!(face.length() > 1e-4, "degenerate facet");
                for (k, v) in t.iter().enumerate() {
                    let (mat, em) = unpack_mat_alpha(v.color[3]);
                    assert_eq!(mat, want);
                    assert!(em.abs() < 1e-4);
                    let n = Vec3::from_array(v.normal);
                    assert!((n.length() - 1.0).abs() < 1e-3);
                    assert!(n.dot(face.normalize()) > 0.999, "facets are flat shaded");
                    darkest = darkest.min(v.color[1]);
                    brightest = brightest.max(v.color[1]);
                    // Each directed edge must be cancelled by its opposite twin
                    let (a, b) = (t[k].pos.map(f32::to_bits), t[(k + 1) % 3].pos.map(f32::to_bits));
                    if a < b {
                        *edges.entry([a, b]).or_default() += 1;
                    } else {
                        *edges.entry([b, a]).or_default() -= 1;
                    }
                }
            }
            assert_eq!(edges.len(), 120);
            assert!(edges.values().all(|&n| n == 0), "mesh must be closed and consistently wound");
            assert!(brightest > darkest * 1.25, "indentations must read darker: {darkest}..{brightest}");
        }

        let scatter_tint = PartInstanceGpu::pack_scatter_tint([0.62, 0.34, 0.22]);
        assert_eq!(scatter_tint[3], TINT_MODE_SCATTER_TINT);
    }
}
