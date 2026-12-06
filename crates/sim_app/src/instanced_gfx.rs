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
    pub time_s: f32,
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
/// using per-instance `a_model` (locs 3..6) and forwards `a_tint` (loc 7) to the fragment shader.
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

    v_world_pos = world_pos;
    v_local_pos = a_pos;
    v_normal = world_n;
    v_color = a_color;
    v_tint = a_tint;
    v_view_dir = u_camera_pos - world_pos;
    v_light_space_pos = u_light_vp * world_pos4;
    gl_Position = u_view_proj * world_pos4;
}
"#;

/// Instanced full PBR / Procedural Tri-Planar Aerospace Detail / IBL / 3×3 PCF Shadow /
/// Engine Firelight fragment shader matching `renderer.rs::SOLID_FRAG_SRC` quality,
/// with GPU-side `v_tint` heat glow, VAB selection/hover highlight, and placement ghost modes.
pub const INSTANCED_SOLID_FRAG_SRC: &str = r#"#version 330 core
in vec3 v_world_pos;
in vec3 v_local_pos;
in vec3 v_normal;
in vec4 v_color;
in vec4 v_tint;
in vec3 v_view_dir;
in vec4 v_light_space_pos;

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
uniform sampler2D u_shadow_map;

out vec4 frag_color;

vec3 aces_tonemap(vec3 x) {
    const float a = 2.51;
    const float b = 0.03;
    const float c = 2.43;
    const float d = 0.59;
    const float e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0);
}

// Fast deterministic 2D hash & value noise for procedural aerospace metal grain & patina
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

// Analytic Procedural IBL Environment Reflection along R = reflect(-V, N)
// - VAB Hangar (`space_blend < -0.5`): bright overhead skylights, industrial steel walls, concrete bounce
// - Atmosphere (`space_blend ~ 0..0.5`): azure sky zenith, luminous horizon glow, olive/coastal ground bounce
// - Orbit / Space (`space_blend ~ 1.0`): pitch-black sky above, vivid blue-and-white Earthshine hemisphere below
vec3 sample_env_ibl(vec3 r_dir, float roughness, vec3 sun_dir, vec3 up_dir, float space_blend) {
    float r_up = dot(r_dir, up_dir);
    float r_sun = max(dot(r_dir, sun_dir), 0.0);
    float blur = clamp(roughness, 0.06, 0.95);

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
    float sun_lit = smoothstep(-0.22, 0.45, dot(up_dir, sun_dir));

    vec3 atmo_env = vec3(0.0);
    if (sp < 0.999) {
        vec3 atmo_zenith  = vec3(0.14, 0.36, 0.76) * (0.35 + 0.65 * sun_lit);
        vec3 atmo_horizon = vec3(0.66, 0.80, 0.96) * (0.30 + 0.70 * sun_lit);
        vec3 atmo_ground  = vec3(0.16, 0.19, 0.15) * (0.25 + 0.75 * sun_lit);
        float h_band = exp(-abs(r_up) * mix(11.0, 2.4, blur));
        atmo_env = mix(atmo_ground, atmo_zenith, smoothstep(-0.08 - blur * 0.2, 0.12 + blur * 0.25, r_up));
        atmo_env = mix(atmo_env, atmo_horizon, h_band * (0.86 - blur * 0.28));
    }

    vec3 orbit_env = vec3(0.0);
    if (sp > 0.001) {
        vec3 space_sky = vec3(0.012, 0.018, 0.032);
        float cloud_swirl = smoothstep(0.35, 0.75, 0.5 + 0.5 * sin(r_dir.x * 5.2 + r_dir.z * 3.8));
        vec3 earth_ocean = mix(vec3(0.08, 0.20, 0.44), vec3(0.32, 0.62, 1.06), sun_lit);
        vec3 earth_cloud = mix(vec3(0.16, 0.26, 0.42), vec3(0.76, 0.86, 0.98), sun_lit);
        vec3 earth_hemi = mix(earth_ocean, earth_cloud, cloud_swirl * (0.38 * (1.0 - blur * 0.6)));
        float limb_glow = exp(-abs(r_up + 0.16) * mix(12.0, 3.0, blur)) * (0.35 + 0.65 * sun_lit);
        orbit_env = mix(earth_hemi, space_sky, smoothstep(-0.22 - blur * 0.22, 0.04 + blur * 0.22, r_up));
        orbit_env += vec3(0.46, 0.78, 1.22) * limb_glow * (0.82 - blur * 0.35);
    }

    vec3 env = mix(atmo_env, orbit_env, sp);
    float sun_exp = mix(110.0, 10.0, blur);
    env += vec3(1.55, 1.46, 1.32) * pow(r_sun, sun_exp) * mix(1.25, 0.18, blur);
    return env;
}

// Fast analytical hemisphere diffuse IBL (skips expensive trig/exp/pow in diffuse irradiance)
vec3 sample_env_diffuse_hemi(vec3 n_dir, vec3 sun_dir, vec3 up_dir, float space_blend) {
    float n_up = dot(n_dir, up_dir);
    float t_up = smoothstep(-0.55, 0.65, n_up);
    if (space_blend < -0.5) {
        vec3 floor_col = vec3(0.27, 0.28, 0.30);
        vec3 ceil_col  = vec3(0.56, 0.61, 0.68);
        return mix(floor_col, ceil_col, t_up);
    }
    float sp = clamp(space_blend, 0.0, 1.0);
    float sun_lit = smoothstep(-0.22, 0.45, dot(up_dir, sun_dir));
    vec3 atmo_g = vec3(0.18, 0.21, 0.17) * (0.25 + 0.75 * sun_lit);
    vec3 atmo_s = vec3(0.32, 0.52, 0.84) * (0.32 + 0.68 * sun_lit);
    vec3 atmo_d = mix(atmo_g, atmo_s, t_up);

    vec3 earth_d = mix(vec3(0.10, 0.22, 0.46), vec3(0.42, 0.68, 1.04), sun_lit);
    vec3 space_d = vec3(0.015, 0.022, 0.038);
    vec3 orbit_d = mix(earth_d, space_d, smoothstep(-0.35, 0.35, n_up));
    return mix(atmo_d, orbit_d, sp);
}

// Procedural aerospace sheet-metal panel seams, rivets, and brushed grain on one 2D projection plane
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

// 9-tap (3x3) PCF shadow sampling with normal-offset slope bias & soft border fade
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
    float bias = max(0.00055, 0.0024 * (1.0 - ndotl));

    vec2 texel = 1.0 / vec2(textureSize(u_shadow_map, 0));
    float shadow = 0.0;

    for (int y = -1; y <= 1; ++y) {
        for (int x = -1; x <= 1; ++x) {
            vec2 offset = vec2(float(x), float(y)) * texel * 1.15;
            float pcf_depth = texture(u_shadow_map, proj.xy + offset).r;
            shadow += (proj.z - bias <= pcf_depth) ? 1.0 : 0.0;
        }
    }
    shadow /= 9.0;

    vec2 edge_d = min(proj.xy, vec2(1.0) - proj.xy);
    float edge_fade = smoothstep(0.0, 0.06, min(edge_d.x, edge_d.y));
    return mix(1.0, shadow, edge_fade);
}

// Apply per-instance GPU tint (heat glow, VAB selection/hover highlight, or placement ghost)
void apply_instance_tint(
    inout vec3 albedo,
    inout float emissive,
    out vec3 extra_glow,
    vec4 tint,
    vec3 n,
    float ndotv,
    float time_s
) {
    extra_glow = vec3(0.0);
    float mode = tint.a;
    if (mode <= 0.001) {
        return;
    }

    if (mode >= 3.5) {
        // VAB Placement Ghost preview (valid green / invalid red holographic pulse)
        float luma = clamp(dot(albedo, vec3(0.30, 0.59, 0.11)), 0.25, 0.95);
        float pulse = 0.92 + 0.08 * sin(time_s * 5.0);
        float fresnel = pow(1.0 - clamp(ndotv, 0.0, 1.0), 2.2);
        albedo = clamp(tint.rgb * luma + tint.rgb * 0.18, 0.0, 1.0);
        emissive = max(emissive, 0.52);
        extra_glow = tint.rgb * (0.22 + 0.45 * fresnel) * pulse;
    } else if (mode >= 2.5) {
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
    float emissive = clamp(v_color.a, 0.0, 1.0);

    vec3 tint_glow;
    apply_instance_tint(albedo, emissive, tint_glow, v_tint, n, max(dot(n, v), 0.001), u_time_s);

    // Infer plausible spacecraft material properties (metallic fuselage/nozzles vs matte painted tanks)
    float max_c = max(albedo.r, max(albedo.g, albedo.b));
    float min_c = min(albedo.r, min(albedo.g, albedo.b));
    float sat = (max_c - min_c) / max(max_c, 1e-4);
    float metallic = clamp((1.0 - sat * 1.45) * smoothstep(0.18, 0.88, max_c), 0.10, 0.88);
    float roughness = mix(0.48, 0.17, metallic);

    // --- Procedural Tri-Planar Aerospace Surface Micro-Detail (zero aliasing via distance LOD) ---
    // Uses v_local_pos so panel seams & rivets stay rock-solid locked onto spinning/moving rocket parts!
    float detail_lod = (1.0 - smoothstep(18.0, 92.0, cam_dist)) * (1.0 - emissive * 0.85);
    float micro_ao = 1.0;
    vec3 shaded_n = n;

    if (detail_lod > 0.01) {
        vec3 bw = abs(n);
        vec3 bw2 = bw * bw;
        bw = bw2 * bw2;
        bw /= max(bw.x + bw.y + bw.z, 1e-5);

        vec4 det = vec4(0.0);
        if (bw.x > 0.04) det += panel_detail_2d(v_local_pos.zy, metallic) * bw.x;
        if (bw.y > 0.04) det += panel_detail_2d(v_local_pos.xz, metallic) * bw.y;
        if (bw.z > 0.04) det += panel_detail_2d(v_local_pos.xy, metallic) * bw.z;

        float horiz_damp = 1.0 - smoothstep(0.75, 0.96, abs(n.y)) * 0.65;
        float sat_damp = 1.0 - smoothstep(0.22, 0.58, sat) * 0.78;
        float seam_scale = detail_lod * horiz_damp * sat_damp;

        float seam = det.x * seam_scale;
        float rivets = det.y * seam_scale;
        float grain = det.z * detail_lod * mix(1.0, 0.45, smoothstep(0.30, 0.65, sat));
        float bevel = det.w * seam_scale;

        float horiz_band = 1.0 - smoothstep(0.008, 0.024, abs(fract(v_local_pos.y * 0.52) - 0.5));
        float weld_seam = horiz_band * (1.0 - abs(n.y)) * seam_scale * 0.45;
        float total_seam = clamp(seam * 0.68 + weld_seam, 0.0, 1.0);

        float foam_tex = (vnoise2(v_local_pos.xz * 7.5 + v_local_pos.y * 5.2) - 0.5) * (1.0 - metallic) * detail_lod * 0.55;
        float dark_metal = smoothstep(0.40, 0.15, max_c) * (1.0 - sat);
        float patina = vnoise2(v_local_pos.xy * 2.8 + v_local_pos.zy * 2.8) * dark_metal * detail_lod;

        albedo *= 1.0 - total_seam * 0.070 - rivets * 0.032 + bevel * 0.022 + grain * 0.055 - patina * 0.075;
        albedo = max(albedo, vec3(0.01));

        roughness = clamp(
            roughness + total_seam * 0.13 + rivets * 0.05 + foam_tex * 0.08 - grain * 0.065 * metallic + patina * 0.09,
            0.08,
            0.86
        );
        micro_ao = 1.0 - total_seam * 0.09 - rivets * 0.035;

        vec3 up_ref = abs(n.y) < 0.94 ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0);
        vec3 t_u = normalize(cross(up_ref, n));
        vec3 t_v = cross(n, t_u);
        float bump_u = (grain * 0.075 + foam_tex * 0.07) * (0.35 + 0.65 * detail_lod);
        float bump_v = ((bevel - total_seam * 0.42) * 0.09 + rivets * 0.06) * detail_lod;
        shaded_n = normalize(n + t_u * bump_u + t_v * bump_v);
    }

    // --- Real-Time 2048x2048 3x3 PCF Directional Shadow ---
    float shadow = sample_shadow_pcf(v_light_space_pos, n, l);

    float ndotl_raw = dot(shaded_n, l);
    float ndotl = max(ndotl_raw, 0.0);
    float ndotv = max(dot(shaded_n, v), 0.001);
    vec3 h = normalize(l + v);
    float ndoth = max(dot(shaded_n, h), 0.0);
    float vdoth = max(dot(v, h), 0.0);

    // GGX microfacet specular + Schlick Fresnel for crisp aerospace metallic highlights
    float a = roughness * roughness;
    float a2 = a * a;
    float denom = ndoth * ndoth * (a2 - 1.0) + 1.0;
    float d_ggx = a2 / (3.14159265 * denom * denom + 1e-5);
    float k = (roughness + 1.0) * (roughness + 1.0) * 0.125;
    float g_v = ndotv / (ndotv * (1.0 - k) + k);
    float g_l = ndotl / (ndotl * (1.0 - k) + k);
    float g_smith = g_v * g_l;

    vec3 f0 = mix(vec3(0.045), albedo * 0.88 + vec3(0.12), metallic);
    float omvh = 1.0 - vdoth;
    float omvh2 = omvh * omvh;
    vec3 fresnel = f0 + (1.0 - f0) * (omvh2 * omvh2 * omvh);

    vec3 spec_brdf = (d_ggx * g_smith * fresnel) / max(4.0 * ndotv * ndotl, 0.02);
    vec3 spec_clamped = min(spec_brdf, vec3(mix(2.2, 4.2, u_hdr_enabled)));
    vec3 kd = (vec3(1.0) - fresnel) * (1.0 - metallic * 0.65);
    vec3 sun_color = vec3(1.08, 1.03, 0.96);
    vec3 direct = (kd * albedo * 0.96 + spec_clamped * 0.82) * sun_color * ndotl * shadow;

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
    float rim_sun = smoothstep(-0.25, 0.55, ndotl_raw);
    vec3 rim_light = mix(vec3(0.42, 0.68, 1.0), sun_color, 0.55)
        * fresnel_view * rim_sun * (0.14 + 0.24 * metallic) * (0.35 + 0.65 * shadow);

    // --- Analytic Procedural IBL Diffuse (fast hemisphere) & Specular Environment Reflections ---
    vec3 r_dir = reflect(-v, shaded_n);
    vec3 env_diffuse = sample_env_diffuse_hemi(shaded_n, l, up_dir, u_space_blend);
    vec3 env_spec    = sample_env_ibl(r_dir, roughness, l, up_dir, u_space_blend);

    vec3 fresnel_ibl = f0 + (max(vec3(1.0 - roughness), f0) - f0) * (fresnel_view * omnv);
    vec3 ambient = albedo * env_diffuse * (0.58 * (1.0 - metallic * 0.55)) * micro_ao;
    ambient += fresnel_ibl * env_spec * mix(0.28, 0.78, metallic) * (1.0 - roughness * 0.55) * micro_ao;

    // Extra crisp downward Earthshine fill in flight/orbit
    float nadir_facing = clamp(dot(shaded_n, -up_dir) * 0.72 + 0.28, 0.0, 1.0);
    float planet_sunlit = smoothstep(-0.22, 0.45, dot(up_dir, l));
    vec3 earth_bounce_tint = mix(vec3(0.08, 0.20, 0.40), vec3(0.24, 0.54, 0.96), planet_sunlit);
    vec3 earthshine = albedo * earth_bounce_tint * nadir_facing * u_earthshine_strength * 0.28 * micro_ao;

    // Reentry / aerodynamic heating glow: honor both explicit GPU heat tint & high-alt hot albedo
    float heat_alt = smoothstep(0.06, 0.22, u_space_blend);
    float heat_sig = smoothstep(0.38, 0.72, albedo.r - albedo.b) * smoothstep(0.72, 0.96, albedo.r);
    vec3 heat_emissive = vec3(1.25, 0.42, 0.08) * heat_sig * mix(0.32, 0.95, u_hdr_enabled) * u_earthshine_strength * heat_alt;

    vec3 hdr_lit = (ambient + direct + engine_lit + earthshine + rim_light + heat_emissive + tint_glow) * 1.04;

    if (u_hdr_enabled > 0.5) {
        vec3 final_hdr = mix(hdr_lit, albedo * 1.45 + tint_glow * 0.55, emissive);
        frag_color = vec4(max(final_hdr, vec3(0.0)), 1.0);
    } else {
        vec3 lit = aces_tonemap(hdr_lit * 1.06);
        vec3 final_rgb = mix(lit, clamp(albedo * 1.15 + tint_glow * 0.45, 0.0, 1.0), emissive);
        frag_color = vec4(clamp(final_rgb, 0.0, 1.0), 1.0);
    }
}
"#;

/// True 3D Plasma-Shell extrusion vertex shader (`glDrawArraysInstanced`).
///
/// Reuses the exact same per-part static VAOs and single-frame `instance_vbo` slices to wrap
/// ANY rocket, booster, fin, heatshield, or `.glb` contour in a Billig bow-shock + turbulent
/// downstream plasma wake at ANY angle of attack with zero extra CPU mesh generation.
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
out float v_wake_t;
out float v_part_heat;
out vec3 v_world_pos;
out vec3 v_world_n;

void main() {
    vec3 world_pos = (a_model * vec4(a_pos, 1.0)).xyz;

    // Exact cofactor/adjugate of upper 3x3 handles uniform & non-uniform scale cleanly
    mat3 m = mat3(a_model);
    vec3 c0 = cross(m[1], m[2]);
    vec3 c1 = cross(m[2], m[0]);
    vec3 c2 = cross(m[0], m[1]);
    vec3 n_raw = mat3(c0, c1, c2) * a_normal;
    vec3 world_n = normalize(length(n_raw) > 1e-6 ? n_raw : vec3(0.0, 1.0, 0.0));

    float ndotv = dot(world_n, u_airflow_dir);

    // Per-part exposure weight from a_tint.a (0.0 < a <= 1.0 -> per-part real temp_k heat).
    // Leeward shadowed parts (low temp) get reduced bow-shock brightness & thickness;
    // untinted/non-thermal parts default to a subtle baseline so rapid shock onset still wraps cleanly.
    float part_heat = (a_tint.a > 0.001 && a_tint.a <= 1.0)
        ? clamp(0.18 + 0.82 * a_tint.a, 0.18, 1.0)
        : 0.35;

    // Physical Billig detached bow-shock standoff correlation: delta/R = 0.143 * exp(3.24 / M^2)
    float m2 = max(u_mach * u_mach, 2.25);
    float billig = clamp(0.143 * exp(3.24 / m2), 0.14, 0.55);

    float intensity = clamp(u_intensity, 0.0, 1.0);
    float layer_scale = mix(1.0, 1.72, clamp(u_layer, 0.0, 1.0));
    float part_scale = mix(0.65, 1.08, part_heat);

    // Supersonic flow phase along airflow axis for dynamic wake undulation
    float axial = dot(world_pos, u_airflow_dir);
    vec3 lateral = world_pos - u_airflow_dir * axial;
    float flow_phase = axial * 1.85 + dot(lateral, vec3(2.3, 1.7, 2.9)) + u_time_s * (14.0 + u_mach * 3.2);

    vec3 extruded = world_pos;
    float wake_t = 0.0;

    // Windward bow-shock standoff envelope hugging 3D nose / heatshield / leading edges
    if (ndotv > 0.0) {
        float standoff = (0.06 + 0.24 * billig) * (0.5 + 0.5 * intensity) * layer_scale * part_scale;
        float wind_w = smoothstep(0.0, 0.35, ndotv);
        extruded += (world_n * 0.72 + u_airflow_dir * 0.48) * standoff * (0.55 + 0.45 * wind_w);
    }

    // Flanks & leeward faces sweep downstream along -u_airflow_dir into a fiery plasma wake
    if (ndotv <= 0.15) {
        float flank_blend = smoothstep(0.15, -0.18, ndotv);
        wake_t = clamp(pow(1.0 - max(ndotv, 0.0), 1.8), 0.0, 1.0);
        float wake_wave = 0.7 + 0.3 * sin(flow_phase + u_layer * 1.9);
        float wake_stretch = wake_t * (1.2 + 3.8 * intensity) * wake_wave * mix(0.75, 1.38, u_layer) * part_scale;
        float radial_expand = (0.10 + 0.25 * wake_t) * mix(0.85, 1.48, u_layer) * part_scale;
        extruded += (-u_airflow_dir * wake_stretch + world_n * radial_expand) * flank_blend;
        // Small transitional lip expansion across 0.0..0.15 so bow & wake join seamlessly without pinching
        extruded += world_n * (0.04 + 0.08 * billig) * layer_scale * (1.0 - flank_blend);
    }

    v_ndotv = ndotv;
    v_wake_t = wake_t;
    v_part_heat = part_heat;
    v_world_pos = extruded;
    v_world_n = world_n;

    gl_Position = u_view_proj * vec4(extruded, 1.0);
}
"#;

/// True 3D Plasma-Shell additive volumetric fragment shader.
///
/// Renders animated supersonic plasma streaks, view-angle Fresnel sheath wrapping,
/// incandescent white-gold stagnation core, atmospheric-gas mid sheath (`u_plasma_color`),
/// and fading turbulent downstream ionization wake.
pub const PLASMA_SHELL_FRAG_SRC: &str = r#"#version 330 core
in float v_ndotv;
in float v_wake_t;
in float v_part_heat;
in vec3 v_world_pos;
in vec3 v_world_n;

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

float plasma_fbm(vec2 p) {
    float v = 0.0;
    float amp = 0.55;
    for (int i = 0; i < 3; ++i) {
        v += amp * plasma_noise(p);
        p = p * 2.07 + vec2(11.3, 7.1);
        amp *= 0.48;
    }
    return v;
}

void main() {
    float intensity = clamp(u_intensity, 0.0, 1.0);
    if (intensity <= 0.005) {
        discard;
    }

    vec3 n = normalize(v_world_n);
    vec3 v = normalize(u_camera_pos - v_world_pos);
    float ndotv_view = abs(dot(n, v));

    // Luminous volumetric Fresnel sheath around silhouettes without washing out the solid craft underneath
    float fresnel = pow(1.0 - clamp(ndotv_view, 0.0, 1.0), 1.35);

    // Build orthonormal basis around incoming airflow for consistent 3D supersonic streak coordinates
    vec3 ref_axis = abs(u_airflow_dir.y) < 0.92 ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0);
    vec3 flow_u = normalize(cross(ref_axis, u_airflow_dir));
    vec3 flow_w = cross(u_airflow_dir, flow_u);

    float flow_coord = dot(v_world_pos, u_airflow_dir) + u_time_s * (18.0 + u_mach * 4.5);
    float radial_u = dot(v_world_pos, flow_u);
    float radial_w = dot(v_world_pos, flow_w);
    float azimuth = atan(radial_w, radial_u);

    // Animated supersonic plasma streaks streaming downstream
    vec2 uv_primary = vec2(azimuth * 3.8 + u_layer * 2.1, flow_coord * 0.42);
    vec2 uv_fine = vec2((radial_u + radial_w) * 1.45 - azimuth * 2.2, flow_coord * 0.88 - u_time_s * 6.5);
    float streak_a = plasma_fbm(uv_primary);
    float streak_b = plasma_noise(uv_fine);
    float streaks = clamp(streak_a * 0.68 + streak_b * 0.42, 0.0, 1.0);
    float tendril = smoothstep(0.24, 0.88, streaks);

    // Zone weights: stagnation bow core -> mid atmospheric sheath -> turbulent trailing ionization wake
    float stag_core = smoothstep(0.55, 0.92, v_ndotv);
    float wind_zone = smoothstep(-0.08, 0.58, v_ndotv);
    float wake_zone = smoothstep(0.15, -0.35, v_ndotv);

    // Color ramp:
    // - Stagnation core (ndotv > 0.55): HDR incandescent white-gold blended with atmospheric gas color
    // - Mid sheath: rich atmospheric gas u_plasma_color * 1.65
    // - Trailing ionization wake: fading turbulent plasma tendrils
    vec3 core_col = mix(u_plasma_color * 1.85, vec3(2.2, 1.85, 1.25), 0.72);
    vec3 mid_col = u_plasma_color * 1.65;
    vec3 wake_col = mix(u_plasma_color * 0.95, u_plasma_color * vec3(1.15, 0.72, 0.55), 0.35) * (0.45 + 0.95 * tendril);

    vec3 col = mix(wake_col, mid_col, wind_zone);
    col = mix(col, core_col, stag_core * mix(1.0, 0.45, u_layer));

    // Inner bow layer (u_layer == 0.0): crisp, bright, tight core + Fresnel edge
    // Outer ionization layer (u_layer == 1.0): wider, softer, more turbulent halo & trailing wake
    float inner_profile = mix(0.24, 1.0, fresnel) * (0.35 + 0.65 * wind_zone)
        + stag_core * (0.45 + 0.40 * ndotv_view)
        + wake_zone * tendril * (1.0 - v_wake_t * 0.55) * 0.55;
    float outer_profile = pow(fresnel, 0.85) * (0.42 + 0.78 * tendril) * (0.45 + 0.55 * wind_zone)
        + wake_zone * tendril * (1.0 - v_wake_t * 0.42) * 0.78;
    float layer_profile = mix(inner_profile, outer_profile * 0.68, clamp(u_layer, 0.0, 1.0));

    // Modulate by per-part heat exposure so leeward shielded parts don't emit a bright bow shock
    float part_mask = mix(0.32, 1.0, v_part_heat);
    float bow_flicker = 0.90 + 0.14 * sin(flow_coord * 1.3 + streak_b * 6.2831);
    float alpha = clamp(layer_profile * intensity * part_mask * bow_flicker * mix(0.88, 0.62, u_layer), 0.0, 0.95);

    if (alpha <= 0.004) {
        discard;
    }

    float hdr_scale = mix(0.82, 1.38, u_hdr_enabled);
    frag_color = vec4(max(col * hdr_scale, vec3(0.0)), alpha);
}
"#;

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
    shadow_map: Option<glow::UniformLocation>,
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
                shadow_map: gl.get_uniform_location(solid_program, "u_shadow_map"),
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

    /// Upload a static local-space part mesh to the GPU **once** per `(part_id, catalog_rev)`.
    ///
    /// - Subsequent calls for the same `(part_id, catalog_rev)` are O(1) zero-alloc no-ops.
    /// - When `catalog_rev` advances (TOML hot-reload `R`), all stale-revision VAOs/VBOs are
    ///   automatically destroyed and evicted from GPU memory.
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
        if catalog_rev > self.latest_catalog_rev.get() {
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

    /// Delete and remove all cached GPU meshes whose `catalog_rev != active_rev`.
    pub fn purge_stale_revisions(&self, gl: &glow::Context, active_rev: u64) {
        let mut cache = self.mesh_cache.borrow_mut();
        unsafe {
            cache.retain(|_, (rev, mesh)| {
                if *rev != active_rev {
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

        if let Some(max_rev) = batches.iter().map(|b| b.catalog_rev).max() {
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

    /// Instanced opaque PBR / Procedural IBL / 3×3 PCF Shadow / Engine-Light pass.
    #[allow(clippy::too_many_arguments)]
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

            // Bind shadow map on TEXTURE3 (matches GlSceneRenderer convention, avoids PlanetGfx TEXTURE0/1)
            gl.active_texture(glow::TEXTURE3);
            gl.bind_texture(glow::TEXTURE_2D, shadow_tex);
            if let Some(loc) = &self.solid_uniforms.shadow_map {
                gl.uniform_1_i32(Some(loc), 3);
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
                gl.uniform_1_f32(Some(loc), time_s);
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
        }
    }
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

        assert!(INSTANCED_SOLID_FRAG_SRC.contains("u_airflow_dir"));
        assert!(INSTANCED_SOLID_FRAG_SRC.contains("u_heat_dir_strength"));
        assert!(PLASMA_SHELL_VERT_SRC.contains("0.143 * exp(3.24 / m2)"));
        assert!(PLASMA_SHELL_VERT_SRC.contains("u_layer"));
        assert!(PLASMA_SHELL_FRAG_SRC.contains("u_plasma_color"));
        assert!(PLASMA_SHELL_FRAG_SRC.contains("u_hdr_enabled"));
    }
}
