//! Cinematic GPU Soft-Particle & Volumetric Smoke / Cloud / Mach-Vapor / Spark System.
//!
//! Renders camera-facing procedural FBM volumetric billboards in a single instanced draw call
//! (`GL_TRIANGLES`, 6 vertices per quad, per-instance attributes at locations 1..=5 with
//! `vertex_attrib_divisor = 1`).
//!
//! Supported particle kinds (`SoftParticle::params[3]`):
//! - `0.0`: Launchpad flame-trench steam & billowing exhaust smoke (multi-octave swirling FBM,
//!   Henyey-Greenstein forward scattering, sunlit tops, cool shadowed undersides, and fiery
//!   orange-amber internal exhaust scattering near the nozzles).
//! - `1.0`: Atmospheric cumulus cloud billows (wide multi-lobe soft volumetric cloud puffs with
//!   crisp sunlit tops, atmospheric blue-gray bellies, and translucent feathered silhouettes).
//! - `2.0`: Prandtl-Glauert Mach 1 condensation vapor cone (silky translucent white-cyan mist
//!   swept cleanly around the interstage / nosecone).
//! - `3.0`: Hot HDR rocket flame-trench sparks & glowing embers (`RGB > 3.0` to engage Bloom).

use bytemuck::{Pod, Zeroable};
use glam::{DMat3, DVec3, Mat4, Vec3};
use glow::HasContext;
use std::cell::{Cell, RefCell};
use std::f32::consts::TAU;
use std::mem::size_of;

/// Particle kind tag: launchpad steam / exhaust smoke billows.
pub const PARTICLE_KIND_SMOKE: f32 = 0.0;
/// Particle kind tag: atmospheric volumetric cumulus cloud wisp.
pub const PARTICLE_KIND_CLOUD: f32 = 1.0;
/// Particle kind tag: Prandtl-Glauert transonic Mach 1 condensation vapor.
pub const PARTICLE_KIND_MACH_VAPOR: f32 = 2.0;
/// Particle kind tag: pinpoint HDR fiery spark / ember from the flame trench.
pub const PARTICLE_KIND_SPARK: f32 = 3.0;

/// One instanced GPU soft-particle billboard (64 bytes, 16-byte aligned).
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct SoftParticle {
    /// World / local-render-space billboard center.
    pub pos: [f32; 3],
    /// Billboard half-size in render units (meters).
    pub radius: f32,
    /// Base RGB color (may exceed `1.0` in HDR for fire/embers) and opacity alpha `[0..1]`.
    pub color: [f32; 4],
    /// Internal scatter / fire-lit HDR glow RGB in `.xyz`, billboard spin angle (radians) in `.w`.
    pub glow_color: [f32; 4],
    /// `x = seed (0..1000)`, `y = age (0..1)`, `z = softness (0.1..2.0)`,
    /// `w = kind (0=smoke/steam, 1=cloud, 2=mach_cone/vapor, 3=spark/ember)`.
    pub params: [f32; 4],
}

/// Optional scene depth & lighting environment for soft depth-faded volumetric particles.
/// Pass to [`ParticleGfx::draw_with_env`] or [`ParticleGfx::draw_with_depth`] so smoke, steam,
/// and vapor clouds smoothly fade where they intersect opaque launchpad/rocket geometry and pick
/// up incandescent under-lighting from active rocket engines.
#[derive(Debug, Clone, Copy)]
pub struct ParticleRenderEnv {
    /// Dedicated resolved scene depth texture (`DEPTH_COMPONENT24`) from
    /// `PostFxPipeline::resolved_depth_texture()`. When `None`, depth-fade is cleanly bypassed.
    pub depth_tex: Option<glow::Texture>,
    /// Camera clip planes `(near, far)` in meters used to linearize depth.
    pub near_far: (f32, f32),
    /// Active render target dimensions `(width, height)` in pixels.
    pub viewport: (f32, f32),
    /// Active engine nozzle / exhaust light position in local render coordinates.
    pub engine_light_pos: Vec3,
    /// Active engine exhaust HDR light RGB color (`Vec3::ZERO` when engines are off).
    pub engine_light_color: Vec3,
}

impl Default for ParticleRenderEnv {
    fn default() -> Self {
        Self {
            depth_tex: None,
            near_far: (0.2, 2500.0),
            viewport: (1.0, 1.0),
            engine_light_pos: Vec3::ZERO,
            engine_light_color: Vec3::ZERO,
        }
    }
}

/// Static 2-triangle unit quad covering `[-1, +1]` in XY.
const UNIT_QUAD_VERTS: [[f32; 2]; 6] = [
    [-1.0, -1.0],
    [1.0, -1.0],
    [1.0, 1.0],
    [-1.0, -1.0],
    [1.0, 1.0],
    [-1.0, 1.0],
];

const PARTICLE_VERT_SRC: &str = r#"#version 330 core
layout (location = 0) in vec2 a_quad_uv;
layout (location = 1) in vec3 a_pos;
layout (location = 2) in float a_radius;
layout (location = 3) in vec4 a_color;
layout (location = 4) in vec4 a_glow_color;
layout (location = 5) in vec4 a_params;

uniform mat4 u_view_proj;
uniform vec3 u_camera_pos;
uniform vec3 u_sun_dir;
uniform vec4 u_time_s;

out vec2 v_uv;
out vec4 v_color;
out vec4 v_glow_color;
out vec4 v_params;
out vec3 v_world_pos;
out vec3 v_cam_right;
out vec3 v_cam_up;
out vec3 v_cam_fwd;
out float v_cam_dist;
out float v_radius;

vec3 safe_normalize(vec3 v, vec3 fallback) {
    float len2 = dot(v, v);
    if (len2 > 1e-10) {
        return v * inversesqrt(len2);
    }
    return fallback;
}

void main() {
    // Extract exact camera right & up axes from view-projection rows 0 & 1
    vec3 right = safe_normalize(
        vec3(u_view_proj[0][0], u_view_proj[1][0], u_view_proj[2][0]),
        vec3(1.0, 0.0, 0.0)
    );
    vec3 up = safe_normalize(
        vec3(u_view_proj[0][1], u_view_proj[1][1], u_view_proj[2][1]),
        vec3(0.0, 1.0, 0.0)
    );
    // Re-orthogonalize up against right and form forward pointing toward camera
    up = safe_normalize(up - right * dot(up, right), vec3(0.0, 1.0, 0.0));
    vec3 cam_to_p = a_pos - u_camera_pos;
    float cam_dist = length(cam_to_p);
    vec3 view_to_cam = safe_normalize(-cam_to_p, cross(right, up));

    // Subtle per-puff turbulent billboard rotation from a_glow_color.a
    float angle = a_glow_color.a;
    float c = cos(angle);
    float s = sin(angle);
    vec2 r_uv = vec2(
        a_quad_uv.x * c - a_quad_uv.y * s,
        a_quad_uv.x * s + a_quad_uv.y * c
    );

    // Wide cumulus cloud wisps stretch horizontally for natural layered anvil/deck silhouettes
    float kind = a_params.w;
    vec2 aspect = vec2(1.0, 1.0);
    if (kind > 0.5 && kind < 1.5) {
        aspect = vec2(1.48, 0.80);
    } else if (kind > 1.5 && kind < 2.5) {
        aspect = vec2(1.18, 0.92);
    }

    vec2 scaled_uv = r_uv * aspect;
    vec3 world_p = a_pos + (right * scaled_uv.x + up * scaled_uv.y) * max(a_radius, 0.0);

    // Preserve unrotated screen-aligned local coordinates in v_uv so top/bottom sun & sky lighting
    // stays consistent with world/camera orientation while noise rotates via v_glow_color.a.
    v_uv = a_quad_uv;
    v_color = a_color;
    v_glow_color = a_glow_color;
    v_params = a_params;
    v_world_pos = world_p;
    v_cam_right = right;
    v_cam_up = up;
    v_cam_fwd = view_to_cam;
    v_cam_dist = cam_dist;
    v_radius = max(a_radius, 0.01);

    gl_Position = u_view_proj * vec4(world_p, 1.0);
}
"#;

const PARTICLE_FRAG_SRC: &str = r#"#version 330 core
in vec2 v_uv;
in vec4 v_color;
in vec4 v_glow_color;
in vec4 v_params;
in vec3 v_world_pos;
in vec3 v_cam_right;
in vec3 v_cam_up;
in vec3 v_cam_fwd;
in float v_cam_dist;
in float v_radius;

uniform sampler2D u_noise_tex;
uniform sampler2D u_depth_tex;
uniform int u_has_depth;
uniform vec2 u_near_far;
uniform vec2 u_viewport_size;
uniform vec3 u_camera_pos;
uniform vec3 u_sun_dir;
uniform vec3 u_engine_light_pos;
uniform vec3 u_engine_light_color;
uniform vec4 u_time_s;

out vec4 frag_color;

// Cancellation-free depth linearization matching PostFxPipeline (wide flight frustums)
float linearize_depth(float d) {
    float n = u_near_far.x;
    float f = u_near_far.y;
    return (n * f) / max(f * (1.0 - d) + n * d, 1e-5);
}

// Compute soft depth-fade against opaque scene geometry (eliminates hard flat quad intersections
// on the launchpad concrete deck, umbilical tower, and rocket hull).
float compute_depth_fade(float r2) {
    if (u_has_depth == 0) {
        return 1.0;
    }
    vec2 screen_uv = clamp(gl_FragCoord.xy / max(u_viewport_size, vec2(1.0)), vec2(0.0005), vec2(0.9995));
    float scene_d = texture(u_depth_tex, screen_uv).r;
    // Sky/far-plane background -> no solid intersection to fade against
    if (scene_d >= 0.99985) {
        return 1.0;
    }
    float scene_z = linearize_depth(scene_d);
    float frag_z = linearize_depth(gl_FragCoord.z);
    // Spherical billboard thickness offset pushes volumetric surface slightly toward camera
    // proportionally to puff thickness at this UV coordinate
    float sphere_half_thick = sqrt(max(0.0, 1.0 - r2)) * v_radius;
    float delta_z = (scene_z - frag_z) + sphere_half_thick * 0.35;
    float fade_dist = max(v_radius * 0.85, 0.15);
    return smoothstep(0.0, fade_dist, delta_z);
}

// Henyey-Greenstein phase function (normalized-ish for volumetric silver lining)
float hg_phase(float cos_theta, float g) {
    float g2 = g * g;
    float denom = max(1.0 + g2 - 2.0 * g * cos_theta, 0.04);
    return (1.0 - g2) / (4.0 * 3.14159265 * denom * sqrt(denom));
}

// Dual-lobe Henyey-Greenstein phase function: crisp forward silver-lining lobe (g_fwd)
// plus soft back-scatter fill lobe (g_back) for photographic clouds & exhaust steam.
float dual_lobe_hg(float cos_theta, float g_fwd, float g_back, float w_fwd) {
    return mix(hg_phase(cos_theta, g_back), hg_phase(cos_theta, g_fwd), w_fwd);
}

vec2 rotate2d(vec2 p, float a) {
    float c = cos(a);
    float s = sin(a);
    return vec2(p.x * c - p.y * s, p.x * s + p.y * c);
}

void main() {
    float seed = v_params.x;
    float age = clamp(v_params.y, 0.0, 1.0);
    float softness = clamp(v_params.z, 0.1, 2.0);
    float kind = v_params.w;

    float r2 = dot(v_uv, v_uv);
    if (r2 >= 1.0) {
        discard;
    }

    // Near-camera gentle fade so flying directly through smoke/cloud billboards never pops
    float near_fade = smoothstep(0.65, 3.2, v_cam_dist);
    if (near_fade < 0.005) {
        discard;
    }

    // Soft depth-fade against opaque scene geometry (bypassed when u_has_depth == 0)
    float depth_fade = compute_depth_fade(r2);
    if (depth_fade < 0.005) {
        discard;
    }

    // Deterministic per-puff noise offset & slow billowing swirl
    vec2 seed_ofs = vec2(
        fract(seed * 0.1373),
        fract(seed * 0.2917)
    );
    float spin = v_glow_color.a * 0.65;
    vec2 swirl_uv = rotate2d(v_uv, spin);

    // =========================================================================
    // KIND 3: Hot Rocket Sparks / Embers (HDR pinpoint fiery streaks for Bloom)
    // =========================================================================
    if (kind > 2.5) {
        vec2 spark_uv = rotate2d(v_uv, v_glow_color.a);
        vec2 stretched = vec2(spark_uv.x * 2.15, spark_uv.y * 0.72);
        float sr2 = dot(stretched, stretched);
        float core = exp(-sr2 * 18.0);
        float halo = exp(-r2 * 5.2) * 0.42;
        float flicker = 0.78 + 0.22 * sin(u_time_s.z + seed * 6.2831);
        float intensity = (core + halo) * flicker;
        // Keep sparks crisp while still softly blending at hard geometry contact
        float spark_depth = mix(1.0, depth_fade, 0.65);
        float alpha = clamp(intensity * v_color.a, 0.0, 1.0) * near_fade * spark_depth;
        if (alpha < 0.01) {
            discard;
        }
        vec3 col = v_color.rgb * (0.65 + 1.65 * core) + v_glow_color.rgb * (core * 1.35 + halo * 0.5);
        frag_color = vec4(col, alpha);
        return;
    }

    // =========================================================================
    // KIND 2: Prandtl-Glauert Mach 1 Condensation Vapor Cone (2 bilinear taps)
    // =========================================================================
    if (kind > 1.5) {
        vec2 flow_uv = swirl_uv * 0.42 + seed_ofs + vec2(age * 0.11, -age * 0.084);
        vec4 s0 = texture(u_noise_tex, flow_uv);
        vec4 s1 = texture(u_noise_tex, flow_uv * 2.1 - vec2(age * 0.17, 0.0));
        float wisp = s0.r;
        float fine = s1.a;
        float gauss = exp(-r2 * (2.25 + 0.45 / softness));
        float edge_tatter = smoothstep(0.24, 0.82, wisp * 0.72 + fine * 0.28 + gauss * 0.42 - r2 * 0.35);
        float density = gauss * edge_tatter;
        float alpha = clamp(density * v_color.a * 1.15, 0.0, 0.82) * near_fade * depth_fade;
        if (alpha < 0.01) {
            discard;
        }

        vec3 sun_dir = normalize(u_sun_dir + vec3(1e-6));
        vec3 view_dir = normalize(v_world_pos - u_camera_pos);
        float forward_scatter = clamp(dual_lobe_hg(dot(view_dir, sun_dir), 0.68, -0.22, 0.78) * 1.85, 0.0, 2.6);

        float nz = sqrt(max(0.0, 1.0 - r2));
        vec3 n_world = normalize(
            v_cam_right * (v_uv.x + (wisp - 0.5) * 0.55)
            + v_cam_up * (v_uv.y + (fine - 0.5) * 0.55)
            + v_cam_fwd * nz
        );
        float ndotl = dot(n_world, sun_dir) * 0.5 + 0.5;
        vec3 shadow_tint = vec3(0.70, 0.82, 0.96);
        vec3 lit_tint = vec3(1.06, 1.09, 1.14);
        vec3 col = v_color.rgb * mix(shadow_tint, lit_tint, smoothstep(0.15, 0.92, ndotl));
        col += vec3(0.32, 0.44, 0.56) * forward_scatter * (1.0 - density * 0.45);
        col += v_glow_color.rgb * (0.45 + 0.55 * gauss);
        frag_color = vec4(col, alpha);
        return;
    }

    // =========================================================================
    // KIND 1: Atmospheric Cumulus Cloud Wisp (2 domain-warped LUT lookups!)
    // =========================================================================
    if (kind > 0.5) {
        vec2 warp_uv = swirl_uv * 0.32 + seed_ofs + u_time_s.xy;
        vec4 w_s = texture(u_noise_tex, warp_uv);
        vec2 cloud_uv = warp_uv * 1.25 + (vec2(w_s.r, w_s.a) - 0.5) * 0.16;
        vec4 c_s = texture(u_noise_tex, cloud_uv);
        float n0 = c_s.r * 0.72 + c_s.a * 0.28;

        // Multi-lobe billowing cumulus envelope: broader horizontal base, puffy top domes
        vec2 lobe_a = (v_uv - vec2(-0.24, -0.06)) * vec2(1.08, 1.22);
        vec2 lobe_b = (v_uv - vec2( 0.22,  0.04)) * vec2(1.12, 1.24);
        vec2 lobe_c = (v_uv - vec2( 0.00,  0.16)) * vec2(1.18, 1.14);
        float envelope = max(
            exp(-dot(lobe_a, lobe_a) * 2.35),
            max(exp(-dot(lobe_b, lobe_b) * 2.45), exp(-dot(lobe_c, lobe_c) * 2.20))
        );
        float radial = exp(-r2 * (2.10 / max(softness, 0.35)));
        float base_shape = mix(radial, envelope, 0.62);

        float wisp_mask = smoothstep(0.24, 0.78, base_shape * 0.84 + n0 * 0.58 - r2 * 0.34);
        float density = base_shape * wisp_mask;
        float border_fade = 1.0 - smoothstep(0.42, 0.96, r2);
        float alpha = clamp(density * border_fade * v_color.a * 1.15, 0.0, 0.88) * near_fade * depth_fade;
        if (alpha < 0.01) {
            discard;
        }

        // Pre-baked analytical FBM gradient (G = dFbm/dx, B = dFbm/dy unpacked from [0..1] -> [-1..1])
        vec2 grad = (c_s.gb * 2.0 - 1.0) * 1.45;
        vec3 sun_dir = normalize(u_sun_dir + vec3(1e-6));
        vec3 view_dir = normalize(v_world_pos - u_camera_pos);
        float forward_scatter = clamp(dual_lobe_hg(dot(view_dir, sun_dir), 0.72, -0.24, 0.76) * 2.0, 0.0, 2.8);

        float nz = sqrt(max(0.0, 1.0 - r2));
        vec3 n_world = normalize(
            v_cam_right * (v_uv.x * 0.75 + grad.x)
            + v_cam_up * (v_uv.y * 0.85 + grad.y + 0.18)
            + v_cam_fwd * (nz * 0.90)
        );
        float ndotl = dot(n_world, sun_dir);
        float sun_wrap = smoothstep(-0.35, 0.85, ndotl);
        float top_grad = smoothstep(-0.70, 0.65, v_uv.y + (n0 - 0.5) * 0.38);

        float powder = 1.0 - exp(-density * 3.0);
        float rim_silver = (1.0 - density * 0.55) * (0.22 + 0.78 * forward_scatter);

        vec3 belly_col = vec3(0.46, 0.54, 0.68);
        vec3 sunlit_col = vec3(1.08, 1.04, 0.98);
        float lit_factor = clamp(sun_wrap * 0.68 + top_grad * 0.38, 0.0, 1.0);
        vec3 col = v_color.rgb * mix(belly_col, sunlit_col, lit_factor);
        col *= mix(0.86, 1.08, powder);
        col += vec3(0.36, 0.34, 0.30) * rim_silver * smoothstep(0.08, 0.85, lit_factor);
        col += v_glow_color.rgb * (0.35 + 0.65 * top_grad);

        frag_color = vec4(col, alpha);
        return;
    }

    // =========================================================================
    // KIND 0: Launchpad Steam & Billowing Exhaust Smoke (2 domain-warped LUT lookups!)
    // =========================================================================
    vec2 flow = vec2(
        sin(seed * 1.7 + u_time_s.w) * 0.06,
        -age * (0.092 + 0.042 * fract(seed * 0.19))
    );
    vec2 p_uv = swirl_uv * (0.34 + 0.075 * age) + seed_ofs + flow;
    vec4 w_s = texture(u_noise_tex, p_uv);
    vec2 turb_uv = p_uv * 1.18 + (vec2(w_s.r, w_s.a) - 0.5) * 0.18;
    vec4 n_s = texture(u_noise_tex, turb_uv);
    float fbm = n_s.r * 0.74 + n_s.a * 0.26;

    // Smooth radial Gaussian envelope carved by pre-baked FBM -> zero hard sphere edges!
    float gauss = exp(-r2 * (2.40 / clamp(softness, 0.45, 1.85)));
    float tatter = smoothstep(0.20 + age * 0.14, 0.84, fbm * 0.72 + gauss * 0.56 - r2 * 0.32);
    float border_fade = 1.0 - smoothstep(0.64, 1.0, r2);
    float density = gauss * tatter * border_fade;

    float life_in = smoothstep(0.0, 0.035, age);
    float life_out = 1.0 - smoothstep(0.62, 1.0, age);
    float alpha = clamp(density * life_in * life_out * v_color.a * 1.45, 0.0, 0.96) * near_fade * depth_fade;
    if (alpha < 0.01) {
        discard;
    }

    // Early-out passed: compute volumetric backlit Sun + Engine dual-lobe phase scattering!
    vec2 fbm_grad = (n_s.gb * 2.0 - 1.0) * 1.65;
    vec3 sun_dir = normalize(u_sun_dir + vec3(1e-6));
    vec3 view_dir = normalize(v_world_pos - u_camera_pos);
    // Dual-lobe Henyey-Greenstein: sharp forward silver lining when backlit by Sun + soft ambient back-scatter
    float sun_phase = clamp(dual_lobe_hg(dot(view_dir, sun_dir), 0.74, -0.25, 0.80) * 2.15, 0.0, 3.0);

    float nz = sqrt(max(0.0, 1.0 - r2));
    vec3 n_world = normalize(
        v_cam_right * (v_uv.x * 0.82 + fbm_grad.x)
        + v_cam_up * (v_uv.y * 0.82 + fbm_grad.y)
        + v_cam_fwd * nz
    );

    float ndotl = dot(n_world, sun_dir);
    float sun_wrap = smoothstep(-0.35, 0.88, ndotl);
    float vert_amb = smoothstep(-0.80, 0.75, v_uv.y + (fbm - 0.5) * 0.35);

    // Beer-Lambert-inspired thin-edge transmission boosts backlit silver lining at wispy cloud edges
    float edge_trans = (1.0 - density * 0.62) * (0.45 + 0.55 * fbm);
    vec3 shadow_col = vec3(0.42, 0.47, 0.56);
    vec3 lit_col = vec3(1.06, 1.02, 0.96);
    vec3 smoke_col = v_color.rgb * mix(shadow_col, lit_col, clamp(sun_wrap * 0.72 + vert_amb * 0.34, 0.0, 1.0));

    // Sunlit backlit silver lining (warm solar rim through thin billowing edges)
    smoke_col += vec3(0.36, 0.33, 0.28) * edge_trans * sun_phase * (0.28 + 0.72 * sun_wrap);

    // Warm incandescent under-lighting & internal scatter from active rocket engine nozzle
    float eng_power = max(u_engine_light_color.r, max(u_engine_light_color.g, u_engine_light_color.b));
    if (eng_power > 0.005) {
        vec3 to_eng = u_engine_light_pos - v_world_pos;
        float dist2 = dot(to_eng, to_eng);
        // Wide volumetric scatter radius across the launchpad steam cloud (~28m half-power)
        float atten = 1.0 / (1.0 + dist2 / 780.0);
        if (atten > 0.004) {
            vec3 eng_dir = to_eng * inversesqrt(max(dist2, 1e-4));
            // Dual-lobe HG phase for engine glow seen through smoke + wrapped under-lighting normal
            float eng_phase = clamp(dual_lobe_hg(dot(view_dir, -eng_dir), 0.62, -0.18, 0.72) * 1.9, 0.15, 2.8);
            float eng_wrap = clamp(dot(n_world, eng_dir) * 0.65 + 0.35, 0.0, 1.0);
            float under_scatter = (0.45 + 0.55 * edge_trans) * (0.50 * eng_wrap + 0.50 * eng_phase);
            // Warm incandescent engine radiance illuminating the smoke cloud from below
            smoke_col += v_color.rgb * u_engine_light_color * atten * under_scatter * 1.35;
        }
    }

    float core_weight = exp(-r2 * 1.85);
    float lower_bias = 1.0 - smoothstep(-0.75, 0.65, v_uv.y + (fbm - 0.5) * 0.40);
    float young_fire = 1.0 - smoothstep(0.08, 0.52, age);
    float fire_mask = (0.35 + 0.65 * lower_bias) * (0.45 + 0.55 * core_weight) * (0.25 + 0.75 * young_fire);
    float turbulent_glow = 0.70 + 0.60 * fbm;
    smoke_col += v_glow_color.rgb * fire_mask * turbulent_glow;

    frag_color = vec4(smoke_col, alpha);
}
"#;

const NOISE_TEX_SIZE: usize = 256;

/// Deterministic tileable 2D lattice value noise on an integer period `period`.
#[inline]
fn tile_hash2(ix: i32, iy: i32, period: i32, seed: u32) -> f32 {
    let x = ix.rem_euclid(period) as u32;
    let y = iy.rem_euclid(period) as u32;
    let mut h = x
        .wrapping_mul(374_761_393)
        .wrapping_add(y.wrapping_mul(668_265_263))
        .wrapping_add(seed.wrapping_mul(1_442_695_041));
    h = (h ^ (h >> 13)).wrapping_mul(1_274_126_177);
    h ^= h >> 16;
    (h & 0x00FF_FFFF) as f32 / 16_777_215.0
}

#[inline]
fn tile_vnoise2(u: f32, v: f32, period: i32, seed: u32) -> f32 {
    let px = u * period as f32;
    let py = v * period as f32;
    let ix = px.floor() as i32;
    let iy = py.floor() as i32;
    let fx = px - ix as f32;
    let fy = py - iy as f32;
    let ux = fx * fx * (3.0 - 2.0 * fx);
    let uy = fy * fy * (3.0 - 2.0 * fy);

    let a = tile_hash2(ix, iy, period, seed);
    let b = tile_hash2(ix + 1, iy, period, seed);
    let c = tile_hash2(ix, iy + 1, period, seed);
    let d = tile_hash2(ix + 1, iy + 1, period, seed);
    let ab = a + (b - a) * ux;
    let cd = c + (d - c) * ux;
    ab + (cd - ab) * uy
}

/// Generate a 256x256 tileable RGBA8 procedural volumetric noise texture once at startup:
/// - `R`: 3-octave tileable FBM (base billow density)
/// - `G`: `dFbm/dx` normalized to `[0..255]` (`0.5` = zero slope)
/// - `B`: `dFbm/dy` normalized to `[0..255]` (`0.5` = zero slope)
/// - `A`: high-frequency fine turbulence detail (octaves 3..4)
fn build_tileable_noise_rgba8() -> Vec<u8> {
    let n = NOISE_TEX_SIZE;
    let mut fbm = vec![0.0_f32; n * n];
    let mut fine = vec![0.0_f32; n * n];

    let inv_n = 1.0 / n as f32;
    for y in 0..n {
        let v = (y as f32 + 0.5) * inv_n;
        for x in 0..n {
            let u = (x as f32 + 0.5) * inv_n;
            // 3-octave tileable FBM (periods 6, 12, 24)
            let o0 = tile_vnoise2(u, v, 6, 17);
            let o1 = tile_vnoise2(u, v, 12, 53);
            let o2 = tile_vnoise2(u, v, 24, 97);
            fbm[y * n + x] = (o0 * 0.54 + o1 * 0.30 + o2 * 0.16).clamp(0.0, 1.0);

            // Fine wispy detail (periods 16, 32, 64)
            let f0 = tile_vnoise2(u, v, 16, 191);
            let f1 = tile_vnoise2(u, v, 32, 277);
            let f2 = tile_vnoise2(u, v, 64, 389);
            fine[y * n + x] = (f0 * 0.52 + f1 * 0.32 + f2 * 0.16).clamp(0.0, 1.0);
        }
    }

    let mut rgba = vec![0_u8; n * n * 4];
    for y in 0..n {
        let ym = (y + n - 1) % n;
        let yp = (y + 1) % n;
        for x in 0..n {
            let xm = (x + n - 1) % n;
            let xp = (x + 1) % n;
            let idx = y * n + x;
            let gx = (fbm[y * n + xp] - fbm[y * n + xm]) * 6.5;
            let gy = (fbm[yp * n + x] - fbm[ym * n + x]) * 6.5;
            let base = idx * 4;
            rgba[base] = (fbm[idx].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
            rgba[base + 1] = ((gx * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
            rgba[base + 2] = ((gy * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
            rgba[base + 3] = (fine[idx].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
        }
    }
    rgba
}

struct ParticleUniforms {
    noise_tex: Option<glow::UniformLocation>,
    depth_tex: Option<glow::UniformLocation>,
    has_depth: Option<glow::UniformLocation>,
    near_far: Option<glow::UniformLocation>,
    viewport_size: Option<glow::UniformLocation>,
    view_proj: Option<glow::UniformLocation>,
    camera_pos: Option<glow::UniformLocation>,
    sun_dir: Option<glow::UniformLocation>,
    engine_light_pos: Option<glow::UniformLocation>,
    engine_light_color: Option<glow::UniformLocation>,
    time_s: Option<glow::UniformLocation>,
}

/// GPU instanced soft-particle billboard renderer.
pub struct ParticleGfx {
    program: glow::Program,
    uniforms: ParticleUniforms,
    noise_tex: glow::Texture,
    vao: glow::VertexArray,
    quad_vbo: glow::Buffer,
    instance_vbo: glow::Buffer,
    instance_vbo_cap: Cell<usize>,
    /// Reusable scratch buffer for back-to-front depth sorting (zero heap churn after warmup).
    sort_scratch: RefCell<Vec<(f32, SoftParticle)>>,
    upload_scratch: RefCell<Vec<SoftParticle>>,
}

impl ParticleGfx {
    /// Compile the volumetric soft-particle shaders, bake the 256×256 tileable noise LUT,
    /// and create the instanced VAO/VBOs.
    pub fn new(gl: &glow::Context) -> Result<Self, String> {
        unsafe {
            let program = compile_particle_program(gl, PARTICLE_VERT_SRC, PARTICLE_FRAG_SRC)?;
            let uniforms = ParticleUniforms {
                noise_tex: gl.get_uniform_location(program, "u_noise_tex"),
                depth_tex: gl.get_uniform_location(program, "u_depth_tex"),
                has_depth: gl.get_uniform_location(program, "u_has_depth"),
                near_far: gl.get_uniform_location(program, "u_near_far"),
                viewport_size: gl.get_uniform_location(program, "u_viewport_size"),
                view_proj: gl.get_uniform_location(program, "u_view_proj"),
                camera_pos: gl.get_uniform_location(program, "u_camera_pos"),
                sun_dir: gl.get_uniform_location(program, "u_sun_dir"),
                engine_light_pos: gl.get_uniform_location(program, "u_engine_light_pos"),
                engine_light_color: gl.get_uniform_location(program, "u_engine_light_color"),
                time_s: gl.get_uniform_location(program, "u_time_s"),
            };

            // Pre-bake 256x256 tileable RGBA8 noise texture (R=fbm3, G=dFbm/dx, B=dFbm/dy, A=fine)
            let noise_pixels = build_tileable_noise_rgba8();
            let noise_tex = gl.create_texture().map_err(|e| e.to_string())?;
            gl.bind_texture(glow::TEXTURE_2D, Some(noise_tex));
            gl.tex_image_2d(
                glow::TEXTURE_2D,
                0,
                glow::RGBA8 as i32,
                NOISE_TEX_SIZE as i32,
                NOISE_TEX_SIZE as i32,
                0,
                glow::RGBA,
                glow::UNSIGNED_BYTE,
                glow::PixelUnpackData::Slice(Some(&noise_pixels)),
            );
            gl.tex_parameter_i32(
                glow::TEXTURE_2D,
                glow::TEXTURE_MIN_FILTER,
                glow::LINEAR_MIPMAP_LINEAR as i32,
            );
            gl.tex_parameter_i32(
                glow::TEXTURE_2D,
                glow::TEXTURE_MAG_FILTER,
                glow::LINEAR as i32,
            );
            gl.tex_parameter_i32(
                glow::TEXTURE_2D,
                glow::TEXTURE_WRAP_S,
                glow::REPEAT as i32,
            );
            gl.tex_parameter_i32(
                glow::TEXTURE_2D,
                glow::TEXTURE_WRAP_T,
                glow::REPEAT as i32,
            );
            gl.generate_mipmap(glow::TEXTURE_2D);
            gl.bind_texture(glow::TEXTURE_2D, None);

            let vao = gl.create_vertex_array().map_err(|e| e.to_string())?;
            let quad_vbo = gl.create_buffer().map_err(|e| e.to_string())?;
            let instance_vbo = gl.create_buffer().map_err(|e| e.to_string())?;

            gl.bind_vertex_array(Some(vao));

            // Location 0: static 6-vertex unit quad [-1..+1]^2
            gl.bind_buffer(glow::ARRAY_BUFFER, Some(quad_vbo));
            gl.buffer_data_u8_slice(
                glow::ARRAY_BUFFER,
                bytemuck::cast_slice(&UNIT_QUAD_VERTS),
                glow::STATIC_DRAW,
            );
            gl.enable_vertex_attrib_array(0);
            gl.vertex_attrib_pointer_f32(
                0,
                2,
                glow::FLOAT,
                false,
                size_of::<[f32; 2]>() as i32,
                0,
            );
            gl.vertex_attrib_divisor(0, 0);

            // Locations 1..=5: per-instance SoftParticle fields (divisor = 1)
            gl.bind_buffer(glow::ARRAY_BUFFER, Some(instance_vbo));
            let stride = size_of::<SoftParticle>() as i32;

            // location 1: pos: [f32; 3] (offset 0)
            gl.enable_vertex_attrib_array(1);
            gl.vertex_attrib_pointer_f32(1, 3, glow::FLOAT, false, stride, 0);
            gl.vertex_attrib_divisor(1, 1);

            // location 2: radius: f32 (offset 12)
            gl.enable_vertex_attrib_array(2);
            gl.vertex_attrib_pointer_f32(2, 1, glow::FLOAT, false, stride, 12);
            gl.vertex_attrib_divisor(2, 1);

            // location 3: color: [f32; 4] (offset 16)
            gl.enable_vertex_attrib_array(3);
            gl.vertex_attrib_pointer_f32(3, 4, glow::FLOAT, false, stride, 16);
            gl.vertex_attrib_divisor(3, 1);

            // location 4: glow_color: [f32; 4] (offset 32)
            gl.enable_vertex_attrib_array(4);
            gl.vertex_attrib_pointer_f32(4, 4, glow::FLOAT, false, stride, 32);
            gl.vertex_attrib_divisor(4, 1);

            // location 5: params: [f32; 4] (offset 48)
            gl.enable_vertex_attrib_array(5);
            gl.vertex_attrib_pointer_f32(5, 4, glow::FLOAT, false, stride, 48);
            gl.vertex_attrib_divisor(5, 1);

            gl.bind_buffer(glow::ARRAY_BUFFER, None);
            gl.bind_vertex_array(None);

            Ok(Self {
                program,
                uniforms,
                noise_tex,
                vao,
                quad_vbo,
                instance_vbo,
                instance_vbo_cap: Cell::new(0),
                sort_scratch: RefCell::new(Vec::with_capacity(256)),
                upload_scratch: RefCell::new(Vec::with_capacity(256)),
            })
        }
    }

    /// Sort particles back-to-front relative to `camera_pos` and draw them in one instanced call
    /// (compatible API without scene depth-fade or engine nozzle lighting).
    #[allow(dead_code)]
    pub fn draw(
        &self,
        gl: &glow::Context,
        view_proj: Mat4,
        camera_pos: Vec3,
        sun_dir: Vec3,
        time_s: f64,
        particles: &[SoftParticle],
    ) {
        self.draw_with_env(
            gl,
            view_proj,
            camera_pos,
            sun_dir,
            time_s,
            particles,
            &ParticleRenderEnv::default(),
        );
    }

    /// Sort particles back-to-front relative to `camera_pos` and draw them with optional
    /// true scene depth-fade (`u_depth_tex`) and rocket engine under-lighting.
    #[allow(dead_code, clippy::too_many_arguments)]
    pub fn draw_with_depth(
        &self,
        gl: &glow::Context,
        view_proj: Mat4,
        camera_pos: Vec3,
        sun_dir: Vec3,
        time_s: f64,
        particles: &[SoftParticle],
        env: &ParticleRenderEnv,
    ) {
        self.draw_with_env(gl, view_proj, camera_pos, sun_dir, time_s, particles, env);
    }

    /// Full-featured particle draw accepting a [`ParticleRenderEnv`] for scene depth-fade
    /// and dynamic engine nozzle under-lighting.
    #[allow(clippy::too_many_arguments)]
    pub fn draw_with_env(
        &self,
        gl: &glow::Context,
        view_proj: Mat4,
        camera_pos: Vec3,
        sun_dir: Vec3,
        time_s: f64,
        particles: &[SoftParticle],
        env: &ParticleRenderEnv,
    ) {
        let count = self.upload_frame(gl, camera_pos, particles);
        self.draw_uploaded(gl, view_proj, camera_pos, sun_dir, time_s, count, env);
    }

    pub(crate) fn upload_frame(
        &self, gl: &glow::Context, camera_pos: Vec3, particles: &[SoftParticle],
    ) -> i32 {
        if particles.is_empty() {
            return 0;
        }

        // Back-to-front depth sort in reusable scratch buffers (zero per-frame heap allocation
        // after initial warmup). Skip non-finite or zero-radius/alpha particles defensively.
        let mut sort_buf = self.sort_scratch.borrow_mut();
        sort_buf.clear();
        for &p in particles {
            if !p.radius.is_finite()
                || p.radius <= 0.0
                || !p.color[3].is_finite()
                || p.color[3] <= 0.0
            {
                continue;
            }
            let pos = Vec3::from_array(p.pos);
            if !pos.is_finite() {
                continue;
            }
            let dist_sq = pos.distance_squared(camera_pos);
            sort_buf.push((dist_sq, p));
        }
        if sort_buf.is_empty() {
            return 0;
        }

        sort_buf.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));

        let mut upload_buf = self.upload_scratch.borrow_mut();
        upload_buf.clear();
        upload_buf.extend(sort_buf.iter().map(|(_, p)| *p));
        let count = upload_buf.len() as i32;
        let bytes: &[u8] = bytemuck::cast_slice(&upload_buf);

        unsafe {
            gl.bind_buffer(glow::ARRAY_BUFFER, Some(self.instance_vbo));
            let byte_len = bytes.len();
            // Buffer orphaning before upload so Mesa Iris never stalls waiting for previous frame
            let alloc_bytes = if byte_len <= self.instance_vbo_cap.get() {
                self.instance_vbo_cap.get()
            } else {
                let next = byte_len.next_power_of_two().max(byte_len);
                self.instance_vbo_cap.set(next);
                next
            };
            gl.buffer_data_size(glow::ARRAY_BUFFER, alloc_bytes as i32, glow::STREAM_DRAW);
            gl.buffer_sub_data_u8_slice(glow::ARRAY_BUFFER, 0, bytes);

            gl.bind_buffer(glow::ARRAY_BUFFER, None);
        }
        count
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn draw_uploaded(
        &self, gl: &glow::Context, view_proj: Mat4, camera_pos: Vec3, sun_dir: Vec3,
        time_s: f64, count: i32, env: &ParticleRenderEnv,
    ) {
        if count <= 0 { return; }
        let sun = sun_dir
            .try_normalize()
            .unwrap_or_else(|| Vec3::new(0.75, 0.35, 0.56).normalize());
        let vp = view_proj.to_cols_array();

        let has_depth = env.depth_tex.is_some()
            && env.viewport.0.is_finite()
            && env.viewport.1.is_finite()
            && env.viewport.0 >= 1.0
            && env.viewport.1 >= 1.0;
        let near_p = if env.near_far.0.is_finite() {
            env.near_far.0.max(0.05)
        } else {
            0.2
        };
        let far_p = if env.near_far.1.is_finite() {
            env.near_far.1.max(near_p + 1.0)
        } else {
            2500.0
        };
        let vp_w = env.viewport.0.max(1.0);
        let vp_h = env.viewport.1.max(1.0);
        let eng_pos = if env.engine_light_pos.is_finite() {
            env.engine_light_pos
        } else {
            Vec3::ZERO
        };
        let eng_col = if env.engine_light_color.is_finite() {
            env.engine_light_color.max(Vec3::ZERO)
        } else {
            Vec3::ZERO
        };

        unsafe {
            gl.enable(glow::DEPTH_TEST);
            gl.depth_func(glow::LESS);
            gl.depth_mask(false);
            gl.disable(glow::CULL_FACE);
            gl.enable(glow::BLEND);
            gl.blend_func(glow::SRC_ALPHA, glow::ONE_MINUS_SRC_ALPHA);

            gl.use_program(Some(self.program));
            gl.active_texture(glow::TEXTURE2);
            gl.bind_texture(glow::TEXTURE_2D, Some(self.noise_tex));
            if let Some(loc) = &self.uniforms.noise_tex {
                gl.uniform_1_i32(Some(loc), 2);
            }
            if has_depth {
                gl.active_texture(glow::TEXTURE3);
                gl.bind_texture(glow::TEXTURE_2D, env.depth_tex);
            }
            if let Some(loc) = &self.uniforms.depth_tex {
                gl.uniform_1_i32(Some(loc), 3);
            }
            if let Some(loc) = &self.uniforms.has_depth {
                gl.uniform_1_i32(Some(loc), if has_depth { 1 } else { 0 });
            }
            if let Some(loc) = &self.uniforms.near_far {
                gl.uniform_2_f32(Some(loc), near_p, far_p);
            }
            if let Some(loc) = &self.uniforms.viewport_size {
                gl.uniform_2_f32(Some(loc), vp_w, vp_h);
            }
            if let Some(loc) = &self.uniforms.view_proj {
                gl.uniform_matrix_4_f32_slice(Some(loc), false, &vp);
            }
            if let Some(loc) = &self.uniforms.camera_pos {
                gl.uniform_3_f32(Some(loc), camera_pos.x, camera_pos.y, camera_pos.z);
            }
            if let Some(loc) = &self.uniforms.sun_dir {
                gl.uniform_3_f32(Some(loc), sun.x, sun.y, sun.z);
            }
            if let Some(loc) = &self.uniforms.engine_light_pos {
                gl.uniform_3_f32(Some(loc), eng_pos.x, eng_pos.y, eng_pos.z);
            }
            if let Some(loc) = &self.uniforms.engine_light_color {
                gl.uniform_3_f32(Some(loc), eng_col.x, eng_col.y, eng_col.z);
            }
            if let Some(loc) = &self.uniforms.time_s {
                // Both cloud samples repeat over four UV units (1x and 1.25x).
                let uv = |v: f64| (time_s * v).rem_euclid(4.0) as f32;
                gl.uniform_4_f32(Some(loc), uv(0.0028_f64), uv(0.0015),
                    crate::renderer::phase(time_s, 34.), crate::renderer::phase(time_s, 0.45));
            }

            gl.bind_vertex_array(Some(self.vao));
            gl.draw_arrays_instanced(glow::TRIANGLES, 0, 6, count);

            if has_depth {
                gl.active_texture(glow::TEXTURE3);
                gl.bind_texture(glow::TEXTURE_2D, None);
            }
            gl.active_texture(glow::TEXTURE2);
            gl.bind_texture(glow::TEXTURE_2D, None);
            gl.active_texture(glow::TEXTURE0);
            gl.bind_buffer(glow::ARRAY_BUFFER, None);
            gl.bind_vertex_array(None);
            gl.use_program(None);
            gl.depth_mask(true);
        }
    }

    /// Release GPU resources owned by `ParticleGfx`.
    pub fn destroy(&self, gl: &glow::Context) {
        unsafe {
            gl.delete_texture(self.noise_tex);
            gl.delete_program(self.program);
            gl.delete_vertex_array(self.vao);
            gl.delete_buffer(self.quad_vbo);
            gl.delete_buffer(self.instance_vbo);
        }
    }
}

unsafe fn compile_particle_program(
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
        return Err(format!("Particle vertex shader compile error: {log}"));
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
        return Err(format!("Particle fragment shader compile error: {log}"));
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
        return Err(format!("Particle shader program link error: {log}"));
    }
    Ok(program)
}

// ============================================================================
// Deterministic Procedural Particle Generators (Zero Per-Frame State Needed)
// ============================================================================

/// Fast deterministic hash `[0.0, 1.0]` for repeatable volumetric plumes without RNG state.
#[inline]
fn hash_f32(seed: u32) -> f32 {
    let mut x = seed.wrapping_mul(0x9E37_79B9);
    x ^= x >> 16;
    x = x.wrapping_mul(0x7FEB_352D);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846C_A68B);
    x ^= x >> 16;
    (x & 0x00FF_FFFF) as f32 / 16_777_215.0
}

/// Build an orthonormal tangent frame from arbitrary `up`, `east`, `north` hints.
#[inline]
fn orthonormal_basis(up: Vec3, east_hint: Vec3, north_hint: Vec3) -> (Vec3, Vec3, Vec3) {
    let u = up.try_normalize().unwrap_or(Vec3::Y);
    let e_proj = east_hint - u * east_hint.dot(u);
    let e = e_proj.try_normalize().unwrap_or_else(|| {
        let alt = if u.y.abs() < 0.9 { Vec3::Y } else { Vec3::X };
        alt.cross(u).normalize_or(Vec3::X)
    });
    let n_proj = north_hint - u * north_hint.dot(u) - e * north_hint.dot(e);
    let n = n_proj.try_normalize().unwrap_or_else(|| u.cross(e).normalize_or(Vec3::Z));
    (u, e, n)
}

/// Generate dramatic launchpad flame-trench exhaust steam billows (~108 smoke/steam particles)
/// plus 30 fiery HDR trench sparks erupting down both concrete trench exits (`±east`) and
/// secondary cross-pad spill (`±north`).
///
/// Emits nothing when engines are off (`thrust_n <= 1000.0`) or the rocket has climbed far above
/// the pad (`pad_dist_m >= 180.0`).
#[allow(clippy::too_many_arguments)]
pub fn generate_launchpad_smoke_particles(
    pad_pos_local: Vec3,
    pad_up_local: Vec3,
    pad_east_local: Vec3,
    pad_north_local: Vec3,
    thrust_n: f32,
    pad_dist_m: f32,
    time_s: f32,
    out: &mut Vec<SoftParticle>,
) {
    if !thrust_n.is_finite()
        || !pad_dist_m.is_finite()
        || thrust_n <= 1_000.0
        || !(0.0..180.0).contains(&pad_dist_m)
    {
        return;
    }

    let (up, east, north) = orthonormal_basis(pad_up_local, pad_east_local, pad_north_local);
    let thrust_norm = ((thrust_n / 1_600_000.0).sqrt()).clamp(0.25, 1.55);
    let proximity = (1.0 - (pad_dist_m / 180.0)).clamp(0.0, 1.0);
    let prox_smooth = proximity * proximity * (3.0 - 2.0 * proximity);
    if prox_smooth <= 0.01 {
        return;
    }

    let scale_env = (0.55 + 0.52 * thrust_norm) * (0.40 + 0.60 * prox_smooth);
    let t = if time_s.is_finite() { time_s } else { 0.0 };

    // -------------------------------------------------------------------------
    // 1. Impingement fireball steam core right inside the concrete flame trench (10 dense puffs)
    // -------------------------------------------------------------------------
    const CORE_PUFFS: usize = 10;
    for i in 0..CORE_PUFFS {
        let s = (i as u32) * 41 + 7;
        let r0 = hash_f32(s);
        let r1 = hash_f32(s + 1);
        let r2 = hash_f32(s + 2);
        let r3 = hash_f32(s + 3);

        let age = (t * (0.95 + 0.35 * r0) + (i as f32) / (CORE_PUFFS as f32)).fract();
        let angle = r1 * TAU + t * 0.55;
        let radial = (0.6 + age * (3.2 + 2.0 * r2)) * scale_env;
        let offset = east * (angle.cos() * radial * 1.35)
            + north * (angle.sin() * radial * 0.85)
            + up * (-0.30 + age * 2.4 * scale_env);

        let radius = (2.1 + age * 3.0 + r3 * 1.1) * scale_env;
        let fire_strength = (1.0 - age * 0.65) * prox_smooth * (0.85 + 0.35 * thrust_norm);

        out.push(SoftParticle {
            pos: (pad_pos_local + offset).to_array(),
            radius,
            color: [1.05, 0.94, 0.82, (0.72 * prox_smooth).clamp(0.05, 0.85)],
            glow_color: [
                2.85 * fire_strength,
                1.35 * fire_strength,
                0.32 * fire_strength,
                t * (0.9 + 0.6 * r2) * if i % 2 == 0 { 1.0 } else { -1.0 } + r3 * TAU,
            ],
            params: [10.0 + (s % 970) as f32, age * 0.32, 0.95 + 0.35 * r1, PARTICLE_KIND_SMOKE],
        });
    }

    // -------------------------------------------------------------------------
    // 2. Primary Flame-Trench Steam Billows rolling ±50 m along ±east (72 layered puffs)
    // -------------------------------------------------------------------------
    const TRENCH_PUFFS: usize = 72;
    for i in 0..TRENCH_PUFFS {
        let s = (i as u32) * 53 + 113;
        let r0 = hash_f32(s);
        let r1 = hash_f32(s + 1);
        let r2 = hash_f32(s + 2);
        let r3 = hash_f32(s + 3);
        let r4 = hash_f32(s + 4);

        let speed = 0.28 + 0.20 * r0;
        let age = (t * speed + (i as f32) / (TRENCH_PUFFS as f32) + r1 * 0.13).fract();
        let side = if i % 2 == 0 { 1.0_f32 } else { -1.0_f32 };

        // High-speed blast along concrete trench floor, curling dramatically upward as it expands
        let dist_e = (2.8 + age.powf(0.84) * (42.0 + 16.0 * r2)) * scale_env;
        let curl_up = -0.35 + (age * age * (18.0 + 10.5 * r1) + age * 2.8) * scale_env;
        let spread_n = (r3 - 0.5) * (3.2 + age * 22.0) * scale_env
            + (t * 1.45 + i as f32 * 0.7).sin() * (0.45 + age * 1.8);

        let world_pos = pad_pos_local + east * (side * dist_e) + up * curl_up + north * spread_n;

        // Swells from tight turbulent jet (2.2 m) into huge volumetric billows (11-15 m)
        let swell = 0.42 + age.powf(0.78) * 1.95;
        let radius = (2.6 + r4 * 2.8) * swell * scale_env;

        // Blazing warm orange fire-scatter near nozzle/trench -> sunlit dense cream-white billows
        let hot = (1.0 - (age / 0.36)).clamp(0.0, 1.0);
        let hot_sq = hot * hot * prox_smooth * (0.85 + 0.30 * thrust_norm);
        let shade = 0.94 - age * 0.08 + r0 * 0.06;
        let alpha = (0.78 - age * 0.24) * prox_smooth;

        let spin = t * (0.35 + 0.45 * r1) * side + r4 * TAU;
        out.push(SoftParticle {
            pos: world_pos.to_array(),
            radius,
            color: [
                (shade + hot * 0.08).min(1.12),
                (shade * 0.98 + hot * 0.02).min(1.06),
                (shade * 0.96 - hot * 0.18).clamp(0.45, 1.02),
                alpha.clamp(0.04, 0.88),
            ],
            glow_color: [
                2.50 * hot_sq,
                1.08 * hot_sq,
                0.24 * hot_sq,
                spin,
            ],
            params: [
                50.0 + ((s.wrapping_mul(3)) % 920) as f32,
                age,
                0.85 + 0.65 * age + 0.25 * r2,
                PARTICLE_KIND_SMOKE,
            ],
        });
    }

    // -------------------------------------------------------------------------
    // 3. Secondary Cross-Pad Steam Spill & Launch Table Vortex along ±north (26 puffs)
    // -------------------------------------------------------------------------
    const CROSS_PUFFS: usize = 26;
    for i in 0..CROSS_PUFFS {
        let s = (i as u32) * 67 + 409;
        let r0 = hash_f32(s);
        let r1 = hash_f32(s + 1);
        let r2 = hash_f32(s + 2);
        let r3 = hash_f32(s + 3);

        let speed = 0.32 + 0.18 * r0;
        let age = (t * speed + (i as f32) / (CROSS_PUFFS as f32) + r1 * 0.19).fract();
        let side_n = if i % 2 == 0 { 1.0_f32 } else { -1.0_f32 };

        let dist_n = (3.0 + age.powf(0.86) * (24.0 + 10.0 * r2)) * scale_env;
        let rise = 0.15 + (age * age * (13.0 + 6.5 * r1) + age * 2.1) * scale_env;
        let spread_e = (r3 - 0.5) * (5.5 + age * 14.0) * scale_env;

        let world_pos = pad_pos_local + north * (side_n * dist_n) + up * rise + east * spread_e;
        let radius = (2.1 + r2 * 2.2) * (0.45 + age * 1.65) * scale_env;

        let hot = (1.0 - (age / 0.30)).clamp(0.0, 1.0) * prox_smooth;
        let shade = 0.93 - age * 0.07 + r0 * 0.05;
        let spin = t * (0.40 + 0.50 * r3) * -side_n + r1 * TAU;

        out.push(SoftParticle {
            pos: world_pos.to_array(),
            radius,
            color: [
                shade,
                shade * 0.99,
                (shade * 0.98 - hot * 0.12).clamp(0.55, 1.0),
                ((0.68 - age * 0.22) * prox_smooth).clamp(0.04, 0.80),
            ],
            glow_color: [1.95 * hot * hot, 0.85 * hot * hot, 0.18 * hot * hot, spin],
            params: [
                120.0 + ((s.wrapping_mul(5)) % 860) as f32,
                age,
                0.90 + 0.55 * age,
                PARTICLE_KIND_SMOKE,
            ],
        });
    }

    // -------------------------------------------------------------------------
    // 4. Fiery HDR Flame-Trench Sparks & Embers (30 bright Bloom-triggering embers)
    // -------------------------------------------------------------------------
    const SPARK_COUNT: usize = 30;
    for i in 0..SPARK_COUNT {
        let s = (i as u32) * 89 + 701;
        let r0 = hash_f32(s);
        let r1 = hash_f32(s + 1);
        let r2 = hash_f32(s + 2);
        let r3 = hash_f32(s + 3);

        let speed = 1.15 + 0.85 * r0;
        let age = (t * speed + (i as f32) / (SPARK_COUNT as f32) + r1 * 0.23).fract();
        let side = if i % 2 == 0 { 1.0_f32 } else { -1.0_f32 };

        // Ballistic spark arc blasting out of flame trench exits
        let dist_e = (2.0 + age * (24.0 + 18.0 * r2)) * scale_env;
        let v_up = (6.5 + 8.0 * r1) * scale_env;
        let arc_up = (0.4 + v_up * age - 4.9 * age * age * scale_env).max(-0.4);
        let spread_n = (r3 - 0.5) * (2.6 + age * 14.0) * scale_env;

        let world_pos = pad_pos_local + east * (side * dist_e) + up * arc_up + north * spread_n;
        let life = (1.0 - age).clamp(0.0, 1.0);
        let radius = (0.18 + 0.24 * r2) * (0.45 + 0.55 * life) * (0.75 + 0.30 * thrust_norm);

        // HDR > 3.0 RGB so Bloom turns them into blazing golden streaks
        let hdr = (3.4 + 2.2 * r0) * life * prox_smooth;
        let streak_angle = (0.28 + 0.65 * r1) * side + r3 * 0.4;

        out.push(SoftParticle {
            pos: world_pos.to_array(),
            radius,
            color: [hdr * 1.15, hdr * 0.68, hdr * 0.16, (0.95 * life * prox_smooth).clamp(0.0, 1.0)],
            glow_color: [hdr * 1.40, hdr * 0.82, hdr * 0.24, streak_angle],
            params: [
                200.0 + ((s.wrapping_mul(7)) % 780) as f32,
                age,
                0.35,
                PARTICLE_KIND_SPARK,
            ],
        });
    }
}

/// Generate a delicate swirling Prandtl-Glauert Mach 1 condensation vapor cone (18 wispy
/// translucent vapor particles encircling the interstage / nosecone).
///
/// Peaks sharply around `Mach 0.94..1.08` when `atmo_density > 0.08` kg/m^3 and cleanly
/// produces zero particles in vacuum or far outside the transonic regime.
#[allow(dead_code)]
pub fn generate_mach_vapor_particles(
    vessel_origin: Vec3,
    nose_dir: Vec3,
    mach: f32,
    atmo_density: f32,
    time_s: f32,
    out: &mut Vec<SoftParticle>,
) {
    if !mach.is_finite() || !atmo_density.is_finite() || atmo_density <= 0.08 {
        return;
    }

    // Smooth bell curve peaking across Mach 0.94..1.08 (wings fade out by 0.84 and 1.18)
    let mach_env = if !(0.84..=1.18).contains(&mach) {
        0.0
    } else if mach < 0.94 {
        let x = (mach - 0.84) / 0.10;
        x * x * (3.0 - 2.0 * x)
    } else if mach <= 1.08 {
        // Gentle peak centered near Mach 1.00
        let d = (mach - 1.00) / 0.08;
        1.0 - 0.12 * d * d
    } else {
        let x = (1.18 - mach) / 0.10;
        x * x * (3.0 - 2.0 * x)
    };

    let density_env = ((atmo_density - 0.08) / 0.42).clamp(0.0, 1.0);
    let strength = mach_env * density_env;
    if strength <= 0.015 {
        return;
    }

    let fwd = nose_dir.try_normalize().unwrap_or(Vec3::Y);
    let ref_axis = if fwd.y.abs() < 0.9 { Vec3::Y } else { Vec3::X };
    let side_a = ref_axis.cross(fwd).normalize_or(Vec3::X);
    let side_b = fwd.cross(side_a).normalize_or(Vec3::Z);
    let t = if time_s.is_finite() { time_s } else { 0.0 };

    // 18 wispy condensation billboards arranged in a swept transonic vapor collar around the rocket
    const VAPOR_PUFFS: usize = 18;
    for i in 0..VAPOR_PUFFS {
        let s = (i as u32) * 31 + 503;
        let r0 = hash_f32(s);
        let r1 = hash_f32(s + 1);
        let r2 = hash_f32(s + 2);

        // Dual ring: tighter front shock collar + slightly wider swept trailing mist
        let ring = if i < 12 { 0.0_f32 } else { 1.0_f32 };
        let ring_idx = if i < 12 { i as f32 / 12.0 } else { (i - 12) as f32 / 6.0 };
        let theta = ring_idx * TAU + t * (1.25 - 0.35 * ring) + r0 * 0.32;

        let axial = (1.8 - ring * 2.4) + (r1 - 0.5) * 0.75;
        let collar_r = (2.15 + ring * 1.45 + 0.45 * r2) * (0.85 + 0.30 * strength);
        let offset = fwd * axial + (side_a * theta.cos() + side_b * theta.sin()) * collar_r;

        let radius = (1.85 + ring * 0.95 + r2 * 0.65) * (0.70 + 0.40 * strength);
        let alpha = (0.34 - ring * 0.08) * strength;
        let spin = theta + t * (1.6 + 0.8 * r0);

        out.push(SoftParticle {
            pos: (vessel_origin + offset).to_array(),
            radius,
            color: [0.95, 0.99, 1.04, alpha.clamp(0.01, 0.52)],
            glow_color: [0.22 * strength, 0.30 * strength, 0.38 * strength, spin],
            params: [
                400.0 + ((s.wrapping_mul(3)) % 580) as f32,
                0.28 + ring * 0.35,
                0.90 + 0.35 * r1,
                PARTICLE_KIND_MACH_VAPOR,
            ],
        });
    }
}

/// Generate 80–110 soft volumetric cumulus cloud billows distributed across 20 organic cloud
/// banks at `4.5–8.5 km` altitude around the launch corridor (`1.8 km .. 32 km` range).
///
/// Smoothly fades out above `22 km` (zero clouds past `32 km` / in vacuum) and uses planet
/// curvature so the cloud deck hugs the spherical atmosphere shell around the launchpad.
#[allow(clippy::too_many_arguments)]
pub fn generate_ascent_cloud_particles(
    vessel_pos_w: DVec3,
    pad_pos_w: DVec3,
    pad_up_w: DVec3,
    world_to_local: DMat3,
    vessel_alt_m: f32,
    time_s: f64,
    out: &mut Vec<SoftParticle>,
) {
    if !vessel_alt_m.is_finite() || vessel_alt_m >= 32_000.0 {
        return;
    }

    // Smooth cubic fade-out from 22 km -> 32 km so orbital transition is completely seamless
    let fade = if vessel_alt_m <= 22_000.0 {
        1.0_f32
    } else {
        let u = (1.0 - (vessel_alt_m - 22_000.0) / 10_000.0).clamp(0.0, 1.0);
        u * u * (3.0 - 2.0 * u)
    };
    if fade <= 0.01 {
        return;
    }

    let pad_up = pad_up_w.try_normalize().unwrap_or(DVec3::X);
    let pad_east = DVec3::Y
        .cross(pad_up)
        .try_normalize()
        .unwrap_or(DVec3::NEG_Z);
    let pad_north = pad_up
        .cross(pad_east)
        .try_normalize()
        .unwrap_or(DVec3::Y);
    let body_r = pad_pos_w.length().max(1_000.0);
    let t = if time_s.is_finite() { time_s } else { 0.0 };

    // Advect the launch deck around the planet, including the billboard
    // tangent basis. Both bank and observer remain in f64 until subtraction.
    let wind = DMat3::from_rotation_y((7.0 * t / body_r).rem_euclid(std::f64::consts::TAU));
    let spin_phase = (t * 0.008).rem_euclid(std::f64::consts::TAU) as f32;
    // 20 organic cumulus cloud banks x (4..6) layered billows each = ~100 volumetric cloud wisps
    const NUM_BANKS: usize = 20;
    for bank in 0..NUM_BANKS {
        let bs = (bank as u32) * 71 + 907;
        let r0 = hash_f32(bs);
        let r1 = hash_f32(bs + 1);
        let r2 = hash_f32(bs + 2);
        let r3 = hash_f32(bs + 3);

        // Golden-angle spiral distribution from 1.8 km to 32 km around the launch corridor
        let frac = (bank as f32 + 0.5) / (NUM_BANKS as f32);
        let radial_km = 1.8 + frac.powf(1.15) * 30.2;
        let angle = (bank as f32) * 2.399_963_2 + r0 * 0.36;

        // Subtle realistic upper-level trade-wind drift (~7 m/s eastward)
        let east_m = (radial_km * 1000.0 * angle.cos() + 1_400.0) as f64;
        let north_m = (radial_km * 1000.0 * angle.sin()) as f64;
        let bank_alt_m = (4_500.0 + r1 * 4_000.0) as f64; // 4.5 km .. 8.5 km

        let horiz = pad_east * east_m + pad_north * north_m;
        let surface_dir = wind * (pad_pos_w + horiz).normalize_or(pad_up);
        let bank_pos_w = surface_dir * (body_r + bank_alt_m);
        let bank_local = (world_to_local * (bank_pos_w - vessel_pos_w)).as_vec3();
        if !bank_local.is_finite() {
            continue;
        }

        // Local tangent vectors at this cloud bank for organic horizontal puff clustering
        let bank_up_l = (world_to_local * surface_dir).as_vec3().normalize_or(Vec3::Y);
        let bank_east_l = (world_to_local * wind * pad_east).as_vec3();
        let bank_north_l = (world_to_local * wind * pad_north).as_vec3();
        let (bu, be, bn) = orthonormal_basis(bank_up_l, bank_east_l, bank_north_l);

        // Distance fade so distant horizon clouds stay ethereal and never pop at 32 km
        let dist_fade = (1.0 - ((radial_km - 22.0).max(0.0) / 14.0)).clamp(0.45, 1.0);
        let bank_scale = 0.80 + r2 * 0.85;
        let puffs_in_bank = 4 + (bank % 3); // 4, 5, 6 -> averages 5.0 -> exactly 100 billows

        for p in 0..puffs_in_bank {
            let ps = bs.wrapping_add((p as u32 + 1) * 19);
            let pr0 = hash_f32(ps);
            let pr1 = hash_f32(ps + 1);
            let pr2 = hash_f32(ps + 2);
            let pr3 = hash_f32(ps + 3);

            // Central crown puff + staggered flanking lobes for authentic cumulus structure
            let (ox, oy, oz, size_mul) = if p == 0 {
                (0.0_f32, 95.0 * bank_scale, 0.0_f32, 1.18_f32)
            } else {
                let lobe_ang = (p as f32 / (puffs_in_bank - 1) as f32) * TAU + r3 * TAU;
                let spread = (420.0 + pr0 * 520.0) * bank_scale;
                let vert = (-80.0 + pr1 * 210.0) * bank_scale;
                (lobe_ang.cos() * spread, vert, lobe_ang.sin() * spread, 0.72 + pr2 * 0.42)
            };

            let puff_pos = bank_local + be * ox + bu * oy + bn * oz;
            let radius = (520.0 + pr2 * 440.0) * bank_scale * size_mul;

            // Warm ivory-white cloud top vs subtle cool atmospheric blue tint in lower lobes
            let crown = ((oy + 120.0) / 280.0).clamp(0.0, 1.0);
            let alpha = (0.48 + 0.22 * crown) * fade * dist_fade;
            let spin = (pr3 - 0.5) * 0.35 + spin_phase * if p % 2 == 0 { 1.0 } else { -1.0 };

            out.push(SoftParticle {
                pos: puff_pos.to_array(),
                radius,
                color: [
                    0.94 + 0.05 * crown,
                    0.95 + 0.04 * crown,
                    0.99,
                    alpha.clamp(0.02, 0.78),
                ],
                glow_color: [0.06 * fade, 0.07 * fade, 0.09 * fade, spin],
                params: [
                    600.0 + ((ps.wrapping_mul(11)) % 390) as f32,
                    0.35 + 0.30 * pr0,
                    1.05 + 0.45 * pr1,
                    PARTICLE_KIND_CLOUD,
                ],
            });
        }
    }
}

/// Generate a dramatic multi-layer HDR fireball, expanding dark smoke cloud, and fiery sparks
/// for one active `ExplosionRecord` (age `0.0..=5.5 s` since detonation).
pub fn generate_explosion_particles(
    origin_local: Vec3,
    up_local: Vec3,
    base_radius_m: f32,
    age_s: f32,
    seed_id: u64,
    out: &mut Vec<SoftParticle>,
) {
    if !origin_local.is_finite() || !age_s.is_finite() || age_s < 0.0 || age_s > 5.5 {
        return;
    }
    let up = up_local.try_normalize().unwrap_or(Vec3::Y);
    let r_base = base_radius_m.clamp(1.2, 18.0);
    let age_norm = (age_s / 5.5).clamp(0.0, 1.0);
    let base_seed = ((seed_id as u32).wrapping_mul(2654435761)) ^ 0x517C_C1B7;

    // 1. Expanding blazing fireball + billowing soot/smoke plumes (24 volumetric puffs)
    const PUFFS: usize = 24;
    for i in 0..PUFFS {
        let s = base_seed.wrapping_add((i as u32) * 37);
        let r0 = hash_f32(s);
        let r1 = hash_f32(s + 1);
        let r2 = hash_f32(s + 2);
        let r3 = hash_f32(s + 3);

        let theta = r0 * TAU;
        let phi = (r1 * 2.0 - 1.0).acos();
        let dir = Vec3::new(phi.sin() * theta.cos(), phi.cos(), phi.sin() * theta.sin());

        // Rapid initial blast expansion slowing into buoyant rising mushroom plume
        let blast_r = r_base * (0.45 + 2.8 * (1.0 - (-age_s * 1.65).exp())) * (0.55 + 0.75 * r2);
        let rise = up * (age_s * age_s * 1.45 + age_s * 2.6 * r3);
        let pos = origin_local + dir * blast_r + rise;

        let radius = r_base * (0.65 + 1.55 * age_norm) * (0.65 + 0.65 * r2);
        // Blazing white-orange core in first 0.9s -> dark charred smoke thereafter
        let fire_t = (1.0 - (age_s / (1.05 + 0.65 * r3))).clamp(0.0, 1.0);
        let smoke_fade = (1.0 - smoothstep_f32_local(0.55, 1.0, age_norm)).clamp(0.0, 1.0);
        let alpha = ((0.55 + 0.35 * fire_t) * smoke_fade).clamp(0.01, 0.92);
        let soot = 0.16 + 0.22 * r0;
        let col = [
            soot + fire_t * 1.35,
            soot * 0.95 + fire_t * 0.68,
            soot * 0.92 + fire_t * 0.18,
            alpha,
        ];
        let glow_i = fire_t * fire_t * 3.8;
        let spin = (r3 - 0.5) * 4.0 + age_s * (if i % 2 == 0 { 0.8 } else { -0.8 });

        out.push(SoftParticle {
            pos: pos.to_array(),
            radius,
            color: col,
            glow_color: [1.0 * glow_i, 0.48 * glow_i, 0.12 * glow_i, spin],
            params: [
                200.0 + ((s.wrapping_mul(17)) % 400) as f32,
                (0.08 + age_norm * 0.88).clamp(0.05, 0.96),
                1.05 + 0.45 * r1,
                PARTICLE_KIND_SMOKE,
            ],
        });
    }

    // 2. Ballistic HDR glowing shrapnel sparks (20 pinpoint embers for Bloom!)
    if age_s < 2.2 {
        let spark_fade = (1.0 - age_s / 2.2).clamp(0.0, 1.0);
        for i in 0..20 {
            let s = base_seed.wrapping_add(1000 + (i as u32) * 53);
            let r0 = hash_f32(s);
            let r1 = hash_f32(s + 1);
            let r2 = hash_f32(s + 2);
            let theta = r0 * TAU;
            let elev = (r1 * 1.5 - 0.3).clamp(-0.6, 1.3);
            let speed = (10.0 + 26.0 * r2) * (r_base / 4.0).clamp(0.6, 2.4);
            let vel = Vec3::new(elev.cos() * theta.cos(), elev.sin(), elev.cos() * theta.sin()) * speed;
            let pos = origin_local + vel * age_s - up * (4.9 * age_s * age_s);
            let intensity = (2.4 + 2.2 * spark_fade) * spark_fade;
            out.push(SoftParticle {
                pos: pos.to_array(),
                radius: (0.28 + 0.35 * r1) * (0.5 + 0.5 * spark_fade),
                color: [1.0 * intensity, 0.62 * intensity, 0.18 * intensity, spark_fade.clamp(0.05, 1.0)],
                glow_color: [1.2 * intensity, 0.52 * intensity, 0.10 * intensity, theta],
                params: [
                    800.0 + (i as f32) * 7.3,
                    age_s / 2.2,
                    0.5,
                    PARTICLE_KIND_SPARK,
                ],
            });
        }
    }
}

#[inline]
fn smoothstep_f32_local(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_particles_valid(particles: &[SoftParticle]) {
        for (idx, p) in particles.iter().enumerate() {
            assert!(
                p.pos.iter().all(|v| v.is_finite()),
                "particle {idx} has non-finite pos: {:?}",
                p.pos
            );
            assert!(
                p.radius.is_finite() && p.radius > 0.0,
                "particle {idx} has invalid radius: {}",
                p.radius
            );
            assert!(
                p.color.iter().all(|v| v.is_finite() && *v >= 0.0),
                "particle {idx} has invalid color: {:?}",
                p.color
            );
            assert!(
                p.color[3] > 0.0 && p.color[3] <= 1.0,
                "particle {idx} alpha out of (0, 1]: {}",
                p.color[3]
            );
            assert!(
                p.glow_color.iter().all(|v| v.is_finite()),
                "particle {idx} has non-finite glow_color: {:?}",
                p.glow_color
            );
            assert!(
                p.params.iter().all(|v| v.is_finite()),
                "particle {idx} has non-finite params: {:?}",
                p.params
            );
        }
    }

    #[test]
    fn test_generate_launchpad_smoke_particles() {
        let mut active = Vec::new();
        generate_launchpad_smoke_particles(
            Vec3::new(0.0, -12.0, 0.0),
            Vec3::Y,
            Vec3::X,
            Vec3::Z,
            2_200_000.0,
            15.0,
            4.25,
            &mut active,
        );

        let smoke_count = active
            .iter()
            .filter(|p| (p.params[3] - PARTICLE_KIND_SMOKE).abs() < 0.1)
            .count();
        let spark_count = active
            .iter()
            .filter(|p| (p.params[3] - PARTICLE_KIND_SPARK).abs() < 0.1)
            .count();

        assert!(
            (90..=120).contains(&smoke_count),
            "expected 90..=120 launchpad smoke puffs, got {smoke_count}"
        );
        assert_eq!(spark_count, 30, "expected 30 HDR flame-trench sparks");
        assert_particles_valid(&active);

        // Verify HDR fire-scatter & HDR sparks exist during liftoff
        assert!(
            active.iter().any(|p| p.glow_color[0] > 1.0),
            "expected blazing HDR fire-lit smoke/sparks during ignition"
        );

        // Zero particles when engines are off or high above pad (vacuum / orbit)
        let mut idle = Vec::new();
        generate_launchpad_smoke_particles(
            Vec3::ZERO,
            Vec3::Y,
            Vec3::X,
            Vec3::Z,
            0.0,
            10.0,
            4.25,
            &mut idle,
        );
        generate_launchpad_smoke_particles(
            Vec3::ZERO,
            Vec3::Y,
            Vec3::X,
            Vec3::Z,
            2_200_000.0,
            500.0,
            4.25,
            &mut idle,
        );
        assert!(idle.is_empty(), "expected no launchpad smoke when idle or far above pad");
    }

    #[test]
    fn test_generate_mach_vapor_particles() {
        let mut mach1 = Vec::new();
        generate_mach_vapor_particles(
            Vec3::ZERO,
            Vec3::new(0.25, 0.96, 0.0).normalize(),
            1.01,
            0.45,
            18.5,
            &mut mach1,
        );
        assert_eq!(mach1.len(), 18, "expected 18 Mach 1 condensation vapor puffs");
        assert!(mach1
            .iter()
            .all(|p| (p.params[3] - PARTICLE_KIND_MACH_VAPOR).abs() < 0.1));
        assert_particles_valid(&mach1);

        // Zero particles in vacuum or subsonic/hypersonic regimes
        let mut none = Vec::new();
        generate_mach_vapor_particles(Vec3::ZERO, Vec3::Y, 1.0, 0.0, 18.5, &mut none);
        generate_mach_vapor_particles(Vec3::ZERO, Vec3::Y, 1.0, 0.05, 18.5, &mut none);
        generate_mach_vapor_particles(Vec3::ZERO, Vec3::Y, 0.40, 1.2, 18.5, &mut none);
        generate_mach_vapor_particles(Vec3::ZERO, Vec3::Y, 3.50, 0.4, 18.5, &mut none);
        assert!(none.is_empty(), "expected no Mach vapor in vacuum or outside transonic band");
    }

    #[test]
    fn cloud_tracking_on_pause_and_across_old_clock_resets() {
        let project = |t: f64| {
            let origin = DVec3::X * 600_000.;
            let mut deck = Vec::new();
            generate_ascent_cloud_particles(origin, origin, DVec3::X, DMat3::IDENTITY,
                                            0., t, &mut deck);
            // Follow one persistent cloud through a fixed 1360x840 camera.
            let p = Vec3::from_array(deck[0].pos);
            let f = 420. / (0.5 * 55_f32.to_radians()).tan();
            assert!(p.z < -100.);
            glam::Vec2::new(680., 420.) + glam::Vec2::new(p.y, p.x) * (f / -p.z)
        };
        for edge in [4096., 8192.] {
            let steps: Vec<_> = (-5..=6)
                .map(|k| project(edge - 0.1 + 0.2 * f64::from(k))).collect();
            let delta: Vec<_> = steps.windows(2).map(|p| p[1].distance(p[0])).collect();
            let mut neighbors = delta.clone();
            neighbors.remove(5);
            neighbors.sort_by(f32::total_cmp);
            assert!((delta[5] - (neighbors[4]+neighbors[5])*0.5).abs() <= 2.);
            assert_eq!(steps[5], project(edge-0.1), "seek or paused frame drifted");
        }
    }

    #[test]
    fn test_generate_ascent_cloud_particles() {
        let earth_r = 6_371_000.0_f64;
        let pad_pos_w = DVec3::new(earth_r, 0.0, 0.0);
        let pad_up_w = DVec3::X;
        let vessel_pos_w = DVec3::new(earth_r + 3_500.0, 0.0, 0.0);
        let world_to_local = DMat3::IDENTITY;

        let mut low_ascent = Vec::new();
        generate_ascent_cloud_particles(
            vessel_pos_w,
            pad_pos_w,
            pad_up_w,
            world_to_local,
            3_500.0,
            12.0,
            &mut low_ascent,
        );
        assert!(
            (80..=110).contains(&low_ascent.len()),
            "expected 80..=110 ascent cloud billows, got {}",
            low_ascent.len()
        );
        assert!(low_ascent
            .iter()
            .all(|p| (p.params[3] - PARTICLE_KIND_CLOUD).abs() < 0.1));
        assert_particles_valid(&low_ascent);

        // High altitude / vacuum produces zero ascent cloud billboards
        let mut vacuum = Vec::new();
        generate_ascent_cloud_particles(
            DVec3::new(earth_r + 120_000.0, 0.0, 0.0),
            pad_pos_w,
            pad_up_w,
            world_to_local,
            120_000.0,
            12.0,
            &mut vacuum,
        );
        assert!(vacuum.is_empty(), "expected zero ascent clouds in vacuum/orbit");
    }

    #[test]
    fn test_particle_render_env_default_safe() {
        let env = ParticleRenderEnv::default();
        assert!(env.depth_tex.is_none());
        assert!(env.near_far.0 > 0.0 && env.near_far.1 > env.near_far.0);
        assert!(env.viewport.0 >= 1.0 && env.viewport.1 >= 1.0);
        assert_eq!(env.engine_light_pos, Vec3::ZERO);
        assert_eq!(env.engine_light_color, Vec3::ZERO);
    }

    #[test]
    fn test_particle_shaders_contain_depth_fade_and_dual_lobe_scatter() {
        assert!(PARTICLE_VERT_SRC.contains("out float v_radius;"));
        assert!(PARTICLE_FRAG_SRC.contains("uniform sampler2D u_depth_tex;"));
        assert!(PARTICLE_FRAG_SRC.contains("uniform int u_has_depth;"));
        assert!(PARTICLE_FRAG_SRC.contains("uniform vec2 u_near_far;"));
        assert!(PARTICLE_FRAG_SRC.contains("uniform vec2 u_viewport_size;"));
        assert!(PARTICLE_FRAG_SRC.contains("uniform vec3 u_sun_dir;"));
        assert!(PARTICLE_FRAG_SRC.contains("uniform vec3 u_engine_light_pos;"));
        assert!(PARTICLE_FRAG_SRC.contains("uniform vec3 u_engine_light_color;"));
        assert!(PARTICLE_FRAG_SRC.contains("compute_depth_fade"));
        assert!(PARTICLE_FRAG_SRC.contains("dual_lobe_hg"));
    }
}
