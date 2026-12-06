use bytemuck::{Pod, Zeroable};
use glam::{Mat3, Mat4, Vec3};
use glow::HasContext;
use std::cell::Cell;
use std::f32::consts::{PI, TAU};
use std::mem::size_of;

const EARTH_TEX_W: i32 = 4096;
const EARTH_TEX_H: i32 = 2048;
const SPHERE_LON_SEGS: usize = 128;
const SPHERE_LAT_SEGS: usize = 64;
const CLIPMAP_SECTORS: usize = 64;
const CLIPMAP_RINGS: usize = 42;
const CLIPMAP_MAX_ALT_M: f32 = 75_000.0;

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
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct SphereVertex {
    unit_pos: [f32; 3],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct StarVertex {
    dir: [f32; 3],
    color_mag: [f32; 4], // rgb spectral tint, a = point size / brightness scale
    phase: f32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct ClipmapVertex {
    /// Local tangent-plane coordinates in meters: x = East, y = North (mapped to -Z in local frame).
    pos_en: [f32; 2],
    /// Normalized ring index in [0.0, 1.0] for outer skirt & LOD transitions.
    ring_t: f32,
}

const SKY_VERT_SRC: &str = r#"#version 330 core
out vec2 v_ndc;

void main() {
    vec2 verts[3] = vec2[3](
        vec2(-1.0, -1.0),
        vec2( 3.0, -1.0),
        vec2(-1.0,  3.0)
    );
    v_ndc = verts[gl_VertexID];
    gl_Position = vec4(v_ndc, 0.0, 1.0);
}
"#;

const SKY_FRAG_SRC: &str = r#"#version 330 core
in vec2 v_ndc;

uniform mat4 u_inv_vp_centered;
uniform vec3 u_sun_dir;
uniform vec3 u_local_up;
uniform float u_altitude_norm;
uniform float u_planet_enabled;
uniform float u_time_s;

out vec4 frag_color;

// Compact 3D value noise for Milky Way dust lanes and high-altitude cirrus veil
float hash31(vec3 p) {
    p = fract(p * vec3(443.8975, 397.2973, 491.1871));
    p += dot(p, p.yzx + 19.19);
    return fract((p.x + p.y) * p.z);
}

float vnoise3(vec3 p) {
    vec3 i = floor(p);
    vec3 f = fract(p);
    f = f * f * (3.0 - 2.0 * f);

    float n000 = hash31(i + vec3(0.0, 0.0, 0.0));
    float n100 = hash31(i + vec3(1.0, 0.0, 0.0));
    float n010 = hash31(i + vec3(0.0, 1.0, 0.0));
    float n110 = hash31(i + vec3(1.0, 1.0, 0.0));
    float n001 = hash31(i + vec3(0.0, 0.0, 1.0));
    float n101 = hash31(i + vec3(1.0, 0.0, 1.0));
    float n011 = hash31(i + vec3(0.0, 1.0, 1.0));
    float n111 = hash31(i + vec3(1.0, 1.0, 1.0));

    float nx00 = mix(n000, n100, f.x);
    float nx10 = mix(n010, n110, f.x);
    float nx01 = mix(n001, n101, f.x);
    float nx11 = mix(n011, n111, f.x);
    float nxy0 = mix(nx00, nx10, f.y);
    float nxy1 = mix(nx01, nx11, f.y);
    return mix(nxy0, nxy1, f.z);
}

float fbm3(vec3 p) {
    float v = 0.0;
    float a = 0.5;
    for (int i = 0; i < 4; ++i) {
        v += a * vnoise3(p);
        p = p * 2.03 + vec3(7.1, -3.7, 5.3);
        a *= 0.5;
    }
    return v;
}

float hash21(vec2 p) {
    p = fract(p * vec2(127.1, 311.7));
    p += dot(p, p + 34.5);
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

float fbm_cirrus(vec2 p) {
    float v = 0.0;
    float a = 0.52;
    mat2 rot = mat2(0.84, -0.54, 0.54, 0.84);
    for (int i = 0; i < 4; ++i) {
        v += a * vnoise2(p);
        p = rot * p * 2.08 + vec2(9.2, -5.4);
        a *= 0.48;
    }
    return v;
}

void main() {
    vec4 ray_h = u_inv_vp_centered * vec4(v_ndc, 0.0, 1.0);
    vec3 dir = normalize(ray_h.xyz / max(abs(ray_h.w), 1e-6) * sign(ray_h.w));

    vec3 sun_d = normalize(u_sun_dir);
    vec3 up_d = normalize(u_local_up);
    float alt = clamp(u_altitude_norm, 0.0, 1.0);

    // Deep space background with subtle Milky Way galactic band
    vec3 gal_n = normalize(vec3(0.42, 0.78, -0.46));
    float gal_lat = abs(dot(dir, gal_n));
    float gal_band = exp(-gal_lat * gal_lat * 19.0);
    float mw_cloud = fbm3(dir * 5.2 + vec3(1.3, 2.7, -0.9));
    float mw_dust = smoothstep(0.36, 0.72, fbm3(dir * 11.5 - vec3(2.4, 0.8, 3.1)));
    float mw_core = pow(max(dot(dir, normalize(vec3(-0.75, 0.14, -0.64))), 0.0), 4.0);

    vec3 space_col = vec3(0.004, 0.006, 0.014);
    vec3 mw_tint = mix(vec3(0.052, 0.070, 0.118), vec3(0.115, 0.095, 0.082), mw_core);
    space_col += mw_tint * gal_band * smoothstep(0.24, 0.85, mw_cloud) * (1.0 - 0.62 * mw_dust) * 0.78;

    // Physical Rayleigh zenith-to-horizon atmospheric sky dome
    float atmo_weight = u_planet_enabled * pow(1.0 - alt, 1.55);
    float sun_elev = dot(up_d, sun_d);
    float day_sky = smoothstep(-0.14, 0.20, sun_elev);
    float twilight_sky = exp(-pow((sun_elev + 0.01) / 0.14, 2.0));
    float view_elev = dot(dir, up_d);
    float pos_elev = clamp(view_elev, 0.0, 1.0);
    float horizon_t = pow(1.0 - pos_elev, 3.2);
    float horizon_glow_band = exp(-abs(view_elev) * 14.0);

    // Rich deep cobalt aerospace zenith -> crisp luminous pale-azure horizon (matches terrain aerial perspective!)
    vec3 zenith_col = mix(vec3(0.018, 0.068, 0.22), vec3(0.042, 0.165, 0.49), smoothstep(0.0, 0.50, sun_elev));
    vec3 mid_sky_col = mix(vec3(0.10, 0.24, 0.48), vec3(0.18, 0.43, 0.76), smoothstep(-0.02, 0.35, sun_elev));
    vec3 horizon_col = mix(vec3(0.66, 0.36, 0.18), vec3(0.56, 0.74, 0.90), smoothstep(-0.04, 0.26, sun_elev));

    vec3 sky_col = mix(zenith_col, mid_sky_col, pow(1.0 - pos_elev, 1.35));
    sky_col = mix(sky_col, horizon_col, horizon_t);
    sky_col += mix(vec3(0.12, 0.16, 0.20), vec3(0.22, 0.13, 0.07), twilight_sky) * horizon_glow_band * 0.42;

    // Silky Mie solar aureole & warm sunward horizon scattering
    float cos_sun = dot(dir, sun_d);
    float mie_wide = pow(max(cos_sun, 0.0), 6.0) * 0.16;
    float mie_aureole = pow(max(cos_sun, 0.0), 18.0) * 0.34 + pow(max(cos_sun, 0.0), 96.0) * 0.58;
    vec3 mie_tint = mix(vec3(1.0, 0.52, 0.22), vec3(1.0, 0.92, 0.78), smoothstep(-0.02, 0.26, sun_elev));
    sky_col += mie_tint * (mie_wide * (0.35 + 0.65 * horizon_t) + mie_aureole) * day_sky;

    // Subtle wispy high-altitude cirrus cloud veil in the upper sky dome (altitude_norm < 0.45)
    float cirrus_vis = (1.0 - smoothstep(0.18, 0.45, alt)) * smoothstep(0.03, 0.18, view_elev) * u_planet_enabled;
    if (cirrus_vis > 0.005 && day_sky > 0.02) {
        vec3 ref_axis = abs(up_d.y) < 0.95 ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0);
        vec3 sky_e = normalize(cross(ref_axis, up_d));
        vec3 sky_n = cross(up_d, sky_e);
        // Project ray onto an 11 km altitude cirrus plane (smoothly damped near horizon to avoid stretching)
        float denom = max(view_elev + 0.08, 0.10);
        vec2 c_uv = vec2(dot(dir, sky_e), dot(dir, sky_n)) / denom;
        // Shear & wind-drift along jetstream direction for long delicate cirrus streaks
        vec2 wind = vec2(u_time_s * 0.0045, u_time_s * 0.0014);
        vec2 streak_uv = vec2(c_uv.x * 0.42 + c_uv.y * 0.16, c_uv.y * 1.38 - c_uv.x * 0.24) + wind;
        float warp = fbm_cirrus(streak_uv * 0.95 + vec2(3.1, -1.7));
        float veil = fbm_cirrus(streak_uv * 1.65 + vec2(warp * 1.15, -warp * 0.65));
        float wisp = fbm_cirrus(streak_uv * 4.2 - vec2(warp * 0.9, warp * 1.3));
        float cirrus = smoothstep(0.50, 0.78, veil + (wisp - 0.48) * 0.32);
        // Fade cirrus gracefully near horizon and directly overhead so zenith stays deep cobalt
        float elev_mask = smoothstep(0.04, 0.24, view_elev) * (1.0 - smoothstep(0.68, 0.96, view_elev) * 0.35);
        cirrus *= elev_mask * cirrus_vis;
        // Silver-lining forward scatter when near Sun + warm twilight tint
        float silver_lining = pow(max(cos_sun, 0.0), 10.0) * 0.45;
        vec3 cirrus_col = mix(vec3(0.84, 0.89, 0.96), vec3(1.0, 0.72, 0.48), twilight_sky * 0.82);
        cirrus_col += mie_tint * silver_lining;
        sky_col = mix(sky_col, cirrus_col, clamp(cirrus * 0.48, 0.0, 0.52));
    }

    // Darken upper sky faster than horizon as the rocket climbs into the stratosphere
    float strat_fade = mix(1.0, 0.16 + 0.84 * horizon_t, smoothstep(0.08, 0.72, alt));
    vec3 col = mix(space_col, sky_col * day_sky * strat_fade + space_col * (1.0 - day_sky * 0.88), atmo_weight);

    // Crisp HDR Sun disc (~4.5 radiance to trigger post_fx bloom cleanly!) + multi-layered solar corona
    float sun_disc = smoothstep(0.99950, 0.99985, cos_sun);
    float sun_inner = pow(max(cos_sun, 0.0), 460.0) * 1.65;
    float sun_corona = pow(max(cos_sun, 0.0), 36.0) * 0.28;
    float sun_haze = pow(max(cos_sun, 0.0), 7.0) * 0.045;
    vec3 sun_rgb = vec3(1.0, 0.98, 0.93) * sun_disc * 4.5
                 + vec3(1.0, 0.93, 0.78) * sun_inner
                 + vec3(0.96, 0.84, 0.65) * sun_corona
                 + vec3(0.52, 0.68, 0.92) * sun_haze;

    // Subtle cinematic horizontal anamorphic optical sun flare streak in space (altitude_norm > 0.5)
    float space_flare_w = smoothstep(0.50, 0.82, alt);
    if (space_flare_w > 0.005 && cos_sun > 0.55) {
        vec3 flare_ref = abs(up_d.y) < 0.92 ? up_d : vec3(0.0, 1.0, 0.0);
        vec3 sun_right = normalize(cross(flare_ref, sun_d));
        vec3 sun_up = normalize(cross(sun_d, sun_right));
        vec3 delta = dir - sun_d * cos_sun;
        float dx = dot(delta, sun_right);
        float dy = dot(delta, sun_up);
        float anam_core = exp(-abs(dy) * 165.0) * exp(-abs(dx) * 8.5);
        float anam_wide = exp(-abs(dy) * 58.0) * exp(-abs(dx) * 3.8) * 0.32;
        vec3 flare_tint = mix(vec3(0.62, 0.82, 1.0), vec3(1.0, 0.94, 0.84), exp(-abs(dx) * 22.0));
        sun_rgb += flare_tint * (anam_core + anam_wide) * space_flare_w * 0.95;
    }

    // Slight warm attenuation when viewing sun low through thick launchpad atmosphere
    float sun_atmo_warm = atmo_weight * (1.0 - smoothstep(-0.05, 0.35, sun_elev));
    sun_rgb *= mix(vec3(1.0), vec3(1.0, 0.68, 0.38), sun_atmo_warm * 0.65);

    col += sun_rgb;

    // Preserve true HDR radiance (post_fx.rs runs Bloom + ACES Filmic on the RGBA16F target)
    frag_color = vec4(max(col, vec3(0.0)), 1.0);
}
"#;

const STAR_VERT_SRC: &str = r#"#version 330 core
layout (location = 0) in vec3 a_dir;
layout (location = 1) in vec4 a_color_mag;
layout (location = 2) in float a_phase;

uniform mat4 u_view_proj;
uniform float u_time_s;
uniform float u_star_vis;
uniform float u_twinkle_amt;

out vec3 v_color;
out float v_brightness;

void main() {
    vec4 clip = u_view_proj * vec4(a_dir, 0.0);
    if (clip.w <= 0.0001 || u_star_vis <= 0.002) {
        gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
        gl_PointSize = 0.0;
        v_color = vec3(0.0);
        v_brightness = 0.0;
        return;
    }

    gl_Position = vec4(clip.x, clip.y, 0.0, clip.w);

    float mag = a_color_mag.a;
    float twinkle = 1.0 - u_twinkle_amt * 0.24 * (0.5 + 0.5 * sin(u_time_s * (3.0 + a_phase * 4.5) + a_phase * 27.0));
    gl_PointSize = clamp(1.15 + mag * 2.85, 1.1, 4.4);
    v_color = a_color_mag.rgb;
    v_brightness = (0.28 + 1.05 * mag * mag) * twinkle * u_star_vis;
}
"#;

const STAR_FRAG_SRC: &str = r#"#version 330 core
in vec3 v_color;
in float v_brightness;

out vec4 frag_color;

void main() {
    vec2 uv = gl_PointCoord * 2.0 - 1.0;
    float r2 = dot(uv, uv);
    if (r2 > 1.0) discard;

    // Soft Airy-disc core + subtle diffraction spike on brightest stars
    float core = exp(-r2 * 5.2);
    float cross_spike = exp(-abs(uv.x) * 8.5) * exp(-abs(uv.y) * 2.4)
                      + exp(-abs(uv.y) * 8.5) * exp(-abs(uv.x) * 2.4);
    float spike_w = smoothstep(0.85, 1.4, v_brightness) * 0.28;
    float intensity = (core + cross_spike * spike_w) * v_brightness;

    frag_color = vec4(v_color * intensity, clamp(intensity, 0.0, 1.0));
}
"#;

/// Fullscreen triangle vertex shader for one-time startup baking of 4096x2048 Earth textures.
const EARTH_BAKE_VERT_SRC: &str = r#"#version 330 core
out vec2 v_uv;

void main() {
    vec2 verts[3] = vec2[3](
        vec2(-1.0, -1.0),
        vec2( 3.0, -1.0),
        vec2(-1.0,  3.0)
    );
    vec2 p = verts[gl_VertexID];
    v_uv = p * 0.5 + 0.5;
    gl_Position = vec4(p, 0.0, 1.0);
}
"#;

/// One-time startup GPU bake shader generating two 4096x2048 equirectangular RGBA8 maps:
/// - out_albedo (attachment 0): RGB = continents/biomes/bathymetry/mountains/polar ice, A = land_mask
/// - out_aux    (attachment 1): R = cloud density, G = night city lights, B = elevation 0..1, A = ocean roughness
const EARTH_BAKE_FRAG_SRC: &str = r#"#version 330 core
in vec2 v_uv;

layout (location = 0) out vec4 out_albedo;
layout (location = 1) out vec4 out_aux;

const float PI = 3.14159265359;
const float TAU = 6.28318530718;

// Fast 3D Simplex Noise (Ashima / Gustavson) — executed ONCE at startup!
vec4 mod289(vec4 x) { return x - floor(x * (1.0 / 289.0)) * 289.0; }
vec3 mod289(vec3 x) { return x - floor(x * (1.0 / 289.0)) * 289.0; }
vec4 permute(vec4 x) { return mod289(((x * 34.0) + 1.0) * x); }
vec4 taylorInvSqrt(vec4 r) { return 1.79284291400159 - 0.85373472095314 * r; }

float snoise(vec3 v) {
    const vec2 C = vec2(1.0 / 6.0, 1.0 / 3.0);
    const vec4 D = vec4(0.0, 0.5, 1.0, 2.0);

    vec3 i  = floor(v + dot(v, C.yyy));
    vec3 x0 = v - i + dot(i, C.xxx);

    vec3 g = step(x0.yzx, x0.xyz);
    vec3 l = 1.0 - g;
    vec3 i1 = min(g.xyz, l.zxy);
    vec3 i2 = max(g.xyz, l.zxy);

    vec3 x1 = x0 - i1 + C.xxx;
    vec3 x2 = x0 - i2 + C.yyy;
    vec3 x3 = x0 - D.yyy;

    i = mod289(i);
    vec4 p = permute(permute(permute(
              i.z + vec4(0.0, i1.z, i2.z, 1.0))
            + i.y + vec4(0.0, i1.y, i2.y, 1.0))
            + i.x + vec4(0.0, i1.x, i2.x, 1.0));

    float n_ = 0.142857142857;
    vec3 ns = n_ * D.wyz - D.xzx;

    vec4 j = p - 49.0 * floor(p * ns.z * ns.z);
    vec4 x_ = floor(j * ns.z);
    vec4 y_ = floor(j - 7.0 * x_);

    vec4 x = x_ * ns.x + ns.yyyy;
    vec4 y = y_ * ns.x + ns.yyyy;
    vec4 h = 1.0 - abs(x) - abs(y);

    vec4 b0 = vec4(x.xy, y.xy);
    vec4 b1 = vec4(x.zw, y.zw);

    vec4 s0 = floor(b0) * 2.0 + 1.0;
    vec4 s1 = floor(b1) * 2.0 + 1.0;
    vec4 sh = -step(h, vec4(0.0));

    vec4 a0 = b0.xzyw + s0.xzyw * sh.xxyy;
    vec4 a1 = b1.xzyw + s1.xzyw * sh.zzww;

    vec3 p0 = vec3(a0.xy, h.x);
    vec3 p1 = vec3(a0.zw, h.y);
    vec3 p2 = vec3(a1.xy, h.z);
    vec3 p3 = vec3(a1.zw, h.w);

    vec4 norm = taylorInvSqrt(vec4(dot(p0, p0), dot(p1, p1), dot(p2, p2), dot(p3, p3)));
    p0 *= norm.x;
    p1 *= norm.y;
    p2 *= norm.z;
    p3 *= norm.w;

    vec4 m = max(0.6 - vec4(dot(x0, x0), dot(x1, x1), dot(x2, x2), dot(x3, x3)), 0.0);
    m = m * m;
    return 42.0 * dot(m * m, vec4(dot(p0, x0), dot(p1, x1), dot(p2, x2), dot(p3, x3)));
}

const mat3 OCT_ROT = mat3(
     0.80,  0.60,  0.00,
    -0.60,  0.80,  0.00,
     0.00,  0.00,  1.00
) * mat3(
     1.00,  0.00,  0.00,
     0.00,  0.80,  0.60,
     0.00, -0.60,  0.80
);

float fbm5(vec3 p) {
    float v = 0.0;
    float a = 0.52;
    for (int i = 0; i < 5; ++i) {
        v += a * snoise(p);
        p = OCT_ROT * (p * 2.06) + vec3(1.7, -2.3, 1.1);
        a *= 0.49;
    }
    return v;
}

float fbm3(vec3 p) {
    float v = 0.0;
    float a = 0.54;
    for (int i = 0; i < 3; ++i) {
        v += a * snoise(p);
        p = OCT_ROT * (p * 2.08) + vec3(-1.9, 1.4, 2.2);
        a *= 0.50;
    }
    return v;
}

float ridged3(vec3 p) {
    float v = 0.0;
    float a = 0.55;
    float w = 1.0;
    for (int i = 0; i < 3; ++i) {
        float n = 1.0 - abs(snoise(p));
        n = n * n * w;
        w = clamp(n * 1.8, 0.25, 1.0);
        v += n * a;
        p = OCT_ROT * (p * 2.15) + vec3(3.1, -1.7, -2.6);
        a *= 0.48;
    }
    return v;
}

float planet_elevation(vec3 p) {
    vec3 warp = vec3(
        fbm3(p * 1.45 + vec3(2.1, -1.3, 0.7)),
        fbm3(p * 1.45 + vec3(-3.4, 2.5, -1.8)),
        fbm3(p * 1.45 + vec3(0.9, 3.2, 4.1))
    );
    float base = fbm5(p * 1.85 + warp * 0.42);
    float ridge = ridged3(p * 4.4 + warp * 0.25);
    float elev = base + 0.24 * (ridge - 0.42) - 0.06;

    // Shape the KSC equatorial launch site near body-fixed (+1, 0, 0):
    // Coastal Cape Canaveral-style peninsula to the west (+Z in body-fixed = West at lon 0),
    // dramatic ocean bay ~1.9 km east (-Z = East), and scenic inland mountain range west/NW.
    vec3 ksc_dir = vec3(1.0, 0.0, 0.0);
    float ang = acos(clamp(dot(p, ksc_dir), -1.0, 1.0));
    float ksc_influence = exp(-pow(ang / 0.22, 2.0));
    // At lon=0: body-fixed -Z is East, +Z is West, +Y is North.
    float east_rad = -p.z;
    float north_rad = p.y;
    float coast_wave = 0.005 * sin(north_rad * 34.0) + 0.003 * cos(north_rad * 76.0);
    // Shoreline sits ~2.0 km east (east_rad ~ +0.0034 on 600 km body)
    float ksc_target = (0.0034 + coast_wave - east_rad) * 1.75;
    // Inland mountain ridge west/north-west of KSC
    float mtn_band = exp(-pow((east_rad + 0.055) / 0.035, 2.0)) * exp(-pow((north_rad - 0.02) / 0.08, 2.0));
    ksc_target += mtn_band * (0.28 + 0.16 * ridge);
    // Keep launchpad zone cleanly lowland coastal plain
    float pad_flat = exp(-pow(ang / 0.020, 2.0));
    ksc_target = mix(ksc_target, 0.035, pad_flat);

    return mix(elev, clamp(ksc_target, -0.35, 0.55), ksc_influence * 0.92);
}

float bake_clouds(vec3 p) {
    // Trade-wind zonal shear + organic cyclonic eddies for NASA Blue Marble cloud fronts
    float shear = sin(p.y * 5.2) * 0.16 + cos(p.y * 11.0) * 0.04;
    vec3 q = vec3(p.x * cos(shear) + p.z * sin(shear), p.y, -p.x * sin(shear) + p.z * cos(shear));

    vec3 swirl = vec3(
        fbm3(q * 2.05 + vec3(0.0, 1.7, 3.4)),
        fbm3(q * 2.05 + vec3(4.2, -2.1, 0.8)),
        fbm3(q * 2.05 + vec3(-2.6, 3.5, -1.9))
    );
    vec3 q_warped = q * 2.85 + swirl * 0.86;
    float c_macro = fbm5(q_warped);
    float c_front = fbm3(q_warped * 2.15 + vec3(swirl.y, -swirl.z, swirl.x) * 0.65);
    float lat_belt = 0.075 * exp(-pow(abs(p.y) - 0.50, 2.0) * 16.0)
                   + 0.055 * exp(-p.y * p.y * 26.0);
    float density = smoothstep(0.06, 0.54, c_macro * 0.78 + c_front * 0.24 + lat_belt);
    // Soft feathered fibrous cloud edges instead of blobby blobs
    float wisp = snoise(q * 13.5 + swirl * 1.55) * 0.14;
    return clamp(smoothstep(0.02, 0.94, density + wisp * smoothstep(0.05, 0.55, density)), 0.0, 1.0);
}

void main() {
    // Equirectangular projection matching EARTH_FRAG_SRC:
    // u = atan(z, x) / TAU + 0.5  => lon = (u - 0.5) * TAU in [-PI, PI]
    // v = asin(y) / PI + 0.5      => lat = (v - 0.5) * PI  in [-PI/2, PI/2]
    float lon = (v_uv.x - 0.5) * TAU;
    float lat = (v_uv.y - 0.5) * PI;
    float cl = cos(lat);
    vec3 local_n = normalize(vec3(cl * cos(lon), sin(lat), cl * sin(lon)));

    float elev = planet_elevation(local_n);
    float land_mask = smoothstep(-0.008, 0.014, elev);
    float abs_lat = abs(local_n.y);

    float ice_noise = fbm3(local_n * 5.2 + vec3(4.1, -1.7, 2.3)) * 0.085;
    float polar_ice = smoothstep(0.76, 0.87, abs_lat + ice_noise + max(elev, 0.0) * 0.16);

    // NASA Blue Marble Bathymetry: abyssal indigo -> pelagic cobalt -> turquoise continental shelves
    float shelf = smoothstep(-0.20, 0.004, elev);
    float shallow_reef = smoothstep(-0.042, 0.004, elev);
    float shoal_noise = fbm3(local_n * 14.0 + vec3(2.3, -4.1, 1.8)) * 0.5 + 0.5;
    vec3 deep_ocean = vec3(0.007, 0.032, 0.118);
    vec3 mid_ocean  = vec3(0.015, 0.095, 0.255);
    vec3 coastal    = vec3(0.045, 0.345, 0.435);
    vec3 turquoise  = vec3(0.088, 0.445, 0.495);
    vec3 ocean_col  = mix(deep_ocean, mid_ocean, shelf);
    ocean_col = mix(ocean_col, mix(coastal, turquoise, shoal_noise * 0.7), shallow_reef * 0.85);

    // NASA Blue Marble Terrestrial Biomes (desaturated realistic olive-forests & rich ochre deserts)
    float moisture = clamp(fbm3(local_n * 2.65 + vec3(9.4, -5.2, 3.8)) * 0.55 + 0.50, 0.0, 1.0);
    float detail_n = snoise(local_n * 26.0) * 0.085;
    float desert_lat = exp(-pow((abs_lat - 0.33) / 0.19, 2.0));
    float aridity = clamp(desert_lat * (1.18 - moisture * 0.92) + (0.40 - moisture) * 0.58, 0.0, 1.0);

    // Keep KSC coastal peninsula realistic Cape Canaveral sage-olive (matching clipmap terrain!)
    float ksc_green = exp(-pow(acos(clamp(local_n.x, -1.0, 1.0)) / 0.16, 2.0));
    aridity *= (1.0 - ksc_green * 0.85);

    vec3 rainforest = vec3(0.042, 0.118, 0.048);
    vec3 temperate  = vec3(0.085, 0.155, 0.072);
    vec3 savanna    = vec3(0.245, 0.240, 0.135);
    vec3 desert_lo  = vec3(0.585, 0.445, 0.285);
    vec3 desert_hi  = vec3(0.465, 0.295, 0.175);
    vec3 tundra     = vec3(0.205, 0.220, 0.178);
    vec3 rock_col   = vec3(0.275, 0.258, 0.242);
    vec3 snow_col   = vec3(0.840, 0.885, 0.930);

    vec3 green_col = mix(rainforest, temperate, smoothstep(0.12, 0.48, abs_lat));
    green_col = mix(green_col, savanna, smoothstep(0.56, 0.26, moisture));
    green_col = mix(green_col, vec3(0.115, 0.155, 0.085), ksc_green * 0.70);
    vec3 desert_col = mix(desert_lo, desert_hi, clamp(0.5 + detail_n * 3.4, 0.0, 1.0));
    vec3 land_col = mix(green_col, desert_col, smoothstep(0.26, 0.66, aridity));
    land_col = mix(land_col, tundra, smoothstep(0.56, 0.74, abs_lat));

    float mtn_rock = smoothstep(0.15, 0.33, elev + detail_n * 0.3);
    float mtn_snow = smoothstep(0.29, 0.46, elev + abs_lat * 0.14 + detail_n * 0.25);
    land_col = mix(land_col, rock_col, mtn_rock * 0.86);
    land_col = mix(land_col, snow_col, mtn_snow);
    land_col *= (1.0 + detail_n * 0.90);

    vec3 surface_albedo = mix(ocean_col, land_col, land_mask);
    surface_albedo = mix(surface_albedo, snow_col, polar_ice);

    // Pack land_mask including ice reduction so ocean glint stays off polar ice caps too
    float effective_land = clamp(max(land_mask, polar_ice), 0.0, 1.0);
    out_albedo = vec4(clamp(surface_albedo, 0.0, 1.0), effective_land);

    // Aux channels: R = clouds, G = night city lights, B = normalized elevation, A = ocean roughness
    float clouds = bake_clouds(local_n);

    float habitable = land_mask
                    * (1.0 - polar_ice)
                    * smoothstep(0.72, 0.40, abs_lat)
                    * smoothstep(0.26, 0.03, elev)
                    * (1.0 - smoothstep(0.55, 0.85, aridity) * 0.74);
    float coast_bias = 0.45 + 0.95 * smoothstep(0.10, 0.0, elev);
    float metro_region = smoothstep(0.14, 0.56, fbm3(local_n * 7.8 + vec3(-3.1, 2.4, 5.8)));
    float urban_cluster = pow(max(snoise(local_n * 42.0 + vec3(1.2, -4.5, 2.7)), 0.0), 2.8);
    float crisp_sparks = pow(max(snoise(local_n * 112.0 - vec3(2.3, 1.9, -3.4)), 0.0), 3.4);
    float city_density = clamp(habitable * coast_bias * metro_region * (urban_cluster * 0.80 + crisp_sparks * 1.90), 0.0, 1.0);

    float elev_01 = clamp(elev * 0.9 + 0.45, 0.0, 1.0);
    float ocean_rough = clamp(0.18 + 0.055 * snoise(local_n * 38.0), 0.08, 0.34);

    out_aux = vec4(clouds, city_density, elev_01, ocean_rough);
}
"#;

const EARTH_VERT_SRC: &str = r#"#version 330 core
layout (location = 0) in vec3 a_unit_pos;

uniform mat4 u_view_proj;
uniform vec3 u_planet_center;
uniform float u_radius;
uniform mat3 u_body_basis;

out vec3 v_local_dir;
out vec3 v_world_normal;
out vec3 v_world_pos;

void main() {
    vec3 world_n = normalize(u_body_basis * a_unit_pos);
    vec3 world_p = u_planet_center + world_n * u_radius;

    v_local_dir = a_unit_pos;
    v_world_normal = world_n;
    v_world_pos = world_p;
    gl_Position = u_view_proj * vec4(world_p, 1.0);
}
"#;

/// High-resolution Earth fragment shader: samples the two pre-baked 4096x2048 anisotropic GPU
/// textures and overlays distance-adaptive 2-octave spherical procedural micro-detail when viewing
/// Earth up close from LEO (100–400 km) so continents, coastlines, and cumulus cloud tops stay
/// tack-sharp instead of showing magnified texels.
const EARTH_FRAG_SRC: &str = r#"#version 330 core
in vec3 v_local_dir;
in vec3 v_world_normal;
in vec3 v_world_pos;

uniform sampler2D u_albedo_tex;
uniform sampler2D u_aux_tex;
uniform vec3 u_camera_pos;
uniform vec3 u_sun_dir;
uniform float u_time_s;
uniform mat3 u_body_basis;
uniform float u_atmo_strength;
uniform float u_radius;

out vec4 frag_color;

const float INV_TAU = 0.15915494309;
const float INV_PI  = 0.31830988618;

vec2 dir_to_equirect(vec3 d) {
    float u = atan(d.z, d.x) * INV_TAU + 0.5;
    float v = asin(clamp(d.y, -1.0, 1.0)) * INV_PI + 0.5;
    return vec2(u, v);
}

// Fast branchless 3D value noise for LEO proximity detail (land ridges + wispy cumulus cloud tops)
float hash31(vec3 p) {
    p = fract(p * vec3(443.8975, 397.2973, 491.1871));
    p += dot(p, p.yzx + 19.19);
    return fract((p.x + p.y) * p.z);
}

float vnoise3(vec3 p) {
    vec3 i = floor(p);
    vec3 f = fract(p);
    f = f * f * (3.0 - 2.0 * f);

    float n000 = hash31(i + vec3(0.0, 0.0, 0.0));
    float n100 = hash31(i + vec3(1.0, 0.0, 0.0));
    float n010 = hash31(i + vec3(0.0, 1.0, 0.0));
    float n110 = hash31(i + vec3(1.0, 1.0, 0.0));
    float n001 = hash31(i + vec3(0.0, 0.0, 1.0));
    float n101 = hash31(i + vec3(1.0, 0.0, 1.0));
    float n011 = hash31(i + vec3(0.0, 1.0, 1.0));
    float n111 = hash31(i + vec3(1.0, 1.0, 1.0));

    float nx00 = mix(n000, n100, f.x);
    float nx10 = mix(n010, n110, f.x);
    float nx01 = mix(n001, n101, f.x);
    float nx11 = mix(n011, n111, f.x);
    float nxy0 = mix(nx00, nx10, f.y);
    float nxy1 = mix(nx01, nx11, f.y);
    return mix(nxy0, nxy1, f.z);
}

// 2 fast octaves of crisp spherical high-frequency noise (zero seam at poles or prime meridian)
float fbm2_detail(vec3 p) {
    float n1 = vnoise3(p);
    float n2 = vnoise3(p * 2.13 + vec3(13.7, -9.2, 5.4));
    return n1 * 0.62 + n2 * 0.38;
}

void main() {
    vec3 local_n = normalize(v_local_dir);
    vec3 world_n = normalize(v_world_normal);
    vec3 to_cam = u_camera_pos - v_world_pos;
    float cam_dist = length(to_cam);
    vec3 view_dir = to_cam / max(cam_dist, 1e-4);
    vec3 sun_dir = normalize(u_sun_dir);

    float ndotl = dot(world_n, sun_dir);
    float ndotv = max(dot(world_n, view_dir), 0.0);

    // Distance-adaptive LEO proximity weight: 0 in distant Map view -> 1 in 100-400 km low orbit!
    float prox_w = smoothstep(2.2, 0.25, cam_dist / max(u_radius, 1.0));
    // Pixel-footprint anti-aliasing guard so procedural micro-detail never shimmers at grazing limbs
    float dir_fw = max(length(fwidth(local_n)), 1e-5);
    float aa_detail = 1.0 - smoothstep(0.0045, 0.016, dir_fw);
    float detail_w = prox_w * aa_detail;

    // Equirectangular UV lookup with seamless horizontal wrap (prevent derivative spike across atan seam)
    vec2 uv = dir_to_equirect(local_n);
    vec2 uv_alt = vec2(fract(uv.x + 0.5) - 0.5, uv.y);
    vec2 duv_dx = min(abs(dFdx(uv)), abs(dFdx(uv_alt))) * sign(dFdx(uv) + 1e-7);
    vec2 duv_dy = min(abs(dFdy(uv)), abs(dFdy(uv_alt))) * sign(dFdy(uv) + 1e-7);

    vec4 albedo_s = textureGrad(u_albedo_tex, uv, duv_dx, duv_dy);
    vec4 aux_s    = textureGrad(u_aux_tex, uv, duv_dx, duv_dy);

    vec3 surface_albedo = albedo_s.rgb;
    float land_mask = albedo_s.a;
    float city_density = aux_s.g;
    float elev_01 = aux_s.b;
    float wave_rough = max(aux_s.a, 0.10);

    // Local tangent basis for elevation & close-orbit micro-relief normals
    vec3 t_up = abs(local_n.y) < 0.95 ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0);
    vec3 t_e = normalize(cross(t_up, local_n));
    vec3 t_n = cross(local_n, t_e);

    // Distance-adaptive procedural land/coastline detail overlay in LEO (kills blurred magnified texels!)
    float detail_land_grad_e = 0.0;
    float detail_land_grad_n = 0.0;
    if (detail_w > 0.01 && land_mask > 0.04) {
        float dl_c = fbm2_detail(local_n * 92.0 + vec3(4.1, -2.7, 8.3));
        float dl_fine = vnoise3(local_n * 245.0 - vec3(6.3, 1.9, -4.8));
        float ridge = 1.0 - abs(dl_c * 2.0 - 1.0);
        float mtn_factor = smoothstep(0.46, 0.78, elev_01);
        // Subtle coastline micro-variation where land meets shallow reefs
        float coast_band = land_mask * (1.0 - land_mask) * 4.0;
        float land_mod = ((dl_c - 0.5) * 0.24 + (dl_fine - 0.5) * 0.14 + (ridge - 0.5) * 0.18 * mtn_factor)
                       * detail_w * land_mask;
        surface_albedo *= clamp(1.0 + land_mod, 0.72, 1.32);
        // Crisp rocky ridge & coastline micro-relief
        float eps = 0.0018;
        float dl_e = fbm2_detail(normalize(local_n + t_e * eps) * 92.0 + vec3(4.1, -2.7, 8.3));
        float dl_n = fbm2_detail(normalize(local_n + t_n * eps) * 92.0 + vec3(4.1, -2.7, 8.3));
        float relief_amp = detail_w * land_mask * (0.28 + 0.55 * mtn_factor + 0.25 * coast_band);
        detail_land_grad_e = (dl_c - dl_e) * relief_amp;
        detail_land_grad_n = (dl_c - dl_n) * relief_amp;
    }

    // Subtle elevation bump normal from pre-baked 4096x2048 elevation gradient + LEO micro-relief
    vec3 shaded_n = world_n;
    if (land_mask > 0.15 && ndotl > -0.15) {
        vec2 texel = vec2(1.0 / 4096.0, 1.0 / 2048.0);
        float e_r = textureGrad(u_aux_tex, vec2(uv.x + texel.x, uv.y), duv_dx, duv_dy).b;
        float e_u = textureGrad(u_aux_tex, vec2(uv.x, clamp(uv.y + texel.y, 0.001, 0.999)), duv_dx, duv_dy).b;
        float bump_scale = land_mask * (1.1 + 2.4 * smoothstep(0.48, 0.78, elev_01));
        vec3 local_bumped = normalize(
            local_n
            + t_e * ((elev_01 - e_r) * bump_scale + detail_land_grad_e)
            + t_n * ((elev_01 - e_u) * bump_scale + detail_land_grad_n)
        );
        shaded_n = normalize(u_body_basis * local_bumped);
    }

    // Drifting clouds + parallax cloud shadow from pre-baked R channel
    float cloud_shift = u_time_s * 0.0022;
    vec2 cloud_uv = vec2(uv.x + cloud_shift, uv.y);
    float clouds = u_atmo_strength * textureGrad(u_aux_tex, cloud_uv, duv_dx, duv_dy).r;

    // Distance-adaptive procedural wispy cumulus cloud-top detail in LEO (100-400 km)!
    float cloud_top_relief = 0.0;
    if (detail_w > 0.01 && u_atmo_strength > 0.1 && clouds > 0.015) {
        // Rotate local_n by the exact same longitudinal drift as cloud_uv so detail stays locked to cloud fronts!
        float drift_rad = -cloud_shift * 6.28318530718;
        float cd = cos(drift_rad);
        float sd = sin(drift_rad);
        vec3 cloud_dir = vec3(local_n.x * cd - local_n.z * sd, local_n.y, local_n.x * sd + local_n.z * cd);

        float dc_macro = fbm2_detail(cloud_dir * 78.0 + vec3(-3.5, 6.2, 2.8));
        float dc_wisp  = vnoise3(cloud_dir * 215.0 + vec3(dc_macro * 1.4, -dc_macro * 1.1, 4.7));
        float detail_cloud = dc_macro * 0.62 + dc_wisp * 0.38;

        // Carve feathery cumulus edges and crisp bright billowing cloud tops without blurring macro fronts
        float edge_env = smoothstep(0.02, 0.36, clouds) * (1.0 - smoothstep(0.72, 0.98, clouds) * 0.55);
        float eroded = clouds + (detail_cloud - 0.50) * 0.46 * edge_env * detail_w;
        clouds = clamp(smoothstep(0.04, 0.94, eroded), 0.0, 1.0);
        cloud_top_relief = (detail_cloud - 0.48) * 0.24 * detail_w * smoothstep(0.18, 0.78, clouds);
    }

    float cloud_shadow = 0.0;
    if (u_atmo_strength > 0.5 && ndotl > -0.05) {
        vec3 local_sun = normalize(transpose(u_body_basis) * sun_dir);
        vec3 sun_tangent = local_sun - local_n * dot(local_sun, local_n);
        vec2 sh_uv = dir_to_equirect(normalize(local_n + sun_tangent * 0.0085));
        sh_uv.x += cloud_shift;
        float c_sh = textureGrad(u_aux_tex, sh_uv, duv_dx, duv_dy).r;
        cloud_shadow = c_sh * smoothstep(-0.02, 0.25, ndotl) * 0.48;
    }

    // Day / Night Terminator Lighting + Warm Sunset Band
    float ndotl_bump = max(dot(shaded_n, sun_dir), 0.0);
    float soft_day = smoothstep(-0.14, 0.18, ndotl);
    float twilight = exp(-pow((ndotl + 0.015) / 0.135, 2.0)) * u_atmo_strength;

    vec3 sun_tint = mix(vec3(1.0, 0.96, 0.90), vec3(1.0, 0.44, 0.14), twilight * 0.85);
    vec3 direct_surface = surface_albedo * (ndotl_bump * 1.15 * soft_day) * sun_tint * (1.0 - cloud_shadow);
    vec3 ambient_surface = surface_albedo * vec3(0.010, 0.015, 0.026);

    // Crisp HDR GGX Ocean Specular Sun-Glint (strictly ocean-masked; exceeds 1.05 at specular core for Bloom!)
    float ocean_mask = 1.0 - land_mask;
    vec3 half_v = normalize(sun_dir + view_dir);
    float ndoth = max(dot(world_n, half_v), 0.0);
    float vdoth = max(dot(view_dir, half_v), 0.0);
    float a2 = wave_rough * wave_rough;
    float denom = ndoth * ndoth * (a2 - 1.0) + 1.0;
    float ggx_d = a2 / (3.14159265 * denom * denom + 1e-5);
    float fresnel = 0.03 + 0.97 * pow(1.0 - vdoth, 5.0);
    float broad_glint = pow(ndoth, 32.0) * 0.38;
    float glint_intensity = (ggx_d * fresnel * 0.72 + broad_glint) * smoothstep(-0.02, 0.15, ndotl);
    vec3 ocean_glint = sun_tint * glint_intensity * ocean_mask * (1.0 - clouds * 0.88) * (1.0 - cloud_shadow);

    vec3 lit_surface = ambient_surface + direct_surface + ocean_glint;

    // Night-Side Crisp Golden City Light Clusters (subtle HDR sparks on dense metro hubs)
    float night_mask = smoothstep(0.05, -0.16, ndotl);
    vec3 city_col = mix(vec3(1.0, 0.56, 0.14), vec3(1.0, 0.86, 0.50), smoothstep(0.22, 0.80, city_density));
    vec3 city_glow = city_col * city_density * night_mask * (1.0 - clouds * 0.74) * 2.15;

    // Composite Animated Clouds (calibrated below 0.90 so clouds look crisp white without blowing out bloom)
    float cloud_lit = smoothstep(-0.18, 0.88, ndotl);
    vec3 cloud_albedo = mix(vec3(0.86, 0.89, 0.93), vec3(1.0, 0.52, 0.24), twilight * 0.82);
    vec3 cloud_col = cloud_albedo * (0.012 + (0.96 + cloud_top_relief) * cloud_lit) + city_glow * 0.12;
    vec3 composite = mix(lit_surface + city_glow, cloud_col, clouds * 0.92);

    // Atmospheric Rayleigh Horizon / Sharper Orbital Limb Scattering
    float fresnel_limb = pow(1.0 - ndotv, 3.2);
    float sharp_limb = pow(1.0 - ndotv, 6.0);
    float day_haze = smoothstep(-0.18, 0.26, ndotl);
    vec3 rayleigh_haze = mix(vec3(0.16, 0.46, 0.94), vec3(0.92, 0.38, 0.13), twilight * 0.74);
    float haze_amt = u_atmo_strength * day_haze * (0.05 + 0.56 * fresnel_limb);
    composite = mix(composite, rayleigh_haze * (0.68 + 0.52 * fresnel_limb), clamp(haze_amt, 0.0, 0.78));
    composite += rayleigh_haze * sharp_limb * day_haze * u_atmo_strength * 0.78;

    // Calibrated HDR radiance for post_fx.rs (normal surfaces 0.10..0.88, ocean glint / limb > 1.05)
    frag_color = vec4(clamp(composite, vec3(0.0), vec3(3.2)), 1.0);
}
"#;

/// Local Curved Terrain Clipmap vertex shader (0 m .. 75 km altitude in Flight mode).
/// Projects a concentric radial ring grid onto the true planet sphere beneath the rocket
/// with KSP-style Space Center plateau, eastern ocean coastline, and western/northern mountain ridges.
const TERRAIN_VERT_SRC: &str = r#"#version 330 core
layout (location = 0) in vec2 a_pos_en;
layout (location = 1) in float a_ring_t;

uniform mat4 u_view_proj;
uniform vec3 u_planet_center;
uniform float u_radius;
uniform vec3 u_anchor_up;    // unit normal at sub-rocket surface point (render space)
uniform vec3 u_anchor_east;  // local East tangent (render space)
uniform vec3 u_anchor_north; // local North tangent (render space)
uniform vec2 u_ksc_offset;   // (East, North) meters of sub-rocket point relative to KSC pad
uniform float u_alt_m;       // vessel altitude above sea level (meters)

out vec3 v_world_pos;
out vec3 v_sphere_n;
out vec2 v_ksc_en;           // (East, North) meters from KSC launchpad
out float v_height_m;
out float v_radial_dist;
out float v_ring_t;
out float v_is_water;

// Fast lightweight 2D value noise for vertex terrain displacement (coherent with fragment shading)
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

float fbm2(vec2 p) {
    float v = 0.0;
    float a = 0.5;
    mat2 rot = mat2(0.80, -0.60, 0.60, 0.80);
    for (int i = 0; i < 4; ++i) {
        v += a * vnoise2(p);
        p = rot * p * 2.04 + vec2(11.3, 5.7);
        a *= 0.5;
    }
    return v;
}

float ridge2(vec2 p) {
    float v = 0.0;
    float a = 0.55;
    mat2 rot = mat2(0.80, 0.60, -0.60, 0.80);
    for (int i = 0; i < 3; ++i) {
        float n = 1.0 - abs(vnoise2(p) * 2.0 - 1.0);
        v += n * n * a;
        p = rot * p * 2.12 + vec2(-7.4, 9.1);
        a *= 0.48;
    }
    return v;
}

// Evaluate Cape Canaveral / Kerbin coastal peninsula + barrier-island beach + rolling foothills + alpine mountain ridges.
// Returns (elevation_m, is_water, inland_m) where 0 m is sea level and KSC pad sits at ~7.2 m (flush under 10 m pad deck).
vec3 eval_terrain(vec2 en) {
    float e = en.x; // +East (ocean bay & barrier beach sit ~1.6..2.4 km east/southeast)
    float n = en.y; // +North
    float dist_ksc = length(en);

    // Dramatic coastal bay & barrier-island shoreline ~1.75..2.35 km east/southeast of the launchpad!
    // Curves gently closer to the southeast so liftoff immediately reveals turquoise surf & sandy beach.
    float se_curve = clamp(n * 0.18, -550.0, 700.0);
    float coast_x = 1920.0
                  + se_curve
                  + 380.0 * sin(n * 0.00042 + 0.4)
                  + 220.0 * cos(n * 0.00105 - 0.8)
                  + (fbm2(en * 0.00028) - 0.5) * 620.0;
    float inland = coast_x - e; // > 0 on land, < 0 in ocean

    // Smooth coastal rise from wet shoreline (0 m) over sandy beach berm to KSC coastal plain (~7.2 m)
    float plain_h = smoothstep(-90.0, 520.0, inland) * 7.2;

    // Gentle rolling coastal hills starting ~1.8 km inland from KSC
    float hills_env = smoothstep(1600.0, 6800.0, dist_ksc) * smoothstep(260.0, 2600.0, inland);
    float hills = (fbm2(en * 0.00028 + vec2(3.1, -1.7)) - 0.32) * 320.0 * hills_env;

    // Dramatic distant snow-capped mountain range 14..65 km west and north-west of KSC
    float west_dist = max(-e, 0.0);
    float mtn_west = smoothstep(12500.0, 26000.0, west_dist) * (1.0 - smoothstep(68000.0, 115000.0, west_dist));
    float mtn_nw   = smoothstep(14000.0, 28000.0, length(vec2(min(e + 6000.0, 0.0), max(n - 6000.0, 0.0))));
    float mtn_mask = clamp(max(mtn_west, mtn_nw * 0.85), 0.0, 1.0) * smoothstep(3200.0, 10500.0, inland);
    float mtn_ridge = ridge2(en * 0.000095 + vec2(1.4, 2.7));
    float mtn_detail = (fbm2(en * 0.00038 - vec2(4.2, 1.9)) - 0.4) * 380.0;
    float mountains = mtn_mask * (pow(max(mtn_ridge, 0.0), 1.35) * 3100.0 + max(mtn_detail, 0.0));

    // Secondary lower coastal ridges to the south-west
    float sw_mask = smoothstep(14000.0, 30000.0, max(-n, 0.0)) * smoothstep(1200.0, 8200.0, inland);
    float sw_hills = sw_mask * ridge2(en * 0.00012 + vec2(-2.3, 5.1)) * 920.0;

    float h = plain_h + max(hills, 0.0) + mountains + sw_hills;

    // Space Center Plateau (0..1200 m smoothly flattened to 7.2 m so launchpad concrete sits flush with zero clipping!)
    float ksc_flat = 1.0 - smoothstep(750.0, 1450.0, dist_ksc);
    h = mix(h, 7.2, ksc_flat * smoothstep(-40.0, 320.0, inland));

    // Clamp water cleanly at sea level 0.0 m
    float is_water = 1.0 - smoothstep(-35.0, 45.0, inland);
    if (is_water > 0.5) {
        h = 0.0;
    } else {
        h = max(h, 0.05);
    }

    return vec3(h, is_water, inland);
}

void main() {
    // Expand ring slightly with altitude so outer edge stays well past the local horizon
    float alt_scale = mix(1.0, 1.45, clamp(u_alt_m / 65000.0, 0.0, 1.0));
    vec2 en_rel = a_pos_en * alt_scale;
    vec2 ksc_en = u_ksc_offset + en_rel;

    vec3 terr = eval_terrain(ksc_en);
    float h_m = terr.x;

    // Taper outer rings gently downward onto the baked orbital Earth sphere to prevent seams & z-fighting
    float outer_taper = 1.0 - smoothstep(0.84, 1.0, a_ring_t);
    // Zero lift near pad (so concrete pad apron at 7.3..10 m never gets buried); lift strongly above 25 km
    // so the cross-fading clipmap stays cleanly above coarse Earth sphere chords without z-fighting.
    float pad_keep = smoothstep(800.0, 3500.0, length(ksc_en));
    float alt_lift = mix(0.0, 380.0, smoothstep(22000.0, 62000.0, u_alt_m));
    float chord_lift = max(alt_lift, pad_keep * 0.6) * outer_taper;
    float final_h = h_m * outer_taper + chord_lift;

    // Project onto the true curved planet sphere beneath the rocket!
    vec3 tangent_p = u_planet_center
                   + u_anchor_up * u_radius
                   + u_anchor_east * en_rel.x
                   + u_anchor_north * en_rel.y;
    vec3 sphere_n = normalize(tangent_p - u_planet_center);
    vec3 world_p = u_planet_center + sphere_n * (u_radius + final_h);

    v_world_pos = world_p;
    v_sphere_n = sphere_n;
    v_ksc_en = ksc_en;
    v_height_m = h_m;
    v_radial_dist = terr.z; // pass signed inland distance (m) for accurate coastal beach & bathymetry
    v_ring_t = a_ring_t;
    v_is_water = terr.y;

    gl_Position = u_view_proj * vec4(world_p, 1.0);
}
"#;

/// Local Curved Terrain Clipmap fragment shader:
/// Art-directed Cape Canaveral / Starbase coastal spaceport palette (olive-sage flora, sandy scrub,
/// dark cypress clusters, weathered scorched pad concrete, gravel crawlerway with shoulder berms,
/// nearby turquoise ocean bay & animated surf, 2-octave micro-bump normals, dynamic orange rocket
/// exhaust ground illumination, and photographic Rayleigh+Mie aerial perspective).
const TERRAIN_FRAG_SRC: &str = r#"#version 330 core
in vec3 v_world_pos;
in vec3 v_sphere_n;
in vec2 v_ksc_en;
in float v_height_m;
in float v_radial_dist; // signed inland distance in meters (>0 land, <0 ocean)
in float v_ring_t;
in float v_is_water;

uniform vec3 u_camera_pos;
uniform vec3 u_sun_dir;
uniform float u_time_s;
uniform float u_alt_m;
uniform float u_fade_alpha; // 1.0 below 30 km -> 0.0 at 70 km
uniform vec3 u_engine_light_pos;
uniform vec3 u_engine_light_col;

out vec4 frag_color;

float hash21(vec2 p) {
    p = fract(p * vec2(127.1, 311.7));
    p += dot(p, p + 34.5);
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

float fbm3_2d(vec2 p) {
    float v = 0.0;
    float a = 0.5;
    mat2 rot = mat2(0.80, -0.60, 0.60, 0.80);
    for (int i = 0; i < 3; ++i) {
        v += a * vnoise2(p);
        p = rot * p * 2.05 + vec2(7.3, -4.1);
        a *= 0.5;
    }
    return v;
}

float fbm2_bump(vec2 p) {
    float v = 0.62 * vnoise2(p);
    p = mat2(0.80, -0.60, 0.60, 0.80) * p * 2.13 + vec2(5.1, -3.7);
    v += 0.38 * vnoise2(p);
    return v;
}

void main() {
    // Smooth outer radial fade + 30..70 km altitude cross-fade into baked orbital Earth.
    // Smoothstep (never sharp cut) prevents faint concentric fade bands on grazing horizon views.
    float edge_fade = 1.0 - smoothstep(0.76, 0.99, v_ring_t);
    float alpha = u_fade_alpha * edge_fade;
    if (alpha <= 0.005) discard;

    // Anti-aliased procedural noise footprint in meters per pixel along ground
    vec2 fw_en = fwidth(v_ksc_en);
    float px_m = max(length(fw_en), 0.1);
    float aa_micro  = 1.0 - smoothstep(0.45, 2.2, px_m);   // filters 0.48/m grain
    float aa_surf   = 1.0 - smoothstep(4.5, 22.0, px_m);   // filters shoreline surf waves
    float aa_scrub  = 1.0 - smoothstep(22.0, 120.0, px_m); // filters 0.0065/m scrub & micro-bump
    float aa_forest = 1.0 - smoothstep(75.0, 340.0, px_m); // filters 0.0021/m pine clusters
    float aa_strata = 1.0 - smoothstep(14.0, 65.0, px_m);  // filters mountain height-contour strata rings!

    vec3 sphere_n = normalize(v_sphere_n);
    vec3 sun_dir = normalize(u_sun_dir);
    vec3 to_cam = u_camera_pos - v_world_pos;
    float cam_dist = length(to_cam);
    vec3 view_dir = to_cam / max(cam_dist, 1e-4);

    // Local tangent basis aligned to the planet surface for micro-bump and wave normals
    vec3 t_up = abs(sphere_n.y) < 0.95 ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0);
    vec3 t_e = normalize(cross(t_up, sphere_n));
    vec3 t_n = cross(sphere_n, t_e);

    // Pixel-exact coastline evaluation in fragment shader (eliminates coarse triangle sawtooth along beach!)
    float se_curve_f = clamp(v_ksc_en.y * 0.18, -550.0, 700.0);
    float coast_x_f = 1920.0
                    + se_curve_f
                    + 380.0 * sin(v_ksc_en.y * 0.00042 + 0.4)
                    + 220.0 * cos(v_ksc_en.y * 0.00105 - 0.8)
                    + (fbm3_2d(v_ksc_en * 0.00028) - 0.5) * 620.0;
    float inland_m = coast_x_f - v_ksc_en.x;
    float is_water_f = 1.0 - smoothstep(-28.0, 32.0, inland_m);

    // Geometric terrain normal from screen-space derivatives — blend smoothly to sphere_n in the
    // outer coarse rings, grazing angles & high altitude so ring facets NEVER show dark/triangular seams!
    vec3 dpdx = dFdx(v_world_pos);
    vec3 dpdy = dFdy(v_world_pos);
    vec3 geom_n = normalize(cross(dpdx, dpdy));
    if (dot(geom_n, sphere_n) < 0.0) {
        geom_n = -geom_n;
    }
    float facet_suppress = clamp(
        is_water_f * 0.98
        + smoothstep(0.28, 0.72, v_ring_t) * 0.90
        + smoothstep(3500.0, 14000.0, u_alt_m) * 0.88
        + (1.0 - aa_scrub) * 0.72,
        0.0,
        1.0
    );
    vec3 surf_n = normalize(mix(geom_n, sphere_n, facet_suppress));

    float slope = 1.0 - clamp(dot(surf_n, sphere_n), 0.0, 1.0);
    float dist_ksc = length(v_ksc_en);

    // Multi-scale pixel-filtered procedural detail (zero horizon moire striping, crisp close-up ground!)
    float near_w = (1.0 - smoothstep(140.0, 2200.0, cam_dist)) * aa_micro;
    float mid_w  = (1.0 - smoothstep(4500.0, 32000.0, cam_dist)) * aa_scrub;
    float micro_grain = (vnoise2(v_ksc_en * 0.48) - 0.5) * near_w;
    float scrub_var   = mix(0.5, fbm3_2d(v_ksc_en * 0.0065 + vec2(1.4, -2.2)), mid_w);
    float forest_var  = mix(0.45, fbm3_2d(v_ksc_en * 0.0021 - vec2(4.7, 3.1)), aa_forest);
    float macro_var   = fbm3_2d(v_ksc_en * 0.00038 + vec2(0.8, 5.2));

    // --- 1. Art-Directed Cape Canaveral / Vandenberg Coastal Palette (Zero Neon Green!) ---
    vec3 sage_dark   = vec3(0.110, 0.145, 0.085);
    vec3 sage_olive  = vec3(0.180, 0.200, 0.110);
    vec3 dry_scrub   = vec3(0.240, 0.230, 0.160);
    vec3 pine_forest = vec3(0.065, 0.095, 0.058);

    // Organic mosaic of coastal olive-sage, dry sandy coastal scrub patches, and dark cypress/pine clusters
    vec3 flora_col = mix(sage_dark, sage_olive, smoothstep(0.25, 0.78, scrub_var));
    float scrub_patch_raw = mix(0.42, fbm3_2d(v_ksc_en * 0.0032 + vec2(8.1, -6.3)), aa_forest);
    float scrub_patch = smoothstep(0.54, 0.80, scrub_patch_raw);
    flora_col = mix(flora_col, dry_scrub, scrub_patch * 0.68);
    // Keep dense cypress/pine clusters outside the immediate launchpad clearance zone (r > 130 m)
    float clear_zone = smoothstep(115.0, 240.0, dist_ksc);
    float forest_mask = smoothstep(0.52, 0.76, forest_var + (macro_var - 0.5) * 0.25) * clear_zone * smoothstep(180.0, 620.0, inland_m);
    flora_col = mix(flora_col, pine_forest, forest_mask * 0.82);

    // Subtle graded coastal security grass inside launch complex (natural olive-tan, never manicured neon)
    float campus_mask = 1.0 - smoothstep(280.0, 680.0, dist_ksc);
    vec3 pad_grass = mix(vec3(0.145, 0.170, 0.100), vec3(0.195, 0.205, 0.128), scrub_var);
    vec3 grass_col = mix(flora_col, pad_grass, campus_mask * 0.62);
    grass_col *= (1.0 + micro_grain * 0.16 + (scrub_var - 0.5) * 0.08);

    // Barrier-island coastal beach: dry sunlit dune sand + darker wet tide-line shoreline sand!
    float dry_beach_mask = (1.0 - smoothstep(25.0, 260.0, inland_m)) * smoothstep(-25.0, 15.0, inland_m);
    float wet_shore_mask = (1.0 - smoothstep(-10.0, 58.0, inland_m)) * smoothstep(-35.0, 6.0, inland_m);
    vec3 dry_sand = vec3(0.50, 0.45, 0.34) * (0.94 + micro_grain * 0.14);
    vec3 wet_sand = vec3(0.26, 0.23, 0.18) * (0.95 + micro_grain * 0.10);
    vec3 sand_col = mix(dry_sand, wet_sand, wet_shore_mask * 0.85);
    vec3 land_col = mix(grass_col, sand_col, clamp(dry_beach_mask * (1.0 - campus_mask * 0.85), 0.0, 1.0));

    // Inland hills -> exposed sedimentary mountain rock strata (pixel-filtered so no dark contour rings at 15 km!) -> alpine snowcaps
    float rock_mask = clamp(smoothstep(240.0, 920.0, v_height_m) + smoothstep(0.055, 0.23, slope) * 0.85, 0.0, 1.0);
    float strata = sin(v_height_m * 0.030 + macro_var * 5.0) * 0.075 * aa_strata;
    vec3 rock_col = vec3(0.27, 0.255, 0.24) * (0.90 + macro_var * 0.24 + strata);
    land_col = mix(land_col, rock_col, rock_mask * 0.88);

    float snow_line = 1320.0 + (macro_var - 0.5) * 320.0 + slope * 650.0;
    float snow_mask = smoothstep(snow_line, snow_line + 420.0, v_height_m);
    vec3 snow_col = vec3(0.80, 0.84, 0.89);
    land_col = mix(land_col, snow_col, snow_mask * 0.90);

    // --- 2. Natural Space Center Crawlerway, Concrete Pad Apron & VAB Plaza (No Infinite White Lines!) ---
    float e = v_ksc_en.x;
    float n = v_ksc_en.y;

    // Octagonal weathered concrete launchpad apron (r < 46 m) with subtle perimeter berm
    float pad_oct = max(max(abs(e), abs(n)), (abs(e) + abs(n)) * 0.7071);
    float pad_apron = 1.0 - smoothstep(38.0, 46.0, pad_oct);
    float pad_berm  = (1.0 - smoothstep(45.0, 58.0, pad_oct)) * (1.0 - pad_apron);

    // Gravel crawlerway leading cleanly north from launchpad (n = 0) to VAB plaza (n = 185 m) and terminating there!
    float cw_len = smoothstep(-8.0, 8.0, n) * (1.0 - smoothstep(182.0, 202.0, n));
    float crawlerway_bed = (1.0 - smoothstep(9.5, 13.0, abs(e))) * cw_len;
    float crawlerway_berm = (1.0 - smoothstep(12.5, 19.5, abs(e))) * cw_len * (1.0 - crawlerway_bed);
    float crawler_treads = (1.0 - smoothstep(1.8, 3.2, abs(abs(e) - 4.4))) * crawlerway_bed;

    // VAB concrete assembly plaza terminating cleanly around (e=0, n=185 m)
    float vab_plaza = 1.0 - smoothstep(48.0, 62.0, max(abs(e) * 0.92, abs(n - 185.0)));

    // Compact tracking / telemetry pad & short service spur to the west-northwest (terminates cleanly at e = -260 m)
    float spur_len = smoothstep(-265.0, -245.0, e) * (1.0 - smoothstep(-20.0, 0.0, e));
    float service_spur = (1.0 - smoothstep(4.2, 6.2, abs(n - 185.0))) * spur_len;
    float tracking_pad = 1.0 - smoothstep(22.0, 30.0, length(vec2(e + 275.0, n - 185.0)));

    // Subtle dusty gravel shoulder berms transition roads organically into coastal scrub
    float berm_mask = clamp(max(pad_berm, crawlerway_berm), 0.0, 1.0) * (1.0 - is_water_f);
    vec3 berm_col = vec3(0.24, 0.225, 0.185) * (0.94 + micro_grain * 0.18);
    land_col = mix(land_col, berm_col, berm_mask * 0.72);

    // Weathered sunlit concrete (pad apron, VAB plaza, tracking pad) vs crushed gravel crawlerway (0.28..0.33)
    float slab_mask = clamp(max(pad_apron, max(vab_plaza, tracking_pad)), 0.0, 1.0);
    float gravel_mask = clamp(max(crawlerway_bed, service_spur), 0.0, 1.0);
    float hard_mask = clamp(max(slab_mask, gravel_mask), 0.0, 1.0) * (1.0 - is_water_f);

    // Concrete slab joint weathering + dark rubber/exhaust scorch marks around the launchpad center!
    float slab_var = fbm3_2d(v_ksc_en * 0.065) - 0.5;
    vec3 weathered_concrete = vec3(0.38, 0.37, 0.35) * (1.0 + slab_var * 0.14 + micro_grain * 0.14);
    float scorch_noise = fbm3_2d(v_ksc_en * 0.11 + vec2(2.1, -1.7));
    float scorch_rad = 1.0 - smoothstep(10.0, 36.0, dist_ksc + (scorch_noise - 0.5) * 12.0);
    // Elongate scorch along east-west flame trench exhaust exits (+/-E)
    float trench_scorch = (1.0 - smoothstep(6.0, 14.0, abs(n))) * (1.0 - smoothstep(16.0, 42.0, abs(e)));
    float scorch = clamp(max(scorch_rad * 0.85, trench_scorch * 0.78), 0.0, 1.0) * pad_apron;
    weathered_concrete = mix(weathered_concrete, vec3(0.11, 0.105, 0.10), scorch * 0.78);

    // Realistic crushed river-rock gravel crawlerway (0.28..0.33) with compacted dark tread tracks
    vec3 gravel_col = mix(vec3(0.28, 0.285, 0.275), vec3(0.33, 0.325, 0.31), clamp(0.5 + slab_var * 1.4, 0.0, 1.0));
    gravel_col *= (1.0 + micro_grain * 0.20);
    gravel_col = mix(gravel_col, vec3(0.21, 0.21, 0.205), crawler_treads * 0.62);

    vec3 hard_col = mix(gravel_col, weathered_concrete, slab_mask);
    land_col = mix(land_col, hard_col, hard_mask);

    // --- 3. 2-Octave Micro-Bump Terrain Normal Perturbation (Pixel-filtered so horizon never shimmers!) ---
    vec3 land_n = surf_n;
    if (is_water_f < 0.92 && mid_w > 0.01) {
        float eps = mix(2.5, 18.0, clamp(cam_dist / 8000.0, 0.0, 1.0));
        float freq = mix(0.045, 0.0045, clamp(cam_dist / 12000.0, 0.0, 1.0));
        float b0 = fbm2_bump(v_ksc_en * freq);
        float bx = fbm2_bump((v_ksc_en + vec2(eps, 0.0)) * freq);
        float by = fbm2_bump((v_ksc_en + vec2(0.0, eps)) * freq);
        // Stronger bump on hills/mountains/forests, gentler on flat concrete slabs
        float bump_amp = mix(0.22, 0.04, hard_mask) * (0.70 + 0.85 * rock_mask + 0.45 * forest_mask) * mid_w;
        vec3 bump_grad = (t_e * (b0 - bx) + t_n * (b0 - by)) * bump_amp;
        land_n = normalize(surf_n + bump_grad);
    }

    // --- 4. Coastal Ocean Bay + Animated Rolling Surf Waves + Sparkling GGX Sun-Glint ---
    float offshore_m = max(-inland_m, 0.0);
    float water_depth = clamp(offshore_m / 6500.0, 0.0, 1.0);
    vec3 shallow_turquoise = vec3(0.055, 0.34, 0.40);
    vec3 mid_coastal       = vec3(0.024, 0.185, 0.32);
    vec3 deep_atlantic     = vec3(0.010, 0.068, 0.185);
    vec3 water_col = mix(shallow_turquoise, mid_coastal, smoothstep(0.0, 0.35, water_depth));
    water_col = mix(water_col, deep_atlantic, smoothstep(0.25, 1.0, water_depth));

    // Pixel-filtered shoreline surf waves (crisp rolling breakers up close, smooth turquoise foam from 15 km!)
    float surf_zone = smoothstep(-18.0, 20.0, offshore_m) * (1.0 - smoothstep(110.0, 320.0, offshore_m));
    float wave_phase = offshore_m * 0.052 + u_time_s * 1.65 + fbm3_2d(v_ksc_en * 0.005) * 4.2;
    float surf_crest = pow(max(sin(wave_phase), 0.0), 4.0) * aa_surf;
    float shore_foam = (1.0 - smoothstep(0.0, 48.0, offshore_m)) * mix(0.55, 0.65 + 0.35 * sin(u_time_s * 1.9 + v_ksc_en.y * 0.025), aa_surf);
    float foam_amt = clamp((surf_crest * surf_zone * 0.72 + shore_foam * 0.78) * is_water_f, 0.0, 1.0);
    water_col = mix(water_col, vec3(0.76, 0.83, 0.86), foam_amt * 0.68);

    // Multi-frequency animated ocean capillary wave normals for sparkling GGX sun-glint
    vec3 water_n = sphere_n;
    if (is_water_f > 0.15 && aa_scrub > 0.01) {
        float w1 = vnoise2(v_ksc_en * 0.032 + vec2(u_time_s * 0.32, -u_time_s * 0.21));
        float w2 = vnoise2(v_ksc_en * 0.095 - vec2(u_time_s * 0.24, u_time_s * 0.30));
        float w3 = vnoise2(v_ksc_en * 0.220 + vec2(-u_time_s * 0.45, u_time_s * 0.18)) * near_w;
        vec2 swell = vec2(w1 - 0.5 + (w3 - 0.5) * 0.45, w2 - 0.5 - (w3 - 0.5) * 0.45);
        water_n = normalize(sphere_n + (t_e * swell.x + t_n * swell.y) * 0.085 * aa_scrub);
    }

    vec3 albedo = mix(land_col, water_col, is_water_f);
    vec3 final_n = normalize(mix(land_n, water_n, is_water_f));

    // --- 5. Physically-Inspired Warm Sunlight, Cool Sky Ambient & Sparkling Water Glint ---
    float ndotl_sphere = dot(sphere_n, sun_dir);
    float ndotl = max(dot(final_n, sun_dir), 0.0);
    float soft_day = smoothstep(-0.14, 0.18, ndotl_sphere);
    float twilight = exp(-pow((ndotl_sphere + 0.015) / 0.135, 2.0));

    // Warm golden direct sunlight vs cool atmospheric blue sky fill on shadowed slopes
    vec3 sun_tint = mix(vec3(1.04, 0.96, 0.86), vec3(1.0, 0.46, 0.16), twilight * 0.84);
    vec3 sky_amb  = mix(vec3(0.014, 0.020, 0.036), vec3(0.14, 0.22, 0.36), soft_day);
    // Subtle sky-facing cavity ambient boost so ridges & hollows pop with contrast
    float hemi = 0.65 + 0.35 * clamp(dot(final_n, sphere_n), 0.0, 1.0);

    vec3 lit = albedo * (sky_amb * hemi + sun_tint * ndotl * 1.18 * soft_day);

    // Sparkling HDR GGX ocean sun-glint + subtle grazing wet-sand sheen (glint > 1.05 triggers Bloom!)
    float water_spec_mask = clamp(is_water_f + wet_shore_mask * (1.0 - is_water_f) * 0.45, 0.0, 1.0);
    if (water_spec_mask > 0.03 && ndotl_sphere > -0.05) {
        vec3 h = normalize(sun_dir + view_dir);
        float ndoth = max(dot(final_n, h), 0.0);
        float vdoth = max(dot(view_dir, h), 0.0);
        float a2 = mix(0.018, 0.055, foam_amt);
        float denom = ndoth * ndoth * (a2 - 1.0) + 1.0;
        float ggx_d = a2 / (3.14159265 * denom * denom + 1e-5);
        float fresnel = 0.025 + 0.975 * pow(1.0 - vdoth, 5.0);
        float glint = (ggx_d * fresnel * 0.52 + pow(ndoth, 42.0) * 0.42) * smoothstep(-0.02, 0.16, ndotl_sphere);
        lit += sun_tint * glint * water_spec_mask * (1.0 - foam_amt * 0.72);
        // Subtle sky reflection on calm grazing water
        float ndotv = max(dot(final_n, view_dir), 0.0);
        float water_fres = pow(1.0 - ndotv, 4.5) * is_water_f * (1.0 - foam_amt * 0.8);
        vec3 sky_refl = mix(vec3(0.28, 0.48, 0.74), vec3(0.72, 0.42, 0.24), twilight * 0.7) * soft_day;
        lit = mix(lit, sky_refl, clamp(water_fres * 0.55, 0.0, 0.58));
    }

    // --- 6. Dynamic Inverse-Square Orange Rocket Engine Exhaust Ground Illumination ---
    float eng_power = max(u_engine_light_col.r, max(u_engine_light_col.g, u_engine_light_col.b));
    if (eng_power > 0.001) {
        vec3 to_eng = u_engine_light_pos - v_world_pos;
        float d2 = dot(to_eng, to_eng);
        float eng_dist = sqrt(max(d2, 1e-4));
        vec3 eng_dir = to_eng / eng_dist;
        // Physical inverse-square falloff (1 / (1 + d^2 / 900)) with grazing wrap so pad apron & roads glow dramatically!
        float atten = 1.0 / (1.0 + d2 / 900.0);
        float eng_ndotl = clamp(dot(final_n, eng_dir) * 0.75 + 0.25, 0.0, 1.0);
        // Slightly higher specular bounce on weathered concrete apron and crawlerway
        vec3 bounce_albedo = mix(albedo, max(albedo, vec3(0.32, 0.28, 0.24)), hard_mask * 0.55);
        lit += bounce_albedo * u_engine_light_col * (atten * eng_ndotl * 2.4);
    }

    // --- 7. True Photographic Aerial Perspective (Rayleigh Horizon Haze + Mie Sunward Scattering) ---
    float alt_density = exp(-max(u_alt_m, 0.0) / 8500.0);
    // Exponential optical depth along camera ray (distances 4 km -> 80 km melt smoothly into sky horizon!)
    float opt_depth = (cam_dist / 34000.0) * (0.18 + 0.82 * alt_density);
    float fog_factor = 1.0 - exp(-opt_depth);
    fog_factor = clamp(fog_factor * smoothstep(250.0, 4200.0, cam_dist), 0.0, 0.90);

    // Match SKY_FRAG_SRC horizon_col + Mie forward scattering toward the Sun
    vec3 rayleigh_horizon = mix(vec3(0.66, 0.36, 0.18), vec3(0.56, 0.74, 0.90), smoothstep(-0.04, 0.26, ndotl_sphere));
    float cos_view_sun = max(dot(-view_dir, sun_dir), 0.0);
    float mie_fwd = pow(cos_view_sun, 5.0) * 0.38 + pow(cos_view_sun, 18.0) * 0.28;
    vec3 mie_peach = mix(vec3(1.0, 0.56, 0.26), vec3(1.0, 0.88, 0.72), smoothstep(-0.02, 0.28, ndotl_sphere));
    vec3 aerial_col = (rayleigh_horizon + mie_peach * mie_fwd) * (0.04 + 0.96 * soft_day);

    // Subtle distance desaturation before horizon blend for extra atmospheric scale
    float luma = dot(lit, vec3(0.2126, 0.7152, 0.0722));
    lit = mix(lit, vec3(luma), fog_factor * 0.22);
    lit = mix(lit, aerial_col, fog_factor);

    // Calibrated HDR radiance (normal ground stays ~0.12..0.82; sun-glint & rocket engine glow can exceed 1.05 for Bloom!)
    frag_color = vec4(clamp(lit, vec3(0.0), vec3(4.0)), alpha);
}
"#;

const ATMO_VERT_SRC: &str = r#"#version 330 core
layout (location = 0) in vec3 a_unit_pos;

uniform mat4 u_view_proj;
uniform vec3 u_planet_center;
uniform float u_atmo_radius;

out vec3 v_world_pos;

void main() {
    vec3 world_p = u_planet_center + a_unit_pos * u_atmo_radius;
    v_world_pos = world_p;
    gl_Position = u_view_proj * vec4(world_p, 1.0);
}
"#;

/// Optimized 5-step Rayleigh/Mie limb scattering shader with Interleaved Gradient Noise (IGN) dithering
/// (~40% faster than 8-step integration with zero banding!).
const ATMO_FRAG_SRC: &str = r#"#version 330 core
in vec3 v_world_pos;

uniform vec3 u_camera_pos;
uniform vec3 u_planet_center;
uniform float u_radius;
uniform float u_atmo_radius;
uniform vec3 u_sun_dir;
uniform float u_altitude_norm;

out vec4 frag_color;

// Jimenez Interleaved Gradient Noise for band-free 5-step atmospheric raymarch
float ign(vec2 p) {
    return fract(52.9829189 * fract(dot(p, vec2(0.06711056, 0.00583715))));
}

void main() {
    float inv_r = 1.0 / max(u_radius, 1e-3);
    vec3 ro = (u_camera_pos - u_planet_center) * inv_r;
    vec3 to_frag = (v_world_pos - u_camera_pos) * inv_r;
    float t_back = length(to_frag);
    if (t_back <= 1e-6) discard;
    vec3 rd = to_frag / t_back;

    float r_a = max(u_atmo_radius * inv_r, 1.005);
    float h_top = r_a - 1.0;

    float b = dot(ro, rd);
    vec3 perp = ro - rd * b;
    float half_chord2 = r_a * r_a - dot(perp, perp);
    if (half_chord2 <= 0.0) discard;
    float half_chord = sqrt(half_chord2);

    float t0 = max(0.0, -b - half_chord);
    float t1 = min(t_back, -b + half_chord);
    if (t1 <= t0) discard;

    vec3 sun_dir = normalize(u_sun_dir);
    float cos_theta = dot(rd, sun_dir);
    float phase_r = 0.75 * (1.0 + cos_theta * cos_theta);
    const float g = 0.74;
    float phase_m = (1.0 - g * g) / pow(max(1.0 + g * g - 2.0 * g * cos_theta, 0.02), 1.5);

    const int STEPS = 5;
    float dt = (t1 - t0) / float(STEPS);
    float jitter = ign(gl_FragCoord.xy);
    float max_chord = max(2.0 * sqrt(2.0 * h_top), 1e-4);
    float step_w = dt / max_chord;

    vec3 rayleigh_acc = vec3(0.0);
    vec3 mie_acc = vec3(0.0);
    float airglow_acc = 0.0;

    for (int i = 0; i < STEPS; ++i) {
        float t = t0 + (float(i) + jitter) * dt;
        vec3 p = ro + rd * t;
        float rp = length(p);
        float h_frac = clamp((rp - 1.0) / h_top, 0.0, 1.0);

        float edge_fade = (1.0 - h_frac) * (1.0 - h_frac);
        float dens_r = exp(-h_frac * 4.6) * edge_fade;
        float dens_m = exp(-h_frac * 8.8) * edge_fade;

        vec3 up_p = p / max(rp, 1e-5);
        float sun_dot = dot(up_p, sun_dir);

        float proj_sun = dot(p, sun_dir);
        float perp_sun = length(p - sun_dir * proj_sun);
        float shadow_cyl = smoothstep(0.978, 1.006, perp_sun);
        float shadow = mix(shadow_cyl, 1.0, smoothstep(-0.08, 0.06, sun_dot));

        float sun_airmass = 1.0 / max(sun_dot + 0.16, 0.045);
        vec3 sun_trans = exp(-vec3(0.20, 0.46, 0.96) * clamp(sun_airmass * 0.20 * exp(-h_frac * 3.2), 0.0, 5.2));

        rayleigh_acc += dens_r * sun_trans * shadow * step_w;
        mie_acc += dens_m * sun_trans * shadow * step_w;

        float glow_layer = exp(-pow((h_frac - 0.24) / 0.14, 2.0));
        airglow_acc += glow_layer * (1.0 - shadow) * step_w;
    }

    vec3 col = rayleigh_acc * vec3(0.20, 0.58, 1.00) * phase_r * 2.15
             + mie_acc * vec3(1.00, 0.84, 0.62) * phase_m * 0.12
             + vec3(0.06, 0.22, 0.26) * airglow_acc * 0.16;

    float cam_dist = length(ro);
    float inside_fade = mix(smoothstep(0.04, 0.38, u_altitude_norm), 1.0, smoothstep(r_a * 0.985, r_a * 1.01, cam_dist));
    col *= inside_fade;

    col = col / (vec3(1.0) + col * 0.45);
    frag_color = vec4(col, 1.0);
}
"#;

struct SkyUniforms {
    inv_vp_centered: Option<glow::UniformLocation>,
    sun_dir: Option<glow::UniformLocation>,
    local_up: Option<glow::UniformLocation>,
    altitude_norm: Option<glow::UniformLocation>,
    planet_enabled: Option<glow::UniformLocation>,
    time_s: Option<glow::UniformLocation>,
}

struct StarUniforms {
    view_proj: Option<glow::UniformLocation>,
    time_s: Option<glow::UniformLocation>,
    star_vis: Option<glow::UniformLocation>,
    twinkle_amt: Option<glow::UniformLocation>,
}

struct EarthUniforms {
    view_proj: Option<glow::UniformLocation>,
    planet_center: Option<glow::UniformLocation>,
    radius: Option<glow::UniformLocation>,
    body_basis: Option<glow::UniformLocation>,
    albedo_tex: Option<glow::UniformLocation>,
    aux_tex: Option<glow::UniformLocation>,
    camera_pos: Option<glow::UniformLocation>,
    sun_dir: Option<glow::UniformLocation>,
    time_s: Option<glow::UniformLocation>,
    atmo_strength: Option<glow::UniformLocation>,
}

struct TerrainUniforms {
    view_proj: Option<glow::UniformLocation>,
    planet_center: Option<glow::UniformLocation>,
    radius: Option<glow::UniformLocation>,
    anchor_up: Option<glow::UniformLocation>,
    anchor_east: Option<glow::UniformLocation>,
    anchor_north: Option<glow::UniformLocation>,
    ksc_offset: Option<glow::UniformLocation>,
    alt_m: Option<glow::UniformLocation>,
    camera_pos: Option<glow::UniformLocation>,
    sun_dir: Option<glow::UniformLocation>,
    time_s: Option<glow::UniformLocation>,
    fade_alpha: Option<glow::UniformLocation>,
    engine_light_pos: Option<glow::UniformLocation>,
    engine_light_col: Option<glow::UniformLocation>,
}

struct AtmoUniforms {
    view_proj: Option<glow::UniformLocation>,
    planet_center: Option<glow::UniformLocation>,
    radius: Option<glow::UniformLocation>,
    atmo_radius: Option<glow::UniformLocation>,
    camera_pos: Option<glow::UniformLocation>,
    sun_dir: Option<glow::UniformLocation>,
    altitude_norm: Option<glow::UniformLocation>,
}

/// GPU-cached pre-baked 3D Earth, scale-dependent curved local terrain clipmap (0..75 km),
/// 5-step IGN Rayleigh/Mie atmosphere limb shell, sky dome, and 3,200-star GPU starfield.
pub struct PlanetGfx {
    sky_program: glow::Program,
    sky_uniforms: SkyUniforms,
    sky_vao: glow::VertexArray,

    star_program: glow::Program,
    star_uniforms: StarUniforms,
    star_vao: glow::VertexArray,
    star_vbo: glow::Buffer,
    star_count: i32,

    earth_program: glow::Program,
    earth_uniforms: EarthUniforms,
    earth_albedo_tex: glow::Texture,
    earth_aux_tex: glow::Texture,

    terrain_program: glow::Program,
    terrain_uniforms: TerrainUniforms,
    clipmap_vao: glow::VertexArray,
    clipmap_vbo: glow::Buffer,
    clipmap_ebo: glow::Buffer,
    clipmap_index_count: i32,

    atmo_program: glow::Program,
    atmo_uniforms: AtmoUniforms,

    sphere_vao: glow::VertexArray,
    sphere_vbo: glow::Buffer,
    sphere_ebo: glow::Buffer,
    sphere_index_count: i32,

    engine_light_pos: Cell<Vec3>,
    engine_light_col: Cell<Vec3>,
}

impl PlanetGfx {
    /// Set dynamic orange rocket exhaust point light (render-space position & linear RGB intensity)
    /// to physically illuminate the launchpad concrete, crawlerway, and surrounding coastal terrain.
    #[allow(dead_code)]
    pub fn set_engine_light(&self, pos: Vec3, color_intensity: Vec3) {
        self.engine_light_pos.set(pos);
        self.engine_light_col.set(color_intensity.max(Vec3::ZERO));
    }

    pub fn new(gl: &glow::Context) -> Result<Self, String> {
        unsafe {
            let sky_program = super::compile_program(gl, SKY_VERT_SRC, SKY_FRAG_SRC)?;
            let star_program = super::compile_program(gl, STAR_VERT_SRC, STAR_FRAG_SRC)?;
            let earth_program = super::compile_program(gl, EARTH_VERT_SRC, EARTH_FRAG_SRC)?;
            let terrain_program = super::compile_program(gl, TERRAIN_VERT_SRC, TERRAIN_FRAG_SRC)?;
            let atmo_program = super::compile_program(gl, ATMO_VERT_SRC, ATMO_FRAG_SRC)?;

            let sky_uniforms = SkyUniforms {
                inv_vp_centered: gl.get_uniform_location(sky_program, "u_inv_vp_centered"),
                sun_dir: gl.get_uniform_location(sky_program, "u_sun_dir"),
                local_up: gl.get_uniform_location(sky_program, "u_local_up"),
                altitude_norm: gl.get_uniform_location(sky_program, "u_altitude_norm"),
                planet_enabled: gl.get_uniform_location(sky_program, "u_planet_enabled"),
                time_s: gl.get_uniform_location(sky_program, "u_time_s"),
            };

            let star_uniforms = StarUniforms {
                view_proj: gl.get_uniform_location(star_program, "u_view_proj"),
                time_s: gl.get_uniform_location(star_program, "u_time_s"),
                star_vis: gl.get_uniform_location(star_program, "u_star_vis"),
                twinkle_amt: gl.get_uniform_location(star_program, "u_twinkle_amt"),
            };

            let earth_uniforms = EarthUniforms {
                view_proj: gl.get_uniform_location(earth_program, "u_view_proj"),
                planet_center: gl.get_uniform_location(earth_program, "u_planet_center"),
                radius: gl.get_uniform_location(earth_program, "u_radius"),
                body_basis: gl.get_uniform_location(earth_program, "u_body_basis"),
                albedo_tex: gl.get_uniform_location(earth_program, "u_albedo_tex"),
                aux_tex: gl.get_uniform_location(earth_program, "u_aux_tex"),
                camera_pos: gl.get_uniform_location(earth_program, "u_camera_pos"),
                sun_dir: gl.get_uniform_location(earth_program, "u_sun_dir"),
                time_s: gl.get_uniform_location(earth_program, "u_time_s"),
                atmo_strength: gl.get_uniform_location(earth_program, "u_atmo_strength"),
            };

            let terrain_uniforms = TerrainUniforms {
                view_proj: gl.get_uniform_location(terrain_program, "u_view_proj"),
                planet_center: gl.get_uniform_location(terrain_program, "u_planet_center"),
                radius: gl.get_uniform_location(terrain_program, "u_radius"),
                anchor_up: gl.get_uniform_location(terrain_program, "u_anchor_up"),
                anchor_east: gl.get_uniform_location(terrain_program, "u_anchor_east"),
                anchor_north: gl.get_uniform_location(terrain_program, "u_anchor_north"),
                ksc_offset: gl.get_uniform_location(terrain_program, "u_ksc_offset"),
                alt_m: gl.get_uniform_location(terrain_program, "u_alt_m"),
                camera_pos: gl.get_uniform_location(terrain_program, "u_camera_pos"),
                sun_dir: gl.get_uniform_location(terrain_program, "u_sun_dir"),
                time_s: gl.get_uniform_location(terrain_program, "u_time_s"),
                fade_alpha: gl.get_uniform_location(terrain_program, "u_fade_alpha"),
                engine_light_pos: gl.get_uniform_location(terrain_program, "u_engine_light_pos"),
                engine_light_col: gl.get_uniform_location(terrain_program, "u_engine_light_col"),
            };

            let atmo_uniforms = AtmoUniforms {
                view_proj: gl.get_uniform_location(atmo_program, "u_view_proj"),
                planet_center: gl.get_uniform_location(atmo_program, "u_planet_center"),
                radius: gl.get_uniform_location(atmo_program, "u_radius"),
                atmo_radius: gl.get_uniform_location(atmo_program, "u_atmo_radius"),
                camera_pos: gl.get_uniform_location(atmo_program, "u_camera_pos"),
                sun_dir: gl.get_uniform_location(atmo_program, "u_sun_dir"),
                altitude_norm: gl.get_uniform_location(atmo_program, "u_altitude_norm"),
            };

            // 1. Empty VAO for fullscreen sky dome & texture bake triangles
            let sky_vao = gl.create_vertex_array().map_err(|e| e.to_string())?;

            // 2. Startup GPU Texture Baking: 4096x2048 RGBA8 earth_albedo_tex + earth_aux_tex (8x anisotropic)
            let (earth_albedo_tex, earth_aux_tex) = bake_earth_textures(gl, sky_vao)?;

            // 3. Static high-tessellation unit sphere VAO/VBO/EBO (128x64 = 16,384 tris, built ONCE)
            let (sphere_verts, sphere_indices) = build_unit_sphere(SPHERE_LON_SEGS, SPHERE_LAT_SEGS);
            let sphere_vao = gl.create_vertex_array().map_err(|e| e.to_string())?;
            let sphere_vbo = gl.create_buffer().map_err(|e| e.to_string())?;
            let sphere_ebo = gl.create_buffer().map_err(|e| e.to_string())?;
            gl.bind_vertex_array(Some(sphere_vao));
            gl.bind_buffer(glow::ARRAY_BUFFER, Some(sphere_vbo));
            gl.buffer_data_u8_slice(
                glow::ARRAY_BUFFER,
                bytemuck::cast_slice(&sphere_verts),
                glow::STATIC_DRAW,
            );
            gl.bind_buffer(glow::ELEMENT_ARRAY_BUFFER, Some(sphere_ebo));
            gl.buffer_data_u8_slice(
                glow::ELEMENT_ARRAY_BUFFER,
                bytemuck::cast_slice(&sphere_indices),
                glow::STATIC_DRAW,
            );
            gl.enable_vertex_attrib_array(0);
            gl.vertex_attrib_pointer_f32(
                0,
                3,
                glow::FLOAT,
                false,
                size_of::<SphereVertex>() as i32,
                0,
            );
            gl.bind_vertex_array(None);

            // 4. Static Local Curved Terrain Clipmap (64 sectors x 42 exponential rings, 10 m .. 160,000 m, 1 draw call!)
            let (clip_verts, clip_indices) = build_radial_clipmap(CLIPMAP_SECTORS, CLIPMAP_RINGS);
            let clipmap_vao = gl.create_vertex_array().map_err(|e| e.to_string())?;
            let clipmap_vbo = gl.create_buffer().map_err(|e| e.to_string())?;
            let clipmap_ebo = gl.create_buffer().map_err(|e| e.to_string())?;
            gl.bind_vertex_array(Some(clipmap_vao));
            gl.bind_buffer(glow::ARRAY_BUFFER, Some(clipmap_vbo));
            gl.buffer_data_u8_slice(
                glow::ARRAY_BUFFER,
                bytemuck::cast_slice(&clip_verts),
                glow::STATIC_DRAW,
            );
            gl.bind_buffer(glow::ELEMENT_ARRAY_BUFFER, Some(clipmap_ebo));
            gl.buffer_data_u8_slice(
                glow::ELEMENT_ARRAY_BUFFER,
                bytemuck::cast_slice(&clip_indices),
                glow::STATIC_DRAW,
            );
            let clip_stride = size_of::<ClipmapVertex>() as i32;
            gl.enable_vertex_attrib_array(0);
            gl.vertex_attrib_pointer_f32(0, 2, glow::FLOAT, false, clip_stride, 0);
            gl.enable_vertex_attrib_array(1);
            gl.vertex_attrib_pointer_f32(1, 1, glow::FLOAT, false, clip_stride, 8);
            gl.bind_vertex_array(None);

            // 5. Static 3,200-star GPU starfield VAO/VBO (built ONCE)
            let stars = build_starfield_vertices(3200);
            let star_vao = gl.create_vertex_array().map_err(|e| e.to_string())?;
            let star_vbo = gl.create_buffer().map_err(|e| e.to_string())?;
            gl.bind_vertex_array(Some(star_vao));
            gl.bind_buffer(glow::ARRAY_BUFFER, Some(star_vbo));
            gl.buffer_data_u8_slice(
                glow::ARRAY_BUFFER,
                bytemuck::cast_slice(&stars),
                glow::STATIC_DRAW,
            );
            let star_stride = size_of::<StarVertex>() as i32;
            gl.enable_vertex_attrib_array(0);
            gl.vertex_attrib_pointer_f32(0, 3, glow::FLOAT, false, star_stride, 0);
            gl.enable_vertex_attrib_array(1);
            gl.vertex_attrib_pointer_f32(1, 4, glow::FLOAT, false, star_stride, 12);
            gl.enable_vertex_attrib_array(2);
            gl.vertex_attrib_pointer_f32(2, 1, glow::FLOAT, false, star_stride, 28);
            gl.bind_vertex_array(None);

            Ok(Self {
                sky_program,
                sky_uniforms,
                sky_vao,
                star_program,
                star_uniforms,
                star_vao,
                star_vbo,
                star_count: stars.len() as i32,
                earth_program,
                earth_uniforms,
                earth_albedo_tex,
                earth_aux_tex,
                terrain_program,
                terrain_uniforms,
                clipmap_vao,
                clipmap_vbo,
                clipmap_ebo,
                clipmap_index_count: clip_indices.len() as i32,
                atmo_program,
                atmo_uniforms,
                sphere_vao,
                sphere_vbo,
                sphere_ebo,
                sphere_index_count: sphere_indices.len() as i32,
                engine_light_pos: Cell::new(Vec3::ZERO),
                engine_light_col: Cell::new(Vec3::ZERO),
            })
        }
    }

    /// Render the atmospheric sky dome / deep-space Milky Way / Sun corona + 3D GPU starfield.
    pub fn draw_background(
        &self,
        gl: &glow::Context,
        view_proj: Mat4,
        camera_pos: Vec3,
        planet: &PlanetRenderParams,
    ) {
        if !planet.draw_stars && !planet.enabled {
            return;
        }
        let vp_centered = view_proj * Mat4::from_translation(camera_pos);
        if vp_centered.determinant().abs() < 1e-12 {
            return;
        }
        let inv_vp = vp_centered.inverse().to_cols_array();
        let sun_dir = safe_sun_dir(planet.sun_dir);
        let alt = planet.altitude_norm.clamp(0.0, 1.0);
        let local_up = if planet.enabled {
            (camera_pos - planet.center).try_normalize().unwrap_or(Vec3::Y)
        } else {
            Vec3::Y
        };

        unsafe {
            gl.disable(glow::DEPTH_TEST);
            gl.depth_mask(false);
            gl.disable(glow::CULL_FACE);

            // 1. Fullscreen Sky Dome + Milky Way + Sun Disc & Corona (1 draw call)
            gl.disable(glow::BLEND);
            gl.use_program(Some(self.sky_program));
            if let Some(loc) = &self.sky_uniforms.inv_vp_centered {
                gl.uniform_matrix_4_f32_slice(Some(loc), false, &inv_vp);
            }
            if let Some(loc) = &self.sky_uniforms.sun_dir {
                gl.uniform_3_f32(Some(loc), sun_dir.x, sun_dir.y, sun_dir.z);
            }
            if let Some(loc) = &self.sky_uniforms.local_up {
                gl.uniform_3_f32(Some(loc), local_up.x, local_up.y, local_up.z);
            }
            if let Some(loc) = &self.sky_uniforms.altitude_norm {
                gl.uniform_1_f32(Some(loc), alt);
            }
            if let Some(loc) = &self.sky_uniforms.planet_enabled {
                gl.uniform_1_f32(Some(loc), if planet.enabled { 1.0 } else { 0.0 });
            }
            if let Some(loc) = &self.sky_uniforms.time_s {
                gl.uniform_1_f32(Some(loc), planet.time_s);
            }
            gl.bind_vertex_array(Some(self.sky_vao));
            gl.draw_arrays(glow::TRIANGLES, 0, 3);

            // 2. Multi-magnitude spectral GPU starfield (1 draw call, GL_POINTS)
            if planet.draw_stars {
                let day_glare = if planet.enabled {
                    let sun_elev = local_up.dot(sun_dir);
                    let day_f = ((sun_elev + 0.12) / 0.26).clamp(0.0, 1.0);
                    day_f * (1.0 - alt).powf(1.45)
                } else {
                    0.0
                };
                let star_vis = (1.0 - day_glare * 1.15).clamp(0.0, 1.0);

                if star_vis > 0.01 {
                    let vp = view_proj.to_cols_array();
                    gl.enable(glow::BLEND);
                    gl.blend_func(glow::SRC_ALPHA, glow::ONE);
                    gl.enable(glow::PROGRAM_POINT_SIZE);

                    gl.use_program(Some(self.star_program));
                    if let Some(loc) = &self.star_uniforms.view_proj {
                        gl.uniform_matrix_4_f32_slice(Some(loc), false, &vp);
                    }
                    if let Some(loc) = &self.star_uniforms.time_s {
                        gl.uniform_1_f32(Some(loc), planet.time_s);
                    }
                    if let Some(loc) = &self.star_uniforms.star_vis {
                        gl.uniform_1_f32(Some(loc), star_vis);
                    }
                    if let Some(loc) = &self.star_uniforms.twinkle_amt {
                        gl.uniform_1_f32(Some(loc), (1.0 - alt).clamp(0.0, 1.0));
                    }

                    gl.bind_vertex_array(Some(self.star_vao));
                    gl.draw_arrays(glow::POINTS, 0, self.star_count);
                    gl.disable(glow::PROGRAM_POINT_SIZE);
                }
            }

            gl.depth_mask(true);
            gl.enable(glow::DEPTH_TEST);
        }
    }

    /// Render the pre-baked photorealistic 3D Earth sphere + scale-dependent local terrain clipmap (0..75 km).
    pub fn draw_earth(
        &self,
        gl: &glow::Context,
        view_proj: Mat4,
        camera_pos: Vec3,
        planet: &PlanetRenderParams,
    ) {
        if !planet.enabled || planet.radius <= 0.0 {
            return;
        }
        let vp = view_proj.to_cols_array();
        let sun_dir = safe_sun_dir(planet.sun_dir);
        let has_atmo = planet.atmo_top_radius > planet.radius * 1.0005;

        unsafe {
            gl.enable(glow::DEPTH_TEST);
            gl.depth_func(glow::LESS);
            gl.depth_mask(true);
            gl.disable(glow::BLEND);
            gl.enable(glow::CULL_FACE);
            gl.cull_face(glow::BACK);

            // 1. Pre-baked orbital Earth sphere (1 draw call, 2 texture samples)
            gl.use_program(Some(self.earth_program));
            gl.active_texture(glow::TEXTURE0);
            gl.bind_texture(glow::TEXTURE_2D, Some(self.earth_albedo_tex));
            gl.active_texture(glow::TEXTURE1);
            gl.bind_texture(glow::TEXTURE_2D, Some(self.earth_aux_tex));

            if let Some(loc) = &self.earth_uniforms.albedo_tex {
                gl.uniform_1_i32(Some(loc), 0);
            }
            if let Some(loc) = &self.earth_uniforms.aux_tex {
                gl.uniform_1_i32(Some(loc), 1);
            }
            if let Some(loc) = &self.earth_uniforms.view_proj {
                gl.uniform_matrix_4_f32_slice(Some(loc), false, &vp);
            }
            if let Some(loc) = &self.earth_uniforms.planet_center {
                gl.uniform_3_f32(Some(loc), planet.center.x, planet.center.y, planet.center.z);
            }
            if let Some(loc) = &self.earth_uniforms.radius {
                gl.uniform_1_f32(Some(loc), planet.radius);
            }
            if let Some(loc) = &self.earth_uniforms.body_basis {
                let basis = planet.body_basis.to_cols_array();
                gl.uniform_matrix_3_f32_slice(Some(loc), false, &basis);
            }
            if let Some(loc) = &self.earth_uniforms.camera_pos {
                gl.uniform_3_f32(Some(loc), camera_pos.x, camera_pos.y, camera_pos.z);
            }
            if let Some(loc) = &self.earth_uniforms.sun_dir {
                gl.uniform_3_f32(Some(loc), sun_dir.x, sun_dir.y, sun_dir.z);
            }
            if let Some(loc) = &self.earth_uniforms.time_s {
                gl.uniform_1_f32(Some(loc), planet.time_s);
            }
            if let Some(loc) = &self.earth_uniforms.atmo_strength {
                gl.uniform_1_f32(Some(loc), if has_atmo { 1.0 } else { 0.0 });
            }

            gl.bind_vertex_array(Some(self.sphere_vao));
            gl.draw_elements(
                glow::TRIANGLES,
                self.sphere_index_count,
                glow::UNSIGNED_INT,
                0,
            );

            gl.active_texture(glow::TEXTURE1);
            gl.bind_texture(glow::TEXTURE_2D, None);
            gl.active_texture(glow::TEXTURE0);
            gl.bind_texture(glow::TEXTURE_2D, None);

            // 2. Scale-dependent Local Curved Terrain Clipmap (Flight mode in meters, alt < 75 km, 1 draw call!)
            if planet.radius > 50_000.0 {
                let alt_m = (planet.center.length() - planet.radius).max(0.0);
                if alt_m < CLIPMAP_MAX_ALT_M {
                    let fade_alpha = 1.0 - smoothstep_f32(30_000.0, 70_000.0, alt_m);
                    if fade_alpha > 0.004 {
                        self.draw_local_terrain_clipmap(
                            gl,
                            &vp,
                            camera_pos,
                            sun_dir,
                            planet,
                            alt_m,
                            fade_alpha,
                        );
                    }
                }
            }

            gl.disable(glow::CULL_FACE);
        }
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn draw_local_terrain_clipmap(
        &self,
        gl: &glow::Context,
        vp: &[f32; 16],
        camera_pos: Vec3,
        sun_dir: Vec3,
        planet: &PlanetRenderParams,
        alt_m: f32,
        fade_alpha: f32,
    ) {
        // Sub-rocket surface anchor in floating-origin Flight render coordinates:
        // Vessel sits at Vec3::ZERO, so surface normal directly below the rocket is normalize(-planet.center).
        let anchor_up = (-planet.center).try_normalize().unwrap_or(Vec3::Y);
        let body_north = planet.body_basis.y_axis.try_normalize().unwrap_or(Vec3::NEG_Z);
        let anchor_east = body_north
            .cross(anchor_up)
            .try_normalize()
            .unwrap_or_else(|| Vec3::X);
        let anchor_north = anchor_up
            .cross(anchor_east)
            .try_normalize()
            .unwrap_or(Vec3::NEG_Z);

        // Compute body-fixed geodesic offset (East, North) in meters from KSC launchpad (+X at equator)
        // so terrain hills, crawlerway, coastline, and mountains stay locked to the rotating planet!
        let local_sub = planet.body_basis.transpose() * anchor_up;
        let lat_rad = local_sub.y.clamp(-1.0, 1.0).asin();
        let lon_rad = (-local_sub.z).atan2(local_sub.x); // body-fixed -Z is +East at lon 0
        let ksc_east_m = lon_rad * planet.radius;
        let ksc_north_m = lat_rad * planet.radius;

        gl.enable(glow::DEPTH_TEST);
        gl.depth_func(glow::LESS);
        // Below 32 km the clipmap sits cleanly in front of the background Earth sphere: clear depth
        // after EARTH so the clipmap self-occludes mountains in a fresh Z-buffer with ZERO z-fighting!
        // Between 30..70 km (cross-fade), bias terrain forward with polygon_offset against Earth chords.
        if fade_alpha > 0.96 {
            gl.depth_mask(true);
            gl.clear(glow::DEPTH_BUFFER_BIT);
        } else {
            gl.depth_mask(false);
            gl.enable(glow::POLYGON_OFFSET_FILL);
            gl.polygon_offset(-4.0, -8.0);
        }
        gl.enable(glow::BLEND);
        gl.blend_func(glow::SRC_ALPHA, glow::ONE_MINUS_SRC_ALPHA);
        gl.enable(glow::CULL_FACE);
        gl.cull_face(glow::BACK);

        gl.use_program(Some(self.terrain_program));
        if let Some(loc) = &self.terrain_uniforms.view_proj {
            gl.uniform_matrix_4_f32_slice(Some(loc), false, vp);
        }
        if let Some(loc) = &self.terrain_uniforms.planet_center {
            gl.uniform_3_f32(Some(loc), planet.center.x, planet.center.y, planet.center.z);
        }
        if let Some(loc) = &self.terrain_uniforms.radius {
            gl.uniform_1_f32(Some(loc), planet.radius);
        }
        if let Some(loc) = &self.terrain_uniforms.anchor_up {
            gl.uniform_3_f32(Some(loc), anchor_up.x, anchor_up.y, anchor_up.z);
        }
        if let Some(loc) = &self.terrain_uniforms.anchor_east {
            gl.uniform_3_f32(Some(loc), anchor_east.x, anchor_east.y, anchor_east.z);
        }
        if let Some(loc) = &self.terrain_uniforms.anchor_north {
            gl.uniform_3_f32(Some(loc), anchor_north.x, anchor_north.y, anchor_north.z);
        }
        if let Some(loc) = &self.terrain_uniforms.ksc_offset {
            gl.uniform_2_f32(Some(loc), ksc_east_m, ksc_north_m);
        }
        if let Some(loc) = &self.terrain_uniforms.alt_m {
            gl.uniform_1_f32(Some(loc), alt_m);
        }
        if let Some(loc) = &self.terrain_uniforms.camera_pos {
            gl.uniform_3_f32(Some(loc), camera_pos.x, camera_pos.y, camera_pos.z);
        }
        if let Some(loc) = &self.terrain_uniforms.sun_dir {
            gl.uniform_3_f32(Some(loc), sun_dir.x, sun_dir.y, sun_dir.z);
        }
        if let Some(loc) = &self.terrain_uniforms.time_s {
            gl.uniform_1_f32(Some(loc), planet.time_s);
        }
        if let Some(loc) = &self.terrain_uniforms.fade_alpha {
            gl.uniform_1_f32(Some(loc), fade_alpha);
        }
        let eng_pos = self.engine_light_pos.get();
        let eng_col = self.engine_light_col.get();
        if let Some(loc) = &self.terrain_uniforms.engine_light_pos {
            gl.uniform_3_f32(Some(loc), eng_pos.x, eng_pos.y, eng_pos.z);
        }
        if let Some(loc) = &self.terrain_uniforms.engine_light_col {
            gl.uniform_3_f32(Some(loc), eng_col.x, eng_col.y, eng_col.z);
        }

        gl.bind_vertex_array(Some(self.clipmap_vao));
        gl.draw_elements(
            glow::TRIANGLES,
            self.clipmap_index_count,
            glow::UNSIGNED_INT,
            0,
        );

        gl.disable(glow::POLYGON_OFFSET_FILL);
        gl.depth_mask(true);
        gl.disable(glow::BLEND);
    }

    /// Render the outer Rayleigh/Mie atmospheric limb scattering halo shell (1 draw call).
    pub fn draw_atmosphere(
        &self,
        gl: &glow::Context,
        view_proj: Mat4,
        camera_pos: Vec3,
        planet: &PlanetRenderParams,
    ) {
        if !planet.enabled || planet.radius <= 0.0 || planet.atmo_top_radius <= planet.radius * 1.0005
        {
            return;
        }
        let vp = view_proj.to_cols_array();
        let sun_dir = safe_sun_dir(planet.sun_dir);
        let atmo_r = planet.atmo_top_radius.max(planet.radius * 1.028);

        unsafe {
            gl.enable(glow::DEPTH_TEST);
            gl.depth_func(glow::LESS);
            gl.depth_mask(false);
            gl.enable(glow::BLEND);
            gl.blend_func(glow::ONE, glow::ONE);
            gl.enable(glow::CULL_FACE);
            gl.cull_face(glow::FRONT);

            gl.use_program(Some(self.atmo_program));
            if let Some(loc) = &self.atmo_uniforms.view_proj {
                gl.uniform_matrix_4_f32_slice(Some(loc), false, &vp);
            }
            if let Some(loc) = &self.atmo_uniforms.planet_center {
                gl.uniform_3_f32(Some(loc), planet.center.x, planet.center.y, planet.center.z);
            }
            if let Some(loc) = &self.atmo_uniforms.radius {
                gl.uniform_1_f32(Some(loc), planet.radius);
            }
            if let Some(loc) = &self.atmo_uniforms.atmo_radius {
                gl.uniform_1_f32(Some(loc), atmo_r);
            }
            if let Some(loc) = &self.atmo_uniforms.camera_pos {
                gl.uniform_3_f32(Some(loc), camera_pos.x, camera_pos.y, camera_pos.z);
            }
            if let Some(loc) = &self.atmo_uniforms.sun_dir {
                gl.uniform_3_f32(Some(loc), sun_dir.x, sun_dir.y, sun_dir.z);
            }
            if let Some(loc) = &self.atmo_uniforms.altitude_norm {
                gl.uniform_1_f32(Some(loc), planet.altitude_norm.clamp(0.0, 1.0));
            }

            gl.bind_vertex_array(Some(self.sphere_vao));
            gl.draw_elements(
                glow::TRIANGLES,
                self.sphere_index_count,
                glow::UNSIGNED_INT,
                0,
            );

            gl.cull_face(glow::BACK);
            gl.disable(glow::CULL_FACE);
            gl.depth_mask(true);
        }
    }

    pub fn destroy(&self, gl: &glow::Context) {
        unsafe {
            gl.delete_program(self.sky_program);
            gl.delete_program(self.star_program);
            gl.delete_program(self.earth_program);
            gl.delete_program(self.terrain_program);
            gl.delete_program(self.atmo_program);
            gl.delete_texture(self.earth_albedo_tex);
            gl.delete_texture(self.earth_aux_tex);
            gl.delete_vertex_array(self.sky_vao);
            gl.delete_vertex_array(self.star_vao);
            gl.delete_buffer(self.star_vbo);
            gl.delete_vertex_array(self.clipmap_vao);
            gl.delete_buffer(self.clipmap_vbo);
            gl.delete_buffer(self.clipmap_ebo);
            gl.delete_vertex_array(self.sphere_vao);
            gl.delete_buffer(self.sphere_vbo);
            gl.delete_buffer(self.sphere_ebo);
        }
    }
}

/// Bake the two 4096x2048 RGBA8 equirectangular Earth textures ONCE on the GPU via an offscreen FBO.
/// Enables hardware anisotropic filtering (up to 8x) when supported by the GL driver.
/// Saves and restores previous FBO binding, viewport, and scissor/depth/blend state cleanly!
unsafe fn bake_earth_textures(
    gl: &glow::Context,
    fullscreen_vao: glow::VertexArray,
) -> Result<(glow::Texture, glow::Texture), String> {
    let bake_program = super::compile_program(gl, EARTH_BAKE_VERT_SRC, EARTH_BAKE_FRAG_SRC)?;

    // Save caller GL state (egui/eframe may already have an FBO/viewport/scissor active)
    let prev_fbo = gl.get_parameter_framebuffer(glow::FRAMEBUFFER_BINDING);
    let mut prev_viewport = [0_i32; 4];
    gl.get_parameter_i32_slice(glow::VIEWPORT, &mut prev_viewport);
    let prev_scissor = gl.is_enabled(glow::SCISSOR_TEST);
    let prev_depth = gl.is_enabled(glow::DEPTH_TEST);
    let prev_blend = gl.is_enabled(glow::BLEND);
    let prev_cull = gl.is_enabled(glow::CULL_FACE);

    let aniso_level = {
        let exts = gl.supported_extensions();
        if exts.contains("GL_EXT_texture_filter_anisotropic")
            || exts.contains("GL_ARB_texture_filter_anisotropic")
        {
            let max_aniso = gl.get_parameter_f32(glow::MAX_TEXTURE_MAX_ANISOTROPY_EXT);
            if max_aniso.is_finite() && max_aniso > 1.0 {
                Some(max_aniso.clamp(1.0, 8.0))
            } else {
                None
            }
        } else {
            None
        }
    };

    let create_rgba8_tex = || -> Result<glow::Texture, String> {
        let tex = gl.create_texture().map_err(|e| e.to_string())?;
        gl.bind_texture(glow::TEXTURE_2D, Some(tex));
        gl.tex_image_2d(
            glow::TEXTURE_2D,
            0,
            glow::RGBA8 as i32,
            EARTH_TEX_W,
            EARTH_TEX_H,
            0,
            glow::RGBA,
            glow::UNSIGNED_BYTE,
            glow::PixelUnpackData::Slice(None),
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
        gl.tex_parameter_i32(glow::TEXTURE_2D, glow::TEXTURE_WRAP_S, glow::REPEAT as i32);
        gl.tex_parameter_i32(
            glow::TEXTURE_2D,
            glow::TEXTURE_WRAP_T,
            glow::CLAMP_TO_EDGE as i32,
        );
        if let Some(aniso) = aniso_level {
            gl.tex_parameter_f32(glow::TEXTURE_2D, glow::TEXTURE_MAX_ANISOTROPY_EXT, aniso);
        }
        Ok(tex)
    };

    let albedo_tex = match create_rgba8_tex() {
        Ok(t) => t,
        Err(e) => {
            gl.delete_program(bake_program);
            return Err(e);
        }
    };
    let aux_tex = match create_rgba8_tex() {
        Ok(t) => t,
        Err(e) => {
            gl.delete_texture(albedo_tex);
            gl.delete_program(bake_program);
            return Err(e);
        }
    };

    let fbo = match gl.create_framebuffer() {
        Ok(f) => f,
        Err(e) => {
            gl.delete_texture(albedo_tex);
            gl.delete_texture(aux_tex);
            gl.delete_program(bake_program);
            return Err(e.to_string());
        }
    };

    gl.bind_framebuffer(glow::FRAMEBUFFER, Some(fbo));
    gl.framebuffer_texture_2d(
        glow::FRAMEBUFFER,
        glow::COLOR_ATTACHMENT0,
        glow::TEXTURE_2D,
        Some(albedo_tex),
        0,
    );
    gl.framebuffer_texture_2d(
        glow::FRAMEBUFFER,
        glow::COLOR_ATTACHMENT1,
        glow::TEXTURE_2D,
        Some(aux_tex),
        0,
    );
    gl.draw_buffers(&[glow::COLOR_ATTACHMENT0, glow::COLOR_ATTACHMENT1]);

    let status = gl.check_framebuffer_status(glow::FRAMEBUFFER);
    if status != glow::FRAMEBUFFER_COMPLETE {
        gl.bind_framebuffer(glow::FRAMEBUFFER, prev_fbo);
        gl.viewport(
            prev_viewport[0],
            prev_viewport[1],
            prev_viewport[2],
            prev_viewport[3],
        );
        gl.delete_framebuffer(fbo);
        gl.delete_texture(albedo_tex);
        gl.delete_texture(aux_tex);
        gl.delete_program(bake_program);
        return Err(format!("Earth bake FBO incomplete: 0x{status:x}"));
    }

    gl.viewport(0, 0, EARTH_TEX_W, EARTH_TEX_H);
    gl.disable(glow::SCISSOR_TEST);
    gl.disable(glow::DEPTH_TEST);
    gl.disable(glow::BLEND);
    gl.disable(glow::CULL_FACE);

    gl.use_program(Some(bake_program));
    gl.bind_vertex_array(Some(fullscreen_vao));
    gl.draw_arrays(glow::TRIANGLES, 0, 3);
    gl.bind_vertex_array(None);
    gl.use_program(None);

    // Generate trilinear mipmaps for smooth anti-aliased orbital & map rendering
    gl.bind_texture(glow::TEXTURE_2D, Some(albedo_tex));
    gl.generate_mipmap(glow::TEXTURE_2D);
    gl.bind_texture(glow::TEXTURE_2D, Some(aux_tex));
    gl.generate_mipmap(glow::TEXTURE_2D);
    gl.bind_texture(glow::TEXTURE_2D, None);

    // Clean up temporary bake FBO & shader program, restore previous GL state
    gl.bind_framebuffer(glow::FRAMEBUFFER, prev_fbo);
    gl.delete_framebuffer(fbo);
    gl.delete_program(bake_program);
    gl.viewport(
        prev_viewport[0],
        prev_viewport[1],
        prev_viewport[2],
        prev_viewport[3],
    );
    if prev_scissor {
        gl.enable(glow::SCISSOR_TEST);
    }
    if prev_depth {
        gl.enable(glow::DEPTH_TEST);
    }
    if prev_blend {
        gl.enable(glow::BLEND);
    }
    if prev_cull {
        gl.enable(glow::CULL_FACE);
    }

    Ok((albedo_tex, aux_tex))
}

#[inline]
fn safe_sun_dir(dir: Vec3) -> Vec3 {
    dir.try_normalize()
        .unwrap_or_else(|| Vec3::new(0.75, 0.35, 0.56).normalize())
}

#[inline]
fn smoothstep_f32(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Build ONE static concentric radial clipmap grid (64 sectors x 42 exponential rings, r = 10 m .. 160,000 m)
/// plus a center cap vertex so there is zero hole directly beneath the launchpad.
/// Winding is outward CCW when viewed from +anchor_up (right-handed: East × North = +Up).
fn build_radial_clipmap(sectors: usize, rings: usize) -> (Vec<ClipmapVertex>, Vec<u32>) {
    let r_min = 10.0_f32;
    let r_max = 160_000.0_f32;
    let ratio = r_max / r_min;

    let mut verts = Vec::with_capacity(1 + rings * sectors);
    let mut indices = Vec::with_capacity(sectors * 3 + (rings - 1) * sectors * 6);

    // Vertex 0: center hub directly under the sub-rocket anchor
    verts.push(ClipmapVertex {
        pos_en: [0.0, 0.0],
        ring_t: 0.0,
    });

    for ir in 0..rings {
        let t = (ir as f32) / ((rings - 1).max(1) as f32);
        let radius = r_min * ratio.powf(t);
        for isec in 0..sectors {
            let theta = TAU * (isec as f32) / (sectors as f32);
            verts.push(ClipmapVertex {
                pos_en: [radius * theta.cos(), radius * theta.sin()],
                ring_t: t,
            });
        }
    }

    let s = sectors as u32;
    // Inner fan cap (0 -> ring 0): CCW in (East, North) plane => +Up normal
    for isec in 0..s {
        let i0 = 1 + isec;
        let i1 = 1 + ((isec + 1) % s);
        indices.push(0);
        indices.push(i0);
        indices.push(i1);
    }

    // Concentric ring quads (ring ir -> ring ir+1)
    for ir in 0..(rings as u32 - 1) {
        let row0 = 1 + ir * s;
        let row1 = row0 + s;
        for isec in 0..s {
            let next = (isec + 1) % s;
            let a0 = row0 + isec;
            let a1 = row0 + next;
            let b0 = row1 + isec;
            let b1 = row1 + next;
            // CCW outward from +Up: (a0, b0, b1) and (a0, b1, a1)
            indices.push(a0);
            indices.push(b0);
            indices.push(b1);
            indices.push(a0);
            indices.push(b1);
            indices.push(a1);
        }
    }

    (verts, indices)
}

/// Build an indexed outward-CCW unit UV sphere once at startup.
fn build_unit_sphere(lon_segs: usize, lat_segs: usize) -> (Vec<SphereVertex>, Vec<u32>) {
    let mut verts = Vec::with_capacity((lon_segs + 1) * (lat_segs + 1));
    let mut indices = Vec::with_capacity(lon_segs * lat_segs * 6);

    for iy in 0..=lat_segs {
        let v = iy as f32 / lat_segs as f32;
        let theta = v * PI;
        let st = theta.sin();
        let ct = theta.cos();
        for ix in 0..=lon_segs {
            let u = ix as f32 / lon_segs as f32;
            let phi = u * TAU;
            verts.push(SphereVertex {
                unit_pos: [st * phi.cos(), ct, st * phi.sin()],
            });
        }
    }

    let stride = (lon_segs + 1) as u32;
    for iy in 0..lat_segs as u32 {
        for ix in 0..lon_segs as u32 {
            let i00 = iy * stride + ix;
            let i10 = i00 + 1;
            let i01 = i00 + stride;
            let i11 = i01 + 1;
            // Outward CCW winding verified for (sin(t)*cos(p), cos(t), sin(t)*sin(p))
            indices.push(i00);
            indices.push(i10);
            indices.push(i11);
            indices.push(i00);
            indices.push(i11);
            indices.push(i01);
        }
    }

    (verts, indices)
}

/// Deterministic multi-magnitude O/B/A/F/G/K/M starfield with Milky Way galactic band clustering.
fn build_starfield_vertices(count: usize) -> Vec<StarVertex> {
    let mut stars = Vec::with_capacity(count);
    let mut seed: u64 = 0x5EED_C0DE_4242_A5A5;

    let mut next_f32 = || -> f32 {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let bits = ((seed >> 40) as u32) & 0x00FF_FFFF;
        (bits as f32) / 16_777_216.0
    };

    let gal_n = Vec3::new(0.42, 0.78, -0.46).normalize();
    let gal_u = gal_n.any_orthogonal_vector().normalize();
    let gal_v = gal_n.cross(gal_u).normalize();

    let all_sky_count = (count * 3) / 4;
    for i in 0..count {
        let dir = if i < all_sky_count {
            let z = 1.0 - 2.0 * next_f32();
            let phi = TAU * next_f32();
            let r = (1.0 - z * z).max(0.0).sqrt();
            Vec3::new(r * phi.cos(), z, r * phi.sin()).normalize()
        } else {
            let lon = TAU * next_f32();
            let lat = (next_f32() + next_f32() + next_f32() - 1.5) * 0.24;
            let cl = lat.cos();
            (gal_u * (cl * lon.cos()) + gal_v * (cl * lon.sin()) + gal_n * lat.sin()).normalize()
        };

        let u_mag = next_f32();
        let mag = if u_mag > 0.965 {
            0.78 + next_f32() * 0.42
        } else if u_mag > 0.82 {
            0.42 + next_f32() * 0.36
        } else {
            0.12 + next_f32().powf(1.8) * 0.34
        };

        let spec = next_f32();
        let rgb = if spec < 0.14 {
            [0.66, 0.80, 1.00]
        } else if spec < 0.38 {
            [0.90, 0.94, 1.00]
        } else if spec < 0.62 {
            [1.00, 0.97, 0.90]
        } else if spec < 0.80 {
            [1.00, 0.90, 0.74]
        } else if spec < 0.93 {
            [1.00, 0.76, 0.50]
        } else {
            [1.00, 0.56, 0.38]
        };

        let phase = next_f32();
        stars.push(StarVertex {
            dir: dir.to_array(),
            color_mag: [rgb[0], rgb[1], rgb[2], mag],
            phase,
        });
    }

    stars
}
