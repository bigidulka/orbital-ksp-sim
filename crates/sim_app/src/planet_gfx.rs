use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec3};
use glow::HasContext;
use std::f32::consts::{PI, TAU};
use std::mem::size_of;

/// Lightweight, self-contained parameters describing the rendered planet, atmosphere, and sky dome.
#[derive(Debug, Clone, Copy)]
pub struct PlanetRenderParams {
    pub enabled: bool,
    pub center: Vec3,         // planet center in current render coordinates (floating origin in Flight, Vec3::ZERO in Map)
    pub radius: f32,          // planet radius in current render units (meters in Flight, km in Map)
    pub atmo_top_radius: f32, // e.g. radius + atmo_max_alt (or radius * 1.035 visual shell)
    pub rotation_rad: f32,    // planet spin angle around +Y
    pub sun_dir: Vec3,        // unit vector toward Sun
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

out vec4 frag_color;

// Compact 3D value noise for subtle Milky Way galactic dust lanes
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

    vec3 space_col = vec3(0.005, 0.007, 0.015);
    vec3 mw_tint = mix(vec3(0.055, 0.072, 0.115), vec3(0.11, 0.095, 0.085), mw_core);
    space_col += mw_tint * gal_band * smoothstep(0.24, 0.85, mw_cloud) * (1.0 - 0.62 * mw_dust) * 0.75;

    // Atmospheric Rayleigh/Mie daytime sky dome (fades smoothly to space as altitude_norm -> 1.0)
    float atmo_weight = u_planet_enabled * pow(1.0 - alt, 1.55);
    float sun_elev = dot(up_d, sun_d);
    float day_sky = smoothstep(-0.14, 0.20, sun_elev);
    float view_elev = clamp(dot(dir, up_d), -0.25, 1.0);
    float horizon_t = pow(1.0 - clamp(view_elev, 0.0, 1.0), 3.1);

    // Zenith -> Horizon Rayleigh sky palette
    vec3 zenith_col = mix(vec3(0.025, 0.085, 0.24), vec3(0.055, 0.20, 0.56), smoothstep(0.0, 0.5, sun_elev));
    vec3 horizon_col = mix(vec3(0.62, 0.34, 0.18), vec3(0.42, 0.68, 0.94), smoothstep(-0.04, 0.28, sun_elev));
    vec3 sky_col = mix(zenith_col, horizon_col, horizon_t);

    // Atmospheric Mie forward scatter halo near the sun
    float cos_sun = dot(dir, sun_d);
    float mie_sky = pow(max(cos_sun, 0.0), 10.0) * 0.38 + pow(max(cos_sun, 0.0), 64.0) * 0.55;
    vec3 mie_tint = mix(vec3(1.0, 0.56, 0.28), vec3(1.0, 0.94, 0.82), smoothstep(-0.02, 0.25, sun_elev));
    sky_col += mie_tint * mie_sky * day_sky;

    // Darken upper sky faster than horizon as the rocket climbs into the stratosphere
    float strat_fade = mix(1.0, 0.22 + 0.78 * horizon_t, smoothstep(0.10, 0.75, alt));
    vec3 col = mix(space_col, sky_col * day_sky * strat_fade + space_col * (1.0 - day_sky * 0.85), atmo_weight);

    // Crisp glowing Sun disc + multi-layered solar corona
    float sun_disc = smoothstep(0.99945, 0.99982, cos_sun);
    float sun_inner = pow(max(cos_sun, 0.0), 420.0) * 1.35;
    float sun_corona = pow(max(cos_sun, 0.0), 32.0) * 0.26;
    float sun_haze = pow(max(cos_sun, 0.0), 6.0) * 0.05;
    vec3 sun_rgb = vec3(1.0, 0.98, 0.92) * sun_disc * 2.8
                 + vec3(1.0, 0.92, 0.76) * sun_inner
                 + vec3(0.95, 0.84, 0.66) * sun_corona
                 + vec3(0.55, 0.68, 0.90) * sun_haze;
    // Slight warm attenuation when viewing sun low through thick launchpad atmosphere
    float sun_atmo_warm = atmo_weight * (1.0 - smoothstep(-0.05, 0.35, sun_elev));
    sun_rgb *= mix(vec3(1.0), vec3(1.0, 0.68, 0.38), sun_atmo_warm * 0.65);

    col += sun_rgb;

    // Subtle filmic rolloff
    col = col / (col + vec3(0.85)) * 1.15;
    frag_color = vec4(col, 1.0);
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

const EARTH_VERT_SRC: &str = r#"#version 330 core
layout (location = 0) in vec3 a_unit_pos;

uniform mat4 u_view_proj;
uniform vec3 u_planet_center;
uniform float u_radius;
uniform float u_rotation_rad;

out vec3 v_local_dir;
out vec3 v_world_normal;
out vec3 v_world_pos;

void main() {
    float c = cos(u_rotation_rad);
    float s = sin(u_rotation_rad);
    vec3 world_n = vec3(
        a_unit_pos.x * c + a_unit_pos.z * s,
        a_unit_pos.y,
        -a_unit_pos.x * s + a_unit_pos.z * c
    );
    vec3 world_p = u_planet_center + world_n * u_radius;

    v_local_dir = a_unit_pos;
    v_world_normal = world_n;
    v_world_pos = world_p;
    gl_Position = u_view_proj * vec4(world_p, 1.0);
}
"#;

const EARTH_FRAG_SRC: &str = r#"#version 330 core
in vec3 v_local_dir;
in vec3 v_world_normal;
in vec3 v_world_pos;

uniform vec3 u_camera_pos;
uniform vec3 u_sun_dir;
uniform float u_time_s;
uniform float u_rotation_rad;
uniform float u_atmo_strength;

out vec4 frag_color;

// --- Fast 3D Simplex Noise (Ashima / Gustavson) — isotropic, zero UV seams ---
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

// Continental elevation in [-1, 1]; > 0 is land, <= 0 is ocean
float planet_elevation(vec3 p) {
    vec3 warp = vec3(
        fbm3(p * 1.45 + vec3(2.1, -1.3, 0.7)),
        fbm3(p * 1.45 + vec3(-3.4, 2.5, -1.8)),
        fbm3(p * 1.45 + vec3(0.9, 3.2, 4.1))
    );
    float base = fbm5(p * 1.85 + warp * 0.42);
    float ridge = ridged3(p * 4.4 + warp * 0.25);
    // Slight continental shelf boost & tectonic chains
    float elev = base + 0.24 * (ridge - 0.42) - 0.06;
    return elev;
}

// Animated domain-warped swirling cloud layer
float cloud_field(vec3 p, float time_s) {
    float drift = time_s * 0.0042;
    float cd = cos(drift);
    float sd = sin(drift);
    vec3 cp = vec3(p.x * cd + p.z * sd, p.y, -p.x * sd + p.z * cd);

    // Latitude trade-wind zonal shear + cyclonic domain warp
    float shear = sin(cp.y * 5.5) * 0.14;
    vec3 q = vec3(cp.x * cos(shear) + cp.z * sin(shear), cp.y, -cp.x * sin(shear) + cp.z * cos(shear));

    vec3 swirl = vec3(
        fbm3(q * 2.2 + vec3(0.0, 1.7, 3.4)),
        fbm3(q * 2.2 + vec3(4.2, -2.1, 0.8)),
        fbm3(q * 2.2 + vec3(-2.6, 3.5, -1.9))
    );
    float c_fbm = fbm5(q * 2.95 + swirl * 0.78);
    // Boost equatorial ITCZ & mid-latitude storm tracks slightly
    float lat_belt = 0.06 * exp(-pow(abs(p.y) - 0.52, 2.0) * 18.0)
                   + 0.05 * exp(-p.y * p.y * 28.0);
    float density = smoothstep(0.04, 0.52, c_fbm + lat_belt);
    // Fine wispy filaments
    float wisp = snoise(q * 11.5 + swirl * 1.4) * 0.16;
    return clamp(density + wisp * density, 0.0, 1.0);
}

vec3 aces_tonemap(vec3 x) {
    const float a = 2.51;
    const float b = 0.03;
    const float c = 2.43;
    const float d = 0.59;
    const float e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0);
}

void main() {
    vec3 local_n = normalize(v_local_dir);
    vec3 world_n = normalize(v_world_normal);
    vec3 view_dir = normalize(u_camera_pos - v_world_pos);
    vec3 sun_dir = normalize(u_sun_dir);

    float ndotl = dot(world_n, sun_dir);
    float ndotv = max(dot(world_n, view_dir), 0.0);

    // 1. Procedural Elevation & Coastlines
    float elev = planet_elevation(local_n);
    float land_mask = smoothstep(-0.008, 0.014, elev);
    float abs_lat = abs(local_n.y);

    // Polar ice caps smoothly blended by abs(local_n.y)
    float ice_noise = fbm3(local_n * 5.2 + vec3(4.1, -1.7, 2.3)) * 0.085;
    float polar_ice = smoothstep(0.76, 0.87, abs_lat + ice_noise + max(elev, 0.0) * 0.16);

    // 2. Deep Bathymetric Ocean Palette
    float shelf = smoothstep(-0.18, 0.005, elev);
    float shallow_reef = smoothstep(-0.045, 0.005, elev);
    vec3 deep_ocean = vec3(0.006, 0.032, 0.115);
    vec3 mid_ocean  = vec3(0.012, 0.095, 0.255);
    vec3 coastal    = vec3(0.045, 0.340, 0.430);
    vec3 ocean_col  = mix(deep_ocean, mid_ocean, shelf);
    ocean_col = mix(ocean_col, coastal, shallow_reef * 0.78);

    // 3. Terrestrial Biomes (deserts, rainforests, temperate forests, tundra, alpine peaks)
    float moisture = clamp(fbm3(local_n * 2.65 + vec3(9.4, -5.2, 3.8)) * 0.55 + 0.52, 0.0, 1.0);
    float detail_n = snoise(local_n * 24.0) * 0.08;

    // Subtropical desert belt around |lat| = 0.22..0.50 (Sahara / Arabian / Outback)
    float desert_lat = exp(-pow((abs_lat - 0.33) / 0.19, 2.0));
    float aridity = clamp(desert_lat * (1.15 - moisture * 0.95) + (0.38 - moisture) * 0.55, 0.0, 1.0);

    vec3 rainforest = vec3(0.045, 0.165, 0.055);
    vec3 temperate  = vec3(0.115, 0.245, 0.088);
    vec3 savanna    = vec3(0.320, 0.330, 0.165);
    vec3 desert_lo  = vec3(0.680, 0.540, 0.355);
    vec3 desert_hi  = vec3(0.560, 0.390, 0.235);
    vec3 tundra     = vec3(0.245, 0.275, 0.215);
    vec3 rock_col   = vec3(0.325, 0.305, 0.285);
    vec3 snow_col   = vec3(0.880, 0.925, 0.965);

    vec3 green_col = mix(rainforest, temperate, smoothstep(0.14, 0.48, abs_lat));
    green_col = mix(green_col, savanna, smoothstep(0.55, 0.28, moisture));
    vec3 desert_col = mix(desert_lo, desert_hi, clamp(0.5 + detail_n * 3.0, 0.0, 1.0));
    vec3 land_col = mix(green_col, desert_col, smoothstep(0.28, 0.68, aridity));
    land_col = mix(land_col, tundra, smoothstep(0.56, 0.74, abs_lat));

    // Mountain rock and alpine snowcaps
    float mtn_rock = smoothstep(0.16, 0.34, elev + detail_n * 0.3);
    float mtn_snow = smoothstep(0.29, 0.46, elev + abs_lat * 0.14 + detail_n * 0.25);
    land_col = mix(land_col, rock_col, mtn_rock * 0.85);
    land_col = mix(land_col, snow_col, mtn_snow);
    land_col *= (1.0 + detail_n * 0.9);

    vec3 surface_albedo = mix(ocean_col, land_col, land_mask);
    surface_albedo = mix(surface_albedo, snow_col, polar_ice);

    // 4. Subtle Terrain Relief Normal Perturbation on Mountain Chains
    vec3 t_up = abs(local_n.y) < 0.95 ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0);
    vec3 t_u = normalize(cross(t_up, local_n));
    vec3 t_v = cross(local_n, t_u);

    vec3 shaded_n = world_n;
    if (land_mask > 0.05 && ndotl > -0.15) {
        float eps = 0.0045;
        float e_u = snoise((local_n + t_u * eps) * 14.0);
        float e_v = snoise((local_n + t_v * eps) * 14.0);
        float e_0 = snoise(local_n * 14.0);
        float bump_amp = land_mask * (1.0 - polar_ice * 0.7) * (0.14 + 0.45 * smoothstep(0.08, 0.32, elev));
        vec3 local_bumped = normalize(local_n - (t_u * (e_u - e_0) + t_v * (e_v - e_0)) * (bump_amp / eps * 0.0035));
        float cr = cos(u_rotation_rad);
        float sr = sin(u_rotation_rad);
        shaded_n = normalize(vec3(
            local_bumped.x * cr + local_bumped.z * sr,
            local_bumped.y,
            -local_bumped.x * sr + local_bumped.z * cr
        ));
    }

    // 5. Animated Clouds + Parallax Cloud Shadows onto Surface
    float clouds = u_atmo_strength * cloud_field(local_n, u_time_s);

    // Transform sun_dir into body-fixed local space to offset cloud shadow properly
    float cr_inv = cos(-u_rotation_rad);
    float sr_inv = sin(-u_rotation_rad);
    vec3 local_sun = vec3(
        sun_dir.x * cr_inv + sun_dir.z * sr_inv,
        sun_dir.y,
        -sun_dir.x * sr_inv + sun_dir.z * cr_inv
    );
    vec3 sun_tangent = local_sun - local_n * dot(local_sun, local_n);
    float cloud_shadow = 0.0;
    if (u_atmo_strength > 0.5 && ndotl > -0.05) {
        float c_sh = cloud_field(normalize(local_n + sun_tangent * 0.0095), u_time_s);
        cloud_shadow = c_sh * smoothstep(-0.02, 0.25, ndotl) * 0.46;
    }

    // 6. Day / Night Terminator Lighting + Twilight Band
    float ndotl_bump = max(dot(shaded_n, sun_dir), 0.0);
    float soft_day = smoothstep(-0.14, 0.18, ndotl);
    float twilight = exp(-pow((ndotl + 0.015) / 0.135, 2.0)) * u_atmo_strength;

    vec3 sun_tint = mix(vec3(1.0, 0.96, 0.90), vec3(1.0, 0.46, 0.16), twilight * 0.85);
    vec3 direct_surface = surface_albedo * (ndotl_bump * 1.28 * soft_day) * sun_tint * (1.0 - cloud_shadow);
    // Subtle dark-side ambient so unlit continents are barely discernible against space
    vec3 ambient_surface = surface_albedo * vec3(0.012, 0.016, 0.028);

    // 7. Ocean Specular Sun-Glint (GGX + Schlick Fresnel, strictly ocean-masked!)
    float ocean_mask = (1.0 - land_mask) * (1.0 - polar_ice);
    vec3 half_v = normalize(sun_dir + view_dir);
    float ndoth = max(dot(world_n, half_v), 0.0);
    float vdoth = max(dot(view_dir, half_v), 0.0);
    float wave_rough = 0.19 + 0.06 * snoise(local_n * 38.0 + vec3(u_time_s * 0.03));
    float a2 = wave_rough * wave_rough;
    float denom = ndoth * ndoth * (a2 - 1.0) + 1.0;
    float ggx_d = a2 / (3.14159265 * denom * denom + 1e-5);
    float fresnel = 0.03 + 0.97 * pow(1.0 - vdoth, 5.0);
    float broad_glint = pow(ndoth, 28.0) * 0.45;
    float glint_intensity = (ggx_d * fresnel * 0.55 + broad_glint) * smoothstep(-0.02, 0.15, ndotl);
    vec3 ocean_glint = sun_tint * glint_intensity * ocean_mask * (1.0 - clouds * 0.88) * (1.0 - cloud_shadow);

    vec3 lit_surface = ambient_surface + direct_surface + ocean_glint;

    // 8. Night-Side Glowing City Light Networks (strictly habitable lowland/coastal continents!)
    float night_mask = smoothstep(0.06, -0.18, ndotl);
    vec3 city_glow = vec3(0.0);
    if (night_mask > 0.005 && land_mask > 0.25 && polar_ice < 0.5) {
        float habitable = land_mask
                        * (1.0 - polar_ice)
                        * smoothstep(0.72, 0.42, abs_lat)
                        * smoothstep(0.28, 0.04, elev)
                        * (1.0 - smoothstep(0.55, 0.85, aridity) * 0.72);
        // Stronger urban clustering near coastlines
        float coast_bias = 0.55 + 0.75 * smoothstep(0.12, 0.0, elev);
        float metro_region = smoothstep(0.08, 0.52, fbm3(local_n * 7.2 + vec3(-3.1, 2.4, 5.8)));
        float urban_grid = pow(max(snoise(local_n * 34.0 + vec3(1.2, -4.5, 2.7)), 0.0), 2.2);
        float fine_sparks = pow(max(snoise(local_n * 88.0 - vec3(2.3, 1.9, -3.4)), 0.0), 2.8);
        float city_density = habitable * coast_bias * metro_region * (urban_grid * 1.15 + fine_sparks * 1.75);

        vec3 city_col = mix(vec3(1.0, 0.64, 0.22), vec3(1.0, 0.88, 0.58), clamp(fine_sparks * 1.8, 0.0, 1.0));
        // Clouds diffuse and partially occlude city lights below
        city_glow = city_col * city_density * night_mask * (1.0 - clouds * 0.74) * 1.65;
    }

    // 9. Composite Animated Cloud Layer
    float cloud_lit = smoothstep(-0.18, 0.88, ndotl);
    vec3 cloud_albedo = mix(vec3(0.95, 0.97, 1.0), vec3(1.0, 0.54, 0.26), twilight * 0.82);
    vec3 cloud_col = cloud_albedo * (0.015 + 1.12 * cloud_lit);
    // Faint warm glow scattered inside clouds right above major cities at night
    cloud_col += city_glow * 0.14;

    vec3 composite = mix(lit_surface + city_glow, cloud_col, clouds * 0.93);

    // 10. Atmospheric Aerial Perspective (Rayleigh horizon/limb scattering on surface)
    float fresnel_limb = pow(1.0 - ndotv, 3.1);
    float day_haze = smoothstep(-0.18, 0.28, ndotl);
    vec3 rayleigh_haze = mix(vec3(0.18, 0.48, 0.96), vec3(0.92, 0.40, 0.14), twilight * 0.72);
    float haze_amt = u_atmo_strength * day_haze * (0.06 + 0.62 * fresnel_limb);
    composite = mix(composite, rayleigh_haze * (0.75 + 0.55 * fresnel_limb), clamp(haze_amt, 0.0, 0.82));

    // Crisp luminous blue Fresnel rim along sunlit horizon
    composite += rayleigh_haze * pow(1.0 - ndotv, 5.0) * day_haze * u_atmo_strength * 0.52;

    // Filmic tone-mapping
    vec3 final_rgb = aces_tonemap(composite * 1.08);
    frag_color = vec4(final_rgb, 1.0);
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

const ATMO_FRAG_SRC: &str = r#"#version 330 core
in vec3 v_world_pos;

uniform vec3 u_camera_pos;
uniform vec3 u_planet_center;
uniform float u_radius;
uniform float u_atmo_radius;
uniform vec3 u_sun_dir;
uniform float u_altitude_norm;

out vec4 frag_color;

void main() {
    // Normalize everything by planet radius so scattering is 100% scale-invariant (meters in Flight, km in Map)
    float inv_r = 1.0 / max(u_radius, 1e-3);
    vec3 ro = (u_camera_pos - u_planet_center) * inv_r;
    vec3 to_frag = (v_world_pos - u_camera_pos) * inv_r;
    float t_back = length(to_frag);
    if (t_back <= 1e-6) discard;
    vec3 rd = to_frag / t_back;

    float r_a = max(u_atmo_radius * inv_r, 1.005);
    float h_top = r_a - 1.0;

    // Numerically stable ray-sphere intersection with outer atmosphere shell (zero catastrophic cancellation)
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

    const int STEPS = 8;
    float dt = (t1 - t0) / float(STEPS);
    // Normalize optical path by max grazing chord length (2 * sqrt(2 * h_top))
    float max_chord = max(2.0 * sqrt(2.0 * h_top), 1e-4);
    float step_w = dt / max_chord;

    vec3 rayleigh_acc = vec3(0.0);
    vec3 mie_acc = vec3(0.0);
    float airglow_acc = 0.0;

    for (int i = 0; i < STEPS; ++i) {
        float t = t0 + (float(i) + 0.5) * dt;
        vec3 p = ro + rd * t;
        float rp = length(p);
        float h_frac = clamp((rp - 1.0) / h_top, 0.0, 1.0);

        // Exponential density tapering cleanly to 0 at top of shell (zero hard outer edge)
        float edge_fade = (1.0 - h_frac) * (1.0 - h_frac);
        float dens_r = exp(-h_frac * 4.6) * edge_fade;
        float dens_m = exp(-h_frac * 8.8) * edge_fade;

        vec3 up_p = p / max(rp, 1e-5);
        float sun_dot = dot(up_p, sun_dir);

        // Smooth planet shadow cylinder check
        float proj_sun = dot(p, sun_dir);
        float perp_sun = length(p - sun_dir * proj_sun);
        float shadow_cyl = smoothstep(0.978, 1.006, perp_sun);
        float shadow = mix(shadow_cyl, 1.0, smoothstep(-0.08, 0.06, sun_dot));

        // Rayleigh transmittance along sunlight path (produces warm orange-red sunset across terminator!)
        float sun_airmass = 1.0 / max(sun_dot + 0.16, 0.045);
        vec3 sun_trans = exp(-vec3(0.20, 0.46, 0.96) * clamp(sun_airmass * 0.20 * exp(-h_frac * 3.2), 0.0, 5.2));

        rayleigh_acc += dens_r * sun_trans * shadow * step_w;
        mie_acc += dens_m * sun_trans * shadow * step_w;

        // Subtle thin upper-atmosphere oxygen airglow band on the night limb
        float glow_layer = exp(-pow((h_frac - 0.24) / 0.14, 2.0));
        airglow_acc += glow_layer * (1.0 - shadow) * step_w;
    }

    vec3 col = rayleigh_acc * vec3(0.20, 0.58, 1.00) * phase_r * 2.15
             + mie_acc * vec3(1.00, 0.84, 0.62) * phase_m * 0.12
             + vec3(0.06, 0.22, 0.26) * airglow_acc * 0.16;

    // When camera is deep inside the atmosphere on the launchpad, avoid double-brightening the sky dome
    float cam_dist = length(ro);
    float inside_fade = mix(smoothstep(0.04, 0.38, u_altitude_norm), 1.0, smoothstep(r_a * 0.985, r_a * 1.01, cam_dist));
    col *= inside_fade;

    // Soft highlight compression so limb glows crisply without flat white clipping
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
    rotation_rad: Option<glow::UniformLocation>,
    camera_pos: Option<glow::UniformLocation>,
    sun_dir: Option<glow::UniformLocation>,
    time_s: Option<glow::UniformLocation>,
    atmo_strength: Option<glow::UniformLocation>,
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

/// GPU-cached procedural 3D Earth, Rayleigh/Mie atmospheric limb shell, sky dome, and starfield.
/// Uploads sphere & starfield buffers ONCE at startup for maximum FPS (1 draw call each).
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

    atmo_program: glow::Program,
    atmo_uniforms: AtmoUniforms,

    sphere_vao: glow::VertexArray,
    sphere_vbo: glow::Buffer,
    sphere_ebo: glow::Buffer,
    sphere_index_count: i32,
}

impl PlanetGfx {
    pub fn new(gl: &glow::Context) -> Result<Self, String> {
        unsafe {
            let sky_program = super::compile_program(gl, SKY_VERT_SRC, SKY_FRAG_SRC)?;
            let star_program = super::compile_program(gl, STAR_VERT_SRC, STAR_FRAG_SRC)?;
            let earth_program = super::compile_program(gl, EARTH_VERT_SRC, EARTH_FRAG_SRC)?;
            let atmo_program = super::compile_program(gl, ATMO_VERT_SRC, ATMO_FRAG_SRC)?;

            let sky_uniforms = SkyUniforms {
                inv_vp_centered: gl.get_uniform_location(sky_program, "u_inv_vp_centered"),
                sun_dir: gl.get_uniform_location(sky_program, "u_sun_dir"),
                local_up: gl.get_uniform_location(sky_program, "u_local_up"),
                altitude_norm: gl.get_uniform_location(sky_program, "u_altitude_norm"),
                planet_enabled: gl.get_uniform_location(sky_program, "u_planet_enabled"),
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
                rotation_rad: gl.get_uniform_location(earth_program, "u_rotation_rad"),
                camera_pos: gl.get_uniform_location(earth_program, "u_camera_pos"),
                sun_dir: gl.get_uniform_location(earth_program, "u_sun_dir"),
                time_s: gl.get_uniform_location(earth_program, "u_time_s"),
                atmo_strength: gl.get_uniform_location(earth_program, "u_atmo_strength"),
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

            // 1. Empty VAO for fullscreen sky dome triangle
            let sky_vao = gl.create_vertex_array().map_err(|e| e.to_string())?;

            // 2. Static high-tessellation unit sphere VAO/VBO/EBO (128x64 = 16,384 tris, built ONCE)
            let (sphere_verts, sphere_indices) = build_unit_sphere(128, 64);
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

            // 3. Static 3,200-star GPU starfield VAO/VBO (built ONCE)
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
                atmo_program,
                atmo_uniforms,
                sphere_vao,
                sphere_vbo,
                sphere_ebo,
                sphere_index_count: sphere_indices.len() as i32,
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
            gl.bind_vertex_array(Some(self.sky_vao));
            gl.draw_arrays(glow::TRIANGLES, 0, 3);

            // 2. Multi-magnitude spectral GPU starfield (1 draw call, GL_POINTS)
            if planet.draw_stars {
                // Stars shine brightly in space and also appear on the launchpad at night!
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

    /// Render the photorealistic procedural 3D Earth in a single indexed draw call.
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

            gl.use_program(Some(self.earth_program));
            if let Some(loc) = &self.earth_uniforms.view_proj {
                gl.uniform_matrix_4_f32_slice(Some(loc), false, &vp);
            }
            if let Some(loc) = &self.earth_uniforms.planet_center {
                gl.uniform_3_f32(Some(loc), planet.center.x, planet.center.y, planet.center.z);
            }
            if let Some(loc) = &self.earth_uniforms.radius {
                gl.uniform_1_f32(Some(loc), planet.radius);
            }
            if let Some(loc) = &self.earth_uniforms.rotation_rad {
                gl.uniform_1_f32(Some(loc), planet.rotation_rad);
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
            gl.disable(glow::CULL_FACE);
        }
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
            // Render back faces of the atmosphere shell so ray-sphere optical depth works cleanly
            // from both orbit (outside shell) and ascent (inside shell), while solid planet & rocket
            // occlude fragments behind them via hardware depth test!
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
            gl.delete_program(self.atmo_program);
            gl.delete_vertex_array(self.sky_vao);
            gl.delete_vertex_array(self.star_vao);
            gl.delete_buffer(self.star_vbo);
            gl.delete_vertex_array(self.sphere_vao);
            gl.delete_buffer(self.sphere_vbo);
            gl.delete_buffer(self.sphere_ebo);
        }
    }
}

#[inline]
fn safe_sun_dir(dir: Vec3) -> Vec3 {
    dir.try_normalize()
        .unwrap_or_else(|| Vec3::new(0.75, 0.35, 0.56).normalize())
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

    // Tilted galactic basis matching the sky dome Milky Way band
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
            // Concentrated galactic band stars
            let lon = TAU * next_f32();
            // Approximate Gaussian latitude via sum of 3 uniforms
            let lat = (next_f32() + next_f32() + next_f32() - 1.5) * 0.24;
            let cl = lat.cos();
            (gal_u * (cl * lon.cos()) + gal_v * (cl * lon.sin()) + gal_n * lat.sin()).normalize()
        };

        // Power-law magnitude distribution: many faint crisp stars, occasional bright navigation stars
        let u_mag = next_f32();
        let mag = if u_mag > 0.965 {
            0.78 + next_f32() * 0.42
        } else if u_mag > 0.82 {
            0.42 + next_f32() * 0.36
        } else {
            0.12 + next_f32().powf(1.8) * 0.34
        };

        // Realistic O/B/A/F/G/K/M spectral blackbody colors
        let spec = next_f32();
        let rgb = if spec < 0.14 {
            [0.66, 0.80, 1.00] // O/B blue-white
        } else if spec < 0.38 {
            [0.90, 0.94, 1.00] // A crisp white
        } else if spec < 0.62 {
            [1.00, 0.97, 0.90] // F warm white
        } else if spec < 0.80 {
            [1.00, 0.90, 0.74] // G solar yellow-white
        } else if spec < 0.93 {
            [1.00, 0.76, 0.50] // K orange-gold
        } else {
            [1.00, 0.56, 0.38] // M red-orange giant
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
