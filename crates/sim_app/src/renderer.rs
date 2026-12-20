#[path = "frame_stats.rs"]
pub(crate) mod frame_stats;
use frame_stats::PassTimers;

#[path = "planet_gfx.rs"]
pub mod planet_gfx;
#[path = "post_fx.rs"]
mod post_fx;

pub use crate::instanced_gfx::PlasmaRenderParams;
pub use planet_gfx::{PlanetGfx, PlanetRenderParams};

/// Reduce only true periods before conversion to GPU precision. This is
/// deterministic on pause, seek and load, with no mutable epoch to restore.
pub(crate) fn phase(seconds: f64, radians_per_s: f64) -> f32 {
    (seconds * radians_per_s).rem_euclid(std::f64::consts::TAU) as f32
}

/// CPU oscillators share a 0.01 rad/s fundamental (including secondary
/// harmonics). Non-periodic displacements must use the actual MET instead.
pub(crate) fn oscillator_time(seconds: f64) -> f32 {
    seconds.rem_euclid(std::f64::consts::TAU * 100.) as f32
}

use crate::instanced_gfx::{build_reserved_mesh, InstancedLightEnv, InstancedPartGfx};
use crate::particles_gfx::{ParticleGfx, ParticleRenderEnv};
use crate::scene::part_meshes::get_or_build_scaled_part_mesh;
use crate::scene::{
    parse_scaled_part_mesh_key, resolve_part_mesh_key, LineVertex, MeshVertex, SceneGeometry,
};
use sim_data::GameCatalog;
use glam::{Mat4, Vec3};
use glow::HasContext;
use post_fx::PostFxPipeline;
use std::cell::Cell;
use std::mem::size_of;

const SHADOW_MAP_SIZE: i32 = 2048;
/// Abandoned resized-tank meshes tolerated on the GPU (~0.3 MB each) before they are evicted.
const MAX_STALE_SCALED_MESHES: usize = 64;

const SHADOW_VERT_SRC: &str = r#"#version 330 core
layout (location = 0) in vec3 a_pos;
layout (location = 1) in vec3 a_normal;
layout (location = 2) in vec4 a_color;

uniform mat4 u_light_vp;

void main() {
    gl_Position = u_light_vp * vec4(a_pos, 1.0);
}
"#;

const SHADOW_FRAG_SRC: &str = r#"#version 330 core
void main() {
    // Depth-only pass writes hardware gl_FragDepth automatically
}
"#;

const SOLID_VERT_SRC: &str = r#"#version 330 core
layout (location = 0) in vec3 a_pos;
layout (location = 1) in vec3 a_normal;
layout (location = 2) in vec4 a_color;

uniform mat4 u_view_proj;
uniform mat4 u_light_vp;
uniform vec3 u_camera_pos;
uniform vec3 u_detail_origin;

out vec3 v_world_pos;
out vec3 v_local_pos;
out vec3 v_normal;
out vec3 v_albedo;
flat out int v_mat_id;
out float v_emissive;
out vec3 v_view_dir;
out vec4 v_light_space_pos;

void main() {
    v_world_pos = a_pos;
    v_local_pos = a_pos - u_detail_origin;
    v_normal = a_normal;
    v_albedo = a_color.rgb;
    int mid = clamp(int(floor(a_color.a * 0.5 + 0.0001)), 0, 15);
    // Negative alpha is reserved for wind-space trajectories. The normal
    // attribute carries azimuth, distance along the path and convection phase.
    v_mat_id = a_color.a < 0.0 ? -1 : mid;
    v_emissive = clamp(a_color.a - 2.0 * float(mid), 0.0, 1.0);
    if (a_color.a <= -2.0) {
        v_mat_id = -2;
        v_local_pos.x = max(0.0,length(a_normal)-1.0);
        v_normal = normalize(a_normal);
        v_emissive = -a_color.a - 2.0;
    }
    v_view_dir = u_camera_pos - a_pos;
    v_light_space_pos = u_light_vp * vec4(a_pos, 1.0);
    gl_Position = u_view_proj * vec4(a_pos, 1.0);
}
"#;

const SOLID_FRAG_SRC: &str = r#"#version 330 core
in vec3 v_world_pos;
in vec3 v_local_pos;
in vec3 v_normal;
in vec3 v_albedo;
flat in int v_mat_id;
in float v_emissive;
in vec3 v_view_dir;
in vec4 v_light_space_pos;

uniform vec3 u_sun_dir;
uniform vec3 u_earth_up;
uniform float u_earthshine_strength;
uniform float u_space_blend; // -1.0 = VAB Hangar interior, 0.0 = low atmosphere, 1.0 = orbital space
uniform vec3 u_planet_bounce;
uniform float u_sun_vis;
uniform float u_engine_throttle;
uniform vec3 u_spot_pos[4];
uniform vec3 u_spot_dir[4];
uniform vec3 u_spot_color;
uniform int u_spot_count;
uniform vec3 u_engine_light_pos;
uniform vec3 u_engine_light_col;
uniform float u_additive_mode;
uniform float u_hdr_enabled;
uniform float u_shadow_enabled;
uniform vec2 u_time_s;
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

// Wrap the two rows separately so interpolation across the seam is C1.
float jet_noise(vec2 p, float period) {
    vec2 i = floor(p);
    vec2 f = fract(p);
    f = f * f * (3.0 - 2.0 * f);
    vec2 lo = vec2(i.x, mod(i.y, period));
    vec2 hi = vec2(i.x, mod(i.y + 1.0, period));
    return mix(mix(hash21(lo), hash21(lo + vec2(1.,0.)), f.x),
               mix(hash21(hi), hash21(hi + vec2(1.,0.)), f.x), f.y);
}

// Analytic Procedural IBL Environment Reflection along R = reflect(-V, N)
vec3 sample_env_ibl(vec3 r_dir, float roughness, vec3 sun_dir, vec3 up_dir, float space_blend, vec3 planet_bounce, float sun_vis) {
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
        // Atmospheric daylight sky + crisp horizon + neutral-warm ground bounce (NEVER saturated ocean blue!)
        vec3 sky_tint = mix(vec3(0.28, 0.48, 0.80), planet_bounce * 0.65 + vec3(0.22), 0.35);
        vec3 atmo_zenith  = sky_tint * (0.12 + 0.88 * sun_lit);
        vec3 atmo_horizon = mix(vec3(0.76, 0.82, 0.90), planet_bounce * 0.55 + vec3(0.45), 0.35) * (0.10 + 0.90 * sun_lit);
        vec3 atmo_ground  = mix(vec3(0.26, 0.27, 0.25), planet_bounce * 0.35 + vec3(0.16), 0.40) * (0.14 + 0.86 * sun_lit);
        float h_band = exp(-abs(r_up) * mix(11.0, 2.4, blur));
        atmo_env = mix(atmo_ground, atmo_zenith, smoothstep(-0.08 - blur * 0.2, 0.12 + blur * 0.25, r_up));
        atmo_env = mix(atmo_env, atmo_horizon, h_band * (0.82 - blur * 0.28));
    }

    vec3 orbit_env = vec3(0.0);
    if (sp > 0.001) {
        vec3 space_sky = vec3(0.010, 0.014, 0.024);
        float cloud_swirl = smoothstep(0.35, 0.75, 0.5 + 0.5 * sin(r_dir.x * 5.2 + r_dir.z * 3.8));
        vec3 p_dark = planet_bounce * 0.18;
        vec3 p_lit = planet_bounce * 1.08;
        vec3 p_cloud = mix(p_lit, vec3(0.86, 0.89, 0.94), 0.42);
        vec3 hemi_base = mix(p_dark, p_lit, sun_lit);
        vec3 earth_hemi = mix(hemi_base, p_cloud * (0.18 + 0.82 * sun_lit), cloud_swirl * (0.34 * (1.0 - blur * 0.6)));
        float limb_glow = exp(-abs(r_up + 0.16) * mix(12.0, 3.0, blur)) * (0.20 + 0.80 * sun_lit);
        orbit_env = mix(earth_hemi, space_sky, smoothstep(-0.22 - blur * 0.22, 0.04 + blur * 0.22, r_up));
        orbit_env += (planet_bounce * 1.25 + vec3(0.10)) * limb_glow * (0.72 - blur * 0.32);
    }

    vec3 env = mix(atmo_env, orbit_env, sp);
    float sun_exp = mix(110.0, 10.0, blur);
    env += vec3(1.85, 1.72, 1.54) * pow(r_sun, sun_exp) * mix(1.35, 0.18, blur) * sun_vis;
    return env;
}

// Fast analytical hemisphere diffuse IBL tinted by dynamic u_planet_bounce
vec3 sample_env_diffuse_hemi(vec3 n_dir, vec3 sun_dir, vec3 up_dir, float space_blend, vec3 planet_bounce) {
    float n_up = dot(n_dir, up_dir);
    float t_up = smoothstep(-0.55, 0.65, n_up);
    if (space_blend < -0.5) {
        vec3 floor_col = vec3(0.28, 0.29, 0.31);
        vec3 ceil_col  = vec3(0.56, 0.61, 0.68);
        return mix(floor_col, ceil_col, t_up);
    }
    float sp = clamp(space_blend, 0.0, 1.0);
    float sun_lit = smoothstep(-0.22, 0.45, dot(up_dir, sun_dir));
    vec3 atmo_g = mix(vec3(0.28, 0.29, 0.27), planet_bounce * 0.36 + vec3(0.16), 0.38) * (0.14 + 0.86 * sun_lit);
    vec3 atmo_s = mix(vec3(0.50, 0.60, 0.76), planet_bounce * 0.55 + vec3(0.32), 0.35) * (0.12 + 0.88 * sun_lit);
    vec3 atmo_d = mix(atmo_g, atmo_s, t_up);

    vec3 earth_d = mix(planet_bounce * 0.16, planet_bounce * 1.02, sun_lit);
    vec3 space_d = vec3(0.012, 0.016, 0.026);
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
    float panel_var = (hash21(cell_id) - 0.5) * mix(0.016, 0.042, metallic);
    float grain = mix(micro, brush, metallic) + panel_var;

    return vec4(seam, rivets, grain, bevel);
}

// Interleaved gradient noise for rotated Vogel-disk PCF
float ign_noise(vec2 frag_xy) {
    return fract(52.9829189 * fract(dot(frag_xy, vec2(0.06711056, 0.00583715))));
}

// 9-tap rotated Vogel-disk PCF shadow sampling with tight normal-slope bias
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
    float bias = max(0.00018, 0.00045 * (1.0 - ndotl));

    vec2 texel = 1.0 / vec2(textureSize(u_shadow_map, 0));
    float rot = ign_noise(gl_FragCoord.xy) * 6.2831853;
    float ca = cos(rot);
    float sa = sin(rot);
    mat2 rot_m = mat2(ca, -sa, sa, ca);

    const float GOLDEN_ANGLE = 2.39996323;
    float radius = 1.65;
    float shadow = 0.0;
    for (int i = 0; i < 9; ++i) {
        float r = sqrt((float(i) + 0.5) / 9.0) * radius;
        float theta = float(i) * GOLDEN_ANGLE;
        vec2 off = rot_m * (vec2(cos(theta), sin(theta)) * r) * texel;
        float pcf_depth = texture(u_shadow_map, proj.xy + off).r;
        shadow += (proj.z - bias <= pcf_depth) ? 1.0 : 0.0;
    }
    shadow /= 9.0;

    vec2 edge_d = min(proj.xy, vec2(1.0) - proj.xy);
    float edge_fade = smoothstep(0.0, 0.06, min(edge_d.x, edge_d.y));
    return mix(1.0, shadow, edge_fade);
}

void main() {
    if (u_additive_mode > 0.5 && v_mat_id == -2) {
        // Optical thickness of a cylindrical jet seen from this angle.
        // Interpolate at each bell instead of anchoring noise to world Y.
        float axial = clamp(v_emissive,0.0,1.0);
        vec3 n = normalize(v_normal + vec3(1e-7));
        vec3 view = normalize(v_view_dir + vec3(1e-7));
        float chord = abs(dot(n,view));
        float phase = v_local_pos.x;
        float shock = max(0.0,-sin(6.2831853 * phase));
        float t = u_time_s.y;
        vec2 st = vec2(dot(n,vec3(3.43,2.14,-2.69)) + dot(v_world_pos, vec3(0.07,0.04,-0.05)),
                       8.0*axial - t);
        float roll = jet_noise(st,160.0);
        float wisp = jet_noise(st*vec2(2.4,1.7)+roll*1.7,272.0);
        float eddy = (roll*0.68 + wisp*0.32 - 0.5);
        float radial = clamp(chord + eddy * (0.18 + 1.05*axial),0.0,1.0);
        float skin = smoothstep(0.05,0.86,radial);
        float core = smoothstep(0.76,1.0,radial);
        float hot = core * (0.56 + 0.85*shock*shock) * (1.0 - smoothstep(0.03,0.62,axial));
        vec3 gas = v_albedo * (0.52 * skin + 0.42 * core);
        gas += mix(v_albedo, vec3(max(v_albedo.r,v_albedo.b)), 0.58) * hot;
        float feather = 1.0 - smoothstep(0.55,1.0,axial);
        float light = max(0.0, 0.90 + eddy * (0.46 + 2.4*axial));
        frag_color = vec4(gas * light * feather, mix(0.45,0.63,u_hdr_enabled));
        return;
    }
    if (u_additive_mode > 0.5 && v_mat_id == -1) {
        float a = v_normal.x;
        float d = v_normal.y;
        float phase = v_normal.z;
        float eddy = sin(6.0*a + d*14.0 - phase*0.78) * 0.7
                   + sin(3.0*a - d*23.0 + phase*0.86);
        float lane = sin(17.0*a + eddy + d*6.0);
        float streak = sin(39.0*a + 3.0*eddy - d*11.0 + phase*0.57);
        float coherent = 0.5 + 0.5*sin(9.0*a + d*28.0 - phase*1.9 + eddy);
        float density = mix(1.0,0.14 + 0.84*coherent*coherent + 0.4*max(0.0,lane)
                        + 0.24*max(0.0,streak),smoothstep(0.06,0.42,d));
        frag_color = vec4(v_albedo * density * mix(0.9,1.6,u_hdr_enabled), 0.85);
        return;
    }
    vec3 n = normalize(v_normal);
    vec3 view_vec = v_view_dir;
    float cam_dist = length(view_vec);
    vec3 v = view_vec / max(cam_dist, 1e-5);

    if (u_additive_mode > 0.5) {
        float ndotv = abs(dot(n, v));
        float rim = pow(1.0 - ndotv, 1.45);
        float core = pow(ndotv, 1.12);

        float shimmer_wave = sin(v_world_pos.y * 5.2 + u_time_s.x * 38.0) * 0.5 + 0.5;
        float shimmer_fine = sin(v_world_pos.y * 13.5 - u_time_s.x * 62.0 + v_world_pos.x * 4.0) * 0.5 + 0.5;
        float shimmer = mix(0.90, 1.16, shimmer_wave * 0.65 + shimmer_fine * 0.35);

        float base_glow = mix(0.28, 1.15, rim * 0.58 + core * 0.62);
        float hdr_boost = mix(1.0, mix(1.45, 3.20, core), u_hdr_enabled);
        vec3 col = v_albedo * base_glow * shimmer * hdr_boost;
        frag_color = vec4(col, 0.88);
        return;
    }

    vec3 l = normalize(u_sun_dir);
    vec3 up_dir = normalize(u_earth_up);
    vec3 albedo = v_albedo;
    int mat_id = v_mat_id;
    float emissive = v_emissive;

    // 15-Material Aerospace PBR Lookup Table (metallic, base_roughness)
    float metallic = 0.08;
    float roughness = 0.50;
    if (mat_id == 1) { metallic = 0.00; roughness = 0.42; }        // MAT_WHITE_PAINT
    else if (mat_id == 2) { metallic = 0.00; roughness = 0.86; }   // MAT_SOFI_FOAM
    else if (mat_id == 3) { metallic = 1.00; roughness = 0.26; }   // MAT_STAINLESS
    else if (mat_id == 4) { metallic = 0.92; roughness = 0.36; }   // MAT_ALUMINUM
    else if (mat_id == 5) { metallic = 0.94; roughness = 0.33; }   // MAT_NOZZLE_METAL
    else if (mat_id == 6) { metallic = 0.00; roughness = 0.92; }   // MAT_HEATSHIELD
    else if (mat_id == 7) { metallic = 1.00; roughness = 0.22; }   // MAT_GOLD_FOIL
    else if (mat_id == 8) { metallic = 0.00; roughness = 0.64; }   // MAT_THERMAL_BLANKET
    else if (mat_id == 9) { metallic = 0.04; roughness = 0.06; }   // MAT_SOLAR_GLASS
    else if (mat_id == 10) { metallic = 0.00; roughness = 0.90; }  // MAT_CONCRETE
    else if (mat_id == 11) { metallic = 0.22; roughness = 0.48; }  // MAT_TOWER_STEEL
    else if (mat_id == 12) { metallic = 0.00; roughness = 0.95; }  // MAT_REGOLITH
    else if (mat_id == 13) { metallic = 0.00; roughness = 0.18; }  // MAT_EMISSIVE_LAMP
    else if (mat_id == 14) { metallic = 0.85; roughness = 0.40; }  // MAT_NOZZLE_INNER

    // --- Per-Material Local-Space Micro-Detail (zero sliding during liftoff!) ---
    float detail_lod = (1.0 - smoothstep(22.0, 120.0, cam_dist)) * (1.0 - step(12.5, float(mat_id)) * 0.85);
    float micro_ao = 1.0;
    vec3 shaded_n = n;
    vec3 up_ref = abs(n.y) < 0.94 ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0);
    vec3 t_u = normalize(cross(up_ref, n));
    vec3 t_v = cross(n, t_u);
    vec3 lp = v_local_pos;

    if (detail_lod > 0.01) {
        vec3 bw = abs(n);
        bw = bw * bw * bw * bw;
        bw /= max(bw.x + bw.y + bw.z, 1e-5);
        vec2 uv_tri = (bw.y > bw.x && bw.y > bw.z) ? lp.xz : ((bw.x > bw.z) ? lp.zy : lp.xy);

        if (mat_id == 10) {
            // MAT_CONCRETE: 6 m expansion joints + aggregate grain + launch scorch (ZERO aerospace rivets!)
            vec2 cg = fract(lp.xz / 6.0);
            float joint = 1.0 - smoothstep(0.004, 0.015, min(min(cg.x, 1.0 - cg.x), min(cg.y, 1.0 - cg.y)));
            float agg = vnoise2(uv_tri * 6.5) * 0.55 + vnoise2(uv_tri * 24.0) * 0.45 - 0.5;
            float stain = vnoise2(lp.xz * 0.28);
            float pad_center = exp(-dot(lp.xz, lp.xz) / 140.0);
            albedo *= 1.0 - joint * 0.16 * detail_lod + agg * 0.09 * detail_lod - stain * 0.08 * detail_lod - pad_center * 0.14;
            roughness = clamp(roughness + agg * 0.06 + joint * 0.08, 0.72, 0.98);
            micro_ao = 1.0 - joint * 0.18 * detail_lod;
            shaded_n = normalize(n + (t_u * agg + t_v * (agg - joint * 0.35)) * 0.08 * detail_lod);
        } else if (mat_id == 11) {
            // MAT_TOWER_STEEL: painted structural steel grain + subtle bolt edge detail
            float grain = vnoise2(uv_tri * 14.0) - 0.5;
            float wear = vnoise2(uv_tri * 2.2) - 0.5;
            albedo *= 1.0 + grain * 0.06 * detail_lod + wear * 0.08 * detail_lod;
            roughness = clamp(roughness + wear * 0.14 * detail_lod, 0.30, 0.78);
            shaded_n = normalize(n + t_u * grain * 0.05 * detail_lod + t_v * wear * 0.04 * detail_lod);
        } else if (mat_id == 12) {
            // MAT_REGOLITH: rocky dust micro-grain, ZERO metal panels!
            float rock = vnoise2(uv_tri * 5.0) * 0.6 + vnoise2(uv_tri * 19.0) * 0.4 - 0.5;
            albedo *= 1.0 + rock * 0.14 * detail_lod;
            shaded_n = normalize(n + (t_u * rock + t_v * (vnoise2(uv_tri * 11.0 + 3.1) - 0.5)) * 0.16 * detail_lod);
        } else if (mat_id == 2) {
            // MAT_SOFI_FOAM: granular SLS/Shuttle spray-on cryo foam (ZERO metal seams!)
            float foam = vnoise2(uv_tri * 16.0) * 0.6 + vnoise2(uv_tri * 42.0) * 0.4 - 0.5;
            albedo *= 1.0 + foam * 0.12 * detail_lod;
            roughness = clamp(roughness + foam * 0.10 * detail_lod, 0.74, 0.96);
            shaded_n = normalize(n + (t_u * foam + t_v * (vnoise2(uv_tri * 28.0 + 5.7) - 0.5)) * 0.13 * detail_lod);
        } else if (mat_id == 7) {
            // MAT_GOLD_FOIL: crumpled Kapton MLI micro-facet sparkle!
            float c1 = vnoise2(uv_tri * 18.0) - 0.5;
            float c2 = vnoise2(uv_tri * 31.0 + vec2(7.3, 2.9)) - 0.5;
            shaded_n = normalize(n + (t_u * c1 + t_v * c2) * 0.34 * detail_lod);
            roughness = clamp(roughness + abs(c1) * 0.12 * detail_lod, 0.14, 0.42);
        } else if (mat_id == 6) {
            // MAT_HEATSHIELD: 18 cm thermal tile grid + dark charcoal tone variation
            vec2 tile_uv = uv_tri / 0.18;
            vec2 tg = fract(tile_uv);
            vec2 tid = floor(tile_uv);
            float tseam = 1.0 - smoothstep(0.03, 0.09, min(min(tg.x, 1.0 - tg.x), min(tg.y, 1.0 - tg.y)));
            float tvar = (hash21(tid) - 0.5) * 0.12;
            albedo *= 1.0 - tseam * 0.22 * detail_lod + tvar * detail_lod;
            micro_ao = 1.0 - tseam * 0.20 * detail_lod;
            shaded_n = normalize(n + t_v * (-tseam * 0.10 * detail_lod));
        } else if (mat_id == 9) {
            // MAT_SOLAR_GLASS: PV wafer cell grid
            vec2 cell = fract(uv_tri * 7.5);
            float grid = 1.0 - smoothstep(0.02, 0.06, min(min(cell.x, 1.0 - cell.x), min(cell.y, 1.0 - cell.y)));
            albedo = mix(albedo, vec3(0.45, 0.55, 0.68), grid * 0.24 * detail_lod);
        } else if (mat_id == 1 || mat_id == 3 || mat_id == 4 || mat_id == 5 || mat_id == 8) {
            // Painted/metallic aerospace hulls: clean class-appropriate detail
            vec4 det = panel_detail_2d(uv_tri, metallic);
            float horiz_band = 1.0 - smoothstep(0.008, 0.024, abs(fract(lp.y * 0.55) - 0.5));
            float seam_w = (mat_id == 1) ? 0.28 : ((mat_id == 3) ? 0.35 : 0.72);
            float total_seam = clamp(det.x * seam_w + horiz_band * (1.0 - abs(n.y)) * 0.42, 0.0, 1.0) * detail_lod;
            float rivets = (mat_id == 4) ? det.y * detail_lod * 0.8 : 0.0;
            albedo *= 1.0 - total_seam * 0.070 - rivets * 0.035 + det.w * seam_w * 0.025 * detail_lod + det.z * 0.055 * detail_lod;
            roughness = clamp(roughness + total_seam * 0.12 - det.z * 0.06 * metallic * detail_lod, 0.10, 0.88);
            micro_ao = 1.0 - total_seam * 0.09 - rivets * 0.03;
            shaded_n = normalize(n + t_u * det.z * 0.07 * detail_lod + t_v * (det.w * seam_w - total_seam * 0.38) * 0.08 * detail_lod);
        }
    }
    albedo = max(albedo, vec3(0.01));

    // --- Real-Time 2048x2048 Rotated Vogel-Disk PCF Shadow ---
    float shadow = sample_shadow_pcf(v_light_space_pos, n, l);

    float ndotl_raw = dot(shaded_n, l);
    float ndotl = max(ndotl_raw, 0.0);
    float ndotv = max(dot(shaded_n, v), 0.001);
    vec3 h = normalize(l + v);
    float ndoth = max(dot(shaded_n, h), 0.0);
    float vdoth = max(dot(v, h), 0.0);

    float a = roughness * roughness;
    float a2 = a * a;
    float denom = ndoth * ndoth * (a2 - 1.0) + 1.0;
    float d_ggx = a2 / (3.14159265 * denom * denom + 1e-5);
    float k = (roughness + 1.0) * (roughness + 1.0) * 0.125;
    float g_v = ndotv / (ndotv * (1.0 - k) + k);
    float g_l = ndotl / (ndotl * (1.0 - k) + k);
    float g_smith = g_v * g_l;

    vec3 f0 = mix(vec3(0.04), albedo, metallic);
    float omvh = 1.0 - vdoth;
    float omvh2 = omvh * omvh;
    vec3 fresnel = f0 + (1.0 - f0) * (omvh2 * omvh2 * omvh);

    vec3 spec_brdf = (d_ggx * g_smith * fresnel) / max(4.0 * ndotv * ndotl, 0.02);
    vec3 spec_clamped = min(spec_brdf, vec3(mix(3.0, 24.0, u_hdr_enabled)));
    vec3 kd = (vec3(1.0) - fresnel) * (1.0 - metallic);
    vec3 sun_color = vec3(1.12, 1.06, 0.98);
    vec3 direct = (kd * albedo + spec_clamped * 0.85) * sun_color * ndotl * shadow * u_sun_vis;

    // --- 4-Spot Night Launchpad 39A & VAB Studio Floodlights ---
    vec3 spot_lit = vec3(0.0);
    if (u_spot_count > 0) {
        int sc = min(u_spot_count, 4);
        for (int i = 0; i < 4; ++i) {
            if (i >= sc) break;
            vec3 to_sp = u_spot_pos[i] - v_world_pos;
            float d2 = dot(to_sp, to_sp);
            float inv_d = inversesqrt(max(d2, 0.01));
            vec3 l_sp = to_sp * inv_d;
            float cone = dot(-l_sp, normalize(u_spot_dir[i]));
            float cone_fade = smoothstep(0.28, 0.78, cone);
            float atten = cone_fade / (1.0 + 0.0012 * d2);
            if (atten > 0.002) {
                float sp_ndotl = max(dot(shaded_n, l_sp), 0.0);
                vec3 h_sp = normalize(l_sp + v);
                float sp_spec = pow(max(dot(shaded_n, h_sp), 0.0), mix(16.0, 96.0, 1.0 - roughness));
                spot_lit += (kd * albedo * sp_ndotl + f0 * sp_spec * (0.35 + 0.65 * metallic)) * u_spot_color * atten;
            }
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

    // Subtle secondary rim highlight along sunlit silhouettes
    float omnv = 1.0 - ndotv;
    float omnv2 = omnv * omnv;
    float fresnel_view = omnv2 * omnv2;
    float rim_sun = smoothstep(-0.25, 0.55, ndotl_raw) * u_sun_vis;
    vec3 rim_light = mix(u_planet_bounce, sun_color, 0.55)
        * fresnel_view * rim_sun * (0.12 + 0.24 * metallic) * (0.35 + 0.65 * shadow);

    // --- Analytic Procedural IBL Diffuse & Specular Environment Reflections ---
    vec3 r_dir = reflect(-v, shaded_n);
    vec3 env_diffuse = sample_env_diffuse_hemi(shaded_n, l, up_dir, u_space_blend, u_planet_bounce);
    vec3 env_spec    = sample_env_ibl(r_dir, roughness, l, up_dir, u_space_blend, u_planet_bounce, u_sun_vis);

    vec3 fresnel_ibl = f0 + (max(vec3(1.0 - roughness), f0) - f0) * (fresnel_view * omnv);
    vec3 ambient = albedo * env_diffuse * (0.56 * (1.0 - metallic * 0.72)) * micro_ao;
    ambient += fresnel_ibl * env_spec * mix(0.32, 0.92, metallic) * (1.0 - roughness * 0.52) * micro_ao;

    // Dynamic Planetshine bounce fill in flight/orbit (neutral concrete bounce near ground, vivid Planetshine in orbit!)
    float nadir_facing = clamp(dot(shaded_n, -up_dir) * 0.72 + 0.28, 0.0, 1.0);
    float planet_sunlit = smoothstep(-0.22, 0.45, dot(up_dir, l));
    vec3 ground_or_planet = mix(vec3(0.34, 0.35, 0.33), u_planet_bounce, clamp(u_space_blend, 0.0, 1.0));
    vec3 earth_bounce_tint = mix(ground_or_planet * 0.18, ground_or_planet, planet_sunlit);
    vec3 earthshine = albedo * earth_bounce_tint * nadir_facing * u_earthshine_strength * 0.28 * micro_ao;

    // Class-aware HDR emissives (lamps & incandescent inner engine throat)
    vec3 extra_emissive = vec3(0.0);
    if (mat_id == 13) {
        extra_emissive = albedo * (4.5 + emissive * 6.5);
    } else if (mat_id == 14) {
        float glow_t = clamp(u_engine_throttle * emissive, 0.0, 1.0);
        vec3 throat_col = mix(vec3(1.0, 0.24, 0.04), vec3(1.0, 0.88, 0.58), glow_t);
        extra_emissive = throat_col * (glow_t * glow_t * 10.5);
    }

    vec3 hdr_lit = (ambient + direct + spot_lit + engine_lit + earthshine + rim_light) * 1.02 + extra_emissive;

    if (u_hdr_enabled > 0.5) {
        float legacy_em = (mat_id == 0 || mat_id == 9) ? emissive : 0.0;
        vec3 final_hdr = mix(hdr_lit, albedo * 1.65, legacy_em);
        frag_color = vec4(max(final_hdr, vec3(0.0)), 1.0);
    } else {
        vec3 lit = aces_tonemap(hdr_lit * 1.06);
        float legacy_em = (mat_id == 0 || mat_id == 9) ? emissive : 0.0;
        vec3 final_rgb = mix(lit, albedo * 1.15, legacy_em);
        frag_color = vec4(clamp(final_rgb, 0.0, 1.0), 1.0);
    }
}
"#;

const LINE_VERT_SRC: &str = r#"#version 330 core
layout (location = 0) in vec3 a_pos;
layout (location = 1) in vec4 a_color;

uniform mat4 u_view_proj;
out vec4 v_color;

void main() {
    v_color = a_color;
    gl_Position = u_view_proj * vec4(a_pos, 1.0);
}
"#;

const LINE_FRAG_SRC: &str = r#"#version 330 core
in vec4 v_color;
out vec4 frag_color;

void main() {
    frag_color = v_color;
}
"#;

struct ShadowUniforms {
    light_vp: Option<glow::UniformLocation>,
}

struct SolidUniforms {
    view_proj: Option<glow::UniformLocation>,
    light_vp: Option<glow::UniformLocation>,
    sun_dir: Option<glow::UniformLocation>,
    camera_pos: Option<glow::UniformLocation>,
    detail_origin: Option<glow::UniformLocation>,
    earth_up: Option<glow::UniformLocation>,
    earthshine_strength: Option<glow::UniformLocation>,
    space_blend: Option<glow::UniformLocation>,
    planet_bounce: Option<glow::UniformLocation>,
    sun_vis: Option<glow::UniformLocation>,
    engine_throttle: Option<glow::UniformLocation>,
    spot_pos: Option<glow::UniformLocation>,
    spot_dir: Option<glow::UniformLocation>,
    spot_color: Option<glow::UniformLocation>,
    spot_count: Option<glow::UniformLocation>,
    engine_light_pos: Option<glow::UniformLocation>,
    engine_light_col: Option<glow::UniformLocation>,
    additive_mode: Option<glow::UniformLocation>,
    hdr_enabled: Option<glow::UniformLocation>,
    shadow_enabled: Option<glow::UniformLocation>,
    time_s: Option<glow::UniformLocation>,
    shadow_map: Option<glow::UniformLocation>,
}

struct LineUniforms {
    view_proj: Option<glow::UniformLocation>,
}

struct ShadowMap {
    fbo: glow::Framebuffer,
    depth_tex: glow::Texture,
    program: glow::Program,
    uniforms: ShadowUniforms,
}

impl ShadowMap {
    unsafe fn new(gl: &glow::Context) -> Result<Self, String> {
        let program = compile_program(gl, SHADOW_VERT_SRC, SHADOW_FRAG_SRC)?;
        let uniforms = ShadowUniforms {
            light_vp: gl.get_uniform_location(program, "u_light_vp"),
        };

        let prev_fbo = gl.get_parameter_framebuffer(glow::FRAMEBUFFER_BINDING);

        let depth_tex = match gl.create_texture() {
            Ok(t) => t,
            Err(e) => {
                gl.delete_program(program);
                return Err(e.to_string());
            }
        };
        gl.bind_texture(glow::TEXTURE_2D, Some(depth_tex));
        gl.tex_image_2d(
            glow::TEXTURE_2D,
            0,
            glow::DEPTH_COMPONENT24 as i32,
            SHADOW_MAP_SIZE,
            SHADOW_MAP_SIZE,
            0,
            glow::DEPTH_COMPONENT,
            glow::FLOAT,
            glow::PixelUnpackData::Slice(None),
        );
        gl.tex_parameter_i32(
            glow::TEXTURE_2D,
            glow::TEXTURE_MIN_FILTER,
            glow::NEAREST as i32,
        );
        gl.tex_parameter_i32(
            glow::TEXTURE_2D,
            glow::TEXTURE_MAG_FILTER,
            glow::NEAREST as i32,
        );
        gl.tex_parameter_i32(
            glow::TEXTURE_2D,
            glow::TEXTURE_WRAP_S,
            glow::CLAMP_TO_BORDER as i32,
        );
        gl.tex_parameter_i32(
            glow::TEXTURE_2D,
            glow::TEXTURE_WRAP_T,
            glow::CLAMP_TO_BORDER as i32,
        );
        gl.tex_parameter_f32_slice(
            glow::TEXTURE_2D,
            glow::TEXTURE_BORDER_COLOR,
            &[1.0, 1.0, 1.0, 1.0],
        );
        gl.tex_parameter_i32(
            glow::TEXTURE_2D,
            glow::TEXTURE_COMPARE_MODE,
            glow::NONE as i32,
        );

        let fbo = match gl.create_framebuffer() {
            Ok(f) => f,
            Err(e) => {
                gl.bind_texture(glow::TEXTURE_2D, None);
                gl.delete_texture(depth_tex);
                gl.delete_program(program);
                return Err(e.to_string());
            }
        };
        gl.bind_framebuffer(glow::FRAMEBUFFER, Some(fbo));
        gl.framebuffer_texture_2d(
            glow::FRAMEBUFFER,
            glow::DEPTH_ATTACHMENT,
            glow::TEXTURE_2D,
            Some(depth_tex),
            0,
        );
        gl.draw_buffer(glow::NONE);
        gl.read_buffer(glow::NONE);

        let status = gl.check_framebuffer_status(glow::FRAMEBUFFER);
        gl.bind_framebuffer(glow::FRAMEBUFFER, prev_fbo);
        gl.bind_texture(glow::TEXTURE_2D, None);

        if status != glow::FRAMEBUFFER_COMPLETE {
            gl.delete_framebuffer(fbo);
            gl.delete_texture(depth_tex);
            gl.delete_program(program);
            return Err(format!("Shadow FBO incomplete: 0x{status:x}"));
        }

        Ok(Self {
            fbo,
            depth_tex,
            program,
            uniforms,
        })
    }

    unsafe fn destroy(&self, gl: &glow::Context) {
        gl.delete_framebuffer(self.fbo);
        gl.delete_texture(self.depth_tex);
        gl.delete_program(self.program);
    }
}

/// Runtime graphics quality & post-processing settings for `GlSceneRenderer`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GraphicsSettings {
    pub render_scale:f32,
    pub msaa_samples: i32,     // 2 or 4 (default 4)
    pub shadows_enabled: bool, // default true
    pub ssao_enabled: bool,    // default true
    pub bloom_scale: f32,      // 0.0..=1.5 (default 1.0)
}

#[derive(Clone,Copy)]
pub(crate) struct PassReadback {
    pub frame:u64,
    pub settings:GraphicsSettings,
    pub viewport:[i32;2],
    pub scene:[i32;2],
    pub hdr:bool,
}
impl Default for GraphicsSettings {
    fn default() -> Self {
        Self {
            render_scale:1.0,
            msaa_samples: 4,
            shadows_enabled: true,
            ssao_enabled: true,
            bloom_scale: 1.0,
        }
    }
}

/// Next-gen OpenGL 3.3+ custom 3D renderer running inside `egui::PaintCallback`.
/// Features:
/// - 2048x2048 real-time directional shadow mapping with 3x3 PCF soft shadows
/// - HDR (`RGBA16F`) offscreen scene rendering + dual-scale separable Gaussian bloom + ACES Filmic composite
/// - Procedural tri-planar aerospace PBR surface micro-detail (panel seams, rivets, brushed steel, cryo-foam)
/// - GPU-accelerated photorealistic procedural 3D Earth, local terrain clipmap, Rayleigh/Mie atmosphere & starfield
pub struct GlSceneRenderer {
    timers:PassTimers,
    planet_gfx: PlanetGfx,
    instanced_gfx: InstancedPartGfx,
    /// Resized-tank meshes uploaded since the last eviction.
    scaled_mesh_uploads: Cell<usize>,
    particles_gfx: ParticleGfx,
    post_fx: PostFxPipeline,
    shadow_map: Option<ShadowMap>,
    solid_program: glow::Program,
    solid_uniforms: SolidUniforms,
    line_program: glow::Program,
    line_uniforms: LineUniforms,
    solid_vao: glow::VertexArray,
    solid_vbo: glow::Buffer,
    solid_vbo_cap: Cell<usize>,
    additive_vao: glow::VertexArray,
    additive_vbo: glow::Buffer,
    additive_vbo_cap: Cell<usize>,
    line_vao: glow::VertexArray,
    line_vbo: glow::Buffer,
    line_vbo_cap: Cell<usize>,
    engine_light_override: Cell<Option<(Vec3, Vec3)>>,
    plasma_params: Cell<PlasmaRenderParams>,
    pub(crate) last_passes:Cell<Option<PassReadback>>,
    graphics_settings: Cell<GraphicsSettings>,
}

impl GlSceneRenderer {
    pub fn set_frame_id(&self, id: u64) { self.timers.set_frame_id(id); }
    pub fn begin_upload(&self, gl: &glow::Context) { unsafe { self.timers.start(gl); } }
    pub fn gpu_sample(&self) -> Option<(u64, [f64; 5])> { self.timers.latest() }
    pub fn gpu_us(&self) -> [f64;3] {
        self.gpu_sample().map_or([0.;3], |(_, us)| frame_stats::grouped(us))
    }
    pub fn new(gl: &glow::Context) -> Result<Self, String> {
        unsafe {
            let planet_gfx = PlanetGfx::new(gl)?;
            let instanced_gfx = InstancedPartGfx::new(gl)?;
            let particles_gfx = ParticleGfx::new(gl)?;
            let post_fx = PostFxPipeline::new(gl)?;
            let shadow_map = ShadowMap::new(gl).ok();
            let solid_program = compile_program(gl, SOLID_VERT_SRC, SOLID_FRAG_SRC)?;
            let line_program = compile_program(gl, LINE_VERT_SRC, LINE_FRAG_SRC)?;

            let solid_uniforms = SolidUniforms {
                view_proj: gl.get_uniform_location(solid_program, "u_view_proj"),
                light_vp: gl.get_uniform_location(solid_program, "u_light_vp"),
                sun_dir: gl.get_uniform_location(solid_program, "u_sun_dir"),
                camera_pos: gl.get_uniform_location(solid_program, "u_camera_pos"),
                detail_origin: gl.get_uniform_location(solid_program, "u_detail_origin"),
                earth_up: gl.get_uniform_location(solid_program, "u_earth_up"),
                earthshine_strength: gl.get_uniform_location(solid_program, "u_earthshine_strength"),
                space_blend: gl.get_uniform_location(solid_program, "u_space_blend"),
                planet_bounce: gl.get_uniform_location(solid_program, "u_planet_bounce"),
                sun_vis: gl.get_uniform_location(solid_program, "u_sun_vis"),
                engine_throttle: gl.get_uniform_location(solid_program, "u_engine_throttle"),
                spot_pos: gl.get_uniform_location(solid_program, "u_spot_pos"),
                spot_dir: gl.get_uniform_location(solid_program, "u_spot_dir"),
                spot_color: gl.get_uniform_location(solid_program, "u_spot_color"),
                spot_count: gl.get_uniform_location(solid_program, "u_spot_count"),
                engine_light_pos: gl.get_uniform_location(solid_program, "u_engine_light_pos"),
                engine_light_col: gl.get_uniform_location(solid_program, "u_engine_light_col"),
                additive_mode: gl.get_uniform_location(solid_program, "u_additive_mode"),
                hdr_enabled: gl.get_uniform_location(solid_program, "u_hdr_enabled"),
                shadow_enabled: gl.get_uniform_location(solid_program, "u_shadow_enabled"),
                time_s: gl.get_uniform_location(solid_program, "u_time_s"),
                shadow_map: gl.get_uniform_location(solid_program, "u_shadow_map"),
            };
            let line_uniforms = LineUniforms {
                view_proj: gl.get_uniform_location(line_program, "u_view_proj"),
            };

            let solid_vao = gl.create_vertex_array().map_err(|e| e.to_string())?;
            let solid_vbo = gl.create_buffer().map_err(|e| e.to_string())?;
            gl.bind_vertex_array(Some(solid_vao));
            gl.bind_buffer(glow::ARRAY_BUFFER, Some(solid_vbo));
            let stride = size_of::<MeshVertex>() as i32;
            gl.enable_vertex_attrib_array(0);
            gl.vertex_attrib_pointer_f32(0, 3, glow::FLOAT, false, stride, 0);
            gl.enable_vertex_attrib_array(1);
            gl.vertex_attrib_pointer_f32(1, 3, glow::FLOAT, false, stride, 12);
            gl.enable_vertex_attrib_array(2);
            gl.vertex_attrib_pointer_f32(2, 4, glow::FLOAT, false, stride, 24);
            gl.bind_vertex_array(None);

            // Dedicated VAO+VBO for additive plumes so they NEVER overwrite solid_vbo mid-frame!
            let additive_vao = gl.create_vertex_array().map_err(|e| e.to_string())?;
            let additive_vbo = gl.create_buffer().map_err(|e| e.to_string())?;
            gl.bind_vertex_array(Some(additive_vao));
            gl.bind_buffer(glow::ARRAY_BUFFER, Some(additive_vbo));
            gl.enable_vertex_attrib_array(0);
            gl.vertex_attrib_pointer_f32(0, 3, glow::FLOAT, false, stride, 0);
            gl.enable_vertex_attrib_array(1);
            gl.vertex_attrib_pointer_f32(1, 3, glow::FLOAT, false, stride, 12);
            gl.enable_vertex_attrib_array(2);
            gl.vertex_attrib_pointer_f32(2, 4, glow::FLOAT, false, stride, 24);
            gl.bind_vertex_array(None);

            let line_vao = gl.create_vertex_array().map_err(|e| e.to_string())?;
            let line_vbo = gl.create_buffer().map_err(|e| e.to_string())?;
            gl.bind_vertex_array(Some(line_vao));
            gl.bind_buffer(glow::ARRAY_BUFFER, Some(line_vbo));
            let lstride = size_of::<LineVertex>() as i32;
            gl.enable_vertex_attrib_array(0);
            gl.vertex_attrib_pointer_f32(0, 3, glow::FLOAT, false, lstride, 0);
            gl.enable_vertex_attrib_array(1);
            gl.vertex_attrib_pointer_f32(1, 4, glow::FLOAT, false, lstride, 12);
            gl.bind_vertex_array(None);

            Ok(Self {
                planet_gfx,
                instanced_gfx,
                scaled_mesh_uploads: Cell::new(0),
                particles_gfx,
                post_fx,
                shadow_map,
                solid_program,
                solid_uniforms,
                line_program,
                line_uniforms,
                solid_vao,
                solid_vbo,
                solid_vbo_cap: Cell::new(0),
                additive_vao,
                additive_vbo,
                additive_vbo_cap: Cell::new(0),
                line_vao,
                line_vbo,
                line_vbo_cap: Cell::new(0),
                engine_light_override: Cell::new(None),
                plasma_params: Cell::new(PlasmaRenderParams::default()),
                last_passes:Cell::new(None),timers:PassTimers::new(gl),graphics_settings: Cell::new(GraphicsSettings::default()),
            })
        }
    }

    /// Optional runtime override for the dynamic engine exhaust point light (`pos` in render space,
    /// `color_intensity` in linear HDR RGB; pass `Vec3::ZERO` to clear/fallback to `SceneGeometry`).
    #[allow(dead_code)]
    pub fn set_engine_light(&self, pos: Vec3, color_intensity: Vec3) {
        if color_intensity.length_squared() > 1e-6 {
            self.engine_light_override.set(Some((pos, color_intensity)));
        } else {
            self.engine_light_override.set(None);
        }
    }

    /// Set real-time reentry plasma shell & directional windward thermal-glow parameters for the frame.
    #[allow(dead_code)]
    pub fn set_plasma_params(&self, params: PlasmaRenderParams) {
        self.plasma_params.set(params);
    }

    /// Update runtime graphics settings (MSAA 2×/4×, real-time shadows, SSAO, bloom intensity).
    #[allow(dead_code)]
    pub fn set_graphics_settings(&self, s: GraphicsSettings) {
        self.graphics_settings.set(GraphicsSettings {
            render_scale:s.render_scale.clamp(0.85,1.0),
            msaa_samples: s.msaa_samples.clamp(1, 4),
            shadows_enabled: s.shadows_enabled,
            ssao_enabled: s.ssao_enabled,
            bloom_scale: s.bloom_scale.clamp(0.0, 1.5),
        });
    }

    /// Read current runtime graphics settings.
    #[allow(dead_code)]
    pub fn graphics_settings(&self) -> GraphicsSettings {
        self.graphics_settings.get()
    }

    /// Backwards-compatible entry point (used by existing `egui::PaintCallback` callers).
    #[allow(dead_code)]
    pub fn paint(&self, gl: &glow::Context, scene: &SceneGeometry) {
        self.paint_with_planet(gl, scene, &PlanetRenderParams::default());
    }

    /// Contract entry point matching `render(&mut self, gl, geom)`.
    #[allow(dead_code)]
    pub fn render(&mut self, gl: &glow::Context, geom: &SceneGeometry) {
        self.render_with_planet(gl, geom, &PlanetRenderParams::default());
    }

    /// Contract entry point rendering shadow pass -> HDR FBO (starfield -> Earth + terrain ->
    /// shadow-mapped PBR meshes -> atmosphere -> HDR additive plumes -> lines) -> Bloom + ACES composite.
    #[allow(dead_code)]
    pub fn render_with_planet(
        &mut self,
        gl: &glow::Context,
        geom: &SceneGeometry,
        planet: &PlanetRenderParams,
    ) {
        self.paint_with_planet(gl, geom, planet);
    }

    /// Upload any uncached static GPU VBOs needed by `scene.instanced_batches` (called once per `(part_id, rev)`).
    pub fn prepare_instanced_meshes(
        &self,
        gl: &glow::Context,
        scene: &SceneGeometry,
        catalog: &GameCatalog,
    ) {
        if scene.instanced_batches.is_empty() {
            return;
        }
        self.instanced_gfx.purge_stale_revisions(gl, catalog.revision);
        self.evict_stale_scaled_meshes(gl, scene);
        for batch in &scene.instanced_batches {
            let (key, rev) = (batch.part_id.as_str(), batch.catalog_rev);
            if batch.instances.is_empty() || self.instanced_gfx.has_mesh(key, rev) {
                continue;
            }
            if let Some(verts) = build_reserved_mesh(key) {
                self.instanced_gfx.ensure_mesh(gl, key, rev, &verts);
            } else if let Some((def, r_scale, h_scale)) = resolve_part_mesh_key(catalog, key) {
                let mesh = get_or_build_scaled_part_mesh(def, rev, r_scale, h_scale);
                self.instanced_gfx.ensure_mesh(gl, key, rev, &mesh.vertices);
                if parse_scaled_part_mesh_key(key).is_some() {
                    self.scaled_mesh_uploads.set(self.scaled_mesh_uploads.get() + 1);
                }
            }
        }
    }

    /// Dragging a tank resize slider uploads a new mesh per 1 % step. Once enough of them pile up,
    /// drop every catalog mesh; the caller re-uploads the few still on screen from the CPU cache.
    fn evict_stale_scaled_meshes(&self, gl: &glow::Context, scene: &SceneGeometry) {
        let uploads = self.scaled_mesh_uploads.get();
        if uploads <= MAX_STALE_SCALED_MESHES {
            return;
        }
        let in_use = scene
            .instanced_batches
            .iter()
            .filter(|b| !b.instances.is_empty() && parse_scaled_part_mesh_key(&b.part_id).is_some())
            .count();
        if uploads > in_use + MAX_STALE_SCALED_MESHES {
            // No catalog carries this revision, so only the reserved procedural meshes survive
            self.instanced_gfx.purge_stale_revisions(gl, u64::MAX);
            self.scaled_mesh_uploads.set(0);
        }
    }

    /// Shared-reference variant so callers holding `Arc<Mutex<...>>` or `&GlSceneRenderer` can pass `PlanetRenderParams`.
    pub fn paint_with_planet(
        &self,
        gl: &glow::Context,
        scene: &SceneGeometry,
        planet: &PlanetRenderParams,
    ) {
        self.paint_with_planet_internal(gl, scene, planet, None);
    }

    /// Zero-query viewport variant for `egui::PaintCallback` callers that already have
    /// `PaintCallbackInfo::viewport_in_pixels()` (`vp_rect`) and `clip_rect_in_pixels()` (`clip_rect`),
    /// eliminating 3 of the 4 per-frame synchronous `glGet*` calls in `begin_hdr_pass`!
    #[allow(dead_code)]
    pub fn paint_with_planet_viewport(
        &self,
        gl: &glow::Context,
        scene: &SceneGeometry,
        planet: &PlanetRenderParams,
        vp_rect: [i32; 4],
        clip_rect: [i32; 4],
    ) {
        self.paint_with_planet_internal(gl, scene, planet, Some((vp_rect, clip_rect, true)));
    }

    fn paint_with_planet_internal(
        &self,
        gl: &glow::Context,
        scene: &SceneGeometry,
        planet: &PlanetRenderParams,
        viewport_override: Option<([i32; 4], [i32; 4], bool)>,
    ) {
        unsafe {
            self.timers.start(gl);
            let vp = scene.view_proj.to_cols_array();
            // Set explicitly by the map params builders. Never infer it from `planet.radius`: the flight
            // view shrinks far planets (Terran beyond ~10,000 km drops below 50 km).
            let is_map_mode = planet.is_map_mode;
            let is_hangar = !planet.enabled && !planet.draw_stars && !is_map_mode;

            let sun_dir = if planet.enabled || is_map_mode {
                planet
                    .sun_dir
                    .try_normalize()
                    .or_else(|| scene.sun_dir.try_normalize())
                    .unwrap_or_else(|| Vec3::new(0.75, 0.35, 0.56).normalize())
            } else {
                // Warm overhead angled VAB skylight for grounded rocket shadows on the assembly floor
                scene
                    .sun_dir
                    .try_normalize()
                    .unwrap_or_else(|| Vec3::new(0.58, 0.78, 0.44).normalize())
            };

            // Upload solid vertex buffer and ALL instanced batches ONCE at the start of the frame
            // (with buffer orphaning) before shadow + main passes -> ZERO mid-frame Mesa Iris stalls!
            let has_solids = !scene.solid_vertices.is_empty();
            let has_instanced = !scene.instanced_batches.is_empty();
            if has_solids {
                upload_stream_vbo(
                    gl,
                    self.solid_vbo,
                    &self.solid_vbo_cap,
                    bytemuck::cast_slice(&scene.solid_vertices),
                );
            }
            if has_instanced {
                self.instanced_gfx
                    .upload_frame_instances(gl, &scene.instanced_batches);
            }

            if planet.enabled && scene.quadtree_active {
                self.planet_gfx.upload_quadtree_surface(gl,
                    &scene.quadtree_surface_verts, &scene.quadtree_surface_indices);
            }
            if !scene.additive_vertices.is_empty() {
                upload_stream_vbo(gl, self.additive_vbo, &self.additive_vbo_cap,
                    bytemuck::cast_slice(&scene.additive_vertices));
            }
            if !scene.line_vertices.is_empty() {
                upload_stream_vbo(gl, self.line_vbo, &self.line_vbo_cap,
                    bytemuck::cast_slice(&scene.line_vertices));
            }
            let particle_count = self.particles_gfx.upload_frame(gl, scene.camera_pos, &scene.particles);
            self.timers.next(gl, frame_stats::SHADOW);

            // 0. Real-Time 2048x2048 Directional Shadow Pass!
            // Capture caller FBO/viewport/scissor once in `begin_hdr_pass`, run the shadow pass if
            // needed, then re-bind the HDR target directly via `bind_scene_target` (ZERO extra
            // `gl.get_parameter_*` / `gl.is_enabled` queries!).
            // Smart gating: skip in Map mode (all 11 bodies!); in deep orbit (`altitude_norm > 0.85`),
            // use a tight 16 m frustum if instanced/solid parts are present, or skip if only tiny geometry exists.
            let settings = self.graphics_settings.get();
            let eff_msaa = if is_hangar { 4 } else { settings.msaa_samples };
            let eff_scale = if is_hangar { 1.0 } else { settings.render_scale };
            let saved_frame =
                self.post_fx
                    .begin_hdr_pass(gl, viewport_override, eff_msaa, eff_scale);
            let deep_orbit = planet.enabled && !is_map_mode && planet.altitude_norm > 0.85;
            let skip_deep_orbit_shadow =
                deep_orbit && !has_instanced && scene.solid_vertices.len() < 600;
            let want_shadow = settings.shadows_enabled
                && (has_solids || has_instanced)
                && !is_map_mode
                && !skip_deep_orbit_shadow;

            let mut light_vp = Mat4::IDENTITY;
            let mut shadow_active = false;
            if want_shadow {
                if let Some(sm) = &self.shadow_map {
                    let focus = if is_hangar {
                        Vec3::new(0.0, -3.0, 0.0)
                    } else {
                        Vec3::ZERO
                    };
                    let half_extent = if deep_orbit {
                        16.0_f32
                    } else if is_hangar {
                        26.0_f32
                    } else {
                        40.0_f32
                    };
                    // At night on the launchpad, aim directional shadow from the main overhead floodlight mast!
                    let shadow_dir = if !is_hangar && scene.sun_vis < 0.08 && scene.spot_count > 0 {
                        (scene.spot_pos[0] - focus)
                            .try_normalize()
                            .unwrap_or(sun_dir)
                    } else {
                        sun_dir
                    };
                    light_vp = compute_shadow_light_vp(focus, shadow_dir, half_extent);

                    gl.bind_framebuffer(glow::FRAMEBUFFER, Some(sm.fbo));
                    gl.viewport(0, 0, SHADOW_MAP_SIZE, SHADOW_MAP_SIZE);
                    gl.disable(glow::SCISSOR_TEST);
                    gl.enable(glow::DEPTH_TEST);
                    gl.depth_func(glow::LESS);
                    gl.depth_mask(true);
                    gl.disable(glow::BLEND);
                    gl.disable(glow::CULL_FACE);
                    gl.color_mask(false, false, false, false);
                    gl.enable(glow::POLYGON_OFFSET_FILL);
                    gl.polygon_offset(1.5, 2.5);
                    gl.clear(glow::DEPTH_BUFFER_BIT);

                    if has_solids {
                        gl.use_program(Some(sm.program));
                        if let Some(loc) = &sm.uniforms.light_vp {
                            let lvp = light_vp.to_cols_array();
                            gl.uniform_matrix_4_f32_slice(Some(loc), false, &lvp);
                        }
                        gl.bind_vertex_array(Some(self.solid_vao));
                        gl.draw_arrays(glow::TRIANGLES, 0, scene.solid_vertices.len() as i32);
                    }

                    if has_instanced {
                        self.instanced_gfx
                            .draw_shadow_pass(gl, light_vp, &scene.instanced_batches);
                    }

                    gl.disable(glow::POLYGON_OFFSET_FILL);
                    gl.color_mask(true, true, true, true);
                    shadow_active = true;

                    // Re-bind active HDR target cleanly without any synchronous glGet* calls
                    self.post_fx.bind_scene_target(gl, &saved_frame);
                }
            }

            self.timers.next(gl, frame_stats::OPAQUE);
            self.paint_main_and_post(
                gl,
                scene,
                planet,
                &vp,
                sun_dir,
                is_map_mode,
                is_hangar,
                has_solids,
                has_instanced,
                particle_count,
                light_vp,
                shadow_active,
                &saved_frame,
            );
            self.timers.next(gl, frame_stats::PASSES);
            self.instanced_gfx.end_frame();
        }
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn paint_main_and_post(
        &self,
        gl: &glow::Context,
        scene: &SceneGeometry,
        planet: &PlanetRenderParams,
        vp: &[f32; 16],
        sun_dir: Vec3,
        is_map_mode: bool,
        is_hangar: bool,
        has_solids: bool,
        has_instanced: bool,
        particle_count: i32,
        light_vp: Mat4,
        shadow_active: bool,
        saved_frame: &post_fx::SavedFrameState,
    ) {
        // Prepare main color pass (into HDR RGBA16F FBO if active, or caller FBO on fallback)
        gl.enable(glow::DEPTH_TEST);
        gl.depth_func(glow::LESS);
        gl.depth_mask(true);
        gl.disable(glow::CULL_FACE);

        gl.clear_color(
            scene.clear_color[0],
            scene.clear_color[1],
            scene.clear_color[2],
            scene.clear_color[3],
        );
        gl.clear(glow::COLOR_BUFFER_BIT | glow::DEPTH_BUFFER_BIT);

        // Resolve dynamic rocket exhaust orange point light (explicit override wins, else SceneGeometry)
        let (eng_light_pos, eng_light_col) = self
            .engine_light_override
            .get()
            .unwrap_or((scene.engine_light_pos, scene.engine_light_col));

        // Sync dynamic rocket exhaust orange point light into terrain shader
        self.planet_gfx.set_engine_light(eng_light_pos, eng_light_col);

        // Shared orbital/hangar lighting parameters for opaque solid + instanced geometry
        let earth_up = if planet.enabled {
            (scene.camera_pos - planet.center)
                .try_normalize()
                .unwrap_or(Vec3::Y)
        } else {
            Vec3::Y
        };
        let earthshine_strength = if planet.enabled {
            let dist_r = (scene.camera_pos - planet.center).length() / planet.radius.max(1.0);
            (1.35 / (dist_r * dist_r).max(1.0)).clamp(0.08, 1.0)
        } else {
            0.0
        };
        let space_blend = if is_hangar {
            -1.0_f32 // VAB Hangar interior IBL
        } else if is_map_mode {
            1.0_f32 // Crisp space lighting on ALL 11 Map bodies
        } else {
            planet.altitude_norm.clamp(0.0, 1.0)
        };

        // 1. Opaque Planetary Surface: ONE owner per pixel!
        // When dedicated CDLOD `quadtree_active` owns a non-KSC solid body (< 0.45 R),
        // draw ONLY `planet_surface.{vert,frag}` and SKIP `draw_earth` sphere -> ZERO Z-fighting!
        if planet.enabled {
            if scene.quadtree_active && !scene.quadtree_surface_verts.is_empty() {
                self.planet_gfx.draw_quadtree_surface(
                    gl,
                    scene.view_proj,
                    light_vp,
                    scene.camera_pos,
                    planet,
                    scene.sun_vis,
                    if shadow_active {
                        self.shadow_map.as_ref().map(|sm| sm.depth_tex)
                    } else {
                        None
                    },
                    &scene.quadtree_surface_verts,
                    &scene.quadtree_surface_indices,
                );
            } else {
                self.planet_gfx
                    .draw_earth(gl, scene.view_proj, scene.camera_pos, planet);
            }
        }

        // 2. Opaque Shadow-Mapped PBR 3D meshes with 15-Material Aerospace PBR, Planetshine & Floodlights
        if has_solids {
            gl.enable(glow::DEPTH_TEST);
            gl.depth_func(glow::LESS);
            gl.depth_mask(true);
            gl.disable(glow::BLEND);
            gl.disable(glow::CULL_FACE);

            gl.use_program(Some(self.solid_program));
            if let Some(loc) = &self.solid_uniforms.view_proj {
                gl.uniform_matrix_4_f32_slice(Some(loc), false, vp);
            }
            if let Some(loc) = &self.solid_uniforms.light_vp {
                let lvp = light_vp.to_cols_array();
                gl.uniform_matrix_4_f32_slice(Some(loc), false, &lvp);
            }
            if let Some(loc) = &self.solid_uniforms.sun_dir {
                gl.uniform_3_f32(Some(loc), sun_dir.x, sun_dir.y, sun_dir.z);
            }
            if let Some(loc) = &self.solid_uniforms.camera_pos {
                gl.uniform_3_f32(
                    Some(loc),
                    scene.camera_pos.x,
                    scene.camera_pos.y,
                    scene.camera_pos.z,
                );
            }
            if let Some(loc) = &self.solid_uniforms.detail_origin {
                gl.uniform_3_f32(
                    Some(loc),
                    scene.detail_origin.x,
                    scene.detail_origin.y,
                    scene.detail_origin.z,
                );
            }
            if let Some(loc) = &self.solid_uniforms.earth_up {
                gl.uniform_3_f32(Some(loc), earth_up.x, earth_up.y, earth_up.z);
            }
            if let Some(loc) = &self.solid_uniforms.earthshine_strength {
                gl.uniform_1_f32(Some(loc), earthshine_strength);
            }
            if let Some(loc) = &self.solid_uniforms.space_blend {
                gl.uniform_1_f32(Some(loc), space_blend);
            }
            if let Some(loc) = &self.solid_uniforms.planet_bounce {
                gl.uniform_3_f32(
                    Some(loc),
                    scene.planet_bounce.x,
                    scene.planet_bounce.y,
                    scene.planet_bounce.z,
                );
            }
            if let Some(loc) = &self.solid_uniforms.sun_vis {
                gl.uniform_1_f32(Some(loc), scene.sun_vis);
            }
            if let Some(loc) = &self.solid_uniforms.engine_throttle {
                gl.uniform_1_f32(Some(loc), scene.engine_throttle);
            }
            if let Some(loc) = &self.solid_uniforms.spot_pos {
                let mut sp = [0.0_f32; 12];
                for i in 0..4 {
                    sp[i * 3] = scene.spot_pos[i].x;
                    sp[i * 3 + 1] = scene.spot_pos[i].y;
                    sp[i * 3 + 2] = scene.spot_pos[i].z;
                }
                gl.uniform_3_f32_slice(Some(loc), &sp);
            }
            if let Some(loc) = &self.solid_uniforms.spot_dir {
                let mut sd = [0.0_f32; 12];
                for i in 0..4 {
                    sd[i * 3] = scene.spot_dir[i].x;
                    sd[i * 3 + 1] = scene.spot_dir[i].y;
                    sd[i * 3 + 2] = scene.spot_dir[i].z;
                }
                gl.uniform_3_f32_slice(Some(loc), &sd);
            }
            if let Some(loc) = &self.solid_uniforms.spot_color {
                gl.uniform_3_f32(
                    Some(loc),
                    scene.spot_color.x,
                    scene.spot_color.y,
                    scene.spot_color.z,
                );
            }
            if let Some(loc) = &self.solid_uniforms.spot_count {
                gl.uniform_1_i32(Some(loc), scene.spot_count);
            }
            if let Some(loc) = &self.solid_uniforms.engine_light_pos {
                gl.uniform_3_f32(
                    Some(loc),
                    eng_light_pos.x,
                    eng_light_pos.y,
                    eng_light_pos.z,
                );
            }
            if let Some(loc) = &self.solid_uniforms.engine_light_col {
                gl.uniform_3_f32(
                    Some(loc),
                    eng_light_col.x,
                    eng_light_col.y,
                    eng_light_col.z,
                );
            }
            if let Some(loc) = &self.solid_uniforms.additive_mode {
                gl.uniform_1_f32(Some(loc), 0.0);
            }
            if let Some(loc) = &self.solid_uniforms.hdr_enabled {
                gl.uniform_1_f32(Some(loc), if saved_frame.hdr_active { 1.0 } else { 0.0 });
            }
            if let Some(loc) = &self.solid_uniforms.shadow_enabled {
                gl.uniform_1_f32(Some(loc), if shadow_active { 1.0 } else { 0.0 });
            }
            if let Some(loc) = &self.solid_uniforms.time_s {
                gl.uniform_2_f32(Some(loc), phase(planet.time_s, 1.), (planet.time_s * 6.).rem_euclid(160.) as f32);
            }

            // Bind 2048x2048 shadow map on TEXTURE3 (never collides with PlanetGfx TEXTURE0/1)
            gl.active_texture(glow::TEXTURE3);
            if let Some(sm) = &self.shadow_map {
                gl.bind_texture(glow::TEXTURE_2D, Some(sm.depth_tex));
            } else {
                gl.bind_texture(glow::TEXTURE_2D, None);
            }
            if let Some(loc) = &self.solid_uniforms.shadow_map {
                gl.uniform_1_i32(Some(loc), 3);
            }

            gl.bind_vertex_array(Some(self.solid_vao));
            gl.draw_arrays(glow::TRIANGLES, 0, scene.solid_vertices.len() as i32);

            gl.active_texture(glow::TEXTURE3);
            gl.bind_texture(glow::TEXTURE_2D, None);
            gl.active_texture(glow::TEXTURE0);
        }

        // 2b. Static GPU-Instanced Spacecraft Parts (500+ parts in minimal draw calls!)
        let plasma = self.plasma_params.get();
        let heat_dir_strength = if is_map_mode || is_hangar {
            0.0
        } else {
            plasma.intensity
        };
        if has_instanced {
            let light_env = InstancedLightEnv {
                planet_bounce: scene.planet_bounce,
                sun_vis: scene.sun_vis,
                engine_throttle: scene.engine_throttle,
                spot_pos: scene.spot_pos,
                spot_dir: scene.spot_dir,
                spot_color: scene.spot_color,
                spot_count: scene.spot_count,
            };
            self.instanced_gfx.draw_solid_pass_with_env(
                gl,
                scene.view_proj,
                light_vp,
                scene.camera_pos,
                sun_dir,
                earth_up,
                earthshine_strength,
                space_blend,
                eng_light_pos,
                eng_light_col,
                saved_frame.hdr_active,
                shadow_active,
                self.shadow_map.as_ref().map(|sm| sm.depth_tex),
                oscillator_time(planet.time_s),
                plasma.airflow_dir,
                heat_dir_strength,
                &light_env,
                &scene.instanced_batches,
            );
        }

        // 3. Early-Z Sky Dome + Milky Way + Sun Corona + 3D Starfield (drawn AFTER opaque Earth,
        //    terrain, solids & instanced parts at z = 1.0 with LEQUAL -> Hi-Z culls 50-80% of sky!)
        if planet.draw_stars || planet.enabled {
            self.planet_gfx
                .draw_background(gl, scene.view_proj, scene.camera_pos, planet);
        }

        // 3b. Neighbouring planets & moons in the flight sky (behind everything opaque, below the
        //     focused planet's atmosphere & rings)
        if !is_map_mode && !is_hangar && !scene.neighbor_bodies.is_empty() {
            self.planet_gfx.draw_neighbor_bodies(
                gl,
                scene.view_proj,
                scene.camera_pos,
                sun_dir,
                planet.time_s,
                &scene.neighbor_bodies,
            );
        }

        self.timers.next(gl, frame_stats::TRANSPARENT);

        // 4. Outer Rayleigh/Mie atmospheric limb halo shell (additive, depth-tested against Earth & rocket)
        if planet.enabled {
            self.planet_gfx
                .draw_atmosphere(gl, scene.view_proj, scene.camera_pos, planet);
        }

        // 4a. Translucent banded planetary rings (e.g. Jovian) with analytic planet shadow
        if planet.enabled && planet.has_rings {
            self.planet_gfx
                .draw_rings(gl, scene.view_proj, scene.camera_pos, planet);
        }

        // 4b. True 3D Plasma-Shell Extrusion Pass wrapping every instanced part contour
        //     (2 concentric additive layers: inner Billig bow shock + outer turbulent ionization wake)
        if plasma.intensity > 0.01 && has_instanced && !is_map_mode && !is_hangar {
            self.instanced_gfx.draw_plasma_shell_pass(
                gl,
                scene.view_proj,
                scene.camera_pos,
                &plasma,
                saved_frame.hdr_active,
                &scene.instanced_batches,
            );
        }

        // 5. HDR Additive luminous engine exhaust plumes, Mach diamonds & reentry plasma bow shock
        //    Uses its own dedicated `additive_vbo`/`additive_vao` (zero overwrite of `solid_vbo`!).
        if !scene.additive_vertices.is_empty() {
            gl.enable(glow::DEPTH_TEST);
            gl.depth_func(glow::LESS);
            gl.enable(glow::BLEND);
            gl.blend_func(glow::SRC_ALPHA, glow::ONE);
            gl.depth_mask(false);
            gl.disable(glow::CULL_FACE);

            gl.use_program(Some(self.solid_program));
            if let Some(loc) = &self.solid_uniforms.view_proj {
                gl.uniform_matrix_4_f32_slice(Some(loc), false, vp);
            }
            if let Some(loc) = &self.solid_uniforms.camera_pos {
                gl.uniform_3_f32(
                    Some(loc),
                    scene.camera_pos.x,
                    scene.camera_pos.y,
                    scene.camera_pos.z,
                );
            }
            if let Some(loc) = &self.solid_uniforms.additive_mode {
                gl.uniform_1_f32(Some(loc), 1.0);
            }
            if let Some(loc) = &self.solid_uniforms.hdr_enabled {
                gl.uniform_1_f32(Some(loc), if saved_frame.hdr_active { 1.0 } else { 0.0 });
            }
            if let Some(loc) = &self.solid_uniforms.time_s {
                gl.uniform_2_f32(Some(loc), phase(planet.time_s, 1.), (planet.time_s * 6.).rem_euclid(160.) as f32);
            }
            gl.bind_vertex_array(Some(self.additive_vao));
            gl.draw_arrays(glow::TRIANGLES, 0, scene.additive_vertices.len() as i32);
            gl.depth_mask(true);
        }

        // 5b. Resolve scene depth EARLY before transparent particles so smoke/fire depth-fade cleanly!
        if !scene.particles.is_empty() {
            if saved_frame.hdr_active {
                self.post_fx.resolve_depth_early(gl);
            }
            let (vp_w, vp_h) = self
                .post_fx
                .viewport_size()
                .unwrap_or((saved_frame.prev_viewport[2], saved_frame.prev_viewport[3]));
            let particle_env = ParticleRenderEnv {
                depth_tex: if saved_frame.hdr_active {
                    self.post_fx.resolved_depth_texture()
                } else {
                    None
                },
                near_far: (scene.near_plane.max(0.05), scene.far_plane.max(10.0)),
                viewport: (vp_w.max(1) as f32, vp_h.max(1) as f32),
                engine_light_pos: eng_light_pos,
                engine_light_color: eng_light_col,
            };
            self.particles_gfx.draw_uploaded(
                gl,
                scene.view_proj,
                scene.camera_pos,
                sun_dir,
                planet.time_s,
                particle_count,
                &particle_env,
            );
        }

        // 6. Orbital trajectory curves, hangar floor grid, CoM/CoP crosshairs
        if !scene.line_vertices.is_empty() {
            gl.enable(glow::DEPTH_TEST);
            gl.depth_func(glow::LESS);
            gl.enable(glow::BLEND);
            gl.blend_func(glow::SRC_ALPHA, glow::ONE_MINUS_SRC_ALPHA);
            gl.disable(glow::CULL_FACE);

            gl.use_program(Some(self.line_program));
            if let Some(loc) = &self.line_uniforms.view_proj {
                gl.uniform_matrix_4_f32_slice(Some(loc), false, vp);
            }
            gl.bind_vertex_array(Some(self.line_vao));
            gl.draw_arrays(glow::LINES, 0, scene.line_vertices.len() as i32);
        }

        // 7. Depth-Based SSAO + Dual-Scale HDR Bloom + ACES Filmic Composite to caller FBO
        let settings = self.graphics_settings.get();
        let bloom_scale = settings.bloom_scale.clamp(0.0, 1.5);
        let bloom_strength = (if is_map_mode { 0.24 } else { 0.34 }) * bloom_scale;
        let vignette_strength = if is_map_mode { 0.08 } else { 0.14 };
        let skip_fxaa_cas = is_map_mode || is_hangar || settings.msaa_samples == 1;
        // Smart SSAO gating: skip when disabled in GraphicsSettings, in Map mode (all 11 bodies!),
        // OR distant high-orbit views (`altitude_norm > 0.7 && cam_dist > 110m`) where SSAO already outputs 1.0!
        let cam_dist = scene.camera_pos.length();
        let ssao_strength = if !settings.ssao_enabled
            || is_map_mode
            || (planet.enabled && planet.altitude_norm > 0.7 && cam_dist > 110.0)
        {
            0.0
        } else if is_hangar {
            0.52 // crisp contact shadows on VAB deck & part seams
        } else {
            0.42 // crisp contact occlusion on rocket interstages & launchpad
        };
        let (near_plane, far_plane) = (scene.near_plane.max(0.05), scene.far_plane.max(10.0));
        let viewport=[saved_frame.prev_viewport[2],saved_frame.prev_viewport[3]];
        let hdr=saved_frame.hdr_active;
        let scene_size=if hdr { self.post_fx.viewport_size().map(|(w,h)|[w,h]).unwrap_or(viewport) } else { viewport };
        self.last_passes.set(Some(PassReadback{
            frame:self.timers.frame_id(),
            settings: GraphicsSettings{
                render_scale: if hdr { if is_hangar { 1.0 } else { settings.render_scale } } else { 1.0 },
                msaa_samples: if hdr {self.post_fx.active_samples()}else{1},
                shadows_enabled:shadow_active,
                ssao_enabled:hdr && ssao_strength>0.,
                bloom_scale:if hdr {bloom_scale}else{0.},
            },viewport,scene:scene_size,hdr
        }));
        self.timers.next(gl, frame_stats::POST);
        self.post_fx.end_hdr_and_composite(
            gl,
            saved_frame,
            bloom_strength,
            vignette_strength,
            ssao_strength,
            near_plane,
            far_plane,
            skip_fxaa_cas,
        );

        // Restore GL state cleanly for egui
        gl.bind_vertex_array(None);
        gl.bind_buffer(glow::ARRAY_BUFFER, None);
        gl.bind_buffer(glow::ELEMENT_ARRAY_BUFFER, None);
        gl.use_program(None);
        gl.depth_mask(true);
        gl.disable(glow::DEPTH_TEST);
        gl.disable(glow::CULL_FACE);
        gl.cull_face(glow::BACK);
        gl.disable(glow::PROGRAM_POINT_SIZE);
        gl.disable(glow::POLYGON_OFFSET_FILL);
        gl.enable(glow::BLEND);
        gl.blend_func(glow::SRC_ALPHA, glow::ONE_MINUS_SRC_ALPHA);
    }

    pub fn destroy(&self, gl: &glow::Context) {
        self.planet_gfx.destroy(gl);
        self.instanced_gfx.destroy(gl);
        self.particles_gfx.destroy(gl);
        unsafe{self.timers.destroy(gl);}
        self.post_fx.destroy(gl);
        unsafe {
            if let Some(sm) = &self.shadow_map {
                sm.destroy(gl);
            }
            gl.delete_program(self.solid_program);
            gl.delete_program(self.line_program);
            gl.delete_vertex_array(self.solid_vao);
            gl.delete_buffer(self.solid_vbo);
            gl.delete_vertex_array(self.additive_vao);
            gl.delete_buffer(self.additive_vbo);
            gl.delete_vertex_array(self.line_vao);
            gl.delete_buffer(self.line_vbo);
        }
    }
}

/// Build a tight, texel-snapped orthographic light-space view-projection matrix aligned along `sun_dir`.
fn compute_shadow_light_vp(focus: Vec3, sun_dir: Vec3, half_extent: f32) -> Mat4 {
    let l = sun_dir
        .try_normalize()
        .unwrap_or_else(|| Vec3::new(0.58, 0.78, 0.44).normalize());
    let up = if l.y.abs() > 0.96 { Vec3::Z } else { Vec3::Y };
    let dist = half_extent * 2.4;
    let mut light_view = Mat4::look_at_rh(focus + l * dist, focus, up);

    // Snap orthographic shadow grid to texel increments in light space to prevent shadow-edge swimming
    let texel_world = (2.0 * half_extent) / (SHADOW_MAP_SIZE as f32);
    let origin_ls = light_view.transform_point3(focus);
    let snap_x = (origin_ls.x / texel_world).round() * texel_world - origin_ls.x;
    let snap_y = (origin_ls.y / texel_world).round() * texel_world - origin_ls.y;
    light_view = Mat4::from_translation(Vec3::new(snap_x, snap_y, 0.0)) * light_view;

    let light_proj = Mat4::orthographic_rh_gl(
        -half_extent,
        half_extent,
        -half_extent,
        half_extent,
        0.5,
        dist * 2.4,
    );
    light_proj * light_view
}

/// Re-upload streaming vertex bytes using buffer orphaning (`glBufferData(NULL)` + `glBufferSubData`)
/// so Mesa Intel Iris never stalls waiting for the previous frame's draws to retire!
#[inline]
unsafe fn upload_stream_vbo(
    gl: &glow::Context,
    vbo: glow::Buffer,
    cap: &Cell<usize>,
    bytes: &[u8],
) {
    gl.bind_buffer(glow::ARRAY_BUFFER, Some(vbo));
    let len = bytes.len();
    if len == 0 {
        return;
    }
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

pub(crate) unsafe fn compile_program(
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
        return Err(format!("Vertex shader compile error: {log}"));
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
        return Err(format!("Fragment shader compile error: {log}"));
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
        return Err(format!("Shader program link error: {log}"));
    }
    Ok(program)
}
