#[path = "planet_gfx.rs"]
pub mod planet_gfx;
#[path = "post_fx.rs"]
mod post_fx;

pub use planet_gfx::{PlanetGfx, PlanetRenderParams};

use crate::scene::{LineVertex, MeshVertex, SceneGeometry};
use glam::{Mat4, Vec3};
use glow::HasContext;
use post_fx::PostFxPipeline;
use std::cell::Cell;
use std::mem::size_of;

const SHADOW_MAP_SIZE: i32 = 2048;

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

out vec3 v_world_pos;
out vec3 v_normal;
out vec4 v_color;
out vec3 v_view_dir;
out vec4 v_light_space_pos;

void main() {
    v_world_pos = a_pos;
    v_normal = a_normal;
    v_color = a_color;
    v_view_dir = u_camera_pos - a_pos;
    v_light_space_pos = u_light_vp * vec4(a_pos, 1.0);
    gl_Position = u_view_proj * vec4(a_pos, 1.0);
}
"#;

const SOLID_FRAG_SRC: &str = r#"#version 330 core
in vec3 v_world_pos;
in vec3 v_normal;
in vec4 v_color;
in vec3 v_view_dir;
in vec4 v_light_space_pos;

uniform vec3 u_sun_dir;
uniform vec3 u_earth_up;
uniform float u_earthshine_strength;
uniform float u_additive_mode;
uniform float u_hdr_enabled;
uniform float u_shadow_enabled;
uniform float u_time_s;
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

// Procedural aerospace sheet-metal panel seams, rivets, and brushed grain on one 2D projection plane
// Returns: x = panel groove darkening [0..1], y = rivet dimple [0..1], z = brushed grain [-0.5..0.5], w = normal slope hint
vec4 panel_detail_2d(vec2 uv, float metallic) {
    // Sheet-metal panel grid (~1.1 m horizontal x 1.65 m vertical aerospace skin panels)
    vec2 cell_uv = uv * vec2(0.90, 0.62);
    vec2 g = fract(cell_uv);
    vec2 cell_id = floor(cell_uv);

    // Distance to panel seam edges
    float dx = min(g.x, 1.0 - g.x);
    float dy = min(g.y, 1.0 - g.y);
    float seam_x = 1.0 - smoothstep(0.008, 0.028, dx);
    float seam_y = 1.0 - smoothstep(0.007, 0.025, dy);
    float seam = max(seam_x, seam_y);

    // Subtle bevel highlight just beside the seam
    float bevel = (smoothstep(0.015, 0.045, dy) - smoothstep(0.045, 0.09, dy)) * 0.55;

    // Rivet line inset slightly from panel borders
    vec2 riv_uv = fract(cell_uv * 10.0);
    float riv_dot = 1.0 - smoothstep(0.14, 0.28, length(riv_uv - 0.5));
    float near_edge_x = (1.0 - smoothstep(0.04, 0.095, abs(dx - 0.055)));
    float near_edge_y = (1.0 - smoothstep(0.04, 0.095, abs(dy - 0.055)));
    float rivets = riv_dot * max(near_edge_x, near_edge_y);

    // Anisotropic brushed stainless steel / machined aluminum grain + subtle per-panel tint variance
    float brush = vnoise2(vec2(uv.x * 34.0, uv.y * 4.5)) - 0.5;
    float micro = vnoise2(uv * 18.0) - 0.5;
    float panel_var = (hash21(cell_id) - 0.5) * mix(0.025, 0.055, metallic);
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

    // Outside shadow frustum -> fully lit
    if (proj.z > 1.0 || proj.z < 0.0 || proj.x < 0.0 || proj.x > 1.0 || proj.y < 0.0 || proj.y > 1.0) {
        return 1.0;
    }

    float ndotl = max(dot(n, l), 0.0);
    float bias = max(0.00055, 0.0024 * (1.0 - ndotl));

    vec2 texel = 1.0 / vec2(textureSize(u_shadow_map, 0));
    float shadow = 0.0;

    // 3x3 PCF kernel with subtle circular weighting for soft crisp aerospace shadow edges
    for (int y = -1; y <= 1; ++y) {
        for (int x = -1; x <= 1; ++x) {
            vec2 offset = vec2(float(x), float(y)) * texel * 1.15;
            float pcf_depth = texture(u_shadow_map, proj.xy + offset).r;
            shadow += (proj.z - bias <= pcf_depth) ? 1.0 : 0.0;
        }
    }
    shadow /= 9.0;

    // Smooth fade near shadow-map frustum edges so there is never a hard cutoff line on terrain/pad
    vec2 edge_d = min(proj.xy, vec2(1.0) - proj.xy);
    float edge_fade = smoothstep(0.0, 0.06, min(edge_d.x, edge_d.y));
    return mix(1.0, shadow, edge_fade);
}

void main() {
    vec3 n = normalize(v_normal);
    vec3 view_vec = v_view_dir;
    float cam_dist = length(view_vec);
    vec3 v = view_vec / max(cam_dist, 1e-5);

    if (u_additive_mode > 0.5) {
        // Volumetric Fresnel core + feathered plume silhouette + animated Mach-shock shimmer
        float ndotv = abs(dot(n, v));
        float rim = pow(1.0 - ndotv, 1.45);
        float core = pow(ndotv, 1.12);

        // High-frequency combustion shimmer traveling along plume world axis
        float shimmer_wave = sin(v_world_pos.y * 5.2 + u_time_s * 38.0) * 0.5 + 0.5;
        float shimmer_fine = sin(v_world_pos.y * 13.5 - u_time_s * 62.0 + v_world_pos.x * 4.0) * 0.5 + 0.5;
        float shimmer = mix(0.90, 1.16, shimmer_wave * 0.65 + shimmer_fine * 0.35);

        float base_glow = mix(0.28, 1.15, rim * 0.58 + core * 0.62);
        // True HDR intensity (> 1.0, up to ~2.2x in core) when rendering to RGBA16F so bloom wraps plumes!
        float hdr_boost = mix(1.0, mix(1.25, 2.25, core), u_hdr_enabled);
        vec3 col = v_color.rgb * base_glow * shimmer * hdr_boost;
        frag_color = vec4(col, 0.88);
        return;
    }

    vec3 l = normalize(u_sun_dir);
    vec3 up_dir = normalize(u_earth_up);
    vec3 albedo = v_color.rgb;
    float emissive = clamp(v_color.a, 0.0, 1.0);

    // Infer plausible spacecraft material properties (metallic fuselage/nozzles vs matte painted tanks)
    float max_c = max(albedo.r, max(albedo.g, albedo.b));
    float min_c = min(albedo.r, min(albedo.g, albedo.b));
    float sat = (max_c - min_c) / max(max_c, 1e-4);
    float metallic = clamp((1.0 - sat * 1.45) * smoothstep(0.18, 0.88, max_c), 0.10, 0.88);
    float roughness = mix(0.48, 0.17, metallic);

    // --- Procedural Tri-Planar Aerospace Surface Micro-Detail (zero aliasing via distance LOD) ---
    // Active on rocket/pad/VAB scale (< 140 m); cleanly fades out at orbital/map distances!
    float detail_lod = (1.0 - smoothstep(22.0, 115.0, cam_dist)) * (1.0 - emissive * 0.85);
    float micro_ao = 1.0;
    vec3 shaded_n = n;

    if (detail_lod > 0.01) {
        vec3 bw = abs(n);
        bw = pow(bw, vec3(4.0));
        bw /= max(bw.x + bw.y + bw.z, 1e-5);

        vec4 dx_p = panel_detail_2d(v_world_pos.zy, metallic);
        vec4 dy_p = panel_detail_2d(v_world_pos.xz, metallic);
        vec4 dz_p = panel_detail_2d(v_world_pos.xy, metallic);
        vec4 det = dx_p * bw.x + dy_p * bw.y + dz_p * bw.z;

        float seam = det.x * detail_lod;
        float rivets = det.y * detail_lod;
        float grain = det.z * detail_lod;
        float bevel = det.w * detail_lod;

        // Circumferential weld seams & vertical tank stringer ribs on cylindrical spacecraft hulls
        float horiz_band = 1.0 - smoothstep(0.012, 0.038, abs(fract(v_world_pos.y * 0.55) - 0.5));
        float weld_seam = horiz_band * (1.0 - abs(n.y)) * detail_lod * 0.65;
        float total_seam = clamp(seam * 0.85 + weld_seam, 0.0, 1.0);

        // Painted thermal/cryo-foam micro-roughness (orange/white/yellow tanks) vs brushed bare steel
        float foam_tex = (vnoise2(v_world_pos.xz * 7.5 + v_world_pos.y * 5.2) - 0.5) * (1.0 - metallic) * detail_lod;

        // Subtle heat patina / exhaust soot darkening on dark metallic lower nozzles
        float dark_metal = smoothstep(0.42, 0.16, max_c) * (1.0 - sat);
        float patina = vnoise2(v_world_pos.xy * 2.8 + v_world_pos.zy * 2.8) * dark_metal * detail_lod;

        // Modulate albedo, roughness, and subtle micro-AO cleanly
        albedo *= 1.0 - total_seam * 0.14 - rivets * 0.07 + bevel * 0.04 + grain * 0.09 - patina * 0.10;
        albedo = max(albedo, vec3(0.01));

        roughness = clamp(
            roughness + total_seam * 0.18 + rivets * 0.10 + foam_tex * 0.14 - grain * 0.08 * metallic + patina * 0.12,
            0.09,
            0.88
        );
        micro_ao = 1.0 - total_seam * 0.18 - rivets * 0.08;

        // Analytical normal perturbation from panel bevels & brushed grain (zero extra texture taps!)
        vec3 up_ref = abs(n.y) < 0.94 ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0);
        vec3 t_u = normalize(cross(up_ref, n));
        vec3 t_v = cross(n, t_u);
        float bump_u = (grain * 0.14 + foam_tex * 0.16) * (0.35 + 0.65 * detail_lod);
        float bump_v = ((bevel - total_seam * 0.6) * 0.18 + rivets * 0.12) * detail_lod;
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
    vec3 fresnel = f0 + (1.0 - f0) * pow(1.0 - vdoth, 5.0);

    vec3 spec_brdf = (d_ggx * g_smith * fresnel) / max(4.0 * ndotv * ndotl, 0.02);
    // Slight HDR specular headroom on sunlit bare aluminum/stainless steel
    vec3 spec_clamped = min(spec_brdf, vec3(mix(2.2, 4.0, u_hdr_enabled)));
    vec3 kd = (vec3(1.0) - fresnel) * (1.0 - metallic * 0.65);
    vec3 sun_color = vec3(1.08, 1.03, 0.96);
    vec3 direct = (kd * albedo * 0.98 + spec_clamped * 0.78) * sun_color * ndotl * shadow;

    // Subtle secondary rim highlight along sunlit metallic silhouettes (masked softly by shadow)
    float fresnel_view = pow(1.0 - ndotv, 4.0);
    float rim_sun = smoothstep(-0.25, 0.55, ndotl_raw);
    vec3 rim_light = mix(vec3(0.42, 0.68, 1.0), sun_color, 0.55)
        * fresnel_view * rim_sun * (0.15 + 0.26 * metallic) * (0.35 + 0.65 * shadow);

    // Hemisphere ambient fill + sky reflection gradient on bare metal
    float hemi_up = dot(shaded_n, up_dir) * 0.5 + 0.5;
    vec3 hemi_col = mix(vec3(0.09, 0.10, 0.12), vec3(0.22, 0.26, 0.32), hemi_up);
    vec3 ambient = albedo * hemi_col * (1.0 - metallic * 0.32) * micro_ao;

    // Subtle environment sky/hangar reflection on unpainted metallic hulls
    vec3 r_dir = reflect(-v, shaded_n);
    float r_up = dot(r_dir, up_dir) * 0.5 + 0.5;
    vec3 env_sky = mix(vec3(0.08, 0.10, 0.14), vec3(0.32, 0.44, 0.62), smoothstep(0.15, 0.92, r_up));
    ambient += f0 * env_sky * metallic * (1.0 - roughness) * 0.34 * micro_ao;

    // Earthshine upward bounce light from the sunlit planet below when in flight/orbit!
    float nadir_facing = clamp(dot(shaded_n, -up_dir) * 0.72 + 0.28, 0.0, 1.0);
    float planet_sunlit = smoothstep(-0.22, 0.45, dot(up_dir, l));
    vec3 earth_bounce_tint = mix(vec3(0.10, 0.22, 0.42), vec3(0.24, 0.52, 0.94), planet_sunlit);
    vec3 earthshine = (albedo * 0.55 + f0 * 0.45) * earth_bounce_tint * nadir_facing * u_earthshine_strength * 0.42 * micro_ao;

    // Specular reflection of Earthshine on downward-facing bare metal
    float r_nadir = pow(max(dot(r_dir, -up_dir), 0.0), mix(3.0, 9.0, metallic));
    earthshine += f0 * earth_bounce_tint * r_nadir * u_earthshine_strength * (0.30 * metallic);

    // Reentry / aerodynamic heating glow detection (orange-red hot nosecones/leading edges -> HDR bloom!)
    float heat_sig = smoothstep(0.32, 0.68, albedo.r - albedo.b) * smoothstep(0.68, 0.96, albedo.r);
    vec3 heat_emissive = vec3(1.25, 0.42, 0.08) * heat_sig * mix(0.32, 0.95, u_hdr_enabled) * u_earthshine_strength;

    vec3 hdr_lit = (ambient + direct + earthshine + rim_light + heat_emissive) * 1.06;

    if (u_hdr_enabled > 0.5) {
        // Leave HDR radiance unclamped for RGBA16F bloom + ACES composite!
        // Emissive lights/markers push mildly > 1.0 so they receive a crisp halo.
        vec3 final_hdr = mix(hdr_lit, albedo * 1.45, emissive);
        frag_color = vec4(max(final_hdr, vec3(0.0)), 1.0);
    } else {
        // Direct-to-SDR fallback path (if driver lacks RGBA16F FBO support)
        vec3 lit = aces_tonemap(hdr_lit * 1.06);
        vec3 final_rgb = mix(lit, albedo * 1.15, emissive);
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
    earth_up: Option<glow::UniformLocation>,
    earthshine_strength: Option<glow::UniformLocation>,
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

/// Next-gen OpenGL 3.3+ custom 3D renderer running inside `egui::PaintCallback`.
/// Features:
/// - 2048x2048 real-time directional shadow mapping with 3x3 PCF soft shadows
/// - HDR (`RGBA16F`) offscreen scene rendering + dual-scale separable Gaussian bloom + ACES Filmic composite
/// - Procedural tri-planar aerospace PBR surface micro-detail (panel seams, rivets, brushed steel, cryo-foam)
/// - GPU-accelerated photorealistic procedural 3D Earth, local terrain clipmap, Rayleigh/Mie atmosphere & starfield
pub struct GlSceneRenderer {
    planet_gfx: PlanetGfx,
    post_fx: PostFxPipeline,
    shadow_map: Option<ShadowMap>,
    solid_program: glow::Program,
    solid_uniforms: SolidUniforms,
    line_program: glow::Program,
    line_uniforms: LineUniforms,
    solid_vao: glow::VertexArray,
    solid_vbo: glow::Buffer,
    solid_vbo_cap: Cell<usize>,
    line_vao: glow::VertexArray,
    line_vbo: glow::Buffer,
    line_vbo_cap: Cell<usize>,
}

impl GlSceneRenderer {
    pub fn new(gl: &glow::Context) -> Result<Self, String> {
        unsafe {
            let planet_gfx = PlanetGfx::new(gl)?;
            let post_fx = PostFxPipeline::new(gl)?;
            let shadow_map = ShadowMap::new(gl).ok();
            let solid_program = compile_program(gl, SOLID_VERT_SRC, SOLID_FRAG_SRC)?;
            let line_program = compile_program(gl, LINE_VERT_SRC, LINE_FRAG_SRC)?;

            let solid_uniforms = SolidUniforms {
                view_proj: gl.get_uniform_location(solid_program, "u_view_proj"),
                light_vp: gl.get_uniform_location(solid_program, "u_light_vp"),
                sun_dir: gl.get_uniform_location(solid_program, "u_sun_dir"),
                camera_pos: gl.get_uniform_location(solid_program, "u_camera_pos"),
                earth_up: gl.get_uniform_location(solid_program, "u_earth_up"),
                earthshine_strength: gl.get_uniform_location(solid_program, "u_earthshine_strength"),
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
                post_fx,
                shadow_map,
                solid_program,
                solid_uniforms,
                line_program,
                line_uniforms,
                solid_vao,
                solid_vbo,
                solid_vbo_cap: Cell::new(0),
                line_vao,
                line_vbo,
                line_vbo_cap: Cell::new(0),
            })
        }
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

    /// Shared-reference variant so callers holding `Arc<Mutex<...>>` or `&GlSceneRenderer` can pass `PlanetRenderParams`.
    pub fn paint_with_planet(
        &self,
        gl: &glow::Context,
        scene: &SceneGeometry,
        planet: &PlanetRenderParams,
    ) {
        unsafe {
            let vp = scene.view_proj.to_cols_array();
            let is_map_mode = planet.enabled && planet.radius <= 50_000.0;

            let sun_dir = if planet.enabled {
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

            // Upload solid vertex buffer ONCE before shadow + main color passes to avoid duplicate CPU->GPU transfer!
            let has_solids = !scene.solid_vertices.is_empty();
            if has_solids {
                upload_stream_vbo(
                    gl,
                    self.solid_vbo,
                    &self.solid_vbo_cap,
                    bytemuck::cast_slice(&scene.solid_vertices),
                );
            }

            // Capture caller FBO/viewport/scissor & lazily bind HDR RGBA16F offscreen FBO
            let saved_frame = self.post_fx.begin_hdr_pass(gl);

            // 0. Real-Time 2048x2048 Directional Shadow Pass (Hangar & Flight, skipped in Map mode)
            let mut light_vp = Mat4::IDENTITY;
            let mut shadow_active = false;
            if has_solids && !is_map_mode {
                if let Some(sm) = &self.shadow_map {
                    let focus = if planet.enabled {
                        Vec3::ZERO
                    } else {
                        Vec3::new(0.0, -3.0, 0.0)
                    };
                    let half_extent = if planet.enabled { 48.0_f32 } else { 28.0_f32 };
                    light_vp = compute_shadow_light_vp(focus, sun_dir, half_extent);

                    let active_fbo = gl.get_parameter_framebuffer(glow::FRAMEBUFFER_BINDING);
                    let mut active_vp = [0_i32; 4];
                    gl.get_parameter_i32_slice(glow::VIEWPORT, &mut active_vp);
                    let active_scissor = gl.is_enabled(glow::SCISSOR_TEST);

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

                    gl.use_program(Some(sm.program));
                    if let Some(loc) = &sm.uniforms.light_vp {
                        let lvp = light_vp.to_cols_array();
                        gl.uniform_matrix_4_f32_slice(Some(loc), false, &lvp);
                    }
                    gl.bind_vertex_array(Some(self.solid_vao));
                    gl.draw_arrays(glow::TRIANGLES, 0, scene.solid_vertices.len() as i32);

                    gl.disable(glow::POLYGON_OFFSET_FILL);
                    gl.color_mask(true, true, true, true);
                    gl.bind_framebuffer(glow::FRAMEBUFFER, active_fbo);
                    gl.viewport(active_vp[0], active_vp[1], active_vp[2], active_vp[3]);
                    if active_scissor {
                        gl.enable(glow::SCISSOR_TEST);
                    }

                    shadow_active = true;
                }
            }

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

            // 1. Background sky dome / Milky Way / Sun corona + 3D multi-magnitude starfield
            if planet.draw_stars || planet.enabled {
                self.planet_gfx
                    .draw_background(gl, scene.view_proj, scene.camera_pos, planet);
            }

            // 2. Photorealistic procedural 3D Earth + Local Curved Terrain Clipmap
            if planet.enabled {
                self.planet_gfx
                    .draw_earth(gl, scene.view_proj, scene.camera_pos, planet);
            }

            // 3. Opaque Shadow-Mapped PBR 3D meshes with Procedural Tri-Planar Aerospace Detail
            if has_solids {
                let earth_up = if planet.enabled {
                    (scene.camera_pos - planet.center)
                        .try_normalize()
                        .unwrap_or(Vec3::Y)
                } else {
                    Vec3::Y
                };
                let earthshine_strength = if planet.enabled {
                    let dist_r =
                        (scene.camera_pos - planet.center).length() / planet.radius.max(1.0);
                    (1.35 / (dist_r * dist_r).max(1.0)).clamp(0.08, 1.0)
                } else {
                    0.0
                };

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
                if let Some(loc) = &self.solid_uniforms.earth_up {
                    gl.uniform_3_f32(Some(loc), earth_up.x, earth_up.y, earth_up.z);
                }
                if let Some(loc) = &self.solid_uniforms.earthshine_strength {
                    gl.uniform_1_f32(Some(loc), earthshine_strength);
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
                    gl.uniform_1_f32(Some(loc), planet.time_s);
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

            // 4. Outer Rayleigh/Mie atmospheric limb halo shell (additive, depth-tested against Earth & rocket)
            if planet.enabled {
                self.planet_gfx
                    .draw_atmosphere(gl, scene.view_proj, scene.camera_pos, planet);
            }

            // 5. HDR Additive luminous engine exhaust plumes, Mach diamonds & reentry plasma bow shock
            if !scene.additive_vertices.is_empty() {
                gl.enable(glow::DEPTH_TEST);
                gl.depth_func(glow::LESS);
                gl.enable(glow::BLEND);
                gl.blend_func(glow::SRC_ALPHA, glow::ONE);
                gl.depth_mask(false);
                gl.disable(glow::CULL_FACE);

                gl.use_program(Some(self.solid_program));
                if let Some(loc) = &self.solid_uniforms.view_proj {
                    gl.uniform_matrix_4_f32_slice(Some(loc), false, &vp);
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
                    gl.uniform_1_f32(Some(loc), planet.time_s);
                }
                gl.bind_vertex_array(Some(self.solid_vao));
                upload_stream_vbo(
                    gl,
                    self.solid_vbo,
                    &self.solid_vbo_cap,
                    bytemuck::cast_slice(&scene.additive_vertices),
                );
                gl.draw_arrays(glow::TRIANGLES, 0, scene.additive_vertices.len() as i32);
                gl.depth_mask(true);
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
                    gl.uniform_matrix_4_f32_slice(Some(loc), false, &vp);
                }
                gl.bind_vertex_array(Some(self.line_vao));
                upload_stream_vbo(
                    gl,
                    self.line_vbo,
                    &self.line_vbo_cap,
                    bytemuck::cast_slice(&scene.line_vertices),
                );
                gl.draw_arrays(glow::LINES, 0, scene.line_vertices.len() as i32);
            }

            // 7. Multi-pass HDR Bloom (1/2 + 1/4 separable Gaussian) + ACES Filmic Composite to caller FBO
            let bloom_strength = if is_map_mode { 0.24 } else { 0.34 };
            let vignette_strength = if is_map_mode { 0.08 } else { 0.14 };
            self.post_fx.end_hdr_and_composite(
                gl,
                &saved_frame,
                bloom_strength,
                vignette_strength,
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
    }

    pub fn destroy(&self, gl: &glow::Context) {
        self.planet_gfx.destroy(gl);
        self.post_fx.destroy(gl);
        unsafe {
            if let Some(sm) = &self.shadow_map {
                sm.destroy(gl);
            }
            gl.delete_program(self.solid_program);
            gl.delete_program(self.line_program);
            gl.delete_vertex_array(self.solid_vao);
            gl.delete_buffer(self.solid_vbo);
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

/// Re-upload streaming vertex bytes without reallocating GPU storage whenever the data fits in `cap`.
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
    if len <= cap.get() {
        gl.buffer_sub_data_u8_slice(glow::ARRAY_BUFFER, 0, bytes);
    } else {
        gl.buffer_data_u8_slice(glow::ARRAY_BUFFER, bytes, glow::STREAM_DRAW);
        cap.set(len);
    }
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
