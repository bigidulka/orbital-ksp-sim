#[path = "planet_gfx.rs"]
pub mod planet_gfx;

pub use planet_gfx::{PlanetGfx, PlanetRenderParams};

use crate::scene::{LineVertex, MeshVertex, SceneGeometry};
use glam::Vec3;
use glow::HasContext;
use std::cell::Cell;
use std::mem::size_of;

const SOLID_VERT_SRC: &str = r#"#version 330 core
layout (location = 0) in vec3 a_pos;
layout (location = 1) in vec3 a_normal;
layout (location = 2) in vec4 a_color;

uniform mat4 u_view_proj;
uniform vec3 u_camera_pos;

out vec3 v_world_pos;
out vec3 v_normal;
out vec4 v_color;
out vec3 v_view_dir;

void main() {
    v_world_pos = a_pos;
    v_normal = a_normal;
    v_color = a_color;
    v_view_dir = u_camera_pos - a_pos;
    gl_Position = u_view_proj * vec4(a_pos, 1.0);
}
"#;

const SOLID_FRAG_SRC: &str = r#"#version 330 core
in vec3 v_world_pos;
in vec3 v_normal;
in vec4 v_color;
in vec3 v_view_dir;

uniform vec3 u_sun_dir;
uniform vec3 u_earth_up;
uniform float u_earthshine_strength;
uniform float u_additive_mode;

out vec4 frag_color;

vec3 aces_tonemap(vec3 x) {
    const float a = 2.51;
    const float b = 0.03;
    const float c = 2.43;
    const float d = 0.59;
    const float e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0);
}

void main() {
    vec3 n = normalize(v_normal);
    vec3 v = normalize(v_view_dir);

    if (u_additive_mode > 0.5) {
        // Volumetric Fresnel core + feathered plume silhouette for engine exhaust & bow shock
        float ndotv = abs(dot(n, v));
        float rim = pow(1.0 - ndotv, 1.45);
        float core = pow(ndotv, 1.15);
        float glow = mix(0.24, 1.08, rim * 0.65 + core * 0.55);
        frag_color = vec4(v_color.rgb * glow, 0.88);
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
    float metallic = clamp((1.0 - sat * 1.45) * smoothstep(0.18, 0.88, max_c), 0.12, 0.86);
    float roughness = mix(0.46, 0.19, metallic);

    float ndotl_raw = dot(n, l);
    float ndotl = max(ndotl_raw, 0.0);
    float ndotv = max(dot(n, v), 0.001);
    vec3 h = normalize(l + v);
    float ndoth = max(dot(n, h), 0.0);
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
    vec3 kd = (vec3(1.0) - fresnel) * (1.0 - metallic * 0.65);
    vec3 sun_color = vec3(1.06, 1.02, 0.96);
    vec3 direct = (kd * albedo * 0.96 + spec_brdf * 0.72) * sun_color * ndotl;

    // Subtle secondary rim highlight along sunlit metallic silhouettes
    float fresnel_view = pow(1.0 - ndotv, 4.0);
    float rim_sun = smoothstep(-0.25, 0.55, ndotl_raw);
    vec3 rim_light = mix(vec3(0.42, 0.68, 1.0), sun_color, 0.55) * fresnel_view * rim_sun * (0.16 + 0.24 * metallic);

    // Hemisphere ambient fill (cool sky zenith / dark pad or space nadir)
    float hemi_up = dot(n, up_dir) * 0.5 + 0.5;
    vec3 hemi_col = mix(vec3(0.08, 0.09, 0.11), vec3(0.20, 0.24, 0.30), hemi_up);
    vec3 ambient = albedo * hemi_col * (1.0 - metallic * 0.32);

    // Earthshine upward bounce light from the sunlit planet below when in flight/orbit!
    float nadir_facing = clamp(dot(n, -up_dir) * 0.72 + 0.28, 0.0, 1.0);
    float planet_sunlit = smoothstep(-0.22, 0.45, dot(up_dir, l));
    vec3 earth_bounce_tint = mix(vec3(0.10, 0.22, 0.42), vec3(0.24, 0.52, 0.94), planet_sunlit);
    vec3 earthshine = (albedo * 0.55 + f0 * 0.45) * earth_bounce_tint * nadir_facing * u_earthshine_strength * 0.42;

    // Subtle specular reflection of Earthshine on downward-facing bare metal
    vec3 r_dir = reflect(-v, n);
    float r_nadir = pow(max(dot(r_dir, -up_dir), 0.0), mix(3.0, 9.0, metallic));
    earthshine += f0 * earth_bounce_tint * r_nadir * u_earthshine_strength * (0.28 * metallic);

    // Reentry / aerodynamic heating glow detection (orange-red hot nosecones/leading edges)
    float heat_sig = smoothstep(0.32, 0.68, albedo.r - albedo.b) * smoothstep(0.68, 0.96, albedo.r);
    vec3 heat_emissive = vec3(1.0, 0.36, 0.07) * heat_sig * 0.32 * u_earthshine_strength;

    vec3 lit = aces_tonemap((ambient + direct + earthshine + rim_light + heat_emissive) * 1.12);
    vec3 final_rgb = mix(lit, albedo * 1.15, emissive);
    frag_color = vec4(clamp(final_rgb, 0.0, 1.0), 1.0);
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

struct SolidUniforms {
    view_proj: Option<glow::UniformLocation>,
    sun_dir: Option<glow::UniformLocation>,
    camera_pos: Option<glow::UniformLocation>,
    earth_up: Option<glow::UniformLocation>,
    earthshine_strength: Option<glow::UniformLocation>,
    additive_mode: Option<glow::UniformLocation>,
}

struct LineUniforms {
    view_proj: Option<glow::UniformLocation>,
}

/// Lean OpenGL 3.3+ custom 3D renderer running inside `egui::PaintCallback`.
/// Supports GPU-accelerated photorealistic procedural 3D Earth, Rayleigh/Mie atmosphere limb,
/// multi-magnitude 3D starfield dome, and PBR-shaded metallic spacecraft meshes.
pub struct GlSceneRenderer {
    planet_gfx: PlanetGfx,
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
            let solid_program = compile_program(gl, SOLID_VERT_SRC, SOLID_FRAG_SRC)?;
            let line_program = compile_program(gl, LINE_VERT_SRC, LINE_FRAG_SRC)?;

            let solid_uniforms = SolidUniforms {
                view_proj: gl.get_uniform_location(solid_program, "u_view_proj"),
                sun_dir: gl.get_uniform_location(solid_program, "u_sun_dir"),
                camera_pos: gl.get_uniform_location(solid_program, "u_camera_pos"),
                earth_up: gl.get_uniform_location(solid_program, "u_earth_up"),
                earthshine_strength: gl.get_uniform_location(solid_program, "u_earthshine_strength"),
                additive_mode: gl.get_uniform_location(solid_program, "u_additive_mode"),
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

    /// Contract entry point rendering starfield -> photorealistic Earth + atmosphere -> solid PBR meshes -> additive plumes -> lines.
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
            gl.enable(glow::DEPTH_TEST);
            gl.depth_func(glow::LESS);
            gl.depth_mask(true);
            gl.disable(glow::CULL_FACE);

            // Clear viewport region (scissor already constrained by egui PaintCallback)
            gl.clear_color(
                scene.clear_color[0],
                scene.clear_color[1],
                scene.clear_color[2],
                scene.clear_color[3],
            );
            gl.clear(glow::COLOR_BUFFER_BIT | glow::DEPTH_BUFFER_BIT);

            let vp = scene.view_proj.to_cols_array();
            let sun_dir = if planet.enabled {
                planet
                    .sun_dir
                    .try_normalize()
                    .or_else(|| scene.sun_dir.try_normalize())
                    .unwrap_or_else(|| Vec3::new(0.75, 0.35, 0.56).normalize())
            } else {
                scene
                    .sun_dir
                    .try_normalize()
                    .unwrap_or_else(|| Vec3::new(0.55, 0.72, 0.42).normalize())
            };

            // 1. Background sky dome / Milky Way / Sun corona + 3D multi-magnitude starfield
            if planet.draw_stars || planet.enabled {
                self.planet_gfx
                    .draw_background(gl, scene.view_proj, scene.camera_pos, planet);
            }

            // 2. Photorealistic procedural 3D Earth (depth-writing solid sphere, 1 draw call)
            if planet.enabled {
                self.planet_gfx
                    .draw_earth(gl, scene.view_proj, scene.camera_pos, planet);
            }

            // 3. Opaque PBR-lit 3D meshes (spacecraft, launchpad, debris, hangar rocket, map markers)
            if !scene.solid_vertices.is_empty() {
                let earth_up = if planet.enabled {
                    (scene.camera_pos - planet.center)
                        .try_normalize()
                        .unwrap_or(Vec3::Y)
                } else {
                    Vec3::Y
                };
                // Strongest Earthshine bounce in LEO / upper atmosphere; subtle ambient bounce in hangar
                let earthshine_strength = if planet.enabled {
                    let dist_r = (scene.camera_pos - planet.center).length() / planet.radius.max(1.0);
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

                gl.bind_vertex_array(Some(self.solid_vao));
                upload_stream_vbo(
                    gl,
                    self.solid_vbo,
                    &self.solid_vbo_cap,
                    bytemuck::cast_slice(&scene.solid_vertices),
                );
                gl.draw_arrays(glow::TRIANGLES, 0, scene.solid_vertices.len() as i32);
            }

            // 4. Outer Rayleigh/Mie atmospheric limb halo shell (additive, depth-tested against Earth & rocket)
            if planet.enabled {
                self.planet_gfx
                    .draw_atmosphere(gl, scene.view_proj, scene.camera_pos, planet);
            }

            // 5. Additive luminous engine exhaust plumes & reentry plasma bow shock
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
            gl.enable(glow::BLEND);
            gl.blend_func(glow::SRC_ALPHA, glow::ONE_MINUS_SRC_ALPHA);
        }
    }

    pub fn destroy(&self, gl: &glow::Context) {
        self.planet_gfx.destroy(gl);
        unsafe {
            gl.delete_program(self.solid_program);
            gl.delete_program(self.line_program);
            gl.delete_vertex_array(self.solid_vao);
            gl.delete_buffer(self.solid_vbo);
            gl.delete_vertex_array(self.line_vao);
            gl.delete_buffer(self.line_vbo);
        }
    }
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
