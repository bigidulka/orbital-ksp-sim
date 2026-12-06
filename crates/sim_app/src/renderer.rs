use crate::scene::{LineVertex, MeshVertex, SceneGeometry};
use glow::HasContext;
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
    v_view_dir = normalize(u_camera_pos - a_pos);
    gl_Position = u_view_proj * vec4(a_pos, 1.0);
}
"#;

const SOLID_FRAG_SRC: &str = r#"#version 330 core
in vec3 v_world_pos;
in vec3 v_normal;
in vec4 v_color;
in vec3 v_view_dir;

uniform vec3 u_sun_dir;
uniform float u_additive_mode;

out vec4 frag_color;

void main() {
    vec3 n = normalize(v_normal);
    if (u_additive_mode > 0.5) {
        // Soft Fresnel rim / volumetric glow for engine plumes & atmosphere halo
        float ndotv = abs(dot(n, normalize(v_view_dir)));
        float glow = mix(0.28, 1.0, pow(1.0 - ndotv, 1.35) + 0.35 * ndotv);
        frag_color = vec4(v_color.rgb * glow, 0.85);
        return;
    }

    float emissive = clamp(v_color.a, 0.0, 1.0);
    float ndotl = max(dot(n, normalize(u_sun_dir)), 0.0);
    // Subtle sky/hemisphere fill light so night-side rocket details remain crisp
    float hemi = 0.14 + 0.10 * (n.y * 0.5 + 0.5);
    vec3 half_v = normalize(normalize(u_sun_dir) + normalize(v_view_dir));
    float spec = pow(max(dot(n, half_v), 0.0), 36.0) * 0.24 * ndotl;

    vec3 lit = v_color.rgb * (hemi + 0.88 * ndotl) + vec3(spec);
    vec3 final_rgb = mix(lit, v_color.rgb, emissive);
    frag_color = vec4(final_rgb, 1.0);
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

/// Lean OpenGL 3.3+ custom 3D renderer running inside `egui::PaintCallback`.
pub struct GlSceneRenderer {
    solid_program: glow::Program,
    line_program: glow::Program,
    solid_vao: glow::VertexArray,
    solid_vbo: glow::Buffer,
    line_vao: glow::VertexArray,
    line_vbo: glow::Buffer,
}

impl GlSceneRenderer {
    pub fn new(gl: &glow::Context) -> Result<Self, String> {
        unsafe {
            let solid_program = compile_program(gl, SOLID_VERT_SRC, SOLID_FRAG_SRC)?;
            let line_program = compile_program(gl, LINE_VERT_SRC, LINE_FRAG_SRC)?;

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
                solid_program,
                line_program,
                solid_vao,
                solid_vbo,
                line_vao,
                line_vbo,
            })
        }
    }

    pub fn paint(&self, gl: &glow::Context, scene: &SceneGeometry) {
        unsafe {
            gl.enable(glow::DEPTH_TEST);
            gl.depth_func(glow::LESS);
            gl.depth_mask(true);
            gl.disable(glow::CULL_FACE);

            // Clear viewport region (scissor already constrained by egui PaintCallback!)
            gl.clear_color(
                scene.clear_color[0],
                scene.clear_color[1],
                scene.clear_color[2],
                scene.clear_color[3],
            );
            gl.clear(glow::COLOR_BUFFER_BIT | glow::DEPTH_BUFFER_BIT);

            let vp = scene.view_proj.to_cols_array();

            // 1. Opaque lit 3D meshes
            if !scene.solid_vertices.is_empty() {
                gl.disable(glow::BLEND);
                gl.use_program(Some(self.solid_program));
                if let Some(loc) = gl.get_uniform_location(self.solid_program, "u_view_proj") {
                    gl.uniform_matrix_4_f32_slice(Some(&loc), false, &vp);
                }
                if let Some(loc) = gl.get_uniform_location(self.solid_program, "u_sun_dir") {
                    gl.uniform_3_f32(Some(&loc), scene.sun_dir.x, scene.sun_dir.y, scene.sun_dir.z);
                }
                if let Some(loc) = gl.get_uniform_location(self.solid_program, "u_camera_pos") {
                    gl.uniform_3_f32(
                        Some(&loc),
                        scene.camera_pos.x,
                        scene.camera_pos.y,
                        scene.camera_pos.z,
                    );
                }
                if let Some(loc) = gl.get_uniform_location(self.solid_program, "u_additive_mode") {
                    gl.uniform_1_f32(Some(&loc), 0.0);
                }

                gl.bind_vertex_array(Some(self.solid_vao));
                gl.bind_buffer(glow::ARRAY_BUFFER, Some(self.solid_vbo));
                gl.buffer_data_u8_slice(
                    glow::ARRAY_BUFFER,
                    bytemuck::cast_slice(&scene.solid_vertices),
                    glow::STREAM_DRAW,
                );
                gl.draw_arrays(glow::TRIANGLES, 0, scene.solid_vertices.len() as i32);
            }

            // 2. Lines (hangar grid, stars, orbital ellipse, CoM/CoP crosshairs)
            if !scene.line_vertices.is_empty() {
                gl.enable(glow::BLEND);
                gl.blend_func(glow::SRC_ALPHA, glow::ONE_MINUS_SRC_ALPHA);
                gl.use_program(Some(self.line_program));
                if let Some(loc) = gl.get_uniform_location(self.line_program, "u_view_proj") {
                    gl.uniform_matrix_4_f32_slice(Some(&loc), false, &vp);
                }
                gl.bind_vertex_array(Some(self.line_vao));
                gl.bind_buffer(glow::ARRAY_BUFFER, Some(self.line_vbo));
                gl.buffer_data_u8_slice(
                    glow::ARRAY_BUFFER,
                    bytemuck::cast_slice(&scene.line_vertices),
                    glow::STREAM_DRAW,
                );
                gl.draw_arrays(glow::LINES, 0, scene.line_vertices.len() as i32);
            }

            // 3. Additive luminous plumes, plasma glow & atmosphere limb
            if !scene.additive_vertices.is_empty() {
                gl.enable(glow::BLEND);
                gl.blend_func(glow::SRC_ALPHA, glow::ONE);
                gl.depth_mask(false);
                gl.use_program(Some(self.solid_program));
                if let Some(loc) = gl.get_uniform_location(self.solid_program, "u_view_proj") {
                    gl.uniform_matrix_4_f32_slice(Some(&loc), false, &vp);
                }
                if let Some(loc) = gl.get_uniform_location(self.solid_program, "u_additive_mode") {
                    gl.uniform_1_f32(Some(&loc), 1.0);
                }
                gl.bind_vertex_array(Some(self.solid_vao));
                gl.bind_buffer(glow::ARRAY_BUFFER, Some(self.solid_vbo));
                gl.buffer_data_u8_slice(
                    glow::ARRAY_BUFFER,
                    bytemuck::cast_slice(&scene.additive_vertices),
                    glow::STREAM_DRAW,
                );
                gl.draw_arrays(glow::TRIANGLES, 0, scene.additive_vertices.len() as i32);
                gl.depth_mask(true);
            }

            // Restore GL state cleanly for egui
            gl.bind_vertex_array(None);
            gl.use_program(None);
            gl.disable(glow::DEPTH_TEST);
            gl.enable(glow::BLEND);
            gl.blend_func(glow::SRC_ALPHA, glow::ONE_MINUS_SRC_ALPHA);
        }
    }

    pub fn destroy(&self, gl: &glow::Context) {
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

unsafe fn compile_program(
    gl: &glow::Context,
    vert_src: &str,
    frag_src: &str,
) -> Result<glow::Program, String> {
    let vs = gl.create_shader(glow::VERTEX_SHADER).map_err(|e| e.to_string())?;
    gl.shader_source(vs, vert_src);
    gl.compile_shader(vs);
    if !gl.get_shader_compile_status(vs) {
        let log = gl.get_shader_info_log(vs);
        gl.delete_shader(vs);
        return Err(format!("Vertex shader compile error: {log}"));
    }

    let fs = gl.create_shader(glow::FRAGMENT_SHADER).map_err(|e| e.to_string())?;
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
