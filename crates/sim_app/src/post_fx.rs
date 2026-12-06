//! Next-gen HDR (`RGBA16F`) offscreen scene target + multi-pass separable Gaussian bloom +
//! ACES Filmic composite post-processing pipeline (`post_fx.rs`).
//!
//! Designed for `egui::PaintCallback` compatibility:
//! - Lazily resizes to the exact 3D viewport sub-rect (`prev_viewport[2] x prev_viewport[3]`).
//! - Saves and restores `FRAMEBUFFER_BINDING`, `VIEWPORT`, `SCISSOR_BOX`, and `SCISSOR_TEST`.
//! - Gracefully falls back to direct rendering into the caller's framebuffer if FBO creation
//!   or completeness ever fails on an exotic GL driver.

use glow::HasContext;
use std::cell::RefCell;

const FULLSCREEN_VERT_SRC: &str = r#"#version 330 core
out vec2 v_uv;

void main() {
    vec2 pos[3] = vec2[3](
        vec2(-1.0, -1.0),
        vec2( 3.0, -1.0),
        vec2(-1.0,  3.0)
    );
    vec2 p = pos[gl_VertexID];
    v_uv = p * 0.5 + 0.5;
    gl_Position = vec4(p, 0.0, 1.0);
}
"#;

/// Bright-pass prefilter + 4-tap anti-firefly Karis-weighted downsample (`threshold = 1.05`,
/// soft knee `0.45`) into half-resolution `RGBA16F`.
const BRIGHT_PASS_FRAG_SRC: &str = r#"#version 330 core
in vec2 v_uv;

uniform sampler2D u_scene_tex;
uniform vec2 u_texel_size;
uniform float u_threshold;
uniform float u_knee;

out vec4 frag_color;

vec3 prefilter_soft(vec3 c) {
    c = clamp(c, vec3(0.0), vec3(16.0));
    float br = max(c.r, max(c.g, c.b));
    float knee = max(u_knee, 1e-4);
    float rq = clamp(br - u_threshold + knee, 0.0, 2.0 * knee);
    rq = (rq * rq) / (4.0 * knee + 1e-5);
    float contrib = max(rq, br - u_threshold) / max(br, 1e-5);
    return c * max(contrib, 0.0);
}

void main() {
    // 4-tap tent downsample around v_uv with subtle Karis weighting to suppress specular fireflies
    vec2 o = u_texel_size * 0.5;
    vec3 s0 = prefilter_soft(texture(u_scene_tex, v_uv + vec2(-o.x, -o.y)).rgb);
    vec3 s1 = prefilter_soft(texture(u_scene_tex, v_uv + vec2( o.x, -o.y)).rgb);
    vec3 s2 = prefilter_soft(texture(u_scene_tex, v_uv + vec2(-o.x,  o.y)).rgb);
    vec3 s3 = prefilter_soft(texture(u_scene_tex, v_uv + vec2( o.x,  o.y)).rgb);

    float w0 = 1.0 / (1.0 + max(s0.r, max(s0.g, s0.b)));
    float w1 = 1.0 / (1.0 + max(s1.r, max(s1.g, s1.b)));
    float w2 = 1.0 / (1.0 + max(s2.r, max(s2.g, s2.b)));
    float w3 = 1.0 / (1.0 + max(s3.r, max(s3.g, s3.b)));
    vec3 res = (s0 * w0 + s1 * w1 + s2 * w2 + s3 * w3) / max(w0 + w1 + w2 + w3, 1e-5);

    frag_color = vec4(res, 1.0);
}
"#;

/// Fast bilinear-optimized 9-tap separable Gaussian blur (5 texture fetches per axis).
/// Reused across both 1/2-res and 1/4-res ping-pong levels for silky wide aerospace bloom.
const BLUR_FRAG_SRC: &str = r#"#version 330 core
in vec2 v_uv;

uniform sampler2D u_tex;
uniform vec2 u_dir_step; // (texel_w * spread, 0) or (0, texel_h * spread)

out vec4 frag_color;

void main() {
    // Hardware bilinear taps approximating a 9-tap Gaussian kernel (sigma ~= 2.15)
    vec3 sum = texture(u_tex, v_uv).rgb * 0.22702703;
    vec2 o1 = u_dir_step * 1.38461538;
    vec2 o2 = u_dir_step * 3.23076923;
    sum += texture(u_tex, v_uv + o1).rgb * 0.31621622;
    sum += texture(u_tex, v_uv - o1).rgb * 0.31621622;
    sum += texture(u_tex, v_uv + o2).rgb * 0.07027027;
    sum += texture(u_tex, v_uv - o2).rgb * 0.07027027;
    frag_color = vec4(sum, 1.0);
}
"#;

/// Clean 4-tap box/tent downsample from 1/2-res -> 1/4-res for wide secondary bloom halo.
const DOWNSAMPLE_FRAG_SRC: &str = r#"#version 330 core
in vec2 v_uv;

uniform sampler2D u_tex;
uniform vec2 u_texel_size;

out vec4 frag_color;

void main() {
    vec2 o = u_texel_size;
    vec3 c = texture(u_tex, v_uv + vec2(-o.x, -o.y)).rgb * 0.25
           + texture(u_tex, v_uv + vec2( o.x, -o.y)).rgb * 0.25
           + texture(u_tex, v_uv + vec2(-o.x,  o.y)).rgb * 0.25
           + texture(u_tex, v_uv + vec2( o.x,  o.y)).rgb * 0.25;
    frag_color = vec4(c, 1.0);
}
"#;

/// Final HDR + Dual-Scale Bloom Composite + ACES Filmic Tone Mapping + Subtle Vignette + Crisp Output.
const COMPOSITE_FRAG_SRC: &str = r#"#version 330 core
in vec2 v_uv;

uniform sampler2D u_hdr_tex;
uniform sampler2D u_bloom_half_tex;
uniform sampler2D u_bloom_quarter_tex;
uniform float u_bloom_strength;
uniform float u_vignette_strength;

out vec4 frag_color;

vec3 aces_filmic(vec3 x) {
    const float a = 2.51;
    const float b = 0.03;
    const float c = 2.43;
    const float d = 0.59;
    const float e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0);
}

void main() {
    vec3 hdr = max(texture(u_hdr_tex, v_uv).rgb, vec3(0.0));
    vec3 bloom_tight = max(texture(u_bloom_half_tex, v_uv).rgb, vec3(0.0));
    vec3 bloom_wide  = max(texture(u_bloom_quarter_tex, v_uv).rgb, vec3(0.0));
    vec3 bloom = bloom_tight * 0.55 + bloom_wide * 0.45;

    // Combine linear/HDR scene with multi-scale photographic bloom
    vec3 combined = hdr + bloom * u_bloom_strength;

    // Hybrid aerospace filmic curve: preserves existing baked Earth/Sky midtone brightness
    // while giving true HDR plumes, Sun corona, and metallic speculars a clean ACES shoulder
    // plus crisp linear-to-sRGB highlight separation.
    vec3 pseudo_lin = pow(max(combined, vec3(0.0)), vec3(1.42));
    vec3 mapped = pow(aces_filmic(pseudo_lin * 1.24), vec3(1.0 / 1.50));

    // Gentle optical lens vignette (preserves center clarity, grounds Hangar & Space framing)
    vec2 centered = v_uv * 2.0 - 1.0;
    float r2 = dot(centered, centered);
    float vig = 1.0 - smoothstep(0.55, 1.85, r2) * u_vignette_strength;
    mapped *= vig;

    // Subtle filmic micro-contrast polish
    mapped = clamp(mapped, 0.0, 1.0);
    frag_color = vec4(mapped, 1.0);
}
"#;

/// Saved caller GL framebuffer & viewport state from `egui::PaintCallback`.
pub struct SavedFrameState {
    pub prev_fbo: Option<glow::Framebuffer>,
    pub prev_viewport: [i32; 4],
    pub prev_scissor: [i32; 4],
    pub scissor_was_enabled: bool,
    pub hdr_active: bool,
}

struct BrightUniforms {
    scene_tex: Option<glow::UniformLocation>,
    texel_size: Option<glow::UniformLocation>,
    threshold: Option<glow::UniformLocation>,
    knee: Option<glow::UniformLocation>,
}

struct BlurUniforms {
    tex: Option<glow::UniformLocation>,
    dir_step: Option<glow::UniformLocation>,
}

struct DownsampleUniforms {
    tex: Option<glow::UniformLocation>,
    texel_size: Option<glow::UniformLocation>,
}

struct CompositeUniforms {
    hdr_tex: Option<glow::UniformLocation>,
    bloom_half_tex: Option<glow::UniformLocation>,
    bloom_quarter_tex: Option<glow::UniformLocation>,
    bloom_strength: Option<glow::UniformLocation>,
    vignette_strength: Option<glow::UniformLocation>,
}

struct PostTargets {
    width: i32,
    height: i32,
    half_w: i32,
    half_h: i32,
    quarter_w: i32,
    quarter_h: i32,

    hdr_fbo: glow::Framebuffer,
    hdr_color_tex: glow::Texture,
    hdr_depth_rbo: glow::Renderbuffer,

    bloom_half_fbo: [glow::Framebuffer; 2],
    bloom_half_tex: [glow::Texture; 2],

    bloom_quarter_fbo: [glow::Framebuffer; 2],
    bloom_quarter_tex: [glow::Texture; 2],
}

impl PostTargets {
    unsafe fn create(gl: &glow::Context, width: i32, height: i32) -> Result<Self, String> {
        let width = width.max(1);
        let height = height.max(1);
        let half_w = (width / 2).max(1);
        let half_h = (height / 2).max(1);
        let quarter_w = (width / 4).max(1);
        let quarter_h = (height / 4).max(1);

        let create_hdr_tex = |w: i32, h: i32| -> Result<glow::Texture, String> {
            let tex = gl.create_texture().map_err(|e| e.to_string())?;
            gl.bind_texture(glow::TEXTURE_2D, Some(tex));
            gl.tex_image_2d(
                glow::TEXTURE_2D,
                0,
                glow::RGBA16F as i32,
                w,
                h,
                0,
                glow::RGBA,
                glow::HALF_FLOAT,
                glow::PixelUnpackData::Slice(None),
            );
            gl.tex_parameter_i32(
                glow::TEXTURE_2D,
                glow::TEXTURE_MIN_FILTER,
                glow::LINEAR as i32,
            );
            gl.tex_parameter_i32(
                glow::TEXTURE_2D,
                glow::TEXTURE_MAG_FILTER,
                glow::LINEAR as i32,
            );
            gl.tex_parameter_i32(
                glow::TEXTURE_2D,
                glow::TEXTURE_WRAP_S,
                glow::CLAMP_TO_EDGE as i32,
            );
            gl.tex_parameter_i32(
                glow::TEXTURE_2D,
                glow::TEXTURE_WRAP_T,
                glow::CLAMP_TO_EDGE as i32,
            );
            Ok(tex)
        };

        let create_color_fbo = |tex: glow::Texture| -> Result<glow::Framebuffer, String> {
            let fbo = gl.create_framebuffer().map_err(|e| e.to_string())?;
            gl.bind_framebuffer(glow::FRAMEBUFFER, Some(fbo));
            gl.framebuffer_texture_2d(
                glow::FRAMEBUFFER,
                glow::COLOR_ATTACHMENT0,
                glow::TEXTURE_2D,
                Some(tex),
                0,
            );
            gl.draw_buffers(&[glow::COLOR_ATTACHMENT0]);
            let status = gl.check_framebuffer_status(glow::FRAMEBUFFER);
            if status != glow::FRAMEBUFFER_COMPLETE {
                gl.delete_framebuffer(fbo);
                return Err(format!("Bloom FBO incomplete: 0x{status:x}"));
            }
            Ok(fbo)
        };

        // Main HDR scene color (`RGBA16F`) + `DEPTH_COMPONENT24` renderbuffer
        let hdr_color_tex = create_hdr_tex(width, height)?;
        let hdr_depth_rbo = match gl.create_renderbuffer() {
            Ok(r) => r,
            Err(e) => {
                gl.delete_texture(hdr_color_tex);
                return Err(e.to_string());
            }
        };
        gl.bind_renderbuffer(glow::RENDERBUFFER, Some(hdr_depth_rbo));
        gl.renderbuffer_storage(glow::RENDERBUFFER, glow::DEPTH_COMPONENT24, width, height);
        gl.bind_renderbuffer(glow::RENDERBUFFER, None);

        let hdr_fbo = match gl.create_framebuffer() {
            Ok(f) => f,
            Err(e) => {
                gl.delete_renderbuffer(hdr_depth_rbo);
                gl.delete_texture(hdr_color_tex);
                return Err(e.to_string());
            }
        };
        gl.bind_framebuffer(glow::FRAMEBUFFER, Some(hdr_fbo));
        gl.framebuffer_texture_2d(
            glow::FRAMEBUFFER,
            glow::COLOR_ATTACHMENT0,
            glow::TEXTURE_2D,
            Some(hdr_color_tex),
            0,
        );
        gl.framebuffer_renderbuffer(
            glow::FRAMEBUFFER,
            glow::DEPTH_ATTACHMENT,
            glow::RENDERBUFFER,
            Some(hdr_depth_rbo),
        );
        gl.draw_buffers(&[glow::COLOR_ATTACHMENT0]);
        let hdr_status = gl.check_framebuffer_status(glow::FRAMEBUFFER);
        if hdr_status != glow::FRAMEBUFFER_COMPLETE {
            gl.delete_framebuffer(hdr_fbo);
            gl.delete_renderbuffer(hdr_depth_rbo);
            gl.delete_texture(hdr_color_tex);
            return Err(format!("HDR scene FBO incomplete: 0x{hdr_status:x}"));
        }

        // 1/2-res ping-pong bloom targets
        let mut cleanup_textures = Vec::with_capacity(4);
        let mut cleanup_fbos = Vec::with_capacity(4);

        let make_pair = |w: i32,
                             h: i32,
                             cleanup_tex: &mut Vec<glow::Texture>,
                             cleanup_fbo: &mut Vec<glow::Framebuffer>|
         -> Result<([glow::Framebuffer; 2], [glow::Texture; 2]), String> {
            let t0 = create_hdr_tex(w, h)?;
            cleanup_tex.push(t0);
            let f0 = create_color_fbo(t0)?;
            cleanup_fbo.push(f0);
            let t1 = create_hdr_tex(w, h)?;
            cleanup_tex.push(t1);
            let f1 = create_color_fbo(t1)?;
            cleanup_fbo.push(f1);
            Ok(([f0, f1], [t0, t1]))
        };

        let half_pair = make_pair(half_w, half_h, &mut cleanup_textures, &mut cleanup_fbos);
        let quarter_pair = half_pair.and_then(|hp| {
            make_pair(
                quarter_w,
                quarter_h,
                &mut cleanup_textures,
                &mut cleanup_fbos,
            )
            .map(|qp| (hp, qp))
        });

        let ((bloom_half_fbo, bloom_half_tex), (bloom_quarter_fbo, bloom_quarter_tex)) =
            match quarter_pair {
                Ok(v) => v,
                Err(err) => {
                    for f in cleanup_fbos {
                        gl.delete_framebuffer(f);
                    }
                    for t in cleanup_textures {
                        gl.delete_texture(t);
                    }
                    gl.delete_framebuffer(hdr_fbo);
                    gl.delete_renderbuffer(hdr_depth_rbo);
                    gl.delete_texture(hdr_color_tex);
                    return Err(err);
                }
            };

        gl.bind_texture(glow::TEXTURE_2D, None);

        Ok(Self {
            width,
            height,
            half_w,
            half_h,
            quarter_w,
            quarter_h,
            hdr_fbo,
            hdr_color_tex,
            hdr_depth_rbo,
            bloom_half_fbo,
            bloom_half_tex,
            bloom_quarter_fbo,
            bloom_quarter_tex,
        })
    }

    unsafe fn destroy(self, gl: &glow::Context) {
        gl.delete_framebuffer(self.hdr_fbo);
        gl.delete_texture(self.hdr_color_tex);
        gl.delete_renderbuffer(self.hdr_depth_rbo);
        for f in self.bloom_half_fbo {
            gl.delete_framebuffer(f);
        }
        for t in self.bloom_half_tex {
            gl.delete_texture(t);
        }
        for f in self.bloom_quarter_fbo {
            gl.delete_framebuffer(f);
        }
        for t in self.bloom_quarter_tex {
            gl.delete_texture(t);
        }
    }
}

/// Complete HDR + Dual-Scale Separable Gaussian Bloom + ACES Filmic post-processing stage.
pub struct PostFxPipeline {
    quad_vao: glow::VertexArray,
    bright_program: glow::Program,
    bright_uniforms: BrightUniforms,
    blur_program: glow::Program,
    blur_uniforms: BlurUniforms,
    downsample_program: glow::Program,
    downsample_uniforms: DownsampleUniforms,
    composite_program: glow::Program,
    composite_uniforms: CompositeUniforms,
    targets: RefCell<Option<PostTargets>>,
    disabled_on_error: std::cell::Cell<bool>,
}

impl PostFxPipeline {
    pub fn new(gl: &glow::Context) -> Result<Self, String> {
        unsafe {
            let quad_vao = gl.create_vertex_array().map_err(|e| e.to_string())?;
            let bright_program =
                super::compile_program(gl, FULLSCREEN_VERT_SRC, BRIGHT_PASS_FRAG_SRC)?;
            let blur_program = super::compile_program(gl, FULLSCREEN_VERT_SRC, BLUR_FRAG_SRC)?;
            let downsample_program =
                super::compile_program(gl, FULLSCREEN_VERT_SRC, DOWNSAMPLE_FRAG_SRC)?;
            let composite_program =
                super::compile_program(gl, FULLSCREEN_VERT_SRC, COMPOSITE_FRAG_SRC)?;

            let bright_uniforms = BrightUniforms {
                scene_tex: gl.get_uniform_location(bright_program, "u_scene_tex"),
                texel_size: gl.get_uniform_location(bright_program, "u_texel_size"),
                threshold: gl.get_uniform_location(bright_program, "u_threshold"),
                knee: gl.get_uniform_location(bright_program, "u_knee"),
            };
            let blur_uniforms = BlurUniforms {
                tex: gl.get_uniform_location(blur_program, "u_tex"),
                dir_step: gl.get_uniform_location(blur_program, "u_dir_step"),
            };
            let downsample_uniforms = DownsampleUniforms {
                tex: gl.get_uniform_location(downsample_program, "u_tex"),
                texel_size: gl.get_uniform_location(downsample_program, "u_texel_size"),
            };
            let composite_uniforms = CompositeUniforms {
                hdr_tex: gl.get_uniform_location(composite_program, "u_hdr_tex"),
                bloom_half_tex: gl.get_uniform_location(composite_program, "u_bloom_half_tex"),
                bloom_quarter_tex: gl.get_uniform_location(composite_program, "u_bloom_quarter_tex"),
                bloom_strength: gl.get_uniform_location(composite_program, "u_bloom_strength"),
                vignette_strength: gl.get_uniform_location(composite_program, "u_vignette_strength"),
            };

            Ok(Self {
                quad_vao,
                bright_program,
                bright_uniforms,
                blur_program,
                blur_uniforms,
                downsample_program,
                downsample_uniforms,
                composite_program,
                composite_uniforms,
                targets: RefCell::new(None),
                disabled_on_error: std::cell::Cell::new(false),
            })
        }
    }

    /// Capture caller (`egui_glow`) FBO/viewport/scissor state and bind the HDR `RGBA16F` FBO.
    /// If FBO creation fails or viewport is empty, leaves the caller FBO bound with `hdr_active = false`.
    pub unsafe fn begin_hdr_pass(&self, gl: &glow::Context) -> SavedFrameState {
        let prev_fbo = gl.get_parameter_framebuffer(glow::FRAMEBUFFER_BINDING);
        let mut prev_viewport = [0_i32; 4];
        gl.get_parameter_i32_slice(glow::VIEWPORT, &mut prev_viewport);
        let mut prev_scissor = [0_i32; 4];
        gl.get_parameter_i32_slice(glow::SCISSOR_BOX, &mut prev_scissor);
        let scissor_was_enabled = gl.is_enabled(glow::SCISSOR_TEST);

        let vp_w = prev_viewport[2];
        let vp_h = prev_viewport[3];

        if self.disabled_on_error.get() || vp_w <= 0 || vp_h <= 0 {
            return SavedFrameState {
                prev_fbo,
                prev_viewport,
                prev_scissor,
                scissor_was_enabled,
                hdr_active: false,
            };
        }

        // Lazily allocate or resize HDR & bloom targets to match exact 3D viewport dimensions
        let mut targets_slot = self.targets.borrow_mut();
        let needs_alloc = match targets_slot.as_ref() {
            Some(t) => t.width != vp_w || t.height != vp_h,
            None => true,
        };
        if needs_alloc {
            if let Some(old) = targets_slot.take() {
                old.destroy(gl);
            }
            match PostTargets::create(gl, vp_w, vp_h) {
                Ok(t) => *targets_slot = Some(t),
                Err(_) => {
                    // Graceful fallback: never crash or show black on drivers without RGBA16F FBOs
                    self.disabled_on_error.set(true);
                    gl.bind_framebuffer(glow::FRAMEBUFFER, prev_fbo);
                    gl.viewport(
                        prev_viewport[0],
                        prev_viewport[1],
                        prev_viewport[2],
                        prev_viewport[3],
                    );
                    if scissor_was_enabled {
                        gl.enable(glow::SCISSOR_TEST);
                        gl.scissor(
                            prev_scissor[0],
                            prev_scissor[1],
                            prev_scissor[2],
                            prev_scissor[3],
                        );
                    }
                    return SavedFrameState {
                        prev_fbo,
                        prev_viewport,
                        prev_scissor,
                        scissor_was_enabled,
                        hdr_active: false,
                    };
                }
            }
        }

        if let Some(t) = targets_slot.as_ref() {
            gl.bind_framebuffer(glow::FRAMEBUFFER, Some(t.hdr_fbo));
            gl.viewport(0, 0, t.width, t.height);
            gl.disable(glow::SCISSOR_TEST);
            return SavedFrameState {
                prev_fbo,
                prev_viewport,
                prev_scissor,
                scissor_was_enabled,
                hdr_active: true,
            };
        }

        SavedFrameState {
            prev_fbo,
            prev_viewport,
            prev_scissor,
            scissor_was_enabled,
            hdr_active: false,
        }
    }

    /// Run 5-stage bloom (bright-pass -> 1/2 H+V blur -> 1/4 downsample -> 1/4 H+V blur) and
    /// ACES Filmic composite back into the caller's saved framebuffer & viewport/scissor rect.
    pub unsafe fn end_hdr_and_composite(
        &self,
        gl: &glow::Context,
        saved: &SavedFrameState,
        bloom_strength: f32,
        vignette_strength: f32,
    ) {
        if !saved.hdr_active {
            return;
        }
        let targets_slot = self.targets.borrow();
        let Some(t) = targets_slot.as_ref() else {
            return;
        };

        gl.disable(glow::DEPTH_TEST);
        gl.depth_mask(false);
        gl.disable(glow::BLEND);
        gl.disable(glow::CULL_FACE);
        gl.disable(glow::SCISSOR_TEST);
        gl.bind_vertex_array(Some(self.quad_vao));

        // 1. Bright-pass prefilter + 4-tap Karis downsample: HDR full -> bloom_half[0]
        gl.bind_framebuffer(glow::FRAMEBUFFER, Some(t.bloom_half_fbo[0]));
        gl.viewport(0, 0, t.half_w, t.half_h);
        gl.use_program(Some(self.bright_program));
        gl.active_texture(glow::TEXTURE0);
        gl.bind_texture(glow::TEXTURE_2D, Some(t.hdr_color_tex));
        if let Some(loc) = &self.bright_uniforms.scene_tex {
            gl.uniform_1_i32(Some(loc), 0);
        }
        if let Some(loc) = &self.bright_uniforms.texel_size {
            gl.uniform_2_f32(Some(loc), 1.0 / t.width as f32, 1.0 / t.height as f32);
        }
        if let Some(loc) = &self.bright_uniforms.threshold {
            gl.uniform_1_f32(Some(loc), 1.05);
        }
        if let Some(loc) = &self.bright_uniforms.knee {
            gl.uniform_1_f32(Some(loc), 0.45);
        }
        gl.draw_arrays(glow::TRIANGLES, 0, 3);

        // 2. Half-res separable Gaussian blur: H (half[0] -> half[1]) then V (half[1] -> half[0])
        gl.use_program(Some(self.blur_program));
        if let Some(loc) = &self.blur_uniforms.tex {
            gl.uniform_1_i32(Some(loc), 0);
        }
        // Horizontal pass
        gl.bind_framebuffer(glow::FRAMEBUFFER, Some(t.bloom_half_fbo[1]));
        gl.bind_texture(glow::TEXTURE_2D, Some(t.bloom_half_tex[0]));
        if let Some(loc) = &self.blur_uniforms.dir_step {
            gl.uniform_2_f32(Some(loc), 1.15 / t.half_w as f32, 0.0);
        }
        gl.draw_arrays(glow::TRIANGLES, 0, 3);
        // Vertical pass
        gl.bind_framebuffer(glow::FRAMEBUFFER, Some(t.bloom_half_fbo[0]));
        gl.bind_texture(glow::TEXTURE_2D, Some(t.bloom_half_tex[1]));
        if let Some(loc) = &self.blur_uniforms.dir_step {
            gl.uniform_2_f32(Some(loc), 0.0, 1.15 / t.half_h as f32);
        }
        gl.draw_arrays(glow::TRIANGLES, 0, 3);

        // 3. Downsample 1/2-res -> 1/4-res: half[0] -> quarter[0]
        gl.bind_framebuffer(glow::FRAMEBUFFER, Some(t.bloom_quarter_fbo[0]));
        gl.viewport(0, 0, t.quarter_w, t.quarter_h);
        gl.use_program(Some(self.downsample_program));
        gl.bind_texture(glow::TEXTURE_2D, Some(t.bloom_half_tex[0]));
        if let Some(loc) = &self.downsample_uniforms.tex {
            gl.uniform_1_i32(Some(loc), 0);
        }
        if let Some(loc) = &self.downsample_uniforms.texel_size {
            gl.uniform_2_f32(Some(loc), 1.0 / t.half_w as f32, 1.0 / t.half_h as f32);
        }
        gl.draw_arrays(glow::TRIANGLES, 0, 3);

        // 4. Quarter-res separable Gaussian blur (wider halo): H (quarter[0] -> quarter[1]) then V (quarter[1] -> quarter[0])
        gl.use_program(Some(self.blur_program));
        if let Some(loc) = &self.blur_uniforms.tex {
            gl.uniform_1_i32(Some(loc), 0);
        }
        gl.bind_framebuffer(glow::FRAMEBUFFER, Some(t.bloom_quarter_fbo[1]));
        gl.bind_texture(glow::TEXTURE_2D, Some(t.bloom_quarter_tex[0]));
        if let Some(loc) = &self.blur_uniforms.dir_step {
            gl.uniform_2_f32(Some(loc), 1.35 / t.quarter_w as f32, 0.0);
        }
        gl.draw_arrays(glow::TRIANGLES, 0, 3);

        gl.bind_framebuffer(glow::FRAMEBUFFER, Some(t.bloom_quarter_fbo[0]));
        gl.bind_texture(glow::TEXTURE_2D, Some(t.bloom_quarter_tex[1]));
        if let Some(loc) = &self.blur_uniforms.dir_step {
            gl.uniform_2_f32(Some(loc), 0.0, 1.35 / t.quarter_h as f32);
        }
        gl.draw_arrays(glow::TRIANGLES, 0, 3);

        // 5. Final ACES Filmic Composite back into caller's framebuffer & viewport/scissor
        gl.bind_framebuffer(glow::FRAMEBUFFER, saved.prev_fbo);
        gl.viewport(
            saved.prev_viewport[0],
            saved.prev_viewport[1],
            saved.prev_viewport[2],
            saved.prev_viewport[3],
        );
        if saved.scissor_was_enabled {
            gl.enable(glow::SCISSOR_TEST);
            gl.scissor(
                saved.prev_scissor[0],
                saved.prev_scissor[1],
                saved.prev_scissor[2],
                saved.prev_scissor[3],
            );
        } else {
            gl.disable(glow::SCISSOR_TEST);
        }

        gl.use_program(Some(self.composite_program));
        gl.active_texture(glow::TEXTURE0);
        gl.bind_texture(glow::TEXTURE_2D, Some(t.hdr_color_tex));
        gl.active_texture(glow::TEXTURE1);
        gl.bind_texture(glow::TEXTURE_2D, Some(t.bloom_half_tex[0]));
        gl.active_texture(glow::TEXTURE2);
        gl.bind_texture(glow::TEXTURE_2D, Some(t.bloom_quarter_tex[0]));

        if let Some(loc) = &self.composite_uniforms.hdr_tex {
            gl.uniform_1_i32(Some(loc), 0);
        }
        if let Some(loc) = &self.composite_uniforms.bloom_half_tex {
            gl.uniform_1_i32(Some(loc), 1);
        }
        if let Some(loc) = &self.composite_uniforms.bloom_quarter_tex {
            gl.uniform_1_i32(Some(loc), 2);
        }
        if let Some(loc) = &self.composite_uniforms.bloom_strength {
            gl.uniform_1_f32(Some(loc), bloom_strength);
        }
        if let Some(loc) = &self.composite_uniforms.vignette_strength {
            gl.uniform_1_f32(Some(loc), vignette_strength);
        }
        gl.draw_arrays(glow::TRIANGLES, 0, 3);

        // Unbind texture units cleanly
        gl.active_texture(glow::TEXTURE2);
        gl.bind_texture(glow::TEXTURE_2D, None);
        gl.active_texture(glow::TEXTURE1);
        gl.bind_texture(glow::TEXTURE_2D, None);
        gl.active_texture(glow::TEXTURE0);
        gl.bind_texture(glow::TEXTURE_2D, None);
        gl.bind_vertex_array(None);
        gl.use_program(None);
        gl.depth_mask(true);
    }

    pub fn destroy(&self, gl: &glow::Context) {
        unsafe {
            if let Some(t) = self.targets.borrow_mut().take() {
                t.destroy(gl);
            }
            gl.delete_vertex_array(self.quad_vao);
            gl.delete_program(self.bright_program);
            gl.delete_program(self.blur_program);
            gl.delete_program(self.downsample_program);
            gl.delete_program(self.composite_program);
        }
    }
}
