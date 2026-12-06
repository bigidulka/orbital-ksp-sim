use super::{EARTH_BAKE_FRAG_SRC, EARTH_BAKE_VERT_SRC, EARTH_TEX_H, EARTH_TEX_W};
use glow::HasContext;

/// Bake the two 4096x2048 RGBA8 equirectangular Earth textures ONCE on the GPU via an offscreen FBO.
/// Enables hardware anisotropic filtering (up to 8x) when supported by the GL driver.
/// Saves and restores previous FBO binding, viewport, and scissor/depth/blend state cleanly!
pub(super) unsafe fn bake_earth_textures(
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
