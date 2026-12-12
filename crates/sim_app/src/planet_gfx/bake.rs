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


// Low-frequency elevation, coast and biome atlas. This is intentionally a derivative of
// the collision surface, never another independent planetary noise generator.
use glam::DVec3;
use sim_data::{BodyDef, GameCatalog};
use std::cell::RefCell;
use std::collections::HashMap;
use std::sync::{mpsc, Arc};

const ATLAS_W: i32 = 768;
const ATLAS_H: i32 = ATLAS_W / 2;

thread_local! {
    static SOURCE: RefCell<Option<(Arc<GameCatalog>, DVec3)>> = const { RefCell::new(None) };
}

/// Only the GL callback submits jobs. Headless scene builders never kick off atlas bakes.
pub(crate) fn set_atlas_source(catalog: &Arc<GameCatalog>, pad: DVec3) {
    SOURCE.with(|slot| {
        let mut src = slot.borrow_mut();
        if src.as_ref().is_none_or(|(c, p)| !Arc::ptr_eq(c, catalog) || *p != pad) {
            *src = Some((Arc::clone(catalog), pad));
        }
    });
}

pub(crate) fn surface_key(body: &BodyDef) -> u64 {
    let Some(t) = &body.terrain else { return 0 };
    body.id.bytes().fold(t.seed, |h, c| (h ^ c as u64).wrapping_mul(1099511628211)).max(1)
}

fn bake_surface(body: &BodyDef, pad: DVec3) -> Vec<u8> {
    let terrain = body.terrain.as_ref().expect("only terrain worlds are scheduled");
    let relief = (terrain.max_elevation_m - terrain.sea_level_m).max(100.0);
    let mut pixels = Vec::with_capacity((ATLAS_W * ATLAS_H * 4) as usize);
    let tau = std::f64::consts::TAU;
    let meridians: Vec<_> = (0..ATLAS_W).map(|x| {
        (tau * ((x as f64 + 0.5) / ATLAS_W as f64 - 0.5)).sin_cos()
    }).collect();
    for y in 0..ATLAS_H {
        let (sy, cy) = (0.5 * tau * ((y as f64 + 0.5) / ATLAS_H as f64 - 0.5)).sin_cos();
        for &(sz, cx) in &meridians {
            let dir = DVec3::new(cx * cy, sy, sz * cy);
            let t = sim_core::terrain_sample_at(body, dir, pad);
            let color = crate::quadtree_planet::shade_pqs_vertex(body, dir, pad, t, 0.0);
            for channel in &color[..3] {
                pixels.push((channel.clamp(0.0, 1.0) * 255.0).round() as u8);
            }
            // 0..63: depth, 64..255: land elevation. One shared waterline for all worlds.
            let elevation = if t.ocean_depth_m > 0.0 {
                63.0 - 63.0 * (t.ocean_depth_m / 1200.0).clamp(0.0, 1.0)
            } else {
                64.0 + 191.0 * ((t.height_m - terrain.sea_level_m) / relief).clamp(0.0, 1.0)
            };
            pixels.push(elevation.round() as u8);
        }
    }
    pixels
}

#[derive(Default)]
pub(super) struct SurfaceAtlases {
    revision: Option<(u64, DVec3)>,
    ready: HashMap<u64, glow::Texture>,
    pending: Option<(u64, mpsc::Receiver<Vec<u8>>)>,
}

impl SurfaceAtlases {
    pub(super) unsafe fn clear(&mut self, gl: &glow::Context) {
        for (_, texture) in self.ready.drain() {
            gl.delete_texture(texture);
        }
        self.pending = None;
    }

    /// One pending CPU bake, one mipmapped GL texture per visited body, reset on hot reload.
    pub(super) unsafe fn poll(&mut self, gl: &glow::Context, key: u64) -> Option<glow::Texture> {
        if key == 0 { return None; }
        let (catalog, pad) = SOURCE.with(|c| c.borrow().clone())?;
        let revision = Some((catalog.revision, pad));
        if self.revision != revision {
            self.clear(gl);
            self.revision = revision;
        }
        if let Some((id, rx)) = self.pending.take() {
            match rx.try_recv() {
                Ok(data) => {
                    let tex = gl.create_texture().ok()?;
                    gl.bind_texture(glow::TEXTURE_2D, Some(tex));
                    gl.tex_image_2d(glow::TEXTURE_2D, 0, glow::RGBA8 as i32, ATLAS_W, ATLAS_H,
                        0, glow::RGBA, glow::UNSIGNED_BYTE, glow::PixelUnpackData::Slice(Some(&data)));
                    for (param, value) in [
                        (glow::TEXTURE_WRAP_S, glow::REPEAT), (glow::TEXTURE_WRAP_T, glow::CLAMP_TO_EDGE),
                        (glow::TEXTURE_MIN_FILTER, glow::LINEAR_MIPMAP_LINEAR), (glow::TEXTURE_MAG_FILTER, glow::LINEAR)
                    ] {
                        gl.tex_parameter_i32(glow::TEXTURE_2D, param, value as i32);
                    }
                    gl.generate_mipmap(glow::TEXTURE_2D);
                    gl.bind_texture(glow::TEXTURE_2D, None);
                    self.ready.insert(id, tex);
                }
                Err(mpsc::TryRecvError::Empty) => self.pending = Some((id, rx)),
                Err(mpsc::TryRecvError::Disconnected) => {}
            }
        }
        if self.pending.is_none() && !self.ready.contains_key(&key) {
            let body = catalog.bodies.values().find(|b| surface_key(b) == key)?.clone();
            let (tx, rx) = mpsc::channel();
            if std::thread::Builder::new().name("orbital-terrain-atlas".into()).spawn(move || {
                let _ = tx.send(bake_surface(&body, pad));
            }).is_ok() {
                self.pending = Some((key, rx));
            }
        }
        self.ready.get(&key).copied()
    }
}
