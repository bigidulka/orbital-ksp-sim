use super::bake::bake_earth_textures;
use super::mesh::{
    build_radial_clipmap, build_starfield_vertices, build_unit_sphere, ClipmapVertex, SphereVertex,
    StarVertex,
};
use super::{
    AtmoUniforms, EarthUniforms, PlanetRenderParams, PlanetSurfaceUniforms, RingUniforms,
    SkyUniforms, StarUniforms, TerrainUniforms, ATMO_FRAG_SRC, ATMO_VERT_SRC, CLIPMAP_MAX_ALT_M,
    CLIPMAP_RINGS, CLIPMAP_SECTORS, EARTH_FRAG_SRC, EARTH_VERT_SRC, JOVIAN_RING_TILT_DEG,
    PLANET_SURFACE_FRAG_SRC, PLANET_SURFACE_VERT_SRC, RING_FRAG_SRC, RING_VERT_SRC, SKY_FRAG_SRC,
    SKY_VERT_SRC, SPHERE_LAT_SEGS, SPHERE_LON_SEGS, STAR_FRAG_SRC, STAR_VERT_SRC,
    TERRAIN_FRAG_SRC, TERRAIN_VERT_SRC,
};
use crate::quadtree_planet::PlanetSurfaceVertex;
use glam::{Mat3, Mat4, Vec3};
use glow::HasContext;
use std::cell::Cell;
use std::mem::size_of;

/// GPU-cached pre-baked 3D Earth, scale-dependent curved local terrain clipmap (0..75 km),
/// dedicated quadtree planetary surface shader, 5-step IGN Rayleigh/Mie atmosphere limb shell,
/// sky dome, and 3,200-star GPU starfield.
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
    atlases: std::cell::RefCell<super::bake::SurfaceAtlases>,

    terrain_program: glow::Program,
    terrain_uniforms: TerrainUniforms,
    clipmap_vao: glow::VertexArray,
    clipmap_vbo: glow::Buffer,
    clipmap_ebo: glow::Buffer,
    clipmap_index_count: i32,

    surface_program: glow::Program,
    surface_uniforms: PlanetSurfaceUniforms,
    surface_vao: glow::VertexArray,
    surface_vbo: glow::Buffer,
    surface_ebo: glow::Buffer,

    atmo_program: glow::Program,
    atmo_uniforms: AtmoUniforms,

    ring_program: glow::Program,
    ring_uniforms: RingUniforms,
    ring_vao: glow::VertexArray,
    ring_vbo: glow::Buffer,

    sphere_vao: glow::VertexArray,
    sphere_vbo: glow::Buffer,
    sphere_ebo: glow::Buffer,
    sphere_index_count: i32,

    engine_light_pos: Cell<Vec3>,
    engine_light_col: Cell<Vec3>,
    /// `true` while `draw_neighbor_bodies` reuses the planet passes at the far plane (no depth writes).
    pub(super) sky_body: Cell<bool>,
    /// Inertial sky frame (polar axis = +Y column) + daytime sky veil captured by `draw_background`.
    pub(super) sky_ctx: Cell<(Mat3, f32)>,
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
            let surface_program =
                super::compile_program(gl, PLANET_SURFACE_VERT_SRC, PLANET_SURFACE_FRAG_SRC)?;
            let atmo_program = super::compile_program(gl, ATMO_VERT_SRC, ATMO_FRAG_SRC)?;
            let ring_program = super::compile_program(gl, RING_VERT_SRC, RING_FRAG_SRC)?;

            let sky_uniforms = SkyUniforms::query(gl, sky_program);
            let star_uniforms = StarUniforms::query(gl, star_program);
            let earth_uniforms = EarthUniforms::query(gl, earth_program);
            let terrain_uniforms = TerrainUniforms::query(gl, terrain_program);
            let surface_uniforms = PlanetSurfaceUniforms::query(gl, surface_program);
            let atmo_uniforms = AtmoUniforms::query(gl, atmo_program);
            let ring_uniforms = RingUniforms::query(gl, ring_program);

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

            // 6. Static unit quad VAO/VBO for Jovian equatorial planetary rings (1 draw call)
            let ring_quad: [[f32; 2]; 6] = [
                [-1.0, -1.0],
                [1.0, -1.0],
                [1.0, 1.0],
                [-1.0, -1.0],
                [1.0, 1.0],
                [-1.0, 1.0],
            ];
            let ring_vao = gl.create_vertex_array().map_err(|e| e.to_string())?;
            let ring_vbo = gl.create_buffer().map_err(|e| e.to_string())?;
            gl.bind_vertex_array(Some(ring_vao));
            gl.bind_buffer(glow::ARRAY_BUFFER, Some(ring_vbo));
            gl.buffer_data_u8_slice(
                glow::ARRAY_BUFFER,
                bytemuck::cast_slice(&ring_quad),
                glow::STATIC_DRAW,
            );
            gl.enable_vertex_attrib_array(0);
            gl.vertex_attrib_pointer_f32(0, 2, glow::FLOAT, false, 8, 0);
            gl.bind_vertex_array(None);

            // 7. Dynamic VAO/VBO/EBO for dedicated quadtree planetary surface shader (`planet_surface`)
            let surface_vao = gl.create_vertex_array().map_err(|e| e.to_string())?;
            let surface_vbo = gl.create_buffer().map_err(|e| e.to_string())?;
            let surface_ebo = gl.create_buffer().map_err(|e| e.to_string())?;
            gl.bind_vertex_array(Some(surface_vao));
            gl.bind_buffer(glow::ARRAY_BUFFER, Some(surface_vbo));
            gl.bind_buffer(glow::ELEMENT_ARRAY_BUFFER, Some(surface_ebo));
            let s_stride = size_of::<PlanetSurfaceVertex>() as i32;
            gl.enable_vertex_attrib_array(0);
            gl.vertex_attrib_pointer_f32(0, 3, glow::FLOAT, false, s_stride, 0);
            gl.enable_vertex_attrib_array(1);
            gl.vertex_attrib_pointer_f32(1, 3, glow::FLOAT, false, s_stride, 12);
            gl.enable_vertex_attrib_array(2);
            gl.vertex_attrib_pointer_f32(2, 4, glow::FLOAT, false, s_stride, 24);
            gl.enable_vertex_attrib_array(3);
            gl.vertex_attrib_pointer_f32(3, 2, glow::FLOAT, false, s_stride, 40);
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
                atlases: Default::default(),
                terrain_program,
                terrain_uniforms,
                clipmap_vao,
                clipmap_vbo,
                clipmap_ebo,
                clipmap_index_count: clip_indices.len() as i32,
                surface_program,
                surface_uniforms,
                surface_vao,
                surface_vbo,
                surface_ebo,
                atmo_program,
                atmo_uniforms,
                ring_program,
                ring_uniforms,
                ring_vao,
                ring_vbo,
                sphere_vao,
                sphere_vbo,
                sphere_ebo,
                sphere_index_count: sphere_indices.len() as i32,
                engine_light_pos: Cell::new(Vec3::ZERO),
                engine_light_col: Cell::new(Vec3::ZERO),
                sky_body: Cell::new(false),
                sky_ctx: Cell::new((Mat3::IDENTITY, 0.0)),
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
            (camera_pos - planet.center)
                .try_normalize()
                .unwrap_or(Vec3::Y)
        } else {
            Vec3::Y
        };
        // Neighbour bodies drawn next share this inertial frame and get veiled by the daytime sky
        let lit_sky = planet.enabled && planet.atmo_top_radius > planet.radius * 1.0005;
        let veil = if lit_sky { (1.0 - alt).powf(1.55) * smoothstep_f32(-0.14, 0.20, local_up.dot(sun_dir)) } else { 0.0 };
        self.sky_ctx.set((planet.body_basis * Mat3::from_rotation_y(-planet.rotation_rad), veil));

        unsafe {
            // Early-Z sky pass: render sky dome AFTER opaque geometry at far clip plane (z = 1.0)
            // with GL_LEQUAL + depth_mask(false) so Hi-Z immediately culls 50-80% of sky fragments!
            gl.enable(glow::DEPTH_TEST);
            gl.depth_func(glow::LEQUAL);
            gl.depth_mask(false);
            gl.disable(glow::CULL_FACE);

            // 1. Fullscreen Sky Dome + Milky Way + Sun Disc & Corona (1 draw call, z = 1.0)
            gl.disable(glow::BLEND);
            gl.use_program(Some(self.sky_program));
            let has_atmo = planet.atmo_top_radius > planet.radius * 1.0005;
            let su = &self.sky_uniforms;
            u_mat4(gl, &su.inv_vp_centered, &inv_vp);
            u_vec3(gl, &su.sun_dir, sun_dir);
            u_vec3(gl, &su.local_up, local_up);
            u_f32(gl, &su.altitude_norm, alt);
            u_f32(gl, &su.planet_enabled, if planet.enabled { 1.0 } else { 0.0 });
            u_f32(gl, &su.time_s, drift(planet.time_s, 32768.).0);
            u_rgb(gl, &su.atmo_tint, planet.atmo_tint);
            u_f32(gl, &su.atmo_strength, if has_atmo { 1.0 } else { 0.0 });
            gl.bind_vertex_array(Some(self.sky_vao));
            gl.draw_arrays(glow::TRIANGLES, 0, 3);

            // 2. Multi-magnitude spectral GPU starfield (1 draw call, GL_POINTS at far depth)
            if planet.draw_stars {
                let sun_elev = local_up.dot(sun_dir);
                let day_glare = if planet.enabled && has_atmo {
                    let day_f = ((sun_elev + 0.06) / 0.24).clamp(0.0, 1.0);
                    day_f * (1.0 - alt).powf(1.45)
                } else {
                    0.0
                };
                // Boost crisp stars cleanly on night launchpad (sun_elev < 0.05) & airless worlds
                let night_boost = if sun_elev < 0.05 { 1.35 } else { 1.0 };
                let star_vis = ((1.0 - day_glare * 1.15).clamp(0.0, 1.0) * night_boost).clamp(0.0, 1.45);

                if star_vis > 0.01 {
                    let vp = view_proj.to_cols_array();
                    gl.depth_range_f32(1.0, 1.0);
                    gl.enable(glow::BLEND);
                    gl.blend_func(glow::SRC_ALPHA, glow::ONE);
                    gl.enable(glow::PROGRAM_POINT_SIZE);

                    gl.use_program(Some(self.star_program));
                    let stu = &self.star_uniforms;
                    u_mat4(gl, &stu.view_proj, &vp);
                    u_f32(gl, &stu.time_s, crate::renderer::oscillator_time(planet.time_s));
                    u_f32(gl, &stu.star_vis, star_vis);
                    u_f32(gl, &stu.twinkle_amt, (1.0 - alt).clamp(0.0, 1.0));

                    gl.bind_vertex_array(Some(self.star_vao));
                    gl.draw_arrays(glow::POINTS, 0, self.star_count);
                    gl.disable(glow::PROGRAM_POINT_SIZE);
                    gl.depth_range_f32(0.0, 1.0);
                }
            }

            gl.depth_func(glow::LESS);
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

        // Local 160 km KSC curved terrain clipmap is only active on Terran (body_style == 0) in meters
        let sky = self.sky_body.get();
        let clipmap_info = if planet.body_style == 0 && planet.radius > 50_000.0 && !sky {
            let alt_m = (planet.center.length() - planet.radius).max(0.0);
            if alt_m < CLIPMAP_MAX_ALT_M {
                let fade_alpha = 1.0 - smoothstep_f32(30_000.0, 70_000.0, alt_m);
                if fade_alpha > 0.004 {
                    Some((alt_m, fade_alpha))
                } else {
                    None
                }
            } else {
                None
            }
        } else {
            None
        };

        // Only use the opaque-clipmap-first Early-Z pass below 14 km, where the geometric horizon
        // (< 130 km on a 600 km world) sits completely inside the 160 km clipmap AND aerial haze
        // hides the outer rim cleanly. Above 14 km, draw earth_program first and blend terrain with
        // edge_fade so there is ZERO horizon pop at 34.7 km as fade_alpha transitions 30..70 km!
        let opaque_clipmap_first = matches!(clipmap_info, Some((alt_m, _)) if alt_m < 14_000.0);

        unsafe {
            // Below 14 km, draw the opaque local terrain clipmap FIRST (writing depth, zero redundant
            // DEPTH_BUFFER_BIT clear, Early-Z enabled!). Then draw the orbital Earth sphere with slight
            // positive polygon offset behind it so hardware Hi-Z/Early-Z immediately culls 100% of
            // earth.frag pixels under the clipmap while covering any distant limb cleanly.
            if let Some((alt_m, _)) = clipmap_info {
                if opaque_clipmap_first {
                    self.draw_local_terrain_clipmap(gl, &vp, camera_pos, sun_dir, planet, alt_m, 2.0);
                }
            }

            // Sky-neighbour pass: far plane, no depth writes, veiled by the daytime sky via CONSTANT_ALPHA
            gl.enable(glow::DEPTH_TEST);
            gl.depth_func(if sky { glow::LEQUAL } else { glow::LESS });
            gl.depth_mask(!sky);
            if sky { gl.enable(glow::BLEND); gl.blend_func(glow::ONE, glow::CONSTANT_ALPHA); } else { gl.disable(glow::BLEND); }
            gl.enable(glow::CULL_FACE);
            gl.cull_face(glow::BACK);
            if opaque_clipmap_first {
                // Push background Earth sphere slightly back in Z so the opaque clipmap drawn first
                // always wins depth cleanly along the outer horizon rim with zero Z-fighting.
                gl.enable(glow::POLYGON_OFFSET_FILL);
                gl.polygon_offset(4.0, 8.0);
            }

            // 1. Pre-baked orbital Earth sphere (1 draw call, 2 texture samples)
            gl.use_program(Some(self.earth_program));
            gl.active_texture(glow::TEXTURE0);
            gl.bind_texture(glow::TEXTURE_2D, Some(self.earth_albedo_tex));
            gl.active_texture(glow::TEXTURE1);
            gl.bind_texture(glow::TEXTURE_2D, Some(self.earth_aux_tex));

            let eu = &self.earth_uniforms;
            gl.active_texture(glow::TEXTURE2);
            let atlas = self.atlases.borrow_mut().poll(gl, planet.terrain_key);
            gl.bind_texture(glow::TEXTURE_2D, Some(atlas.unwrap_or(self.earth_albedo_tex)));
            u_i32(gl, &eu.atlas, 2);
            u_i32(gl, &eu.atlas_ready, atlas.is_some() as i32);
            u_i32(gl, &eu.planet_seed, planet.terrain_key as i32);
            let basis = planet.body_basis.to_cols_array();
            u_i32(gl, &eu.albedo_tex, 0);
            u_i32(gl, &eu.aux_tex, 1);
            u_mat4(gl, &eu.view_proj, &vp);
            u_vec3(gl, &eu.planet_center, planet.center);
            u_f32(gl, &eu.radius, planet.radius);
            u_mat3(gl, &eu.body_basis, &basis);
            u_vec3(gl, &eu.camera_pos, camera_pos);
            u_vec3(gl, &eu.sun_dir, sun_dir);
            let t = planet.time_s;
            u_f32(gl, &eu.time_s, drift(t, 32768.).0);
            gl.uniform_4_f32(eu.orbit_phase.as_ref(),
                (t * 0.0022).rem_euclid(1.) as f32,
                (t * 0.035).rem_euclid(5. * std::f64::consts::TAU) as f32,
                crate::renderer::phase(t, 0.010), crate::renderer::phase(t, 0.018));
            u_f32(gl, &eu.atmo_strength, if has_atmo { 1.0 } else { 0.0 });
            u_i32(gl, &eu.body_style, planet.body_style as i32);
            u_rgb(gl, &eu.primary_col, planet.primary_color);
            u_rgb(gl, &eu.secondary_col, planet.secondary_color);
            u_rgb(gl, &eu.atmo_tint, planet.atmo_tint);
            u_f32(gl, &eu.has_rings, if planet.has_rings { 1.0 } else { 0.0 });
            u_f32(gl, &eu.ring_tilt_rad, JOVIAN_RING_TILT_DEG.to_radians());

            gl.bind_vertex_array(Some(self.sphere_vao));
            gl.draw_elements(glow::TRIANGLES, self.sphere_index_count, glow::UNSIGNED_INT, 0);
            if opaque_clipmap_first { gl.disable(glow::POLYGON_OFFSET_FILL); }
            gl.active_texture(glow::TEXTURE2);
            gl.bind_texture(glow::TEXTURE_2D, None);
            gl.active_texture(glow::TEXTURE1);
            gl.bind_texture(glow::TEXTURE_2D, None);
            gl.active_texture(glow::TEXTURE0);
            gl.bind_texture(glow::TEXTURE_2D, None);

            // 2. Blended Local Curved Terrain Clipmap (14..75 km, smoothly feathered over Earth with edge_fade)
            if let Some((alt_m, fade_alpha)) = clipmap_info {
                if !opaque_clipmap_first {
                    self.draw_local_terrain_clipmap(gl, &vp, camera_pos, sun_dir, planet, alt_m, fade_alpha);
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
        let body_north = planet
            .body_basis
            .y_axis
            .try_normalize()
            .unwrap_or(Vec3::NEG_Z);
        let anchor_east = body_north
            .cross(anchor_up)
            .try_normalize()
            .unwrap_or(Vec3::X);
        let anchor_north = anchor_up
            .cross(anchor_east)
            .try_normalize()
            .unwrap_or(Vec3::NEG_Z);

        // Compute body-fixed geodesic offset (East, North) in meters from KSC launchpad (+X at equator)
        // so terrain hills, crawlerway, coastline, and mountains stay locked to the rotating planet!
        let mut local_sub = planet.body_basis.transpose() * anchor_up;
        if (local_sub - planet.pad_dir).length_squared() < 1e-9 {
            local_sub = planet.pad_dir;
        }
        let lat_rad = local_sub.y.clamp(-1.0, 1.0).asin();
        let lon_rad = (-local_sub.z).atan2(local_sub.x); // body-fixed -Z is +East at lon 0
        let ksc_east_m = lon_rad * planet.radius;
        let ksc_north_m = lat_rad * planet.radius;

        gl.enable(glow::DEPTH_TEST);
        gl.depth_func(glow::LESS);
        // Below 14 km (`fade_alpha > 1.5` sentinel), clipmap is drawn FIRST as fully opaque geometry
        // (writing depth, no blending) so Early-Z culls earth.frag + sky.frag behind it!
        // Above 14 km (14..75 km), draw blended over Earth with negative polygon_offset + edge_fade.
        if fade_alpha > 1.5 {
            gl.depth_mask(true);
            gl.disable(glow::BLEND);
        } else {
            gl.depth_mask(false);
            gl.enable(glow::POLYGON_OFFSET_FILL);
            gl.polygon_offset(-4.0, -8.0);
            gl.enable(glow::BLEND);
            gl.blend_func(glow::SRC_ALPHA, glow::ONE_MINUS_SRC_ALPHA);
        }
        gl.enable(glow::CULL_FACE);
        gl.cull_face(glow::BACK);

        gl.use_program(Some(self.terrain_program));
        let tu = &self.terrain_uniforms;
        u_mat4(gl, &tu.view_proj, vp);
        u_vec3(gl, &tu.planet_center, planet.center);
        u_f32(gl, &tu.radius, planet.radius);
        u_vec3(gl, &tu.anchor_up, anchor_up);
        u_vec3(gl, &tu.anchor_east, anchor_east);
        u_vec3(gl, &tu.anchor_north, anchor_north);
        if let Some(loc) = &tu.ksc_offset {
            gl.uniform_2_f32(Some(loc), ksc_east_m, ksc_north_m);
        }
        u_f32(gl, &tu.alt_m, alt_m);
        u_vec3(gl, &tu.camera_pos, camera_pos);
        u_vec3(gl, &tu.sun_dir, sun_dir);
        u_f32(gl, &tu.time_s, planet.time_s as f32);
        u_f32(gl, &tu.fade_alpha, fade_alpha);
        u_vec3(gl, &tu.engine_light_pos, self.engine_light_pos.get());
        u_vec3(gl, &tu.engine_light_col, self.engine_light_col.get());

        gl.bind_vertex_array(Some(self.clipmap_vao));
        gl.draw_elements(glow::TRIANGLES, self.clipmap_index_count, glow::UNSIGNED_INT, 0);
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
        let sky = self.sky_body.get();

        unsafe {
            gl.enable(glow::DEPTH_TEST);
            gl.depth_func(if sky { glow::LEQUAL } else { glow::LESS });
            gl.depth_mask(false);
            gl.enable(glow::BLEND);
            gl.blend_func(glow::ONE, glow::ONE);
            gl.enable(glow::CULL_FACE);
            gl.cull_face(glow::FRONT);

            gl.use_program(Some(self.atmo_program));
            let au = &self.atmo_uniforms;
            u_mat4(gl, &au.view_proj, &vp);
            u_vec3(gl, &au.planet_center, planet.center);
            u_f32(gl, &au.radius, planet.radius);
            u_f32(gl, &au.atmo_radius, atmo_r);
            u_vec3(gl, &au.camera_pos, camera_pos);
            u_vec3(gl, &au.sun_dir, sun_dir);
            u_f32(gl, &au.altitude_norm, planet.altitude_norm.clamp(0.0, 1.0));
            u_rgb(gl, &au.atmo_tint, planet.atmo_tint);
            u_mat3(gl, &au.body_basis, &planet.body_basis.to_cols_array());
            u_f32(gl, &au.time_s, drift(planet.time_s, 32768.).0);
            u_f32(gl, &au.aurora, super::aurora_kind(planet.body_style));
            u_f32(gl, &au.sky_body, if sky { 1.0 } else { 0.0 });

            gl.bind_vertex_array(Some(self.sphere_vao));
            gl.draw_elements(glow::TRIANGLES, self.sphere_index_count, glow::UNSIGNED_INT, 0);
            gl.cull_face(glow::BACK);
            gl.disable(glow::CULL_FACE);
            gl.depth_mask(true);
        }
    }

    pub(crate) fn upload_quadtree_surface(
        &self, gl: &glow::Context, vertices: &[PlanetSurfaceVertex], indices: &[u32],
    ) {
        if vertices.is_empty() || indices.is_empty() { return; }
        unsafe {
            gl.bind_vertex_array(Some(self.surface_vao));
            gl.bind_buffer(glow::ARRAY_BUFFER, Some(self.surface_vbo));
            gl.buffer_data_u8_slice(
                glow::ARRAY_BUFFER,
                bytemuck::cast_slice(vertices),
                glow::STREAM_DRAW,
            );
            gl.bind_buffer(glow::ELEMENT_ARRAY_BUFFER, Some(self.surface_ebo));
            gl.buffer_data_u8_slice(
                glow::ELEMENT_ARRAY_BUFFER,
                bytemuck::cast_slice(indices),
                glow::STREAM_DRAW,
            );

            gl.bind_vertex_array(None);
        }
    }

    /// Render adaptive quadtree planetary terrain using the dedicated `planet_surface` shader
    /// (triplanar micro-relief, strata, dunes, Lommel-Seeliger + Hapke opposition surge, ocean waves).
    #[allow(clippy::too_many_arguments, dead_code)]
    pub fn draw_quadtree_surface(
        &self,
        gl: &glow::Context,
        view_proj: Mat4,
        light_vp: Mat4,
        camera_pos: Vec3,
        planet: &PlanetRenderParams,
        sun_vis: f32,
        shadow_tex: Option<glow::Texture>,
        vertices: &[PlanetSurfaceVertex],
        indices: &[u32],
    ) {
        if !planet.enabled || vertices.is_empty() || indices.is_empty() {
            return;
        }
        let vp = view_proj.to_cols_array();
        let lvp = light_vp.to_cols_array();
        let basis = planet.body_basis.to_cols_array();
        let sun_dir = safe_sun_dir(planet.sun_dir);
        let has_atmo = planet.atmo_top_radius > planet.radius * 1.0005;
        let alt_m = ((camera_pos - planet.center).length() - planet.radius).max(0.0);
        let eng_pos = self.engine_light_pos.get();
        let eng_col = self.engine_light_col.get();

        unsafe {
            gl.enable(glow::DEPTH_TEST);
            gl.depth_func(glow::LESS);
            gl.depth_mask(true);
            gl.disable(glow::BLEND);
            gl.disable(glow::CULL_FACE);

            gl.bind_vertex_array(Some(self.surface_vao));
            gl.use_program(Some(self.surface_program));
            let u = &self.surface_uniforms;
            u_i32(gl, &u.planet_seed, planet.terrain_key as i32);
            u_vec3(gl, &u.pad_dir, planet.pad_dir);
            // Warm the atlas for the orbit transition while the local mesh is in view.
            if alt_m > 0.20 * planet.radius {
                gl.active_texture(glow::TEXTURE2);
                self.atlases.borrow_mut().poll(gl, planet.terrain_key);
            }
            u_mat4(gl, &u.view_proj, &vp);
            u_mat4(gl, &u.light_vp, &lvp);
            u_vec3(gl, &u.planet_center, planet.center);
            u_mat3(gl, &u.body_basis, &basis);
            u_vec3(gl, &u.camera_pos, camera_pos);
            u_vec3(gl, &u.sun_dir, sun_dir);
            u_f32(gl, &u.sun_vis, sun_vis.clamp(0.0, 1.0));
            let t = planet.time_s;
            let (a, b) = drift(t, 32768.);
            let (c, d) = drift(t, 1024.);
            gl.uniform_4_f32(u.time_s.as_ref(), a, b, c, d);
            gl.uniform_4_f32_slice(u.wave_phase.as_ref(), &wave_phases(t));
            gl.uniform_4_f32(u.chop_phase.as_ref(), crate::renderer::phase(t, 5.6),
                crate::renderer::phase(t, 6.7), crate::renderer::phase(t, 1.55), 0.);
            u_f32(gl, &u.atmo_strength, if has_atmo { 1.0 } else { 0.0 });
            u_rgb(gl, &u.atmo_tint, planet.atmo_tint);
            u_rgb(gl, &u.primary_col, planet.primary_color);
            u_i32(gl, &u.body_style, planet.body_style as i32);
            u_f32(gl, &u.alt_m, alt_m);
            u_vec3(gl, &u.engine_light_pos, eng_pos);
            u_vec3(gl, &u.engine_light_col, eng_col);
            let frame = super::surface_shading_frame(planet);
            u_mat3(gl, &u.bf_from_local, &frame.bf_from_local.to_cols_array());
            u_vec3(gl, &u.lattice_hi, frame.lattice_hi);
            u_vec3(gl, &u.lattice_lo, frame.lattice_lo);

            gl.active_texture(glow::TEXTURE3);
            gl.bind_texture(glow::TEXTURE_2D, shadow_tex);
            u_i32(gl, &u.shadow_map, 3);
            u_f32(gl, &u.shadow_enabled, if shadow_tex.is_some() { 1.0 } else { 0.0 });

            gl.draw_elements(glow::TRIANGLES, indices.len() as i32, glow::UNSIGNED_INT, 0);

            gl.bind_texture(glow::TEXTURE_2D, None);
            gl.active_texture(glow::TEXTURE0);
            gl.bind_vertex_array(None);
            gl.disable(glow::CULL_FACE);
        }
    }

    /// Render translucent banded tilted planetary rings (e.g. Jovian) with analytic planet shadow.
    pub fn draw_rings(
        &self,
        gl: &glow::Context,
        view_proj: Mat4,
        camera_pos: Vec3,
        planet: &PlanetRenderParams,
    ) {
        if !planet.enabled || !planet.has_rings || planet.radius <= 0.0 {
            return;
        }
        let vp = view_proj.to_cols_array();
        let ring_basis = planet.body_basis * Mat3::from_rotation_x(JOVIAN_RING_TILT_DEG.to_radians());
        let basis = ring_basis.to_cols_array();
        let sun_dir = safe_sun_dir(planet.sun_dir);
        let sky = self.sky_body.get();

        unsafe {
            gl.enable(glow::DEPTH_TEST);
            gl.depth_func(if sky { glow::LEQUAL } else { glow::LESS });
            gl.depth_mask(false);
            gl.enable(glow::BLEND);
            gl.blend_func(glow::SRC_ALPHA, glow::ONE_MINUS_SRC_ALPHA);
            gl.disable(glow::CULL_FACE);

            gl.use_program(Some(self.ring_program));
            let ru = &self.ring_uniforms;
            u_mat4(gl, &ru.view_proj, &vp);
            u_vec3(gl, &ru.planet_center, planet.center);
            u_f32(gl, &ru.radius, planet.radius);
            u_mat3(gl, &ru.body_basis, &basis);
            u_vec3(gl, &ru.sun_dir, sun_dir);
            u_vec3(gl, &ru.camera_pos, camera_pos);
            u_rgb(gl, &ru.primary_col, planet.primary_color);
            u_rgb(gl, &ru.secondary_col, planet.secondary_color);
            u_f32(gl, &ru.sky_body, if sky { 1.0 } else { 0.0 });

            gl.bind_vertex_array(Some(self.ring_vao));
            gl.draw_arrays(glow::TRIANGLES, 0, 6);
            gl.depth_mask(true);
            gl.disable(glow::BLEND);
        }
    }

    pub fn destroy(&self, gl: &glow::Context) {
        unsafe {
            gl.delete_program(self.sky_program);
            gl.delete_program(self.star_program);
            gl.delete_program(self.earth_program);
            gl.delete_program(self.terrain_program);
            gl.delete_program(self.surface_program);
            gl.delete_program(self.atmo_program);
            gl.delete_program(self.ring_program);
            gl.delete_texture(self.earth_albedo_tex);
            gl.delete_texture(self.earth_aux_tex);
            self.atlases.borrow_mut().clear(gl);
            gl.delete_vertex_array(self.sky_vao);
            gl.delete_vertex_array(self.star_vao);
            gl.delete_buffer(self.star_vbo);
            gl.delete_vertex_array(self.clipmap_vao);
            gl.delete_buffer(self.clipmap_vbo);
            gl.delete_buffer(self.clipmap_ebo);
            gl.delete_vertex_array(self.surface_vao);
            gl.delete_buffer(self.surface_vbo);
            gl.delete_buffer(self.surface_ebo);
            gl.delete_vertex_array(self.sphere_vao);
            gl.delete_buffer(self.sphere_vbo);
            gl.delete_buffer(self.sphere_ebo);
            gl.delete_vertex_array(self.ring_vao);
            gl.delete_buffer(self.ring_vbo);
        }
    }
}

const WAVE_RATES: [f64; 4] = [1.6151, 1.8212, 2.4208, 2.9380];

pub(crate) fn wave_phases(t: f64) -> [f32; 4] {
    WAVE_RATES.map(|rate| crate::renderer::phase(t, rate))
}

// Noise has no natural time period. Advect its sampling origin around a
// wide circle at unit speed, keeping both coordinates small even after years.
fn drift(t: f64, radius: f64) -> (f32, f32) {
    let (s, c) = (t / radius).sin_cos();
    ((radius * s) as f32, (radius * (1. - c)) as f32)
}

#[test]
fn wave_advance_is_continuous_across_epoch_boundaries_and_loads() {
    for t in [4096., 8192., 86_400_000., 1_000_000_000.] {
        let start = wave_phases(t - 0.1);
        let end = wave_phases(t + 0.1);
        assert_eq!(start, wave_phases(t - 0.1));
        for i in 0..4 {
            let advance = (end[i] - start[i]).rem_euclid(std::f32::consts::TAU);
            assert!((f64::from(advance) - 0.2 * WAVE_RATES[i]).abs() < 0.00001);
        }
    }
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

#[inline]
unsafe fn u_f32(gl: &glow::Context, loc: &Option<glow::UniformLocation>, v: f32) {
    if let Some(l) = loc { gl.uniform_1_f32(Some(l), v); }
}
#[inline]
unsafe fn u_i32(gl: &glow::Context, loc: &Option<glow::UniformLocation>, v: i32) {
    if let Some(l) = loc { gl.uniform_1_i32(Some(l), v); }
}
#[inline]
unsafe fn u_vec3(gl: &glow::Context, loc: &Option<glow::UniformLocation>, v: Vec3) {
    if let Some(l) = loc { gl.uniform_3_f32(Some(l), v.x, v.y, v.z); }
}
#[inline]
unsafe fn u_rgb(gl: &glow::Context, loc: &Option<glow::UniformLocation>, c: [f32; 3]) {
    if let Some(l) = loc { gl.uniform_3_f32(Some(l), c[0], c[1], c[2]); }
}
#[inline]
unsafe fn u_mat3(gl: &glow::Context, loc: &Option<glow::UniformLocation>, m: &[f32; 9]) {
    if let Some(l) = loc { gl.uniform_matrix_3_f32_slice(Some(l), false, m); }
}
#[inline]
unsafe fn u_mat4(gl: &glow::Context, loc: &Option<glow::UniformLocation>, m: &[f32; 16]) {
    if let Some(l) = loc { gl.uniform_matrix_4_f32_slice(Some(l), false, m); }
}
