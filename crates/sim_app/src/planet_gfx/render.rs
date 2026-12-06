use super::bake::bake_earth_textures;
use super::mesh::{
    build_radial_clipmap, build_starfield_vertices, build_unit_sphere, ClipmapVertex, SphereVertex,
    StarVertex,
};
use super::{
    AtmoUniforms, EarthUniforms, PlanetRenderParams, RingUniforms, SkyUniforms, StarUniforms,
    TerrainUniforms, ATMO_FRAG_SRC, ATMO_VERT_SRC, CLIPMAP_MAX_ALT_M, CLIPMAP_RINGS,
    CLIPMAP_SECTORS, EARTH_FRAG_SRC, EARTH_VERT_SRC, RING_FRAG_SRC, RING_VERT_SRC, SKY_FRAG_SRC,
    SKY_VERT_SRC, SPHERE_LAT_SEGS, SPHERE_LON_SEGS, STAR_FRAG_SRC, STAR_VERT_SRC,
    TERRAIN_FRAG_SRC, TERRAIN_VERT_SRC,
};
use glam::{Mat4, Vec3};
use glow::HasContext;
use std::cell::Cell;
use std::mem::size_of;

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
            let ring_program = super::compile_program(gl, RING_VERT_SRC, RING_FRAG_SRC)?;

            let sky_uniforms = SkyUniforms::query(gl, sky_program);
            let star_uniforms = StarUniforms::query(gl, star_program);
            let earth_uniforms = EarthUniforms::query(gl, earth_program);
            let terrain_uniforms = TerrainUniforms::query(gl, terrain_program);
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

            // 2. Multi-magnitude spectral GPU starfield (1 draw call, GL_POINTS at far depth)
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
                    // Push star points onto the far depth plane (z_ndc = 1.0) via depth_range(1.0, 1.0)
                    // while keeping star.vert untouched and ensuring LEQUAL passes only empty sky pixels!
                    let vp = view_proj.to_cols_array();
                    gl.depth_range_f32(1.0, 1.0);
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
        let clipmap_info = if planet.body_style == 0 && planet.radius > 50_000.0 {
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
                    self.draw_local_terrain_clipmap(
                        gl,
                        &vp,
                        camera_pos,
                        sun_dir,
                        planet,
                        alt_m,
                        2.0,
                    );
                }
            }

            gl.enable(glow::DEPTH_TEST);
            gl.depth_func(glow::LESS);
            gl.depth_mask(true);
            gl.disable(glow::BLEND);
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
            if let Some(loc) = &self.earth_uniforms.body_style {
                gl.uniform_1_i32(Some(loc), planet.body_style as i32);
            }
            if let Some(loc) = &self.earth_uniforms.primary_col {
                let c = planet.primary_color;
                gl.uniform_3_f32(Some(loc), c[0], c[1], c[2]);
            }
            if let Some(loc) = &self.earth_uniforms.secondary_col {
                let c = planet.secondary_color;
                gl.uniform_3_f32(Some(loc), c[0], c[1], c[2]);
            }
            if let Some(loc) = &self.earth_uniforms.atmo_tint {
                let c = planet.atmo_tint;
                gl.uniform_3_f32(Some(loc), c[0], c[1], c[2]);
            }

            gl.bind_vertex_array(Some(self.sphere_vao));
            gl.draw_elements(
                glow::TRIANGLES,
                self.sphere_index_count,
                glow::UNSIGNED_INT,
                0,
            );

            if opaque_clipmap_first {
                gl.disable(glow::POLYGON_OFFSET_FILL);
            }

            gl.active_texture(glow::TEXTURE1);
            gl.bind_texture(glow::TEXTURE_2D, None);
            gl.active_texture(glow::TEXTURE0);
            gl.bind_texture(glow::TEXTURE_2D, None);

            // 2. Blended Local Curved Terrain Clipmap (14..75 km, smoothly feathered over Earth with edge_fade)
            if let Some((alt_m, fade_alpha)) = clipmap_info {
                if !opaque_clipmap_first {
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
        let local_sub = planet.body_basis.transpose() * anchor_up;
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
            if let Some(loc) = &self.atmo_uniforms.atmo_tint {
                let c = planet.atmo_tint;
                gl.uniform_3_f32(Some(loc), c[0], c[1], c[2]);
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

    /// Render translucent banded equatorial planetary rings (e.g. Jovian) with analytic planet shadow.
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
        let basis = planet.body_basis.to_cols_array();
        let sun_dir = safe_sun_dir(planet.sun_dir);
        let p_col = planet.primary_color;
        let s_col = planet.secondary_color;

        unsafe {
            gl.enable(glow::DEPTH_TEST);
            gl.depth_func(glow::LESS);
            gl.depth_mask(false);
            gl.enable(glow::BLEND);
            gl.blend_func(glow::SRC_ALPHA, glow::ONE_MINUS_SRC_ALPHA);
            gl.disable(glow::CULL_FACE);

            gl.use_program(Some(self.ring_program));
            if let Some(loc) = &self.ring_uniforms.view_proj {
                gl.uniform_matrix_4_f32_slice(Some(loc), false, &vp);
            }
            if let Some(loc) = &self.ring_uniforms.planet_center {
                gl.uniform_3_f32(Some(loc), planet.center.x, planet.center.y, planet.center.z);
            }
            if let Some(loc) = &self.ring_uniforms.radius {
                gl.uniform_1_f32(Some(loc), planet.radius);
            }
            if let Some(loc) = &self.ring_uniforms.body_basis {
                gl.uniform_matrix_3_f32_slice(Some(loc), false, &basis);
            }
            if let Some(loc) = &self.ring_uniforms.sun_dir {
                gl.uniform_3_f32(Some(loc), sun_dir.x, sun_dir.y, sun_dir.z);
            }
            if let Some(loc) = &self.ring_uniforms.camera_pos {
                gl.uniform_3_f32(Some(loc), camera_pos.x, camera_pos.y, camera_pos.z);
            }
            if let Some(loc) = &self.ring_uniforms.primary_col {
                gl.uniform_3_f32(Some(loc), p_col[0], p_col[1], p_col[2]);
            }
            if let Some(loc) = &self.ring_uniforms.secondary_col {
                gl.uniform_3_f32(Some(loc), s_col[0], s_col[1], s_col[2]);
            }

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
            gl.delete_program(self.atmo_program);
            gl.delete_program(self.ring_program);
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
            gl.delete_vertex_array(self.ring_vao);
            gl.delete_buffer(self.ring_vbo);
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
