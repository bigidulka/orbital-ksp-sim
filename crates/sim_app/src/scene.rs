#[path = "part_meshes.rs"]
pub mod part_meshes;

use self::part_meshes::{get_or_build_part_mesh, stamp_cached_mesh, MeshTint};
use crate::renderer::PlanetRenderParams;
use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec3};
use sim_core::{DebrisBody, OrbitPoint, RuntimePart, SimWorld, Vessel};
use sim_data::{AttachMode, GameCatalog, PartDef, PartModule, VesselBlueprint};
use std::f32::consts::{FRAC_PI_2, FRAC_PI_4, TAU};

/// Interleaved 3D lit vertex for solid meshes (rocket parts, planet, launchpad, markers).
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct MeshVertex {
    pub pos: [f32; 3],
    pub normal: [f32; 3],
    pub color: [f32; 4], // rgb + emissive weight in a (0.0 = lit, 1.0 = unlit/emissive)
}

/// Simple colored line vertex (hangar grid, orbital trajectories, velocity/axis vectors).
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct LineVertex {
    pub pos: [f32; 3],
    pub color: [f32; 4],
}

/// Complete CPU-generated geometry snapshot for one rendered frame (works in headless `--smoke-test` too!).
#[derive(Debug, Default, Clone)]
pub struct SceneGeometry {
    pub solid_vertices: Vec<MeshVertex>,
    pub additive_vertices: Vec<MeshVertex>,
    pub line_vertices: Vec<LineVertex>,
    pub clear_color: [f32; 4],
    pub sun_dir: Vec3,
    pub view_proj: Mat4,
    pub camera_pos: Vec3,
}

/// Live 3D placement ghost preview descriptor for interactive KSP 1-style VAB snapping.
#[derive(Debug, Clone)]
pub struct VabGhostPreview {
    pub part_id: String,
    pub parent_uid: u64,
    pub attach_mode: AttachMode,
    pub local_offset: [f64; 3],
    pub symmetry_count: u8,
    pub valid: bool,
}

/// Interactive orbital camera shared across Hangar, Flight, and Map views.
#[derive(Debug, Clone)]
pub struct OrbitCamera {
    pub yaw: f32,
    pub pitch: f32,
    pub distance: f32,
    pub target: Vec3,
    pub fov_y_rad: f32,
}

impl OrbitCamera {
    pub fn hangar_default() -> Self {
        Self {
            yaw: 0.65,
            pitch: 0.25,
            distance: 18.0,
            target: Vec3::new(0.0, -3.5, 0.0),
            fov_y_rad: 48.0_f32.to_radians(),
        }
    }

    pub fn flight_default() -> Self {
        Self {
            yaw: 0.9,
            pitch: 0.22,
            distance: 24.0,
            target: Vec3::ZERO,
            fov_y_rad: 52.0_f32.to_radians(),
        }
    }

    pub fn map_default(body_radius_m: f64) -> Self {
        Self {
            yaw: 0.75,
            pitch: 0.45,
            distance: (body_radius_m as f32 / 1000.0) * 3.4, // Map uses 1 unit = 1 km!
            target: Vec3::ZERO,
            fov_y_rad: 45.0_f32.to_radians(),
        }
    }

    pub fn eye_position(&self) -> Vec3 {
        let cp = self.pitch.cos();
        let offset = Vec3::new(
            self.distance * cp * self.yaw.cos(),
            self.distance * self.pitch.sin(),
            self.distance * cp * self.yaw.sin(),
        );
        self.target + offset
    }

    pub fn view_proj(&self, aspect: f32, near: f32, far: f32) -> (Mat4, Vec3) {
        let eye = self.eye_position();
        let view = Mat4::look_at_rh(eye, self.target, Vec3::Y);
        let proj = Mat4::perspective_rh_gl(self.fov_y_rad, aspect.max(0.1), near, far);
        (proj * view, eye)
    }

    pub fn drag_orbit(&mut self, dx: f32, dy: f32) {
        self.yaw += dx * 0.008;
        self.pitch = (self.pitch + dy * 0.008).clamp(-1.45, 1.45);
    }

    pub fn zoom(&mut self, scroll_delta: f32, min_dist: f32, max_dist: f32) {
        let factor = (-scroll_delta * 0.0025).exp();
        self.distance = (self.distance * factor).clamp(min_dist, max_dist);
    }

    /// Unproject normalized viewport coordinates (`uv_x`, `uv_y` in `0.0..=1.0`, top-left origin)
    /// into a world-space picking ray `(origin, unit_dir)` matching `view_proj(aspect, near, far)`.
    pub fn screen_ray(&self, aspect: f32, uv_x: f32, uv_y: f32) -> (Vec3, Vec3) {
        let (vp, eye) = self.view_proj(aspect, 0.1, 400.0);
        let inv_vp = vp.inverse();
        let ndc_x = uv_x * 2.0 - 1.0;
        let ndc_y = 1.0 - uv_y * 2.0;

        let near_h = inv_vp * glam::Vec4::new(ndc_x, ndc_y, -1.0, 1.0);
        let far_h = inv_vp * glam::Vec4::new(ndc_x, ndc_y, 1.0, 1.0);
        let near_p = if near_h.w.abs() > 1e-6 {
            near_h.truncate() / near_h.w
        } else {
            eye
        };
        let far_p = if far_h.w.abs() > 1e-6 {
            far_h.truncate() / far_h.w
        } else {
            self.target
        };
        let dir = (far_p - near_p)
            .try_normalize()
            .unwrap_or_else(|| (self.target - eye).normalize_or(Vec3::NEG_Z));
        (eye, dir)
    }
}

/// Build the 3D Hangar / VAB scene geometry (backwards-compatible entry point delegating to `build_hangar_scene_v2`).
pub fn build_hangar_scene(
    blueprint: &VesselBlueprint,
    catalog: &GameCatalog,
    selected_uid: Option<u64>,
    show_markers: bool,
    camera: &OrbitCamera,
    aspect: f32,
) -> SceneGeometry {
    build_hangar_scene_v2(
        blueprint,
        catalog,
        selected_uid,
        None,
        None,
        &[],
        show_markers,
        camera,
        aspect,
    )
}

/// Build the upgraded KSP-grade 3D Hangar / VAB scene with:
/// - Bright industrial KSP-style VAB concrete floor, yellow assembly circle & walkways, hangar columns & steel catwalks
/// - Detailed cached aerospace part meshes with selection & hover highlighting
/// - Glowing green attach-node spheres (`open_nodes`)
/// - Translucent green/red 3D placement ghost preview (`ghost`) including all radial symmetry copies
/// - CoM (gold) & CoP (cyan) markers
#[allow(clippy::too_many_arguments)]
pub fn build_hangar_scene_v2(
    blueprint: &VesselBlueprint,
    catalog: &GameCatalog,
    selected_uid: Option<u64>,
    hovered_uid: Option<u64>,
    ghost: Option<&VabGhostPreview>,
    open_nodes: &[(u64, AttachMode, Vec3)],
    show_com_cop: bool,
    camera: &OrbitCamera,
    aspect: f32,
) -> SceneGeometry {
    // Bright industrial VAB daylight-bay atmosphere for crisp silhouette contrast behind rockets
    let mut geo = SceneGeometry {
        clear_color: [0.22, 0.25, 0.30, 1.0],
        sun_dir: Vec3::new(0.58, 0.78, 0.44).normalize(),
        ..Default::default()
    };
    let (vp, eye) = camera.view_proj(aspect, 0.1, 400.0);
    geo.view_proj = vp;
    geo.camera_pos = eye;

    let Ok(vessel) = Vessel::from_blueprint(blueprint, catalog) else {
        return geo;
    };
    let floor_y = (vessel.mass_props.bottom_extent_m as f32) - 0.15;
    let top_y = (vessel.mass_props.top_extent_m as f32).max(floor_y + 12.0);
    let bay_height = (top_y - floor_y + 16.0).clamp(28.0, 56.0);

    // 1. Industrial VAB interior (concrete deck, yellow assembly circle, walkways, perimeter trusses & catwalks)
    append_vab_interior(&mut geo.solid_vertices, &mut geo.line_vertices, floor_y, bay_height);

    // 2. Render all placed parts using cached KSP-grade aerospace meshes
    let rev = catalog.revision;
    for p in &vessel.parts {
        let Some(def) = catalog.part(&p.part_id) else {
            continue;
        };
        let tint = if selected_uid == Some(p.uid) {
            MeshTint::Selected
        } else if hovered_uid == Some(p.uid) {
            MeshTint::Hovered
        } else {
            MeshTint::None
        };
        append_runtime_part_meshes(
            &mut geo.solid_vertices,
            None,
            None,
            p,
            def,
            rev,
            Mat4::IDENTITY,
            tint,
            0.0,
            Vec3::ZERO,
            0.0,
        );
    }

    // 3. Glowing green attach-node spheres (KSP 1 VAB stack/radial attachment nodes)
    for &(_parent_uid, mode, pos) in open_nodes {
        let (r, col) = match mode {
            AttachMode::Radial => (0.17, [0.22, 0.92, 0.72, 0.95]),
            _ => (0.24, [0.22, 0.98, 0.34, 0.95]),
        };
        push_uv_sphere(&mut geo.solid_vertices, pos, r, 10, 7, col);
        // Subtle outer halo in additive pass for clear visibility against bright white tanks
        push_uv_sphere(
            &mut geo.additive_vertices,
            pos,
            r * 1.45,
            8,
            6,
            [col[0] * 0.45, col[1] * 0.55, col[2] * 0.35, 1.0],
        );
    }

    // 4. Live 3D ghost preview of part being placed (including all radial symmetry copies!)
    if let Some(g) = ghost {
        if let Some(def) = catalog.part(&g.part_id) {
            let parent_pos = vessel
                .parts
                .iter()
                .find(|p| p.uid == g.parent_uid)
                .map(|p| p.vessel_pos.as_vec3())
                .unwrap_or(Vec3::ZERO);
            let base_pos = parent_pos + Vec3::new(g.local_offset[0] as f32, g.local_offset[1] as f32, g.local_offset[2] as f32);
            let sym = g.symmetry_count.max(1) as usize;
            let radial_r = (base_pos.x * base_pos.x + base_pos.z * base_pos.z).sqrt();
            let base_angle = base_pos.z.atan2(base_pos.x);
            let cached = get_or_build_part_mesh(def, rev);
            let ghost_tint = MeshTint::Ghost { valid: g.valid };
            let ghost_add_col = if g.valid {
                [0.14, 0.65, 0.28, 1.0]
            } else {
                [0.72, 0.14, 0.12, 1.0]
            };

            for k in 0..sym {
                let angle = if sym > 1 {
                    base_angle + TAU * (k as f32) / (sym as f32)
                } else {
                    0.0
                };
                let pos = if sym > 1 && radial_r > 1e-3 {
                    Vec3::new(radial_r * angle.cos(), base_pos.y, radial_r * angle.sin())
                } else {
                    base_pos
                };
                let part_mat = Mat4::from_translation(pos) * Mat4::from_rotation_y(-angle);
                // Stamp into additive pass for glowing translucent hologram feel + crisp tinted solid core
                stamp_cached_mesh(&mut geo.solid_vertices, &cached, part_mat, ghost_tint);
                for v in &cached.vertices {
                    let wp = part_mat.transform_point3(Vec3::from_array(v.pos));
                    let wn = (glam::Mat3::from_mat4(part_mat) * Vec3::from_array(v.normal)).normalize_or(Vec3::Y);
                    geo.additive_vertices.push(MeshVertex {
                        pos: wp.to_array(),
                        normal: wn.to_array(),
                        color: ghost_add_col,
                    });
                }
            }

            // Highlight snap point marker when ghost is active (radial vs stack orientation)
            let snap_col = if g.valid {
                [0.24, 1.0, 0.42, 1.0]
            } else {
                [1.0, 0.24, 0.22, 1.0]
            };
            let snap_r = (def.dimensions.max_radius() as f32).max(0.4) * 1.15;
            match g.attach_mode {
                AttachMode::Radial => {
                    push_uv_sphere(&mut geo.solid_vertices, base_pos, 0.14, 8, 6, snap_col);
                    push_line(
                        &mut geo.line_vertices,
                        Vec3::new(parent_pos.x, base_pos.y, parent_pos.z),
                        base_pos,
                        snap_col,
                    );
                }
                AttachMode::Top | AttachMode::Bottom | AttachMode::Root => {
                    push_circle_xz(&mut geo.line_vertices, base_pos, snap_r, 24, snap_col);
                }
            }
        }
    }

    // 5. CoM (gold sphere) & CoP (cyan sphere) engineering markers
    if show_com_cop {
        let com = vessel.mass_props.com_body.as_vec3();
        let cop = vessel.mass_props.cop_body.as_vec3();
        push_uv_sphere(&mut geo.solid_vertices, com, 0.34, 12, 8, [1.0, 0.82, 0.12, 0.85]);
        push_line(&mut geo.line_vertices, com - Vec3::X * 2.4, com + Vec3::X * 2.4, [1.0, 0.82, 0.12, 1.0]);
        push_line(&mut geo.line_vertices, com - Vec3::Z * 2.4, com + Vec3::Z * 2.4, [1.0, 0.82, 0.12, 1.0]);

        push_uv_sphere(&mut geo.solid_vertices, cop, 0.30, 12, 8, [0.18, 0.85, 1.0, 0.85]);
        push_line(&mut geo.line_vertices, cop - Vec3::X * 2.0, cop + Vec3::X * 2.0, [0.18, 0.85, 1.0, 1.0]);
        push_line(&mut geo.line_vertices, cop - Vec3::Z * 2.0, cop + Vec3::Z * 2.0, [0.18, 0.85, 1.0, 1.0]);
    }

    geo
}

/// Build matching GPU `PlanetRenderParams` for the floating-origin Flight view.
pub fn build_flight_planet_params(world: &SimWorld, time_s: f32) -> PlanetRenderParams {
    let body = world.body();
    let r_body = body.radius_m;
    let alt = (world.vessel.pos.length() - r_body).max(0.0);
    let atmo_max = body
        .atmosphere
        .as_ref()
        .map(|a| a.max_altitude_m)
        .unwrap_or(0.0);

    let up_d = world.vessel.pos.normalize_or(glam::DVec3::X);
    let east_d = glam::DVec3::Y.cross(up_d).normalize_or(glam::DVec3::NEG_Z);
    let north_d = up_d.cross(east_d).normalize_or(glam::DVec3::Y);
    let local_to_world = glam::DMat3::from_cols(east_d, up_d, -north_d);
    let world_to_local = local_to_world.transpose();

    let sun_world = glam::DVec3::new(0.75, 0.35, 0.56).normalize();
    let sun_local = (world_to_local * sun_world).as_vec3().normalize();

    let planet_center_local = (world_to_local * (-world.vessel.pos)).as_vec3();
    let dist_to_center = planet_center_local.length();
    let scale_down = if dist_to_center > 850_000.0 {
        850_000.0 / dist_to_center
    } else {
        1.0
    };
    let p_center = planet_center_local * scale_down;
    let p_rad = (r_body as f32) * scale_down;
    let atmo_top_radius = if atmo_max > 0.0 {
        p_rad + ((atmo_max as f32) * scale_down).max(p_rad * 0.045)
    } else {
        p_rad
    };
    let altitude_norm = if atmo_max > 1.0 {
        (alt / (atmo_max * 0.92)).clamp(0.0, 1.0) as f32
    } else {
        1.0
    };

    let rot_rad = world.planet_rotation_rad() as f32;
    let body_rot = glam::Mat3::from_rotation_y(rot_rad);
    let w2l_f32 = glam::Mat3::from_cols(
        world_to_local.x_axis.as_vec3(),
        world_to_local.y_axis.as_vec3(),
        world_to_local.z_axis.as_vec3(),
    );

    PlanetRenderParams {
        enabled: true,
        center: p_center,
        radius: p_rad,
        atmo_top_radius,
        rotation_rad: rot_rad,
        body_basis: w2l_f32 * body_rot,
        sun_dir: sun_local,
        time_s,
        altitude_norm,
        draw_stars: true,
    }
}

/// Build matching GPU `PlanetRenderParams` for the 1 unit = 1 km Orbital Map view.
pub fn build_map_planet_params(world: &SimWorld, time_s: f32) -> PlanetRenderParams {
    const KM: f64 = 1000.0;
    let body = world.body();
    let r_km = (body.radius_m / KM) as f32;
    let atmo_top_radius = if let Some(atmo) = &body.atmosphere {
        ((body.radius_m + atmo.max_altitude_m) / KM) as f32
    } else {
        r_km
    };
    let rot_rad = world.planet_rotation_rad() as f32;

    PlanetRenderParams {
        enabled: true,
        center: Vec3::ZERO,
        radius: r_km,
        atmo_top_radius: atmo_top_radius.max(if body.atmosphere.is_some() {
            r_km * 1.045
        } else {
            r_km
        }),
        rotation_rad: rot_rad,
        body_basis: glam::Mat3::from_rotation_y(rot_rad),
        sun_dir: Vec3::new(0.75, 0.35, 0.56).normalize(),
        time_s,
        altitude_norm: 1.0,
        draw_stars: true,
    }
}

/// Build the 3D Launchpad & Flight scene using floating-origin vessel-centered rendering!
pub fn build_flight_scene(
    world: &SimWorld,
    camera: &OrbitCamera,
    aspect: f32,
    anim_time_s: f32,
) -> SceneGeometry {
    let body = world.body();
    let r_body = body.radius_m;
    let alt = (world.vessel.pos.length() - r_body).max(0.0);
    let atmo_max = body.atmosphere.as_ref().map(|a| a.max_altitude_m).unwrap_or(1.0);

    let sky_t = (1.0 - (alt / (atmo_max * 0.92)).clamp(0.0, 1.0)).powf(1.85) as f32;
    let ac = body.atmo_color;
    let clear_color = [
        0.012 + ac[0] * 0.62 * sky_t,
        0.015 + ac[1] * 0.78 * sky_t,
        0.032 + ac[2] * 0.95 * sky_t,
        1.0,
    ];

    let up_d = world.vessel.pos.normalize_or(glam::DVec3::X);
    let east_d = glam::DVec3::Y.cross(up_d).normalize_or(glam::DVec3::NEG_Z);
    let north_d = up_d.cross(east_d).normalize_or(glam::DVec3::Y);
    let local_to_world = glam::DMat3::from_cols(east_d, up_d, -north_d);
    let world_to_local = local_to_world.transpose();

    let sun_world = glam::DVec3::new(0.75, 0.35, 0.56).normalize();
    let sun_local = (world_to_local * sun_world).as_vec3().normalize();

    let mut geo = SceneGeometry {
        clear_color,
        sun_dir: sun_local,
        ..Default::default()
    };

    let (vp, eye) = camera.view_proj(aspect, 0.2, 2_500_000.0);
    geo.view_proj = vp;
    geo.camera_pos = eye;

    // 1. Space Center Launchpad Complex (concrete deck, flame trench, 4 clamp towers, crawlerway & VAB silhouette)
    let (pad_pos_w, pad_up_w) = world.launchpad_world_pose();
    let pad_rel_w = pad_pos_w - world.vessel.pos;
    let pad_dist_m = pad_rel_w.length();
    if pad_dist_m < 40_000.0 {
        let pad_rel_l = (world_to_local * pad_rel_w).as_vec3();
        let pad_up_l = (world_to_local * pad_up_w).as_vec3().normalize();
        append_launchpad(&mut geo.solid_vertices, pad_rel_l, pad_up_l, anim_time_s);

        // 1b. Launchpad Flame-Trench Exhaust Smoke & Steam Billows during ignition & liftoff
        if pad_dist_m < 140.0 && world.vessel.current_thrust_n > 1_000.0 {
            let thrust_norm = ((world.vessel.current_thrust_n / 1_600_000.0).sqrt() as f32).clamp(0.25, 1.4);
            let proximity = (1.0 - (pad_dist_m as f32 / 140.0)).clamp(0.0, 1.0);
            append_launchpad_smoke(
                &mut geo.solid_vertices,
                &mut geo.additive_vertices,
                pad_rel_l,
                pad_up_l,
                thrust_norm,
                proximity,
                anim_time_s,
            );
        }
    }

    // 1c. 3D Volumetric-Feel Ascent Cloud Deck Layer at 5.5-8.5 km Altitude (anchored in planet surface frame!)
    if alt < 35_000.0 {
        let rot_q = glam::DQuat::from_rotation_y(world.planet_rotation_rad());
        let body_fixed_to_local = world_to_local * glam::DMat3::from_quat(rot_q);
        append_ascent_clouds(
            &mut geo.solid_vertices,
            pad_pos_w,
            pad_up_w,
            world.vessel.pos,
            world_to_local,
            body_fixed_to_local,
            alt as f32,
            sun_local,
        );
    }

    // Surface-relative airflow vector in local vessel-centered frame (used for parachutes & reentry bow shock)
    let omega_vec = glam::DVec3::new(0.0, body.angular_velocity_rad_s(), 0.0);
    let v_surface_w = world.vessel.vel - omega_vec.cross(world.vessel.pos);
    let v_surface_l = (world_to_local * v_surface_w).as_vec3();
    let p_ratio = world.last_atmo.pressure_ratio as f32;

    // 2. Active spacecraft centered at floating origin (0, 0, 0)
    let vessel_rot_local = (glam::DQuat::from_mat3(&world_to_local) * world.vessel.rot).as_quat();
    let com_shift = -world.vessel.mass_props.com_body.as_vec3();
    let vessel_mat = Mat4::from_quat(vessel_rot_local) * Mat4::from_translation(com_shift);
    let heat_glow = ((world.aero_state.max_part_temp_k - 550.0) / 1400.0).clamp(0.0, 1.0) as f32;
    let rev = world.catalog.revision;

    for p in &world.vessel.parts {
        let Some(def) = world.catalog.part(&p.part_id) else {
            continue;
        };
        append_runtime_part_meshes(
            &mut geo.solid_vertices,
            Some(&mut geo.additive_vertices),
            Some(&mut geo.line_vertices),
            p,
            def,
            rev,
            vessel_mat,
            MeshTint::Heat(heat_glow),
            p_ratio,
            v_surface_l,
            anim_time_s,
        );
    }

    // 3. Reentry / Hypersonic Plasma Bow Shock wrapping the leading face along airflow vector v_air_hat
    if world.aero_state.heat_flux_w_m2 > 35_000.0 {
        append_reentry_plasma(
            &mut geo.additive_vertices,
            vessel_mat,
            &world.vessel,
            v_surface_l,
            world.aero_state.heat_flux_w_m2 as f32,
            anim_time_s,
        );
    }

    // 4. Detached spent stage debris flying away physically!
    for debris in &world.debris {
        append_debris_body(
            &mut geo.solid_vertices,
            debris,
            &world.catalog,
            world.vessel.pos,
            world_to_local,
        );
    }

    geo
}

/// Build the planet-scale 3D Orbital Map scene (1 render unit = 1 km!).
pub fn build_map_scene(
    world: &SimWorld,
    camera: &OrbitCamera,
    aspect: f32,
) -> SceneGeometry {
    const KM: f64 = 1000.0;
    let body = world.body();
    let mut geo = SceneGeometry {
        clear_color: [0.015, 0.020, 0.038, 1.0],
        sun_dir: Vec3::new(0.75, 0.35, 0.56).normalize(),
        ..Default::default()
    };

    let r_km = (body.radius_m / KM) as f32;
    let near = (camera.distance * 0.02).clamp(10.0, (camera.distance - r_km * 1.15).max(10.0));
    let far = (camera.distance * 12.0).max(500_000.0);
    let (vp, eye) = camera.view_proj(aspect, near, far);
    geo.view_proj = vp;
    geo.camera_pos = eye;

    // Equatorial reference grid ring
    push_circle_xz(
        &mut geo.line_vertices,
        Vec3::ZERO,
        r_km * 1.008,
        96,
        [0.35, 0.55, 0.78, 0.35],
    );

    // Child bodies (Moon / Selene) and their orbits
    for (_id, _name, mpos, mrad, mcol) in world.child_body_positions() {
        let mp = (mpos / KM).as_vec3();
        let mr = ((mrad / KM) as f32).max(25.0);
        push_uv_sphere(&mut geo.solid_vertices, mp, mr, 20, 14, [mcol[0], mcol[1], mcol[2], 0.0]);
        push_circle_xz(&mut geo.line_vertices, Vec3::ZERO, mp.length(), 128, [0.42, 0.45, 0.52, 0.45]);
    }

    // Exact analytical Keplerian trajectory line
    append_orbit_curve(&mut geo.line_vertices, &world.orbit_points, KM, [0.22, 0.82, 1.0, 1.0]);

    // Vessel marker (bright lime sphere)
    let v_pos_km = (world.vessel.pos / KM).as_vec3();
    let marker_r = (camera.distance * 0.013).clamp(12.0, 220.0);
    push_uv_sphere(&mut geo.solid_vertices, v_pos_km, marker_r, 12, 8, [0.30, 1.0, 0.48, 0.95]);

    // Ap (cyan) and Pe (amber) node markers on the ellipse
    if let Some(ap) = world.orbit.apoapsis_pos() {
        let ap_km = (ap / KM).as_vec3();
        push_uv_sphere(&mut geo.solid_vertices, ap_km, marker_r * 0.9, 10, 6, [0.20, 0.85, 1.0, 0.95]);
    }
    if let Some(pe) = world.orbit.periapsis_pos() {
        if world.orbit.periapsis_radius_m > body.radius_m * 0.85 {
            let pe_km = (pe / KM).as_vec3();
            push_uv_sphere(&mut geo.solid_vertices, pe_km, marker_r * 0.9, 10, 6, [1.0, 0.72, 0.16, 0.95]);
        }
    }

    geo
}

/// Project a 3D world point into 2D screen pixels inside `viewport_rect` (for Ap/Pe/Vessel map badges).
pub fn project_to_screen(vp: Mat4, world_pos: Vec3, rect: egui::Rect) -> Option<egui::Pos2> {
    let clip = vp * world_pos.extend(1.0);
    if clip.w <= 0.001 {
        return None;
    }
    let ndc = clip.truncate() / clip.w;
    if ndc.x < -1.1 || ndc.x > 1.1 || ndc.y < -1.1 || ndc.y > 1.1 || ndc.z > 1.0 {
        return None;
    }
    let sx = rect.left() + (ndc.x * 0.5 + 0.5) * rect.width();
    let sy = rect.top() + (0.5 - ndc.y * 0.5) * rect.height();
    Some(egui::pos2(sx, sy))
}

fn append_orbit_curve(lines: &mut Vec<LineVertex>, pts: &[OrbitPoint], scale_m: f64, color: [f32; 4]) {
    if pts.len() < 2 {
        return;
    }
    for w in pts.windows(2) {
        let a = (w[0].pos_m / scale_m).as_vec3();
        let b = (w[1].pos_m / scale_m).as_vec3();
        push_line(lines, a, b, color);
    }
}

fn append_debris_body(
    solid: &mut Vec<MeshVertex>,
    debris: &DebrisBody,
    catalog: &GameCatalog,
    origin_world: glam::DVec3,
    world_to_local: glam::DMat3,
) {
    let rel_w = debris.pos - origin_world;
    if rel_w.length() > 150_000.0 {
        return;
    }
    let rel_l = (world_to_local * rel_w).as_vec3();
    let rot_l = (glam::DQuat::from_mat3(&world_to_local) * debris.rot).as_quat();
    let mean_y = if debris.parts.is_empty() {
        0.0
    } else {
        debris.parts.iter().map(|p| p.vessel_pos.y as f32).sum::<f32>() / (debris.parts.len() as f32)
    };
    let mat = Mat4::from_translation(rel_l) * Mat4::from_quat(rot_l) * Mat4::from_translation(Vec3::new(0.0, -mean_y, 0.0));
    let rev = catalog.revision;
    for p in &debris.parts {
        if let Some(def) = catalog.part(&p.part_id) {
            append_runtime_part_meshes(
                solid,
                None,
                None,
                p,
                def,
                rev,
                mat,
                MeshTint::None,
                0.0,
                Vec3::ZERO,
                0.0,
            );
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn append_runtime_part_meshes(
    solid: &mut Vec<MeshVertex>,
    mut additive: Option<&mut Vec<MeshVertex>>,
    mut lines: Option<&mut Vec<LineVertex>>,
    part: &RuntimePart,
    def: &PartDef,
    catalog_rev: u64,
    vessel_mat: Mat4,
    tint: MeshTint,
    pressure_ratio: f32,
    v_air_local: Vec3,
    anim_time_s: f32,
) {
    let sym = part.symmetry_count.max(1) as usize;
    let base_pos = part.vessel_pos.as_vec3();
    let radial_r = (base_pos.x * base_pos.x + base_pos.z * base_pos.z).sqrt();
    let base_angle = base_pos.z.atan2(base_pos.x);

    let cached = get_or_build_part_mesh(def, catalog_rev);

    for k in 0..sym {
        let angle = if sym > 1 {
            base_angle + TAU * (k as f32) / (sym as f32)
        } else {
            0.0
        };
        let pos = if sym > 1 && radial_r > 1e-3 {
            Vec3::new(radial_r * angle.cos(), base_pos.y, radial_r * angle.sin())
        } else {
            base_pos
        };
        let part_mat = vessel_mat
            * Mat4::from_translation(pos)
            * Mat4::from_rotation_y(-angle);

        stamp_cached_mesh(solid, &cached, part_mat, tint);

        // 3D Deployed Parachute Canopy + 8 taut shroud lines trailing opposite airflow (-v_air)
        if part.parachute_deployed && part.parachute_deploy_frac > 0.01 {
            if let Some(ref mut line_verts) = lines {
                let anchor_local = part_mat.transform_point3(Vec3::new(
                    0.0,
                    (def.dimensions.height as f32) * 0.48,
                    0.0,
                ));
                append_parachute_canopy(
                    solid,
                    line_verts,
                    anchor_local,
                    v_air_local,
                    (part.parachute_deploy_frac as f32).clamp(0.05, 1.0),
                    anim_time_s + k as f32 * 0.7,
                );
            }
        }

        // Layered aerospace Mach-diamond exhaust plume (atmosphere -> under-expanded vacuum bell)
        if let Some(ref mut add_verts) = additive {
            if part.engine_active && part.current_throttle > 0.01 {
                if let Some((plume_col, core_col)) = extract_plume_colors(def) {
                    append_exhaust_plume(
                        add_verts,
                        part_mat,
                        def,
                        part.current_throttle as f32,
                        pressure_ratio,
                        plume_col,
                        core_col,
                        anim_time_s,
                        k,
                    );
                }
            }
        }
    }
}

/// Layered aerospace rocket exhaust plume with:
/// - Outer shear envelope expanding dynamically from tight sea-level jet -> wide vacuum bell (`1.0 - p_ratio`)
/// - High-intensity white-yellow inner combustion core (for HDR Bloom glow)
/// - 4-5 pulsing Mach shock diamonds in atmospheric flight (`p_ratio > 0.08`)
#[allow(clippy::too_many_arguments)]
fn append_exhaust_plume(
    add_verts: &mut Vec<MeshVertex>,
    part_mat: Mat4,
    def: &PartDef,
    throttle: f32,
    pressure_ratio: f32,
    plume_col: [f32; 3],
    core_col: [f32; 3],
    anim_time_s: f32,
    sym_idx: usize,
) {
    let thr = throttle.clamp(0.0, 1.0);
    let p_clamped = pressure_ratio.clamp(0.0, 1.0);
    let vac_t = 1.0 - p_clamped; // 0.0 at sea level -> 1.0 in vacuum
    let phase = sym_idx as f32 * 1.73;

    let flicker_fast = 0.93 + 0.07 * (anim_time_s * 46.0 + phase).sin();
    let flicker_slow = 0.96 + 0.04 * (anim_time_s * 19.0 + phase * 1.4).cos();
    let r_nozzle = (def.dimensions.radius_bottom as f32).max(0.28);
    let y_nozzle = -(def.dimensions.height as f32) * 0.5;

    // Total plume length scales with nozzle size, throttle, and altitude expansion
    let plume_len = (3.0 + r_nozzle * 6.4)
        * (0.35 + 0.65 * thr)
        * flicker_fast
        * (1.0 + 0.55 * vac_t);

    // Vacuum tint subtly enriches high-altitude under-expanded bell toward violet-amber glow
    // while keeping propellant identity (Methalox blue-violet, Kerolox gold-orange, Ion cyan).
    let vac_tint = [
        (plume_col[0] * 0.80 + 0.24 * vac_t).min(1.35),
        (plume_col[1] * (1.0 - 0.22 * vac_t) + 0.08 * vac_t).min(1.20),
        (plume_col[2] * 0.85 + 0.28 * vac_t).min(1.35),
    ];

    // 1. Outer shear envelope (two stacked frustums for an authentic curved bell expansion in vacuum!)
    let mid_len = plume_len * 0.42;
    let tail_len = plume_len * 0.58;
    let r_throat = r_nozzle * 0.82;
    let r_mid = r_nozzle * (0.76 + 1.55 * vac_t * vac_t + 0.42 * vac_t);
    let r_tail = r_nozzle * (0.38 + 2.85 * vac_t * vac_t + 0.58 * vac_t);

    let outer_top_col = [
        vac_tint[0] * thr * 0.82,
        vac_tint[1] * thr * 0.82,
        vac_tint[2] * thr * 0.82,
        1.0,
    ];
    let outer_mid_col = [
        vac_tint[0] * thr * (0.48 + 0.12 * vac_t),
        vac_tint[1] * thr * (0.44 + 0.08 * vac_t),
        vac_tint[2] * thr * (0.52 + 0.14 * vac_t),
        1.0,
    ];
    let outer_tip_col = [
        vac_tint[0] * thr * 0.06,
        vac_tint[1] * thr * 0.05,
        vac_tint[2] * thr * 0.09,
        1.0,
    ];

    let mid_mat = part_mat * Mat4::from_translation(Vec3::new(0.0, y_nozzle - mid_len * 0.5, 0.0));
    push_open_frustum(
        add_verts,
        mid_mat,
        r_throat,
        r_mid,
        mid_len,
        12,
        outer_top_col,
        outer_mid_col,
    );
    let tail_mat =
        part_mat * Mat4::from_translation(Vec3::new(0.0, y_nozzle - mid_len - tail_len * 0.5, 0.0));
    push_open_frustum(
        add_verts,
        tail_mat,
        r_mid,
        r_tail,
        tail_len,
        12,
        outer_mid_col,
        outer_tip_col,
    );

    // 2. High-intensity white-yellow / propellant-tinted inner combustion core (HDR Bloom anchor!)
    let core_len = plume_len * (0.52 - 0.14 * vac_t) * flicker_slow;
    let core_r_top = r_nozzle * (0.52 + 0.18 * vac_t);
    let core_r_bot = r_nozzle * (0.14 + 0.35 * vac_t);
    let core_gain = (1.35 + 0.45 * thr) * thr;
    let core_top_col = [
        ((core_col[0] * 0.65 + 0.45) * core_gain).min(2.2),
        ((core_col[1] * 0.65 + 0.42) * core_gain).min(2.2),
        ((core_col[2] * 0.65 + 0.36) * core_gain).min(2.2),
        1.0,
    ];
    let core_bot_col = [
        plume_col[0] * thr * 0.48,
        plume_col[1] * thr * 0.48,
        plume_col[2] * thr * 0.52,
        1.0,
    ];
    let core_mat = part_mat * Mat4::from_translation(Vec3::new(0.0, y_nozzle - core_len * 0.5, 0.0));
    push_open_frustum(
        add_verts,
        core_mat,
        core_r_top,
        core_r_bot,
        core_len,
        10,
        core_top_col,
        core_bot_col,
    );

    // 3. Pulsing Mach Shock Diamonds in atmospheric flight (p_ratio > 0.08)
    if p_clamped > 0.08 {
        let diamond_vis = ((p_clamped - 0.08) / 0.35).clamp(0.0, 1.0) * thr;
        let num_diamonds: usize = 5;
        let first_offset = r_nozzle * 0.85;
        let spacing = (plume_len * 0.145).max(r_nozzle * 0.72);

        for i in 0..num_diamonds {
            let fi = i as f32;
            let decay = (1.0 - fi * 0.16).max(0.24);
            let shimmer = 0.84 + 0.16 * (anim_time_s * 54.0 - fi * 1.45 + phase).sin();
            let y_center = y_nozzle
                - first_offset
                - fi * spacing * (0.94 + 0.08 * (anim_time_s * 31.0 + fi).cos());
            let d_half_h = spacing * 0.42 * decay;
            let d_rad = r_nozzle * (0.40 - fi * 0.045).max(0.14) * (0.92 + 0.10 * shimmer);

            let intensity = diamond_vis * decay * shimmer;
            let peak_col = [
                ((core_col[0] * 0.55 + 0.55) * intensity * 1.55).min(2.1),
                ((core_col[1] * 0.55 + 0.50) * intensity * 1.55).min(2.1),
                ((core_col[2] * 0.55 + 0.48) * intensity * 1.55).min(2.1),
                1.0,
            ];
            let edge_col = [
                plume_col[0] * intensity * 0.25,
                plume_col[1] * intensity * 0.25,
                plume_col[2] * intensity * 0.30,
                1.0,
            ];

            // Upper half-cone of shock diamond (pinch -> bright Mach disk)
            let upper_mat =
                part_mat * Mat4::from_translation(Vec3::new(0.0, y_center + d_half_h * 0.5, 0.0));
            push_open_frustum(
                add_verts,
                upper_mat,
                d_rad * 0.16,
                d_rad,
                d_half_h,
                8,
                edge_col,
                peak_col,
            );
            // Lower half-cone of shock diamond (bright Mach disk -> pinch)
            let lower_mat =
                part_mat * Mat4::from_translation(Vec3::new(0.0, y_center - d_half_h * 0.5, 0.0));
            push_open_frustum(
                add_verts,
                lower_mat,
                d_rad,
                d_rad * 0.14,
                d_half_h,
                8,
                peak_col,
                edge_col,
            );
        }
    }
}

fn extract_plume_colors(def: &PartDef) -> Option<([f32; 3], [f32; 3])> {
    for m in &def.modules {
        if let PartModule::Engine {
            plume_color_rgb,
            plume_core_rgb,
            ..
        } = m
        {
            return Some((*plume_color_rgb, *plume_core_rgb));
        }
    }
    None
}

// ============================================================================
// Upgraded KSP-style VAB Hangar Interior
// ============================================================================

fn append_vab_interior(
    solid: &mut Vec<MeshVertex>,
    lines: &mut Vec<LineVertex>,
    floor_y: f32,
    bay_height: f32,
) {
    let bay_half = 26.0_f32;
    let concrete_main = [0.46, 0.48, 0.51, 0.0];
    let concrete_pad = [0.54, 0.56, 0.59, 0.0];
    let safety_yellow = [0.88, 0.68, 0.14, 0.0];
    let walkway_gray = [0.36, 0.39, 0.43, 0.0];
    let steel_col = [0.32, 0.36, 0.42, 0.0];
    let catwalk_steel = [0.42, 0.46, 0.52, 0.0];
    let wall_panel = [0.30, 0.34, 0.40, 0.0];
    let door_yellow = [0.76, 0.56, 0.14, 0.0];
    let skylight_glow = [0.84, 0.90, 0.96, 0.72];

    // 1. Concrete VAB assembly bay floor slab
    push_box(
        solid,
        Mat4::from_translation(Vec3::new(0.0, floor_y - 0.35, 0.0)),
        Vec3::new(bay_half * 2.0, 0.70, bay_half * 2.0),
        concrete_main,
    );

    // Central raised assembly turntable pad + yellow safety perimeter ring (iconic KSP VAB!)
    push_frustum(
        solid,
        Mat4::from_translation(Vec3::new(0.0, floor_y + 0.02, 0.0)),
        6.4,
        6.7,
        0.06,
        32,
        concrete_pad,
        walkway_gray,
    );
    push_flat_ring_xz(solid, floor_y + 0.055, 6.05, 6.45, 32, safety_yellow);
    push_flat_ring_xz(solid, floor_y + 0.058, 3.05, 3.30, 28, safety_yellow);

    // Yellow crawlerway / crew walkway lanes running across the floor toward the blast doors
    for &lane_x in &[-2.1_f32, 2.1] {
        push_box(
            solid,
            Mat4::from_translation(Vec3::new(lane_x, floor_y + 0.025, 14.5)),
            Vec3::new(0.85, 0.04, 16.0),
            safety_yellow,
        );
        push_box(
            solid,
            Mat4::from_translation(Vec3::new(lane_x, floor_y + 0.025, -14.5)),
            Vec3::new(0.85, 0.04, 16.0),
            safety_yellow,
        );
    }
    // Cross maintenance walkways (+X / -X)
    for &sx in &[-1.0_f32, 1.0] {
        push_box(
            solid,
            Mat4::from_translation(Vec3::new(sx * 15.0, floor_y + 0.025, 0.0)),
            Vec3::new(17.0, 0.04, 2.2),
            walkway_gray,
        );
    }

    // Crisp concrete expansion joint grid lines on floor (subtle architectural scale)
    let grid_half = 24;
    for i in (-grid_half..=grid_half).step_by(3) {
        let f = i as f32;
        let col = if i == 0 {
            [0.72, 0.76, 0.82, 0.65]
        } else {
            [0.34, 0.37, 0.42, 0.45]
        };
        push_line(lines, Vec3::new(f, floor_y + 0.062, -grid_half as f32), Vec3::new(f, floor_y + 0.062, grid_half as f32), col);
        push_line(lines, Vec3::new(-grid_half as f32, floor_y + 0.062, f), Vec3::new(grid_half as f32, floor_y + 0.062, f), col);
    }

    // Cardinal orientation markers around the assembly circle
    push_circle_xz(lines, Vec3::new(0.0, floor_y + 0.068, 0.0), 3.32, 48, [0.95, 0.76, 0.22, 0.90]);
    push_circle_xz(lines, Vec3::new(0.0, floor_y + 0.068, 0.0), 6.50, 56, [0.85, 0.88, 0.92, 0.65]);

    // 2. Perimeter architectural VAB structural steel columns & gantry catwalk galleries
    let col_dist = 23.0_f32;
    let col_positions: &[(f32, f32)] = &[
        (-col_dist, -col_dist),
        (0.0, -col_dist),
        (col_dist, -col_dist),
        (-col_dist, -8.0),
        (col_dist, -8.0),
        (-col_dist, 8.0),
        (col_dist, 8.0),
        (-col_dist, col_dist),
        (0.0, col_dist),
        (col_dist, col_dist),
    ];
    let col_mid_y = floor_y + bay_height * 0.5;
    for &(cx, cz) in col_positions {
        // Main heavy I-beam vertical column
        push_box(
            solid,
            Mat4::from_translation(Vec3::new(cx, col_mid_y, cz)),
            Vec3::new(1.15, bay_height, 1.15),
            steel_col,
        );
        // Yellow industrial column base bumper
        push_box(
            solid,
            Mat4::from_translation(Vec3::new(cx, floor_y + 1.1, cz)),
            Vec3::new(1.38, 2.2, 1.38),
            safety_yellow,
        );
    }

    // Multi-level steel catwalk balconies + safety guardrails on left (-X), right (+X), and back (-Z) walls
    let deck_levels = [6.5_f32, 15.0, 23.5];
    for &dy in &deck_levels {
        if dy > bay_height - 3.0 {
            continue;
        }
        let y = floor_y + dy;
        // Left & right catwalk decks
        for &sx in &[-1.0_f32, 1.0] {
            push_box(
                solid,
                Mat4::from_translation(Vec3::new(sx * (col_dist - 1.6), y, 0.0)),
                Vec3::new(3.2, 0.38, col_dist * 2.0),
                catwalk_steel,
            );
            // Yellow guardrail beam along inner catwalk edge
            push_box(
                solid,
                Mat4::from_translation(Vec3::new(sx * (col_dist - 3.1), y + 0.95, 0.0)),
                Vec3::new(0.14, 0.16, col_dist * 2.0),
                safety_yellow,
            );
        }
        // Back catwalk gallery (-Z)
        push_box(
            solid,
            Mat4::from_translation(Vec3::new(0.0, y, -(col_dist - 1.6))),
            Vec3::new(col_dist * 2.0, 0.38, 3.2),
            catwalk_steel,
        );
        // High-bay industrial floodlight strips mounted beneath the catwalks (bright crisp highlights!)
        for &sx in &[-1.0_f32, 1.0] {
            for &lz in &[-12.0_f32, 0.0, 12.0] {
                push_box(
                    solid,
                    Mat4::from_translation(Vec3::new(sx * (col_dist - 2.6), y - 0.35, lz)),
                    Vec3::new(0.45, 0.22, 2.6),
                    [0.95, 0.97, 1.0, 0.92],
                );
            }
        }
    }

    // 3. Back industrial VAB wall (-Z): giant iconic yellow hangar blast doors + upper daylight skylight windows!
    let back_z = -col_dist - 1.0;
    let lower_wall_h = (bay_height * 0.52).min(18.0);
    // Lower concrete/steel wall flanking the giant yellow blast doors
    for &sx in &[-1.0_f32, 1.0] {
        push_box(
            solid,
            Mat4::from_translation(Vec3::new(sx * 16.5, floor_y + lower_wall_h * 0.5, back_z)),
            Vec3::new(15.0, lower_wall_h, 0.8),
            wall_panel,
        );
    }
    // Iconic twin KSP yellow vertical-assembly bay doors
    for &sx in &[-1.0_f32, 1.0] {
        push_box(
            solid,
            Mat4::from_translation(Vec3::new(sx * 4.4, floor_y + lower_wall_h * 0.46, back_z + 0.25)),
            Vec3::new(8.2, lower_wall_h * 0.92, 0.55),
            door_yellow,
        );
    }
    // Bright backlit industrial window clerestory band across upper back wall
    let win_y = floor_y + lower_wall_h + (bay_height - lower_wall_h) * 0.48;
    let win_h = (bay_height - lower_wall_h - 1.5).max(6.0);
    push_box(
        solid,
        Mat4::from_translation(Vec3::new(0.0, win_y, back_z)),
        Vec3::new(col_dist * 2.0, win_h, 0.45),
        skylight_glow,
    );
    // Steel cross-mullions framing the bright clerestory skylight
    for &mx in &[-16.0_f32, -8.0, 0.0, 8.0, 16.0] {
        push_box(
            solid,
            Mat4::from_translation(Vec3::new(mx, win_y, back_z + 0.32)),
            Vec3::new(0.42, win_h, 0.35),
            steel_col,
        );
    }
    push_box(
        solid,
        Mat4::from_translation(Vec3::new(0.0, win_y, back_z + 0.32)),
        Vec3::new(col_dist * 2.0, 0.42, 0.35),
        steel_col,
    );

    // Overhead yellow bridge crane truss spanning the ceiling bay
    let roof_y = floor_y + bay_height - 1.2;
    for &rz in &[-14.0_f32, 0.0, 14.0] {
        push_box(
            solid,
            Mat4::from_translation(Vec3::new(0.0, roof_y, rz)),
            Vec3::new(col_dist * 2.0, 0.85, 0.75),
            if rz == 0.0 { safety_yellow } else { steel_col },
        );
    }
}

// ============================================================================
// Upgraded Space Center Launchpad Complex
// ============================================================================

fn append_launchpad(verts: &mut Vec<MeshVertex>, pad_pos: Vec3, pad_up: Vec3, anim_time_s: f32) {
    let up = pad_up.normalize_or(Vec3::Y);
    let rot = glam::Quat::from_rotation_arc(Vec3::Y, up);
    let base_mat = Mat4::from_translation(pad_pos) * Mat4::from_quat(rot);

    // 1. Concrete octagonal pad deck with sloped embankment apron
    let apron = base_mat * Mat4::from_translation(Vec3::new(0.0, -1.35, 0.0));
    push_frustum(
        verts,
        apron,
        16.5,
        20.5,
        2.7,
        8,
        [0.48, 0.50, 0.52, 0.0],
        [0.34, 0.36, 0.39, 0.0],
    );

    // Pad hazard border curb around launch mount
    let curb_mat = base_mat * Mat4::from_translation(Vec3::new(0.0, 0.04, 0.0));
    push_frustum(
        verts,
        curb_mat,
        8.6,
        8.9,
        0.16,
        8,
        [0.82, 0.64, 0.16, 0.0],
        [0.30, 0.32, 0.35, 0.0],
    );

    // 2. Flame trench walls & dual-slope concrete exhaust blast deflector under launch mount
    let trench_col = [0.23, 0.25, 0.28, 0.0];
    let deflector_col = [0.38, 0.35, 0.32, 0.0];
    for side in [-1.0_f32, 1.0] {
        let wall_mat = base_mat * Mat4::from_translation(Vec3::new(0.0, -0.52, side * 3.5));
        push_box(verts, wall_mat, Vec3::new(14.5, 1.35, 1.15), trench_col);
    }
    let left_ramp = base_mat
        * Mat4::from_translation(Vec3::new(-2.4, -0.82, 0.0))
        * Mat4::from_rotation_z(0.32);
    push_box(verts, left_ramp, Vec3::new(5.5, 0.45, 5.4), deflector_col);
    let right_ramp = base_mat
        * Mat4::from_translation(Vec3::new(2.4, -0.82, 0.0))
        * Mat4::from_rotation_z(-0.32);
    push_box(verts, right_ramp, Vec3::new(5.5, 0.45, 5.4), deflector_col);

    // 3. Steel launch table + 4 detailed launch clamp towers holding down the booster!
    let table = base_mat * Mat4::from_translation(Vec3::new(0.0, -0.16, 0.0));
    push_frustum(
        verts,
        table,
        5.0,
        5.6,
        0.55,
        8,
        [0.28, 0.30, 0.35, 0.0],
        [0.20, 0.22, 0.26, 0.0],
    );
    for k in 0..4 {
        let a = (k as f32) * FRAC_PI_2 + FRAC_PI_4;
        let cx = a.cos() * 4.3;
        let cz = a.sin() * 4.3;
        let tower_base = base_mat
            * Mat4::from_translation(Vec3::new(cx, 0.0, cz))
            * Mat4::from_rotation_y(-a);
        // Vertical lattice-style clamp pylon tower
        push_box(
            verts,
            tower_base * Mat4::from_translation(Vec3::new(0.0, 2.6, 0.0)),
            Vec3::new(0.65, 5.2, 0.65),
            [0.34, 0.37, 0.42, 0.0],
        );
        // Red hydraulic clamp head + horizontal jaw arm reaching inward toward rocket base
        push_box(
            verts,
            tower_base * Mat4::from_translation(Vec3::new(0.0, 5.3, 0.0)),
            Vec3::new(0.88, 0.72, 0.88),
            [0.78, 0.22, 0.16, 0.0],
        );
        push_box(
            verts,
            tower_base * Mat4::from_translation(Vec3::new(-1.1, 4.95, 0.0)),
            Vec3::new(1.8, 0.34, 0.38),
            [0.84, 0.66, 0.18, 0.0],
        );
    }

    // 4. Red-and-white segmented umbilical service tower + swing arms
    let tower_levels = 5;
    let level_h = 4.6_f32;
    for lvl in 0..tower_levels {
        let y = 2.3 + (lvl as f32) * level_h;
        let col = if lvl % 2 == 0 {
            [0.78, 0.24, 0.18, 0.0]
        } else {
            [0.86, 0.87, 0.90, 0.0]
        };
        let t_mat = base_mat * Mat4::from_translation(Vec3::new(-8.2, y, 0.0));
        push_frustum(verts, t_mat, 1.55, 1.65, level_h, 4, col, col);
    }
    for &(arm_y, arm_len, arm_r) in &[(10.5_f32, 6.2_f32, 0.28_f32), (16.8, 5.8, 0.32)] {
        let arm = base_mat
            * Mat4::from_translation(Vec3::new(-8.2 + arm_len * 0.5 + 1.1, arm_y, 0.0))
            * Mat4::from_rotation_z(FRAC_PI_2);
        push_frustum(
            verts,
            arm,
            arm_r,
            arm_r,
            arm_len,
            6,
            [0.82, 0.84, 0.88, 0.0],
            [0.70, 0.72, 0.76, 0.0],
        );
    }

    // Lightning arrestor mast + blinking aviation warning beacons
    let mast = base_mat * Mat4::from_translation(Vec3::new(-8.2, 25.0, 0.0));
    push_frustum(
        verts,
        mast,
        0.08,
        0.22,
        4.2,
        6,
        [0.76, 0.78, 0.82, 0.0],
        [0.64, 0.66, 0.70, 0.0],
    );
    let blink = if (anim_time_s * 2.2).sin() > 0.0 {
        1.0_f32
    } else {
        0.22_f32
    };
    let red_beacon = [1.0 * blink, 0.16 * blink, 0.10 * blink, 1.0];
    let amber_beacon = [1.0 * (1.22 - blink * 0.5), 0.68, 0.14, 1.0];

    let tower_top_pos = base_mat.transform_point3(Vec3::new(-8.2, 27.2, 0.0));
    push_uv_sphere(verts, tower_top_pos, 0.42, 8, 6, red_beacon);

    for k in 0..4 {
        let a = (k as f32) * FRAC_PI_2 + 0.35;
        let px = a.cos() * 15.2;
        let pz = a.sin() * 15.2;
        let pylon = base_mat * Mat4::from_translation(Vec3::new(px, 3.6, pz));
        push_frustum(
            verts,
            pylon,
            0.14,
            0.24,
            7.2,
            6,
            [0.62, 0.64, 0.68, 0.0],
            [0.45, 0.47, 0.52, 0.0],
        );
        let lamp_pos = base_mat.transform_point3(Vec3::new(px, 7.35, pz));
        push_uv_sphere(verts, lamp_pos, 0.32, 8, 6, amber_beacon);
    }

    // 5. Space Center Grounds: Crawlerway gravel track leading back (-Z) to the VAB Building silhouette!
    let crawler_len = 135.0_f32;
    let crawler_start = -18.5_f32;
    let crawler_center_z = crawler_start - crawler_len * 0.5;
    // Wide gravel crawlerway roadbed
    push_box(
        verts,
        base_mat * Mat4::from_translation(Vec3::new(0.0, -2.55, crawler_center_z)),
        Vec3::new(15.0, 0.45, crawler_len),
        [0.44, 0.43, 0.40, 0.0],
    );
    // Twin dark concrete crawler-transporter treadways
    for &tx in &[-4.4_f32, 4.4] {
        push_box(
            verts,
            base_mat * Mat4::from_translation(Vec3::new(tx, -2.28, crawler_center_z)),
            Vec3::new(3.2, 0.14, crawler_len),
            [0.28, 0.30, 0.32, 0.0],
        );
    }

    // Distant iconic KSP Space Center Vehicle Assembly Building (VAB) silhouette at end of crawlerway!
    let vab_z = crawler_start - crawler_len - 22.0;
    // Main colossal high-bay block
    push_box(
        verts,
        base_mat * Mat4::from_translation(Vec3::new(0.0, 20.0, vab_z)),
        Vec3::new(42.0, 45.0, 38.0),
        [0.74, 0.76, 0.79, 0.0],
    );
    // Dark vertical high-bay blast door strip facing the launchpad
    push_box(
        verts,
        base_mat * Mat4::from_translation(Vec3::new(0.0, 14.5, vab_z + 19.2)),
        Vec3::new(12.5, 32.0, 0.8),
        [0.22, 0.25, 0.30, 0.0],
    );
    // Iconic horizontal blue/orange Space Center roofline trim band
    push_box(
        verts,
        base_mat * Mat4::from_translation(Vec3::new(0.0, 38.5, vab_z)),
        Vec3::new(42.6, 3.6, 38.6),
        [0.22, 0.36, 0.58, 0.0],
    );
    // Low-bay wing & water-tower sphere beside VAB
    push_box(
        verts,
        base_mat * Mat4::from_translation(Vec3::new(29.0, 8.5, vab_z + 4.0)),
        Vec3::new(18.0, 22.0, 26.0),
        [0.64, 0.67, 0.72, 0.0],
    );
    let wt_pos = base_mat.transform_point3(Vec3::new(-32.0, 14.5, vab_z + 24.0));
    push_frustum(
        verts,
        base_mat * Mat4::from_translation(Vec3::new(-32.0, 6.0, vab_z + 24.0)),
        0.9,
        1.4,
        17.0,
        8,
        [0.68, 0.70, 0.74, 0.0],
        [0.52, 0.54, 0.58, 0.0],
    );
    push_uv_sphere(verts, wt_pos, 4.2, 10, 7, [0.84, 0.86, 0.90, 0.0]);
}

// ============================================================================
// High-Craft Visual Flight FX:
// 1. Launchpad Flame-Trench Exhaust Smoke & Steam Billows
// 2. 3D Volumetric-Feel Ascent Cloud Deck (5.5-8.5 km, surface-anchored)
// 3. 3D Deployed Parachute Canopy + 8 Taut Shroud Lines
// 4. Dual-Layer Reentry Plasma Bow Shock & Ionization Wake
// ============================================================================

/// Deterministic low-discrepancy pseudo-random helper in `[0.0, 1.0)`.
#[inline]
fn hash_f32(n: u32) -> f32 {
    let mut x = n.wrapping_mul(0x9E37_79B9);
    x ^= x >> 16;
    x = x.wrapping_mul(0x85EB_CA6B);
    x ^= x >> 13;
    x = x.wrapping_mul(0xC2B2_AE35);
    x ^= x >> 16;
    (x as f32) / (u32::MAX as f32)
}

/// Push a lightweight 8-triangle octahedron puff (great for volumetric smoke/steam/cloud billows
/// without blowing the Flight triangle budget!). Supports non-uniform ellipsoid scale & vertical
/// top/bottom color shading.
fn push_shaded_octa_puff(
    verts: &mut Vec<MeshVertex>,
    mat: Mat4,
    radii: Vec3,
    top_col: [f32; 4],
    mid_col: [f32; 4],
    bot_col: [f32; 4],
) {
    let normal_mat = glam::Mat3::from_mat4(mat);
    let top = mat.transform_point3(Vec3::new(0.0, radii.y, 0.0));
    let bot = mat.transform_point3(Vec3::new(0.0, -radii.y, 0.0));
    let ring = [
        mat.transform_point3(Vec3::new(radii.x, 0.0, 0.0)),
        mat.transform_point3(Vec3::new(0.0, 0.0, radii.z)),
        mat.transform_point3(Vec3::new(-radii.x, 0.0, 0.0)),
        mat.transform_point3(Vec3::new(0.0, 0.0, -radii.z)),
    ];
    let n_top = (normal_mat * Vec3::Y).normalize_or(Vec3::Y);
    let n_bot = (normal_mat * Vec3::NEG_Y).normalize_or(Vec3::NEG_Y);
    let n_ring = [
        (normal_mat * Vec3::X).normalize_or(Vec3::X),
        (normal_mat * Vec3::Z).normalize_or(Vec3::Z),
        (normal_mat * Vec3::NEG_X).normalize_or(Vec3::NEG_X),
        (normal_mat * Vec3::NEG_Z).normalize_or(Vec3::NEG_Z),
    ];

    for i in 0..4 {
        let j = (i + 1) & 3;
        // Upper pyramid face
        verts.push(MeshVertex { pos: top.to_array(), normal: n_top.to_array(), color: top_col });
        verts.push(MeshVertex { pos: ring[j].to_array(), normal: n_ring[j].to_array(), color: mid_col });
        verts.push(MeshVertex { pos: ring[i].to_array(), normal: n_ring[i].to_array(), color: mid_col });
        // Lower pyramid face
        verts.push(MeshVertex { pos: bot.to_array(), normal: n_bot.to_array(), color: bot_col });
        verts.push(MeshVertex { pos: ring[i].to_array(), normal: n_ring[i].to_array(), color: mid_col });
        verts.push(MeshVertex { pos: ring[j].to_array(), normal: n_ring[j].to_array(), color: mid_col });
    }
}

/// Push an open-ended frustum (side wall only, no end caps) for clean additive plumes, shock diamonds,
/// and plasma bow shock shells without interior cap artifacts.
#[allow(clippy::too_many_arguments)]
fn push_open_frustum(
    verts: &mut Vec<MeshVertex>,
    mat: Mat4,
    r_top: f32,
    r_bot: f32,
    height: f32,
    segs: usize,
    top_col: [f32; 4],
    bot_col: [f32; 4],
) {
    let hh = height * 0.5;
    let normal_mat = glam::Mat3::from_mat4(mat);
    let slope_y = (r_bot - r_top) / height.max(0.01);

    for i in 0..segs {
        let a0 = TAU * (i as f32) / (segs as f32);
        let a1 = TAU * ((i + 1) as f32) / (segs as f32);
        let (c0, s0) = (a0.cos(), a0.sin());
        let (c1, s1) = (a1.cos(), a1.sin());

        let t0 = mat.transform_point3(Vec3::new(r_top * c0, hh, r_top * s0));
        let t1 = mat.transform_point3(Vec3::new(r_top * c1, hh, r_top * s1));
        let b0 = mat.transform_point3(Vec3::new(r_bot * c0, -hh, r_bot * s0));
        let b1 = mat.transform_point3(Vec3::new(r_bot * c1, -hh, r_bot * s1));

        let n0 = (normal_mat * Vec3::new(c0, slope_y, s0)).normalize_or(Vec3::X);
        let n1 = (normal_mat * Vec3::new(c1, slope_y, s1)).normalize_or(Vec3::X);

        verts.push(MeshVertex { pos: t0.to_array(), normal: n0.to_array(), color: top_col });
        verts.push(MeshVertex { pos: b0.to_array(), normal: n0.to_array(), color: bot_col });
        verts.push(MeshVertex { pos: b1.to_array(), normal: n1.to_array(), color: bot_col });

        verts.push(MeshVertex { pos: t0.to_array(), normal: n0.to_array(), color: top_col });
        verts.push(MeshVertex { pos: b1.to_array(), normal: n1.to_array(), color: bot_col });
        verts.push(MeshVertex { pos: t1.to_array(), normal: n1.to_array(), color: top_col });
    }
}

/// Launchpad Volumetric Exhaust Smoke & Steam Plumes billowing out of both flame trench exits
/// (`±X` primary dual-deflector exits + secondary radial pad spill along `±Z`).
/// 40 animated low-poly octahedron puffs (~320 tris total) + warm fiery steam core glow under nozzles.
fn append_launchpad_smoke(
    solid: &mut Vec<MeshVertex>,
    additive: &mut Vec<MeshVertex>,
    pad_pos: Vec3,
    pad_up: Vec3,
    thrust_norm: f32,
    proximity: f32,
    anim_time_s: f32,
) {
    let up = pad_up.normalize_or(Vec3::Y);
    let rot = glam::Quat::from_rotation_arc(Vec3::Y, up);
    let base_mat = Mat4::from_translation(pad_pos) * Mat4::from_quat(rot);
    let scale_env = (0.55 + 0.55 * thrust_norm) * (0.35 + 0.65 * proximity);

    // Warm glowing exhaust impingement cloud right inside the flame trench beneath the nozzles
    let core_pulse = 0.90 + 0.10 * (anim_time_s * 28.0).sin();
    let core_r = (3.4 + 1.8 * thrust_norm) * (0.45 + 0.55 * proximity) * core_pulse;
    let core_mat = base_mat * Mat4::from_translation(Vec3::new(0.0, 0.35, 0.0));
    push_shaded_octa_puff(
        additive,
        core_mat,
        Vec3::new(core_r * 1.45, core_r * 0.72, core_r * 1.15),
        [1.15 * proximity, 0.78 * proximity, 0.36 * proximity, 1.0],
        [1.05 * proximity, 0.64 * proximity, 0.26 * proximity, 1.0],
        [0.85 * proximity, 0.38 * proximity, 0.12 * proximity, 1.0],
    );

    // 40 deterministic animated billowing smoke/steam puffs:
    // - 32 primary trench plumes erupting forcefully outward along +X and -X flame trench exits
    // - 8 secondary pad apron steam curls spilling along ±Z around the launch table
    const TOTAL_PUFFS: usize = 40;
    for i in 0..TOTAL_PUFFS {
        let seed = (i as u32) * 37 + 11;
        let r0 = hash_f32(seed);
        let r1 = hash_f32(seed + 1);
        let r2 = hash_f32(seed + 2);
        let r3 = hash_f32(seed + 3);

        // Staggered lifecycle age `u` in [0, 1) advancing smoothly with anim_time_s
        let speed = 0.36 + 0.22 * r0;
        let u = (anim_time_s * speed + (i as f32) / (TOTAL_PUFFS as f32) + r1 * 0.17).fract();

        let (px, py, pz) = if i < 32 {
            // Primary flame trench jet: side = -1.0 (-X) or +1.0 (+X)
            let side = if i % 2 == 0 { 1.0_f32 } else { -1.0_f32 };
            let dist = (2.6 + u.powf(0.82) * (34.0 + 14.0 * r2)) * scale_env;
            // Billows hug the concrete trench early, then curl & rise gently as steam expands!
            let rise = -0.35 + (u * u * (11.5 + 7.0 * r1) + u * 2.4) * scale_env;
            let lateral = (r3 - 0.5) * (3.6 + u * 16.0) * scale_env
                + (anim_time_s * 1.9 + i as f32).sin() * (0.4 + u * 1.4);
            (side * dist, rise, lateral)
        } else {
            // Secondary cross-pad steam spill curling along ±Z away from the blast deflector
            let side_z = if i % 2 == 0 { 1.0_f32 } else { -1.0_f32 };
            let dist_z = (3.4 + u.powf(0.85) * (18.0 + 7.0 * r2)) * scale_env;
            let rise = 0.2 + (u * u * (8.5 + 4.0 * r1) + u * 1.6) * scale_env;
            let lateral_x = (r3 - 0.5) * (4.5 + u * 10.0) * scale_env;
            (lateral_x, rise, side_z * dist_z)
        };

        // Puff swells as it rolls out, then shrinks gracefully near end of life (no sudden popping!)
        let swell = (0.38 + u * 1.65) * (1.0 - (u - 0.78).max(0.0) / 0.22).clamp(0.0, 1.0);
        let base_r = (1.55 + r2 * 1.35) * swell * scale_env;
        if base_r < 0.22 {
            continue;
        }

        // Near nozzles: warm orange-lit bright steam (emissive ~ 0.65); further out: sunlit gray-white billowing smoke!
        let hot = (1.0 - (u / 0.34)).clamp(0.0, 1.0) * proximity;
        let emissive = 0.08 + hot * 0.57; // 0.65 right under nozzles -> 0.08 sunlit clouds
        let smoke_shade = 0.84 - u * 0.14 + r0 * 0.06;

        let top_col = [
            (smoke_shade + hot * 0.20).min(1.0),
            (smoke_shade * 0.99 + hot * 0.04).min(1.0),
            (smoke_shade * 1.01 - hot * 0.36).clamp(0.0, 1.0),
            emissive,
        ];
        let mid_col = [
            (smoke_shade * 0.88 + hot * 0.24).min(1.0),
            (smoke_shade * 0.88 - hot * 0.02).clamp(0.0, 1.0),
            (smoke_shade * 0.91 - hot * 0.44).clamp(0.0, 1.0),
            emissive * 0.92,
        ];
        let bot_col = [
            (smoke_shade * 0.68 + hot * 0.26).min(1.0),
            (smoke_shade * 0.70 - hot * 0.12).clamp(0.0, 1.0),
            (smoke_shade * 0.76 - hot * 0.45).clamp(0.0, 1.0),
            emissive * 0.85,
        ];

        let spin = anim_time_s * (0.45 + 0.55 * r1) * if i % 2 == 0 { 1.0 } else { -1.0 } + r3 * TAU;
        let puff_mat = base_mat
            * Mat4::from_translation(Vec3::new(px, py, pz))
            * Mat4::from_rotation_y(spin)
            * Mat4::from_rotation_z(spin * 0.35);

        push_shaded_octa_puff(
            solid,
            puff_mat,
            Vec3::new(base_r * 1.25, base_r * 0.88, base_r * 1.12),
            top_col,
            mid_col,
            bot_col,
        );
    }
}

/// 3D Volumetric-Feel Ascent Cloud Deck Layer floating at `5,500–8,500 m` altitude around the
/// launch corridor (`radius 2.5 km .. 35 km`), anchored in the planet's rotating surface frame so
/// the rocket genuinely climbs UP THROUGH and ABOVE the clouds from 0 km -> 14 km!
#[allow(clippy::too_many_arguments)]
fn append_ascent_clouds(
    solid: &mut Vec<MeshVertex>,
    pad_pos_w: glam::DVec3,
    pad_up_w: glam::DVec3,
    vessel_pos_w: glam::DVec3,
    world_to_local: glam::DMat3,
    _body_fixed_to_local: glam::DMat3,
    vessel_alt_m: f32,
    sun_local: Vec3,
) {
    // Smooth fade-out between 24 km and 35 km so the 3D cumulus deck blends cleanly into the orbital Earth clouds below.
    let fade = if vessel_alt_m <= 24_000.0 {
        1.0_f32
    } else {
        (1.0 - (vessel_alt_m - 24_000.0) / 11_000.0).clamp(0.0, 1.0)
    };
    if fade <= 0.02 {
        return;
    }

    // Build a surface-anchored tangent basis right at the launchpad (rotates with the planet!)
    let pad_up = pad_up_w.normalize_or(glam::DVec3::X);
    let pad_east = glam::DVec3::Y.cross(pad_up).normalize_or(glam::DVec3::NEG_Z);
    let pad_north = pad_up.cross(pad_east).normalize_or(glam::DVec3::Y);
    let body_r = pad_pos_w.length();

    // Sunlit warm white-cream tops, cool atmospheric blue-gray undersides; as `fade` drops above 24 km
    // we shrink the cloud puffs smoothly down so there is zero harsh pop-out.
    let sun_lit = (sun_local.y * 0.5 + 0.5).clamp(0.22, 1.0);
    let top_col = [
        (0.95 * sun_lit + 0.04).min(1.0),
        (0.94 * sun_lit + 0.04).min(1.0),
        (0.91 * sun_lit + 0.06).min(1.0),
        0.18 * fade,
    ];
    let mid_col = [
        0.82 * sun_lit + 0.06,
        0.84 * sun_lit + 0.07,
        0.89 * sun_lit + 0.08,
        0.12 * fade,
    ];
    let bot_col = [
        0.52 * sun_lit + 0.08,
        0.58 * sun_lit + 0.10,
        0.70 * sun_lit + 0.12,
        0.06 * fade,
    ];

    // 18 soft multi-puff cumulus banks (rounded 8x4 ellipsoids — zero sharp pyramid facets, < 3.5k tris total!)
    const NUM_CLUSTERS: usize = 18;
    for i in 0..NUM_CLUSTERS {
        let seed = (i as u32) * 53 + 101;
        let r0 = hash_f32(seed);
        let r1 = hash_f32(seed + 1);
        let r2 = hash_f32(seed + 2);
        let r3 = hash_f32(seed + 3);

        // Golden-angle spiral ring from 3.5 km to 36 km around the launch corridor
        let frac = (i as f32 + 0.5) / (NUM_CLUSTERS as f32);
        let radial_km = 3.5 + frac.powf(1.18) * 32.5;
        let angle = (i as f32) * 2.399_963_2 + r0 * 0.35;
        let east_m = (radial_km * 1000.0 * angle.cos() + 2_200.0) as f64;
        let north_m = (radial_km * 1000.0 * angle.sin()) as f64;
        let cloud_alt_m = (5_800.0 + r1 * 2_800.0) as f64;

        // Place accurately on the curved spherical atmosphere shell above the launchpad
        let horiz = pad_east * east_m + pad_north * north_m;
        let surface_dir = (pad_pos_w + horiz).normalize();
        let cloud_pos_w = surface_dir * (body_r + cloud_alt_m);

        let cloud_rel_l = (world_to_local * (cloud_pos_w - vessel_pos_w)).as_vec3();
        let cloud_up_l = (world_to_local * surface_dir).as_vec3().normalize_or(Vec3::Y);
        let q = glam::Quat::from_rotation_arc(Vec3::Y, cloud_up_l)
            * glam::Quat::from_rotation_y(r2 * TAU);
        let cluster_mat = Mat4::from_translation(cloud_rel_l) * Mat4::from_quat(q);

        // Soft rounded cumulus lobes (flat wide cloud banks with high self-scattering emissive)
        let s = (0.78 + r3 * 0.82) * fade;
        let rx = 1280.0 * s;
        let ry = 210.0 * s;
        let rz = 940.0 * s;

        let cloud_top = [
            (0.97 * sun_lit + 0.03).min(1.0),
            (0.97 * sun_lit + 0.03).min(1.0),
            (0.98 * sun_lit + 0.02).min(1.0),
            0.52 * fade,
        ];
        let cloud_mid = [
            0.88 * sun_lit + 0.06,
            0.91 * sun_lit + 0.06,
            0.96 * sun_lit + 0.04,
            0.40 * fade,
        ];

        push_ellipsoid_puff(
            solid,
            cluster_mat * Mat4::from_translation(Vec3::new(0.0, ry * 0.14, 0.0)),
            Vec3::new(rx, ry * 1.05, rz),
            cloud_top,
        );
        push_ellipsoid_puff(
            solid,
            cluster_mat * Mat4::from_translation(Vec3::new(rx * 0.62, -ry * 0.05, rz * 0.24)),
            Vec3::new(rx * 0.72, ry * 0.80, rz * 0.68),
            cloud_mid,
        );
        push_ellipsoid_puff(
            solid,
            cluster_mat * Mat4::from_translation(Vec3::new(-rx * 0.58, -ry * 0.08, -rz * 0.26)),
            Vec3::new(rx * 0.66, ry * 0.74, rz * 0.70),
            cloud_mid,
        );
    }
    let _ = (top_col, mid_col, bot_col);
}

/// Soft low-poly rounded ellipsoid puff (8x4 segments = 64 tris, smooth normals).
fn push_ellipsoid_puff(
    verts: &mut Vec<MeshVertex>,
    mat: Mat4,
    radii: Vec3,
    color: [f32; 4],
) {
    let normal_mat = glam::Mat3::from_mat4(mat);
    let slices = 8usize;
    let stacks = 4usize;
    for st in 0..stacks {
        let p0 = std::f32::consts::PI * (st as f32 / stacks as f32);
        let p1 = std::f32::consts::PI * ((st + 1) as f32 / stacks as f32);
        for sl in 0..slices {
            let t0 = TAU * (sl as f32 / slices as f32);
            let t1 = TAU * ((sl + 1) as f32 / slices as f32);
            let pt = |phi: f32, theta: f32| -> (Vec3, Vec3) {
                let u = Vec3::new(phi.sin() * theta.cos(), phi.cos(), phi.sin() * theta.sin());
                let p = mat.transform_point3(u * radii);
                let n = (normal_mat * (u / radii.max(Vec3::splat(1e-3)))).normalize_or(Vec3::Y);
                (p, n)
            };
            let (p00, n00) = pt(p0, t0);
            let (p10, n10) = pt(p1, t0);
            let (p11, n11) = pt(p1, t1);
            let (p01, n01) = pt(p0, t1);
            verts.push(MeshVertex { pos: p00.to_array(), normal: n00.to_array(), color });
            verts.push(MeshVertex { pos: p10.to_array(), normal: n10.to_array(), color });
            verts.push(MeshVertex { pos: p11.to_array(), normal: n11.to_array(), color });
            verts.push(MeshVertex { pos: p00.to_array(), normal: n00.to_array(), color });
            verts.push(MeshVertex { pos: p11.to_array(), normal: n11.to_array(), color });
            verts.push(MeshVertex { pos: p01.to_array(), normal: n01.to_array(), color });
        }
    }
}

/// 3D Inflating Parachute Canopy + 8 Taut Shroud Lines trailing cleanly opposite the airflow vector
/// (`-v_air`, or `+Y` upright when moving slowly). Scales smoothly by `deploy_frac` (`0..1`)
/// from drogue-like reefed canopy (`0.15`) to a full orange-and-white segmented dome (`1.0`).
fn append_parachute_canopy(
    solid: &mut Vec<MeshVertex>,
    lines: &mut Vec<LineVertex>,
    anchor_pos: Vec3,
    v_air_local: Vec3,
    deploy_frac: f32,
    anim_time_s: f32,
) {
    // Trail opposite airflow (-v_air); blend gracefully toward local +Y when nearly stationary
    let speed = v_air_local.length();
    let trail_dir = if speed > 4.0 {
        let anti_air = (-v_air_local / speed).normalize_or(Vec3::Y);
        let blend = ((speed - 4.0) / 14.0).clamp(0.0, 1.0);
        Vec3::Y.lerp(anti_air, blend).normalize_or(Vec3::Y)
    } else {
        Vec3::Y
    };

    // Subtle aerodynamic canopy sway in the breeze
    let sway_x = (anim_time_s * 1.8).sin() * 0.045;
    let sway_z = (anim_time_s * 1.35 + 1.1).cos() * 0.045;
    let canopy_axis = (trail_dir + Vec3::new(sway_x, 0.0, sway_z)).normalize_or(Vec3::Y);
    let q = glam::Quat::from_rotation_arc(Vec3::Y, canopy_axis);

    // Smooth inflation from reefed drogue (0.15) to full wide dome (1.0)
    let inflate = (0.30 + 0.70 * deploy_frac.clamp(0.0, 1.0)).clamp(0.30, 1.0);
    let breathe = 1.0 + 0.025 * (anim_time_s * 5.2).sin();
    let riser_len = 5.4 + 3.2 * inflate;
    let canopy_r = (1.6 + 2.6 * inflate) * breathe;
    let canopy_h = (1.1 + 1.45 * inflate) * breathe;

    let skirt_center = anchor_pos + canopy_axis * riser_len;
    let canopy_mat = Mat4::from_translation(skirt_center) * Mat4::from_quat(q);
    let normal_mat = glam::Mat3::from_mat4(canopy_mat);

    // 1. Segmented orange-and-white dome canopy (16 gores × 3 latitude bands = 96 tris)
    const GORES: usize = 16;
    let ring_specs: [(f32, f32); 4] = [
        (0.0, canopy_r),                // Skirt rim
        (canopy_h * 0.46, canopy_r * 0.92), // Lower dome bulge
        (canopy_h * 0.84, canopy_r * 0.54), // Upper shoulder
        (canopy_h, canopy_r * 0.14),    // Apex vent ring
    ];
    let orange_gore = [0.95, 0.38, 0.10, 0.04];
    let white_gore = [0.95, 0.95, 0.97, 0.04];
    let vent_dark = [0.22, 0.24, 0.28, 0.02];

    for g in 0..GORES {
        let a0 = TAU * (g as f32) / (GORES as f32);
        let a1 = TAU * ((g + 1) as f32) / (GORES as f32);
        let (c0, s0) = (a0.cos(), a0.sin());
        let (c1, s1) = (a1.cos(), a1.sin());
        // Alternating international-orange and crisp-white parachute gores!
        let gore_col = if g % 2 == 0 { orange_gore } else { white_gore };

        for band in 0..3 {
            let (y_lo, r_lo) = ring_specs[band];
            let (y_hi, r_hi) = ring_specs[band + 1];
            let ny_lo = (band as f32) * 0.35;
            let ny_hi = ((band + 1) as f32) * 0.42;

            let p00 = canopy_mat.transform_point3(Vec3::new(r_lo * c0, y_lo, r_lo * s0));
            let p10 = canopy_mat.transform_point3(Vec3::new(r_lo * c1, y_lo, r_lo * s1));
            let p01 = canopy_mat.transform_point3(Vec3::new(r_hi * c0, y_hi, r_hi * s0));
            let p11 = canopy_mat.transform_point3(Vec3::new(r_hi * c1, y_hi, r_hi * s1));

            let n00 = (normal_mat * Vec3::new(c0, ny_lo, s0)).normalize_or(Vec3::Y);
            let n10 = (normal_mat * Vec3::new(c1, ny_lo, s1)).normalize_or(Vec3::Y);
            let n01 = (normal_mat * Vec3::new(c0, ny_hi, s0)).normalize_or(Vec3::Y);
            let n11 = (normal_mat * Vec3::new(c1, ny_hi, s1)).normalize_or(Vec3::Y);

            solid.push(MeshVertex { pos: p01.to_array(), normal: n01.to_array(), color: gore_col });
            solid.push(MeshVertex { pos: p00.to_array(), normal: n00.to_array(), color: gore_col });
            solid.push(MeshVertex { pos: p10.to_array(), normal: n10.to_array(), color: gore_col });

            solid.push(MeshVertex { pos: p01.to_array(), normal: n01.to_array(), color: gore_col });
            solid.push(MeshVertex { pos: p10.to_array(), normal: n10.to_array(), color: gore_col });
            solid.push(MeshVertex { pos: p11.to_array(), normal: n11.to_array(), color: gore_col });
        }

        // Small dark apex vent cap
        let apex_c = canopy_mat.transform_point3(Vec3::new(0.0, canopy_h * 0.96, 0.0));
        let v0 = canopy_mat.transform_point3(Vec3::new(ring_specs[3].1 * c0, canopy_h, ring_specs[3].1 * s0));
        let v1 = canopy_mat.transform_point3(Vec3::new(ring_specs[3].1 * c1, canopy_h, ring_specs[3].1 * s1));
        let n_up = (normal_mat * Vec3::Y).normalize_or(Vec3::Y);
        solid.push(MeshVertex { pos: apex_c.to_array(), normal: n_up.to_array(), color: vent_dark });
        solid.push(MeshVertex { pos: v0.to_array(), normal: n_up.to_array(), color: vent_dark });
        solid.push(MeshVertex { pos: v1.to_array(), normal: n_up.to_array(), color: vent_dark });
    }

    // 2. 8 taut suspension shroud lines connecting parachute housing back to the canopy skirt rim!
    let riser_junction = anchor_pos + canopy_axis * (riser_len * 0.22);
    let riser_col = [0.86, 0.88, 0.92, 0.95];
    let shroud_col = [0.78, 0.80, 0.84, 0.88];
    push_line(lines, anchor_pos, riser_junction, riser_col);
    for i in 0..8 {
        let a = TAU * (i as f32) / 8.0;
        let rim_pt = canopy_mat.transform_point3(Vec3::new(canopy_r * a.cos(), 0.0, canopy_r * a.sin()));
        push_line(lines, riser_junction, rim_pt, shroud_col);
    }
}

/// Enhanced 2-layer Reentry Plasma Bow Shock & trailing ionization streak oriented directly into
/// the surface-relative velocity vector (`v_air_hat`) whenever convective heat flux exceeds `35 kW/m^2`.
fn append_reentry_plasma(
    add_verts: &mut Vec<MeshVertex>,
    vessel_mat: Mat4,
    vessel: &Vessel,
    v_air_local: Vec3,
    heat_flux_w_m2: f32,
    anim_time_s: f32,
) {
    let intensity = ((heat_flux_w_m2 - 35_000.0) / 280_000.0).clamp(0.08, 1.0);
    let flicker = 0.90 + 0.10 * (anim_time_s * 34.0).sin();
    let glow = intensity * flicker;

    // Orient bow shock directly into the incoming airflow (`v_air_hat`)!
    // Falls back to vessel +Y nose axis if speed is degenerate.
    let vessel_up = (glam::Mat3::from_mat4(vessel_mat) * Vec3::Y).normalize_or(Vec3::Y);
    let v_air_hat = v_air_local.try_normalize().unwrap_or(vessel_up);

    // Estimate craft leading face offset along `v_air_hat` (handles both nose-first ascent Max-Q
    // and heat-shield-first retrograde capsule reentry!)
    let top_y = (vessel.mass_props.top_extent_m - vessel.mass_props.com_body.y) as f32;
    let bot_y = (vessel.mass_props.bottom_extent_m - vessel.mass_props.com_body.y) as f32;
    let alignment = vessel_up.dot(v_air_hat);
    let leading_dist = if alignment >= 0.0 {
        (top_y.abs() * alignment + 0.85).clamp(0.85, 6.5)
    } else {
        (bot_y.abs() * (-alignment) + 0.85).clamp(0.85, 6.5)
    };
    let craft_r = ((vessel.mass_props.effective_drag_area / std::f64::consts::PI).sqrt() as f32)
        .clamp(0.95, 3.2);

    // Local frame with +Y pointing INTO airflow (`v_air_hat`) and -Y trailing downstream into the plasma wake!
    let q = glam::Quat::from_rotation_arc(Vec3::Y, v_air_hat);
    let stag_pos = v_air_hat * (leading_dist + 0.25);
    let shock_mat = Mat4::from_translation(stag_pos) * Mat4::from_quat(q);

    // Layer 1 (Inner): Incandescent golden-white stagnation bow cap wrapping the nose / heat shield
    let inner_r = craft_r * (1.12 + 0.18 * intensity);
    let inner_len = craft_r * (2.0 + 1.4 * intensity);
    let white_hot = [
        (1.85 * glow).min(2.2),
        (1.42 * glow).min(2.0),
        (0.82 * glow).min(1.6),
        1.0,
    ];
    let golden_mid = [
        (1.35 * glow).min(1.8),
        (0.68 * glow).min(1.3),
        (0.14 * glow).min(0.6),
        1.0,
    ];
    let ember_tail = [0.35 * glow, 0.08 * glow, 0.02 * glow, 1.0];

    // Stagnation dome nosecap (2 stacked frustums curving cleanly around the leading face)
    let cap_h = craft_r * 0.48;
    push_open_frustum(
        add_verts,
        shock_mat * Mat4::from_translation(Vec3::new(0.0, -cap_h * 0.5, 0.0)),
        inner_r * 0.18,
        inner_r * 0.92,
        cap_h,
        14,
        white_hot,
        white_hot,
    );
    push_open_frustum(
        add_verts,
        shock_mat * Mat4::from_translation(Vec3::new(0.0, -cap_h - inner_len * 0.5, 0.0)),
        inner_r * 0.92,
        inner_r * 1.48,
        inner_len,
        14,
        golden_mid,
        ember_tail,
    );

    // Layer 2 (Outer): Wider crimson-orange plasma shock sheath + long trailing ionization wake streak!
    let outer_r = craft_r * (1.42 + 0.34 * intensity);
    let wake_len = craft_r * (4.6 + 4.4 * intensity) * (0.94 + 0.06 * (anim_time_s * 23.0).cos());
    let crimson_head = [
        (1.25 * glow).min(1.6),
        (0.36 * glow).min(0.8),
        (0.08 * glow).min(0.3),
        1.0,
    ];
    let crimson_mid = [0.85 * glow, 0.22 * glow, 0.06 * glow, 1.0];
    let wake_fade = [0.06 * glow, 0.015 * glow, 0.01 * glow, 1.0];

    let outer_cap_h = craft_r * 0.65;
    push_open_frustum(
        add_verts,
        shock_mat * Mat4::from_translation(Vec3::new(0.0, 0.12 - outer_cap_h * 0.5, 0.0)),
        outer_r * 0.22,
        outer_r,
        outer_cap_h,
        14,
        crimson_head,
        crimson_mid,
    );
    push_open_frustum(
        add_verts,
        shock_mat * Mat4::from_translation(Vec3::new(0.0, 0.12 - outer_cap_h - wake_len * 0.5, 0.0)),
        outer_r,
        outer_r * (1.85 + 0.45 * intensity),
        wake_len,
        14,
        crimson_mid,
        wake_fade,
    );
}

// ============================================================================
// Primitive Helpers
// ============================================================================

fn push_flat_ring_xz(
    verts: &mut Vec<MeshVertex>,
    y: f32,
    r_inner: f32,
    r_outer: f32,
    segs: usize,
    color: [f32; 4],
) {
    let n = [0.0, 1.0, 0.0];
    for i in 0..segs {
        let a0 = TAU * (i as f32) / (segs as f32);
        let a1 = TAU * ((i + 1) as f32) / (segs as f32);
        let i0 = [r_inner * a0.cos(), y, r_inner * a0.sin()];
        let i1 = [r_inner * a1.cos(), y, r_inner * a1.sin()];
        let o0 = [r_outer * a0.cos(), y, r_outer * a0.sin()];
        let o1 = [r_outer * a1.cos(), y, r_outer * a1.sin()];

        verts.push(MeshVertex { pos: i0, normal: n, color });
        verts.push(MeshVertex { pos: o0, normal: n, color });
        verts.push(MeshVertex { pos: o1, normal: n, color });

        verts.push(MeshVertex { pos: i0, normal: n, color });
        verts.push(MeshVertex { pos: o1, normal: n, color });
        verts.push(MeshVertex { pos: i1, normal: n, color });
    }
}

fn push_box(verts: &mut Vec<MeshVertex>, mat: Mat4, size: Vec3, color: [f32; 4]) {
    let hx = size.x * 0.5;
    let hy = size.y * 0.5;
    let hz = size.z * 0.5;

    let p000 = Vec3::new(-hx, -hy, -hz);
    let p100 = Vec3::new(hx, -hy, -hz);
    let p110 = Vec3::new(hx, hy, -hz);
    let p010 = Vec3::new(-hx, hy, -hz);
    let p001 = Vec3::new(-hx, -hy, hz);
    let p101 = Vec3::new(hx, -hy, hz);
    let p111 = Vec3::new(hx, hy, hz);
    let p011 = Vec3::new(-hx, hy, hz);

    push_quad(verts, mat, p001, p101, p111, p011, color);
    push_quad(verts, mat, p100, p000, p010, p110, color);
    push_quad(verts, mat, p101, p100, p110, p111, color);
    push_quad(verts, mat, p000, p001, p011, p010, color);
    push_quad(verts, mat, p011, p111, p110, p010, color);
    push_quad(verts, mat, p000, p100, p101, p001, color);
}

#[inline]
fn sphere_dir(theta: f32, phi: f32) -> Vec3 {
    let st = theta.sin();
    Vec3::new(st * phi.cos(), theta.cos(), st * phi.sin())
}

#[allow(clippy::too_many_arguments)]
fn push_frustum(
    verts: &mut Vec<MeshVertex>,
    mat: Mat4,
    r_top: f32,
    r_bot: f32,
    height: f32,
    segs: usize,
    top_col: [f32; 4],
    bot_col: [f32; 4],
) {
    let hh = height * 0.5;
    let normal_mat = glam::Mat3::from_mat4(mat);
    let slope_y = (r_bot - r_top) / height.max(0.01);

    for i in 0..segs {
        let a0 = TAU * (i as f32) / (segs as f32);
        let a1 = TAU * ((i + 1) as f32) / (segs as f32);
        let (c0, s0) = (a0.cos(), a0.sin());
        let (c1, s1) = (a1.cos(), a1.sin());

        let t0 = mat.transform_point3(Vec3::new(r_top * c0, hh, r_top * s0));
        let t1 = mat.transform_point3(Vec3::new(r_top * c1, hh, r_top * s1));
        let b0 = mat.transform_point3(Vec3::new(r_bot * c0, -hh, r_bot * s0));
        let b1 = mat.transform_point3(Vec3::new(r_bot * c1, -hh, r_bot * s1));

        let n0 = (normal_mat * Vec3::new(c0, slope_y, s0)).normalize_or(Vec3::X);
        let n1 = (normal_mat * Vec3::new(c1, slope_y, s1)).normalize_or(Vec3::X);

        verts.push(MeshVertex { pos: t0.to_array(), normal: n0.to_array(), color: top_col });
        verts.push(MeshVertex { pos: b0.to_array(), normal: n0.to_array(), color: bot_col });
        verts.push(MeshVertex { pos: b1.to_array(), normal: n1.to_array(), color: bot_col });

        verts.push(MeshVertex { pos: t0.to_array(), normal: n0.to_array(), color: top_col });
        verts.push(MeshVertex { pos: b1.to_array(), normal: n1.to_array(), color: bot_col });
        verts.push(MeshVertex { pos: t1.to_array(), normal: n1.to_array(), color: top_col });

        if r_top > 0.02 {
            let tc = mat.transform_point3(Vec3::new(0.0, hh, 0.0));
            let nu = (normal_mat * Vec3::Y).normalize_or(Vec3::Y);
            verts.push(MeshVertex { pos: tc.to_array(), normal: nu.to_array(), color: top_col });
            verts.push(MeshVertex { pos: t0.to_array(), normal: nu.to_array(), color: top_col });
            verts.push(MeshVertex { pos: t1.to_array(), normal: nu.to_array(), color: top_col });
        }
        if r_bot > 0.02 {
            let bc = mat.transform_point3(Vec3::new(0.0, -hh, 0.0));
            let nd = (normal_mat * Vec3::NEG_Y).normalize_or(Vec3::NEG_Y);
            verts.push(MeshVertex { pos: bc.to_array(), normal: nd.to_array(), color: bot_col });
            verts.push(MeshVertex { pos: b1.to_array(), normal: nd.to_array(), color: bot_col });
            verts.push(MeshVertex { pos: b0.to_array(), normal: nd.to_array(), color: bot_col });
        }
    }
}

fn push_quad(
    verts: &mut Vec<MeshVertex>,
    mat: Mat4,
    a: Vec3,
    b: Vec3,
    c: Vec3,
    d: Vec3,
    color: [f32; 4],
) {
    let wa = mat.transform_point3(a);
    let wb = mat.transform_point3(b);
    let wc = mat.transform_point3(c);
    let wd = mat.transform_point3(d);
    let n = (wb - wa).cross(wc - wa).normalize_or(Vec3::Y).to_array();
    verts.push(MeshVertex { pos: wa.to_array(), normal: n, color });
    verts.push(MeshVertex { pos: wb.to_array(), normal: n, color });
    verts.push(MeshVertex { pos: wc.to_array(), normal: n, color });
    verts.push(MeshVertex { pos: wa.to_array(), normal: n, color });
    verts.push(MeshVertex { pos: wc.to_array(), normal: n, color });
    verts.push(MeshVertex { pos: wd.to_array(), normal: n, color });
}

fn push_uv_sphere(
    verts: &mut Vec<MeshVertex>,
    center: Vec3,
    radius: f32,
    lon_segs: usize,
    lat_segs: usize,
    color: [f32; 4],
) {
    for iy in 0..lat_segs {
        let theta0 = (iy as f32 / lat_segs as f32) * std::f32::consts::PI;
        let theta1 = ((iy + 1) as f32 / lat_segs as f32) * std::f32::consts::PI;
        for ix in 0..lon_segs {
            let phi0 = (ix as f32 / lon_segs as f32) * TAU;
            let phi1 = ((ix + 1) as f32 / lon_segs as f32) * TAU;
            let n00 = sphere_dir(theta0, phi0);
            let n10 = sphere_dir(theta0, phi1);
            let n01 = sphere_dir(theta1, phi0);
            let n11 = sphere_dir(theta1, phi1);
            let p00 = center + n00 * radius;
            let p10 = center + n10 * radius;
            let p01 = center + n01 * radius;
            let p11 = center + n11 * radius;

            verts.push(MeshVertex { pos: p00.to_array(), normal: n00.to_array(), color });
            verts.push(MeshVertex { pos: p01.to_array(), normal: n01.to_array(), color });
            verts.push(MeshVertex { pos: p11.to_array(), normal: n11.to_array(), color });

            verts.push(MeshVertex { pos: p00.to_array(), normal: n00.to_array(), color });
            verts.push(MeshVertex { pos: p11.to_array(), normal: n11.to_array(), color });
            verts.push(MeshVertex { pos: p10.to_array(), normal: n10.to_array(), color });
        }
    }
}

#[inline]
fn push_line(lines: &mut Vec<LineVertex>, a: Vec3, b: Vec3, color: [f32; 4]) {
    lines.push(LineVertex { pos: a.to_array(), color });
    lines.push(LineVertex { pos: b.to_array(), color });
}

fn push_circle_xz(
    lines: &mut Vec<LineVertex>,
    center: Vec3,
    radius: f32,
    segs: usize,
    color: [f32; 4],
) {
    for i in 0..segs {
        let a0 = TAU * (i as f32) / (segs as f32);
        let a1 = TAU * ((i + 1) as f32) / (segs as f32);
        let p0 = center + Vec3::new(radius * a0.cos(), 0.0, radius * a0.sin());
        let p1 = center + Vec3::new(radius * a1.cos(), 0.0, radius * a1.sin());
        push_line(lines, p0, p1, color);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn test_catalog() -> std::sync::Arc<GameCatalog> {
        let data_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .parent()
            .unwrap()
            .join("data");
        GameCatalog::load_from_dir(data_dir).expect("catalog load")
    }

    #[test]
    fn all_parts_mesh_cached_and_balanced_triangle_budget() {
        let catalog = test_catalog();
        assert!(!catalog.parts.is_empty());

        let mut min_tris = usize::MAX;
        let mut max_tris = 0usize;
        let mut sum_tris = 0usize;
        let mut per_part: Vec<(String, usize)> = Vec::new();

        for def in catalog.parts.values() {
            let m1 = get_or_build_part_mesh(def, catalog.revision);
            let m2 = get_or_build_part_mesh(def, catalog.revision);
            assert!(
                std::sync::Arc::ptr_eq(&m1, &m2),
                "Mesh cache missed for {}",
                def.id
            );
            assert_eq!(m1.vertices.len() % 3, 0, "Non-triangle vertex count for {}", def.id);
            let tris = m1.vertices.len() / 3;
            assert!(
                tris >= 24 && tris <= 900,
                "Part {} has out-of-range triangle count: {} tris",
                def.id,
                tris
            );
            for v in &m1.vertices {
                assert!(v.pos.iter().all(|x| x.is_finite()), "Non-finite pos in {}", def.id);
                assert!(v.normal.iter().all(|x| x.is_finite()), "Non-finite normal in {}", def.id);
                assert!(v.color.iter().all(|x| x.is_finite()), "Non-finite color in {}", def.id);
            }
            min_tris = min_tris.min(tris);
            max_tris = max_tris.max(tris);
            sum_tris += tris;
            per_part.push((def.id.clone(), tris));
        }
        let avg_tris = sum_tris / catalog.parts.len();
        eprintln!("Part mesh triangle counts (avg={avg_tris}, min={min_tris}, max={max_tris}):");
        for (id, t) in &per_part {
            eprintln!("  {id:32} => {t:4} tris");
        }
        assert!(
            avg_tris >= 250 && avg_tris <= 650,
            "Average triangles per part ({avg_tris}) outside target ~250-650 range (min={min_tris}, max={max_tris})"
        );
    }

    #[test]
    fn hangar_scene_v2_renders_nodes_and_symmetry_ghost() {
        let catalog = test_catalog();
        let bp = catalog.vessels.get("orbital_starter").expect("orbital_starter");
        let cam = OrbitCamera::hangar_default();

        let base = build_hangar_scene(bp, &catalog, Some(1), true, &cam, 16.0 / 9.0);
        let ghost = VabGhostPreview {
            part_id: "fin_delta".into(),
            parent_uid: 7,
            attach_mode: AttachMode::Radial,
            local_offset: [0.90, -1.5, 0.0],
            symmetry_count: 4,
            valid: true,
        };
        let nodes = vec![
            (1, AttachMode::Top, Vec3::new(0.0, 1.2, 0.0)),
            (8, AttachMode::Bottom, Vec3::new(0.0, -9.5, 0.0)),
        ];
        let v2 = build_hangar_scene_v2(
            bp,
            &catalog,
            Some(1),
            Some(4),
            Some(&ghost),
            &nodes,
            true,
            &cam,
            16.0 / 9.0,
        );

        assert!(v2.solid_vertices.len() > base.solid_vertices.len());
        assert!(v2.additive_vertices.len() > base.additive_vertices.len());
        assert!(v2.line_vertices.len() > base.line_vertices.len());
    }

    #[test]
    fn flight_fx_smoke_plume_clouds_parachute_and_reentry_within_budget() {
        let catalog = test_catalog();
        let bp = catalog.vessels.get("orbital_starter").expect("orbital_starter");
        let mut world = SimWorld::new_on_launchpad(catalog.clone(), bp).expect("world");
        let cam = OrbitCamera::flight_default();

        // 1. Pad idle vs pad ignition (smoke + Mach-diamond exhaust + ascent clouds)
        let pad_idle = build_flight_scene(&world, &cam, 16.0 / 9.0, 0.5);
        world.vessel.throttle = 1.0;
        world.trigger_stage();
        world.step_physics_tick(1.0 / 60.0);
        assert!(world.vessel.current_thrust_n > 10_000.0);
        let pad_fire = build_flight_scene(&world, &cam, 16.0 / 9.0, 1.25);

        assert!(
            pad_fire.solid_vertices.len() > pad_idle.solid_vertices.len(),
            "Launchpad exhaust smoke/steam puffs should add solid geometry during ignition"
        );
        assert!(
            pad_fire.additive_vertices.len() > pad_idle.additive_vertices.len() + 200,
            "Mach-diamond exhaust plume + trench steam core should emit rich additive geometry"
        );
        let fire_total_tris = (pad_fire.solid_vertices.len() + pad_fire.additive_vertices.len()) / 3;
        eprintln!(
            "Pad Ignition Flight tris: solid={} + additive={} = total {} tris",
            pad_fire.solid_vertices.len() / 3,
            pad_fire.additive_vertices.len() / 3,
            fire_total_tris
        );
        assert!(
            fire_total_tris < 10_000,
            "Flight triangle count exceeded 10k budget: {fire_total_tris} tris"
        );

        // Verify all emitted vertices are finite
        for v in pad_fire
            .solid_vertices
            .iter()
            .chain(pad_fire.additive_vertices.iter())
        {
            assert!(v.pos.iter().all(|x| x.is_finite()));
            assert!(v.normal.iter().all(|x| x.is_finite()));
            assert!(v.color.iter().all(|x| x.is_finite()));
        }

        // 2. Deployed parachute canopy + 8 shroud lines
        let chute_before_solid = pad_idle.solid_vertices.len();
        let chute_before_lines = pad_idle.line_vertices.len();
        let mut chute_world = SimWorld::new_on_launchpad(catalog.clone(), bp).expect("world");
        let mut deployed_any = false;
        for p in &mut chute_world.vessel.parts {
            if catalog.part(&p.part_id).is_some_and(|d| d.is_parachute()) {
                p.parachute_deployed = true;
                p.parachute_deploy_frac = 1.0;
                deployed_any = true;
            }
        }
        assert!(deployed_any, "orbital_starter must include a parachute part");
        let chute_scene = build_flight_scene(&chute_world, &cam, 16.0 / 9.0, 2.0);
        assert!(
            chute_scene.solid_vertices.len() > chute_before_solid + 180,
            "Deployed parachute should add segmented canopy dome tris"
        );
        assert!(
            chute_scene.line_vertices.len() >= chute_before_lines + 18,
            "Deployed parachute should add riser + 8 shroud lines (9 line segments = 18 line vertices)"
        );

        // 3. Reentry plasma bow shock (> 35 kW/m^2)
        let mut reentry_world = SimWorld::new_on_launchpad(catalog.clone(), bp).expect("world");
        reentry_world.aero_state.heat_flux_w_m2 = 180_000.0;
        reentry_world.vessel.vel += glam::DVec3::new(0.0, -2400.0, 0.0);
        let reentry_scene = build_flight_scene(&reentry_world, &cam, 16.0 / 9.0, 3.0);
        assert!(
            reentry_scene.additive_vertices.len() > 200,
            "Reentry plasma bow shock should emit 2-layer additive shell + wake"
        );

        // 4. Vacuum flight above 35 km: ascent cloud deck culled cleanly
        let mut orbit_world = SimWorld::new_on_launchpad(catalog.clone(), bp).expect("world");
        let up = orbit_world.vessel.pos.normalize();
        orbit_world.vessel.pos = up * (orbit_world.body().radius_m + 120_000.0);
        orbit_world.last_atmo.pressure_ratio = 0.0;
        let orbit_scene = build_flight_scene(&orbit_world, &cam, 16.0 / 9.0, 4.0);
        assert!(
            orbit_scene.solid_vertices.len() < pad_idle.solid_vertices.len(),
            "High-altitude orbital flight should cull launchpad & ascent cloud deck"
        );
    }
}
