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
            p,
            def,
            rev,
            Mat4::IDENTITY,
            tint,
            0.0,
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
    if pad_rel_w.length() < 40_000.0 {
        let pad_rel_l = (world_to_local * pad_rel_w).as_vec3();
        let pad_up_l = (world_to_local * pad_up_w).as_vec3().normalize();
        append_launchpad(&mut geo.solid_vertices, pad_rel_l, pad_up_l, anim_time_s);
    }

    // 2. Active spacecraft centered at floating origin (0, 0, 0)
    let vessel_rot_local = (glam::DQuat::from_mat3(&world_to_local) * world.vessel.rot).as_quat();
    let com_shift = -world.vessel.mass_props.com_body.as_vec3();
    let vessel_mat = Mat4::from_quat(vessel_rot_local) * Mat4::from_translation(com_shift);
    let heat_glow = ((world.aero_state.max_part_temp_k - 550.0) / 1400.0).clamp(0.0, 1.0) as f32;
    let p_ratio = world.last_atmo.pressure_ratio as f32;
    let rev = world.catalog.revision;

    for p in &world.vessel.parts {
        let Some(def) = world.catalog.part(&p.part_id) else {
            continue;
        };
        append_runtime_part_meshes(
            &mut geo.solid_vertices,
            Some(&mut geo.additive_vertices),
            p,
            def,
            rev,
            vessel_mat,
            MeshTint::Heat(heat_glow),
            p_ratio,
            anim_time_s,
        );
    }

    // 3. Reentry / Max-Q aerodynamic plasma bow shock glow around nose
    if world.aero_state.heat_flux_w_m2 > 18_000.0 {
        let intensity = ((world.aero_state.heat_flux_w_m2 / 250_000.0).clamp(0.0, 1.0)) as f32;
        let nose_pos = vessel_mat.transform_point3(Vec3::new(0.0, world.vessel.mass_props.top_extent_m as f32 + 0.3, 0.0));
        push_uv_sphere(
            &mut geo.additive_vertices,
            nose_pos,
            1.4 + intensity * 1.1,
            12,
            8,
            [1.0 * intensity, 0.36 * intensity, 0.08 * intensity, 1.0],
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
            append_runtime_part_meshes(solid, None, p, def, rev, mat, MeshTint::None, 0.0, 0.0);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn append_runtime_part_meshes(
    solid: &mut Vec<MeshVertex>,
    mut additive: Option<&mut Vec<MeshVertex>>,
    part: &RuntimePart,
    def: &PartDef,
    catalog_rev: u64,
    vessel_mat: Mat4,
    tint: MeshTint,
    pressure_ratio: f32,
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

        // Deployed parachute canopy rendering
        if part.parachute_deployed {
            let canopy_mat = part_mat * Mat4::from_translation(Vec3::new(0.0, 5.2, 0.0));
            push_frustum(
                solid,
                canopy_mat,
                0.25,
                3.4,
                2.2,
                16,
                [0.95, 0.42, 0.14, 0.05],
                [0.95, 0.95, 0.96, 0.05],
            );
        }

        // Animated pressure-expanding engine exhaust plume!
        if let Some(ref mut add_verts) = additive {
            if part.engine_active && part.current_throttle > 0.01 {
                if let Some((plume_col, core_col)) = extract_plume_colors(def) {
                    let thr = part.current_throttle as f32;
                    let vac_expand = 1.0 + (1.0 - pressure_ratio.clamp(0.0, 1.0)) * 2.2;
                    let flicker = 0.92 + 0.08 * (anim_time_s * 42.0 + k as f32 * 1.7).sin();
                    let r_nozzle = (def.dimensions.radius_bottom as f32).max(0.28);
                    let plume_len = (2.6 + r_nozzle * 5.8)
                        * (0.35 + 0.65 * thr)
                        * flicker
                        * (1.0 + 0.35 * (1.0 - pressure_ratio.clamp(0.0, 1.0)));
                    let plume_tip_r = r_nozzle * (0.45 + 0.95 * vac_expand);
                    let y_nozzle = -(def.dimensions.height as f32) * 0.5;

                    let outer_mat = part_mat * Mat4::from_translation(Vec3::new(0.0, y_nozzle - plume_len * 0.5, 0.0));
                    push_frustum(
                        add_verts,
                        outer_mat,
                        r_nozzle * 0.78,
                        plume_tip_r,
                        plume_len,
                        14,
                        [plume_col[0] * thr * 0.75, plume_col[1] * thr * 0.75, plume_col[2] * thr * 0.75, 1.0],
                        [plume_col[0] * thr * 0.15, plume_col[1] * thr * 0.15, plume_col[2] * thr * 0.15, 1.0],
                    );

                    let core_len = plume_len * 0.48;
                    let core_mat = part_mat * Mat4::from_translation(Vec3::new(0.0, y_nozzle - core_len * 0.5, 0.0));
                    push_frustum(
                        add_verts,
                        core_mat,
                        r_nozzle * 0.45,
                        r_nozzle * 0.12,
                        core_len,
                        10,
                        [core_col[0] * thr, core_col[1] * thr, core_col[2] * thr, 1.0],
                        [plume_col[0] * thr * 0.5, plume_col[1] * thr * 0.5, plume_col[2] * thr * 0.5, 1.0],
                    );
                }
            }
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
}
