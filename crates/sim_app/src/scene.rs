use crate::renderer::PlanetRenderParams;
use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec3};
use sim_core::{DebrisBody, OrbitPoint, RuntimePart, SimWorld, Vessel};
use sim_data::{GameCatalog, PartDef, PartModule, PartShape, ShapeKind, VesselBlueprint};
use std::f32::consts::TAU;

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

/// Build the 3D Hangar / VAB scene geometry (floor grid, lit blueprint rocket, CoM/CoP markers, selection ring).
pub fn build_hangar_scene(
    blueprint: &VesselBlueprint,
    catalog: &GameCatalog,
    selected_uid: Option<u64>,
    show_markers: bool,
    camera: &OrbitCamera,
    aspect: f32,
) -> SceneGeometry {
    let mut geo = SceneGeometry {
        clear_color: [0.09, 0.11, 0.15, 1.0],
        sun_dir: Vec3::new(0.55, 0.72, 0.42).normalize(),
        ..Default::default()
    };
    let (vp, eye) = camera.view_proj(aspect, 0.1, 400.0);
    geo.view_proj = vp;
    geo.camera_pos = eye;

    // Determine lowest part Y so the hangar floor sits right underneath the rocket
    let Ok(vessel) = Vessel::from_blueprint(blueprint, catalog) else {
        return geo;
    };
    let floor_y = (vessel.mass_props.bottom_extent_m as f32) - 0.15;

    // Hangar floor grid
    let half = 16;
    for i in -half..=half {
        let f = i as f32;
        let is_major = i % 4 == 0;
        let col = if i == 0 {
            [0.32, 0.48, 0.68, 0.9]
        } else if is_major {
            [0.24, 0.28, 0.35, 0.75]
        } else {
            [0.16, 0.19, 0.24, 0.55]
        };
        push_line(&mut geo.line_vertices, Vec3::new(f, floor_y, -half as f32), Vec3::new(f, floor_y, half as f32), col);
        push_line(&mut geo.line_vertices, Vec3::new(-half as f32, floor_y, f), Vec3::new(half as f32, floor_y, f), col);
    }

    // Launchpad gantry ring + VAB floor reference markers
    push_circle_xz(
        &mut geo.line_vertices,
        Vec3::new(0.0, floor_y + 0.02, 0.0),
        3.2,
        48,
        [0.88, 0.68, 0.22, 0.90],
    );
    push_circle_xz(
        &mut geo.line_vertices,
        Vec3::new(0.0, floor_y + 0.02, 0.0),
        5.8,
        64,
        [0.34, 0.56, 0.78, 0.55],
    );
    // Cardinal orientation ticks (N/E/S/W) around the VAB floor bay
    for &(dx, dz, col) in &[
        (1.0_f32, 0.0_f32, [0.92, 0.42, 0.28, 0.85]),
        (-1.0, 0.0, [0.46, 0.58, 0.74, 0.75]),
        (0.0, 1.0, [0.46, 0.58, 0.74, 0.75]),
        (0.0, -1.0, [0.36, 0.82, 0.52, 0.85]),
    ] {
        let a = Vec3::new(dx * 3.2, floor_y + 0.03, dz * 3.2);
        let b = Vec3::new(dx * 6.4, floor_y + 0.03, dz * 6.4);
        push_line(&mut geo.line_vertices, a, b, col);
    }

    // Render all parts of the blueprint
    for p in &vessel.parts {
        let Some(def) = catalog.part(&p.part_id) else {
            continue;
        };
        let is_sel = selected_uid == Some(p.uid);
        append_runtime_part_meshes(
            &mut geo.solid_vertices,
            None,
            p,
            def,
            Mat4::IDENTITY,
            is_sel,
            0.0,
            0.0,
            0.0,
        );
    }

    // CoM (gold sphere) & CoP (cyan sphere) engineering markers
    if show_markers {
        let com = vessel.mass_props.com_body.as_vec3();
        let cop = vessel.mass_props.cop_body.as_vec3();
        // Offset markers slightly along +X so they are visible cleanly outside/inside the fuselage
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
/// Coordinates, scale factor, sun direction, and altitude normalization match `build_flight_scene`
/// exactly so the photorealistic GLSL Earth, Rayleigh/Mie atmosphere, and starfield align seamlessly
/// with the Launchpad and spacecraft meshes.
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
/// Because `sim_core` holds planet-centered `f64` coordinates and we subtract `vessel.pos` in `f64`
/// before converting to `f32`, there is ZERO floating-point jitter at any altitude (0m to 100,000 km).
/// Note: The planet globe, Rayleigh/Mie atmosphere, and starfield are rendered on GPU via
/// `PlanetGfx` (`build_flight_planet_params`) to eliminate CPU z-fighting and achieve photorealistic Earth visuals.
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

    // Fallback clear color (overdrawn by GPU sky dome in `GlSceneRenderer::paint_with_planet`)
    let sky_t = (1.0 - (alt / (atmo_max * 0.92)).clamp(0.0, 1.0)).powf(1.85) as f32;
    let ac = body.atmo_color;
    let clear_color = [
        0.012 + ac[0] * 0.62 * sky_t,
        0.015 + ac[1] * 0.78 * sky_t,
        0.032 + ac[2] * 0.95 * sky_t,
        1.0,
    ];

    // Local tangent frame aligned with Up = local vertical so camera orbit feels natural like KSP!
    let up_d = world.vessel.pos.normalize_or(glam::DVec3::X);
    let east_d = glam::DVec3::Y.cross(up_d).normalize_or(glam::DVec3::NEG_Z);
    let north_d = up_d.cross(east_d).normalize_or(glam::DVec3::Y);
    // World-to-local-render rotation: columns of local-to-world are (east, up, -north)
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

    // 1. Launchpad deck, flame trench, blast deflector & umbilical tower (when within 40 km of pad)
    let (pad_pos_w, pad_up_w) = world.launchpad_world_pose();
    let pad_rel_w = pad_pos_w - world.vessel.pos;
    if pad_rel_w.length() < 40_000.0 {
        let pad_rel_l = (world_to_local * pad_rel_w).as_vec3();
        let pad_up_l = (world_to_local * pad_up_w).as_vec3().normalize();
        append_launchpad(&mut geo.solid_vertices, pad_rel_l, pad_up_l, anim_time_s);
    }

    // 4. Active spacecraft centered at floating origin (0, 0, 0)
    let vessel_rot_local = (glam::DQuat::from_mat3(&world_to_local) * world.vessel.rot).as_quat();
    let com_shift = -world.vessel.mass_props.com_body.as_vec3();
    let vessel_mat = Mat4::from_quat(vessel_rot_local) * Mat4::from_translation(com_shift);
    let heat_glow = ((world.aero_state.max_part_temp_k - 550.0) / 1400.0).clamp(0.0, 1.0) as f32;
    let p_ratio = world.last_atmo.pressure_ratio as f32;

    for p in &world.vessel.parts {
        let Some(def) = world.catalog.part(&p.part_id) else {
            continue;
        };
        append_runtime_part_meshes(
            &mut geo.solid_vertices,
            Some(&mut geo.additive_vertices),
            p,
            def,
            vessel_mat,
            false,
            p_ratio,
            heat_glow,
            anim_time_s,
        );
    }

    // Reentry / Max-Q aerodynamic plasma bow shock glow around nose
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

    // 5. Detached spent stage debris flying away physically!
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
/// Displays full planet + atmosphere shell + Moon + live Keplerian orbit curve + Ap/Pe/Vessel markers.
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

    // Dynamic near plane scaled by camera distance to preserve 24-bit depth precision at far zoom
    let r_km = (body.radius_m / KM) as f32;
    let near = (camera.distance * 0.02).clamp(10.0, (camera.distance - r_km * 1.15).max(10.0));
    let far = (camera.distance * 12.0).max(500_000.0);
    let (vp, eye) = camera.view_proj(aspect, near, far);
    geo.view_proj = vp;
    geo.camera_pos = eye;

    // Equatorial reference grid ring (planet globe, atmosphere & stars rendered by GPU PlanetGfx)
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
        // Draw lunar orbit circle
        push_circle_xz(&mut geo.line_vertices, Vec3::ZERO, mp.length(), 128, [0.42, 0.45, 0.52, 0.45]);
    }

    // Exact analytical Keplerian trajectory line
    append_orbit_curve(&mut geo.line_vertices, &world.orbit_points, KM, [0.22, 0.82, 1.0, 1.0]);

    // Vessel marker (bright lime diamond/sphere)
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
    // Compute average part y so debris renders centered on its CoM
    let mean_y = if debris.parts.is_empty() {
        0.0
    } else {
        debris.parts.iter().map(|p| p.vessel_pos.y as f32).sum::<f32>() / (debris.parts.len() as f32)
    };
    let mat = Mat4::from_translation(rel_l) * Mat4::from_quat(rot_l) * Mat4::from_translation(Vec3::new(0.0, -mean_y, 0.0));
    for p in &debris.parts {
        if let Some(def) = catalog.part(&p.part_id) {
            append_runtime_part_meshes(solid, None, p, def, mat, false, 0.0, 0.0, 0.0);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn append_runtime_part_meshes(
    solid: &mut Vec<MeshVertex>,
    mut additive: Option<&mut Vec<MeshVertex>>,
    part: &RuntimePart,
    def: &PartDef,
    vessel_mat: Mat4,
    selected: bool,
    pressure_ratio: f32,
    heat_glow: f32,
    anim_time_s: f32,
) {
    let sym = part.symmetry_count.max(1) as usize;
    let base_pos = part.vessel_pos.as_vec3();
    let radial_r = (base_pos.x * base_pos.x + base_pos.z * base_pos.z).sqrt();
    let base_angle = base_pos.z.atan2(base_pos.x);

    let mut primary_col = def.color_rgb;
    let accent_col = def.accent_rgb;
    if selected {
        primary_col = [
            (primary_col[0] * 0.55 + 0.45).min(1.0),
            (primary_col[1] * 0.65 + 0.35).min(1.0),
            (primary_col[2] * 0.45 + 0.15).min(1.0),
        ];
    } else if heat_glow > 0.02 {
        primary_col = [
            (primary_col[0] + heat_glow * 0.75).min(1.0),
            (primary_col[1] * (1.0 - heat_glow * 0.4) + heat_glow * 0.25).min(1.0),
            (primary_col[2] * (1.0 - heat_glow * 0.7)).min(1.0),
        ];
    }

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

        append_part_shape(solid, &def.dimensions, part_mat, primary_col, accent_col);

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
                    let plume_len = (2.6 + r_nozzle * 5.8) * (0.35 + 0.65 * thr) * flicker * (1.0 + 0.35 * (1.0 - pressure_ratio.clamp(0.0, 1.0)));
                    let plume_tip_r = r_nozzle * (0.45 + 0.95 * vac_expand);
                    let y_nozzle = -(def.dimensions.height as f32) * 0.5;

                    // Outer luminous plume bell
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

                    // White-hot Mach diamond inner core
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

fn append_part_shape(
    verts: &mut Vec<MeshVertex>,
    shape: &PartShape,
    mat: Mat4,
    primary: [f32; 3],
    accent: [f32; 3],
) {
    let rt = shape.radius_top as f32;
    let rb = shape.radius_bottom as f32;
    let h = shape.height as f32;
    let p_col = [primary[0], primary[1], primary[2], 0.0];
    let a_col = [accent[0], accent[1], accent[2], 0.0];

    match shape.kind {
        ShapeKind::Cylinder => {
            // Main body cylinder + crisp metallic accent stripe bands top & bottom
            push_frustum(verts, mat, rt, rb, h, 20, p_col, p_col);
            let band_h = (h * 0.10).clamp(0.08, 0.35);
            let top_band = mat * Mat4::from_translation(Vec3::new(0.0, h * 0.5 - band_h * 0.6, 0.0));
            push_frustum(verts, top_band, rt * 1.015, rt * 1.015, band_h, 20, a_col, a_col);
            let bot_band = mat * Mat4::from_translation(Vec3::new(0.0, -h * 0.5 + band_h * 0.6, 0.0));
            push_frustum(verts, bot_band, rb * 1.015, rb * 1.015, band_h, 20, a_col, a_col);
        }
        ShapeKind::Cone => {
            push_frustum(verts, mat, rt.max(0.015), rb, h, 20, a_col, p_col);
        }
        ShapeKind::Frustum => {
            push_frustum(verts, mat, rt, rb, h, 20, p_col, a_col);
        }
        ShapeKind::Fin => {
            // Swept delta fin extending radially along +X
            let thick = 0.06_f32;
            let span_bot = rb.max(0.25);
            let span_top = rt.max(0.08);
            let hh = h * 0.5;
            // 6 vertices of swept prism
            let p0 = Vec3::new(0.0, hh, thick);
            let p1 = Vec3::new(span_top, hh * 0.35, thick);
            let p2 = Vec3::new(span_bot, -hh, thick);
            let p3 = Vec3::new(0.0, -hh, thick);

            let q0 = Vec3::new(0.0, hh, -thick);
            let q1 = Vec3::new(span_top, hh * 0.35, -thick);
            let q2 = Vec3::new(span_bot, -hh, -thick);
            let q3 = Vec3::new(0.0, -hh, -thick);

            // Front (+Z) and back (-Z) faces
            push_quad(verts, mat, p0, p3, p2, p1, p_col);
            push_quad(verts, mat, q0, q1, q2, q3, p_col);
            // Leading edge & trailing edge (accent color)
            push_quad(verts, mat, p0, p1, q1, q0, a_col);
            push_quad(verts, mat, p1, p2, q2, q1, a_col);
            push_quad(verts, mat, p2, p3, q3, q2, a_col);
        }
    }
}

fn append_launchpad(verts: &mut Vec<MeshVertex>, pad_pos: Vec3, pad_up: Vec3, anim_time_s: f32) {
    let up = pad_up.normalize_or(Vec3::Y);
    let rot = glam::Quat::from_rotation_arc(Vec3::Y, up);
    let base_mat = Mat4::from_translation(pad_pos) * Mat4::from_quat(rot);

    // Concrete octagonal pad apron with raised perimeter blast wall
    let apron = base_mat * Mat4::from_translation(Vec3::new(0.0, -1.3, 0.0));
    push_frustum(
        verts,
        apron,
        15.5,
        18.5,
        2.6,
        12,
        [0.42, 0.44, 0.46, 0.0],
        [0.32, 0.34, 0.37, 0.0],
    );

    // Flame trench walls & sloped concrete exhaust blast deflector under the launch mount
    let trench_col = [0.22, 0.24, 0.27, 0.0];
    let deflector_col = [0.36, 0.34, 0.32, 0.0];
    // Left & right flame trench cheek walls along +X / -X
    for side in [-1.0_f32, 1.0] {
        let wall_mat = base_mat * Mat4::from_translation(Vec3::new(0.0, -0.55, side * 3.4));
        push_box(verts, wall_mat, Vec3::new(13.0, 1.3, 1.1), trench_col);
    }
    // Dual-slope V-shaped blast deflector wedge beneath rocket nozzle
    let left_ramp = base_mat
        * Mat4::from_translation(Vec3::new(-2.4, -0.85, 0.0))
        * Mat4::from_rotation_z(0.32);
    push_box(verts, left_ramp, Vec3::new(5.4, 0.45, 5.2), deflector_col);
    let right_ramp = base_mat
        * Mat4::from_translation(Vec3::new(2.4, -0.85, 0.0))
        * Mat4::from_rotation_z(-0.32);
    push_box(verts, right_ramp, Vec3::new(5.4, 0.45, 5.2), deflector_col);

    // Steel launch table + 4 hold-down clamp pedestals
    let table = base_mat * Mat4::from_translation(Vec3::new(0.0, -0.18, 0.0));
    push_frustum(
        verts,
        table,
        4.9,
        5.5,
        0.55,
        8,
        [0.28, 0.30, 0.34, 0.0],
        [0.21, 0.23, 0.27, 0.0],
    );
    for k in 0..4 {
        let a = (k as f32) * std::f32::consts::FRAC_PI_2 + std::f32::consts::FRAC_PI_4;
        let clamp_mat = base_mat
            * Mat4::from_translation(Vec3::new(a.cos() * 3.4, 0.55, a.sin() * 3.4))
            * Mat4::from_rotation_y(-a);
        push_box(
            verts,
            clamp_mat,
            Vec3::new(0.85, 1.15, 0.65),
            [0.72, 0.54, 0.14, 0.0],
        );
    }

    // Red-and-white segmented umbilical service tower standing beside the rocket
    let tower_levels = 5;
    let level_h = 4.6_f32;
    for lvl in 0..tower_levels {
        let y = 2.3 + (lvl as f32) * level_h;
        let col = if lvl % 2 == 0 {
            [0.78, 0.24, 0.18, 0.0]
        } else {
            [0.86, 0.87, 0.90, 0.0]
        };
        let t_mat = base_mat * Mat4::from_translation(Vec3::new(-7.8, y, 0.0));
        push_frustum(verts, t_mat, 1.55, 1.65, level_h, 4, col, col);
    }

    // Upper & lower umbilical swing arms reaching toward the launch vehicle
    for &(arm_y, arm_len, arm_r) in &[(10.5_f32, 5.8_f32, 0.28_f32), (16.8, 5.4, 0.32)] {
        let arm = base_mat
            * Mat4::from_translation(Vec3::new(-7.8 + arm_len * 0.5 + 1.1, arm_y, 0.0))
            * Mat4::from_rotation_z(std::f32::consts::FRAC_PI_2);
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

    // Lightning arrestor mast + blinking aviation warning beacons (tower top & pad perimeter)
    let mast = base_mat * Mat4::from_translation(Vec3::new(-7.8, 25.0, 0.0));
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

    let tower_top_pos = base_mat.transform_point3(Vec3::new(-7.8, 27.2, 0.0));
    push_uv_sphere(verts, tower_top_pos, 0.42, 8, 6, red_beacon);

    // 4 perimeter lightning/warning pylons with glowing amber warning beacons
    for k in 0..4 {
        let a = (k as f32) * std::f32::consts::FRAC_PI_2 + 0.35;
        let px = a.cos() * 14.2;
        let pz = a.sin() * 14.2;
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

    // +Z, -Z, +X, -X, +Y, -Y faces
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

        // Side quad
        verts.push(MeshVertex { pos: t0.to_array(), normal: n0.to_array(), color: top_col });
        verts.push(MeshVertex { pos: b0.to_array(), normal: n0.to_array(), color: bot_col });
        verts.push(MeshVertex { pos: b1.to_array(), normal: n1.to_array(), color: bot_col });

        verts.push(MeshVertex { pos: t0.to_array(), normal: n0.to_array(), color: top_col });
        verts.push(MeshVertex { pos: b1.to_array(), normal: n1.to_array(), color: bot_col });
        verts.push(MeshVertex { pos: t1.to_array(), normal: n1.to_array(), color: top_col });

        // Top & bottom caps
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
