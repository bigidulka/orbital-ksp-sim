#[path = "part_meshes.rs"]
#[allow(dead_code)]
pub mod part_meshes;

use self::part_meshes::{
    get_or_build_scaled_part_mesh, pack_mat_alpha, scaled_part_mesh_key, stamp_cached_mesh,
    MeshTint, EVA_ASTRONAUT_FEET_Y, EVA_ASTRONAUT_MESH_ID, EVA_ASTRONAUT_MESH_REV, MAT_ALUMINUM,
    MAT_CONCRETE, MAT_EMISSIVE_LAMP, MAT_SOLAR_GLASS, MAT_STAINLESS, MAT_TOWER_STEEL,
    MAT_WHITE_PAINT,
};
use crate::fx_solver::{
    append_mach_shock_cones, compute_plume_expansion, emit_physical_mach_cone, MachShoulderInput,
    NozzleInput, StatefulFxSolver, SurfaceContext,
};
use crate::instanced_gfx::{
    build_instanced_batches_into, PartInstanceBatch, PartInstanceGpu, PlasmaRenderParams,
    SCATTER_MESH_ICE_ID, SCATTER_MESH_REV, SCATTER_MESH_ROCK_ID,
};
use crate::particles_gfx::{
    generate_ascent_cloud_particles, generate_explosion_particles,
    generate_launchpad_smoke_particles, SoftParticle,
};
use crate::quadtree_planet::{
    build_quadtree_surface_mesh_and_scatters, PlanetSurfaceVertex,
};
use crate::renderer::planet_gfx::{NeighborBodyRender, set_atlas_source, surface_key};
use crate::renderer::PlanetRenderParams;
use bytemuck::{Pod, Zeroable};
use glam::{DVec3, Mat4, Vec3};
use sim_core::{DebrisBody, OrbitPoint, RuntimePart, SimWorld, Vessel};
use sim_data::{
    AttachMode, BodyDef, GameCatalog, PartCategory, PartDef, PartModule, VesselBlueprint,
};
use std::borrow::Cow;
use std::collections::HashMap;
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
#[derive(Debug, Clone)]
pub struct SceneGeometry {
    pub solid_vertices: Vec<MeshVertex>,
    pub instanced_batches: Vec<PartInstanceBatch>,
    pub additive_vertices: Vec<MeshVertex>,
    pub line_vertices: Vec<LineVertex>,
    pub particles: Vec<SoftParticle>,
    pub quadtree_surface_verts: Vec<PlanetSurfaceVertex>,
    pub quadtree_surface_indices: Vec<u32>,
    pub quadtree_active: bool,
    /// Planets & moons hanging in the flight sky, sorted far-to-near.
    pub neighbor_bodies: Vec<NeighborBodyRender>,
    pub clear_color: [f32; 4],
    pub sun_dir: Vec3,
    pub view_proj: Mat4,
    pub camera_pos: Vec3,
    pub near_plane: f32,
    pub far_plane: f32,
    pub engine_light_pos: Vec3,
    pub engine_light_col: Vec3,
    pub plasma_params: PlasmaRenderParams,
    pub planet_bounce: Vec3,
    pub sun_vis: f32,
    pub detail_origin: Vec3,
    pub engine_throttle: f32,
    pub spot_pos: [Vec3; 4],
    pub spot_dir: [Vec3; 4],
    pub spot_color: Vec3,
    pub spot_count: i32,
}

impl Default for SceneGeometry {
    fn default() -> Self {
        Self {
            solid_vertices: Vec::new(),
            instanced_batches: Vec::new(),
            additive_vertices: Vec::new(),
            line_vertices: Vec::new(),
            particles: Vec::new(),
            quadtree_surface_verts: Vec::new(),
            quadtree_surface_indices: Vec::new(),
            quadtree_active: false,
            neighbor_bodies: Vec::new(),
            clear_color: [0.0, 0.0, 0.0, 1.0],
            sun_dir: Vec3::new(0.75, 0.35, 0.56).normalize(),
            view_proj: Mat4::IDENTITY,
            camera_pos: Vec3::ZERO,
            near_plane: 0.1,
            far_plane: 1000.0,
            engine_light_pos: Vec3::ZERO,
            engine_light_col: Vec3::ZERO,
            plasma_params: PlasmaRenderParams::default(),
            planet_bounce: Vec3::new(0.24, 0.54, 0.96),
            sun_vis: 1.0,
            detail_origin: Vec3::ZERO,
            engine_throttle: 0.0,
            spot_pos: [Vec3::ZERO; 4],
            spot_dir: [Vec3::NEG_Y; 4],
            spot_color: Vec3::ZERO,
            spot_count: 0,
        }
    }
}

impl SceneGeometry {
    /// Reset all geometry buffers in-place while retaining allocated `Vec` capacities across frames.
    pub fn clear(&mut self) {
        self.solid_vertices.clear();
        for batch in &mut self.instanced_batches {
            batch.instances.clear();
        }
        self.additive_vertices.clear();
        self.line_vertices.clear();
        self.particles.clear();
        self.quadtree_surface_verts.clear();
        self.quadtree_surface_indices.clear();
        self.quadtree_active = false;
        self.neighbor_bodies.clear();
        self.clear_color = [0.0, 0.0, 0.0, 1.0];
        self.sun_dir = Vec3::new(0.75, 0.35, 0.56).normalize();
        self.view_proj = Mat4::IDENTITY;
        self.camera_pos = Vec3::ZERO;
        self.near_plane = 0.1;
        self.far_plane = 1000.0;
        self.engine_light_pos = Vec3::ZERO;
        self.engine_light_col = Vec3::ZERO;
        self.plasma_params = PlasmaRenderParams::default();
        self.planet_bounce = Vec3::new(0.24, 0.54, 0.96);
        self.sun_vis = 1.0;
        self.detail_origin = Vec3::ZERO;
        self.engine_throttle = 0.0;
        self.spot_pos = [Vec3::ZERO; 4];
        self.spot_dir = [Vec3::NEG_Y; 4];
        self.spot_color = Vec3::ZERO;
        self.spot_count = 0;
    }
}

/// Live 3D placement ghost preview descriptor for interactive KSP 1-style VAB snapping.
#[derive(Debug, Clone)]
pub struct VabGhostPreview {
    /// Catalog part id, or a `scaled_part_mesh_key` to preview a resized tank.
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
            distance: 22.0,
            target: Vec3::new(0.0, -5.2, 0.0),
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

/// One GPU instance waiting to be batched: `(mesh key, mesh revision, transform + tint)`.
type InstItem<'a> = (Cow<'a, str>, u64, PartInstanceGpu);

/// GPU mesh key of a placed part: its borrowed catalog id, or an owned `scaled_part_mesh_key` once
/// the tank has been resized.
fn part_mesh_key(part: &RuntimePart) -> Cow<'_, str> {
    let (r, h) = (part.radius_scale as f32, part.height_scale as f32);
    if (r - 1.0).abs() > 1e-3 || (h - 1.0).abs() > 1e-3 {
        Cow::Owned(scaled_part_mesh_key(&part.part_id, r, h))
    } else {
        Cow::Borrowed(&part.part_id)
    }
}

/// Split a `scaled_part_mesh_key` (`"tank@r125h080"`) into `(part_id, radius_scale, height_scale)`.
pub fn parse_scaled_part_mesh_key(key: &str) -> Option<(&str, f32, f32)> {
    let percent = |digits: &str| -> Option<f32> {
        let is_percent = digits.len() == 3 && digits.bytes().all(|b| b.is_ascii_digit());
        is_percent.then(|| digits.parse::<u16>().ok()).flatten().map(|v| f32::from(v) / 100.0)
    };
    let (part_id, scale) = key.rsplit_once('@')?;
    let (r, h) = scale.strip_prefix('r')?.split_once('h')?;
    Some((part_id, percent(r)?, percent(h)?))
}

/// Resolve a plain or scaled GPU mesh key to `(part definition, radius_scale, height_scale)`.
/// Only tanks are procedural, so a stray scale on any other part is ignored like in `sim_core`.
pub fn resolve_part_mesh_key<'c>(catalog: &'c GameCatalog, key: &str) -> Option<(&'c PartDef, f32, f32)> {
    if let Some(def) = catalog.part(key) {
        return Some((def, 1.0, 1.0));
    }
    let (part_id, r, h) = parse_scaled_part_mesh_key(key)?;
    let def = catalog.part(part_id)?;
    Some(if def.category == PartCategory::Tank { (def, r, h) } else { (def, 1.0, 1.0) })
}

/// Group `items` into per-mesh draw batches, reusing the slots already in `batches`.
fn flush_instanced_items(items: &[InstItem<'_>], batches: &mut Vec<PartInstanceBatch>) {
    build_instanced_batches_into(
        items.iter().map(|(key, rev, instance)| (key.as_ref(), *rev, *instance)),
        batches,
    );
    // Every step of a tank resize slider has its own key: don't keep the abandoned ones around
    batches.retain(|b| !b.instances.is_empty() || parse_scaled_part_mesh_key(&b.part_id).is_none());
}

/// Is this vessel a lone EVA suit (flown as a single command part by `sim_core`)?
fn is_eva_astronaut(vessel: &Vessel) -> bool {
    let [part] = vessel.parts.as_slice() else {
        return false;
    };
    vessel.name.starts_with("EVA Astronaut")
        || (vessel.name.contains("EVA") && part.part_id == "probe_octo")
}

/// EMU suit instance for an EVA vessel, with the boot soles on the plane where `sim_core` rests the
/// vessel on the ground: never closer than 0.5 m below its centre of mass, however flat the part is.
fn eva_astronaut_instance(vessel: &Vessel, vessel_mat: Mat4, tint_rgba: [f32; 4]) -> InstItem<'static> {
    let com_y = vessel.mass_props.com_body.y;
    let soles_y = (com_y - (com_y - vessel.mass_props.bottom_extent_m).max(0.5)) as f32;
    let model =
        vessel_mat * Mat4::from_translation(Vec3::new(0.0, soles_y - EVA_ASTRONAUT_FEET_Y, 0.0));
    (
        Cow::Borrowed(EVA_ASTRONAUT_MESH_ID),
        EVA_ASTRONAUT_MESH_REV,
        PartInstanceGpu::with_tint(model, tint_rgba),
    )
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

/// Build the upgraded KSP-grade 3D Hangar / VAB scene (allocating a fresh `SceneGeometry`).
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
    let mut geo = SceneGeometry::default();
    let vessel_opt = Vessel::from_blueprint(blueprint, catalog).ok();
    build_hangar_scene_v2_into(
        vessel_opt.as_ref(),
        catalog,
        selected_uid,
        hovered_uid,
        ghost,
        open_nodes,
        show_com_cop,
        camera,
        aspect,
        &mut geo,
    );
    geo
}

/// Render a list of `(part_id, world_pos, rot_quat, symmetry_count)` entries as glowing translucent
/// VAB hologram ghosts (supports live WASD/QE 3D part rotation for held parts & subtrees!).
/// A resized tank is drawn at its true size when its `part_id` is a `scaled_part_mesh_key`.
pub fn append_vab_floating_ghost_transforms(
    geo: &mut SceneGeometry,
    catalog: &GameCatalog,
    parts: &[(String, Vec3, glam::Quat, u8)],
    valid: bool,
    hovered: bool,
) {
    let rev = catalog.revision;
    let ghost_tint = MeshTint::Ghost { valid };
    let ghost_add_col = if hovered {
        [0.24, 0.72, 0.92, 1.0]
    } else if valid {
        [0.14, 0.65, 0.28, 1.0]
    } else {
        [0.62, 0.16, 0.14, 1.0]
    };

    // Symmetry pivot:
    // - Multi-part detached/parked subtree: `parts[0]` is the subtree root at `parked.world_pos`
    //   (or `cursor_plane_pos`). Rotating radial symmetry children around the subtree root keeps
    //   symmetric fins/boosters tightly clustered around the parked ghost instead of scattering
    //   across the VAB floor around world origin `(0, 0, 0)`!
    // - Single snapped part (`valid == true`, `parts.len() == 1`): mirror radially around the
    //   assembly centerline `(0, y, 0)` so snapped radial placement previews all clones on the rocket.
    // - Single free-floating unsnapped part (`valid == false`, `parts.len() == 1`): pivot around
    //   the held part itself (or single ghost when offset is zero).
    let subtree_pivot = if parts.len() > 1 || !valid {
        parts.first().map(|(_, p, _, _)| *p).unwrap_or(Vec3::ZERO)
    } else {
        Vec3::ZERO
    };

    for (part_id, base_pos, rot_q, sym_u8) in parts {
        let Some((def, r_scale, h_scale)) = resolve_part_mesh_key(catalog, part_id) else {
            continue;
        };
        let sym = (*sym_u8).max(1) as usize;
        let rel = *base_pos - subtree_pivot;
        let radial_r = (rel.x * rel.x + rel.z * rel.z).sqrt();
        let base_angle = rel.z.atan2(rel.x);
        let cached = get_or_build_scaled_part_mesh(def, rev, r_scale, h_scale);

        for k in 0..sym {
            let delta_angle = if sym > 1 {
                TAU * (k as f32) / (sym as f32)
            } else {
                0.0
            };
            let angle = if sym > 1 {
                base_angle + delta_angle
            } else {
                0.0
            };
            let pos = if sym > 1 && radial_r > 1e-3 {
                Vec3::new(
                    subtree_pivot.x + radial_r * angle.cos(),
                    base_pos.y,
                    subtree_pivot.z + radial_r * angle.sin(),
                )
            } else {
                *base_pos
            };
            let yaw_rot = if sym > 1 && radial_r > 1e-3 {
                -angle
            } else {
                -delta_angle
            };
            let part_mat = Mat4::from_translation(pos)
                * Mat4::from_rotation_y(yaw_rot)
                * Mat4::from_quat(*rot_q);
            stamp_cached_mesh(&mut geo.solid_vertices, &cached, part_mat, ghost_tint);
            for v in &cached.vertices {
                let wp = part_mat.transform_point3(Vec3::from_array(v.pos));
                let wn = (glam::Mat3::from_mat4(part_mat) * Vec3::from_array(v.normal))
                    .normalize_or(Vec3::Y);
                geo.additive_vertices.push(MeshVertex {
                    pos: wp.to_array(),
                    normal: wn.to_array(),
                    color: ghost_add_col,
                });
            }
        }
    }
}

/// Render a list of `(part_id, world_pos, symmetry_count)` entries as glowing translucent VAB
/// hologram ghosts (used for free-floating held subtrees AND parked mid-air KSP 1 ghost assemblies!).
#[allow(dead_code)]
pub fn append_vab_floating_ghost_parts(
    geo: &mut SceneGeometry,
    catalog: &GameCatalog,
    parts: &[(String, Vec3, u8)],
    valid: bool,
    hovered: bool,
) {
    let lifted: Vec<(String, Vec3, glam::Quat, u8)> = parts
        .iter()
        .map(|(id, p, s)| (id.clone(), *p, glam::Quat::IDENTITY, *s))
        .collect();
    append_vab_floating_ghost_transforms(geo, catalog, &lifted, valid, hovered);
}

/// Render planted surface mission flags (`sim_core::SurfaceFlag`) on the current celestial body.
pub fn append_surface_flags(
    geo: &mut SceneGeometry,
    world: &SimWorld,
    flags: &[sim_core::SurfaceFlag],
) {
    if flags.is_empty() {
        return;
    }
    let body = world.body();
    let up_d = world.vessel.pos.normalize_or(glam::DVec3::X);
    let east_d = glam::DVec3::Y.cross(up_d).normalize_or(glam::DVec3::NEG_Z);
    let north_d = up_d.cross(east_d).normalize_or(glam::DVec3::Y);
    let world_to_local = glam::DMat3::from_cols(east_d, up_d, -north_d).transpose();
    let planet_rot = glam::DQuat::from_rotation_y(world.planet_rotation_rad());

    for f in flags {
        if f.body_id != world.body_id {
            continue;
        }
        let dir_bf = glam::DVec3::from_array(f.body_fixed_dir).normalize_or(glam::DVec3::X);
        let dir_w = planet_rot * dir_bf;
        let flag_w = dir_w * (body.radius_m + f.altitude_m);
        let rel_w = flag_w - world.vessel.pos;
        if rel_w.length_squared() > 25_000.0 * 25_000.0 {
            continue;
        }
        let base = (world_to_local * rel_w).as_vec3();
        let up = (world_to_local * dir_w).as_vec3().normalize_or(Vec3::Y);
        let q = glam::Quat::from_rotation_arc(Vec3::Y, up);
        let m = Mat4::from_translation(base) * Mat4::from_quat(q);
        // Metallic flagpole + aerospace banner
        push_frustum(
            &mut geo.solid_vertices,
            m * Mat4::from_translation(Vec3::new(0.0, 1.35, 0.0)),
            0.035,
            0.045,
            2.7,
            8,
            [0.86, 0.88, 0.92, 0.0],
            [0.64, 0.68, 0.74, 0.0],
        );
        push_box(
            &mut geo.solid_vertices,
            m * Mat4::from_translation(Vec3::new(0.62, 2.28, 0.0)),
            Vec3::new(1.22, 0.72, 0.05),
            [0.14, 0.44, 0.88, 0.25],
        );
        push_box(
            &mut geo.solid_vertices,
            m * Mat4::from_translation(Vec3::new(0.62, 2.28, 0.0)),
            Vec3::new(0.42, 0.42, 0.07),
            [0.98, 0.76, 0.18, 0.35],
        );
    }
}

/// Zero-allocation VAB scene builder writing directly into a reusable `SceneGeometry` buffer,
/// routing all rocket parts through GPU instancing (`geo.instanced_batches`) and using a cached `&Vessel`.
#[allow(clippy::too_many_arguments)]
pub fn build_hangar_scene_v2_into(
    vessel_opt: Option<&Vessel>,
    catalog: &GameCatalog,
    selected_uid: Option<u64>,
    hovered_uid: Option<u64>,
    ghost: Option<&VabGhostPreview>,
    open_nodes: &[(u64, AttachMode, Vec3)],
    show_com_cop: bool,
    camera: &OrbitCamera,
    aspect: f32,
    geo: &mut SceneGeometry,
) {
    geo.clear();
    // Bright industrial VAB daylight-bay atmosphere for crisp silhouette contrast behind rockets
    geo.clear_color = [0.22, 0.25, 0.30, 1.0];
    geo.sun_dir = Vec3::new(0.58, 0.78, 0.44).normalize();
    let (vp, eye) = camera.view_proj(aspect, 0.1, 400.0);
    geo.view_proj = vp;
    geo.camera_pos = eye;
    geo.near_plane = 0.1;
    geo.far_plane = 400.0;
    geo.planet_bounce = Vec3::new(0.42, 0.46, 0.54);
    geo.sun_vis = 1.0;
    geo.detail_origin = Vec3::ZERO;
    geo.engine_throttle = 0.0;

    let Some(vessel) = vessel_opt else {
        return;
    };
    // Fixed VAB concrete floor height (KSP 1-style stationary assembly bay!):
    // Never jump the floor up to the pod when detaching lower stages; only sink lower if a
    // super-heavy tall rocket extends below the default -14 m deck!
    let floor_y = ((vessel.mass_props.bottom_extent_m as f32) - 0.15).min(-14.0);
    let top_y = (vessel.mass_props.top_extent_m as f32).max(16.0);
    let bay_height = (top_y - floor_y + 16.0).clamp(34.0, 64.0);
    let rocket_mid_y = 0.5 * (vessel.mass_props.bottom_extent_m + vessel.mass_props.top_extent_m) as f32;
    let studio_aim = Vec3::new(0.0, rocket_mid_y, 0.0);
    let catwalk_light_y = (floor_y + 23.2).min(floor_y + bay_height - 3.5);
    let vab_spot_positions = [
        Vec3::new(-20.4, catwalk_light_y, -12.0),
        Vec3::new(20.4, catwalk_light_y, -12.0),
        Vec3::new(-20.4, catwalk_light_y, 12.0),
        Vec3::new(20.4, catwalk_light_y, 12.0),
    ];
    for (i, &sp) in vab_spot_positions.iter().enumerate() {
        geo.spot_pos[i] = sp;
        geo.spot_dir[i] = (studio_aim - sp).normalize_or(Vec3::NEG_Y);
    }
    geo.spot_color = Vec3::new(1.5, 1.55, 1.65);
    geo.spot_count = 4;

    // 1. Industrial VAB interior (concrete deck, yellow assembly circle, walkways, perimeter trusses & catwalks)
    append_vab_interior(&mut geo.solid_vertices, &mut geo.line_vertices, floor_y, bay_height);

    // 2. Render all placed parts via GPU instancing (`geo.instanced_batches`) with GPU selection/hover tints
    let rev = catalog.revision;
    let mut inst_items: Vec<InstItem> = Vec::with_capacity(vessel.parts.len() * 2);
    for p in &vessel.parts {
        let Some(def) = catalog.part(&p.part_id) else {
            continue;
        };
        let tint_rgba = if selected_uid == Some(p.uid) {
            PartInstanceGpu::pack_selected_tint()
        } else if hovered_uid == Some(p.uid) {
            PartInstanceGpu::pack_hovered_tint()
        } else {
            [0.0, 0.0, 0.0, 0.0]
        };
        append_runtime_part_instanced(
            &mut inst_items,
            &mut geo.solid_vertices,
            None,
            None,
            p,
            def,
            rev,
            Mat4::IDENTITY,
            tint_rgba,
            0.0,
            Vec3::ZERO,
            0.0,
            true,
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
        if let Some((def, r_scale, h_scale)) = resolve_part_mesh_key(catalog, &g.part_id) {
            let parent_pos = vessel
                .parts
                .iter()
                .find(|p| p.uid == g.parent_uid)
                .map(|p| p.vessel_pos.as_vec3())
                .unwrap_or(Vec3::ZERO);
            let base_pos = parent_pos
                + Vec3::new(
                    g.local_offset[0] as f32,
                    g.local_offset[1] as f32,
                    g.local_offset[2] as f32,
                );
            let sym = g.symmetry_count.max(1) as usize;
            let radial_r = (base_pos.x * base_pos.x + base_pos.z * base_pos.z).sqrt();
            let base_angle = base_pos.z.atan2(base_pos.x);
            let cached = get_or_build_scaled_part_mesh(def, rev, r_scale, h_scale);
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
                    let wn = (glam::Mat3::from_mat4(part_mat) * Vec3::from_array(v.normal))
                        .normalize_or(Vec3::Y);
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
            let snap_r = (def.dimensions.max_radius() as f32 * r_scale).max(0.4) * 1.15;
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

    flush_instanced_items(&inst_items, &mut geo.instanced_batches);

    // 5. CoM (gold sphere) & CoP (cyan sphere) engineering markers
    if show_com_cop {
        let com = vessel.mass_props.com_body.as_vec3();
        let cop = vessel.mass_props.cop_body.as_vec3();
        push_uv_sphere(&mut geo.solid_vertices, com, 0.34, 12, 8, [1.0, 0.82, 0.12, 0.85]);
        push_line(
            &mut geo.line_vertices,
            com - Vec3::X * 2.4,
            com + Vec3::X * 2.4,
            [1.0, 0.82, 0.12, 1.0],
        );
        push_line(
            &mut geo.line_vertices,
            com - Vec3::Z * 2.4,
            com + Vec3::Z * 2.4,
            [1.0, 0.82, 0.12, 1.0],
        );

        push_uv_sphere(&mut geo.solid_vertices, cop, 0.30, 12, 8, [0.18, 0.85, 1.0, 0.85]);
        push_line(
            &mut geo.line_vertices,
            cop - Vec3::X * 2.0,
            cop + Vec3::X * 2.0,
            [0.18, 0.85, 1.0, 1.0],
        );
        push_line(
            &mut geo.line_vertices,
            cop - Vec3::Z * 2.0,
            cop + Vec3::Z * 2.0,
            [0.18, 0.85, 1.0, 1.0],
        );
    }
}

/// Compute dynamic Planetshine IBL hemisphere bounce color for any celestial body.
pub fn planet_bounce_color(body: &BodyDef) -> Vec3 {
    match body.id.as_str() {
        "terran" | "thalassa" => Vec3::new(0.24, 0.54, 0.96),
        "ares" => Vec3::new(0.72, 0.36, 0.18),
        "cythera" => Vec3::new(0.82, 0.64, 0.34),
        "jovian" => Vec3::new(0.78, 0.64, 0.42),
        "selene" => Vec3::new(0.24, 0.25, 0.27),
        "glacies" | "cryon" => Vec3::new(0.55, 0.72, 0.88),
        "pyros" => Vec3::new(0.58, 0.34, 0.24),
        "deimos" => Vec3::new(0.26, 0.24, 0.22),
        _ => Vec3::new(
            body.surface_color[0].clamp(0.10, 0.95),
            body.surface_color[1].clamp(0.10, 0.95),
            body.surface_color[2].clamp(0.10, 0.95),
        ),
    }
}

/// Compute scaled planet center, scaled radius, and required flight `far_plane` so massive bodies
/// and planetary rings (`Jovian` rings extend to `2.30 * R`, outer quad `2.35 * R`) remain strictly
/// inside the view frustum at all orbital altitudes (1,500 km, 4,500 km, 14,000 km, 40,000 km+).
fn flight_planet_scale_and_far(
    dist_to_center: f32,
    body_radius_m: f32,
    has_rings: bool,
) -> (f32, f32, f32) {
    let max_center_dist = if has_rings { 700_000.0_f32 } else { 850_000.0_f32 };
    // CDLOD emits vertices in real metres, including its horizon and shadow receivers.
    let scale_down = if dist_to_center > max_center_dist && dist_to_center >= body_radius_m * 1.45 {
        max_center_dist / dist_to_center
    } else {
        1.0
    };
    let p_rad = body_radius_m * scale_down;
    let p_dist = dist_to_center * scale_down;
    let ring_reach = if has_rings {
        p_dist + p_rad * 2.55
    } else {
        p_dist + p_rad * 1.15
    };
    let far_plane = 2_500_000.0_f32.max(ring_reach * 1.08);
    (scale_down, p_rad, far_plane)
}

/// Physical sun visibility `[0.0..=1.0]` accounting for both planetary horizon and orbital umbra/penumbra
/// so night launchpad & orbital night have zero phantom sun specular glints.
fn compute_flight_sun_visibility(
    vessel_pos_w: DVec3,
    body_radius_m: f64,
    sun_world: DVec3,
    sun_local: Vec3,
    up_local: Vec3,
    alt_m: f64,
) -> f32 {
    let sun_dir_w = sun_world.normalize_or(DVec3::X);
    let along_sun = vessel_pos_w.dot(sun_dir_w);

    // Smooth penumbra / umbra eclipse test behind the spherical planet body
    let eclipse_vis = if along_sun < 0.0 {
        let perp_m = (vessel_pos_w - sun_dir_w * along_sun).length();
        let r = body_radius_m.max(1.0);
        // ~1.5% radius penumbra band around the geometric shadow cylinder
        let edge_lo = r * 0.988;
        let edge_hi = r * 1.018;
        let t = ((perp_m - edge_lo) / (edge_hi - edge_lo)).clamp(0.0, 1.0) as f32;
        t * t * (3.0 - 2.0 * t)
    } else {
        1.0
    };

    // Near the surface, smooth horizon dip angle (`-arccos(R/(R+h))`) gently extinguishes direct sun
    if alt_m < body_radius_m * 0.05 {
        let sun_elev = sun_local.dot(up_local);
        let horizon_dip = -((2.0 * alt_m / body_radius_m.max(1.0)).max(0.0).sqrt()) as f32;
        let t = ((sun_elev - (horizon_dip - 0.035)) / 0.095).clamp(0.0, 1.0);
        let horizon_vis = t * t * (3.0 - 2.0 * t);
        eclipse_vis.min(horizon_vis)
    } else {
        eclipse_vis
    }
}

/// Map a celestial `BodyDef` to its procedural multi-world shader style (`0..=5`) & ring flag.
pub fn planet_body_style(body: &BodyDef) -> (u32, bool) {
    if body.launch_site.is_some() || body.id == "terran" {
        (0, false) // 4K baked Earth/Terran
    } else if body.id == "ares" {
        (1, false) // Rusty desert + polar CO2 caps
    } else if body.id == "cythera" {
        (2, false) // Swirling Venusian violet-gold cloud bands
    } else if body.id == "jovian" {
        (3, true) // Banded gas giant + equatorial rings!
    } else if body.id == "thalassa" {
        (4, false) // Ocean moon with archipelagos & clouds
    } else {
        (5, false) // Cratered airless regolith/ice (Selene, Glacies, Pyros, Deimos, Cryon)
    }
}

/// Apparent angular radius range (rad) of the parent planet and moons in the flight sky: tiny moons
/// stay readable discs, a giant parent never swallows the whole view.
const FAMILY_ANGULAR_RADIUS_RANGE: std::ops::RangeInclusive<f32> = 0.008..=0.48;
/// Every other planet or moon only shows up once it is at least this large (rad).
const DISTANT_MIN_ANGULAR_RADIUS: f32 = 0.004;

/// Collect the planets & moons visible in the vessel's sky at `mission_time_s`, sorted far-to-near:
/// the parent planet (blue `Terran` over `Selene`, ringed `Jovian` over `Thalassa` & `Cryon`), the
/// moons of the active body, and any other world large enough to be seen as a disc.
fn append_neighbor_bodies(
    out: &mut Vec<NeighborBodyRender>,
    world: &SimWorld,
    world_to_local: glam::DMat3,
) {
    let body = world.body();
    let helio = world.body_heliocentric_positions();
    let Some(&body_helio) = helio.get(&body.id) else {
        return;
    };
    let eye_helio = body_helio + world.vessel.pos;

    let mut visible: Vec<(f64, NeighborBodyRender)> = Vec::with_capacity(helio.len());
    for other in world.catalog.bodies.values() {
        // The star is drawn by `sky.frag`, the active body by the main planet pass
        let Some(other_parent) = other.parent_id.as_deref() else {
            continue;
        };
        let Some(&other_helio) = helio.get(&other.id).filter(|_| other.id != body.id) else {
            continue;
        };
        let rel_w = other_helio - eye_helio;
        let dist_m = rel_w.length();
        let Some(dir) = (world_to_local * rel_w).try_normalize() else {
            continue;
        };

        let is_parent = body.parent_id.as_deref() == Some(other.id.as_str());
        // Planets seen from a solar orbit are millions of km away: never inflate those like moons
        let is_moon = other_parent == body.id && body.parent_id.is_some();
        let mut angular_radius = (other.radius_m / dist_m).atan() as f32;
        if is_parent || is_moon {
            angular_radius = angular_radius.clamp(
                *FAMILY_ANGULAR_RADIUS_RANGE.start(),
                *FAMILY_ANGULAR_RADIUS_RANGE.end(),
            );
        } else if angular_radius < DISTANT_MIN_ANGULAR_RADIUS {
            continue;
        }

        let (body_style, has_rings) = planet_body_style(other);
        visible.push((
            dist_m,
            NeighborBodyRender {
                terrain_key: surface_key(other),
                dir: dir.as_vec3(),
                angular_radius,
                primary_color: other.surface_color,
                secondary_color: other.land_color,
                atmo_tint: other.atmo_color,
                has_atmo: other.atmosphere.is_some(),
                has_rings,
                body_style,
            },
        ));
    }
    visible.sort_by(|a, b| b.0.total_cmp(&a.0));
    out.extend(visible.into_iter().map(|(_, n)| n));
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

    let sun_world = world.sun_direction_world();
    let sun_local = (world_to_local * sun_world).as_vec3().normalize();

    let (body_style, has_rings) = planet_body_style(body);
    let planet_center_local = (world_to_local * (-world.vessel.pos)).as_vec3();
    let dist_to_center = planet_center_local.length();
    let (scale_down, p_rad, _) =
        flight_planet_scale_and_far(dist_to_center, r_body as f32, has_rings);
    let p_center = planet_center_local * scale_down;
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

    set_atlas_source(&world.catalog, world.launchpad_up_body_fixed);
    PlanetRenderParams {
        terrain_key: surface_key(body),
        pad_dir: world.launchpad_up_body_fixed.as_vec3(),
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
        is_map_mode: false,
        body_style,
        primary_color: body.surface_color,
        secondary_color: body.land_color,
        atmo_tint: if body.atmosphere.is_some() {
            body.atmo_color
        } else {
            [0.0, 0.0, 0.0]
        },
        has_rings,
    }
}

/// Return `(scale_m_per_unit, min_zoom, max_zoom, default_zoom)` for the 3D Orbital Map when focused on `body`.
/// - Planetary/Moon focus uses `1 unit = 1 km` (`scale = 1_000.0`).
/// - Star / Heliocentric focus (e.g. `sol`, `parent_id.is_none()`) uses `1 unit = 1000 km` (`scale = 1_000_000.0`)
///   so `Sol` and outer planets (`Jovian` at 68.7M km = 68,770 units) fit crisply inside float32 Z-buffer & camera range!
pub fn map_scale_for_body(body: &BodyDef) -> (f64, f32, f32, f32) {
    if body.parent_id.is_none() {
        // Heliocentric star view: 1 unit = 1,000 km (1 Mm)
        let r_u = (body.radius_m / 1_000_000.0) as f32;
        let vis_r = r_u.max(420.0);
        let min_d = (vis_r * 2.5).max(1_100.0);
        let max_d = 320_000.0;
        let def_d = 95_000.0;
        (1_000_000.0, min_d, max_d, def_d)
    } else {
        // Planet or moon view: 1 unit = 1 km
        let r_km = (body.radius_m / 1_000.0) as f32;
        let min_d = (r_km * 1.45).clamp(110.0, 12_000.0);
        let max_d = (r_km * 150.0).max(80_000.0);
        let def_d = (r_km * 3.8).clamp(min_d * 1.3, max_d * 0.5);
        (1_000.0, min_d, max_d, def_d)
    }
}

/// Build matching GPU `PlanetRenderParams` for the 1 unit = 1 km Orbital Map view (active SOI primary).
pub fn build_map_planet_params(world: &SimWorld, time_s: f32) -> PlanetRenderParams {
    build_map_planet_params_focused(world, time_s, &world.body_id)
}

/// Build matching GPU `PlanetRenderParams` for the 3D Orbital Map focused on any body in the solar system.
///
/// Only renders the detailed Earth-like GPU planet shader (`PlanetGfx`) when focused on the homeworld
/// (`terran` or a body with `launch_site.is_some()`). Other bodies (`sol`, `pyros`, `cythera`,
/// `selene`, `glacies`, `ares`, `deimos`, `jovian`, `thalassa`, `cryon`) render as colored 3D spheres
/// with the deep-space starfield enabled!
pub fn build_map_planet_params_focused(
    world: &SimWorld,
    time_s: f32,
    focus_body_id: &str,
) -> PlanetRenderParams {
    let body = world.catalog.body(focus_body_id).unwrap_or_else(|| world.body());
    let (scale_m, _, _, _) = map_scale_for_body(body);
    let r_u = (body.radius_m / scale_m) as f32;
    // Use procedural GPU `PlanetGfx` for ALL 10 planets & moons (only the star `sol` uses the emissive sphere + corona!)
    let use_planet_shader = body.parent_id.is_some();

    let atmo_top_radius = if let Some(atmo) = &body.atmosphere {
        ((body.radius_m + atmo.max_altitude_m) / scale_m) as f32
    } else {
        r_u
    };
    let rot_rad = if body.rotation_period_s.abs() > 1.0 {
        ((world.mission_time_s * std::f64::consts::TAU / body.rotation_period_s)
            % std::f64::consts::TAU) as f32
    } else {
        0.0
    };
    let (body_style, has_rings) = planet_body_style(body);
    let sun_dir = if body.id == world.body_id || body.parent_id.is_none() {
        world.sun_direction_world().as_vec3().normalize()
    } else {
        let p = world.body_heliocentric_positions().get(&body.id).copied().unwrap_or(DVec3::NEG_X);
        ((-p).normalize_or(DVec3::X) + DVec3::Y * 0.20).normalize().as_vec3()
    };

    set_atlas_source(&world.catalog, world.launchpad_up_body_fixed);
    PlanetRenderParams {
        terrain_key: surface_key(body),
        pad_dir: world.launchpad_up_body_fixed.as_vec3(),
        enabled: use_planet_shader,
        center: Vec3::ZERO,
        radius: r_u.max(25.0),
        atmo_top_radius: if body.atmosphere.is_some() {
            atmo_top_radius.max(r_u * 1.045)
        } else {
            r_u.max(25.0)
        },
        rotation_rad: rot_rad,
        body_basis: glam::Mat3::from_rotation_y(rot_rad),
        sun_dir,
        time_s,
        altitude_norm: 1.0,
        draw_stars: true,
        is_map_mode: true,
        body_style,
        primary_color: body.surface_color,
        secondary_color: body.land_color,
        atmo_tint: if body.atmosphere.is_some() {
            body.atmo_color
        } else {
            [0.0, 0.0, 0.0]
        },
        has_rings,
    }
}

/// Build the 3D Launchpad & Flight scene using floating-origin vessel-centered rendering!
pub fn build_flight_scene(
    world: &SimWorld,
    camera: &OrbitCamera,
    aspect: f32,
    anim_time_s: f32,
) -> SceneGeometry {
    let mut geo = SceneGeometry::default();
    build_flight_scene_into(world, camera, aspect, anim_time_s, &mut geo);
    geo
}

/// Zero-allocation Flight scene builder writing into a reusable `SceneGeometry` buffer,
/// routing all active vessel parts, debris parts, and background vessels through GPU instancing.
pub fn build_flight_scene_into(
    world: &SimWorld,
    camera: &OrbitCamera,
    aspect: f32,
    anim_time_s: f32,
    geo: &mut SceneGeometry,
) {
    build_flight_scene_with_fx_into(world, camera, aspect, anim_time_s, None, 0.0, geo);
}

/// Zero-allocation Flight scene builder with full physics-driven FX:
/// - Per-part thermal glow from each `RuntimePart::temperature_k` & `windward_exposure`
/// - True 3D GPU Plasma-Shell parameters (`geo.plasma_params`)
/// - Real geometry-driven Prandtl-Glauert vapor skirt + supersonic Mach shock cones
/// - Real Prandtl-Meyer exhaust plume expansion (`compute_plume_expansion`)
/// - Stateful 1024-particle solver (`StatefulFxSolver`) for nozzle trails, universal surface/lunar
///   impingement, and heat-shield ablation sparks.
#[allow(clippy::too_many_arguments)]
pub fn build_flight_scene_with_fx_into(
    world: &SimWorld,
    camera: &OrbitCamera,
    aspect: f32,
    anim_time_s: f32,
    fx_solver: Option<&mut StatefulFxSolver>,
    dt_fx_s: f32,
    geo: &mut SceneGeometry,
) {
    geo.clear();
    let body = world.body();
    let r_body = body.radius_m;
    let vessel_r = world.vessel.pos.length().max(1.0);
    let alt = (vessel_r - r_body).max(0.0);
    let atmo_max = body.atmosphere.as_ref().map(|a| a.max_altitude_m).unwrap_or(1.0);

    let sky_t = (1.0 - (alt / (atmo_max * 0.92)).clamp(0.0, 1.0)).powf(1.85) as f32;
    let ac = body.atmo_color;
    geo.clear_color = [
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

    let sun_world = world.sun_direction_world();
    let sun_local = (world_to_local * sun_world).as_vec3().normalize();
    geo.sun_dir = sun_local;

    // Acoustic & Max-Q aerodynamic camera micro-shake (strongest on pad liftoff & transonic Max-Q, zero in vacuum!)
    let mut cam_frame = camera.clone();
    let thrust_norm_shake = ((world.vessel.current_thrust_n / 1_400_000.0) as f32).clamp(0.0, 1.5);
    let pad_acoustic = if alt < 240.0 && world.vessel.current_thrust_n > 5_000.0 {
        (1.0 - (alt as f32 / 240.0)).powf(1.3) * thrust_norm_shake * 0.24
    } else {
        0.0
    };
    let q_shake = ((world.aero_state.dynamic_pressure_pa as f32 - 8_000.0) / 36_000.0).clamp(0.0, 1.0) * 0.16;
    let mach_buffet = (1.0 - ((world.aero_state.mach as f32 - 1.0).abs() / 0.16)).clamp(0.0, 1.0)
        * (world.last_atmo.density_kg_m3 as f32).clamp(0.0, 1.0)
        * 0.12;
    let shake_amp = (pad_acoustic + q_shake + mach_buffet) * (cam_frame.distance / 24.0).clamp(0.45, 1.5);
    if shake_amp > 0.002 && !world.vessel.landed {
        let t = anim_time_s;
        let sx = (t * 47.3).sin() * 0.52 + (t * 91.7 + 1.3).cos() * 0.34 + (t * 23.1).sin() * 0.14;
        let sy = (t * 53.9 + 0.7).cos() * 0.50 + (t * 83.3 + 2.1).sin() * 0.36 + (t * 19.7).cos() * 0.14;
        let sz = (t * 41.1 + 2.4).sin() * 0.55 + (t * 77.9).cos() * 0.45;
        cam_frame.target += Vec3::new(sx, sy, sz) * shake_amp;
    }

    // Dynamic near plane scales with camera distance -> 5x-15x better 24-bit Z-buffer precision.
    // Dynamic far plane guarantees Jovian rings (2.30*R + margin -> 2.55*R) never clip at any orbital altitude!
    let (_, has_rings) = planet_body_style(body);
    let (_, _, flight_far) =
        flight_planet_scale_and_far(vessel_r as f32, r_body as f32, has_rings);
    let near = (cam_frame.distance * 0.03).clamp(0.45, 6.0);
    let (vp, eye) = cam_frame.view_proj(aspect, near, flight_far);
    geo.view_proj = vp;
    geo.camera_pos = eye;
    geo.near_plane = near;
    geo.far_plane = flight_far;

    // Shared per-frame lighting environment: Planetshine IBL, physical eclipse/horizon sun_vis, active throttle
    let local_up = (world_to_local * up_d).as_vec3().normalize_or(Vec3::Y);
    geo.planet_bounce = planet_bounce_color(body);
    geo.sun_vis = compute_flight_sun_visibility(
        world.vessel.pos,
        r_body,
        sun_world,
        sun_local,
        local_up,
        alt,
    );
    geo.engine_throttle = world
        .vessel
        .parts
        .iter()
        .filter(|p| p.engine_active && !p.engine_flameout)
        .map(|p| p.current_throttle as f32)
        .fold(0.0_f32, f32::max)
        .clamp(0.0, 1.0);
    if geo.engine_throttle <= 0.0 && world.vessel.current_thrust_n > 1_000.0 {
        geo.engine_throttle = (world.vessel.throttle as f32).clamp(0.0, 1.0);
    }

    append_neighbor_bodies(&mut geo.neighbor_bodies, world, world_to_local);

    // 1. Every rocky world uses the same surface as physics. Pad geometry is a separate overlay.
    let (pad_pos_w, pad_up_w) = world.launchpad_world_pose();
    let pad_rel_w = pad_pos_w - world.vessel.pos;
    let pad_dist_m = pad_rel_w.length();
    let pad_east_w = glam::DVec3::Y.cross(pad_up_w).normalize_or(glam::DVec3::NEG_Z);
    let pad_north_w = pad_up_w.cross(pad_east_w).normalize_or(glam::DVec3::Y);
    let pad_east_l = (world_to_local * pad_east_w).as_vec3().normalize_or(Vec3::X);
    let pad_north_l = (world_to_local * pad_north_w).as_vec3().normalize_or(Vec3::NEG_Z);
    let pad_rel_l = (world_to_local * pad_rel_w).as_vec3();
    let pad_up_l = (world_to_local * pad_up_w).as_vec3().normalize_or(Vec3::Y);
    let near_launchpad = body.launch_site.is_some() && pad_dist_m < 185.0;

    let mut inst_items: Vec<InstItem> =
        Vec::with_capacity(world.vessel.parts.len() * 2 + world.debris.len() * 4);

    if body.terrain.is_some() && alt < r_body * 0.45 {
        let (depth, grid, leaves) = crate::quadtree_planet::flight_surface_budget(world.catalog.revision);
        let rot_mat = glam::DMat3::from_rotation_y(world.planet_rotation_rad());
        let quad = build_quadtree_surface_mesh_and_scatters(
            body,
            world.launchpad_up_body_fixed,
            rot_mat,
            world.vessel.pos,
            world_to_local,
            eye,
            depth,
            grid,
            leaves,
        );
        geo.quadtree_surface_verts = quad.vertices;
        geo.quadtree_surface_indices = quad.indices;
        geo.quadtree_active = !geo.quadtree_surface_verts.is_empty();

        // Push close-range deterministic 3D boulders / ice crystals through GPU instancing (1 draw call!)
        for b in &quad.boulder_transforms {
            let mesh_id = if b.mat_kind == 2 {
                SCATTER_MESH_ICE_ID
            } else {
                SCATTER_MESH_ROCK_ID
            };
            let model = Mat4::from_scale_rotation_translation(b.scale, b.rot_quat, b.pos_rel_m);
            let tint = PartInstanceGpu::pack_scatter_tint(b.color);
            inst_items.push((
                Cow::Borrowed(mesh_id),
                SCATTER_MESH_REV,
                PartInstanceGpu::with_tint(model, tint),
            ));
        }
    }
    if body.launch_site.is_some() && pad_dist_m < 40_000.0 {
        geo.detail_origin = pad_rel_l;
        let floodlight_heads =
            append_launchpad(&mut geo.solid_vertices, pad_rel_l, pad_up_l, anim_time_s);

        // Dusk/Night Launchpad 39A stadium floodlights illuminating rocket + concrete pad deck!
        let sun_elev = sun_local.dot(pad_up_l);
        if sun_elev < 0.10 {
            let night_factor = ((0.10 - sun_elev) / 0.16).clamp(0.0, 1.0);
            let target = pad_rel_l + pad_up_l * 10.0;
            for (i, &head_pos) in floodlight_heads.iter().enumerate() {
                geo.spot_pos[i] = head_pos;
                geo.spot_dir[i] = (target - head_pos).normalize_or(-pad_up_l);
            }
            // Calibrated cinematic stadium floodlights (crisp sunlit drama on rocket & deck without blowing white!)
            geo.spot_color = Vec3::new(1.35, 1.28, 1.16) * night_factor;
            geo.spot_count = 4;
        }

        // Stateless launchpad smoke fallback ONLY when caller passes no `StatefulFxSolver`
        // (e.g., headless `--smoke-test` / legacy `build_flight_scene` tests).
        if fx_solver.is_none() && near_launchpad && world.vessel.current_thrust_n > 1_000.0 {
            generate_launchpad_smoke_particles(
                pad_rel_l,
                pad_up_l,
                pad_east_l,
                pad_north_l,
                world.vessel.current_thrust_n as f32,
                pad_dist_m as f32,
                anim_time_s,
                &mut geo.particles,
            );
        }
    }

    // 1c. Cinematic GPU Soft-Particle Volumetric Cumulus Cloud Deck (only on bodies with atmosphere!)
    if body.atmosphere.is_some() && alt < 32_000.0 {
        generate_ascent_cloud_particles(
            world.vessel.pos,
            pad_pos_w,
            pad_up_w,
            world_to_local,
            alt as f32,
            anim_time_s,
            &mut geo.particles,
        );
    }

    // Surface-relative airflow vector in local vessel-centered frame
    let omega_vec = glam::DVec3::new(0.0, body.angular_velocity_rad_s(), 0.0);
    let v_surface_w = world.vessel.vel - omega_vec.cross(world.vessel.pos);
    let v_surface_l = (world_to_local * v_surface_w).as_vec3();
    let ambient_pressure_pa = world.last_atmo.pressure_pa;
    let atmo_density = world.last_atmo.density_kg_m3 as f32;
    let humidity = body.atmosphere.as_ref().map(|a| a.humidity as f32).unwrap_or(0.0);
    let plasma_color = body
        .atmosphere
        .as_ref()
        .map(|a| a.plasma_color_rgb)
        .unwrap_or([1.0, 0.56, 0.16]);

    // 2. Active spacecraft centered at floating origin (0, 0, 0) — routed via GPU Instancing!
    let vessel_rot_local = (glam::DQuat::from_mat3(&world_to_local) * world.vessel.rot).as_quat();
    let com_shift = -world.vessel.mass_props.com_body.as_vec3();
    let vessel_mat = Mat4::from_quat(vessel_rot_local) * Mat4::from_translation(com_shift);
    let nose_dir_l = (vessel_rot_local * Vec3::Y).normalize_or(Vec3::Y);
    let rev = world.catalog.revision;

    // 2a. Real Geometry-Driven Prandtl-Glauert Vapor Skirt + Supersonic Mach Shock Cones
    let mut shoulders = [MachShoulderInput {
        pos_local: Vec3::ZERO,
        radius_m: 0.0,
        step_strength: 0.0,
    }; 4];
    let shoulder_count = (world.vessel.mass_props.mach_shoulder_count as usize).min(4);
    for (dst, src) in shoulders
        .iter_mut()
        .zip(world.vessel.mass_props.mach_shoulders.iter())
        .take(shoulder_count)
    {
        *dst = MachShoulderInput {
            pos_local: vessel_mat.transform_point3(Vec3::new(0.0, src.y_body_m, 0.0)),
            radius_m: src.radius_m,
            step_strength: src.step_strength,
        };
    }
    let active_shoulders = &shoulders[..shoulder_count];
    let mach_f32 = world.aero_state.mach as f32;
    emit_physical_mach_cone(
        active_shoulders,
        v_surface_l,
        mach_f32,
        atmo_density,
        humidity,
        anim_time_s,
        &mut geo.particles,
    );
    append_mach_shock_cones(
        &mut geo.additive_vertices,
        active_shoulders,
        v_surface_l,
        mach_f32,
        world.aero_state.dynamic_pressure_pa as f32,
        anim_time_s,
    );

    // 2b. Dynamic Rocket Exhaust Orange-Amber Point Light
    if world.vessel.current_thrust_n > 2_000.0 {
        let bottom_y = world.vessel.mass_props.bottom_extent_m as f32;
        let exhaust_local = vessel_mat.transform_point3(Vec3::new(0.0, bottom_y - 2.2, 0.0));
        let thrust_mag = ((world.vessel.current_thrust_n / 1_200_000.0) as f32)
            .sqrt()
            .clamp(0.25, 1.85);
        let flicker = 0.90
            + 0.07 * (anim_time_s * 43.0).sin()
            + 0.05 * (anim_time_s * 71.0 + 1.4).cos();
        let intensity = thrust_mag * flicker * 2.4;
        geo.engine_light_pos = exhaust_local;
        geo.engine_light_col = Vec3::new(1.0 * intensity, 0.56 * intensity, 0.18 * intensity);
    }

    // Active reentry intensity drives windward thermal boost & 3D GPU Plasma-Shell pass
    let heat_flux = world.aero_state.heat_flux_w_m2 as f32;
    let reentry_intensity = if heat_flux > 22_000.0 {
        ((heat_flux - 22_000.0) / 260_000.0).clamp(0.0, 1.0)
    } else {
        0.0
    };

    let mut active_nozzles: Vec<NozzleInput> = Vec::with_capacity(8);
    let mut ablation_sources: Vec<(Vec3, f32, f32)> = Vec::new();
    let atmo_frac = world.last_atmo.pressure_ratio.clamp(0.0, 1.0);
    let active_is_eva = is_eva_astronaut(&world.vessel);
    let pose = deployment_pose(world.universe.active_vessel_id, world.mission_time_s,
        world.vessel.landing_legs_deployed, world.solar_deployed);

    for p in &world.vessel.parts {
        let Some(def) = world.catalog.part(&p.part_id) else {
            continue;
        };
        let part_heat = compute_part_thermal_glow(p, def, reentry_intensity);
        let part_tint = PartInstanceGpu::pack_heat_tint(part_heat);
        if active_is_eva {
            inst_items.push(eva_astronaut_instance(&world.vessel, vessel_mat, part_tint));
            continue;
        }

        append_runtime_part_instanced_with_fx(
            &mut inst_items,
            &mut geo.solid_vertices,
            Some(&mut geo.additive_vertices),
            Some(&mut geo.line_vertices),
            Some(&mut active_nozzles),
            Some(&mut ablation_sources),
            p,
            def,
            rev,
            vessel_mat,
            part_tint,
            ambient_pressure_pa,
            atmo_frac,
            v_surface_l,
            anim_time_s,
            pose,
        );
    }
    if !active_is_eva {
        append_integrated_solar(&mut geo.solid_vertices, &world.vessel, vessel_mat, pose.solar);
    }

    // 2c. Stateful 1024-Particle Physics Solver (Nozzle Trails, Universal Surface/Lunar Impingement, Ablation Sparks)
    if let Some(solver) = fx_solver {
        let dt_fx = if dt_fx_s.is_finite() {
            dt_fx_s.clamp(0.0, 0.1)
        } else {
            0.0
        };
        let local_g = (body.mu_m3_s2 / (vessel_r * vessel_r)).clamp(0.0, 100.0) as f32;
        if dt_fx > 0.0 {
            solver.step(
                dt_fx,
                v_surface_l * dt_fx,
                atmo_density,
                local_up,
                local_g,
                anim_time_s,
            );
            if !active_nozzles.is_empty() {
                solver.emit_nozzle_trails(
                    &active_nozzles,
                    v_surface_l,
                    atmo_density,
                    alt as f32,
                    dt_fx,
                );

                // Compute real terrain/ocean/launchpad surface point directly under the vessel
                let body_rot_inv = glam::DQuat::from_rotation_y(-world.planet_rotation_rad());
                let dir_body_fixed = (body_rot_inv * up_d).normalize_or(glam::DVec3::X);
                let ground_h =
                    sim_core::terrain_height_at(body, dir_body_fixed, world.launchpad_up_body_fixed);
                let agl_m = (vessel_r - (r_body + ground_h)) as f32;
                if agl_m < 220.0 {
                    let is_ocean = body.atmosphere.is_some() && ground_h <= 0.05 && !near_launchpad;
                    let surface_point_local = if near_launchpad {
                        // Launchpad flame trench deflector lies ~0.85 m below the pad deck so nozzles
                        // resting on the pad table cleanly hit the deflector (`hit_dist > 0`).
                        pad_rel_l - pad_up_l * 0.85
                    } else {
                        -local_up * agl_m.max(0.0)
                    };
                    let surface_normal_local = if near_launchpad { pad_up_l } else { local_up };
                    let surface_color_rgb = if body.atmosphere.is_some() {
                        body.land_color
                    } else {
                        body.surface_color
                    };
                    let surface_ctx = SurfaceContext {
                        surface_point_local,
                        surface_normal_local,
                        is_launchpad: near_launchpad,
                        is_ocean,
                        pad_east_local: if near_launchpad { pad_east_l } else { Vec3::X },
                        pad_north_local: if near_launchpad { pad_north_l } else { Vec3::NEG_Z },
                        atmo_density_kg_m3: atmo_density,
                        local_g_m_s2: local_g,
                        surface_color_rgb,
                    };
                    solver.emit_surface_impingement(&active_nozzles, &surface_ctx, dt_fx);
                }
            }
            for &(part_pos_local, part_radius_m, ablation_rate) in &ablation_sources {
                solver.emit_ablation_sparks(
                    part_pos_local,
                    part_radius_m,
                    ablation_rate,
                    v_surface_l,
                    dt_fx,
                );
            }
        }
        solver.append_to_soft_particles(&mut geo.particles);
    }

    // 2d. Active Explosion Fireballs, Soot Clouds & Ballistic Sparks
    for exp in &world.explosions {
        let age_s = (world.mission_time_s - exp.time_s) as f32;
        if !(0.0..=5.5).contains(&age_s) {
            continue;
        }
        let exp_rel = (world_to_local * (exp.world_pos - world.vessel.pos)).as_vec3();
        if exp_rel.length() > 15_000.0 {
            continue;
        }
        generate_explosion_particles(
            exp_rel,
            local_up,
            exp.radius_m,
            age_s,
            exp.id,
            &mut geo.particles,
        );
        if age_s < 1.1 {
            let flash = (1.0 - age_s / 1.1).powi(2) * 5.0;
            if flash > geo.engine_light_col.x {
                geo.engine_light_pos = exp_rel;
                geo.engine_light_col = Vec3::new(1.15 * flash, 0.58 * flash, 0.16 * flash);
            }
        }
    }

    // 2e. 6DOF RCS Cold-Gas Plume Jets
    if world.last_rcs_activity > 0.05 && world.manual_rcs_translation.length_squared() > 1e-4 {
        let cmd = world.manual_rcs_translation.as_vec3();
        let top_y = (world.vessel.mass_props.top_extent_m as f32) * 0.65;
        let rcs_col = [0.78, 0.92, 1.0, 0.85];
        let rcs_tip = [0.45, 0.72, 1.0, 0.15];
        let jet_dir_body = (-cmd).normalize_or(Vec3::NEG_Y);
        for &ang in &[0.0_f32, FRAC_PI_2, std::f32::consts::PI, 3.0 * FRAC_PI_2] {
            let port_body = Vec3::new(ang.cos() * 0.62, top_y, ang.sin() * 0.62);
            let port_w = vessel_mat.transform_point3(port_body);
            let jet_w = (vessel_rot_local * jet_dir_body).normalize_or(Vec3::Y);
            let q = glam::Quat::from_rotation_arc(Vec3::NEG_Y, jet_w);
            let len = 1.15 + 0.25 * (anim_time_s * 50.0 + ang).sin();
            let jet_mat = Mat4::from_translation(port_w + jet_w * (len * 0.5)) * Mat4::from_quat(q);
            push_open_frustum(&mut geo.additive_vertices, jet_mat, 0.04, 0.24, len, 6, rcs_col, rcs_tip);
        }
    }

    // 3. True 3D GPU Plasma-Shell Params (wraps EVERY instanced part via Billig bow shock + wake!)
    if reentry_intensity > 0.0 {
        let airflow_dir = v_surface_l.try_normalize().unwrap_or(nose_dir_l);
        geo.plasma_params = PlasmaRenderParams {
            airflow_dir,
            intensity: reentry_intensity,
            mach: mach_f32.max(1.0),
            plasma_color,
            time_s: anim_time_s,
        };
        // Super-subtle distant ionized wake tail only during severe hypersonic heating (> 120 kW/m^2)
        if heat_flux > 120_000.0 {
            append_ionized_wake_tail(
                &mut geo.additive_vertices,
                vessel_mat,
                &world.vessel,
                airflow_dir,
                heat_flux,
                plasma_color,
                anim_time_s,
            );
        }
    }

    // 4. Detached spent stage debris routed through GPU instancing!
    for debris in &world.debris {
        append_debris_body_instanced(
            &mut geo.solid_vertices,
            &mut inst_items,
            debris,
            &world.catalog,
            world.vessel.pos,
            world_to_local,
        );
    }

    // 4b. Other persistent vessels in the same SOI (target stations, reusable boosters within 25 km!)
    for bg in world.background_vessels_same_body() {
        let rel_w = bg.vessel.pos - world.vessel.pos;
        if rel_w.length() > 25_000.0 {
            continue;
        }
        let rel_l = (world_to_local * rel_w).as_vec3();
        let rot_l = (glam::DQuat::from_mat3(&world_to_local) * bg.vessel.rot).as_quat();
        let com_s = -bg.vessel.mass_props.com_body.as_vec3();
        let bg_mat = Mat4::from_translation(rel_l) * Mat4::from_quat(rot_l) * Mat4::from_translation(com_s);
        if is_eva_astronaut(&bg.vessel) {
            inst_items.push(eva_astronaut_instance(&bg.vessel, bg_mat, [0.0; 4]));
            continue;
        }
        let pose = deployment_pose(bg.id, world.mission_time_s, bg.vessel.landing_legs_deployed, bg.solar_deployed);
        let omega = DVec3::Y * body.angular_velocity_rad_s();
        let bg_air = (world_to_local * (bg.vessel.vel - omega.cross(bg.vessel.pos))).as_vec3();
        for p in &bg.vessel.parts {
            let Some(def) = world.catalog.part(&p.part_id) else { continue };
            // Same transforms and deployed accessories as the active vessel, including fairings.
            // No nozzle or ablation registrations in the active vessel's particle solver.
            append_runtime_part_instanced_with_fx(
                &mut inst_items, &mut geo.solid_vertices, Some(&mut geo.additive_vertices),
                Some(&mut geo.line_vertices), None, None, p, def, rev, bg_mat,
                PartInstanceGpu::pack_heat_tint(compute_part_thermal_glow(p, def, 0.0)),
                ambient_pressure_pa, atmo_frac, bg_air, anim_time_s, pose,
            );
        }
        append_integrated_solar(&mut geo.solid_vertices, &bg.vessel, bg_mat, pose.solar);
    }

    flush_instanced_items(&inst_items, &mut geo.instanced_batches);

    // Ensure non-empty solid_vertices when in deep orbit so shadow pass & smoke-test invariants hold
    // cleanly even when all vessel parts are GPU-instanced (single tiny unobtrusive origin reference)
    if geo.solid_vertices.is_empty() && !world.vessel.destroyed {
        push_uv_sphere(&mut geo.solid_vertices, Vec3::ZERO, 0.04, 6, 4, [0.45, 0.50, 0.56, 0.0]);
    }
}

/// Build the planet-scale 3D Orbital Map scene (focused on active vessel's SOI primary).
pub fn build_map_scene(world: &SimWorld, camera: &OrbitCamera, aspect: f32) -> SceneGeometry {
    let mut geo = SceneGeometry::default();
    build_map_scene_focused_into(world, camera, aspect, &world.body_id, None, &mut geo);
    geo
}

/// Build the 3D Orbital Map scene focused on any celestial body (`sol`, `pyros`, `cythera`,
/// `terran`, `selene`, `glacies`, `ares`, `deimos`, `jovian`, `thalassa`, `cryon`).
#[allow(dead_code)]
pub fn build_map_scene_focused(
    world: &SimWorld,
    camera: &OrbitCamera,
    aspect: f32,
    focus_body_id: &str,
) -> SceneGeometry {
    let mut geo = SceneGeometry::default();
    build_map_scene_focused_into(world, camera, aspect, focus_body_id, None, &mut geo);
    geo
}

/// Zero-allocation 11-body Solar System 3D Map scene builder writing directly into `geo`.
///
/// Optionally accepts pre-cached background vessel orbit trajectories (`bg_orbits`) and
/// precomputed heliocentric body positions (`helio_override`) so the map never recomputes
/// `body_heliocentric_positions()` twice per frame or `sample_trajectory(96)` 60×/sec.
pub fn build_map_scene_focused_into(
    world: &SimWorld,
    camera: &OrbitCamera,
    aspect: f32,
    focus_body_id: &str,
    bg_orbits: Option<&HashMap<u64, Vec<OrbitPoint>>>,
    geo: &mut SceneGeometry,
) {
    let helio = world.body_heliocentric_positions();
    build_map_scene_focused_with_helio_into(
        world,
        camera,
        aspect,
        focus_body_id,
        bg_orbits,
        &helio,
        geo,
    );
}

/// Same as `build_map_scene_focused_into`, reusing a caller-supplied `helio` position table.
pub fn build_map_scene_focused_with_helio_into(
    world: &SimWorld,
    camera: &OrbitCamera,
    aspect: f32,
    focus_body_id: &str,
    bg_orbits: Option<&HashMap<u64, Vec<OrbitPoint>>>,
    helio: &HashMap<String, DVec3>,
    geo: &mut SceneGeometry,
) {
    geo.clear();
    geo.clear_color = [0.015, 0.020, 0.038, 1.0];
    geo.sun_dir = world.sun_direction_world().as_vec3().normalize();

    let focus_body = world
        .catalog
        .body(focus_body_id)
        .unwrap_or_else(|| world.body());
    let (scale_m, _, _, _) = map_scale_for_body(focus_body);
    let is_star_focus = focus_body.parent_id.is_none();
    // All 10 planets & moons use GPU `PlanetGfx` multi-world procedural shaders; only the star `sol` uses the emissive sphere + corona!
    let is_gpu_planet = !is_star_focus;

    let r_focus_u = (focus_body.radius_m / scale_m) as f32;
    let vis_focus_r = if is_star_focus {
        r_focus_u.max(420.0)
    } else {
        r_focus_u.max(25.0)
    };
    let near = (camera.distance * 0.008)
        .clamp(4.0, (camera.distance - vis_focus_r * 1.15).max(4.0));
    let far = (camera.distance * 18.0).max(if is_star_focus { 600_000.0 } else { 500_000.0 });
    let (vp, eye) = camera.view_proj(aspect, near, far);
    geo.view_proj = vp;
    geo.camera_pos = eye;
    geo.near_plane = near;
    geo.far_plane = far;
    geo.planet_bounce = planet_bounce_color(focus_body);
    geo.sun_vis = 1.0;
    geo.detail_origin = Vec3::ZERO;
    geo.engine_throttle = 0.0;

    // 1. Shift heliocentric positions of all 11 celestial bodies relative to `focus_body`
    let focus_helio = helio.get(&focus_body.id).copied().unwrap_or(DVec3::ZERO);

    // Focused body sphere (only for the Star `sol`; planets & moons render via GPU `PlanetGfx`!)
    if !is_gpu_planet {
        let fc = focus_body.surface_color;
        let emissive = if is_star_focus { 1.0 } else { 0.0 };
        push_uv_sphere(
            &mut geo.solid_vertices,
            Vec3::ZERO,
            vis_focus_r,
            28,
            18,
            [fc[0], fc[1], fc[2], emissive],
        );
        if is_star_focus {
            // Subtle solar corona halo in additive pass
            push_uv_sphere(
                &mut geo.additive_vertices,
                Vec3::ZERO,
                vis_focus_r * 1.38,
                18,
                12,
                [1.0, 0.72, 0.24, 0.65],
            );
        }
    }

    // Equatorial reference ring around focused body
    push_circle_xz(
        &mut geo.line_vertices,
        Vec3::ZERO,
        if is_star_focus {
            vis_focus_r * 1.38
        } else {
            r_focus_u * 1.008
        },
        96,
        [0.35, 0.55, 0.78, 0.35],
    );

    // 2. Render all other bodies in the solar system + true 3D inclined elliptical Keplerian orbits!
    let marker_min_r = (camera.distance * 0.0085).clamp(12.0, if is_star_focus { 1_100.0 } else { 220.0 });
    for b in world.catalog.bodies.values() {
        let Some(&b_helio) = helio.get(&b.id) else {
            continue;
        };
        let rel_m = b_helio - focus_helio;
        let rel_u = (rel_m / scale_m).as_vec3();

        // Draw exact 3D inclined elliptical Keplerian orbit around parent
        if let Some(pid) = &b.parent_id {
            let show_orbit = pid == &focus_body.id || is_star_focus;
            if show_orbit {
                let p_helio = helio.get(pid).copied().unwrap_or(DVec3::ZERO);
                let p_rel_u = ((p_helio - focus_helio) / scale_m).as_vec3();
                let is_planet_orbit = world
                    .catalog
                    .body(pid)
                    .is_some_and(|p| p.parent_id.is_none());
                let orb_col = if b.id == world.body_id {
                    [0.32, 0.78, 1.0, 0.72]
                } else if is_planet_orbit {
                    [
                        b.surface_color[0] * 0.55 + 0.22,
                        b.surface_color[1] * 0.55 + 0.24,
                        b.surface_color[2] * 0.55 + 0.30,
                        0.50,
                    ]
                } else {
                    [0.44, 0.48, 0.56, 0.42]
                };
                if let Some(orb) = &b.orbit {
                    let a_u = (orb.semi_major_axis_m / scale_m) as f32;
                    if a_u > 1.0 && a_u < far * 0.95 {
                        let segs = if is_planet_orbit { 160 } else { 96 };
                        push_keplerian_ellipse(&mut geo.line_vertices, p_rel_u, orb, scale_m, segs, orb_col);
                    }
                } else {
                    let orb_r = ((b_helio - p_helio).length() / scale_m) as f32;
                    if orb_r > 1.0 && orb_r < far * 0.95 {
                        let segs = if is_planet_orbit { 160 } else { 96 };
                        push_circle_xz(&mut geo.line_vertices, p_rel_u, orb_r, segs, orb_col);
                    }
                }
            }
        }

        if b.id == focus_body.id {
            continue;
        }
        // Only render bodies within reasonable render range (skip distant planets when tightly zoomed on a moon)
        if !is_star_focus && rel_u.length() > far * 0.9 {
            continue;
        }
        let is_moon = b
            .parent_id
            .as_deref()
            .and_then(|pid| world.catalog.body(pid))
            .is_some_and(|p| p.parent_id.is_some());
        let mut draw_pos_u = rel_u;
        let mut b_r_u = ((b.radius_m / scale_m) as f32).max(if b.parent_id.is_none() {
            marker_min_r * 1.6
        } else if b.parent_id.as_deref() == Some(focus_body.id.as_str()) {
            marker_min_r.max(25.0)
        } else {
            marker_min_r * 0.78
        });
        // In Sol view, prevent moons from inflating into giant blobs fused inside their parent planet!
        if is_star_focus && is_moon {
            if let Some(pid) = &b.parent_id {
                if let (Some(parent), Some(&p_helio)) = (world.catalog.body(pid), helio.get(pid)) {
                    let p_rel_u = ((p_helio - focus_helio) / scale_m).as_vec3();
                    let offset_u = rel_u - p_rel_u;
                    let orb_r = offset_u.length();
                    let parent_r = ((parent.radius_m / scale_m) as f32).max(marker_min_r.max(25.0));
                    if orb_r < parent_r * 1.4 {
                        b_r_u = (parent_r * 0.22).max(1.5);
                        let dir = offset_u.normalize_or(Vec3::X);
                        draw_pos_u = p_rel_u + dir * (parent_r * 1.45);
                    } else {
                        b_r_u = b_r_u.min(orb_r * 0.30).min(parent_r * 0.42);
                    }
                }
            }
        }
        let em = if b.parent_id.is_none() { 1.0 } else { 0.0 };
        push_uv_sphere(
            &mut geo.solid_vertices,
            draw_pos_u,
            b_r_u,
            18,
            12,
            [b.surface_color[0], b.surface_color[1], b.surface_color[2], em],
        );

        // N-body Lagrange L1/L2/L4/L5 markers for direct children of focused body
        if world.use_nbody_integrator && b.parent_id.as_deref() == Some(focus_body.id.as_str()) {
            if let Some(lp) = sim_core::compute_lagrange_l1_l2_l4_l5(focus_body, b, world.mission_time_s) {
                let lr = (camera.distance * 0.0085).clamp(10.0, 140.0);
                for p in [lp.l1, lp.l2, lp.l4, lp.l5] {
                    push_uv_sphere(
                        &mut geo.solid_vertices,
                        (p / scale_m).as_vec3(),
                        lr,
                        8,
                        5,
                        [0.95, 0.80, 0.25, 0.95],
                    );
                }
            }
        }
    }

    // 3. Offset from focused body to active vessel's SOI primary (`world.body_id`)
    let vessel_primary_helio = helio.get(&world.body_id).copied().unwrap_or(DVec3::ZERO);
    let primary_offset_m = vessel_primary_helio - focus_helio;

    // Exact analytical Keplerian trajectory line (shifted by primary_offset_m)
    append_orbit_curve_offset(
        &mut geo.line_vertices,
        &world.orbit_points,
        primary_offset_m,
        scale_m,
        [0.22, 0.82, 1.0, 1.0],
    );

    // Live Patched Conics SOI encounter hyperbola on current coasting orbit (magenta-gold!)
    if let Some(enc) = &world.current_encounter {
        append_orbit_curve_offset(
            &mut geo.line_vertices,
            &enc.parent_frame_points,
            primary_offset_m,
            scale_m,
            [1.0, 0.52, 0.92, 0.95],
        );
    }

    // Planned Maneuver Node: orange dashed post-maneuver trajectory + bright node diamond + encounter hyperbola!
    let vessel_body = world.body();
    if let Some(pred) = &world.maneuver_prediction {
        for (idx, w) in pred.post_points.windows(2).enumerate() {
            if idx % 2 == 0 {
                let a = ((primary_offset_m + w[0].pos_m) / scale_m).as_vec3();
                let b = ((primary_offset_m + w[1].pos_m) / scale_m).as_vec3();
                push_line(&mut geo.line_vertices, a, b, [1.0, 0.66, 0.18, 0.95]);
            }
        }
        let node_u = ((primary_offset_m + pred.node_pos_m) / scale_m).as_vec3();
        let node_r = (camera.distance * 0.015).clamp(16.0, if is_star_focus { 600.0 } else { 260.0 });
        push_uv_sphere(&mut geo.solid_vertices, node_u, node_r, 10, 6, [0.42, 0.62, 1.0, 0.98]);

        if let Some(enc) = &pred.encounter {
            append_orbit_curve_offset(
                &mut geo.line_vertices,
                &enc.parent_frame_points,
                primary_offset_m,
                scale_m,
                [0.86, 0.42, 1.0, 1.0],
            );
            if let Some(pe) = enc.child_orbit.periapsis_pos() {
                if let Some(target_b) = world.catalog.body(&enc.target_body_id) {
                    if let Some(orb) = &target_b.orbit {
                        let (m_pos, _) = sim_core::orbit::body_orbit_state_at(
                            orb,
                            vessel_body.mu_m3_s2,
                            enc.enter_time_s,
                        );
                        let pe_u = ((primary_offset_m + m_pos + pe) / scale_m).as_vec3();
                        push_uv_sphere(
                            &mut geo.solid_vertices,
                            pe_u,
                            node_r * 0.85,
                            8,
                            6,
                            [0.95, 0.48, 1.0, 0.98],
                        );
                    }
                }
            }
        }
    }

    // Vessel marker (bright lime sphere)
    let v_pos_u = ((primary_offset_m + world.vessel.pos) / scale_m).as_vec3();
    let marker_r = (camera.distance * 0.013).clamp(12.0, if is_star_focus { 750.0 } else { 220.0 });
    push_uv_sphere(&mut geo.solid_vertices, v_pos_u, marker_r, 12, 8, [0.30, 1.0, 0.48, 0.95]);

    // Other persistent vessels (stations, reusable boosters) + their cached orbits on the 3D Map!
    for bg in world.background_vessels_same_body() {
        let is_target = world.universe.target_vessel_id == Some(bg.id);
        let col = if is_target {
            [1.0, 0.85, 0.18, 0.98]
        } else {
            [0.72, 0.78, 0.86, 0.85]
        };
        let bg_u = ((primary_offset_m + bg.vessel.pos) / scale_m).as_vec3();
        push_uv_sphere(&mut geo.solid_vertices, bg_u, marker_r * 0.88, 10, 6, col);
        let line_col = if is_target {
            [1.0, 0.85, 0.22, 0.72]
        } else {
            [0.55, 0.62, 0.72, 0.45]
        };
        if let Some(cached_pts) = bg_orbits.and_then(|m| m.get(&bg.id)) {
            append_orbit_curve_offset(
                &mut geo.line_vertices,
                cached_pts,
                primary_offset_m,
                scale_m,
                line_col,
            );
        } else {
            let bg_orb = sim_core::KeplerianElements::from_state(
                bg.vessel.pos,
                bg.vessel.vel,
                vessel_body.mu_m3_s2,
                vessel_body.radius_m,
            );
            if bg_orb.valid {
                let pts = bg_orb.sample_trajectory(96);
                append_orbit_curve_offset(
                    &mut geo.line_vertices,
                    &pts,
                    primary_offset_m,
                    scale_m,
                    line_col,
                );
            }
        }
    }

    // Ap (cyan) and Pe (amber) node markers on the active vessel's orbit
    if let Some(ap) = world.orbit.apoapsis_pos() {
        let ap_u = ((primary_offset_m + ap) / scale_m).as_vec3();
        push_uv_sphere(&mut geo.solid_vertices, ap_u, marker_r * 0.9, 10, 6, [0.20, 0.85, 1.0, 0.95]);
    }
    if let Some(pe) = world.orbit.periapsis_pos() {
        if world.orbit.periapsis_radius_m > vessel_body.radius_m * 0.85 {
            let pe_u = ((primary_offset_m + pe) / scale_m).as_vec3();
            push_uv_sphere(&mut geo.solid_vertices, pe_u, marker_r * 0.9, 10, 6, [1.0, 0.72, 0.16, 0.95]);
        }
    }
}

/// Project a 3D world point into 2D screen pixels inside `viewport_rect` (for Ap/Pe/Vessel/Body map badges).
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

/// Draw an exact 3D inclined elliptical Keplerian orbit matching `sim_core::orbit::body_orbit_state_at`.
/// Uses the identical orbital frame rotation (`Ry(lan) * Rx(inc) * Ry(argp)`) and perifocal basis
/// (`p_hat = +X`, `q_hat = -Z`) so every planet & moon sits directly on its orbital ellipse!
fn push_keplerian_ellipse(
    lines: &mut Vec<LineVertex>,
    center_u: Vec3,
    orbit: &sim_data::KeplerianInit,
    scale_m: f64,
    segments: usize,
    color: [f32; 4],
) {
    let a = orbit.semi_major_axis_m / scale_m;
    let e = orbit.eccentricity.clamp(0.0, 0.99);
    let b = a * (1.0 - e * e).max(0.0).sqrt();
    let inc = orbit.inclination_deg.to_radians();
    let lan = orbit.lan_deg.to_radians();
    let argp = orbit.arg_periapsis_deg.to_radians();
    let rot = glam::DQuat::from_rotation_y(lan)
        * glam::DQuat::from_rotation_x(inc)
        * glam::DQuat::from_rotation_y(argp);
    let p_hat = (rot * DVec3::X).as_vec3();
    let q_hat = (rot * DVec3::NEG_Z).as_vec3();
    let a_f = a as f32;
    let b_f = b as f32;
    let e_f = e as f32;

    let sample = |i: usize| -> Vec3 {
        let ea = TAU * (i as f32) / (segments as f32);
        let x_pf = a_f * (ea.cos() - e_f);
        let y_pf = b_f * ea.sin();
        center_u + p_hat * x_pf + q_hat * y_pf
    };

    let mut prev = sample(0);
    for i in 1..=segments {
        let next = sample(i);
        push_line(lines, prev, next, color);
        prev = next;
    }
}

fn append_orbit_curve_offset(
    lines: &mut Vec<LineVertex>,
    pts: &[OrbitPoint],
    offset_m: DVec3,
    scale_m: f64,
    color: [f32; 4],
) {
    if pts.len() < 2 {
        return;
    }
    for w in pts.windows(2) {
        let a = ((offset_m + w[0].pos_m) / scale_m).as_vec3();
        let b = ((offset_m + w[1].pos_m) / scale_m).as_vec3();
        push_line(lines, a, b, color);
    }
}

/// An ejected half-shell has its own centre of mass and should not inherit the base adapter mesh.
fn append_fairing_half(out: &mut Vec<MeshVertex>, model: Mat4, r: f32, h: f32, side: f32) {
    let c = [0.87, 0.89, 0.91, pack_mat_alpha(MAT_WHITE_PAINT, 0.0)];
    let edge = [0.43, 0.45, 0.50, pack_mat_alpha(MAT_ALUMINUM, 0.0)];
    let mat = model * Mat4::from_translation(Vec3::new(-side * r * 0.55, -0.45 * h, 0.0));
    let point = |angle: f32, height: f32, radius: f32| {
        Vec3::new(side * radius * angle.cos(), height, side * radius * angle.sin())
    };
    for i in 0..16 {
        let a = -FRAC_PI_2 + i as f32 * TAU / 32.0;
        let b = a + TAU / 32.0;
        for (lo, hi, r0, r1, col) in [(0.0, 0.065, r, r, edge), (0.065, 0.62*h, r, r, c),
                                       (0.62*h, h, r, 0.08, c)] {
            push_quad(out, mat, point(a,lo,r0), point(a,hi,r1), point(b,hi,r1), point(b,lo,r0), col);
        }
    }
}

fn append_debris_body_instanced<'a>(
    solid: &mut Vec<MeshVertex>,
    inst_items: &mut Vec<InstItem<'a>>,
    debris: &'a DebrisBody,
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
    let mat = Mat4::from_translation(rel_l)
        * Mat4::from_quat(rot_l)
        * Mat4::from_translation(Vec3::new(0.0, -mean_y, 0.0));
    let rev = catalog.revision;
    for p in &debris.parts {
        let Some(def) = catalog.part(&p.part_id) else { continue };
        if p.fairing_jettisoned && debris.parts.len() == 1 && debris.name.contains(" Fairing Half ") {
            let side = if debris.name.ends_with(" Half 2") { -1.0 } else { 1.0 };
            if let Some((r, h)) = def.modules.iter().find_map(|m| match m {
                PartModule::Fairing { fairing_radius_m, fairing_height_m, .. } =>
                    Some((*fairing_radius_m as f32, *fairing_height_m as f32)),
                _ => None,
            }) {
                append_fairing_half(solid, mat, r, h, side);
                continue;
            }
        }
        let mesh_key = part_mesh_key(p);
        let sym = p.symmetry_count.max(1) as usize;
        let base_pos = p.vessel_pos.as_vec3();
        let radial_r = (base_pos.x * base_pos.x + base_pos.z * base_pos.z).sqrt();
        let base_angle = base_pos.z.atan2(base_pos.x);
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
            let part_mat = mat * Mat4::from_translation(pos) * Mat4::from_rotation_y(-angle)
                * local_part_rotation(p);
            inst_items.push((mesh_key.clone(), rev, PartInstanceGpu::from_mat4(part_mat)));
        }
    }
}

/// Compute normalized `[0.0..=1.0]` blackbody thermal glow for one `RuntimePart` from its own
/// real `temperature_k`, material `def.max_temp_k`, and windward reentry exposure.
#[inline]
fn compute_part_thermal_glow(
    part: &RuntimePart,
    def: &PartDef,
    reentry_intensity: f32,
) -> f32 {
    let onset_k = 520.0_f64;
    let white_hot_k = (def.max_temp_k * 0.92).max(onset_k + 220.0);
    let temp_norm = ((part.temperature_k - onset_k) / (white_hot_k - onset_k)).clamp(0.0, 1.0) as f32;
    let wind_exp = if part.windward_exposure.is_finite() {
        part.windward_exposure.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let reentry_boost = if reentry_intensity > 0.01 && wind_exp > 0.05 {
        reentry_intensity * wind_exp * 0.22
    } else {
        0.0
    };
    (temp_norm + reentry_boost).clamp(0.0, 1.0)
}

#[derive(Debug, Clone, Copy)]
struct EngineFxSpec {
    thrust_vac_n: f64,
    thrust_sl_n: f64,
    plume_color_rgb: [f32; 3],
    plume_core_rgb: [f32; 3],
    soot_density: f32,
    steam_ratio: f32,
    smoke_color_rgb: [f32; 3],
    nozzle_exit_pressure_pa: f64,
}

fn extract_engine_fx_spec(def: &PartDef) -> Option<EngineFxSpec> {
    for m in &def.modules {
        if let PartModule::Engine {
            thrust_vac_n,
            thrust_sl_n,
            plume_color_rgb,
            plume_core_rgb,
            soot_density,
            steam_ratio,
            smoke_color_rgb,
            nozzle_exit_pressure_pa,
            ..
        } = m
        {
            return Some(EngineFxSpec {
                thrust_vac_n: *thrust_vac_n,
                thrust_sl_n: *thrust_sl_n,
                plume_color_rgb: *plume_color_rgb,
                plume_core_rgb: *plume_core_rgb,
                soot_density: *soot_density,
                steam_ratio: *steam_ratio,
                smoke_color_rgb: *smoke_color_rgb,
                nozzle_exit_pressure_pa: *nozzle_exit_pressure_pa,
            });
        }
    }
    None
}

#[derive(Clone, Copy)]
struct DeploymentPose {
    legs: f32,
    solar: f32,
}

thread_local! {
    static DEPLOYMENTS: std::cell::RefCell<HashMap<u64, (f64, DeploymentPose)>> =
        std::cell::RefCell::new(HashMap::new());
}

/// Visual travel runs on mission time, so it freezes on pause and follows the same
/// vessel when the player switches to its neighbour or an EVA suit.
fn deployment_pose(id: u64, now: f64, legs: bool, solar: bool) -> DeploymentPose {
    let target = DeploymentPose { legs: legs as u8 as f32, solar: solar as u8 as f32 };
    DEPLOYMENTS.with(|cache| {
        let mut cache = cache.borrow_mut();
        if cache.len() >= 128 && !cache.contains_key(&id) { cache.clear(); }
        let (last, pose) = cache.entry(id).or_insert((now, target));
        let dt = (now - *last) as f32;
        *last = now;
        if !(0.0..=3.0).contains(&dt) {
            *pose = target;
        } else {
            pose.legs += (target.legs - pose.legs).clamp(-dt / 0.8, dt / 0.8);
            pose.solar += (target.solar - pose.solar).clamp(-dt / 2.2, dt / 2.2);
        }
        let ease = |v: f32| v * v * (3.0 - 2.0 * v);
        DeploymentPose { legs: ease(pose.legs), solar: ease(pose.solar) }
    })
}

fn local_part_rotation(p: &RuntimePart) -> Mat4 {
    let [rx, ry, rz] = p.local_rotation_deg.map(f32::to_radians);
    Mat4::from_quat(glam::Quat::from_euler(glam::EulerRot::YXZ, ry, rx, rz))
}

/// Opposed hinged solar wings. The panels keep their true length as the hinges unfold.
fn append_solar_wings(out: &mut Vec<MeshVertex>, mount: Mat4, base: f32, extent: f32, open: f32) {
    if open < 0.001 { return; }
    let blue = [0.045, 0.125, 0.33, pack_mat_alpha(MAT_SOLAR_GLASS, 0.08)];
    let frame = [0.68, 0.72, 0.78, pack_mat_alpha(MAT_ALUMINUM, 0.0)];
    for sign in [-1.0_f32, 1.0] {
        let arm = 0.21 * extent;
        push_box(out, mount * Mat4::from_translation(Vec3::X * sign * (base + arm * 0.5)),
                 Vec3::new(arm, 0.06, 0.07), frame);
        let mut hinge = Vec3::X * sign * (base + arm);
        for i in 0..6 {
            let dir = if i % 2 == 0 { 1.0 } else { -1.0 };
            let angle = sign * dir * (1.0 - open) * 1.47;
            let turn = Mat4::from_rotation_z(angle);
            let d = turn.transform_vector3(Vec3::X * sign * (extent / 6.0));
            let panel = mount * Mat4::from_translation(hinge + d * 0.5) * turn;
            let width = extent * 0.315;
            push_box(out, panel, Vec3::new(extent * 0.16, 0.025, width), blue);
            push_box(out, panel * Mat4::from_translation(Vec3::X * sign * (extent / 12.0)),
                     Vec3::new(0.018, 0.04, width + 0.02), frame);
            hinge += d;
        }
    }
}

fn append_integrated_solar(out: &mut Vec<MeshVertex>, vessel: &Vessel, model: Mat4, open: f32) {
    if vessel.destroyed || open <= 0.0 || vessel.parts.iter().any(|p| p.part_id.starts_with("solar_")) {
        return;
    }
    let y = vessel.mass_props.top_extent_m as f32 * 0.45;
    append_solar_wings(out, model * Mat4::from_translation(Vec3::Y * y), 0.50, 3.2, open);
}

#[allow(clippy::too_many_arguments)]
fn append_runtime_part_instanced<'a>(
    inst_items: &mut Vec<InstItem<'a>>,
    solid: &mut Vec<MeshVertex>,
    additive: Option<&mut Vec<MeshVertex>>,
    lines: Option<&mut Vec<LineVertex>>,
    part: &'a RuntimePart,
    def: &PartDef,
    catalog_rev: u64,
    vessel_mat: Mat4,
    tint_rgba: [f32; 4],
    ambient_pressure_pa: f64,
    v_air_local: Vec3,
    anim_time_s: f32,
    landing_legs_deployed: bool,
) {
    append_runtime_part_instanced_with_fx(
        inst_items,
        solid,
        additive,
        lines,
        None,
        None,
        part,
        def,
        catalog_rev,
        vessel_mat,
        tint_rgba,
        ambient_pressure_pa,
        (ambient_pressure_pa / 101_325.0).clamp(0.0, 1.0),
        v_air_local,
        anim_time_s,
        DeploymentPose { legs: landing_legs_deployed as u8 as f32, solar: 0.0 },
    );
}

#[allow(clippy::too_many_arguments)]
fn append_runtime_part_instanced_with_fx<'a>(
    inst_items: &mut Vec<InstItem<'a>>,
    solid: &mut Vec<MeshVertex>,
    mut additive: Option<&mut Vec<MeshVertex>>,
    mut lines: Option<&mut Vec<LineVertex>>,
    mut active_nozzles: Option<&mut Vec<NozzleInput>>,
    mut ablation_sources: Option<&mut Vec<(Vec3, f32, f32)>>,
    part: &'a RuntimePart,
    def: &PartDef,
    catalog_rev: u64,
    vessel_mat: Mat4,
    tint_rgba: [f32; 4],
    ambient_pressure_pa: f64,
    atmo_frac: f64,
    v_air_local: Vec3,
    anim_time_s: f32,
    pose: DeploymentPose,
) {
    let sym = part.symmetry_count.max(1) as usize;
    let base_pos = part.vessel_pos.as_vec3();
    let radial_r = (base_pos.x * base_pos.x + base_pos.z * base_pos.z).sqrt();
    let base_angle = base_pos.z.atan2(base_pos.x);
    let fold = if def.id.contains("landing_leg") { 1.0 - pose.legs } else { 0.0 };
    let eng_spec = if part.engine_active && part.current_throttle > 0.01 {
        extract_engine_fx_spec(def)
    } else {
        None
    };
    let dims = part.dimensions(def);
    let part_r = (dims.max_radius() as f32).clamp(0.18, 6.0);
    let r_nozzle = (dims.radius_bottom as f32).max(0.28);
    let y_nozzle = -(dims.height as f32) * 0.5;
    let mesh_key = part_mesh_key(part);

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
        let leg_fold = if fold > 0.0 {
            Mat4::from_translation(Vec3::new(-0.14, 0.35, 0.0) * fold)
                * Mat4::from_rotation_z(0.68 * fold)
                * Mat4::from_scale(Vec3::ONE.lerp(Vec3::new(0.45, 0.85, 0.72), fold))
        } else {
            Mat4::IDENTITY
        };
        let user_rot = local_part_rotation(part);
        let part_mat = vessel_mat
            * Mat4::from_translation(pos)
            * Mat4::from_rotation_y(-angle)
            * user_rot
            * leg_fold;

        inst_items.push((
            mesh_key.clone(),
            catalog_rev,
            PartInstanceGpu::with_tint(part_mat, tint_rgba),
        ));

        if def.id.starts_with("solar_") {
            let mount_radius = dims.max_radius() as f32;
            append_solar_wings(solid, part_mat, mount_radius, mount_radius * 7.0, pose.solar);
        }

        // 3D Procedural Payload Fairing Clamshell Shroud (rendered until staged/jettisoned!)
        if !part.fairing_jettisoned {
            for m in &def.modules {
                if let PartModule::Fairing {
                    fairing_radius_m,
                    fairing_height_m,
                    ..
                } = m
                {
                    let fr = *fairing_radius_m as f32;
                    let fh = *fairing_height_m as f32;
                    let base_y = (dims.height as f32) * 0.5;
                    let cyl_h = fh * 0.62;
                    let cone_h = fh * 0.38;
                    let white_shell = [0.92, 0.93, 0.95, 0.0];
                    let band_col = [0.22, 0.25, 0.30, 0.0];
                    push_frustum(
                        solid,
                        part_mat * Mat4::from_translation(Vec3::new(0.0, base_y + cyl_h * 0.5, 0.0)),
                        fr,
                        fr,
                        cyl_h,
                        18,
                        white_shell,
                        white_shell,
                    );
                    push_frustum(
                        solid,
                        part_mat * Mat4::from_translation(Vec3::new(0.0, base_y + 0.08, 0.0)),
                        fr * 1.01,
                        fr * 1.01,
                        0.12,
                        18,
                        band_col,
                        band_col,
                    );
                    push_frustum(
                        solid,
                        part_mat * Mat4::from_translation(Vec3::new(0.0, base_y + cyl_h + cone_h * 0.5, 0.0)),
                        0.08,
                        fr,
                        cone_h,
                        18,
                        white_shell,
                        white_shell,
                    );
                }
            }
        }

        // Record active ablating parts for GPU heat-shield spark emission
        if part.ablation_rate_kg_s > 1e-4 {
            if let Some(ref mut abls) = ablation_sources {
                let part_center_local = part_mat.transform_point3(Vec3::ZERO);
                abls.push((part_center_local, part_r, part.ablation_rate_kg_s / (sym as f32)));
            }
        }

        // 3D Deployed Parachute Canopy + 8 taut shroud lines trailing opposite airflow (-v_air)
        if part.parachute_deployed && part.parachute_deploy_frac > 0.01 {
            if let Some(ref mut line_verts) = lines {
                let anchor_local = part_mat.transform_point3(Vec3::new(
                    0.0,
                    (dims.height as f32) * 0.48,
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

        // Real Prandtl-Meyer exhaust plume + physical nozzle input for StatefulFxSolver!
        if let Some(spec) = eng_spec {
            let thr = (part.current_throttle as f32).clamp(0.0, 1.0);
            let thrust_per_nozzle_n =
                ((spec.thrust_vac_n + (spec.thrust_sl_n - spec.thrust_vac_n) * atmo_frac)
                    * part.current_throttle)
                    .max(0.0) as f32;
            if let Some(ref mut nozzles) = active_nozzles {
                let nozzle_pos_local = part_mat.transform_point3(Vec3::new(0.0, y_nozzle, 0.0));
                let exhaust_dir_local = part_mat
                    .transform_vector3(Vec3::NEG_Y)
                    .normalize_or(Vec3::NEG_Y);

                nozzles.push(NozzleInput {
                    nozzle_pos_local,
                    exhaust_dir_local,
                    nozzle_radius_m: r_nozzle,
                    thrust_n: thrust_per_nozzle_n,
                    throttle: thr,
                    soot_density: spec.soot_density,
                    steam_ratio: spec.steam_ratio,
                    smoke_color_rgb: spec.smoke_color_rgb,
                    plume_color_rgb: spec.plume_color_rgb,
                });
            }

            if let Some(ref mut add_verts) = additive {
                append_exhaust_plume(
                    add_verts,
                    part_mat,
                    def,
                    thr,
                    spec.nozzle_exit_pressure_pa,
                    ambient_pressure_pa,
                    thrust_per_nozzle_n,
                    spec.plume_color_rgb,
                    spec.plume_core_rgb,
                    anim_time_s,
                    k,
                );
            }
        }
    }
}

/// Physical Prandtl-Meyer aerospace rocket exhaust plume driven by `compute_plume_expansion`:
/// - Sea-level over/near-expanded tight jet with crisp pulsing Mach shock diamonds
/// - High-altitude / vacuum under-expanded wide SpaceX-style twilight "jellyfish" bell
/// - High-intensity white-yellow inner combustion core (for HDR Bloom glow)
#[allow(clippy::too_many_arguments)]
fn append_exhaust_plume(
    add_verts: &mut Vec<MeshVertex>,
    part_mat: Mat4,
    def: &PartDef,
    throttle: f32,
    nozzle_exit_pressure_pa: f64,
    ambient_pressure_pa: f64,
    thrust_n: f32,
    plume_col: [f32; 3],
    core_col: [f32; 3],
    anim_time_s: f32,
    sym_idx: usize,
) {
    let thr = throttle.clamp(0.0, 1.0);
    let r_nozzle = (def.dimensions.radius_bottom as f32).max(0.28);
    let y_nozzle = -(def.dimensions.height as f32) * 0.5;
    let phase = sym_idx as f32 * 1.73;

    let dyn_p = compute_plume_expansion(
        nozzle_exit_pressure_pa,
        ambient_pressure_pa,
        r_nozzle,
        thrust_n,
    );
    let vac_t = ((dyn_p.expansion_ratio - 1.0) / 4.8).clamp(0.0, 1.0);

    let flicker_fast = 0.93 + 0.07 * (anim_time_s * 46.0 + phase).sin();
    let flicker_slow = 0.96 + 0.04 * (anim_time_s * 19.0 + phase * 1.4).cos();

    // Total plume length scales physically with nozzle size, throttle, and Prandtl-Meyer length_scale
    let plume_len = (2.8 + r_nozzle * 5.8)
        * (0.35 + 0.65 * thr)
        * flicker_fast
        * dyn_p.length_scale;

    // Vacuum tint subtly enriches high-altitude under-expanded bell toward violet-amber twilight glow
    // while preserving propellant identity (Methalox blue-violet, Kerolox gold-orange, Ion cyan).
    let vac_tint = [
        (plume_col[0] * 0.80 + 0.24 * vac_t).min(1.35),
        (plume_col[1] * (1.0 - 0.22 * vac_t) + 0.08 * vac_t).min(1.20),
        (plume_col[2] * 0.85 + 0.30 * vac_t).min(1.38),
    ];

    // 1. Outer Prandtl-Meyer shear envelope (two stacked frustums curving into a wide vacuum bell!)
    let mid_len = plume_len * (0.38 + 0.08 * vac_t);
    let tail_len = plume_len - mid_len;
    let exp = dyn_p.expansion_ratio;
    let r_throat = r_nozzle * 0.86;
    let r_mid = r_nozzle * (0.62 + 0.52 * exp);
    let r_tail = r_nozzle * (0.34 + 0.94 * exp);

    let alpha_k = dyn_p.outer_alpha;
    let outer_top_col = [
        vac_tint[0] * thr * (0.58 + 0.42 * alpha_k),
        vac_tint[1] * thr * (0.58 + 0.42 * alpha_k),
        vac_tint[2] * thr * (0.58 + 0.42 * alpha_k),
        1.0,
    ];
    let outer_mid_col = [
        vac_tint[0] * thr * (0.28 + 0.44 * alpha_k),
        vac_tint[1] * thr * (0.24 + 0.40 * alpha_k),
        vac_tint[2] * thr * (0.32 + 0.46 * alpha_k),
        1.0,
    ];
    let outer_tip_col = [
        vac_tint[0] * thr * (0.04 + 0.05 * vac_t),
        vac_tint[1] * thr * (0.03 + 0.04 * vac_t),
        vac_tint[2] * thr * (0.06 + 0.08 * vac_t),
        1.0,
    ];

    let mid_mat = part_mat * Mat4::from_translation(Vec3::new(0.0, y_nozzle - mid_len * 0.5, 0.0));
    push_open_frustum(
        add_verts,
        mid_mat,
        r_throat,
        r_mid,
        mid_len,
        14,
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
        14,
        outer_mid_col,
        outer_tip_col,
    );

    // 2. High-intensity white-yellow / propellant-tinted inner combustion core (HDR Bloom anchor!)
    let core_len = plume_len * (0.52 - 0.16 * vac_t) * flicker_slow;
    let core_r_top = r_nozzle * (0.52 + 0.14 * vac_t);
    let core_r_bot = r_nozzle * (0.14 + 0.28 * exp.min(3.5) * vac_t);
    let core_gain = (1.35 + 0.45 * thr) * thr;
    let core_top_col = [
        ((core_col[0] * 0.65 + 0.45) * core_gain).min(2.2),
        ((core_col[1] * 0.65 + 0.42) * core_gain).min(2.2),
        ((core_col[2] * 0.65 + 0.36) * core_gain).min(2.2),
        1.0,
    ];
    let core_bot_col = [
        plume_col[0] * thr * (0.34 + 0.22 * alpha_k),
        plume_col[1] * thr * (0.34 + 0.22 * alpha_k),
        plume_col[2] * thr * (0.38 + 0.24 * alpha_k),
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

    // 3. Pulsing Mach Shock Diamonds driven by real pressure-ratio shock-cell count & spacing
    if dyn_p.mach_diamond_count > 0 {
        let diamond_vis = (0.35 + 0.65 * alpha_k) * thr;
        let first_offset = (dyn_p.mach_diamond_spacing * 0.55).max(r_nozzle * 0.68);
        let spacing = dyn_p
            .mach_diamond_spacing
            .clamp(r_nozzle * 0.72, plume_len * 0.32);

        for i in 0..dyn_p.mach_diamond_count {
            let fi = i as f32;
            let decay = (1.0 - fi * 0.16).max(0.24);
            let shimmer = 0.84 + 0.16 * (anim_time_s * 54.0 - fi * 1.45 + phase).sin();
            let y_center = y_nozzle
                - first_offset
                - fi * spacing * (0.94 + 0.08 * (anim_time_s * 31.0 + fi).cos());
            let d_half_h = spacing * 0.42 * decay;
            let d_rad = r_nozzle * (0.42 - fi * 0.045).max(0.14) * (0.92 + 0.10 * shimmer);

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
    let m_concrete = pack_mat_alpha(MAT_CONCRETE, 0.0);
    let m_steel = pack_mat_alpha(MAT_TOWER_STEEL, 0.0);
    let m_lamp = pack_mat_alpha(MAT_EMISSIVE_LAMP, 0.88);
    let concrete_main = [0.46, 0.48, 0.51, m_concrete];
    let concrete_pad = [0.54, 0.56, 0.59, m_concrete];
    let safety_yellow = [0.88, 0.68, 0.14, m_concrete];
    let walkway_gray = [0.36, 0.39, 0.43, m_concrete];
    let steel_col = [0.32, 0.36, 0.42, m_steel];
    let steel_yellow = [0.88, 0.68, 0.14, m_steel];
    let catwalk_steel = [0.42, 0.46, 0.52, m_steel];
    let wall_panel = [0.30, 0.34, 0.40, m_concrete];
    let door_yellow = [0.76, 0.56, 0.14, m_steel];
    let skylight_glow = [0.84, 0.90, 0.96, m_lamp];
    let highbay_lamp = [0.95, 0.97, 1.0, m_lamp];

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
            steel_yellow,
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
            for k in -7..=7 {
                let z=col_dist*k as f32/7.;
                push_box(solid,Mat4::from_translation(Vec3::new(sx*(col_dist-3.1),y+0.55,z)),Vec3::new(0.075,0.9,0.075),steel_col);
                if k<7 {
                    let brace=Mat4::from_translation(Vec3::new(sx*(col_dist-0.7),y-3.7,z+col_dist/14.))
                        *Mat4::from_rotation_x(if k%2==0{0.44}else{-0.44});
                    push_box(solid,brace,Vec3::new(0.17,7.99,0.13),steel_col);
                }
            }
            // Yellow guardrail beam along inner catwalk edge
            push_box(
                solid,
                Mat4::from_translation(Vec3::new(sx * (col_dist - 3.1), y + 0.95, 0.0)),
                Vec3::new(0.14, 0.16, col_dist * 2.0),
                steel_yellow,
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
                    highbay_lamp,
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
            if rz == 0.0 { steel_yellow } else { steel_col },
        );
    }
}

// ============================================================================
// Upgraded Space Center Launchpad Complex
// ============================================================================

/// Append Launchpad 39A geometry with PBR material class tags and return the 4 floodlight
/// mast lamp-head positions in camera-relative render space.
fn append_launchpad(
    verts: &mut Vec<MeshVertex>,
    pad_pos: Vec3,
    pad_up: Vec3,
    anim_time_s: f32,
) -> [Vec3; 4] {
    let up = pad_up.normalize_or(Vec3::Y);
    let rot = glam::Quat::from_rotation_arc(Vec3::Y, up);
    let base_mat = Mat4::from_translation(pad_pos) * Mat4::from_quat(rot);

    let m_concrete = pack_mat_alpha(MAT_CONCRETE, 0.0);
    let m_tower = pack_mat_alpha(MAT_TOWER_STEEL, 0.0);
    let m_stainless = pack_mat_alpha(MAT_STAINLESS, 0.0);
    let m_aluminum = pack_mat_alpha(MAT_ALUMINUM, 0.0);
    let m_paint = pack_mat_alpha(MAT_WHITE_PAINT, 0.0);
    let m_lamp = pack_mat_alpha(MAT_EMISSIVE_LAMP, 0.95);

    // 1. Concrete octagonal pad deck with sloped embankment apron
    let apron = base_mat * Mat4::from_translation(Vec3::new(0.0, -1.35, 0.0));
    push_frustum(
        verts,
        apron,
        16.5,
        20.5,
        2.7,
        8,
        [0.48, 0.50, 0.52, m_concrete],
        [0.34, 0.36, 0.39, m_concrete],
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
        [0.38, 0.36, 0.31, m_concrete],
        [0.30, 0.32, 0.35, m_concrete],
    );

    // 2. Flame trench walls & dual-slope concrete exhaust blast deflector under launch mount
    let trench_col = [0.23, 0.25, 0.28, m_concrete];
    let deflector_col = [0.38, 0.35, 0.32, m_concrete];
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
        [0.28, 0.30, 0.35, m_tower],
        [0.20, 0.22, 0.26, m_tower],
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
            [0.34, 0.37, 0.42, m_tower],
        );
        // Red hydraulic clamp head + stainless horizontal jaw arm reaching inward toward rocket base
        push_box(
            verts,
            tower_base * Mat4::from_translation(Vec3::new(0.0, 5.3, 0.0)),
            Vec3::new(0.88, 0.72, 0.88),
            [0.78, 0.22, 0.16, m_aluminum],
        );
        push_box(
            verts,
            tower_base * Mat4::from_translation(Vec3::new(-1.1, 4.95, 0.0)),
            Vec3::new(1.8, 0.34, 0.38),
            [0.84, 0.66, 0.18, m_stainless],
        );
    }

    // 4. Red-and-white segmented umbilical service tower + swing arms
    let tower_levels = 5;
    let level_h = 4.6_f32;
    for lvl in 0..tower_levels {
        let y = 2.3 + (lvl as f32) * level_h;
        let col = if lvl % 2 == 0 {
            [0.78, 0.24, 0.18, m_tower]
        } else {
            [0.86, 0.87, 0.90, m_tower]
        };
        let t_mat = base_mat * Mat4::from_translation(Vec3::new(-8.2, y, 0.0));
        // Open steel structure, service deck, vertical conduits, guard rails and bracing.
        let frame=[0.22,0.245,0.265,m_tower];
        push_box(verts,t_mat*Mat4::from_translation(Vec3::Y*2.18),Vec3::new(3.35,0.23,3.35),frame);
        for side in 0..4 {
            let face=t_mat*Mat4::from_rotation_y(side as f32 * FRAC_PI_2);
            push_box(verts,face*Mat4::from_translation(Vec3::new(1.35,0.,1.35)),Vec3::new(0.21,level_h,0.21),col);
            for sign in [-1.0_f32,1.] {
                push_box(verts,face*Mat4::from_translation(Vec3::new(0.,0.,1.35))*Mat4::from_rotation_z(sign*0.555),Vec3::new(0.105,5.08,0.105),col);
                push_box(verts,face*Mat4::from_translation(Vec3::new(sign*1.52,2.60,1.52)),Vec3::new(0.055,0.96,0.055),frame);
            }
            push_box(verts,face*Mat4::from_translation(Vec3::new(0.,3.06,1.52)),Vec3::new(3.07,0.055,0.055),[0.76,0.53,0.12,m_tower]);
        }
        for i in -1..=1 {
            push_frustum(verts,t_mat*Mat4::from_translation(Vec3::new(i as f32*0.52,0.,0.)),0.21,0.21,level_h,8,frame,col);
        }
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
            [0.82, 0.84, 0.88, m_tower],
            [0.70, 0.72, 0.76, m_tower],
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
        [0.76, 0.78, 0.82, m_stainless],
        [0.64, 0.66, 0.70, m_stainless],
    );
    let blink = if (anim_time_s * 2.2).sin() > 0.0 {
        1.0_f32
    } else {
        0.22_f32
    };
    let red_beacon = [
        1.0 * blink,
        0.16 * blink,
        0.10 * blink,
        pack_mat_alpha(MAT_EMISSIVE_LAMP, 0.95),
    ];
    let floodlight_lamp = [1.0, 0.92, 0.78, m_lamp];

    let tower_top_pos = base_mat.transform_point3(Vec3::new(-8.2, 27.2, 0.0));
    push_uv_sphere(verts, tower_top_pos, 0.42, 8, 6, red_beacon);

    let mut floodlight_heads = [Vec3::ZERO; 4];
    for (k, head_slot) in floodlight_heads.iter_mut().enumerate() {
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
            [0.62, 0.64, 0.68, m_tower],
            [0.45, 0.47, 0.52, m_tower],
        );
        let lamp_pos = base_mat.transform_point3(Vec3::new(px, 7.35, pz));
        *head_slot = lamp_pos;
        push_uv_sphere(verts, lamp_pos, 0.32, 8, 6, floodlight_lamp);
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
        [0.44, 0.43, 0.40, m_concrete],
    );
    // Twin dark concrete crawler-transporter treadways
    for &tx in &[-4.4_f32, 4.4] {
        push_box(
            verts,
            base_mat * Mat4::from_translation(Vec3::new(tx, -2.28, crawler_center_z)),
            Vec3::new(3.2, 0.14, crawler_len),
            [0.28, 0.30, 0.32, m_concrete],
        );
    }

    // Distant iconic KSP Space Center Vehicle Assembly Building (VAB) silhouette at end of crawlerway!
    let vab_z = crawler_start - crawler_len - 22.0;
    // Main colossal high-bay block
    push_box(
        verts,
        base_mat * Mat4::from_translation(Vec3::new(0.0, 20.0, vab_z)),
        Vec3::new(42.0, 45.0, 38.0),
        [0.74, 0.76, 0.79, m_concrete],
    );
    // Dark vertical high-bay blast door strip facing the launchpad
    push_box(
        verts,
        base_mat * Mat4::from_translation(Vec3::new(0.0, 14.5, vab_z + 19.2)),
        Vec3::new(12.5, 32.0, 0.8),
        [0.22, 0.25, 0.30, m_tower],
    );
    // Iconic horizontal blue/orange Space Center roofline trim band
    push_box(
        verts,
        base_mat * Mat4::from_translation(Vec3::new(0.0, 38.5, vab_z)),
        Vec3::new(42.6, 3.6, 38.6),
        [0.22, 0.36, 0.58, m_paint],
    );
    // Low-bay wing & water-tower sphere beside VAB
    push_box(
        verts,
        base_mat * Mat4::from_translation(Vec3::new(29.0, 8.5, vab_z + 4.0)),
        Vec3::new(18.0, 22.0, 26.0),
        [0.64, 0.67, 0.72, m_concrete],
    );
    let wt_pos = base_mat.transform_point3(Vec3::new(-32.0, 14.5, vab_z + 24.0));
    push_frustum(
        verts,
        base_mat * Mat4::from_translation(Vec3::new(-32.0, 6.0, vab_z + 24.0)),
        0.9,
        1.4,
        17.0,
        8,
        [0.68, 0.70, 0.74, m_tower],
        [0.52, 0.54, 0.58, m_tower],
    );
    push_uv_sphere(verts, wt_pos, 4.2, 10, 7, [0.84, 0.86, 0.90, m_paint]);

    // 6. Cape-Canaveral / Starbase Spaceport Surroundings:
    //    - 4 tall perimeter lightning-protection masts around the pad
    //    - Twin white spherical LOX & CH4 cryogenic propellant storage spheres on steel tripods
    //    - Deep-space parabolic tracking dish beside the service road
    for &(lx, lz) in &[(-26.0_f32, -22.0_f32), (26.0, -22.0), (-26.0, 22.0), (26.0, 22.0)] {
        let mast_m = base_mat * Mat4::from_translation(Vec3::new(lx, 17.5, lz));
        push_frustum(
            verts,
            mast_m,
            0.16,
            0.42,
            39.0,
            6,
            [0.64, 0.67, 0.72, m_tower],
            [0.44, 0.47, 0.52, m_tower],
        );
        // Subtle red aviation marker at lightning-mast peak
        let tip = base_mat.transform_point3(Vec3::new(lx, 37.3, lz));
        push_uv_sphere(verts, tip, 0.34, 6, 5, red_beacon);
    }

    // Twin cryogenic LOX / CH4 storage spheres (southeast & southwest of the pad apron)
    for &(cx, cz, r_sphere, stripe_col) in &[
        (36.0_f32, -32.0_f32, 5.2_f32, [0.22, 0.52, 0.78, m_paint]),
        (48.0_f32, -24.0_f32, 4.4_f32, [0.76, 0.44, 0.20, m_paint]),
    ] {
        let sp_center = base_mat.transform_point3(Vec3::new(cx, r_sphere + 2.8, cz));
        push_uv_sphere(verts, sp_center, r_sphere, 12, 8, [0.88, 0.90, 0.92, m_paint]);
        // Equatorial identification band around cryo sphere
        push_frustum(
            verts,
            base_mat * Mat4::from_translation(Vec3::new(cx, r_sphere + 2.8, cz)),
            r_sphere * 1.015,
            r_sphere * 1.015,
            0.85,
            12,
            stripe_col,
            stripe_col,
        );
        // 4 vertical steel support legs + concrete pad
        push_frustum(
            verts,
            base_mat * Mat4::from_translation(Vec3::new(cx, -1.8, cz)),
            r_sphere * 1.25,
            r_sphere * 1.35,
            1.6,
            8,
            [0.36, 0.37, 0.39, m_concrete],
            [0.30, 0.31, 0.33, m_concrete],
        );
        for leg in 0..4 {
            let la = (leg as f32) * FRAC_PI_2 + FRAC_PI_4;
            let leg_m = base_mat
                * Mat4::from_translation(Vec3::new(
                    cx + la.cos() * r_sphere * 0.78,
                    r_sphere * 0.55,
                    cz + la.sin() * r_sphere * 0.78,
                ));
            push_frustum(
                verts,
                leg_m,
                0.22,
                0.28,
                r_sphere * 1.35 + 2.0,
                6,
                [0.44, 0.47, 0.52, m_tower],
                [0.36, 0.39, 0.44, m_tower],
            );
        }
    }

    // Telemetry & Tracking Station parabolic dish east of the crawlerway
    let dish_x = -46.0_f32;
    let dish_z = -74.0_f32;
    push_frustum(
        verts,
        base_mat * Mat4::from_translation(Vec3::new(dish_x, 3.8, dish_z)),
        1.6,
        2.3,
        10.5,
        8,
        [0.54, 0.57, 0.61, m_concrete],
        [0.42, 0.44, 0.48, m_concrete],
    );
    let dish_mat = base_mat
        * Mat4::from_translation(Vec3::new(dish_x, 10.6, dish_z))
        * Mat4::from_rotation_y(0.55)
        * Mat4::from_rotation_x(-0.62);
    push_frustum(
        verts,
        dish_mat,
        5.4,
        1.4,
        2.1,
        12,
        [0.86, 0.88, 0.91, m_aluminum],
        [0.64, 0.67, 0.72, m_aluminum],
    );

    floodlight_heads
}

// ============================================================================
// High-Craft Visual Flight FX:
// 1. Open-Ended Plume / Shock-Shell Frustum Helper
// 2. 3D Deployed Parachute Canopy + 8 Taut Shroud Lines
// 3. Dual-Layer Reentry Plasma Bow Shock & Ionization Wake
// (Volumetric smoke, sparks, cumulus clouds & Mach-1 vapor now live in `particles_gfx.rs`!)
// ============================================================================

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

/// Subtle distant hypersonic ionized wake tail (`heat_flux > 120 kW/m^2`) complementing the
/// true 3D per-part GPU Plasma-Shell pass (`geo.plasma_params` -> `draw_plasma_shell_pass`).
fn append_ionized_wake_tail(
    add_verts: &mut Vec<MeshVertex>,
    vessel_mat: Mat4,
    vessel: &Vessel,
    airflow_dir: Vec3,
    heat_flux_w_m2: f32,
    plasma_color: [f32; 3],
    anim_time_s: f32,
) {
    let intensity = ((heat_flux_w_m2 - 120_000.0) / 360_000.0).clamp(0.0, 1.0);
    if intensity <= 0.01 {
        return;
    }
    let flicker = 0.92 + 0.08 * (anim_time_s * 29.0).sin();
    let glow = intensity * flicker * 0.36;

    let vessel_up = (glam::Mat3::from_mat4(vessel_mat) * Vec3::Y).normalize_or(Vec3::Y);
    let v_air_hat = airflow_dir.try_normalize().unwrap_or(vessel_up);

    let top_y = (vessel.mass_props.top_extent_m - vessel.mass_props.com_body.y) as f32;
    let bot_y = (vessel.mass_props.bottom_extent_m - vessel.mass_props.com_body.y) as f32;
    let alignment = vessel_up.dot(v_air_hat);
    let trailing_dist = if alignment >= 0.0 {
        bot_y.abs() * alignment
    } else {
        top_y.abs() * (-alignment)
    }
    .clamp(0.6, 8.0);
    let craft_r = (vessel.mass_props.max_radius_m as f32).clamp(0.85, 4.2);

    let q = glam::Quat::from_rotation_arc(Vec3::Y, v_air_hat);
    let wake_start = -v_air_hat * (trailing_dist + 0.35);
    let wake_mat = Mat4::from_translation(wake_start) * Mat4::from_quat(q);
    let wake_len = craft_r * (4.5 + 5.5 * intensity) * (0.94 + 0.06 * (anim_time_s * 21.0).cos());

    let head_col = [
        plasma_color[0] * glow * 0.65,
        plasma_color[1] * glow * 0.55,
        plasma_color[2] * glow * 0.55,
        1.0,
    ];
    let tail_col = [0.0, 0.0, 0.0, 1.0];

    push_open_frustum(
        add_verts,
        wake_mat * Mat4::from_translation(Vec3::new(0.0, -wake_len * 0.5, 0.0)),
        craft_r * 0.95,
        craft_r * (1.75 + 0.55 * intensity),
        wake_len,
        14,
        head_col,
        tail_col,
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
            let m1 = part_meshes::get_or_build_part_mesh(def, catalog.revision);
            let m2 = part_meshes::get_or_build_part_mesh(def, catalog.revision);
            assert!(
                std::sync::Arc::ptr_eq(&m1, &m2),
                "Mesh cache missed for {}",
                def.id
            );
            assert_eq!(m1.vertices.len() % 3, 0, "Non-triangle vertex count for {}", def.id);
            let tris = m1.vertices.len() / 3;
            assert!(
                (24..=part_meshes::MAX_PART_TRIS).contains(&tris),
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
            (250..=2_600).contains(&avg_tris),
            "Average triangles per part ({avg_tris}) outside target 250-2600 range (min={min_tris}, max={max_tris})"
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
        assert!(
            !v2.instanced_batches.is_empty(),
            "VAB rocket parts must be routed through GPU instancing"
        );
    }

    #[test]
    fn deployed_hardware_follows_mission_time_and_shows_real_shell_halves() {
        let stowed = deployment_pose(7, 0.0, false, false);
        assert_eq!((stowed.legs, stowed.solar), (0.0, 0.0));
        let half = deployment_pose(7, 0.4, true, true);
        assert!((half.legs - 0.5).abs() < 1e-5 && half.solar > 0.0 && half.solar < 0.5);
        assert_eq!(deployment_pose(7, 0.4, true, true).solar, half.solar);
        let opened = deployment_pose(7, 2.5, true, true);
        assert_eq!((opened.legs, opened.solar), (1.0, 1.0));
        let mut panels = Vec::new();
        append_solar_wings(&mut panels, Mat4::IDENTITY, 0.5, 3.2, opened.solar);
        assert!(panels.iter().any(|v| v.pos[0] > 4.0));
        for sign in [-1.0, 1.0] {
            let mut half = Vec::new();
            append_fairing_half(&mut half, Mat4::IDENTITY, 1.5, 4.0, sign);
            assert!(half.iter().all(|v| v.pos[0] * sign >= -0.826));
            assert!(half.iter().any(|v| v.pos[1] > 2.0));
        }
    }

    #[test]
    fn solar_system_map_focus_renders_all_11_bodies() {
        let catalog = test_catalog();
        assert_eq!(catalog.bodies.len(), 11, "Expected 11-body solar system");
        let bp = catalog.vessels.get("orbital_starter").expect("orbital_starter");
        let world = SimWorld::new_on_launchpad(catalog.clone(), bp).expect("world");
        let sol = catalog.body("sol").expect("sol");
        let (_, _, _, def_d) = map_scale_for_body(sol);
        let mut cam = OrbitCamera::map_default(sol.radius_m);
        cam.distance = def_d;

        let sol_geo = build_map_scene_focused(&world, &cam, 16.0 / 9.0, "sol");
        assert!(
            !sol_geo.solid_vertices.is_empty(),
            "Heliocentric Sol map must render stars & planets"
        );
        assert!(
            sol_geo.line_vertices.len() > 200,
            "Heliocentric Sol map must draw planetary & lunar orbits"
        );
        let sol_params = build_map_planet_params_focused(&world, 0.0, "sol");
        assert!(
            !sol_params.enabled && sol_params.draw_stars && sol_params.is_map_mode,
            "Sol focus uses procedural star sphere + starfield + map mode (not Earth shader)"
        );
        let terran_params = build_map_planet_params_focused(&world, 0.0, "terran");
        assert!(
            terran_params.enabled && terran_params.is_map_mode,
            "Terran focus should enable Earth GPU planet shader + map mode"
        );
        let (_, min_d, max_d, def_d_check) = map_scale_for_body(sol);
        assert!(min_d >= 1_100.0 && def_d_check == 95_000.0 && max_d == 320_000.0);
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
            pad_fire.particles.len() > pad_idle.particles.len() + 80,
            "Launchpad exhaust smoke/steam + sparks should emit GPU soft-particles during ignition"
        );
        assert!(
            pad_fire.engine_light_col.length() > 0.5,
            "Active engine should emit dynamic orange exhaust point light"
        );
        assert!(
            pad_fire.additive_vertices.len() > pad_idle.additive_vertices.len() + 200,
            "Mach-diamond exhaust plume should emit rich additive geometry"
        );
        let fire_total_tris = (pad_fire.solid_vertices.len() + pad_fire.additive_vertices.len()) / 3;
        eprintln!(
            "Pad Ignition Flight tris: solid={} + additive={} = total {} tris",
            pad_fire.solid_vertices.len() / 3,
            pad_fire.additive_vertices.len() / 3,
            fire_total_tris
        );
        assert!(
            !pad_fire.instanced_batches.is_empty(),
            "Flight rocket parts should be rendered via GPU instancing"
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

        // 3. Reentry 3D GPU Plasma-Shell params (> 22 kW/m^2) + ionized wake tail (> 120 kW/m^2)
        let mut reentry_world = SimWorld::new_on_launchpad(catalog.clone(), bp).expect("world");
        reentry_world.aero_state.heat_flux_w_m2 = 180_000.0;
        reentry_world.aero_state.mach = 6.5;
        reentry_world.vessel.vel += glam::DVec3::new(0.0, -2400.0, 0.0);
        let reentry_scene = build_flight_scene(&reentry_world, &cam, 16.0 / 9.0, 3.0);
        assert!(
            reentry_scene.plasma_params.intensity > 0.5,
            "Reentry plasma_params should activate strongly at 180 kW/m^2 (got {})",
            reentry_scene.plasma_params.intensity
        );
        assert!(
            reentry_scene.plasma_params.mach >= 6.0,
            "Reentry plasma_params should forward real Mach number"
        );
        assert!(
            !reentry_scene.additive_vertices.is_empty(),
            "Severe reentry (> 120 kW/m^2) should emit subtle trailing ionized wake tail"
        );

        // 4. Vacuum flight above 35 km: ascent cloud deck culled cleanly
        let mut orbit_world = SimWorld::new_on_launchpad(catalog.clone(), bp).expect("world");
        let up = orbit_world.vessel.pos.normalize();
        orbit_world.vessel.pos = up * (orbit_world.body().radius_m + 120_000.0);
        orbit_world.last_atmo.pressure_ratio = 0.0;
        orbit_world.last_atmo.pressure_pa = 0.0;
        let orbit_scene = build_flight_scene(&orbit_world, &cam, 16.0 / 9.0, 4.0);
        assert!(
            orbit_scene.solid_vertices.len() < pad_idle.solid_vertices.len(),
            "High-altitude orbital flight should cull launchpad & ascent cloud deck"
        );
    }

    #[test]
    fn v10_physics_fx_plasma_per_part_heat_mach_and_stateful_solver() {
        let catalog = test_catalog();
        let bp = catalog.vessels.get("orbital_starter").expect("orbital_starter");
        let cam = OrbitCamera::flight_default();

        // 1. Per-part thermal glow produces distinct per-instance heat tints (hot vs cold parts)
        let mut heat_world = SimWorld::new_on_launchpad(catalog.clone(), bp).expect("world");
        assert!(heat_world.vessel.parts.len() >= 2);
        heat_world.vessel.parts[0].temperature_k = 300.0;
        heat_world.vessel.parts[0].windward_exposure = 0.0;
        let hot_uid = heat_world.vessel.parts[1].uid;
        let hot_part_id = heat_world.vessel.parts[1].part_id.clone();
        heat_world.vessel.parts[1].temperature_k = 1650.0;
        heat_world.vessel.parts[1].windward_exposure = 1.0;
        heat_world.vessel.parts[1].ablation_rate_kg_s = 0.35;
        heat_world.aero_state.heat_flux_w_m2 = 210_000.0;
        heat_world.aero_state.mach = 7.2;
        heat_world.vessel.vel += glam::DVec3::new(0.0, -2100.0, 0.0);

        let mut solver = StatefulFxSolver::new();
        let mut geo = SceneGeometry::default();
        build_flight_scene_with_fx_into(
            &heat_world,
            &cam,
            16.0 / 9.0,
            1.0,
            Some(&mut solver),
            0.05,
            &mut geo,
        );

        // Plasma-shell params active and carrying body's atmospheric plasma color
        assert!(geo.plasma_params.intensity > 0.65);
        assert!((geo.plasma_params.mach - 7.2).abs() < 1e-3);
        let expected_col = heat_world
            .body()
            .atmosphere
            .as_ref()
            .unwrap()
            .plasma_color_rgb;
        assert_eq!(geo.plasma_params.plasma_color, expected_col);

        // Cold part has zero heat tint; hot part has strong positive heat tint!
        let cold_part_id = &heat_world.vessel.parts[0].part_id;
        assert_ne!(cold_part_id, &hot_part_id, "test requires two distinct part ids");
        let cold_batch = geo
            .instanced_batches
            .iter()
            .find(|b| b.part_id == *cold_part_id)
            .expect("cold part batch");
        let hot_batch = geo
            .instanced_batches
            .iter()
            .find(|b| b.part_id == hot_part_id)
            .expect("hot part batch");
        assert!(
            cold_batch.instances.iter().all(|i| i.tint_rgba[3] <= 0.01),
            "Cold 300K shadowed part must not glow (got {:?})",
            cold_batch.instances[0].tint_rgba
        );
        assert!(
            hot_batch.instances.iter().any(|i| i.tint_rgba[3] > 0.65),
            "Hot 1650K windward part (uid={hot_uid}) must emit strong per-part heat tint (got {:?})",
            hot_batch.instances[0].tint_rgba
        );

        // Ablation sparks emitted into StatefulFxSolver and exported to SoftParticle buffer
        assert!(
            solver.active_count() > 0,
            "Ablating part must spawn sparks in StatefulFxSolver"
        );
        assert!(
            geo.particles.len() >= solver.active_count(),
            "StatefulFxSolver particles must export into geo.particles"
        );

        // 2. Active pad ignition populates StatefulFxSolver with nozzle trails + trench impingement
        let mut pad_world = SimWorld::new_on_launchpad(catalog.clone(), bp).expect("world");
        pad_world.vessel.throttle = 1.0;
        pad_world.trigger_stage();
        for _ in 0..10 {
            pad_world.step_physics_tick(1.0 / 60.0);
        }

        let mut pad_solver = StatefulFxSolver::new();
        let mut pad_geo = SceneGeometry::default();
        for step in 0..8 {
            build_flight_scene_with_fx_into(
                &pad_world,
                &cam,
                16.0 / 9.0,
                0.25 + step as f32 * 0.05,
                Some(&mut pad_solver),
                0.05,
                &mut pad_geo,
            );
        }
        assert!(
            pad_solver.active_count() >= 12,
            "Pad ignition via StatefulFxSolver should emit trench + trail particles (got {})",
            pad_solver.active_count()
        );
        assert!(
            pad_geo.particles.len() >= pad_solver.active_count(),
            "Pad particles must include StatefulFxSolver output"
        );
        assert_eq!(
            pad_geo.plasma_params.intensity, 0.0,
            "Pad ignition without reentry heating must leave plasma_params inactive"
        );

        // 3. Real Mach shock cones + Prandtl-Glauert vapor cone at transonic/supersonic flight
        let mut mach_world = SimWorld::new_on_launchpad(catalog.clone(), bp).expect("world");
        mach_world.aero_state.mach = 1.06;
        mach_world.aero_state.dynamic_pressure_pa = 22_000.0;
        mach_world.last_atmo.density_kg_m3 = 0.72;
        mach_world.vessel.vel += glam::DVec3::new(0.0, 350.0, 0.0);
        let mach_geo = build_flight_scene(&mach_world, &cam, 16.0 / 9.0, 2.0);
        assert!(
            !mach_geo.additive_vertices.is_empty(),
            "Supersonic flight (M=1.06, q=22kPa) should emit physical Mach shock cones"
        );
        assert!(
            mach_geo
                .particles
                .iter()
                .any(|p| (p.params[3] - crate::particles_gfx::PARTICLE_KIND_MACH_VAPOR).abs() < 0.1),
            "Transonic humid flight should emit Prandtl-Glauert vapor skirt particles"
        );
    }

    #[test]
    fn v14_w4b_cdlod_boulders_jovian_rings_vab_ghost_and_lighting_env() {
        use self::part_meshes::unpack_mat_alpha;
        let catalog = test_catalog();
        let bp = catalog.vessels.get("orbital_starter").expect("orbital_starter");
        let cam = OrbitCamera::flight_default();

        // 1. Seamless Sphere<->CDLOD switch on Selene + 3D Instanced Boulders (0.45 R threshold)
        let mut selene_world = SimWorld::new_on_launchpad(catalog.clone(), bp).expect("world");
        selene_world.body_id = "selene".into();
        let r_selene = selene_world.body().radius_m;

        // Low altitude (500 m < 0.45 R): CDLOD owns the planet pixels & spawns instanced boulders
        selene_world.vessel.pos = glam::DVec3::new(r_selene + 500.0, 0.0, 0.0);
        let low_geo = build_flight_scene(&selene_world, &cam, 16.0 / 9.0, 0.5);
        assert!(low_geo.quadtree_active, "Selene at 500 m must activate dedicated CDLOD");
        assert!(!low_geo.quadtree_surface_verts.is_empty());
        assert!(!low_geo.quadtree_surface_indices.is_empty());
        assert!(
            low_geo
                .instanced_batches
                .iter()
                .any(|b| (b.part_id == SCATTER_MESH_ROCK_ID || b.part_id == SCATTER_MESH_ICE_ID)
                    && !b.instances.is_empty()),
            "Selene low-alt CDLOD must emit instanced 3D boulders"
        );
        assert_eq!(low_geo.planet_bounce, Vec3::new(0.24, 0.25, 0.27));

        // High altitude (120 km > 0.45 * 200 km = 90 km): orbital sphere owns planet cleanly
        selene_world.vessel.pos = glam::DVec3::new(r_selene + 120_000.0, 0.0, 0.0);
        let high_geo = build_flight_scene(&selene_world, &cam, 16.0 / 9.0, 0.5);
        assert!(
            !high_geo.quadtree_active && high_geo.quadtree_surface_verts.is_empty(),
            "Selene above 0.45 R must hand planet back to orbital sphere"
        );

        // 2. Jovian rings visibility: far_plane strictly > planet_center.len + planet_radius_scaled * 2.55
        let mut jovian_world = SimWorld::new_on_launchpad(catalog.clone(), bp).expect("world");
        jovian_world.body_id = "jovian".into();
        let r_jov = jovian_world.body().radius_m;
        for alt_km in [1_500.0_f64, 4_500.0, 14_000.0, 40_000.0] {
            jovian_world.vessel.pos = glam::DVec3::new(r_jov + alt_km * 1_000.0, 0.0, 0.0);
            let p_params = build_flight_planet_params(&jovian_world, 0.0);
            let j_geo = build_flight_scene(&jovian_world, &cam, 16.0 / 9.0, 0.0);
            assert!(p_params.has_rings);
            assert!(!j_geo.quadtree_active, "Gas giant Jovian never activates terrain CDLOD");
            let required_far = p_params.center.length() + p_params.radius * 2.55;
            assert!(
                j_geo.far_plane > required_far,
                "Jovian at {alt_km} km: far_plane ({}) must exceed center+2.55*R ({required_far})",
                j_geo.far_plane
            );
        }

        // 3. Parked VAB subtree ghost radial symmetry rotates around parked.world_pos (not world origin)
        let mut ghost_geo = SceneGeometry::default();
        let parked_root = Vec3::new(7.5, -2.0, 3.0);
        let fin_offset = Vec3::new(1.1, -1.0, 0.0);
        let parked_parts = vec![
            ("tank_small".to_string(), parked_root, glam::Quat::IDENTITY, 1_u8),
            (
                "fin_delta".to_string(),
                parked_root + fin_offset,
                glam::Quat::IDENTITY,
                4_u8,
            ),
        ];
        append_vab_floating_ghost_transforms(&mut ghost_geo, &catalog, &parked_parts, false, false);
        assert!(!ghost_geo.solid_vertices.is_empty());
        for v in &ghost_geo.solid_vertices {
            let p = Vec3::from_array(v.pos);
            let dist_xz = Vec3::new(p.x - parked_root.x, 0.0, p.z - parked_root.z).length();
            assert!(
                dist_xz < 4.0,
                "Parked symmetric ghost vertex scattered away from parked_root ({parked_root:?}): p={p:?} dist_xz={dist_xz}"
            );
        }

        // 4. VAB interior material tags + 4 studio spot lights
        let vab_cam = OrbitCamera::hangar_default();
        let vab_geo = build_hangar_scene(bp, &catalog, None, false, &vab_cam, 16.0 / 9.0);
        assert_eq!(vab_geo.spot_count, 4);
        assert_eq!(vab_geo.spot_color, Vec3::new(1.5, 1.55, 1.65));
        assert_eq!(vab_geo.sun_vis, 1.0);
        assert_eq!(vab_geo.planet_bounce, Vec3::new(0.42, 0.46, 0.54));
        let has_mat = |verts: &[MeshVertex], target: u8| {
            verts.iter().any(|v| unpack_mat_alpha(v.color[3]).0 == target)
        };
        assert!(has_mat(&vab_geo.solid_vertices, MAT_CONCRETE));
        assert!(has_mat(&vab_geo.solid_vertices, MAT_TOWER_STEEL));
        assert!(has_mat(&vab_geo.solid_vertices, MAT_EMISSIVE_LAMP));

        // 5. Launchpad 39A material tags + night floodlights + zero sun_vis at midnight
        let mut night_world = SimWorld::new_on_launchpad(catalog.clone(), bp).expect("world");
        // Rotate planet by 180 deg so Launchpad 39A faces away from the Sun (midnight)
        night_world.mission_time_s = night_world.body().rotation_period_s * 0.5;
        let (pad_pos_w, pad_up_w) = night_world.launchpad_world_pose();
        night_world.vessel.pos = pad_pos_w + pad_up_w * 4.0;
        let night_geo = build_flight_scene(&night_world, &cam, 16.0 / 9.0, 1.0);
        assert!(night_geo.quadtree_active, "Terran must render the physical terrain under the pad");
        assert!(!night_geo.quadtree_surface_indices.is_empty());
        assert!(night_geo.sun_vis < 0.05, "Midnight launchpad must have sun_vis ~ 0 (got {})", night_geo.sun_vis);
        assert_eq!(night_geo.spot_count, 4, "Night launchpad must turn on all 4 stadium floodlights");
        assert!(night_geo.spot_color.x > 0.9, "Night floodlight intensity should illuminate rocket & pad");
        assert!(has_mat(&night_geo.solid_vertices, MAT_CONCRETE));
        assert!(has_mat(&night_geo.solid_vertices, MAT_TOWER_STEEL));
        assert!(has_mat(&night_geo.solid_vertices, MAT_STAINLESS));
        assert!(has_mat(&night_geo.solid_vertices, MAT_EMISSIVE_LAMP));
    }

    fn world_at(catalog: &std::sync::Arc<GameCatalog>, body_id: &str, pos_dir: DVec3, alt_m: f64) -> SimWorld {
        let bp = catalog.vessels.get("orbital_starter").expect("orbital_starter");
        let mut world = SimWorld::new_on_launchpad(catalog.clone(), bp).expect("world");
        world.body_id = body_id.into();
        world.mission_time_s = 40_000.0;
        world.vessel.pos = pos_dir.normalize() * (world.body().radius_m + alt_m);
        world
    }

    #[test]
    fn neighbor_planets_and_moons_fill_the_flight_sky() {
        let catalog = test_catalog();
        let cam = OrbitCamera::flight_default();
        let color = |id: &str| catalog.body(id).unwrap().surface_color;
        let sky = |world: &SimWorld| build_flight_scene(world, &cam, 16.0 / 9.0, 0.0).neighbor_bodies;
        // Position of a child body relative to its parent, straight from its own Kepler orbit
        let orbit_pos = |id: &str, t: f64| {
            let b = catalog.body(id).unwrap();
            let mu = catalog.body(b.parent_id.as_deref().unwrap()).unwrap().mu_m3_s2;
            sim_core::orbit::body_orbit_state_at(b.orbit.as_ref().unwrap(), mu, t).0
        };

        // Earthrise: standing on Selene's near side, blue Terran hangs at the zenith at its true size
        let to_terran = -orbit_pos("selene", 40_000.0);
        let selene = world_at(&catalog, "selene", to_terran, 2_000.0);
        let bodies = sky(&selene);
        let terran = bodies.iter().find(|n| n.primary_color == color("terran")).expect("Terran over Selene");
        assert!(terran.dir.dot(Vec3::Y) > 0.9999, "Terran must be overhead, got {}", terran.dir);
        assert!(terran.has_atmo && !terran.has_rings && terran.body_style == 0);
        let dist = to_terran.length() - selene.vessel.pos.length();
        assert!((terran.angular_radius as f64 - (600_000.0 / dist).atan()).abs() < 1e-5);
        // ...and below the horizon from the far side
        let far_side = sky(&world_at(&catalog, "selene", -to_terran, 2_000.0));
        assert!(far_side.iter().any(|n| n.primary_color == color("terran") && n.dir.y < -0.9999));

        // Ringed Jovian spans ~25 deg over Thalassa and stays large over Cryon
        for (moon, min_deg, max_deg) in [("thalassa", 24.0, 27.0), ("cryon", 9.0, 11.0)] {
            let bodies = sky(&world_at(&catalog, moon, DVec3::new(0.3, 0.2, -0.9), 5_000.0));
            let jovian = bodies.iter().find(|n| n.has_rings).expect("Jovian");
            let span_deg = 2.0 * jovian.angular_radius.to_degrees();
            assert!((min_deg..max_deg).contains(&span_deg), "Jovian over {moon}: {span_deg} deg");
            assert_eq!((jovian.body_style, jovian.primary_color), (3, color("jovian")));
        }

        // Moons are sorted far-to-near, the tiny one inflated to a readable disc; never Sol or self
        let bodies = sky(&world_at(&catalog, "terran", DVec3::X, 200_000.0));
        let seen: Vec<_> = bodies.iter().map(|n| n.primary_color).collect();
        assert_eq!(seen, [color("glacies"), color("selene")]);
        assert_eq!(bodies[0].angular_radius, 0.008);
        assert!((0.014..0.020).contains(&bodies[1].angular_radius));
        assert!(!bodies[1].has_atmo && bodies[1].body_style == 5);
        let seen: Vec<_> = sky(&world_at(&catalog, "ares", DVec3::X, 9_000.0)).iter().map(|n| n.primary_color).collect();
        assert_eq!(seen, [color("deimos")]);

        // In solar orbit a planet only shows up near its real encounter, at its real size
        let mut solar = world_at(&catalog, "sol", DVec3::X, 3.0e10);
        assert!(sky(&solar).is_empty());
        solar.vessel.pos = orbit_pos("ares", solar.mission_time_s) + DVec3::Y * 6.0e7;
        let near_ares = sky(&solar);
        assert_eq!(near_ares.len(), 1);
        assert!((near_ares[0].angular_radius - 320_000.0 / 6.0e7).abs() < 1e-5);

        // Reused buffers never leak the sky into the map
        let mut geo = build_flight_scene(&selene, &cam, 16.0 / 9.0, 0.0);
        assert!(!geo.neighbor_bodies.is_empty());
        build_map_scene_focused_into(&selene, &cam, 16.0 / 9.0, "selene", None, &mut geo);
        assert!(geo.neighbor_bodies.is_empty());
    }

    #[test]
    fn eva_vessel_renders_as_astronaut_standing_on_the_ground() {
        use self::part_meshes::unpack_mat_alpha;
        let catalog = test_catalog();
        let cam = OrbitCamera::flight_default();
        let bp = catalog.vessels.get("orbital_starter").expect("orbital_starter");
        let mut world = SimWorld::new_on_launchpad(catalog.clone(), bp).expect("world");
        let ship_id = world.universe.active_vessel_id;
        let eva_id = world.spawn_eva_astronaut().expect("EVA");
        for _ in 0..30 {
            world.step_physics_tick(1.0 / 60.0);
        }
        assert!(world.vessel.landed);

        let batch = |geo: &SceneGeometry, id: &str| -> Vec<Mat4> {
            geo.instanced_batches
                .iter()
                .filter(|b| b.part_id == id)
                .flat_map(|b| b.instances.iter().map(|i| Mat4::from_cols_array_2d(&i.model_cols)))
                .collect()
        };
        let mut geo = SceneGeometry::default();
        build_flight_scene_into(&world, &cam, 16.0 / 9.0, 0.0, &mut geo);
        let suits = batch(&geo, EVA_ASTRONAUT_MESH_ID);
        assert_eq!(suits.len(), 1, "active EVA vessel must render as exactly one astronaut");
        assert!(batch(&geo, "probe_octo").is_empty(), "no probe core inside the suit");
        assert!(geo
            .instanced_batches
            .iter()
            .all(|b| b.part_id != EVA_ASTRONAUT_MESH_ID || b.catalog_rev == EVA_ASTRONAUT_MESH_REV));

        // Boot soles rest on the very terrain height physics holds the vessel above
        let dir_bf = glam::DQuat::from_rotation_y(-world.planet_rotation_rad()) * world.vessel.pos.normalize();
        let ground_r = world.body().radius_m
            + sim_core::terrain_height_at(world.body(), dir_bf, world.launchpad_up_body_fixed);
        let soles = suits[0].transform_point3(Vec3::new(0.0, EVA_ASTRONAUT_FEET_Y, 0.0));
        let gap_m = world.vessel.pos.length() + soles.y as f64 - ground_r;
        assert!(gap_m.abs() < 0.01, "boots float {gap_m:.3} m above the ground");

        // A suit spawns with `solar_deployed` but must not sprout the ship's solar wings
        assert!(world.solar_deployed);
        world.vessel.pos *= 1.5;
        build_flight_scene_into(&world, &cam, 16.0 / 9.0, 0.0, &mut geo);
        assert!(geo.solid_vertices.iter().all(|v| unpack_mat_alpha(v.color[3]).0 != MAT_SOLAR_GLASS));
        world.vessel.pos /= 1.5;

        // Back in the ship, the astronaut stays visible outside as a background vessel
        world.switch_to_vessel(ship_id).expect("switch back");
        build_flight_scene_into(&world, &cam, 16.0 / 9.0, 0.0, &mut geo);
        assert_eq!(batch(&geo, EVA_ASTRONAUT_MESH_ID).len(), 1);
        assert_eq!(batch(&geo, "pod_mk1").len(), bp.parts.iter().filter(|p| p.part_id == "pod_mk1").count());

        // A multi-part ship is never mistaken for a suit, whatever it is called
        let mut ship = world.vessel.clone();
        ship.name = "EVA Astronaut Ferry".into();
        assert!(!is_eva_astronaut(&ship));
        assert!(world.universe.vessels.iter().any(|v| v.id == eva_id && is_eva_astronaut(&v.vessel)));
    }

    #[test]
    fn resized_tanks_use_scaled_meshes_in_vab_flight_debris_and_ghosts() {
        let catalog = test_catalog();
        let mut bp = catalog.vessels.get("orbital_starter").expect("orbital_starter").clone();
        let (uid, tank_id) = bp
            .parts
            .iter()
            .find(|p| catalog.part(&p.part_id).unwrap().category == PartCategory::Tank)
            .map(|p| (p.uid, p.part_id.clone()))
            .expect("tank");
        assert!(sim_core::craft::set_tank_scale(&mut bp, uid, 1.5, 2.0, &catalog));
        let key = format!("{tank_id}@r150h200");
        let count = |geo: &SceneGeometry, id: &str| -> usize {
            geo.instanced_batches.iter().filter(|b| b.part_id == id).map(|b| b.instances.len()).sum()
        };

        // Every key the mesh builder can emit resolves back to the same part and scale
        for r in 50..=200_u16 {
            for h in 40..=300_u16 {
                let (rs, hs) = (f32::from(r) / 100.0, f32::from(h) / 100.0);
                let k = scaled_part_mesh_key(&tank_id, rs, hs);
                let (def, r2, h2) = resolve_part_mesh_key(&catalog, &k).expect("resolvable key");
                assert_eq!((def.id.as_str(), r2, h2), (tank_id.as_str(), rs, hs), "{k}");
            }
        }
        for junk in ["", "@", "@r1h1", "tank@r150", "tank@r15ah200", "tank@r+50h200", "no_such_part@r150h200"] {
            assert!(resolve_part_mesh_key(&catalog, junk).is_none(), "{junk:?}");
        }
        let (pod, r, h) = resolve_part_mesh_key(&catalog, "pod_mk1@r150h200").unwrap();
        assert_eq!((pod.id.as_str(), r, h), ("pod_mk1", 1.0, 1.0), "only tanks are procedural");

        // VAB: the resized tank gets its own batch, everything else keeps its borrowed catalog id
        let vab_cam = OrbitCamera::hangar_default();
        let mut geo = build_hangar_scene(&bp, &catalog, None, false, &vab_cam, 16.0 / 9.0);
        assert_eq!(count(&geo, &key), 1);
        let vessel = Vessel::from_blueprint(&bp, &catalog).expect("vessel");
        for p in &vessel.parts {
            assert_eq!(matches!(part_mesh_key(p), Cow::Owned(_)), p.uid == uid, "{}", p.part_id);
        }

        // Dragging the resize slider must not pile up one dead batch per step
        let batches = geo.instanced_batches.len();
        for step in 101..180 {
            assert!(sim_core::craft::set_tank_scale(&mut bp, uid, f64::from(step) / 100.0, 2.0, &catalog));
            let v = Vessel::from_blueprint(&bp, &catalog).expect("vessel");
            build_hangar_scene_v2_into(Some(&v), &catalog, None, None, None, &[], false, &vab_cam, 16.0 / 9.0, &mut geo);
        }
        assert_eq!(geo.instanced_batches.len(), batches);
        assert_eq!(count(&geo, &format!("{tank_id}@r179h200")), 1);
        assert!(sim_core::craft::set_tank_scale(&mut bp, uid, 1.5, 2.0, &catalog));

        // Flight: active vessel, spent-stage debris and background vessels alike
        let cam = OrbitCamera::flight_default();
        let mut world = SimWorld::new_on_launchpad(catalog.clone(), &bp).expect("world");
        assert_eq!(count(&build_flight_scene(&world, &cam, 16.0 / 9.0, 0.0), &key), 1);
        let v = &world.vessel;
        world.debris.push(DebrisBody {
            id: 99,
            name: "Spent stage".into(),
            parts: v.parts.clone(),
            pos: v.pos * 1.0001,
            vel: v.vel,
            rot: v.rot,
            ang_vel: DVec3::ZERO,
            mass_kg: 1_000.0,
            drag_area: 1.0,
            age_s: 0.0,
        });
        assert_eq!(count(&build_flight_scene(&world, &cam, 16.0 / 9.0, 0.0), &key), 2);
        world.spawn_eva_astronaut().expect("EVA turns the ship into a background vessel");
        world.debris.clear();
        assert_eq!(count(&build_flight_scene(&world, &cam, 16.0 / 9.0, 0.0), &key), 1);

        // Ghosts: both the snapped preview and free-floating holograms honour a scaled key
        let size = |verts: &[MeshVertex]| {
            let (lo, hi) = verts
                .iter()
                .map(|v| Vec3::from_array(v.pos))
                .fold((Vec3::MAX, Vec3::MIN), |(lo, hi), p| (lo.min(p), hi.max(p)));
            hi - lo
        };
        let def = catalog.part(&tank_id).unwrap();
        let floating = |id: &str| {
            let mut g = SceneGeometry::default();
            let part = [(id.to_string(), Vec3::ZERO, glam::Quat::IDENTITY, 1_u8)];
            append_vab_floating_ghost_transforms(&mut g, &catalog, &part, false, false);
            size(&g.additive_vertices)
        };
        let snapped = |id: &str| {
            let ghost = VabGhostPreview {
                part_id: id.to_string(),
                parent_uid: 1,
                attach_mode: AttachMode::Bottom,
                local_offset: [0.0, -5.0, 0.0],
                symmetry_count: 1,
                valid: true,
            };
            let g = build_hangar_scene_v2(&bp, &catalog, None, None, Some(&ghost), &[], false, &vab_cam, 1.0);
            size(&g.additive_vertices)
        };
        let (plain, scaled) = (floating(&tank_id), floating(&key));
        assert!((plain.y - def.dimensions.height as f32).abs() < 5e-3);
        assert!((scaled.y - 2.0 * def.dimensions.height as f32).abs() < 5e-3);
        assert!(scaled.x > plain.x * 1.35);
        assert!((snapped(&key) - scaled).length() < 1e-2 && (snapped(&tank_id) - plain).length() < 1e-2);
    }
}
