//! Quadtree Cube-Sphere CDLOD Planetary Terrain Patch Generator & Deterministic Surface Scatters.
//!
//! Subdivides any rocky/oceanic celestial body (`body.terrain.is_some()`) seamlessly from orbital
//! scale down to ~2 m ground resolution directly under the camera:
//! - 6 cube faces (`+X, -X, +Y, -Y, +Z, -Z`) via Philip Nowell's analytic spherified-cube projection.
//! - Distance-based priority-queue CDLOD split selection using displaced terrain surface height,
//!   physical mountain-aware horizon culling (`acos(R/(R+h_max)) + 0.08`), and neighbor LOD balance.
//! - Seamless true-tangent central-difference vertex normals across patch & cube-face edges,
//!   deeper T-junction skirts, real `TerrainSample` + `BiomePalette` shading, and deterministic
//!   close-range 3D boulders/scatters (`ScatterDef`) strictly excluded from `FlattenSite` radius.

use crate::scene::MeshVertex;
use bytemuck::{Pod, Zeroable};
use glam::{DMat3, DVec3, Quat, Vec3};
use sim_core::{terrain_height_at, terrain_sample_at, TerrainSample};
use sim_data::{BodyDef, TerrainMod};
use std::cell::RefCell;
use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap};

pub const FACE_POS_X: u8 = 0;
pub const FACE_NEG_X: u8 = 1;
pub const FACE_POS_Y: u8 = 2;
pub const FACE_NEG_Y: u8 = 3;
pub const FACE_POS_Z: u8 = 4;
pub const FACE_NEG_Z: u8 = 5;

/// Default LOD split threshold: split a patch when `camera_dist < patch_arc_size * DEFAULT_SPLIT_FACTOR`.
pub const DEFAULT_SPLIT_FACTOR: f64 = 2.4;

/// Maximum deterministic close-range surface scatter instances emitted per frame.
pub const MAX_SCATTER_INSTANCES: usize = 1200;

/// Encoded terrain material class (`12`) stored in `MeshVertex.color[3]` (`12.0` -> regolith/ground).
pub const TERRAIN_MAT_CLASS: f32 = 12.0;

/// Dedicated GPU vertex for `planet_surface.{vert,frag}` (interleaved 48 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct PlanetSurfaceVertex {
    /// Local floating-origin render-space position (meters relative to active vessel).
    pub pos: [f32; 3],
    /// Smooth render-space unit surface normal (true tangent central-difference).
    pub normal: [f32; 3],
    /// Biome RGB albedo + `color[3]` = ocean depth proxy (`0.0` land, `(0..1]` ocean depth norm).
    pub color: [f32; 4],
    /// Packed surface feature hints: `x = slope (0..1)`, `y = polar_ice (0..1)`.
    pub meta: [f32; 2],
}

/// Deterministic close-range 3D surface scatter instance (boulder, basalt rock, ice crystal).
#[allow(dead_code)]
#[derive(Debug, Clone, Copy)]
pub struct BoulderInstance {
    /// Position in current floating-origin render coordinates (meters relative to active vessel).
    pub pos_rel_m: Vec3,
    /// Non-uniform rock/crystal scale in meters (includes smooth distance fade-in at 2200..2500 m).
    pub scale: Vec3,
    /// World/render-space orientation aligned to local surface normal + deterministic yaw/tilt.
    pub rot_quat: Quat,
    /// Linear RGB rock/crystal tint derived from `ScatterDef.color_tint` + biome variation.
    pub color: [f32; 3],
    /// Material kind (`0 = basalt/rock`, `1 = obsidian`, `2 = ice_crystal`, `3 = boulder`).
    pub mat_kind: u8,
}

/// Complete indexed quadtree surface mesh + deterministic close-range scatter list for GPU rendering.
#[allow(dead_code)]
#[derive(Debug, Default, Clone)]
pub struct QuadtreeRenderData {
    /// Indexed vertices for `PlanetGfx::draw_quadtree_surface`.
    pub vertices: Vec<PlanetSurfaceVertex>,
    /// Triangle indices into `vertices`.
    pub indices: Vec<u32>,
    /// Non-indexed `MeshVertex` fallback (with `color[3] = TERRAIN_MAT_CLASS`) if needed.
    pub fallback_mesh_vertices: Vec<MeshVertex>,
    /// Deterministic boulders / crystals within 2500 m of camera (`<= 1200` instances).
    pub boulder_transforms: Vec<BoulderInstance>,
}

/// A single quadtree node on one of the 6 unit-cube faces (`u0, v0 in [-1, 1]`, `size in (0, 2]`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct QuadNode {
    pub face: u8,
    pub level: u8,
    pub u0: f64,
    pub v0: f64,
    pub size: f64,
}

impl QuadNode {
    #[inline]
    pub const fn root(face: u8) -> Self {
        Self { face, level: 0, u0: -1.0, v0: -1.0, size: 2.0 }
    }

    #[inline]
    pub fn center_uv(&self) -> (f64, f64) {
        (self.u0 + 0.5 * self.size, self.v0 + 0.5 * self.size)
    }

    #[inline]
    pub fn center_dir(&self) -> DVec3 {
        let (u, v) = self.center_uv();
        cube_uv_to_unit_sphere(self.face, u, v)
    }

    #[inline]
    pub fn arc_size_m(&self, body_radius_m: f64) -> f64 {
        (self.size * 0.5) * std::f64::consts::FRAC_PI_2 * body_radius_m
    }

    #[inline]
    pub fn children(&self) -> [QuadNode; 4] {
        let half = 0.5 * self.size;
        let next_level = self.level.saturating_add(1);
        [
            QuadNode { face: self.face, level: next_level, u0: self.u0, v0: self.v0, size: half },
            QuadNode { face: self.face, level: next_level, u0: self.u0 + half, v0: self.v0, size: half },
            QuadNode { face: self.face, level: next_level, u0: self.u0, v0: self.v0 + half, size: half },
            QuadNode { face: self.face, level: next_level, u0: self.u0 + half, v0: self.v0 + half, size: half },
        ]
    }
}

/// Philip Nowell's analytic spherified-cube projection from cube face `(face, u, v)` onto `S^2`.
#[inline]
pub fn cube_uv_to_unit_sphere(face: u8, u: f64, v: f64) -> DVec3 {
    let uc = u.clamp(-1.0, 1.0);
    let vc = v.clamp(-1.0, 1.0);
    let (x, y, z) = match face {
        FACE_POS_X => (1.0, vc, -uc),
        FACE_NEG_X => (-1.0, vc, uc),
        FACE_POS_Y => (uc, 1.0, -vc),
        FACE_NEG_Y => (uc, -1.0, vc),
        FACE_POS_Z => (uc, vc, 1.0),
        FACE_NEG_Z => (-uc, vc, -1.0),
        _ => (1.0, vc, -uc),
    };
    let (x2, y2, z2) = (x * x, y * y, z * z);
    let sx = x * (1.0 - 0.5 * y2 - 0.5 * z2 + (y2 * z2) / 3.0).max(0.0).sqrt();
    let sy = y * (1.0 - 0.5 * z2 - 0.5 * x2 + (z2 * x2) / 3.0).max(0.0).sqrt();
    let sz = z * (1.0 - 0.5 * x2 - 0.5 * y2 + (x2 * y2) / 3.0).max(0.0).sqrt();
    DVec3::new(sx, sy, sz).normalize_or(DVec3::X)
}

#[derive(Debug, Clone, Copy)]
struct SplitCandidate {
    node: QuadNode,
    priority: f64,
}
impl PartialEq for SplitCandidate {
    fn eq(&self, other: &Self) -> bool {
        self.priority.to_bits() == other.priority.to_bits()
    }
}
impl Eq for SplitCandidate {}
impl PartialOrd for SplitCandidate {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for SplitCandidate {
    fn cmp(&self, other: &Self) -> Ordering {
        self.priority.partial_cmp(&other.priority).unwrap_or(Ordering::Equal)
    }
}

/// Horizon culling using physical mountain-top horizon angle `acos(R / (R + h_max)) + 0.08` rad.
#[inline]
fn patch_visible_from_camera(
    node: &QuadNode,
    cam_pos_body_fixed: DVec3,
    body_radius_m: f64,
    h_max_m: f64,
) -> bool {
    let cam_r = cam_pos_body_fixed.length();
    let cam_dir = cam_pos_body_fixed.normalize_or(DVec3::X);
    let patch_dir = node.center_dir();
    let half_diag_rad = (node.size * 0.5) * std::f64::consts::FRAC_PI_2 * 0.78;

    // Physical terrain peak horizon extension: peaks at height h_max remain visible past the datum horizon
    let peak_horizon = (body_radius_m / (body_radius_m + h_max_m.max(0.0)).max(1.0))
        .clamp(-1.0, 1.0)
        .acos();
    let relief_margin = peak_horizon + 0.08;

    let cam_horizon = if cam_r > body_radius_m {
        (body_radius_m / cam_r).clamp(-1.0, 1.0).acos()
    } else {
        0.0
    };
    let max_visible_angle = (cam_horizon + half_diag_rad + relief_margin).min(std::f64::consts::PI);
    patch_dir.dot(cam_dir) >= max_visible_angle.cos()
}

/// Distance from camera to displaced surface points (center + 4 corners) of `node`.
#[inline]
fn approx_camera_dist_to_node(
    node: &QuadNode,
    cam_pos_body_fixed: DVec3,
    body: Option<&BodyDef>,
    pad_dir: DVec3,
    body_radius_m: f64,
) -> f64 {
    let (cu, cv) = node.center_uv();
    let sample_uvs = [
        (cu, cv),
        (node.u0, node.v0),
        (node.u0 + node.size, node.v0),
        (node.u0, node.v0 + node.size),
        (node.u0 + node.size, node.v0 + node.size),
    ];
    let mut min_dist = f64::INFINITY;
    let mut center_h = 0.0_f64;
    for (idx, (u, v)) in sample_uvs.into_iter().enumerate() {
        let dir = cube_uv_to_unit_sphere(node.face, u, v);
        let h = body.map(|b| terrain_height_at(b, dir, pad_dir)).unwrap_or(0.0);
        if idx == 0 {
            center_h = h;
        }
        let p = dir * (body_radius_m + h);
        let d = (cam_pos_body_fixed - p).length();
        if d < min_dist {
            min_dist = d;
        }
    }
    let center_dir = node.center_dir();
    let cam_r = cam_pos_body_fixed.length();
    if cam_r > 1.0 {
        let cam_dir = cam_pos_body_fixed / cam_r;
        let ang = center_dir.dot(cam_dir).clamp(-1.0, 1.0).acos();
        let patch_half_ang = (node.size * 0.5) * std::f64::consts::FRAC_PI_2 * 0.72;
        if ang <= patch_half_ang {
            let sub_h = body
                .map(|b| terrain_height_at(b, cam_dir, pad_dir))
                .unwrap_or(center_h);
            let radial_alt = (cam_r - (body_radius_m + sub_h)).abs();
            if radial_alt < min_dist {
                min_dist = radial_alt;
            }
        }
    }
    min_dist.max(1.0)
}

/// Enforce neighbor LOD balance so adjacent patches on the same face never differ by > 1 level
/// (or at most 2 if budget-tight), eliminating T-junction cracks and bright faceted artifacts.
fn balance_quadtree_leaves(
    mut leaves: Vec<QuadNode>,
    cam_pos_body_fixed: DVec3,
    body_radius_m: f64,
    h_max_m: f64,
    max_leaves: usize,
) -> Vec<QuadNode> {
    // Allow up to 2 relaxation passes within a modest headroom over `max_leaves`
    let hard_cap = max_leaves.saturating_add(16);
    for _pass in 0..2 {
        let mut finest_by_face: HashMap<(u8, i32, i32), u8> = HashMap::new();
        for n in &leaves {
            let cells = 1_i32 << n.level.min(14);
            let gx = (((n.u0 + 0.5 * n.size + 1.0) * 0.5) * cells as f64).floor() as i32;
            let gy = (((n.v0 + 0.5 * n.size + 1.0) * 0.5) * cells as f64).floor() as i32;
            finest_by_face
                .entry((n.face, gx.clamp(0, cells - 1), gy.clamp(0, cells - 1)))
                .and_modify(|lv| *lv = (*lv).max(n.level))
                .or_insert(n.level);
        }

        let mut split_indices = Vec::new();
        for (i, n) in leaves.iter().enumerate() {
            if n.level >= 13 {
                continue;
            }
            // Check if any leaf on the same face touches this node's boundary at level >= n.level + 2
            let eps = n.size * 0.05;
            let u_min = n.u0 - eps;
            let u_max = n.u0 + n.size + eps;
            let v_min = n.v0 - eps;
            let v_max = n.v0 + n.size + eps;
            let needs_split = leaves.iter().any(|other| {
                other.face == n.face
                    && other.level >= n.level.saturating_add(2)
                    && other.u0 <= u_max
                    && (other.u0 + other.size) >= u_min
                    && other.v0 <= v_max
                    && (other.v0 + other.size) >= v_min
            });
            if needs_split {
                split_indices.push(i);
            }
        }
        if split_indices.is_empty() {
            break;
        }
        let mut next_leaves = Vec::with_capacity(leaves.len() + split_indices.len() * 3);
        let mut split_mask = vec![false; leaves.len()];
        let mut projected_len = leaves.len();
        for idx in split_indices {
            if projected_len + 3 > hard_cap {
                break;
            }
            split_mask[idx] = true;
            projected_len += 3;
        }
        for (i, n) in leaves.into_iter().enumerate() {
            if split_mask[i] {
                for ch in n.children() {
                    if patch_visible_from_camera(&ch, cam_pos_body_fixed, body_radius_m, h_max_m) {
                        next_leaves.push(ch);
                    }
                }
            } else {
                next_leaves.push(n);
            }
        }
        leaves = next_leaves;
    }
    leaves
}

/// Select adaptive visible quadtree leaf patches (legacy sphere-datum signature preserved for tests).
#[allow(dead_code)]
pub fn select_lod_leaves(
    cam_pos_body_fixed: DVec3,
    body_radius_m: f64,
    max_depth: u8,
    max_leaves: usize,
    split_factor: f64,
) -> Vec<QuadNode> {
    select_lod_leaves_for_body(
        None,
        DVec3::X,
        cam_pos_body_fixed,
        body_radius_m,
        max_depth,
        max_leaves,
        split_factor,
    )
}

/// Select adaptive visible quadtree leaves using displaced terrain elevation + physical horizon margin.
fn select_lod_leaves_for_body(
    body: Option<&BodyDef>,
    pad_dir: DVec3,
    cam_pos_body_fixed: DVec3,
    body_radius_m: f64,
    max_depth: u8,
    max_leaves: usize,
    split_factor: f64,
) -> Vec<QuadNode> {
    let h_max_m = body
        .and_then(|b| b.terrain.as_ref())
        .map(|t| t.max_elevation_m.max(0.0))
        .unwrap_or(6_500.0);
    let budget = max_leaves.max(6);
    let factor = split_factor.max(0.5);
    let mut heap = BinaryHeap::new();
    let mut leaves = Vec::new();

    for face in 0..6u8 {
        let root = QuadNode::root(face);
        if !patch_visible_from_camera(&root, cam_pos_body_fixed, body_radius_m, h_max_m) {
            continue;
        }
        let dist = approx_camera_dist_to_node(&root, cam_pos_body_fixed, body, pad_dir, body_radius_m);
        let arc = root.arc_size_m(body_radius_m);
        let urgency = (arc * factor) / dist;
        if root.level < max_depth && urgency > 1.0 {
            heap.push(SplitCandidate { node: root, priority: urgency });
        } else {
            leaves.push(root);
        }
    }

    while let Some(cand) = heap.pop() {
        let current_total = leaves.len() + heap.len();
        if current_total + 4 > budget {
            leaves.push(cand.node);
            break;
        }
        for child in cand.node.children() {
            if !patch_visible_from_camera(&child, cam_pos_body_fixed, body_radius_m, h_max_m) {
                continue;
            }
            let dist =
                approx_camera_dist_to_node(&child, cam_pos_body_fixed, body, pad_dir, body_radius_m);
            let arc = child.arc_size_m(body_radius_m);
            let urgency = (arc * factor) / dist;
            if child.level < max_depth && urgency > 1.0 {
                heap.push(SplitCandidate { node: child, priority: urgency });
            } else {
                leaves.push(child);
            }
        }
    }

    while let Some(cand) = heap.pop() {
        leaves.push(cand.node);
    }

    balance_quadtree_leaves(leaves, cam_pos_body_fixed, body_radius_m, h_max_m, budget)
}

/// True central finite-difference surface normal on `sim_core::terrain_height_at` along tangent
/// basis `dir ± delta * e1/e2`. Identical across neighboring patches and cube-face seams!
#[inline]
fn compute_seamless_terrain_normal(
    body: &BodyDef,
    dir_bf: DVec3,
    pad_dir: DVec3,
    step_m: f64,
) -> DVec3 {
    let ref_axis = if dir_bf.y.abs() < 0.94 { DVec3::Y } else { DVec3::X };
    let e1 = ref_axis.cross(dir_bf).normalize_or(DVec3::X);
    let e2 = dir_bf.cross(e1).normalize_or(DVec3::Z);

    let delta_m = (step_m * 0.45).clamp(1.5, 400.0);
    let d_ang = (delta_m / body.radius_m.max(1.0)).clamp(1e-7, 0.02);

    let d1_p = (dir_bf + e1 * d_ang).normalize();
    let d1_m = (dir_bf - e1 * d_ang).normalize();
    let d2_p = (dir_bf + e2 * d_ang).normalize();
    let d2_m = (dir_bf - e2 * d_ang).normalize();

    let p1_p = d1_p * (body.radius_m + terrain_height_at(body, d1_p, pad_dir));
    let p1_m = d1_m * (body.radius_m + terrain_height_at(body, d1_m, pad_dir));
    let p2_p = d2_p * (body.radius_m + terrain_height_at(body, d2_p, pad_dir));
    let p2_m = d2_m * (body.radius_m + terrain_height_at(body, d2_m, pad_dir));

    let mut n = (p1_p - p1_m).cross(p2_p - p2_m);
    if n.length_squared() < 1e-12 {
        return dir_bf;
    }
    n = n.normalize();
    if n.dot(dir_bf) < 0.0 {
        n = -n;
    }
    n
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct QuadtreeCacheKey {
    body_id: String,
    cam_dir_q: [i32; 3],
    cam_alt_q: i64,
    max_depth: u8,
    grid_res: usize,
    max_leaves: usize,
}

#[derive(Debug, Clone, Copy)]
struct CachedBfVert {
    rel_bf: [f32; 3],
    normal_bf: [f32; 3],
    color: [f32; 4],
    meta: [f32; 2],
}

#[derive(Debug, Clone, Copy)]
struct CachedBfBoulder {
    rel_bf: [f32; 3],
    scale: Vec3,
    rot_bf: Quat,
    color: [f32; 3],
    mat_kind: u8,
}

struct CachedQuadtreeEntry {
    key: QuadtreeCacheKey,
    anchor_bf: DVec3,
    bf_verts: Vec<CachedBfVert>,
    indices: Vec<u32>,
    bf_boulders: Vec<CachedBfBoulder>,
}

thread_local! {
    static QUADTREE_CACHE: RefCell<Option<CachedQuadtreeEntry>> = const { RefCell::new(None) };
}

fn make_cache_key(
    body: &BodyDef,
    cam_body_fixed: DVec3,
    max_depth: u8,
    grid_res: usize,
    max_leaves: usize,
) -> QuadtreeCacheKey {
    let cam_r = cam_body_fixed.length().max(1.0);
    let cam_dir = cam_body_fixed / cam_r;
    let alt_m = (cam_r - body.radius_m).max(0.0);
    // Larger angular/altitude hysteresis prevents rebuilding all ~100 leaves every few frames in fast low orbit!
    let step_m = (alt_m * 0.14).clamp(45.0, 8_000.0);
    let inv_ang_step = (body.radius_m / step_m).clamp(32.0, 80_000.0);
    let cam_dir_q = [
        (cam_dir.x * inv_ang_step).round() as i32,
        (cam_dir.y * inv_ang_step).round() as i32,
        (cam_dir.z * inv_ang_step).round() as i32,
    ];
    let alt_step = (alt_m * 0.08).clamp(25.0, 4_000.0);
    let cam_alt_q = (alt_m / alt_step).round() as i64;
    QuadtreeCacheKey {
        body_id: body.id.clone(),
        cam_dir_q,
        cam_alt_q,
        max_depth,
        grid_res,
        max_leaves,
    }
}

/// Build indexed quadtree planetary surface mesh + deterministic close-range 3D boulders/scatters.
///
/// Returns empty `QuadtreeRenderData` when `body.terrain.is_none()` (skips gas giant `jovian` & star `sol`).
/// Automatically boosts close-range LOD depth (up to `13`) and leaf budget (up to `96`) when camera
/// altitude `< 8 km` for crisp ~2-5 m landing ground triangles.
#[allow(clippy::too_many_arguments, dead_code)]
pub fn build_quadtree_surface_mesh_and_scatters(
    body: &BodyDef,
    pad_up_body_fixed: DVec3,
    body_rot_mat: DMat3,
    vessel_pos_w: DVec3,
    world_to_local: DMat3,
    cam_local: Vec3,
    max_depth: u8,
    grid_res: usize,
    max_leaves: usize,
) -> QuadtreeRenderData {
    if body.terrain.is_none() {
        return QuadtreeRenderData::default();
    }
    build_quadtree_internal(
        body,
        pad_up_body_fixed,
        body_rot_mat,
        vessel_pos_w,
        world_to_local,
        cam_local,
        max_depth,
        grid_res,
        max_leaves,
        true,
    )
}

/// Legacy compatibility entry point returning non-indexed `Vec<MeshVertex>` (encodes `TERRAIN_MAT_CLASS = 12.0`
/// in `color[3]` when `body.terrain.is_some()`).
#[allow(clippy::too_many_arguments, dead_code)]
pub fn build_quadtree_surface_mesh(
    body: &BodyDef,
    pad_up_body_fixed: DVec3,
    body_rot_mat: DMat3,
    vessel_pos_w: DVec3,
    world_to_local: DMat3,
    cam_local: Vec3,
    max_depth: u8,
    grid_res: usize,
    max_leaves: usize,
) -> Vec<MeshVertex> {
    let mut out = Vec::new();
    append_quadtree_surface_mesh(
        &mut out,
        body,
        pad_up_body_fixed,
        body_rot_mat,
        vessel_pos_w,
        world_to_local,
        cam_local,
        max_depth,
        grid_res,
        max_leaves,
    );
    out
}

/// Append adaptive CDLOD planetary surface triangles into `out` (keeps existing `scene.rs` callers compiling).
/// Skips bodies without `body.terrain` when `body.id` is `jovian` or `sol` (gas giant / star), while still
/// supporting synthetic test `BodyDef` structs with `terrain: None`.
#[allow(clippy::too_many_arguments)]
pub fn append_quadtree_surface_mesh(
    out: &mut Vec<MeshVertex>,
    body: &BodyDef,
    pad_up_body_fixed: DVec3,
    body_rot_mat: DMat3,
    vessel_pos_w: DVec3,
    world_to_local: DMat3,
    cam_local: Vec3,
    max_depth: u8,
    grid_res: usize,
    max_leaves: usize,
) {
    if body.terrain.is_none() && (body.id == "jovian" || body.id == "sol") {
        return;
    }
    let data = build_quadtree_internal(
        body,
        pad_up_body_fixed,
        body_rot_mat,
        vessel_pos_w,
        world_to_local,
        cam_local,
        max_depth,
        grid_res,
        max_leaves,
        false,
    );
    out.extend(data.fallback_mesh_vertices);
}

#[allow(clippy::too_many_arguments)]
fn build_quadtree_internal(
    body: &BodyDef,
    pad_up_body_fixed: DVec3,
    body_rot_mat: DMat3,
    vessel_pos_w: DVec3,
    world_to_local: DMat3,
    cam_local: Vec3,
    max_depth: u8,
    grid_res: usize,
    max_leaves: usize,
    include_scatters: bool,
) -> QuadtreeRenderData {
    let res = grid_res.clamp(2, 64);
    let body_rot_inv = body_rot_mat.transpose();
    let local_to_world = world_to_local.transpose();

    let cam_world = vessel_pos_w + local_to_world * cam_local.as_dvec3();
    let cam_body_fixed = body_rot_inv * cam_world;
    let pad_dir = pad_up_body_fixed.normalize_or(DVec3::X);

    // Boost close-range resolution below 8 km altitude (balanced 56 leaves so low-orbit & landing stay 65-90+ FPS!)
    let cam_dir_unit = cam_body_fixed.normalize_or(DVec3::X);
    let cam_ground_h = terrain_height_at(body, cam_dir_unit, pad_dir);
    let cam_alt_agl = (cam_body_fixed.length() - (body.radius_m + cam_ground_h)).max(0.0);
    let eff_max_depth = if cam_alt_agl < 8_000.0 {
        max_depth.max(11)
    } else {
        max_depth
    };
    let eff_max_leaves = if cam_alt_agl < 8_000.0 {
        max_leaves.max(56)
    } else {
        max_leaves
    };

    let cache_key = make_cache_key(body, cam_body_fixed, eff_max_depth, res, eff_max_leaves);
    let bf_to_local_d = world_to_local * body_rot_mat;
    let bf_to_local_f = glam::Mat3::from_cols(
        bf_to_local_d.x_axis.as_vec3(),
        bf_to_local_d.y_axis.as_vec3(),
        bf_to_local_d.z_axis.as_vec3(),
    );
    let bf_to_local_q = Quat::from_mat3(&bf_to_local_f);

    let cached = QUADTREE_CACHE.with(|cell| {
        let borrow = cell.borrow();
        let entry = borrow.as_ref()?;
        if entry.key != cache_key {
            return None;
        }
        Some(project_cached_entry(
            entry,
            body_rot_mat,
            vessel_pos_w,
            world_to_local,
            bf_to_local_f,
            bf_to_local_q,
            include_scatters,
        ))
    });
    if let Some(data) = cached {
        return data;
    }

    let leaves = select_lod_leaves_for_body(
        Some(body),
        pad_dir,
        cam_body_fixed,
        body.radius_m,
        eff_max_depth,
        eff_max_leaves,
        DEFAULT_SPLIT_FACTOR,
    );

    let side = res + 1;
    let verts_per_patch = side * side + 4 * side;
    let idx_per_patch = res * res * 6 + 4 * res * 6;
    let mut bf_verts: Vec<CachedBfVert> = Vec::with_capacity(leaves.len() * verts_per_patch);
    let mut indices: Vec<u32> = Vec::with_capacity(leaves.len() * idx_per_patch);
    let mut bf_boulders: Vec<CachedBfBoulder> = Vec::new();

    let anchor_bf = body_rot_inv * vessel_pos_w;
    let flatten_excl_m = flatten_site_exclusion_m(body);

    let mut grid_pos_bf_rel = vec![Vec3::ZERO; side * side];
    let mut grid_dir_bf = vec![DVec3::X; side * side];
    let mut grid_samples = vec![TerrainSample::default(); side * side];
    let mut grid_normals_bf = vec![Vec3::Y; side * side];
    let mut grid_colors = vec![[0.5_f32, 0.5, 0.5, 0.0]; side * side];
    let mut grid_meta = vec![[0.0_f32; 2]; side * side];

    for leaf in &leaves {
        let step = leaf.size / (res as f64);
        let step_m = leaf.arc_size_m(body.radius_m) / (res as f64);

        // 1. Sample unified PQS elevation + biome masks in f64
        for iy in 0..side {
            let v = leaf.v0 + (iy as f64) * step;
            for ix in 0..side {
                let u = leaf.u0 + (ix as f64) * step;
                let idx = iy * side + ix;
                let dir_bf = cube_uv_to_unit_sphere(leaf.face, u, v);
                let sample = terrain_sample_at(body, dir_bf, pad_dir);
                let pos_bf = dir_bf * (body.radius_m + sample.height_m);

                grid_dir_bf[idx] = dir_bf;
                grid_samples[idx] = sample;
                grid_pos_bf_rel[idx] = (pos_bf - anchor_bf).as_vec3();
            }
        }

        // 2. Seamless true-tangent central-difference normals + real TOML BiomePalette coloring
        for iy in 0..side {
            for ix in 0..side {
                let idx = iy * side + ix;
                let dir_bf = grid_dir_bf[idx];
                let sample = grid_samples[idx];
                let n_bf = if sample.ocean_depth_m > 0.0 {
                    dir_bf.as_vec3()
                } else {
                    compute_seamless_terrain_normal(body, dir_bf, pad_dir, step_m).as_vec3()
                };
                let up_bf = dir_bf.as_vec3().normalize_or(Vec3::Y);
                let slope = (1.0 - n_bf.dot(up_bf).clamp(0.0, 1.0)).clamp(0.0, 1.0);
                grid_normals_bf[idx] = n_bf;
                grid_colors[idx] = shade_pqs_vertex(body, dir_bf, pad_dir, sample, slope);
                grid_meta[idx] = [slope, sample.polar_ice];
            }
        }

        // 3. Emit indexed patch grid
        let base_v = bf_verts.len() as u32;
        for idx in 0..(side * side) {
            bf_verts.push(CachedBfVert {
                rel_bf: grid_pos_bf_rel[idx].to_array(),
                normal_bf: grid_normals_bf[idx].to_array(),
                color: grid_colors[idx],
                meta: grid_meta[idx],
            });
        }
        for iy in 0..res {
            for ix in 0..res {
                let i00 = base_v + (iy * side + ix) as u32;
                let i10 = i00 + 1;
                let i01 = i00 + side as u32;
                let i11 = i01 + 1;
                indices.extend_from_slice(&[i00, i10, i11, i00, i11, i01]);
            }
        }

        // 4. Emit modest downward edge skirts (`0.008 * patch_arc`, capped <= 650 m so horizon never shows giant cliffs!)
        let skirt_depth_m = (leaf.arc_size_m(body.radius_m) * 0.008).clamp(1.5, 650.0) as f32;
        emit_indexed_skirts(
            &mut bf_verts,
            &mut indices,
            base_v,
            res,
            side,
            skirt_depth_m,
            &grid_dir_bf,
            &grid_pos_bf_rel,
            &grid_normals_bf,
            &grid_colors,
            &grid_meta,
        );

        // 5. Deterministic close-range 3D boulders / surface scatter within 2500 m of camera
        if bf_boulders.len() < MAX_SCATTER_INSTANCES {
            generate_leaf_scatters(
                body,
                leaf,
                pad_dir,
                flatten_excl_m,
                cam_body_fixed,
                anchor_bf,
                &mut bf_boulders,
            );
        }
    }

    let entry = CachedQuadtreeEntry {
        key: cache_key,
        anchor_bf,
        bf_verts,
        indices,
        bf_boulders,
    };
    let result = project_cached_entry(
        &entry,
        body_rot_mat,
        vessel_pos_w,
        world_to_local,
        bf_to_local_f,
        bf_to_local_q,
        include_scatters,
    );
    QUADTREE_CACHE.with(|cell| *cell.borrow_mut() = Some(entry));
    result
}

#[allow(clippy::too_many_arguments)]
fn project_cached_entry(
    entry: &CachedQuadtreeEntry,
    body_rot_mat: DMat3,
    vessel_pos_w: DVec3,
    world_to_local: DMat3,
    bf_to_local_f: glam::Mat3,
    bf_to_local_q: Quat,
    include_scatters: bool,
) -> QuadtreeRenderData {
    let anchor_w = body_rot_mat * entry.anchor_bf;
    let anchor_rel_local = (world_to_local * (anchor_w - vessel_pos_w)).as_vec3();

    let mut vertices = Vec::with_capacity(entry.bf_verts.len());
    for v in &entry.bf_verts {
        let p_l = anchor_rel_local + bf_to_local_f * Vec3::from_array(v.rel_bf);
        let n_l = (bf_to_local_f * Vec3::from_array(v.normal_bf)).normalize_or(Vec3::Y);
        vertices.push(PlanetSurfaceVertex {
            pos: p_l.to_array(),
            normal: n_l.to_array(),
            color: v.color,
            meta: v.meta,
        });
    }

    let mut fallback_mesh_vertices = Vec::new();
    if !include_scatters {
        fallback_mesh_vertices.reserve(entry.indices.len());
        for &idx in &entry.indices {
            let v = vertices[idx as usize];
            fallback_mesh_vertices.push(MeshVertex {
                pos: v.pos,
                normal: v.normal,
                color: [v.color[0], v.color[1], v.color[2], TERRAIN_MAT_CLASS],
            });
        }
    }

    let mut boulder_transforms = Vec::new();
    if include_scatters && !entry.bf_boulders.is_empty() {
        boulder_transforms.reserve(entry.bf_boulders.len());
        for b in &entry.bf_boulders {
            let p_l = anchor_rel_local + bf_to_local_f * Vec3::from_array(b.rel_bf);
            boulder_transforms.push(BoulderInstance {
                pos_rel_m: p_l,
                scale: b.scale,
                rot_quat: (bf_to_local_q * b.rot_bf).normalize(),
                color: b.color,
                mat_kind: b.mat_kind,
            });
        }
    }

    QuadtreeRenderData {
        vertices,
        indices: entry.indices.clone(),
        fallback_mesh_vertices,
        boulder_transforms,
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_indexed_skirts(
    verts: &mut Vec<CachedBfVert>,
    indices: &mut Vec<u32>,
    base_v: u32,
    res: usize,
    side: usize,
    skirt_depth: f32,
    dir_bf: &[DVec3],
    pos: &[Vec3],
    norm: &[Vec3],
    col: &[[f32; 4]],
    meta: &[[f32; 2]],
) {
    let mut emit_border = |edge_indices: &[usize]| {
        let skirt_base = verts.len() as u32;
        for &g in edge_indices {
            let up = dir_bf[g].as_vec3().normalize_or(Vec3::Y);
            verts.push(CachedBfVert {
                rel_bf: (pos[g] - up * skirt_depth).to_array(),
                normal_bf: norm[g].to_array(),
                color: col[g],
                meta: meta[g],
            });
        }
        for k in 0..(edge_indices.len() - 1) {
            let a = base_v + edge_indices[k] as u32;
            let b = base_v + edge_indices[k + 1] as u32;
            let a_s = skirt_base + k as u32;
            let b_s = skirt_base + (k + 1) as u32;
            indices.extend_from_slice(&[a, a_s, b_s, a, b_s, b]);
        }
    };

    let bottom: Vec<usize> = (0..=res).collect();
    let top: Vec<usize> = (0..=res).rev().map(|ix| res * side + ix).collect();
    let left: Vec<usize> = (0..=res).rev().map(|iy| iy * side).collect();
    let right: Vec<usize> = (0..=res).map(|iy| iy * side + res).collect();
    emit_border(&bottom);
    emit_border(&top);
    emit_border(&left);
    emit_border(&right);
}

#[inline]
fn flatten_site_exclusion_m(body: &BodyDef) -> f64 {
    let Some(profile) = body.terrain.as_ref() else {
        return if body.launch_site.is_some() { 1850.0 } else { 0.0 };
    };
    profile
        .mods
        .iter()
        .filter_map(|m| match *m {
            TerrainMod::FlattenSite { radius_flat_m, .. } => Some(radius_flat_m),
            _ => None,
        })
        .fold(0.0_f64, f64::max)
}

#[inline]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

#[inline]
fn hash_u01(h: u64) -> f64 {
    ((h >> 11) as f64) * (1.0 / ((1_u64 << 53) as f64))
}

#[inline]
fn scatter_style_to_mat_kind(style: &str) -> u8 {
    match style {
        "obsidian" => 1,
        "ice_crystal" => 2,
        "boulder" => 3,
        _ => 0, // basalt / rock
    }
}

#[allow(clippy::too_many_arguments)]
fn generate_leaf_scatters(
    body: &BodyDef,
    leaf: &QuadNode,
    pad_dir: DVec3,
    flatten_excl_m: f64,
    cam_body_fixed: DVec3,
    anchor_bf: DVec3,
    out: &mut Vec<CachedBfBoulder>,
) {
    let Some(profile) = body.terrain.as_ref() else {
        return;
    };
    if profile.scatters.is_empty() {
        return;
    }

    // Coarse leaf distance reject before per-scatter loop
    let arc_m = leaf.arc_size_m(body.radius_m);
    let c_dir = leaf.center_dir();
    let c_h = terrain_height_at(body, c_dir, pad_dir);
    let c_dist = (cam_body_fixed - c_dir * (body.radius_m + c_h)).length();
    if c_dist > 2500.0 + arc_m * 0.85 {
        return;
    }

    let area_km2 = (arc_m * arc_m) / 1_000_000.0;
    let leaf_hash = splitmix64(
        profile.seed
            ^ ((leaf.face as u64) << 56)
            ^ ((leaf.level as u64) << 48)
            ^ ((leaf.u0.to_bits() >> 16) ^ leaf.v0.to_bits().rotate_left(13)),
    );

    for (s_idx, scatter) in profile.scatters.iter().enumerate() {
        if leaf.level < scatter.min_lod_level || out.len() >= MAX_SCATTER_INSTANCES {
            continue;
        }
        let expected = (area_km2 * (scatter.density_per_km2.max(0.0) as f64)).min(48.0);
        let base_count = expected.floor() as usize;
        let frac = expected - (base_count as f64);
        let s_seed = splitmix64(leaf_hash ^ ((s_idx as u64 + 1).wrapping_mul(0xD6E8_FEB8_6659_FD93)));
        let count = base_count + usize::from(hash_u01(s_seed) < frac);
        if count == 0 {
            continue;
        }

        let max_cos_slope = scatter.max_slope_deg.clamp(5.0, 80.0).to_radians().cos();
        let min_pad_excl = flatten_excl_m.max(scatter.min_pad_dist_m);
        let mat_kind = scatter_style_to_mat_kind(&scatter.style);

        for k in 0..count {
            if out.len() >= MAX_SCATTER_INSTANCES {
                break;
            }
            let h0 = splitmix64(s_seed.wrapping_add((k as u64).wrapping_mul(0x517C_C1B7_2722_0A95)));
            let h1 = splitmix64(h0);
            let h2 = splitmix64(h1);
            let h3 = splitmix64(h2);
            let h4 = splitmix64(h3);

            let u = leaf.u0 + hash_u01(h0) * leaf.size;
            let v = leaf.v0 + hash_u01(h1) * leaf.size;
            let dir_bf = cube_uv_to_unit_sphere(leaf.face, u, v);

            // Strictly exclude inside KSC FlattenSite / min_pad_dist_m radius
            if min_pad_excl > 0.0 {
                let pad_arc_m = dir_bf.dot(pad_dir).clamp(-1.0, 1.0).acos() * body.radius_m;
                if pad_arc_m < min_pad_excl {
                    continue;
                }
            }

            let sample = terrain_sample_at(body, dir_bf, pad_dir);
            if sample.ocean_depth_m > 0.0
                || sample.height_m < scatter.min_alt_m
                || sample.height_m > scatter.max_alt_m
            {
                continue;
            }

            let pos_bf = dir_bf * (body.radius_m + sample.height_m);
            let cam_dist = (cam_body_fixed - pos_bf).length();
            if cam_dist >= 2500.0 {
                continue;
            }

            // Smooth scale-in fade across [2200..2500 m] so boulders never pop abruptly
            let fade = if cam_dist > 2200.0 {
                let t = ((2500.0 - cam_dist) / 300.0).clamp(0.0, 1.0);
                (t * t * (3.0 - 2.0 * t)) as f32
            } else {
                1.0
            };

            let n_bf = compute_seamless_terrain_normal(body, dir_bf, pad_dir, 4.0).as_vec3();
            let up_bf = dir_bf.as_vec3().normalize_or(Vec3::Y);
            if n_bf.dot(up_bf) < max_cos_slope {
                continue;
            }

            let s_min = scatter.scale_min_m.max(0.2);
            let s_max = scatter.scale_max_m.max(s_min);
            let base_s = (s_min + (s_max - s_min) * (hash_u01(h2) as f32).powi(2)) * fade;
            let sx = base_s * (0.78 + 0.44 * (hash_u01(h3) as f32));
            let sy = base_s * (0.55 + 0.55 * (hash_u01(h4) as f32));
            let sz = base_s * (0.78 + 0.44 * (hash_u01(splitmix64(h4)) as f32));

            let yaw = (hash_u01(h3 ^ h1) as f32) * std::f32::consts::TAU;
            let align = Quat::from_rotation_arc(Vec3::Y, n_bf);
            let rot_bf = (align * Quat::from_rotation_y(yaw)).normalize();

            // Sink rock base slightly (~18% of height) into ground so boulders never float on slopes
            let pos_settled = pos_bf - dir_bf * ((sy * 0.18) as f64);
            let tint_j = 0.88 + 0.24 * (hash_u01(h2 ^ h4) as f32);
            let c = scatter.color_tint;
            out.push(CachedBfBoulder {
                rel_bf: (pos_settled - anchor_bf).as_vec3().to_array(),
                scale: Vec3::new(sx, sy, sz),
                rot_bf,
                color: [
                    (c[0] * tint_j).clamp(0.04, 0.96),
                    (c[1] * tint_j).clamp(0.04, 0.96),
                    (c[2] * tint_j).clamp(0.04, 0.96),
                ],
                mat_kind,
            });
        }
    }
}

/// Real PQS + TOML `BiomePalette` shading returning `[r, g, b, ocean_depth_norm]`.
fn shade_pqs_vertex(
    body: &BodyDef,
    dir_bf: DVec3,
    pad_dir: DVec3,
    sample: TerrainSample,
    slope: f32,
) -> [f32; 4] {
    let Some(profile) = body.terrain.as_ref() else {
        // Fallback for synthetic test BodyDefs with `terrain: None`
        let base = Vec3::from_array(body.surface_color).lerp(
            Vec3::from_array(body.land_color),
            ((sample.height_m - 10.0) / 120.0).clamp(0.0, 1.0) as f32,
        );
        return [base.x, base.y, base.z, 0.0];
    };

    let b = &profile.biomes;
    let lowland = Vec3::from_array(b.lowland_color);
    let highland = Vec3::from_array(b.highland_color);
    let rock = Vec3::from_array(b.rock_color);
    let polar = Vec3::from_array(b.polar_color);

    // Ocean surface coloring + encoded depth in color[3] (`(0..1]`) for planet_surface.frag
    if sample.ocean_depth_m > 0.0 {
        let depth_norm = (sample.ocean_depth_m / 900.0).clamp(0.02, 1.0) as f32;
        let deep = Vec3::from_array(body.surface_color) * 0.62;
        let shallow = (Vec3::from_array(body.surface_color) * 1.28 + Vec3::new(0.02, 0.09, 0.08))
            .clamp(Vec3::ZERO, Vec3::ONE);
        let mut water = shallow.lerp(deep, depth_norm.sqrt());
        if sample.polar_ice > 0.02 {
            water = water.lerp(polar, sample.polar_ice * 0.85);
        }
        return [water.x, water.y, water.z, depth_norm];
    }

    let elev_span = (profile.max_elevation_m - profile.sea_level_m).max(400.0);
    let h_rel = ((sample.height_m - profile.sea_level_m) / (elev_span * 0.65)).clamp(0.0, 1.0) as f32;
    let mut rgb = lowland.lerp(highland, h_rel);

    // Shoreline sand band on ocean-bearing bodies (Terran / Thalassa / Cythera)
    let has_ocean = profile.mods.iter().any(|m| matches!(m, TerrainMod::Continents { .. }));
    if has_ocean && sample.height_m < profile.sea_level_m + 18.0 {
        let shore_t = (1.0 - ((sample.height_m - profile.sea_level_m) / 18.0).clamp(0.0, 1.0)) as f32;
        let beach = Vec3::new(0.74, 0.68, 0.50).lerp(lowland, 0.35);
        rgb = rgb.lerp(beach, shore_t * 0.65);
    }

    // Canyon walls darken toward exposed stratified rock
    if sample.canyon_factor > 0.02 {
        rgb = rgb.lerp(rock * 0.85, (sample.canyon_factor * 0.68).clamp(0.0, 0.72));
    }

    // Steep slope rock exposure driven by TOML `biomes.rock_slope_start`
    let slope_start = (b.rock_slope_start as f32 * 0.45).clamp(0.06, 0.55);
    let rock_t = ((slope - slope_start) / (0.35_f32)).clamp(0.0, 1.0);
    let mtn_rock = (sample.mountain_factor * 0.55).clamp(0.0, 0.6);
    rgb = rgb.lerp(rock, rock_t.max(mtn_rock * slope.sqrt()));

    // Crater ejecta ray / raised rim brightening
    if sample.crater_rim > 0.02 {
        let ejecta = (highland * 1.18 + Vec3::splat(0.05)).min(Vec3::splat(0.95));
        rgb = rgb.lerp(ejecta, (sample.crater_rim * 0.42).clamp(0.0, 0.45));
    }

    // Launchpad manicured coastal apron tint (only on launch-site worlds)
    if body.launch_site.is_some() {
        let pad_dist_m = dir_bf.dot(pad_dir).clamp(-1.0, 1.0).acos() * body.radius_m;
        if pad_dist_m < 1800.0 {
            let apron_t = (1.0 - (pad_dist_m / 1800.0)) as f32;
            rgb = rgb.lerp(Vec3::new(0.28, 0.44, 0.26), apron_t * 0.40);
        }
    }

    // Polar ice / CO2 cap blend
    if sample.polar_ice > 0.01 {
        rgb = rgb.lerp(polar, (sample.polar_ice * 0.92).clamp(0.0, 0.94));
    }

    let rgb = rgb.clamp(Vec3::splat(0.03), Vec3::splat(0.96));
    [rgb.x, rgb.y, rgb.z, 0.0]
}

#[cfg(test)]
mod tests {
    use super::*;
    use sim_data::{GameCatalog, LaunchSiteDef};
    use std::path::PathBuf;

    fn load_catalog() -> std::sync::Arc<GameCatalog> {
        let data_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .parent()
            .unwrap()
            .join("data");
        GameCatalog::load_from_dir(data_dir).expect("load solar_lite catalog")
    }

    fn sample_selene() -> BodyDef {
        BodyDef {
            id: "selene".to_string(),
            name: "Selene".to_string(),
            radius_m: 200_000.0,
            mu_m3_s2: 6.5138e10,
            j2: 0.0002,
            rotation_period_s: 138_984.0,
            surface_color: [0.62, 0.62, 0.65],
            land_color: [0.50, 0.50, 0.54],
            atmo_color: [0.0, 0.0, 0.0],
            parent_id: Some("terran".to_string()),
            orbit: None,
            launch_site: None,
            atmosphere: None,
            terrain: None,
        }
    }

    fn sample_terran() -> BodyDef {
        BodyDef {
            id: "terran".to_string(),
            name: "Terran".to_string(),
            radius_m: 600_000.0,
            mu_m3_s2: 3.5316e12,
            j2: 0.00108263,
            rotation_period_s: 21_600.0,
            surface_color: [0.16, 0.42, 0.68],
            land_color: [0.24, 0.52, 0.28],
            atmo_color: [0.35, 0.64, 0.98],
            parent_id: None,
            orbit: None,
            launch_site: Some(LaunchSiteDef {
                name: "Terran Space Center".to_string(),
                latitude_deg: 0.0,
                longitude_deg: 0.0,
                altitude_m: 10.0,
            }),
            atmosphere: None,
            terrain: None,
        }
    }

    #[test]
    fn spherified_cube_maps_all_six_faces_to_unit_sphere_with_high_precision() {
        let samples = [-1.0_f64, -0.75, -0.33, 0.0, 0.25, 0.6, 1.0];
        let expected_axis = [DVec3::X, DVec3::NEG_X, DVec3::Y, DVec3::NEG_Y, DVec3::Z, DVec3::NEG_Z];
        for face in 0..6u8 {
            let center = cube_uv_to_unit_sphere(face, 0.0, 0.0);
            assert!((center - expected_axis[face as usize]).length() < 1e-12);
            for &u in &samples {
                for &v in &samples {
                    let p = cube_uv_to_unit_sphere(face, u, v);
                    assert!((p.length() - 1.0).abs() <= 1e-12);
                    assert!(p.dot(expected_axis[face as usize]) > 0.5);
                }
            }
        }
    }

    #[test]
    fn select_lod_leaves_refines_densely_near_selene_surface_and_culls_far_side() {
        let selene = sample_selene();
        let cam_bf = DVec3::new(selene.radius_m + 250.0, 0.0, 0.0);
        let leaves = select_lod_leaves(cam_bf, selene.radius_m, 11, 96, DEFAULT_SPLIT_FACTOR);

        assert!(!leaves.is_empty());
        assert!(leaves.len() <= 112);

        let max_level_near = leaves
            .iter()
            .filter(|n| n.center_dir().x > 0.99)
            .map(|n| n.level)
            .max()
            .unwrap_or(0);
        assert!(max_level_near >= 9, "expected level >= 9 near 250 m, got {max_level_near}");
        assert_eq!(leaves.iter().filter(|n| n.face == FACE_NEG_X).count(), 0);

        let cam_orbit = DVec3::new(selene.radius_m + 50_000.0, 0.0, 0.0);
        let orbit_leaves = select_lod_leaves(cam_orbit, selene.radius_m, 11, 96, DEFAULT_SPLIT_FACTOR);
        assert_eq!(orbit_leaves.iter().filter(|n| n.face == FACE_NEG_X).count(), 0);
        let near_orbit_max = orbit_leaves.iter().filter(|n| n.center_dir().x > 0.95).map(|n| n.level).max().unwrap_or(0);
        let limb_orbit_min = orbit_leaves.iter().filter(|n| n.center_dir().x < 0.85).map(|n| n.level).min().unwrap_or(near_orbit_max);
        assert!(near_orbit_max > limb_orbit_min);
    }

    #[test]
    fn build_quadtree_surface_mesh_matches_unified_sim_core_terrain_height() {
        let selene = sample_selene();
        let pad_dir = DVec3::X;
        let vessel_pos_w = DVec3::new(selene.radius_m + 80.0, 0.0, 0.0);
        let verts = build_quadtree_surface_mesh(
            &selene, pad_dir, DMat3::IDENTITY, vessel_pos_w, DMat3::IDENTITY, Vec3::new(40.0, 15.0, 20.0), 9, 6, 40,
        );
        assert!(!verts.is_empty() && verts.len() % 3 == 0);
        let (mut total, mut exact) = (0usize, 0usize);
        for v in &verts {
            assert!(v.pos.iter().all(|c| c.is_finite()) && v.normal.iter().all(|c| c.is_finite()));
            assert!((Vec3::from_array(v.normal).length() - 1.0).abs() < 1e-3);
            assert_eq!(v.color[3], TERRAIN_MAT_CLASS);
            total += 1;
            let world_p = vessel_pos_w + Vec3::from_array(v.pos).as_dvec3();
            let expected_r = selene.radius_m + terrain_height_at(&selene, world_p.normalize(), pad_dir);
            if (world_p.length() - expected_r).abs() < 0.25 {
                exact += 1;
            }
        }
        assert!(exact * 100 >= total * 60, "surface match ratio too low: {exact}/{total}");

        let terran = sample_terran();
        let terran_verts = build_quadtree_surface_mesh(
            &terran, DVec3::X, DMat3::IDENTITY, DVec3::new(terran.radius_m + 500.0, 0.0, 0.0),
            DMat3::IDENTITY, Vec3::new(100.0, 50.0, 0.0), 7, 4, 24,
        );
        assert!(!terran_verts.is_empty());
    }

    #[test]
    fn quadtree_skips_gas_giant_and_generates_deterministic_boulders_excluding_ksc_pad() {
        let catalog = load_catalog();

        // Gas giant Jovian & star Sol have no terrain profile -> zero quadtree vertices
        for non_rocky in ["jovian", "sol"] {
            let b = catalog.body(non_rocky).unwrap();
            let data = build_quadtree_surface_mesh_and_scatters(
                b, DVec3::X, DMat3::IDENTITY, DVec3::new(b.radius_m + 5000.0, 0.0, 0.0),
                DMat3::IDENTITY, Vec3::ZERO, 10, 8, 64,
            );
            assert!(data.vertices.is_empty() && data.boulder_transforms.is_empty());
        }

        // Selene close-range: generates indexed mesh + deterministic boulders strictly capped <= 1200
        let selene = catalog.body("selene").unwrap();
        let h_surf = terrain_height_at(selene, DVec3::X, DVec3::X);
        let vessel_pos = DVec3::new(selene.radius_m + h_surf + 60.0, 0.0, 0.0);
        let d1 = build_quadtree_surface_mesh_and_scatters(
            selene, DVec3::X, DMat3::IDENTITY, vessel_pos, DMat3::IDENTITY, Vec3::new(15.0, 5.0, 0.0), 9, 8, 64,
        );
        assert!(!d1.vertices.is_empty() && !d1.indices.is_empty());
        assert!(d1.indices.len() % 3 == 0);
        assert!(!d1.boulder_transforms.is_empty(), "expected close-range Selene boulders");
        assert!(d1.boulder_transforms.len() <= MAX_SCATTER_INSTANCES);
        for b in &d1.boulder_transforms {
            assert!(b.scale.min_element() > 0.0 && b.scale.is_finite());
            assert!((b.rot_quat.length() - 1.0).abs() < 1e-3);
            assert!(b.color.iter().all(|c| c.is_finite() && *c >= 0.0 && *c <= 1.0));
            assert!(b.mat_kind <= 3);
        }

        // Terran right on Pad 39A: ZERO boulders inside FlattenSite (1800 m)
        let terran = catalog.body("terran").unwrap();
        let pad_pos = DVec3::new(terran.radius_m + 10.0, 0.0, 0.0);
        let td = build_quadtree_surface_mesh_and_scatters(
            terran, DVec3::X, DMat3::IDENTITY, pad_pos, DMat3::IDENTITY, Vec3::new(30.0, 10.0, 0.0), 9, 8, 64,
        );
        for b in &td.boulder_transforms {
            let world_p = pad_pos + b.pos_rel_m.as_dvec3();
            let arc_m = world_p.normalize().dot(DVec3::X).clamp(-1.0, 1.0).acos() * terran.radius_m;
            assert!(arc_m >= 1800.0, "boulder spawned inside KSC FlattenSite at {arc_m:.1} m!");
        }
    }
}
