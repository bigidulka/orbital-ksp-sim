//! Quadtree Cube-Sphere CDLOD Planetary Terrain Patch Generator (`ROADMAP.md` Stage 4).
//!
//! Subdivides any celestial body (Earth-like `Terran` or airless cratered `Selene`) seamlessly
//! from global orbital scale down to ~2 m local ground resolution directly under the camera:
//! - 6 cube faces (`+X, -X, +Y, -Y, +Z, -Z`) mapped via Philip Nowell's analytic spherified-cube
//!   projection ([`cube_uv_to_unit_sphere`]) to eliminate pole pinching and keep triangles nearly
//!   equilateral across the entire sphere.
//! - Distance-based priority-queue CDLOD split selection ([`select_lod_leaves`]) with horizon
//!   backface culling so unseen far-side hemispheres cost zero triangles.
//! - Unified single-source-of-truth elevation via [`sim_core::terrain_height_at`] (zero Terrain
//!   Kraken divergence between physics collider and rendered 3D surface per
//!   `KSP_POSTMORTEM_INVARIANTS.md` §5), rendered in `f64` floating-origin coordinates relative to
//!   the active vessel before casting to `f32` [`MeshVertex`].

use crate::scene::MeshVertex;
use glam::{DMat3, DVec3, Vec3};
use sim_core::terrain_height_at;
use sim_data::BodyDef;
use std::cell::RefCell;
use std::cmp::Ordering;
use std::collections::BinaryHeap;

/// Cube face indices (`0..6`).
pub const FACE_POS_X: u8 = 0;
pub const FACE_NEG_X: u8 = 1;
pub const FACE_POS_Y: u8 = 2;
pub const FACE_NEG_Y: u8 = 3;
pub const FACE_POS_Z: u8 = 4;
pub const FACE_NEG_Z: u8 = 5;

/// Default LOD split threshold: split a patch when `camera_dist < patch_arc_size * DEFAULT_SPLIT_FACTOR`.
pub const DEFAULT_SPLIT_FACTOR: f64 = 2.4;

/// A single quadtree node on one of the 6 unit-cube faces (`u0, v0 in [-1, 1]`, `size in (0, 2]`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct QuadNode {
    pub face: u8,
    pub level: u8,
    /// Minimum local face U coordinate in `[-1.0, 1.0]`.
    pub u0: f64,
    /// Minimum local face V coordinate in `[-1.0, 1.0]`.
    pub v0: f64,
    /// Width/height of this quad in cube-face coordinates (`2.0 / 2^level`).
    pub size: f64,
}

impl QuadNode {
    /// Create a root node covering the full `[-1, 1] x [-1, 1]` extent of `face`.
    #[inline]
    pub const fn root(face: u8) -> Self {
        Self {
            face,
            level: 0,
            u0: -1.0,
            v0: -1.0,
            size: 2.0,
        }
    }

    /// Center `(u, v)` on the cube face.
    #[inline]
    pub fn center_uv(&self) -> (f64, f64) {
        (self.u0 + 0.5 * self.size, self.v0 + 0.5 * self.size)
    }

    /// Unit sphere direction at the center of this quadtree patch (body-fixed frame).
    #[inline]
    pub fn center_dir(&self) -> DVec3 {
        let (u, v) = self.center_uv();
        cube_uv_to_unit_sphere(self.face, u, v)
    }

    /// Approximate surface arc span of this patch in meters on a sphere of `body_radius_m`.
    #[inline]
    pub fn arc_size_m(&self, body_radius_m: f64) -> f64 {
        // Each root cube face spans ~pi/2 radians (~1.5708 * R) across size = 2.0
        (self.size * 0.5) * std::f64::consts::FRAC_PI_2 * body_radius_m
    }

    /// Subdivide this node into its 4 equal child quadrants.
    #[inline]
    pub fn children(&self) -> [QuadNode; 4] {
        let half = 0.5 * self.size;
        let next_level = self.level.saturating_add(1);
        [
            QuadNode {
                face: self.face,
                level: next_level,
                u0: self.u0,
                v0: self.v0,
                size: half,
            },
            QuadNode {
                face: self.face,
                level: next_level,
                u0: self.u0 + half,
                v0: self.v0,
                size: half,
            },
            QuadNode {
                face: self.face,
                level: next_level,
                u0: self.u0,
                v0: self.v0 + half,
                size: half,
            },
            QuadNode {
                face: self.face,
                level: next_level,
                u0: self.u0 + half,
                v0: self.v0 + half,
                size: half,
            },
        ]
    }
}

/// Philip Nowell's analytic spherified-cube projection from cube face `(face, u, v)` (`u, v in [-1, 1]`)
/// onto the unit sphere `S^2` in body-fixed right-handed coordinates.
///
/// Compared to naive `normalize(x, y, z)`, this analytical quadratic mapping dramatically reduces
/// corner distortion so every quadtree leaf keeps nearly uniform area and equilateral triangles
/// with zero pole pinching.
#[inline]
pub fn cube_uv_to_unit_sphere(face: u8, u: f64, v: f64) -> DVec3 {
    let uc = u.clamp(-1.0, 1.0);
    let vc = v.clamp(-1.0, 1.0);

    // Map (face, u, v) onto the 6 faces of the [-1, 1]^3 unit cube with consistent outward CCW winding
    // when iterating +u then +v: cross(dP/du, dP/dv) points outward along the face normal.
    let (x, y, z) = match face {
        FACE_POS_X => (1.0, vc, -uc),
        FACE_NEG_X => (-1.0, vc, uc),
        FACE_POS_Y => (uc, 1.0, -vc),
        FACE_NEG_Y => (uc, -1.0, vc),
        FACE_POS_Z => (uc, vc, 1.0),
        FACE_NEG_Z => (-uc, vc, -1.0),
        _ => (1.0, vc, -uc),
    };

    let x2 = x * x;
    let y2 = y * y;
    let z2 = z * z;

    let sx = x * (1.0 - 0.5 * y2 - 0.5 * z2 + (y2 * z2) / 3.0).max(0.0).sqrt();
    let sy = y * (1.0 - 0.5 * z2 - 0.5 * x2 + (z2 * x2) / 3.0).max(0.0).sqrt();
    let sz = z * (1.0 - 0.5 * x2 - 0.5 * y2 + (x2 * y2) / 3.0).max(0.0).sqrt();

    DVec3::new(sx, sy, sz).normalize_or(DVec3::X)
}

#[derive(Debug, Clone, Copy)]
struct SplitCandidate {
    node: QuadNode,
    /// Higher score = stronger need to split (`arc_size / dist`).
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
        self.priority
            .partial_cmp(&other.priority)
            .unwrap_or(Ordering::Equal)
    }
}

/// Returns `true` if a cube-sphere patch is potentially visible above the planetary horizon
/// from `cam_pos_body_fixed` (accounting for the patch's bounding angular radius and a conservative
/// terrain height margin so mountain peaks never pop out).
#[inline]
fn patch_visible_from_camera(
    node: &QuadNode,
    cam_pos_body_fixed: DVec3,
    body_radius_m: f64,
) -> bool {
    let cam_r = cam_pos_body_fixed.length();
    if cam_r <= body_radius_m * 1.000_05 {
        // Camera is essentially on/inside the surface envelope: keep everything in the local hemisphere
        let cam_dir = cam_pos_body_fixed.normalize_or(DVec3::X);
        let patch_dir = node.center_dir();
        let half_diag_rad = (node.size * 0.5) * std::f64::consts::FRAC_PI_2 * 0.78;
        let min_cos = (std::f64::consts::FRAC_PI_2 + half_diag_rad + 0.08).cos();
        return patch_dir.dot(cam_dir) >= min_cos;
    }

    let cam_dir = cam_pos_body_fixed / cam_r;
    let patch_dir = node.center_dir();

    // Horizon central angle cos(theta_h) = R / cam_r; add patch half-diagonal + terrain relief margin
    let horizon_angle = (body_radius_m / cam_r).clamp(-1.0, 1.0).acos();
    let half_diag_rad = (node.size * 0.5) * std::f64::consts::FRAC_PI_2 * 0.78;
    let relief_margin = 0.06; // ~3.4 deg safety margin for terrain hills/craters & patch curvature
    let max_visible_angle = (horizon_angle + half_diag_rad + relief_margin).min(std::f64::consts::PI);

    patch_dir.dot(cam_dir) >= max_visible_angle.cos()
}

/// Evaluate the distance from camera to the closest representative point on `node` (center + 4 corners)
/// so large low-level patches directly beneath the camera always split reliably.
#[inline]
fn approx_camera_dist_to_node(
    node: &QuadNode,
    cam_pos_body_fixed: DVec3,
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
    for (u, v) in sample_uvs {
        let p = cube_uv_to_unit_sphere(node.face, u, v) * body_radius_m;
        let d = (cam_pos_body_fixed - p).length();
        if d < min_dist {
            min_dist = d;
        }
    }
    // Also check if the camera sub-point projects inside this node's spherical cap
    let center_dir = node.center_dir();
    let cam_r = cam_pos_body_fixed.length();
    if cam_r > 1.0 {
        let cam_dir = cam_pos_body_fixed / cam_r;
        let ang = center_dir.dot(cam_dir).clamp(-1.0, 1.0).acos();
        let patch_half_ang = (node.size * 0.5) * std::f64::consts::FRAC_PI_2 * 0.72;
        if ang <= patch_half_ang {
            let radial_alt = (cam_r - body_radius_m).abs();
            if radial_alt < min_dist {
                min_dist = radial_alt;
            }
        }
    }
    min_dist.max(1.0)
}

/// Select the adaptive set of visible quadtree leaf patches for a celestial body given the camera
/// position in body-fixed meters.
///
/// Uses a priority queue ordered by screen-space/arc urgency (`arc_size / cam_dist`) so the
/// highest-detail patches directly under the camera are always refined first while strictly
/// respecting `max_leaves` and `max_depth`, and culling patches behind the planetary horizon.
pub fn select_lod_leaves(
    cam_pos_body_fixed: DVec3,
    body_radius_m: f64,
    max_depth: u8,
    max_leaves: usize,
    split_factor: f64,
) -> Vec<QuadNode> {
    let budget = max_leaves.max(6);
    let factor = split_factor.max(0.5);
    let mut heap = BinaryHeap::new();
    let mut leaves = Vec::new();

    for face in 0..6u8 {
        let root = QuadNode::root(face);
        if !patch_visible_from_camera(&root, cam_pos_body_fixed, body_radius_m) {
            continue;
        }
        let dist = approx_camera_dist_to_node(&root, cam_pos_body_fixed, body_radius_m);
        let arc = root.arc_size_m(body_radius_m);
        let urgency = (arc * factor) / dist;
        if root.level < max_depth && urgency > 1.0 {
            heap.push(SplitCandidate {
                node: root,
                priority: urgency,
            });
        } else {
            leaves.push(root);
        }
    }

    // Each split replaces 1 queued parent with up to 4 children (net +3 active leaves at most).
    while let Some(cand) = heap.pop() {
        let current_total = leaves.len() + heap.len();
        if current_total + 4 > budget {
            leaves.push(cand.node);
            break;
        }

        for child in cand.node.children() {
            if !patch_visible_from_camera(&child, cam_pos_body_fixed, body_radius_m) {
                continue;
            }
            let dist = approx_camera_dist_to_node(&child, cam_pos_body_fixed, body_radius_m);
            let arc = child.arc_size_m(body_radius_m);
            let urgency = (arc * factor) / dist;
            if child.level < max_depth && urgency > 1.0 {
                heap.push(SplitCandidate {
                    node: child,
                    priority: urgency,
                });
            } else {
                leaves.push(child);
            }
        }
    }

    // Drain any remaining unsplit candidates into the final leaf list.
    while let Some(cand) = heap.pop() {
        leaves.push(cand.node);
    }

    leaves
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

/// Cached body-fixed terrain patch mesh (re-projected into floating-origin local space on cache hit).
struct CachedQuadtreeEntry {
    key: QuadtreeCacheKey,
    /// Anchor position in body-fixed meters (subtracted before storing f32 offsets).
    anchor_bf: DVec3,
    /// Per-vertex offset from `anchor_bf` in body-fixed meters (`f32`), normal in body-fixed space, and color.
    bf_verts: Vec<([f32; 3], [f32; 3], [f32; 4])>,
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
    // Angular quantization step: ~12m surface motion on Selene (R=200km -> ~6e-5 rad) or ~15m on larger bodies,
    // relaxing gracefully at higher altitudes so orbital flight reuses the cache heavily.
    let step_m = (alt_m * 0.03).clamp(12.0, 4_000.0);
    let inv_ang_step = (body.radius_m / step_m).clamp(50.0, 200_000.0);
    let cam_dir_q = [
        (cam_dir.x * inv_ang_step).round() as i32,
        (cam_dir.y * inv_ang_step).round() as i32,
        (cam_dir.z * inv_ang_step).round() as i32,
    ];
    let alt_step = (alt_m * 0.025).clamp(12.0, 2_500.0);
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

/// Build a complete adaptive CDLOD cube-sphere planetary surface mesh in the renderer's local
/// floating-origin coordinate frame.
///
/// - Converts `cam_local` back to `body_fixed` meters using `vessel_pos_w`, `world_to_local`, and
///   `body_rot_mat` (body-fixed -> world rotation).
/// - Uses a thread-local body-fixed quadtree cache keyed by `(body_id, quantized_cam_dir,
///   quantized_alt)` so flying slowly over airless moons like `Selene` avoids regenerating 4,840+
///   `terrain_height_at` samples every frame while still re-projecting cleanly into the vessel's
///   live floating-origin frame with full `f64` precision.
/// - Evaluates [`sim_core::terrain_height_at`] at every grid vertex (100% single source of truth
///   with `sim_core` surface collision physics!) and adds subtle edge skirts to seal T-junctions
///   between adjacent LOD levels.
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

/// Append the adaptive CDLOD cube-sphere planetary surface mesh directly into `out`, reusing a
/// thread-local body-fixed vertex cache when camera motion is below the quantization threshold.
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
    let res = grid_res.clamp(2, 64);
    let body_rot_inv = body_rot_mat.transpose();
    let local_to_world = world_to_local.transpose();

    // Reconstruct camera position in body-fixed meters with full f64 precision
    let cam_world = vessel_pos_w + local_to_world * cam_local.as_dvec3();
    let cam_body_fixed = body_rot_inv * cam_world;
    let cache_key = make_cache_key(body, cam_body_fixed, max_depth, res, max_leaves);

    let bf_to_local_d = world_to_local * body_rot_mat;
    let bf_to_local_f = glam::Mat3::from_cols(
        bf_to_local_d.x_axis.as_vec3(),
        bf_to_local_d.y_axis.as_vec3(),
        bf_to_local_d.z_axis.as_vec3(),
    );

    // Fast path: reuse cached body-fixed vertices and re-project into current vessel floating-origin frame
    let hit = QUADTREE_CACHE.with(|cell| {
        let borrow = cell.borrow();
        let Some(entry) = borrow.as_ref() else {
            return false;
        };
        if entry.key != cache_key {
            return false;
        }
        let anchor_w = body_rot_mat * entry.anchor_bf;
        let anchor_rel_local = (world_to_local * (anchor_w - vessel_pos_w)).as_vec3();
        out.reserve(entry.bf_verts.len());
        for &(rel_bf, n_bf, col) in &entry.bf_verts {
            let p_l = anchor_rel_local + bf_to_local_f * Vec3::from_array(rel_bf);
            let n_l = (bf_to_local_f * Vec3::from_array(n_bf)).normalize_or(Vec3::Y);
            out.push(MeshVertex {
                pos: p_l.to_array(),
                normal: n_l.to_array(),
                color: col,
            });
        }
        true
    });
    if hit {
        return;
    }

    let leaves = select_lod_leaves(
        cam_body_fixed,
        body.radius_m,
        max_depth,
        max_leaves,
        DEFAULT_SPLIT_FACTOR,
    );

    let pad_dir = pad_up_body_fixed.normalize_or(DVec3::X);
    let is_airless = body.atmosphere.is_none() && body.launch_site.is_none();

    let verts_per_patch = res * res * 6 + res * 4 * 6;
    let total_est = leaves.len() * verts_per_patch;
    let mut bf_verts: Vec<([f32; 3], [f32; 3], [f32; 4])> = Vec::with_capacity(total_est);

    let anchor_bf = body_rot_inv * vessel_pos_w;
    let side = res + 1;
    let mut grid_pos_bf_rel = vec![Vec3::ZERO; side * side];
    let mut grid_dir_bf = vec![DVec3::X; side * side];
    let mut grid_height = vec![0.0_f64; side * side];
    let mut grid_normals_bf = vec![Vec3::Y; side * side];
    let mut grid_colors = vec![[0.5_f32, 0.5, 0.5, 0.0]; side * side];

    for leaf in &leaves {
        let step = leaf.size / (res as f64);

        // 1. Sample unified terrain elevation in f64 relative to body-fixed anchor
        for iy in 0..side {
            let v = leaf.v0 + (iy as f64) * step;
            for ix in 0..side {
                let u = leaf.u0 + (ix as f64) * step;
                let idx = iy * side + ix;

                let dir_bf = cube_uv_to_unit_sphere(leaf.face, u, v);
                let h_m = terrain_height_at(body, dir_bf, pad_dir);
                let pos_bf = dir_bf * (body.radius_m + h_m);

                grid_dir_bf[idx] = dir_bf;
                grid_height[idx] = h_m;
                grid_pos_bf_rel[idx] = (pos_bf - anchor_bf).as_vec3();
            }
        }

        // 2. Compute smooth per-vertex normals in body-fixed space (central diff)
        for iy in 0..side {
            let iy0 = iy.saturating_sub(1);
            let iy1 = (iy + 1).min(res);
            for ix in 0..side {
                let ix0 = ix.saturating_sub(1);
                let ix1 = (ix + 1).min(res);
                let idx = iy * side + ix;

                let du = grid_pos_bf_rel[iy * side + ix1] - grid_pos_bf_rel[iy * side + ix0];
                let dv = grid_pos_bf_rel[iy1 * side + ix] - grid_pos_bf_rel[iy0 * side + ix];
                let up_bf = grid_dir_bf[idx].as_vec3().normalize_or(Vec3::Y);

                let mut n = du.cross(dv);
                if n.length_squared() < 1e-12 {
                    n = up_bf;
                } else {
                    n = n.normalize();
                    if n.dot(up_bf) < 0.0 {
                        n = -n;
                    }
                }
                grid_normals_bf[idx] = n;

                let slope = (1.0 - n.dot(up_bf).clamp(0.0, 1.0)).clamp(0.0, 1.0);
                grid_colors[idx] = shade_surface_vertex(
                    body,
                    grid_dir_bf[idx],
                    pad_dir,
                    grid_height[idx],
                    slope,
                    is_airless,
                );
            }
        }

        // 3. Emit main patch grid triangles in body-fixed space
        for iy in 0..res {
            for ix in 0..res {
                let i00 = iy * side + ix;
                let i10 = iy * side + (ix + 1);
                let i01 = (iy + 1) * side + ix;
                let i11 = (iy + 1) * side + (ix + 1);

                push_quad_bf(
                    &mut bf_verts,
                    &grid_pos_bf_rel,
                    &grid_normals_bf,
                    &grid_colors,
                    i00,
                    i10,
                    i11,
                    i01,
                );
            }
        }

        // 4. Emit downward edge skirts in body-fixed space
        let skirt_depth_m = (leaf.arc_size_m(body.radius_m) * 0.012).clamp(0.8, 320.0) as f32;
        emit_patch_skirts_bf(
            &mut bf_verts,
            res,
            side,
            skirt_depth_m,
            &grid_dir_bf,
            &grid_pos_bf_rel,
            &grid_normals_bf,
            &grid_colors,
        );
    }

    // Project newly built body-fixed vertices into caller's floating-origin output buffer
    let anchor_w = body_rot_mat * anchor_bf;
    let anchor_rel_local = (world_to_local * (anchor_w - vessel_pos_w)).as_vec3();
    out.reserve(bf_verts.len());
    for &(rel_bf, n_bf, col) in &bf_verts {
        let p_l = anchor_rel_local + bf_to_local_f * Vec3::from_array(rel_bf);
        let n_l = (bf_to_local_f * Vec3::from_array(n_bf)).normalize_or(Vec3::Y);
        out.push(MeshVertex {
            pos: p_l.to_array(),
            normal: n_l.to_array(),
            color: col,
        });
    }

    QUADTREE_CACHE.with(|cell| {
        *cell.borrow_mut() = Some(CachedQuadtreeEntry {
            key: cache_key,
            anchor_bf,
            bf_verts,
        });
    });
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn push_quad_bf(
    out: &mut Vec<([f32; 3], [f32; 3], [f32; 4])>,
    pos: &[Vec3],
    norm: &[Vec3],
    col: &[[f32; 4]],
    i00: usize,
    i10: usize,
    i11: usize,
    i01: usize,
) {
    let v00 = (pos[i00].to_array(), norm[i00].to_array(), col[i00]);
    let v10 = (pos[i10].to_array(), norm[i10].to_array(), col[i10]);
    let v11 = (pos[i11].to_array(), norm[i11].to_array(), col[i11]);
    let v01 = (pos[i01].to_array(), norm[i01].to_array(), col[i01]);
    out.push(v00);
    out.push(v10);
    out.push(v11);
    out.push(v00);
    out.push(v11);
    out.push(v01);
}

#[allow(clippy::too_many_arguments)]
fn emit_patch_skirts_bf(
    out: &mut Vec<([f32; 3], [f32; 3], [f32; 4])>,
    res: usize,
    side: usize,
    skirt_depth: f32,
    dir_bf: &[DVec3],
    pos: &[Vec3],
    norm: &[Vec3],
    col: &[[f32; 4]],
) {
    let mut emit_edge = |a: usize, b: usize| {
        let up_a = dir_bf[a].as_vec3().normalize_or(Vec3::Y);
        let up_b = dir_bf[b].as_vec3().normalize_or(Vec3::Y);
        let pa = pos[a];
        let pb = pos[b];
        let pa_s = pa - up_a * skirt_depth;
        let pb_s = pb - up_b * skirt_depth;

        let va = (pa.to_array(), norm[a].to_array(), col[a]);
        let vb = (pb.to_array(), norm[b].to_array(), col[b]);
        let va_s = (pa_s.to_array(), norm[a].to_array(), col[a]);
        let vb_s = (pb_s.to_array(), norm[b].to_array(), col[b]);

        out.push(va);
        out.push(va_s);
        out.push(vb_s);
        out.push(va);
        out.push(vb_s);
        out.push(vb);
    };

    for ix in 0..res {
        emit_edge(ix, ix + 1);
    }
    let top_row = res * side;
    for ix in 0..res {
        emit_edge(top_row + ix + 1, top_row + ix);
    }
    for iy in 0..res {
        emit_edge((iy + 1) * side, iy * side);
    }
    for iy in 0..res {
        emit_edge(iy * side + res, (iy + 1) * side + res);
    }
}

/// Deterministic biome & lunar regolith shading matching the body's TOML colors and elevation.
fn shade_surface_vertex(
    body: &BodyDef,
    dir_bf: DVec3,
    pad_dir: DVec3,
    height_m: f64,
    slope: f32,
    is_airless: bool,
) -> [f32; 4] {
    if is_airless {
        // Airless moon (e.g. Selene): lunar basaltic maria (darker low plains), highland regolith,
        // subtle micro-dust speckle, and crisp crater-rim highlights on higher/steeper rims.
        let highland = Vec3::from_array(body.surface_color);
        let mare = Vec3::from_array(body.land_color) * 0.72;

        // Large-scale mare basin mask + crisp crater-rim factor aligned with terrain_height_at relief
        let mare_wave =
            (dir_bf.x * 3.7 + dir_bf.z * 2.9).sin() * (dir_bf.y * 4.1 - 0.5).cos();
        let h_norm = ((height_m - 10.0) / 65.0).clamp(0.0, 1.0) as f32;
        let mare_t = ((mare_wave as f32 * 0.5 + 0.5) * 0.55 + h_norm * 0.45).clamp(0.0, 1.0);

        let dust_micro = ((dir_bf.x * 131.0 + dir_bf.y * 97.0 - dir_bf.z * 113.0).sin()
            * 0.045) as f32;
        let rim_highlight = ((h_norm - 0.62).max(0.0) * 0.42 + slope * 0.35).min(0.28);

        let base = mare.lerp(highland, mare_t);
        let rgb = (base + Vec3::splat(dust_micro + rim_highlight)).clamp(Vec3::splat(0.08), Vec3::splat(0.95));
        [rgb.x, rgb.y, rgb.z, 0.0]
    } else {
        // Terrestrial body (e.g. Terran): deep/coastal ocean, sandy beach, KSC coastal plain,
        // rolling green highlands, rocky ridges, and polar snow caps.
        let ocean_col = Vec3::from_array(body.surface_color);
        let land_col = Vec3::from_array(body.land_color);
        let beach_col = Vec3::new(0.76, 0.71, 0.54);
        let rock_col = Vec3::new(0.42, 0.40, 0.38);
        let snow_col = Vec3::new(0.90, 0.93, 0.96);

        let lat = dir_bf.y.abs() as f32;
        let pad_dist_m = dir_bf.dot(pad_dir).clamp(-1.0, 1.0).acos() * body.radius_m;

        let mut rgb = if height_m <= 0.05 {
            // Ocean with subtle deep/shallow coastal variation
            let coast_glow = (1.0 - (pad_dist_m / 25_000.0).clamp(0.0, 1.0)) as f32;
            ocean_col.lerp(ocean_col * 1.22 + Vec3::new(0.02, 0.08, 0.08), coast_glow * 0.45)
        } else if height_m < 4.5 {
            // Sandy coastal shoreline transitioning to grass
            let t = (height_m / 4.5).clamp(0.0, 1.0) as f32;
            beach_col.lerp(land_col * 1.05, t)
        } else {
            // Inland grass, rolling hills, rocky slopes
            let hill_t = ((height_m - 10.0) / 220.0).clamp(0.0, 1.0) as f32;
            let grass = land_col.lerp(land_col * 0.78 + Vec3::new(0.10, 0.08, 0.03), hill_t);
            grass.lerp(rock_col, (slope * 1.8).clamp(0.0, 0.85))
        };

        // Space Center manicured apron tint right around the launchpad
        if pad_dist_m < 1800.0 && height_m > 1.0 {
            let apron_t = (1.0 - (pad_dist_m / 1800.0)) as f32;
            rgb = rgb.lerp(Vec3::new(0.28, 0.44, 0.26), apron_t * 0.45);
        }

        // Polar ice cap blend at high latitudes
        if lat > 0.82 {
            let polar_t = ((lat - 0.82) / 0.14).clamp(0.0, 1.0);
            rgb = rgb.lerp(snow_col, polar_t * 0.88);
        }

        let rgb = rgb.clamp(Vec3::splat(0.04), Vec3::splat(0.96));
        [rgb.x, rgb.y, rgb.z, 0.0]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use sim_data::LaunchSiteDef;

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
        let expected_axis = [
            DVec3::X,
            DVec3::NEG_X,
            DVec3::Y,
            DVec3::NEG_Y,
            DVec3::Z,
            DVec3::NEG_Z,
        ];

        for face in 0..6u8 {
            // Center of face must align exactly with the face normal
            let center = cube_uv_to_unit_sphere(face, 0.0, 0.0);
            assert!(
                (center - expected_axis[face as usize]).length() < 1e-12,
                "face {face} center mismatch: got {center:?}"
            );

            // Every sample across the face must lie on the unit sphere |p| == 1 +/- 1e-12
            // and have positive dot product with the face's outward axis
            for &u in &samples {
                for &v in &samples {
                    let p = cube_uv_to_unit_sphere(face, u, v);
                    assert!(
                        (p.length() - 1.0).abs() <= 1e-12,
                        "face {face} ({u},{v}) not unit length: {}",
                        p.length()
                    );
                    assert!(
                        p.dot(expected_axis[face as usize]) > 0.5,
                        "face {face} ({u},{v}) wrong hemisphere: {p:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn select_lod_leaves_refines_densely_near_selene_surface_and_culls_far_side() {
        let selene = sample_selene();
        // Camera 250 m above +X surface of Selene
        let cam_bf = DVec3::new(selene.radius_m + 250.0, 0.0, 0.0);
        let leaves = select_lod_leaves(cam_bf, selene.radius_m, 11, 96, DEFAULT_SPLIT_FACTOR);

        assert!(!leaves.is_empty(), "must produce visible terrain leaves");
        assert!(leaves.len() <= 96, "must respect max_leaves budget");

        let max_level_near = leaves
            .iter()
            .filter(|n| n.center_dir().x > 0.99)
            .map(|n| n.level)
            .max()
            .unwrap_or(0);
        assert!(
            max_level_near >= 9,
            "expected deep subdivision (>= level 9) near 250 m altitude on Selene, got {max_level_near}"
        );

        // Far-side -X face should be completely culled by the horizon check
        let far_side_count = leaves.iter().filter(|n| n.face == FACE_NEG_X).count();
        assert_eq!(
            far_side_count, 0,
            "far-side -X cube face must be horizon-culled when camera is near +X surface"
        );

        // Near-side sub-camera patches must be strictly finer than outer/peripheral patches
        let min_level_overall = leaves.iter().map(|n| n.level).min().unwrap_or(max_level_near);
        assert!(
            max_level_near > min_level_overall,
            "near camera level ({max_level_near}) must exceed peripheral level ({min_level_overall})"
        );

        // Also check orbital altitude (50 km above Selene): sub-camera face refines while limb/side faces stay coarse
        let cam_orbit = DVec3::new(selene.radius_m + 50_000.0, 0.0, 0.0);
        let orbit_leaves = select_lod_leaves(cam_orbit, selene.radius_m, 11, 96, DEFAULT_SPLIT_FACTOR);
        assert!(!orbit_leaves.is_empty());
        assert_eq!(
            orbit_leaves.iter().filter(|n| n.face == FACE_NEG_X).count(),
            0,
            "far-side -X face remains culled from 50 km Selene orbit"
        );
        let near_orbit_max = orbit_leaves
            .iter()
            .filter(|n| n.center_dir().x > 0.95)
            .map(|n| n.level)
            .max()
            .unwrap_or(0);
        let limb_orbit_min = orbit_leaves
            .iter()
            .filter(|n| n.center_dir().x < 0.85)
            .map(|n| n.level)
            .min()
            .unwrap_or(near_orbit_max);
        assert!(
            near_orbit_max > limb_orbit_min,
            "in orbit, sub-camera patches ({near_orbit_max}) must be finer than limb patches ({limb_orbit_min})"
        );
    }

    #[test]
    fn build_quadtree_surface_mesh_matches_unified_sim_core_terrain_height() {
        let selene = sample_selene();
        let pad_dir = DVec3::X;
        let body_rot_mat = DMat3::IDENTITY;
        let vessel_pos_w = DVec3::new(selene.radius_m + 80.0, 0.0, 0.0);
        let world_to_local = DMat3::IDENTITY;
        let cam_local = Vec3::new(40.0, 15.0, 20.0);

        let verts = build_quadtree_surface_mesh(
            &selene,
            pad_dir,
            body_rot_mat,
            vessel_pos_w,
            world_to_local,
            cam_local,
            9,
            6,
            40,
        );

        assert!(!verts.is_empty(), "mesh must contain terrain triangles");
        assert_eq!(verts.len() % 3, 0, "vertex count must be a multiple of 3");

        // Reconstruct leaves to verify main-grid vertices match sim_core::terrain_height_at
        let mut finite_ok = 0usize;
        let mut exact_surface_matches = 0usize;
        for v in &verts {
            assert!(
                v.pos.iter().all(|c| c.is_finite())
                    && v.normal.iter().all(|c| c.is_finite())
                    && v.color.iter().all(|c| c.is_finite()),
                "all MeshVertex fields must be finite"
            );
            let n_len = Vec3::from_array(v.normal).length();
            assert!(
                (n_len - 1.0).abs() < 1e-3,
                "vertex normal must be unit length, got {n_len}"
            );
            finite_ok += 1;

            // Reconstruct body-fixed world position from floating-origin local pos
            let world_p = vessel_pos_w + Vec3::from_array(v.pos).as_dvec3();
            let dir_bf = world_p.normalize();
            let expected_r = selene.radius_m + terrain_height_at(&selene, dir_bf, pad_dir);
            let actual_r = world_p.length();
            if (actual_r - expected_r).abs() < 0.25 {
                exact_surface_matches += 1;
            }
        }

        // Main grid triangles vastly outnumber downward edge skirts; verify >60% lie right on the
        // exact sim_core::terrain_height_at surface (within f32 precision at 200 km radius).
        assert!(
            exact_surface_matches * 100 >= finite_ok * 60,
            "expected main surface vertices to match terrain_height_at ({exact_surface_matches}/{finite_ok})"
        );

        // Smoke-check Terran with launchpad & coastal shading as well
        let terran = sample_terran();
        let terran_verts = build_quadtree_surface_mesh(
            &terran,
            DVec3::X,
            DMat3::IDENTITY,
            DVec3::new(terran.radius_m + 500.0, 0.0, 0.0),
            DMat3::IDENTITY,
            Vec3::new(100.0, 50.0, 0.0),
            7,
            4,
            24,
        );
        assert!(!terran_verts.is_empty());
        assert!(terran_verts
            .iter()
            .all(|v| v.pos.iter().all(|c| c.is_finite()) && v.color[3] == 0.0));
    }
}
