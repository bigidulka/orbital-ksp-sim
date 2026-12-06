use super::{sanitize_symmetry, HangarState, SnapTarget, STACK_SNAP_CAPTURE_RADIUS_M};
use glam::{Mat4, Vec3};
use sim_core::craft::compute_vessel_local_positions;
use sim_data::{AttachMode, AttachNodeKind, GameCatalog, PartDef, PartInstance, ShapeKind};
use std::collections::{HashMap, HashSet};
use std::f32::consts::TAU;

impl HangarState {
    // -------------------------------------------------------------------------
    // 3D Click-to-Select Ray Picking
    // -------------------------------------------------------------------------

    /// Cast a 3D world-space ray against every placed part (including all radial symmetry copies)
    /// using the exact VAB local-to-world transforms from `scene.rs`, returning the closest hit UID.
    pub fn pick_part_from_ray(
        &self,
        catalog: &GameCatalog,
        ray_origin: Vec3,
        ray_dir: Vec3,
    ) -> Option<u64> {
        let dir_len = ray_dir.length();
        if dir_len < 1e-6 || !ray_origin.is_finite() || !ray_dir.is_finite() {
            return None;
        }
        let dir = ray_dir / dir_len;
        let local_positions = compute_vessel_local_positions(&self.blueprint);

        let mut best_hit: Option<(u64, f32)> = None;

        for inst in &self.blueprint.parts {
            let Some(def) = catalog.part(&inst.part_id) else {
                continue;
            };
            let base_pos = local_positions
                .get(&inst.uid)
                .copied()
                .unwrap_or_default()
                .as_vec3();
            let sym = inst.symmetry_count.max(1) as usize;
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
                let part_mat = Mat4::from_translation(pos) * Mat4::from_rotation_y(-angle);
                let inv_mat = part_mat.inverse();

                let local_o = inv_mat.transform_point3(ray_origin);
                let local_d = inv_mat.transform_vector3(dir);

                let hit_t = match def.dimensions.kind {
                    ShapeKind::Fin => {
                        // Exact swept-fin silhouette check matching scene.rs (tapered trapezoid in XY, thin Z)
                        let span = (def.dimensions.radius_bottom.max(def.dimensions.radius_top)
                            as f32)
                            .max(0.25);
                        let hh = (def.dimensions.height as f32) * 0.5;
                        let thick = 0.08_f32;
                        ray_intersect_swept_fin(local_o, local_d, span, hh, thick)
                    }
                    ShapeKind::Cylinder => {
                        let radius = (def.dimensions.max_radius() as f32).max(0.12);
                        let half_h = (def.dimensions.height as f32) * 0.5;
                        ray_intersect_capped_cylinder(local_o, local_d, radius, half_h)
                    }
                    ShapeKind::Cone | ShapeKind::Frustum => {
                        let r_bot = (def.dimensions.radius_bottom as f32).max(0.02);
                        let r_top = if def.dimensions.kind == ShapeKind::Cone {
                            (def.dimensions.radius_top as f32).max(0.01)
                        } else {
                            (def.dimensions.radius_top as f32).max(0.02)
                        };
                        let half_h = (def.dimensions.height as f32) * 0.5;
                        ray_intersect_capped_frustum(local_o, local_d, r_bot, r_top, half_h)
                    }
                };

                if let Some(t) = hit_t {
                    if t >= 0.0 && best_hit.map_or(true, |(_, bt)| t < bt) {
                        best_hit = Some((inst.uid, t));
                    }
                }
            }
        }

        best_hit.map(|(uid, _)| uid)
    }

    // -------------------------------------------------------------------------
    // 3D Magnetic Attach-Node & Radial Surface Snapping
    // -------------------------------------------------------------------------

    /// Return every currently unoccupied `Top` and `Bottom` stack attach node in 3D VAB coordinates
    /// as `(parent_uid, attach_mode, world_pos)`, so the renderer can draw glowing green attach
    /// spheres on them and `compute_snap_target_from_ray` can snap parts magnetically.
    pub fn open_stack_nodes(&self, catalog: &GameCatalog) -> Vec<(u64, AttachMode, Vec3)> {
        let local_positions = compute_vessel_local_positions(&self.blueprint);

        // Track which (parent_uid, is_top) stack nodes are already occupied by an existing child
        // or by this part's own connection to its parent!
        let mut occupied: HashSet<(u64, bool)> = HashSet::new();
        for inst in &self.blueprint.parts {
            if let Some(pid) = inst.parent_uid {
                match inst.attach_mode {
                    AttachMode::Top => {
                        occupied.insert((pid, true));
                        occupied.insert((inst.uid, false));
                    }
                    AttachMode::Bottom => {
                        occupied.insert((pid, false));
                        occupied.insert((inst.uid, true));
                    }
                    AttachMode::Radial | AttachMode::Root => {}
                }
            }
        }

        let mut open = Vec::new();
        for inst in &self.blueprint.parts {
            let Some(def) = catalog.part(&inst.part_id) else {
                continue;
            };
            let base_pos = local_positions
                .get(&inst.uid)
                .copied()
                .unwrap_or_default()
                .as_vec3();

            for (node_kind, is_top, mode) in [
                (AttachNodeKind::Top, true, AttachMode::Top),
                (AttachNodeKind::Bottom, false, AttachMode::Bottom),
            ] {
                if occupied.contains(&(inst.uid, is_top)) {
                    continue;
                }
                if let Some(node) = def.node(node_kind) {
                    let node_world = base_pos
                        + Vec3::new(
                            node.offset[0] as f32,
                            node.offset[1] as f32,
                            node.offset[2] as f32,
                        );
                    open.push((inst.uid, mode, node_world));
                }
            }
        }

        open
    }

    /// Compute a 3D magnetic snap target for placing `part_id` along a camera picking ray:
    /// 1. First checks proximity of the ray to every open `Top`/`Bottom` stack node within
    ///    `~0.95 m` capture radius (when `part_id` supports stack attachment).
    /// 2. Otherwise intersects the ray with existing vessel parts and, if `part_id` permits
    ///    radial surface attachment, computes the exact tank-wall radial offset + Y height
    ///    (quantized to `0.25 m` steps when `angle_snap` is true) with `symmetry_count`.
    pub fn compute_snap_target_from_ray(
        &self,
        catalog: &GameCatalog,
        part_id: &str,
        symmetry_count: u8,
        angle_snap: bool,
        ray_origin: Vec3,
        ray_dir: Vec3,
    ) -> Option<SnapTarget> {
        let dir_len = ray_dir.length();
        if dir_len < 1e-6 || !ray_origin.is_finite() || !ray_dir.is_finite() {
            return None;
        }
        let dir = ray_dir / dir_len;
        let new_def = catalog.part(part_id)?;
        let local_positions = compute_vessel_local_positions(&self.blueprint);
        let by_uid: HashMap<u64, &PartInstance> =
            self.blueprint.parts.iter().map(|p| (p.uid, p)).collect();

        // 1. Magnetic stack-node capture
        let supports_top_mount = new_def.node(AttachNodeKind::Bottom).is_some();
        let supports_bottom_mount = new_def.node(AttachNodeKind::Top).is_some();

        if supports_top_mount || supports_bottom_mount {
            let mut best_stack: Option<(f32, f32, SnapTarget)> = None;
            for (parent_uid, mode, node_world) in self.open_stack_nodes(catalog) {
                let compatible = match mode {
                    AttachMode::Top => supports_top_mount,
                    AttachMode::Bottom => supports_bottom_mount,
                    _ => false,
                };
                if !compatible {
                    continue;
                }
                let Some(parent_inst) = by_uid.get(&parent_uid) else {
                    continue;
                };
                let Some(parent_def) = catalog.part(&parent_inst.part_id) else {
                    continue;
                };

                // Perpendicular distance from open stack node to ray (must lie in front of camera)
                let to_node = node_world - ray_origin;
                let t_along = to_node.dot(dir);
                if t_along < 0.0 {
                    continue;
                }
                let closest_on_ray = ray_origin + dir * t_along;
                let perp_dist = (node_world - closest_on_ray).length();
                if perp_dist <= STACK_SNAP_CAPTURE_RADIUS_M {
                    let offset = compute_snap_offset(parent_def, new_def, mode);
                    let parent_world = local_positions
                        .get(&parent_uid)
                        .copied()
                        .unwrap_or_default()
                        .as_vec3();
                    let world_pos = parent_world
                        + Vec3::new(offset[0] as f32, offset[1] as f32, offset[2] as f32);

                    let better = match &best_stack {
                        None => true,
                        Some((best_perp, best_t, _)) => {
                            perp_dist < best_perp - 0.05
                                || ((perp_dist - best_perp).abs() <= 0.05 && t_along < *best_t)
                        }
                    };
                    if better {
                        best_stack = Some((
                            perp_dist,
                            t_along,
                            SnapTarget {
                                parent_uid,
                                attach_mode: mode,
                                local_offset: offset,
                                symmetry_count: 1,
                                world_pos,
                                is_stack_node: true,
                            },
                        ));
                    }
                }
            }
            if let Some((_, _, snap)) = best_stack {
                return Some(snap);
            }
        }

        // 2. Radial surface snapping onto existing rocket part walls
        if !part_allows_radial_attach(new_def) {
            return None;
        }

        let sym = sanitize_symmetry(symmetry_count);
        let mut best_surface: Option<(f32, SnapTarget)> = None;

        for inst in &self.blueprint.parts {
            let Some(parent_def) = catalog.part(&inst.part_id) else {
                continue;
            };
            // Don't surface-attach radially onto thin fins
            if parent_def.dimensions.kind == ShapeKind::Fin {
                continue;
            }
            let base_pos = local_positions
                .get(&inst.uid)
                .copied()
                .unwrap_or_default()
                .as_vec3();
            let half_h = (parent_def.dimensions.height as f32) * 0.5;
            let p_sym = inst.symmetry_count.max(1) as usize;
            let radial_r = (base_pos.x * base_pos.x + base_pos.z * base_pos.z).sqrt();
            let base_angle = base_pos.z.atan2(base_pos.x);

            for k in 0..p_sym {
                let angle = if p_sym > 1 {
                    base_angle + TAU * (k as f32) / (p_sym as f32)
                } else {
                    0.0
                };
                let pos = if p_sym > 1 && radial_r > 1e-3 {
                    Vec3::new(radial_r * angle.cos(), base_pos.y, radial_r * angle.sin())
                } else {
                    base_pos
                };
                let part_mat = Mat4::from_translation(pos) * Mat4::from_rotation_y(-angle);
                let inv_mat = part_mat.inverse();

                let local_o = inv_mat.transform_point3(ray_origin);
                let local_d = inv_mat.transform_vector3(dir);

                let hit_t = match parent_def.dimensions.kind {
                    ShapeKind::Cylinder => {
                        let radius = (parent_def.dimensions.max_radius() as f32).max(0.12);
                        ray_intersect_capped_cylinder(local_o, local_d, radius, half_h)
                    }
                    ShapeKind::Cone | ShapeKind::Frustum => {
                        let r_bot = (parent_def.dimensions.radius_bottom as f32).max(0.02);
                        let r_top = if parent_def.dimensions.kind == ShapeKind::Cone {
                            (parent_def.dimensions.radius_top as f32).max(0.01)
                        } else {
                            (parent_def.dimensions.radius_top as f32).max(0.02)
                        };
                        ray_intersect_capped_frustum(local_o, local_d, r_bot, r_top, half_h)
                    }
                    ShapeKind::Fin => None,
                };

                let Some(t) = hit_t else {
                    continue;
                };
                if t < 0.0 || best_surface.as_ref().is_some_and(|(bt, _)| t >= *bt) {
                    continue;
                }

                let local_hit = local_o + local_d * t;
                let mut y_off = local_hit.y.clamp(-half_h, half_h);
                if angle_snap {
                    y_off = ((y_off * 4.0).round() * 0.25).clamp(-half_h, half_h);
                }

                // Exact surface radius of parent at height `y_off`
                let parent_r = parent_radius_at_y(parent_def, y_off as f64);
                let child_r = if new_def.dimensions.kind == ShapeKind::Fin {
                    0.0
                } else {
                    new_def
                        .node(AttachNodeKind::Radial)
                        .map(|n| (n.offset[0] * n.offset[0] + n.offset[2] * n.offset[2]).sqrt())
                        .filter(|&r| r > 1e-4)
                        .unwrap_or_else(|| new_def.dimensions.max_radius())
                };
                let attach_r = parent_r + child_r;

                // Azimuth around the parent cylinder; angle_snap locks to 15-deg cardinal increments
                let mut hit_azimuth = local_hit.z.atan2(local_hit.x);
                if !hit_azimuth.is_finite() {
                    hit_azimuth = 0.0;
                }
                if angle_snap {
                    let step = TAU / 24.0; // 15° steps
                    hit_azimuth = (hit_azimuth / step).round() * step;
                }

                // Symmetry groups in sim_core/scene.rs lay copies around +X when sym > 1,
                // while 1x radial parts honor exact azimuth around the tank wall!
                let (ox, oz) = if sym > 1 {
                    (attach_r, 0.0)
                } else {
                    (
                        attach_r * (hit_azimuth as f64).cos(),
                        attach_r * (hit_azimuth as f64).sin(),
                    )
                };
                let local_offset = [ox, y_off as f64, oz];
                let world_pos = base_pos + Vec3::new(ox as f32, y_off, oz as f32);

                best_surface = Some((
                    t,
                    SnapTarget {
                        parent_uid: inst.uid,
                        attach_mode: AttachMode::Radial,
                        local_offset,
                        symmetry_count: sym,
                        world_pos,
                        is_stack_node: false,
                    },
                ));
            }
        }

        best_surface.map(|(_, snap)| snap)
    }
}

// -----------------------------------------------------------------------------
// Geometry & ray-intersection helpers
// -----------------------------------------------------------------------------

/// True if a catalog part is allowed to attach radially onto a tank/core wall (fins, radial
/// boosters, radial tanks, radial decouplers, landing legs, and compact orbital engines).
fn part_allows_radial_attach(def: &PartDef) -> bool {
    if def.node(AttachNodeKind::Radial).is_some() {
        return true;
    }
    if def.dimensions.kind == ShapeKind::Fin {
        return true;
    }
    // Small engines (<= 1.25m diameter) can also be clustered radially on booster skirts
    def.is_engine() && def.dimensions.max_radius() <= 0.65
}

/// Evaluate the outer surface radius of a part at local height `y` in `[-h/2, +h/2]`.
fn parent_radius_at_y(def: &PartDef, y: f64) -> f64 {
    let h = def.dimensions.height.max(1e-4);
    let t = ((y / h) + 0.5).clamp(0.0, 1.0);
    match def.dimensions.kind {
        ShapeKind::Cylinder => def.dimensions.max_radius(),
        ShapeKind::Cone | ShapeKind::Frustum => {
            def.dimensions.radius_bottom
                + (def.dimensions.radius_top - def.dimensions.radius_bottom) * t
        }
        ShapeKind::Fin => def.dimensions.max_radius(),
    }
}

pub(super) fn compute_snap_offset(
    parent_def: &PartDef,
    new_def: &PartDef,
    mode: AttachMode,
) -> [f64; 3] {
    match mode {
        AttachMode::Top => {
            let py = parent_def
                .node(AttachNodeKind::Top)
                .map(|n| n.offset[1])
                .unwrap_or(0.5 * parent_def.dimensions.height);
            let ny = new_def
                .node(AttachNodeKind::Bottom)
                .map(|n| -n.offset[1])
                .unwrap_or(0.5 * new_def.dimensions.height);
            [0.0, py + ny, 0.0]
        }
        AttachMode::Bottom | AttachMode::Root => {
            let py = parent_def
                .node(AttachNodeKind::Bottom)
                .map(|n| n.offset[1])
                .unwrap_or(-0.5 * parent_def.dimensions.height);
            let ny = new_def
                .node(AttachNodeKind::Top)
                .map(|n| -n.offset[1])
                .unwrap_or(-0.5 * new_def.dimensions.height);
            [0.0, py + ny, 0.0]
        }
        AttachMode::Radial => {
            let pr = parent_def.dimensions.max_radius();
            let nr = if new_def.dimensions.kind == ShapeKind::Fin {
                0.0
            } else {
                new_def.dimensions.max_radius()
            };
            [pr + nr, -0.25 * parent_def.dimensions.height, 0.0]
        }
    }
}

/// Exact ray vs finite Y-aligned capped cylinder (`x^2 + z^2 <= r^2`, `-half_h <= y <= half_h`).
fn ray_intersect_capped_cylinder(o: Vec3, d: Vec3, r: f32, half_h: f32) -> Option<f32> {
    let mut best_t: Option<f32> = None;
    let r2 = r * r;

    // 1. Curved side wall: (ox + t*dx)^2 + (oz + t*dz)^2 = r^2
    let a = d.x * d.x + d.z * d.z;
    if a > 1e-8 {
        let b = 2.0 * (o.x * d.x + o.z * d.z);
        let c = o.x * o.x + o.z * o.z - r2;
        let disc = b * b - 4.0 * a * c;
        if disc >= 0.0 {
            let sq = disc.sqrt();
            for t in [(-b - sq) / (2.0 * a), (-b + sq) / (2.0 * a)] {
                if t >= 0.0 {
                    let y = o.y + t * d.y;
                    if y >= -half_h && y <= half_h && best_t.map_or(true, |bt| t < bt) {
                        best_t = Some(t);
                    }
                }
            }
        }
    }

    // 2. Top & bottom circular caps at y = +/- half_h
    if d.y.abs() > 1e-8 {
        for cap_y in [-half_h, half_h] {
            let t = (cap_y - o.y) / d.y;
            if t >= 0.0 {
                let x = o.x + t * d.x;
                let z = o.z + t * d.z;
                if x * x + z * z <= r2 && best_t.map_or(true, |bt| t < bt) {
                    best_t = Some(t);
                }
            }
        }
    }

    best_t
}

/// Exact analytical ray vs capped frustum/cone along Y in `[-half_h, +half_h]`
/// with radius linearly interpolating from `r_bot` at `-half_h` to `r_top` at `+half_h`.
fn ray_intersect_capped_frustum(
    o: Vec3,
    d: Vec3,
    r_bot: f32,
    r_top: f32,
    half_h: f32,
) -> Option<f32> {
    if (r_bot - r_top).abs() < 1e-5 {
        return ray_intersect_capped_cylinder(o, d, r_bot, half_h);
    }
    let mut best_t: Option<f32> = None;
    let h = (2.0 * half_h).max(1e-5);
    // r(y) = r0 + k * y where r0 = (r_bot + r_top)/2, k = (r_top - r_bot)/h
    let r0 = 0.5 * (r_bot + r_top);
    let k = (r_top - r_bot) / h;

    // Side surface: (ox + t*dx)^2 + (oz + t*dz)^2 = (r0 + k*(oy + t*dy))^2
    let p = r0 + k * o.y;
    let q = k * d.y;
    let a = d.x * d.x + d.z * d.z - q * q;
    let b = 2.0 * (o.x * d.x + o.z * d.z - p * q);
    let c = o.x * o.x + o.z * o.z - p * p;

    if a.abs() > 1e-8 {
        let disc = b * b - 4.0 * a * c;
        if disc >= 0.0 {
            let sq = disc.sqrt();
            for t in [(-b - sq) / (2.0 * a), (-b + sq) / (2.0 * a)] {
                if t >= 0.0 {
                    let y = o.y + t * d.y;
                    if y >= -half_h && y <= half_h && best_t.map_or(true, |bt| t < bt) {
                        best_t = Some(t);
                    }
                }
            }
        }
    } else if b.abs() > 1e-8 {
        let t = -c / b;
        if t >= 0.0 {
            let y = o.y + t * d.y;
            if y >= -half_h && y <= half_h && best_t.map_or(true, |bt| t < bt) {
                best_t = Some(t);
            }
        }
    }

    // Bottom and top caps with their exact radii
    if d.y.abs() > 1e-8 {
        for (cap_y, cap_r) in [(-half_h, r_bot), (half_h, r_top)] {
            let t = (cap_y - o.y) / d.y;
            if t >= 0.0 {
                let x = o.x + t * d.x;
                let z = o.z + t * d.z;
                if x * x + z * z <= cap_r * cap_r && best_t.map_or(true, |bt| t < bt) {
                    best_t = Some(t);
                }
            }
        }
    }

    best_t
}

/// Exact ray vs swept fin prism matching `scene.rs` fin silhouette:
/// X in `[0, span]`, Z in `[-thick, +thick]`, and Y in `[-half_h, half_h - sweep*(x/span)]`
/// (leading edge sweeps back from `(0, +half_h)` to `(span, -0.15*half_h)`).
fn ray_intersect_swept_fin(o: Vec3, d: Vec3, span: f32, half_h: f32, thick: f32) -> Option<f32> {
    // Broad-phase AABB first
    let t_box = ray_intersect_aabb(
        o,
        d,
        Vec3::new(-0.02, -half_h, -thick),
        Vec3::new(span, half_h, thick),
    )?;
    // Verify intersection against the swept leading edge plane:
    // y <= half_h - (1.15 * half_h / span) * x  <=>  (1.15 * half_h / span) * x + y <= half_h
    let slope = (1.15 * half_h) / span.max(1e-4);
    let n_le = Vec3::new(slope, 1.0, 0.0);

    // Clip interval [tmin, tmax] of AABB against the swept leading-edge half-space n_le · p <= half_h
    let mut tmin = t_box;
    let mut tmax = f32::INFINITY;
    for axis in 0..3 {
        let lo = match axis {
            0 => -0.02,
            1 => -half_h,
            _ => -thick,
        };
        let hi = match axis {
            0 => span,
            1 => half_h,
            _ => thick,
        };
        let da = d[axis];
        if da.abs() >= 1e-8 {
            let t0 = (lo - o[axis]) / da;
            let t1 = (hi - o[axis]) / da;
            tmax = tmax.min(t0.max(t1));
        }
    }

    let denom = n_le.dot(d);
    let rhs = half_h - n_le.dot(o);
    if denom.abs() < 1e-8 {
        if rhs < 0.0 {
            return None;
        }
    } else {
        let t_le = rhs / denom;
        if denom > 0.0 {
            tmax = tmax.min(t_le);
        } else {
            tmin = tmin.max(t_le);
        }
    }

    if tmin <= tmax && tmax >= 0.0 {
        Some(tmin.max(0.0))
    } else {
        None
    }
}

/// Exact slab ray-AABB intersection returning nearest non-negative hit distance.
fn ray_intersect_aabb(o: Vec3, d: Vec3, bmin: Vec3, bmax: Vec3) -> Option<f32> {
    let mut tmin = 0.0_f32;
    let mut tmax = f32::INFINITY;

    for axis in 0..3 {
        let oa = o[axis];
        let da = d[axis];
        let lo = bmin[axis];
        let hi = bmax[axis];
        if da.abs() < 1e-8 {
            if oa < lo || oa > hi {
                return None;
            }
        } else {
            let inv = 1.0 / da;
            let mut t0 = (lo - oa) * inv;
            let mut t1 = (hi - oa) * inv;
            if t0 > t1 {
                std::mem::swap(&mut t0, &mut t1);
            }
            tmin = tmin.max(t0);
            tmax = tmax.min(t1);
            if tmin > tmax {
                return None;
            }
        }
    }

    Some(tmin)
}
