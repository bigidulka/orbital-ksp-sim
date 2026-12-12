use super::raycast::{
    ray_intersect_capped_cylinder, ray_intersect_capped_frustum, ray_intersect_part_shape,
};
use super::{
    sanitize_symmetry, DetachedSubtree, HangarState, ParkedSubtree, SnapTarget, ROOT_Y_MAX_M,
    ROOT_Y_MIN_M, STACK_SNAP_CAPTURE_RADIUS_M,
};
use glam::{DVec3, Mat4, Quat, Vec3};
use sim_core::craft::{compute_vessel_local_positions, rescale_attach_offset};
use sim_data::{
    AttachMode, AttachNodeKind, GameCatalog, PartDef, PartInstance, PartScale, ShapeKind,
};
use std::collections::{HashMap, HashSet};
use std::f32::consts::TAU;

/// Compute exact 3D world-space poses `(part_id, world_pos, symmetry_count)` for every part in a
/// `DetachedSubtree` when its root sits at `root_world_pos`, preserving internal `local_offset`
/// chains and per-part radial symmetry counts so the entire multi-part subassembly can be rendered
/// as a semi-transparent ghost or ray-picked while parked in mid-air.
pub fn compute_subtree_part_poses(
    subtree: &DetachedSubtree,
    root_world_pos: Vec3,
) -> Vec<(String, Vec3, u8)> {
    compute_subtree_part_transforms(subtree, root_world_pos, [0.0, 0.0, 0.0])
        .into_iter()
        .zip(&subtree.parts)
        .map(|((_mesh_key, world_pos, _rot, sym), inst)| (inst.part_id.clone(), world_pos, sym))
        .collect()
}

/// Compute full 3D world-space transforms `(part_id, world_pos, world_rot, symmetry_count)` for
/// every part in a `DetachedSubtree`, applying `extra_rot_deg` (live VAB WASD/QE rotation) around
/// the subtree root and composing each part's own `local_rotation_deg` cleanly!
pub fn compute_subtree_part_transforms(
    subtree: &DetachedSubtree,
    root_world_pos: Vec3,
    extra_rot_deg: [f32; 3],
) -> Vec<(String, Vec3, Quat, u8)> {
    if subtree.parts.is_empty() {
        return Vec::new();
    }
    let root_uid = subtree.parts[0].uid;
    let by_uid: HashMap<u64, &PartInstance> = subtree.parts.iter().map(|p| (p.uid, p)).collect();
    let mut cache: HashMap<u64, DVec3> = HashMap::with_capacity(subtree.parts.len());

    fn resolve_rel(
        uid: u64,
        root_uid: u64,
        by_uid: &HashMap<u64, &PartInstance>,
        cache: &mut HashMap<u64, DVec3>,
        depth: usize,
    ) -> DVec3 {
        if uid == root_uid {
            return DVec3::ZERO;
        }
        if let Some(&pos) = cache.get(&uid) {
            return pos;
        }
        if depth > 64 {
            return DVec3::ZERO;
        }
        let Some(inst) = by_uid.get(&uid) else {
            return DVec3::ZERO;
        };
        let local = DVec3::from_array(inst.local_offset);
        let pos = match inst.parent_uid {
            Some(pid) if by_uid.contains_key(&pid) => {
                resolve_rel(pid, root_uid, by_uid, cache, depth + 1) + local
            }
            _ => local,
        };
        cache.insert(uid, pos);
        pos
    }

    let extra_quat = HangarState::euler_deg_to_quat(extra_rot_deg);
    let mut out = Vec::with_capacity(subtree.parts.len());
    for inst in &subtree.parts {
        let rel = resolve_rel(inst.uid, root_uid, &by_uid, &mut cache, 0).as_vec3();
        let rotated_rel = extra_quat * rel;
        let world_pos = root_world_pos + rotated_rel;
        let part_quat = HangarState::euler_deg_to_quat(inst.local_rotation_deg);
        let world_rot = (extra_quat * part_quat).normalize();
        out.push((
            crate::scene::part_meshes::scaled_part_mesh_key(
                &inst.part_id,
                inst.radius_scale as f32,
                inst.height_scale as f32,
            ),
            world_pos,
            world_rot,
            inst.symmetry_count.max(1),
        ));
    }
    out
}

/// Intersect a cursor ray with a vertical camera-facing plane passing through `plane_anchor`,
/// clamped cleanly inside the VAB bay bounds (`|x| <= 10.0, |z| <= 10.0, y in [-2.0, 28.0]`).
/// Lets a held part or subtree smoothly track the mouse in 3D space even when not snapped.
pub fn project_ray_to_vab_plane(
    ray_origin: Vec3,
    ray_dir: Vec3,
    cam_eye: Vec3,
    plane_anchor: Vec3,
) -> Vec3 {
    let clamp_vab = |p: Vec3| -> Vec3 {
        Vec3::new(
            p.x.clamp(-10.0, 10.0),
            p.y.clamp(-2.0, 28.0),
            p.z.clamp(-10.0, 10.0),
        )
    };
    let dir_len = ray_dir.length();
    if dir_len < 1e-6
        || !ray_origin.is_finite()
        || !ray_dir.is_finite()
        || !cam_eye.is_finite()
        || !plane_anchor.is_finite()
    {
        return clamp_vab(if plane_anchor.is_finite() {
            plane_anchor
        } else {
            Vec3::ZERO
        });
    }
    let dir = ray_dir / dir_len;

    // Vertical plane normal facing the camera horizontally (lies in the XZ plane)
    let mut normal = Vec3::new(cam_eye.x - plane_anchor.x, 0.0, cam_eye.z - plane_anchor.z);
    if normal.length_squared() < 1e-6 {
        normal = Vec3::new(-dir.x, 0.0, -dir.z);
    }
    if normal.length_squared() < 1e-6 {
        normal = Vec3::Z;
    } else {
        normal = normal.normalize();
    }

    let denom = dir.dot(normal);
    if denom.abs() > 1e-5 {
        let t = (plane_anchor - ray_origin).dot(normal) / denom;
        if t.is_finite() && t > 0.0 {
            return clamp_vab(ray_origin + dir * t);
        }
    }

    let fallback_t = (plane_anchor - ray_origin).length().clamp(2.0, 40.0);
    clamp_vab(ray_origin + dir * fallback_t)
}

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
                let inv=(Quat::from_rotation_y(-angle)*Self::euler_deg_to_quat(inst.local_rotation_deg)).inverse();
                let (o, d) = ray_in_unscaled_space(inst.scale_for(def), Vec3::ZERO, inv*(ray_origin-pos), inv*dir);
                if let Some(t) = ray_intersect_part_shape(def, Vec3::ZERO, 0.0, o, d) {
                    if t >= 0.0 && best_hit.map_or(true, |(_, bt)| t < bt) {
                        best_hit = Some((inst.uid, t));
                    }
                }
            }
        }

        best_hit.map(|(uid, _)| uid)
    }

    /// Cast a 3D world-space ray against every part (including radial symmetry copies) of every
    /// floating `ParkedSubtree`, returning the closest hit `parked_id` so clicking a translucent
    /// ghost picks it straight back up into the cursor hand.
    pub fn pick_parked_subtree_from_ray(
        &self,
        catalog: &GameCatalog,
        ray_origin: Vec3,
        ray_dir: Vec3,
    ) -> Option<u64> {
        let dir_len = ray_dir.length();
        if dir_len < 1e-6
            || !ray_origin.is_finite()
            || !ray_dir.is_finite()
            || self.parked_subtrees.is_empty()
        {
            return None;
        }
        let dir = ray_dir / dir_len;
        let mut best_hit: Option<(u64, f32)> = None;

        for parked in &self.parked_subtrees {
            let poses = compute_subtree_part_poses(&parked.subtree, parked.world_pos);
            for (inst, (_part_id, world_pos, sym_u8)) in parked.subtree.parts.iter().zip(poses) {
                let Some(def) = catalog.part(&inst.part_id) else {
                    continue;
                };
                let sym = sym_u8.max(1) as usize;
                let rel = world_pos - parked.world_pos;
                let radial_r = (rel.x * rel.x + rel.z * rel.z).sqrt();
                let base_angle = rel.z.atan2(rel.x);

                for k in 0..sym {
                    let angle = if sym > 1 {
                        base_angle + TAU * (k as f32) / (sym as f32)
                    } else {
                        0.0
                    };
                    let pos = if sym > 1 && radial_r > 1e-3 {
                        Vec3::new(
                            parked.world_pos.x + radial_r * angle.cos(),
                            world_pos.y,
                            parked.world_pos.z + radial_r * angle.sin(),
                        )
                    } else {
                        world_pos
                    };
                    let inv=(Quat::from_rotation_y(-angle)*Self::euler_deg_to_quat(inst.local_rotation_deg)).inverse();
                let (o, d) = ray_in_unscaled_space(inst.scale_for(def), Vec3::ZERO, inv*(ray_origin-pos), inv*dir);
                    if let Some(t) = ray_intersect_part_shape(def, Vec3::ZERO, 0.0, o, d) {
                        if t >= 0.0 && best_hit.map_or(true, |(_, bt)| t < bt) {
                            best_hit = Some((parked.id, t));
                        }
                    }
                }
            }
        }

        best_hit.map(|(id, _)| id)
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
            let scale = inst.scale_for(def);

            for (node_kind, is_top, mode) in [
                (AttachNodeKind::Top, true, AttachMode::Top),
                (AttachNodeKind::Bottom, false, AttachMode::Bottom),
            ] {
                if occupied.contains(&(inst.uid, is_top)) {
                    continue;
                }
                if let Some(node) = def.node(node_kind) {
                    let local = Self::euler_deg_to_quat(inst.local_rotation_deg)*Vec3::new(
                        (node.offset[0]*scale.radius) as f32,
                        (node.offset[1]*scale.height) as f32,
                        (node.offset[2]*scale.radius) as f32,
                    );
                    let count=inst.symmetry_count.max(1);
                    for i in 0..count {
                        let angle=if count==1 {0.0} else {base_pos.z.atan2(base_pos.x)+TAU*f32::from(i)/f32::from(count)};
                        let pivot=if count==1 {base_pos} else {Vec3::new(base_pos.x.hypot(base_pos.z),base_pos.y,0.0)};
                        open.push((inst.uid,mode,Quat::from_rotation_y(-angle)*(pivot+local)));
                    }
                }
            }
        }

        open
    }

    /// Compute a 3D magnetic snap target for placing `part_id` along a camera picking ray:
    /// 1. First checks proximity of the ray to every open `Top`/`Bottom` stack node within
    ///    `STACK_SNAP_CAPTURE_RADIUS_M` (`1.35 m`) capture radius (when `part_id` supports stack
    ///    attachment on either open `Top` or `Bottom` node).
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
                let Some(parent_def) = catalog.part(&parent_inst.part_id) else { continue; };
                let (on_parent,on_child) = if mode == AttachMode::Top {
                    (AttachNodeKind::Top, AttachNodeKind::Bottom)
                } else {
                    (AttachNodeKind::Bottom, AttachNodeKind::Top)
                };
                let (Some(a),Some(b))=(parent_def.node(on_parent),new_def.node(on_child)) else {continue;};
                let scale=parent_inst.scale_for(parent_def);
                let parent_axis=Self::euler_deg_to_quat(parent_inst.local_rotation_deg).as_dquat();
                let child_axis=Self::euler_deg_to_quat(self.held_rotation_deg).as_dquat();
                let parent_offset=parent_axis*(DVec3::from_array(a.offset)*DVec3::new(scale.radius,scale.height,scale.radius));
                let child_offset=child_axis*DVec3::from_array(b.offset);
                let offset=(parent_offset-child_offset).to_array();
                let world_pos=node_world-child_offset.as_vec3();

                // Measure perpendicular distance from cursor ray to BOTH the open node AND the
                // resulting part center (so dragging a tall tank/pod near either the node seam or
                // its natural snapped placement center captures effortlessly).
                let ray_dist_to = |pt: Vec3| -> Option<(f32, f32)> {
                    let to_pt = pt - ray_origin;
                    let t_along = to_pt.dot(dir);
                    if t_along < 0.0 {
                        return None;
                    }
                    let closest = ray_origin + dir * t_along;
                    Some(((pt - closest).length(), t_along))
                };

                let best_anchor = match (ray_dist_to(node_world), ray_dist_to(world_pos)) {
                    (Some((dn, tn)), Some((dc, tc))) => {
                        if dn <= dc {
                            Some((dn, tn))
                        } else {
                            Some((dc, tc))
                        }
                    }
                    (Some(a), None) | (None, Some(a)) => Some(a),
                    (None, None) => None,
                };
                let Some((perp_dist, t_along)) = best_anchor else {
                    continue;
                };
                if perp_dist <= STACK_SNAP_CAPTURE_RADIUS_M {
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
                                symmetry_count: parent_inst.symmetry_count.max(1),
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

        let sym = if self.workshop.mirror {1} else {sanitize_symmetry(symmetry_count)};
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
            let dims = inst.scale_for(parent_def).apply(parent_def.dimensions);
            let half_h = (dims.height as f32) * 0.5;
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
                let parent_turn=Self::euler_deg_to_quat(inst.local_rotation_deg);
                let part_mat = Mat4::from_translation(pos) * Mat4::from_rotation_y(-angle) * Mat4::from_quat(parent_turn);
                let inv_mat = part_mat.inverse();

                let local_o = inv_mat.transform_point3(ray_origin);
                let local_d = inv_mat.transform_vector3(dir);

                let hit_t = match dims.kind {
                    ShapeKind::Cylinder => {
                        let radius = (dims.max_radius() as f32).max(0.12);
                        ray_intersect_capped_cylinder(local_o, local_d, radius, half_h)
                    }
                    ShapeKind::Cone | ShapeKind::Frustum => {
                        let r_bot = (dims.radius_bottom as f32).max(0.02);
                        let r_top = if dims.kind == ShapeKind::Cone {
                            (dims.radius_top as f32).max(0.01)
                        } else {
                            (dims.radius_top as f32).max(0.02)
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
                let attach_r = dims.outer_radius_at(y_off as f64) + new_def.radial_mount_radius();

                // Azimuth around the parent cylinder; angle_snap locks to 15-deg cardinal increments
                let mut hit_azimuth = local_hit.z.atan2(local_hit.x);
                if !hit_azimuth.is_finite() {
                    hit_azimuth = 0.0;
                }
                if angle_snap {
                    let step = TAU / if self.workshop.fine_rotation {72.0} else {24.0};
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
                let local_offset = (parent_turn.as_dquat()*DVec3::new(ox,y_off as f64,oz)).to_array();
                let world_pos = base_pos + Vec3::from_array(local_offset.map(|v|v as f32));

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

    // -------------------------------------------------------------------------
    // Parked Floating Ghost Subtrees & Root Pod Vertical Lift (KSP 1 Sandbox)
    // -------------------------------------------------------------------------

    /// Park a held detached subtree hovering in mid-air at `world_pos` as a translucent ghost.
    /// Commits 1 atomic undo step for detaching it from `subtree.original_blueprint` (if changed).
    pub fn park_subtree(&mut self, subtree: DetachedSubtree, world_pos: Vec3) -> u64 {
        let world_pos = if world_pos.is_finite() { world_pos } else { Vec3::ZERO };
        let count = subtree.parts.len();
        self.record_drop(&subtree);
        let mut subtree = subtree;
        subtree.origin_park = None;
        Self::rotate_assembly(&mut subtree.parts, Self::euler_deg_to_quat(self.held_rotation_deg));
        self.ensure_valid_selection();

        let id = self.next_parked_id;
        self.next_parked_id = self.next_parked_id.wrapping_add(1).max(1);
        self.parked_subtrees.push(ParkedSubtree { id, subtree, world_pos });
        self.status_message = format!(
            "Parked ghost subassembly #{id} ({count} part(s)) — click it again to pick up."
        );
        id
    }

    /// Drop a fresh catalog part directly into mid-air as a parked translucent ghost subtree.
    pub fn park_new_part(
        &mut self,
        part_id: &str,
        symmetry_count: u8,
        world_pos: Vec3,
        catalog: &GameCatalog,
    ) -> Option<u64> {
        let def = catalog.part(part_id)?;
        let world_pos = if world_pos.is_finite() { world_pos } else { Vec3::ZERO };
        let sym = sanitize_symmetry(symmetry_count.max(1));
        let max_parked_uid = self
            .parked_subtrees
            .iter()
            .flat_map(|ps| ps.subtree.parts.iter().map(|p| p.uid))
            .max()
            .unwrap_or(0);
        let root_uid = self.blueprint.next_uid().max(max_parked_uid + 1);
        let part = PartInstance {
            uid: root_uid,
            part_id: part_id.to_string(),
            parent_uid: None,
            attach_mode: AttachMode::Bottom,
            local_offset: [0.0; 3],
            local_rotation_deg: self.held_rotation_deg,
            symmetry_count: sym,
            stage_index: if def.is_parachute() { 0 } else { 1 },
            fuel_fill_ratio: 1.0,
            radius_scale: 1.0,
            height_scale: 1.0,
        };
        let subtree = DetachedSubtree {
            origin_park: None,
            root_uid,
            root_part_id: part_id.to_string(),
            parts: vec![part],
            original_blueprint: self.blueprint.clone(),
        };
        self.push_undo();
        let id = self.next_parked_id;
        self.next_parked_id = self.next_parked_id.wrapping_add(1).max(1);
        self.parked_subtrees.push(ParkedSubtree { id, subtree, world_pos });
        self.status_message = format!("Parked {} ghost #{id} in VAB.", def.name);
        Some(id)
    }

    /// Pick a hovering parked ghost subtree back up into the cursor hand.
    pub fn unpark_subtree(&mut self, parked_id: u64) -> Option<DetachedSubtree> {
        let idx = self.parked_subtrees.iter().position(|p| p.id == parked_id)?;
        let mut parked = self.parked_subtrees.remove(idx);
        parked.subtree.original_blueprint = self.blueprint.clone();
        parked.subtree.origin_park = Some((parked.id, parked.world_pos));
        self.revision = self.revision.wrapping_add(1);
        self.status_message = format!(
            "Picked up parked ghost #{parked_id} ({} part(s)).",
            parked.subtree.parts.len()
        );
        Some(parked.subtree)
    }

    /// Permanently remove a hovering parked ghost subtree from the VAB floor/air.
    pub fn delete_parked_subtree(&mut self, parked_id: u64) -> bool {
        let Some(idx) = self.parked_subtrees.iter().position(|p| p.id == parked_id) else {
            return false;
        };
        self.push_undo();
        self.parked_subtrees.remove(idx);
        self.status_message = format!("Deleted parked ghost #{parked_id}.");
        true
    }

    /// Current root part's world-space offset in the VAB (`[0.0, y, 0.0]`).
    pub fn root_world_offset(&self) -> Vec3 {
        self.blueprint
            .parts
            .iter()
            .find(|p| p.parent_uid.is_none())
            .map(|p| {
                Vec3::new(
                    p.local_offset[0] as f32,
                    p.local_offset[1] as f32,
                    p.local_offset[2] as f32,
                )
            })
            .unwrap_or(Vec3::ZERO)
    }

    /// Lift or lower the root part vertically in the VAB bay (`x = z = 0`, `y in [-4, 24]`),
    /// coalescing consecutive drags into a single undo entry.
    pub fn shift_root_offset(&mut self, delta_xyz: [f64; 3], _catalog: &GameCatalog) {
        if !delta_xyz.iter().all(|v| v.is_finite()) {
            return;
        }
        let Some(idx) = self.blueprint.parts.iter().position(|p| p.parent_uid.is_none()) else {
            return;
        };
        let root_uid = self.blueprint.parts[idx].uid;
        let current = self.blueprint.parts[idx].local_offset;
        let next = [0.0, (current[1] + delta_xyz[1]).clamp(ROOT_Y_MIN_M, ROOT_Y_MAX_M), 0.0];
        if (next[0] - current[0]).abs() <= 1e-9
            && (next[1] - current[1]).abs() <= 1e-9
            && (next[2] - current[2]).abs() <= 1e-9
        {
            return;
        }
        if self.last_nudge_uid != Some(root_uid) {
            self.push_undo();
            self.last_nudge_uid = Some(root_uid);
        } else {
            self.dirty = true;
            self.redo_stack.clear();
            self.revision = self.revision.wrapping_add(1);
        }
        self.blueprint.parts[idx].local_offset = next;
        self.status_message = format!("Lifted vessel root to Y = {:+.2} m.", next[1]);
    }

    /// Convenience wrapper for lifting/lowering the root part strictly along VAB vertical Y.
    pub fn move_root_vertical(&mut self, delta_y: f64, catalog: &GameCatalog) {
        self.shift_root_offset([0.0, delta_y, 0.0], catalog);
    }
}

// -----------------------------------------------------------------------------
// Geometry & attachment offset helpers
// -----------------------------------------------------------------------------

/// True if a catalog part is allowed to attach radially onto a tank/core wall (fins, radial
/// boosters, radial tanks, radial decouplers, landing legs, and compact orbital engines).
pub(super) fn part_allows_radial_attach(def: &PartDef) -> bool {
    if def.node(AttachNodeKind::Radial).is_some() {
        return true;
    }
    if def.dimensions.kind == ShapeKind::Fin {
        return true;
    }
    // Small engines (<= 1.25m diameter) can also be clustered radially on booster skirts
    def.is_engine() && def.dimensions.max_radius() <= 0.65
}

/// Map a world ray into the frame where a scaled tank at `pos` has its catalog dimensions, so the
/// analytical shape tests apply unchanged. The hit distance `t` keeps its world-space meaning.
fn ray_in_unscaled_space(scale: PartScale, pos: Vec3, origin: Vec3, dir: Vec3) -> (Vec3, Vec3) {
    let s = Vec3::new(scale.radius as f32, scale.height as f32, scale.radius as f32);
    (pos + (origin - pos) / s, dir / s)
}

/// Adapt a catalog-size offset from `compute_snap_offset` to the actual scales of both parts.
pub(super) fn fit_offset_to_scale(
    offset: [f64; 3],
    mode: AttachMode,
    parent: &PartInstance,
    (child_def, child_scale): (&PartDef, PartScale),
    catalog: &GameCatalog,
) -> [f64; 3] {
    let Some(parent_def) = catalog.part(&parent.part_id) else {
        return offset;
    };
    rescale_attach_offset(
        offset,
        mode,
        [0.0; 3],
        (parent_def, PartScale::UNIT, parent.scale_for(parent_def)),
        (child_def, PartScale::UNIT, child_scale),
    )
}

/// Canonical attach offset between two parts at catalog (1:1) size.
pub(super) fn compute_snap_offset(
    parent_def: &PartDef,
    new_def: &PartDef,
    mode: AttachMode,
) -> [f64; 3] {
    match mode {
        AttachMode::Top => {
            let py = parent_def.stack_node_y(AttachNodeKind::Top);
            [0.0, py - new_def.stack_node_y(AttachNodeKind::Bottom), 0.0]
        }
        AttachMode::Bottom | AttachMode::Root => {
            let py = parent_def.stack_node_y(AttachNodeKind::Bottom);
            [0.0, py - new_def.stack_node_y(AttachNodeKind::Top), 0.0]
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
