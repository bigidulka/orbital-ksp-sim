use super::snapping::{compute_snap_offset, fit_offset_to_scale};
use super::{
    collect_subtree_preorder, sanitize_symmetry, wrap_angle_deg, DetachedSubtree, HangarState,
    SnapTarget,
};
use sim_core::craft::rescale_attach_offset;
use sim_data::{AttachMode, AttachNodeKind, GameCatalog, PartInstance, PartScale};
use std::collections::{HashMap, HashSet};

impl HangarState {
    // -------------------------------------------------------------------------
    // Part attachment, deletion, duplication & in-place swapping
    // -------------------------------------------------------------------------

    /// Attach a catalog part onto the currently selected part (or bottom/top of stack).
    pub fn attach_part(&mut self, part_id: &str, catalog: &GameCatalog) {
        let Some(new_def) = catalog.part(part_id) else {
            return;
        };
        let parent_uid = self
            .selected_uid
            .filter(|uid| self.blueprint.parts.iter().any(|p| p.uid == *uid))
            .or_else(|| self.blueprint.parts.last().map(|p| p.uid));
        let Some(parent_uid) = parent_uid else {
            return;
        };
        let Some(parent_inst) = self
            .blueprint
            .parts
            .iter()
            .find(|p| p.uid == parent_uid)
            .cloned()
        else {
            return;
        };
        let Some(parent_def) = catalog.part(&parent_inst.part_id) else {
            return;
        };

        // Pick natural attach mode: radial-only parts prefer radial, nosecones/parachutes prefer
        // top, otherwise honor user toggle.
        let mode = if new_def.node(AttachNodeKind::Radial).is_some()
            && new_def.node(AttachNodeKind::Top).is_none()
            && new_def.node(AttachNodeKind::Bottom).is_none()
        {
            AttachMode::Radial
        } else if new_def.node(AttachNodeKind::Top).is_none()
            && new_def.node(AttachNodeKind::Bottom).is_some()
        {
            AttachMode::Top
        } else {
            self.attach_mode
        };

        let offset = compute_snap_offset(parent_def, new_def, mode);
        let sym = if mode == AttachMode::Radial {
            if self.workshop.mirror {1} else {sanitize_symmetry(self.symmetry_count)}
        } else {
            parent_inst.symmetry_count.max(1)
        };

        // Assign smart default stage index (decouplers bump stage below them!)
        let stage_index = if new_def.is_decoupler() {
            parent_inst.stage_index.max(1)
        } else if new_def.is_fairing() {
            parent_inst.stage_index.max(1)
        } else if new_def.is_parachute() {
            0
        } else if parent_def.is_decoupler() {
            parent_inst.stage_index + 1
        } else {
            parent_inst.stage_index
        };

        self.push_undo();
        let uid = self.blueprint.next_uid();
        self.append_placement(vec![PartInstance {
            uid,
            part_id: part_id.to_string(),
            parent_uid: Some(parent_uid),
            attach_mode: mode,
            local_offset: fit_offset_to_scale(
                offset,
                mode,
                &parent_inst,
                (new_def, PartScale::UNIT),
                catalog,
            ),
            local_rotation_deg: self.held_rotation_deg,
            symmetry_count: sym,
            stage_index,
            fuel_fill_ratio: 1.0,
            radius_scale: 1.0,
            height_scale: 1.0,
        }]);
        if mode != AttachMode::Radial {
            self.selected_uid = Some(uid);
        }
        self.status_message = format!("Attached {} ({:?}, {}x)", new_def.name, mode, sym);
    }

    /// Commit a part placement at an exact 3D `SnapTarget`: pushes undo snapshot, creates the
    /// `PartInstance` with exact parent/offset/mode/symmetry, selects it, and assigns a sensible
    /// default stage index.
    pub fn attach_at_snap(&mut self, part_id: &str, snap: &SnapTarget, catalog: &GameCatalog) {
        let Some(new_def) = catalog.part(part_id) else {
            return;
        };
        let Some(parent_inst) = self
            .blueprint
            .parts
            .iter()
            .find(|p| p.uid == snap.parent_uid)
            .cloned()
        else {
            return;
        };
        let Some(parent_def) = catalog.part(&parent_inst.part_id) else {
            return;
        };

        let sym = if snap.attach_mode == AttachMode::Radial {
            if self.workshop.mirror {1} else {sanitize_symmetry(snap.symmetry_count)}
        } else {
            parent_inst.symmetry_count.max(1)
        };

        // Smart default stage index matching KSP staging conventions
        let stage_index = if new_def.is_parachute() {
            0
        } else if new_def.is_decoupler() || new_def.is_fairing() {
            parent_inst.stage_index.max(1)
        } else if parent_def.is_decoupler() {
            parent_inst.stage_index + 1
        } else {
            parent_inst.stage_index
        };

        self.push_undo();
        let uid = self.blueprint.next_uid();
        self.append_placement(vec![PartInstance {
            uid,
            part_id: part_id.to_string(),
            parent_uid: Some(snap.parent_uid),
            attach_mode: snap.attach_mode,
            local_offset: snap.local_offset,
            local_rotation_deg: self.held_rotation_deg,
            symmetry_count: sym,
            stage_index,
            fuel_fill_ratio: 1.0,
            radius_scale: 1.0,
            height_scale: 1.0,
        }]);
        self.selected_uid = Some(uid);
        self.status_message = format!(
            "Snapped {} ({:?}, {}x) to #{}",
            new_def.name, snap.attach_mode, sym, snap.parent_uid
        );
    }

    /// Clone the selected part (and its attached subtree) onto the bottom or radial of its parent
    /// (or below the selected part itself for stack parts). Never clones the root part.
    pub fn duplicate_selected(&mut self, catalog: &GameCatalog) {
        let Some(target_uid) = self.selected_uid else {
            self.status_message = "Select a part to duplicate.".into();
            return;
        };
        let Some(target_inst) = self
            .blueprint
            .parts
            .iter()
            .find(|p| p.uid == target_uid)
            .cloned()
        else {
            return;
        };
        let Some(parent_uid) = target_inst.parent_uid else {
            self.status_message = "Cannot duplicate root command pod.".into();
            return;
        };
        let Some(target_def) = catalog.part(&target_inst.part_id) else {
            return;
        };

        // Collect subtree in topological (parent-before-child) order
        let subtree_uids = collect_subtree_preorder(&self.blueprint, target_uid);
        let by_uid: HashMap<u64, PartInstance> = self
            .blueprint
            .parts
            .iter()
            .map(|p| (p.uid, p.clone()))
            .collect();

        // Decide where the cloned root attaches:
        // - Radial part: attach to the same parent radially, nudged slightly downward to avoid z-fighting
        // - Stack Bottom/Top part: if target has no bottom children, attach directly below target;
        //   otherwise attach radially onto its parent so we don't overlap existing children.
        let has_children = self
            .blueprint
            .parts
            .iter()
            .any(|p| p.parent_uid == Some(target_uid));

        let (clone_parent_uid, clone_mode, clone_offset) =
            if target_inst.attach_mode == AttachMode::Radial {
                let mut off = target_inst.local_offset;
                off[1] -= (target_def.dimensions.height * 0.25).clamp(0.25, 1.0);
                (parent_uid, AttachMode::Radial, off)
            } else if !has_children
                && target_def.node(AttachNodeKind::Bottom).is_some()
                && target_def.node(AttachNodeKind::Top).is_some()
            {
                let off = compute_snap_offset(target_def, target_def, AttachMode::Bottom);
                (target_uid, AttachMode::Bottom, off)
            } else if let Some(parent_inst) = by_uid.get(&parent_uid) {
                if let Some(parent_def) = catalog.part(&parent_inst.part_id) {
                    let off = compute_snap_offset(parent_def, target_def, AttachMode::Radial);
                    (parent_uid, AttachMode::Radial, off)
                } else {
                    (parent_uid, target_inst.attach_mode, target_inst.local_offset)
                }
            } else {
                (parent_uid, target_inst.attach_mode, target_inst.local_offset)
            };

        self.push_undo();
        let mut next_uid = self.blueprint.next_uid();
        let mut uid_map: HashMap<u64, u64> = HashMap::new();
        let mut new_parts = Vec::with_capacity(subtree_uids.len());

        for old_uid in &subtree_uids {
            let new_uid = next_uid;
            next_uid += 1;
            uid_map.insert(*old_uid, new_uid);
        }

        for &old_uid in &subtree_uids {
            let orig = &by_uid[&old_uid];
            let new_uid = uid_map[&old_uid];
            if old_uid == target_uid {
                let sym = if clone_mode == AttachMode::Radial {
                    sanitize_symmetry(orig.symmetry_count.max(self.symmetry_count))
                } else {
                    1
                };
                new_parts.push(PartInstance {
                    uid: new_uid,
                    part_id: orig.part_id.clone(),
                    parent_uid: Some(clone_parent_uid),
                    attach_mode: clone_mode,
                    // Radial clones copy a live offset; freshly snapped ones are still catalog-size.
                    local_offset: match by_uid.get(&clone_parent_uid) {
                        Some(parent) if orig.attach_mode != AttachMode::Radial => {
                            let child = (target_def, orig.scale_for(target_def));
                            fit_offset_to_scale(clone_offset, clone_mode, parent, child, catalog)
                        }
                        _ => clone_offset,
                    },
                    local_rotation_deg: orig.local_rotation_deg,
                    symmetry_count: sym,
                    stage_index: orig.stage_index,
                    fuel_fill_ratio: orig.fuel_fill_ratio,
                    radius_scale: orig.radius_scale,
                    height_scale: orig.height_scale,
                });
            } else {
                let mapped_parent = orig
                    .parent_uid
                    .and_then(|pid| uid_map.get(&pid).copied())
                    .or(orig.parent_uid);
                new_parts.push(PartInstance {
                    uid: new_uid,
                    part_id: orig.part_id.clone(),
                    parent_uid: mapped_parent,
                    attach_mode: orig.attach_mode,
                    local_offset: orig.local_offset,
                    local_rotation_deg: orig.local_rotation_deg,
                    symmetry_count: orig.symmetry_count,
                    stage_index: orig.stage_index,
                    fuel_fill_ratio: orig.fuel_fill_ratio,
                    radius_scale: orig.radius_scale,
                    height_scale: orig.height_scale,
                });
            }
        }

        let new_root_uid = uid_map[&target_uid];
        let count = new_parts.len();
        self.blueprint.parts.extend(new_parts);
        self.selected_uid = Some(new_root_uid);
        self.status_message = format!("Duplicated {} ({} part(s)).", target_def.name, count);
    }

    /// Delete the selected part and any children attached beneath it (never deletes root part).
    pub fn delete_selected_part(&mut self) {
        let Some(target) = self.selected_uid else {
            return;
        };
        let is_root = self
            .blueprint
            .parts
            .iter()
            .find(|p| p.uid == target)
            .map(|p| p.parent_uid.is_none())
            .unwrap_or(true);
        if is_root {
            self.status_message = "Cannot delete root command pod.".into();
            return;
        }

        let to_remove: HashSet<u64> = collect_subtree_preorder(&self.blueprint, target)
            .into_iter()
            .collect();
        let removed_count = to_remove.len();
        self.push_undo();
        self.blueprint.parts.retain(|p| !to_remove.contains(&p.uid));
        self.selected_uid = self.blueprint.parts.last().map(|p| p.uid);
        self.status_message = format!("Removed {removed_count} part(s).");
    }

    /// Alias for `delete_selected_part` for API ergonomics.
    pub fn delete_selected(&mut self) {
        self.delete_selected_part();
    }

    /// Replace the selected part's catalog type in-place without destroying the subtree attached
    /// to it! Automatically re-snaps the part relative to its parent and shifts direct Top/Bottom
    /// and Radial children to match the new part's dimensions.
    pub fn swap_part_type(&mut self, new_part_id: &str, catalog: &GameCatalog) {
        let Some(target_uid) = self.selected_uid else {
            self.status_message = "Select a part to swap.".into();
            return;
        };
        let Some(new_def) = catalog.part(new_part_id) else {
            self.status_message = format!("Unknown part '{new_part_id}'.");
            return;
        };
        let Some(target_idx) = self.blueprint.parts.iter().position(|p| p.uid == target_uid) else {
            return;
        };
        if self.blueprint.parts[target_idx].part_id == new_part_id {
            return;
        }
        let target_clone = self.blueprint.parts[target_idx].clone();
        let old_def = catalog.part(&target_clone.part_id);

        // Compute updated offset relative to parent (if non-root)
        let new_offset = if let Some(pid) = target_clone.parent_uid {
            if let Some(parent_inst) = self.blueprint.parts.iter().find(|p| p.uid == pid) {
                if let Some(parent_def) = catalog.part(&parent_inst.part_id) {
                    match target_clone.attach_mode {
                        AttachMode::Top | AttachMode::Bottom => {
                            compute_snap_offset(parent_def, new_def, target_clone.attach_mode)
                        }
                        AttachMode::Radial => {
                            let mut off =
                                compute_snap_offset(parent_def, new_def, AttachMode::Radial);
                            off[1] = target_clone.local_offset[1];
                            off
                        }
                        AttachMode::Root => target_clone.local_offset,
                    }
                } else {
                    target_clone.local_offset
                }
            } else {
                target_clone.local_offset
            }
        } else {
            target_clone.local_offset
        };

        // Precompute new offsets for direct children so the stack remains flush with zero gaps
        let mut child_updates: Vec<(usize, [f64; 3])> = Vec::new();
        for (idx, child) in self.blueprint.parts.iter().enumerate() {
            if child.parent_uid != Some(target_uid) {
                continue;
            }
            let Some(child_def) = catalog.part(&child.part_id) else {
                continue;
            };
            match child.attach_mode {
                AttachMode::Top | AttachMode::Bottom => {
                    let off = compute_snap_offset(new_def, child_def, child.attach_mode);
                    child_updates.push((idx, off));
                }
                AttachMode::Radial => {
                    let mut off = compute_snap_offset(new_def, child_def, AttachMode::Radial);
                    // Preserve proportional vertical slide on the swapped parent
                    let y_ratio = old_def
                        .map(|od| {
                            if od.dimensions.height > 1e-6 {
                                (child.local_offset[1] / od.dimensions.height).clamp(-0.5, 0.5)
                            } else {
                                0.0
                            }
                        })
                        .unwrap_or(0.0);
                    off[1] = y_ratio * new_def.dimensions.height;
                    child_updates.push((idx, off));
                }
                AttachMode::Root => {}
            }
        }

        self.push_undo();
        self.blueprint.parts[target_idx].part_id = new_part_id.to_string();
        self.blueprint.parts[target_idx].local_offset = new_offset;
        for (idx, off) in child_updates {
            self.blueprint.parts[idx].local_offset = off;
        }
        self.status_message = format!("Swapped part #{target_uid} to {}.", new_def.name);
    }

    // -------------------------------------------------------------------------
    // Subtree Reparenting (Detached Subtree Grab / Place / Cancel / Discard)
    // -------------------------------------------------------------------------

    /// Detach a non-root part and all of its recursive descendants from the current blueprint so
    /// the user can drag and re-attach the entire subassembly elsewhere in the 3D VAB.
    ///
    /// Does not push onto `undo_stack` yet — wait until `place_subtree_at_snap` or
    /// `discard_subtree` commits, or restore seamlessly via `cancel_subtree_grab`.
    pub fn grab_subtree(&mut self, uid: u64, catalog: &GameCatalog) -> Option<DetachedSubtree> {
        let root_inst = self.blueprint.parts.iter().find(|p| p.uid == uid)?.clone();
        if root_inst.parent_uid.is_none() {
            self.status_message = "Cannot detach root command pod.".into();
            return None;
        }

        let ordered_uids = collect_subtree_preorder(&self.blueprint, uid);
        if ordered_uids.is_empty() {
            return None;
        }

        let original_blueprint = self.blueprint.clone();
        let by_uid: HashMap<u64, PartInstance> = self
            .blueprint
            .parts
            .iter()
            .map(|p| (p.uid, p.clone()))
            .collect();

        let mut parts = Vec::with_capacity(ordered_uids.len());
        for (idx, sub_uid) in ordered_uids.iter().enumerate() {
            if let Some(mut inst) = by_uid.get(sub_uid).cloned() {
                if idx == 0 {
                    inst.parent_uid = None;
                }
                parts.push(inst);
            }
        }
        if parts.is_empty() {
            return None;
        }

        let remove_set: HashSet<u64> = ordered_uids.into_iter().collect();
        self.blueprint.parts.retain(|p| !remove_set.contains(&p.uid));
        self.selected_uid = root_inst
            .parent_uid
            .filter(|pid| self.blueprint.parts.iter().any(|p| p.uid == *pid));
        self.last_nudge_uid = None;

        let part_label = catalog
            .part(&root_inst.part_id)
            .map(|d| d.name.as_str())
            .unwrap_or(root_inst.part_id.as_str());
        self.status_message = format!(
            "Picked up {} ({} part(s)) — snap to re-attach, RMB/Esc to cancel.",
            part_label,
            parts.len()
        );

        Some(DetachedSubtree {
            origin_park: None,
            root_uid: uid,
            root_part_id: root_inst.part_id,
            parts,
            original_blueprint,
        })
    }

    /// Re-seat a rotated or resized root using exactly the same correction in the ghost and on commit.
    pub fn subtree_snap_offset(&self,subtree:&DetachedSubtree,snap:&SnapTarget,catalog:&GameCatalog)->[f64;3]{
        let Some(child)=subtree.parts.first() else { return snap.local_offset; };
        let Some(cd)=catalog.part(&child.part_id) else { return snap.local_offset; };
        let cs=child.scale_for(cd);
        let Some(parent)=self.blueprint.parts.iter().find(|p|p.uid==snap.parent_uid) else{return snap.local_offset;};
        let Some(pd)=catalog.part(&parent.part_id) else{return snap.local_offset;};
        let ps=parent.scale_for(pd);
        if snap.is_stack_node {
            let kind=if snap.attach_mode==AttachMode::Top {AttachNodeKind::Bottom} else {AttachNodeKind::Top};
            if let Some(node)=cd.node(kind) {
                let v=glam::DVec3::from_array(node.offset);
                let prior=Self::euler_deg_to_quat(child.local_rotation_deg).as_dquat();
                let extra=Self::euler_deg_to_quat(self.held_rotation_deg).as_dquat();
                let correction=extra*(v-prior*(v*glam::DVec3::new(cs.radius,cs.height,cs.radius)));
                return (glam::DVec3::from_array(snap.local_offset)+correction).to_array();
            }
        }
        rescale_attach_offset(snap.local_offset,snap.attach_mode,parent.local_rotation_deg,
            (pd,ps,ps),(cd,PartScale::UNIT,cs))
    }

    /// Re-attach a previously detached `DetachedSubtree` onto a resolved 3D `SnapTarget`.
    /// Pushes `subtree.original_blueprint` onto `undo_stack` so a single Ctrl+Z reverts the whole
    /// subtree move cleanly.
    pub fn place_subtree_at_snap(
        &mut self,
        subtree: &DetachedSubtree,
        snap: &SnapTarget,
        catalog: &GameCatalog,
    ) -> bool {
        if subtree.parts.is_empty() {
            return false;
        }
        if snap.attach_mode == AttachMode::Root
            || !snap.local_offset.iter().all(|v| v.is_finite())
        {
            return false;
        }

        let existing_uids: HashSet<u64> = self.blueprint.parts.iter().map(|p| p.uid).collect();
        if !existing_uids.contains(&snap.parent_uid) {
            return false;
        }
        let has_uid_collision = subtree.parts.iter().any(|p| existing_uids.contains(&p.uid));

        let mut next_uid = self
            .blueprint
            .next_uid()
            .max(subtree.parts.iter().map(|p| p.uid).max().unwrap_or(0) + 1);

        let mut uid_map: HashMap<u64, u64> = HashMap::new();
        if has_uid_collision {
            for p in &subtree.parts {
                uid_map.insert(p.uid, next_uid);
                next_uid += 1;
            }
        }

        let sym = if snap.attach_mode == AttachMode::Radial {
            if self.workshop.mirror {1} else {sanitize_symmetry(snap.symmetry_count.max(1))}
        } else {
            self.blueprint.parts.iter().find(|p|p.uid==snap.parent_uid).map_or(1,|p|p.symmetry_count)
        };

        let mut placed_parts = subtree.parts.clone();
        if has_uid_collision {
            for p in &mut placed_parts {
                p.uid = uid_map[&p.uid];
                if let Some(pid) = p.parent_uid {
                    if let Some(&mapped_pid) = uid_map.get(&pid) {
                        p.parent_uid = Some(mapped_pid);
                    }
                }
            }
        }
        let placed_root_uid = placed_parts[0].uid;
        placed_parts[0].parent_uid = Some(snap.parent_uid);
        placed_parts[0].attach_mode = snap.attach_mode;
        placed_parts[0].local_offset = snap.local_offset;
        let old_sym = placed_parts[0].symmetry_count;
        Self::propagate_count(&mut placed_parts,old_sym,sym);
        placed_parts[0].symmetry_count = sym;
        placed_parts[0].local_offset=self.subtree_snap_offset(subtree,snap,catalog);
        if self.held_rotation_deg != [0.0, 0.0, 0.0] {
            let extra_quat = Self::euler_deg_to_quat(self.held_rotation_deg);
            for (idx, p) in placed_parts.iter_mut().enumerate() {
                if idx > 0 {
                    let off = glam::Vec3::new(
                        p.local_offset[0] as f32,
                        p.local_offset[1] as f32,
                        p.local_offset[2] as f32,
                    );
                    let rot_off = extra_quat * off;
                    p.local_offset = [rot_off.x as f64, rot_off.y as f64, rot_off.z as f64];
                }
                let part_quat = Self::euler_deg_to_quat(p.local_rotation_deg);
                let (ry, rx, rz) = (extra_quat * part_quat)
                    .normalize()
                    .to_euler(glam::EulerRot::YXZ);
                p.local_rotation_deg = [
                    wrap_angle_deg(rx.to_degrees()),
                    wrap_angle_deg(ry.to_degrees()),
                    wrap_angle_deg(rz.to_degrees()),
                ];
            }
        }

        self.record_drop(subtree);
        self.append_placement(placed_parts);
        self.selected_uid = Some(placed_root_uid);
        self.held_rotation_deg = [0.0, 0.0, 0.0];

        let part_label = catalog
            .part(&subtree.root_part_id)
            .map(|d| d.name.as_str())
            .unwrap_or(subtree.root_part_id.as_str());
        self.status_message = format!(
            "Re-attached {} ({} part(s), {:?}, {}x) to #{}.",
            part_label,
            subtree.parts.len(),
            snap.attach_mode,
            sym,
            snap.parent_uid
        );
        true
    }

    /// Cancel an active subtree grab and restore the exact pre-grab blueprint without touching the
    /// undo history.
    pub fn cancel_subtree_grab(&mut self, subtree: DetachedSubtree) {
        let root_uid = subtree.root_uid;
        if let Some(parked) = Self::original_park(&subtree) {
            self.parked_subtrees.push(parked);
        }
        self.blueprint = subtree.original_blueprint;
        self.selected_uid = Some(root_uid);
        self.ensure_valid_selection();
        self.revision = self.revision.wrapping_add(1);
        self.last_nudge_uid = None;
        self.status_message = format!("Canceled move of part #{root_uid}.");
    }

    /// Permanently discard a grabbed subtree (e.g. dragged onto the parts palette) and push
    /// `subtree.original_blueprint` onto `undo_stack` so deletion is cleanly undoable.
    pub fn discard_subtree(&mut self, subtree: DetachedSubtree) {
        let count = subtree.parts.len();
        self.record_drop(&subtree);
        self.ensure_valid_selection();
        self.status_message = format!("Discarded {count} part(s).");
    }

    // -------------------------------------------------------------------------
    // One-Click Re-Root (KSP 1 Tool)
    // -------------------------------------------------------------------------

    /// Re-root the vessel onto `new_root_uid` by reversing parent-child links along the path from
    /// `new_root_uid` up to the old root. Preserves every part's exact 3D world position, flips
    /// `Top <-> Bottom` attach modes on reversed stack edges, and pushes one atomic undo step.
    ///
    /// Returns `false` if `new_root_uid` does not exist, is already the root, has radial symmetry
    /// (`symmetry_count > 1`), or lies beneath a symmetric radial parent.
    pub fn reroot_to_part(&mut self, new_root_uid: u64, catalog: &GameCatalog) -> bool {
        let Some(target_idx) = self
            .blueprint
            .parts
            .iter()
            .position(|p| p.uid == new_root_uid)
        else {
            return false;
        };
        let target = &self.blueprint.parts[target_idx];
        if target.parent_uid.is_none() {
            return false;
        }
        if let Some(def) = catalog.part(&target.part_id) {
            if def.is_decoupler() {
                self.status_message = "Cannot make a decoupler the root part.".into();
                return false;
            }
            if def.is_parachute() || def.is_fairing() {
                self.status_message =
                    "Cannot make a parachute or fairing the root part.".into();
                return false;
            }
        }
        if target.symmetry_count != 1 || target.attach_mode == AttachMode::Radial {
            self.status_message = "Re-root requires a 1× stack-attached part.".into();
            return false;
        }

        let by_uid: HashMap<u64, usize> = self
            .blueprint
            .parts
            .iter()
            .enumerate()
            .map(|(i, p)| (p.uid, i))
            .collect();

        // Walk upward from new_root_uid -> old_root_uid, validating no cycles or radial splits.
        let mut path: Vec<u64> = Vec::new();
        let mut seen: HashSet<u64> = HashSet::new();
        let mut cursor = Some(new_root_uid);
        while let Some(uid) = cursor {
            if !seen.insert(uid) {
                return false;
            }
            let Some(&idx) = by_uid.get(&uid) else {
                return false;
            };
            let inst = &self.blueprint.parts[idx];
            if inst.symmetry_count != 1 {
                self.status_message = "Cannot re-root across a symmetric radial group.".into();
                return false;
            }
            if inst.parent_uid.is_some() && inst.attach_mode == AttachMode::Radial {
                self.status_message = "Re-root requires a stack chain back to root.".into();
                return false;
            }
            path.push(uid);
            cursor = inst.parent_uid;
        }

        if path.len() < 2 {
            return false;
        }

        // Record the exact pre-reroot 3D world position of the new root so every part stays at
        // its exact VAB world coordinate!
        let positions = sim_core::craft::compute_vessel_local_positions(&self.blueprint);
        let new_root_world = positions.get(&new_root_uid).copied().unwrap_or_default();

        // Snapshot original edges `(child_uid -> (parent_uid, attach_mode, local_offset))`
        // along `path = [new_root, ..., old_root]`.
        let orig_edges: Vec<(u64, u64, AttachMode, [f64; 3])> = path
            .windows(2)
            .map(|pair| {
                let child_uid = pair[0];
                let parent_uid = pair[1];
                let c = &self.blueprint.parts[by_uid[&child_uid]];
                (child_uid, parent_uid, c.attach_mode, c.local_offset)
            })
            .collect();

        self.push_undo();

        // Promote new_root_uid to Root at its exact pre-reroot world position.
        let new_root_idx = by_uid[&new_root_uid];
        self.blueprint.parts[new_root_idx].parent_uid = None;
        self.blueprint.parts[new_root_idx].attach_mode = AttachMode::Root;
        self.blueprint.parts[new_root_idx].local_offset = [
            new_root_world.x,
            new_root_world.y,
            new_root_world.z,
        ];
        self.blueprint.parts[new_root_idx].symmetry_count = 1;

        // Reverse each edge along the path: old parent becomes child of old child with flipped
        // attach mode (`Top <-> Bottom`) and negated `local_offset`.
        for (old_child_uid, old_parent_uid, old_mode, old_offset) in orig_edges {
            let p_idx = by_uid[&old_parent_uid];
            let flipped_mode = match old_mode {
                AttachMode::Top => AttachMode::Bottom,
                AttachMode::Bottom => AttachMode::Top,
                AttachMode::Radial => AttachMode::Radial,
                AttachMode::Root => AttachMode::Bottom,
            };
            self.blueprint.parts[p_idx].parent_uid = Some(old_child_uid);
            self.blueprint.parts[p_idx].attach_mode = flipped_mode;
            self.blueprint.parts[p_idx].local_offset =
                [-old_offset[0], -old_offset[1], -old_offset[2]];
        }

        // Keep root first in `parts` for clean serialization & inspector ergonomics.
        if new_root_idx != 0 {
            let root_part = self.blueprint.parts.remove(new_root_idx);
            self.blueprint.parts.insert(0, root_part);
        }

        self.selected_uid = Some(new_root_uid);
        let label = catalog
            .part(&self.blueprint.parts[0].part_id)
            .map(|d| d.name.as_str())
            .unwrap_or(self.blueprint.parts[0].part_id.as_str());
        self.status_message = format!("Re-rooted vessel onto {} (#{new_root_uid}).", label);
        true
    }
}
