#![allow(dead_code)]

use glam::{Mat4, Vec3};
use sim_core::craft::{compute_vessel_local_positions, extract_engine_spec};
use sim_core::{analyze_staging, Vessel};
use sim_data::{
    AttachMode, AttachNodeKind, GameCatalog, PartCategory, PartDef, PartInstance, PartModule,
    ShapeKind, VesselBlueprint,
};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::f32::consts::TAU;
use std::path::PathBuf;

const MAX_UNDO_HISTORY: usize = 40;
const ALLOWED_SYMMETRY: [u8; 6] = [1, 2, 3, 4, 6, 8];
const STACK_SNAP_CAPTURE_RADIUS_M: f32 = 0.95;
const MAX_OFFSET_NUDGE_M: f64 = 3.5;

/// Backwards-compatible alias for part entries inside `VesselBlueprint` / `DetachedSubtree`.
pub type BlueprintPart = PartInstance;

/// Resolved 3D magnetic placement target computed from a VAB cursor ray.
#[derive(Debug, Clone)]
pub struct SnapTarget {
    pub parent_uid: u64,
    pub attach_mode: AttachMode,
    pub local_offset: [f64; 3],
    pub symmetry_count: u8,
    pub world_pos: Vec3,
    pub is_stack_node: bool,
}

/// Detached part subtree currently held by the cursor for KSP 1-style VAB reparenting.
#[derive(Debug, Clone)]
pub struct DetachedSubtree {
    pub root_uid: u64,
    pub root_part_id: String,
    /// All parts belonging to this detached subtree (root first, followed by descendants).
    /// `parts[0].parent_uid` is `None`; children keep their internal `parent_uid` links intact!
    pub parts: Vec<PartInstance>,
    /// Original blueprint snapshot before grabbing, so pressing Escape / right-click cancels
    /// cleanly and committing a drop or discard pushes one atomic undo step.
    pub original_blueprint: VesselBlueprint,
}

/// Severity level for an automated VAB engineering pre-flight check.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum CheckSeverity {
    Ok,
    Info,
    Warn,
    Error,
}

/// One diagnostic line produced by `HangarState::run_engineering_checks`.
#[derive(Debug, Clone)]
pub struct EngineeringCheck {
    pub severity: CheckSeverity,
    pub code: &'static str,
    pub title: String,
    pub detail: String,
}

/// Hangar / VAB editor state managing live blueprint editing, undo/redo, subtree manipulation,
/// per-part tweakables, engineering checks, ray picking, and TOML save/load.
pub struct HangarState {
    pub blueprint: VesselBlueprint,
    pub selected_category: PartCategory,
    pub selected_uid: Option<u64>,
    pub attach_mode: AttachMode,
    pub symmetry_count: u8,
    pub show_com_cop: bool,
    pub save_slug: String,
    pub status_message: String,
    pub search_query: String,
    pub dirty: bool,
    undo_stack: Vec<VesselBlueprint>,
    redo_stack: Vec<VesselBlueprint>,
    last_nudge_uid: Option<u64>,
}

impl HangarState {
    pub fn new(catalog: &GameCatalog) -> Self {
        let blueprint = catalog
            .vessels
            .get("orbital_starter")
            .or_else(|| catalog.vessels.values().next())
            .cloned()
            .unwrap_or_else(|| blank_blueprint_for_pod("pod_mk1", catalog));
        let selected_uid = blueprint.parts.last().map(|p| p.uid);
        Self {
            save_slug: "custom_launcher".into(),
            blueprint,
            selected_category: PartCategory::Tank,
            selected_uid,
            attach_mode: AttachMode::Bottom,
            symmetry_count: 1,
            show_com_cop: true,
            status_message: "Ready in VAB. Select a part to attach or click LAUNCH.".into(),
            search_query: String::new(),
            dirty: false,
            undo_stack: Vec::new(),
            redo_stack: Vec::new(),
            last_nudge_uid: None,
        }
    }

    // -------------------------------------------------------------------------
    // Undo / Redo history
    // -------------------------------------------------------------------------

    fn push_undo(&mut self) {
        self.push_undo_snapshot(self.blueprint.clone());
    }

    fn push_undo_snapshot(&mut self, snapshot: VesselBlueprint) {
        self.undo_stack.push(snapshot);
        if self.undo_stack.len() > MAX_UNDO_HISTORY {
            let overflow = self.undo_stack.len() - MAX_UNDO_HISTORY;
            self.undo_stack.drain(0..overflow);
        }
        self.redo_stack.clear();
        self.dirty = true;
        self.last_nudge_uid = None;
    }

    pub fn can_undo(&self) -> bool {
        !self.undo_stack.is_empty()
    }

    pub fn can_redo(&self) -> bool {
        !self.redo_stack.is_empty()
    }

    pub fn undo(&mut self) {
        let Some(prev) = self.undo_stack.pop() else {
            self.status_message = "Nothing to undo.".into();
            return;
        };
        self.redo_stack.push(self.blueprint.clone());
        self.blueprint = prev;
        self.dirty = true;
        self.last_nudge_uid = None;
        self.ensure_valid_selection();
        self.status_message = format!(
            "Undid last action ({} undo step(s) left).",
            self.undo_stack.len()
        );
    }

    pub fn redo(&mut self) {
        let Some(next) = self.redo_stack.pop() else {
            self.status_message = "Nothing to redo.".into();
            return;
        };
        self.undo_stack.push(self.blueprint.clone());
        if self.undo_stack.len() > MAX_UNDO_HISTORY {
            self.undo_stack.remove(0);
        }
        self.blueprint = next;
        self.dirty = true;
        self.last_nudge_uid = None;
        self.ensure_valid_selection();
        self.status_message = format!(
            "Redid action ({} redo step(s) left).",
            self.redo_stack.len()
        );
    }

    fn ensure_valid_selection(&mut self) {
        let valid = self
            .selected_uid
            .is_some_and(|u| self.blueprint.parts.iter().any(|p| p.uid == u));
        if !valid {
            self.selected_uid = self.blueprint.parts.last().map(|p| p.uid);
        }
    }

    // -------------------------------------------------------------------------
    // Presets, blank vessel & saving
    // -------------------------------------------------------------------------

    pub fn load_preset(&mut self, key: &str, catalog: &GameCatalog) {
        if let Some(bp) = catalog.vessels.get(key) {
            self.push_undo();
            self.blueprint = bp.clone();
            self.selected_uid = self.blueprint.parts.last().map(|p| p.uid);
            self.status_message = format!("Loaded preset '{}'", self.blueprint.name);
        }
    }

    /// Start a clean blank rocket with a single Command Pod (uses the currently selected pod if
    /// it is a Command Pod, otherwise `pod_mk1` or the first catalog pod).
    pub fn new_blank(&mut self, catalog: &GameCatalog) {
        let preferred_pod = self
            .selected_uid
            .and_then(|u| self.blueprint.parts.iter().find(|p| p.uid == u))
            .and_then(|inst| catalog.part(&inst.part_id))
            .filter(|def| def.category == PartCategory::Pod && def.has_command())
            .map(|def| def.id.as_str())
            .or_else(|| catalog.part("pod_mk1").map(|d| d.id.as_str()))
            .or_else(|| {
                catalog
                    .parts
                    .values()
                    .find(|d| d.has_command())
                    .map(|d| d.id.as_str())
            })
            .unwrap_or("pod_mk1");

        self.push_undo();
        self.blueprint = blank_blueprint_for_pod(preferred_pod, catalog);
        self.selected_uid = Some(1);
        self.status_message = format!("Started new blank rocket with '{}'.", preferred_pod);
    }

    /// Save the current blueprint to `data/vessels/<save_slug>.toml`.
    pub fn save_current(&mut self, catalog: &GameCatalog) -> Result<PathBuf, String> {
        match catalog.save_vessel_blueprint(&self.save_slug, &self.blueprint) {
            Ok(path) => {
                self.status_message = format!("Saved blueprint to {}", path.display());
                Ok(path)
            }
            Err(e) => {
                let msg = format!("Save failed: {e}");
                self.status_message = msg.clone();
                Err(msg)
            }
        }
    }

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
            sanitize_symmetry(self.symmetry_count)
        } else {
            1
        };

        // Assign smart default stage index (decouplers bump stage below them!)
        let stage_index = if new_def.is_decoupler() {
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
        self.blueprint.parts.push(PartInstance {
            uid,
            part_id: part_id.to_string(),
            parent_uid: Some(parent_uid),
            attach_mode: mode,
            local_offset: offset,
            symmetry_count: sym,
            stage_index,
            fuel_fill_ratio: 1.0,
        });
        if mode != AttachMode::Radial {
            self.selected_uid = Some(uid);
        }
        self.status_message = format!("Attached {} ({:?}, {}x)", new_def.name, mode, sym);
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
            } else if !has_children && target_def.node(AttachNodeKind::Bottom).is_some()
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
                    local_offset: clone_offset,
                    symmetry_count: sym,
                    stage_index: orig.stage_index,
                    fuel_fill_ratio: orig.fuel_fill_ratio,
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
                    symmetry_count: orig.symmetry_count,
                    stage_index: orig.stage_index,
                    fuel_fill_ratio: orig.fuel_fill_ratio,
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
                            let mut off = compute_snap_offset(parent_def, new_def, AttachMode::Radial);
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
    // Staging & per-part tweakables
    // -------------------------------------------------------------------------

    /// Reassign a part's stage index cleanly (+1 or -1).
    pub fn adjust_part_stage(&mut self, uid: u64, delta: i32) {
        let Some(idx) = self.blueprint.parts.iter().position(|p| p.uid == uid) else {
            return;
        };
        let next = (self.blueprint.parts[idx].stage_index as i32 + delta).clamp(0, 12) as u32;
        if self.blueprint.parts[idx].stage_index != next {
            self.push_undo();
            self.blueprint.parts[idx].stage_index = next;
        }
    }

    /// Alias for `adjust_part_stage` for API compatibility.
    pub fn move_stage(&mut self, uid: u64, delta: i32) {
        self.adjust_part_stage(uid, delta);
    }

    /// Set the selected part's propellant fill ratio (`0.0..=1.0`) to tune wet mass & TWR.
    pub fn set_selected_fuel_ratio(&mut self, ratio: f64) {
        let Some(uid) = self.selected_uid else {
            return;
        };
        let clamped = ratio.clamp(0.0, 1.0);
        let Some(idx) = self.blueprint.parts.iter().position(|p| p.uid == uid) else {
            return;
        };
        if (self.blueprint.parts[idx].fuel_fill_ratio - clamped).abs() > 1e-6 {
            self.push_undo();
            self.blueprint.parts[idx].fuel_fill_ratio = clamped;
            self.status_message = format!("Set part #{uid} fuel fill to {:.0}%.", clamped * 100.0);
        }
    }

    /// Set the selected part's radial symmetry (`1, 2, 3, 4, 6, 8`).
    pub fn set_selected_symmetry(&mut self, count: u8) {
        let Some(uid) = self.selected_uid else {
            return;
        };
        let sym = sanitize_symmetry(count);
        let Some(idx) = self.blueprint.parts.iter().position(|p| p.uid == uid) else {
            return;
        };
        if self.blueprint.parts[idx].parent_uid.is_none() {
            self.status_message = "Root part must have 1× symmetry.".into();
            return;
        }
        if self.blueprint.parts[idx].attach_mode != AttachMode::Radial && sym > 1 {
            self.status_message = "Symmetry > 1× applies to radially attached parts.".into();
            return;
        }
        if self.blueprint.parts[idx].symmetry_count != sym {
            self.push_undo();
            self.blueprint.parts[idx].symmetry_count = sym;
            self.status_message = format!("Set part #{uid} symmetry to {sym}×.");
        }
    }

    /// Adjust the selected part's vertical offset (`local_offset[1] += dy`), clamped safely.
    pub fn set_selected_vertical_offset(&mut self, dy: f64) {
        let Some(uid) = self.selected_uid else {
            return;
        };
        if dy.abs() < 1e-9 || !dy.is_finite() {
            return;
        }
        let Some(idx) = self.blueprint.parts.iter().position(|p| p.uid == uid) else {
            return;
        };
        if self.blueprint.parts[idx].parent_uid.is_none() {
            return;
        }
        self.push_undo();
        let next_y = (self.blueprint.parts[idx].local_offset[1] + dy).clamp(-25.0, 25.0);
        self.blueprint.parts[idx].local_offset[1] = next_y;
        self.status_message = format!("Adjusted part #{uid} Y offset to {next_y:+.2} m.");
    }

    /// Directly set the selected part's stage index (`0..=12`).
    pub fn set_selected_stage(&mut self, stage: u32) {
        let Some(uid) = self.selected_uid else {
            return;
        };
        let clamped = stage.min(12);
        let Some(idx) = self.blueprint.parts.iter().position(|p| p.uid == uid) else {
            return;
        };
        if self.blueprint.parts[idx].stage_index != clamped {
            self.push_undo();
            self.blueprint.parts[idx].stage_index = clamped;
            self.status_message = format!("Moved part #{uid} to Stage {clamped}.");
        }
    }

    /// Smart KSP auto-stager: traverses the part tree from root downward across stack and radial
    /// decouplers so that:
    /// - Parachutes & command/capsule above the uppermost decoupler sit in Stage 0 (or Stage 1 if
    ///   they have an upper engine/tank before the first decoupler),
    /// - Each stack decoupler bumps the stage index for everything attached below it,
    /// - Radial booster decouplers + their attached boosters fire in the bottom-most liftoff stage
    ///   and drop cleanly before the core upper-stage decoupler!
    ///
    /// Convention in `sim_core`: stages execute from highest `stage_index` down to `0`, and a
    /// decoupler fires in the SAME stage as the upper engine that ignites right after separation
    /// (e.g. `orbital_starter`: Stage 2 = lower tank + lower engine + fins; Stage 1 = interstage
    /// decoupler + upper tank + upper engine; Stage 0 = pod + heat shield + parachute).
    pub fn auto_stage(&mut self, catalog: &GameCatalog) {
        if self.blueprint.parts.is_empty() {
            return;
        }

        let by_uid: HashMap<u64, &PartInstance> =
            self.blueprint.parts.iter().map(|p| (p.uid, p)).collect();
        let mut children_map: HashMap<u64, Vec<u64>> = HashMap::new();
        let mut root_uid = self.blueprint.parts[0].uid;
        for p in &self.blueprint.parts {
            if let Some(pid) = p.parent_uid {
                children_map.entry(pid).or_default().push(p.uid);
            } else {
                root_uid = p.uid;
            }
        }

        // First identify whether the craft has any engine above the highest decoupler (upper stage)
        // vs pure recovery pod (pod + chute + heat shield).
        // Compute stack decoupler depth for every part:
        // - Stack decoupler itself stays at `depth` (fires with the stage ABOVE it),
        // - Children below a stack decoupler move to `depth + 1`.
        // - Radial decoupler stays at `depth_below_core` (drops the radial booster after liftoff),
        //   while engines/tanks attached to that radial decoupler fire at `radial_liftoff_stage`.
        let mut stack_depth: HashMap<u64, u32> = HashMap::new();
        let mut under_radial_decoupler: HashSet<u64> = HashSet::new();
        let mut radial_decouplers: HashSet<u64> = HashSet::new();

        // BFS from root
        let mut queue: Vec<(u64, u32, bool)> = vec![(root_uid, 0, false)];
        while let Some((uid, depth, in_radial)) = queue.pop() {
            stack_depth.insert(uid, depth);
            if in_radial {
                under_radial_decoupler.insert(uid);
            }
            let Some(inst) = by_uid.get(&uid) else {
                continue;
            };
            let is_dec = catalog
                .part(&inst.part_id)
                .map(|d| d.is_decoupler())
                .unwrap_or(false);
            let is_radial_dec = is_dec && inst.attach_mode == AttachMode::Radial;
            if is_radial_dec {
                radial_decouplers.insert(uid);
            }

            let child_depth = if is_dec && !is_radial_dec {
                depth + 1
            } else {
                depth
            };
            let child_in_radial = in_radial || is_radial_dec;

            if let Some(ch) = children_map.get(&uid) {
                for &c in ch {
                    queue.push((c, child_depth, child_in_radial));
                }
            }
        }

        // Does depth 0 contain any engine or propellant tank?
        // In orbital_starter, pod + chute + heat_shield are at depth 0 alongside tank_methalox_med
        // + eng_raptor_vac + decoupler_125 (because there is no decoupler between pod and upper tank).
        // We keep pod/chute/heatshield/nosecone at stage 0, and put engines/tanks/decouplers at
        // depth + 1 so stage 0 is always reserved for recovery!
        let has_recovery = self.blueprint.parts.iter().any(|p| {
            catalog
                .part(&p.part_id)
                .map(|d| d.is_parachute() || d.has_command())
                .unwrap_or(false)
        });
        let base_propulsion_stage: u32 = if has_recovery { 1 } else { 0 };

        let mut new_stages: HashMap<u64, u32> = HashMap::new();
        let mut max_core_stage = base_propulsion_stage;

        for p in &self.blueprint.parts {
            let depth = stack_depth.get(&p.uid).copied().unwrap_or(0);
            let Some(def) = catalog.part(&p.part_id) else {
                new_stages.insert(p.uid, depth + base_propulsion_stage);
                continue;
            };

            if def.is_parachute() {
                new_stages.insert(p.uid, 0);
            } else if depth == 0
                && (def.has_command()
                    || def.modules.iter().any(|m| matches!(m, PartModule::HeatShield { .. }))
                    || (def.category == PartCategory::Aero && p.attach_mode == AttachMode::Top))
            {
                new_stages.insert(p.uid, 0);
            } else if radial_decouplers.contains(&p.uid) || under_radial_decoupler.contains(&p.uid) {
                // Handled in pass 2 once we know the core's bottom-most liftoff stage
                continue;
            } else {
                let s = depth + base_propulsion_stage;
                max_core_stage = max_core_stage.max(s);
                new_stages.insert(p.uid, s);
            }
        }

        // Pass 2: place radial strap-on boosters cleanly in the staging sequence:
        // Radial booster engines & tanks ignite at liftoff alongside the bottom core stage
        // (`liftoff_stage = max_core_stage + 1`), and radial decouplers fire at `max_core_stage`
        // to jettison spent side boosters while the core continues burning!
        if !radial_decouplers.is_empty() {
            let booster_drop_stage = max_core_stage;
            let liftoff_stage = max_core_stage + 1;

            // Shift core bottom-stage engines/tanks? Keep core engines firing at liftoff too if
            // they are at `max_core_stage`? In sim_core, engines only draw fuel from tanks in the
            // SAME stage_index, and decouplers fire at the start of their stage.
            // So:
            // - Radial booster tanks + radial booster engines -> `liftoff_stage`
            // - Radial decouplers -> `booster_drop_stage` (drops spent radial boosters when core
            //   stage activates or continues!)
            // - Core bottom stage stays at `booster_drop_stage` (sustainer) OR if there are no
            //   radial booster engines, keep radial tanks with parent stage.
            let radial_has_engines = self.blueprint.parts.iter().any(|p| {
                under_radial_decoupler.contains(&p.uid)
                    && catalog.part(&p.part_id).map(|d| d.is_engine()).unwrap_or(false)
            });

            for p in &self.blueprint.parts {
                if radial_decouplers.contains(&p.uid) {
                    new_stages.insert(p.uid, booster_drop_stage);
                } else if under_radial_decoupler.contains(&p.uid) {
                    new_stages.insert(
                        p.uid,
                        if radial_has_engines {
                            liftoff_stage
                        } else {
                            booster_drop_stage
                        },
                    );
                }
            }
        }

        self.push_undo();
        for p in &mut self.blueprint.parts {
            if let Some(&s) = new_stages.get(&p.uid) {
                p.stage_index = s;
            }
        }
        let max_s = self.blueprint.max_stage();
        self.status_message = format!("Auto-staged rocket across {} stage(s).", max_s + 1);
    }

    // -------------------------------------------------------------------------
    // Engineering Pre-Flight Checklist
    // -------------------------------------------------------------------------

    /// Run comprehensive KSP-grade engineering diagnostics on the current blueprint.
    pub fn run_engineering_checks(&self, catalog: &GameCatalog) -> Vec<EngineeringCheck> {
        let mut checks = Vec::new();
        let g_surf = catalog
            .body(&self.blueprint.target_body_id)
            .or_else(|| catalog.home_body())
            .map(|b| b.surface_gravity_m_s2())
            .unwrap_or(9.81);

        // 1. Command Pod / Probe Core check
        let command_parts: Vec<&str> = self
            .blueprint
            .parts
            .iter()
            .filter_map(|p| {
                let d = catalog.part(&p.part_id)?;
                if d.has_command() {
                    Some(d.name.as_str())
                } else {
                    None
                }
            })
            .collect();
        if command_parts.is_empty() {
            checks.push(EngineeringCheck {
                severity: CheckSeverity::Error,
                code: "NO_COMMAND",
                title: "Missing Command Pod or Probe Core".into(),
                detail: "Add a Command Pod or OCTO-9 Avionics Probe for attitude & SAS control."
                    .into(),
            });
        } else {
            checks.push(EngineeringCheck {
                severity: CheckSeverity::Ok,
                code: "COMMAND_OK",
                title: "Command & SAS Ready".into(),
                detail: format!("Controlled by {}.", command_parts[0]),
            });
        }

        // 2. Engine propellant matching check (per stage)
        let mut stage_engines: BTreeMap<u32, Vec<(&PartInstance, &PartDef)>> = BTreeMap::new();
        let mut stage_resources: BTreeMap<u32, HashMap<String, f64>> = BTreeMap::new();
        for p in &self.blueprint.parts {
            let Some(def) = catalog.part(&p.part_id) else {
                continue;
            };
            if def.is_engine() {
                stage_engines.entry(p.stage_index).or_default().push((p, def));
            }
            let sym = p.symmetry_count.max(1) as f64;
            let fill = p.fuel_fill_ratio.clamp(0.0, 1.0);
            for m in &def.modules {
                if let PartModule::Tank { capacities } = m {
                    for (res_id, &vol) in capacities {
                        if let Some(res) = catalog.resource(res_id) {
                            if res.density_kg_per_m3 > 0.0 && vol * fill > 1e-6 {
                                *stage_resources
                                    .entry(p.stage_index)
                                    .or_default()
                                    .entry(res_id.clone())
                                    .or_insert(0.0) += vol * fill * sym * res.density_kg_per_m3;
                            }
                        }
                    }
                }
            }
        }

        if stage_engines.is_empty() {
            checks.push(EngineeringCheck {
                severity: CheckSeverity::Error,
                code: "NO_ENGINES",
                title: "No Engines Installed".into(),
                detail: "Attach at least one rocket engine or SRB to generate thrust.".into(),
            });
        } else {
            let mut propellant_error = false;
            for (&stage, engines) in &stage_engines {
                let avail = stage_resources.get(&stage);
                for &(inst, def) in engines {
                    let Some((_, _, _, _, _, _, mixture)) = extract_engine_spec(def) else {
                        continue;
                    };
                    let mut missing = Vec::new();
                    for res_id in mixture.keys() {
                        let mass = avail.and_then(|m| m.get(res_id)).copied().unwrap_or(0.0);
                        if mass <= 1e-3 {
                            missing.push(res_id.as_str());
                        }
                    }
                    if !missing.is_empty() {
                        propellant_error = true;
                        checks.push(EngineeringCheck {
                            severity: CheckSeverity::Error,
                            code: "MISSING_PROPELLANT",
                            title: format!("Stage {stage}: {} Missing Fuel", def.name),
                            detail: format!(
                                "Part #{} requires [{}] in Stage {stage}, but no matching fueled tank is assigned to Stage {stage}.",
                                inst.uid,
                                missing.join(", ")
                            ),
                        });
                    }
                }
            }
            if !propellant_error {
                checks.push(EngineeringCheck {
                    severity: CheckSeverity::Ok,
                    code: "PROPELLANT_OK",
                    title: "Propellant Plumbing Verified".into(),
                    detail: "All engines have matching fueled propellant tanks in their stage."
                        .into(),
                });
            }
        }

        // 3. Staging analysis: Launchpad TWR & Total Vacuum Delta-V
        let dv = analyze_staging(&self.blueprint, catalog, g_surf);
        if let Some(first_stage) = dv.stages.first() {
            if first_stage.twr_sl < 1.0 {
                checks.push(EngineeringCheck {
                    severity: CheckSeverity::Error,
                    code: "LOW_TWR",
                    title: format!("Launchpad TWR Too Low ({:.2})", first_stage.twr_sl),
                    detail: "Stage cannot lift off (TWR < 1.0). Add boosters, swap to a stronger engine, or reduce fuel fill.".into(),
                });
            } else if first_stage.twr_sl < 1.15 {
                checks.push(EngineeringCheck {
                    severity: CheckSeverity::Warn,
                    code: "MARGINAL_TWR",
                    title: format!("Marginal Launchpad TWR ({:.2})", first_stage.twr_sl),
                    detail: "Recommended launchpad TWR is >= 1.15 to minimize gravity losses."
                        .into(),
                });
            } else {
                checks.push(EngineeringCheck {
                    severity: CheckSeverity::Ok,
                    code: "TWR_OK",
                    title: format!("Launchpad TWR Nominal ({:.2})", first_stage.twr_sl),
                    detail: format!(
                        "First active stage (S{}) lifts off at {:.0} kN SL thrust.",
                        first_stage.stage_index,
                        first_stage.thrust_sl_n / 1000.0
                    ),
                });
            }
        } else if !stage_engines.is_empty() {
            checks.push(EngineeringCheck {
                severity: CheckSeverity::Error,
                code: "NO_ACTIVE_STAGE",
                title: "No Burnable Propulsion Stage".into(),
                detail: "Check engine/tank staging and fuel fill ratios.".into(),
            });
        }

        // Vacuum Delta-V check (target >= 4500 m/s for generous orbit margin, 3500..4500 tight orbit)
        if dv.total_dv_vac_m_s >= 4500.0 {
            checks.push(EngineeringCheck {
                severity: CheckSeverity::Ok,
                code: "DV_ORBIT_READY",
                title: format!("Orbital Δv Capable ({:.0} m/s vac)", dv.total_dv_vac_m_s),
                detail: format!(
                    "Exceeds 4,500 m/s orbital budget across {} propulsion stage(s).",
                    dv.stages.len()
                ),
            });
        } else if dv.total_dv_vac_m_s >= 3500.0 {
            checks.push(EngineeringCheck {
                severity: CheckSeverity::Info,
                code: "DV_TIGHT_ORBIT",
                title: format!("Tight Orbital Δv ({:.0} m/s vac)", dv.total_dv_vac_m_s),
                detail: "Sufficient for low Terran orbit (~3,500–4,500 m/s), but below the 4,500 m/s recommended margin.".into(),
            });
        } else {
            checks.push(EngineeringCheck {
                severity: CheckSeverity::Warn,
                code: "DV_SUBORBITAL",
                title: format!("Suborbital Δv ({:.0} m/s vac)", dv.total_dv_vac_m_s),
                detail: "Below 4,500 m/s orbital target. Add an upper stage or more propellant for orbit.".into(),
            });
        }

        // 4. Aerodynamic stability: CoP below CoM (vessel +Y is nose up, so CoP.y <= CoM.y is stable!)
        if let Ok(vessel) = Vessel::from_blueprint(&self.blueprint, catalog) {
            let com_y = vessel.mass_props.com_body.y;
            let cop_y = vessel.mass_props.cop_body.y;
            let margin = com_y - cop_y;
            if margin < -0.05 {
                checks.push(EngineeringCheck {
                    severity: CheckSeverity::Warn,
                    code: "AERO_UNSTABLE",
                    title: "Aerodynamically Unstable (CoP Above CoM)".into(),
                    detail: format!(
                        "CoP ({cop_y:+.2}m) is {:.2}m above CoM ({com_y:+.2}m). Add radial fins near the base!",
                        -margin
                    ),
                });
            } else {
                checks.push(EngineeringCheck {
                    severity: CheckSeverity::Ok,
                    code: "AERO_STABLE",
                    title: "Aerodynamically Stable".into(),
                    detail: format!("CoP ({cop_y:+.2}m) sits {:.2}m aft of CoM ({com_y:+.2}m).", margin.max(0.0)),
                });
            }
        }

        // 5. Decoupler & stage ordering anomalies
        let mut children_map: HashMap<u64, Vec<u64>> = HashMap::new();
        for p in &self.blueprint.parts {
            if let Some(pid) = p.parent_uid {
                children_map.entry(pid).or_default().push(p.uid);
            }
        }
        let by_uid: HashMap<u64, &PartInstance> =
            self.blueprint.parts.iter().map(|p| (p.uid, p)).collect();

        for p in &self.blueprint.parts {
            let Some(def) = catalog.part(&p.part_id) else {
                continue;
            };
            if !def.is_decoupler() {
                continue;
            }
            let has_children = children_map
                .get(&p.uid)
                .map(|c| !c.is_empty())
                .unwrap_or(false);
            if !has_children {
                checks.push(EngineeringCheck {
                    severity: CheckSeverity::Warn,
                    code: "UNUSED_DECOUPLER",
                    title: format!("Unused Decoupler #{} ({})", p.uid, def.name),
                    detail: "Nothing is attached beneath this decoupler.".into(),
                });
                continue;
            }

            // Warn if any child engine below this decoupler has stage_index <= decoupler.stage_index
            // (meaning the decoupler would jettison the engine BEFORE or AT the same time it fires!)
            let subtree = collect_subtree_preorder(&self.blueprint, p.uid);
            for &sub_uid in subtree.iter().skip(1) {
                let Some(sub_inst) = by_uid.get(&sub_uid) else {
                    continue;
                };
                let Some(sub_def) = catalog.part(&sub_inst.part_id) else {
                    continue;
                };
                if sub_def.is_engine() && sub_inst.stage_index <= p.stage_index {
                    checks.push(EngineeringCheck {
                        severity: CheckSeverity::Warn,
                        code: "STAGE_ORDER_CONFLICT",
                        title: format!(
                            "Staging Order Conflict: Decoupler #{} vs Engine #{}",
                            p.uid, sub_uid
                        ),
                        detail: format!(
                            "Decoupler #{} (S{}) fires before or with lower engine {} (S{}). Run Auto-Stage or increase lower engine stage!",
                            p.uid, p.stage_index, sub_def.name, sub_inst.stage_index
                        ),
                    });
                }
            }
        }

        checks
    }

    // -------------------------------------------------------------------------
    // Hierarchical part tree & catalog search helpers
    // -------------------------------------------------------------------------

    /// Return `(uid, depth)` in clean DFS pre-order from the root command pod for VAB outline UI.
    pub fn part_tree_order(&self) -> Vec<(u64, usize)> {
        let mut children: HashMap<u64, Vec<u64>> = HashMap::new();
        let mut roots = Vec::new();
        for p in &self.blueprint.parts {
            if let Some(pid) = p.parent_uid {
                children.entry(pid).or_default().push(p.uid);
            } else {
                roots.push(p.uid);
            }
        }

        let mut out = Vec::with_capacity(self.blueprint.parts.len());
        let mut visited = HashSet::new();

        fn dfs(
            uid: u64,
            depth: usize,
            children: &HashMap<u64, Vec<u64>>,
            visited: &mut HashSet<u64>,
            out: &mut Vec<(u64, usize)>,
        ) {
            if !visited.insert(uid) {
                return;
            }
            out.push((uid, depth));
            if let Some(ch) = children.get(&uid) {
                for &c in ch {
                    dfs(c, depth + 1, children, visited, out);
                }
            }
        }

        for r in roots {
            dfs(r, 0, &children, &mut visited, &mut out);
        }
        // Append any disconnected parts (defensive)
        for p in &self.blueprint.parts {
            if !visited.contains(&p.uid) {
                out.push((p.uid, 0));
            }
        }
        out
    }

    /// Filter catalog parts by `selected_category` and `search_query` (case-insensitive substring
    /// match across name, id, and description; when `search_query` is non-empty, searches all
    /// categories so users can jump straight to any part!).
    pub fn filtered_catalog_parts<'a>(&self, catalog: &'a GameCatalog) -> Vec<&'a PartDef> {
        let q = self.search_query.trim().to_ascii_lowercase();
        catalog
            .parts
            .values()
            .filter(|part| {
                if q.is_empty() {
                    part.category == self.selected_category
                } else {
                    part.name.to_ascii_lowercase().contains(&q)
                        || part.id.to_ascii_lowercase().contains(&q)
                        || part.description.to_ascii_lowercase().contains(&q)
                }
            })
            .collect()
    }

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
            sanitize_symmetry(snap.symmetry_count)
        } else {
            1
        };

        // Smart default stage index matching KSP staging conventions
        let stage_index = if new_def.is_parachute() {
            0
        } else if new_def.is_decoupler() {
            parent_inst.stage_index.max(1)
        } else if parent_def.is_decoupler() {
            parent_inst.stage_index + 1
        } else {
            parent_inst.stage_index
        };

        self.push_undo();
        let uid = self.blueprint.next_uid();
        self.blueprint.parts.push(PartInstance {
            uid,
            part_id: part_id.to_string(),
            parent_uid: Some(snap.parent_uid),
            attach_mode: snap.attach_mode,
            local_offset: snap.local_offset,
            symmetry_count: sym,
            stage_index,
            fuel_fill_ratio: 1.0,
        });
        self.selected_uid = Some(uid);
        self.status_message = format!(
            "Snapped {} ({:?}, {}x) to #{}",
            new_def.name, snap.attach_mode, sym, snap.parent_uid
        );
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
            root_uid: uid,
            root_part_id: root_inst.part_id,
            parts,
            original_blueprint,
        })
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
            sanitize_symmetry(snap.symmetry_count.max(1))
        } else {
            1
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
        placed_parts[0].symmetry_count = sym;

        self.push_undo_snapshot(subtree.original_blueprint.clone());
        self.blueprint.parts.extend(placed_parts);
        self.selected_uid = Some(placed_root_uid);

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
        self.blueprint = subtree.original_blueprint;
        self.selected_uid = Some(root_uid);
        self.last_nudge_uid = None;
        self.status_message = format!("Canceled move of part #{root_uid}.");
    }

    /// Permanently discard a grabbed subtree (e.g. dragged onto the parts palette) and push
    /// `subtree.original_blueprint` onto `undo_stack` so deletion is cleanly undoable.
    pub fn discard_subtree(&mut self, subtree: DetachedSubtree) {
        let count = subtree.parts.len();
        self.push_undo_snapshot(subtree.original_blueprint);
        self.ensure_valid_selection();
        self.status_message = format!("Discarded {count} part(s).");
    }

    // -------------------------------------------------------------------------
    // Fine Offset / Move Gizmo Controls
    // -------------------------------------------------------------------------

    /// Shift any non-root part's `local_offset` along X/Y/Z within safe clamped bounds
    /// (`[-3.5..=3.5]` m from its nominal attach offset on its parent), coalescing consecutive
    /// nudges on the same part into a single undo entry so dragging a 3D Move Gizmo or tapping
    /// PAW arrows does not flood the undo stack.
    pub fn nudge_part_offset(
        &mut self,
        uid: u64,
        delta_xyz: [f64; 3],
        catalog: &GameCatalog,
    ) -> bool {
        if !delta_xyz.iter().all(|v| v.is_finite()) {
            return false;
        }
        if delta_xyz[0].abs() < 1e-9 && delta_xyz[1].abs() < 1e-9 && delta_xyz[2].abs() < 1e-9 {
            return false;
        }

        let Some(idx) = self.blueprint.parts.iter().position(|p| p.uid == uid) else {
            return false;
        };
        let Some(parent_uid) = self.blueprint.parts[idx].parent_uid else {
            return false;
        };

        let nominal = self
            .nominal_attach_offset(idx, parent_uid, catalog)
            .unwrap_or(self.blueprint.parts[idx].local_offset);
        let current = self.blueprint.parts[idx].local_offset;
        let next = [
            (current[0] + delta_xyz[0]).clamp(
                nominal[0] - MAX_OFFSET_NUDGE_M,
                nominal[0] + MAX_OFFSET_NUDGE_M,
            ),
            (current[1] + delta_xyz[1]).clamp(
                nominal[1] - MAX_OFFSET_NUDGE_M,
                nominal[1] + MAX_OFFSET_NUDGE_M,
            ),
            (current[2] + delta_xyz[2]).clamp(
                nominal[2] - MAX_OFFSET_NUDGE_M,
                nominal[2] + MAX_OFFSET_NUDGE_M,
            ),
        ];

        let changed = (next[0] - current[0]).abs() > 1e-9
            || (next[1] - current[1]).abs() > 1e-9
            || (next[2] - current[2]).abs() > 1e-9;
        if !changed {
            return false;
        }

        if self.last_nudge_uid != Some(uid) {
            self.push_undo();
            self.last_nudge_uid = Some(uid);
        } else {
            self.dirty = true;
            self.redo_stack.clear();
        }

        self.blueprint.parts[idx].local_offset = next;
        self.status_message = format!(
            "Offset part #{uid} to ({:+.2}, {:+.2}, {:+.2}) m.",
            next[0], next[1], next[2]
        );
        true
    }

    /// Re-snap a non-root part back to its exact canonical attach offset on its parent.
    pub fn reset_part_offset(&mut self, uid: u64, catalog: &GameCatalog) -> bool {
        let Some(idx) = self.blueprint.parts.iter().position(|p| p.uid == uid) else {
            return false;
        };
        let Some(parent_uid) = self.blueprint.parts[idx].parent_uid else {
            return false;
        };
        let Some(nominal) = self.nominal_attach_offset(idx, parent_uid, catalog) else {
            return false;
        };

        let current = self.blueprint.parts[idx].local_offset;
        let changed = (nominal[0] - current[0]).abs() > 1e-9
            || (nominal[1] - current[1]).abs() > 1e-9
            || (nominal[2] - current[2]).abs() > 1e-9;
        if !changed {
            return false;
        }

        self.push_undo();
        self.blueprint.parts[idx].local_offset = nominal;
        self.status_message = format!(
            "Reset part #{uid} offset to ({:+.2}, {:+.2}, {:+.2}) m.",
            nominal[0], nominal[1], nominal[2]
        );
        true
    }

    fn nominal_attach_offset(
        &self,
        part_idx: usize,
        parent_uid: u64,
        catalog: &GameCatalog,
    ) -> Option<[f64; 3]> {
        let inst = self.blueprint.parts.get(part_idx)?;
        let parent_inst = self.blueprint.parts.iter().find(|p| p.uid == parent_uid)?;
        let parent_def = catalog.part(&parent_inst.part_id)?;
        let part_def = catalog.part(&inst.part_id)?;
        Some(compute_snap_offset(parent_def, part_def, inst.attach_mode))
    }
}

// -----------------------------------------------------------------------------
// Geometry & tree helper functions
// -----------------------------------------------------------------------------

fn blank_blueprint_for_pod(pod_id: &str, catalog: &GameCatalog) -> VesselBlueprint {
    VesselBlueprint {
        name: "Untitled Rocket".into(),
        description: "Custom VAB assembly".into(),
        target_body_id: catalog
            .home_body()
            .map(|b| b.id.clone())
            .unwrap_or_else(|| "terran".into()),
        parts: vec![PartInstance {
            uid: 1,
            part_id: pod_id.into(),
            parent_uid: None,
            attach_mode: AttachMode::Root,
            local_offset: [0.0; 3],
            symmetry_count: 1,
            stage_index: 0,
            fuel_fill_ratio: 1.0,
        }],
    }
}

fn sanitize_symmetry(count: u8) -> u8 {
    // Snap to nearest supported KSP symmetry count (1, 2, 3, 4, 6, 8)
    ALLOWED_SYMMETRY
        .iter()
        .copied()
        .min_by_key(|&s| s.abs_diff(count))
        .unwrap_or(1)
}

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
            def.dimensions.radius_bottom + (def.dimensions.radius_top - def.dimensions.radius_bottom) * t
        }
        ShapeKind::Fin => def.dimensions.max_radius(),
    }
}

fn compute_snap_offset(parent_def: &PartDef, new_def: &PartDef, mode: AttachMode) -> [f64; 3] {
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

fn collect_subtree_preorder(blueprint: &VesselBlueprint, root_uid: u64) -> Vec<u64> {
    let mut children: HashMap<u64, Vec<u64>> = HashMap::new();
    for p in &blueprint.parts {
        if let Some(pid) = p.parent_uid {
            children.entry(pid).or_default().push(p.uid);
        }
    }
    let mut order = Vec::new();
    let mut visited = HashSet::new();
    let mut stack = vec![root_uid];
    while let Some(u) = stack.pop() {
        if visited.insert(u) {
            order.push(u);
            if let Some(ch) = children.get(&u) {
                for &c in ch.iter().rev() {
                    stack.push(c);
                }
            }
        }
    }
    order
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

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn test_catalog() -> std::sync::Arc<GameCatalog> {
        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .parent()
            .unwrap()
            .join("data");
        GameCatalog::load_from_dir(dir).expect("workspace data catalog should load cleanly")
    }

    #[test]
    fn undo_redo_tracks_mutations_and_caps_history() {
        let catalog = test_catalog();
        let mut hangar = HangarState::new(&catalog);
        assert!(!hangar.can_undo());
        assert!(!hangar.can_redo());

        let init_parts = hangar.blueprint.parts.len();
        hangar.selected_uid = Some(1);
        hangar.attach_mode = AttachMode::Radial;
        hangar.symmetry_count = 4;
        hangar.attach_part("fin_delta", &catalog);

        assert_eq!(hangar.blueprint.parts.len(), init_parts + 1);
        assert!(hangar.can_undo());
        assert!(!hangar.can_redo());

        hangar.undo();
        assert_eq!(hangar.blueprint.parts.len(), init_parts);
        assert!(!hangar.can_undo());
        assert!(hangar.can_redo());

        hangar.redo();
        assert_eq!(hangar.blueprint.parts.len(), init_parts + 1);
        assert!(hangar.can_undo());
        assert!(!hangar.can_redo());

        // Verify history cap at MAX_UNDO_HISTORY
        for i in 0..(MAX_UNDO_HISTORY + 10) {
            hangar.set_selected_fuel_ratio(((i % 10) as f64) * 0.1);
        }
        assert!(hangar.undo_stack.len() <= MAX_UNDO_HISTORY);
    }

    #[test]
    fn duplicate_and_new_blank_produce_valid_vessels() {
        let catalog = test_catalog();
        let mut hangar = HangarState::new(&catalog);
        hangar.new_blank(&catalog);
        assert_eq!(hangar.blueprint.parts.len(), 1);
        catalog.validate_vessel(&hangar.blueprint).unwrap();

        hangar.attach_mode = AttachMode::Bottom;
        hangar.attach_part("tank_methalox_med", &catalog);
        let tank_uid = hangar.selected_uid.unwrap();
        hangar.duplicate_selected(&catalog);
        assert_eq!(hangar.blueprint.parts.len(), 3);
        assert_ne!(hangar.selected_uid, Some(tank_uid));
        catalog.validate_vessel(&hangar.blueprint).unwrap();
    }

    #[test]
    fn swap_part_type_preserves_subtree_and_resnaps_children() {
        let catalog = test_catalog();
        let mut hangar = HangarState::new(&catalog);
        hangar.load_preset("orbital_starter", &catalog);

        // Select upper-stage tank (#4: tank_methalox_med, h=3.40) and swap to tank_methalox_small (h=1.85)
        let orig_count = hangar.blueprint.parts.len();
        hangar.selected_uid = Some(4);
        hangar.swap_part_type("tank_methalox_small", &catalog);

        assert_eq!(hangar.blueprint.parts.len(), orig_count);
        catalog.validate_vessel(&hangar.blueprint).unwrap();

        let swapped_tank = hangar.blueprint.parts.iter().find(|p| p.uid == 4).unwrap();
        assert_eq!(swapped_tank.part_id, "tank_methalox_small");

        // Child engine #5 (eng_raptor_vac, h=1.20) should be snapped flush at -(1.85/2 + 1.20/2) = -1.525
        let child_eng = hangar.blueprint.parts.iter().find(|p| p.uid == 5).unwrap();
        assert!(
            (child_eng.local_offset[1] - (-1.525)).abs() < 1e-4,
            "Expected child engine flush at -1.525, got {}",
            child_eng.local_offset[1]
        );
    }

    #[test]
    fn auto_stage_orders_multistage_and_radial_boosters() {
        let catalog = test_catalog();
        let mut hangar = HangarState::new(&catalog);
        hangar.load_preset("orbital_starter", &catalog);

        // Scramble all stages to 0, then auto-stage
        for p in &mut hangar.blueprint.parts {
            p.stage_index = 0;
        }
        hangar.auto_stage(&catalog);

        let stage_of = |uid: u64| {
            hangar
                .blueprint
                .parts
                .iter()
                .find(|p| p.uid == uid)
                .unwrap()
                .stage_index
        };

        assert_eq!(stage_of(1), 0, "pod should be stage 0");
        assert_eq!(stage_of(2), 0, "parachute should be stage 0");
        assert_eq!(stage_of(4), 1, "upper tank should be stage 1");
        assert_eq!(stage_of(5), 1, "upper engine should be stage 1");
        assert_eq!(stage_of(6), 1, "interstage decoupler should fire in stage 1");
        assert_eq!(stage_of(7), 2, "lower booster tank should be stage 2");
        assert_eq!(stage_of(8), 2, "lower booster engine should be stage 2");

        // Now attach radial decoupler + radial SRB onto lower tank #7 and auto-stage again
        hangar.selected_uid = Some(7);
        hangar.attach_mode = AttachMode::Radial;
        hangar.symmetry_count = 2;
        hangar.attach_part("decoupler_radial", &catalog);
        let rdec_uid = hangar.blueprint.parts.last().unwrap().uid;
        hangar.selected_uid = Some(rdec_uid);
        hangar.attach_mode = AttachMode::Radial;
        hangar.attach_part("srb_hammer_radial", &catalog);
        let srb_uid = hangar.blueprint.parts.last().unwrap().uid;

        hangar.auto_stage(&catalog);
        let srb_stage = hangar.blueprint.parts.iter().find(|p| p.uid == srb_uid).unwrap().stage_index;
        let rdec_stage = hangar.blueprint.parts.iter().find(|p| p.uid == rdec_uid).unwrap().stage_index;
        assert!(
            srb_stage > rdec_stage,
            "Radial SRB (S{srb_stage}) must ignite before its radial decoupler (S{rdec_stage})"
        );
    }

    #[test]
    fn tweakables_modify_fuel_symmetry_offset_and_stage() {
        let catalog = test_catalog();
        let mut hangar = HangarState::new(&catalog);
        hangar.load_preset("orbital_starter", &catalog);

        // Fuel fill tweak on tank #7
        hangar.selected_uid = Some(7);
        hangar.set_selected_fuel_ratio(0.65);
        assert!(
            (hangar.blueprint.parts.iter().find(|p| p.uid == 7).unwrap().fuel_fill_ratio - 0.65)
                .abs()
                < 1e-6
        );

        // Symmetry & vertical slide tweak on radial fin #9
        hangar.selected_uid = Some(9);
        let orig_y = hangar.blueprint.parts.iter().find(|p| p.uid == 9).unwrap().local_offset[1];
        hangar.set_selected_symmetry(6);
        assert_eq!(hangar.blueprint.parts.iter().find(|p| p.uid == 9).unwrap().symmetry_count, 6);
        hangar.set_selected_vertical_offset(0.5);
        let new_y = hangar.blueprint.parts.iter().find(|p| p.uid == 9).unwrap().local_offset[1];
        assert!((new_y - (orig_y + 0.5)).abs() < 1e-6);

        // Direct stage set
        hangar.set_selected_stage(3);
        assert_eq!(hangar.blueprint.parts.iter().find(|p| p.uid == 9).unwrap().stage_index, 3);
    }

    #[test]
    fn engineering_checks_detect_good_and_bad_designs() {
        let catalog = test_catalog();
        let mut hangar = HangarState::new(&catalog);
        hangar.load_preset("starship_heavy_2stage", &catalog);
        let checks = hangar.run_engineering_checks(&catalog);
        assert!(
            !checks.iter().any(|c| c.severity == CheckSeverity::Error),
            "starship_heavy_2stage should pass with zero errors: {checks:#?}"
        );
        assert!(
            checks.iter().any(|c| c.code == "DV_ORBIT_READY"),
            "starship_heavy_2stage should exceed 4500 m/s vac dV: {checks:#?}"
        );

        // Build broken vessel: pod + methalox engine with RP-1 tank -> MISSING_PROPELLANT error
        hangar.new_blank(&catalog);
        hangar.attach_mode = AttachMode::Bottom;
        hangar.attach_part("tank_rp1_large", &catalog);
        hangar.attach_part("eng_raptor_vac", &catalog);
        let bad_checks = hangar.run_engineering_checks(&catalog);
        assert!(
            bad_checks.iter().any(|c| c.code == "MISSING_PROPELLANT"),
            "Expected MISSING_PROPELLANT check, got: {bad_checks:#?}"
        );
    }

    #[test]
    fn ray_picking_hits_expected_parts_and_misses_empty_space() {
        let catalog = test_catalog();
        let mut hangar = HangarState::new(&catalog);
        hangar.load_preset("orbital_starter", &catalog);

        // Pod #1 sits at origin (0, 0, 0): horizontal ray along -X from (10, 0, 0) must hit #1
        let hit_pod = hangar.pick_part_from_ray(&catalog, Vec3::new(10.0, 0.0, 0.0), Vec3::NEG_X);
        assert_eq!(hit_pod, Some(1), "Ray through origin should pick root pod #1");

        // Lower RP-1 tank #7 center is around y ~ -9.0m; cast directly through its computed center
        let positions = compute_vessel_local_positions(&hangar.blueprint);
        let tank7_pos = positions[&7].as_vec3();
        let hit_tank = hangar.pick_part_from_ray(
            &catalog,
            Vec3::new(10.0, tank7_pos.y + 1.0, 0.0),
            Vec3::NEG_X,
        );
        assert_eq!(hit_tank, Some(7), "Ray through lower tank should pick #7");

        // Radial fin #9 (4x symmetry) sits on tank #7 at offset [0.90, -2.35, 0.0]
        // At k=1 (90 deg), fin extends along +Z, so a ray along -X at z = +1.35 hits the fin!
        let fin9_y = positions[&9].y as f32;
        let hit_fin = hangar.pick_part_from_ray(
            &catalog,
            Vec3::new(10.0, fin9_y - 0.2, 1.35),
            Vec3::NEG_X,
        );
        assert_eq!(hit_fin, Some(9), "Ray through 90-deg symmetric fin should pick #9");

        // Ray way off in empty space should miss
        let miss = hangar.pick_part_from_ray(&catalog, Vec3::new(10.0, 50.0, 0.0), Vec3::NEG_X);
        assert_eq!(miss, None);

        // Tree order should visit every part exactly once with root at depth 0
        let tree = hangar.part_tree_order();
        assert_eq!(tree.len(), hangar.blueprint.parts.len());
        assert_eq!(tree[0], (1, 0));
    }

    #[test]
    fn all_new_vessel_presets_have_sound_engineering_and_filter_search_works() {
        let catalog = test_catalog();
        let body = catalog.home_body().unwrap();
        let g = body.surface_gravity_m_s2();

        // Verify starship_heavy_2stage, sounding_hop, and moon_lander_demo exist and pass checks
        for (key, min_dv, min_twr) in [
            ("orbital_starter", 3600.0, 1.35),
            ("heavy_ssto_demo", 5000.0, 1.30),
            ("starship_heavy_2stage", 4800.0, 1.50),
            ("sounding_hop", 1500.0, 2.00),
            ("moon_lander_demo", 4500.0, 1.50),
        ] {
            let bp = catalog
                .vessels
                .get(key)
                .unwrap_or_else(|| panic!("missing vessel preset '{key}'"));
            let dv = analyze_staging(bp, &catalog, g);
            let first_twr = dv.stages.first().map(|s| s.twr_sl).unwrap_or(0.0);
            assert!(
                dv.total_dv_vac_m_s >= min_dv,
                "Preset '{key}' vac dV {:.1} < expected {min_dv}",
                dv.total_dv_vac_m_s
            );
            assert!(
                first_twr >= min_twr,
                "Preset '{key}' SL TWR {:.2} < expected {min_twr}",
                first_twr
            );

            let mut hangar = HangarState::new(&catalog);
            hangar.load_preset(key, &catalog);
            let checks = hangar.run_engineering_checks(&catalog);
            assert!(
                !checks.iter().any(|c| c.severity == CheckSeverity::Error),
                "Preset '{key}' should have zero engineering errors: {checks:#?}"
            );
            assert!(
                !checks.iter().any(|c| c.code == "AERO_UNSTABLE"),
                "Preset '{key}' should be aerodynamically stable (CoP <= CoM): {checks:#?}"
            );
        }

        // Verify search_query filtering across categories
        let mut hangar = HangarState::new(&catalog);
        hangar.search_query = "raptor".into();
        let matches = hangar.filtered_catalog_parts(&catalog);
        assert!(
            matches.len() >= 2,
            "Expected >= 2 Raptor-family parts, got {}",
            matches.len()
        );
    }

    #[test]
    fn open_stack_nodes_lists_only_unoccupied_endpoints() {
        let catalog = test_catalog();
        let mut hangar = HangarState::new(&catalog);
        hangar.new_blank(&catalog);

        // Blank pod_mk1 has both Top (+0.575) and Bottom (-0.575) nodes open
        let nodes = hangar.open_stack_nodes(&catalog);
        assert_eq!(nodes.len(), 2, "Single pod should expose 2 open stack nodes");
        assert!(nodes.iter().any(|&(u, m, p)| u == 1 && m == AttachMode::Top && (p.y - 0.575).abs() < 1e-3));
        assert!(nodes.iter().any(|&(u, m, p)| u == 1 && m == AttachMode::Bottom && (p.y + 0.575).abs() < 1e-3));

        // Attach a tank below the pod -> pod's Bottom node is now occupied, tank's Top is occupied,
        // so open nodes are pod's Top and tank's Bottom!
        hangar.attach_mode = AttachMode::Bottom;
        hangar.attach_part("tank_methalox_med", &catalog);
        let tank_uid = hangar.selected_uid.unwrap();
        let nodes_after = hangar.open_stack_nodes(&catalog);
        assert_eq!(nodes_after.len(), 2, "Pod + Tank stack should still have 2 open ends");
        assert!(nodes_after.iter().any(|&(u, m, _)| u == 1 && m == AttachMode::Top));
        assert!(nodes_after.iter().any(|&(u, m, _)| u == tank_uid && m == AttachMode::Bottom));
        assert!(!nodes_after.iter().any(|&(u, m, _)| u == 1 && m == AttachMode::Bottom));
        assert!(!nodes_after.iter().any(|&(u, m, _)| u == tank_uid && m == AttachMode::Top));
    }

    #[test]
    fn magnetic_stack_node_snap_and_attach_at_snap_work_end_to_end() {
        let catalog = test_catalog();
        let mut hangar = HangarState::new(&catalog);
        hangar.new_blank(&catalog);

        // Ray passes 0.40 m off-axis near pod #1's bottom node (0, -0.575, 0) -> within 0.95 m capture radius!
        let snap = hangar
            .compute_snap_target_from_ray(
                &catalog,
                "tank_methalox_med",
                4,
                true,
                Vec3::new(10.0, -0.75, 0.40),
                Vec3::NEG_X,
            )
            .expect("Expected magnetic snap to pod #1 bottom node");

        assert!(snap.is_stack_node);
        assert_eq!(snap.parent_uid, 1);
        assert_eq!(snap.attach_mode, AttachMode::Bottom);
        assert_eq!(snap.symmetry_count, 1, "Stack nodes always snap with 1x symmetry");
        // Expected offset: pod bottom (-0.575) - tank top (1.70) = -2.275
        assert!(
            (snap.local_offset[1] - (-2.275)).abs() < 1e-4,
            "Expected exact stack offset -2.275, got {}",
            snap.local_offset[1]
        );

        let before_count = hangar.blueprint.parts.len();
        hangar.attach_at_snap("tank_methalox_med", &snap, &catalog);
        assert_eq!(hangar.blueprint.parts.len(), before_count + 1);
        assert!(hangar.can_undo());
        catalog.validate_vessel(&hangar.blueprint).unwrap();
    }

    #[test]
    fn radial_wall_snap_quantizes_height_and_preserves_symmetry() {
        let catalog = test_catalog();
        let mut hangar = HangarState::new(&catalog);
        hangar.new_blank(&catalog);
        hangar.attach_mode = AttachMode::Bottom;
        hangar.attach_part("tank_rp1_large", &catalog);
        let tank_uid = hangar.selected_uid.unwrap();
        let positions = compute_vessel_local_positions(&hangar.blueprint);
        let tank_y = positions[&tank_uid].y as f32;

        // Cast a ray at tank #2's mid-lower wall with a radial-only fin (cannot stack-snap)
        // Target local_y ~ -1.13 -> angle_snap=true quantizes to -1.25 (nearest 0.25m step)!
        let snap_fin = hangar
            .compute_snap_target_from_ray(
                &catalog,
                "fin_delta",
                4,
                true,
                Vec3::new(10.0, tank_y - 1.13, 0.0),
                Vec3::NEG_X,
            )
            .expect("Expected radial wall snap for fin_delta on tank wall");

        assert!(!snap_fin.is_stack_node);
        assert_eq!(snap_fin.parent_uid, tank_uid);
        assert_eq!(snap_fin.attach_mode, AttachMode::Radial);
        assert_eq!(snap_fin.symmetry_count, 4);
        assert!(
            (snap_fin.local_offset[0] - 0.90).abs() < 1e-3,
            "Fin root should sit flush on tank radius 0.90m, got {}",
            snap_fin.local_offset[0]
        );
        assert!(
            (snap_fin.local_offset[1] - (-1.25)).abs() < 1e-4,
            "Angle-snap should quantize -1.13 to -1.25, got {}",
            snap_fin.local_offset[1]
        );

        // With angle_snap=false, Y offset should track the exact ray hit (~ -1.13)
        let snap_free = hangar
            .compute_snap_target_from_ray(
                &catalog,
                "fin_delta",
                4,
                false,
                Vec3::new(10.0, tank_y - 1.13, 0.0),
                Vec3::NEG_X,
            )
            .expect("Expected free radial wall snap");
        assert!(
            (snap_free.local_offset[1] - (-1.13)).abs() < 0.02,
            "Free snap should preserve exact Y ~ -1.13, got {}",
            snap_free.local_offset[1]
        );

        // Commit radial fin via attach_at_snap and validate blueprint
        hangar.attach_at_snap("fin_delta", &snap_fin, &catalog);
        let placed = hangar.blueprint.parts.last().unwrap();
        assert_eq!(placed.symmetry_count, 4);
        assert_eq!(placed.attach_mode, AttachMode::Radial);
        catalog.validate_vessel(&hangar.blueprint).unwrap();
    }

    #[test]
    fn grab_and_reparent_subtree_preserves_children_and_undo() {
        let catalog = test_catalog();
        let mut hangar = HangarState::new(&catalog);
        hangar.load_preset("orbital_starter", &catalog);

        // Root pod cannot be detached
        assert!(hangar.grab_subtree(1, &catalog).is_none());

        let pre_grab_parts = hangar.blueprint.parts.clone();
        let pre_grab_undo_len = hangar.undo_stack.len();

        // Grab lower booster stage rooted at tank #7 (carries lower engine #8 and radial fins #9)
        let subtree = hangar
            .grab_subtree(7, &catalog)
            .expect("Expected to detach lower booster subtree rooted at #7");
        assert_eq!(subtree.root_uid, 7);
        assert_eq!(subtree.root_part_id, "tank_rp1_large");
        assert_eq!(subtree.parts.len(), 3, "Subtree should include tank #7, engine #8, fins #9");
        assert_eq!(subtree.parts[0].uid, 7);
        assert_eq!(subtree.parts[0].parent_uid, None);
        assert!(subtree.parts.iter().any(|p| p.uid == 8 && p.parent_uid == Some(7)));
        assert!(subtree.parts.iter().any(|p| p.uid == 9 && p.parent_uid == Some(7)));
        assert_eq!(
            hangar.undo_stack.len(),
            pre_grab_undo_len,
            "Grabbing alone must not push undo until committed"
        );

        // Vacated bottom node on interstage decoupler #6 should immediately light up as open!
        let open_nodes = hangar.open_stack_nodes(&catalog);
        assert!(
            open_nodes
                .iter()
                .any(|&(u, mode, _)| u == 6 && mode == AttachMode::Bottom),
            "Decoupler #6 bottom node must become snap-eligible after grabbing #7"
        );

        // Insert an extra decoupler onto #6's vacated bottom node, then re-attach the detached
        // lower stage subtree below the new decoupler via magnetic ray snapping!
        hangar.selected_uid = Some(6);
        hangar.attach_mode = AttachMode::Bottom;
        hangar.attach_part("decoupler_125", &catalog);
        let new_dec_uid = hangar.selected_uid.unwrap();

        let new_dec_bottom = hangar
            .open_stack_nodes(&catalog)
            .into_iter()
            .find(|&(u, m, _)| u == new_dec_uid && m == AttachMode::Bottom)
            .map(|(_, _, pos)| pos)
            .expect("New decoupler should expose an open Bottom stack node");

        let snap = hangar
            .compute_snap_target_from_ray(
                &catalog,
                &subtree.root_part_id,
                4,
                true,
                Vec3::new(10.0, new_dec_bottom.y, 0.15),
                Vec3::NEG_X,
            )
            .expect("Subtree root should snap magnetically onto new decoupler bottom node");
        assert!(snap.is_stack_node);
        assert_eq!(snap.parent_uid, new_dec_uid);
        assert_eq!(snap.attach_mode, AttachMode::Bottom);

        assert!(hangar.place_subtree_at_snap(&subtree, &snap, &catalog));
        assert!(hangar.dirty);
        let placed_root_uid = hangar.selected_uid.expect("Placed subtree root should be selected");

        // Verify all children stayed intact under the placed root and full vessel compiles cleanly
        let reattached_tank = hangar
            .blueprint
            .parts
            .iter()
            .find(|p| p.uid == placed_root_uid)
            .unwrap();
        assert_eq!(reattached_tank.part_id, "tank_rp1_large");
        assert_eq!(reattached_tank.parent_uid, Some(new_dec_uid));
        assert_eq!(reattached_tank.attach_mode, AttachMode::Bottom);
        assert_eq!(reattached_tank.symmetry_count, 1);
        let attached_children: Vec<&PartInstance> = hangar
            .blueprint
            .parts
            .iter()
            .filter(|p| p.parent_uid == Some(placed_root_uid))
            .collect();
        assert_eq!(attached_children.len(), 2, "Tank should retain engine and radial fins");
        assert!(attached_children.iter().any(|p| p.part_id == "eng_kestrel_sl"));
        assert!(attached_children.iter().any(|p| p.part_id == "fin_delta"));
        catalog.validate_vessel(&hangar.blueprint).unwrap();
        Vessel::from_blueprint(&hangar.blueprint, &catalog)
            .expect("Reparented vessel must instantiate cleanly");

        // Single Ctrl+Z restores the exact pre-grab rocket!
        hangar.undo();
        assert_eq!(hangar.blueprint.parts.len(), pre_grab_parts.len());
        for (actual, expected) in hangar.blueprint.parts.iter().zip(pre_grab_parts.iter()) {
            assert_eq!(actual.uid, expected.uid);
            assert_eq!(actual.part_id, expected.part_id);
            assert_eq!(actual.parent_uid, expected.parent_uid);
            assert_eq!(actual.attach_mode, expected.attach_mode);
            assert_eq!(actual.local_offset, expected.local_offset);
        }

        // Also verify direct reparenting without intermediate part insertion preserves exact UIDs!
        let subtree2 = hangar
            .grab_subtree(7, &catalog)
            .expect("Expected to detach #7 again");
        let dec6_bottom = hangar
            .open_stack_nodes(&catalog)
            .into_iter()
            .find(|&(u, m, _)| u == 6 && m == AttachMode::Bottom)
            .map(|(_, _, pos)| pos)
            .expect("Decoupler #6 bottom node should be open");
        let snap2 = hangar
            .compute_snap_target_from_ray(
                &catalog,
                &subtree2.root_part_id,
                1,
                true,
                Vec3::new(10.0, dec6_bottom.y, 0.0),
                Vec3::NEG_X,
            )
            .expect("Subtree should snap directly back onto #6");
        assert!(hangar.place_subtree_at_snap(&subtree2, &snap2, &catalog));
        assert_eq!(hangar.selected_uid, Some(7));
        assert!(hangar.blueprint.parts.iter().any(|p| p.uid == 8 && p.parent_uid == Some(7)));
        assert!(hangar.blueprint.parts.iter().any(|p| p.uid == 9 && p.parent_uid == Some(7)));
        catalog.validate_vessel(&hangar.blueprint).unwrap();
    }

    #[test]
    fn cancel_and_discard_subtree_behave_like_ksp1() {
        let catalog = test_catalog();
        let mut hangar = HangarState::new(&catalog);
        hangar.load_preset("orbital_starter", &catalog);

        let orig_count = hangar.blueprint.parts.len();
        let undo_before = hangar.undo_stack.len();

        // Grab lower stage #7 and cancel -> restores exact blueprint without polluting undo stack
        let grabbed = hangar
            .grab_subtree(7, &catalog)
            .expect("Expected to detach lower stage #7");
        assert_eq!(hangar.blueprint.parts.len(), orig_count - 3);
        hangar.cancel_subtree_grab(grabbed);
        assert_eq!(hangar.blueprint.parts.len(), orig_count);
        assert_eq!(hangar.selected_uid, Some(7));
        assert_eq!(
            hangar.undo_stack.len(),
            undo_before,
            "Canceling a subtree grab must not pollute the undo stack"
        );

        // Grab again and discard onto parts palette -> removes subtree & pushes one undo step
        let grabbed_again = hangar
            .grab_subtree(7, &catalog)
            .expect("Expected to detach lower stage #7 again");
        hangar.discard_subtree(grabbed_again);
        assert_eq!(hangar.blueprint.parts.len(), orig_count - 3);
        assert_eq!(hangar.undo_stack.len(), undo_before + 1);
        assert!(!hangar.blueprint.parts.iter().any(|p| p.uid == 7 || p.uid == 8 || p.uid == 9));

        // Undo restores the discarded subtree cleanly
        hangar.undo();
        assert_eq!(hangar.blueprint.parts.len(), orig_count);
        assert!(hangar.blueprint.parts.iter().any(|p| p.uid == 7));
        assert!(hangar.blueprint.parts.iter().any(|p| p.uid == 8));
        assert!(hangar.blueprint.parts.iter().any(|p| p.uid == 9));
        catalog.validate_vessel(&hangar.blueprint).unwrap();
    }

    #[test]
    fn nudge_and_reset_part_offset_clamp_and_update_com() {
        let catalog = test_catalog();
        let mut hangar = HangarState::new(&catalog);
        hangar.load_preset("orbital_starter", &catalog);

        // Root pod cannot be nudged or reset
        assert!(!hangar.nudge_part_offset(1, [0.5, 0.0, 0.0], &catalog));
        assert!(!hangar.reset_part_offset(1, &catalog));

        // Non-finite or zero deltas are rejected
        assert!(!hangar.nudge_part_offset(7, [f64::NAN, 0.0, 0.0], &catalog));
        assert!(!hangar.nudge_part_offset(7, [0.0, 0.0, 0.0], &catalog));

        let vessel_before = Vessel::from_blueprint(&hangar.blueprint, &catalog).unwrap();
        let com_before = vessel_before.mass_props.com_body;
        let orig_offset = hangar
            .blueprint
            .parts
            .iter()
            .find(|p| p.uid == 7)
            .unwrap()
            .local_offset;
        let undo_before = hangar.undo_stack.len();

        // Consecutive nudges on the same part coalesce into a single undo entry and shift CoM
        assert!(hangar.nudge_part_offset(7, [0.25, -0.5, 0.0], &catalog));
        assert!(hangar.nudge_part_offset(7, [0.25, -0.5, 0.0], &catalog));
        assert_eq!(
            hangar.undo_stack.len(),
            undo_before + 1,
            "Consecutive nudges on the same part should coalesce into one undo step"
        );
        let shifted = hangar
            .blueprint
            .parts
            .iter()
            .find(|p| p.uid == 7)
            .unwrap()
            .local_offset;
        assert!((shifted[0] - (orig_offset[0] + 0.5)).abs() < 1e-6);
        assert!((shifted[1] - (orig_offset[1] - 1.0)).abs() < 1e-6);

        let vessel_after = Vessel::from_blueprint(&hangar.blueprint, &catalog).unwrap();
        assert!(
            (vessel_after.mass_props.com_body - com_before).length() > 0.05,
            "Nudging heavy lower tank should visibly shift vessel CoM"
        );

        // Extreme nudge clamps cleanly within [-3.5..3.5] m of nominal attach offset
        assert!(hangar.nudge_part_offset(7, [50.0, -50.0, 50.0], &catalog));
        let clamped = hangar
            .blueprint
            .parts
            .iter()
            .find(|p| p.uid == 7)
            .unwrap()
            .local_offset;
        assert!(clamped.iter().all(|v| v.is_finite()));
        assert!((clamped[0] - (orig_offset[0] + MAX_OFFSET_NUDGE_M)).abs() < 1e-6);
        assert!((clamped[1] - (orig_offset[1] - MAX_OFFSET_NUDGE_M)).abs() < 1e-6);
        assert!((clamped[2] - (orig_offset[2] + MAX_OFFSET_NUDGE_M)).abs() < 1e-6);

        // Reset restores exact canonical stack alignment
        assert!(hangar.reset_part_offset(7, &catalog));
        let reset = hangar
            .blueprint
            .parts
            .iter()
            .find(|p| p.uid == 7)
            .unwrap()
            .local_offset;
        assert!(
            (reset[0] - orig_offset[0]).abs() < 1e-4
                && (reset[1] - orig_offset[1]).abs() < 1e-4
                && (reset[2] - orig_offset[2]).abs() < 1e-4,
            "Expected reset offset {:?}, got {:?}",
            orig_offset,
            reset
        );
        // Second reset when already canonical is a no-op returning false
        assert!(!hangar.reset_part_offset(7, &catalog));
    }
}
