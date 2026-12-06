#![allow(dead_code)]

mod checks;
mod mutations;
mod raycast;
#[cfg(test)]
mod sandbox_tests;
mod snapping;
#[cfg(test)]
mod tests;
mod tweakables;

#[allow(unused_imports)]
pub use checks::{CheckSeverity, EngineeringCheck};
#[allow(unused_imports)]
pub use snapping::{compute_subtree_part_poses, project_ray_to_vab_plane};

use glam::Vec3;
use sim_core::{analyze_staging, Vessel, VesselDeltaVSummary};
use sim_data::{AttachMode, GameCatalog, PartCategory, PartInstance, VesselBlueprint};
use std::collections::{HashMap, HashSet};
use std::hash::{Hash, Hasher};
use std::path::PathBuf;

pub(super) const MAX_UNDO_HISTORY: usize = 40;
pub(super) const ALLOWED_SYMMETRY: [u8; 6] = [1, 2, 3, 4, 6, 8];
pub(super) const STACK_SNAP_CAPTURE_RADIUS_M: f32 = 1.35;
pub(super) const MAX_OFFSET_NUDGE_M: f64 = 3.5;
pub(super) const ROOT_Y_MIN_M: f64 = -4.0;
pub(super) const ROOT_Y_MAX_M: f64 = 24.0;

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

/// Detached part or subassembly parked hovering in mid-air inside the VAB (KSP 1 sandbox ghost).
#[derive(Debug, Clone)]
pub struct ParkedSubtree {
    pub id: u64,
    pub subtree: DetachedSubtree,
    /// World-space 3D position in the VAB where the ghost root hovers.
    pub world_pos: Vec3,
}

struct HangarAnalysisCache {
    fingerprint: u64,
    catalog_rev: u64,
    g_surf_bits: u64,
    dv: VesselDeltaVSummary,
    checks: Vec<EngineeringCheck>,
    vessel: Option<Vessel>,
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
    pub revision: u64,
    /// Semi-transparent detached subtrees hovering in mid-air inside the VAB sandbox.
    pub parked_subtrees: Vec<ParkedSubtree>,
    pub(super) next_parked_id: u64,
    pub(super) undo_stack: Vec<VesselBlueprint>,
    pub(super) redo_stack: Vec<VesselBlueprint>,
    pub(super) last_nudge_uid: Option<u64>,
    analysis_cache: Option<HangarAnalysisCache>,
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
            revision: 1,
            parked_subtrees: Vec::new(),
            next_parked_id: 1,
            undo_stack: Vec::new(),
            redo_stack: Vec::new(),
            last_nudge_uid: None,
            analysis_cache: None,
        }
    }

    /// Cheap structural fingerprint of `self.blueprint` so caches auto-invalidate even if a caller
    /// mutates `hangar.blueprint` directly without going through a setter.
    pub fn blueprint_fingerprint(&self) -> u64 {
        let mut h = std::collections::hash_map::DefaultHasher::new();
        self.revision.hash(&mut h);
        self.blueprint.target_body_id.hash(&mut h);
        self.blueprint.parts.len().hash(&mut h);
        for p in &self.blueprint.parts {
            p.uid.hash(&mut h);
            p.part_id.hash(&mut h);
            p.parent_uid.hash(&mut h);
            (p.attach_mode as u8).hash(&mut h);
            p.symmetry_count.hash(&mut h);
            p.stage_index.hash(&mut h);
            p.fuel_fill_ratio.to_bits().hash(&mut h);
            p.local_offset[0].to_bits().hash(&mut h);
            p.local_offset[1].to_bits().hash(&mut h);
            p.local_offset[2].to_bits().hash(&mut h);
        }
        h.finish()
    }

    /// Refresh the cached analysis if the blueprint or catalog changed, then read via immutable `&self`.
    pub fn ensure_analysis_cache(&mut self, catalog: &GameCatalog, g_surf: f64) {
        let fp = self.blueprint_fingerprint();
        let rev = catalog.revision;
        let g_bits = g_surf.to_bits();
        let valid = self.analysis_cache.as_ref().is_some_and(|c| {
            c.fingerprint == fp && c.catalog_rev == rev && c.g_surf_bits == g_bits
        });
        if !valid {
            let dv = analyze_staging(&self.blueprint, catalog, g_surf);
            let checks = self.run_engineering_checks(catalog);
            let vessel = Vessel::from_blueprint(&self.blueprint, catalog).ok();
            self.analysis_cache = Some(HangarAnalysisCache {
                fingerprint: fp,
                catalog_rev: rev,
                g_surf_bits: g_bits,
                dv,
                checks,
                vessel,
            });
        }
    }

    /// Borrow already-populated cache immutably alongside `&self.blueprint` (call `ensure_analysis_cache` first).
    pub fn cached_analysis_ref(
        &self,
    ) -> Option<(&VesselDeltaVSummary, &[EngineeringCheck], Option<&Vessel>)> {
        self.analysis_cache
            .as_ref()
            .map(|c| (&c.dv, c.checks.as_slice(), c.vessel.as_ref()))
    }

    /// Cached `(VesselDeltaVSummary, &[EngineeringCheck], Option<&Vessel>)` for 60 FPS VAB overlays & scene building.
    pub fn cached_analysis(
        &mut self,
        catalog: &GameCatalog,
        g_surf: f64,
    ) -> (&VesselDeltaVSummary, &[EngineeringCheck], Option<&Vessel>) {
        self.ensure_analysis_cache(catalog, g_surf);
        let c = self.analysis_cache.as_ref().expect("cache populated");
        (&c.dv, &c.checks, c.vessel.as_ref())
    }

    /// Cached built `Vessel` for VAB 3D scene generation (avoids rebuilding `Vessel::from_blueprint` 60x/sec).
    pub fn cached_vessel(&mut self, catalog: &GameCatalog) -> Option<&Vessel> {
        let g_surf = catalog
            .body(&self.blueprint.target_body_id)
            .or_else(|| catalog.home_body())
            .map(|b| b.surface_gravity_m_s2())
            .unwrap_or(9.81);
        self.ensure_analysis_cache(catalog, g_surf);
        self.analysis_cache.as_ref().and_then(|c| c.vessel.as_ref())
    }

    // -------------------------------------------------------------------------
    // Undo / Redo history
    // -------------------------------------------------------------------------

    pub(super) fn push_undo(&mut self) {
        self.push_undo_snapshot(self.blueprint.clone());
    }

    pub(super) fn push_undo_snapshot(&mut self, snapshot: VesselBlueprint) {
        self.undo_stack.push(snapshot);
        if self.undo_stack.len() > MAX_UNDO_HISTORY {
            let overflow = self.undo_stack.len() - MAX_UNDO_HISTORY;
            self.undo_stack.drain(0..overflow);
        }
        self.redo_stack.clear();
        self.dirty = true;
        self.revision = self.revision.wrapping_add(1);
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
        self.revision = self.revision.wrapping_add(1);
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
        self.revision = self.revision.wrapping_add(1);
        self.last_nudge_uid = None;
        self.ensure_valid_selection();
        self.status_message = format!(
            "Redid action ({} redo step(s) left).",
            self.redo_stack.len()
        );
    }

    pub(super) fn ensure_valid_selection(&mut self) {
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
            self.parked_subtrees.clear();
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
        self.parked_subtrees.clear();
        self.selected_uid = Some(1);
        self.status_message = format!("Started new blank rocket with '{}'.", preferred_pod);
    }

    // -------------------------------------------------------------------------
    // Parked Floating Ghost Subtrees & Root Pod Vertical Lift (KSP 1 Sandbox)
    // -------------------------------------------------------------------------

    /// Park a held detached subtree hovering in mid-air at `world_pos` as a translucent ghost.
    /// Commits 1 atomic undo step for detaching it from `subtree.original_blueprint` (if the
    /// blueprint actually changed), so `Ctrl+Z` cleanly restores the vessel.
    pub fn park_subtree(&mut self, subtree: DetachedSubtree, world_pos: Vec3) -> u64 {
        let world_pos = if world_pos.is_finite() {
            world_pos
        } else {
            Vec3::ZERO
        };
        let count = subtree.parts.len();
        let blueprint_changed = subtree.original_blueprint.parts.len()
            != self.blueprint.parts.len()
            || subtree
                .original_blueprint
                .parts
                .iter()
                .zip(self.blueprint.parts.iter())
                .any(|(a, b)| {
                    a.uid != b.uid
                        || a.part_id != b.part_id
                        || a.parent_uid != b.parent_uid
                        || a.attach_mode != b.attach_mode
                        || a.symmetry_count != b.symmetry_count
                        || a.stage_index != b.stage_index
                        || a.local_offset != b.local_offset
                });
        if blueprint_changed {
            self.push_undo_snapshot(subtree.original_blueprint.clone());
        } else {
            self.revision = self.revision.wrapping_add(1);
        }
        self.ensure_valid_selection();

        let id = self.next_parked_id;
        self.next_parked_id = self.next_parked_id.wrapping_add(1).max(1);
        self.parked_subtrees.push(ParkedSubtree {
            id,
            subtree,
            world_pos,
        });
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
        let world_pos = if world_pos.is_finite() {
            world_pos
        } else {
            Vec3::ZERO
        };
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
            symmetry_count: sym,
            stage_index: if def.is_parachute() { 0 } else { 1 },
            fuel_fill_ratio: 1.0,
        };
        let subtree = DetachedSubtree {
            root_uid,
            root_part_id: part_id.to_string(),
            parts: vec![part],
            original_blueprint: self.blueprint.clone(),
        };
        let id = self.next_parked_id;
        self.next_parked_id = self.next_parked_id.wrapping_add(1).max(1);
        self.parked_subtrees.push(ParkedSubtree {
            id,
            subtree,
            world_pos,
        });
        self.revision = self.revision.wrapping_add(1);
        self.status_message = format!("Parked {} ghost #{id} in VAB.", def.name);
        Some(id)
    }

    /// Pick a hovering parked ghost subtree back up into the cursor hand, refreshing
    /// `original_blueprint` to the current live vessel blueprint.
    pub fn unpark_subtree(&mut self, parked_id: u64) -> Option<DetachedSubtree> {
        let idx = self.parked_subtrees.iter().position(|p| p.id == parked_id)?;
        let mut parked = self.parked_subtrees.remove(idx);
        parked.subtree.original_blueprint = self.blueprint.clone();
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
        self.parked_subtrees.remove(idx);
        self.revision = self.revision.wrapping_add(1);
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

    /// Lift or lower the root part (and therefore the entire attached rocket) vertically in the
    /// VAB bay. Clamps `x = 0.0, z = 0.0` (so the launched rocket always stays centered on the
    /// thrust axis / launchpad) and `y in [-4.0, 24.0]`, coalescing consecutive drags into a
    /// single undo entry.
    pub fn shift_root_offset(&mut self, delta_xyz: [f64; 3], _catalog: &GameCatalog) {
        if !delta_xyz.iter().all(|v| v.is_finite()) {
            return;
        }
        let Some(idx) = self
            .blueprint
            .parts
            .iter()
            .position(|p| p.parent_uid.is_none())
        else {
            return;
        };
        let root_uid = self.blueprint.parts[idx].uid;
        let current = self.blueprint.parts[idx].local_offset;
        let next = [
            0.0,
            (current[1] + delta_xyz[1]).clamp(ROOT_Y_MIN_M, ROOT_Y_MAX_M),
            0.0,
        ];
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
    // Hierarchical part tree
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
}

// -----------------------------------------------------------------------------
// Shared tree & symmetry helpers
// -----------------------------------------------------------------------------

pub(super) fn blank_blueprint_for_pod(pod_id: &str, catalog: &GameCatalog) -> VesselBlueprint {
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

pub(super) fn sanitize_symmetry(count: u8) -> u8 {
    // Snap to nearest supported KSP symmetry count (1, 2, 3, 4, 6, 8)
    ALLOWED_SYMMETRY
        .iter()
        .copied()
        .min_by_key(|&s| s.abs_diff(count))
        .unwrap_or(1)
}

pub(super) fn collect_subtree_preorder(blueprint: &VesselBlueprint, root_uid: u64) -> Vec<u64> {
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
