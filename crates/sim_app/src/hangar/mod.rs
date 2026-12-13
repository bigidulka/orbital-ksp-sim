#![allow(dead_code)]

mod checks;
mod draft;
mod workshop;
pub use workshop::{BuildTool, Shelf, Workshop, Fit};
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
pub use snapping::{
    compute_subtree_part_poses, compute_subtree_part_transforms, project_ray_to_vab_plane,
};

use glam::{EulerRot, Quat, Vec3};
use sim_core::{analyze_staging, Vessel, VesselDeltaVSummary};
use sim_data::{AttachMode, GameCatalog, PartCategory, PartInstance, VesselBlueprint};
use std::collections::{HashMap, HashSet};
use std::fs;
use std::hash::{Hash, Hasher};
use std::path::{Path, PathBuf};

pub(super) const MAX_UNDO_HISTORY: usize = 40;
pub(super) const ALLOWED_SYMMETRY: [u8; 8] = [1, 2, 3, 4, 5, 6, 7, 8];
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
    pub origin_park: Option<(u64, Vec3)>,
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

/// Reusable VAB subassembly file saved under `<data_dir>/subassemblies/<slug>.toml`.
/// Serializes via `sim_data::VesselBlueprint` TOML representation (without needing extra
/// `serde`/`toml` deps in `sim_app`).
#[derive(Debug, Clone)]
pub struct SubassemblyFile {
    pub name: String,
    pub root_part_id: String,
    pub parts: Vec<PartInstance>,
}

impl SubassemblyFile {
    /// Convert to a `VesselBlueprint` envelope for TOML persistence.
    pub fn to_toml_string(&self) -> Result<String, String> {
        let envelope = VesselBlueprint {
            name: self.name.clone(),
            description: format!("subassembly_root={}", self.root_part_id),
            target_body_id: "terran".to_string(),
            parts: self.parts.clone(),
        };
        envelope
            .to_toml_string()
            .map_err(|e| format!("Failed to serialize subassembly '{}': {e}", self.name))
    }

    /// Parse a saved subassembly TOML file (accepts both our `VesselBlueprint` envelope and
    /// plain `[name, root_part_id, [[parts]]]` format).
    pub fn from_toml_str(s: &str) -> Result<Self, String> {
        let bp = VesselBlueprint::from_toml_str(s)
            .map_err(|e| format!("Failed to parse subassembly TOML: {e}"))?;
        if bp.parts.is_empty() {
            return Err("Subassembly contains no parts.".to_string());
        }
        let root_part_id = bp
            .description
            .strip_prefix("subassembly_root=")
            .map(str::trim)
            .filter(|v| !v.is_empty())
            .map(str::to_string)
            .unwrap_or_else(|| bp.parts[0].part_id.clone());
        Ok(Self {
            name: bp.name,
            root_part_id,
            parts: bp.parts,
        })
    }
}

/// Only a loaded or successfully saved user design can be replaced.
#[derive(Clone, Debug, Default, Hash, serde::Serialize, serde::Deserialize, PartialEq, Eq)]
pub enum BlueprintSource {
    #[default]
    Unsaved,
    Preset(String),
    User { id: String, name: String },
}

// Only document switches carry a source. Undoing geometry after Save As
// must keep the new copy active even when the previous design has the same name.
type HistoryEntry = (VesselBlueprint, Vec<ParkedSubtree>, Option<BlueprintSource>);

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
    pub workshop: Workshop,
    autosave: Option<draft::Autosave>,
    pub selected_category: PartCategory,
    pub selected_uid: Option<u64>,
    pub attach_mode: AttachMode,
    pub symmetry_count: u8,
    /// Active WASD/QE Euler rotation in degrees `[pitch_x, roll_y, yaw_z]` applied to held parts/subtrees.
    pub held_rotation_deg: [f32; 3],
    pub show_com_cop: bool,
    pub source: BlueprintSource,
    pub status_message: String,
    pub search_query: String,
    pub dirty: bool,
    pub revision: u64,
    /// Semi-transparent detached subtrees hovering in mid-air inside the VAB sandbox.
    pub parked_subtrees: Vec<ParkedSubtree>,
    pub(super) next_parked_id: u64,
    pub(super) undo_stack: Vec<HistoryEntry>,
    pub(super) redo_stack: Vec<HistoryEntry>,
    pub(super) last_nudge_uid: Option<u64>,
    analysis_cache: Option<HangarAnalysisCache>,
}

impl HangarState {
    pub fn new(catalog: &GameCatalog) -> Self {
        let (source, blueprint) = catalog
            .vessels
            .get_key_value("orbital_starter")
            .or_else(|| catalog.vessels.first_key_value())
            .map(|(key, bp)| (BlueprintSource::Preset(key.clone()), bp.clone()))
            .unwrap_or_else(|| (BlueprintSource::Unsaved, blank_blueprint_for_pod("pod_mk1", catalog)));
        let selected_uid = blueprint.parts.last().map(|p| p.uid);
        Self {
            source,
            blueprint,
            selected_category: PartCategory::Tank,
            workshop: Workshop::load(&catalog.data_root),
            autosave: None,
            selected_uid,
            attach_mode: AttachMode::Bottom,
            symmetry_count: 1,
            held_rotation_deg: [0.0, 0.0, 0.0],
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
        self.source.hash(&mut h);
        self.blueprint.name.hash(&mut h);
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
            p.radius_scale.to_bits().hash(&mut h);
            p.height_scale.to_bits().hash(&mut h);
            p.local_offset[0].to_bits().hash(&mut h);
            p.local_offset[1].to_bits().hash(&mut h);
            p.local_offset[2].to_bits().hash(&mut h);
            p.local_rotation_deg[0].to_bits().hash(&mut h);
            p.local_rotation_deg[1].to_bits().hash(&mut h);
            p.local_rotation_deg[2].to_bits().hash(&mut h);
        }
        h.finish()
    }

    // -------------------------------------------------------------------------
    // VAB Part Rotation (WASD / QE)
    // -------------------------------------------------------------------------

    /// Increment one axis (`0 = X pitch, 1 = Y roll, 2 = Z yaw`) of `held_rotation_deg` by
    /// `delta_deg`, wrapping cleanly into `(-180.0, 180.0]`, snapping tiny float drift, and
    /// updating `status_message` to show the live `Rot X/Y/Z°` readout.
    pub fn rotate_held_axis(&mut self, axis: usize, delta_deg: f32) {
        if axis >= 3 || !delta_deg.is_finite() {
            return;
        }
        self.held_rotation_deg[axis] = wrap_angle_deg(self.held_rotation_deg[axis] + delta_deg);
        let [rx, ry, rz] = self.held_rotation_deg;
        self.status_message = format!("Rot X:{rx:+.0}° Y:{ry:+.0}° Z:{rz:+.0}°");
    }

    /// Reset `held_rotation_deg` back to `[0.0, 0.0, 0.0]`.
    pub fn reset_held_rotation(&mut self) {
        self.held_rotation_deg = [0.0, 0.0, 0.0];
        self.status_message = "Rot X:+0° Y:+0° Z:+0° (reset)".into();
    }

    /// Convert Euler degrees `[pitch_x, roll_y, yaw_z]` to a unit `glam::Quat` using YXZ order.
    pub fn euler_deg_to_quat(deg: [f32; 3]) -> Quat {
        let rx = if deg[0].is_finite() { deg[0].to_radians() } else { 0.0 };
        let ry = if deg[1].is_finite() { deg[1].to_radians() } else { 0.0 };
        let rz = if deg[2].is_finite() { deg[2].to_radians() } else { 0.0 };
        Quat::from_euler(EulerRot::YXZ, ry, rx, rz)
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
        let parked = self.parked_subtrees.clone();
        self.push_undo_entry(snapshot, parked);
    }

    pub(super) fn push_undo_entry(
        &mut self,
        snapshot: VesselBlueprint,
        parked: Vec<ParkedSubtree>,
    ) {
        self.undo_stack.push((snapshot, parked, None));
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
        let Some((prev_bp, prev_parked, source)) = self.undo_stack.pop() else {
            self.status_message = "Nothing to undo.".into();
            return;
        };
        let source = source.map(|s| std::mem::replace(&mut self.source, s));
        self.redo_stack
            .push((self.blueprint.clone(), self.parked_subtrees.clone(), source));
        self.blueprint = prev_bp;
        self.parked_subtrees = prev_parked;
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
        let Some((next_bp, next_parked, source)) = self.redo_stack.pop() else {
            self.status_message = "Nothing to redo.".into();
            return;
        };
        let source = source.map(|s| std::mem::replace(&mut self.source, s));
        self.undo_stack
            .push((self.blueprint.clone(), self.parked_subtrees.clone(), source));
        if self.undo_stack.len() > MAX_UNDO_HISTORY {
            self.undo_stack.remove(0);
        }
        self.blueprint = next_bp;
        self.parked_subtrees = next_parked;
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

    fn switch_blueprint(&mut self, source: BlueprintSource, bp: VesselBlueprint) {
        self.push_undo();
        let previous = std::mem::replace(&mut self.source, source);
        self.undo_stack.last_mut().unwrap().2 = Some(previous);
        self.blueprint = bp;
        self.parked_subtrees.clear();
        self.selected_uid = self.blueprint.parts.last().map(|p| p.uid);
        self.dirty = false;
    }

    /// Checkpoint and other external restores have no authority over a user file.
    pub fn detach_blueprint(&mut self) {
        self.source = BlueprintSource::Unsaved;
        self.undo_stack.clear();
        self.redo_stack.clear();
        self.last_nudge_uid = None;
        self.ensure_valid_selection();
    }

    pub fn load_preset(&mut self, key: &str, catalog: &GameCatalog) {
        if let Some(bp) = catalog.vessels.get(key) {
            self.switch_blueprint(BlueprintSource::Preset(key.into()), bp.clone());
            self.status_message = format!("Loaded preset '{}'", self.blueprint.name);
        }
    }

    pub fn open_user_blueprint(&mut self, id: &str, bp: VesselBlueprint) {
        let source = BlueprintSource::User { id: id.into(), name: bp.name.clone() };
        self.switch_blueprint(source, bp);
        self.status_message = format!("Loaded '{}' · {}", self.blueprint.name, id);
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

        self.switch_blueprint(BlueprintSource::Unsaved, blank_blueprint_for_pod(preferred_pod, catalog));
        self.status_message = format!("Started new blank rocket with '{}'.", preferred_pod);
    }

    /// Editing the title starts a new copy. Save As always starts a new copy.
    pub fn save_current(&mut self, catalog: &GameCatalog, save_as: bool) -> Result<String, String> {
        let replace_id = match &self.source {
            BlueprintSource::User { id, name } if !save_as && *name == self.blueprint.name => Some(id.as_str()),
            _ => None,
        };
        match catalog.save_user_blueprint(replace_id, &self.blueprint) {
            Ok(id) => {
                self.source = BlueprintSource::User { id: id.clone(), name: self.blueprint.name.clone() };
                self.dirty = false;
                self.status_message = format!("Saved '{}' · {}", self.blueprint.name, id);
                Ok(id)
            }
            Err(e) => {
                self.status_message = format!("Save failed: {e}");
                Err(self.status_message.clone())
            }
        }
    }

    // -------------------------------------------------------------------------
    // Subassemblies Save / List / Load
    // -------------------------------------------------------------------------

    /// Save a `DetachedSubtree` atomically to `<data_dir>/subassemblies/<slug>.toml`.
    pub fn save_subassembly(
        &self,
        name: &str,
        subtree: &DetachedSubtree,
        data_dir: &Path,
    ) -> Result<PathBuf, String> {
        if subtree.parts.is_empty() {
            return Err("Cannot save an empty subassembly.".into());
        }
        let clean_name = name.trim();
        let display_name = if clean_name.is_empty() {
            subtree.root_part_id.clone()
        } else {
            clean_name.to_string()
        };
        let slug = sanitize_slug(&display_name);
        let dir = data_dir.join("subassemblies");
        fs::create_dir_all(&dir)
            .map_err(|e| format!("Failed to create '{}': {e}", dir.display()))?;

        let mut parts = subtree.parts.clone();
        parts[0].parent_uid = None;
        parts[0].attach_mode = AttachMode::Root;
        parts[0].local_offset = [0.0, 0.0, 0.0];

        let file = SubassemblyFile {
            name: display_name,
            root_part_id: subtree.root_part_id.clone(),
            parts,
        };
        let toml_text = file.to_toml_string()?;
        let target = dir.join(format!("{slug}.toml"));
        let tmp_path = dir.join(format!(".{slug}.toml.tmp.{}", std::process::id()));
        fs::write(&tmp_path, toml_text)
            .map_err(|e| format!("Failed to write '{}': {e}", tmp_path.display()))?;
        fs::rename(&tmp_path, &target).map_err(|e| {
            let _ = fs::remove_file(&tmp_path);
            format!("Failed to commit '{}': {e}", target.display())
        })?;
        Ok(target)
    }

    /// Extract the subtree rooted at `selected_uid` (or the entire vessel if root/nothing is
    /// selected) and save it under `<data_dir>/subassemblies/<slug>.toml`.
    pub fn save_selected_as_subassembly(
        &self,
        name: &str,
        data_dir: &Path,
    ) -> Result<PathBuf, String> {
        let root_uid = self
            .selected_uid
            .filter(|u| self.blueprint.parts.iter().any(|p| p.uid == *u))
            .or_else(|| {
                self.blueprint
                    .parts
                    .iter()
                    .find(|p| p.parent_uid.is_none())
                    .map(|p| p.uid)
            })
            .or_else(|| self.blueprint.parts.first().map(|p| p.uid))
            .ok_or_else(|| "Vessel has no parts to save as subassembly.".to_string())?;

        let ordered_uids = collect_subtree_preorder(&self.blueprint, root_uid);
        if ordered_uids.is_empty() {
            return Err("Selected part subtree is empty.".into());
        }
        let by_uid: HashMap<u64, &PartInstance> =
            self.blueprint.parts.iter().map(|p| (p.uid, p)).collect();
        let mut parts = Vec::with_capacity(ordered_uids.len());
        for (idx, uid) in ordered_uids.iter().enumerate() {
            if let Some(inst) = by_uid.get(uid) {
                let mut cloned = (*inst).clone();
                if idx == 0 {
                    cloned.parent_uid = None;
                    cloned.attach_mode = AttachMode::Root;
                    cloned.local_offset = [0.0, 0.0, 0.0];
                }
                parts.push(cloned);
            }
        }
        let root_part_id = parts[0].part_id.clone();
        let subtree = DetachedSubtree {
            origin_park: None,
            root_uid,
            root_part_id,
            parts,
            original_blueprint: self.blueprint.clone(),
        };
        self.save_subassembly(name, &subtree, data_dir)
    }

    /// List all saved subassemblies in `<data_dir>/subassemblies/` as `(slug, name, part_count)`,
    /// sorted alphabetically by slug.
    pub fn list_subassemblies(data_dir: &Path) -> Vec<(String, String, usize)> {
        let dir = data_dir.join("subassemblies");
        let Ok(entries) = fs::read_dir(&dir) else {
            return Vec::new();
        };
        let mut out = Vec::new();
        for entry in entries.flatten() {
            let path = entry.path();
            if path.extension().and_then(|e| e.to_str()) != Some("toml") {
                continue;
            }
            let Some(slug) = path
                .file_stem()
                .and_then(|s| s.to_str())
                .filter(|s| !s.starts_with('.'))
                .map(str::to_string)
            else {
                continue;
            };
            if let Ok(text) = fs::read_to_string(&path) {
                if let Ok(file) = SubassemblyFile::from_toml_str(&text) {
                    out.push((slug, file.name, file.parts.len()));
                }
            }
        }
        out.sort_by(|a, b| a.0.cmp(&b.0));
        out
    }

    /// Load `<data_dir>/subassemblies/<slug>.toml` into a ready-to-place `DetachedSubtree`
    /// with `original_blueprint = self.blueprint.clone()` and fresh unique UIDs.
    pub fn load_subassembly(
        &self,
        slug: &str,
        data_dir: &Path,
    ) -> Result<DetachedSubtree, String> {
        let safe_slug = sanitize_slug(slug);
        let path = data_dir
            .join("subassemblies")
            .join(format!("{safe_slug}.toml"));
        let text = fs::read_to_string(&path)
            .map_err(|e| format!("Failed to read subassembly '{}': {e}", path.display()))?;
        let file = SubassemblyFile::from_toml_str(&text)?;
        if file.parts.is_empty() {
            return Err(format!("Subassembly '{safe_slug}' has no parts."));
        }

        let max_parked = self
            .parked_subtrees
            .iter()
            .flat_map(|ps| ps.subtree.parts.iter().map(|p| p.uid))
            .max()
            .unwrap_or(0);
        let mut next_uid = self.blueprint.next_uid().max(max_parked + 1);
        let mut uid_map: HashMap<u64, u64> = HashMap::with_capacity(file.parts.len());
        for p in &file.parts {
            uid_map.insert(p.uid, next_uid);
            next_uid += 1;
        }

        let mut parts = file.parts;
        for (idx, p) in parts.iter_mut().enumerate() {
            p.uid = uid_map[&p.uid];
            if idx == 0 {
                p.parent_uid = None;
            } else if let Some(pid) = p.parent_uid {
                p.parent_uid = uid_map.get(&pid).copied();
            }
        }
        let root_uid = parts[0].uid;
        let root_part_id = if !file.root_part_id.is_empty() {
            file.root_part_id
        } else {
            parts[0].part_id.clone()
        };

        Ok(DetachedSubtree {
            origin_park: None,
            root_uid,
            root_part_id,
            parts,
            original_blueprint: self.blueprint.clone(),
        })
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
            local_rotation_deg: [0.0; 3],
            symmetry_count: 1,
            stage_index: 0,
            fuel_fill_ratio: 1.0,
            radius_scale: 1.0,
            height_scale: 1.0,
        }],
    }
}

pub(super) fn wrap_angle_deg(deg: f32) -> f32 {
    if !deg.is_finite() {
        return 0.0;
    }
    let mut a = (deg + 180.0).rem_euclid(360.0) - 180.0;
    if (a + 180.0).abs() < 1e-3 {
        a = 180.0;
    }
    // Snap tiny floating-point drift near whole/quarter-degree values and zero
    let rounded = (a * 100.0).round() * 0.01;
    if (a - rounded).abs() < 1e-3 {
        a = rounded;
    }
    if a.abs() < 1e-3 {
        0.0
    } else {
        a
    }
}

fn sanitize_slug(name: &str) -> String {
    let mut out = String::with_capacity(name.len());
    let mut prev_us = false;
    for ch in name.trim().chars() {
        if ch.is_ascii_alphanumeric() || ch == '-' {
            out.push(ch.to_ascii_lowercase());
            prev_us = false;
        } else if !prev_us && !out.is_empty() {
            out.push('_');
            prev_us = true;
        }
    }
    let trimmed = out.trim_matches('_').to_string();
    if trimmed.is_empty() {
        "subassembly".to_string()
    } else {
        trimmed
    }
}

pub(super) fn sanitize_symmetry(count: u8) -> u8 {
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
