//! Crash recovery for the interactive workshop. Never overwrite an unreadable draft.
use super::{BlueprintSource, DetachedSubtree, HangarState, ParkedSubtree};
use glam::Vec3;
use serde::{Deserialize, Serialize};
use sim_data::{GameCatalog, PartInstance, VesselBlueprint};
use std::path::PathBuf;
use std::time::{Duration, Instant};

pub(super) struct Autosave {
    file: PathBuf,
    next: Instant,
    last: Option<u64>,
}

#[derive(Serialize, Deserialize)]
struct Park {
    id: u64,
    location: [f32; 3],
    parts: Vec<PartInstance>,
}

#[derive(Serialize, Deserialize)]
struct Draft {
    version: u32,
    // Older v1 drafts only had a slug. Treat them as unsaved, never as a path.
    #[serde(default)]
    source: BlueprintSource,
    selection: Option<u64>,
    blueprint: VesselBlueprint,
    parked: Vec<Park>,
}

impl HangarState {
    fn capture_draft(&self, held: Option<&DetachedSubtree>) -> Draft {
        // A temporary pick-up must not delete parts when the window closes.
        let mut parked: Vec<Park> = self
            .parked_subtrees
            .iter()
            .map(|p| Park {
                id: p.id,
                location: p.world_pos.to_array(),
                parts: p.subtree.parts.clone(),
            })
            .collect();
        if let Some((sub, (id, pos))) =
            held.and_then(|sub| sub.origin_park.map(|origin| (sub, origin)))
        {
            parked.push(Park {
                id,
                location: pos.to_array(),
                parts: sub.parts.clone(),
            });
        }
        let blueprint = held
            .map(|s| &s.original_blueprint)
            .or_else(|| self.workshop.drag.as_ref().map(|drag| &drag.initial))
            .unwrap_or(&self.blueprint);
        Draft {
            version: 1,
            source: self.source.clone(),
            selection: self.selected_uid,
            blueprint: blueprint.clone(),
            parked,
        }
    }

    fn restore_draft(&mut self, catalog: &GameCatalog, draft: Draft) -> Result<(), String> {
        if draft.version != 1 {
            return Err(format!(
                "Unsupported workshop draft version {}",
                draft.version
            ));
        }
        let validate = |v: &VesselBlueprint| -> Result<(), String> {
            catalog.validate_vessel(v).map_err(|e| e.to_string())?;
            if v.parts.iter().any(|p| {
                p.uid >= u64::MAX / 2
                    || !p.fuel_fill_ratio.is_finite()
                    || !p.local_offset.iter().all(|n| n.is_finite())
                    || !p.local_rotation_deg.iter().all(|n| n.is_finite())
                    || !p.radius_scale.is_finite()
                    || !p.height_scale.is_finite()
            }) {
                return Err("Invalid workshop transform".into());
            }
            Ok(())
        };
        validate(&draft.blueprint)?;
        let mut parked = Vec::new();
        let mut ids = std::collections::HashSet::new();
        for p in draft.parked {
            let world_pos = Vec3::from_array(p.location);
            if !ids.insert(p.id) || !world_pos.is_finite() || p.id >= u64::MAX / 2 {
                return Err("Invalid parked assembly".into());
            }
            let bp = VesselBlueprint {
                name: "Parked".into(),
                description: String::new(),
                target_body_id: draft.blueprint.target_body_id.clone(),
                parts: p.parts,
            };
            validate(&bp)?;
            let root = &bp.parts[0];
            if root.parent_uid.is_some() {
                return Err("Invalid parked root".into());
            }
            let subtree = DetachedSubtree {
                root_uid: root.uid,
                root_part_id: root.part_id.clone(),
                origin_park: None,
                parts: bp.parts,
                original_blueprint: draft.blueprint.clone(),
            };
            parked.push(ParkedSubtree {
                id: p.id,
                world_pos,
                subtree,
            });
        }
        self.next_parked_id = ids.into_iter().max().unwrap_or(0) + 1;
        self.parked_subtrees = parked;
        self.blueprint = draft.blueprint;
        self.selected_uid = draft.selection;
        self.source = match &draft.source {
            BlueprintSource::User { id, name } if catalog.load_user_blueprint(id)
                .is_ok_and(|bp| bp.name == *name) => draft.source,
            BlueprintSource::Preset(key) if catalog.vessels.contains_key(key) => draft.source,
            _ => BlueprintSource::Unsaved,
        };
        self.ensure_valid_selection();
        self.undo_stack.clear();
        self.redo_stack.clear();
        self.revision = self.revision.wrapping_add(1);
        self.status_message = format!("Restored draft · {} parked", self.parked_subtrees.len());
        Ok(())
    }

    /// The caller opts in only for interactive hangar launches.
    pub fn enable_autosave(&mut self, catalog: &GameCatalog) -> Result<(), String> {
        let file = catalog.data_root.join("saves/workshop-draft.toml");
        match std::fs::read_to_string(&file) {
            Ok(raw) => {
                let draft: Draft = toml::from_str(&raw)
                    .map_err(|e| format!("Cannot restore workshop draft: {e}"))?;
                self.restore_draft(catalog, draft)?;
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => return Err(format!("Cannot read workshop draft: {e}")),
        }
        self.autosave = Some(Autosave {
            file,
            next: Instant::now() + Duration::from_secs(3),
            last: None,
        });
        Ok(())
    }

    pub fn save_draft(
        &mut self,
        held: Option<&DetachedSubtree>,
        force: bool,
    ) -> Result<(), String> {
        let Some(state) = self.autosave.as_mut() else {
            return Ok(());
        };
        let now = Instant::now();
        if !force && (now < state.next || held.is_some() || self.workshop.drag.is_some()) {
            return Ok(());
        }
        state.next = now + Duration::from_secs(3);
        let file = state.file.clone();
        let last = state.last;
        let fingerprint = self.blueprint_fingerprint();
        if !force && last == Some(fingerprint) {
            return Ok(());
        }
        let text = toml::to_string(&self.capture_draft(held))
            .map_err(|e| format!("Draft serialization: {e}"))?;
        let temp = file.with_extension(format!("{}.tmp", std::process::id()));
        let write = || -> std::io::Result<()> {
            use std::io::Write;
            std::fs::create_dir_all(file.parent().unwrap())?;
            let mut out = std::fs::File::create(&temp)?;
            out.write_all(text.as_bytes())?;
            out.sync_all()?;
            std::fs::rename(&temp, &file)
        };
        write().map_err(|e| format!("Cannot save workshop draft: {e}"))?;
        if let Some(state) = self.autosave.as_mut() {
            state.last = Some(fingerprint);
        }
        Ok(())
    }
}

#[test]
fn draft_roundtrip_restores_parked_block_during_move() {
    let catalog =
        GameCatalog::load_from_dir(PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../data"))
            .unwrap();
    let mut h = HangarState::new(&catalog);
    let pos = Vec3::new(1.0, 2.0, -3.0);
    let block = h.grab_subtree(7, &catalog).unwrap();
    let id = h.park_subtree(block, pos);
    let held = h.unpark_subtree(id).unwrap();
    let text = toml::to_string(&h.capture_draft(Some(&held))).unwrap();
    let mut recovered = HangarState::new(&catalog);
    recovered
        .restore_draft(&catalog, toml::from_str(&text).unwrap())
        .unwrap();
    assert_eq!(recovered.blueprint.parts.len(), h.blueprint.parts.len());
    assert_eq!(recovered.parked_subtrees.len(), 1);
    assert_eq!(recovered.parked_subtrees[0].world_pos, pos);
    assert_eq!(
        recovered.parked_subtrees[0].subtree.parts.len(),
        held.parts.len()
    );
    assert!(recovered.next_parked_id > id);
}
