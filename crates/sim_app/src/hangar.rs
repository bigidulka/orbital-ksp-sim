use sim_data::{
    AttachMode, AttachNodeKind, GameCatalog, PartCategory, PartInstance, VesselBlueprint,
};
use std::collections::{HashMap, HashSet};

/// Hangar / VAB editor state managing live blueprint editing, radial symmetry, and save/load.
pub struct HangarState {
    pub blueprint: VesselBlueprint,
    pub selected_category: PartCategory,
    pub selected_uid: Option<u64>,
    pub attach_mode: AttachMode,
    pub symmetry_count: u8,
    pub show_com_cop: bool,
    pub save_slug: String,
    pub status_message: String,
}

impl HangarState {
    pub fn new(catalog: &GameCatalog) -> Self {
        let blueprint = catalog
            .vessels
            .get("orbital_starter")
            .or_else(|| catalog.vessels.values().next())
            .cloned()
            .unwrap_or_else(|| VesselBlueprint {
                name: "Custom Rocket".into(),
                description: String::new(),
                target_body_id: catalog
                    .home_body()
                    .map(|b| b.id.clone())
                    .unwrap_or_else(|| "terran".into()),
                parts: vec![PartInstance {
                    uid: 1,
                    part_id: "pod_mk1".into(),
                    parent_uid: None,
                    attach_mode: AttachMode::Root,
                    local_offset: [0.0; 3],
                    symmetry_count: 1,
                    stage_index: 0,
                    fuel_fill_ratio: 1.0,
                }],
            });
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
        }
    }

    pub fn load_preset(&mut self, key: &str, catalog: &GameCatalog) {
        if let Some(bp) = catalog.vessels.get(key) {
            self.blueprint = bp.clone();
            self.selected_uid = self.blueprint.parts.last().map(|p| p.uid);
            self.status_message = format!("Loaded preset '{}'", self.blueprint.name);
        }
    }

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
        let Some(parent_inst) = self.blueprint.parts.iter().find(|p| p.uid == parent_uid).cloned() else {
            return;
        };
        let Some(parent_def) = catalog.part(&parent_inst.part_id) else {
            return;
        };

        // Pick natural attach mode: fins/legs prefer radial, nosecones/parachutes prefer top,
        // otherwise honor user toggle.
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

        let offset = match mode {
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
                let nr = if new_def.dimensions.kind == sim_data::ShapeKind::Fin {
                    0.0
                } else {
                    new_def.dimensions.max_radius()
                };
                [pr + nr, -0.25 * parent_def.dimensions.height, 0.0]
            }
        };

        let sym = if mode == AttachMode::Radial {
            self.symmetry_count.clamp(1, 4)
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

        let mut children: HashMap<u64, Vec<u64>> = HashMap::new();
        for p in &self.blueprint.parts {
            if let Some(pid) = p.parent_uid {
                children.entry(pid).or_default().push(p.uid);
            }
        }
        let mut to_remove = HashSet::new();
        let mut stack = vec![target];
        while let Some(u) = stack.pop() {
            if to_remove.insert(u) {
                if let Some(ch) = children.get(&u) {
                    stack.extend(ch.iter().copied());
                }
            }
        }
        let removed_count = to_remove.len();
        self.blueprint.parts.retain(|p| !to_remove.contains(&p.uid));
        self.selected_uid = self.blueprint.parts.last().map(|p| p.uid);
        self.status_message = format!("Removed {removed_count} part(s).");
    }

    /// Reassign a part's stage index cleanly (+1 or -1).
    pub fn adjust_part_stage(&mut self, uid: u64, delta: i32) {
        if let Some(p) = self.blueprint.parts.iter_mut().find(|p| p.uid == uid) {
            let next = (p.stage_index as i32 + delta).clamp(0, 12) as u32;
            p.stage_index = next;
        }
    }
}
