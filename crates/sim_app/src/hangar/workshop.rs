//! Workshop tools store translations in the vessel frame, matching the blueprint format.
use super::{collect_subtree_preorder, DetachedSubtree, HangarState, ParkedSubtree};
use glam::{EulerRot, Quat, Vec3};
use sim_data::{AttachMode, GameCatalog, PartCategory, PartDef, PartInstance, VesselBlueprint};
use std::collections::{BTreeSet, HashMap};
use std::path::Path;

#[derive(Default, Debug, Clone, Copy, PartialEq, Eq)]
pub enum BuildTool {
    #[default]
    Place,
    Move,
    Rotate,
    Root,
}

#[derive(Default, Debug, Clone, Copy, PartialEq, Eq)]
pub enum Shelf {
    All,
    Pods,
    #[default]
    Tanks,
    Engines,
    Coupling,
    Aero,
    Structure,
    Control,
    Power,
    Ground,
    Science,
    Starred,
    Recent,
}

impl Shelf {
    pub const GROUPS: [(Self, &'static str, &'static str); 10] = [
        (Self::Pods, "CMD", "Pods & probes"),
        (Self::Tanks, "FUEL", "Propellant tanks"),
        (Self::Engines, "ENG", "Engines"),
        (Self::Coupling, "SEP", "Docking & staging"),
        (Self::Aero, "AIR", "Aero & payload"),
        (Self::Structure, "STR", "Structures"),
        (Self::Control, "RCS", "Control & RCS"),
        (Self::Power, "PWR", "Power & cooling"),
        (Self::Ground, "GND", "Landing & ground"),
        (Self::Science, "SCI", "Science & comms"),
    ];
    pub fn classify(def: &PartDef) -> Self {
        let id = def.id.as_str();
        let starts = |list: &[&str]| list.iter().any(|&prefix| id.starts_with(prefix));
        if starts(&["dock", "decoupler", "separator"]) {
            Self::Coupling
        } else if starts(&["fairing", "nosecone", "cargo", "payload"]) {
            Self::Aero
        } else if starts(&["reaction", "rcs", "sas", "gyro"]) {
            Self::Control
        } else if starts(&["solar", "battery", "rtg", "radiator"]) {
            Self::Power
        } else if starts(&["landing", "wheel", "parachute", "rover", "chute"]) {
            Self::Ground
        } else if starts(&["sci", "antenna", "comm", "sensor"]) {
            Self::Science
        } else if starts(&[
            "heat_shield",
            "strut",
            "truss",
            "girder",
            "adapter",
            "struct",
            "beam",
            "plate",
        ]) {
            Self::Structure
        } else {
            match def.category {
                PartCategory::Pod => Self::Pods,
                PartCategory::Tank => Self::Tanks,
                PartCategory::Engine => Self::Engines,
                PartCategory::Decoupler => Self::Coupling,
                PartCategory::Aero => Self::Aero,
                PartCategory::Utility => Self::Structure,
            }
        }
    }
}

#[derive(Default, Debug, Clone, Copy, PartialEq, Eq)]
pub enum Fit {
    #[default]
    Any,
    Radial,
    Selected,
}

#[derive(Default)]
pub struct Workshop {
    pub tool: BuildTool,
    pub shelf: Shelf,
    pub diameter: usize,
    pub fit: Fit,
    pub mirror: bool,
    pub fine_rotation: bool,
    pub starred: BTreeSet<String>,
    pub recent: Vec<String>,
    pub drag: Option<TransformDrag>,
}

pub struct TransformDrag {
    pub axis: usize,
    pub uid: u64,
    pub start: egui::Pos2,
    pub screen_vector: egui::Vec2,
    pub initial: VesselBlueprint,
    pub delta: f32,
}

impl Workshop {
    pub fn load(data_dir: &Path) -> Self {
        let mut state = Self::default();
        if let Ok(saved) = std::fs::read_to_string(data_dir.join("saves/workshop.txt")) {
            for line in saved.lines() {
                if let Some(id) = line.strip_prefix("* ") {
                    state.starred.insert(id.to_owned());
                }
                if let Some(id) = line.strip_prefix("> ") {
                    state.recent.push(id.to_owned());
                }
            }
        }
        state
    }

    pub fn save(&self, data_dir: &Path) -> std::io::Result<()> {
        let mut output = String::new();
        for id in &self.starred {
            output.push_str(&format!("* {id}\n"));
        }
        for id in &self.recent {
            output.push_str(&format!("> {id}\n"));
        }
        let dir = data_dir.join("saves");
        std::fs::create_dir_all(&dir)?;
        let tmp = dir.join(format!("workshop-{}.tmp", std::process::id()));
        std::fs::write(&tmp, output)?;
        std::fs::rename(tmp, dir.join("workshop.txt"))
    }

    pub fn remember(&mut self, id: &str) {
        self.recent.retain(|p| p != id);
        self.recent.insert(0, id.into());
        self.recent.truncate(18);
    }

    pub const SIZES: [f64; 5] = [0.0, 0.625, 1.25, 2.5, 3.75];

    pub fn size_class(d: f64) -> usize {
        (1..=4)
            .min_by(|&a, &b| {
                (d - Self::SIZES[a])
                    .abs()
                    .total_cmp(&(d - Self::SIZES[b]).abs())
            })
            .unwrap()
    }
}

impl HangarState {
    pub fn workshop_parts<'a>(&self, catalog: &'a GameCatalog) -> Vec<&'a PartDef> {
        use sim_data::AttachNodeKind as Kind;
        let w = &self.workshop;
        let q = self.search_query.trim().to_ascii_lowercase();
        let selected = self
            .blueprint
            .parts
            .iter()
            .find(|p| Some(p.uid) == self.selected_uid);
        let selected_def = selected.and_then(|p| catalog.part(&p.part_id));
        let sockets = if w.fit == Fit::Selected {
            self.open_stack_nodes(catalog)
        } else {
            Vec::new()
        };
        let mut parts: Vec<_> = catalog
            .parts
            .values()
            .filter(|def| {
                let radial = super::snapping::part_allows_radial_attach(def);
                let d = def.dimensions.max_radius() * 2.0;
                if w.diameter != 0 && Workshop::size_class(d) != w.diameter {
                    return false;
                }
                if w.fit == Fit::Radial && !radial {
                    return false;
                }
                if w.fit == Fit::Selected {
                    let (Some(inst), Some(base)) = (selected, selected_def) else {
                        return false;
                    };
                    let stack_fit = sockets.iter().any(|(uid, m, _)| {
                        if *uid != inst.uid {
                            return false;
                        }
                        let (kind, pr, cr) = if *m == AttachMode::Top {
                            (
                                Kind::Bottom,
                                base.dimensions.radius_top,
                                def.dimensions.radius_bottom,
                            )
                        } else {
                            (
                                Kind::Top,
                                base.dimensions.radius_bottom,
                                def.dimensions.radius_top,
                            )
                        };
                        def.node(kind).is_some()
                            && Workshop::size_class(pr * 2.0 * inst.scale_for(base).radius)
                                == Workshop::size_class(cr * 2.0)
                    });
                    if !stack_fit && !(radial && base.dimensions.kind != sim_data::ShapeKind::Fin) {
                        return false;
                    }
                }
                if !q.is_empty()
                    && ![&def.name, &def.id, &def.description]
                        .iter()
                        .any(|s| s.to_ascii_lowercase().contains(&q))
                {
                    return false;
                }
                match w.shelf {
                    Shelf::All => true,
                    Shelf::Starred => w.starred.contains(&def.id),
                    Shelf::Recent => w.recent.contains(&def.id),
                    _ => !q.is_empty() || Shelf::classify(def) == w.shelf,
                }
            })
            .collect();
        if w.shelf == Shelf::Recent {
            parts.sort_by_key(|p| w.recent.iter().position(|id| id == &p.id));
        }
        parts
    }

    pub fn swap_stage(&mut self, stage: u32, delta: i32) {
        let Some(next) = stage.checked_add_signed(delta) else {
            return;
        };
        if next > 12
            || next == stage
            || !self.blueprint.parts.iter().any(|p| p.stage_index == stage)
        {
            return;
        }
        self.push_undo();
        for p in &mut self.blueprint.parts {
            if p.stage_index == stage {
                p.stage_index = next;
            } else if p.stage_index == next {
                p.stage_index = stage;
            }
        }
    }

    pub(super) fn original_park(sub: &DetachedSubtree) -> Option<ParkedSubtree> {
        let (id, world_pos) = sub.origin_park?;
        let mut subtree = sub.clone();
        subtree.origin_park = None;
        Some(ParkedSubtree {
            id,
            world_pos,
            subtree,
        })
    }
    pub(super) fn record_drop(&mut self, sub: &DetachedSubtree) {
        let mut before = self.parked_subtrees.clone();
        if let Some(old) = Self::original_park(sub) {
            before.push(old);
        }
        self.push_undo_entry(sub.original_blueprint.clone(), before);
    }

    pub(super) fn rotate_assembly(parts: &mut [PartInstance], delta: Quat) {
        if delta == Quat::IDENTITY {
            return;
        }
        for (i, p) in parts.iter_mut().enumerate() {
            if i > 0 {
                p.local_offset = (delta * Vec3::from_array(p.local_offset.map(|v| v as f32)))
                    .as_dvec3()
                    .to_array();
            }
            p.local_rotation_deg = angles(delta * Self::euler_deg_to_quat(p.local_rotation_deg));
        }
    }

    pub(super) fn propagate_count(parts: &mut [PartInstance], old: u8, new: u8) {
        if old != new {
            for p in parts {
                if p.symmetry_count == old || p.attach_mode != AttachMode::Radial {
                    p.symmetry_count = new;
                }
            }
        }
    }

    // Mirror geometry across the YZ plane through the parent, with distinct persistent UIDs.
    pub(super) fn append_placement(&mut self, mut parts: Vec<PartInstance>) {
        if self.workshop.mirror
            && parts[0].attach_mode == AttachMode::Radial
            && parts[0].local_offset[0].abs() > 1e-5
        {
            let mut reflected = parts.clone();
            let start = parts
                .iter()
                .map(|p| p.uid)
                .max()
                .unwrap()
                .max(self.blueprint.next_uid())
                + 1;
            let ids: HashMap<u64, u64> = parts
                .iter()
                .enumerate()
                .map(|(i, p)| (p.uid, start + i as u64))
                .collect();
            for p in &mut reflected {
                p.uid = ids[&p.uid];
                p.parent_uid = p
                    .parent_uid
                    .map(|uid| ids.get(&uid).copied().unwrap_or(uid));
                p.local_offset[0] *= -1.0;
                let [x, y, z] = p.local_rotation_deg;
                p.local_rotation_deg = [x, 180.0 - y, -z];
            }
            parts.extend(reflected);
        }
        self.blueprint.parts.extend(parts);
    }

    pub fn begin_gizmo(
        &mut self,
        uid: u64,
        axis: usize,
        start: egui::Pos2,
        screen_vector: egui::Vec2,
    ) {
        self.workshop.drag = Some(TransformDrag {
            uid,
            axis,
            start,
            screen_vector,
            initial: self.blueprint.clone(),
            delta: 0.0,
        });
    }
    pub fn update_gizmo(&mut self, pointer: egui::Pos2, snap: bool, fine: bool) {
        let Some(drag) = self.workshop.drag.as_mut() else {
            return;
        };
        let pixels = (pointer - drag.start).dot(drag.screen_vector.normalized());
        let rotate = self.workshop.tool == BuildTool::Rotate;
        let mut delta = if rotate {
            pixels * 0.9
        } else {
            pixels / drag.screen_vector.length().max(1.0)
        };
        if snap {
            let step = match (rotate, fine) {
                (true, true) => 5.0,
                (true, false) => 15.0,
                (false, true) => 0.05,
                _ => 0.25,
            };
            delta = (delta / step).round() * step;
        }
        delta = if rotate {
            delta.clamp(-360.0, 360.0)
        } else {
            delta.clamp(-12.0, 12.0)
        };
        if delta == drag.delta {
            return;
        }
        drag.delta = delta;
        let pivot = drag.uid;
        let axis = [Vec3::X, Vec3::Y, Vec3::Z][drag.axis];
        self.blueprint.clone_from(&drag.initial);
        let Some(idx) = self.blueprint.parts.iter().position(|p| p.uid == pivot) else {
            return;
        };
        if rotate {
            let order = collect_subtree_preorder(&self.blueprint, pivot);
            let mut parts: Vec<_> = order
                .iter()
                .filter_map(|id| self.blueprint.parts.iter().find(|p| p.uid == *id).cloned())
                .collect();
            Self::rotate_assembly(&mut parts, Quat::from_axis_angle(axis, delta.to_radians()));
            let mut changed: HashMap<_, _> = parts.into_iter().map(|p| (p.uid, p)).collect();
            for p in &mut self.blueprint.parts {
                if let Some(new) = changed.remove(&p.uid) {
                    *p = new;
                }
            }
        } else {
            let p = &mut self.blueprint.parts[idx];
            p.local_offset =
                (glam::DVec3::from_array(p.local_offset) + (axis * delta).as_dvec3()).to_array();
        }
        self.revision = self.revision.wrapping_add(1);
    }
    pub fn end_gizmo(&mut self, cancel: bool) {
        if let Some(drag) = self.workshop.drag.take() {
            if cancel {
                self.blueprint = drag.initial;
                self.revision = self.revision.wrapping_add(1);
            } else if drag.delta != 0.0 {
                self.push_undo_snapshot(drag.initial);
            }
        }
    }
}

fn angles(q: Quat) -> [f32; 3] {
    let (y, x, z) = q.normalize().to_euler(EulerRot::YXZ);
    [x.to_degrees(), y.to_degrees(), z.to_degrees()]
}
