use super::snapping::{compute_snap_offset, fit_offset_to_scale};
use super::{sanitize_symmetry, HangarState, MAX_OFFSET_NUDGE_M};
use sim_core::craft::set_tank_scale;
use sim_data::{AttachMode, GameCatalog, PartCategory, PartInstance, PartModule};
use std::collections::{HashMap, HashSet};

/// Marks `last_nudge_uid` as a tank-resize gesture rather than an offset nudge.
const TANK_SCALE_GESTURE_TAG: u64 = 1 << 63;

impl HangarState {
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
            let old = self.blueprint.parts[idx].symmetry_count;
            let ids = super::collect_subtree_preorder(&self.blueprint, uid);
            for part in &mut self.blueprint.parts {
                if ids.contains(&part.uid) && (part.symmetry_count==old || part.attach_mode!=AttachMode::Radial) {
                    part.symmetry_count = sym;
                }
            }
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
            } else if def.is_fairing() {
                // Fairings jettison in an intermediate stage (never stage 0 recovery and not
                // lumped with bottom booster ignition when deeper stages exist).
                let s = (depth + base_propulsion_stage).max(1);
                new_stages.insert(p.uid, s);
            } else if depth == 0
                && (def.has_command()
                    || def
                        .modules
                        .iter()
                        .any(|m| matches!(m, PartModule::HeatShield { .. }))
                    || (def.category == PartCategory::Aero && p.attach_mode == AttachMode::Top))
            {
                new_stages.insert(p.uid, 0);
            } else if radial_decouplers.contains(&p.uid) || under_radial_decoupler.contains(&p.uid)
            {
                // Handled in pass 2 once we know the core's bottom-most liftoff stage
                continue;
            } else {
                let s = depth + base_propulsion_stage;
                max_core_stage = max_core_stage.max(s);
                new_stages.insert(p.uid, s);
            }
        }

        // If any fairing ended up sharing the bottom-most liftoff stage with booster engines,
        // shift bottom booster/lower stages up by +1 so the fairing keeps its own intermediate stage.
        let has_fairing_on_liftoff = self.blueprint.parts.iter().any(|p| {
            catalog.part(&p.part_id).is_some_and(|d| d.is_fairing())
                && new_stages.get(&p.uid).copied() == Some(max_core_stage)
        });
        let has_engine_on_liftoff = self.blueprint.parts.iter().any(|p| {
            !radial_decouplers.contains(&p.uid)
                && !under_radial_decoupler.contains(&p.uid)
                && catalog.part(&p.part_id).is_some_and(|d| d.is_engine())
                && new_stages.get(&p.uid).copied() == Some(max_core_stage)
        });
        if has_fairing_on_liftoff && has_engine_on_liftoff {
            for p in &self.blueprint.parts {
                let is_fairing = catalog.part(&p.part_id).is_some_and(|d| d.is_fairing());
                if !is_fairing && new_stages.get(&p.uid).copied() == Some(max_core_stage) {
                    new_stages.insert(p.uid, max_core_stage + 1);
                }
            }
            max_core_stage += 1;
        }

        // Pass 2: place radial strap-on boosters cleanly in the staging sequence:
        // Radial booster engines & tanks ignite at liftoff alongside the bottom core stage
        // (`liftoff_stage = max_core_stage + 1`), and radial decouplers fire at `max_core_stage`
        // to jettison spent side boosters while the core continues burning!
        if !radial_decouplers.is_empty() {
            let booster_drop_stage = max_core_stage;
            let liftoff_stage = max_core_stage + 1;

            let radial_has_engines = self.blueprint.parts.iter().any(|p| {
                under_radial_decoupler.contains(&p.uid)
                    && catalog
                        .part(&p.part_id)
                        .map(|d| d.is_engine())
                        .unwrap_or(false)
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
        Some(fit_offset_to_scale(
            compute_snap_offset(parent_def, part_def, inst.attach_mode),
            inst.attach_mode,
            parent_inst,
            (part_def, inst.scale_for(part_def)),
            catalog,
        ))
    }

    // -------------------------------------------------------------------------
    // Procedural Tanks (Juno-style diameter & length scaling)
    // -------------------------------------------------------------------------

    /// Resize a tank (`radius 0.5..=2.0`, `height 0.4..=3.0`, clamped) as one atomic undo step.
    /// Neighbouring parts are re-seated flush and cached vessel metrics are invalidated.
    /// Returns `false` (with the reason in `status_message`) if nothing changed.
    pub fn set_part_tank_scale(
        &mut self,
        uid: u64,
        radius_scale: f64,
        height_scale: f64,
        catalog: &GameCatalog,
    ) -> bool {
        self.end_tank_scale_drag();
        let changed = self.drag_part_tank_scale(uid, radius_scale, height_scale, catalog);
        self.end_tank_scale_drag();
        changed
    }

    /// Live-slider variant of `set_part_tank_scale`: consecutive calls on the same tank coalesce
    /// into one undo step until `end_tank_scale_drag` (or any other edit) closes the gesture.
    pub fn drag_part_tank_scale(
        &mut self,
        uid: u64,
        radius_scale: f64,
        height_scale: f64,
        catalog: &GameCatalog,
    ) -> bool {
        let mut next = self.blueprint.clone();
        if !set_tank_scale(&mut next, uid, radius_scale, height_scale, catalog) {
            let def = self
                .blueprint
                .parts
                .iter()
                .find(|p| p.uid == uid)
                .and_then(|p| catalog.part(&p.part_id));
            self.status_message = match def {
                None => format!("Part #{uid} not found."),
                Some(d) if d.category != PartCategory::Tank => {
                    format!("{} is not a procedural tank.", d.name)
                }
                Some(d) => format!("{} #{uid} already has that size.", d.name),
            };
            return false;
        }

        // Tagged so a scale drag never merges with offset nudges of the same part.
        let gesture = Some(uid | TANK_SCALE_GESTURE_TAG);
        if self.last_nudge_uid != gesture {
            self.push_undo();
            self.last_nudge_uid = gesture;
        } else {
            self.dirty = true;
            self.redo_stack.clear();
            self.revision = self.revision.wrapping_add(1);
        }
        self.blueprint = next;
        if let Some(p) = self.blueprint.parts.iter().find(|p| p.uid == uid) {
            self.status_message = format!(
                "Tank #{uid}: diameter {:.2}×, length {:.2}×, volume {:.2}×.",
                p.effective_radius_scale(),
                p.effective_height_scale(),
                p.volume_scale()
            );
        }
        true
    }

    /// Close the current slider gesture so the next resize starts a new undo step.
    pub fn end_tank_scale_drag(&mut self) {
        self.last_nudge_uid = None;
    }

    /// `swap_part_type` for vessels with procedural tanks. The swap itself works in catalog (1:1)
    /// dimensions, so scales are lifted for its duration and restored within the same undo step.
    pub fn swap_part_type_keeping_scale(&mut self, new_part_id: &str, catalog: &GameCatalog) {
        let scaled: Vec<(u64, f64, f64)> = self
            .blueprint
            .parts
            .iter()
            .filter(|p| p.is_scaled())
            .map(|p| (p.uid, p.radius_scale, p.height_scale))
            .collect();
        if scaled.is_empty() {
            return self.swap_part_type(new_part_id, catalog);
        }

        let original = self.blueprint.clone();
        let undo_revision = self.revision;
        for &(uid, _, _) in &scaled {
            set_tank_scale(&mut self.blueprint, uid, 1.0, 1.0, catalog);
        }
        self.swap_part_type(new_part_id, catalog);
        if self.revision == undo_revision {
            self.blueprint = original; // swap was refused
            return;
        }
        if let Some((snapshot, _, _)) = self.undo_stack.last_mut() {
            *snapshot = original;
        }
        for (uid, radius_scale, height_scale) in scaled {
            set_tank_scale(&mut self.blueprint, uid, radius_scale, height_scale, catalog);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::{DVec3, Vec3};
    use sim_core::craft::compute_vessel_local_positions;
    use sim_data::AttachNodeKind::{Bottom, Top};
    use std::path::PathBuf;
    use std::sync::Arc;

    const BOOSTER: u64 = 7; // tank_rp1_large (r 0.9 m, h 6.2 m) in `orbital_starter`

    fn starter() -> (Arc<GameCatalog>, HangarState) {
        let data_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../data");
        let catalog = GameCatalog::load_from_dir(data_dir).expect("load catalog");
        let hangar = HangarState::new(&catalog);
        assert_eq!(hangar.blueprint.parts[6].part_id, "tank_rp1_large");
        (catalog, hangar)
    }

    fn part(h: &HangarState, uid: u64) -> &PartInstance {
        h.blueprint.parts.iter().find(|p| p.uid == uid).unwrap()
    }

    fn assert_flush(h: &HangarState, catalog: &GameCatalog) {
        let pos = compute_vessel_local_positions(&h.blueprint);
        for c in h.blueprint.parts.iter().filter(|c| c.parent_uid.is_some()) {
            let p = part(h, c.parent_uid.unwrap());
            let (pd, cd) = (catalog.part(&p.part_id).unwrap(), catalog.part(&c.part_id).unwrap());
            let (ps, cs) = (p.scale_for(pd), c.scale_for(cd));
            let rel: DVec3 = pos[&c.uid] - pos[&p.uid];
            let gap = match c.attach_mode {
                AttachMode::Top => {
                    rel.y - pd.stack_node_y(Top) * ps.height + cd.stack_node_y(Bottom) * cs.height
                }
                AttachMode::Bottom => {
                    rel.y - pd.stack_node_y(Bottom) * ps.height + cd.stack_node_y(Top) * cs.height
                }
                _ => {
                    let wall = ps.apply(pd.dimensions).outer_radius_at(rel.y);
                    rel.x.hypot(rel.z) - wall - cd.radial_mount_radius() * cs.radius
                }
            };
            assert!(gap.abs() < 1e-6, "#{} on #{}: gap {gap:.4} m", c.uid, p.uid);
        }
    }

    #[test]
    fn tank_scale_updates_metrics_and_undoes_atomically() {
        let (catalog, mut h) = starter();
        let mass0 = h.cached_vessel(&catalog).unwrap().mass_props;
        let before = h.blueprint.to_toml_string().unwrap();

        assert!(h.set_part_tank_scale(BOOSTER, 1.5, 2.0, &catalog));
        assert_flush(&h, &catalog);
        assert_eq!(part(&h, BOOSTER).volume_scale(), 4.5);
        let mass1 = h.cached_vessel(&catalog).unwrap().mass_props;
        assert!(mass1.propellant_mass_kg > 3.0 * mass0.propellant_mass_kg);

        let saved = sim_data::VesselBlueprint::from_toml_str(&h.blueprint.to_toml_string().unwrap());
        let tank = saved.unwrap().parts.into_iter().find(|p| p.uid == BOOSTER).unwrap();
        assert_eq!((tank.radius_scale, tank.height_scale), (1.5, 2.0));

        assert_eq!(h.undo_stack.len(), 1);
        h.undo();
        assert_eq!(h.blueprint.to_toml_string().unwrap(), before);
        let restored = h.cached_vessel(&catalog).unwrap().mass_props.total_mass_kg;
        assert!((restored - mass0.total_mass_kg).abs() < 1e-9);
        h.redo();
        assert_eq!(part(&h, BOOSTER).volume_scale(), 4.5);
    }

    #[test]
    fn tank_scale_rejects_non_tanks_without_touching_history() {
        let (catalog, mut h) = starter();
        for (uid, r, hs) in [(8, 1.5, 1.5), (999, 1.5, 1.5), (BOOSTER, 1.0, 1.0), (BOOSTER, f64::NAN, 1.0)] {
            assert!(!h.set_part_tank_scale(uid, r, hs, &catalog));
        }
        assert!(!h.can_undo() && !h.dirty);
        assert!(h.set_part_tank_scale(BOOSTER, 50.0, -3.0, &catalog));
        assert_eq!((part(&h, BOOSTER).radius_scale, part(&h, BOOSTER).height_scale), (2.0, 0.4));
    }

    #[test]
    fn slider_drag_coalesces_into_one_undo_step_per_gesture() {
        let (catalog, mut h) = starter();
        for i in 1..=20 {
            let rev = h.revision;
            assert!(h.drag_part_tank_scale(BOOSTER, 1.0 + 0.02 * i as f64, 1.0, &catalog));
            assert_ne!(h.revision, rev, "every drag frame must invalidate cached metrics");
        }
        h.end_tank_scale_drag();
        assert!(h.drag_part_tank_scale(BOOSTER, 1.4, 1.3, &catalog));
        assert!(h.nudge_part_offset(BOOSTER, [0.0, -0.2, 0.0], &catalog));
        assert_eq!(h.undo_stack.len(), 3, "diameter drag, length drag and nudge are separate steps");
        h.undo();
        h.undo();
        assert!((part(&h, BOOSTER).radius_scale - 1.4).abs() < 1e-9);
        assert_eq!(part(&h, BOOSTER).height_scale, 1.0);
        h.undo();
        assert!(!part(&h, BOOSTER).is_scaled());
    }

    #[test]
    fn snapping_and_picking_respect_scaled_tank() {
        let (catalog, mut h) = starter();
        h.selected_uid = Some(8);
        h.delete_selected_part();
        assert!(h.set_part_tank_scale(BOOSTER, 1.5, 2.0, &catalog));
        let y = compute_vessel_local_positions(&h.blueprint)[&BOOSTER].y as f32;

        // Open bottom node sits on the stretched end cap, and a snapped engine lands flush.
        let nodes = h.open_stack_nodes(&catalog);
        let node = nodes.iter().find(|n| n.0 == BOOSTER && n.1 == AttachMode::Bottom).unwrap().2;
        assert!((node.y - (y - 6.2)).abs() < 1e-4);
        let snap = h
            .compute_snap_target_from_ray(
                &catalog, "eng_kestrel_sl", 1, false, node + Vec3::Z * 20.0, Vec3::NEG_Z,
            )
            .expect("stack snap");
        assert!(snap.is_stack_node && snap.parent_uid == BOOSTER);
        h.attach_at_snap("eng_kestrel_sl", &snap, &catalog);
        assert_flush(&h, &catalog);

        // 5 m below centre and 1.2 m off-axis: outside the catalog tank, inside the scaled one.
        let ray = (Vec3::new(1.2, y - 5.0, 20.0), Vec3::NEG_Z);
        assert_eq!(h.pick_part_from_ray(&catalog, ray.0, ray.1), Some(BOOSTER));
        let snap = h
            .compute_snap_target_from_ray(&catalog, "landing_leg_lt1", 4, false, ray.0, ray.1)
            .expect("radial snap");
        assert_eq!(snap.parent_uid, BOOSTER);
        assert!((snap.local_offset[0] - 1.35).abs() < 1e-6);
        assert!((snap.local_offset[1] + 5.0).abs() < 1e-3);
        assert_eq!(h.pick_part_from_ray(&catalog, Vec3::new(1.5, y + 3.0, 20.0), ray.1), None);
    }

    #[test]
    fn attach_duplicate_swap_and_reset_stay_flush_on_scaled_tanks() {
        let (catalog, mut h) = starter();
        h.selected_uid = Some(8);
        h.delete_selected_part();
        h.selected_uid = Some(9);
        h.delete_selected_part();
        assert!(h.set_part_tank_scale(BOOSTER, 1.3, 1.7, &catalog));

        h.selected_uid = Some(BOOSTER);
        h.duplicate_selected(&catalog);
        let clone = h.selected_uid.unwrap();
        assert_eq!(part(&h, clone).radius_scale, 1.3);
        assert_eq!(part(&h, clone).parent_uid, Some(BOOSTER));
        assert_flush(&h, &catalog);

        h.attach_mode = AttachMode::Bottom;
        h.attach_part("eng_kestrel_sl", &catalog);
        let engine = h.selected_uid.unwrap();
        h.selected_uid = Some(clone);
        h.attach_part("fin_delta", &catalog);
        assert_flush(&h, &catalog);

        assert!(h.nudge_part_offset(engine, [0.4, -0.6, 0.0], &catalog));
        assert!(h.reset_part_offset(engine, &catalog));
        assert_flush(&h, &catalog);

        // Swap the middle tank: its scaled neighbours, own scale and a single undo step all hold.
        let before = h.blueprint.to_toml_string().unwrap();
        let undo_len = h.undo_stack.len();
        h.selected_uid = Some(clone);
        h.swap_part_type_keeping_scale("tank_methalox_heavy", &catalog);
        assert_eq!(part(&h, clone).part_id, "tank_methalox_heavy");
        assert_eq!((part(&h, clone).radius_scale, part(&h, clone).height_scale), (1.3, 1.7));
        assert_flush(&h, &catalog);
        assert_eq!(h.undo_stack.len(), undo_len + 1);
        h.undo();
        assert_eq!(h.blueprint.to_toml_string().unwrap(), before);

        h.selected_uid = Some(clone);
        h.swap_part_type_keeping_scale("no_such_part", &catalog);
        assert_eq!(h.blueprint.to_toml_string().unwrap(), before, "refused swap must be a no-op");
    }

    #[test]
    fn regrabbed_scaled_tank_snaps_back_flush() {
        let (catalog, mut h) = starter();
        assert!(h.set_part_tank_scale(4, 1.2, 1.5, &catalog));
        assert!(h.set_part_tank_scale(BOOSTER, 1.5, 2.0, &catalog));
        let home = h.blueprint.clone();
        let subtree = h.grab_subtree(BOOSTER, &catalog).expect("grab booster");
        let nodes = h.open_stack_nodes(&catalog);
        let node = nodes.iter().find(|n| n.0 == 6 && n.1 == AttachMode::Bottom).unwrap().2;
        let origin = node + Vec3::Z * 20.0;
        let snap = h
            .compute_snap_target_from_ray(&catalog, "tank_rp1_large", 1, false, origin, Vec3::NEG_Z)
            .expect("snap below decoupler");
        assert!(h.place_subtree_at_snap(&subtree, &snap, &catalog));
        assert_flush(&h, &catalog);
        let (a, b) = (compute_vessel_local_positions(&home), compute_vessel_local_positions(&h.blueprint));
        assert!(a.iter().all(|(uid, p)| (b[uid] - *p).length() < 1e-6));
    }
}
