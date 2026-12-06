use super::snapping::compute_snap_offset;
use super::{sanitize_symmetry, HangarState, MAX_OFFSET_NUDGE_M};
use sim_data::{AttachMode, GameCatalog, PartCategory, PartInstance, PartModule};
use std::collections::{HashMap, HashSet};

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
        Some(compute_snap_offset(parent_def, part_def, inst.attach_mode))
    }
}
