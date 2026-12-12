use super::{
    build_display_stages, EngineerTab, OrbitalSimApp, BEZEL_DARK, BEZEL_LIGHT, KSP_AMBER, KSP_CYAN,
    KSP_GREEN, KSP_ORANGE_BRIGHT, KSP_RED, PANEL_BG, SYMMETRY_CYCLE, TEXT_BRIGHT, TEXT_MUTED,
    TILE_BG,
};
use crate::hangar::CheckSeverity;
use crate::ksp_ui::{
    draw_ksp_staging_column, draw_part_action_window, draw_part_thumbnail, draw_vab_bottom_dock,
    PawAction, StagingAction,
};
use eframe::egui;
use egui::{Align2, Color32, CornerRadius, Pos2, Rect, Stroke, Vec2};
use sim_audio::SoundEvent;
use sim_core::CareerMode;

impl OrbitalSimApp {
    pub(super) fn cycle_symmetry(&mut self, forward: bool) {
        let idx = SYMMETRY_CYCLE
            .iter()
            .position(|&s| s == self.hangar.symmetry_count)
            .unwrap_or(0);
        let len = SYMMETRY_CYCLE.len();
        let next = if forward {
            (idx + 1) % len
        } else {
            (idx + len - 1) % len
        };
        self.hangar.symmetry_count = SYMMETRY_CYCLE[next];
        self.hangar.workshop.mirror = false;
        self.vab_pick_cache = None;
        self.audio.trigger(SoundEvent::UiClick);
    }

    pub(super) fn reorder_vab_stage(&mut self, stage_idx: u32, delta: i32) {
        self.hangar.swap_stage(stage_idx, delta);
        self.audio.trigger(SoundEvent::UiClick);
    }

    pub(super) fn select_first_part_in_stage(&mut self, stage_idx: u32) {
        if let Some(p) = self
            .hangar
            .blueprint
            .parts
            .iter()
            .find(|p| p.stage_index == stage_idx)
        {
            self.hangar.selected_uid = Some(p.uid);
            self.audio.trigger(SoundEvent::UiClick);
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn handle_vab_keyboard(
        &mut self,
        esc_pressed: bool,
        x_pressed: bool,
        c_pressed: bool,
        shift_held: bool,
        _alt_held: bool,
        undo_pressed: bool,
        redo_pressed: bool,
        del_pressed: bool,
        vab_rot_keys: (bool, bool, bool, bool, bool, bool, bool),
    ) {
        let holding = self.dragging_part_id.is_some() || self.dragging_subtree.is_some();
        if holding {
            let (w_p, s_p, q_p, e_p, a_p, d_p, reset_p) = vab_rot_keys;
            let step = if shift_held || self.hangar.workshop.fine_rotation {
                5.0
            } else if self.angle_snap {
                15.0
            } else {
                1.0
            };
            let mut rotated = false;
            if w_p {
                self.hangar.rotate_held_axis(0, step);
                rotated = true;
            }
            if s_p {
                self.hangar.rotate_held_axis(0, -step);
                rotated = true;
            }
            if q_p {
                self.hangar.rotate_held_axis(1, step);
                rotated = true;
            }
            if e_p {
                self.hangar.rotate_held_axis(1, -step);
                rotated = true;
            }
            if a_p {
                self.hangar.rotate_held_axis(2, step);
                rotated = true;
            }
            if d_p {
                self.hangar.rotate_held_axis(2, -step);
                rotated = true;
            }
            if reset_p {
                self.hangar.reset_held_rotation();
                rotated = true;
            }
            if rotated {
                self.vab_pick_cache = None;
                self.audio.trigger(SoundEvent::UiClick);
            }
        }

        if self.hangar.workshop.drag.is_some() {
            if esc_pressed || undo_pressed {
                self.hangar.end_gizmo(true);
                self.vab_pick_cache = None;
            }
            return;
        }
        if esc_pressed {
            if let Some(sub) = self.dragging_subtree.take() {
                self.hangar.cancel_subtree_grab(sub);
                self.hangar.reset_held_rotation();
                self.current_snap = None;
                self.vab_pick_cache = None;
                self.audio.trigger(SoundEvent::UiClick);
            } else if self.dragging_part_id.is_some() {
                self.dragging_part_id = None;
                self.hangar.reset_held_rotation();
                self.current_snap = None;
                self.vab_pick_cache = None;
                self.audio.trigger(SoundEvent::UiClick);
            } else if self.hangar.workshop.tool != crate::hangar::BuildTool::Place {
                self.hangar.workshop.tool = crate::hangar::BuildTool::Place;
            } else if self.paw_anchor.take().is_some()
                || std::mem::replace(&mut self.engineer_open, false)
                || std::mem::replace(&mut self.show_subassemblies, false)
                || std::mem::replace(&mut self.show_career_drawer, false)
            {
                self.audio.trigger(SoundEvent::UiClick);
            }
        }
        if x_pressed {
            self.cycle_symmetry(!shift_held);
        }
        if c_pressed {
            self.angle_snap = !self.angle_snap;
            self.vab_pick_cache = None;
            self.audio.trigger(SoundEvent::UiClick);
        }
        if undo_pressed && self.hangar.can_undo() {
            if let Some(sub) = self.dragging_subtree.take() {
                self.hangar.cancel_subtree_grab(sub);
            }
            self.hangar.reset_held_rotation();
            self.hangar.undo();
            self.paw_anchor = None;
            self.vab_pick_cache = None;
            self.audio.trigger(SoundEvent::UiClick);
        } else if redo_pressed && self.hangar.can_redo() {
            if let Some(sub) = self.dragging_subtree.take() {
                self.hangar.cancel_subtree_grab(sub);
            }
            self.hangar.reset_held_rotation();
            self.hangar.redo();
            self.paw_anchor = None;
            self.vab_pick_cache = None;
            self.audio.trigger(SoundEvent::UiClick);
        } else if del_pressed {
            if let Some(sub) = self.dragging_subtree.take() {
                self.hangar.discard_subtree(sub);
                self.hangar.reset_held_rotation();
                self.current_snap = None;
                self.vab_pick_cache = None;
                self.audio.trigger(SoundEvent::DetachPart);
            } else if let Some(pid) = self.hovered_parked_id.take() {
                self.hangar.delete_parked_subtree(pid);
                self.vab_pick_cache = None;
                self.audio.trigger(SoundEvent::DetachPart);
            } else if self.dragging_part_id.is_some() {
                self.dragging_part_id = None;
                self.hangar.reset_held_rotation();
                self.current_snap = None;
                self.vab_pick_cache = None;
                self.audio.trigger(SoundEvent::DetachPart);
            } else {
                let before = self.hangar.blueprint.parts.len();
                self.hangar.delete_selected_part();
                if self.hangar.blueprint.parts.len() < before {
                    self.paw_anchor = None;
                    self.vab_pick_cache = None;
                    self.audio.trigger(SoundEvent::DetachPart);
                }
            }
        }
    }

    /// Catalog categories are presentation-only. Existing saves keep their original part IDs.
    pub(super) fn draw_vab_left_palette(&mut self, ctx: &egui::Context) {
        use crate::hangar::{BuildTool, Fit, Shelf, Workshop};
        use egui::RichText;
        let mut picked = None;
        let mut favorite = None;
        let holding = self.dragging_subtree.is_some() || self.dragging_part_id.is_some();
        let mut trash = false;
        let mut tool = self.hangar.workshop.tool;
        let panel = egui::Frame::new()
            .fill(PANEL_BG)
            .stroke(Stroke::new(1.0_f32, BEZEL_DARK))
            .inner_margin(egui::Margin::same(6));
        egui::SidePanel::left("ksp_vab_palette")
            .exact_width(256.0)
            .resizable(false)
            .frame(panel)
            .show(ctx, |ui| {
                ui.spacing_mut().item_spacing = Vec2::new(3.0, 4.0);
                let line = |s: &str| RichText::new(s).strong().size(11.0);
                ui.horizontal(|ui| {
                    for (mode, label, hint) in [
                        (BuildTool::Place, "Place", "Attach or detach an assembly"),
                        (
                            BuildTool::Move,
                            "Move",
                            "Select a part and drag a colored axis",
                        ),
                        (
                            BuildTool::Rotate,
                            "Rotate",
                            "Select a part and drag a colored ring",
                        ),
                        (BuildTool::Root, "Root", "Click the new root of the vessel"),
                    ] {
                        if ui
                            .selectable_label(tool == mode, line(label))
                            .on_hover_text(hint)
                            .clicked()
                        {
                            tool = mode;
                        }
                    }
                });
                ui.horizontal(|ui| {
                    let w = &mut self.hangar.workshop;
                    for (text, angle, fine) in [
                        ("5°", true, true),
                        ("15°", true, false),
                        ("Free", false, false),
                    ] {
                        if ui
                            .selectable_label(
                                self.angle_snap == angle && (!angle || fine == w.fine_rotation),
                                line(text),
                            )
                            .on_hover_text("Rotation and surface snap • Shift for fine adjustment")
                            .clicked()
                        {
                            self.angle_snap = angle;
                            w.fine_rotation = fine;
                            self.vab_pick_cache = None;
                        }
                    }
                    ui.separator();
                    if ui
                        .selectable_label(w.mirror, line("Mirror"))
                        .on_hover_text("Reflect new radial assemblies across the parent’s YZ plane")
                        .clicked()
                    {
                        w.mirror = !w.mirror;
                        if w.mirror {
                            self.hangar.symmetry_count = 1;
                        }
                        self.vab_pick_cache = None;
                    }
                });
                ui.separator();
                if holding {
                    trash = ui
                        .add_sized(
                            [ui.available_width(), 25.0],
                            egui::Button::new(line("Discard held assembly   [Del]").color(KSP_RED)),
                        )
                        .clicked();
                }
                ui.horizontal(|ui| {
                    ui.add(
                        egui::TextEdit::singleline(&mut self.hangar.search_query)
                            .desired_width(209.0)
                            .hint_text("Search parts…"),
                    );
                    if ui
                        .small_button("×")
                        .on_hover_text("Clear search and filters")
                        .clicked()
                    {
                        self.hangar.search_query.clear();
                        self.hangar.workshop.fit = Fit::Any;
                        self.hangar.workshop.diameter = 0;
                    }
                });
                ui.horizontal(|ui| {
                    for (cat, label) in [
                        (Shelf::All, "All parts"),
                        (Shelf::Starred, "★ Saved"),
                        (Shelf::Recent, "Recent"),
                    ] {
                        if ui
                            .selectable_label(self.hangar.workshop.shelf == cat, line(label))
                            .clicked()
                        {
                            self.hangar.workshop.shelf = cat;
                            self.hangar.search_query.clear();
                        }
                    }
                });
                ui.horizontal(|ui| {
                    ui.label(RichText::new("Ø").small().color(TEXT_MUTED));
                    for (index, label) in ["All", "0.625", "1.25", "2.5", "3.75"].iter().enumerate()
                    {
                        ui.selectable_value(&mut self.hangar.workshop.diameter, index, line(label))
                            .on_hover_text(if index == 0 {
                                String::from("Any diameter")
                            } else {
                                format!("Nearest diameter class: {} m", Workshop::SIZES[index])
                            });
                    }
                });
                ui.horizontal(|ui| {
                    for (fit, text) in [
                        (Fit::Any, "Any"),
                        (Fit::Radial, "Radial"),
                        (Fit::Selected, "Fits selected"),
                    ] {
                        ui.selectable_value(&mut self.hangar.workshop.fit, fit, line(text))
                            .on_hover_text(
                                "Match free sockets by diameter class, or attach to a side wall",
                            );
                    }
                });
                ui.separator();
                let which = self.hangar.workshop.shelf;
                let name = match which {
                    Shelf::Starred => "Saved",
                    Shelf::Recent => "Recent",
                    _ if !self.hangar.search_query.trim().is_empty() => "Search results",
                    _ => Shelf::GROUPS
                        .iter()
                        .find(|r| r.0 == which)
                        .map_or("All parts", |r| r.2),
                };
                let parts = self.hangar.workshop_parts(&self.catalog);
                ui.horizontal(|ui| {
                    ui.label(RichText::new(name).size(12.0).color(KSP_CYAN).strong());
                    ui.label(
                        RichText::new(format!("({})", parts.len()))
                            .small()
                            .color(TEXT_MUTED),
                    );
                });
                let height = ui.available_height().max(86.0);
                ui.horizontal_top(|ui| {
                    ui.vertical(|ui| {
                        ui.set_width(40.0);
                        egui::ScrollArea::vertical()
                            .id_salt("studio_shelves")
                            .max_height(height)
                            .scroll_bar_visibility(
                                egui::scroll_area::ScrollBarVisibility::AlwaysHidden,
                            )
                            .show(ui, |ui| {
                                for (group, tag, description) in Shelf::GROUPS {
                                    let active = self.hangar.workshop.shelf == group
                                        && self.hangar.search_query.trim().is_empty();
                                    let bg = if active {
                                        Color32::from_rgb(44, 76, 92)
                                    } else {
                                        TILE_BG
                                    };
                                    let color = if active { KSP_CYAN } else { TEXT_MUTED };
                                    let btn = egui::Button::new(
                                        RichText::new(tag)
                                            .monospace()
                                            .size(10.0)
                                            .strong()
                                            .color(color),
                                    )
                                    .fill(bg);
                                    if ui
                                        .add_sized([39.0, 29.0], btn)
                                        .on_hover_text(description)
                                        .clicked()
                                    {
                                        self.hangar.workshop.shelf = group;
                                        self.hangar.search_query.clear();
                                    }
                                }
                            });
                    });
                    ui.vertical(|ui| {
                        ui.set_width(196.0);
                        egui::ScrollArea::vertical()
                            .id_salt(("studio_grid", which as u8))
                            .max_height(height)
                            .auto_shrink([false, false])
                            .show(ui, |ui| {
                                if parts.is_empty() {
                                    ui.label(
                                        RichText::new(if which == Shelf::Starred {
                                            "Right click a part to save it here."
                                        } else if which == Shelf::Recent {
                                            "Pick a part to see it here."
                                        } else {
                                            "No matching parts. Try clearing filters."
                                        })
                                        .small()
                                        .color(TEXT_MUTED),
                                    );
                                }
                                for row in parts.chunks(3) {
                                    ui.horizontal(|ui| {
                                        for &def in row {
                                            let enabled = self.career.mode != CareerMode::Career
                                                || self.career.is_part_unlocked(&def.id);
                                            let active =
                                                self.dragging_part_id.as_ref() == Some(&def.id);
                                            let marked =
                                                self.hangar.workshop.starred.contains(&def.id);
                                            let r = ui
                                                .add_enabled_ui(enabled, |ui| {
                                                    draw_part_thumbnail(
                                                        ui,
                                                        def,
                                                        60.0,
                                                        active,
                                                        self.catalog.revision,
                                                        marked,
                                                    )
                                                    .on_disabled_hover_text(
                                                        "Unlock in Tech Tree (SCI)",
                                                    )
                                                })
                                                .inner;
                                            if r.clicked() {
                                                picked = Some(def.id.clone());
                                            }
                                            if r.secondary_clicked() {
                                                favorite = Some(def.id.clone());
                                            }
                                        }
                                    });
                                }
                            });
                    });
                });
            });
        if tool != self.hangar.workshop.tool {
            self.hangar.end_gizmo(true);
            if let Some(sub) = self.dragging_subtree.take() {
                self.hangar.cancel_subtree_grab(sub);
            }
            self.dragging_part_id = None;
            self.hangar.reset_held_rotation();
            self.current_snap = None;
            self.paw_anchor = None;
            self.hangar.workshop.tool = tool;
            self.vab_pick_cache = None;
        }
        let save = favorite.is_some() || picked.is_some();
        if let Some(pid) = favorite {
            let ids = &mut self.hangar.workshop.starred;
            if !ids.remove(&pid) {
                ids.insert(pid);
            }
        }
        if let Some(pid) = picked {
            if let Some(sub) = self.dragging_subtree.take() {
                self.hangar.cancel_subtree_grab(sub);
            }
            self.hangar.workshop.tool = BuildTool::Place;
            self.hangar.reset_held_rotation();
            if self.dragging_part_id.as_ref() == Some(&pid) {
                self.dragging_part_id = None;
            } else {
                self.hangar.workshop.remember(&pid);
                self.dragging_part_id = Some(pid);
                self.paw_anchor = None;
            }
            self.current_snap = None;
            self.vab_pick_cache = None;
            self.audio.trigger(SoundEvent::UiClick);
        }
        if save {
            if let Err(e) = self.hangar.workshop.save(&self.data_dir) {
                self.toast_message = format!("Cannot save shelf: {e}");
            }
        }
        if trash {
            if let Some(sub) = self.dragging_subtree.take() {
                self.hangar.discard_subtree(sub);
            }
            self.dragging_part_id = None;
            self.hangar.reset_held_rotation();
            self.current_snap = None;
            self.vab_pick_cache = None;
            self.audio.trigger(SoundEvent::DetachPart);
        }
    }

    /// VAB overlays: right staging column, bottom dock, floating Engineer's Report, placement hint & PAW.
    pub(super) fn draw_vab_overlays(&mut self, ctx: &egui::Context, viewport_rect: Rect) {
        let g_surf = self
            .catalog
            .body(&self.hangar.blueprint.target_body_id)
            .or_else(|| self.catalog.home_body())
            .map(|b| b.surface_gravity_m_s2())
            .unwrap_or(9.81);
        // P0-4: Refresh cached staging analysis & engineering checks only when blueprint/catalog changed!
        self.hangar.ensure_analysis_cache(&self.catalog, g_surf);
        let (dv_ref, checks_slice, _) = self
            .hangar
            .cached_analysis_ref()
            .expect("analysis cache populated");
        let err_count = checks_slice
            .iter()
            .filter(|c| c.severity == CheckSeverity::Error)
            .count();
        let warn_count = checks_slice
            .iter()
            .filter(|c| c.severity == CheckSeverity::Warn)
            .count();
        let pad_twr = dv_ref.stages.first().map(|s| s.twr_sl).unwrap_or(0.0);
        let wet_mass_t = dv_ref.total_wet_mass_kg / 1000.0;
        let total_dv_vac = dv_ref.total_dv_vac_m_s;
        let display_stages = build_display_stages(&self.hangar.blueprint.parts, &dv_ref.stages);
        let top_active_stage = self.hangar.blueprint.max_stage();

        // 1. Right Edge: Slim KSP 1 Orange Staging Column (~118 px) + compact "Auto" button
        let mut staging_action: Option<StagingAction> = None;
        let mut auto_stage_clicked = false;
        egui::Area::new(egui::Id::new("ksp_vab_staging_col"))
            .anchor(Align2::RIGHT_TOP, Vec2::new(-8.0, 44.0))
            .show(ctx, |ui| {
                ui.vertical(|ui| {
                    ui.set_width(118.0);
                    ui.spacing_mut().item_spacing = Vec2::new(0.0, 4.0);
                    ui.horizontal(|ui| {
                        ui.label(
                            egui::RichText::new("STAGING")
                                .monospace()
                                .strong()
                                .size(10.0)
                                .color(KSP_ORANGE_BRIGHT),
                        );
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if ui
                                .small_button("Auto")
                                .on_hover_text(
                                    "Auto-assign KSP staging across decouplers & boosters",
                                )
                                .clicked()
                            {
                                auto_stage_clicked = true;
                            }
                        });
                    });
                    egui::ScrollArea::vertical()
                        .id_salt("vab_stage_scroll")
                        .max_height((viewport_rect.height() - 40.0).max(160.0))
                        .show(ui, |ui| {
                            staging_action = draw_ksp_staging_column(
                                ui,
                                &display_stages,
                                top_active_stage,
                                1.0,
                                true,
                            );
                        });
                });
            });

        if auto_stage_clicked {
            self.hangar.auto_stage(&self.catalog);
            self.audio.trigger(SoundEvent::UiClick);
        }
        if let Some(act) = staging_action {
            match act {
                StagingAction::MoveUp(s) => {
                    if s > 0 {
                        self.reorder_vab_stage(s, -1);
                    }
                }
                StagingAction::MoveDown(s) => self.reorder_vab_stage(s, 1),
                StagingAction::SelectStage(s) => self.select_first_part_in_stage(s),
                StagingAction::TriggerStage => {}
            }
        }

        // 2. Bottom-Left Dock
        let dock_pos = Pos2::new(
            viewport_rect.left() + 10.0,
            (viewport_rect.bottom() - 52.0).max(48.0),
        );
        egui::Area::new(egui::Id::new("ksp_vab_bottom_dock"))
            .fixed_pos(dock_pos)
            .show(ctx, |ui| {
                let prev_sym = self.hangar.symmetry_count;
                let prev_snap = self.angle_snap;
                let prev_com = self.show_com;
                let prev_cop = self.show_cop;
                let prev_eng = self.engineer_open;
                draw_vab_bottom_dock(
                    ui,
                    &mut self.hangar.symmetry_count,
                    &mut self.angle_snap,
                    &mut self.show_com,
                    &mut self.show_cop,
                    total_dv_vac,
                    pad_twr,
                    wet_mass_t,
                    err_count,
                    warn_count,
                    &mut self.engineer_open,
                );
                if self.hangar.symmetry_count != prev_sym {
                    self.hangar.workshop.mirror = false;
                }
                if self.hangar.symmetry_count != prev_sym
                    || self.angle_snap != prev_snap
                    || self.show_com != prev_com
                    || self.show_cop != prev_cop
                    || self.engineer_open != prev_eng
                {
                    self.hangar.show_com_cop = self.show_com || self.show_cop;
                    self.vab_pick_cache = None;
                    self.audio.trigger(SoundEvent::UiClick);
                }
            });

        // 3. Floating Engineer's Report popover & Subassemblies drawer
        if self.engineer_open {
            self.draw_engineer_popover(ctx, viewport_rect, dock_pos, g_surf);
        }
        if self.show_subassemblies {
            self.draw_subassemblies_window(ctx);
        }

        if let Err(e) = self
            .hangar
            .save_draft(self.dragging_subtree.as_ref(), false)
        {
            self.toast_message = e;
        }
        // 4. Placement hint pill while holding a new part or detached subtree
        self.draw_vab_placing_hint(ctx, viewport_rect);

        // 5. Right-Click Floating Part Action Window (PAW)
        if let Some(anchor) = self.paw_anchor {
            match draw_part_action_window(
                ctx,
                anchor,
                &mut self.hangar,
                &self.catalog,
                &self.career,
            ) {
                PawAction::None => {}
                PawAction::Changed | PawAction::Duplicated => {
                    self.vab_pick_cache = None;
                    self.audio.trigger(SoundEvent::UiClick);
                }
                PawAction::GrabSubtree => {
                    if let Some(sel_uid) = self.hangar.selected_uid {
                        if let Some(sub) = self.hangar.grab_subtree(sel_uid, &self.catalog) {
                            self.dragging_part_id = None;
                            self.dragging_subtree = Some(sub);
                            self.current_snap = None;
                            self.paw_anchor = None;
                            self.vab_pick_cache = None;
                            self.audio.trigger(SoundEvent::DetachPart);
                        }
                    }
                }
                PawAction::ReRoot => {
                    if let Some(sel_uid) = self.hangar.selected_uid {
                        if self.hangar.reroot_to_part(sel_uid, &self.catalog) {
                            self.paw_anchor = None;
                            self.vab_pick_cache = None;
                            self.toast_message = "Re-Rooted vessel to selected part!".into();
                            self.audio.trigger(SoundEvent::AttachPart);
                        } else {
                            self.audio.trigger(SoundEvent::WarningBeep);
                        }
                    }
                }
                PawAction::Deleted => {
                    self.paw_anchor = None;
                    self.vab_pick_cache = None;
                    self.audio.trigger(SoundEvent::DetachPart);
                }
                PawAction::Closed => {
                    self.paw_anchor = None;
                    self.audio.trigger(SoundEvent::UiClick);
                }
            }
        }
    }

    fn draw_engineer_popover(
        &mut self,
        ctx: &egui::Context,
        viewport_rect: Rect,
        dock_pos: Pos2,
        g_surf: f64,
    ) {
        let pop_w = 320.0;
        let pop_h = 310.0;
        let pop_pos = Pos2::new(
            (viewport_rect.left() + 10.0)
                .min((viewport_rect.right() - pop_w - 134.0).max(viewport_rect.left() + 10.0)),
            (dock_pos.y - pop_h - 8.0).max(44.0),
        );
        let mut select_uid = None;
        let mut close_clicked = false;
        let mut tab = self.engineer_tab;

        egui::Area::new(egui::Id::new("ksp_vab_engineer_popover"))
            .fixed_pos(pop_pos)
            .order(egui::Order::Foreground)
            .show(ctx, |ui| {
                egui::Frame::new()
                    .fill(PANEL_BG)
                    .stroke(Stroke::new(1.2_f32, BEZEL_LIGHT))
                    .corner_radius(CornerRadius::same(7))
                    .inner_margin(egui::Margin::same(8))
                    .show(ui, |ui| {
                        ui.set_width(pop_w - 16.0);
                        ui.horizontal(|ui| {
                            ui.strong(
                                egui::RichText::new("Engineer's Report").color(KSP_ORANGE_BRIGHT),
                            );
                            ui.separator();
                            ui.selectable_value(&mut tab, EngineerTab::Checklist, "Checks");
                            ui.selectable_value(&mut tab, EngineerTab::Stages, "Stages");
                            ui.selectable_value(&mut tab, EngineerTab::Tree, "Tree");
                            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                if ui.small_button("×").clicked() {
                                    close_clicked = true;
                                }
                            });
                        });
                        ui.separator();

                        self.hangar.ensure_analysis_cache(&self.catalog, g_surf);
                        let (dv, checks, _) = self
                            .hangar
                            .cached_analysis_ref()
                            .expect("analysis cache populated");
                        egui::ScrollArea::vertical()
                            .id_salt("vab_eng_popover_scroll")
                            .max_height(pop_h - 54.0)
                            .show(ui, |ui| match tab {
                                EngineerTab::Checklist => {
                                    for chk in checks {
                                        let (badge, col) = match chk.severity {
                                            CheckSeverity::Ok => ("OK  ", KSP_GREEN),
                                            CheckSeverity::Info => ("INFO", KSP_CYAN),
                                            CheckSeverity::Warn => ("WARN", KSP_AMBER),
                                            CheckSeverity::Error => ("ERR ", KSP_RED),
                                        };
                                        ui.horizontal_wrapped(|ui| {
                                            ui.monospace(
                                                egui::RichText::new(badge).strong().color(col),
                                            );
                                            ui.label(
                                                egui::RichText::new(&chk.title)
                                                    .small()
                                                    .color(TEXT_BRIGHT),
                                            )
                                            .on_hover_text(&chk.detail);
                                        });
                                    }
                                }
                                EngineerTab::Stages => {
                                    ui.monospace(format!(
                                        "Vac Δv: {:6.0} m/s  |  SL Δv: {:6.0} m/s\nWet: {:6.2} t | Dry: {:5.2} t | Prop: {:5.2} t",
                                        dv.total_dv_vac_m_s,
                                        dv.total_dv_sl_m_s,
                                        dv.total_wet_mass_kg / 1000.0,
                                        dv.total_dry_mass_kg / 1000.0,
                                        dv.total_propellant_kg / 1000.0,
                                    ));
                                    ui.separator();
                                    ui.monospace(
                                        egui::RichText::new("STG  Δv(vac)  TWR(SL/V)   BURN")
                                            .small()
                                            .color(TEXT_MUTED),
                                    );
                                    for st in &dv.stages {
                                        let col = if st.twr_sl >= 1.15 {
                                            KSP_GREEN
                                        } else if st.twr_vac >= 0.65 {
                                            KSP_AMBER
                                        } else {
                                            KSP_RED
                                        };
                                        ui.label(
                                            egui::RichText::new(format!(
                                                "S{:<2} {:6.0}m/s {:4.2}/{:4.2} {:5.0}s",
                                                st.stage_index,
                                                st.dv_vac_m_s,
                                                st.twr_sl,
                                                st.twr_vac,
                                                st.burn_time_s
                                            ))
                                            .monospace()
                                            .small()
                                            .color(col),
                                        );
                                    }
                                }
                                EngineerTab::Tree => {
                                    let tree = self.hangar.part_tree_order();
                                    for (uid, depth) in tree {
                                        if let Some(inst) = self
                                            .hangar
                                            .blueprint
                                            .parts
                                            .iter()
                                            .find(|p| p.uid == uid)
                                        {
                                            let name = self
                                                .catalog
                                                .part(&inst.part_id)
                                                .map(|d| d.name.as_str())
                                                .unwrap_or(&inst.part_id);
                                            let indent = "  ".repeat(depth.min(6));
                                            let sym = if inst.symmetry_count > 1 {
                                                format!(" ({}×)", inst.symmetry_count)
                                            } else {
                                                String::new()
                                            };
                                            let selected = self.hangar.selected_uid == Some(uid);
                                            if ui
                                                .selectable_label(
                                                    selected,
                                                    format!(
                                                        "{indent}#{uid} {name}{sym} [S{}]",
                                                        inst.stage_index
                                                    ),
                                                )
                                                .clicked()
                                            {
                                                select_uid = Some(uid);
                                            }
                                        }
                                    }
                                }
                            });
                    });
            });

        self.engineer_tab = tab;
        if close_clicked {
            self.engineer_open = false;
        }
        if let Some(u) = select_uid {
            self.hangar.selected_uid = Some(u);
            self.audio.trigger(SoundEvent::UiClick);
        }
    }

    fn draw_vab_placing_hint(&self, ctx: &egui::Context, viewport_rect: Rect) {
        let held_label: Option<(String, bool)> = if let Some(ref sub) = self.dragging_subtree {
            let name = self
                .catalog
                .part(&sub.root_part_id)
                .map(|d| d.name.as_str())
                .unwrap_or(sub.root_part_id.as_str());
            Some((
                format!("Moving Subtree: {name} ({} parts)", sub.parts.len()),
                true,
            ))
        } else if let Some(ref pid) = self.dragging_part_id {
            let name = self
                .catalog
                .part(pid)
                .map(|d| d.name.as_str())
                .unwrap_or(pid.as_str());
            Some((format!("Placing: {name}"), false))
        } else {
            None
        };

        if let Some((prefix, is_subtree)) = held_label {
            let snap_status = match &self.current_snap {
                Some(s) if s.is_stack_node => "SNAP: Stack Node",
                Some(s) if s.symmetry_count > 1 => "SNAP: Radial Surface",
                Some(_) => "SNAP: Surface",
                None => "Aim at a socket or click to park",
            };
            let [rx, ry, rz] = self.hangar.held_rotation_deg;
            let tail = if is_subtree {
                "[WASD/QE] Rotate · [Space/R] Reset · [Del] Discard · [RMB/Esc] Cancel"
            } else {
                "[WASD/QE] Rotate · [Space/R] Reset · [X] Sym · [C] Snap · [RMB/Esc] Cancel"
            };
            let symmetry = match &self.current_snap {
                Some(s) if s.is_stack_node => format!("{}×",s.symmetry_count),
                _ if self.hangar.workshop.mirror => "Mirror".to_owned(),
                _ => format!("{}×", self.hangar.symmetry_count),
            };
            let hint_text = format!(
                "{prefix} · {snap_status} · {symmetry}\n{tail} · {rx:+.0}/{ry:+.0}/{rz:+.0}°"
            );
            let center_x = viewport_rect.center().x;
            let accent = if self.current_snap.is_some() {
                KSP_GREEN
            } else {
                KSP_AMBER
            };
            egui::Area::new(egui::Id::new("ksp_vab_placing_hint"))
                .fixed_pos(Pos2::new(
                    (center_x - 300.0).max(viewport_rect.left() + 8.0),
                    44.0,
                ))
                .interactable(false)
                .show(ctx, |ui| {
                    egui::Frame::new()
                        .fill(Color32::from_rgba_unmultiplied(16, 20, 28, 224))
                        .stroke(Stroke::new(1.2_f32, accent))
                        .corner_radius(CornerRadius::same(12))
                        .inner_margin(egui::Margin::symmetric(12, 4))
                        .show(ui, |ui| {
                            ui.set_max_width((viewport_rect.width()-175.0).clamp(185.0,590.0));
                            ui.label(
                                egui::RichText::new(hint_text)
                                    .monospace()
                                    .size(11.0)
                                    .color(TEXT_BRIGHT),
                            );
                        });
                });
        } else if let Some(pid) = self.hovered_parked_id {
            let center_x = viewport_rect.center().x;
            egui::Area::new(egui::Id::new("ksp_vab_parked_hint"))
                .fixed_pos(Pos2::new(
                    (center_x - 190.0).max(viewport_rect.left() + 8.0),
                    44.0,
                ))
                .interactable(false)
                .show(ctx, |ui| {
                    egui::Frame::new()
                        .fill(Color32::from_rgba_unmultiplied(16, 20, 28, 224))
                        .stroke(Stroke::new(1.2_f32, KSP_CYAN))
                        .corner_radius(CornerRadius::same(12))
                        .inner_margin(egui::Margin::symmetric(12, 4))
                        .show(ui, |ui| {
                            ui.label(
                                egui::RichText::new(format!(
                                    "Parked Ghost #{pid} · [LMB] Pick up · [RMB / Del] Delete"
                                ))
                                .monospace()
                                .size(11.0)
                                .color(TEXT_BRIGHT),
                            );
                        });
                });
        }
    }
}
