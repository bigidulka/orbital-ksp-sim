use super::{
    AppScene, OrbitalSimApp, BEZEL_DARK, KSP_AMBER, KSP_CYAN, KSP_GREEN, TEXT_BRIGHT, TILE_BG,
};
use eframe::egui;
use egui::{Color32, CornerRadius, Stroke, Vec2};
use sim_audio::SoundEvent;
use sim_core::CareerMode;

use crate::hangar::BlueprintSource;
use sim_data::VesselBlueprint;
use std::sync::Arc;

type DesignList = Vec<(String, Result<VesselBlueprint, String>)>;

fn short_id(id: &str) -> &str {
    id.get(id.len().saturating_sub(8)..).unwrap_or(id)
}

impl OrbitalSimApp {
    pub(crate) fn list_vab_designs(&self) -> Result<DesignList, String> {
        let ids = self
            .catalog
            .user_blueprint_ids()
            .map_err(|e| e.to_string())?;
        Ok(ids
            .into_iter()
            .map(|id| {
                let design = self
                    .catalog
                    .load_user_blueprint(&id)
                    .map_err(|e| e.to_string());
                (id, design)
            })
            .collect())
    }

    fn design_unlocked(&self, bp: &VesselBlueprint) -> bool {
        self.career.mode != CareerMode::Career
            || bp
                .parts
                .iter()
                .all(|p| self.career.is_part_unlocked(&p.part_id))
    }

    fn clear_vab_interaction(&mut self) {
        if let Some(sub) = self.dragging_subtree.take() {
            self.hangar.cancel_subtree_grab(sub);
        }
        self.hangar.end_gizmo(true);
        self.hangar.reset_held_rotation();
        self.dragging_part_id = None;
        self.current_snap = None;
        self.paw_anchor = None;
        self.vab_pick_cache = None;
    }

    /// The GUI and live control API use the same load path, including career checks.
    pub(crate) fn load_vab_design(&mut self, key: &str, user: bool) -> Result<(), String> {
        // Re-read on selection. A library preview may be stale after a mod reload.
        let saved = if user {
            Some(
                self.catalog
                    .load_user_blueprint(key)
                    .map_err(|e| e.to_string())?,
            )
        } else {
            None
        };
        let bp = saved
            .as_ref()
            .or_else(|| self.catalog.vessels.get(key))
            .ok_or_else(|| format!("Unknown vessel preset '{key}'"))?;
        // Built-in designs may be previewed. launch_checked always enforces the tech tree.
        if user && !self.design_unlocked(bp) {
            return Err("Requires Tech Tree unlock (SCI)".into());
        }
        self.clear_vab_interaction();
        if let Some(bp) = saved {
            self.hangar.open_user_blueprint(key, bp);
        } else {
            self.hangar.load_preset(key, &self.catalog);
        }
        self.audio.trigger(SoundEvent::UiClick);
        Ok(())
    }

    pub(crate) fn save_vab_design(
        &mut self,
        title: Option<String>,
        save_as: bool,
    ) -> Result<String, String> {
        if self.dragging_subtree.is_some() || self.hangar.workshop.drag.is_some() {
            return Err("Place or cancel the held assembly before saving.".into());
        }
        if let Some(name) = title {
            self.hangar.blueprint.name = name;
            self.hangar.dirty = true;
        }
        let id = self.hangar.save_current(&self.catalog, save_as)?;
        self.audio.trigger(SoundEvent::UiClick);
        Ok(id)
    }

    fn draw_blueprint_picker(&mut self, ui: &mut egui::Ui) {
        type Cache = Arc<Result<DesignList, String>>;
        let cache_id = ui.make_persistent_id("user_blueprint_list");
        let selected = match &self.hangar.source {
            BlueprintSource::Preset(key) => format!("Preset · {key}"),
            BlueprintSource::User { id, .. } => format!("Mine · {}", short_id(id)),
            BlueprintSource::Unsaved => "Designs".into(),
        };
        let mut load = None;
        let popup = egui::ComboBox::from_id_salt("vab_presets_combo")
            .selected_text(selected)
            .width(142.0)
            .truncate()
            .show_ui(ui, |ui| {
                // Parse once per popup, never each rendering frame.
                let library = ui
                    .data(|d| d.get_temp::<Cache>(cache_id))
                    .unwrap_or_else(|| {
                        let library = Arc::new(self.list_vab_designs());
                        ui.data_mut(|d| d.insert_temp(cache_id, library.clone()));
                        library
                    });
                let mut row = |ui: &mut egui::Ui, key: &str, bp: &VesselBlueprint, user: bool| {
                    let active = match &self.hangar.source {
                        BlueprintSource::Preset(k) => !user && k == key,
                        BlueprintSource::User { id, .. } => user && id == key,
                        BlueprintSource::Unsaved => false,
                    };
                    let label = if user {
                        format!("{} · {}", bp.name, short_id(key))
                    } else {
                        format!("{} · {key}", bp.name)
                    };
                    if ui
                        .add_enabled(
                            self.design_unlocked(bp),
                            egui::SelectableLabel::new(active, label),
                        )
                        .on_hover_text(format!(
                            "{key}\n{} parts\n{}",
                            bp.parts.len(),
                            bp.description
                        ))
                        .on_disabled_hover_text("Requires Tech Tree unlock (SCI)")
                        .clicked()
                    {
                        load = Some((key.to_owned(), user));
                    }
                };
                ui.strong("My designs");
                match library.as_ref() {
                    Err(e) => {
                        ui.colored_label(KSP_AMBER, e);
                    }
                    Ok(entries) if entries.is_empty() => {
                        ui.weak("Use Save to create a copy.");
                    }
                    Ok(entries) => {
                        for (id, entry) in entries {
                            match entry {
                                Ok(bp) => row(ui, id, bp, true),
                                Err(e) => {
                                    ui.add_enabled(
                                        false,
                                        egui::Label::new(format!("{id} · unavailable")),
                                    )
                                    .on_disabled_hover_text(e);
                                }
                            }
                        }
                    }
                }
                ui.separator();
                ui.strong("Presets & imported designs · read only");
                for (key, bp) in &self.catalog.vessels {
                    row(ui, key, bp, false);
                }
            });
        if popup.inner.is_none() {
            ui.data_mut(|d| d.remove::<Cache>(cache_id));
        }
        if let Some((key, user)) = load {
            if let Err(e) = self.load_vab_design(&key, user) {
                self.hangar.status_message = e;
                self.audio.trigger(SoundEvent::WarningBeep);
            }
        }
    }

    fn draw_blueprint_actions(&mut self, ui: &mut egui::Ui) {
        if ui
            .add(
                egui::TextEdit::singleline(&mut self.hangar.blueprint.name)
                    .desired_width(142.0)
                    .hint_text("Vessel Name"),
            )
            .changed()
        {
            self.hangar.dirty = true;
        }
        self.draw_blueprint_picker(ui);
        if ui
            .small_button("New")
            .on_hover_text("Start blank rocket")
            .clicked()
        {
            self.clear_vab_interaction();
            self.hangar.new_blank(&self.catalog);
            self.audio.trigger(SoundEvent::UiClick);
        }
        let replaces = matches!(&self.hangar.source, BlueprintSource::User { name, .. } if name == &self.hangar.blueprint.name);
        let save = ui
            .small_button("Save")
            .on_hover_text(if replaces {
                "Update this design only"
            } else {
                "Save a new design under the current name"
            })
            .clicked();
        let save_as = ui.small_button("Save As")
            .on_hover_text("Save a separate copy using the name on the left, even if it matches another design")
            .clicked();
        if save || save_as {
            if let Err(e) = self.save_vab_design(None, save_as) {
                self.hangar.status_message = e;
                self.audio.trigger(SoundEvent::WarningBeep);
            }
        }
    }
}

impl OrbitalSimApp {
    /// Compact KSP 1 Top Bar (~36 px) shared across VAB, Flight, and Map views.
    pub(super) fn draw_top_bar(&mut self, ctx: &egui::Context) {
        let frame = egui::Frame::new()
            .fill(Color32::from_rgb(20, 24, 31))
            .stroke(Stroke::new(1.0_f32, BEZEL_DARK))
            .inner_margin(egui::Margin::symmetric(8, 3));

        let old_audio=(self.audio_muted,self.audio_volume);
        egui::TopBottomPanel::top("ksp_top_bar")
            .exact_height(36.0)
            .frame(frame)
            .show(ctx, |ui| {
                ui.horizontal_centered(|ui| {
                    ui.spacing_mut().item_spacing = Vec2::new(5.0, 0.0);

                    if ui
                        .selectable_label(self.scene == AppScene::Hangar, "VAB")
                        .clicked()
                    {
                        self.scene = AppScene::Hangar;
                        self.audio.trigger(SoundEvent::UiClick);
                    }
                    if ui.small_button("▶ Demo").on_hover_text("90 s tour   [F6]").clicked(){self.begin_demo();}
                    if ui.small_button("★ Showcase").on_hover_text("Единый живой мир без перезапусков").clicked(){self.begin_showcase();}
                    if self.world.is_some() && ui.small_button("Systems").clicked(){self.show_controls=!self.show_controls;}
                    let has_world = self.world.is_some();
                    if ui
                        .add_enabled(
                            has_world,
                            egui::SelectableLabel::new(self.scene == AppScene::Flight, "Flight"),
                        )
                        .clicked()
                    {
                        self.scene = AppScene::Flight;
                        self.audio.trigger(SoundEvent::UiClick);
                    }
                    if ui
                        .add_enabled(
                            has_world,
                            egui::SelectableLabel::new(self.scene == AppScene::Map, "Map"),
                        )
                        .clicked()
                    {
                        self.scene = AppScene::Map;
                        self.audio.trigger(SoundEvent::UiClick);
                    }

                    ui.separator();

                    if self.scene == AppScene::Hangar {
                        self.slot_actions(ui);
                        self.draw_blueprint_actions(ui);
                        if ui
                            .add_enabled(self.hangar.can_undo(), egui::Button::new("Undo").small())
                            .on_hover_text("Undo (Ctrl+Z)")
                            .clicked()
                        {
                            if let Some(sub) = self.dragging_subtree.take() {
                                self.hangar.cancel_subtree_grab(sub);
                            }
                            self.hangar.reset_held_rotation();
                            self.hangar.undo();
                            self.paw_anchor = None;
                            self.vab_pick_cache = None;
                            self.audio.trigger(SoundEvent::UiClick);
                        }
                        if ui
                            .add_enabled(self.hangar.can_redo(), egui::Button::new("Redo").small())
                            .on_hover_text("Redo (Ctrl+Y)")
                            .clicked()
                        {
                            if let Some(sub) = self.dragging_subtree.take() {
                                self.hangar.cancel_subtree_grab(sub);
                            }
                            self.hangar.reset_held_rotation();
                            self.hangar.redo();
                            self.paw_anchor = None;
                            self.vab_pick_cache = None;
                            self.audio.trigger(SoundEvent::UiClick);
                        }
                        if ui
                            .small_button("↻ [R]")
                            .on_hover_text("Hot-Reload TOML catalog")
                            .clicked()
                        {
                            self.hot_reload_catalog();
                        }
                        if ui
                            .selectable_label(self.show_subassemblies, "Subasm")
                            .on_hover_text("Open reusable VAB Subassemblies drawer")
                            .clicked()
                        {
                            self.show_subassemblies = !self.show_subassemblies;
                            self.audio.trigger(SoundEvent::UiClick);
                        }
                    } else if let Some(world) = &self.world {
                        ui.label(
                            egui::RichText::new(&world.vessel.name)
                                .strong()
                                .color(TEXT_BRIGHT),
                        );
                        if ui
                            .small_button("↻ [R]")
                            .on_hover_text("Hot-Reload TOML catalog")
                            .clicked()
                        {
                            self.hot_reload_catalog();
                        }
                    }

                    // Right side: prominent green LAUNCH (in VAB) + FPS pill + Volume/Mute
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        ui.spacing_mut().item_spacing = Vec2::new(6.0, 0.0);

                        if self.scene == AppScene::Hangar {
                            let launch_btn = egui::Button::new(
                                egui::RichText::new("LAUNCH")
                                    .strong()
                                    .size(12.5)
                                    .color(Color32::from_rgb(14, 24, 16)),
                            )
                            .fill(KSP_GREEN)
                            .corner_radius(CornerRadius::same(4))
                            .min_size(Vec2::new(84.0, 24.0));
                            if ui.add(launch_btn).clicked() {
                                self.launch_current_vessel();
                            }
                        }

                        if ui
                            .small_button("⚙")
                            .on_hover_text("Simulation Settings (Graphics / Audio / Gameplay Mode)")
                            .clicked()
                        {
                            self.ui_settings.audio_volume = self.audio_volume;
                            self.ui_settings.audio_muted = self.audio_muted;
                            self.ui_settings.career_mode = self.career.mode == CareerMode::Career;
                            self.settings_open = !self.settings_open;
                            self.audio.trigger(SoundEvent::UiClick);
                        }

                        let sci_lbl = if self.career.mode == CareerMode::Career {
                            format!("★ Sci: {:.0}", self.career.science_points)
                        } else {
                            format!("Sci: {:.0}", self.career.science_points)
                        };
                        let sci_col = if self.career.mode == CareerMode::Career {
                            KSP_AMBER
                        } else {
                            KSP_CYAN
                        };
                        if ui
                            .selectable_label(
                                self.show_career_drawer,
                                egui::RichText::new(sci_lbl)
                                    .monospace()
                                    .strong()
                                    .size(10.5)
                                    .color(sci_col),
                            )
                            .on_hover_text("Open Science / Contracts / Tech Tree / Flags")
                            .clicked()
                        {
                            self.show_career_drawer = !self.show_career_drawer;
                            self.audio.trigger(SoundEvent::UiClick);
                        }

                        let sim_us = self.world.as_ref().map(|w| w.last_step_us).unwrap_or(0.0);
                        let fps_txt = if self.scene == AppScene::Hangar {
                            format!("{:3.0} FPS", self.fps_smooth)
                        } else {
                            format!("{:3.0} FPS · {:3.0}µs", self.fps_smooth, sim_us)
                        };
                        egui::Frame::new()
                            .fill(TILE_BG)
                            .stroke(Stroke::new(1.0_f32, BEZEL_DARK))
                            .corner_radius(CornerRadius::same(4))
                            .inner_margin(egui::Margin::symmetric(6, 2))
                            .show(ui, |ui| {
                                ui.label(
                                    egui::RichText::new(fps_txt)
                                        .monospace()
                                        .size(10.0)
                                        .color(KSP_CYAN),
                                );
                            });

                        ui.scope(|ui| {
                            ui.style_mut().spacing.slider_width = 58.0;
                            ui.add(
                                egui::Slider::new(&mut self.audio_volume, 0.0..=1.0)
                                    .show_value(false),
                            )
                            .on_hover_text(format!(
                                "Volume {:.0}% ({})",
                                self.audio_volume * 100.0,
                                if self.audio.is_hardware_active() {
                                    "Live DSP"
                                } else {
                                    "Silent"
                                }
                            ));
                        });
                        let mute_icon = if self.audio_muted || self.audio_volume <= 0.001 {
                            "🔇"
                        } else {
                            "🔊"
                        };
                        if ui
                            .small_button(mute_icon)
                            .on_hover_text("Toggle Mute")
                            .clicked()
                        {
                            self.audio_muted = !self.audio_muted;
                            if !self.audio_muted {
                                self.audio.trigger(SoundEvent::UiClick);
                            }
                        }
                    });
                });
            });
        if old_audio!=(self.audio_muted,self.audio_volume) {
            self.ui_settings.audio_volume=self.audio_volume;
            self.ui_settings.audio_muted=self.audio_muted;
            self.persist_preferences();
        }
    }
}
