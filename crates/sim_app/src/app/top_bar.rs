use super::{
    AppScene, OrbitalSimApp, BEZEL_DARK, KSP_AMBER, KSP_CYAN, KSP_GREEN, TEXT_BRIGHT, TILE_BG,
};
use eframe::egui;
use egui::{Color32, CornerRadius, Stroke, Vec2};
use sim_audio::SoundEvent;
use sim_core::CareerMode;

impl OrbitalSimApp {
    /// Compact KSP 1 Top Bar (~36 px) shared across VAB, Flight, and Map views.
    pub(super) fn draw_top_bar(&mut self, ctx: &egui::Context) {
        let frame = egui::Frame::new()
            .fill(Color32::from_rgb(20, 24, 31))
            .stroke(Stroke::new(1.0_f32, BEZEL_DARK))
            .inner_margin(egui::Margin::symmetric(8, 3));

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
                        ui.add(
                            egui::TextEdit::singleline(&mut self.hangar.blueprint.name)
                                .desired_width(152.0)
                                .hint_text("Vessel Name"),
                        );

                        let current_preset_label = self
                            .catalog
                            .vessels
                            .iter()
                            .find(|(_, bp)| bp.name == self.hangar.blueprint.name)
                            .map(|(k, _)| k.as_str())
                            .unwrap_or("Presets");
                        let mut preset_to_load: Option<String> = None;
                        egui::ComboBox::from_id_salt("vab_presets_combo")
                            .selected_text(current_preset_label)
                            .width(142.0)
                            .show_ui(ui, |ui| {
                                for (key, bp) in &self.catalog.vessels {
                                    let selected = self.hangar.blueprint.name == bp.name;
                                    let unlocked = self.career.mode != CareerMode::Career
                                        || bp
                                            .parts
                                            .iter()
                                            .all(|p| self.career.is_part_unlocked(&p.part_id));
                                    if unlocked {
                                        if ui
                                            .selectable_label(selected, key)
                                            .on_hover_text(&bp.description)
                                            .clicked()
                                        {
                                            preset_to_load = Some(key.clone());
                                        }
                                    } else {
                                        ui.add_enabled(
                                            false,
                                            egui::SelectableLabel::new(false, key),
                                        )
                                        .on_disabled_hover_text("Requires Tech Tree unlock (SCI)");
                                    }
                                }
                            });
                        if let Some(k) = preset_to_load {
                            if let Some(sub) = self.dragging_subtree.take() {
                                self.hangar.cancel_subtree_grab(sub);
                            }
                            self.hangar.reset_held_rotation();
                            self.hangar.load_preset(&k, &self.catalog);
                            self.hangar.save_slug = k;
                            self.dragging_part_id = None;
                            self.current_snap = None;
                            self.paw_anchor = None;
                            self.vab_pick_cache = None;
                            self.audio.trigger(SoundEvent::UiClick);
                        }

                        if ui
                            .small_button("New")
                            .on_hover_text("Start blank rocket")
                            .clicked()
                        {
                            if let Some(sub) = self.dragging_subtree.take() {
                                self.hangar.cancel_subtree_grab(sub);
                            }
                            self.hangar.reset_held_rotation();
                            self.hangar.new_blank(&self.catalog);
                            self.dragging_part_id = None;
                            self.current_snap = None;
                            self.paw_anchor = None;
                            self.vab_pick_cache = None;
                            self.audio.trigger(SoundEvent::UiClick);
                        }
                        if ui
                            .small_button("Save")
                            .on_hover_text("Save blueprint TOML to data/vessels/")
                            .clicked()
                        {
                            let slug: String = self
                                .hangar
                                .blueprint
                                .name
                                .chars()
                                .map(|c| {
                                    if c.is_ascii_alphanumeric() {
                                        c.to_ascii_lowercase()
                                    } else {
                                        '_'
                                    }
                                })
                                .collect();
                            let slug = slug.trim_matches('_').to_string();
                            if !slug.is_empty() {
                                self.hangar.save_slug = slug;
                            }
                            if self.hangar.save_current(&self.catalog).is_ok() {
                                self.hot_reload_catalog();
                            } else {
                                self.audio.trigger(SoundEvent::WarningBeep);
                            }
                        }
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
    }
}
