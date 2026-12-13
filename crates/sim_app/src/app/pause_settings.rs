//! KSP 1-styled Flight Pause Menu and Settings Modal.
//!
//! Standalone egui UI widgets with zero coupling to private fields of `OrbitalSimApp`,
//! designed to be wired cleanly from `app/mod.rs`.

use eframe::egui;
use egui::{Align2, Color32, CornerRadius, Id, Order, Sense, Stroke, StrokeKind, Vec2};

const SCRIM_BG: Color32 = Color32::from_rgba_premultiplied(4, 6, 10, 172);
const MODAL_BG: Color32 = Color32::from_rgba_premultiplied(15, 19, 27, 248);
const SECTION_BG: Color32 = Color32::from_rgba_premultiplied(22, 27, 36, 232);
const BTN_BG: Color32 = Color32::from_rgb(32, 40, 52);
const BTN_DANGER_BG: Color32 = Color32::from_rgb(56, 26, 28);
const BEZEL_LIGHT: Color32 = Color32::from_rgb(94, 108, 128);
const BEZEL_DARK: Color32 = Color32::from_rgb(48, 56, 70);
const KSP_ORANGE: Color32 = Color32::from_rgb(236, 134, 38);
const KSP_GREEN: Color32 = Color32::from_rgb(108, 212, 82);
const KSP_AMBER: Color32 = Color32::from_rgb(245, 190, 56);
const KSP_RED: Color32 = Color32::from_rgb(232, 78, 72);
const KSP_CYAN: Color32 = Color32::from_rgb(72, 206, 245);
const TEXT_BRIGHT: Color32 = Color32::from_rgb(236, 241, 248);
const TEXT_MUTED: Color32 = Color32::from_rgb(156, 168, 184);

/// User action returned by [`draw_pause_menu_modal`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PauseAction {
    None,
    Resume,
    Quicksave,
    Quickload,
    RevertToPad,
    RevertToVab,
    OpenSettings,
    QuitApp,
}

/// Graphics, audio, and gameplay toggles edited inside [`draw_settings_modal`].
#[derive(Debug, Clone, Copy, PartialEq)]
#[derive(serde::Serialize,serde::Deserialize)]
#[serde(default)]
pub struct UiSettingsState {
    pub mode: super::quality::Mode,
    pub target_fps: u16,
    pub cap: u16,
    pub msaa_samples: i32, // 2 or 4
    pub shadows_enabled: bool,
    pub ssao_enabled: bool,
    pub bloom_scale: f32,
    pub audio_volume: f32,
    pub audio_muted: bool,
    #[serde(skip)]
    pub career_mode: bool, // false = Sandbox, true = Career
}

impl Default for UiSettingsState {
    fn default() -> Self {
        Self {
            mode:Default::default(),target_fps:120,cap:0,
            msaa_samples: 4,
            shadows_enabled: true,
            ssao_enabled: true,
            bloom_scale: 1.0,
            audio_volume: 0.65,
            audio_muted: false,
            career_mode: false,
        }
    }
}

/// Draw a full-screen translucent backdrop scrim behind an active modal dialog.
fn draw_modal_scrim(ctx: &egui::Context, id_salt: &str) {
    let screen = ctx.screen_rect();
    egui::Area::new(Id::new(id_salt))
        .fixed_pos(screen.min)
        .order(Order::Middle)
        .interactable(true)
        .show(ctx, |ui| {
            let (rect, _) = ui.allocate_exact_size(screen.size(), Sense::click());
            ui.painter().rect_filled(rect, CornerRadius::ZERO, SCRIM_BG);
        });
}

/// Draw a full-width KSP-styled aerospace action button with optional right-aligned shortcut tag.
fn pause_menu_button(
    ui: &mut egui::Ui,
    label: &str,
    shortcut: &str,
    accent: Color32,
    fill: Color32,
) -> bool {
    let desired = Vec2::new(ui.available_width(), 32.0);
    let (rect, resp) = ui.allocate_exact_size(desired, Sense::click());
    if ui.is_rect_visible(rect) {
        let p = ui.painter_at(rect);
        let bg = if resp.is_pointer_button_down_on() {
            fill.gamma_multiply(0.85)
        } else if resp.hovered() {
            Color32::from_rgb(
                fill.r().saturating_add(16),
                fill.g().saturating_add(18),
                fill.b().saturating_add(22),
            )
        } else {
            fill
        };
        let border = if resp.hovered() { accent } else { BEZEL_DARK };
        p.rect_filled(rect, CornerRadius::same(5), bg);
        p.rect_stroke(
            rect,
            CornerRadius::same(5),
            Stroke::new(if resp.hovered() { 1.4_f32 } else { 1.0_f32 }, border),
            StrokeKind::Inside,
        );
        // Left aerospace accent bar
        let bar = egui::Rect::from_min_max(
            egui::pos2(rect.left() + 2.0, rect.top() + 5.0),
            egui::pos2(rect.left() + 5.0, rect.bottom() - 5.0),
        );
        p.rect_filled(bar, CornerRadius::same(2), accent);

        p.text(
            egui::pos2(rect.left() + 14.0, rect.center().y),
            Align2::LEFT_CENTER,
            label,
            egui::FontId::proportional(13.0),
            TEXT_BRIGHT,
        );
        if !shortcut.is_empty() {
            p.text(
                egui::pos2(rect.right() - 10.0, rect.center().y),
                Align2::RIGHT_CENTER,
                shortcut,
                egui::FontId::monospace(10.5),
                TEXT_MUTED,
            );
        }
    }
    resp.clicked()
}

/// Draw the KSP 1 Flight Pause Modal (`FLIGHT PAUSED`) over a translucent dark backdrop scrim.
pub fn draw_pause_menu_modal(
    ctx: &egui::Context,
    vessel_name: &str,
    in_map: bool,
) -> PauseAction {
    draw_modal_scrim(ctx, "ksp_pause_modal_scrim");
    let mut action = PauseAction::None;

    egui::Area::new(Id::new("ksp_pause_menu_modal"))
        .anchor(Align2::CENTER_CENTER, Vec2::ZERO)
        .order(Order::Foreground)
        .show(ctx, |ui| {
            egui::Frame::new()
                .fill(MODAL_BG)
                .stroke(Stroke::new(1.6_f32, KSP_ORANGE))
                .corner_radius(CornerRadius::same(8))
                .inner_margin(egui::Margin::same(16))
                .show(ui, |ui| {
                    ui.set_width(316.0);
                    ui.vertical_centered(|ui| {
                        ui.label(
                            egui::RichText::new("FLIGHT PAUSED")
                                .monospace()
                                .strong()
                                .size(16.0)
                                .color(KSP_ORANGE),
                        );
                        let view_tag = if in_map { "ORBITAL MAP" } else { "FLIGHT VIEW" };
                        let safe_name = if vessel_name.trim().is_empty() {
                            "Active Vessel"
                        } else {
                            vessel_name.trim()
                        };
                        ui.label(
                            egui::RichText::new(format!("{safe_name}  ·  {view_tag}"))
                                .monospace()
                                .size(10.5)
                                .color(TEXT_MUTED),
                        );
                    });

                    ui.add_space(8.0);
                    ui.separator();
                    ui.add_space(8.0);

                    ui.spacing_mut().item_spacing = Vec2::new(0.0, 6.0);

                    if pause_menu_button(
                        ui,
                        "Resume Flight",
                        "[Esc]",
                        KSP_GREEN,
                        Color32::from_rgb(24, 46, 32),
                    ) {
                        action = PauseAction::Resume;
                    }
                    if pause_menu_button(ui, "Quicksave", "[F5]", KSP_CYAN, BTN_BG) {
                        action = PauseAction::Quicksave;
                    }
                    if pause_menu_button(ui, "Quickload", "[F9]", KSP_CYAN, BTN_BG) {
                        action = PauseAction::Quickload;
                    }

                    ui.add_space(2.0);
                    ui.separator();
                    ui.add_space(2.0);

                    if pause_menu_button(ui, "Revert to Launchpad", "", KSP_AMBER, BTN_BG) {
                        action = PauseAction::RevertToPad;
                    }
                    if pause_menu_button(ui, "Revert to VAB", "", KSP_ORANGE, BTN_BG) {
                        action = PauseAction::RevertToVab;
                    }
                    if pause_menu_button(ui, "Settings", "", BEZEL_LIGHT, BTN_BG) {
                        action = PauseAction::OpenSettings;
                    }

                    ui.add_space(2.0);
                    ui.separator();
                    ui.add_space(2.0);

                    if pause_menu_button(ui, "Quit Application", "", KSP_RED, BTN_DANGER_BG) {
                        action = PauseAction::QuitApp;
                    }
                });
        });

    action
}

/// Draw a toggle pill button (`ON`/`OFF` or choice pair) inside the settings modal.
fn toggle_chip(ui: &mut egui::Ui, label: &str, active: bool, accent: Color32) -> bool {
    let btn = egui::Button::new(
        egui::RichText::new(label)
            .monospace()
            .strong()
            .size(11.0)
            .color(if active {
                Color32::from_rgb(14, 18, 24)
            } else {
                TEXT_BRIGHT
            }),
    )
    .fill(if active { accent } else { BTN_BG })
    .stroke(Stroke::new(1.0_f32, if active { accent } else { BEZEL_DARK }))
    .corner_radius(CornerRadius::same(4));
    ui.add(btn).clicked()
}

/// Draw the KSP 1 Settings Modal (Graphics, Audio, Gameplay).
/// Returns `(changed, close_requested)`.
pub fn draw_settings_modal(
    ctx: &egui::Context,
    settings: &mut UiSettingsState,
    label:&str,
) -> (bool, bool) {
    draw_modal_scrim(ctx, "ksp_settings_modal_scrim");
    let before = *settings;
    let mut close = false;

    egui::Area::new(Id::new("ksp_settings_modal"))
        .anchor(Align2::CENTER_CENTER, Vec2::ZERO)
        .order(Order::Foreground)
        .show(ctx, |ui| {
            egui::Frame::new()
                .fill(MODAL_BG)
                .stroke(Stroke::new(1.6_f32, KSP_CYAN))
                .corner_radius(CornerRadius::same(8))
                .inner_margin(egui::Margin::same(16))
                .show(ui, |ui| {
                    ui.set_width(388.0);
                    ui.horizontal(|ui| {
                        ui.label(
                            egui::RichText::new("SIMULATION SETTINGS")
                                .monospace()
                                .strong()
                                .size(15.0)
                                .color(KSP_CYAN),
                        );
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if ui.small_button("×").clicked() {
                                close = true;
                            }
                        });
                    });

                    ui.add_space(6.0);
                    ui.separator();
                    ui.add_space(8.0);

                    // --- Graphics Section ---
                    section_card(ui, "GRAPHICS", KSP_ORANGE, |ui| {
                        ui.horizontal(|ui|{
                            use super::quality::Mode;
                            for (mode,title) in [(Mode::Auto,"Авто"),(Mode::Native,"100%"),(Mode::Balanced,"Баланс"),(Mode::Fast,"Быстро"),(Mode::Minimum,"85%")]{
                                ui.selectable_value(&mut settings.mode,mode,title);
                            }
                        });
                        ui.horizontal(|ui|{
                            ui.label("Цель");
                            for fps in [60,120]{ui.selectable_value(&mut settings.target_fps,fps,fps.to_string());}
                            ui.separator();
                            ui.label("Лимит");
                            for cap in [0,60,120]{ui.selectable_value(&mut settings.cap,cap,if cap==0 {"Нет".into()}else{cap.to_string()});}
                        });
                        ui.label(egui::RichText::new(label).size(12.).color(KSP_CYAN));
                        ui.horizontal(|ui| {
                            ui.label(egui::RichText::new("Anti-Aliasing (MSAA)").color(TEXT_BRIGHT));
                            ui.with_layout(
                                egui::Layout::right_to_left(egui::Align::Center),
                                |ui| {
                                    if toggle_chip(ui, "4×", settings.msaa_samples >= 4, KSP_CYAN) {
                                        settings.msaa_samples = 4;
                                    }
                                    if toggle_chip(ui, "2×", settings.msaa_samples <= 2, KSP_CYAN) {
                                        settings.msaa_samples = 2;
                                    }
                                },
                            );
                        });

                        ui.horizontal(|ui| {
                            ui.label(egui::RichText::new("Directional Shadows").color(TEXT_BRIGHT));
                            ui.with_layout(
                                egui::Layout::right_to_left(egui::Align::Center),
                                |ui| {
                                    let lbl = if settings.shadows_enabled { "ON" } else { "OFF" };
                                    let col = if settings.shadows_enabled { KSP_GREEN } else { BEZEL_LIGHT };
                                    if toggle_chip(ui, lbl, settings.shadows_enabled, col) {
                                        settings.shadows_enabled = !settings.shadows_enabled;
                                    }
                                },
                            );
                        });

                        ui.horizontal(|ui| {
                            ui.label(egui::RichText::new("Screen-Space AO (SSAO)").color(TEXT_BRIGHT));
                            ui.with_layout(
                                egui::Layout::right_to_left(egui::Align::Center),
                                |ui| {
                                    let lbl = if settings.ssao_enabled { "ON" } else { "OFF" };
                                    let col = if settings.ssao_enabled { KSP_GREEN } else { BEZEL_LIGHT };
                                    if toggle_chip(ui, lbl, settings.ssao_enabled, col) {
                                        settings.ssao_enabled = !settings.ssao_enabled;
                                    }
                                },
                            );
                        });

                        ui.horizontal(|ui| {
                            ui.label(egui::RichText::new("HDR Bloom").color(TEXT_BRIGHT));
                            let mut bloom_pct = (settings.bloom_scale * 100.0).clamp(0.0, 150.0);
                            ui.add(
                                egui::Slider::new(&mut bloom_pct, 0.0..=150.0)
                                    .step_by(5.0)
                                    .suffix("%"),
                            );
                            settings.bloom_scale = (bloom_pct / 100.0).clamp(0.0, 1.5);
                        });
                    });

                    ui.add_space(8.0);

                    // --- Audio Section ---
                    section_card(ui, "AUDIO", KSP_GREEN, |ui| {
                        ui.horizontal(|ui| {
                            ui.label(egui::RichText::new("Master Volume").color(TEXT_BRIGHT));
                            let mut vol_pct = (settings.audio_volume * 100.0).clamp(0.0, 100.0);
                            ui.add(
                                egui::Slider::new(&mut vol_pct, 0.0..=100.0)
                                    .step_by(1.0)
                                    .suffix("%"),
                            );
                            settings.audio_volume = (vol_pct / 100.0).clamp(0.0, 1.0);
                        });

                        ui.horizontal(|ui| {
                            ui.label(egui::RichText::new("Mute Audio").color(TEXT_BRIGHT));
                            ui.with_layout(
                                egui::Layout::right_to_left(egui::Align::Center),
                                |ui| {
                                    let lbl = if settings.audio_muted { "MUTED" } else { "ACTIVE" };
                                    let col = if settings.audio_muted { KSP_RED } else { KSP_GREEN };
                                    if toggle_chip(ui, lbl, true, col) {
                                        settings.audio_muted = !settings.audio_muted;
                                    }
                                },
                            );
                        });
                    });

                    ui.add_space(8.0);

                    // --- Gameplay Section ---
                    section_card(ui, "GAMEPLAY MODE", KSP_AMBER, |ui| {
                        ui.horizontal(|ui| {
                            if toggle_chip(
                                ui,
                                "Sandbox (All Parts)",
                                !settings.career_mode,
                                KSP_GREEN,
                            ) {
                                settings.career_mode = false;
                            }
                            if toggle_chip(
                                ui,
                                "Career (Science & Tech Tree)",
                                settings.career_mode,
                                KSP_AMBER,
                            ) {
                                settings.career_mode = true;
                            }
                        });
                    });

                    ui.add_space(10.0);
                    ui.separator();
                    ui.add_space(8.0);

                    ui.horizontal(|ui| {
                        if ui.button("Reset Defaults").clicked() {
                            *settings = UiSettingsState::default();
                        }
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            let close_btn = egui::Button::new(
                                egui::RichText::new("Close")
                                    .strong()
                                    .color(Color32::from_rgb(14, 22, 16)),
                            )
                            .fill(KSP_GREEN)
                            .min_size(Vec2::new(84.0, 26.0));
                            if ui.add(close_btn).clicked() {
                                close = true;
                            }
                        });
                    });
                });
        });

    (*settings != before, close)
}

fn section_card(
    ui: &mut egui::Ui,
    title: &str,
    accent: Color32,
    add_contents: impl FnOnce(&mut egui::Ui),
) {
    egui::Frame::new()
        .fill(SECTION_BG)
        .stroke(Stroke::new(1.0_f32, BEZEL_DARK))
        .corner_radius(CornerRadius::same(6))
        .inner_margin(egui::Margin::same(10))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.label(
                egui::RichText::new(title)
                    .monospace()
                    .strong()
                    .size(10.5)
                    .color(accent),
            );
            ui.add_space(4.0);
            ui.spacing_mut().item_spacing = Vec2::new(8.0, 6.0);
            add_contents(ui);
        });
}
