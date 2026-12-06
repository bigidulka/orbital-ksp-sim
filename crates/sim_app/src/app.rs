use crate::ascent_hud::{compute_ascent_guidance, draw_ascent_helper_2d};
use crate::hangar::{CheckSeverity, HangarState};
use crate::navball::draw_navball_with_guidance;
use crate::renderer::{GlSceneRenderer, PlanetRenderParams};
use crate::scene::{
    build_flight_planet_params, build_flight_scene, build_hangar_scene, build_map_planet_params,
    build_map_scene, project_to_screen, OrbitCamera, SceneGeometry,
};
use eframe::egui;
use glam::{DVec3, Vec3};
use sim_audio::{AudioEngine, AudioTelemetry, SoundEvent};
use sim_core::{analyze_staging, AscentPhase, SasMode, SimWorld, WarpMode};
use sim_data::{AttachMode, GameCatalog, PartCategory, PartModule};
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::Instant;

const ALLOWED_SYMMETRY: [u8; 6] = [1, 2, 3, 4, 6, 8];
const TARGET_ORBIT_PRESETS_KM: [f64; 4] = [120.0, 135.0, 200.0, 300.0];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AppScene {
    Hangar,
    Flight,
    Map,
}

pub struct OrbitalSimApp {
    catalog: Arc<GameCatalog>,
    scene: AppScene,
    hangar: HangarState,
    world: Option<SimWorld>,
    hangar_cam: OrbitCamera,
    flight_cam: OrbitCamera,
    map_cam: OrbitCamera,
    gl_renderer: Arc<Mutex<Option<GlSceneRenderer>>>,
    last_frame_instant: Instant,
    fps_smooth: f32,
    anim_time_s: f32,
    toast_message: String,

    // 2D Ascent Helper overlay state
    show_ascent_helper: bool,
    target_orbit_alt_m: f64,

    // Real-time procedural DSP audio engine & edge-detection trackers
    audio: AudioEngine,
    audio_volume: f32,
    audio_muted: bool,
    prev_active_engines: usize,
    prev_orbit_achieved: bool,
    prev_stage_count: usize,
}

impl OrbitalSimApp {
    pub fn new(cc: &eframe::CreationContext<'_>, data_dir: PathBuf) -> Result<Self, String> {
        let catalog = GameCatalog::load_from_dir(&data_dir).map_err(|e| e.to_string())?;
        let gl_renderer = if let Some(gl) = cc.gl.as_ref() {
            let r = GlSceneRenderer::new(gl)?;
            Arc::new(Mutex::new(Some(r)))
        } else {
            Arc::new(Mutex::new(None))
        };

        let home_radius = catalog.home_body().map(|b| b.radius_m).unwrap_or(600_000.0);
        let hangar = HangarState::new(&catalog);
        let audio = AudioEngine::try_start();

        Ok(Self {
            catalog,
            scene: AppScene::Hangar,
            hangar,
            world: None,
            hangar_cam: OrbitCamera::hangar_default(),
            flight_cam: OrbitCamera::flight_default(),
            map_cam: OrbitCamera::map_default(home_radius),
            gl_renderer,
            last_frame_instant: Instant::now(),
            fps_smooth: 60.0,
            anim_time_s: 0.0,
            toast_message: "Loaded declarative TOML catalog (rev 1)".into(),
            show_ascent_helper: true,
            target_orbit_alt_m: 135_000.0,
            audio,
            audio_volume: 0.65,
            audio_muted: false,
            prev_active_engines: 0,
            prev_orbit_achieved: false,
            prev_stage_count: 0,
        })
    }

    fn hot_reload(&mut self) {
        self.audio.trigger(SoundEvent::UiClick);
        match self.catalog.reload() {
            Ok(new_cat) => {
                let rev = new_cat.revision;
                let n_parts = new_cat.parts.len();
                let n_bodies = new_cat.bodies.len();
                if let Some(w) = &mut self.world {
                    w.hot_reload_catalog(new_cat.clone());
                }
                self.catalog = new_cat;
                self.toast_message = format!(
                    "Hot-reloaded TOML (rev {rev}): {n_parts} parts, {n_bodies} bodies"
                );
                self.hangar.status_message = self.toast_message.clone();
            }
            Err(e) => {
                self.toast_message = format!("TOML reload error: {e}");
                self.hangar.status_message = self.toast_message.clone();
            }
        }
    }

    fn launch_current_vessel(&mut self) {
        if let Err(e) = self.catalog.validate_vessel(&self.hangar.blueprint) {
            self.hangar.status_message = format!("Cannot launch invalid vessel: {e}");
            self.audio.trigger(SoundEvent::WarningBeep);
            return;
        }
        match SimWorld::new_on_launchpad(self.catalog.clone(), &self.hangar.blueprint) {
            Ok(mut world) => {
                world.autopilot.target_orbit_alt_m = self.target_orbit_alt_m;
                let body_r = world.body().radius_m;
                self.map_cam = OrbitCamera::map_default(body_r);
                self.flight_cam = OrbitCamera::flight_default();
                self.prev_active_engines = 0;
                self.prev_orbit_achieved = false;
                self.prev_stage_count = world.vessel.parts.len();
                self.world = Some(world);
                self.scene = AppScene::Flight;
                self.audio.trigger(SoundEvent::UiClick);
                self.toast_message = format!(
                    "On Launchpad: {} — press Space to ignite, Z for full throttle, or G for Autopilot",
                    self.hangar.blueprint.name
                );
            }
            Err(e) => {
                self.hangar.status_message = format!("Launch failed: {e}");
                self.audio.trigger(SoundEvent::WarningBeep);
            }
        }
    }

    fn update_audio(&mut self) {
        if self.scene == AppScene::Hangar || self.world.is_none() {
            self.audio.update(AudioTelemetry {
                throttle: 0.0,
                thrust_fraction: 0.0,
                atmo_density_norm: 1.0,
                dynamic_pressure_norm: 0.0,
                mach: 0.0,
                heat_norm: 0.0,
                rcs_active: 0.0,
                paused: false,
                in_hangar: true,
                master_volume: self.audio_volume,
                muted: self.audio_muted,
            });
            return;
        }

        let Some(world) = &self.world else {
            return;
        };

        let active_engines = world
            .vessel
            .parts
            .iter()
            .filter(|p| p.engine_active && !p.engine_flameout && p.current_throttle > 0.01)
            .count();
        let part_count = world.vessel.parts.len();
        let body = world.body();
        let atmo_max = body
            .atmosphere
            .as_ref()
            .map(|a| a.max_altitude_m)
            .unwrap_or(0.0);
        let safe_orbit_alt = if atmo_max > 0.0 {
            atmo_max + 2_000.0
        } else {
            10_000.0
        };
        let orbit_achieved = world.autopilot.phase == AscentPhase::OrbitAchieved
            || (!world.vessel.landed
                && world.orbit.valid
                && !world.orbit.is_hyperbolic
                && world.orbit.periapsis_alt_m >= safe_orbit_alt
                && world.orbit.apoapsis_alt_m >= safe_orbit_alt);

        // Edge-triggered one-shot sound effects
        if active_engines > self.prev_active_engines {
            self.audio.trigger(SoundEvent::EngineIgnition);
        } else if active_engines < self.prev_active_engines && world.vessel.throttle > 0.05 {
            self.audio.trigger(SoundEvent::EngineFlameout);
        }
        if part_count < self.prev_stage_count {
            self.audio.trigger(SoundEvent::StageSeparate);
        }
        if orbit_achieved && !self.prev_orbit_achieved {
            self.audio.trigger(SoundEvent::OrbitAchieved);
        }

        self.prev_active_engines = active_engines;
        self.prev_stage_count = part_count;
        self.prev_orbit_achieved = orbit_achieved;

        // Compute normalized continuous physical telemetry for RocketSynth
        let max_active_thrust_n: f64 = world
            .vessel
            .parts
            .iter()
            .filter(|p| p.engine_active && !p.engine_flameout)
            .filter_map(|p| {
                let def = world.catalog.part(&p.part_id)?;
                let (f_vac, f_sl, _, _, _, _, _) = sim_core::craft::extract_engine_spec(def)?;
                let p_rat = world.last_atmo.pressure_ratio.clamp(0.0, 1.0);
                let f_now = f_vac - (f_vac - f_sl) * p_rat;
                Some(f_now * (p.symmetry_count.max(1) as f64))
            })
            .sum();

        let thrust_fraction = if max_active_thrust_n > 1.0 {
            (world.vessel.current_thrust_n / max_active_thrust_n).clamp(0.0, 1.0) as f32
        } else {
            0.0
        };
        let sl_density = body
            .atmosphere
            .as_ref()
            .and_then(|a| a.layers.first().map(|l| l.density_kg_m3))
            .unwrap_or(1.225)
            .max(0.01);
        let atmo_density_norm = (world.last_atmo.density_kg_m3 / sl_density).clamp(0.0, 1.0) as f32;
        let dynamic_pressure_norm =
            (world.aero_state.dynamic_pressure_pa / 32_000.0).clamp(0.0, 1.0) as f32;
        let heat_norm = ((world.aero_state.heat_flux_w_m2 - 12_000.0) / 180_000.0).clamp(0.0, 1.0)
            as f32;
        let rcs_active = if world.manual_attitude_input.length_squared() > 0.01
            && atmo_density_norm < 0.08
            && !world.vessel.landed
        {
            0.65
        } else {
            0.0
        };

        self.audio.update(AudioTelemetry {
            throttle: world.vessel.throttle as f32,
            thrust_fraction,
            atmo_density_norm,
            dynamic_pressure_norm,
            mach: world.aero_state.mach as f32,
            heat_norm,
            rcs_active,
            paused: false,
            in_hangar: false,
            master_volume: self.audio_volume,
            muted: self.audio_muted,
        });
    }

    fn handle_keyboard(&mut self, ctx: &egui::Context, dt: f64) {
        if ctx.wants_keyboard_input() {
            return;
        }

        // Global hot-reload TOML key: R (without Ctrl/Cmd)
        let (reload_pressed, undo_pressed, redo_pressed, del_pressed, toggle_helper) =
            ctx.input(|i| {
                let ctrl = i.modifiers.ctrl || i.modifiers.command;
                let shift = i.modifiers.shift;
                let reload = !ctrl && i.key_pressed(egui::Key::R);
                let undo = ctrl && !shift && i.key_pressed(egui::Key::Z);
                let redo = ctrl
                    && (i.key_pressed(egui::Key::Y) || (shift && i.key_pressed(egui::Key::Z)));
                let del = i.key_pressed(egui::Key::Delete) || i.key_pressed(egui::Key::Backspace);
                let helper = !ctrl && i.key_pressed(egui::Key::H);
                (reload, undo, redo, del, helper)
            });

        if reload_pressed {
            self.hot_reload();
        }

        if self.scene == AppScene::Hangar {
            if undo_pressed && self.hangar.can_undo() {
                self.hangar.undo();
                self.audio.trigger(SoundEvent::UiClick);
            } else if redo_pressed && self.hangar.can_redo() {
                self.hangar.redo();
                self.audio.trigger(SoundEvent::UiClick);
            } else if del_pressed {
                let before = self.hangar.blueprint.parts.len();
                self.hangar.delete_selected_part();
                if self.hangar.blueprint.parts.len() < before {
                    self.audio.trigger(SoundEvent::DetachPart);
                }
            }
            return;
        }

        if toggle_helper {
            self.show_ascent_helper = !self.show_ascent_helper;
            self.audio.trigger(SoundEvent::UiClick);
        }

        // Flight & Map hotkeys
        let mut back_to_hangar = false;
        if ctx.input(|i| i.key_pressed(egui::Key::M)) {
            self.scene = match self.scene {
                AppScene::Flight => AppScene::Map,
                AppScene::Map => AppScene::Flight,
                AppScene::Hangar => AppScene::Hangar,
            };
            self.audio.trigger(SoundEvent::UiClick);
        }
        if ctx.input(|i| i.key_pressed(egui::Key::Escape)) {
            back_to_hangar = true;
        }

        let mut staged_now = false;
        let mut ui_clicked = false;
        if let Some(world) = &mut self.world {
            ctx.input(|i| {
                // Throttle controls: Shift / Ctrl / Z / X
                if i.modifiers.shift {
                    world.vessel.throttle = (world.vessel.throttle + 0.65 * dt).clamp(0.0, 1.0);
                }
                if i.modifiers.ctrl {
                    world.vessel.throttle = (world.vessel.throttle - 0.65 * dt).clamp(0.0, 1.0);
                }
                if i.key_pressed(egui::Key::Z) {
                    world.vessel.throttle = 1.0;
                    ui_clicked = true;
                }
                if i.key_pressed(egui::Key::X) {
                    world.vessel.throttle = 0.0;
                    ui_clicked = true;
                }

                // Staging: Space
                if i.key_pressed(egui::Key::Space) {
                    let prev_next = world.vessel.next_stage;
                    world.trigger_stage();
                    if world.vessel.next_stage != prev_next {
                        staged_now = true;
                    }
                }

                // Attitude controls: W/S pitch, A/D yaw, Q/E roll
                let mut att = DVec3::ZERO;
                if i.key_down(egui::Key::W) {
                    att.x -= 1.0;
                }
                if i.key_down(egui::Key::S) {
                    att.x += 1.0;
                }
                if i.key_down(egui::Key::A) {
                    att.z += 1.0;
                }
                if i.key_down(egui::Key::D) {
                    att.z -= 1.0;
                }
                if i.key_down(egui::Key::Q) {
                    att.y += 1.0;
                }
                if i.key_down(egui::Key::E) {
                    att.y -= 1.0;
                }
                world.manual_attitude_input = att;

                // SAS toggle (T) & modes (1-5)
                let nose_w = (world.vessel.rot * DVec3::Y).normalize();
                if i.key_pressed(egui::Key::T) {
                    let next = if world.sas.mode == SasMode::Off {
                        SasMode::Hold
                    } else {
                        SasMode::Off
                    };
                    world.sas.set_mode(next, nose_w);
                    ui_clicked = true;
                }
                if i.key_pressed(egui::Key::Num1) {
                    world.sas.set_mode(SasMode::Hold, nose_w);
                    ui_clicked = true;
                }
                if i.key_pressed(egui::Key::Num2) {
                    world.sas.set_mode(SasMode::Prograde, nose_w);
                    ui_clicked = true;
                }
                if i.key_pressed(egui::Key::Num3) {
                    world.sas.set_mode(SasMode::Retrograde, nose_w);
                    ui_clicked = true;
                }
                if i.key_pressed(egui::Key::Num4) {
                    world.sas.set_mode(SasMode::RadialOut, nose_w);
                    ui_clicked = true;
                }
                if i.key_pressed(egui::Key::Num5) {
                    world.sas.set_mode(SasMode::Normal, nose_w);
                    ui_clicked = true;
                }

                // Gravity-Turn Ascent Autopilot toggle: G
                if i.key_pressed(egui::Key::G) {
                    world.autopilot.enabled = !world.autopilot.enabled;
                    world.autopilot.target_orbit_alt_m = self.target_orbit_alt_m;
                    if world.autopilot.enabled && world.vessel.landed {
                        world.autopilot.reset();
                    }
                    ui_clicked = true;
                }

                // Time warp: , / .
                if i.key_pressed(egui::Key::Period) {
                    world.increase_warp();
                    ui_clicked = true;
                }
                if i.key_pressed(egui::Key::Comma) {
                    world.decrease_warp();
                    ui_clicked = true;
                }
            });
        }

        if staged_now || ui_clicked {
            // StageSeparate sound is triggered centrally in update_audio() when actual stage separation occurs
            self.audio.trigger(SoundEvent::UiClick);
        }

        if back_to_hangar {
            self.scene = AppScene::Hangar;
            self.audio.trigger(SoundEvent::UiClick);
        }
    }

    fn draw_top_bar(&mut self, ctx: &egui::Context) {
        egui::TopBottomPanel::top("top_bar")
            .exact_height(38.0)
            .show(ctx, |ui| {
                ui.horizontal_centered(|ui| {
                    ui.strong("ORBITAL-KSP-SIM");
                    ui.separator();

                    if ui
                        .selectable_label(self.scene == AppScene::Hangar, "🛠 Hangar / VAB")
                        .clicked()
                    {
                        self.scene = AppScene::Hangar;
                        self.audio.trigger(SoundEvent::UiClick);
                    }
                    let has_world = self.world.is_some();
                    if ui
                        .add_enabled(
                            has_world,
                            egui::SelectableLabel::new(
                                self.scene == AppScene::Flight,
                                "🚀 Flight",
                            ),
                        )
                        .clicked()
                    {
                        self.scene = AppScene::Flight;
                        self.audio.trigger(SoundEvent::UiClick);
                    }
                    if ui
                        .add_enabled(
                            has_world,
                            egui::SelectableLabel::new(
                                self.scene == AppScene::Map,
                                "🪐 Orbital Map [M]",
                            ),
                        )
                        .clicked()
                    {
                        self.scene = AppScene::Map;
                        self.audio.trigger(SoundEvent::UiClick);
                    }

                    ui.separator();
                    if ui.button("↻ Hot-Reload [R]").clicked() {
                        self.hot_reload();
                    }

                    if self.scene == AppScene::Hangar {
                        if ui
                            .button(
                                egui::RichText::new("▶ LAUNCH →")
                                    .strong()
                                    .color(egui::Color32::from_rgb(100, 240, 130)),
                            )
                            .clicked()
                        {
                            self.launch_current_vessel();
                        }
                    } else {
                        if ui
                            .selectable_label(self.show_ascent_helper, "🧭 Ascent HUD [H]")
                            .clicked()
                        {
                            self.show_ascent_helper = !self.show_ascent_helper;
                            self.audio.trigger(SoundEvent::UiClick);
                        }
                        if ui.button("⟲ Revert to Pad").clicked() {
                            self.launch_current_vessel();
                        }
                        if ui.button("← Hangar [Esc]").clicked() {
                            self.scene = AppScene::Hangar;
                            self.audio.trigger(SoundEvent::UiClick);
                        }
                    }

                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        let sim_us = self.world.as_ref().map(|w| w.last_step_us).unwrap_or(0.0);
                        let warp_txt = self
                            .world
                            .as_ref()
                            .map(|w| {
                                let tag = match w.effective_warp_mode() {
                                    WarpMode::Physics => "PHY",
                                    WarpMode::OnRails => "RAIL",
                                };
                                format!("{}× {tag}", w.effective_warp_factor() as u32)
                            })
                            .unwrap_or_else(|| "VAB".into());

                        ui.label(
                            egui::RichText::new(format!(
                                "FPS {:4.0} | Sim {:4.1} µs | {warp_txt} | rev {}",
                                self.fps_smooth, sim_us, self.catalog.revision
                            ))
                            .monospace()
                            .small()
                            .color(egui::Color32::from_rgb(175, 210, 245)),
                        );

                        ui.separator();

                        // Compact procedural audio volume & mute controls
                        ui.add(
                            egui::Slider::new(&mut self.audio_volume, 0.0..=1.0)
                                .show_value(false)
                                .max_decimals(0),
                        )
                        .on_hover_text(format!(
                            "Master Volume: {:.0}% ({})",
                            self.audio_volume * 100.0,
                            if self.audio.is_hardware_active() {
                                "Live DSP"
                            } else {
                                "Silent Fallback"
                            }
                        ));
                        let mute_icon = if self.audio_muted || self.audio_volume <= 0.001 {
                            "🔇"
                        } else {
                            "🔊"
                        };
                        if ui
                            .small_button(mute_icon)
                            .on_hover_text("Toggle Audio Mute")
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

    fn draw_hangar_ui(&mut self, ctx: &egui::Context) {
        // =====================================================================
        // Left Panel: VAB Command Bar, Search, Presets, Save & 34-Part Catalog
        // =====================================================================
        egui::SidePanel::left("vab_parts_panel")
            .default_width(292.0)
            .show(ctx, |ui| {
                ui.horizontal(|ui| {
                    ui.heading("VAB Part Catalog");
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        ui.small(format!("{} parts", self.catalog.parts.len()));
                    });
                });

                // Quick VAB action row: New Blank, Undo, Redo, Auto-Stage, Reload
                ui.horizontal_wrapped(|ui| {
                    if ui.small_button("📄 New Blank").clicked() {
                        self.hangar.new_blank(&self.catalog);
                        self.audio.trigger(SoundEvent::UiClick);
                    }
                    if ui
                        .add_enabled(self.hangar.can_undo(), egui::Button::new("↶ Undo").small())
                        .on_hover_text("Undo (Ctrl+Z)")
                        .clicked()
                    {
                        self.hangar.undo();
                        self.audio.trigger(SoundEvent::UiClick);
                    }
                    if ui
                        .add_enabled(self.hangar.can_redo(), egui::Button::new("↷ Redo").small())
                        .on_hover_text("Redo (Ctrl+Y)")
                        .clicked()
                    {
                        self.hangar.redo();
                        self.audio.trigger(SoundEvent::UiClick);
                    }
                    if ui
                        .small_button("⚡ Auto-Stage")
                        .on_hover_text("Automatically assign KSP stage indices across decouplers & boosters")
                        .clicked()
                    {
                        self.hangar.auto_stage(&self.catalog);
                        self.audio.trigger(SoundEvent::UiClick);
                    }
                    if ui
                        .small_button("↻ Reload [R]")
                        .on_hover_text("Hot-Reload TOML catalog")
                        .clicked()
                    {
                        self.hot_reload();
                    }
                });

                ui.add_space(3.0);

                // Preset selector (all 5 presets)
                let mut preset_to_load: Option<String> = None;
                ui.horizontal_wrapped(|ui| {
                    ui.small("Presets:");
                    for (key, bp) in &self.catalog.vessels {
                        let is_cur = self.hangar.blueprint.name == bp.name;
                        if ui
                            .selectable_label(is_cur, egui::RichText::new(key).small())
                            .on_hover_text(&bp.description)
                            .clicked()
                        {
                            preset_to_load = Some(key.clone());
                        }
                    }
                });
                if let Some(k) = preset_to_load {
                    self.hangar.load_preset(&k, &self.catalog);
                    self.audio.trigger(SoundEvent::UiClick);
                }

                // Vessel name & TOML Blueprint save bar
                ui.horizontal(|ui| {
                    ui.small("Save:");
                    ui.add(
                        egui::TextEdit::singleline(&mut self.hangar.save_slug)
                            .desired_width(135.0)
                            .hint_text("blueprint_slug"),
                    );
                    if ui.small_button("💾 Save TOML").clicked() {
                        if self.hangar.save_current(&self.catalog).is_ok() {
                            self.hot_reload();
                        } else {
                            self.audio.trigger(SoundEvent::WarningBeep);
                        }
                    }
                });

                ui.separator();

                // Search bar across all 34 parts
                ui.horizontal(|ui| {
                    ui.label("🔍");
                    ui.add(
                        egui::TextEdit::singleline(&mut self.hangar.search_query)
                            .desired_width(195.0)
                            .hint_text("Search all parts (e.g. raptor, tank, srb)..."),
                    );
                    if !self.hangar.search_query.is_empty() && ui.small_button("✕").clicked() {
                        self.hangar.search_query.clear();
                    }
                });

                // 6 Category Tabs
                ui.horizontal_wrapped(|ui| {
                    for cat in PartCategory::ALL {
                        let cat_count = self
                            .catalog
                            .parts
                            .values()
                            .filter(|p| p.category == cat)
                            .count();
                        let active = self.hangar.search_query.trim().is_empty()
                            && self.hangar.selected_category == cat;
                        if ui
                            .selectable_label(active, format!("{} ({})", cat.label(), cat_count))
                            .clicked()
                        {
                            self.hangar.selected_category = cat;
                            self.hangar.search_query.clear();
                            self.audio.trigger(SoundEvent::UiClick);
                        }
                    }
                });

                ui.separator();

                // Attach Mode & Default Symmetry selector
                ui.horizontal(|ui| {
                    ui.small("Attach:");
                    for (mode, lbl) in [
                        (AttachMode::Bottom, "Bottom"),
                        (AttachMode::Top, "Top"),
                        (AttachMode::Radial, "Radial"),
                    ] {
                        if ui
                            .selectable_label(self.hangar.attach_mode == mode, lbl)
                            .clicked()
                        {
                            self.hangar.attach_mode = mode;
                            self.audio.trigger(SoundEvent::UiClick);
                        }
                    }
                });
                ui.horizontal(|ui| {
                    ui.small("Symmetry:");
                    for s in ALLOWED_SYMMETRY {
                        if ui
                            .selectable_label(self.hangar.symmetry_count == s, format!("{s}×"))
                            .clicked()
                        {
                            self.hangar.symmetry_count = s;
                            self.audio.trigger(SoundEvent::UiClick);
                        }
                    }
                });

                ui.separator();

                // Scrollable Filtered Catalog Parts
                let mut attach_id: Option<String> = None;
                let filtered_ids: Vec<String> = self
                    .hangar
                    .filtered_catalog_parts(&self.catalog)
                    .into_iter()
                    .map(|p| p.id.clone())
                    .collect();

                egui::ScrollArea::vertical()
                    .id_salt("vab_catalog_scroll")
                    .show(ui, |ui| {
                        if filtered_ids.is_empty() {
                            ui.label("No parts match filter.");
                        }
                        for pid in &filtered_ids {
                            let Some(part) = self.catalog.part(pid) else {
                                continue;
                            };
                            let prop_kg = self.catalog.part_propellant_mass_kg(part, 1.0);
                            egui::Frame::group(ui.style()).show(ui, |ui| {
                                ui.horizontal(|ui| {
                                    ui.strong(&part.name);
                                    ui.with_layout(
                                        egui::Layout::right_to_left(egui::Align::Center),
                                        |ui| {
                                            if ui.small_button("+ Attach").clicked() {
                                                attach_id = Some(part.id.clone());
                                            }
                                        },
                                    );
                                });
                                ui.small(&part.description);
                                let mut stats = format!(
                                    "Dry: {:.0} kg | Ø {:.2}m × {:.2}m",
                                    part.dry_mass_kg,
                                    part.dimensions.max_radius() * 2.0,
                                    part.dimensions.height
                                );
                                if prop_kg > 1.0 {
                                    stats.push_str(&format!(" | Fuel: {:.0} kg", prop_kg));
                                }
                                for m in &part.modules {
                                    match m {
                                        PartModule::Engine {
                                            thrust_vac_n,
                                            isp_sl_s,
                                            isp_vac_s,
                                            ..
                                        } => {
                                            stats.push_str(&format!(
                                                "\nThrust: {:.0} kN | Isp: {:.0}/{:.0}s",
                                                thrust_vac_n / 1000.0,
                                                isp_sl_s,
                                                isp_vac_s
                                            ));
                                        }
                                        PartModule::Command {
                                            reaction_torque_nm, ..
                                        } => {
                                            stats.push_str(&format!(
                                                "\nSAS Torque: {:.1} kN·m",
                                                reaction_torque_nm / 1000.0
                                            ));
                                        }
                                        PartModule::Decoupler {
                                            ejection_impulse_ns,
                                        } => {
                                            stats.push_str(&format!(
                                                "\nImpulse: {:.0} N·s",
                                                ejection_impulse_ns
                                            ));
                                        }
                                        PartModule::Parachute { deploy_area_m2, .. } => {
                                            stats.push_str(&format!(
                                                "\nCanopy Area: {:.0} m²",
                                                deploy_area_m2
                                            ));
                                        }
                                        _ => {}
                                    }
                                }
                                ui.monospace(egui::RichText::new(stats).small());
                            });
                            ui.add_space(3.0);
                        }
                    });

                if let Some(pid) = attach_id {
                    self.hangar.attach_part(&pid, &self.catalog);
                    self.audio.trigger(SoundEvent::AttachPart);
                }
            });

        // =====================================================================
        // Right Panel: Engineering Checklist, Selected Part Tweakables,
        //              Hierarchical Part Tree, Stage Δv/TWR Table & LAUNCH
        // =====================================================================
        egui::SidePanel::right("vab_inspector_panel")
            .default_width(336.0)
            .show(ctx, |ui| {
                // Top Vessel Name + CoM/CoP toggle + Prominent LAUNCH TO PAD button
                ui.horizontal(|ui| {
                    ui.strong("Vessel:");
                    ui.add(
                        egui::TextEdit::singleline(&mut self.hangar.blueprint.name)
                            .desired_width(190.0),
                    );
                });
                ui.horizontal(|ui| {
                    ui.checkbox(&mut self.hangar.show_com_cop, "3D CoM / CoP");
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        ui.small("Click 3D part | Shift+Drag Pan");
                    });
                });

                let launch_btn = egui::Button::new(
                    egui::RichText::new("🚀 LAUNCH TO PAD")
                        .size(14.0)
                        .strong()
                        .color(egui::Color32::from_rgb(16, 28, 20)),
                )
                .fill(egui::Color32::from_rgb(82, 232, 132))
                .min_size(egui::vec2(ui.available_width(), 30.0));
                if ui.add(launch_btn).clicked() {
                    self.launch_current_vessel();
                }

                ui.add_space(4.0);

                egui::ScrollArea::vertical()
                    .id_salt("vab_right_scroll")
                    .show(ui, |ui| {
                        // -------------------------------------------------------------
                        // 1. Engineering Pre-Flight Checklist
                        // -------------------------------------------------------------
                        let checks = self.hangar.run_engineering_checks(&self.catalog);
                        let err_n = checks
                            .iter()
                            .filter(|c| c.severity == CheckSeverity::Error)
                            .count();
                        let warn_n = checks
                            .iter()
                            .filter(|c| c.severity == CheckSeverity::Warn)
                            .count();

                        egui::CollapsingHeader::new(format!(
                            "📋 Engineering Checklist ({err_n} ERR / {warn_n} WARN)"
                        ))
                        .default_open(true)
                        .show(ui, |ui| {
                            for chk in &checks {
                                let (badge, col) = match chk.severity {
                                    CheckSeverity::Ok => {
                                        ("OK  ", egui::Color32::from_rgb(92, 238, 142))
                                    }
                                    CheckSeverity::Info => {
                                        ("INFO", egui::Color32::from_rgb(112, 204, 255))
                                    }
                                    CheckSeverity::Warn => {
                                        ("WARN", egui::Color32::from_rgb(255, 202, 72))
                                    }
                                    CheckSeverity::Error => {
                                        ("ERR ", egui::Color32::from_rgb(255, 96, 86))
                                    }
                                };
                                ui.horizontal_wrapped(|ui| {
                                    ui.monospace(egui::RichText::new(badge).strong().color(col));
                                    ui.label(egui::RichText::new(&chk.title).small().strong())
                                        .on_hover_text(&chk.detail);
                                });
                            }
                        });

                        ui.separator();

                        // -------------------------------------------------------------
                        // 2. Selected Part Inspector & Tweakables
                        // -------------------------------------------------------------
                        ui.strong("🔧 Selected Part Inspector");
                        let sel_inst = self.hangar.selected_uid.and_then(|uid| {
                            self.hangar
                                .blueprint
                                .parts
                                .iter()
                                .find(|p| p.uid == uid)
                                .cloned()
                        });

                        if let Some(inst) = sel_inst {
                            let def_opt = self.catalog.part(&inst.part_id).cloned();
                            egui::Frame::group(ui.style()).show(ui, |ui| {
                                let title = def_opt
                                    .as_ref()
                                    .map(|d| d.name.as_str())
                                    .unwrap_or(&inst.part_id);
                                ui.horizontal(|ui| {
                                    ui.strong(format!("#{} {}", inst.uid, title));
                                    ui.with_layout(
                                        egui::Layout::right_to_left(egui::Align::Center),
                                        |ui| {
                                            ui.small(format!("{:?}", inst.attach_mode));
                                        },
                                    );
                                });

                                // Fuel Fill slider (0-100%) for tanks/boosters
                                let has_tank = def_opt
                                    .as_ref()
                                    .map(|d| {
                                        d.modules
                                            .iter()
                                            .any(|m| matches!(m, PartModule::Tank { .. }))
                                    })
                                    .unwrap_or(false);
                                if has_tank {
                                    let mut fill_pct = (inst.fuel_fill_ratio * 100.0) as f32;
                                    ui.horizontal(|ui| {
                                        ui.small("Fuel Fill:");
                                        if ui
                                            .add(
                                                egui::Slider::new(&mut fill_pct, 0.0..=100.0)
                                                    .suffix("%")
                                                    .max_decimals(0),
                                            )
                                            .changed()
                                        {
                                            self.hangar
                                                .set_selected_fuel_ratio((fill_pct / 100.0) as f64);
                                        }
                                    });
                                }

                                // Radial Symmetry buttons (1x/2x/3x/4x/6x/8x)
                                let is_root = inst.parent_uid.is_none();
                                ui.horizontal(|ui| {
                                    ui.small("Symmetry:");
                                    for s in ALLOWED_SYMMETRY {
                                        let enabled = !is_root
                                            && (s == 1 || inst.attach_mode == AttachMode::Radial);
                                        if ui
                                            .add_enabled(
                                                enabled,
                                                egui::SelectableLabel::new(
                                                    inst.symmetry_count == s,
                                                    format!("{s}×"),
                                                ),
                                            )
                                            .clicked()
                                        {
                                            self.hangar.set_selected_symmetry(s);
                                            self.audio.trigger(SoundEvent::UiClick);
                                        }
                                    }
                                });

                                // Vertical Offset slider (non-root parts)
                                if !is_root {
                                    let cur_y = inst.local_offset[1] as f32;
                                    let mut target_y = cur_y;
                                    ui.horizontal(|ui| {
                                        ui.small("Vert Offset:");
                                        if ui
                                            .add(
                                                egui::Slider::new(&mut target_y, -12.0..=12.0)
                                                    .suffix(" m")
                                                    .max_decimals(2),
                                            )
                                            .changed()
                                        {
                                            let dy = (target_y - cur_y) as f64;
                                            if dy.abs() > 1e-4 {
                                                self.hangar.set_selected_vertical_offset(dy);
                                            }
                                        }
                                    });
                                }

                                // Stage +/- control
                                ui.horizontal(|ui| {
                                    ui.small("Stage:");
                                    if ui.small_button("−").clicked() {
                                        self.hangar.adjust_part_stage(inst.uid, -1);
                                        self.audio.trigger(SoundEvent::UiClick);
                                    }
                                    ui.monospace(format!("S{}", inst.stage_index));
                                    if ui.small_button("+").clicked() {
                                        self.hangar.adjust_part_stage(inst.uid, 1);
                                        self.audio.trigger(SoundEvent::UiClick);
                                    }
                                });

                                // Swap Part selector (same category)
                                if let Some(cur_def) = &def_opt {
                                    let same_cat: Vec<(String, String)> = self
                                        .catalog
                                        .parts
                                        .values()
                                        .filter(|d| d.category == cur_def.category)
                                        .map(|d| (d.id.clone(), d.name.clone()))
                                        .collect();
                                    let mut swap_to: Option<String> = None;
                                    ui.horizontal(|ui| {
                                        ui.small("Swap Part:");
                                        egui::ComboBox::from_id_salt("vab_swap_part_combo")
                                            .selected_text(&cur_def.name)
                                            .width(195.0)
                                            .show_ui(ui, |ui| {
                                                for (pid, pname) in &same_cat {
                                                    if ui
                                                        .selectable_label(
                                                            pid == &inst.part_id,
                                                            pname,
                                                        )
                                                        .clicked()
                                                    {
                                                        swap_to = Some(pid.clone());
                                                    }
                                                }
                                            });
                                    });
                                    if let Some(new_id) = swap_to {
                                        self.hangar.swap_part_type(&new_id, &self.catalog);
                                        self.audio.trigger(SoundEvent::AttachPart);
                                    }
                                }

                                // Duplicate & Delete buttons
                                ui.horizontal(|ui| {
                                    if ui
                                        .add_enabled(
                                            !is_root,
                                            egui::Button::new("⧉ Duplicate").small(),
                                        )
                                        .clicked()
                                    {
                                        self.hangar.duplicate_selected(&self.catalog);
                                        self.audio.trigger(SoundEvent::AttachPart);
                                    }
                                    if ui
                                        .add_enabled(
                                            !is_root,
                                            egui::Button::new("🗑 Delete [Del]").small(),
                                        )
                                        .clicked()
                                    {
                                        self.hangar.delete_selected_part();
                                        self.audio.trigger(SoundEvent::DetachPart);
                                    }
                                });
                            });
                        } else {
                            ui.small("Click a part in the 3D viewport or tree below.");
                        }

                        ui.separator();

                        // -------------------------------------------------------------
                        // 3. Hierarchical Vessel Part Tree
                        // -------------------------------------------------------------
                        ui.strong(format!(
                            "🌳 Vessel Part Tree ({} parts)",
                            self.hangar.blueprint.parts.len()
                        ));
                        let tree_order = self.hangar.part_tree_order();
                        let mut stage_change: Option<(u64, i32)> = None;
                        let mut select_uid: Option<u64> = None;

                        egui::Frame::group(ui.style()).show(ui, |ui| {
                            egui::ScrollArea::vertical()
                                .id_salt("vab_part_tree_scroll")
                                .max_height(170.0)
                                .show(ui, |ui| {
                                    for (uid, depth) in &tree_order {
                                        let Some(inst) = self
                                            .hangar
                                            .blueprint
                                            .parts
                                            .iter()
                                            .find(|p| p.uid == *uid)
                                        else {
                                            continue;
                                        };
                                        let name = self
                                            .catalog
                                            .part(&inst.part_id)
                                            .map(|d| d.name.as_str())
                                            .unwrap_or(&inst.part_id);
                                        let is_sel = self.hangar.selected_uid == Some(*uid);
                                        let indent = "  ".repeat((*depth).min(8));
                                        let branch = if *depth == 0 { "● " } else { "└ " };
                                        let sym_tag = if inst.symmetry_count > 1 {
                                            format!(" ({}×)", inst.symmetry_count)
                                        } else {
                                            String::new()
                                        };

                                        ui.horizontal(|ui| {
                                            if ui
                                                .selectable_label(
                                                    is_sel,
                                                    format!(
                                                        "{indent}{branch}#{uid} {name}{sym_tag}"
                                                    ),
                                                )
                                                .clicked()
                                            {
                                                select_uid = Some(*uid);
                                            }
                                            ui.with_layout(
                                                egui::Layout::right_to_left(egui::Align::Center),
                                                |ui| {
                                                    if ui.small_button("+").clicked() {
                                                        stage_change = Some((*uid, 1));
                                                    }
                                                    ui.monospace(format!("S{}", inst.stage_index));
                                                    if ui.small_button("-").clicked() {
                                                        stage_change = Some((*uid, -1));
                                                    }
                                                },
                                            );
                                        });
                                    }
                                });
                        });
                        if let Some(uid) = select_uid {
                            self.hangar.selected_uid = Some(uid);
                            self.audio.trigger(SoundEvent::UiClick);
                        }
                        if let Some((uid, delta)) = stage_change {
                            self.hangar.adjust_part_stage(uid, delta);
                            self.audio.trigger(SoundEvent::UiClick);
                        }

                        ui.separator();

                        // -------------------------------------------------------------
                        // 4. Stage-by-Stage Δv & TWR Engineering Table
                        // -------------------------------------------------------------
                        let g_surf = self
                            .catalog
                            .body(&self.hangar.blueprint.target_body_id)
                            .or_else(|| self.catalog.home_body())
                            .map(|b| b.surface_gravity_m_s2())
                            .unwrap_or(9.81);
                        let dv = analyze_staging(&self.hangar.blueprint, &self.catalog, g_surf);

                        ui.strong("📊 Stage-by-Stage Δv & TWR");
                        egui::Frame::group(ui.style()).show(ui, |ui| {
                            ui.monospace(format!(
                                "Total Δv (Vac): {:7.0} m/s\nTotal Δv (SL):  {:7.0} m/s\nWet / Dry Mass: {:6.2} t / {:5.2} t\nPropellant:     {:6.2} t",
                                dv.total_dv_vac_m_s,
                                dv.total_dv_sl_m_s,
                                dv.total_wet_mass_kg / 1000.0,
                                dv.total_dry_mass_kg / 1000.0,
                                dv.total_propellant_kg / 1000.0,
                            ));
                            if !dv.stages.is_empty() {
                                ui.separator();
                                ui.monospace(
                                    egui::RichText::new("STG   Δv(vac)  TWR(SL/V)   BURN")
                                        .small()
                                        .color(egui::Color32::from_rgb(155, 178, 210)),
                                );
                                for st in &dv.stages {
                                    let twr_col = if st.twr_sl >= 1.20 {
                                        egui::Color32::from_rgb(110, 238, 138)
                                    } else if st.twr_vac >= 0.65 {
                                        egui::Color32::from_rgb(245, 202, 88)
                                    } else {
                                        egui::Color32::from_rgb(248, 100, 96)
                                    };
                                    ui.label(
                                        egui::RichText::new(format!(
                                            "S{:<2}  {:6.0} m/s  {:4.2}/{:4.2}  {:5.0}s",
                                            st.stage_index,
                                            st.dv_vac_m_s,
                                            st.twr_sl,
                                            st.twr_vac,
                                            st.burn_time_s
                                        ))
                                        .monospace()
                                        .small()
                                        .color(twr_col),
                                    );
                                }
                            }
                        });

                        ui.add_space(4.0);
                        ui.small(&self.hangar.status_message);
                    });
            });
    }

    fn draw_flight_hud(
        &mut self,
        ctx: &egui::Context,
        viewport_rect: egui::Rect,
        map_vp: glam::Mat4,
    ) {
        let Some(world) = &mut self.world else {
            return;
        };
        world.autopilot.target_orbit_alt_m = self.target_orbit_alt_m;
        let telem = world.telemetry();
        let guidance = compute_ascent_guidance(world, self.target_orbit_alt_m);
        let mut staged_now = false;
        let mut ui_clicked = false;

        // Top-center Altimeter & Orbit pill
        let altimeter_resp = egui::Area::new(egui::Id::new("hud_top_altimeter"))
            .anchor(egui::Align2::CENTER_TOP, egui::vec2(0.0, 44.0))
            .show(ctx, |ui| {
                egui::Frame::window(ui.style())
                    .fill(egui::Color32::from_rgba_unmultiplied(12, 16, 24, 215))
                    .show(ui, |ui| {
                        ui.horizontal(|ui| {
                            ui.monospace(
                                egui::RichText::new(format!(
                                    "ALT {:7.2} km",
                                    telem.altitude_m / 1000.0
                                ))
                                .size(15.0)
                                .strong()
                                .color(egui::Color32::from_rgb(130, 235, 255)),
                            );
                            ui.separator();
                            ui.monospace(format!(
                                "V/S {:+6.1} m/s | SRF {:6.1} m/s | ORB {:6.1} m/s | M {:.2}",
                                telem.vertical_speed_m_s,
                                telem.surface_speed_m_s,
                                telem.orbital_speed_m_s,
                                telem.aero.mach
                            ));
                            ui.separator();
                            ui.monospace(format!("T+{:06.1}s", telem.mission_time_s));
                        });
                    });
            });
        // Place side panels cleanly below the altimeter row so narrow viewports (e.g. 960px) never overlap
        let side_panel_top_y = (altimeter_resp.response.rect.bottom() + 8.0).max(86.0);

        // Left Flight Telemetry + Staging + Autopilot control card
        egui::Area::new(egui::Id::new("hud_left_telemetry"))
            .anchor(egui::Align2::LEFT_TOP, egui::vec2(10.0, side_panel_top_y))
            .show(ctx, |ui| {
                egui::Frame::window(ui.style())
                    .fill(egui::Color32::from_rgba_unmultiplied(12, 16, 24, 210))
                    .show(ui, |ui| {
                        ui.set_width(254.0);
                        ui.strong(format!("Mission: {}", world.vessel.name));
                        ui.separator();
                        let ap_str = if telem.orbit.apoapsis_alt_m.is_finite() {
                            format!("{:7.2} km", telem.orbit.apoapsis_alt_m / 1000.0)
                        } else {
                            "ESCAPE".into()
                        };
                        let pe_str = if telem.orbit.periapsis_alt_m.is_finite() {
                            format!("{:7.2} km", telem.orbit.periapsis_alt_m / 1000.0)
                        } else {
                            "N/A".into()
                        };
                        ui.monospace(format!(
                            "Apoapsis:  {ap_str}\nPeriapsis: {pe_str}\nEccent.:   {:7.4}\nIncl.:     {:6.2}°\nT-to-Ap:   {:6.1} s\nDyn P (Q): {:6.2} kPa (Max {:.1})\nSkin Temp: {:6.0} K\nThrust:    {:6.1} kN (Isp {:.0}s)\nTWR:       {:6.2} | Mass {:.2} t\nRem Δv:    {:6.0} m/s",
                            telem.orbit.eccentricity,
                            telem.orbit.inclination_rad.to_degrees(),
                            if telem.orbit.time_to_apoapsis_s.is_finite() {
                                telem.orbit.time_to_apoapsis_s
                            } else {
                                0.0
                            },
                            telem.aero.dynamic_pressure_pa / 1000.0,
                            telem.aero.max_q_pa / 1000.0,
                            telem.aero.max_part_temp_k,
                            telem.thrust_n / 1000.0,
                            telem.isp_s,
                            telem.twr_current,
                            telem.wet_mass_kg / 1000.0,
                            telem.remaining_dv_vac_m_s,
                        ));

                        ui.separator();
                        // Active stage fuel bar
                        ui.add(
                            egui::ProgressBar::new(telem.active_stage_fuel_frac as f32)
                                .text(format!(
                                    "Stage Fuel {:3.0}%",
                                    telem.active_stage_fuel_frac * 100.0
                                )),
                        );

                        ui.separator();
                        // Interactive Stage / Warp / Autopilot buttons
                        ui.horizontal(|ui| {
                            if ui.button("🔥 STAGE [Space]").clicked() {
                                let prev_next = world.vessel.next_stage;
                                world.trigger_stage();
                                if world.vessel.next_stage != prev_next {
                                    staged_now = true;
                                }
                            }
                            let ap_lbl = if world.autopilot.enabled {
                                format!("🤖 AP: {}", world.autopilot.phase.label())
                            } else {
                                "🤖 Auto-Orbit [G]".into()
                            };
                            if ui
                                .selectable_label(world.autopilot.enabled, ap_lbl)
                                .clicked()
                            {
                                world.autopilot.enabled = !world.autopilot.enabled;
                                world.autopilot.target_orbit_alt_m = self.target_orbit_alt_m;
                                if world.autopilot.enabled && world.vessel.landed {
                                    world.autopilot.reset();
                                }
                                ui_clicked = true;
                            }
                        });
                        ui.horizontal(|ui| {
                            if ui.small_button("Warp - [,]").clicked() {
                                world.decrease_warp();
                                ui_clicked = true;
                            }
                            if ui.small_button("1×").clicked() {
                                world.reset_warp();
                                ui_clicked = true;
                            }
                            if ui.small_button("Warp + [.]").clicked() {
                                world.increase_warp();
                                ui_clicked = true;
                            }
                        });
                    });
            });

        // Right Toggleable 2D Ascent Helper & Trajectory Mini-Map (default ON in Flight, hotkey H)
        if self.show_ascent_helper {
            egui::Area::new(egui::Id::new("hud_right_ascent_helper"))
                .anchor(egui::Align2::RIGHT_TOP, egui::vec2(-10.0, side_panel_top_y))
                .show(ctx, |ui| {
                    egui::Frame::window(ui.style())
                        .fill(egui::Color32::from_rgba_unmultiplied(10, 14, 22, 224))
                        .show(ui, |ui| {
                            ui.set_width(292.0);
                            // Target Orbit Altitude selector synced with autopilot
                            ui.horizontal(|ui| {
                                ui.small("Target Orbit:");
                                for km in TARGET_ORBIT_PRESETS_KM {
                                    let alt_m = km * 1000.0;
                                    let selected = (self.target_orbit_alt_m - alt_m).abs() < 500.0;
                                    if ui
                                        .selectable_label(
                                            selected,
                                            egui::RichText::new(format!("{:.0}km", km))
                                                .monospace()
                                                .small(),
                                        )
                                        .clicked()
                                    {
                                        self.target_orbit_alt_m = alt_m;
                                        world.autopilot.target_orbit_alt_m = alt_m;
                                        ui_clicked = true;
                                    }
                                }
                                ui.with_layout(
                                    egui::Layout::right_to_left(egui::Align::Center),
                                    |ui| {
                                        if ui
                                            .small_button("✕")
                                            .on_hover_text("Hide Ascent Helper [H]")
                                            .clicked()
                                        {
                                            self.show_ascent_helper = false;
                                            ui_clicked = true;
                                        }
                                    },
                                );
                            });
                            ui.add_space(3.0);
                            draw_ascent_helper_2d(ui, world, self.target_orbit_alt_m, 286.0);
                        });
                });
        }

        // Bottom-center Navball (with cyan pitch/heading guidance target!) + Throttle + SAS panel
        let (nav_target_pitch, nav_target_heading) = if guidance.phase_label == "STABLE ORBIT ✓" {
            (None, 90.0)
        } else if guidance.phase_label == "REENTRY" {
            // Compute both pitch & heading from -v_surface so Retrograde points opposite surface velocity
            let omega_vec = DVec3::new(0.0, world.body().angular_velocity_rad_s(), 0.0);
            let v_srf = world.vessel.vel - omega_vec.cross(world.vessel.pos);
            let speed = v_srf.length();
            if speed > 5.0 {
                let retro = -v_srf / speed;
                let up = world.vessel.pos.normalize();
                let east = DVec3::Y.cross(up).normalize_or(DVec3::NEG_Z);
                let north = up.cross(east).normalize_or(DVec3::Y);
                let pitch = retro.dot(up).clamp(-1.0, 1.0).asin().to_degrees();
                let heading = retro
                    .dot(east)
                    .atan2(retro.dot(north))
                    .to_degrees()
                    .rem_euclid(360.0);
                (Some(pitch), heading)
            } else {
                (None, 90.0)
            }
        } else {
            (Some(guidance.recommended_pitch_deg), 90.0)
        };
        egui::Area::new(egui::Id::new("hud_bottom_navball"))
            .anchor(egui::Align2::CENTER_BOTTOM, egui::vec2(0.0, -8.0))
            .show(ctx, |ui| {
                egui::Frame::window(ui.style())
                    .fill(egui::Color32::from_rgba_unmultiplied(12, 16, 24, 215))
                    .show(ui, |ui| {
                        ui.horizontal(|ui| {
                            // Vertical throttle gauge
                            ui.vertical(|ui| {
                                ui.label("THR");
                                let mut thr = world.vessel.throttle as f32;
                                ui.add(
                                    egui::Slider::new(&mut thr, 0.0..=1.0)
                                        .vertical()
                                        .show_value(false),
                                );
                                world.vessel.throttle = thr as f64;
                                ui.monospace(format!("{:3.0}%", world.vessel.throttle * 100.0));
                            });

                            draw_navball_with_guidance(
                                ui,
                                &telem,
                                nav_target_pitch,
                                nav_target_heading,
                            );

                            // SAS Mode selector buttons
                            ui.vertical(|ui| {
                                ui.strong("SAS [T / 1-5]");
                                let nose = (world.vessel.rot * DVec3::Y).normalize();
                                for (mode, key) in [
                                    (SasMode::Off, "T"),
                                    (SasMode::Hold, "1"),
                                    (SasMode::Prograde, "2"),
                                    (SasMode::Retrograde, "3"),
                                    (SasMode::RadialOut, "4"),
                                    (SasMode::Normal, "5"),
                                ] {
                                    if ui
                                        .selectable_label(
                                            world.sas.mode == mode,
                                            format!("[{key}] {}", mode.label()),
                                        )
                                        .clicked()
                                    {
                                        world.sas.set_mode(mode, nose);
                                        ui_clicked = true;
                                    }
                                }
                            });
                        });
                    });
            });

        // Orbital Map 2D projected Ap / Pe / Vessel / Moon badges
        if self.scene == AppScene::Map {
            let painter = ctx.layer_painter(egui::LayerId::new(
                egui::Order::Foreground,
                egui::Id::new("map_badges"),
            ));
            let draw_badge = |pos_km: Vec3, label: String, color: egui::Color32| {
                if let Some(sp) = project_to_screen(map_vp, pos_km, viewport_rect) {
                    let pill = egui::Rect::from_min_size(
                        sp + egui::vec2(8.0, -10.0),
                        egui::vec2(108.0, 20.0),
                    );
                    painter.rect_filled(
                        pill,
                        4.0,
                        egui::Color32::from_rgba_unmultiplied(10, 14, 22, 220),
                    );
                    painter.rect_stroke(
                        pill,
                        4.0,
                        egui::Stroke::new(1.0_f32, color),
                        egui::StrokeKind::Inside,
                    );
                    painter.text(
                        pill.center(),
                        egui::Align2::CENTER_CENTER,
                        label,
                        egui::FontId::monospace(10.5),
                        color,
                    );
                }
            };

            let v_km = (world.vessel.pos / 1000.0).as_vec3();
            draw_badge(
                v_km,
                format!("SHIP {:.0}km", telem.altitude_m / 1000.0),
                egui::Color32::from_rgb(90, 250, 130),
            );
            if let Some(ap) = world.orbit.apoapsis_pos() {
                draw_badge(
                    (ap / 1000.0).as_vec3(),
                    format!("Ap {:.1} km", world.orbit.apoapsis_alt_m / 1000.0),
                    egui::Color32::from_rgb(64, 218, 255),
                );
            }
            if let Some(pe) = world.orbit.periapsis_pos() {
                if world.orbit.periapsis_radius_m > world.body().radius_m * 0.85 {
                    draw_badge(
                        (pe / 1000.0).as_vec3(),
                        format!("Pe {:.1} km", world.orbit.periapsis_alt_m / 1000.0),
                        egui::Color32::from_rgb(255, 190, 56),
                    );
                }
            }
            for (_id, name, mpos, _mr, _col) in world.child_body_positions() {
                draw_badge(
                    (mpos / 1000.0).as_vec3(),
                    name,
                    egui::Color32::from_rgb(210, 215, 228),
                );
            }
        }

        if staged_now || ui_clicked {
            self.audio.trigger(SoundEvent::UiClick);
        }
    }
}

impl eframe::App for OrbitalSimApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        let now = Instant::now();
        let real_dt = (now - self.last_frame_instant).as_secs_f64().clamp(1e-4, 0.05);
        self.last_frame_instant = now;
        self.anim_time_s += real_dt as f32;
        let inst_fps = (1.0 / real_dt) as f32;
        self.fps_smooth = self.fps_smooth * 0.92 + inst_fps * 0.08;

        // 1. Keyboard controls
        self.handle_keyboard(ctx, real_dt);

        // 2. Step physics simulation when in Flight or Map view
        if matches!(self.scene, AppScene::Flight | AppScene::Map) {
            if let Some(world) = &mut self.world {
                let t0 = Instant::now();
                world.step_frame(real_dt);
                world.last_step_us = t0.elapsed().as_secs_f64() * 1e6;
            }
        }

        // 3. Push live physical telemetry & edge-detected events to procedural RocketSynth
        self.update_audio();

        // 4. Draw top bar & scene-specific side panels
        self.draw_top_bar(ctx);
        if self.scene == AppScene::Hangar {
            self.draw_hangar_ui(ctx);
        }

        // 5. Central 3D OpenGL viewport (via egui::PaintCallback + GPU PlanetGfx)
        let mut viewport_rect = egui::Rect::NOTHING;
        let mut map_vp = glam::Mat4::IDENTITY;

        egui::CentralPanel::default()
            .frame(egui::Frame::NONE)
            .show(ctx, |ui| {
                let rect = ui.available_rect_before_wrap();
                viewport_rect = rect;
                let resp = ui.allocate_rect(rect, egui::Sense::click_and_drag());
                let aspect = (rect.width() / rect.height().max(1.0)).max(0.1);

                // Hangar 3D viewport: left-click picks part under cursor, Shift+drag or middle-drag pans vertically
                if self.scene == AppScene::Hangar {
                    let shift_held = ui.input(|i| i.modifiers.shift);
                    if resp.dragged_by(egui::PointerButton::Middle)
                        || (resp.dragged_by(egui::PointerButton::Primary) && shift_held)
                    {
                        let dy = resp.drag_delta().y;
                        let pan_scale = (self.hangar_cam.distance * 0.0022).max(0.01);
                        self.hangar_cam.target.y =
                            (self.hangar_cam.target.y + dy * pan_scale).clamp(-35.0, 20.0);
                    } else if resp.dragged() {
                        let delta = resp.drag_delta();
                        self.hangar_cam.drag_orbit(delta.x, delta.y);
                    }

                    if resp.clicked_by(egui::PointerButton::Primary) {
                        if let Some(pos) = resp.interact_pointer_pos() {
                            let uv_x = ((pos.x - rect.left()) / rect.width().max(1.0)).clamp(0.0, 1.0);
                            let uv_y = ((pos.y - rect.top()) / rect.height().max(1.0)).clamp(0.0, 1.0);
                            let (ray_o, ray_d) = self.hangar_cam.screen_ray(aspect, uv_x, uv_y);
                            if let Some(hit_uid) =
                                self.hangar.pick_part_from_ray(&self.catalog, ray_o, ray_d)
                            {
                                self.hangar.selected_uid = Some(hit_uid);
                                if let Some(inst) =
                                    self.hangar.blueprint.parts.iter().find(|p| p.uid == hit_uid)
                                {
                                    let name = self
                                        .catalog
                                        .part(&inst.part_id)
                                        .map(|d| d.name.as_str())
                                        .unwrap_or(&inst.part_id);
                                    self.hangar.status_message =
                                        format!("Selected #{hit_uid} ({name})");
                                }
                                self.audio.trigger(SoundEvent::UiClick);
                            }
                        }
                    }
                } else {
                    let active_cam = match self.scene {
                        AppScene::Flight => &mut self.flight_cam,
                        AppScene::Map => &mut self.map_cam,
                        AppScene::Hangar => &mut self.hangar_cam,
                    };
                    if resp.dragged() {
                        let delta = resp.drag_delta();
                        active_cam.drag_orbit(delta.x, delta.y);
                    }
                }

                if resp.hovered() {
                    let scroll = ui.input(|i| i.smooth_scroll_delta.y);
                    if scroll.abs() > 0.1 {
                        let active_cam = match self.scene {
                            AppScene::Hangar => &mut self.hangar_cam,
                            AppScene::Flight => &mut self.flight_cam,
                            AppScene::Map => &mut self.map_cam,
                        };
                        let (min_d, max_d) = match self.scene {
                            AppScene::Hangar => (4.0, 75.0),
                            AppScene::Flight => (5.0, 260.0),
                            AppScene::Map => (750.0, 80_000.0),
                        };
                        active_cam.zoom(scroll, min_d, max_d);
                    }
                }

                let (scene_geo, planet_params): (SceneGeometry, PlanetRenderParams) =
                    match self.scene {
                        AppScene::Hangar => (
                            build_hangar_scene(
                                &self.hangar.blueprint,
                                &self.catalog,
                                self.hangar.selected_uid,
                                self.hangar.show_com_cop,
                                &self.hangar_cam,
                                aspect,
                            ),
                            PlanetRenderParams::default(),
                        ),
                        AppScene::Flight => {
                            if let Some(world) = &self.world {
                                (
                                    build_flight_scene(
                                        world,
                                        &self.flight_cam,
                                        aspect,
                                        self.anim_time_s,
                                    ),
                                    build_flight_planet_params(world, self.anim_time_s),
                                )
                            } else {
                                (SceneGeometry::default(), PlanetRenderParams::default())
                            }
                        }
                        AppScene::Map => {
                            if let Some(world) = &self.world {
                                let geo = build_map_scene(world, &self.map_cam, aspect);
                                map_vp = geo.view_proj;
                                (geo, build_map_planet_params(world, self.anim_time_s))
                            } else {
                                (SceneGeometry::default(), PlanetRenderParams::default())
                            }
                        }
                    };

                let renderer_arc = self.gl_renderer.clone();
                let cb = egui::PaintCallback {
                    rect,
                    callback: Arc::new(eframe::egui_glow::CallbackFn::new(
                        move |_info, painter| {
                            if let Ok(guard) = renderer_arc.lock() {
                                if let Some(renderer) = guard.as_ref() {
                                    renderer.paint_with_planet(
                                        painter.gl(),
                                        &scene_geo,
                                        &planet_params,
                                    );
                                }
                            }
                        },
                    )),
                };
                ui.painter().add(cb);
            });

        // 6. Overlay Flight / Map HUD on top of 3D viewport
        if matches!(self.scene, AppScene::Flight | AppScene::Map) {
            self.draw_flight_hud(ctx, viewport_rect, map_vp);
        }

        // Request smooth continuous repaint
        ctx.request_repaint();
    }

    fn on_exit(&mut self, gl: Option<&glow::Context>) {
        if let Some(gl) = gl {
            if let Ok(mut guard) = self.gl_renderer.lock() {
                if let Some(r) = guard.take() {
                    r.destroy(gl);
                }
            }
        }
    }
}
