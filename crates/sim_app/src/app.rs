use crate::hangar::HangarState;
use crate::navball::draw_navball;
use crate::renderer::GlSceneRenderer;
use crate::scene::{
    build_flight_scene, build_hangar_scene, build_map_scene, project_to_screen, OrbitCamera,
    SceneGeometry,
};
use eframe::egui;
use glam::{DVec3, Vec3};
use sim_core::{analyze_staging, SasMode, SimWorld, WarpMode};
use sim_data::{AttachMode, GameCatalog, PartCategory, PartModule};
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::Instant;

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
        })
    }

    fn hot_reload(&mut self) {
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
            return;
        }
        match SimWorld::new_on_launchpad(self.catalog.clone(), &self.hangar.blueprint) {
            Ok(world) => {
                let body_r = world.body().radius_m;
                self.map_cam = OrbitCamera::map_default(body_r);
                self.flight_cam = OrbitCamera::flight_default();
                self.world = Some(world);
                self.scene = AppScene::Flight;
                self.toast_message = format!(
                    "On Launchpad: {} — press Space to ignite, Z for full throttle, or G for Autopilot",
                    self.hangar.blueprint.name
                );
            }
            Err(e) => {
                self.hangar.status_message = format!("Launch failed: {e}");
            }
        }
    }

    fn handle_keyboard(&mut self, ctx: &egui::Context, dt: f64) {
        if ctx.wants_keyboard_input() {
            return;
        }

        // Global hot-reload TOML key: R
        if ctx.input(|i| i.key_pressed(egui::Key::R)) {
            self.hot_reload();
        }

        if self.scene == AppScene::Hangar {
            return;
        }

        // Flight & Map hotkeys
        let mut back_to_hangar = false;
        if ctx.input(|i| i.key_pressed(egui::Key::M)) {
            self.scene = match self.scene {
                AppScene::Flight => AppScene::Map,
                AppScene::Map => AppScene::Flight,
                AppScene::Hangar => AppScene::Hangar,
            };
        }
        if ctx.input(|i| i.key_pressed(egui::Key::Escape)) {
            back_to_hangar = true;
        }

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
                }
                if i.key_pressed(egui::Key::X) {
                    world.vessel.throttle = 0.0;
                }

                // Staging: Space
                if i.key_pressed(egui::Key::Space) {
                    world.trigger_stage();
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
                }
                if i.key_pressed(egui::Key::Num1) {
                    world.sas.set_mode(SasMode::Hold, nose_w);
                }
                if i.key_pressed(egui::Key::Num2) {
                    world.sas.set_mode(SasMode::Prograde, nose_w);
                }
                if i.key_pressed(egui::Key::Num3) {
                    world.sas.set_mode(SasMode::Retrograde, nose_w);
                }
                if i.key_pressed(egui::Key::Num4) {
                    world.sas.set_mode(SasMode::RadialOut, nose_w);
                }
                if i.key_pressed(egui::Key::Num5) {
                    world.sas.set_mode(SasMode::Normal, nose_w);
                }

                // Gravity-Turn Ascent Autopilot toggle: G
                if i.key_pressed(egui::Key::G) {
                    world.autopilot.enabled = !world.autopilot.enabled;
                    if world.autopilot.enabled && world.vessel.landed {
                        world.autopilot.reset();
                    }
                }

                // Time warp: , / .
                if i.key_pressed(egui::Key::Period) {
                    world.increase_warp();
                }
                if i.key_pressed(egui::Key::Comma) {
                    world.decrease_warp();
                }
            });
        }

        if back_to_hangar {
            self.scene = AppScene::Hangar;
        }
    }

    fn draw_top_bar(&mut self, ctx: &egui::Context) {
        egui::TopBottomPanel::top("top_bar")
            .exact_height(36.0)
            .show(ctx, |ui| {
                ui.horizontal_centered(|ui| {
                    ui.strong("ORBITAL-KSP-SIM");
                    ui.separator();

                    if ui
                        .selectable_label(self.scene == AppScene::Hangar, "🛠 Hangar / VAB")
                        .clicked()
                    {
                        self.scene = AppScene::Hangar;
                    }
                    let has_world = self.world.is_some();
                    if ui
                        .add_enabled(
                            has_world,
                            egui::SelectableLabel::new(self.scene == AppScene::Flight, "🚀 Flight"),
                        )
                        .clicked()
                    {
                        self.scene = AppScene::Flight;
                    }
                    if ui
                        .add_enabled(
                            has_world,
                            egui::SelectableLabel::new(self.scene == AppScene::Map, "🪐 Orbital Map [M]"),
                        )
                        .clicked()
                    {
                        self.scene = AppScene::Map;
                    }

                    ui.separator();
                    if ui.button("↻ Hot-Reload TOML [R]").clicked() {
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
                        if ui.button("⟲ Revert to Pad").clicked() {
                            self.launch_current_vessel();
                        }
                        if ui.button("← Hangar [Esc]").clicked() {
                            self.scene = AppScene::Hangar;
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
                                "FPS {:4.0} | Sim {:4.1} µs | {warp_txt} | TOML rev {}",
                                self.fps_smooth, sim_us, self.catalog.revision
                            ))
                            .monospace()
                            .small()
                            .color(egui::Color32::from_rgb(175, 210, 245)),
                        );
                    });
                });
            });
    }

    fn draw_hangar_ui(&mut self, ctx: &egui::Context) {
        // Left Panel: Declarative Part Catalog
        egui::SidePanel::left("vab_parts_panel")
            .default_width(275.0)
            .show(ctx, |ui| {
                ui.heading("Part Catalog (TOML)");
                ui.horizontal_wrapped(|ui| {
                    for cat in PartCategory::ALL {
                        if ui
                            .selectable_label(self.hangar.selected_category == cat, cat.label())
                            .clicked()
                        {
                            self.hangar.selected_category = cat;
                        }
                    }
                });
                ui.separator();

                // Attach mode & Radial symmetry selector
                ui.horizontal(|ui| {
                    ui.label("Attach:");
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
                        }
                    }
                });
                ui.horizontal(|ui| {
                    ui.label("Symmetry:");
                    for s in [1u8, 2, 3, 4] {
                        if ui
                            .selectable_label(self.hangar.symmetry_count == s, format!("{s}×"))
                            .clicked()
                        {
                            self.hangar.symmetry_count = s;
                        }
                    }
                });
                ui.separator();

                let mut attach_id: Option<String> = None;
                egui::ScrollArea::vertical().show(ui, |ui| {
                    for part in self.catalog.parts.values() {
                        if part.category != self.hangar.selected_category {
                            continue;
                        }
                        let prop_kg = self.catalog.part_propellant_mass_kg(part, 1.0);
                        egui::Frame::group(ui.style()).show(ui, |ui| {
                            ui.horizontal(|ui| {
                                ui.strong(&part.name);
                                ui.with_layout(
                                    egui::Layout::right_to_left(egui::Align::Center),
                                    |ui| {
                                        if ui.button("+ Add").clicked() {
                                            attach_id = Some(part.id.clone());
                                        }
                                    },
                                );
                            });
                            ui.small(&part.description);
                            let mut stats = format!("Dry: {:.0} kg", part.dry_mass_kg);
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
                                    _ => {}
                                }
                            }
                            ui.monospace(egui::RichText::new(stats).small());
                        });
                        ui.add_space(4.0);
                    }
                });
                if let Some(pid) = attach_id {
                    self.hangar.attach_part(&pid, &self.catalog);
                }
            });

        // Right Panel: Engineering Inspector, Staging Stack, Blueprint Save/Load
        egui::SidePanel::right("vab_inspector_panel")
            .default_width(305.0)
            .show(ctx, |ui| {
                ui.heading("Engineering Inspector");
                ui.horizontal(|ui| {
                    ui.label("Vessel:");
                    ui.text_edit_singleline(&mut self.hangar.blueprint.name);
                });

                // Presets bar
                ui.horizontal_wrapped(|ui| {
                    ui.label("Presets:");
                    let keys: Vec<String> = self.catalog.vessels.keys().cloned().collect();
                    for k in keys {
                        if ui.small_button(&k).clicked() {
                            self.hangar.load_preset(&k, &self.catalog);
                        }
                    }
                });

                // Save TOML blueprint
                ui.horizontal(|ui| {
                    ui.text_edit_singleline(&mut self.hangar.save_slug);
                    if ui.button("💾 Save TOML").clicked() {
                        match self
                            .catalog
                            .save_vessel_blueprint(&self.hangar.save_slug, &self.hangar.blueprint)
                        {
                            Ok(path) => {
                                self.hangar.status_message =
                                    format!("Saved blueprint to {}", path.display());
                                self.hot_reload();
                            }
                            Err(e) => {
                                self.hangar.status_message = format!("Save failed: {e}");
                            }
                        }
                    }
                });

                ui.checkbox(&mut self.hangar.show_com_cop, "Show 3D CoM (Gold) / CoP (Cyan)");
                ui.separator();

                // Live Delta-V & TWR summary
                let g_surf = self
                    .catalog
                    .body(&self.hangar.blueprint.target_body_id)
                    .or_else(|| self.catalog.home_body())
                    .map(|b| b.surface_gravity_m_s2())
                    .unwrap_or(9.81);
                let dv = analyze_staging(&self.hangar.blueprint, &self.catalog, g_surf);

                egui::Frame::group(ui.style()).show(ui, |ui| {
                    ui.monospace(format!(
                        "Total Δv (Vac): {:7.0} m/s\nTotal Δv (SL):  {:7.0} m/s\nWet Mass:       {:7.2} t\nDry Mass:       {:7.2} t\nPropellant:     {:7.2} t",
                        dv.total_dv_vac_m_s,
                        dv.total_dv_sl_m_s,
                        dv.total_wet_mass_kg / 1000.0,
                        dv.total_dry_mass_kg / 1000.0,
                        dv.total_propellant_kg / 1000.0,
                    ));
                    ui.separator();
                    for st in &dv.stages {
                        let twr_col = if st.twr_sl >= 1.25 {
                            egui::Color32::from_rgb(110, 235, 130)
                        } else if st.twr_vac >= 0.7 {
                            egui::Color32::from_rgb(245, 200, 90)
                        } else {
                            egui::Color32::from_rgb(245, 100, 100)
                        };
                        ui.label(
                            egui::RichText::new(format!(
                                "S{}: Δv {:.0}m/s | TWR {:.2}/{:.2} | {:.0}s",
                                st.stage_index, st.dv_vac_m_s, st.twr_sl, st.twr_vac, st.burn_time_s
                            ))
                            .monospace()
                            .small()
                            .color(twr_col),
                        );
                    }
                });

                ui.separator();
                ui.horizontal(|ui| {
                    ui.strong("Parts & Staging Tree");
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui.small_button("🗑 Delete Selected").clicked() {
                            self.hangar.delete_selected_part();
                        }
                    });
                });

                let mut stage_change: Option<(u64, i32)> = None;
                egui::ScrollArea::vertical().show(ui, |ui| {
                    for inst in &self.hangar.blueprint.parts {
                        let name = self
                            .catalog
                            .part(&inst.part_id)
                            .map(|d| d.name.as_str())
                            .unwrap_or(&inst.part_id);
                        let is_sel = self.hangar.selected_uid == Some(inst.uid);
                        ui.horizontal(|ui| {
                            if ui
                                .selectable_label(
                                    is_sel,
                                    format!("#{} {} ({}×)", inst.uid, name, inst.symmetry_count),
                                )
                                .clicked()
                            {
                                self.hangar.selected_uid = Some(inst.uid);
                            }
                            ui.with_layout(
                                egui::Layout::right_to_left(egui::Align::Center),
                                |ui| {
                                    if ui.small_button("+").clicked() {
                                        stage_change = Some((inst.uid, 1));
                                    }
                                    ui.monospace(format!("S{}", inst.stage_index));
                                    if ui.small_button("-").clicked() {
                                        stage_change = Some((inst.uid, -1));
                                    }
                                },
                            );
                        });
                    }
                });
                if let Some((uid, delta)) = stage_change {
                    self.hangar.adjust_part_stage(uid, delta);
                }

                ui.separator();
                ui.small(&self.hangar.status_message);
            });
    }

    fn draw_flight_hud(&mut self, ctx: &egui::Context, viewport_rect: egui::Rect, map_vp: glam::Mat4) {
        let Some(world) = &mut self.world else {
            return;
        };
        let telem = world.telemetry();

        // Top-center Altimeter & Orbit pill
        egui::Area::new(egui::Id::new("hud_top_altimeter"))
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

        // Left Flight Telemetry + Staging + Autopilot control card
        egui::Area::new(egui::Id::new("hud_left_telemetry"))
            .anchor(egui::Align2::LEFT_TOP, egui::vec2(10.0, 48.0))
            .show(ctx, |ui| {
                egui::Frame::window(ui.style())
                    .fill(egui::Color32::from_rgba_unmultiplied(12, 16, 24, 210))
                    .show(ui, |ui| {
                        ui.set_width(250.0);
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
                                world.trigger_stage();
                            }
                            let ap_lbl = if world.autopilot.enabled {
                                format!("🤖 AP: {}", world.autopilot.phase.label())
                            } else {
                                "🤖 Auto-Orbit [G]".into()
                            };
                            if ui.selectable_label(world.autopilot.enabled, ap_lbl).clicked() {
                                world.autopilot.enabled = !world.autopilot.enabled;
                                if world.autopilot.enabled && world.vessel.landed {
                                    world.autopilot.reset();
                                }
                            }
                        });
                        ui.horizontal(|ui| {
                            if ui.small_button("Warp - [,]").clicked() {
                                world.decrease_warp();
                            }
                            if ui.small_button("1×").clicked() {
                                world.reset_warp();
                            }
                            if ui.small_button("Warp + [.]").clicked() {
                                world.increase_warp();
                            }
                        });
                    });
            });

        // Bottom-center Navball + Throttle + SAS panel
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

                            draw_navball(ui, &telem);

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

        // 3. Draw top bar & scene-specific side panels
        self.draw_top_bar(ctx);
        if self.scene == AppScene::Hangar {
            self.draw_hangar_ui(ctx);
        }

        // 4. Central 3D OpenGL viewport (via egui::PaintCallback)
        let mut viewport_rect = egui::Rect::NOTHING;
        let mut map_vp = glam::Mat4::IDENTITY;

        egui::CentralPanel::default()
            .frame(egui::Frame::NONE)
            .show(ctx, |ui| {
                let rect = ui.available_rect_before_wrap();
                viewport_rect = rect;
                let resp = ui.allocate_rect(rect, egui::Sense::drag());

                // Orbit & Zoom active camera
                let active_cam = match self.scene {
                    AppScene::Hangar => &mut self.hangar_cam,
                    AppScene::Flight => &mut self.flight_cam,
                    AppScene::Map => &mut self.map_cam,
                };
                if resp.dragged() {
                    let delta = resp.drag_delta();
                    active_cam.drag_orbit(delta.x, delta.y);
                }
                if resp.hovered() {
                    let scroll = ui.input(|i| i.smooth_scroll_delta.y);
                    if scroll.abs() > 0.1 {
                        let (min_d, max_d) = match self.scene {
                            AppScene::Hangar => (4.0, 65.0),
                            AppScene::Flight => (5.0, 220.0),
                            AppScene::Map => (750.0, 80_000.0),
                        };
                        active_cam.zoom(scroll, min_d, max_d);
                    }
                }

                let aspect = (rect.width() / rect.height().max(1.0)).max(0.1);
                let scene_geo: SceneGeometry = match self.scene {
                    AppScene::Hangar => build_hangar_scene(
                        &self.hangar.blueprint,
                        &self.catalog,
                        self.hangar.selected_uid,
                        self.hangar.show_com_cop,
                        &self.hangar_cam,
                        aspect,
                    ),
                    AppScene::Flight => {
                        if let Some(world) = &self.world {
                            build_flight_scene(world, &self.flight_cam, aspect, self.anim_time_s)
                        } else {
                            SceneGeometry::default()
                        }
                    }
                    AppScene::Map => {
                        if let Some(world) = &self.world {
                            let geo = build_map_scene(world, &self.map_cam, aspect);
                            map_vp = geo.view_proj;
                            geo
                        } else {
                            SceneGeometry::default()
                        }
                    }
                };

                let renderer_arc = self.gl_renderer.clone();
                let cb = egui::PaintCallback {
                    rect,
                    callback: Arc::new(eframe::egui_glow::CallbackFn::new(move |_info, painter| {
                        if let Ok(guard) = renderer_arc.lock() {
                            if let Some(renderer) = guard.as_ref() {
                                renderer.paint(painter.gl(), &scene_geo);
                            }
                        }
                    })),
                };
                ui.painter().add(cb);
            });

        // 5. Overlay Flight / Map HUD on top of 3D viewport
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
