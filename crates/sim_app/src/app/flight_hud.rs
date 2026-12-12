use super::ground_track_hud::{body_surface_map, draw_drum_readout, draw_ground_track_window};
use super::{
    empty_stage_dv, short_ap_phase, AppScene, OrbitalSimApp, BEZEL_DARK, BEZEL_LIGHT, KSP_AMBER,
    KSP_CYAN, KSP_GREEN, KSP_ORANGE, KSP_ORANGE_BRIGHT, PANEL_BG, TARGET_ORBIT_PRESETS_KM,
    TEXT_BRIGHT, TEXT_MUTED, TILE_BG, TILE_BG_HOVER, WARP_CHEVRONS,
};
use crate::ascent_hud::{compute_ascent_guidance, draw_ascent_helper_2d_with_guidance};
use crate::ksp_ui::{draw_ksp_altimeter, draw_ksp_staging_column, StagingAction};
use crate::navball::draw_navball_with_guidance;
use eframe::egui;
use egui::{Align2, Color32, CornerRadius, FontId, Rect, Sense, Stroke, StrokeKind, Vec2};
use glam::DVec3;
use sim_audio::SoundEvent;
use sim_core::{RuntimePart, SasMode, SimWorld, StageDeltaV, WarpMode};
use std::cell::RefCell;
use std::sync::atomic::{AtomicU64, Ordering};

thread_local! {
    /// Reusable per-frame scratch buffer for flight staging display (OPT-4: zero BTreeSet / Vec realloc!).
    static FLIGHT_STAGE_SCRATCH: RefCell<(Vec<u32>, Vec<StageDeltaV>)> =
        RefCell::new((Vec::with_capacity(8), Vec::with_capacity(8)));
}

/// Populate `out_stages` in-place from active `parts` and cached `prop_stages` without heap allocation!
fn fill_flight_stages_into(
    parts: &[RuntimePart],
    prop_stages: &[StageDeltaV],
    indices_buf: &mut Vec<u32>,
    out_stages: &mut Vec<StageDeltaV>,
) {
    indices_buf.clear();
    for p in parts {
        indices_buf.push(p.stage_index);
    }
    indices_buf.sort_unstable();
    indices_buf.dedup();
    out_stages.clear();
    for &s in indices_buf.iter() {
        let known = prop_stages.iter().find(|st| st.stage_index == s);
        out_stages.push(known.cloned().unwrap_or_else(|| empty_stage_dv(s)));
    }
}

impl OrbitalSimApp {
    /// Clean KSP 1 Flight & Map HUD (85%+ open sky & planet!).
    pub(super) fn draw_flight_hud(
        &mut self,
        ctx: &egui::Context,
        viewport_rect: Rect,
        map_vp: glam::Mat4,
    ) {
        if !self.ascent_helper_user_toggled {
            self.show_ascent_helper = viewport_rect.width() >= 1180.0;
        }
        if self.cached_flight_dv.is_none() {
            self.refresh_flight_dv_cache();
        }
        // SFS-style HUD mode (`F2` / `[HUD]` pill): 0 = Full, 1 = Minimal, 2 = Pure Cinematic.
        // A crash / landing summary always brings the full HUD back so its modal is never hidden.
        if self.mission_summary_open { self.hud_mode = 0; }
        let hud = self.hud_mode;
        let mut cycle_hud = false;
        let focus_id = self.effective_map_focus_id();
        let mut focus_change: Option<Option<String>> = None;
        let mut cycle_focus_dir: Option<bool> = None;

        let cached_stages: &[StageDeltaV] = self
            .cached_flight_dv
            .as_ref()
            .map(|dv| dv.stages.as_slice())
            .unwrap_or(&[]);
        let ordered_bodies: &[String] = &self.ordered_solar_bodies;
        let Some(world) = &mut self.world else {
            return;
        };
        prewarm_ground_track_map(world);
        world.autopilot.target_orbit_alt_m = self.target_orbit_alt_m;
        let telem = world.telemetry();
        // P0-4: Compute AscentGuidance ONCE per frame and reuse it for both Navball & 2D Ascent Helper!
        let guidance = compute_ascent_guidance(world, self.target_orbit_alt_m);
        let atmo_max = world
            .body()
            .atmosphere
            .as_ref()
            .map(|a| a.max_altitude_m)
            .unwrap_or(0.0);

        let mut staged_now = false;
        let mut ui_clicked = false;
        let mut request_save=false;
        let mut revert_to_vab=false;
        let mut revert_to_pad = false;
        let mut go_to_vab = false;
        let mut recover=false;let mut analyze_req=false;
        let mut toggle_map = false;
        let mut plant_flag_req = false;
        let mut run_science_req = false;
        let mut new_toast: Option<String> = None;

        // 1. Top-Center: Mechanical Altimeter + KSA-style AP / PE / VEL drum cluster (Full + Minimal)
        let mut top_y = 42.0_f32; // next free slot of the top-centre stack: drums → on-rails banner → map focus bar
        if hud < 2 {
            let altimeter = egui::Area::new(egui::Id::new("ksp_flight_altimeter"))
                .anchor(Align2::CENTER_TOP, Vec2::new(0.0, top_y))
                .show(ctx, |ui| draw_ksp_altimeter(ui, &telem, atmo_max));
            // Stay clear of the aero-stress banner that `flight_modals` pins at y = 96
            let stress_banner = hud == 0 && telem.aero_stress_ratio > 0.55 && !telem.vessel_destroyed && !telem.landed;
            top_y = altimeter.response.rect.bottom() + if stress_banner { 30.0 } else { 3.0 };
            let speed = if telem.altitude_m > 36_000.0 { telem.orbital_speed_m_s } else { telem.surface_speed_m_s };
            let drums = egui::Area::new(egui::Id::new("ksp_flight_orbit_drums"))
                .anchor(Align2::CENTER_TOP, Vec2::new(0.0, top_y))
                .interactable(false)
                .show(ctx, |ui| draw_orbit_drum_strip(ui, telem.orbit.apoapsis_alt_m, telem.orbit.periapsis_alt_m, speed));
            top_y = drums.response.rect.bottom() + 3.0;
        }

        // 2. Top-Left: Compact MET + Clickable Warp Chevrons + Smart Warp-To + Pause Pill
        let can_rails = world.can_on_rails_warp();
        let rails_reason = world.on_rails_block_reason().unwrap_or("Недоступно");
        let cur_warp_idx = world.warp_index;
        let warp_mode = world.effective_warp_mode();
        let warp_factor = world.effective_warp_factor();
        let met_s = telem.mission_time_s.max(0.0) as u64;
        let (hrs, mins, secs) = (met_s / 3600, (met_s % 3600) / 60, met_s % 60);

        if hud == 0 {
            egui::Area::new(egui::Id::new("ksp_flight_met_warp"))
                .anchor(Align2::LEFT_TOP, Vec2::new(8.0, 42.0))
                .show(ctx, |ui| {
                    egui::Frame::new()
                        .fill(PANEL_BG)
                        .stroke(Stroke::new(1.1_f32, BEZEL_LIGHT))
                        .corner_radius(CornerRadius::same(5))
                        .inner_margin(egui::Margin::symmetric(7, 4))
                        .show(ui, |ui| {
                            ui.horizontal(|ui| {
                                ui.spacing_mut().item_spacing = Vec2::new(3.0, 0.0);
                                ui.label(egui::RichText::new(format!("T+{hrs:02}:{mins:02}:{secs:02}")).monospace().strong().size(11.5).color(KSP_GREEN));
                                ui.separator();

                                let pause_lbl = if self.flight_paused { "▶" } else { "⏸" };
                                if ui.selectable_label(self.flight_paused, pause_lbl).on_hover_text("Pause / Resume [P]").clicked() {
                                    self.flight_paused = !self.flight_paused;
                                    ui_clicked = true;
                                }

                                for &(idx, lbl) in &WARP_CHEVRONS {
                                    let allowed = idx <= 2 || can_rails;
                                    let active = cur_warp_idx == idx;
                                    let active_col = if active {
                                        if warp_mode == WarpMode::OnRails { KSP_CYAN } else { KSP_GREEN }
                                    } else { TEXT_MUTED };
                                    let btn = egui::Button::new(
                                        egui::RichText::new(lbl).monospace().size(9.5).color(if allowed { active_col } else { BEZEL_DARK }),
                                    )
                                    .fill(if active { Color32::from_rgb(36, 48, 62) } else { Color32::TRANSPARENT })
                                    .min_size(Vec2::new(22.0, 18.0));

                                    let r = ui.add_enabled(allowed, btn);
                                    if idx > 2 && !can_rails {
                                        r.on_disabled_hover_text(rails_reason);
                                    } else if r.clicked() {
                                        world.warp_target_met_s = None;
                                        world.warp_index = idx;
                                        ui_clicked = true;
                                    }
                                }

                                ui.separator();
                                let can_ap = can_rails
                                    && world.orbit.valid
                                    && !world.orbit.is_hyperbolic
                                    && !world.vessel.landed
                                    && world.orbit.time_to_apoapsis_s > 20.0;
                                let ap_btn = egui::Button::new(egui::RichText::new("→Ap").monospace().size(9.2)).min_size(Vec2::new(28.0, 18.0));
                                if ui.add_enabled(can_ap, ap_btn).on_hover_text("Auto-warp to 15s before Apoapsis").on_disabled_hover_text(if !can_rails { rails_reason } else { "Нужна замкнутая орбита (T-Ap > 20s)" }).clicked() {
                                    if let Err(e) = world.warp_to_apoapsis() { new_toast = Some(e); }
                                    ui_clicked = true;
                                }
                                let can_node = can_rails && world.maneuver_node.is_some();
                                let nd_btn = egui::Button::new(egui::RichText::new("→Node").monospace().size(9.2)).min_size(Vec2::new(38.0, 18.0));
                                if ui.add_enabled(can_node, nd_btn).on_hover_text("Auto-warp to 30s before Maneuver Node").on_disabled_hover_text(if !can_rails { rails_reason } else { "Нет активного узла манёвра" }).clicked() {
                                    if let Err(e) = world.warp_to_maneuver_node() { new_toast = Some(e); }
                                    ui_clicked = true;
                                }
                                if world.warp_target_met_s.is_some() {
                                    let stop_btn = egui::Button::new(egui::RichText::new("STOP").monospace().strong().size(9.2).color(Color32::from_rgb(16, 18, 22))).fill(KSP_AMBER).min_size(Vec2::new(34.0, 18.0));
                                    if ui.add(stop_btn).on_hover_text("Cancel smart warp -> 1×").clicked() {
                                        world.cancel_warp_to();
                                        ui_clicked = true;
                                    }
                                }
                            });
                        });
                });
        }

        // On-Rails cyan banner so player ALWAYS sees why attitude/throttle are frozen & how to drop to 1×
        if warp_mode == WarpMode::OnRails && hud < 2 {
            egui::Area::new(egui::Id::new("ksp_on_rails_banner"))
                .anchor(Align2::CENTER_TOP, Vec2::new(0.0, top_y))
                .interactable(false)
                .show(ctx, |ui| {
                    egui::Frame::new()
                        .fill(Color32::from_rgba_unmultiplied(12, 30, 44, 232))
                        .stroke(Stroke::new(1.2_f32, KSP_CYAN))
                        .corner_radius(CornerRadius::same(10))
                        .inner_margin(egui::Margin::symmetric(10, 3))
                        .show(ui, |ui| {
                            ui.label(
                                egui::RichText::new(format!(
                                    "ON RAILS · {:.0}×  (управление заморожено — [,] или WASD для 1×)",
                                    warp_factor
                                ))
                                .monospace()
                                .strong()
                                .size(10.5)
                                .color(KSP_CYAN),
                            );
                        });
                });
            top_y += 26.0;
        }

        if hud == 0 {
            // 3. Left Edge: Slim Orange-Tabbed KSP 1 Staging Column (zero-alloc scratch + cached `flight_dv`!)
            let next_stage = world.vessel.next_stage.unwrap_or(0);

            let mut flight_stage_action: Option<StagingAction> = None;
            FLIGHT_STAGE_SCRATCH.with(|cell| {
                let mut scratch = cell.borrow_mut();
                let (ref mut idx_buf, ref mut rem_stages) = *scratch;
                fill_flight_stages_into(&world.vessel.parts, cached_stages, idx_buf, rem_stages);
                egui::Area::new(egui::Id::new("ksp_flight_staging"))
                    .anchor(Align2::LEFT_TOP, Vec2::new(8.0, 82.0))
                    .show(ctx, |ui| {
                        egui::ScrollArea::vertical()
                            .id_salt("flight_stage_scroll")
                            .max_height((viewport_rect.height() - 160.0).max(160.0))
                            .show(ui, |ui| {
                                flight_stage_action = draw_ksp_staging_column(
                                    ui,
                                    rem_stages,
                                    next_stage,
                                    telem.active_stage_fuel_frac,
                                    false,
                                );
                            });
                    });
            });
            if matches!(flight_stage_action, Some(StagingAction::TriggerStage)) {
                let prev_next = world.vessel.next_stage;
                world.trigger_stage();
                if world.vessel.next_stage != prev_next {
                    staged_now = true;
                }
            }

            // 4. Top-Right Slim Vertical KSP 1 App Toolbar
            let toolbar_w = 42.0;
            egui::Area::new(egui::Id::new("ksp_flight_app_toolbar"))
                .anchor(Align2::RIGHT_TOP, Vec2::new(-8.0, 42.0))
                .show(ctx, |ui| {
                    egui::Frame::new()
                        .fill(PANEL_BG)
                        .stroke(Stroke::new(1.1_f32, BEZEL_LIGHT))
                        .corner_radius(CornerRadius::same(6))
                        .inner_margin(egui::Margin::same(3))
                        .show(ui, |ui| {
                            ui.vertical(|ui| {
                                ui.spacing_mut().item_spacing = Vec2::new(0.0, 4.0);
                                let hud_pill = egui::Button::new(egui::RichText::new("HUD").monospace().size(8.5).color(KSP_CYAN))
                                    .fill(TILE_BG).stroke(Stroke::new(1.0_f32, BEZEL_DARK)).corner_radius(CornerRadius::same(7)).min_size(Vec2::new(34.0, 15.0));
                                if ui.add(hud_pill).on_hover_text("Cycle HUD: Full → Minimal → Cinematic [F2]").clicked() {
                                    cycle_hud = true;
                                }
                                if draw_toolbar_icon(ui, "2D", self.show_ascent_helper, KSP_CYAN, "2D Orbit Helper [H]").clicked() {
                                    self.show_ascent_helper = !self.show_ascent_helper;
                                    self.ascent_helper_user_toggled = true;
                                    ui_clicked = true;
                                }
                                if draw_toolbar_icon(ui, "TEL", self.show_telemetry_card, KSP_AMBER, "Telemetry Readout [I]").clicked() {
                                    self.show_telemetry_card = !self.show_telemetry_card;
                                    ui_clicked = true;
                                }
                                if draw_toolbar_icon(ui, "MAP", self.scene == AppScene::Map, KSP_GREEN, "3D Orbital Map [M]").clicked() {
                                    toggle_map = true;
                                }
                                if draw_toolbar_icon(ui, "TRK", self.show_ground_track, KSP_CYAN, "2D Ground Track Map [F3]").clicked() {
                                    self.show_ground_track = !self.show_ground_track;
                                    ui_clicked = true;
                                }
                                let mnv_on = self.show_maneuver_planner || world.maneuver_node.is_some();
                                if draw_toolbar_icon(ui, "MNV", mnv_on, Color32::from_rgb(122, 162, 255), "Maneuver Node & Transfer Planner").clicked() {
                                    self.show_maneuver_planner = !self.show_maneuver_planner;
                                    ui_clicked = true;
                                }
                                if draw_toolbar_icon(ui, "RCS", telem.rcs_enabled, KSP_CYAN, "Toggle 6DOF RCS Thrusters [U] (H/N/I/J/K/L translation)").clicked() {
                                    world.toggle_rcs();
                                    ui_clicked = true;
                                }
                                if draw_toolbar_icon(ui, "SOL", world.solar_deployed, KSP_AMBER, "Deploy / Retract Solar Arrays (charges EC in sunlight)").clicked() {
                                    world.toggle_solar_panels();
                                    ui_clicked = true;
                                }
                                if draw_toolbar_icon(ui, "DCK", self.show_fleet_docking || telem.tracked_vessel_count > 1, KSP_GREEN, "Fleet, Rendezvous, EVA & Docking Control").clicked() {
                                    self.show_fleet_docking = !self.show_fleet_docking;
                                    ui_clicked = true;
                                }
                                if draw_toolbar_icon(ui, "SCI", self.show_career_drawer, KSP_CYAN, "Science, Contracts, Tech Tree & Surface Flags").clicked() {
                                    self.show_career_drawer = !self.show_career_drawer;
                                    ui_clicked = true;
                                }
                                if telem.has_landing_legs {
                                    let leg_tip = if telem.landing_legs_deployed { "Landing Legs DEPLOYED — click or [L] to retract" } else { "Landing Legs RETRACTED — click or [L] to deploy" };
                                    if draw_toolbar_icon(ui, "LEG", telem.landing_legs_deployed, KSP_AMBER, leg_tip).clicked() {
                                        world.toggle_landing_legs();
                                        ui_clicked = true;
                                    }
                                }
                                ui.separator();
                                if draw_toolbar_icon(ui, "F5", false, KSP_GREEN, "Quicksave Flight State [F5]").clicked()

                                {
                                    request_save=true;
                                    ui_clicked = true;
                                }
                                if draw_toolbar_icon(ui, "PAD", false, KSP_ORANGE_BRIGHT, "Revert to Launchpad").clicked() { revert_to_pad = true; }
                                if draw_toolbar_icon(ui, "VAB", false, TEXT_BRIGHT, "Return to VAB").clicked() { go_to_vab = true; }
                            });
                        });
                });

            // 5. Optional 2D Orbit / Ascent Helper (reuses already-computed `&guidance`!)
            let mut right_drawer_bottom = 42.0_f32;
            if self.show_ascent_helper {
                let helper_resp = egui::Area::new(egui::Id::new("ksp_flight_ascent_helper"))
                    .anchor(Align2::RIGHT_TOP, Vec2::new(-(toolbar_w + 16.0), 42.0))
                    .show(ctx, |ui| {
                        egui::Frame::new()
                            .fill(Color32::from_rgba_unmultiplied(12, 16, 24, 224))
                            .stroke(Stroke::new(1.1_f32, BEZEL_LIGHT))
                            .corner_radius(CornerRadius::same(6))
                            .inner_margin(egui::Margin::same(6))
                            .show(ui, |ui| {
                                ui.set_width(276.0);
                                ui.horizontal(|ui| {
                                    ui.label(egui::RichText::new("Target:").small().color(TEXT_MUTED));
                                    for km in TARGET_ORBIT_PRESETS_KM {
                                        let alt_m = km * 1000.0;
                                        let selected = (self.target_orbit_alt_m - alt_m).abs() < 500.0;
                                        if ui
                                            .selectable_label(
                                                selected,
                                                egui::RichText::new(format!("{km:.0}k"))
                                                    .monospace()
                                                    .size(10.0),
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
                                            if ui.small_button("×").clicked() {
                                                self.show_ascent_helper = false;
                                                self.ascent_helper_user_toggled = true;
                                                ui_clicked = true;
                                            }
                                        },
                                    );
                                });
                                ui.add_space(2.0);
                                draw_ascent_helper_2d_with_guidance(
                                    ui,
                                    world,
                                    &guidance,
                                    self.target_orbit_alt_m,
                                    272.0,
                                );
                            });
                    });
                right_drawer_bottom = helper_resp.response.rect.bottom() + 8.0;
            }

            // 6. Telemetry / Maneuver / Fleet-Docking drawers & 11-body Map Focus HUD
            if self.show_telemetry_card {
                super::flight_drawers::draw_telemetry_card(
                    ctx,
                    &telem,
                    toolbar_w,
                    right_drawer_bottom,
                    &mut self.show_telemetry_card,
                    &mut ui_clicked,
                );
            }

            if self.show_maneuver_planner || (self.scene == AppScene::Map && world.maneuver_node.is_some()) {
                super::flight_drawers::draw_maneuver_planner_drawer(
                    ctx,
                    world,
                    &telem,
                    toolbar_w,
                    right_drawer_bottom,
                    &mut self.show_maneuver_planner,
                    &mut self.interplanetary_plan,
                    &mut ui_clicked,
                    &mut new_toast,
                );
            }

            if self.show_fleet_docking {
                super::flight_drawers::draw_fleet_docking_drawer(
                    ctx,
                    world,
                    &telem,
                    &mut self.show_fleet_docking,
                    &mut plant_flag_req,
                    &mut run_science_req,
                    &mut analyze_req,
                    &mut ui_clicked,
                    &mut new_toast,
                );
            }
            if self.show_ground_track {
                draw_ground_track_window(ctx, world, &self.career.flags, &mut self.show_ground_track);
            }
        } else if draw_hud_mode_corner(ctx, hud) {
            cycle_hud = true;
        }
        // Flight-of-Nova docking reticle: auto-appears bottom-right inside 1.5 km (unless the DCK drawer shows it)
        if hud < 2 && !(hud == 0 && self.show_fleet_docking) {
            super::flight_drawers::draw_docking_overlay(ctx, world, if hud == 0 { 58.0 } else { 8.0 });
        }

        if self.scene == AppScene::Map && hud == 0 {
            super::flight_drawers::draw_map_focus_hud(ctx, world, &focus_id, ordered_bodies, top_y, &mut focus_change, &mut cycle_focus_dir, &mut ui_clicked);
        }
        if self.scene == AppScene::Map && hud < 2 {
            super::viewport::with_cached_map_helio(world, |helio| {
                super::flight_drawers::draw_map_overlay_badges(ctx, world, &telem, &focus_id, viewport_rect, map_vp, Some(helio));
            });
        }

        // 7. Bottom-Center: Navball + Vertical Throttle + SAS Pills + Auto-Orbit [G]
        let (nav_target_pitch, nav_target_heading) = if guidance.phase_label == "STABLE ORBIT ✓" {
            (None, 90.0)
        } else if guidance.phase_label == "REENTRY" {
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

        if hud < 2 {
            egui::Area::new(egui::Id::new("ksp_flight_navball"))
                .anchor(Align2::CENTER_BOTTOM, Vec2::new(0.0, -6.0))
                .show(ctx, |ui| {
                    egui::Frame::new()
                        .fill(PANEL_BG)
                        .stroke(Stroke::new(1.2_f32, BEZEL_LIGHT))
                        .corner_radius(CornerRadius::same(8))
                        .inner_margin(egui::Margin::symmetric(8, 6))
                        .show(ui, |ui| {
                            ui.set_max_size(Vec2::new(352.0, 194.0));
                            ui.horizontal(|ui| {
                                ui.spacing_mut().item_spacing = Vec2::new(8.0, 0.0);

                                // Vertical throttle bar
                                ui.vertical(|ui| {
                                    ui.set_width(34.0);
                                    ui.label(
                                        egui::RichText::new("THR")
                                            .monospace()
                                            .size(9.0)
                                            .color(TEXT_MUTED),
                                    );
                                    let mut thr = world.vessel.throttle as f32;
                                    ui.scope(|ui| {
                                        ui.style_mut().spacing.slider_width = 110.0;
                                        ui.add(
                                            egui::Slider::new(&mut thr, 0.0..=1.0)
                                                .vertical()
                                                .show_value(false),
                                        );
                                    });
                                    world.vessel.throttle = thr as f64;
                                    ui.label(
                                        egui::RichText::new(format!("{:3.0}%", thr * 100.0))
                                            .monospace()
                                            .size(9.5)
                                            .color(KSP_ORANGE_BRIGHT),
                                    );
                                });

                                // Center Navball + speed header
                                ui.vertical(|ui| {
                                    ui.set_width(176.0);
                                    ui.spacing_mut().item_spacing = Vec2::new(0.0, 2.0);
                                    let in_orbit_ref = telem.altitude_m > 36_000.0;
                                    let (spd_lbl, spd_val) = if in_orbit_ref {
                                        ("ORBIT", telem.orbital_speed_m_s)
                                    } else {
                                        ("SURF", telem.surface_speed_m_s)
                                    };
                                    ui.label(
                                        egui::RichText::new(format!("{spd_lbl} {spd_val:6.1} m/s"))
                                            .monospace()
                                            .strong()
                                            .size(10.5)
                                            .color(KSP_GREEN),
                                    );
                                    if let (Some(rem_dv), Some(t_node)) = (
                                        telem.maneuver_remaining_dv_m_s,
                                        telem.maneuver_time_to_node_s,
                                    ) {
                                        let bt = telem.maneuver_burn_time_s.unwrap_or(0.0);
                                        ui.label(
                                            egui::RichText::new(format!(
                                                "MNVR {rem_dv:5.0}m/s · T{:+.0}s ({bt:.0}s)",
                                                -t_node
                                            ))
                                            .monospace()
                                            .size(9.2)
                                            .color(Color32::from_rgb(130, 174, 255)),
                                        );
                                    }
                                    draw_navball_with_guidance(
                                        ui,
                                        &telem,
                                        nav_target_pitch,
                                        nav_target_heading,
                                    );
                                });

                                // SAS pills + Auto-Orbit [G]
                                ui.vertical(|ui| {
                                    ui.spacing_mut().item_spacing = Vec2::new(4.0, 4.0);
                                    ui.label(
                                        egui::RichText::new("SAS")
                                            .monospace()
                                            .strong()
                                            .size(9.5)
                                            .color(KSP_CYAN),
                                    );
                                    let nose = (world.vessel.rot * DVec3::Y).normalize();
                                    let modes = [
                                        [(SasMode::Off, "OFF"), (SasMode::Hold, "HOLD")],
                                        [(SasMode::Prograde, "PRO"), (SasMode::Retrograde, "RETRO")],
                                        [
                                            (SasMode::RadialOut, "RAD"),
                                            if world.maneuver_node.is_some() {
                                                (SasMode::Maneuver, "NODE")
                                            } else {
                                                (SasMode::Normal, "NRM")
                                            },
                                        ],
                                    ];
                                    for row in modes {
                                        ui.horizontal(|ui| {
                                            ui.spacing_mut().item_spacing = Vec2::new(3.0, 0.0);
                                            for (mode, lbl) in row {
                                                let active = world.sas.mode == mode;
                                                let btn = egui::Button::new(
                                                    egui::RichText::new(lbl)
                                                        .monospace()
                                                        .size(9.5)
                                                        .color(if active {
                                                            Color32::from_rgb(14, 20, 26)
                                                        } else {
                                                            TEXT_BRIGHT
                                                        }),
                                                )
                                                .fill(if active { KSP_CYAN } else { TILE_BG })
                                                .min_size(Vec2::new(44.0, 22.0));
                                                if ui.add(btn).clicked() {
                                                    world.sas.set_mode(mode, nose);
                                                    // Clicking any SAS mode hands attitude control from Auto-Orbit back to SAS!
                                                    if world.autopilot.enabled {
                                                        world.autopilot.enabled = false;
                                                        new_toast = Some(format!(
                                                            "SAS: {} (Auto-Orbit OFF)",
                                                            mode.label()
                                                        ));
                                                    }
                                                    if world.maneuver_auto_execute && mode != SasMode::Maneuver {
                                                        world.maneuver_auto_execute = false;
                                                    }
                                                    if world.suicide_burn_enabled {
                                                        world.suicide_burn_enabled = false;
                                                    }
                                                    ui_clicked = true;
                                                }
                                            }
                                        });
                                    }

                                    ui.add_space(4.0);
                                    let ap_on = world.autopilot.enabled;
                                    let ap_txt = if ap_on {
                                        format!("AP: {}", short_ap_phase(world.autopilot.phase))
                                    } else {
                                        "Auto-Orbit [G]".into()
                                    };
                                    let ap_btn = egui::Button::new(
                                        egui::RichText::new(ap_txt)
                                            .monospace()
                                            .strong()
                                            .size(10.0)
                                            .color(if ap_on {
                                                Color32::from_rgb(14, 24, 16)
                                            } else {
                                                TEXT_BRIGHT
                                            }),
                                    )
                                    .fill(if ap_on { KSP_GREEN } else { TILE_BG })
                                    .stroke(Stroke::new(
                                        1.0_f32,
                                        if ap_on { KSP_GREEN } else { KSP_ORANGE },
                                    ))
                                    .min_size(Vec2::new(91.0, 26.0));
                                    if ui.add(ap_btn).clicked() {
                                        world.autopilot.enabled = !world.autopilot.enabled;
                                        world.autopilot.target_orbit_alt_m = self.target_orbit_alt_m;
                                        if world.autopilot.enabled && world.vessel.landed {
                                            world.autopilot.reset();
                                        }
                                        ui_clicked = true;
                                    }
                                });
                            });
                        });
                });
        }

        // 8-10. Aero stress banner, zero-clone Flight Event Feed & Mission Summary Modal (Full HUD only)
        if hud == 0 {
            super::flight_modals::draw_flight_alerts_and_modals(
                ctx,
                world,
                &telem,
                &mut self.mission_summary_open,
                &mut self.mission_summary_dismissed,
                &mut revert_to_pad,
                &mut revert_to_vab,
                &mut recover,
                &mut ui_clicked,
            );
        }

        // Apply deferred actions outside mutable `world` borrow
        if staged_now { self.refresh_flight_dv_cache(); }
        if let Some(msg) = new_toast { self.toast_message = msg; }
        if cycle_hud { self.cycle_hud_mode(); }
        if plant_flag_req { self.plant_surface_flag_now(); }
        if run_science_req { self.run_all_onboard_science(); }
        if analyze_req {
            self.toast_message=self.world.as_mut().unwrap().analyze_surface_samples(&mut self.career).unwrap_or_else(|e|e);
            self.save_career();
        }
        if recover {self.toast_message=self.recover_vehicle().unwrap_or_else(|e|e);}
        if let Some(dir) = cycle_focus_dir { self.cycle_map_focus(dir); }
        else if let Some(target_opt) = focus_change { self.set_map_focus(target_opt); }
        if staged_now || ui_clicked { self.audio.trigger(SoundEvent::UiClick); }
        if toggle_map {
            self.scene = match self.scene {
                AppScene::Flight => AppScene::Map,
                AppScene::Map => AppScene::Flight,
                AppScene::Hangar => AppScene::Hangar,
            };
            self.audio.trigger(SoundEvent::UiClick);
        }
        if request_save {self.trigger_quicksave();}
        if revert_to_pad { self.revert(true); }
        if revert_to_vab { self.revert(false); }
        if go_to_vab {
            self.scene = AppScene::Hangar;
            self.audio.trigger(SoundEvent::UiClick);
        }
    }

    /// Cycle the SFS-style HUD mode `Full → Minimal → Cinematic → Full` (`F2` key / `[HUD]` pill).
    pub(super) fn cycle_hud_mode(&mut self) {
        self.hud_mode = (self.hud_mode + 1) % 3;
        self.toast_message = format!("HUD: {}", ["Full", "Minimal [F2]", "Cinematic — F2 / Esc restores"][self.hud_mode as usize]);
        self.audio.trigger(SoundEvent::UiClick);
    }
}

fn draw_toolbar_icon(ui: &mut egui::Ui, glyph: &str, active: bool, accent: Color32, tooltip: &str) -> egui::Response {
    let (rect, resp) = ui.allocate_exact_size(Vec2::splat(34.0), Sense::click());
    if ui.is_rect_visible(rect) {
        let p = ui.painter_at(rect);
        let bg = if active { Color32::from_rgb(38, 52, 68) } else if resp.hovered() { TILE_BG_HOVER } else { TILE_BG };
        let border = Stroke::new(if active { 1.5_f32 } else { 1.0_f32 }, if active { accent } else { BEZEL_DARK });
        p.rect_filled(rect, CornerRadius::same(4), bg);
        p.rect_stroke(rect, CornerRadius::same(4), border, StrokeKind::Inside);
        p.text(rect.center(), Align2::CENTER_CENTER, glyph, FontId::proportional(15.0), if active { accent } else { TEXT_BRIGHT });
    }
    resp.on_hover_text(tooltip)
}

/// Sample the Ground Track terrain map of the current body on a worker thread ahead of time (once per body
/// and catalog revision), so opening `TRK` or crossing into a new SOI never stalls a frame on PQS sampling.
fn prewarm_ground_track_map(world: &SimWorld) {
    static WARMED_KEY: AtomicU64 = AtomicU64::new(0);
    let key = egui::Id::new((&world.body_id, world.catalog.revision)).value();
    if WARMED_KEY.swap(key, Ordering::Relaxed) != key {
        let (body, pad_up, revision) = (world.body().clone(), world.launchpad_up_body_fixed, world.catalog.revision);
        std::thread::spawn(move || drop(body_surface_map(&body, pad_up, revision)));
    }
}

/// Six-character drum formatting of a distance: `0135.2 KM` -> `012345 KM` -> `0012.3 Mm` (megametres).
pub(super) fn drum_distance(m: f64) -> (String, &'static str) {
    let km = m / 1000.0;
    if !m.is_finite() {
        ("ESCAPE".into(), "")
    } else if km.abs() < 9_999.95 {
        (format!("{km:06.1}"), "KM")
    } else if km.abs() < 999_999.5 {
        (format!("{km:06.0}"), "KM")
    } else {
        (format!("{:06.1}", km / 1000.0), "Mm")
    }
}

/// Compact `AP / PE / VEL` drum cluster that sits directly under the altimeter.
fn draw_orbit_drum_strip(ui: &mut egui::Ui, ap_alt_m: f64, pe_alt_m: f64, speed_m_s: f64) {
    egui::Frame::new()
        .fill(PANEL_BG)
        .stroke(Stroke::new(1.1_f32, BEZEL_LIGHT))
        .corner_radius(CornerRadius::same(5))
        .inner_margin(egui::Margin::symmetric(7, 3))
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 8.0;
                let ((ap, ap_unit), (pe, pe_unit)) = (drum_distance(ap_alt_m), drum_distance(pe_alt_m));
                draw_drum_readout(ui, "AP", &ap, ap_unit, KSP_CYAN);
                draw_drum_readout(ui, "PE", &pe, pe_unit, KSP_AMBER);
                let vel = if speed_m_s < 9_999.95 { format!("{speed_m_s:06.1}") } else { format!("{speed_m_s:06.0}") };
                draw_drum_readout(ui, "VEL", &vel, "M/S", KSP_GREEN);
            });
        });
}

/// Tiny `[HUD]` mode pill: top-right in Minimal, a fading bottom-right hint in Cinematic (fully gone after
/// ~4.5 s for clean screenshots). Returns `true` when clicked.
fn draw_hud_mode_corner(ctx: &egui::Context, mode: u8) -> bool {
    let (now, since_id) = (ctx.input(|i| i.time), egui::Id::new("hud_mode_since"));
    let (prev_mode, since) = ctx.data(|d| d.get_temp::<(u8, f64)>(since_id)).unwrap_or((mode, now));
    let since = if prev_mode == mode { since } else { now };
    ctx.data_mut(|d| d.insert_temp(since_id, (mode, since)));
    let fade = if mode == 2 { (1.0 - ((now - since) as f32 - 3.0) / 1.5).clamp(0.0, 1.0) } else { 1.0 };
    if fade <= 0.0 { return false; }
    let (anchor, offset, text) = if mode == 2 {
        (Align2::RIGHT_BOTTOM, Vec2::new(-8.0, -8.0), "F2 · HUD")
    } else {
        (Align2::RIGHT_TOP, Vec2::new(-8.0, 42.0), "HUD · MIN")
    };
    let pill = egui::Button::new(egui::RichText::new(text).monospace().size(8.5).color(KSP_CYAN.gamma_multiply(fade)))
        .fill(TILE_BG.gamma_multiply(fade * 0.9))
        .stroke(Stroke::new(1.0_f32, BEZEL_LIGHT.gamma_multiply(fade)))
        .corner_radius(CornerRadius::same(8))
        .min_size(Vec2::new(34.0, 15.0));
    egui::Area::new(egui::Id::new("ksp_hud_mode_pill"))
        .anchor(anchor, offset)
        .show(ctx, |ui| ui.add(pill).on_hover_text("Cycle HUD: Full → Minimal → Cinematic [F2]").clicked())
        .inner
}
