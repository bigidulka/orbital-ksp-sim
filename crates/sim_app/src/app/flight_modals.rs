use super::{
    BEZEL_DARK, KSP_AMBER, KSP_CYAN, KSP_GREEN, KSP_RED, TEXT_BRIGHT, TEXT_MUTED,
};
use eframe::egui;
use egui::{Align2, Color32, CornerRadius, Stroke, Vec2};
use sim_core::{FlightEventKind, FlightTelemetry, SimWorld};

/// Aero structural bending stress banner, zero-clone Flight Event Feed (P2-2),
/// and Mission Summary / Recover / Revert modal.
pub(super) fn draw_flight_alerts_and_modals(
    ctx: &egui::Context,
    world: &SimWorld,
    telem: &FlightTelemetry,
    mission_summary_open: &mut bool,
    mission_summary_dismissed: &mut bool,
    revert_to_pad: &mut bool,
    revert_to_vab: &mut bool,
    go_to_vab: &mut bool,
    ui_clicked: &mut bool,
) {
    // 1. Aero Structural Stress Warning
    if telem.aero_stress_ratio > 0.55 && !telem.vessel_destroyed && !telem.landed {
        let stress_pct = (telem.aero_stress_ratio * 100.0).min(199.0);
        let col = if telem.aero_stress_ratio > 0.85 {
            KSP_RED
        } else {
            KSP_AMBER
        };
        egui::Area::new(egui::Id::new("ksp_aero_stress_warn"))
            .anchor(Align2::CENTER_TOP, Vec2::new(0.0, 96.0))
            .interactable(false)
            .show(ctx, |ui| {
                egui::Frame::new()
                    .fill(Color32::from_rgba_unmultiplied(44, 14, 12, 224))
                    .stroke(Stroke::new(1.4_f32, col))
                    .corner_radius(CornerRadius::same(6))
                    .inner_margin(egui::Margin::symmetric(12, 4))
                    .show(ui, |ui| {
                        ui.label(
                            egui::RichText::new(format!(
                                "! AERO BENDING STRESS {stress_pct:.0}% — ALIGN PROGRADE !"
                            ))
                            .monospace()
                            .strong()
                            .size(11.5)
                            .color(col),
                        );
                    });
            });
    }

    // 2. Flight Event Feed (P2-2: borrows `&world.events[recent_start..]` directly — zero Vec clone!)
    if !world.events.is_empty() {
        let recent_start = world.events.len().saturating_sub(4);
        let recent_slice = &world.events[recent_start..];
        egui::Area::new(egui::Id::new("ksp_flight_event_feed"))
            .anchor(Align2::LEFT_BOTTOM, Vec2::new(8.0, -8.0))
            .interactable(false)
            .show(ctx, |ui| {
                egui::Frame::new()
                    .fill(Color32::from_rgba_unmultiplied(12, 16, 22, 188))
                    .stroke(Stroke::new(1.0_f32, BEZEL_DARK))
                    .corner_radius(CornerRadius::same(5))
                    .inner_margin(egui::Margin::symmetric(8, 5))
                    .show(ui, |ui| {
                        ui.set_max_width(340.0);
                        for ev in recent_slice {
                            let col = match ev.kind {
                                FlightEventKind::VesselDestroyed
                                | FlightEventKind::PartDestroyed
                                | FlightEventKind::StructuralFailure
                                | FlightEventKind::Impact => KSP_RED,
                                FlightEventKind::Overheat => KSP_AMBER,
                                FlightEventKind::Touchdown
                                | FlightEventKind::Splashdown
                                | FlightEventKind::ParachuteDeployed => KSP_GREEN,
                                FlightEventKind::LandingGear
                                | FlightEventKind::Liftoff
                                | FlightEventKind::SoiTransition
                                | FlightEventKind::ManeuverComplete | FlightEventKind::ManeuverHandover => KSP_CYAN,
                                FlightEventKind::Stage => TEXT_MUTED,
                            };
                            let t_s = ev.time_s.max(0.0) as u64;
                            ui.label(
                                egui::RichText::new(format!(
                                    "T+{:02}:{:02} {}",
                                    t_s / 60,
                                    t_s % 60,
                                    ev.message
                                ))
                                .monospace()
                                .size(9.8)
                                .color(col),
                            );
                        }
                    });
            });
    }

    // 3. KSP Mission Summary Modal
    if *mission_summary_open {
        let stats = &world.mission_stats;
        let (title, accent) = if world.vessel.destroyed {
            ("MISSION FAILED — VESSEL DESTROYED", KSP_RED)
        } else if world.vessel.splashed {
            ("SPLASHDOWN COMPLETE — READY TO RECOVER", KSP_CYAN)
        } else {
            ("TOUCHDOWN COMPLETE — READY TO RECOVER", KSP_GREEN)
        };
        let met_total = world.mission_time_s.max(0.0) as u64;
        let dv_used = world.vessel.total_dv_expended_m_s;

        egui::Window::new(egui::RichText::new(title).strong().color(accent))
            .id(egui::Id::new("ksp_mission_summary_modal"))
            .anchor(Align2::CENTER_CENTER, Vec2::ZERO)
            .collapsible(false)
            .resizable(false)
            .frame(
                egui::Frame::new()
                    .fill(Color32::from_rgba_unmultiplied(16, 20, 28, 246))
                    .stroke(Stroke::new(1.6_f32, accent))
                    .corner_radius(CornerRadius::same(8))
                    .inner_margin(egui::Margin::same(14)),
            )
            .show(ctx, |ui| {
                ui.set_width(370.0);
                ui.monospace(
                    egui::RichText::new(format!(
                        "Vessel:        {}\nMission Time:  {:02}:{:02}:{:02}\nMax Altitude:  {:8.2} km\nMax Speed:     {:8.1} m/s\nMax G-Load:    {:8.2} G\nMax-Q:         {:8.1} kPa\nPeak Temp:     {:8.0} K\nΔv Expended:   {:8.0} m/s\nStages Fired:  {}   |   Parts Lost: {}\nMilestones:    Space [{}]   Orbit [{}]",
                        world.vessel.name,
                        met_total / 3600,
                        (met_total % 3600) / 60,
                        met_total % 60,
                        stats.max_altitude_m / 1000.0,
                        stats.max_speed_m_s,
                        stats.max_gee,
                        stats.max_q_pa / 1000.0,
                        stats.max_temp_k,
                        dv_used,
                        stats.stages_fired,
                        stats.parts_lost,
                        if stats.reached_space { "YES" } else { "NO" },
                        if stats.achieved_orbit { "YES" } else { "NO" },
                    ))
                    .size(11.0)
                    .color(TEXT_BRIGHT),
                );
                ui.add_space(10.0);
                ui.separator();
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing = Vec2::new(8.0, 0.0);
                    if !world.vessel.destroyed && (world.vessel.landed || world.vessel.splashed) {
                        let rec_btn = egui::Button::new(
                            egui::RichText::new("Recover to VAB")
                                .strong()
                                .color(Color32::from_rgb(14, 24, 16)),
                        )
                        .fill(KSP_GREEN);
                        if ui.add(rec_btn).clicked() {
                            *mission_summary_open = false;
                            *go_to_vab = true;
                        }
                    }
                    if ui.button("Revert to Launchpad").clicked() {
                        *mission_summary_open = false;
                        *revert_to_pad = true;
                    }
                    if ui.button("Revert to VAB").clicked() {
                        *mission_summary_open = false;
                        *revert_to_vab = true;
                    }
                    if ui.button("Continue").clicked() {
                        *mission_summary_open = false;
                        *mission_summary_dismissed = true;
                        *ui_clicked = true;
                    }
                });
            });
    }
}
