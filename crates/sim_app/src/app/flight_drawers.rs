use super::ground_track_hud::{docking_alignment_for, draw_docking_alignment_hud};
use super::{
    BEZEL_DARK, BEZEL_LIGHT, KSP_AMBER, KSP_CYAN, KSP_GREEN, KSP_ORANGE_BRIGHT, KSP_RED, PANEL_BG,
    TEXT_BRIGHT, TEXT_MUTED, TILE_BG,
};
use crate::scene::{map_scale_for_body, project_to_screen};
use eframe::egui;
use egui::{Align2, Color32, CornerRadius, FontId, Rect, Stroke, StrokeKind, Vec2};
use glam::{DVec3, Vec3};
use sim_core::{
    body_soi_radius_m, plan_interplanetary_transfer, FlightTelemetry, InterplanetaryTransferPlan,
    SasMode, SimWorld,
};
use std::collections::HashMap;

/// Optional Telemetry Readout Card (opened via `TEL` / `[I]`).
pub(super) fn draw_telemetry_card(
    ctx: &egui::Context,
    telem: &FlightTelemetry,
    toolbar_w: f32,
    right_drawer_bottom: f32,
    show_telemetry_card: &mut bool,
    ui_clicked: &mut bool,
) {
    egui::Area::new(egui::Id::new("ksp_flight_telemetry_card"))
        .anchor(
            Align2::RIGHT_TOP,
            Vec2::new(-(toolbar_w + 16.0), right_drawer_bottom),
        )
        .show(ctx, |ui| {
            egui::Frame::new()
                .fill(PANEL_BG)
                .stroke(Stroke::new(1.1_f32, BEZEL_LIGHT))
                .corner_radius(CornerRadius::same(6))
                .inner_margin(egui::Margin::same(8))
                .show(ui, |ui| {
                    ui.set_width(250.0);
                    ui.horizontal(|ui| {
                        ui.strong(egui::RichText::new("Telemetry").color(KSP_AMBER));
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if ui.small_button("×").clicked() {
                                *show_telemetry_card = false;
                                *ui_clicked = true;
                            }
                        });
                    });
                    ui.separator();
                    let ap_str = if telem.orbit.apoapsis_alt_m.is_finite() { format!("{:7.2} km", telem.orbit.apoapsis_alt_m / 1000.0) } else { "ESCAPE".into() };
                    let pe_str = if telem.orbit.periapsis_alt_m.is_finite() { format!("{:7.2} km", telem.orbit.periapsis_alt_m / 1000.0) } else { "N/A".into() };
                    let t_ap = if telem.orbit.time_to_apoapsis_s.is_finite() { telem.orbit.time_to_apoapsis_s } else { 0.0 };
                    ui.monospace(
                        egui::RichText::new(format!(
                            "Ap:      {ap_str}\nPe:      {pe_str}\nEcc:     {:7.4}  Inc {:5.2}°\nT-Ap:    {:6.1} s\nSrf/Orb: {:5.0} / {:5.0} m/s\nMach/Q:  M{:4.2} | {:5.1} kPa\nTemp:    {:5.0} K  (MaxQ {:.1})\nThrust:  {:5.0} kN | Isp {:.0}s\nTWR:     {:5.2}   | Mass {:.2}t\nRem Δv:  {:5.0} m/s",
                            telem.orbit.eccentricity, telem.orbit.inclination_rad.to_degrees(), t_ap,
                            telem.surface_speed_m_s, telem.orbital_speed_m_s, telem.aero.mach,
                            telem.aero.dynamic_pressure_pa / 1000.0, telem.aero.max_part_temp_k,
                            telem.aero.max_q_pa / 1000.0, telem.thrust_n / 1000.0, telem.isp_s,
                            telem.twr_current, telem.wet_mass_kg / 1000.0, telem.remaining_dv_vac_m_s,
                        ))
                        .size(10.5)
                        .color(TEXT_BRIGHT),
                    );
                });
        });
}

/// Maneuver Node & Dynamic Child-Moon / Interplanetary Transfer Planner.
#[allow(clippy::too_many_arguments)]
pub(super) fn draw_maneuver_planner_drawer(
    ctx: &egui::Context,
    world: &mut SimWorld,
    telem: &FlightTelemetry,
    toolbar_w: f32,
    right_drawer_bottom: f32,
    show_maneuver_planner: &mut bool,
    interplanetary_plan: &mut Option<InterplanetaryTransferPlan>,
    ui_clicked: &mut bool,
    new_toast: &mut Option<String>,
) {
    // Dynamically list all child bodies orbiting current primary (sorted by SMA)
    let mut child_targets: Vec<(String, String, f64)> = world
        .catalog
        .bodies
        .values()
        .filter(|b| b.parent_id.as_deref() == Some(world.body_id.as_str()))
        .map(|b| (b.id.clone(), b.name.clone(), b.orbit.as_ref().map(|o| o.semi_major_axis_m).unwrap_or(0.0)))
        .collect();
    child_targets.sort_by(|a, b| a.2.partial_cmp(&b.2).unwrap_or(std::cmp::Ordering::Equal));

    // Sibling planets orbiting the root star (e.g. Pyros, Cythera, Ares, Jovian when around Terran)
    let origin_body_cloned = world.body().clone();
    let star_body_opt = origin_body_cloned
        .parent_id
        .as_deref()
        .and_then(|pid| world.catalog.body(pid))
        .filter(|p| p.parent_id.is_none())
        .cloned();
    let sibling_planets: Vec<(String, String)> = if let Some(ref star) = star_body_opt {
        let mut sibs: Vec<(String, String, f64)> = world
            .catalog
            .bodies
            .values()
            .filter(|b| b.parent_id.as_deref() == Some(star.id.as_str()) && b.id != world.body_id)
            .map(|b| (b.id.clone(), b.name.clone(), b.orbit.as_ref().map(|o| o.semi_major_axis_m).unwrap_or(0.0)))
            .collect();
        sibs.sort_by(|a, b| a.2.partial_cmp(&b.2).unwrap_or(std::cmp::Ordering::Equal));
        sibs.into_iter().map(|(id, name, _)| (id, name)).collect()
    } else {
        Vec::new()
    };
    let mut ip_target_req: Option<String> = None;

    egui::Area::new(egui::Id::new("ksp_maneuver_planner_card"))
        .anchor(
            Align2::RIGHT_TOP,
            Vec2::new(-(toolbar_w + 16.0), right_drawer_bottom),
        )
        .show(ctx, |ui| {
            egui::Frame::new()
                .fill(PANEL_BG)
                .stroke(Stroke::new(1.2_f32, Color32::from_rgb(106, 152, 255)))
                .corner_radius(CornerRadius::same(6))
                .inner_margin(egui::Margin::same(8))
                .show(ui, |ui| {
                    ui.set_width(276.0);
                    ui.horizontal(|ui| {
                        ui.strong(
                            egui::RichText::new(format!("MANEUVER · {}", telem.body_name))
                                .color(Color32::from_rgb(122, 168, 255)),
                        );
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if ui.small_button("×").clicked() {
                                *show_maneuver_planner = false;
                                *ui_clicked = true;
                            }
                        });
                    });
                    ui.separator();

                    if world.maneuver_node.is_none() {
                        ui.horizontal_wrapped(|ui| {
                            for (cid, cname, _) in &child_targets {
                                if ui.button(format!("Transfer → {cname}")).clicked() {
                                    let _ = world.plan_lunar_transfer(cid);
                                    *ui_clicked = true;
                                }
                            }
                            if ui.button("+ Node at Ap").clicked() {
                                let t_ap = if world.orbit.time_to_apoapsis_s.is_finite()
                                    && world.orbit.time_to_apoapsis_s > 10.0
                                {
                                    world.mission_time_s + world.orbit.time_to_apoapsis_s
                                } else {
                                    world.mission_time_s + 120.0
                                };
                                world.set_maneuver_node(t_ap, 100.0, 0.0, 0.0);
                                *ui_clicked = true;
                            }
                            if ui.button("+ Node +60s").clicked() {
                                world.set_maneuver_node(world.mission_time_s + 60.0, 50.0, 0.0, 0.0);
                                *ui_clicked = true;
                            }
                        });
                    }

                    if let Some(node) = world.maneuver_node.clone() {
                        let t_rem = node.burn_time_s - world.mission_time_s;
                        let tot_dv = node.total_dv_m_s();
                        ui.monospace(
                            egui::RichText::new(format!("Δv: {:6.1} m/s   T{:+.0}s", tot_dv, -t_rem))
                                .strong()
                                .size(11.0)
                                .color(KSP_CYAN),
                        );
                        let queue=&world.universe.active_vessel().unwrap().runtime.queue;
                        let next_time=queue.last().unwrap_or(&node).burn_time_s+120.;
                        let n=queue.len();
                        ui.horizontal(|ui|{
                            if ui.small_button(format!("Queue +120 s ({n})")).clicked(){
                                if let Err(e)=world.enqueue_burn(next_time,10.,0.,0.){*new_toast=Some(e);}
                            }
                            if n>0 && ui.small_button("Next burn").clicked(){world.advance_burn();}
                            if n>0 && ui.small_button("Clear queue").clicked(){world.universe.active_vessel_mut().unwrap().runtime.queue.clear();}
                        });
                        if let Some(pred) = &world.maneuver_prediction {
                            if let Some(enc) = &pred.encounter {
                                ui.label(egui::RichText::new(format!("★ {} ENCOUNTER! Pe {:.1} km", enc.target_body_name, enc.periapsis_alt_m / 1000.0)).monospace().strong().size(10.5).color(Color32::from_rgb(230, 130, 255)));
                            } else if let Some((ref cid, dist_m, _)) = pred.closest_moon_dist_m {
                                ui.label(egui::RichText::new(format!("Closest {cid}: {:.0} km", dist_m / 1000.0)).monospace().size(10.0).color(TEXT_MUTED));
                            }
                            ui.label(egui::RichText::new(format!("Post: Ap {:.0} km / Pe {:.0} km", pred.post_orbit.apoapsis_alt_m / 1000.0, pred.post_orbit.periapsis_alt_m / 1000.0)).monospace().size(10.0).color(KSP_ORANGE_BRIGHT));
                        }

                        // Quick re-plan to any child moon while node exists
                        if !child_targets.is_empty() {
                            ui.horizontal_wrapped(|ui| {
                                ui.label(egui::RichText::new("Replan:").size(9.5).color(TEXT_MUTED));
                                for (cid, cname, _) in &child_targets {
                                    if ui.small_button(cname).clicked() {
                                        let _ = world.plan_lunar_transfer(cid);
                                        *interplanetary_plan = None;
                                        *ui_clicked = true;
                                    }
                                }
                            });
                        }

                        // 6-Axis KSP Maneuver Tuning Buttons
                        ui.add_space(3.0);
                        let mut dt_d = 0.0_f64;
                        let mut dp = 0.0_f64;
                        let mut dn = 0.0_f64;
                        let mut dr = 0.0_f64;
                        ui.horizontal(|ui| {
                            ui.label(egui::RichText::new("PRO").monospace().size(9.5).color(KSP_GREEN));
                            if ui.small_button("-50").clicked() { dp -= 50.0; }
                            if ui.small_button("-5").clicked() { dp -= 5.0; }
                            if ui.small_button("+5").clicked() { dp += 5.0; }
                            if ui.small_button("+50").clicked() { dp += 50.0; }
                            ui.label(egui::RichText::new(format!("{:+.0}", node.dv_prograde_m_s)).monospace().size(9.5));
                        });
                        ui.horizontal(|ui| {
                            ui.label(egui::RichText::new("NRM").monospace().size(9.5).color(Color32::from_rgb(210, 120, 255)));
                            if ui.small_button("-25").clicked() { dn -= 25.0; }
                            if ui.small_button("-5").clicked() { dn -= 5.0; }
                            if ui.small_button("+5").clicked() { dn += 5.0; }
                            if ui.small_button("+25").clicked() { dn += 25.0; }
                            ui.label(egui::RichText::new(format!("{:+.0}", node.dv_normal_m_s)).monospace().size(9.5));
                        });
                        ui.horizontal(|ui| {
                            ui.label(egui::RichText::new("RAD").monospace().size(9.5).color(KSP_CYAN));
                            if ui.small_button("-25").clicked() { dr -= 25.0; }
                            if ui.small_button("-5").clicked() { dr -= 5.0; }
                            if ui.small_button("+5").clicked() { dr += 5.0; }
                            if ui.small_button("+25").clicked() { dr += 25.0; }
                            ui.label(egui::RichText::new(format!("{:+.0}", node.dv_radial_m_s)).monospace().size(9.5));
                        });
                        ui.horizontal(|ui| {
                            ui.label(egui::RichText::new("TIME").monospace().size(9.5).color(KSP_AMBER));
                            if ui.small_button("-30s").clicked() { dt_d -= 30.0; }
                            if ui.small_button("-5s").clicked() { dt_d -= 5.0; }
                            if ui.small_button("+5s").clicked() { dt_d += 5.0; }
                            if ui.small_button("+30s").clicked() { dt_d += 30.0; }
                        });
                        if dt_d != 0.0 || dp != 0.0 || dn != 0.0 || dr != 0.0 {
                            world.adjust_maneuver_node(dt_d, dp, dn, dr);
                            *ui_clicked = true;
                        }

                        ui.separator();
                        ui.horizontal(|ui| {
                            let exec_on = world.maneuver_auto_execute;
                            let exec_btn = egui::Button::new(
                                egui::RichText::new(if exec_on { "ABORT BURN" } else { "Auto-Burn" })
                                    .strong()
                                    .size(10.0)
                                    .color(Color32::from_rgb(14, 20, 26)),
                            )
                            .fill(if exec_on { KSP_RED } else { KSP_GREEN });
                            if ui.add(exec_btn).clicked() {
                                world.maneuver_auto_execute = !exec_on;
                                if world.maneuver_auto_execute {
                                    world.autopilot.enabled = false;
                                }
                                *ui_clicked = true;
                            }
                            if ui.small_button("Track SAS").clicked() {
                                let nose = (world.vessel.rot * DVec3::Y).normalize();
                                world.sas.set_mode(SasMode::Maneuver, nose);
                                *ui_clicked = true;
                            }
                            if ui.small_button("Delete").clicked() {
                                world.clear_maneuver_node();
                                *interplanetary_plan = None;
                                *ui_clicked = true;
                            }
                        });
                    }

                    // Interplanetary Transfer Window Planner (when orbiting a planet around Sol)
                    if !sibling_planets.is_empty() {
                        ui.separator();
                        ui.horizontal_wrapped(|ui| {
                            ui.label(egui::RichText::new("Interplanetary:").size(9.5).color(KSP_AMBER));
                            for (pid, pname) in &sibling_planets {
                                if ui.small_button(pname).clicked() {
                                    ip_target_req = Some(pid.clone());
                                }
                            }
                        });
                        if let Some(plan) = interplanetary_plan.as_ref() {
                            ui.monospace(
                                egui::RichText::new(format!(
                                    "→ {} | Phase {:+.1}° / Ideal {:+.1}°\nWait {:.1}h | TOF {:.1}d | Ej {:.0} | Cap ~{:.0} m/s",
                                    plan.target_body_name,
                                    plan.current_phase_deg,
                                    plan.ideal_phase_deg,
                                    plan.wait_to_window_s / 3600.0,
                                    plan.transfer_tof_s / 86400.0,
                                    plan.ejection_dv_m_s,
                                    plan.capture_dv_est_m_s,
                                ))
                                .size(9.3)
                                .color(KSP_CYAN),
                            );
                            let can_warp = world.can_on_rails_warp() && world.maneuver_node.is_some();
                            if ui
                                .add_enabled(can_warp, egui::Button::new("Warp to Burn").small())
                                .on_disabled_hover_text(
                                    world.on_rails_block_reason().unwrap_or("Node required"),
                                )
                                .clicked()
                            {
                                if let Err(e) = world.warp_to_maneuver_node() {
                                    *new_toast = Some(e);
                                }
                                *ui_clicked = true;
                            }
                        }
                    }
                });
        });

    if let (Some(pid), Some(star)) = (ip_target_req, star_body_opt) {
        if let Some(target) = world.catalog.body(&pid).cloned() {
            world.next_maneuver_id = world.next_maneuver_id.saturating_add(1);
            if let Some(plan) = plan_interplanetary_transfer(
                world.vessel.pos,
                world.vessel.vel,
                world.mission_time_s,
                &origin_body_cloned,
                &target,
                &star,
                world.next_maneuver_id,
            ) {
                world.maneuver_node = Some(plan.node.clone());
                world.maneuver_auto_execute = false;
                world.refresh_maneuver_prediction();
                *new_toast = Some(format!(
                    "Interplanetary → {}: Δv {:.0} m/s (TOF {:.1}d)",
                    plan.target_body_name,
                    plan.ejection_dv_m_s,
                    plan.transfer_tof_s / 86400.0
                ));
                *interplanetary_plan = Some(plan);
            } else {
                *new_toast = Some("Establish a closed parking orbit first!".into());
            }
            *ui_clicked = true;
        }
    }
}

/// Persistent Multi-Vessel Fleet, Solar/Power, N-Body, Suicide-Burn, Action-Groups, EVA & Docking Drawer.
#[allow(clippy::too_many_arguments)]
pub(super) fn draw_fleet_docking_drawer(
    ctx: &egui::Context,
    world: &mut SimWorld,
    telem: &FlightTelemetry,
    show_fleet_docking: &mut bool,
    plant_flag_req: &mut bool,
    run_science_req: &mut bool,
    analyze_req: &mut bool,
    ui_clicked: &mut bool,
    new_toast: &mut Option<String>,
) {
    egui::Area::new(egui::Id::new("ksp_fleet_docking_card"))
        .anchor(Align2::LEFT_TOP, Vec2::new(102.0, 82.0))
        .show(ctx, |ui| {
            egui::Frame::new()
                .fill(PANEL_BG)
                .stroke(Stroke::new(1.2_f32, KSP_GREEN))
                .corner_radius(CornerRadius::same(6))
                .inner_margin(egui::Margin::same(8))
                .show(ui, |ui| {
                    ui.set_width(254.0);
                    ui.horizontal(|ui| {
                        ui.strong(egui::RichText::new("FLEET · POWER · DOCKING").color(KSP_GREEN));
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if ui.small_button("×").clicked() {
                                *show_fleet_docking = false;
                                *ui_clicked = true;
                            }
                        });
                    });
                    ui.separator();

                    let pw = telem.power;
                    let ec_pct = if pw.ec_capacity > 1e-3 {
                        (pw.ec_stored / pw.ec_capacity * 100.0).clamp(0.0, 100.0)
                    } else {
                        100.0
                    };
                    let sun_lbl = if pw.in_eclipse { "ECLIPSE" } else { "SUNLIT" };
                    let sun_col = if pw.in_eclipse { KSP_AMBER } else { KSP_CYAN };
                    ui.horizontal(|ui| {
                        ui.label(
                            egui::RichText::new(format!("EC {:4.0}% ({:+.1} W)", ec_pct, pw.ec_net_w))
                                .monospace()
                                .size(10.0)
                                .color(if pw.powered { TEXT_BRIGHT } else { KSP_RED }),
                        );
                        ui.label(
                            egui::RichText::new(sun_lbl)
                                .monospace()
                                .strong()
                                .size(9.5)
                                .color(sun_col),
                        );
                    });
                    ui.separator();

                    ui.horizontal(|ui| {
                        if ui
                            .selectable_label(world.use_nbody_integrator, "N-Body (Yoshida4)")
                            .on_hover_text(
                                "Toggle 4th-order symplectic N-body gravity + L1/L2/L4/L5 Lagrange markers",
                            )
                            .clicked()
                        {
                            world.use_nbody_integrator = !world.use_nbody_integrator;
                            *ui_clicked = true;
                        }
                        if ui
                            .selectable_label(world.suicide_burn_enabled, "Suicide Burn")
                            .on_hover_text(
                                "Closed-loop propulsive hover-slam landing autopilot (Selene / Booster)",
                            )
                            .clicked()
                        {
                            world.suicide_burn_enabled = !world.suicide_burn_enabled;
                            if world.suicide_burn_enabled {
                                world.autopilot.enabled = false;
                                world.maneuver_auto_execute = false;
                            }
                            *ui_clicked = true;
                        }
                    });
                    ui.horizontal_wrapped(|ui| {
                        ui.label(
                            egui::RichText::new("AG [Alt+1..0]:")
                                .monospace()
                                .size(9.0)
                                .color(TEXT_MUTED),
                        );
                        for slot in 0..10 {
                            let name=world.action_groups.groups[slot].iter().map(|a|a.label()).collect::<Vec<_>>().join(", ");
                            if ui.small_button(format!("{}",(slot+1)%10)).on_hover_text(name).clicked() {
                                world.trigger_action_group(slot);
                                *ui_clicked = true;
                            }
                        }
                    });
                    ui.horizontal_wrapped(|ui|{
                        if world.universe.active_vessel().is_some_and(|v|v.runtime.eva_parent.is_some()) && ui.small_button("Sample").clicked(){*new_toast=Some(world.collect_surface_sample().unwrap_or_else(|e|e));}
                        if world.surface_sample_count()>0 && ui.small_button("Analyze").clicked(){*analyze_req=true;}
                        if ui.small_button("Board").clicked(){*new_toast=Some(world.board().map(|id|format!("Boarded #{id}")).unwrap_or_else(|e|e));}
                        if ui.small_button("Undock").clicked(){*new_toast=Some(world.undock().map(|id|format!("Released #{id}")).unwrap_or_else(|e|e));}
                        for (text,out) in [("Crew →",true),("Crew ←",false)] {
                            if ui.small_button(text).clicked(){*new_toast=Some(world.transfer_crew(out).unwrap_or_else(|e|e));}
                        }
                    });
                    ui.separator();

                    ui.horizontal_wrapped(|ui| {
                        if ui.small_button("+ LEO Station").clicked() {
                            let _ = world.spawn_leo_station(135_000.0, 0.03);
                            *ui_clicked = true;
                        }
                        if ui
                            .small_button("EVA Jetpack")
                            .on_hover_text("Spawn 115 kg EVA astronaut with 400 m/s jetpack & switch control")
                            .clicked()
                        {
                            match world.spawn_eva_astronaut() {
                                Ok(id) => *new_toast = Some(format!("EVA Astronaut #{id} deployed!")),
                                Err(e) => *new_toast = Some(e),
                            }
                            *ui_clicked = true;
                        }
                        let can_flag = world.vessel.landed && !world.vessel.destroyed;
                        if ui
                            .add_enabled(can_flag, egui::Button::new("Plant Flag").small())
                            .on_disabled_hover_text("Land safely to plant a persistent flag")
                            .clicked()
                        {
                            *plant_flag_req = true;
                        }
                        if ui
                            .small_button("Run Sci")
                            .on_hover_text("Run all onboard science experiments + Crew Report")
                            .clicked()
                        {
                            *run_science_req = true;
                        }
                    });

                    let active_id = world.universe.active_vessel_id;
                    let target_id = world.universe.target_vessel_id;
                    let vessel_rows: Vec<(u64, String, String, bool)> = world
                        .universe
                        .vessels
                        .iter()
                        .map(|v| (v.id, v.vessel.name.clone(), v.body_id.clone(), v.is_booster))
                        .collect();
                    let mut switch_req: Option<u64> = None;
                    let mut target_req: Option<Option<u64>> = None;
                    for (vid, vname, b_id, is_b) in vessel_rows {
                        let is_act = vid == active_id;
                        let is_tgt = target_id == Some(vid);
                        ui.horizontal(|ui| {
                            let tag = if is_act { "*" } else if is_b { "B" } else { "O" };
                            ui.label(
                                egui::RichText::new(format!("[{tag}] {vname} ({b_id})"))
                                    .monospace()
                                    .size(9.5)
                                    .color(if is_act { KSP_GREEN } else { TEXT_BRIGHT }),
                            );
                            if !is_act {
                                if ui.small_button("Fly").clicked() {
                                    switch_req = Some(vid);
                                }
                                if ui.selectable_label(is_tgt, "Tgt").clicked() {
                                    target_req = Some(if is_tgt { None } else { Some(vid) });
                                }
                            }
                        });
                    }
                    if let Some(vid) = switch_req {
                        let _ = world.switch_to_vessel(vid);
                        *ui_clicked = true;
                    }
                    if let Some(t) = target_req {
                        world.universe.target_vessel_id = t;
                        *ui_clicked = true;
                    }

                    if let Some(rdv) = telem.rendezvous {
                        ui.separator();
                        ui.monospace(
                            egui::RichText::new(format!(
                                "Dist: {:7.1} m  RelV: {:5.2} m/s\nClose:{:7.1} m  T-{:.0}s",
                                rdv.current_distance_m,
                                rdv.relative_speed_m_s,
                                rdv.closest_approach_m,
                                rdv.time_to_closest_s
                            ))
                            .size(9.8)
                            .color(KSP_CYAN),
                        );
                        let dock_btn = egui::Button::new(
                            egui::RichText::new(if rdv.docking_ready {
                                "MAGNETIC DOCK NOW"
                            } else {
                                "Dock (<25m & <2m/s)"
                            })
                            .strong()
                            .size(10.0),
                        );
                        if ui.add_enabled(rdv.docking_ready, dock_btn).clicked() {
                            *new_toast=Some(world.try_dock_with_target().unwrap_or_else(|e|e));
                            *ui_clicked = true;
                        }
                    }
                    // Flight-of-Nova precision docking alignment reticle against the selected target
                    if let Some(al) = docking_alignment_for(world) {
                        ui.add_space(4.0);
                        draw_docking_alignment_hud(ui, &al, 254.0);
                    }
                });
        });
}

/// 11-Body Solar System Map Focus Pill Bar (`Tab` / `Shift+Tab` / `Backspace` + clickable body pills).
/// `top_y` = first free slot of the top-centre HUD stack (below altimeter, drums and on-rails banner).
#[allow(clippy::too_many_arguments)]
pub(super) fn draw_map_focus_hud(
    ctx: &egui::Context,
    world: &SimWorld,
    focus_id: &str,
    ordered_bodies: &[String],
    top_y: f32,
    focus_change: &mut Option<Option<String>>,
    cycle_focus_dir: &mut Option<bool>,
    ui_clicked: &mut bool,
) {
    let Some(body) = world.catalog.body(focus_id) else {
        return;
    };
    let kind_lbl = if body.parent_id.is_none() { "STAR" }
        else if body.parent_id.as_deref().and_then(|pid| world.catalog.body(pid)).is_some_and(|p| p.parent_id.is_none()) { "PLANET" }
        else { "MOON" };
    let soi_str = match body.parent_id.as_deref().and_then(|pid| world.catalog.body(pid)) {
        Some(parent) => {
            let soi_km = body_soi_radius_m(body, parent) / 1000.0;
            if soi_km >= 1_000_000.0 { format!("{:.2}M km", soi_km / 1_000_000.0) } else { format!("{soi_km:.0} km") }
        }
        None => "∞ (Root)".into(),
    };
    let atmo_str = match &body.atmosphere {
        Some(a) => format!("{:.0} km ({:.2} atm)", a.max_altitude_m / 1000.0, a.sea_level_pressure_pa / 101_325.0),
        None => "Vacuum".into(),
    };
    let (g_g, rad_km) = (body.surface_gravity_m_s2() / 9.80665, body.radius_m / 1000.0);

    egui::Area::new(egui::Id::new("ksp_map_body_focus_bar"))
        .anchor(Align2::CENTER_TOP, Vec2::new(0.0, top_y))
        .show(ctx, |ui| {
            egui::Frame::new()
                .fill(Color32::from_rgba_unmultiplied(14, 18, 26, 232))
                .stroke(Stroke::new(1.1_f32, KSP_CYAN))
                .corner_radius(CornerRadius::same(7))
                .inner_margin(egui::Margin::symmetric(10, 5))
                .show(ui, |ui| {
                    ui.vertical(|ui| {
                        ui.spacing_mut().item_spacing = Vec2::new(4.0, 3.0);
                        ui.horizontal(|ui| {
                            if ui.small_button("◀").on_hover_text("Previous Body [Shift+Tab]").clicked() { *cycle_focus_dir = Some(false); }
                            ui.label(egui::RichText::new(format!("{} · {}", body.name.to_uppercase(), kind_lbl)).monospace().strong().size(11.5).color(KSP_CYAN));
                            if ui.small_button("▶").on_hover_text("Next Body [Tab]").clicked() { *cycle_focus_dir = Some(true); }
                            ui.separator();
                            ui.label(egui::RichText::new(format!("R {rad_km:.0} km · {g_g:.2} g · SOI {soi_str} · Atmo {atmo_str}")).monospace().size(9.8).color(TEXT_BRIGHT));
                            ui.separator();
                            if ui.small_button("Focus Vessel [Bksp]").on_hover_text("Snap focus back to active vessel's SOI body").clicked() {
                                *focus_change = Some(None);
                                *ui_clicked = true;
                            }
                        });

                        // Clickable solar-system body selector pills
                        ui.horizontal_wrapped(|ui| {
                            ui.spacing_mut().item_spacing = Vec2::new(3.0, 2.0);
                            for bid in ordered_bodies {
                                let Some(b) = world.catalog.body(bid) else { continue; };
                                let active = bid == focus_id;
                                let c = b.surface_color;
                                let dot_col = Color32::from_rgb(
                                    (c[0] * 255.0).clamp(60.0, 255.0) as u8,
                                    (c[1] * 255.0).clamp(60.0, 255.0) as u8,
                                    (c[2] * 255.0).clamp(60.0, 255.0) as u8,
                                );
                                let lbl = if bid == &world.body_id { format!("★{}", b.name) } else { b.name.clone() };
                                let btn = egui::Button::new(egui::RichText::new(lbl).monospace().size(9.2).color(if active { Color32::from_rgb(12, 18, 24) } else { dot_col }))
                                    .fill(if active { KSP_CYAN } else { TILE_BG })
                                    .stroke(Stroke::new(1.0_f32, if active { KSP_CYAN } else { BEZEL_DARK }))
                                    .corner_radius(CornerRadius::same(4));
                                if ui.add(btn).clicked() { *focus_change = Some(Some(bid.clone())); *ui_clicked = true; }
                            }
                        });
                    });
                });
        });
}

/// 2D screen-space Map overlay badges for all visible celestial bodies + active vessel + Ap/Pe.
/// Reuses `helio_override` computed once per frame in `viewport.rs` (OPT-4).
pub(super) fn draw_map_overlay_badges(
    ctx: &egui::Context,
    world: &SimWorld,
    telem: &FlightTelemetry,
    focus_id: &str,
    viewport_rect: Rect,
    map_vp: glam::Mat4,
    helio_override: Option<&HashMap<String, DVec3>>,
) {
    let focus_body = world.catalog.body(focus_id).unwrap_or_else(|| world.body());
    let (scale_m, _, _, _) = map_scale_for_body(focus_body);
    let is_star_focus = focus_body.parent_id.is_none();

    let owned_helio;
    let helio = match helio_override {
        Some(h) => h,
        None => {
            owned_helio = world.body_heliocentric_positions();
            &owned_helio
        }
    };
    let focus_helio = helio.get(&focus_body.id).copied().unwrap_or(DVec3::ZERO);
    let primary_helio = helio.get(&world.body_id).copied().unwrap_or(DVec3::ZERO);
    let primary_offset_m = primary_helio - focus_helio;

    let painter = ctx.layer_painter(egui::LayerId::new(
        egui::Order::Background,
        egui::Id::new("map_badges"),
    ));
    let draw_badge = |pos_u: Vec3, label: String, color: Color32| {
        if let Some(sp) = project_to_screen(map_vp, pos_u, viewport_rect) {
            let w = (label.len() as f32 * 6.5 + 16.0).clamp(58.0, 128.0);
            let pill = Rect::from_min_size(sp + Vec2::new(8.0, -10.0), Vec2::new(w, 19.0));
            painter.rect_filled(
                pill,
                CornerRadius::same(4),
                Color32::from_rgba_unmultiplied(10, 14, 22, 218),
            );
            painter.rect_stroke(
                pill,
                CornerRadius::same(4),
                Stroke::new(1.0_f32, color),
                StrokeKind::Inside,
            );
            painter.text(
                pill.center(),
                Align2::CENTER_CENTER,
                label,
                FontId::monospace(10.0),
                color,
            );
        }
    };

    // Active vessel + Ap/Pe badges
    let v_u = ((primary_offset_m + world.vessel.pos) / scale_m).as_vec3();
    draw_badge(
        v_u,
        format!("SHIP {:.0}km", telem.altitude_m / 1000.0),
        Color32::from_rgb(90, 250, 130),
    );
    if !is_star_focus && focus_body.id == world.body_id {
        if let Some(ap) = world.orbit.apoapsis_pos() {
            draw_badge(
                ((primary_offset_m + ap) / scale_m).as_vec3(),
                format!("Ap {:.1} km", world.orbit.apoapsis_alt_m / 1000.0),
                KSP_CYAN,
            );
        }
        if let Some(pe) = world.orbit.periapsis_pos() {
            if world.orbit.periapsis_radius_m > world.body().radius_m * 0.85 {
                draw_badge(
                    ((primary_offset_m + pe) / scale_m).as_vec3(),
                    format!("Pe {:.1} km", world.orbit.periapsis_alt_m / 1000.0),
                    KSP_AMBER,
                );
            }
        }
    }

    // All relevant celestial body labels: in Sol view show star + planets cleanly (moons appear when focusing a planet!)
    for b in world.catalog.bodies.values() {
        let is_planet_or_star = b.parent_id.is_none()
            || b.parent_id.as_deref() == Some(focus_body.id.as_str());
        let show_tag = if is_star_focus {
            is_planet_or_star
        } else {
            b.id == focus_body.id || b.parent_id.as_deref() == Some(focus_body.id.as_str())
        };
        if !show_tag {
            continue;
        }
        let Some(&b_helio) = helio.get(&b.id) else {
            continue;
        };
        let rel_u = ((b_helio - focus_helio) / scale_m).as_vec3();
        let c = b.surface_color;
        let col = Color32::from_rgb(
            (c[0] * 255.0).clamp(110.0, 255.0) as u8,
            (c[1] * 255.0).clamp(110.0, 255.0) as u8,
            (c[2] * 255.0).clamp(110.0, 255.0) as u8,
        );
        draw_badge(rel_u, b.name.clone(), col);
    }
}

/// Compact bottom-right docking reticle that auto-appears inside 1.5 km of the selected target.
pub(super) fn draw_docking_overlay(ctx: &egui::Context, world: &SimWorld, right_inset: f32) {
    let Some(al) = docking_alignment_for(world).filter(|a| a.range_m < 1500.0) else {
        return;
    };
    egui::Area::new(egui::Id::new("ksp_docking_overlay"))
        .anchor(Align2::RIGHT_BOTTOM, Vec2::new(-right_inset, -8.0))
        .interactable(false)
        .show(ctx, |ui| {
            egui::Frame::new()
                .fill(Color32::from_rgba_unmultiplied(10, 14, 20, 216))
                .stroke(Stroke::new(1.1_f32, BEZEL_LIGHT))
                .corner_radius(CornerRadius::same(6))
                .inner_margin(egui::Margin::same(6))
                .show(ui, |ui| draw_docking_alignment_hud(ui, &al, 232.0));
        });
}
