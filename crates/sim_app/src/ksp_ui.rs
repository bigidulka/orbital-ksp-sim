//! Authentic KSP 1 inspired visual UI widget kit for VAB & Flight HUD.
//!
//! Designed around KSP 1's iconic low-clutter visual language:
//! - Compact dark-slate aerospace chrome with clean metallic bevels and high-contrast readouts
//! - Vector-drawn part silhouette tiles (`draw_part_thumbnail`) instead of text-heavy cards
//! - Top-center mechanical rolling Altimeter + Atmosphere density strip + analog V/S dial
//! - Slim orange-tabbed vertical Staging Column for both Flight and VAB
//! - Bottom-left VAB Symmetry / Angle-Snap / CoM / CoP dock + compact Δv/TWR pill + Engineer badge
//! - Floating Right-Click Part Action Window (PAW) anchored right beside the clicked part

#![allow(dead_code)]

mod studio;
use crate::hangar::HangarState;
use egui::{Align2, Color32, CornerRadius, FontId, Pos2, Rect, Response, Sense, Stroke, StrokeKind, Vec2};
use sim_core::{FlightTelemetry, StageDeltaV};
use sim_data::{
    AttachMode, GameCatalog, PartCategory, PartDef, PartInstance, PartModule, ShapeKind,
    TANK_HEIGHT_SCALE_RANGE, TANK_RADIUS_SCALE_RANGE,
};
use std::f32::consts::{PI, TAU};

// -----------------------------------------------------------------------------
// Shared KSP 1 Aerospace Color Palette
// -----------------------------------------------------------------------------

const PANEL_BG: Color32 = Color32::from_rgba_premultiplied(18, 22, 28, 236);
const PANEL_BG_DARK: Color32 = Color32::from_rgb(14, 17, 23);
const TILE_BG: Color32 = Color32::from_rgb(30, 36, 46);
const TILE_BG_HOVER: Color32 = Color32::from_rgb(40, 49, 62);
const TILE_BG_ACTIVE: Color32 = Color32::from_rgb(36, 58, 76);
const BEZEL_LIGHT: Color32 = Color32::from_rgb(96, 108, 126);
const BEZEL_DARK: Color32 = Color32::from_rgb(48, 56, 68);
const KSP_ORANGE: Color32 = Color32::from_rgb(226, 118, 28);
const KSP_ORANGE_BRIGHT: Color32 = Color32::from_rgb(248, 146, 46);
const KSP_GREEN: Color32 = Color32::from_rgb(108, 212, 82);
const KSP_AMBER: Color32 = Color32::from_rgb(245, 190, 56);
const KSP_RED: Color32 = Color32::from_rgb(232, 74, 68);
const KSP_CYAN: Color32 = Color32::from_rgb(72, 206, 245);
const TEXT_BRIGHT: Color32 = Color32::from_rgb(236, 241, 248);
const TEXT_MUTED: Color32 = Color32::from_rgb(156, 168, 184);

// -----------------------------------------------------------------------------
// 1. KSP 1 VAB Part Thumbnail Tile (64x64 crisp vector illustration + tooltip)
// -----------------------------------------------------------------------------

/// Draw a crisp, immediately recognizable miniature vector illustration of a catalog `PartDef`
/// inside a sleek dark KSP tile (default `size = 64.0`), with a compact 1-line label and rich
/// hover tooltip containing full dry/fuel mass, thrust, Isp, and dimensional telemetry.
pub fn draw_part_thumbnail(ui: &mut egui::Ui, def: &PartDef, size: f32, active: bool, revision:u64, starred:bool) -> Response {
    let tile_w = size.max(48.0);
    let tile_h = (tile_w + 14.0).max(62.0);
    let (rect, response) = ui.allocate_exact_size(Vec2::new(tile_w, tile_h), Sense::click());

    if ui.is_rect_visible(rect) {
        let painter = ui.painter_at(rect);
        let hovered = response.hovered();

        let bg = if active {
            TILE_BG_ACTIVE
        } else if hovered {
            TILE_BG_HOVER
        } else {
            TILE_BG
        };
        let border = if active {
            Stroke::new(1.8_f32, KSP_CYAN)
        } else if hovered {
            Stroke::new(1.3_f32, KSP_ORANGE_BRIGHT)
        } else {
            Stroke::new(1.0_f32, BEZEL_DARK)
        };

        // Sleek beveled KSP tile frame
        painter.rect_filled(rect, CornerRadius::same(5), bg);
        // Subtle recessed inner bay behind the part icon
        let art_rect = Rect::from_min_max(
            Pos2::new(rect.left() + 4.0, rect.top() + 4.0),
            Pos2::new(rect.right() - 4.0, rect.bottom() - 16.0),
        );
        painter.rect_filled(
            art_rect,
            CornerRadius::same(3),
            Color32::from_rgb(21, 26, 34),
        );
        // Subtle studio radial vignette / floor line inside art box
        painter.line_segment(
            [
                Pos2::new(art_rect.left() + 6.0, art_rect.bottom() - 4.0),
                Pos2::new(art_rect.right() - 6.0, art_rect.bottom() - 4.0),
            ],
            Stroke::new(1.0_f32, Color32::from_rgba_unmultiplied(120, 140, 165, 40)),
        );

        if let Some(texture) = studio::texture(ui.ctx(),def,revision,hovered) {
            let square=Rect::from_center_size(art_rect.center(),Vec2::splat(art_rect.width().min(art_rect.height())));
            painter.image(texture.id(),square,Rect::from_min_max(Pos2::ZERO,Pos2::new(1.0,1.0)),Color32::WHITE);
        } else {
            draw_part_vector_silhouette(&painter, art_rect, def);
        }
        if starred {
            painter.text(art_rect.left_top(),Align2::LEFT_TOP,"★",FontId::proportional(11.0),KSP_AMBER);
        }

        // Compact 1-line short label at the bottom of the tile
        let label = short_part_label(&def.name);
        let label_rect = Rect::from_min_max(
            Pos2::new(rect.left() + 2.0, rect.bottom() - 15.0),
            Pos2::new(rect.right() - 2.0, rect.bottom() - 1.0),
        );
        painter.text(
            label_rect.center(),
            Align2::CENTER_CENTER,
            label,
            FontId::proportional(9.5),
            if active || hovered {
                TEXT_BRIGHT
            } else {
                TEXT_MUTED
            },
        );

        // Crisp outer bezel stroke last
        painter.rect_stroke(rect, CornerRadius::same(5), border, StrokeKind::Inside);
    }

    // Rich hover tooltip with full engineering specs (zero clutter on the grid itself!)
    response.on_hover_ui(|ui| {
        ui.set_max_width(240.0);
        ui.label(egui::RichText::new("Right click to toggle favorite").small().color(KSP_AMBER));
        ui.horizontal(|ui| {
            ui.strong(egui::RichText::new(&def.name).color(TEXT_BRIGHT));
            ui.label(
                egui::RichText::new(format!("[{}]", def.category.label()))
                    .small()
                    .color(KSP_ORANGE_BRIGHT),
            );
        });
        if !def.description.is_empty() {
            ui.label(egui::RichText::new(&def.description).small().color(TEXT_MUTED));
        }
        ui.separator();

        let diam = def.dimensions.max_radius() * 2.0;
        ui.label(
            egui::RichText::new(format!(
                "Dry Mass: {:.2} t   |   Size: Ø{:.2}m × {:.2}m",
                def.dry_mass_kg / 1000.0,
                diam,
                def.dimensions.height
            ))
            .monospace()
            .small()
            .color(TEXT_BRIGHT),
        );

        for m in &def.modules {
            match m {
                PartModule::Engine {
                    thrust_vac_n,
                    thrust_sl_n,
                    isp_vac_s,
                    isp_sl_s,
                    gimbal_deg,
                    mixture,
                    ..
                } => {
                    ui.label(
                        egui::RichText::new(format!(
                            "Thrust: {:.0} kN SL / {:.0} kN Vac",
                            thrust_sl_n / 1000.0,
                            thrust_vac_n / 1000.0
                        ))
                        .monospace()
                        .small()
                        .color(KSP_ORANGE_BRIGHT),
                    );
                    ui.label(
                        egui::RichText::new(format!(
                            "Isp: {:.0}s SL / {:.0}s Vac  |  Gimbal: {:.1}°",
                            isp_sl_s, isp_vac_s, gimbal_deg
                        ))
                        .monospace()
                        .small()
                        .color(KSP_CYAN),
                    );
                    let mix_keys: Vec<&str> = mixture.keys().map(|s| s.as_str()).collect();
                    ui.label(
                        egui::RichText::new(format!("Propellant: {}", mix_keys.join(" + ")))
                            .small()
                            .color(TEXT_MUTED),
                    );
                }
                PartModule::Tank { capacities } => {
                    let parts_str: Vec<String> = capacities
                        .iter()
                        .map(|(k, v)| format!("{k}: {v:.2}"))
                        .collect();
                    if !parts_str.is_empty() {
                        ui.label(
                            egui::RichText::new(format!("Tank: {}", parts_str.join(", ")))
                                .monospace()
                                .small()
                                .color(KSP_GREEN),
                        );
                    }
                }
                PartModule::Command {
                    reaction_torque_nm,
                    sas_capable,
                } => {
                    ui.label(
                        egui::RichText::new(format!(
                            "Torque: {:.1} kN·m  |  SAS: {}",
                            reaction_torque_nm / 1000.0,
                            if *sas_capable { "YES" } else { "NO" }
                        ))
                        .monospace()
                        .small()
                        .color(KSP_CYAN),
                    );
                }
                PartModule::Decoupler {
                    ejection_impulse_ns,
                } => {
                    ui.label(
                        egui::RichText::new(format!(
                            "Ejection Impulse: {:.1} kN·s",
                            ejection_impulse_ns / 1000.0
                        ))
                        .monospace()
                        .small()
                        .color(KSP_AMBER),
                    );
                }
                PartModule::Parachute {
                    deploy_area_m2,
                    deployed_cd,
                    ..
                } => {
                    ui.label(
                        egui::RichText::new(format!(
                            "Canopy: {:.0} m²  |  Cd: {:.2}",
                            deploy_area_m2, deployed_cd
                        ))
                        .monospace()
                        .small()
                        .color(KSP_GREEN),
                    );
                }
                PartModule::HeatShield {
                    ablator_kg,
                    emissivity,
                } => {
                    ui.label(
                        egui::RichText::new(format!(
                            "Ablator: {:.0} kg  |  ε: {:.2}",
                            ablator_kg, emissivity
                        ))
                        .monospace()
                        .small()
                        .color(KSP_AMBER),
                    );
                }
                PartModule::AeroSurface {
                    lift_coeff,
                    control_authority,
                    ..
                } => {
                    ui.label(
                        egui::RichText::new(format!(
                            "Lift Cl: {:.2}  |  Control: {:.0}%",
                            lift_coeff,
                            control_authority * 100.0
                        ))
                        .monospace()
                        .small()
                        .color(KSP_CYAN),
                    );
                }
                PartModule::Fairing {
                    fairing_radius_m,
                    fairing_height_m,
                    ..
                } => {
                    ui.label(
                        egui::RichText::new(format!(
                            "Fairing: Ø{:.2}m × {:.1}m (Aero Shield)",
                            fairing_radius_m * 2.0,
                            fairing_height_m
                        ))
                        .monospace()
                        .small()
                        .color(KSP_CYAN),
                    );
                }
                PartModule::Science {
                    experiment_id,
                    base_value,
                } => {
                    ui.label(
                        egui::RichText::new(format!(
                            "Science: {} (+{:.0} base)",
                            experiment_id, base_value
                        ))
                        .monospace()
                        .small()
                        .color(KSP_GREEN),
                    );
                }
            }
        }
    })
}

fn short_part_label(name: &str) -> String {
    // Keep concise code/word prefix so 3-column tiles stay super crisp (e.g. "FL-M400", "KR-1 Kestrel")
    let trimmed = name.trim();
    if trimmed.chars().count() <= 11 {
        return trimmed.to_string();
    }
    let mut parts = trimmed.split_whitespace();
    let first = parts.next().unwrap_or(trimmed);
    let second = parts.next();
    let candidate = match second {
        Some(s) if first.len() + 1 + s.len() <= 12 => format!("{first} {s}"),
        _ => first.to_string(),
    };
    if candidate.chars().count() <= 12 {
        candidate
    } else {
        let truncated: String = candidate.chars().take(11).collect();
        format!("{truncated}…")
    }
}

#[inline]
fn rgb_to_c32(rgb: [f32; 3]) -> Color32 {
    Color32::from_rgb(
        (rgb[0].clamp(0.0, 1.0) * 255.0) as u8,
        (rgb[1].clamp(0.0, 1.0) * 255.0) as u8,
        (rgb[2].clamp(0.0, 1.0) * 255.0) as u8,
    )
}

#[inline]
fn shade_c32(c: Color32, factor: f32) -> Color32 {
    Color32::from_rgb(
        ((c.r() as f32) * factor).clamp(0.0, 255.0) as u8,
        ((c.g() as f32) * factor).clamp(0.0, 255.0) as u8,
        ((c.b() as f32) * factor).clamp(0.0, 255.0) as u8,
    )
}

/// Draw an iconic miniature vector silhouette for every part archetype in `sim_data`.
fn draw_part_vector_silhouette(painter: &egui::Painter, rect: Rect, def: &PartDef) {
    let base = rgb_to_c32(def.color_rgb);
    let accent = rgb_to_c32(def.accent_rgb);
    let hi = shade_c32(base, 1.18);
    let lo = shade_c32(base, 0.62);
    let outline = Stroke::new(1.1_f32, Color32::from_rgb(12, 16, 22));

    let c = rect.center();
    let w = rect.width() * 0.78;
    let h = rect.height() * 0.78;

    let is_heat_shield = def
        .modules
        .iter()
        .any(|m| matches!(m, PartModule::HeatShield { .. }))
        && !def.has_command();
    let is_landing_leg = def.id.contains("leg") || def.name.to_ascii_lowercase().contains("leg");

    if def.is_parachute() {
        // Parachute dome canopy + suspension shroud lines + nosepack base
        let canopy_c = Pos2::new(c.x, c.y - h * 0.14);
        let r = w * 0.42;
        let mut dome_pts = Vec::with_capacity(14);
        for i in 0..=12 {
            let a = PI + PI * (i as f32 / 12.0);
            dome_pts.push(Pos2::new(canopy_c.x + r * a.cos(), canopy_c.y + r * 0.78 * a.sin()));
        }
        painter.add(egui::Shape::convex_polygon(dome_pts.clone(), base, outline));
        // Orange recovery gore stripe in the middle of the dome
        let gore = vec![
            Pos2::new(canopy_c.x - r * 0.34, canopy_c.y),
            Pos2::new(canopy_c.x - r * 0.18, canopy_c.y - r * 0.74),
            Pos2::new(canopy_c.x + r * 0.18, canopy_c.y - r * 0.74),
            Pos2::new(canopy_c.x + r * 0.34, canopy_c.y),
        ];
        painter.add(egui::Shape::convex_polygon(gore, accent, Stroke::NONE));

        let pack = Rect::from_center_size(
            Pos2::new(c.x, c.y + h * 0.34),
            Vec2::new(w * 0.34, h * 0.22),
        );
        // Shroud lines
        for fx in [-0.85_f32, -0.32, 0.32, 0.85] {
            painter.line_segment(
                [
                    Pos2::new(canopy_c.x + r * fx, canopy_c.y),
                    Pos2::new(pack.center().x + fx * pack.width() * 0.35, pack.top()),
                ],
                Stroke::new(0.9_f32, Color32::from_rgb(175, 188, 204)),
            );
        }
        painter.rect_filled(pack, CornerRadius::same(2), lo);
        painter.rect_stroke(pack, CornerRadius::same(2), outline, StrokeKind::Inside);
    } else if is_heat_shield {
        // Curved ablative saucer dome with warm copper/phenolic rim
        let top_y = c.y - h * 0.08;
        let bot_y = c.y + h * 0.18;
        let half_w = w * 0.46;
        let pts = vec![
            Pos2::new(c.x - half_w * 0.92, top_y),
            Pos2::new(c.x + half_w * 0.92, top_y),
            Pos2::new(c.x + half_w, bot_y - 2.0),
            Pos2::new(c.x + half_w * 0.55, bot_y + h * 0.12),
            Pos2::new(c.x - half_w * 0.55, bot_y + h * 0.12),
            Pos2::new(c.x - half_w, bot_y - 2.0),
        ];
        painter.add(egui::Shape::convex_polygon(pts, base, outline));
        painter.line_segment(
            [
                Pos2::new(c.x - half_w * 0.88, top_y + 2.5),
                Pos2::new(c.x + half_w * 0.88, top_y + 2.5),
            ],
            Stroke::new(2.4_f32, accent),
        );
        // Tile seam ticks along bottom heat shield
        for fx in [-0.5_f32, 0.0, 0.5] {
            painter.line_segment(
                [
                    Pos2::new(c.x + half_w * fx, top_y + 4.0),
                    Pos2::new(c.x + half_w * fx * 0.85, bot_y + h * 0.08),
                ],
                Stroke::new(0.9_f32, shade_c32(accent, 0.8)),
            );
        }
    } else if is_landing_leg {
        // Telescopic landing strut with diagonal deploy leg and hinged footpad
        let top_mount = Pos2::new(c.x - w * 0.18, c.y - h * 0.36);
        let knee = Pos2::new(c.x - w * 0.04, c.y + h * 0.02);
        let foot = Pos2::new(c.x + w * 0.28, c.y + h * 0.38);
        let brace = Pos2::new(c.x - w * 0.24, c.y + h * 0.05);

        // Housing bracket
        let mount = Rect::from_center_size(
            Pos2::new(c.x - w * 0.22, c.y - h * 0.14),
            Vec2::new(w * 0.22, h * 0.52),
        );
        painter.rect_filled(mount, CornerRadius::same(2), base);
        painter.rect_stroke(mount, CornerRadius::same(2), outline, StrokeKind::Inside);

        // Outer piston & inner telescopic rod
        painter.line_segment([top_mount, knee], Stroke::new(4.0_f32, lo));
        painter.line_segment([knee, foot], Stroke::new(2.4_f32, accent));
        painter.line_segment([brace, knee], Stroke::new(1.8_f32, hi));
        // Footpad plate
        painter.line_segment(
            [
                Pos2::new(foot.x - 6.0, foot.y + 1.0),
                Pos2::new(foot.x + 6.0, foot.y + 1.0),
            ],
            Stroke::new(3.0_f32, TEXT_BRIGHT),
        );
    } else if def.is_decoupler() {
        // Iconic KSP black & yellow hazard-striped decoupler ring (or radial standoff manifold)
        let is_radial_only = def.node(sim_data::AttachNodeKind::Top).is_none()
            && def.node(sim_data::AttachNodeKind::Bottom).is_none();
        if is_radial_only {
            let body = Rect::from_center_size(c, Vec2::new(w * 0.26, h * 0.68));
            painter.rect_filled(body, CornerRadius::same(2), base);
            painter.rect_stroke(body, CornerRadius::same(2), outline, StrokeKind::Inside);
            // Standoff struts
            for fy in [-0.24_f32, 0.24] {
                let y = c.y + h * fy;
                painter.line_segment(
                    [Pos2::new(body.left() - w * 0.16, y), Pos2::new(body.right() + w * 0.16, y)],
                    Stroke::new(3.2_f32, accent),
                );
            }
            // Outward separation chevron
            let arr_x = body.right() + w * 0.16;
            painter.line_segment(
                [Pos2::new(arr_x - 3.0, c.y - 4.0), Pos2::new(arr_x + 2.0, c.y)],
                Stroke::new(1.6_f32, KSP_AMBER),
            );
            painter.line_segment(
                [Pos2::new(arr_x - 3.0, c.y + 4.0), Pos2::new(arr_x + 2.0, c.y)],
                Stroke::new(1.6_f32, KSP_AMBER),
            );
        } else {
            let ring_h = h * 0.34;
            let top_hw = if def.dimensions.radius_top < def.dimensions.radius_bottom {
                w * 0.34
            } else {
                w * 0.44
            };
            let bot_hw = w * 0.44;
            let pts = vec![
                Pos2::new(c.x - top_hw, c.y - ring_h * 0.5),
                Pos2::new(c.x + top_hw, c.y - ring_h * 0.5),
                Pos2::new(c.x + bot_hw, c.y + ring_h * 0.5),
                Pos2::new(c.x - bot_hw, c.y + ring_h * 0.5),
            ];
            painter.add(egui::Shape::convex_polygon(pts, base, outline));
            // Yellow hazard chevrons across the band
            for i in -2..=2 {
                let sx = c.x + (i as f32) * (bot_hw * 0.34);
                painter.line_segment(
                    [
                        Pos2::new(sx - 2.5, c.y + ring_h * 0.38),
                        Pos2::new(sx + 2.5, c.y - ring_h * 0.38),
                    ],
                    Stroke::new(2.8_f32, accent),
                );
            }
            // Upward arrow indicator showing separation side
            painter.line_segment(
                [Pos2::new(c.x, c.y - ring_h * 0.65), Pos2::new(c.x, c.y - ring_h * 1.05)],
                Stroke::new(1.4_f32, KSP_AMBER),
            );
            painter.line_segment(
                [
                    Pos2::new(c.x - 3.5, c.y - ring_h * 0.85),
                    Pos2::new(c.x, c.y - ring_h * 1.08),
                ],
                Stroke::new(1.4_f32, KSP_AMBER),
            );
            painter.line_segment(
                [
                    Pos2::new(c.x + 3.5, c.y - ring_h * 0.85),
                    Pos2::new(c.x, c.y - ring_h * 1.08),
                ],
                Stroke::new(1.4_f32, KSP_AMBER),
            );
        }
    } else if def.is_engine() {
        let is_srb = def
            .modules
            .iter()
            .any(|m| matches!(m, PartModule::Tank { .. }));
        if is_srb {
            // Tall white SRB casing + red hazard stripe + stubby nozzle at bottom
            let body = Rect::from_center_size(
                Pos2::new(c.x, c.y - h * 0.08),
                Vec2::new(w * 0.30, h * 0.68),
            );
            painter.rect_filled(body, CornerRadius::same(2), base);
            painter.rect_filled(
                Rect::from_min_max(
                    Pos2::new(body.left(), body.top() + body.height() * 0.16),
                    Pos2::new(body.right(), body.top() + body.height() * 0.30),
                ),
                CornerRadius::ZERO,
                accent,
            );
            painter.rect_stroke(body, CornerRadius::same(2), outline, StrokeKind::Inside);
            // Bottom SRB nozzle bell
            let bell = vec![
                Pos2::new(c.x - w * 0.10, body.bottom()),
                Pos2::new(c.x + w * 0.10, body.bottom()),
                Pos2::new(c.x + w * 0.19, c.y + h * 0.44),
                Pos2::new(c.x - w * 0.19, c.y + h * 0.44),
            ];
            painter.add(egui::Shape::convex_polygon(bell, Color32::from_rgb(66, 72, 82), outline));
        } else {
            // Liquid rocket engine: mounting collar + turbopump manifold + parabolic bell nozzle
            let collar = Rect::from_center_size(
                Pos2::new(c.x, c.y - h * 0.36),
                Vec2::new(w * 0.56, h * 0.14),
            );
            painter.rect_filled(collar, CornerRadius::same(2), hi);
            painter.rect_stroke(collar, CornerRadius::same(2), outline, StrokeKind::Inside);

            // Turbopump pipes
            let pump = Rect::from_center_size(
                Pos2::new(c.x - w * 0.12, c.y - h * 0.18),
                Vec2::new(w * 0.22, h * 0.20),
            );
            painter.rect_filled(pump, CornerRadius::same(2), accent);
            painter.rect_stroke(pump, CornerRadius::same(2), outline, StrokeKind::Inside);

            // Parabolic nozzle bell
            let throat_y = c.y - h * 0.14;
            let mid_y = c.y + h * 0.12;
            let exit_y = c.y + h * 0.42;
            let bell = vec![
                Pos2::new(c.x - w * 0.13, throat_y),
                Pos2::new(c.x + w * 0.13, throat_y),
                Pos2::new(c.x + w * 0.28, mid_y),
                Pos2::new(c.x + w * 0.34, exit_y),
                Pos2::new(c.x - w * 0.34, exit_y),
                Pos2::new(c.x - w * 0.28, mid_y),
            ];
            painter.add(egui::Shape::convex_polygon(bell, base, outline));
            // Cooling-channel highlight rib & regenerative rim
            painter.line_segment(
                [Pos2::new(c.x - w * 0.25, mid_y), Pos2::new(c.x + w * 0.25, mid_y)],
                Stroke::new(1.3_f32, accent),
            );
            painter.line_segment(
                [Pos2::new(c.x - w * 0.32, exit_y - 1.5), Pos2::new(c.x + w * 0.32, exit_y - 1.5)],
                Stroke::new(1.8_f32, shade_c32(accent, 1.15)),
            );
        }
    } else if def.has_command() {
        if def.dimensions.kind == ShapeKind::Cylinder {
            // Probe core or lander can
            let box_h = if def.dimensions.height < 0.6 { h * 0.38 } else { h * 0.62 };
            let body = Rect::from_center_size(c, Vec2::new(w * 0.56, box_h));
            painter.rect_filled(body, CornerRadius::same(3), base);
            painter.rect_filled(
                Rect::from_center_size(c, Vec2::new(w * 0.46, box_h * 0.35)),
                CornerRadius::same(2),
                accent,
            );
            // Status avionics LED / window
            painter.circle_filled(Pos2::new(c.x, c.y), 2.8, KSP_CYAN);
            painter.rect_stroke(body, CornerRadius::same(3), outline, StrokeKind::Inside);
        } else {
            // Iconic conical/frustum KSP Command Capsule with window + heat rim
            let top_hw = if def.dimensions.kind == ShapeKind::Cone {
                w * 0.08
            } else {
                w * 0.19
            };
            let bot_hw = w * 0.40;
            let top_y = c.y - h * 0.40;
            let bot_y = c.y + h * 0.36;
            let capsule = vec![
                Pos2::new(c.x - top_hw, top_y),
                Pos2::new(c.x + top_hw, top_y),
                Pos2::new(c.x + bot_hw, bot_y),
                Pos2::new(c.x - bot_hw, bot_y),
            ];
            painter.add(egui::Shape::convex_polygon(capsule, base, outline));
            // Metallic highlight along left flank
            painter.line_segment(
                [
                    Pos2::new(c.x - top_hw * 0.6, top_y + 3.0),
                    Pos2::new(c.x - bot_hw * 0.68, bot_y - 4.0),
                ],
                Stroke::new(2.0_f32, hi),
            );
            // Capsule viewport window
            let win = Rect::from_center_size(
                Pos2::new(c.x, c.y - h * 0.03),
                Vec2::new(w * 0.24, h * 0.18),
            );
            painter.rect_filled(win, CornerRadius::same(2), Color32::from_rgb(48, 128, 186));
            painter.rect_stroke(win, CornerRadius::same(2), Stroke::new(1.0_f32, accent), StrokeKind::Inside);
            // Thermal base rim
            painter.line_segment(
                [Pos2::new(c.x - bot_hw, bot_y), Pos2::new(c.x + bot_hw, bot_y)],
                Stroke::new(3.2_f32, Color32::from_rgb(42, 46, 54)),
            );
        }
    } else if def.dimensions.kind == ShapeKind::Fin {
        // Swept aerodynamic delta fin / titanium grid fin
        let pts = vec![
            Pos2::new(c.x - w * 0.34, c.y - h * 0.40),
            Pos2::new(c.x - w * 0.12, c.y - h * 0.40),
            Pos2::new(c.x + w * 0.38, c.y + h * 0.22),
            Pos2::new(c.x + w * 0.38, c.y + h * 0.40),
            Pos2::new(c.x - w * 0.34, c.y + h * 0.40),
        ];
        painter.add(egui::Shape::convex_polygon(pts, base, outline));
        // Colored leading-edge trim or waffle grid lines
        if def.id.contains("grid") {
            for k in -1..=1 {
                let y = c.y + (k as f32) * (h * 0.18);
                painter.line_segment(
                    [Pos2::new(c.x - w * 0.26, y), Pos2::new(c.x + w * 0.26, y)],
                    Stroke::new(1.0_f32, accent),
                );
            }
        } else {
            painter.line_segment(
                [
                    Pos2::new(c.x - w * 0.14, c.y - h * 0.36),
                    Pos2::new(c.x + w * 0.34, c.y + h * 0.22),
                ],
                Stroke::new(2.4_f32, accent),
            );
        }
    } else if def.dimensions.kind == ShapeKind::Cone {
        // Aerodynamic nosecone / payload fairing
        let bot_hw = w * 0.36;
        let pts = vec![
            Pos2::new(c.x, c.y - h * 0.44),
            Pos2::new(c.x + bot_hw, c.y + h * 0.38),
            Pos2::new(c.x - bot_hw, c.y + h * 0.38),
        ];
        painter.add(egui::Shape::convex_polygon(pts, base, outline));
        painter.line_segment(
            [
                Pos2::new(c.x - bot_hw * 0.72, c.y + h * 0.18),
                Pos2::new(c.x + bot_hw * 0.72, c.y + h * 0.18),
            ],
            Stroke::new(2.6_f32, accent),
        );
    } else {
        // Propellant tank / cylindrical utility module: domes, specular stripe, accent band, end caps
        let aspect = (def.dimensions.height / (def.dimensions.max_radius() * 2.0).max(0.2)) as f32;
        let body_h = (h * (0.48 + 0.12 * aspect.clamp(0.5, 3.0))).clamp(h * 0.44, h * 0.84);
        let body_w = (w * (0.60 - 0.06 * aspect.clamp(0.5, 3.0))).clamp(w * 0.36, w * 0.64);
        let body = Rect::from_center_size(c, Vec2::new(body_w, body_h));

        // Top/bottom metallic bulkhead caps
        painter.rect_filled(body, CornerRadius::same(3), base);
        // Specular left-side sheen & shaded right edge for 3D cylinder feel
        painter.rect_filled(
            Rect::from_min_max(
                Pos2::new(body.left() + body_w * 0.14, body.top() + 2.0),
                Pos2::new(body.left() + body_w * 0.34, body.bottom() - 2.0),
            ),
            CornerRadius::ZERO,
            hi,
        );
        painter.rect_filled(
            Rect::from_min_max(
                Pos2::new(body.right() - body_w * 0.22, body.top() + 2.0),
                Pos2::new(body.right() - 1.0, body.bottom() - 2.0),
            ),
            CornerRadius::ZERO,
            lo,
        );
        // Signature horizontal propellant stripe band
        painter.rect_filled(
            Rect::from_center_size(
                Pos2::new(c.x, c.y - body_h * 0.16),
                Vec2::new(body_w - 1.0, (body_h * 0.16).max(3.0)),
            ),
            CornerRadius::ZERO,
            accent,
        );
        // End-cap trim rings
        painter.line_segment(
            [Pos2::new(body.left(), body.top() + 2.0), Pos2::new(body.right(), body.top() + 2.0)],
            Stroke::new(2.0_f32, BEZEL_DARK),
        );
        painter.line_segment(
            [Pos2::new(body.left(), body.bottom() - 2.0), Pos2::new(body.right(), body.bottom() - 2.0)],
            Stroke::new(2.0_f32, BEZEL_DARK),
        );
        painter.rect_stroke(body, CornerRadius::same(3), outline, StrokeKind::Inside);
    }
}

// -----------------------------------------------------------------------------
// 2. KSP 1 Top-Center Altimeter + Atmosphere Strip + Vertical Speed Analog Dial
// -----------------------------------------------------------------------------

/// Authentic KSP 1 top-center compact instrument bar (~300 px wide, ~54 px tall):
/// - Mechanical rolling digital altitude drums (meters / km / Mm with crisp red unit badge)
/// - Segmented atmosphere density bar right underneath (light blue -> deep blue -> black vacuum)
///   with a bright white sliding pointer needle
/// - Circular logarithmic Vertical Speed (V/S) analog gauge on the right with orange needle
pub fn draw_ksp_altimeter(ui: &mut egui::Ui, telem: &FlightTelemetry, atmo_max_m: f64) {
    let size = Vec2::new(304.0, 54.0);
    let (rect, _resp) = ui.allocate_exact_size(size, Sense::hover());
    if !ui.is_rect_visible(rect) {
        return;
    }
    let painter = ui.painter_at(rect);

    // Metallic beveled instrument housing (trapezoidal-feel aerospace top bar)
    painter.rect_filled(rect, CornerRadius::same(6), PANEL_BG);
    painter.rect_stroke(
        rect,
        CornerRadius::same(6),
        Stroke::new(1.5_f32, BEZEL_LIGHT),
        StrokeKind::Inside,
    );

    // Subtle left hazard notch accent matching KSP 1 altimeter housing
    let hazard = Rect::from_min_size(rect.min + Vec2::new(4.0, 6.0), Vec2::new(7.0, 24.0));
    painter.rect_filled(hazard, CornerRadius::same(2), Color32::from_rgb(56, 62, 72));
    for i in 0..3 {
        let y = hazard.top() + 4.0 + (i as f32) * 7.0;
        painter.line_segment(
            [Pos2::new(hazard.left() + 1.0, y + 3.0), Pos2::new(hazard.right() - 1.0, y)],
            Stroke::new(2.0_f32, KSP_AMBER),
        );
    }

    // --- Rolling Mechanical 6-Digit Altitude Tumbler ---
    let alt_m = telem.altitude_m.max(0.0);
    let (display_val, unit_str, unit_bg) = if alt_m >= 10_000_000.0 {
        ((alt_m / 1_000_000.0).round() as u64, "M", Color32::from_rgb(54, 128, 198))
    } else if alt_m >= 100_000.0 {
        ((alt_m / 1_000.0).round() as u64, "K", Color32::from_rgb(186, 118, 28))
    } else {
        (alt_m.round() as u64, "m", Color32::from_rgb(176, 46, 38))
    };
    let digits = format!("{:06}", display_val.min(999_999));

    let drum_origin = Pos2::new(rect.left() + 16.0, rect.top() + 5.0);
    let drum_w = 24.0;
    let drum_h = 25.0;
    let drum_gap = 2.5;

    for (idx, ch) in digits.chars().enumerate() {
        let x = drum_origin.x + (idx as f32) * (drum_w + drum_gap);
        let drect = Rect::from_min_size(Pos2::new(x, drum_origin.y), Vec2::new(drum_w, drum_h));
        // Drum cylinder shading: dark top & bottom lips, bright brushed steel center
        painter.rect_filled(drect, CornerRadius::same(2), Color32::from_rgb(206, 214, 224));
        painter.rect_filled(
            Rect::from_min_size(drect.min, Vec2::new(drum_w, 4.0)),
            CornerRadius::ZERO,
            Color32::from_rgba_unmultiplied(16, 20, 28, 130),
        );
        painter.rect_filled(
            Rect::from_min_size(Pos2::new(drect.left(), drect.bottom() - 4.0), Vec2::new(drum_w, 4.0)),
            CornerRadius::ZERO,
            Color32::from_rgba_unmultiplied(16, 20, 28, 130),
        );
        painter.rect_stroke(
            drect,
            CornerRadius::same(2),
            Stroke::new(1.0_f32, Color32::from_rgb(38, 44, 54)),
            StrokeKind::Inside,
        );
        painter.text(
            drect.center(),
            Align2::CENTER_CENTER,
            ch.to_string(),
            FontId::monospace(16.5),
            Color32::from_rgb(16, 20, 26),
        );
    }

    // Unit badge drum ("m" / "K" / "M") right beside the 6 digits
    let unit_x = drum_origin.x + 6.0 * (drum_w + drum_gap) + 1.0;
    let unit_rect = Rect::from_min_size(Pos2::new(unit_x, drum_origin.y), Vec2::new(22.0, drum_h));
    painter.rect_filled(unit_rect, CornerRadius::same(2), unit_bg);
    painter.rect_stroke(
        unit_rect,
        CornerRadius::same(2),
        Stroke::new(1.0_f32, Color32::from_rgb(36, 40, 48)),
        StrokeKind::Inside,
    );
    painter.text(
        unit_rect.center(),
        Align2::CENTER_CENTER,
        unit_str,
        FontId::monospace(14.0),
        TEXT_BRIGHT,
    );

    // --- Atmosphere Density Segmented Gauge Underneath ---
    let atmo_rect = Rect::from_min_size(
        Pos2::new(drum_origin.x, drum_origin.y + drum_h + 5.0),
        Vec2::new(6.0 * (drum_w + drum_gap) + 21.0, 14.0),
    );
    painter.rect_filled(atmo_rect, CornerRadius::same(2), PANEL_BG_DARK);

    // 4 atmospheric density zones (left = Vacuum black -> upper deep blue -> mid blue -> sea-level sky blue)
    // Matches real KSP 1 screenshot: right = dense light-blue sea-level, left = black vacuum!
    let zone_colors = [
        Color32::from_rgb(12, 16, 24),
        Color32::from_rgb(24, 54, 108),
        Color32::from_rgb(46, 114, 186),
        Color32::from_rgb(104, 184, 242),
    ];
    let seg_w = atmo_rect.width() / (zone_colors.len() as f32);
    for (i, &col) in zone_colors.iter().enumerate() {
        let seg = Rect::from_min_size(
            Pos2::new(atmo_rect.left() + (i as f32) * seg_w, atmo_rect.top() + 1.0),
            Vec2::new(seg_w, atmo_rect.height() - 2.0),
        );
        painter.rect_filled(seg, CornerRadius::ZERO, col);
    }

    // Subtle tick marks along top of atmosphere bar
    for i in 1..12 {
        let tx = atmo_rect.left() + atmo_rect.width() * (i as f32 / 12.0);
        painter.line_segment(
            [Pos2::new(tx, atmo_rect.top() + 1.0), Pos2::new(tx, atmo_rect.top() + 4.5)],
            Stroke::new(0.8_f32, Color32::from_rgba_unmultiplied(230, 242, 255, 115)),
        );
    }
    painter.text(
        atmo_rect.center(),
        Align2::CENTER_CENTER,
        "ATMOSPHERE",
        FontId::proportional(8.0),
        Color32::from_rgba_unmultiplied(235, 245, 255, 175),
    );
    painter.rect_stroke(
        atmo_rect,
        CornerRadius::same(2),
        Stroke::new(1.0_f32, BEZEL_DARK),
        StrokeKind::Inside,
    );

    // White atmosphere density needle: 0 = vacuum (left), 1 = sea level (right)
    let pressure_norm = if atmo_max_m > 1.0 && telem.altitude_m < atmo_max_m {
        // Combine pressure ratio with log-scale falloff so upper-atmosphere transition stays visible
        let p = telem.atmo.pressure_ratio.clamp(0.0, 1.0);
        if p > 1e-5 {
            ((p.log10() + 5.0) / 5.0).clamp(0.0, 1.0) as f32
        } else {
            0.0
        }
    } else {
        0.0
    };
    let needle_x = atmo_rect.left() + 3.0 + pressure_norm * (atmo_rect.width() - 6.0);
    painter.line_segment(
        [
            Pos2::new(needle_x, atmo_rect.top() - 1.0),
            Pos2::new(needle_x, atmo_rect.bottom() + 1.0),
        ],
        Stroke::new(2.2_f32, Color32::WHITE),
    );
    painter.circle_filled(Pos2::new(needle_x, atmo_rect.bottom() - 1.0), 2.2, Color32::WHITE);

    // --- Circular Logarithmic Vertical Speed (V/S) Analog Dial on the Right ---
    let dial_r = 22.0;
    let dial_c = Pos2::new(rect.right() - dial_r - 7.0, rect.center().y);
    painter.circle_filled(dial_c, dial_r + 2.0, Color32::from_rgb(44, 50, 62));
    painter.circle_filled(dial_c, dial_r, Color32::from_rgb(20, 24, 32));
    painter.circle_stroke(dial_c, dial_r + 1.5, Stroke::new(1.3_f32, BEZEL_LIGHT));

    // Logarithmic tick marks from 0 (left = PI) clockwise up to +1000 (top-right) and CCW to -1000
    for &step in &[-3.0_f32, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0] {
        // step 0 -> PI (9 o'clock), +3 -> +0.25*PI (2 o'clock), -3 -> -0.25*PI (4 o'clock)
        // Screen Y is down, so clockwise (positive climb) decreases angle from PI toward 0!
        let ang = PI - step * (PI * 0.28);
        let dir = Vec2::new(ang.cos(), -ang.sin());
        let p0 = dial_c + dir * (dial_r - 5.5);
        let p1 = dial_c + dir * (dial_r - 1.5);
        let col = if step == 0.0 {
            KSP_AMBER
        } else {
            Color32::from_rgb(185, 198, 214)
        };
        painter.line_segment([p0, p1], Stroke::new(if step == 0.0 { 1.5_f32 } else { 1.0_f32 }, col));
    }

    // Small "V/S" label inside right side of dial
    painter.text(
        dial_c + Vec2::new(5.0, 0.0),
        Align2::CENTER_CENTER,
        "V/S",
        FontId::proportional(8.0),
        TEXT_MUTED,
    );

    // Logarithmic deflection of vertical speed needle: +/- 1, 10, 100, 1000 m/s
    let vs = telem.vertical_speed_m_s;
    let log_mag = (1.0 + vs.abs()).log10().clamp(0.0, 3.2) as f32;
    let signed_steps = log_mag * vs.signum() as f32;
    let needle_ang = PI - signed_steps * (PI * 0.27);
    let needle_dir = Vec2::new(needle_ang.cos(), -needle_ang.sin());
    let needle_col = if vs >= -0.5 { KSP_ORANGE_BRIGHT } else { KSP_RED };
    painter.line_segment(
        [dial_c - needle_dir * 3.0, dial_c + needle_dir * (dial_r - 4.0)],
        Stroke::new(2.0_f32, needle_col),
    );
    painter.circle_filled(dial_c, 2.8, BEZEL_LIGHT);
}

// -----------------------------------------------------------------------------
// 3. KSP 1 Slim Orange-Tabbed Vertical Staging Column (Flight & VAB)
// -----------------------------------------------------------------------------

/// User interaction emitted by `draw_ksp_staging_column`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StagingAction {
    MoveUp(u32),
    MoveDown(u32),
    SelectStage(u32),
    TriggerStage,
}

/// Slim iconic KSP 1 orange-tabbed vertical staging stack (~86 px wide in Flight, ~118 px in VAB):
/// - Stage number orange header tabs ordered top-to-bottom (0 at top, liftoff stage at bottom)
/// - Crisp mini-icons for propulsion/decoupler/recovery stage role
/// - Compact green propellant mini-bars in Flight, or stage Δv + TWR pills + ▲/▼ arrows in VAB
pub fn draw_ksp_staging_column(
    ui: &mut egui::Ui,
    stages: &[StageDeltaV],
    next_stage: u32,
    active_fuel_frac: f64,
    in_vab: bool,
) -> Option<StagingAction> {
    let col_w = if in_vab { 118.0 } else { 86.0 };
    ui.set_width(col_w);

    let mut action: Option<StagingAction> = None;

    // Sort display order like KSP 1: Stage 0 (recovery/top) at the top, highest liftoff stage at bottom!
    let mut ordered: Vec<&StageDeltaV> = stages.iter().collect();
    ordered.sort_by_key(|s| s.stage_index);

    ui.vertical(|ui| {
        ui.spacing_mut().item_spacing = Vec2::new(0.0, 4.0);

        if ordered.is_empty() {
            let (rect, _) = ui.allocate_exact_size(Vec2::new(col_w, 34.0), Sense::hover());
            let p = ui.painter_at(rect);
            p.rect_filled(rect, CornerRadius::same(4), PANEL_BG);
            p.rect_stroke(rect, CornerRadius::same(4), Stroke::new(1.0_f32, BEZEL_DARK), StrokeKind::Inside);
            p.text(
                rect.center(),
                Align2::CENTER_CENTER,
                "NO STAGES",
                FontId::monospace(9.5),
                TEXT_MUTED,
            );
            return;
        }

        for stage in ordered {
            let is_next = stage.stage_index == next_stage;
            let card_h = if in_vab { 46.0 } else { 42.0 };
            let (rect, resp) = ui.allocate_exact_size(Vec2::new(col_w, card_h), Sense::click());

            if resp.clicked() {
                action = Some(StagingAction::SelectStage(stage.stage_index));
            }

            if ui.is_rect_visible(rect) {
                let painter = ui.painter_at(rect);

                // Card body
                let card_bg = if is_next {
                    Color32::from_rgba_unmultiplied(36, 44, 56, 240)
                } else {
                    PANEL_BG
                };
                painter.rect_filled(rect, CornerRadius::same(4), card_bg);

                // Iconic KSP 1 orange header strip with diagonal hatch marks + stage index badge
                let tab_h = 15.0;
                let tab_rect = Rect::from_min_size(rect.min, Vec2::new(col_w, tab_h));
                let tab_col = if is_next { KSP_ORANGE_BRIGHT } else { KSP_ORANGE };
                painter.rect_filled(
                    tab_rect,
                    CornerRadius {
                        nw: 4,
                        ne: 4,
                        sw: 0,
                        se: 0,
                    },
                    tab_col,
                );
                // Three slanted KSP grip ticks on left edge of orange tab
                for i in 0..3 {
                    let gx = tab_rect.left() + 4.0 + (i as f32) * 3.5;
                    painter.line_segment(
                        [Pos2::new(gx, tab_rect.top() + 3.0), Pos2::new(gx + 2.0, tab_rect.bottom() - 3.0)],
                        Stroke::new(1.1_f32, Color32::from_rgba_unmultiplied(255, 240, 215, 190)),
                    );
                }
                painter.text(
                    Pos2::new(tab_rect.left() + 22.0, tab_rect.center().y),
                    Align2::LEFT_CENTER,
                    format!("S{}", stage.stage_index),
                    FontId::monospace(10.5),
                    Color32::from_rgb(20, 14, 10),
                );

                // Stage body area below orange tab
                let body = Rect::from_min_max(
                    Pos2::new(rect.left() + 4.0, tab_rect.bottom() + 3.0),
                    Pos2::new(rect.right() - 4.0, rect.bottom() - 3.0),
                );

                // Left mini-icon badge (engine nozzle silhouette)
                let icon_rect = Rect::from_min_size(body.min, Vec2::new(16.0, 20.0));
                painter.rect_filled(icon_rect, CornerRadius::same(2), TILE_BG);
                draw_stage_mini_icon(&painter, icon_rect, stage.thrust_vac_n > 0.0, stage.stage_index == 0);

                if in_vab {
                    // VAB view: Δv + TWR pills cleanly beside icon
                    let text_x = icon_rect.right() + 5.0;
                    painter.text(
                        Pos2::new(text_x, body.top() + 5.0),
                        Align2::LEFT_CENTER,
                        format!("{:.0} m/s", stage.dv_vac_m_s),
                        FontId::monospace(10.0),
                        KSP_CYAN,
                    );
                    let twr_col = if stage.twr_sl >= 1.15 {
                        KSP_GREEN
                    } else if stage.twr_sl >= 1.0 {
                        KSP_AMBER
                    } else {
                        TEXT_MUTED
                    };
                    painter.text(
                        Pos2::new(text_x, body.top() + 16.5),
                        Align2::LEFT_CENTER,
                        format!("TWR {:.2}", stage.twr_sl),
                        FontId::monospace(9.0),
                        twr_col,
                    );
                } else {
                    // Flight view: iconic KSP green horizontal fuel mini-bar + Δv label
                    let bar_x = icon_rect.right() + 4.0;
                    let bar_w = (body.right() - bar_x).max(16.0);
                    let fuel_frac = if is_next {
                        active_fuel_frac.clamp(0.0, 1.0) as f32
                    } else if stage.stage_index > next_stage {
                        0.0
                    } else {
                        1.0
                    };
                    let bar_rect = Rect::from_min_size(Pos2::new(bar_x, body.top() + 2.0), Vec2::new(bar_w, 8.0));
                    painter.rect_filled(bar_rect, CornerRadius::same(2), Color32::from_rgb(24, 34, 24));
                    if fuel_frac > 0.005 {
                        let fill_rect = Rect::from_min_size(
                            bar_rect.min,
                            Vec2::new(bar_rect.width() * fuel_frac, bar_rect.height()),
                        );
                        let fill_col = if fuel_frac < 0.15 { KSP_AMBER } else { KSP_GREEN };
                        painter.rect_filled(fill_rect, CornerRadius::same(2), fill_col);
                    }
                    painter.rect_stroke(bar_rect, CornerRadius::same(2), Stroke::new(0.8_f32, BEZEL_DARK), StrokeKind::Inside);

                    painter.text(
                        Pos2::new(bar_x, body.top() + 16.0),
                        Align2::LEFT_CENTER,
                        format!("{:.0}m/s", stage.dv_vac_m_s),
                        FontId::monospace(8.5),
                        TEXT_MUTED,
                    );
                }

                let border_col = if is_next { KSP_ORANGE_BRIGHT } else { BEZEL_DARK };
                painter.rect_stroke(
                    rect,
                    CornerRadius::same(4),
                    Stroke::new(if is_next { 1.4_f32 } else { 1.0_f32 }, border_col),
                    StrokeKind::Inside,
                );
            }

            // VAB reorder micro-buttons (▲ / ▼) in the right side of the orange header bar
            if in_vab {
                let up_rect = Rect::from_min_size(
                    Pos2::new(rect.right() - 32.0, rect.top() + 1.0),
                    Vec2::new(14.0, 13.0),
                );
                let dn_rect = Rect::from_min_size(
                    Pos2::new(rect.right() - 16.0, rect.top() + 1.0),
                    Vec2::new(14.0, 13.0),
                );
                let up_resp = ui.interact(up_rect, ui.id().with(("stg_up", stage.stage_index)), Sense::click());
                let dn_resp = ui.interact(dn_rect, ui.id().with(("stg_dn", stage.stage_index)), Sense::click());
                let painter = ui.painter();
                painter.text(
                    up_rect.center(),
                    Align2::CENTER_CENTER,
                    "^",
                    FontId::monospace(10.0),
                    if up_resp.hovered() { Color32::WHITE } else { Color32::from_rgb(32, 20, 10) },
                );
                painter.text(
                    dn_rect.center(),
                    Align2::CENTER_CENTER,
                    "v",
                    FontId::monospace(10.0),
                    if dn_resp.hovered() { Color32::WHITE } else { Color32::from_rgb(32, 20, 10) },
                );
                if up_resp.clicked() {
                    action = Some(StagingAction::MoveUp(stage.stage_index));
                } else if dn_resp.clicked() {
                    action = Some(StagingAction::MoveDown(stage.stage_index));
                }
            }
        }

        // In Flight mode, add a compact green-LED KSP "STAGE [SPC]" trigger strip right at the bottom
        if !in_vab {
            let (srect, sresp) = ui.allocate_exact_size(Vec2::new(col_w, 22.0), Sense::click());
            if sresp.clicked() {
                action = Some(StagingAction::TriggerStage);
            }
            if ui.is_rect_visible(srect) {
                let p = ui.painter_at(srect);
                let bg = if sresp.hovered() {
                    Color32::from_rgb(44, 62, 46)
                } else {
                    Color32::from_rgb(28, 36, 32)
                };
                p.rect_filled(srect, CornerRadius::same(4), bg);
                p.circle_filled(Pos2::new(srect.left() + 10.0, srect.center().y), 4.0, KSP_GREEN);
                p.text(
                    Pos2::new(srect.left() + 19.0, srect.center().y),
                    Align2::LEFT_CENTER,
                    format!("STG {}", next_stage),
                    FontId::monospace(10.0),
                    TEXT_BRIGHT,
                );
                p.rect_stroke(srect, CornerRadius::same(4), Stroke::new(1.0_f32, KSP_GREEN), StrokeKind::Inside);
            }
        }
    });

    action
}

fn draw_stage_mini_icon(painter: &egui::Painter, rect: Rect, has_engine: bool, is_recovery: bool) {
    let c = rect.center();
    if is_recovery && !has_engine {
        // Parachute mini-dome
        painter.circle_stroke(Pos2::new(c.x, c.y - 2.0), 4.5, Stroke::new(1.3_f32, KSP_ORANGE_BRIGHT));
        painter.line_segment([Pos2::new(c.x - 4.0, c.y), Pos2::new(c.x, c.y + 6.0)], Stroke::new(1.0_f32, TEXT_MUTED));
        painter.line_segment([Pos2::new(c.x + 4.0, c.y), Pos2::new(c.x, c.y + 6.0)], Stroke::new(1.0_f32, TEXT_MUTED));
    } else if has_engine {
        // Mini rocket nozzle bell
        let pts = vec![
            Pos2::new(c.x - 2.5, c.y - 5.0),
            Pos2::new(c.x + 2.5, c.y - 5.0),
            Pos2::new(c.x + 5.0, c.y + 4.0),
            Pos2::new(c.x - 5.0, c.y + 4.0),
        ];
        painter.add(egui::Shape::convex_polygon(pts, TEXT_BRIGHT, Stroke::NONE));
        painter.line_segment(
            [Pos2::new(c.x, c.y + 4.5), Pos2::new(c.x, c.y + 7.5)],
            Stroke::new(2.0_f32, KSP_ORANGE_BRIGHT),
        );
    } else {
        // Mini decoupler split bars
        painter.line_segment([Pos2::new(c.x - 5.0, c.y - 2.5), Pos2::new(c.x + 5.0, c.y - 2.5)], Stroke::new(2.0_f32, KSP_AMBER));
        painter.line_segment([Pos2::new(c.x - 5.0, c.y + 2.5), Pos2::new(c.x + 5.0, c.y + 2.5)], Stroke::new(2.0_f32, TEXT_MUTED));
    }
}

// -----------------------------------------------------------------------------
// 4. KSP 1 Bottom-Left VAB Dock (Symmetry Pie, Angle Snap, CoM/CoP, Δv Pill & Engineer)
// -----------------------------------------------------------------------------

const SYMMETRY_CYCLE: [u8; 8] = [1, 2, 3, 4, 5, 6, 7, 8];

/// Authentic KSP 1 bottom-left VAB tool dock:
/// - Radial Symmetry pie icon (`1x..8x`, click cycles)
/// - Angle Snap hexagon toggle (snap vs free circle)
/// - CoM (yellow black-quadrant) & CoP (cyan arrow) 3D overlay toggles
/// - Compact `Δv / TWR / Mass` telemetry pill
/// - Engineer's Report badge button (green ✓ / amber ! / red ✕ — opens popover only when clicked)
#[allow(clippy::too_many_arguments)]
pub fn draw_vab_bottom_dock(
    ui: &mut egui::Ui,
    symmetry: &mut u8,
    angle_snap: &mut bool,
    show_com: &mut bool,
    show_cop: &mut bool,
    total_dv_vac: f64,
    pad_twr: f64,
    wet_mass_t: f64,
    err_count: usize,
    warn_count: usize,
    engineer_open: &mut bool,
) {
    egui::Frame::new()
        .fill(PANEL_BG)
        .stroke(Stroke::new(1.2_f32, BEZEL_LIGHT))
        .corner_radius(CornerRadius::same(7))
        .inner_margin(egui::Margin::symmetric(8, 5))
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing = Vec2::new(6.0, 0.0);

                // 1. Symmetry Radial Pie Icon (32x32)
                let (sym_rect, sym_resp) = ui.allocate_exact_size(Vec2::splat(32.0), Sense::click());
                if sym_resp.clicked() {
                    let cur_idx = SYMMETRY_CYCLE
                        .iter()
                        .position(|&s| s == *symmetry)
                        .unwrap_or(0);
                    *symmetry = SYMMETRY_CYCLE[(cur_idx + 1) % SYMMETRY_CYCLE.len()];
                }
                if ui.is_rect_visible(sym_rect) {
                    let p = ui.painter_at(sym_rect);
                    let c = sym_rect.center();
                    let r = 13.5;
                    p.circle_filled(c, r, if sym_resp.hovered() { TILE_BG_HOVER } else { TILE_BG });
                    p.circle_stroke(c, r, Stroke::new(1.3_f32, KSP_AMBER));
                    let n = (*symmetry).max(1) as usize;
                    if n == 1 {
                        p.circle_filled(c, 3.2, KSP_AMBER);
                    } else {
                        for k in 0..n {
                            let a = -PI * 0.5 + TAU * (k as f32) / (n as f32);
                            let dot = c + Vec2::new(a.cos(), a.sin()) * 7.8;
                            p.circle_filled(dot, 2.1, KSP_AMBER);
                        }
                    }
                    p.text(
                        Pos2::new(sym_rect.right() - 2.0, sym_rect.bottom() - 1.0),
                        Align2::RIGHT_BOTTOM,
                        format!("{}x", *symmetry),
                        FontId::monospace(8.5),
                        TEXT_BRIGHT,
                    );
                }
                sym_resp.on_hover_text("Symmetry count (click to cycle 1× through 8×)");

                // 2. Angle Snap Hexagon Toggle (32x32)
                let (snap_rect, snap_resp) = ui.allocate_exact_size(Vec2::splat(32.0), Sense::click());
                if snap_resp.clicked() {
                    *angle_snap = !*angle_snap;
                }
                if ui.is_rect_visible(snap_rect) {
                    let p = ui.painter_at(snap_rect);
                    let c = snap_rect.center();
                    let r = 13.5;
                    let col = if *angle_snap { KSP_AMBER } else { TEXT_MUTED };
                    p.circle_filled(c, r, if snap_resp.hovered() { TILE_BG_HOVER } else { TILE_BG });
                    p.circle_stroke(c, r, Stroke::new(1.2_f32, if *angle_snap { KSP_AMBER } else { BEZEL_DARK }));
                    if *angle_snap {
                        // Crisp hexagon representing quantized angle & height snap
                        let hex: Vec<Pos2> = (0..6)
                            .map(|i| {
                                let a = TAU * (i as f32) / 6.0;
                                c + Vec2::new(a.cos(), a.sin()) * 7.5
                            })
                            .collect();
                        p.add(egui::Shape::closed_line(hex, Stroke::new(1.6_f32, col)));
                        p.circle_filled(c, 2.0, col);
                    } else {
                        // Smooth circle representing free placement
                        p.circle_stroke(c, 7.5, Stroke::new(1.5_f32, col));
                    }
                }
                snap_resp.on_hover_text(if *angle_snap {
                    "Angle & 0.25m Height Snap: ON (click for Free)"
                } else {
                    "Angle & Height Snap: FREE (click to Snap)"
                });

                // 3. CoM Toggle Icon (Yellow/Black quartered engineering sphere)
                let (com_rect, com_resp) = ui.allocate_exact_size(Vec2::splat(30.0), Sense::click());
                if com_resp.clicked() {
                    *show_com = !*show_com;
                }
                if ui.is_rect_visible(com_rect) {
                    let p = ui.painter_at(com_rect);
                    let c = com_rect.center();
                    let active = *show_com;
                    p.rect_filled(
                        com_rect,
                        CornerRadius::same(5),
                        if active { Color32::from_rgb(56, 48, 22) } else { TILE_BG },
                    );
                    p.circle_filled(c, 7.5, if active { KSP_AMBER } else { TEXT_MUTED });
                    p.line_segment([c + Vec2::new(-7.5, 0.0), c + Vec2::new(7.5, 0.0)], Stroke::new(1.3_f32, PANEL_BG_DARK));
                    p.line_segment([c + Vec2::new(0.0, -7.5), c + Vec2::new(0.0, 7.5)], Stroke::new(1.3_f32, PANEL_BG_DARK));
                    p.rect_stroke(
                        com_rect,
                        CornerRadius::same(5),
                        Stroke::new(1.2_f32, if active { KSP_AMBER } else { BEZEL_DARK }),
                        StrokeKind::Inside,
                    );
                }
                com_resp.on_hover_text("Toggle Center of Mass (CoM) 3D overlay");

                // 4. CoP Toggle Icon (Cyan aerodynamic lift/pressure icon)
                let (cop_rect, cop_resp) = ui.allocate_exact_size(Vec2::splat(30.0), Sense::click());
                if cop_resp.clicked() {
                    *show_cop = !*show_cop;
                }
                if ui.is_rect_visible(cop_rect) {
                    let p = ui.painter_at(cop_rect);
                    let c = cop_rect.center();
                    let active = *show_cop;
                    let col = if active { KSP_CYAN } else { TEXT_MUTED };
                    p.rect_filled(
                        cop_rect,
                        CornerRadius::same(5),
                        if active { Color32::from_rgb(20, 48, 62) } else { TILE_BG },
                    );
                    p.circle_stroke(c + Vec2::new(0.0, 2.0), 6.0, Stroke::new(1.6_f32, col));
                    p.line_segment([c + Vec2::new(0.0, 2.0), c + Vec2::new(0.0, -9.0)], Stroke::new(1.8_f32, col));
                    p.line_segment([c + Vec2::new(-3.5, -5.5), c + Vec2::new(0.0, -9.5)], Stroke::new(1.6_f32, col));
                    p.line_segment([c + Vec2::new(3.5, -5.5), c + Vec2::new(0.0, -9.5)], Stroke::new(1.6_f32, col));
                    p.rect_stroke(
                        cop_rect,
                        CornerRadius::same(5),
                        Stroke::new(1.2_f32, if active { KSP_CYAN } else { BEZEL_DARK }),
                        StrokeKind::Inside,
                    );
                }
                cop_resp.on_hover_text("Toggle Center of Pressure / Lift (CoP) 3D overlay");

                ui.separator();

                // 5. Compact Δv / TWR / Mass Pill
                let dv_col = if total_dv_vac >= 4500.0 {
                    KSP_GREEN
                } else if total_dv_vac >= 3500.0 {
                    KSP_CYAN
                } else {
                    KSP_AMBER
                };
                let twr_col = if pad_twr >= 1.15 {
                    KSP_GREEN
                } else if pad_twr >= 1.0 {
                    KSP_AMBER
                } else {
                    KSP_RED
                };
                ui.vertical(|ui| {
                    ui.spacing_mut().item_spacing = Vec2::new(0.0, 1.0);
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing = Vec2::new(8.0, 0.0);
                        ui.label(
                            egui::RichText::new(format!("Δv {:.0} m/s", total_dv_vac))
                                .monospace()
                                .strong()
                                .size(11.5)
                                .color(dv_col),
                        );
                        ui.label(
                            egui::RichText::new(format!("TWR {:.2}", pad_twr))
                                .monospace()
                                .strong()
                                .size(11.5)
                                .color(twr_col),
                        );
                    });
                    ui.label(
                        egui::RichText::new(format!("Wet Mass: {:.2} t", wet_mass_t))
                            .monospace()
                            .size(10.0)
                            .color(TEXT_MUTED),
                    );
                });

                ui.separator();

                // 6. Engineer's Report Badge Button (green OK / amber ! / red ERR — opens popover on click)
                let (badge_col, badge_sym, tip) = if err_count > 0 {
                    (
                        KSP_RED,
                        format!("ERR {}", err_count),
                        format!("Engineer's Report: {err_count} error(s), {warn_count} warning(s)"),
                    )
                } else if warn_count > 0 {
                    (
                        KSP_AMBER,
                        format!("! {}", warn_count),
                        format!("Engineer's Report: {warn_count} warning(s)"),
                    )
                } else {
                    (
                        KSP_GREEN,
                        "OK".to_string(),
                        "Engineer's Report: All pre-flight checks nominal".to_string(),
                    )
                };

                let (eng_rect, eng_resp) = ui.allocate_exact_size(Vec2::new(56.0, 28.0), Sense::click());
                if eng_resp.clicked() {
                    *engineer_open = !*engineer_open;
                }
                if ui.is_rect_visible(eng_rect) {
                    let p = ui.painter_at(eng_rect);
                    let fill = if *engineer_open {
                        Color32::from_rgb(42, 54, 68)
                    } else if eng_resp.hovered() {
                        TILE_BG_HOVER
                    } else {
                        TILE_BG
                    };
                    p.rect_filled(eng_rect, CornerRadius::same(5), fill);
                    p.rect_stroke(
                        eng_rect,
                        CornerRadius::same(5),
                        Stroke::new(if *engineer_open { 1.6_f32 } else { 1.2_f32 }, badge_col),
                        StrokeKind::Inside,
                    );
                    p.text(
                        eng_rect.center(),
                        Align2::CENTER_CENTER,
                        badge_sym,
                        FontId::monospace(11.0),
                        badge_col,
                    );
                }
                eng_resp.on_hover_text(tip);
            });
        });
}

// -----------------------------------------------------------------------------
// 5. KSP 1 Right-Click Part Action Window (PAW) Floating Next to Clicked Part
// -----------------------------------------------------------------------------

/// Outcome returned from `draw_part_action_window` so the caller can refresh scene/checks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PawAction {
    None,
    Changed,
    GrabSubtree,
    ReRoot,
    Duplicated,
    Deleted,
    Closed,
}

/// Juno-style "PROCEDURAL TANK" PAW section: live diameter & length sliders with real meters, a
/// volume readout and a `1:1` reset. Returns `true` if the tank was resized this frame.
fn draw_procedural_tank_section(
    ui: &mut egui::Ui,
    inst: &PartInstance,
    def: &PartDef,
    hangar: &mut HangarState,
    catalog: &GameCatalog,
) -> bool {
    let mut changed = false;
    let scale = inst.scale_for(def);
    let dims = scale.apply(def.dimensions);

    ui.separator();
    ui.horizontal(|ui| {
        ui.label(
            egui::RichText::new("PROCEDURAL TANK")
                .monospace()
                .size(10.0)
                .color(KSP_CYAN),
        );
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            let reset = ui
                .add_enabled(inst.is_scaled(), egui::Button::new("1:1").small())
                .on_hover_text("Reset to catalog diameter & length");
            if reset.clicked() {
                changed |= hangar.set_part_tank_scale(inst.uid, 1.0, 1.0, catalog);
            }
        });
    });

    egui::Grid::new(("paw_procedural_tank", inst.uid))
        .num_columns(3)
        .spacing(Vec2::new(5.0, 3.0))
        .show(ui, |ui| {
            ui.spacing_mut().slider_width = 62.0;
            let (mut radius, mut height) = (scale.radius, scale.height);
            let rows = [
                ("Diameter", &mut radius, TANK_RADIUS_SCALE_RANGE, 2.0 * dims.max_radius()),
                ("Length", &mut height, TANK_HEIGHT_SCALE_RANGE, dims.height),
            ];
            let (mut edited, mut released) = (false, false);
            for (label, value, range, meters) in rows {
                ui.label(egui::RichText::new(label).small().color(TEXT_MUTED));
                let resp = ui.add(
                    egui::Slider::new(value, range)
                        .step_by(0.01)
                        .fixed_decimals(2)
                        .suffix("×"),
                );
                edited |= resp.changed();
                released |= !resp.dragged() && (resp.changed() || resp.drag_stopped());
                ui.label(
                    egui::RichText::new(format!("{meters:.2} m"))
                        .monospace()
                        .size(10.0)
                        .color(KSP_ORANGE_BRIGHT),
                );
                ui.end_row();
            }
            if edited {
                changed |= hangar.drag_part_tank_scale(inst.uid, radius, height, catalog);
            }
            // One slider gesture (or one typed value) = one Ctrl+Z step.
            if released {
                hangar.end_tank_scale_drag();
            }
        });

    let fuel_t = catalog.part_propellant_mass_kg(def, inst.fuel_fill_ratio) * scale.volume() / 1000.0;
    let dry_t = def.dry_mass_kg * scale.dry_mass() / 1000.0;
    ui.horizontal(|ui| {
        ui.label(egui::RichText::new("Volume").small().color(TEXT_MUTED));
        ui.label(
            egui::RichText::new(format!("×{:.2}", scale.volume()))
                .monospace()
                .strong()
                .color(KSP_ORANGE_BRIGHT),
        );
    });
    ui.label(
        egui::RichText::new(format!("fuel {fuel_t:.1} t · dry {dry_t:.2} t"))
            .monospace()
            .size(9.5)
            .color(TEXT_MUTED),
    );
    ui.separator();
    changed
}

/// Authentic KSP 1 Right-Click Part Action Window (PAW) floating cleanly next to `anchor_pos`
/// (~235 px dark aerospace card):
/// - Part Name & category/mode header + close `×`
/// - Fuel Fill % slider (if part has a propellant tank)
/// - Procedural Tank diameter / length sliders with live meters & volume (tanks only)
/// - Symmetry `1×..8×` selector (if radially attached)
/// - Vertical Offset slider (if radially attached)
/// - Stage `- / +` stepper
/// - Swap same-category part dropdown (preserves subtree!)
/// - Duplicate & Delete buttons
pub fn draw_part_action_window(
    ctx: &egui::Context,
    anchor_pos: Pos2,
    hangar: &mut HangarState,
    catalog: &GameCatalog,
    career: &sim_core::CareerState,
) -> PawAction {
    let Some(sel_uid) = hangar.selected_uid else {
        return PawAction::Closed;
    };
    let Some(inst) = hangar.blueprint.parts.iter().find(|p| p.uid == sel_uid).cloned() else {
        return PawAction::Closed;
    };
    let Some(def) = catalog.part(&inst.part_id) else {
        return PawAction::Closed;
    };

    let is_root = inst.parent_uid.is_none();
    let is_radial = inst.attach_mode == AttachMode::Radial;
    let has_prop_tank = catalog.part_propellant_mass_kg(def, 1.0) > 1e-3;
    let category: PartCategory = def.category;

    // Keep the floating card cleanly inside the viewport bounds
    let screen = ctx.screen_rect();
    let card_w = 236.0;
    let card_h = if category == PartCategory::Tank { 350.0 } else { 260.0 };
    let clamped_x = anchor_pos
        .x
        .clamp(screen.left() + 12.0, (screen.right() - card_w - 12.0).max(screen.left() + 12.0));
    let clamped_y = anchor_pos
        .y
        .clamp(screen.top() + 36.0, (screen.bottom() - card_h).max(screen.top() + 36.0));

    let mut result = PawAction::None;

    egui::Area::new(egui::Id::new("ksp_part_action_window"))
        .fixed_pos(Pos2::new(clamped_x, clamped_y))
        .order(egui::Order::Foreground)
        .show(ctx, |ui| {
            egui::Frame::new()
                .fill(PANEL_BG)
                .stroke(Stroke::new(1.3_f32, KSP_ORANGE))
                .corner_radius(CornerRadius::same(6))
                .inner_margin(egui::Margin::same(8))
                .show(ui, |ui| {
                    ui.set_width(card_w - 16.0);

                    // Header row: Part name + close button
                    ui.horizontal(|ui| {
                        ui.label(
                            egui::RichText::new(&def.name)
                                .strong()
                                .size(12.0)
                                .color(KSP_ORANGE_BRIGHT),
                        );
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if ui.small_button("×").on_hover_text("Close PAW").clicked() {
                                result = PawAction::Closed;
                            }
                        });
                    });
                    ui.label(
                        egui::RichText::new(format!(
                            "#{} · {} · {:?}",
                            inst.uid,
                            category.label(),
                            inst.attach_mode
                        ))
                        .monospace()
                        .size(9.5)
                        .color(TEXT_MUTED),
                    );
                    ui.separator();

                    // 1. Propellant Fuel Fill Slider (only for tanks)
                    if has_prop_tank {
                        let mut fill_pct = (inst.fuel_fill_ratio * 100.0) as f32;
                        ui.horizontal(|ui| {
                            ui.label(egui::RichText::new("Fuel").small().color(TEXT_MUTED));
                            let slider = egui::Slider::new(&mut fill_pct, 0.0..=100.0)
                                .suffix("%")
                                .fixed_decimals(0);
                            if ui.add(slider).changed() {
                                hangar.set_selected_fuel_ratio((fill_pct as f64) / 100.0);
                                result = PawAction::Changed;
                            }
                        });
                    }

                    // 1b. Procedural Tank diameter & length (only for tanks)
                    if category == PartCategory::Tank
                        && draw_procedural_tank_section(ui, &inst, def, hangar, catalog)
                    {
                        result = PawAction::Changed;
                    }

                    // 2. Radial Symmetry (1x..8x) & Vertical Offset Slider (only for radial parts)
                    if is_radial {
                        ui.horizontal(|ui| {
                            ui.label(egui::RichText::new("Sym").small().color(TEXT_MUTED));
                            for &s in &SYMMETRY_CYCLE {
                                let selected = inst.symmetry_count == s;
                                if ui.selectable_label(selected, format!("{s}×")).clicked() && !selected {
                                    hangar.set_selected_symmetry(s);
                                    result = PawAction::Changed;
                                }
                            }
                        });

                        let mut y_off = inst.local_offset[1] as f32;
                        ui.horizontal(|ui| {
                            ui.label(egui::RichText::new("Y Off").small().color(TEXT_MUTED));
                            let slider = egui::Slider::new(&mut y_off, -10.0..=10.0)
                                .suffix(" m")
                                .step_by(0.05)
                                .fixed_decimals(2);
                            if ui.add(slider).changed() {
                                let delta = (y_off as f64) - inst.local_offset[1];
                                hangar.set_selected_vertical_offset(delta);
                                result = PawAction::Changed;
                            }
                        });
                    }

                    // 3. Stage Stepper (- / S# / +)
                    ui.horizontal(|ui| {
                        ui.label(egui::RichText::new("Stage").small().color(TEXT_MUTED));
                        if ui.small_button("−").clicked() && inst.stage_index > 0 {
                            hangar.adjust_part_stage(inst.uid, -1);
                            result = PawAction::Changed;
                        }
                        ui.label(
                            egui::RichText::new(format!("S{}", inst.stage_index))
                                .monospace()
                                .strong()
                                .color(KSP_ORANGE_BRIGHT),
                        );
                        if ui.small_button("+").clicked() {
                            hangar.adjust_part_stage(inst.uid, 1);
                            result = PawAction::Changed;
                        }
                    });

                    // 4. Swap Same-Category Part Dropdown (filtered by Career tech unlocks!)
                    let same_cat: Vec<&PartDef> = catalog
                        .parts
                        .values()
                        .filter(|p| p.category == category && career.is_part_unlocked(&p.id))
                        .collect();
                    if same_cat.len() > 1 {
                        ui.horizontal(|ui| {
                            ui.label(egui::RichText::new("Swap").small().color(TEXT_MUTED));
                            egui::ComboBox::from_id_salt(("paw_swap", inst.uid))
                                .width(155.0)
                                .selected_text(short_part_label(&def.name))
                                .show_ui(ui, |ui| {
                                    for cand in same_cat {
                                        let is_cur = cand.id == inst.part_id;
                                        if ui.selectable_label(is_cur, &cand.name).clicked() && !is_cur {
                                            hangar.swap_part_type_keeping_scale(&cand.id, catalog);
                                            result = PawAction::Changed;
                                        }
                                    }
                                });
                        });
                    }

                    // 4b. Fine Move / Offset Gizmo Nudges (X / Y / Z ±0.20 m + Reset Snap)
                    if !is_root {
                        ui.horizontal(|ui| {
                            ui.spacing_mut().item_spacing = Vec2::new(3.0, 0.0);
                            ui.label(egui::RichText::new("Move").small().color(TEXT_MUTED));
                            if ui.small_button("Y-").on_hover_text("Shift down 0.20 m").clicked() {
                                hangar.nudge_part_offset(inst.uid, [0.0, -0.20, 0.0], catalog);
                                result = PawAction::Changed;
                            }
                            if ui.small_button("Y+").on_hover_text("Shift up 0.20 m").clicked() {
                                hangar.nudge_part_offset(inst.uid, [0.0, 0.20, 0.0], catalog);
                                result = PawAction::Changed;
                            }
                            if is_radial {
                                if ui.small_button("In").on_hover_text("Shift inward 0.15 m").clicked() {
                                    hangar.nudge_part_offset(inst.uid, [-0.15, 0.0, 0.0], catalog);
                                    result = PawAction::Changed;
                                }
                                if ui.small_button("Out").on_hover_text("Shift outward 0.15 m").clicked() {
                                    hangar.nudge_part_offset(inst.uid, [0.15, 0.0, 0.0], catalog);
                                    result = PawAction::Changed;
                                }
                            }
                            if ui.small_button("Reset").on_hover_text("Re-snap to canonical node").clicked() {
                                hangar.reset_part_offset(inst.uid, catalog);
                                result = PawAction::Changed;
                            }
                        });
                    }

                    // 5. Detach/Move Subtree, Duplicate & Delete action buttons (disabled cleanly on root pod)
                    ui.separator();
                    ui.horizontal(|ui| {
                        let grab_btn = ui
                            .add_enabled(
                                !is_root,
                                egui::Button::new(egui::RichText::new("Detach").color(KSP_CYAN)),
                            )
                            .on_hover_text("Grab this part & all child parts to move or park in mid-air")
                            .on_disabled_hover_text("Drag root pod directly with LMB to lift the rocket");
                        if grab_btn.clicked() {
                            result = PawAction::GrabSubtree;
                        }

                        if !is_root && inst.symmetry_count <= 1 && inst.attach_mode != AttachMode::Radial {
                            if ui
                                .button(egui::RichText::new("Root").color(KSP_AMBER))
                                .on_hover_text("Make this part the new root (KSP Re-Root tool)")
                                .clicked()
                            {
                                result = PawAction::ReRoot;
                            }
                        }

                        let dup_btn = ui
                            .add_enabled(!is_root, egui::Button::new("Dup"))
                            .on_disabled_hover_text("Cannot duplicate root pod");
                        if dup_btn.clicked() {
                            hangar.duplicate_selected(catalog);
                            result = PawAction::Duplicated;
                        }

                        let del_btn = ui
                            .add_enabled(
                                !is_root,
                                egui::Button::new(egui::RichText::new("Del").color(KSP_RED)),
                            )
                            .on_disabled_hover_text("Cannot delete root pod");
                        if del_btn.clicked() {
                            hangar.delete_selected_part();
                            result = PawAction::Deleted;
                        }
                    });
                });
        });

    result
}

#[cfg(test)]
mod tests {
    use super::*;
    use egui::{Event, Modifiers, PointerButton, RawInput, Shape};
    use std::path::PathBuf;

    const SCREEN: Rect = Rect::from_min_max(Pos2::ZERO, Pos2::new(1280.0, 720.0));

    struct PawHarness {
        ctx: egui::Context,
        catalog: std::sync::Arc<GameCatalog>,
        hangar: HangarState,
        texts: Vec<(String, Rect)>,
    }

    impl PawHarness {
        fn new(selected_uid: u64) -> Self {
            let data_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../data");
            let catalog = GameCatalog::load_from_dir(data_dir).expect("load catalog");
            let mut hangar = HangarState::new(&catalog);
            hangar.selected_uid = Some(selected_uid);
            let mut h = Self { ctx: egui::Context::default(), catalog, hangar, texts: Vec::new() };
            h.frame(vec![]);
            h.frame(vec![]);
            h
        }

        fn frame(&mut self, events: Vec<Event>) -> PawAction {
            let input = RawInput { screen_rect: Some(SCREEN), events, ..Default::default() };
            let career = sim_core::CareerState::default();
            let mut action = PawAction::None;
            let out = self.ctx.clone().run(input, |ctx| {
                let anchor = Pos2::new(600.0, 700.0);
                action = draw_part_action_window(ctx, anchor, &mut self.hangar, &self.catalog, &career);
            });
            self.texts.clear();
            for s in &out.shapes {
                if let Shape::Text(t) = &s.shape {
                    let rect = t.galley.rect.translate(t.pos.to_vec2());
                    self.texts.push((t.galley.text().to_string(), rect));
                }
            }
            action
        }

        fn text(&self, needle: &str) -> Option<Rect> {
            self.texts.iter().find(|(t, _)| t == needle).map(|(_, r)| *r)
        }

        fn press(&mut self, pos: Pos2, pressed: bool) -> PawAction {
            let (button, modifiers) = (PointerButton::Primary, Modifiers::default());
            self.frame(vec![
                Event::PointerMoved(pos),
                Event::PointerButton { pos, button, pressed, modifiers },
            ])
        }
    }

    #[test]
    fn paw_tank_sliders_resize_live_with_one_undo_step_per_drag() {
        let mut h = PawHarness::new(7);
        assert!(h.text("PROCEDURAL TANK").is_some());
        assert!(h.text("1.80 m").is_some() && h.text("6.20 m").is_some() && h.text("×1.00").is_some());
        for (t, r) in &h.texts {
            assert!(SCREEN.contains_rect(*r), "'{t}' is drawn off-screen at {r:?}");
        }

        // Drag the diameter slider from its middle to far beyond its right end.
        let label = h.text("Diameter").unwrap();
        let start = Pos2::new(h.text("Length").unwrap().left() + 70.0, label.center().y);
        assert_eq!(h.press(start, true), PawAction::Changed);
        for dx in [10.0, 25.0, 60.0, 200.0] {
            h.frame(vec![Event::PointerMoved(start + Vec2::new(dx, 0.0))]);
        }
        h.press(start + Vec2::new(200.0, 0.0), false);
        h.frame(vec![]);
        let tank = h.hangar.blueprint.parts.iter().find(|p| p.uid == 7).unwrap();
        assert_eq!((tank.radius_scale, tank.height_scale), (2.0, 1.0));
        assert!(h.text("3.60 m").is_some() && h.text("×4.00").is_some(), "live readouts: {:?}", h.texts);

        let card_right = 600.0 + 236.0 - 8.0;
        for (t, r) in &h.texts {
            assert!(r.right() <= card_right, "'{t}' overflows the card: {r:?}");
        }

        // `1:1` reset is its own undo step; a second undo reverts the whole drag at once.
        let reset = h.text("1:1").unwrap().center();
        h.press(reset, true);
        assert_eq!(h.press(reset, false), PawAction::Changed);
        assert!(!h.hangar.blueprint.parts.iter().any(|p| p.is_scaled()));
        h.hangar.undo();
        assert!(h.hangar.blueprint.parts.iter().any(|p| p.is_scaled()));
        h.hangar.undo();
        assert!(!h.hangar.blueprint.parts.iter().any(|p| p.is_scaled()) && !h.hangar.can_undo());
    }

    #[test]
    fn paw_hides_tank_section_for_other_parts() {
        assert!(PawHarness::new(8).text("PROCEDURAL TANK").is_none());
    }
}
