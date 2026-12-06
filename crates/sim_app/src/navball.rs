use egui::{Color32, Pos2, Rect, Stroke, Vec2};
use sim_core::FlightTelemetry;

/// Custom-rendered KSP-style artificial-horizon Navball widget (pitch ladder, sky/ground split,
/// heading/pitch readout, Prograde & Retrograde markers).
#[allow(dead_code)]
pub fn draw_navball(ui: &mut egui::Ui, telem: &FlightTelemetry) {
    draw_navball_with_guidance(ui, telem, None, 90.0);
}

/// Enhanced Navball renderer with an optional cyan target-pitch guidance ring & east-heading
/// chevron for the recommended gravity-turn pitch angle (`target_pitch_deg`, `target_heading_deg`).
pub fn draw_navball_with_guidance(
    ui: &mut egui::Ui,
    telem: &FlightTelemetry,
    target_pitch_deg: Option<f64>,
    target_heading_deg: f64,
) {
    let diameter = 166.0;
    let (rect, _resp) = ui.allocate_exact_size(Vec2::splat(diameter), egui::Sense::hover());
    let painter = ui.painter_at(rect);
    let center = rect.center();
    let radius = diameter * 0.46;

    // Outer metallic bezel
    painter.circle_filled(center, radius + 6.0, Color32::from_rgb(28, 33, 42));
    painter.circle_stroke(center, radius + 6.0, Stroke::new(1.5_f32, Color32::from_rgb(76, 88, 108)));

    // Clip interior of sphere by drawing layered arcs & horizon split
    // Pitch = +90 deg -> full blue sky; Pitch = 0 deg -> 50/50 split; Pitch = -90 deg -> full brown ground
    let pitch_norm = (telem.pitch_deg as f32 / 90.0).clamp(-1.0, 1.0);
    let sky_col = Color32::from_rgb(36, 108, 184);
    let ground_col = Color32::from_rgb(122, 74, 38);

    // Base fill with ground, overlay sky polygon clipped to circle
    painter.circle_filled(center, radius, ground_col);

    // Draw horizontal scan bands inside the circle for accurate horizon + roll tilt!
    let roll = (telem.roll_deg as f32).to_radians();
    let (sr, cr) = (roll.sin(), roll.cos());
    let horizon_offset = pitch_norm * radius;

    let bands = 32;
    for i in 0..bands {
        let t0 = -1.0 + 2.0 * (i as f32 / bands as f32);
        let t1 = -1.0 + 2.0 * ((i + 1) as f32 / bands as f32);
        let y_mid = 0.5 * (t0 + t1) * radius;
        // Above horizon in rotated coordinates: y_local < horizon_offset (screen Y is down)
        if y_mid < horizon_offset {
            let x_span = (radius * radius - y_mid * y_mid).max(0.0).sqrt();
            let a = rotate_local(center, -x_span, y_mid, sr, cr);
            let b = rotate_local(center, x_span, y_mid, sr, cr);
            painter.line_segment([a, b], Stroke::new((2.0 * radius / bands as f32) + 1.5, sky_col));
        }
    }

    // Horizon line
    if horizon_offset.abs() < radius {
        let hx = (radius * radius - horizon_offset * horizon_offset).max(0.0).sqrt();
        let ha = rotate_local(center, -hx, horizon_offset, sr, cr);
        let hb = rotate_local(center, hx, horizon_offset, sr, cr);
        painter.line_segment([ha, hb], Stroke::new(1.8_f32, Color32::from_rgb(230, 238, 248)));
    }

    // Pitch ladder ticks every 30 degrees
    for deg in [-60.0_f32, -30.0, 30.0, 60.0] {
        let dy = ((telem.pitch_deg as f32 - deg) / 90.0) * radius;
        if dy.abs() < radius * 0.85 {
            let tick_w = if deg.abs() < 45.0 { 20.0 } else { 12.0 };
            let p0 = rotate_local(center, -tick_w, dy, sr, cr);
            let p1 = rotate_local(center, tick_w, dy, sr, cr);
            painter.line_segment([p0, p1], Stroke::new(1.0_f32, Color32::from_rgba_unmultiplied(235, 240, 250, 150)));
        }
    }

    // Optional cyan Target Gravity-Turn Pitch ring & crosshair marker
    if let Some(tgt_pitch) = target_pitch_deg {
        let t_dy = ((telem.pitch_deg - tgt_pitch) as f32 / 90.0) * radius;
        if t_dy.abs() < radius * 0.92 {
            // Subtle dashed target-pitch horizon band across the navball
            let chord_half = (radius * radius - t_dy * t_dy).max(0.0).sqrt() * 0.85;
            let band_col = Color32::from_rgba_unmultiplied(72, 224, 255, 110);
            let segs = 10;
            for i in (0..segs).step_by(2) {
                let x0 = -chord_half + (2.0 * chord_half) * (i as f32 / segs as f32);
                let x1 = -chord_half + (2.0 * chord_half) * ((i + 1) as f32 / segs as f32);
                painter.line_segment(
                    [
                        rotate_local(center, x0, t_dy, sr, cr),
                        rotate_local(center, x1, t_dy, sr, cr),
                    ],
                    Stroke::new(1.2_f32, band_col),
                );
            }
        }

        // Exact target-pitch + target-heading marker ring (e.g. East 090° at recommended pitch)
        let t_dh = wrap_deg(target_heading_deg - telem.heading_deg) as f32;
        let t_dx = (t_dh / 90.0) * radius;
        let t_dist = (t_dx * t_dx + t_dy * t_dy).sqrt();
        if t_dist < radius * 0.92 {
            let t_pos = rotate_local(center, t_dx, t_dy, sr, cr);
            let t_col = Color32::from_rgb(72, 224, 255);
            painter.circle_stroke(t_pos, 7.5, Stroke::new(1.7_f32, t_col));
            painter.circle_stroke(t_pos, 3.0, Stroke::new(1.2_f32, t_col));
        }
    }

    // Prograde (lime circle + 3 fins) & Retrograde (amber circle + X) markers
    let d_hdg = wrap_deg(telem.prograde_heading_deg - telem.heading_deg) as f32;
    let d_pitch = (telem.prograde_pitch_deg - telem.pitch_deg) as f32;
    let px = (d_hdg / 90.0) * radius;
    let py = -(d_pitch / 90.0) * radius;
    let p_dist = (px * px + py * py).sqrt();
    if p_dist < radius * 0.92 {
        let pos = rotate_local(center, px, py, sr, cr);
        let col = Color32::from_rgb(142, 245, 76);
        painter.circle_stroke(pos, 6.5, Stroke::new(1.8_f32, col));
        painter.line_segment([pos + Vec2::new(-11.0, 0.0), pos + Vec2::new(-6.5, 0.0)], Stroke::new(1.6_f32, col));
        painter.line_segment([pos + Vec2::new(6.5, 0.0), pos + Vec2::new(11.0, 0.0)], Stroke::new(1.6_f32, col));
        painter.line_segment([pos + Vec2::new(0.0, -11.0), pos + Vec2::new(0.0, -6.5)], Stroke::new(1.6_f32, col));
    }

    // Retrograde
    let r_hdg = wrap_deg((telem.prograde_heading_deg + 180.0) - telem.heading_deg) as f32;
    let r_pitch = (-telem.prograde_pitch_deg - telem.pitch_deg) as f32;
    let rx = (r_hdg / 90.0) * radius;
    let ry = -(r_pitch / 90.0) * radius;
    if (rx * rx + ry * ry).sqrt() < radius * 0.92 {
        let pos = rotate_local(center, rx, ry, sr, cr);
        let col = Color32::from_rgb(245, 190, 56);
        painter.circle_stroke(pos, 6.0, Stroke::new(1.6_f32, col));
        painter.line_segment([pos + Vec2::new(-4.5, -4.5), pos + Vec2::new(4.5, 4.5)], Stroke::new(1.4_f32, col));
        painter.line_segment([pos + Vec2::new(-4.5, 4.5), pos + Vec2::new(4.5, -4.5)], Stroke::new(1.4_f32, col));
    }

    // Blue-violet KSP Maneuver Node burn-direction target marker!
    if let (Some(m_pitch), Some(m_hdg)) = (telem.maneuver_pitch_deg, telem.maneuver_heading_deg) {
        let m_dh = wrap_deg(m_hdg - telem.heading_deg) as f32;
        let m_dp = (m_pitch - telem.pitch_deg) as f32;
        let mx = (m_dh / 90.0) * radius;
        let my = -(m_dp / 90.0) * radius;
        if (mx * mx + my * my).sqrt() < radius * 0.93 {
            let pos = rotate_local(center, mx, my, sr, cr);
            let m_col = Color32::from_rgb(106, 152, 255);
            painter.circle_stroke(pos, 7.2, Stroke::new(2.0_f32, m_col));
            painter.circle_filled(pos, 2.2, m_col);
            for ang_deg in [0.0_f32, 120.0, 240.0] {
                let a = ang_deg.to_radians();
                let d = Vec2::new(a.cos(), a.sin());
                painter.line_segment([pos + d * 7.2, pos + d * 11.5], Stroke::new(1.7_f32, m_col));
            }
        }
    }

    // Fixed center aircraft/rocket level indicator (-v-)
    let reticle_col = Color32::from_rgb(255, 178, 42);
    painter.line_segment([center + Vec2::new(-16.0, 0.0), center + Vec2::new(-5.0, 0.0)], Stroke::new(2.2_f32, reticle_col));
    painter.line_segment([center + Vec2::new(5.0, 0.0), center + Vec2::new(16.0, 0.0)], Stroke::new(2.2_f32, reticle_col));
    painter.line_segment([center + Vec2::new(-5.0, 0.0), center + Vec2::new(0.0, 5.0)], Stroke::new(2.2_f32, reticle_col));
    painter.line_segment([center + Vec2::new(5.0, 0.0), center + Vec2::new(0.0, 5.0)], Stroke::new(2.2_f32, reticle_col));
    painter.circle_filled(center, 2.0, reticle_col);

    // Crisp rim stroke
    painter.circle_stroke(center, radius, Stroke::new(2.0_f32, Color32::from_rgb(132, 146, 170)));

    // Digital heading & pitch pill at bottom
    let pill = Rect::from_center_size(center + Vec2::new(0.0, radius - 10.0), Vec2::new(112.0, 18.0));
    painter.rect_filled(pill, 4.0, Color32::from_rgba_unmultiplied(12, 16, 22, 225));
    painter.text(
        pill.center(),
        egui::Align2::CENTER_CENTER,
        format!("HDG {:03.0}°  P {:+03.0}°", telem.heading_deg, telem.pitch_deg),
        egui::FontId::monospace(10.5),
        Color32::from_rgb(225, 240, 255),
    );
}

#[inline]
fn rotate_local(center: Pos2, x: f32, y: f32, sr: f32, cr: f32) -> Pos2 {
    Pos2::new(center.x + x * cr - y * sr, center.y + x * sr + y * cr)
}

#[inline]
fn wrap_deg(mut d: f64) -> f64 {
    while d > 180.0 {
        d -= 360.0;
    }
    while d < -180.0 {
        d += 360.0;
    }
    d
}
