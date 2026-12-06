use egui::{Color32, Pos2, Rect, Stroke, Vec2};
use sim_core::FlightTelemetry;

/// Custom-rendered KSP-style artificial-horizon Navball widget (pitch ladder, sky/ground split,
/// heading/pitch readout, Prograde & Retrograde markers).
pub fn draw_navball(ui: &mut egui::Ui, telem: &FlightTelemetry) {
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
