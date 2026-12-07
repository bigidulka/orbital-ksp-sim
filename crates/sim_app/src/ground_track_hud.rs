//! KSA-grade 2D orbital ground track, Flight-of-Nova docking alignment reticle and Apollo/Soyuz-style
//! mechanical drum counters. Pure `f64` math first (unit-tested), immediate-mode egui painting below.

use super::{BEZEL_DARK, BEZEL_LIGHT, KSP_AMBER, KSP_CYAN, KSP_GREEN, KSP_RED, PANEL_BG, TEXT_BRIGHT, TEXT_MUTED};
use eframe::egui;
use egui::{Align2, Color32, CornerRadius, FontId, Pos2, Rect, Sense, Shape, Stroke, StrokeKind, Vec2};
use glam::{DQuat, DVec3, Vec3};
use sim_core::terrain::fbm3_f64;
use sim_core::{terrain_sample_at, KeplerianElements, SimWorld, SurfaceFlag, TerrainSample};
use sim_data::BodyDef;
use std::collections::HashMap;
use std::f64::consts::{PI, TAU};
use std::sync::{Arc, Mutex, OnceLock};

pub const MAP_W: usize = 160;
pub const MAP_H: usize = 80;
pub const MAP_UP: usize = 4;
const EMERALD: Color32 = Color32::from_rgb(52, 211, 153);

// ───────────────────────────── 1. Ground-track math ─────────────────────────────
/// Body-fixed unit direction -> `(lat°, lon°)` with east-positive longitude in `[-180, 180]`.
pub fn dir_to_lat_lon(dir: DVec3) -> (f64, f64) {
    let d = dir.normalize_or(DVec3::X);
    (d.y.clamp(-1.0, 1.0).asin().to_degrees(), (-d.z).atan2(d.x).to_degrees())
}

/// `(lat°, lon°)` -> body-fixed unit direction (inverse of [`dir_to_lat_lon`]).
pub fn lat_lon_to_dir(lat_deg: f64, lon_deg: f64) -> DVec3 {
    let (lat, lon) = (lat_deg.to_radians(), lon_deg.to_radians());
    DVec3::new(lat.cos() * lon.cos(), lat.sin(), -lat.cos() * lon.sin())
}

/// Planet-centered inertial position -> ground `(lat°, lon°)` for planet rotation `rot_rad` about `+Y`.
pub fn inertial_to_lat_lon(pos: DVec3, rot_rad: f64) -> (f64, f64) {
    dir_to_lat_lon(DQuat::from_rotation_y(-rot_rad) * pos)
}

/// Ground point (degrees) the vessel flies over `t_s` seconds from "now".
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TrackPoint { pub lat: f64, pub lon: f64, pub t_s: f64 }

/// `revs`: one contiguous (not yet antimeridian-split) polyline per future revolution, starting at "now";
/// `impact`: vacuum ballistic impact with the datum sphere (inbound arcs with `Pe < 0` only).
#[derive(Debug, Clone, Default)]
pub struct GroundTrack { pub revs: Vec<Vec<TrackPoint>>, pub ap: Option<TrackPoint>, pub pe: Option<TrackPoint>, pub impact: Option<TrackPoint> }

/// Signed time since periapsis (s) at unwrapped true anomaly `theta` on an ellipse or a hyperbola.
fn time_since_periapsis(theta: f64, e: f64, a: f64, mu: f64) -> f64 {
    let nu = (theta + PI).rem_euclid(TAU) - PI;
    let half_tan = (0.5 * nu).tan();
    if e < 1.0 {
        let ea = 2.0 * (((1.0 - e) / (1.0 + e)).sqrt() * half_tan).atan();
        (ea - e * ea.sin() + (theta - nu)) / (mu / a.powi(3)).sqrt()
    } else {
        let h = 2.0 * (((e - 1.0) / (e + 1.0)).sqrt() * half_tan).clamp(-0.999_999_9, 0.999_999_9).atanh();
        (e * h.sinh() - h) / (mu / (-a).powi(3)).sqrt()
    }
}

/// Analytically propagate the Kepler orbit over `revs` periods and project it onto the rotating body:
/// `lon(t) = lon_inertial(t) - (rot0 + omega * t)`. Steps in true anomaly, bounding both the orbital
/// sweep and the planet rotation per step so tracks stay smooth for any eccentricity.
pub fn propagate_ground_track(orb: &KeplerianElements, mu: f64, radius_m: f64, omega: f64, rot0: f64, revs: usize) -> GroundTrack {
    let (e, a, p) = (orb.eccentricity, orb.semi_major_axis_m, orb.semi_latus_rectum_m);
    let closed = a > 0.0 && e < 1.0;
    let mut out = GroundTrack::default();
    if !orb.valid || mu <= 0.0 || p <= 0.0 || !a.is_finite() || !(closed || (a < 0.0 && e > 1.0)) { return out; }
    // Hyperbolic inbound legs use a negative true anomaly so `theta` always increases with time.
    let nu0 = if closed || orb.true_anomaly_rad <= PI { orb.true_anomaly_rad } else { orb.true_anomaly_rad - TAU };
    let t0 = time_since_periapsis(nu0, e, a, mu);
    let ground_at = |theta: f64| -> (TrackPoint, f64) {
        let r = p / (1.0 + e * theta.cos());
        let t_s = time_since_periapsis(theta, e, a, mu) - t0;
        let (lat, lon) = inertial_to_lat_lon((orb.p_hat * theta.cos() + orb.q_hat * theta.sin()) * r, rot0 + omega * t_s);
        (TrackPoint { lat, lon, t_s }, r)
    };
    // Inbound arc dipping below the datum sphere -> stop at the surface crossing (ballistic impact).
    let hit_nu = ((p / radius_m - 1.0) / e.max(1e-12)).clamp(-1.0, 1.0).acos();
    let impacts = orb.periapsis_radius_m < radius_m && ground_at(nu0).1 > radius_m && (closed || nu0 < 0.0);
    let (arcs, first_end) = match (impacts, closed) {
        (true, _) => (1, if closed { TAU - hit_nu } else { -hit_nu }),
        (false, true) => (revs.max(1), nu0 + TAU),
        (false, false) => (1, 0.97 * (-1.0 / e).acos()),
    };
    let h = (mu * p).sqrt();
    for k in 0..arcs {
        let (start, end) = (nu0 + TAU * k as f64, first_end + TAU * k as f64);
        let min_step = ((end - start) / 2400.0).max(1e-9);
        let (mut theta, mut pts) = (start, Vec::with_capacity(256));
        loop {
            let (pt, r) = ground_at(theta);
            pts.push(pt);
            if theta >= end || (!closed && theta > 0.0 && r > radius_m * 60.0) { break; }
            // <= 2° of orbital sweep and <= 2.5° of planet rotation under the craft per step
            let rot_step = 0.0436 * h / (omega.abs() * r * r).max(1e-30);
            theta = (theta + rot_step.clamp(min_step, min_step.max(0.0349))).min(end);
        }
        out.revs.push(pts);
    }
    // Upcoming nodes: Ap on closed orbits (also on a still-climbing suborbital arc), Pe unless it lies underground
    if impacts { out.impact = out.revs.last().and_then(|r| r.last().copied()); }
    if closed && (!impacts || nu0 < PI) { out.ap = Some(ground_at(if nu0 <= PI { PI } else { 3.0 * PI }).0); }
    if !impacts && (closed || nu0 < 0.0) { out.pe = Some(ground_at(if closed { TAU } else { 0.0 }).0); }
    out
}

/// Split a ground-track polyline at the ±180° antimeridian, inserting the exact edge crossing on both
/// sides, so no segment ever streaks horizontally across the map. Returns `[lon, lat]` polylines.
pub fn split_antimeridian(pts: &[TrackPoint]) -> Vec<Vec<[f64; 2]>> {
    let mut out = Vec::new();
    let mut cur: Vec<[f64; 2]> = Vec::with_capacity(pts.len() + 2);
    for (i, pt) in pts.iter().enumerate() {
        if i > 0 {
            let prev = pts[i - 1];
            let d = pt.lon - prev.lon;
            if d.abs() > 180.0 {
                // d < 0: flying east across +180° (wraps to -180°); d > 0: flying west across -180°
                let edge = if d < 0.0 { 180.0 } else { -180.0 };
                let span = pt.lon - 2.0 * edge - prev.lon;
                let f = if span.abs() > 1e-9 { ((edge - prev.lon) / span).clamp(0.0, 1.0) } else { 0.5 };
                let lat_x = prev.lat + (pt.lat - prev.lat) * f;
                cur.push([edge, lat_x]);
                out.push(std::mem::take(&mut cur));
                cur.push([-edge, lat_x]);
            }
        }
        cur.push([pt.lon, pt.lat]);
    }
    if cur.len() >= 2 { out.push(cur); }
    out
}

// ───────────────────────────── 2. Cached terrain map ─────────────────────────────
type MapCache = Mutex<HashMap<(String, u64), Arc<Vec<u8>>>>;
static MAP_CACHE: OnceLock<MapCache> = OnceLock::new();

/// RGB terrain map of `body`, sampled exactly once per `(body_id, catalog revision)` — never per frame.
pub fn body_surface_map(body: &BodyDef, pad_up: DVec3, revision: u64) -> Arc<Vec<u8>> {
    let mut cache = MAP_CACHE.get_or_init(Default::default).lock().unwrap_or_else(|e| e.into_inner());
    cache.retain(|k, _| k.1 == revision);
    cache.entry((body.id.clone(), revision)).or_insert_with(|| Arc::new(build_body_map(body, pad_up))).clone()
}

/// Sample the PQS terrain on a `MAP_W × MAP_H` grid, then upsample ×`MAP_UP` by interpolating the terrain
/// *fields* (signed elevation, relief, land / sea colour) so coastlines stay crisp instead of blocky.
/// Returns RGB rows running north -> south, columns west -> east from -180°.
pub fn build_body_map(body: &BodyDef, pad_up: DVec3) -> Vec<u8> {
    let cell = |i: usize| lat_lon_to_dir(90.0 - ((i / MAP_W) as f64 + 0.5) * 180.0 / MAP_H as f64, -180.0 + ((i % MAP_W) as f64 + 0.5) * 360.0 / MAP_W as f64);
    let samples: Vec<TerrainSample> = (0..MAP_W * MAP_H).map(|i| terrain_sample_at(body, cell(i), pad_up)).collect();
    let (sea, span) = body.terrain.as_ref().map(|t| (t.sea_level_m, (t.max_elevation_m - t.sea_level_m).max(400.0))).unwrap_or((0.0, f64::MAX));
    let elev = |x: usize, y: usize| if samples[y * MAP_W + x].ocean_depth_m > 0.0 { -samples[y * MAP_W + x].ocean_depth_m } else { samples[y * MAP_W + x].height_m - sea };
    let land_h = |x: usize, y: usize| elev(x, y).max(0.0);
    // Per-cell fields: [signed elevation, north-west lit relief, land rgb, sea rgb]
    let fields: Vec<[f32; 8]> = samples.iter().enumerate().map(|(i, s)| {
        let (x, y) = (i % MAP_W, i / MAP_W);
        let grad = (land_h((x + 1) % MAP_W, y) - land_h((x + MAP_W - 1) % MAP_W, y)) + (land_h(x, (y + 1).min(MAP_H - 1)) - land_h(x, y.saturating_sub(1)));
        let land = shade_cell(body, &TerrainSample { ocean_depth_m: 0.0, ..*s }, cell(i));
        let water = shade_cell(body, &TerrainSample { ocean_depth_m: s.ocean_depth_m.max(1.0), ..*s }, cell(i));
        [elev(x, y) as f32, (grad / (span * 0.3)).clamp(-0.3, 0.3) as f32, land.x, land.y, land.z, water.x, water.y, water.z]
    }).collect();
    let mut rgb = Vec::with_capacity(MAP_W * MAP_H * MAP_UP * MAP_UP * 3);
    for py in 0..MAP_H * MAP_UP {
        let fy = ((py as f32 + 0.5) / MAP_UP as f32 - 0.5).clamp(0.0, (MAP_H - 1) as f32);
        for px in 0..MAP_W * MAP_UP {
            let fx = ((px as f32 + 0.5) / MAP_UP as f32 - 0.5).rem_euclid(MAP_W as f32);
            let at = |dx: usize, dy: usize| &fields[(fy as usize + dy).min(MAP_H - 1) * MAP_W + (fx as usize + dx) % MAP_W];
            let (nw, ne, sw, se, tx, ty) = (at(0, 0), at(1, 0), at(0, 1), at(1, 1), fx.fract(), fy.fract());
            let f: [f32; 8] = std::array::from_fn(|k| {
                let (top, bottom) = (nw[k] + (ne[k] - nw[k]) * tx, sw[k] + (se[k] - sw[k]) * tx);
                top + (bottom - top) * ty
            });
            let c = if f[0] < 0.0 { Vec3::new(f[5], f[6], f[7]) } else { Vec3::new(f[2], f[3], f[4]) * (1.0 + f[1]) };
            rgb.extend(c.clamp(Vec3::ZERO, Vec3::ONE).to_array().map(|ch| (ch * 255.0) as u8));
        }
    }
    rgb
}

/// Biome colour of one map cell (mirrors the 3D PQS palette: oceans, lowland/highland, canyons, craters, ice caps).
fn shade_cell(body: &BodyDef, s: &TerrainSample, dir: DVec3) -> Vec3 {
    let v = Vec3::from_array;
    let Some(prof) = body.terrain.as_ref() else {
        // Gas-giant cloud belts / stellar granulation (no solid PQS surface)
        let (k, dim) = if body.parent_id.is_none() {
            let cells = 0.5 + 0.5 * fbm3_f64(dir * 18.0, 3, 2.0, 0.5, 5);
            (cells, 0.74 + 0.26 * (1.0 - cells))
        } else {
            (0.5 + 0.5 * (dir.y * 11.0 + 2.4 * fbm3_f64(dir * 3.0, 4, 2.1, 0.5, 77)).sin(), 1.0)
        };
        return v(body.surface_color).lerp(v(body.land_color), k as f32) * dim as f32;
    };
    let b = &prof.biomes;
    if s.ocean_depth_m > 0.0 {
        let (sea, depth) = (v(body.surface_color), (s.ocean_depth_m / 900.0).clamp(0.02, 1.0) as f32);
        let water = (sea * 1.28 + Vec3::new(0.02, 0.09, 0.08)).lerp(sea * 0.62, depth.sqrt());
        return water.lerp(v(b.polar_color), (s.polar_ice * 0.85).min(0.9));
    }
    let span = (prof.max_elevation_m - prof.sea_level_m).max(400.0);
    let h_rel = ((s.height_m - prof.sea_level_m) / (span * 0.65)).clamp(0.0, 1.0) as f32;
    let mut rgb = v(b.lowland_color).lerp(v(b.highland_color), h_rel);
    rgb = rgb.lerp(v(b.rock_color) * 0.85, (s.canyon_factor * 0.68).min(0.72));
    rgb = rgb.lerp(v(b.rock_color), (s.mountain_factor * 0.45).min(0.5));
    rgb = rgb.lerp((v(b.highland_color) * 1.18 + 0.05).min(Vec3::splat(0.95)), (s.crater_rim * 0.5).min(0.5));
    rgb.lerp(v(b.polar_color), (s.polar_ice * 0.92).min(0.94))
}

fn surface_texture(ctx: &egui::Context, world: &SimWorld) -> egui::TextureHandle {
    let (body, rev) = (world.body(), world.catalog.revision);
    let key = egui::Id::new(("gt_surface_tex", &body.id, rev));
    if let Some(tex) = ctx.data(|d| d.get_temp::<egui::TextureHandle>(key)) { return tex; }
    let map = body_surface_map(body, world.launchpad_up_body_fixed, rev);
    let tex = ctx.load_texture(format!("gt_{}", body.id), egui::ColorImage::from_rgb([MAP_W * MAP_UP, MAP_H * MAP_UP], &map), egui::TextureOptions::LINEAR);
    ctx.data_mut(|d| d.insert_temp(key, tex.clone()));
    tex
}

/// Translucent night-side mesh with a soft twilight band (`sun_bf` = body-fixed unit vector to the star).
fn night_overlay(rect: Rect, sun_bf: DVec3) -> egui::Mesh {
    let (nx, ny) = (72_u32, 36_u32);
    let mut mesh = egui::Mesh::default();
    for j in 0..=ny {
        for i in 0..=nx {
            let (fx, fy) = (i as f32 / nx as f32, j as f32 / ny as f32);
            let cos_sun = lat_lon_to_dir(90.0 - 180.0 * fy as f64, -180.0 + 360.0 * fx as f64).dot(sun_bf);
            let night = ((0.10 - cos_sun) / 0.26).clamp(0.0, 1.0) as f32;
            let alpha = (night * night * (3.0 - 2.0 * night) * 172.0) as u8;
            mesh.colored_vertex(rect.min + Vec2::new(fx * rect.width(), fy * rect.height()), Color32::from_rgba_unmultiplied(3, 6, 14, alpha));
        }
    }
    for j in 0..ny {
        for i in 0..nx {
            let k = j * (nx + 1) + i;
            mesh.add_triangle(k, k + 1, k + nx + 1);
            mesh.add_triangle(k + 1, k + nx + 2, k + nx + 1);
        }
    }
    mesh
}

pub fn fmt_lat(lat: f64) -> String { format!("{:05.2}°{}", lat.abs(), if lat >= 0.0 { 'N' } else { 'S' }) }
pub fn fmt_lon(lon: f64) -> String { format!("{:06.2}°{}", lon.abs(), if lon >= 0.0 { 'E' } else { 'W' }) }

// ───────────────────────────── 3. Ground-track map widget ─────────────────────────────
/// Equirectangular ground-track map of the current body: cached terrain, live day/night terminator,
/// three future revolutions, Ap/Pe, impact, launchpad, flags, target and vessel heading + telemetry footer.
pub fn draw_ground_track_map(ui: &mut egui::Ui, world: &SimWorld, flags: &[SurfaceFlag], map_w: f32) {
    let (body, rot0) = (world.body(), world.planet_rotation_rad());
    let omega = body.angular_velocity_rad_s();
    let (rect, resp) = ui.allocate_exact_size(Vec2::new(map_w, map_w * 0.5), Sense::hover());
    let p = ui.painter_at(rect);
    let at = |lat: f64, lon: f64| Pos2::new(rect.left() + ((lon + 180.0) / 360.0) as f32 * rect.width(), rect.top() + ((90.0 - lat) / 180.0) as f32 * rect.height());
    let font = FontId::monospace(8.5);
    let tag = |pos: Pos2, text: &str, col: Color32| {
        let galley = p.layout_no_wrap(text.to_owned(), font.clone(), col);
        let dx = if pos.x > rect.right() - 78.0 { -7.0 - galley.size().x } else { 7.0 };
        let plate = Rect::from_min_size(pos + Vec2::new(dx, -4.0 - galley.size().y), galley.size());
        p.rect_filled(plate.expand2(Vec2::new(2.0, 0.5)), CornerRadius::same(2), Color32::from_black_alpha(150));
        p.galley(plate.min, galley, col);
    };

    // Cached terrain texture + live solar terminator + sub-solar point
    p.image(surface_texture(ui.ctx(), world).id(), rect, Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)), Color32::WHITE);
    if body.parent_id.is_some() {
        let sun_bf = DQuat::from_rotation_y(-rot0) * world.sun_direction_world().normalize_or(DVec3::X);
        p.add(Shape::mesh(night_overlay(rect, sun_bf)));
        let (slat, slon) = dir_to_lat_lon(sun_bf);
        p.circle_filled(at(slat, slon), 2.6, KSP_AMBER);
        p.circle_stroke(at(slat, slon), 5.5, Stroke::new(1.0_f32, KSP_AMBER.gamma_multiply(0.6)));
    }

    // 30° graticule with latitude labels
    let grid = |a: u8| Stroke::new(1.0_f32, Color32::from_white_alpha(a));
    for k in 1..12 {
        let x = rect.left() + rect.width() * k as f32 / 12.0;
        p.line_segment([Pos2::new(x, rect.top()), Pos2::new(x, rect.bottom())], grid(if k == 6 { 30 } else { 14 }));
    }
    for k in 1..6 {
        let y = rect.top() + rect.height() * k as f32 / 6.0;
        p.line_segment([Pos2::new(rect.left(), y), Pos2::new(rect.right(), y)], grid(if k == 3 { 38 } else { 14 }));
        p.text(Pos2::new(rect.left() + 3.0, y - 1.0), Align2::LEFT_BOTTOM, format!("{:+}°", 90 - 30 * k), FontId::monospace(7.5), Color32::from_white_alpha(96));
    }

    let (lat, lon) = inertial_to_lat_lon(world.vessel.pos, rot0);
    let vessel_sp = at(lat, lon);
    // Three future revolutions: bright cyan -> translucent blue -> faint slate (drawn back-to-front)
    let flying = !world.vessel.landed && !world.vessel.splashed && !world.vessel.destroyed;
    let track = if flying { propagate_ground_track(&world.orbit, body.mu_m3_s2, body.radius_m, omega, rot0, 3) } else { GroundTrack::default() };
    let rev_style = [(1.9_f32, Color32::from_rgb(84, 226, 255)), (1.4, Color32::from_rgba_unmultiplied(98, 150, 240, 176)), (1.1, Color32::from_rgba_unmultiplied(138, 150, 172, 118))];
    for (k, rev) in track.revs.iter().enumerate().rev() {
        let (width, col) = rev_style[k.min(2)];
        for seg in split_antimeridian(rev) {
            p.add(Shape::line(seg.iter().map(|ll| at(ll[1], ll[0])).collect(), Stroke::new(width, col)));
        }
    }

    // Launch complex + planted surface flags
    if let Some(site) = &body.launch_site {
        let sp = at(site.latitude_deg, site.longitude_deg);
        p.rect_stroke(Rect::from_center_size(sp, Vec2::splat(6.0)), CornerRadius::ZERO, Stroke::new(1.3_f32, TEXT_BRIGHT), StrokeKind::Middle);
        tag(sp, if site.name.contains("39A") { "LC-39A" } else { "PAD" }, TEXT_BRIGHT);
    }
    for f in flags.iter().filter(|f| f.body_id == body.id) {
        let (lat, lon) = dir_to_lat_lon(DVec3::from_array(f.body_fixed_dir));
        let (base, top) = (at(lat, lon), at(lat, lon) - Vec2::new(0.0, 9.0));
        p.line_segment([base, top], Stroke::new(1.2_f32, TEXT_BRIGHT));
        p.add(Shape::convex_polygon(vec![top, top + Vec2::new(6.0, 2.5), top + Vec2::new(0.0, 5.0)], KSP_GREEN, Stroke::NONE));
        tag(top, &f.title, KSP_GREEN);
    }

    // Orbital nodes, ballistic impact and rendezvous target
    for (node, name, alt_m, col) in [(track.ap, "Ap", world.orbit.apoapsis_alt_m, KSP_CYAN), (track.pe, "Pe", world.orbit.periapsis_alt_m, KSP_AMBER)] {
        if let Some(n) = node {
            p.circle_stroke(at(n.lat, n.lon), 3.6, Stroke::new(1.5_f32, col));
            tag(at(n.lat, n.lon), &format!("{name} {:.0} km", alt_m / 1000.0), col);
        }
    }
    if let Some(n) = track.impact {
        let sp = at(n.lat, n.lon);
        for s in [-1.0_f32, 1.0] {
            p.line_segment([sp + Vec2::new(-4.5, -4.5 * s), sp + Vec2::new(4.5, 4.5 * s)], Stroke::new(2.2_f32, KSP_RED));
        }
        tag(sp, &format!("IMPACT T-{:.0}s", n.t_s), KSP_RED);
    }
    if let Some(t) = world.universe.target_vessel().filter(|t| t.body_id == world.body_id && !t.vessel.destroyed) {
        let (lat, lon) = inertial_to_lat_lon(t.vessel.pos, rot0);
        let sp = at(lat, lon);
        let diamond = vec![sp - Vec2::Y * 5.0, sp + Vec2::X * 5.0, sp + Vec2::Y * 5.0, sp - Vec2::X * 5.0];
        p.add(Shape::convex_polygon(diamond, Color32::from_black_alpha(90), Stroke::new(1.5_f32, KSP_AMBER)));
        if sp.distance(vessel_sp) > 18.0 { tag(sp, &t.vessel.name, KSP_AMBER); } // docking range: the diamond alone marks it
    }

    // Active spacecraft + ground-velocity heading arrow
    let up = world.vessel.pos.normalize_or(DVec3::X);
    let v_srf = world.vessel.vel - DVec3::new(0.0, omega, 0.0).cross(world.vessel.pos);
    let east = DVec3::Y.cross(up).normalize_or(DVec3::NEG_Z);
    let (v_east, v_north) = (v_srf.dot(east), v_srf.dot(up.cross(east)));
    let (ground_speed, sp) = (v_east.hypot(v_north), vessel_sp);
    if flying && ground_speed > 0.5 {
        let dir = Vec2::new((v_east / lat.to_radians().cos().max(0.05)) as f32, -v_north as f32).normalized();
        p.line_segment([sp, sp + dir * 16.0], Stroke::new(1.4_f32, Color32::WHITE));
        p.add(Shape::convex_polygon(vec![sp + dir * 22.0, sp + dir * 15.0 + dir.rot90() * 3.4, sp + dir * 15.0 - dir.rot90() * 3.4], Color32::WHITE, Stroke::NONE));
    }
    p.circle_filled(sp, 4.4, Color32::WHITE);
    p.circle_stroke(sp, 4.4, Stroke::new(1.3_f32, Color32::from_rgb(18, 24, 32)));

    if let Some(hp) = resp.hover_pos() {
        let (hlat, hlon) = (90.0 - 180.0 * ((hp.y - rect.top()) / rect.height()) as f64, -180.0 + 360.0 * ((hp.x - rect.left()) / rect.width()) as f64);
        p.text(rect.right_top() + Vec2::new(-4.0, 3.0), Align2::RIGHT_TOP, format!("{} {}", fmt_lat(hlat), fmt_lon(hlon)), font.clone(), TEXT_BRIGHT);
    }
    p.rect_stroke(rect, CornerRadius::ZERO, Stroke::new(1.0_f32, BEZEL_LIGHT), StrokeKind::Inside);

    // Compact telemetry footer
    let period = world.orbit.period_s;
    let period_str = match period as u64 {
        _ if !flying || !period.is_finite() => "--".to_string(),
        s if s < 3600 => format!("{}m{:02}s", s / 60, s % 60),
        s => format!("{}h{:02}m", s / 3600, (s % 3600) / 60),
    };
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 5.0;
        let inc = format!("{:.1}°", world.orbit.inclination_rad.to_degrees());
        for (k, val) in [("LAT", fmt_lat(lat)), ("LON", fmt_lon(lon)), ("GS", format!("{ground_speed:.0} m/s")), ("T", period_str), ("INC", inc)] {
            ui.label(egui::RichText::new(k).monospace().size(8.5).color(TEXT_MUTED));
            ui.label(egui::RichText::new(val).monospace().strong().size(10.0).color(TEXT_BRIGHT));
        }
    });
}

/// Floating, draggable KSA-style Ground Track window (opened via the `TRK` rail button or `F3`).
pub fn draw_ground_track_window(ctx: &egui::Context, world: &SimWorld, flags: &[SurfaceFlag], open: &mut bool) {
    let large_id = egui::Id::new("gt_window_large");
    let mut large = ctx.data(|d| d.get_temp::<bool>(large_id)).unwrap_or(false);
    let screen = ctx.screen_rect();
    let frame = egui::Frame::new().fill(PANEL_BG).stroke(Stroke::new(1.2_f32, KSP_CYAN)).corner_radius(CornerRadius::same(6)).inner_margin(egui::Margin::same(7));
    egui::Window::new("ground_track_window").title_bar(false).resizable(false).frame(frame)
        .default_pos(Pos2::new(104.0, (screen.bottom() - 336.0).max(90.0)))
        .show(ctx, |ui| {
            let map_w = (if large { 680.0_f32 } else { 380.0 }).min(screen.width() - 40.0);
            ui.set_width(map_w);
            ui.horizontal(|ui| {
                ui.label(egui::RichText::new("GND-TRK").monospace().size(8.5).color(TEXT_MUTED));
                let title = format!("{} | Ground Track · {}", world.vessel.name, world.body().name.to_uppercase());
                ui.label(egui::RichText::new(title).strong().size(11.5).color(KSP_CYAN));
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if ui.small_button("×").on_hover_text("Close [F3]").clicked() { *open = false; }
                    if ui.small_button(if large { "1×" } else { "2×" }).on_hover_text("Map size").clicked() { large = !large; }
                });
            });
            draw_ground_track_map(ui, world, flags, map_w);
        });
    ctx.data_mut(|d| d.insert_temp(large_id, large));
}

// ───────────────────────────── 4. Docking alignment ─────────────────────────────
/// Chaser-vs-target docking solution. The target port axis is the target's `+Y` (nose); the chaser must
/// fly nose-to-nose (`nose = -axis`). Angles are the chaser body-frame corrections still required.
/// `pos_x_m` / `pos_y_m` = lateral chaser offset from the port axis in the target dock frame (target `X` / `Z`);
/// `closing_m_s` is positive while the range shrinks.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct DockingAlignment {
    pub pitch_deg: f64, pub yaw_deg: f64, pub roll_deg: f64,
    pub pos_x_m: f64, pub pos_y_m: f64, pub range_m: f64,
    pub closing_m_s: f64, pub rel_speed_m_s: f64,
}

pub fn compute_docking_alignment(a_pos: DVec3, a_vel: DVec3, a_rot: DQuat, t_pos: DVec3, t_vel: DVec3, t_rot: DQuat) -> DockingAlignment {
    let inv = a_rot.inverse();
    let want = inv * (t_rot * DVec3::NEG_Y); // required nose direction, chaser body frame
    let up = inv * (t_rot * DVec3::Z); // target "up" seen from the chaser body frame
    let (d, rel_v) = (a_pos - t_pos, a_vel - t_vel);
    let range_m = d.length();
    DockingAlignment {
        pitch_deg: want.z.atan2(want.y).to_degrees(),
        yaw_deg: want.x.atan2(want.y).to_degrees(),
        roll_deg: up.x.atan2(up.z).to_degrees(),
        pos_x_m: d.dot(t_rot * DVec3::X),
        pos_y_m: d.dot(t_rot * DVec3::Z),
        range_m,
        closing_m_s: if range_m > 1e-6 { -rel_v.dot(d / range_m) } else { 0.0 },
        rel_speed_m_s: rel_v.length(),
    }
}

/// Approach-speed safety zone: `0` safe (`< 1.5 m/s`, relaxed to 2 % of range per second far out), `1` caution, `2` warning.
pub fn approach_zone(range_m: f64, speed_m_s: f64) -> usize {
    let safe = (range_m * 0.02).max(1.5);
    if speed_m_s < safe { 0 } else if speed_m_s < safe * 2.5 { 1 } else { 2 }
}

/// Live docking solution against the selected rendezvous target (same SOI only).
pub fn docking_alignment_for(world: &SimWorld) -> Option<DockingAlignment> {
    let t = world.universe.target_vessel().filter(|t| t.body_id == world.body_id && !t.vessel.destroyed)?;
    Some(compute_docking_alignment(world.vessel.pos, world.vessel.vel, world.vessel.rot, t.vessel.pos, t.vessel.vel, t.vessel.rot))
}

fn fmt_m(v: f64) -> String { if v.abs() < 1000.0 { format!("{v:+.1} m") } else { format!("{:+.1} km", v / 1000.0) } }

/// Flight-of-Nova style precision docking reticle: angular crosshair (emerald inside 3°), lateral
/// translation pip, roll index and RANGE / CLOSING / REL VEL bars with colour-coded safety zones.
pub fn draw_docking_alignment_hud(ui: &mut egui::Ui, al: &DockingAlignment, width: f32) {
    let (rect, _) = ui.allocate_exact_size(Vec2::new(width, 172.0), Sense::hover());
    if !ui.is_rect_visible(rect) { return; }
    let p = ui.painter_at(rect);
    let (c, r) = (Pos2::new(rect.center().x, rect.top() + 60.0), 44.0_f32);
    let (lx, rx) = (rect.left() + 3.0, rect.right() - 3.0);
    let zone_col = |z: usize| [EMERALD, KSP_AMBER, KSP_RED][z];
    let ang_col = |deg: f64| zone_col(if deg.abs() < 3.0 { 0 } else if deg.abs() < 10.0 { 1 } else { 2 });
    let ring = Color32::from_rgb(92, 190, 220);
    let txt = |x: f32, y: f32, anchor: Align2, s: String, size: f32, col: Color32| {
        p.text(Pos2::new(x, rect.top() + y), anchor, s, FontId::monospace(size), col);
    };

    // Reticle: rings, 30° ticks, fixed port-axis cross
    p.circle_filled(c, r, Color32::from_rgba_unmultiplied(8, 14, 22, 168));
    p.circle_stroke(c, r, Stroke::new(1.5_f32, ring));
    p.circle_stroke(c, r * 0.5, Stroke::new(1.0_f32, ring.gamma_multiply(0.35)));
    for k in 0..12 {
        let d = Vec2::angled(k as f32 * std::f32::consts::TAU / 12.0);
        p.line_segment([c + d * (r - 4.0), c + d * r], Stroke::new(1.0_f32, ring));
    }
    for axis in [Vec2::X, Vec2::Y] {
        p.line_segment([c - axis * 5.0, c + axis * 5.0], Stroke::new(1.0_f32, Color32::from_white_alpha(130)));
    }
    // Angular alignment crosshair (±15° full scale), chords clipped to the ring
    let total_ang = al.pitch_deg.hypot(al.yaw_deg);
    let mut off = Vec2::new((al.yaw_deg / 15.0) as f32, -(al.pitch_deg / 15.0) as f32) * r;
    if off.length() > r * 0.9 { off = off.normalized() * r * 0.9; }
    let (chord_y, chord_x) = ((r * r - off.x * off.x).sqrt(), (r * r - off.y * off.y).sqrt());
    let cross = Stroke::new(1.5_f32, ang_col(total_ang));
    p.line_segment([Pos2::new(c.x + off.x, c.y - chord_y), Pos2::new(c.x + off.x, c.y + chord_y)], cross);
    p.line_segment([Pos2::new(c.x - chord_x, c.y + off.y), Pos2::new(c.x + chord_x, c.y + off.y)], cross);
    p.circle_stroke(c + off, 4.0, cross);
    // Roll index riding the outer ring (top tick = wings level with the target)
    let roll_dir = Vec2::angled((al.roll_deg as f32 - 90.0).to_radians());
    p.line_segment([c - Vec2::Y * (r + 2.0), c - Vec2::Y * (r + 8.0)], Stroke::new(1.5_f32, TEXT_BRIGHT));
    let roll_tri = vec![c + roll_dir * (r + 1.0), c + roll_dir * (r + 8.0) + roll_dir.rot90() * 3.5, c + roll_dir * (r + 8.0) - roll_dir.rot90() * 3.5];
    p.add(Shape::convex_polygon(roll_tri, ang_col(al.roll_deg), Stroke::NONE));
    // Lateral translation pip on an auto-ranging scale
    let lateral = al.pos_x_m.abs().max(al.pos_y_m.abs());
    let scale = [2.0, 5.0, 10.0, 25.0, 50.0, 100.0, 250.0, 500.0, 1000.0].into_iter().find(|s| lateral * 1.1 <= *s).unwrap_or(lateral * 1.1);
    let mut pip = Vec2::new((al.pos_x_m / scale) as f32, -(al.pos_y_m / scale) as f32) * (r - 5.0);
    if pip.length() > r - 5.0 { pip = pip.normalized() * (r - 5.0); }
    let pip_col = if al.pos_x_m.hypot(al.pos_y_m) < 0.5 { EMERALD } else { Color32::from_rgb(120, 204, 255) };
    p.circle_filled(c + pip, 3.6, pip_col);
    p.circle_stroke(c + pip, 3.6, Stroke::new(1.0_f32, Color32::from_black_alpha(160)));

    // Corner readouts
    let ready = al.range_m < 25.0 && al.rel_speed_m_s < 1.5;
    txt(lx, 1.0, Align2::LEFT_TOP, if ready { "DOCK READY" } else { "DOCK PORT" }.into(), 9.5, if ready { EMERALD } else { TEXT_BRIGHT });
    txt(rx, 1.0, Align2::RIGHT_TOP, format!("ROLL {:+.1}°", al.roll_deg), 9.0, ang_col(al.roll_deg));
    for (i, (name, val, col)) in [("POS X", fmt_m(al.pos_x_m), pip_col), ("POS Y", fmt_m(al.pos_y_m), pip_col)].into_iter().enumerate() {
        txt(lx, 36.0 + 30.0 * i as f32, Align2::LEFT_TOP, name.into(), 8.0, TEXT_MUTED);
        txt(lx, 46.0 + 30.0 * i as f32, Align2::LEFT_TOP, val, 10.0, col);
    }
    for (i, (name, deg)) in [("PITCH", al.pitch_deg), ("YAW", al.yaw_deg)].into_iter().enumerate() {
        txt(rx, 36.0 + 30.0 * i as f32, Align2::RIGHT_TOP, name.into(), 8.0, TEXT_MUTED);
        txt(rx, 46.0 + 30.0 * i as f32, Align2::RIGHT_TOP, format!("{deg:+.1}°"), 10.0, ang_col(deg));
    }
    txt(c.x, 113.0, Align2::CENTER_TOP, format!("±{scale:.0} m"), 7.5, TEXT_MUTED);

    // Range / closing-rate / relative-velocity bars
    let rows = [
        ("RANGE", al.range_m.max(1.0).log10() / 1500.0_f64.log10(), fmt_m(al.range_m).replace('+', ""), if al.range_m < 25.0 { EMERALD } else { ring }),
        ("CLOSING", (al.closing_m_s.abs() / 10.0).sqrt(), format!("{:+.2} m/s", al.closing_m_s), zone_col(approach_zone(al.range_m, al.closing_m_s))),
        ("REL VEL", (al.rel_speed_m_s / 10.0).sqrt(), format!("{:.2} m/s", al.rel_speed_m_s), zone_col(approach_zone(al.range_m, al.rel_speed_m_s))),
    ];
    for (i, (name, frac, val, col)) in rows.into_iter().enumerate() {
        let y = 124.0 + 12.5 * i as f32;
        txt(lx, y, Align2::LEFT_TOP, name.into(), 8.0, TEXT_MUTED);
        let bar = Rect::from_min_max(Pos2::new(lx + 44.0, rect.top() + y + 1.5), Pos2::new(rx - 64.0, rect.top() + y + 8.0));
        p.rect_filled(bar, CornerRadius::same(2), Color32::from_rgb(10, 14, 20));
        p.rect_filled(Rect::from_min_size(bar.min, Vec2::new(bar.width() * frac.clamp(0.0, 1.0) as f32, bar.height())), CornerRadius::same(2), col);
        p.rect_stroke(bar, CornerRadius::same(2), Stroke::new(1.0_f32, BEZEL_DARK), StrokeKind::Inside);
        if i > 0 {
            let x_safe = bar.left() + bar.width() * 0.15_f32.sqrt(); // 1.5 m/s safe-speed notch
            p.line_segment([Pos2::new(x_safe, bar.top() - 1.0), Pos2::new(x_safe, bar.bottom() + 1.0)], Stroke::new(1.0_f32, TEXT_BRIGHT));
        }
        txt(rx, y - 1.0, Align2::RIGHT_TOP, val, 9.5, col);
    }
    txt(c.x, 162.0, Align2::CENTER_TOP, "IJKL / HN · RCS TRANSLATE".into(), 8.0, TEXT_MUTED);
}

// ───────────────────────────── 5. Mechanical drum counter ─────────────────────────────
/// Apollo/Soyuz/KSA-style mechanical flip-drum counter: recessed dark metallic drum cells, subtle split
/// line, crisp white monospace digits that physically roll between values, and a bright unit badge.
pub fn draw_drum_readout(ui: &mut egui::Ui, label: &str, value_str: &str, unit: &str, accent_color: Color32) -> egui::Response {
    const CELL: Vec2 = Vec2::new(11.0, 18.0);
    let dots = value_str.chars().filter(|c| *c == '.').count();
    let unit_w = if unit.is_empty() { 0.0 } else { unit.len() as f32 * 6.0 + 7.0 };
    let width = (value_str.chars().count() - dots) as f32 * (CELL.x + 1.0) + dots as f32 * 4.0 + unit_w;
    let (rect, resp) = ui.allocate_exact_size(Vec2::new(width, CELL.y + 10.0), Sense::hover());
    if !ui.is_rect_visible(rect) { return resp; }
    let p = ui.painter_at(rect);
    p.text(rect.left_top() + Vec2::new(1.0, -1.0), Align2::LEFT_TOP, label, FontId::monospace(8.0), accent_color);
    let (dt, roll_id) = (ui.input(|i| i.stable_dt).min(0.1), ui.id().with(("drum", label)));
    let (mut x, top, font) = (rect.left(), rect.top() + 10.0, FontId::monospace(13.0));
    for (i, ch) in value_str.chars().enumerate() {
        if ch == '.' {
            p.circle_filled(Pos2::new(x + 1.5, top + CELL.y - 3.5), 1.4, TEXT_BRIGHT);
            x += 4.0;
            continue;
        }
        let cell = Rect::from_min_size(Pos2::new(x, top), CELL);
        // Cylindrical drum shading: dark lips rolling away at top & bottom, brushed-steel highlight mid-drum
        let mut drum = egui::Mesh::default();
        for (fy, lum) in [(0.0_f32, 5_u8), (0.5, 46), (1.0, 5)] {
            for fx in [0.0, CELL.x] {
                drum.colored_vertex(cell.min + Vec2::new(fx, fy * CELL.y), Color32::from_rgb(lum, lum + lum / 8, lum + lum / 4));
            }
        }
        for k in [0, 2] {
            drum.add_triangle(k, k + 1, k + 2);
            drum.add_triangle(k + 1, k + 3, k + 2);
        }
        p.add(Shape::mesh(drum));
        let clip = p.with_clip_rect(cell);
        if let Some(digit) = ch.to_digit(10) {
            // Ease the drum toward the new digit along the shortest way around its 0..9 circumference
            let shown = ui.data_mut(|d| {
                let s = d.get_temp_mut_or(roll_id.with(i), digit as f32);
                let diff = (digit as f32 - *s + 5.0).rem_euclid(10.0) - 5.0;
                *s = if diff.abs() < 0.03 { digit as f32 } else { (*s + diff * (1.0 - (-dt * 16.0).exp())).rem_euclid(10.0) };
                *s
            });
            for (face, dy) in [(shown.floor(), -shown.fract()), (shown.floor() + 1.0, 1.0 - shown.fract())] {
                if dy.abs() < 0.97 {
                    clip.text(cell.center() + Vec2::new(0.0, dy * CELL.y), Align2::CENTER_CENTER, face as u32 % 10, font.clone(), TEXT_BRIGHT);
                }
            }
        } else if ch != ' ' {
            clip.text(cell.center(), Align2::CENTER_CENTER, ch, font.clone(), TEXT_BRIGHT);
        }
        p.line_segment([cell.left_center(), cell.right_center()], Stroke::new(1.0_f32, Color32::from_black_alpha(84)));
        p.rect_stroke(cell, CornerRadius::same(2), Stroke::new(1.0_f32, BEZEL_DARK), StrokeKind::Inside);
        x += CELL.x + 1.0;
    }
    if !unit.is_empty() {
        let badge = Rect::from_min_size(Pos2::new(x + 1.0, top), Vec2::new(unit_w - 2.0, CELL.y));
        p.rect_filled(badge, CornerRadius::same(2), accent_color);
        p.text(badge.center(), Align2::CENTER_CENTER, unit, FontId::monospace(9.0), Color32::from_rgb(10, 14, 20));
    }
    resp
}

#[cfg(test)]
mod tests {
    use super::*;
    use sim_data::GameCatalog;
    use std::path::PathBuf;

    fn data_dir() -> PathBuf { PathBuf::from(env!("CARGO_MANIFEST_DIR")).parent().unwrap().parent().unwrap().join("data") }

    #[test]
    fn leo_ground_track_is_antimeridian_safe_and_drifts_west() {
        let catalog = GameCatalog::load_from_dir(data_dir()).expect("catalog");
        let body = catalog.body("terran").expect("terran");
        let (mu, radius, omega) = (body.mu_m3_s2, body.radius_m, body.angular_velocity_rad_s());
        let (r, inc) = (radius + 135_000.0, 51.6_f64.to_radians());
        let v = (mu / r).sqrt();
        let orbit = KeplerianElements::from_state(DVec3::X * r, DVec3::new(0.0, inc.sin(), -inc.cos()) * v, mu, radius);
        let track = propagate_ground_track(&orbit, mu, radius, omega, 0.0, 3);
        assert_eq!(track.revs.len(), 3);
        assert!(track.impact.is_none() && track.ap.is_some() && track.pe.is_some());
        let first = track.revs[0][0];
        assert!(first.lat.abs() < 1e-6 && first.lon.abs() < 1e-6 && first.t_s.abs() < 1e-6, "track starts under the vessel: {first:?}");
        // Each revolution reaches the orbital inclination and the node regresses west by the planet spin
        for rev in &track.revs {
            let max_lat = rev.iter().map(|p| p.lat.abs()).fold(0.0, f64::max);
            assert!((max_lat - 51.6).abs() < 0.6, "max latitude {max_lat}");
        }
        let expected_shift = -360.0 * orbit.period_s / body.rotation_period_s;
        let rev2 = track.revs[1][0];
        assert!((rev2.t_s - orbit.period_s).abs() < 1e-3 && (rev2.lon - expected_shift).abs() < 0.05, "rev 2 starts at {rev2:?}, expected lon {expected_shift}");
        // Antimeridian split: no streaks, exact ±180° seams with matching latitude on both sides
        let (mut seams, mut segments) = (0, 0);
        for rev in &track.revs {
            let segs = split_antimeridian(rev);
            segments += segs.len();
            for seg in &segs {
                assert!(seg.windows(2).all(|w| (w[1][0] - w[0][0]).abs() < 12.0), "cross-map streak inside a segment");
                assert!(seg.iter().all(|ll| ll[0].abs() <= 180.0 && ll[1].abs() <= 90.0));
            }
            for pair in segs.windows(2) {
                let (end, start) = (pair[0].last().unwrap(), pair[1].first().unwrap());
                assert!(end[0].abs() == 180.0 && start[0] == -end[0] && (end[1] - start[1]).abs() < 1e-12);
                seams += 1;
            }
        }
        assert_eq!(seams, 3, "three eastbound antimeridian crossings in three revolutions");
        assert_eq!(segments, 6);
    }

    #[test]
    fn suborbital_arc_predicts_ballistic_impact_on_datum_sphere() {
        let catalog = GameCatalog::load_from_dir(data_dir()).expect("catalog");
        let body = catalog.body("terran").expect("terran");
        let (mu, radius, omega) = (body.mu_m3_s2, body.radius_m, body.angular_velocity_rad_s());
        let (pos, vel) = (DVec3::X * (radius + 80_000.0), DVec3::new(300.0, 200.0, -1500.0));
        let orbit = KeplerianElements::from_state(pos, vel, mu, radius);
        assert!(orbit.periapsis_alt_m < 0.0);
        let track = propagate_ground_track(&orbit, mu, radius, omega, 0.4, 3);
        let hit = track.impact.expect("impact point");
        assert_eq!(track.revs.len(), 1);
        assert!(track.pe.is_none() && track.ap.is_some() && hit.t_s > 30.0);
        let (p_hit, _) = KeplerianElements::propagate_two_body(pos, vel, mu, hit.t_s);
        assert!((p_hit.length() - radius).abs() < 5.0, "impact radius error {} m", p_hit.length() - radius);
        let (lat, lon) = inertial_to_lat_lon(p_hit, 0.4 + omega * hit.t_s);
        assert!((lat - hit.lat).abs() < 1e-3 && (lon - hit.lon).abs() < 1e-3);
        let back = lat_lon_to_dir(hit.lat, hit.lon);
        assert!((dir_to_lat_lon(back).0 - hit.lat).abs() < 1e-9 && (dir_to_lat_lon(back).1 - hit.lon).abs() < 1e-9);
    }

    #[test]
    fn docking_alignment_reports_offsets_angles_and_closing_rate() {
        let t_rot = DQuat::from_euler(glam::EulerRot::YXZ, 0.7, -0.3, 1.1);
        let (t_pos, t_vel) = (DVec3::new(7.0e5, 1.0e4, -2.0e4), DVec3::new(0.0, 30.0, -2200.0));
        let (tx, axis, tz) = (t_rot * DVec3::X, t_rot * DVec3::Y, t_rot * DVec3::Z);
        // Chaser 50 m out along the port axis, 3 m right / 2 m low, nose-to-nose, closing at 0.5 m/s
        let aligned = t_rot * DQuat::from_rotation_z(PI);
        let a_pos = t_pos + axis * 50.0 + tx * 3.0 - tz * 2.0;
        let al = compute_docking_alignment(a_pos, t_vel - axis * 0.5, aligned, t_pos, t_vel, t_rot);
        assert!(al.pitch_deg.abs() < 1e-6 && al.yaw_deg.abs() < 1e-6 && al.roll_deg.abs() < 1e-6, "{al:?}");
        assert!((al.pos_x_m - 3.0).abs() < 1e-6 && (al.pos_y_m + 2.0).abs() < 1e-6);
        assert!((al.range_m - (50.0_f64.powi(2) + 13.0).sqrt()).abs() < 1e-6 && (al.rel_speed_m_s - 0.5).abs() < 1e-9);
        assert!(al.closing_m_s > 0.49 && al.closing_m_s <= 0.5);
        // 10° pitch, 6° yaw and 20° roll attitude errors are recovered with the right magnitudes
        for (rot, pick) in [(DQuat::from_rotation_x(10f64.to_radians()), 0), (DQuat::from_rotation_z(6f64.to_radians()), 1), (DQuat::from_rotation_y(20f64.to_radians()), 2)] {
            let e = compute_docking_alignment(a_pos, t_vel, aligned * rot, t_pos, t_vel, t_rot);
            let errs = [e.pitch_deg.abs(), e.yaw_deg.abs(), e.roll_deg.abs()];
            let expect = [10.0, 6.0, 20.0][pick];
            assert!((errs[pick] - expect).abs() < 1e-6, "axis {pick}: {errs:?}");
            assert!(errs.iter().enumerate().all(|(k, v)| k == pick || *v < 1e-6), "cross-coupling: {errs:?}");
        }
        assert_eq!([approach_zone(20.0, 0.5), approach_zone(20.0, 2.0), approach_zone(20.0, 6.0), approach_zone(1000.0, 15.0)], [0, 1, 2, 0]);
    }

    #[test]
    fn surface_maps_cover_all_bodies_and_are_cached() {
        let catalog = GameCatalog::load_from_dir(data_dir()).expect("catalog");
        let mut slowest_ms = 0.0_f64;
        for body in catalog.bodies.values() {
            let t0 = std::time::Instant::now();
            let map = body_surface_map(body, DVec3::X, catalog.revision);
            slowest_ms = slowest_ms.max(t0.elapsed().as_secs_f64() * 1e3);
            assert_eq!(map.len(), MAP_W * MAP_H * MAP_UP * MAP_UP * 3);
            let distinct: std::collections::HashSet<&[u8]> = map.chunks(3).collect();
            assert!(distinct.len() > 40, "{} map is flat ({} colours)", body.id, distinct.len());
            assert!(Arc::ptr_eq(&map, &body_surface_map(body, DVec3::X, catalog.revision)), "second lookup must hit the cache");
        }
        eprintln!("ground-track maps: {} bodies, slowest one-time build {slowest_ms:.1} ms", catalog.bodies.len());
        // Terran shows both open ocean and land along the equator
        let terran = body_surface_map(catalog.body("terran").unwrap(), DVec3::X, catalog.revision);
        let row_len = MAP_W * MAP_UP * 3;
        let row = &terran[(MAP_H * MAP_UP / 2) * row_len..(MAP_H * MAP_UP / 2 + 1) * row_len];
        let ocean = row.chunks(3).filter(|c| c[2] > c[1] && c[2] > c[0]).count();
        assert!(ocean > 40 && ocean < MAP_W * MAP_UP - 40, "equator ocean pixels: {ocean}");
    }
}
