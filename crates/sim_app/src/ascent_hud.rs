use egui::{Align2, Color32, FontId, Pos2, Rect, Shape, Stroke, StrokeKind, Vec2};
use glam::DVec3;
use sim_core::SimWorld;
use std::f64::consts::{PI, TAU};

/// Real-time gravity-turn ascent guidance & circularization maneuver solution computed purely from `SimWorld`.
#[derive(Debug, Clone)]
pub struct AscentGuidance {
    /// Recommended pitch angle above local horizon (deg, 90 = straight up, 0 = horizontal).
    pub recommended_pitch_deg: f64,
    /// Current nose pitch angle above local horizon (deg).
    pub current_pitch_deg: f64,
    /// Signed pitch error: `current_pitch_deg - recommended_pitch_deg` (+ means nose is too high).
    pub pitch_error_deg: f64,
    /// Short aerospace phase badge (`PRE-LAUNCH`, `VERTICAL CLIMB`, `GRAVITY TURN`, `COAST TO AP`,
    /// `CIRCULARIZE BURN`, `STABLE ORBIT ✓`, `REENTRY`).
    pub phase_label: &'static str,
    /// Concise actionable Russian/English flight coach instruction for the pilot.
    pub action_hint: String,
    /// Exact vis-viva circularization Δv required at Apoapsis: `v_circ(r_ap) - v_ap` (m/s).
    pub circ_burn_dv_m_s: f64,
    /// Estimated circularization burn duration (s) using current/active stage acceleration `F/m`.
    pub circ_burn_duration_s: f64,
    /// Recommended burn ignition lead before Apoapsis (`circ_burn_duration_s * 0.5`, in seconds).
    pub burn_start_t_minus_s: f64,
    /// Overall 0..=100% progress toward stable circular target orbit.
    pub orbit_progress_pct: f32,
}

/// Ideal smooth KSP gravity-turn pitch schedule (degrees above local horizon) as a function of altitude.
///
/// Matches the `GravityTurnAutopilot` curve and KSP ascent heuristics:
/// - `<= 1.2 km`: `90°` vertical tower clearance & acceleration
/// - `~12–15 km`: `~45°` smooth east gravity turn
/// - `~35 km`: `~15–20°` shallow upper-atmosphere acceleration
/// - `>= 62 km`: `0°` horizontal near vacuum / apoapsis
pub fn recommended_gravity_turn_pitch_deg(altitude_m: f64, atmo_max_alt_m: f64) -> f64 {
    let climb_end = 1_200.0;
    let turn_top = if atmo_max_alt_m > 10_000.0 {
        (atmo_max_alt_m * 0.90).max(20_000.0)
    } else {
        // Airless body: pitch over rapidly once clear of terrain
        15_000.0
    };

    if altitude_m <= climb_end {
        return 90.0;
    }
    let h_norm = ((altitude_m - climb_end) / (turn_top - climb_end)).clamp(0.0, 1.0);
    // Smooth power law calibrated so 13.5 km ≈ 45° and 35 km ≈ 17° on a 70 km atmosphere body
    let pitch = 90.0 * (1.0 - h_norm.powf(0.44));
    pitch.clamp(0.0, 90.0)
}

/// Estimate current or active-stage maximum acceleration `F/m` (m/s²) for burn-time prediction.
fn estimate_stage_accel_m_s2(world: &SimWorld) -> f64 {
    let mass = world.vessel.mass_props.total_mass_kg.max(10.0);

    // 1. If engines are actively firing at meaningful throttle, derive full-throttle thrust
    if world.vessel.current_thrust_n > 1.0 && world.vessel.throttle > 0.05 {
        return (world.vessel.current_thrust_n / world.vessel.throttle.clamp(0.05, 1.0)) / mass;
    }

    // 2. Otherwise inspect active (non-flamed-out) engines first, then next-stage engines
    let p_ratio = world.last_atmo.pressure_ratio.clamp(0.0, 1.0);
    let mut active_thrust = 0.0;
    let mut next_stage_thrust = 0.0;
    let mut any_engine_thrust = 0.0;
    let next_st = world.vessel.next_stage;

    for p in &world.vessel.parts {
        let Some(def) = world.catalog.part(&p.part_id) else {
            continue;
        };
        let Some((f_vac, f_sl, _, _, _, _, _)) = sim_core::craft::extract_engine_spec(def) else {
            continue;
        };
        let sym = p.symmetry_count.max(1) as f64;
        // Circularization happens near vacuum; blend slightly toward vacuum if near/above atmo
        let f_part = (f_vac - (f_vac - f_sl) * p_ratio) * sym;
        any_engine_thrust += f_part;
        if p.engine_active && !p.engine_flameout {
            active_thrust += f_part;
        }
        if Some(p.stage_index) == next_st {
            next_stage_thrust += f_part;
        }
    }

    let best_thrust = if active_thrust > 1.0 {
        active_thrust
    } else if next_stage_thrust > 1.0 {
        next_stage_thrust
    } else if any_engine_thrust > 1.0 {
        any_engine_thrust
    } else {
        // Fallback nominal upper-stage accel (1.5 g) when no engine modules remain
        mass * 14.7
    };

    (best_thrust / mass).max(0.5)
}

/// Pure orbital-ascent guidance & vis-viva circularization solver.
pub fn compute_ascent_guidance(world: &SimWorld, target_orbit_alt_m: f64) -> AscentGuidance {
    let body = world.body();
    let r_body = body.radius_m;
    let mu = body.mu_m3_s2;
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
    let target_alt = target_orbit_alt_m.max(safe_orbit_alt + 10_000.0);

    let r_vec = world.vessel.pos;
    let r_mag = r_vec.length().max(1.0);
    let alt = r_mag - r_body;
    let up = r_vec / r_mag;

    let omega = DVec3::new(0.0, body.angular_velocity_rad_s(), 0.0);
    let v_orb = world.vessel.vel;
    let v_srf = v_orb - omega.cross(r_vec);
    let v_vert = v_srf.dot(up);
    let v_srf_mag = v_srf.length();
    let v_orb_mag = v_orb.length();

    let nose = (world.vessel.rot * DVec3::Y).normalize_or(up);
    let current_pitch_deg = nose.dot(up).clamp(-1.0, 1.0).asin().to_degrees();

    let orbit = world.orbit;
    let ap_alt = if orbit.apoapsis_alt_m.is_finite() {
        orbit.apoapsis_alt_m
    } else {
        alt.max(0.0)
    };
    let pe_alt = if orbit.periapsis_alt_m.is_finite() {
        orbit.periapsis_alt_m
    } else {
        -r_body
    };

    // Exact vis-viva Δv required at Apoapsis to circularize at r_ap:
    //   v_circ = sqrt(mu / r_ap)
    //   v_ap   = sqrt(mu * (2 / r_ap - 1 / a))
    let circ_burn_dv_m_s = if orbit.is_hyperbolic {
        0.0
    } else if orbit.valid && orbit.semi_major_axis_m > 0.0 && orbit.apoapsis_radius_m.is_finite() {
        let r_ap = orbit.apoapsis_radius_m.max(r_body + 1.0);
        let v_circ = (mu / r_ap).sqrt();
        let v_ap_sq = (mu * (2.0 / r_ap - 1.0 / orbit.semi_major_axis_m)).max(0.0);
        let v_ap = v_ap_sq.sqrt();
        (v_circ - v_ap).max(0.0)
    } else {
        // Nearly radial / launchpad: circular speed at target altitude minus current horizontal speed
        let r_ref = r_body + ap_alt.max(target_alt);
        let v_circ = (mu / r_ref).sqrt();
        let v_horiz = (v_orb - up * v_orb.dot(up)).length();
        (v_circ - v_horiz).max(0.0)
    };

    let stage_accel = estimate_stage_accel_m_s2(world);
    let circ_burn_duration_s = if circ_burn_dv_m_s > 0.5 {
        circ_burn_dv_m_s / stage_accel.max(0.5)
    } else {
        0.0
    };
    let burn_start_t_minus_s = circ_burn_duration_s * 0.5;

    let t_ap = if orbit.valid && orbit.time_to_apoapsis_s.is_finite() {
        orbit.time_to_apoapsis_s
    } else {
        0.0
    };
    let past_ap_recently =
        orbit.valid && orbit.period_s.is_finite() && t_ap > orbit.period_s * 0.85;
    let in_burn_window =
        (t_ap <= burn_start_t_minus_s.max(8.0) + 4.0) || past_ap_recently;

    // Classify flight phase cleanly from live physical state
    let stable_orbit = !world.vessel.landed
        && orbit.valid
        && !orbit.is_hyperbolic
        && pe_alt >= safe_orbit_alt
        && ap_alt >= safe_orbit_alt;

    let is_reentry = !world.vessel.landed
        && !stable_orbit
        && v_vert < -35.0
        && alt < (atmo_max + 20_000.0).max(25_000.0)
        && world.vessel.current_thrust_n < 100.0
        && pe_alt < safe_orbit_alt;

    let ap_reached = orbit.valid && ap_alt >= target_alt * 0.96;

    let phase_label: &'static str = if world.vessel.landed {
        "PRE-LAUNCH"
    } else if stable_orbit {
        "STABLE ORBIT ✓"
    } else if is_reentry {
        "REENTRY"
    } else if ap_reached && (in_burn_window || (alt > atmo_max * 0.88 && t_ap <= burn_start_t_minus_s.max(10.0) + 6.0)) {
        "CIRCULARIZE BURN"
    } else if ap_reached {
        "COAST TO AP"
    } else if alt < 1_200.0 && v_srf_mag < 95.0 {
        "VERTICAL CLIMB"
    } else {
        "GRAVITY TURN"
    };

    // Recommended pitch per phase
    let recommended_pitch_deg = match phase_label {
        "PRE-LAUNCH" | "VERTICAL CLIMB" => 90.0,
        "GRAVITY TURN" => recommended_gravity_turn_pitch_deg(alt, atmo_max),
        "COAST TO AP" | "CIRCULARIZE BURN" | "STABLE ORBIT ✓" => 0.0,
        "REENTRY" => {
            // Retrograde heatshield-first pitch
            if v_srf_mag > 10.0 {
                (-v_srf.normalize().dot(up)).clamp(-1.0, 1.0).asin().to_degrees()
            } else {
                90.0
            }
        }
        _ => 0.0,
    };

    let pitch_error_deg = current_pitch_deg - recommended_pitch_deg;

    // Concise live Flight Coach instruction (Russian + exact hotkeys)
    let action_hint = match phase_label {
        "PRE-LAUNCH" => {
            if world.vessel.throttle < 0.9 {
                "Включи тягу [Z], проверь SAS [T] и жми [Space] для старта!".into()
            } else {
                "Тяга 100% готова — жми [Space] (пуск) или [G] (автопилот)!".into()
            }
        }
        "VERTICAL CLIMB" => {
            format!(
                "Вертикальный набор до 1.2 км — держи 90° (сейчас {:.0}°, тяга 100%)",
                current_pitch_deg
            )
        }
        "GRAVITY TURN" => {
            if world.vessel.active_engines_depleted() && world.vessel.next_stage.is_some() {
                "Ступень выгорела! Жми [Space] для разделения ступени!".into()
            } else if world.vessel.throttle < 0.25 {
                format!(
                    "Прибавь тягу [Z] — до целевого Ap {:.0} км осталось {:.0} км",
                    target_alt / 1000.0,
                    ((target_alt - ap_alt).max(0.0)) / 1000.0
                )
            } else if pitch_error_deg > 6.0 {
                format!(
                    "Держи тангаж ~{:.0}° (сейчас {:.0}°, наклони на восток [D])",
                    recommended_pitch_deg, current_pitch_deg
                )
            } else if pitch_error_deg < -6.0 {
                format!(
                    "Держи тангаж ~{:.0}° (сейчас {:.0}°, подними нос [A])",
                    recommended_pitch_deg, current_pitch_deg
                )
            } else {
                format!(
                    "Идеальный грав. разворот! Тангаж {:.0}° ≈ {:.0}° | Ap {:.0}/{:.0} км",
                    current_pitch_deg,
                    recommended_pitch_deg,
                    ap_alt / 1000.0,
                    target_alt / 1000.0
                )
            }
        }
        "COAST TO AP" => {
            if world.vessel.throttle > 0.02 {
                format!(
                    "Выключи тягу [X] и жди Ap (T-{:.0}s, старт импульса на T-{:.0}s)",
                    t_ap, burn_start_t_minus_s
                )
            } else {
                format!(
                    "Накат к Ap (T-{:.0}s) — держи Prograde [2], старт [Z] на T-{:.0}s",
                    t_ap, burn_start_t_minus_s
                )
            }
        }
        "CIRCULARIZE BURN" => {
            if world.vessel.active_engines_depleted() && world.vessel.next_stage.is_some() {
                "Бак пуст! Жми [Space] для отделения ступени и продолжай импульс!".into()
            } else if world.vessel.throttle < 0.2 {
                format!(
                    "Включи тягу [Z] на Prograde [2] — докручиваем Pe! (Δv ~{:.0} m/s)",
                    circ_burn_dv_m_s
                )
            } else {
                format!(
                    "Докручиваем орбиту на Prograde [2]! Осталось Δv ~{:.0} m/s | Pe {:.0} км",
                    circ_burn_dv_m_s,
                    pe_alt / 1000.0
                )
            }
        }
        "STABLE ORBIT ✓" => {
            if world.vessel.throttle > 0.02 {
                format!(
                    "ОРБИТА ДОСТИГНУТА! Выключи тягу [X] — Ap {:.0} км / Pe {:.0} км",
                    ap_alt / 1000.0,
                    pe_alt / 1000.0
                )
            } else {
                format!(
                    "ОРБИТА ДОСТИГНУТА! Ap {:.0} км / Pe {:.0} км (e={:.3})",
                    ap_alt / 1000.0,
                    pe_alt / 1000.0,
                    orbit.eccentricity
                )
            }
        }
        "REENTRY" => {
            if alt < 6_000.0 {
                "Плотные слои атмосферы — активируй парашют [Space] для посадки!".into()
            } else {
                "Вход в атмосферу! Выставь Retrograde [3] тепловым щитом вперёд".into()
            }
        }
        _ => "Проверь телеметрию и ориентацию.".into(),
    };

    // Smooth 0..100% progress bar toward target orbit:
    // 45% for raising Apoapsis to target, 10% for leaving atmosphere, 45% for raising Periapsis / orbital velocity
    let orbit_progress_pct = if stable_orbit {
        100.0_f32
    } else if world.vessel.landed {
        0.0_f32
    } else {
        let ap_frac = (ap_alt / target_alt).clamp(0.0, 1.0);
        let alt_frac = if atmo_max > 1.0 {
            (alt / atmo_max).clamp(0.0, 1.0)
        } else {
            (alt / target_alt).clamp(0.0, 1.0)
        };
        let v_target_circ = (mu / (r_body + target_alt)).sqrt().max(1.0);
        let v_frac = (v_orb_mag / v_target_circ).clamp(0.0, 1.0);
        let pe_frac = if pe_alt > 0.0 {
            (pe_alt / safe_orbit_alt.max(1.0)).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let combined = 0.40 * ap_frac + 0.10 * alt_frac + 0.25 * v_frac + 0.25 * pe_frac;
        (combined * 99.0).clamp(0.0, 99.0) as f32
    };

    AscentGuidance {
        recommended_pitch_deg,
        current_pitch_deg,
        pitch_error_deg,
        phase_label,
        action_hint,
        circ_burn_dv_m_s,
        circ_burn_duration_s,
        burn_start_t_minus_s,
        orbit_progress_pct,
    }
}

/// Right-handed 2D orthonormal basis spanning the vessel's instantaneous orbital plane.
///
/// Always places the ship's current radial vector near the top (`+Y_up` on screen -> `-y` in egui),
/// and prograde motion moving cleanly counter-clockwise / eastward (to the right at the top of the disc!),
/// so launchpad ascent rises upward and curves gracefully to the right like a classic flight diagram.
struct OrbitalPlaneBasis {
    /// Unit vector pointing "right" (+X on radar canvas).
    u: DVec3,
    /// Unit vector pointing "up" (-Y on radar canvas).
    v: DVec3,
}

impl OrbitalPlaneBasis {
    fn from_world(world: &SimWorld) -> Self {
        let r_hat = world.vessel.pos.normalize_or(DVec3::X);
        let vel = world.vessel.vel;
        let h_vec = world.vessel.pos.cross(vel);

        // Local eastward direction for launchpad / vertical climb continuity
        let east = DVec3::Y.cross(r_hat).normalize_or(DVec3::NEG_Z);

        // Instantaneous orbital plane normal
        let h_hat = if h_vec.length() > 1e3 {
            h_vec.normalize()
        } else {
            // Fallback equatorial orbital plane: r_hat × east = -north, wait:
            // We want prograde = +east, so h = r_hat × east!
            r_hat.cross(east).normalize_or(DVec3::Y)
        };

        // Choose a stable inertial reference inside the orbital plane so the trajectory doesn't jitter,
        // while keeping the launchpad/ship near the top on early ascent:
        let (pad_pos, _) = world.launchpad_world_pose();
        let pad_in_plane = pad_pos - h_hat * pad_pos.dot(h_hat);

        let v_ref = if world.vessel.landed || world.orbit.periapsis_alt_m < 0.0 {
            // Sub-orbital / ascent: pin launchpad (or current zenith) straight up (+v) so the arc curves cleanly right!
            if pad_in_plane.length() > 1.0 {
                pad_in_plane.normalize()
            } else {
                r_hat
            }
        } else {
            // In full orbit: align +v toward launchpad projection if clean, else perifocal -p_hat (Apoapsis at top!)
            if let Some(ap_pos) = world.orbit.apoapsis_pos() {
                ap_pos.normalize_or(r_hat)
            } else {
                r_hat
            }
        };

        let v = (v_ref - h_hat * v_ref.dot(h_hat)).normalize_or(r_hat);
        // Prograde tangent at +v is `h_hat × v` (since h = r × v_orb => h × r_hat is along prograde!).
        // Putting `u = h_hat × v` puts prograde motion to the RIGHT (+X) at the top of the planet!
        let mut u = h_hat.cross(v).normalize_or(east);
        // Ensure prograde velocity at the vessel moves generally clockwise-to-right at top:
        if u.dot(east) < -0.5 && world.vessel.landed {
            u = -u;
        }
        Self { u, v }
    }

    #[inline]
    fn project(&self, world_pos: DVec3) -> (f64, f64) {
        (world_pos.dot(self.u), world_pos.dot(self.v))
    }
}

/// High-craft aerospace 2D Orbital Ascent Helper & Trajectory Mini-Map widget.
///
/// Renders two stacked, always-visible instruments:
/// - **View A**: 2D Planet + Atmosphere + Target Orbit + Orbital-Plane Trajectory Radar
/// - **View B**: Live Gravity-Turn Altitude-vs-Pitch Mini-Plot + Circularization Burn Calculator + Flight Coach
#[allow(dead_code)]
pub fn draw_ascent_helper_2d(
    ui: &mut egui::Ui,
    world: &SimWorld,
    target_orbit_alt_m: f64,
    width: f32,
) {
    let guidance = compute_ascent_guidance(world, target_orbit_alt_m);
    draw_ascent_helper_2d_with_guidance(ui, world, &guidance, target_orbit_alt_m, width);
}

/// Same as `draw_ascent_helper_2d`, reusing an already-computed `&AscentGuidance` so callers
/// (e.g. `flight_hud.rs`) only run `compute_ascent_guidance` ONCE per frame for both Navball & 2D Helper!
pub fn draw_ascent_helper_2d_with_guidance(
    ui: &mut egui::Ui,
    world: &SimWorld,
    guidance: &AscentGuidance,
    target_orbit_alt_m: f64,
    width: f32,
) {
    let panel_w = width.clamp(220.0, 420.0);

    ui.set_width(panel_w);

    // Effective per-body target orbit altitude: honor caller's target on launch-site worlds,
    // or adapt cleanly to the active body's atmosphere / radius on other worlds (Selene, Ares, etc.)
    let body = world.body();
    let eff_target_alt_m = effective_body_target_orbit_alt_m(body, target_orbit_alt_m);
    let body_tag = body.name.to_uppercase();

    // Header bar: Body Name + Title + Phase Badge
    let phase_col = phase_accent_color(guidance.phase_label);
    ui.horizontal(|ui| {
        ui.label(
            egui::RichText::new(format!("{} · ASCENT", body_tag))
                .size(11.0)
                .strong()
                .color(Color32::from_rgb(165, 190, 220)),
        );
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            let badge_frame = egui::Frame::NONE
                .fill(phase_col.gamma_multiply(0.22))
                .stroke(Stroke::new(1.0_f32, phase_col))
                .corner_radius(3.0)
                .inner_margin(egui::Margin::symmetric(6, 1));
            badge_frame.show(ui, |ui| {
                let badge_txt = if guidance.phase_label == "STABLE ORBIT ✓" {
                    "STABLE ORBIT"
                } else {
                    guidance.phase_label
                };
                ui.label(
                    egui::RichText::new(badge_txt)
                        .size(10.0)
                        .strong()
                        .monospace()
                        .color(phase_col),
                );
            });
        });
    });

    ui.add_space(4.0);

    // =========================================================================
    // VIEW A: 2D Planet + Orbit Cross-Section Radar
    // =========================================================================
    let radar_size = panel_w.clamp(220.0, 276.0);
    draw_orbital_radar_2d(ui, world, guidance, eff_target_alt_m, Vec2::new(panel_w, radar_size));

    ui.add_space(6.0);

    // =========================================================================
    // VIEW B: Gravity-Turn Pitch Profile Plot + Circularization Burn + Coach
    // =========================================================================
    draw_pitch_profile_plot(ui, world, guidance, panel_w);

    ui.add_space(5.0);

    // Orbit progress bar
    let bar_col = if guidance.orbit_progress_pct >= 99.5 {
        Color32::from_rgb(72, 238, 152)
    } else {
        Color32::from_rgb(64, 198, 255)
    };
    ui.add(
        egui::ProgressBar::new((guidance.orbit_progress_pct / 100.0).clamp(0.0, 1.0))
            .desired_height(13.0)
            .fill(bar_col.gamma_multiply(0.75))
            .text(
                egui::RichText::new(format!(
                    "{} {:3.0}%  •  TGT {:.0} km",
                    body_tag,
                    guidance.orbit_progress_pct,
                    eff_target_alt_m / 1000.0
                ))
                .size(10.0)
                .monospace(),
            ),
    );

    ui.add_space(5.0);

    // Circularization Burn Calculator strip (3 clean aerospace telemetry cells)
    let burn_frame = egui::Frame::NONE
        .fill(Color32::from_rgba_unmultiplied(16, 22, 34, 230))
        .stroke(Stroke::new(1.0_f32, Color32::from_rgb(46, 62, 86)))
        .corner_radius(4.0)
        .inner_margin(egui::Margin::symmetric(6, 4));
    burn_frame.show(ui, |ui| {
        ui.columns(3, |cols| {
            cols[0].vertical_centered(|ui| {
                ui.label(
                    egui::RichText::new("CIRC Δv")
                        .size(9.0)
                        .monospace()
                        .color(Color32::from_rgb(138, 156, 182)),
                );
                let dv_col = if guidance.circ_burn_dv_m_s < 50.0 {
                    Color32::from_rgb(92, 244, 156)
                } else {
                    Color32::from_rgb(104, 222, 255)
                };
                ui.label(
                    egui::RichText::new(format!("{:.0} m/s", guidance.circ_burn_dv_m_s))
                        .size(11.5)
                        .strong()
                        .monospace()
                        .color(dv_col),
                );
            });
            cols[1].vertical_centered(|ui| {
                ui.label(
                    egui::RichText::new("BURN TIME")
                        .size(9.0)
                        .monospace()
                        .color(Color32::from_rgb(138, 156, 182)),
                );
                ui.label(
                    egui::RichText::new(format!("{:.1} s", guidance.circ_burn_duration_s))
                        .size(11.5)
                        .strong()
                        .monospace()
                        .color(Color32::from_rgb(235, 240, 248)),
                );
            });
            cols[2].vertical_centered(|ui| {
                ui.label(
                    egui::RichText::new("START AT")
                        .size(9.0)
                        .monospace()
                        .color(Color32::from_rgb(138, 156, 182)),
                );
                let start_col = if guidance.phase_label == "CIRCULARIZE BURN" {
                    Color32::from_rgb(255, 194, 62)
                } else {
                    Color32::from_rgb(212, 226, 245)
                };
                ui.label(
                    egui::RichText::new(format!("T-{:.0}s", guidance.burn_start_t_minus_s))
                        .size(11.5)
                        .strong()
                        .monospace()
                        .color(start_col),
                );
            });
        });
    });

    ui.add_space(5.0);

    // Live Flight Coach instruction card
    let coach_frame = egui::Frame::NONE
        .fill(phase_col.gamma_multiply(0.14))
        .stroke(Stroke::new(1.0_f32, phase_col.gamma_multiply(0.65)))
        .corner_radius(4.0)
        .inner_margin(egui::Margin::symmetric(7, 5));
    coach_frame.show(ui, |ui| {
        ui.horizontal_wrapped(|ui| {
            ui.label(
                egui::RichText::new("COACH:")
                    .size(10.0)
                    .strong()
                    .monospace()
                    .color(phase_col),
            );
            ui.label(
                egui::RichText::new(&guidance.action_hint)
                    .size(10.5)
                    .color(Color32::from_rgb(236, 242, 250)),
            );
        });
    });
}

fn draw_orbital_radar_2d(
    ui: &mut egui::Ui,
    world: &SimWorld,
    guidance: &AscentGuidance,
    target_orbit_alt_m: f64,
    size: Vec2,
) {
    let (rect, _resp) = ui.allocate_exact_size(size, egui::Sense::hover());
    let painter = ui.painter_at(rect);

    // Deep aerospace radar background + subtle corner frame
    painter.rect_filled(rect, 5.0, Color32::from_rgb(9, 13, 21));
    painter.rect_stroke(
        rect,
        5.0,
        Stroke::new(1.0_f32, Color32::from_rgb(44, 58, 80)),
        StrokeKind::Inside,
    );

    let body = world.body();
    let r_body = body.radius_m;
    let atmo_max = body
        .atmosphere
        .as_ref()
        .map(|a| a.max_altitude_m)
        .unwrap_or(0.0);
    let r_atmo = r_body + atmo_max;
    let r_target = r_body + target_orbit_alt_m.max(atmo_max + 20_000.0);
    let alt = (world.vessel.pos.length() - r_body).max(0.0);
    let orbit = world.orbit;
    let ap_r = if orbit.valid && orbit.apoapsis_radius_m.is_finite() {
        orbit.apoapsis_radius_m
    } else {
        r_body + alt
    };

    // Build instantaneous 2D orbital-plane basis
    let basis = OrbitalPlaneBasis::from_world(world);
    let (ship_x, ship_y) = basis.project(world.vessel.pos);
    let (pad_pos, _) = world.launchpad_world_pose();
    let (pad_x, pad_y) = basis.project(pad_pos);

    // Smooth auto-zoom camera:
    // - On launchpad & early ascent: zoom in on the upper limb of the planet (horizon + atmo + rising arc)
    // - As apoapsis / altitude climbs toward orbit: smoothly zoom out to show the full planet + ellipse!
    let full_view_blend = if world.vessel.landed {
        0.0
    } else {
        let ap_prog = ((ap_r - r_body) / (target_orbit_alt_m * 0.85).max(1.0)).clamp(0.0, 1.0);
        let alt_prog = (alt / (atmo_max * 0.75).max(20_000.0)).clamp(0.0, 1.0);
        let orb_prog = if orbit.valid && orbit.periapsis_alt_m > 0.0 {
            1.0
        } else {
            0.0
        };
        let raw = (0.55 * ap_prog + 0.45 * alt_prog).max(orb_prog);
        // Smoothstep easing
        raw * raw * (3.0 - 2.0 * raw)
    };

    let min_dim = rect.width().min(rect.height()) as f64;

    // Full-orbit framing: centered on planet with margin around max(r_target, ap_r, ship_r)
    let max_orbit_r = r_target
        .max(ap_r.min(r_body * 4.5))
        .max(world.vessel.pos.length())
        * 1.16;
    let full_scale = (min_dim * 0.47) / max_orbit_r.max(1.0);
    let full_cam = (0.0_f64, 0.0_f64);

    // Horizon-zoom framing: centered just below the launchpad/ship limb so planet curve + atmo + target arc shine
    let horizon_span_m = (target_orbit_alt_m * 2.1).max(atmo_max * 3.0).max(160_000.0);
    let horizon_scale = (min_dim * 0.88) / horizon_span_m;
    let horizon_cam = (
        ship_x * 0.55 + pad_x * 0.45,
        (r_body + target_orbit_alt_m * 0.34).max(ship_y * 0.6 + r_body * 0.4),
    );

    let px_per_m = horizon_scale * (1.0 - full_view_blend) + full_scale * full_view_blend;
    let cam_x = horizon_cam.0 * (1.0 - full_view_blend) + full_cam.0 * full_view_blend;
    let cam_y = horizon_cam.1 * (1.0 - full_view_blend) + full_cam.1 * full_view_blend;

    let to_screen = |wx: f64, wy: f64| -> Pos2 {
        Pos2::new(
            rect.center().x + ((wx - cam_x) * px_per_m) as f32,
            rect.center().y - ((wy - cam_y) * px_per_m) as f32,
        )
    };

    let planet_center = to_screen(0.0, 0.0);
    let r_body_px = (r_body * px_per_m) as f32;
    let r_atmo_px = (r_atmo * px_per_m) as f32;
    let r_target_px = (r_target * px_per_m) as f32;

    // Subtle radar reticle grid
    let grid_col = Color32::from_rgba_unmultiplied(68, 92, 126, 36);
    painter.line_segment(
        [Pos2::new(rect.left() + 6.0, rect.center().y), Pos2::new(rect.right() - 6.0, rect.center().y)],
        Stroke::new(0.8_f32, grid_col),
    );
    painter.line_segment(
        [Pos2::new(rect.center().x, rect.top() + 6.0), Pos2::new(rect.center().x, rect.bottom() - 6.0)],
        Stroke::new(0.8_f32, grid_col),
    );

    // 1. Translucent atmosphere halo (layered soft bands)
    if atmo_max > 0.0 {
        let ac = Color32::from_rgb(
            (body.atmo_color[0] * 255.0).clamp(60.0, 255.0) as u8,
            (body.atmo_color[1] * 255.0).clamp(110.0, 255.0) as u8,
            (body.atmo_color[2] * 255.0).clamp(170.0, 255.0) as u8,
        );
        let atmo_thickness = (r_atmo_px - r_body_px).max(2.0);
        for band in 0..3 {
            let frac = (band as f32 + 1.0) / 3.0;
            let rad = r_body_px + atmo_thickness * frac;
            let alpha = (34.0 * (1.0 - frac * 0.65)) as u8;
            painter.circle_filled(
                planet_center,
                rad,
                Color32::from_rgba_unmultiplied(ac.r(), ac.g(), ac.b(), alpha),
            );
        }
        painter.circle_stroke(
            planet_center,
            r_atmo_px,
            Stroke::new(1.0_f32, Color32::from_rgba_unmultiplied(110, 195, 255, 115)),
        );
    }

    // 2. Dashed Target Orbit ring
    draw_dashed_circle(
        &painter,
        planet_center,
        r_target_px,
        96,
        Stroke::new(1.1_f32, Color32::from_rgba_unmultiplied(92, 224, 255, 145)),
        rect,
    );

    // 3. Planet disc with aerospace day/night terminator shading
    let ocean = Color32::from_rgb(
        (body.surface_color[0] * 210.0).clamp(24.0, 220.0) as u8,
        (body.surface_color[1] * 210.0).clamp(42.0, 220.0) as u8,
        (body.surface_color[2] * 220.0).clamp(62.0, 235.0) as u8,
    );
    let night = Color32::from_rgb(
        (ocean.r() as f32 * 0.28) as u8,
        (ocean.g() as f32 * 0.30) as u8,
        (ocean.b() as f32 * 0.36) as u8,
    );
    painter.circle_filled(planet_center, r_body_px, night);

    // Day-side crescent lit from upper-left (-40 deg)
    draw_day_hemisphere(&painter, planet_center, r_body_px, ocean, rect);

    // Subtle landmass arc & crisp surface limb stroke
    let limb_col = Color32::from_rgb(
        (body.land_color[0] * 255.0).clamp(60.0, 240.0) as u8,
        (body.land_color[1] * 255.0).clamp(120.0, 240.0) as u8,
        (body.land_color[2] * 255.0).clamp(80.0, 240.0) as u8,
    );
    painter.circle_stroke(planet_center, r_body_px, Stroke::new(1.6_f32, limb_col));

    // 4. Real-time 2D projected trajectory arc (from world.orbit_points or freshly sampled fallback)
    let safe_orbit_alt = if atmo_max > 0.0 {
        atmo_max + 2_000.0
    } else {
        10_000.0
    };
    let traj_color = if !orbit.valid || orbit.periapsis_alt_m < 0.0 {
        Color32::from_rgb(255, 118, 72) // Sub-orbital impact arc (coral/orange-red)
    } else if orbit.periapsis_alt_m < safe_orbit_alt {
        Color32::from_rgb(255, 198, 66) // Atmospheric grazing dip (amber)
    } else {
        Color32::from_rgb(66, 242, 186) // Stable orbit (crisp emerald-cyan!)
    };

    let sampled_fallback;
    let pts: &[sim_core::OrbitPoint] = if !world.orbit_points.is_empty() {
        &world.orbit_points
    } else {
        sampled_fallback = orbit.sample_trajectory(160);
        &sampled_fallback
    };

    if orbit.valid && !pts.is_empty() && !world.vessel.landed {
        let mut current_poly: Vec<Pos2> = Vec::with_capacity(pts.len());
        for pt in pts {
            let r_pt = pt.pos_m.length();
            if r_pt >= r_body * 0.992 {
                let (px, py) = basis.project(pt.pos_m);
                current_poly.push(to_screen(px, py));
            } else if current_poly.len() >= 2 {
                painter.add(Shape::line(
                    std::mem::take(&mut current_poly),
                    Stroke::new(2.0_f32, traj_color),
                ));
            } else {
                current_poly.clear();
            }
        }
        if current_poly.len() >= 2 {
            painter.add(Shape::line(current_poly, Stroke::new(2.0_f32, traj_color)));
        }

        // Highlight Circularization Burn Window arc right around Apoapsis!
        if !orbit.is_hyperbolic
            && orbit.apoapsis_alt_m > atmo_max * 0.7
            && guidance.circ_burn_dv_m_s > 25.0
            && orbit.semi_latus_rectum_m > 0.0
        {
            let half_span_rad = if orbit.period_s.is_finite() && orbit.period_s > 10.0 {
                ((guidance.burn_start_t_minus_s.max(8.0) / orbit.period_s) * TAU)
                    .clamp(0.08, 0.42)
            } else {
                0.16
            };
            let burn_steps = 20;
            let mut burn_poly = Vec::with_capacity(burn_steps + 1);
            for i in 0..=burn_steps {
                let frac = (i as f64) / (burn_steps as f64);
                let nu = PI - half_span_rad + 2.0 * half_span_rad * frac;
                let denom = 1.0 + orbit.eccentricity * nu.cos();
                if denom > 1e-4 {
                    let r_nu = orbit.semi_latus_rectum_m / denom;
                    if r_nu >= r_body {
                        let p3 = orbit.p_hat * (r_nu * nu.cos()) + orbit.q_hat * (r_nu * nu.sin());
                        let (bx, by) = basis.project(p3);
                        burn_poly.push(to_screen(bx, by));
                    }
                }
            }
            if burn_poly.len() >= 2 {
                // Soft glow + bright golden-magenta burn window
                painter.add(Shape::line(
                    burn_poly.clone(),
                    Stroke::new(5.5_f32, Color32::from_rgba_unmultiplied(255, 195, 55, 65)),
                ));
                painter.add(Shape::line(
                    burn_poly,
                    Stroke::new(2.4_f32, Color32::from_rgb(255, 212, 74)),
                ));
            }
        }
    }

    // 5. Surface reference marker (shows active body name, e.g. TERRAN / SELENE / ARES)
    let pad_sp = to_screen(pad_x, pad_y);
    let body_upper = body.name.to_uppercase();
    if rect.expand(6.0).contains(pad_sp) {
        let pad_col = Color32::from_rgb(185, 202, 224);
        painter.rect_filled(
            Rect::from_center_size(pad_sp, Vec2::new(6.0, 3.0)),
            1.0,
            pad_col,
        );
        let site_lbl = if body.launch_site.is_some() {
            format!("{} PAD", body_upper)
        } else {
            body_upper.clone()
        };
        painter.text(
            pad_sp + Vec2::new(0.0, 9.0),
            Align2::CENTER_TOP,
            site_lbl,
            FontId::monospace(8.5),
            Color32::from_rgba_unmultiplied(175, 195, 220, 175),
        );
    }

    // 6. Apoapsis (Ap) marker with altitude + T-XXs countdown
    if !world.vessel.landed {
        if let Some(ap_pos) = orbit.apoapsis_pos() {
            if orbit.apoapsis_alt_m > 1_000.0 {
                let (ax, ay) = basis.project(ap_pos);
                let ap_sp = to_screen(ax, ay);
                if rect.expand(4.0).contains(ap_sp) {
                    let ap_col = Color32::from_rgb(68, 222, 255);
                    draw_diamond(&painter, ap_sp, 4.5, ap_col);
                    let t_str = if orbit.time_to_apoapsis_s.is_finite() {
                        format!(" T-{:.0}s", orbit.time_to_apoapsis_s)
                    } else {
                        String::new()
                    };
                    draw_mini_tag(
                        &painter,
                        rect,
                        ap_sp + Vec2::new(0.0, -14.0),
                        &format!("Ap {:.0}km{}", orbit.apoapsis_alt_m / 1000.0, t_str),
                        ap_col,
                    );
                }
            }
        }

        // 7. Periapsis (Pe) marker (only when above or near surface so it's readable)
        if let Some(pe_pos) = orbit.periapsis_pos() {
            if orbit.periapsis_alt_m > -r_body * 0.25 {
                let (px, py) = basis.project(pe_pos);
                let pe_sp = to_screen(px, py);
                if rect.expand(4.0).contains(pe_sp) {
                    let pe_col = if orbit.periapsis_alt_m >= safe_orbit_alt {
                        Color32::from_rgb(76, 244, 162)
                    } else {
                        Color32::from_rgb(255, 188, 62)
                    };
                    draw_diamond(&painter, pe_sp, 4.2, pe_col);
                    draw_mini_tag(
                        &painter,
                        rect,
                        pe_sp + Vec2::new(0.0, 14.0),
                        &format!("Pe {:.0}km", orbit.periapsis_alt_m / 1000.0),
                        pe_col,
                    );
                }
            }
        }
    }

    // 8. Live Ship icon + Velocity vector arrow
    let ship_sp = to_screen(ship_x, ship_y);
    let omega = DVec3::new(0.0, body.angular_velocity_rad_s(), 0.0);
    let v_disp = if alt < 25_000.0 {
        world.vessel.vel - omega.cross(world.vessel.pos)
    } else {
        world.vessel.vel
    };
    let (vx, vy) = basis.project(v_disp);
    let v_2d = Vec2::new(vx as f32, -(vy as f32));
    if v_2d.length() > 15.0 {
        let v_dir = v_2d.normalized();
        let arrow_len = (12.0 + (v_2d.length() / 2400.0).clamp(0.0, 1.0) * 18.0).min(30.0);
        let tip = ship_sp + v_dir * arrow_len;
        let perp = Vec2::new(-v_dir.y, v_dir.x);
        let vel_col = Color32::from_rgb(148, 248, 92);
        painter.line_segment([ship_sp, tip], Stroke::new(1.6_f32, vel_col));
        painter.line_segment([tip, tip - v_dir * 5.0 + perp * 3.0], Stroke::new(1.4_f32, vel_col));
        painter.line_segment([tip, tip - v_dir * 5.0 - perp * 3.0], Stroke::new(1.4_f32, vel_col));
    }

    // Ship nose orientation chevron
    let nose_w = (world.vessel.rot * DVec3::Y).normalize_or(DVec3::Y);
    let (nx, ny) = basis.project(nose_w);
    let nose_2d = Vec2::new(nx as f32, -(ny as f32));
    let n_dir = if nose_2d.length_sq() > 1e-4 {
        nose_2d.normalized()
    } else {
        Vec2::new(0.0, -1.0)
    };
    let n_perp = Vec2::new(-n_dir.y, n_dir.x);
    let ship_tri = vec![
        ship_sp + n_dir * 6.5,
        ship_sp - n_dir * 4.5 + n_perp * 4.0,
        ship_sp - n_dir * 2.5,
        ship_sp - n_dir * 4.5 - n_perp * 4.0,
    ];
    painter.add(Shape::convex_polygon(
        ship_tri,
        Color32::from_rgb(245, 250, 255),
        Stroke::new(1.0_f32, Color32::from_rgb(56, 218, 255)),
    ));

    // Top-left & bottom-right compact radar annotations
    let zoom_lbl = if full_view_blend < 0.25 {
        "HORIZON ZOOM"
    } else if full_view_blend > 0.85 {
        "ORBITAL VIEW"
    } else {
        "AUTO-ZOOM"
    };
    painter.text(
        rect.left_top() + Vec2::new(7.0, 5.0),
        Align2::LEFT_TOP,
        zoom_lbl,
        FontId::monospace(8.5),
        Color32::from_rgba_unmultiplied(145, 168, 198, 185),
    );
    painter.text(
        rect.right_top() + Vec2::new(-7.0, 5.0),
        Align2::RIGHT_TOP,
        format!("{} TGT {:.0}km", body_upper, target_orbit_alt_m / 1000.0),
        FontId::monospace(8.5),
        Color32::from_rgba_unmultiplied(96, 224, 255, 200),
    );

    // Bottom legend strip inside radar
    let leg_y = rect.bottom() - 6.0;
    painter.text(
        Pos2::new(rect.left() + 7.0, leg_y),
        Align2::LEFT_BOTTOM,
        format!("ALT {:.1}km", alt / 1000.0),
        FontId::monospace(9.0),
        Color32::from_rgb(198, 222, 246),
    );
    let atmo_lbl = if atmo_max > 0.0 {
        format!("ATMO {:.0}km", atmo_max / 1000.0)
    } else {
        "VACUUM".into()
    };
    painter.text(
        Pos2::new(rect.right() - 7.0, leg_y),
        Align2::RIGHT_BOTTOM,
        atmo_lbl,
        FontId::monospace(8.5),
        Color32::from_rgba_unmultiplied(128, 198, 255, 195),
    );
}

/// Compact Altitude vs Pitch mini-plot showing ideal gravity-turn curve, atmosphere bands,
/// and live ship pitch/altitude marker.
fn draw_pitch_profile_plot(
    ui: &mut egui::Ui,
    world: &SimWorld,
    guidance: &AscentGuidance,
    width: f32,
) {
    let height = 84.0;
    let (rect, _resp) = ui.allocate_exact_size(Vec2::new(width, height), egui::Sense::hover());
    let painter = ui.painter_at(rect);

    painter.rect_filled(rect, 4.0, Color32::from_rgb(11, 16, 25));
    painter.rect_stroke(
        rect,
        4.0,
        Stroke::new(1.0_f32, Color32::from_rgb(42, 56, 78)),
        StrokeKind::Inside,
    );

    let body = world.body();
    let atmo_max = body
        .atmosphere
        .as_ref()
        .map(|a| a.max_altitude_m)
        .unwrap_or(0.0);
    let max_alt_plot = (atmo_max * 1.30).max(90_000.0);
    let alt = (world.vessel.pos.length() - body.radius_m).max(0.0);

    // Plot inner area with axis margins (extra top headroom so 90° tick never overlaps header)
    let plot = Rect::from_min_max(
        Pos2::new(rect.left() + 30.0, rect.top() + 18.0),
        Pos2::new(rect.right() - 8.0, rect.bottom() - 14.0),
    );

    let map_pt = |alt_m: f64, pitch_deg: f64| -> Pos2 {
        let tx = (alt_m / max_alt_plot).clamp(0.0, 1.0) as f32;
        let ty = (pitch_deg / 90.0).clamp(0.0, 1.0) as f32;
        Pos2::new(
            plot.left() + tx * plot.width(),
            plot.bottom() - ty * plot.height(),
        )
    };

    // Atmosphere layer backdrop bands (Troposphere / Stratosphere / Vacuum)
    if atmo_max > 0.0 {
        let tropo_x = map_pt(atmo_max * 0.28, 0.0).x;
        let strato_x = map_pt(atmo_max, 0.0).x;

        painter.rect_filled(
            Rect::from_min_max(plot.left_top(), Pos2::new(tropo_x, plot.bottom())),
            0.0,
            Color32::from_rgba_unmultiplied(46, 118, 205, 34),
        );
        painter.rect_filled(
            Rect::from_min_max(Pos2::new(tropo_x, plot.top()), Pos2::new(strato_x, plot.bottom())),
            0.0,
            Color32::from_rgba_unmultiplied(74, 152, 232, 18),
        );
        // Atmosphere top divider
        painter.line_segment(
            [Pos2::new(strato_x, plot.top()), Pos2::new(strato_x, plot.bottom())],
            Stroke::new(1.0_f32, Color32::from_rgba_unmultiplied(110, 195, 255, 110)),
        );
        painter.text(
            Pos2::new((plot.left() + tropo_x) * 0.5, plot.bottom() + 2.0),
            Align2::CENTER_TOP,
            "TROPO",
            FontId::monospace(7.5),
            Color32::from_rgba_unmultiplied(125, 175, 230, 170),
        );
        painter.text(
            Pos2::new((tropo_x + strato_x) * 0.5, plot.bottom() + 2.0),
            Align2::CENTER_TOP,
            "STRATO",
            FontId::monospace(7.5),
            Color32::from_rgba_unmultiplied(135, 185, 235, 160),
        );
        painter.text(
            Pos2::new((strato_x + plot.right()) * 0.5, plot.bottom() + 2.0),
            Align2::CENTER_TOP,
            "VAC",
            FontId::monospace(7.5),
            Color32::from_rgba_unmultiplied(160, 176, 204, 160),
        );
    }

    // Horizontal pitch guide lines (90°, 45°, 0°); top 90° tick shifted down/left so it never overlaps header
    for (deg, lbl) in [(90.0, "90°"), (45.0, "45°"), (0.0, "0°")] {
        let y = map_pt(0.0, deg).y;
        painter.line_segment(
            [Pos2::new(plot.left(), y), Pos2::new(plot.right(), y)],
            Stroke::new(0.7_f32, Color32::from_rgba_unmultiplied(90, 112, 145, 55)),
        );
        let tick_pos = if deg >= 89.0 {
            Pos2::new(plot.left() - 5.0, y + 6.0)
        } else {
            Pos2::new(plot.left() - 3.0, y)
        };
        painter.text(
            tick_pos,
            Align2::RIGHT_CENTER,
            lbl,
            FontId::monospace(8.0),
            Color32::from_rgb(138, 156, 182),
        );
    }

    // Ideal gravity-turn target curve (dashed cyan)
    let curve_steps = 36;
    let curve_col = Color32::from_rgb(72, 224, 255);
    for i in 0..curve_steps {
        if i % 2 == 1 {
            continue;
        }
        let a0 = max_alt_plot * (i as f64) / (curve_steps as f64);
        let a1 = max_alt_plot * ((i + 1) as f64) / (curve_steps as f64);
        let p0 = map_pt(a0, recommended_gravity_turn_pitch_deg(a0, atmo_max));
        let p1 = map_pt(a1, recommended_gravity_turn_pitch_deg(a1, atmo_max));
        painter.line_segment([p0, p1], Stroke::new(1.5_f32, curve_col));
    }

    // Vertical guide at current altitude + target dot on curve
    let ship_x_px = map_pt(alt, 0.0).x;
    let target_pt = map_pt(alt, guidance.recommended_pitch_deg);
    let actual_pt = map_pt(alt, guidance.current_pitch_deg);

    painter.line_segment(
        [Pos2::new(ship_x_px, plot.top()), Pos2::new(ship_x_px, plot.bottom())],
        Stroke::new(0.8_f32, Color32::from_rgba_unmultiplied(255, 255, 255, 50)),
    );
    // Error bridge between target and actual pitch
    let err_abs = guidance.pitch_error_deg.abs();
    let dot_col = if err_abs <= 6.0 {
        Color32::from_rgb(86, 245, 145)
    } else if err_abs <= 16.0 {
        Color32::from_rgb(255, 198, 62)
    } else {
        Color32::from_rgb(255, 102, 78)
    };
    painter.line_segment([target_pt, actual_pt], Stroke::new(1.3_f32, dot_col.gamma_multiply(0.8)));
    painter.circle_stroke(target_pt, 3.6, Stroke::new(1.3_f32, curve_col));
    painter.circle_filled(actual_pt, 3.8, dot_col);

    // Header readout inside plot
    painter.text(
        Pos2::new(rect.left() + 6.0, rect.top() + 3.0),
        Align2::LEFT_TOP,
        "GRAVITY TURN PROFILE",
        FontId::monospace(8.5),
        Color32::from_rgb(154, 178, 210),
    );
    painter.text(
        Pos2::new(rect.right() - 6.0, rect.top() + 3.0),
        Align2::RIGHT_TOP,
        format!(
            "PITCH {:.0}° / TGT {:.0}° ({:+.0}°)",
            guidance.current_pitch_deg, guidance.recommended_pitch_deg, guidance.pitch_error_deg
        ),
        FontId::monospace(8.5),
        dot_col,
    );
}

/// Compute a sensible per-body low-orbit target altitude (meters) when switching away from the
/// home launch-site planet (e.g. Selene ~35 km, Glacies ~20 km, Ares ~75 km, Jovian ~250 km).
fn effective_body_target_orbit_alt_m(body: &sim_data::BodyDef, requested_target_m: f64) -> f64 {
    let atmo_max = body.atmosphere.as_ref().map(|a| a.max_altitude_m).unwrap_or(0.0);
    if body.launch_site.is_some() {
        return requested_target_m.max(atmo_max + 20_000.0);
    }
    if atmo_max > 0.0 {
        (atmo_max + (body.radius_m * 0.05).clamp(20_000.0, 80_000.0)).round()
    } else {
        (body.radius_m * 0.18).clamp(15_000.0, 90_000.0).round()
    }
}

fn phase_accent_color(phase: &str) -> Color32 {
    match phase {
        "PRE-LAUNCH" => Color32::from_rgb(165, 194, 232),
        "VERTICAL CLIMB" => Color32::from_rgb(104, 218, 255),
        "GRAVITY TURN" => Color32::from_rgb(86, 235, 200),
        "COAST TO AP" => Color32::from_rgb(255, 204, 72),
        "CIRCULARIZE BURN" => Color32::from_rgb(255, 146, 62),
        "STABLE ORBIT ✓" => Color32::from_rgb(82, 245, 148),
        "REENTRY" => Color32::from_rgb(255, 92, 82),
        _ => Color32::from_rgb(180, 195, 215),
    }
}

fn draw_dashed_circle(
    painter: &egui::Painter,
    center: Pos2,
    radius: f32,
    segments: usize,
    stroke: Stroke,
    clip: Rect,
) {
    if radius < 4.0 || !radius.is_finite() {
        return;
    }
    let bounds = clip.expand(40.0);
    for i in (0..segments).step_by(2) {
        let a0 = (i as f32 / segments as f32) * std::f32::consts::TAU;
        let a1 = ((i + 1) as f32 / segments as f32) * std::f32::consts::TAU;
        let p0 = Pos2::new(center.x + radius * a0.cos(), center.y + radius * a0.sin());
        let p1 = Pos2::new(center.x + radius * a1.cos(), center.y + radius * a1.sin());
        if bounds.contains(p0) || bounds.contains(p1) {
            painter.line_segment([p0, p1], stroke);
        }
    }
}

fn draw_day_hemisphere(
    painter: &egui::Painter,
    center: Pos2,
    radius: f32,
    day_color: Color32,
    clip: Rect,
) {
    if radius < 4.0 || !radius.is_finite() {
        return;
    }
    // Sunlit hemisphere centered around -130° (upper-left in screen space)
    let sun_angle = -130.0_f32.to_radians();
    let steps = 40;
    let mut pts = Vec::with_capacity(steps + 2);
    for i in 0..=steps {
        let frac = (i as f32) / (steps as f32);
        let ang = sun_angle - std::f32::consts::FRAC_PI_2 + std::f32::consts::PI * frac;
        let p = Pos2::new(center.x + radius * ang.cos(), center.y + radius * ang.sin());
        pts.push(p);
    }
    // Skip polygon if completely outside clip
    if pts.iter().any(|p| clip.expand(radius.min(200.0)).contains(*p)) {
        painter.add(Shape::convex_polygon(pts, day_color, Stroke::NONE));
    }
}

fn draw_diamond(painter: &egui::Painter, center: Pos2, r: f32, col: Color32) {
    let pts = vec![
        Pos2::new(center.x, center.y - r),
        Pos2::new(center.x + r, center.y),
        Pos2::new(center.x, center.y + r),
        Pos2::new(center.x - r, center.y),
    ];
    painter.add(Shape::convex_polygon(
        pts,
        col,
        Stroke::new(1.0_f32, Color32::from_rgb(10, 14, 22)),
    ));
}

fn draw_mini_tag(painter: &egui::Painter, clip: Rect, desired_center: Pos2, text: &str, col: Color32) {
    let est_w = (text.len() as f32 * 5.6 + 8.0).clamp(34.0, 112.0);
    let est_h = 13.0;
    let cx = desired_center
        .x
        .clamp(clip.left() + est_w * 0.5 + 3.0, clip.right() - est_w * 0.5 - 3.0);
    let cy = desired_center
        .y
        .clamp(clip.top() + est_h * 0.5 + 14.0, clip.bottom() - est_h * 0.5 - 14.0);
    let pill = Rect::from_center_size(Pos2::new(cx, cy), Vec2::new(est_w, est_h));
    painter.rect_filled(pill, 2.5, Color32::from_rgba_unmultiplied(10, 15, 24, 225));
    painter.rect_stroke(
        pill,
        2.5,
        Stroke::new(0.8_f32, col.gamma_multiply(0.75)),
        StrokeKind::Inside,
    );
    painter.text(
        pill.center(),
        Align2::CENTER_CENTER,
        text,
        FontId::monospace(8.5),
        col,
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use sim_core::KeplerianElements;
    use sim_data::GameCatalog;
    use std::path::PathBuf;

    fn test_world() -> SimWorld {
        let data_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .and_then(|p| p.parent())
            .expect("workspace root")
            .join("data");
        let catalog = GameCatalog::load_from_dir(&data_dir).expect("load catalog");
        let bp = catalog
            .vessels
            .get("orbital_starter")
            .or_else(|| catalog.vessels.values().next())
            .expect("starter blueprint")
            .clone();
        SimWorld::new_on_launchpad(catalog, &bp).expect("spawn on launchpad")
    }

    #[test]
    fn launchpad_guidance_is_prelaunch_and_vertical() {
        let world = test_world();
        let g = compute_ascent_guidance(&world, 135_000.0);

        assert_eq!(g.phase_label, "PRE-LAUNCH");
        assert!(
            (g.recommended_pitch_deg - 90.0).abs() < 1e-3,
            "expected ~90° pitch on launchpad, got {}",
            g.recommended_pitch_deg
        );
        assert!(
            (g.current_pitch_deg - 90.0).abs() < 1.0,
            "expected rocket upright on pad, got {}",
            g.current_pitch_deg
        );
        assert_eq!(g.orbit_progress_pct, 0.0);
        assert!(g.circ_burn_dv_m_s > 1_500.0);
        assert!(!g.action_hint.is_empty());
    }

    #[test]
    fn suborbital_arc_computes_exact_vis_viva_circularization_dv() {
        let mut world = test_world();
        let body = world.body().clone();
        let r_body = body.radius_m;
        let mu = body.mu_m3_s2;

        // Place ship on an elliptical sub-orbital coasting arc right at Apoapsis (135 km),
        // with Periapsis at 0 km (surface grazing) so circularization Δv is exact and analytical.
        let r_ap = r_body + 135_000.0;
        let r_pe = r_body;
        let a = 0.5 * (r_ap + r_pe);
        let v_ap_exact = (mu * (2.0 / r_ap - 1.0 / a)).sqrt();
        let v_circ_exact = (mu / r_ap).sqrt();
        let expected_dv = v_circ_exact - v_ap_exact;

        world.vessel.landed = false;
        world.vessel.pos = DVec3::new(r_ap, 0.0, 0.0);
        world.vessel.vel = DVec3::new(0.0, 0.0, -v_ap_exact); // prograde East at +X
        world.orbit = KeplerianElements::from_state(world.vessel.pos, world.vessel.vel, mu, r_body);

        let g = compute_ascent_guidance(&world, 135_000.0);

        assert!(
            expected_dv > 80.0,
            "sanity check: expected positive circularization dV, got {expected_dv}"
        );
        assert!(
            (g.circ_burn_dv_m_s - expected_dv).abs() < 1.0,
            "vis-viva circ_burn_dv_m_s mismatch: got {:.3}, expected {:.3}",
            g.circ_burn_dv_m_s,
            expected_dv
        );
        assert!(g.circ_burn_duration_s > 0.0);
        assert!((g.burn_start_t_minus_s - g.circ_burn_duration_s * 0.5).abs() < 1e-6);
        assert!(
            g.phase_label == "COAST TO AP" || g.phase_label == "CIRCULARIZE BURN",
            "unexpected phase at high suborbital apoapsis: {}",
            g.phase_label
        );
    }

    #[test]
    fn stable_circular_orbit_reports_achieved_and_low_dv() {
        let mut world = test_world();
        let body = world.body().clone();
        let r_body = body.radius_m;
        let mu = body.mu_m3_s2;

        let r_orb = r_body + 135_000.0;
        let v_circ = (mu / r_orb).sqrt();

        world.vessel.landed = false;
        world.vessel.throttle = 0.0;
        world.vessel.pos = DVec3::new(r_orb, 0.0, 0.0);
        world.vessel.vel = DVec3::new(0.0, 0.0, -v_circ);
        world.orbit = KeplerianElements::from_state(world.vessel.pos, world.vessel.vel, mu, r_body);

        let g = compute_ascent_guidance(&world, 135_000.0);

        assert_eq!(g.phase_label, "STABLE ORBIT ✓");
        assert!(
            g.circ_burn_dv_m_s < 50.0,
            "circular orbit should require < 50 m/s dV, got {}",
            g.circ_burn_dv_m_s
        );
        assert_eq!(g.orbit_progress_pct, 100.0);
        assert!(g.action_hint.contains("ОРБИТА ДОСТИГНУТА"));
    }

    #[test]
    fn gravity_turn_pitch_schedule_matches_ksp_profile() {
        let atmo = 70_000.0;
        let p0 = recommended_gravity_turn_pitch_deg(500.0, atmo);
        let p13 = recommended_gravity_turn_pitch_deg(13_500.0, atmo);
        let p35 = recommended_gravity_turn_pitch_deg(35_000.0, atmo);
        let p70 = recommended_gravity_turn_pitch_deg(70_000.0, atmo);

        assert!((p0 - 90.0).abs() < 1e-6);
        assert!((38.0..=52.0).contains(&p13), "13.5km pitch was {p13}");
        assert!((10.0..=26.0).contains(&p35), "35km pitch was {p35}");
        assert!(p70 <= 1.0, "70km pitch was {p70}");
    }

    #[test]
    fn draw_ascent_helper_2d_renders_without_panic_across_phases() {
        let mut world = test_world();
        let ctx = egui::Context::default();

        // Phase 1: launchpad
        let _ = ctx.run(egui::RawInput::default(), |ctx| {
            egui::CentralPanel::default().show(ctx, |ui| {
                draw_ascent_helper_2d(ui, &world, 135_000.0, 260.0);
            });
        });

        // Phase 2: sub-orbital gravity turn arc with sampled trajectory
        let body = world.body().clone();
        let r_ap = body.radius_m + 135_000.0;
        let r_pe = body.radius_m;
        let a = 0.5 * (r_ap + r_pe);
        let v_ap = (body.mu_m3_s2 * (2.0 / r_ap - 1.0 / a)).sqrt();
        world.vessel.landed = false;
        world.vessel.pos = DVec3::new(r_ap, 0.0, 0.0);
        world.vessel.vel = DVec3::new(0.0, 0.0, -v_ap);
        world.orbit = KeplerianElements::from_state(
            world.vessel.pos,
            world.vessel.vel,
            body.mu_m3_s2,
            body.radius_m,
        );
        world.orbit_points = world.orbit.sample_trajectory(128);

        let _ = ctx.run(egui::RawInput::default(), |ctx| {
            egui::CentralPanel::default().show(ctx, |ui| {
                draw_ascent_helper_2d(ui, &world, 135_000.0, 260.0);
            });
        });

        // Phase 3: stable circular orbit
        let v_circ = (body.mu_m3_s2 / r_ap).sqrt();
        world.vessel.vel = DVec3::new(0.0, 0.0, -v_circ);
        world.orbit = KeplerianElements::from_state(
            world.vessel.pos,
            world.vessel.vel,
            body.mu_m3_s2,
            body.radius_m,
        );
        world.orbit_points = world.orbit.sample_trajectory(128);

        let _ = ctx.run(egui::RawInput::default(), |ctx| {
            egui::CentralPanel::default().show(ctx, |ui| {
                draw_ascent_helper_2d(ui, &world, 135_000.0, 260.0);
            });
        });
    }
}
