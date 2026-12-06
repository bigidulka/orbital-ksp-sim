use crate::ascent_hud::{compute_ascent_guidance, draw_ascent_helper_2d};
use crate::hangar::{CheckSeverity, DetachedSubtree, HangarState, SnapTarget};
use crate::ksp_ui::{
    draw_ksp_altimeter, draw_ksp_staging_column, draw_part_action_window, draw_part_thumbnail,
    draw_vab_bottom_dock, PawAction, StagingAction,
};
use crate::navball::draw_navball_with_guidance;
use crate::renderer::{GlSceneRenderer, PlanetRenderParams};
use crate::scene::{
    build_flight_planet_params, build_flight_scene, build_hangar_scene_v2, build_map_planet_params,
    build_map_scene, project_to_screen, OrbitCamera, SceneGeometry, VabGhostPreview,
};
use eframe::egui;
use egui::{Align2, Color32, CornerRadius, FontId, Pos2, Rect, Sense, Stroke, StrokeKind, Vec2};
use glam::{DVec3, Vec3};
use sim_audio::{AudioEngine, AudioTelemetry, SoundEvent};
use sim_core::{
    analyze_staging, AscentPhase, FlightEventKind, SasMode, SimWorld, StageDeltaV, WarpMode,
};
use sim_data::{GameCatalog, PartCategory};
use std::collections::BTreeSet;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::Instant;

const SYMMETRY_CYCLE: [u8; 6] = [1, 2, 3, 4, 6, 8];
const TARGET_ORBIT_PRESETS_KM: [f64; 4] = [120.0, 135.0, 200.0, 300.0];
const WARP_CHEVRONS: [(usize, &str); 7] = [
    (0, "1×"),
    (1, "2×"),
    (2, "4×"),
    (3, "10×"),
    (4, "50×"),
    (5, "250×"),
    (6, "1000×"),
];

const PANEL_BG: Color32 = Color32::from_rgba_premultiplied(18, 22, 28, 236);
const TILE_BG: Color32 = Color32::from_rgb(30, 36, 46);
const TILE_BG_HOVER: Color32 = Color32::from_rgb(42, 51, 64);
const BEZEL_LIGHT: Color32 = Color32::from_rgb(92, 104, 122);
const BEZEL_DARK: Color32 = Color32::from_rgb(48, 56, 68);
const KSP_ORANGE: Color32 = Color32::from_rgb(226, 118, 28);
const KSP_ORANGE_BRIGHT: Color32 = Color32::from_rgb(248, 146, 46);
const KSP_GREEN: Color32 = Color32::from_rgb(108, 212, 82);
const KSP_AMBER: Color32 = Color32::from_rgb(245, 190, 56);
const KSP_RED: Color32 = Color32::from_rgb(232, 74, 68);
const KSP_CYAN: Color32 = Color32::from_rgb(72, 206, 245);
const TEXT_BRIGHT: Color32 = Color32::from_rgb(236, 241, 248);
const TEXT_MUTED: Color32 = Color32::from_rgb(156, 168, 184);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AppScene {
    Hangar,
    Flight,
    Map,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StartupScene {
    Hangar,
    Pad,
    Liftoff,
    Ascent,
    Orbit,
    Map,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum EngineerTab {
    Checklist,
    Stages,
    Tree,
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

    // KSP 1 VAB direct-manipulation & floating popover state
    dragging_part_id: Option<String>,
    dragging_subtree: Option<DetachedSubtree>,
    current_snap: Option<SnapTarget>,
    hovered_uid: Option<u64>,
    angle_snap: bool,
    show_com: bool,
    show_cop: bool,
    paw_anchor: Option<Pos2>,
    engineer_open: bool,
    engineer_tab: EngineerTab,

    // Flight & Map KSP 1 HUD toggles + mission event log / summary
    flight_paused: bool,
    show_ascent_helper: bool,
    ascent_helper_user_toggled: bool,
    show_telemetry_card: bool,
    show_maneuver_planner: bool,
    show_fleet_docking: bool,
    target_orbit_alt_m: f64,
    last_event_seq: u64,
    mission_summary_open: bool,
    mission_summary_dismissed: bool,
    was_airborne: bool,
    quicksave_path: PathBuf,

    // Real-time procedural DSP audio engine & edge-detection trackers
    audio: AudioEngine,
    audio_volume: f32,
    audio_muted: bool,
    prev_active_engines: usize,
    prev_orbit_achieved: bool,
    prev_stage_count: usize,
}

impl OrbitalSimApp {
    #[allow(dead_code)]
    pub fn new(cc: &eframe::CreationContext<'_>, data_dir: PathBuf) -> Result<Self, String> {
        Self::new_with_startup(cc, data_dir, StartupScene::Hangar)
    }

    pub fn new_with_startup(
        cc: &eframe::CreationContext<'_>,
        data_dir: PathBuf,
        startup: StartupScene,
    ) -> Result<Self, String> {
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

        let mut app = Self {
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
            toast_message: "VAB ready".into(),
            dragging_part_id: None,
            dragging_subtree: None,
            current_snap: None,
            hovered_uid: None,
            angle_snap: true,
            show_com: false,
            show_cop: false,
            paw_anchor: None,
            engineer_open: false,
            engineer_tab: EngineerTab::Checklist,
            flight_paused: false,
            show_ascent_helper: true,
            ascent_helper_user_toggled: false,
            show_telemetry_card: false,
            show_maneuver_planner: false,
            show_fleet_docking: false,
            target_orbit_alt_m: 135_000.0,
            last_event_seq: 0,
            mission_summary_open: false,
            mission_summary_dismissed: false,
            was_airborne: false,
            quicksave_path: sim_core::WorldSnapshot::quicksave_path(&data_dir),
            audio,
            audio_volume: 0.65,
            audio_muted: false,
            prev_active_engines: 0,
            prev_orbit_achieved: false,
            prev_stage_count: 0,
        };

        app.apply_startup_scene(startup)?;
        Ok(app)
    }

    fn apply_startup_scene(&mut self, startup: StartupScene) -> Result<(), String> {
        if startup == StartupScene::Hangar {
            return Ok(());
        }

        // Launch orbital_starter (or first available vessel) cleanly onto the pad
        if self.catalog.vessels.contains_key("orbital_starter") {
            self.hangar.load_preset("orbital_starter", &self.catalog);
        }
        let mut world = SimWorld::new_on_launchpad(self.catalog.clone(), &self.hangar.blueprint)?;
        world.autopilot.target_orbit_alt_m = self.target_orbit_alt_m;
        let body_r = world.body().radius_m;
        self.map_cam = OrbitCamera::map_default(body_r);
        self.flight_cam = OrbitCamera::flight_default();

        let dt = 1.0 / 60.0;
        match startup {
            StartupScene::Hangar => {}
            StartupScene::Pad => {
                world.step_frame(dt);
                self.scene = AppScene::Flight;
                self.toast_message = "On Launchpad — press Space to stage or G for Auto-Orbit".into();
            }
            StartupScene::Liftoff => {
                world.vessel.throttle = 1.0;
                world.trigger_stage();
                // ~1.4s after ignition: rocket lifts ~12 m above the pad amid blazing flame-trench steam & sparks!
                for _ in 0..85 {
                    world.step_physics_tick(dt);
                }
                world.step_frame(dt);
                self.flight_cam.yaw = 0.14;
                self.flight_cam.pitch = 0.20;
                self.flight_cam.distance = 36.0;
                self.flight_cam.target = Vec3::new(0.0, -3.5, 0.0);
                self.scene = AppScene::Flight;
                self.flight_paused = true; // freeze heroic liftoff moment on startup (Space/P/click unpauses)
                self.toast_message = "Liftoff — engines at full thrust! [Paused for inspection]".into();
            }
            StartupScene::Ascent => {
                world.autopilot.enabled = true;
                let mut ticks = 0usize;
                while ticks < 6_000 && world.mission_time_s < 55.0 {
                    world.step_physics_tick(dt);
                    ticks += 1;
                }
                world.step_frame(dt);
                // Frame the pitching booster from a heroic side-aft chase angle over the coastline
                self.flight_cam.yaw = 1.15;
                self.flight_cam.pitch = 0.16;
                self.flight_cam.distance = 22.0;
                self.scene = AppScene::Flight;
                self.toast_message = format!(
                    "Ascent T+{:.0}s · Alt {:.1} km",
                    world.mission_time_s,
                    world.telemetry().altitude_m / 1000.0
                );
            }
            StartupScene::Orbit | StartupScene::Map => {
                world.autopilot.enabled = true;
                let mut ticks = 0usize;
                while ticks < 54_000 {
                    world.step_physics_tick(dt);
                    ticks += 1;
                    if world.autopilot.phase == AscentPhase::OrbitAchieved {
                        break;
                    }
                }
                world.step_frame(dt);
                self.flight_cam.yaw = 0.72;
                self.flight_cam.pitch = 0.42;
                self.flight_cam.distance = 13.5;
                self.scene = if startup == StartupScene::Map {
                    let _ = world.plan_lunar_transfer("selene");
                    self.map_cam.distance = (body_r as f32 / 1000.0) * 32.0;
                    self.show_ascent_helper = false;
                    self.ascent_helper_user_toggled = true;
                    self.show_maneuver_planner = true;
                    AppScene::Map
                } else {
                    AppScene::Flight
                };
                self.toast_message = format!(
                    "Stable Orbit · Ap {:.0} km / Pe {:.0} km",
                    world.orbit.apoapsis_alt_m / 1000.0,
                    world.orbit.periapsis_alt_m / 1000.0
                );
            }
        }

        self.prev_active_engines = world
            .vessel
            .parts
            .iter()
            .filter(|p| p.engine_active && !p.engine_flameout && p.current_throttle > 0.01)
            .count();
        self.prev_stage_count = world.vessel.parts.len();
        self.prev_orbit_achieved = world.autopilot.phase == AscentPhase::OrbitAchieved;
        self.last_event_seq = world.event_seq;
        self.was_airborne = !world.vessel.landed;
        self.mission_summary_open = false;
        self.mission_summary_dismissed = false;
        self.world = Some(world);
        Ok(())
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
                self.toast_message =
                    format!("Reloaded TOML rev {rev} ({n_parts} parts, {n_bodies} bodies)");
                self.hangar.status_message = self.toast_message.clone();
            }
            Err(e) => {
                self.toast_message = format!("TOML reload error: {e}");
                self.hangar.status_message = self.toast_message.clone();
            }
        }
    }

    fn launch_current_vessel(&mut self) {
        if let Some(sub) = self.dragging_subtree.take() {
            self.hangar.cancel_subtree_grab(sub);
        }
        self.dragging_part_id = None;
        self.current_snap = None;
        self.paw_anchor = None;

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
                self.flight_paused = false;
                self.prev_active_engines = 0;
                self.prev_orbit_achieved = false;
                self.prev_stage_count = world.vessel.parts.len();
                self.last_event_seq = world.event_seq;
                self.was_airborne = false;
                self.mission_summary_open = false;
                self.mission_summary_dismissed = false;
                self.world = Some(world);
                self.scene = AppScene::Flight;
                self.audio.trigger(SoundEvent::UiClick);
                self.toast_message = format!(
                    "On Launchpad: {} — Space to stage, Z full throttle, G Auto-Orbit",
                    self.hangar.blueprint.name
                );
            }
            Err(e) => {
                self.hangar.status_message = format!("Launch failed: {e}");
                self.audio.trigger(SoundEvent::WarningBeep);
            }
        }
    }

    fn cycle_symmetry(&mut self, forward: bool) {
        let idx = SYMMETRY_CYCLE
            .iter()
            .position(|&s| s == self.hangar.symmetry_count)
            .unwrap_or(0);
        let len = SYMMETRY_CYCLE.len();
        let next = if forward {
            (idx + 1) % len
        } else {
            (idx + len - 1) % len
        };
        self.hangar.symmetry_count = SYMMETRY_CYCLE[next];
        self.audio.trigger(SoundEvent::UiClick);
    }

    fn reorder_vab_stage(&mut self, stage_idx: u32, delta: i32) {
        let uids: Vec<u64> = self
            .hangar
            .blueprint
            .parts
            .iter()
            .filter(|p| p.stage_index == stage_idx)
            .map(|p| p.uid)
            .collect();
        for uid in uids {
            self.hangar.adjust_part_stage(uid, delta);
        }
        self.audio.trigger(SoundEvent::UiClick);
    }

    fn select_first_part_in_stage(&mut self, stage_idx: u32) {
        if let Some(p) = self
            .hangar
            .blueprint
            .parts
            .iter()
            .find(|p| p.stage_index == stage_idx)
        {
            self.hangar.selected_uid = Some(p.uid);
            self.audio.trigger(SoundEvent::UiClick);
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

        if active_engines > self.prev_active_engines {
            self.audio.trigger(SoundEvent::EngineIgnition);
        } else if active_engines < self.prev_active_engines && world.vessel.throttle > 0.05 {
            self.audio.trigger(SoundEvent::EngineFlameout);
        }
        if part_count < self.prev_stage_count && !world.vessel.destroyed {
            self.audio.trigger(SoundEvent::StageSeparate);
        }
        if orbit_achieved && !self.prev_orbit_achieved {
            self.audio.trigger(SoundEvent::OrbitAchieved);
        }

        // Dispatch discrete physics events (explosions, splashdown, landing gear, structural failure) to DSP audio!
        if world.event_seq > self.last_event_seq {
            let new_count = (world.event_seq - self.last_event_seq) as usize;
            let start = world.events.len().saturating_sub(new_count);
            for ev in &world.events[start..] {
                match ev.kind {
                    FlightEventKind::PartDestroyed
                    | FlightEventKind::VesselDestroyed
                    | FlightEventKind::Impact
                    | FlightEventKind::StructuralFailure => {
                        self.audio.trigger(SoundEvent::Explosion);
                    }
                    FlightEventKind::Splashdown => {
                        self.audio.trigger(SoundEvent::Splashdown);
                    }
                    FlightEventKind::LandingGear => {
                        self.audio.trigger(SoundEvent::LandingGear);
                    }
                    FlightEventKind::Overheat => {
                        self.audio.trigger(SoundEvent::WarningBeep);
                    }
                    FlightEventKind::Touchdown => {
                        self.audio.trigger(SoundEvent::UiClick);
                    }
                    _ => {}
                }
            }
            self.last_event_seq = world.event_seq;
        }

        // Track airborne -> landed/splashed or destroyed transitions to pop up Mission Summary
        if !world.vessel.landed {
            self.was_airborne = true;
        }
        if !self.mission_summary_dismissed
            && (world.vessel.destroyed
                || (self.was_airborne && (world.vessel.landed || world.vessel.splashed)))
        {
            self.mission_summary_open = true;
        }

        self.prev_active_engines = active_engines;
        self.prev_stage_count = part_count;
        self.prev_orbit_achieved = orbit_achieved;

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
        let heat_norm =
            ((world.aero_state.heat_flux_w_m2 - 12_000.0) / 180_000.0).clamp(0.0, 1.0) as f32;
        let rcs_active = if world.last_rcs_activity > 0.02 {
            world.last_rcs_activity as f32
        } else if world.manual_attitude_input.length_squared() > 0.01
            && (world.vessel.rcs_enabled || atmo_density_norm < 0.08)
            && !world.vessel.landed
        {
            0.55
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
            paused: self.flight_paused,
            in_hangar: false,
            master_volume: self.audio_volume,
            muted: self.audio_muted,
        });
    }

    fn handle_keyboard(&mut self, ctx: &egui::Context, dt: f64) {
        if ctx.wants_keyboard_input() {
            return;
        }

        let (
            reload_pressed,
            undo_pressed,
            redo_pressed,
            del_pressed,
            esc_pressed,
            x_pressed,
            c_pressed,
            shift_held,
            toggle_helper,
            toggle_telem,
            toggle_pause,
        ) = ctx.input(|i| {
            let ctrl = i.modifiers.ctrl || i.modifiers.command;
            let shift = i.modifiers.shift;
            (
                !ctrl && i.key_pressed(egui::Key::R),
                ctrl && !shift && i.key_pressed(egui::Key::Z),
                ctrl && (i.key_pressed(egui::Key::Y) || (shift && i.key_pressed(egui::Key::Z))),
                i.key_pressed(egui::Key::Delete) || i.key_pressed(egui::Key::Backspace),
                i.key_pressed(egui::Key::Escape),
                !ctrl && i.key_pressed(egui::Key::X),
                !ctrl && i.key_pressed(egui::Key::C),
                shift,
                !ctrl && i.key_pressed(egui::Key::H),
                !ctrl && i.key_pressed(egui::Key::I),
                !ctrl && i.key_pressed(egui::Key::P),
            )
        });

        if reload_pressed {
            self.hot_reload();
        }

        if self.scene == AppScene::Hangar {
            if esc_pressed {
                if let Some(sub) = self.dragging_subtree.take() {
                    self.hangar.cancel_subtree_grab(sub);
                    self.current_snap = None;
                    self.audio.trigger(SoundEvent::UiClick);
                } else if self.dragging_part_id.is_some() {
                    self.dragging_part_id = None;
                    self.current_snap = None;
                    self.audio.trigger(SoundEvent::UiClick);
                } else if self.paw_anchor.is_some() {
                    self.paw_anchor = None;
                    self.audio.trigger(SoundEvent::UiClick);
                } else if self.engineer_open {
                    self.engineer_open = false;
                    self.audio.trigger(SoundEvent::UiClick);
                }
            }
            if x_pressed {
                self.cycle_symmetry(!shift_held);
            }
            if c_pressed {
                self.angle_snap = !self.angle_snap;
                self.audio.trigger(SoundEvent::UiClick);
            }
            if undo_pressed && self.hangar.can_undo() {
                if let Some(sub) = self.dragging_subtree.take() {
                    self.hangar.cancel_subtree_grab(sub);
                }
                self.hangar.undo();
                self.paw_anchor = None;
                self.audio.trigger(SoundEvent::UiClick);
            } else if redo_pressed && self.hangar.can_redo() {
                self.hangar.redo();
                self.paw_anchor = None;
                self.audio.trigger(SoundEvent::UiClick);
            } else if del_pressed {
                if let Some(sub) = self.dragging_subtree.take() {
                    self.hangar.discard_subtree(sub);
                    self.current_snap = None;
                    self.audio.trigger(SoundEvent::DetachPart);
                } else if self.dragging_part_id.is_none() {
                    let before = self.hangar.blueprint.parts.len();
                    self.hangar.delete_selected_part();
                    if self.hangar.blueprint.parts.len() < before {
                        self.paw_anchor = None;
                        self.audio.trigger(SoundEvent::DetachPart);
                    }
                }
            }
            return;
        }

        // Flight & Map hotkeys
        if toggle_helper {
            self.show_ascent_helper = !self.show_ascent_helper;
            self.ascent_helper_user_toggled = true;
            self.audio.trigger(SoundEvent::UiClick);
        }
        if toggle_telem {
            self.show_telemetry_card = !self.show_telemetry_card;
            self.audio.trigger(SoundEvent::UiClick);
        }
        if toggle_pause {
            self.flight_paused = !self.flight_paused;
            self.audio.trigger(SoundEvent::UiClick);
        }

        // F5 Quicksave / F9 Quickload
        let (f5_pressed, f9_pressed) = ctx.input(|i| {
            (
                i.key_pressed(egui::Key::F5),
                i.key_pressed(egui::Key::F9),
            )
        });
        if f5_pressed {
            if let Some(world) = &mut self.world {
                match world.quicksave_to_path(&self.quicksave_path) {
                    Ok(()) => {
                        world.record_event(
                            FlightEventKind::Stage,
                            format!("Quicksaved (F5) at T+{:.0}s", world.mission_time_s),
                        );
                        self.toast_message = "Quicksaved [F5]".into();
                        self.audio.trigger(SoundEvent::UiClick);
                    }
                    Err(e) => {
                        self.toast_message = format!("Quicksave failed: {e}");
                        self.audio.trigger(SoundEvent::WarningBeep);
                    }
                }
            }
        }
        if f9_pressed {
            match SimWorld::quickload_from_path(self.catalog.clone(), &self.quicksave_path) {
                Ok(restored) => {
                    let body_r = restored.body().radius_m;
                    self.map_cam = OrbitCamera::map_default(body_r);
                    self.last_event_seq = restored.event_seq;
                    self.was_airborne = !restored.vessel.landed;
                    self.mission_summary_open = false;
                    self.mission_summary_dismissed = false;
                    self.world = Some(restored);
                    self.toast_message = "Quickloaded [F9]".into();
                    self.audio.trigger(SoundEvent::UiClick);
                }
                Err(e) => {
                    self.toast_message = format!("Quickload failed: {e}");
                    self.audio.trigger(SoundEvent::WarningBeep);
                }
            }
        }

        if ctx.input(|i| i.key_pressed(egui::Key::M)) {
            self.scene = match self.scene {
                AppScene::Flight => AppScene::Map,
                AppScene::Map => AppScene::Flight,
                AppScene::Hangar => AppScene::Hangar,
            };
            self.audio.trigger(SoundEvent::UiClick);
        }
        if esc_pressed {
            self.scene = AppScene::Hangar;
            self.audio.trigger(SoundEvent::UiClick);
            return;
        }

        let mut staged_now = false;
        let mut ui_clicked = false;
        if let Some(world) = &mut self.world {
            ctx.input(|i| {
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

                if i.key_pressed(egui::Key::Space) {
                    let prev_next = world.vessel.next_stage;
                    world.trigger_stage();
                    if world.vessel.next_stage != prev_next {
                        staged_now = true;
                    }
                }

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
                if i.key_pressed(egui::Key::Num6) && world.maneuver_node.is_some() {
                    world.sas.set_mode(SasMode::Maneuver, nose_w);
                    ui_clicked = true;
                }

                // KSP Action Groups: Alt + 1..9 / 0 triggers ActionGroupBank slots 0..10 cleanly!
                if i.modifiers.alt {
                    let ag_keys = [
                        (egui::Key::Num1, 0usize),
                        (egui::Key::Num2, 1),
                        (egui::Key::Num3, 2),
                        (egui::Key::Num4, 3),
                        (egui::Key::Num5, 4),
                        (egui::Key::Num6, 5),
                        (egui::Key::Num7, 6),
                        (egui::Key::Num8, 7),
                        (egui::Key::Num9, 8),
                        (egui::Key::Num0, 9),
                    ];
                    for (k, slot) in ag_keys {
                        if i.key_pressed(k) && world.trigger_action_group(slot) > 0 {
                            ui_clicked = true;
                        }
                    }
                }

                // 6DOF RCS Linear Translation (H/N forward-aft, J/L left-right, I/K up-down) when RCS is armed!
                let mut rcs_cmd = DVec3::ZERO;
                if world.vessel.rcs_enabled {
                    if i.key_down(egui::Key::H) {
                        rcs_cmd.y += 1.0;
                    }
                    if i.key_down(egui::Key::N) {
                        rcs_cmd.y -= 1.0;
                    }
                    if i.key_down(egui::Key::J) {
                        rcs_cmd.x -= 1.0;
                    }
                    if i.key_down(egui::Key::L) {
                        rcs_cmd.x += 1.0;
                    }
                    if i.key_down(egui::Key::I) {
                        rcs_cmd.z += 1.0;
                    }
                    if i.key_down(egui::Key::K) {
                        rcs_cmd.z -= 1.0;
                    }
                }
                world.manual_rcs_translation = rcs_cmd;

                if i.key_pressed(egui::Key::G) {
                    world.autopilot.enabled = !world.autopilot.enabled;
                    world.autopilot.target_orbit_alt_m = self.target_orbit_alt_m;
                    if world.autopilot.enabled && world.vessel.landed {
                        world.autopilot.reset();
                    }
                    ui_clicked = true;
                }

                if i.key_pressed(egui::Key::U) {
                    world.toggle_rcs();
                    ui_clicked = true;
                }
                if i.key_pressed(egui::Key::L) && !world.vessel.rcs_enabled {
                    world.toggle_landing_legs();
                    ui_clicked = true;
                }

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
            self.audio.trigger(SoundEvent::UiClick);
        }
    }

    // =========================================================================
    // Compact KSP 1 Top Bar (~36 px)
    // =========================================================================

    fn draw_top_bar(&mut self, ctx: &egui::Context) {
        let frame = egui::Frame::new()
            .fill(Color32::from_rgb(20, 24, 31))
            .stroke(Stroke::new(1.0_f32, BEZEL_DARK))
            .inner_margin(egui::Margin::symmetric(8, 3));

        egui::TopBottomPanel::top("ksp_top_bar")
            .exact_height(36.0)
            .frame(frame)
            .show(ctx, |ui| {
                ui.horizontal_centered(|ui| {
                    ui.spacing_mut().item_spacing = Vec2::new(5.0, 0.0);

                    // Scene tabs: VAB | Flight | Map
                    if ui
                        .selectable_label(self.scene == AppScene::Hangar, "VAB")
                        .clicked()
                    {
                        self.scene = AppScene::Hangar;
                        self.audio.trigger(SoundEvent::UiClick);
                    }
                    let has_world = self.world.is_some();
                    if ui
                        .add_enabled(
                            has_world,
                            egui::SelectableLabel::new(self.scene == AppScene::Flight, "Flight"),
                        )
                        .clicked()
                    {
                        self.scene = AppScene::Flight;
                        self.audio.trigger(SoundEvent::UiClick);
                    }
                    if ui
                        .add_enabled(
                            has_world,
                            egui::SelectableLabel::new(self.scene == AppScene::Map, "Map"),
                        )
                        .clicked()
                    {
                        self.scene = AppScene::Map;
                        self.audio.trigger(SoundEvent::UiClick);
                    }

                    ui.separator();

                    // Vessel name inline input + Presets dropdown + compact VAB toolbar
                    if self.scene == AppScene::Hangar {
                        ui.add(
                            egui::TextEdit::singleline(&mut self.hangar.blueprint.name)
                                .desired_width(152.0)
                                .hint_text("Vessel Name"),
                        );

                        // Preset dropdown (all 5 presets)
                        let current_preset_label = self
                            .catalog
                            .vessels
                            .iter()
                            .find(|(_, bp)| bp.name == self.hangar.blueprint.name)
                            .map(|(k, _)| k.as_str())
                            .unwrap_or("Presets");
                        let mut preset_to_load: Option<String> = None;
                        egui::ComboBox::from_id_salt("vab_presets_combo")
                            .selected_text(current_preset_label)
                            .width(142.0)
                            .show_ui(ui, |ui| {
                                for (key, bp) in &self.catalog.vessels {
                                    let selected = self.hangar.blueprint.name == bp.name;
                                    if ui
                                        .selectable_label(selected, key)
                                        .on_hover_text(&bp.description)
                                        .clicked()
                                    {
                                        preset_to_load = Some(key.clone());
                                    }
                                }
                            });
                        if let Some(k) = preset_to_load {
                            self.hangar.load_preset(&k, &self.catalog);
                            self.hangar.save_slug = k;
                            self.dragging_part_id = None;
                            self.current_snap = None;
                            self.paw_anchor = None;
                            self.audio.trigger(SoundEvent::UiClick);
                        }

                        if ui.small_button("New").on_hover_text("Start blank rocket").clicked() {
                            self.hangar.new_blank(&self.catalog);
                            self.dragging_part_id = None;
                            self.current_snap = None;
                            self.paw_anchor = None;
                            self.audio.trigger(SoundEvent::UiClick);
                        }
                        if ui
                            .small_button("Save")
                            .on_hover_text("Save blueprint TOML to data/vessels/")
                            .clicked()
                        {
                            let slug: String = self
                                .hangar
                                .blueprint
                                .name
                                .chars()
                                .map(|c| {
                                    if c.is_ascii_alphanumeric() {
                                        c.to_ascii_lowercase()
                                    } else {
                                        '_'
                                    }
                                })
                                .collect();
                            let slug = slug.trim_matches('_').to_string();
                            if !slug.is_empty() {
                                self.hangar.save_slug = slug;
                            }
                            if self.hangar.save_current(&self.catalog).is_ok() {
                                self.hot_reload();
                            } else {
                                self.audio.trigger(SoundEvent::WarningBeep);
                            }
                        }
                        if ui
                            .add_enabled(self.hangar.can_undo(), egui::Button::new("Undo").small())
                            .on_hover_text("Undo (Ctrl+Z)")
                            .clicked()
                        {
                            self.hangar.undo();
                            self.paw_anchor = None;
                            self.audio.trigger(SoundEvent::UiClick);
                        }
                        if ui
                            .add_enabled(self.hangar.can_redo(), egui::Button::new("Redo").small())
                            .on_hover_text("Redo (Ctrl+Y)")
                            .clicked()
                        {
                            self.hangar.redo();
                            self.paw_anchor = None;
                            self.audio.trigger(SoundEvent::UiClick);
                        }
                        if ui
                            .small_button("↻ [R]")
                            .on_hover_text("Hot-Reload TOML catalog")
                            .clicked()
                        {
                            self.hot_reload();
                        }
                    } else if let Some(world) = &self.world {
                        ui.label(
                            egui::RichText::new(&world.vessel.name)
                                .strong()
                                .color(TEXT_BRIGHT),
                        );
                        if ui
                            .small_button("↻ [R]")
                            .on_hover_text("Hot-Reload TOML catalog")
                            .clicked()
                        {
                            self.hot_reload();
                        }
                    }

                    // Right side: prominent green LAUNCH (in VAB) + FPS pill + Volume/Mute
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        ui.spacing_mut().item_spacing = Vec2::new(6.0, 0.0);

                        if self.scene == AppScene::Hangar {
                            let launch_btn = egui::Button::new(
                                egui::RichText::new("LAUNCH")
                                    .strong()
                                    .size(12.5)
                                    .color(Color32::from_rgb(14, 24, 16)),
                            )
                            .fill(KSP_GREEN)
                            .corner_radius(CornerRadius::same(4))
                            .min_size(Vec2::new(84.0, 24.0));
                            if ui.add(launch_btn).clicked() {
                                self.launch_current_vessel();
                            }
                        }

                        // Compact FPS pill
                        let sim_us = self.world.as_ref().map(|w| w.last_step_us).unwrap_or(0.0);
                        let fps_txt = if self.scene == AppScene::Hangar {
                            format!("{:3.0} FPS", self.fps_smooth)
                        } else {
                            format!("{:3.0} FPS · {:3.0}µs", self.fps_smooth, sim_us)
                        };
                        egui::Frame::new()
                            .fill(TILE_BG)
                            .stroke(Stroke::new(1.0_f32, BEZEL_DARK))
                            .corner_radius(CornerRadius::same(4))
                            .inner_margin(egui::Margin::symmetric(6, 2))
                            .show(ui, |ui| {
                                ui.label(
                                    egui::RichText::new(fps_txt)
                                        .monospace()
                                        .size(10.0)
                                        .color(KSP_CYAN),
                                );
                            });

                        // Volume slider + mute toggle
                        ui.scope(|ui| {
                            ui.style_mut().spacing.slider_width = 58.0;
                            ui.add(
                                egui::Slider::new(&mut self.audio_volume, 0.0..=1.0)
                                    .show_value(false),
                            )
                            .on_hover_text(format!(
                                "Volume {:.0}% ({})",
                                self.audio_volume * 100.0,
                                if self.audio.is_hardware_active() {
                                    "Live DSP"
                                } else {
                                    "Silent"
                                }
                            ));
                        });
                        let mute_icon = if self.audio_muted || self.audio_volume <= 0.001 {
                            "🔇"
                        } else {
                            "🔊"
                        };
                        if ui
                            .small_button(mute_icon)
                            .on_hover_text("Toggle Mute")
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

    // =========================================================================
    // KSP 1 Hangar / VAB UI (~78-82% pure 3D sunlit hangar!)
    // =========================================================================

    fn draw_vab_left_palette(&mut self, ctx: &egui::Context) {
        let panel_frame = egui::Frame::new()
            .fill(PANEL_BG)
            .stroke(Stroke::new(1.0_f32, BEZEL_DARK))
            .inner_margin(egui::Margin::same(5));

        egui::SidePanel::left("ksp_vab_palette")
            .exact_width(238.0)
            .resizable(false)
            .frame(panel_frame)
            .show(ctx, |ui| {
                // Search bar at top
                ui.horizontal(|ui| {
                    ui.add(
                        egui::TextEdit::singleline(&mut self.hangar.search_query)
                            .desired_width(198.0)
                            .hint_text("Search parts..."),
                    );
                    if !self.hangar.search_query.is_empty() && ui.small_button("×").clicked() {
                        self.hangar.search_query.clear();
                    }
                });
                ui.add_space(4.0);

                let filtered_ids: Vec<String> = self
                    .hangar
                    .filtered_catalog_parts(&self.catalog)
                    .into_iter()
                    .map(|p| p.id.clone())
                    .collect();

                let mut picked_part: Option<String> = None;

                ui.horizontal_top(|ui| {
                    ui.spacing_mut().item_spacing = Vec2::new(4.0, 0.0);

                    // Left narrow 34 px vertical category icon strip
                    ui.vertical(|ui| {
                        ui.set_width(34.0);
                        ui.spacing_mut().item_spacing = Vec2::new(0.0, 4.0);
                        for cat in PartCategory::ALL {
                            let active = self.hangar.search_query.trim().is_empty()
                                && self.hangar.selected_category == cat;
                            if draw_category_icon_button(ui, cat, active).clicked() {
                                self.hangar.selected_category = cat;
                                self.hangar.search_query.clear();
                                self.audio.trigger(SoundEvent::UiClick);
                            }
                        }
                    });

                    // Right 3-column grid of 60x60 vector silhouette part tiles
                    ui.vertical(|ui| {
                        ui.set_width(188.0);
                        egui::ScrollArea::vertical()
                            .id_salt("ksp_vab_tile_grid")
                            .auto_shrink([false, false])
                            .show(ui, |ui| {
                                if filtered_ids.is_empty() {
                                    ui.label(
                                        egui::RichText::new("No matching parts")
                                            .small()
                                            .color(TEXT_MUTED),
                                    );
                                    return;
                                }
                                ui.spacing_mut().item_spacing = Vec2::new(4.0, 4.0);
                                for row in filtered_ids.chunks(3) {
                                    ui.horizontal(|ui| {
                                        ui.spacing_mut().item_spacing = Vec2::new(4.0, 0.0);
                                        for pid in row {
                                            if let Some(def) = self.catalog.part(pid) {
                                                let is_holding = self
                                                    .dragging_part_id
                                                    .as_deref()
                                                    == Some(pid.as_str());
                                                if draw_part_thumbnail(ui, def, 58.0, is_holding)
                                                    .clicked()
                                                {
                                                    picked_part = Some(pid.clone());
                                                }
                                            }
                                        }
                                    });
                                }
                            });
                    });
                });

                if let Some(pid) = picked_part {
                    if self.dragging_part_id.as_deref() == Some(pid.as_str()) {
                        self.dragging_part_id = None;
                        self.current_snap = None;
                    } else {
                        self.dragging_part_id = Some(pid);
                        self.current_snap = None;
                        self.paw_anchor = None;
                    }
                    self.audio.trigger(SoundEvent::UiClick);
                }
            });
    }

    fn draw_vab_overlays(&mut self, ctx: &egui::Context, viewport_rect: Rect) {
        let g_surf = self
            .catalog
            .body(&self.hangar.blueprint.target_body_id)
            .or_else(|| self.catalog.home_body())
            .map(|b| b.surface_gravity_m_s2())
            .unwrap_or(9.81);
        let dv = analyze_staging(&self.hangar.blueprint, &self.catalog, g_surf);
        let checks = self.hangar.run_engineering_checks(&self.catalog);
        let err_count = checks
            .iter()
            .filter(|c| c.severity == CheckSeverity::Error)
            .count();
        let warn_count = checks
            .iter()
            .filter(|c| c.severity == CheckSeverity::Warn)
            .count();
        let pad_twr = dv.stages.first().map(|s| s.twr_sl).unwrap_or(0.0);
        let wet_mass_t = dv.total_wet_mass_kg / 1000.0;

        // Build complete stage list including non-propulsion stages (e.g. Stage 0 parachute/pod)
        let display_stages = build_display_stages(&self.hangar.blueprint.parts, &dv.stages);
        let top_active_stage = self.hangar.blueprint.max_stage();

        // 1. Right Edge: Slim KSP 1 Orange Staging Column (~118 px) + compact "Auto" button
        let mut staging_action: Option<StagingAction> = None;
        let mut auto_stage_clicked = false;
        egui::Area::new(egui::Id::new("ksp_vab_staging_col"))
            .anchor(Align2::RIGHT_TOP, Vec2::new(-8.0, 44.0))
            .show(ctx, |ui| {
                ui.vertical(|ui| {
                    ui.set_width(118.0);
                    ui.spacing_mut().item_spacing = Vec2::new(0.0, 4.0);
                    ui.horizontal(|ui| {
                        ui.label(
                            egui::RichText::new("STAGING")
                                .monospace()
                                .strong()
                                .size(10.0)
                                .color(KSP_ORANGE_BRIGHT),
                        );
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if ui
                                .small_button("Auto")
                                .on_hover_text("Auto-assign KSP staging across decouplers & boosters")
                                .clicked()
                            {
                                auto_stage_clicked = true;
                            }
                        });
                    });
                    egui::ScrollArea::vertical()
                        .id_salt("vab_stage_scroll")
                        .max_height((viewport_rect.height() - 40.0).max(160.0))
                        .show(ui, |ui| {
                            staging_action = draw_ksp_staging_column(
                                ui,
                                &display_stages,
                                top_active_stage,
                                1.0,
                                true,
                            );
                        });
                });
            });

        if auto_stage_clicked {
            self.hangar.auto_stage(&self.catalog);
            self.audio.trigger(SoundEvent::UiClick);
        }
        if let Some(act) = staging_action {
            match act {
                StagingAction::MoveUp(s) => {
                    if s > 0 {
                        self.reorder_vab_stage(s, -1);
                    }
                }
                StagingAction::MoveDown(s) => {
                    self.reorder_vab_stage(s, 1);
                }
                StagingAction::SelectStage(s) => {
                    self.select_first_part_in_stage(s);
                }
                StagingAction::TriggerStage => {}
            }
        }

        // 2. Bottom-Left Dock floating cleanly over the 3D viewport (to the right of the left palette)
        let dock_pos = Pos2::new(viewport_rect.left() + 10.0, (viewport_rect.bottom() - 52.0).max(48.0));
        egui::Area::new(egui::Id::new("ksp_vab_bottom_dock"))
            .fixed_pos(dock_pos)
            .show(ctx, |ui| {
                let prev_sym = self.hangar.symmetry_count;
                let prev_snap = self.angle_snap;
                let prev_com = self.show_com;
                let prev_cop = self.show_cop;
                let prev_eng = self.engineer_open;
                draw_vab_bottom_dock(
                    ui,
                    &mut self.hangar.symmetry_count,
                    &mut self.angle_snap,
                    &mut self.show_com,
                    &mut self.show_cop,
                    dv.total_dv_vac_m_s,
                    pad_twr,
                    wet_mass_t,
                    err_count,
                    warn_count,
                    &mut self.engineer_open,
                );
                if self.hangar.symmetry_count != prev_sym
                    || self.angle_snap != prev_snap
                    || self.show_com != prev_com
                    || self.show_cop != prev_cop
                    || self.engineer_open != prev_eng
                {
                    self.hangar.show_com_cop = self.show_com || self.show_cop;
                    self.audio.trigger(SoundEvent::UiClick);
                }
            });

        // 3. Floating Engineer's Report popover (hidden by default; opens when badge is clicked!)
        if self.engineer_open {
            let pop_w = 320.0;
            let pop_h = 310.0;
            let pop_pos = Pos2::new(
                (viewport_rect.left() + 10.0)
                    .min((viewport_rect.right() - pop_w - 134.0).max(viewport_rect.left() + 10.0)),
                (dock_pos.y - pop_h - 8.0).max(44.0),
            );
            egui::Area::new(egui::Id::new("ksp_vab_engineer_popover"))
                .fixed_pos(pop_pos)
                .order(egui::Order::Foreground)
                .show(ctx, |ui| {
                    egui::Frame::new()
                        .fill(PANEL_BG)
                        .stroke(Stroke::new(1.2_f32, BEZEL_LIGHT))
                        .corner_radius(CornerRadius::same(7))
                        .inner_margin(egui::Margin::same(8))
                        .show(ui, |ui| {
                            ui.set_width(pop_w - 16.0);
                            ui.horizontal(|ui| {
                                ui.strong(
                                    egui::RichText::new("Engineer's Report")
                                        .color(KSP_ORANGE_BRIGHT),
                                );
                                ui.separator();
                                ui.selectable_value(
                                    &mut self.engineer_tab,
                                    EngineerTab::Checklist,
                                    "Checks",
                                );
                                ui.selectable_value(
                                    &mut self.engineer_tab,
                                    EngineerTab::Stages,
                                    "Stages",
                                );
                                ui.selectable_value(
                                    &mut self.engineer_tab,
                                    EngineerTab::Tree,
                                    "Tree",
                                );
                                ui.with_layout(
                                    egui::Layout::right_to_left(egui::Align::Center),
                                    |ui| {
                                        if ui.small_button("×").clicked() {
                                            self.engineer_open = false;
                                        }
                                    },
                                );
                            });
                            ui.separator();

                            egui::ScrollArea::vertical()
                                .id_salt("vab_eng_popover_scroll")
                                .max_height(pop_h - 54.0)
                                .show(ui, |ui| match self.engineer_tab {
                                    EngineerTab::Checklist => {
                                        for chk in &checks {
                                            let (badge, col) = match chk.severity {
                                                CheckSeverity::Ok => ("OK  ", KSP_GREEN),
                                                CheckSeverity::Info => ("INFO", KSP_CYAN),
                                                CheckSeverity::Warn => ("WARN", KSP_AMBER),
                                                CheckSeverity::Error => ("ERR ", KSP_RED),
                                            };
                                            ui.horizontal_wrapped(|ui| {
                                                ui.monospace(
                                                    egui::RichText::new(badge)
                                                        .strong()
                                                        .color(col),
                                                );
                                                ui.label(
                                                    egui::RichText::new(&chk.title)
                                                        .small()
                                                        .color(TEXT_BRIGHT),
                                                )
                                                .on_hover_text(&chk.detail);
                                            });
                                        }
                                    }
                                    EngineerTab::Stages => {
                                        ui.monospace(format!(
                                            "Vac Δv: {:6.0} m/s  |  SL Δv: {:6.0} m/s\nWet: {:6.2} t | Dry: {:5.2} t | Prop: {:5.2} t",
                                            dv.total_dv_vac_m_s,
                                            dv.total_dv_sl_m_s,
                                            dv.total_wet_mass_kg / 1000.0,
                                            dv.total_dry_mass_kg / 1000.0,
                                            dv.total_propellant_kg / 1000.0,
                                        ));
                                        ui.separator();
                                        ui.monospace(
                                            egui::RichText::new("STG  Δv(vac)  TWR(SL/V)   BURN")
                                                .small()
                                                .color(TEXT_MUTED),
                                        );
                                        for st in &dv.stages {
                                            let col = if st.twr_sl >= 1.15 {
                                                KSP_GREEN
                                            } else if st.twr_vac >= 0.65 {
                                                KSP_AMBER
                                            } else {
                                                KSP_RED
                                            };
                                            ui.label(
                                                egui::RichText::new(format!(
                                                    "S{:<2} {:6.0}m/s {:4.2}/{:4.2} {:5.0}s",
                                                    st.stage_index,
                                                    st.dv_vac_m_s,
                                                    st.twr_sl,
                                                    st.twr_vac,
                                                    st.burn_time_s
                                                ))
                                                .monospace()
                                                .small()
                                                .color(col),
                                            );
                                        }
                                    }
                                    EngineerTab::Tree => {
                                        let tree = self.hangar.part_tree_order();
                                        let mut select_uid = None;
                                        for (uid, depth) in tree {
                                            if let Some(inst) = self
                                                .hangar
                                                .blueprint
                                                .parts
                                                .iter()
                                                .find(|p| p.uid == uid)
                                            {
                                                let name = self
                                                    .catalog
                                                    .part(&inst.part_id)
                                                    .map(|d| d.name.as_str())
                                                    .unwrap_or(&inst.part_id);
                                                let indent = "  ".repeat(depth.min(6));
                                                let sym = if inst.symmetry_count > 1 {
                                                    format!(" ({}×)", inst.symmetry_count)
                                                } else {
                                                    String::new()
                                                };
                                                let selected = self.hangar.selected_uid == Some(uid);
                                                if ui
                                                    .selectable_label(
                                                        selected,
                                                        format!(
                                                            "{indent}#{uid} {name}{sym} [S{}]",
                                                            inst.stage_index
                                                        ),
                                                    )
                                                    .clicked()
                                                {
                                                    select_uid = Some(uid);
                                                }
                                            }
                                        }
                                        if let Some(u) = select_uid {
                                            self.hangar.selected_uid = Some(u);
                                            self.audio.trigger(SoundEvent::UiClick);
                                        }
                                    }
                                });
                        });
                });
        }

        // 4. Non-intrusive top-center placement hint pill while holding a new part OR detached subtree
        let held_label: Option<(String, bool)> = if let Some(ref sub) = self.dragging_subtree {
            let name = self
                .catalog
                .part(&sub.root_part_id)
                .map(|d| d.name.as_str())
                .unwrap_or(sub.root_part_id.as_str());
            Some((format!("Moving Subtree: {name} ({} parts)", sub.parts.len()), true))
        } else if let Some(ref pid) = self.dragging_part_id {
            let name = self
                .catalog
                .part(pid)
                .map(|d| d.name.as_str())
                .unwrap_or(pid.as_str());
            Some((format!("Placing: {name}"), false))
        } else {
            None
        };

        if let Some((prefix, is_subtree)) = held_label {
            let snap_status = match &self.current_snap {
                Some(s) if s.is_stack_node => "SNAP: Stack Node",
                Some(s) => {
                    if s.symmetry_count > 1 {
                        "SNAP: Radial Surface"
                    } else {
                        "SNAP: Surface"
                    }
                }
                None => "Aim at green node or hull",
            };
            let tail = if is_subtree {
                "[Click] Re-attach · [Del] Discard · [RMB/Esc] Cancel"
            } else {
                "[Click] Place · [X] Sym · [C] Snap · [RMB/Esc] Cancel"
            };
            let hint_text = format!(
                "{prefix} · {snap_status} · Sym {}× · Snap {} · {tail}",
                self.hangar.symmetry_count,
                if self.angle_snap { "ON" } else { "FREE" },
            );
            let center_x = viewport_rect.center().x;
            egui::Area::new(egui::Id::new("ksp_vab_placing_hint"))
                .fixed_pos(Pos2::new((center_x - 300.0).max(viewport_rect.left() + 8.0), 44.0))
                .interactable(false)
                .show(ctx, |ui| {
                    let accent = if self.current_snap.is_some() {
                        KSP_GREEN
                    } else {
                        KSP_AMBER
                    };
                    egui::Frame::new()
                        .fill(Color32::from_rgba_unmultiplied(16, 20, 28, 224))
                        .stroke(Stroke::new(1.2_f32, accent))
                        .corner_radius(CornerRadius::same(12))
                        .inner_margin(egui::Margin::symmetric(12, 4))
                        .show(ui, |ui| {
                            ui.label(
                                egui::RichText::new(hint_text)
                                    .monospace()
                                    .size(11.0)
                                    .color(TEXT_BRIGHT),
                            );
                        });
                });
        }

        // 5. Right-Click Floating Part Action Window (PAW)
        if let Some(anchor) = self.paw_anchor {
            match draw_part_action_window(ctx, anchor, &mut self.hangar, &self.catalog) {
                PawAction::None => {}
                PawAction::Changed | PawAction::Duplicated => {
                    self.audio.trigger(SoundEvent::UiClick);
                }
                PawAction::GrabSubtree => {
                    if let Some(sel_uid) = self.hangar.selected_uid {
                        if let Some(sub) = self.hangar.grab_subtree(sel_uid, &self.catalog) {
                            self.dragging_part_id = None;
                            self.dragging_subtree = Some(sub);
                            self.current_snap = None;
                            self.paw_anchor = None;
                            self.audio.trigger(SoundEvent::DetachPart);
                        }
                    }
                }
                PawAction::Deleted => {
                    self.paw_anchor = None;
                    self.audio.trigger(SoundEvent::DetachPart);
                }
                PawAction::Closed => {
                    self.paw_anchor = None;
                    self.audio.trigger(SoundEvent::UiClick);
                }
            }
        }
    }

    // =========================================================================
    // Clean KSP 1 Flight & Map HUD (85%+ open sky & planet!)
    // =========================================================================

    fn draw_flight_hud(&mut self, ctx: &egui::Context, viewport_rect: Rect, map_vp: glam::Mat4) {
        // Default 2D Ascent Helper ON when width >= 1180 unless user explicitly toggled it
        if !self.ascent_helper_user_toggled {
            self.show_ascent_helper = viewport_rect.width() >= 1180.0;
        }

        let Some(world) = &mut self.world else {
            return;
        };
        world.autopilot.target_orbit_alt_m = self.target_orbit_alt_m;
        let telem = world.telemetry();
        let guidance = compute_ascent_guidance(world, self.target_orbit_alt_m);
        let atmo_max = world
            .body()
            .atmosphere
            .as_ref()
            .map(|a| a.max_altitude_m)
            .unwrap_or(0.0);

        let mut staged_now = false;
        let mut ui_clicked = false;
        let mut revert_to_pad = false;
        let mut go_to_vab = false;
        let mut toggle_map = false;

        // 1. Top-Center: Iconic KSP 1 Mechanical Altimeter + Atmosphere Strip + V/S Analog Dial
        egui::Area::new(egui::Id::new("ksp_flight_altimeter"))
            .anchor(Align2::CENTER_TOP, Vec2::new(0.0, 42.0))
            .show(ctx, |ui| {
                draw_ksp_altimeter(ui, &telem, atmo_max);
            });

        // 2. Top-Left: Compact MET + Clickable Warp Chevrons + Pause Pill
        let can_rails = world.can_on_rails_warp();
        let cur_warp_idx = world.warp_index;
        let warp_mode = world.effective_warp_mode();
        let met_s = telem.mission_time_s.max(0.0) as u64;
        let hrs = met_s / 3600;
        let mins = (met_s % 3600) / 60;
        let secs = met_s % 60;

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
                            ui.label(
                                egui::RichText::new(format!("T+{hrs:02}:{mins:02}:{secs:02}"))
                                    .monospace()
                                    .strong()
                                    .size(11.5)
                                    .color(KSP_GREEN),
                            );
                            ui.separator();

                            let pause_lbl = if self.flight_paused { "▶" } else { "⏸" };
                            if ui
                                .selectable_label(self.flight_paused, pause_lbl)
                                .on_hover_text("Pause / Resume [P]")
                                .clicked()
                            {
                                self.flight_paused = !self.flight_paused;
                                ui_clicked = true;
                            }

                            for &(idx, lbl) in &WARP_CHEVRONS {
                                let allowed = idx <= 2 || can_rails;
                                let active = cur_warp_idx == idx;
                                let active_col = if active {
                                    if warp_mode == WarpMode::OnRails {
                                        KSP_CYAN
                                    } else {
                                        KSP_GREEN
                                    }
                                } else {
                                    TEXT_MUTED
                                };
                                let btn = egui::Button::new(
                                    egui::RichText::new(lbl)
                                        .monospace()
                                        .size(9.5)
                                        .color(if allowed { active_col } else { BEZEL_DARK }),
                                )
                                .fill(if active {
                                    Color32::from_rgb(36, 48, 62)
                                } else {
                                    Color32::TRANSPARENT
                                })
                                .min_size(Vec2::new(22.0, 18.0));

                                if ui.add_enabled(allowed, btn).clicked() {
                                    world.warp_index = idx;
                                    ui_clicked = true;
                                }
                            }
                        });
                    });
            });

        // 3. Left Edge: Slim Orange-Tabbed KSP 1 Staging Column (~86 px)
        let g_surf = world.body().surface_gravity_m_s2();
        let flight_dv = analyze_staging(&self.hangar.blueprint, &self.catalog, g_surf);
        let remaining_stages = build_flight_stages(&world.vessel.parts, &flight_dv.stages);
        let next_stage = world.vessel.next_stage.unwrap_or(0);

        let mut flight_stage_action: Option<StagingAction> = None;
        egui::Area::new(egui::Id::new("ksp_flight_staging"))
            .anchor(Align2::LEFT_TOP, Vec2::new(8.0, 82.0))
            .show(ctx, |ui| {
                egui::ScrollArea::vertical()
                    .id_salt("flight_stage_scroll")
                    .max_height((viewport_rect.height() - 160.0).max(160.0))
                    .show(ui, |ui| {
                        flight_stage_action = draw_ksp_staging_column(
                            ui,
                            &remaining_stages,
                            next_stage,
                            telem.active_stage_fuel_frac,
                            false,
                        );
                    });
            });
        if matches!(flight_stage_action, Some(StagingAction::TriggerStage)) {
            let prev_next = world.vessel.next_stage;
            world.trigger_stage();
            if world.vessel.next_stage != prev_next {
                staged_now = true;
            }
        }

        // 4. Top-Right Slim Vertical KSP 1 App Toolbar (36x36 icon strip!)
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
                            if draw_toolbar_icon(
                                ui,
                                "2D",
                                self.show_ascent_helper,
                                KSP_CYAN,
                                "2D Orbit Helper [H]",
                            )
                            .clicked()
                            {
                                self.show_ascent_helper = !self.show_ascent_helper;
                                self.ascent_helper_user_toggled = true;
                                ui_clicked = true;
                            }
                            if draw_toolbar_icon(
                                ui,
                                "TEL",
                                self.show_telemetry_card,
                                KSP_AMBER,
                                "Telemetry Readout [I]",
                            )
                            .clicked()
                            {
                                self.show_telemetry_card = !self.show_telemetry_card;
                                ui_clicked = true;
                            }
                            if draw_toolbar_icon(
                                ui,
                                "MAP",
                                self.scene == AppScene::Map,
                                KSP_GREEN,
                                "3D Orbital Map [M]",
                            )
                            .clicked()
                            {
                                toggle_map = true;
                            }
                            if draw_toolbar_icon(
                                ui,
                                "MNV",
                                self.show_maneuver_planner || world.maneuver_node.is_some(),
                                Color32::from_rgb(122, 162, 255),
                                "Maneuver Node & Selene Transfer Planner",
                            )
                            .clicked()
                            {
                                self.show_maneuver_planner = !self.show_maneuver_planner;
                                ui_clicked = true;
                            }
                            if draw_toolbar_icon(
                                ui,
                                "RCS",
                                telem.rcs_enabled,
                                KSP_CYAN,
                                "Toggle 6DOF RCS Thrusters [U] (H/N/I/J/K/L translation)",
                            )
                            .clicked()
                            {
                                world.toggle_rcs();
                                ui_clicked = true;
                            }
                            if draw_toolbar_icon(
                                ui,
                                "SOL",
                                world.solar_deployed,
                                KSP_AMBER,
                                "Deploy / Retract Solar Arrays (charges EC in sunlight, zero in eclipse)",
                            )
                            .clicked()
                            {
                                world.toggle_solar_panels();
                                ui_clicked = true;
                            }
                            if draw_toolbar_icon(
                                ui,
                                "DCK",
                                self.show_fleet_docking || telem.tracked_vessel_count > 1,
                                KSP_GREEN,
                                "Fleet, Rendezvous & Docking Control",
                            )
                            .clicked()
                            {
                                self.show_fleet_docking = !self.show_fleet_docking;
                                ui_clicked = true;
                            }
                            if telem.has_landing_legs {
                                if draw_toolbar_icon(
                                    ui,
                                    "LEG",
                                    telem.landing_legs_deployed,
                                    KSP_AMBER,
                                    if telem.landing_legs_deployed {
                                        "Landing Legs DEPLOYED — click or [L] to retract"
                                    } else {
                                        "Landing Legs RETRACTED — click or [L] to deploy"
                                    },
                                )
                                .clicked()
                                {
                                    world.toggle_landing_legs();
                                    ui_clicked = true;
                                }
                            }
                            ui.separator();
                            if draw_toolbar_icon(
                                ui,
                                "F5",
                                false,
                                KSP_GREEN,
                                "Quicksave Flight State [F5]",
                            )
                            .clicked()
                            {
                                if world.quicksave_to_path(&self.quicksave_path).is_ok() {
                                    world.record_event(
                                        FlightEventKind::Stage,
                                        format!("Quicksaved (F5) at T+{:.0}s", world.mission_time_s),
                                    );
                                    ui_clicked = true;
                                }
                            }
                            if draw_toolbar_icon(
                                ui,
                                "PAD",
                                false,
                                KSP_ORANGE_BRIGHT,
                                "Revert to Launchpad",
                            )
                            .clicked()
                            {
                                revert_to_pad = true;
                            }
                            if draw_toolbar_icon(
                                ui,
                                "VAB",
                                false,
                                TEXT_BRIGHT,
                                "Return to VAB [Esc]",
                            )
                            .clicked()
                            {
                                go_to_vab = true;
                            }
                        });
                    });
            });

        // 5. Optional 2D Orbit / Ascent Helper docked cleanly left of the right toolbar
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
                                ui.label(
                                    egui::RichText::new("Target:")
                                        .small()
                                        .color(TEXT_MUTED),
                                );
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
                            draw_ascent_helper_2d(ui, world, self.target_orbit_alt_m, 272.0);
                        });
                });
            right_drawer_bottom = helper_resp.response.rect.bottom() + 8.0;
        }

        // 6. Optional Telemetry Card (default OFF — opened via 📊 [I] icon!)
        if self.show_telemetry_card {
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
                                ui.strong(
                                    egui::RichText::new("Telemetry").color(KSP_AMBER),
                                );
                                ui.with_layout(
                                    egui::Layout::right_to_left(egui::Align::Center),
                                    |ui| {
                                        if ui.small_button("×").clicked() {
                                            self.show_telemetry_card = false;
                                            ui_clicked = true;
                                        }
                                    },
                                );
                            });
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
                            let t_ap = if telem.orbit.time_to_apoapsis_s.is_finite() {
                                telem.orbit.time_to_apoapsis_s
                            } else {
                                0.0
                            };
                            ui.monospace(
                                egui::RichText::new(format!(
                                    "Ap:      {ap_str}\nPe:      {pe_str}\nEcc:     {:7.4}  Inc {:5.2}°\nT-Ap:    {:6.1} s\nSrf/Orb: {:5.0} / {:5.0} m/s\nMach/Q:  M{:4.2} | {:5.1} kPa\nTemp:    {:5.0} K  (MaxQ {:.1})\nThrust:  {:5.0} kN | Isp {:.0}s\nTWR:     {:5.2}   | Mass {:.2}t\nRem Δv:  {:5.0} m/s",
                                    telem.orbit.eccentricity,
                                    telem.orbit.inclination_rad.to_degrees(),
                                    t_ap,
                                    telem.surface_speed_m_s,
                                    telem.orbital_speed_m_s,
                                    telem.aero.mach,
                                    telem.aero.dynamic_pressure_pa / 1000.0,
                                    telem.aero.max_part_temp_k,
                                    telem.aero.max_q_pa / 1000.0,
                                    telem.thrust_n / 1000.0,
                                    telem.isp_s,
                                    telem.twr_current,
                                    telem.wet_mass_kg / 1000.0,
                                    telem.remaining_dv_vac_m_s,
                                ))
                                .size(10.5)
                                .color(TEXT_BRIGHT),
                            );
                        });
                });
        }

        // 6b. Maneuver Node & Selene Transfer Planner Card (toggled via MNVR button or auto-visible in Map with a node)
        if self.show_maneuver_planner || (self.scene == AppScene::Map && world.maneuver_node.is_some()) {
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
                            ui.set_width(268.0);
                            ui.horizontal(|ui| {
                                ui.strong(
                                    egui::RichText::new(format!("MANEUVER · {}", telem.body_name))
                                        .color(Color32::from_rgb(122, 168, 255)),
                                );
                                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                    if ui.small_button("×").clicked() {
                                        self.show_maneuver_planner = false;
                                        ui_clicked = true;
                                    }
                                });
                            });
                            ui.separator();

                            if world.maneuver_node.is_none() {
                                ui.horizontal_wrapped(|ui| {
                                    if ui.button("Plan Selene Transfer").clicked() {
                                        let _ = world.plan_lunar_transfer("selene");
                                        ui_clicked = true;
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
                                        ui_clicked = true;
                                    }
                                    if ui.button("+ Node +60s").clicked() {
                                        world.set_maneuver_node(world.mission_time_s + 60.0, 50.0, 0.0, 0.0);
                                        ui_clicked = true;
                                    }
                                });
                            }

                            if let Some(node) = world.maneuver_node.clone() {
                                let t_rem = node.burn_time_s - world.mission_time_s;
                                let tot_dv = node.total_dv_m_s();
                                ui.monospace(
                                    egui::RichText::new(format!(
                                        "Δv: {:6.1} m/s   T{:+.0}s",
                                        tot_dv, -t_rem
                                    ))
                                    .strong()
                                    .size(11.0)
                                    .color(KSP_CYAN),
                                );
                                if let Some(pred) = &world.maneuver_prediction {
                                    if let Some(enc) = &pred.encounter {
                                        ui.label(
                                            egui::RichText::new(format!(
                                                "★ {} ENCOUNTER! Pe {:.1} km",
                                                enc.target_body_name,
                                                enc.periapsis_alt_m / 1000.0
                                            ))
                                            .monospace()
                                            .strong()
                                            .size(10.5)
                                            .color(Color32::from_rgb(230, 130, 255)),
                                        );
                                    } else if let Some((ref cid, dist_m, _)) = pred.closest_moon_dist_m {
                                        ui.label(
                                            egui::RichText::new(format!(
                                                "Closest {cid}: {:.0} km",
                                                dist_m / 1000.0
                                            ))
                                            .monospace()
                                            .size(10.0)
                                            .color(TEXT_MUTED),
                                        );
                                    }
                                    let ap_km = pred.post_orbit.apoapsis_alt_m / 1000.0;
                                    let pe_km = pred.post_orbit.periapsis_alt_m / 1000.0;
                                    ui.label(
                                        egui::RichText::new(format!(
                                            "Post: Ap {:.0} km / Pe {:.0} km",
                                            ap_km, pe_km
                                        ))
                                        .monospace()
                                        .size(10.0)
                                        .color(KSP_ORANGE_BRIGHT),
                                    );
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
                                    ui_clicked = true;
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
                                        ui_clicked = true;
                                    }
                                    if ui.small_button("Track SAS").clicked() {
                                        let nose = (world.vessel.rot * DVec3::Y).normalize();
                                        world.sas.set_mode(SasMode::Maneuver, nose);
                                        ui_clicked = true;
                                    }
                                    if ui.small_button("Delete").clicked() {
                                        world.clear_maneuver_node();
                                        ui_clicked = true;
                                    }
                                });
                            }
                        });
                });
        }

        // 6c. Persistent Multi-Vessel Fleet, Solar Power & Rendezvous/Docking Drawer
        if self.show_fleet_docking {
            egui::Area::new(egui::Id::new("ksp_fleet_docking_card"))
                .anchor(
                    Align2::LEFT_TOP,
                    Vec2::new(102.0, 82.0),
                )
                .show(ctx, |ui| {
                    egui::Frame::new()
                        .fill(PANEL_BG)
                        .stroke(Stroke::new(1.2_f32, KSP_GREEN))
                        .corner_radius(CornerRadius::same(6))
                        .inner_margin(egui::Margin::same(8))
                        .show(ui, |ui| {
                            ui.set_width(254.0);
                            ui.horizontal(|ui| {
                                ui.strong(
                                    egui::RichText::new("FLEET · POWER · DOCKING")
                                        .color(KSP_GREEN),
                                );
                                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                    if ui.small_button("×").clicked() {
                                        self.show_fleet_docking = false;
                                        ui_clicked = true;
                                    }
                                });
                            });
                            ui.separator();

                            // Electrical power / Earth eclipse status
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
                                    egui::RichText::new(format!(
                                        "EC {:4.0}% ({:+.1} W)",
                                        ec_pct, pw.ec_net_w
                                    ))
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

                            // Physics & Autonomy toggles (N-Body Yoshida-4, Suicide Burn Landing, Action Groups)
                            ui.separator();
                            ui.horizontal(|ui| {
                                if ui
                                    .selectable_label(world.use_nbody_integrator, "N-Body (Yoshida4)")
                                    .on_hover_text("Toggle 4th-order symplectic N-body gravity + L1/L2/L4/L5 Lagrange markers")
                                    .clicked()
                                {
                                    world.use_nbody_integrator = !world.use_nbody_integrator;
                                    ui_clicked = true;
                                }
                                if ui
                                    .selectable_label(world.suicide_burn_enabled, "Suicide Burn")
                                    .on_hover_text("Closed-loop propulsive hover-slam landing autopilot (Selene / Booster)")
                                    .clicked()
                                {
                                    world.suicide_burn_enabled = !world.suicide_burn_enabled;
                                    if world.suicide_burn_enabled {
                                        world.autopilot.enabled = false;
                                        world.maneuver_auto_execute = false;
                                    }
                                    ui_clicked = true;
                                }
                            });
                            ui.horizontal_wrapped(|ui| {
                                ui.label(egui::RichText::new("AG [Alt+1..6]:").monospace().size(9.0).color(TEXT_MUTED));
                                for (slot, lbl) in [(0, "1:SOL"), (1, "2:LEG"), (2, "3:RCS"), (3, "4:ENG"), (4, "5:CHT"), (5, "6:XFD")] {
                                    if ui.small_button(lbl).clicked() {
                                        world.trigger_action_group(slot);
                                        ui_clicked = true;
                                    }
                                }
                            });
                            ui.separator();

                            // Spawn LEO target station for instant Rendezvous & Docking practice
                            if ui.button("+ Spawn LEO Station (135 km)").clicked() {
                                let _ = world.spawn_leo_station(135_000.0, 0.03);
                                ui_clicked = true;
                            }

                            // Tracked vessels list (switch control or target!)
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
                                    let tag = if is_act {
                                        "*"
                                    } else if is_b {
                                        "B"
                                    } else {
                                        "O"
                                    };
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
                                        if ui
                                            .selectable_label(is_tgt, "Tgt")
                                            .clicked()
                                        {
                                            target_req = Some(if is_tgt { None } else { Some(vid) });
                                        }
                                    }
                                });
                            }
                            if let Some(vid) = switch_req {
                                let _ = world.switch_to_vessel(vid);
                                ui_clicked = true;
                            }
                            if let Some(t) = target_req {
                                world.universe.target_vessel_id = t;
                                ui_clicked = true;
                            }

                            // Rendezvous readout + physical Docking button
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
                                    let _ = world.try_dock_with_target();
                                    ui_clicked = true;
                                }
                            }
                        });
                });
        }

        // 7. Bottom-Center: Compact Navball + Vertical Throttle + Sleek SAS Pills + Auto-Orbit [G]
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

                            // Compact vertical throttle bar on left of Navball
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

                            // Center Navball with compact velocity header above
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
                                // Show compact Maneuver Δv & T-minus readout right above Navball when a node is active!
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

                            // Compact SAS pill grid (2x3) + Auto-Orbit [G] button on right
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

        // 8. Orbital Map 2D projected Ap / Pe / Vessel / Moon badges (rendered on Middle layer so HUD stays on top!)
        if self.scene == AppScene::Map {
            let painter = ctx.layer_painter(egui::LayerId::new(
                egui::Order::Background,
                egui::Id::new("map_badges"),
            ));
            let draw_badge = |pos_km: Vec3, label: String, color: Color32| {
                if let Some(sp) = project_to_screen(map_vp, pos_km, viewport_rect) {
                    let pill = Rect::from_min_size(sp + Vec2::new(8.0, -10.0), Vec2::new(108.0, 20.0));
                    painter.rect_filled(
                        pill,
                        CornerRadius::same(4),
                        Color32::from_rgba_unmultiplied(10, 14, 22, 220),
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
                        FontId::monospace(10.5),
                        color,
                    );
                }
            };

            let v_km = (world.vessel.pos / 1000.0).as_vec3();
            draw_badge(
                v_km,
                format!("SHIP {:.0}km", telem.altitude_m / 1000.0),
                Color32::from_rgb(90, 250, 130),
            );
            if let Some(ap) = world.orbit.apoapsis_pos() {
                draw_badge(
                    (ap / 1000.0).as_vec3(),
                    format!("Ap {:.1} km", world.orbit.apoapsis_alt_m / 1000.0),
                    KSP_CYAN,
                );
            }
            if let Some(pe) = world.orbit.periapsis_pos() {
                if world.orbit.periapsis_radius_m > world.body().radius_m * 0.85 {
                    draw_badge(
                        (pe / 1000.0).as_vec3(),
                        format!("Pe {:.1} km", world.orbit.periapsis_alt_m / 1000.0),
                        KSP_AMBER,
                    );
                }
            }
            for (_id, name, mpos, _mr, _col) in world.child_body_positions() {
                draw_badge(
                    (mpos / 1000.0).as_vec3(),
                    name,
                    Color32::from_rgb(210, 215, 228),
                );
            }
        }

        // 7b. Live Flight Event Log Feed (bottom-left above viewport floor) + Aero Structural Stress Warning
        if telem.aero_stress_ratio > 0.55 && !telem.vessel_destroyed && !telem.landed {
            let stress_pct = (telem.aero_stress_ratio * 100.0).min(199.0);
            let col = if telem.aero_stress_ratio > 0.85 { KSP_RED } else { KSP_AMBER };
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

        if !world.events.is_empty() {
            let recent_start = world.events.len().saturating_sub(4);
            let recent_events: Vec<_> = world.events[recent_start..].iter().cloned().collect();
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
                            for ev in &recent_events {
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
                                    | FlightEventKind::ManeuverComplete => KSP_CYAN,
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

        // 7c. KSP Mission Summary / Recover / Revert Modal (opens automatically after Touchdown, Splashdown, or Crash)
        if self.mission_summary_open {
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
                        if !world.vessel.destroyed {
                            let rec_btn = egui::Button::new(
                                egui::RichText::new("Recover to VAB")
                                    .strong()
                                    .color(Color32::from_rgb(14, 24, 16)),
                            )
                            .fill(KSP_GREEN);
                            if ui.add(rec_btn).clicked() {
                                self.mission_summary_open = false;
                                go_to_vab = true;
                            }
                        }
                        if ui.button("Revert to Launchpad").clicked() {
                            self.mission_summary_open = false;
                            revert_to_pad = true;
                        }
                        if ui.button("Revert to VAB").clicked() {
                            self.mission_summary_open = false;
                            go_to_vab = true;
                        }
                        if ui.button("Continue").clicked() {
                            self.mission_summary_open = false;
                            self.mission_summary_dismissed = true;
                            ui_clicked = true;
                        }
                    });
                });
        }

        if staged_now || ui_clicked {
            self.audio.trigger(SoundEvent::UiClick);
        }
        if toggle_map {
            self.scene = match self.scene {
                AppScene::Flight => AppScene::Map,
                AppScene::Map => AppScene::Flight,
                AppScene::Hangar => AppScene::Hangar,
            };
            self.audio.trigger(SoundEvent::UiClick);
        }
        if revert_to_pad {
            self.launch_current_vessel();
        }
        if go_to_vab {
            self.scene = AppScene::Hangar;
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

        // 2. Step physics simulation when in Flight or Map view (unless paused)
        if matches!(self.scene, AppScene::Flight | AppScene::Map) && !self.flight_paused {
            if let Some(world) = &mut self.world {
                let t0 = Instant::now();
                world.step_frame(real_dt);
                world.last_step_us = t0.elapsed().as_secs_f64() * 1e6;
            }
        }

        // 3. Push live physical telemetry & edge-detected events to procedural RocketSynth
        self.update_audio();

        // 4. Compact KSP 1 top bar & VAB left palette (NO heavy right sidebar!)
        self.draw_top_bar(ctx);
        if self.scene == AppScene::Hangar {
            self.draw_vab_left_palette(ctx);
        }

        // 5. Central 3D OpenGL viewport (~80% of screen in VAB, ~100% in Flight/Map)
        let mut viewport_rect = Rect::NOTHING;
        let mut map_vp = glam::Mat4::IDENTITY;

        egui::CentralPanel::default()
            .frame(egui::Frame::NONE)
            .show(ctx, |ui| {
                let rect = ui.available_rect_before_wrap();
                viewport_rect = rect;
                let resp = ui.allocate_rect(rect, Sense::click_and_drag());
                let aspect = (rect.width() / rect.height().max(1.0)).max(0.1);

                if self.scene == AppScene::Hangar {
                    let shift_held = ui.input(|i| i.modifiers.shift);
                    let holding_anything =
                        self.dragging_part_id.is_some() || self.dragging_subtree.is_some();

                    // Camera navigation: middle-drag / Shift+drag pans vertically; right-drag or left-drag orbits
                    if resp.dragged_by(egui::PointerButton::Middle)
                        || (resp.dragged_by(egui::PointerButton::Primary) && shift_held)
                    {
                        let dy = resp.drag_delta().y;
                        let pan_scale = (self.hangar_cam.distance * 0.0022).max(0.01);
                        self.hangar_cam.target.y =
                            (self.hangar_cam.target.y + dy * pan_scale).clamp(-35.0, 20.0);
                    } else if resp.dragged_by(egui::PointerButton::Secondary)
                        || (resp.dragged_by(egui::PointerButton::Primary) && !holding_anything)
                    {
                        let delta = resp.drag_delta();
                        self.hangar_cam.drag_orbit(delta.x, delta.y);
                    }

                    // Pointer ray-casting for direct manipulation (snap preview OR hover/pick/PAW)
                    let pointer_in_vp = resp.hover_pos().or_else(|| resp.interact_pointer_pos());
                    if let Some(pos) = pointer_in_vp {
                        let uv_x = ((pos.x - rect.left()) / rect.width().max(1.0)).clamp(0.0, 1.0);
                        let uv_y = ((pos.y - rect.top()) / rect.height().max(1.0)).clamp(0.0, 1.0);
                        let (ray_o, ray_d) = self.hangar_cam.screen_ray(aspect, uv_x, uv_y);

                        if let Some(ref sub) = self.dragging_subtree {
                            self.hovered_uid = None;
                            self.current_snap = self.hangar.compute_snap_target_from_ray(
                                &self.catalog,
                                &sub.root_part_id,
                                self.hangar.symmetry_count,
                                self.angle_snap,
                                ray_o,
                                ray_d,
                            );
                        } else if let Some(ref pid) = self.dragging_part_id {
                            self.hovered_uid = None;
                            self.current_snap = self.hangar.compute_snap_target_from_ray(
                                &self.catalog,
                                pid,
                                self.hangar.symmetry_count,
                                self.angle_snap,
                                ray_o,
                                ray_d,
                            );
                        } else {
                            self.current_snap = None;
                            self.hovered_uid =
                                self.hangar.pick_part_from_ray(&self.catalog, ray_o, ray_d);
                        }
                    } else {
                        self.hovered_uid = None;
                        self.current_snap = None;
                    }

                    // Left-click in 3D VAB: commit subtree / snapped part OR select hovered part (Alt+Click grabs subtree directly!)
                    if resp.clicked_by(egui::PointerButton::Primary) {
                        let alt_held = ui.input(|i| i.modifiers.alt);
                        if let Some(sub) = self.dragging_subtree.take() {
                            if let Some(snap) = self.current_snap.clone() {
                                if self.hangar.place_subtree_at_snap(&sub, &snap, &self.catalog) {
                                    self.current_snap = None;
                                    self.audio.trigger(SoundEvent::AttachPart);
                                } else {
                                    self.dragging_subtree = Some(sub);
                                    self.audio.trigger(SoundEvent::WarningBeep);
                                }
                            } else {
                                self.dragging_subtree = Some(sub);
                                self.audio.trigger(SoundEvent::WarningBeep);
                            }
                        } else if let Some(pid) = self.dragging_part_id.clone() {
                            if let Some(snap) = self.current_snap.clone() {
                                self.hangar.attach_at_snap(&pid, &snap, &self.catalog);
                                self.audio.trigger(SoundEvent::AttachPart);
                                if !shift_held {
                                    self.dragging_part_id = None;
                                    self.current_snap = None;
                                }
                            } else {
                                self.audio.trigger(SoundEvent::WarningBeep);
                            }
                        } else if let Some(hit_uid) = self.hovered_uid {
                            if alt_held {
                                if let Some(sub) = self.hangar.grab_subtree(hit_uid, &self.catalog) {
                                    self.dragging_subtree = Some(sub);
                                    self.paw_anchor = None;
                                    self.audio.trigger(SoundEvent::DetachPart);
                                } else {
                                    self.audio.trigger(SoundEvent::WarningBeep);
                                }
                            } else {
                                self.hangar.selected_uid = Some(hit_uid);
                                self.paw_anchor = None;
                                self.audio.trigger(SoundEvent::UiClick);
                            }
                        } else {
                            self.paw_anchor = None;
                        }
                    }

                    // Right-click in 3D VAB: cancel held part/subtree OR open KSP 1 floating Part Action Window!
                    if resp.clicked_by(egui::PointerButton::Secondary) {
                        if let Some(sub) = self.dragging_subtree.take() {
                            self.hangar.cancel_subtree_grab(sub);
                            self.current_snap = None;
                            self.audio.trigger(SoundEvent::UiClick);
                        } else if self.dragging_part_id.is_some() {
                            self.dragging_part_id = None;
                            self.current_snap = None;
                            self.audio.trigger(SoundEvent::UiClick);
                        } else if let Some(hit_uid) = self.hovered_uid {
                            self.hangar.selected_uid = Some(hit_uid);
                            if let Some(pos) = resp.interact_pointer_pos() {
                                self.paw_anchor = Some(pos + Vec2::new(14.0, -10.0));
                            }
                            self.audio.trigger(SoundEvent::UiClick);
                        } else {
                            self.paw_anchor = None;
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

                // Build V2 3D geometry & GPU planet parameters
                let (scene_geo, planet_params): (SceneGeometry, PlanetRenderParams) =
                    match self.scene {
                        AppScene::Hangar => {
                            let held_part_id = self
                                .dragging_subtree
                                .as_ref()
                                .map(|s| s.root_part_id.as_str())
                                .or(self.dragging_part_id.as_deref());
                            let open_nodes = if held_part_id.is_some() {
                                self.hangar.open_stack_nodes(&self.catalog)
                            } else {
                                Vec::new()
                            };
                            let ghost = held_part_id.and_then(|pid| {
                                self.current_snap.as_ref().map(|snap| VabGhostPreview {
                                    part_id: pid.to_string(),
                                    parent_uid: snap.parent_uid,
                                    attach_mode: snap.attach_mode,
                                    local_offset: snap.local_offset,
                                    symmetry_count: snap.symmetry_count,
                                    valid: true,
                                })
                            });
                            let show_markers = self.show_com || self.show_cop;
                            (
                                build_hangar_scene_v2(
                                    &self.hangar.blueprint,
                                    &self.catalog,
                                    self.hangar.selected_uid,
                                    self.hovered_uid,
                                    ghost.as_ref(),
                                    &open_nodes,
                                    show_markers,
                                    &self.hangar_cam,
                                    aspect,
                                ),
                                PlanetRenderParams::default(),
                            )
                        }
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
                let catalog_arc = self.catalog.clone();
                let cb = egui::PaintCallback {
                    rect,
                    callback: Arc::new(eframe::egui_glow::CallbackFn::new(
                        move |_info, painter| {
                            if let Ok(guard) = renderer_arc.lock() {
                                if let Some(renderer) = guard.as_ref() {
                                    renderer.prepare_instanced_meshes(
                                        painter.gl(),
                                        &scene_geo,
                                        &catalog_arc,
                                    );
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

        // 6. Floating scene overlays on top of the 3D viewport
        if self.scene == AppScene::Hangar {
            self.draw_vab_overlays(ctx, viewport_rect);
        } else {
            self.draw_flight_hud(ctx, viewport_rect, map_vp);
        }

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

// =============================================================================
// Compact KSP 1 Helper Widgets & Stage-List Builders
// =============================================================================

fn draw_category_icon_button(ui: &mut egui::Ui, cat: PartCategory, active: bool) -> egui::Response {
    let (rect, resp) = ui.allocate_exact_size(Vec2::splat(32.0), Sense::click());
    if ui.is_rect_visible(rect) {
        let p = ui.painter_at(rect);
        let bg = if active {
            Color32::from_rgb(44, 62, 78)
        } else if resp.hovered() {
            TILE_BG_HOVER
        } else {
            TILE_BG
        };
        let col = if active { KSP_ORANGE_BRIGHT } else { TEXT_BRIGHT };
        p.rect_filled(rect, CornerRadius::same(4), bg);
        p.rect_stroke(
            rect,
            CornerRadius::same(4),
            Stroke::new(if active { 1.5_f32 } else { 1.0_f32 }, if active { KSP_ORANGE_BRIGHT } else { BEZEL_DARK }),
            StrokeKind::Inside,
        );

        let c = rect.center();
        match cat {
            PartCategory::Pod => {
                // Conical capsule silhouette
                let pts = vec![
                    Pos2::new(c.x - 4.0, c.y - 7.0),
                    Pos2::new(c.x + 4.0, c.y - 7.0),
                    Pos2::new(c.x + 8.0, c.y + 7.0),
                    Pos2::new(c.x - 8.0, c.y + 7.0),
                ];
                p.add(egui::Shape::convex_polygon(pts, Color32::TRANSPARENT, Stroke::new(1.5_f32, col)));
                p.circle_filled(Pos2::new(c.x, c.y - 1.0), 2.2, KSP_CYAN);
            }
            PartCategory::Tank => {
                // Propellant tank cylinder + stripe
                let r = Rect::from_center_size(c, Vec2::new(12.0, 16.0));
                p.rect_stroke(r, CornerRadius::same(2), Stroke::new(1.5_f32, col), StrokeKind::Inside);
                p.line_segment(
                    [Pos2::new(r.left() + 1.0, c.y - 2.0), Pos2::new(r.right() - 1.0, c.y - 2.0)],
                    Stroke::new(2.0_f32, KSP_AMBER),
                );
            }
            PartCategory::Engine => {
                // Nozzle bell + flame
                let pts = vec![
                    Pos2::new(c.x - 3.0, c.y - 7.0),
                    Pos2::new(c.x + 3.0, c.y - 7.0),
                    Pos2::new(c.x + 7.0, c.y + 3.0),
                    Pos2::new(c.x - 7.0, c.y + 3.0),
                ];
                p.add(egui::Shape::convex_polygon(pts, Color32::TRANSPARENT, Stroke::new(1.5_f32, col)));
                p.line_segment(
                    [Pos2::new(c.x, c.y + 4.0), Pos2::new(c.x, c.y + 9.0)],
                    Stroke::new(2.0_f32, KSP_ORANGE_BRIGHT),
                );
            }
            PartCategory::Decoupler => {
                // Split staging coupler
                p.line_segment([Pos2::new(c.x - 7.0, c.y - 3.0), Pos2::new(c.x + 7.0, c.y - 3.0)], Stroke::new(2.2_f32, KSP_AMBER));
                p.line_segment([Pos2::new(c.x - 7.0, c.y + 3.0), Pos2::new(c.x + 7.0, c.y + 3.0)], Stroke::new(2.2_f32, col));
                p.line_segment([Pos2::new(c.x, c.y - 9.0), Pos2::new(c.x, c.y - 4.5)], Stroke::new(1.4_f32, KSP_AMBER));
            }
            PartCategory::Aero => {
                // Swept delta fin
                let pts = vec![
                    Pos2::new(c.x - 6.0, c.y - 7.0),
                    Pos2::new(c.x - 1.0, c.y - 7.0),
                    Pos2::new(c.x + 7.0, c.y + 6.0),
                    Pos2::new(c.x - 6.0, c.y + 6.0),
                ];
                p.add(egui::Shape::convex_polygon(pts, Color32::TRANSPARENT, Stroke::new(1.5_f32, col)));
            }
            PartCategory::Utility => {
                // Recovery parachute dome
                p.circle_stroke(Pos2::new(c.x, c.y - 2.0), 6.0, Stroke::new(1.5_f32, col));
                p.line_segment([Pos2::new(c.x - 5.0, c.y), Pos2::new(c.x, c.y + 8.0)], Stroke::new(1.2_f32, KSP_GREEN));
                p.line_segment([Pos2::new(c.x + 5.0, c.y), Pos2::new(c.x, c.y + 8.0)], Stroke::new(1.2_f32, KSP_GREEN));
            }
        }
    }
    resp.on_hover_text(cat.label())
}

fn draw_toolbar_icon(
    ui: &mut egui::Ui,
    glyph: &str,
    active: bool,
    accent: Color32,
    tooltip: &str,
) -> egui::Response {
    let (rect, resp) = ui.allocate_exact_size(Vec2::splat(34.0), Sense::click());
    if ui.is_rect_visible(rect) {
        let p = ui.painter_at(rect);
        let bg = if active {
            Color32::from_rgb(38, 52, 68)
        } else if resp.hovered() {
            TILE_BG_HOVER
        } else {
            TILE_BG
        };
        p.rect_filled(rect, CornerRadius::same(4), bg);
        p.rect_stroke(
            rect,
            CornerRadius::same(4),
            Stroke::new(if active { 1.5_f32 } else { 1.0_f32 }, if active { accent } else { BEZEL_DARK }),
            StrokeKind::Inside,
        );
        p.text(
            rect.center(),
            Align2::CENTER_CENTER,
            glyph,
            FontId::proportional(15.0),
            if active { accent } else { TEXT_BRIGHT },
        );
    }
    resp.on_hover_text(tooltip)
}

fn build_display_stages(
    parts: &[sim_data::PartInstance],
    prop_stages: &[StageDeltaV],
) -> Vec<StageDeltaV> {
    let mut indices: BTreeSet<u32> = parts.iter().map(|p| p.stage_index).collect();
    for st in prop_stages {
        indices.insert(st.stage_index);
    }
    indices
        .into_iter()
        .map(|s| {
            prop_stages
                .iter()
                .find(|st| st.stage_index == s)
                .cloned()
                .unwrap_or(StageDeltaV {
                    stage_index: s,
                    wet_mass_kg: 0.0,
                    dry_mass_kg: 0.0,
                    propellant_kg: 0.0,
                    thrust_sl_n: 0.0,
                    thrust_vac_n: 0.0,
                    isp_sl_s: 0.0,
                    isp_vac_s: 0.0,
                    twr_sl: 0.0,
                    twr_vac: 0.0,
                    dv_sl_m_s: 0.0,
                    dv_vac_m_s: 0.0,
                    burn_time_s: 0.0,
                })
        })
        .collect()
}

fn build_flight_stages(
    parts: &[sim_core::RuntimePart],
    prop_stages: &[StageDeltaV],
) -> Vec<StageDeltaV> {
    let indices: BTreeSet<u32> = parts.iter().map(|p| p.stage_index).collect();
    indices
        .into_iter()
        .map(|s| {
            prop_stages
                .iter()
                .find(|st| st.stage_index == s)
                .cloned()
                .unwrap_or(StageDeltaV {
                    stage_index: s,
                    wet_mass_kg: 0.0,
                    dry_mass_kg: 0.0,
                    propellant_kg: 0.0,
                    thrust_sl_n: 0.0,
                    thrust_vac_n: 0.0,
                    isp_sl_s: 0.0,
                    isp_vac_s: 0.0,
                    twr_sl: 0.0,
                    twr_vac: 0.0,
                    dv_sl_m_s: 0.0,
                    dv_vac_m_s: 0.0,
                    burn_time_s: 0.0,
                })
        })
        .collect()
}

fn short_ap_phase(phase: AscentPhase) -> &'static str {
    match phase {
        AscentPhase::Standby => "PAD",
        AscentPhase::VerticalClimb => "CLIMB",
        AscentPhase::GravityTurn => "TURN",
        AscentPhase::CoastToApoapsis => "COAST",
        AscentPhase::Circularize => "CIRC",
        AscentPhase::OrbitAchieved => "ORBIT OK",
    }
}
