mod flight_drawers;
mod flight_hud;
mod flight_modals;
mod input;
mod top_bar;
mod vab_ui;
mod viewport;

use crate::hangar::{DetachedSubtree, HangarState, SnapTarget};
use crate::renderer::GlSceneRenderer;
use crate::scene::{map_scale_for_body, OrbitCamera, SceneGeometry};
use eframe::egui;
use egui::{Color32, Pos2, Rect};
use sim_audio::{AudioEngine, AudioTelemetry, SoundEvent};
use sim_core::{
    analyze_staging, AscentPhase, FlightEventKind, OrbitPoint, SimWorld, StageDeltaV,
    VesselDeltaVSummary,
};
use sim_data::GameCatalog;
use std::collections::{BTreeSet, HashMap};
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::Instant;

pub(super) const SYMMETRY_CYCLE: [u8; 6] = [1, 2, 3, 4, 6, 8];
pub(super) const TARGET_ORBIT_PRESETS_KM: [f64; 4] = [120.0, 135.0, 200.0, 300.0];
pub(super) const WARP_CHEVRONS: [(usize, &str); 7] = [
    (0, "1×"),
    (1, "2×"),
    (2, "4×"),
    (3, "10×"),
    (4, "50×"),
    (5, "250×"),
    (6, "1000×"),
];

pub(super) const PANEL_BG: Color32 = Color32::from_rgba_premultiplied(18, 22, 28, 236);
pub(super) const TILE_BG: Color32 = Color32::from_rgb(30, 36, 46);
pub(super) const TILE_BG_HOVER: Color32 = Color32::from_rgb(42, 51, 64);
pub(super) const BEZEL_LIGHT: Color32 = Color32::from_rgb(92, 104, 122);
pub(super) const BEZEL_DARK: Color32 = Color32::from_rgb(48, 56, 68);
pub(super) const KSP_ORANGE: Color32 = Color32::from_rgb(226, 118, 28);
pub(super) const KSP_ORANGE_BRIGHT: Color32 = Color32::from_rgb(248, 146, 46);
pub(super) const KSP_GREEN: Color32 = Color32::from_rgb(108, 212, 82);
pub(super) const KSP_AMBER: Color32 = Color32::from_rgb(245, 190, 56);
pub(super) const KSP_RED: Color32 = Color32::from_rgb(232, 74, 68);
pub(super) const KSP_CYAN: Color32 = Color32::from_rgb(72, 206, 245);
pub(super) const TEXT_BRIGHT: Color32 = Color32::from_rgb(236, 241, 248);
pub(super) const TEXT_MUTED: Color32 = Color32::from_rgb(156, 168, 184);

/// Primary application scene mode (`AppMode` alias exported for clarity).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AppScene {
    Hangar,
    Flight,
    Map,
}

#[allow(dead_code)]
pub type AppMode = AppScene;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StartupScene {
    Hangar,
    Pad,
    Liftoff,
    Ascent,
    Orbit,
    Map,
    SolarMap,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum EngineerTab {
    Checklist,
    Stages,
    Tree,
}

/// Cached VAB ray-pick inputs so stationary cursor + camera skip redundant ray-casting.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct VabPickCacheKey {
    pub pointer_px: [i32; 2],
    pub cam_yaw_bits: u32,
    pub cam_pitch_bits: u32,
    pub cam_dist_bits: u32,
    pub cam_target_y_bits: u32,
    pub hangar_rev: u64,
    pub held_tag: u8,
    pub symmetry: u8,
    pub angle_snap: bool,
}

/// Cached background-vessel orbital trajectories for Map mode (avoids `sample_trajectory(96)` 60×/sec).
#[derive(Default)]
pub(super) struct MapBgOrbitCache {
    pub last_refresh_met_s: f64,
    pub body_id: String,
    pub vessel_count: usize,
    pub orbits: HashMap<u64, Vec<OrbitPoint>>,
}

pub struct OrbitalSimApp {
    pub(super) catalog: Arc<GameCatalog>,
    pub(super) scene: AppScene,
    pub(super) hangar: HangarState,
    pub(super) world: Option<SimWorld>,
    pub(super) hangar_cam: OrbitCamera,
    pub(super) flight_cam: OrbitCamera,
    pub(super) map_cam: OrbitCamera,
    pub(super) gl_renderer: Arc<Mutex<Option<GlSceneRenderer>>>,
    /// Reusable GPU scene geometry buffer (P0-2: zero per-frame Vec reallocations!).
    pub(super) reusable_geo: Arc<Mutex<SceneGeometry>>,
    pub(super) last_frame_instant: Instant,
    pub(super) fps_smooth: f32,
    pub(super) anim_time_s: f32,
    pub(super) toast_message: String,

    // KSP 1 VAB direct-manipulation & floating popover state
    pub(super) dragging_part_id: Option<String>,
    pub(super) dragging_subtree: Option<DetachedSubtree>,
    pub(super) current_snap: Option<SnapTarget>,
    pub(super) hovered_uid: Option<u64>,
    pub(super) vab_pick_cache: Option<VabPickCacheKey>,
    pub(super) angle_snap: bool,
    pub(super) show_com: bool,
    pub(super) show_cop: bool,
    pub(super) paw_anchor: Option<Pos2>,
    pub(super) engineer_open: bool,
    pub(super) engineer_tab: EngineerTab,

    // Flight & Map KSP 1 HUD toggles + cached staging / solar-system focus / mission summary
    pub(super) flight_paused: bool,
    pub(super) show_ascent_helper: bool,
    pub(super) ascent_helper_user_toggled: bool,
    pub(super) show_telemetry_card: bool,
    pub(super) show_maneuver_planner: bool,
    pub(super) show_fleet_docking: bool,
    pub(super) target_orbit_alt_m: f64,
    /// `None` = follow active vessel's current SOI primary (`world.body_id`); `Some(id)` = focused body.
    pub(super) map_focus_body_id: Option<String>,
    pub(super) ordered_solar_bodies: Vec<String>,
    pub(super) cached_flight_dv: Option<VesselDeltaVSummary>,
    pub(super) map_bg_orbit_cache: MapBgOrbitCache,
    pub(super) last_event_seq: u64,
    pub(super) mission_summary_open: bool,
    pub(super) mission_summary_dismissed: bool,
    pub(super) was_airborne: bool,
    pub(super) quicksave_path: PathBuf,

    // Real-time procedural DSP audio engine & edge-detection trackers
    pub(super) audio: AudioEngine,
    pub(super) audio_volume: f32,
    pub(super) audio_muted: bool,
    pub(super) prev_active_engines: usize,
    pub(super) prev_orbit_achieved: bool,
    pub(super) prev_stage_count: usize,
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
        let ordered_solar_bodies = build_solar_system_order(&catalog);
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
            reusable_geo: Arc::new(Mutex::new(SceneGeometry::default())),
            last_frame_instant: Instant::now(),
            fps_smooth: 60.0,
            anim_time_s: 0.0,
            toast_message: "VAB ready".into(),
            dragging_part_id: None,
            dragging_subtree: None,
            current_snap: None,
            hovered_uid: None,
            vab_pick_cache: None,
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
            map_focus_body_id: None,
            ordered_solar_bodies,
            cached_flight_dv: None,
            map_bg_orbit_cache: MapBgOrbitCache::default(),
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

    pub(super) fn effective_map_focus_id(&self) -> String {
        if let Some(id) = &self.map_focus_body_id {
            if self.catalog.body(id).is_some() {
                return id.clone();
            }
        }
        self.world
            .as_ref()
            .map(|w| w.body_id.clone())
            .or_else(|| self.catalog.home_body().map(|b| b.id.clone()))
            .unwrap_or_else(|| "terran".into())
    }

    pub(super) fn set_map_focus(&mut self, body_id: Option<String>) {
        let target_id = body_id
            .clone()
            .or_else(|| self.world.as_ref().map(|w| w.body_id.clone()))
            .unwrap_or_else(|| "terran".into());
        self.map_focus_body_id = body_id;
        if let Some(b) = self.catalog.body(&target_id) {
            let (_, _, _, def_d) = map_scale_for_body(b);
            self.map_cam.distance = def_d;
            self.toast_message = format!("Map Focus: {}", b.name);
        }
    }

    pub(super) fn cycle_map_focus(&mut self, forward: bool) {
        if self.ordered_solar_bodies.is_empty() {
            return;
        }
        let cur = self.effective_map_focus_id();
        let idx = self
            .ordered_solar_bodies
            .iter()
            .position(|id| id == &cur)
            .unwrap_or(0);
        let len = self.ordered_solar_bodies.len();
        let next = if forward {
            (idx + 1) % len
        } else {
            (idx + len - 1) % len
        };
        let next_id = self.ordered_solar_bodies[next].clone();
        self.set_map_focus(Some(next_id));
        self.audio.trigger(SoundEvent::UiClick);
    }

    pub(super) fn refresh_flight_dv_cache(&mut self) {
        let g_surf = self
            .world
            .as_ref()
            .map(|w| w.body().surface_gravity_m_s2())
            .or_else(|| self.catalog.home_body().map(|b| b.surface_gravity_m_s2()))
            .unwrap_or(9.81);
        self.cached_flight_dv = Some(analyze_staging(&self.hangar.blueprint, &self.catalog, g_surf));
    }

    fn apply_startup_scene(&mut self, startup: StartupScene) -> Result<(), String> {
        if startup == StartupScene::Hangar {
            return Ok(());
        }

        if self.catalog.vessels.contains_key("orbital_starter") {
            self.hangar.load_preset("orbital_starter", &self.catalog);
        }
        let mut world = SimWorld::new_on_launchpad(self.catalog.clone(), &self.hangar.blueprint)?;
        world.autopilot.target_orbit_alt_m = self.target_orbit_alt_m;
        let body_r = world.body().radius_m;
        self.map_cam = OrbitCamera::map_default(body_r);
        self.flight_cam = OrbitCamera::flight_default();
        self.map_focus_body_id = None;

        let dt = 1.0 / 60.0;
        match startup {
            StartupScene::Hangar => {}
            StartupScene::Pad => {
                world.step_frame(dt);
                self.scene = AppScene::Flight;
                self.toast_message =
                    "On Launchpad — press Space to stage or G for Auto-Orbit".into();
            }
            StartupScene::Liftoff => {
                world.vessel.throttle = 1.0;
                world.trigger_stage();
                for _ in 0..85 {
                    world.step_physics_tick(dt);
                }
                world.step_frame(dt);
                self.flight_cam.yaw = 0.14;
                self.flight_cam.pitch = 0.20;
                self.flight_cam.distance = 36.0;
                self.flight_cam.target = glam::Vec3::new(0.0, -3.5, 0.0);
                self.scene = AppScene::Flight;
                self.flight_paused = true;
                self.toast_message =
                    "Liftoff — engines at full thrust! [Paused for inspection]".into();
            }
            StartupScene::Ascent => {
                world.autopilot.enabled = true;
                let mut ticks = 0usize;
                while ticks < 6_000 && world.mission_time_s < 55.0 {
                    world.step_physics_tick(dt);
                    ticks += 1;
                }
                world.step_frame(dt);
                world.autopilot.enabled = false;
                let ascent_nose = (world.vessel.rot * glam::DVec3::Y).normalize();
                world.sas.set_mode(sim_core::SasMode::Hold, ascent_nose);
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
            StartupScene::Orbit | StartupScene::Map | StartupScene::SolarMap => {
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
                // Hand control back to SAS HOLD once the startup scene reaches stable orbit
                // so the player can immediately steer with WASD or click any SAS mode!
                world.autopilot.enabled = false;
                let orbit_nose = (world.vessel.rot * glam::DVec3::Y).normalize();
                world.sas.set_mode(sim_core::SasMode::Hold, orbit_nose);
                self.flight_cam.yaw = 0.72;
                self.flight_cam.pitch = 0.42;
                self.flight_cam.distance = 13.5;
                self.scene = if startup == StartupScene::Map || startup == StartupScene::SolarMap {
                    let _ = world.plan_lunar_transfer("selene");
                    self.show_ascent_helper = false;
                    self.ascent_helper_user_toggled = true;
                    if startup == StartupScene::SolarMap {
                        self.map_focus_body_id = Some("sol".to_string());
                        self.map_cam.yaw = 0.75;
                        self.map_cam.pitch = 0.56;
                        self.map_cam.distance = 95_000.0;
                        self.show_maneuver_planner = false;
                    } else {
                        self.map_cam.distance = (body_r as f32 / 1000.0) * 32.0;
                        self.show_maneuver_planner = true;
                    }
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
        self.refresh_flight_dv_cache();
        Ok(())
    }

    pub(super) fn hot_reload_catalog(&mut self) {
        self.audio.trigger(SoundEvent::UiClick);
        match self.catalog.reload() {
            Ok(new_cat) => {
                let rev = new_cat.revision;
                let n_parts = new_cat.parts.len();
                let n_bodies = new_cat.bodies.len();
                if let Some(w) = &mut self.world {
                    w.hot_reload_catalog(new_cat.clone());
                }
                self.ordered_solar_bodies = build_solar_system_order(&new_cat);
                self.catalog = new_cat;
                self.vab_pick_cache = None;
                self.refresh_flight_dv_cache();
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

    pub(super) fn launch_current_vessel(&mut self) {
        if let Some(sub) = self.dragging_subtree.take() {
            self.hangar.cancel_subtree_grab(sub);
        }
        self.dragging_part_id = None;
        self.current_snap = None;
        self.paw_anchor = None;
        self.vab_pick_cache = None;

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
                self.map_focus_body_id = None;
                self.map_bg_orbit_cache = MapBgOrbitCache::default();
                self.flight_paused = false;
                self.prev_active_engines = 0;
                self.prev_orbit_achieved = false;
                self.prev_stage_count = world.vessel.parts.len();
                self.last_event_seq = world.event_seq;
                self.was_airborne = false;
                self.mission_summary_open = false;
                self.mission_summary_dismissed = false;
                self.world = Some(world);
                self.refresh_flight_dv_cache();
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

    pub(super) fn sync_audio(&mut self) {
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
        self.sync_audio();

        // 4. Compact KSP 1 top bar & VAB left palette
        self.draw_top_bar(ctx);
        if self.scene == AppScene::Hangar {
            self.draw_vab_left_palette(ctx);
        }

        // 5. Central 3D OpenGL viewport (reuses `self.reusable_geo` with zero per-frame Vec realloc!)
        let (viewport_rect, map_vp): (Rect, glam::Mat4) = self.paint_3d_viewport(ctx);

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

/// Dynamically order all bodies in the catalog hierarchically: root star -> planets by SMA -> moons by SMA.
/// Works for both the default 11-body solar system and any custom modded TOML solar system!
pub(super) fn build_solar_system_order(catalog: &GameCatalog) -> Vec<String> {
    let mut roots: Vec<&sim_data::BodyDef> = catalog
        .bodies
        .values()
        .filter(|b| b.parent_id.is_none())
        .collect();
    roots.sort_by(|a, b| a.id.cmp(&b.id));

    fn append_recursive(
        parent_id: &str,
        catalog: &GameCatalog,
        out: &mut Vec<String>,
        depth: usize,
    ) {
        if depth > 8 {
            return;
        }
        let mut children: Vec<&sim_data::BodyDef> = catalog
            .bodies
            .values()
            .filter(|b| b.parent_id.as_deref() == Some(parent_id))
            .collect();
        children.sort_by(|a, b| {
            let sa = a.orbit.as_ref().map(|o| o.semi_major_axis_m).unwrap_or(0.0);
            let sb = b.orbit.as_ref().map(|o| o.semi_major_axis_m).unwrap_or(0.0);
            sa.partial_cmp(&sb)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.id.cmp(&b.id))
        });
        for c in children {
            out.push(c.id.clone());
            append_recursive(&c.id, catalog, out, depth + 1);
        }
    }

    let mut out = Vec::with_capacity(catalog.bodies.len());
    for r in roots {
        out.push(r.id.clone());
        append_recursive(&r.id, catalog, &mut out, 0);
    }
    // Defensive: include any orphan bodies
    for id in catalog.bodies.keys() {
        if !out.contains(id) {
            out.push(id.clone());
        }
    }
    out
}

pub(super) fn build_display_stages(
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
                .unwrap_or_else(|| empty_stage_dv(s))
        })
        .collect()
}

fn empty_stage_dv(stage_index: u32) -> StageDeltaV {
    StageDeltaV {
        stage_index,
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
    }
}

pub(super) fn short_ap_phase(phase: AscentPhase) -> &'static str {
    match phase {
        AscentPhase::Standby => "PAD",
        AscentPhase::VerticalClimb => "CLIMB",
        AscentPhase::GravityTurn => "TURN",
        AscentPhase::CoastToApoapsis => "COAST",
        AscentPhase::Circularize => "CIRC",
        AscentPhase::OrbitAchieved => "ORBIT OK",
    }
}
