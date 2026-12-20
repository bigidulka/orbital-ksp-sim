mod career_ui;
mod flight_drawers;
mod flight_hud;
mod flight_modals;
#[path = "../ground_track_hud.rs"] mod ground_track_hud;
mod input;
mod pause_settings;
mod startup;
mod sessions;
mod profiles;
mod slot_menu;
mod clock;
mod showcase;
mod quality;
mod top_bar;
mod vab_ui;
mod viewport;

use crate::fx_solver::StatefulFxSolver;
use crate::hangar::{DetachedSubtree, HangarState, SnapTarget};
use crate::renderer::{GlSceneRenderer, GraphicsSettings};
use crate::scene::{map_scale_for_body, OrbitCamera, SceneGeometry};
use eframe::egui;
use egui::{Color32, Pos2, Rect};
use sim_audio::{AudioEngine, AudioTelemetry, SoundEvent};
use sim_core::{
    analyze_staging, AscentPhase, CareerMode, CareerState, FlightEventKind,
    InterplanetaryTransferPlan, OrbitPoint, SimWorld, StageDeltaV, VesselDeltaVSummary,
};
use sim_data::GameCatalog;
use std::collections::{BTreeSet, HashMap};
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::Instant;

pub(super) const SYMMETRY_CYCLE: [u8; 8] = [1, 2, 3, 4, 5, 6, 7, 8];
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
    Reentry,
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
pub(crate) struct MapBgOrbitCache {
    pub last_refresh_met_s: f64,
    pub body_id: String,
    pub vessel_count: usize,
    pub orbits: HashMap<u64, Vec<OrbitPoint>>,
}

pub struct OrbitalSimApp {
    pub(crate) session_ui: slot_menu::SessionUi,
    pub(crate) checkpoint: Option<sessions::Checkpoint>,
    pub(crate) demo: Option<showcase::Demo>,
    pub(crate) showcase: Option<showcase::ShowcaseState>,
    pub(crate) tour_return: Option<showcase::Demo>,
    pub(crate) perf: showcase::Perf,
    pub(crate) layers:(bool,bool),
    show_controls: bool,
    pub(crate) catalog: Arc<GameCatalog>,
    pub(crate) data_dir: PathBuf,
    pub(crate) career: CareerState,
    career_tab: career_ui::CareerTab,
    pub(super) show_career_drawer: bool,
    pub(super) show_subassemblies: bool,
    pub(super) subassembly_name_input: String,
    pub(crate) pause_menu_open: bool,
    pub(crate) settings_open: bool,
    pub(crate) ui_settings: pause_settings::UiSettingsState,
    pub(crate) interplanetary_plan: Option<InterplanetaryTransferPlan>,
    pub(crate) scene: AppScene,
    pub(crate) hangar: HangarState,
    pub(crate) world: Option<SimWorld>,
    pub(crate) hangar_cam: OrbitCamera,
    pub(crate) flight_cam: OrbitCamera,
    pub(crate) map_cam: OrbitCamera,
    pub(super) gl_renderer: Arc<Mutex<Option<GlSceneRenderer>>>,
    /// Reusable GPU scene geometry buffer (P0-2: zero per-frame Vec reallocations!).
    pub(super) reusable_geo: Arc<Mutex<SceneGeometry>>,
    pub(super) last_frame_instant: Instant,
    pub(crate) fps_smooth: f32,
    pub(crate) toast_message: String,

    // KSP 1 VAB direct-manipulation & floating popover state
    pub(crate) dragging_part_id: Option<String>,
    pub(crate) dragging_subtree: Option<DetachedSubtree>,
    pub(super) dragging_root_lift: bool,
    pub(super) cursor_plane_pos: glam::Vec3,
    pub(super) current_snap: Option<SnapTarget>,
    pub(super) hovered_uid: Option<u64>,
    pub(super) hovered_parked_id: Option<u64>,
    pub(crate) vab_pick_cache: Option<VabPickCacheKey>,
    pub(super) angle_snap: bool,
    pub(super) show_com: bool,
    pub(super) show_cop: bool,
    pub(super) paw_anchor: Option<Pos2>,
    pub(super) engineer_open: bool,
    pub(super) engineer_tab: EngineerTab,

    // Real-time stateful 1024-particle physics FX solver & frame dt
    pub(crate) fx_solver: StatefulFxSolver,
    pub(super) last_real_dt_s: f32,

    // Flight & Map KSP 1 HUD toggles + cached staging / solar-system focus / mission summary
    pub(crate) clock: clock::FlightClock,
    pub(crate) flight_paused: bool,
    pub(super) show_ascent_helper: bool,
    pub(super) ascent_helper_user_toggled: bool,
    pub(super) show_telemetry_card: bool,
    pub(super) show_maneuver_planner: bool,
    pub(super) show_fleet_docking: bool,
    pub(crate) target_orbit_alt_m: f64,
    /// `None` = follow active vessel's current SOI primary (`world.body_id`); `Some(id)` = focused body.
    pub(crate) map_focus_body_id: Option<String>,
    pub(super) ordered_solar_bodies: Vec<String>,
    pub(super) cached_flight_dv: Option<VesselDeltaVSummary>,
    pub(crate) map_bg_orbit_cache: MapBgOrbitCache,
    pub(super) last_event_seq: u64,
    pub(super) mission_summary_open: bool,
    pub(super) mission_summary_dismissed: bool,
    pub(super) was_airborne: bool,
    pub(crate) quicksave_path: PathBuf,
    pub(crate) ctl_server: Option<crate::agent_ctl::CtlServer>,

    // Real-time procedural DSP audio engine & edge-detection trackers
    pub(super) audio: AudioEngine,
    pub(super) audio_volume: f32,
    pub(super) audio_muted: bool,
    pub(super) prev_active_engines: usize,
    pub(super) prev_orbit_achieved: bool,
    pub(super) prev_stage_count: usize,
    /// SFS-style HUD mode (`F2`): `0 = Full`, `1 = Minimal`, `2 = Pure Cinematic`; `TRK` / `F3` ground-track window.
    pub hud_mode: u8, pub(super) show_ground_track: bool,
}

impl OrbitalSimApp {
    #[allow(dead_code)]
    pub fn new(cc: &eframe::CreationContext<'_>, data_dir: PathBuf) -> Result<Self, String> {
        Self::new_with_startup(cc, data_dir, StartupScene::Hangar)
    }

    pub fn new_with_startup(cc: &eframe::CreationContext<'_>, data_dir: PathBuf, startup: StartupScene) -> Result<Self, String> {
        Self::new_internal(cc.gl.as_deref(), data_dir, startup, None)
    }

    pub fn new_with_startup_and_ctl(
        cc: &eframe::CreationContext<'_>,
        data_dir: PathBuf,
        startup: StartupScene,
        ctl_server: Option<crate::agent_ctl::CtlServer>,
    ) -> Result<Self, String> {
        Self::new_internal(cc.gl.as_deref(), data_dir, startup, ctl_server)
    }

    pub fn new_headless(data_dir: PathBuf, startup: StartupScene) -> Result<Self, String> {
        Self::new_internal(None, data_dir, startup, None)
    }

    fn new_internal(
        gl: Option<&glow::Context>,
        data_dir: PathBuf,
        startup: StartupScene,
        ctl_server: Option<crate::agent_ctl::CtlServer>,
    ) -> Result<Self, String> {
        let catalog = GameCatalog::load_from_dir(&data_dir).map_err(|e| e.to_string())?;
        let gl_renderer = Arc::new(Mutex::new(match gl { Some(g) => Some(GlSceneRenderer::new(g)?), None => None }));
        let home_radius = catalog.home_body().map(|b| b.radius_m).unwrap_or(600_000.0);
        let hangar = HangarState::new(&catalog);
        let ordered_solar_bodies = build_solar_system_order(&catalog);
        let audio = AudioEngine::try_start();
        let mut career = Self::load_profile(&data_dir,None)?;
        career.sync_catalog(&catalog)?;
        let mut ui_settings = pause_settings::UiSettingsState::load(&data_dir).unwrap_or_else(|e|{eprintln!("Preferences: {e}"); Default::default()});
        ui_settings.career_mode = career.mode == CareerMode::Career;
        let quicksave_path = profiles::quick(&data_dir,career.mode);
        let mut app = Self {
            session_ui: Default::default(), checkpoint: None, demo:None, showcase:None, tour_return:None, perf:Default::default(), layers:(true,true), show_controls:false,
            catalog, data_dir, career, career_tab: career_ui::CareerTab::Science,
            show_career_drawer: false, show_subassemblies: false, subassembly_name_input: "Booster Stage".into(),
            pause_menu_open: false, settings_open: false, ui_settings, interplanetary_plan: None,
            scene: AppScene::Hangar, hangar, world: None, hangar_cam: OrbitCamera::hangar_default(),
            flight_cam: OrbitCamera::flight_default(), map_cam: OrbitCamera::map_default(home_radius),
            gl_renderer, reusable_geo: Arc::new(Mutex::new(SceneGeometry::default())),
            last_frame_instant: Instant::now(), fps_smooth: 60.0, toast_message: "VAB ready".into(),
            dragging_part_id: None, dragging_subtree: None, dragging_root_lift: false,
            cursor_plane_pos: glam::Vec3::ZERO, current_snap: None, hovered_uid: None, hovered_parked_id: None,
            vab_pick_cache: None, angle_snap: true, show_com: false, show_cop: false, paw_anchor: None,
            engineer_open: false, engineer_tab: EngineerTab::Checklist, fx_solver: StatefulFxSolver::new(),
            last_real_dt_s: 1.0 / 60.0, flight_paused: false, show_ascent_helper: true,
            ascent_helper_user_toggled: false, show_telemetry_card: false, show_maneuver_planner: false,
            show_fleet_docking: false, target_orbit_alt_m: 135_000.0, map_focus_body_id: None,
            ordered_solar_bodies, cached_flight_dv: None, map_bg_orbit_cache: MapBgOrbitCache::default(),
            last_event_seq: 0, mission_summary_open: false, mission_summary_dismissed: false,
            clock: clock::FlightClock::default(), was_airborne: false, quicksave_path, ctl_server, audio, audio_volume: ui_settings.audio_volume, audio_muted: ui_settings.audio_muted,
            prev_active_engines: 0, prev_orbit_achieved: false, prev_stage_count: 0, hud_mode: 0, show_ground_track: false,
        };
        app.apply_startup_scene(startup)?;
        if gl.is_some() && startup == StartupScene::Hangar {
            if let Err(e)=app.hangar.enable_autosave(&app.catalog){app.toast_message=e;}
        }
        app.perf.configure(&app.ui_settings,true);
        app.update_quality();
        Ok(app)
    }

    pub(crate) fn apply_startup_scene_pub(&mut self, startup: StartupScene) -> Result<(), String> {
        self.apply_startup_scene(startup)
    }

    pub(crate) fn save_career_pub(&mut self) {
        self.save_career();
    }

    pub(crate) fn run_all_onboard_science_pub(&mut self) -> (usize, f64) {
        self.run_all_onboard_science()
    }

    pub(crate) fn effective_map_focus_id(&self) -> String {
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

    pub(crate) fn set_map_focus(&mut self, body_id: Option<String>) {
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

    pub(crate) fn refresh_flight_dv_cache(&mut self) {
        let g_surf = self
            .world
            .as_ref()
            .map(|w| w.body().surface_gravity_m_s2())
            .or_else(|| self.catalog.home_body().map(|b| b.surface_gravity_m_s2()))
            .unwrap_or(9.81);
        self.cached_flight_dv = Some(analyze_staging(&self.hangar.blueprint, &self.catalog, g_surf));
    }

    pub(super) fn hot_reload_catalog(&mut self) {
        self.audio.trigger(SoundEvent::UiClick);
        match self.catalog.reload() {
            Ok(new_cat) => {
                let mut progress=self.career.clone();
                if let Err(e)=progress.sync_catalog(&new_cat){self.toast_message=e;return;}
                self.career=progress;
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

    pub(crate) fn launch_current_vessel(&mut self) {
        if let Some(sub) = self.dragging_subtree.take() {
            self.hangar.cancel_subtree_grab(sub);
        }
        self.dragging_part_id = None;
        self.dragging_root_lift = false;
        self.current_snap = None;
        self.paw_anchor = None;
        self.vab_pick_cache = None;
        self.fx_solver.reset();

        if let Err(e) = self.catalog.validate_vessel(&self.hangar.blueprint) {
            self.hangar.status_message = format!("Cannot launch invalid vessel: {e}");
            self.audio.trigger(SoundEvent::WarningBeep);
            return;
        }
        match self.launch_checked() {
            Ok(()) => {
                let world=self.world.as_mut().unwrap();
                world.autopilot.target_orbit_alt_m = self.target_orbit_alt_m;
                let body_r = world.body().radius_m;
                self.map_cam = OrbitCamera::map_default(body_r);
                self.flight_cam = OrbitCamera::flight_default();
                self.map_focus_body_id = None;
                self.map_bg_orbit_cache = MapBgOrbitCache::default();
                self.flight_paused = false;
                self.pause_menu_open = false;
                self.interplanetary_plan = None;
                self.prev_active_engines = 0;
                self.prev_orbit_achieved = false;
                self.prev_stage_count = world.vessel.parts.len();
                self.last_event_seq = world.event_seq;
                self.was_airborne = false;
                self.mission_summary_open = false;
                self.mission_summary_dismissed = false;
                self.refresh_flight_dv_cache();
                self.scene = AppScene::Flight;
                self.audio.trigger(SoundEvent::UiClick);
                self.clock = Default::default();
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
            paused: self.flight_paused || self.pause_menu_open,
            in_hangar: false,
            master_volume: self.audio_volume,
            muted: self.audio_muted,
        });
    }

    pub(crate) fn trigger_quicksave(&mut self) {
        self.toast_message=match self.quick_save(){
            Ok(())=>"Quicksaved [F5]".into(),Err(e)=>format!("Quicksave failed: {e}")
        };
    }

    pub(crate) fn trigger_quickload(&mut self) {
        self.toast_message=match self.load_slot(&self.quicksave_path.clone()){
            Ok(())=>self.load_summary(),Err(e)=>format!("Quickload failed: {e}")
        };
    }

    pub(crate) fn apply_ui_settings(&mut self) {
        self.perf.configure(&self.ui_settings,false);
        self.update_quality();
        self.persist_preferences();
        self.audio_volume = self.ui_settings.audio_volume;
        self.audio_muted = self.ui_settings.audio_muted;
        let new_mode = if self.ui_settings.career_mode { CareerMode::Career } else { CareerMode::Sandbox };
        if self.career.mode != new_mode {
            self.request_mode(new_mode);
        }
    }

    fn draw_pause_and_settings_modals(&mut self, ctx: &egui::Context) {
        if self.pause_menu_open && !self.settings_open {
            let vname = self.world.as_ref().map(|w| w.vessel.name.clone()).unwrap_or_else(|| self.hangar.blueprint.name.clone());
            match pause_settings::draw_pause_menu_modal(ctx, &vname, self.scene == AppScene::Map) {
                pause_settings::PauseAction::None => {}
                pause_settings::PauseAction::Resume => { self.pause_menu_open = false; self.audio.trigger(SoundEvent::UiClick); }
                pause_settings::PauseAction::Quicksave => { self.trigger_quicksave(); self.pause_menu_open = false; }
                pause_settings::PauseAction::Quickload => { self.trigger_quickload(); self.pause_menu_open = false; }
                pause_settings::PauseAction::RevertToPad => { self.pause_menu_open = false; self.revert(true); }
                pause_settings::PauseAction::RevertToVab => { self.pause_menu_open = false; self.revert(false); self.audio.trigger(SoundEvent::UiClick); }
                pause_settings::PauseAction::OpenSettings => {
                    self.ui_settings.audio_volume = self.audio_volume;
                    self.ui_settings.audio_muted = self.audio_muted;
                    self.ui_settings.career_mode = self.career.mode == CareerMode::Career;
                    self.settings_open = true;
                    self.audio.trigger(SoundEvent::UiClick);
                }
                pause_settings::PauseAction::QuitApp => self.session_ui.quitting=true,
            }
        }
        if self.settings_open {
            let label=self.quality_label();
            let (changed, close_req) = pause_settings::draw_settings_modal(ctx, &mut self.ui_settings, &label);
            if changed { self.apply_ui_settings(); }
            if close_req { self.settings_open = false; self.audio.trigger(SoundEvent::UiClick); }
        }
    }
}

impl eframe::App for OrbitalSimApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        // Optional pacing. It occurs outside all measured CPU / GPU passes.
        if self.ui_settings.cap>0 {
            let period=std::time::Duration::from_secs_f64(1./f64::from(self.ui_settings.cap));
            if let Some(wait)=period.checked_sub(self.last_frame_instant.elapsed()){ std::thread::sleep(wait); }
        }
        let now = Instant::now();
        let raw=(now-self.last_frame_instant).as_secs_f64();
        let was_tour=self.demo.is_some(); self.showcase_tick(ctx,raw);
        let real_dt=raw.clamp(1e-4,0.05);
        self.last_frame_instant = now;
        self.last_real_dt_s = real_dt as f32;
        self.fps_smooth = self.fps_smooth * 0.92 + (1.0 / raw.max(1e-6)) as f32 * 0.08;

        if ctx.input(|i|i.viewport().close_requested()) && !self.session_ui.confirmed
            && (self.world.is_some() || self.demo.is_some() || self.tour_return.is_some()) {
            ctx.send_viewport_cmd(egui::ViewportCommand::CancelClose);
            self.end_demo(false);
            self.session_ui.quitting = true;
        }
        if !was_tour && self.demo.is_none() && !self.session_ui.modal(){self.handle_keyboard(ctx, real_dt);}
        self.poll_ctl_commands(ctx);

        if matches!(self.scene, AppScene::Flight | AppScene::Map) && !self.flight_paused && !self.pause_menu_open && !self.session_ui.modal() {
            let t0 = Instant::now();
            if let Err(e) = self.advance_flight(Some(real_dt), None) {
                self.flight_paused = true;
                self.toast_message = e;
            }
            if let Some(world) = &mut self.world {
                world.last_step_us = t0.elapsed().as_secs_f64() * 1e6;
                self.perf.simulation_us = world.last_step_us;
            }
        }

        let gui_start=Instant::now();
        self.sync_audio();
        if self.demo.is_none() && (self.hud_mode < 2 || self.scene == AppScene::Hangar) { self.draw_top_bar(ctx); } // Cinematic = bare 3D view
        if self.demo.is_none() && self.scene == AppScene::Hangar { self.draw_vab_left_palette(ctx); }
        let prepare=Instant::now();
        let (viewport_rect, map_vp): (Rect, glam::Mat4) = self.paint_3d_viewport(ctx);
        self.perf.preparation_us=prepare.elapsed().as_secs_f64()*1e6;
        if self.scene == AppScene::Hangar {
            if self.demo.is_none(){self.draw_vab_overlays(ctx, viewport_rect);}
        } else if self.demo.is_none() {
            self.draw_flight_hud(ctx, viewport_rect, map_vp);
        }
        if self.show_career_drawer && (self.hud_mode == 0 || self.scene == AppScene::Hangar) { self.draw_career_window(ctx); }
        self.flight_options(ctx);
        self.draw_pause_and_settings_modals(ctx);
        self.session_dialogs(ctx);
        self.draw_showcase(ctx);
        self.perf.gui_us=gui_start.elapsed().as_secs_f64()*1e6-self.perf.preparation_us;

        ctx.request_repaint();
    }

    fn on_exit(&mut self, gl: Option<&glow::Context>) {
        self.end_demo(false);
        if let Err(e)=self.hangar.save_draft(self.dragging_subtree.as_ref(),true) { eprintln!("{e}"); }
        self.ctl_server = None;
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

pub(super) fn empty_stage_dv(stage_index: u32) -> StageDeltaV {
    StageDeltaV {
        stage_index, wet_mass_kg: 0.0, dry_mass_kg: 0.0, propellant_kg: 0.0,
        thrust_sl_n: 0.0, thrust_vac_n: 0.0, isp_sl_s: 0.0, isp_vac_s: 0.0,
        twr_sl: 0.0, twr_vac: 0.0, dv_sl_m_s: 0.0, dv_vac_m_s: 0.0, burn_time_s: 0.0,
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
