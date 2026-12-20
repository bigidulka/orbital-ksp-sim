use super::*;
use std::time::Duration;

type Prepared = std::thread::JoinHandle<Option<SimWorld>>;
pub(crate) struct Demo {
    prepared: [Option<Prepared>; 2],
    start: Instant,
    index: usize,
    scene: AppScene,
    world: Option<SimWorld>,
    career: CareerState,
    hangar: HangarState,
    checkpoint: Option<sessions::Checkpoint>,
    cameras: [OrbitCamera; 3],
    paused: bool,
    hud: u8,
}

const CUTS: [(f32, &str); 9] = [
    (0., "Assembly hall"),
    (12., "Vehicle integration"),
    (23., "Ignition"),
    (35., "Stage separation"),
    (45., "Terran orbit"),
    (55., "Selene  /  Highlands"),
    (67., "Ares  /  Canyon flight"),
    (78., "Atmospheric entry"),
    (86., "Splashdown"),
];

#[derive(Default)]
pub(crate) struct Perf {
    pub(super) level: u8,
    mode: super::quality::Mode,
    target: u16,
    pub(super) cost_us: f64,
    pressure: f64,
    last_gpu: u64,
    fast: f64,
    slow: f64,
    stats: crate::renderer::frame_stats::FrameStats,
    pub capture: Option<PathBuf>,
    pub simulation_us: f64,
    pub gpu_us: [f64; 3],
    pub gui_us: f64,
    pub preparation_us: f64,
    pub batches: usize,
    pub terrain_triangles: usize,
}
impl Perf {
    pub fn scale(&self) -> f32 {
        [1., 1., 1., 1., 1., 0.95, 0.9, 0.85][self.level as usize]
    }
    pub(super) fn configure(&mut self, s: &super::pause_settings::UiSettingsState, reset: bool) {
        if reset || self.mode != s.mode || self.target != s.target_fps {
            // Changing the budget restarts the counters, never jump back
            // to full resolution while an overloaded renderer catches up.
            if reset || self.mode != s.mode {
                self.level = s.mode.level();
            }
            self.mode = s.mode;
            self.target = s.target_fps;
            self.pressure = 1.;
            self.fast = 0.;
            self.slow = 0.;
        }
    }
    pub(super) fn reason(&self) -> &'static str {
        if self.mode != super::quality::Mode::Auto {
            "фиксировано"
        } else if self.level == 0 {
            "полное качество"
        } else if self.fast > 0. {
            "возврат деталей"
        } else if self.level == 7 {
            "предел 85%"
        } else {
            "нагрузка кадра"
        }
    }
    fn observe(&mut self, wall: f64, cpu: f64, gpu: Option<(u64, [f64; 5])>) -> bool {
        // Never feed presentation time into the workload estimate. Wall time
        // only governs hysteresis. Do not reuse stale asynchronous GPU replies.
        let gpu = gpu.filter(|(id, _)| *id > self.last_gpu);
        if let Some((id, _)) = gpu {
            self.last_gpu = id;
        }
        self.cost_us = cpu.max(gpu.map_or(0., |(_, parts)| parts.iter().sum::<f64>()));
        if self.mode != super::quality::Mode::Auto {
            return false;
        }
        let budget = 1e6 / f64::from(self.target.max(1));
        let dt = wall.clamp(0., 0.05);
        // Filter isolated stalls (shader upload, screenshots, window resize)
        // without counting absent GPU replies as idle samples.
        if gpu.is_none() && self.last_gpu != 0 && cpu <= budget {
            return false;
        }
        let fraction = (self.cost_us / budget).min(2.);
        self.pressure += (fraction - self.pressure) * (1. - (-dt / 0.18).exp());
        if self.pressure > 1.05 {
            self.slow += dt;
            self.fast = (self.fast - 2. * dt).max(0.);
        } else {
            self.slow = (self.slow - 2. * dt).max(0.);
            self.fast = if self.pressure < 0.78 {
                self.fast + dt
            } else {
                (self.fast - 2. * dt).max(0.)
            };
        }
        let old = self.level;
        if self.slow >= 0.5 {
            self.level = (self.level + 1).min(7);
            self.fast = 0.;
            self.slow = 0.;
        } else if self.fast >= 3. {
            self.level = self.level.saturating_sub(1);
            self.fast = 0.;
            self.slow = 0.;
        }
        old != self.level
    }
    pub fn frame_id(&self) -> u64 {
        self.stats.id()
    }
    pub fn start_recording(&mut self) {
        self.stats.start();
    }
    pub fn stop_recording(&mut self) {
        self.stats.stop();
    }
    pub fn report(&self) -> String {
        self.stats.report(self.level, self.scale())
    }
}

impl OrbitalSimApp {
    pub(crate) fn update_quality(&mut self) {
        let l = self.perf.level;
        crate::quadtree_planet::set_surface_quality(3 - l.min(3));
        if let Ok(guard) = self.gl_renderer.lock() {
            if let Some(r) = guard.as_ref() {
                r.set_graphics_settings(GraphicsSettings {
                    render_scale: self.perf.scale(),
                    msaa_samples: if l >= 4 {
                        1
                    } else if l >= 3 {
                        self.ui_settings.msaa_samples.min(2)
                    } else {
                        self.ui_settings.msaa_samples
                    },
                    shadows_enabled: self.ui_settings.shadows_enabled && l < 4,
                    ssao_enabled: self.ui_settings.ssao_enabled && l < 3,
                    bloom_scale: self.ui_settings.bloom_scale
                        * if l >= 4 {
                            0.0
                        } else if l >= 2 {
                            0.6
                        } else {
                            1.
                        },
                });
            }
        }
    }
    pub(super) fn prepare_burn_scene(&mut self, world: &mut SimWorld, orbit: bool) {
        if let Some(task) = self
            .demo
            .as_mut()
            .and_then(|d| d.prepared[orbit as usize].take())
        {
            if let Ok(Some(w)) = task.join() {
                *world = w;
                return;
            }
        }
        super::startup::integrate_to_scene(world, orbit);
    }

    pub(crate) fn begin_demo(&mut self) {
        if self.tour_return.is_some() {
            self.end_demo(false);
            return;
        }
        if self.demo.is_some() {
            return;
        }
        if self.dragging_subtree.is_some() || self.dragging_part_id.is_some() {
            self.toast_message = "Finish the current move first".into();
            return;
        }
        // Render the opening shots while two independent stock flights reach their marks.
        let prepared = std::array::from_fn(|i| {
            let catalog = self.catalog.clone();
            let target = self.target_orbit_alt_m;
            std::thread::Builder::new()
                .name("tour-flight".into())
                .spawn(move || {
                    let bp = catalog.vessels.get("orbital_starter")?;
                    let mut w = SimWorld::new_on_launchpad(catalog.clone(), bp).ok()?;
                    w.autopilot.target_orbit_alt_m = target;
                    super::startup::integrate_to_scene(&mut w, i == 1);
                    Some(w)
                })
                .ok()
        });
        self.demo = Some(Demo {
            prepared,
            start: Instant::now(),
            index: usize::MAX,
            scene: self.scene,
            hangar: std::mem::replace(&mut self.hangar, HangarState::new(&self.catalog)),
            world: self.world.take(),
            career: std::mem::take(&mut self.career),
            checkpoint: self.checkpoint.take(),
            cameras: [
                self.hangar_cam.clone(),
                self.flight_cam.clone(),
                self.map_cam.clone(),
            ],
            paused: self.flight_paused,
            hud: self.hud_mode,
        });
        self.hud_mode = 2;
        self.show_controls = false;
        self.show_career_drawer = false;
        self.pause_menu_open = false;
        self.settings_open = false;
        self.show_subassemblies = false;
        self.advance_demo();
    }
    pub(crate) fn end_demo(&mut self, take: bool) {
        if take && self.demo.is_none() {
            return;
        }
        let Some(old) = self.demo.take().or_else(|| self.tour_return.take()) else {
            return;
        };
        self.reset_flight_view();
        if !take {
            self.scene = old.scene;
            self.hangar = old.hangar;
            self.world = old.world;
            self.career = old.career;
            self.checkpoint = old.checkpoint;
            [self.hangar_cam, self.flight_cam, self.map_cam] = old.cameras;
            self.flight_paused = old.paused;
            self.hud_mode = old.hud;
        } else {
            self.tour_return = Some(old);
            self.hud_mode = 0;
            self.career.mode = CareerMode::Sandbox;
        }
        self.ui_settings.career_mode = self.career.mode == CareerMode::Career;
        self.vab_pick_cache = None;
        self.refresh_flight_dv_cache();
    }
    pub(crate) fn seek_demo(&mut self, t: f32) {
        if let Some(d) = self.demo.as_mut() {
            d.start = Instant::now() - Duration::from_secs_f32(t.clamp(0., 90.));
            d.index = usize::MAX;
            self.advance_demo();
        }
    }
    fn enter_shot(&mut self, index: usize) -> Result<(), String> {
        self.fx_solver.reset();
        self.flight_paused = false;
        self.flight_cam = OrbitCamera::flight_default();
        match index {
            0 | 1 => {
                self.scene = AppScene::Hangar;
                self.hangar.load_preset(
                    if index == 0 {
                        "starship_heavy_2stage"
                    } else {
                        "orbital_starter"
                    },
                    &self.catalog,
                );
                self.hangar_cam = OrbitCamera::hangar_default();
            }
            2 => {
                self.apply_startup_scene(StartupScene::Pad)?;
                let w = self.world.as_mut().unwrap();
                w.vessel.throttle = 1.;
                w.trigger_stage();
            }
            3 => {
                self.apply_startup_scene(StartupScene::Ascent)?;
                let w = self.world.as_mut().unwrap();
                w.trigger_stage();
                w.vessel.throttle = 0.85;
            }
            4 => {
                self.apply_startup_scene(StartupScene::Orbit)?;
                self.flight_paused = false;
            }
            5 | 6 => {
                self.apply_startup_scene(StartupScene::Pad)?;
                let id = if index == 5 { "selene" } else { "ares" };
                let b = self.catalog.body(id).ok_or("Missing terrain body")?.clone();
                let up = if index == 5 {
                    glam::DVec3::new(0.22961351, -0.39874907, 0.88784955)
                } else {
                    glam::DVec3::new(0.28016269, 0.73727734, 0.61476092)
                }
                .normalize();
                let h = if index == 5 { 3900.0_f64 } else { 4700.0_f64 };
                let r =
                    b.radius_m + h.max(sim_core::terrain_height_at(&b, up, glam::DVec3::X) + 1200.);
                let v = glam::DVec3::Y.cross(up).normalize() * if index == 5 { 380. } else { 220. };
                let w = self.world.as_mut().unwrap();
                w.trigger_stage();
                w.trigger_stage();
                w.vessel.throttle = 0.;
                for p in &mut w.vessel.parts {
                    p.engine_active = false;
                    p.current_throttle = 0.;
                }
                w.debris.clear();
                self.apply_teleport_state(b, up * r, v, v)?;
                self.flight_paused = false;
            }
            7 => {
                self.apply_startup_scene(StartupScene::Reentry)?;
                let w = self.world.as_mut().unwrap();
                w.vessel.parts.retain(|p| {
                    p.part_id.starts_with("pod_")
                        || p.part_id.starts_with("parachute")
                        || p.part_id.starts_with("heat_shield")
                });
                w.vessel.mark_mass_dirty();
                w.vessel.recompute_mass_properties(&w.catalog);
                self.flight_paused = false;
            }
            _ => {
                self.apply_startup_scene(StartupScene::Pad)?;
                let w = self.world.as_mut().unwrap();
                w.vessel.parts.retain(|p| {
                    p.part_id == "pod_mk1"
                        || p.part_id.starts_with("parachute")
                        || p.part_id.starts_with("heat_shield")
                });
                w.vessel.mark_mass_dirty();
                w.vessel.recompute_mass_properties(&w.catalog);
                let b = w.body().clone();
                let up = glam::DQuat::from_rotation_y(0.025) * glam::DVec3::X;
                let pos = up * (b.radius_m + 6.);
                let vel = (glam::DVec3::Y * b.angular_velocity_rad_s()).cross(pos) - up * 3.;
                self.apply_teleport_state(b, pos, vel, up)?;
                let w = self.world.as_mut().unwrap();
                for p in &mut w.vessel.parts {
                    if p.part_id.starts_with("parachute") {
                        p.parachute_deployed = true;
                        p.parachute_deploy_frac = 1.;
                    }
                }
            }
        }
        Ok(())
    }
    fn advance_demo(&mut self) {
        let Some(d) = self.demo.as_ref() else { return };
        let t = d.start.elapsed().as_secs_f32();
        if t >= 90. {
            self.end_demo(false);
            return;
        }
        let idx = CUTS.partition_point(|(s, _)| *s <= t) - 1;
        if idx != d.index {
            if let Err(e) = self.enter_shot(idx) {
                self.end_demo(false);
                self.toast_message = e;
                return;
            }
            self.demo.as_mut().unwrap().index = idx;
        }
        let u = (t - CUTS[idx].0) / (CUTS.get(idx + 1).map_or(90., |c| c.0) - CUTS[idx].0);
        let smooth = u * u * (3. - 2. * u);
        if idx <= 1 {
            if idx == 1 {
                let Some(b) = self
                    .catalog
                    .vessels
                    .get("orbital_starter")
                    .filter(|b| !b.parts.is_empty())
                else {
                    self.end_demo(false);
                    return;
                };
                let count = (1 + ((u * 1.35).min(1.) * (b.parts.len() - 1) as f32) as usize)
                    .min(b.parts.len());
                if count != self.hangar.blueprint.parts.len() {
                    self.hangar.blueprint = b.clone();
                    self.hangar.blueprint.parts.truncate(count);
                    self.hangar.revision = self.hangar.revision.wrapping_add(1);
                }
            }
            self.hangar_cam.yaw = -0.55 + smooth * 1.75;
            self.hangar_cam.pitch = 0.10 + u * 0.14;
            self.hangar_cam.target.y = if idx == 0 {
                -7. + smooth * 7.
            } else {
                -0.8 - 4.8 * smooth
            };
            self.hangar_cam.distance = if idx == 0 {
                22. - smooth * 10.
            } else {
                9. + smooth * 13.
            };
        } else {
            let (dist, pitch, start) = match idx {
                2 => (35., 0.26, 0.3),
                3 => (48., 0.2, 0.8),
                4 => (14., 0.35, 0.5),
                5 => (17., 0.40, 0.9),
                6 => (19., 0.36, 1.85),
                7 => (9., 0.12, 0.9),
                _ => (22., 0.35, 0.),
            };
            self.flight_cam.yaw = start + smooth * 0.91;
            self.flight_cam.distance = dist * (1. - 0.25 * smooth);
            self.flight_cam.pitch = pitch + 0.12 * smooth;
        }
    }
    pub(super) fn showcase_tick(&mut self, ctx: &egui::Context, dt: f64) {
        // The new wall interval ends here. Its counters describe the
        // previous update/paint, before applying this frame's adaptive level.
        if let Ok(g) = self.reusable_geo.try_lock() {
            self.perf.batches = g.instanced_batches.len();
            self.perf.terrain_triangles = g.quadtree_surface_indices.len() / 3;
        }
        let perf = &mut self.perf;
        let frame_scale = perf.scale();
        perf.stats.close_previous(
            dt,
            [perf.simulation_us, perf.preparation_us, perf.gui_us],
            perf.level,
            frame_scale,
            perf.batches,
            perf.terrain_triangles,
        );
        let mut cpu = perf.simulation_us + perf.preparation_us + perf.gui_us;
        let mut gpu = None;
        perf.simulation_us = 0.; // no stale physics time on pause or in the VAB
        if let Ok(g) = self.gl_renderer.try_lock() {
            if let Some(r) = g.as_ref() {
                cpu += perf.stats.collect(r);
                gpu = r.gpu_sample();
                perf.gpu_us = r.gpu_us();
            }
        }
        if self.perf.observe(dt, cpu, gpu) {
            self.update_quality();
        }
        if self.perf.capture.is_some() {
            if let Some(img) = ctx.input(|i| {
                i.events.iter().find_map(|e| {
                    if let egui::Event::Screenshot { image, .. } = e {
                        Some(image.clone())
                    } else {
                        None
                    }
                })
            }) {
                let path = self.perf.capture.take().unwrap();
                let save = || -> Result<(), String> {
                    let f = std::fs::File::create_new(&path).map_err(|e| e.to_string())?;
                    let mut enc = png::Encoder::new(f, img.size[0] as u32, img.size[1] as u32);
                    enc.set_color(png::ColorType::Rgba);
                    enc.set_depth(png::BitDepth::Eight);
                    let mut w = enc.write_header().map_err(|e| e.to_string())?;
                    w.write_image_data(bytemuck::cast_slice(&img.pixels))
                        .map_err(|e| e.to_string())
                };
                self.toast_message = save().err().unwrap_or_else(|| "Screenshot saved".into());
            }
        }
        if ctx.input(|i| i.key_pressed(egui::Key::F6)) && self.demo.is_none() {
            self.begin_demo();
        }
        if self.demo.is_some() {
            if ctx.input(|i| i.key_pressed(egui::Key::Escape)) {
                self.end_demo(false);
            } else if ctx.input(|i| i.key_pressed(egui::Key::Enter)) {
                self.end_demo(true);
            } else {
                self.advance_demo();
            }
        }
    }
    pub(super) fn draw_showcase(&mut self, ctx: &egui::Context) {
        if self.tour_return.is_some() {
            egui::Area::new(egui::Id::new("return_tour"))
                .anchor(egui::Align2::CENTER_TOP, [0., 46.])
                .order(egui::Order::Foreground)
                .show(ctx, |ui| {
                    if ui
                        .button("Practice flight    /    Return to your session   F6")
                        .clicked()
                    {
                        self.end_demo(false);
                    }
                });
            return;
        }
        let Some(d) = self.demo.as_ref() else {
            self.draw_showcase_bar(ctx);
            return;
        };
        let t = d.start.elapsed().as_secs_f32();
        let mut take = None;
        egui::Area::new(egui::Id::new("tour"))
            .anchor(egui::Align2::LEFT_BOTTOM, [24., -24.])
            .order(egui::Order::Foreground)
            .show(ctx, |ui| {
                egui::Frame::new()
                    .fill(Color32::from_black_alpha(185))
                    .inner_margin(14.)
                    .corner_radius(8.)
                    .show(ui, |ui| {
                        ui.set_width(300.);
                        ui.label(
                            egui::RichText::new(format!(
                                "ORBITAL    /    {:02}   —   {}",
                                d.index + 1,
                                CUTS[d.index].1
                            ))
                            .color(KSP_CYAN)
                            .strong(),
                        );
                        ui.add_space(6.);
                        ui.add(
                            egui::ProgressBar::new(t / 90.)
                                .desired_height(3.)
                                .fill(KSP_CYAN),
                        );
                        ui.add_space(6.);
                        ui.horizontal(|ui| {
                            if ui.button("Take control  ↵").clicked() {
                                take = Some(true);
                            }
                            if ui.button("Return  Esc").clicked() {
                                take = Some(false);
                            }
                        });
                    });
            });
        if let Some(choice) = take {
            self.end_demo(choice);
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ShowcaseSpot {
    Pad,
    Station,
    Docking,
    Selene,
    Ares,
    Reentry,
    Vab,
}

pub(crate) struct ShowcaseState {
    pub active: ShowcaseSpot,
    pub collapsed: bool,
    pub pad_id: u64,
    pub station_id: u64,
    pub ferry_id: u64,
    pub selene_id: u64,
    pub ares_id: u64,
    pub reentry_id: u64,
}

fn spawn_showcase_vessel(
    world: &mut SimWorld,
    catalog: &GameCatalog,
    vessel_key: &str,
    fallback_key: &str,
    body_id: &str,
    pos: glam::DVec3,
    vel: glam::DVec3,
    rot: glam::DQuat,
    landed: bool,
) -> Option<u64> {
    let bp = catalog
        .vessels
        .get(vessel_key)
        .or_else(|| catalog.vessels.get(fallback_key))
        .or_else(|| catalog.vessels.values().next())?;
    let mut v = sim_core::Vessel::from_blueprint(bp, catalog).ok()?;
    v.pos = pos;
    v.vel = vel;
    v.rot = rot;
    v.landed = landed;
    v.throttle = 0.0;
    v.mark_mass_dirty();
    v.recompute_mass_properties(catalog);
    Some(world.universe.spawn_background_vessel(body_id.to_string(), v, false))
}

impl OrbitalSimApp {
    /// Launch a single persistent live Showcase world containing vessels at:
    /// Terran Pad, LEO Station & Docking Ferry, Selene orbit, Ares orbit, and Terran Reentry.
    pub(crate) fn begin_showcase(&mut self) {
        if self.demo.is_some() {
            self.end_demo(false);
        }
        let catalog = self.catalog.clone();
        let pad_key = if catalog.vessels.contains_key("orbital_starter") {
            "orbital_starter"
        } else {
            catalog
                .vessels
                .keys()
                .next()
                .map(String::as_str)
                .unwrap_or("orbital_starter")
        };
        self.hangar.load_preset(pad_key, &catalog);
        let mut world = match SimWorld::new_on_launchpad(catalog.clone(), &self.hangar.blueprint) {
            Ok(w) => w,
            Err(e) => {
                self.toast_message = format!("Showcase failed: {e}");
                return;
            }
        };
        world.autopilot.target_orbit_alt_m = self.target_orbit_alt_m;
        let pad_id = world.universe.active_vessel_id;

        // 1. Terran LEO: haven_station + dawn_ferry ~120 m behind for immediate docking
        let terran = world.body().clone();
        let leo_alt = 135_000.0;
        let leo_r = terran.radius_m + leo_alt;
        let leo_v = (terran.mu_m3_s2 / leo_r).sqrt();
        let st_pos = glam::DVec3::new(leo_r, 0.0, 0.0);
        let st_vel = glam::DVec3::new(0.0, 0.0, -leo_v);
        let station_id = spawn_showcase_vessel(
            &mut world,
            &catalog,
            "haven_station",
            "orbital_starter",
            &terran.id,
            st_pos,
            st_vel,
            glam::DQuat::IDENTITY,
            false,
        )
        .unwrap_or(pad_id);

        let ferry_pos = st_pos + glam::DVec3::new(0.0, 0.0, 120.0);
        let ferry_id = spawn_showcase_vessel(
            &mut world,
            &catalog,
            "dawn_ferry",
            "orbital_starter",
            &terran.id,
            ferry_pos,
            st_vel,
            glam::DQuat::from_rotation_x(-std::f64::consts::FRAC_PI_2),
            false,
        )
        .unwrap_or(pad_id);

        // 2. Moon Selene: moon_lander_demo in low circular orbit
        let selene_id = if let Some(selene) = catalog.body("selene").cloned() {
            let r = selene.radius_m + 15_000.0;
            let v = (selene.mu_m3_s2 / r).sqrt();
            spawn_showcase_vessel(
                &mut world,
                &catalog,
                "moon_lander_demo",
                "orbital_starter",
                "selene",
                glam::DVec3::new(r, 0.0, 0.0),
                glam::DVec3::new(0.0, 0.0, -v),
                glam::DQuat::IDENTITY,
                false,
            )
            .unwrap_or(pad_id)
        } else {
            pad_id
        };

        // 3. Mars Ares: moraine_scout in low circular orbit
        let ares_id = if let Some(ares) = catalog.body("ares").cloned() {
            let r = ares.radius_m + 45_000.0;
            let v = (ares.mu_m3_s2 / r).sqrt();
            spawn_showcase_vessel(
                &mut world,
                &catalog,
                "moraine_scout",
                "orbital_starter",
                "ares",
                glam::DVec3::new(r, 0.0, 0.0),
                glam::DVec3::new(0.0, 0.0, -v),
                glam::DQuat::IDENTITY,
                false,
            )
            .unwrap_or(pad_id)
        } else {
            pad_id
        };

        // 4. Atmospheric reentry capsule at Terran (32.5 km, Mach ~6.8)
        let up = glam::DVec3::X;
        let east = glam::DVec3::NEG_Z;
        let re_pos = up * (terran.radius_m + 32_500.0);
        let re_vel = east * 2_250.0 - up * 240.0;
        let re_nose = (-re_vel.normalize() * 0.85 + up * 0.52).normalize();
        let re_rot = glam::DQuat::from_rotation_arc(glam::DVec3::Y, re_nose);
        let reentry_id = spawn_showcase_vessel(
            &mut world,
            &catalog,
            "selene_return",
            "orbital_starter",
            &terran.id,
            re_pos,
            re_vel,
            re_rot,
            false,
        )
        .unwrap_or(pad_id);

        let body_r = terran.radius_m;
        world.step_frame(1.0 / 60.0);
        self.world = Some(world);
        self.showcase = Some(ShowcaseState {
            active: ShowcaseSpot::Pad,
            collapsed: false,
            pad_id,
            station_id,
            ferry_id,
            selene_id,
            ares_id,
            reentry_id,
        });
        self.career.mode = CareerMode::Sandbox;
        self.ui_settings.career_mode = false;
        self.map_cam = OrbitCamera::map_default(body_r);
        self.flight_cam = OrbitCamera::flight_default();
        self.map_focus_body_id = None;
        self.fx_solver.reset();
        self.flight_paused = false;
        self.pause_menu_open = false;
        self.settings_open = false;
        self.scene = AppScene::Flight;
        self.refresh_flight_dv_cache();
        self.toast_message =
            "Showcase: единый живой мир запущен (G — авто-орбита, панель сверху)".into();
    }

    pub(crate) fn showcase_switch(&mut self, spot: ShowcaseSpot) {
        let Some(st) = self.showcase.as_mut() else {
            return;
        };
        st.active = spot;
        if spot == ShowcaseSpot::Vab {
            self.scene = AppScene::Hangar;
            self.audio.trigger(SoundEvent::UiClick);
            return;
        }
        let target_id = match spot {
            ShowcaseSpot::Pad => st.pad_id,
            ShowcaseSpot::Station => st.station_id,
            ShowcaseSpot::Docking => st.ferry_id,
            ShowcaseSpot::Selene => st.selene_id,
            ShowcaseSpot::Ares => st.ares_id,
            ShowcaseSpot::Reentry => st.reentry_id,
            ShowcaseSpot::Vab => unreachable!(),
        };
        let station_id = st.station_id;
        let Some(w) = self.world.as_mut() else {
            return;
        };
        match w.switch_to_vessel(target_id) {
            Ok(name) => {
                if spot == ShowcaseSpot::Docking {
                    w.universe.target_vessel_id = Some(station_id);
                    w.refresh_rendezvous();
                }
                self.fx_solver.reset();
                self.flight_cam = OrbitCamera::flight_default();
                self.flight_cam.distance = match spot {
                    ShowcaseSpot::Pad => 28.0,
                    ShowcaseSpot::Station => 24.0,
                    ShowcaseSpot::Docking => 18.0,
                    ShowcaseSpot::Selene => 16.0,
                    ShowcaseSpot::Ares => 16.0,
                    ShowcaseSpot::Reentry => 18.0,
                    ShowcaseSpot::Vab => 22.0,
                };
                self.scene = AppScene::Flight;
                self.flight_paused = false;
                self.map_focus_body_id = None;
                self.refresh_flight_dv_cache();
                self.audio.trigger(SoundEvent::UiClick);
                self.toast_message = format!("Showcase: {name}");
            }
            Err(e) => {
                self.toast_message = format!("Switch failed: {e}");
            }
        }
    }

    pub(crate) fn showcase_auto_orbit(&mut self) {
        self.showcase_switch(ShowcaseSpot::Pad);
        if let Some(w) = self.world.as_mut() {
            w.autopilot.enabled = true;
            w.autopilot.target_orbit_alt_m = self.target_orbit_alt_m;
            w.vessel.throttle = 1.0;
            if w.vessel.landed {
                w.trigger_stage();
            }
            self.flight_paused = false;
            self.toast_message = "Авто-вывод на орбиту запущен (G — перехват)".into();
        }
    }

    pub(super) fn draw_showcase_bar(&mut self, ctx: &egui::Context) {
        if self.demo.is_some() {
            return;
        }
        let Some(st) = self.showcase.as_ref() else {
            return;
        };
        let active = st.active;
        let collapsed = st.collapsed;
        let mut action: Option<ShowcaseSpot> = None;
        let mut toggle_collapse = false;
        let mut auto_orbit = false;
        let mut exit_showcase = false;

        egui::Area::new(egui::Id::new("showcase_bar"))
            .anchor(egui::Align2::CENTER_TOP, [0.0, 42.0])
            .order(egui::Order::Foreground)
            .show(ctx, |ui| {
                egui::Frame::new()
                    .fill(Color32::from_black_alpha(205))
                    .stroke(egui::Stroke::new(1.0_f32, KSP_CYAN.gamma_multiply(0.55)))
                    .inner_margin(egui::Margin::symmetric(8, 4))
                    .corner_radius(6.0)
                    .show(ui, |ui| {
                        ui.horizontal(|ui| {
                            ui.spacing_mut().item_spacing = egui::Vec2::new(4.0, 0.0);
                            if ui
                                .small_button(if collapsed {
                                    "▸ Showcase"
                                } else {
                                    "▾ Showcase"
                                })
                                .clicked()
                            {
                                toggle_collapse = true;
                            }
                            if !collapsed {
                                let items = [
                                    (ShowcaseSpot::Pad, "Старт"),
                                    (ShowcaseSpot::Station, "Орбита/Станция"),
                                    (ShowcaseSpot::Docking, "Стыковка"),
                                    (ShowcaseSpot::Selene, "Луна Selene"),
                                    (ShowcaseSpot::Ares, "Марс Ares"),
                                    (ShowcaseSpot::Reentry, "Вход"),
                                    (ShowcaseSpot::Vab, "Ангар VAB"),
                                ];
                                for (spot, label) in items {
                                    if ui.selectable_label(active == spot, label).clicked() {
                                        action = Some(spot);
                                    }
                                }
                                ui.separator();
                                if ui.small_button("Авто-орбита").clicked() {
                                    auto_orbit = true;
                                }
                                if ui
                                    .small_button("×")
                                    .on_hover_text("Закрыть Showcase")
                                    .clicked()
                                {
                                    exit_showcase = true;
                                }
                            }
                        });
                    });
            });

        if toggle_collapse {
            if let Some(st) = self.showcase.as_mut() {
                st.collapsed = !st.collapsed;
            }
        }
        if auto_orbit {
            self.showcase_auto_orbit();
        }
        if let Some(spot) = action {
            self.showcase_switch(spot);
        }
        if exit_showcase {
            self.showcase = None;
        }
    }
}

#[cfg(test)]
mod pacing_tests {
    use super::*;
    #[test]
    fn presentation_wait_never_buys_lower_quality() {
        let mut p = Perf::default();
        p.configure(&Default::default(), true);
        for hz in [60., 120., 410.] {
            for i in 1..=800 {
                assert!(!p.observe(1. / hz, 800., Some((i, [110.; 5]))));
                assert_eq!(p.level, 0);
            }
            p.last_gpu = 0;
        }
    }
    #[test]
    fn repeated_answer_and_short_spike_do_not_cause_a_step() {
        let mut p = Perf::default();
        p.configure(&Default::default(), true);
        for _ in 0..180 {
            assert!(!p.observe(1. / 60., 800., Some((1, [5000.; 5]))));
        }
        assert_eq!(p.level, 0);
    }
    #[test]
    fn sustained_load_degrades_then_delayed_recovery_restores_native() {
        let mut p = Perf::default();
        p.configure(&Default::default(), true);
        for i in 1..=720 {
            p.observe(1. / 120., 900., Some((i, [3000.; 5])));
            assert!(p.scale() >= 0.85);
        }
        assert_eq!(p.scale(), 0.85);
        p.configure(
            &super::super::pause_settings::UiSettingsState {
                target_fps: 60,
                ..Default::default()
            },
            false,
        );
        assert_eq!(p.level, 7);
        for i in 721..950 {
            p.observe(1. / 120., 900., Some((i, [400.; 5])));
        }
        assert_eq!(p.scale(), 0.85);
        for i in 950..3800 {
            p.observe(1. / 120., 900., Some((i, [400.; 5])));
        }
        assert_eq!(p.level, 0);
        p.configure(&Default::default(), false);
        for _ in 0..100 {
            p.observe(1. / 60., 18_000., None);
        }
        assert!(p.level > 0);
        let mut s = super::super::pause_settings::UiSettingsState::default();
        s.mode = super::super::quality::Mode::Native;
        p.configure(&s, false);
        for _ in 0..200 {
            p.observe(1. / 60., 20_000., None);
        }
        assert_eq!(p.level, 0);
    }
}
