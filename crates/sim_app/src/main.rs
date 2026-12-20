mod agent_ctl;
mod app;
mod ascent_hud;
mod fx_solver;
mod glb_loader;
mod hangar;
mod instanced_gfx;
mod ksp_ui;
mod navball;
mod particles_gfx;
mod quadtree_planet;
mod renderer;
mod scene;

use crate::app::{OrbitalSimApp, StartupScene};
use crate::ascent_hud::compute_ascent_guidance;
use crate::hangar::HangarState;
use crate::scene::{
    build_flight_planet_params, build_flight_scene, build_hangar_scene, build_hangar_scene_v2,
    build_map_planet_params, build_map_scene, OrbitCamera, VabGhostPreview,
};
use sim_audio::{AudioTelemetry, RocketSynth, SoundEvent};
use sim_core::{analyze_staging, AscentPhase, SimWorld};
use sim_data::GameCatalog;
use std::path::PathBuf;
use std::time::Instant;

fn locate_data_dir() -> PathBuf {
    let cwd_data = PathBuf::from("data");
    if cwd_data.join("resources.toml").exists() {
        return cwd_data;
    }
    let manifest_data = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(|p| p.parent())
        .map(|p| p.join("data"))
        .unwrap_or(cwd_data);
    manifest_data
}

fn parse_start_scene(args: &[String]) -> Result<StartupScene, String> {
    let mut i = 1;
    while i < args.len() {
        let arg = &args[i];
        let val = if arg == "--start-scene" {
            let next = args
                .get(i + 1)
                .ok_or_else(|| "Missing value for --start-scene (expected hangar|pad|ascent|orbit|map)".to_string())?;
            i += 1;
            Some(next.as_str())
        } else if let Some(rest) = arg.strip_prefix("--start-scene=") {
            Some(rest)
        } else {
            None
        };

        if let Some(v) = val {
            return crate::agent_ctl::parse_startup_scene_name(v);
        }
        i += 1;
    }
    Ok(StartupScene::Hangar)
}

fn parse_ctl_sock(args: &[String]) -> Result<Option<PathBuf>, String> {
    let mut i = 1;
    while i < args.len() {
        let arg = &args[i];
        if arg == "--ctl-sock" {
            let next = args
                .get(i + 1)
                .ok_or_else(|| "Missing value for --ctl-sock <path>".to_string())?;
            return Ok(Some(PathBuf::from(next)));
        } else if let Some(rest) = arg.strip_prefix("--ctl-sock=") {
            return Ok(Some(PathBuf::from(rest)));
        }
        i += 1;
    }
    Ok(None)
}

/// Headless end-to-end verification exercising TOML load, hot-reload, Hangar VAB + 3D magnetic
/// snapping + `build_hangar_scene_v2`, Launchpad-to-Orbit flight simulation, GPU planet params,
/// procedural DSP audio, and Orbital Map vertex generation without needing a display.
fn run_smoke_test(data_dir: PathBuf) -> Result<(), String> {
    let t_start = Instant::now();
    let catalog = GameCatalog::load_from_dir(&data_dir).map_err(|e| e.to_string())?;
    let reloaded = catalog.reload().map_err(|e| e.to_string())?;
    let body = reloaded.home_body().ok_or("No home body")?;

    // 1. Exercise Hangar/VAB state, open_stack_nodes, magnetic snapping, engineering checks & V2 scene
    let mut hangar = HangarState::new(&reloaded);
    let checks = hangar.run_engineering_checks(&reloaded);
    if checks.is_empty() {
        return Err("Engineering checks produced empty result".into());
    }
    hangar.auto_stage(&reloaded);
    let dv = analyze_staging(&hangar.blueprint, &reloaded, body.surface_gravity_m_s2());
    let open_nodes = hangar.open_stack_nodes(&reloaded);
    if open_nodes.is_empty() {
        return Err("open_stack_nodes produced empty node list".into());
    }
    let ghost = open_nodes.first().map(|&(parent_uid, attach_mode, _)| VabGhostPreview {
        part_id: "tank_methalox_small".into(),
        parent_uid,
        attach_mode,
        local_offset: [0.0, -1.5, 0.0],
        symmetry_count: 1,
        valid: true,
    });
    let hangar_compat_geo = build_hangar_scene(
        &hangar.blueprint,
        &reloaded,
        hangar.selected_uid,
        true,
        &OrbitCamera::hangar_default(),
        16.0 / 9.0,
    );
    if hangar_compat_geo.solid_vertices.is_empty() {
        return Err("Hangar compat 3D scene produced empty vertex buffers".into());
    }
    let hangar_geo = build_hangar_scene_v2(
        &hangar.blueprint,
        &reloaded,
        hangar.selected_uid,
        hangar.blueprint.parts.first().map(|p| p.uid),
        ghost.as_ref(),
        &open_nodes,
        true,
        &OrbitCamera::hangar_default(),
        16.0 / 9.0,
    );
    if hangar_geo.solid_vertices.is_empty()
        || hangar_geo.line_vertices.is_empty()
        || hangar_geo.additive_vertices.is_empty()
    {
        return Err("Hangar V2 3D scene produced empty vertex buffers".into());
    }

    // 2. Launch default orbital_starter and fly full automated ascent to stable orbit
    let mut world = SimWorld::new_on_launchpad(reloaded.clone(), &hangar.blueprint)?;
    let pad_guidance = compute_ascent_guidance(&world, 135_000.0);
    if pad_guidance.phase_label.is_empty() || pad_guidance.action_hint.is_empty() {
        return Err("Ascent guidance produced empty launchpad guidance".into());
    }
    world.autopilot.enabled = true;
    world.autopilot.target_orbit_alt_m = 135_000.0;

    let dt = 1.0 / 60.0;
    let mut ticks = 0usize;
    let t_sim = Instant::now();
    while ticks < 54_000 {
        world.step_physics_tick(dt);
        ticks += 1;
        if world.autopilot.phase == AscentPhase::OrbitAchieved {
            break;
        }
    }
    let sim_elapsed = t_sim.elapsed();
    let us_per_tick = (sim_elapsed.as_secs_f64() * 1e6) / (ticks as f64);

    // Refresh orbital curve, ascent guidance, GPU planet params, and Flight/Map 3D vertex buffers
    world.step_frame(1.0 / 60.0);
    let orbit_guidance = compute_ascent_guidance(&world, 135_000.0);
    if orbit_guidance.phase_label.is_empty() || orbit_guidance.action_hint.is_empty() {
        return Err("Ascent guidance produced empty orbital guidance".into());
    }
    let flight_planet = build_flight_planet_params(&world, 1.0);
    let map_planet = build_map_planet_params(&world, 1.0);
    if !flight_planet.enabled
        || !map_planet.enabled
        || flight_planet.radius <= 0.0
        || map_planet.radius <= 0.0
    {
        return Err("GPU PlanetRenderParams validation failed".into());
    }
    let flight_geo = build_flight_scene(&world, &OrbitCamera::flight_default(), 16.0 / 9.0, 1.0);
    let map_geo = build_map_scene(&world, &OrbitCamera::map_default(body.radius_m), 16.0 / 9.0);
    if flight_geo.solid_vertices.is_empty()
        || map_geo.solid_vertices.is_empty()
        || map_geo.line_vertices.is_empty()
    {
        return Err("Flight or Orbital Map 3D scene produced empty vertex buffers".into());
    }

    // 3. Exercise procedural DSP rocket audio synthesizer (512 samples w/ active throttle + staging)
    let mut synth = RocketSynth::new(48_000.0);
    synth.set_telemetry(AudioTelemetry {
        throttle: 0.85,
        thrust_fraction: 0.90,
        atmo_density_norm: 0.80,
        dynamic_pressure_norm: 0.35,
        mach: 0.95,
        heat_norm: 0.05,
        rcs_active: 0.0,
        paused: false,
        in_hangar: false,
        master_volume: 0.75,
        muted: false,
    });
    synth.trigger(SoundEvent::StageSeparate);
    let mut audio_energy = 0.0_f64;
    for _ in 0..512 {
        let s = synth.next_sample();
        if !s.is_finite() {
            return Err(format!("RocketSynth emitted non-finite audio sample: {s}"));
        }
        audio_energy += (s as f64) * (s as f64);
    }
    if audio_energy <= 1e-6 {
        return Err(format!(
            "RocketSynth rendered silent buffer under active throttle (energy={audio_energy})"
        ));
    }

    let telem = world.telemetry();
    if telem.autopilot_phase != AscentPhase::OrbitAchieved
        || telem.orbit.periapsis_alt_m <= 100_000.0
        || telem.orbit.apoapsis_alt_m <= 100_000.0
        || telem.orbit.eccentricity >= 0.05
    {
        return Err(format!(
            "Smoke test orbit assertion failed: phase={:?} Ap={:.1}km Pe={:.1}km ecc={:.5}",
            telem.autopilot_phase,
            telem.orbit.apoapsis_alt_m / 1000.0,
            telem.orbit.periapsis_alt_m / 1000.0,
            telem.orbit.eccentricity
        ));
    }

    println!("=== orbital-ksp-sim --smoke-test PASS ===");
    println!(
        "Catalog: rev={} | {} bodies | {} resources | {} parts | {} vessels",
        reloaded.revision,
        reloaded.bodies.len(),
        reloaded.resources.len(),
        reloaded.parts.len(),
        reloaded.vessels.len()
    );
    println!(
        "VAB Blueprint '{}': {:.0} m/s vac dV | {:.2} t wet | {} stages | {} open nodes",
        hangar.blueprint.name,
        dv.total_dv_vac_m_s,
        dv.total_wet_mass_kg / 1000.0,
        dv.stages.len(),
        open_nodes.len(),
    );
    println!(
        "Orbit Achieved at T+{:.1}s ({} ticks, {:.2} us/tick): Ap={:.2} km | Pe={:.2} km | Ecc={:.5} | MaxQ={:.2} kPa | Rem dV={:.1} m/s | Debris={}",
        telem.mission_time_s,
        ticks,
        us_per_tick,
        telem.orbit.apoapsis_alt_m / 1000.0,
        telem.orbit.periapsis_alt_m / 1000.0,
        telem.orbit.eccentricity,
        telem.aero.max_q_pa / 1000.0,
        telem.remaining_dv_vac_m_s,
        telem.debris_count,
    );
    println!(
        "3D Geometry Buffers: HangarV2={} tris + {} add | Flight={} tris + {} add | Map={} tris + {} lines",
        hangar_geo.solid_vertices.len() / 3,
        hangar_geo.additive_vertices.len() / 3,
        flight_geo.solid_vertices.len() / 3,
        flight_geo.additive_vertices.len() / 3,
        map_geo.solid_vertices.len() / 3,
        map_geo.line_vertices.len() / 2,
    );
    println!(
        "Subsystems: EngineeringChecks={} | Guidance='{}' -> '{}' | AudioRMS={:.4}",
        checks.len(),
        pad_guidance.phase_label,
        orbit_guidance.phase_label,
        (audio_energy / 512.0).sqrt(),
    );
    println!(
        "Total smoke-test wall time: {:.3}s",
        t_start.elapsed().as_secs_f64()
    );
    Ok(())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    let data_dir = locate_data_dir();

    if args.get(1).map(String::as_str) == Some("ctl") {
        match crate::agent_ctl::run_ctl_cli(&args[2..]) {
            Ok(true) => return Ok(()),
            Ok(false) => std::process::exit(1),
            Err(e) => {
                eprintln!("{{\"ok\":false,\"error\":\"{}\"}}", e.replace('"', "\\\""));
                std::process::exit(1);
            }
        }
    }

    if args.get(1).map(String::as_str) == Some("headless")
        || args.get(1).map(String::as_str) == Some("--headless-script")
    {
        match crate::agent_ctl::run_headless_cli(data_dir, &args[2..]) {
            Ok(true) => return Ok(()),
            Ok(false) => std::process::exit(1),
            Err(e) => {
                eprintln!("{{\"ok\":false,\"error\":\"{}\"}}", e.replace('"', "\\\""));
                std::process::exit(1);
            }
        }
    }

    if args.iter().any(|a| a == "--smoke-test" || a == "--smoke") {
        run_smoke_test(data_dir).map_err(|e| format!("Smoke test failed: {e}"))?;
        return Ok(());
    }

    let start_scene = parse_start_scene(&args)?;
    let ctl_sock_path = parse_ctl_sock(&args)?;
    let ctl_server = match ctl_sock_path {
        Some(p) => Some(crate::agent_ctl::CtlServer::bind(p)?),
        None => None,
    };

    let tour=args.iter().any(|a|a=="--demo");
    let showcase=args.iter().any(|a|a=="--showcase");
    let native_options = eframe::NativeOptions {
        vsync: !args.iter().any(|a|a=="--no-vsync"),
        viewport: egui::ViewportBuilder::default()
            .with_title("orbital-ksp-sim — Clean-Room Spaceflight Simulator")
            .with_inner_size([1360.0, 840.0])
            .with_min_inner_size([960.0, 620.0]),
        depth_buffer: 24,
        multisampling: 0, // MSAA is handled inside the HDR scene framebuffer.
        ..Default::default()
    };

    let mut ctl_server_opt = ctl_server;
    eframe::run_native(
        "orbital-ksp-sim",
        native_options,
        Box::new(move |cc| {
            cc.egui_ctx.set_visuals(egui::Visuals::dark());
            let mut app=OrbitalSimApp::new_with_startup_and_ctl(
                    cc,
                    data_dir.clone(),
                    start_scene,
                    ctl_server_opt.take(),
                )
                .expect("Failed to initialize orbital-ksp-sim");
            if showcase {app.begin_showcase();} else if tour {app.begin_demo();}
            Ok(Box::new(app))
        }),
    )?;

    Ok(())
}
