//! Agent Control & Verification CLI + Live Unix-Socket IPC Bridge (`V12-W1`).
//! Pure `std::os::unix::net` + single-line JSON (`{"ok":true,...}` / `{"ok":false,"error":"..."}`).

use crate::app::{AppScene, MapBgOrbitCache, OrbitalSimApp, StartupScene};
use crate::hangar::SnapTarget;
use crate::scene::OrbitCamera;
use eframe::egui;
use glam::{DQuat, DVec3, Vec3};
use sim_core::{
    analyze_staging, plan_interplanetary_transfer, sample_atmosphere, terrain_height_at,
    CareerMode, KeplerianElements, SasMode, SimWorld, WarpMode,
};
use sim_core::craft::rescale_attach_offset;
use sim_data::{AttachMode, AttachNodeKind, BodyDef, GameCatalog, PartDef, PartInstance, PartScale, VesselBlueprint};
use std::fmt::Write as _;
use std::io::{self, BufRead, BufReader, Write};
#[cfg(unix)]
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::{Path, PathBuf};
#[cfg(unix)]
use std::time::Duration;

/// Non-blocking Unix domain socket server polled once per frame inside `OrbitalSimApp::update`.
#[cfg(unix)]
pub struct CtlServer { listener: UnixListener, sock_path: PathBuf }

#[cfg(unix)]
impl CtlServer {
    pub fn bind(sock_path: PathBuf) -> Result<Self, String> {
        if let Some(p) = sock_path.parent().filter(|p| !p.as_os_str().is_empty()) { std::fs::create_dir_all(p).map_err(|e| format!("create socket dir '{}': {e}", p.display()))?; }
        if sock_path.exists() { let _ = std::fs::remove_file(&sock_path); }
        let listener = UnixListener::bind(&sock_path).map_err(|e| format!("bind '{}': {e}", sock_path.display()))?;
        listener.set_nonblocking(true).map_err(|e| format!("nonblocking socket: {e}"))?;
        Ok(Self { listener, sock_path })
    }

    pub fn poll_pending(&self, max_cmds: usize) -> Vec<(UnixStream, String)> {
        let mut out = Vec::new();
        for _ in 0..max_cmds {
            match self.listener.accept() {
                Ok((stream, _)) => {
                    let _ = stream.set_nonblocking(false);
                    let _ = stream.set_read_timeout(Some(Duration::from_millis(1500)));
                    let _ = stream.set_write_timeout(Some(Duration::from_millis(1500)));
                    let mut line = String::new();
                    if BufReader::new(&stream).read_line(&mut line).is_ok() { out.push((stream, line.trim().to_string())); }
                }
                Err(e) if e.kind() == io::ErrorKind::WouldBlock => break,
                Err(_) => break,
            }
        }
        out
    }

    pub fn reply(mut stream: UnixStream, json_line: &str) { let _ = writeln!(stream, "{json_line}"); let _ = stream.flush(); }
}

#[cfg(unix)]
impl Drop for CtlServer {
    fn drop(&mut self) { let _ = std::fs::remove_file(&self.sock_path); }
}

/// Stub control server on non-Unix platforms (Windows).
#[cfg(not(unix))]
pub struct CtlServer;

#[cfg(not(unix))]
impl CtlServer {
    pub fn bind(_sock_path: PathBuf) -> Result<Self, String> {
        Err("Unix domain socket control server is only supported on Unix platforms".into())
    }

    pub fn poll_pending(&self, _max_cmds: usize) -> Vec<((), String)> {
        Vec::new()
    }

    pub fn reply(_stream: (), _json_line: &str) {}
}

/// Send one command line to a live GUI instance over `sock_path` and return its JSON response.
#[cfg(unix)]
pub fn send_ctl_command(sock_path: &Path, command_line: &str) -> Result<String, String> {
    let mut stream = UnixStream::connect(sock_path).map_err(|e| format!("connect '{}': {e}", sock_path.display()))?;
    let _ = stream.set_read_timeout(Some(Duration::from_secs(30)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(5)));
    writeln!(stream, "{}", command_line.trim()).map_err(|e| format!("send: {e}"))?;
    stream.flush().map_err(|e| format!("flush: {e}"))?;
    let mut resp = String::new();
    BufReader::new(stream).read_line(&mut resp).map_err(|e| format!("read reply: {e}"))?;
    let trimmed = resp.trim().to_string();
    if trimmed.is_empty() { Err("Empty response from sim_app ctl server".into()) } else { Ok(trimmed) }
}

#[cfg(not(unix))]
pub fn send_ctl_command(_sock_path: &Path, _command_line: &str) -> Result<String, String> {
    Err("Unix domain socket control client is only supported on Unix platforms".into())
}

pub fn run_ctl_cli(args: &[String]) -> Result<bool, String> {
    let (mut sock_path, mut cmd_tokens, mut i) = (None, Vec::new(), 0);
    while i < args.len() {
        let a = &args[i];
        if a == "--sock" || a == "--ctl-sock" { sock_path = Some(PathBuf::from(args.get(i + 1).ok_or("Missing value for --sock")?)); i += 2; }
        else if let Some(r) = a.strip_prefix("--sock=").or_else(|| a.strip_prefix("--ctl-sock=")) { sock_path = Some(PathBuf::from(r)); i += 1; }
        else { cmd_tokens.push(a.clone()); i += 1; }
    }
    let sock = sock_path.ok_or("Usage: sim_app ctl --sock <path> <command...>")?;
    if cmd_tokens.is_empty() { return Err("Missing command for `sim_app ctl`".into()); }
    let reply = send_ctl_command(&sock, &join_tokens_quoted(&cmd_tokens))?;
    println!("{reply}");
    Ok(reply_is_ok(&reply))
}

pub fn run_headless_cli(data_dir: PathBuf, args: &[String]) -> Result<bool, String> {
    let (mut start_scene, mut read_stdin, mut commands, mut i) = (StartupScene::Hangar, false, Vec::new(), 0);
    while i < args.len() {
        let a = &args[i];
        if a == "--stdin" || a == "-" { read_stdin = true; i += 1; }
        else if a == "--start-scene" { start_scene = parse_startup_scene_name(args.get(i + 1).ok_or("Missing value for --start-scene")?)?; i += 2; }
        else if let Some(rest) = a.strip_prefix("--start-scene=") { start_scene = parse_startup_scene_name(rest)?; i += 1; }
        else { commands.push(a.clone()); i += 1; }
    }
    if read_stdin {
        for line_res in io::stdin().lock().lines() {
            let line = line_res.map_err(|e| format!("stdin read error: {e}"))?;
            let t = line.trim();
            if !t.is_empty() && !t.starts_with('#') { commands.push(t.to_string()); }
        }
    }
    if commands.is_empty() { return Err("Usage: sim_app headless [--start-scene <preset>] [--stdin | \"<cmd1>\" ...]".into()); }
    let mut app = OrbitalSimApp::new_headless(data_dir, start_scene)?;
    let mut all_ok = true;
    for cmd in &commands {
        let (reply, quit) = app.execute_ctl_command(cmd, None);
        println!("{reply}");
        if !reply_is_ok(&reply) { all_ok = false; }
        if quit { break; }
    }
    Ok(all_ok)
}

pub fn parse_startup_scene_name(raw: &str) -> Result<StartupScene, String> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "hangar" | "vab" => Ok(StartupScene::Hangar), "pad" | "launchpad" => Ok(StartupScene::Pad),
        "liftoff" => Ok(StartupScene::Liftoff), "ascent" | "flight" => Ok(StartupScene::Ascent),
        "orbit" => Ok(StartupScene::Orbit), "reentry" => Ok(StartupScene::Reentry),
        "map" => Ok(StartupScene::Map), "sol" | "solar" => Ok(StartupScene::SolarMap),
        other => Err(format!("Unknown start_scene '{other}' (expected hangar|pad|liftoff|ascent|orbit|reentry|map|sol)")),
    }
}

pub fn reply_is_ok(reply: &str) -> bool { reply.trim_start().starts_with("{\"ok\":true") }

fn join_tokens_quoted(tokens: &[String]) -> String {
    let mut out = String::new();
    for (idx, t) in tokens.iter().enumerate() {
        if idx > 0 { out.push(' '); }
        if t.is_empty() || t.chars().any(char::is_whitespace) {
            out.push('"');
            for ch in t.chars() { if ch == '"' || ch == '\\' { out.push('\\'); } out.push(ch); }
            out.push('"');
        } else { out.push_str(t); }
    }
    out
}

pub fn tokenize_command(line: &str) -> Result<Vec<String>, String> {
    let (mut tokens, mut cur, mut in_tok, mut quote) = (Vec::new(), String::new(), false, None);
    let mut chars = line.chars().peekable();
    while let Some(c) = chars.next() {
        if let Some(q) = quote {
            if c == '\\' && q == '"' { if let Some(n) = chars.next() { cur.push(n); } }
            else if c == q { quote = None; } else { cur.push(c); }
        } else if c == '"' || c == '\'' { quote = Some(c); in_tok = true; }
        else if c.is_whitespace() { if in_tok { tokens.push(std::mem::take(&mut cur)); in_tok = false; } }
        else { cur.push(c); in_tok = true; }
    }
    if quote.is_some() { return Err("Unterminated quote in command".into()); }
    if in_tok { tokens.push(cur); }
    Ok(tokens)
}

fn j_str(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""), '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"), '\r' => out.push_str("\\r"), '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => { let _ = write!(out, "\\u{:04x}", c as u32); }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn j_f64(v: f64) -> String { if v.is_finite() { format!("{:.4}", if v.abs() < 1e-12 { 0.0 } else { v }) } else { "null".into() } }
fn j_opt_str(v: Option<&str>) -> String { v.map(j_str).unwrap_or_else(|| "null".into()) }
fn j_opt_u64(v: Option<u64>) -> String { v.map(|n| n.to_string()).unwrap_or_else(|| "null".into()) }
fn j_opt_f64(v: Option<f64>) -> String { v.map(j_f64).unwrap_or_else(|| "null".into()) }
fn ok_msg(msg: &str) -> String { format!("{{\"ok\":true,\"message\":{}}}", j_str(msg)) }
fn err_msg(msg: &str) -> String { format!("{{\"ok\":false,\"error\":{}}}", j_str(msg)) }

fn parse_bool(s: &str, toggle_cur: Option<bool>) -> Result<bool, String> {
    match s.to_ascii_lowercase().as_str() {
        "on" | "1" | "true" => Ok(true),
        "off" | "0" | "false" => Ok(false),
        "toggle" if toggle_cur.is_some() => Ok(!toggle_cur.unwrap()),
        other => Err(format!("Expected on|off{}, got '{other}'", if toggle_cur.is_some() { "|toggle" } else { "" })),
    }
}

fn parse_f64(args: &[String], idx: usize, name: &str) -> Result<f64, String> {
    let raw = args.get(idx).ok_or_else(|| format!("Missing argument <{name}>"))?;
    let v: f64 = raw.parse().map_err(|_| format!("Invalid float for <{name}>: '{raw}'"))?;
    if !v.is_finite() { Err(format!("Non-finite value for <{name}>")) } else { Ok(v) }
}

fn parse_u64(args: &[String], idx: usize, name: &str) -> Result<u64, String> {
    let raw = args.get(idx).ok_or_else(|| format!("Missing argument <{name}>"))?;
    raw.parse::<u64>().map_err(|_| format!("Invalid integer for <{name}>: '{raw}'"))
}

fn compute_attach_offset(parent: &PartDef, new_def: &PartDef, mode: AttachMode) -> [f64; 3] {
    match mode {
        AttachMode::Top => [0.0,
            parent.node(AttachNodeKind::Top).map(|n| n.offset[1]).unwrap_or(0.5 * parent.dimensions.height)
            + new_def.node(AttachNodeKind::Bottom).map(|n| -n.offset[1]).unwrap_or(0.5 * new_def.dimensions.height), 0.0],
        AttachMode::Bottom | AttachMode::Root => [0.0,
            parent.node(AttachNodeKind::Bottom).map(|n| n.offset[1]).unwrap_or(-0.5 * parent.dimensions.height)
            + new_def.node(AttachNodeKind::Top).map(|n| -n.offset[1]).unwrap_or(-0.5 * new_def.dimensions.height), 0.0],
        AttachMode::Radial => {
            let pr = parent.dimensions.radius_top.max(parent.dimensions.radius_bottom);
            let nr = new_def.node(AttachNodeKind::Radial).map(|n| n.offset[0].abs())
                .unwrap_or(new_def.dimensions.radius_top.max(new_def.dimensions.radius_bottom) * 0.85);
            [pr + nr, 0.0, 0.0]
        }
    }
}

fn blank_pod_blueprint(pod_id: &str, catalog: &GameCatalog) -> VesselBlueprint {
    VesselBlueprint {
        name: "Untitled Rocket".into(), description: "Custom VAB assembly".into(),
        target_body_id: catalog.home_body().map(|b| b.id.clone()).unwrap_or_else(|| "terran".into()),
        parts: vec![PartInstance {
            uid: 1, part_id: pod_id.into(), parent_uid: None, attach_mode: AttachMode::Root,
            local_offset: [0.0; 3], local_rotation_deg: [0.0; 3], symmetry_count: 1, stage_index: 0, fuel_fill_ratio: 1.0, radius_scale: 1.0, height_scale: 1.0,
        }],
    }
}

impl OrbitalSimApp {
    /// Drain pending Unix-socket commands on the GUI thread once per frame.
    pub fn poll_ctl_commands(&mut self, ctx: &egui::Context) {
        let pending = match self.ctl_server.as_ref() { Some(srv) => srv.poll_pending(16), None => return };
        for (stream, line) in pending {
            let (reply, quit) = self.execute_ctl_command(&line, Some(ctx));
            CtlServer::reply(stream, &reply);
            if quit { ctx.send_viewport_cmd(egui::ViewportCommand::Close); break; }
        }
    }

    /// Execute one control command line. Returns `(json_line, should_quit)`.
    pub fn execute_ctl_command(&mut self, line: &str, ctx: Option<&egui::Context>) -> (String, bool) {
        let tokens = match tokenize_command(line) { Ok(t) => t, Err(e) => return (err_msg(&e), false) };
        if tokens.is_empty() { return (err_msg("Empty command"), false); }
        let (cmd, args, mut quit) = (tokens[0].to_ascii_lowercase(), &tokens[1..], false);
        let res = match cmd.as_str() {
            "demo" => (|| {
                match args.first().map(String::as_str).unwrap_or("start"){
                    "start"=>self.begin_demo(),"stop"=>self.end_demo(false),"take"=>self.end_demo(true),
                    "seek"=>{let t=parse_f64(args,1,"seconds")?;self.begin_demo();self.seek_demo(t as f32);}
                    _=>return Err("Use demo start|stop|take|seek <seconds>".into())
                }
                Ok(ok_msg(if self.demo.is_some(){"Tour active"}else{"Tour stopped"}))
            })(),
            "screenshot" => (|| {
                let ctx=ctx.ok_or("Requires a GUI session")?;
                let path=PathBuf::from(args.first().ok_or("Usage: screenshot <path.png>")?);
                if path.extension().and_then(|v|v.to_str())!=Some("png") || path.exists() || self.perf.capture.is_some() {return Err("Choose a new .png file and wait for pending captures".into());}
                self.perf.capture=Some(path);
                ctx.send_viewport_cmd(egui::ViewportCommand::Screenshot(Default::default()));
                Ok(ok_msg("Capture queued"))
            })(),
            "hud" => {
                match args.first().map(String::as_str) {
                    Some(mode @ ("full" | "minimal" | "cinematic")) if args.len() == 1 => {
                        self.hud_mode = match mode { "full" => 0, "minimal" => 1, _ => 2 };
                        Ok(ok_msg(mode))
                    }
                    _ => Err("Usage: hud <full|minimal|cinematic>".into()),
                }
            }
            "layers" => (||{
                let layer=args.first().ok_or("Usage: layers both|hot|steam|off")?;
                self.layers=match layer.as_str(){
                    "both"=>(true,true), "hot"=>(true,false), "steam"=>(false,true), "off"=>(false,false),
                    _=>return Err("Use layers both|hot|steam|off".into()),
                };
                Ok(ok_msg(layer))
            })(),
            "quality" => self.set_quality(args.first().map(String::as_str).unwrap_or("auto")),
            "pacing" => (||{
                let target=parse_u64(args,0,"target FPS")?;
                let cap=parse_u64(args,1,"limit FPS")?;
                if !(30..=360).contains(&target) || (cap!=0 && !(30..=360).contains(&cap)){return Err("Use pacing <30..360> <0|30..360>".into())}
                self.ui_settings.target_fps=target as u16;
                self.ui_settings.cap=cap as u16;
                self.apply_ui_settings();
                Ok(ok_msg("Frame pacing applied"))
            })(),
            "sound" => (||{
                let muted=parse_bool(args.first().ok_or("Usage: sound <muted> <volume>")?,None)?;
                let vol=parse_f64(args,1,"Volume")?;
                if !(0.0..=1.0).contains(&vol){return Err("Volume must be 0..1".into())}
                self.ui_settings.audio_muted=muted;
                self.ui_settings.audio_volume=vol as f32;
                self.apply_ui_settings();
                Ok(ok_msg("Sound applied"))
            })(),
            "benchmark" => {
                match args.first().map(String::as_str).unwrap_or("report"){
                    "start"=>{self.perf.start_recording();Ok(self.perf.report())},
                    "stop"=>{self.perf.stop_recording();Ok(self.perf.report())},
                    "report"=>Ok(self.perf.report()),
                    _=>Err("Use benchmark start|stop|report".into())
                }
            },
            "clock_probe" => self.clock_probe(),
            "state" => Ok(self.build_state_json()),
            "quit" => { self.session_ui.confirmed=true; quit = true; if let Some(c) = ctx { c.send_viewport_cmd(egui::ViewportCommand::Close); } Ok(ok_msg("Closing sim_app")) }
            "scene" | "start_scene" | "pause" | "pause_menu" | "settings" | "cam" | "map_focus" | "graphics" => self.dispatch_ui_cmd(&cmd, args),
            "vab_save" | "vab_save_as" | "vab_list" | "vab_load"
            | "vab_preset" | "vab_new" | "vab_attach" | "vab_grab" | "vab_park" | "vab_unpark" | "vab_rotate"
            | "vab_lift_root" | "vab_reroot" | "vab_delete" | "vab_undo" | "vab_redo" | "vab_save_subasm"
            | "vab_load_subasm" | "vab_scale_tank" | "launch" => self.dispatch_vab_cmd(&cmd, args),
            _ => self.dispatch_flight_cmd(&cmd, args),
        };
        match res { Ok(json) => (json, quit), Err(e) => (err_msg(&e), false) }
    }

    /// Project the actual particles submitted for the preceding paused frame.
    /// No simulated steps, synthetic markers, or readback from a GPU buffer.
    fn clock_probe(&self) -> Result<String, String> {
        if self.scene != AppScene::Flight || !self.flight_paused || self.ctl_server.is_none() {
            return Err("clock_probe requires a paused live flight".into());
        }
        let t = self.world.as_ref().ok_or("No flight")?.mission_time_s;
        let phases = crate::renderer::planet_gfx::wave_phases(t);
        let scene = self.reusable_geo.lock().map_err(|_| "Scene unavailable")?;
        let mut out = format!(r#"{{"ok":true,"met_s":{t},"wave_phase_rad":{phases:?},"clouds":["#);
        let mut comma = "";
        for (i,p) in scene.particles.iter()
            .filter(|p| p.params[3] == crate::particles_gfx::PARTICLE_KIND_CLOUD).enumerate()
        {
            let clip = scene.view_proj * glam::Vec3::from_array(p.pos).extend(1.);
            if !clip.is_finite() || clip.w <= 0. { continue; }
            let u = 0.5 + 0.5 * clip.x / clip.w;
            let v = 0.5 - 0.5 * clip.y / clip.w;
            if !(0.0..=1.0).contains(&u) || !(0.0..=1.0).contains(&v) { continue; }
            let radius = scene.view_proj.row(1).truncate().length() * p.radius * 0.5 / clip.w;
            write!(out, r#"{comma}{{"id":{i},"seed":{},"uv":[{u},{v}],"radius_v":{radius}}}"#, p.params[0]).unwrap();
            comma = ",";
        }
        out.push_str("]}");
        Ok(out)
    }

    /// Full structured single-line JSON `state` snapshot.
    pub fn build_state_json(&self) -> String {
        let scene_s = match self.scene { AppScene::Hangar => "Hangar", AppScene::Flight => "Flight", AppScene::Map => "Map" };
        let g_home = self.catalog.home_body().map(|b| b.surface_gravity_m_s2()).unwrap_or(9.81);
        let dv = analyze_staging(&self.hangar.blueprint, &self.catalog, g_home);
        let pad_twr = dv.stages.first().map(|s| s.twr_sl).unwrap_or(0.0);
        let held_part = self.dragging_part_id.as_deref().or_else(|| self.dragging_subtree.as_ref().map(|s| s.root_part_id.as_str()));
        let held_sub = self.dragging_subtree.as_ref().map(|s| s.parts.len()).unwrap_or(0);
        let rot = self.hangar.held_rotation_deg;
        let mut out = String::with_capacity(1400);
        let _ = write!(
            out,
            "{{\"ok\":true,\"scene\":{},\"paused\":{},\"pause_menu_open\":{},\"settings_open\":{},\"fps\":{},\"map_focus\":{},\"vab\":{{\"vessel_name\":{},\"part_count\":{},\"selected_uid\":{},\"parked_count\":{},\"held_part\":{},\"held_subtree_parts\":{},\"held_rot_deg\":[{},{},{}],\"total_dv_vac\":{},\"wet_mass_kg\":{},\"pad_twr\":{},\"open_nodes\":{}}},",
            j_str(scene_s), self.flight_paused, self.pause_menu_open, self.settings_open, j_f64(self.fps_smooth as f64), j_str(&self.effective_map_focus_id()),
            j_str(&self.hangar.blueprint.name), self.hangar.blueprint.parts.len(), j_opt_u64(self.hangar.selected_uid),
            self.hangar.parked_subtrees.len(), j_opt_str(held_part), held_sub,
            j_f64(rot[0] as f64), j_f64(rot[1] as f64), j_f64(rot[2] as f64),
            j_f64(dv.total_dv_vac_m_s), j_f64(dv.total_wet_mass_kg), j_f64(pad_twr), self.hangar.open_stack_nodes(&self.catalog).len(),
        );
        if let Some(w) = &self.world {
            let t = w.telemetry();
            let dir_bf = (DQuat::from_rotation_y(-w.planet_rotation_rad()) * w.vessel.pos.normalize_or(DVec3::X)).normalize_or(DVec3::X);
            let ground_h = terrain_height_at(w.body(), dir_bf, w.launchpad_up_body_fixed);
            let com_bot = (w.vessel.mass_props.com_body.y - w.vessel.mass_props.bottom_extent_m).max(0.5);
            let agl_m = (t.altitude_m - ground_h - com_bot).max(0.0);
            let warp_mode = match t.warp_mode { WarpMode::Physics => "Physics", WarpMode::OnRails => "OnRails" };
            let enc = w.current_encounter.as_ref().or_else(|| w.maneuver_prediction.as_ref().and_then(|p| p.encounter.as_ref())).map(|e| e.target_body_id.as_str());
            let batt = if t.power.ec_capacity > 1e-6 { (t.power.ec_stored / t.power.ec_capacity * 100.0).clamp(0.0, 100.0) } else { 0.0 };
            let max_temp = w.vessel.parts.iter().map(|p| p.temperature_k).fold(t.aero.max_part_temp_k, f64::max);
            let _ = write!(
                out,
                "\"flight\":{{\"body_id\":{},\"met_s\":{},\"alt_m\":{},\"agl_m\":{},\"ap_m\":{},\"pe_m\":{},\"ecc\":{},\"speed_srf\":{},\"speed_orb\":{},\"mach\":{},\"q_pa\":{},\"heat_flux_w_m2\":{},\"max_temp_k\":{},\"throttle\":{},\"thrust_n\":{},\"twr\":{},\"sas_mode\":{},\"autopilot_enabled\":{},\"autopilot_phase\":{},\"warp_factor\":{},\"warp_mode\":{},\"warp_target_met_s\":{},\"landed\":{},\"splashed\":{},\"destroyed\":{},\"legs_deployed\":{},\"solar_deployed\":{},\"rcs_enabled\":{},\"nbody\":{},\"suicide_burn\":{},\"remaining_dv_vac\":{},\"part_count\":{},\"debris_count\":{},\"vessel_count\":{},\"maneuver_dv\":{},\"encounter_body\":{},\"battery_pct\":{},\"pitch_deg\":{},\"heading_deg\":{}}},",
                j_str(&t.body_id), j_f64(t.mission_time_s), j_f64(t.altitude_m), j_f64(agl_m),
                j_f64(t.orbit.apoapsis_alt_m), j_f64(t.orbit.periapsis_alt_m), j_f64(t.orbit.eccentricity),
                j_f64(t.surface_speed_m_s), j_f64(t.orbital_speed_m_s), j_f64(t.aero.mach),
                j_f64(t.aero.dynamic_pressure_pa), j_f64(t.aero.heat_flux_w_m2), j_f64(max_temp),
                j_f64(w.vessel.throttle), j_f64(t.thrust_n), j_f64(t.twr_current),
                j_str(t.sas_mode.to_tag()), t.autopilot_enabled, j_str(t.autopilot_phase.label()),
                j_f64(t.warp_factor), j_str(warp_mode), j_opt_f64(w.warp_target_met_s),
                t.landed, t.splashed, t.vessel_destroyed, t.landing_legs_deployed, w.solar_deployed,
                t.rcs_enabled, w.use_nbody_integrator, w.suicide_burn_enabled, j_f64(w.remaining_vessel_dv_vac()),
                w.vessel.parts.len(), t.debris_count, t.tracked_vessel_count,
                j_opt_f64(t.maneuver_remaining_dv_m_s), j_opt_str(enc), j_f64(batt), j_f64(t.pitch_deg), j_f64(t.heading_deg),
            );
        } else { out.push_str("\"flight\":null,"); }
        let mode_s = match self.career.mode { CareerMode::Sandbox => "Sandbox", CareerMode::Career => "Career" };
        let done = self.career.contracts.iter().filter(|c| c.completed).count();
        let _ = write!(
            out,
            "\"career\":{{\"mode\":{},\"science\":{},\"funds\":{},\"contracts_done\":{},\"contracts_total\":{},\"flags_count\":{}}},\"graphics\":{{\"msaa\":{},\"shadows\":{},\"ssao\":{},\"bloom\":{}}},\"display\":{},\"toast\":{}}}",
            j_str(mode_s), j_f64(self.career.science_points), j_f64(self.career.funds), done, self.career.contracts.len(), self.career.flags.len(),
            self.ui_settings.msaa_samples, self.ui_settings.shadows_enabled, self.ui_settings.ssao_enabled,
            j_f64(self.ui_settings.bloom_scale as f64), self.display_state(), j_str(&self.toast_message),
        );
        out
    }

    fn dispatch_ui_cmd(&mut self, cmd: &str, args: &[String]) -> Result<String, String> {
        match cmd {
            "scene" => {
                let s = args.first().ok_or("Usage: scene <hangar|flight|map>")?;
                match s.to_ascii_lowercase().as_str() {
                    "hangar" | "vab" => self.scene = AppScene::Hangar,
                    "flight" | "map" => {
                        if self.world.is_none() { self.launch_current_vessel(); if self.world.is_none() { return Err(self.hangar.status_message.clone()); } }
                        self.scene = if s.eq_ignore_ascii_case("map") { AppScene::Map } else { AppScene::Flight };
                    }
                    other => return Err(format!("Unknown scene '{other}' (expected hangar|flight|map)")),
                }
                Ok(ok_msg(&format!("Scene set to {:?}", self.scene)))
            }
            "start_scene" => {
                let preset = parse_startup_scene_name(args.first().ok_or("Usage: start_scene <hangar|pad|liftoff|ascent|orbit|reentry|map|sol>")?)?;
                self.clock = Default::default();
                self.flight_paused = false; self.pause_menu_open = false;
                if preset == StartupScene::Hangar { self.scene = AppScene::Hangar; self.world = None; self.toast_message = "VAB ready".into(); }
                else { self.apply_startup_scene_pub(preset)?; }
                Ok(ok_msg(&format!("Loaded startup scene {preset:?}")))
            }
            "pause" => {
                self.clock = Default::default();
                self.flight_paused = parse_bool(args.first().map(String::as_str).unwrap_or("toggle"), Some(self.flight_paused))?;
                Ok(format!("{{\"ok\":true,\"paused\":{}}}", self.flight_paused))
            }
            "pause_menu" => {
                self.pause_menu_open = parse_bool(args.first().ok_or("Usage: pause_menu <on|off>")?, None)?;
                Ok(format!("{{\"ok\":true,\"pause_menu_open\":{}}}", self.pause_menu_open))
            }
            "settings" => {
                self.settings_open = parse_bool(args.first().ok_or("Usage: settings <on|off>")?, None)?;
                Ok(format!("{{\"ok\":true,\"settings_open\":{}}}", self.settings_open))
            }
            "cam" => {
                if args.len() < 3 { return Err("Usage: cam <yaw_rad> <pitch_rad> <distance> [target_y]".into()); }
                let (yaw, pitch, dist) = (parse_f64(args, 0, "yaw_rad")? as f32, (parse_f64(args, 1, "pitch_rad")? as f32).clamp(-1.54, 1.54), (parse_f64(args, 2, "distance")? as f32).max(0.5));
                let ty = if args.len() >= 4 { Some(parse_f64(args, 3, "target_y")? as f32) } else { None };
                let cam = match self.scene { AppScene::Hangar => &mut self.hangar_cam, AppScene::Flight => &mut self.flight_cam, AppScene::Map => &mut self.map_cam };
                cam.yaw = yaw; cam.pitch = pitch; cam.distance = dist;
                if let Some(y) = ty { cam.target.y = y; }
                Ok(ok_msg("Camera updated"))
            }
            "map_focus" => {
                let arg = args.first().ok_or("Usage: map_focus <body_id|vessel>")?;
                if arg.eq_ignore_ascii_case("vessel") { self.set_map_focus(None); return Ok(ok_msg(&format!("Map focus: vessel ({})", self.effective_map_focus_id()))); }
                let id = arg.to_ascii_lowercase();
                if self.catalog.body(&id).is_none() { return Err(format!("Unknown body_id '{id}'")); }
                self.set_map_focus(Some(id.clone()));
                Ok(ok_msg(&format!("Map focus: {id}")))
            }
            "graphics" => {
                if args.len() < 4 { return Err("Usage: graphics <msaa_2_or_4> <shadows_0_or_1> <ssao_0_or_1> <bloom_f32>".into()); }
                let msaa = parse_u64(args, 0, "msaa")? as i32;
                if msaa != 2 && msaa != 4 { return Err(format!("msaa must be 2 or 4, got {msaa}")); }
                let shadows=parse_bool(&args[1],None)?;
                let ssao=parse_bool(&args[2],None)?;
                let bloom=parse_f64(args, 3, "bloom_f32")?;
                if !bloom.is_finite(){return Err("Invalid bloom".into())}
                self.ui_settings.msaa_samples=msaa;
                self.ui_settings.shadows_enabled=shadows;
                self.ui_settings.ssao_enabled=ssao;
                self.ui_settings.bloom_scale=(bloom as f32).clamp(0.0,1.5);
                self.apply_ui_settings();
                Ok(ok_msg("Graphics settings applied"))
            }
            _ => Err(format!("Unknown UI command '{cmd}'")),
        }
    }

    fn dispatch_vab_cmd(&mut self, cmd: &str, args: &[String]) -> Result<String, String> {
        match cmd {
            "vab_preset" => {
                let key = args.first().ok_or("Usage: vab_preset <preset_slug>")?;
                self.load_vab_design(key, false)?;
                Ok(ok_msg(&self.hangar.status_message))
            }
            "vab_save" | "vab_save_as" | "vab_load" => {
                let id = if cmd == "vab_load" {
                    if args.len() != 1 { return Err("Usage: vab_load <blueprint_id>".into()); }
                    self.load_vab_design(&args[0], true)?;
                    args[0].clone()
                } else {
                    let title = (!args.is_empty()).then(|| args.join(" "));
                    self.save_vab_design(title, cmd == "vab_save_as")?
                };
                let bp = &self.hangar.blueprint;
                Ok(format!("{{\"ok\":true,\"id\":{},\"name\":{},\"parts\":{}}}", j_str(&id), j_str(&bp.name), bp.parts.len()))
            }
            "vab_list" => {
                let mut entries = Vec::new();
                for (id, design) in self.list_vab_designs()? {
                    entries.push(match design {
                        Ok(bp) => format!("{{\"id\":{},\"name\":{},\"parts\":{}}}", j_str(&id), j_str(&bp.name), bp.parts.len()),
                        Err(e) => format!("{{\"id\":{},\"error\":{}}}", j_str(&id), j_str(&e)),
                    });
                }
                Ok(format!("{{\"ok\":true,\"blueprints\":[{}]}}", entries.join(",")))
            }
            "vab_new" => {
                let pod = args.first().ok_or("Usage: vab_new <pod_id>")?;
                if self.catalog.part(pod).is_none() { return Err(format!("Unknown pod part '{pod}'")); }
                self.dragging_part_id = None; self.dragging_subtree = None;
                self.hangar.new_blank(&self.catalog);
                self.hangar.blueprint = blank_pod_blueprint(pod, &self.catalog);
                self.hangar.selected_uid = Some(1); self.hangar.revision = self.hangar.revision.wrapping_add(1);
                self.hangar.status_message = format!("Started new blank rocket with '{pod}'."); self.vab_pick_cache = None;
                Ok(ok_msg(&self.hangar.status_message))
            }
            "vab_attach" => {
                if args.len() < 2 { return Err("Usage: vab_attach <part_id> <top|bottom|radial> [parent_uid]".into()); }
                let (part_id, new_def) = (&args[0], self.catalog.part(&args[0]).ok_or_else(|| format!("Unknown part '{}'", args[0]))?.clone());
                let mode = match args[1].to_ascii_lowercase().as_str() {
                    "top" => AttachMode::Top, "bottom" => AttachMode::Bottom, "radial" => AttachMode::Radial,
                    other => return Err(format!("Unknown attach mode '{other}' (expected top|bottom|radial)")),
                };
                let parent_uid = if args.len() >= 3 { parse_u64(args, 2, "parent_uid")? } else {
                    self.hangar.selected_uid.filter(|u| self.hangar.blueprint.parts.iter().any(|p| p.uid == *u))
                        .or_else(|| self.hangar.blueprint.parts.last().map(|p| p.uid)).ok_or("Vessel has no parent part")?
                };
                let p_inst = self.hangar.blueprint.parts.iter().find(|p| p.uid == parent_uid).ok_or_else(|| format!("Parent uid #{parent_uid} not found"))?;
                let p_def = self.catalog.part(&p_inst.part_id).ok_or_else(|| format!("Parent part '{}' missing", p_inst.part_id))?;
                let (one, ps) = (PartScale::UNIT, p_inst.scale_for(p_def));
                let snap = SnapTarget {
                    parent_uid, attach_mode: mode, world_pos: Vec3::ZERO,
                    local_offset: rescale_attach_offset(compute_attach_offset(p_def, &new_def, mode), mode, [0.0; 3], (p_def, one, ps), (&new_def, one, one)),
                    symmetry_count: if mode == AttachMode::Radial { self.hangar.symmetry_count.max(1) } else { 1 },
                    is_stack_node: mode != AttachMode::Radial,
                };
                self.hangar.attach_at_snap(part_id, &snap, &self.catalog);
                self.hangar.reset_held_rotation(); self.vab_pick_cache = None;
                let uid = self.hangar.blueprint.parts.last().map(|p| p.uid).unwrap_or(0);
                Ok(format!("{{\"ok\":true,\"uid\":{},\"message\":{}}}", uid, j_str(&self.hangar.status_message)))
            }
            "vab_grab" => {
                let uid = parse_u64(args, 0, "uid")?;
                if let Some(prev) = self.dragging_subtree.take() { self.hangar.cancel_subtree_grab(prev); }
                let sub = self.hangar.grab_subtree(uid, &self.catalog).ok_or_else(|| format!("Cannot grab uid #{uid} (missing or root)"))?;
                let count = sub.parts.len();
                self.dragging_part_id = None; self.dragging_subtree = Some(sub); self.vab_pick_cache = None;
                Ok(format!("{{\"ok\":true,\"parts\":{},\"message\":{}}}", count, j_str(&self.hangar.status_message)))
            }
            "vab_park" => {
                if args.len() < 3 { return Err("Usage: vab_park <x> <y> <z>".into()); }
                let pos = Vec3::new(parse_f64(args, 0, "x")? as f32, parse_f64(args, 1, "y")? as f32, parse_f64(args, 2, "z")? as f32);
                let id = if let Some(sub) = self.dragging_subtree.take() { self.hangar.park_subtree(sub, pos) }
                else if let Some(pid) = self.dragging_part_id.take() {
                    self.hangar.park_new_part(&pid, self.hangar.symmetry_count, pos, &self.catalog).ok_or_else(|| format!("Unknown held part '{pid}'"))?
                } else { return Err("No held part or subtree to park".into()); };
                self.vab_pick_cache = None;
                Ok(format!("{{\"ok\":true,\"parked_id\":{},\"message\":{}}}", id, j_str(&self.hangar.status_message)))
            }
            "vab_unpark" => {
                let id = parse_u64(args, 0, "parked_id")?;
                if let Some(prev) = self.dragging_subtree.take() { self.hangar.cancel_subtree_grab(prev); }
                let sub = self.hangar.unpark_subtree(id).ok_or_else(|| format!("Parked subtree #{id} not found"))?;
                let count = sub.parts.len();
                self.dragging_part_id = None; self.dragging_subtree = Some(sub); self.vab_pick_cache = None;
                Ok(format!("{{\"ok\":true,\"parts\":{},\"message\":{}}}", count, j_str(&self.hangar.status_message)))
            }
            "vab_rotate" => {
                if args.len() < 2 { return Err("Usage: vab_rotate <axis_0_1_2> <deg>".into()); }
                let axis = parse_u64(args, 0, "axis_0_1_2")? as usize;
                if axis >= 3 { return Err(format!("Axis must be 0, 1, or 2 (got {axis})")); }
                self.hangar.rotate_held_axis(axis, parse_f64(args, 1, "deg")? as f32);
                Ok(ok_msg(&self.hangar.status_message))
            }
            "vab_lift_root" => { self.hangar.move_root_vertical(parse_f64(args, 0, "delta_y")?, &self.catalog); self.vab_pick_cache = None; Ok(ok_msg(&self.hangar.status_message)) }
            "vab_reroot" => {
                let uid = parse_u64(args, 0, "uid")?;
                if !self.hangar.reroot_to_part(uid, &self.catalog) { return Err(format!("Could not re-root vessel to uid #{uid}")); }
                self.vab_pick_cache = None; Ok(ok_msg(&self.hangar.status_message))
            }
            "vab_delete" => {
                let uid = parse_u64(args, 0, "uid")?;
                if !self.hangar.blueprint.parts.iter().any(|p| p.uid == uid) { return Err(format!("Part uid #{uid} not found")); }
                let before = self.hangar.blueprint.parts.len();
                self.hangar.selected_uid = Some(uid); self.hangar.delete_selected_part();
                if self.hangar.blueprint.parts.len() == before { return Err(self.hangar.status_message.clone()); }
                self.vab_pick_cache = None; Ok(ok_msg(&self.hangar.status_message))
            }
            "vab_scale_tank" => {
                let (uid, r, h) = (parse_u64(args, 0, "uid")?, parse_f64(args, 1, "radius_scale")?, parse_f64(args, 2, "height_scale")?);
                if !self.hangar.set_part_tank_scale(uid, r, h, &self.catalog) { return Err(self.hangar.status_message.clone()); } else { self.vab_pick_cache = None; }
                let mp = self.hangar.cached_vessel(&self.catalog).map(|v| v.mass_props).unwrap_or_default();
                Ok(format!("{{\"ok\":true,\"uid\":{uid},\"wet_mass_kg\":{},\"dry_mass_kg\":{},\"message\":{}}}", j_f64(mp.total_mass_kg), j_f64(mp.dry_mass_kg), j_str(&self.hangar.status_message)))
            }
            "vab_undo" => {
                if !self.hangar.can_undo() { return Err("Nothing to undo".into()); }
                if let Some(sub) = self.dragging_subtree.take() { self.hangar.cancel_subtree_grab(sub); }
                self.hangar.reset_held_rotation();
                self.hangar.undo(); self.vab_pick_cache = None; Ok(ok_msg(&self.hangar.status_message))
            }
            "vab_redo" => {
                if !self.hangar.can_redo() { return Err("Nothing to redo".into()); }
                if let Some(sub) = self.dragging_subtree.take() { self.hangar.cancel_subtree_grab(sub); }
                self.hangar.reset_held_rotation();
                self.hangar.redo(); self.vab_pick_cache = None; Ok(ok_msg(&self.hangar.status_message))
            }
            "vab_save_subasm" => {
                if args.is_empty() { return Err("Usage: vab_save_subasm <name>".into()); }
                let name = args.join(" ");
                let path = if let Some(sub) = self.dragging_subtree.as_ref() { self.hangar.save_subassembly(&name, sub, &self.data_dir)? }
                else { self.hangar.save_selected_as_subassembly(&name, &self.data_dir)? };
                Ok(ok_msg(&format!("Saved subassembly '{}'", path.display())))
            }
            "vab_load_subasm" => {
                let slug = args.first().ok_or("Usage: vab_load_subasm <slug>")?;
                if let Some(prev) = self.dragging_subtree.take() { self.hangar.cancel_subtree_grab(prev); }
                let sub = self.hangar.load_subassembly(slug, &self.data_dir)?;
                let count = sub.parts.len();
                self.dragging_part_id = None; self.dragging_subtree = Some(sub);
                self.hangar.reset_held_rotation(); self.vab_pick_cache = None;
                Ok(format!("{{\"ok\":true,\"parts\":{},\"message\":{}}}", count, j_str(&format!("Loaded subassembly '{slug}'"))))
            }
            "launch" => { let previous=self.world.as_ref().map(|w|w.universe.active_vessel_id);self.launch_current_vessel(); if self.world.is_none() || previous==self.world.as_ref().map(|w|w.universe.active_vessel_id) { return Err(self.hangar.status_message.clone()); } Ok(ok_msg(&self.toast_message)) }
            _ => Err(format!("Unknown VAB command '{cmd}'")),
        }
    }

    fn dispatch_flight_cmd(&mut self, cmd: &str, args: &[String]) -> Result<String, String> {
        match cmd {
            "recover" => return self.recover_vehicle().map(|message|ok_msg(&message)),
            "revert" => { if self.checkpoint.is_none(){return Err("No launch checkpoint".into());}
                self.revert(match args.first().map(String::as_str){Some("pad")=>true,Some("vab")=>false,_=>return Err("Use revert pad|vab".into())});
                return Ok(ok_msg("Reverted"));
            }
            "career_mode" => {
                let m = args.first().ok_or("Usage: career_mode <sandbox|career>")?;
                let mode = match m.to_ascii_lowercase().as_str() {
                    "sandbox" => CareerMode::Sandbox, "career" => CareerMode::Career,
                    other => return Err(format!("Unknown career_mode '{other}' (expected sandbox|career)")),
                };
                self.set_mode(mode)?;
                return Ok(ok_msg(&format!("Career mode set to {:?}", self.career.mode)));
            }
            "unlock_tech" => {
                let title = self.career.unlock_tech(args.first().ok_or("Usage: unlock_tech <node_id>")?)?;
                self.save_career_pub(); return Ok(ok_msg(&format!("Unlocked tech '{title}'")));
            }
            "save_slot" | "load_slot" | "quicksave" | "quickload" => {
                let path=if cmd.ends_with("_slot") {
                    let slot=args.first().ok_or("Give slot name")?;
                    if slot.is_empty() || slot.len()>48 || !slot.chars().all(|c|c.is_ascii_alphanumeric()|| c=='-'||c=='_') {return Err("Invalid slot name".into());}
                    self.data_dir.join("saves").join(format!("flight_{slot}.toml"))
                }else{self.quicksave_path.clone()};
                if cmd=="quicksave" {self.quick_save()?; return Ok(ok_msg("Saved"))}
                if cmd=="save_slot" {self.save_slot(&path)?;return Ok(ok_msg("Saved"))}
                self.load_slot(&path)?;return Ok(ok_msg(&self.load_summary()))
            }
            "run_science" => {
                if self.world.is_none() { return Err("No active flight world for science".into()); }
                let (count, earned) = self.run_all_onboard_science_pub();
                return Ok(format!("{{\"ok\":true,\"reports\":{},\"science_earned\":{},\"total_science\":{}}}", count, j_f64(earned), j_f64(self.career.science_points)));
            }
            "plant_flag" | "eva_flag" => {
                let id=self.place_flag(&args.join(" "))?;
                return Ok(format!(r#"{{"ok":true,"flag_id":{id}}}"#))
            }
            "continue" => {
                self.continue_last(args.first().is_some_and(|a|a=="backup"))?;
                return Ok(ok_msg(&self.load_summary()))
            }
            "analyze_samples" if !self.can_credit()=>return Err("Practice flight".into()),
            "teleport_orbit" => return self.cmd_teleport_orbit(args),
            "teleport_reentry" => return self.cmd_teleport_reentry(args),
            _ => {}
        }

        let world = self.world.as_mut().ok_or_else(|| format!("Command '{cmd}' requires active flight world (call `launch` first)"))?;
        match cmd {
            "stage" => {
                if world.effective_warp_mode() == WarpMode::OnRails || world.warp_target_met_s.is_some() { world.reset_warp(); }
                world.trigger_stage(); Ok(ok_msg("Staged"))
            }
            "throttle" => {
                if world.effective_warp_mode() == WarpMode::OnRails || world.warp_target_met_s.is_some() { world.reset_warp(); }
                let t = parse_f64(args, 0, "throttle")?.clamp(0.0, 1.0); world.vessel.throttle = t; Ok(format!("{{\"ok\":true,\"throttle\":{}}}", j_f64(t)))
            }
            "sas" => {
                if world.effective_warp_mode() == WarpMode::OnRails || world.warp_target_met_s.is_some() { world.reset_warp(); }
                let mode = match args.first().ok_or("Usage: sas <off|hold|prograde|retrograde|radial|normal|maneuver>")?.to_ascii_lowercase().as_str() {
                    "off" => SasMode::Off, "hold" => SasMode::Hold, "prograde" => SasMode::Prograde, "retrograde" => SasMode::Retrograde,
                    "radial" | "radialout" | "radial_out" => SasMode::RadialOut, "normal" => SasMode::Normal, "maneuver" => SasMode::Maneuver,
                    other => return Err(format!("Unknown SAS mode '{other}'")),
                };
                world.sas.set_mode(mode, (world.vessel.rot * DVec3::Y).normalize_or(DVec3::Y));
                world.autopilot.enabled = false; world.suicide_burn_enabled = false;
                if world.maneuver_auto_execute && mode != SasMode::Maneuver { world.maneuver_auto_execute = false; }
                Ok(ok_msg(&format!("SAS set to {}", mode.label())))
            }
            "autopilot" => {
                let on = parse_bool(args.first().ok_or("Usage: autopilot <on|off> [target_alt_km]")?, Some(world.autopilot.enabled))?;
                if args.len() >= 2 { let m = parse_f64(args, 1, "target_alt_km")?.clamp(20.0, 10_000.0) * 1000.0; world.autopilot.target_orbit_alt_m = m; self.target_orbit_alt_m = m; }
                world.autopilot.enabled = on;
                if on { world.maneuver_auto_execute = false; world.suicide_burn_enabled = false; }
                Ok(format!("{{\"ok\":true,\"autopilot_enabled\":{},\"target_alt_km\":{}}}", on, j_f64(world.autopilot.target_orbit_alt_m / 1000.0)))
            }
            "attitude" => {
                if args.len() < 3 { return Err("Usage: attitude <pitch_x> <roll_y> <yaw_z>".into()); }
                if world.effective_warp_mode() == WarpMode::OnRails || world.warp_target_met_s.is_some() { world.reset_warp(); }
                world.manual_attitude_input = DVec3::new(parse_f64(args, 0, "pitch_x")?.clamp(-1.0, 1.0), parse_f64(args, 1, "roll_y")?.clamp(-1.0, 1.0), parse_f64(args, 2, "yaw_z")?.clamp(-1.0, 1.0));
                Ok(ok_msg("Manual attitude input set"))
            }
            "warp" => {
                let idx = parse_u64(args, 0, "index_0..7")? as usize;
                let max_idx = world.warp_levels.len().saturating_sub(1);
                if idx > max_idx { return Err(format!("Warp index {idx} out of range 0..={max_idx}")); }
                world.warp_target_met_s = None;
                let req_wf = world.warp_levels[idx];
                if req_wf > 4.5 && !world.can_on_rails_warp() && !(world.physics.burn_warp && !world.vessel.landed && req_wf<=10.) { return Err(format!("Cannot set warp {idx} ({req_wf}x): {}", world.on_rails_block_reason().unwrap_or("blocked"))); }
                world.warp_index = idx;
                Ok(format!("{{\"ok\":true,\"warp_index\":{},\"warp_factor\":{}}}", idx, j_f64(world.effective_warp_factor())))
            }
            "warp_to_ap" => { world.warp_to_apoapsis()?; Ok(ok_msg("Warping to apoapsis")) }
            "warp_to_node" => { world.warp_to_maneuver_node()?; Ok(ok_msg("Warping to maneuver node")) }
            "warp_reset" => { world.reset_warp(); Ok(ok_msg("Warp reset to 1x")) }
            "step" | "play_for" => {
                let secs = parse_f64(args, 0, "seconds")?;
                if !(0.0..=10_000_000.0).contains(&secs) {return Err("Seconds out of range".into());}
                let start = world.mission_time_s;
                let end = start + secs;
                self.clock = Default::default();
                if cmd == "play_for" {
                    if self.ctl_server.is_none() || self.scene == AppScene::Hangar || secs == 0. {
                        return Err("play_for needs a live flight window and positive duration".into());
                    }
                    self.clock.stop_at = Some(end);
                    self.flight_paused = false;
                    return Ok(ok_msg("Running to MET deadline"));
                }
                let steps = self.advance_flight(None, Some(end))?;
                let met = self.world.as_ref().unwrap().mission_time_s;
                Ok(format!("{{\"ok\":true,\"advanced_s\":{},\"met_s\":{},\"steps\":{}}}", j_f64(met-start), j_f64(met), steps))
            }
            "events" => {
                let rows = world.events.iter().map(|e|format!(
                    r#"{{"seq":{},"vessel":{},"met":{},"kind":"{:?}","reason":{}}}"#,
                    e.sequence,e.vessel_id,e.time_s,e.kind,j_str(&e.message)
                )).collect::<Vec<_>>().join(",");
                Ok(format!(r#"{{"ok":true,"events":[{rows}]}}"#))
            }
            "plan_moon" => {
                let target = args.first().ok_or("Usage: plan_moon <body_id>")?;
                let node = world.plan_lunar_transfer(&target.to_ascii_lowercase())?;
                Ok(format!("{{\"ok\":true,\"target\":{},\"dv_m_s\":{},\"burn_time_s\":{}}}", j_str(target), j_f64(node.total_dv_m_s()), j_f64(node.burn_time_s)))
            }
            "plan_planet" => {
                let tid = args.first().ok_or("Usage: plan_planet <body_id>")?.to_ascii_lowercase();
                let orig = world.body().clone();
                let target = world.catalog.body(&tid).ok_or_else(|| format!("Unknown planet '{tid}'"))?.clone();
                let star = world.catalog.body(orig.parent_id.as_deref().unwrap_or("sol")).ok_or("Parent star not found")?.clone();
                world.next_maneuver_id = world.next_maneuver_id.saturating_add(1);
                let plan = plan_interplanetary_transfer(world.vessel.pos, world.vessel.vel, world.mission_time_s, &orig, &target, &star, world.next_maneuver_id)
                    .ok_or("Could not compute interplanetary transfer (establish closed parking orbit first)")?;
                world.maneuver_node = Some(plan.node.clone()); world.maneuver_auto_execute = false; world.refresh_maneuver_prediction();
                let (dv, tof_d) = (plan.ejection_dv_m_s, plan.transfer_tof_s / 86_400.0);
                self.interplanetary_plan = Some(plan);
                Ok(format!("{{\"ok\":true,\"target\":{},\"ejection_dv_m_s\":{},\"tof_days\":{}}}", j_str(&tid), j_f64(dv), j_f64(tof_d)))
            }
            "auto_burn" => {
                let on = parse_bool(args.first().ok_or("Usage: auto_burn <on|off>")?, None)?;
                if on && world.maneuver_node.is_none() { return Err("No active maneuver node to execute".into()); }
                world.maneuver_auto_execute = on;
                if on { world.autopilot.enabled = false; world.suicide_burn_enabled = false; world.sas.set_mode(SasMode::Maneuver, (world.vessel.rot * DVec3::Y).normalize_or(DVec3::Y)); }
                Ok(format!("{{\"ok\":true,\"auto_burn\":{}}}", on))
            }
            "toggle_legs" => Ok(format!("{{\"ok\":true,\"legs_deployed\":{}}}", world.toggle_landing_legs())),
            "toggle_rcs" => Ok(format!("{{\"ok\":true,\"rcs_enabled\":{}}}", world.toggle_rcs())),
            "toggle_solar" => Ok(format!("{{\"ok\":true,\"solar_deployed\":{}}}", world.toggle_solar_panels())),
            "toggle_nbody" => { world.use_nbody_integrator = !world.use_nbody_integrator; Ok(format!("{{\"ok\":true,\"nbody\":{}}}", world.use_nbody_integrator)) }
            "toggle_suicide_burn" => {
                world.suicide_burn_enabled = !world.suicide_burn_enabled;
                if world.suicide_burn_enabled { world.autopilot.enabled = false; world.maneuver_auto_execute = false; }
                Ok(format!("{{\"ok\":true,\"suicide_burn\":{}}}", world.suicide_burn_enabled))
            }
            "action_group" => {
                let slot = parse_u64(args, 0, "0..9")? as usize;
                if slot > 9 { return Err(format!("Action group slot must be 0..=9 (got {slot})")); }
                Ok(format!("{{\"ok\":true,\"slot\":{},\"triggered\":{}}}", slot, world.trigger_action_group(slot)))
            }
            "spawn_station" => {
                let alt_km = if args.is_empty() { 150.0 } else { parse_f64(args, 0, "alt_km")? };
                Ok(format!("{{\"ok\":true,\"vessel_id\":{},\"alt_km\":{}}}", world.spawn_leo_station(alt_km * 1000.0, 0.02)?, j_f64(alt_km)))
            }
            "switch_vessel" => {
                let id = parse_u64(args, 0, "vessel_id")?;
                let name = world.switch_to_vessel(id)?;
                self.map_focus_body_id = None; self.map_bg_orbit_cache = MapBgOrbitCache::default();
                Ok(format!("{{\"ok\":true,\"vessel_id\":{},\"name\":{}}}", id, j_str(&name)))
            }
            "target" => {world.select_target(parse_u64(args,0,"vessel_id")?)?; Ok(ok_msg("Target selected"))}
            "queue_burn" => {let id=world.enqueue_burn(world.mission_time_s+parse_f64(args,0,"seconds")?,parse_f64(args,1,"prograde")?,parse_f64(args,2,"normal")?,parse_f64(args,3,"radial")?)?; Ok(ok_msg(&format!("Burn #{id}")))}
            "next_burn" => {world.advance_burn();Ok(ok_msg("Next burn"))}
            "transfer" => {
                let resource=args.get(2).ok_or("Usage: transfer from_uid to_uid resource amount")?;
                let moved=sim_core::electrical::transfer_propellant(&mut world.vessel, parse_u64(args,0,"from_uid")?,parse_u64(args,1,"to_uid")?,resource,parse_f64(args,3,"amount")?);
                if moved<=0. {return Err("No transferable resource or capacity".into());}
                world.vessel.recompute_mass_properties(&world.catalog);
                Ok(ok_msg(&format!("Moved {moved:.6} {resource}")))
            }
            "sample" => Ok(ok_msg(&world.collect_surface_sample()?)),
            "analyze_samples" => {let text=world.analyze_surface_samples(&mut self.career)?; self.save_career_pub();Ok(ok_msg(&text))}

            "board" => Ok(ok_msg(&format!("Boarded #{}",world.board()?))),
            "undock" => Ok(ok_msg(&format!("Released #{}",world.undock()?))),
            "transfer_crew" => Ok(ok_msg(&world.transfer_crew(match args.first().map(String::as_str){Some("out")=>true,Some("in")=>false,_=>return Err("Use transfer_crew in|out".into())})?)),
            "fleet" => {
                let rows=world.universe.vessels.iter().map(|v|{
                    let craft=if v.id==world.universe.active_vessel_id {&world.vessel} else {&v.vessel};
                    format!(r#"{{"id":{},"name":{},"body":{},"crew":{},"eva":{},"booster":{},"position":[{},{},{}]}}"#,v.id,j_str(&craft.name),j_str(&v.body_id),v.runtime.crew.len(),v.runtime.eva_parent.is_some(),v.is_booster,craft.pos.x,craft.pos.y,craft.pos.z)
                }).collect::<Vec<_>>().join(",");
                Ok(format!(r#"{{"ok":true,"active":{},"target":{},"vessels":[{}]}}"#,world.universe.active_vessel_id,j_opt_u64(world.universe.target_vessel_id),rows))
            }
            "dock" => Ok(ok_msg(&world.try_dock_with_target()?)),
            "eva" => Ok(format!("{{\"ok\":true,\"eva_vessel_id\":{}}}", world.spawn_eva_astronaut()?)),
            _ => Err(format!("Unknown command '{cmd}'")),
        }
    }

    pub(crate) fn apply_teleport_state(&mut self, body: BodyDef, pos: DVec3, vel: DVec3, nose: DVec3) -> Result<(), String> {
        if self.world.is_none() { self.launch_current_vessel(); if self.world.is_none() { return Err(self.hangar.status_message.clone()); } }
        let world: &mut SimWorld = self.world.as_mut().expect("world initialized");
        let n = nose.normalize_or(DVec3::Y);
        world.body_id = body.id.clone(); world.vessel.pos = pos; world.vessel.vel = vel; world.vessel.ang_vel = DVec3::ZERO;
        world.vessel.rot = DQuat::from_rotation_arc(DVec3::Y, n);
        world.vessel.landed = false; world.vessel.splashed = false; world.vessel.throttle = 0.0;
        world.autopilot.enabled = false; world.maneuver_auto_execute = false; world.suicide_burn_enabled = false;
        world.warp_index = 0; world.warp_target_met_s = None; world.debris.clear();
        world.aero_state = sim_core::AeroState::default();
        for part in &mut world.vessel.parts {
            if let Some(&cap) = part.capacities_m3.get("ec") {
                if cap > 0.0 { part.resources_m3.insert("ec".to_string(), cap); }
            }
        }
        world.set_practice();
        world.clear_maneuver_node(); world.sas.set_mode(SasMode::Hold, n);
        world.last_atmo = sample_atmosphere(body.atmosphere.as_ref(), pos.length() - body.radius_m);
        world.orbit = KeplerianElements::from_state(pos, vel, body.mu_m3_s2, body.radius_m);
        world.orbit_points = world.orbit.sample_trajectory(192);
        world.step_frame(0.001);
        world.refresh_maneuver_prediction();
        self.map_cam = OrbitCamera::map_default(body.radius_m); self.map_focus_body_id = None;
        self.map_bg_orbit_cache = MapBgOrbitCache::default(); self.interplanetary_plan = None; self.fx_solver.reset();
        self.scene = AppScene::Flight;
        self.refresh_flight_dv_cache();
        Ok(())
    }

    fn cmd_teleport_orbit(&mut self, args: &[String]) -> Result<String, String> {
        if args.len() < 2 { return Err("Usage: teleport_orbit <body_id> <alt_km> [ecc]".into()); }
        let bid = args[0].to_ascii_lowercase();
        let body = self.catalog.body(&bid).ok_or_else(|| format!("Unknown body_id '{bid}'"))?.clone();
        let alt_m = parse_f64(args, 1, "alt_km")? * 1000.0;
        if alt_m <= 100.0 { return Err("alt_km must be > 0.1 km".into()); }
        let ecc = if args.len() >= 3 { parse_f64(args, 2, "ecc")?.clamp(0.0, 0.95) } else { 0.0 };
        let rp = body.radius_m + alt_m;
        let v_peri = (body.mu_m3_s2 * (1.0 + ecc) / rp).sqrt();
        self.apply_teleport_state(body.clone(), DVec3::X * rp, DVec3::NEG_Z * v_peri, DVec3::NEG_Z)?;
        self.toast_message = format!("Teleported to {} orbit ({:.1} km, ecc {:.3})", body.name, alt_m / 1000.0, ecc);
        Ok(format!("{{\"ok\":true,\"body_id\":{},\"alt_km\":{},\"ecc\":{},\"speed_orb\":{}}}", j_str(&body.id), j_f64(alt_m / 1000.0), j_f64(ecc), j_f64(v_peri)))
    }

    fn cmd_teleport_reentry(&mut self, args: &[String]) -> Result<String, String> {
        if args.len() < 3 { return Err("Usage: teleport_reentry <body_id> <alt_km> <speed_m_s>".into()); }
        let bid = args[0].to_ascii_lowercase();
        let body = self.catalog.body(&bid).ok_or_else(|| format!("Unknown body_id '{bid}'"))?.clone();
        let alt_m = parse_f64(args, 1, "alt_km")? * 1000.0;
        let speed = parse_f64(args, 2, "speed_m_s")?;
        if alt_m <= 100.0 || speed <= 10.0 { return Err("alt_km must be > 0.1 and speed_m_s > 10".into()); }
        let (up, east, gamma) = (DVec3::X, DVec3::NEG_Z, (-6.0_f64).to_radians());
        let vel = east * (speed * gamma.cos()) + up * (speed * gamma.sin());
        let retro = (-vel.normalize_or(east) * 0.9 + up * 0.43).normalize();
        self.apply_teleport_state(body.clone(), up * (body.radius_m + alt_m), vel, retro)?;
        self.toast_message = format!("Teleported to {} reentry ({:.1} km, {:.0} m/s)", body.name, alt_m / 1000.0, speed);
        Ok(format!("{{\"ok\":true,\"body_id\":{},\"alt_km\":{},\"speed_m_s\":{}}}", j_str(&body.id), j_f64(alt_m / 1000.0), j_f64(speed)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::thread;

    fn test_scratch(name: &str) -> PathBuf {
        let root = std::env::var_os("ORBITAL_TEST_DIR").map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from(std::env::var_os("HOME").unwrap()).join("Projects/_tmp"));
        std::fs::create_dir_all(&root).unwrap();
        root.join(format!("orbital-{}-{name}", std::process::id()))
    }
    fn test_data_dir() -> PathBuf { PathBuf::from(env!("CARGO_MANIFEST_DIR")).parent().unwrap().parent().unwrap().join("data") }

    #[test]
    fn camera_scripts_can_choose_a_hud_without_synthetic_keypresses() {
        let mut app = OrbitalSimApp::new_headless(test_data_dir(), StartupScene::Pad).unwrap();
        for (command, expected) in [("hud cinematic", 2), ("hud minimal", 1), ("hud full", 0)] {
            let (response, _) = app.execute_ctl_command(command, None);
            assert!(reply_is_ok(&response));
            assert_eq!(app.hud_mode, expected);
        }
        for command in ["hud", "hud cinematic full", "hud unknown"] {
            assert!(!reply_is_ok(&app.execute_ctl_command(command, None).0));
            assert_eq!(app.hud_mode, 0);
        }
    }

    #[test]
    fn blueprint_q11_unicode_duplicates_and_presets_survive_reload() {
        use std::fs;
        use std::time::{SystemTime, UNIX_EPOCH};

        fn command(app: &mut OrbitalSimApp, line: &str) -> String {
            let (response, quit) = app.execute_ctl_command(line, None);
            assert!(!quit && reply_is_ok(&response), "{line}: {response}");
            response
        }

        fn save(app: &mut OrbitalSimApp, line: &str) -> String {
            let reply = command(app, line);
            let crate::hangar::BlueprintSource::User { id, name } = &app.hangar.source else {
                panic!("unexpected source after {line}");
            };
            assert!(reply.contains(&j_str(id)) && reply.contains(&j_str(name)));
            id.clone()
        }

        let root = std::env::var_os("ORBITAL_TEST_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(std::env::temp_dir);
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let data = root.join(format!("sim-app-q11-{}-{stamp}", std::process::id()));
        fs::create_dir(&data).unwrap();
        let src = test_data_dir();
        fs::copy(src.join("resources.toml"), data.join("resources.toml")).unwrap();
        for dir in ["bodies", "parts", "vessels"] {
            fs::create_dir(data.join(dir)).unwrap();
            for entry in fs::read_dir(src.join(dir)).unwrap() {
                let entry = entry.unwrap();
                if entry.path().extension().is_some_and(|s| s == "toml") {
                    fs::copy(entry.path(), data.join(dir).join(entry.file_name())).unwrap();
                }
            }
        }
        let preset = data.join("vessels/polyus_ix.toml");
        let original = fs::read(&preset).unwrap();
        let mut app = OrbitalSimApp::new_headless(data.clone(), StartupScene::Hangar).unwrap();
        app.career.mode = CareerMode::Sandbox;
        let preset_count = app.catalog.vessels.len();
        command(&mut app, "vab_preset polyus_ix");
        let count = app.hangar.blueprint.parts.len();
        let polyus = save(&mut app, "vab_save Полюс");
        app.catalog = app.catalog.reload().unwrap();
        let mir = save(&mut app, "vab_save Мир");
        command(&mut app, "vab_lift_root 1.5");
        let copy = save(&mut app, "vab_save_as Мир");
        assert_ne!(polyus, mir);
        assert_ne!(mir, copy);
        assert_ne!(polyus, copy);
        assert_eq!(app.catalog.user_blueprint_ids().unwrap().len(), 3);
        let list = command(&mut app, "vab_list");
        for id in [&polyus, &mir, &copy] {
            assert!(list.contains(&j_str(id)));
        }
        assert_eq!(list.matches("Мир").count(), 2);
        // Same-title copies must retain independent geometry across actual restarts.
        let root_y = |app: &OrbitalSimApp| {
            app.hangar
                .blueprint
                .parts
                .iter()
                .find(|p| p.parent_uid.is_none())
                .unwrap()
                .local_offset[1]
        };
        let copy_y = root_y(&app);
        drop(app);
        let mut app = OrbitalSimApp::new_headless(data.clone(), StartupScene::Hangar).unwrap();
        app.career.mode = CareerMode::Sandbox;
        assert_eq!(app.catalog.vessels.len(), preset_count);
        for (id, name) in [(&polyus, "Полюс"), (&mir, "Мир"), (&copy, "Мир")] {
            let response = command(&mut app, &format!("vab_load {id}"));
            assert!(response.contains(&j_str(name)));
            assert_eq!(app.hangar.blueprint.name, name);
            assert_eq!(app.hangar.blueprint.parts.len(), count);
            assert_eq!(root_y(&app) == copy_y, id == &copy);
        }
        command(&mut app, "vab_undo");
        assert_eq!(save(&mut app, "vab_save"), mir);
        command(&mut app, "vab_redo");
        assert_eq!(save(&mut app, "vab_save"), copy);
        assert!(!reply_is_ok(
            &app.execute_ctl_command("vab_load ../../vessels/polyus_ix", None)
                .0
        ));
        assert_eq!(save(&mut app, "vab_save"), copy);
        let broken = data.join(format!("saves/blueprints/{copy}.toml"));
        fs::write(&broken, "bad [toml").unwrap();
        assert!(!reply_is_ok(&app.execute_ctl_command("vab_save", None).0));
        assert_eq!(fs::read_to_string(&broken).unwrap(), "bad [toml");
        assert!(command(&mut app, "vab_list").contains("\"error\""));
        command(&mut app, &format!("vab_load {polyus}"));
        assert_eq!(app.hangar.blueprint.name, "Полюс");
        assert_eq!(fs::read(&preset).unwrap(), original);
        drop(app);
        fs::remove_dir_all(data).unwrap();
    }

    #[test]
    fn headless_end_to_end_command_pipeline() {
        let mut app = OrbitalSimApp::new_headless(test_data_dir(), StartupScene::Hangar).expect("headless app");
        let tmp_dir = test_scratch("ctl-unit");
        let _ = std::fs::create_dir_all(&tmp_dir);
        app.data_dir = tmp_dir.clone(); app.quicksave_path = tmp_dir.join("quicksave.toml");
        let mut last_state = String::new();
        for c in [
            "vab_preset orbital_starter", "vab_scale_tank 7 1.5 2.0", "vab_undo", "vab_rotate 1 45", "vab_lift_root 1.5", "launch",
            "warp 5", "step 60", "warp_reset", "sas prograde", "teleport_orbit ares 120",
            "step 5", "run_science", "state",
        ] {
            let (resp, quit) = app.execute_ctl_command(c, None);
            assert!(!quit && reply_is_ok(&resp), "cmd '{c}' failed: {resp}");
            if c == "state" { last_state = resp; }
        }
        for needle in ["\"body_id\":\"ares\"", "\"vab\":{", "\"flight\":{", "\"career\":{", "\"graphics\":{"] {
            assert!(last_state.contains(needle), "missing {needle} in {last_state}");
        }
        let (r1, _) = app.execute_ctl_command("teleport_reentry terran 34 2200", None);
        let (r2, _) = app.execute_ctl_command("step 2", None);
        let (st2, _) = app.execute_ctl_command("state", None);
        assert!(reply_is_ok(&r1) && reply_is_ok(&r2) && st2.contains("\"body_id\":\"terran\""));
        assert!(app.execute_ctl_command("no_such_command", None).0.starts_with("{\"ok\":false,\"error\":\""));
        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn unix_socket_ctl_client_server_roundtrip() {
        let sock_path = test_scratch("ctl-test.sock");
        let _ = std::fs::remove_file(&sock_path);
        let server = CtlServer::bind(sock_path.clone()).expect("bind unix socket");
        let mut app = OrbitalSimApp::new_headless(test_data_dir(), StartupScene::Pad).expect("headless pad app");
        let client_sock = sock_path.clone();
        let client_handle = thread::spawn(move || (
            send_ctl_command(&client_sock, "teleport_orbit jovian 2500").expect("cmd 1"),
            send_ctl_command(&client_sock, "state").expect("cmd 2"),
        ));
        let (mut served, deadline) = (0usize, std::time::Instant::now() + Duration::from_secs(5));
        while served < 2 && std::time::Instant::now() < deadline {
            for (stream, line) in server.poll_pending(8) {
                let (reply, _) = app.execute_ctl_command(&line, None);
                CtlServer::reply(stream, &reply); served += 1;
            }
            if served < 2 { thread::sleep(Duration::from_millis(5)); }
        }
        assert_eq!(served, 2);
        let (r1, r2) = client_handle.join().expect("join client");
        assert!(reply_is_ok(&r1) && reply_is_ok(&r2) && r2.contains("\"body_id\":\"jovian\""));
        drop(server);
        assert!(!sock_path.exists());
    }
}
