mod contact;
mod environment;
pub mod expedition;
mod fleet;
#[derive(Clone, Debug, Default, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct PhysicsOptions {
    pub wind: bool,
    pub thermal: bool,
    pub strict_docking: bool,
    pub advanced_aero: bool,
    pub burn_warp: bool,
}
mod navigation;
pub(crate) use navigation::eva_propellant_volume;
mod physics_step;
mod telemetry;
mod thermal_breakup;

pub use contact::terrain_height_at;
pub use physics_step::{gravity_accel, rk4_translate};

use crate::action_groups::{ActionGroupBank, ActionKind};
use crate::aero::AeroState;
use crate::atmosphere::{sample_atmosphere, AtmoSample};
use crate::autopilot::{AscentPhase, GravityTurnAutopilot, SasMode, SasPid};
use crate::craft::{DebrisBody, Vessel};
use crate::electrical::PowerState;
use crate::maneuver::{ManeuverNode, ManeuverPrediction, SoiEncounter};
use crate::orbit::{KeplerianElements, OrbitPoint};
use crate::universe::{compute_rendezvous_info, RendezvousInfo, TrackedVessel, UniverseState};
use glam::{DQuat, DVec3};
use sim_data::{BodyDef, GameCatalog, VesselBlueprint};
use std::cell::Cell;
use std::sync::Arc;

/// Maximum number of recent structured flight events retained on `SimWorld::events`.
const MAX_FLIGHT_EVENTS: usize = 32;
/// Maximum number of recent explosion records retained on `SimWorld::explosions`.
const MAX_EXPLOSION_RECORDS: usize = 16;

/// Structured flight event categories for HUD log, audio triggers, and verification tests.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FlightEventKind {
    Stage,
    Liftoff,
    ParachuteDeployed,
    LandingGear,
    SoiTransition,
    ManeuverComplete,
    ManeuverHandover,
    StructuralFailure,
    PartDestroyed,
    Overheat,
    Impact,
    Touchdown,
    Splashdown,
    VesselDestroyed,
}

/// Cumulative mission telemetry and milestone summary tracked live by `SimWorld`.
#[derive(Debug, Clone, Default, serde::Serialize, serde::Deserialize)]
pub struct MissionStats {
    pub max_altitude_m: f64,
    pub max_speed_m_s: f64,
    pub max_gee: f64,
    pub max_q_pa: f64,
    pub max_temp_k: f64,
    pub stages_fired: u32,
    pub parts_lost: u32,
    pub reached_space: bool,
    pub achieved_orbit: bool,
}

/// 3D explosion event emitted whenever a part or vessel is destroyed (overheat, impact, or breakup).
#[derive(Debug, Clone, Copy)]
pub struct ExplosionRecord {
    pub id: u64,
    pub time_s: f64,
    pub world_pos: DVec3,
    pub radius_m: f32,
}

/// Timestamped flight event recorded by the physics kernel.
#[derive(Debug, Clone)]
pub struct FlightEvent {
    pub vessel_id: u64,
    pub sequence: u64,
    pub time_s: f64,
    pub kind: FlightEventKind,
    pub message: String,
}

/// Time warp mode: physics substepped (1x..4x) vs analytical Keplerian on-rails (10x..10000x).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WarpMode {
    Physics,
    OnRails,
}

/// Complete real-time flight telemetry snapshot for HUD, navball, and tests.
#[derive(Debug, Clone)]
pub struct FlightTelemetry {
    pub mission_time_s: f64,
    pub altitude_m: f64,
    pub vertical_speed_m_s: f64,
    pub surface_speed_m_s: f64,
    pub orbital_speed_m_s: f64,
    pub heading_deg: f64,
    pub pitch_deg: f64,
    pub roll_deg: f64,
    pub prograde_pitch_deg: f64,
    pub prograde_heading_deg: f64,
    pub thrust_n: f64,
    pub isp_s: f64,
    pub twr_current: f64,
    pub wet_mass_kg: f64,
    pub propellant_mass_kg: f64,
    pub active_stage_fuel_frac: f64,
    pub remaining_dv_vac_m_s: f64,
    pub atmo: AtmoSample,
    pub aero: AeroState,
    pub orbit: KeplerianElements,
    pub warp_factor: f64,
    pub warp_mode: WarpMode,
    pub sas_mode: SasMode,
    pub autopilot_enabled: bool,
    pub autopilot_phase: AscentPhase,
    pub landed: bool,
    pub splashed: bool,
    pub landing_legs_deployed: bool,
    pub has_landing_legs: bool,
    pub rcs_enabled: bool,
    pub rcs_activity: f64,
    pub monoprop_kg: f64,
    pub aero_stress_ratio: f64,
    pub debris_count: usize,
    pub parachute_deploy_frac: f64,
    pub ablator_remaining_kg: f64,
    pub vessel_destroyed: bool,
    pub body_id: String,
    pub body_name: String,
    /// Optional active maneuver node guidance on Navball & HUD.
    pub maneuver_remaining_dv_m_s: Option<f64>,
    pub maneuver_time_to_node_s: Option<f64>,
    pub maneuver_burn_time_s: Option<f64>,
    pub maneuver_pitch_deg: Option<f64>,
    pub maneuver_heading_deg: Option<f64>,
    /// Live electrical / solar / Earth eclipse telemetry.
    pub power: PowerState,
    /// Live rendezvous / docking info against selected target vessel (if any).
    pub rendezvous: Option<RendezvousInfo>,
    pub tracked_vessel_count: usize,
}

/// Complete deterministic `f64` orbital + atmospheric simulation world.
pub struct SimWorld {
    /// Once a flight is marked as practice, switching craft cannot make it a career flight.
    pub practice: bool,
    pub physics: PhysicsOptions,
    pub catalog: Arc<GameCatalog>,
    pub body_id: String,
    pub vessel: Vessel,
    pub debris: Vec<DebrisBody>,
    pub events: Vec<FlightEvent>,
    /// Monotonically incrementing sequence counter incremented on every `record_event`.
    pub event_seq: u64,
    /// Cumulative live mission telemetry and milestone summary.
    pub mission_stats: MissionStats,
    /// Recent 3D explosion sites (capped at 16, pruned after 8 s of mission time).
    pub explosions: Vec<ExplosionRecord>,
    /// Latest analytical lateral aerodynamic bending stress ratio (`>= 1.0` = overload).
    pub last_aero_stress_ratio: f64,
    pub mission_time_s: f64,
    pub fixed_dt: f64,
    pub warp_levels: Vec<f64>,
    pub warp_index: usize,
    /// Optional target mission elapsed time (s) for Smart Auto-Warp-To (Ap / Maneuver / Launch Window).
    pub warp_target_met_s: Option<f64>,
    pub sas: SasPid,
    pub autopilot: GravityTurnAutopilot,
    pub manual_attitude_input: DVec3,
    /// Pilot 6DOF RCS linear translation command in body frame (`+Y=H, -Y=N, +X=L, -X=J, +Z=I, -Z=K`).
    pub manual_rcs_translation: DVec3,
    /// Last computed RCS thruster activity `[0..1]` for visual jets & DSP hiss.
    pub last_rcs_activity: f64,
    /// Optional active planned maneuver node + cached Patched Conics prediction.
    pub maneuver_node: Option<ManeuverNode>,
    pub maneuver_prediction: Option<ManeuverPrediction>,
    /// True while auto-executing the active maneuver node (align + timed burn + cutoff).
    pub maneuver_auto_execute: bool,
    /// Live SOI encounter predicted along the CURRENT coasting trajectory (for map preview & auto-warp-drop!).
    pub current_encounter: Option<SoiEncounter>,
    pub current_closest_moon: Option<(String, f64, f64)>,
    pub next_maneuver_id: u64,
    pub(super) encounter_check_accum_s: f64,
    /// Persistent multi-vessel universe (stations, reusable boosters, other ships on rails or in atmo).
    pub universe: UniverseState,
    /// Solar panels deployed toggle (increases generation when out of Earth's umbral shadow).
    pub solar_deployed: bool,
    /// Enable automatic radial-to-core Asparagus fuel crossfeed.
    pub crossfeed_enabled: bool,
    /// Optional symplectic 4th-order Yoshida N-body gravity integrator (includes child/parent tidal perturbations!).
    pub use_nbody_integrator: bool,
    /// Closed-loop propulsive Suicide-Burn landing autopilot (ideal for Selene / Falcon-9 booster touchdown!).
    pub suicide_burn_enabled: bool,
    /// Declarative KSP Action Groups (`1..=9`, `0`).
    pub action_groups: ActionGroupBank,
    /// Latest electrical / battery / eclipse state.
    pub power_state: PowerState,
    /// Cached rendezvous info against `universe.target_vessel_id`.
    pub rendezvous: Option<RendezvousInfo>,
    pub aero_state: AeroState,
    pub last_atmo: AtmoSample,
    pub orbit: KeplerianElements,
    pub orbit_points: Vec<OrbitPoint>,
    pub launchpad_pos_body_fixed: DVec3,
    pub launchpad_up_body_fixed: DVec3,
    pub(super) next_debris_id: u64,
    pub(super) next_explosion_id: u64,
    pub(super) aero_overstress_timer_s: f64,
    pub(super) orbit_sample_accum_s: f64,
    pub last_step_us: f64,
    pub(super) cached_remaining_dv_vac_m_s: Cell<f64>,
    pub(super) cached_dv_mission_time_s: Cell<f64>,
    pub(super) cached_dv_part_count: Cell<usize>,
    pub(super) cached_dv_next_stage: Cell<Option<u32>>,
}

impl SimWorld {
    /// Construct a simulation world with the given vessel standing on the home body's launchpad.
    pub fn new_on_launchpad(
        catalog: Arc<GameCatalog>,
        blueprint: &VesselBlueprint,
    ) -> Result<Self, String> {
        let body_id = if catalog.body(&blueprint.target_body_id).is_some() {
            blueprint.target_body_id.clone()
        } else {
            catalog
                .home_body()
                .map(|b| b.id.clone())
                .ok_or_else(|| "No celestial bodies in catalog".to_string())?
        };
        let body = catalog
            .body(&body_id)
            .ok_or_else(|| format!("Body '{}' not found", body_id))?
            .clone();

        let mut vessel = Vessel::from_blueprint(blueprint, &catalog)?;

        let (lat_deg, lon_deg, site_alt) = body
            .launch_site
            .as_ref()
            .map(|s| (s.latitude_deg, s.longitude_deg, s.altitude_m))
            .unwrap_or((0.0, 0.0, 10.0));

        let lat = lat_deg.to_radians();
        let lon = lon_deg.to_radians();
        // Body-fixed unit normal at launch site (at t=0 body-fixed coincides with inertial frame):
        // Equator lon=0 -> +X, lon=90E -> -Z (matches +Y right-handed eastward rotation!)
        let up_fixed = DVec3::new(
            lat.cos() * lon.cos(),
            lat.sin(),
            -lat.cos() * lon.sin(),
        )
        .normalize();

        let pad_radius = body.radius_m + site_alt;
        let pad_pos_fixed = up_fixed * pad_radius;

        // Place rocket so its bottom extent rests cleanly on the pad deck
        let com_above_bottom = vessel.mass_props.com_body.y - vessel.mass_props.bottom_extent_m;
        let vessel_pos = up_fixed * (pad_radius + com_above_bottom.max(0.5));
        let omega = DVec3::new(0.0, body.angular_velocity_rad_s(), 0.0);
        let pad_vel = omega.cross(vessel_pos);

        // Align rocket +Y (nose) with local Up, and rocket +X/+Z cleanly with North/East
        let east = DVec3::Y.cross(up_fixed).normalize_or(DVec3::NEG_Z);
        let north = up_fixed.cross(east).normalize_or(DVec3::Y);
        // Body basis: +X = East, +Y = Up (nose), +Z = -North -> right-handed: East × Up = -North!
        // Verify: X × Y = east × up = -north. So Z = -north gives det = +1!
        let rot_mat = glam::DMat3::from_cols(east, up_fixed, -north);
        let vessel_rot = DQuat::from_mat3(&rot_mat).normalize();

        vessel.pos = vessel_pos;
        vessel.vel = pad_vel;
        vessel.rot = vessel_rot;
        vessel.ang_vel = DVec3::ZERO;
        vessel.landed = true;

        let orbit = KeplerianElements::from_state(vessel.pos, vessel.vel, body.mu_m3_s2, body.radius_m);
        let last_atmo = sample_atmosphere(body.atmosphere.as_ref(), site_alt);

        let mut sas = SasPid::default();
        sas.set_mode(SasMode::Hold, up_fixed);
        let universe = UniverseState::new_with_active(body_id.clone(), vessel.clone());

        let mut world = Self {
            practice: false,
            catalog,
            body_id,
            vessel,
            debris: Vec::new(),
            events: Vec::new(),
            event_seq: 0,
            mission_stats: MissionStats {
                max_altitude_m: site_alt.max(0.0),
                max_temp_k: 288.15,
                ..MissionStats::default()
            },
            explosions: Vec::new(),
            last_aero_stress_ratio: 0.0,
            physics: PhysicsOptions::default(),
            mission_time_s: 0.0,
            fixed_dt: 1.0 / 60.0,
            warp_levels: vec![1.0, 2.0, 4.0, 10.0, 50.0, 250.0, 1000.0, 10000.0],
            warp_index: 0,
            warp_target_met_s: None,
            sas,
            autopilot: GravityTurnAutopilot::default(),
            manual_attitude_input: DVec3::ZERO,
            manual_rcs_translation: DVec3::ZERO,
            last_rcs_activity: 0.0,
            maneuver_node: None,
            maneuver_prediction: None,
            maneuver_auto_execute: false,
            current_encounter: None,
            current_closest_moon: None,
            next_maneuver_id: 0,
            encounter_check_accum_s: 0.0,
            universe,
            solar_deployed: false,
            crossfeed_enabled: true,
            use_nbody_integrator: false,
            suicide_burn_enabled: false,
            action_groups: ActionGroupBank::default_aerospace(),
            power_state: PowerState {
                powered: true,
                ..PowerState::default()
            },
            rendezvous: None,
            aero_state: AeroState::default(),
            last_atmo,
            orbit,
            orbit_points: Vec::new(),
            launchpad_pos_body_fixed: pad_pos_fixed,
            launchpad_up_body_fixed: up_fixed,
            next_debris_id: 0,
            next_explosion_id: 0,
            aero_overstress_timer_s: 0.0,
            orbit_sample_accum_s: 0.0,
            last_step_us: 0.0,
            cached_remaining_dv_vac_m_s: Cell::new(0.0),
            cached_dv_mission_time_s: Cell::new(-1.0),
            cached_dv_part_count: Cell::new(usize::MAX),
            cached_dv_next_stage: Cell::new(None),
        };
        world.refresh_power_state();
        Ok(world)
    }

    /// Recompute `power_state` immediately (zero-dt electrical snapshot) from the vessel's current
    /// EC capacity, stored EC, solar deployment, and eclipse geometry.
    pub fn refresh_power_state(&mut self) {
        let sun_world = self.sun_direction_world();
        let r_body = self.body().radius_m;
        let sas_active =
            self.sas.mode != SasMode::Off || self.autopilot.enabled || self.maneuver_auto_execute;
        self.power_state = crate::electrical::step_electrical_system(
            &mut self.vessel,
            &self.catalog,
            sun_world,
            r_body,
            sas_active,
            0.0,
            self.solar_deployed,
            0.0,
        );
    }

    /// Record a structured flight event (bounded to the most recent 32 events) and advance `event_seq`.
    pub fn record_event(&mut self, kind: FlightEventKind, message: impl Into<String>) {
        if self.events.len() >= MAX_FLIGHT_EVENTS {
            let overflow = self.events.len() + 1 - MAX_FLIGHT_EVENTS;
            self.events.drain(0..overflow);
        }
        self.event_seq = self.event_seq.saturating_add(1);
        self.events.push(FlightEvent {
            vessel_id: self.universe.active_vessel_id,
            sequence: self.event_seq,
            time_s: self.mission_time_s,
            kind,
            message: message.into(),
        });
    }

    /// Record a 3D explosion event for audio/VFX rendering (bounded to 16 recent records).
    pub fn record_explosion(&mut self, world_pos: DVec3, radius_m: f32) {
        if self.explosions.len() >= MAX_EXPLOSION_RECORDS {
            let overflow = self.explosions.len() + 1 - MAX_EXPLOSION_RECORDS;
            self.explosions.drain(0..overflow);
        }
        self.next_explosion_id = self.next_explosion_id.saturating_add(1);
        self.explosions.push(ExplosionRecord {
            id: self.next_explosion_id,
            time_s: self.mission_time_s,
            world_pos,
            radius_m: radius_m.max(0.5),
        });
    }

    /// Toggle deployable landing legs (`L` key). Returns the new deployed state.
    pub fn toggle_landing_legs(&mut self) -> bool {
        if self.vessel.destroyed || !self.vessel.has_landing_legs() {
            return self.vessel.landing_legs_deployed;
        }
        let next_state = !self.vessel.landing_legs_deployed;
        self.vessel.set_landing_legs_deployed(next_state);
        self.vessel.recompute_mass_properties(&self.catalog);
        let msg = if next_state {
            "Landing legs deployed"
        } else {
            "Landing legs retracted"
        };
        self.record_event(FlightEventKind::LandingGear, msg);
        next_state
    }

    /// Toggle 6DOF RCS thruster system (`K` / HUD button).
    pub fn toggle_rcs(&mut self) -> bool {
        if self.vessel.destroyed {
            return self.vessel.rcs_enabled;
        }
        self.vessel.rcs_enabled = !self.vessel.rcs_enabled;
        let msg = if self.vessel.rcs_enabled {
            "RCS thrusters ARMED (H/N/I/J/K/L)"
        } else {
            "RCS thrusters OFF"
        };
        self.record_event(FlightEventKind::Stage, msg);
        self.vessel.rcs_enabled
    }

    /// Toggle solar panel arrays (charging ElectricCharge in sunlight, disabled in Earth eclipse).
    pub fn toggle_solar_panels(&mut self) -> bool {
        self.solar_deployed = !self.solar_deployed;
        if let Some(av) = self.universe.active_vessel_mut() {
            av.solar_deployed = self.solar_deployed;
        }
        self.record_event(
            FlightEventKind::Stage,
            if self.solar_deployed {
                "Solar panels DEPLOYED"
            } else {
                "Solar panels RETRACTED"
            },
        );
        self.solar_deployed
    }

    /// Spawn a persistent LEO target station ("Orbital Station Alpha") for Rendezvous & Docking!
    pub fn spawn_leo_station(&mut self, alt_m: f64, phase_offset_rad: f64) -> Result<u64, String> {
        let body = self.body().clone();
        let id = self
            .universe
            .spawn_target_station_in_leo(&self.catalog, &body, alt_m, phase_offset_rad)?;
        self.universe.target_vessel_id = Some(id);
        self.refresh_rendezvous();
        self.record_event(
            FlightEventKind::Stage,
            format!(
                "Spawned Orbital Station Alpha in {:.0} km LEO (Target #{id})",
                alt_m / 1000.0
            ),
        );
        Ok(id)
    }

    /// Rewards are owned by the flight that produced them, including docked components.
    pub fn can_credit(&self) -> bool {
        !self.practice && self.universe.active_vessel().is_some_and(|v|
            !v.runtime.practice && !v.runtime.service &&
            v.runtime.docked.iter().all(|m| !m.runtime.service && !m.runtime.practice))
    }

    /// Switch active player control to another tracked vessel (station or detached booster!).
    pub fn switch_to_vessel(&mut self, target_id: u64) -> Result<String, String> {
        // Sync current live active vessel back into `universe` before switching
        if target_id==self.universe.active_vessel_id {return Ok(self.vessel.name.clone());}
        let current=self.runtime();
        self.universe.active_vessel_mut().unwrap().runtime=current;
        self.sync_active_to_universe();
        let (name, new_body, new_vessel, new_solar) = {
            let (tv, b_id) = self
                .universe
                .switch_active_vessel(target_id)
                .ok_or_else(|| format!("Vessel #{target_id} not found"))?;
            (tv.vessel.name.clone(), b_id, tv.vessel.clone(), tv.solar_deployed)
        };
        self.body_id = new_body;
        self.vessel = new_vessel;
        self.solar_deployed = new_solar;
        self.vessel.mark_mass_dirty();
        self.vessel.recompute_mass_properties(&self.catalog);
        let body = self.body().clone();
        self.orbit = KeplerianElements::from_state(
            self.vessel.pos,
            self.vessel.vel,
            body.mu_m3_s2,
            body.radius_m,
        );
        self.orbit_points = self.orbit.sample_trajectory(192);
        self.set_runtime(self.universe.active_vessel().unwrap().runtime.clone());
        self.warp_index=0;
        self.warp_target_met_s=None;
        self.last_atmo=sample_atmosphere(body.atmosphere.as_ref(),(self.vessel.pos.length()-body.radius_m).max(0.0));
        self.refresh_maneuver_prediction();
        self.refresh_power_state();
        self.refresh_rendezvous();
        self.record_event(
            FlightEventKind::Stage,
            format!("Switched control to '{name}' (#{target_id})"),
        );
        Ok(name)
    }

    /// Attempt physical momentum-conserving docking with the targeted vessel (`< 25 m`, `< 2.0 m/s`).
    pub fn try_dock_with_target(&mut self) -> Result<String, String> {
        self.sync_active_to_universe();
        let a=self.universe.active_vessel().unwrap();
        let b=self.universe.target_vessel().ok_or("Select a docking target")?;
        if a.runtime.eva_parent.is_some() || b.runtime.eva_parent.is_some() {
            return Err("Use Board for EVA".into());
        }
        let ports=|v:&Vessel|{
            let mut out=Vec::new();
            for p in v.parts.iter().filter(|p|p.part_id.starts_with("dock_")){
                for (offset,attitude) in contact::part_copies(p){
                    out.push((p.part_id.clone(),v.pos+v.rot*(offset-v.mass_props.com_body),v.rot*attitude*DVec3::Y));
                }
            }
            out
        };
        let (pa,pb)=(ports(&a.vessel),ports(&b.vessel));
        if self.physics.strict_docking && !pa.iter().any(|(id,pos,dir)|pb.iter().any(|(k,q,n)| id==k && pos.distance(*q)<1.0 && dir.dot(*n)< -0.98)) {
            return Err("Align matching ports within 1 m and 11 degrees".into());
        }
        let root=a.vessel.parts.iter().map(|p|p.uid).max().unwrap_or(0)+1+
            b.vessel.parts.iter().position(|p|p.parent_uid.is_none()).unwrap_or(0) as u64;
        let module=crate::universe::DockedModule {capacity:crate::universe::seats(&b.vessel),root,id:b.id,name:b.vessel.name.clone(),runtime:b.runtime.clone()};
        let msg = self.universe.try_dock_active_with_target(&self.catalog)?;
        self.universe.active_vessel_mut().unwrap().runtime.docked.push(module);
        if let Some(av) = self.universe.active_vessel() {
            self.vessel = av.vessel.clone();
            self.vessel.mark_mass_dirty();
            self.vessel.recompute_mass_properties(&self.catalog);
        }
        self.rendezvous = None;
        self.record_event(FlightEventKind::Stage, msg.clone());
        Ok(msg)
    }

    pub(super) fn sync_active_to_universe(&mut self) {
        if let Some(av) = self.universe.active_vessel_mut() {
            av.body_id = self.body_id.clone();
            av.vessel = self.vessel.clone();
            av.solar_deployed = self.solar_deployed;
        }
    }

    /// Zero-allocation fast sync of active vessel kinematics into `universe` (used on rails).
    /// Updates only kinematic & state fields without cloning `RuntimePart`s or `BTreeMap`s.
    pub(super) fn sync_active_kinematics_to_universe(&mut self) {
        if let Some(av) = self.universe.active_vessel_mut() {
            if av.body_id != self.body_id {
                av.body_id.clear();
                av.body_id.push_str(&self.body_id);
            }
            av.vessel.pos = self.vessel.pos;
            av.vessel.vel = self.vessel.vel;
            av.vessel.rot = self.vessel.rot;
            av.vessel.ang_vel = self.vessel.ang_vel;
            av.vessel.landed = self.vessel.landed;
            av.vessel.splashed = self.vessel.splashed;
            av.vessel.destroyed = self.vessel.destroyed;
            av.solar_deployed = self.solar_deployed;
        }
    }

    pub fn refresh_rendezvous(&mut self) {
        self.sync_active_to_universe();
        let body = self.body().clone();
        let active = self.universe.active_vessel();
        let target = self.universe.target_vessel();
        self.rendezvous = match (active, target) {
            (Some(a), Some(t)) => compute_rendezvous_info(a, t, &body, 7_200.0),
            _ => None,
        };
    }

    /// Execute all actions bound to KSP Action Group `slot` (`0..10` for keys `1..9, 0`).
    pub fn trigger_action_group(&mut self, slot: usize) -> usize {
        let actions: Vec<ActionKind> = self.action_groups.actions_for(slot).to_vec();
        if actions.is_empty() || self.vessel.destroyed {
            return 0;
        }
        let mut count = 0usize;
        for act in actions {
            match act {
                ActionKind::ToggleSolarPanels => {
                    self.toggle_solar_panels();
                    count += 1;
                }
                ActionKind::ToggleLandingLegs => {
                    self.toggle_landing_legs();
                    count += 1;
                }
                ActionKind::ToggleRcs => {
                    self.toggle_rcs();
                    count += 1;
                }
                ActionKind::ToggleCrossfeed => {
                    self.crossfeed_enabled = !self.crossfeed_enabled;
                    self.record_event(
                        FlightEventKind::Stage,
                        if self.crossfeed_enabled {
                            "Fuel crossfeed ON"
                        } else {
                            "Fuel crossfeed OFF"
                        },
                    );
                    count += 1;
                }
                ActionKind::ToggleEngines => {
                    let any_active = self.vessel.parts.iter().any(|p| p.engine_active);
                    for p in &mut self.vessel.parts {
                        if self.catalog.part(&p.part_id).is_some_and(|d| d.is_engine()) {
                            p.engine_active = !any_active;
                        }
                    }
                    self.record_event(
                        FlightEventKind::Stage,
                        if any_active {
                            "AG: Engines shut down"
                        } else {
                            "AG: Engines activated"
                        },
                    );
                    count += 1;
                }
                ActionKind::DeployParachutes => {
                    let mut armed = 0usize;
                    for p in &mut self.vessel.parts {
                        if self.catalog.part(&p.part_id).is_some_and(|d| d.is_parachute())
                            && !p.parachute_deployed
                        {
                            p.parachute_deployed = true;
                            armed += 1;
                        }
                    }
                    if armed > 0 {
                        self.record_event(
                            FlightEventKind::ParachuteDeployed,
                            format!("AG: Armed {armed} parachute(s)"),
                        );
                        count += 1;
                    }
                }
                ActionKind::FireDecouplers => {
                    self.trigger_stage();
                    count += 1;
                }
            }
        }
        count
    }

    /// Other tracked vessels orbiting the same primary body (for 3D flight/map rendering).
    pub fn background_vessels_same_body(&self) -> Vec<&TrackedVessel> {
        self.universe
            .vessels
            .iter()
            .filter(|v| v.id != self.universe.active_vessel_id && v.body_id == self.body_id)
            .collect()
    }

    /// Borrow the bounded slice of recent flight events.
    pub fn drain_recent_events(&self) -> &[FlightEvent] {
        &self.events
    }

    /// Maximum parachute canopy deployment fraction `[0..=1]` across the active vessel.
    pub fn max_parachute_deploy_frac(&self) -> f64 {
        self.vessel.max_parachute_deploy_frac()
    }

    /// Hot-swap the declarative `GameCatalog` while preserving live flight kinematics!
    pub fn hot_reload_catalog(&mut self, new_catalog: Arc<GameCatalog>) {
        self.catalog = new_catalog;
        self.vessel.mark_mass_dirty();
        self.vessel.recompute_mass_properties(&self.catalog);
    }

    pub fn body(&self) -> &BodyDef {
        self.catalog
            .body(&self.body_id)
            .or_else(|| self.catalog.home_body())
            .expect("catalog validated to contain at least one body")
    }

    pub fn current_warp_factor(&self) -> f64 {
        self.warp_levels.get(self.warp_index).copied().unwrap_or(1.0)
    }

    pub fn can_on_rails_warp(&self) -> bool {
        let body = self.body();
        let alt = self.vessel.pos.length() - body.radius_m;
        let atmo_max = body
            .atmosphere
            .as_ref()
            .map(|a| a.max_altitude_m)
            .unwrap_or(0.0);
        let engines_off = self.vessel.current_thrust_n < 1.0 && self.vessel.throttle < 1e-4;
        engines_off && (self.vessel.landed || alt > atmo_max)
    }

    /// Human-readable reason why On-Rails warp is currently blocked, or `None` if allowed.
    pub fn on_rails_block_reason(&self) -> Option<&'static str> {
        let body = self.body();
        let alt = self.vessel.pos.length() - body.radius_m;
        let atmo_max = body
            .atmosphere
            .as_ref()
            .map(|a| a.max_altitude_m)
            .unwrap_or(0.0);
        if self.vessel.current_thrust_n >= 1.0 || self.vessel.throttle >= 1e-4 {
            Some("Работает двигатель (X — сброс тяги)")
        } else if !self.vessel.landed && alt <= atmo_max {
            Some("В атмосфере (доступно выше границы атмосферы)")
        } else {
            None
        }
    }

    pub fn effective_warp_mode(&self) -> WarpMode {
        let wf = self.current_warp_factor();
        if wf > 4.5 && self.can_on_rails_warp() {
            WarpMode::OnRails
        } else {
            WarpMode::Physics
        }
    }

    pub fn effective_warp_factor(&self) -> f64 {
        let wf = self.current_warp_factor();
        if wf > 4.5 && !self.can_on_rails_warp() {
            if self.physics.burn_warp && !self.vessel.landed { 10.0 } else { 4.0 }
        } else {
            wf
        }
    }

    pub fn increase_warp(&mut self) {
        if self.warp_index + 1 < self.warp_levels.len() {
            let next_wf = self.warp_levels[self.warp_index + 1];
            if next_wf <= 4.5 || self.can_on_rails_warp() || (self.physics.burn_warp && !self.vessel.landed && next_wf<=10.0) {
                self.warp_index += 1;
            }
        }
    }

    pub fn decrease_warp(&mut self) {
        self.warp_target_met_s = None;
        if self.warp_index > 0 {
            self.warp_index -= 1;
        }
    }

    pub fn reset_warp(&mut self) {
        self.warp_target_met_s = None;
        self.warp_index = 0;
    }

    /// Fire the next stage (Spacebar).
    pub fn trigger_stage(&mut self) {
        if self.vessel.destroyed {
            return;
        }
        let stage_fired = self.vessel.next_stage;
        let p_amb = self.last_atmo.pressure_pa;
        let chutes_before: usize = self
            .vessel
            .parts
            .iter()
            .filter(|p| p.parachute_deployed)
            .count();
        let spawned = self
            .vessel
            .activate_next_stage(&self.catalog, p_amb, &mut self.next_debris_id);
        let chutes_after: usize = self
            .vessel
            .parts
            .iter()
            .filter(|p| p.parachute_deployed)
            .count();
        if let Some(s) = stage_fired {
            self.mission_stats.stages_fired = self.mission_stats.stages_fired.saturating_add(1);
            if chutes_after > chutes_before {
                self.record_event(
                    FlightEventKind::ParachuteDeployed,
                    format!("Stage {s}: parachute armed for canopy deployment"),
                );
            } else {
                self.record_event(FlightEventKind::Stage, format!("Stage {s} activated"));
            }
        }
        self.process_detached(spawned);
    }

    /// Current planet rotation angle (radians around +Y) at `mission_time_s`.
    pub fn planet_rotation_rad(&self) -> f64 {
        self.body().angular_velocity_rad_s() * self.mission_time_s
    }

    /// Current inertial position and normal of the launchpad (rotates with planet).
    pub fn launchpad_world_pose(&self) -> (DVec3, DVec3) {
        let q = DQuat::from_rotation_y(self.planet_rotation_rad());
        (
            q * self.launchpad_pos_body_fixed,
            (q * self.launchpad_up_body_fixed).normalize(),
        )
    }
}
