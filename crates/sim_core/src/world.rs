use crate::action_groups::{ActionGroupBank, ActionKind};
use crate::aero::{
    compute_aero_forces_full, step_heatshield_ablation, step_part_temperature, AeroState,
    ABLATION_THRESHOLD_W_M2,
};
use crate::atmosphere::{sample_atmosphere, AtmoSample};
use crate::autopilot::{AscentPhase, GravityTurnAutopilot, SasMode, SasPid};
use crate::craft::{DebrisBody, Vessel};
use crate::electrical::{step_asparagus_crossfeed, step_electrical_system, PowerState};
use crate::maneuver::{
    body_soi_radius_m, create_lunar_transfer_node, predict_maneuver, predict_soi_encounter,
    ManeuverNode, ManeuverPrediction, SoiEncounter,
};
use crate::nbody::{compute_suicide_burn, step_yoshida4_nbody};
use crate::orbit::{body_orbit_state_at, KeplerianElements, OrbitPoint};
use crate::persistence::WorldSnapshot;
use crate::staging::{analyze_staging, VesselDeltaVSummary};
use crate::universe::{compute_rendezvous_info, RendezvousInfo, TrackedVessel, UniverseState};
use glam::{DQuat, DVec3};
use sim_data::{BodyDef, GameCatalog, PartModule, VesselBlueprint};
use std::path::Path;
use std::sync::Arc;

/// Maximum number of recent structured flight events retained on `SimWorld::events`.
const MAX_FLIGHT_EVENTS: usize = 32;
/// Maximum number of recent explosion records retained on `SimWorld::explosions`.
const MAX_EXPLOSION_RECORDS: usize = 16;
/// Retention window (mission seconds) for explosion records before pruning.
const EXPLOSION_RETENTION_S: f64 = 8.0;
/// Analytical lateral aerodynamic bending stress threshold (Pa) for structural breakup.
const STRUCTURAL_BREAK_STRESS_PA: f64 = 52_000.0;
/// Sustained overload duration (seconds) required above `STRUCTURAL_BREAK_STRESS_PA` before snapping.
const STRUCTURAL_BREAK_SUSTAIN_S: f64 = 0.35;

/// Structured flight event categories for HUD log, audio triggers, and verification tests.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FlightEventKind {
    Stage,
    Liftoff,
    ParachuteDeployed,
    LandingGear,
    SoiTransition,
    ManeuverComplete,
    StructuralFailure,
    PartDestroyed,
    Overheat,
    Impact,
    Touchdown,
    Splashdown,
    VesselDestroyed,
}

/// Cumulative mission telemetry and milestone summary tracked live by `SimWorld`.
#[derive(Debug, Clone, Default)]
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
    encounter_check_accum_s: f64,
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
    next_debris_id: u64,
    next_explosion_id: u64,
    aero_overstress_timer_s: f64,
    orbit_sample_accum_s: f64,
    pub last_step_us: f64,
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

        Ok(Self {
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
            mission_time_s: 0.0,
            fixed_dt: 1.0 / 60.0,
            warp_levels: vec![1.0, 2.0, 4.0, 10.0, 50.0, 250.0, 1000.0, 10000.0],
            warp_index: 0,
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
        })
    }

    /// Record a structured flight event (bounded to the most recent 32 events) and advance `event_seq`.
    pub fn record_event(&mut self, kind: FlightEventKind, message: impl Into<String>) {
        if self.events.len() >= MAX_FLIGHT_EVENTS {
            let overflow = self.events.len() + 1 - MAX_FLIGHT_EVENTS;
            self.events.drain(0..overflow);
        }
        self.event_seq = self.event_seq.saturating_add(1);
        self.events.push(FlightEvent {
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

    /// Switch active player control to another tracked vessel (station or detached booster!).
    pub fn switch_to_vessel(&mut self, target_id: u64) -> Result<String, String> {
        // Sync current live active vessel back into `universe` before switching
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
        self.clear_maneuver_node();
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
        let msg = self.universe.try_dock_active_with_target(&self.catalog)?;
        if let Some(av) = self.universe.active_vessel() {
            self.vessel = av.vessel.clone();
            self.vessel.mark_mass_dirty();
            self.vessel.recompute_mass_properties(&self.catalog);
        }
        self.rendezvous = None;
        self.record_event(FlightEventKind::Stage, msg.clone());
        Ok(msg)
    }

    fn sync_active_to_universe(&mut self) {
        if let Some(av) = self.universe.active_vessel_mut() {
            av.body_id = self.body_id.clone();
            av.vessel = self.vessel.clone();
            av.solar_deployed = self.solar_deployed;
        }
    }

    fn refresh_rendezvous(&mut self) {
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

    /// Create or replace the active maneuver node and immediately refresh its Patched Conics forecast.
    pub fn set_maneuver_node(
        &mut self,
        burn_time_s: f64,
        dv_prograde_m_s: f64,
        dv_normal_m_s: f64,
        dv_radial_m_s: f64,
    ) {
        self.next_maneuver_id = self.next_maneuver_id.saturating_add(1);
        self.maneuver_node = Some(ManeuverNode {
            id: self.next_maneuver_id,
            body_id: self.body_id.clone(),
            burn_time_s: burn_time_s.max(self.mission_time_s),
            dv_prograde_m_s,
            dv_normal_m_s,
            dv_radial_m_s,
        });
        self.maneuver_auto_execute = false;
        self.refresh_maneuver_prediction();
    }

    /// Adjust the active maneuver node's 6 axes & burn time cleanly.
    pub fn adjust_maneuver_node(
        &mut self,
        delta_time_s: f64,
        delta_prograde: f64,
        delta_normal: f64,
        delta_radial: f64,
    ) {
        if let Some(node) = &mut self.maneuver_node {
            node.burn_time_s = (node.burn_time_s + delta_time_s).max(self.mission_time_s + 5.0);
            node.dv_prograde_m_s += delta_prograde;
            node.dv_normal_m_s += delta_normal;
            node.dv_radial_m_s += delta_radial;
            self.refresh_maneuver_prediction();
        }
    }

    /// Clear active maneuver node and stop any auto-execution.
    pub fn clear_maneuver_node(&mut self) {
        self.maneuver_node = None;
        self.maneuver_prediction = None;
        self.maneuver_auto_execute = false;
        if self.sas.mode == SasMode::Maneuver {
            let nose = (self.vessel.rot * DVec3::Y).normalize();
            self.sas.set_mode(SasMode::Hold, nose);
        }
    }

    /// One-click Hohmann transfer planner to a child moon (e.g. `"selene"`).
    pub fn plan_lunar_transfer(&mut self, target_body_id: &str) -> Result<ManeuverNode, String> {
        let body = self.body().clone();
        let target = self
            .catalog
            .body(target_body_id)
            .ok_or_else(|| format!("Target body '{target_body_id}' not found"))?
            .clone();
        if target.parent_id.as_deref() != Some(body.id.as_str()) {
            return Err(format!(
                "'{}' is not orbiting current primary '{}'",
                target.name, body.name
            ));
        }
        self.next_maneuver_id = self.next_maneuver_id.saturating_add(1);
        let node = create_lunar_transfer_node(
            self.vessel.pos,
            self.vessel.vel,
            self.mission_time_s,
            &body,
            &target,
            self.next_maneuver_id,
        )
        .ok_or_else(|| "Unable to compute transfer trajectory from current orbit".to_string())?;
        self.maneuver_node = Some(node.clone());
        self.maneuver_auto_execute = false;
        self.refresh_maneuver_prediction();
        self.record_event(
            FlightEventKind::Stage,
            format!(
                "Planned transfer to {}: Δv {:.0} m/s in T-{:.0}s",
                target.name,
                node.total_dv_m_s(),
                (node.burn_time_s - self.mission_time_s).max(0.0)
            ),
        );
        Ok(node)
    }

    /// Recompute `maneuver_prediction` and current-orbit `current_encounter` (Patched Conics).
    pub fn refresh_maneuver_prediction(&mut self) {
        let body = self.body().clone();
        if let Some(node) = &self.maneuver_node {
            if node.body_id != self.body_id {
                self.maneuver_prediction = None;
            } else {
                self.maneuver_prediction = predict_maneuver(
                    self.vessel.pos,
                    self.vessel.vel,
                    self.mission_time_s,
                    &body,
                    &self.catalog,
                    node,
                );
            }
        } else {
            self.maneuver_prediction = None;
        }

        if !self.vessel.landed && self.orbit.valid {
            let lookahead = if self.orbit.is_hyperbolic || !self.orbit.period_s.is_finite() {
                120_000.0
            } else {
                (self.orbit.period_s * 1.15).clamp(1_200.0, 180_000.0)
            };
            let (enc, closest) = predict_soi_encounter(
                self.vessel.pos,
                self.vessel.vel,
                self.mission_time_s,
                &body,
                &self.catalog,
                lookahead,
            );
            self.current_encounter = enc;
            self.current_closest_moon = closest;
        } else {
            self.current_encounter = None;
            self.current_closest_moon = None;
        }
    }

    /// Build a full serializable `WorldSnapshot` for `F5` Quicksave.
    pub fn to_snapshot(&self) -> WorldSnapshot {
        let (m_time, m_dv, m_body) = match &self.maneuver_node {
            Some(n) => (
                Some(n.burn_time_s),
                [n.dv_prograde_m_s, n.dv_normal_m_s, n.dv_radial_m_s],
                Some(n.body_id.clone()),
            ),
            None => (None, [0.0, 0.0, 0.0], None),
        };
        WorldSnapshot {
            format_version: 1,
            saved_at_mission_time_s: self.mission_time_s,
            body_id: self.body_id.clone(),
            vessel: self.vessel.clone(),
            debris: self.debris.clone(),
            mission_time_s: self.mission_time_s,
            warp_index: self.warp_index,
            sas_mode_tag: self.sas.mode.to_tag().to_string(),
            sas_hold_dir: self.sas.hold_dir_world.unwrap_or(DVec3::Y),
            autopilot_enabled: self.autopilot.enabled,
            target_orbit_alt_m: self.autopilot.target_orbit_alt_m,
            launchpad_pos_body_fixed: self.launchpad_pos_body_fixed,
            launchpad_up_body_fixed: self.launchpad_up_body_fixed,
            mission_max_altitude_m: self.mission_stats.max_altitude_m,
            mission_max_speed_m_s: self.mission_stats.max_speed_m_s,
            mission_max_gee: self.mission_stats.max_gee,
            mission_max_q_pa: self.mission_stats.max_q_pa,
            mission_max_temp_k: self.mission_stats.max_temp_k,
            mission_stages_fired: self.mission_stats.stages_fired,
            mission_parts_lost: self.mission_stats.parts_lost,
            mission_reached_space: self.mission_stats.reached_space,
            mission_achieved_orbit: self.mission_stats.achieved_orbit,
            maneuver_burn_time_s: m_time,
            maneuver_dv_rtn: m_dv,
            maneuver_body_id: m_body,
        }
    }

    /// Restore a live `SimWorld` from a `WorldSnapshot` (`F9` Quickload).
    pub fn from_snapshot(catalog: Arc<GameCatalog>, snap: WorldSnapshot) -> Result<Self, String> {
        snap.validate()?;
        let body = catalog
            .body(&snap.body_id)
            .ok_or_else(|| format!("Saved body '{}' not found in catalog", snap.body_id))?
            .clone();

        let mut vessel = snap.vessel;
        vessel.mark_mass_dirty();
        vessel.recompute_mass_properties(&catalog);

        let orbit = KeplerianElements::from_state(vessel.pos, vessel.vel, body.mu_m3_s2, body.radius_m);
        let alt = (vessel.pos.length() - body.radius_m).max(0.0);
        let last_atmo = sample_atmosphere(body.atmosphere.as_ref(), alt);

        let mut sas = SasPid::default();
        sas.mode = SasMode::from_tag(&snap.sas_mode_tag);
        if sas.mode == SasMode::Hold {
            sas.hold_dir_world = Some(snap.sas_hold_dir.normalize_or(DVec3::Y));
        }

        let mut autopilot = GravityTurnAutopilot::default();
        autopilot.enabled = snap.autopilot_enabled;
        autopilot.target_orbit_alt_m = snap.target_orbit_alt_m.max(80_000.0);

        let maneuver_node = snap.maneuver_burn_time_s.map(|t| ManeuverNode {
            id: 1,
            body_id: snap.maneuver_body_id.unwrap_or_else(|| snap.body_id.clone()),
            burn_time_s: t,
            dv_prograde_m_s: snap.maneuver_dv_rtn[0],
            dv_normal_m_s: snap.maneuver_dv_rtn[1],
            dv_radial_m_s: snap.maneuver_dv_rtn[2],
        });

        let universe = UniverseState::new_with_active(snap.body_id.clone(), vessel.clone());
        let mut world = Self {
            catalog,
            body_id: snap.body_id,
            vessel,
            debris: snap.debris,
            events: Vec::new(),
            event_seq: 0,
            mission_stats: MissionStats {
                max_altitude_m: snap.mission_max_altitude_m,
                max_speed_m_s: snap.mission_max_speed_m_s,
                max_gee: snap.mission_max_gee,
                max_q_pa: snap.mission_max_q_pa,
                max_temp_k: snap.mission_max_temp_k,
                stages_fired: snap.mission_stages_fired,
                parts_lost: snap.mission_parts_lost,
                reached_space: snap.mission_reached_space,
                achieved_orbit: snap.mission_achieved_orbit,
            },
            explosions: Vec::new(),
            last_aero_stress_ratio: 0.0,
            mission_time_s: snap.mission_time_s,
            fixed_dt: 1.0 / 60.0,
            warp_levels: vec![1.0, 2.0, 4.0, 10.0, 50.0, 250.0, 1000.0, 10000.0],
            warp_index: snap.warp_index.min(7),
            sas,
            autopilot,
            manual_attitude_input: DVec3::ZERO,
            manual_rcs_translation: DVec3::ZERO,
            last_rcs_activity: 0.0,
            maneuver_node,
            maneuver_prediction: None,
            maneuver_auto_execute: false,
            current_encounter: None,
            current_closest_moon: None,
            next_maneuver_id: 2,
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
            launchpad_pos_body_fixed: snap.launchpad_pos_body_fixed,
            launchpad_up_body_fixed: snap.launchpad_up_body_fixed,
            next_debris_id: 100,
            next_explosion_id: 0,
            aero_overstress_timer_s: 0.0,
            orbit_sample_accum_s: 0.0,
            last_step_us: 0.0,
        };
        world.orbit_points = world.orbit.sample_trajectory(192);
        world.refresh_maneuver_prediction();
        world.record_event(
            FlightEventKind::Stage,
            format!("Quickloaded state at T+{:.0}s ({})", world.mission_time_s, world.body().name),
        );
        Ok(world)
    }

    /// Convenience helper: save current world state atomically to `path` (`F5`).
    pub fn quicksave_to_path(&self, path: &Path) -> Result<(), String> {
        self.to_snapshot().save_to_path(path)
    }

    /// Convenience helper: load world state from `path` (`F9`).
    pub fn quickload_from_path(catalog: Arc<GameCatalog>, path: &Path) -> Result<Self, String> {
        let snap = WorldSnapshot::load_from_path(path)?;
        Self::from_snapshot(catalog, snap)
    }

    /// Check & perform Patched Conics Sphere-of-Influence (SOI) transition:
    /// - Entering a child moon's SOI (e.g., Terran -> Selene)
    /// - Exiting a moon's SOI back into its parent body (e.g., Selene -> Terran)
    /// Automatically drops Time Warp to 1× at every SOI crossing so periapsis is never skipped!
    pub fn check_and_apply_soi_transition(&mut self) -> bool {
        if self.vessel.landed || self.vessel.destroyed {
            return false;
        }
        // Fast zero-allocation precheck: near the surface/LEO (< 40% of min child orbit), skip cloning `BodyDef`s!
        let cur_r = self.vessel.pos.length();
        let cur_has_parent = self.body().parent_id.is_some();
        if !cur_has_parent {
            let near_any_child = self.catalog.bodies.values().any(|b| {
                b.parent_id.as_deref() == Some(self.body_id.as_str())
                    && b.orbit
                        .as_ref()
                        .is_some_and(|o| cur_r > o.semi_major_axis_m * 0.45)
            });
            if !near_any_child {
                return false;
            }
        }
        let cur_body = self.body().clone();

        // 1. Check entry into any child body's SOI (e.g., Terran -> Selene)
        let children: Vec<BodyDef> = self
            .catalog
            .bodies
            .values()
            .filter(|b| b.parent_id.as_deref() == Some(cur_body.id.as_str()))
            .cloned()
            .collect();

        for child in &children {
            let Some(child_orb) = &child.orbit else {
                continue;
            };
            let soi_r = body_soi_radius_m(child, &cur_body);
            let (c_pos, c_vel) = body_orbit_state_at(child_orb, cur_body.mu_m3_s2, self.mission_time_s);
            let rel_pos = self.vessel.pos - c_pos;
            let rel_vel = self.vessel.vel - c_vel;
            let dist = rel_pos.length();
            if dist < soi_r * 0.995 && (rel_pos.dot(rel_vel) < 0.0 || dist < soi_r * 0.97) {
                self.body_id = child.id.clone();
                self.vessel.pos = rel_pos;
                self.vessel.vel = rel_vel;
                self.vessel.ang_vel = DVec3::ZERO;
                self.debris.clear();
                self.warp_index = 0; // Anti-SOI-overshoot invariant!
                self.orbit = KeplerianElements::from_state(
                    self.vessel.pos,
                    self.vessel.vel,
                    child.mu_m3_s2,
                    child.radius_m,
                );
                self.orbit_points = self.orbit.sample_trajectory(192);
                self.last_atmo =
                    sample_atmosphere(child.atmosphere.as_ref(), self.vessel.pos.length() - child.radius_m);
                self.clear_maneuver_node();
                self.refresh_maneuver_prediction();
                self.record_event(
                    FlightEventKind::SoiTransition,
                    format!(
                        "Entered {} SOI! Pe {:.1} km",
                        child.name,
                        self.orbit.periapsis_alt_m / 1000.0
                    ),
                );
                return true;
            }
        }

        // 2. Check exit from current child body back to its parent body (e.g., Selene -> Terran)
        if let Some(parent_id) = &cur_body.parent_id {
            if let Some(parent) = self.catalog.body(parent_id).cloned() {
                if let Some(cur_orb) = &cur_body.orbit {
                    let soi_r = body_soi_radius_m(&cur_body, &parent);
                    let dist = self.vessel.pos.length();
                    if dist > soi_r * 1.005 && self.vessel.pos.dot(self.vessel.vel) > 0.0 {
                        let (b_pos, b_vel) =
                            body_orbit_state_at(cur_orb, parent.mu_m3_s2, self.mission_time_s);
                        self.body_id = parent.id.clone();
                        self.vessel.pos += b_pos;
                        self.vessel.vel += b_vel;
                        self.vessel.ang_vel = DVec3::ZERO;
                        self.debris.clear();
                        self.warp_index = 0;
                        self.orbit = KeplerianElements::from_state(
                            self.vessel.pos,
                            self.vessel.vel,
                            parent.mu_m3_s2,
                            parent.radius_m,
                        );
                        self.orbit_points = self.orbit.sample_trajectory(192);
                        self.last_atmo = sample_atmosphere(
                            parent.atmosphere.as_ref(),
                            self.vessel.pos.length() - parent.radius_m,
                        );
                        self.clear_maneuver_node();
                        self.refresh_maneuver_prediction();
                        self.record_event(
                            FlightEventKind::SoiTransition,
                            format!("Exited {} SOI -> returned to {}", cur_body.name, parent.name),
                        );
                        return true;
                    }
                }
            }
        }

        false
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
        !self.vessel.landed
            && alt > atmo_max
            && self.vessel.current_thrust_n < 1.0
            && self.vessel.throttle < 1e-4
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
            4.0
        } else {
            wf
        }
    }

    pub fn increase_warp(&mut self) {
        if self.warp_index + 1 < self.warp_levels.len() {
            let next_wf = self.warp_levels[self.warp_index + 1];
            if next_wf <= 4.5 || self.can_on_rails_warp() {
                self.warp_index += 1;
            }
        }
    }

    pub fn decrease_warp(&mut self) {
        if self.warp_index > 0 {
            self.warp_index -= 1;
        }
    }

    pub fn reset_warp(&mut self) {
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
        self.debris.extend(spawned);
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

    /// Inertial positions of all child bodies (e.g., Moon) at current `mission_time_s`.
    pub fn child_body_positions(&self) -> Vec<(String, String, DVec3, f64, [f32; 3])> {
        let parent_mu = self.body().mu_m3_s2;
        let mut res = Vec::new();
        for b in self.catalog.bodies.values() {
            if b.parent_id.as_deref() == Some(self.body_id.as_str()) {
                if let Some(orb) = &b.orbit {
                    let (pos, _) = body_orbit_state_at(orb, parent_mu, self.mission_time_s);
                    res.push((b.id.clone(), b.name.clone(), pos, b.radius_m, b.surface_color));
                }
            }
        }
        res
    }

    /// Advance the world by one real-time frame `real_dt_s` respecting current time warp.
    pub fn step_frame(&mut self, real_dt_s: f64) {
        let clamped_dt = real_dt_s.clamp(0.0, 0.05);
        let mode = self.effective_warp_mode();
        let warp = self.effective_warp_factor();
        let total_sim_dt = clamped_dt * warp;

        if mode == WarpMode::OnRails {
            self.step_on_rails(total_sim_dt);
        } else {
            // Substep at fixed_dt for rock-solid RK4 + PID stability
            let substeps = ((total_sim_dt / self.fixed_dt).ceil() as usize).clamp(1, 16);
            let dt = total_sim_dt / (substeps as f64);
            for _ in 0..substeps {
                self.step_physics_tick(dt);
            }
        }

        // Refresh sampled orbital trajectory line & Patched Conics prediction cleanly
        self.orbit_sample_accum_s += clamped_dt;
        self.encounter_check_accum_s += clamped_dt;
        if self.orbit_points.is_empty() || self.orbit_sample_accum_s >= 0.05 {
            self.orbit_sample_accum_s = 0.0;
            self.orbit_points = self.orbit.sample_trajectory(192);
        }
        if self.encounter_check_accum_s >= 0.20 {
            self.encounter_check_accum_s = 0.0;
            self.refresh_maneuver_prediction();
            if self.universe.target_vessel_id.is_some() {
                self.refresh_rendezvous();
            }
        }
    }

    /// Analytical Keplerian on-rails warp (exact two-body propagation, zero numerical drift!).
    /// Automatically clamps step & drops warp to 1× right before an SOI crossing or maneuver burn!
    pub fn step_on_rails(&mut self, mut dt: f64) {
        let body = self.body().clone();

        // Guard 1: Auto-drop warp smoothly 25s before a planned maneuver node burn
        if let Some(node) = &self.maneuver_node {
            let t_to_node = node.burn_time_s - self.mission_time_s;
            let lead_s = 25.0;
            if t_to_node > lead_s && dt > (t_to_node - lead_s) {
                dt = (t_to_node - lead_s).max(0.0);
                self.warp_index = 0;
            }
        }

        // Guard 2: Auto-drop warp right before predicted child SOI entry so high warp NEVER overshoots Selene!
        if let Some(enc) = &self.current_encounter {
            let t_to_soi = enc.enter_time_s - self.mission_time_s;
            if t_to_soi > 2.0 && dt > t_to_soi {
                dt = t_to_soi + 1.0;
                self.warp_index = 0;
            }
        }

        let (new_pos, new_vel) =
            KeplerianElements::propagate_two_body(self.vessel.pos, self.vessel.vel, body.mu_m3_s2, dt);
        self.vessel.pos = new_pos;
        self.vessel.vel = new_vel;
        self.vessel.ang_vel = DVec3::ZERO;

        // Also propagate any debris on rails
        for d in &mut self.debris {
            let (dp, dv) = KeplerianElements::propagate_two_body(d.pos, d.vel, body.mu_m3_s2, dt);
            d.pos = dp;
            d.vel = dv;
            d.age_s += dt;
        }

        self.mission_time_s += dt;
        // Propagate all background persistent vessels cleanly on rails / in atmo
        self.universe.step_background_vessels(&self.catalog, dt);
        self.sync_active_to_universe();
        let alt = self.vessel.pos.length() - body.radius_m;
        self.last_atmo = sample_atmosphere(body.atmosphere.as_ref(), alt);
        self.orbit = KeplerianElements::from_state(self.vessel.pos, self.vessel.vel, body.mu_m3_s2, body.radius_m);
        self.update_mission_stats(&body, alt, self.vessel.vel.length(), 0.0);
        self.prune_explosions();

        // Apply Patched Conics SOI entry/exit cleanly if crossed during warp
        if self.check_and_apply_soi_transition() {
            return;
        }

        // Drop back to 1x physics if entering atmosphere!
        let atmo_max = body.atmosphere.as_ref().map(|a| a.max_altitude_m).unwrap_or(0.0);
        if alt <= atmo_max + 2000.0 && self.warp_index > 2 {
            self.warp_index = 0;
        }
    }

    /// Execute a single fixed-dt physics tick (RK4 translational + attitude + propulsion + aero + heating).
    pub fn step_physics_tick(&mut self, dt: f64) {
        let body = self.body().clone();
        let mu = body.mu_m3_s2;
        let r_body = body.radius_m;
        let j2 = body.j2;
        let omega_vec = DVec3::new(0.0, body.angular_velocity_rad_s(), 0.0);

        self.vessel.recompute_mass_properties(&self.catalog);

        let r_mag = self.vessel.pos.length().max(1.0);
        let alt = r_mag - r_body;
        let atmo = sample_atmosphere(body.atmosphere.as_ref(), alt);
        self.last_atmo = atmo;

        let v_atmo = omega_vec.cross(self.vessel.pos);
        let v_surface = self.vessel.vel - v_atmo;

        // Update osculating elements before autopilot decision
        self.orbit = KeplerianElements::from_state(self.vessel.pos, self.vessel.vel, mu, r_body);

        // 1. Autopilot, Maneuver Node Auto-Executor, or SAS attitude/throttle computation
        let next_stage_recovery_only = self.next_stage_is_recovery_only();
        let est_accel = if self.vessel.current_thrust_n > 1.0 {
            self.vessel.current_thrust_n / self.vessel.mass_props.total_mass_kg
        } else {
            self.estimate_active_stage_max_accel(atmo.pressure_ratio)
        };

        // Compute current maneuver burn direction if a maneuver node is active
        let maneuver_dir_world = self.maneuver_node.as_ref().and_then(|node| {
            if node.body_id != self.body_id || node.total_dv_m_s() < 0.05 {
                return None;
            }
            if let Some(pred) = &self.maneuver_prediction {
                pred.burn_dir_inertial.try_normalize()
            } else {
                node.dv_vector_inertial(self.vessel.pos, self.vessel.vel)
                    .try_normalize()
            }
        });

        let pilot_cmd_body = if self.suicide_burn_enabled && !self.vessel.landed {
            let body_rot_inv = DQuat::from_rotation_y(-self.planet_rotation_rad());
            let up_now_sb = self.vessel.pos / r_mag;
            let dir_bf = (body_rot_inv * up_now_sb).normalize_or(DVec3::X);
            let ground_h = terrain_height_at(&body, dir_bf, self.launchpad_up_body_fixed);
            let com_bot =
                (self.vessel.mass_props.com_body.y - self.vessel.mass_props.bottom_extent_m)
                    .max(0.5);
            let agl = (alt - ground_h - com_bot).max(0.0);
            let v_vert = v_surface.dot(up_now_sb);
            let local_g = mu / (r_mag * r_mag);
            let max_accel = self.estimate_active_stage_max_accel(atmo.pressure_ratio).max(local_g + 1.0);
            let sb = compute_suicide_burn(agl, v_vert, v_surface.length(), max_accel, local_g);
            if sb.should_ignite {
                if !self.vessel.has_active_burning_engines() && self.vessel.next_stage.is_some() {
                    self.trigger_stage();
                }
                self.vessel.throttle = sb.target_throttle;
            } else {
                self.vessel.throttle = 0.0;
            }
            let target_dir = if v_surface.length() > 6.0 && v_vert < -2.0 {
                (-v_surface).normalize_or(up_now_sb)
            } else {
                up_now_sb
            };
            self.sas.track_direction(self.vessel.rot, self.vessel.ang_vel, target_dir)
        } else if self.maneuver_auto_execute && self.maneuver_node.is_some() {
            let node = self.maneuver_node.clone().unwrap();
            let rem_dv = node.total_dv_m_s();
            if rem_dv <= 0.6 {
                self.vessel.throttle = 0.0;
                self.maneuver_auto_execute = false;
                self.clear_maneuver_node();
                self.record_event(
                    FlightEventKind::ManeuverComplete,
                    "Maneuver burn complete!",
                );
                DVec3::ZERO
            } else {
                let burn_dir = maneuver_dir_world.unwrap_or_else(|| {
                    node.dv_vector_inertial(self.vessel.pos, self.vessel.vel)
                        .normalize_or(DVec3::Y)
                });
                let max_accel = est_accel.max(0.5);
                let est_burn_s = node.estimate_burn_time_s(
                    self.vessel.mass_props.total_mass_kg,
                    max_accel * self.vessel.mass_props.total_mass_kg,
                    self.vessel.current_isp_s.max(320.0),
                );
                let t_to_start = (node.burn_time_s - 0.5 * est_burn_s) - self.mission_time_s;
                let nose_w = (self.vessel.rot * DVec3::Y).normalize();
                let align_cos = nose_w.dot(burn_dir).clamp(-1.0, 1.0);

                if t_to_start <= 0.0 {
                    if (!self.vessel.has_active_burning_engines()
                        || self.vessel.active_engines_depleted())
                        && self.vessel.next_stage.is_some()
                        && !next_stage_recovery_only
                    {
                        self.trigger_stage();
                    }
                    if align_cos > 0.96 {
                        self.vessel.throttle = (rem_dv / 18.0).clamp(0.06, 1.0);
                    } else {
                        self.vessel.throttle = 0.0;
                    }
                } else {
                    self.vessel.throttle = 0.0;
                }
                self.sas.track_direction(self.vessel.rot, self.vessel.ang_vel, burn_dir)
            }
        } else if self.autopilot.enabled {
            let atmo_max = body.atmosphere.as_ref().map(|a| a.max_altitude_m).unwrap_or(0.0);
            let ap_cmd = self.autopilot.update(
                dt,
                &self.sas,
                self.vessel.pos,
                self.vessel.vel,
                v_surface,
                self.vessel.rot,
                self.vessel.ang_vel,
                alt,
                atmo_max,
                mu,
                r_body,
                &self.orbit,
                self.vessel.has_active_burning_engines(),
                self.vessel.active_engines_depleted(),
                self.vessel.next_stage.is_some(),
                next_stage_recovery_only,
                est_accel,
                self.aero_state.dynamic_pressure_pa,
            );
            if let Some(thr) = ap_cmd.desired_throttle {
                self.vessel.throttle = thr.clamp(0.0, 1.0);
            }
            if ap_cmd.request_stage {
                self.trigger_stage();
            }
            ap_cmd.torque_cmd_body
        } else {
            self.sas.update_with_maneuver(
                self.vessel.rot,
                self.vessel.ang_vel,
                self.vessel.pos,
                self.vessel.vel,
                v_surface,
                alt,
                self.manual_attitude_input,
                maneuver_dir_world,
            )
        };

        // 2. Propulsion burn (with optional radial-to-core Asparagus fuel crossfeed!)
        if self.crossfeed_enabled && self.vessel.throttle > 0.01 {
            step_asparagus_crossfeed(&mut self.vessel, &self.catalog);
        }
        let (thrust_world, gimbal_torque_body) =
            self.vessel
                .step_propulsion(&self.catalog, atmo.pressure_ratio, pilot_cmd_body, dt);

        // 2-elec. Electrical system (solar arrays in sunlight vs Earth umbral eclipse + reaction wheel drain)
        let sun_world = DVec3::new(0.75, 0.35, 0.56).normalize();
        let sas_active = self.sas.mode != SasMode::Off || self.autopilot.enabled || self.maneuver_auto_execute;
        self.power_state = step_electrical_system(
            &mut self.vessel,
            &self.catalog,
            sun_world,
            r_body,
            sas_active,
            pilot_cmd_body.length().clamp(0.0, 1.0),
            self.solar_deployed,
            dt,
        );

        // 2a. 6DOF RCS Linear Translation (H/N/I/J/K/L) on MonoPropellant
        let (rcs_force_world, rcs_act) = self.vessel.step_rcs_translation(
            self.manual_rcs_translation,
            dt,
            &self.catalog,
        );
        self.last_rcs_activity = rcs_act;

        // Track remaining Δv on active maneuver node during burn!
        let net_prop_force = thrust_world + rcs_force_world;
        if net_prop_force.length_squared() > 1.0 {
            if let Some(node) = &mut self.maneuver_node {
                if node.body_id == self.body_id {
                    let dv_applied_w = (net_prop_force / self.vessel.mass_props.total_mass_kg.max(10.0)) * dt;
                    let (p_hat, n_hat, r_hat) =
                        ManeuverNode::compute_burn_frame(self.vessel.pos, self.vessel.vel);
                    let cur_vec = p_hat * node.dv_prograde_m_s
                        + n_hat * node.dv_normal_m_s
                        + r_hat * node.dv_radial_m_s;
                    let rem_vec = cur_vec - dv_applied_w;
                    let t_diff = (self.mission_time_s - node.burn_time_s).abs();
                    if self.maneuver_auto_execute || t_diff < 120.0 {
                        if rem_vec.dot(cur_vec) <= 0.0 {
                            node.dv_prograde_m_s = 0.0;
                            node.dv_normal_m_s = 0.0;
                            node.dv_radial_m_s = 0.0;
                        } else {
                            node.dv_prograde_m_s = rem_vec.dot(p_hat);
                            node.dv_normal_m_s = rem_vec.dot(n_hat);
                            node.dv_radial_m_s = rem_vec.dot(r_hat);
                        }
                    }
                }
            }
        }

        // 2b. Smooth parachute canopy inflation (drogue -> full canopy over ~2.5 s)
        let up_now = self.vessel.pos / r_mag;
        let vertical_speed_now = v_surface.dot(up_now);
        let mach_est = if atmo.speed_of_sound_m_s > 1.0 {
            v_surface.length() / atmo.speed_of_sound_m_s
        } else {
            0.0
        };
        if self
            .vessel
            .step_parachutes(&self.catalog, atmo.pressure_pa, mach_est, vertical_speed_now, dt)
        {
            self.vessel.recompute_mass_properties(&self.catalog);
        }

        // 3. Aerodynamic drag, lift, stability torque, parachute pendulum torque, and Sutton-Graves heating
        let aero = compute_aero_forces_full(
            atmo,
            v_surface,
            self.vessel.rot,
            self.vessel.mass_props.com_body,
            self.vessel.mass_props.cop_body,
            self.vessel.mass_props.effective_drag_area,
            self.vessel.mass_props.wave_drag_factor,
            self.vessel.mass_props.effective_lift_coeff,
            self.vessel.mass_props.parachute_drag_area,
            self.vessel.mass_props.parachute_anchor_body,
            self.vessel.mass_props.nose_radius_m,
            self.vessel.mass_props.fin_control_torque_scale,
            pilot_cmd_body,
        );

        // 3b. Heat-shield ablation, thermal integration, and overheat destruction
        let mut max_temp = 288.15_f64;
        let mut overheated_uids: Vec<(u64, String, f64, f64)> = Vec::new();
        if !self.vessel.destroyed
            && (aero.heat_flux_w_m2 > 1.0 || self.aero_state.max_part_temp_k > 310.0)
        {
            let v_air_len = v_surface.length();
            let v_hat_body = if v_air_len > 1e-3 {
                self.vessel.rot.conjugate() * (v_surface / v_air_len)
            } else {
                DVec3::Y
            };
            // Retrograde / heat-shield-first orientation when airflow enters from -Y (v_hat_body.y < -0.25)
            // OR when a heat shield is integrated into the nose (e.g. Starship nose).
            let com_y = self.vessel.mass_props.com_body.y;

            // First check active heat shields facing the airflow so they can ablate and shield parts behind them!
            let mut shield_protection_frac = 0.0_f64;
            let mut shield_y_threshold = f64::NEG_INFINITY;
            let mut shield_blocks_above = true;

            for p in &mut self.vessel.parts {
                let Some(def) = self.catalog.part(&p.part_id) else {
                    continue;
                };
                let is_shield = def
                    .modules
                    .iter()
                    .any(|m| matches!(m, PartModule::HeatShield { .. }));
                if !is_shield || p.ablator_kg <= 1e-6 {
                    continue;
                }
                let at_bottom = p.vessel_pos.y <= com_y + 0.25;
                let facing_airflow = if at_bottom {
                    // Bottom-mounted shield protects during retrograde / blunt reentry (v_hat_body.y < 0.2)
                    v_hat_body.y <= 0.25
                } else {
                    // Nose-mounted integral shield protects during prograde reentry
                    v_hat_body.y >= -0.25
                };
                if facing_airflow && aero.heat_flux_w_m2 > ABLATION_THRESHOLD_W_M2 {
                    let sym = p.symmetry_count.max(1) as f64;
                    let shield_area = def.cross_section_m2 * sym;
                    let (burned_kg, net_flux) =
                        step_heatshield_ablation(p.ablator_kg, aero.heat_flux_w_m2, shield_area, dt);
                    if burned_kg > 0.0 {
                        p.ablator_kg = (p.ablator_kg - burned_kg).max(0.0);
                        let absorbed_frac = (1.0 - net_flux / aero.heat_flux_w_m2.max(1.0)).clamp(0.0, 0.75);
                        if absorbed_frac > shield_protection_frac {
                            shield_protection_frac = absorbed_frac;
                            shield_y_threshold = p.vessel_pos.y;
                            shield_blocks_above = at_bottom;
                        }
                    }
                }
            }

            // Compute leading windward thermal boundary layer amplification:
            // Unshielded exposed parts lack a blunt detached bow shock & phenolic TPS coating,
            // so their local stagnation-edge heating scales up on small nose radii (`probe_octo` etc.).
            for p in &mut self.vessel.parts {
                if let Some(def) = self.catalog.part(&p.part_id) {
                    let mut emiss = 0.65;
                    let mut is_shield = false;
                    for m in &def.modules {
                        if let PartModule::HeatShield { emissivity, .. } = m {
                            emiss = *emissivity;
                            is_shield = true;
                        }
                    }

                    // Determine convective exposure based on airflow direction (prograde vs retrograde)
                    let is_windward = if v_hat_body.y < -0.25 {
                        p.vessel_pos.y <= com_y + 0.1
                    } else {
                        p.vessel_pos.y >= com_y - 0.1
                    };
                    let mut exposure = if is_windward { 1.0 } else { 0.45 };

                    // Active heat-shield ablation absorbs up to 75% of incoming flux on the shield itself
                    // and wakes/protects the capsule stacked directly behind it!
                    if shield_protection_frac > 0.0 {
                        let behind_shield = if shield_blocks_above {
                            p.vessel_pos.y >= shield_y_threshold - 0.05
                        } else {
                            p.vessel_pos.y <= shield_y_threshold + 0.05
                        };
                        if is_shield {
                            exposure *= 1.0 - shield_protection_frac;
                        } else if behind_shield {
                            exposure *= (1.0 - shield_protection_frac) * 0.50;
                        }
                    }

                    // Outer skin thermal mass (~2.5% of dry mass for thin aluminum/composite skins,
                    // heavier carbon-phenolic tile mass on dedicated HeatShields)
                    let thermal_mass = if is_shield {
                        (def.dry_mass_kg * 120.0).max(12_000.0)
                    } else {
                        (def.dry_mass_kg * 22.0).max(2_200.0)
                    };
                    p.temperature_k = step_part_temperature(
                        p.temperature_k,
                        atmo.temperature_k,
                        aero.heat_flux_w_m2 * exposure,
                        emiss,
                        thermal_mass,
                        def.cross_section_m2,
                        dt,
                    );
                    max_temp = max_temp.max(p.temperature_k);

                    if p.temperature_k > def.max_temp_k {
                        overheated_uids.push((p.uid, def.name.clone(), p.temperature_k, def.max_temp_k));
                    }
                }
            }
        }

        if !overheated_uids.is_empty() {
            let catalog = self.catalog.clone();
            for (uid, part_name, temp_k, max_t) in overheated_uids {
                let exp_pos = self.vessel.part_world_pos(uid);
                let exp_radius = self
                    .vessel
                    .parts
                    .iter()
                    .find(|p| p.uid == uid)
                    .and_then(|p| catalog.part(&p.part_id))
                    .map(|d| (d.dimensions.max_radius().max(d.dimensions.height * 0.5) * 2.2) as f32)
                    .unwrap_or(2.2);
                let removed = self.vessel.destroy_part(uid, &catalog);
                if !removed.is_empty() {
                    self.mission_stats.parts_lost =
                        self.mission_stats.parts_lost.saturating_add(removed.len() as u32);
                    self.record_explosion(exp_pos, exp_radius);
                    self.record_event(
                        FlightEventKind::Overheat,
                        format!(
                            "{part_name} overheated ({temp_k:.0} K > {max_t:.0} K) and was destroyed"
                        ),
                    );
                    self.record_event(
                        FlightEventKind::PartDestroyed,
                        format!("Destroyed: {}", removed.join(", ")),
                    );
                }
            }
            if self.vessel.destroyed {
                self.record_explosion(self.vessel.pos, 6.0);
                self.record_event(
                    FlightEventKind::VesselDestroyed,
                    format!("{} lost to thermal overheat", self.vessel.name),
                );
            }
        }

        // 3c. Analytical aerodynamic structural breakup (Max-Q * sin(AoA) * slenderness)
        if !self.vessel.destroyed && !self.vessel.landed && aero.dynamic_pressure_pa > 12_000.0 {
            let lateral_q = aero.dynamic_pressure_pa * aero.aoa_rad.sin().abs();
            let slenderness =
                ((self.vessel.mass_props.top_extent_m - self.vessel.mass_props.bottom_extent_m) / 3.0)
                    .clamp(1.0, 8.0);
            let bend_stress_pa = lateral_q * slenderness;
            let stress_ratio = bend_stress_pa / STRUCTURAL_BREAK_STRESS_PA;
            self.last_aero_stress_ratio = stress_ratio;

            if stress_ratio >= 1.0 {
                self.aero_overstress_timer_s += dt;
                if self.aero_overstress_timer_s >= STRUCTURAL_BREAK_SUSTAIN_S {
                    self.aero_overstress_timer_s = 0.0;
                    if let Some((snap_uid, snap_name, snap_radius)) = self.pick_stressed_structural_joint() {
                        let snap_pos = self.vessel.part_world_pos(snap_uid);
                        let catalog = self.catalog.clone();
                        let (removed, detached_debris) = self.vessel.snap_structural_part(
                            snap_uid,
                            &catalog,
                            &mut self.next_debris_id,
                        );
                        if let Some(deb) = detached_debris {
                            self.debris.push(deb);
                        }
                        if !removed.is_empty() {
                            self.mission_stats.parts_lost = self
                                .mission_stats
                                .parts_lost
                                .saturating_add(removed.len() as u32);
                            self.record_explosion(snap_pos, snap_radius);
                            self.record_event(
                                FlightEventKind::StructuralFailure,
                                format!(
                                    "Aerodynamic breakup at Max-Q (q={:.1} kPa, AoA={:.1}°): {} snapped!",
                                    aero.dynamic_pressure_pa / 1000.0,
                                    aero.aoa_rad.to_degrees(),
                                    snap_name
                                ),
                            );
                            self.record_event(
                                FlightEventKind::PartDestroyed,
                                format!("Structural breakup lost: {}", removed.join(", ")),
                            );
                        }
                        if self.vessel.destroyed {
                            self.record_explosion(self.vessel.pos, 6.0);
                            self.record_event(
                                FlightEventKind::VesselDestroyed,
                                format!("{} broke apart at Max-Q", self.vessel.name),
                            );
                        }
                    }
                }
            } else {
                self.aero_overstress_timer_s = (self.aero_overstress_timer_s - dt * 2.0).max(0.0);
            }
        } else {
            self.last_aero_stress_ratio = 0.0;
            self.aero_overstress_timer_s = 0.0;
        }

        self.aero_state.dynamic_pressure_pa = aero.dynamic_pressure_pa;
        self.aero_state.mach = aero.mach;
        self.aero_state.aoa_rad = aero.aoa_rad;
        self.aero_state.heat_flux_w_m2 = aero.heat_flux_w_m2;
        self.aero_state.max_part_temp_k = max_temp;
        if aero.dynamic_pressure_pa > self.aero_state.max_q_pa {
            self.aero_state.max_q_pa = aero.dynamic_pressure_pa;
        }

        // If vessel is already completely destroyed, keep coasting safely without panicking
        if self.vessel.destroyed {
            let (new_pos, new_vel) = rk4_translate(
                self.vessel.pos,
                self.vessel.vel,
                DVec3::ZERO,
                mu,
                r_body,
                j2,
                dt,
            );
            let min_r = r_body + 1.0;
            if new_pos.length() <= min_r {
                let up_clamped = new_pos.normalize_or(up_now);
                self.vessel.pos = up_clamped * min_r;
                self.vessel.vel = omega_vec.cross(self.vessel.pos);
                self.vessel.landed = true;
            } else {
                self.vessel.pos = new_pos;
                self.vessel.vel = new_vel;
            }
            self.step_debris(dt, &body, omega_vec);
            self.mission_time_s += dt;
            self.orbit = KeplerianElements::from_state(self.vessel.pos, self.vessel.vel, mu, r_body);
            let alt_now = self.vessel.pos.length() - r_body;
            let spd_now = (self.vessel.vel - omega_vec.cross(self.vessel.pos)).length();
            self.update_mission_stats(&body, alt_now, spd_now, 0.0);
            self.prune_explosions();
            return;
        }

        // 4. Check launchpad / ground hold vs liftoff
        let mass = self.vessel.mass_props.total_mass_kg.max(10.0);
        let grav_now = gravity_accel(self.vessel.pos, mu, r_body, j2);

        if self.vessel.landed {
            let net_up_accel = (thrust_world / mass + grav_now).dot(up_now);
            let body_rot_inv = DQuat::from_rotation_y(-self.planet_rotation_rad());
            let dir_body_fixed = (body_rot_inv * up_now).normalize();
            let ground_h = terrain_height_at(&body, dir_body_fixed, self.launchpad_up_body_fixed);
            let pad_surface_r = r_body
                + ground_h
                + (self.vessel.mass_props.com_body.y - self.vessel.mass_props.bottom_extent_m).max(0.5);

            if net_up_accel > 0.15 {
                // Liftoff!
                self.vessel.landed = false;
                self.vessel.splashed = false;
                self.record_event(FlightEventKind::Liftoff, format!("{} liftoff!", self.vessel.name));
            } else {
                // Stay cleanly clamped to rotating planetary surface
                let rot_step = DQuat::from_rotation_y(body.angular_velocity_rad_s() * dt);
                self.vessel.pos = (rot_step * self.vessel.pos).normalize() * pad_surface_r;
                self.vessel.vel = omega_vec.cross(self.vessel.pos);
                self.vessel.rot = (rot_step * self.vessel.rot).normalize();
                self.vessel.ang_vel = DVec3::ZERO;
                self.mission_time_s += dt;
                self.orbit = KeplerianElements::from_state(self.vessel.pos, self.vessel.vel, mu, r_body);
                self.update_mission_stats(&body, ground_h, 0.0, 1.0);
                self.prune_explosions();
                return;
            }
        }

        // 5. Translational Integration: RK4 (default 2-body + J2) OR Symplectic Yoshida-4 N-Body!
        let non_grav_accel = (thrust_world + rcs_force_world + aero.force_world) / mass;
        let (new_pos, new_vel) = if self.use_nbody_integrator {
            step_yoshida4_nbody(
                self.vessel.pos,
                self.vessel.vel,
                non_grav_accel,
                self.mission_time_s,
                dt,
                &body,
                &self.catalog,
            )
        } else {
            rk4_translate(
                self.vessel.pos,
                self.vessel.vel,
                non_grav_accel,
                mu,
                r_body,
                j2,
                dt,
            )
        };
        self.vessel.pos = new_pos;
        self.vessel.vel = new_vel;

        // 6. Rigid-body Attitude Integration (reaction wheels disabled if battery dead! + RCS + TVG gimbal + aero + chute)
        let rcs_att_nm = self.vessel.rcs_attitude_torque_nm(&self.catalog);
        let rw_eff = if self.power_state.powered {
            self.vessel.mass_props.reaction_torque_nm
        } else {
            0.0
        };
        let rw_torque = pilot_cmd_body * (rw_eff + rcs_att_nm);
        let chute_damp_torque = if self.vessel.mass_props.parachute_drag_area > 1.0 {
            // Aerodynamic canopy shroud damping prevents perpetual pendulum swinging under the chute
            -self.vessel.ang_vel * (self.vessel.mass_props.inertia_diag_body * 3.5)
        } else {
            DVec3::ZERO
        };
        let total_torque_body = rw_torque + gimbal_torque_body + aero.torque_body + chute_damp_torque;

        // Euler's rigid body equations in principal axes:
        // I * w_dot + w × (I * w) = tau
        let i_diag = self.vessel.mass_props.inertia_diag_body;
        let inv_i = self.vessel.mass_props.inv_inertia_diag_body;
        let w = self.vessel.ang_vel;
        let iw = i_diag * w;
        let gyro = w.cross(iw);
        let alpha_body = (total_torque_body - gyro) * inv_i;

        self.vessel.ang_vel = (w + alpha_body * dt).clamp(DVec3::splat(-4.5), DVec3::splat(4.5));
        let dq_axis = self.vessel.ang_vel * dt;
        let angle = dq_axis.length();
        if angle > 1e-12 {
            let dq = DQuat::from_axis_angle(dq_axis / angle, angle);
            self.vessel.rot = (self.vessel.rot * dq).normalize();
        }

        // 7. Realistic surface terrain contact, landing-leg spring-damper settling, and impact destruction
        let com_above_bottom =
            (self.vessel.mass_props.com_body.y - self.vessel.mass_props.bottom_extent_m).max(0.5);
        let r_after = self.vessel.pos.length().max(1.0);
        let up_after = self.vessel.pos / r_after;
        let body_rot_after = DQuat::from_rotation_y(-(body.angular_velocity_rad_s() * (self.mission_time_s + dt)));
        let dir_body_fixed = (body_rot_after * up_after).normalize();
        let ground_height = terrain_height_at(&body, dir_body_fixed, self.launchpad_up_body_fixed);
        let min_r = r_body + ground_height + com_above_bottom;

        if r_after <= min_r {
            let penetration = (min_r - r_after).max(0.0);
            let v_ground = omega_vec.cross(self.vessel.pos);
            let v_surf_after = self.vessel.vel - v_ground;
            let v_vert = v_surf_after.dot(up_after);
            let impact_speed = (-v_vert).max(0.0);

            let has_active_legs = self.vessel.has_active_landing_legs();
            let has_chute = self.vessel.max_parachute_deploy_frac() > 0.25;
            let is_water = ground_height <= 0.05 && body.atmosphere.is_some();

            let base_safe_v = if has_active_legs {
                14.5
            } else if has_chute {
                14.0
            } else {
                9.0
            };
            let safe_v_limit = if is_water {
                base_safe_v + 3.0
            } else {
                base_safe_v
            };

            if impact_speed > safe_v_limit {
                // Hard impact (ground or water): destroy bottom-most impacting part (or whole vessel if root pod > 22 m/s)
                let bottom_part = self
                    .vessel
                    .parts
                    .iter()
                    .min_by(|a, b| {
                        a.vessel_pos
                            .y
                            .partial_cmp(&b.vessel_pos.y)
                            .unwrap_or(std::cmp::Ordering::Equal)
                    })
                    .map(|p| (p.uid, p.parent_uid.is_none(), p.part_id.clone()));

                let catalog = self.catalog.clone();
                if let Some((uid, is_root, part_id)) = bottom_part {
                    let exp_pos = self.vessel.part_world_pos(uid);
                    let exp_radius = catalog
                        .part(&part_id)
                        .map(|d| (d.dimensions.max_radius().max(d.dimensions.height * 0.5) * 2.4) as f32)
                        .unwrap_or(2.5);
                    let part_name = catalog
                        .part(&part_id)
                        .map(|d| d.name.clone())
                        .unwrap_or(part_id);
                    let surface_label = if is_water { "water" } else { "surface" };
                    if is_root && impact_speed > 22.0 {
                        let removed = self.vessel.destroy_part(uid, &catalog);
                        self.mission_stats.parts_lost = self
                            .mission_stats
                            .parts_lost
                            .saturating_add(removed.len() as u32);
                        self.vessel.destroyed = true;
                        self.vessel.pos = up_after * (r_body + ground_height + 0.5);
                        self.vessel.vel = omega_vec.cross(self.vessel.pos);
                        self.vessel.ang_vel = DVec3::ZERO;
                        self.vessel.landed = true;
                        self.record_explosion(exp_pos, exp_radius.max(5.5));
                        self.record_event(
                            FlightEventKind::Impact,
                            format!(
                                "Catastrophic {surface_label} impact at {impact_speed:.1} m/s: {part_name} destroyed"
                            ),
                        );
                        self.record_event(
                            FlightEventKind::VesselDestroyed,
                            format!("{} destroyed on {surface_label} impact", self.vessel.name),
                        );
                    } else {
                        let removed = self.vessel.destroy_part(uid, &catalog);
                        if !removed.is_empty() {
                            self.mission_stats.parts_lost = self
                                .mission_stats
                                .parts_lost
                                .saturating_add(removed.len() as u32);
                            self.record_explosion(exp_pos, exp_radius);
                        }
                        self.record_event(
                            FlightEventKind::Impact,
                            format!(
                                "Hard {surface_label} impact at {impact_speed:.1} m/s (limit {safe_v_limit:.1} m/s)"
                            ),
                        );
                        if !removed.is_empty() {
                            self.record_event(
                                FlightEventKind::PartDestroyed,
                                format!("Impact destroyed: {}", removed.join(", ")),
                            );
                        }
                        // Energy-dissipating inelastic crush bounce + friction on remaining structure
                        let new_com_above = (self.vessel.mass_props.com_body.y
                            - self.vessel.mass_props.bottom_extent_m)
                            .max(0.5);
                        self.vessel.pos = up_after * (r_body + ground_height + new_com_above);
                        let v_horiz = v_surf_after - up_after * v_vert;
                        let residual_up = (impact_speed * 0.12).min(2.5);
                        self.vessel.vel = omega_vec.cross(self.vessel.pos)
                            + up_after * residual_up
                            + v_horiz * 0.45;
                        self.vessel.ang_vel *= 0.5;
                        if self.vessel.destroyed {
                            self.vessel.vel = omega_vec.cross(self.vessel.pos);
                            self.vessel.ang_vel = DVec3::ZERO;
                            self.vessel.landed = true;
                            self.record_explosion(self.vessel.pos, 5.5);
                            self.record_event(
                                FlightEventKind::VesselDestroyed,
                                format!("{} destroyed on {surface_label} impact", self.vessel.name),
                            );
                        }
                    }
                }
            } else if v_vert <= 0.5 {
                // Safe landing / ocean splashdown envelope
                let v_horiz = v_surf_after - up_after * v_vert;
                let horiz_speed = v_horiz.length();
                let g_local = mu / (r_after * r_after);

                if is_water {
                    // Hydrodynamic buoyancy + heavy water damping + strong horizontal water drag
                    let k_buoy = 16.0;
                    let c_water = 14.0;
                    let a_norm = (k_buoy * penetration + c_water * impact_speed).min(5.0 * g_local);
                    let new_v_vert = (v_vert + a_norm * dt).min(0.45);
                    let water_horiz_damp = (1.0 - 4.5 * dt).clamp(0.0, 1.0);
                    let new_v_horiz = v_horiz * water_horiz_damp;

                    self.vessel.pos = up_after * min_r;
                    self.vessel.vel = omega_vec.cross(self.vessel.pos)
                        + up_after * new_v_vert.max(0.0)
                        + new_v_horiz;
                    self.vessel.ang_vel *= (1.0 - 7.5 * dt).clamp(0.0, 1.0);

                    if new_v_vert.abs() < 0.75 && new_v_horiz.length() < 0.85 {
                        self.vessel.vel = omega_vec.cross(self.vessel.pos);
                        self.vessel.ang_vel = DVec3::ZERO;
                        self.vessel.landed = true;
                        self.vessel.splashed = true;
                        let mut had_chutes = false;
                        for p in &mut self.vessel.parts {
                            if p.parachute_deploy_frac > 0.0 {
                                p.parachute_deploy_frac = 0.0;
                                had_chutes = true;
                            }
                        }
                        if had_chutes {
                            self.vessel.mark_mass_dirty();
                            self.vessel.recompute_mass_properties(&self.catalog);
                        }
                        self.record_event(
                            FlightEventKind::Splashdown,
                            format!("Safe splashdown at {impact_speed:.1} m/s!"),
                        );
                    }
                } else {
                    // Dry terrain: damped spring-damper settling + surface friction braking
                    // Deployed landing legs provide softer spring stiffness + hydraulic damping
                    let (k_spring, c_damp, mu_fric) = if has_active_legs {
                        (24.0, 11.5, 0.85)
                    } else {
                        (36.0, 14.0, 0.95)
                    };

                    // Spring-damper normal acceleration (clamped so thin dt stays rock-solid)
                    let a_norm = (k_spring * penetration + c_damp * impact_speed).min(6.0 * g_local);
                    let new_v_vert = (v_vert + a_norm * dt).min(0.6);

                    // Coulomb surface friction smoothly brakes horizontal speed to rest
                    let decel_fric = (mu_fric * g_local * dt).max(0.0);
                    let new_v_horiz = if horiz_speed > decel_fric {
                        v_horiz * ((horiz_speed - decel_fric) / horiz_speed)
                    } else {
                        DVec3::ZERO
                    };

                    // Clamp position onto ground deck so vessel never sinks beneath terrain
                    self.vessel.pos = up_after * min_r;
                    self.vessel.vel = omega_vec.cross(self.vessel.pos)
                        + up_after * new_v_vert.max(0.0)
                        + new_v_horiz;
                    // Damp tipping angular velocity smoothly on surface contact
                    self.vessel.ang_vel *= (1.0 - 6.0 * dt).clamp(0.0, 1.0);

                    // Settle cleanly into landed state once vertical + horizontal motion is absorbed
                    if new_v_vert.abs() < 0.75 && new_v_horiz.length() < 0.85 {
                        self.vessel.vel = omega_vec.cross(self.vessel.pos);
                        self.vessel.ang_vel = DVec3::ZERO;
                        self.vessel.landed = true;
                        self.vessel.splashed = false;
                        // Collapse parachutes upon touchdown
                        let mut had_chutes = false;
                        for p in &mut self.vessel.parts {
                            if p.parachute_deploy_frac > 0.0 {
                                p.parachute_deploy_frac = 0.0;
                                had_chutes = true;
                            }
                        }
                        if had_chutes {
                            self.vessel.mark_mass_dirty();
                            self.vessel.recompute_mass_properties(&self.catalog);
                        }
                        self.record_event(
                            FlightEventKind::Touchdown,
                            format!(
                                "Safe touchdown at {impact_speed:.1} m/s (ground alt {ground_height:.1} m)"
                            ),
                        );
                    }
                }
            }
        }

        // 8. Step detached stage debris independently
        self.step_debris(dt, &body, omega_vec);

        self.mission_time_s += dt;
        if self.universe.vessels.len() > 1 {
            self.universe.step_background_vessels(&self.catalog, dt);
        }
        self.orbit = KeplerianElements::from_state(self.vessel.pos, self.vessel.vel, mu, r_body);
        let alt_end = self.vessel.pos.length() - r_body;
        let v_srf_end = (self.vessel.vel - omega_vec.cross(self.vessel.pos)).length();
        let speed_for_stats = v_srf_end.max(self.vessel.vel.length());
        let felt_gee = non_grav_accel.length() / crate::G0;
        self.update_mission_stats(&body, alt_end, speed_for_stats, felt_gee);
        self.prune_explosions();

        // 9. Check Patched Conics SOI entry/exit (e.g., Terran <-> Selene)
        self.check_and_apply_soi_transition();
    }

    fn update_mission_stats(&mut self, body: &BodyDef, alt_m: f64, speed_m_s: f64, gee: f64) {
        if alt_m > self.mission_stats.max_altitude_m {
            self.mission_stats.max_altitude_m = alt_m;
        }
        if speed_m_s > self.mission_stats.max_speed_m_s {
            self.mission_stats.max_speed_m_s = speed_m_s;
        }
        if gee > self.mission_stats.max_gee {
            self.mission_stats.max_gee = gee;
        }
        if self.aero_state.dynamic_pressure_pa > self.mission_stats.max_q_pa {
            self.mission_stats.max_q_pa = self.aero_state.dynamic_pressure_pa;
        }
        if self.aero_state.max_part_temp_k > self.mission_stats.max_temp_k {
            self.mission_stats.max_temp_k = self.aero_state.max_part_temp_k;
        }
        let atmo_max = body
            .atmosphere
            .as_ref()
            .map(|a| a.max_altitude_m)
            .unwrap_or(0.0);
        if alt_m > atmo_max {
            self.mission_stats.reached_space = true;
        }
        if self.orbit.periapsis_alt_m > atmo_max && self.orbit.eccentricity < 1.0 {
            self.mission_stats.achieved_orbit = true;
        }
    }

    fn prune_explosions(&mut self) {
        let cutoff = self.mission_time_s - EXPLOSION_RETENTION_S;
        self.explosions.retain(|e| e.time_s >= cutoff);
    }

    /// Pick the weakest stressed non-root structural joint for aerodynamic Max-Q breakup:
    /// prefers an inline decoupler or mid/lower stack tank with children or below CoM.
    fn pick_stressed_structural_joint(&self) -> Option<(u64, String, f32)> {
        let com_y = self.vessel.mass_props.com_body.y;
        let mut child_counts: std::collections::HashMap<u64, usize> =
            std::collections::HashMap::new();
        for p in &self.vessel.parts {
            if let Some(pid) = p.parent_uid {
                *child_counts.entry(pid).or_insert(0) += 1;
            }
        }

        let mut best: Option<(f64, u64, String, f32)> = None;
        for p in &self.vessel.parts {
            if p.parent_uid.is_none() {
                continue;
            }
            let Some(def) = self.catalog.part(&p.part_id) else {
                continue;
            };
            let has_children = child_counts.get(&p.uid).copied().unwrap_or(0) > 0;
            let below_com = p.vessel_pos.y <= com_y + 0.5;
            let dist_from_com = (p.vessel_pos.y - com_y).abs();

            // Priority score: inline decouplers with children are classic bending weakpoints,
            // followed by mid/lower-stack tanks/parts carrying lower subtrees.
            let mut score = 0.0;
            if def.is_decoupler() && p.attach_mode != sim_data::AttachMode::Radial {
                score += 100.0;
            } else if def.is_decoupler() {
                score += 65.0;
            } else if def.modules.iter().any(|m| matches!(m, PartModule::Tank { .. })) {
                score += 50.0;
            } else {
                score += 20.0;
            }
            if has_children {
                score += 35.0;
            }
            if below_com {
                score += 15.0;
            }
            // Prefer joints near peak bending moment (closer to mid-stack / slightly below CoM)
            score += (12.0 - dist_from_com).max(0.0);

            let radius =
                (def.dimensions.max_radius().max(def.dimensions.height * 0.5) * 2.5) as f32;
            if best.as_ref().map_or(true, |b| score > b.0) {
                best = Some((score, p.uid, def.name.clone(), radius.max(2.0)));
            }
        }
        best.map(|(_, uid, name, r)| (uid, name, r))
    }

    fn step_debris(&mut self, dt: f64, body: &BodyDef, omega_vec: DVec3) {
        let mu = body.mu_m3_s2;
        let r_body = body.radius_m;
        let j2 = body.j2;

        for d in &mut self.debris {
            d.age_s += dt;
            let r_mag = d.pos.length().max(1.0);
            let alt = r_mag - r_body;
            let atmo = sample_atmosphere(body.atmosphere.as_ref(), alt);
            let v_air = d.vel - omega_vec.cross(d.pos);
            let v_len = v_air.length();
            let drag_accel = if atmo.density_kg_m3 > 1e-12 && v_len > 1e-3 {
                let q = 0.5 * atmo.density_kg_m3 * v_len * v_len;
                -(v_air / v_len) * (q * d.drag_area / d.mass_kg.max(10.0))
            } else {
                DVec3::ZERO
            };
            let (np, nv) = rk4_translate(d.pos, d.vel, drag_accel, mu, r_body, j2, dt);
            d.pos = np;
            d.vel = nv;

            let ang = d.ang_vel.length() * dt;
            if ang > 1e-9 {
                d.rot = (d.rot * DQuat::from_axis_angle(d.ang_vel.normalize(), ang)).normalize();
            }
        }
        // Despawn debris that impacted the surface
        self.debris.retain(|d| d.pos.length() > r_body && d.age_s < 1800.0);
    }

    fn next_stage_is_recovery_only(&self) -> bool {
        let Some(ns) = self.vessel.next_stage else {
            return false;
        };
        let mut has_any = false;
        let mut has_propulsion_or_decoupler = false;
        for p in &self.vessel.parts {
            if p.stage_index == ns {
                if let Some(def) = self.catalog.part(&p.part_id) {
                    if def.is_engine() || def.is_decoupler() {
                        has_propulsion_or_decoupler = true;
                    }
                    if def.is_parachute() {
                        has_any = true;
                    }
                }
            }
        }
        has_any && !has_propulsion_or_decoupler
    }

    fn estimate_active_stage_max_accel(&self, pressure_ratio: f64) -> f64 {
        let mut f_sum = 0.0;
        for p in &self.vessel.parts {
            if p.engine_active && !p.engine_flameout {
                if let Some(def) = self.catalog.part(&p.part_id) {
                    if let Some((f_vac, f_sl, _, _, _, _, _)) = crate::craft::extract_engine_spec(def) {
                        let sym = p.symmetry_count.max(1) as f64;
                        f_sum += (f_vac - (f_vac - f_sl) * pressure_ratio.clamp(0.0, 1.0)) * sym;
                    }
                }
            }
        }
        f_sum / self.vessel.mass_props.total_mass_kg.max(10.0)
    }

    /// Estimate remaining vacuum Delta-V of all remaining fuel on the active vessel.
    pub fn remaining_vessel_dv_vac(&self) -> f64 {
        // Construct a live snapshot blueprint from remaining runtime parts with their live fill ratios
        let mut live_parts = Vec::with_capacity(self.vessel.parts.len());
        for p in &self.vessel.parts {
            let mut has_propellant_tank = false;
            let mut cap_sum = 0.0;
            let mut cur_sum = 0.0;
            for (rid, &c) in &p.capacities_m3 {
                let dens = self.catalog.resource(rid).map(|r| r.density_kg_per_m3).unwrap_or(0.0);
                if dens > 0.0 {
                    has_propellant_tank = true;
                    cap_sum += c * dens;
                    cur_sum += p.resources_m3.get(rid).copied().unwrap_or(0.0) * dens;
                }
            }
            let fill = if has_propellant_tank && cap_sum > 1e-6 {
                (cur_sum / cap_sum).clamp(0.0, 1.0)
            } else {
                0.0
            };
            live_parts.push(sim_data::PartInstance {
                uid: p.uid,
                part_id: p.part_id.clone(),
                parent_uid: p.parent_uid,
                attach_mode: p.attach_mode,
                local_offset: p.vessel_pos.to_array(),
                symmetry_count: p.symmetry_count,
                stage_index: p.stage_index,
                fuel_fill_ratio: fill,
            });
        }
        let bp = VesselBlueprint {
            name: self.vessel.name.clone(),
            description: String::new(),
            target_body_id: self.body_id.clone(),
            parts: live_parts,
        };
        let summary: VesselDeltaVSummary =
            analyze_staging(&bp, &self.catalog, self.body().surface_gravity_m_s2());
        summary.total_dv_vac_m_s
    }

    /// Snapshot rich flight telemetry for HUD, Navball, and automated assertions.
    pub fn telemetry(&self) -> FlightTelemetry {
        let body = self.body();
        let r = self.vessel.pos.length().max(1.0);
        let alt = r - body.radius_m;
        let up = self.vessel.pos / r;
        let east = DVec3::Y.cross(up).normalize_or(DVec3::NEG_Z);
        let north = up.cross(east).normalize_or(DVec3::Y);

        let omega = DVec3::new(0.0, body.angular_velocity_rad_s(), 0.0);
        let v_srf = self.vessel.vel - omega.cross(self.vessel.pos);
        let v_orb = self.vessel.vel;
        let vertical_speed = v_srf.dot(up);

        let nose = (self.vessel.rot * DVec3::Y).normalize();
        let right = (self.vessel.rot * DVec3::X).normalize();
        let (pitch_deg, heading_deg) = dir_to_pitch_heading_deg(nose, up, north, east);

        // Roll relative to local horizon
        let horiz_right = (right - up * right.dot(up)).normalize_or(east);
        let roll_deg = up.dot(right).asin().to_degrees();
        let _ = horiz_right;

        let pro_ref = if alt < 30_000.0 && v_srf.length() > 5.0 {
            v_srf.normalize()
        } else if v_orb.length() > 5.0 {
            v_orb.normalize()
        } else {
            up
        };
        let (prograde_pitch_deg, prograde_heading_deg) =
            dir_to_pitch_heading_deg(pro_ref, up, north, east);

        let g_local = body.mu_m3_s2 / (r * r);
        let twr = self.vessel.current_thrust_n / (self.vessel.mass_props.total_mass_kg * g_local).max(1.0);

        let (m_rem_dv, m_t_node, m_burn_s, m_pitch, m_hdg) = if let Some(node) = &self.maneuver_node {
            if node.body_id == self.body_id && node.total_dv_m_s() > 0.1 {
                let burn_dir = self
                    .maneuver_prediction
                    .as_ref()
                    .and_then(|p| p.burn_dir_inertial.try_normalize())
                    .unwrap_or_else(|| {
                        node.dv_vector_inertial(self.vessel.pos, self.vessel.vel)
                            .normalize_or(up)
                    });
                let (mp, mh) = dir_to_pitch_heading_deg(burn_dir, up, north, east);
                let max_accel = self.estimate_active_stage_max_accel(0.0).max(0.5);
                let max_f = max_accel * self.vessel.mass_props.total_mass_kg;
                let bt = node.estimate_burn_time_s(
                    self.vessel.mass_props.total_mass_kg,
                    max_f,
                    self.vessel.current_isp_s.max(320.0),
                );
                (
                    Some(node.total_dv_m_s()),
                    Some(node.burn_time_s - self.mission_time_s),
                    Some(bt),
                    Some(mp),
                    Some(mh),
                )
            } else {
                (None, None, None, None, None)
            }
        } else {
            (None, None, None, None, None)
        };

        FlightTelemetry {
            mission_time_s: self.mission_time_s,
            altitude_m: alt,
            vertical_speed_m_s: vertical_speed,
            surface_speed_m_s: v_srf.length(),
            orbital_speed_m_s: v_orb.length(),
            heading_deg,
            pitch_deg,
            roll_deg,
            prograde_pitch_deg,
            prograde_heading_deg,
            thrust_n: self.vessel.current_thrust_n,
            isp_s: self.vessel.current_isp_s,
            twr_current: twr,
            wet_mass_kg: self.vessel.mass_props.total_mass_kg,
            propellant_mass_kg: self.vessel.mass_props.propellant_mass_kg,
            active_stage_fuel_frac: self.vessel.active_stage_fuel_fraction(&self.catalog),
            remaining_dv_vac_m_s: self.remaining_vessel_dv_vac(),
            atmo: self.last_atmo,
            aero: self.aero_state,
            orbit: self.orbit,
            warp_factor: self.effective_warp_factor(),
            warp_mode: self.effective_warp_mode(),
            sas_mode: self.sas.mode,
            autopilot_enabled: self.autopilot.enabled,
            autopilot_phase: self.autopilot.phase,
            landed: self.vessel.landed,
            splashed: self.vessel.splashed,
            landing_legs_deployed: self.vessel.landing_legs_deployed,
            has_landing_legs: self.vessel.has_landing_legs(),
            rcs_enabled: self.vessel.rcs_enabled,
            rcs_activity: self.last_rcs_activity,
            monoprop_kg: self.vessel.monoprop_remaining_kg(&self.catalog),
            aero_stress_ratio: self.last_aero_stress_ratio,
            debris_count: self.debris.len(),
            parachute_deploy_frac: self.vessel.max_parachute_deploy_frac(),
            ablator_remaining_kg: self.vessel.total_ablator_kg(),
            vessel_destroyed: self.vessel.destroyed,
            body_id: body.id.clone(),
            body_name: body.name.clone(),
            maneuver_remaining_dv_m_s: m_rem_dv,
            maneuver_time_to_node_s: m_t_node,
            maneuver_burn_time_s: m_burn_s,
            maneuver_pitch_deg: m_pitch,
            maneuver_heading_deg: m_hdg,
            power: self.power_state,
            rendezvous: self.rendezvous,
            tracked_vessel_count: self.universe.vessels.len(),
        }
    }
}

#[inline]
fn smoothstep(edge0: f64, edge1: f64, x: f64) -> f64 {
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Deterministic surface terrain height (meters above sea level) at unit `body_fixed_dir` relative
/// to the Space Center launchpad `pad_dir`:
/// - Flat Space Center plateau within `0..1800 m` of `pad_dir` at `site_alt` (default 10 m)
/// - Coastal ocean to the east (`0.0 m` sea level)
/// - Gentle rolling hills inland to the west/north/south
/// - On airless bodies (no atmosphere/launch site), smooth low-relief craters & mare plains.
pub fn terrain_height_at(body: &BodyDef, body_fixed_dir: DVec3, pad_dir: DVec3) -> f64 {
    let dir = body_fixed_dir.normalize_or(DVec3::X);
    let pad = pad_dir.normalize_or(DVec3::X);
    let site_alt = body
        .launch_site
        .as_ref()
        .map(|s| s.altitude_m)
        .unwrap_or(0.0);

    // Local tangent-plane East/North coordinates (meters) around `pad_dir`
    let east_hat = DVec3::Y.cross(pad).normalize_or(DVec3::NEG_Z);
    let north_hat = pad.cross(east_hat).normalize_or(DVec3::Y);
    let cos_ang = dir.dot(pad).clamp(-1.0, 1.0);
    let arc_dist_m = cos_ang.acos() * body.radius_m;

    // Fast exact plateau return right around the launchpad (0..1800 m flat at site_alt)
    if body.launch_site.is_some() && arc_dist_m <= 1800.0 {
        return site_alt;
    }

    let tangent = dir - pad * cos_ang;
    let tang_len = tangent.length();
    let (e_m, n_m) = if tang_len > 1e-12 {
        let dir_t = tangent / tang_len;
        (dir_t.dot(east_hat) * arc_dist_m, dir_t.dot(north_hat) * arc_dist_m)
    } else {
        (0.0, 0.0)
    };

    if body.launch_site.is_none() {
        // Airless moon/body: gentle deterministic sinusoidal crater/mare relief (always >= 0)
        let h = 35.0
            + 28.0 * (dir.x * 19.0 + dir.z * 13.0).sin() * (dir.y * 17.0).cos()
            + 14.0 * (dir.x * 47.0 - dir.y * 31.0).sin();
        return h.max(0.0);
    }

    // Winding coastline ~4.2 km east of the launchpad (matches planet_gfx.rs terrain layout)
    let coast_e = 4200.0 + 850.0 * (n_m * 0.00024).sin() + 420.0 * (n_m * 0.00068 + 1.1).cos();
    let inland_m = coast_e - e_m; // > 0 inland, < 0 ocean

    // Eastern ocean clamps cleanly to 0.0 m sea level
    if inland_m <= -60.0 {
        return 0.0;
    }

    // Coastal rise from sea level beach to coastal plain at site_alt
    let plain_h = smoothstep(-60.0, 1200.0, inland_m) * site_alt;

    // Gentle deterministic rolling hills inland starting beyond the KSC apron
    let hills_env = smoothstep(1800.0, 6500.0, arc_dist_m) * smoothstep(200.0, 3200.0, inland_m);
    let hill_wave = 0.5
        + 0.30 * (e_m * 0.00042 + 0.7).sin() * (n_m * 0.00037 - 0.4).cos()
        + 0.20 * (e_m * 0.00091 - n_m * 0.00073).sin();
    let rolling_hills = hills_env * hill_wave.max(0.0) * 260.0;

    let raw_h = plain_h + rolling_hills;
    // Smooth blend from the 1800 m flat Space Center plateau out into surrounding terrain
    let flat_blend = 1.0 - smoothstep(1800.0, 2400.0, arc_dist_m);
    let h = raw_h * (1.0 - flat_blend) + site_alt * flat_blend;
    h.max(0.0)
}

#[inline]
fn dir_to_pitch_heading_deg(dir: DVec3, up: DVec3, north: DVec3, east: DVec3) -> (f64, f64) {
    let pitch = dir.dot(up).clamp(-1.0, 1.0).asin().to_degrees();
    let n = dir.dot(north);
    let e = dir.dot(east);
    let mut hdg = e.atan2(n).to_degrees();
    if hdg < 0.0 {
        hdg += 360.0;
    }
    (pitch, hdg)
}

/// Inverse-square gravity plus J2 oblateness perturbation (spin axis = +Y).
#[inline]
pub fn gravity_accel(pos: DVec3, mu: f64, r_eq: f64, j2: f64) -> DVec3 {
    let r2 = pos.length_squared().max(1.0);
    let r = r2.sqrt();
    let inv_r3 = 1.0 / (r2 * r);
    let mut acc = -mu * inv_r3 * pos;

    if j2.abs() > 1e-12 {
        let sin_lat_sq = (pos.y * pos.y) / r2;
        let factor = 1.5 * j2 * mu * (r_eq * r_eq) / (r2 * r2 * r);
        let xz_mult = 5.0 * sin_lat_sq - 1.0;
        let y_mult = 5.0 * sin_lat_sq - 3.0;
        acc.x += factor * pos.x * xz_mult;
        acc.y += factor * pos.y * y_mult;
        acc.z += factor * pos.z * xz_mult;
    }
    acc
}

/// 4th-order Runge-Kutta translational step in `f64` inertial coordinates.
#[inline]
pub fn rk4_translate(
    pos: DVec3,
    vel: DVec3,
    const_non_grav_accel: DVec3,
    mu: f64,
    r_eq: f64,
    j2: f64,
    dt: f64,
) -> (DVec3, DVec3) {
    let k1_v = gravity_accel(pos, mu, r_eq, j2) + const_non_grav_accel;
    let k1_r = vel;

    let k2_v = gravity_accel(pos + 0.5 * dt * k1_r, mu, r_eq, j2) + const_non_grav_accel;
    let k2_r = vel + 0.5 * dt * k1_v;

    let k3_v = gravity_accel(pos + 0.5 * dt * k2_r, mu, r_eq, j2) + const_non_grav_accel;
    let k3_r = vel + 0.5 * dt * k2_v;

    let k4_v = gravity_accel(pos + dt * k3_r, mu, r_eq, j2) + const_non_grav_accel;
    let k4_r = vel + dt * k3_v;

    let new_pos = pos + (dt / 6.0) * (k1_r + 2.0 * k2_r + 2.0 * k3_r + k4_r);
    let new_vel = vel + (dt / 6.0) * (k1_v + 2.0 * k2_v + 2.0 * k3_v + k4_v);
    (new_pos, new_vel)
}
