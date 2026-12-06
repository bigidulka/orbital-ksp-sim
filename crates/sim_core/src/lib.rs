//! Zero-UI, deterministic `f64` orbital & atmospheric rocket flight kernel.
//!
//! Coordinate convention (planet-centered inertial frame):
//! - Origin at primary body center (`f64` meters).
//! - `+Y` = North spin axis (body rotates around `+Y` at `+omega` rad/s, so at `(R, 0, 0)` the
//!   local surface velocity is `(0, 0, -R*omega)` or wait — right-handed `+Y` rotation moves `+X` toward `-Z`!).
//!   Specifically, for right-handed axes `(X, Y, Z)` with spin `omega = (0, +w, 0)`:
//!   `v_surface = omega × r = (0, w, 0) × (x, y, z) = (w*z, 0, -w*x)`.
//!   Therefore local East at any position `r` is `east = (omega_hat × up).normalize()`,
//!   local North is `(east × up)`? Let's verify: `up = +X`, `omega_hat = +Y` -> `omega_hat × up = (0,1,0)×(1,0,0) = (0,0,-1)` = East!
//!   Then `up × east = (1,0,0)×(0,0,-1) = (0,1,0)` = North!
//!   Every module in `sim_core` uses this exact right-handed `(up, north, east)` triad consistently.

pub mod action_groups;
pub mod aero;
pub mod atmosphere;
pub mod autopilot;
pub mod career;
pub mod craft;
pub mod electrical;
pub mod maneuver;
pub mod nbody;
pub mod orbit;
pub mod persistence;
pub mod staging;
pub mod terrain;
pub mod universe;
pub mod world;

pub const G0: f64 = 9.80665;
pub const R_UNIVERSAL: f64 = 8.314462618;
pub const STEFAN_BOLTZMANN: f64 = 5.670374419e-8;

pub use action_groups::{ActionGroupBank, ActionGroupBinding, ActionKind};
pub use aero::{AeroForces, AeroState};
pub use atmosphere::{sample_atmosphere, AtmoSample};
pub use autopilot::{AscentPhase, AutopilotMode, ControlCommand, GravityTurnAutopilot, SasMode, SasPid};
pub use career::{
    body_science_multiplier, classify_situation, situation_multiplier, CareerMode, CareerState,
    Contract, ScienceReport, ScienceSituation, SurfaceFlag, TechNode,
};
pub use craft::{DebrisBody, MassProperties, RuntimePart, Vessel};
pub use electrical::{
    is_in_planet_shadow, step_asparagus_crossfeed, step_electrical_system, transfer_propellant,
    PowerState,
};
pub use maneuver::{
    body_soi_radius_m, create_lunar_transfer_node, plan_interplanetary_transfer, predict_maneuver,
    predict_soi_encounter, InterplanetaryTransferPlan, ManeuverNode, ManeuverPrediction,
    SoiEncounter,
};
pub use nbody::{
    compute_lagrange_l1_l2_l4_l5, compute_suicide_burn, nbody_gravity_accel, step_yoshida4_nbody,
    LagrangePoints, SuicideBurnGuidance,
};
pub use orbit::{KeplerianElements, OrbitPoint};
pub use persistence::WorldSnapshot;
pub use staging::{analyze_staging, StageDeltaV, VesselDeltaVSummary};
pub use terrain::{terrain_sample_at, TerrainSample};
pub use universe::{compute_rendezvous_info, RendezvousInfo, TrackedVessel, UniverseState};
pub use world::{
    terrain_height_at, ExplosionRecord, FlightEvent, FlightEventKind, FlightTelemetry,
    MissionStats, SimWorld, WarpMode,
};
