//! Telemetry-based contract evaluation. Both interactive and headless flights
//! feed the same predicates. No mutable game state is stored in the predicates.
use super::{CareerState, Contract, Goal, ScienceReport, SurfaceFlag};
use crate::SimWorld;

struct Observation<'a> {
    body: &'a str,
    altitude: f64,
    periapsis: f64,
    bound: bool,
    landed: bool,
    world: Option<&'a SimWorld>,
}

impl Observation<'_> {
    fn satisfies(&self, c: &Contract, reports: &[ScienceReport], flags: &[SurfaceFlag]) -> bool {
        if !c.bodies.iter().any(|b| b == self.body) {
            return false;
        }
        let closed_above =
            |pe| self.bound && !self.landed && self.periapsis.is_finite() && self.periapsis > pe;
        match c.kind {
            Goal::Altitude => return !self.landed && self.altitude > c.threshold,
            Goal::Visit => return true,
            Goal::Orbit => return closed_above(c.threshold),
            Goal::Land => return self.landed,
            Goal::Report => {
                return reports.iter().any(|r| {
                    r.body_id == self.body
                        && r.experiment_id == c.experiment
                        && Some(r.situation) == c.situation
                })
            }
            Goal::Flag => return flags.iter().any(|f| f.body_id == self.body),
            _ => {}
        }
        let Some(w) = self.world else {
            return false;
        };
        let space = w
            .body()
            .atmosphere
            .as_ref()
            .map_or(0.0, |a| a.max_altitude_m);
        let orbit = closed_above(space);
        let runtime = w.universe.active_vessel().map(|v| &v.runtime);
        let eva = runtime.is_some_and(|r| r.eva_parent.is_some());
        match c.kind {
            Goal::Mach => !self.landed && self.altitude < space && w.aero_state.mach >= c.threshold,
            Goal::Parachute => !self.landed && w.max_parachute_deploy_frac() >= c.threshold,
            Goal::StageClimb => {
                !self.landed && self.altitude >= c.threshold && w.mission_stats.stages_fired >= 2
            }
            Goal::ReturnSpace => self.landed && !eva && w.mission_stats.reached_space,
            Goal::SplashSpace => {
                self.landed && !eva && w.vessel.splashed && w.mission_stats.reached_space
            }
            Goal::Circular => orbit && w.orbit.eccentricity < c.threshold,
            Goal::Solar => {
                orbit
                    && w.solar_deployed
                    && w.power_state.ec_net_w > 0.0
                    && w.vessel
                        .parts
                        .iter()
                        .any(|p| p.part_id.starts_with("solar_"))
            }
            Goal::Eclipse => {
                orbit
                    && w.power_state.in_eclipse
                    && w.power_state.ec_capacity > 0.0
                    && w.power_state.ec_stored >= c.threshold * w.power_state.ec_capacity
            }
            Goal::Probe => {
                orbit
                    && !eva
                    && runtime.is_some_and(|r| r.crew.is_empty())
                    && w.vessel
                        .parts
                        .iter()
                        .any(|p| p.part_id.starts_with("probe_"))
            }
            Goal::PartOrbit => orbit && w.vessel.parts.iter().any(|p| p.part_id == c.part),
            Goal::Rendezvous => {
                orbit
                    && !eva
                    && w.universe.target_vessel().is_some_and(|t| {
                        t.id != w.universe.active_vessel_id
                            && !t.runtime.service && t.runtime.eva_parent.is_none()
                            && t.body_id == self.body
                            && !t.vessel.destroyed
                            && t.vessel.pos.distance(w.vessel.pos) < c.threshold
                            && t.vessel.vel.distance(w.vessel.vel) < 2.0
                    })
            }
            Goal::Docked => orbit && runtime.is_some_and(|r| !r.docked.is_empty()),
            Goal::EvaOrbit => eva && orbit,
            Goal::EvaLand => eva && self.landed,
            _ => false,
        }
    }
}

impl CareerState {
    fn award(&mut self, observation: Observation<'_>) -> Vec<String> {
        let mut newly_completed = Vec::new();
        if !observation.altitude.is_finite() {
            return newly_completed;
        }
        for c in &mut self.contracts {
            if !c.completed && observation.satisfies(c, &self.completed_reports, &self.flags) {
                c.completed = true;
                self.funds += c.reward_funds;
                self.science_points += c.reward_science;
                newly_completed.push(c.title.clone());
            }
        }
        newly_completed
    }

    /// Check milestones against the currently piloted craft, once per frame.
    pub fn evaluate_flight(&mut self, world: &SimWorld) -> Vec<String> {
        if world.vessel.destroyed || !world.can_credit() {
            return Vec::new();
        }
        self.award(Observation {
            body: &world.body_id,
            altitude: world.vessel.pos.length() - world.body().radius_m,
            periapsis: world.orbit.periapsis_alt_m,
            bound: world.orbit.valid && !world.orbit.is_hyperbolic,
            landed: world.vessel.landed,
            world: Some(world),
        })
    }

    /// Compatibility path for callers without a live world. Advanced conditions
    /// are never inferred from incomplete telemetry.
    #[allow(clippy::too_many_arguments)]
    pub fn evaluate_contracts(
        &mut self,
        body_id: &str,
        alt_m: f64,
        periapsis_alt_m: f64,
        orbit_valid: bool,
        is_hyperbolic: bool,
        landed: bool,
        destroyed: bool,
    ) -> Vec<String> {
        if destroyed {
            return Vec::new();
        }
        self.award(Observation {
            body: body_id,
            altitude: alt_m,
            periapsis: periapsis_alt_m,
            bound: orbit_valid && !is_hyperbolic,
            landed,
            world: None,
        })
    }
}
