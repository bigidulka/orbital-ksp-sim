//! The application supplies wall time or an explicit MET deadline. Neither path
//! dispatches flight events. Both use the same simulation quantum in sim_core.
use super::*;

#[derive(Default)]
pub(crate) struct FlightClock {
    credit: f64,
    pub(crate) stop_at: Option<f64>,
}

impl OrbitalSimApp {
    pub(crate) fn advance_flight(
        &mut self,
        wall: Option<f64>,
        until: Option<f64>,
    ) -> Result<usize, String> {
        let w = self.world.as_mut().ok_or("No active flight")?;
        let quantum = w.fixed_dt;
        let mut count = 0;
        let mut completed = Vec::new();
        let armed_target = w.warp_target_met_s.is_some();
        let campaign = self.career.mode == CareerMode::Career
            && self.demo.is_none()
            && self.tour_return.is_none();
        if let Some(dt) = wall {
            self.clock.credit += dt.clamp(0., 0.05);
        }
        let limit = until.or(self.clock.stop_at).unwrap_or(f64::INFINITY);
        while w.mission_time_s < limit - 1e-8 {
            if wall.is_some() {
                if self.clock.credit + 1e-12 < quantum {
                    break;
                }
                self.clock.credit = (self.clock.credit - quantum).max(0.);
            }
            if count == 1_000_000 {
                return Err("Step budget exceeded before requested time".into());
            }
            let met = w.mission_time_s;
            w.advance_quantum(quantum, limit - met, |w| {
                if campaign {
                    completed.extend(self.career.evaluate_flight(w));
                }
            });
            count += 1;
            if w.mission_time_s <= met {
                return Err("Simulation did not advance".into());
            }
            // The CLI's warp-to operation stops when the target is disarmed.
            if wall.is_none() && armed_target && w.warp_target_met_s.is_none() {
                break;
            }
        }
        if self
            .clock
            .stop_at
            .is_some_and(|t| w.mission_time_s >= t - 1e-8)
        {
            self.flight_paused = true;
            self.clock = FlightClock::default();
        }
        if !completed.is_empty() {
            self.toast_message = format!("Contract Completed: {}", completed.join(", "));
            self.audio.trigger(SoundEvent::OrbitAchieved);
            self.save_career();
        }
        Ok(count)
    }
}
