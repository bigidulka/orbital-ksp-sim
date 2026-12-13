//! Surface exploration. A specimen belongs to the collecting astronaut, so the existing
//! crew transfer, boarding, docking and quicksave paths also transport the inventory.
use super::SimWorld;
use crate::{terrain_sample_at, CareerState, SurfaceFlag, TerrainSample};
use glam::DQuat;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Habitat {
    PolarIce,
    CraterRim,
    Canyon,
    Highlands,
    Plains,
}

impl Habitat {
    fn classify(t: TerrainSample) -> Self {
        if t.polar_ice > 0.30 {
            Self::PolarIce
        } else if t.crater_rim > 0.20 {
            Self::CraterRim
        } else if t.canyon_factor > 0.25 {
            Self::Canyon
        } else if t.mountain_factor > 0.35 {
            Self::Highlands
        } else {
            Self::Plains
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::PolarIce => "polar ice",
            Self::CraterRim => "crater rim",
            Self::Canyon => "canyon",
            Self::Highlands => "highlands",
            Self::Plains => "plains",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SurfaceSample {
    pub body_id: String,
    pub habitat: Habitat,
    pub body_fixed_dir: [f64; 3],
    pub altitude_m: f64,
    pub mission_time_s: f64,
}

impl SimWorld {
    /// Resolve the actual ground point, not the suit's centre of mass.
    pub fn can_plant_flag(&self) -> bool { self.expedition_site().is_ok() }

    fn expedition_site(&self) -> Result<SurfaceSample, String> {
        let v = self
            .universe
            .active_vessel()
            .ok_or("Missing active astronaut")?;
        if v.runtime.eva_parent.is_none() || v.runtime.crew.is_empty() {
            return Err("Leave an occupied cabin on EVA first".into());
        }
        if self.vessel.destroyed || !self.vessel.landed || self.vessel.splashed {
            return Err("Stand on dry ground in an intact EVA suit".into());
        }
        let dir = (DQuat::from_rotation_y(-self.planet_rotation_rad()) * self.vessel.pos)
            .try_normalize()
            .ok_or("Invalid astronaut position")?;
        let terrain = terrain_sample_at(self.body(), dir, self.launchpad_up_body_fixed);
        if terrain.ocean_depth_m > 0.0 || !terrain.height_m.is_finite() {
            return Err("Find a solid sampling site".into());
        }
        Ok(SurfaceSample {
            body_id: self.body_id.clone(),
            habitat: Habitat::classify(terrain),
            body_fixed_dir: dir.to_array(),
            altitude_m: terrain.height_m,
            mission_time_s: self.mission_time_s,
        })
    }

    /// The active suit or cabin only. Specimens transferred to a docked module
    /// move with its occupant and reappear when that module becomes active.
    pub fn surface_sample_count(&self) -> usize {
        self.universe
            .active_vessel()
            .map_or(0, |v| v.runtime.crew.iter().map(|p| p.samples.len()).sum())
    }

    pub fn collect_surface_sample(&mut self) -> Result<String, String> {
        let sample = self.expedition_site()?;
        let pilot = self
            .universe
            .active_vessel_mut()
            .and_then(|v| v.runtime.crew.first_mut())
            .ok_or("Missing astronaut")?;
        if pilot
            .samples
            .iter()
            .any(|s| s.body_id == sample.body_id && s.habitat == sample.habitat)
        {
            return Err("Already carrying a specimen from this terrain".into());
        }
        let text = format!(
            "{} collected {} on {}",
            pilot.name,
            sample.habitat.label(),
            sample.body_id
        );
        pilot.samples.push(sample);
        Ok(text)
    }

    pub fn plant_eva_flag(
        &self,
        career: &mut CareerState,
        title: &str,
    ) -> Result<SurfaceFlag, String> {
        let site = self.expedition_site()?;
        let label = if title.trim().is_empty() {
            format!("{} Site #{}", self.body().name, career.next_flag_id)
        } else {
            title.trim().to_owned()
        };
        Ok(career.plant_flag(
            &site.body_id,
            site.body_fixed_dir,
            site.altitude_m,
            &label,
            site.mission_time_s,
        ))
    }

    /// Log field samples at their original collection body and situation. Analysis
    /// consumes the samples but repeated reports never produce duplicate science.
    pub fn analyze_surface_samples(&mut self, career: &mut CareerState) -> Result<String, String> {
        if career.mode == crate::CareerMode::Career && !self.can_credit() {return Err("Training cannot modify the campaign".into());}
        if self.vessel.destroyed {
            return Err("No intact cabin".into());
        }
        let active = self
            .universe
            .active_vessel_mut()
            .ok_or("Missing active cabin")?;
        if active.runtime.eva_parent.is_some() {
            return Err("Board a spacecraft before analyzing samples".into());
        }
        let crew = &mut active.runtime.crew;
        let mut count = 0usize;
        for sample in crew.iter().flat_map(|p| &p.samples) {
            if self.catalog.body(&sample.body_id).is_none() {
                return Err(format!("Unknown sample origin '{}'", sample.body_id));
            }
            count += 1;
        }
        if count == 0 {
            return Err("No samples aboard this cabin".into());
        }
        let mut science = 0.0;
        let mut fresh = 0usize;
        for pilot in crew {
            for s in pilot.samples.drain(..) {
                let origin = self
                    .catalog
                    .body(&s.body_id)
                    .expect("sample origins validated");
                let label = s.habitat.label();
                let id = format!("surface_sample_{}", label.replace(' ', "_"));
                if let Some(report) = career.run_experiment(
                    origin,
                    s.altitude_m,
                    true,
                    false,
                    &id,
                    &format!("Surface sample · {label}"),
                    12.0,
                ) {
                    science += report.science_earned;
                    fresh += 1;
                }
            }
        }
        Ok(format!(
            "Analyzed {count} samples · {fresh} new reports · +{science:.1} Sci"
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::universe::DockedModule;
    use crate::WorldSnapshot;
    use std::path::Path;
    fn on_pad() -> SimWorld {
        let catalog = sim_data::GameCatalog::load_from_dir(
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data"),
        )
        .unwrap();
        SimWorld::new_on_launchpad(catalog.clone(), &catalog.vessels["moon_lander_demo"]).unwrap()
    }

    #[test]
    fn sample_survives_eva_quicksave_board_and_transfer_and_grants_once() {
        let mut world = on_pad();
        let mut career = CareerState::default();
        assert!(world.collect_surface_sample().is_err());
        assert!(world.plant_eva_flag(&mut career, "Not on EVA").is_err());
        let ship = world.universe.active_vessel_id;
        world.spawn_eva_astronaut().unwrap();
        world.collect_surface_sample().unwrap();
        assert!(world.collect_surface_sample().is_err());
        assert!(world.analyze_surface_samples(&mut career).is_err());
        let flag = world.plant_eva_flag(&mut career, "Survey Point").unwrap();
        assert_eq!(flag.title, "Survey Point");
        let text = world.to_snapshot().to_toml_string().unwrap();
        let mut loaded = SimWorld::from_snapshot(
            world.catalog.clone(),
            WorldSnapshot::from_toml_str(&text).unwrap(),
        )
        .unwrap();
        assert_eq!(loaded.surface_sample_count(), 1);
        assert_eq!(loaded.board().unwrap(), ship);
        assert_eq!(loaded.surface_sample_count(), 1);
        let sample = &loaded.universe.active_vessel().unwrap().runtime.crew[0].samples[0];
        assert_eq!(sample.body_fixed_dir, flag.body_fixed_dir);
        loaded
            .universe
            .active_vessel_mut()
            .unwrap()
            .runtime
            .docked
            .push(DockedModule {
                id: 9,
                root: 1,
                capacity: 1,
                name: "Field lab".into(),
                runtime: Default::default(),
            });
        loaded.transfer_crew(true).unwrap();
        assert_eq!(loaded.surface_sample_count(), 0);
        loaded.transfer_crew(false).unwrap();
        assert_eq!(loaded.surface_sample_count(), 1);
        loaded.analyze_surface_samples(&mut career).unwrap();
        assert_eq!(career.science_points, 18.);
        assert_eq!(loaded.surface_sample_count(), 0);
        loaded.spawn_eva_astronaut().unwrap();
        loaded.collect_surface_sample().unwrap();
        loaded.board().unwrap();
        loaded.analyze_surface_samples(&mut career).unwrap();
        assert_eq!(career.completed_reports.len(), 1);
        assert_eq!(career.science_points, 18.);
    }

    #[test]
    fn samples_require_a_safe_eva_site() {
        let mut world = on_pad();
        world.spawn_eva_astronaut().unwrap();
        world.vessel.landed = false;
        assert!(world.collect_surface_sample().is_err());
        world.vessel.landed = true;
        world.vessel.splashed = true;
        assert!(world.collect_surface_sample().is_err());
        world.vessel.splashed = false;
        world.vessel.destroyed = true;
        assert!(world.collect_surface_sample().is_err());
        assert_eq!(world.surface_sample_count(), 0);
    }
}
