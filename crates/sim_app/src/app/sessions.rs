use super::*;
use sim_core::{ActionKind::*, WorldSnapshot};

pub(crate) use sim_core::persistence::LaunchCheckpoint as Checkpoint;

impl OrbitalSimApp {
    // Preserve the combined V1 profile as a read-only migration source.
    pub(super) fn load_profile(
        root: &std::path::Path,
        requested: Option<CareerMode>,
    ) -> Result<CareerState, String> {
        let dir = root.join("saves");
        let read = |file: &str| -> Result<Option<CareerState>, String> {
            let path = dir.join(file);
            match std::fs::read_to_string(&path) {
                Ok(raw) => {
                    let _: CareerState =
                        toml::from_str(&raw).map_err(|e| format!("Cannot decode {file}: {e}"))?;
                    Ok(Some(CareerState::load_or_default(&path)))
                }
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
                Err(e) => Err(format!("Cannot open {file}: {e}")),
            }
        };
        let mode = requested.or_else(|| {
            std::fs::read_to_string(dir.join("active-profile"))
                .ok()
                .and_then(|s| match s.trim() {
                    "career" => Some(CareerMode::Career),
                    "sandbox" => Some(CareerMode::Sandbox),
                    _ => None,
                })
        });
        let Some(mode) = mode else {
            return Ok(read("career.toml")?.unwrap_or_default());
        };
        let primary = if mode == CareerMode::Career {
            "campaign.toml"
        } else {
            "sandbox.toml"
        };
        let mut state = match read(primary)? {
            Some(s) => s,
            None => read("career.toml")?
                .filter(|s| s.mode == mode)
                .unwrap_or_default(),
        };
        state.mode = mode;
        Ok(state)
    }
    pub(crate) fn set_mode(&mut self, mode: CareerMode) {
        if self.tour_return.is_some() || self.demo.is_some() {
            self.ui_settings.career_mode = false;
            return;
        }
        if self.career.mode != mode {
            self.save_career();
            let mut next = match Self::load_profile(&self.data_dir, Some(mode)) {
                Ok(profile) => profile,
                Err(e) => {
                    self.toast_message = e;
                    self.ui_settings.career_mode = self.career.mode == CareerMode::Career;
                    return;
                }
            };
            self.checkpoint = None;
            if let Err(e) = next.sync_catalog(&self.catalog) {
                self.toast_message = e;
                return;
            }
            self.career = next;
            self.career.mode = mode;
            self.ui_settings.career_mode = mode == CareerMode::Career;
            self.save_career();
        }
    }

    pub(crate) fn launch_checked(&mut self) -> Result<(), String> {
        let bp = &self.hangar.blueprint;
        self.catalog
            .validate_vessel(bp)
            .map_err(|e| e.to_string())?;
        let mut cost = 0.;
        if self.career.mode == CareerMode::Career {
            for p in &bp.parts {
                if !self.career.is_part_unlocked(&p.part_id) {
                    return Err(format!("Requires research: {}", p.part_id));
                }
                let def = self.catalog.part(&p.part_id).ok_or("Unknown part")?;
                cost += (100. + def.dry_mass_kg * p.scale_for(def).dry_mass() * 1.5)
                    * f64::from(p.symmetry_count.max(1));
            }
            if self.career.funds < cost {
                return Err(format!("Launch requires {cost:.0} credits"));
            }
        }
        let before = self.world.as_ref().map(SimWorld::to_snapshot);
        if let Some(w) = &mut self.world {
            w.launch_into(bp)?;
        } else {
            self.world = Some(SimWorld::new_on_launchpad(self.catalog.clone(), bp)?);
        }
        let w = self.world.as_mut().unwrap();
        w.autopilot.target_orbit_alt_m = self.target_orbit_alt_m;
        w.universe
            .active_vessel_mut()
            .unwrap()
            .runtime
            .paid_launch_cost = cost;
        self.checkpoint = Some(Checkpoint {
            before,
            after: w.to_snapshot(),
            career: self.career.clone(),
            design: bp.clone(),
        });
        self.career.funds -= cost;
        self.checkpoint.as_mut().unwrap().after.career = Some(self.career.clone());
        if cost > 0.0 {
            self.save_career();
        }
        Ok(())
    }

    pub(crate) fn recover_vehicle(&mut self) -> Result<String, String> {
        let w = self.world.as_mut().ok_or("No vehicle")?;
        let id = w.universe.active_vessel_id;
        if !(w.vessel.landed || w.vessel.splashed)
            || w.vessel.destroyed
            || w.catalog.home_body().is_none_or(|b| b.id != w.body_id)
        {
            return Err("Recover intact vehicles on the home world".into());
        }
        if w.universe
            .active_vessel()
            .unwrap()
            .runtime
            .eva_parent
            .is_some()
            || w.universe
                .vessels
                .iter()
                .any(|v| v.runtime.eva_parent == Some(id))
        {
            return Err("Board the crew before recovery".into());
        }
        let salvage = w
            .vessel
            .parts
            .iter()
            .filter_map(|p| {
                w.catalog.part(&p.part_id).map(|d| {
                    100. * f64::from(p.symmetry_count.max(1)) + 1.5 * p.group_dry_mass_kg(d)
                })
            })
            .sum::<f64>()
            * 0.65;
        let refund = if self.career.mode == CareerMode::Career {
            salvage.min(w.universe.active_vessel().unwrap().runtime.paid_launch_cost * 0.65)
        } else {
            0.
        };
        if let Some(next) = w.universe.vessels.iter().find(|v| v.id != id).map(|v| v.id) {
            w.switch_to_vessel(next)?;
            w.universe.vessels.retain(|v| v.id != id);
            if w.universe.target_vessel_id == Some(id) {
                w.universe.target_vessel_id = None;
                w.refresh_rendezvous();
            }
        } else {
            self.world = None;
        }
        self.career.funds += refund;
        self.checkpoint = None;
        self.scene = AppScene::Hangar;
        self.reset_flight_view();
        self.save_career();
        Ok(format!("Recovered #{id}   +{refund:.0} credits"))
    }

    pub(crate) fn revert(&mut self, pad: bool) {
        let Some(cp) = &self.checkpoint else {
            self.toast_message = "No launch checkpoint in this session".into();
            return;
        };
        let state = if pad {
            Some(&cp.after)
        } else {
            cp.before.as_ref()
        };
        let result = state
            .map(|s| SimWorld::from_snapshot(self.catalog.clone(), s.clone()))
            .transpose();
        match result {
            Err(e) => self.toast_message = e,
            Ok(world) => {
                self.world = world;
                self.hangar.blueprint = cp.design.clone();
                self.hangar.revision = self.hangar.revision.wrapping_add(1);
                self.career = cp.career.clone();
                if pad {
                    self.career.funds = cp
                        .after
                        .career
                        .as_ref()
                        .map_or(self.career.funds, |c| c.funds);
                }
                self.ui_settings.career_mode = self.career.mode == CareerMode::Career;
                self.save_career();
                self.scene = if pad {
                    AppScene::Flight
                } else {
                    AppScene::Hangar
                };
                self.reset_flight_view();
                if !pad {
                    self.checkpoint = None;
                }
            }
        }
    }

    pub(super) fn reset_flight_view(&mut self) {
        self.clock = Default::default();
        self.flight_paused = false;
        self.map_focus_body_id = None;
        self.map_bg_orbit_cache = MapBgOrbitCache::default();
        self.interplanetary_plan = None;
        self.mission_summary_open = false;
        self.mission_summary_dismissed = false;
        self.last_event_seq = self.world.as_ref().map_or(0, |w| w.event_seq);
        self.was_airborne = false;
        self.fx_solver.reset();
        self.refresh_flight_dv_cache();
    }

    pub(crate) fn save_slot(&self, path: &std::path::Path) -> Result<(), String> {
        if self.demo.is_some() || self.tour_return.is_some() {
            return Err("Return from the tour (F6) to save your mission".into());
        }
        let mut s = self
            .world
            .as_ref()
            .ok_or("No flight to save")?
            .campaign_snapshot(&self.career);
        s.checkpoint = self.checkpoint.clone().map(Box::new);
        s.save_to_path(path)
    }

    pub(crate) fn load_slot(&mut self, path: &std::path::Path) -> Result<(), String> {
        if self.demo.is_some() || self.tour_return.is_some() {
            return Err("Exit demo before loading".into());
        }
        let mut snap = WorldSnapshot::load_from_path(path)?;
        let career = snap.career.take();
        let mut checkpoint = snap.checkpoint.take().map(|cp| *cp);
        if let Some(cp) = &mut checkpoint {
            cp.career.sync_catalog(&self.catalog)?;
            self.catalog
                .validate_vessel(&cp.design)
                .map_err(|e| e.to_string())?;
        }
        let world = SimWorld::from_snapshot(self.catalog.clone(), snap)?;
        if let Some(mut c) = career {
            c.sync_catalog(&self.catalog)?;
            self.ui_settings.career_mode = c.mode == CareerMode::Career;
            self.career = c;
        }
        self.map_cam = OrbitCamera::map_default(world.body().radius_m);
        self.world = Some(world);
        self.checkpoint = checkpoint;
        let paused = self.flight_paused;
        self.scene = AppScene::Flight;
        self.reset_flight_view();
        self.flight_paused = paused;
        Ok(())
    }

    pub(super) fn flight_options(&mut self, ctx: &egui::Context) {
        if !self.show_controls {
            return;
        }
        let Some(w) = self.world.as_mut() else { return };
        egui::Window::new("Systems  /  Flight controls")
            .open(&mut self.show_controls)
            .default_width(345.)
            .resizable(false)
            .show(ctx, |ui| {
                ui.label("SIMULATION");
                ui.checkbox(&mut w.use_nbody_integrator, "N-body gravity");
                ui.checkbox(
                    &mut w.physics.strict_docking,
                    "Require aligned docking ports",
                );
                ui.checkbox(&mut w.physics.burn_warp, "10× time under thrust");
                ui.checkbox(&mut w.physics.wind, "Atmospheric wind");
                ui.checkbox(&mut w.physics.advanced_aero, "Individual wing forces");
                ui.checkbox(&mut w.physics.thermal, "Heat exchange and cryogenic losses");
                ui.separator();
                ui.collapsing("Transfer resources", |ui| {
                    let mut transfer = None;
                    for p in &w.vessel.parts {
                        for (resource, &cur) in &p.resources_m3 {
                            if cur <= 1e-8 {
                                continue;
                            }
                            for other in &w.vessel.parts {
                                if other.uid == p.uid {
                                    continue;
                                }
                                let Some(&cap) = other.capacities_m3.get(resource) else {
                                    continue;
                                };
                                let space = cap
                                    - other
                                        .resources_m3
                                        .get(resource)
                                        .copied()
                                        .unwrap_or_default();
                                if space <= 1e-8 {
                                    continue;
                                }
                                let available = space.min(cur);
                                ui.horizontal(|ui| {
                                    ui.small(format!(
                                        "{}    #{} → #{}    {:.3}",
                                        resource, p.uid, other.uid, available
                                    ));
                                    for (title, ratio) in [("Half", 0.5), ("Fill", 1.0)] {
                                        if ui.small_button(title).clicked() {
                                            transfer = Some((
                                                p.uid,
                                                other.uid,
                                                resource.clone(),
                                                available * ratio,
                                            ));
                                        }
                                    }
                                });
                            }
                        }
                    }
                    if let Some((from, to, resource, amount)) = transfer {
                        let moved = sim_core::electrical::transfer_propellant(
                            &mut w.vessel,
                            from,
                            to,
                            &resource,
                            amount,
                        );
                        w.vessel.recompute_mass_properties(&w.catalog);
                        self.toast_message = format!("Transferred {moved:.3} {resource}");
                    }
                });
                ui.label("ACTION GROUPS   /   ALT + NUMBER");
                egui::Grid::new("bank_editor").show(ui, |ui| {
                    for (i, g) in w.action_groups.groups.iter_mut().enumerate() {
                        ui.monospace(format!("{}", (i + 1) % 10));
                        ui.menu_button("Assign", |ui| {
                            for a in [
                                ToggleEngines,
                                ToggleLandingLegs,
                                ToggleSolarPanels,
                                ToggleRcs,
                                DeployParachutes,
                                FireDecouplers,
                                ToggleCrossfeed,
                            ] {
                                let mut on = g.contains(&a);
                                if ui.checkbox(&mut on, a.label()).changed() {
                                    if on {
                                        g.push(a)
                                    } else {
                                        g.retain(|v| *v != a)
                                    }
                                }
                            }
                        });
                        ui.small(g.iter().map(|a| a.label()).collect::<Vec<_>>().join(", "));
                        ui.end_row();
                    }
                });
            });
    }
}
