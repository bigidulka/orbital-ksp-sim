//! KSP 1 Career Progression & VAB Subassemblies Panels.
//!
//! Science Experiments, Contracts, 6-Tier Tech Tree, Surface Flags & Mode toggle,
//! and VAB Subassemblies floating card.

use super::{
    OrbitalSimApp, BEZEL_DARK, BEZEL_LIGHT, KSP_AMBER, KSP_CYAN, KSP_GREEN, KSP_ORANGE,
    KSP_ORANGE_BRIGHT, PANEL_BG, TEXT_BRIGHT, TEXT_MUTED, TILE_BG,
};
use crate::hangar::HangarState;
use eframe::egui;
use egui::{Align2, Color32, CornerRadius, Id, Order, Stroke, Vec2};
use sim_audio::SoundEvent;
use sim_core::{classify_situation, CareerMode, FlightEventKind, SimWorld};
use sim_data::PartModule;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(super) enum CareerTab {
    #[default]
    Science,
    Contracts,
    TechTree,
    FlagsMode,
}

fn collect_onboard_experiments(world: &SimWorld) -> Vec<(String, String, f64)> {
    let mut exps: Vec<(String, String, f64)> = Vec::new();
    let mut has_cmd = false;
    for part in &world.vessel.parts {
        if let Some(def) = world.catalog.part(&part.part_id) {
            has_cmd |= def.has_command() && world.universe.active_vessel().is_some_and(|v|!v.runtime.crew.is_empty() && v.runtime.eva_parent.is_none());
            for m in &def.modules {
                if let PartModule::Science { experiment_id, base_value } = m {
                    if !world.power_state.powered {continue;}
                    if !exps.iter().any(|(id, _, _)| id == experiment_id) {
                        exps.push((experiment_id.clone(), def.name.clone(), *base_value));
                    }
                }
            }
        }
    }
    if has_cmd && !exps.iter().any(|(id, _, _)| id == "crew_report") {
        exps.push(("crew_report".into(), "Crew Report".into(), 8.0));
    }
    exps
}

impl OrbitalSimApp {
    /// Save to the active campaign or sandbox profile.
    pub(super) fn save_career(&mut self) {
        if self.tour_return.is_some() || self.demo.is_some(){ return; }
        let dir=self.data_dir.join("saves");
        let (file,name)=if self.career.mode==CareerMode::Career {("campaign.toml","career")}else{("sandbox.toml","sandbox")};
        let result=self.career.save_atomic(&dir.join(file)).and_then(|()|{
            let temp=dir.join(format!(".active-profile.{}",std::process::id()));
            std::fs::write(&temp,name).and_then(|_|std::fs::rename(temp,dir.join("active-profile"))).map_err(|e|e.to_string())
        });
        if let Err(e)=result {self.toast_message=format!("Save error: {e}");}
    }

    /// Run all onboard science experiments + Crew Report at the active vessel's location.
    pub(super) fn run_all_onboard_science(&mut self) -> (usize, f64) {
        let Some(world) = &self.world else { return (0, 0.0); };
        let body = world.body().clone();
        let alt_m = world.telemetry().altitude_m;
        let (landed, splashed) = (world.vessel.landed, world.vessel.splashed);
        let experiments = collect_onboard_experiments(world);

        let (mut count, mut earned) = (0usize, 0.0_f64);
        for (eid, ename, base_val) in experiments {
            if let Some(rep) = self.career.run_experiment(
                &body, alt_m, landed, splashed, &eid, &ename, base_val,
            ) {
                count += 1;
                earned += rep.science_earned;
            }
        }
        if count > 0 {
            self.save_career();
            self.audio.trigger(SoundEvent::OrbitAchieved);
            self.toast_message = format!("Science: +{earned:.1} Sci ({count} new report(s))!");
        } else {
            self.toast_message = "No new science available in this situation.".into();
            self.audio.trigger(SoundEvent::UiClick);
        }
        (count, earned)
    }

    /// Plant a surface flag at the vessel's current landed position on `world.body_id`.
    pub(super) fn plant_surface_flag_now(&mut self) -> bool {
        let Some(world) = &mut self.world else { return false; };
        if !world.vessel.landed || world.vessel.destroyed {
            self.toast_message = "Must be landed intact to plant a surface flag!".into();
            self.audio.trigger(SoundEvent::WarningBeep);
            return false;
        }
        let body = world.body().clone();
        let inv_rot = glam::DQuat::from_rotation_y(-world.planet_rotation_rad());
        let dir_bf = (inv_rot * world.vessel.pos.normalize_or(glam::DVec3::X))
            .normalize_or(glam::DVec3::X);
        let alt_m = (world.vessel.pos.length() - body.radius_m).max(0.0);
        let title = format!("{} Site #{}", body.name, self.career.next_flag_id);
        let flag = self.career.plant_flag(
            &body.id, dir_bf.to_array(), alt_m, &title, world.mission_time_s,
        );
        world.record_event(
            FlightEventKind::Touchdown,
            format!("Flag planted on {}: '{}'", body.name, flag.title),
        );
        self.save_career();
        self.audio.trigger(SoundEvent::OrbitAchieved);
        self.toast_message = format!("Planted flag '{}' on {}!", flag.title, body.name);
        true
    }

    /// Draw the KSP 1 Career / Science / Contracts / Tech Tree / Flags floating window.
    pub(super) fn draw_career_window(&mut self, ctx: &egui::Context) {
        let (mut open, mut tab) = (self.show_career_drawer, self.career_tab);
        let (mut run_all, mut plant_flag_req) = (false, false);
        let mut run_single: Option<(String, String, f64)> = None;
        let mut unlock_id: Option<String> = None;
        let mut mode_change: Option<CareerMode> = None;

        egui::Window::new("CAREER · SCIENCE · TECH TREE")
            .id(Id::new("ksp_career_window"))
            .open(&mut open)
            .resizable(true)
            .default_width(420.0)
            .default_height(430.0)
            .anchor(Align2::CENTER_CENTER, Vec2::ZERO)
            .frame(egui::Frame::window(&ctx.style()).fill(PANEL_BG).stroke(Stroke::new(1.3_f32, KSP_CYAN)).corner_radius(CornerRadius::same(7)))
            .show(ctx, |ui| {
                ui.horizontal(|ui| {
                    let (mlbl, mcol) = match self.career.mode {
                        CareerMode::Sandbox => ("SANDBOX", KSP_GREEN),
                        CareerMode::Career => ("CAREER", KSP_AMBER),
                    };
                    ui.label(egui::RichText::new(mlbl).monospace().strong().size(11.0).color(mcol));
                    ui.separator();
                    ui.label(egui::RichText::new(format!("Sci: {:.1}", self.career.science_points)).monospace().strong().size(11.5).color(KSP_CYAN));
                    ui.separator();
                    ui.label(egui::RichText::new(format!("Funds: ${:.0}", self.career.funds)).monospace().strong().size(11.5).color(KSP_GREEN));
                });
                ui.add_space(4.0);
                ui.horizontal(|ui| {
                    ui.selectable_value(&mut tab, CareerTab::Science, "Science");
                    ui.selectable_value(&mut tab, CareerTab::Contracts, "Contracts");
                    ui.selectable_value(&mut tab, CareerTab::TechTree, "Tech Tree");
                    ui.selectable_value(&mut tab, CareerTab::FlagsMode, "Flags & Mode");
                });
                ui.separator();
                egui::ScrollArea::vertical().id_salt(("ksp_career_tab_scroll", tab as u8)).auto_shrink([false, false]).show(ui, |ui| match tab {
                    CareerTab::Science => self.draw_science_tab(ui, &mut run_all, &mut run_single),
                    CareerTab::Contracts => self.draw_contracts_tab(ui),
                    CareerTab::TechTree => self.draw_tech_tree_tab(ui, &mut unlock_id),
                    CareerTab::FlagsMode => self.draw_flags_mode_tab(ui, &mut mode_change, &mut plant_flag_req),
                });
            });

        self.show_career_drawer = open;
        self.career_tab = tab;
        if run_all { self.run_all_onboard_science(); }
        if let Some((eid, ename, base_val)) = run_single {
            if let Some(world) = &self.world {
                let body = world.body().clone();
                let alt_m = world.telemetry().altitude_m;
                if let Some(rep) = self.career.run_experiment(&body, alt_m, world.vessel.landed, world.vessel.splashed, &eid, &ename, base_val) {
                    self.save_career();
                    self.audio.trigger(SoundEvent::OrbitAchieved);
                    self.toast_message = format!("{} (+{:.1} Sci)", rep.title, rep.science_earned);
                } else {
                    self.toast_message = "Experiment already collected here.".into();
                    self.audio.trigger(SoundEvent::UiClick);
                }
            }
        }
        if let Some(node_id) = unlock_id {
            match self.career.unlock_tech(&node_id) {
                Ok(title) => {
                    self.save_career();
                    self.audio.trigger(SoundEvent::OrbitAchieved);
                    self.toast_message = format!("Unlocked tech: {title}!");
                }
                Err(msg) => {
                    self.toast_message = msg;
                    self.audio.trigger(SoundEvent::WarningBeep);
                }
            }
        }
        if let Some(new_mode) = mode_change {
            self.set_mode(new_mode);
            self.ui_settings.career_mode = new_mode == CareerMode::Career;
            self.save_career();
            self.audio.trigger(SoundEvent::UiClick);
            self.toast_message = format!("Mode set to {:?}", new_mode);
        }
        if plant_flag_req { self.plant_surface_flag_now(); }
    }

    fn draw_science_tab(
        &self,
        ui: &mut egui::Ui,
        run_all: &mut bool,
        run_single: &mut Option<(String, String, f64)>,
    ) {
        if let Some(world) = &self.world {
            let body = world.body();
            let sit = classify_situation(
                body, world.telemetry().altitude_m, world.vessel.landed, world.vessel.splashed,
            );
            ui.horizontal(|ui| {
                ui.label(
                    egui::RichText::new(format!("{} · {}", body.name, sit.label()))
                        .monospace().strong().color(KSP_ORANGE_BRIGHT),
                );
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    let btn = egui::Button::new(
                        egui::RichText::new("Run All Experiments")
                            .strong().size(11.0).color(Color32::from_rgb(12, 20, 16)),
                    )
                    .fill(KSP_GREEN);
                    if ui.add(btn).clicked() { *run_all = true; }
                });
            });
            ui.add_space(4.0);
            for (eid, ename, base_val) in collect_onboard_experiments(world) {
                let key = format!("{eid}@{}:{}", body.id, sit.key_str());
                let done = self.career.completed_reports.iter().any(|r| r.key == key);
                ui.horizontal(|ui| {
                    ui.label(egui::RichText::new(&ename).color(if done { TEXT_MUTED } else { TEXT_BRIGHT }));
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if done {
                            ui.label(egui::RichText::new("DONE").monospace().size(9.5).color(KSP_GREEN));
                        } else if ui.small_button("Run").clicked() {
                            *run_single = Some((eid, ename, base_val));
                        }
                    });
                });
            }
        } else {
            ui.label(egui::RichText::new("Launch a vessel to collect live science.").color(TEXT_MUTED));
        }
        ui.add_space(6.0);
        ui.separator();
        ui.label(
            egui::RichText::new(format!("Collected Reports ({})", self.career.completed_reports.len()))
                .strong().color(KSP_CYAN),
        );
        if self.career.completed_reports.is_empty() {
            ui.label(egui::RichText::new("No reports recorded yet.").small().color(TEXT_MUTED));
        } else {
            for rep in self.career.completed_reports.iter().rev() {
                ui.horizontal(|ui| {
                    ui.label(egui::RichText::new(&rep.title).small().color(TEXT_BRIGHT));
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        ui.label(
                            egui::RichText::new(format!("+{:.1} Sci", rep.science_earned))
                                .monospace().size(9.5).color(KSP_CYAN),
                        );
                    });
                });
            }
        }
    }

    fn draw_contracts_tab(&self, ui: &mut egui::Ui) {
        let jobs = &self.career.contracts;
        let done_n = jobs.iter().filter(|c| c.completed).count();
        let sandbox = self.career.mode == CareerMode::Sandbox;
        let key = ui.id().with("contract_filters");
        let (mut program, mut open_only) = ui
            .ctx()
            .data(|d| d.get_temp::<(String, bool)>(key))
            .unwrap_or_default();
        let programs: std::collections::BTreeSet<_> =
            jobs.iter().map(|c| c.program.as_str()).collect();
        if !programs.contains(program.as_str()) {
            program.clear();
        }
        ui.horizontal_wrapped(|ui| {
            egui::ComboBox::from_id_salt("contract_program")
                .selected_text(if program.is_empty() {
                    "All programs"
                } else {
                    program.as_str()
                })
                .width(154.0)
                .show_ui(ui, |ui| {
                    ui.selectable_value(&mut program, String::new(), "All programs");
                    for name in programs {
                        ui.selectable_value(&mut program, name.to_owned(), name);
                    }
                });
            ui.checkbox(&mut open_only, "Open only");
            ui.label(
                egui::RichText::new(format!("{done_n} / {} done", jobs.len()))
                    .small()
                    .color(KSP_GREEN),
            );
        });
        ui.ctx()
            .data_mut(|d| d.insert_temp(key, (program.clone(), open_only)));
        if sandbox {
            ui.label(
                egui::RichText::new("Preview only. Switch to Career to earn rewards.")
                    .small()
                    .color(KSP_AMBER),
            );
        }
        let mut count = 0;
        for c in jobs.iter().filter(|c| {
            (!open_only || !c.completed) && (program.is_empty() || program == c.program)
        }) {
            count += 1;
            let locations = c
                .bodies
                .iter()
                .map(|id| {
                    self.catalog
                        .body(id)
                        .map_or(id.as_str(), |b| b.name.as_str())
                })
                .collect::<Vec<_>>()
                .join(" / ");
            let here = self
                .world
                .as_ref()
                .is_some_and(|w| c.bodies.contains(&w.body_id));
            let (badge, color) = if c.completed {
                ("DONE", KSP_GREEN)
            } else if sandbox {
                ("PREVIEW", TEXT_MUTED)
            } else if here {
                ("LOCAL", KSP_CYAN)
            } else {
                ("OPEN", KSP_AMBER)
            };
            egui::Frame::new()
                .fill(TILE_BG)
                .stroke(Stroke::new(
                    1.0_f32,
                    if c.completed { KSP_GREEN } else { BEZEL_DARK },
                ))
                .corner_radius(CornerRadius::same(5))
                .inner_margin(egui::Margin::same(7))
                .show(ui, |ui| {
                    ui.set_width(ui.available_width());
                    ui.horizontal_wrapped(|ui| {
                        ui.label(
                            egui::RichText::new(badge)
                                .monospace()
                                .strong()
                                .size(9.5)
                                .color(color),
                        );
                        ui.label(egui::RichText::new(&c.title).strong().color(TEXT_BRIGHT));
                    });
                    ui.label(
                        egui::RichText::new(&c.description)
                            .small()
                            .color(TEXT_BRIGHT),
                    );
                    ui.horizontal_wrapped(|ui| {
                        ui.label(egui::RichText::new(locations).small().color(TEXT_MUTED));
                        ui.separator();
                        ui.label(
                            egui::RichText::new(format!(
                                "{:.0} Sci   ${:.0}k",
                                c.reward_science,
                                c.reward_funds / 1000.0
                            ))
                            .monospace()
                            .size(10.)
                            .color(KSP_CYAN),
                        );
                    });
                });
            ui.add_space(3.0);
        }
        if count == 0 {
            ui.label("No contracts match the selected filters.");
        }
    }

    fn draw_tech_tree_tab(&self, ui: &mut egui::Ui, unlock_id: &mut Option<String>) {
        let sandbox = self.career.mode == CareerMode::Sandbox;
        let tree = &self.career.tech_tree;
        let key = ui.id().with("research_filters");
        let (mut query, mut researchable) = ui
            .ctx()
            .data(|d| d.get_temp::<(String, bool)>(key))
            .unwrap_or_default();
        if sandbox {
            ui.label(
                egui::RichText::new(
                    "All parts are available in Sandbox. Research is recorded in Career.",
                )
                .small()
                .color(KSP_AMBER),
            );
        }
        ui.horizontal_wrapped(|ui| {
            ui.add(
                egui::TextEdit::singleline(&mut query)
                    .desired_width(146.)
                    .hint_text("Find part or technology"),
            );
            ui.checkbox(&mut researchable, "Next steps");
            ui.label(
                egui::RichText::new(format!(
                    "{} / {}",
                    tree.iter().filter(|n| n.unlocked).count(),
                    tree.len()
                ))
                .small()
                .color(KSP_GREEN),
            );
        });
        ui.ctx()
            .data_mut(|d| d.insert_temp(key, (query.clone(), researchable)));
        let query = query.trim().to_ascii_lowercase();
        let mut count = 0;
        for node in tree {
            let prev_ok = self.career.prerequisites_met(node);
            if researchable && (node.unlocked || !prev_ok) {
                continue;
            }
            let parts = node
                .part_ids
                .iter()
                .map(|id| {
                    self.catalog
                        .part(id)
                        .map_or(id.as_str(), |p| p.name.as_str())
                })
                .collect::<Vec<_>>()
                .join(" · ");
            if !query.is_empty()
                && !parts.to_ascii_lowercase().contains(&query)
                && !node.title.to_ascii_lowercase().contains(&query)
                && !node.part_ids.iter().any(|id| id.contains(&query))
            {
                continue;
            }
            count += 1;
            let can_buy = !sandbox
                && !node.unlocked
                && prev_ok
                && self.career.science_points + 1e-6 >= node.cost_science;
            let border = if node.unlocked {
                KSP_GREEN
            } else if can_buy {
                KSP_CYAN
            } else {
                BEZEL_DARK
            };
            egui::Frame::new()
                .fill(TILE_BG)
                .stroke(Stroke::new(1.0_f32, border))
                .corner_radius(CornerRadius::same(5))
                .inner_margin(egui::Margin::same(7))
                .show(ui, |ui| {
                    ui.set_width(ui.available_width());
                    ui.horizontal_wrapped(|ui| {
                        ui.label(
                            egui::RichText::new(format!("T{}", node.tier))
                                .monospace()
                                .strong()
                                .color(KSP_ORANGE_BRIGHT),
                        );
                        ui.label(egui::RichText::new(&node.title).strong().color(TEXT_BRIGHT));
                        if node.unlocked {
                            ui.label(
                                egui::RichText::new("UNLOCKED")
                                    .monospace()
                                    .strong()
                                    .size(9.5)
                                    .color(KSP_GREEN),
                            );
                        } else {
                            let btn = egui::Button::new(
                                egui::RichText::new(format!(
                                    "Unlock · {:.0} Sci",
                                    node.cost_science
                                ))
                                .monospace()
                                .size(10.),
                            );
                            if ui.add_enabled(can_buy, btn).clicked() {
                                *unlock_id = Some(node.id.clone());
                            }
                        }
                    });
                    if !prev_ok && !node.unlocked {
                        let needed = tree
                            .iter()
                            .filter(|n| !n.unlocked && node.requires.contains(&n.id))
                            .map(|n| n.title.as_str())
                            .collect::<Vec<_>>()
                            .join(" + ");
                        ui.label(
                            egui::RichText::new(format!("Requires {needed}"))
                                .small()
                                .color(KSP_AMBER),
                        );
                    }
                    ui.label(egui::RichText::new(parts).small().color(TEXT_MUTED));
                });
            ui.add_space(3.0);
        }
        if count == 0 {
            ui.label("No matching technologies.");
        }
    }

    fn draw_flags_mode_tab(
        &self,
        ui: &mut egui::Ui,
        mode_change: &mut Option<CareerMode>,
        plant_flag_req: &mut bool,
    ) {
        ui.label(egui::RichText::new("Progression Mode").strong().color(KSP_AMBER));
        ui.horizontal(|ui| {
            if ui.selectable_label(self.career.mode == CareerMode::Sandbox, "Sandbox (All Parts)").clicked() {
                *mode_change = Some(CareerMode::Sandbox);
            }
            if ui.selectable_label(self.career.mode == CareerMode::Career, "Career (Tech Gated)").clicked() {
                *mode_change = Some(CareerMode::Career);
            }
        });
        ui.add_space(6.0);
        ui.separator();
        ui.horizontal(|ui| {
            ui.label(
                egui::RichText::new(format!("Planted Surface Flags ({})", self.career.flags.len()))
                    .strong().color(KSP_CYAN),
            );
            let can_plant = self.world.as_ref().is_some_and(|w| w.vessel.landed && !w.vessel.destroyed);
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui
                    .add_enabled(can_plant, egui::Button::new("Plant Flag Here").small())
                    .on_disabled_hover_text("Land safely on a body to plant a flag")
                    .clicked()
                {
                    *plant_flag_req = true;
                }
            });
        });
        if self.career.flags.is_empty() {
            ui.label(egui::RichText::new("No flags planted yet. Land on Terran, Selene, or Ares!").small().color(TEXT_MUTED));
        } else {
            for f in &self.career.flags {
                ui.label(
                    egui::RichText::new(format!("#{} {} — {} (alt {:.0}m, T+{:.0}s)", f.id, f.title, f.body_id, f.altitude_m, f.mission_time_s))
                        .monospace().small().color(TEXT_BRIGHT),
                );
            }
        }
    }

    /// Draw the floating VAB Subassemblies window (save selected subtree / load `.toml` to cursor).
    pub(super) fn draw_subassemblies_window(&mut self, ctx: &egui::Context) {
        let mut open = self.show_subassemblies;
        let mut save_req = false;
        let mut load_slug: Option<String> = None;
        let saved_list = HangarState::list_subassemblies(&self.data_dir);

        egui::Area::new(Id::new("ksp_vab_subassemblies"))
            .anchor(Align2::LEFT_TOP, Vec2::new(246.0, 44.0))
            .order(Order::Foreground)
            .show(ctx, |ui| {
                egui::Frame::new().fill(PANEL_BG).stroke(Stroke::new(1.2_f32, KSP_ORANGE)).corner_radius(CornerRadius::same(7)).inner_margin(egui::Margin::same(8)).show(ui, |ui| {
                    ui.set_width(248.0);
                    ui.horizontal(|ui| {
                        ui.strong(egui::RichText::new("SUBASSEMBLIES").color(KSP_ORANGE_BRIGHT));
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if ui.small_button("×").clicked() { open = false; }
                        });
                    });
                    ui.separator();
                    ui.horizontal(|ui| {
                        ui.add(egui::TextEdit::singleline(&mut self.subassembly_name_input).desired_width(156.0).hint_text("Subassembly name"));
                        if ui.small_button("Save Sel").on_hover_text("Save selected subtree to subassemblies/").clicked() {
                            save_req = true;
                        }
                    });
                    ui.add_space(4.0);
                    egui::ScrollArea::vertical().id_salt("vab_subasm_list").max_height(220.0).show(ui, |ui| {
                        if saved_list.is_empty() {
                            ui.label(egui::RichText::new("No saved subassemblies yet.").small().color(TEXT_MUTED));
                        } else {
                            for (slug, name, count) in &saved_list {
                                let unlocked = self.career.mode != CareerMode::Career
                                    || self
                                        .hangar
                                        .load_subassembly(slug, &self.data_dir)
                                        .is_ok_and(|sub| {
                                            sub.parts
                                                .iter()
                                                .all(|p| self.career.is_part_unlocked(&p.part_id))
                                        });
                                let btn = egui::Button::new(
                                    egui::RichText::new(format!("{name} ({count} parts)"))
                                        .small()
                                        .color(if unlocked { TEXT_BRIGHT } else { TEXT_MUTED }),
                                )
                                .fill(TILE_BG)
                                .stroke(Stroke::new(1.0_f32, BEZEL_LIGHT))
                                .min_size(Vec2::new(ui.available_width(), 24.0));
                                if unlocked {
                                    if ui
                                        .add(btn)
                                        .on_hover_text("Click to pick up subassembly onto cursor")
                                        .clicked()
                                    {
                                        load_slug = Some(slug.clone());
                                    }
                                } else {
                                    ui.add_enabled(false, btn)
                                        .on_disabled_hover_text("Requires Tech Tree unlock (SCI)");
                                }
                            }
                        }
                    });
                });
            });

        self.show_subassemblies = open;
        if save_req {
            let name = self.subassembly_name_input.trim().to_string();
            let res = match &self.dragging_subtree {
                Some(sub) => self.hangar.save_subassembly(&name, sub, &self.data_dir),
                None => self.hangar.save_selected_as_subassembly(&name, &self.data_dir),
            };
            match res {
                Ok(path) => { self.toast_message = format!("Saved subassembly '{}'", path.display()); self.audio.trigger(SoundEvent::UiClick); }
                Err(e) => { self.toast_message = format!("Subassembly save failed: {e}"); self.audio.trigger(SoundEvent::WarningBeep); }
            }
        }
        if let Some(slug) = load_slug {
            if let Some(prev) = self.dragging_subtree.take() { self.hangar.cancel_subtree_grab(prev); }
            match self.hangar.load_subassembly(&slug, &self.data_dir) {
                Ok(sub) => {
                    self.dragging_part_id = None;
                    self.dragging_subtree = Some(sub);
                    self.current_snap = None;
                    self.paw_anchor = None;
                    self.vab_pick_cache = None;
                    self.hangar.reset_held_rotation();
                    self.toast_message = format!("Loaded subassembly '{slug}' onto cursor!");
                    self.audio.trigger(SoundEvent::DetachPart);
                }
                Err(e) => { self.toast_message = format!("Subassembly load failed: {e}"); self.audio.trigger(SoundEvent::WarningBeep); }
            }
        }
    }
}
