use super::{AppScene, OrbitalSimApp};
use eframe::egui;
use glam::DVec3;
use sim_audio::SoundEvent;
use sim_core::{SasMode, SimWorld, WarpMode};

impl OrbitalSimApp {
    /// Global keyboard input dispatcher for VAB, Flight, and 11-body Map focus cycling.
    pub(super) fn handle_keyboard(&mut self, ctx: &egui::Context, dt: f64) {
        // Consume `Tab` / `Shift+Tab` in 3D Map mode BEFORE egui widget-focus cycling steals it!
        let mut map_tab_cycle: Option<bool> = None;
        if self.scene == AppScene::Map && !ctx.wants_keyboard_input() {
            let tab_fwd = ctx.input_mut(|i| i.consume_key(egui::Modifiers::NONE, egui::Key::Tab));
            let tab_back = ctx.input_mut(|i| i.consume_key(egui::Modifiers::SHIFT, egui::Key::Tab));
            if tab_fwd {
                map_tab_cycle = Some(true);
            } else if tab_back {
                map_tab_cycle = Some(false);
            }
            if map_tab_cycle.is_some() {
                ctx.memory_mut(|m| {
                    if let Some(id) = m.focused() {
                        m.surrender_focus(id);
                    }
                });
            }
        }

        if ctx.wants_keyboard_input() {
            return;
        }

        let holding_vab_part = self.scene == AppScene::Hangar
            && (self.dragging_part_id.is_some() || self.dragging_subtree.is_some());

        let (
            reload_pressed,
            undo_pressed,
            redo_pressed,
            del_pressed,
            backspace_pressed,
            backtick_pressed,
            esc_pressed,
            x_pressed,
            c_pressed,
            shift_held,
            alt_held,
            toggle_helper,
            toggle_telem,
            toggle_pause,
            vab_rot_keys,
        ) = ctx.input(|i| {
            let ctrl = i.modifiers.ctrl || i.modifiers.command;
            let shift = i.modifiers.shift;
            let alt = i.modifiers.alt;
            (
                !ctrl && !alt && !holding_vab_part && i.key_pressed(egui::Key::R),
                ctrl && !shift && i.key_pressed(egui::Key::Z),
                ctrl && (i.key_pressed(egui::Key::Y) || (shift && i.key_pressed(egui::Key::Z))),
                i.key_pressed(egui::Key::Delete) || i.key_pressed(egui::Key::Backspace),
                i.key_pressed(egui::Key::Backspace),
                i.key_pressed(egui::Key::Backtick),
                i.key_pressed(egui::Key::Escape),
                !ctrl && i.key_pressed(egui::Key::X),
                !ctrl && i.key_pressed(egui::Key::C),
                shift,
                alt,
                !ctrl && i.key_pressed(egui::Key::H),
                !ctrl && i.key_pressed(egui::Key::I),
                !ctrl && i.key_pressed(egui::Key::P),
                (
                    !ctrl && i.key_pressed(egui::Key::W),
                    !ctrl && i.key_pressed(egui::Key::S),
                    !ctrl && i.key_pressed(egui::Key::Q),
                    !ctrl && i.key_pressed(egui::Key::E),
                    !ctrl && i.key_pressed(egui::Key::A),
                    !ctrl && i.key_pressed(egui::Key::D),
                    !ctrl && (i.key_pressed(egui::Key::Space) || (holding_vab_part && i.key_pressed(egui::Key::R))),
                ),
            )
        });

        if reload_pressed {
            self.hot_reload_catalog();
        }

        if self.scene == AppScene::Hangar {
            if esc_pressed && self.settings_open {
                self.settings_open = false;
                self.audio.trigger(SoundEvent::UiClick);
                return;
            }
            self.handle_vab_keyboard(
                esc_pressed,
                x_pressed,
                c_pressed,
                shift_held,
                alt_held,
                undo_pressed,
                redo_pressed,
                del_pressed,
                vab_rot_keys,
            );
            return;
        }

        // Fix #1: Esc opens/closes Pause Menu (or closes Settings first) instead of kicking to VAB!
        if esc_pressed {
            if self.settings_open {
                self.settings_open = false;
            } else {
                self.pause_menu_open = !self.pause_menu_open;
            }
            self.audio.trigger(SoundEvent::UiClick);
            return;
        }
        if self.pause_menu_open || self.settings_open {
            return;
        }

        // Map solar-system focus cycling (`Tab` / `Shift+Tab` / `Backspace` / `` ` ``)
        if self.scene == AppScene::Map {
            if let Some(forward) = map_tab_cycle {
                self.cycle_map_focus(forward);
            }
            if backspace_pressed || backtick_pressed {
                self.set_map_focus(None);
                self.audio.trigger(SoundEvent::UiClick);
            }
        }

        if toggle_helper {
            self.show_ascent_helper = !self.show_ascent_helper;
            self.ascent_helper_user_toggled = true;
            self.audio.trigger(SoundEvent::UiClick);
        }
        if toggle_telem {
            self.show_telemetry_card = !self.show_telemetry_card;
            self.audio.trigger(SoundEvent::UiClick);
        }
        if toggle_pause {
            self.flight_paused = !self.flight_paused;
            self.audio.trigger(SoundEvent::UiClick);
        }

        // F5 Quicksave / F9 Quickload
        let (f5_pressed, f9_pressed) = ctx.input(|i| {
            (
                i.key_pressed(egui::Key::F5),
                i.key_pressed(egui::Key::F9),
            )
        });
        if f5_pressed {
            self.trigger_quicksave();
        }
        if f9_pressed {
            self.trigger_quickload();
        }

        if ctx.input(|i| i.key_pressed(egui::Key::M)) {
            self.scene = match self.scene {
                AppScene::Flight => AppScene::Map,
                AppScene::Map => AppScene::Flight,
                AppScene::Hangar => AppScene::Hangar,
            };
            self.audio.trigger(SoundEvent::UiClick);
        }

        let mut staged_now = false;
        let mut ui_clicked = false;
        let mut new_toast: Option<String> = None;
        if let Some(world) = &mut self.world {
            ctx.input(|i| {
                // Fix #2: Auto-drop OnRails / Warp-To to 1× whenever player touches flight controls!
                let flight_ctrl_touched = i.key_down(egui::Key::W)
                    || i.key_down(egui::Key::A)
                    || i.key_down(egui::Key::S)
                    || i.key_down(egui::Key::D)
                    || i.key_down(egui::Key::Q)
                    || i.key_down(egui::Key::E)
                    || i.key_pressed(egui::Key::Space)
                    || i.key_pressed(egui::Key::Z)
                    || i.key_pressed(egui::Key::X)
                    || i.modifiers.shift
                    || i.modifiers.ctrl
                    || i.key_pressed(egui::Key::T)
                    || (!i.modifiers.alt
                        && (i.key_pressed(egui::Key::Num1)
                            || i.key_pressed(egui::Key::Num2)
                            || i.key_pressed(egui::Key::Num3)
                            || i.key_pressed(egui::Key::Num4)
                            || i.key_pressed(egui::Key::Num5)
                            || i.key_pressed(egui::Key::Num6)));
                if flight_ctrl_touched
                    && (world.effective_warp_mode() == WarpMode::OnRails
                        || world.warp_target_met_s.is_some())
                {
                    world.reset_warp();
                    new_toast = Some("Warp -> 1× (ручное управление)".into());
                    ui_clicked = true;
                }

                if i.modifiers.shift {
                    world.vessel.throttle = (world.vessel.throttle + 0.65 * dt).clamp(0.0, 1.0);
                }
                if i.modifiers.ctrl {
                    world.vessel.throttle = (world.vessel.throttle - 0.65 * dt).clamp(0.0, 1.0);
                }
                if i.key_pressed(egui::Key::Z) {
                    world.vessel.throttle = 1.0;
                    ui_clicked = true;
                }
                if i.key_pressed(egui::Key::X) {
                    world.vessel.throttle = 0.0;
                    ui_clicked = true;
                }

                if i.key_pressed(egui::Key::Space) {
                    let prev_next = world.vessel.next_stage;
                    world.trigger_stage();
                    if world.vessel.next_stage != prev_next {
                        staged_now = true;
                    }
                }

                let mut att = DVec3::ZERO;
                if i.key_down(egui::Key::W) { att.x -= 1.0; }
                if i.key_down(egui::Key::S) { att.x += 1.0; }
                if i.key_down(egui::Key::A) { att.z += 1.0; }
                if i.key_down(egui::Key::D) { att.z -= 1.0; }
                if i.key_down(egui::Key::Q) { att.y += 1.0; }
                if i.key_down(egui::Key::E) { att.y -= 1.0; }
                world.manual_attitude_input = att;

                // Manual WASD/QE takes priority over Auto-Orbit / Auto-Burn / Suicide Burn!
                // If pilot grabs the stick while an autopilot is active, disengage AP cleanly so SAS/manual works!
                if att.length_squared() > 0.01 {
                    if world.autopilot.enabled {
                        world.autopilot.enabled = false;
                        new_toast = Some("Auto-Orbit disengaged (manual control)".into());
                    }
                    if world.maneuver_auto_execute {
                        world.maneuver_auto_execute = false;
                        new_toast = Some("Auto-Burn disengaged (manual control)".into());
                    }
                    if world.suicide_burn_enabled {
                        world.suicide_burn_enabled = false;
                        new_toast = Some("Suicide Burn disengaged (manual control)".into());
                    }
                }

                let nose_w = (world.vessel.rot * DVec3::Y).normalize();
                let mut set_sas_user = |world: &mut SimWorld, mode: SasMode| {
                    world.sas.set_mode(mode, nose_w);
                    // Selecting any SAS mode manually yields autopilot attitude lock!
                    if world.autopilot.enabled {
                        world.autopilot.enabled = false;
                        new_toast = Some(format!("SAS: {} (Auto-Orbit OFF)", mode.label()));
                    }
                    if world.maneuver_auto_execute && mode != SasMode::Maneuver {
                        world.maneuver_auto_execute = false;
                    }
                    if world.suicide_burn_enabled {
                        world.suicide_burn_enabled = false;
                    }
                };
                if i.key_pressed(egui::Key::T) {
                    let next = if world.sas.mode == SasMode::Off {
                        SasMode::Hold
                    } else {
                        SasMode::Off
                    };
                    set_sas_user(world, next);
                    ui_clicked = true;
                }
                if !i.modifiers.alt {
                    if i.key_pressed(egui::Key::Num1) { set_sas_user(world, SasMode::Hold); ui_clicked = true; }
                    if i.key_pressed(egui::Key::Num2) { set_sas_user(world, SasMode::Prograde); ui_clicked = true; }
                    if i.key_pressed(egui::Key::Num3) { set_sas_user(world, SasMode::Retrograde); ui_clicked = true; }
                    if i.key_pressed(egui::Key::Num4) { set_sas_user(world, SasMode::RadialOut); ui_clicked = true; }
                    if i.key_pressed(egui::Key::Num5) { set_sas_user(world, SasMode::Normal); ui_clicked = true; }
                    if i.key_pressed(egui::Key::Num6) && world.maneuver_node.is_some() {
                        set_sas_user(world, SasMode::Maneuver);
                        ui_clicked = true;
                    }
                }

                if i.modifiers.alt {
                    let ag_keys = [
                        (egui::Key::Num1, 0usize), (egui::Key::Num2, 1), (egui::Key::Num3, 2),
                        (egui::Key::Num4, 3), (egui::Key::Num5, 4), (egui::Key::Num6, 5),
                        (egui::Key::Num7, 6), (egui::Key::Num8, 7), (egui::Key::Num9, 8),
                        (egui::Key::Num0, 9),
                    ];
                    for (k, slot) in ag_keys {
                        if i.key_pressed(k) && world.trigger_action_group(slot) > 0 {
                            ui_clicked = true;
                        }
                    }
                }

                let mut rcs_cmd = DVec3::ZERO;
                if world.vessel.rcs_enabled {
                    if i.key_down(egui::Key::H) { rcs_cmd.y += 1.0; }
                    if i.key_down(egui::Key::N) { rcs_cmd.y -= 1.0; }
                    if i.key_down(egui::Key::J) { rcs_cmd.x -= 1.0; }
                    if i.key_down(egui::Key::L) { rcs_cmd.x += 1.0; }
                    if i.key_down(egui::Key::I) { rcs_cmd.z += 1.0; }
                    if i.key_down(egui::Key::K) { rcs_cmd.z -= 1.0; }
                }
                world.manual_rcs_translation = rcs_cmd;

                if i.key_pressed(egui::Key::G) {
                    world.autopilot.enabled = !world.autopilot.enabled;
                    world.autopilot.target_orbit_alt_m = self.target_orbit_alt_m;
                    if world.autopilot.enabled && world.vessel.landed {
                        world.autopilot.reset();
                    }
                    ui_clicked = true;
                }
                if i.key_pressed(egui::Key::U) {
                    world.toggle_rcs();
                    ui_clicked = true;
                }
                if i.key_pressed(egui::Key::L) && !world.vessel.rcs_enabled {
                    world.toggle_landing_legs();
                    ui_clicked = true;
                }
                if i.key_pressed(egui::Key::Period) {
                    world.increase_warp();
                    ui_clicked = true;
                }
                if i.key_pressed(egui::Key::Comma) {
                    world.decrease_warp();
                    ui_clicked = true;
                }
            });
        }

        if let Some(msg) = new_toast {
            self.toast_message = msg;
        }
        if staged_now {
            self.refresh_flight_dv_cache();
        }
        if staged_now || ui_clicked {
            self.audio.trigger(SoundEvent::UiClick);
        }
    }
}
