use super::{AppScene, OrbitalSimApp, VabPickCacheKey};
use crate::renderer::PlanetRenderParams;
use crate::scene::{
    build_flight_planet_params, build_flight_scene_into, build_hangar_scene_v2_into,
    build_map_planet_params_focused, build_map_scene_focused_with_helio_into, map_scale_for_body,
    VabGhostPreview,
};
use eframe::egui;
use egui::{Rect, Sense, Vec2};
use glam::DVec3;
use sim_audio::SoundEvent;
use std::collections::HashMap;
use std::cell::RefCell;

thread_local! {
    /// Cached Map heliocentric positions `(mission_time_s, positions)` shared between
    /// `viewport.rs` (3D Map scene) and `flight_drawers.rs` (2D Map badges) — OPT-4!
    static MAP_HELIO_CACHE: RefCell<(f64, HashMap<String, DVec3>)> =
        RefCell::new((f64::NAN, HashMap::new()));
}

/// Borrow cached heliocentric body positions for the current frame's `mission_time_s`,
/// recomputing only when `mission_time_s` changes or the catalog body count differs.
pub(super) fn with_cached_map_helio<R>(
    world: &sim_core::SimWorld,
    f: impl FnOnce(&HashMap<String, DVec3>) -> R,
) -> R {
    MAP_HELIO_CACHE.with(|cell| {
        let mut guard = cell.borrow_mut();
        if guard.0 != world.mission_time_s || guard.1.len() != world.catalog.bodies.len() {
            guard.1 = world.body_heliocentric_positions();
            guard.0 = world.mission_time_s;
        }
        f(&guard.1)
    })
}

impl OrbitalSimApp {
    /// Central 3D OpenGL viewport with camera orbit/zoom controls and zero-alloc `SceneGeometry`
    /// reuse (`Arc<Mutex<SceneGeometry>>` — P0-2).
    pub(super) fn paint_3d_viewport(&mut self, ctx: &egui::Context) -> (Rect, glam::Mat4) {
        let mut viewport_rect = Rect::NOTHING;
        let mut map_vp = glam::Mat4::IDENTITY;

        egui::CentralPanel::default()
            .frame(egui::Frame::NONE)
            .show(ctx, |ui| {
                let rect = ui.available_rect_before_wrap();
                viewport_rect = rect;
                let resp = ui.allocate_rect(rect, Sense::click_and_drag());
                let aspect = (rect.width() / rect.height().max(1.0)).max(0.1);

                // 1. Camera / Pointer input dispatch
                if self.scene == AppScene::Hangar {
                    self.handle_vab_viewport_input(ui, rect, &resp, aspect);
                } else {
                    let active_cam = match self.scene {
                        AppScene::Flight => &mut self.flight_cam,
                        AppScene::Map => &mut self.map_cam,
                        AppScene::Hangar => &mut self.hangar_cam,
                    };
                    if resp.dragged() {
                        let delta = resp.drag_delta();
                        active_cam.drag_orbit(delta.x, delta.y);
                    }
                }

                if resp.hovered() {
                    let scroll = ui.input(|i| i.smooth_scroll_delta.y);
                    if scroll.abs() > 0.1 {
                        let (min_d, max_d) = match self.scene {
                            AppScene::Hangar => (4.0, 75.0),
                            AppScene::Flight => (5.0, 260.0),
                            AppScene::Map => {
                                let focus_id = self.effective_map_focus_id();
                                if let Some(b) = self.catalog.body(&focus_id) {
                                    let (_, min_z, max_z, _) = map_scale_for_body(b);
                                    (min_z, max_z)
                                } else {
                                    (750.0, 120_000.0)
                                }
                            }
                        };
                        let active_cam = match self.scene {
                            AppScene::Hangar => &mut self.hangar_cam,
                            AppScene::Flight => &mut self.flight_cam,
                            AppScene::Map => &mut self.map_cam,
                        };
                        active_cam.zoom(scroll, min_d, max_d);
                    }
                }

                // 2. Refresh throttled Map background-vessel orbit cache (P1-4: avoids 60×/sec sampling!)
                if self.scene == AppScene::Map {
                    self.refresh_map_bg_orbit_cache();
                }

                // 3. Populate reusable `SceneGeometry` buffer in-place (ZERO per-frame Vec realloc!)
                let planet_params: PlanetRenderParams = {
                    let mut geo_guard = self.reusable_geo.lock().expect("reusable_geo lock");
                    match self.scene {
                        AppScene::Hangar => {
                            let held_part_id = self
                                .dragging_subtree
                                .as_ref()
                                .map(|s| s.root_part_id.as_str())
                                .or(self.dragging_part_id.as_deref());
                            let open_nodes = if held_part_id.is_some() {
                                self.hangar.open_stack_nodes(&self.catalog)
                            } else {
                                Vec::new()
                            };
                            let ghost = held_part_id.and_then(|pid| {
                                self.current_snap.as_ref().map(|snap| VabGhostPreview {
                                    part_id: pid.to_string(),
                                    parent_uid: snap.parent_uid,
                                    attach_mode: snap.attach_mode,
                                    local_offset: snap.local_offset,
                                    symmetry_count: snap.symmetry_count,
                                    valid: true,
                                })
                            });
                            let show_markers = self.show_com || self.show_cop;
                            // P0-4: Reuse cached `Vessel` from `HangarState` instead of `Vessel::from_blueprint` 60×/sec!
                            let selected_uid = self.hangar.selected_uid;
                            let cached_vessel = self.hangar.cached_vessel(&self.catalog);
                            build_hangar_scene_v2_into(
                                cached_vessel,
                                &self.catalog,
                                selected_uid,
                                self.hovered_uid,
                                ghost.as_ref(),
                                &open_nodes,
                                show_markers,
                                &self.hangar_cam,
                                aspect,
                                &mut geo_guard,
                            );
                            PlanetRenderParams::default()
                        }
                        AppScene::Flight => {
                            if let Some(world) = &self.world {
                                build_flight_scene_into(
                                    world,
                                    &self.flight_cam,
                                    aspect,
                                    self.anim_time_s,
                                    &mut geo_guard,
                                );
                                build_flight_planet_params(world, self.anim_time_s)
                            } else {
                                geo_guard.clear();
                                PlanetRenderParams::default()
                            }
                        }
                        AppScene::Map => {
                            let focus_id = self.effective_map_focus_id();
                            if let Some(world) = &self.world {
                                with_cached_map_helio(world, |helio| {
                                    build_map_scene_focused_with_helio_into(
                                        world,
                                        &self.map_cam,
                                        aspect,
                                        &focus_id,
                                        Some(&self.map_bg_orbit_cache.orbits),
                                        helio,
                                        &mut geo_guard,
                                    );
                                });
                                map_vp = geo_guard.view_proj;
                                build_map_planet_params_focused(world, self.anim_time_s, &focus_id)
                            } else {
                                geo_guard.clear();
                                PlanetRenderParams::default()
                            }
                        }
                    }
                };

                // 4. Schedule OpenGL paint callback reading directly from `Arc<Mutex<SceneGeometry>>`
                let renderer_arc = self.gl_renderer.clone();
                let catalog_arc = self.catalog.clone();
                let geo_arc = self.reusable_geo.clone();
                let cb = egui::PaintCallback {
                    rect,
                    callback: std::sync::Arc::new(eframe::egui_glow::CallbackFn::new(
                        move |info, painter| {
                            if let (Ok(r_guard), Ok(g_guard)) =
                                (renderer_arc.lock(), geo_arc.lock())
                            {
                                if let Some(renderer) = r_guard.as_ref() {
                                    renderer.prepare_instanced_meshes(
                                        painter.gl(),
                                        &g_guard,
                                        &catalog_arc,
                                    );
                                    let vp = info.viewport_in_pixels();
                                    let clip = info.clip_rect_in_pixels();
                                    renderer.paint_with_planet_viewport(
                                        painter.gl(),
                                        &g_guard,
                                        &planet_params,
                                        [vp.left_px, vp.from_bottom_px, vp.width_px, vp.height_px],
                                        [clip.left_px, clip.from_bottom_px, clip.width_px, clip.height_px],
                                    );
                                }
                            }
                        },
                    )),
                };
                ui.painter().add(cb);
            });

        (viewport_rect, map_vp)
    }

    /// Throttle background-vessel Keplerian orbit sampling in Map mode (~2 Hz or on body/fleet change).
    fn refresh_map_bg_orbit_cache(&mut self) {
        let Some(world) = &self.world else {
            return;
        };
        let bg_list = world.background_vessels_same_body();
        let needs_refresh = self.map_bg_orbit_cache.body_id != world.body_id
            || self.map_bg_orbit_cache.vessel_count != bg_list.len()
            || (world.mission_time_s - self.map_bg_orbit_cache.last_refresh_met_s).abs() >= 0.5;
        if !needs_refresh {
            return;
        }
        let body = world.body();
        self.map_bg_orbit_cache.orbits.clear();
        for bg in &bg_list {
            let orb = sim_core::KeplerianElements::from_state(
                bg.vessel.pos,
                bg.vessel.vel,
                body.mu_m3_s2,
                body.radius_m,
            );
            if orb.valid {
                self.map_bg_orbit_cache
                    .orbits
                    .insert(bg.id, orb.sample_trajectory(96));
            }
        }
        self.map_bg_orbit_cache.body_id = world.body_id.clone();
        self.map_bg_orbit_cache.vessel_count = bg_list.len();
        self.map_bg_orbit_cache.last_refresh_met_s = world.mission_time_s;
    }

    /// VAB viewport pointer controls & cached 3D ray-pick / magnetic snap evaluation (P2-2).
    fn handle_vab_viewport_input(
        &mut self,
        ui: &egui::Ui,
        rect: Rect,
        resp: &egui::Response,
        aspect: f32,
    ) {
        let shift_held = ui.input(|i| i.modifiers.shift);
        let holding_anything =
            self.dragging_part_id.is_some() || self.dragging_subtree.is_some();

        if resp.dragged_by(egui::PointerButton::Middle)
            || (resp.dragged_by(egui::PointerButton::Primary) && shift_held)
        {
            let dy = resp.drag_delta().y;
            let pan_scale = (self.hangar_cam.distance * 0.0022).max(0.01);
            self.hangar_cam.target.y =
                (self.hangar_cam.target.y + dy * pan_scale).clamp(-35.0, 20.0);
        } else if resp.dragged_by(egui::PointerButton::Secondary)
            || (resp.dragged_by(egui::PointerButton::Primary) && !holding_anything)
        {
            let delta = resp.drag_delta();
            self.hangar_cam.drag_orbit(delta.x, delta.y);
        }

        // Cached ray-picking: skip ray-casting when pointer & camera & blueprint didn't move!
        let pointer_in_vp = resp.hover_pos().or_else(|| resp.interact_pointer_pos());
        if let Some(pos) = pointer_in_vp {
            let held_tag = if self.dragging_subtree.is_some() {
                2
            } else if self.dragging_part_id.is_some() {
                1
            } else {
                0
            };
            let pick_key = VabPickCacheKey {
                pointer_px: [pos.x.round() as i32, pos.y.round() as i32],
                cam_yaw_bits: self.hangar_cam.yaw.to_bits(),
                cam_pitch_bits: self.hangar_cam.pitch.to_bits(),
                cam_dist_bits: self.hangar_cam.distance.to_bits(),
                cam_target_y_bits: self.hangar_cam.target.y.to_bits(),
                hangar_rev: self.hangar.revision,
                held_tag,
                symmetry: self.hangar.symmetry_count,
                angle_snap: self.angle_snap,
            };
            if self.vab_pick_cache.as_ref() != Some(&pick_key) {
                let uv_x = ((pos.x - rect.left()) / rect.width().max(1.0)).clamp(0.0, 1.0);
                let uv_y = ((pos.y - rect.top()) / rect.height().max(1.0)).clamp(0.0, 1.0);
                let (ray_o, ray_d) = self.hangar_cam.screen_ray(aspect, uv_x, uv_y);

                if let Some(ref sub) = self.dragging_subtree {
                    self.hovered_uid = None;
                    self.current_snap = self.hangar.compute_snap_target_from_ray(
                        &self.catalog,
                        &sub.root_part_id,
                        self.hangar.symmetry_count,
                        self.angle_snap,
                        ray_o,
                        ray_d,
                    );
                } else if let Some(ref pid) = self.dragging_part_id {
                    self.hovered_uid = None;
                    self.current_snap = self.hangar.compute_snap_target_from_ray(
                        &self.catalog,
                        pid,
                        self.hangar.symmetry_count,
                        self.angle_snap,
                        ray_o,
                        ray_d,
                    );
                } else {
                    self.current_snap = None;
                    self.hovered_uid =
                        self.hangar.pick_part_from_ray(&self.catalog, ray_o, ray_d);
                }
                self.vab_pick_cache = Some(pick_key);
            }
        } else {
            self.hovered_uid = None;
            self.current_snap = None;
            self.vab_pick_cache = None;
        }

        // Left-click: commit subtree / snapped part OR select hovered part (Alt+Click grabs subtree!)
        if resp.clicked_by(egui::PointerButton::Primary) {
            let alt_held = ui.input(|i| i.modifiers.alt);
            if let Some(sub) = self.dragging_subtree.take() {
                if let Some(snap) = self.current_snap.clone() {
                    if self.hangar.place_subtree_at_snap(&sub, &snap, &self.catalog) {
                        self.current_snap = None;
                        self.vab_pick_cache = None;
                        self.audio.trigger(SoundEvent::AttachPart);
                    } else {
                        self.dragging_subtree = Some(sub);
                        self.audio.trigger(SoundEvent::WarningBeep);
                    }
                } else {
                    self.dragging_subtree = Some(sub);
                    self.audio.trigger(SoundEvent::WarningBeep);
                }
            } else if let Some(pid) = self.dragging_part_id.clone() {
                if let Some(snap) = self.current_snap.clone() {
                    self.hangar.attach_at_snap(&pid, &snap, &self.catalog);
                    self.vab_pick_cache = None;
                    self.audio.trigger(SoundEvent::AttachPart);
                    if !shift_held {
                        self.dragging_part_id = None;
                        self.current_snap = None;
                    }
                } else {
                    self.audio.trigger(SoundEvent::WarningBeep);
                }
            } else if let Some(hit_uid) = self.hovered_uid {
                if alt_held {
                    if let Some(sub) = self.hangar.grab_subtree(hit_uid, &self.catalog) {
                        self.dragging_subtree = Some(sub);
                        self.paw_anchor = None;
                        self.vab_pick_cache = None;
                        self.audio.trigger(SoundEvent::DetachPart);
                    } else {
                        self.audio.trigger(SoundEvent::WarningBeep);
                    }
                } else {
                    self.hangar.selected_uid = Some(hit_uid);
                    self.paw_anchor = None;
                    self.audio.trigger(SoundEvent::UiClick);
                }
            } else {
                self.paw_anchor = None;
            }
        }

        // Right-click: cancel held part/subtree OR open floating Part Action Window (PAW)
        if resp.clicked_by(egui::PointerButton::Secondary) {
            if let Some(sub) = self.dragging_subtree.take() {
                self.hangar.cancel_subtree_grab(sub);
                self.current_snap = None;
                self.vab_pick_cache = None;
                self.audio.trigger(SoundEvent::UiClick);
            } else if self.dragging_part_id.is_some() {
                self.dragging_part_id = None;
                self.current_snap = None;
                self.vab_pick_cache = None;
                self.audio.trigger(SoundEvent::UiClick);
            } else if let Some(hit_uid) = self.hovered_uid {
                self.hangar.selected_uid = Some(hit_uid);
                if let Some(pos) = resp.interact_pointer_pos() {
                    self.paw_anchor = Some(pos + Vec2::new(14.0, -10.0));
                }
                self.audio.trigger(SoundEvent::UiClick);
            } else {
                self.paw_anchor = None;
            }
        }
    }
}
