mod gizmo;
use super::{AppScene, OrbitalSimApp, VabPickCacheKey};
use crate::hangar::{
    compute_subtree_part_transforms, project_ray_to_vab_plane, HangarState,
};
use crate::renderer::PlanetRenderParams;
use crate::scene::{
    append_surface_flags, append_vab_floating_ghost_transforms, build_flight_planet_params,
    build_flight_scene_with_fx_into, build_hangar_scene_v2_into, build_map_planet_params_focused,
    build_map_scene_focused_with_helio_into, map_scale_for_body, project_to_screen,
    VabGhostPreview,
};
use eframe::egui;
use egui::{Rect, Sense, Vec2};
use glam::DVec3;
use sim_audio::SoundEvent;
use std::collections::HashMap;
use std::cell::{Cell, RefCell};

thread_local! {
    /// Cached Map heliocentric positions `(mission_time_s, positions)` shared between
    /// `viewport.rs` (3D Map scene) and `flight_drawers.rs` (2D Map badges) — OPT-4!
    static MAP_HELIO_CACHE: RefCell<(f64, HashMap<String, DVec3>)> =
        RefCell::new((f64::NAN, HashMap::new()));
    /// Pointer screen coordinate where a non-root VAB part was grabbed; re-snap is suppressed
    /// until the cursor moves >= 12 px away so grabbed parts lift off cleanly with zero glue!
    static VAB_GRAB_ORIGIN_PX: Cell<Option<egui::Pos2>> = const { Cell::new(None) };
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
                if self.demo.is_some() { /* the camera is scripted during the tour */ } else if self.scene == AppScene::Hangar {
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

                if self.demo.is_none() && resp.hovered() {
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
                            let single_part_ghost = if self.dragging_subtree.is_none()
                                && !self.hangar.workshop.mirror && self.hangar.held_rotation_deg == [0.0, 0.0, 0.0]
                            {
                                self.dragging_part_id.as_ref().and_then(|pid| {
                                    self.current_snap.as_ref().map(|snap| VabGhostPreview {
                                        part_id: pid.to_string(),
                                        parent_uid: snap.parent_uid,
                                        attach_mode: snap.attach_mode,
                                        local_offset: snap.local_offset,
                                        symmetry_count: snap.symmetry_count,
                                        valid: true,
                                    })
                                })
                            } else {
                                None
                            };
                            let show_markers = self.show_com || self.show_cop;
                            let selected_uid = self.hangar.selected_uid;
                            let cached_vessel = self.hangar.cached_vessel(&self.catalog);
                            build_hangar_scene_v2_into(
                                cached_vessel,
                                &self.catalog,
                                selected_uid,
                                self.hovered_uid,
                                single_part_ghost.as_ref(),
                                &open_nodes,
                                show_markers,
                                &self.hangar_cam,
                                aspect,
                                &mut geo_guard,
                            );

                            // KSP 1 Sandbox VAB: render ALL parked floating semi-transparent ghost assemblies!
                            for parked in &self.hangar.parked_subtrees {
                                let xforms = compute_subtree_part_transforms(
                                    &parked.subtree,
                                    parked.world_pos,
                                    [0.0, 0.0, 0.0],
                                );
                                let is_hov = self.hovered_parked_id == Some(parked.id);
                                append_vab_floating_ghost_transforms(
                                    &mut geo_guard,
                                    &self.catalog,
                                    &xforms,
                                    false,
                                    is_hov,
                                );
                            }

                            // KSP 1 Sandbox VAB: held subtree OR catalog part rotates live with WASD/QE!
                            if let Some(ref sub) = self.dragging_subtree {
                                let root_pos = if let Some(ref snap) = self.current_snap {
                                    let adjusted=self.hangar.subtree_snap_offset(sub,snap,&self.catalog);
                                    snap.world_pos + (DVec3::from_array(adjusted)-DVec3::from_array(snap.local_offset)).as_vec3()
                                } else {
                                    self.cursor_plane_pos
                                };
                                let mut xforms = compute_subtree_part_transforms(sub, root_pos, self.hangar.held_rotation_deg);
                                if let Some(snap)=&self.current_snap {
                                    // Use vessel-centred radial copies just like committed instances.
                                    let old=sub.parts[0].symmetry_count;
                                    for (pose,part) in xforms.iter_mut().zip(&sub.parts) {
                                        if part.symmetry_count==old || part.attach_mode!=sim_data::AttachMode::Radial {pose.3=snap.symmetry_count;}
                                        append_vab_floating_ghost_transforms(&mut geo_guard,&self.catalog,std::slice::from_ref(pose),true,false);
                                    }
                                } else {
                                    append_vab_floating_ghost_transforms(&mut geo_guard,&self.catalog,&xforms,false,false);
                                }
                            } else if let Some(ref pid) = self.dragging_part_id {
                                let held_q =
                                    HangarState::euler_deg_to_quat(self.hangar.held_rotation_deg);
                                if let Some(ref snap) = self.current_snap {
                                    if self.hangar.workshop.mirror || self.hangar.held_rotation_deg != [0.0, 0.0, 0.0] {
                                        let snapped_part =
                                            [(pid.clone(), snap.world_pos, held_q, snap.symmetry_count)];
                                        append_vab_floating_ghost_transforms(
                                            &mut geo_guard,
                                            &self.catalog,
                                            &snapped_part,
                                            true,
                                            false,
                                        );
                                    }
                                } else {
                                    let free_part = [(
                                        pid.clone(),
                                        self.cursor_plane_pos,
                                        held_q,
                                        self.hangar.symmetry_count,
                                    )];
                                    append_vab_floating_ghost_transforms(
                                        &mut geo_guard,
                                        &self.catalog,
                                        &free_part,
                                        false,
                                        false,
                                    );
                                }
                            }
                            if self.hangar.workshop.mirror {
                                if let Some(snap)=self.current_snap.as_ref().filter(|s| !s.is_stack_node && s.local_offset[0].abs()>1e-5) {
                                    let mut reflected=if let Some(sub)=&self.dragging_subtree {
                                        compute_subtree_part_transforms(sub,snap.world_pos,self.hangar.held_rotation_deg)
                                    } else if let Some(pid)=&self.dragging_part_id {
                                        vec![(pid.clone(),snap.world_pos,HangarState::euler_deg_to_quat(self.hangar.held_rotation_deg),1)]
                                    } else {Vec::new()};
                                    let pivot_x=snap.world_pos.x-snap.local_offset[0] as f32;
                                    for (_,pos,rot,sym) in &mut reflected {
                                        pos.x=2.0*pivot_x-pos.x;
                                        let (y,x,z)=rot.to_euler(glam::EulerRot::YXZ);
                                        *rot=glam::Quat::from_euler(glam::EulerRot::YXZ,std::f32::consts::PI-y,x,-z);
                                        *sym=1;
                                    }
                                    append_vab_floating_ghost_transforms(&mut geo_guard,&self.catalog,&reflected,true,false);
                                }
                            }
                            PlanetRenderParams::default()
                        }
                        AppScene::Flight => {
                            if let Some(world) = &self.world {
                                let dt_fx = if self.flight_paused || self.pause_menu_open {
                                    0.0
                                } else {
                                    self.last_real_dt_s
                                };
                                let dt_fx = self.fx_solver.flight_dt(world, dt_fx);
                                // Centiradian harmonics share a period. Drift and noise use
                                // the full epoch, never the reduced oscillator clock.
                                let flight_time = crate::renderer::oscillator_time(world.mission_time_s);
                                build_flight_scene_with_fx_into(
                                    world,
                                    &self.flight_cam,
                                    aspect,
                                    flight_time,
                                    Some(&mut self.fx_solver),
                                    dt_fx,
                                    &mut geo_guard,
                                );
                                // Apply masks after the solver, never suppress emission or advance MET.
                                if !self.layers.0 {
                                    let jets=geo_guard.nozzle_range.clone();
                                    geo_guard.additive_vertices.drain(jets);
                                }
                                if !self.layers.1 {
                                    geo_guard.particles.retain(|p| p.params[3]!=crate::particles_gfx::PARTICLE_KIND_SMOKE);
                                }
                                append_surface_flags(&mut geo_guard, world, &self.career.flags);
                                build_flight_planet_params(world, world.mission_time_s)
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
                                build_map_planet_params_focused(world, world.mission_time_s, &focus_id)
                            } else {
                                geo_guard.clear();
                                PlanetRenderParams::default()
                            }
                        }
                    }
                };

                // 3b. Interactive Click-on-Orbit Maneuver Placement in Map mode!
                if self.scene == AppScene::Map
                    && resp.clicked_by(egui::PointerButton::Primary)
                    && !self.pause_menu_open
                    && !self.settings_open
                {
                    if let Some(click_pos) = resp.interact_pointer_pos() {
                        self.try_place_maneuver_node_from_map_click(click_pos, rect, map_vp);
                    }
                }

                // 4. Schedule OpenGL paint callback reading directly from `Arc<Mutex<SceneGeometry>>`
                let renderer_arc = self.gl_renderer.clone();
                let frame_id = self.perf.frame_id();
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
                                    renderer.set_frame_id(frame_id);
                                    renderer.begin_upload(painter.gl());
                                    renderer.prepare_instanced_meshes(
                                        painter.gl(),
                                        &g_guard,
                                        &catalog_arc,
                                    );
                                    renderer.set_plasma_params(g_guard.plasma_params);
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
                if self.demo.is_none() && self.scene==AppScene::Hangar {self.paint_gizmo(ui,rect);}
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

    /// KSP 1 Sandbox VAB viewport controls:
    /// - RMB drag: orbit camera; MMB / Shift+RMB drag: pan camera up/down
    /// - LMB drag on Root Pod: lift/lower the ENTIRE rocket smoothly in the VAB bay!
    /// - LMB click on any non-root part: immediately pick up that part + its child subtree!
    /// - LMB click on a parked semi-transparent ghost: pick it back up!
    /// - While holding a part/subtree: LMB on green snap attaches it; LMB in open air PARKS it
    ///   as a floating semi-transparent ghost right where your cursor is!
    /// - RMB click: cancel held part/subtree OR open floating PAW (with Re-Root, fuel, symmetry).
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

        // Camera controls: RMB orbits, MMB or Shift+RMB pans vertically (LMB stays free for building!)
        if resp.dragged_by(egui::PointerButton::Middle)
            || (resp.dragged_by(egui::PointerButton::Secondary) && shift_held)
        {
            let dy = resp.drag_delta().y;
            let pan_scale = (self.hangar_cam.distance * 0.0022).max(0.01);
            self.hangar_cam.target.y =
                (self.hangar_cam.target.y + dy * pan_scale).clamp(-35.0, 20.0);
        } else if resp.dragged_by(egui::PointerButton::Secondary) {
            let delta = resp.drag_delta();
            self.hangar_cam.drag_orbit(delta.x, delta.y);
        }

        // 1. Cached ray-picking + live 3D cursor plane projection BEFORE drag_started_by
        // so root-lift has 0-frame lag!
        let pointer_in_vp = resp.hover_pos().or_else(|| resp.interact_pointer_pos());
        let suppress_resnap = if self.dragging_subtree.is_some() {
            VAB_GRAB_ORIGIN_PX.with(|cell| {
                if let Some(origin) = cell.get() {
                    if let Some(pos) = pointer_in_vp {
                        if pos.distance(origin) < 12.0 {
                            return true;
                        }
                    }
                    cell.set(None);
                }
                false
            })
        } else {
            VAB_GRAB_ORIGIN_PX.with(|cell| cell.set(None));
            false
        };

        if let Some(pos) = pointer_in_vp {
            let held_tag = if self.dragging_subtree.is_some() {
                if suppress_resnap { 3 } else { 2 }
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

                // Project cursor onto vertical VAB plane so held parts/subtrees ALWAYS float under mouse!
                let plane_anchor = glam::Vec3::new(0.0, self.hangar_cam.target.y, 0.0);
                self.cursor_plane_pos = project_ray_to_vab_plane(
                    ray_o,
                    ray_d,
                    self.hangar_cam.eye_position(),
                    plane_anchor,
                );

                if let Some(ref sub) = self.dragging_subtree {
                    self.hovered_uid = None;
                    self.hovered_parked_id = None;
                    self.current_snap = if suppress_resnap {
                        None
                    } else {
                        self.hangar.compute_snap_target_from_ray(
                            &self.catalog,
                            &sub.root_part_id,
                            self.hangar.symmetry_count,
                            self.angle_snap,
                            ray_o,
                            ray_d,
                        )
                    };
                } else if let Some(ref pid) = self.dragging_part_id {
                    self.hovered_uid = None;
                    self.hovered_parked_id = None;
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
                    self.hovered_parked_id = if self.hovered_uid.is_none() {
                        self.hangar
                            .pick_parked_subtree_from_ray(&self.catalog, ray_o, ray_d)
                    } else {
                        None
                    };
                }
                self.vab_pick_cache = Some(pick_key);
            }
        } else {
            self.hovered_uid = None;
            self.hovered_parked_id = None;
            self.current_snap = None;
            self.vab_pick_cache = None;
        }

        if !holding_anything && self.interact_gizmo(ui,rect,resp){return;}

        // LMB drag on the Root Pod smoothly lifts/lowers the entire rocket (free space underneath!)
        // LMB drag on empty VAB air still orbits the camera conveniently!
        let root_uid = self
            .hangar
            .blueprint
            .parts
            .iter()
            .find(|p| p.parent_uid.is_none())
            .map(|p| p.uid);

        if resp.drag_started_by(egui::PointerButton::Primary) && !holding_anything {
            if self.hovered_uid.is_some() && self.hovered_uid == root_uid {
                self.dragging_root_lift = true;
                self.paw_anchor = None;
            }
        }
        if resp.dragged_by(egui::PointerButton::Primary) && !holding_anything {
            if self.dragging_root_lift {
                let dy = -resp.drag_delta().y;
                let lift_scale = (self.hangar_cam.distance * 0.0026).max(0.01);
                self.hangar
                    .move_root_vertical((dy * lift_scale) as f64, &self.catalog);
                self.vab_pick_cache = None;
            } else if self.hovered_uid.is_none() && self.hovered_parked_id.is_none() {
                let delta = resp.drag_delta();
                self.hangar_cam.drag_orbit(delta.x, delta.y);
            }
        }
        if resp.drag_stopped_by(egui::PointerButton::Primary) {
            self.dragging_root_lift = false;
        }

        // Left-click: KSP 1 direct sandbox manipulation!
        if resp.clicked_by(egui::PointerButton::Primary) {
            if let Some(sub) = self.dragging_subtree.take() {
                VAB_GRAB_ORIGIN_PX.with(|cell| cell.set(None));
                if let Some(snap) = self.current_snap.clone() {
                    if self.hangar.place_subtree_at_snap(&sub, &snap, &self.catalog) {
                        self.hangar.reset_held_rotation();
                        self.current_snap = None;
                        self.vab_pick_cache = None;
                        self.audio.trigger(SoundEvent::AttachPart);
                    } else {
                        self.hangar.park_subtree(sub, self.cursor_plane_pos);
                        self.hangar.reset_held_rotation();
                        self.vab_pick_cache = None;
                        self.audio.trigger(SoundEvent::UiClick);
                    }
                } else {
                    // Click in open air -> PARK semi-transparent ghost right where you dropped it!
                    self.hangar.park_subtree(sub, self.cursor_plane_pos);
                    self.hangar.reset_held_rotation();
                    self.current_snap = None;
                    self.vab_pick_cache = None;
                    self.audio.trigger(SoundEvent::UiClick);
                }
            } else if let Some(pid) = self.dragging_part_id.clone() {
                if let Some(snap) = self.current_snap.clone() {
                    self.hangar.attach_at_snap(&pid, &snap, &self.catalog);
                    self.vab_pick_cache = None;
                    self.audio.trigger(SoundEvent::AttachPart);
                    if !shift_held {
                        self.dragging_part_id = None;
                        self.hangar.reset_held_rotation();
                        self.current_snap = None;
                    }
                } else {
                    // Click in open air -> PARK fresh part as floating semi-transparent ghost!
                    self.hangar.park_new_part(
                        &pid,
                        self.hangar.symmetry_count,
                        self.cursor_plane_pos,
                        &self.catalog,
                    );
                    if !shift_held {
                        self.dragging_part_id = None;
                        self.hangar.reset_held_rotation();
                    }
                    self.current_snap = None;
                    self.vab_pick_cache = None;
                    self.audio.trigger(SoundEvent::UiClick);
                }
            } else if let Some(parked_id) = self.hovered_parked_id {
                // Click a floating parked ghost -> pick the entire subassembly right back up!
                if let Some(sub) = self.hangar.unpark_subtree(parked_id) {
                    self.dragging_subtree = Some(sub);
                    self.hovered_parked_id = None;
                    self.paw_anchor = None;
                    self.vab_pick_cache = None;
                    self.audio.trigger(SoundEvent::DetachPart);
                }
            } else if let Some(hit_uid) = self.hovered_uid {
                self.hangar.selected_uid = Some(hit_uid);
                self.paw_anchor = None;
                if Some(hit_uid) != root_uid {
                    // Direct LMB pick-up on any non-root part detaches it + its subtree smoothly!
                    if let Some(sub) = self.hangar.grab_subtree(hit_uid, &self.catalog) {
                        self.dragging_subtree = Some(sub);
                        self.current_snap = None;
                        VAB_GRAB_ORIGIN_PX.with(|cell| cell.set(pointer_in_vp));
                        self.vab_pick_cache = None;
                        self.audio.trigger(SoundEvent::DetachPart);
                    }
                } else {
                    self.toast_message =
                        "Root Pod selected — drag up/down with LMB to lift rocket!".into();
                    self.audio.trigger(SoundEvent::UiClick);
                }
            } else {
                self.paw_anchor = None;
            }
        }

        // Right-click: cancel held part/subtree, delete hovered parked ghost, OR open floating PAW
        if resp.clicked_by(egui::PointerButton::Secondary) {
            if let Some(sub) = self.dragging_subtree.take() {
                VAB_GRAB_ORIGIN_PX.with(|cell| cell.set(None));
                self.hangar.cancel_subtree_grab(sub);
                self.hangar.reset_held_rotation();
                self.current_snap = None;
                self.vab_pick_cache = None;
                self.audio.trigger(SoundEvent::UiClick);
            } else if self.dragging_part_id.is_some() {
                self.dragging_part_id = None;
                self.hangar.reset_held_rotation();
                self.current_snap = None;
                self.vab_pick_cache = None;
                self.audio.trigger(SoundEvent::UiClick);
            } else if let Some(parked_id) = self.hovered_parked_id.take() {
                self.hangar.delete_parked_subtree(parked_id);
                self.paw_anchor = None;
                self.vab_pick_cache = None;
                self.audio.trigger(SoundEvent::DetachPart);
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

    /// Left-clicking within 16 px of the active vessel's orbit line in Map mode places a new
    /// `ManeuverNode` at the exact orbital time of that clicked point and opens the MNV drawer.
    fn try_place_maneuver_node_from_map_click(
        &mut self,
        click_pos: egui::Pos2,
        viewport_rect: Rect,
        map_vp: glam::Mat4,
    ) {
        let focus_id = self.effective_map_focus_id();
        let Some(world) = &mut self.world else { return; };
        if focus_id != world.body_id
            || world.vessel.landed
            || !world.orbit.valid
            || world.orbit_points.is_empty()
        {
            return;
        }
        let body = world.body();
        let (scale_m, _, _, _) = map_scale_for_body(body);
        let mut best: Option<(f32, f64)> = None;
        for pt in &world.orbit_points {
            let p_u = (pt.pos_m / scale_m).as_vec3();
            if let Some(sp) = project_to_screen(map_vp, p_u, viewport_rect) {
                let d = sp.distance(click_pos);
                if d <= 16.0 && best.is_none_or(|(bd, _)| d < bd) {
                    best = Some((d, pt.true_anomaly_rad));
                }
            }
        }
        let Some((_, nu_target)) = best else { return; };

        let elem = world.orbit;
        let dt_to_pt = if !elem.is_hyperbolic && elem.period_s.is_finite() && elem.period_s > 1.0 {
            let e = elem.eccentricity;
            let ea_now = sim_core::orbit::true_to_eccentric_anomaly(elem.true_anomaly_rad, e);
            let ea_tgt = sim_core::orbit::true_to_eccentric_anomaly(nu_target, e);
            let m_now = (ea_now - e * ea_now.sin()).rem_euclid(std::f64::consts::TAU);
            let m_tgt = (ea_tgt - e * ea_tgt.sin()).rem_euclid(std::f64::consts::TAU);
            let mut dm = (m_tgt - m_now).rem_euclid(std::f64::consts::TAU);
            if dm < 1e-4 {
                dm += std::f64::consts::TAU;
            }
            (dm / std::f64::consts::TAU) * elem.period_s
        } else {
            let dnu = (nu_target - elem.true_anomaly_rad).rem_euclid(std::f64::consts::TAU);
            let period_est = (elem.semi_latus_rectum_m.powi(3) / body.mu_m3_s2).sqrt()
                * std::f64::consts::TAU;
            ((dnu / std::f64::consts::TAU) * period_est).clamp(30.0, 3600.0)
        };

        let burn_t = world.mission_time_s + dt_to_pt.max(10.0);
        world.set_maneuver_node(burn_t, 50.0, 0.0, 0.0);
        self.interplanetary_plan = None;
        self.show_maneuver_planner = true;
        self.toast_message = format!("Maneuver Node placed on orbit (T-{:.0}s)", dt_to_pt);
        self.audio.trigger(SoundEvent::UiClick);
    }
}
