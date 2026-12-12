//! Project vessel axes into the viewport. The same geometry drives drawing and picking.
use super::{project_to_screen, OrbitalSimApp};
use crate::hangar::BuildTool;
use egui::{Color32, PointerButton, Pos2, Rect, Stroke, Vec2};
use glam::Vec3;
use sim_core::craft::compute_vessel_local_positions;

struct Handles {
    center: Pos2,
    // Projected vessel axes, screen points per metre.
    basis: [Vec2; 3],
    rotate: bool,
}

impl Handles {
    fn new(app: &OrbitalSimApp, rect: Rect) -> Option<Self> {
        let uid = app.hangar.selected_uid?;
        let pos = compute_vessel_local_positions(&app.hangar.blueprint)
            .get(&uid)?
            .as_vec3();
        let vp = app.hangar_cam.view_proj(rect.aspect_ratio(), 0.1, 400.0).0;
        let center = project_to_screen(vp, pos, rect)?;
        let clip = vp * pos.extend(1.0);
        let basis = [Vec3::X, Vec3::Y, Vec3::Z].map(|a| {
            let v = vp * a.extend(0.0);
            let d = (v * clip.w - clip * v.w) / (clip.w * clip.w);
            Vec2::new(rect.width() * d.x * 0.5, -rect.height() * d.y * 0.5)
        });
        Some(Self {
            center,
            basis,
            rotate: app.hangar.workshop.tool == BuildTool::Rotate,
        })
    }

    fn line(&self, axis: usize) -> Vec<Pos2> {
        if self.rotate {
            let a = self.basis[(axis + 1) % 3];
            let b = self.basis[(axis + 2) % 3];
            let r = (64. + axis as f32 * 6.) / a.length().max(b.length()).max(0.01);
            (0..=64)
                .map(|k| {
                    let angle = std::f32::consts::TAU * k as f32 / 64.;
                    self.center + (a * angle.cos() + b * angle.sin()) * r
                })
                .collect()
        } else {
            let d = self.basis[axis].normalized();
            vec![self.center + d * 12.0, self.center + d * 84.0]
        }
    }

    fn nearest(&self, pos: Pos2) -> Option<(usize, Vec2)> {
        let mut nearest = None;
        let mut distance = 10.0;
        for axis in 0..3 {
            for seg in self.line(axis).windows(2) {
                let v = seg[1] - seg[0];
                if v.length_sq() < 1e-4 {
                    continue;
                }
                let dot = (pos - seg[0]).dot(v) / v.length_sq();
                let d = pos.distance(seg[0] + v * dot.clamp(0.0, 1.0));
                if d < distance {
                    distance = d;
                    nearest = Some((axis, if self.rotate { v } else { self.basis[axis] }));
                }
            }
        }
        nearest
    }

    fn draw(&self, ui: &egui::Ui, highlight: Option<usize>) {
        let painter = ui.painter();
        let dark = Color32::from_black_alpha(170);
        let colors = [
            Color32::from_rgb(255, 111, 102),
            Color32::from_rgb(127, 239, 142),
            Color32::from_rgb(106, 190, 255),
        ];
        for (axis, col) in colors.into_iter().enumerate() {
            let color = if highlight == Some(axis) {
                Color32::WHITE
            } else {
                col
            };
            let points = self.line(axis);
            let p = if self.rotate {
                points[axis * 8 + 9]
            } else {
                points[1]
            };
            painter.add(egui::Shape::line(points.clone(), Stroke::new(5.5_f32, dark)));
            painter.add(egui::Shape::line(points, Stroke::new(2.4_f32, color)));
            painter.circle_filled(p, 9.0, dark);
            painter.circle_stroke(p, 9.0, Stroke::new(1.2_f32, color));
            painter.text(
                p,
                egui::Align2::CENTER_CENTER,
                ["X", "Y", "Z"][axis],
                egui::FontId::monospace(11.0),
                color,
            );
        }
        painter.circle_filled(self.center, 3.8, Color32::WHITE);
    }
}

impl OrbitalSimApp {
    pub(super) fn interact_gizmo(
        &mut self,
        ui: &egui::Ui,
        rect: Rect,
        resp: &egui::Response,
    ) -> bool {
        let tool = self.hangar.workshop.tool;
        if tool == BuildTool::Place {
            return false;
        }
        if self.hangar.workshop.drag.is_some() && ui.input(|i| i.pointer.secondary_clicked()) {
            self.hangar.end_gizmo(true);
            self.vab_pick_cache = None;
            return true;
        }
        if resp.drag_started_by(PointerButton::Primary) && tool != BuildTool::Root {
            if let (Some(handles), Some(uid), Some(start)) = (
                Handles::new(self, rect),
                self.hangar.selected_uid,
                ui.input(|i| i.pointer.press_origin()),
            ) {
                if let Some((axis, vector)) = handles.nearest(start) {
                    self.hangar.begin_gizmo(uid, axis, start, vector);
                    self.paw_anchor = None;
                }
            }
        }
        if self.hangar.workshop.drag.is_some() {
            if let Some(pos) = resp.interact_pointer_pos() {
                let fine = self.hangar.workshop.fine_rotation || ui.input(|i| i.modifiers.shift);
                self.hangar.update_gizmo(pos, self.angle_snap, fine);
                self.vab_pick_cache = None;
            }
            if !ui.input(|i| i.pointer.primary_down()) {
                self.hangar.end_gizmo(false);
            }
            return true;
        }
        if resp.clicked_by(PointerButton::Primary) {
            if let Some(uid) = self.hovered_uid {
                self.paw_anchor = None;
                if tool == BuildTool::Root {
                    if self.hangar.reroot_to_part(uid, &self.catalog) {
                        self.hangar.workshop.tool = BuildTool::Place;
                        self.audio.trigger(sim_audio::SoundEvent::AttachPart);
                    } else {
                        self.audio.trigger(sim_audio::SoundEvent::WarningBeep);
                    }
                    self.toast_message = self.hangar.status_message.clone();
                } else {
                    self.hangar.selected_uid = Some(uid);
                }
                self.vab_pick_cache = None;
            }
            return true;
        }
        if resp.dragged_by(PointerButton::Primary) {
            let d = resp.drag_delta();
            self.hangar_cam.drag_orbit(d.x, d.y);
            return true;
        }
        false
    }

    pub(super) fn paint_gizmo(&self, ui: &egui::Ui, rect: Rect) {
        let tool = self.hangar.workshop.tool;
        if self.dragging_subtree.is_some() || self.dragging_part_id.is_some() {
            if let Some(snap) = &self.current_snap {
                let vp = self.hangar_cam.view_proj(rect.aspect_ratio(), 0.1, 400.0).0;
                let marker = if snap.is_stack_node {
                    self.hangar
                        .open_stack_nodes(&self.catalog)
                        .into_iter()
                        .find(|(uid, m, _)| *uid == snap.parent_uid && *m == snap.attach_mode)
                        .map_or(snap.world_pos, |r| r.2)
                } else {
                    snap.world_pos
                };
                if let Some(screen) = project_to_screen(vp, marker, rect) {
                    ui.painter().circle_stroke(
                        screen,
                        11.0,
                        Stroke::new(4.0_f32, Color32::from_black_alpha(144)),
                    );
                    ui.painter().circle_stroke(
                        screen,
                        11.0,
                        Stroke::new(2.0_f32, Color32::from_rgb(122, 255, 177)),
                    );
                }
            }
            return;
        }
        if tool == BuildTool::Place {
            return;
        }
        let text = if tool == BuildTool::Root {
            "Choose a central part for the new root   ·   Esc to exit".to_owned()
        } else {
            if let Some(handles) = Handles::new(self, rect) {
                let highlight = self
                    .hangar
                    .workshop
                    .drag
                    .as_ref()
                    .map(|d| d.axis)
                    .or_else(|| {
                        ui.input(|i| i.pointer.hover_pos())
                            .and_then(|pos| handles.nearest(pos).map(|h| h.0))
                    });
                handles.draw(ui, highlight);
                if highlight.is_some() {
                    ui.ctx().set_cursor_icon(egui::CursorIcon::Grab);
                }
            }
            if let Some(drag) = &self.hangar.workshop.drag {
                format!(
                    "{}   {:+.2} {}    ·    Esc to cancel",
                    ["X", "Y", "Z"][drag.axis],
                    drag.delta,
                    if tool == BuildTool::Rotate { "°" } else { "m" }
                )
            } else if tool == BuildTool::Move {
                "Select a part   ·   Drag an axis to move   ·   Esc to exit".to_owned()
            } else {
                "Select a part   ·   Drag a ring to rotate   ·   Esc to exit".to_owned()
            }
        };
        let p = rect.center_top() + Vec2::new(-35.0, 27.0);
        ui.painter().rect_filled(
            Rect::from_center_size(p, Vec2::new(394.0, 25.0)),
            5,
            Color32::from_black_alpha(185),
        );
        ui.painter().text(
            p,
            egui::Align2::CENTER_CENTER,
            text,
            egui::FontId::proportional(12.0),
            Color32::WHITE,
        );
    }
}
