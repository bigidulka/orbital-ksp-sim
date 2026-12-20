//! Frame IDs are assigned in App::update. The GL callback issues queries
//! later, and results can arrive after a benchmark stops or a new one starts.
//! Keep CPU measurements even when that frame had no usable GPU sample.
use glow::HasContext;
use std::cell::{Cell, RefCell};
use std::time::Instant;

pub(crate) const PASSES: usize = 5;
pub(super) const SHADOW: usize = 1;
pub(super) const OPAQUE: usize = 2;
pub(super) const TRANSPARENT: usize = 3;
pub(super) const POST: usize = 4;
const RING: usize = 12;
const CAP: usize = 120_000;
type Gpu = [f64; PASSES];

#[derive(Default, Debug, Clone, Copy, PartialEq)]
enum Status {
    #[default]
    NoPaint,
    Pending,
    Unsupported,
    RingFull,
    Overflow,
    Ready {
        us: Gpu,
        delay: u64,
    },
}

#[derive(Clone, Copy)]
struct Event {
    id: u64,
    status: Status,
    cpu_upload: Option<f64>,
}

// GL_TIME_ELAPSED is in ns. Read *all* completed slots, not just the oldest.
// A busy slot is never reused, and no glFinish or blocking result read occurs.
pub(super) struct PassTimers {
    ring: [[Option<glow::Query>; PASSES]; RING],
    pending: Cell<[Option<u64>; RING]>,
    current: Cell<Option<usize>>,
    frame: Cell<u64>,
    latest: Cell<Option<(u64, Gpu)>>,
    events: RefCell<Vec<Event>>,
    upload_start: Cell<Option<Instant>>,
    status: Cell<Status>,
}

impl PassTimers {
    pub(super) unsafe fn new(gl: &glow::Context) -> Self {
        let ver = gl.version();
        let exts = gl.supported_extensions();
        let has_timer_query = (ver.major > 3 || (ver.major == 3 && ver.minor >= 3))
            && !ver.is_embedded
            || exts.contains("GL_ARB_timer_query")
            || exts.contains("GL_EXT_timer_query")
            || exts.contains("GL_EXT_disjoint_timer_query");
        Self {
            ring: std::array::from_fn(|_| {
                std::array::from_fn(|_| {
                    if has_timer_query {
                        gl.create_query().ok()
                    } else {
                        None
                    }
                })
            }),
            pending: Cell::new([None; RING]),
            current: Cell::new(None),
            frame: Cell::new(0),
            latest: Cell::new(None),
            events: RefCell::new(Vec::with_capacity(RING + 1)),
            upload_start: Cell::new(None),
            status: Cell::new(Status::NoPaint),
        }
    }

    pub(super) fn latest(&self) -> Option<(u64, Gpu)> {
        self.latest.get()
    }

    pub(super) fn frame_id(&self) -> u64 {
        self.frame.get()
    }
    pub(super) fn set_frame_id(&self, id: u64) {
        self.frame.set(id);
    }

    unsafe fn poll(&self, gl: &glow::Context) -> Option<usize> {
        let mut free = None;
        let mut pending = self.pending.get();
        let mut exists = false;
        let mut events = self.events.borrow_mut();
        // Non-app callers may never consume the queue.
        if events.len() >= 256 {
            events.clear();
        }
        for (i, slot) in pending.iter_mut().enumerate() {
            let [Some(a), Some(b), Some(c), Some(d), Some(e)] = self.ring[i] else {
                continue;
            };
            exists = true;
            if let Some(id) = *slot {
                let qs = [a, b, c, d, e];
                if !qs
                    .iter()
                    .rev()
                    .all(|&q| gl.get_query_parameter_u32(q, glow::QUERY_RESULT_AVAILABLE) != 0)
                {
                    continue;
                }
                let ns = qs.map(|q| gl.get_query_parameter_u32(q, glow::QUERY_RESULT));
                let status = if ns.contains(&u32::MAX) {
                    Status::Overflow
                } else {
                    let us = ns.map(|v| f64::from(v) / 1000.);
                    if self.latest.get().is_none_or(|(last, _)| id >= last) {
                        self.latest.set(Some((id, us)));
                    }
                    Status::Ready {
                        us,
                        delay: self.frame.get().saturating_sub(id),
                    }
                };
                events.push(Event {
                    id,
                    status,
                    cpu_upload: None,
                });
                *slot = None;
            }
            free.get_or_insert(i);
        }
        self.pending.set(pending);
        self.status.set(if free.is_some() {
            Status::Pending
        } else if exists {
            Status::RingFull
        } else {
            Status::Unsupported
        });
        free
    }

    pub(super) unsafe fn start(&self, gl: &glow::Context) {
        // A callback preparing static meshes enters here before the regular
        // renderer entry point. Direct calls still measure their own uploads.
        if self.upload_start.get().is_some() {
            return;
        }
        let idx = self.poll(gl);
        self.current.set(idx);
        if let Some(i) = idx {
            gl.begin_query(glow::TIME_ELAPSED, self.ring[i][0].unwrap());
        }
        self.upload_start.set(Some(Instant::now()));
    }

    pub(super) unsafe fn next(&self, gl: &glow::Context, pass: usize) {
        if pass == SHADOW {
            self.events.borrow_mut().push(Event {
                id: self.frame.get(),
                status: self.status.get(),
                cpu_upload: self
                    .upload_start
                    .take()
                    .map(|t| t.elapsed().as_secs_f64() * 1e6),
            });
        }
        let Some(i) = self.current.get() else { return };
        gl.end_query(glow::TIME_ELAPSED);
        if pass == PASSES {
            self.current.set(None);
            let mut pending = self.pending.get();
            pending[i] = Some(self.frame.get());
            self.pending.set(pending);
        } else {
            gl.begin_query(glow::TIME_ELAPSED, self.ring[i][pass].unwrap());
        }
    }

    pub(super) unsafe fn destroy(&self, gl: &glow::Context) {
        for &q in self.ring.iter().flatten().flatten() {
            gl.delete_query(q);
        }
    }
}

#[derive(Default)]
struct Frame {
    wall_ms: f64,
    cpu: [f64; 3], // physics, preparation, UI
    upload: Option<f64>,
    gpu: Status,
    quality: u8,
    scale: f32,
    batches: usize,
    triangles: usize,
}

#[derive(Default)]
pub(crate) struct FrameStats {
    id: u64,
    first: u64,
    recording: bool,
    rows: Vec<Frame>,
    capped: usize,
}

impl FrameStats {
    pub(crate) fn start(&mut self) {
        self.rows.clear();
        self.first = self.id;
        self.capped = 0;
        self.recording = true;
    }

    pub(crate) fn stop(&mut self) {
        // The GL callback for self.id hasn't run yet. The last complete
        // wall interval ended at the beginning of this update.
        self.recording = false;
    }

    pub(crate) fn id(&self) -> u64 {
        self.id
    }

    pub(crate) fn close_previous(
        &mut self,
        dt: f64,
        cpu: [f64; 3],
        level: u8,
        scale: f32,
        batches: usize,
        triangles: usize,
    ) {
        if self.recording {
            if self.rows.len() < CAP {
                self.rows.push(Frame {
                    wall_ms: dt * 1000.,
                    cpu,
                    quality: level,
                    scale,
                    batches,
                    triangles,
                    ..Frame::default()
                });
            } else {
                self.capped += 1;
            }
        }
        self.id += 1;
    }

    fn accept(&mut self, e: Event) {
        let Some(offset) = e.id.checked_sub(self.first) else {
            return;
        };
        let Some(row) = self.rows.get_mut(offset as usize) else {
            return;
        };
        if let Some(cpu) = e.cpu_upload {
            row.upload = Some(cpu);
        }
        row.gpu = e.status;
    }

    pub(crate) fn collect(&mut self, renderer: &super::GlSceneRenderer) -> f64 {
        let mut upload = 0.;
        for event in renderer.timers.events.borrow_mut().drain(..) {
            if let Some(t) = event.cpu_upload {
                upload = t;
            }
            self.accept(event);
        }
        upload
    }

    pub(crate) fn report(&self, level: u8, scale: f32) -> String {
        use std::fmt::Write;
        let n = self.rows.len();
        let mut wall: Vec<f64> = self.rows.iter().map(|r| r.wall_ms).collect();
        wall.sort_by(f64::total_cmp);
        let rate = |v: &[f64]| 1000. * v.len() as f64 / v.iter().sum::<f64>().max(0.001);
        let low = rate(&wall[n - n.div_ceil(100)..]);
        let mut metrics = String::new();
        let mut samples = Vec::with_capacity(n);
        let mut dist = |name: &str, values: &mut dyn Iterator<Item = f64>| {
            samples.clear();
            samples.extend(values.into_iter().filter(|x| x.is_finite()));
            samples.sort_by(f64::total_cmp);
            let [p50, p95, p99] = percentiles(&samples);
            if !metrics.is_empty() {
                metrics.push(',');
            }
            let count = samples.len();
            write!(metrics, r#""{name}":{{"n":{count},"missing":{},"p50":{p50:.3},"p95":{p95:.3},"p99":{p99:.3}}}"#, n-count).unwrap();
            p50
        };
        let cpu = ["physics_us", "prepare_us", "ui_us"];
        let mut medians = [0.; 3];
        for (i, name) in cpu.iter().enumerate() {
            medians[i] = dist(name, &mut self.rows.iter().map(|r| r.cpu[i]));
        }
        dist(
            "cpu_upload_us",
            &mut self.rows.iter().filter_map(|r| r.upload),
        );
        dist(
            "quality_level",
            &mut self.rows.iter().map(|r| f64::from(r.quality)),
        );
        dist("scale", &mut self.rows.iter().map(|r| f64::from(r.scale)));
        let tris = dist(
            "terrain_triangles",
            &mut self.rows.iter().map(|r| r.triangles as f64),
        );
        let batches = dist("batches", &mut self.rows.iter().map(|r| r.batches as f64));
        let ready = || {
            self.rows.iter().filter_map(|r| match r.gpu {
                Status::Ready { us, delay } => Some((us, delay)),
                _ => None,
            })
        };
        for (i, name) in [
            "gpu_upload_us",
            "gpu_shadow_us",
            "gpu_opaque_us",
            "gpu_transparent_us",
            "gpu_post_us",
        ]
        .iter()
        .enumerate()
        {
            dist(name, &mut ready().map(|(us, _)| us[i]));
        }
        dist("gpu_total_us", &mut ready().map(|(us, _)| us.iter().sum()));
        dist("gpu_delay_frames", &mut ready().map(|(_, d)| d as f64));
        let mut legacy = [0.; 3];
        for (i, name) in ["upload_shadow_us", "scene_gpu_us", "post_us"]
            .iter()
            .enumerate()
        {
            legacy[i] = dist(name, &mut ready().map(|(u, _)| grouped(u)[i]));
        }
        let [p50, p95, p99] = percentiles(&wall);
        let count = |s| self.rows.iter().filter(|r| r.gpu == s).count();
        let last = (n > 0)
            .then(|| (self.first + n as u64 - 1).to_string())
            .unwrap_or("null".into());
        let first = if n > 0 {
            self.first.to_string()
        } else {
            "null".into()
        };
        // Top-level legacy CPU/GPU figures are now medians of this exact
        // window. Scale and quality retain their live values for ctl clients.
        format!(
            concat!(
                r#"{{"ok":true,"frames":{},"fps":{:.2},"low1":{:.2},"p50_ms":{:.3},"p95_ms":{:.3},"p99_ms":{:.3},"max_ms":{:.3},"slow33":{},"slow50":{},"#,
                r#""scale":{},"quality_level":{},"sim_us":{:.2},"terrain_triangles":{:.0},"batches":{:.0},"gpu_us":[{:.1},{:.1},{:.1}],"ui_us":{:.2},"scene_us":{:.2},"#,
                r#""window":{{"first_frame":{},"last_frame":{},"recording":{},"excluded_over_cap":{}}},"#,
                r#""gpu":{{"samples":{},"late_over_2_frames":{},"pending":{},"no_paint":{},"ring_full":{},"unavailable":{},"overflow":{}}},"metrics":{{{}}}}}"#
            ),
            n,
            rate(&wall),
            low,
            p50,
            p95,
            p99,
            wall.last().copied().unwrap_or(0.),
            wall.iter().filter(|x| **x > 33.).count(),
            wall.iter().filter(|x| **x > 50.).count(),
            scale,
            level,
            medians[0],
            tris,
            batches,
            legacy[0],
            legacy[1],
            legacy[2],
            medians[2],
            medians[1],
            first,
            last,
            self.recording,
            self.capped,
            ready().count(),
            ready().filter(|(_, delay)| *delay > 2).count(),
            count(Status::Pending),
            count(Status::NoPaint),
            count(Status::RingFull),
            count(Status::Unsupported),
            count(Status::Overflow),
            metrics
        )
    }
}

fn percentiles(sorted: &[f64]) -> [f64; 3] {
    [50, 95, 99].map(|p| {
        sorted
            .get((sorted.len() * p).div_ceil(100).saturating_sub(1))
            .copied()
            .unwrap_or(0.)
    })
}

pub(super) fn grouped(us: Gpu) -> [f64; 3] {
    [us[0] + us[1], us[2] + us[3], us[4]]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn update(s: &mut FrameStats, ms: f64) {
        s.close_previous(ms / 1000., [ms, ms * 2., ms * 3.], 0, 1., 12, 100);
    }
    fn result(id: u64, us: f64, delay: u64) -> Event {
        Event {
            id,
            status: Status::Ready {
                us: [us; PASSES],
                delay,
            },
            cpu_upload: None,
        }
    }

    #[test]
    fn stopped_window_accepts_late_answers_but_restart_excludes_previous_ids() {
        let mut s = FrameStats::default();
        update(&mut s, 9.);
        s.start();
        update(&mut s, 15.);
        update(&mut s, 25.);
        s.stop();
        update(&mut s, 99.);
        s.accept(result(1, 200., 4));
        s.accept(Event {
            id: 2,
            status: Status::RingFull,
            cpu_upload: Some(12.),
        });
        let report = s.report(0, 1.);
        assert!(report.contains(r#""first_frame":1,"last_frame":2"#));
        assert!(report.contains(
            r#""samples":1,"late_over_2_frames":1,"pending":0,"no_paint":0,"ring_full":1"#
        ));
        s.start();
        update(&mut s, 3.);
        s.accept(result(2, 2000., 5));
        s.accept(Event {
            id: 4,
            status: Status::Pending,
            cpu_upload: Some(9.),
        });
        assert!(s
            .report(0, 1.)
            .contains(r#""samples":0,"late_over_2_frames":0,"pending":1"#));
        s.accept(result(4, 33., 2));
        let report = s.report(0, 1.);
        assert!(report.contains(r#""gpu_post_us":{"n":1,"missing":0,"p50":33.000"#));
        assert!(report.contains(r#""physics_us":{"n":1,"missing":0,"p50":3.000"#));
    }

    #[test]
    fn scene_order_does_not_change_percentiles_or_count() {
        let run = |reverse: bool| {
            let mut s = FrameStats::default();
            s.start();
            for id in 0..100 {
                let heavy = if reverse { id >= 60 } else { id < 40 };
                let ms = if heavy { 12. } else { 2. };
                update(&mut s, ms);
                s.accept(result(id, ms * 100., 1));
            }
            s.stop();
            s.report(0, 1.)
        };
        let a = run(false);
        let b = run(true);
        assert!(a.contains(
            r#""gpu_opaque_us":{"n":100,"missing":0,"p50":200.000,"p95":1200.000,"p99":1200.000"#
        ));
        assert_eq!(a, b);
    }

    #[test]
    fn missing_paint_is_not_zero_gpu_time() {
        let mut s = FrameStats::default();
        s.start();
        update(&mut s, 4.);
        update(&mut s, 8.);
        s.accept(result(1, 200., 1));
        let r = s.report(0, 1.);
        assert!(r.contains(r#""no_paint":1"#));
        assert!(r.contains(r#""gpu_shadow_us":{"n":1,"missing":1,"p50":200.000"#));
    }
}
