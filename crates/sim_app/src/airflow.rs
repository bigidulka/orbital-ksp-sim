//! Wind-space silhouette and surface flow. Coordinates are metres, relative to the active COM.
//! The skin uses the actual triangle mesh. For the larger shock and wake we follow the
//! convex boundary of each individual component as seen by the incoming air.
use super::{
    get_or_build_scaled_part_mesh, Mat4, MeshVertex, PartDef, PartInstanceGpu, RuntimePart,
    SceneGeometry, SoftParticle, Vec3, TAU,
};
use crate::{
    fx_solver::{mach_cone_half_angle_rad, StatefulFxSolver},
    particles_gfx::PARTICLE_KIND_MACH_VAPOR,
};
use glam::Vec2;

fn ramp(a: f32, b: f32, v: f32) -> f32 {
    let x = ((v - a) / (b - a)).clamp(0., 1.);
    x * x * (3. - 2. * x)
}

// An inexpensive cache of outer vertices, independent of attitude and the current wind.
// Retain the actual farthest vertex in each cell of a cube around the mesh.
pub(super) fn surface_points(vertices: &[MeshVertex]) -> Vec<Vec3> {
    let (mut lo, mut hi) = (Vec3::splat(f32::MAX), Vec3::splat(f32::MIN));
    for v in vertices {
        let p = Vec3::from_array(v.pos);
        lo = lo.min(p);
        hi = hi.max(p);
    }
    let center = (hi + lo) * 0.5;
    let scale = (hi - lo).max(Vec3::splat(1e-4)).recip();
    const N: usize = 6;
    let mut bins = [(0f32, Vec3::ZERO); 6 * N * N];
    for v in vertices {
        let p = Vec3::from_array(v.pos);
        let u = (p - center) * scale;
        let a = u.abs();
        let i = if a.x >= a.y && a.x >= a.z {
            0
        } else if a.y >= a.z {
            1
        } else {
            2
        };
        if a[i] < 1e-5 {
            continue;
        }
        let cell = |j| (((0.5 + 0.5 * u[j] / a[i]) * N as f32) as usize).min(N - 1);
        let k = (i * 2 + (u[i] > 0.) as usize) * N * N + cell((i + 1) % 3) * N + cell((i + 2) % 3);
        if u.length_squared() > bins[k].0 {
            bins[k] = (u.length_squared(), p);
        }
    }
    bins.into_iter()
        .filter(|(r, _)| *r > 0.)
        .map(|(_, p)| p)
        .collect()
}

#[derive(Clone, Copy)]
struct Point {
    xy: Vec2,
    z: f32,
}
impl Point {
    fn lerp(self, b: Self, t: f32) -> Self {
        Self {
            xy: self.xy.lerp(b.xy, t),
            z: self.z + (b.z - self.z) * t,
        }
    }
}
struct Hull {
    ring: Vec<Point>,
    nose: Point,
    mid: Vec2,
    bound: f32,
    r: f32,
    exposure: f32,
    burn: f32,
    phase: f32,
    center: Vec3,
    extent: f32,
}

impl Hull {
    fn project(
        mut points: Vec<Point>,
        exposure: f32,
        burn: f32,
        phase: f32,
        center: Vec3,
        r: f32,
    ) -> Option<Self> {
        if points.len() < 3 {
            return None;
        }
        let mut nose = points[0];
        let mut aft = nose.z;
        for &p in &points {
            if p.z > nose.z {
                nose = p;
            }
            aft = aft.min(p.z);
        }
        // Average the stagnation patch. The leading vertex of a flat shield alone
        // would jump around its rim with even tiny angular perturbations.
        let mut sum = Vec2::ZERO;
        let mut weight = 0.;
        for p in &points {
            let w = (1. - (nose.z - p.z) / (0.24 * r)).clamp(0., 1.).powi(2);
            sum += p.xy * w;
            weight += w;
        }
        nose.xy = sum / weight.max(1.);
        points.sort_unstable_by(|a, b| {
            a.xy.x
                .total_cmp(&b.xy.x)
                .then(a.xy.y.total_cmp(&b.xy.y))
                .then(b.z.total_cmp(&a.z))
        });
        points.dedup_by(|a, b| a.xy == b.xy);
        let mut ring: Vec<Point> = Vec::with_capacity(48);
        for rev in [false, true] {
            let base = ring.len();
            for i in 0..points.len() {
                let p = points[if rev { points.len() - 1 - i } else { i }];
                while ring.len() > base + 1 {
                    let n = ring.len();
                    let a = ring[n - 2].xy;
                    if (ring[n - 1].xy - a).perp_dot(p.xy - a) > 1e-7 {
                        break;
                    }
                    ring.pop();
                }
                ring.push(p);
            }
            ring.pop();
        }
        if ring.len() < 3 {
            return None;
        }
        let mid = ring.iter().map(|p| p.xy).sum::<Vec2>() / ring.len() as f32;
        let bound = ring.iter().map(|p| p.xy.distance(mid)).fold(0., f32::max);
        Some(Self {
            ring,
            mid,
            bound,
            nose,
            r,
            exposure,
            burn,
            phase,
            center,
            extent: nose.z - aft,
        })
    }
    // A test ray through the projected polygon. The nearest edge supplies a
    // deflection normal. Interpolating depth along that edge keeps broadside flight asymmetric.
    fn coverage(&self, p: Point) -> Option<(Vec2, f32, f32)> {
        if self.mid.distance_squared(p.xy) > (self.bound + self.r * 0.15).powi(2) {
            return None;
        }
        let mut nearest = f32::MAX;
        let mut normal = Vec2::ZERO;
        let mut front = self.nose.z;
        let mut a = *self.ring.last()?;
        for &b in &self.ring {
            let d = b.xy - a.xy;
            let out = Vec2::new(d.y, -d.x).normalize_or_zero();
            let gap = (a.xy - p.xy).dot(out);
            if gap < -0.15 * self.r {
                return None;
            }
            if gap < nearest {
                nearest = gap;
                normal = out;
                let edge = a.lerp(
                    b,
                    ((p.xy - a.xy).dot(d) / d.length_squared().max(1e-9)).clamp(0., 1.),
                );
                let f = (gap / self.r).clamp(0., 1.);
                front = edge.z + (self.nose.z - edge.z) * f.sqrt();
            }
            a = b;
        }
        Some((normal, nearest, front))
    }
}

pub(super) struct Flow {
    air: Vec3,
    u: Vec3,
    v: Vec3,
    spin: Vec3,
    lag: Vec3,
    t: f32,
    vapor_cycle: f32,
    mach: f32,
    pressure: f32,
    heat: f32,
    vapor: f32,
    shock: f32,
    gas: Vec3,
    hulls: Vec<Hull>,
    unsampled: bool,
}
impl Flow {
    pub(super) fn new(
        world: &super::SimWorld,
        air: Vec3,
        spin: Vec3,
        lag: Vec3,
        heat: f32,
        gas: [f32; 3],
    ) -> Self {
        let w = air.normalize_or(Vec3::Y);
        let u = w.any_orthonormal_vector();
        let v = w.cross(u);
        let mach = world.aero_state.mach as f32;
        let rho = world.last_atmo.density_kg_m3 as f32;
        let humidity = world
            .body()
            .atmosphere
            .as_ref()
            .map_or(0., |a| a.humidity as f32);
        let pressure = ramp(500., 18000., world.aero_state.dynamic_pressure_pa as f32);
        let vapor = humidity
            * ramp(0.03, 0.65, rho)
            * pressure
            * ramp(0.76, 0.97, mach)
            * (1. - ramp(1.05, 1.42, mach));
        let shock = pressure * ramp(1.0, 1.10, mach) * (1. - ramp(3.2, 4.5, mach));
        Self {
            air,
            u,
            v,
            spin,
            lag,
            t: crate::renderer::oscillator_time(world.mission_time_s),
            vapor_cycle: (world.mission_time_s * 2.4).rem_euclid(1.) as f32,
            mach,
            pressure,
            heat,
            vapor,
            shock,
            gas: Vec3::from_array(gas),
            hulls: Vec::new(),
            unsampled: world.vessel.parts.iter().all(|p| p.windward_exposure == 0.),
        }
    }
    pub(super) fn active(&self) -> bool {
        self.heat.max(self.vapor).max(self.shock) > 0.001 && self.air.length_squared() > 1.
    }
    fn wind(&self, p: Vec3) -> Point {
        Point {
            xy: Vec2::new(p.dot(self.u), p.dot(self.v)),
            z: p.dot(self.u.cross(self.v)),
        }
    }
    fn lift(&self, p: Vec2) -> Vec3 {
        self.u * p.x + self.v * p.y
    }
    pub(super) fn part(
        &mut self,
        part: &RuntimePart,
        def: &PartDef,
        rev: u64,
        k: usize,
        m: Mat4,
        instance: &mut PartInstanceGpu,
    ) {
        let r = (part.dimensions(def).max_radius() as f32).clamp(0.06, 9.);
        // V1 and early V2 saves only stored the group mean. Use it until
        // the first physics tick fills all per-copy channels.
        let exposure = if !part.windward_exposure.is_finite() {
            0.
        } else if part.windward_exposure > 0. && part.flow_exposure == [0.; 8] {
            part.windward_exposure.clamp(0., 1.)
        } else if self.unsampled {
            1.
        } else {
            part.flow_exposure
                .get(k)
                .copied()
                .unwrap_or(part.windward_exposure)
                .clamp(0., 1.)
        };
        let rate = if part.flow_ablation == [0.; 8] {
            part.ablation_rate_kg_s / part.symmetry_count.max(1) as f32
        } else {
            part.flow_ablation.get(k).copied().unwrap_or(0.)
        };
        let burn = if rate.is_finite() {
            rate.clamp(0., 1.).sqrt()
        } else {
            0.
        };
        let exposure = if exposure.is_finite() { exposure } else { 0. };
        // Negative red tags only *active* atmospheric instances. Preserve the existing
        // thermal alpha and the 80-byte layout shared with the shadow and solid passes.
        if self.heat > 0. {
            let thermal = (instance.tint_rgba[3] + self.heat * exposure * 0.22).clamp(0., 1.);
            instance.tint_rgba = [-1. - exposure, r, burn, thermal];
        }
        if exposure < 0.001 {
            return;
        }
        let mesh = get_or_build_scaled_part_mesh(
            def,
            rev,
            part.radius_scale as f32,
            part.height_scale as f32,
        );
        let outer = mesh
            .flow_points
            .get_or_init(|| surface_points(&mesh.vertices));
        let points = outer
            .iter()
            .map(|p| self.wind(m.transform_point3(*p)))
            .collect();
        if let Some(h) = Hull::project(
            points,
            exposure,
            burn,
            (part.uid % 193) as f32 * 2.39 + k as f32 * 1.72,
            m.w_axis.truncate(),
            r,
        ) {
            self.hulls.push(h);
        }
    }
    pub(super) fn accessory(&mut self, verts: &[MeshVertex], wings: bool) {
        if verts.is_empty() || !self.active() {
            return;
        }
        for section in verts.chunks(if wings {
            (verts.len() / 2).max(1)
        } else {
            verts.len()
        }) {
            let p = surface_points(section);
            if p.is_empty() {
                continue;
            }
            let center = p.iter().copied().sum::<Vec3>() / p.len() as f32;
            let r = p.iter().map(|v| v.distance(center)).fold(0., f32::max)
                * (if wings { 0.20 } else { 0.60 });
            if let Some(h) = Hull::project(
                p.iter().map(|v| self.wind(*v)).collect(),
                1.,
                0.,
                1.27,
                center,
                r.max(0.08),
            ) {
                self.hulls.push(h);
            }
        }
    }
    pub(super) fn draw(
        &self,
        geo: &mut SceneGeometry,
        solver: Option<&mut StatefulFxSolver>,
        dt: f32,
    ) {
        let mut solver = solver;
        let wind = self.u.cross(self.v);
        let speed = self.air.length().max(1.);
        let (sin_mu, cos_mu) = mach_cone_half_angle_rad(self.mach).sin_cos();
        let budget = (256 / self.hulls.len().max(1)).clamp(8, 56);
        // Expensive far wakes are budgeted separately from contact heating on the GPU.
        let mut priority: Vec<_> = self.hulls.iter().enumerate().collect();
        priority.sort_unstable_by(|(_, a), (_, b)| {
            (b.exposure * b.bound).total_cmp(&(a.exposure * a.bound))
        });
        priority.truncate(48);
        for &(idx, h) in &priority {
            let w = (self.air + self.spin.cross(h.center)).normalize_or(wind);
            let r = h.r;
            let mut per = 0.;
            let first = *h.ring.last().unwrap();
            let mut prev = first;
            for p in &h.ring {
                per += prev.xy.distance(p.xy);
                prev = *p;
            }
            let n = budget.min((per * 14.).ceil() as usize).max(8);
            let near: Vec<&Hull> = priority
                .iter()
                .filter(|(j, other)| {
                    *j != idx && h.mid.distance(other.mid) < h.bound + other.bound + 2. * r
                })
                .map(|p| p.1)
                .collect();
            let mut seg = 0;
            let mut a = first;
            let mut b = h.ring[0];
            let mut s = 0.;
            let mut streams = Vec::with_capacity(n + 1);
            let mut sparks = Vec::new();
            for j in 0..n {
                let target = per * j as f32 / n as f32;
                while s + a.xy.distance(b.xy) < target && seg + 1 < h.ring.len() {
                    s += a.xy.distance(b.xy);
                    a = b;
                    seg += 1;
                    b = h.ring[seg];
                }
                let p = a.lerp(
                    b,
                    ((target - s) / a.xy.distance(b.xy).max(1e-6)).clamp(0., 1.),
                );
                let side = (p.xy - h.mid).normalize_or(Vec2::X);
                let tangent = (b.xy - a.xy).normalize_or(Vec2::Y);
                let out = (side + Vec2::new(tangent.y, -tangent.x)).normalize_or(side);
                let rad = self.lift(out);
                let theta = TAU * j as f32 / n as f32;
                let seed = h.phase + theta;
                let mut visibility = h.exposure.sqrt();
                let mut bend = Vec2::ZERO;
                let mut penetration = 0f32;
                // A protruding shoulder can see the wind even on a partly masked component.
                // Probe just inside the edge to distinguish this from a buried joint.
                for &other in &near {
                    if let Some((norm, gap, z)) = other.coverage(Point {
                        xy: p.xy - out * r * 0.055,
                        z: p.z,
                    }) {
                        if z > p.z + 0.01 {
                            visibility *= 1. - ramp(-0.035 * r, 0.07 * r, gap);
                        } else if gap > penetration && p.z - z < 9. * r {
                            penetration = gap;
                            bend = norm * (gap + 0.10 * r).min(1.7 * r);
                        }
                    }
                }
                let shoulder = self.lift(p.xy) + wind * p.z;
                let standoff =
                    (0.143 * (3.24 / self.mach.powi(2).max(2.25)).exp()).clamp(0.14, 0.48) * r;
                let strength =
                    self.heat * visibility * (0.65 + 0.25 * self.pressure + 0.16 * h.burn);
                let mass_flow = (0.75 + 0.25 * self.pressure) * (1. + 0.18 * h.burn);
                let phase = seed * 5. - self.t * 11.;
                let rim = shoulder + rad * standoff * 0.75;
                if h.burn > 0. && visibility > 0.18 {
                    sparks.push((shoulder + rad * r * 0.03, rad));
                }
                let vapour = self.vapor * visibility;
                if vapour > 0.012 {
                    let age = (seed * 1.73 + self.vapor_cycle).rem_euclid(1.);
                    let l = r * (0.12 + age * (1.4 + 0.3 * phase.sin()));
                    let pos = shoulder + (rad * sin_mu - w * cos_mu) * l - w * r * 0.25 * age;
                    let opacity = vapour
                        * (0.8 + 0.16 * phase.sin())
                        * (1. - age * age)
                        * ramp(0., 0.16, age);
                    geo.particles.push(SoftParticle {
                        pos: pos.to_array(),
                        radius: (r * (0.62 + 0.94 * age)).clamp(0.10, 3.8),
                        color: [0.94, 0.98, 1.02, opacity],
                        glow_color: [0.10 * vapour, 0.12 * vapour, 0.14 * vapour, seed + age],
                        params: [300. + seed * 5., age, 1., PARTICLE_KIND_MACH_VAPOR],
                    });
                }
                // Position over lifetime of the shear layer. Old parcels inherit the
                // earlier relative velocity and peel off when the craft rotates.
                let mut track = Vec::with_capacity(19);
                let vertex = |pos: Vec3, c: Vec3, u: f32| MeshVertex {
                    pos: pos.to_array(),
                    normal: [theta, u, self.t * 11. + h.phase],
                    color: [c.x, c.y, c.z, -1.],
                };
                if self.heat > 0.001 {
                    let front = self.lift(h.nose.xy) + wind * h.nose.z;
                    let core = self.gas.lerp(Vec3::new(1.4, 1.17, 0.94), 0.60);
                    for f in [0.0, 0.40, 0.74, 0.94] {
                        let pos = front.lerp(shoulder, f)
                            + wind * standoff * (1. - f.powi(4))
                            + rad * standoff * f * 0.75;
                        track.push(vertex(
                            pos,
                            core * strength * (0.12 + 0.45 * f * f),
                            f * 0.11,
                        ));
                    }
                    let length =
                        (r * (3.2 + 6.6 * self.heat) + 0.26 * h.extent).min(19.) * mass_flow;
                    let travel = (length / (speed * 0.075)).min(0.21);
                    let slip = self.spin.cross(shoulder - h.center);
                    for l in 0..=14 {
                        let f = (l as f32 / 14.).powf(1.35);
                        let ph = 11. * f - self.t * 9. + seed * 4.;
                        let mixing = (0.5
                            + 0.5 * (ph + 1.4 * (seed * 3. + 4. * f - self.t * 6.).cos()).sin())
                        .clamp(0., 1.);
                        let gas_dir = w.lerp(self.lag, f * 0.62).normalize_or(w);
                        let spread = r
                            * ((0.43 + 0.33 * self.heat) * (1. - (-6.0 * f).exp())
                                + (mixing - 0.4) * 0.43 * f
                                - 0.47 * f * f);
                        let pos = rim - gas_dir * (f * length)
                            + rad * spread
                            + self.lift(bend) * ramp(0., 0.48, f)
                            - slip.clamp_length_max(12.) * (f * travel)
                            + w.cross(rad) * (r * 0.22 * f * ph.cos());
                        let excess = (1. - f).powf(1.85) * (0.34 + 0.66 * mixing);
                        let col = core
                            .lerp(self.gas * Vec3::new(1.24, 0.62, 0.34), ramp(0., 0.36, f))
                            * strength
                            * excess;
                        track.push(vertex(pos, col, 0.11 + f));
                    }
                } else if self.shock > 0. {
                    let color = Vec3::new(0.52, 0.76, 1.)
                        * visibility
                        * self.shock
                        * (0.04 + 0.2 * self.vapor);
                    for f in [0., 0.12, 0.48, 1.] {
                        let l = r * f * (2.45 + 0.17 * phase.sin());
                        track.push(vertex(
                            shoulder + rad * (r * 0.03) + (rad * sin_mu - w * cos_mu) * l,
                            color * (1. - f).powi(2),
                            f,
                        ));
                    }
                }
                streams.push(track);
            }
            if let Some(fx) = solver.as_deref_mut().filter(|_| dt > 0. && h.burn > 0.) {
                fx.emit_surface_sparks(&sparks, h.burn * h.burn, self.air, dt);
            }
            // Join adjacent trajectories. The angular texture coordinate is unwrapped at the seam.
            for j in 0..n {
                let line = &streams[j];
                let next = &streams[(j + 1) % n];
                for k in 1..line.len() {
                    let mut b = next[k - 1];
                    let mut d = next[k];
                    if j + 1 == n {
                        b.normal[0] = TAU;
                        d.normal[0] = TAU;
                    }
                    geo.additive_vertices.extend_from_slice(&[
                        line[k - 1],
                        line[k],
                        b,
                        b,
                        line[k],
                        d,
                    ]);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::{build_flight_scene, OrbitCamera, SimWorld};
    use super::*;
    use sim_data::GameCatalog;
    use std::{path::Path, sync::Arc};
    fn flight(humidity: f64) -> SimWorld {
        let mut cat =
            GameCatalog::load_from_dir(Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data"))
                .unwrap();
        Arc::get_mut(&mut cat)
            .unwrap()
            .bodies
            .get_mut("terran")
            .unwrap()
            .atmosphere
            .as_mut()
            .unwrap()
            .humidity = humidity;
        let mut world =
            SimWorld::new_on_launchpad(cat.clone(), &cat.vessels["orbital_starter"]).unwrap();
        world.last_atmo.density_kg_m3 = 0.85;
        world.aero_state.mach = 1.0;
        world.aero_state.dynamic_pressure_pa = 22000.;
        world.vessel.vel += glam::DVec3::new(0., -340., 0.);
        world
    }
    fn scene(w: &SimWorld, t: f32) -> SceneGeometry {
        build_flight_scene(w, &OrbitCamera::flight_default(), 1.6, t)
    }
    #[test]
    fn humidity_zero_suppresses_condensation_on_actual_mesh() {
        let count = |g: &SceneGeometry| {
            g.particles
                .iter()
                .filter(|p| p.params[3] == PARTICLE_KIND_MACH_VAPOR)
                .count()
        };
        assert_eq!(count(&scene(&flight(0.), 1.)), 0);
        let mut w = flight(0.72);
        assert!(count(&scene(&w, 1.)) > 0);
        w.aero_state.dynamic_pressure_pa = 0.;
        assert_eq!(count(&scene(&w, 1.)), 0);
    }
    #[test]
    fn mach_two_streamlines_depart_real_contour_at_thirty_degrees() {
        let mut w = flight(0.72);
        w.aero_state.mach = 2.;
        let mut f = Flow::new(&w, Vec3::Y * 680., Vec3::ZERO, Vec3::Y, 0., [1.; 3]);
        let mut inst = PartInstanceGpu::from_mat4(Mat4::IDENTITY);
        let p = &w.vessel.parts[0];
        f.part(
            p,
            w.catalog.part(&p.part_id).unwrap(),
            1,
            0,
            Mat4::IDENTITY,
            &mut inst,
        );
        let mut g = SceneGeometry::default();
        f.draw(&mut g, None, 0.);
        assert!(!g.additive_vertices.is_empty());
        for strip in g.additive_vertices.chunks_exact(18) {
            let v = Vec3::from_array(strip[1].pos) - Vec3::from_array(strip[0].pos);
            let angle = v.x.hypot(v.z).atan2(-v.y).to_degrees();
            assert!((angle - 30.).abs() < 0.05, "{angle}");
        }
    }
    #[test]
    fn wake_obeys_simulation_clock_wind_rotation_and_vacuum() {
        let mut w = flight(0.72);
        w.aero_state.heat_flux_w_m2 = 180000.;
        w.aero_state.mach = 6.2;
        let a = scene(&w, 1.);
        let lines = |g: &SceneGeometry| {
            g.additive_vertices
                .iter()
                .filter(|v| v.color[3] < 0.)
                .map(|v| v.pos)
                .collect::<Vec<_>>()
        };
        let start = lines(&a);
        assert!(start.len() > 300 && start.iter().flatten().all(|v| v.is_finite()));
        assert_eq!(start, lines(&scene(&w, 20.)), "pause must freeze the gas");
        w.vessel.ang_vel = glam::DVec3::new(0.5, 0.2, 0.3);
        assert_ne!(start, lines(&scene(&w, 1.)));
        w.vessel.ang_vel = glam::DVec3::ZERO;
        w.mission_time_s += 0.12;
        assert_ne!(start, lines(&scene(&w, 1.)));
        w.physics.wind = true;
        let b = scene(&w, 1.);
        assert!(
            a.plasma_params
                .airflow_dir
                .distance(b.plasma_params.airflow_dir)
                > 1e-4
        );
        w.last_atmo.density_kg_m3 = 0.;
        let vacuum = scene(&w, 1.);
        assert_eq!(vacuum.plasma_params.intensity, 0.);
        assert!(lines(&vacuum).is_empty());
    }
    #[test]
    fn nonfinite_delta_cannot_poison_subsequent_wakes() {
        let mut w = flight(0.72);
        w.aero_state.mach = 6.;
        w.aero_state.heat_flux_w_m2 = 184000.;
        let mut solver = StatefulFxSolver::new();
        let mut g = SceneGeometry::default();
        for dt in [0.02, f32::NAN, 0.02] {
            super::super::build_flight_scene_with_fx_into(
                &w,
                &OrbitCamera::flight_default(),
                1.6,
                1.,
                Some(&mut solver),
                dt,
                &mut g,
            );
            assert!(!g.additive_vertices.is_empty());
            assert!(g.additive_vertices.iter().all(|v| v
                .pos
                .iter()
                .chain(&v.normal)
                .chain(&v.color)
                .all(|x| x.is_finite())));
        }
    }
    #[test]
    fn hidden_copies_and_inactive_instances_have_no_gas() {
        let mut w = flight(0.72);
        w.aero_state.mach = 6.;
        w.aero_state.heat_flux_w_m2 = 185000.;
        let fin = w
            .vessel
            .parts
            .iter_mut()
            .find(|p| p.symmetry_count == 4)
            .unwrap();
        fin.windward_exposure = 0.25;
        fin.flow_exposure[1] = 1.;
        let id = fin.part_id.clone();
        let scene = scene(&w, 1.);
        let rows = &scene
            .instanced_batches
            .iter()
            .find(|b| b.part_id == id)
            .unwrap()
            .instances;
        let load = |i: &PartInstanceGpu| (-1. - i.tint_rgba[0]).clamp(0., 1.);
        assert_eq!(rows.iter().map(load).collect::<Vec<_>>(), [0., 1., 0., 0.]);
        assert_eq!(
            load(&PartInstanceGpu::with_tint(
                Mat4::IDENTITY,
                PartInstanceGpu::pack_heat_tint(1.)
            )),
            0.
        );
        assert_eq!(load(&PartInstanceGpu::from_mat4(Mat4::IDENTITY)), 0.);
    }
}
