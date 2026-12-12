//! A bounded wake sampled along the path of the thrust centroid. Old parcels
//! live in the body's rotating frame, not the current vessel or camera frame.
use super::{smoothstep, NozzleInput, SoftParticle, PARTICLE_KIND_SMOKE};
use glam::{DMat3, DVec3, Vec3};
use std::collections::VecDeque;

const LIMIT: usize = 512;
#[derive(Clone, Copy, Debug)]
struct Parcel {
    pos: DVec3,
    drift: Vec3,
    t: f64,
    width: f32,
    color: Vec3,
    opacity: f32,
    lifetime: f32,
    seed: f32,
}

#[derive(Clone, Debug)]
pub(crate) struct Wake {
    path: VecDeque<Parcel>,
    prev: Option<(Parcel, usize)>,
    spacing_left: f32,
    sequence: u32,
}

impl Default for Wake {
    fn default() -> Self {
        Self {
            path: VecDeque::with_capacity(LIMIT),
            prev: None,
            spacing_left: 0.,
            sequence: 0,
        }
    }
}

impl Wake {
    pub(super) fn clear(&mut self) {
        self.path.clear();
        self.prev = None;
        self.spacing_left = 0.;
        self.sequence = 0;
    }

    fn emit(&mut self, p: Parcel, count: usize) {
        let start = self
            .prev
            .filter(|(last, n)| {
                *n == count
                    && p.t >= last.t
                    && p.t - last.t <= 0.5
                    && p.pos.distance(last.pos) < 4000. * (p.t - last.t) + 4.
            })
            .map(|x| x.0);
        let last = start.unwrap_or(p);
        if start.is_some() && p.t == last.t {
            return;
        }
        self.prev = Some((p, count));
        if start.is_none() {
            self.spacing_left = 0.;
        }
        let length = p.pos.distance(last.pos) as f32;
        let dt = (p.t - last.t) as f32;
        let stride = (p.width * 0.63)
            .max(length / dt.max(0.001) * 0.012)
            .max(0.72);
        // Keep support continuous even when a frame spans several widths.
        let stride = stride.max(length / 32.);
        while self.spacing_left <= length {
            let f = if length > 1e-5 {
                self.spacing_left / length
            } else {
                1.
            };
            self.sequence = self.sequence.wrapping_add(1);
            let seed = (self.sequence.wrapping_mul(2654435761) >> 12) as f32 * (960. / 1048576.);
            if self.path.len() == LIMIT {
                self.path.pop_front();
            }
            self.path.push_back(Parcel {
                pos: last.pos.lerp(p.pos, f as f64),
                t: last.t + (p.t - last.t) * f as f64,
                drift: last.drift.lerp(p.drift, f),
                seed,
                width: p.width.max(stride * 1.12),
                ..p
            });
            self.spacing_left += stride;
        }
        self.spacing_left -= length;
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn update(
        &mut self,
        t: f64,
        origin: DVec3,
        local_to_fixed: DMat3,
        wind: Vec3,
        airspeed: f32,
        rho: f32,
        nozzles: &[NozzleInput],
        eye: Vec3,
        out: &mut Vec<SoftParticle>,
    ) {
        if !t.is_finite()
            || !origin.is_finite()
            || !wind.is_finite()
            || !rho.is_finite()
            || !airspeed.is_finite()
            || !local_to_fixed.is_finite()
        {
            self.clear();
            return;
        }
        self.path
            .retain(|p| t >= p.t && t - p.t < p.lifetime as f64);
        let mut force = 0.;
        let (mut center, mut dir, mut tint) = (Vec3::ZERO, Vec3::ZERO, Vec3::ZERO);
        let (mut soot, mut steam, mut second_moment, mut firing) = (0., 0., 0., 0);
        for n in nozzles {
            if n.thrust_n < 500.
                || !n.thrust_n.is_finite()
                || !n.nozzle_pos_local.is_finite()
                || !n.exhaust_dir_local.is_finite()
                || !n.nozzle_radius_m.is_finite()
            {
                continue;
            }
            let w = n.thrust_n;
            force += w;
            center += w * n.nozzle_pos_local;
            dir += w * n.exhaust_dir_local;
            tint += w * Vec3::from_array(n.smoke_color_rgb);
            soot += w * n.soot_density;
            steam += w * n.steam_ratio;
            second_moment += w * (n.nozzle_pos_local.length_squared() + n.nozzle_radius_m.powi(2));
            firing += 1;
        }
        let mix = smoothstep(0.0007, 0.038, rho) * smoothstep(12., 65., airspeed);
        if force > 500. && mix > 0.001 && dir.length() > force * 0.6 {
            center /= force;
            let soot = (soot / force).clamp(0., 1.);
            let steam = (steam / force).clamp(0., 1.);
            let width = (second_moment / force - center.length_squared())
                .max(0.)
                .sqrt()
                .clamp(0.32, 25.);
            let source = center + dir.normalize() * ((width * 2.7).clamp(2., 16.));
            // Moisture from the exhaust condenses in cooler, thinner air. No
            // permanent white line from clean engines once the atmosphere ends.
            let cold = 1. - smoothstep(0.18, 0.93, rho);
            let opacity = (0.12 * steam + 0.40 * steam * cold + 0.50 * soot).min(0.62)
                * mix
                * (force / 420000.).sqrt().clamp(0.23, 1.);
            let drift = wind + Vec3::Y * 1.7;
            let p = Parcel {
                pos: origin + local_to_fixed * source.as_dvec3(),
                drift: (local_to_fixed * drift.as_dvec3()).as_vec3(),
                t,
                width: width * 1.23 + 0.6,
                opacity,
                color: tint / force,
                lifetime: 3.2 + soot * 4.5 + steam * cold * 3.1,
                seed: 0.,
            };
            self.emit(p, firing);
        } else {
            self.prev = None;
        }
        let inverse = local_to_fixed.transpose();
        let mut previous = None;
        for p in self.path.iter().rev() {
            let age = (t - p.t) as f32;
            let u = age / p.lifetime;
            let grow = (1. + age * 1.1).ln();
            let size = p.width * (1. + 0.94 * grow) + 2.4 * grow;
            let drift = (inverse * p.drift.as_dvec3()).as_vec3() * age;
            let mut center = (inverse * (p.pos - origin)).as_vec3() + drift;
            let phase = p.seed + age * 0.61;
            center += Vec3::new(
                phase.sin(),
                (phase * 0.32).sin() * 0.43,
                (phase * 2.7).cos(),
            ) * size
                * (0.12 + 0.14 * u);
            let radius = size * (1.08 + 0.18 * (p.seed * 2.17).cos());
            if center.distance_squared(eye) > 3600. * 3600. {
                continue;
            }
            if let Some(other) = previous {
                if center.distance_squared(other) < (0.32 * size).powi(2) {
                    continue;
                }
            }
            previous = Some(center);
            let density = p.opacity * (1. - 0.45 * u);
            out.push(SoftParticle {
                pos: center.to_array(),
                radius,
                color: [p.color.x, p.color.y, p.color.z, density],
                glow_color: [0., 0., 0., phase * 0.36],
                params: [p.seed, 0.09 + 0.91 * u, 1.35, PARTICLE_KIND_SMOKE],
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn nozzle() -> NozzleInput {
        NozzleInput {
            nozzle_pos_local: Vec3::NEG_Y * 8.,
            exhaust_dir_local: Vec3::NEG_Y,
            nozzle_radius_m: 1.52,
            thrust_n: 2_380_000.,
            throttle: 1.,
            soot_density: 0.06,
            steam_ratio: 0.62,
            smoke_color_rgb: [0.9, 0.9, 0.98],
            plume_color_rgb: [0.46, 0.76, 1.],
        }
    }

    fn pass(fps: u32) -> Wake {
        let mut wake = Wake::default();
        for f in 0..=fps * 2 {
            let time = f as f64 / fps as f64;
            wake.update(
                time,
                DVec3::Y * (600_000. + time * 330.),
                DMat3::IDENTITY,
                Vec3::X * 7.,
                330.,
                0.35,
                &[nozzle()],
                Vec3::ZERO,
                &mut vec![],
            );
        }
        wake
    }

    #[test]
    fn wake_distance_is_independent_of_render_rate() {
        let slow = pass(20);
        let fast = pass(120);
        assert!(fast.path.len() > 140);
        assert!(slow.path.len().abs_diff(fast.path.len()) <= 1);
        for (a, b) in slow.path.iter().zip(fast.path.iter()) {
            assert!(a.pos.distance(b.pos) < 0.02);
        }
        assert!(
            fast.path
                .front()
                .unwrap()
                .pos
                .distance(fast.path.back().unwrap().pos)
                > 650.
        );
    }

    #[test]
    fn coasting_leaves_windborne_smoke_and_never_joins_a_restart() {
        let mut wake = pass(60);
        let n = wake.path.len();
        let mut visible = vec![];
        let p = DVec3::Y * 600660.;
        wake.update(
            2.,
            p,
            DMat3::IDENTITY,
            Vec3::X * 7.,
            330.,
            0.35,
            &[nozzle()],
            Vec3::ZERO,
            &mut visible,
        );
        assert_eq!(n, wake.path.len());
        visible.clear();
        wake.update(
            2.4,
            p + DVec3::Y * 132.,
            DMat3::IDENTITY,
            Vec3::ZERO,
            330.,
            0.35,
            &[],
            Vec3::ZERO,
            &mut visible,
        );
        assert!(!visible.is_empty());
        assert!(visible
            .iter()
            .any(|pt| pt.pos[0] > 11. && pt.pos[1] < -550.));
        assert!(visible.iter().all(|pt| pt.pos[1] < -110.));
        wake.update(
            2.45,
            p + DVec3::Y * 149.,
            DMat3::IDENTITY,
            Vec3::ZERO,
            330.,
            0.35,
            &[nozzle()],
            Vec3::ZERO,
            &mut vec![],
        );
        assert_eq!(wake.path.len(), n + 1);
        visible.clear();
        wake.update(
            15.,
            p,
            DMat3::IDENTITY,
            Vec3::ZERO,
            330.,
            0.,
            &[nozzle()],
            Vec3::ZERO,
            &mut visible,
        );
        assert!(wake.path.is_empty() && visible.is_empty());
    }

    #[test]
    fn no_smoke_in_vacuum_or_before_ignition_and_bounded_on_long_burn() {
        let mut wake = Wake::default();
        for (rho, thrust) in [(0., 1e6), (1., 0.)] {
            wake.update(
                1.,
                DVec3::ZERO,
                DMat3::IDENTITY,
                Vec3::ZERO,
                400.,
                rho,
                &[NozzleInput {
                    thrust_n: thrust,
                    ..nozzle()
                }],
                Vec3::ZERO,
                &mut vec![],
            );
            assert!(wake.path.is_empty());
        }
        for f in 0..400 {
            wake.update(
                f as f64 / 20.,
                DVec3::Y * (25. * f as f64),
                DMat3::IDENTITY,
                Vec3::ZERO,
                500.,
                0.18,
                &[NozzleInput {
                    soot_density: 0.95,
                    ..nozzle()
                }],
                Vec3::ZERO,
                &mut vec![],
            );
        }
        assert_eq!(wake.path.len(), LIMIT);
        assert_eq!(wake.path.capacity(), LIMIT);
        wake.clear();
        assert!(wake.path.is_empty() && wake.prev.is_none());
    }
}
