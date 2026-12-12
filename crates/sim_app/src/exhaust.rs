//! Optical rendering of the hot part of the jet. The cooler, drifting
//! condensation and smoke are transported separately by StatefulFxSolver.
use super::{
    compute_plume_expansion, part_meshes::EngineLayout, Mat4, MeshVertex, PartDef, Vec3, TAU,
};

/// A ring has smoothly interpolated radial normals. Its negative alpha tag
/// carries axial distance to the dedicated additive shader. The length of
/// the normal carries the pressure-dependent shock coordinate.
struct Jet {
    origin: Vec3,
    direction: Vec3,
    side: Vec3,
    across: Vec3,
    bend: Vec3,
    radius: f32,
    length: f32,
    phase: f32,
    t: f32,
    tint: Vec3,
    core: Vec3,
    brightness: f32,
    spread: f32,
    cells: f32,
    spacing: f32,
    merged: bool,
}

impl Jet {
    fn emit(&self, out: &mut Vec<MeshVertex>, sides: usize, steps: usize) {
        let mut prev = [MeshVertex::zeroed(); 12];
        let mut radial = [Vec3::ZERO; 12];
        for (i, n) in radial[..sides].iter_mut().enumerate() {
            let (s, c) = (TAU * i as f32 / sides as f32).sin_cos();
            *n = self.side * c + self.across * s;
        }
        let mut next = prev;
        for j in 0..=steps {
            let u = j as f32 / steps as f32;
            let d = u * self.length;
            let shock = d / self.spacing;
            let cells = (self.cells - shock).clamp(0., 1.);
            let wave = self.phase + 13. * u - 8.5 * self.t;
            let swirl = self.side * wave.sin() + self.across * (wave * 0.72).cos();
            let center = self.origin
                + self.direction * d
                + self.bend * (u * u)
                + swirl * self.radius * u * u * (0.32 + self.spread * 0.48);
            let r = self.radius * (1. - 0.105 * (TAU * shock).sin() * cells)
                + d * (0.035 + 0.26 * self.spread + 0.054 * u);
            let exit_gain = if self.merged {
                0.
            } else {
                (1. - u * 4.5).max(0.)
            };
            let gain =
                self.brightness * (1. - u) * (1. - 0.38 * u) * (1. + 0.045 * (wave * 2.2).sin());
            let col = self.tint.lerp(self.core, exit_gain * 0.77) * gain;
            for k in 0..sides {
                let n = radial[k];
                let billow = 1. + (0.035 + 0.21 * u) * u * (wave + k as f32 * 2.235).sin();
                let p = center + n * (r * billow);
                // The shader uses the fractional cell phase only while cells are visible.
                next[k] = MeshVertex {
                    pos: p.to_array(),
                    normal: (n * (1. + self.cells.min(shock))).to_array(),
                    color: [col.x, col.y, col.z, -2. - u],
                };
            }
            if j == 0 && !self.merged {
                let cap = MeshVertex {
                    pos: center.to_array(),
                    normal: (-self.direction).to_array(),
                    color: [col.x, col.y, col.z, -2.],
                };
                for k in 0..sides {
                    out.extend_from_slice(&[cap, next[k], next[(k + 1) % sides]]);
                }
            } else if j > 0 {
                for k in 0..sides {
                    let l = (k + 1) % sides;
                    out.extend_from_slice(&[prev[k], prev[l], next[l], prev[k], next[l], next[k]]);
                }
            }
            std::mem::swap(&mut prev, &mut next);
        }
    }
}

use bytemuck::Zeroable;
#[allow(clippy::too_many_arguments)]
pub(super) fn append_exhaust_plume(
    out: &mut Vec<MeshVertex>,
    part_mat: Mat4,
    def: &PartDef,
    throttle: f32,
    exit_pressure: f64,
    ambient: f64,
    thrust: f32,
    plume_col: [f32; 3],
    core_col: [f32; 3],
    time: f32,
    copy: usize,
    air: Vec3,
) {
    if !throttle.is_finite() || throttle <= 0. || !thrust.is_finite() || thrust <= 0. {
        return;
    }
    let layout = EngineLayout::for_part(def);
    let ion = matches!(layout, EngineLayout::Ion);
    let solid = matches!(layout, EngineLayout::Solid);
    let base = def.dimensions.radius_bottom as f32;
    let (exit, bells) = layout.outlets(base);
    let n = bells.len();
    let thr = throttle.min(1.);
    let origin = part_mat.transform_point3(-Vec3::Y * (def.dimensions.height as f32 * 0.5));
    let dir = part_mat.transform_vector3(-Vec3::Y).normalize_or(-Vec3::Y);
    let side = part_mat.transform_vector3(Vec3::X);
    let across = part_mat.transform_vector3(Vec3::Z);
    let t = if time.is_finite() { time } else { 0. };
    let phase = copy as f32 * 2.33 + origin.dot(Vec3::new(0.39, 0., 0.46));
    let dyn_p = compute_plume_expansion(exit_pressure, ambient, exit, thrust / n as f32);
    let spread = ((dyn_p.expansion_ratio - 1.) / 5.8).clamp(0., 1.);
    let air = if air.is_finite() { air } else { Vec3::ZERO };
    let crosswind = (dir * air.dot(dir) - air).clamp_length_max(340.);
    let air_factor = (ambient.max(0.) as f32 / 101325.).sqrt().min(1.);
    let drift = crosswind * (air_factor * 0.00072);
    let pressure = dyn_p.outer_alpha;
    let length = if ion {
        base * 7. * thr
    } else {
        (1.4 + exit * if n > 1 { 21. } else { 27. })
            * (0.21 + 0.79 * thr.sqrt())
            * dyn_p.length_scale
            * (0.975 + 0.025 * (t * 16. + phase).sin())
    };
    let tint = Vec3::from_array(plume_col);
    let core = Vec3::from_array(core_col);
    let gas = if ion {
        tint
    } else if tint.z > tint.x {
        tint * Vec3::new(0.32, 0.56, 1.) + Vec3::new(0.14, 0.012, 0.19)
    } else {
        tint * Vec3::new(1.2, 0.76, 0.45)
    };
    for (i, (az, ring)) in bells.enumerate() {
        let off = (side * az.cos() + across * az.sin()) * ring;
        let seed = phase + 1.79 * i as f32;
        let jet = Jet {
            origin: origin + off,
            direction: dir,
            side,
            across,
            bend: drift * length + off * (0.06 + spread * 0.22),
            radius: exit * (0.81 + 0.14 * thr),
            length: length * (0.99 + 0.046 * (seed + t * 13.).sin()),
            phase: seed,
            t,
            tint: gas,
            core,
            spread,
            brightness: thr
                * if ion {
                    0.43
                } else {
                    (0.37 + 0.46 * pressure) * if n > 1 { 0.58 } else { 1.38 }
                },
            cells: if ion || solid {
                0.
            } else {
                dyn_p.mach_diamond_count as f32
            },
            spacing: dyn_p.mach_diamond_spacing * 1.55,
            merged: false,
        };
        jet.emit(out, if n > 1 { 7 } else { 12 }, if n > 1 { 9 } else { 14 });
    }
    if n > 1 {
        let reach = (19. + 10. * spread) * base * (0.22 + 0.78 * thr) * (1. + 0.86 * spread);
        Jet {
            origin: origin + dir * (exit * 2.7),
            direction: dir,
            side,
            across,
            bend: drift * reach * 1.6,
            radius: base * 0.92,
            length: reach,
            phase,
            t,
            tint: gas.lerp(Vec3::new(0.91, 0.37, 0.19), 0.36),
            core,
            brightness: thr * (0.083 + 0.24 * pressure),
            spread: spread * 0.7,
            cells: 0.,
            spacing: 1.,
            merged: true,
        }
        .emit(out, 10, 14);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn test_catalog() -> std::sync::Arc<sim_data::GameCatalog> {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data");
        sim_data::GameCatalog::load_from_dir(path).unwrap()
    }

    #[test]
    fn active_polyus_stage_has_eighty_four_distinct_exits() {
        let catalog = test_catalog();
        let bp = &catalog.vessels["polyus_ix"];
        let mut exits = 0;
        let mut triangles = 0;
        for inst in &bp.parts {
            let def = catalog.part(&inst.part_id).unwrap();
            if inst.stage_index != bp.max_stage()
                || super::super::extract_engine_fx_spec(def).is_none()
            {
                continue;
            }
            let (_, outlets) =
                EngineLayout::for_part(def).outlets(def.dimensions.radius_bottom as f32);
            let mut verts = vec![];
            append_exhaust_plume(
                &mut verts,
                Mat4::IDENTITY,
                def,
                1.,
                95000.,
                101325.,
                2380000.,
                [0.46, 0.76, 1.],
                [0.96, 0.98, 1.],
                0.,
                0,
                Vec3::ZERO,
            );
            triangles += verts.len() / 3 * inst.symmetry_count as usize;
            let mut unique = vec![];
            for (az, ring) in outlets {
                let center = Vec3::new(
                    ring * az.cos(),
                    -def.dimensions.height as f32 * 0.5,
                    ring * az.sin(),
                );
                assert!(verts
                    .iter()
                    .any(|v| Vec3::from_array(v.pos).distance(center) < 1e-4));
                assert!(unique.iter().all(|v| center.distance(*v) > 1e-3));
                unique.push(center);
                exits += inst.symmetry_count as usize;
            }
        }
        assert_eq!(exits, 84);
        assert!(
            triangles <= 15_000,
            "Polyus IX plume budget exceeded: {triangles}"
        );
    }

    #[test]
    fn thrust_crosswind_and_pressure_change_the_exhaust() {
        let cat = test_catalog();
        let def = cat.part("eng_kestrel_sl").unwrap();
        let shape = |power: f32, pressure: f64, wind: Vec3| {
            let mut verts = vec![];
            append_exhaust_plume(
                &mut verts,
                Mat4::IDENTITY,
                def,
                power,
                85000.,
                pressure,
                325000. * power,
                [1., 0.68, 0.24],
                [1., 0.96, 0.85],
                1.,
                0,
                wind,
            );
            verts
        };
        assert!(shape(0., 1e5, Vec3::ZERO).is_empty());
        let length = |v: &[MeshVertex]| v.iter().map(|p| -p.pos[1]).fold(0., f32::max);
        let sea = shape(1., 1e5, Vec3::ZERO);
        assert!(length(&sea) > length(&shape(0.3, 1e5, Vec3::ZERO)));
        assert!(length(&shape(1., 0., Vec3::ZERO)) > length(&sea) * 1.5);
        let side = shape(1., 1e5, Vec3::X * 64.);
        assert!(side.last().unwrap().pos[0] < sea.last().unwrap().pos[0]);
        assert_eq!(side[0].pos, sea[0].pos);
    }
}
