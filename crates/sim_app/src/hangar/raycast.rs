use glam::{Mat4, Vec3};
use sim_data::{PartDef, ShapeKind};

/// Intersect a world-space ray with a single part instance's analytical VAB collision shape.
pub(super) fn ray_intersect_part_shape(
    def: &PartDef,
    pos: Vec3,
    angle: f32,
    ray_origin: Vec3,
    ray_dir_norm: Vec3,
) -> Option<f32> {
    let part_mat = Mat4::from_translation(pos) * Mat4::from_rotation_y(-angle);
    let inv_mat = part_mat.inverse();
    let local_o = inv_mat.transform_point3(ray_origin);
    let local_d = inv_mat.transform_vector3(ray_dir_norm);

    match def.dimensions.kind {
        ShapeKind::Fin => {
            let span = (def.dimensions.radius_bottom.max(def.dimensions.radius_top) as f32)
                .max(0.25);
            let hh = (def.dimensions.height as f32) * 0.5;
            ray_intersect_swept_fin(local_o, local_d, span, hh, 0.08)
        }
        ShapeKind::Cylinder => {
            let radius = (def.dimensions.max_radius() as f32).max(0.12);
            let half_h = (def.dimensions.height as f32) * 0.5;
            ray_intersect_capped_cylinder(local_o, local_d, radius, half_h)
        }
        ShapeKind::Cone | ShapeKind::Frustum => {
            let r_bot = (def.dimensions.radius_bottom as f32).max(0.02);
            let r_top = if def.dimensions.kind == ShapeKind::Cone {
                (def.dimensions.radius_top as f32).max(0.01)
            } else {
                (def.dimensions.radius_top as f32).max(0.02)
            };
            let half_h = (def.dimensions.height as f32) * 0.5;
            ray_intersect_capped_frustum(local_o, local_d, r_bot, r_top, half_h)
        }
    }
}

/// Exact ray vs finite Y-aligned capped cylinder (`x^2 + z^2 <= r^2`, `-half_h <= y <= half_h`).
pub(super) fn ray_intersect_capped_cylinder(
    o: Vec3,
    d: Vec3,
    r: f32,
    half_h: f32,
) -> Option<f32> {
    let mut best_t: Option<f32> = None;
    let r2 = r * r;

    // 1. Curved side wall: (ox + t*dx)^2 + (oz + t*dz)^2 = r^2
    let a = d.x * d.x + d.z * d.z;
    if a > 1e-8 {
        let b = 2.0 * (o.x * d.x + o.z * d.z);
        let c = o.x * o.x + o.z * o.z - r2;
        let disc = b * b - 4.0 * a * c;
        if disc >= 0.0 {
            let sq = disc.sqrt();
            for t in [(-b - sq) / (2.0 * a), (-b + sq) / (2.0 * a)] {
                if t >= 0.0 {
                    let y = o.y + t * d.y;
                    if y >= -half_h && y <= half_h && best_t.map_or(true, |bt| t < bt) {
                        best_t = Some(t);
                    }
                }
            }
        }
    }

    // 2. Top & bottom circular caps at y = +/- half_h
    if d.y.abs() > 1e-8 {
        for cap_y in [-half_h, half_h] {
            let t = (cap_y - o.y) / d.y;
            if t >= 0.0 {
                let x = o.x + t * d.x;
                let z = o.z + t * d.z;
                if x * x + z * z <= r2 && best_t.map_or(true, |bt| t < bt) {
                    best_t = Some(t);
                }
            }
        }
    }

    best_t
}

/// Exact analytical ray vs capped frustum/cone along Y in `[-half_h, +half_h]`
/// with radius linearly interpolating from `r_bot` at `-half_h` to `r_top` at `+half_h`.
pub(super) fn ray_intersect_capped_frustum(
    o: Vec3,
    d: Vec3,
    r_bot: f32,
    r_top: f32,
    half_h: f32,
) -> Option<f32> {
    if (r_bot - r_top).abs() < 1e-5 {
        return ray_intersect_capped_cylinder(o, d, r_bot, half_h);
    }
    let mut best_t: Option<f32> = None;
    let h = (2.0 * half_h).max(1e-5);
    let r0 = 0.5 * (r_bot + r_top);
    let k = (r_top - r_bot) / h;

    let p = r0 + k * o.y;
    let q = k * d.y;
    let a = d.x * d.x + d.z * d.z - q * q;
    let b = 2.0 * (o.x * d.x + o.z * d.z - p * q);
    let c = o.x * o.x + o.z * o.z - p * p;

    if a.abs() > 1e-8 {
        let disc = b * b - 4.0 * a * c;
        if disc >= 0.0 {
            let sq = disc.sqrt();
            for t in [(-b - sq) / (2.0 * a), (-b + sq) / (2.0 * a)] {
                if t >= 0.0 {
                    let y = o.y + t * d.y;
                    if y >= -half_h && y <= half_h && best_t.map_or(true, |bt| t < bt) {
                        best_t = Some(t);
                    }
                }
            }
        }
    } else if b.abs() > 1e-8 {
        let t = -c / b;
        if t >= 0.0 {
            let y = o.y + t * d.y;
            if y >= -half_h && y <= half_h && best_t.map_or(true, |bt| t < bt) {
                best_t = Some(t);
            }
        }
    }

    if d.y.abs() > 1e-8 {
        for (cap_y, cap_r) in [(-half_h, r_bot), (half_h, r_top)] {
            let t = (cap_y - o.y) / d.y;
            if t >= 0.0 {
                let x = o.x + t * d.x;
                let z = o.z + t * d.z;
                if x * x + z * z <= cap_r * cap_r && best_t.map_or(true, |bt| t < bt) {
                    best_t = Some(t);
                }
            }
        }
    }

    best_t
}

/// Exact ray vs swept fin prism matching `scene.rs` fin silhouette.
fn ray_intersect_swept_fin(o: Vec3, d: Vec3, span: f32, half_h: f32, thick: f32) -> Option<f32> {
    let t_box = ray_intersect_aabb(
        o,
        d,
        Vec3::new(-0.02, -half_h, -thick),
        Vec3::new(span, half_h, thick),
    )?;
    let slope = (1.15 * half_h) / span.max(1e-4);
    let n_le = Vec3::new(slope, 1.0, 0.0);

    let mut tmin = t_box;
    let mut tmax = f32::INFINITY;
    for axis in 0..3 {
        let lo = match axis {
            0 => -0.02,
            1 => -half_h,
            _ => -thick,
        };
        let hi = match axis {
            0 => span,
            1 => half_h,
            _ => thick,
        };
        let da = d[axis];
        if da.abs() >= 1e-8 {
            let t0 = (lo - o[axis]) / da;
            let t1 = (hi - o[axis]) / da;
            tmax = tmax.min(t0.max(t1));
        }
    }

    let denom = n_le.dot(d);
    let rhs = half_h - n_le.dot(o);
    if denom.abs() < 1e-8 {
        if rhs < 0.0 {
            return None;
        }
    } else {
        let t_le = rhs / denom;
        if denom > 0.0 {
            tmax = tmax.min(t_le);
        } else {
            tmin = tmin.max(t_le);
        }
    }

    if tmin <= tmax && tmax >= 0.0 {
        Some(tmin.max(0.0))
    } else {
        None
    }
}

/// Exact slab ray-AABB intersection returning nearest non-negative hit distance.
fn ray_intersect_aabb(o: Vec3, d: Vec3, bmin: Vec3, bmax: Vec3) -> Option<f32> {
    let mut tmin = 0.0_f32;
    let mut tmax = f32::INFINITY;

    for axis in 0..3 {
        let oa = o[axis];
        let da = d[axis];
        let lo = bmin[axis];
        let hi = bmax[axis];
        if da.abs() < 1e-8 {
            if oa < lo || oa > hi {
                return None;
            }
        } else {
            let inv = 1.0 / da;
            let mut t0 = (lo - oa) * inv;
            let mut t1 = (hi - oa) * inv;
            if t0 > t1 {
                std::mem::swap(&mut t0, &mut t1);
            }
            tmin = tmin.max(t0);
            tmax = tmax.min(t1);
            if tmin > tmax {
                return None;
            }
        }
    }

    Some(tmin)
}
