//! Orthographic turntable from the same cached mesh as the full viewport.
//! Only the hovered tile animates. Each part owns one texture in this egui context.
use crate::scene::{part_meshes::get_or_build_part_mesh, MeshVertex};
use egui::{Color32, ColorImage, Context, Id, TextureHandle, TextureOptions};
use glam::{Quat, Vec3};
use sim_data::PartDef;

const SIZE: usize = 112;

#[derive(Clone)]
struct Tile {
    revision: u64,
    frame: u8,
    start: Option<f64>,
    texture: TextureHandle,
}

pub fn texture(ctx: &Context, def: &PartDef, revision: u64, hover: bool) -> Option<TextureHandle> {
    let id = Id::new(("studio_preview", &def.id));
    let now = ctx.input(|i| i.time);
    let mut cached = ctx.data(|d| d.get_temp::<Tile>(id));
    let start = hover.then(|| cached.as_ref().and_then(|v| v.start).unwrap_or(now));
    let frame = start.map_or(0, |t| (((now - t) * 20.0) as u64 % 72) as u8);
    if hover {
        ctx.request_repaint_after(std::time::Duration::from_millis(50));
    }
    if let Some(tile) = cached.as_mut() {
        if tile.frame == frame && tile.revision == revision {
            if tile.start != start {
                tile.start = start;
                ctx.data_mut(|d| d.insert_temp(id, tile.clone()));
            }
            return Some(tile.texture.clone());
        }
    }
    let mesh = get_or_build_part_mesh(def, revision);
    let image = render(&mesh.vertices, frame)?;
    let texture = if let Some(mut tile) = cached {
        tile.texture.set(image, TextureOptions::LINEAR);
        tile.texture
    } else {
        ctx.load_texture(format!("studio-{}", def.id), image, TextureOptions::LINEAR)
    };
    ctx.data_mut(|d| {
        d.insert_temp(
            id,
            Tile {
                revision,
                frame,
                start,
                texture: texture.clone(),
            },
        )
    });
    Some(texture)
}

fn render(verts: &[MeshVertex], frame: u8) -> Option<ColorImage> {
    let turn = Quat::from_rotation_x(0.28)
        * Quat::from_rotation_y(-0.74 + f32::from(frame) * std::f32::consts::TAU / 72.0);
    let mut lo = Vec3::splat(f32::INFINITY);
    let mut hi = -lo;
    for v in verts {
        let p = Vec3::from_array(v.pos);
        if !p.is_finite() {
            return None;
        }
        lo = lo.min(p);
        hi = hi.max(p);
    }
    let center = (hi + lo) * 0.5;
    let extent = hi - lo;
    // Rotation-independent scale prevents a visible zoom pulse on asymmetric models.
    let width = extent.x.hypot(extent.z);
    let fit = width.max(extent.y * 0.96 + width * 0.28);
    if fit <= 1.0e-5 || !fit.is_finite() {
        return None;
    }
    let scale = SIZE as f32 * 0.96 / fit;
    let mut image = ColorImage::new([SIZE, SIZE], Color32::TRANSPARENT);
    let mut depth = vec![f32::NEG_INFINITY; SIZE * SIZE];
    let key = Vec3::new(-0.54, 0.65, 0.52).normalize();
    let fill = Vec3::new(0.72, 0.2, -0.6).normalize();
    let half = (key + Vec3::Z).normalize();
    let project = |v: &MeshVertex| {
        let p = turn * (Vec3::from_array(v.pos) - center);
        let n = turn * Vec3::from_array(v.normal);
        let [r, g, b, _] = v.color;
        let diffuse = 0.46 + 0.65 * n.dot(key).max(0.0);
        let rim = 0.34 * n.dot(fill).max(0.0);
        let spec = 0.4 * n.dot(half).max(0.0).powi(24);
        let rgb =
            Vec3::new(r, g, b) * diffuse + Vec3::new(0.60, 0.81, 1.0) * rim + Vec3::splat(spec);
        let q = Vec3::new(p.x, -p.y, p.z) * scale + Vec3::new(0.5, 0.5, 0.0) * (SIZE as f32);
        (q, rgb)
    };
    let floor = |a: f32| a.floor().clamp(0.0, (SIZE - 1) as f32) as usize;
    for tri in verts.chunks_exact(3) {
        let (a, ca) = project(&tri[0]);
        let (b, cb) = project(&tri[1]);
        let (c, cc) = project(&tri[2]);
        let e = (b - a).truncate();
        let f = (c - a).truncate();
        let area = e.perp_dot(f);
        if area.abs() < 0.0001 {
            continue;
        }
        let min = a.min(b).min(c);
        let max = a.max(b).max(c);
        for y in floor(min.y)..=floor(max.y) {
            for x in floor(min.x)..=floor(max.x) {
                let p = glam::Vec2::new(x as f32 + 0.5, y as f32 + 0.5) - a.truncate();
                let u = p.perp_dot(f) / area;
                let v = e.perp_dot(p) / area;
                let w = 1.0 - u - v;
                if u < 0.0 || v < 0.0 || w < 0.0 {
                    continue;
                }
                let z = a.z * w + b.z * u + c.z * v;
                let idx = y * SIZE + x;
                if z <= depth[idx] {
                    continue;
                }
                depth[idx] = z;
                let col = (ca * w + cb * u + cc * v) * 255.0;
                image.pixels[idx] = Color32::from_rgb(col.x as u8, col.y as u8, col.z as u8);
            }
        }
    }
    Some(image)
}

#[test]
fn studio_turntable_uses_visibility_and_depth() {
    let tri = |z: f32, c: [f32; 4]| {
        [[-1.0, -1.0, z], [1.0, -1.0, z], [0.2, 1.0, z]].map(|pos| MeshVertex {
            pos,
            normal: [0.0, 0.0, 1.0],
            color: c,
        })
    };
    let front = tri(0.1, [0.95, 0.1, 0.1, 0.0]);
    let back = tri(-0.1, [0.1, 0.1, 0.95, 0.0]);
    let a = render(&[front, back].concat(), 0).unwrap();
    let b = render(&[back, front].concat(), 0).unwrap();
    let c = render(&[front, back].concat(), 16).unwrap();
    assert_eq!(a.pixels, b.pixels);
    assert_ne!(a.pixels, c.pixels);
    assert!(a.pixels.iter().filter(|px| px.a() > 0).count() > 100);
}
