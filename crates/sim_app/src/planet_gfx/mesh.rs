use bytemuck::{Pod, Zeroable};
use glam::Vec3;
use std::f32::consts::{PI, TAU};

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub(super) struct SphereVertex {
    pub unit_pos: [f32; 3],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub(super) struct StarVertex {
    pub dir: [f32; 3],
    pub color_mag: [f32; 4], // rgb spectral tint, a = point size / brightness scale
    pub phase: f32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub(super) struct ClipmapVertex {
    /// Local tangent-plane coordinates in meters: x = East, y = North (mapped to -Z in local frame).
    pub pos_en: [f32; 2],
    /// Normalized ring index in [0.0, 1.0] for outer skirt & LOD transitions.
    pub ring_t: f32,
}

/// Build ONE static concentric radial clipmap grid (64 sectors x 42 exponential rings, r = 10 m .. 160,000 m)
/// plus a center cap vertex so there is zero hole directly beneath the launchpad.
/// Winding is outward CCW when viewed from +anchor_up (right-handed: East × North = +Up).
pub(super) fn build_radial_clipmap(sectors: usize, rings: usize) -> (Vec<ClipmapVertex>, Vec<u32>) {
    let r_min = 10.0_f32;
    let r_max = 160_000.0_f32;
    let ratio = r_max / r_min;

    let mut verts = Vec::with_capacity(1 + rings * sectors);
    let mut indices = Vec::with_capacity(sectors * 3 + (rings - 1) * sectors * 6);

    // Vertex 0: center hub directly under the sub-rocket anchor
    verts.push(ClipmapVertex {
        pos_en: [0.0, 0.0],
        ring_t: 0.0,
    });

    for ir in 0..rings {
        let t = (ir as f32) / ((rings - 1).max(1) as f32);
        let radius = r_min * ratio.powf(t);
        for isec in 0..sectors {
            let theta = TAU * (isec as f32) / (sectors as f32);
            verts.push(ClipmapVertex {
                pos_en: [radius * theta.cos(), radius * theta.sin()],
                ring_t: t,
            });
        }
    }

    let s = sectors as u32;
    // Inner fan cap (0 -> ring 0): CCW in (East, North) plane => +Up normal
    for isec in 0..s {
        let i0 = 1 + isec;
        let i1 = 1 + ((isec + 1) % s);
        indices.push(0);
        indices.push(i0);
        indices.push(i1);
    }

    // Concentric ring quads (ring ir -> ring ir+1)
    for ir in 0..(rings as u32 - 1) {
        let row0 = 1 + ir * s;
        let row1 = row0 + s;
        for isec in 0..s {
            let next = (isec + 1) % s;
            let a0 = row0 + isec;
            let a1 = row0 + next;
            let b0 = row1 + isec;
            let b1 = row1 + next;
            // CCW outward from +Up: (a0, b0, b1) and (a0, b1, a1)
            indices.push(a0);
            indices.push(b0);
            indices.push(b1);
            indices.push(a0);
            indices.push(b1);
            indices.push(a1);
        }
    }

    (verts, indices)
}

/// Build an indexed outward-CCW unit UV sphere once at startup.
pub(super) fn build_unit_sphere(lon_segs: usize, lat_segs: usize) -> (Vec<SphereVertex>, Vec<u32>) {
    let mut verts = Vec::with_capacity((lon_segs + 1) * (lat_segs + 1));
    let mut indices = Vec::with_capacity(lon_segs * lat_segs * 6);

    for iy in 0..=lat_segs {
        let v = iy as f32 / lat_segs as f32;
        let theta = v * PI;
        let st = theta.sin();
        let ct = theta.cos();
        for ix in 0..=lon_segs {
            let u = ix as f32 / lon_segs as f32;
            let phi = u * TAU;
            verts.push(SphereVertex {
                unit_pos: [st * phi.cos(), ct, st * phi.sin()],
            });
        }
    }

    let stride = (lon_segs + 1) as u32;
    for iy in 0..lat_segs as u32 {
        for ix in 0..lon_segs as u32 {
            let i00 = iy * stride + ix;
            let i10 = i00 + 1;
            let i01 = i00 + stride;
            let i11 = i01 + 1;
            // Outward CCW winding verified for (sin(t)*cos(p), cos(t), sin(t)*sin(p))
            indices.push(i00);
            indices.push(i10);
            indices.push(i11);
            indices.push(i00);
            indices.push(i11);
            indices.push(i01);
        }
    }

    (verts, indices)
}

/// Deterministic multi-magnitude O/B/A/F/G/K/M starfield with Milky Way galactic band clustering.
pub(super) fn build_starfield_vertices(count: usize) -> Vec<StarVertex> {
    let mut stars = Vec::with_capacity(count);
    let mut seed: u64 = 0x5EED_C0DE_4242_A5A5;

    let mut next_f32 = || -> f32 {
        seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let bits = ((seed >> 40) as u32) & 0x00FF_FFFF;
        (bits as f32) / 16_777_216.0
    };

    let gal_n = Vec3::new(0.42, 0.78, -0.46).normalize();
    let gal_u = gal_n.any_orthogonal_vector().normalize();
    let gal_v = gal_n.cross(gal_u).normalize();

    let all_sky_count = (count * 3) / 4;
    for i in 0..count {
        let dir = if i < all_sky_count {
            let z = 1.0 - 2.0 * next_f32();
            let phi = TAU * next_f32();
            let r = (1.0 - z * z).max(0.0).sqrt();
            Vec3::new(r * phi.cos(), z, r * phi.sin()).normalize()
        } else {
            let lon = TAU * next_f32();
            let lat = (next_f32() + next_f32() + next_f32() - 1.5) * 0.24;
            let cl = lat.cos();
            (gal_u * (cl * lon.cos()) + gal_v * (cl * lon.sin()) + gal_n * lat.sin()).normalize()
        };

        let u_mag = next_f32();
        let mag = if u_mag > 0.965 {
            0.78 + next_f32() * 0.42
        } else if u_mag > 0.82 {
            0.42 + next_f32() * 0.36
        } else {
            0.12 + next_f32().powf(1.8) * 0.34
        };

        let spec = next_f32();
        let rgb = if spec < 0.14 {
            [0.66, 0.80, 1.00]
        } else if spec < 0.38 {
            [0.90, 0.94, 1.00]
        } else if spec < 0.62 {
            [1.00, 0.97, 0.90]
        } else if spec < 0.80 {
            [1.00, 0.90, 0.74]
        } else if spec < 0.93 {
            [1.00, 0.76, 0.50]
        } else {
            [1.00, 0.56, 0.38]
        };

        let phase = next_f32();
        stars.push(StarVertex {
            dir: dir.to_array(),
            color_mag: [rgb[0], rgb[1], rgb[2], mag],
            phase,
        });
    }

    stars
}
