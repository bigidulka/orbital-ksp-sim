//! Deterministic, zero-allocation `f64` procedural planetary terrain engine (PQS stack).
//!
//! Single source of truth for both surface contact physics (`world::contact`) and visual
//! quadtree LOD terrain / biome coloring / GPU scatter placement (`sim_app`).

use glam::DVec3;
use sim_data::{BodyDef, TerrainMod, TerrainProfile};

/// Full procedural terrain sample at a body-fixed unit direction.
#[derive(Debug, Clone, Copy, Default)]
pub struct TerrainSample {
    /// Final surface elevation above datum/sea level in meters.
    pub height_m: f64,
    /// Ocean water depth in meters (`> 0.0` where raw bathymetry lies below `sea_level_m`).
    pub ocean_depth_m: f64,
    /// Raised crater ejecta rim mask in `0.0..=1.0`.
    pub crater_rim: f32,
    /// Rift canyon carving mask in `0.0..=1.0`.
    pub canyon_factor: f32,
    /// Polar ice cap coverage mask in `0.0..=1.0`.
    pub polar_ice: f32,
    /// Ridged mountain / alpine slope factor in `0.0..=1.0`.
    pub mountain_factor: f32,
}

#[inline]
fn smoothstep(edge0: f64, edge1: f64, x: f64) -> f64 {
    let denom = edge1 - edge0;
    if denom.abs() < 1e-12 {
        return if x >= edge1 { 1.0 } else { 0.0 };
    }
    let t = ((x - edge0) / denom).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[inline]
fn quintic(t: f64) -> f64 {
    t * t * t * (t * (t * 6.0 - 15.0) + 10.0)
}

#[inline]
fn smooth_min(a: f64, b: f64, k: f64) -> f64 {
    if k <= 1e-12 {
        return a.min(b);
    }
    let h = ((b - a + k) / (2.0 * k)).clamp(0.0, 1.0);
    a * h + b * (1.0 - h) - k * h * (1.0 - h)
}

#[inline]
fn smooth_max(a: f64, b: f64, k: f64) -> f64 {
    -smooth_min(-a, -b, k)
}

#[inline]
fn hash_cell(ix: i32, iy: i32, iz: i32, seed: u64) -> u64 {
    let mut h = seed ^ 0x9E37_79B9_7F4A_7C15_u64;
    h = h.wrapping_add((ix as i64 as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9));
    h ^= h >> 30;
    h = h.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    h = h.wrapping_add((iy as i64 as u64).wrapping_mul(0x94D0_49BB_1331_11EB));
    h ^= h >> 27;
    h = h.wrapping_mul(0x94D0_49BB_1331_11EB);
    h = h.wrapping_add((iz as i64 as u64).wrapping_mul(0xD6E8_FEB8_6659_FD93));
    h ^ (h >> 31)
}

#[inline]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

#[inline]
fn hash_to_unit(h: u64) -> f64 {
    ((h >> 11) as f64) * (1.0 / ((1_u64 << 53) as f64))
}

#[inline]
fn grad_dot(h: u64, x: f64, y: f64, z: f64) -> f64 {
    match (h & 15) as u8 {
        0 | 12 => x + y,
        1 | 13 => -x + y,
        2 => x - y,
        3 => -x - y,
        4 => x + z,
        5 => -x + z,
        6 => x - z,
        7 => -x - z,
        8 => y + z,
        9 | 14 => -y + z,
        10 => y - z,
        _ => -y - z,
    }
}

/// Fast deterministic 3D gradient lattice noise in `[-1.0, 1.0]`.
pub fn noise3_f64(p: DVec3, seed: u64) -> f64 {
    let (fx, fy, fz) = (p.x.floor(), p.y.floor(), p.z.floor());
    let (ix, iy, iz) = (fx as i32, fy as i32, fz as i32);
    let (dx, dy, dz) = (p.x - fx, p.y - fy, p.z - fz);
    let (u, v, w) = (quintic(dx), quintic(dy), quintic(dz));

    let n000 = grad_dot(hash_cell(ix, iy, iz, seed), dx, dy, dz);
    let n100 = grad_dot(hash_cell(ix + 1, iy, iz, seed), dx - 1.0, dy, dz);
    let n010 = grad_dot(hash_cell(ix, iy + 1, iz, seed), dx, dy - 1.0, dz);
    let n110 = grad_dot(hash_cell(ix + 1, iy + 1, iz, seed), dx - 1.0, dy - 1.0, dz);
    let n001 = grad_dot(hash_cell(ix, iy, iz + 1, seed), dx, dy, dz - 1.0);
    let n101 = grad_dot(hash_cell(ix + 1, iy, iz + 1, seed), dx - 1.0, dy, dz - 1.0);
    let n011 = grad_dot(hash_cell(ix, iy + 1, iz + 1, seed), dx, dy - 1.0, dz - 1.0);
    let n111 = grad_dot(hash_cell(ix + 1, iy + 1, iz + 1, seed), dx - 1.0, dy - 1.0, dz - 1.0);

    let x00 = n000 + (n100 - n000) * u;
    let x10 = n010 + (n110 - n010) * u;
    let x01 = n001 + (n101 - n001) * u;
    let x11 = n011 + (n111 - n011) * u;
    let y0 = x00 + (x10 - x00) * v;
    let y1 = x01 + (x11 - x01) * v;
    (y0 + (y1 - y0) * w).clamp(-1.0, 1.0)
}

/// Multi-octave fractional Brownian motion in `[-1.0, 1.0]`.
pub fn fbm3_f64(p: DVec3, octaves: u8, lacunarity: f64, gain: f64, seed: u64) -> f64 {
    let octs = octaves.clamp(1, 10);
    let (mut sum, mut amp, mut norm, mut freq) = (0.0, 1.0, 0.0, 1.0);
    for i in 0..octs {
        let s = splitmix64(seed.wrapping_add((i as u64).wrapping_mul(0x517C_C1B7_2722_0A95)));
        sum += noise3_f64(p * freq, s) * amp;
        norm += amp;
        freq *= lacunarity;
        amp *= gain;
    }
    if norm > 0.0 { (sum / norm).clamp(-1.0, 1.0) } else { 0.0 }
}

/// Ridged multifractal fBm in `[0.0, 1.0]` with sharp alpine crests.
pub fn ridged_fbm3_f64(p: DVec3, octaves: u8, lacunarity: f64, gain: f64, seed: u64) -> f64 {
    let octs = octaves.clamp(1, 10);
    let (mut sum, mut amp, mut norm, mut freq, mut weight) = (0.0, 1.0, 0.0, 1.0, 1.0);
    for i in 0..octs {
        let s = splitmix64(seed.wrapping_add((i as u64).wrapping_mul(0xA24B_AED4_963E_E407)));
        let mut sig = 1.0 - noise3_f64(p * freq, s).abs();
        sig = sig * sig * weight;
        weight = (sig * 1.8).clamp(0.0, 1.0);
        sum += sig * amp;
        norm += amp;
        freq *= lacunarity;
        amp *= gain;
    }
    if norm > 0.0 { (sum / norm).clamp(0.0, 1.0) } else { 0.0 }
}

/// O(1) 3D Spherical Voronoi crater SDF (27-neighbor scan).
/// Parabolic cavity `x^2 - 1`, flat floor `smooth_max`, raised rim `rim_height * min(x-1-rim_w, 0)^2`.
/// Returns `(delta_height_m, rim_factor_01)`.
#[allow(clippy::too_many_arguments)]
pub fn sample_voronoi_craters(
    dir: DVec3,
    cell_frequency: f64,
    radius_min_frac: f64,
    radius_max_frac: f64,
    depth_m: f64,
    rim_height_m: f64,
    rim_width: f64,
    floor_flatness: f64,
    smoothness: f64,
    seed: u64,
) -> (f64, f32) {
    if cell_frequency <= 1e-6 || (depth_m.abs() < 1e-6 && rim_height_m.abs() < 1e-6) {
        return (0.0, 0.0);
    }

    // Rotate each impact population into its own frame before enumerating neighbours.
    // The irrational-looking, orthonormal transform changes with the TOML seed. Tangent
    // jitter is free to cross cell boundaries because all 27 neighbours contribute.
    let axis = DVec3::new(hash_to_unit(seed) - 0.5,
        hash_to_unit(splitmix64(seed)) - 0.5,
        hash_to_unit(splitmix64(seed ^ 0x75b1_ead7)) - 0.5).normalize_or(DVec3::Y);
    let dir = 2.0 * axis.dot(dir) * axis - dir;
    let p = dir * cell_frequency;
    let (bx, by, bz) = (p.x.floor() as i32, p.y.floor() as i32, p.z.floor() as i32);
    let rim_w = rim_width.max(0.05);
    // Guarantee every crater + raised rim stays strictly inside its 3x3x3 neighborhood on the
    // unit sphere (zero lattice boundary cliffs).
    let r_eff = (radius_max_frac * (1.0 + rim_w)).min(0.46);
    let r_max = (r_eff / (1.0 + rim_w)).clamp(0.04, 0.44);
    let r_min = radius_min_frac.clamp(0.03, r_max);
    let shell_tol = 0.85_f64;
    let floor_h = floor_flatness.clamp(-0.98, -0.05);
    let k_smooth = smoothness.clamp(0.01, 0.6);
    let rim_ratio = if depth_m.abs() > 1e-6 { rim_height_m / depth_m } else { 0.0 };
    // Smooth crater profile slope cap: ensure physical depth/radius aspect ratio even for high-freq craters
    let max_depth_for_freq = (depth_m.abs()).min(depth_m.abs() * (1.0 / (1.0 + (cell_frequency * 0.012))));
    let eff_depth_m = depth_m.signum() * max_depth_for_freq;

    let mut total_delta_m = 0.0;
    let mut max_rim_factor = 0.0_f64;

    for dx in -1..=1 {
        for dy in -1..=1 {
            for dz in -1..=1 {
                let (cx, cy, cz) = (bx + dx, by + dy, bz + dz);
                let h0 = hash_cell(cx, cy, cz, seed);
                let h1 = splitmix64(h0);
                let h2 = splitmix64(h1);
                let h3 = splitmix64(h2);

                let cell_vec = DVec3::new(
                    (cx as f64) + 0.06 + 0.88 * hash_to_unit(h0),
                    (cy as f64) + 0.06 + 0.88 * hash_to_unit(h1),
                    (cz as f64) + 0.06 + 0.88 * hash_to_unit(h2),
                );
                let len_sq = cell_vec.length_squared();
                if len_sq < 1e-12 {
                    continue;
                }
                let cell_len = len_sq.sqrt();
                let radial_err = (cell_len - cell_frequency).abs();
                if radial_err > shell_tol {
                    continue;
                }
                let center_dir = cell_vec / cell_len;

                // Continuous C1 window inside the 3x3x3 integer-cell neighborhood:
                // cell `(cx, cy, cz)` is included iff `p` lies inside `[cx - 1, cx + 2)^3`,
                // i.e. `|p - (c + 0.5)|_inf < 1.5`. Fading smoothly to 0 before 1.46 guarantees
                // ZERO step discontinuities as `floor(p)` crosses any integer lattice plane!
                let cell_center = DVec3::new(cx as f64 + 0.5, cy as f64 + 0.5, cz as f64 + 0.5);
                let d_box = (p - cell_center).abs();
                let box_inf = d_box.x.max(d_box.y).max(d_box.z);
                if box_inf >= 1.46 {
                    continue;
                }

                let u_rad = hash_to_unit(h3);
                let r_frac = r_min + (r_max - r_min) * (u_rad * u_rad);
                let radius_unit = r_frac / cell_frequency;
                let outer_unit = radius_unit * (1.0 + rim_w);
                let chord_sq = (dir - center_dir).length_squared();
                if chord_sq >= outer_unit * outer_unit {
                    continue;
                }

                // Scale crater depth linearly with crater diameter (physical depth-to-diameter ratio ~0.18-0.25)
                // so small craters stay realistic bowls rather than vertical 50 deg shafts!
                let depth_scale = (r_frac / r_max.max(0.1)).clamp(0.28, 1.0);
                // Aged oblique impacts: mild elliptical compression, softened cavity
                // and a central uplift on large, complex impacts. All terms taper inside
                // the existing finite support, so overlapping rims cross cells smoothly.
                let ellipse = (dir - center_dir).dot(axis) / radius_unit;
                let age = hash_to_unit(splitmix64(h3));
                let x = (chord_sq / (radius_unit * radius_unit) + 0.26 * age * ellipse * ellipse).sqrt();
                let cavity = x * x - 1.0;
                let rim_x = (x - 1.0 - rim_w).min(0.0);
                let rim_shape = ((rim_x * rim_x) / (rim_w * rim_w)) * rim_ratio;
                let crater_shape = smooth_min(smooth_max(cavity, floor_h, k_smooth), rim_shape, k_smooth);
                let edge_fade = 1.0 - smoothstep(1.0 + rim_w * 0.72, 1.0 + rim_w, x);
                let shell_fade = 1.0 - smoothstep(shell_tol * 0.55, shell_tol, radial_err);
                let win_fade = 1.0 - smoothstep(1.10, 1.46, box_inf);
                let w = edge_fade * shell_fade * win_fade;

                let uplift = 0.15 * smoothstep(0.66, 0.92, depth_scale)
                    * (1.0 - smoothstep(0.0, 0.32, x));
                total_delta_m += (crater_shape + uplift) * (eff_depth_m * depth_scale)
                    * w * (1.0 - 0.31 * age);
                max_rim_factor = max_rim_factor.max(smoothstep(0.70, 0.98, x) * w);
            }
        }
    }

    (total_delta_m, max_rim_factor.clamp(0.0, 1.0) as f32)
}

#[inline]
fn soft_bound(h: f64, lo: f64, hi: f64, upper: bool) -> f64 {
    let knee = ((hi - lo).max(1.0) * 0.08).clamp(40.0, if upper { 320.0 } else { 280.0 });
    if upper {
        let th = hi - knee;
        if h > th { (hi - knee / (1.0 + (h - th) / knee)).min(hi) } else { h }
    } else {
        let th = lo + knee;
        if h < th { (lo + knee / (1.0 + (th - h) / knee)).max(lo) } else { h }
    }
}

fn evaluate_profile(body: &BodyDef, profile: &TerrainProfile, dir: DVec3, pad: DVec3) -> TerrainSample {
    let mut h = profile.base_elevation_m;
    let mut ocean_depth_m = 0.0_f64;
    let mut has_continents = false;
    let mut flat_keep = 1.0_f64;
    let mut crater_rim = 0.0_f32;
    let mut canyon_factor = 0.0_f32;
    let mut polar_ice = 0.0_f32;
    let mut mountain_factor = 0.0_f32;

    for (mod_idx, modifier) in profile.mods.iter().enumerate() {
        let mod_seed = splitmix64(
            profile.seed.wrapping_add(((mod_idx as u64) + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15)),
        );
        match *modifier {
            TerrainMod::Continents {
                frequency, octaves, amplitude_m, sea_bias, ocean_floor_depth_m,
            } => {
                has_continents = true;
                let n = fbm3_f64(dir * frequency, octaves, 2.05, 0.5, mod_seed) + sea_bias;
                let land_t = smoothstep(-0.08, 0.08, n);
                let floor_scale = ocean_floor_depth_m.max(amplitude_m * 0.5);
                let scale = floor_scale * (1.0 - land_t) + amplitude_m * land_t;
                h += n * scale;
            }
            TerrainMod::MareBasins { frequency, octaves, amplitude_m, bias } => {
                let n = fbm3_f64(dir * frequency, octaves, 2.0, 0.52, mod_seed) + bias;
                h += (smoothstep(-0.45, 0.35, n) - 0.5) * amplitude_m;
            }
            TerrainMod::Craters {
                cell_frequency, radius_min_frac, radius_max_frac, depth_m,
                rim_height_m, rim_width, floor_flatness, smoothness, seed_offset,
            } => {
                let cseed = splitmix64(mod_seed ^ seed_offset.wrapping_mul(0xD6E8_FEB8_6659_FD93));
                let (delta_m, rim) = sample_voronoi_craters(
                    dir, cell_frequency, radius_min_frac, radius_max_frac, depth_m,
                    rim_height_m, rim_width, floor_flatness, smoothness, cseed,
                );
                h += delta_m;
                crater_rim = crater_rim.max(rim);
            }
            TerrainMod::RidgedMountains {
                frequency, octaves, lacunarity, gain, amplitude_m,
                mask_frequency, mask_threshold, min_alt_m, max_alt_m,
            } => {
                // Smooth wide transition band (prevents positive-feedback cliff when crossing min_alt_m on crater walls)
                let alt_mask = smoothstep(min_alt_m - 350.0, min_alt_m + 550.0, h)
                    * (1.0 - smoothstep(max_alt_m - 450.0, max_alt_m + 450.0, h));
                if alt_mask > 1e-4 {
                    let mask_n = fbm3_f64(
                        dir * mask_frequency, 3, 2.0, 0.5,
                        splitmix64(mod_seed ^ 0x1234_5678_9ABC_DEF0),
                    );
                    let region_mask = smoothstep(mask_threshold, mask_threshold + 0.38, mask_n);
                    if region_mask > 1e-4 {
                        let ridge = ridged_fbm3_f64(dir * frequency, octaves, lacunarity, gain, mod_seed);
                        let contrib = ridge * region_mask * alt_mask;
                        h += contrib * amplitude_m;
                        mountain_factor = mountain_factor.max(contrib.clamp(0.0, 1.0) as f32);
                    }
                }
            }
            TerrainMod::Canyons {
                frequency, octaves, band_center, band_half_width, depth_m,
                mask_frequency, mask_threshold,
            } => {
                let hw = band_half_width.max(1e-4);
                let mask_n = fbm3_f64(
                    dir * mask_frequency, 3, 2.0, 0.5,
                    splitmix64(mod_seed ^ 0xCAFE_BABE_DEAD_BEEF),
                );
                let region_mask = smoothstep(mask_threshold, mask_threshold + 0.32, mask_n);
                if region_mask > 1e-4 {
                    let ridge = ridged_fbm3_f64(dir * frequency, octaves, 2.1, 0.5, mod_seed);
                    let raw = 1.0 - smoothstep(0.0, hw, (ridge - band_center).abs());
                    let terrace = raw - 0.08 * (raw * std::f64::consts::TAU * 2.0).sin() * raw;
                    let carved = (terrace * region_mask).clamp(0.0, 1.0);
                    h -= carved * depth_m;
                    canyon_factor = canyon_factor.max(carved as f32);
                }
            }
            TerrainMod::PolarCaps { start_lat, thickness_m, edge_noise_freq, edge_noise_amp } => {
                let lat_deg = dir.y.clamp(-1.0, 1.0).asin().to_degrees().abs();
                let edge_n = fbm3_f64(dir * edge_noise_freq, 3, 2.0, 0.5, mod_seed) * edge_noise_amp;
                let cap_t = smoothstep(start_lat - 3.5, start_lat + 4.5, lat_deg + edge_n);
                if cap_t > 1e-4 {
                    h += cap_t * thickness_m;
                    polar_ice = polar_ice.max(cap_t.clamp(0.0, 1.0) as f32);
                }
            }
            TerrainMod::FlattenSite { radius_flat_m, radius_blend_m, coast_east_m } => {
                let site_alt = body.launch_site.as_ref().map(|s| s.altitude_m).unwrap_or(10.0);
                let east_hat = DVec3::Y.cross(pad).normalize_or(DVec3::NEG_Z);
                let north_hat = pad.cross(east_hat).normalize_or(DVec3::Y);
                let cos_ang = dir.dot(pad).clamp(-1.0, 1.0);
                let arc_dist_m = cos_ang.acos() * body.radius_m;

                if arc_dist_m <= radius_flat_m {
                    h = site_alt;
                    flat_keep = 0.0;
                    ocean_depth_m = 0.0;
                    crater_rim = 0.0;
                    canyon_factor = 0.0;
                    mountain_factor = 0.0;
                    continue;
                }

                let tangent = dir - pad * cos_ang;
                let tang_len = tangent.length();
                let (e_m, n_m) = if tang_len > 1e-12 {
                    let dir_t = tangent / tang_len;
                    (dir_t.dot(east_hat) * arc_dist_m, dir_t.dot(north_hat) * arc_dist_m)
                } else {
                    (0.0, 0.0)
                };

                let ksc_region = 1.0 - smoothstep(28_000.0, 65_000.0, arc_dist_m);
                if ksc_region > 1e-4 {
                    let coast_e = coast_east_m
                        + 850.0 * (n_m * 0.00024).sin()
                        + 420.0 * (n_m * 0.00068 + 1.1).cos()
                        + 125.0 * (n_m * 0.00225 + 0.3).sin()
                        + 48.0 * (n_m * 0.00454 - 0.8).cos()
                        + 14.0 * (n_m * 0.01752).sin();
                    let inland_m = coast_e - e_m;

                    // Continuous beach and shelf. The previous 12 m seabed step
                    // turned the interpolated coastline into a row of grid cells.
                    let local_h = if inland_m <= 0.0 {
                        profile.sea_level_m + inland_m.max(-8000.0) * 0.04
                    } else {
                        let plain_h = profile.sea_level_m + (site_alt-profile.sea_level_m)
                            * (1.0 - (-inland_m / 250.0).exp());
                        let hills_env = smoothstep(radius_flat_m, 6500.0, arc_dist_m)
                            * smoothstep(200.0, 3200.0, inland_m);
                        let hill_wave = 0.5
                            + 0.30 * (e_m * 0.00042 + 0.7).sin() * (n_m * 0.00037 - 0.4).cos()
                            + 0.20 * (e_m * 0.00091 - n_m * 0.00073).sin();
                        plain_h + hills_env * hill_wave.max(0.0) * 260.0
                    };
                    h = h * (1.0 - ksc_region) + local_h * ksc_region;
                    mountain_factor *= (1.0 - ksc_region) as f32;
                }

                let blend_outer = radius_blend_m.max(radius_flat_m + 100.0);
                let flat_blend = 1.0 - smoothstep(radius_flat_m, blend_outer, arc_dist_m);
                flat_keep = flat_keep.min(1.0 - flat_blend);
                if flat_blend > 0.0 {
                    h = h * (1.0 - flat_blend) + site_alt * flat_blend;
                    let keep = (1.0 - flat_blend) as f32;
                    mountain_factor *= keep;
                    crater_rim *= keep;
                    canyon_factor *= keep;
                }
            }
        }
    }

    // Soft-clamp elevation bounds (prevents zero-relief flat spheres on Glacies/Pyros)
    // and determine ocean strictly from Continents profile + `height < sea_level_m`.
    if has_continents {
        h = soft_bound(h, profile.min_elevation_m, profile.max_elevation_m, true);
        if h < profile.sea_level_m {
            let clamped_bed = h.max(profile.min_elevation_m);
            ocean_depth_m = (profile.sea_level_m - clamped_bed).max(0.0);
            h = profile.sea_level_m;
        }
    } else {
        // Gentle low-basin undulation so soft-floored icy/scorched plains stay textured & hilly
        let low_band = 1.0 - smoothstep(profile.min_elevation_m + 30.0, profile.min_elevation_m + 320.0, h);
        if low_band > 1e-4 && flat_keep > 1e-4 {
            let basin_seed = splitmix64(profile.seed ^ 0x4B1D_7F3E_91A5_20C3);
            let undul = (fbm3_f64(dir * 12.0, 3, 2.05, 0.5, basin_seed) * 0.5 + 0.5) * 34.0;
            let fiss = (1.0 - noise3_f64(dir * 29.0, splitmix64(basin_seed)).abs()).powi(2) * 14.0;
            h += (undul + fiss) * low_band * flat_keep;
        }
        h = soft_bound(h, profile.min_elevation_m, profile.max_elevation_m, false);
        h = soft_bound(h, profile.min_elevation_m, profile.max_elevation_m, true);
    }

    // Close-range physical micro-relief octave (~110 m & ~28 m wavelengths, 1.5..8 m amplitude),
    // smoothly attenuated to 0.0 inside FlattenSite (Pad 39A stays exact 10.000 m) and over ocean.
    if flat_keep > 1e-4 && ocean_depth_m <= 0.0 {
        let shore_keep = if has_continents {
            smoothstep(profile.sea_level_m, profile.sea_level_m + 14.0, h)
        } else {
            1.0
        };
        let detail_w = flat_keep * shore_keep;
        if detail_w > 1e-4 {
            let s_mid = splitmix64(profile.seed ^ 0x6A09_E667_F3BC_C908);
            let s_fine = splitmix64(s_mid ^ 0xBB67_AE85_84CA_A73B);
            let f_mid = (body.radius_m / 115.0).clamp(120.0, 8000.0);
            let f_fine = (body.radius_m / 28.0).clamp(500.0, 32000.0);
            let rough_boost = 0.65 + 0.35 * (mountain_factor.max(crater_rim) as f64);
            let micro_m = (noise3_f64(dir * f_mid, s_mid) * 4.2 + noise3_f64(dir * f_fine, s_fine) * 1.8)
                * rough_boost
                * detail_w;
            h = (h + micro_m).clamp(profile.min_elevation_m, profile.max_elevation_m);
            if has_continents && h < profile.sea_level_m {
                h = profile.sea_level_m;
            }
        }
    }

    if polar_ice < 0.01 && profile.biomes.polar_cap_lat < 89.5 {
        let lat_deg = dir.y.clamp(-1.0, 1.0).asin().to_degrees().abs();
        polar_ice = smoothstep(
            profile.biomes.polar_cap_lat - 3.0,
            profile.biomes.polar_cap_lat + 4.0,
            lat_deg,
        ) as f32;
    }

    TerrainSample { height_m: h, ocean_depth_m, crater_rim, canyon_factor, polar_ice, mountain_factor }
}

fn legacy_terrain_height(body: &BodyDef, dir: DVec3, pad: DVec3) -> f64 {
    let site_alt = body.launch_site.as_ref().map(|s| s.altitude_m).unwrap_or(0.0);
    let east_hat = DVec3::Y.cross(pad).normalize_or(DVec3::NEG_Z);
    let north_hat = pad.cross(east_hat).normalize_or(DVec3::Y);
    let cos_ang = dir.dot(pad).clamp(-1.0, 1.0);
    let arc_dist_m = cos_ang.acos() * body.radius_m;

    if body.launch_site.is_some() && arc_dist_m <= 1800.0 {
        return site_alt;
    }
    if body.launch_site.is_none() {
        let h = 35.0
            + 28.0 * (dir.x * 19.0 + dir.z * 13.0).sin() * (dir.y * 17.0).cos()
            + 14.0 * (dir.x * 47.0 - dir.y * 31.0).sin();
        return h.max(0.0);
    }

    let tangent = dir - pad * cos_ang;
    let tang_len = tangent.length();
    let (e_m, n_m) = if tang_len > 1e-12 {
        let dir_t = tangent / tang_len;
        (dir_t.dot(east_hat) * arc_dist_m, dir_t.dot(north_hat) * arc_dist_m)
    } else {
        (0.0, 0.0)
    };

    let coast_e = 4200.0 + 850.0 * (n_m * 0.00024).sin() + 420.0 * (n_m * 0.00068 + 1.1).cos();
    let inland_m = coast_e - e_m;
    if inland_m <= -60.0 {
        return 0.0;
    }
    let plain_h = smoothstep(-60.0, 1200.0, inland_m) * site_alt;
    let hills_env = smoothstep(1800.0, 6500.0, arc_dist_m) * smoothstep(200.0, 3200.0, inland_m);
    let hill_wave = 0.5
        + 0.30 * (e_m * 0.00042 + 0.7).sin() * (n_m * 0.00037 - 0.4).cos()
        + 0.20 * (e_m * 0.00091 - n_m * 0.00073).sin();
    let raw_h = plain_h + hills_env * hill_wave.max(0.0) * 260.0;
    let flat_blend = 1.0 - smoothstep(1800.0, 2400.0, arc_dist_m);
    (raw_h * (1.0 - flat_blend) + site_alt * flat_blend).max(0.0)
}

/// Sample complete procedural terrain elevation + biome feature masks at `dir_body_fixed`.
pub fn terrain_sample_at(
    body: &BodyDef,
    dir_body_fixed: DVec3,
    launchpad_up_body_fixed: DVec3,
) -> TerrainSample {
    let dir = dir_body_fixed.normalize_or(DVec3::X);
    let pad = launchpad_up_body_fixed.normalize_or(DVec3::X);
    if let Some(profile) = body.terrain.as_ref() {
        evaluate_profile(body, profile, dir, pad)
    } else {
        TerrainSample {
            height_m: legacy_terrain_height(body, dir, pad),
            ..TerrainSample::default()
        }
    }
}

/// Deterministic surface terrain height (meters above datum/sea level) at unit `dir_body_fixed`.
pub fn terrain_height_at(
    body: &BodyDef,
    dir_body_fixed: DVec3,
    launchpad_up_body_fixed: DVec3,
) -> f64 {
    terrain_sample_at(body, dir_body_fixed, launchpad_up_body_fixed).height_m
}

/// 4 directional Gerstner wave constants matching `planet_surface.frag` and `terrain.frag`.
pub const GERSTNER_LATTICE_M: f64 = 4096.0;
pub const GERSTNER_WAVE_M: [DVec3; 4] = [
    DVec3::new(131.0, 59.0, -97.0),
    DVec3::new(-89.0, 167.0, 113.0),
    DVec3::new(223.0, -181.0, 263.0),
    DVec3::new(-397.0, 313.0, -271.0),
];
pub const GERSTNER_WAVE_AMP: [f64; 4] = [0.24, 0.17, 0.095, 0.052];
pub const GERSTNER_WAVE_K: [f64; 4] = [0.26592, 0.33810, 0.59738, 0.87989];
pub const GERSTNER_WAVE_L: [f64; 4] = [23.628, 18.584, 10.518, 7.1408];

/// Analytical ocean wave surface elevation (meters relative to mean sea level) and unit
/// normal in body-fixed coordinates, evaluated from the exact 4-wave Gerstner spectrum shared
/// with the shaders.
///
/// Returns `(0.0, body_fixed_pos.normalize())` if `body` has no ocean/atmosphere.
pub fn wave_height_and_normal(body: &BodyDef, body_fixed_pos: DVec3, time_s: f64) -> (f64, DVec3) {
    let up_bf = body_fixed_pos.normalize_or(DVec3::Y);
    if body.atmosphere.is_none() {
        return (0.0, up_bf);
    }
    let g_surface = body.mu_m3_s2 / (body.radius_m * body.radius_m).max(1.0);
    let tau_over_lattice = std::f64::consts::TAU / GERSTNER_LATTICE_M;
    let mut height = 0.0;
    let mut slope_bf = DVec3::ZERO;
    let mut pinch = 0.0;

    for i in 0..4 {
        let kv = GERSTNER_WAVE_M[i] * tau_over_lattice;
        let omega = (g_surface * GERSTNER_WAVE_K[i]).sqrt();
        let ph = kv.dot(body_fixed_pos) - omega * time_s;
        let amp = GERSTNER_WAVE_AMP[i];
        let (sn, cs) = ph.sin_cos();
        height += amp * sn;
        slope_bf += kv * (amp * cs);
        pinch += 0.62 * GERSTNER_WAVE_K[i] * amp * sn;
    }
    slope_bf -= up_bf * slope_bf.dot(up_bf);
    let normal = (up_bf * (1.0 - pinch).max(0.2) - slope_bf).normalize_or(up_bf);
    (height, normal)
}

#[cfg(test)]
mod tests {
    use super::*;
    use sim_data::GameCatalog;
    use std::path::PathBuf;
    use std::sync::Arc;

    fn load_catalog() -> Arc<GameCatalog> {
        let data_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .parent()
            .unwrap()
            .join("data");
        GameCatalog::load_from_dir(data_dir).expect("load solar_lite catalog")
    }

    #[test]
    fn terran_flatten_site_preserves_exact_pad_altitude_and_east_ocean() {
        let catalog = load_catalog();
        let terran = catalog.body("terran").expect("terran body");
        assert!(terran.terrain.is_some(), "terran must have PQS terrain profile");

        let pad = DVec3::X;
        let east = DVec3::Y.cross(pad).normalize();
        let west = -east;

        let s_pad = terrain_sample_at(terran, pad, pad);
        let s_apron = terrain_sample_at(terran, (pad + west * (1200.0 / terran.radius_m)).normalize(), pad);
        let s_edge = terrain_sample_at(terran, (pad + east * (1750.0 / terran.radius_m)).normalize(), pad);
        assert!((s_pad.height_m - 10.0).abs() < 1e-6, "pad height={}", s_pad.height_m);
        assert!((s_apron.height_m - 10.0).abs() < 1e-6, "apron height={}", s_apron.height_m);
        assert!((s_edge.height_m - 10.0).abs() < 1e-6, "edge height={}", s_edge.height_m);

        let dry = terrain_sample_at(terran, (pad + east * (3000.0 / terran.radius_m)).normalize(), pad);
        let wet = terrain_sample_at(terran, (pad + east * (5000.0 / terran.radius_m)).normalize(), pad);
        assert!(dry.height_m > 0.1 && dry.ocean_depth_m == 0.0);
        assert!(wet.height_m == 0.0 && wet.ocean_depth_m > 0.0);
        let s_ocean = terrain_sample_at(terran, (pad + east * (8000.0 / terran.radius_m)).normalize(), pad);
        assert!(s_ocean.height_m.abs() < 1e-6, "east ocean height={}", s_ocean.height_m);
        assert!(s_ocean.ocean_depth_m > 1.0, "east ocean depth={}", s_ocean.ocean_depth_m);

        let h_inland = terrain_height_at(terran, (pad + west * (10000.0 / terran.radius_m)).normalize(), pad);
        assert!(h_inland > 15.0, "inland hills expected > 15 m, got {h_inland:.2}");
    }

    #[test]
    fn selene_voronoi_craters_produce_bowls_and_raised_rims_deterministically() {
        let catalog = load_catalog();
        let selene = catalog.body("selene").expect("selene body");
        assert!(selene.terrain.is_some(), "selene must have PQS terrain profile");

        let pad = DVec3::X;
        let (mut min_h, mut max_h, mut rim_hits) = (f64::INFINITY, f64::NEG_INFINITY, 0usize);
        let n = 1200usize;
        let golden_angle = std::f64::consts::PI * (3.0 - 5.0_f64.sqrt());
        for i in 0..n {
            let y = 1.0 - (i as f64 / (n - 1) as f64) * 2.0;
            let r = (1.0 - y * y).max(0.0).sqrt();
            let theta = golden_angle * (i as f64);
            let dir = DVec3::new(theta.cos() * r, y, theta.sin() * r).normalize();

            let s1 = terrain_sample_at(selene, dir, pad);
            let s2 = terrain_sample_at(selene, dir, pad);
            assert_eq!(s1.height_m.to_bits(), s2.height_m.to_bits(), "must be bit-deterministic");
            min_h = min_h.min(s1.height_m);
            max_h = max_h.max(s1.height_m);
            if s1.crater_rim > 0.35 {
                rim_hits += 1;
            }
        }
        assert!(max_h - min_h > 1200.0, "Selene relief range {:.1} m too flat", max_h - min_h);
        assert!(rim_hits >= 25, "Selene Voronoi rim hits too low: {rim_hits}");
    }

    #[test]
    fn ares_canyons_and_polar_caps_vary_elevation_physically() {
        let catalog = load_catalog();
        let ares = catalog.body("ares").expect("ares body");
        assert!(ares.terrain.is_some(), "ares must have PQS terrain profile");

        let pad = DVec3::X;
        let north_pole = terrain_sample_at(ares, DVec3::Y, pad);
        let south_pole = terrain_sample_at(ares, DVec3::NEG_Y, pad);
        assert!(
            north_pole.polar_ice > 0.8 && south_pole.polar_ice > 0.8,
            "Ares poles must have CO2 caps (N={}, S={})",
            north_pole.polar_ice, south_pole.polar_ice
        );

        let (mut max_canyon, mut canyon_hits) = (0.0_f32, 0usize);
        let (mut min_eq, mut max_eq) = (f64::INFINITY, f64::NEG_INFINITY);
        for lat_i in -4..=4 {
            let lat = (lat_i as f64) * 10.0_f64.to_radians();
            for lon_i in 0..180 {
                let lon = (lon_i as f64) * 2.0_f64.to_radians();
                let dir = DVec3::new(lat.cos() * lon.cos(), lat.sin(), lat.cos() * lon.sin()).normalize();
                let s = terrain_sample_at(ares, dir, pad);
                min_eq = min_eq.min(s.height_m);
                max_eq = max_eq.max(s.height_m);
                max_canyon = max_canyon.max(s.canyon_factor);
                if s.canyon_factor > 0.3 {
                    canyon_hits += 1;
                }
            }
        }
        assert!(max_canyon > 0.45 && canyon_hits >= 10, "Ares canyons weak: max={max_canyon:.2}, hits={canyon_hits}");
        assert!(max_eq - min_eq > 1500.0, "Ares equatorial relief too low: {:.1} m", max_eq - min_eq);
    }

    #[test]
    fn terrain_height_at_is_fast_and_finite_on_all_11_bodies() {
        let catalog = load_catalog();
        assert_eq!(catalog.bodies.len(), 11, "expected all 11 solar_lite bodies");

        let pad = DVec3::X;
        let dirs: Vec<DVec3> = (0..64)
            .map(|i| {
                let t = i as f64;
                DVec3::new((t * 1.13).sin(), (t * 0.71).cos(), (t * 1.97).sin()).normalize()
            })
            .collect();

        for (id, body) in &catalog.bodies {
            for &dir in &dirs {
                let s = terrain_sample_at(body, dir, pad);
                assert!(
                    s.height_m.is_finite()
                        && s.ocean_depth_m.is_finite()
                        && s.crater_rim.is_finite()
                        && s.canyon_factor.is_finite()
                        && s.polar_ice.is_finite()
                        && s.mountain_factor.is_finite(),
                    "non-finite TerrainSample on body {id}: {s:?}"
                );
                assert!(
                    s.height_m >= 0.0
                        || body.terrain.as_ref().is_some_and(|t| s.height_m >= t.min_elevation_m - 1e-6),
                    "out-of-bounds height {} on body {id}",
                    s.height_m
                );
            }
        }
    }

    #[test]
    fn selene_and_pyros_have_zero_voronoi_lattice_cliffs() {
        let catalog = load_catalog();
        let pad = DVec3::X;
        for body_id in ["selene", "pyros"] {
            let body = catalog.body(body_id).expect(body_id);
            let step_rad = 200.0 / body.radius_m;
            let (mut max_jump, mut prev_h) = (0.0_f64, None::<f64>);
            for i in 0..5000usize {
                let s = (i as f64) * step_rad;
                let lat = 0.65 * (s * 0.37).sin();
                let dir = DVec3::new(lat.cos() * s.cos(), lat.sin(), lat.cos() * s.sin()).normalize();
                let h = terrain_height_at(body, dir, pad);
                if let Some(ph) = prev_h { max_jump = max_jump.max((h - ph).abs()); }
                prev_h = Some(h);
            }
            assert!(max_jump < 150.0, "{body_id} cliff jump {max_jump:.2} m over 200 m");
        }
    }

    #[test]
    fn thalassa_has_no_ocean_flag_cliff_and_glacies_pyros_not_flat_clamped() {
        let catalog = load_catalog();
        let pad = DVec3::X;
        let thalassa = catalog.body("thalassa").expect("thalassa");
        let step_rad = 200.0 / thalassa.radius_m;
        let (mut max_jump, mut prev_h) = (0.0_f64, None::<f64>);
        for i in 0..4000usize {
            let s = (i as f64) * step_rad;
            let lat = 0.45 * (s * 0.53).sin();
            let dir = DVec3::new(lat.cos() * s.cos(), lat.sin(), lat.cos() * s.sin()).normalize();
            let h = terrain_height_at(thalassa, dir, pad);
            if let Some(ph) = prev_h { max_jump = max_jump.max((h - ph).abs()); }
            prev_h = Some(h);
        }
        assert!(max_jump < 140.0, "Thalassa shoreline jump too steep: {max_jump:.2} m");

        for body_id in ["glacies", "pyros"] {
            let body = catalog.body(body_id).expect(body_id);
            let (mut near_zero, n, ga) = (0usize, 600usize, std::f64::consts::PI * (3.0 - 5.0_f64.sqrt()));
            for i in 0..n {
                let y = 1.0 - (i as f64 / (n - 1) as f64) * 2.0;
                let r = (1.0 - y * y).max(0.0).sqrt();
                let dir = DVec3::new((ga * i as f64).cos() * r, y, (ga * i as f64).sin() * r).normalize();
                if terrain_height_at(body, dir, pad) < 0.5 { near_zero += 1; }
            }
            assert!(near_zero * 10 < n, "{body_id} flat-clamped: {near_zero}/{n}");
        }
    }
}
