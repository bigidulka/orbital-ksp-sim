//! Procedural KSP-grade aerospace 3D part geometry generator with static CPU mesh caching.
//!
//! Each `PartDef` is tessellated into local-space `MeshVertex` geometry **once** per
//! `(part_id, catalog_revision)` and cached in a `OnceLock<Mutex<HashMap<...>>>`.
//! Every frame, cached local meshes are simply transformed by `part_mat` (with optional tint/highlight
//! overrides for selection, hover, aerodynamic heating, or VAB ghost previews).

use crate::scene::MeshVertex;
use glam::{Mat3, Mat4, Vec3};
use sim_data::{PartCategory, PartDef, PartModule, ShapeKind};
use std::collections::HashMap;
use std::f32::consts::{FRAC_PI_2, PI, TAU};
use std::sync::{Arc, Mutex, OnceLock};

/// Flight-hardware PBR material class IDs packed into `MeshVertex.color[3]`.
///
/// Encoding:
/// `a = 2.0 * (mat_id as f32) + emissive.clamp(0.0, 0.98)`
///
/// Backwards compatibility: legacy vertices with `a in [0.0, 1.0]` decode to
/// `mat_id = floor(a * 0.5) = 0` (`MAT_LEGACY`) and `emissive = a`!
/// In vertex shaders, decode with `flat out int v_mat = int(floor(a_color.a * 0.5 + 1e-4))`
/// and `out float v_emissive = clamp(a_color.a - 2.0 * float(v_mat), 0.0, 1.0)`.
pub mod mat_id {
    pub const MAT_LEGACY: u8 = 0;
    pub const MAT_WHITE_PAINT: u8 = 1;
    pub const MAT_SOFI_FOAM: u8 = 2;
    pub const MAT_STAINLESS: u8 = 3;
    pub const MAT_ALUMINUM: u8 = 4;
    pub const MAT_NOZZLE_METAL: u8 = 5;
    pub const MAT_HEATSHIELD: u8 = 6;
    pub const MAT_GOLD_FOIL: u8 = 7;
    pub const MAT_THERMAL_BLANKET: u8 = 8;
    pub const MAT_SOLAR_GLASS: u8 = 9;
    pub const MAT_CONCRETE: u8 = 10;
    pub const MAT_TOWER_STEEL: u8 = 11;
    pub const MAT_REGOLITH: u8 = 12;
    pub const MAT_EMISSIVE_LAMP: u8 = 13;
    pub const MAT_NOZZLE_INNER: u8 = 14;
}

pub use mat_id::*;

/// Pack `(mat_id, emissive_01)` into `MeshVertex.color[3]` with zero vertex size overhead.
///
/// Formula:
/// `a = 2.0 * (mat_id.min(15) as f32) + emissive_01.clamp(0.0, 0.98)`
///
/// Legacy `a in [0.0, 1.0]` decodes cleanly as `mat_id = 0` (`MAT_LEGACY`) and `emissive = a`.
#[inline]
pub fn pack_mat_alpha(mat: u8, emissive_01: f32) -> f32 {
    2.0 * (mat.min(15) as f32) + emissive_01.clamp(0.0, 0.98)
}

/// Unpack `MeshVertex.color[3]` back into `(mat_id, emissive_01)` matching the GPU shader decode.
#[inline]
pub fn unpack_mat_alpha(a: f32) -> (u8, f32) {
    let mat = ((a * 0.5 + 1e-4).floor() as i32).clamp(0, 15) as u8;
    let em = (a - 2.0 * (mat as f32)).clamp(0.0, 1.0);
    (mat, em)
}

/// Resolve the primary hull material ID from `PartDef::material` (with smart category fallbacks).
pub fn resolve_body_material(def: &PartDef) -> u8 {
    if let Some(m) = def.material.as_deref() {
        return match m.trim().to_ascii_lowercase().as_str() {
            "white_paint" | "paint" => MAT_WHITE_PAINT,
            "sofi_foam" | "foam" | "cryo_foam" => MAT_SOFI_FOAM,
            "stainless" | "steel" => MAT_STAINLESS,
            "aluminum" | "aluminium" => MAT_ALUMINUM,
            "nozzle_metal" | "inconel" | "titanium" => MAT_NOZZLE_METAL,
            "heatshield" | "ablator" | "tps" => MAT_HEATSHIELD,
            "gold_foil" | "kapton" | "mli" => MAT_GOLD_FOIL,
            "thermal_blanket" | "blanket" => MAT_THERMAL_BLANKET,
            "solar_glass" | "glass" => MAT_SOLAR_GLASS,
            "concrete" => MAT_CONCRETE,
            "tower_steel" => MAT_TOWER_STEEL,
            "regolith" | "ground" => MAT_REGOLITH,
            "emissive_lamp" | "lamp" => MAT_EMISSIVE_LAMP,
            "nozzle_inner" => MAT_NOZZLE_INNER,
            _ => MAT_WHITE_PAINT,
        };
    }
    match def.category {
        PartCategory::Engine => MAT_NOZZLE_METAL,
        PartCategory::Pod => MAT_WHITE_PAINT,
        PartCategory::Tank => {
            if def.color_rgb[0] > 0.70 && def.color_rgb[1] < 0.56 && def.color_rgb[2] < 0.30 {
                MAT_SOFI_FOAM
            } else {
                MAT_WHITE_PAINT
            }
        }
        PartCategory::Decoupler => MAT_ALUMINUM,
        PartCategory::Aero => MAT_WHITE_PAINT,
        PartCategory::Utility => MAT_ALUMINUM,
    }
}

/// Cached local-space mesh for one `PartDef`.
#[derive(Debug, Clone)]
pub struct CachedPartMesh {
    pub vertices: Vec<MeshVertex>,
}

/// Optional per-instance visual override applied when stamping a cached mesh into a frame buffer.
#[derive(Debug, Clone, Copy)]
pub enum MeshTint {
    /// Normal lit spacecraft rendering.
    None,
    /// Subtle warm-gold selection highlight in VAB.
    Selected,
    /// Crisp cyan-green hover outline/highlight in VAB.
    Hovered,
    /// Reentry/aero heating glow (`0.0..=1.0`).
    Heat(f32),
    /// Translucent-feel glowing green/red VAB placement ghost.
    Ghost { valid: bool },
}

static PART_MESH_CACHE: OnceLock<Mutex<HashMap<(String, u64), Arc<CachedPartMesh>>>> =
    OnceLock::new();

fn mesh_cache() -> &'static Mutex<HashMap<(String, u64), Arc<CachedPartMesh>>> {
    PART_MESH_CACHE.get_or_init(|| Mutex::new(HashMap::new()))
}

/// Retrieve (or generate & cache) the local-space KSP-grade mesh for `(def.id, catalog_rev)`.
pub fn get_or_build_part_mesh(def: &PartDef, catalog_rev: u64) -> Arc<CachedPartMesh> {
    let key = (def.id.clone(), catalog_rev);
    if let Ok(guard) = mesh_cache().lock() {
        if let Some(cached) = guard.get(&key) {
            return Arc::clone(cached);
        }
    }

    let built = Arc::new(build_part_mesh_local(def));
    if let Ok(mut guard) = mesh_cache().lock() {
        // Guard against unbounded cache growth across many hot-reloads
        if guard.len() > 512 {
            guard.retain(|(_, rev), _| *rev == catalog_rev);
        }
        guard.insert(key, Arc::clone(&built));
    }
    built
}

/// Stamp a cached local-space part mesh into `out` transformed by `part_mat` with optional tint.
pub fn stamp_cached_mesh(
    out: &mut Vec<MeshVertex>,
    cached: &CachedPartMesh,
    part_mat: Mat4,
    tint: MeshTint,
) {
    let normal_mat = Mat3::from_mat4(part_mat);
    out.reserve(cached.vertices.len());
    for v in &cached.vertices {
        let pos = part_mat.transform_point3(Vec3::from_array(v.pos));
        let normal = (normal_mat * Vec3::from_array(v.normal)).normalize_or(Vec3::Y);
        let color = apply_tint(v.color, tint);
        out.push(MeshVertex {
            pos: pos.to_array(),
            normal: normal.to_array(),
            color,
        });
    }
}

#[inline]
fn apply_tint(c: [f32; 4], tint: MeshTint) -> [f32; 4] {
    let (mat, em) = unpack_mat_alpha(c[3]);
    match tint {
        MeshTint::None => c,
        MeshTint::Selected => [
            (c[0] * 0.68 + 0.34).min(1.0),
            (c[1] * 0.72 + 0.28).min(1.0),
            (c[2] * 0.52 + 0.08).min(1.0),
            pack_mat_alpha(mat, (em + 0.14).min(0.65)),
        ],
        MeshTint::Hovered => [
            (c[0] * 0.75 + 0.14).min(1.0),
            (c[1] * 0.82 + 0.24).min(1.0),
            (c[2] * 0.85 + 0.24).min(1.0),
            pack_mat_alpha(mat, (em + 0.12).min(0.55)),
        ],
        MeshTint::Heat(h) => {
            if h <= 0.02 {
                c
            } else {
                [
                    (c[0] + h * 0.75).min(1.0),
                    (c[1] * (1.0 - h * 0.38) + h * 0.24).min(1.0),
                    (c[2] * (1.0 - h * 0.68)).min(1.0),
                    pack_mat_alpha(mat, (em + h * 0.35).min(0.98)),
                ]
            }
        }
        MeshTint::Ghost { valid } => {
            let luma = (c[0] * 0.3 + c[1] * 0.59 + c[2] * 0.11).clamp(0.25, 0.95);
            if valid {
                [0.18 * luma + 0.08, 0.88 * luma + 0.16, 0.42 * luma + 0.10, 0.52]
            } else {
                [0.95 * luma + 0.14, 0.20 * luma + 0.04, 0.18 * luma + 0.04, 0.55]
            }
        }
    }
}

/// Build the full detailed local-space mesh for a `PartDef`.
/// If the part TOML specifies `mesh = "assets/foo.glb"`, loads the external binary glTF 2.0
/// model directly (with clean fallback to procedural aerospace geometry if file is missing).
pub fn build_part_mesh_local(def: &PartDef) -> CachedPartMesh {
    if let Some(ref mesh_rel) = def.mesh {
        let p = std::path::Path::new(mesh_rel);
        let candidate = if p.is_absolute() || p.exists() {
            p.to_path_buf()
        } else {
            let data_rel = std::path::Path::new("data").join(p);
            if data_rel.exists() {
                data_rel
            } else {
                std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                    .parent()
                    .and_then(|d| d.parent())
                    .map(|d| d.join("data").join(p))
                    .unwrap_or(data_rel)
            }
        };
        if let Ok(glb_verts) = crate::glb_loader::load_glb_file(
            &candidate,
            def.color_rgb,
            def.mesh_scale.max(0.01),
        ) {
            if !glb_verts.is_empty() {
                return CachedPartMesh { vertices: glb_verts };
            }
        }
    }

    let mut verts = Vec::with_capacity(2400);
    match def.category {
        PartCategory::Pod => build_pod_or_probe(&mut verts, def),
        PartCategory::Tank => build_propellant_tank(&mut verts, def),
        PartCategory::Engine => build_engine(&mut verts, def),
        PartCategory::Decoupler => build_decoupler(&mut verts, def),
        PartCategory::Aero => build_aero_part(&mut verts, def),
        PartCategory::Utility => build_utility_part(&mut verts, def),
    }
    CachedPartMesh { vertices: verts }
}

// ============================================================================
// Color utilities
// ============================================================================

#[inline]
fn rgba_mat(c: [f32; 3], mat: u8, emissive: f32) -> [f32; 4] {
    [c[0], c[1], c[2], pack_mat_alpha(mat, emissive)]
}

#[inline]
fn lathe_segs(radius: f32) -> usize {
    if radius >= 0.45 {
        32
    } else {
        24
    }
}

#[inline]
fn shade(c: [f32; 3], k: f32) -> [f32; 3] {
    [
        (c[0] * k).clamp(0.0, 1.0),
        (c[1] * k).clamp(0.0, 1.0),
        (c[2] * k).clamp(0.0, 1.0),
    ]
}

#[inline]
fn mix3(a: [f32; 3], b: [f32; 3], t: f32) -> [f32; 3] {
    let u = 1.0 - t;
    [
        (a[0] * u + b[0] * t).clamp(0.0, 1.0),
        (a[1] * u + b[1] * t).clamp(0.0, 1.0),
        (a[2] * u + b[2] * t).clamp(0.0, 1.0),
    ]
}

// ============================================================================
// 1. Command Pods & Probes
// ============================================================================

fn build_pod_or_probe(verts: &mut Vec<MeshVertex>, def: &PartDef) {
    let rt = def.dimensions.radius_top as f32;
    let rb = def.dimensions.radius_bottom as f32;
    let h = def.dimensions.height as f32;
    let has_monoprop = def.modules.iter().any(|m| {
        matches!(m, PartModule::Tank { capacities } if capacities.contains_key("monoprop"))
    });
    let is_probe = def.dimensions.kind == ShapeKind::Cylinder && h < rt * 1.15 && !has_monoprop;
    let is_lander_can = def.dimensions.kind == ShapeKind::Cylinder && !is_probe;

    if is_probe {
        build_avionics_probe(verts, def, rt, rb, h);
    } else if is_lander_can {
        build_lander_can(verts, def, rt, rb, h);
    } else {
        build_crew_capsule(verts, def, rt, rb, h);
    }
}

fn build_crew_capsule(verts: &mut Vec<MeshVertex>, def: &PartDef, rt: f32, rb: f32, h: f32) {
    let hh = h * 0.5;
    let hull_mat = resolve_body_material(def);
    let hull = def.color_rgb;
    let dark_tile = [0.14, 0.15, 0.17];
    let collar_metal = shade(def.accent_rgb, 1.15);
    let bezel_col = [0.13, 0.15, 0.19];
    let glass_col = [0.16, 0.38, 0.58];
    let hatch_col = mix3(hull, [0.32, 0.35, 0.40], 0.45);
    let rcs_metal = [0.76, 0.78, 0.82];
    let nozzle_dark = [0.12, 0.13, 0.15];
    let segs = lathe_segs(rb);
    // Keep lathe + detail crisp at close range while staying cleanly inside the <= 900 tris/part budget.
    let profile: [(f32, f32, [f32; 4]); 6] = [
        (-hh, rb * 0.985, rgba_mat(dark_tile, MAT_HEATSHIELD, 0.0)),
        (-hh + h * 0.13, rb * 1.005, rgba_mat(dark_tile, MAT_HEATSHIELD, 0.0)),
        (-hh + h * 0.16, rb * 0.995, rgba_mat(shade(hull, 0.88), hull_mat, 0.0)),
        (-hh + h * 0.50, rb * 0.72 + rt * 0.28, rgba_mat(hull, hull_mat, 0.0)),
        (-hh + h * 0.85, rb * 0.24 + rt * 0.76, rgba_mat(shade(hull, 0.94), hull_mat, 0.0)),
        (hh, rt.max(0.04), rgba_mat(collar_metal, MAT_ALUMINUM, 0.0)),
    ];
    push_lathe_profile(verts, Mat4::IDENTITY, &profile, segs, true, true);

    // Helper: interpolate capsule radius at normalized height t in [0, 1]
    let radius_at = |t: f32| -> f32 {
        let y = -hh + h * t;
        for w in profile.windows(2) {
            if y >= w[0].0 && y <= w[1].0 {
                let f = ((y - w[0].0) / (w[1].0 - w[0].0).max(1e-4)).clamp(0.0, 1.0);
                return w[0].1 * (1.0 - f) + w[1].1 * f;
            }
        }
        rb * (1.0 - t) + rt * t
    };

    // Upper machined docking collar ring + recessed hatch lip (when top isn't a sharp nose tip)
    if rt > 0.22 {
        let collar_h = (h * 0.07).clamp(0.06, 0.14);
        let collar_m = Mat4::from_translation(Vec3::new(0.0, hh - collar_h * 0.4, 0.0));
        push_cylinder_open(
            verts,
            collar_m,
            rt * 1.055,
            rt * 1.055,
            collar_h,
            12,
            rgba_mat([0.46, 0.49, 0.54], MAT_ALUMINUM, 0.0),
            rgba_mat([0.36, 0.39, 0.44], MAT_ALUMINUM, 0.0),
        );
    }

    // Recessed cockpit window panes with beveled metallic bezels (front +Z and twin angled side panes)
    let win_t = if def.dimensions.kind == ShapeKind::Cone {
        0.58
    } else {
        0.52
    };
    let win_y = -hh + h * win_t;
    let r_lo = radius_at(win_t - 0.09);
    let r_hi = radius_at(win_t + 0.09);
    let slope_tilt = ((r_lo - r_hi) / (h * 0.18).max(0.05)).atan();
    let win_r = radius_at(win_t);
    let win_w = (rb * 0.34).clamp(0.16, 0.44);
    let win_h = (h * 0.20).clamp(0.18, 0.42);
    let win_angles: &[f32] = if rb >= 1.0 {
        &[0.0, 0.56, -0.56]
    } else {
        &[0.0, 0.68, -0.68]
    };
    for &ang in win_angles {
        let dir = Vec3::new(ang.sin(), 0.0, ang.cos());
        let pos = Vec3::new(dir.x * (win_r - 0.01), win_y, dir.z * (win_r - 0.01));
        let frame_mat = Mat4::from_translation(pos)
            * Mat4::from_rotation_y(ang)
            * Mat4::from_rotation_x(-slope_tilt);
        // Dark machined metallic bezel frame with chamfered highlight edge
        push_beveled_box(
            verts,
            frame_mat,
            Vec3::new(win_w, win_h, 0.065),
            0.012,
            rgba_mat(bezel_col, MAT_ALUMINUM, 0.0),
        );
        // Slightly raised recessed blue-tinted cockpit glass pane
        let glass_mat = frame_mat * Mat4::from_translation(Vec3::new(0.0, 0.0, 0.022));
        push_box(
            verts,
            glass_mat,
            Vec3::new(win_w * 0.76, win_h * 0.72, 0.035),
            rgba_mat(glass_col, MAT_SOLAR_GLASS, 0.22),
        );
    }

    // Side EVA crew hatch frame on the -Z back/side face
    let hatch_t = 0.38;
    let hatch_y = -hh + h * hatch_t;
    let hatch_r = radius_at(hatch_t);
    let hatch_slope = ((radius_at(hatch_t - 0.10) - radius_at(hatch_t + 0.10)) / (h * 0.20).max(0.05)).atan();
    let hatch_mat = Mat4::from_translation(Vec3::new(0.0, hatch_y, -(hatch_r - 0.01)))
        * Mat4::from_rotation_y(PI)
        * Mat4::from_rotation_x(-hatch_slope);
    push_beveled_box(
        verts,
        hatch_mat,
        Vec3::new((rb * 0.42).clamp(0.22, 0.56), (h * 0.34).clamp(0.28, 0.64), 0.055),
        0.014,
        rgba_mat(hatch_col, MAT_ALUMINUM, 0.0),
    );
    push_box(
        verts,
        hatch_mat * Mat4::from_translation(Vec3::new(0.0, (h * 0.04).min(0.09), 0.025)),
        Vec3::new((rb * 0.18).clamp(0.10, 0.24), (h * 0.09).clamp(0.08, 0.16), 0.03),
        rgba_mat(glass_col, MAT_SOLAR_GLASS, 0.18),
    );

    // 4 RCS thruster quads mounted around the upper shoulder
    let rcs_t = 0.72;
    let rcs_y = -hh + h * rcs_t;
    let rcs_r = radius_at(rcs_t) + 0.02;
    let pod_scale = (rb / 0.625).clamp(0.75, 1.65);
    for k in 0..4 {
        let ang = FRAC_PI_2 * (k as f32) + PI * 0.25;
        let dir = Vec3::new(ang.cos(), 0.0, ang.sin());
        let rcs_mat = Mat4::from_translation(Vec3::new(dir.x * rcs_r, rcs_y, dir.z * rcs_r))
            * Mat4::from_rotation_y(-ang);
        // Thruster block housing (beveled stainless)
        push_beveled_box(
            verts,
            rcs_mat,
            Vec3::new(0.075 * pod_scale, 0.095 * pod_scale, 0.085 * pod_scale),
            0.012,
            rgba_mat(rcs_metal, MAT_STAINLESS, 0.0),
        );
        // Up/down tiny thruster nozzles
        for sy in [-1.0_f32, 1.0] {
            let nm = rcs_mat
                * Mat4::from_translation(Vec3::new(0.02 * pod_scale, sy * 0.068 * pod_scale, 0.0));
            push_cylinder_open(
                verts,
                nm,
                if sy > 0.0 { 0.024 * pod_scale } else { 0.012 * pod_scale },
                if sy > 0.0 { 0.012 * pod_scale } else { 0.024 * pod_scale },
                0.048 * pod_scale,
                5,
                rgba_mat(nozzle_dark, MAT_NOZZLE_METAL, 0.0),
                rgba_mat(nozzle_dark, MAT_NOZZLE_METAL, 0.0),
            );
        }
    }
}

fn build_lander_can(verts: &mut Vec<MeshVertex>, def: &PartDef, rt: f32, rb: f32, h: f32) {
    let hh = h * 0.5;
    let hull_mat = resolve_body_material(def);
    let hull = def.color_rgb;
    let foil_gold = def.accent_rgb;
    let frame_dark = [0.20, 0.22, 0.26];
    let glass_col = [0.16, 0.42, 0.64];

    // Octagonal cabin pressure vessel with chamfered top & bottom bulkheads + Kapton gold skirt
    let profile: [(f32, f32, [f32; 4]); 6] = [
        (-hh, rb * 0.88, rgba_mat(frame_dark, MAT_ALUMINUM, 0.0)),
        (-hh + h * 0.12, rb, rgba_mat(foil_gold, MAT_GOLD_FOIL, 0.0)),
        (-hh + h * 0.26, rb * 1.01, rgba_mat(hull, hull_mat, 0.0)),
        (hh - h * 0.22, rt * 1.01, rgba_mat(hull, hull_mat, 0.0)),
        (hh - h * 0.10, rt, rgba_mat(frame_dark, MAT_ALUMINUM, 0.0)),
        (hh, rt * 0.84, rgba_mat(frame_dark, MAT_ALUMINUM, 0.0)),
    ];
    push_lathe_profile(verts, Mat4::IDENTITY, &profile, 8, true, true);

    // 4 vertical corner structural ribs + 4 beveled RCS pods
    for k in 0..4 {
        let ang = FRAC_PI_2 * (k as f32) + PI * 0.25;
        let rib_m = Mat4::from_translation(Vec3::new(ang.cos() * rb * 0.98, 0.0, ang.sin() * rb * 0.98))
            * Mat4::from_rotation_y(-ang);
        push_beveled_box(verts, rib_m, Vec3::new(0.08, h * 0.74, 0.11), 0.014, rgba_mat(frame_dark, MAT_ALUMINUM, 0.0));
        let rcs_m = Mat4::from_translation(Vec3::new(ang.cos() * (rb + 0.04), hh * 0.55, ang.sin() * (rb + 0.04)))
            * Mat4::from_rotation_y(-ang);
        push_beveled_box(verts, rcs_m, Vec3::new(0.09, 0.11, 0.09), 0.014, rgba_mat([0.78, 0.80, 0.84], MAT_STAINLESS, 0.0));
    }

    // Twin forward downward-angled lander observation windows (+Z)
    for sx in [-1.0_f32, 1.0] {
        let w_mat = Mat4::from_translation(Vec3::new(sx * rb * 0.30, h * 0.08, rb * 0.93))
            * Mat4::from_rotation_y(sx * 0.22)
            * Mat4::from_rotation_x(0.16);
        push_beveled_box(verts, w_mat, Vec3::new(rb * 0.34, h * 0.26, 0.07), 0.012, rgba_mat(frame_dark, MAT_ALUMINUM, 0.0));
        push_box(
            verts,
            w_mat * Mat4::from_translation(Vec3::new(0.0, 0.0, 0.024)),
            Vec3::new(rb * 0.26, h * 0.19, 0.035),
            rgba_mat(glass_col, MAT_SOLAR_GLASS, 0.24),
        );
    }

    // Top docking port collar ring
    push_cylinder_open(
        verts,
        Mat4::from_translation(Vec3::new(0.0, hh - 0.04, 0.0)),
        rt * 0.62,
        rt * 0.68,
        0.10,
        24,
        rgba_mat([0.52, 0.55, 0.60], MAT_STAINLESS, 0.0),
        rgba_mat([0.34, 0.37, 0.42], MAT_ALUMINUM, 0.0),
    );
}

fn build_avionics_probe(verts: &mut Vec<MeshVertex>, def: &PartDef, rt: f32, rb: f32, h: f32) {
    let hh = h * 0.5;
    let gold_foil = [
        (def.color_rgb[0] * 0.85 + 0.15).min(1.0),
        (def.color_rgb[1] * 0.85 + 0.10).min(1.0),
        (def.color_rgb[2] * 0.70).clamp(0.0, 1.0),
    ];
    let frame = def.accent_rgb;
    let dish_col = [0.84, 0.86, 0.90];
    let led_green = [0.22, 0.96, 0.46];
    let led_amber = [1.0, 0.72, 0.14];

    // Octagonal Kapton MLI foil bus with top & bottom machined flange rings
    let profile: [(f32, f32, [f32; 4]); 6] = [
        (-hh, rb * 0.92, rgba_mat(frame, MAT_ALUMINUM, 0.0)),
        (-hh + h * 0.14, rb, rgba_mat(frame, MAT_ALUMINUM, 0.0)),
        (-hh + h * 0.20, rb * 0.96, rgba_mat(gold_foil, MAT_GOLD_FOIL, 0.0)),
        (hh - h * 0.20, rt * 0.96, rgba_mat(gold_foil, MAT_GOLD_FOIL, 0.0)),
        (hh - h * 0.14, rt, rgba_mat(frame, MAT_ALUMINUM, 0.0)),
        (hh, rt * 0.92, rgba_mat(frame, MAT_ALUMINUM, 0.0)),
    ];
    push_lathe_profile(verts, Mat4::IDENTITY, &profile, 8, true, true);

    // 8 octagonal avionics vertical corner ribs
    for k in 0..8 {
        let ang = TAU * (k as f32) / 8.0 + PI / 8.0;
        let m = Mat4::from_translation(Vec3::new(ang.cos() * rb * 0.96, 0.0, ang.sin() * rb * 0.96))
            * Mat4::from_rotation_y(-ang);
        push_beveled_box(verts, m, Vec3::new(0.045, h * 0.82, 0.045), 0.008, rgba_mat(frame, MAT_ALUMINUM, 0.0));
    }

    // Side high-gain telemetry dish + whip antenna mast
    let dish_anchor = Mat4::from_translation(Vec3::new(rb * 1.02, 0.0, 0.0))
        * Mat4::from_rotation_z(-FRAC_PI_2);
    push_cylinder_open(
        verts,
        dish_anchor * Mat4::from_translation(Vec3::new(0.0, 0.08, 0.0)),
        0.025,
        0.035,
        0.16,
        10,
        rgba_mat(frame, MAT_ALUMINUM, 0.0),
        rgba_mat(frame, MAT_ALUMINUM, 0.0),
    );
    push_cylinder_open(
        verts,
        dish_anchor * Mat4::from_translation(Vec3::new(0.0, 0.19, 0.0)),
        rb * 0.42,
        0.05,
        0.09,
        20,
        rgba_mat(dish_col, MAT_WHITE_PAINT, 0.0),
        rgba_mat(shade(dish_col, 0.78), MAT_ALUMINUM, 0.0),
    );

    // Opposite-side whip antenna mast
    let whip_mat = Mat4::from_translation(Vec3::new(-rb * 0.94, hh * 0.45, 0.0))
        * Mat4::from_rotation_z(0.28);
    push_cylinder_open(
        verts,
        whip_mat,
        0.012,
        0.022,
        h * 1.35,
        8,
        rgba_mat([0.78, 0.80, 0.84], MAT_STAINLESS, 0.0),
        rgba_mat(frame, MAT_ALUMINUM, 0.0),
    );

    // Emissive HDR status LEDs on +Z avionics panel
    push_box(
        verts,
        Mat4::from_translation(Vec3::new(-0.07, 0.0, rb * 0.98)),
        Vec3::new(0.05, 0.05, 0.03),
        rgba_mat(led_green, MAT_EMISSIVE_LAMP, 0.90),
    );
    push_box(
        verts,
        Mat4::from_translation(Vec3::new(0.07, 0.0, rb * 0.98)),
        Vec3::new(0.05, 0.05, 0.03),
        rgba_mat(led_amber, MAT_EMISSIVE_LAMP, 0.85),
    );
}

// ============================================================================
// 2. Propellant Tanks
// ============================================================================

fn build_propellant_tank(verts: &mut Vec<MeshVertex>, def: &PartDef) {
    let rt = def.dimensions.radius_top as f32;
    let rb = def.dimensions.radius_bottom as f32;
    let r = rt.max(rb);
    let h = def.dimensions.height as f32;
    let hh = h * 0.5;

    let is_rp1 = def.modules.iter().any(|m| {
        matches!(m, PartModule::Tank { capacities } if capacities.contains_key("rp1"))
    });
    let is_monoprop_torus = def.modules.iter().any(|m| {
        matches!(m, PartModule::Tank { capacities } if capacities.contains_key("monoprop") && !capacities.contains_key("lox"))
    });
    let is_heavy = r >= 1.20;

    let base_hull = if is_rp1 && h >= 5.0 {
        // Warm Saturn/STS cryo orange-foam / off-white booster distinction while honoring palette
        mix3(def.color_rgb, [0.84, 0.46, 0.20], 0.58)
    } else {
        def.color_rgb
    };
    let hull_mat = if def.material.is_some() {
        resolve_body_material(def)
    } else if is_rp1 && h >= 5.0 {
        MAT_SOFI_FOAM
    } else {
        resolve_body_material(def)
    };
    let accent = def.accent_rgb;
    let flange_metal = [0.30, 0.33, 0.38];
    let dark_roll = [0.14, 0.16, 0.20];
    let pipe_metal = [0.68, 0.72, 0.76];
    let segs = lathe_segs(r);

    if is_monoprop_torus {
        // Compact pressurized hydrazine / deep-space toroidal tank assembly
        let profile: [(f32, f32, [f32; 4]); 6] = [
            (-hh, rb * 0.88, rgba_mat(flange_metal, MAT_ALUMINUM, 0.0)),
            (-hh + h * 0.16, rb * 1.02, rgba_mat(base_hull, hull_mat, 0.0)),
            (-hh + h * 0.46, r * 1.04, rgba_mat(accent, MAT_WHITE_PAINT, 0.0)),
            (hh - h * 0.46, r * 1.04, rgba_mat(accent, MAT_WHITE_PAINT, 0.0)),
            (hh - h * 0.16, rt * 1.02, rgba_mat(base_hull, hull_mat, 0.0)),
            (hh, rt * 0.88, rgba_mat(flange_metal, MAT_ALUMINUM, 0.0)),
        ];
        push_lathe_profile(verts, Mat4::IDENTITY, &profile, segs, true, true);
        // 4 external spherical pressure COPV bottles wrapped in gold Kapton foil
        for k in 0..4 {
            let ang = FRAC_PI_2 * (k as f32) + PI * 0.25;
            let p = Vec3::new(ang.cos() * r * 0.86, 0.0, ang.sin() * r * 0.86);
            push_octa_sphere(verts, p, (h * 0.30).min(r * 0.32), rgba_mat([0.82, 0.74, 0.36], MAT_GOLD_FOIL, 0.0));
        }
        return;
    }

    // Domed top/bottom bulkheads + machined docking flange rings (6-ring 32-seg lathe)
    let dome_h = (h * 0.065).clamp(0.08, 0.34);
    let profile: [(f32, f32, [f32; 4]); 6] = [
        (-hh, rb * 0.94, rgba_mat(flange_metal, MAT_ALUMINUM, 0.0)),
        (-hh + dome_h * 0.45, rb * 1.025, rgba_mat(flange_metal, MAT_ALUMINUM, 0.0)),
        (-hh + dome_h, rb, rgba_mat(base_hull, hull_mat, 0.0)),
        (hh - dome_h, rt, rgba_mat(base_hull, hull_mat, 0.0)),
        (hh - dome_h * 0.45, rt * 1.025, rgba_mat(flange_metal, MAT_ALUMINUM, 0.0)),
        (hh, rt * 0.94, rgba_mat(flange_metal, MAT_ALUMINUM, 0.0)),
    ];
    push_lathe_profile(verts, Mat4::IDENTITY, &profile, segs, true, true);

    // Crisp Saturn/Falcon roll-pattern livery bands & cryo accent stripes
    let band_h = (h * 0.095).clamp(0.14, 0.58);
    let y_upper_band = hh - dome_h - band_h * 0.72;
    let y_lower_band = -hh + dome_h + band_h * 0.72;
    let ring_segs = 24usize;

    // Upper accent cryo stripe
    push_cylinder_open(
        verts,
        Mat4::from_translation(Vec3::new(0.0, y_upper_band, 0.0)),
        rt * 1.012,
        rt * 1.012,
        band_h * 0.65,
        ring_segs,
        rgba_mat(accent, MAT_WHITE_PAINT, 0.0),
        rgba_mat(accent, MAT_WHITE_PAINT, 0.0),
    );

    // Lower Saturn-style alternating black-and-white roll-pattern checkered ring
    push_segmented_band(
        verts,
        y_lower_band,
        rb * 1.014,
        band_h,
        16,
        |i| {
            if (i / 2) % 2 == 0 {
                rgba_mat(dark_roll, MAT_WHITE_PAINT, 0.0)
            } else {
                rgba_mat([0.94, 0.94, 0.96], MAT_WHITE_PAINT, 0.0)
            }
        },
    );

    // Mid-tank circumferential structural weld ring / intertank rib on tall tanks
    if h >= 3.0 {
        let mid_h = (h * 0.032).clamp(0.08, 0.22);
        push_cylinder_open(
            verts,
            Mat4::from_translation(Vec3::new(0.0, h * 0.06, 0.0)),
            r * 1.018,
            r * 1.018,
            mid_h,
            ring_segs,
            rgba_mat(shade(flange_metal, 1.15), MAT_STAINLESS, 0.0),
            rgba_mat(shade(flange_metal, 0.92), MAT_STAINLESS, 0.0),
        );
        if is_heavy {
            // Second structural intertank ring for 2.5m/3.75m cores
            push_cylinder_open(
                verts,
                Mat4::from_translation(Vec3::new(0.0, -h * 0.18, 0.0)),
                r * 1.016,
                r * 1.016,
                mid_h * 0.85,
                ring_segs,
                rgba_mat(accent, MAT_ALUMINUM, 0.0),
                rgba_mat(accent, MAT_ALUMINUM, 0.0),
            );
        }
    }

    // Longitudinal external propellant LOX feedline pipe (+X) & avionics cable raceway (-X)
    let pipe_r = (r * 0.065).clamp(0.032, 0.11);
    let pipe_len = (h - dome_h * 2.1).max(0.25);
    push_cylinder_open(
        verts,
        Mat4::from_translation(Vec3::new(r + pipe_r * 0.55, 0.0, 0.0)),
        pipe_r,
        pipe_r,
        pipe_len,
        10,
        rgba_mat(pipe_metal, MAT_STAINLESS, 0.0),
        rgba_mat(shade(pipe_metal, 0.82), MAT_STAINLESS, 0.0),
    );
    // Clamps along the feedline (beveled aluminum brackets)
    let clamp_count = if h >= 5.0 { 3 } else { 2 };
    for c in 0..clamp_count {
        let t = (c as f32 + 0.5) / (clamp_count as f32) - 0.5;
        let cy = t * pipe_len * 0.82;
        push_beveled_box(
            verts,
            Mat4::from_translation(Vec3::new(r + pipe_r * 0.35, cy, 0.0)),
            Vec3::new(pipe_r * 2.2, (h * 0.025).clamp(0.06, 0.16), pipe_r * 2.6),
            0.012,
            rgba_mat(flange_metal, MAT_ALUMINUM, 0.0),
        );
    }

    // Opposite-side avionics cable raceway fairing (-X)
    push_beveled_box(
        verts,
        Mat4::from_translation(Vec3::new(-(r + pipe_r * 0.32), 0.0, 0.0)),
        Vec3::new(pipe_r * 1.15, pipe_len, pipe_r * 1.65),
        0.015,
        rgba_mat(shade(flange_metal, 1.08), MAT_ALUMINUM, 0.0),
    );

    // 4 subtle longitudinal structural stringer ribs at 45/135/225/315 deg
    let rib_w = (r * 0.042).clamp(0.024, 0.075);
    for k in 0..4 {
        let ang = FRAC_PI_2 * (k as f32) + PI * 0.25;
        let rm = Mat4::from_translation(Vec3::new(ang.cos() * (r + rib_w * 0.22), 0.0, ang.sin() * (r + rib_w * 0.22)))
            * Mat4::from_rotation_y(-ang);
        push_box(
            verts,
            rm,
            Vec3::new(rib_w * 0.9, pipe_len * 0.96, rib_w * 1.15),
            rgba_mat(shade(base_hull, 0.84), MAT_ALUMINUM, 0.0),
        );
    }
}

// ============================================================================
// 3. Engines (Liquid Rao Bell, Multi-Nozzle Heavy, SRB, Hall Ion)
// ============================================================================

fn build_engine(verts: &mut Vec<MeshVertex>, def: &PartDef) {
    let rt = def.dimensions.radius_top as f32;
    let rb = def.dimensions.radius_bottom as f32;
    let h = def.dimensions.height as f32;

    let has_tank = def
        .modules
        .iter()
        .any(|m| matches!(m, PartModule::Tank { .. }));
    let engine_isp_vac = def
        .modules
        .iter()
        .find_map(|m| match m {
            PartModule::Engine { isp_vac_s, .. } => Some(*isp_vac_s),
            _ => None,
        })
        .unwrap_or(320.0);

    if has_tank {
        build_srb_engine(verts, def, rt, rb, h);
    } else if engine_isp_vac > 1200.0 {
        build_ion_engine(verts, def, rt, rb, h);
    } else {
        build_liquid_bell_engine(verts, def, rt, rb, h);
    }
}

fn build_liquid_bell_engine(verts: &mut Vec<MeshVertex>, def: &PartDef, rt: f32, rb: f32, h: f32) {
    let hh = h * 0.5;
    let mount_metal = [0.36, 0.39, 0.44];
    let bell_dark = shade(def.color_rgb, 0.82);
    let bell_mid = shade(def.color_rgb, 1.02);
    let heat_rim = mix3(def.color_rgb, [0.56, 0.34, 0.24], 0.45);
    let accent = def.accent_rgb;
    let throat_black = [0.06, 0.07, 0.09];
    let pipe_col = [0.74, 0.76, 0.80];

    let is_cluster = rt >= 1.05;

    // 1. Upper thrust plate / mounting flange
    let plate_h = (h * 0.14).clamp(0.10, 0.28);
    push_cylinder_capped(
        verts,
        Mat4::from_translation(Vec3::new(0.0, hh - plate_h * 0.5, 0.0)),
        rt,
        rt * 0.96,
        plate_h,
        16,
        rgba_mat(mount_metal, MAT_ALUMINUM, 0.0),
        rgba_mat(shade(mount_metal, 0.82), MAT_ALUMINUM, 0.0),
    );

    // 2. Gimbal actuator truss / thrust structure struts (4 stainless hydraulic struts)
    let chamber_y = hh - h * 0.30;
    let chamber_r = (rt * 0.42).min(rb * 0.48).max(0.14);
    for k in 0..4 {
        let ang = FRAC_PI_2 * (k as f32) + PI * 0.25;
        let top_p = Vec3::new(ang.cos() * rt * 0.78, hh - plate_h * 0.85, ang.sin() * rt * 0.78);
        let bot_p = Vec3::new(ang.cos() * chamber_r * 1.05, chamber_y - h * 0.06, ang.sin() * chamber_r * 1.05);
        push_strut(verts, top_p, bot_p, (rt * 0.055).clamp(0.024, 0.07), rgba_mat([0.66, 0.70, 0.76], MAT_STAINLESS, 0.0));
    }

    // 3. Parabolic Rao bell nozzle(s) — high-detail 32-seg single bell or lean cluster
    if is_cluster {
        let sub_r = rb * 0.38;
        let bell_top = hh - h * 0.22;
        let bell_bot = -hh;
        push_rao_bell_rings(
            verts,
            Vec3::ZERO,
            bell_top,
            bell_bot,
            sub_r * 0.46,
            sub_r,
            12,
            6,
            bell_dark,
            bell_mid,
            heat_rim,
            throat_black,
        );
        let ring_r = rb * 0.54;
        for k in 0..3 {
            let ang = TAU * (k as f32) / 3.0 + 0.35;
            let off = Vec3::new(ang.cos() * ring_r, 0.0, ang.sin() * ring_r);
            push_rao_bell_rings(
                verts,
                off,
                bell_top,
                bell_bot,
                sub_r * 0.42,
                sub_r * 0.92,
                12,
                6,
                bell_dark,
                bell_mid,
                heat_rim,
                throat_black,
            );
        }
        // Outer heat-shield skirt shroud around cluster upper section
        push_cylinder_open(
            verts,
            Mat4::from_translation(Vec3::new(0.0, hh - h * 0.28, 0.0)),
            rt * 0.96,
            rt * 0.90,
            h * 0.28,
            24,
            rgba_mat(accent, MAT_ALUMINUM, 0.0),
            rgba_mat(mount_metal, MAT_ALUMINUM, 0.0),
        );
    } else {
        let bell_top = hh - h * 0.26;
        let bell_bot = -hh;
        let r_throat = (rb * 0.38).min(rt * 0.42).max(0.11);
        push_rao_bell_rings(
            verts,
            Vec3::ZERO,
            bell_top,
            bell_bot,
            r_throat,
            rb,
            32,
            9,
            bell_dark,
            bell_mid,
            heat_rim,
            throat_black,
        );

        // Regenerative cooling manifold rings along the bell exterior
        let bell_h = bell_top - bell_bot;
        for &(t, col) in &[(0.34_f32, accent), (0.72, shade(mount_metal, 1.1))] {
            let y = bell_top - bell_h * t;
            let rad = rao_radius(r_throat, rb, t) * 1.03;
            push_cylinder_open(
                verts,
                Mat4::from_translation(Vec3::new(0.0, y, 0.0)),
                rad,
                rad,
                (bell_h * 0.048).clamp(0.025, 0.06),
                16,
                rgba_mat(col, MAT_NOZZLE_METAL, 0.0),
                rgba_mat(shade(col, 0.85), MAT_NOZZLE_METAL, 0.0),
            );
        }

        // Side-mounted turbopump wrapped in gold thermal foil + stainless exhaust pipe
        let pump_r = (rt * 0.22).clamp(0.07, 0.18);
        let pump_h = h * 0.34;
        let pump_x = r_throat + pump_r * 1.25;
        let pump_y = hh - h * 0.34;
        push_cylinder_capped(
            verts,
            Mat4::from_translation(Vec3::new(pump_x, pump_y, 0.0)),
            pump_r,
            pump_r * 0.92,
            pump_h,
            10,
            rgba_mat([0.84, 0.68, 0.24], MAT_GOLD_FOIL, 0.0),
            rgba_mat([0.66, 0.50, 0.18], MAT_GOLD_FOIL, 0.0),
        );
        // Gas-generator exhaust pipe down the side of the bell
        push_strut(
            verts,
            Vec3::new(pump_x, pump_y - pump_h * 0.45, 0.0),
            Vec3::new(rb * 0.96, -hh + h * 0.10, 0.0),
            (pump_r * 0.36).clamp(0.024, 0.055),
            rgba_mat(pipe_col, MAT_STAINLESS, 0.0),
        );
        // Opposite propellant downcomer pipe into combustion chamber
        push_strut(
            verts,
            Vec3::new(-rt * 0.62, hh - plate_h, 0.0),
            Vec3::new(-r_throat * 1.05, bell_top - bell_h * 0.12, 0.0),
            (pump_r * 0.34).clamp(0.024, 0.055),
            rgba_mat(pipe_col, MAT_STAINLESS, 0.0),
        );
    }
}

#[inline]
fn rao_radius(r_throat: f32, r_exit: f32, t: f32) -> f32 {
    // Classic parabolic Rao nozzle contour: concave fast expansion out of throat, smoothing near exit
    let u = t.clamp(0.0, 1.0);
    let s = 1.0 - (1.0 - u) * (1.0 - u);
    r_throat + (r_exit - r_throat) * s.powf(0.82)
}

#[allow(clippy::too_many_arguments)]
fn push_rao_bell_rings(
    verts: &mut Vec<MeshVertex>,
    offset: Vec3,
    y_top: f32,
    y_bot: f32,
    r_throat: f32,
    r_exit: f32,
    segs: usize,
    rings: usize,
    bell_dark: [f32; 3],
    bell_mid: [f32; 3],
    heat_rim: [f32; 3],
    throat_black: [f32; 3],
) {
    let bell_h = (y_top - y_bot).max(0.1);
    let rings = rings.max(5);
    // Smooth parabolic Rao bell contour with subtle fluted cooling-channel micro-ridges
    // and regenerative-cooling heat patina along the exit skirt.
    let mut profile = Vec::with_capacity(rings);
    for i in 0..rings {
        let t = i as f32 / (rings - 1) as f32;
        let base_r = if i == 0 {
            r_throat * 1.18
        } else {
            rao_radius(r_throat, r_exit, ((t - 0.12) / 0.88).max(0.0))
        };
        // Subtle axial regenerative-cooling hoop corrugation on the expansion bell
        let flute = if i >= 2 && i < rings - 1 {
            let wave = if i % 2 == 0 { 1.0 } else { -1.0 };
            base_r * 0.009 * wave
        } else {
            0.0
        };
        let col = if t < 0.25 {
            bell_dark
        } else if t < 0.72 {
            mix3(bell_dark, bell_mid, (t - 0.25) / 0.47)
        } else {
            mix3(bell_mid, heat_rim, (t - 0.72) / 0.28)
        };
        profile.push((y_top - bell_h * t, base_r + flute, rgba_mat(col, MAT_NOZZLE_METAL, 0.0)));
    }
    profile.reverse();
    push_lathe_profile(verts, Mat4::from_translation(offset), &profile, segs, false, true);

    // Concave hollow interior nozzle cone tagged with MAT_NOZZLE_INNER!
    // Emissive channel packs throat-depth gradient (0.28 at rim -> 0.96 deep in throat)
    // so shader glows incandescent yellow-white inside the bell proportionally to thrust!
    let inner_segs = (segs / 2).max(10);
    let inner_profile: [(f32, f32, [f32; 4]); 3] = [
        (y_bot + bell_h * 0.01, r_exit * 0.91, rgba_mat([0.16, 0.14, 0.15], MAT_NOZZLE_INNER, 0.28)),
        (y_bot + bell_h * 0.42, r_exit * 0.56, rgba_mat([0.09, 0.08, 0.09], MAT_NOZZLE_INNER, 0.68)),
        (y_bot + bell_h * 0.78, r_throat * 0.62, rgba_mat(throat_black, MAT_NOZZLE_INNER, 0.96)),
    ];
    push_lathe_profile_inward(verts, Mat4::from_translation(offset), &inner_profile, inner_segs);
}

#[allow(clippy::too_many_arguments)]
fn push_rao_bell(
    verts: &mut Vec<MeshVertex>,
    offset: Vec3,
    y_top: f32,
    y_bot: f32,
    r_throat: f32,
    r_exit: f32,
    segs: usize,
    bell_dark: [f32; 3],
    bell_mid: [f32; 3],
    heat_rim: [f32; 3],
    throat_black: [f32; 3],
) {
    push_rao_bell_rings(
        verts,
        offset,
        y_top,
        y_bot,
        r_throat,
        r_exit,
        segs,
        7,
        bell_dark,
        bell_mid,
        heat_rim,
        throat_black,
    );
}

fn build_srb_engine(verts: &mut Vec<MeshVertex>, def: &PartDef, rt: f32, rb: f32, h: f32) {
    let hh = h * 0.5;
    let casing_mat = resolve_body_material(def);
    let casing = def.color_rgb;
    let accent = def.accent_rgb;
    let joint_dark = [0.22, 0.24, 0.28];
    let nozzle_col = [0.26, 0.28, 0.32];
    let segs = lathe_segs(rb);

    let nozzle_h = (h * 0.14).clamp(0.35, 0.72);
    let nose_h = (h * 0.10).clamp(0.24, 0.55);
    let body_bot = -hh + nozzle_h;
    let body_top = hh - nose_h;

    // Segmented SRB solid motor casing + beveled upper nose cap
    let profile: [(f32, f32, [f32; 4]); 6] = [
        (body_bot, rb * 0.94, rgba_mat(joint_dark, MAT_ALUMINUM, 0.0)),
        (body_bot + 0.12, rb, rgba_mat(casing, casing_mat, 0.0)),
        (body_top - 0.06, rt, rgba_mat(casing, casing_mat, 0.0)),
        (body_top, rt * 1.02, rgba_mat(accent, MAT_WHITE_PAINT, 0.0)),
        (hh - nose_h * 0.35, rt * 0.66, rgba_mat(casing, casing_mat, 0.0)),
        (hh, (rt * 0.18).max(0.06), rgba_mat(accent, MAT_ALUMINUM, 0.0)),
    ];
    push_lathe_profile(verts, Mat4::IDENTITY, &profile, segs, true, true);

    // 4 segment joint rings & warning stripes along the SRB barrel
    let barrel_h = body_top - body_bot;
    for i in 1..=3 {
        let y = body_bot + barrel_h * (i as f32 / 4.0);
        let (col, mat) = if i == 3 {
            (accent, MAT_WHITE_PAINT)
        } else {
            (joint_dark, MAT_ALUMINUM)
        };
        push_cylinder_open(
            verts,
            Mat4::from_translation(Vec3::new(0.0, y, 0.0)),
            rb * 1.025,
            rb * 1.025,
            (barrel_h * 0.032).clamp(0.07, 0.15),
            20,
            rgba_mat(col, mat, 0.0),
            rgba_mat(col, mat, 0.0),
        );
    }

    // External solid-booster ignition cable raceway
    push_beveled_box(
        verts,
        Mat4::from_translation(Vec3::new(rb + 0.03, (body_bot + body_top) * 0.5, 0.0)),
        Vec3::new(0.06, barrel_h * 0.92, 0.07),
        0.012,
        rgba_mat(joint_dark, MAT_ALUMINUM, 0.0),
    );

    // Bottom canted exhaust bell nozzle
    push_rao_bell(
        verts,
        Vec3::ZERO,
        body_bot + 0.04,
        -hh,
        rb * 0.34,
        rb * 0.86,
        20,
        nozzle_col,
        shade(nozzle_col, 1.15),
        [0.42, 0.30, 0.24],
        [0.06, 0.06, 0.08],
    );
}

fn build_ion_engine(verts: &mut Vec<MeshVertex>, def: &PartDef, rt: f32, rb: f32, h: f32) {
    let hh = h * 0.5;
    let body_col = def.color_rgb;
    let cyan_glow = def.accent_rgb;
    let dark_ring = [0.16, 0.18, 0.22];

    // Compact xenon manifold + magnetic housing
    let profile: [(f32, f32, [f32; 4]); 5] = [
        (-hh, rb, rgba_mat(dark_ring, MAT_ALUMINUM, 0.0)),
        (-hh + h * 0.24, rb * 1.04, rgba_mat(body_col, MAT_ALUMINUM, 0.0)),
        (0.0, rt * 0.96, rgba_mat(body_col, MAT_ALUMINUM, 0.0)),
        (hh - h * 0.16, rt * 1.02, rgba_mat(dark_ring, MAT_STAINLESS, 0.0)),
        (hh, rt * 0.94, rgba_mat(dark_ring, MAT_STAINLESS, 0.0)),
    ];
    push_lathe_profile(verts, Mat4::IDENTITY, &profile, 24, true, false);

    // 4 radial magnetic coil cooling fins
    for k in 0..4 {
        let ang = FRAC_PI_2 * (k as f32);
        let m = Mat4::from_translation(Vec3::new(ang.cos() * rb * 1.02, -h * 0.06, ang.sin() * rb * 1.02))
            * Mat4::from_rotation_y(-ang);
        push_beveled_box(verts, m, Vec3::new(0.07, h * 0.52, 0.06), 0.01, rgba_mat([0.64, 0.68, 0.74], MAT_STAINLESS, 0.0));
    }

    // Recessed glowing blue Hall-effect magnetic discharge ring at the bottom face
    let glow_m = Mat4::from_translation(Vec3::new(0.0, -hh + h * 0.06, 0.0));
    push_cylinder_capped(
        verts,
        glow_m,
        rb * 0.72,
        rb * 0.76,
        h * 0.10,
        24,
        rgba_mat(cyan_glow, MAT_EMISSIVE_LAMP, 0.92),
        rgba_mat(cyan_glow, MAT_EMISSIVE_LAMP, 0.92),
    );
    // Central dark cathode keeper pole
    push_cylinder_capped(
        verts,
        Mat4::from_translation(Vec3::new(0.0, -hh + h * 0.04, 0.0)),
        rb * 0.24,
        rb * 0.20,
        h * 0.12,
        12,
        rgba_mat(dark_ring, MAT_NOZZLE_METAL, 0.0),
        rgba_mat(dark_ring, MAT_NOZZLE_METAL, 0.0),
    );
}

// ============================================================================
// 4. Decouplers (Iconic KSP Yellow/Black Hazard Ring + Truss)
// ============================================================================

fn build_decoupler(verts: &mut Vec<MeshVertex>, def: &PartDef) {
    let rt = def.dimensions.radius_top as f32;
    let rb = def.dimensions.radius_bottom as f32;
    let h = def.dimensions.height as f32;
    let hh = h * 0.5;

    let body = def.color_rgb;
    let hazard_yellow = def.accent_rgb;
    let hazard_black = [0.11, 0.12, 0.14];
    let pyro_red = [0.88, 0.24, 0.16];
    let rim_steel = [0.56, 0.60, 0.66];

    let is_radial_decoupler = def.attach_nodes.iter().all(|n| n.kind == sim_data::AttachNodeKind::Radial);
    if is_radial_decoupler {
        // Radial standoff manifold (TT-70 style hydraulic decoupler bracket)
        push_beveled_box(verts, Mat4::IDENTITY, Vec3::new(rt * 2.0, h, rt * 1.4), 0.014, rgba_mat(body, MAT_ALUMINUM, 0.0));
        push_box(
            verts,
            Mat4::from_translation(Vec3::new(0.0, h * 0.22, 0.0)),
            Vec3::new(rt * 2.15, h * 0.16, rt * 1.52),
            rgba_mat(hazard_yellow, MAT_WHITE_PAINT, 0.0),
        );
        push_box(
            verts,
            Mat4::from_translation(Vec3::new(0.0, -h * 0.22, 0.0)),
            Vec3::new(rt * 2.15, h * 0.16, rt * 1.52),
            rgba_mat(hazard_yellow, MAT_WHITE_PAINT, 0.0),
        );
        // Standoff hydraulic push arms
        for sy in [-1.0_f32, 1.0] {
            push_strut(
                verts,
                Vec3::new(-rt, sy * h * 0.34, 0.0),
                Vec3::new(rt * 1.15, sy * h * 0.34, 0.0),
                0.04,
                rgba_mat(rim_steel, MAT_STAINLESS, 0.0),
            );
        }
        return;
    }

    // Outer recessed profile: top flange -> recessed pyrotechnic channel -> main casing -> bottom flange
    let r_mid = (rt + rb) * 0.5;
    let segs = lathe_segs(r_mid);
    let profile: [(f32, f32, [f32; 4]); 6] = [
        (-hh, rb * 1.01, rgba_mat(rim_steel, MAT_STAINLESS, 0.0)),
        (-hh + h * 0.16, rb, rgba_mat(body, MAT_ALUMINUM, 0.0)),
        (0.0, r_mid * 0.96, rgba_mat(shade(body, 0.80), MAT_ALUMINUM, 0.0)),
        (hh - h * 0.28, rt * 0.94, rgba_mat(pyro_red, MAT_WHITE_PAINT, 0.0)),
        (hh - h * 0.16, rt * 1.01, rgba_mat(rim_steel, MAT_STAINLESS, 0.0)),
        (hh, rt, rgba_mat(rim_steel, MAT_STAINLESS, 0.0)),
    ];
    push_lathe_profile(verts, Mat4::IDENTITY, &profile, segs, true, true);

    // Iconic KSP alternating black-and-yellow diagonal hazard stripe band!
    let haz_y = -hh + h * 0.42;
    let haz_h = (h * 0.36).clamp(0.10, 0.28);
    let haz_r_bot = (rb * 0.72 + rt * 0.28) * 1.018;
    let haz_r_top = (rb * 0.42 + rt * 0.58) * 1.018;
    push_diagonal_hazard_band(
        verts,
        haz_y,
        haz_r_top,
        haz_r_bot,
        haz_h,
        24,
        rgba_mat(hazard_yellow, MAT_WHITE_PAINT, 0.0),
        rgba_mat(hazard_black, MAT_WHITE_PAINT, 0.0),
    );

    // External pyrotechnic clamp lugs / structural truss ribs around the ring
    for k in 0..6 {
        let ang = TAU * (k as f32) / 6.0;
        let top_p = Vec3::new(ang.cos() * rt * 0.98, hh - h * 0.12, ang.sin() * rt * 0.98);
        let bot_p = Vec3::new(ang.cos() * rb * 0.98, -hh + h * 0.12, ang.sin() * rb * 0.98);
        push_strut(verts, top_p, bot_p, (r_mid * 0.042).clamp(0.025, 0.065), rgba_mat(rim_steel, MAT_STAINLESS, 0.0));
    }
}

// ============================================================================
// 5. Aero Parts (Airfoil Swept Fins, Grid Fins, Tangent-Ogive Nosecones/Fairings)
// ============================================================================

fn build_aero_part(verts: &mut Vec<MeshVertex>, def: &PartDef) {
    let rt = def.dimensions.radius_top as f32;
    let rb = def.dimensions.radius_bottom as f32;
    let h = def.dimensions.height as f32;

    match def.dimensions.kind {
        ShapeKind::Fin => {
            if def.id.contains("grid") {
                build_grid_fin(verts, def, rt, rb, h);
            } else {
                build_airfoil_fin(verts, def, rt, rb, h);
            }
        }
        ShapeKind::Cone | ShapeKind::Frustum | ShapeKind::Cylinder => {
            build_ogive_nosecone(verts, def, rt, rb, h);
        }
    }
}

fn build_airfoil_fin(verts: &mut Vec<MeshVertex>, def: &PartDef, rt: f32, rb: f32, h: f32) {
    let hh = h * 0.5;
    let span_top = rt.max(0.10);
    let span_bot = rb.max(0.32);
    let max_thick = (h * 0.048).clamp(0.036, 0.095);
    let tip_thick = max_thick * 0.32;

    let body = def.color_rgb;
    let le_col = def.accent_rgb;
    let flap_col = [0.22, 0.25, 0.30];
    let mount_col = [0.30, 0.33, 0.38];

    // True diamond/biconvex airfoil cross-section swept from root (x=0) to tip (x=span):
    // Root chord along Y from +hh (leading root) to -hh (trailing root), max thickness ridge at y_ridge
    let r_le = Vec3::new(0.0, hh, 0.0);
    let r_mid_p = Vec3::new(0.0, hh * 0.08, max_thick);
    let r_mid_n = Vec3::new(0.0, hh * 0.08, -max_thick);
    let r_fl_p = Vec3::new(0.0, -hh * 0.62, max_thick * 0.42);
    let r_fl_n = Vec3::new(0.0, -hh * 0.62, -max_thick * 0.42);
    let r_te = Vec3::new(0.0, -hh, 0.0);

    // Swept tip chord
    let t_le = Vec3::new(span_top, hh * 0.34, 0.0);
    let t_mid_p = Vec3::new(span_top * 0.45 + span_bot * 0.55, -hh * 0.28, tip_thick);
    let t_mid_n = Vec3::new(span_top * 0.45 + span_bot * 0.55, -hh * 0.28, -tip_thick);
    let t_fl_p = Vec3::new(span_bot * 0.96, -hh * 0.72, tip_thick * 0.45);
    let t_fl_n = Vec3::new(span_bot * 0.96, -hh * 0.72, -tip_thick * 0.45);
    let t_te = Vec3::new(span_bot, -hh, 0.0);

    // Beveled leading-edge wedge (accent color)
    push_quad(verts, Mat4::IDENTITY, r_le, r_mid_p, t_mid_p, t_le, rgba_mat(le_col, MAT_ALUMINUM, 0.0));
    push_quad(verts, Mat4::IDENTITY, r_le, t_le, t_mid_n, r_mid_n, rgba_mat(le_col, MAT_ALUMINUM, 0.0));

    // Main biconvex airfoil body (+Z and -Z surfaces)
    let fin_mat = resolve_body_material(def);
    push_quad(verts, Mat4::IDENTITY, r_mid_p, r_fl_p, t_fl_p, t_mid_p, rgba_mat(body, fin_mat, 0.0));
    push_quad(verts, Mat4::IDENTITY, r_mid_n, t_mid_n, t_fl_n, r_fl_n, rgba_mat(body, fin_mat, 0.0));

    // Distinct dark trailing control surface flap (+Z and -Z)
    push_quad(verts, Mat4::IDENTITY, r_fl_p, r_te, t_te, t_fl_p, rgba_mat(flap_col, MAT_HEATSHIELD, 0.0));
    push_quad(verts, Mat4::IDENTITY, r_fl_n, t_fl_n, t_te, r_te, rgba_mat(flap_col, MAT_HEATSHIELD, 0.0));

    // Tip end-cap faces
    push_tri(verts, t_le, t_mid_p, t_mid_n, rgba_mat(le_col, MAT_ALUMINUM, 0.0));
    push_quad(verts, Mat4::IDENTITY, t_mid_p, t_fl_p, t_fl_n, t_mid_n, rgba_mat(le_col, MAT_ALUMINUM, 0.0));
    push_tri(verts, t_fl_p, t_te, t_fl_n, rgba_mat(flap_col, MAT_HEATSHIELD, 0.0));

    // Root fuselage mounting fairing bracket (beveled)
    push_beveled_box(
        verts,
        Mat4::from_translation(Vec3::new(max_thick * 0.45, -hh * 0.04, 0.0)),
        Vec3::new(max_thick * 1.4, h * 0.88, max_thick * 2.35),
        0.012,
        rgba_mat(mount_col, MAT_ALUMINUM, 0.0),
    );
}

fn build_grid_fin(verts: &mut Vec<MeshVertex>, def: &PartDef, rt: f32, rb: f32, h: f32) {
    let span = rb.max(0.8);
    let width = (rt * 1.25).clamp(0.45, 1.15);
    let depth = (h * 0.14).clamp(0.14, 0.28);
    let ti_col = def.color_rgb;
    let hi_col = def.accent_rgb;

    // Actuator hinge housing at fuselage root
    push_cylinder_capped(
        verts,
        Mat4::from_translation(Vec3::new(0.12, 0.0, 0.0)) * Mat4::from_rotation_z(FRAC_PI_2),
        depth * 0.72,
        depth * 0.78,
        0.26,
        14,
        rgba_mat(ti_col, MAT_NOZZLE_METAL, 0.0),
        rgba_mat(shade(ti_col, 0.8), MAT_NOZZLE_METAL, 0.0),
    );

    // Outer titanium waffle frame
    let cx = span * 0.56;
    let frame_len = span * 0.86;
    let t = 0.045;
    push_beveled_box(verts, Mat4::from_translation(Vec3::new(cx, 0.0, width * 0.5)), Vec3::new(frame_len, depth, t), 0.008, rgba_mat(hi_col, MAT_NOZZLE_METAL, 0.0));
    push_beveled_box(verts, Mat4::from_translation(Vec3::new(cx, 0.0, -width * 0.5)), Vec3::new(frame_len, depth, t), 0.008, rgba_mat(hi_col, MAT_NOZZLE_METAL, 0.0));
    push_beveled_box(verts, Mat4::from_translation(Vec3::new(cx - frame_len * 0.5, 0.0, 0.0)), Vec3::new(t, depth, width), 0.008, rgba_mat(hi_col, MAT_NOZZLE_METAL, 0.0));
    push_beveled_box(verts, Mat4::from_translation(Vec3::new(cx + frame_len * 0.5, 0.0, 0.0)), Vec3::new(t, depth, width), 0.008, rgba_mat(hi_col, MAT_NOZZLE_METAL, 0.0));

    // Internal waffle lattice ribs (3 longitudinal + 3 transverse)
    for i in 1..=3 {
        let f = (i as f32) / 4.0 - 0.5;
        push_box(
            verts,
            Mat4::from_translation(Vec3::new(cx, 0.0, f * width)),
            Vec3::new(frame_len, depth * 0.92, t * 0.65),
            rgba_mat(ti_col, MAT_NOZZLE_METAL, 0.0),
        );
        push_box(
            verts,
            Mat4::from_translation(Vec3::new(cx + f * frame_len, 0.0, 0.0)),
            Vec3::new(t * 0.65, depth * 0.92, width),
            rgba_mat(ti_col, MAT_NOZZLE_METAL, 0.0),
        );
    }
}

fn build_ogive_nosecone(verts: &mut Vec<MeshVertex>, def: &PartDef, rt: f32, rb: f32, h: f32) {
    let hh = h * 0.5;
    let hull_mat = resolve_body_material(def);
    let hull = def.color_rgb;
    let accent = def.accent_rgb;
    let tip_metal = [0.68, 0.72, 0.78];
    let base_ring = [0.30, 0.33, 0.38];
    let segs = lathe_segs(rb);

    // Smooth 7-ring tangent-ogive curve
    let t_vals = [0.0_f32, 0.08, 0.24, 0.44, 0.66, 0.84, 1.0];
    let mut profile = [(0.0_f32, 0.0_f32, [0.0_f32; 4]); 7];
    for i in 0..7 {
        let t = t_vals[i];
        let ogive = (1.0 - t * t).max(0.0).sqrt();
        let r = rt + (rb - rt) * ogive.powf(0.88);
        let col = if i == 0 {
            rgba_mat(base_ring, MAT_ALUMINUM, 0.0)
        } else if i == 5 {
            rgba_mat(accent, MAT_WHITE_PAINT, 0.0)
        } else if i == 6 {
            rgba_mat(tip_metal, MAT_STAINLESS, 0.0)
        } else {
            rgba_mat(hull, hull_mat, 0.0)
        };
        profile[i] = (-hh + h * t, r.max(0.012), col);
    }
    push_lathe_profile(verts, Mat4::IDENTITY, &profile, segs, true, true);

    // Metallic nose tip cap spike/probe
    push_cylinder_capped(
        verts,
        Mat4::from_translation(Vec3::new(0.0, hh + (h * 0.03).min(0.08), 0.0)),
        0.012,
        (rt.max(rb * 0.10)).min(0.08),
        (h * 0.07).clamp(0.04, 0.16),
        12,
        rgba_mat(tip_metal, MAT_STAINLESS, 0.0),
        rgba_mat(tip_metal, MAT_STAINLESS, 0.0),
    );

    // Payload fairing clamshell separation seam ribs on larger fairings (rb >= 0.7)
    if rb >= 0.7 {
        for sx in [-1.0_f32, 1.0] {
            for w in profile.windows(2).take(5) {
                let p0 = Vec3::new(sx * (w[0].1 + 0.012), w[0].0, 0.0);
                let p1 = Vec3::new(sx * (w[1].1 + 0.012), w[1].0, 0.0);
                push_strut(verts, p0, p1, 0.022, rgba_mat(base_ring, MAT_ALUMINUM, 0.0));
            }
        }
    }
}

// ============================================================================
// 6. Utility Parts (Heat Shield, Parachute, Landing Leg, Reaction Wheel)
// ============================================================================

fn build_utility_part(verts: &mut Vec<MeshVertex>, def: &PartDef) {
    let rt = def.dimensions.radius_top as f32;
    let rb = def.dimensions.radius_bottom as f32;
    let h = def.dimensions.height as f32;

    let is_heat_shield = def
        .modules
        .iter()
        .any(|m| matches!(m, PartModule::HeatShield { .. }));
    let is_parachute = def.is_parachute();
    let is_reaction_wheel = def.has_command();
    let is_landing_leg = def.dimensions.kind == ShapeKind::Fin;
    let is_science = def.is_science();

    if is_heat_shield {
        build_heat_shield(verts, def, rt, rb, h);
    } else if is_parachute {
        build_parachute_pack(verts, def, rt, rb, h);
    } else if is_landing_leg {
        build_landing_leg(verts, def, rt, rb, h);
    } else if is_science {
        build_science_instrument(verts, def, rt, rb, h);
    } else if is_reaction_wheel {
        build_reaction_wheel(verts, def, rt, rb, h);
    } else {
        // Generic ribbed utility cylinder fallback
        build_reaction_wheel(verts, def, rt, rb, h);
    }
}

fn build_heat_shield(verts: &mut Vec<MeshVertex>, def: &PartDef, rt: f32, rb: f32, h: f32) {
    let hh = h * 0.5;
    let ablator = def.color_rgb;
    let rim_charcoal = [0.14, 0.13, 0.14];
    let copper_ring = def.accent_rgb;
    let segs = lathe_segs(rb);

    // Convex curved ablative carbon-phenolic dome facing downward (-Y) with tiled charcoal rim
    let profile: [(f32, f32, [f32; 4]); 6] = [
        (-hh - h * 0.18, rb * 0.24, rgba_mat(shade(ablator, 0.85), MAT_HEATSHIELD, 0.0)),
        (-hh - h * 0.08, rb * 0.68, rgba_mat(ablator, MAT_HEATSHIELD, 0.0)),
        (-hh + h * 0.12, rb * 1.02, rgba_mat(rim_charcoal, MAT_HEATSHIELD, 0.0)),
        (0.0, rb * 1.03, rgba_mat(rim_charcoal, MAT_HEATSHIELD, 0.0)),
        (hh - h * 0.18, rt * 1.01, rgba_mat(copper_ring, MAT_STAINLESS, 0.0)),
        (hh, rt * 0.96, rgba_mat(copper_ring, MAT_STAINLESS, 0.0)),
    ];
    push_lathe_profile(verts, Mat4::IDENTITY, &profile, segs, true, true);

    // Tiled rim thermal expansion notches around circumference
    push_segmented_band(verts, -hh + h * 0.28, rb * 1.035, h * 0.34, 24, |i| {
        if i % 2 == 0 {
            rgba_mat(rim_charcoal, MAT_HEATSHIELD, 0.0)
        } else {
            rgba_mat(shade(ablator, 1.12), MAT_HEATSHIELD, 0.0)
        }
    });
}

fn build_parachute_pack(verts: &mut Vec<MeshVertex>, def: &PartDef, rt: f32, rb: f32, h: f32) {
    let hh = h * 0.5;
    let pack = def.color_rgb;
    let cap_orange = def.accent_rgb;
    let strap_dark = [0.20, 0.22, 0.25];
    let segs = lathe_segs(rb);

    // Smooth conical canopy canister with thermal-blanket pack & orange deployment cap
    let profile: [(f32, f32, [f32; 4]); 6] = [
        (-hh, rb, rgba_mat(strap_dark, MAT_ALUMINUM, 0.0)),
        (-hh + h * 0.14, rb * 1.02, rgba_mat(pack, MAT_THERMAL_BLANKET, 0.0)),
        (-hh + h * 0.52, rb * 0.78 + rt * 0.22, rgba_mat(pack, MAT_THERMAL_BLANKET, 0.0)),
        (hh - h * 0.22, rb * 0.42 + rt * 0.58, rgba_mat(cap_orange, MAT_WHITE_PAINT, 0.0)),
        (hh - h * 0.06, (rb * 0.26 + rt * 0.74).max(0.08), rgba_mat(cap_orange, MAT_WHITE_PAINT, 0.0)),
        (hh, rt.max(0.04), rgba_mat([0.74, 0.76, 0.80], MAT_STAINLESS, 0.0)),
    ];
    push_lathe_profile(verts, Mat4::IDENTITY, &profile, segs, true, true);

    // 4 external riser retention straps running up the pack
    for k in 0..4 {
        let ang = FRAC_PI_2 * (k as f32) + PI * 0.25;
        let p0 = Vec3::new(ang.cos() * rb * 1.02, -hh + h * 0.08, ang.sin() * rb * 1.02);
        let p1 = Vec3::new(ang.cos() * (rb * 0.45 + rt * 0.55), hh - h * 0.18, ang.sin() * (rb * 0.45 + rt * 0.55));
        push_strut(verts, p0, p1, 0.022, rgba_mat(strap_dark, MAT_ALUMINUM, 0.0));
    }
}

fn build_landing_leg(verts: &mut Vec<MeshVertex>, def: &PartDef, rt: f32, rb: f32, h: f32) {
    let hh = h * 0.5;
    let strut_col = def.color_rgb;
    let piston_col = [0.80, 0.82, 0.86];
    let accent = def.accent_rgb;
    let foot_dark = [0.18, 0.20, 0.24];

    let reach = (rb * 1.45).max(0.42);
    let top_r = rt.max(0.08);

    // Upper mounting pod bolted against the tank wall (+X)
    push_beveled_box(
        verts,
        Mat4::from_translation(Vec3::new(top_r * 0.8, hh * 0.55, 0.0)),
        Vec3::new(top_r * 1.7, h * 0.32, top_r * 1.5),
        0.012,
        rgba_mat(strut_col, MAT_ALUMINUM, 0.0),
    );
    // Yellow/amber shock absorber collar band
    push_beveled_box(
        verts,
        Mat4::from_translation(Vec3::new(top_r * 0.85, hh * 0.34, 0.0)),
        Vec3::new(top_r * 1.85, h * 0.09, top_r * 1.62),
        0.008,
        rgba_mat(accent, MAT_WHITE_PAINT, 0.0),
    );

    // Primary angled telescopic outer strut cylinder
    let hip = Vec3::new(top_r * 1.2, hh * 0.36, 0.0);
    let knee = Vec3::new(reach * 0.62, -hh * 0.25, 0.0);
    let ankle = Vec3::new(reach, -hh, 0.0);
    push_strut(verts, hip, knee, (top_r * 0.52).clamp(0.04, 0.09), rgba_mat(strut_col, MAT_ALUMINUM, 0.0));

    // Inner gleaming hydraulic stainless piston rod extending to footpad
    push_strut(verts, knee, ankle, (top_r * 0.32).clamp(0.026, 0.06), rgba_mat(piston_col, MAT_STAINLESS, 0.0));

    // Diagonal brace strut from lower tank root to knee joint
    push_strut(
        verts,
        Vec3::new(0.04, -hh * 0.42, 0.0),
        knee,
        (top_r * 0.28).clamp(0.022, 0.05),
        rgba_mat(shade(strut_col, 0.85), MAT_ALUMINUM, 0.0),
    );

    // Articulated circular footpad resting flat at bottom
    push_cylinder_capped(
        verts,
        Mat4::from_translation(ankle + Vec3::new(0.0, 0.03, 0.0)),
        top_r * 1.15,
        top_r * 1.55,
        0.075,
        16,
        rgba_mat(foot_dark, MAT_HEATSHIELD, 0.0),
        rgba_mat(foot_dark, MAT_HEATSHIELD, 0.0),
    );
}

fn build_reaction_wheel(verts: &mut Vec<MeshVertex>, def: &PartDef, rt: f32, rb: f32, h: f32) {
    let hh = h * 0.5;
    let body_mat = resolve_body_material(def);
    let housing = def.color_rgb;
    let band_col = def.accent_rgb;
    let steel = [0.68, 0.72, 0.78];
    let r = rt.max(rb);
    let segs = lathe_segs(r);

    // Recessed flywheel / instrument / battery housing with protruding structural rims
    let profile: [(f32, f32, [f32; 4]); 6] = [
        (-hh, rb, rgba_mat(steel, MAT_STAINLESS, 0.0)),
        (-hh + h * 0.18, rb * 1.01, rgba_mat(housing, body_mat, 0.0)),
        (-hh + h * 0.26, rb * 0.92, rgba_mat(band_col, MAT_GOLD_FOIL, 0.0)),
        (hh - h * 0.26, rt * 0.92, rgba_mat(band_col, MAT_GOLD_FOIL, 0.0)),
        (hh - h * 0.18, rt * 1.01, rgba_mat(housing, body_mat, 0.0)),
        (hh, rt, rgba_mat(steel, MAT_STAINLESS, 0.0)),
    ];
    push_lathe_profile(verts, Mat4::IDENTITY, &profile, segs, true, true);

    // 8 external radial inertia cage ribs around the recessed core
    for k in 0..8 {
        let ang = TAU * (k as f32) / 8.0;
        let m = Mat4::from_translation(Vec3::new(ang.cos() * r * 0.98, 0.0, ang.sin() * r * 0.98))
            * Mat4::from_rotation_y(-ang);
        push_beveled_box(verts, m, Vec3::new(0.055, h * 0.88, 0.048), 0.008, rgba_mat(steel, MAT_STAINLESS, 0.0));
    }
}

fn build_science_instrument(verts: &mut Vec<MeshVertex>, def: &PartDef, rt: f32, rb: f32, h: f32) {
    let hh = h * 0.5;
    let r = rt.max(rb);
    let segs = lathe_segs(r);
    let bus_mat = resolve_body_material(def);
    let frame_col = [0.34, 0.38, 0.44];
    let gold_foil = [0.84, 0.68, 0.24];
    let optic_glass = [0.14, 0.42, 0.68];
    let sensor_led = def.accent_rgb;

    // Gold-foil wrapped avionics instrument bus with machined aluminum end-plates
    let profile: [(f32, f32, [f32; 4]); 6] = [
        (-hh, rb * 0.92, rgba_mat(frame_col, MAT_ALUMINUM, 0.0)),
        (-hh + h * 0.14, rb, rgba_mat(frame_col, MAT_ALUMINUM, 0.0)),
        (-hh + h * 0.22, rb * 0.95, rgba_mat(gold_foil, bus_mat, 0.0)),
        (hh - h * 0.22, rt * 0.95, rgba_mat(gold_foil, bus_mat, 0.0)),
        (hh - h * 0.14, rt, rgba_mat(frame_col, MAT_ALUMINUM, 0.0)),
        (hh, rt * 0.92, rgba_mat(frame_col, MAT_ALUMINUM, 0.0)),
    ];
    push_lathe_profile(verts, Mat4::IDENTITY, &profile, segs, true, true);

    // Beveled optical/solar-cell sensor housing on +Z face with crisp MAT_SOLAR_GLASS aperture
    let aperture_w = (r * 0.95).clamp(0.10, 0.30);
    let aperture_h = (h * 0.48).clamp(0.10, 0.24);
    let aperture_m = Mat4::from_translation(Vec3::new(0.0, 0.0, r * 0.95));
    push_beveled_box(
        verts,
        aperture_m,
        Vec3::new(aperture_w, aperture_h, 0.055),
        0.008,
        rgba_mat(frame_col, MAT_ALUMINUM, 0.0),
    );
    push_box(
        verts,
        aperture_m * Mat4::from_translation(Vec3::new(0.0, 0.0, 0.022)),
        Vec3::new(aperture_w * 0.78, aperture_h * 0.76, 0.024),
        rgba_mat(optic_glass, MAT_SOLAR_GLASS, 0.18),
    );

    // Small twin deployable photovoltaic / calibration wings (+X / -X) with aluminum frame + solar glass
    let wing_span = (r * 1.15).clamp(0.14, 0.38);
    let wing_h = (h * 0.56).clamp(0.12, 0.28);
    for sx in [-1.0_f32, 1.0] {
        let wm = Mat4::from_translation(Vec3::new(sx * (r + wing_span * 0.48), 0.0, 0.0));
        push_beveled_box(
            verts,
            wm,
            Vec3::new(wing_span, wing_h, 0.026),
            0.005,
            rgba_mat(frame_col, MAT_ALUMINUM, 0.0),
        );
        push_box(
            verts,
            wm * Mat4::from_translation(Vec3::new(0.0, 0.0, 0.008)),
            Vec3::new(wing_span * 0.86, wing_h * 0.82, 0.018),
            rgba_mat(optic_glass, MAT_SOLAR_GLASS, 0.08),
        );
    }

    // Status telemetry LED indicator
    push_box(
        verts,
        Mat4::from_translation(Vec3::new(0.0, hh * 0.52, r * 0.98)),
        Vec3::new(0.035, 0.035, 0.024),
        rgba_mat(sensor_led, MAT_EMISSIVE_LAMP, 0.88),
    );
}

// ============================================================================
// Low-level procedural mesh primitives (strictly local-space, clean normals)
// ============================================================================

/// Revolve a `(y, radius, rgba)` profile (ordered bottom -> top) around the Y axis.
fn push_lathe_profile(
    verts: &mut Vec<MeshVertex>,
    mat: Mat4,
    profile: &[(f32, f32, [f32; 4])],
    segs: usize,
    cap_bottom: bool,
    cap_top: bool,
) {
    if profile.len() < 2 {
        return;
    }
    let normal_mat = Mat3::from_mat4(mat);

    // Precompute smooth vertical profile slopes for continuous shading along curves
    let mut ring_slope_y = vec![0.0_f32; profile.len()];
    for i in 0..profile.len() {
        let prev = if i > 0 { profile[i - 1] } else { profile[i] };
        let next = if i + 1 < profile.len() { profile[i + 1] } else { profile[i] };
        let dy = (next.0 - prev.0).abs().max(1e-4);
        let dr = prev.1 - next.1;
        ring_slope_y[i] = (dr / dy).clamp(-2.5, 2.5);
    }

    for ring in 0..(profile.len() - 1) {
        let (y0, r0, c0) = profile[ring];
        let (y1, r1, c1) = profile[ring + 1];
        let s0 = ring_slope_y[ring];
        let s1 = ring_slope_y[ring + 1];

        for i in 0..segs {
            let a0 = TAU * (i as f32) / (segs as f32);
            let a1 = TAU * ((i + 1) as f32) / (segs as f32);
            let (ca0, sa0) = (a0.cos(), a0.sin());
            let (ca1, sa1) = (a1.cos(), a1.sin());

            let b0 = mat.transform_point3(Vec3::new(r0 * ca0, y0, r0 * sa0));
            let b1 = mat.transform_point3(Vec3::new(r0 * ca1, y0, r0 * sa1));
            let t0 = mat.transform_point3(Vec3::new(r1 * ca0, y1, r1 * sa0));
            let t1 = mat.transform_point3(Vec3::new(r1 * ca1, y1, r1 * sa1));

            let nb0 = (normal_mat * Vec3::new(ca0, s0, sa0)).normalize_or(Vec3::X);
            let nb1 = (normal_mat * Vec3::new(ca1, s0, sa1)).normalize_or(Vec3::X);
            let nt0 = (normal_mat * Vec3::new(ca0, s1, sa0)).normalize_or(Vec3::X);
            let nt1 = (normal_mat * Vec3::new(ca1, s1, sa1)).normalize_or(Vec3::X);

            verts.push(MeshVertex { pos: t0.to_array(), normal: nt0.to_array(), color: c1 });
            verts.push(MeshVertex { pos: b0.to_array(), normal: nb0.to_array(), color: c0 });
            verts.push(MeshVertex { pos: b1.to_array(), normal: nb1.to_array(), color: c0 });

            verts.push(MeshVertex { pos: t0.to_array(), normal: nt0.to_array(), color: c1 });
            verts.push(MeshVertex { pos: b1.to_array(), normal: nb1.to_array(), color: c0 });
            verts.push(MeshVertex { pos: t1.to_array(), normal: nt1.to_array(), color: c1 });
        }
    }

    if cap_bottom {
        let (yb, rb, cb) = profile[0];
        if rb > 0.02 {
            let bc = mat.transform_point3(Vec3::new(0.0, yb, 0.0));
            let nd = (normal_mat * Vec3::NEG_Y).normalize_or(Vec3::NEG_Y).to_array();
            for i in 0..segs {
                let a0 = TAU * (i as f32) / (segs as f32);
                let a1 = TAU * ((i + 1) as f32) / (segs as f32);
                let p0 = mat.transform_point3(Vec3::new(rb * a0.cos(), yb, rb * a0.sin()));
                let p1 = mat.transform_point3(Vec3::new(rb * a1.cos(), yb, rb * a1.sin()));
                verts.push(MeshVertex { pos: bc.to_array(), normal: nd, color: cb });
                verts.push(MeshVertex { pos: p1.to_array(), normal: nd, color: cb });
                verts.push(MeshVertex { pos: p0.to_array(), normal: nd, color: cb });
            }
        }
    }

    if cap_top {
        let (yt, rt, ct) = profile[profile.len() - 1];
        if rt > 0.02 {
            let tc = mat.transform_point3(Vec3::new(0.0, yt, 0.0));
            let nu = (normal_mat * Vec3::Y).normalize_or(Vec3::Y).to_array();
            for i in 0..segs {
                let a0 = TAU * (i as f32) / (segs as f32);
                let a1 = TAU * ((i + 1) as f32) / (segs as f32);
                let p0 = mat.transform_point3(Vec3::new(rt * a0.cos(), yt, rt * a0.sin()));
                let p1 = mat.transform_point3(Vec3::new(rt * a1.cos(), yt, rt * a1.sin()));
                verts.push(MeshVertex { pos: tc.to_array(), normal: nu, color: ct });
                verts.push(MeshVertex { pos: p0.to_array(), normal: nu, color: ct });
                verts.push(MeshVertex { pos: p1.to_array(), normal: nu, color: ct });
            }
        }
    }
}

/// Inward-facing lathe surface for hollow engine nozzle interiors.
fn push_lathe_profile_inward(
    verts: &mut Vec<MeshVertex>,
    mat: Mat4,
    profile: &[(f32, f32, [f32; 4])],
    segs: usize,
) {
    let normal_mat = Mat3::from_mat4(mat);
    for ring in 0..(profile.len() - 1) {
        let (y0, r0, c0) = profile[ring];
        let (y1, r1, c1) = profile[ring + 1];
        for i in 0..segs {
            let a0 = TAU * (i as f32) / (segs as f32);
            let a1 = TAU * ((i + 1) as f32) / (segs as f32);
            let (ca0, sa0) = (a0.cos(), a0.sin());
            let (ca1, sa1) = (a1.cos(), a1.sin());

            let b0 = mat.transform_point3(Vec3::new(r0 * ca0, y0, r0 * sa0));
            let b1 = mat.transform_point3(Vec3::new(r0 * ca1, y0, r0 * sa1));
            let t0 = mat.transform_point3(Vec3::new(r1 * ca0, y1, r1 * sa0));
            let t1 = mat.transform_point3(Vec3::new(r1 * ca1, y1, r1 * sa1));

            let n0 = (normal_mat * Vec3::new(-ca0, -0.35, -sa0)).normalize_or(Vec3::NEG_Y);
            let n1 = (normal_mat * Vec3::new(-ca1, -0.35, -sa1)).normalize_or(Vec3::NEG_Y);

            verts.push(MeshVertex { pos: t0.to_array(), normal: n0.to_array(), color: c1 });
            verts.push(MeshVertex { pos: b1.to_array(), normal: n1.to_array(), color: c0 });
            verts.push(MeshVertex { pos: b0.to_array(), normal: n0.to_array(), color: c0 });

            verts.push(MeshVertex { pos: t0.to_array(), normal: n0.to_array(), color: c1 });
            verts.push(MeshVertex { pos: t1.to_array(), normal: n1.to_array(), color: c1 });
            verts.push(MeshVertex { pos: b1.to_array(), normal: n1.to_array(), color: c0 });
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn push_cylinder_open(
    verts: &mut Vec<MeshVertex>,
    mat: Mat4,
    r_top: f32,
    r_bot: f32,
    height: f32,
    segs: usize,
    top_col: [f32; 4],
    bot_col: [f32; 4],
) {
    let hh = height * 0.5;
    let profile = [(-hh, r_bot, bot_col), (hh, r_top, top_col)];
    push_lathe_profile(verts, mat, &profile, segs, false, false);
}

#[allow(clippy::too_many_arguments)]
fn push_cylinder_capped(
    verts: &mut Vec<MeshVertex>,
    mat: Mat4,
    r_top: f32,
    r_bot: f32,
    height: f32,
    segs: usize,
    top_col: [f32; 4],
    bot_col: [f32; 4],
) {
    let hh = height * 0.5;
    let profile = [(-hh, r_bot, bot_col), (hh, r_top, top_col)];
    push_lathe_profile(verts, mat, &profile, segs, true, true);
}

fn push_segmented_band<F>(
    verts: &mut Vec<MeshVertex>,
    center_y: f32,
    radius: f32,
    height: f32,
    segs: usize,
    mut color_fn: F,
) where
    F: FnMut(usize) -> [f32; 4],
{
    let y0 = center_y - height * 0.5;
    let y1 = center_y + height * 0.5;
    for i in 0..segs {
        let a0 = TAU * (i as f32) / (segs as f32);
        let a1 = TAU * ((i + 1) as f32) / (segs as f32);
        let col = color_fn(i);
        let p0 = Vec3::new(radius * a0.cos(), y0, radius * a0.sin());
        let p1 = Vec3::new(radius * a1.cos(), y0, radius * a1.sin());
        let p2 = Vec3::new(radius * a1.cos(), y1, radius * a1.sin());
        let p3 = Vec3::new(radius * a0.cos(), y1, radius * a0.sin());
        let n0 = Vec3::new(a0.cos(), 0.0, a0.sin()).to_array();
        let n1 = Vec3::new(a1.cos(), 0.0, a1.sin()).to_array();

        verts.push(MeshVertex { pos: p3.to_array(), normal: n0, color: col });
        verts.push(MeshVertex { pos: p0.to_array(), normal: n0, color: col });
        verts.push(MeshVertex { pos: p1.to_array(), normal: n1, color: col });

        verts.push(MeshVertex { pos: p3.to_array(), normal: n0, color: col });
        verts.push(MeshVertex { pos: p1.to_array(), normal: n1, color: col });
        verts.push(MeshVertex { pos: p2.to_array(), normal: n1, color: col });
    }
}

/// Diagonal alternating hazard-stripe band (each segment is skewed top-to-bottom for authentic KSP chevrons).
#[allow(clippy::too_many_arguments)]
fn push_diagonal_hazard_band(
    verts: &mut Vec<MeshVertex>,
    center_y: f32,
    r_top: f32,
    r_bot: f32,
    height: f32,
    segs: usize,
    col_a: [f32; 4],
    col_b: [f32; 4],
) {
    let y0 = center_y - height * 0.5;
    let y1 = center_y + height * 0.5;
    let step = TAU / (segs as f32);
    let skew = step * 0.55;
    for i in 0..segs {
        let a0 = step * (i as f32);
        let a1 = step * ((i + 1) as f32);
        let ta0 = a0 + skew;
        let ta1 = a1 + skew;
        let col = if i % 2 == 0 { col_a } else { col_b };

        let b0 = Vec3::new(r_bot * a0.cos(), y0, r_bot * a0.sin());
        let b1 = Vec3::new(r_bot * a1.cos(), y0, r_bot * a1.sin());
        let t0 = Vec3::new(r_top * ta0.cos(), y1, r_top * ta0.sin());
        let t1 = Vec3::new(r_top * ta1.cos(), y1, r_top * ta1.sin());

        let nb0 = Vec3::new(a0.cos(), 0.0, a0.sin()).to_array();
        let nb1 = Vec3::new(a1.cos(), 0.0, a1.sin()).to_array();
        let nt0 = Vec3::new(ta0.cos(), 0.0, ta0.sin()).to_array();
        let nt1 = Vec3::new(ta1.cos(), 0.0, ta1.sin()).to_array();

        verts.push(MeshVertex { pos: t0.to_array(), normal: nt0, color: col });
        verts.push(MeshVertex { pos: b0.to_array(), normal: nb0, color: col });
        verts.push(MeshVertex { pos: b1.to_array(), normal: nb1, color: col });

        verts.push(MeshVertex { pos: t0.to_array(), normal: nt0, color: col });
        verts.push(MeshVertex { pos: b1.to_array(), normal: nb1, color: col });
        verts.push(MeshVertex { pos: t1.to_array(), normal: nt1, color: col });
    }
}

/// Connect two 3D points with a clean 10-sided structural strut/pipe.
fn push_strut(verts: &mut Vec<MeshVertex>, a: Vec3, b: Vec3, radius: f32, color: [f32; 4]) {
    let delta = b - a;
    let len = delta.length();
    if len < 1e-4 {
        return;
    }
    let dir = delta / len;
    let rot = glam::Quat::from_rotation_arc(Vec3::Y, dir);
    let mid = (a + b) * 0.5;
    let mat = Mat4::from_translation(mid) * Mat4::from_quat(rot);
    push_cylinder_open(verts, mat, radius, radius, len, 10, color, color);
}

/// Aerospace chamfered box with subtle beveled edges so specular highlights catch every rim up close!
fn push_beveled_box(
    verts: &mut Vec<MeshVertex>,
    mat: Mat4,
    size: Vec3,
    bevel: f32,
    color: [f32; 4],
) {
    let hx = size.x * 0.5;
    let hy = size.y * 0.5;
    let hz = size.z * 0.5;
    let b = bevel.clamp(0.002, hx.min(hy).min(hz) * 0.34);
    let ix = (hx - b).max(1e-4);
    let iy = (hy - b).max(1e-4);
    let iz = (hz - b).max(1e-4);

    // 6 inset main faces
    push_quad(verts, mat, Vec3::new(-ix, -iy, hz), Vec3::new(ix, -iy, hz), Vec3::new(ix, iy, hz), Vec3::new(-ix, iy, hz), color);
    push_quad(verts, mat, Vec3::new(ix, -iy, -hz), Vec3::new(-ix, -iy, -hz), Vec3::new(-ix, iy, -hz), Vec3::new(ix, iy, -hz), color);
    push_quad(verts, mat, Vec3::new(hx, -iy, iz), Vec3::new(hx, -iy, -iz), Vec3::new(hx, iy, -iz), Vec3::new(hx, iy, iz), color);
    push_quad(verts, mat, Vec3::new(-hx, -iy, -iz), Vec3::new(-hx, -iy, iz), Vec3::new(-hx, iy, iz), Vec3::new(-hx, iy, -iz), color);
    push_quad(verts, mat, Vec3::new(-ix, hy, iz), Vec3::new(ix, hy, iz), Vec3::new(ix, hy, -iz), Vec3::new(-ix, hy, -iz), color);
    push_quad(verts, mat, Vec3::new(-ix, -hy, -iz), Vec3::new(ix, -hy, -iz), Vec3::new(ix, -hy, iz), Vec3::new(-ix, -hy, iz), color);

    // 12 beveled chamfer edge strips (catches razor-crisp metallic rim highlights!)
    // Vertical 4 edges
    push_quad(verts, mat, Vec3::new(ix, -iy, hz), Vec3::new(hx, -iy, iz), Vec3::new(hx, iy, iz), Vec3::new(ix, iy, hz), color);
    push_quad(verts, mat, Vec3::new(hx, -iy, -iz), Vec3::new(ix, -iy, -hz), Vec3::new(ix, iy, -hz), Vec3::new(hx, iy, -iz), color);
    push_quad(verts, mat, Vec3::new(-ix, -iy, -hz), Vec3::new(-hx, -iy, -iz), Vec3::new(-hx, iy, -iz), Vec3::new(-ix, iy, -hz), color);
    push_quad(verts, mat, Vec3::new(-hx, -iy, iz), Vec3::new(-ix, -iy, hz), Vec3::new(-ix, iy, hz), Vec3::new(-hx, iy, iz), color);
    // Top 4 edges
    push_quad(verts, mat, Vec3::new(-ix, iy, hz), Vec3::new(ix, iy, hz), Vec3::new(ix, hy, iz), Vec3::new(-ix, hy, iz), color);
    push_quad(verts, mat, Vec3::new(ix, iy, -hz), Vec3::new(-ix, iy, -hz), Vec3::new(-ix, hy, -iz), Vec3::new(ix, hy, -iz), color);
    push_quad(verts, mat, Vec3::new(hx, iy, iz), Vec3::new(hx, iy, -iz), Vec3::new(ix, hy, -iz), Vec3::new(ix, hy, iz), color);
    push_quad(verts, mat, Vec3::new(-hx, iy, -iz), Vec3::new(-hx, iy, iz), Vec3::new(-ix, hy, iz), Vec3::new(-ix, hy, -iz), color);
    // Bottom 4 edges
    push_quad(verts, mat, Vec3::new(-ix, -hy, iz), Vec3::new(ix, -hy, iz), Vec3::new(ix, -iy, hz), Vec3::new(-ix, -iy, hz), color);
    push_quad(verts, mat, Vec3::new(ix, -hy, -iz), Vec3::new(-ix, -hy, -iz), Vec3::new(-ix, -iy, -hz), Vec3::new(ix, -iy, -hz), color);
    push_quad(verts, mat, Vec3::new(ix, -hy, iz), Vec3::new(ix, -hy, -iz), Vec3::new(hx, -iy, -iz), Vec3::new(hx, -iy, iz), color);
    push_quad(verts, mat, Vec3::new(-ix, -hy, -iz), Vec3::new(-ix, -hy, iz), Vec3::new(-hx, -iy, iz), Vec3::new(-hx, -iy, -iz), color);

    // 8 corner bevel triangles (closes the 3-way chamfer corners cleanly so no pinholes appear close up)
    let mut corner = |sx: f32, sy: f32, sz: f32| {
        let a = Vec3::new(sx * hx, sy * iy, sz * iz);
        let b = Vec3::new(sx * ix, sy * hy, sz * iz);
        let c = Vec3::new(sx * ix, sy * iy, sz * hz);
        let wa = mat.transform_point3(a);
        let wb = mat.transform_point3(b);
        let wc = mat.transform_point3(c);
        // Ensure outward winding matching the octant diagonal `(sx, sy, sz)`
        let outward = Mat3::from_mat4(mat) * Vec3::new(sx, sy, sz);
        let n_tri = (wb - wa).cross(wc - wa);
        if n_tri.dot(outward) >= 0.0 {
            push_tri(verts, wa, wb, wc, color);
        } else {
            push_tri(verts, wa, wc, wb, color);
        }
    };
    for &sx in &[-1.0_f32, 1.0] {
        for &sy in &[-1.0_f32, 1.0] {
            for &sz in &[-1.0_f32, 1.0] {
                corner(sx, sy, sz);
            }
        }
    }
}

fn push_box(verts: &mut Vec<MeshVertex>, mat: Mat4, size: Vec3, color: [f32; 4]) {
    let hx = size.x * 0.5;
    let hy = size.y * 0.5;
    let hz = size.z * 0.5;

    let p000 = Vec3::new(-hx, -hy, -hz);
    let p100 = Vec3::new(hx, -hy, -hz);
    let p110 = Vec3::new(hx, hy, -hz);
    let p010 = Vec3::new(-hx, hy, -hz);
    let p001 = Vec3::new(-hx, -hy, hz);
    let p101 = Vec3::new(hx, -hy, hz);
    let p111 = Vec3::new(hx, hy, hz);
    let p011 = Vec3::new(-hx, hy, hz);

    push_quad(verts, mat, p001, p101, p111, p011, color);
    push_quad(verts, mat, p100, p000, p010, p110, color);
    push_quad(verts, mat, p101, p100, p110, p111, color);
    push_quad(verts, mat, p000, p001, p011, p010, color);
    push_quad(verts, mat, p011, p111, p110, p010, color);
    push_quad(verts, mat, p000, p100, p101, p001, color);
}

fn push_quad(
    verts: &mut Vec<MeshVertex>,
    mat: Mat4,
    a: Vec3,
    b: Vec3,
    c: Vec3,
    d: Vec3,
    color: [f32; 4],
) {
    let wa = mat.transform_point3(a);
    let wb = mat.transform_point3(b);
    let wc = mat.transform_point3(c);
    let wd = mat.transform_point3(d);
    let n = (wb - wa).cross(wc - wa).normalize_or(Vec3::Y).to_array();
    verts.push(MeshVertex { pos: wa.to_array(), normal: n, color });
    verts.push(MeshVertex { pos: wb.to_array(), normal: n, color });
    verts.push(MeshVertex { pos: wc.to_array(), normal: n, color });
    verts.push(MeshVertex { pos: wa.to_array(), normal: n, color });
    verts.push(MeshVertex { pos: wc.to_array(), normal: n, color });
    verts.push(MeshVertex { pos: wd.to_array(), normal: n, color });
}

fn push_tri(verts: &mut Vec<MeshVertex>, a: Vec3, b: Vec3, c: Vec3, color: [f32; 4]) {
    let n = (b - a).cross(c - a).normalize_or(Vec3::Y).to_array();
    verts.push(MeshVertex { pos: a.to_array(), normal: n, color });
    verts.push(MeshVertex { pos: b.to_array(), normal: n, color });
    verts.push(MeshVertex { pos: c.to_array(), normal: n, color });
}

/// Low-poly smooth sphere (32 tris) for COPV bottles / small probe globes.
fn push_octa_sphere(verts: &mut Vec<MeshVertex>, center: Vec3, radius: f32, color: [f32; 4]) {
    let lon_segs = 8usize;
    let lat_segs = 4usize;
    for iy in 0..lat_segs {
        let th0 = (iy as f32 / lat_segs as f32) * PI;
        let th1 = ((iy + 1) as f32 / lat_segs as f32) * PI;
        for ix in 0..lon_segs {
            let ph0 = (ix as f32 / lon_segs as f32) * TAU;
            let ph1 = ((ix + 1) as f32 / lon_segs as f32) * TAU;
            let d = |th: f32, ph: f32| Vec3::new(th.sin() * ph.cos(), th.cos(), th.sin() * ph.sin());
            let n00 = d(th0, ph0);
            let n10 = d(th0, ph1);
            let n01 = d(th1, ph0);
            let n11 = d(th1, ph1);
            let p00 = center + n00 * radius;
            let p10 = center + n10 * radius;
            let p01 = center + n01 * radius;
            let p11 = center + n11 * radius;
            verts.push(MeshVertex { pos: p00.to_array(), normal: n00.to_array(), color });
            verts.push(MeshVertex { pos: p01.to_array(), normal: n01.to_array(), color });
            verts.push(MeshVertex { pos: p11.to_array(), normal: n11.to_array(), color });
            verts.push(MeshVertex { pos: p00.to_array(), normal: n00.to_array(), color });
            verts.push(MeshVertex { pos: p11.to_array(), normal: n11.to_array(), color });
            verts.push(MeshVertex { pos: p10.to_array(), normal: n10.to_array(), color });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use sim_data::GameCatalog;
    use std::collections::{BTreeMap, BTreeSet};
    use std::path::PathBuf;

    fn test_catalog() -> std::sync::Arc<GameCatalog> {
        let data_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .parent()
            .unwrap()
            .join("data");
        GameCatalog::load_from_dir(data_dir).expect("catalog load")
    }

    #[test]
    fn pack_unpack_mat_alpha_roundtrip_and_legacy_compat() {
        // Legacy vertices (a in 0.0..=1.0) decode as MAT_LEGACY (0) with exact emissive preserved.
        for &legacy_a in &[0.0_f32, 0.25, 0.5, 0.98, 1.0] {
            let (mat, em) = unpack_mat_alpha(legacy_a);
            assert_eq!(mat, MAT_LEGACY, "legacy alpha {legacy_a} must decode to MAT_LEGACY");
            assert!((em - legacy_a).abs() < 1e-4, "legacy alpha {legacy_a} emissive mismatch: {em}");
        }

        // All 15 defined material classes roundtrip cleanly across non-emissive & emissive values.
        for mat_id in 0..=MAT_NOZZLE_INNER {
            for &em in &[0.0_f32, 0.18, 0.52, 0.96] {
                let packed = pack_mat_alpha(mat_id, em);
                let (u_mat, u_em) = unpack_mat_alpha(packed);
                assert_eq!(u_mat, mat_id, "mat_id {mat_id} failed roundtrip (packed={packed})");
                assert!((u_em - em).abs() < 1e-4, "emissive {em} failed roundtrip for mat {mat_id}: {u_em}");
            }
        }

        // Verify tint preservation keeps material class intact.
        let src = rgba_mat([0.85, 0.86, 0.88], MAT_WHITE_PAINT, 0.0);
        let sel = apply_tint(src, MeshTint::Selected);
        let (sel_mat, sel_em) = unpack_mat_alpha(sel[3]);
        assert_eq!(sel_mat, MAT_WHITE_PAINT);
        assert!(sel_em > 0.10 && sel_em <= 0.65);

        let hot = apply_tint(src, MeshTint::Heat(0.8));
        let (hot_mat, hot_em) = unpack_mat_alpha(hot[3]);
        assert_eq!(hot_mat, MAT_WHITE_PAINT);
        assert!(hot_em > 0.20 && hot_em <= 0.98);
    }

    #[test]
    fn all_parts_have_valid_material_classes_and_v14_closeup_geometry() {
        let catalog = test_catalog();
        let mut by_cat: BTreeMap<PartCategory, (usize, usize, usize, usize)> = BTreeMap::new();
        let mut all_mats_seen: BTreeSet<u8> = BTreeSet::new();

        for def in catalog.parts.values() {
            let mesh = build_part_mesh_local(def);
            assert_eq!(mesh.vertices.len() % 3, 0, "Non-triangle count for {}", def.id);
            let tris = mesh.vertices.len() / 3;
            assert!(
                tris >= 24 && tris <= 5500,
                "Part {} tri count {tris} outside V14 close-up budget 24..=5500",
                def.id
            );

            let mut part_mats: BTreeSet<u8> = BTreeSet::new();
            for v in &mesh.vertices {
                assert!(v.pos.iter().all(|x| x.is_finite()), "Non-finite pos in {}", def.id);
                assert!(v.normal.iter().all(|x| x.is_finite()), "Non-finite normal in {}", def.id);
                assert!(v.color.iter().all(|x| x.is_finite()), "Non-finite color in {}", def.id);
                let (mat, em) = unpack_mat_alpha(v.color[3]);
                assert!(mat <= MAT_NOZZLE_INNER, "Invalid mat_id {mat} in {}", def.id);
                assert!(em >= 0.0 && em <= 1.0, "Invalid emissive {em} in {}", def.id);
                assert_ne!(mat, MAT_LEGACY, "Part {} still emits MAT_LEGACY vertex!", def.id);
                part_mats.insert(mat);
                all_mats_seen.insert(mat);
            }

            // Engines with bells must include both outer MAT_NOZZLE_METAL and inner MAT_NOZZLE_INNER.
            if def.category == PartCategory::Engine && def.id != "eng_ion_hall" {
                assert!(
                    part_mats.contains(&MAT_NOZZLE_METAL),
                    "Engine {} missing MAT_NOZZLE_METAL",
                    def.id
                );
                assert!(
                    part_mats.contains(&MAT_NOZZLE_INNER),
                    "Engine {} missing MAT_NOZZLE_INNER",
                    def.id
                );
            }
            // Heatshield must include MAT_HEATSHIELD and metallic backing MAT_STAINLESS.
            if def.id == "heat_shield_125" {
                assert!(part_mats.contains(&MAT_HEATSHIELD));
                assert!(part_mats.contains(&MAT_STAINLESS));
            }
            // Science instruments must include MAT_SOLAR_GLASS + MAT_GOLD_FOIL + MAT_ALUMINUM.
            if def.is_science() {
                assert!(part_mats.contains(&MAT_SOLAR_GLASS));
                assert!(part_mats.contains(&MAT_GOLD_FOIL));
                assert!(part_mats.contains(&MAT_ALUMINUM));
            }

            let entry = by_cat.entry(def.category).or_insert((0, usize::MAX, 0, 0));
            entry.0 += 1;
            entry.1 = entry.1.min(tris);
            entry.2 = entry.2.max(tris);
            entry.3 += tris;
        }

        eprintln!("=== V14-W2 Part Mesh Triangle Stats by Category ===");
        let mut grand_parts = 0usize;
        let mut grand_tris = 0usize;
        for (cat, (count, min_t, max_t, sum_t)) in &by_cat {
            let avg = sum_t / count;
            eprintln!("  {:<10} count={:2}  min={:4}  avg={:4}  max={:4}", format!("{cat:?}"), count, min_t, avg, max_t);
            grand_parts += count;
            grand_tris += sum_t;
        }
        eprintln!("  TOTAL      count={:2}  avg={:4} tris/part", grand_parts, grand_tris / grand_parts);

        // Verify all spacecraft material classes are actively used across the part catalog.
        for required in [
            MAT_WHITE_PAINT,
            MAT_SOFI_FOAM,
            MAT_STAINLESS,
            MAT_ALUMINUM,
            MAT_NOZZLE_METAL,
            MAT_HEATSHIELD,
            MAT_GOLD_FOIL,
            MAT_THERMAL_BLANKET,
            MAT_SOLAR_GLASS,
            MAT_EMISSIVE_LAMP,
            MAT_NOZZLE_INNER,
        ] {
            assert!(
                all_mats_seen.contains(&required),
                "Spacecraft material class {required} was never emitted by any part!"
            );
        }
    }
}

