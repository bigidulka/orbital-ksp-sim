//! Procedural KSP-grade aerospace 3D part geometry generator with static CPU mesh caching.
//!
//! Each `PartDef` is tessellated into local-space `MeshVertex` geometry **once** per
//! `(part_id, catalog_revision)` and cached in a `OnceLock<Mutex<HashMap<...>>>`.
//! Every frame, cached local meshes are simply transformed by `part_mat` (with optional tint/highlight
//! overrides for selection, hover, aerodynamic heating, or VAB ghost previews).
//!
//! Hero parts are sculpted from crease-smoothed lathes, conformal panels and swept tubes
//! (at most [`MAX_PART_TRIS`] triangles) and finished with [`bake_mesh_cavity_ao`].

use crate::scene::MeshVertex;
use glam::{Mat3, Mat4, Quat, Vec2, Vec3};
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

/// Triangle ceiling honoured by every procedural catalog part at any resize scale (the EVA astronaut is
/// a single on-screen hero mesh with its own ~4.2k budget).
#[allow(dead_code)]
pub const MAX_PART_TRIS: usize = 3_200;

/// Cached local-space mesh for one `PartDef`.
#[derive(Debug, Clone)]
pub struct CachedPartMesh {
    pub vertices: Vec<MeshVertex>,
    pub(super) flow_points: OnceLock<Vec<Vec3>>,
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
        if guard.len() > 160 {
            guard.retain(|(_, rev), _| *rev == catalog_rev);
        }
        guard.insert(key, Arc::clone(&built));
    }
    built
}

/// Procedural tank radius scale range.
pub const PART_RADIUS_SCALE_RANGE: std::ops::RangeInclusive<f32> = 0.5..=2.0;
/// Procedural tank height scale range.
pub const PART_HEIGHT_SCALE_RANGE: std::ops::RangeInclusive<f32> = 0.4..=3.0;
/// Scale quantization steps per unit (1 % increments).
const PART_SCALE_STEPS: f32 = 100.0;

type ScaledMeshKey = (String, u64, u16, u16);
static SCALED_MESH_CACHE: OnceLock<Mutex<HashMap<ScaledMeshKey, Arc<CachedPartMesh>>>> =
    OnceLock::new();

/// Clamp and quantize a procedural scale pair to the 1 % grid meshes are built and cached on.
fn quantize_part_scale(radius_scale: f32, height_scale: f32) -> (u16, u16) {
    let q = |s: f32, range: std::ops::RangeInclusive<f32>| {
        let s = if s.is_finite() { s } else { 1.0 };
        (s.clamp(*range.start(), *range.end()) * PART_SCALE_STEPS).round() as u16
    };
    (q(radius_scale, PART_RADIUS_SCALE_RANGE), q(height_scale, PART_HEIGHT_SCALE_RANGE))
}

/// Stable GPU mesh key for a scaled part (`"tank@r125h080"`), or the plain `part_id` at 100 % scale.
#[allow(dead_code)]
pub fn scaled_part_mesh_key(part_id: &str, radius_scale: f32, height_scale: f32) -> String {
    match quantize_part_scale(radius_scale, height_scale) {
        (100, 100) => part_id.to_owned(),
        (r, h) => format!("{part_id}@r{r:03}h{h:03}"),
    }
}

/// Retrieve (or generate & cache) a procedurally resized part mesh.
///
/// The part is re-sculpted at its new dimensions instead of being stretched by a matrix, so flanges,
/// clamps, pipes, rivets and isogrid pockets keep their real-world proportions. Scales are clamped to
/// [`PART_RADIUS_SCALE_RANGE`] / [`PART_HEIGHT_SCALE_RANGE`] and quantized to 1 %; unit scale shares
/// the regular [`get_or_build_part_mesh`] cache entry.
#[allow(dead_code)]
pub fn get_or_build_scaled_part_mesh(
    def: &PartDef,
    catalog_rev: u64,
    radius_scale: f32,
    height_scale: f32,
) -> Arc<CachedPartMesh> {
    let (r_q, h_q) = quantize_part_scale(radius_scale, height_scale);
    if (r_q, h_q) == (100, 100) {
        return get_or_build_part_mesh(def, catalog_rev);
    }
    let cache = SCALED_MESH_CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    let key = (def.id.clone(), catalog_rev, r_q, h_q);
    if let Ok(guard) = cache.lock() {
        if let Some(cached) = guard.get(&key) {
            return Arc::clone(cached);
        }
    }

    let mut scaled = def.clone();
    let (rs, hs) = (f64::from(r_q) / 100.0, f64::from(h_q) / 100.0);
    scaled.dimensions.radius_top *= rs;
    scaled.dimensions.radius_bottom *= rs;
    scaled.dimensions.height *= hs;
    let built = Arc::new(build_part_mesh_local(&scaled));
    if let Ok(mut guard) = cache.lock() {
        // Dragging a resize gizmo visits many sizes: drop everything no caller still holds
        if guard.len() >= 64 {
            guard.retain(|k, mesh| k.1 == catalog_rev && Arc::strong_count(mesh) > 1);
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
                return CachedPartMesh { vertices: glb_verts, flow_points: OnceLock::new() };
            }
        }
    }

    let mut verts = Vec::with_capacity(MAX_PART_TRIS * 3);
    match def.category {
        PartCategory::Pod => build_pod_or_probe(&mut verts, def),
        PartCategory::Tank => build_propellant_tank(&mut verts, def),
        PartCategory::Engine => build_engine(&mut verts, def),
        PartCategory::Decoupler => build_decoupler(&mut verts, def),
        PartCategory::Aero => build_aero_part(&mut verts, def),
        PartCategory::Utility => build_utility_part(&mut verts, def),
    }
    bake_mesh_cavity_ao(&mut verts);
    verts.shrink_to_fit();
    CachedPartMesh { vertices: verts, flow_points: OnceLock::new() }
}

// ============================================================================
// Color & material-detail utilities
// ============================================================================

const ALU: [f32; 3] = [0.64, 0.66, 0.70];
const ALU_DARK: [f32; 3] = [0.30, 0.33, 0.38];
const STEEL: [f32; 3] = [0.76, 0.78, 0.82];
const KAPTON: [f32; 3] = [0.90, 0.62, 0.22];
const TPS_BLACK: [f32; 3] = [0.10, 0.10, 0.115];
const FRAME_BLACK: [f32; 3] = [0.085, 0.095, 0.115];
const NOZZLE_DARK: [f32; 3] = [0.15, 0.155, 0.17];
const WINDOW_GLASS: [f32; 3] = [0.035, 0.070, 0.105];
const PAINT_WHITE: [f32; 3] = [0.92, 0.92, 0.94];
const PAINT_BLACK: [f32; 3] = [0.055, 0.06, 0.07];

/// Emissive weight tagging `MAT_SOLAR_GLASS` as a clean optical window pane (no photovoltaic grid).
const WINDOW_PANE_EM: f32 = 0.20;
/// Emissive weight tagging `MAT_SOLAR_GLASS` as photovoltaic wafers with busbars.
const SOLAR_CELL_EM: f32 = 0.08;

#[inline]
fn rgba_mat(c: [f32; 3], mat: u8, emissive: f32) -> [f32; 4] {
    [c[0], c[1], c[2], pack_mat_alpha(mat, emissive)]
}

/// Non-emissive material colour.
#[inline]
fn mt(c: [f32; 3], mat: u8) -> [f32; 4] {
    rgba_mat(c, mat, 0.0)
}

/// Structural materials never glow on their own, so their emissive slot carries the azimuthal detail
/// cell count `n` consumed by `INSTANCED_SOLID_FRAG_SRC` (which then zeroes the emissive weight):
/// - `MAT_STAINLESS` / `MAT_ALUMINUM`: machined triangular isogrid with `n` pockets per revolution
/// - `MAT_NOZZLE_METAL`: `n` brazed regenerative cooling tubes around the bell
/// - `MAT_HEATSHIELD` / `MAT_THERMAL_BLANKET`: `n` tiles / quilt diamonds wrapped around the axis
/// - `MAT_GOLD_FOIL` / `MAT_THERMAL_BLANKET` with `n == 1`: polished visor / fine suit fabric
#[inline]
fn mt_cells(c: [f32; 3], mat: u8, n: usize) -> [f32; 4] {
    rgba_mat(c, mat, (n.min(240) as f32) * 0.002)
}

/// Isogrid pockets per revolution and triangle row height for a hull band of radius `r`.
fn isogrid_cells(r: f32, pitch: f32) -> (usize, f32) {
    let n = (TAU * r / pitch).round().clamp(8.0, 200.0);
    (n as usize, TAU * r / n * 0.866_025_4)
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

#[inline]
fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

// ============================================================================
// Sculpting kit: shared-topology patches with crease-aware normals & outward CCW winding
// ============================================================================

/// Unit radial direction at azimuth `a` around the part's +Y axis.
#[inline]
fn radial(a: f32) -> Vec3 {
    Vec3::new(a.cos(), 0.0, a.sin())
}

#[inline]
fn at(p: Vec3) -> Mat4 {
    Mat4::from_translation(p)
}

/// Shared-topology surface; face normals are averaged across edges shallower than the crease angle,
/// so curved skins stay smooth while chamfers, flanges and pocket lips keep razor-crisp highlights.
#[derive(Default)]
struct Patch {
    pos: Vec<Vec3>,
    tri: Vec<([u32; 3], [[f32; 4]; 3])>,
}

impl Patch {
    /// Triangulate `rows` consecutive loops of `n` points starting at vertex `base`.
    fn stitch(
        &mut self,
        base: u32,
        n: u32,
        rows: u32,
        closed: bool,
        col: impl Fn(usize, usize) -> [f32; 4],
    ) {
        let cols = if closed { n } else { n - 1 };
        for r in 0..rows.saturating_sub(1) {
            for c in 0..cols {
                let a = base + r * n + c;
                let b = base + r * n + (c + 1) % n;
                let k = [col(r as usize, c as usize); 3];
                self.tri.push(([a, b, b + n], k));
                self.tri.push(([a, b + n, a + n], k));
            }
        }
    }

    /// Close loop `first..first + n` with a triangle fan around a new hub vertex.
    fn fan(&mut self, first: u32, n: u32, hub: Vec3, flip: bool, col: [f32; 4]) {
        let h = self.pos.len() as u32;
        self.pos.push(hub);
        for c in 0..n {
            let a = first + c;
            let b = first + (c + 1) % n;
            self.tri.push((if flip { [b, a, h] } else { [a, b, h] }, [col; 3]));
        }
    }

    fn emit(&self, verts: &mut Vec<MeshVertex>, xf: Mat4, crease_deg: f32) {
        let cos = crease_deg.to_radians().cos();
        let unit: Vec<Vec3> = self
            .tri
            .iter()
            .map(|(t, _)| {
                let [a, b, c] = t.map(|i| self.pos[i as usize]);
                (b - a).cross(c - a).normalize_or_zero()
            })
            .collect();

        // Compressed vertex -> (face, corner angle) adjacency. Angle weights make the normal independent
        // of which way each quad is split, so azimuths stay exact for cooling tubes and hull bands.
        let mut start = vec![0u32; self.pos.len() + 1];
        for (t, _) in &self.tri {
            for &v in t {
                start[v as usize + 1] += 1;
            }
        }
        for i in 1..start.len() {
            start[i] += start[i - 1];
        }
        let mut fill = start.clone();
        let mut adj = vec![(0u32, 0.0_f32); self.tri.len() * 3];
        for (fi, (t, _)) in self.tri.iter().enumerate() {
            for (k, &v) in t.iter().enumerate() {
                let p = |i: usize| self.pos[t[(k + i) % 3] as usize];
                let angle = (p(1) - p(0)).normalize_or_zero().dot((p(2) - p(0)).normalize_or_zero()).clamp(-1.0, 1.0).acos();
                adj[fill[v as usize] as usize] = (fi as u32, angle);
                fill[v as usize] += 1;
            }
        }

        let nm = Mat3::from_mat4(xf);
        verts.reserve(self.tri.len() * 3);
        for (fi, (t, col)) in self.tri.iter().enumerate() {
            if unit[fi] == Vec3::ZERO {
                continue;
            }
            for (k, &v) in t.iter().enumerate() {
                let near = &adj[start[v as usize] as usize..start[v as usize + 1] as usize];
                let n: Vec3 = near
                    .iter()
                    .filter(|(g, _)| unit[*g as usize].dot(unit[fi]) >= cos)
                    .map(|&(g, angle)| unit[g as usize] * angle)
                    .sum();
                verts.push(MeshVertex {
                    pos: xf.transform_point3(self.pos[v as usize]).to_array(),
                    normal: (nm * n).normalize_or(nm * unit[fi]).to_array(),
                    color: col[k],
                });
            }
        }
    }
}

/// Surface of revolution around +Y described as a walked profile of `(radius, y)` points.
///
/// Every segment owns its material (no colour or `mat_id` bleeding between rings). Walking **up**
/// yields outward-facing skin, walking inward over a top yields an upward face and walking **down**
/// yields inward-facing bores, so one profile can describe a full thick shell.
struct Lathe {
    pts: Vec<Vec2>,
    col: Vec<[[f32; 4]; 2]>,
}

impl Lathe {
    fn start(r: f32, y: f32) -> Self {
        Self { pts: vec![Vec2::new(r, y)], col: Vec::new() }
    }

    fn end(&self) -> Vec2 {
        self.pts[self.pts.len() - 1]
    }

    fn to(self, r: f32, y: f32, c: [f32; 4]) -> Self {
        self.grad(r, y, c, c)
    }

    /// Segment blending from `c0` to `c1` (both must share one material class).
    fn grad(mut self, r: f32, y: f32, c0: [f32; 4], c1: [f32; 4]) -> Self {
        self.pts.push(Vec2::new(r, y));
        self.col.push([c0, c1]);
        self
    }

    /// Machined flange: chamfer out to `r_out`, flat land, chamfer back to `r_end` at `y1`.
    fn flange(self, r_out: f32, y1: f32, r_end: f32, c: [f32; 4]) -> Self {
        let y0 = self.end().y;
        let ch = (y1 - y0) * 0.22;
        self.to(r_out, y0 + ch, c).to(r_out, y1 - ch, c).to(r_end, y1, c)
    }

    /// Two-facet circumferential weld bead returning to the current radius at `y1`.
    fn bead(self, r_out: f32, y1: f32, c: [f32; 4]) -> Self {
        let p = self.end();
        self.to(r_out, (p.y + y1) * 0.5, c).to(p.x, y1, c)
    }

    fn turn(&self, verts: &mut Vec<MeshVertex>, xf: Mat4, segs: usize) {
        self.turn_with(verts, xf, segs, 0.0, (414.0 / segs as f32).max(34.0), |s, _| self.col[s]);
    }

    /// Full control: azimuth `phase`, crease angle (below `360 / segs` keeps flat facets) and a
    /// per-`(profile segment, azimuth index)` colour override for painted roll patterns.
    fn turn_with(
        &self,
        verts: &mut Vec<MeshVertex>,
        xf: Mat4,
        segs: usize,
        phase: f32,
        crease_deg: f32,
        col: impl Fn(usize, usize) -> [[f32; 4]; 2],
    ) {
        let n = segs as u32;
        let mut p = Patch::default();
        for q in &self.pts {
            for i in 0..segs {
                let a = phase + TAU * (i as f32) / (segs as f32);
                p.pos.push(Vec3::new(q.x * a.cos(), q.y, q.x * a.sin()));
            }
        }
        // Poles collapse onto one shared vertex so domes shade smoothly through the apex
        let id = |row: usize, i: u32| {
            let first = row as u32 * n;
            if self.pts[row].x < 1e-5 { first } else { first + i % n }
        };
        for row in 0..self.pts.len() - 1 {
            for i in 0..n {
                let (a, b) = (id(row, i), id(row, i + 1));
                let (d, c) = (id(row + 1, i), id(row + 1, i + 1));
                let [c0, c1] = col(row, i as usize);
                if a != b {
                    p.tri.push(([a, c, b], [c0, c1, c0]));
                }
                if c != d {
                    p.tri.push(([a, d, c], [c0, c1, c1]));
                }
            }
        }
        p.emit(verts, xf, crease_deg);
    }
}

/// Location on a surface of revolution: azimuth, height, skin radius and meridian slope `dr/dy`.
#[derive(Clone, Copy)]
struct Spot {
    az: f32,
    y: f32,
    r: f32,
    slope: f32,
}

impl Spot {
    fn cyl(az: f32, y: f32, r: f32) -> Self {
        Self { az, y, r, slope: 0.0 }
    }

    /// Conformal mapping of flat panel coordinates (`x` right, `y` up the skin) at height `lift`.
    fn map(&self, q: Vec2, lift: f32) -> Vec3 {
        let inv = 1.0 / (1.0 + self.slope * self.slope).sqrt();
        let (tr, ty) = (self.slope * inv, inv);
        let r = self.r + tr * q.y + ty * lift;
        radial(self.az - q.x / self.r.max(1e-3)) * r + Vec3::Y * (self.y + ty * q.y - tr * lift)
    }

    /// Tangent frame with X right, Y up the skin and Z along the outward normal.
    fn frame(&self, lift: f32) -> Mat4 {
        let o = self.map(Vec2::ZERO, lift);
        let z = self.map(Vec2::ZERO, lift + 1.0) - o;
        let x = Vec3::Y.cross(z).normalize_or(Vec3::X);
        Mat4::from_cols(x.extend(0.0), z.cross(x).extend(0.0), z.extend(0.0), o.extend(1.0))
    }
}

/// Offset a CCW convex outline inwards and round its corners with a fixed point count, so successive
/// insets stitch directly into bevels, bezels and recesses.
fn rounded_outline(v: &[Vec2], inset: f32, radius: f32, side: usize) -> Vec<Vec2> {
    const ARC: usize = 2;
    let n = v.len();
    let corner = |i: usize| -> [Vec2; ARC + 1] {
        let (a, b, c) = (v[(i + n - 1) % n], v[i], v[(i + 1) % n]);
        let (e0, e1) = ((b - a).normalize_or(Vec2::X), (c - b).normalize_or(Vec2::Y));
        let (n0, n1) = (e0.perp(), e1.perp());
        let p = b + (n0 + n1) * (inset / (1.0 + n0.dot(n1)).max(0.05));
        let turn = e0.angle_to(e1);
        let hub = p - e0 * (radius * (turn * 0.5).tan()) + n0 * radius;
        std::array::from_fn(|k| hub + Vec2::from_angle(turn * k as f32 / ARC as f32).rotate(-n0) * radius)
    };
    let mut out = Vec::with_capacity(n * (ARC + side));
    for i in 0..n {
        let c = corner(i);
        let next = corner((i + 1) % n)[0];
        out.extend_from_slice(&c);
        out.extend((1..side).map(|k| c[ARC].lerp(next, k as f32 / side as f32)));
    }
    out
}

/// Stack of `(inset, corner radius, lift, colour)` outlines draped over a surface by `map`; the last
/// outline is closed with `fill` concentric rings so caps follow hull curvature.
fn push_panel(
    verts: &mut Vec<MeshVertex>,
    outline: &[Vec2],
    steps: &[(f32, f32, f32, [f32; 4])],
    side: usize,
    fill: usize,
    map: impl Fn(Vec2, f32) -> Vec3,
) {
    let Some(&(inset, radius, lift, cap)) = steps.last() else {
        return;
    };
    let mut p = Patch::default();
    for &(i, r, z, _) in steps {
        p.pos.extend(rounded_outline(outline, i, r, side).into_iter().map(|q| map(q, z)));
    }
    let ring = rounded_outline(outline, inset, radius, side);
    let n = ring.len() as u32;
    let c = ring.iter().copied().sum::<Vec2>() / n as f32;
    for k in 1..fill {
        let t = 1.0 - k as f32 / fill as f32;
        p.pos.extend(ring.iter().map(|&q| map(c + (q - c) * t, lift)));
    }
    let rows = (steps.len() + fill.max(1) - 1) as u32;
    // Each wall wears the colour of the outline it rises from; only the closing cap uses the last one
    p.stitch(0, n, rows, true, |r, _| if r + 1 < steps.len() { steps[r].3 } else { cap });
    p.fan((rows - 1) * n, n, map(c, lift), false, cap);
    p.emit(verts, Mat4::IDENTITY, 32.0);
}

fn rect(w: f32, h: f32) -> [Vec2; 4] {
    trapezoid(w, w, h)
}

/// CCW trapezoid outline with bottom width `wb`, top width `wt`.
fn trapezoid(wb: f32, wt: f32, h: f32) -> [Vec2; 4] {
    [
        Vec2::new(-wb * 0.5, -h * 0.5),
        Vec2::new(wb * 0.5, -h * 0.5),
        Vec2::new(wt * 0.5, h * 0.5),
        Vec2::new(-wt * 0.5, h * 0.5),
    ]
}

/// Deeply recessed viewport: chamfered dark-metal bezel standing proud of the skin with the specular
/// pane sunk to its foot.
fn push_viewport(
    verts: &mut Vec<MeshVertex>,
    outline: &[Vec2],
    lift: f32,
    rim: f32,
    side: usize,
    map: impl Fn(Vec2, f32) -> Vec3,
) {
    let frame = mt(FRAME_BLACK, MAT_ALUMINUM);
    let pane = rgba_mat(WINDOW_GLASS, MAT_SOLAR_GLASS, WINDOW_PANE_EM);
    push_panel(
        verts,
        outline,
        &[
            (0.0, rim * 1.5, -0.01, frame),
            (rim * 0.08, rim * 1.4, lift * 0.70, frame),
            (rim * 0.40, rim * 1.2, lift, mt(ALU_DARK, MAT_ALUMINUM)),
            (rim * 0.92, rim * 0.9, lift * 0.92, frame),
            (rim, rim * 0.8, lift * 0.24, pane),
        ],
        side,
        1,
        map,
    );
}

/// Circular sweep along a path of `(centre, radius)` stations with parallel-transported frames.
/// Segment `i` is coloured by `col(i)`; the far end is closed with `col(path.len() - 1)`.
fn push_tube(
    verts: &mut Vec<MeshVertex>,
    path: &[(Vec3, f32)],
    segs: usize,
    col: impl Fn(usize) -> [f32; 4],
) {
    sweep(verts, path, segs, true, col);
}

fn sweep(
    verts: &mut Vec<MeshVertex>,
    path: &[(Vec3, f32)],
    segs: usize,
    cap: bool,
    col: impl Fn(usize) -> [f32; 4],
) {
    let last = path.len() - 1;
    let tangent =
        |i: usize| (path[(i + 1).min(last)].0 - path[i.saturating_sub(1)].0).normalize_or(Vec3::Y);
    let mut p = Patch::default();
    let mut side = tangent(0).any_orthonormal_vector();
    for (i, &(c, r)) in path.iter().enumerate() {
        let t = tangent(i);
        side = (side - t * side.dot(t)).normalize_or(t.any_orthonormal_vector());
        let up = t.cross(side);
        for s in 0..segs {
            let a = TAU * (s as f32) / (segs as f32);
            p.pos.push(c + (side * a.cos() + up * a.sin()) * r);
        }
    }
    let n = segs as u32;
    p.stitch(0, n, path.len() as u32, true, |r, _| col(r));
    if cap {
        p.fan(last as u32 * n, n, path[last].0, false, col(last));
    }
    p.emit(verts, Mat4::IDENTITY, (414.0 / segs as f32).max(40.0));
}

/// Constant-radius pipe through `pts` with swept elbows of bend radius `bend` (ends buried in fittings).
fn push_pipe(verts: &mut Vec<MeshVertex>, pts: &[Vec3], radius: f32, bend: f32, segs: usize, col: [f32; 4]) {
    let mut path = vec![(pts[0], radius)];
    for w in pts.windows(3) {
        let (a, b, c) = (w[0], w[1], w[2]);
        let p = b + (a - b).normalize_or_zero() * bend.min((a - b).length() * 0.49);
        let q = b + (c - b).normalize_or_zero() * bend.min((c - b).length() * 0.49);
        path.extend((0..=2).map(|k| {
            let t = k as f32 / 2.0;
            (p.lerp(b, t).lerp(b.lerp(q, t), t), radius)
        }));
    }
    path.push((pts[pts.len() - 1], radius));
    sweep(verts, &path, segs, false, |_| col);
}

/// Straight structural strut (ends buried in their fittings).
fn push_strut(verts: &mut Vec<MeshVertex>, a: Vec3, b: Vec3, radius: f32, color: [f32; 4]) {
    sweep(verts, &[(a, radius), (b, radius)], 8, false, |_| color);
}

/// Telescoping hydraulic actuator: fat barrel, polished rod and clevis collars.
fn push_actuator(verts: &mut Vec<MeshVertex>, a: Vec3, b: Vec3, radius: f32, barrel: [f32; 4]) {
    let p = |t: f32| a.lerp(b, t);
    let path = [
        (p(0.0), radius * 0.7),
        (p(0.06), radius),
        (p(0.52), radius),
        (p(0.55), radius * 0.48),
        (p(0.92), radius * 0.48),
        (p(1.0), radius * 0.8),
    ];
    sweep(verts, &path, 7, false, |s| if s < 3 { barrel } else { mt(STEEL, MAT_STAINLESS) });
}

/// Raised rib following `(base point, outward direction, height)` stations.
fn push_rib(verts: &mut Vec<MeshVertex>, path: &[(Vec3, Vec3, f32)], width: f32, col: [f32; 4]) {
    let last = path.len() - 1;
    let mut p = Patch::default();
    for (i, &(b, out, h)) in path.iter().enumerate() {
        let t = (path[(i + 1).min(last)].0 - path[i.saturating_sub(1)].0).normalize_or(Vec3::Y);
        let w = t.cross(out).normalize_or(Vec3::X) * (width * 0.5);
        p.pos.extend([b - w, b - w * 0.72 + out * h, b + w * 0.72 + out * h, b + w]);
    }
    p.stitch(0, 4, path.len() as u32, false, |_, _| col);
    p.emit(verts, Mat4::IDENTITY, 24.0);
}

/// Hull-mounted chamfered block standing on local `z = 0` (open base, 18 tris).
fn push_block(verts: &mut Vec<MeshVertex>, xf: Mat4, size: Vec3, bevel: f32, color: [f32; 4]) {
    let b = bevel.min(size.x.min(size.y) * 0.3).min(size.z * 0.6);
    let mut p = Patch::default();
    for (inset, z) in [(0.0, 0.0), (0.0, size.z - b), (b, size.z)] {
        p.pos.extend(rect(size.x - inset * 2.0, size.y - inset * 2.0).map(|q| q.extend(z)));
    }
    p.stitch(0, 4, 3, true, |_, _| color);
    p.tri.push(([8, 9, 10], [color; 3]));
    p.tri.push(([8, 10, 11], [color; 3]));
    p.emit(verts, xf, 20.0);
}

/// Free-standing chamfered box (both Z faces closed, 32 tris).
fn push_beveled_box(verts: &mut Vec<MeshVertex>, xf: Mat4, size: Vec3, bevel: f32, color: [f32; 4]) {
    let half = Vec3::new(size.x, size.y, size.z * 0.5);
    push_block(verts, xf, half, bevel, color);
    push_block(verts, xf * Mat4::from_rotation_y(PI), half, bevel, color);
}

/// Low-profile domed bolt head standing on local `z = 0` (6 tris).
fn push_bolt(verts: &mut Vec<MeshVertex>, xf: Mat4, radius: f32, color: [f32; 4]) {
    let mut p = Patch::default();
    p.pos.extend((0..6).map(|i| (Vec2::from_angle(TAU * i as f32 / 6.0) * radius).extend(0.0)));
    p.fan(0, 6, Vec3::Z * radius * 0.75, false, color);
    p.emit(verts, xf, 50.0);
}

/// Smooth ellipsoid (`lon * (lat - 1) * 2` tris) for COPV bottles, helmets and knuckles.
fn push_ellipsoid(verts: &mut Vec<MeshVertex>, xf: Mat4, radii: Vec3, lon: usize, lat: usize, color: [f32; 4]) {
    let mut l = Lathe::start(0.0, -1.0);
    for i in 1..=lat {
        let a = PI * (i as f32) / (lat as f32);
        let r = if i == lat { 0.0 } else { a.sin() };
        l = l.to(r, -a.cos(), color);
    }
    let from = verts.len();
    l.turn_with(verts, Mat4::IDENTITY, lon, 0.0, 80.0, |_, _| [color; 2]);
    let nm = Mat3::from_mat4(xf);
    for v in &mut verts[from..] {
        let n = Vec3::from_array(v.pos);
        v.pos = xf.transform_point3(n * radii).to_array();
        v.normal = (nm * (n / radii)).normalize_or(Vec3::Y).to_array();
    }
}

fn push_sphere(verts: &mut Vec<MeshVertex>, c: Vec3, r: f32, lon: usize, lat: usize, color: [f32; 4]) {
    push_ellipsoid(verts, at(c), Vec3::splat(r), lon, lat, color);
}

/// Gold-foil wrapped composite helium pressure bottle.
fn push_copv(verts: &mut Vec<MeshVertex>, c: Vec3, r: f32, lon: usize) {
    push_sphere(verts, c, r, lon, lon / 2 + 1, mt(KAPTON, MAT_GOLD_FOIL));
}

/// Open conical thruster nozzle along `dir` with a dark bore.
fn push_thruster(verts: &mut Vec<MeshVertex>, base: Vec3, dir: Vec3, len: f32, r_exit: f32) {
    let rot = Quat::from_rotation_arc(Vec3::NEG_Y, dir.normalize_or(Vec3::NEG_Y));
    let xf = Mat4::from_rotation_translation(rot, base);
    let skin = mt(NOZZLE_DARK, MAT_NOZZLE_METAL);
    let bore = mt([0.02, 0.02, 0.022], MAT_HEATSHIELD);
    Lathe::start(0.0, -len * 0.25).to(r_exit, -len, bore).to(r_exit * 0.36, 0.0, skin).turn(verts, xf, 7);
}

/// Machined 4-way RCS cluster in a hull tangent frame (`z` = outward).
fn push_rcs_quad(verts: &mut Vec<MeshVertex>, xf: Mat4, s: f32, skin: [f32; 4]) {
    push_block(verts, xf, Vec3::new(0.21, 0.25, 0.022) * s, 0.008 * s, skin);
    push_block(verts, xf * at(Vec3::Z * 0.02 * s), Vec3::new(0.115, 0.135, 0.066) * s, 0.018 * s, mt(ALU_DARK, MAT_ALUMINUM));
    for (sx, sy) in [(-1.0_f32, -1.0_f32), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)] {
        push_bolt(verts, xf * at(Vec3::new(sx * 0.085, sy * 0.105, 0.021) * s), 0.0085 * s, mt(STEEL, MAT_STAINLESS));
    }
    let nm = Mat3::from_mat4(xf);
    for (dx, dy) in [(1.0_f32, 0.0_f32), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0)] {
        let base = Vec3::new(dx * 0.042, dy * 0.052, 0.060) * s;
        let dir = nm * Vec3::new(dx, dy, 0.42);
        push_thruster(verts, xf.transform_point3(base), dir, 0.078 * s, 0.031 * s);
    }
}

/// Crew handrail: bent tube with sunk feet, spanning `a -> b` in a tangent frame.
fn push_handrail(verts: &mut Vec<MeshVertex>, xf: Mat4, a: Vec2, b: Vec2, lift: f32, col: [f32; 4]) {
    let p = |q: Vec2, z: f32| xf.transform_point3(q.extend(z));
    push_pipe(verts, &[p(a, -0.02), p(a, lift), p(b, lift), p(b, -0.02)], lift * 0.21, lift * 0.45, 5, col);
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

/// Androgynous docking port: machined collar, sunk tunnel with pressure hatch, guide petals & latches.
fn push_docking_port(verts: &mut Vec<MeshVertex>, r: f32, y_top: f32, depth: f32, segs: usize) {
    let collar = mt(ALU, MAT_ALUMINUM);
    let dark = mt(FRAME_BLACK, MAT_ALUMINUM);
    let steel = mt(STEEL, MAT_STAINLESS);
    let y0 = y_top - depth;
    Lathe::start(r * 0.94, y0)
        .flange(r, y0 + depth * 0.34, r * 0.93, dark)
        .to(r * 0.93, y_top - depth * 0.18, collar)
        .to(r * 0.97, y_top, collar)
        .to(r * 0.80, y_top, steel)
        .to(r * 0.76, y_top - depth * 0.80, dark)
        .to(r * 0.46, y_top - depth * 0.80, dark)
        .to(r * 0.42, y_top - depth * 0.56, collar)
        .to(0.0, y_top - depth * 0.56, collar)
        .turn(verts, Mat4::IDENTITY, segs);
    // 3 inward-canted guide petals + 6 capture latches around the interface ring
    for k in 0..3 {
        let a = TAU * (k as f32) / 3.0 + FRAC_PI_2;
        let m = Spot::cyl(a, y_top - depth * 0.42, r * 0.70).frame(0.0) * Mat4::from_rotation_x(-0.30);
        push_block(verts, m * Mat4::from_rotation_y(PI), Vec3::new(r * 0.36, depth * 0.72, r * 0.05), r * 0.016, steel);
    }
    for k in 0..6 {
        let a = TAU * (k as f32 + 0.5) / 6.0;
        let m = Spot::cyl(a, y_top - depth * 0.40, r * 0.92).frame(0.0);
        push_block(verts, m, Vec3::new(r * 0.13, depth * 0.52, r * 0.085), r * 0.02, dark);
    }
    // Rendezvous alignment ring & 3 recessed guide beacons (readable on orbital approach)
    let beacon = rgba_mat([0.28, 0.92, 0.52], MAT_WHITE_PAINT, 0.72);
    let target = mt(PAINT_BLACK, MAT_WHITE_PAINT);
    Lathe::start(r * 0.28, y_top - depth * 0.56)
        .to(r * 0.32, y_top - depth * 0.56, target)
        .to(r * 0.32, y_top - depth * 0.535, target)
        .to(r * 0.28, y_top - depth * 0.535, target)
        .turn(verts, Mat4::IDENTITY, 18);
    for k in 0..3 {
        let a = TAU * (k as f32) / 3.0 + PI / 6.0;
        let p = Vec3::new(a.cos() * r * 0.87, y_top + 0.008, a.sin() * r * 0.87);
        push_sphere(verts, p, (r * 0.028).max(0.012), 6, 4, beacon);
    }
}

/// Round hatch window with a chamfered bezel, in a tangent frame.
fn push_porthole(verts: &mut Vec<MeshVertex>, xf: Mat4, r: f32, lift: f32) {
    let frame = mt(FRAME_BLACK, MAT_ALUMINUM);
    let pane = rgba_mat(WINDOW_GLASS, MAT_SOLAR_GLASS, WINDOW_PANE_EM);
    let k = r * 0.98; // a square with near-full corner radius is a 12-gon circle
    push_panel(
        verts,
        &rect(r * 2.0, r * 2.0),
        &[(0.0, k, -0.004, frame), (r * 0.06, k * 0.94, lift, frame), (r * 0.24, k * 0.76, lift, frame), (r * 0.28, k * 0.72, lift * 0.2, pane)],
        1,
        1,
        |q, z| xf.transform_point3(q.extend(z)),
    );
}

fn build_crew_capsule(verts: &mut Vec<MeshVertex>, def: &PartDef, rt: f32, rb: f32, h: f32) {
    let hh = h * 0.5;
    let is_nose = def.dimensions.kind == ShapeKind::Cone;
    let hull_mat = resolve_body_material(def);
    let hull = def.color_rgb;
    let segs = lathe_segs(rb);
    let quilt = if hull_mat == MAT_THERMAL_BLANKET { (TAU * rb / 0.24).round() as usize } else { 0 };
    let skin = |k: f32| mt_cells(shade(hull, k), hull_mat, quilt);
    let tiles = mt_cells(TPS_BLACK, MAT_HEATSHIELD, (TAU * rb / 0.16).round() as usize);
    let ablator = mt(mix3(TPS_BLACK, [0.26, 0.19, 0.14], 0.35), MAT_HEATSHIELD);
    let steel = mt(STEEL, MAT_STAINLESS);
    let alu = mt(ALU, MAT_ALUMINUM);
    let dark = mt(ALU_DARK, MAT_ALUMINUM);

    // Convex pressure-hull meridian (ogive for the nose, gently bulged cone for capsules)
    let power = if is_nose { 1.75 } else { 1.45 };
    let y_at = |t: f32| -hh + h * t;
    let r_at = |t: f32| rt + (rb * 0.99 - rt) * (1.0 - t.clamp(0.0, 1.0).powf(power));
    let spot = |az: f32, t: f32| Spot {
        az,
        y: y_at(t),
        r: r_at(t),
        slope: (r_at(t + 0.02) - r_at(t - 0.02)) / (h * 0.04),
    };

    // Ablative TPS base -> machined separation ring -> pressure hull
    let mut l = Lathe::start(0.0, -hh)
        .to(rb * 0.93, y_at(0.012), ablator)
        .to(rb * 1.003, y_at(0.055), ablator)
        .to(rb * 1.003, y_at(0.115), tiles)
        .to(r_at(0.125) * 0.982, y_at(0.125), dark)
        .to(r_at(0.145) * 0.982, y_at(0.145), steel)
        .to(r_at(0.155), y_at(0.155), dark);
    let t_top: f32 = if is_nose { 0.93 } else { 0.86 };
    let hull_from = l.col.len();
    let stations: &[f32] = if is_nose {
        &[0.30, 0.43, 0.56, 0.68, 0.79, 0.87, 0.93]
    } else {
        &[0.32, 0.50, 0.68, 0.79, 0.86]
    };
    for (i, &t) in stations.iter().enumerate() {
        let stripe = !is_nose && i + 2 == stations.len();
        let c = if stripe { mt(def.accent_rgb, MAT_WHITE_PAINT) } else { skin(1.0) };
        l = l.to(r_at(t), y_at(t), c);
    }
    let hull_to = l.col.len();
    if is_nose {
        l = l
            .to(r_at(0.965), y_at(0.965), steel)
            .to(rt * 0.62, y_at(0.99), steel)
            .to(0.0, hh, steel)
    } else {
        let rc = rt * 1.02;
        l = l.to(r_at(t_top) * 0.965, y_at(t_top + 0.008), dark).to(rc, y_at(0.925), skin(0.94)).to(rt * 0.6, y_at(0.93), dark)
    }
    // Crew ship nose: black hex-tile belly over the -Z half, bare stainless elsewhere
    l.turn_with(verts, Mat4::IDENTITY, segs, 0.0, 34.0, |s, i| {
        let a = TAU * (i as f32 + 0.5) / segs as f32;
        if is_nose && (hull_from..hull_to).contains(&s) && a.sin() < -0.25 {
            [tiles; 2]
        } else {
            l.col[s]
        }
    });
    if !is_nose {
        push_docking_port(verts, rt, hh, h * 0.085, 22);
    }

    // Recessed trapezoidal flight-deck viewports facing +Z
    let win_t = if is_nose { 0.60 } else { 0.50 };
    let win_w = (rb * 0.40).clamp(0.20, 0.46);
    let win_h = (h * 0.21).clamp(0.20, 0.44);
    let lift = (rb * 0.045).clamp(0.026, 0.050);
    let wide: &[f32] = if rb >= 1.0 { &[-0.82, -0.28, 0.28, 0.82] } else { &[-0.72, 0.0, 0.72] };
    for &da in wide {
        let s = spot(FRAC_PI_2 + da * if is_nose { 1.18 } else { 1.0 }, win_t);
        push_viewport(verts, &trapezoid(win_w, win_w * 0.74, win_h), lift, win_w * 0.105, 2, |q, z| s.map(q, z));
    }

    // Sculpted side crew hatch: sealed frame, recessed seam, port-hole, handle bar & twin hinges
    let hatch = spot(if is_nose { 0.12 } else { -FRAC_PI_2 }, if is_nose { 0.33 } else { 0.40 });
    let (hw, hht) = ((rb * 0.56).clamp(0.32, 0.64), (h * 0.36).clamp(0.36, 0.72));
    let door = mt(mix3(hull, ALU, 0.35), if hull_mat == MAT_STAINLESS { MAT_STAINLESS } else { MAT_WHITE_PAINT });
    push_panel(
        verts,
        &rect(hw, hht),
        &[
            (0.0, hw * 0.24, -0.01, alu),
            (hw * 0.022, hw * 0.22, lift * 0.75, alu),
            (hw * 0.085, hw * 0.18, lift * 0.75, dark),
            (hw * 0.100, hw * 0.17, lift * 0.22, dark),
            (hw * 0.140, hw * 0.15, lift * 0.62, door),
        ],
        2,
        2,
        |q, z| hatch.map(q, z),
    );
    let hf = hatch.frame(lift * 0.62);
    push_porthole(verts, hf * at(Vec3::Y * hht * 0.20), hw * 0.17, lift * 0.6);
    push_handrail(verts, hf, Vec2::new(-hw * 0.20, -hht * 0.16), Vec2::new(hw * 0.20, -hht * 0.16), hw * 0.085, steel);
    for sy in [-1.0_f32, 1.0] {
        let m = hf * at(Vec3::new(hw * 0.40, sy * hht * 0.24, -lift * 0.2));
        push_block(verts, m, Vec3::new(hw * 0.24, hht * 0.085, lift * 0.95), 0.008, steel);
    }

    // 4-way RCS clusters on the aft shoulder + external handrails and navigation lights
    let rs = (rb / 0.625).powf(0.62);
    for k in 0..4 {
        let s = spot(FRAC_PI_2 * (k as f32) + PI * 0.25, if is_nose { 0.79 } else { 0.245 });
        push_rcs_quad(verts, s.frame(-0.006), rs, if is_nose { steel } else { mt(PAINT_WHITE, MAT_WHITE_PAINT) });
    }
    let rail = mt([0.86, 0.40, 0.10], MAT_WHITE_PAINT);
    for sx in [-1.0_f32, 1.0] {
        let m = Spot { az: hatch.az + sx * (hw * 0.78) / hatch.r, ..hatch }.frame(0.0);
        push_handrail(verts, m, Vec2::new(0.0, -hht * 0.34), Vec2::new(0.0, hht * 0.34), 0.052 * rs, rail);
    }
    for (az, rgb) in [(PI, [0.60, 0.03, 0.02]), (0.0, [0.03, 0.55, 0.10])] {
        let s = spot(az, if is_nose { 0.70 } else { 0.74 });
        push_block(verts, s.frame(-0.004), Vec3::new(0.052, 0.030, 0.018) * rs, 0.005, dark);
        push_block(verts, s.frame(0.012 * rs), Vec3::new(0.030, 0.015, 0.008) * rs, 0.003, rgba_mat(rgb, MAT_EMISSIVE_LAMP, 0.30));
    }
}

fn build_lander_can(verts: &mut Vec<MeshVertex>, def: &PartDef, rt: f32, rb: f32, h: f32) {
    let hh = h * 0.5;
    let hull = mt(def.color_rgb, resolve_body_material(def));
    let foil = mt(mix3(def.accent_rgb, KAPTON, 0.7), MAT_GOLD_FOIL);
    let frame = mt(ALU_DARK, MAT_ALUMINUM);
    let alu = mt(ALU, MAT_ALUMINUM);
    let steel = mt(STEEL, MAT_STAINLESS);

    // Octagonal pressure cabin: foil-wrapped descent skirt, blanket walls, chamfered roof
    let oct = PI / 8.0;
    let (lo, hi) = (rb * 1.03, rt * 1.03);
    let cabin = Lathe::start(0.0, -hh)
        .to(lo * 0.84, -hh, frame)
        .to(lo * 0.93, -hh + h * 0.035, frame)
        .to(lo, -hh + h * 0.10, foil)
        .to(lo, -hh + h * 0.26, foil)
        .flange(lo * 1.022, -hh + h * 0.31, lo * 0.985, alu)
        .to(hi * 0.985, hh - h * 0.28, hull)
        .flange(hi * 1.010, hh - h * 0.245, hi * 0.97, alu)
        .to(hi * 0.74, hh - h * 0.085, hull)
        .to(rt * 0.50, hh - h * 0.085, foil);
    let wall = 7;
    // Alternate cabin facets carry gold MLI like the LM ascent stage
    cabin.turn_with(verts, Mat4::IDENTITY, 8, oct, 20.0, |s, i| {
        if s == wall && i % 2 == 1 { [foil; 2] } else { cabin.col[s] }
    });
    push_docking_port(verts, rt * 0.56, hh, h * 0.13, 24);

    let inr = lo * oct.cos();
    let face = |k: f32| Spot::cyl(FRAC_PI_2 + k * PI / 4.0, 0.0, inr * 0.985);

    // Twin downward-canted triangular LM observation windows on the front facets
    for sx in [-1.0_f32, 1.0] {
        let m = face(0.0).frame(0.0) * at(Vec3::new(sx * rb * 0.205, h * 0.085, 0.004));
        let tri = [
            Vec2::new(-sx * rb * 0.13, -h * 0.125),
            Vec2::new(sx * rb * 0.14, h * 0.115),
            Vec2::new(-sx * rb * 0.15, h * 0.125),
        ];
        let ccw: Vec<Vec2> = if sx > 0.0 { tri.to_vec() } else { tri.iter().rev().copied().collect() };
        push_viewport(verts, &ccw, 0.048, 0.026, 1, |q, z| m.transform_point3(q.extend(z)));
    }

    // Forward EVA hatch with porch, handle and hinges
    let m = face(0.0).frame(0.0) * at(Vec3::new(0.0, -h * 0.135, 0.0));
    push_panel(
        verts,
        &rect(rb * 0.46, h * 0.235),
        &[
            (0.0, 0.05, -0.01, frame),
            (0.006, 0.045, 0.034, frame),
            (0.030, 0.035, 0.034, frame),
            (0.036, 0.030, 0.012, frame),
            (0.050, 0.030, 0.026, alu),
        ],
        1,
        1,
        |q, z| m.transform_point3(q.extend(z)),
    );
    push_handrail(verts, m * at(Vec3::Z * 0.024), Vec2::new(-0.07, 0.0), Vec2::new(0.07, 0.0), 0.042, steel);
    for sy in [-1.0_f32, 1.0] {
        push_block(verts, m * at(Vec3::new(rb * 0.205, sy * h * 0.06, 0.01)), Vec3::new(0.09, 0.034, 0.036), 0.008, steel);
    }

    // Bulged side propellant tanks under gold MLI, strapped to the cabin
    for sx in [-1.0_f32, 1.0] {
        let c = Vec3::new(sx * inr * 0.96, h * 0.02, 0.0);
        push_ellipsoid(verts, at(c), Vec3::new(rb * 0.17, h * 0.235, rb * 0.25), 12, 8, foil);
        let band = at(c) * Mat4::from_scale(Vec3::new(rb * 0.17, 1.0, rb * 0.25));
        let w = h * 0.012;
        Lathe::start(0.99, -w).to(1.05, -w, steel).to(1.05, w, steel).to(0.99, w, steel).turn(verts, band, 14);
    }

    // Corner RCS quads on stand-off pylons + corner longerons
    for k in 0..4 {
        let a = FRAC_PI_2 * (k as f32) + PI * 0.25;
        let s = Spot::cyl(a, hh * 0.36, inr + 0.065);
        push_rcs_quad(verts, s.frame(0.0), 0.95, mt(PAINT_WHITE, MAT_WHITE_PAINT));
        push_block(verts, Spot::cyl(a, hh * 0.36, inr * 0.97).frame(0.0), Vec3::new(0.11, 0.13, 0.065 + inr * 0.03), 0.01, steel);
    }
    for k in 0..8 {
        let a = FRAC_PI_2 + (k as f32 + 0.5) * PI / 4.0;
        let out = radial(a);
        let (p0, p1) = (out * lo * 0.975 + Vec3::Y * (-hh + h * 0.30), out * hi * 0.975 + Vec3::Y * (hh - h * 0.27));
        push_rib(verts, &[(p0, out, 0.024), (p1, out, 0.024)], 0.055, alu);
    }

    // Rendezvous radar dish on the roof edge & aft high-gain whip
    let mast = Vec3::new(rb * 0.46, hh - h * 0.10, rb * 0.42);
    push_strut(verts, mast, mast + Vec3::Y * 0.085, 0.016, steel);
    let dish = Mat4::from_rotation_translation(Quat::from_rotation_x(0.95), mast + Vec3::new(0.0, 0.10, 0.015));
    push_dish(verts, dish, 0.115, 16, mt(PAINT_WHITE, MAT_WHITE_PAINT));
    push_strut(verts, Vec3::new(-rb * 0.42, hh - h * 0.12, -rb * 0.42), Vec3::new(-rb * 0.52, hh + h * 0.10, -rb * 0.52), 0.009, steel);
}

/// Parabolic high-gain reflector opening along local +Y with feed horn on a tripod.
fn push_dish(verts: &mut Vec<MeshVertex>, xf: Mat4, r: f32, segs: usize, skin: [f32; 4]) {
    let depth = r * 0.36;
    let back = mt(ALU_DARK, MAT_ALUMINUM);
    let bowl = |k: f32| (r * k, depth * k * k);
    let mut l = Lathe::start(0.0, -r * 0.05);
    for k in [0.45_f32, 0.8, 1.0] {
        let (x, y) = bowl(k);
        l = l.to(x, y - r * 0.05 * (1.0 - k), back);
    }
    for k in [0.97_f32, 0.72, 0.40, 0.0] {
        let (x, y) = bowl(k);
        l = l.to(x, y + r * 0.012, skin);
    }
    l.turn(verts, xf, segs);
    let feed = xf.transform_point3(Vec3::Y * r * 0.78);
    for k in 0..3 {
        let rim = radial(TAU * k as f32 / 3.0) * r * 0.80 + Vec3::Y * depth * 0.66;
        push_tube(verts, &[(xf.transform_point3(rim), r * 0.020), (feed, r * 0.020)], 5, |_| back);
    }
    push_tube(
        verts,
        &[(xf.transform_point3(Vec3::Y * r * 0.62), r * 0.11), (xf.transform_point3(Vec3::Y * r * 0.86), r * 0.06)],
        8,
        |_| mt(STEEL, MAT_STAINLESS),
    );
}

fn build_avionics_probe(verts: &mut Vec<MeshVertex>, def: &PartDef, rt: f32, rb: f32, h: f32) {
    let hh = h * 0.5;
    let foil = mt(mix3(def.color_rgb, KAPTON, 0.5), MAT_GOLD_FOIL);
    let frame = mt(ALU_DARK, MAT_ALUMINUM);
    let alu = mt(ALU, MAT_ALUMINUM);
    let steel = mt(STEEL, MAT_STAINLESS);
    let oct = PI / 8.0;

    // Octagonal Kapton bus between machined end frames, with recessed top & bottom decks
    let (lo, hi) = (rb * 1.03, rt * 1.03);
    let bus = Lathe::start(0.0, -hh + h * 0.07)
        .to(lo * 0.82, -hh + h * 0.07, foil)
        .to(lo * 0.84, -hh, alu)
        .to(lo * 0.97, -hh, alu)
        .to(lo, -hh + h * 0.03, alu)
        .to(lo, -hh + h * 0.11, alu)
        .to(lo * 0.955, -hh + h * 0.14, frame)
        .to(hi * 0.955, hh - h * 0.14, foil)
        .to(hi, hh - h * 0.11, frame)
        .to(hi, hh - h * 0.03, alu)
        .to(hi * 0.97, hh, alu)
        .to(hi * 0.84, hh, alu)
        .to(hi * 0.82, hh - h * 0.07, alu)
        .to(0.0, hh - h * 0.07, foil);
    bus.turn_with(verts, Mat4::IDENTITY, 8, oct, 20.0, |s, _| bus.col[s]);

    let inr = rb * 1.03 * 0.955 * oct.cos();
    let face = |k: usize| Spot::cyl(FRAC_PI_2 + TAU * k as f32 / 8.0, 0.0, inr).frame(0.0);
    for k in 0..8 {
        let out = radial(FRAC_PI_2 + (k as f32 + 0.5) * PI / 4.0);
        let p = |y: f32| (out * lo * 0.945 + Vec3::Y * y, out, 0.026);
        push_rib(verts, &[p(-hh + h * 0.12), p(hh - h * 0.12)], 0.042, alu);
        for sy in [-1.0_f32, 1.0] {
            push_bolt(verts, face(k) * at(Vec3::new(0.0, sy * h * 0.43, inr * 0.030)), 0.011, steel);
        }
    }

    // Thermal louver radiators, avionics boxes and star tracker on alternating bays
    for k in [1_usize, 3, 5, 7] {
        push_block(verts, face(k), Vec3::new(rb * 0.50, h * 0.56, 0.012), 0.004, alu);
        for i in 0..5 {
            let y = h * (i as f32 - 2.0) * 0.095;
            let m = face(k) * at(Vec3::new(0.0, y, 0.010)) * Mat4::from_rotation_x(0.42);
            push_block(verts, m, Vec3::new(rb * 0.42, h * 0.066, 0.008), 0.002, steel);
        }
    }
    let front = face(0);
    push_block(verts, front, Vec3::new(rb * 0.48, h * 0.50, 0.040), 0.010, frame);
    for (x, rgb) in [(-0.07_f32, [0.04, 0.42, 0.10]), (0.0, [0.04, 0.16, 0.50]), (0.07, [0.48, 0.22, 0.02])] {
        push_block(verts, front * at(Vec3::new(x, h * 0.13, 0.039)), Vec3::new(0.020, 0.020, 0.008), 0.003, rgba_mat(rgb, MAT_EMISSIVE_LAMP, 0.35));
    }
    for x in [-0.055_f32, 0.055] {
        let base = front.transform_point3(Vec3::new(x, -h * 0.07, 0.038));
        push_tube(verts, &[(base, 0.030), (base + Vec3::Z * 0.030, 0.036)], 10, |_| frame);
        push_tube(verts, &[(base + Vec3::Z * 0.030, 0.027), (base + Vec3::Z * 0.0315, 0.026)], 10, |_| {
            rgba_mat(WINDOW_GLASS, MAT_SOLAR_GLASS, WINDOW_PANE_EM)
        });
    }
    push_block(verts, face(4), Vec3::new(rb * 0.44, h * 0.42, 0.055), 0.012, mt(PAINT_WHITE, MAT_THERMAL_BLANKET));

    // Gimballed high-gain dish (+X) and whip antenna (-X)
    let root = Vec3::new(inr, 0.0, 0.0);
    push_pipe(verts, &[root, root + Vec3::X * 0.09, root + Vec3::new(0.13, 0.05, 0.0)], 0.018, 0.04, 8, steel);
    let aim = Quat::from_rotation_arc(Vec3::Y, Vec3::new(0.86, 0.50, 0.10).normalize());
    push_dish(verts, Mat4::from_rotation_translation(aim, root + Vec3::new(0.145, 0.06, 0.0)), rb * 0.44, 20, mt(PAINT_WHITE, MAT_WHITE_PAINT));
    let whip = Vec3::new(-inr * 0.98, hh * 0.45, 0.0);
    push_tube(verts, &[(whip, 0.020), (whip + Vec3::new(-0.02, 0.06, 0.0), 0.014), (whip + Vec3::new(-0.16, h * 1.05, 0.0), 0.005)], 6, |_| steel);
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
    let is_monoprop_cluster = def.modules.iter().any(|m| {
        matches!(m, PartModule::Tank { capacities } if capacities.contains_key("monoprop") && !capacities.contains_key("lox"))
    });
    if is_monoprop_cluster {
        build_sphere_cluster_tank(verts, def, r, h);
        return;
    }

    // Warm STS cryo-foam look for large foam-insulated RP-1 cores while honoring the palette
    let hull_mat = resolve_body_material(def);
    let hull_rgb = if is_rp1 && hull_mat == MAT_SOFI_FOAM {
        mix3(def.color_rgb, [0.80, 0.40, 0.15], 0.72)
    } else {
        def.color_rgb
    };
    let hull = mt(hull_rgb, hull_mat);
    let accent = mt(def.accent_rgb, MAT_WHITE_PAINT);
    let white = mt(PAINT_WHITE, MAT_WHITE_PAINT);
    let black = mt(PAINT_BLACK, MAT_WHITE_PAINT);
    let ring = mt(ALU, MAT_ALUMINUM);
    let dark = mt(ALU_DARK, MAT_ALUMINUM);
    let steel = mt(STEEL, MAT_STAINLESS);
    let segs = lathe_segs(r);
    let rad = |y: f32| lerp(rb, rt, ((y + hh) / h).clamp(0.0, 1.0));

    // --- Axial stations: aft flange | orthogrid skirt | weld | roll pattern | barrel | intertank | barrel | forward flange
    let fl = (r * 0.060).clamp(0.034, 0.095).min(h * 0.10);
    let lip = (r * 0.030).clamp(0.015, 0.045);
    let weld = fl * 0.55;
    let skirt_h = (h * 0.135).clamp(0.10, (r * 0.62).min(0.95));
    let depth = (r * 0.040).clamp(0.020, 0.055);
    let y_skirt0 = -hh + fl;
    let y_skirt1 = y_skirt0 + skirt_h;
    let y_barrel = y_skirt1 + weld;
    let y_top = hh - fl;
    let barrel = y_top - y_barrel;
    let check = (r * 0.17).clamp(0.06, 0.30).min(barrel * 0.16);
    let stripe = check * 0.72;

    let mut l = Lathe::start(rb * 0.86, -hh)
        .to(rb + lip - fl * 0.2, -hh, ring)
        .to(rb + lip, -hh + fl * 0.22, ring)
        .to(rb + lip, y_skirt0 - fl * 0.22, ring)
        .to(rad(y_skirt0) - depth, y_skirt0, dark)
        .to(rad(y_skirt1) - depth, y_skirt1, mt(mix3(ALU, ALU_DARK, 0.45), MAT_ALUMINUM))
        .to(rad(y_skirt1) + lip * 0.45, y_skirt1 + weld * 0.3, dark)
        .to(rad(y_barrel), y_barrel, ring);
    let check_row = l.col.len() + 1;
    for (i, c) in [(0.45_f32, hull), (1.45, white), (2.45, black)] {
        let y = y_barrel + check * i;
        l = l.to(rad(y), y, c);
    }
    if h >= 3.0 && barrel > check * 8.0 {
        // Intertank: exposed machined isogrid belt between friction-stir weld beads
        let (cells, row) = isogrid_cells(r, (r * 0.30).clamp(0.17, 0.36));
        let rows = if h >= 5.0 { 4.0 } else { 3.0 };
        let y0 = ((y_barrel + barrel * 0.50) / row).floor() * row;
        let y1 = y0 + row * rows;
        l = l.to(rad(y0 - weld), y0 - weld, hull).bead(r + lip * 0.62, y0, steel);
        l = l.to(rad(y1), y1, mt_cells(ALU, MAT_ALUMINUM, cells)).bead(r + lip * 0.62, y1 + weld, steel);
    }
    let y_s = y_top - stripe * 1.9;
    l = l
        .to(rad(y_s), y_s, hull)
        .to(rad(y_s + stripe), y_s + stripe, accent)
        .to(rad(y_s + stripe * 1.25), y_s + stripe * 1.25, hull)
        .to(rad(y_s + stripe * 1.42), y_s + stripe * 1.42, accent)
        .to(rad(y_top), y_top, hull)
        .to(rt + lip, y_top + fl * 0.22, ring)
        .to(rt + lip, hh - fl * 0.22, ring)
        .to(rt + lip - fl * 0.2, hh, ring)
        .to(rt * 0.86, hh, ring);
    // Saturn / Falcon roll-pattern: two counter-phased checker rows painted straight onto the skin
    let block = segs / 8;
    l.turn_with(verts, Mat4::IDENTITY, segs, 0.0, 34.0, |s, i| {
        if s == check_row || s == check_row + 1 {
            [if (i / block + s - check_row).is_multiple_of(2) { black } else { white }; 2]
        } else {
            l.col[s]
        }
    });

    // --- Recessed interstage orthogrid: vertical stringers + zig-zag diagonal ribs around the skirt
    let bays = segs / 2;
    let rib_w = (r * 0.034).clamp(0.016, 0.055);
    let rib = mt(ALU, MAT_ALUMINUM);
    let on_skirt = |a: f32, y: f32| (radial(a) * (rad(y) - depth - 0.002) + Vec3::Y * y, radial(a), depth + 0.001);
    for k in 0..bays {
        let a0 = TAU * k as f32 / bays as f32;
        let da = TAU / bays as f32;
        push_rib(verts, &[on_skirt(a0, y_skirt0), on_skirt(a0, y_skirt1)], rib_w, rib);
        let (y0, y1) = if k % 2 == 0 { (y_skirt0, y_skirt1) } else { (y_skirt1, y_skirt0) };
        push_rib(
            verts,
            &[on_skirt(a0, y0), on_skirt(a0 + da * 0.5, (y0 + y1) * 0.5), on_skirt(a0 + da, y1)],
            rib_w * 0.8,
            rib,
        );
    }

    // --- Sunk domed bulkheads inside both skirts with gold-foil COPV helium bottles on the aft dome
    let rec = (skirt_h * 0.9).min(h * 0.16);
    let dome = mt(shade(ALU, 0.92), MAT_ALUMINUM);
    Lathe::start(0.0, -hh + rec * 0.45)
        .to(rb * 0.50, -hh + rec * 0.60, dome)
        .to(rb * 0.80, -hh + rec * 0.86, dome)
        .to(rb * 0.895, -hh + rec, dark)
        .to(rb * 0.895, -hh + 0.004, dark)
        .turn(verts, Mat4::IDENTITY, 20);
    let rec_t = (fl * 1.5).min(h * 0.08);
    Lathe::start(rt * 0.895, hh - 0.004)
        .to(rt * 0.895, hh - rec_t, dark)
        .to(rt * 0.55, hh - rec_t * 0.45, dome)
        .to(0.0, hh - rec_t * 0.12, dome)
        .turn(verts, Mat4::IDENTITY, 20);
    let copv_r = (rec * 0.36).min(r * 0.20);
    for k in 0..3 {
        let a = TAU * k as f32 / 3.0 + 0.5;
        push_copv(verts, radial(a) * rb * 0.58 + Vec3::Y * (-hh + copv_r * 1.08), copv_r, 8);
    }

    // --- External LOX downcomer (+X): swept elbows through the skin, bolted stand-off clamps
    let pr = (r * 0.075).clamp(0.030, 0.115);
    let rp = r + lip + pr * 1.15;
    let y_hi = y_s - stripe * 0.6 - pr;
    let y_lo = y_skirt0 + skirt_h * 0.5;
    push_pipe(
        verts,
        &[
            Vec3::new(r - 0.03, y_hi, 0.0),
            Vec3::new(rp, y_hi, 0.0),
            Vec3::new(rp, y_lo, 0.0),
            Vec3::new(r - depth - 0.03, y_lo, 0.0),
        ],
        pr,
        pr * 2.1,
        9,
        steel,
    );
    for y in [y_hi, y_lo] {
        // Bellows flange where the elbow enters the tank wall
        let xf = at(Vec3::new(if y == y_hi { r } else { r - depth }, y, 0.0)) * Mat4::from_rotation_z(-FRAC_PI_2);
        Lathe::start(pr * 1.55, -0.004).to(pr * 1.55, pr * 0.22, ring).to(pr * 0.98, pr * 0.42, ring).turn(verts, xf, 10);
    }
    let run = (y_hi - y_lo - pr * 5.0).max(0.0);
    let clamps = ((run / 1.15).ceil() as usize).clamp(1, 3);
    for c in 0..clamps {
        let y = y_lo + pr * 2.5 + run * (c as f32 + 0.5) / clamps as f32;
        let s = Spot::cyl(0.0, y, rad(y));
        push_block(verts, s.frame(-0.004), Vec3::new(pr * 3.5, pr * 1.0, pr * 0.42), pr * 0.12, dark);
        push_block(verts, s.frame(0.0), Vec3::new(pr * 1.5, pr * 0.7, rp - r), pr * 0.1, ring);
        let b = pr * 0.36;
        Lathe::start(pr * 0.98, -b).to(pr * 1.22, -b, ring).to(pr * 1.22, b, ring).to(pr * 0.98, b, ring).turn(
            verts,
            at(Vec3::new(rp, y, 0.0)),
            9,
        );
        for sx in [-1.0_f32, 1.0] {
            push_bolt(verts, s.frame(pr * 0.40) * at(Vec3::X * sx * pr * 1.35), pr * 0.17, steel);
        }
    }

    // --- Helium pressurization line beside the downcomer & avionics raceway on the far side (-X)
    let a_he = -(pr * 3.6) / r;
    let on = |lift: f32, y: f32| radial(a_he) * (rad(y) + lift) + Vec3::Y * y;
    push_pipe(
        verts,
        &[on(-0.02, y_hi + pr), on(lip + pr * 0.3, y_hi + pr), on(lip + pr * 0.3, y_lo + pr * 2.0), on(-depth - 0.02, y_lo + pr * 2.0)],
        pr * 0.26,
        pr * 0.9,
        5,
        steel,
    );
    let race_len = y_s - stripe * 0.5 - y_barrel;
    let race = Spot::cyl(PI, y_barrel + race_len * 0.5, r);
    push_block(verts, race.frame(-0.012), Vec3::new(pr * 2.3, race_len, pr * 0.95 + 0.012), pr * 0.3, mt(mix3(hull_rgb, PAINT_WHITE, 0.35), MAT_WHITE_PAINT));
    let straps = ((race_len / 0.9).round() as usize).clamp(2, 4);
    for c in 0..straps {
        let y = race_len * ((c as f32 + 0.5) / straps as f32 - 0.5);
        push_block(verts, race.frame(-0.010) * at(Vec3::Y * y), Vec3::new(pr * 3.3, pr * 0.6, pr * 1.10 + 0.010), pr * 0.28, ring);
    }

    // --- Ground umbilical / fill-and-drain service panel
    let s = Spot::cyl(2.18, y_barrel + check * 2.75 + (barrel * 0.10).min(0.55), r);
    let pw = (r * 0.36).clamp(0.16, 0.52);
    push_panel(
        verts,
        &rect(pw, pw * 0.72),
        &[
            (0.0, pw * 0.12, -0.006, ring),
            (pw * 0.02, pw * 0.10, pw * 0.066, ring),
            (pw * 0.09, pw * 0.07, pw * 0.066, ring),
            (pw * 0.10, pw * 0.06, pw * 0.022, dark),
        ],
        2,
        1,
        |q, z| s.map(q, z),
    );
    for sx in [-1.0_f32, 1.0] {
        let f = s.frame(pw * 0.02);
        let p = |z: f32| f.transform_point3(Vec3::new(sx * pw * 0.19, 0.0, z));
        push_tube(verts, &[(p(0.0), pw * 0.13), (p(pw * 0.10), pw * 0.095)], 8, |_| steel);
    }
}

/// Deep-space hydrazine / xenon stage: pressure spheres caged between machined isogrid decks.
fn build_sphere_cluster_tank(verts: &mut Vec<MeshVertex>, def: &PartDef, r: f32, h: f32) {
    let hh = h * 0.5;
    let body = mt(def.color_rgb, resolve_body_material(def));
    let dark = mt(ALU_DARK, MAT_ALUMINUM);
    let steel = mt(STEEL, MAT_STAINLESS);
    let deck = h * 0.12;
    let lip = r * 1.015;
    for s in [-1.0_f32, 1.0] {
        let (a, b) = if s < 0.0 { (-hh, -hh + deck) } else { (hh - deck, hh) };
        Lathe::start(0.0, a)
            .to(lip - deck * 0.2, a, dark)
            .to(lip, a + deck * 0.2, body)
            .to(lip, b - deck * 0.2, body)
            .to(lip - deck * 0.2, b, body)
            .to(0.0, b, dark)
            .turn(verts, Mat4::IDENTITY, 32);
    }
    // Central load tube + foil-wrapped core
    Lathe::start(r * 0.30, -hh + deck).to(r * 0.30, hh - deck, mt(KAPTON, MAT_GOLD_FOIL)).turn(verts, Mat4::IDENTITY, 14);

    let rs = ((h - deck * 2.0) * 0.46).min(r * 0.315);
    let accent = mt(def.accent_rgb, MAT_WHITE_PAINT);
    for k in 0..6 {
        let a = TAU * k as f32 / 6.0;
        let c = radial(a) * (r - rs * 1.04);
        push_sphere(verts, c, rs, 14, 8, if k % 2 == 0 { mt(KAPTON, MAT_GOLD_FOIL) } else { mt(STEEL, MAT_STAINLESS) });
        let w = rs * 0.075;
        Lathe::start(rs * 0.99, -w).to(rs * 1.035, 0.0, accent).to(rs * 0.99, w, accent).turn(verts, at(c), 14);
        for sy in [-1.0_f32, 1.0] {
            push_strut(verts, c + Vec3::Y * sy * rs * 0.95, c + Vec3::Y * sy * (hh - deck * 0.9), rs * 0.16, steel);
        }
        // Outer V-struts tying the decks together between bottles
        let m = a + TAU / 12.0;
        for da in [-0.16_f32, 0.16] {
            push_strut(verts, radial(m) * r * 0.955 + Vec3::Y * (-hh + deck * 0.8), radial(m + da) * r * 0.955 + Vec3::Y * (hh - deck * 0.8), r * 0.022, steel);
        }
        push_block(verts, Spot::cyl(m, hh - deck * 0.5, lip).frame(-0.004), Vec3::new(0.085, deck * 0.62, 0.020), 0.006, dark);
    }
    // Manifold ring feeding every bottle
    let path: Vec<(Vec3, f32)> = (0..=18).map(|i| (radial(TAU * i as f32 / 18.0) * r * 0.40 + Vec3::Y * (-hh + deck * 1.5), r * 0.022)).collect();
    push_tube(verts, &path, 6, |_| steel);
}

// ============================================================================
// 3. Engines (Regenerative Rao Bells, Multi-Bell Heavy Clusters, SRB, Hall Ion)
// ============================================================================

#[derive(Clone, Copy)]
pub(super) enum EngineLayout {
    Solid,
    Ion,
    Single { vacuum: bool },
    Cluster { vacuum: bool, large: bool },
}

impl EngineLayout {
    pub(super) fn for_part(def: &PartDef) -> Self {
        let mut vacuum = false;
        let mut ion = false;
        for module in &def.modules {
            match module {
                PartModule::Tank { .. } => return Self::Solid,
                PartModule::Engine { isp_vac_s, thrust_vac_n, thrust_sl_n, .. } => {
                    ion = *isp_vac_s > 1200.;
                    vacuum = thrust_sl_n / thrust_vac_n.max(1.) < 0.65;
                }
                _ => {}
            }
        }
        let rt = def.dimensions.radius_top;
        if ion { Self::Ion }
        else if rt >= 1.05 { Self::Cluster { vacuum, large: rt >= 1.5 } }
        else { Self::Single { vacuum } }
    }

    // One source of truth for both the lathed bells and their moving exhaust.
    pub(super) fn outlets(self, rb: f32) -> (f32, impl ExactSizeIterator<Item = (f32, f32)>) {
        let (outer, centre, exit, ring) = match self {
            Self::Cluster { vacuum: true, .. } => (3, false, 0.455, 0.535),
            Self::Cluster { large: true, .. } => (6, true, 0.32, 0.668),
            Self::Cluster { .. } => (4, false, 0.402, 0.585),
            Self::Solid => (0, true, 0.86, 0.),
            Self::Single { .. } => (0, true, 0.965, 0.),
            Self::Ion => (0, true, 0.72, 0.),
        };
        (rb * exit, (0..outer + usize::from(centre)).map(move |k| {
            if k == outer { (0., 0.) }
            else { ((TAU * k as f32 + PI) / outer as f32, rb * ring) }
        }))
    }
}

fn build_engine(verts: &mut Vec<MeshVertex>, def: &PartDef) {
    let rt = def.dimensions.radius_top as f32;
    let rb = def.dimensions.radius_bottom as f32;
    let h = def.dimensions.height as f32;
    match EngineLayout::for_part(def) {
        EngineLayout::Solid => build_srb_engine(verts, def, rt, rb, h),
        EngineLayout::Ion => build_ion_engine(verts, def, rt, rb, h),
        EngineLayout::Cluster { vacuum, .. } => build_cluster_engine(verts, def, rt, rb, h, vacuum),
        EngineLayout::Single { vacuum } => build_liquid_bell_engine(verts, def, rt, rb, h, vacuum),
    }
}

/// Thrust-optimised parabolic (Rao) nozzle contour: quadratic Bezier between throat arc and exit lip.
#[derive(Clone, Copy)]
struct RaoBell {
    y_throat: f32,
    y_exit: f32,
    r_throat: f32,
    r_exit: f32,
}

impl RaoBell {
    /// `(radius, y)` at `t = 0` (throat) .. `t = 1` (exit plane).
    fn at(&self, t: f32) -> Vec2 {
        const TAN_INITIAL: f32 = 0.726; // 36 deg initial expansion
        const TAN_EXIT: f32 = 0.158; // 9 deg exit lip
        let len = (self.y_throat - self.y_exit).max(1e-3);
        let knee = ((self.r_exit - self.r_throat - TAN_EXIT * len) / (TAN_INITIAL - TAN_EXIT)).clamp(len * 0.12, len * 0.80);
        let r_knee = self.r_exit - TAN_EXIT * (len - knee);
        let (a, b, c) = ((1.0 - t) * (1.0 - t), 2.0 * t * (1.0 - t), t * t);
        Vec2::new(a * self.r_throat + b * r_knee + c * self.r_exit, self.y_throat - b * knee - c * len)
    }

    fn spot(&self, az: f32, t: f32) -> Spot {
        let (p, q) = (self.at((t - 0.02).max(0.0)), self.at((t + 0.02).min(1.0)));
        let c = self.at(t);
        Spot { az, y: c.y, r: c.x, slope: (q.x - p.x) / (q.y - p.y).min(-1e-4) }
    }
}

/// Thick-walled bell: incandescent concave bore (`MAT_NOZZLE_INNER`, emissive = throat depth), rolled
/// exit manifold lip and heat-tinted outer skin with `rings` contour stations.
fn push_rao_bell(
    verts: &mut Vec<MeshVertex>,
    off: Vec3,
    bell: &RaoBell,
    segs: usize,
    (rings, bore): (usize, usize),
    metal: [f32; 3],
) {
    let tubes = (segs * 3).clamp(60, 108); // brazed cooling tubes resolved by the nozzle shader
    let wall = bell.r_exit * 0.028;
    let inner = |k: f32| rgba_mat(mix3([0.05, 0.05, 0.06], [0.17, 0.15, 0.15], k), MAT_NOZZLE_INNER, lerp(0.96, 0.28, k));
    let blue = mix3(metal, [0.22, 0.25, 0.42], 0.62);
    let straw = mix3(metal, [0.52, 0.38, 0.24], 0.50);
    let soot = mix3(metal, [0.17, 0.155, 0.15], 0.55);
    // Regenerative-cooling heat tint: steel-blue throat -> straw -> bare metal -> sooted exit lip
    let skin = |t: f32| {
        let c = if t < 0.18 {
            mix3(blue, straw, t / 0.18)
        } else if t < 0.42 {
            mix3(straw, metal, (t - 0.18) / 0.24)
        } else {
            mix3(metal, soot, ((t - 0.42) / 0.58).powi(2))
        };
        mt_cells(c, MAT_NOZZLE_METAL, tubes)
    };
    let lip = mt(mix3(metal, STEEL, 0.55), MAT_NOZZLE_METAL);

    let mut l = Lathe::start(0.0, bell.y_throat + bell.r_throat * 0.35);
    let depth = |i: usize| (i as f32 / bore as f32).powf(1.25);
    for i in 0..=bore {
        let p = bell.at(depth(i));
        l = l.grad(p.x - wall, p.y, inner(depth(i.saturating_sub(1))), inner(depth(i)));
    }
    let e = bell.at(1.0);
    l = l.to(e.x + wall * 1.3, e.y + wall * 0.5, lip);
    let station = |i: usize| i as f32 / (rings - 1) as f32 * 0.965;
    for i in (0..rings).rev() {
        let p = bell.at(station(i));
        l = if i == rings - 1 { l.to(p.x, p.y, lip) } else { l.grad(p.x, p.y, skin(station(i + 1)), skin(station(i))) };
    }
    l.turn(verts, at(off), segs);
}

/// Hat-section stiffener / coolant manifold ring hugging the bell contour at `t`.
#[allow(clippy::too_many_arguments)]
fn push_bell_ring(verts: &mut Vec<MeshVertex>, off: Vec3, bell: &RaoBell, t: f32, w: f32, lift: f32, segs: usize, col: [f32; 4]) {
    let s = bell.spot(0.0, t);
    let p = |y: f32, z: f32| {
        let q = s.map(Vec2::new(0.0, y), z);
        Vec2::new(q.x, q.y)
    };
    let (a, b, c, d) = (p(-w * 0.5, -0.004), p(-w * 0.30, lift), p(w * 0.30, lift), p(w * 0.5, -0.004));
    Lathe::start(a.x, a.y).to(b.x, b.y, col).to(c.x, c.y, col).to(d.x, d.y, col).turn(verts, at(off), segs);
}

/// Turbopump stack along +Y: turbine, volute scroll, pump body and inlet inducer.
fn push_turbopump(verts: &mut Vec<MeshVertex>, base: Vec3, r: f32, len: f32, segs: usize, body: [f32; 4]) {
    let steel = mt(STEEL, MAT_STAINLESS);
    Lathe::start(r * 0.62, 0.0)
        .to(r * 0.80, len * 0.10, mt(ALU_DARK, MAT_ALUMINUM))
        .to(r * 1.16, len * 0.15, steel)
        .to(r * 1.16, len * 0.21, steel)
        .to(r * 0.90, len * 0.27, steel)
        .to(r * 0.94, len * 0.66, body)
        .bead(r * 1.12, len * 0.76, steel)
        .to(r * 0.46, len * 0.90, steel)
        .to(r * 0.46, len, steel)
        .turn(verts, at(base), segs);
}

/// Forged thrust plate whose foil-blanketed underside carries gussets and COPV bottles.
fn push_thrust_plate(verts: &mut Vec<MeshVertex>, r: f32, y_top: f32, thick: f32, cone: f32, segs: usize, rim: [f32; 4]) {
    let foil = mt(KAPTON, MAT_GOLD_FOIL);
    let y = y_top - thick;
    Lathe::start(r * 0.25, y - cone)
        .to(r * 0.91, y, foil)
        .to(r * 0.975, y, rim)
        .to(r, y + thick * 0.2, rim)
        .to(r, y_top - thick * 0.2, rim)
        .to(r * 0.975, y_top, rim)
        .to(0.0, y_top, mt(ALU_DARK, MAT_ALUMINUM))
        .turn(verts, Mat4::IDENTITY, segs);
}

fn build_liquid_bell_engine(verts: &mut Vec<MeshVertex>, def: &PartDef, rt: f32, rb: f32, h: f32, is_vacuum: bool) {
    let hh = h * 0.5;
    let steel = mt(STEEL, MAT_STAINLESS);
    let alu = mt(ALU, MAT_ALUMINUM);
    let dark = mt(ALU_DARK, MAT_ALUMINUM);
    let foil = mt(KAPTON, MAT_GOLD_FOIL);
    let metal = mix3(def.color_rgb, [0.50, 0.50, 0.52], 0.58);

    let plate = (h * 0.070).clamp(0.045, 0.14);
    let cone = rt * 0.10;
    push_thrust_plate(verts, rt, hh, plate, cone, 28, alu);

    // 36-segment x 12-ring regenerative Rao bell with exit manifold, hat-bands & vertical stiffeners
    let bell = RaoBell {
        y_throat: hh - h * 0.395,
        y_exit: -hh,
        r_throat: rb * if is_vacuum { 0.17 } else { 0.25 },
        r_exit: rb * 0.965,
    };
    push_rao_bell(verts, Vec3::ZERO, &bell, 36, (12, 4), metal);
    let band = mt(mix3(metal, STEEL, 0.5), MAT_NOZZLE_METAL);
    push_bell_ring(verts, Vec3::ZERO, &bell, 0.30, rb * 0.085, rb * 0.042, 22, mt(def.accent_rgb, MAT_ALUMINUM));
    push_bell_ring(verts, Vec3::ZERO, &bell, 0.66, rb * 0.070, rb * 0.036, 24, band);
    for k in 0..7 {
        let az = TAU * (k as f32 + 0.5) / 7.0;
        let path: Vec<(Vec3, Vec3, f32)> = [(0.32_f32, 0.6_f32), (0.43, 1.0), (0.54, 1.0), (0.645, 0.6)]
            .iter()
            .map(|&(t, k)| {
                let s = bell.spot(az, t);
                let b = s.map(Vec2::ZERO, -0.003);
                (b, (s.map(Vec2::ZERO, 1.0) - s.map(Vec2::ZERO, 0.0)).normalize_or(Vec3::Y), rb * 0.026 * k)
            })
            .collect();
        push_rib(verts, &path, rb * 0.030, band);
    }

    // Combustion chamber, injector dome & gimbal bearing
    let rth = bell.r_throat;
    let rc = (rth * 1.65).min(rt * 0.36);
    let y_inj = hh - plate - cone;
    let yt = bell.y_throat;
    let span = y_inj - yt;
    Lathe::start(rth * 1.02, yt - h * 0.004)
        .bead(rth * 1.45, yt + span * 0.12, steel)
        .to(rc, yt + span * 0.36, mt(mix3(metal, [0.24, 0.26, 0.42], 0.4), MAT_NOZZLE_METAL))
        .to(rc, yt + span * 0.62, mt(metal, MAT_NOZZLE_METAL))
        .flange(rc * 1.34, yt + span * 0.74, rc * 1.02, steel)
        .to(rc * 0.62, yt + span * 0.92, dark)
        .to(rc * 0.50, y_inj + 0.004, dark)
        .turn(verts, Mat4::IDENTITY, 12);

    // Thrust-frame struts from the plate rim into the injector flange
    for k in 0..4 {
        let a = FRAC_PI_2 * (k as f32) + PI * 0.25;
        for da in [-0.22_f32, 0.22] {
            let (top, foot) = (radial(a + da) * rt * 0.80 + Vec3::Y * (hh - plate), radial(a) * rc * 1.22 + Vec3::Y * (yt + span * 0.68));
            sweep(verts, &[(top, rt * 0.026), (foot, rt * 0.022)], 5, false, |_| steel);
        }
    }

    // Twin turbopumps: foil-wrapped fuel pump (+X) and bare oxidizer pump (-X)
    let pr = (rt * 0.165).clamp(0.045, 0.16);
    let px = rc * 1.34 + pr * 1.25;
    let plen = h * 0.30;
    let py = hh - plate - cone * 0.5 - plen;
    push_turbopump(verts, Vec3::new(px, py, 0.0), pr, plen, 10, foil);
    push_turbopump(verts, Vec3::new(-px, py + plen * 0.14, 0.0), pr * 0.88, plen * 0.82, 8, steel);
    for s in [-1.0_f32, 1.0] {
        // High-pressure discharge duct coiling around the chamber into the injector manifold
        let path: [(Vec3, f32); 7] = std::array::from_fn(|i| {
            let t = i as f32 / 6.0;
            let dir = radial(lerp(0.10, 1.35, t)) * Vec3::new(s, 1.0, 1.0);
            let y = lerp(py + plen * 0.50, yt + span * 0.52, t * t * (3.0 - 2.0 * t));
            (dir * lerp(px + pr * 0.9, rc * 0.98, t * t) + Vec3::Y * y, pr * 0.28)
        });
        sweep(verts, &path, 6, false, |_| steel);
    }

    // Curved gas-generator exhaust duct sweeping onto the bell contour with a flared open outlet
    let duct = pr * 0.46;
    let mut path = vec![(Vec3::new(px, py + plen * 0.08, 0.0), duct * 0.9), (Vec3::new(px, py - duct * 0.8, 0.0), duct)];
    for (t, flare) in [(0.42_f32, 1.0_f32), (0.54, 1.0), (0.66, 1.12), (0.76, 1.35), (0.83, 1.65)] {
        let p = bell.spot(0.0, t).map(Vec2::ZERO, duct * flare * 1.05 + rb * 0.036);
        if p.y < py - duct * 2.2 {
            path.push((Vec3::new(p.x.max(px * 0.9), p.y, 0.0), duct * flare));
        }
    }
    let outlet = path.len() - 1;
    push_tube(verts, &path, 7, |s| if s == outlet { mt([0.02, 0.02, 0.022], MAT_HEATSHIELD) } else { mt(mix3(STEEL, [0.52, 0.42, 0.32], 0.4), MAT_STAINLESS) });

    // Orthogonal gimbal actuators reacting between thrust plate and upper hat-band
    for a in [FRAC_PI_2, -FRAC_PI_2 + 0.35] {
        let foot = bell.spot(a, 0.30).map(Vec2::ZERO, rb * 0.03);
        push_actuator(verts, radial(a) * rt * 0.72 + Vec3::Y * (hh - plate), foot, rt * 0.042, dark);
    }

    // COPV helium spin-start bottles slung under the thrust plate
    let cr = (rt * 0.135).clamp(0.045, 0.16);
    for a in [PI * 0.28, -PI * 0.70] {
        push_copv(verts, radial(a) * rt * 0.66 + Vec3::Y * (hh - plate - cr * 1.05), cr, 10);
    }
}

/// Multi-bell heavy engine: orthogrid thrust structure with individually plumbed regenerative bells.
fn build_cluster_engine(verts: &mut Vec<MeshVertex>, def: &PartDef, rt: f32, rb: f32, h: f32, is_vacuum: bool) {
    let hh = h * 0.5;
    let steel = mt(STEEL, MAT_STAINLESS);
    let alu = mt(ALU, MAT_ALUMINUM);
    let dark = mt(ALU_DARK, MAT_ALUMINUM);
    let metal = mix3(def.color_rgb, [0.50, 0.50, 0.52], 0.58);

    let (exit, hubs) = EngineLayout::for_part(def).outlets(rb);
    let centre = hubs.len() == 7;
    let (segs, rings, bore) = if is_vacuum { (21, 7, 2) }
        else if centre { (16, 5, 2) } else { (18, 5, 2) };

    // Octaweb-style thrust structure: accent-painted skirt with isogrid belt under a forged flange
    let fl = h * 0.055;
    let skirt = h * 0.20;
    let y1 = hh - fl;
    let y0 = y1 - skirt;
    let rs = rt * 0.965;
    let (cells, row) = isogrid_cells(rs, (rt * 0.20).clamp(0.18, 0.34));
    let g1 = (y1 / row).floor() * row;
    let g0 = g1 - row * ((g1 - y0 - fl * 0.5) / row).floor().max(1.0);
    Lathe::start(0.0, y0 + skirt * 0.55)
        .to(rs * 0.94, y0 + skirt * 0.40, mt(KAPTON, MAT_GOLD_FOIL))
        .to(rs * 0.955, y0, dark)
        .to(rs, y0, alu)
        .to(rs, g0, mt(def.accent_rgb, MAT_WHITE_PAINT))
        .to(rs, g1, mt_cells(ALU, MAT_ALUMINUM, cells))
        .to(rs, y1, alu)
        .to(rt, y1 + fl * 0.2, alu)
        .to(rt, hh - fl * 0.2, alu)
        .to(rt * 0.975, hh, alu)
        .to(0.0, hh, dark)
        .turn(verts, Mat4::IDENTITY, 28);

    let y_deck = y0 + skirt * 0.46;
    let bell = RaoBell {
        y_throat: hh - h * if is_vacuum { 0.40 } else { 0.43 },
        y_exit: -hh,
        r_throat: exit * if is_vacuum { 0.18 } else { 0.27 },
        r_exit: exit,
    };
    let rc = bell.r_throat * 1.7;
    for (az, ring) in hubs {
        let off = radial(az) * ring;
        push_rao_bell(verts, off, &bell, segs, (rings, bore), metal);
        let band = bell.spot(0.0, 0.42);
        let w = bell.r_exit * 0.09;
        Lathe::start(bell.at(0.42 + 0.06).x, band.y - w).to(band.r + w * 0.55, band.y, steel).to(bell.at(0.42 - 0.06).x, band.y + w, steel).turn(verts, at(off), segs);

        // Chamber + injector rising into the thrust deck
        let yt = bell.y_throat;
        let span = y_deck - yt;
        Lathe::start(bell.r_throat, yt - 0.004)
            .to(rc, yt + span * 0.34, mt(metal, MAT_NOZZLE_METAL))
            .to(rc * 1.30, yt + span * 0.45, steel)
            .to(rc * 0.8, y_deck, dark)
            .turn(verts, at(off), 8);

        if !centre {
            // Foil-wrapped turbopump, curved exhaust duct & gimbal actuator per engine
            let out = radial(az);
            let tang = Vec3::Y.cross(out);
            let pr = bell.r_exit * 0.21;
            let pump = off + tang * (rc * 1.3 + pr * 1.15);
            push_turbopump(verts, Vec3::new(pump.x, yt + span * 0.06, pump.z), pr, span * 0.95, if is_vacuum { 8 } else { 6 }, mt(KAPTON, MAT_GOLD_FOIL));
            let s = |t: f32, z: f32| {
                let p = bell.at(t);
                off + tang * (p.x + z) + Vec3::Y * p.y
            };
            push_tube(
                verts,
                &[(Vec3::new(pump.x, yt + span * 0.1, pump.z), pr * 0.42), (s(0.34, pr * 0.95), pr * 0.42), (s(0.64, pr * 0.8), pr * 0.62)],
                6,
                |i| if i == 2 { mt([0.02, 0.02, 0.022], MAT_HEATSHIELD) } else { steel },
            );
            push_actuator(verts, off + (out * 0.95 - tang * 0.25) * rc * 1.9 + Vec3::Y * y_deck, off + (out * 0.8 - tang * 0.6) * bell.at(0.40).x + Vec3::Y * bell.at(0.40).y, pr * 0.30, dark);
        }
    }
    // Shared COPV bottles nested between the chambers
    for k in 0..if centre { 0 } else { 2 } {
        let cr = rb * 0.105;
        push_copv(verts, radial(PI * k as f32) * rb * 0.16 + Vec3::Y * (y_deck - cr), cr, 8);
    }
}

fn build_srb_engine(verts: &mut Vec<MeshVertex>, def: &PartDef, rt: f32, rb: f32, h: f32) {
    let hh = h * 0.5;
    let case = mt(def.color_rgb, resolve_body_material(def));
    let accent = mt(def.accent_rgb, MAT_WHITE_PAINT);
    let black = mt(PAINT_BLACK, MAT_WHITE_PAINT);
    let alu = mt(ALU, MAT_ALUMINUM);
    let dark = mt(ALU_DARK, MAT_ALUMINUM);
    let steel = mt(STEEL, MAT_STAINLESS);
    let segs = 32;

    let nozzle_h = (h * 0.125).clamp(0.34, 0.72);
    let nose_h = (h * 0.15).clamp(0.34, 0.80);
    let y0 = -hh + nozzle_h;
    let y1 = hh - nose_h;
    let barrel = y1 - y0;
    let rad = |y: f32| lerp(rb, rt, ((y - y0) / barrel).clamp(0.0, 1.0));

    // Flared aft skirt, three field joints with tang-and-clevis rings, painted ogive nose
    let skirt = barrel * 0.085;
    let joint = (barrel * 0.026).clamp(0.05, 0.12);
    let mut l = Lathe::start(0.0, y0 - skirt * 0.2)
        .to(rb * 0.98, y0 - skirt * 0.6, dark)
        .to(rb * 1.12, y0 - skirt * 0.8, alu)
        .to(rb * 1.12, y0 - skirt * 0.5, alu)
        .to(rad(y0 + skirt), y0 + skirt, case);
    for k in 1..=3 {
        let y = y0 + barrel * k as f32 / 4.0;
        l = l.to(rad(y), y - joint * 0.5, case);
        if k == 3 {
            l = l.to(rad(y), y + joint * 1.4, accent);
        } else {
            l = l.flange(rad(y) * 1.032, y + joint * 0.5, rad(y), steel);
        }
    }
    let check = l.col.len() + 1;
    l = l.to(rad(y1), y1 - joint * 3.2, case).to(rt, y1 - joint * 1.6, black).to(rt, y1 - joint * 0.4, case).flange(rt * 1.035, y1 + joint * 0.4, rt * 0.995, alu);
    for (t, c) in [(0.28_f32, case), (0.54, case), (0.76, accent), (0.92, accent)] {
        l = l.to(rt * (1.0 - t.powf(1.9)).max(0.0).sqrt().max(0.1), y1 + nose_h * t, c);
    }
    l = l.to(0.0, hh, steel);
    l.turn_with(verts, Mat4::IDENTITY, segs, 0.0, 34.0, |s, i| if s == check && (i / 4) % 2 == 0 { [case; 2] } else { l.col[s] });

    // Igniter / flight-termination raceway with straps
    let race = Spot::cyl(FRAC_PI_2, (y0 + y1) * 0.5, rb);
    push_block(verts, race.frame(-0.012), Vec3::new(0.085, barrel * 0.86, 0.055), 0.014, alu);
    for k in 0..5 {
        push_block(verts, race.frame(-0.010) * at(Vec3::Y * barrel * (k as f32 - 2.0) * 0.18), Vec3::new(0.13, 0.034, 0.062), 0.014, dark);
    }
    // Forward & aft separation motors (4 canted nozzles each in streamlined pods)
    for y in [y1 + nose_h * 0.10, y0 + skirt * 1.9] {
        for sx in [-1.0_f32, 1.0] {
            let m = Spot::cyl(PI + sx * 0.42, y, rad(y) * 0.99).frame(-0.004);
            push_block(verts, m, Vec3::new(0.11, 0.17, 0.045), 0.018, case);
            for dx in [-0.026_f32, 0.026] {
                push_thruster(verts, m.transform_point3(Vec3::new(dx, 0.045, 0.030)), Mat3::from_mat4(m) * Vec3::new(0.0, 0.55, 0.85), 0.050, 0.021);
            }
        }
    }
    // Core attach struts' clevis fittings on the inboard (-X) side
    for y in [y0 + barrel * 0.10, y1 - joint * 2.4] {
        push_block(verts, Spot::cyl(PI, y, rad(y)).frame(-0.004), Vec3::new(0.16, 0.10, 0.045), 0.012, dark);
    }

    // Submerged flex-bearing nozzle with TVC actuators
    let bell = RaoBell { y_throat: y0 + 0.02, y_exit: -hh, r_throat: rb * 0.32, r_exit: rb * 0.86 };
    push_rao_bell(verts, Vec3::ZERO, &bell, 28, (8, 4), [0.36, 0.34, 0.34]);
    push_bell_ring(verts, Vec3::ZERO, &bell, 0.42, 0.055, 0.026, 24, steel);
    for a in [0.6_f32, 0.6 + FRAC_PI_2] {
        push_actuator(verts, radial(a) * rb * 0.94 + Vec3::Y * (y0 - skirt * 0.4), bell.spot(a, 0.42).map(Vec2::ZERO, 0.02), 0.030, dark);
    }
}

fn build_ion_engine(verts: &mut Vec<MeshVertex>, def: &PartDef, rt: f32, rb: f32, h: f32) {
    let hh = h * 0.5;
    let body = mt(mix3(def.color_rgb, ALU, 0.35), MAT_ALUMINUM);
    let dark = mt(ALU_DARK, MAT_ALUMINUM);
    let steel = mt(STEEL, MAT_STAINLESS);
    let ceramic = mt([0.80, 0.78, 0.72], MAT_WHITE_PAINT);
    let glow = |k: f32| rgba_mat(shade(def.accent_rgb, k), MAT_EMISSIVE_LAMP, 0.55);

    // Hall-effect thruster head: recessed annular discharge channel between ceramic walls
    let y_h = -hh + h * 0.36;
    Lathe::start(0.0, -hh + h * 0.05)
        .to(rb * 0.14, -hh + h * 0.05, steel)
        .to(rb * 0.18, -hh + h * 0.02, dark)
        .to(rb * 0.40, -hh + h * 0.02, dark)
        .to(rb * 0.44, -hh, ceramic)
        .to(rb * 0.50, -hh, ceramic)
        .to(rb * 0.51, -hh + h * 0.14, glow(0.18))
        .to(rb * 0.71, -hh + h * 0.14, glow(0.34))
        .to(rb * 0.72, -hh, glow(0.18))
        .to(rb * 0.78, -hh, ceramic)
        .to(rb * 0.82, -hh + h * 0.02, dark)
        .to(rb * 0.97, -hh + h * 0.02, dark)
        .to(rb, -hh + h * 0.06, body)
        .to(rb, y_h, body)
        .to(rb * 0.80, y_h + h * 0.04, dark)
        .to(rb * 0.62, y_h + h * 0.04, dark)
        .turn(verts, Mat4::IDENTITY, 28);
    // Outer electromagnet coil bobbins & radiator fins
    for k in 0..8 {
        let a = TAU * k as f32 / 8.0;
        let m = Spot::cyl(a, (-hh + y_h) * 0.5, rb).frame(-0.004);
        push_block(verts, m, Vec3::new(rb * 0.30, h * 0.25, rb * 0.10), 0.008, mt([0.60, 0.33, 0.18], MAT_STAINLESS));
        for sy in [-1.0_f32, 1.0] {
            push_block(verts, m * at(Vec3::Y * sy * h * 0.125), Vec3::new(rb * 0.36, h * 0.030, rb * 0.13), 0.004, steel);
        }
    }
    // Hollow cathode neutralizer on its bracket
    let c = Vec3::new(0.0, 0.0, rb * 1.12);
    push_tube(verts, &[(c + Vec3::Y * (y_h + h * 0.02), 0.026), (c + Vec3::Y * (-hh + h * 0.10), 0.026), (c + Vec3::new(0.0, -hh + h * 0.02, -0.015), 0.014)], 8, |_| ceramic);

    // Truss up to the payload ring, central foil xenon bottle & power processor boxes
    let y_r = hh - h * 0.14;
    Lathe::start(rt * 0.80, y_r)
        .to(rt * 0.98, y_r, dark)
        .to(rt, y_r + h * 0.03, body)
        .to(rt, hh - h * 0.03, body)
        .to(rt * 0.98, hh, body)
        .to(0.0, hh, dark)
        .turn(verts, Mat4::IDENTITY, 28);
    Lathe::start(rt * 0.80, hh - h * 0.06).to(rt * 0.80, y_r, dark).turn(verts, Mat4::IDENTITY, 20);
    for k in 0..6 {
        let a = TAU * k as f32 / 6.0;
        for da in [-0.36_f32, 0.36] {
            push_tube(verts, &[(radial(a) * rb * 0.84 + Vec3::Y * y_h, rb * 0.030), (radial(a + da) * rt * 0.90 + Vec3::Y * (y_r + 0.004), rb * 0.030)], 6, |_| steel);
        }
    }
    let gap = y_r - y_h;
    push_ellipsoid(verts, at(Vec3::Y * (y_h + gap * 0.56)), Vec3::new(rb * 0.56, gap * 0.52, rb * 0.56), 16, 8, mt(KAPTON, MAT_GOLD_FOIL));
    for a in [0.0_f32, PI] {
        push_block(verts, Spot::cyl(a, y_h + gap * 0.5, rb * 0.50).frame(0.0), Vec3::new(rb * 0.40, gap * 0.62, rb * 0.22), 0.010, mt(PAINT_WHITE, MAT_WHITE_PAINT));
    }
}

// ============================================================================
// 4. Decouplers (Hazard-Striped Separation Rings & Hydraulic Radial Brackets)
// ============================================================================

fn build_decoupler(verts: &mut Vec<MeshVertex>, def: &PartDef) {
    let rt = def.dimensions.radius_top as f32;
    let rb = def.dimensions.radius_bottom as f32;
    let h = def.dimensions.height as f32;
    let hh = h * 0.5;

    let body = mt(mix3(def.color_rgb, ALU_DARK, 0.35), MAT_ALUMINUM);
    let yellow = mt(def.accent_rgb, MAT_WHITE_PAINT);
    let black = mt(PAINT_BLACK, MAT_WHITE_PAINT);
    let pyro = mt([0.74, 0.12, 0.08], MAT_WHITE_PAINT);
    let alu = mt(ALU, MAT_ALUMINUM);
    let dark = mt(ALU_DARK, MAT_ALUMINUM);
    let steel = mt(STEEL, MAT_STAINLESS);

    let is_radial = def.attach_nodes.iter().all(|n| n.kind == sim_data::AttachNodeKind::Radial);
    if is_radial {
        // TT-70 style hydraulic stand-off: twin rails, hazard-painted saddle, pusher pistons
        push_beveled_box(verts, Mat4::IDENTITY, Vec3::new(rt * 1.5, h * 0.86, rt * 1.1), 0.016, body);
        for sx in [-1.0_f32, 1.0] {
            let m = Mat4::from_rotation_y(sx * FRAC_PI_2) * at(Vec3::Z * rt * 0.74);
            push_block(verts, m, Vec3::new(rt * 1.65, h, rt * 0.26), 0.012, alu);
            for (x, y) in [(-1.0_f32, -1.0_f32), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)] {
                push_bolt(verts, m * at(Vec3::new(x * rt * 0.64, y * h * 0.44, rt * 0.255)), rt * 0.085, steel);
            }
        }
        for sz in [-1.0_f32, 1.0] {
            let face = if sz > 0.0 { Mat4::IDENTITY } else { Mat4::from_rotation_y(PI) } * at(Vec3::Z * rt * 0.55);
            for i in 0..6 {
                let y = h * (i as f32 - 2.5) * 0.085;
                push_block(verts, face * at(Vec3::Y * y), Vec3::new(rt * 1.2, h * 0.078, rt * 0.05), 0.004, if i % 2 == 0 { yellow } else { black });
            }
            for sy in [-1.0_f32, 1.0] {
                let y = sy * h * 0.335;
                push_actuator(verts, Vec3::new(-rt * 0.72, y, sz * rt * 0.60), Vec3::new(rt * 0.95, y, sz * rt * 0.60), rt * 0.17, dark);
                push_block(verts, face * at(Vec3::Y * sy * h * 0.40), Vec3::new(rt * 0.34, h * 0.05, rt * 0.16), 0.006, pyro);
            }
        }
        return;
    }

    // Stack separation ring: flanges, isogrid wall (cylindrical) and recessed pyrotechnic channel
    let segs = 36;
    let r_mid = (rt + rb) * 0.5;
    let rad = |y: f32| lerp(rb, rt, ((y + hh) / h).clamp(0.0, 1.0));
    let lip = (r_mid * 0.022).clamp(0.010, 0.034);
    let y = |t: f32| -hh + h * t;
    let is_cyl = (rt - rb).abs() < 1e-3;
    let (cells, row) = isogrid_cells(r_mid, (h * 0.36).clamp(0.10, 0.24));
    let grid = if is_cyl { mt_cells(ALU, MAT_ALUMINUM, cells) } else { body };
    let g0 = y(0.15);
    let g1 = if is_cyl { (g0 / row).ceil() * row + row } else { y(0.34) };
    let g0 = if is_cyl { g1 - row } else { g0 };
    let sink = lip * 1.1;
    Lathe::start(rb * 0.84, y(0.0))
        .to(rb + lip * 0.7, y(0.0), alu)
        .to(rb + lip, y(0.03), alu)
        .to(rb + lip, y(0.09), alu)
        .to(rad(y(0.12)), y(0.12), dark)
        .to(rad(g0), g0, body)
        .to(rad(g1), g1, grid)
        .to(rad(y(0.40)), y(0.40), body)
        .turn(verts, Mat4::IDENTITY, segs);
    Lathe::start(rad(y(0.70)), y(0.70))
        .to(rad(y(0.72)) - sink, y(0.72), dark)
        .to(rad(y(0.80)) - sink, y(0.80), pyro)
        .to(rad(y(0.82)), y(0.82), dark)
        .to(rt + lip, y(0.87), steel)
        .to(rt + lip, y(0.97), steel)
        .to(rt + lip * 0.7, y(1.0), steel)
        .to(rt * 0.84, y(1.0), steel)
        .turn(verts, Mat4::IDENTITY, segs);
    // Iconic diagonal hazard band woven flush into the skin (shares ring vertices with both halves)
    let (h0, h1) = (y(0.40), y(0.70));
    let mut p = Patch::default();
    for (r, yy, skew) in [(rad(h0), h0, 0), (rad(h1), h1, 1)] {
        p.pos.extend((0..segs).map(|i| radial(-TAU * (i + skew) as f32 / segs as f32) * r + Vec3::Y * yy));
    }
    p.stitch(0, segs as u32, 2, true, |_, i| if (i / 2) % 2 == 0 { yellow } else { black });
    p.emit(verts, Mat4::IDENTITY, 34.0);

    // Inner load cone with separation springs, visible once the stages part
    for (s, r) in [(-1.0_f32, rb), (1.0, rt)] {
        let l = if s < 0.0 {
            Lathe::start(0.0, y(0.40)).to(r * 0.60, y(0.36), dark).to(r * 0.87, y(0.22), body).to(r * 0.87, y(0.004), dark)
        } else {
            Lathe::start(r * 0.87, y(0.996)).to(r * 0.87, y(0.78), dark).to(r * 0.60, y(0.64), body).to(0.0, y(0.60), dark)
        };
        l.turn(verts, Mat4::IDENTITY, 20);
    }
    for k in 0..6 {
        let a = TAU * k as f32 / 6.0;
        let c = radial(a) * rt * 0.70;
        push_tube(verts, &[(c + Vec3::Y * y(0.68), rt * 0.045), (c + Vec3::Y * y(0.96), rt * 0.045)], 8, |_| steel);
    }

    // Clamp-band latches bridging the separation plane, each with explosive bolt & umbilical plates
    let w = (r_mid * 0.11).clamp(0.06, 0.18);
    for k in 0..8 {
        let a = TAU * (k as f32 + 0.5) / 8.0;
        let s = Spot { az: a, y: y(0.76), r: rad(y(0.76)), slope: (rt - rb) / h };
        push_block(verts, s.frame(-sink), Vec3::new(w, h * 0.30, sink + lip * 1.9), 0.008, alu);
        push_block(verts, s.frame(lip * 1.8), Vec3::new(w * 0.42, h * 0.17, lip * 1.1), 0.006, pyro);
        for sx in [-1.0_f32, 1.0] {
            push_bolt(verts, s.frame(lip * 1.85) * at(Vec3::new(sx * w * 0.34, 0.0, 0.0)), w * 0.075, steel);
        }
    }
    for a in [0.0_f32, PI] {
        let s = Spot { az: a, y: y(0.30), r: rad(y(0.30)), slope: (rt - rb) / h };
        push_block(verts, s.frame(-0.004), Vec3::new(w * 1.5, h * 0.26, lip * 2.2), 0.010, dark);
    }
}

// ============================================================================
// 5. Aero Parts (Airfoil Fins, Titanium Grid Fins, Ogive Nosecones, Fairing Adapters)
// ============================================================================

fn build_aero_part(verts: &mut Vec<MeshVertex>, def: &PartDef) {
    let rt = def.dimensions.radius_top as f32;
    let rb = def.dimensions.radius_bottom as f32;
    let h = def.dimensions.height as f32;

    match def.dimensions.kind {
        ShapeKind::Fin if def.id.contains("grid") => build_grid_fin(verts, def, rt, rb, h),
        ShapeKind::Fin => build_airfoil_fin(verts, def, rt, rb, h),
        ShapeKind::Cylinder => build_fairing_adapter(verts, def, rt, h),
        ShapeKind::Cone | ShapeKind::Frustum => build_ogive_nosecone(verts, def, rt, rb, h),
    }
}

fn build_airfoil_fin(verts: &mut Vec<MeshVertex>, def: &PartDef, rt: f32, rb: f32, h: f32) {
    let hh = h * 0.5;
    let tip_x = rb.max(0.32);
    let le_x = rt.max(0.10);
    let thick = (h * 0.046).clamp(0.034, 0.095);
    let skin = mt(def.color_rgb, resolve_body_material(def));
    let edge = mt(def.accent_rgb, MAT_ALUMINUM);
    let tile = mt(TPS_BLACK, MAT_HEATSHIELD);
    let alu = mt(ALU, MAT_ALUMINUM);
    let dark = mt(ALU_DARK, MAT_ALUMINUM);

    // Planform: swept leading edge from (0, hh) through the tip chord down to the trailing edge
    let lead = |x: f32| if x < le_x { lerp(hh, hh * 0.34, x / le_x) } else { lerp(hh * 0.34, -hh * 0.34, (x - le_x) / (tip_x - le_x).max(1e-3)) };
    let hinge = -hh * 0.60;
    let half = |x: f32| lerp(thick, thick * 0.34, x / tip_x);

    // One closed airfoil section per span station: chord fractions with normalized half-thickness
    let wing = |verts: &mut Vec<MeshVertex>, xs: &[f32], y_hi: &dyn Fn(f32) -> f32, y_lo: &dyn Fn(f32) -> f32, shape: &[(f32, f32)], col: &dyn Fn(usize) -> [f32; 4]| {
        let m = shape.len();
        let n = (m - 1) * 2;
        let mut p = Patch::default();
        for &x in xs {
            let (top, bot, t) = (y_hi(x), y_lo(x), half(x));
            p.pos.extend(shape.iter().map(|&(c, k)| Vec3::new(x, lerp(top, bot, c), t * k)));
            p.pos.extend(shape[1..m - 1].iter().rev().map(|&(c, k)| Vec3::new(x, lerp(top, bot, c), -t * k)));
        }
        let chord = |i: usize| if i < m - 1 { i } else { n - 1 - i };
        p.stitch(0, n as u32, xs.len() as u32, true, |_, i| col(chord(i)));
        let last = (xs.len() - 1) as u32 * n as u32;
        let hub = |x: f32| Vec3::new(x, (y_hi(x) + y_lo(x)) * 0.5, 0.0);
        p.fan(last, n as u32, hub(xs[xs.len() - 1]), false, edge);
        p.fan(0, n as u32, hub(xs[0]), true, dark);
        p.emit(verts, Mat4::IDENTITY, 24.0);
    };
    let main_xs = [0.0, le_x * 0.5, le_x, lerp(le_x, tip_x, 0.35), lerp(le_x, tip_x, 0.68), tip_x * 0.985];
    wing(
        verts,
        &main_xs,
        &lead,
        &|_| hinge,
        &[(0.0, 0.0), (0.05, 0.40), (0.14, 0.72), (0.32, 0.96), (0.55, 1.0), (0.80, 0.84), (1.0, 0.62), (1.0, 0.0)],
        &|c| if c < 2 { edge } else { skin },
    );
    // Separate elevon with a real hinge gap, split spanwise
    let gap = h * 0.012;
    for (x0, x1) in [(tip_x * 0.04, tip_x * 0.485), (tip_x * 0.515, tip_x * 0.965)] {
        wing(
            verts,
            &[x0, (x0 + x1) * 0.5, x1],
            &|_| hinge - gap,
            &|_| -hh,
            &[(0.0, 0.0), (0.04, 0.34), (0.12, 0.60), (0.55, 0.36), (1.0, 0.0)],
            &|_| tile,
        );
    }

    // Exposed spar ribs, hinge fairings and actuator bulges on both faces
    for sz in [-1.0_f32, 1.0] {
        let out = Vec3::Z * sz;
        for f in [0.30_f32, 0.62, 0.90] {
            let x = tip_x * f;
            push_rib(
                verts,
                &[(Vec3::new(x, hinge + h * 0.11, half(x) * 0.70 * sz), out, 0.004), (Vec3::new(x, hinge, half(x) * 0.60 * sz), out, thick * 0.55), (Vec3::new(x, hinge - h * 0.10, half(x) * 0.42 * sz), out, 0.004)],
                thick * 0.70,
                alu,
            );
        }
        let root = |y: f32, k: f32| (Vec3::new(thick * 0.30, y, thick * 0.55 * sz), out, thick * k);
        push_rib(verts, &[root(hh * 0.90, -0.35), root(hh * 0.58, 0.55), root(hh * 0.10, 0.85), root(hinge, 0.80), root(-hh * 0.97, 0.1)], thick * 1.5, dark);
        for i in 0..6 {
            let y = lerp(hh * 0.10, hinge, i as f32 / 5.0);
            push_bolt(verts, at(Vec3::new(thick * 0.30, y, thick * lerp(1.395, 1.345, i as f32 / 5.0) * sz)) * if sz > 0.0 { Mat4::IDENTITY } else { Mat4::from_rotation_y(PI) }, thick * 0.17, mt(STEEL, MAT_STAINLESS));
        }
    }
}

fn build_grid_fin(verts: &mut Vec<MeshVertex>, def: &PartDef, rt: f32, rb: f32, h: f32) {
    let span = rb.max(0.8);
    let width = (rt * 1.35).clamp(0.45, 1.20);
    let depth = (h * 0.13).clamp(0.12, 0.26);
    let ti = mt(mix3(def.color_rgb, [0.50, 0.47, 0.44], 0.45), MAT_NOZZLE_METAL);
    let rim = mt(mix3(def.accent_rgb, [0.60, 0.56, 0.52], 0.4), MAT_NOZZLE_METAL);
    let dark = mt(ALU_DARK, MAT_ALUMINUM);
    let steel = mt(STEEL, MAT_STAINLESS);

    // Cast titanium perimeter with clipped outboard corners
    let (x0, x1) = (span * 0.20, span);
    let w = width * 0.5;
    let t = 0.034;
    let outline = [
        Vec2::new(x0, -w * 0.62),
        Vec2::new(x0 + span * 0.14, -w),
        Vec2::new(x1 - span * 0.10, -w),
        Vec2::new(x1, -w * 0.72),
        Vec2::new(x1, w * 0.72),
        Vec2::new(x1 - span * 0.10, w),
        Vec2::new(x0 + span * 0.14, w),
        Vec2::new(x0, w * 0.62),
    ];
    let wall = |verts: &mut Vec<MeshVertex>, a: Vec2, b: Vec2, thick: f32, d: f32, col: [f32; 4]| {
        let dir = (b - a).normalize_or(Vec2::X);
        let m = Mat4::from_translation(Vec3::new((a.x + b.x) * 0.5, 0.0, (a.y + b.y) * 0.5)) * Mat4::from_rotation_y(-dir.y.atan2(dir.x));
        push_beveled_box(verts, m, Vec3::new((b - a).length() + thick * 0.5, d, thick), thick * 0.28, col);
    };
    for i in 0..8 {
        wall(verts, outline[i], outline[(i + 1) % 8], t, depth, rim);
    }
    // 45-degree lattice clipped against the perimeter
    let pitch = width * 0.215;
    for fam in [Vec2::new(1.0, 1.0).normalize(), Vec2::new(1.0, -1.0).normalize()] {
        let nrm = fam.perp();
        let mid = Vec2::new((x0 + x1) * 0.5, 0.0);
        for k in -8_i32..=8 {
            let p = mid + nrm * (k as f32 * pitch);
            let (mut lo, mut hi) = (-9.0_f32, 9.0_f32);
            for i in 0..8 {
                let (a, b) = (outline[i], outline[(i + 1) % 8]);
                let n_in = (b - a).perp();
                let (num, den) = ((a - p).dot(n_in), fam.dot(n_in));
                if den.abs() < 1e-6 {
                    if num > 0.0 {
                        hi = lo;
                    }
                } else if den > 0.0 {
                    lo = lo.max(num / den);
                } else {
                    hi = hi.min(num / den);
                }
            }
            if hi - lo > pitch * 0.4 {
                wall(verts, p + fam * lo, p + fam * hi, t * 0.42, depth * 0.84, ti);
            }
        }
    }

    // Root yoke, hydraulic rotary actuator & hull shoe
    push_tube(verts, &[(Vec3::ZERO, depth * 0.60), (Vec3::X * span * 0.07, depth * 0.60), (Vec3::X * span * 0.08, depth * 0.42), (Vec3::X * span * 0.215, depth * 0.36)], 14, |s| if s == 0 { dark } else { steel });
    for s in [-1.0_f32, 1.0] {
        push_strut(verts, Vec3::new(span * 0.06, 0.0, s * depth * 0.3), Vec3::new(x0 + span * 0.02, 0.0, s * w * 0.60), depth * 0.15, steel);
    }
    let shoe = Mat4::from_rotation_y(FRAC_PI_2);
    push_block(verts, shoe * at(Vec3::Z * -0.01), Vec3::new(depth * 2.1, depth * 2.6, span * 0.045 + 0.01), 0.014, dark);
    for (x, y) in [(-1.0_f32, -1.0_f32), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)] {
        push_bolt(verts, shoe * at(Vec3::new(x * depth * 0.85, y * depth * 1.08, span * 0.045)), depth * 0.10, steel);
    }
}

fn build_ogive_nosecone(verts: &mut Vec<MeshVertex>, def: &PartDef, rt: f32, rb: f32, h: f32) {
    let hh = h * 0.5;
    let hull = mt(def.color_rgb, resolve_body_material(def));
    let accent = mt(def.accent_rgb, MAT_WHITE_PAINT);
    let alu = mt(ALU, MAT_ALUMINUM);
    let dark = mt(ALU_DARK, MAT_ALUMINUM);
    let steel = mt(STEEL, MAT_STAINLESS);
    let segs = lathe_segs(rb);
    let r_at = |t: f32| rt + (rb - rt) * (1.0 - t.clamp(0.0, 1.0).powf(1.72));
    let spot = |az: f32, t: f32| Spot { az, y: -hh + h * t, r: r_at(t), slope: (r_at(t + 0.02) - r_at(t - 0.02)) / (h * 0.04) };

    let mut l = Lathe::start(rb * 0.80, -hh)
        .to(rb * 1.01, -hh, alu)
        .to(rb * 1.02, -hh + h * 0.012, alu)
        .to(rb * 1.02, -hh + h * 0.035, alu)
        .to(r_at(0.05), -hh + h * 0.05, dark);
    for (t, c) in [(0.12_f32, hull), (0.15, accent), (0.26, hull), (0.38, hull), (0.50, hull), (0.62, hull), (0.73, hull), (0.82, accent), (0.90, accent), (0.955, steel)] {
        l = l.to(r_at(t), -hh + h * t, c);
    }
    l = l.to(rt.max(rb * 0.05) * 0.7, hh - h * 0.004, steel).to(0.0, hh + h * 0.004, steel);
    l.turn(verts, Mat4::IDENTITY, segs);
    Lathe::start(0.0, -hh + h * 0.10).to(rb * 0.82, -hh + h * 0.04, dark).to(rb * 0.82, -hh + 0.003, dark).turn(verts, Mat4::IDENTITY, 20);

    // Pitot / static probe
    let tip = hh + (h * 0.075).clamp(0.05, 0.16);
    push_tube(verts, &[(Vec3::Y * (hh - h * 0.01), rb * 0.030), (Vec3::Y * lerp(hh, tip, 0.4), rb * 0.020), (Vec3::Y * tip, rb * 0.006)], 8, |_| steel);

    if rb >= 0.7 {
        // Clamshell separation rails with hinge-line latches, acoustic vents and access doors
        for az in [0.0_f32, PI] {
            let path: Vec<(Vec3, Vec3, f32)> = [0.05_f32, 0.2, 0.35, 0.5, 0.65, 0.8, 0.93]
                .iter()
                .map(|&t| {
                    let s = spot(az, t);
                    let b = s.map(Vec2::ZERO, -0.003);
                    (b, s.map(Vec2::ZERO, 0.997) - b, rb * 0.018)
                })
                .collect();
            push_rib(verts, &path, rb * 0.055, alu);
            for t in [0.10_f32, 0.24, 0.38, 0.52, 0.66] {
                push_block(verts, spot(az, t).frame(-0.002), Vec3::new(rb * 0.13, h * 0.030, rb * 0.036), 0.008, dark);
            }
        }
        for k in 0..6 {
            let s = spot(FRAC_PI_2 + (k as f32 - 2.5) * 0.30 + if k > 2 { PI } else { 0.0 }, 0.205);
            push_block(verts, s.frame(-0.003), Vec3::new(rb * 0.12, rb * 0.12, 0.016), 0.005, dark);
        }
        for az in [FRAC_PI_2, -FRAC_PI_2] {
            let s = spot(az, 0.34);
            let w = rb * 0.36;
            push_panel(
                verts,
                &rect(w, w * 1.2),
                &[(0.0, w * 0.16, -0.004, dark), (0.0, w * 0.16, 0.012, dark), (w * 0.03, w * 0.14, 0.012, dark), (w * 0.04, w * 0.14, 0.020, hull)],
                2,
                2,
                |q, z| s.map(q, z),
            );
        }
    } else {
        for k in 0..4 {
            push_block(verts, spot(TAU * (k as f32 + 0.5) / 4.0, 0.085).frame(-0.003), Vec3::new(0.055, 0.032, 0.014), 0.004, dark);
        }
    }
}

/// Payload-fairing base: machined adapter ring, clamshell hinge rail and tapered payload attach cone.
fn build_fairing_adapter(verts: &mut Vec<MeshVertex>, def: &PartDef, r: f32, h: f32) {
    let hh = h * 0.5;
    let hull = mt(def.color_rgb, resolve_body_material(def));
    let accent = mt(def.accent_rgb, MAT_WHITE_PAINT);
    let alu = mt(ALU, MAT_ALUMINUM);
    let dark = mt(ALU_DARK, MAT_ALUMINUM);
    let steel = mt(STEEL, MAT_STAINLESS);
    let segs = lathe_segs(r);
    let lip = (r * 0.030).clamp(0.014, 0.040);
    let y = |t: f32| -hh + h * t;
    let (cells, row) = isogrid_cells(r, (h * 0.46).clamp(0.16, 0.30));
    let g1 = (y(0.70) / row).floor() * row;
    let g0 = g1 - row;
    Lathe::start(r * 0.84, y(0.0))
        .to(r + lip * 0.7, y(0.0), alu)
        .to(r + lip, y(0.03), alu)
        .to(r + lip, y(0.10), alu)
        .to(r, y(0.13), dark)
        .to(r, g0.max(y(0.16)), hull)
        .to(r, g1, mt_cells(ALU, MAT_ALUMINUM, cells))
        .to(r, y(0.74), hull)
        .to(r, y(0.82), accent)
        .to(r + lip, y(0.86), steel)
        .to(r + lip, y(0.97), steel)
        .to(r + lip * 0.7, y(1.0), steel)
        .to(r * 0.90, y(1.0), steel)
        .to(r * 0.89, y(0.62), dark)
        .to(r * 0.62, y(0.62), mt(KAPTON, MAT_GOLD_FOIL))
        .to(r * 0.46, y(0.94), alu)
        .flange(r * 0.49, y(1.0), r * 0.44, steel)
        .to(r * 0.42, y(0.70), dark)
        .to(0.0, y(0.70), dark)
        .turn(verts, Mat4::IDENTITY, segs);
    Lathe::start(0.0, y(0.34)).to(r * 0.87, y(0.18), dark).to(r * 0.87, y(0.004), dark).turn(verts, Mat4::IDENTITY, 20);
    // Payload cone gussets + clamshell hinges & pneumatic pushers around the rim
    for k in 0..12 {
        let a = TAU * k as f32 / 12.0;
        let out = (radial(a) * 0.9 + Vec3::Y * 0.45).normalize();
        push_rib(verts, &[(radial(a) * r * 0.62 + Vec3::Y * y(0.62), out, r * 0.06), (radial(a) * r * 0.46 + Vec3::Y * y(0.93), out, r * 0.015)], r * 0.030, alu);
        push_block(verts, Spot::cyl(a, y(0.915), r + lip).frame(-0.003), Vec3::new(r * 0.12, h * 0.13, lip * 0.8 + 0.003), 0.006, if k % 6 == 0 { accent } else { dark });
    }
}

// ============================================================================
// 6. Utility Parts (Heat Shield, Parachute, Landing Leg, Reaction Wheel, Science)
// ============================================================================

/// Expedition hardware shares mounting dimensions with the part catalog. Separate
/// assemblies keep capture faces, battery cells and thermal fins readable at VAB zoom.
fn build_service_hardware(verts: &mut Vec<MeshVertex>, def: &PartDef) -> bool {
    let r = def.dimensions.max_radius() as f32;
    let h = def.dimensions.height as f32;
    let hh = h * 0.5;
    let shell = mt(def.color_rgb, resolve_body_material(def));
    let alu = mt(ALU, MAT_ALUMINUM);
    let dark = mt(FRAME_BLACK, MAT_ALUMINUM);
    let steel = mt(STEEL, MAT_STAINLESS);
    let accent = mt(def.accent_rgb, MAT_WHITE_PAINT);
    let foil = mt(KAPTON, MAT_GOLD_FOIL);
    let cell = rgba_mat([0.06, 0.12, 0.33], MAT_SOLAR_GLASS, SOLAR_CELL_EM);
    let led = rgba_mat([0.23, 0.86, 0.73], MAT_EMISSIVE_LAMP, 0.35);
    let id = def.id.as_str();

    if id.starts_with("dock_") {
        // A pressure tunnel, its ring of latches and a roll registration mark.
        Lathe::start(0.0, -hh)
            .to(r * 0.86, -hh, dark)
            .flange(r, -h * 0.26, r * 0.86, steel)
            .to(r * 0.86, -h * 0.10, foil)
            .to(r * 0.93, -h * 0.08, alu)
            .turn(verts, Mat4::IDENTITY, 28);
        push_docking_port(verts, r, hh, h * 0.62, 32);
        for k in 0..8 {
            let collar = Spot::cyl(TAU * k as f32 / 8.0, -h * 0.36, 0.98 * r).frame(0.0);
            let mark = if k == 0 { led } else { accent };
            push_block(
                verts,
                collar,
                Vec3::new(r * 0.17, h * 0.10, r * 0.025),
                0.003,
                mark,
            );
        }
    } else if id.starts_with("wheel_") {
        // Local +X is radial outward. A hub on the inner face connects to the hull.
        let axle = Mat4::from_rotation_z(-FRAC_PI_2);
        let rubber = mt([0.11, 0.115, 0.13], MAT_THERMAL_BLANKET);
        Lathe::start(0.0, -r)
            .to(0.26 * r, -r, steel)
            .to(0.22 * r, -0.51 * r, dark)
            .to(0.48 * r, -0.32 * r, alu)
            .to(0.68 * r, -0.32 * r, steel)
            .to(0.84 * r, -0.28 * r, rubber)
            .to(0.95 * r, -0.22 * r, rubber)
            .to(0.95 * r, 0.22 * r, rubber)
            .to(0.84 * r, 0.28 * r, rubber)
            .to(0.66 * r, 0.32 * r, rubber)
            .to(0.59 * r, 0.32 * r, steel)
            .to(0.53 * r, 0.19 * r, accent)
            .to(0.34 * r, 0.16 * r, dark)
            .to(0.29 * r, 0.33 * r, steel)
            .to(0.0, 0.33 * r, alu)
            .turn(verts, axle, 32);
        for k in 0..24 {
            let rim = axle * Spot::cyl(TAU * k as f32 / 24.0, 0.0, 0.935 * r).frame(0.0);
            let twist = if k % 2 == 0 { 0.22 } else { -0.22 };
            push_block(
                verts,
                rim * Mat4::from_rotation_z(twist),
                Vec3::new(0.13 * r, 0.40 * r, 0.055 * r),
                0.008,
                dark,
            );
            if k % 3 == 0 {
                let p = axle.transform_point3(radial(TAU * k as f32 / 24.0) * (r * 0.43));
                let x = at(p + Vec3::X * (r * 0.17)) * Mat4::from_rotation_y(FRAC_PI_2);
                push_bolt(verts, x, r * 0.058, steel);
            }
        }
    } else if id == "antenna_whip" || id == "antenna_dish" {
        // Gold instrument bus with an optical status strip and two antenna profiles.
        let dish = id == "antenna_dish";
        let a = if dish { r * 0.44 } else { r };
        let y = if dish { -0.18 * h } else { -0.20 * h };
        Lathe::start(0.0, -hh)
            .to(a * 0.92, -hh, dark)
            .flange(a, -0.41 * h, a * 0.88, alu)
            .to(a * 0.88, y - 0.05 * h, foil)
            .to(a, y - 0.04 * h, dark)
            .to(a, y, alu)
            .to(0.0, y, alu)
            .turn(verts, Mat4::IDENTITY, 20);
        for k in 0..3 {
            let xf = Spot::cyl(k as f32 * TAU / 3.0, -h * 0.31, a * 0.87).frame(0.0);
            push_block(
                verts,
                xf,
                Vec3::new(0.69 * a, h * 0.08, a * 0.05),
                0.002,
                cell,
            );
        }
        if dish {
            push_dish(verts, at(Vec3::Y * (y + 0.07 * r)), r, 32, shell);
        } else {
            push_tube(
                verts,
                &[
                    (Vec3::Y * y, r * 0.4),
                    (Vec3::Y * (-0.13 * h), r * 0.34),
                    (Vec3::Y * 0.01, r * 0.13),
                    (Vec3::Y * hh, r * 0.052),
                ],
                12,
                |k| if k == 1 { dark } else { steel },
            );
            push_sphere(verts, Vec3::Y * (hh - r * 0.09), r * 0.09, 8, 4, led);
        }
    } else if id == "rcs_block" {
        let outward = Mat4::from_rotation_y(FRAC_PI_2);
        push_beveled_box(
            verts,
            at(Vec3::X * (-r * 0.6)) * outward,
            Vec3::new(r * 1.35, h * 0.72, r * 0.80),
            0.015,
            foil,
        );
        push_rcs_quad(verts, at(Vec3::X * (-r * 0.20)) * outward, h * 3.4, alu);
        for sign in [-1.0_f32, 1.0] {
            push_tube(
                verts,
                &[
                    (Vec3::new(-r, 0.0, sign * r * 0.8), r * 0.082),
                    (Vec3::new(-r * 0.56, 0.0, sign * r * 0.8), r * 0.082),
                    (Vec3::new(-r * 0.40, 0.0, sign * r * 0.56), r * 0.082),
                ],
                18,
                |_| steel,
            );
        }
    } else if id == "adapter_service" {
        let rt = def.dimensions.radius_top as f32;
        Lathe::start(0.0, -hh)
            .to(r * 0.97, -hh, dark)
            .flange(r, -h * 0.38, r * 0.94, steel)
            .to(rt * 1.05, 0.37 * h, shell)
            .flange(rt * 1.06, hh, rt, alu)
            .to(0.0, hh, dark)
            .turn(verts, Mat4::IDENTITY, 32);
        for k in 0..12 {
            let v = radial(TAU * k as f32 / 12.0);
            push_strut(
                verts,
                v * (0.94 * r) - Vec3::Y * (0.38 * h),
                v * (1.05 * rt) + Vec3::Y * (0.37 * h),
                r * 0.014,
                if k % 3 == 0 { accent } else { alu },
            );
        }
    } else if id.starts_with("solar_")
        || id.starts_with("battery_")
        || id.starts_with("radiator_")
        || id.starts_with("rtg_")
    {
        let thermal = id.starts_with("rtg_") || id.starts_with("radiator_");
        let solar = id.starts_with("solar_");
        let core = if thermal { 0.48 * r } else { 0.76 * r };
        let outer = if thermal { 0.63 * r } else { 0.98 * r };
        Lathe::start(0.0, -hh)
            .to(outer * 0.92, -hh, dark)
            .flange(outer, -h * 0.38, core, alu)
            .to(core, h * 0.38, if thermal { foil } else { dark })
            .flange(outer, hh, outer * 0.92, steel)
            .to(0.0, hh, dark)
            .turn(verts, Mat4::IDENTITY, 24);
        let count = if solar {
            8
        } else if thermal {
            16
        } else {
            12
        };
        for k in 0..count {
            let a = TAU * (k as f32 + 0.5) / count as f32;
            let f = Spot::cyl(a, 0.0, core).frame(-0.02 * r);
            if thermal {
                // Heat vanes with a bright edge and a folded root strip.
                let vane = if id.starts_with("rtg_") { dark } else { shell };
                push_beveled_box(
                    verts,
                    f * at(Vec3::Z * (r * 0.26)),
                    Vec3::new(r * 0.065, h * 0.76, r * 0.53),
                    0.004,
                    vane,
                );
                push_block(
                    verts,
                    f * at(Vec3::Z * (r * 0.505)),
                    Vec3::new(r * 0.068, h * 0.73, r * 0.03),
                    0.002,
                    steel,
                );
                if def.is_science() && k % 4 == 0 {
                    // Glass-covered thermal readout on every fourth vane edge.
                    let sensor = f * at(Vec3::new(0.0, h * 0.20, r * 0.53));
                    push_block(verts, sensor, Vec3::new(r * 0.16, h * 0.13, r * 0.04), 0.002, dark);
                    push_block(
                        verts,
                        sensor * at(Vec3::Z * (r * 0.036)),
                        Vec3::new(r * 0.115, h * 0.10, r * 0.019),
                        0.001,
                        rgba_mat(WINDOW_GLASS, MAT_SOLAR_GLASS, WINDOW_PANE_EM),
                    );
                }
            } else {
                let w = if solar { 0.635 * r } else { 0.411 * r };
                push_block(
                    verts,
                    f,
                    Vec3::new(w, 0.74 * h, 0.15 * r),
                    0.008,
                    if solar { foil } else { shell },
                );
                let plate = f * at(Vec3::Z * (r * 0.147));
                if solar {
                    for j in -1..=1 {
                        push_block(
                            verts,
                            plate * at(Vec3::Y * (j as f32 * 0.22 * h)),
                            Vec3::new(0.88 * w, 0.184 * h, 0.026 * r),
                            0.002,
                            cell,
                        );
                    }
                } else {
                    push_block(
                        verts,
                        plate,
                        Vec3::new(w * 0.73, h * 0.50, r * 0.028),
                        0.002,
                        dark,
                    );
                    let status = if k % 3 == 0 { led } else { accent };
                    push_block(
                        verts,
                        plate * at(Vec3::Z * (r * 0.026)),
                        Vec3::new(w * 0.51, h * 0.09, r * 0.021),
                        0.001,
                        status,
                    );
                }
            }
        }
    } else {
        return false;
    }
    true
}

fn build_utility_part(verts: &mut Vec<MeshVertex>, def: &PartDef) {
    if build_service_hardware(verts, def) {
        return;
    }
    let rt = def.dimensions.radius_top as f32;
    let rb = def.dimensions.radius_bottom as f32;
    let h = def.dimensions.height as f32;

    if def.modules.iter().any(|m| matches!(m, PartModule::HeatShield { .. })) {
        build_heat_shield(verts, def, rt, rb, h);
    } else if def.is_parachute() {
        build_parachute_pack(verts, def, rt, rb, h);
    } else if def.dimensions.kind == ShapeKind::Fin {
        build_landing_leg(verts, def, rt, rb, h);
    } else if def.is_science() {
        build_science_instrument(verts, def, rt, rb, h);
    } else {
        build_reaction_wheel(verts, def, rt, rb, h);
    }
}

fn build_heat_shield(verts: &mut Vec<MeshVertex>, def: &PartDef, rt: f32, rb: f32, h: f32) {
    let hh = h * 0.5;
    let ablator = mt(def.color_rgb, MAT_HEATSHIELD);
    let n = (TAU * rb / 0.12).round() as usize;
    let rim = mt_cells(TPS_BLACK, MAT_HEATSHIELD, n);
    let copper = mt(def.accent_rgb, MAT_STAINLESS);
    let alu = mt(ALU, MAT_ALUMINUM);
    let dark = mt(ALU_DARK, MAT_ALUMINUM);

    // Spherical-segment Avcoat dome, rounded shoulder, tiled rim and honeycomb carrier structure
    let mut l = Lathe::start(0.0, -hh - h * 0.20);
    for k in [0.22_f32, 0.44, 0.64, 0.82, 0.94] {
        l = l.to(rb * k, -hh - h * 0.20 * (1.0 - k * k), ablator);
    }
    l.to(rb * 1.012, -hh + h * 0.10, rim)
        .to(rb * 1.03, -hh + h * 0.24, rim)
        .to(rb * 1.03, h * 0.06, rim)
        .flange(rt * 1.045, hh - h * 0.14, rt * 1.0, copper)
        .to(rt * 0.97, hh, alu)
        .to(rt * 0.88, hh, alu)
        .to(rt * 0.86, hh - h * 0.34, dark)
        .to(rt * 0.30, hh - h * 0.24, mt(KAPTON, MAT_GOLD_FOIL))
        .to(0.0, hh - h * 0.24, alu)
        .turn(verts, Mat4::IDENTITY, 36);
    // Compression pads & tension-tie bolts through the dome, radial carrier beams on the back
    for k in 0..6 {
        let a = TAU * k as f32 / 6.0;
        let pad = radial(a) * rb * 0.62;
        let y = -hh - h * 0.20 * (1.0 - 0.62 * 0.62);
        push_tube(verts, &[(pad + Vec3::Y * (y + 0.02), rb * 0.060), (pad + Vec3::Y * (y - 0.006), rb * 0.055)], 10, |_| mt(shade(def.color_rgb, 1.7), MAT_HEATSHIELD));
        let p = |k: f32| (radial(a) * rt * k + Vec3::Y * (hh - h * 0.33), Vec3::Y, h * 0.24);
        push_rib(verts, &[p(0.20), p(0.87)], rt * 0.05, alu);
        push_block(verts, Spot::cyl(a + TAU / 12.0, hh - h * 0.24, rt * 1.03).frame(0.0), Vec3::new(0.10, h * 0.24, 0.022), 0.006, dark);
    }
}

fn build_parachute_pack(verts: &mut Vec<MeshVertex>, def: &PartDef, rt: f32, rb: f32, h: f32) {
    let hh = h * 0.5;
    let pack = mt_cells(def.color_rgb, MAT_THERMAL_BLANKET, 12);
    let cap = mt(def.accent_rgb, MAT_WHITE_PAINT);
    let strap = mt([0.16, 0.17, 0.19], MAT_THERMAL_BLANKET);
    let alu = mt(ALU, MAT_ALUMINUM);
    let dark = mt(ALU_DARK, MAT_ALUMINUM);
    let steel = mt(STEEL, MAT_STAINLESS);
    let r_at = |t: f32| lerp(rb, rt.max(0.05), t.powf(1.55));

    // Pressure-packed canopy canister: clamp ring, quilted bulges between lacing, mortar lid
    let mut l = Lathe::start(0.0, -hh)
        .to(rb * 1.0, -hh, dark)
        .to(rb * 1.02, -hh + h * 0.03, alu)
        .to(rb * 1.02, -hh + h * 0.10, alu)
        .to(rb * 0.95, -hh + h * 0.13, dark);
    for t in [0.20_f32, 0.30, 0.335, 0.44, 0.54] {
        let bulge = if t == 0.335 || t == 0.54 { 0.945 } else { 1.0 };
        l = l.to(r_at(t) * bulge, -hh + h * t, pack);
    }
    l.flange(r_at(0.58) * 1.05, -hh + h * 0.65, r_at(0.65), alu)
        .to(r_at(0.76), -hh + h * 0.76, cap)
        .to(r_at(0.88) * 0.98, -hh + h * 0.88, cap)
        .to(rt.max(0.045), hh - h * 0.04, cap)
        .to(rt.max(0.04) * 0.6, hh, steel)
        .to(0.0, hh, steel)
        .turn(verts, Mat4::IDENTITY, 28);
    for k in 0..6 {
        let a = TAU * k as f32 / 6.0;
        let path: Vec<(Vec3, Vec3, f32)> = [0.10_f32, 0.22, 0.335, 0.46, 0.60]
            .iter()
            .map(|&t| {
                let s = Spot { az: a, y: -hh + h * t, r: r_at(t) * 0.985, slope: (r_at(t + 0.03) - r_at(t - 0.03)) / (h * 0.06) };
                let b = s.map(Vec2::ZERO, 0.0);
                (b, s.map(Vec2::ZERO, 1.0) - b, 0.012)
            })
            .collect();
        push_rib(verts, &path, 0.036, strap);
        push_block(verts, Spot::cyl(a, -hh + h * 0.075, rb * 1.015).frame(0.0), Vec3::new(0.062, h * 0.10, 0.018), 0.005, steel);
    }
    // Twin drogue mortar tubes canted through the lid
    for a in [0.5_f32, 0.5 + PI] {
        let s = Spot { az: a, y: -hh + h * 0.72, r: r_at(0.72), slope: -0.9 };
        let b = s.map(Vec2::ZERO, -0.02);
        let d = s.map(Vec2::ZERO, 1.0) - s.map(Vec2::ZERO, 0.0);
        push_tube(verts, &[(b, 0.034), (b + d * 0.055, 0.034), (b + d * 0.066, 0.026)], 10, |i| if i == 0 { dark } else { cap });
    }
}

fn build_landing_leg(verts: &mut Vec<MeshVertex>, def: &PartDef, rt: f32, rb: f32, h: f32) {
    let hh = h * 0.5;
    let body = mt(mix3(def.color_rgb, ALU, 0.25), MAT_ALUMINUM);
    let accent = mt(def.accent_rgb, MAT_WHITE_PAINT);
    let black = mt(PAINT_BLACK, MAT_WHITE_PAINT);
    let alu = mt(ALU, MAT_ALUMINUM);
    let dark = mt(ALU_DARK, MAT_ALUMINUM);
    let steel = mt(STEEL, MAT_STAINLESS);
    let foil = mt(KAPTON, MAT_GOLD_FOIL);

    let reach = (rb * 1.45).max(0.42);
    let w = rt.max(0.08);

    // Hull shoe + machined hip clevis, hazard-striped deployment collar
    let shoe = Mat4::from_rotation_y(FRAC_PI_2);
    push_block(verts, shoe * at(Vec3::new(0.0, hh * 0.42, -0.01)), Vec3::new(w * 2.0, h * 0.50, w * 0.42), 0.014, body);
    for (x, y) in [(-1.0_f32, 0.20_f32), (1.0, 0.20), (1.0, 0.62), (-1.0, 0.62)] {
        push_bolt(verts, shoe * at(Vec3::new(x * w * 0.78, hh * y, w * 0.40)), w * 0.11, steel);
    }
    let hip = Vec3::new(w * 1.15, hh * 0.52, 0.0);
    for sz in [-1.0_f32, 1.0] {
        push_beveled_box(verts, at(Vec3::new(w * 0.78, hh * 0.52, sz * w * 0.66)), Vec3::new(w * 1.25, h * 0.13, w * 0.22), 0.010, alu);
    }
    push_strut(verts, hip - Vec3::Z * w * 0.95, hip + Vec3::Z * w * 0.95, w * 0.17, steel);

    // Oleo-pneumatic main strut: foil-wrapped barrel, chrome piston, hazard bands and scissor links
    let ankle = Vec3::new(reach, -hh + 0.085, 0.0);
    let p = |t: f32| hip.lerp(ankle, t);
    let rs = (w * 0.50).clamp(0.038, 0.09);
    let stations = [(0.0_f32, 0.9_f32), (0.04, 1.0), (0.10, 1.0), (0.46, 1.0), (0.465, 1.18), (0.505, 1.18), (0.545, 1.18), (0.585, 1.18), (0.59, 0.60), (0.94, 0.60), (0.95, 0.85), (1.0, 0.85)];
    let path: Vec<(Vec3, f32)> = stations.iter().map(|&(t, k)| (p(t), rs * k)).collect();
    push_tube(verts, &path, 14, |s| match s {
        0 | 1 => dark,
        2 => foil,
        3 | 7 => dark,
        4 | 6 => accent,
        5 => black,
        10 => dark,
        _ => steel,
    });
    // Secondary V-braces to the lower hull with end fittings
    for sz in [-1.0_f32, 1.0] {
        let root = Vec3::new(0.0, -hh * 0.30, sz * w * 1.35);
        push_strut(verts, root, p(0.525), rs * 0.36, body);
        push_block(verts, shoe * at(Vec3::new(-sz * w * 1.35, -hh * 0.30, -0.01)), Vec3::new(w * 0.62, h * 0.085, w * 0.26), 0.008, dark);
        push_actuator(verts, Vec3::new(w * 0.2, hh * 0.20, sz * w * 0.42), p(0.30) + Vec3::Z * sz * rs * 0.7, rs * 0.36, dark);
    }
    // Torque scissor links
    let knee = (p(0.60) + p(0.94)) * 0.5 + Vec3::new(0.085, 0.045, 0.0);
    push_strut(verts, p(0.57), knee, rs * 0.24, alu);
    push_strut(verts, knee, p(0.95), rs * 0.24, alu);

    // Dished crushable footpad on a ball joint with contact probe
    push_sphere(verts, ankle - Vec3::Y * 0.008, rs * 0.95, 10, 6, steel);
    let fr = w * 1.72;
    Lathe::start(0.0, 0.0)
        .to(fr * 0.72, 0.0, dark)
        .to(fr * 0.96, 0.016, dark)
        .to(fr, 0.036, alu)
        .to(fr * 0.95, 0.048, alu)
        .to(fr * 0.48, 0.030, foil)
        .to(fr * 0.36, 0.064, alu)
        .to(0.0, 0.068, alu)
        .turn(verts, at(Vec3::new(reach, -hh, 0.0)), 20);
    // Lunar-style rim wear band & outer contact-probe sensor rod
    Lathe::start(fr * 0.94, 0.036)
        .to(fr * 1.01, 0.036, steel)
        .to(fr * 1.01, 0.052, steel)
        .to(fr * 0.94, 0.052, steel)
        .turn(verts, at(Vec3::new(reach, -hh, 0.0)), 20);
    push_strut(verts, Vec3::new(reach + fr * 0.62, -hh + 0.03, 0.0), Vec3::new(reach + fr * 0.78, -hh - 0.18, 0.0), (rs * 0.14).max(0.008), steel);
    for k in 0..6 {
        let a = TAU * k as f32 / 6.0;
        let c = Vec3::new(reach, -hh, 0.0);
        push_rib(verts, &[(c + radial(a) * fr * 0.36 + Vec3::Y * 0.030, Vec3::Y, 0.028), (c + radial(a) * fr * 0.92 + Vec3::Y * 0.030, Vec3::Y, 0.012)], 0.016, alu);
    }
}

fn build_reaction_wheel(verts: &mut Vec<MeshVertex>, def: &PartDef, rt: f32, rb: f32, h: f32) {
    let hh = h * 0.5;
    let r = rt.max(rb);
    let housing = mt(mix3(def.color_rgb, ALU_DARK, 0.4), resolve_body_material(def));
    let accent = mt(def.accent_rgb, MAT_WHITE_PAINT);
    let alu = mt(ALU, MAT_ALUMINUM);
    let dark = mt(ALU_DARK, MAT_ALUMINUM);
    let steel = mt(STEEL, MAT_STAINLESS);
    let y = |t: f32| -hh + h * t;

    // Open-sided gyro bay: end frames, recessed isogrid drum, sunk decks
    let drum = r * 0.885;
    let (cells, row) = isogrid_cells(drum, (h * 0.30).clamp(0.09, 0.22));
    let g0 = (y(0.24) / row).ceil() * row;
    let g1 = g0 + row * ((y(0.78) - g0) / row).floor().max(1.0);
    Lathe::start(0.0, y(0.06))
        .to(r * 0.84, y(0.06), dark)
        .to(r * 0.85, y(0.0), alu)
        .to(r * 0.99, y(0.0), alu)
        .to(r * 1.012, y(0.04), housing)
        .to(r * 1.012, y(0.15), housing)
        .to(r * 0.98, y(0.18), accent)
        .to(drum, y(0.19), dark)
        .to(drum, g0, dark)
        .to(drum, g1, mt_cells(ALU, MAT_ALUMINUM, cells))
        .to(drum, y(0.81), dark)
        .to(r * 0.98, y(0.82), dark)
        .to(r * 1.012, y(0.85), accent)
        .to(r * 1.012, y(0.96), housing)
        .to(r * 0.99, y(1.0), housing)
        .to(r * 0.85, y(1.0), alu)
        .to(r * 0.84, y(0.94), alu)
        .to(0.0, y(0.94), dark)
        .turn(verts, Mat4::IDENTITY, 32);
    // Load-bearing longerons and 4 external momentum-wheel housings
    for k in 0..8 {
        let m = Spot::cyl(TAU * (k as f32 + 0.5) / 8.0, 0.0, drum).frame(-0.003);
        push_block(verts, m, Vec3::new(r * 0.085, h * 0.66, r * 0.115), 0.008, alu);
        for sy in [-1.0_f32, 1.0] {
            push_bolt(verts, m * at(Vec3::new(0.0, sy * h * 0.26, r * 0.114)), 0.011, steel);
        }
    }
    for k in 0..4 {
        let f = Spot::cyl(FRAC_PI_2 * k as f32, 0.0, drum).frame(0.0) * Mat4::from_rotation_x(FRAC_PI_2);
        let w = h * 0.275;
        Lathe::start(w, -0.004)
            .to(w, r * 0.055, steel)
            .to(w * 0.92, r * 0.075, steel)
            .to(w * 0.62, r * 0.060, mt(KAPTON, MAT_GOLD_FOIL))
            .to(w * 0.30, r * 0.060, dark)
            .to(w * 0.24, r * 0.095, steel)
            .to(0.0, r * 0.100, steel)
            .turn(verts, f, 18);
    }
}

fn build_science_instrument(verts: &mut Vec<MeshVertex>, def: &PartDef, rt: f32, rb: f32, h: f32) {
    let hh = h * 0.5;
    let r = rt.max(rb);
    let foil = mt(KAPTON, MAT_GOLD_FOIL);
    let alu = mt(ALU, MAT_ALUMINUM);
    let dark = mt(ALU_DARK, MAT_ALUMINUM);
    let steel = mt(STEEL, MAT_STAINLESS);
    let pv = rgba_mat([0.035, 0.075, 0.21], MAT_SOLAR_GLASS, SOLAR_CELL_EM);
    let pane = rgba_mat(WINDOW_GLASS, MAT_SOLAR_GLASS, WINDOW_PANE_EM);

    // Foil-wrapped instrument bus between machined end plates
    let y = |t: f32| -hh + h * t;
    Lathe::start(0.0, y(0.0))
        .to(rb * 0.95, y(0.0), alu)
        .to(rb, y(0.03), alu)
        .to(rb, y(0.11), alu)
        .to(rb * 0.93, y(0.14), dark)
        .to(r * 0.93, y(0.50), foil)
        .to(rt * 0.93, y(0.86), foil)
        .to(rt, y(0.89), dark)
        .to(rt, y(0.97), alu)
        .to(rt * 0.95, y(1.0), alu)
        .to(0.0, y(1.0), alu)
        .turn(verts, Mat4::IDENTITY, 24);
    for k in 0..4 {
        let out = radial(TAU * (k as f32 + 0.5) / 4.0);
        push_rib(verts, &[(out * rb * 0.92 + Vec3::Y * y(0.11), out, r * 0.10), (out * rt * 0.92 + Vec3::Y * y(0.89), out, r * 0.10)], r * 0.13, alu);
    }

    // Baffled optical telescope on +Z with sunk objective and half-open dust cover
    let lens = (r * 0.46).min(h * 0.26);
    let tube = at(Vec3::Z * r * 0.86) * Mat4::from_rotation_x(FRAC_PI_2);
    let len = r * 0.42;
    Lathe::start(lens * 1.18, 0.0)
        .to(lens * 1.18, len * 0.30, dark)
        .to(lens, len * 0.36, steel)
        .to(lens, len, dark)
        .to(lens * 0.86, len, steel)
        .to(lens * 0.80, len * 0.45, mt([0.02, 0.02, 0.022], MAT_HEATSHIELD))
        .to(lens * 0.45, len * 0.52, pane)
        .to(0.0, len * 0.55, pane)
        .turn(verts, tube, 18);
    let lid = at(Vec3::new(0.0, lens * 1.04, r * 0.86 + len)) * Mat4::from_rotation_x(-1.15) * at(Vec3::Y * lens * 0.95);
    push_tube(verts, &[(lid.transform_point3(Vec3::Z * -0.004), lens), (lid.transform_point3(Vec3::Z * 0.004), lens)], 14, |_| foil);

    // Twin deployed photovoltaic wings: hinge yokes, framed cell blankets
    let span = (r * 1.5).clamp(0.18, 0.46);
    let wing_h = (h * 0.62).clamp(0.12, 0.30);
    for sx in [-1.0_f32, 1.0] {
        let hub = Vec3::X * sx * r * 0.92;
        let root = Vec3::X * sx * (r + 0.035);
        push_strut(verts, hub, root, r * 0.06, steel);
        let m = at(Vec3::X * sx * (r + 0.035 + span * 0.5)) * Mat4::from_rotation_x(-0.20);
        push_beveled_box(verts, m, Vec3::new(span, wing_h, 0.012), 0.003, alu);
        for k in 0..3 {
            let x = span * (k as f32 - 1.0) * 0.315;
            push_block(verts, m * at(Vec3::new(x, 0.0, 0.005)), Vec3::new(span * 0.29, wing_h * 0.90, 0.004), 0.001, pv);
        }
    }

    // Calibration boom with sensor head, connector & status LED
    let b = Vec3::new(-r * 0.45, hh, -r * 0.45);
    let tip = b + Vec3::new(-r * 0.10, h * 0.42, -r * 0.10);
    push_tube(verts, &[(b, 0.010), (tip, 0.007)], 6, |_| steel);
    push_sphere(verts, tip, (r * 0.13).max(0.016), 10, 6, mt(PAINT_WHITE, MAT_WHITE_PAINT));
    push_block(verts, Spot::cyl(-FRAC_PI_2, 0.0, r * 0.92).frame(0.0), Vec3::new(r * 0.70, h * 0.34, r * 0.14), 0.006, dark);
    push_block(verts, at(Vec3::new(0.0, y(0.93), r * 0.985)), Vec3::new(0.022, 0.014, 0.008), 0.002, rgba_mat(shade(def.accent_rgb, 0.4), MAT_EMISSIVE_LAMP, 0.40));
}

// ============================================================================
// 7. EVA Astronaut (EMU Pressure Suit, Gold Visor, PLSS Backpack & Jetpack Quads)
// ============================================================================

/// Reserved mesh key for the procedural EVA astronaut (upload once with [`EVA_ASTRONAUT_MESH_REV`]).
pub const EVA_ASTRONAUT_MESH_ID: &str = "__eva_astronaut";
/// Reserved revision (`>= 0x5CA7_0000`) so the astronaut GPU mesh survives catalog hot-reloads.
pub const EVA_ASTRONAUT_MESH_REV: u64 = 0x5CA7_E7A0;
/// Boot-sole height in the astronaut's local frame (origin = suit centre of mass, +Y head, +Z visor).
pub const EVA_ASTRONAUT_FEET_Y: f32 = -0.98;

/// Horizontal superellipse loft through `(y, centre z, half width x, half depth z)` stations.
fn push_torso(verts: &mut Vec<MeshVertex>, rings: &[(f32, f32, f32, f32)], col: impl Fn(usize) -> [f32; 4]) {
    const N: usize = 16;
    let pow = |v: f32| v.signum() * v.abs().powf(0.82);
    let mut p = Patch::default();
    for &(y, cz, rx, rz) in rings {
        p.pos.extend((0..N).map(|i| {
            let a = -TAU * i as f32 / N as f32;
            Vec3::new(rx * pow(a.cos()), y, cz + rz * pow(a.sin()))
        }));
    }
    p.stitch(0, N as u32, rings.len() as u32, true, |r, _| col(r));
    p.fan(0, N as u32, Vec3::new(0.0, rings[0].0, rings[0].1), true, col(0));
    p.emit(verts, Mat4::IDENTITY, 46.0);
}

/// Mirror everything pushed since `from` across the sagittal (YZ) plane with corrected winding.
fn mirror_x(verts: &mut Vec<MeshVertex>, from: usize) {
    for i in (from..verts.len()).step_by(3) {
        for k in [0, 2, 1] {
            let mut v = verts[i + k];
            v.pos[0] = -v.pos[0];
            v.normal[0] = -v.normal[0];
            verts.push(v);
        }
    }
}

/// Build the 1.9 m EMU-suited astronaut in metres: +Y head, +Z visor, origin at the suit's centre of
/// mass, boot soles at [`EVA_ASTRONAUT_FEET_Y`]. Baked cavity AO included.
pub fn build_eva_astronaut_mesh() -> Vec<MeshVertex> {
    let suit = mt_cells([0.90, 0.90, 0.89], MAT_THERMAL_BLANKET, 1);
    let joint = mt_cells([0.74, 0.75, 0.76], MAT_THERMAL_BLANKET, 1);
    let grip = mt_cells([0.34, 0.36, 0.40], MAT_THERMAL_BLANKET, 1);
    let red = mt_cells([0.72, 0.07, 0.06], MAT_THERMAL_BLANKET, 1);
    let shell = mt(PAINT_WHITE, MAT_WHITE_PAINT);
    let red_paint = mt([0.78, 0.07, 0.05], MAT_WHITE_PAINT);
    let blue_paint = mt([0.05, 0.17, 0.68], MAT_WHITE_PAINT);
    let alu = mt(ALU, MAT_ALUMINUM);
    let dark = mt(ALU_DARK, MAT_ALUMINUM);
    let steel = mt(STEEL, MAT_STAINLESS);
    let rubber = mt([0.13, 0.14, 0.15], MAT_HEATSHIELD);
    let mut verts = Vec::with_capacity(9_600);
    let v = &mut verts;

    // --- Mirrored limbs (modelled on +X) ---
    // Leg: hip brief -> thigh with commander stripe -> bellows knee -> calf -> ankle
    let leg: [(f32, f32, f32, f32); 15] = [
        (0.085, 0.960, 0.000, 0.120),
        (0.105, 0.880, 0.004, 0.137),
        (0.122, 0.780, 0.010, 0.128),
        (0.128, 0.735, 0.013, 0.123),
        (0.132, 0.690, 0.017, 0.118),
        (0.137, 0.600, 0.026, 0.104),
        (0.139, 0.575, 0.030, 0.112),
        (0.140, 0.550, 0.033, 0.100),
        (0.141, 0.525, 0.033, 0.111),
        (0.142, 0.500, 0.031, 0.098),
        (0.143, 0.475, 0.027, 0.108),
        (0.146, 0.360, 0.004, 0.101),
        (0.149, 0.230, -0.012, 0.088),
        (0.150, 0.195, -0.014, 0.097),
        (0.150, 0.090, -0.012, 0.086),
    ];
    let path: Vec<(Vec3, f32)> = leg.iter().map(|&(x, y, z, r)| (Vec3::new(x, y, z), r)).collect();
    sweep(v, &path, 10, false, |s| match s {
        3 => red,
        5..=9 => joint,
        12 => dark,
        13 => joint,
        _ => suit,
    });
    // Lunar overshoe: moulded upper, tread sole and instep strap
    let toe = Quat::from_rotation_y(0.16);
    let foot = Mat4::from_rotation_translation(toe, Vec3::new(0.155, 0.0, 0.040));
    push_ellipsoid(v, foot * at(Vec3::new(0.0, 0.066, 0.018)), Vec3::new(0.070, 0.066, 0.142), 10, 6, joint);
    for up in [1.0_f32, -1.0] {
        push_panel(
            v,
            &rect(0.150, 0.320),
            &[(0.0, 0.066, 0.0, rubber), (0.004, 0.064, 0.022, rubber)],
            1,
            1,
            |q, z| foot.transform_point3(Vec3::new(q.x, 0.022 + z * up, -q.y * up)),
        );
    }

    // Arm: scye bearing -> upper arm -> bellows elbow -> gauntlet, relaxed and slightly forward
    let arm: [(f32, f32, f32, f32); 14] = [
        (0.170, 1.425, -0.010, 0.104),
        (0.232, 1.405, -0.008, 0.106),
        (0.250, 1.395, -0.006, 0.112),
        (0.272, 1.380, -0.004, 0.101),
        (0.320, 1.320, 0.004, 0.096),
        (0.340, 1.275, 0.010, 0.092),
        (0.372, 1.195, 0.028, 0.082),
        (0.379, 1.172, 0.036, 0.090),
        (0.385, 1.150, 0.046, 0.079),
        (0.390, 1.128, 0.058, 0.088),
        (0.394, 1.105, 0.073, 0.077),
        (0.399, 1.030, 0.130, 0.075),
        (0.398, 0.978, 0.172, 0.064),
        (0.397, 0.966, 0.182, 0.062),
    ];
    let path: Vec<(Vec3, f32)> = arm.iter().map(|&(x, y, z, r)| (Vec3::new(x, y, z), r)).collect();
    sweep(v, &path, 10, false, |s| match s {
        1 => alu,
        4 => red,
        6..=9 => joint,
        _ => suit,
    });
    // Pressurized glove: wrist disconnect, palm, four curled fingers and thumb
    let wrist = Vec3::new(0.397, 0.966, 0.182);
    let fwd = Vec3::new(-0.02, -0.80, 0.60).normalize();
    let across = Vec3::new(0.25, 0.60, 0.80).cross(fwd).normalize();
    let palm_n = fwd.cross(across);
    push_tube(v, &[(wrist - fwd * 0.004, 0.070), (wrist + fwd * 0.018, 0.070), (wrist + fwd * 0.052, 0.050)], 10, |s| if s == 0 { alu } else { joint });
    let palm = wrist + fwd * 0.092;
    let pm = Mat4::from_cols(across.extend(0.0), fwd.extend(0.0), across.cross(fwd).extend(0.0), palm.extend(1.0));
    push_ellipsoid(v, pm, Vec3::new(0.049, 0.056, 0.033), 8, 5, suit);
    for k in 0..4 {
        let b = palm + across * (0.033 - 0.022 * k as f32) + fwd * 0.034;
        let len = [0.050, 0.060, 0.057, 0.044][k];
        let curl = |t: f32| b + fwd * (len * t) - palm_n * (len * 0.55 * t * t);
        push_tube(v, &[(b, 0.0135), (curl(0.6), 0.0135), (curl(1.25), 0.0090)], 5, |s| if s == 0 { suit } else { grip });
    }
    let side = if across.x < 0.0 { across } else { -across };
    let b = palm + side * 0.034 - fwd * 0.012;
    push_tube(v, &[(b, 0.017), (b + side * 0.026 + fwd * 0.030, 0.0155), (b + side * 0.030 + fwd * 0.062 - palm_n * 0.012, 0.010)], 5, |s| if s == 0 { suit } else { grip });

    // Helmet flood lamp pods, jetpack thruster towers and life-support hoses
    let lamp = at(Vec3::new(0.158, 1.735, 0.052));
    push_block(v, lamp, Vec3::new(0.046, 0.066, 0.052), 0.010, shell);
    push_block(v, lamp * at(Vec3::Z * 0.050), Vec3::new(0.030, 0.046, 0.006), 0.002, rgba_mat([0.34, 0.32, 0.27], MAT_EMISSIVE_LAMP, 0.20));
    let tower = Vec3::new(0.292, 1.270, -0.285);
    push_beveled_box(v, at(tower), Vec3::new(0.062, 0.700, 0.105), 0.014, alu);
    for sy in [1.0_f32, -1.0] {
        let c = tower + Vec3::Y * sy * 0.300;
        push_beveled_box(v, at(c), Vec3::new(0.080, 0.094, 0.122), 0.016, dark);
        for d in [Vec3::X, Vec3::Z, Vec3::NEG_Z, Vec3::Y * sy].into_iter().skip(if sy > 0.0 { 0 } else { 1 }) {
            push_thruster(v, c + d * Vec3::new(0.036, 0.044, 0.056), d, 0.034, 0.016);
        }
    }
    push_pipe(
        v,
        &[Vec3::new(0.085, 1.200, 0.215), Vec3::new(0.150, 1.130, 0.250), Vec3::new(0.262, 1.120, 0.060), Vec3::new(0.235, 1.130, -0.190)],
        0.017,
        0.10,
        5,
        grip,
    );
    mirror_x(v, 0);

    // --- Torso: pelvis brief, waist bearing, quilted hard upper torso ---
    push_torso(
        v,
        &[
            (0.850, 0.000, 0.095, 0.095),
            (0.895, 0.000, 0.178, 0.140),
            (0.960, 0.000, 0.205, 0.158),
            (1.035, 0.002, 0.190, 0.152),
            (1.042, 0.002, 0.202, 0.164),
            (1.072, 0.002, 0.202, 0.164),
            (1.080, 0.002, 0.190, 0.152),
            (1.170, 0.004, 0.212, 0.170),
            (1.300, 0.004, 0.236, 0.182),
            (1.410, 0.000, 0.230, 0.172),
            (1.485, 0.000, 0.176, 0.146),
            (1.520, 0.004, 0.142, 0.138),
        ],
        |s| match s {
            3..=5 => alu,
            _ => suit,
        },
    );
    // Neck disconnect ring
    Lathe::start(0.128, 1.500).flange(0.156, 1.545, 0.136, alu).turn(v, at(Vec3::Z * 0.006), 18);

    // Helmet: white EVA shell of revolution about the view axis, rolled brow lip, gold sun visor
    let gold = mt_cells([1.0, 0.80, 0.36], MAT_GOLD_FOIL, 1);
    let helm = at(Vec3::new(0.0, 1.680, 0.004)) * Mat4::from_rotation_x(FRAC_PI_2) * Mat4::from_scale(Vec3::new(1.0, 1.0, 1.04));
    Lathe::start(0.0, -0.172)
        .to(0.072, -0.156, shell)
        .to(0.128, -0.112, shell)
        .to(0.162, -0.040, shell)
        .to(0.168, 0.030, shell)
        .to(0.158, 0.088, shell)
        .to(0.146, 0.094, dark)
        .to(0.138, 0.070, dark)
        .to(0.137, 0.074, gold)
        .to(0.124, 0.112, gold)
        .to(0.096, 0.146, gold)
        .to(0.054, 0.169, gold)
        .to(0.0, 0.177, gold)
        .turn_with(v, helm, 22, 0.0, 40.0, |s, i| {
            // Red commander stripe over the crown
            let c = [shell, shell, shell, shell, shell, dark, dark, gold, gold, gold, gold, gold][s];
            [if (1..5).contains(&s) && (i == 16 || i == 15 || i == 17) { red_paint } else { c }; 2]
        });
    push_block(v, at(Vec3::new(0.0, 1.846, 0.020)) * Mat4::from_rotation_x(-0.12), Vec3::new(0.052, 0.030, 0.070), 0.008, dark);

    // --- Chest display & control module with red / blue umbilical fittings ---
    let dcm = at(Vec3::new(0.0, 1.275, 0.168)) * Mat4::from_rotation_x(-0.16);
    push_block(v, dcm, Vec3::new(0.262, 0.172, 0.088), 0.016, shell);
    push_block(v, dcm * at(Vec3::new(0.0, 0.035, 0.085)), Vec3::new(0.205, 0.070, 0.012), 0.005, dark);
    push_block(v, dcm * at(Vec3::new(-0.040, 0.037, 0.095)), Vec3::new(0.095, 0.038, 0.006), 0.002, rgba_mat([0.05, 0.16, 0.15], MAT_SOLAR_GLASS, WINDOW_PANE_EM));
    for k in 0..3 {
        push_bolt(v, dcm * at(Vec3::new(0.032 + 0.026 * k as f32, 0.037, 0.096)), 0.0095, [red_paint, steel, blue_paint][k]);
    }
    for (x, c) in [(-0.085_f32, red_paint), (-0.030, steel), (0.030, steel), (0.085, blue_paint)] {
        let p = |z: f32| dcm.transform_point3(Vec3::new(x, -0.045, z));
        push_tube(v, &[(p(0.084), 0.023), (p(0.102), 0.023), (p(0.120), 0.013)], 7, |s| if s == 0 { c } else { alu });
    }
    for (sx, c) in [(-1.0_f32, red_paint), (1.0, blue_paint)] {
        push_tube(v, &[(Vec3::new(sx * 0.135, 1.225, 0.140), 0.027), (Vec3::new(sx * 0.150, 1.215, 0.188), 0.025)], 9, |_| c);
    }

    // --- PLSS life-support backpack: blanket shell, gold radiator panel, OPS bottle hood ---
    let back = |y: f32, z: f32| at(Vec3::new(0.0, y, z)) * Mat4::from_rotation_y(PI);
    let plss = back(1.300, -0.130);
    push_panel(
        v,
        &rect(0.500, 0.700),
        &[(0.0, 0.050, 0.0, suit), (0.0, 0.050, 0.205, suit), (0.014, 0.044, 0.228, suit), (0.034, 0.034, 0.234, suit)],
        1,
        1,
        |q, z| plss.transform_point3(q.extend(z)),
    );
    push_panel(
        v,
        &rect(0.360, 0.330),
        &[(0.0, 0.024, 0.228, alu), (0.0, 0.024, 0.246, alu), (0.012, 0.018, 0.246, alu), (0.016, 0.016, 0.238, mt(KAPTON, MAT_GOLD_FOIL))],
        1,
        1,
        |q, z| plss.transform_point3((q + Vec2::new(0.0, 0.085)).extend(z)),
    );
    push_block(v, back(1.655, -0.165), Vec3::new(0.400, 0.120, 0.150), 0.030, shell);
    push_block(v, plss * at(Vec3::new(0.0, -0.205, 0.230)), Vec3::new(0.300, 0.130, 0.030), 0.012, shell);
    for x in [-0.085_f32, 0.0, 0.085] {
        push_block(v, plss * at(Vec3::new(x, -0.205, 0.258)), Vec3::new(0.050, 0.090, 0.008), 0.003, dark);
    }
    // Waist tether reel & sample pouch
    push_block(v, at(Vec3::new(0.150, 0.955, 0.120)) * Mat4::from_rotation_y(0.55), Vec3::new(0.105, 0.130, 0.055), 0.014, joint);
    push_tube(v, &[(Vec3::new(-0.150, 0.985, 0.115), 0.036), (Vec3::new(-0.170, 0.985, 0.165), 0.036)], 10, |_| dark);

    for p in v.iter_mut() {
        p.pos[1] += EVA_ASTRONAUT_FEET_Y;
    }
    bake_mesh_cavity_ao(v);
    verts
}

// ============================================================================
// 8. Static Baked Vertex Cavity AO (CPU once per cached mesh, 0 ms at runtime)
// ============================================================================

/// Median-split bounding volume hierarchy over the mesh's own triangles.
struct Bvh {
    /// `(min, max, first, count)`; inner nodes have `count == 0` and children at `first`, `first + 1`.
    nodes: Vec<(Vec3, Vec3, u32, u32)>,
    /// Triangles as `(v0, edge1, edge2)` in leaf order.
    tris: Vec<[Vec3; 3]>,
}

impl Bvh {
    fn build(mut tris: Vec<[Vec3; 3]>) -> Self {
        let mut nodes = vec![(Vec3::ZERO, Vec3::ZERO, 0, tris.len() as u32)];
        let mut next = 0;
        while next < nodes.len() {
            let (_, _, first, count) = nodes[next];
            let span = &mut tris[first as usize..(first + count) as usize];
            let (lo, hi) = span.iter().flatten().fold((Vec3::MAX, Vec3::MIN), |(lo, hi), &p| (lo.min(p), hi.max(p)));
            let (mut link, mut leaf) = (first, count);
            if count > 4 {
                let d = hi - lo;
                let axis = if d.x >= d.y && d.x >= d.z { 0 } else if d.y >= d.z { 1 } else { 2 };
                let key = |t: &[Vec3; 3]| t[0][axis] + t[1][axis] + t[2][axis];
                let mid = count / 2;
                span.select_nth_unstable_by(mid as usize, |a, b| key(a).total_cmp(&key(b)));
                (link, leaf) = (nodes.len() as u32, 0);
                nodes.push((Vec3::ZERO, Vec3::ZERO, first, mid));
                nodes.push((Vec3::ZERO, Vec3::ZERO, first + mid, count - mid));
            }
            nodes[next] = (lo, hi, link, leaf);
            next += 1;
        }
        for t in &mut tris {
            *t = [t[0], t[1] - t[0], t[2] - t[0]];
        }
        Self { nodes, tris }
    }

    /// Visit every triangle in leaves whose box passes `hit`.
    #[inline]
    fn visit(&self, mut hit: impl FnMut(Vec3, Vec3) -> bool, mut leaf: impl FnMut(&[Vec3; 3])) {
        let mut stack = [0u32; 48];
        let mut top = 1;
        while top > 0 {
            top -= 1;
            let (lo, hi, first, count) = self.nodes[stack[top] as usize];
            if !hit(lo, hi) {
                continue;
            }
            if count > 0 {
                self.tris[first as usize..(first + count) as usize].iter().for_each(&mut leaf);
            } else {
                stack[top] = first;
                stack[top + 1] = first + 1;
                top += 2;
            }
        }
    }

    /// Does any geometry within `reach` of `p` rise above the tangent plane `(p, n)`?
    fn overhung(&self, p: Vec3, n: Vec3, reach: f32) -> bool {
        let found = std::cell::Cell::new(false);
        self.visit(
            |lo, hi| !found.get() && (p.clamp(lo, hi) - p).length_squared() < reach * reach,
            |&[q, e1, e2]| {
                let h = (q - p).dot(n);
                found.set(found.get() || h.max(h + e1.dot(n)).max(h + e2.dot(n)) > 0.0);
            },
        );
        found.get()
    }

    /// Closest two-sided hit `(distance, from behind)` within `reach` (Moller-Trumbore).
    fn raycast(&self, o: Vec3, dir: Vec3, reach: f32) -> Option<(f32, bool)> {
        let inv_dir = dir.recip();
        let best = std::cell::Cell::new((reach, false));
        self.visit(
            |lo, hi| {
                let (a, b) = ((lo - o) * inv_dir, (hi - o) * inv_dir);
                a.min(b).max_element().max(0.0) <= a.max(b).min_element().min(best.get().0)
            },
            |&[q, e1, e2]| {
                let h = dir.cross(e2);
                let det = e1.dot(h);
                let inv = 1.0 / det;
                let s = o - q;
                let u = s.dot(h) * inv;
                let c = s.cross(e1);
                let w = dir.dot(c) * inv;
                let t = e2.dot(c) * inv;
                if u >= 0.0 && w >= 0.0 && u + w <= 1.0 && t > 0.0 && t < best.get().0 {
                    best.set((t, det < 0.0));
                }
            },
        );
        (best.get().0 < reach).then(|| best.get())
    }
}

/// Bake short-range ambient occlusion into `color.rgb` (`x0.55..=1.0`), leaving the packed
/// `(material, emissive)` in `color[3]` untouched.
///
/// Every distinct `(position, normal)` fires a deterministic cosine-weighted hemisphere of short rays
/// against the mesh's own triangles, so convex skins stay clean while flange roots, orthogrid pockets,
/// pipe stand-offs, window recesses and engine powerheads darken. Self-lit lamps and nozzle bores are
/// left untouched.
pub fn bake_mesh_cavity_ao(verts: &mut [MeshVertex]) {
    const RAYS: usize = 32;
    const FLOOR: f32 = 0.55;
    /// Visibility given to vertices buried inside another solid, so they do not smear black streaks
    /// across the visible part of the triangles they belong to.
    const BURIED: f32 = 0.70;

    let tris: Vec<[Vec3; 3]> = verts.as_chunks::<3>().0.iter().map(|t| [0, 1, 2].map(|k| Vec3::from_array(t[k].pos))).collect();
    if tris.is_empty() {
        return;
    }
    let bvh = Bvh::build(tris);
    let (lo, hi, ..) = bvh.nodes[0];
    let reach = ((hi - lo).length() * 0.13).clamp(0.05, 0.42);

    // Deterministic cosine-weighted Fibonacci hemisphere (z = normal)
    let dirs: [Vec3; RAYS] = std::array::from_fn(|i| {
        let u = (i as f32 + 0.5) / RAYS as f32;
        (Vec2::from_angle(i as f32 * 2.399_963) * u.sqrt()).extend((1.0 - u).sqrt())
    });
    let visibility = |p: Vec3, n: Vec3| -> f32 {
        let origin = p + n * (reach * 0.012).max(0.0012);
        if !bvh.overhung(origin, n, reach) {
            return 1.0;
        }
        let (tu, tv) = n.any_orthonormal_pair();
        let (mut occluded, mut buried) = (0.0_f32, 0_usize);
        for d in &dirs {
            if let Some((t, behind)) = bvh.raycast(origin, tu * d.x + tv * d.y + n * d.z, reach) {
                occluded += 1.0 - (t / reach) * (t / reach);
                buried += usize::from(behind);
            }
        }
        if buried * 2 > RAYS { BURIED } else { 1.0 - occluded / RAYS as f32 }
    };

    // Weld identical corners, then split the distinct samples across a few short-lived threads
    let mut index: HashMap<[i32; 6], u32> = HashMap::with_capacity(verts.len() / 2);
    let mut samples: Vec<(Vec3, Vec3, f32)> = Vec::with_capacity(verts.len() / 2);
    let slots: Vec<u32> = verts
        .iter()
        .map(|v| {
            let (p, n) = (Vec3::from_array(v.pos), Vec3::from_array(v.normal));
            let (kp, kn) = ((p * 5000.0).round().as_ivec3(), (n * 32.0).round().as_ivec3());
            *index.entry([kp.x, kp.y, kp.z, kn.x, kn.y, kn.z]).or_insert_with(|| {
                samples.push((p, n, 1.0));
                samples.len() as u32 - 1
            })
        })
        .collect();
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get().clamp(1, 6));
    let chunk = samples.len().div_ceil(threads);
    std::thread::scope(|scope| {
        for part in samples.chunks_mut(chunk) {
            let visibility = &visibility;
            scope.spawn(move || part.iter_mut().for_each(|(p, n, out)| *out = visibility(*p, *n)));
        }
    });

    for (v, &slot) in verts.iter_mut().zip(&slots) {
        let (mat, _) = unpack_mat_alpha(v.color[3]);
        if mat == MAT_EMISSIVE_LAMP || mat == MAT_NOZZLE_INNER {
            continue;
        }
        let k = FLOOR + (1.0 - FLOOR) * samples[slot as usize].2.clamp(0.0, 1.0).powf(1.25);
        for c in &mut v.color[..3] {
            *c *= k;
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

    /// Triangle count plus shared sanity checks: finite data, unit normals, outward CCW winding that
    /// agrees with the shading normal, and no leftover `MAT_LEGACY` vertices.
    fn check_mesh(name: &str, verts: &[MeshVertex]) -> (usize, BTreeSet<u8>) {
        assert_eq!(verts.len() % 3, 0, "Non-triangle count for {name}");
        let mut mats = BTreeSet::new();
        for t in verts.as_chunks::<3>().0 {
            let p = [0, 1, 2].map(|k| Vec3::from_array(t[k].pos));
            let face = (p[1] - p[0]).cross(p[2] - p[0]).normalize_or_zero();
            for v in t {
                assert!(v.pos.iter().chain(&v.color).all(|x| x.is_finite()), "Non-finite vertex in {name}");
                let n = Vec3::from_array(v.normal);
                assert!((n.length() - 1.0).abs() < 1e-3, "Non-unit normal {n} in {name}");
                assert!(face == Vec3::ZERO || face.dot(n) > 0.0, "Inverted winding in {name} at {p:?} (n = {n})");
                let (mat, em) = unpack_mat_alpha(v.color[3]);
                assert!((1..=MAT_NOZZLE_INNER).contains(&mat), "Invalid material {mat} in {name}");
                assert!((0.0..=1.0).contains(&em), "Invalid emissive {em} in {name}");
                mats.insert(mat);
            }
            let [a, b, c] = [0, 1, 2].map(|k| unpack_mat_alpha(t[k].color[3]).0);
            assert!(a == b && b == c, "Triangle in {name} mixes materials (sawtooth artefact)");
        }
        (verts.len() / 3, mats)
    }

    fn extents(verts: &[MeshVertex]) -> (Vec3, Vec3) {
        verts.iter().map(|v| Vec3::from_array(v.pos)).fold((Vec3::MAX, Vec3::MIN), |(lo, hi), p| (lo.min(p), hi.max(p)))
    }

    #[test]
    fn all_parts_are_sculpted_within_budget_with_valid_materials() {
        let catalog = test_catalog();
        let mut by_cat: BTreeMap<PartCategory, (usize, usize, usize, usize)> = BTreeMap::new();
        let mut all_mats: BTreeSet<u8> = BTreeSet::new();

        for def in catalog.parts.values().filter(|d| d.mesh.is_none()) {
            let mesh = build_part_mesh_local(def);
            let (tris, mats) = check_mesh(&def.id, &mesh.vertices);
            assert!((300..=MAX_PART_TRIS).contains(&tris), "Part {} tri count {tris} outside budget", def.id);

            let hh = def.dimensions.height as f32 * 0.5 + 1e-3;
            let (lo, hi) = extents(&mesh.vertices);
            let is_hero_tank = def.category == PartCategory::Tank;
            let is_liquid_engine = def.category == PartCategory::Engine && mats.contains(&MAT_NOZZLE_INNER);
            if is_hero_tank || is_liquid_engine || def.id.starts_with("pod_") {
                assert!(tris >= 1_200, "Hero part {} too coarse: {tris}", def.id);
            }
            if is_hero_tank || def.category == PartCategory::Engine {
                assert!(lo.y >= -hh && hi.y <= hh, "{} pokes through its stack planes: {lo} {hi}", def.id);
                assert!(mats.contains(&MAT_GOLD_FOIL) || def.id.starts_with("srb"), "{} lost its COPV / MLI foil", def.id);
            }
            if def.category == PartCategory::Engine && def.id != "eng_ion_hall" {
                assert!(mats.contains(&MAT_NOZZLE_METAL) && mats.contains(&MAT_NOZZLE_INNER), "{} bell", def.id);
            }
            if def.id.starts_with("pod_") {
                assert!(mats.contains(&MAT_SOLAR_GLASS) && mats.contains(&MAT_ALUMINUM), "{} viewports", def.id);
            }
            if def.id == "heat_shield_125" {
                assert!(mats.contains(&MAT_HEATSHIELD) && mats.contains(&MAT_STAINLESS));
            }
            if def.is_science() {
                assert!([MAT_SOLAR_GLASS, MAT_GOLD_FOIL, MAT_ALUMINUM].iter().all(|m| mats.contains(m)));
            }
            all_mats.extend(mats);

            let e = by_cat.entry(def.category).or_insert((0, usize::MAX, 0, 0));
            *e = (e.0 + 1, e.1.min(tris), e.2.max(tris), e.3 + tris);
        }

        eprintln!("=== Part Mesh Triangle Stats by Category ===");
        let (mut parts, mut total) = (0, 0);
        for (cat, (count, min, max, sum)) in &by_cat {
            eprintln!("  {:<10} count={count:2}  min={min:4}  avg={:4}  max={max:4}", format!("{cat:?}"), sum / count);
            parts += count;
            total += sum;
        }
        eprintln!("  TOTAL      count={parts:2}  avg={:4} tris/part", total / parts);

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
            assert!(all_mats.contains(&required), "Material class {required} was never emitted by any part!");
        }
    }

    #[test]
    fn cavity_ao_darkens_crevices_only_and_preserves_material_alpha() {
        let white = mt([1.0, 1.0, 1.0], MAT_WHITE_PAINT);

        // A lone convex sphere has no crevices at all
        let mut ball = Vec::new();
        push_sphere(&mut ball, Vec3::ZERO, 0.5, 16, 10, white);
        bake_mesh_cavity_ao(&mut ball);
        assert!(ball.iter().all(|v| v.color == white), "Convex surface must stay unoccluded");

        // A post standing on a plate: the plate at its root and the wall just above darken, the rest stays
        // clean. (The post's own y = 0 ring is coplanar with the plate, so it is not a useful probe.)
        let mut post = Vec::new();
        Lathe::start(0.12, 0.0).to(0.12, 0.08, white).to(0.12, 0.6, white).to(0.0, 0.6, white).turn(&mut post, Mat4::IDENTITY, 16);
        Lathe::start(1.0, 0.0).to(0.4, 0.0, white).to(0.14, 0.0, white).turn(&mut post, Mat4::IDENTITY, 16);
        let before = post.clone();
        bake_mesh_cavity_ao(&mut post);
        let mean = |keep: &dyn Fn(Vec3, f32) -> bool| {
            let pick = |v: &&MeshVertex| keep(Vec3::from_array(v.pos), Vec2::new(v.pos[0], v.pos[2]).length());
            let c: Vec<f32> = post.iter().filter(pick).map(|v| v.color[0]).collect();
            assert!(!c.is_empty(), "probe selected no vertices");
            c.iter().sum::<f32>() / c.len() as f32
        };
        let rim = mean(&|p, r| p.y == 0.0 && r > 0.9);
        let root = mean(&|p, r| p.y == 0.0 && (0.13..0.2).contains(&r));
        let wall = mean(&|p, _| p.y > 0.05 && p.y < 0.1);
        let top = mean(&|p, _| p.y > 0.5);
        assert!(root < 0.88 && wall < 0.93 && rim > 0.97 && top > 0.97, "root {root} wall {wall} rim {rim} top {top}");

        for (a, b) in before.iter().zip(&post) {
            assert_eq!(a.color[3].to_bits(), b.color[3].to_bits(), "Packed material alpha must be untouched");
            assert!((0.55 - 1e-5..=1.0 + 1e-5).contains(&b.color[0]), "AO {} out of range", b.color[0]);
        }

        // Deterministic regardless of thread scheduling
        let mut again = before;
        bake_mesh_cavity_ao(&mut again);
        assert!(again.iter().zip(&post).all(|(a, b)| a.color == b.color));
        bake_mesh_cavity_ao(&mut []);
    }

    #[test]
    fn eva_astronaut_is_a_complete_human_scale_suit() {
        let verts = build_eva_astronaut_mesh();
        let (tris, mats) = check_mesh(EVA_ASTRONAUT_MESH_ID, &verts);
        eprintln!("EVA astronaut: {tris} tris");
        assert!((2_000..=4_200).contains(&tris), "EVA tri count {tris}");
        for m in [MAT_GOLD_FOIL, MAT_THERMAL_BLANKET, MAT_WHITE_PAINT, MAT_ALUMINUM, MAT_EMISSIVE_LAMP, MAT_NOZZLE_METAL] {
            assert!(mats.contains(&m), "EVA suit missing material {m}");
        }
        let (lo, hi) = extents(&verts);
        assert!((lo.y - EVA_ASTRONAUT_FEET_Y).abs() < 2e-3, "Soles at {} instead of FEET_Y", lo.y);
        assert!((1.80..1.95).contains(&(hi.y - lo.y)), "Suit height {}", hi.y - lo.y);
        assert!((0.8..1.1).contains(&(hi.x - lo.x)), "Suit width {}", hi.x - lo.x);

        // The polished visor (gold, cells == 1) looks along +Z from head height
        let visor: Vec<&MeshVertex> = verts.iter().filter(|v| v.color[3] == mt_cells(KAPTON, MAT_GOLD_FOIL, 1)[3]).collect();
        assert!(!visor.is_empty());
        assert!(visor.iter().all(|v| v.pos[1] > 0.5 && v.pos[2] > 0.0));
        const { assert!(EVA_ASTRONAUT_MESH_REV >= 0x5CA7_0000) };
    }

    #[test]
    fn scaled_tanks_are_resculpted_cached_and_keep_hardware_proportions() {
        let catalog = test_catalog();
        let def = catalog.part("tank_methalox_med").expect("tank");
        let rev = 0xA2_u64;

        // Unit scale shares the regular cache entry; equal quantized scales share one mesh
        let base = get_or_build_part_mesh(def, rev);
        assert!(Arc::ptr_eq(&base, &get_or_build_scaled_part_mesh(def, rev, 1.0, 1.0)));
        let wide = get_or_build_scaled_part_mesh(def, rev, 1.6, 0.5);
        assert!(Arc::ptr_eq(&wide, &get_or_build_scaled_part_mesh(def, rev, 1.601, 0.499)));
        assert!(!Arc::ptr_eq(&wide, &get_or_build_scaled_part_mesh(def, rev + 1, 1.6, 0.5)));

        let h = def.dimensions.height as f32;
        let height = |m: &CachedPartMesh| {
            let (lo, hi) = extents(&m.vertices);
            hi.y - lo.y
        };
        assert!((height(&base) - h).abs() < 2e-3);
        assert!((height(&wide) - h * 0.5).abs() < 2e-3);

        // Every corner of the resize envelope (and junk input, clamped) stays valid and in budget
        for (r, hs) in [(0.5, 0.4), (0.5, 3.0), (2.0, 0.4), (2.0, 3.0), (9.0, -4.0), (f32::NAN, 1.3)] {
            let m = get_or_build_scaled_part_mesh(def, rev, r, hs);
            let (tris, _) = check_mesh("scaled tank", &m.vertices);
            assert!((1_200..=MAX_PART_TRIS).contains(&tris), "scale {r}x{hs}: {tris} tris");
            let want = h * if hs.is_finite() { hs.clamp(0.4, 3.0) } else { 1.0 };
            assert!((height(&m) - want).abs() < 2e-3, "scale {r}x{hs}: height {}", height(&m));
        }

        // The ceiling holds for every catalog part, not just this tank, across the whole envelope
        for d in catalog.parts.values().filter(|d| d.mesh.is_none()) {
            for (r, hs) in [(0.5, 0.4), (0.5, 3.0), (2.0, 0.4), (2.0, 3.0)] {
                let (tris, _) = check_mesh(&d.id, &get_or_build_scaled_part_mesh(d, rev, r, hs).vertices);
                assert!(tris <= MAX_PART_TRIS, "{} at {r}x{hs}: {tris} tris", d.id);
            }
        }

        // Stretching a tank 3x must not stretch its feedline: radial envelope stays identical
        let tall = get_or_build_scaled_part_mesh(def, rev, 1.0, 3.0);
        let ((_, a), (_, b)) = (extents(&base.vertices), extents(&tall.vertices));
        assert!((a.x - b.x).abs() < 1e-3 && (a.z - b.z).abs() < 2e-2, "{a} vs {b}");

        assert_eq!(scaled_part_mesh_key("tank", 1.0, 1.0), "tank");
        assert_eq!(scaled_part_mesh_key("tank", 1.25, 0.8), "tank@r125h080");
    }
}
