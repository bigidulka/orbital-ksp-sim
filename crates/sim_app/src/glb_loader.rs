//! Pure-Rust, zero-dependency binary glTF 2.0 (`.glb`) mesh loader & minimal exporter.
//!
//! Implements glTF 2.0 spec §4.4 binary container parsing (12-byte header + JSON/BIN chunks),
//! a compact recursive-descent RFC 8259 JSON parser, node transform hierarchy evaluation,
//! interleaved/strided accessor decoding (`POSITION`, optional `NORMAL`, optional `COLOR_0`,
//! optional `indices` in `u8`/`u16`/`u32`), automatic flat face normal calculation when `NORMAL`
//! is omitted, and `baseColorFactor` / `emissiveFactor` material extraction into [`MeshVertex`].

use crate::scene::MeshVertex;
use glam::{Mat3, Mat4, Quat, Vec3};
use std::collections::HashMap;
use std::fs;
use std::path::Path;

const GLB_MAGIC: u32 = 0x4654_6C67; // "glTF"
const GLB_VERSION: u32 = 2;
const CHUNK_TYPE_JSON: u32 = 0x4E4F_534A; // "JSON"
const CHUNK_TYPE_BIN: u32 = 0x004E_4942; // "BIN\0"

const COMP_BYTE: u32 = 5120;
const COMP_UNSIGNED_BYTE: u32 = 5121;
const COMP_SHORT: u32 = 5122;
const COMP_UNSIGNED_SHORT: u32 = 5123;
const COMP_UNSIGNED_INT: u32 = 5125;
const COMP_FLOAT: u32 = 5126;

const MODE_TRIANGLES: u32 = 4;
const MODE_TRIANGLE_STRIP: u32 = 5;
const MODE_TRIANGLE_FAN: u32 = 6;

const MAX_JSON_DEPTH: usize = 64;
const MAX_NODE_DEPTH: usize = 64;

/// Load a binary glTF 2.0 (`.glb`) file from disk into ready-to-render [`MeshVertex`] triangles.
pub fn load_glb_file(
    path: &Path,
    fallback_color: [f32; 3],
    scale: f32,
) -> Result<Vec<MeshVertex>, String> {
    let bytes = fs::read(path)
        .map_err(|err| format!("Failed to read GLB file '{}': {err}", path.display()))?;
    load_glb_bytes(&bytes, fallback_color, scale)
}

/// Parse binary glTF 2.0 (`.glb`) bytes into ready-to-render [`MeshVertex`] triangles.
///
/// - Parses the 12-byte GLB header + JSON and BIN chunks (validating all bounds safely).
/// - Evaluates scene/node transforms when present, or walks `meshes[*].primitives[*]` directly.
/// - Reads `POSITION` (`VEC3 f32`), optional `NORMAL` (`VEC3 f32`, auto-computing flat face
///   normals if omitted), optional `COLOR_0` (`VEC3`/`VEC4` in `f32`/`u8`/`u16`), material
///   `pbrMetallicRoughness.baseColorFactor` (falling back to `fallback_color`), and optional
///   `indices` (`u8`/`u16`/`u32`) or non-indexed triangle streams.
/// - Respects `bufferView.byteOffset`, `bufferView.byteStride`, `accessor.byteOffset`, and `count`.
pub fn load_glb_bytes(
    bytes: &[u8],
    fallback_color: [f32; 3],
    scale: f32,
) -> Result<Vec<MeshVertex>, String> {
    if !scale.is_finite() || scale.abs() < 1e-9 {
        return Err("GLB scale must be finite and non-zero".to_string());
    }
    if bytes.len() < 12 {
        return Err(format!(
            "GLB buffer too short for 12-byte header ({} bytes)",
            bytes.len()
        ));
    }

    let magic = read_u32_le(bytes, 0)?;
    if magic != GLB_MAGIC {
        return Err(format!(
            "Invalid GLB magic: expected 0x{GLB_MAGIC:08X} (\"glTF\"), got 0x{magic:08X}"
        ));
    }

    let version = read_u32_le(bytes, 4)?;
    if version != GLB_VERSION {
        return Err(format!(
            "Unsupported GLB version {version} (only glTF 2.0 is supported)"
        ));
    }

    let total_length = read_u32_le(bytes, 8)? as usize;
    if total_length < 12 || total_length > bytes.len() {
        return Err(format!(
            "Invalid GLB length {total_length} for buffer of {} bytes",
            bytes.len()
        ));
    }

    let mut json_chunk: Option<&[u8]> = None;
    let mut bin_chunk: Option<&[u8]> = None;
    let mut offset = 12usize;

    while offset < total_length {
        let header_end = offset
            .checked_add(8)
            .ok_or_else(|| "GLB chunk offset overflow".to_string())?;
        if header_end > total_length {
            return Err(format!(
                "Truncated GLB chunk header at offset {offset} (total {total_length})"
            ));
        }

        let chunk_len = read_u32_le(bytes, offset)? as usize;
        let chunk_type = read_u32_le(bytes, offset + 4)?;
        let data_end = header_end
            .checked_add(chunk_len)
            .ok_or_else(|| "GLB chunk length overflow".to_string())?;
        if data_end > total_length {
            return Err(format!(
                "Truncated GLB chunk payload at offset {offset}: need {chunk_len} bytes, have {}",
                total_length - header_end
            ));
        }

        let payload = &bytes[header_end..data_end];
        match chunk_type {
            CHUNK_TYPE_JSON => {
                if json_chunk.is_some() {
                    return Err("Duplicate GLB JSON chunk".to_string());
                }
                json_chunk = Some(payload);
            }
            CHUNK_TYPE_BIN if bin_chunk.is_none() => {
                bin_chunk = Some(payload);
            }
            _ => {
                // Ignore unknown extension chunk types per glTF 2.0 spec §4.4.3.
            }
        }
        offset = data_end;
    }

    let json_bytes = json_chunk.ok_or_else(|| "GLB is missing required JSON chunk".to_string())?;
    let json_str = std::str::from_utf8(json_bytes)
        .map_err(|err| format!("GLB JSON chunk is not valid UTF-8: {err}"))?
        .trim_end_matches([' ', '\0']);
    let root = JsonParser::new(json_str).parse()?;

    let bin = bin_chunk.unwrap_or(&[]);
    let doc = GltfDoc::parse(&root, bin)?;

    let mut out = Vec::new();
    let mesh_instances = doc.collect_mesh_instances();
    if mesh_instances.is_empty() {
        return Err("GLB contains no meshes".to_string());
    }

    for (mesh_idx, world_mat) in mesh_instances {
        doc.emit_mesh(mesh_idx, world_mat, scale, fallback_color, &mut out)?;
    }

    if out.is_empty() {
        return Err("GLB meshes produced zero triangle vertices".to_string());
    }

    Ok(out)
}

/// Construct a valid minimal glTF 2.0 `.glb` binary from positions, optional normals, optional
/// `u16` triangle indices, and a material `baseColorFactor`.
///
/// - If `normals` is empty, the `NORMAL` attribute is omitted from the primitive (useful for
///   testing auto-computed face normals or compact exports).
/// - If `indices` is empty, the mesh is exported as non-indexed triangles.
#[allow(dead_code)]
pub fn build_minimal_glb_bytes(
    positions: &[[f32; 3]],
    normals: &[[f32; 3]],
    indices: &[u16],
    base_color: [f32; 4],
) -> Vec<u8> {
    let has_normals = !normals.is_empty() && normals.len() == positions.len();
    let has_indices = !indices.is_empty();

    let (mut p_min, mut p_max) = if let Some(&first) = positions.first() {
        (first, first)
    } else {
        ([0.0; 3], [0.0; 3])
    };
    for p in positions {
        for axis in 0..3 {
            p_min[axis] = p_min[axis].min(p[axis]);
            p_max[axis] = p_max[axis].max(p[axis]);
        }
    }

    // Build BIN chunk with 4-byte aligned sections
    let mut bin = Vec::new();
    let pos_offset = bin.len();
    for p in positions {
        for &c in p {
            bin.extend_from_slice(&c.to_le_bytes());
        }
    }
    let pos_len = bin.len() - pos_offset;

    let mut norm_offset = 0usize;
    let mut norm_len = 0usize;
    if has_normals {
        pad_to_4(&mut bin, 0x00);
        norm_offset = bin.len();
        for n in normals {
            for &c in n {
                bin.extend_from_slice(&c.to_le_bytes());
            }
        }
        norm_len = bin.len() - norm_offset;
    }

    let mut idx_offset = 0usize;
    let mut idx_len = 0usize;
    if has_indices {
        pad_to_4(&mut bin, 0x00);
        idx_offset = bin.len();
        for &idx in indices {
            bin.extend_from_slice(&idx.to_le_bytes());
        }
        idx_len = bin.len() - idx_offset;
    }

    let bin_raw_len = bin.len();
    pad_to_4(&mut bin, 0x00);

    // Build bufferViews and accessors JSON entries
    let mut buffer_views = Vec::new();
    let mut accessors = Vec::new();
    let mut attrs = Vec::new();

    let pos_idx = accessors.len();
    buffer_views.push(format!(
        r#"{{"buffer":0,"byteOffset":{pos_offset},"byteLength":{pos_len}}}"#
    ));
    accessors.push(format!(
        r#"{{"bufferView":{pos_idx},"componentType":{COMP_FLOAT},"count":{},"type":"VEC3","min":[{},{},{}],"max":[{},{},{}]}}"#,
        positions.len(),
        fmt_f32(p_min[0]),
        fmt_f32(p_min[1]),
        fmt_f32(p_min[2]),
        fmt_f32(p_max[0]),
        fmt_f32(p_max[1]),
        fmt_f32(p_max[2]),
    ));
    attrs.push(format!(r#""POSITION":{pos_idx}"#));

    if has_normals {
        let norm_idx = accessors.len();
        buffer_views.push(format!(
            r#"{{"buffer":0,"byteOffset":{norm_offset},"byteLength":{norm_len}}}"#
        ));
        accessors.push(format!(
            r#"{{"bufferView":{norm_idx},"componentType":{COMP_FLOAT},"count":{},"type":"VEC3"}}"#,
            normals.len()
        ));
        attrs.push(format!(r#""NORMAL":{norm_idx}"#));
    }

    let indices_field = if has_indices {
        let ind_idx = accessors.len();
        buffer_views.push(format!(
            r#"{{"buffer":0,"byteOffset":{idx_offset},"byteLength":{idx_len}}}"#
        ));
        accessors.push(format!(
            r#"{{"bufferView":{ind_idx},"componentType":{COMP_UNSIGNED_SHORT},"count":{},"type":"SCALAR"}}"#,
            indices.len()
        ));
        format!(r#","indices":{ind_idx}"#)
    } else {
        String::new()
    };

    let json = format!(
        r#"{{"asset":{{"version":"2.0"}},"scene":0,"scenes":[{{"nodes":[0]}}],"nodes":[{{"mesh":0}}],"materials":[{{"pbrMetallicRoughness":{{"baseColorFactor":[{},{},{},{}]}}}}],"meshes":[{{"primitives":[{{"attributes":{{{}}}{indices_field},"material":0,"mode":{MODE_TRIANGLES}}}]}}],"bufferViews":[{}],"accessors":[{}],"buffers":[{{"byteLength":{bin_raw_len}}}]}}"#,
        fmt_f32(base_color[0]),
        fmt_f32(base_color[1]),
        fmt_f32(base_color[2]),
        fmt_f32(base_color[3]),
        attrs.join(","),
        buffer_views.join(","),
        accessors.join(","),
    );

    let mut json_bytes = json.into_bytes();
    pad_to_4(&mut json_bytes, b' ');

    let total_length = 12 + 8 + json_bytes.len() + 8 + bin.len();
    let mut out = Vec::with_capacity(total_length);
    out.extend_from_slice(&GLB_MAGIC.to_le_bytes());
    out.extend_from_slice(&GLB_VERSION.to_le_bytes());
    out.extend_from_slice(&(total_length as u32).to_le_bytes());

    out.extend_from_slice(&(json_bytes.len() as u32).to_le_bytes());
    out.extend_from_slice(&CHUNK_TYPE_JSON.to_le_bytes());
    out.extend_from_slice(&json_bytes);

    out.extend_from_slice(&(bin.len() as u32).to_le_bytes());
    out.extend_from_slice(&CHUNK_TYPE_BIN.to_le_bytes());
    out.extend_from_slice(&bin);

    out
}

#[allow(dead_code)]
fn pad_to_4(buf: &mut Vec<u8>, pad_byte: u8) {
    while !buf.len().is_multiple_of(4) {
        buf.push(pad_byte);
    }
}

#[allow(dead_code)]
fn fmt_f32(v: f32) -> String {
    if v.is_finite() {
        format!("{v}")
    } else {
        "0.0".to_string()
    }
}

// ============================================================================
// glTF 2.0 Document Model & Accessor Decoding
// ============================================================================

struct BufferView {
    buffer: usize,
    byte_offset: usize,
    byte_length: usize,
    byte_stride: Option<usize>,
}

struct Accessor {
    buffer_view: Option<usize>,
    byte_offset: usize,
    component_type: u32,
    count: usize,
    value_type: String,
}

struct MaterialDef {
    base_color: Option<[f32; 3]>,
    emissive_weight: f32,
}

struct PrimitiveDef {
    position: usize,
    normal: Option<usize>,
    color_0: Option<usize>,
    indices: Option<usize>,
    material: Option<usize>,
    mode: u32,
}

struct MeshDef {
    primitives: Vec<PrimitiveDef>,
}

struct NodeDef {
    mesh: Option<usize>,
    children: Vec<usize>,
    local_mat: Mat4,
}

struct GltfDoc<'a> {
    bin: &'a [u8],
    buffer_views: Vec<BufferView>,
    accessors: Vec<Accessor>,
    materials: Vec<MaterialDef>,
    meshes: Vec<MeshDef>,
    nodes: Vec<NodeDef>,
    scene_roots: Vec<usize>,
}

impl<'a> GltfDoc<'a> {
    fn parse(root: &JsonValue, bin: &'a [u8]) -> Result<Self, String> {
        let mut buffer_views = Vec::new();
        if let Some(arr) = root.get("bufferViews").and_then(JsonValue::as_array) {
            for (i, item) in arr.iter().enumerate() {
                let buffer = item
                    .get("buffer")
                    .and_then(JsonValue::as_usize)
                    .ok_or_else(|| format!("bufferViews[{i}] missing 'buffer'"))?;
                let byte_offset = item
                    .get("byteOffset")
                    .and_then(JsonValue::as_usize)
                    .unwrap_or(0);
                let byte_length = item
                    .get("byteLength")
                    .and_then(JsonValue::as_usize)
                    .ok_or_else(|| format!("bufferViews[{i}] missing 'byteLength'"))?;
                let byte_stride = item.get("byteStride").and_then(JsonValue::as_usize);
                buffer_views.push(BufferView {
                    buffer,
                    byte_offset,
                    byte_length,
                    byte_stride,
                });
            }
        }

        let mut accessors = Vec::new();
        if let Some(arr) = root.get("accessors").and_then(JsonValue::as_array) {
            for (i, item) in arr.iter().enumerate() {
                let buffer_view = item.get("bufferView").and_then(JsonValue::as_usize);
                let byte_offset = item
                    .get("byteOffset")
                    .and_then(JsonValue::as_usize)
                    .unwrap_or(0);
                let component_type = item
                    .get("componentType")
                    .and_then(JsonValue::as_u32)
                    .ok_or_else(|| format!("accessors[{i}] missing 'componentType'"))?;
                let count = item
                    .get("count")
                    .and_then(JsonValue::as_usize)
                    .ok_or_else(|| format!("accessors[{i}] missing 'count'"))?;
                let value_type = item
                    .get("type")
                    .and_then(JsonValue::as_str)
                    .ok_or_else(|| format!("accessors[{i}] missing 'type'"))?
                    .to_string();
                accessors.push(Accessor {
                    buffer_view,
                    byte_offset,
                    component_type,
                    count,
                    value_type,
                });
            }
        }

        let mut materials = Vec::new();
        if let Some(arr) = root.get("materials").and_then(JsonValue::as_array) {
            for item in arr {
                let base_color = item
                    .get("pbrMetallicRoughness")
                    .and_then(|pbr| pbr.get("baseColorFactor"))
                    .and_then(JsonValue::as_array)
                    .and_then(|c| {
                        if c.len() >= 3 {
                            Some([
                                c[0].as_f64()? as f32,
                                c[1].as_f64()? as f32,
                                c[2].as_f64()? as f32,
                            ])
                        } else {
                            None
                        }
                    });
                let emissive_weight = item
                    .get("emissiveFactor")
                    .and_then(JsonValue::as_array)
                    .and_then(|e| {
                        if e.len() >= 3 {
                            let r = e[0].as_f64()? as f32;
                            let g = e[1].as_f64()? as f32;
                            let b = e[2].as_f64()? as f32;
                            Some(r.max(g).max(b).clamp(0.0, 1.0))
                        } else {
                            None
                        }
                    })
                    .unwrap_or(0.0);
                materials.push(MaterialDef {
                    base_color,
                    emissive_weight,
                });
            }
        }

        let mut meshes = Vec::new();
        if let Some(arr) = root.get("meshes").and_then(JsonValue::as_array) {
            for (mi, item) in arr.iter().enumerate() {
                let mut primitives = Vec::new();
                if let Some(prims) = item.get("primitives").and_then(JsonValue::as_array) {
                    for (pi, prim) in prims.iter().enumerate() {
                        let attrs = prim.get("attributes").ok_or_else(|| {
                            format!("meshes[{mi}].primitives[{pi}] missing 'attributes'")
                        })?;
                        let position = attrs
                            .get("POSITION")
                            .and_then(JsonValue::as_usize)
                            .ok_or_else(|| {
                                format!("meshes[{mi}].primitives[{pi}] missing 'POSITION'")
                            })?;
                        let normal = attrs.get("NORMAL").and_then(JsonValue::as_usize);
                        let color_0 = attrs.get("COLOR_0").and_then(JsonValue::as_usize);
                        let indices = prim.get("indices").and_then(JsonValue::as_usize);
                        let material = prim.get("material").and_then(JsonValue::as_usize);
                        let mode = prim
                            .get("mode")
                            .and_then(JsonValue::as_u32)
                            .unwrap_or(MODE_TRIANGLES);
                        primitives.push(PrimitiveDef {
                            position,
                            normal,
                            color_0,
                            indices,
                            material,
                            mode,
                        });
                    }
                }
                meshes.push(MeshDef { primitives });
            }
        }

        let mut nodes = Vec::new();
        if let Some(arr) = root.get("nodes").and_then(JsonValue::as_array) {
            for item in arr {
                let mesh = item.get("mesh").and_then(JsonValue::as_usize);
                let children = item
                    .get("children")
                    .and_then(JsonValue::as_array)
                    .map(|c| c.iter().filter_map(JsonValue::as_usize).collect())
                    .unwrap_or_default();
                let local_mat = parse_node_matrix(item);
                nodes.push(NodeDef {
                    mesh,
                    children,
                    local_mat,
                });
            }
        }

        let mut scene_roots = Vec::new();
        if let Some(scenes) = root.get("scenes").and_then(JsonValue::as_array) {
            let active_scene = root.get("scene").and_then(JsonValue::as_usize).unwrap_or(0);
            if let Some(scene) = scenes.get(active_scene).or_else(|| scenes.first()) {
                if let Some(root_nodes) = scene.get("nodes").and_then(JsonValue::as_array) {
                    scene_roots.extend(root_nodes.iter().filter_map(JsonValue::as_usize));
                }
            }
        }

        Ok(Self {
            bin,
            buffer_views,
            accessors,
            materials,
            meshes,
            nodes,
            scene_roots,
        })
    }

    fn collect_mesh_instances(&self) -> Vec<(usize, Mat4)> {
        let mut instances = Vec::new();

        if !self.nodes.is_empty() {
            let roots: Vec<usize> = if !self.scene_roots.is_empty() {
                self.scene_roots.clone()
            } else {
                let mut has_parent = vec![false; self.nodes.len()];
                for node in &self.nodes {
                    for &child in &node.children {
                        if child < has_parent.len() {
                            has_parent[child] = true;
                        }
                    }
                }
                (0..self.nodes.len()).filter(|&i| !has_parent[i]).collect()
            };

            for root_idx in roots {
                self.walk_node(root_idx, Mat4::IDENTITY, 0, &mut instances);
            }
        }

        // Fall back to direct mesh walk if no nodes reference any meshes.
        if instances.is_empty() {
            for mesh_idx in 0..self.meshes.len() {
                instances.push((mesh_idx, Mat4::IDENTITY));
            }
        }

        instances
    }

    fn walk_node(
        &self,
        node_idx: usize,
        parent_mat: Mat4,
        depth: usize,
        out: &mut Vec<(usize, Mat4)>,
    ) {
        if depth >= MAX_NODE_DEPTH {
            return;
        }
        let Some(node) = self.nodes.get(node_idx) else {
            return;
        };
        let world_mat = parent_mat * node.local_mat;
        if let Some(mesh_idx) = node.mesh {
            out.push((mesh_idx, world_mat));
        }
        for &child_idx in &node.children {
            self.walk_node(child_idx, world_mat, depth + 1, out);
        }
    }

    fn emit_mesh(
        &self,
        mesh_idx: usize,
        world_mat: Mat4,
        scale: f32,
        fallback_color: [f32; 3],
        out: &mut Vec<MeshVertex>,
    ) -> Result<(), String> {
        let mesh = self
            .meshes
            .get(mesh_idx)
            .ok_or_else(|| format!("Mesh index {mesh_idx} out of bounds"))?;

        let mat3 = Mat3::from_mat4(world_mat);
        let det = mat3.determinant();
        let normal_mat = if det.abs() > 1e-8 {
            mat3.inverse().transpose()
        } else {
            mat3
        };
        let flip_winding = (det * scale.signum()) < 0.0;

        for prim in &mesh.primitives {
            if !matches!(
                prim.mode,
                MODE_TRIANGLES | MODE_TRIANGLE_STRIP | MODE_TRIANGLE_FAN
            ) {
                continue;
            }

            let raw_positions = self.read_vec3_f32(prim.position)?;
            let positions: Vec<Vec3> = raw_positions
                .into_iter()
                .map(|p| world_mat.transform_point3(p) * scale)
                .collect();

            let normals: Option<Vec<Vec3>> = if let Some(norm_acc) = prim.normal {
                let raw_normals = self.read_vec3_f32(norm_acc)?;
                if raw_normals.len() != positions.len() {
                    return Err(format!(
                        "NORMAL count ({}) does not match POSITION count ({})",
                        raw_normals.len(),
                        positions.len()
                    ));
                }
                let sign = if scale < 0.0 { -1.0 } else { 1.0 };
                Some(
                    raw_normals
                        .into_iter()
                        .map(|n| (normal_mat * (n * sign)).normalize_or(Vec3::Y))
                        .collect(),
                )
            } else {
                None
            };

            let vertex_colors: Option<Vec<[f32; 3]>> = if let Some(col_acc) = prim.color_0 {
                let cols = self.read_color_rgb(col_acc)?;
                if cols.len() != positions.len() {
                    return Err(format!(
                        "COLOR_0 count ({}) does not match POSITION count ({})",
                        cols.len(),
                        positions.len()
                    ));
                }
                Some(cols)
            } else {
                None
            };

            let mat_def = prim.material.and_then(|idx| self.materials.get(idx));
            let emissive_w = mat_def.map(|m| m.emissive_weight).unwrap_or(0.0);
            let mat_base_color = mat_def.and_then(|m| m.base_color);

            let raw_indices: Vec<usize> = if let Some(idx_acc) = prim.indices {
                self.read_indices(idx_acc)?
            } else {
                (0..positions.len()).collect()
            };

            for &idx in &raw_indices {
                if idx >= positions.len() {
                    return Err(format!(
                        "Vertex index {idx} out of bounds for {} positions",
                        positions.len()
                    ));
                }
            }

            let triangles = triangulate_indices(&raw_indices, prim.mode);
            out.reserve(triangles.len() * 3);

            for [i0, mut i1, mut i2] in triangles {
                if flip_winding {
                    std::mem::swap(&mut i1, &mut i2);
                }
                let p0 = positions[i0];
                let p1 = positions[i1];
                let p2 = positions[i2];

                let flat_n = (p1 - p0).cross(p2 - p0).normalize_or(Vec3::Y);
                let tri_idx = [i0, i1, i2];
                let tri_pos = [p0, p1, p2];

                for k in 0..3 {
                    let vi = tri_idx[k];
                    let n = normals
                        .as_ref()
                        .map(|ns| ns[vi])
                        .unwrap_or(flat_n);
                    let rgb = match (&vertex_colors, mat_base_color) {
                        (Some(vc), Some(mc)) => [
                            (vc[vi][0] * mc[0]).clamp(0.0, 1.0),
                            (vc[vi][1] * mc[1]).clamp(0.0, 1.0),
                            (vc[vi][2] * mc[2]).clamp(0.0, 1.0),
                        ],
                        (Some(vc), None) => [
                            vc[vi][0].clamp(0.0, 1.0),
                            vc[vi][1].clamp(0.0, 1.0),
                            vc[vi][2].clamp(0.0, 1.0),
                        ],
                        (None, Some(mc)) => [
                            mc[0].clamp(0.0, 1.0),
                            mc[1].clamp(0.0, 1.0),
                            mc[2].clamp(0.0, 1.0),
                        ],
                        (None, None) => [
                            fallback_color[0].clamp(0.0, 1.0),
                            fallback_color[1].clamp(0.0, 1.0),
                            fallback_color[2].clamp(0.0, 1.0),
                        ],
                    };
                    out.push(MeshVertex {
                        pos: tri_pos[k].to_array(),
                        normal: n.to_array(),
                        color: [rgb[0], rgb[1], rgb[2], emissive_w],
                    });
                }
            }
        }

        Ok(())
    }

    fn accessor_slice(&self, acc_idx: usize, elem_size: usize) -> Result<(&[u8], usize, usize), String> {
        let acc = self
            .accessors
            .get(acc_idx)
            .ok_or_else(|| format!("Accessor index {acc_idx} out of bounds"))?;
        let bv_idx = acc
            .buffer_view
            .ok_or_else(|| format!("Accessor {acc_idx} has no bufferView"))?;
        let bv = self
            .buffer_views
            .get(bv_idx)
            .ok_or_else(|| format!("BufferView index {bv_idx} out of bounds"))?;
        if bv.buffer != 0 {
            return Err(format!(
                "GLB bufferView {bv_idx} references external buffer {} (expected 0)",
                bv.buffer
            ));
        }

        let bv_end = bv
            .byte_offset
            .checked_add(bv.byte_length)
            .ok_or_else(|| format!("BufferView {bv_idx} offset overflow"))?;
        if bv_end > self.bin.len() {
            return Err(format!(
                "BufferView {bv_idx} out of bounds (end {bv_end} > BIN length {})",
                self.bin.len()
            ));
        }

        let stride = bv.byte_stride.unwrap_or(elem_size);
        if stride < elem_size {
            return Err(format!(
                "BufferView {bv_idx} byteStride {stride} smaller than element size {elem_size}"
            ));
        }

        if acc.count > 0 {
            let last_span = (acc.count - 1)
                .checked_mul(stride)
                .and_then(|s| s.checked_add(elem_size))
                .and_then(|s| s.checked_add(acc.byte_offset))
                .ok_or_else(|| format!("Accessor {acc_idx} byte range overflow"))?;
            if last_span > bv.byte_length {
                return Err(format!(
                    "Accessor {acc_idx} exceeds bufferView {bv_idx} length ({last_span} > {})",
                    bv.byte_length
                ));
            }
        }

        let start = bv.byte_offset + acc.byte_offset;
        Ok((&self.bin[start..bv_end], stride, acc.count))
    }

    fn read_vec3_f32(&self, acc_idx: usize) -> Result<Vec<Vec3>, String> {
        let acc = self
            .accessors
            .get(acc_idx)
            .ok_or_else(|| format!("Accessor {acc_idx} out of bounds"))?;
        if acc.component_type != COMP_FLOAT || acc.value_type != "VEC3" {
            return Err(format!(
                "Expected VEC3 f32 accessor at {acc_idx}, got {} ({})",
                acc.value_type, acc.component_type
            ));
        }
        let (data, stride, count) = self.accessor_slice(acc_idx, 12)?;
        let mut out = Vec::with_capacity(count);
        for i in 0..count {
            let base = i * stride;
            let x = read_f32_le(data, base)?;
            let y = read_f32_le(data, base + 4)?;
            let z = read_f32_le(data, base + 8)?;
            if !(x.is_finite() && y.is_finite() && z.is_finite()) {
                return Err(format!("Non-finite VEC3 value in accessor {acc_idx} at item {i}"));
            }
            out.push(Vec3::new(x, y, z));
        }
        Ok(out)
    }

    fn read_color_rgb(&self, acc_idx: usize) -> Result<Vec<[f32; 3]>, String> {
        let acc = self
            .accessors
            .get(acc_idx)
            .ok_or_else(|| format!("Accessor {acc_idx} out of bounds"))?;
        let comps: usize = match acc.value_type.as_str() {
            "VEC3" => 3,
            "VEC4" => 4,
            other => {
                return Err(format!(
                    "Unsupported COLOR_0 accessor type '{other}' (expected VEC3 or VEC4)"
                ));
            }
        };
        let comp_size: usize = match acc.component_type {
            COMP_FLOAT => 4,
            COMP_UNSIGNED_BYTE => 1,
            COMP_UNSIGNED_SHORT => 2,
            other => {
                return Err(format!(
                    "Unsupported COLOR_0 componentType {other} (expected f32/u8/u16)"
                ));
            }
        };
        let (data, stride, count) = self.accessor_slice(acc_idx, comps * comp_size)?;
        let mut out = Vec::with_capacity(count);
        for i in 0..count {
            let base = i * stride;
            let rgb = match acc.component_type {
                COMP_FLOAT => [
                    read_f32_le(data, base)?,
                    read_f32_le(data, base + 4)?,
                    read_f32_le(data, base + 8)?,
                ],
                COMP_UNSIGNED_BYTE => [
                    data[base] as f32 / 255.0,
                    data[base + 1] as f32 / 255.0,
                    data[base + 2] as f32 / 255.0,
                ],
                COMP_UNSIGNED_SHORT => [
                    read_u16_le(data, base)? as f32 / 65535.0,
                    read_u16_le(data, base + 2)? as f32 / 65535.0,
                    read_u16_le(data, base + 4)? as f32 / 65535.0,
                ],
                _ => unreachable!(),
            };
            out.push(rgb);
        }
        Ok(out)
    }

    fn read_indices(&self, acc_idx: usize) -> Result<Vec<usize>, String> {
        let acc = self
            .accessors
            .get(acc_idx)
            .ok_or_else(|| format!("Indices accessor {acc_idx} out of bounds"))?;
        if acc.value_type != "SCALAR" {
            return Err(format!(
                "Indices accessor {acc_idx} must be SCALAR, got '{}'",
                acc.value_type
            ));
        }
        let elem_size = match acc.component_type {
            COMP_UNSIGNED_BYTE | COMP_BYTE => 1,
            COMP_UNSIGNED_SHORT | COMP_SHORT => 2,
            COMP_UNSIGNED_INT => 4,
            other => {
                return Err(format!(
                    "Unsupported indices componentType {other} (expected u8/u16/u32)"
                ));
            }
        };
        let (data, stride, count) = self.accessor_slice(acc_idx, elem_size)?;
        let mut out = Vec::with_capacity(count);
        for i in 0..count {
            let base = i * stride;
            let idx = match acc.component_type {
                COMP_UNSIGNED_BYTE => data[base] as usize,
                COMP_UNSIGNED_SHORT => read_u16_le(data, base)? as usize,
                COMP_UNSIGNED_INT => read_u32_le(data, base)? as usize,
                other => {
                    return Err(format!(
                        "Unsupported signed indices componentType {other}"
                    ));
                }
            };
            out.push(idx);
        }
        Ok(out)
    }
}

fn parse_node_matrix(node: &JsonValue) -> Mat4 {
    if let Some(m) = node.get("matrix").and_then(JsonValue::as_array) {
        if m.len() == 16 {
            let mut cols = [0.0f32; 16];
            let mut ok = true;
            for (i, v) in m.iter().enumerate() {
                if let Some(f) = v.as_f64() {
                    cols[i] = f as f32;
                } else {
                    ok = false;
                    break;
                }
            }
            if ok {
                return Mat4::from_cols_array(&cols);
            }
        }
    }

    let t = node
        .get("translation")
        .and_then(JsonValue::as_array)
        .filter(|a| a.len() >= 3)
        .and_then(|a| Some(Vec3::new(a[0].as_f64()? as f32, a[1].as_f64()? as f32, a[2].as_f64()? as f32)))
        .unwrap_or(Vec3::ZERO);

    let r = node
        .get("rotation")
        .and_then(JsonValue::as_array)
        .filter(|a| a.len() >= 4)
        .and_then(|a| {
            Some(
                Quat::from_xyzw(
                    a[0].as_f64()? as f32,
                    a[1].as_f64()? as f32,
                    a[2].as_f64()? as f32,
                    a[3].as_f64()? as f32,
                )
                .normalize(),
            )
        })
        .unwrap_or(Quat::IDENTITY);

    let s = node
        .get("scale")
        .and_then(JsonValue::as_array)
        .filter(|a| a.len() >= 3)
        .and_then(|a| Some(Vec3::new(a[0].as_f64()? as f32, a[1].as_f64()? as f32, a[2].as_f64()? as f32)))
        .unwrap_or(Vec3::ONE);

    Mat4::from_scale_rotation_translation(s, r, t)
}

fn triangulate_indices(indices: &[usize], mode: u32) -> Vec<[usize; 3]> {
    let mut tris = Vec::new();
    match mode {
        MODE_TRIANGLES => {
            for &tri in indices.as_chunks::<3>().0 {
                tris.push(tri);
            }
        }
        MODE_TRIANGLE_STRIP if indices.len() >= 3 => {
            for i in 0..(indices.len() - 2) {
                if i % 2 == 0 {
                    tris.push([indices[i], indices[i + 1], indices[i + 2]]);
                } else {
                    tris.push([indices[i + 1], indices[i], indices[i + 2]]);
                }
            }
        }
        MODE_TRIANGLE_FAN if indices.len() >= 3 => {
            for i in 1..(indices.len() - 1) {
                tris.push([indices[0], indices[i], indices[i + 1]]);
            }
        }
        _ => {}
    }
    tris
}

#[inline]
fn read_u16_le(buf: &[u8], offset: usize) -> Result<u16, String> {
    let end = offset
        .checked_add(2)
        .ok_or_else(|| "u16 read offset overflow".to_string())?;
    let slice = buf
        .get(offset..end)
        .ok_or_else(|| format!("Unexpected EOF reading u16 at offset {offset}"))?;
    Ok(u16::from_le_bytes([slice[0], slice[1]]))
}

#[inline]
fn read_u32_le(buf: &[u8], offset: usize) -> Result<u32, String> {
    let end = offset
        .checked_add(4)
        .ok_or_else(|| "u32 read offset overflow".to_string())?;
    let slice = buf
        .get(offset..end)
        .ok_or_else(|| format!("Unexpected EOF reading u32 at offset {offset}"))?;
    Ok(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

#[inline]
fn read_f32_le(buf: &[u8], offset: usize) -> Result<f32, String> {
    Ok(f32::from_bits(read_u32_le(buf, offset)?))
}

// ============================================================================
// Self-Contained Recursive-Descent JSON Parser (Zero External Crates)
// ============================================================================

#[derive(Debug, Clone)]
enum JsonValue {
    Null,
    #[allow(dead_code)]
    Bool(bool),
    Number(f64),
    Str(String),
    Array(Vec<JsonValue>),
    Object(HashMap<String, JsonValue>),
}

impl JsonValue {
    fn get(&self, key: &str) -> Option<&JsonValue> {
        match self {
            JsonValue::Object(map) => map.get(key),
            _ => None,
        }
    }

    fn as_array(&self) -> Option<&[JsonValue]> {
        match self {
            JsonValue::Array(arr) => Some(arr),
            _ => None,
        }
    }

    fn as_str(&self) -> Option<&str> {
        match self {
            JsonValue::Str(s) => Some(s),
            _ => None,
        }
    }

    fn as_f64(&self) -> Option<f64> {
        match self {
            JsonValue::Number(n) if n.is_finite() => Some(*n),
            _ => None,
        }
    }

    fn as_usize(&self) -> Option<usize> {
        let n = self.as_f64()?;
        if n >= 0.0 && n.fract() == 0.0 && n <= usize::MAX as f64 {
            Some(n as usize)
        } else {
            None
        }
    }

    fn as_u32(&self) -> Option<u32> {
        let n = self.as_f64()?;
        if n >= 0.0 && n.fract() == 0.0 && n <= u32::MAX as f64 {
            Some(n as u32)
        } else {
            None
        }
    }
}

struct JsonParser<'a> {
    src: &'a [u8],
    pos: usize,
}

impl<'a> JsonParser<'a> {
    fn new(input: &'a str) -> Self {
        Self {
            src: input.as_bytes(),
            pos: 0,
        }
    }

    fn parse(mut self) -> Result<JsonValue, String> {
        let val = self.parse_value(0)?;
        self.skip_ws();
        if self.pos != self.src.len() {
            return Err(format!("Unexpected trailing JSON data at byte {}", self.pos));
        }
        Ok(val)
    }

    fn skip_ws(&mut self) {
        while let Some(&b) = self.src.get(self.pos) {
            if matches!(b, b' ' | b'\t' | b'\r' | b'\n') {
                self.pos += 1;
            } else {
                break;
            }
        }
    }

    fn peek(&self) -> Option<u8> {
        self.src.get(self.pos).copied()
    }

    fn parse_value(&mut self, depth: usize) -> Result<JsonValue, String> {
        if depth > MAX_JSON_DEPTH {
            return Err("JSON nesting depth limit exceeded".to_string());
        }
        self.skip_ws();
        let b = self
            .peek()
            .ok_or_else(|| "Unexpected end of JSON input".to_string())?;
        match b {
            b'{' => self.parse_object(depth + 1),
            b'[' => self.parse_array(depth + 1),
            b'"' => self.parse_string().map(JsonValue::Str),
            b't' => self.consume_literal(b"true", JsonValue::Bool(true)),
            b'f' => self.consume_literal(b"false", JsonValue::Bool(false)),
            b'n' => self.consume_literal(b"null", JsonValue::Null),
            b'-' | b'0'..=b'9' => self.parse_number(),
            other => Err(format!(
                "Unexpected JSON byte 0x{other:02X} at offset {}",
                self.pos
            )),
        }
    }

    fn consume_literal(&mut self, lit: &[u8], val: JsonValue) -> Result<JsonValue, String> {
        if self.src.get(self.pos..self.pos + lit.len()) == Some(lit) {
            self.pos += lit.len();
            Ok(val)
        } else {
            Err(format!("Invalid JSON literal at offset {}", self.pos))
        }
    }

    fn parse_object(&mut self, depth: usize) -> Result<JsonValue, String> {
        self.pos += 1; // '{'
        self.skip_ws();
        let mut map = HashMap::new();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(JsonValue::Object(map));
        }
        loop {
            self.skip_ws();
            if self.peek() != Some(b'"') {
                return Err(format!("Expected JSON object key string at offset {}", self.pos));
            }
            let key = self.parse_string()?;
            self.skip_ws();
            if self.peek() != Some(b':') {
                return Err(format!("Expected ':' after object key at offset {}", self.pos));
            }
            self.pos += 1;
            let val = self.parse_value(depth)?;
            map.insert(key, val);
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(JsonValue::Object(map));
                }
                _ => return Err(format!("Expected ',' or '}}' in JSON object at offset {}", self.pos)),
            }
        }
    }

    fn parse_array(&mut self, depth: usize) -> Result<JsonValue, String> {
        self.pos += 1; // '['
        self.skip_ws();
        let mut arr = Vec::new();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(JsonValue::Array(arr));
        }
        loop {
            arr.push(self.parse_value(depth)?);
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    return Ok(JsonValue::Array(arr));
                }
                _ => return Err(format!("Expected ',' or ']' in JSON array at offset {}", self.pos)),
            }
        }
    }

    fn parse_string(&mut self) -> Result<String, String> {
        self.pos += 1; // '"'
        let mut out = String::new();
        while let Some(&b) = self.src.get(self.pos) {
            self.pos += 1;
            match b {
                b'"' => return Ok(out),
                b'\\' => {
                    let esc = *self
                        .src
                        .get(self.pos)
                        .ok_or_else(|| "Unterminated JSON escape sequence".to_string())?;
                    self.pos += 1;
                    match esc {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'b' => out.push('\u{0008}'),
                        b'f' => out.push('\u{000C}'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'u' => {
                            let code = self.parse_hex4()?;
                            if (0xD800..=0xDBFF).contains(&code) {
                                // UTF-16 surrogate pair
                                if self.src.get(self.pos..self.pos + 2) != Some(b"\\u") {
                                    return Err("Invalid UTF-16 surrogate pair in JSON".to_string());
                                }
                                self.pos += 2;
                                let low = self.parse_hex4()?;
                                if !(0xDC00..=0xDFFF).contains(&low) {
                                    return Err("Invalid low surrogate in JSON".to_string());
                                }
                                let cp = 0x10000
                                    + (((code as u32 - 0xD800) << 10) | (low as u32 - 0xDC00));
                                let ch = char::from_u32(cp)
                                    .ok_or_else(|| "Invalid Unicode scalar in JSON".to_string())?;
                                out.push(ch);
                            } else {
                                let ch = char::from_u32(code as u32)
                                    .ok_or_else(|| "Invalid \\uXXXX codepoint in JSON".to_string())?;
                                out.push(ch);
                            }
                        }
                        other => {
                            return Err(format!("Invalid JSON escape '\\{}'", other as char));
                        }
                    }
                }
                c if c < 0x20 => {
                    return Err(format!("Unescaped control byte 0x{c:02X} in JSON string"));
                }
                c if c < 0x80 => out.push(c as char),
                _ => {
                    // Valid UTF-8 multi-byte sequence (already verified UTF-8 input)
                    let start = self.pos - 1;
                    let rest = std::str::from_utf8(&self.src[start..])
                        .map_err(|_| "Invalid UTF-8 inside JSON string".to_string())?;
                    let ch = rest
                        .chars()
                        .next()
                        .ok_or_else(|| "Unexpected EOF in UTF-8 char".to_string())?;
                    out.push(ch);
                    self.pos = start + ch.len_utf8();
                }
            }
        }
        Err("Unterminated JSON string".to_string())
    }

    fn parse_hex4(&mut self) -> Result<u16, String> {
        let slice = self
            .src
            .get(self.pos..self.pos + 4)
            .ok_or_else(|| "Truncated \\uXXXX escape in JSON".to_string())?;
        self.pos += 4;
        let s = std::str::from_utf8(slice)
            .map_err(|_| "Non-ASCII hex digits in \\uXXXX escape".to_string())?;
        u16::from_str_radix(s, 16)
            .map_err(|_| format!("Invalid hex escape '\\u{s}' in JSON"))
    }

    fn parse_number(&mut self) -> Result<JsonValue, String> {
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        let int_start = self.pos;
        while matches!(self.peek(), Some(b'0'..=b'9')) {
            self.pos += 1;
        }
        if self.pos == int_start {
            return Err(format!("Invalid JSON number at offset {start}"));
        }
        if self.peek() == Some(b'.') {
            self.pos += 1;
            let frac_start = self.pos;
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
            if self.pos == frac_start {
                return Err(format!("Invalid JSON decimal fraction at offset {start}"));
            }
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            self.pos += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            let exp_start = self.pos;
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
            if self.pos == exp_start {
                return Err(format!("Invalid JSON exponent at offset {start}"));
            }
        }
        let s = std::str::from_utf8(&self.src[start..self.pos])
            .map_err(|_| "Invalid UTF-8 in JSON number".to_string())?;
        let num = s
            .parse::<f64>()
            .map_err(|err| format!("Failed to parse JSON number '{s}': {err}"))?;
        if !num.is_finite() {
            return Err(format!("Non-finite JSON number '{s}'"));
        }
        Ok(JsonValue::Number(num))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_minimal_glb_preserves_geometry_normals_and_material_color() {
        let positions = [
            [0.0_f32, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
        ];
        let normals = [
            [0.0_f32, 0.0, 1.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, 1.0],
        ];
        let indices = [0_u16, 1, 2, 0, 2, 3];
        let base_color = [0.85_f32, 0.35, 0.15, 1.0];

        let glb = build_minimal_glb_bytes(&positions, &normals, &indices, base_color);
        let verts = load_glb_bytes(&glb, [0.1, 0.2, 0.3], 2.0).expect("valid minimal GLB");

        assert_eq!(verts.len(), 6, "2 indexed triangles -> 6 MeshVertex items");
        // Verify scale = 2.0 applied to positions
        assert!((verts[1].pos[0] - 2.0).abs() < 1e-6);
        assert!((verts[2].pos[0] - 2.0).abs() < 1e-6);
        assert!((verts[2].pos[1] - 2.0).abs() < 1e-6);
        // Verify normals preserved
        for v in &verts {
            assert!((v.normal[0]).abs() < 1e-6);
            assert!((v.normal[1]).abs() < 1e-6);
            assert!((v.normal[2] - 1.0).abs() < 1e-6);
            // Verify material baseColorFactor used instead of fallback_color
            assert!((v.color[0] - base_color[0]).abs() < 1e-5);
            assert!((v.color[1] - base_color[1]).abs() < 1e-5);
            assert!((v.color[2] - base_color[2]).abs() < 1e-5);
            assert_eq!(v.color[3], 0.0, "standard lit material has emissive=0.0");
        }
    }

    #[test]
    fn omitted_normals_are_auto_computed_from_triangle_faces() {
        // Right-handed triangle lying in the XZ plane with +Y upward winding:
        // (0,0,0) -> (0,0,1) -> (1,0,0) has (p1-p0)x(p2-p0) = (0,0,1)x(1,0,0) = (0,1,0)
        let positions = [
            [0.0_f32, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0],
        ];
        let glb = build_minimal_glb_bytes(&positions, &[], &[], [0.5, 0.6, 0.7, 1.0]);
        let verts = load_glb_bytes(&glb, [1.0, 1.0, 1.0], 1.0)
            .expect("GLB without NORMAL or indices should load cleanly");

        assert_eq!(verts.len(), 3);
        for v in &verts {
            let n = Vec3::from_array(v.normal);
            assert!(
                (n.length() - 1.0).abs() < 1e-5,
                "auto-computed normal must be unit length, got {n:?}"
            );
            assert!(
                (n - Vec3::Y).length() < 1e-5,
                "expected +Y face normal, got {n:?}"
            );
        }
    }

    #[test]
    fn corrupt_magic_and_truncated_buffers_return_err_without_panic() {
        // 1. Completely empty & short header
        assert!(load_glb_bytes(&[], [1.0; 3], 1.0).is_err());
        assert!(load_glb_bytes(&[0u8; 8], [1.0; 3], 1.0).is_err());

        // 2. Corrupt magic
        let mut valid = build_minimal_glb_bytes(
            &[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            &[],
            &[0, 1, 2],
            [0.7, 0.7, 0.7, 1.0],
        );
        let mut bad_magic = valid.clone();
        bad_magic[0] = b'X';
        assert!(load_glb_bytes(&bad_magic, [1.0; 3], 1.0).is_err());

        // 3. Truncated at various lengths (header, JSON chunk, BIN chunk)
        for cut in [12, 18, valid.len() / 2, valid.len() - 4, valid.len() - 1] {
            assert!(
                load_glb_bytes(&valid[..cut], [1.0; 3], 1.0).is_err(),
                "truncated GLB of length {cut} must return Err"
            );
        }

        // 4. Unsupported version (v1)
        valid[4] = 1;
        assert!(load_glb_bytes(&valid, [1.0; 3], 1.0).is_err());
    }
}
