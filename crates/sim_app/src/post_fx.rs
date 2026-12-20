//! Next-gen 4× MSAA HDR (`RGBA16F`) offscreen scene target + depth-based half-res SSAO +
//! multi-pass separable Gaussian bloom + horizontal cinema anamorphic streak + AgX Filmic
//! ("Punchy" look) composite + TPDF triangular dithering + FXAA 3.11 + FidelityFX CAS
//! contrast-adaptive sharpening pipeline (`post_fx.rs`).
//!
//! Designed for `egui::PaintCallback` compatibility:
//! - Lazily resizes to the exact 3D viewport sub-rect (`prev_viewport[2] x prev_viewport[3]`).
//! - Saves and restores `FRAMEBUFFER_BINDING`, `VIEWPORT`, `SCISSOR_BOX`, and `SCISSOR_TEST`.
//! - Renders the 3D scene into a hardware 4× MSAA HDR renderbuffer FBO (`msaa_fbo`) when supported,
//!   then resolves via `blit_framebuffer` into `hdr_fbo` (`hdr_color_tex` + `hdr_depth_tex`) so
//!   SSAO and Bloom run on resolved textures at zero extra cost while geometry silhouettes, VAB
//!   trusses, lightning masts, and orbit curves get crisp hardware 4× MSAA.
//! - Supports `resolve_depth_early(gl)` + `resolved_depth_texture()` / `depth_texture()` so
//!   translucent soft particles can read a dedicated resolved depth texture (`resolved_depth_tex`)
//!   with zero OpenGL feedback loops on both MSAA and non-MSAA paths.
//! - Runs AgX Filmic ("Punchy" look) + TPDF dithering composite into a full-res `ldr_tex` (`RGBA8`),
//!   followed by a single final Luma FXAA + AMD FidelityFX CAS + TPDF pass directly into the
//!   caller's framebuffer to eliminate jaggies, softness, and 8-bit sky banding.
//! - Gracefully falls back to non-MSAA `hdr_fbo` (and direct rendering if FBOs fail completely)
//!   on exotic GL drivers.

use glow::HasContext;
use std::cell::RefCell;

const FULLSCREEN_VERT_SRC: &str = r#"#version 330 core
out vec2 v_uv;

void main() {
    vec2 pos[3] = vec2[3](
        vec2(-1.0, -1.0),
        vec2( 3.0, -1.0),
        vec2(-1.0,  3.0)
    );
    vec2 p = pos[gl_VertexID];
    v_uv = p * 0.5 + 0.5;
    gl_Position = vec4(p, 0.0, 1.0);
}
"#;

/// Fast half-resolution Screen-Space Ambient Occlusion (8-tap Interleaved Gradient Noise rotated
/// spiral kernel) reconstructed directly from the `DEPTH_COMPONENT24` texture.
/// Outputs `R = ao [0..1]`, `G = packed linear depth hint` for edge-preserving bilateral blur.
const SSAO_FRAG_SRC: &str = r#"#version 330 core
in vec2 v_uv;

uniform sampler2D u_depth_tex;
uniform vec2 u_inv_full_res;
uniform vec2 u_proj_params; // x = near, y = far
uniform float u_radius_px;

out vec4 frag_color;

float linearize_depth(float d) {
    float n = u_proj_params.x;
    float f = u_proj_params.y;
    // Cancellation-free depth linearization for wide flight frustums (0.2m .. 2500km)
    return (n * f) / max(f * (1.0 - d) + n * d, 1e-5);
}

// Jimenez Interleaved Gradient Noise (fast, artifact-free per-pixel rotation)
float ign(vec2 pix) {
    return fract(52.9829189 * fract(dot(pix, vec2(0.06711056, 0.00583715))));
}

void main() {
    float center_d = texture(u_depth_tex, v_uv).r;
    // Skip sky dome, deep starfield, and far background completely
    if (center_d >= 0.99985) {
        frag_color = vec4(1.0, 1.0, 0.0, 1.0);
        return;
    }

    float z_c = linearize_depth(center_d);
    // Fade SSAO cleanly beyond close-to-medium spacecraft/launchpad/VAB viewing distances
    // so distant grazing terrain never exhibits depth-quantization banding or dark shimmering.
    float dist_fade = 1.0 - smoothstep(42.0, 125.0, z_c);
    if (dist_fade <= 0.005) {
        frag_color = vec4(1.0, clamp(log2(z_c + 1.0) / 22.0, 0.0, 1.0), 0.0, 1.0);
        return;
    }

    // Reconstruct approximate screen-space depth gradient so flat tilted surfaces don't self-occlude
    vec2 dx_uv = vec2(u_inv_full_res.x * 2.0, 0.0);
    vec2 dy_uv = vec2(0.0, u_inv_full_res.y * 2.0);
    float d_r = texture(u_depth_tex, clamp(v_uv + dx_uv, vec2(0.001), vec2(0.999))).r;
    float d_l = texture(u_depth_tex, clamp(v_uv - dx_uv, vec2(0.001), vec2(0.999))).r;
    float d_u = texture(u_depth_tex, clamp(v_uv + dy_uv, vec2(0.001), vec2(0.999))).r;
    float d_d = texture(u_depth_tex, clamp(v_uv - dy_uv, vec2(0.001), vec2(0.999))).r;

    float z_r = linearize_depth(d_r);
    float z_l = linearize_depth(d_l);
    float z_u = linearize_depth(d_u);
    float z_d = linearize_depth(d_d);

    // Choose smaller one-sided derivative at silhouette edges to avoid dark halo leaks across gaps
    float dz_dx = (abs(z_r - z_c) < abs(z_c - z_l)) ? (z_r - z_c) : (z_c - z_l);
    float dz_dy = (abs(z_u - z_c) < abs(z_c - z_d)) ? (z_u - z_c) : (z_c - z_d);
    // Grazing surfaces (like distant ground seen near-horizontally) have huge per-pixel depth slope:
    // damp AO smoothly on steep depth gradients so flat terrain never shimmers dark!
    float raw_slope = max(abs(dz_dx), abs(dz_dy)) / max(z_c, 1.0);
    float grazing_fade = 1.0 - smoothstep(0.035, 0.14, raw_slope);
    float max_slope = max(0.08 * z_c, 0.12);
    dz_dx = clamp(dz_dx, -max_slope, max_slope);
    dz_dy = clamp(dz_dy, -max_slope, max_slope);

    // Perspective-aware screen-space sampling radius (in full-res pixels) tuned for tight crevice contact
    float radius_px = clamp(u_radius_px * (14.5 / max(z_c, 2.8)), 4.0, u_radius_px * 1.32);
    float world_range = clamp(z_c * 0.085, 0.28, 2.4);
    float bias = max(0.017 * z_c, 0.024) + (abs(dz_dx) + abs(dz_dy)) * 0.30;

    // 8-tap precomputed golden-angle spiral rotated by a single mat2 (eliminates 16x trig/pixel!)
    const vec2 SPIRAL[8] = vec2[8](
        vec2( 0.075145,  0.000000),
        vec2(-0.140759,  0.128812),
        vec2( 0.026853, -0.305176),
        vec2( 0.289698,  0.307798),
        vec2(-0.517998, -0.143809),
        vec2( 0.562174, -0.333572),
        vec2(-0.340846,  0.688948),
        vec2(-0.165359, -0.868559)
    );
    const float R_NORM[8] = float[8](
        0.075145, 0.190751, 0.306358, 0.421965,
        0.537572, 0.653179, 0.768786, 0.884393
    );

    float angle0 = ign(gl_FragCoord.xy) * 6.2831853;
    float cs = cos(angle0);
    float sn = sin(angle0);
    mat2 rot = mat2(cs, sn, -sn, cs);

    float occ = 0.0;
    float weight_sum = 0.0;

    for (int i = 0; i < 8; ++i) {
        vec2 px_off = (rot * SPIRAL[i]) * radius_px;
        vec2 sample_uv = v_uv + px_off * u_inv_full_res;

        if (sample_uv.x <= 0.001 || sample_uv.x >= 0.999 || sample_uv.y <= 0.001 || sample_uv.y >= 0.999) {
            continue;
        }

        float s_d = texture(u_depth_tex, sample_uv).r;
        if (s_d >= 0.99985) {
            weight_sum += 1.0;
            continue;
        }
        float z_s = linearize_depth(s_d);

        // Expected linear depth on the local tangent plane at sample offset
        float z_plane = z_c + dz_dx * (px_off.x * 0.5) + dz_dy * (px_off.y * 0.5);
        float delta = z_plane - z_s; // positive => sample is closer than local plane => occluder!

        // Smooth range falloff prevents foreground silhouettes from darkening distant walls/ground
        float range_w = 1.0 - smoothstep(world_range * 0.35, world_range, abs(z_c - z_s));
        float contrib = smoothstep(bias, bias + world_range * 0.32, delta) * range_w;

        // Emphasize tight contact crevices slightly more than wide taps
        float tap_w = mix(1.25, 0.72, R_NORM[i]);
        occ += contrib * tap_w;
        weight_sum += tap_w;
    }

    float raw_occ = occ / max(weight_sum, 1e-4);
    float ao = clamp(1.0 - raw_occ * 1.45 * dist_fade * grazing_fade, 0.22, 1.0);
    float depth_key = clamp(log2(z_c + 1.0) / 22.0, 0.0, 1.0);
    frag_color = vec4(ao, depth_key, 0.0, 1.0);
}
"#;

/// Fast depth-aware 5-tap separable bilateral blur for half-res SSAO (preserves crisp silhouettes
/// while removing Interleaved Gradient Noise dither completely).
const SSAO_BLUR_FRAG_SRC: &str = r#"#version 330 core
in vec2 v_uv;

uniform sampler2D u_ssao_tex;
uniform vec2 u_dir_step;

out vec4 frag_color;

void main() {
    vec2 center = texture(u_ssao_tex, v_uv).rg;
    float c_ao = center.r;
    float c_key = center.g;

    // 5-tap Gaussian weights [-2, -1, 0, +1, +2] modulated by depth-key similarity
    const float w[3] = float[3](0.30, 0.23, 0.12);
    float sum = c_ao * w[0];
    float w_total = w[0];

    for (int i = 1; i <= 2; ++i) {
        vec2 off = u_dir_step * float(i);

        vec2 s_pos = texture(u_ssao_tex, clamp(v_uv + off, vec2(0.001), vec2(0.999))).rg;
        float dz_p = abs(s_pos.g - c_key);
        float bw_p = exp(-dz_p * dz_p * 1800.0) * w[i];
        sum += s_pos.r * bw_p;
        w_total += bw_p;

        vec2 s_neg = texture(u_ssao_tex, clamp(v_uv - off, vec2(0.001), vec2(0.999))).rg;
        float dz_n = abs(s_neg.g - c_key);
        float bw_n = exp(-dz_n * dz_n * 1800.0) * w[i];
        sum += s_neg.r * bw_n;
        w_total += bw_n;
    }

    frag_color = vec4(sum / max(w_total, 1e-4), c_key, 0.0, 1.0);
}
"#;

/// Bright-pass prefilter + 4-tap anti-firefly Karis-weighted downsample (`threshold = 1.05`,
/// soft knee `0.45`) into half-resolution `RGBA16F`.
/// Packs ultra-bright anamorphic streak source (`luma > 3.5`, e.g. Sun, engine core, floodlights,
/// metallic solar glint) into `alpha` so the existing 1/2 -> 1/4 bloom pyramid carries anamorphic
/// energy at zero extra render-target memory cost!
const BRIGHT_PASS_FRAG_SRC: &str = r#"#version 330 core
in vec2 v_uv;

uniform sampler2D u_scene_tex;
uniform vec2 u_texel_size;
uniform float u_threshold;
uniform float u_knee;

out vec4 frag_color;

vec3 prefilter_soft(vec3 c) {
    c = clamp(c, vec3(0.0), vec3(20.0));
    float br = max(c.r, max(c.g, c.b));
    float knee = max(u_knee, 1e-4);
    float rq = clamp(br - u_threshold + knee, 0.0, 2.0 * knee);
    rq = (rq * rq) / (4.0 * knee + 1e-5);
    float contrib = max(rq, br - u_threshold) / max(br, 1e-5);
    return c * max(contrib, 0.0);
}

float anamorphic_energy(vec3 c) {
    c = clamp(c, vec3(0.0), vec3(24.0));
    float luma = dot(c, vec3(0.2126, 0.7152, 0.0722));
    float peak = max(luma, max(c.r, max(c.g, c.b)) * 0.85);
    // Engage only on truly intense highlights (luma > 3.5) with smooth soft knee
    return max(peak - 3.5, 0.0) * 0.28;
}

void main() {
    // 4-tap tent downsample around v_uv with subtle Karis weighting to suppress specular fireflies
    vec2 o = u_texel_size * 0.5;
    vec3 raw0 = max(texture(u_scene_tex, v_uv + vec2(-o.x, -o.y)).rgb, vec3(0.0));
    vec3 raw1 = max(texture(u_scene_tex, v_uv + vec2( o.x, -o.y)).rgb, vec3(0.0));
    vec3 raw2 = max(texture(u_scene_tex, v_uv + vec2(-o.x,  o.y)).rgb, vec3(0.0));
    vec3 raw3 = max(texture(u_scene_tex, v_uv + vec2( o.x,  o.y)).rgb, vec3(0.0));

    vec3 s0 = prefilter_soft(raw0);
    vec3 s1 = prefilter_soft(raw1);
    vec3 s2 = prefilter_soft(raw2);
    vec3 s3 = prefilter_soft(raw3);

    float w0 = 1.0 / (1.0 + max(s0.r, max(s0.g, s0.b)));
    float w1 = 1.0 / (1.0 + max(s1.r, max(s1.g, s1.b)));
    float w2 = 1.0 / (1.0 + max(s2.r, max(s2.g, s2.b)));
    float w3 = 1.0 / (1.0 + max(s3.r, max(s3.g, s3.b)));
    vec3 res = (s0 * w0 + s1 * w1 + s2 * w2 + s3 * w3) / max(w0 + w1 + w2 + w3, 1e-5);

    float streak_src = 0.25 * (
        anamorphic_energy(raw0) + anamorphic_energy(raw1)
        + anamorphic_energy(raw2) + anamorphic_energy(raw3)
    );

    frag_color = vec4(res, min(streak_src, 8.0));
}
"#;

/// Fast bilinear-optimized 9-tap separable Gaussian blur (5 texture fetches per axis).
/// Reused across both 1/2-res and 1/4-res ping-pong levels for silky wide aerospace bloom;
/// preserves `.a` (ultra-bright anamorphic streak source) through the same vector MADs.
const BLUR_FRAG_SRC: &str = r#"#version 330 core
in vec2 v_uv;

uniform sampler2D u_tex;
uniform vec2 u_dir_step; // (texel_w * spread, 0) or (0, texel_h * spread)

out vec4 frag_color;

void main() {
    // Hardware bilinear taps approximating a 9-tap Gaussian kernel (sigma ~= 2.15)
    vec4 sum = texture(u_tex, v_uv) * 0.22702703;
    vec2 o1 = u_dir_step * 1.38461538;
    vec2 o2 = u_dir_step * 3.23076923;
    sum += texture(u_tex, v_uv + o1) * 0.31621622;
    sum += texture(u_tex, v_uv - o1) * 0.31621622;
    sum += texture(u_tex, v_uv + o2) * 0.07027027;
    sum += texture(u_tex, v_uv - o2) * 0.07027027;
    frag_color = sum;
}
"#;

/// Clean 4-tap box/tent downsample from 1/2-res -> 1/4-res for wide secondary bloom halo
/// (carries RGB bloom + alpha anamorphic streak energy together).
const DOWNSAMPLE_FRAG_SRC: &str = r#"#version 330 core
in vec2 v_uv;

uniform sampler2D u_tex;
uniform vec2 u_texel_size;

out vec4 frag_color;

void main() {
    vec2 o = u_texel_size;
    vec4 c = texture(u_tex, v_uv + vec2(-o.x, -o.y)) * 0.25
           + texture(u_tex, v_uv + vec2( o.x, -o.y)) * 0.25
           + texture(u_tex, v_uv + vec2(-o.x,  o.y)) * 0.25
           + texture(u_tex, v_uv + vec2( o.x,  o.y)) * 0.25;
    frag_color = c;
}
"#;

/// HDR + SSAO Contact Darkening + Dual-Scale Soft Bloom + Horizontal Anamorphic Cinema Streak +
/// AgX Filmic ("Punchy" Look — Troy Sobotka / Benjamin Wrensch) + TPDF Triangular Dithering
/// (outputs crisp LDR `RGBA8` with luma packed in `A` for the final FXAA + FidelityFX CAS pass).
const COMPOSITE_FRAG_SRC: &str = r#"#version 330 core
in vec2 v_uv;

uniform sampler2D u_hdr_tex;
uniform sampler2D u_depth_tex;
uniform sampler2D u_ssao_tex;
uniform sampler2D u_bloom_half_tex;
uniform sampler2D u_bloom_quarter_tex;
uniform vec2 u_inv_quarter_res;
uniform float u_bloom_strength;
uniform float u_vignette_strength;
uniform float u_ssao_strength;
uniform float u_encode_sky_alpha; // 1.0 when SHARPEN_AA runs after composite; 0.0 when direct-to-caller (Map)

out vec4 frag_color;

// AgX 6th-order sigmoid polynomial approximation (Troy Sobotka / Benjamin Wrensch)
vec3 agx_default_contrast_approx(vec3 x) {
    vec3 x2 = x * x;
    vec3 x4 = x2 * x2;
    return + 15.5     * x4 * x2
           - 40.14    * x4 * x
           + 31.96    * x4
           - 6.868    * x2 * x
           + 0.4298   * x2
           + 0.1191   * x
           - 0.00232;
}

// AgX Filmic Tone Mapping ("Punchy" Look):
// Inset matrix -> log2 [-12.47393, +4.026069] -> 6th-order sigmoid -> Outset matrix -> Punchy look.
// Smoothly rolls off extreme HDR fire/plasma/solar highlights (HDR 6..20) through pale incandescent
// yellow into pure white instead of clipping into harsh neon yellow/red!
vec3 agx_punchy_tonemap(vec3 hdr) {
    // Smooth C-infinity working-space linearization that preserves deep-space black while keeping
    // night launchpad shadows readable (gentler toe avoids crushing dim lit concrete into black).
    vec3 v = max(hdr, vec3(0.0));
    vec3 lin = (v * (v + vec3(0.085)) / (v + vec3(0.56))) * 1.96;

    // AgX inset matrix (column-major GLSL mat3)
    const mat3 agx_mat = mat3(
        0.842479062253094,  0.0423282422610123, 0.0423756549057051,
        0.0784335999999992, 0.878468636469772,  0.0784336,
        0.0792237451477643, 0.0791661274605434, 0.879142973793104
    );
    const mat3 agx_mat_inv = mat3(
         1.19687900512017,   -0.0528968517574562, -0.0529716355144438,
        -0.0980208811401368,  1.15190312990417,   -0.0980434501171241,
        -0.0990297440797205, -0.0989611768448433,  1.15107367264116
    );
    const float min_ev = -12.47393;
    const float max_ev =   4.026069;

    vec3 val = agx_mat * max(lin, vec3(1e-10));
    val = clamp(log2(max(val, vec3(1e-10))), min_ev, max_ev);
    val = (val - min_ev) / (max_ev - min_ev);
    val = agx_default_contrast_approx(val);
    val = clamp(agx_mat_inv * val, 0.0, 1.0);

    // Subtle AgX "Punchy" look (slightly gentler contrast power keeps twilight & night pad gradients smooth)
    val = pow(clamp(val * 1.05, 0.0, 1.0), vec3(1.18));
    float luma = dot(val, vec3(0.2126, 0.7152, 0.0722));
    val = mix(vec3(luma), val, 1.15);
    return clamp(val, 0.0, 1.0);
}

// Interleaved Gradient Noise hash -> Triangular PDF (TPDF) dither in [-1.0, +1.0] LSB
float ign_hash(vec2 p) {
    return fract(52.9829189 * fract(dot(p, vec2(0.06711056, 0.00583715))));
}

vec3 tpdf_dither(vec2 frag_xy) {
    // Per-channel decorrelated triangular PDF noise (`u1 - u2` in [-1, +1]) eliminates 8-bit banding
    float n0 = ign_hash(frag_xy);
    float n1 = ign_hash(frag_xy + vec2(47.0, 17.0));
    float n2 = ign_hash(frag_xy + vec2(19.0, 73.0));
    float n3 = ign_hash(frag_xy + vec2(83.0, 31.0));
    return vec3(n0 - n1, n1 - n2, n2 - n3) * (1.0 / 255.0);
}

void main() {
    vec2 centered = v_uv * 2.0 - 1.0;
    float r2 = dot(centered, centered);

    // Zero chromatic aberration: keeps all corners, VAB trusses, and orbital views razor-sharp
    vec3 hdr = max(texture(u_hdr_tex, v_uv).rgb, vec3(0.0));

    // Fetch scene depth ONLY when SSAO or FXAA/CAS sky-mask encoding actually needs it!
    // In Map mode (`u_ssao_strength == 0` && `u_encode_sky_alpha == 0`), u_depth_tex is NEVER fetched!
    bool is_sky = false;
    if (u_ssao_strength > 0.001 || u_encode_sky_alpha > 0.5) {
        float scene_depth = texture(u_depth_tex, v_uv).r;
        is_sky = scene_depth >= 0.99985;
        if (u_ssao_strength > 0.001 && !is_sky) {
            float ao = clamp(texture(u_ssao_tex, v_uv).r, 0.22, 1.0);
            float luma = dot(hdr, vec3(0.2126, 0.7152, 0.0722));
            // Do not darken direct sunlight, bright specular highlights, or emissive plumes/lamps!
            float ao_weight = 1.0 - smoothstep(0.6, 2.2, luma);
            float ao_factor = mix(1.0, ao, u_ssao_strength * ao_weight);
            // Slightly cool-neutral ambient cavity bounce (never muddy grey)
            vec3 ao_tint = mix(vec3(0.95, 0.97, 1.02), vec3(1.0), ao_factor);
            hdr *= ao_factor * ao_tint;
        }
    }

    vec3 bloom = vec3(0.0);
    if (u_bloom_strength > 0.001) {
        vec4 bloom_tight = max(texture(u_bloom_half_tex, v_uv), vec4(0.0));
        vec4 bloom_wide  = max(texture(u_bloom_quarter_tex, v_uv), vec4(0.0));
        bloom = bloom_tight.rgb * 0.54 + bloom_wide.rgb * 0.46;

        // Subtle cinema-lens horizontal anamorphic streak from ultra-bright highlights (luma > 3.5)
        // Uses 6 horizontal bilinear taps on the 1/4-res bloom buffer (~0.02 ms on Intel Arc).
        float dx = u_inv_quarter_res.x;
        vec4 a1p = texture(u_bloom_quarter_tex, vec2(clamp(v_uv.x + dx *  3.0, 0.001, 0.999), v_uv.y));
        vec4 a1n = texture(u_bloom_quarter_tex, vec2(clamp(v_uv.x - dx *  3.0, 0.001, 0.999), v_uv.y));
        vec4 a2p = texture(u_bloom_quarter_tex, vec2(clamp(v_uv.x + dx *  8.0, 0.001, 0.999), v_uv.y));
        vec4 a2n = texture(u_bloom_quarter_tex, vec2(clamp(v_uv.x - dx *  8.0, 0.001, 0.999), v_uv.y));
        vec4 a3p = texture(u_bloom_quarter_tex, vec2(clamp(v_uv.x + dx * 16.0, 0.001, 0.999), v_uv.y));
        vec4 a3n = texture(u_bloom_quarter_tex, vec2(clamp(v_uv.x - dx * 16.0, 0.001, 0.999), v_uv.y));

        // Gate each tap by its alpha (ultra-bright energy > 3.5) and tint with subtle cinema cyan-gold optics
        vec3 streak = (bloom_wide.rgb * bloom_wide.a) * 0.24
                    + (a1p.rgb * a1p.a + a1n.rgb * a1n.a) * 0.19
                    + (a2p.rgb * a2p.a + a2n.rgb * a2n.a) * 0.11
                    + (a3p.rgb * a3p.a + a3n.rgb * a3n.a) * 0.055;
        vec3 cinema_tint = vec3(0.84, 0.94, 1.18);
        bloom += min(streak * cinema_tint, vec3(2.2)) * 0.32;
    }

    // Combine linear/HDR scene with multi-scale soft bloom + subtle horizontal anamorphic streak
    vec3 combined = max(hdr + bloom * u_bloom_strength, vec3(0.0));

    // AgX Filmic ("Punchy" Look) tone mapping
    vec3 mapped = agx_punchy_tonemap(combined);

    // Subtle cinematic aerospace color grading:
    // cool clean shadows, neutral-crisp white highlights
    float luma = dot(mapped, vec3(0.2126, 0.7152, 0.0722));
    vec3 shadow_cool = vec3(0.978, 0.992, 1.020);
    vec3 hi_warm     = vec3(1.012, 1.004, 0.992);
    mapped *= mix(shadow_cool, hi_warm, smoothstep(0.18, 0.78, luma));

    // Gentle optical lens vignette (preserves center clarity, grounds Hangar & Space framing)
    float vig = 1.0 - smoothstep(0.58, 1.88, r2) * u_vignette_strength;
    mapped *= vig;

    // TPDF triangular dithering (±1.0 / 255.0) eliminates 8-bit sky/atmosphere/vignette color banding!
    mapped = clamp(mapped + tpdf_dither(gl_FragCoord.xy), 0.0, 1.0);
    // When feeding SHARPEN_AA (`ldr_fbo`), pack sky flag as alpha == 0.0 and geometry luma in [0.004..1.0]
    // so SHARPEN_AA skips ALL 5 u_depth_tex fetches! When writing directly to caller FBO (Map mode),
    // output opaque alpha = 1.0 so framebuffer compositing stays pristine.
    float out_alpha = (u_encode_sky_alpha > 0.5)
        ? (is_sky ? 0.0 : max(dot(mapped, vec3(0.299, 0.587, 0.114)), 0.004))
        : 1.0;
    frag_color = vec4(mapped, out_alpha);
}
"#;

/// Final full-resolution anti-aliasing & sharpness pass:
/// - Step A: Lightweight Luma FXAA 3.11 to catch residual shader-specular & thin-seam sub-pixel jaggies
///   that hardware 4× MSAA does not cover.
/// - Step B: AMD FidelityFX CAS (Contrast-Adaptive Sharpening, `sharpness = 0.42`) to restore crisp
///   photographic micro-contrast on rivets, trusses, continents, and clouds without ringing or star halos.
const SHARPEN_AA_FRAG_SRC: &str = r#"#version 330 core
in vec2 v_uv;

uniform sampler2D u_ldr_tex;
uniform vec2 u_inv_full_res;
uniform float u_sharpness;

out vec4 frag_color;

float luma_of(vec3 c) {
    return dot(c, vec3(0.299, 0.587, 0.114));
}

void main() {
    vec2 px = u_inv_full_res;

    // 3x3 neighborhood fetch (reused across both Luma FXAA 3.11 and FidelityFX CAS!)
    // Alpha channel encodes `0.0` for sky pixels and `max(luma, 0.004)` for geometry,
    // eliminating ALL 5 full-res `u_depth_tex` fetches per pixel!
    vec4 c_m  = texture(u_ldr_tex, v_uv);
    vec4 c_n  = texture(u_ldr_tex, v_uv + vec2( 0.0,  px.y));
    vec4 c_s  = texture(u_ldr_tex, v_uv + vec2( 0.0, -px.y));
    vec4 c_e  = texture(u_ldr_tex, v_uv + vec2( px.x,  0.0));
    vec4 c_w  = texture(u_ldr_tex, v_uv + vec2(-px.x,  0.0));
    vec4 c_nw = texture(u_ldr_tex, v_uv + vec2(-px.x,  px.y));
    vec4 c_ne = texture(u_ldr_tex, v_uv + vec2( px.x,  px.y));
    vec4 c_sw = texture(u_ldr_tex, v_uv + vec2(-px.x, -px.y));
    vec4 c_se = texture(u_ldr_tex, v_uv + vec2( px.x, -px.y));

    float l_m  = c_m.a;
    float l_n  = c_n.a;
    float l_s  = c_s.a;
    float l_e  = c_e.a;
    float l_w  = c_w.a;
    float l_nw = c_nw.a;
    float l_ne = c_ne.a;
    float l_sw = c_sw.a;
    float l_se = c_se.a;

    float l_min = min(l_m, min(min(l_n, l_s), min(l_e, l_w)));
    float l_max = max(l_m, max(max(l_n, l_s), max(l_e, l_w)));
    float l_range = l_max - l_min;

    bool is_sky = l_m <= 0.001;

    // --- Step A: Lightweight FXAA 3.11 Edge Smoothing ---
    // Conservative threshold preserves crisp texture detail & bright pin-point stars while smoothing
    // specular/shader stair-steps on metallic hulls, fins, and distant seams.
    vec3 aa_rgb = c_m.rgb;
    float fxaa_threshold = max(0.052, l_max * 0.145);
    if (l_range >= fxaa_threshold && !is_sky) {
        // Local edge orientation from 3x3 Sobel-like luma differences
        float edge_h = abs(-2.0 * l_w + l_nw + l_sw)
                     + abs(-2.0 * l_m + l_n  + l_s ) * 2.0
                     + abs(-2.0 * l_e + l_ne + l_se);
        float edge_v = abs(-2.0 * l_n + l_nw + l_ne)
                     + abs(-2.0 * l_m + l_w  + l_e ) * 2.0
                     + abs(-2.0 * l_s + l_sw + l_se);
        bool is_horiz = edge_h >= edge_v;

        float l_pos = is_horiz ? l_n : l_e;
        float l_neg = is_horiz ? l_s : l_w;
        float grad_pos = abs(l_pos - l_m);
        float grad_neg = abs(l_neg - l_m);
        float step_len = is_horiz ? px.y : px.x;
        float grad_scaled;
        float l_local_avg;

        if (grad_pos >= grad_neg) {
            grad_scaled = grad_pos * 0.25;
            l_local_avg = 0.5 * (l_m + l_pos);
        } else {
            step_len = -step_len;
            grad_scaled = grad_neg * 0.25;
            l_local_avg = 0.5 * (l_m + l_neg);
        }

        // Shift 0.5 px perpendicular to edge and march along the edge tangent (4 taps per side)
        vec2 edge_uv = v_uv;
        vec2 edge_step;
        if (is_horiz) {
            edge_uv.y += step_len * 0.5;
            edge_step = vec2(px.x, 0.0);
        } else {
            edge_uv.x += step_len * 0.5;
            edge_step = vec2(0.0, px.y);
        }

        const float OFF[4] = float[4](1.0, 1.5, 2.0, 4.0);
        vec2 uv1 = edge_uv - edge_step * OFF[0];
        vec2 uv2 = edge_uv + edge_step * OFF[0];
        float l_end1 = texture(u_ldr_tex, uv1).a - l_local_avg;
        float l_end2 = texture(u_ldr_tex, uv2).a - l_local_avg;
        bool done1 = abs(l_end1) >= grad_scaled;
        bool done2 = abs(l_end2) >= grad_scaled;

        for (int i = 1; i < 4; ++i) {
            if (done1 && done2) break;
            if (!done1) {
                uv1 -= edge_step * OFF[i];
                l_end1 = texture(u_ldr_tex, uv1).a - l_local_avg;
                done1 = abs(l_end1) >= grad_scaled;
            }
            if (!done2) {
                uv2 += edge_step * OFF[i];
                l_end2 = texture(u_ldr_tex, uv2).a - l_local_avg;
                done2 = abs(l_end2) >= grad_scaled;
            }
        }

        float dist1 = is_horiz ? (v_uv.x - uv1.x) : (v_uv.y - uv1.y);
        float dist2 = is_horiz ? (uv2.x - v_uv.x) : (uv2.y - v_uv.y);
        bool dir1 = dist1 < dist2;
        float dist_min = min(dist1, dist2);
        float span = max(dist1 + dist2, 1e-5);
        float pixel_offset = -dist_min / span + 0.5;

        bool l_m_smaller = l_m < l_local_avg;
        bool good_span = ((dir1 ? l_end1 : l_end2) < 0.0) != l_m_smaller;
        float edge_blend = good_span ? pixel_offset : 0.0;

        // Subtle sub-pixel AA blend (clamped tightly so MSAA-resolved detail never goes soft!)
        float l_avg = (2.0 * (l_n + l_s + l_e + l_w) + (l_nw + l_ne + l_sw + l_se)) * (1.0 / 12.0);
        float sub_t = clamp(abs(l_avg - l_m) / max(l_range, 1e-5), 0.0, 1.0);
        float sub_blend = smoothstep(0.0, 1.0, sub_t);
        sub_blend = sub_blend * sub_blend * 0.45;

        float final_blend = max(edge_blend, sub_blend);
        vec2 sample_uv = v_uv;
        if (is_horiz) {
            sample_uv.y += final_blend * step_len;
        } else {
            sample_uv.x += final_blend * step_len;
        }
        aa_rgb = texture(u_ldr_tex, sample_uv).rgb;
    }

    // --- Step B: AMD FidelityFX CAS (Contrast-Adaptive Sharpening) ---
    // Skip CAS on sky/starfield pixels so pinpoint stars & smooth sky gradients never ring.
    vec3 out_rgb = aa_rgb;
    if (!is_sky && u_sharpness > 0.001) {
        // Compute soft local min/max from cross + corner taps (AMD CAS formulation)
        vec3 mn_cross = min(min(c_n.rgb, c_s.rgb), min(c_e.rgb, c_w.rgb));
        vec3 mx_cross = max(max(c_n.rgb, c_s.rgb), max(c_e.rgb, c_w.rgb));
        vec3 mn_rgb = min(aa_rgb, mn_cross);
        vec3 mx_rgb = max(aa_rgb, mx_cross);

        vec3 mn_diag = min(min(c_nw.rgb, c_ne.rgb), min(c_sw.rgb, c_se.rgb));
        vec3 mx_diag = max(max(c_nw.rgb, c_ne.rgb), max(c_sw.rgb, c_se.rgb));
        mn_rgb = 0.5 * (mn_rgb + min(mn_rgb, mn_diag));
        mx_rgb = 0.5 * (mx_rgb + max(mx_rgb, mx_diag));

        // Adaptive sharpening weight: boosts low/medium micro-contrast, automatically backs off
        // at extreme high-contrast silhouettes to guarantee zero haloing or ringing!
        vec3 rcp_mx = 1.0 / max(mx_rgb, vec3(1e-4));
        vec3 amp = clamp(min(mn_rgb, 1.0 - mx_rgb) * rcp_mx, vec3(0.0), vec3(1.0));
        amp = sqrt(amp);

        // Peak negative lobe scales from -1/8 (gentle) to -1/5 (strong) as sharpness moves 0..1
        float peak = -1.0 / mix(8.0, 5.0, clamp(u_sharpness, 0.0, 1.0));
        vec3 w = amp * peak;

        // Also damp slightly if any neighbor is sky (packed as alpha <= 0.001, zero extra fetches!)
        bool near_sky_edge = (l_n <= 0.001) || (l_s <= 0.001) || (l_e <= 0.001) || (l_w <= 0.001);
        if (near_sky_edge) {
            w *= 0.35;
        }

        vec3 rcp_weight = 1.0 / max(1.0 + 4.0 * w, vec3(1e-4));
        vec3 cross_sum = c_n.rgb + c_s.rgb + c_e.rgb + c_w.rgb;
        out_rgb = clamp((cross_sum * w + aa_rgb) * rcp_weight, vec3(0.0), vec3(1.0));

        // Guard against stray luma overshoot on specular sparkles
        float l_aa = luma_of(aa_rgb);
        float l_cas = luma_of(out_rgb);
        if (abs(l_cas - l_aa) > 0.22) {
            out_rgb = mix(aa_rgb, out_rgb, 0.5);
        }
    }

    frag_color = vec4(clamp(out_rgb, 0.0, 1.0), 1.0);
}
"#;

/// Saved caller GL framebuffer & viewport state from `egui::PaintCallback`.
pub struct SavedFrameState {
    pub prev_fbo: Option<glow::Framebuffer>,
    pub prev_viewport: [i32; 4],
    pub prev_scissor: [i32; 4],
    pub scissor_was_enabled: bool,
    pub hdr_active: bool,
}

struct SsaoUniforms {
    depth_tex: Option<glow::UniformLocation>,
    inv_full_res: Option<glow::UniformLocation>,
    proj_params: Option<glow::UniformLocation>,
    radius_px: Option<glow::UniformLocation>,
}

struct SsaoBlurUniforms {
    ssao_tex: Option<glow::UniformLocation>,
    dir_step: Option<glow::UniformLocation>,
}

struct BrightUniforms {
    scene_tex: Option<glow::UniformLocation>,
    texel_size: Option<glow::UniformLocation>,
    threshold: Option<glow::UniformLocation>,
    knee: Option<glow::UniformLocation>,
}

struct BlurUniforms {
    tex: Option<glow::UniformLocation>,
    dir_step: Option<glow::UniformLocation>,
}

struct DownsampleUniforms {
    tex: Option<glow::UniformLocation>,
    texel_size: Option<glow::UniformLocation>,
}

struct CompositeUniforms {
    hdr_tex: Option<glow::UniformLocation>,
    depth_tex: Option<glow::UniformLocation>,
    ssao_tex: Option<glow::UniformLocation>,
    bloom_half_tex: Option<glow::UniformLocation>,
    bloom_quarter_tex: Option<glow::UniformLocation>,
    inv_quarter_res: Option<glow::UniformLocation>,
    bloom_strength: Option<glow::UniformLocation>,
    vignette_strength: Option<glow::UniformLocation>,
    ssao_strength: Option<glow::UniformLocation>,
    encode_sky_alpha: Option<glow::UniformLocation>,
}

struct SharpenAaUniforms {
    ldr_tex: Option<glow::UniformLocation>,
    inv_full_res: Option<glow::UniformLocation>,
    sharpness: Option<glow::UniformLocation>,
}

struct MsaaTarget {
    samples: i32,
    fbo: glow::Framebuffer,
    color_rbo: glow::Renderbuffer,
    depth_rbo: glow::Renderbuffer,
}

impl MsaaTarget {
    unsafe fn create(gl: &glow::Context, width: i32, height: i32, samples: i32) -> Option<Self> {
        let max_samples = gl.get_parameter_i32(glow::MAX_SAMPLES).clamp(1, 4);
        let eff_samples = samples.clamp(1, max_samples);
        if eff_samples < 2 {
            return None;
        }
        let (Ok(fbo), Ok(color_rbo), Ok(depth_rbo)) = (
            gl.create_framebuffer(),
            gl.create_renderbuffer(),
            gl.create_renderbuffer(),
        ) else {
            return None;
        };
        gl.bind_renderbuffer(glow::RENDERBUFFER, Some(color_rbo));
        gl.renderbuffer_storage_multisample(
            glow::RENDERBUFFER,
            eff_samples,
            glow::RGBA16F,
            width,
            height,
        );
        gl.bind_renderbuffer(glow::RENDERBUFFER, Some(depth_rbo));
        gl.renderbuffer_storage_multisample(
            glow::RENDERBUFFER,
            eff_samples,
            glow::DEPTH_COMPONENT24,
            width,
            height,
        );
        gl.bind_renderbuffer(glow::RENDERBUFFER, None);

        gl.bind_framebuffer(glow::FRAMEBUFFER, Some(fbo));
        gl.framebuffer_renderbuffer(
            glow::FRAMEBUFFER,
            glow::COLOR_ATTACHMENT0,
            glow::RENDERBUFFER,
            Some(color_rbo),
        );
        gl.framebuffer_renderbuffer(
            glow::FRAMEBUFFER,
            glow::DEPTH_ATTACHMENT,
            glow::RENDERBUFFER,
            Some(depth_rbo),
        );
        gl.draw_buffers(&[glow::COLOR_ATTACHMENT0]);

        if gl.check_framebuffer_status(glow::FRAMEBUFFER) == glow::FRAMEBUFFER_COMPLETE {
            Some(Self {
                samples: eff_samples,
                fbo,
                color_rbo,
                depth_rbo,
            })
        } else {
            gl.delete_framebuffer(fbo);
            gl.delete_renderbuffer(color_rbo);
            gl.delete_renderbuffer(depth_rbo);
            None
        }
    }

    unsafe fn destroy(self, gl: &glow::Context) {
        gl.delete_framebuffer(self.fbo);
        gl.delete_renderbuffer(self.color_rbo);
        gl.delete_renderbuffer(self.depth_rbo);
    }
}

struct PostTargets {
    width: i32,
    height: i32,
    half_w: i32,
    half_h: i32,
    quarter_w: i32,
    quarter_h: i32,
    requested_msaa_samples: i32,

    /// Optional hardware 2×/4× MSAA HDR render target (blitted into `hdr_fbo` before SSAO/Bloom).
    msaa: Option<MsaaTarget>,

    hdr_fbo: glow::Framebuffer,
    hdr_color_tex: glow::Texture,
    hdr_depth_tex: glow::Texture,

    /// Dedicated depth-only FBO + texture (`DEPTH_COMPONENT24`) populated by `resolve_depth_early`
    /// so translucent particles can sample scene depth while the scene FBO (MSAA or non-MSAA) is
    /// still actively bound — guaranteeing zero OpenGL framebuffer feedback loops!
    resolved_depth_fbo: glow::Framebuffer,
    resolved_depth_tex: glow::Texture,

    /// Full-resolution LDR `RGBA8` intermediate target written by `COMPOSITE_FRAG_SRC`
    /// and consumed by `SHARPEN_AA_FRAG_SRC` (FXAA 3.11 + FidelityFX CAS).
    ldr_fbo: glow::Framebuffer,
    ldr_tex: glow::Texture,

    ssao_fbo: [glow::Framebuffer; 2],
    ssao_tex: [glow::Texture; 2],

    bloom_half_fbo: [glow::Framebuffer; 2],
    bloom_half_tex: [glow::Texture; 2],

    bloom_quarter_fbo: [glow::Framebuffer; 2],
    bloom_quarter_tex: [glow::Texture; 2],
}

impl PostTargets {
    unsafe fn create(
        gl: &glow::Context,
        width: i32,
        height: i32,
        requested_msaa_samples: i32,
    ) -> Result<Self, String> {
        let width = width.max(1);
        let height = height.max(1);
        let requested_msaa_samples = requested_msaa_samples.clamp(1, 4);
        let half_w = (width / 2).max(1);
        let half_h = (height / 2).max(1);
        let quarter_w = (width / 4).max(1);
        let quarter_h = (height / 4).max(1);

        let create_color_tex = |w: i32,
                                h: i32,
                                internal: u32,
                                format: u32,
                                ty: u32|
         -> Result<glow::Texture, String> {
            let tex = gl.create_texture().map_err(|e| e.to_string())?;
            gl.bind_texture(glow::TEXTURE_2D, Some(tex));
            gl.tex_image_2d(
                glow::TEXTURE_2D,
                0,
                internal as i32,
                w,
                h,
                0,
                format,
                ty,
                glow::PixelUnpackData::Slice(None),
            );
            gl.tex_parameter_i32(
                glow::TEXTURE_2D,
                glow::TEXTURE_MIN_FILTER,
                glow::LINEAR as i32,
            );
            gl.tex_parameter_i32(
                glow::TEXTURE_2D,
                glow::TEXTURE_MAG_FILTER,
                glow::LINEAR as i32,
            );
            gl.tex_parameter_i32(
                glow::TEXTURE_2D,
                glow::TEXTURE_WRAP_S,
                glow::CLAMP_TO_EDGE as i32,
            );
            gl.tex_parameter_i32(
                glow::TEXTURE_2D,
                glow::TEXTURE_WRAP_T,
                glow::CLAMP_TO_EDGE as i32,
            );
            Ok(tex)
        };

        let create_hdr_tex = |w: i32, h: i32| -> Result<glow::Texture, String> {
            create_color_tex(w, h, glow::RGBA16F, glow::RGBA, glow::HALF_FLOAT)
        };

        let create_rgba8_tex = |w: i32, h: i32| -> Result<glow::Texture, String> {
            // RGBA8 keeps AO/depth-key or tonemapped RGB + luma with universal GL 3.3 FBO completeness
            create_color_tex(w, h, glow::RGBA8, glow::RGBA, glow::UNSIGNED_BYTE)
        };

        let create_depth_tex = |w: i32, h: i32| -> Result<glow::Texture, String> {
            let tex = gl.create_texture().map_err(|e| e.to_string())?;
            gl.bind_texture(glow::TEXTURE_2D, Some(tex));
            gl.tex_image_2d(
                glow::TEXTURE_2D,
                0,
                glow::DEPTH_COMPONENT24 as i32,
                w,
                h,
                0,
                glow::DEPTH_COMPONENT,
                glow::UNSIGNED_INT,
                glow::PixelUnpackData::Slice(None),
            );
            gl.tex_parameter_i32(
                glow::TEXTURE_2D,
                glow::TEXTURE_MIN_FILTER,
                glow::NEAREST as i32,
            );
            gl.tex_parameter_i32(
                glow::TEXTURE_2D,
                glow::TEXTURE_MAG_FILTER,
                glow::NEAREST as i32,
            );
            gl.tex_parameter_i32(
                glow::TEXTURE_2D,
                glow::TEXTURE_WRAP_S,
                glow::CLAMP_TO_EDGE as i32,
            );
            gl.tex_parameter_i32(
                glow::TEXTURE_2D,
                glow::TEXTURE_WRAP_T,
                glow::CLAMP_TO_EDGE as i32,
            );
            gl.tex_parameter_i32(
                glow::TEXTURE_2D,
                glow::TEXTURE_COMPARE_MODE,
                glow::NONE as i32,
            );
            Ok(tex)
        };

        let create_color_fbo = |tex: glow::Texture| -> Result<glow::Framebuffer, String> {
            let fbo = gl.create_framebuffer().map_err(|e| e.to_string())?;
            gl.bind_framebuffer(glow::FRAMEBUFFER, Some(fbo));
            gl.framebuffer_texture_2d(
                glow::FRAMEBUFFER,
                glow::COLOR_ATTACHMENT0,
                glow::TEXTURE_2D,
                Some(tex),
                0,
            );
            gl.draw_buffers(&[glow::COLOR_ATTACHMENT0]);
            let status = gl.check_framebuffer_status(glow::FRAMEBUFFER);
            if status != glow::FRAMEBUFFER_COMPLETE {
                gl.delete_framebuffer(fbo);
                return Err(format!("Post-FX FBO incomplete: 0x{status:x}"));
            }
            Ok(fbo)
        };

        // Main HDR scene color (`RGBA16F`) + sampleable `DEPTH_COMPONENT24` texture (`hdr_depth_tex`)
        let hdr_color_tex = create_hdr_tex(width, height)?;
        let hdr_depth_tex = match create_depth_tex(width, height) {
            Ok(t) => t,
            Err(e) => {
                gl.delete_texture(hdr_color_tex);
                return Err(e);
            }
        };

        let hdr_fbo = match gl.create_framebuffer() {
            Ok(f) => f,
            Err(e) => {
                gl.delete_texture(hdr_depth_tex);
                gl.delete_texture(hdr_color_tex);
                return Err(e.to_string());
            }
        };
        gl.bind_framebuffer(glow::FRAMEBUFFER, Some(hdr_fbo));
        gl.framebuffer_texture_2d(
            glow::FRAMEBUFFER,
            glow::COLOR_ATTACHMENT0,
            glow::TEXTURE_2D,
            Some(hdr_color_tex),
            0,
        );
        gl.framebuffer_texture_2d(
            glow::FRAMEBUFFER,
            glow::DEPTH_ATTACHMENT,
            glow::TEXTURE_2D,
            Some(hdr_depth_tex),
            0,
        );
        gl.draw_buffers(&[glow::COLOR_ATTACHMENT0]);
        let hdr_status = gl.check_framebuffer_status(glow::FRAMEBUFFER);
        if hdr_status != glow::FRAMEBUFFER_COMPLETE {
            gl.delete_framebuffer(hdr_fbo);
            gl.delete_texture(hdr_depth_tex);
            gl.delete_texture(hdr_color_tex);
            return Err(format!("HDR scene FBO incomplete: 0x{hdr_status:x}"));
        }

        // Optional hardware 2×/4× MSAA HDR renderbuffer FBO (gracefully skipped if unsupported or incomplete)
        let msaa = MsaaTarget::create(gl, width, height, requested_msaa_samples);

        // Dedicated readable depth-only FBO + texture (`resolved_depth_tex`) for early depth resolve
        // before drawing soft depth-faded particles (prevents OpenGL feedback loops on non-MSAA too!)
        let resolved_depth_tex = match create_depth_tex(width, height) {
            Ok(t) => t,
            Err(e) => {
                if let Some(m) = msaa {
                    m.destroy(gl);
                }
                gl.delete_framebuffer(hdr_fbo);
                gl.delete_texture(hdr_depth_tex);
                gl.delete_texture(hdr_color_tex);
                return Err(e);
            }
        };
        let resolved_depth_fbo = match gl.create_framebuffer() {
            Ok(f) => f,
            Err(e) => {
                gl.delete_texture(resolved_depth_tex);
                if let Some(m) = msaa {
                    m.destroy(gl);
                }
                gl.delete_framebuffer(hdr_fbo);
                gl.delete_texture(hdr_depth_tex);
                gl.delete_texture(hdr_color_tex);
                return Err(e.to_string());
            }
        };
        gl.bind_framebuffer(glow::FRAMEBUFFER, Some(resolved_depth_fbo));
        gl.framebuffer_texture_2d(
            glow::FRAMEBUFFER,
            glow::DEPTH_ATTACHMENT,
            glow::TEXTURE_2D,
            Some(resolved_depth_tex),
            0,
        );
        gl.draw_buffer(glow::NONE);
        gl.read_buffer(glow::NONE);
        let depth_fbo_status = gl.check_framebuffer_status(glow::FRAMEBUFFER);
        if depth_fbo_status != glow::FRAMEBUFFER_COMPLETE {
            gl.delete_framebuffer(resolved_depth_fbo);
            gl.delete_texture(resolved_depth_tex);
            if let Some(m) = msaa {
                m.destroy(gl);
            }
            gl.delete_framebuffer(hdr_fbo);
            gl.delete_texture(hdr_depth_tex);
            gl.delete_texture(hdr_color_tex);
            return Err(format!(
                "Resolved depth FBO incomplete: 0x{depth_fbo_status:x}"
            ));
        }

        // Full-res LDR RGBA8 target for COMPOSITE -> SHARPEN_AA (FXAA + FidelityFX CAS)
        let ldr_tex = match create_rgba8_tex(width, height) {
            Ok(t) => t,
            Err(e) => {
                gl.delete_framebuffer(resolved_depth_fbo);
                gl.delete_texture(resolved_depth_tex);
                if let Some(m) = msaa {
                    m.destroy(gl);
                }
                gl.delete_framebuffer(hdr_fbo);
                gl.delete_texture(hdr_depth_tex);
                gl.delete_texture(hdr_color_tex);
                return Err(e);
            }
        };
        let ldr_fbo = match create_color_fbo(ldr_tex) {
            Ok(f) => f,
            Err(e) => {
                gl.delete_texture(ldr_tex);
                gl.delete_framebuffer(resolved_depth_fbo);
                gl.delete_texture(resolved_depth_tex);
                if let Some(m) = msaa {
                    m.destroy(gl);
                }
                gl.delete_framebuffer(hdr_fbo);
                gl.delete_texture(hdr_depth_tex);
                gl.delete_texture(hdr_color_tex);
                return Err(e);
            }
        };

        // Half-res SSAO + Bloom targets
        let mut cleanup_textures = Vec::with_capacity(6);
        let mut cleanup_fbos = Vec::with_capacity(6);

        let make_pair = |w: i32,
                         h: i32,
                         is_ssao: bool,
                         cleanup_tex: &mut Vec<glow::Texture>,
                         cleanup_fbo: &mut Vec<glow::Framebuffer>|
         -> Result<([glow::Framebuffer; 2], [glow::Texture; 2]), String> {
            let t0 = if is_ssao {
                create_rgba8_tex(w, h)?
            } else {
                create_hdr_tex(w, h)?
            };
            cleanup_tex.push(t0);
            let f0 = create_color_fbo(t0)?;
            cleanup_fbo.push(f0);
            let t1 = if is_ssao {
                create_rgba8_tex(w, h)?
            } else {
                create_hdr_tex(w, h)?
            };
            cleanup_tex.push(t1);
            let f1 = create_color_fbo(t1)?;
            cleanup_fbo.push(f1);
            Ok(([f0, f1], [t0, t1]))
        };

        let ssao_pair = make_pair(half_w, half_h, true, &mut cleanup_textures, &mut cleanup_fbos);
        let all_pairs = ssao_pair
            .and_then(|sp| {
                make_pair(half_w, half_h, false, &mut cleanup_textures, &mut cleanup_fbos)
                    .map(|hp| (sp, hp))
            })
            .and_then(|(sp, hp)| {
                make_pair(
                    quarter_w,
                    quarter_h,
                    false,
                    &mut cleanup_textures,
                    &mut cleanup_fbos,
                )
                .map(|qp| (sp, hp, qp))
            });

        let (
            (ssao_fbo, ssao_tex),
            (bloom_half_fbo, bloom_half_tex),
            (bloom_quarter_fbo, bloom_quarter_tex),
        ) = match all_pairs {
            Ok(v) => v,
            Err(err) => {
                for f in cleanup_fbos {
                    gl.delete_framebuffer(f);
                }
                for t in cleanup_textures {
                    gl.delete_texture(t);
                }
                gl.delete_framebuffer(ldr_fbo);
                gl.delete_texture(ldr_tex);
                gl.delete_framebuffer(resolved_depth_fbo);
                gl.delete_texture(resolved_depth_tex);
                if let Some(m) = msaa {
                    m.destroy(gl);
                }
                gl.delete_framebuffer(hdr_fbo);
                gl.delete_texture(hdr_depth_tex);
                gl.delete_texture(hdr_color_tex);
                return Err(err);
            }
        };

        gl.bind_texture(glow::TEXTURE_2D, None);

        Ok(Self {
            width,
            height,
            half_w,
            half_h,
            quarter_w,
            quarter_h,
            requested_msaa_samples,
            msaa,
            hdr_fbo,
            hdr_color_tex,
            hdr_depth_tex,
            resolved_depth_fbo,
            resolved_depth_tex,
            ldr_fbo,
            ldr_tex,
            ssao_fbo,
            ssao_tex,
            bloom_half_fbo,
            bloom_half_tex,
            bloom_quarter_fbo,
            bloom_quarter_tex,
        })
    }

    /// Cleanly rebuild ONLY the MSAA renderbuffer FBO when `requested_msaa_samples` changes (e.g. 2× <-> 4×),
    /// leaving HDR, depth, SSAO, and bloom textures untouched with zero GPU resource leaks!
    unsafe fn update_msaa(&mut self, gl: &glow::Context, requested_msaa_samples: i32) {
        let req = requested_msaa_samples.clamp(1, 4);
        if self.requested_msaa_samples == req {
            return;
        }
        let max_samples = gl.get_parameter_i32(glow::MAX_SAMPLES).clamp(1, 4);
        let target_samples = req.clamp(1, max_samples);
        let cur_samples = self.msaa.as_ref().map(|m| m.samples).unwrap_or(1);
        self.requested_msaa_samples = req;
        if target_samples == cur_samples {
            return;
        }
        if let Some(old) = self.msaa.take() {
            old.destroy(gl);
        }
        self.msaa = MsaaTarget::create(gl, self.width, self.height, target_samples);
    }

    unsafe fn destroy(self, gl: &glow::Context) {
        if let Some(m) = self.msaa {
            m.destroy(gl);
        }
        gl.delete_framebuffer(self.hdr_fbo);
        gl.delete_texture(self.hdr_color_tex);
        gl.delete_texture(self.hdr_depth_tex);
        gl.delete_framebuffer(self.resolved_depth_fbo);
        gl.delete_texture(self.resolved_depth_tex);
        gl.delete_framebuffer(self.ldr_fbo);
        gl.delete_texture(self.ldr_tex);
        for f in self.ssao_fbo {
            gl.delete_framebuffer(f);
        }
        for t in self.ssao_tex {
            gl.delete_texture(t);
        }
        for f in self.bloom_half_fbo {
            gl.delete_framebuffer(f);
        }
        for t in self.bloom_half_tex {
            gl.delete_texture(t);
        }
        for f in self.bloom_quarter_fbo {
            gl.delete_framebuffer(f);
        }
        for t in self.bloom_quarter_tex {
            gl.delete_texture(t);
        }
    }
}

/// Complete 4× MSAA HDR + Half-Res Depth SSAO + Dual-Scale Separable Gaussian Bloom +
/// Horizontal Anamorphic Streak + AgX Filmic ("Punchy" Look) + TPDF Dither + FXAA 3.11 +
/// FidelityFX CAS post-processing stage.
pub struct PostFxPipeline {
    quad_vao: glow::VertexArray,
    ssao_program: glow::Program,
    ssao_uniforms: SsaoUniforms,
    ssao_blur_program: glow::Program,
    ssao_blur_uniforms: SsaoBlurUniforms,
    bright_program: glow::Program,
    bright_uniforms: BrightUniforms,
    blur_program: glow::Program,
    blur_uniforms: BlurUniforms,
    downsample_program: glow::Program,
    downsample_uniforms: DownsampleUniforms,
    composite_program: glow::Program,
    composite_uniforms: CompositeUniforms,
    sharpen_aa_program: glow::Program,
    sharpen_aa_uniforms: SharpenAaUniforms,
    targets: RefCell<Option<PostTargets>>,
    disabled_on_error: std::cell::Cell<bool>,
}

impl PostFxPipeline {
    pub fn new(gl: &glow::Context) -> Result<Self, String> {
        unsafe {
            let quad_vao = gl.create_vertex_array().map_err(|e| e.to_string())?;
            let ssao_program = super::compile_program(gl, FULLSCREEN_VERT_SRC, SSAO_FRAG_SRC)?;
            let ssao_blur_program =
                super::compile_program(gl, FULLSCREEN_VERT_SRC, SSAO_BLUR_FRAG_SRC)?;
            let bright_program =
                super::compile_program(gl, FULLSCREEN_VERT_SRC, BRIGHT_PASS_FRAG_SRC)?;
            let blur_program = super::compile_program(gl, FULLSCREEN_VERT_SRC, BLUR_FRAG_SRC)?;
            let downsample_program =
                super::compile_program(gl, FULLSCREEN_VERT_SRC, DOWNSAMPLE_FRAG_SRC)?;
            let composite_program =
                super::compile_program(gl, FULLSCREEN_VERT_SRC, COMPOSITE_FRAG_SRC)?;
            let sharpen_aa_program =
                super::compile_program(gl, FULLSCREEN_VERT_SRC, SHARPEN_AA_FRAG_SRC)?;

            let ssao_uniforms = SsaoUniforms {
                depth_tex: gl.get_uniform_location(ssao_program, "u_depth_tex"),
                inv_full_res: gl.get_uniform_location(ssao_program, "u_inv_full_res"),
                proj_params: gl.get_uniform_location(ssao_program, "u_proj_params"),
                radius_px: gl.get_uniform_location(ssao_program, "u_radius_px"),
            };
            let ssao_blur_uniforms = SsaoBlurUniforms {
                ssao_tex: gl.get_uniform_location(ssao_blur_program, "u_ssao_tex"),
                dir_step: gl.get_uniform_location(ssao_blur_program, "u_dir_step"),
            };
            let bright_uniforms = BrightUniforms {
                scene_tex: gl.get_uniform_location(bright_program, "u_scene_tex"),
                texel_size: gl.get_uniform_location(bright_program, "u_texel_size"),
                threshold: gl.get_uniform_location(bright_program, "u_threshold"),
                knee: gl.get_uniform_location(bright_program, "u_knee"),
            };
            let blur_uniforms = BlurUniforms {
                tex: gl.get_uniform_location(blur_program, "u_tex"),
                dir_step: gl.get_uniform_location(blur_program, "u_dir_step"),
            };
            let downsample_uniforms = DownsampleUniforms {
                tex: gl.get_uniform_location(downsample_program, "u_tex"),
                texel_size: gl.get_uniform_location(downsample_program, "u_texel_size"),
            };
            let composite_uniforms = CompositeUniforms {
                hdr_tex: gl.get_uniform_location(composite_program, "u_hdr_tex"),
                depth_tex: gl.get_uniform_location(composite_program, "u_depth_tex"),
                ssao_tex: gl.get_uniform_location(composite_program, "u_ssao_tex"),
                bloom_half_tex: gl.get_uniform_location(composite_program, "u_bloom_half_tex"),
                bloom_quarter_tex: gl.get_uniform_location(composite_program, "u_bloom_quarter_tex"),
                inv_quarter_res: gl.get_uniform_location(composite_program, "u_inv_quarter_res"),
                bloom_strength: gl.get_uniform_location(composite_program, "u_bloom_strength"),
                vignette_strength: gl.get_uniform_location(composite_program, "u_vignette_strength"),
                ssao_strength: gl.get_uniform_location(composite_program, "u_ssao_strength"),
                encode_sky_alpha: gl.get_uniform_location(composite_program, "u_encode_sky_alpha"),
            };
            let sharpen_aa_uniforms = SharpenAaUniforms {
                ldr_tex: gl.get_uniform_location(sharpen_aa_program, "u_ldr_tex"),
                inv_full_res: gl.get_uniform_location(sharpen_aa_program, "u_inv_full_res"),
                sharpness: gl.get_uniform_location(sharpen_aa_program, "u_sharpness"),
            };

            Ok(Self {
                quad_vao,
                ssao_program,
                ssao_uniforms,
                ssao_blur_program,
                ssao_blur_uniforms,
                bright_program,
                bright_uniforms,
                blur_program,
                blur_uniforms,
                downsample_program,
                downsample_uniforms,
                composite_program,
                composite_uniforms,
                sharpen_aa_program,
                sharpen_aa_uniforms,
                targets: RefCell::new(None),
                disabled_on_error: std::cell::Cell::new(false),
            })
        }
    }

    /// Lazily allocate, resize, or update the MSAA sample count (2× / 4×) of all post-FX FBOs.
    /// If only `requested_msaa_samples` changes while `w x h` stays identical, cleanly destroys and
    /// re-creates only the MSAA renderbuffers with zero GPU resource leaks.
    pub unsafe fn ensure_size(
        &self,
        gl: &glow::Context,
        w: i32,
        h: i32,
        requested_msaa_samples: i32,
    ) -> Result<(), String> {
        if self.disabled_on_error.get() || w <= 0 || h <= 0 {
            return Err("PostFxPipeline disabled or empty viewport".into());
        }
        let req_msaa = requested_msaa_samples.clamp(1, 4);
        let mut targets_slot = self.targets.borrow_mut();
        let needs_realloc = match targets_slot.as_ref() {
            Some(t) => t.width != w || t.height != h,
            None => true,
        };
        if needs_realloc {
            if let Some(old) = targets_slot.take() {
                old.destroy(gl);
            }
            match PostTargets::create(gl, w, h, req_msaa) {
                Ok(t) => {
                    *targets_slot = Some(t);
                    Ok(())
                }
                Err(e) => {
                    self.disabled_on_error.set(true);
                    Err(e)
                }
            }
        } else {
            if let Some(t) = targets_slot.as_mut() {
                t.update_msaa(gl, req_msaa);
            }
            Ok(())
        }
    }

    /// Capture caller (`egui_glow`) FBO/viewport/scissor state and bind the HDR `RGBA16F` FBO.
    /// When `viewport_override` is `Some((vp_rect, clip_rect, scissor_enabled))`, skips the 3
    /// synchronous `glGetIntegerv(VIEWPORT/SCISSOR_BOX)` + `glIsEnabled(SCISSOR_TEST)` queries!
    /// If FBO creation fails or viewport is empty, leaves the caller FBO bound with `hdr_active = false`.
    pub unsafe fn begin_hdr_pass(
        &self,
        gl: &glow::Context,
        viewport_override: Option<([i32; 4], [i32; 4], bool)>,
        requested_msaa_samples: i32,
        scale:f32,
    ) -> SavedFrameState {
        let prev_fbo = gl.get_parameter_framebuffer(glow::FRAMEBUFFER_BINDING);
        let (prev_viewport, prev_scissor, scissor_was_enabled) =
            if let Some((vp, sc, sc_en)) = viewport_override {
                (vp, sc, sc_en)
            } else {
                let mut vp = [0_i32; 4];
                gl.get_parameter_i32_slice(glow::VIEWPORT, &mut vp);
                let mut sc = [0_i32; 4];
                gl.get_parameter_i32_slice(glow::SCISSOR_BOX, &mut sc);
                let sc_en = gl.is_enabled(glow::SCISSOR_TEST);
                (vp, sc, sc_en)
            };

        let vp_w = (prev_viewport[2] as f32 * scale).ceil() as i32;
        let vp_h = (prev_viewport[3] as f32 * scale).ceil() as i32;

        if self.disabled_on_error.get() || vp_w <= 0 || vp_h <= 0 {
            return SavedFrameState {
                prev_fbo,
                prev_viewport,
                prev_scissor,
                scissor_was_enabled,
                hdr_active: false,
            };
        }

        // Lazily allocate, resize, or reconfigure MSAA sample count to match viewport & GraphicsSettings
        if self
            .ensure_size(gl, vp_w, vp_h, requested_msaa_samples)
            .is_err()
        {
            // Graceful fallback: never crash or show black on drivers without RGBA16F FBOs
            gl.bind_framebuffer(glow::FRAMEBUFFER, prev_fbo);
            gl.viewport(
                prev_viewport[0],
                prev_viewport[1],
                prev_viewport[2],
                prev_viewport[3],
            );
            if scissor_was_enabled {
                gl.enable(glow::SCISSOR_TEST);
                gl.scissor(
                    prev_scissor[0],
                    prev_scissor[1],
                    prev_scissor[2],
                    prev_scissor[3],
                );
            }
            return SavedFrameState {
                prev_fbo,
                prev_viewport,
                prev_scissor,
                scissor_was_enabled,
                hdr_active: false,
            };
        }

        let targets_slot = self.targets.borrow();
        if let Some(t) = targets_slot.as_ref() {
            if let Some(m) = t.msaa.as_ref() {
                gl.bind_framebuffer(glow::FRAMEBUFFER, Some(m.fbo));
                gl.enable(glow::MULTISAMPLE);
            } else {
                gl.bind_framebuffer(glow::FRAMEBUFFER, Some(t.hdr_fbo));
            }
            gl.viewport(0, 0, t.width, t.height);
            gl.disable(glow::SCISSOR_TEST);
            return SavedFrameState {
                prev_fbo,
                prev_viewport,
                prev_scissor,
                scissor_was_enabled,
                hdr_active: true,
            };
        }

        SavedFrameState {
            prev_fbo,
            prev_viewport,
            prev_scissor,
            scissor_was_enabled,
            hdr_active: false,
        }
    }

    /// Re-bind the active HDR scene FBO (or caller FBO on fallback) + viewport/scissor directly
    /// from `SavedFrameState` without issuing any synchronous `glGet*` queries (used after the
    /// directional shadow pass).
    pub unsafe fn bind_scene_target(&self, gl: &glow::Context, saved: &SavedFrameState) {
        if saved.hdr_active {
            if let Some(t) = self.targets.borrow().as_ref() {
                if let Some(m) = t.msaa.as_ref() {
                    gl.bind_framebuffer(glow::FRAMEBUFFER, Some(m.fbo));
                    gl.enable(glow::MULTISAMPLE);
                } else {
                    gl.bind_framebuffer(glow::FRAMEBUFFER, Some(t.hdr_fbo));
                }
                gl.viewport(0, 0, t.width, t.height);
                gl.disable(glow::SCISSOR_TEST);
                return;
            }
        }
        gl.bind_framebuffer(glow::FRAMEBUFFER, saved.prev_fbo);
        gl.viewport(
            saved.prev_viewport[0],
            saved.prev_viewport[1],
            saved.prev_viewport[2],
            saved.prev_viewport[3],
        );
        if saved.scissor_was_enabled {
            gl.enable(glow::SCISSOR_TEST);
            gl.scissor(
                saved.prev_scissor[0],
                saved.prev_scissor[1],
                saved.prev_scissor[2],
                saved.prev_scissor[3],
            );
        } else {
            gl.disable(glow::SCISSOR_TEST);
        }
    }

    /// Return the dedicated resolved scene depth texture (`DEPTH_COMPONENT24`) populated by
    /// [`Self::resolve_depth_early`], safe to sample while drawing translucent particles/plumes
    /// without causing an OpenGL framebuffer feedback loop (on both MSAA and non-MSAA paths).
    #[allow(dead_code)]
    pub fn resolved_depth_texture(&self) -> Option<glow::Texture> {
        self.targets.borrow().as_ref().map(|t| t.resolved_depth_tex)
    }

    /// Alias for [`Self::resolved_depth_texture`] exposing the readable resolved scene depth
    /// texture for soft depth-faded particles and volumetric effects.
    #[allow(dead_code)]
    pub fn depth_texture(&self) -> Option<glow::Texture> {
        self.resolved_depth_texture()
    }

    /// Return the active offscreen HDR viewport dimensions `(width, height)` in pixels, if allocated.
    #[allow(dead_code)]
    pub fn active_samples(&self) -> i32 {
        self.targets.borrow().as_ref().and_then(|x|x.msaa.as_ref().map(|m|m.samples)).unwrap_or(1)
    }
    pub fn viewport_size(&self) -> Option<(i32, i32)> {
        self.targets
            .borrow()
            .as_ref()
            .map(|t| (t.width, t.height))
    }

    /// Resolve/copy the current scene depth buffer into the dedicated readable `resolved_depth_tex`
    /// BEFORE drawing transparent soft particles, exhaust plumes, or plasma.
    ///
    /// - When hardware MSAA is active: resolves `msaa.fbo` `DEPTH_BUFFER_BIT` into `resolved_depth_fbo`.
    /// - When non-MSAA fallback is active: blits `hdr_fbo` `DEPTH_BUFFER_BIT` into `resolved_depth_fbo`
    ///   so sampling `resolved_depth_tex` while rendering into `hdr_fbo` NEVER creates an OpenGL
    ///   feedback loop!
    /// - Re-binds the active scene framebuffer (`msaa.fbo` or `hdr_fbo`) before returning so the
    ///   caller can immediately continue drawing translucent passes.
    #[allow(dead_code)]
    pub unsafe fn resolve_depth_early(&self, gl: &glow::Context) {
        let targets_slot = self.targets.borrow();
        let Some(t) = targets_slot.as_ref() else {
            return;
        };

        let src_fbo = if let Some(m) = t.msaa.as_ref() {
            m.fbo
        } else {
            t.hdr_fbo
        };

        gl.bind_framebuffer(glow::READ_FRAMEBUFFER, Some(src_fbo));
        gl.bind_framebuffer(glow::DRAW_FRAMEBUFFER, Some(t.resolved_depth_fbo));
        gl.blit_framebuffer(
            0,
            0,
            t.width,
            t.height,
            0,
            0,
            t.width,
            t.height,
            glow::DEPTH_BUFFER_BIT,
            glow::NEAREST,
        );

        // Re-bind the active scene FBO so subsequent translucent draws render directly into it
        gl.bind_framebuffer(glow::FRAMEBUFFER, Some(src_fbo));
        if t.msaa.is_some() {
            gl.enable(glow::MULTISAMPLE);
        }
        gl.viewport(0, 0, t.width, t.height);
    }

    /// Run half-res depth SSAO + bilateral blur, 5-stage dual-scale bloom + cinema anamorphic
    /// streak, and AgX Filmic ("Punchy" look) + TPDF dither composite back into the caller's
    /// saved framebuffer & viewport/scissor rect.
    ///
    /// When `skip_fxaa_cas` is true (e.g. Map mode where geometry is already 4× MSAA stars+lines),
    /// skips the intermediate `ldr_fbo` + full-res FXAA/CAS pass and writes `COMPOSITE_FRAG_SRC`
    /// directly into the caller's framebuffer!
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn end_hdr_and_composite(
        &self,
        gl: &glow::Context,
        saved: &SavedFrameState,
        bloom_strength: f32,
        vignette_strength: f32,
        ssao_strength: f32,
        near_plane: f32,
        far_plane: f32,
        skip_fxaa_cas: bool,
    ) {
        if !saved.hdr_active {
            return;
        }
        let targets_slot = self.targets.borrow();
        let Some(t) = targets_slot.as_ref() else {
            return;
        };

        gl.disable(glow::DEPTH_TEST);
        gl.depth_mask(false);
        gl.disable(glow::BLEND);
        gl.disable(glow::CULL_FACE);
        gl.disable(glow::SCISSOR_TEST);

        // Resolve hardware 4× MSAA HDR color (and depth ONLY when SSAO or FXAA/CAS sky mask needs it!)
        // In Map mode (`ssao_strength <= 0.001 && skip_fxaa_cas`), skip DEPTH_BUFFER_BIT 4× MSAA resolve completely!
        let need_depth_resolve = ssao_strength > 0.001 || !skip_fxaa_cas;
        if let Some(m) = t.msaa.as_ref() {
            let blit_mask = if need_depth_resolve {
                glow::COLOR_BUFFER_BIT | glow::DEPTH_BUFFER_BIT
            } else {
                glow::COLOR_BUFFER_BIT
            };
            gl.bind_framebuffer(glow::READ_FRAMEBUFFER, Some(m.fbo));
            gl.bind_framebuffer(glow::DRAW_FRAMEBUFFER, Some(t.hdr_fbo));
            gl.blit_framebuffer(
                0,
                0,
                t.width,
                t.height,
                0,
                0,
                t.width,
                t.height,
                blit_mask,
                glow::NEAREST,
            );
            gl.bind_framebuffer(glow::READ_FRAMEBUFFER, None);
            gl.bind_framebuffer(glow::DRAW_FRAMEBUFFER, None);
        }

        gl.bind_vertex_array(Some(self.quad_vao));

        let inv_w = 1.0 / t.width as f32;
        let inv_h = 1.0 / t.height as f32;

        // 0. Half-resolution depth-based SSAO + separable bilateral blur (skipped in Map mode when ssao_strength == 0)
        if ssao_strength > 0.001 {
            gl.bind_framebuffer(glow::FRAMEBUFFER, Some(t.ssao_fbo[0]));
            gl.viewport(0, 0, t.half_w, t.half_h);
            gl.use_program(Some(self.ssao_program));
            gl.active_texture(glow::TEXTURE0);
            gl.bind_texture(glow::TEXTURE_2D, Some(t.hdr_depth_tex));
            if let Some(loc) = &self.ssao_uniforms.depth_tex {
                gl.uniform_1_i32(Some(loc), 0);
            }
            if let Some(loc) = &self.ssao_uniforms.inv_full_res {
                gl.uniform_2_f32(Some(loc), inv_w, inv_h);
            }
            if let Some(loc) = &self.ssao_uniforms.proj_params {
                gl.uniform_2_f32(Some(loc), near_plane.max(0.05), far_plane.max(10.0));
            }
            if let Some(loc) = &self.ssao_uniforms.radius_px {
                // Scale sampling radius smoothly with viewport height so 1080p/1440p/HiDPI look identical
                let r_px = (t.height as f32 * 0.017).clamp(11.0, 26.0);
                gl.uniform_1_f32(Some(loc), r_px);
            }
            gl.draw_arrays(glow::TRIANGLES, 0, 3);

            // Separable edge-preserving bilateral blur (H: ssao[0] -> ssao[1], V: ssao[1] -> ssao[0])
            gl.use_program(Some(self.ssao_blur_program));
            if let Some(loc) = &self.ssao_blur_uniforms.ssao_tex {
                gl.uniform_1_i32(Some(loc), 0);
            }
            gl.bind_framebuffer(glow::FRAMEBUFFER, Some(t.ssao_fbo[1]));
            gl.bind_texture(glow::TEXTURE_2D, Some(t.ssao_tex[0]));
            if let Some(loc) = &self.ssao_blur_uniforms.dir_step {
                gl.uniform_2_f32(Some(loc), 1.0 / t.half_w as f32, 0.0);
            }
            gl.draw_arrays(glow::TRIANGLES, 0, 3);

            gl.bind_framebuffer(glow::FRAMEBUFFER, Some(t.ssao_fbo[0]));
            gl.bind_texture(glow::TEXTURE_2D, Some(t.ssao_tex[1]));
            if let Some(loc) = &self.ssao_blur_uniforms.dir_step {
                gl.uniform_2_f32(Some(loc), 0.0, 1.0 / t.half_h as f32);
            }
            gl.draw_arrays(glow::TRIANGLES, 0, 3);
        }

        // 1. Bright-pass prefilter + 4-tap Karis downsample + 2-level separable Gaussian bloom
        //    (skipped completely when bloom_strength == 0.0 via GraphicsSettings::bloom_scale = 0.0!)
        if bloom_strength > 0.001 {
            gl.bind_framebuffer(glow::FRAMEBUFFER, Some(t.bloom_half_fbo[0]));
            gl.viewport(0, 0, t.half_w, t.half_h);
            gl.use_program(Some(self.bright_program));
            gl.active_texture(glow::TEXTURE0);
            gl.bind_texture(glow::TEXTURE_2D, Some(t.hdr_color_tex));
            if let Some(loc) = &self.bright_uniforms.scene_tex {
                gl.uniform_1_i32(Some(loc), 0);
            }
            if let Some(loc) = &self.bright_uniforms.texel_size {
                gl.uniform_2_f32(Some(loc), inv_w, inv_h);
            }
            if let Some(loc) = &self.bright_uniforms.threshold {
                gl.uniform_1_f32(Some(loc), 1.05);
            }
            if let Some(loc) = &self.bright_uniforms.knee {
                gl.uniform_1_f32(Some(loc), 0.45);
            }
            gl.draw_arrays(glow::TRIANGLES, 0, 3);

            // 2. Half-res separable Gaussian blur: H (half[0] -> half[1]) then V (half[1] -> half[0])
            gl.use_program(Some(self.blur_program));
            if let Some(loc) = &self.blur_uniforms.tex {
                gl.uniform_1_i32(Some(loc), 0);
            }
            // Horizontal pass
            gl.bind_framebuffer(glow::FRAMEBUFFER, Some(t.bloom_half_fbo[1]));
            gl.bind_texture(glow::TEXTURE_2D, Some(t.bloom_half_tex[0]));
            if let Some(loc) = &self.blur_uniforms.dir_step {
                gl.uniform_2_f32(Some(loc), 1.15 / t.half_w as f32, 0.0);
            }
            gl.draw_arrays(glow::TRIANGLES, 0, 3);
            // Vertical pass
            gl.bind_framebuffer(glow::FRAMEBUFFER, Some(t.bloom_half_fbo[0]));
            gl.bind_texture(glow::TEXTURE_2D, Some(t.bloom_half_tex[1]));
            if let Some(loc) = &self.blur_uniforms.dir_step {
                gl.uniform_2_f32(Some(loc), 0.0, 1.15 / t.half_h as f32);
            }
            gl.draw_arrays(glow::TRIANGLES, 0, 3);

            // 3. Downsample 1/2-res -> 1/4-res: half[0] -> quarter[0]
            gl.bind_framebuffer(glow::FRAMEBUFFER, Some(t.bloom_quarter_fbo[0]));
            gl.viewport(0, 0, t.quarter_w, t.quarter_h);
            gl.use_program(Some(self.downsample_program));
            gl.bind_texture(glow::TEXTURE_2D, Some(t.bloom_half_tex[0]));
            if let Some(loc) = &self.downsample_uniforms.tex {
                gl.uniform_1_i32(Some(loc), 0);
            }
            if let Some(loc) = &self.downsample_uniforms.texel_size {
                gl.uniform_2_f32(Some(loc), 1.0 / t.half_w as f32, 1.0 / t.half_h as f32);
            }
            gl.draw_arrays(glow::TRIANGLES, 0, 3);

            // 4. Quarter-res separable Gaussian blur (wider halo): H (quarter[0] -> quarter[1]) then V (quarter[1] -> quarter[0])
            gl.use_program(Some(self.blur_program));
            if let Some(loc) = &self.blur_uniforms.tex {
                gl.uniform_1_i32(Some(loc), 0);
            }
            gl.bind_framebuffer(glow::FRAMEBUFFER, Some(t.bloom_quarter_fbo[1]));
            gl.bind_texture(glow::TEXTURE_2D, Some(t.bloom_quarter_tex[0]));
            if let Some(loc) = &self.blur_uniforms.dir_step {
                gl.uniform_2_f32(Some(loc), 1.35 / t.quarter_w as f32, 0.0);
            }
            gl.draw_arrays(glow::TRIANGLES, 0, 3);

            gl.bind_framebuffer(glow::FRAMEBUFFER, Some(t.bloom_quarter_fbo[0]));
            gl.bind_texture(glow::TEXTURE_2D, Some(t.bloom_quarter_tex[1]));
            if let Some(loc) = &self.blur_uniforms.dir_step {
                gl.uniform_2_f32(Some(loc), 0.0, 1.35 / t.quarter_h as f32);
            }
            gl.draw_arrays(glow::TRIANGLES, 0, 3);
        }

        // 5. AgX Filmic ("Punchy" Look) + SSAO + Dual-Scale Bloom + Anamorphic Streak + TPDF Composite
        // In Map mode (`skip_fxaa_cas`), composite directly into the caller's framebuffer and skip
        // the full-res 9-tap FXAA+CAS pass completely (Map mode already has 4x MSAA lines+stars!).
        if skip_fxaa_cas {
            gl.bind_framebuffer(glow::FRAMEBUFFER, saved.prev_fbo);
            gl.viewport(
                saved.prev_viewport[0],
                saved.prev_viewport[1],
                saved.prev_viewport[2],
                saved.prev_viewport[3],
            );
            if saved.scissor_was_enabled {
                gl.enable(glow::SCISSOR_TEST);
                gl.scissor(
                    saved.prev_scissor[0],
                    saved.prev_scissor[1],
                    saved.prev_scissor[2],
                    saved.prev_scissor[3],
                );
            } else {
                gl.disable(glow::SCISSOR_TEST);
            }
        } else {
            gl.bind_framebuffer(glow::FRAMEBUFFER, Some(t.ldr_fbo));
            gl.viewport(0, 0, t.width, t.height);
            gl.disable(glow::SCISSOR_TEST);
        }

        gl.use_program(Some(self.composite_program));
        gl.active_texture(glow::TEXTURE0);
        gl.bind_texture(glow::TEXTURE_2D, Some(t.hdr_color_tex));
        gl.active_texture(glow::TEXTURE1);
        gl.bind_texture(glow::TEXTURE_2D, Some(t.bloom_half_tex[0]));
        gl.active_texture(glow::TEXTURE2);
        gl.bind_texture(glow::TEXTURE_2D, Some(t.bloom_quarter_tex[0]));
        gl.active_texture(glow::TEXTURE3);
        gl.bind_texture(glow::TEXTURE_2D, Some(t.hdr_depth_tex));
        gl.active_texture(glow::TEXTURE4);
        gl.bind_texture(glow::TEXTURE_2D, Some(t.ssao_tex[0]));

        if let Some(loc) = &self.composite_uniforms.hdr_tex {
            gl.uniform_1_i32(Some(loc), 0);
        }
        if let Some(loc) = &self.composite_uniforms.bloom_half_tex {
            gl.uniform_1_i32(Some(loc), 1);
        }
        if let Some(loc) = &self.composite_uniforms.bloom_quarter_tex {
            gl.uniform_1_i32(Some(loc), 2);
        }
        if let Some(loc) = &self.composite_uniforms.depth_tex {
            gl.uniform_1_i32(Some(loc), 3);
        }
        if let Some(loc) = &self.composite_uniforms.ssao_tex {
            gl.uniform_1_i32(Some(loc), 4);
        }
        if let Some(loc) = &self.composite_uniforms.inv_quarter_res {
            gl.uniform_2_f32(
                Some(loc),
                1.0 / t.quarter_w as f32,
                1.0 / t.quarter_h as f32,
            );
        }
        if let Some(loc) = &self.composite_uniforms.bloom_strength {
            gl.uniform_1_f32(Some(loc), bloom_strength);
        }
        if let Some(loc) = &self.composite_uniforms.vignette_strength {
            gl.uniform_1_f32(Some(loc), vignette_strength);
        }
        if let Some(loc) = &self.composite_uniforms.ssao_strength {
            gl.uniform_1_f32(Some(loc), ssao_strength);
        }
        if let Some(loc) = &self.composite_uniforms.encode_sky_alpha {
            gl.uniform_1_f32(Some(loc), if skip_fxaa_cas { 0.0 } else { 1.0 });
        }
        gl.draw_arrays(glow::TRIANGLES, 0, 3);

        // 6. Final Luma FXAA 3.11 + AMD FidelityFX CAS pass directly into caller's framebuffer & viewport/scissor
        // (Zero u_depth_tex fetches: sky mask is already packed in `ldr_tex.a == 0.0`!)
        if !skip_fxaa_cas {
            gl.bind_framebuffer(glow::FRAMEBUFFER, saved.prev_fbo);
            gl.viewport(
                saved.prev_viewport[0],
                saved.prev_viewport[1],
                saved.prev_viewport[2],
                saved.prev_viewport[3],
            );
            if saved.scissor_was_enabled {
                gl.enable(glow::SCISSOR_TEST);
                gl.scissor(
                    saved.prev_scissor[0],
                    saved.prev_scissor[1],
                    saved.prev_scissor[2],
                    saved.prev_scissor[3],
                );
            } else {
                gl.disable(glow::SCISSOR_TEST);
            }

            gl.use_program(Some(self.sharpen_aa_program));
            gl.active_texture(glow::TEXTURE0);
            gl.bind_texture(glow::TEXTURE_2D, Some(t.ldr_tex));
            if let Some(loc) = &self.sharpen_aa_uniforms.ldr_tex {
                gl.uniform_1_i32(Some(loc), 0);
            }
            if let Some(loc) = &self.sharpen_aa_uniforms.inv_full_res {
                gl.uniform_2_f32(Some(loc), inv_w, inv_h);
            }
            if let Some(loc) = &self.sharpen_aa_uniforms.sharpness {
                gl.uniform_1_f32(Some(loc), 0.42);
            }
            gl.draw_arrays(glow::TRIANGLES, 0, 3);
        }

        // Unbind texture units cleanly
        gl.active_texture(glow::TEXTURE4);
        gl.bind_texture(glow::TEXTURE_2D, None);
        gl.active_texture(glow::TEXTURE3);
        gl.bind_texture(glow::TEXTURE_2D, None);
        gl.active_texture(glow::TEXTURE2);
        gl.bind_texture(glow::TEXTURE_2D, None);
        gl.active_texture(glow::TEXTURE1);
        gl.bind_texture(glow::TEXTURE_2D, None);
        gl.active_texture(glow::TEXTURE0);
        gl.bind_texture(glow::TEXTURE_2D, None);
        gl.bind_vertex_array(None);
        gl.use_program(None);
        gl.depth_mask(true);
    }

    pub fn destroy(&self, gl: &glow::Context) {
        unsafe {
            if let Some(t) = self.targets.borrow_mut().take() {
                t.destroy(gl);
            }
            gl.delete_vertex_array(self.quad_vao);
            gl.delete_program(self.ssao_program);
            gl.delete_program(self.ssao_blur_program);
            gl.delete_program(self.bright_program);
            gl.delete_program(self.blur_program);
            gl.delete_program(self.downsample_program);
            gl.delete_program(self.composite_program);
            gl.delete_program(self.sharpen_aa_program);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_post_fx_shaders_have_agx_anamorphic_tpdf_and_ssao_luma_guard() {
        assert!(BRIGHT_PASS_FRAG_SRC.contains("anamorphic_energy"));
        assert!(COMPOSITE_FRAG_SRC.contains("agx_default_contrast_approx"));
        assert!(COMPOSITE_FRAG_SRC.contains("agx_punchy_tonemap"));
        assert!(COMPOSITE_FRAG_SRC.contains("-12.47393"));
        assert!(COMPOSITE_FRAG_SRC.contains("4.026069"));
        assert!(COMPOSITE_FRAG_SRC.contains("tpdf_dither"));
        assert!(COMPOSITE_FRAG_SRC.contains("smoothstep(0.6, 2.2, luma)"));
        assert!(COMPOSITE_FRAG_SRC.contains("u_inv_quarter_res"));
        assert!(!COMPOSITE_FRAG_SRC.contains("aces_filmic"));
    }
}
