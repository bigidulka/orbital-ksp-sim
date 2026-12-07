#version 330 core
in vec3 v_world_pos;
in vec3 v_world_normal;
in vec3 v_body_pos_m;
in vec3 v_up_dir;
in vec4 v_color;
in vec2 v_meta;
in vec4 v_light_space_pos;

uniform vec3 u_camera_pos;
uniform vec3 u_sun_dir;
uniform float u_sun_vis;
uniform float u_time_s;
uniform float u_atmo_strength;
uniform vec3 u_atmo_tint;
uniform vec3 u_primary_col;
uniform int u_body_style;
uniform float u_alt_m;
uniform vec3 u_engine_light_pos;
uniform vec3 u_engine_light_col;
uniform sampler2D u_shadow_map;
uniform float u_shadow_enabled;
// Exact body-fixed shading lattice (derived in f64 on the CPU, see `quadtree_planet::SurfaceShadingFrame`):
//   body_pos_m = u_lattice_hi + u_lattice_lo + u_bf_from_local * v_world_pos
// `u_lattice_hi` is a multiple of 4096 m per axis, so every power-of-two cell size <= 4096 m gets an EXACT
// integer cell offset: procedural detail neither collapses (float hash) nor swims (f32 spin angle) at 600 km.
uniform mat3 u_bf_from_local;
uniform vec3 u_lattice_hi;
uniform vec3 u_lattice_lo;

out vec4 frag_color;

const float LATTICE_M = 4096.0;
const float TAU = 6.28318530718;

// -------------------------------------------------------------------------------------------------
// Exact integer-lattice hashing (bit-exact for any body-fixed cell index, unlike fract(p * big))
// -------------------------------------------------------------------------------------------------
// Trilinear 3D value noise: `p` = lattice-space position, `base` = exact integer lattice origin.
// Corner hash = ((x*K1 ^ y*K2 ^ z*K3) * K1) >> 8. Wrapping uint arithmetic gives (i + 1) * K ==
// i * K + K, so the eight corners share three products (one multiply + xor per corner).
float lattice_noise(vec3 p, ivec3 base) {
    vec3 fl = floor(p);
    vec3 f = p - fl;
    f = f * f * (3.0 - 2.0 * f);
    uvec3 q = uvec3(ivec3(fl) + base) * uvec3(1597334673u, 3812015801u, 2798796415u);
    uvec2 qx = uvec2(q.x, q.x + 1597334673u);
    uvec2 qy = uvec2(q.y, q.y + 3812015801u);
    uvec4 xy = uvec4(qx.x ^ qy.x, qx.y ^ qy.x, qx.x ^ qy.y, qx.y ^ qy.y);
    vec4 lo = vec4(((xy ^ q.z) * 1597334673u) >> 8u);
    vec4 hi = vec4(((xy ^ (q.z + 2798796415u)) * 1597334673u) >> 8u);
    vec4 v = mix(lo, hi, f.z);
    vec2 e = mix(v.xz, v.yw, f.x);
    return mix(e.x, e.y, f.y) * (1.0 / 16777216.0);
}

// Body-fixed value noise with `cell_m` metre cells (`cell_m` must be a power of two <= 4096).
float body_noise(vec3 bp, float cell_m) {
    float inv_cell = 1.0 / cell_m;
    return lattice_noise(bp * inv_cell, ivec3(round(u_lattice_hi * inv_cell)));
}

// -------------------------------------------------------------------------------------------------
// Multi-scale procedural impact craters (KEEP IN SYNC with the identical block in earth.frag)
// -------------------------------------------------------------------------------------------------
// Exact integer lattice-cell hash (bit-exact for any body-fixed cell index) + 3x10-bit unpacking.
uint crater_hash(ivec3 c) {
    uint n = (uint(c.x) * 1597334673u) ^ (uint(c.y) * 3812015801u) ^ (uint(c.z) * 2798796415u);
    n = (n ^ (n >> 15u)) * 2246822519u;
    return n ^ (n >> 13u);
}

vec3 crater_unpack(uint n) {
    return vec3(n & 1023u, (n >> 10u) & 1023u, (n >> 20u) & 1023u) * (1.0 / 1024.0);
}

// Radial crater profile in units of the crater radius: x = height, y = d(height)/dr.
// cplx = 0 -> simple bowl (level centre, wall steepening toward the rim crest), cplx = 1 -> flat
// floor + slumped wall terrace + central peak.
vec2 crater_profile(float r, float cplx) {
    const float R_OUT = 1.45;
    if (r >= R_OUT) {
        return vec2(0.0);
    }
    float rim_h = mix(0.075, 0.055, cplx);
    if (r >= 1.0) {
        float u = (R_OUT - r) / (R_OUT - 1.0);
        return vec2(rim_h * u * u, -2.0 * rim_h * u / (R_OUT - 1.0));
    }
    float span = mix(0.235, 0.21, cplx) + rim_h;
    if (cplx < 0.5) {
        float q = r * sqrt(r);
        return vec2(rim_h - span * (1.0 - r * q), 2.5 * span * q);
    }
    const float R_FLOOR = 0.50;
    float t = max(r - R_FLOOR, 0.0) / (1.0 - R_FLOOR);
    float ph = 9.424778 * t;
    float wall = t - 0.0339531 * sin(ph);
    float d_wall = (r > R_FLOOR) ? (1.0 - 0.32 * cos(ph)) / (1.0 - R_FLOOR) : 0.0;
    float peak = 0.050 * exp(-70.0 * r * r);
    return vec2(rim_h - span * (1.0 - wall) + peak, span * d_wall - 140.0 * r * peak);
}

// Per-pixel crater frame shared by every cascade.
struct CraterCtx {
    vec3 nrm;      // unit surface normal in lattice axes (the tangent plane the craters live in)
    vec3 inv_t;    // 1 / sqrt(1 - nrm^2): in-plane distance scale toward the lattice cell faces
    vec3 sun_t;    // unit sun direction projected onto the tangent plane
    float tan_sun; // sun elevation slope above that plane (< 0 -> night, shadows skipped)
    float sh_ext;  // reach of rim-shadow tails in crater radii (1.45 .. 2.1, longest at sunrise)
};

CraterCtx crater_ctx(vec3 nrm, vec3 sun) {
    CraterCtx c;
    c.nrm = nrm;
    c.inv_t = inversesqrt(max(1.0 - nrm * nrm, 1e-3));
    float sun_up = dot(sun, nrm);
    vec3 sun_tv = sun - nrm * sun_up;
    float st_len = max(length(sun_tv), 1e-4);
    c.sun_t = sun_tv / st_len;
    c.tan_sun = sun_up / st_len;
    c.sh_ext = (c.tan_sun > -0.06) ? clamp(1.0 + 0.085 / max(c.tan_sun, 0.02), 1.45, 2.1) : 1.45;
    return c;
}

// The crater of one lattice cell: `q` = shaded point relative to the cell centre (-0.5..0.5).
// The surface inside a cell is (to first order) its tangent plane clipped by the cell. The crater
// sits near the plane point closest to the cell centre (+ in-plane jitter) and its whole influence
// (bowl, rim, shadow tail, ejecta) stays inside the largest disc around that point which fits the
// cell. So a shaded point only ever needs the crater of its own cell (one hash + one splat, no
// neighbourhood search, hash-free early-out), no crater is ever cut by a cell face, and every cell
// the surface crosses carries a full, centred crater.
void crater_splat(vec3 q, vec3 cell_f, ivec3 base, uint salt, CraterCtx c, float fp, float cplx_ok, float dens,
                  float w, inout vec3 grad, inout float vis, inout vec2 tone) {
    float h = dot(c.nrm, q);
    vec3 nh = c.nrm * h;
    vec3 slack = (0.5 - abs(nh)) * c.inv_t;
    float r_max = min(slack.x, min(slack.y, slack.z));
    vec3 xc = q - nh;
    float dc2 = dot(xc, xc);
    float rm2 = r_max * r_max;
    if (r_max < 0.02 || dc2 >= rm2) {
        return;
    }
    uint n = crater_hash(ivec3(cell_f) + base) ^ salt;
    uint m = n * 747796405u + 2891336453u;
    m ^= m >> 16u;
    // Regional saturation: a crater only exists where the local crater density `dens` exceeds its
    // own threshold -> crowded old highlands, sparse young plains, half-buried ghosts in between
    float keep = (dens - float(m >> 20u) * (1.0 / 4096.0)) * 5.0 + 0.5;
    if (keep <= 0.0) {
        return;
    }
    vec3 rnd = crater_unpack(n);
    // Power-law size distribution: many small craters, few large ones
    float rad_u = float(m & 1023u) * (1.0 / 1024.0);
    float rad = r_max * (0.20 + 0.385 * rad_u * rad_u);
    vec3 jit = rnd - 0.5;
    jit -= c.nrm * dot(c.nrm, jit);
    // The jitter keeps bowl + rim apron (1.7 radii with the widest wobble) inside the disc
    vec3 x = xc - jit * ((r_max - 1.70 * rad) * 1.15);
    float d2 = dot(x, x);
    // Erosion age: most craters are old, shallow and soft; a few are deep, fresh and razor-sharp
    uint age = (m >> 10u) & 1023u;
    // Influence radius: the rare fresh ray systems reach 3.8 radii, old craters only their
    // rim-shadow tail. Craters smaller than ~1 px are dropped analytically (zero shimmer).
    float ext = rad * ((age > 920u) ? 3.8 : c.sh_ext);
    if (d2 >= ext * ext || rad < 1.2 * fp) {
        return;
    }
    float youth = float(age) * (1.0 / 1024.0);
    float old = 1.0 - youth;
    float fresh = smoothstep(0.90, 0.96, youth);
    // Oblique impacts: squash the crater along a random in-plane axis (up to ~1.3 : 1)
    vec3 e_dir = jit * inversesqrt(max(dot(jit, jit), 1e-6));
    float ecc = 0.30 * rnd.z * rnd.z;
    x += e_dir * (dot(x, e_dir) * ecc);
    d2 = dot(x, x);
    float d = sqrt(d2);
    vec3 u = x / max(d, 1e-5);
    float a1 = dot(u, vec3(0.36, 0.48, 0.80));
    float a2 = dot(u, vec3(-0.80, 0.60, 0.05));
    // Non-circular rim: low-order angular wobble of the crater radius (2nd + 3rd harmonics) that
    // grows with age -> slumped, scalloped old rims next to near-perfect fresh bowls
    float wob = (1.0 + 1.6 * old) * (0.18 * (rnd.x - 0.5) * a1 * a2 + 0.045 * (rnd.y - 0.5) * a1 * (4.0 * a1 * a1 - 3.0));
    float rw = rad * (1.0 + wob);
    float r = d / rw;
    // Safety fade at the cell faces (strongly curved or rough surface inside one cell) x per-crater
    // sub-pixel fade x regional ghosting
    vec3 e3 = 0.5 - abs(q);
    float edge = min(min(e3.x, min(e3.y, e3.z)) * 33.0, 1.0);
    edge *= min(rad / fp * 0.45 - 0.54, 1.0) * min(keep, 1.0);
    float we = w * edge;
    float cplx = cplx_ok * step(0.34, rad_u * rad_u);
    float relief = 0.28 + 0.72 * youth;
    float u2 = fract(rnd.x * 13.7 + rnd.z * 5.3);
    float h0 = 0.0;
    if (r < 1.45) {
        vec2 pr = crater_profile(r, cplx);
        // Infill: simple craters range from deep bowls to dust-filled flat-floored pans
        float floor_h = -0.235 * mix(0.22, 1.0, u2);
        if (cplx < 0.5 && pr.x < floor_h) {
            pr = vec2(floor_h, 0.0);
        }
        // Erosion rounds the rim crest of old craters; fresh rims stay knife-sharp
        pr.y *= clamp(abs(r - 1.0) / (0.36 * old * old + 1e-3), 0.0, 1.0);
        pr *= relief;
        h0 = pr.x;
        grad += (u + e_dir * (dot(u, e_dir) * ecc)) * (we * pr.y);
        // Young craters expose bright wall + rim material; old floors collect darker or paler
        // dust, big complex craters are flooded with dark melt
        float floor_m = clamp(1.75 - 1.85 * r, 0.0, 1.0);
        tone.x += we * youth * youth * 0.60 * clamp(1.0 - abs(r - 0.82) * 2.3, 0.0, 1.0);
        tone.y += we * floor_m * mix(old * (u2 - 0.42) * 1.5, 1.0 - fresh, cplx);
    }
    if (fresh > 0.0) {
        // Fresh impacts: bright ejecta blanket and long uneven radial rays (fading at the disc edge)
        float ray = sin(a1 * 9.0 + rnd.x * 50.0) * sin(a2 * 7.0 + rnd.z * 50.0);
        float reach = mix(1.6, 3.8, 0.5 + 0.5 * sin(a1 * 5.0 + a2 * 3.0 + rnd.y * 50.0));
        float streak = smoothstep(0.50, 1.0, ray) * smoothstep(0.95, 1.20, r) * (1.0 - smoothstep(1.0, reach, r));
        float blanket = smoothstep(0.55, 1.0, r) * (1.0 - smoothstep(1.0, 2.2, r));
        float fringe = 1.0 - smoothstep(0.45, 1.0, dc2 / rm2);
        tone.x += we * fringe * fresh * (0.70 * blanket + 0.95 * streak);
    }
    // Horizon ray-march of this crater's own relief toward the sun -> razor-sharp raking shadows.
    // Complex craters take 4 steps (rim crest, upper wall, floor edge, closest approach to the
    // central peak). A simple bowl is convex along any chord, so its rim crest IS the exact horizon
    // and one step suffices. Skipped whenever the sun stands higher than the steepest wall.
    if (r < c.sh_ext && c.tan_sun > -0.06 && c.tan_sun < 0.88 * relief + 0.08) {
        // The sun ray in the squashed crater frame (parameter s stays in true lattice units)
        vec3 sun_e = c.sun_t + e_dir * (dot(c.sun_t, e_dir) * ecc);
        float qa = dot(sun_e, sun_e);
        float b = dot(x, sun_e);
        float cq = d2 - rw * rw;
        float disc = b * b - qa * cq;
        if (disc > 0.0 && (cq < 0.0 || b < 0.0)) {
            float sq = sqrt(disc);
            float s_far = ((cq < 0.0) ? (sq - b) : (-b - sq)) / qa;
            if (s_far > 1e-4) {
                // Rim crest: profile(1) = rim height
                float hz = (mix(0.075, 0.055, cplx) * relief - h0) * rw / s_far;
                if (cplx > 0.5) {
                    vec3 s = vec3(0.70, 0.40, clamp(-b / (qa * s_far), 0.10, 0.92)) * s_far;
                    for (int j = 0; j < 3; ++j) {
                        float hj = crater_profile(length(x + sun_e * s[j]) / rw, cplx).x * relief;
                        hz = max(hz, (hj - h0) * rw / s[j]);
                    }
                }
                float pen = 0.018 + 1.2 * fp / rad;
                // Rim shadows thrown outside the bowl stay short tails (no hard strips at the
                // terminator) and dissolve before they reach the edge of the crater's disc
                float tail = (cq < 0.0) ? 1.0
                           : (1.0 - smoothstep(1.0, 2.1, r)) * (1.0 - smoothstep(0.60, 1.0, dc2 / rm2));
                vis *= 1.0 - edge * tail * smoothstep(c.tan_sun - pen, c.tan_sun + pen, hz);
            }
        }
    }
}

// One cascade of lattice craters (one crater per lattice cell the surface crosses -> seamless).
//   p / base : lattice-space position (1 unit = 1 crater cell) + exact integer lattice origin
//   fp       : pixel footprint in lattice units (analytic penumbra / anti-aliasing width)
//   cplx_ok  : 1 -> large craters of this cascade are complex (terraced, central peak)
//   dense    : 1 -> a second, half-cell-shifted crater lattice doubles the density, 0 -> one
//   dens     : regional crater saturation 0..1 (fraction of the lattice cells that carry a crater)
//   w        : analytic cascade fade weight (0 -> cascade contributes nothing)
// Accumulates: grad = d(height)/d(pos) (dimensionless slope), lit = directional self-shadow
// visibility, tone.x = bright wall / ejecta / ray material, tone.y = floor dust (+dark, -pale).
void crater_cascade(vec3 p, ivec3 base, CraterCtx c, float fp, float cplx_ok, float dense, float dens, float w,
                    inout vec3 grad, inout float lit, inout vec2 tone) {
    float vis = 1.0;
    vec3 fl = floor(p);
    crater_splat(p - fl - 0.5, fl, base, 0u, c, fp, cplx_ok, dens, w, grad, vis, tone);
    if (dense > 0.5) {
        fl = floor(p + 0.5);
        crater_splat(p - fl, fl, base, 2654435769u, c, fp, cplx_ok, dens, w, grad, vis, tone);
    }
    lit *= mix(1.0, vis, w);
}

// Screen-space height-gradient bump perturbation (analytically AA-clamped)
vec3 perturb_normal_from_height(float h_sig, vec3 geom_n, vec3 world_pos, float amp) {
    float dh_dx = dFdx(h_sig);
    float dh_dy = dFdy(h_sig);
    vec3 dp_dx = dFdx(world_pos);
    vec3 dp_dy = dFdy(world_pos);
    vec3 r1 = cross(dp_dy, geom_n);
    vec3 r2 = cross(geom_n, dp_dx);
    float det = dot(dp_dx, r1);
    float abs_det = abs(det);
    if (abs_det < 1e-6) {
        return geom_n;
    }
    vec3 grad = sign(det) * (dh_dx * r1 + dh_dy * r2) / abs_det;
    float pixel_span = max(length(dp_dx) + length(dp_dy), 0.15);
    vec3 delta = -grad * (pixel_span * 0.42 * amp);
    float dlen = length(delta);
    if (dlen > 0.55) {
        delta *= (0.55 / dlen);
    }
    return normalize(geom_n + delta);
}

// 3x3 PCF directional shadow lookup matching GlSceneRenderer shadow map convention
float sample_shadow_pcf(vec4 light_pos, vec3 n, vec3 l) {
    if (u_shadow_enabled < 0.5) {
        return 1.0;
    }
    vec3 proj = light_pos.xyz / max(light_pos.w, 1e-5) * 0.5 + 0.5;
    if (proj.z > 1.0 || proj.z < 0.0 || proj.x < 0.0 || proj.x > 1.0 || proj.y < 0.0 || proj.y > 1.0) {
        return 1.0;
    }
    float ndotl = max(dot(n, l), 0.0);
    float bias = max(0.0018 * (1.0 - ndotl), 0.0005);
    vec2 texel = 1.0 / vec2(textureSize(u_shadow_map, 0));
    float shadow = 0.0;
    for (int y = -1; y <= 1; ++y) {
        for (int x = -1; x <= 1; ++x) {
            float d = texture(u_shadow_map, proj.xy + vec2(float(x), float(y)) * texel * 1.15).r;
            shadow += (proj.z - bias <= d) ? 1.0 : 0.0;
        }
    }
    shadow /= 9.0;
    vec2 edge_d = min(proj.xy, vec2(1.0) - proj.xy);
    float edge_fade = smoothstep(0.0, 0.06, min(edge_d.x, edge_d.y));
    return mix(1.0, shadow, edge_fade);
}

void main() {
    vec3 geom_n = normalize(v_world_normal);
    vec3 up_dir = normalize(v_up_dir);
    vec3 to_cam = u_camera_pos - v_world_pos;
    float cam_dist = length(to_cam);
    vec3 view_dir = to_cam / max(cam_dist, 1e-4);
    vec3 sun_dir = normalize(u_sun_dir);
    vec3 half_v = normalize(sun_dir + view_dir);

    vec3 albedo = v_color.rgb;
    float ocean_depth = clamp(v_color.a, 0.0, 1.0);
    float slope = clamp(v_meta.x, 0.0, 1.0);
    float polar_ice = clamp(v_meta.y, 0.0, 1.0);

    float ndotl_sphere = dot(up_dir, sun_dir);
    float sun_vis = clamp(u_sun_vis, 0.0, 1.0);
    float shadow = sample_shadow_pcf(v_light_space_pos, geom_n, sun_dir);

    // Exact body-fixed metres relative to the 4096 m lattice origin (sub-millimetre near the camera)
    vec3 bp = u_lattice_lo + u_bf_from_local * v_world_pos;

    // Analytic pixel-footprint anti-aliasing: same metric as fwidth(v_body_pos_m), taken from the
    // precise floating-origin position so it stays clean below the 6 cm float step of body metres.
    float foot_m = max(max(length(dFdx(v_world_pos)), length(dFdy(v_world_pos))), 0.02);
    float pebble_aa = (1.0 - smoothstep(0.10, 0.42, foot_m)) * (1.0 - smoothstep(60.0, 320.0, cam_dist));
    float fine_aa = (1.0 - smoothstep(0.35, 1.7, foot_m)) * (1.0 - smoothstep(220.0, 1400.0, cam_dist));
    float macro_aa = (1.0 - smoothstep(3.5, 14.0, foot_m)) * (1.0 - smoothstep(4000.0, 28000.0, cam_dist));
    float mega_aa = (1.0 - smoothstep(12.0, 48.0, foot_m)) * (1.0 - smoothstep(20000.0, 95000.0, cam_dist));

    // =========================================================================
    // 1. Animated Ocean Water Branch (`ocean_depth > 0.005`)
    // =========================================================================
    if (ocean_depth > 0.005) {
        vec3 up_bf = u_bf_from_local * up_dir;
        float soft_day = smoothstep(-0.14, 0.18, ndotl_sphere) * sun_vis;
        float twilight = exp(-pow((ndotl_sphere + 0.015) / 0.14, 2.0)) * u_atmo_strength;
        vec3 sun_tint = mix(vec3(1.02, 0.97, 0.90), vec3(1.0, 0.48, 0.18), twilight * 0.82);

        // --- Sea state: slowly drifting ~0.5 km wind-gust cells (exact lattice noise). Calm glassy
        //     slicks, ruffled dark cat's-paws and breaking patches instead of one uniform texture;
        //     visible from the deck up to orbit-entry altitudes. ---
        float gust = body_noise(bp + vec3(1.7, 0.0, 1.1) * u_time_s, 512.0);
        float sea = 0.22 + 1.28 * smoothstep(0.24, 0.76, gust);

        // --- 4 directional Gerstner waves (integer wave vectors on the 4096 m lattice: seamless
        //     across lattice re-anchoring, wavelengths ~7..24 m, analytically faded per wave) ---
        float close_w = 1.0 - smoothstep(2500.0, 4000.0, cam_dist);
        vec3 slope_bf = vec3(0.0);
        float pinch = 0.0;
        float crest = 0.0;
        float ripple = 0.5;
        if (close_w > 0.004) {
            const vec3 WAVE_M[4] = vec3[4](
                vec3(131.0, 59.0, -97.0), vec3(-89.0, 167.0, 113.0),
                vec3(223.0, -181.0, 263.0), vec3(-397.0, 313.0, -271.0));
            const vec4 WAVE_AMP = vec4(0.42, 0.30, 0.20, 0.13);
            // |k| (rad/m), wavelength (m) and deep-water omega = sqrt(g |k|) of the four waves
            const vec4 WAVE_K = vec4(0.26592, 0.33810, 0.59738, 0.87989);
            const vec4 WAVE_L = vec4(23.628, 18.584, 10.518, 7.1408);
            const vec4 WAVE_OM = vec4(1.6151, 1.8212, 2.4208, 2.9380);
            // Wave groups: drifting exact-lattice noise wanders each wave's phase and swells its
            // envelope, so four waves read as an irregular sea instead of a regular interference
            // lattice (no extra wave evaluations).
            vec2 grp = vec2(body_noise(bp + vec3(0.9, 0.0, 0.5) * u_time_s, 64.0), gust);
            const vec2 WANDER[4] = vec2[4](vec2(5.2, 9.0), vec2(-4.4, -7.0), vec2(3.6, 13.0), vec2(-4.1, -11.0));
            for (int i = 0; i < 4; ++i) {
                float wl = WAVE_L[i];
                float ww = close_w * (1.0 - smoothstep(0.12 * wl, 0.45 * wl, foot_m));
                if (ww < 0.004) {
                    continue;
                }
                vec3 kv = WAVE_M[i] * (TAU / LATTICE_M);
                float ph = dot(kv, bp) - WAVE_OM[i] * u_time_s + dot(grp, WANDER[i]);
                float amp = WAVE_AMP[i] * ww * sea * (0.50 + ((i < 2) ? grp.x : 1.0 - grp.x));
                float sn = sin(ph);
                slope_bf += kv * (amp * cos(ph));
                pinch += 0.62 * WAVE_K[i] * amp * sn;
                crest += amp * sn;
            }
            // Wind-ripple capillary detail + short cross-chop wavelets whose fronts are shredded by
            // the 2 m ripple noise (irregular glitter facets, not parallel lines)
            if (fine_aa > 0.01) {
                float drift = u_time_s * 0.35;
                float r_a = body_noise(bp + vec3(drift, 0.0, drift * 0.65) * 2.0, 2.0);
                float r_b = body_noise(bp + vec3(-drift * 0.7, drift * 0.4, drift) * 0.5 + 37.0, 0.5);
                ripple = r_a * 0.62 + r_b * 0.38;
                const vec3 CHOP_M[2] = vec3[2](vec3(1531.0, -977.0, 1213.0), vec3(-1117.0, 1873.0, 1429.0));
                float chop = fine_aa * close_w * sea * 0.042;
                for (int i = 0; i < 2; ++i) {
                    vec3 kv = CHOP_M[i] * (TAU / LATTICE_M);
                    float ph = dot(kv, bp) - (5.6 + 1.1 * float(i)) * u_time_s + 7.0 * r_a + 5.0 * grp.x;
                    slope_bf += kv * (chop * cos(ph));
                }
            }
            slope_bf -= up_bf * dot(slope_bf, up_bf);
        }
        vec3 water_n = normalize(up_dir * max(1.0 - pinch, 0.2) - slope_bf * u_bf_from_local);
        water_n = perturb_normal_from_height(ripple * fine_aa, water_n, v_world_pos, 0.20 * fine_aa * sea);

        float ndotl_w = max(dot(water_n, sun_dir), 0.0);
        float ndotv_w = max(dot(water_n, view_dir), 0.02);
        float ndoth_w = max(dot(water_n, half_v), 0.0);
        float vdoth_w = max(dot(view_dir, half_v), 0.0);

        // Fresnel sky reflection + roughness anti-aliased crisp GGX solar glint. Waves too small
        // for the pixel turn into roughness, scaled by the local sea state (glassy slicks stay
        // mirror-sharp, gusty water spreads the glitter path).
        float omv = 1.0 - ndotv_w;
        float fresnel_sky = 0.025 + 0.975 * (omv * omv * omv * omv * omv);
        float rough_w = clamp(0.030 + 0.022 * sea + smoothstep(0.6, 12.0, foot_m) * 0.17 * sea, 0.034, 0.30);
        float a2 = rough_w * rough_w;
        float denom = ndoth_w * ndoth_w * (a2 - 1.0) + 1.0;
        float ggx_d = a2 / (3.14159265 * denom * denom + 1e-5);
        float omvh = 1.0 - vdoth_w;
        float fres_sun = 0.025 + 0.975 * (omvh * omvh * omvh * omvh * omvh);

        // Beer-Lambert depth absorption: red dies first -> turquoise shallows fade to deep indigo.
        // Plankton / sediment drifts tint the water body in the same ~0.5 km cells.
        float depth_m = ocean_depth * 900.0;
        float path_m = depth_m * (1.0 + 1.0 / max(ndotv_w, 0.35));
        vec3 trans = exp(-vec3(0.046, 0.0105, 0.0052) * path_m);
        vec3 seabed = mix(vec3(0.72, 0.68, 0.50), albedo * 2.2, 0.25);
        vec3 deep_scatter = mix(albedo * 0.55, vec3(0.012, 0.045, 0.165), 0.55);
        vec3 body_col = seabed * trans * 0.55 + deep_scatter * (vec3(1.0) - trans);
        body_col *= mix(vec3(1.10, 1.07, 0.98), vec3(0.84, 0.92, 1.04), gust);

        // Every wave facet mirrors its own slice of the sky dome (deep zenith blue .. bright pale
        // horizon), so the swell and chop show as contrast, and ruffled gusty patches read darker
        float refl_up = max(dot(reflect(-view_dir, water_n), up_dir), 0.0);
        float horizon_t = 1.0 - refl_up;
        horizon_t *= horizon_t * horizon_t;
        vec3 sky_refl = mix(u_atmo_tint * 0.52, mix(u_atmo_tint, vec3(0.86, 0.93, 1.0), 0.62), horizon_t)
                      * (0.04 + 0.96 * soft_day);
        vec3 water_body = body_col * (0.03 + (0.22 + 0.72 * ndotl_w) * soft_day * sun_tint * shadow);
        vec3 lit_w = mix(water_body, sky_refl, fresnel_sky * (0.94 - 0.16 * sea));
        lit_w += sun_tint * ggx_d * fres_sun * 0.42 * smoothstep(-0.02, 0.15, ndotl_sphere) * sun_vis * shadow;

        // Animated shoreline surf: the mesh encodes open water as depth >= 0.02, so everything
        // below is the true land-water transition strip. Bands roll up its depth gradient, a
        // solid swash line hugs the waterline, and only the tallest wave groups of the gustiest
        // patches break offshore.
        float shore_band = 1.0 - smoothstep(0.006, 0.0195, ocean_depth);
        float surf = sin(ocean_depth * 1300.0 + u_time_s * 1.35 + ripple * 3.0);
        float foam = shore_band * smoothstep(0.25, 0.90, surf * 0.5 + 0.5 + (ripple - 0.5) * 0.9);
        foam = max(foam, (1.0 - smoothstep(0.004, 0.0075, ocean_depth)) * 0.85);
        foam += smoothstep(0.66, 0.95, crest + (ripple - 0.5) * 0.30) * smoothstep(0.9, 1.3, sea) * 0.45 * close_w;
        vec3 foam_col = vec3(0.86, 0.90, 0.94) * (0.06 + 0.94 * soft_day * sun_tint * (0.35 + 0.65 * shadow));
        lit_w = mix(lit_w, foam_col, clamp(foam, 0.0, 0.92) * (0.35 + 0.65 * (1.0 - smoothstep(1.5, 9.0, foot_m))));

        // Distance aerial haze
        if (u_atmo_strength > 0.05) {
            float alt_den = exp(-max(u_alt_m, 0.0) / 8500.0);
            float fog = clamp((1.0 - exp(-(cam_dist / 38000.0) * (0.16 + 0.84 * alt_den))) * smoothstep(400.0, 5000.0, cam_dist), 0.0, 0.88);
            vec3 haze = mix(u_atmo_tint * 0.85 + vec3(0.10), vec3(0.84, 0.48, 0.24), twilight * 0.65) * (0.04 + 0.96 * soft_day);
            lit_w = mix(lit_w, haze, fog * u_atmo_strength);
        }

        frag_color = vec4(clamp(lit_w, vec3(0.0), vec3(3.6)), 1.0);
        return;
    }

    // =========================================================================
    // 2. Pure Physically-Based Terrain Surface (ZERO spaceship panels/rivets!)
    // =========================================================================
    vec3 final_n = geom_n;
    float height_sig = 0.0;

    // ~0.5 km regolith provinces (exact lattice noise): soft albedo mottling that keeps lunar &
    // planetary surfaces alive from 1-60 km, and the regional crater saturation further below
    float province = body_noise(bp, 512.0);
    albedo *= mix(1.0, 0.80 + 0.40 * province, mega_aa * 0.85);

    // 32 m macro rock strata / dune undulation (analytically AA-faded)
    if (macro_aa > 0.01) {
        float macro_n = body_noise(bp, 32.0);
        height_sig += (macro_n - 0.5) * 0.68 * macro_aa;
        albedo *= mix(1.0, 0.88 + 0.24 * macro_n, macro_aa);

        // Sedimentary rock strata bands on steep slopes (`slope > 0.35`)
        float strata_w = smoothstep(0.30, 0.55, slope) * macro_aa;
        if (strata_w > 0.01) {
            float elev_m = length(v_body_pos_m);
            float strata = sin(elev_m * 0.28 + macro_n * 5.2) * 0.5 + 0.5;
            float strata_fine = sin(elev_m * 1.05 - macro_n * 3.1) * 0.5 + 0.5;
            float band = strata * 0.65 + strata_fine * 0.35 * (1.0 - smoothstep(0.6, 2.4, foot_m));
            albedo *= mix(1.0, 0.82 + 0.30 * band, strata_w * 0.72);
            height_sig += (band - 0.5) * 0.45 * strata_w;
        }

        // Wind-rippled dunes on gentle slopes for Ares (style 1) and scorched/dusty plains (Pyros/Cryon)
        bool is_dune_world = (u_body_style == 1 || (u_body_style == 5 && u_primary_col.r > u_primary_col.b + 0.08));
        if (is_dune_world) {
            float dune_w = (1.0 - smoothstep(0.08, 0.28, slope)) * (1.0 - polar_ice) * macro_aa;
            if (dune_w > 0.01) {
                float ripple = sin((v_body_pos_m.x * 0.14 + v_body_pos_m.z * 0.09) + macro_n * 4.5) * 0.5 + 0.5;
                height_sig += (ripple - 0.5) * 0.38 * dune_w;
                albedo *= mix(1.0, 0.93 + 0.14 * ripple, dune_w * 0.65);
            }
        }
    }

    // 4 m fine regolith + 1 m gravel / micro-pebble detail
    float fine_grain = 0.5;
    if (fine_aa > 0.01) {
        fine_grain = body_noise(bp, 4.0);
        height_sig += (fine_grain - 0.5) * 0.42 * fine_aa;
        albedo *= mix(1.0, 0.94 + 0.12 * fine_grain, fine_aa);
    }
    if (pebble_aa > 0.01) {
        float pebble = body_noise(bp + vec3(17.3, -9.1, 23.7), 1.0);
        height_sig += (pebble - 0.5) * 0.22 * pebble_aa;
        albedo *= mix(1.0, 0.95 + 0.10 * pebble, pebble_aa);
    }

    if (macro_aa > 0.01 || fine_aa > 0.01) {
        float bump_amp = 0.42 * macro_aa + 0.34 * fine_aa;
        final_n = perturb_normal_from_height(height_sig, geom_n, v_world_pos, bump_amp);
    }

    // --- 4-cascade shadowed impact craters: 4096 / 1024 / 256 / 64 m cells (crater diameters
    //     ~3.3 km .. 17 m), fully below the smallest craters baked into the CDLOD geometry ---
    float crater_lit = 1.0;
    float crater_amp = (u_body_style == 4) ? 0.0
                     : ((u_atmo_strength < 0.08) ? 1.0 : ((u_body_style == 1) ? 0.62 : 0.38));
    crater_amp *= 1.0 - 0.55 * polar_ice;
    if (crater_amp > 0.01) {
        CraterCtx cc = crater_ctx(u_bf_from_local * geom_n, u_bf_from_local * sun_dir);
        // Regional crater saturation (1 km exact lattice noise): crowded fields next to bare plains
        // Regional crater saturation: crowded old provinces (the paler ones) next to bare plains
        float crater_dens = 0.38 + 0.62 * smoothstep(0.30, 0.70, province);
        vec3 c_grad = vec3(0.0);
        vec2 c_tone = vec2(0.0);
        // u_lattice_hi is a whole number of 4096 m cells -> exact integer origin of every cascade
        ivec3 hi_cells = ivec3(round(u_lattice_hi * (1.0 / LATTICE_M)));
        const vec4 INV_CELL_M = vec4(1.0 / 4096.0, 1.0 / 1024.0, 1.0 / 256.0, 1.0 / 64.0);
        const vec4 CELL_W = vec4(0.60, 0.85, 1.0, 1.0);
        for (int k = 0; k < 4; ++k) {
            float inv_cell = INV_CELL_M[k];
            float fp = foot_m * inv_cell;
            float w = clamp((0.046 - fp) * 40.0, 0.0, 1.0) * CELL_W[k] * crater_amp;
            if (w > 0.01) {
                crater_cascade(bp * inv_cell + vec3(0.37, 0.11, 0.73) * float(k), hi_cells << (2 * k), cc, fp,
                               (k < 1) ? 1.0 : 0.0, 0.0, crater_dens, w, c_grad, crater_lit, c_tone);
            }
        }
        vec3 g_local = c_grad * u_bf_from_local;
        g_local -= geom_n * dot(g_local, geom_n);
        final_n = normalize(final_n - g_local);
        albedo *= clamp(1.0 + 0.34 * c_tone.x - 0.22 * c_tone.y, 0.66, 1.55);
        crater_lit = mix(1.0, crater_lit, (u_atmo_strength < 0.08) ? 1.0 : 0.82);
    }
    float sun_shadow = shadow * crater_lit;

    // Strictly matte regolith/rock (`metallic = 0.0`), ice slightly smoother (`roughness = 0.25`)
    float ice_hint = clamp((u_primary_col.b + u_primary_col.g) * 0.5 - u_primary_col.r, 0.0, 0.45) * 2.2;
    float ice_mask = clamp(max(polar_ice, ice_hint * (1.0 - slope * 0.6)), 0.0, 1.0);
    float roughness = mix(mix(0.94, 0.86, slope), 0.25, ice_mask);

    float ndotl = max(dot(final_n, sun_dir), 0.0);
    float ndotv = max(dot(final_n, view_dir), 0.02);
    float ndoth = max(dot(final_n, half_v), 0.0);

    // Photometry: Lommel-Seeliger + Hapke opposition surge for airless worlds (Selene, Deimos, Pyros, Cryon, Glacies)
    vec3 lit;
    if (u_atmo_strength < 0.08) {
        float geom_term = smoothstep(-0.025, 0.055, ndotl_sphere) * sun_vis;
        float lommel = (2.0 * ndotl) / (ndotl + ndotv + 0.18);
        // Hapke opposition surge: 1 + B0 / (1 + tan(g/2) / h) where g = phase angle between view & sun
        float cos_g = clamp(dot(view_dir, sun_dir), -1.0, 1.0);
        float tan_hg = sqrt(max(1.0 - cos_g, 0.0) / max(1.0 + cos_g, 1e-3));
        float hapke_surge = 1.0 + 0.52 / (1.0 + tan_hg / 0.065);
        float diff_airless = mix(ndotl, lommel, 0.62) * hapke_surge * geom_term * sun_shadow;

        // Crisp ice-crystal micro-glint on icy moons (Glacies / Cryon / polar caps)
        float ice_spec = 0.0;
        if (ice_mask > 0.05) {
            float glint_n = pow(ndoth, mix(18.0, 72.0, ice_mask));
            float sparkle = 0.65 + 0.70 * smoothstep(0.62, 0.92, fine_grain);
            ice_spec = glint_n * sparkle * ice_mask * 0.34 * geom_term * sun_shadow;
        }

        // Dynamic planet-aware subtle bounce/starlight fill (realistic lunar contrast without chalky washout!)
        vec3 bounce_fill = mix(vec3(0.010, 0.011, 0.014), u_primary_col * 0.045, 0.45 * (0.35 + 0.65 * geom_term));
        bounce_fill *= 0.35 + 0.65 * crater_lit;
        vec3 sun_tint = vec3(1.02, 0.99, 0.95);
        // Compress slightly high airless albedo so craters & lunar maria show rich dramatic relief!
        vec3 airless_albedo = pow(max(albedo, vec3(0.01)), vec3(1.22)) * 0.72;
        lit = airless_albedo * (bounce_fill + diff_airless * 0.94 * sun_tint) + sun_tint * ice_spec;
    } else {
        // Atmospheric world (Terran, Ares, Cythera, Thalassa): soft terminator + warm twilight + sky fill
        float soft_day = smoothstep(-0.14, 0.20, ndotl_sphere) * sun_vis;
        float twilight = exp(-pow((ndotl_sphere + 0.015) / 0.14, 2.0)) * u_atmo_strength;
        vec3 sun_tint = mix(vec3(1.02, 0.97, 0.90), vec3(1.0, 0.48, 0.18), twilight * 0.80);

        // Oren-Nayar-like matte dusty scatter + gentle sky hemisphere bounce tinted by u_atmo_tint
        float wrap_diff = ndotl * (0.94 + 0.06 * (1.0 - ndotv));
        vec3 sky_fill = mix(vec3(0.012, 0.016, 0.024), u_atmo_tint * 0.22, soft_day) * (0.45 + 0.55 * max(dot(final_n, up_dir), 0.0));
        vec3 ground_bounce = albedo * u_primary_col * 0.06 * soft_day;

        // Subtle dielectric GGX sheen ONLY on wet rock / ice (roughness 0.25 on ice, 0.90 matte on rock)
        float a = roughness * roughness;
        float a2 = a * a;
        float d_den = ndoth * ndoth * (a2 - 1.0) + 1.0;
        float spec = (a2 / (3.14159265 * d_den * d_den + 1e-5)) * mix(0.012, 0.04, ice_mask) * ndotl * soft_day * sun_shadow;

        lit = albedo * (sky_fill + ground_bounce + wrap_diff * 1.12 * soft_day * sun_tint * sun_shadow) + sun_tint * spec;

        // Atmospheric distance aerial perspective haze tinted by u_atmo_tint
        float alt_den = exp(-max(u_alt_m, 0.0) / 8500.0);
        float opt_d = (cam_dist / 36000.0) * (0.16 + 0.84 * alt_den);
        float fog = clamp((1.0 - exp(-opt_d)) * smoothstep(300.0, 4800.0, cam_dist), 0.0, 0.88);
        vec3 haze_col = mix(u_atmo_tint * 0.88 + vec3(0.08), vec3(0.86, 0.46, 0.22), twilight * 0.70) * (0.04 + 0.96 * soft_day);
        float luma = dot(lit, vec3(0.2126, 0.7152, 0.0722));
        lit = mix(lit, vec3(luma), fog * 0.18 * u_atmo_strength);
        lit = mix(lit, haze_col, fog * u_atmo_strength);
    }

    // Dynamic inverse-square rocket engine exhaust bounce illumination on landing/ascent
    float eng_power = max(u_engine_light_col.r, max(u_engine_light_col.g, u_engine_light_col.b));
    if (eng_power > 0.001) {
        vec3 to_eng = u_engine_light_pos - v_world_pos;
        float d2 = dot(to_eng, to_eng);
        float atten = 1.0 / (1.0 + d2 / 900.0);
        if (atten > 0.002) {
            vec3 eng_dir = to_eng * inversesqrt(max(d2, 1e-4));
            float eng_ndotl = clamp(dot(final_n, eng_dir) * 0.75 + 0.25, 0.0, 1.0);
            lit += albedo * u_engine_light_col * (atten * eng_ndotl * 2.1);
        }
    }

    frag_color = vec4(clamp(lit, vec3(0.0), vec3(3.6)), 1.0);
}
