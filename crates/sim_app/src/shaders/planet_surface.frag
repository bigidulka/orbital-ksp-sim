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
uniform vec4 u_time_s; // low-frequency path xy, fine noise path zw
uniform vec4 u_wave_phase;
uniform vec4 u_chop_phase;
uniform float u_atmo_strength;
uniform vec3 u_atmo_tint;
uniform vec3 u_primary_col;
uniform int u_body_style;
uniform int u_planet_seed;
uniform vec3 u_pad_dir;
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
    uint n = uint(u_planet_seed) ^ (uint(c.x) * 1597334673u) ^ (uint(c.y) * 3812015801u) ^ (uint(c.z) * 2798796415u);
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
    vec3 x = xc - jit * max(r_max - 1.50 * rad, 0.0) * 1.24;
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
    // Non-circular rim: low-order angular wobble (2nd, 3rd & subtle 4th harmonics) that grows
    // with age -> slumped, scalloped old rims next to crisp, varied fresh bowls.
    float wob = (1.0 + 1.8 * old) * (
        0.21 * (rnd.x - 0.5) * a1 * a2
        + 0.055 * (rnd.y - 0.5) * a1 * (4.0 * a1 * a1 - 3.0)
        + 0.028 * (rnd.z - 0.5) * sin(a2 * 5.0 + rnd.x * 19.0)
    );
    float rw = rad * (1.0 + wob);
    float r = d / rw;
    // Safety fade at the cell faces (strongly curved or rough surface inside one cell) x per-crater
    // sub-pixel fade x regional ghosting
    vec3 e3 = 0.5 - abs(q);
    float edge = min(min(e3.x, min(e3.y, e3.z)) * 33.0, 1.0);
    edge *= min(rad / fp * 0.45 - 0.54, 1.0) * min(keep, 1.0);
    float we = w * edge;
    float cplx = cplx_ok * step(0.34, rad_u * rad_u);
    float u2 = fract(rnd.x * 13.7 + rnd.z * 5.3);
    float relief = (0.40 + 0.72 * youth) * (0.84 + 0.32 * u2);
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
                float pen = 0.005 + 0.49 * fp / rad;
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
        // The second layer must not put every crater halfway between the first ones.
        vec3 shifted = p + vec3(0.271, 0.673, 0.439);
        fl = floor(shifted);
        crater_splat(shifted - fl - 0.5, fl, base, 2654435769u, c, fp, cplx_ok, dens, w, grad, vis, tone);
    }
    lit *= mix(1.0, vis, smoothstep(0.0, 0.68, w));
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

// Integrate an exponential atmospheric column from the ground to the
// viewer. At orbital altitude the vacuum segment adds no further haze.
// The curvature term bounds the tangent path near the horizon.
float aerial_haze(float dist_m, float mu) {
    float altitude = max(0.0, u_alt_m);
    float h = (u_body_style == 1) ? 5700.0 : 8500.0;
    float column = h * (1.0 - exp(-altitude / h));
    float path = min(dist_m, column / sqrt(max(mu, 0.0) * max(mu, 0.0) + 0.012));
    path = mix(dist_m, path, smoothstep(0.25 * h, 2.5 * h, altitude));
    float extinction = (u_body_style == 1) ? (1.0 / 52000.0) : (1.0 / 43000.0);
    return min(0.87, (1.0 - exp(-path * extinction)) * smoothstep(350.0, 4500.0, dist_m));
}

// A 2.4 km cloud deck, sampled along the camera and sunlight rays respectively.
// Global body-fixed coordinates prevent the projected pattern from sliding on camera cuts.
float weather(vec3 q) {
    q += vec3(3.2, 0.2, -1.7) * u_time_s.x + vec3(1.7, 0., 3.2) * u_time_s.y;
    vec3 field = q * vec3(0.000034,0.000052,0.000030);
    float broad = lattice_noise(field,ivec3(0));
    field.z += (broad-0.5)*1.3;
    float front = lattice_noise(field*3.1,ivec3(0));
    float cells = lattice_noise(field*12.7,ivec3(0));
    float tufts = lattice_noise(field*39.0,ivec3(0));
    return smoothstep(0.49,0.71,0.34*broad+0.29*front+0.24*cells+0.13*tufts);
}

vec3 cloud_deck(vec3 ground, vec3 point, vec3 up, vec3 view, vec3 sun) {
    if (u_body_style != 0 || u_alt_m < 2200.0) return ground;
    float day = smoothstep(-0.10, 0.24, dot(up, sun));
    float fade = smoothstep(2200.0, 9500.0, u_alt_m) * smoothstep(0.015, 0.22, dot(up, view));
    vec3 view_bf = u_bf_from_local * view;
    vec3 sun_bf = u_bf_from_local * sun;
    float inv_v = 1.0 / max(dot(up, view), 0.18);
    vec3 offset = sun_bf / max(dot(up, sun), 0.16);

    // Lower cumulus billow deck (~2.0 km) + upper anvil/cirrus relief (~3.1 km)
    vec3 along_lo = point + 2000.0 * view_bf * inv_v;
    vec3 along_hi = point + 3100.0 * view_bf * inv_v;
    float occ = weather(point + 2100.0 * offset);
    float cov_lo = weather(along_lo);
    float cov_hi = weather(along_hi + vec3(190.0, -70.0, 140.0)) * 0.72;
    float edge_lo = weather(along_lo + 480.0 * offset);
    float cover = clamp(max(cov_lo, cov_hi * 0.85), 0.0, 1.0);

    // Directional slope shading + forward sun silver-lining for volumetric cloud tops
    float lit_slope = clamp(0.46 + 1.55 * (cov_lo - edge_lo) + 0.36 * cov_hi, 0.0, 1.0);
    float silver = pow(max(dot(-view, sun), 0.0), 6.0) * (1.0 - cov_lo * 0.55) * 0.42;
    float twilight = exp(-pow((dot(up, sun) + 0.01) / 0.14, 2.0));
    vec3 shadow_col = mix(vec3(0.24, 0.33, 0.48), vec3(0.32, 0.28, 0.36), twilight * 0.65);
    vec3 crown_col = mix(vec3(1.12, 1.09, 1.05), vec3(1.18, 0.78, 0.50), twilight * 0.72);
    vec3 cloud_col = mix(shadow_col, crown_col, lit_slope) * (0.014 + day) + crown_col * silver * day;
    return mix(ground * (1.0 - 0.48 * occ * fade * day), cloud_col, 0.92 * fade * cover);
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
    float ocean_depth = v_color.a;
    float slope = clamp(v_meta.x, 0.0, 1.0);
    float polar_ice = clamp(v_meta.y, 0.0, 1.0);

    float ndotl_sphere = dot(up_dir, sun_dir);
    // The local horizon can hide the sun at the vessel while the far terrain is already lit.
    float sun_vis = mix(clamp(u_sun_vis, 0.0, 1.0), 1.0, smoothstep(8000.0, 45000.0, cam_dist));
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
    // 1. Animated Ocean Water Branch. Negative depth is dry ground.
    // =========================================================================
    float coast_width = max(fwidth(ocean_depth), 0.00004);
    // Sub-grid inlet breakup at altitude, fading into the physical waterline
    // on approach. Its amplitude is bounded by the local depth derivative.
    if (abs(ocean_depth) < 0.075 && foot_m > 1.0) {
        float inlet = body_noise(bp, 512.0) + 0.4 * body_noise(bp, 128.0) - 0.7;
        ocean_depth += inlet * min(0.030, 4.5 * coast_width) * smoothstep(1.0, 32.0, foot_m);
    }
    if (ocean_depth > 0.0) {
        vec3 up_bf = u_bf_from_local * up_dir;
        float soft_day = smoothstep(-0.14, 0.18, ndotl_sphere) * sun_vis;
        float twilight = exp(-pow((ndotl_sphere + 0.015) / 0.14, 2.0)) * u_atmo_strength;
        vec3 sun_tint = mix(vec3(1.02, 0.97, 0.90), vec3(1.0, 0.48, 0.18), twilight * 0.82);

        // --- Sea state: slowly drifting ~0.5 km wind-gust cells (exact lattice noise). Calm glassy
        //     slicks, ruffled dark cat's-paws and breaking patches instead of one uniform texture;
        //     visible from the deck up to orbit-entry altitudes. ---
        float gust = body_noise(bp + vec3(1.7, 0.0, 1.1) * u_time_s.x + vec3(-1.1,0.,1.7) * u_time_s.y, 512.0);
        float sea = 0.28 + 0.76 * smoothstep(0.24, 0.76, gust);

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
            const vec4 WAVE_AMP = vec4(0.24, 0.17, 0.095, 0.052);
            // |k| (rad/m), wavelength (m) and deep-water omega = sqrt(g |k|) of the four waves
            const vec4 WAVE_K = vec4(0.26592, 0.33810, 0.59738, 0.87989);
            const vec4 WAVE_L = vec4(23.628, 18.584, 10.518, 7.1408);
            // WAVE_RATES are integrated from f64 mission time on the CPU.
            // Wave groups: drifting exact-lattice noise wanders each wave's phase and swells its
            // envelope, so four waves read as an irregular sea instead of a regular interference
            // lattice (no extra wave evaluations).
            vec2 grp = vec2(body_noise(bp + vec3(0.9, 0.0, 0.5) * u_time_s.z + vec3(-0.5,0.,0.9) * u_time_s.w, 64.0), gust);
            const vec2 WANDER[4] = vec2[4](vec2(5.2, 9.0), vec2(-4.4, -7.0), vec2(3.6, 13.0), vec2(-4.1, -11.0));
            for (int i = 0; i < 4; ++i) {
                float wl = WAVE_L[i];
                float ww = close_w * (1.0 - smoothstep(0.12 * wl, 0.45 * wl, foot_m));
                if (ww < 0.004) {
                    continue;
                }
                vec3 kv = WAVE_M[i] * (TAU / LATTICE_M);
                float ph = dot(kv, bp) - u_wave_phase[i] + dot(grp, WANDER[i]);
                float amp = WAVE_AMP[i] * ww * sea * (0.50 + ((i < 2) ? grp.x : 1.0 - grp.x));
                float sn = sin(ph);
                slope_bf += kv * (amp * cos(ph));
                pinch += 0.62 * WAVE_K[i] * amp * sn;
                crest += amp * sn;
            }
            // Wind-ripple capillary detail + short cross-chop wavelets whose fronts are shredded by
            // the 2 m ripple noise (irregular glitter facets, not parallel lines)
            if (fine_aa > 0.01) {
                vec2 drift = u_time_s.zw * 0.35;
                float r_a = body_noise(bp + vec3(drift.x, drift.y, drift.x * 0.65) * 2.0, 2.0);
                float r_b = body_noise(bp + vec3(-drift.x * 0.7 + drift.y, drift.x * 0.4, drift.x + drift.y * 0.7) * 0.5 + 37.0, 0.5);
                ripple = r_a * 0.62 + r_b * 0.38;
                const vec3 CHOP_M[2] = vec3[2](vec3(1531.0, -977.0, 1213.0), vec3(-1117.0, 1873.0, 1429.0));
                float chop = fine_aa * close_w * sea * 0.017;
                for (int i = 0; i < 2; ++i) {
                    vec3 kv = CHOP_M[i] * (TAU / LATTICE_M);
                    float ph = dot(kv, bp) - u_chop_phase[i] + 7.0 * r_a + 5.0 * grp.x;
                    slope_bf += kv * (chop * cos(ph));
                }
            }
            slope_bf -= up_bf * dot(slope_bf, up_bf);
        }
        vec3 water_n = normalize(up_dir * max(1.0 - pinch, 0.2) - slope_bf * u_bf_from_local);
        water_n = perturb_normal_from_height(ripple * fine_aa, water_n, v_world_pos, 0.085 * fine_aa * sea);

        float ndotl_w = max(dot(water_n, sun_dir), 0.0);
        float ndotv_w = max(dot(water_n, view_dir), 0.02);
        float ndoth_w = max(dot(water_n, half_v), 0.0);
        float vdoth_w = max(dot(view_dir, half_v), 0.0);

        // Fresnel sky reflection + roughness anti-aliased crisp GGX solar glint. Waves too small
        // for the pixel turn into roughness, scaled by the local sea state (glassy slicks stay
        // mirror-sharp, gusty water spreads the glitter path).
        // Unresolved slopes average over many facets at grazing incidence.
        // Limiting reflection to the mean horizon avoids bright stripes
        // whenever an individual normal points away from the viewer.
        float mean_v = max(dot(up_dir,view_dir),0.0);
        float omv = 1.0 - mix(mean_v, ndotv_w, 0.34);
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
        vec3 sky_refl = mix(u_atmo_tint * 0.32, mix(u_atmo_tint, vec3(0.50, 0.72, 0.92), 0.58), horizon_t)
                      * (0.04 + 0.96 * soft_day);
        vec3 water_body = body_col * (0.03 + (0.22 + 0.72 * ndotl_w) * soft_day * sun_tint * shadow);
        vec3 lit_w = mix(water_body, sky_refl, fresnel_sky * (0.78 - 0.14 * sea));
        float aerial = smoothstep(6500.0,42000.0,u_alt_m);
        float glint = exp(-48.*max(0.,1.-dot(half_v,up_dir)));
        lit_w *= mix(vec3(1.),vec3(0.58,0.71,0.85),aerial);
        lit_w += vec3(1.16,1.04,0.82) * glint * aerial * soft_day * (0.74+0.38*gust);
        lit_w += sun_tint * min(ggx_d * fres_sun * 0.36, 1.80) * smoothstep(-0.02, 0.15, ndotl_sphere) * sun_vis * shadow;

        // Soft shoreline surf foam by ocean depth + light foamy crests on Gerstner waves.
        // Suppress sub-pixel surf as the coast recedes.
        float shore_band = 1.0 - smoothstep(0.10, 1.65, depth_m);
        float lace = smoothstep(0.14, 0.80, ripple + 0.16 * sin(u_chop_phase.z + gust * 14.0));
        float foam = shore_band * lace * (1.0 - smoothstep(1.8, 18.0, foot_m));
        foam += smoothstep(0.30, 0.55, crest + (ripple - 0.5) * 0.32)
            * smoothstep(0.76, 1.02, sea) * 0.34 * close_w;
        vec3 foam_col = vec3(0.88, 0.92, 0.96) * (0.06 + 0.94 * soft_day * sun_tint * (0.35 + 0.65 * shadow));
        lit_w = mix(lit_w, foam_col, clamp(foam, 0.0, 0.92) * (0.38 + 0.62 * (1.0 - smoothstep(1.5, 10.0, foot_m))));

        // Distance aerial haze
        if (u_atmo_strength > 0.05) {
            float fog = aerial_haze(cam_dist, dot(up_dir,view_dir));
            vec3 haze = mix(u_atmo_tint * 0.85 + vec3(0.10), vec3(0.84, 0.48, 0.24), twilight * 0.65) * (0.04 + 0.96 * soft_day);
            lit_w = mix(lit_w, haze, fog * u_atmo_strength);
        }

        lit_w = cloud_deck(lit_w,bp+u_lattice_hi,up_dir,view_dir,sun_dir);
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

    // 32 m macro rock strata / ridged slope fractures / dune undulation (analytically AA-faded)
    float ridge_mask = smoothstep(0.14, 0.42, slope);
    if (macro_aa > 0.01) {
        float macro_n = body_noise(bp, 32.0);
        float macro_ridge = 1.0 - abs(body_noise(bp + vec3(-41.0, 17.0, 29.0), 32.0) * 2.0 - 1.0);
        macro_ridge *= macro_ridge;
        height_sig += ((macro_n - 0.5) * 0.68 + (macro_ridge - 0.45) * 0.58 * ridge_mask) * macro_aa;
        albedo *= mix(1.0, 0.86 + 0.28 * macro_n, macro_aa);
        albedo *= mix(1.0, 0.82 + 0.34 * macro_ridge, macro_aa * ridge_mask * 0.65);

        // Sedimentary rock strata bands on steep slopes (`slope > 0.28`)
        float strata_w = smoothstep(0.26, 0.52, slope) * macro_aa;
        if (strata_w > 0.01) {
            float elev_m = length(v_body_pos_m);
            float strata = sin(elev_m * 0.28 + macro_n * 5.2) * 0.5 + 0.5;
            float strata_fine = sin(elev_m * 1.05 - macro_n * 3.1) * 0.5 + 0.5;
            float band = strata * 0.62 + strata_fine * 0.38 * (1.0 - smoothstep(0.6, 2.4, foot_m));
            albedo *= mix(1.0, 0.78 + 0.36 * band, strata_w * 0.78);
            height_sig += (band - 0.5) * 0.55 * strata_w;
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

    // 4 m fine regolith + ridged scree + 1 m gravel / micro-pebble detail
    float fine_grain = 0.5;
    if (fine_aa > 0.01) {
        fine_grain = body_noise(bp, 4.0);
        float fine_ridge = 1.0 - abs(fine_grain * 2.0 - 1.0);
        height_sig += ((fine_grain - 0.5) * 0.44 + (fine_ridge - 0.5) * 0.32 * ridge_mask) * fine_aa;
        albedo *= mix(1.0, 0.92 + 0.16 * mix(fine_grain, fine_ridge, ridge_mask * 0.6), fine_aa);
    }
    if (pebble_aa > 0.01) {
        float pebble = body_noise(bp + vec3(17.3, -9.1, 23.7), 1.0);
        height_sig += (pebble - 0.5) * 0.26 * pebble_aa;
        albedo *= mix(1.0, 0.94 + 0.12 * pebble, pebble_aa);
    }

    if (macro_aa > 0.01 || fine_aa > 0.01) {
        float bump_amp = (0.46 * macro_aa + 0.38 * fine_aa) * (1.0 + 0.45 * ridge_mask);
        final_n = perturb_normal_from_height(height_sig, geom_n, v_world_pos, bump_amp);
    }

    // --- 4-cascade shadowed impact craters: 4096 / 1024 / 256 / 64 m cells (crater diameters
    //     ~3.3 km .. 17 m), fully below the smallest craters baked into the CDLOD geometry ---
    float crater_lit = 1.0;
    float crater_amp = (u_body_style == 4 || u_body_style == 0) ? 0.0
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
                vec3 bend = vec3(province - 0.5, body_noise(bp, 1024.0) - 0.5, body_noise(bp, 2048.0) - 0.5);
                vec3 pos = bp * inv_cell + vec3(0.37, 0.11, 0.73) * float(k) + bend * min(0.34, inv_cell * 120.0);
                crater_cascade(pos, hi_cells << (2 * k), cc, fp,
                               (k < 1) ? 1.0 : 0.0, (k == 1 || k == 3) ? 1.0 : 0.0, crater_dens, w, c_grad, crater_lit, c_tone);
            }
        }
        vec3 g_local = c_grad * u_bf_from_local;
        g_local -= geom_n * dot(g_local, geom_n);
        final_n = normalize(final_n - g_local);
        albedo *= clamp(1.0 + 0.34 * c_tone.x - 0.22 * c_tone.y, 0.66, 1.55);
        crater_lit = mix(1.0, crater_lit, (u_atmo_strength < 0.08) ? 1.0 : 0.82);
    }
    // Paint the facility onto the actual physics surface. No second procedural coastline.
    float flood = 0.0;
    if (u_body_style == 0) {
        vec3 east = cross(vec3(0.0, 1.0, 0.0), u_pad_dir);
        east = dot(east, east) < 1e-8 ? vec3(0.0, 0.0, -1.0) : normalize(east);
        vec3 north = cross(u_pad_dir, east);
        vec3 p = u_lattice_hi + bp;
        // Long, irregular vegetation boundaries around drainage basins.
        // Shift the broad noise by the local province to avoid a checkerboard.
        float basin = body_noise(bp + (province-0.5)*vec3(1620.0,-1440.0,2250.0),4096.0);
        float canopy = smoothstep(0.36,0.65,basin*0.68 + province*0.32 - slope*0.7);
        float grass = mix(0.82,1.04,province);
        vec3 biome = mix(vec3(1.07,0.84,0.69),vec3(0.48,0.57,0.66),canopy) * grass;
        albedo *= mix(biome,vec3(1.0),max(polar_ice,smoothstep(0.24,0.60,slope)));
        if (dot(normalize(p), u_pad_dir) > 0.99999) {
            vec2 en = vec2(dot(p, east), dot(p, north));
            float dist = length(en);
            if (dist < 420.0) {
                float e = en.x, n = en.y;
                float octagon = max(max(abs(e), abs(n)), (abs(e) + abs(n)) * 0.7071);
                float apron = 1.0 - smoothstep(39.0, 44.0, octagon);
                float road = (1.0 - smoothstep(10.0, 13.0, abs(e))) * smoothstep(-8.0, 8.0, n) * (1.0 - smoothstep(184.0, 201.0, n));
                float tread = (1.0 - smoothstep(1.8, 3.2, abs(abs(e) - 4.4))) * road;
                float spur = smoothstep(-265.0, -245.0, e) * (1.0 - smoothstep(-20.0, 0.0, e)) * (1.0 - smoothstep(4.2, 6.2, abs(n - 185.0)));
                float plaza = 1.0 - smoothstep(48.0, 62.0, max(abs(e) * 0.92, abs(n - 185.0)));
                float array_pad = 1.0 - smoothstep(22.0, 30.0, length(en - vec2(-275.0, 185.0)));
                float paving = max(max(apron, plaza), max(array_pad, max(road, spur)));
                float joint = min(abs(fract(en.x * 0.20) - 0.5), abs(fract(en.y * 0.20) - 0.5));
                float grout = (1.0 - smoothstep(0.003, 0.009, joint)) * pebble_aa;
                vec3 concrete = vec3(0.37, 0.36, 0.34) * (0.90 + fine_grain * 0.17 - 0.30 * grout - 0.26 * tread);
                albedo = mix(albedo, concrete, paving);
                vec2 m = abs(en) - 34.0;
                flood = (1.0 - smoothstep(-0.04, 0.08, ndotl_sphere))
                      * (0.56 / (1.0 + dot(m, m) / 520.0) + 0.90 * exp(-dist * dist / 1450.0))
                      * (1.0 - smoothstep(65.0, 110.0, dist));
            }
        }
    }
    // The low solar disc slips behind the local terrain tangent. Preserve
    // penumbra width at subpixel inclinations to avoid shimmering ridges.
    float rock_world = (u_atmo_strength < 0.08 || u_body_style == 1) ? 1.0 : 0.0;
    float aspect = dot(geom_n,sun_dir);
    float solar_width = clamp(0.006 + 0.45 * fwidth(aspect),0.006,0.07);
    float hillside_light = smoothstep(-solar_width,solar_width,aspect);
    float sun_shadow = shadow * crater_lit * mix(1.0,hillside_light,rock_world);
    float ledge = smoothstep(0.06,0.48,slope);
    // Fine-grained occlusion on leeward walls and darker floor regolith.
    float occlusion = mix(1.0,0.36 + 0.64*hillside_light*crater_lit,rock_world);
    albedo *= 1.0 - rock_world * ledge * 0.12;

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
        float diff_airless = mix(ndotl, lommel, 0.33) * hapke_surge * geom_term * sun_shadow;

        // Crisp ice-crystal micro-glint on icy moons (Glacies / Cryon / polar caps)
        float ice_spec = 0.0;
        if (ice_mask > 0.05) {
            float glint_n = pow(ndoth, mix(18.0, 72.0, ice_mask));
            float sparkle = 0.65 + 0.70 * smoothstep(0.62, 0.92, fine_grain);
            ice_spec = glint_n * sparkle * ice_mask * 0.34 * geom_term * sun_shadow;
        }

        // Dynamic planet-aware subtle bounce/starlight fill (realistic lunar contrast without chalky washout!)
        vec3 bounce_fill = mix(vec3(0.010, 0.011, 0.014), u_primary_col * 0.045, 0.45 * (0.35 + 0.65 * geom_term));
        bounce_fill *= (0.25 + 0.55 * crater_lit) * occlusion;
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
        sky_fill *= mix(1.0,0.40,rock_world)*occlusion;
        vec3 ground_bounce = albedo * u_primary_col * 0.06 * soft_day * occlusion;

        // Subtle dielectric GGX sheen ONLY on wet rock / ice (roughness 0.25 on ice, 0.90 matte on rock)
        float a = roughness * roughness;
        float a2 = a * a;
        float d_den = ndoth * ndoth * (a2 - 1.0) + 1.0;
        float spec = (a2 / (3.14159265 * d_den * d_den + 1e-5)) * mix(0.012, 0.04, ice_mask) * ndotl * soft_day * sun_shadow;

        lit = albedo * (sky_fill + ground_bounce + wrap_diff * 1.12 * soft_day * sun_tint * sun_shadow) + sun_tint * spec;

        // Atmospheric distance aerial perspective haze tinted by u_atmo_tint
        float fog = aerial_haze(cam_dist, dot(up_dir,view_dir));
        vec3 haze_col = mix(u_atmo_tint * 0.88 + vec3(0.08), vec3(0.86, 0.46, 0.22), twilight * 0.70) * (0.04 + 0.96 * soft_day);
        float luma = dot(lit, vec3(0.2126, 0.7152, 0.0722));
        lit = mix(lit, vec3(luma), fog * 0.18 * u_atmo_strength);
        lit = mix(lit, haze_col, fog * u_atmo_strength * mix(1.0,0.58,rock_world));
    }

    // Local contact shadows attenuate sky fill as well as direct light at the feet of objects.
    lit += albedo * vec3(1.16, 0.93, 0.67) * flood;
    lit *= mix(1.0, 0.64 + 0.36 * shadow, 1.0 - smoothstep(30.0, 180.0, cam_dist));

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

    lit = cloud_deck(lit,bp+u_lattice_hi,up_dir,view_dir,sun_dir);
    frag_color = vec4(clamp(lit, vec3(0.0), vec3(3.6)), 1.0);
}
