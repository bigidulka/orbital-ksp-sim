#version 330 core
in vec3 v_local_dir;
in vec3 v_world_normal;
in vec3 v_world_pos;

uniform sampler2D u_atlas;
uniform int u_atlas_ready;
uniform sampler2D u_albedo_tex;
uniform sampler2D u_aux_tex;
uniform vec3 u_camera_pos;
uniform vec3 u_sun_dir;
uniform float u_time_s;
uniform vec4 u_orbit_phase;
uniform mat3 u_body_basis;
uniform float u_atmo_strength;
uniform float u_radius;
uniform int u_body_style;
uniform int u_planet_seed;
uniform vec3 u_primary_col;
uniform vec3 u_secondary_col;
uniform vec3 u_atmo_tint;
uniform float u_has_rings;
uniform float u_ring_tilt_rad;

out vec4 frag_color;

const float INV_TAU = 0.15915494309;
const float INV_PI  = 0.31830988618;

vec2 dir_to_equirect(vec3 d) {
    float u = atan(d.z, d.x) * INV_TAU + 0.5;
    float v = asin(clamp(d.y, -1.0, 1.0)) * INV_PI + 0.5;
    return vec2(u, v);
}

// Shared, mipmapped physical elevation. Longitude wraps, latitude clamps at both poles.
vec4 sample_pqs(vec3 n) {
    vec2 uv = dir_to_equirect(n);
    vec2 dx = dFdx(uv), dy = dFdy(uv);
    dx.x -= round(dx.x);
    dy.x -= round(dy.x);
    return textureGrad(u_atlas, uv, dx, dy);
}

// Fast branchless 3D value noise for LEO proximity detail (land ridges + wispy cumulus cloud tops)
float hash31(vec3 p) {
    p = fract(p * vec3(443.8975, 397.2973, 491.1871));
    p += dot(p, p.yzx + 19.19);
    return fract((p.x + p.y) * p.z);
}

float vnoise3(vec3 p) {
    vec3 i = floor(p);
    vec3 f = fract(p);
    f = f * f * (3.0 - 2.0 * f);

    float n000 = hash31(i + vec3(0.0, 0.0, 0.0));
    float n100 = hash31(i + vec3(1.0, 0.0, 0.0));
    float n010 = hash31(i + vec3(0.0, 1.0, 0.0));
    float n110 = hash31(i + vec3(1.0, 1.0, 0.0));
    float n001 = hash31(i + vec3(0.0, 0.0, 1.0));
    float n101 = hash31(i + vec3(1.0, 0.0, 1.0));
    float n011 = hash31(i + vec3(0.0, 1.0, 1.0));
    float n111 = hash31(i + vec3(1.0, 1.0, 1.0));

    float nx00 = mix(n000, n100, f.x);
    float nx10 = mix(n010, n110, f.x);
    float nx01 = mix(n001, n101, f.x);
    float nx11 = mix(n011, n111, f.x);
    float nxy0 = mix(nx00, nx10, f.y);
    float nxy1 = mix(nx01, nx11, f.y);
    return mix(nxy0, nxy1, f.z);
}

// 2 fast octaves of crisp spherical high-frequency noise (zero seam at poles or prime meridian)
float fbm2_detail(vec3 p) {
    float n1 = vnoise3(p);
    float n2 = vnoise3(p * 2.13 + vec3(13.7, -9.2, 5.4));
    return n1 * 0.62 + n2 * 0.38;
}

// 3-octave variant (same value range as fbm4_3d) for the low-frequency airless regolith / maria masks
float fbm3_3d(vec3 p) {
    float v = 0.0;
    float a = 0.565;
    for (int i = 0; i < 3; ++i) {
        v += a * vnoise3(p);
        p = p * 2.07 + vec3(11.3, -7.1, 5.9);
        a *= 0.48;
    }
    return v;
}

// 4-octave seamless 3D spherical FBM for procedural alien worlds (Ares, Cythera, Jovian, Thalassa, moons)
float fbm4_3d(vec3 p) {
    float v = 0.0;
    float a = 0.52;
    for (int i = 0; i < 4; ++i) {
        v += a * vnoise3(p);
        p = p * 2.07 + vec3(11.3, -7.1, 5.9);
        a *= 0.48;
    }
    return v;
}

// -------------------------------------------------------------------------------------------------
// Multi-scale procedural impact craters (KEEP IN SYNC with the identical block in planet_surface.frag)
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
    float relief = (0.28 + 0.72 * youth) * (0.84 + 0.32 * u2);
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
        // The second layer must not put every crater halfway between the first ones.
        vec3 shifted = p + vec3(0.271, 0.673, 0.439);
        fl = floor(shifted);
        crater_splat(shifted - fl - 0.5, fl, base, 2654435769u, c, fp, cplx_ok, dens, w, grad, vis, tone);
    }
    lit *= mix(1.0, vis, w);
}

// Up-to-4-cascade body-fixed crater field on the unit sphere (`freqs` = lattice cells per planet
// radius, first `cascades` entries used; cascades >= `dense_from` carry two craters per cell;
// `cplx_ok` = 1 lets the largest cascade grow terraced complex craters with central peaks).
// Each cascade fades analytically with the pixel footprint `dir_fw` (radians), so nothing shimmers
// from orbit, in the map view or as a sky neighbour.
void crater_field(vec3 n_obj, vec3 sun_dir, float dir_fw, vec4 freqs, int cascades, int dense_from,
                  float cplx_ok, float dens, float amp, out vec3 grad, out float lit, out vec2 tone) {
    grad = vec3(0.0);
    lit = 1.0;
    tone = vec2(0.0);
    // A different, oblique projection for each octave. This breaks up the repeated
    // tangent-plane rows. Rotate light into the same frame and slopes back out of it.
    const mat3 turn = mat3(0.36, 0.48, -0.80, -0.80, 0.60, 0.0, 0.48, 0.64, 0.60);
    mat3 frame = turn;
    vec3 warp = vec3(vnoise3(n_obj * 8.0), vnoise3(n_obj.zxy * 6.3), vnoise3(n_obj.yzx * 7.1)) - 0.5;
    for (int k = 0; k < cascades; ++k) {
        float f = freqs[k];
        float fp = dir_fw * f;
        float w = clamp((0.046 - fp) * 40.0, 0.0, 1.0) * amp;
        if (w > 0.01) {
            CraterCtx cc = crater_ctx(frame * n_obj, frame * (sun_dir * u_body_basis));
            vec3 octave = vec3(0.0);
            crater_cascade(frame * (n_obj * f + warp * min(0.35, f * 0.022)) + vec3(0.7, -1.3, 2.1) * float(k + 1),
                           ivec3(0), cc, fp, (k < 1) ? cplx_ok : 0.0, (k < dense_from) ? 0.0 : 1.0,
                           dens, w, octave, lit, tone);
            grad += octave * frame;
            frame = turn * frame;
        }
    }
    grad -= n_obj * dot(grad, n_obj);
}

// Body-fixed direction of the cloud parcel (~13 km deck) pierced by the sun ray that lights surface
// point `n_obj`: sampling the cloud field there yields true parallax-offset cloud shadows.
vec3 cloud_shadow_dir(vec3 n_obj, vec3 sun_dir) {
    vec3 sun_obj = sun_dir * u_body_basis;
    float sun_up = dot(sun_obj, n_obj);
    vec3 sun_tv = sun_obj - n_obj * sun_up;
    return normalize(n_obj + sun_tv * (0.021 / max(sun_up, 0.20)));
}

// Shimmering polar auroral ovals: curtains between 64 and 78 deg magnetic latitude around a 10 deg
// tilted dipole, displaced toward the night side and strongest at night / along the terminator.
// `violet` = 0 -> emerald oxygen aurora (Terran, Thalassa), 1 -> violet-pink hydrogen aurora (Jovian).
vec3 aurora_glow(vec3 n_obj, vec3 sun_dir, float ndotl, float violet) {
    const vec3 MAG_AXIS = vec3(0.17365, 0.98481, 0.0);
    float hemi = (dot(n_obj, MAG_AXIS) >= 0.0) ? 1.0 : -1.0;
    vec3 pole = normalize(MAG_AXIS * hemi - (sun_dir * u_body_basis) * 0.07);
    float s = dot(n_obj, pole);
    float band = smoothstep(0.885, 0.925, s) * (1.0 - smoothstep(0.955, 0.985, s));
    float amt = band * (1.0 - smoothstep(-0.12, 0.22, ndotl));
    if (amt < 0.004) {
        return vec3(0.0);
    }
    float t = u_time_s;
    float sheet = vnoise3(vec3(n_obj.x * 7.0, n_obj.z * 7.0, t * 0.09 + hemi * 3.7));
    float rays = vnoise3(vec3(n_obj.z * 23.0 + sheet * 1.7, n_obj.x * 23.0, t * 0.21));
    float arcs = 0.5 + 0.5 * sin((s - 0.90) * 260.0 + sheet * 10.0 + t * 0.35);
    float curtain = smoothstep(0.30, 0.85, sheet) * (0.35 + 0.65 * rays) * (0.40 + 0.60 * arcs * arcs);
    vec3 col = mix(vec3(0.10, 1.00, 0.42), vec3(0.58, 0.24, 0.98),
                   clamp(smoothstep(0.55, 0.95, rays) * 0.6 + violet * 0.55, 0.0, 1.0));
    return col * (curtain * amt * 0.34);
}

// Shared screen-space height-gradient normal perturbation for procedural worlds
vec3 world_bump_from_height(float h_sig, vec3 world_n, vec3 world_pos, float amp) {
    float dh_dx = dFdx(h_sig);
    float dh_dy = dFdy(h_sig);
    vec3 dp_dx = dFdx(world_pos);
    vec3 dp_dy = dFdy(world_pos);
    vec3 r1 = cross(dp_dy, world_n);
    vec3 r2 = cross(world_n, dp_dx);
    float det = dot(dp_dx, r1);
    float abs_det = abs(det);
    if (abs_det <= 1e-6) {
        return world_n;
    }
    vec3 surf_grad = sign(det) * (dh_dx * r1 + dh_dy * r2) / abs_det;
    float pixel_span = max(length(dp_dx) + length(dp_dy), 1e-4);
    vec3 grad = -surf_grad * (pixel_span * 0.55 * amp);
    float g_len = length(grad);
    if (g_len > 0.46) {
        grad *= (0.46 / g_len);
    }
    return normalize(world_n + grad);
}

// Procedural multi-world renderer for styles 1..5 (Ares, Cythera, Jovian, Thalassa, Airless Moons/Rocks)
vec3 shade_procedural_world(
    vec3 n_obj,
    vec3 world_n,
    vec3 world_pos,
    vec3 view_dir,
    vec3 sun_dir,
    float ndotl,
    float ndotv,
    float aa_detail,
    float dir_fw
) {
    float one_minus_ndotv = 1.0 - ndotv;
    float fresnel_limb = pow(one_minus_ndotv, 3.0);
    float omnv2 = one_minus_ndotv * one_minus_ndotv;
    float sharp_limb = omnv2 * omnv2 * omnv2;
    vec3 atmo_col = (dot(u_atmo_tint, u_atmo_tint) > 1e-4) ? u_atmo_tint : vec3(0.35, 0.64, 0.98);
    vec3 half_v = normalize(sun_dir + view_dir);

    if (u_body_style == 1) {
        // --- Style 1: Ares (rusty-ochre highlands, dark basaltic maria/Valles Marineris canyons, white polar CO2 ice caps) ---
        float macro = fbm3_3d(n_obj * 3.2 + vec3(1.7, -0.9, 2.4));
        float detail = fbm3_3d(n_obj * 11.5 - vec3(4.2, 2.8, -1.9));
        float fine = vnoise3(n_obj * 36.0 + vec3(2.1, -3.4, 5.7)) * aa_detail;

        // Equatorial rift canyon band (Valles Marineris style) + dark basaltic basins
        float eq_band = exp(-pow((n_obj.y - 0.08 * sin(n_obj.x * 4.0 + n_obj.z * 3.0)) / 0.14, 2.0));
        float canyon_n = abs(fbm3_3d(n_obj * 5.8 + vec3(0.4, 1.9, -2.6)) * 2.0 - 1.0);
        float canyon = (1.0 - smoothstep(0.03, 0.16, canyon_n)) * eq_band;
        float basalt_maria = smoothstep(0.56, 0.78, macro + (detail - 0.5) * 0.25);

        vec3 ochre_high = mix(u_primary_col * 1.12, vec3(0.84, 0.44, 0.24), 0.35);
        vec3 dust_tan   = mix(u_primary_col * 1.28, vec3(0.88, 0.58, 0.36), 0.30);
        vec3 basalt_col = mix(u_secondary_col * 0.56, vec3(0.24, 0.14, 0.11), 0.45);
        vec3 canyon_col = basalt_col * 0.65;

        vec3 albedo = mix(ochre_high, dust_tan, smoothstep(0.25, 0.72, detail));
        albedo = mix(albedo, basalt_col, basalt_maria * 0.76);
        albedo = mix(albedo, canyon_col, canyon * 0.82);
        albedo *= (0.90 + 0.20 * fine);

        // Bright white polar CO2 ice caps (abs(n_obj.y) > 0.78 with rugged snowline)
        float pole_lat = abs(n_obj.y) + (detail - 0.5) * 0.095 + (macro - 0.5) * 0.05;
        float polar_cap = smoothstep(0.78, 0.845, pole_lat);
        albedo = mix(albedo, vec3(0.90, 0.89, 0.87), polar_cap * 0.94);

        // Dust-softened impact craters with directional self-shadowing (thin air -> a little sky fill).
        // Two dense cascades (two craters per cell each): Ares' rift, maria and caps own the rest of
        // its GPU budget, and its eroded surface is far less saturated than the airless moons.
        vec3 c_grad;
        float c_lit;
        vec2 c_tone;
        // Old cratered highlands (pale dusty uplands) vs young, nearly bare basalt plains
        float ares_dens = clamp(1.15 - 0.80 * basalt_maria - 0.4 * smoothstep(0.35, 0.75, macro), 0.30, 1.0);
        crater_field(n_obj, sun_dir, dir_fw, vec4(11.0, 38.0, 0.0, 0.0), 2, 0, 0.0, ares_dens,
                     0.80 * (1.0 - polar_cap * 0.7) * (1.0 - canyon * 0.6), c_grad, c_lit, c_tone);
        albedo *= clamp(1.0 + 0.22 * c_tone.x - 0.16 * c_tone.y, 0.76, 1.35);

        float height_sig = macro * 0.55 + detail * 0.35 - canyon * 0.65 + fine * 0.12;
        if (u_atlas_ready != 0) {
            vec4 pqs = sample_pqs(n_obj);
            albedo = mix(albedo, pqs.rgb, 0.82);
            height_sig = pqs.a * 2.2 + fine * 0.08;
        }
        vec3 bumped_n = world_bump_from_height(height_sig, world_n, world_pos, 0.48 * (1.0 - polar_cap * 0.6));
        bumped_n = normalize(bumped_n - u_body_basis * c_grad);

        float ndotl_b = max(dot(bumped_n, sun_dir), 0.0) * mix(1.0, c_lit, 0.86);
        float soft_day = smoothstep(-0.12, 0.16, ndotl);
        float twilight = exp(-pow((ndotl + 0.01) / 0.14, 2.0)) * u_atmo_strength;
        vec3 sun_tint = mix(vec3(1.04, 0.94, 0.84), vec3(1.0, 0.48, 0.24), twilight * 0.72);
        vec3 lit = albedo * (vec3(0.014, 0.011, 0.012) + ndotl_b * 1.18 * soft_day * sun_tint);

        // Subtle dusty salmon-amber limb haze
        float day_haze = smoothstep(-0.16, 0.28, ndotl);
        vec3 dust_haze = mix(atmo_col, vec3(0.92, 0.54, 0.34), 0.40);
        float haze_amt = u_atmo_strength * day_haze * (0.04 + 0.46 * fresnel_limb);
        lit = mix(lit, dust_haze * (0.62 + 0.42 * fresnel_limb), clamp(haze_amt, 0.0, 0.62));
        lit += dust_haze * sharp_limb * day_haze * u_atmo_strength * 0.52;
        return lit;
    }

    if (u_body_style == 2) {
        // --- Style 2: Cythera (thick swirling super-rotating Venusian violet-gold cloud bands) ---
        float drift = u_orbit_phase.y;
        float cd = cos(drift);
        float sd = sin(drift);
        vec3 p_rot = vec3(n_obj.x * cd - n_obj.z * sd, n_obj.y, n_obj.x * sd + n_obj.z * cd);

        float warp_a = fbm3_3d(p_rot * 2.8 + vec3(0.0, 1.3, -2.1));
        float warp_b = fbm4_3d(p_rot * 5.6 + vec3(warp_a * 2.2, -warp_a * 1.6, u_time_s * 0.012));
        // Characteristic Venusian chevron / V-wave equatorial super-rotation bands
        float chevron = p_rot.y * 10.5 + (warp_a - 0.5) * 4.4 + (warp_b - 0.5) * 2.2
                      + abs(p_rot.y) * sin(atan(p_rot.z, p_rot.x) * 2.0 + drift * 1.4) * 1.25;
        float band_wave = 0.5 + 0.5 * sin(chevron);
        float wisp = fbm3_3d(vec3(p_rot.x * 7.5 + warp_b * 1.6, p_rot.y * 14.0, p_rot.z * 7.5));
        // 3D cloud-deck relief: the same wisp field one deck height toward the sun shadows this parcel
        float deck_shadow = 0.0;
        if (ndotl > -0.05) {
            vec3 sh = cloud_shadow_dir(n_obj, sun_dir);
            vec3 s_rot = vec3(sh.x * cd - sh.z * sd, sh.y, sh.x * sd + sh.z * cd);
            float wisp_sh = fbm3_3d(vec3(s_rot.x * 7.5 + warp_b * 1.6, s_rot.y * 14.0, s_rot.z * 7.5));
            deck_shadow = smoothstep(0.015, 0.16, wisp_sh - wisp) * smoothstep(-0.02, 0.20, ndotl);
        }

        vec3 deep_violet = mix(u_secondary_col * 0.85, vec3(0.38, 0.22, 0.52), 0.45);
        vec3 mid_orchid  = mix(u_primary_col * 1.05, vec3(0.68, 0.44, 0.74), 0.42);
        vec3 gold_cream  = vec3(0.95, 0.82, 0.56);

        vec3 cloud_col = mix(deep_violet, mid_orchid, smoothstep(0.18, 0.78, band_wave));
        cloud_col = mix(cloud_col, gold_cream, smoothstep(0.46, 0.86, wisp * 0.72 + band_wave * 0.35) * 0.72);
        // Polar hood brighten
        cloud_col = mix(cloud_col, mix(gold_cream, vec3(0.88, 0.76, 0.94), 0.45), smoothstep(0.72, 0.96, abs(n_obj.y)) * 0.45);

        vec3 cloud_n = world_bump_from_height(band_wave * 0.5 + wisp * 0.5, world_n, world_pos, 0.16);
        float ndotl_c = max(dot(cloud_n, sun_dir), 0.0);
        float soft_day = smoothstep(-0.20, 0.24, ndotl);
        float twilight = exp(-pow((ndotl + 0.02) / 0.17, 2.0)) * u_atmo_strength;

        vec3 sun_tint = mix(vec3(1.02, 0.96, 0.88), vec3(1.0, 0.64, 0.34), twilight * 0.78);
        // Bright specular cloud-top sheen (sulfuric/aerosol forward & specular reflection)
        float ndoth = max(dot(cloud_n, half_v), 0.0);
        float sheen = (pow(ndoth, 14.0) * 0.26 + pow(ndoth, 56.0) * 0.22) * smoothstep(-0.04, 0.22, ndotl);
        vec3 lit = cloud_col * (vec3(0.022, 0.016, 0.028) + (0.14 + ndotl_c * 1.06 * (1.0 - 0.44 * deck_shadow)) * soft_day * sun_tint)
                 + mix(gold_cream, vec3(1.0, 0.92, 0.82), 0.5) * sheen * (1.0 - 0.6 * deck_shadow);

        float day_haze = smoothstep(-0.22, 0.26, ndotl);
        vec3 haze_col = mix(atmo_col, vec3(0.94, 0.76, 0.58), twilight * 0.55 + 0.22);
        lit = mix(lit, haze_col * (0.76 + 0.48 * fresnel_limb), clamp(u_atmo_strength * day_haze * (0.08 + 0.54 * fresnel_limb), 0.0, 0.74));
        lit += haze_col * sharp_limb * day_haze * u_atmo_strength * 0.75;
        return lit;
    }

    if (u_body_style == 3) {
        // --- Style 3: Jovian (Jupiter-style latitude belts, turbulent zonal eddies & Great Oval Storm!) ---
        float drift = u_orbit_phase.z;
        float cd = cos(drift);
        float sd = sin(drift);
        vec3 p_rot = vec3(n_obj.x * cd - n_obj.z * sd, n_obj.y, n_obj.x * sd + n_obj.z * cd);

        // Turbulent zonal shear warps latitude bands into curling Kelvin-Helmholtz eddies
        float shear_a = fbm4_3d(vec3(p_rot.x * 3.8, p_rot.y * 11.0, p_rot.z * 3.8) + vec3(2.4, 0.0, -1.7));
        float shear_b = fbm4_3d(vec3(p_rot.x * 9.5 + shear_a * 2.1, p_rot.y * 22.0, p_rot.z * 9.5 - shear_a * 1.8));
        float lat = p_rot.y + (shear_a - 0.5) * 0.11 + (shear_b - 0.5) * 0.045;

        float z1 = 0.5 + 0.5 * sin(lat * 26.0);
        float z2 = 0.5 + 0.5 * cos(lat * 52.0 + shear_a * 3.4);
        float z3 = 0.5 + 0.5 * sin(lat * 13.0 - 0.8);

        vec3 cream_zone  = vec3(0.90, 0.85, 0.72);
        vec3 ochre_belt  = mix(u_primary_col * 1.06, vec3(0.76, 0.58, 0.36), 0.52);
        vec3 emerald_jet = mix(u_secondary_col * 0.98, vec3(0.36, 0.54, 0.42), 0.46);
        vec3 rust_belt   = vec3(0.62, 0.34, 0.21);

        vec3 band_col = mix(ochre_belt, cream_zone, smoothstep(0.24, 0.78, z1));
        band_col = mix(band_col, emerald_jet, smoothstep(0.55, 0.88, z3) * (0.35 + 0.45 * z2));
        band_col = mix(band_col, rust_belt, smoothstep(0.62, 0.92, (1.0 - z1) * shear_b * 1.35) * 0.68);
        // Subtle fine filament streaks
        band_col *= (0.92 + 0.16 * shear_b);
        // Darker muted polar vortices
        band_col = mix(band_col, vec3(0.34, 0.36, 0.38), smoothstep(0.74, 0.95, abs(n_obj.y)) * 0.62);

        // Great Oval Storm anticyclonic vortex around lat = -22 deg, lon = 25 deg
        float lon = atan(p_rot.z, p_rot.x);
        float d_lon = atan(sin(lon - 0.45), cos(lon - 0.45));
        float d_lat = p_rot.y + 0.36;
        vec2 storm_p = vec2(d_lon / 0.28, d_lat / 0.145);
        float sr = length(storm_p);
        if (sr < 1.35) {
            float swirl_ang = atan(storm_p.y, storm_p.x) + (1.35 - sr) * 4.2 + shear_b * 1.1;
            float swirl_ring = 0.5 + 0.5 * sin(swirl_ang * 3.0 + sr * 9.0);
            float storm_mask = 1.0 - smoothstep(0.58, 1.05, sr);
            float eye_collar = smoothstep(0.15, 0.72, sr) * (1.0 - smoothstep(0.72, 1.12, sr));
            vec3 storm_core = mix(vec3(0.82, 0.36, 0.19), vec3(0.94, 0.58, 0.34), swirl_ring * 0.7);
            vec3 storm_rim  = vec3(0.94, 0.88, 0.76);
            band_col = mix(band_col, storm_rim, eye_collar * 0.42);
            band_col = mix(band_col, storm_core, storm_mask * 0.90);
        }

        float soft_day = smoothstep(-0.18, 0.22, ndotl);
        float ndotl_g = max(ndotl, 0.0);
        float twilight = exp(-pow((ndotl + 0.02) / 0.16, 2.0)) * u_atmo_strength;
        vec3 sun_tint = mix(vec3(1.02, 0.97, 0.88), vec3(1.0, 0.62, 0.26), twilight * 0.72);

        // Analytic tilted ring shadow cast onto Jovian's cloud bands (matches JOVIAN_RING_TILT_DEG + Cassini gap)
        float ring_shadow = 1.0;
        if (u_has_rings > 0.5 && ndotl > -0.05) {
            vec3 local_sun = normalize(transpose(u_body_basis) * sun_dir);
            float ct = cos(-u_ring_tilt_rad);
            float st = sin(-u_ring_tilt_rad);
            vec3 p_r = vec3(n_obj.x, n_obj.y * ct - n_obj.z * st, n_obj.y * st + n_obj.z * ct);
            vec3 s_r = vec3(local_sun.x, local_sun.y * ct - local_sun.z * st, local_sun.y * st + local_sun.z * ct);
            if (abs(s_r.y) > 1e-4) {
                float hit_t = -p_r.y / s_r.y;
                if (hit_t > 0.0) {
                    vec2 hit_xz = p_r.xz + s_r.xz * hit_t;
                    float rr = length(hit_xz);
                    if (rr >= 1.28 && rr <= 2.30) {
                        float rt = clamp((rr - 1.28) / (2.30 - 1.28), 0.0, 1.0);
                        float r_in = smoothstep(1.28, 1.35, rr);
                        float r_out = 1.0 - smoothstep(2.21, 2.30, rr);
                        float b_a = 0.5 + 0.5 * sin(rt * 68.0 + sin(rt * 17.0) * 1.4);
                        float cassini = 1.0 - 0.88 * exp(-pow((rt - 0.57) / 0.036, 2.0));
                        float encke = 1.0 - 0.62 * exp(-pow((rt - 0.83) / 0.015, 2.0));
                        float opt_d = (0.38 + 0.42 * b_a) * cassini * encke * r_in * r_out;
                        ring_shadow = 1.0 - clamp(opt_d * 0.72, 0.0, 0.76);
                    }
                }
            }
        }

        vec3 lit = band_col * (vec3(0.015, 0.016, 0.014) + (0.08 + ndotl_g * 1.10 * ring_shadow) * soft_day * sun_tint);

        float day_haze = smoothstep(-0.18, 0.26, ndotl);
        vec3 haze_col = mix(atmo_col, vec3(0.90, 0.76, 0.46), 0.48);
        lit = mix(lit, haze_col * (0.64 + 0.42 * fresnel_limb), clamp(u_atmo_strength * day_haze * (0.05 + 0.44 * fresnel_limb), 0.0, 0.65));
        lit += haze_col * sharp_limb * day_haze * u_atmo_strength * 0.58;
        return lit + aurora_glow(n_obj, sun_dir, ndotl, 1.0);
    }

    if (u_body_style == 4) {
        // --- Style 4: Thalassa (sparkling sapphire ocean moon + archipelago islands + swirling white clouds) ---
        float cont = fbm4_3d(n_obj * 3.8 + vec3(-2.3, 1.1, 4.5));
        float fine = fbm4_3d(n_obj * 12.5 + vec3(5.2, -3.7, 1.9));
        float isl_h = cont * 0.68 + fine * 0.32;
        if (u_atlas_ready != 0) {
            float elevation = sample_pqs(n_obj).a;
            isl_h = 0.635 + (elevation - 63.5 / 255.0) * 1.2;
        }
        float island_mask = smoothstep(0.615, 0.655, isl_h);
        float reef_mask = smoothstep(0.555, 0.620, isl_h) * (1.0 - island_mask);

        vec3 deep_ocean = mix(u_primary_col * 0.65, vec3(0.03, 0.16, 0.44), 0.55);
        vec3 shallow_reef = mix(u_primary_col * 1.35, vec3(0.14, 0.62, 0.74), 0.52);
        vec3 island_sand = mix(u_secondary_col * 1.05, vec3(0.76, 0.69, 0.48), 0.45);
        vec3 island_peak = mix(u_secondary_col * 0.65, vec3(0.32, 0.42, 0.28), 0.45);

        vec3 ocean_col = mix(deep_ocean, shallow_reef, reef_mask * 0.85);
        vec3 land_col = mix(island_sand, island_peak, smoothstep(0.66, 0.76, isl_h));
        vec3 surf_albedo = mix(ocean_col, land_col, island_mask);
        // Subtle icy polar drift cap
        float polar_ice = smoothstep(0.84, 0.92, abs(n_obj.y) + (fine - 0.5) * 0.06);
        surf_albedo = mix(surf_albedo, vec3(0.84, 0.90, 0.96), polar_ice * 0.82);

        vec3 surf_n = (island_mask > 0.05)
            ? world_bump_from_height(isl_h, world_n, world_pos, 0.32 * island_mask)
            : world_n;

        // Animated swirling white cloud layer
        float c_drift = u_orbit_phase.w;
        float cc = cos(c_drift);
        float sc = sin(c_drift);
        vec3 c_dir = vec3(n_obj.x * cc - n_obj.z * sc, n_obj.y, n_obj.x * sc + n_obj.z * cc);
        float c_warp = fbm3_3d(c_dir * 3.4 + vec3(1.9, -2.6, 0.8));
        vec3 c_off = vec3(c_warp * 1.9, -c_warp * 1.4, 2.2);
        float c_raw = fbm3_3d(c_dir * 6.8 + c_off);
        float clouds = u_atmo_strength * smoothstep(0.50, 0.78, c_raw);

        // Offset cloud shadows: re-evaluate the SAME drifting cloud field where the sun ray pierces the
        // ~13 km deck -> crisp dark shadows slide over the ocean & islands, and clouds self-shade in 3D
        float cloud_shadow = 0.0;
        float cloud_self = 0.0;
        if (u_atmo_strength > 0.5 && ndotl > -0.05) {
            vec3 sh = cloud_shadow_dir(n_obj, sun_dir);
            vec3 s_dir = vec3(sh.x * cc - sh.z * sc, sh.y, sh.x * sc + sh.z * cc);
            float c_sh = smoothstep(0.50, 0.78, fbm3_3d(s_dir * 6.8 + c_off));
            cloud_shadow = smoothstep(0.05, 0.80, c_sh) * smoothstep(-0.02, 0.22, ndotl);
            cloud_self = smoothstep(0.06, 0.50, c_sh - clouds);
        }

        float soft_day = smoothstep(-0.14, 0.18, ndotl);
        float twilight = exp(-pow((ndotl + 0.015) / 0.135, 2.0)) * u_atmo_strength;
        vec3 sun_tint = mix(vec3(1.0, 0.96, 0.90), vec3(1.0, 0.46, 0.18), twilight * 0.82);
        float ndotl_b = max(dot(surf_n, sun_dir), 0.0);

        // Crisp sparkling ocean sun-glint (HDR core > 1.05 triggers Bloom cleanly!)
        float ndoth = max(dot(world_n, half_v), 0.0);
        float vdoth = max(dot(view_dir, half_v), 0.0);
        float omv = 1.0 - vdoth;
        float fres = 0.03 + 0.97 * (omv * omv * omv * omv * omv);
        float ocean_mask = (1.0 - island_mask) * (1.0 - polar_ice);
        float glint = (pow(ndoth, 96.0) * fres * 2.6 + pow(ndoth, 28.0) * 0.36)
                    * smoothstep(-0.02, 0.15, ndotl) * ocean_mask * (1.0 - clouds * 0.85) * (1.0 - cloud_shadow);

        vec3 lit = surf_albedo * (vec3(0.012, 0.018, 0.032) + ndotl_b * 1.15 * soft_day * sun_tint * (1.0 - 0.68 * cloud_shadow))
                 + sun_tint * glint;

        vec3 cloud_albedo = mix(vec3(0.88, 0.91, 0.96), vec3(1.0, 0.56, 0.28), twilight * 0.78);
        vec3 cloud_col = cloud_albedo * (0.015 + 0.95 * smoothstep(-0.18, 0.86, ndotl) * (1.0 - 0.30 * cloud_self));
        lit = mix(lit, cloud_col, clouds * 0.90);

        float day_haze = smoothstep(-0.18, 0.26, ndotl);
        vec3 haze_col = mix(atmo_col, vec3(0.92, 0.44, 0.18), twilight * 0.72);
        lit = mix(lit, haze_col * (0.68 + 0.50 * fresnel_limb), clamp(u_atmo_strength * day_haze * (0.05 + 0.52 * fresnel_limb), 0.0, 0.74));
        lit += haze_col * sharp_limb * day_haze * u_atmo_strength * 0.74;
        return lit + aurora_glow(n_obj, sun_dir, ndotl, 0.0) * u_atmo_strength;
    }

    // --- Style 5 (default fallback for airless worlds: Selene, Glacies, Pyros, Deimos, Cryon) ---
    // 4-cascade shadowed Voronoi impact craters + maria/highland regolith + Lommel-Seeliger/Hapke photometry
    float maria = fbm3_3d(n_obj * 2.9 + vec3(3.1, -1.8, 2.7));
    float regolith = fbm3_3d(n_obj * 13.0 - vec3(2.4, 4.7, -3.2));

    vec3 c_grad;
    float c_lit;
    vec2 c_tone;
    // Dark basaltic maria (younger lava plains: shallower, sparser relief) vs rugged bright highlands
    float highland_t = smoothstep(0.32, 0.72, maria + (regolith - 0.5) * 0.22);
    // Saturated ancient highlands vs sparsely cratered young maria
    vec4 pqs = u_atlas_ready != 0 ? sample_pqs(n_obj) : vec4(0.0);
    // Only add unresolved impacts once the genuine bowls and raised rims are available.
    vec4 freq = u_atlas_ready != 0 ? vec4(78.0, 172.0, 409.0, 913.0) : vec4(5.2, 16.7, 51.3, 163.1);
    crater_field(n_obj, sun_dir, dir_fw, freq, 4, 0, 1.0, 0.30 + 0.70 * highland_t,
                 0.60 + 0.40 * highland_t, c_grad, c_lit, c_tone);
    vec3 albedo = u_atlas_ready != 0 ? pqs.rgb : mix(u_secondary_col * 0.64, u_primary_col, highland_t);
    float grain = vnoise3(n_obj * 47.0 + vec3(-6.1, 2.3, 8.7));
    albedo *= (0.78 + 0.34 * regolith + 0.14 * (grain - 0.5) * aa_detail);
    albedo *= clamp(1.0 + 0.34 * c_tone.x - 0.22 * c_tone.y, 0.66, 1.55);
    // Compressed regolith albedo: rich lunar contrast, never a chalky white washout
    albedo = pow(max(albedo, vec3(0.01)), vec3(1.22)) * 0.74;

    float h_macro = (regolith - 0.5) * 0.30 + (maria - 0.5) * 0.18 + (grain - 0.5) * 0.20 * aa_detail;
    if (u_atlas_ready != 0) h_macro = 2.85 * pqs.a + h_macro * 0.4;
    vec3 bumped_n = world_bump_from_height(h_macro, world_n, world_pos, 0.85);
    bumped_n = normalize(bumped_n - u_body_basis * c_grad);

    // Sharp airless terminator + Lommel-Seeliger (flat full-moon disc) + Hapke opposition surge
    float mu0 = max(dot(bumped_n, sun_dir), 0.0);
    float mu  = max(dot(bumped_n, view_dir), 0.02);
    float geom_term = smoothstep(-0.025, 0.045, ndotl);
    float lommel_seeliger = (2.0 * mu0) / (mu0 + mu + 0.18);
    float cos_g = clamp(dot(view_dir, sun_dir), -1.0, 1.0);
    float tan_hg = sqrt(max(1.0 - cos_g, 0.0) / max(1.0 + cos_g, 1e-3));
    float hapke_surge = 1.0 + 0.52 / (1.0 + tan_hg / 0.065);
    float airless_diff = mix(mu0, lommel_seeliger, 0.62) * hapke_surge * geom_term * c_lit;

    // Subtle icy glint for bright cyan/ice moons (e.g., Glacies) without making rocky moons plastic
    float ice_hint = clamp((u_primary_col.b + u_primary_col.g) * 0.5 - u_primary_col.r, 0.0, 0.5) * 2.0;
    float ice_spec = pow(max(dot(bumped_n, half_v), 0.0), 36.0) * ice_hint * 0.28 * geom_term * c_lit;

    vec3 sun_tint = vec3(1.02, 0.99, 0.95);
    vec3 fill = vec3(0.008, 0.009, 0.011) * (0.35 + 0.65 * c_lit);
    return albedo * (fill + airless_diff * 1.06 * sun_tint) + sun_tint * ice_spec;
}

void main() {
    vec3 local_n = normalize(v_local_dir);
    vec3 world_n = normalize(v_world_normal);
    vec3 to_cam = u_camera_pos - v_world_pos;
    float cam_dist = length(to_cam);
    vec3 view_dir = to_cam / max(cam_dist, 1e-4);
    vec3 sun_dir = normalize(u_sun_dir);

    float ndotl = dot(world_n, sun_dir);
    float ndotv = max(dot(world_n, view_dir), 0.0);

    // Distance-adaptive LEO proximity weight: 0 in distant Map view -> 1 in 100-400 km low orbit!
    float prox_w = smoothstep(2.2, 0.25, cam_dist / max(u_radius, 1.0));
    // Pixel-footprint anti-aliasing guard so procedural micro-detail never shimmers at grazing limbs
    float dir_fw = max(length(fwidth(local_n)), 1e-5);
    float aa_detail = 1.0 - smoothstep(0.0045, 0.016, dir_fw);
    float detail_w = prox_w * aa_detail;

    if (u_body_style != 0) {
        vec3 proc_col = shade_procedural_world(
            local_n,
            world_n,
            v_world_pos,
            view_dir,
            sun_dir,
            ndotl,
            ndotv,
            aa_detail,
            dir_fw
        );
        frag_color = vec4(clamp(proc_col, vec3(0.0), vec3(3.2)), 1.0);
        return;
    }

    // Equirectangular UV lookup with seamless horizontal wrap (prevent derivative spike across atan seam)
    vec2 uv = dir_to_equirect(local_n);
    vec2 uv_alt = vec2(fract(uv.x + 0.5) - 0.5, uv.y);
    vec2 uv_dx = dFdx(uv);
    vec2 uv_dy = dFdy(uv);
    vec2 duv_dx = min(abs(uv_dx), abs(dFdx(uv_alt))) * sign(uv_dx + 1e-7);
    vec2 duv_dy = min(abs(uv_dy), abs(dFdy(uv_alt))) * sign(uv_dy + 1e-7);

    vec4 albedo_s = textureGrad(u_albedo_tex, uv, duv_dx, duv_dy);
    vec4 aux_s    = textureGrad(u_aux_tex, uv, duv_dx, duv_dy);

    vec3 surface_albedo = albedo_s.rgb;
    float land_mask = albedo_s.a;
    float city_density = aux_s.g;
    float elev_01 = aux_s.b;
    float wave_rough = max(aux_s.a, 0.10);
    if (u_atlas_ready != 0) {
        vec4 pqs = textureGrad(u_atlas, uv, duv_dx, duv_dy);
        land_mask = smoothstep(62.5 / 255.0, 64.5 / 255.0, pqs.a);
        elev_01 = max((pqs.a * 255.0 - 64.0) / 191.0, 0.0);
        surface_albedo = mix(pqs.rgb * vec3(0.48, 0.62, 0.85), pqs.rgb * vec3(0.82, 0.75, 0.78), land_mask);
        city_density *= land_mask;
    }

    // Local tangent basis for elevation & close-orbit micro-relief normals
    vec3 t_up = abs(local_n.y) < 0.95 ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0);
    vec3 t_e = normalize(cross(t_up, local_n));
    vec3 t_n = cross(local_n, t_e);

    // Distance-adaptive procedural land/coastline detail overlay in LEO (kills blurred magnified texels!)
    // Uses screen-space derivatives (dFdx/dFdy) instead of 2 extra 3D fbm2_detail evaluations (saves 32x hash31/pixel!)
    vec3 detail_world_grad = vec3(0.0);
    if (detail_w > 0.01 && land_mask > 0.04) {
        float dl_c = fbm2_detail(local_n * 92.0 + vec3(4.1, -2.7, 8.3));
        float dl_fine = vnoise3(local_n * 245.0 - vec3(6.3, 1.9, -4.8));
        float ridge = 1.0 - abs(dl_c * 2.0 - 1.0);
        float mtn_factor = smoothstep(0.46, 0.78, elev_01);
        // Subtle coastline micro-variation where land meets shallow reefs
        float coast_band = land_mask * (1.0 - land_mask) * 4.0;
        float land_mod = ((dl_c - 0.5) * 0.24 + (dl_fine - 0.5) * 0.14 + (ridge - 0.5) * 0.18 * mtn_factor)
                       * detail_w * land_mask;
        surface_albedo *= clamp(1.0 + land_mod, 0.72, 1.32);

        // Crisp rocky ridge & coastline micro-relief via screen-space height gradient
        float h_sig = dl_c * 0.75 + dl_fine * 0.25;
        float dh_dx = dFdx(h_sig);
        float dh_dy = dFdy(h_sig);
        vec3 dp_dx = dFdx(v_world_pos);
        vec3 dp_dy = dFdy(v_world_pos);
        vec3 r1 = cross(dp_dy, world_n);
        vec3 r2 = cross(world_n, dp_dx);
        float det = dot(dp_dx, r1);
        float abs_det = abs(det);
        if (abs_det > 1e-6) {
            vec3 surf_grad = sign(det) * (dh_dx * r1 + dh_dy * r2) / abs_det;
            // Scale by local surface footprint so perturbation amplitude stays consistent with distance
            float pixel_span = max(length(dp_dx) + length(dp_dy), 1.0);
            float relief_amp = detail_w * land_mask * (0.28 + 0.55 * mtn_factor + 0.25 * coast_band);
            detail_world_grad = -surf_grad * (pixel_span * 0.45 * relief_amp);
            float g_len = length(detail_world_grad);
            if (g_len > 0.42) {
                detail_world_grad *= (0.42 / g_len);
            }
        }
    }

    // Subtle elevation bump normal from pre-baked 4096x2048 elevation gradient + LEO micro-relief
    vec3 shaded_n = world_n;
    if (land_mask > 0.15 && ndotl > -0.15) {
        vec2 texel = vec2(1.0 / 4096.0, 1.0 / 2048.0);
        float e_r = textureGrad(u_aux_tex, vec2(uv.x + texel.x, uv.y), duv_dx, duv_dy).b;
        float e_u = textureGrad(u_aux_tex, vec2(uv.x, clamp(uv.y + texel.y, 0.001, 0.999)), duv_dx, duv_dy).b;
        if (u_atlas_ready != 0) {
            vec2 step_uv = 1.0 / vec2(textureSize(u_atlas, 0));
            e_r = max((textureGrad(u_atlas, uv + vec2(step_uv.x, 0.0), duv_dx, duv_dy).a * 255.0 - 64.0) / 191.0, 0.0);
            e_u = max((textureGrad(u_atlas, uv + vec2(0.0, step_uv.y), duv_dx, duv_dy).a * 255.0 - 64.0) / 191.0, 0.0);
        }
        float bump_scale = land_mask * (1.1 + 2.4 * smoothstep(0.48, 0.78, elev_01));
        vec3 local_bumped = normalize(
            local_n
            + t_e * ((elev_01 - e_r) * bump_scale)
            + t_n * ((elev_01 - e_u) * bump_scale)
        );
        shaded_n = normalize(u_body_basis * local_bumped + detail_world_grad);
    }

    // Drifting clouds from the pre-baked R channel
    float cloud_shift = u_orbit_phase.x;
    vec2 cloud_uv = vec2(uv.x + cloud_shift, uv.y);
    float clouds = u_atmo_strength * textureGrad(u_aux_tex, cloud_uv, duv_dx, duv_dy).r;
    // Longitudinal drift rotation shared by the cloud-top detail and the offset shadow lookup
    float drift_rad = -cloud_shift * 6.28318530718;
    float drift_c = cos(drift_rad);
    float drift_s = sin(drift_rad);

    // Distance-adaptive procedural wispy cumulus cloud-top detail in LEO (100-400 km)!
    float cloud_top_relief = 0.0;
    if (detail_w > 0.01 && u_atmo_strength > 0.1 && clouds > 0.015) {
        // Rotate local_n by the exact same longitudinal drift as cloud_uv so detail stays locked to cloud fronts!
        vec3 cloud_dir = vec3(local_n.x * drift_c - local_n.z * drift_s, local_n.y, local_n.x * drift_s + local_n.z * drift_c);

        float dc_macro = fbm2_detail(cloud_dir * 78.0 + vec3(-3.5, 6.2, 2.8));
        float dc_wisp  = vnoise3(cloud_dir * 215.0 + vec3(dc_macro * 1.4, -dc_macro * 1.1, 4.7));
        float detail_cloud = dc_macro * 0.62 + dc_wisp * 0.38;

        // Carve feathery cumulus edges and crisp bright billowing cloud tops without blurring macro fronts
        float edge_env = smoothstep(0.02, 0.36, clouds) * (1.0 - smoothstep(0.72, 0.98, clouds) * 0.55);
        float eroded = clouds + (detail_cloud - 0.50) * 0.46 * edge_env * detail_w;
        clouds = clamp(smoothstep(0.04, 0.94, eroded), 0.0, 1.0);
        cloud_top_relief = (detail_cloud - 0.48) * 0.24 * detail_w * smoothstep(0.18, 0.78, clouds);
    }

    // Real offset cloud shadows: sample the cloud deck where the sun ray pierces it (~13 km up) so
    // crisp dark shadows detach from their clouds and slide across ocean & continents; the same
    // sample self-shades cloud flanks facing away from the sun for a 3D volumetric read.
    float cloud_shadow = 0.0;
    float cloud_self = 0.0;
    if (u_atmo_strength > 0.5 && ndotl > -0.05) {
        vec3 sh_dir = cloud_shadow_dir(local_n, sun_dir);
        vec2 sh_uv = dir_to_equirect(sh_dir);
        sh_uv.x += cloud_shift;
        float c_sh = textureGrad(u_aux_tex, sh_uv, duv_dx, duv_dy).r;
        if (detail_w > 0.01 && c_sh > 0.015) {
            vec3 sd = vec3(sh_dir.x * drift_c - sh_dir.z * drift_s, sh_dir.y, sh_dir.x * drift_s + sh_dir.z * drift_c);
            float dc_sh = fbm2_detail(sd * 78.0 + vec3(-3.5, 6.2, 2.8));
            float env_sh = smoothstep(0.02, 0.36, c_sh) * (1.0 - smoothstep(0.72, 0.98, c_sh) * 0.55);
            c_sh = clamp(smoothstep(0.04, 0.94, c_sh + (dc_sh - 0.50) * 0.40 * env_sh * detail_w), 0.0, 1.0);
        }
        cloud_shadow = smoothstep(0.06, 0.80, c_sh) * smoothstep(-0.02, 0.22, ndotl) * 0.64;
        cloud_self = smoothstep(0.06, 0.50, c_sh - clouds);
    }

    // Day / Night Terminator Lighting + Warm Sunset Band
    float ndotl_bump = max(dot(shaded_n, sun_dir), 0.0);
    float soft_day = smoothstep(-0.14, 0.18, ndotl);
    float twilight = exp(-pow((ndotl + 0.015) / 0.135, 2.0)) * u_atmo_strength;

    vec3 sun_tint = mix(vec3(1.0, 0.96, 0.90), vec3(1.0, 0.44, 0.14), twilight * 0.85);
    float coast_foam = land_mask * (1.0 - land_mask) * 4.0 * smoothstep(0.15, 0.75, 1.0 - land_mask) * 0.22;
    vec3 coast_col = vec3(0.84, 0.90, 0.95) * (0.04 + 0.96 * soft_day) * sun_tint * (1.0 - cloud_shadow * 0.65);
    vec3 direct_surface = mix(surface_albedo, coast_col, coast_foam) * (ndotl_bump * 1.15 * soft_day) * sun_tint * (1.0 - cloud_shadow);
    vec3 ambient_surface = surface_albedo * vec3(0.010, 0.015, 0.026);

    // Crisp HDR GGX Ocean Specular Sun-Glint + orbital Schlick Fresnel sky reflection
    float ocean_mask = 1.0 - land_mask;
    vec3 half_v = normalize(sun_dir + view_dir);
    float ndoth = max(dot(world_n, half_v), 0.0);
    float vdoth = max(dot(view_dir, half_v), 0.0);
    float a2 = wave_rough * wave_rough;
    float denom = ndoth * ndoth * (a2 - 1.0) + 1.0;
    float ggx_d = a2 / (3.14159265 * denom * denom + 1e-5);
    float omv = 1.0 - vdoth;
    float omv2 = omv * omv;
    float fresnel = 0.03 + 0.97 * (omv2 * omv2 * omv);
    float omnv_w = 1.0 - ndotv;
    float omnv_w2 = omnv_w * omnv_w;
    float fresnel_ocean = 0.02 + 0.98 * (omnv_w2 * omnv_w2 * omnv_w);
    float nh2 = ndoth * ndoth;
    float nh4 = nh2 * nh2;
    float nh8 = nh4 * nh4;
    float nh16 = nh8 * nh8;
    float broad_glint = (nh16 * nh16) * 0.42;
    float glint_intensity = (ggx_d * fresnel * 0.78 + broad_glint) * smoothstep(-0.02, 0.15, ndotl);
    vec3 ocean_glint = sun_tint * glint_intensity * ocean_mask * (1.0 - clouds * 0.88) * (1.0 - cloud_shadow);
    vec3 ocean_sky_refl = mix(vec3(0.10, 0.28, 0.56), vec3(0.46, 0.68, 0.92), fresnel_ocean) * soft_day;
    vec3 lit_surface = mix(ambient_surface + direct_surface, ocean_sky_refl, fresnel_ocean * ocean_mask * 0.42 * (1.0 - cloud_shadow * 0.6)) + ocean_glint;

    // Night-Side Crisp Golden City Light Clusters (subtle HDR sparks on dense metro hubs)
    float night_mask = smoothstep(0.05, -0.16, ndotl);
    vec3 city_col = mix(vec3(1.0, 0.56, 0.14), vec3(1.0, 0.86, 0.50), smoothstep(0.22, 0.80, city_density));
    vec3 city_glow = city_col * city_density * night_mask * (1.0 - clouds * 0.74) * 2.15;

    // Composite Animated Clouds (calibrated below 0.90 so clouds look crisp white without blowing out bloom)
    float cloud_lit = smoothstep(-0.18, 0.88, ndotl);
    vec3 cloud_albedo = mix(vec3(0.86, 0.89, 0.93), vec3(1.0, 0.52, 0.24), twilight * 0.82);
    vec3 cloud_col = cloud_albedo * (0.012 + (0.96 + cloud_top_relief) * cloud_lit * (1.0 - 0.28 * cloud_self)) + city_glow * 0.12;
    vec3 composite = mix(lit_surface + city_glow, cloud_col, clouds * 0.92);

    // Atmospheric Rayleigh Horizon / Sharper Orbital Limb Scattering
    float one_minus_ndotv = 1.0 - ndotv;
    float fresnel_limb = pow(one_minus_ndotv, 3.2);
    float omnv2 = one_minus_ndotv * one_minus_ndotv;
    float sharp_limb = omnv2 * omnv2 * omnv2;
    float day_haze = smoothstep(-0.18, 0.26, ndotl);
    vec3 rayleigh_haze = mix(vec3(0.16, 0.46, 0.94), vec3(0.92, 0.38, 0.13), twilight * 0.74);
    float haze_amt = u_atmo_strength * day_haze * (0.05 + 0.56 * fresnel_limb);
    composite = mix(composite, rayleigh_haze * (0.68 + 0.52 * fresnel_limb), clamp(haze_amt, 0.0, 0.78));
    composite += rayleigh_haze * sharp_limb * day_haze * u_atmo_strength * 0.78;

    // Emerald polar auroral ovals shimmering above the night-side cloud tops
    composite += aurora_glow(local_n, sun_dir, ndotl, 0.0) * u_atmo_strength;

    // Calibrated HDR radiance for post_fx.rs (normal surfaces 0.10..0.88, ocean glint / limb > 1.05)
    frag_color = vec4(clamp(composite, vec3(0.0), vec3(3.2)), 1.0);
}
