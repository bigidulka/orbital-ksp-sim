#version 330 core
in vec2 v_ndc;

uniform mat4 u_inv_vp_centered;
uniform vec3 u_sun_dir;
uniform vec3 u_local_up;
uniform float u_altitude_norm;
uniform float u_planet_enabled;
uniform float u_time_s;
uniform vec3 u_atmo_tint;
uniform float u_atmo_strength;

out vec4 frag_color;

// Compact 3D value noise for Milky Way dust lanes and high-altitude cirrus veil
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

float fbm3(vec3 p) {
    float v = 0.0;
    float a = 0.5;
    for (int i = 0; i < 4; ++i) {
        v += a * vnoise3(p);
        p = p * 2.03 + vec3(7.1, -3.7, 5.3);
        a *= 0.5;
    }
    return v;
}

// Exact integer cell hash -> 3 x 10-bit values in [0, 1) (stable at any star-lattice frequency)
vec3 star_hash(ivec3 c, uint salt) {
    uint n = (uint(c.x) * 1597334673u) ^ (uint(c.y) * 3812015801u) ^ (uint(c.z) * 2798796415u) ^ salt;
    n = (n ^ (n >> 15u)) * 2246822519u;
    n ^= n >> 13u;
    return vec3(n & 1023u, (n >> 10u) & 1023u, (n >> 20u) & 1023u) * (1.0 / 1024.0);
}

// One magnitude class of resolved point stars: a jittered 3D lattice sliced by the view sphere.
// `px` = angular pixel size (rad). Stars are ~1.6 px Gaussians, so they never shimmer or crawl; a
// layer fades out analytically once its cells get too small for the current resolution.
vec3 star_layer(vec3 dir, float freq, float px, float density, float gain, uint salt) {
    float sigma = max(px * 0.80, 2.5e-4) * freq;
    float fade = 1.0 - smoothstep(0.17, 0.30, sigma);
    if (fade <= 0.0) {
        return vec3(0.0);
    }
    vec3 p = dir * freq;
    vec3 ip = floor(p);
    vec3 rnd = star_hash(ivec3(ip), salt);
    float pick = fract(rnd.x * 53.3 + rnd.y * 27.1 + rnd.z * 9.7);
    if (pick > density) {
        return vec3(0.0);
    }
    vec3 v = p - (ip + 0.25 + 0.5 * rnd);
    v -= dir * dot(v, dir);
    float core = exp(-dot(v, v) / (sigma * sigma));
    // Power-law magnitudes (few bright, many faint) + blackbody tint from blue-white to warm K giants
    float mag = pick / max(density, 1e-3);
    float lum = gain * (0.10 + 0.90 * mag * mag * mag * mag);
    float temp = fract(rnd.z * 31.7 + rnd.x * 5.3);
    vec3 tint = mix(vec3(0.70, 0.82, 1.00), vec3(1.00, 0.84, 0.66), smoothstep(0.25, 0.95, temp));
    tint = mix(tint, vec3(1.0), 0.45);
    return tint * (lum * core * fade);
}

float hash21(vec2 p) {
    p = fract(p * vec2(127.1, 311.7));
    p += dot(p, p + 34.5);
    return fract(p.x * p.y);
}

float vnoise2(vec2 p) {
    vec2 i = floor(p);
    vec2 f = fract(p);
    f = f * f * (3.0 - 2.0 * f);
    float a = hash21(i);
    float b = hash21(i + vec2(1.0, 0.0));
    float c = hash21(i + vec2(0.0, 1.0));
    float d = hash21(i + vec2(1.0, 1.0));
    return mix(mix(a, b, f.x), mix(c, d, f.x), f.y);
}

float fbm_cirrus2(vec2 p) {
    mat2 rot = mat2(0.84, -0.54, 0.54, 0.84);
    float v = 0.62 * vnoise2(p);
    p = rot * p * 2.08 + vec2(9.2, -5.4);
    v += 0.38 * vnoise2(p);
    return v;
}

void main() {
    vec4 ray_h = u_inv_vp_centered * vec4(v_ndc, 0.0, 1.0);
    vec3 dir = normalize(ray_h.xyz / max(abs(ray_h.w), 1e-6) * sign(ray_h.w));

    vec3 sun_d = normalize(u_sun_dir);
    vec3 up_d = normalize(u_local_up);
    float alt = clamp(u_altitude_norm, 0.0, 1.0);

    // Physical Rayleigh zenith-to-horizon atmospheric sky dome (computed early to gate Milky Way ALU)
    float atmo_weight = u_planet_enabled * u_atmo_strength * pow(1.0 - alt, 1.55);
    float sun_elev = dot(up_d, sun_d);
    float day_sky = smoothstep(-0.14, 0.20, sun_elev);

    // Deep space: neutral black + crisp dusty Milky Way band with dark dust lanes + resolved
    // multi-magnitude star grain (visible in space AND from the night launchpad).
    vec3 space_col = vec3(0.0030, 0.0034, 0.0046);
    float night_vis = 1.0 - smoothstep(-0.08, 0.06, sun_elev);
    if (atmo_weight < 0.92 || day_sky < 0.45) {
        const vec3 GAL_N = vec3(0.420758, 0.781408, -0.460830);
        const vec3 GAL_CORE = vec3(-0.793794, 0.071221, -0.604003);
        const vec3 GAL_E = vec3(-0.439152, 0.619943, 0.650243);
        float gal_lat = dot(dir, GAL_N);
        float gal_x = dot(dir, GAL_CORE);
        float bulge = smoothstep(0.30, 1.0, gal_x);
        bulge *= bulge;
        float width = mix(0.105, 0.215, bulge);
        float gal_band = exp(-(gal_lat * gal_lat) / (width * width));
        float mw_boost = mix(0.80, 1.08, night_vis * (1.0 - alt));
        if (gal_band > 0.012) {
            // Galactic coordinates stretched along the plane: star clouds and dust filaments run with it
            vec3 q = vec3(gal_x, dot(dir, GAL_E), gal_lat * 2.4);
            float clouds = fbm3(q * 5.6 + vec3(1.3, 2.7, -0.9));
            float lanes = fbm3(q * vec3(10.5, 10.5, 15.0) - vec3(2.4, 0.8, 3.1));
            // The Great Rift: a meandering dark lane hugging the mid-plane + branching side filaments
            float rift_mid = (clouds - 0.48) * 0.16;
            float rift = exp(-pow((gal_lat - rift_mid) / (0.030 + 0.045 * bulge), 2.0));
            float filaments = 1.0 - abs(lanes * 2.0 - 1.0);
            float dust = rift * smoothstep(0.26, 0.74, lanes + 0.20 * bulge)
                       + smoothstep(0.50, 0.96, filaments) * gal_band * 0.34;
            float glow = gal_band * (0.30 + 0.95 * smoothstep(0.26, 0.78, clouds)) * (1.0 + 1.9 * bulge);
            glow *= 1.0 - 0.84 * clamp(dust, 0.0, 1.0);
            // Neutral palette: cool-white spiral arms warming to cream only inside the bulge
            vec3 mw_tint = mix(vec3(0.84, 0.90, 1.00), vec3(1.00, 0.94, 0.84), bulge);
            space_col += mw_tint * (glow * 0.036 * mw_boost);
        }
        // Resolved star grain: three magnitude classes, the faintest thickening inside the band
        float px = max(length(fwidth(dir)) * 0.7071, 1e-5);
        float in_band = 0.30 + 0.70 * gal_band;
        vec3 stars = star_layer(dir, 64.0, px, 0.22, 1.10, 17u)
                   + star_layer(dir, 150.0, px, 0.34, 0.42, 59u)
                   + star_layer(dir, 310.0, px, 0.55 * in_band, 0.17, 113u);
        space_col += stars * mw_boost;
    }

    float twilight_sky = exp(-pow((sun_elev + 0.01) / 0.14, 2.0));
    float view_elev = dot(dir, up_d);
    float pos_elev = clamp(view_elev, 0.0, 1.0);
    float horizon_t = pow(1.0 - pos_elev, 3.2);
    float horizon_glow_band = exp(-abs(view_elev) * 14.0);

    // Planet-specific Rayleigh zenith & horizon scatter driven by `u_atmo_tint`:
    // Terran cobalt blue, Ares warm butterscotch/rust, Cythera thick golden-amber, Thalassa deep teal-cyan
    vec3 tint = (dot(u_atmo_tint, u_atmo_tint) > 0.01) ? u_atmo_tint : vec3(0.35, 0.64, 0.98);
    float tint_luma = max(dot(tint, vec3(0.299, 0.587, 0.114)), 0.15);
    vec3 tint_norm = tint / tint_luma;
    float day_elev = smoothstep(0.0, 0.50, sun_elev);
    float mid_elev = smoothstep(-0.02, 0.35, sun_elev);
    float hor_elev = smoothstep(-0.04, 0.26, sun_elev);

    vec3 zenith_base = mix(vec3(0.05, 0.10, 0.22), vec3(0.14, 0.28, 0.50), day_elev) * tint_norm;
    vec3 zenith_col = mix(vec3(0.015, 0.058, 0.21), vec3(0.032, 0.145, 0.48), day_elev);
    // Preserve classic Terran cobalt when tint is Earth-blue; shift cleanly for Ares/Cythera/Thalassa
    float blue_match = smoothstep(0.10, 0.42, tint.b - tint.r) * (1.0 - smoothstep(0.08, 0.28, tint.g - tint.b * 0.72));
    zenith_col = mix(zenith_base * 0.72, zenith_col, blue_match * 0.72);

    vec3 mid_base = mix(tint * 0.42, tint * 0.88 + vec3(0.06), mid_elev);
    vec3 mid_terran = mix(vec3(0.09, 0.22, 0.48), vec3(0.17, 0.42, 0.77), mid_elev);
    vec3 mid_sky_col = mix(mid_base, mid_terran, blue_match * 0.70);

    vec3 hor_sunset = mix(vec3(0.82, 0.40, 0.16), tint * vec3(1.08, 0.64, 0.38), 0.30);
    vec3 hor_day = mix(tint * 0.96 + vec3(0.16), vec3(0.58, 0.76, 0.92), blue_match * 0.68);
    vec3 horizon_col = mix(hor_sunset, hor_day, hor_elev);

    vec3 sky_col = mix(zenith_col, mid_sky_col, pow(1.0 - pos_elev, 1.35));
    sky_col = mix(sky_col, horizon_col, horizon_t);
    // Hillaire (2020) ozone twilight belt + subtle multi-scattering horizon lift
    vec3 ozone_belt = mix(vec3(0.95, 0.48, 0.18), vec3(0.24, 0.44, 0.78), hor_elev);
    sky_col += mix(tint * 0.24, ozone_belt, twilight_sky) * horizon_glow_band * 0.48;
    sky_col += mix(vec3(0.12, 0.08, 0.06), vec3(0.08, 0.14, 0.24), day_elev) * (0.25 + 0.75 * horizon_t) * 0.18 * day_sky;

    // Silky Mie solar aureole & warm sunward horizon scattering
    float cos_sun = dot(dir, sun_d);
    float cos_sun_pos = max(cos_sun, 0.0);
    float cs2 = cos_sun_pos * cos_sun_pos;
    float cs6 = cs2 * cs2 * cs2;
    float mie_wide = cs6 * 0.16;
    float mie_aureole = pow(cos_sun_pos, 18.0) * 0.34 + pow(cos_sun_pos, 96.0) * 0.58;
    vec3 mie_tint = mix(vec3(1.0, 0.52, 0.22), mix(vec3(1.0, 0.92, 0.78), tint + vec3(0.28), 0.30), hor_elev);
    sky_col += mie_tint * (mie_wide * (0.35 + 0.65 * horizon_t) + mie_aureole) * day_sky;

    // Subtle wispy high-altitude cirrus cloud veil in the upper sky dome (altitude_norm < 0.45)
    float cirrus_vis = (1.0 - smoothstep(0.18, 0.45, alt)) * smoothstep(0.03, 0.18, view_elev) * u_planet_enabled * u_atmo_strength;
    if (cirrus_vis > 0.005 && day_sky > 0.02) {
        vec3 ref_axis = abs(up_d.y) < 0.95 ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0);
        vec3 sky_e = normalize(cross(ref_axis, up_d));
        vec3 sky_n = cross(up_d, sky_e);
        // Project ray onto an 11 km altitude cirrus plane (smoothly damped near horizon to avoid stretching)
        float denom = max(view_elev + 0.08, 0.10);
        vec2 c_uv = vec2(dot(dir, sky_e), dot(dir, sky_n)) / denom;
        // Shear & wind-drift along jetstream direction for long delicate cirrus streaks
        vec2 wind = vec2(u_time_s * 0.0045, u_time_s * 0.0014);
        vec2 streak_uv = vec2(c_uv.x * 0.42 + c_uv.y * 0.16, c_uv.y * 1.38 - c_uv.x * 0.24) + wind;
        // Fast 2x 2-octave FBM + 1 fine vnoise2 (60% less ALU than 3x 4-octave FBM, identical silky streaks)
        float warp = fbm_cirrus2(streak_uv * 0.95 + vec2(3.1, -1.7));
        float veil = fbm_cirrus2(streak_uv * 1.65 + vec2(warp * 1.15, -warp * 0.65));
        float wisp = vnoise2(streak_uv * 4.2 - vec2(warp * 0.9, warp * 1.3));
        float cirrus = smoothstep(0.50, 0.78, veil + (wisp - 0.48) * 0.32);
        // Fade cirrus gracefully near horizon and directly overhead so zenith stays deep cobalt
        float elev_mask = smoothstep(0.04, 0.24, view_elev) * (1.0 - smoothstep(0.68, 0.96, view_elev) * 0.35);
        cirrus *= elev_mask * cirrus_vis;
        // Silver-lining forward scatter when near Sun + warm twilight tint
        float silver_lining = pow(cos_sun_pos, 10.0) * 0.45;
        vec3 cirrus_col = mix(vec3(0.84, 0.89, 0.96), vec3(1.0, 0.72, 0.48), twilight_sky * 0.82);
        cirrus_col += mie_tint * silver_lining;
        sky_col = mix(sky_col, cirrus_col, clamp(cirrus * 0.48, 0.0, 0.52));
    }

    // Darken upper sky faster than horizon as the rocket climbs into the stratosphere
    float strat_fade = mix(1.0, 0.16 + 0.84 * horizon_t, smoothstep(0.08, 0.72, alt));
    vec3 col = mix(space_col, sky_col * day_sky * strat_fade + space_col * (1.0 - day_sky * 0.88), atmo_weight);

    // Crisp HDR Sun disc (~4.5 radiance to trigger post_fx bloom cleanly!) + multi-layered solar corona
    float sun_disc = smoothstep(0.99950, 0.99985, cos_sun);
    float sun_inner = pow(max(cos_sun, 0.0), 460.0) * 1.65;
    float sun_corona = pow(max(cos_sun, 0.0), 36.0) * 0.28;
    float sun_haze = pow(max(cos_sun, 0.0), 7.0) * 0.045;
    vec3 sun_rgb = vec3(1.0, 0.98, 0.93) * sun_disc * 4.5
                 + vec3(1.0, 0.93, 0.78) * sun_inner
                 + vec3(0.96, 0.84, 0.65) * sun_corona
                 + vec3(0.52, 0.68, 0.92) * sun_haze;

    // Subtle cinematic horizontal anamorphic optical sun flare streak in space (altitude_norm > 0.5)
    float space_flare_w = smoothstep(0.50, 0.82, alt);
    if (space_flare_w > 0.005 && cos_sun > 0.55) {
        vec3 flare_ref = abs(up_d.y) < 0.92 ? up_d : vec3(0.0, 1.0, 0.0);
        vec3 sun_right = normalize(cross(flare_ref, sun_d));
        vec3 sun_up = normalize(cross(sun_d, sun_right));
        vec3 delta = dir - sun_d * cos_sun;
        float dx = dot(delta, sun_right);
        float dy = dot(delta, sun_up);
        float anam_core = exp(-abs(dy) * 165.0) * exp(-abs(dx) * 8.5);
        float anam_wide = exp(-abs(dy) * 58.0) * exp(-abs(dx) * 3.8) * 0.32;
        vec3 flare_tint = mix(vec3(0.62, 0.82, 1.0), vec3(1.0, 0.94, 0.84), exp(-abs(dx) * 22.0));
        sun_rgb += flare_tint * (anam_core + anam_wide) * space_flare_w * 0.95;
    }

    // Slight warm attenuation when viewing sun low through thick launchpad atmosphere
    float sun_atmo_warm = atmo_weight * (1.0 - smoothstep(-0.05, 0.35, sun_elev));
    sun_rgb *= mix(vec3(1.0), vec3(1.0, 0.68, 0.38), sun_atmo_warm * 0.65);

    col += sun_rgb;

    // Preserve true HDR radiance (post_fx.rs runs Bloom + ACES Filmic on the RGBA16F target)
    frag_color = vec4(max(col, vec3(0.0)), 1.0);
}
