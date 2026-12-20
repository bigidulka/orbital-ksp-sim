#version 330 core
in vec3 v_world_pos;

uniform vec3 u_camera_pos;
uniform vec3 u_planet_center;
uniform float u_radius;
uniform float u_atmo_radius;
uniform vec3 u_sun_dir;
uniform float u_altitude_norm;
uniform vec3 u_atmo_tint;
uniform mat3 u_body_basis;   // body-fixed -> render space (magnetic dipole frame for the auroras)
uniform float u_time_s;
uniform float u_aurora;      // 0 = none, 1 = emerald oxygen ovals (Terran/Thalassa), 2 = violet (Jovian)
uniform float u_sky_body;    // 1 = far "sky neighbour" pass without depth occlusion -> clip at the limb

out vec4 frag_color;

// Jimenez Interleaved Gradient Noise for band-free 5-step atmospheric raymarch
float ign(vec2 p) {
    return fract(52.9829189 * fract(dot(p, vec2(0.06711056, 0.00583715))));
}

// Compact 3D value noise for the auroral curtain sheets & rays
float hash31(vec3 p) {
    p = fract(p * vec3(443.8975, 397.2973, 491.1871));
    p += dot(p, p.yzx + 19.19);
    return fract((p.x + p.y) * p.z);
}

float vnoise3(vec3 p) {
    vec3 i = floor(p);
    vec3 f = fract(p);
    f = f * f * (3.0 - 2.0 * f);
    float n000 = hash31(i);
    float n100 = hash31(i + vec3(1.0, 0.0, 0.0));
    float n010 = hash31(i + vec3(0.0, 1.0, 0.0));
    float n110 = hash31(i + vec3(1.0, 1.0, 0.0));
    float n001 = hash31(i + vec3(0.0, 0.0, 1.0));
    float n101 = hash31(i + vec3(1.0, 0.0, 1.0));
    float n011 = hash31(i + vec3(0.0, 1.0, 1.0));
    float n111 = hash31(i + vec3(1.0, 1.0, 1.0));
    return mix(mix(mix(n000, n100, f.x), mix(n010, n110, f.x), f.y),
               mix(mix(n001, n101, f.x), mix(n011, n111, f.x), f.y), f.z);
}

void main() {
    float inv_r = 1.0 / max(u_radius, 1e-3);
    vec3 ro = (u_camera_pos - u_planet_center) * inv_r;
    vec3 to_frag = (v_world_pos - u_camera_pos) * inv_r;
    float t_back = length(to_frag);
    if (t_back <= 1e-6) discard;
    vec3 rd = to_frag / t_back;

    float r_a = max(u_atmo_radius * inv_r, 1.005);
    float h_top = r_a - 1.0;

    float b = dot(ro, rd);
    vec3 perp = ro - rd * b;
    float half_chord2 = r_a * r_a - dot(perp, perp);
    if (half_chord2 <= 0.0) discard;
    float half_chord = sqrt(half_chord2);

    float t0 = max(0.0, -b - half_chord);
    float t1 = min(t_back, -b + half_chord);
    if (t1 <= t0) discard;
    // Sky-neighbour bodies are drawn at the far plane without a depth buffer of their own: the shell
    // must not glow across the planet disc, so rays that strike the solid sphere are rejected here
    // (exactly what the depth test does for the focused planet).
    if (u_sky_body > 0.5 && b < 0.0 && dot(perp, perp) < 1.0) discard;

    vec3 sun_dir = normalize(u_sun_dir);
    float cos_theta = dot(rd, sun_dir);
    float phase_r = 0.75 * (1.0 + cos_theta * cos_theta);
    const float g = 0.76;
    float g2 = g * g;
    // Cornette-Shanks Mie phase (smoother forward lobe than bare Henyey-Greenstein)
    float phase_m = (1.5 * (1.0 - g2) / (2.0 + g2)) * (1.0 + cos_theta * cos_theta)
                  / pow(max(1.0 + g2 - 2.0 * g * cos_theta, 0.02), 1.5);

    const int STEPS = 5;
    float dt = (t1 - t0) / float(STEPS);
    float jitter = ign(gl_FragCoord.xy);
    float max_chord = max(2.0 * sqrt(2.0 * h_top), 1e-4);
    float step_w = dt / max_chord;

    vec3 rayleigh_acc = vec3(0.0);
    vec3 mie_acc = vec3(0.0);
    vec3 multi_acc = vec3(0.0);
    float airglow_acc = 0.0;
    vec3 aurora_acc = vec3(0.0);
    vec3 sun_bf = sun_dir * u_body_basis;

    // Derive planet-specific Rayleigh/Mie scattering palette from u_atmo_tint.
    // Terran default [0.35, 0.64, 0.98] preserves the exact original Rayleigh blue + golden sunset curve,
    // while Ares [0.84, 0.48, 0.32] gets rusty salmon-amber twilight, Cythera [0.86, 0.64, 0.88] gets
    // violet-gold scattering, and Jovian [0.68, 0.74, 0.56] gets golden-amber haze!
    const vec3 TERRAN_REF = vec3(0.35, 0.64, 0.98);
    vec3 tint_in = (dot(u_atmo_tint, u_atmo_tint) > 1e-4) ? u_atmo_tint : TERRAN_REF;
    float terran_delta = clamp(length(tint_in - TERRAN_REF) * 2.2, 0.0, 1.0);
    vec3 tint_norm = tint_in / max(max(tint_in.r, max(tint_in.g, tint_in.b)), 1e-4);

    vec3 rayleigh_base = mix(vec3(0.18, 0.54, 1.00), tint_norm, terran_delta * 0.92);
    vec3 mie_base = mix(vec3(1.00, 0.86, 0.66), mix(vec3(1.00, 0.86, 0.66), tint_norm, 0.48), terran_delta);
    vec3 ext_coeff = mix(vec3(0.20, 0.46, 0.96), mix(vec3(0.28), vec3(0.96) - tint_norm * 0.62, 0.85), terran_delta);
    // Hillaire (2020) ozone Chappuis-band absorption: absorbs green/orange relative to blue,
    // giving deep cobalt zeniths and warm golden-orange terminators without sharp bands.
    vec3 ozone_coeff = mix(vec3(0.065, 0.188, 0.008), vec3(0.02, 0.04, 0.01), terran_delta * 0.85);
    vec3 airglow_col = mix(vec3(0.06, 0.22, 0.26), tint_norm * 0.28, terran_delta * 0.80);

    vec3 view_trans = vec3(1.0);
    for (int i = 0; i < STEPS; ++i) {
        float t = t0 + (float(i) + jitter) * dt;
        vec3 p = ro + rd * t;
        float rp = length(p);
        float h_frac = clamp((rp - 1.0) / h_top, 0.0, 1.0);

        // Smooth C2 upper-atmosphere roll-off so the shell blends invisibly into vacuum
        float rem = 1.0 - h_frac;
        float edge_fade = rem * rem * (3.0 - 2.0 * rem);
        float dens_r = exp(-h_frac * 4.8) * edge_fade;
        float dens_m = exp(-h_frac * 9.0) * edge_fade;
        float dens_o = max(0.0, 1.0 - abs(h_frac - 0.30) / 0.22) * edge_fade;

        vec3 up_p = p / max(rp, 1e-5);
        float sun_dot = dot(up_p, sun_dir);

        float proj_sun = dot(p, sun_dir);
        float perp_sun = length(p - sun_dir * proj_sun);
        float shadow_cyl = smoothstep(0.978, 1.006, perp_sun);
        float shadow = mix(shadow_cyl, 1.0, smoothstep(-0.08, 0.06, sun_dot));

        // Smooth curved-path air mass around twilight. A flat secant can abruptly
        // saturate at the horizon, especially on the smaller atmospheric moons.
        float scale_r = h_top / 5.6;
        float grazing = sqrt(max(0.0, sun_dot * sun_dot + 2.0 * scale_r / rp));
        float sun_airmass = 2.0 / max(grazing + sun_dot, 0.085);
        vec3 sun_od = (ext_coeff * exp(-h_frac * 3.2) + ozone_coeff * (dens_o * 1.8)) * (sun_airmass * 0.20);
        vec3 sun_trans = exp(-clamp(sun_od, vec3(0.0), vec3(5.4)));

        // View-ray transmittance accumulates Rayleigh + Mie + ozone optical depth
        vec3 step_od = (ext_coeff * dens_r * 0.52 + ozone_coeff * dens_o * 0.35 + vec3(0.06) * dens_m) * step_w;
        vec3 sample_trans = view_trans * exp(-step_od * 0.5);
        view_trans *= exp(-step_od);

        rayleigh_acc += dens_r * sun_trans * sample_trans * shadow * step_w;
        mie_acc += dens_m * sun_trans * sample_trans * shadow * step_w;

        // Analytic isotropic multi-scattering approximation (Hillaire 2020 L_ms proxy)
        float ms_day = smoothstep(-0.18, 0.42, sun_dot);
        vec3 ms_col = mix(vec3(0.95, 0.54, 0.30), rayleigh_base, smoothstep(-0.04, 0.28, sun_dot));
        multi_acc += dens_r * ms_col * ms_day * sample_trans * step_w;

        float glow_layer = exp(-pow((h_frac - 0.24) / 0.14, 2.0));
        airglow_acc += glow_layer * (1.0 - shadow) * step_w;

        // Polar auroral curtains (64..78 deg magnetic latitude around a 10 deg tilted dipole, oval
        // pushed toward the night side): emerald lower fringe, violet crown, vertical shimmering rays.
        if (u_aurora > 0.5) {
            const vec3 MAG_AXIS = vec3(0.17365, 0.98481, 0.0);
            vec3 n_bf = up_p * u_body_basis;
            float hemi = (dot(n_bf, MAG_AXIS) >= 0.0) ? 1.0 : -1.0;
            float s_lat = dot(n_bf, normalize(MAG_AXIS * hemi - sun_bf * 0.07));
            float band = smoothstep(0.885, 0.925, s_lat) * (1.0 - smoothstep(0.955, 0.985, s_lat));
            float amt = band * (1.0 - smoothstep(-0.12, 0.22, sun_dot));
            if (amt > 0.004) {
                float sheet = vnoise3(vec3(n_bf.x * 7.0, n_bf.z * 7.0, u_time_s * 0.09 + hemi * 3.7));
                float rays = vnoise3(vec3(n_bf.z * 23.0 + sheet * 1.7, n_bf.x * 23.0, u_time_s * 0.21));
                float curtain = smoothstep(0.30, 0.85, sheet) * (0.35 + 0.65 * rays);
                float low = exp(-pow((h_frac - 0.30) / 0.17, 2.0));
                float high = exp(-pow((h_frac - 0.62) / 0.22, 2.0));
                float violet = step(1.5, u_aurora);
                vec3 a_col = mix(vec3(0.10, 1.00, 0.42), vec3(0.58, 0.24, 0.98), violet * 0.6) * low
                           + vec3(0.52, 0.22, 0.95) * high * (0.45 + 0.35 * violet);
                aurora_acc += a_col * (curtain * amt * step_w);
            }
        }
    }

    vec3 col = rayleigh_acc * rayleigh_base * phase_r * 2.25
             + mie_acc * mie_base * phase_m * 0.13
             + multi_acc * 0.24
             + airglow_col * airglow_acc * 0.16;

    float cam_dist = length(ro);
    float inside_fade = mix(smoothstep(0.04, 0.38, u_altitude_norm), 1.0, smoothstep(r_a * 0.985, r_a * 1.01, cam_dist));
    col *= inside_fade;

    col = col / (vec3(1.0) + col * 0.45);
    // Auroral emission is added after the scattering tone curve so the curtains stay saturated
    col += aurora_acc * 1.35;
    frag_color = vec4(col, 1.0);
}
