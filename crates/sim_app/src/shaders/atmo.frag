#version 330 core
in vec3 v_world_pos;

uniform vec3 u_camera_pos;
uniform vec3 u_planet_center;
uniform float u_radius;
uniform float u_atmo_radius;
uniform vec3 u_sun_dir;
uniform float u_altitude_norm;
uniform vec3 u_atmo_tint;

out vec4 frag_color;

// Jimenez Interleaved Gradient Noise for band-free 5-step atmospheric raymarch
float ign(vec2 p) {
    return fract(52.9829189 * fract(dot(p, vec2(0.06711056, 0.00583715))));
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

    vec3 sun_dir = normalize(u_sun_dir);
    float cos_theta = dot(rd, sun_dir);
    float phase_r = 0.75 * (1.0 + cos_theta * cos_theta);
    const float g = 0.74;
    float phase_m = (1.0 - g * g) / pow(max(1.0 + g * g - 2.0 * g * cos_theta, 0.02), 1.5);

    const int STEPS = 5;
    float dt = (t1 - t0) / float(STEPS);
    float jitter = ign(gl_FragCoord.xy);
    float max_chord = max(2.0 * sqrt(2.0 * h_top), 1e-4);
    float step_w = dt / max_chord;

    vec3 rayleigh_acc = vec3(0.0);
    vec3 mie_acc = vec3(0.0);
    float airglow_acc = 0.0;

    // Derive planet-specific Rayleigh/Mie scattering palette from u_atmo_tint.
    // Terran default [0.35, 0.64, 0.98] preserves the exact original Rayleigh blue + golden sunset curve,
    // while Ares [0.84, 0.48, 0.32] gets rusty salmon-amber twilight, Cythera [0.86, 0.64, 0.88] gets
    // violet-gold scattering, and Jovian [0.68, 0.74, 0.56] gets golden-amber haze!
    const vec3 TERRAN_REF = vec3(0.35, 0.64, 0.98);
    vec3 tint_in = (dot(u_atmo_tint, u_atmo_tint) > 1e-4) ? u_atmo_tint : TERRAN_REF;
    float terran_delta = clamp(length(tint_in - TERRAN_REF) * 2.2, 0.0, 1.0);
    vec3 tint_norm = tint_in / max(max(tint_in.r, max(tint_in.g, tint_in.b)), 1e-4);

    vec3 rayleigh_base = mix(vec3(0.20, 0.58, 1.00), tint_norm, terran_delta * 0.92);
    vec3 mie_base = mix(vec3(1.00, 0.84, 0.62), mix(vec3(1.00, 0.84, 0.62), tint_norm, 0.48), terran_delta);
    vec3 ext_coeff = mix(vec3(0.20, 0.46, 0.96), mix(vec3(0.28), vec3(0.96) - tint_norm * 0.62, 0.85), terran_delta);
    vec3 airglow_col = mix(vec3(0.06, 0.22, 0.26), tint_norm * 0.28, terran_delta * 0.80);

    for (int i = 0; i < STEPS; ++i) {
        float t = t0 + (float(i) + jitter) * dt;
        vec3 p = ro + rd * t;
        float rp = length(p);
        float h_frac = clamp((rp - 1.0) / h_top, 0.0, 1.0);

        float edge_fade = (1.0 - h_frac) * (1.0 - h_frac);
        float dens_r = exp(-h_frac * 4.6) * edge_fade;
        float dens_m = exp(-h_frac * 8.8) * edge_fade;

        vec3 up_p = p / max(rp, 1e-5);
        float sun_dot = dot(up_p, sun_dir);

        float proj_sun = dot(p, sun_dir);
        float perp_sun = length(p - sun_dir * proj_sun);
        float shadow_cyl = smoothstep(0.978, 1.006, perp_sun);
        float shadow = mix(shadow_cyl, 1.0, smoothstep(-0.08, 0.06, sun_dot));

        float sun_airmass = 1.0 / max(sun_dot + 0.16, 0.045);
        vec3 sun_trans = exp(-ext_coeff * clamp(sun_airmass * 0.20 * exp(-h_frac * 3.2), 0.0, 5.2));

        rayleigh_acc += dens_r * sun_trans * shadow * step_w;
        mie_acc += dens_m * sun_trans * shadow * step_w;

        float glow_layer = exp(-pow((h_frac - 0.24) / 0.14, 2.0));
        airglow_acc += glow_layer * (1.0 - shadow) * step_w;
    }

    vec3 col = rayleigh_acc * rayleigh_base * phase_r * 2.15
             + mie_acc * mie_base * phase_m * 0.12
             + airglow_col * airglow_acc * 0.16;

    float cam_dist = length(ro);
    float inside_fade = mix(smoothstep(0.04, 0.38, u_altitude_norm), 1.0, smoothstep(r_a * 0.985, r_a * 1.01, cam_dist));
    col *= inside_fade;

    col = col / (vec3(1.0) + col * 0.45);
    frag_color = vec4(col, 1.0);
}
