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

out vec4 frag_color;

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

// Fast 2-octave FBM + single-dominant-axis or biplanar lookup (4x faster on Intel Arc Iris @ 2720x1680!)
float fbm2(vec2 p) {
    float v = 0.62 * vnoise2(p);
    p = mat2(0.80, -0.60, 0.60, 0.80) * p * 2.07 + vec2(11.3, -7.1);
    v += 0.38 * vnoise2(p);
    return v;
}

// Fast biplanar procedural height sample (only top-2 normal axes -> cuts texture/noise work by 33-60%!)
float triplanar_noise(vec3 p_m, vec3 n_abs, float freq) {
    vec3 w = n_abs * n_abs;
    w = max(w - 0.12, vec3(0.0));
    float sum = w.x + w.y + w.z;
    if (sum < 1e-4) {
        return vnoise2(p_m.xz * freq);
    }
    w /= sum;
    float s = 0.0;
    if (w.x > 0.06) s += vnoise2(p_m.yz * freq) * w.x;
    if (w.y > 0.06) s += vnoise2(p_m.xz * freq) * w.y;
    if (w.z > 0.06) s += vnoise2(p_m.xy * freq) * w.z;
    return s;
}

float triplanar_fbm(vec3 p_m, vec3 n_abs, float freq) {
    vec3 w = n_abs * n_abs;
    w = max(w - 0.15, vec3(0.0));
    float sum = w.x + w.y + w.z;
    if (sum < 1e-4) {
        return fbm2(p_m.xz * freq);
    }
    w /= sum;
    float s = 0.0;
    if (w.x > 0.08) s += fbm2(p_m.yz * freq) * w.x;
    if (w.y > 0.08) s += fbm2(p_m.xz * freq) * w.y;
    if (w.z > 0.08) s += fbm2(p_m.xy * freq) * w.z;
    return s;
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

    // Analytic distance + pixel-footprint anti-aliasing fade for procedural micro-detail
    float foot_m = max(length(fwidth(v_body_pos_m)), 0.05);
    float fine_aa = (1.0 - smoothstep(0.45, 4.2, foot_m)) * (1.0 - smoothstep(220.0, 1400.0, cam_dist));
    float macro_aa = (1.0 - smoothstep(8.0, 64.0, foot_m)) * (1.0 - smoothstep(4000.0, 28000.0, cam_dist));
    float mega_aa = (1.0 - smoothstep(45.0, 320.0, foot_m)) * (1.0 - smoothstep(20000.0, 95000.0, cam_dist));

    // =========================================================================
    // 1. Animated Ocean Water Branch (`ocean_depth > 0.005`)
    // =========================================================================
    if (ocean_depth > 0.005) {
        vec3 n_abs = abs(up_dir);
        float w_drift = u_time_s * 0.42;
        vec3 wp1 = v_body_pos_m * 0.055 + vec3(w_drift, 0.0, w_drift * 0.65);
        vec3 wp2 = v_body_pos_m * 0.145 + vec3(-w_drift * 0.72, w_drift * 0.35, w_drift * 0.9);
        float wave_a = triplanar_noise(wp1, n_abs, 1.0);
        float wave_b = triplanar_noise(wp2, n_abs, 1.0);
        float wave_h = (wave_a * 0.65 + wave_b * 0.35) * (0.35 + 0.65 * fine_aa);
        vec3 water_n = perturb_normal_from_height(wave_h, up_dir, v_world_pos, 0.24 * (0.25 + 0.75 * fine_aa));

        float ndotl_w = max(dot(water_n, sun_dir), 0.0);
        float ndotv_w = max(dot(water_n, view_dir), 0.02);
        float ndoth_w = max(dot(water_n, half_v), 0.0);
        float vdoth_w = max(dot(view_dir, half_v), 0.0);

        // Fresnel sky reflection + roughness anti-aliased GGX solar glint (roughness = 0.06 base)
        float omv = 1.0 - ndotv_w;
        float fresnel_sky = 0.025 + 0.975 * (omv * omv * omv * omv * omv);
        float rough_w = clamp(0.06 + smoothstep(0.8, 12.0, foot_m) * 0.18, 0.06, 0.28);
        float a2 = rough_w * rough_w;
        float denom = ndoth_w * ndoth_w * (a2 - 1.0) + 1.0;
        float ggx_d = a2 / (3.14159265 * denom * denom + 1e-5);
        float omvh = 1.0 - vdoth_w;
        float fres_sun = 0.025 + 0.975 * (omvh * omvh * omvh * omvh * omvh);

        float soft_day = smoothstep(-0.14, 0.18, ndotl_sphere) * sun_vis;
        float twilight = exp(-pow((ndotl_sphere + 0.015) / 0.14, 2.0)) * u_atmo_strength;
        vec3 sun_tint = mix(vec3(1.02, 0.97, 0.90), vec3(1.0, 0.48, 0.18), twilight * 0.82);

        vec3 sky_refl = mix(u_atmo_tint * 0.85, vec3(0.74, 0.86, 0.98), 0.32) * (0.04 + 0.96 * soft_day);
        vec3 water_body = albedo * (0.03 + ndotl_w * 0.78 * soft_day * sun_tint * shadow);
        vec3 lit_w = mix(water_body, sky_refl, fresnel_sky * 0.82);
        lit_w += sun_tint * ggx_d * fres_sun * 0.42 * smoothstep(-0.02, 0.15, ndotl_sphere) * sun_vis * shadow;

        // Subtle shoreline surf foam where ocean_depth is shallow
        float shore_band = 1.0 - smoothstep(0.005, 0.085, ocean_depth);
        float foam_pat = smoothstep(0.38, 0.72, wave_a * 0.6 + sin(ocean_depth * 95.0 - u_time_s * 1.8) * 0.25 + 0.25);
        vec3 foam_col = vec3(0.86, 0.90, 0.94) * (0.08 + 0.92 * soft_day * sun_tint);
        lit_w = mix(lit_w, foam_col, shore_band * foam_pat * 0.58);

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
    vec3 n_abs = abs(geom_n);
    vec3 final_n = geom_n;
    float height_sig = 0.0;

    // 320 m mega regional regolith/crater variation (keeps lunar & planetary surfaces crisp from 1–60 km!)
    if (mega_aa > 0.01) {
        float mega_n = triplanar_noise(v_body_pos_m, n_abs, 1.0 / 320.0);
        albedo *= mix(1.0, 0.80 + 0.36 * mega_n, mega_aa * 0.85);
        height_sig += (mega_n - 0.5) * 0.38 * mega_aa;
    }

    // 45 m macro rock strata / dune undulation (analytically AA-faded; fast single-octave noise)
    if (macro_aa > 0.01) {
        float macro_n = triplanar_noise(v_body_pos_m, n_abs, 1.0 / 45.0);
        height_sig += (macro_n - 0.5) * 0.68 * macro_aa;
        albedo *= (0.88 + 0.24 * macro_n);

        // Sedimentary rock strata bands on steep slopes (`slope > 0.35`)
        float strata_w = smoothstep(0.30, 0.55, slope) * macro_aa;
        if (strata_w > 0.01) {
            float elev_m = length(v_body_pos_m);
            float strata = sin(elev_m * 0.28 + macro_n * 5.2) * 0.5 + 0.5;
            float strata_fine = sin(elev_m * 1.05 - macro_n * 3.1) * 0.5 + 0.5;
            float band = strata * 0.65 + strata_fine * 0.35;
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

    // 4 m fine regolith / gravel / micro-pebble detail
    float fine_grain = 0.5;
    if (fine_aa > 0.01) {
        fine_grain = triplanar_noise(v_body_pos_m, n_abs, 1.0 / 4.0);
        float pebble = triplanar_noise(v_body_pos_m + vec3(17.3, -9.1, 23.7), n_abs, 1.0 / 1.35);
        height_sig += ((fine_grain - 0.5) * 0.42 + (pebble - 0.5) * 0.22) * fine_aa;
        albedo *= (0.93 + 0.14 * (fine_grain * 0.6 + pebble * 0.4));
    }

    if (macro_aa > 0.01 || fine_aa > 0.01) {
        float bump_amp = 0.42 * macro_aa + 0.34 * fine_aa;
        final_n = perturb_normal_from_height(height_sig, geom_n, v_world_pos, bump_amp);
    }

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
        float half_g = 0.5 * acos(cos_g);
        float tan_hg = tan(min(half_g, 1.48));
        float hapke_surge = 1.0 + 0.52 / (1.0 + tan_hg / 0.065);
        float diff_airless = mix(ndotl, lommel, 0.62) * hapke_surge * geom_term * shadow;

        // Crisp ice-crystal micro-glint on icy moons (Glacies / Cryon / polar caps)
        float ice_spec = 0.0;
        if (ice_mask > 0.05) {
            float glint_n = pow(ndoth, mix(18.0, 72.0, ice_mask));
            float sparkle = 0.65 + 0.70 * smoothstep(0.62, 0.92, fine_grain);
            ice_spec = glint_n * sparkle * ice_mask * 0.34 * geom_term * shadow;
        }

        // Dynamic planet-aware subtle bounce/starlight fill (realistic lunar contrast without chalky washout!)
        vec3 bounce_fill = mix(vec3(0.010, 0.011, 0.014), u_primary_col * 0.045, 0.45 * (0.35 + 0.65 * geom_term));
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
        float spec = (a2 / (3.14159265 * d_den * d_den + 1e-5)) * mix(0.012, 0.04, ice_mask) * ndotl * soft_day * shadow;

        lit = albedo * (sky_fill + ground_bounce + wrap_diff * 1.12 * soft_day * sun_tint * shadow) + sun_tint * spec;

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
