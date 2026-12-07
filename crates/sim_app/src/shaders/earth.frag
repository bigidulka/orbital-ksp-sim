#version 330 core
in vec3 v_local_dir;
in vec3 v_world_normal;
in vec3 v_world_pos;

uniform sampler2D u_albedo_tex;
uniform sampler2D u_aux_tex;
uniform vec3 u_camera_pos;
uniform vec3 u_sun_dir;
uniform float u_time_s;
uniform mat3 u_body_basis;
uniform float u_atmo_strength;
uniform float u_radius;
uniform int u_body_style;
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

// Deterministic 3D hash returning [0, 1]^3 cell jitter for Voronoi-style procedural impact craters
vec3 hash33(vec3 p) {
    p = fract(p * vec3(443.8975, 397.2973, 491.1871));
    p += dot(p, p.yxz + 19.19);
    return fract((p.xxy + p.yxx) * p.zyx);
}

// Single-octave 3D Voronoi impact crater field: returns (height_delta, rim_mask, bowl_mask)
vec3 crater_octave(vec3 p) {
    vec3 ip = floor(p);
    vec3 fp = fract(p);
    float min_d = 8.0;
    float seed_r = 0.5;
    for (int z = -1; z <= 1; ++z) {
        for (int y = -1; y <= 1; ++y) {
            for (int x = -1; x <= 1; ++x) {
                vec3 cell = vec3(float(x), float(y), float(z));
                vec3 rnd = hash33(ip + cell);
                vec3 diff = cell + (rnd * 0.72 + 0.14) - fp;
                float d = length(diff);
                if (d < min_d) {
                    min_d = d;
                    seed_r = rnd.x;
                }
            }
        }
    }
    float rad = mix(0.20, 0.42, seed_r);
    float r_norm = min_d / rad;
    // Concave bowl interior + sharp raised crater rim + soft outer ejecta skirt
    float bowl = 1.0 - smoothstep(0.0, 0.85, r_norm);
    float rim  = exp(-pow((r_norm - 0.92) / 0.16, 2.0));
    float h = rim * 0.52 - bowl * bowl * 0.75;
    return vec3(h, rim, bowl);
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
    float aa_detail
) {
    float one_minus_ndotv = 1.0 - ndotv;
    float fresnel_limb = pow(one_minus_ndotv, 3.0);
    float omnv2 = one_minus_ndotv * one_minus_ndotv;
    float sharp_limb = omnv2 * omnv2 * omnv2;
    vec3 atmo_col = (dot(u_atmo_tint, u_atmo_tint) > 1e-4) ? u_atmo_tint : vec3(0.35, 0.64, 0.98);
    vec3 half_v = normalize(sun_dir + view_dir);

    if (u_body_style == 1) {
        // --- Style 1: Ares (rusty-ochre highlands, dark basaltic maria/Valles Marineris canyons, white polar CO2 ice caps) ---
        float macro = fbm4_3d(n_obj * 3.2 + vec3(1.7, -0.9, 2.4));
        float detail = fbm4_3d(n_obj * 11.5 - vec3(4.2, 2.8, -1.9));
        float fine = vnoise3(n_obj * 36.0 + vec3(2.1, -3.4, 5.7)) * aa_detail;

        // Equatorial rift canyon band (Valles Marineris style) + dark basaltic basins
        float eq_band = exp(-pow((n_obj.y - 0.08 * sin(n_obj.x * 4.0 + n_obj.z * 3.0)) / 0.14, 2.0));
        float canyon_n = abs(fbm4_3d(n_obj * 5.8 + vec3(0.4, 1.9, -2.6)) * 2.0 - 1.0);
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

        float height_sig = macro * 0.55 + detail * 0.35 - canyon * 0.65 + fine * 0.12;
        vec3 bumped_n = world_bump_from_height(height_sig, world_n, world_pos, 0.48 * (1.0 - polar_cap * 0.6));

        float ndotl_b = max(dot(bumped_n, sun_dir), 0.0);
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
        float drift = u_time_s * 0.035;
        float cd = cos(drift);
        float sd = sin(drift);
        vec3 p_rot = vec3(n_obj.x * cd - n_obj.z * sd, n_obj.y, n_obj.x * sd + n_obj.z * cd);

        float warp_a = fbm4_3d(p_rot * 2.8 + vec3(0.0, 1.3, -2.1));
        float warp_b = fbm4_3d(p_rot * 5.6 + vec3(warp_a * 2.2, -warp_a * 1.6, u_time_s * 0.012));
        // Characteristic Venusian chevron / V-wave equatorial super-rotation bands
        float chevron = p_rot.y * 10.5 + (warp_a - 0.5) * 4.4 + (warp_b - 0.5) * 2.2
                      + abs(p_rot.y) * sin(atan(p_rot.z, p_rot.x) * 2.0 + drift * 1.4) * 1.25;
        float band_wave = 0.5 + 0.5 * sin(chevron);
        float wisp = fbm4_3d(vec3(p_rot.x * 7.5 + warp_b * 1.6, p_rot.y * 14.0, p_rot.z * 7.5));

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
        vec3 lit = cloud_col * (vec3(0.022, 0.016, 0.028) + (0.14 + ndotl_c * 1.06) * soft_day * sun_tint)
                 + mix(gold_cream, vec3(1.0, 0.92, 0.82), 0.5) * sheen;

        float day_haze = smoothstep(-0.22, 0.26, ndotl);
        vec3 haze_col = mix(atmo_col, vec3(0.94, 0.76, 0.58), twilight * 0.55 + 0.22);
        lit = mix(lit, haze_col * (0.76 + 0.48 * fresnel_limb), clamp(u_atmo_strength * day_haze * (0.08 + 0.54 * fresnel_limb), 0.0, 0.74));
        lit += haze_col * sharp_limb * day_haze * u_atmo_strength * 0.75;
        return lit;
    }

    if (u_body_style == 3) {
        // --- Style 3: Jovian (Jupiter-style latitude belts, turbulent zonal eddies & Great Oval Storm!) ---
        float drift = u_time_s * 0.010;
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
        return lit;
    }

    if (u_body_style == 4) {
        // --- Style 4: Thalassa (sparkling sapphire ocean moon + archipelago islands + swirling white clouds) ---
        float cont = fbm4_3d(n_obj * 3.8 + vec3(-2.3, 1.1, 4.5));
        float fine = fbm4_3d(n_obj * 12.5 + vec3(5.2, -3.7, 1.9));
        float isl_h = cont * 0.68 + fine * 0.32;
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
        float c_drift = u_time_s * 0.018;
        float cc = cos(c_drift);
        float sc = sin(c_drift);
        vec3 c_dir = vec3(n_obj.x * cc - n_obj.z * sc, n_obj.y, n_obj.x * sc + n_obj.z * cc);
        float c_warp = fbm4_3d(c_dir * 3.4 + vec3(1.9, -2.6, 0.8));
        float c_raw = fbm4_3d(c_dir * 6.8 + vec3(c_warp * 1.9, -c_warp * 1.4, 2.2));
        float clouds = u_atmo_strength * smoothstep(0.50, 0.78, c_raw);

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
                    * smoothstep(-0.02, 0.15, ndotl) * ocean_mask * (1.0 - clouds * 0.85);

        vec3 lit = surf_albedo * (vec3(0.012, 0.018, 0.032) + ndotl_b * 1.15 * soft_day * sun_tint)
                 + sun_tint * glint;

        vec3 cloud_albedo = mix(vec3(0.88, 0.91, 0.96), vec3(1.0, 0.56, 0.28), twilight * 0.78);
        vec3 cloud_col = cloud_albedo * (0.015 + 0.95 * smoothstep(-0.18, 0.86, ndotl));
        lit = mix(lit, cloud_col, clouds * 0.90);

        float day_haze = smoothstep(-0.18, 0.26, ndotl);
        vec3 haze_col = mix(atmo_col, vec3(0.92, 0.44, 0.18), twilight * 0.72);
        lit = mix(lit, haze_col * (0.68 + 0.50 * fresnel_limb), clamp(u_atmo_strength * day_haze * (0.05 + 0.52 * fresnel_limb), 0.0, 0.74));
        lit += haze_col * sharp_limb * day_haze * u_atmo_strength * 0.74;
        return lit;
    }

    // --- Style 5 (default fallback for airless worlds: Selene, Glacies, Pyros, Deimos, Cryon) ---
    // Multi-scale procedural Voronoi impact craters + regolith/ice albedo + Lommel-Seeliger lunar shading!
    float maria = fbm4_3d(n_obj * 2.9 + vec3(3.1, -1.8, 2.7));
    float regolith = fbm4_3d(n_obj * 13.0 - vec3(2.4, 4.7, -3.2));
    vec3 c_big = crater_octave(n_obj * 4.4 + vec3(0.7, -1.3, 2.1));
    vec3 c_med = crater_octave(n_obj * 11.2 + vec3(-3.4, 2.8, 0.9));
    vec3 c_sml = (aa_detail > 0.02)
        ? crater_octave(n_obj * 26.0 + vec3(5.1, -4.2, -1.6)) * aa_detail
        : vec3(0.0);

    float crater_h = c_big.x * 0.58 + c_med.x * 0.30 + c_sml.x * 0.14;
    float rim_bright = clamp(c_big.y * 0.55 + c_med.y * 0.40 + c_sml.y * 0.25, 0.0, 1.0);
    float bowl_dark  = clamp(c_big.z * 0.55 + c_med.z * 0.35, 0.0, 1.0);

    // Blend regolith/highlands/maria between u_primary_col and u_secondary_col
    float highland_t = smoothstep(0.32, 0.72, maria + (regolith - 0.5) * 0.22);
    vec3 albedo = mix(u_secondary_col, u_primary_col, highland_t);
    albedo *= (0.86 + 0.26 * regolith);
    albedo *= (1.0 - bowl_dark * 0.18 + rim_bright * 0.22);

    float h_total = crater_h + (regolith - 0.5) * 0.22 + (maria - 0.5) * 0.18;
    vec3 bumped_n = world_bump_from_height(h_total, world_n, world_pos, 0.62);

    // Sharp airless terminator + Lommel-Seeliger lunar photometric shading (flat full-moon phase + crisp raking crater shadows!)
    float mu0 = max(dot(bumped_n, sun_dir), 0.0);
    float mu  = max(dot(bumped_n, view_dir), 0.02);
    float geom_term = smoothstep(-0.025, 0.045, ndotl);
    float lommel_seeliger = (2.0 * mu0) / (mu0 + mu + 0.18);
    float airless_diff = mix(mu0, lommel_seeliger, 0.58) * geom_term;

    // Subtle icy glint for bright cyan/ice moons (e.g., Glacies) without making rocky moons plastic
    float ice_hint = clamp((u_primary_col.b + u_primary_col.g) * 0.5 - u_primary_col.r, 0.0, 0.5) * 2.0;
    float ice_spec = pow(max(dot(bumped_n, half_v), 0.0), 36.0) * ice_hint * 0.28 * geom_term;

    vec3 sun_tint = vec3(1.02, 0.99, 0.95);
    return albedo * (vec3(0.008, 0.009, 0.011) + airless_diff * 1.12 * sun_tint) + sun_tint * ice_spec;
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
            aa_detail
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
        float bump_scale = land_mask * (1.1 + 2.4 * smoothstep(0.48, 0.78, elev_01));
        vec3 local_bumped = normalize(
            local_n
            + t_e * ((elev_01 - e_r) * bump_scale)
            + t_n * ((elev_01 - e_u) * bump_scale)
        );
        shaded_n = normalize(u_body_basis * local_bumped + detail_world_grad);
    }

    // Drifting clouds + parallax cloud shadow from pre-baked R channel
    float cloud_shift = u_time_s * 0.0022;
    vec2 cloud_uv = vec2(uv.x + cloud_shift, uv.y);
    float clouds = u_atmo_strength * textureGrad(u_aux_tex, cloud_uv, duv_dx, duv_dy).r;

    // Distance-adaptive procedural wispy cumulus cloud-top detail in LEO (100-400 km)!
    float cloud_top_relief = 0.0;
    if (detail_w > 0.01 && u_atmo_strength > 0.1 && clouds > 0.015) {
        // Rotate local_n by the exact same longitudinal drift as cloud_uv so detail stays locked to cloud fronts!
        float drift_rad = -cloud_shift * 6.28318530718;
        float cd = cos(drift_rad);
        float sd = sin(drift_rad);
        vec3 cloud_dir = vec3(local_n.x * cd - local_n.z * sd, local_n.y, local_n.x * sd + local_n.z * cd);

        float dc_macro = fbm2_detail(cloud_dir * 78.0 + vec3(-3.5, 6.2, 2.8));
        float dc_wisp  = vnoise3(cloud_dir * 215.0 + vec3(dc_macro * 1.4, -dc_macro * 1.1, 4.7));
        float detail_cloud = dc_macro * 0.62 + dc_wisp * 0.38;

        // Carve feathery cumulus edges and crisp bright billowing cloud tops without blurring macro fronts
        float edge_env = smoothstep(0.02, 0.36, clouds) * (1.0 - smoothstep(0.72, 0.98, clouds) * 0.55);
        float eroded = clouds + (detail_cloud - 0.50) * 0.46 * edge_env * detail_w;
        clouds = clamp(smoothstep(0.04, 0.94, eroded), 0.0, 1.0);
        cloud_top_relief = (detail_cloud - 0.48) * 0.24 * detail_w * smoothstep(0.18, 0.78, clouds);
    }

    float cloud_shadow = 0.0;
    if (u_atmo_strength > 0.5 && ndotl > -0.05) {
        vec3 local_sun = normalize(transpose(u_body_basis) * sun_dir);
        vec3 sun_tangent = local_sun - local_n * dot(local_sun, local_n);
        vec2 sh_uv = dir_to_equirect(normalize(local_n + sun_tangent * 0.0085));
        sh_uv.x += cloud_shift;
        float c_sh = textureGrad(u_aux_tex, sh_uv, duv_dx, duv_dy).r;
        cloud_shadow = c_sh * smoothstep(-0.02, 0.25, ndotl) * 0.48;
    }

    // Day / Night Terminator Lighting + Warm Sunset Band
    float ndotl_bump = max(dot(shaded_n, sun_dir), 0.0);
    float soft_day = smoothstep(-0.14, 0.18, ndotl);
    float twilight = exp(-pow((ndotl + 0.015) / 0.135, 2.0)) * u_atmo_strength;

    vec3 sun_tint = mix(vec3(1.0, 0.96, 0.90), vec3(1.0, 0.44, 0.14), twilight * 0.85);
    vec3 direct_surface = surface_albedo * (ndotl_bump * 1.15 * soft_day) * sun_tint * (1.0 - cloud_shadow);
    vec3 ambient_surface = surface_albedo * vec3(0.010, 0.015, 0.026);

    // Crisp HDR GGX Ocean Specular Sun-Glint (strictly ocean-masked; exceeds 1.05 at specular core for Bloom!)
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
    float nh2 = ndoth * ndoth;
    float nh4 = nh2 * nh2;
    float nh8 = nh4 * nh4;
    float nh16 = nh8 * nh8;
    float broad_glint = (nh16 * nh16) * 0.38;
    float glint_intensity = (ggx_d * fresnel * 0.72 + broad_glint) * smoothstep(-0.02, 0.15, ndotl);
    vec3 ocean_glint = sun_tint * glint_intensity * ocean_mask * (1.0 - clouds * 0.88) * (1.0 - cloud_shadow);

    vec3 lit_surface = ambient_surface + direct_surface + ocean_glint;

    // Night-Side Crisp Golden City Light Clusters (subtle HDR sparks on dense metro hubs)
    float night_mask = smoothstep(0.05, -0.16, ndotl);
    vec3 city_col = mix(vec3(1.0, 0.56, 0.14), vec3(1.0, 0.86, 0.50), smoothstep(0.22, 0.80, city_density));
    vec3 city_glow = city_col * city_density * night_mask * (1.0 - clouds * 0.74) * 2.15;

    // Composite Animated Clouds (calibrated below 0.90 so clouds look crisp white without blowing out bloom)
    float cloud_lit = smoothstep(-0.18, 0.88, ndotl);
    vec3 cloud_albedo = mix(vec3(0.86, 0.89, 0.93), vec3(1.0, 0.52, 0.24), twilight * 0.82);
    vec3 cloud_col = cloud_albedo * (0.012 + (0.96 + cloud_top_relief) * cloud_lit) + city_glow * 0.12;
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

    // Calibrated HDR radiance for post_fx.rs (normal surfaces 0.10..0.88, ocean glint / limb > 1.05)
    frag_color = vec4(clamp(composite, vec3(0.0), vec3(3.2)), 1.0);
}
