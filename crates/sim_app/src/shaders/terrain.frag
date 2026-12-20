#version 330 core
in vec3 v_world_pos;
in vec3 v_sphere_n;
in vec2 v_ksc_en;
in float v_height_m;
in float v_radial_dist; // signed inland distance in meters (>0 land, <0 ocean)
in float v_ring_t;
in float v_is_water;

uniform vec3 u_camera_pos;
uniform vec3 u_sun_dir;
uniform float u_time_s;
uniform float u_alt_m;
uniform float u_fade_alpha; // 1.0 below 30 km -> 0.0 at 70 km
uniform vec3 u_engine_light_pos;
uniform vec3 u_engine_light_col;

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

float fbm2_2d(vec2 p) {
    float v = 0.62 * vnoise2(p);
    p = mat2(0.80, -0.60, 0.60, 0.80) * p * 2.08 + vec2(7.3, -4.1);
    v += 0.38 * vnoise2(p);
    return v;
}

float fbm3_2d(vec2 p) {
    float v = 0.0;
    float a = 0.5;
    mat2 rot = mat2(0.80, -0.60, 0.60, 0.80);
    for (int i = 0; i < 3; ++i) {
        v += a * vnoise2(p);
        p = rot * p * 2.05 + vec2(7.3, -4.1);
        a *= 0.5;
    }
    return v;
}

float fbm_lod_2d(vec2 p, float dist_m) {
    return (dist_m > 2500.0) ? fbm2_2d(p) : fbm3_2d(p);
}

float fbm2_bump(vec2 p) {
    float v = 0.62 * vnoise2(p);
    p = mat2(0.80, -0.60, 0.60, 0.80) * p * 2.13 + vec2(5.1, -3.7);
    v += 0.38 * vnoise2(p);
    return v;
}

vec3 gerstner_water_normal(vec2 ksc_en, vec3 sphere_n, vec3 t_e, vec3 t_n, float time_s, float aa) {
    const float TAU = 6.28318530718;
    const float LATTICE_M = 4096.0;
    const float G_REF = 9.81;
    const vec3 WAVE_M[4] = vec3[4](
        vec3(131.0, 59.0, -97.0),
        vec3(-89.0, 167.0, 113.0),
        vec3(223.0, -181.0, 263.0),
        vec3(-397.0, 313.0, -271.0)
    );
    const vec4 WAVE_AMP = vec4(0.24, 0.17, 0.095, 0.052);
    const vec4 WAVE_K = vec4(0.26592, 0.33810, 0.59738, 0.87989);
    vec3 pos_local = t_e * ksc_en.x + t_n * ksc_en.y;
    vec3 slope = vec3(0.0);
    float pinch = 0.0;
    for (int i = 0; i < 4; ++i) {
        vec3 kv = WAVE_M[i] * (TAU / LATTICE_M);
        float omega = sqrt(G_REF * WAVE_K[i]);
        float ph = dot(kv, pos_local) - omega * time_s;
        float amp = WAVE_AMP[i] * aa;
        slope += kv * (amp * cos(ph));
        pinch += 0.62 * WAVE_K[i] * amp * sin(ph);
    }
    slope -= sphere_n * dot(slope, sphere_n);
    return normalize(sphere_n * max(1.0 - pinch, 0.2) - slope);
}

void main() {
    // Smooth outer radial fade + 30..70 km altitude cross-fade into baked orbital Earth.
    // Below 14 km (`u_fade_alpha > 1.5` sentinel), the clipmap is drawn FIRST as opaque geometry and
    // we NEVER discard, allowing hardware Early-Z / Hi-Z to run at full speed across low-altitude terrain!
    // Above 14 km, earth_program draws first and terrain blends smoothly with `edge_fade` (zero pop!).
    float edge_fade = 1.0 - smoothstep(0.76, 0.99, v_ring_t);
    float alpha = (u_fade_alpha > 1.5) ? 1.0 : (u_fade_alpha * edge_fade);
    if (u_fade_alpha <= 1.5 && alpha <= 0.005) discard;

    // Anti-aliased procedural noise footprint in meters per pixel along ground
    vec2 fw_en = fwidth(v_ksc_en);
    float px_m = max(length(fw_en), 0.1);
    float aa_micro  = 1.0 - smoothstep(0.45, 2.2, px_m);   // filters 0.48/m grain
    float aa_surf   = 1.0 - smoothstep(4.5, 22.0, px_m);   // filters shoreline surf waves
    float aa_scrub  = 1.0 - smoothstep(22.0, 120.0, px_m); // filters 0.0065/m scrub & micro-bump
    float aa_forest = 1.0 - smoothstep(75.0, 340.0, px_m); // filters 0.0021/m pine clusters
    float aa_strata = 1.0 - smoothstep(14.0, 65.0, px_m);  // filters mountain height-contour strata rings!

    vec3 sphere_n = normalize(v_sphere_n);
    vec3 sun_dir = normalize(u_sun_dir);
    vec3 to_cam = u_camera_pos - v_world_pos;
    float cam_dist = length(to_cam);
    vec3 view_dir = to_cam / max(cam_dist, 1e-4);

    // Local tangent basis aligned to the planet surface for micro-bump and wave normals
    vec3 t_up = abs(sphere_n.y) < 0.95 ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0);
    vec3 t_e = normalize(cross(t_up, sphere_n));
    vec3 t_n = cross(sphere_n, t_e);

    // Pixel-exact coastline evaluation in fragment shader (eliminates coarse triangle sawtooth along beach!)
    float se_curve_f = clamp(v_ksc_en.y * 0.18, -550.0, 700.0);
    float coast_x_f = 1920.0
                    + se_curve_f
                    + 380.0 * sin(v_ksc_en.y * 0.00042 + 0.4)
                    + 220.0 * cos(v_ksc_en.y * 0.00105 - 0.8)
                    + (fbm_lod_2d(v_ksc_en * 0.00028, cam_dist) - 0.5) * 620.0;
    float inland_m = coast_x_f - v_ksc_en.x;
    float is_water_f = 1.0 - smoothstep(-28.0, 32.0, inland_m);

    // Screen-space derivatives must be evaluated in uniform control flow before ocean/land branching
    vec3 dpdx = dFdx(v_world_pos);
    vec3 dpdy = dFdy(v_world_pos);

    float near_w = (1.0 - smoothstep(140.0, 2200.0, cam_dist)) * aa_micro;
    float mid_w  = (1.0 - smoothstep(4500.0, 32000.0, cam_dist)) * aa_scrub;

    vec3 albedo;
    vec3 final_n;
    float hard_mask = 0.0;
    float wet_shore_mask = 0.0;
    float foam_amt = 0.0;

    // --- Branch-Culled Ocean vs Land Shading (Ocean skips ALL land biome/concrete/bump ALU!) ---
    if (is_water_f > 0.995) {
        // Pure ocean pixel: bathymetry + optional coastal surf waves + animated capillary wave normals
        float offshore_m = max(-inland_m, 0.0);
        float water_depth = clamp(offshore_m / 6500.0, 0.0, 1.0);
        vec3 shallow_turquoise = vec3(0.055, 0.34, 0.40);
        vec3 mid_coastal       = vec3(0.024, 0.185, 0.32);
        vec3 deep_atlantic     = vec3(0.010, 0.068, 0.185);
        vec3 water_col = mix(shallow_turquoise, mid_coastal, smoothstep(0.0, 0.35, water_depth));
        water_col = mix(water_col, deep_atlantic, smoothstep(0.25, 1.0, water_depth));

        // Only evaluate rolling surf-breaker FBM inside the 320 m coastal surf zone!
        if (offshore_m < 325.0) {
            float surf_zone = smoothstep(-18.0, 20.0, offshore_m) * (1.0 - smoothstep(110.0, 320.0, offshore_m));
            float wave_phase = offshore_m * 0.052 + u_time_s * 1.65 + fbm_lod_2d(v_ksc_en * 0.005, cam_dist) * 4.2;
            float s_w = max(sin(wave_phase), 0.0);
            float s_w2 = s_w * s_w;
            float surf_crest = (s_w2 * s_w2) * aa_surf;
            float shore_foam = (1.0 - smoothstep(0.0, 48.0, offshore_m)) * mix(0.55, 0.65 + 0.35 * sin(u_time_s * 1.9 + v_ksc_en.y * 0.025), aa_surf);
            foam_amt = clamp(surf_crest * surf_zone * 0.72 + shore_foam * 0.78, 0.0, 1.0);
            water_col = mix(water_col, vec3(0.76, 0.83, 0.86), foam_amt * 0.68);
        }

        vec3 water_n = sphere_n;
        if (aa_scrub > 0.01) {
            water_n = gerstner_water_normal(v_ksc_en, sphere_n, t_e, t_n, u_time_s, aa_scrub);
        }

        albedo = water_col;
        final_n = water_n;
    } else {
        // Land & shoreline transition pixel
        vec3 geom_n = normalize(cross(dpdx, dpdy));
        if (dot(geom_n, sphere_n) < 0.0) {
            geom_n = -geom_n;
        }
        float facet_suppress = clamp(
            is_water_f * 0.98
            + smoothstep(0.28, 0.72, v_ring_t) * 0.90
            + smoothstep(3500.0, 14000.0, u_alt_m) * 0.88
            + (1.0 - aa_scrub) * 0.72,
            0.0,
            1.0
        );
        vec3 surf_n = normalize(mix(geom_n, sphere_n, facet_suppress));

        float slope = 1.0 - clamp(dot(surf_n, sphere_n), 0.0, 1.0);
        float dist_ksc = length(v_ksc_en);

        // Multi-scale pixel-filtered procedural detail (LOD-switched 3-oct near / 2-oct > 2.5 km)
        float micro_grain = (near_w > 0.01) ? (vnoise2(v_ksc_en * 0.48) - 0.5) * near_w : 0.0;
        float scrub_var   = (mid_w > 0.01)
            ? mix(0.5, fbm_lod_2d(v_ksc_en * 0.0065 + vec2(1.4, -2.2), cam_dist), mid_w)
            : 0.5;
        float forest_var  = (aa_forest > 0.01)
            ? mix(0.45, fbm_lod_2d(v_ksc_en * 0.0021 - vec2(4.7, 3.1), cam_dist), aa_forest)
            : 0.45;
        float macro_var   = fbm_lod_2d(v_ksc_en * 0.00038 + vec2(0.8, 5.2), cam_dist);

        // --- 1. Art-Directed Cape Canaveral / Vandenberg Coastal Palette (Zero Neon Green!) ---
        vec3 sage_dark   = vec3(0.110, 0.145, 0.085);
        vec3 sage_olive  = vec3(0.180, 0.200, 0.110);
        vec3 dry_scrub   = vec3(0.240, 0.230, 0.160);
        vec3 pine_forest = vec3(0.065, 0.095, 0.058);

        vec3 flora_col = mix(sage_dark, sage_olive, smoothstep(0.25, 0.78, scrub_var));
        float scrub_patch_raw = (aa_forest > 0.01)
            ? mix(0.42, fbm_lod_2d(v_ksc_en * 0.0032 + vec2(8.1, -6.3), cam_dist), aa_forest)
            : 0.42;
        float scrub_patch = smoothstep(0.54, 0.80, scrub_patch_raw);
        flora_col = mix(flora_col, dry_scrub, scrub_patch * 0.68);

        float clear_zone = smoothstep(115.0, 240.0, dist_ksc);
        float forest_mask = smoothstep(0.52, 0.76, forest_var + (macro_var - 0.5) * 0.25) * clear_zone * smoothstep(180.0, 620.0, inland_m);
        flora_col = mix(flora_col, pine_forest, forest_mask * 0.82);

        float campus_mask = 1.0 - smoothstep(280.0, 680.0, dist_ksc);
        vec3 pad_grass = mix(vec3(0.145, 0.170, 0.100), vec3(0.195, 0.205, 0.128), scrub_var);
        vec3 grass_col = mix(flora_col, pad_grass, campus_mask * 0.62);
        grass_col *= (1.0 + micro_grain * 0.16 + (scrub_var - 0.5) * 0.08);

        // Barrier-island coastal beach: wet tide-line -> bright sunlit dune sand -> subtle sea-oats swale
        float dry_beach_mask = (1.0 - smoothstep(28.0, 290.0, inland_m)) * smoothstep(-28.0, 14.0, inland_m);
        wet_shore_mask = (1.0 - smoothstep(-12.0, 62.0, inland_m)) * smoothstep(-36.0, 6.0, inland_m);
        float dune_ridge = sin(inland_m * 0.085 + macro_var * 5.4) * 0.5 + 0.5;
        vec3 dry_sand = vec3(0.52, 0.46, 0.35) * (0.91 + 0.12 * dune_ridge + micro_grain * 0.14);
        vec3 wet_sand = vec3(0.24, 0.22, 0.18) * (0.95 + micro_grain * 0.10);
        vec3 sand_col = mix(dry_sand, wet_sand, wet_shore_mask * 0.88);
        vec3 land_col = mix(grass_col, sand_col, clamp(dry_beach_mask * (1.0 - campus_mask * 0.85), 0.0, 1.0));

        // Inland hills -> exposed sedimentary mountain rock strata with ridged scree -> alpine snowcaps
        float rock_mask = clamp(smoothstep(220.0, 880.0, v_height_m) + smoothstep(0.050, 0.22, slope) * 0.88, 0.0, 1.0);
        float rock_ridge = 1.0 - abs(vnoise2(v_ksc_en * 0.011 + vec2(3.7, -2.1)) * 2.0 - 1.0);
        rock_ridge *= rock_ridge;
        float strata = sin(v_height_m * 0.032 + macro_var * 5.0 + rock_ridge * 1.4) * 0.085 * aa_strata;
        vec3 rock_col = vec3(0.27, 0.255, 0.24) * (0.86 + macro_var * 0.22 + rock_ridge * 0.16 + strata);
        land_col = mix(land_col, rock_col, rock_mask * 0.88);

        float snow_line = 1320.0 + (macro_var - 0.5) * 320.0 + slope * 650.0;
        float snow_mask = smoothstep(snow_line, snow_line + 420.0, v_height_m);
        vec3 snow_col = vec3(0.80, 0.84, 0.89);
        land_col = mix(land_col, snow_col, snow_mask * 0.90);

        // --- 2. Space Center Concrete Apron, Crawlerway & VAB Plaza (evaluated only inside KSC bounding radius!) ---
        if (dist_ksc < 420.0) {
            float e = v_ksc_en.x;
            float n = v_ksc_en.y;

            float pad_oct = max(max(abs(e), abs(n)), (abs(e) + abs(n)) * 0.7071);
            float pad_apron = 1.0 - smoothstep(38.0, 46.0, pad_oct);
            float pad_berm  = (1.0 - smoothstep(45.0, 58.0, pad_oct)) * (1.0 - pad_apron);

            float cw_len = smoothstep(-8.0, 8.0, n) * (1.0 - smoothstep(182.0, 202.0, n));
            float crawlerway_bed = (1.0 - smoothstep(9.5, 13.0, abs(e))) * cw_len;
            float crawlerway_berm = (1.0 - smoothstep(12.5, 19.5, abs(e))) * cw_len * (1.0 - crawlerway_bed);
            float crawler_treads = (1.0 - smoothstep(1.8, 3.2, abs(abs(e) - 4.4))) * crawlerway_bed;

            float vab_plaza = 1.0 - smoothstep(48.0, 62.0, max(abs(e) * 0.92, abs(n - 185.0)));

            float spur_len = smoothstep(-265.0, -245.0, e) * (1.0 - smoothstep(-20.0, 0.0, e));
            float service_spur = (1.0 - smoothstep(4.2, 6.2, abs(n - 185.0))) * spur_len;
            float tracking_pad = 1.0 - smoothstep(22.0, 30.0, length(vec2(e + 275.0, n - 185.0)));

            float berm_mask = clamp(max(pad_berm, crawlerway_berm), 0.0, 1.0) * (1.0 - is_water_f);
            vec3 berm_col = vec3(0.24, 0.225, 0.185) * (0.94 + micro_grain * 0.18);
            land_col = mix(land_col, berm_col, berm_mask * 0.72);

            float slab_mask = clamp(max(pad_apron, max(vab_plaza, tracking_pad)), 0.0, 1.0);
            float gravel_mask = clamp(max(crawlerway_bed, service_spur), 0.0, 1.0);
            hard_mask = clamp(max(slab_mask, gravel_mask), 0.0, 1.0) * (1.0 - is_water_f);

            // Compute slab_var and scorch_noise ONLY when actually on a hard concrete/gravel surface!
            if (hard_mask > 0.01) {
                float slab_var = fbm3_2d(v_ksc_en * 0.065) - 0.5;
                vec3 weathered_concrete = vec3(0.38, 0.37, 0.35) * (1.0 + slab_var * 0.14 + micro_grain * 0.14);
                if (pad_apron > 0.01) {
                    float scorch_noise = fbm3_2d(v_ksc_en * 0.11 + vec2(2.1, -1.7));
                    float scorch_rad = 1.0 - smoothstep(10.0, 36.0, dist_ksc + (scorch_noise - 0.5) * 12.0);
                    float trench_scorch = (1.0 - smoothstep(6.0, 14.0, abs(n))) * (1.0 - smoothstep(16.0, 42.0, abs(e)));
                    float scorch = clamp(max(scorch_rad * 0.85, trench_scorch * 0.78), 0.0, 1.0) * pad_apron;
                    weathered_concrete = mix(weathered_concrete, vec3(0.11, 0.105, 0.10), scorch * 0.78);
                }

                vec3 gravel_col = mix(vec3(0.28, 0.285, 0.275), vec3(0.33, 0.325, 0.31), clamp(0.5 + slab_var * 1.4, 0.0, 1.0));
                gravel_col *= (1.0 + micro_grain * 0.20);
                gravel_col = mix(gravel_col, vec3(0.21, 0.21, 0.205), crawler_treads * 0.62);

                vec3 hard_col = mix(gravel_col, weathered_concrete, slab_mask);
                land_col = mix(land_col, hard_col, hard_mask);
            }
        }

        // --- 3. 2-Octave Micro-Bump Terrain Normal Perturbation (Pixel-filtered so horizon never shimmers!) ---
        vec3 land_n = surf_n;
        if (is_water_f < 0.92 && mid_w > 0.01) {
            float eps = mix(2.5, 18.0, clamp(cam_dist / 8000.0, 0.0, 1.0));
            float freq = mix(0.045, 0.0045, clamp(cam_dist / 12000.0, 0.0, 1.0));
            float b0 = fbm2_bump(v_ksc_en * freq);
            float bx = fbm2_bump((v_ksc_en + vec2(eps, 0.0)) * freq);
            float by = fbm2_bump((v_ksc_en + vec2(0.0, eps)) * freq);
            float bump_amp = mix(0.28, 0.04, hard_mask) * (0.72 + 1.05 * rock_mask + 0.45 * forest_mask) * mid_w;
            vec3 bump_grad = (t_e * (b0 - bx) + t_n * (b0 - by)) * bump_amp;
            land_n = normalize(surf_n + bump_grad);
        }

        // Blend shoreline water only along the narrow 60 m beach transition band (is_water_f > 0.005)
        if (is_water_f > 0.005) {
            float offshore_m = max(-inland_m, 0.0);
            float water_depth = clamp(offshore_m / 6500.0, 0.0, 1.0);
            vec3 shallow_turquoise = vec3(0.055, 0.34, 0.40);
            vec3 mid_coastal       = vec3(0.024, 0.185, 0.32);
            vec3 deep_atlantic     = vec3(0.010, 0.068, 0.185);
            vec3 water_col = mix(shallow_turquoise, mid_coastal, smoothstep(0.0, 0.35, water_depth));
            water_col = mix(water_col, deep_atlantic, smoothstep(0.25, 1.0, water_depth));

            float surf_zone = smoothstep(-18.0, 20.0, offshore_m) * (1.0 - smoothstep(110.0, 320.0, offshore_m));
            float wave_phase = offshore_m * 0.052 + u_time_s * 1.65 + fbm_lod_2d(v_ksc_en * 0.005, cam_dist) * 4.2;
            float s_w = max(sin(wave_phase), 0.0);
            float s_w2 = s_w * s_w;
            float surf_crest = (s_w2 * s_w2) * aa_surf;
            float shore_foam = (1.0 - smoothstep(0.0, 48.0, offshore_m)) * mix(0.55, 0.65 + 0.35 * sin(u_time_s * 1.9 + v_ksc_en.y * 0.025), aa_surf);
            foam_amt = clamp((surf_crest * surf_zone * 0.72 + shore_foam * 0.78) * is_water_f, 0.0, 1.0);
            water_col = mix(water_col, vec3(0.76, 0.83, 0.86), foam_amt * 0.68);

            vec3 water_n = sphere_n;
            if (is_water_f > 0.15 && aa_scrub > 0.01) {
                water_n = gerstner_water_normal(v_ksc_en, sphere_n, t_e, t_n, u_time_s, aa_scrub);
            }

            albedo = mix(land_col, water_col, is_water_f);
            final_n = normalize(mix(land_n, water_n, is_water_f));
        } else {
            albedo = land_col;
            final_n = land_n;
        }
    }

    // --- 5. Physically-Inspired Warm Sunlight, Cool Sky Ambient & Sparkling Water Glint ---
    float ndotl_sphere = dot(sphere_n, sun_dir);
    float ndotl = max(dot(final_n, sun_dir), 0.0);
    float soft_day = smoothstep(-0.14, 0.18, ndotl_sphere);
    float twilight = exp(-pow((ndotl_sphere + 0.015) / 0.135, 2.0));

    // Warm golden direct sunlight vs cool atmospheric blue sky fill on shadowed slopes
    vec3 sun_tint = mix(vec3(1.04, 0.96, 0.86), vec3(1.0, 0.46, 0.16), twilight * 0.84);
    vec3 sky_amb  = mix(vec3(0.014, 0.020, 0.036), vec3(0.14, 0.22, 0.36), soft_day);
    float hemi = 0.65 + 0.35 * clamp(dot(final_n, sphere_n), 0.0, 1.0);

    vec3 lit = albedo * (sky_amb * hemi + sun_tint * ndotl * 1.18 * soft_day);

    // Sparkling HDR GGX ocean sun-glint + subtle grazing wet-sand sheen (glint > 1.05 triggers Bloom!)
    float water_spec_mask = clamp(is_water_f + wet_shore_mask * (1.0 - is_water_f) * 0.45, 0.0, 1.0);
    if (water_spec_mask > 0.03 && ndotl_sphere > -0.05) {
        vec3 h = normalize(sun_dir + view_dir);
        float ndoth = max(dot(final_n, h), 0.0);
        float vdoth = max(dot(view_dir, h), 0.0);
        float a2 = mix(0.018, 0.055, foam_amt);
        float denom = ndoth * ndoth * (a2 - 1.0) + 1.0;
        float ggx_d = a2 / (3.14159265 * denom * denom + 1e-5);
        float omv = 1.0 - vdoth;
        float omv2 = omv * omv;
        float fresnel = 0.025 + 0.975 * (omv2 * omv2 * omv);
        float glint = (ggx_d * fresnel * 0.52 + pow(ndoth, 42.0) * 0.42) * smoothstep(-0.02, 0.16, ndotl_sphere);
        lit += sun_tint * glint * water_spec_mask * (1.0 - foam_amt * 0.72);
        // Subtle sky reflection on calm grazing water
        float ndotv = max(dot(final_n, view_dir), 0.0);
        float water_fres = pow(1.0 - ndotv, 4.5) * is_water_f * (1.0 - foam_amt * 0.8);
        vec3 sky_refl = mix(vec3(0.28, 0.48, 0.74), vec3(0.72, 0.42, 0.24), twilight * 0.7) * soft_day;
        lit = mix(lit, sky_refl, clamp(water_fres * 0.55, 0.0, 0.58));
    }

    // --- 5b. Launchpad 39A Night Floodlights (dusk/night sodium + LED pools when real Sun sets) ---
    // Smoothly ramp on as sun_elev (`ndotl_sphere`) drops below +0.10 so dusk->night never pops or crushes black!
    float night_flood = 1.0 - smoothstep(-0.05, 0.10, ndotl_sphere);
    float dist_ksc_pad = length(v_ksc_en);
    if (night_flood > 0.005 && dist_ksc_pad < 120.0 && is_water_f < 0.5) {
        // 4 corner perimeter floodlight masts around Pad 39A apron (+ broad bounce wash)
        vec2 m0 = vec2( 34.0,  34.0);
        vec2 m1 = vec2(-34.0,  34.0);
        vec2 m2 = vec2( 34.0, -34.0);
        vec2 m3 = vec2(-34.0, -34.0);
        float p0 = 1.0 / (1.0 + dot(v_ksc_en - m0, v_ksc_en - m0) / 680.0);
        float p1 = 1.0 / (1.0 + dot(v_ksc_en - m1, v_ksc_en - m1) / 680.0);
        float p2 = 1.0 / (1.0 + dot(v_ksc_en - m2, v_ksc_en - m2) / 680.0);
        float p3 = 1.0 / (1.0 + dot(v_ksc_en - m3, v_ksc_en - m3) / 680.0);
        float center_pool = exp(-dot(v_ksc_en, v_ksc_en) / 1950.0);
        float apron_fill = exp(-dot(v_ksc_en, v_ksc_en) / 5400.0) * 0.22;
        float radial_env = 1.0 - smoothstep(68.0, 120.0, dist_ksc_pad);

        // Balanced high-pressure sodium perimeter pools + crisp warm-white LED center wash (no glare clipping)
        vec3 sodium_col = vec3(1.02, 0.72, 0.42);
        vec3 led_col    = vec3(0.98, 0.88, 0.76);
        vec3 flood_light = (sodium_col * (p0 + p1 + p2 + p3) * 0.34 + led_col * (center_pool * 0.72 + apron_fill))
                         * night_flood * radial_env * (1.0 - is_water_f);
        vec3 pad_albedo = mix(albedo, max(albedo, vec3(0.28, 0.27, 0.25)), hard_mask * 0.55);
        lit += pad_albedo * flood_light;
    }

    // --- 6. Dynamic Inverse-Square Orange Rocket Engine Exhaust Ground Illumination ---
    float eng_power = max(u_engine_light_col.r, max(u_engine_light_col.g, u_engine_light_col.b));
    if (eng_power > 0.001) {
        vec3 to_eng = u_engine_light_pos - v_world_pos;
        float d2 = dot(to_eng, to_eng);
        float atten = 1.0 / (1.0 + d2 / 900.0);
        if (atten > 0.002) {
            vec3 eng_dir = to_eng * inversesqrt(max(d2, 1e-4));
            float eng_ndotl = clamp(dot(final_n, eng_dir) * 0.75 + 0.25, 0.0, 1.0);
            vec3 bounce_albedo = mix(albedo, max(albedo, vec3(0.32, 0.28, 0.24)), hard_mask * 0.55);
            lit += bounce_albedo * u_engine_light_col * (atten * eng_ndotl * 2.4);
        }
    }

    // --- 7. True Photographic Aerial Perspective (Rayleigh Horizon Haze + Mie Sunward Scattering) ---
    float alt_density = exp(-max(u_alt_m, 0.0) / 8500.0);
    float opt_depth = (cam_dist / 34000.0) * (0.18 + 0.82 * alt_density);
    float fog_factor = 1.0 - exp(-opt_depth);
    fog_factor = clamp(fog_factor * smoothstep(250.0, 4200.0, cam_dist), 0.0, 0.90);

    // Match SKY_FRAG_SRC horizon_col + Mie forward scattering toward the Sun
    vec3 rayleigh_horizon = mix(vec3(0.66, 0.36, 0.18), vec3(0.56, 0.74, 0.90), smoothstep(-0.04, 0.26, ndotl_sphere));
    float cos_view_sun = max(dot(-view_dir, sun_dir), 0.0);
    float cvs2 = cos_view_sun * cos_view_sun;
    float mie_fwd = (cvs2 * cvs2 * cos_view_sun) * 0.38 + pow(cos_view_sun, 18.0) * 0.28;
    vec3 mie_peach = mix(vec3(1.0, 0.56, 0.26), vec3(1.0, 0.88, 0.72), smoothstep(-0.02, 0.28, ndotl_sphere));
    vec3 aerial_col = (rayleigh_horizon + mie_peach * mie_fwd) * (0.04 + 0.96 * soft_day);

    float luma = dot(lit, vec3(0.2126, 0.7152, 0.0722));
    lit = mix(lit, vec3(luma), fog_factor * 0.22);
    lit = mix(lit, aerial_col, fog_factor);

    // Calibrated HDR radiance (normal ground stays ~0.12..0.82; sun-glint & rocket engine glow can exceed 1.05 for Bloom!)
    frag_color = vec4(clamp(lit, vec3(0.0), vec3(4.0)), alpha);
}
