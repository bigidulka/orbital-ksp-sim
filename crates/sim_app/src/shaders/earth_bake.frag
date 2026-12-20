#version 330 core
in vec2 v_uv;

layout (location = 0) out vec4 out_albedo;
layout (location = 1) out vec4 out_aux;

const float PI = 3.14159265359;
const float TAU = 6.28318530718;

// Fast 3D Simplex Noise (Ashima / Gustavson) — executed ONCE at startup!
vec4 mod289(vec4 x) { return x - floor(x * (1.0 / 289.0)) * 289.0; }
vec3 mod289(vec3 x) { return x - floor(x * (1.0 / 289.0)) * 289.0; }
vec4 permute(vec4 x) { return mod289(((x * 34.0) + 1.0) * x); }
vec4 taylorInvSqrt(vec4 r) { return 1.79284291400159 - 0.85373472095314 * r; }

float snoise(vec3 v) {
    const vec2 C = vec2(1.0 / 6.0, 1.0 / 3.0);
    const vec4 D = vec4(0.0, 0.5, 1.0, 2.0);

    vec3 i  = floor(v + dot(v, C.yyy));
    vec3 x0 = v - i + dot(i, C.xxx);

    vec3 g = step(x0.yzx, x0.xyz);
    vec3 l = 1.0 - g;
    vec3 i1 = min(g.xyz, l.zxy);
    vec3 i2 = max(g.xyz, l.zxy);

    vec3 x1 = x0 - i1 + C.xxx;
    vec3 x2 = x0 - i2 + C.yyy;
    vec3 x3 = x0 - D.yyy;

    i = mod289(i);
    vec4 p = permute(permute(permute(
              i.z + vec4(0.0, i1.z, i2.z, 1.0))
            + i.y + vec4(0.0, i1.y, i2.y, 1.0))
            + i.x + vec4(0.0, i1.x, i2.x, 1.0));

    float n_ = 0.142857142857;
    vec3 ns = n_ * D.wyz - D.xzx;

    vec4 j = p - 49.0 * floor(p * ns.z * ns.z);
    vec4 x_ = floor(j * ns.z);
    vec4 y_ = floor(j - 7.0 * x_);

    vec4 x = x_ * ns.x + ns.yyyy;
    vec4 y = y_ * ns.x + ns.yyyy;
    vec4 h = 1.0 - abs(x) - abs(y);

    vec4 b0 = vec4(x.xy, y.xy);
    vec4 b1 = vec4(x.zw, y.zw);

    vec4 s0 = floor(b0) * 2.0 + 1.0;
    vec4 s1 = floor(b1) * 2.0 + 1.0;
    vec4 sh = -step(h, vec4(0.0));

    vec4 a0 = b0.xzyw + s0.xzyw * sh.xxyy;
    vec4 a1 = b1.xzyw + s1.xzyw * sh.zzww;

    vec3 p0 = vec3(a0.xy, h.x);
    vec3 p1 = vec3(a0.zw, h.y);
    vec3 p2 = vec3(a1.xy, h.z);
    vec3 p3 = vec3(a1.zw, h.w);

    vec4 norm = taylorInvSqrt(vec4(dot(p0, p0), dot(p1, p1), dot(p2, p2), dot(p3, p3)));
    p0 *= norm.x;
    p1 *= norm.y;
    p2 *= norm.z;
    p3 *= norm.w;

    vec4 m = max(0.6 - vec4(dot(x0, x0), dot(x1, x1), dot(x2, x2), dot(x3, x3)), 0.0);
    m = m * m;
    return 42.0 * dot(m * m, vec4(dot(p0, x0), dot(p1, x1), dot(p2, x2), dot(p3, x3)));
}

const mat3 OCT_ROT = mat3(
     0.80,  0.60,  0.00,
    -0.60,  0.80,  0.00,
     0.00,  0.00,  1.00
) * mat3(
     1.00,  0.00,  0.00,
     0.00,  0.80,  0.60,
     0.00, -0.60,  0.80
);

float fbm5(vec3 p) {
    float v = 0.0;
    float a = 0.52;
    for (int i = 0; i < 5; ++i) {
        v += a * snoise(p);
        p = OCT_ROT * (p * 2.06) + vec3(1.7, -2.3, 1.1);
        a *= 0.49;
    }
    return v;
}

float fbm3(vec3 p) {
    float v = 0.0;
    float a = 0.54;
    for (int i = 0; i < 3; ++i) {
        v += a * snoise(p);
        p = OCT_ROT * (p * 2.08) + vec3(-1.9, 1.4, 2.2);
        a *= 0.50;
    }
    return v;
}

float ridged3(vec3 p) {
    float v = 0.0;
    float a = 0.55;
    float w = 1.0;
    for (int i = 0; i < 3; ++i) {
        float n = 1.0 - abs(snoise(p));
        n = n * n * w;
        w = clamp(n * 1.8, 0.25, 1.0);
        v += n * a;
        p = OCT_ROT * (p * 2.15) + vec3(3.1, -1.7, -2.6);
        a *= 0.48;
    }
    return v;
}

float planet_elevation(vec3 p) {
    vec3 warp = vec3(
        fbm3(p * 1.45 + vec3(2.1, -1.3, 0.7)),
        fbm3(p * 1.45 + vec3(-3.4, 2.5, -1.8)),
        fbm3(p * 1.45 + vec3(0.9, 3.2, 4.1))
    );
    float base = fbm5(p * 1.85 + warp * 0.42);
    float ridge = ridged3(p * 4.4 + warp * 0.25);
    float fine_ridge = ridged3(p * 11.2 - warp * 0.18);
    float elev = base + 0.24 * (ridge - 0.42) + 0.08 * (fine_ridge - 0.40) - 0.06;

    // Shape the KSC equatorial launch site near body-fixed (+1, 0, 0):
    // Coastal Cape Canaveral-style peninsula to the west (+Z in body-fixed = West at lon 0),
    // dramatic ocean bay ~1.9 km east (-Z = East), and scenic inland mountain range west/NW.
    vec3 ksc_dir = vec3(1.0, 0.0, 0.0);
    float ang = acos(clamp(dot(p, ksc_dir), -1.0, 1.0));
    float ksc_influence = exp(-pow(ang / 0.22, 2.0));
    // At lon=0: body-fixed -Z is East, +Z is West, +Y is North.
    float east_rad = -p.z;
    float north_rad = p.y;
    float coast_wave = 0.005 * sin(north_rad * 34.0) + 0.003 * cos(north_rad * 76.0)
                     + 0.0018 * snoise(p * 18.0);
    // Shoreline sits ~2.0 km east (east_rad ~ +0.0034 on 600 km body)
    float ksc_target = (0.0034 + coast_wave - east_rad) * 1.75;
    // Inland mountain ridge west/north-west of KSC
    float mtn_band = exp(-pow((east_rad + 0.055) / 0.035, 2.0)) * exp(-pow((north_rad - 0.02) / 0.08, 2.0));
    ksc_target += mtn_band * (0.28 + 0.16 * ridge + 0.07 * fine_ridge);
    // Keep launchpad zone cleanly lowland coastal plain
    float pad_flat = exp(-pow(ang / 0.020, 2.0));
    ksc_target = mix(ksc_target, 0.035, pad_flat);

    return mix(elev, clamp(ksc_target, -0.35, 0.55), ksc_influence * 0.92);
}

float bake_clouds(vec3 p) {
    // Trade-wind zonal shear + organic cyclonic eddies for NASA Blue Marble cloud fronts
    float shear = sin(p.y * 5.2) * 0.16 + cos(p.y * 11.0) * 0.04;
    vec3 q = vec3(p.x * cos(shear) + p.z * sin(shear), p.y, -p.x * sin(shear) + p.z * cos(shear));

    vec3 swirl = vec3(
        fbm3(q * 2.05 + vec3(0.0, 1.7, 3.4)),
        fbm3(q * 2.05 + vec3(4.2, -2.1, 0.8)),
        fbm3(q * 2.05 + vec3(-2.6, 3.5, -1.9))
    );
    vec3 q_warped = q * 2.85 + swirl * 0.86;
    float c_macro = fbm5(q_warped);
    float c_front = fbm3(q_warped * 2.15 + vec3(swirl.y, -swirl.z, swirl.x) * 0.65);
    float lat_belt = 0.075 * exp(-pow(abs(p.y) - 0.50, 2.0) * 16.0)
                   + 0.055 * exp(-p.y * p.y * 26.0);
    float density = smoothstep(0.06, 0.54, c_macro * 0.78 + c_front * 0.24 + lat_belt);
    // Soft feathered fibrous cloud edges instead of blobby blobs
    float wisp = snoise(q * 13.5 + swirl * 1.55) * 0.14;
    return clamp(smoothstep(0.02, 0.94, density + wisp * smoothstep(0.05, 0.55, density)), 0.0, 1.0);
}

void main() {
    // Equirectangular projection matching EARTH_FRAG_SRC:
    // u = atan(z, x) / TAU + 0.5  => lon = (u - 0.5) * TAU in [-PI, PI]
    // v = asin(y) / PI + 0.5      => lat = (v - 0.5) * PI  in [-PI/2, PI/2]
    float lon = (v_uv.x - 0.5) * TAU;
    float lat = (v_uv.y - 0.5) * PI;
    float cl = cos(lat);
    vec3 local_n = normalize(vec3(cl * cos(lon), sin(lat), cl * sin(lon)));

    float elev = planet_elevation(local_n);
    float land_mask = smoothstep(-0.008, 0.014, elev);
    float abs_lat = abs(local_n.y);

    float ice_noise = fbm3(local_n * 5.2 + vec3(4.1, -1.7, 2.3)) * 0.085;
    float polar_ice = smoothstep(0.76, 0.87, abs_lat + ice_noise + max(elev, 0.0) * 0.16);

    // NASA Blue Marble Bathymetry: abyssal indigo -> pelagic cobalt -> turquoise continental shelves
    float shelf = smoothstep(-0.20, 0.004, elev);
    float shallow_reef = smoothstep(-0.042, 0.004, elev);
    float shoal_noise = fbm3(local_n * 14.0 + vec3(2.3, -4.1, 1.8)) * 0.5 + 0.5;
    vec3 deep_ocean = vec3(0.007, 0.032, 0.118);
    vec3 mid_ocean  = vec3(0.015, 0.095, 0.255);
    vec3 coastal    = vec3(0.045, 0.345, 0.435);
    vec3 turquoise  = vec3(0.088, 0.445, 0.495);
    vec3 ocean_col  = mix(deep_ocean, mid_ocean, shelf);
    ocean_col = mix(ocean_col, mix(coastal, turquoise, shoal_noise * 0.7), shallow_reef * 0.85);

    // NASA Blue Marble Terrestrial Biomes (desaturated realistic olive-forests & rich ochre deserts)
    float moisture = clamp(fbm3(local_n * 2.65 + vec3(9.4, -5.2, 3.8)) * 0.55 + 0.50, 0.0, 1.0);
    float detail_n = snoise(local_n * 26.0) * 0.085;
    float desert_lat = exp(-pow((abs_lat - 0.33) / 0.19, 2.0));
    float aridity = clamp(desert_lat * (1.18 - moisture * 0.92) + (0.40 - moisture) * 0.58, 0.0, 1.0);

    // Keep KSC coastal peninsula realistic Cape Canaveral sage-olive (matching clipmap terrain!)
    float ksc_green = exp(-pow(acos(clamp(local_n.x, -1.0, 1.0)) / 0.16, 2.0));
    aridity *= (1.0 - ksc_green * 0.85);

    vec3 rainforest = vec3(0.042, 0.118, 0.048);
    vec3 temperate  = vec3(0.085, 0.155, 0.072);
    vec3 savanna    = vec3(0.245, 0.240, 0.135);
    vec3 desert_lo  = vec3(0.585, 0.445, 0.285);
    vec3 desert_hi  = vec3(0.465, 0.295, 0.175);
    vec3 tundra     = vec3(0.205, 0.220, 0.178);
    vec3 rock_col   = vec3(0.275, 0.258, 0.242);
    vec3 snow_col   = vec3(0.840, 0.885, 0.930);

    vec3 green_col = mix(rainforest, temperate, smoothstep(0.12, 0.48, abs_lat));
    green_col = mix(green_col, savanna, smoothstep(0.56, 0.26, moisture));
    green_col = mix(green_col, vec3(0.115, 0.155, 0.085), ksc_green * 0.70);
    vec3 desert_col = mix(desert_lo, desert_hi, clamp(0.5 + detail_n * 3.4, 0.0, 1.0));
    vec3 land_col = mix(green_col, desert_col, smoothstep(0.26, 0.66, aridity));
    land_col = mix(land_col, tundra, smoothstep(0.56, 0.74, abs_lat));

    float mtn_rock = smoothstep(0.15, 0.33, elev + detail_n * 0.3);
    float mtn_snow = smoothstep(0.29, 0.46, elev + abs_lat * 0.14 + detail_n * 0.25);
    land_col = mix(land_col, rock_col, mtn_rock * 0.86);
    land_col = mix(land_col, snow_col, mtn_snow);
    land_col *= (1.0 + detail_n * 0.90);

    vec3 surface_albedo = mix(ocean_col, land_col, land_mask);
    surface_albedo = mix(surface_albedo, snow_col, polar_ice);

    // Pack land_mask including ice reduction so ocean glint stays off polar ice caps too
    float effective_land = clamp(max(land_mask, polar_ice), 0.0, 1.0);
    out_albedo = vec4(clamp(surface_albedo, 0.0, 1.0), effective_land);

    // Aux channels: R = clouds, G = night city lights, B = normalized elevation, A = ocean roughness
    float clouds = bake_clouds(local_n);

    float habitable = land_mask
                    * (1.0 - polar_ice)
                    * smoothstep(0.72, 0.40, abs_lat)
                    * smoothstep(0.26, 0.03, elev)
                    * (1.0 - smoothstep(0.55, 0.85, aridity) * 0.74);
    float coast_bias = 0.45 + 0.95 * smoothstep(0.10, 0.0, elev);
    float metro_region = smoothstep(0.14, 0.56, fbm3(local_n * 7.8 + vec3(-3.1, 2.4, 5.8)));
    float urban_cluster = pow(max(snoise(local_n * 42.0 + vec3(1.2, -4.5, 2.7)), 0.0), 2.8);
    float crisp_sparks = pow(max(snoise(local_n * 112.0 - vec3(2.3, 1.9, -3.4)), 0.0), 3.4);
    float city_density = clamp(habitable * coast_bias * metro_region * (urban_cluster * 0.80 + crisp_sparks * 1.90), 0.0, 1.0);

    float elev_01 = clamp(elev * 0.9 + 0.45, 0.0, 1.0);
    float ocean_rough = clamp(0.18 + 0.055 * snoise(local_n * 38.0), 0.08, 0.34);

    out_aux = vec4(clouds, city_density, elev_01, ocean_rough);
}
