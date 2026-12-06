#version 330 core
layout (location = 0) in vec2 a_pos_en;
layout (location = 1) in float a_ring_t;

uniform mat4 u_view_proj;
uniform vec3 u_planet_center;
uniform float u_radius;
uniform vec3 u_anchor_up;    // unit normal at sub-rocket surface point (render space)
uniform vec3 u_anchor_east;  // local East tangent (render space)
uniform vec3 u_anchor_north; // local North tangent (render space)
uniform vec2 u_ksc_offset;   // (East, North) meters of sub-rocket point relative to KSC pad
uniform float u_alt_m;       // vessel altitude above sea level (meters)

out vec3 v_world_pos;
out vec3 v_sphere_n;
out vec2 v_ksc_en;           // (East, North) meters from KSC launchpad
out float v_height_m;
out float v_radial_dist;
out float v_ring_t;
out float v_is_water;

// Fast lightweight 2D value noise for vertex terrain displacement (coherent with fragment shading)
float hash21(vec2 p) {
    p = fract(p * vec2(123.34, 456.21));
    p += dot(p, p + 45.32);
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

float fbm2(vec2 p) {
    float v = 0.0;
    float a = 0.5;
    mat2 rot = mat2(0.80, -0.60, 0.60, 0.80);
    for (int i = 0; i < 4; ++i) {
        v += a * vnoise2(p);
        p = rot * p * 2.04 + vec2(11.3, 5.7);
        a *= 0.5;
    }
    return v;
}

float ridge2(vec2 p) {
    float v = 0.0;
    float a = 0.55;
    mat2 rot = mat2(0.80, 0.60, -0.60, 0.80);
    for (int i = 0; i < 3; ++i) {
        float n = 1.0 - abs(vnoise2(p) * 2.0 - 1.0);
        v += n * n * a;
        p = rot * p * 2.12 + vec2(-7.4, 9.1);
        a *= 0.48;
    }
    return v;
}

// Evaluate Cape Canaveral / Kerbin coastal peninsula + barrier-island beach + rolling foothills + alpine mountain ridges.
// Returns (elevation_m, is_water, inland_m) where 0 m is sea level and KSC pad sits at ~7.2 m (flush under 10 m pad deck).
vec3 eval_terrain(vec2 en) {
    float e = en.x; // +East (ocean bay & barrier beach sit ~1.6..2.4 km east/southeast)
    float n = en.y; // +North
    float dist_ksc = length(en);

    // Dramatic coastal bay & barrier-island shoreline ~1.75..2.35 km east/southeast of the launchpad!
    // Curves gently closer to the southeast so liftoff immediately reveals turquoise surf & sandy beach.
    float se_curve = clamp(n * 0.18, -550.0, 700.0);
    float coast_x = 1920.0
                  + se_curve
                  + 380.0 * sin(n * 0.00042 + 0.4)
                  + 220.0 * cos(n * 0.00105 - 0.8)
                  + (fbm2(en * 0.00028) - 0.5) * 620.0;
    float inland = coast_x - e; // > 0 on land, < 0 in ocean

    // Smooth coastal rise from wet shoreline (0 m) over sandy beach berm to KSC coastal plain (~7.2 m)
    float plain_h = smoothstep(-90.0, 520.0, inland) * 7.2;

    // Gentle rolling coastal hills starting ~1.8 km inland from KSC
    float hills_env = smoothstep(1600.0, 6800.0, dist_ksc) * smoothstep(260.0, 2600.0, inland);
    float hills = (fbm2(en * 0.00028 + vec2(3.1, -1.7)) - 0.32) * 320.0 * hills_env;

    // Dramatic distant snow-capped mountain range 14..65 km west and north-west of KSC
    float west_dist = max(-e, 0.0);
    float mtn_west = smoothstep(12500.0, 26000.0, west_dist) * (1.0 - smoothstep(68000.0, 115000.0, west_dist));
    float mtn_nw   = smoothstep(14000.0, 28000.0, length(vec2(min(e + 6000.0, 0.0), max(n - 6000.0, 0.0))));
    float mtn_mask = clamp(max(mtn_west, mtn_nw * 0.85), 0.0, 1.0) * smoothstep(3200.0, 10500.0, inland);
    float mtn_ridge = ridge2(en * 0.000095 + vec2(1.4, 2.7));
    float mtn_detail = (fbm2(en * 0.00038 - vec2(4.2, 1.9)) - 0.4) * 380.0;
    float mountains = mtn_mask * (pow(max(mtn_ridge, 0.0), 1.35) * 3100.0 + max(mtn_detail, 0.0));

    // Secondary lower coastal ridges to the south-west
    float sw_mask = smoothstep(14000.0, 30000.0, max(-n, 0.0)) * smoothstep(1200.0, 8200.0, inland);
    float sw_hills = sw_mask * ridge2(en * 0.00012 + vec2(-2.3, 5.1)) * 920.0;

    float h = plain_h + max(hills, 0.0) + mountains + sw_hills;

    // Space Center Plateau (0..1200 m smoothly flattened to 7.2 m so launchpad concrete sits flush with zero clipping!)
    float ksc_flat = 1.0 - smoothstep(750.0, 1450.0, dist_ksc);
    h = mix(h, 7.2, ksc_flat * smoothstep(-40.0, 320.0, inland));

    // Clamp water cleanly at sea level 0.0 m
    float is_water = 1.0 - smoothstep(-35.0, 45.0, inland);
    if (is_water > 0.5) {
        h = 0.0;
    } else {
        h = max(h, 0.05);
    }

    return vec3(h, is_water, inland);
}

void main() {
    // Expand ring slightly with altitude so outer edge stays well past the local horizon
    float alt_scale = mix(1.0, 1.45, clamp(u_alt_m / 65000.0, 0.0, 1.0));
    vec2 en_rel = a_pos_en * alt_scale;
    vec2 ksc_en = u_ksc_offset + en_rel;

    vec3 terr = eval_terrain(ksc_en);
    float h_m = terr.x;

    // Taper outer rings gently downward onto the baked orbital Earth sphere to prevent seams & z-fighting
    float outer_taper = 1.0 - smoothstep(0.84, 1.0, a_ring_t);
    // Zero lift near pad (so concrete pad apron at 7.3..10 m never gets buried); lift strongly above 25 km
    // so the cross-fading clipmap stays cleanly above coarse Earth sphere chords without z-fighting.
    float pad_keep = smoothstep(800.0, 3500.0, length(ksc_en));
    float alt_lift = mix(0.0, 380.0, smoothstep(22000.0, 62000.0, u_alt_m));
    float chord_lift = max(alt_lift, pad_keep * 0.6) * outer_taper;
    float final_h = h_m * outer_taper + chord_lift;

    // Project onto the true curved planet sphere beneath the rocket!
    vec3 tangent_p = u_planet_center
                   + u_anchor_up * u_radius
                   + u_anchor_east * en_rel.x
                   + u_anchor_north * en_rel.y;
    vec3 sphere_n = normalize(tangent_p - u_planet_center);
    vec3 world_p = u_planet_center + sphere_n * (u_radius + final_h);

    v_world_pos = world_p;
    v_sphere_n = sphere_n;
    v_ksc_en = ksc_en;
    v_height_m = h_m;
    v_radial_dist = terr.z; // pass signed inland distance (m) for accurate coastal beach & bathymetry
    v_ring_t = a_ring_t;
    v_is_water = terr.y;

    gl_Position = u_view_proj * vec4(world_p, 1.0);
}
