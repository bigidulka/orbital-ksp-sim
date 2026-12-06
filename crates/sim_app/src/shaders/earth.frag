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
