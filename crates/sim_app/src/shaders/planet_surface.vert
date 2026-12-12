#version 330 core
layout (location = 0) in vec3 a_pos;
layout (location = 1) in vec3 a_normal;
layout (location = 2) in vec4 a_color; // rgb = PQS biome albedo, a = signed water depth / 900 (negative = land)
layout (location = 3) in vec2 a_meta;  // x = geometric slope (0..1), y = polar ice mask (0..1)

uniform mat4 u_view_proj;
uniform mat4 u_light_vp;
uniform vec3 u_planet_center;
uniform mat3 u_body_basis;

out vec3 v_world_pos;
out vec3 v_world_normal;
out vec3 v_body_pos_m;
out vec3 v_up_dir;
out vec4 v_color;
out vec2 v_meta;
out vec4 v_light_space_pos;

void main() {
    v_world_pos = a_pos;
    v_world_normal = normalize(a_normal);
    vec3 rel_planet = a_pos - u_planet_center;
    v_up_dir = normalize(rel_planet);
    // Body-fixed 3D meters for zero-swimming triplanar procedural rock/regolith/dune detail
    v_body_pos_m = transpose(u_body_basis) * rel_planet;
    v_color = a_color;
    v_meta = a_meta;
    v_light_space_pos = u_light_vp * vec4(a_pos, 1.0);
    gl_Position = u_view_proj * vec4(a_pos, 1.0);
}
