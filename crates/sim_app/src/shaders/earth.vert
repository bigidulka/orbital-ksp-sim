#version 330 core
layout (location = 0) in vec3 a_unit_pos;

uniform mat4 u_view_proj;
uniform vec3 u_planet_center;
uniform float u_radius;
uniform mat3 u_body_basis;

out vec3 v_local_dir;
out vec3 v_world_normal;
out vec3 v_world_pos;

void main() {
    vec3 world_n = normalize(u_body_basis * a_unit_pos);
    vec3 world_p = u_planet_center + world_n * u_radius;

    v_local_dir = a_unit_pos;
    v_world_normal = world_n;
    v_world_pos = world_p;
    gl_Position = u_view_proj * vec4(world_p, 1.0);
}
