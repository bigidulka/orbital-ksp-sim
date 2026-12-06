#version 330 core
layout (location = 0) in vec3 a_unit_pos;

uniform mat4 u_view_proj;
uniform vec3 u_planet_center;
uniform float u_atmo_radius;

out vec3 v_world_pos;

void main() {
    vec3 world_p = u_planet_center + a_unit_pos * u_atmo_radius;
    v_world_pos = world_p;
    gl_Position = u_view_proj * vec4(world_p, 1.0);
}
