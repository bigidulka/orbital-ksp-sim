#version 330 core
layout (location = 0) in vec3 a_dir;
layout (location = 1) in vec4 a_color_mag;
layout (location = 2) in float a_phase;

uniform mat4 u_view_proj;
uniform float u_time_s;
uniform float u_star_vis;
uniform float u_twinkle_amt;

out vec3 v_color;
out float v_brightness;

void main() {
    vec4 clip = u_view_proj * vec4(a_dir, 0.0);
    if (clip.w <= 0.0001 || u_star_vis <= 0.002) {
        gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
        gl_PointSize = 0.0;
        v_color = vec3(0.0);
        v_brightness = 0.0;
        return;
    }

    gl_Position = vec4(clip.x, clip.y, 0.0, clip.w);

    float mag = a_color_mag.a;
    float twinkle = 1.0 - u_twinkle_amt * 0.24 * (0.5 + 0.5 * sin(u_time_s * (3.0 + round(a_phase * 450.0) * 0.01) + a_phase * 27.0));
    gl_PointSize = clamp(1.15 + mag * 2.85, 1.1, 4.4);
    v_color = a_color_mag.rgb;
    v_brightness = (0.28 + 1.05 * mag * mag) * twinkle * u_star_vis;
}
