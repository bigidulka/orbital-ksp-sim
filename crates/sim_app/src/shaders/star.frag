#version 330 core
in vec3 v_color;
in float v_brightness;

out vec4 frag_color;

void main() {
    vec2 uv = gl_PointCoord * 2.0 - 1.0;
    float r2 = dot(uv, uv);
    if (r2 > 1.0) discard;

    // Soft Airy-disc core + subtle diffraction spike on brightest stars
    float core = exp(-r2 * 5.2);
    float cross_spike = exp(-abs(uv.x) * 8.5) * exp(-abs(uv.y) * 2.4)
                      + exp(-abs(uv.y) * 8.5) * exp(-abs(uv.x) * 2.4);
    float spike_w = smoothstep(0.85, 1.4, v_brightness) * 0.28;
    float intensity = (core + cross_spike * spike_w) * v_brightness;

    frag_color = vec4(v_color * intensity, clamp(intensity, 0.0, 1.0));
}
