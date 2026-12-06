#version 330 core
out vec2 v_ndc;

void main() {
    vec2 verts[3] = vec2[3](
        vec2(-1.0, -1.0),
        vec2( 3.0, -1.0),
        vec2(-1.0,  3.0)
    );
    v_ndc = verts[gl_VertexID];
    // Draw at the far clip plane (z = 1.0) so hardware Hi-Z / Early-Z with GL_LEQUAL
    // culls sky pixels behind opaque planet, terrain, and spacecraft geometry.
    gl_Position = vec4(v_ndc, 1.0, 1.0);
}
