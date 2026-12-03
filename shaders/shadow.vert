#version 450

layout(location = 0) in vec3 inPosition;
layout(push_constant) uniform ShadowTransform {
    mat4 lightViewProj;
    mat4 model;
} transform;

void main() {
    gl_Position = transform.lightViewProj * transform.model * vec4(inPosition, 1.0);
}
