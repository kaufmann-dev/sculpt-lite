struct View {
    view_projection: mat4x4<f32>,
    // The eye, or with w = 0 the direction toward the viewer when all rays are parallel.
    viewer: vec4<f32>,
    camera_right: vec4<f32>,
    camera_up: vec4<f32>,
    surface: vec4<f32>,
    mask: vec4<f32>,
    wire: vec4<f32>,
    // Direction (right, up, toward the viewer) and strength of the lights.
    key_light: vec4<f32>,
    fill_light: vec4<f32>,
    // Ambient light from below and above, and the wrap of the key and fill light.
    light: vec4<f32>,
    // Darkening of edges, highlight, rim, and whether to color by direction.
    finish: vec4<f32>,
};

@group(0) @binding(0)
var<uniform> view_state: View;

struct VertexInput {
    @location(0) position: vec3<f32>,
    @location(1) mask: f32,
    @location(2) normal: vec3<f32>,
    // 1 where the surrounding faces meet at sharp angles, 0 where they form a smooth surface.
    @location(3) sharpness: f32,
};

struct VertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) world_position: vec3<f32>,
    @location(1) world_normal: vec3<f32>,
    @location(2) mask: f32,
    @location(3) sharpness: f32,
};

struct WireVertexOutput {
    @builtin(position) clip_position: vec4<f32>,
};

fn safe_normalize(value: vec3<f32>, fallback: vec3<f32>) -> vec3<f32> {
    let squared_length = dot(value, value);
    // Comparisons against NaN are false, so this also rejects invalid STL
    // normals without allowing them to poison the fragment color.
    let valid = squared_length > 1.0e-12 && squared_length < 1.0e20;
    let safe_squared_length = select(1.0, squared_length, valid);
    let normalized = value * inverseSqrt(safe_squared_length);
    return select(fallback, normalized, valid);
}

fn vertex_common(input: VertexInput) -> VertexOutput {
    var output: VertexOutput;
    output.clip_position = view_state.view_projection * vec4<f32>(input.position, 1.0);
    output.world_position = input.position;
    // The averaged normal at a hard edge fits none of its faces, so it gets no weight between the
    // corners of a face. The fragment shader fills in the normal of the face instead.
    output.world_normal = input.normal * (1.0 - input.sharpness);
    output.mask = input.mask;
    output.sharpness = input.sharpness;
    return output;
}

@vertex
fn vs_mesh(input: VertexInput) -> VertexOutput {
    return vertex_common(input);
}

@vertex
fn vs_wire(input: VertexInput) -> WireVertexOutput {
    var output: WireVertexOutput;
    output.clip_position = view_state.view_projection * vec4<f32>(input.position, 1.0);
    return output;
}

@fragment
fn fs_solid(input: VertexOutput) -> @location(0) vec4<f32> {
    let view = safe_normalize(
        view_state.viewer.xyz - input.world_position * view_state.viewer.w,
        vec3<f32>(0.0, 0.0, 1.0),
    );

    // Derivatives provide a reliable fallback for meshes whose imported or
    // locally edited vertex normals are zero. Orient the geometric normal to
    // the camera, then align the smooth normal with it; this makes both sides
    // of open STL shells shade consistently without relying on winding.
    var geometric_normal = safe_normalize(
        cross(dpdx(input.world_position), dpdy(input.world_position)),
        view,
    );
    if (dot(geometric_normal, view) < 0.0) {
        geometric_normal = -geometric_normal;
    }
    var smooth_normal = input.world_normal;
    if (dot(smooth_normal, geometric_normal) < 0.0) {
        smooth_normal = -smooth_normal;
    }
    let normal = safe_normalize(
        smooth_normal + geometric_normal * input.sharpness,
        geometric_normal,
    );

    // The lights turn with the camera, which keeps the shape legible while it rotates.
    let camera_right = view_state.camera_right.xyz;
    let camera_up = view_state.camera_up.xyz;
    let key = view_state.key_light;
    let key_light = safe_normalize(camera_right * key.x + camera_up * key.y + view * key.z, view);
    let fill = view_state.fill_light;
    let fill_light = safe_normalize(
        camera_right * fill.x + camera_up * fill.y + view * fill.z,
        view,
    );
    let wrap = view_state.light.zw;
    let key_wrapped = clamp((dot(normal, key_light) + wrap.x) / (1.0 + wrap.x), 0.0, 1.0);
    let fill_wrapped = clamp((dot(normal, fill_light) + wrap.y) / (1.0 + wrap.y), 0.0, 1.0);
    let upper_hemisphere = clamp(dot(normal, camera_up) * 0.5 + 0.5, 0.0, 1.0);
    let ambient = mix(view_state.light.x, view_state.light.y, upper_hemisphere);
    let diffuse = ambient + key_wrapped * key.w + fill_wrapped * fill.w;

    let finish = view_state.finish;
    let surface = select(view_state.surface.rgb, normal * 0.5 + 0.5, finish.w > 0.5);
    let base = mix(surface, view_state.mask.rgb, clamp(input.mask, 0.0, 1.0) * 0.84);

    // Normal variation adds restrained local-form contrast. The rational
    // response remains bounded at dense silhouettes instead of creating an
    // outline or becoming resolution-dependent without limit.
    let normal_variation = length(dpdx(normal)) + length(dpdy(normal));
    let curvature = normal_variation / (normal_variation + 0.35);
    let form_contrast = 1.0 - curvature * finish.x;

    // Broad, low-energy highlights describe the clay surface. Keep the rim
    // base-tinted and weak so silhouettes never blow out to white.
    let half_vector = safe_normalize(key_light + view, normal);
    let specular = pow(clamp(dot(normal, half_vector), 0.0, 1.0), 20.0)
        * finish.y;
    let view_facing = clamp(dot(normal, view), 0.0, 1.0);
    let rim = pow(1.0 - view_facing, 2.5) * finish.z;
    let highlight_tint = vec3<f32>(0.72, 0.76, 0.82);
    let color = base * diffuse * form_contrast
        + highlight_tint * specular
        + base * rim;

    return vec4<f32>(clamp(color, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
}

@fragment
fn fs_wire() -> @location(0) vec4<f32> {
    return vec4<f32>(view_state.wire.rgb, 1.0);
}
