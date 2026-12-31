use std::mem::size_of;
use std::ops::Range;
use std::sync::{Arc, RwLock};

use bytemuck::{Pod, Zeroable};
use eframe::egui::{Color32, PaintCallback, Pos2, Rect, Stroke, Ui};
use egui_wgpu::wgpu;
use egui_wgpu::wgpu::util::DeviceExt as _;
use glam::Vec3;
use thiserror::Error;

use crate::camera::CameraFrame;
use crate::mesh::{Mesh, TopologyChanges, soup_normals};

pub const REQUIRED_DEPTH_BITS: u8 = 32;
const DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;
const UPLOAD_GROWTH_DIVISOR: usize = 8;
const MIN_UPLOAD_GROWTH: usize = 64;

#[derive(Debug, Error)]
pub enum RendererError {
    #[error("the wgpu render state is unavailable; run eframe with Renderer::Wgpu")]
    WgpuUnavailable,
}

/// Egui-side brush cursor drawn over the custom 3D callback.
#[derive(Clone, Copy, Debug)]
pub struct BrushCursor {
    pub center: Pos2,
    pub radius_points: f32,
    pub color: Color32,
    pub active: bool,
}

impl BrushCursor {
    #[must_use]
    pub fn new(center: Pos2, radius_points: f32) -> Self {
        Self {
            center,
            radius_points,
            color: Color32::from_rgb(238, 245, 255),
            active: false,
        }
    }
}

/// Handle used by the app to update and paint a single native sculpt viewport.
///
/// GPU resources live in egui-wgpu's callback resource map. CPU updates are
/// revisioned, so invoking `paint` every frame only uploads data that changed.
pub struct ViewportRenderer {
    shared: Arc<RwLock<RenderInput>>,
    mesh_preparer: MeshGpuPreparer,
}

#[derive(Clone)]
pub(crate) struct MeshGpuPreparer {
    device: wgpu::Device,
}

impl ViewportRenderer {
    pub fn new(creation_context: &eframe::CreationContext<'_>) -> Result<Self, RendererError> {
        let render_state = creation_context
            .wgpu_render_state
            .as_ref()
            .ok_or(RendererError::WgpuUnavailable)?;

        let shared = Arc::new(RwLock::new(RenderInput::default()));
        let resources = ViewportGpu::new(&render_state.device, render_state.target_format);
        render_state
            .renderer
            .write()
            .callback_resources
            .insert(resources);

        Ok(Self {
            shared,
            mesh_preparer: MeshGpuPreparer {
                device: render_state.device.clone(),
            },
        })
    }

    /// Returns a cloneable device-backed preparer for the mesh worker.
    #[must_use]
    pub(crate) fn mesh_preparer(&self) -> MeshGpuPreparer {
        self.mesh_preparer.clone()
    }

    /// Installs CPU geometry and already populated GPU buffers without staging
    /// large transfers on the event thread.
    pub(crate) fn install_prepared_mesh(&self, upload: PreparedMeshUpload) {
        let mut input = self
            .shared
            .write()
            .unwrap_or_else(|error| error.into_inner());
        input.install_prepared_mesh(upload);
    }

    /// Refreshes only the vertices, faces, and edges changed since the last call. The CPU mirror is
    /// updated immediately; adjacent indices are coalesced into compact GPU
    /// writes when the viewport callback is prepared.
    pub fn update_partial(
        &self,
        mesh: &Mesh,
        changed_vertices: &[u32],
        topology: &TopologyChanges,
    ) {
        if changed_vertices.is_empty() && topology.is_empty() {
            return;
        }
        let mut input = self
            .shared
            .write()
            .unwrap_or_else(|error| error.into_inner());
        input.update_partial(mesh, changed_vertices, topology);
    }

    /// Updates view and lighting uniforms. Call after camera input and whenever
    /// the viewport aspect ratio changes.
    pub fn update_camera(&self, camera: CameraFrame) {
        let mut input = self
            .shared
            .write()
            .unwrap_or_else(|error| error.into_inner());
        let uniform = CameraUniform::from_camera(camera);
        if input.camera == uniform {
            return;
        }
        input.camera = uniform;
        input.camera_revision = input.camera_revision.wrapping_add(1);
    }

    /// Builds the backend-specific callback for callers that manage painter
    /// ordering themselves.
    #[must_use]
    pub fn paint_callback(&self, rect: Rect, wireframe: bool) -> PaintCallback {
        egui_wgpu::Callback::new_paint_callback(
            rect,
            ViewportPaintCallback {
                shared: Arc::clone(&self.shared),
                wireframe,
            },
        )
    }

    /// Paints a clipped studio viewport and an optional screen-space brush ring.
    pub fn paint(&self, ui: &Ui, rect: Rect, brush_cursor: Option<BrushCursor>, wireframe: bool) {
        let painter = ui.painter().with_clip_rect(rect.intersect(ui.clip_rect()));
        painter.rect_filled(rect, 0.0, crate::theme::WELL);
        painter.add(self.paint_callback(rect, wireframe));

        if let Some(cursor) = brush_cursor.filter(|cursor| {
            cursor.radius_points.is_finite()
                && cursor.radius_points > 0.0
                && rect.contains(cursor.center)
        }) {
            let color = if cursor.active {
                Color32::from_rgb(255, 176, 74)
            } else {
                cursor.color
            };
            painter.circle_stroke(cursor.center, cursor.radius_points, Stroke::new(1.5, color));
            painter.circle_filled(cursor.center, 1.75, color);
        }
    }
}

#[derive(Default)]
struct RenderInput {
    vertex_revision: u64,
    topology_revision: u64,
    camera_revision: u64,
    mesh: MeshUpload,
    prepared_gpu: Option<PendingPreparedGpuMesh>,
    camera: CameraUniform,
    dirty_vertices: Vec<u32>,
    dirty_faces: Vec<u32>,
    dirty_edges: Vec<u32>,
}

impl RenderInput {
    fn update_partial(
        &mut self,
        mesh: &Mesh,
        changed_vertices: &[u32],
        topology: &TopologyChanges,
    ) {
        let known_vertices = self.mesh.vertices.len();
        self.mesh
            .vertices
            .resize(mesh.positions.len(), GpuVertex::default());
        let added = known_vertices as u32..mesh.positions.len() as u32;
        for vertex in changed_vertices.iter().copied().chain(added) {
            let index = vertex as usize;
            if index < mesh.positions.len() {
                self.mesh.vertices[index] = MeshUpload::vertex(mesh, index);
                self.dirty_vertices.push(vertex);
            }
        }
        self.vertex_revision = self.vertex_revision.wrapping_add(1);

        if !topology.is_empty() {
            replace_changed(
                &mut self.mesh.triangles,
                &mesh.triangles,
                &topology.faces,
                &mut self.dirty_faces,
            );
            replace_changed(
                &mut self.mesh.edges,
                &mesh.topology.edges,
                &topology.edges,
                &mut self.dirty_edges,
            );
            self.topology_revision = self.topology_revision.wrapping_add(1);
        }
    }

    fn install_prepared_mesh(&mut self, upload: PreparedMeshUpload) {
        self.mesh = upload.mesh;
        self.dirty_vertices.clear();
        self.dirty_faces.clear();
        self.dirty_edges.clear();
        self.vertex_revision = self.vertex_revision.wrapping_add(1);
        self.topology_revision = self.topology_revision.wrapping_add(1);
        self.prepared_gpu = Some(PendingPreparedGpuMesh {
            gpu: upload.gpu,
            vertex_revision: self.vertex_revision,
            topology_revision: self.topology_revision,
        });
    }
}

/// Copies the changed items, which include every item added at the end.
fn replace_changed<S: Copy, T: From<S> + Zeroable>(
    mirror: &mut Vec<T>,
    source: &[S],
    changed: &[u32],
    dirty: &mut Vec<u32>,
) {
    mirror.resize_with(source.len(), T::zeroed);
    for &index in changed {
        if let Some(&item) = source.get(index as usize) {
            mirror[index as usize] = item.into();
            dirty.push(index);
        }
    }
}

#[derive(Default)]
pub(crate) struct MeshUpload {
    vertices: Vec<GpuVertex>,
    triangles: Vec<[u32; 3]>,
    edges: Vec<[u32; 2]>,
}

pub(crate) struct PreparedMeshUpload {
    mesh: MeshUpload,
    gpu: PreparedGpuMesh,
}

struct PreparedGpuMesh {
    vertices: BufferSlot,
    triangles: BufferSlot,
    edges: BufferSlot,
}

struct PendingPreparedGpuMesh {
    gpu: PreparedGpuMesh,
    vertex_revision: u64,
    topology_revision: u64,
}

impl MeshGpuPreparer {
    #[must_use]
    pub(crate) fn prepare_mesh(&self, mesh: &Mesh) -> PreparedMeshUpload {
        self.prepare(MeshUpload::from_mesh(mesh))
    }

    /// Prepares triangles that are not a mesh yet, without edges for the wireframe.
    #[must_use]
    pub(crate) fn prepare_preview(
        &self,
        positions: &[Vec3],
        triangles: &[[u32; 3]],
    ) -> PreparedMeshUpload {
        let normals = soup_normals(positions, triangles);
        self.prepare(MeshUpload {
            vertices: positions
                .iter()
                .zip(normals)
                .map(|(position, normal)| GpuVertex {
                    position: position.to_array(),
                    normal: normal.to_array(),
                    ..GpuVertex::default()
                })
                .collect(),
            triangles: triangles.to_vec(),
            edges: Vec::new(),
        })
    }

    fn prepare(&self, mesh: MeshUpload) -> PreparedMeshUpload {
        let gpu = PreparedGpuMesh {
            vertices: BufferSlot::prepared(&self.device, BufferKind::Vertices, &mesh.vertices),
            triangles: BufferSlot::prepared(&self.device, BufferKind::Triangles, &mesh.triangles),
            edges: BufferSlot::prepared(&self.device, BufferKind::Edges, &mesh.edges),
        };
        PreparedMeshUpload { mesh, gpu }
    }
}

impl MeshUpload {
    fn from_mesh(mesh: &Mesh) -> Self {
        let mut vertices = Vec::with_capacity(upload_capacity(mesh.positions.len()));
        vertices.extend((0..mesh.positions.len()).map(|index| Self::vertex(mesh, index)));
        let mut triangles = Vec::with_capacity(upload_capacity(mesh.triangles.len()));
        triangles.extend_from_slice(&mesh.triangles);
        let mut edges = Vec::with_capacity(upload_capacity(mesh.topology.edges.len()));
        edges.extend(mesh.topology.edges.iter().map(|&(a, b)| [a, b]));
        Self {
            vertices,
            triangles,
            edges,
        }
    }

    fn vertex(mesh: &Mesh, index: usize) -> GpuVertex {
        GpuVertex {
            position: mesh.positions[index].to_array(),
            mask: mesh.mask[index],
            normal: mesh.normals[index].to_array(),
            _padding: 0.0,
        }
    }
}

fn upload_capacity(len: usize) -> usize {
    if len == 0 {
        return 0;
    }
    len.saturating_add((len / UPLOAD_GROWTH_DIVISOR).max(MIN_UPLOAD_GROWTH))
}

fn coalesced_ranges(dirty: &mut Vec<u32>, count: usize) -> Vec<Range<usize>> {
    const MAX_UNCHANGED_GAP: u32 = 16;

    dirty.retain(|&item| (item as usize) < count);
    dirty.sort_unstable();
    dirty.dedup();
    let mut ranges = Vec::<Range<usize>>::new();
    for &item in dirty.iter() {
        let index = item as usize;
        if let Some(last) = ranges.last_mut()
            && item <= (last.end as u32).saturating_add(MAX_UNCHANGED_GAP)
        {
            last.end = index + 1;
        } else {
            ranges.push(index..index + 1);
        }
    }
    ranges
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
struct GpuVertex {
    position: [f32; 3],
    mask: f32,
    normal: [f32; 3],
    _padding: f32,
}

impl GpuVertex {
    const ATTRIBUTES: [wgpu::VertexAttribute; 3] =
        wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32, 2 => Float32x3];

    fn layout() -> wgpu::VertexBufferLayout<'static> {
        wgpu::VertexBufferLayout {
            array_stride: size_of::<Self>() as wgpu::BufferAddress,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &Self::ATTRIBUTES,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
struct CameraUniform {
    view_projection: [[f32; 4]; 4],
    eye: [f32; 4],
    camera_right: [f32; 4],
    camera_up: [f32; 4],
    material: [f32; 4],
}

impl Default for CameraUniform {
    fn default() -> Self {
        Self {
            view_projection: glam::Mat4::IDENTITY.to_cols_array_2d(),
            eye: [0.0, 0.0, 3.0, 1.0],
            camera_right: [1.0, 0.0, 0.0, 0.0],
            camera_up: [0.0, 1.0, 0.0, 0.0],
            // Curvature contrast, broad specular strength, and rim strength.
            material: [0.10, 0.055, 0.025, 0.0],
        }
    }
}

impl CameraUniform {
    fn from_camera(camera: CameraFrame) -> Self {
        Self {
            view_projection: camera.view_projection().to_cols_array_2d(),
            eye: camera.eye().extend(1.0).to_array(),
            camera_right: camera.right().extend(0.0).to_array(),
            camera_up: camera.up().extend(0.0).to_array(),
            ..Self::default()
        }
    }
}

struct ViewportGpu {
    solid_pipeline: wgpu::RenderPipeline,
    wire_pipeline: wgpu::RenderPipeline,
    uniform_buffer: wgpu::Buffer,
    uniform_bind_group: wgpu::BindGroup,
    vertices: BufferSlot,
    triangles: BufferSlot,
    edges: BufferSlot,
    vertex_revision: u64,
    topology_revision: u64,
    camera_revision: u64,
}

impl ViewportGpu {
    fn new(device: &wgpu::Device, target_format: wgpu::TextureFormat) -> Self {
        let shader = device.create_shader_module(wgpu::include_wgsl!("shader.wgsl"));
        let uniform_bind_group_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("sculpt viewport uniform layout"),
                entries: &[wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: wgpu::BufferSize::new(size_of::<CameraUniform>() as u64),
                    },
                    count: None,
                }],
            });
        let uniform_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("sculpt viewport camera uniform"),
            contents: bytemuck::bytes_of(&CameraUniform::default()),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let uniform_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("sculpt viewport uniform bind group"),
            layout: &uniform_bind_group_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform_buffer.as_entire_binding(),
            }],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("sculpt viewport pipeline layout"),
            bind_group_layouts: &[Some(&uniform_bind_group_layout)],
            immediate_size: 0,
        });

        let solid_pipeline = create_pipeline(
            device,
            &shader,
            &pipeline_layout,
            target_format,
            PipelineSpec {
                label: "sculpt viewport solid pipeline",
                topology: wgpu::PrimitiveTopology::TriangleList,
                vertex_entry: "vs_mesh",
                fragment_entry: "fs_solid",
                depth_write_enabled: true,
            },
        );
        let wire_pipeline = create_pipeline(
            device,
            &shader,
            &pipeline_layout,
            target_format,
            PipelineSpec {
                label: "sculpt viewport wire pipeline",
                topology: wgpu::PrimitiveTopology::LineList,
                vertex_entry: "vs_wire",
                fragment_entry: "fs_wire",
                depth_write_enabled: false,
            },
        );

        Self {
            solid_pipeline,
            wire_pipeline,
            uniform_buffer,
            uniform_bind_group,
            vertices: BufferSlot::new(BufferKind::Vertices),
            triangles: BufferSlot::new(BufferKind::Triangles),
            edges: BufferSlot::new(BufferKind::Edges),
            vertex_revision: u64::MAX,
            topology_revision: u64::MAX,
            camera_revision: u64::MAX,
        }
    }

    fn install_prepared_mesh(&mut self, prepared: PreparedGpuMesh) {
        self.vertices = prepared.vertices;
        self.triangles = prepared.triangles;
        self.edges = prepared.edges;
    }
}

fn partial_ranges_are_expensive(ranges: &[Range<usize>], element_count: usize) -> bool {
    const CHEAP_PARTIAL_WRITES: usize = 8;
    const MAX_PARTIAL_WRITES: usize = 256;

    if ranges.len() <= CHEAP_PARTIAL_WRITES {
        return false;
    }
    if ranges.len() > MAX_PARTIAL_WRITES {
        return true;
    }
    let changed = ranges
        .iter()
        .map(|range| range.end - range.start)
        .sum::<usize>();
    changed.saturating_mul(4) > element_count.saturating_mul(3)
}

fn buffer_capacity_fits<T>(element_count: usize, capacity: u64) -> bool {
    u64::try_from(element_count)
        .ok()
        .and_then(|count| count.checked_mul(size_of::<T>() as u64))
        .is_some_and(|required| required <= capacity)
}

fn full_upload_required<T>(
    buffer_available: bool,
    count: usize,
    capacity: u64,
    ranges: &[Range<usize>],
) -> bool {
    !buffer_available
        || !buffer_capacity_fits::<T>(count, capacity)
        || partial_ranges_are_expensive(ranges, count)
}

struct PipelineSpec {
    label: &'static str,
    topology: wgpu::PrimitiveTopology,
    vertex_entry: &'static str,
    fragment_entry: &'static str,
    depth_write_enabled: bool,
}

fn create_pipeline(
    device: &wgpu::Device,
    shader: &wgpu::ShaderModule,
    layout: &wgpu::PipelineLayout,
    target_format: wgpu::TextureFormat,
    spec: PipelineSpec,
) -> wgpu::RenderPipeline {
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(spec.label),
        layout: Some(layout),
        vertex: wgpu::VertexState {
            module: shader,
            entry_point: Some(spec.vertex_entry),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            buffers: &[Some(GpuVertex::layout())],
        },
        primitive: wgpu::PrimitiveState {
            topology: spec.topology,
            cull_mode: None,
            front_face: wgpu::FrontFace::Ccw,
            ..Default::default()
        },
        depth_stencil: Some(wgpu::DepthStencilState {
            format: DEPTH_FORMAT,
            depth_write_enabled: Some(spec.depth_write_enabled),
            depth_compare: Some(wgpu::CompareFunction::LessEqual),
            stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState::default(),
        }),
        multisample: wgpu::MultisampleState::default(),
        fragment: Some(wgpu::FragmentState {
            module: shader,
            entry_point: Some(spec.fragment_entry),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            targets: &[Some(wgpu::ColorTargetState {
                format: target_format,
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            })],
        }),
        multiview_mask: None,
        cache: None,
    })
}

#[derive(Clone, Copy)]
enum BufferKind {
    Vertices,
    Triangles,
    Edges,
}

impl BufferKind {
    fn label(self) -> &'static str {
        match self {
            Self::Vertices => "sculpt viewport vertices",
            Self::Triangles => "sculpt viewport triangle indices",
            Self::Edges => "sculpt viewport edge indices",
        }
    }

    fn usage(self) -> wgpu::BufferUsages {
        let usage = match self {
            Self::Vertices => wgpu::BufferUsages::VERTEX,
            Self::Triangles | Self::Edges => wgpu::BufferUsages::INDEX,
        };
        usage | wgpu::BufferUsages::COPY_DST
    }
}

struct BufferSlot {
    kind: BufferKind,
    buffer: Option<wgpu::Buffer>,
    capacity: u64,
    /// How many of the items in the buffer belong to the mesh.
    len: usize,
}

impl BufferSlot {
    fn new(kind: BufferKind) -> Self {
        Self {
            kind,
            buffer: None,
            capacity: 0,
            len: 0,
        }
    }

    fn prepared<T: Pod>(device: &wgpu::Device, kind: BufferKind, items: &[T]) -> Self {
        let bytes = bytemuck::cast_slice(items);
        if bytes.is_empty() {
            return Self::new(kind);
        }
        let required = bytes.len() as u64;
        let capacity = gpu_buffer_capacity(required, 0, device.limits().max_buffer_size);
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(kind.label()),
            size: capacity,
            usage: kind.usage(),
            mapped_at_creation: true,
        });
        {
            let mut mapped = buffer
                .slice(..required)
                .get_mapped_range_mut()
                .expect("a buffer created mapped can be written");
            mapped.copy_from_slice(bytes);
        }
        buffer.unmap();
        Self {
            kind,
            capacity,
            buffer: Some(buffer),
            len: items.len(),
        }
    }

    /// Brings the buffer up to date after the `dirty` items changed. A buffer that the items have
    /// outgrown is replaced and written completely.
    fn write_changed<T: Pod>(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        items: &[T],
        mut dirty: Vec<u32>,
    ) {
        self.len = items.len();
        let ranges = coalesced_ranges(&mut dirty, items.len());
        if full_upload_required::<T>(self.buffer.is_some(), items.len(), self.capacity, &ranges) {
            self.write(device, queue, bytemuck::cast_slice(items));
            return;
        }
        let Some(buffer) = &self.buffer else {
            return;
        };
        for range in ranges {
            queue.write_buffer(
                buffer,
                (range.start * size_of::<T>()) as u64,
                bytemuck::cast_slice(&items[range]),
            );
        }
    }

    fn write(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, bytes: &[u8]) {
        if bytes.is_empty() {
            return;
        }
        let required = bytes.len() as u64;
        if self.buffer.is_none() || required > self.capacity {
            self.capacity =
                gpu_buffer_capacity(required, self.capacity, device.limits().max_buffer_size);
            self.buffer = Some(device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(self.kind.label()),
                size: self.capacity,
                usage: self.kind.usage(),
                mapped_at_creation: false,
            }));
        }
        if let Some(buffer) = &self.buffer {
            queue.write_buffer(buffer, 0, bytes);
        }
    }

    fn index_count(&self, indices_per_item: usize) -> u32 {
        u32::try_from(self.len * indices_per_item).unwrap_or(u32::MAX)
    }
}

fn gpu_buffer_capacity(required: u64, current: u64, limit: u64) -> u64 {
    if required >= limit {
        return required;
    }
    let required_growth = (required / UPLOAD_GROWTH_DIVISOR as u64).max(4_096);
    let current_growth = current / 2;
    let desired = required
        .saturating_add(required_growth)
        .max(current.saturating_add(current_growth))
        .max(4);
    if desired >= limit {
        return limit;
    }
    let remainder = desired % 256;
    if remainder == 0 {
        desired
    } else {
        desired
            .checked_add(256 - remainder)
            .filter(|&aligned| aligned <= limit)
            .unwrap_or(desired)
    }
}

struct ViewportPaintCallback {
    shared: Arc<RwLock<RenderInput>>,
    wireframe: bool,
}

impl egui_wgpu::CallbackTrait for ViewportPaintCallback {
    fn prepare(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        _screen_descriptor: &egui_wgpu::ScreenDescriptor,
        _egui_encoder: &mut wgpu::CommandEncoder,
        callback_resources: &mut egui_wgpu::CallbackResources,
    ) -> Vec<wgpu::CommandBuffer> {
        let Some(gpu) = callback_resources.get_mut::<ViewportGpu>() else {
            return Vec::new();
        };
        let mut input = self
            .shared
            .write()
            .unwrap_or_else(|error| error.into_inner());

        if let Some(prepared) = input.prepared_gpu.take() {
            gpu.install_prepared_mesh(prepared.gpu);
            gpu.vertex_revision = prepared.vertex_revision;
            gpu.topology_revision = prepared.topology_revision;
        }
        let input = &mut *input;
        if input.vertex_revision != gpu.vertex_revision {
            let dirty = std::mem::take(&mut input.dirty_vertices);
            gpu.vertices
                .write_changed(device, queue, &input.mesh.vertices, dirty);
            gpu.vertex_revision = input.vertex_revision;
        }
        if input.topology_revision != gpu.topology_revision {
            let dirty = std::mem::take(&mut input.dirty_faces);
            gpu.triangles
                .write_changed(device, queue, &input.mesh.triangles, dirty);
            let dirty = std::mem::take(&mut input.dirty_edges);
            gpu.edges
                .write_changed(device, queue, &input.mesh.edges, dirty);
            gpu.topology_revision = input.topology_revision;
        }
        if input.camera_revision != gpu.camera_revision {
            queue.write_buffer(&gpu.uniform_buffer, 0, bytemuck::bytes_of(&input.camera));
            gpu.camera_revision = input.camera_revision;
        }

        Vec::new()
    }

    fn paint(
        &self,
        _info: eframe::egui::PaintCallbackInfo,
        render_pass: &mut wgpu::RenderPass<'static>,
        callback_resources: &egui_wgpu::CallbackResources,
    ) {
        let Some(gpu) = callback_resources.get::<ViewportGpu>() else {
            return;
        };
        let (Some(vertex_buffer), Some(index_buffer)) =
            (&gpu.vertices.buffer, &gpu.triangles.buffer)
        else {
            return;
        };

        render_pass.set_pipeline(&gpu.solid_pipeline);
        render_pass.set_bind_group(0, &gpu.uniform_bind_group, &[]);
        render_pass.set_vertex_buffer(0, vertex_buffer.slice(..));
        render_pass.set_index_buffer(index_buffer.slice(..), wgpu::IndexFormat::Uint32);
        render_pass.draw_indexed(0..gpu.triangles.index_count(3), 0, 0..1);

        if self.wireframe
            && gpu.edges.len > 0
            && let Some(edge_buffer) = &gpu.edges.buffer
        {
            render_pass.set_pipeline(&gpu.wire_pipeline);
            render_pass.set_bind_group(0, &gpu.uniform_bind_group, &[]);
            render_pass.set_vertex_buffer(0, vertex_buffer.slice(..));
            render_pass.set_index_buffer(edge_buffer.slice(..), wgpu::IndexFormat::Uint32);
            render_pass.draw_indexed(0..gpu.edges.index_count(2), 0, 0..1);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::camera::Camera;
    use hashbrown::HashSet;
    use std::time::Instant;

    #[test]
    fn mesh_upload_emits_each_wire_edge_once() {
        let mesh = Mesh::new(
            vec![Vec3::ZERO, Vec3::X, Vec3::Y, Vec3::ONE],
            vec![[0, 1, 2], [2, 1, 3]],
        )
        .unwrap();
        let upload = MeshUpload::from_mesh(&mesh);
        assert_eq!(upload.edges.len(), 5);
        let edges = upload
            .edges
            .iter()
            .map(|&[a, b]| (a, b))
            .collect::<HashSet<_>>();

        assert_eq!(
            edges,
            HashSet::from([(0, 1), (0, 2), (1, 2), (1, 3), (2, 3)])
        );
    }

    #[test]
    fn splits_and_their_undo_reach_the_renderer_copy() {
        let mut mesh = Mesh::new(
            vec![Vec3::ZERO, Vec3::X, Vec3::Y, Vec3::ONE],
            vec![[0, 1, 2], [2, 1, 3]],
        )
        .unwrap();
        let mut input = RenderInput {
            mesh: MeshUpload::from_mesh(&mesh),
            ..RenderInput::default()
        };
        let matches = |input: &RenderInput, mesh: &Mesh| {
            let fresh = MeshUpload::from_mesh(mesh);
            assert_eq!(input.mesh.vertices, fresh.vertices);
            assert_eq!(input.mesh.triangles, fresh.triangles);
            assert_eq!(input.mesh.edges, fresh.edges);
        };
        let split = mesh.split_edge(1, 2).unwrap();
        let changes = std::mem::take(&mut mesh.topology.changes);
        input.update_partial(&mesh, &[], &changes);
        matches(&input, &mesh);
        assert_eq!(input.dirty_vertices, [4]);

        mesh.revert_split(&split);
        let changed = mesh.update_deformed_vertices(&[1, 2]);
        let changes = std::mem::take(&mut mesh.topology.changes);
        input.update_partial(&mesh, &changed, &changes);
        matches(&input, &mesh);
    }

    #[test]
    fn partial_vertex_ranges_deduplicate_clip_and_coalesce_nearby_writes() {
        let mut dirty = vec![99, 20, 2, 2, 18, 0];
        let ranges = coalesced_ranges(&mut dirty, 32);

        assert_eq!(dirty, [0, 2, 18, 20]);
        assert_eq!(ranges.len(), 1);
        assert_eq!(ranges[0], 0..21);

        let mut separated = vec![1, 25];
        assert_eq!(coalesced_ranges(&mut separated, 32), [1..2, 25..26]);
    }

    #[test]
    fn partial_upload_cost_keeps_few_ranges_partial() {
        let contiguous = 0..900;
        assert!(!partial_ranges_are_expensive(
            std::slice::from_ref(&contiguous),
            1_000,
        ));
        assert!(!partial_ranges_are_expensive(
            &[0..100, 120..220, 240..340, 360..460],
            500,
        ));

        let many_small_ranges = (0..257)
            .map(|index| index * 2..index * 2 + 1)
            .collect::<Vec<_>>();
        assert!(partial_ranges_are_expensive(&many_small_ranges, 1_000));

        let dense_fragmented_ranges = (0..9)
            .map(|index| index * 110..index * 110 + 90)
            .collect::<Vec<_>>();
        assert!(partial_ranges_are_expensive(
            &dense_fragmented_ranges,
            1_000,
        ));
    }

    #[test]
    fn prepared_buffer_capacity_keeps_growth_headroom() {
        let required = 12 * 1024 * 1024;
        let limit = 256 * 1024 * 1024;
        let capacity = gpu_buffer_capacity(required, 0, limit);

        assert!(capacity >= required + required / UPLOAD_GROWTH_DIVISOR as u64);
        assert_eq!(capacity % 256, 0);
        let grown = gpu_buffer_capacity(required + 1, capacity, limit);
        assert!(grown >= capacity + capacity / 2);
        assert_eq!(grown % 256, 0);
    }

    #[test]
    fn buffer_headroom_never_rejects_a_required_size_that_fits_the_device() {
        let limit = 256 * 1024 * 1024;
        for required in [limit - 4_096, limit - 1, limit] {
            let capacity = gpu_buffer_capacity(required, 0, limit);
            assert!(capacity >= required);
            assert!(capacity <= limit);
        }
    }

    #[test]
    fn pending_prepared_mesh_keeps_the_revisions_it_was_built_for() {
        let mut input = RenderInput {
            vertex_revision: 7,
            topology_revision: 11,
            ..RenderInput::default()
        };
        input.install_prepared_mesh(PreparedMeshUpload {
            mesh: MeshUpload::default(),
            gpu: PreparedGpuMesh {
                vertices: BufferSlot::new(BufferKind::Vertices),
                triangles: BufferSlot::new(BufferKind::Triangles),
                edges: BufferSlot::new(BufferKind::Edges),
            },
        });
        let prepared = input.prepared_gpu.as_ref().unwrap();
        assert_eq!(prepared.vertex_revision, 8);
        assert_eq!(prepared.topology_revision, 12);

        input.vertex_revision = input.vertex_revision.wrapping_add(1);
        input.dirty_vertices.push(0);

        let prepared = input.prepared_gpu.as_ref().unwrap();
        assert_eq!(prepared.vertex_revision, 8);
        assert_ne!(prepared.vertex_revision, input.vertex_revision);
        assert_eq!(input.dirty_vertices, [0]);
    }

    #[test]
    fn camera_uniform_keeps_studio_lights_in_camera_space() {
        let camera = Camera::default();
        let viewport = Rect::from_min_size(Pos2::ZERO, eframe::egui::vec2(1600.0, 900.0));
        let frame = camera.frame(viewport).unwrap();
        let uniform = CameraUniform::from_camera(frame);
        let right = Vec3::from_array(uniform.camera_right[..3].try_into().unwrap());
        let up = Vec3::from_array(uniform.camera_up[..3].try_into().unwrap());

        assert!(right.abs_diff_eq(frame.right(), 1.0e-6));
        assert!(up.abs_diff_eq(frame.up(), 1.0e-6));
        assert!(right.dot(up).abs() < 1.0e-6);
        assert_eq!(uniform.camera_right[3], 0.0);
        assert_eq!(uniform.camera_up[3], 0.0);
    }

    #[test]
    fn camera_uniform_layout_matches_wgsl_uniform_alignment() {
        assert_eq!(size_of::<CameraUniform>(), 128);
    }

    #[test]
    #[ignore = "release-mode performance envelope"]
    fn half_million_vertex_deformation_pack() {
        let mesh = Mesh {
            positions: vec![Vec3::ZERO; 500_000],
            normals: vec![Vec3::Z; 500_000],
            mask: vec![0.0; 500_000],
            ..Mesh::default()
        };
        let started = Instant::now();
        let upload = MeshUpload::from_mesh(&mesh);
        let elapsed = started.elapsed();
        assert_eq!(upload.vertices.len(), mesh.positions.len());
        eprintln!("half-million vertex GPU pack: {elapsed:?}");
    }
}
