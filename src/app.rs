use std::{
    ops::{Index, IndexMut},
    panic::{AssertUnwindSafe, catch_unwind},
    path::PathBuf,
    sync::{
        Arc,
        mpsc::{self, Receiver, Sender, TryRecvError},
    },
    thread,
    time::{Duration, Instant},
};

use eframe::egui::{
    self, Align, Align2, Color32, Key, KeyboardShortcut, Layout, Modifiers, PointerButton, Pos2,
    Rect, RichText, Sense, TextureHandle, Vec2,
};
use glam::Vec3;

use crate::{
    camera::{Camera, CameraFrame, CameraMode, FlyMovement, FlyMovementMode, RotationMode},
    history::{
        History, HistoryAction, HistoryDirection, HistoryEntry, LocalEdit, MaskChange,
        MeshSnapshot, PendingMeshReplacement,
    },
    look::Look,
    mesh::{CleanupReport, Mesh, RayHit},
    renderer::{BrushCursor, MeshGpuPreparer, PreparedMeshUpload, ViewportRenderer},
    sculpt::{
        Accumulation, BrushSample, BrushSettings, DAB_SPACING, DabKind, SculptEngine, SculptTool,
        SymmetryAxis,
    },
    stl::{load_stl, save_stl_atomic},
    stroke::{MAX_DABS_PER_FRAME, StrokeSampler},
    theme,
    ui::{self, Button, Icon, Kind},
    voxel_remesh::{
        DEFAULT_REMESH_RESOLUTION, MAX_REMESH_RESOLUTION, MIN_REMESH_RESOLUTION,
        VoxelRemeshSettings, source_eligibility, voxel_remesh,
    },
};

#[derive(Clone, Copy)]
struct PointerDab {
    position: Pos2,
    pressure: f32,
    modifiers: Modifiers,
    hit: Option<RayHit>,
    kind: DabKind,
    /// Distance from the previous dab as a fraction of the radius.
    spacing: f32,
}

#[derive(Clone, Copy, Debug)]
struct GrabTransform {
    right: Vec3,
    up: Vec3,
    units_per_point: f32,
}

impl GrabTransform {
    fn world_delta(self, delta: Vec2) -> Vec3 {
        self.right * delta.x * self.units_per_point - self.up * delta.y * self.units_per_point
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct SculptInput {
    camera: CameraFrame,
    tool: SculptTool,
    radius_points: f32,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum StrokeMethod {
    Spaced,
    Airbrush,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct StrokeBehavior {
    method: StrokeMethod,
    accumulation: Accumulation,
}

impl StrokeBehavior {
    const CAPPED: Self = Self {
        method: StrokeMethod::Spaced,
        accumulation: Accumulation::Capped,
    };
    const ACCUMULATE: Self = Self {
        method: StrokeMethod::Spaced,
        accumulation: Accumulation::Accumulate,
    };
    const AIRBRUSH: Self = Self {
        method: StrokeMethod::Airbrush,
        accumulation: Accumulation::Accumulate,
    };

    const fn label(self) -> &'static str {
        match self {
            Self::CAPPED => "Capped",
            Self::ACCUMULATE => "Accumulate",
            Self::AIRBRUSH => "Airbrush",
            _ => unreachable!(),
        }
    }

    const fn description(self) -> &'static str {
        match self {
            Self::CAPPED => {
                "Limit each vertex to the strongest influence reached during one held stroke."
            }
            Self::ACCUMULATE => "Build up the effect with every distance-spaced dab while moving.",
            Self::AIRBRUSH => {
                "Build up while moving and emit timed dabs while the pointer is held still."
            }
            _ => unreachable!(),
        }
    }

    /// The behaviors that make sense for a tool.
    fn choices(tool: SculptTool) -> &'static [Self] {
        const ALL: &[StrokeBehavior] = &[
            StrokeBehavior::CAPPED,
            StrokeBehavior::ACCUMULATE,
            StrokeBehavior::AIRBRUSH,
        ];
        if tool.can_cap() { ALL } else { &ALL[1..] }
    }

    fn next(self, tool: SculptTool) -> Self {
        let choices = Self::choices(tool);
        let current = choices.iter().position(|&choice| choice == self);
        choices[current.map_or(0, |index| (index + 1) % choices.len())]
    }

    const fn default_for(tool: SculptTool) -> Self {
        if tool.can_cap() && !matches!(tool, SculptTool::Clay) {
            Self::CAPPED
        } else {
            Self::ACCUMULATE
        }
    }
}

/// The brush settings that every tool has for itself.
#[derive(Clone, Copy, Debug, PartialEq)]
struct ToolSettings {
    strength: f32,
    hardness: f32,
    behavior: StrokeBehavior,
}

#[derive(Clone, Debug)]
struct AllToolSettings([ToolSettings; SculptTool::ALL.len()]);

impl Default for AllToolSettings {
    fn default() -> Self {
        let mut settings = SculptTool::ALL.map(|tool| {
            let settings = ToolSettings {
                strength: tool.default_strength(),
                hardness: tool.default_hardness(),
                behavior: StrokeBehavior::default_for(tool),
            };
            (tool as usize, settings)
        });
        settings.sort_unstable_by_key(|&(index, _)| index);
        Self(settings.map(|(_, settings)| settings))
    }
}

impl Index<SculptTool> for AllToolSettings {
    type Output = ToolSettings;

    fn index(&self, tool: SculptTool) -> &ToolSettings {
        &self.0[tool as usize]
    }
}

impl IndexMut<SculptTool> for AllToolSettings {
    fn index_mut(&mut self, tool: SculptTool) -> &mut ToolSettings {
        &mut self.0[tool as usize]
    }
}

#[derive(Debug, Default)]
struct FrameRenderBatch {
    vertices: Vec<u32>,
    changed: bool,
}

impl FrameRenderBatch {
    fn clear(&mut self) {
        self.vertices.clear();
        self.changed = false;
    }

    fn queue(&mut self, updated_vertices: Vec<u32>) {
        self.changed = true;
        self.vertices.extend(updated_vertices);
    }
}

const INITIAL_BRUSH_RADIUS_POINTS: f32 = 55.0;
const MIN_BRUSH_RADIUS_POINTS: f32 = 4.0;
const MAX_BRUSH_RADIUS_POINTS: f32 = 300.0;
const DEFAULT_AIRBRUSH_DABS_PER_SECOND: f32 = 10.0;
const MIN_AIRBRUSH_DABS_PER_SECOND: f32 = 2.0;
const MAX_AIRBRUSH_DABS_PER_SECOND: f32 = 30.0;
/// How much further apart dabs may get when they take longer than a frame.
const MAX_DAB_SPREAD: f32 = 2.5;
const MOUSE_PRESSURE: f32 = 1.0;
const SCULPT_FRAME_BUDGET: Duration = Duration::from_millis(8);
const BRUSH_VALUE_STEP: f32 = 0.05;
const WHEEL_POINTS_PER_LINE: f32 = 40.0;
const MAX_FLY_WHEEL_POINTS: f32 = 240.0;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum ShortcutDirection {
    Decrease,
    Increase,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum ShortcutAction {
    Open,
    Export,
    ToggleEditing,
    Undo,
    Redo,
    Frame,
    ToggleCameraMode,
    ToggleWireframe,
    NextLook,
    SelectTool(SculptTool),
    AdjustRadius(ShortcutDirection),
    AdjustStrength(ShortcutDirection),
    AdjustHardness(ShortcutDirection),
    CycleStrokeApplication,
    ToggleBrushInvert,
    SetSymmetry(Option<SymmetryAxis>),
    ClearMask,
    InvertMask,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct ShortcutBinding {
    shortcut: KeyboardShortcut,
    action: ShortcutAction,
}

const fn shortcut(modifiers: Modifiers, key: Key, action: ShortcutAction) -> ShortcutBinding {
    ShortcutBinding {
        shortcut: KeyboardShortcut::new(modifiers, key),
        action,
    }
}

const SHORTCUT_BINDINGS: [ShortcutBinding; 34] = [
    // Put shortcuts with required Shift modifiers before their less-specific
    // variants because egui permits extra Shift for logical key matching.
    shortcut(
        Modifiers::COMMAND.plus(Modifiers::SHIFT),
        Key::S,
        ShortcutAction::Export,
    ),
    shortcut(
        Modifiers::COMMAND.plus(Modifiers::SHIFT),
        Key::Z,
        ShortcutAction::Redo,
    ),
    shortcut(Modifiers::COMMAND, Key::O, ShortcutAction::Open),
    shortcut(Modifiers::COMMAND, Key::Z, ShortcutAction::Undo),
    shortcut(Modifiers::COMMAND, Key::Y, ShortcutAction::Redo),
    shortcut(
        Modifiers::COMMAND,
        Key::Backspace,
        ShortcutAction::ClearMask,
    ),
    shortcut(Modifiers::COMMAND, Key::I, ShortcutAction::InvertMask),
    shortcut(Modifiers::NONE, Key::E, ShortcutAction::ToggleEditing),
    shortcut(Modifiers::NONE, Key::F, ShortcutAction::Frame),
    shortcut(Modifiers::NONE, Key::V, ShortcutAction::ToggleCameraMode),
    shortcut(Modifiers::NONE, Key::W, ShortcutAction::ToggleWireframe),
    shortcut(Modifiers::NONE, Key::L, ShortcutAction::NextLook),
    shortcut(
        Modifiers::NONE,
        Key::Num1,
        ShortcutAction::SelectTool(SculptTool::Draw),
    ),
    shortcut(
        Modifiers::NONE,
        Key::Num2,
        ShortcutAction::SelectTool(SculptTool::Clay),
    ),
    shortcut(
        Modifiers::NONE,
        Key::Num3,
        ShortcutAction::SelectTool(SculptTool::Crease),
    ),
    shortcut(
        Modifiers::NONE,
        Key::Num4,
        ShortcutAction::SelectTool(SculptTool::Inflate),
    ),
    shortcut(
        Modifiers::NONE,
        Key::Num5,
        ShortcutAction::SelectTool(SculptTool::Smooth),
    ),
    shortcut(
        Modifiers::NONE,
        Key::Num6,
        ShortcutAction::SelectTool(SculptTool::Pinch),
    ),
    shortcut(
        Modifiers::NONE,
        Key::Num7,
        ShortcutAction::SelectTool(SculptTool::Flatten),
    ),
    shortcut(
        Modifiers::NONE,
        Key::Num8,
        ShortcutAction::SelectTool(SculptTool::Grab),
    ),
    shortcut(
        Modifiers::NONE,
        Key::Num9,
        ShortcutAction::SelectTool(SculptTool::Mask),
    ),
    shortcut(
        Modifiers::NONE,
        Key::Num0,
        ShortcutAction::SelectTool(SculptTool::Shrink),
    ),
    shortcut(
        Modifiers::NONE,
        Key::OpenBracket,
        ShortcutAction::AdjustRadius(ShortcutDirection::Decrease),
    ),
    shortcut(
        Modifiers::NONE,
        Key::CloseBracket,
        ShortcutAction::AdjustRadius(ShortcutDirection::Increase),
    ),
    shortcut(
        Modifiers::NONE,
        Key::Minus,
        ShortcutAction::AdjustStrength(ShortcutDirection::Decrease),
    ),
    shortcut(
        Modifiers::NONE,
        Key::Equals,
        ShortcutAction::AdjustStrength(ShortcutDirection::Increase),
    ),
    shortcut(
        Modifiers::NONE,
        Key::Comma,
        ShortcutAction::AdjustHardness(ShortcutDirection::Decrease),
    ),
    shortcut(
        Modifiers::NONE,
        Key::Period,
        ShortcutAction::AdjustHardness(ShortcutDirection::Increase),
    ),
    shortcut(
        Modifiers::NONE,
        Key::A,
        ShortcutAction::CycleStrokeApplication,
    ),
    shortcut(Modifiers::NONE, Key::I, ShortcutAction::ToggleBrushInvert),
    shortcut(
        Modifiers::NONE,
        Key::Backslash,
        ShortcutAction::SetSymmetry(None),
    ),
    shortcut(
        Modifiers::NONE,
        Key::X,
        ShortcutAction::SetSymmetry(Some(SymmetryAxis::X)),
    ),
    shortcut(
        Modifiers::NONE,
        Key::Y,
        ShortcutAction::SetSymmetry(Some(SymmetryAxis::Y)),
    ),
    shortcut(
        Modifiers::NONE,
        Key::Z,
        ShortcutAction::SetSymmetry(Some(SymmetryAxis::Z)),
    ),
];

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct ShortcutAvailability {
    actions_ready: bool,
    /// Whether there is something to look at.
    view_ready: bool,
    mesh_ready: bool,
    editing: bool,
    can_export: bool,
    can_undo: bool,
    can_redo: bool,
    tool: SculptTool,
}

fn shortcut_is_enabled(action: ShortcutAction, availability: ShortcutAvailability) -> bool {
    let editable = availability.mesh_ready && availability.editing;
    match action {
        ShortcutAction::ToggleWireframe | ShortcutAction::NextLook => true,
        ShortcutAction::Open => availability.actions_ready,
        ShortcutAction::Frame | ShortcutAction::ToggleCameraMode => availability.view_ready,
        ShortcutAction::ToggleEditing => availability.mesh_ready,
        ShortcutAction::Export => availability.mesh_ready && availability.can_export,
        ShortcutAction::Undo => editable && availability.can_undo,
        ShortcutAction::Redo => editable && availability.can_redo,
        ShortcutAction::SelectTool(_)
        | ShortcutAction::AdjustRadius(_)
        | ShortcutAction::AdjustStrength(_)
        | ShortcutAction::AdjustHardness(_)
        | ShortcutAction::ToggleBrushInvert
        | ShortcutAction::SetSymmetry(_)
        | ShortcutAction::ClearMask
        | ShortcutAction::InvertMask => editable,
        ShortcutAction::CycleStrokeApplication => editable && availability.tool != SculptTool::Grab,
    }
}

fn adjusted_brush_value(
    value: f32,
    direction: ShortcutDirection,
    minimum: f32,
    maximum: f32,
) -> f32 {
    let delta = match direction {
        ShortcutDirection::Decrease => -BRUSH_VALUE_STEP,
        ShortcutDirection::Increase => BRUSH_VALUE_STEP,
    };
    (value + delta).clamp(minimum, maximum)
}

fn shortcuts_for(action: ShortcutAction) -> impl Iterator<Item = KeyboardShortcut> {
    SHORTCUT_BINDINGS
        .iter()
        .filter(move |binding| binding.action == action)
        .map(|binding| binding.shortcut)
}

fn shortcut_hint(context: &egui::Context, actions: &[ShortcutAction]) -> String {
    actions
        .iter()
        .flat_map(|&action| shortcuts_for(action))
        .map(|binding| {
            if binding.modifiers.is_none() {
                binding.logical_key.symbol_or_name().to_owned()
            } else {
                context.format_shortcut(&binding)
            }
        })
        .collect::<Vec<_>>()
        .join(" / ")
}

fn shortcut_label(context: &egui::Context, label: &str, actions: &[ShortcutAction]) -> String {
    format!("{label} ({})", shortcut_hint(context, actions))
}

fn shortcut_tooltip(context: &egui::Context, actions: &[ShortcutAction]) -> String {
    format!("Shortcut: {}", shortcut_hint(context, actions))
}

/// Whether the window only shows the mesh or also offers the tools to change it.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
enum WorkMode {
    #[default]
    View,
    Edit,
}

struct MeshDocument {
    /// Missing while the file is still loading and while a background job works on the mesh.
    mesh: Option<Mesh>,
    face_count: usize,
    bounds: Option<MeshBounds>,
    remesh_disabled_reason: Option<String>,
    source_path: PathBuf,
    /// Whether the geometry has changes that no exported file contains.
    dirty: bool,
}

impl MeshDocument {
    /// The number of faces and the size, for the status bar.
    fn summary(&self) -> String {
        let face_count = self
            .mesh
            .as_ref()
            .map_or(self.face_count, |mesh| mesh.triangles.len());
        let faces = format!("{} faces", grouped(face_count));
        let Some((minimum, maximum)) = self.bounds.map(MeshBounds::min_max) else {
            return faces;
        };
        let size = maximum - minimum;
        let decimals = match size.max_element() {
            size if size < 1.0 => 4,
            size if size < 10.0 => 2,
            _ => 1,
        };
        format!(
            "{faces} · {:.decimals$} × {:.decimals$} × {:.decimals$}",
            size.x, size.y, size.z
        )
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct MeshBounds {
    minimum: Vec3,
    maximum: Vec3,
    minimum_vertices: [u32; 3],
    maximum_vertices: [u32; 3],
    exact: bool,
}

impl MeshBounds {
    fn from_mesh(mesh: &Mesh) -> Option<Self> {
        let vertices = 0..mesh.positions.len() as u32;
        Self::from_vertices(vertices.filter_map(|v| Some((v, mesh.used_position(v)?))))
    }

    fn from_positions(positions: &[Vec3]) -> Option<Self> {
        let vertices = (0..).zip(positions.iter().copied());
        Self::from_vertices(vertices.filter(|(_, position)| position.is_finite()))
    }

    fn from_vertices(mut vertices: impl Iterator<Item = (u32, Vec3)>) -> Option<Self> {
        let (vertex, position) = vertices.next()?;
        let mut bounds = Self {
            minimum: position,
            maximum: position,
            minimum_vertices: [vertex; 3],
            maximum_vertices: [vertex; 3],
            exact: true,
        };
        for (vertex, position) in vertices {
            bounds.include(vertex, position);
        }
        Some(bounds)
    }

    fn include(&mut self, vertex: u32, position: Vec3) {
        for axis in 0..3 {
            if position[axis] < self.minimum[axis] {
                self.minimum[axis] = position[axis];
                self.minimum_vertices[axis] = vertex;
            }
            if position[axis] > self.maximum[axis] {
                self.maximum[axis] = position[axis];
                self.maximum_vertices[axis] = vertex;
            }
        }
    }

    fn update(&mut self, mesh: &Mesh, changed_vertices: &[u32]) {
        if self
            .minimum_vertices
            .iter()
            .chain(&self.maximum_vertices)
            .any(|&vertex| vertex as usize >= mesh.positions.len())
        {
            self.exact = false;
        }
        let invalidated = changed_vertices.iter().any(|&vertex| {
            let Some(position) = mesh.used_position(vertex) else {
                return self.minimum_vertices.contains(&vertex)
                    || self.maximum_vertices.contains(&vertex);
            };
            (0..3).any(|axis| {
                (self.minimum_vertices[axis] == vertex && position[axis] > self.minimum[axis])
                    || (self.maximum_vertices[axis] == vertex
                        && position[axis] < self.maximum[axis])
            })
        });
        if invalidated {
            self.exact = false;
        }
        for &vertex in changed_vertices {
            if let Some(position) = mesh.used_position(vertex) {
                self.include(vertex, position);
            }
        }
    }

    fn min_max(self) -> (Vec3, Vec3) {
        (self.minimum, self.maximum)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum NavigationAction {
    Pan,
    Orbit,
    Roll,
}

fn navigation_action(
    button: PointerButton,
    modifiers: Modifiers,
    mode: WorkMode,
) -> Option<NavigationAction> {
    match button {
        PointerButton::Secondary => Some(NavigationAction::Pan),
        PointerButton::Primary if mode == WorkMode::Edit => None,
        PointerButton::Primary | PointerButton::Middle => {
            Some(if modifiers.ctrl || modifiers.command {
                NavigationAction::Roll
            } else {
                NavigationAction::Orbit
            })
        }
        _ => None,
    }
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
struct FlyKeyState {
    w: bool,
    s: bool,
    a: bool,
    d: bool,
    shift: bool,
    space: bool,
    ctrl: bool,
}

fn fly_movement(keys: FlyKeyState) -> FlyMovement {
    let axis = |positive: bool, negative: bool| {
        f32::from(u8::from(positive)) - f32::from(u8::from(negative))
    };
    FlyMovement {
        forward: axis(keys.w, keys.s),
        right: axis(keys.d, keys.a),
        up: axis(keys.space, keys.shift),
        boost: keys.ctrl,
    }
}

fn fly_look_delta(raw_motion: Option<Vec2>, pointer_delta: Vec2, pixels_per_point: f32) -> Vec2 {
    raw_motion.map_or(pointer_delta, |motion| {
        if pixels_per_point.is_finite() && pixels_per_point > 0.0 {
            motion / pixels_per_point
        } else {
            motion
        }
    })
}

fn wheel_delta_points(unit: egui::MouseWheelUnit, delta_y: f32, viewport_height: f32) -> f32 {
    let scale = match unit {
        egui::MouseWheelUnit::Point => 1.0,
        egui::MouseWheelUnit::Line => WHEEL_POINTS_PER_LINE,
        egui::MouseWheelUnit::Page => viewport_height.max(0.0),
    };
    delta_y * scale
}

fn fly_wheel_points(events: &[egui::Event], viewport_height: f32) -> f32 {
    events
        .iter()
        .filter_map(|event| match event {
            egui::Event::MouseWheel { unit, delta, .. } => {
                Some(wheel_delta_points(*unit, delta.y, viewport_height))
            }
            _ => None,
        })
        .filter(|delta| delta.is_finite())
        .sum::<f32>()
        .clamp(-MAX_FLY_WHEEL_POINTS, MAX_FLY_WHEEL_POINTS)
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct FlyCaptureEligibility {
    mode: CameraMode,
    viewport_hovered: bool,
    focused: bool,
    has_mesh: bool,
    stroke_active: bool,
    mesh_job_active: bool,
    modal_active: bool,
}

fn fly_capture_eligible(state: FlyCaptureEligibility) -> bool {
    state.mode == CameraMode::Fly
        && state.viewport_hovered
        && state.focused
        && state.has_mesh
        && !state.stroke_active
        && !state.mesh_job_active
        && !state.modal_active
}

fn fly_shortcuts_suppressed(mode: CameraMode, captured: bool, secondary_button_down: bool) -> bool {
    captured || (mode == CameraMode::Fly && secondary_button_down)
}

fn fly_capture_should_release(
    captured: bool,
    secondary_button_down: bool,
    escape_pressed: bool,
    focused: bool,
    state_valid: bool,
) -> bool {
    captured && (!secondary_button_down || escape_pressed || !focused || !state_valid)
}

fn viewport_sense() -> Sense {
    Sense::drag()
}

fn fly_movement_mode_label(mode: FlyMovementMode) -> &'static str {
    match mode {
        FlyMovementMode::Level => "Level",
        FlyMovementMode::Free => "Free flight",
    }
}

/// How to use the brush and how to move the view.
fn quick_controls_copy(
    work_mode: WorkMode,
    mode: CameraMode,
    rotation_mode: RotationMode,
    fly_movement_mode: FlyMovementMode,
) -> (Option<&'static str>, &'static str) {
    let sculpt = match work_mode {
        WorkMode::View => None,
        WorkMode::Edit => Some("LMB drag · Shift smooth · Ctrl invert"),
    };
    let view = match (mode, work_mode) {
        (CameraMode::Orbit, WorkMode::View) => match rotation_mode {
            RotationMode::Upright => "LMB drag orbit · RMB drag pan · Wheel/pinch zoom",
            RotationMode::Free => {
                "LMB drag orbit · Ctrl+LMB drag roll · RMB drag pan · Wheel/pinch zoom"
            }
        },
        (CameraMode::Orbit, WorkMode::Edit) => match rotation_mode {
            RotationMode::Upright => "RMB drag pan · MMB drag orbit · Wheel/pinch zoom",
            RotationMode::Free => {
                "RMB drag pan · MMB drag orbit · Ctrl+MMB drag roll · Wheel/pinch zoom"
            }
        },
        (CameraMode::Fly, _) => match fly_movement_mode {
            FlyMovementMode::Level => {
                "Hold RMB · Mouse look · WASD horizontal · Shift/Space down/up · Ctrl boost · Wheel speed · Esc release"
            }
            FlyMovementMode::Free => {
                "Hold RMB · Mouse look · W/S follow look · A/D strafe · Shift/Space down/up · Ctrl boost · Wheel speed · Esc release"
            }
        },
    };
    (sculpt, view)
}

fn sculpting_allowed(fly_captured: bool) -> bool {
    !fly_captured
}

fn effective_tool(tool: SculptTool, modifiers: Modifiers) -> SculptTool {
    if modifiers.shift && tool != SculptTool::Mask {
        SculptTool::Smooth
    } else {
        tool
    }
}

fn timed_dabs_enabled(
    behavior: StrokeBehavior,
    effective_tool: SculptTool,
    released: bool,
) -> bool {
    behavior.method == StrokeMethod::Airbrush && effective_tool != SculptTool::Grab && !released
}

fn active_tool_text(tool: SculptTool, brush_invert: bool, modifiers: Modifiers) -> String {
    let effective = effective_tool(tool, modifiers);
    let mut text = if effective != tool {
        format!("{} · temporary", effective.label())
    } else {
        effective.label().to_owned()
    };
    if effective.can_invert() && brush_invert ^ modifiers.ctrl {
        text.push_str(" · inverted");
    }
    text
}

fn brush_cursor_color(tool: SculptTool, brush_invert: bool, modifiers: Modifiers) -> Color32 {
    let effective = effective_tool(tool, modifiers);
    if effective.can_invert() && brush_invert ^ modifiers.ctrl {
        Color32::from_rgb(238, 128, 92)
    } else if effective != tool {
        Color32::from_rgb(166, 132, 245)
    } else {
        Color32::from_rgb(115, 205, 255)
    }
}

#[derive(Clone)]
enum PendingAction {
    OpenDialog,
    Import(PathBuf),
    Close,
}

enum FileDialogTask {
    Import {
        receiver: Receiver<Option<PathBuf>>,
    },
    Export {
        receiver: Receiver<Option<PathBuf>>,
        after: Option<PendingAction>,
    },
}

impl FileDialogTask {
    fn receiver(&self) -> &Receiver<Option<PathBuf>> {
        match self {
            Self::Import { receiver } | Self::Export { receiver, .. } => receiver,
        }
    }
}

fn spawn_file_dialog<T, F>(context: egui::Context, dialog: F) -> std::io::Result<Receiver<T>>
where
    T: Send + 'static,
    F: FnOnce() -> T + Send + 'static,
{
    let (sender, receiver) = mpsc::channel();
    thread::Builder::new()
        .name("sculptlite-file-dialog".to_owned())
        .spawn(move || {
            let result = dialog();
            let _ = sender.send(result);
            context.request_repaint();
        })?;
    Ok(receiver)
}

fn history_direction_label(direction: HistoryDirection) -> &'static str {
    match direction {
        HistoryDirection::Undo => "Undo",
        HistoryDirection::Redo => "Redo",
    }
}

enum WorkerJob {
    Import(PathBuf),
    Export {
        mesh: Box<Mesh>,
        path: PathBuf,
    },
    VoxelRemesh {
        mesh: Box<Mesh>,
        settings: VoxelRemeshSettings,
    },
    RestoreSnapshot {
        mesh: Box<Mesh>,
        target: Arc<MeshSnapshot>,
    },
}

/// A mesh with everything the worker can derive from it before the UI thread installs it.
struct PreparedMesh {
    mesh: Mesh,
    upload: Option<PreparedMeshUpload>,
    remesh_disabled_reason: Option<String>,
}

impl PreparedMesh {
    fn new(mesh: Mesh, preparer: Option<&MeshGpuPreparer>) -> Self {
        Self {
            upload: preparer.map(|preparer| preparer.prepare_mesh(&mesh)),
            remesh_disabled_reason: source_eligibility(&mesh)
                .err()
                .map(|error| error.to_string()),
            mesh,
        }
    }
}

struct RemeshedMesh {
    source: Arc<MeshSnapshot>,
    prepared: PreparedMesh,
    voxel_size: f32,
    source_faces: usize,
    output_faces: usize,
}

struct RestoredMesh {
    inverse: Arc<MeshSnapshot>,
    prepared: PreparedMesh,
}

/// Runs a job so that a panic is reported like any other failure.
fn catch_panic<T>(job: impl FnOnce() -> Result<T, String>) -> Result<T, String> {
    catch_unwind(AssertUnwindSafe(job)).unwrap_or_else(|payload| Err(panic_message(payload)))
}

struct Preview {
    bounds: Option<MeshBounds>,
    face_count: usize,
    upload: Option<PreparedMeshUpload>,
}

enum WorkerResult {
    /// What an STL looks like. The rest of the import follows in another result.
    Preview {
        path: PathBuf,
        preview: Box<Preview>,
    },
    Import {
        path: PathBuf,
        result: Result<Box<(PreparedMesh, CleanupReport)>, String>,
    },
    Export {
        path: PathBuf,
        mesh: Box<Mesh>,
        result: Result<(), String>,
    },
    VoxelRemesh {
        original: Box<Mesh>,
        result: Result<Box<RemeshedMesh>, String>,
    },
    RestoreSnapshot {
        original: Box<Mesh>,
        result: Result<Box<RestoredMesh>, String>,
    },
}

struct BackgroundWorker {
    sender: Sender<WorkerJob>,
    receiver: Receiver<WorkerResult>,
}

impl BackgroundWorker {
    fn start(
        context: egui::Context,
        mesh_preparer: Option<MeshGpuPreparer>,
    ) -> std::io::Result<Self> {
        let (job_sender, job_receiver) = mpsc::channel::<WorkerJob>();
        let (result_sender, result_receiver) = mpsc::channel::<WorkerResult>();
        thread::Builder::new()
            .name("sculptlite-mesh-worker".to_owned())
            .spawn(move || {
                let preparer = mesh_preparer.as_ref();
                while let Ok(job) = job_receiver.recv() {
                    let result = match job {
                        WorkerJob::Import(path) => {
                            let result = catch_panic(|| {
                                let (mesh, report) = load_stl(&path, |positions, triangles| {
                                    let preview = Box::new(Preview {
                                        bounds: MeshBounds::from_positions(positions),
                                        face_count: triangles.len(),
                                        upload: preparer.map(|preparer| {
                                            preparer.prepare_preview(positions, triangles)
                                        }),
                                    });
                                    let path = path.clone();
                                    let _ =
                                        result_sender.send(WorkerResult::Preview { path, preview });
                                    context.request_repaint();
                                })
                                .map_err(|error| error.to_string())?;
                                Ok(Box::new((PreparedMesh::new(mesh, preparer), report)))
                            });
                            WorkerResult::Import { path, result }
                        }
                        WorkerJob::Export { mesh, path } => {
                            let result = catch_panic(|| {
                                save_stl_atomic(&path, &mesh).map_err(|error| error.to_string())
                            });
                            WorkerResult::Export { path, mesh, result }
                        }
                        WorkerJob::VoxelRemesh { mesh, settings } => {
                            let result = catch_panic(|| {
                                let source = Arc::new(MeshSnapshot::capture(&mesh));
                                let output = voxel_remesh(&mesh, settings)
                                    .map_err(|error| error.to_string())?;
                                Ok(Box::new(RemeshedMesh {
                                    source,
                                    prepared: PreparedMesh::new(output.mesh, preparer),
                                    voxel_size: output.voxel_size,
                                    source_faces: output.source_faces,
                                    output_faces: output.output_faces,
                                }))
                            });
                            WorkerResult::VoxelRemesh {
                                original: mesh,
                                result,
                            }
                        }
                        WorkerJob::RestoreSnapshot { mesh, target } => {
                            let result = catch_panic(|| {
                                let inverse = Arc::new(MeshSnapshot::capture(&mesh));
                                let restored =
                                    target.restore_mesh().map_err(|error| error.to_string())?;
                                Ok(Box::new(RestoredMesh {
                                    inverse,
                                    prepared: PreparedMesh::new(restored, preparer),
                                }))
                            });
                            WorkerResult::RestoreSnapshot {
                                original: mesh,
                                result,
                            }
                        }
                    };
                    if result_sender.send(result).is_err() {
                        break;
                    }
                    context.request_repaint();
                }
            })?;
        Ok(Self {
            sender: job_sender,
            receiver: result_receiver,
        })
    }
}

enum BackgroundTask {
    Import {
        path: PathBuf,
        started: Instant,
        /// Whether the mesh is already visible.
        previewed: bool,
    },
    Export {
        path: PathBuf,
        started: Instant,
        after: Option<PendingAction>,
    },
    VoxelRemesh {
        started: Instant,
    },
    RestoreSnapshot {
        started: Instant,
        pending: PendingMeshReplacement,
    },
}

impl BackgroundTask {
    fn owns_mesh(&self) -> bool {
        !matches!(self, Self::Import { .. })
    }

    fn progress_text(&self) -> String {
        let (label, started) = match self {
            Self::Import { path, started, .. } => {
                let name = path
                    .file_name()
                    .and_then(|name| name.to_str())
                    .unwrap_or("STL mesh");
                (format!("Opening {name}"), started)
            }
            Self::Export { path, started, .. } => {
                let name = path
                    .file_name()
                    .and_then(|name| name.to_str())
                    .unwrap_or("STL mesh");
                (format!("Exporting {name}"), started)
            }
            Self::VoxelRemesh { started } => ("Voxel remeshing".to_owned(), started),
            Self::RestoreSnapshot { started, pending } => {
                let label = match pending.direction() {
                    HistoryDirection::Undo => "Preparing undo",
                    HistoryDirection::Redo => "Preparing redo",
                };
                (label.to_owned(), started)
            }
        };
        format!("{label}… {:.1}s", started.elapsed().as_secs_f32())
    }
}

pub struct SculptLiteApp {
    logo: TextureHandle,
    renderer: Option<ViewportRenderer>,
    renderer_error: Option<String>,
    camera: Camera,
    fly_captured: bool,
    document: Option<MeshDocument>,
    history: History,
    sculpt: SculptEngine,
    work_mode: WorkMode,
    tool: SculptTool,
    tool_settings: AllToolSettings,
    brush_invert: bool,
    symmetry: Option<SymmetryAxis>,
    add_detail: bool,
    /// How much further apart than usual the dabs are, because the mesh is slow to change.
    dab_spread: f32,
    airbrush_dabs_per_second: f32,
    brush_radius_points: f32,
    voxel_remesh_settings: VoxelRemeshSettings,
    look: Look,
    wireframe: bool,
    show_quick_controls: bool,
    stroke_sampler: Option<StrokeSampler<SculptInput>>,
    grab_transform: Option<GrabTransform>,
    frame_render: FrameRenderBatch,
    pending_action: Option<PendingAction>,
    file_dialog: Option<FileDialogTask>,
    worker: Option<BackgroundWorker>,
    background_task: Option<BackgroundTask>,
    worker_error: Option<String>,
    allow_close: bool,
    window_title: String,
    status: String,
    error: Option<String>,
}

impl SculptLiteApp {
    pub fn new(
        creation_context: &eframe::CreationContext<'_>,
        initial_path: Option<PathBuf>,
    ) -> Self {
        let renderer_result = ViewportRenderer::new(creation_context);
        let (renderer, renderer_error) = match renderer_result {
            Ok(renderer) => (Some(renderer), None),
            Err(error) => (None, Some(error.to_string())),
        };

        theme::apply(&creation_context.egui_ctx);

        let mesh_preparer = renderer.as_ref().map(ViewportRenderer::mesh_preparer);
        let (worker, worker_error) =
            match BackgroundWorker::start(creation_context.egui_ctx.clone(), mesh_preparer) {
                Ok(worker) => (Some(worker), None),
                Err(error) => (
                    None,
                    Some(format!("Could not start the mesh worker: {error}")),
                ),
            };

        let mut app = Self {
            logo: ui::load_logo(&creation_context.egui_ctx),
            renderer,
            renderer_error,
            camera: Camera::default(),
            fly_captured: false,
            document: None,
            history: History::default(),
            sculpt: SculptEngine::default(),
            work_mode: WorkMode::default(),
            tool: SculptTool::default(),
            tool_settings: AllToolSettings::default(),
            brush_invert: false,
            symmetry: None,
            add_detail: true,
            dab_spread: 1.0,
            airbrush_dabs_per_second: DEFAULT_AIRBRUSH_DABS_PER_SECOND,
            brush_radius_points: INITIAL_BRUSH_RADIUS_POINTS,
            voxel_remesh_settings: VoxelRemeshSettings::default(),
            look: Look::default(),
            wireframe: false,
            show_quick_controls: true,
            stroke_sampler: None,
            grab_transform: None,
            frame_render: FrameRenderBatch::default(),
            pending_action: None,
            file_dialog: None,
            worker,
            background_task: None,
            worker_error,
            allow_close: false,
            window_title: "SculptLite".to_owned(),
            status: "Open an STL to begin".to_owned(),
            error: None,
        };
        if let Some(path) = initial_path {
            app.start_import(path, &creation_context.egui_ctx);
        }
        app
    }

    fn capture_fly(&mut self, context: &egui::Context) {
        if self.fly_captured {
            return;
        }
        self.fly_captured = true;
        context.send_viewport_cmd(egui::ViewportCommand::CursorGrab(
            egui::viewport::CursorGrab::Locked,
        ));
        context.send_viewport_cmd(egui::ViewportCommand::CursorVisible(false));
        context.request_repaint();
    }

    fn release_fly(&mut self, context: &egui::Context) {
        if !self.fly_captured {
            return;
        }
        self.fly_captured = false;
        context.send_viewport_cmd(egui::ViewportCommand::CursorGrab(
            egui::viewport::CursorGrab::None,
        ));
        context.send_viewport_cmd(egui::ViewportCommand::CursorVisible(true));
        context.request_repaint();
    }

    fn set_camera_mode(&mut self, mode: CameraMode, context: &egui::Context) {
        if self.camera.mode() == mode {
            return;
        }
        self.release_fly(context);
        self.camera.set_mode(mode);
    }

    fn enforce_fly_release(&mut self, context: &egui::Context) {
        if !self.fly_captured {
            return;
        }
        let has_mesh = self
            .document
            .as_ref()
            .is_some_and(|document| document.mesh.is_some());
        let state_valid = self.camera.mode() == CameraMode::Fly
            && has_mesh
            && !self.sculpt.is_stroking()
            && self.background_task.is_none()
            && self.file_dialog.is_none()
            && self.pending_action.is_none()
            && self.error.is_none()
            && !context.input(|input| input.viewport().close_requested());
        let (secondary_button_down, escape_pressed, focused) = context.input(|input| {
            (
                input.pointer.button_down(PointerButton::Secondary),
                input.key_pressed(Key::Escape),
                input.focused,
            )
        });
        if fly_capture_should_release(
            self.fly_captured,
            secondary_button_down,
            escape_pressed,
            focused,
            state_valid,
        ) {
            self.release_fly(context);
        }
    }

    fn request_action(&mut self, action: PendingAction, context: &egui::Context) {
        if self.background_task.is_some() || self.file_dialog.is_some() || self.sculpt.is_stroking()
        {
            self.status = "Wait for the current mesh operation to finish".to_owned();
            return;
        }
        if self
            .document
            .as_ref()
            .is_some_and(|document| document.dirty)
        {
            self.release_fly(context);
            self.pending_action = Some(action);
        } else {
            self.perform_action(action, context);
        }
    }

    fn perform_action(&mut self, action: PendingAction, context: &egui::Context) {
        match action {
            PendingAction::OpenDialog => {
                self.release_fly(context);
                self.open_import_dialog(context);
            }
            PendingAction::Import(path) => self.start_import(path, context),
            PendingAction::Close => {
                self.release_fly(context);
                self.allow_close = true;
                context.send_viewport_cmd(egui::ViewportCommand::Close);
            }
        }
    }

    fn start_import(&mut self, path: PathBuf, context: &egui::Context) {
        self.release_fly(context);
        self.camera.set_mode(CameraMode::Orbit);
        let Some(worker) = &self.worker else {
            self.error = Some(
                self.worker_error
                    .clone()
                    .unwrap_or_else(|| "The mesh worker is unavailable".to_owned()),
            );
            return;
        };
        if let Err(error) = worker.sender.send(WorkerJob::Import(path.clone())) {
            let WorkerJob::Import(path) = error.0 else {
                unreachable!("the submitted worker job remains an import")
            };
            self.worker_error = Some("The mesh worker stopped unexpectedly".to_owned());
            self.error = Some(format!(
                "Could not begin opening {}\n\nThe mesh worker stopped unexpectedly.",
                path.display()
            ));
            return;
        }
        self.background_task = Some(BackgroundTask::Import {
            path,
            started: Instant::now(),
            previewed: false,
        });
        self.status = "Reading STL and building mesh topology".to_owned();
        context.request_repaint();
    }

    /// Shows an STL that is still being loaded.
    fn install_preview(&mut self, path: PathBuf, preview: Preview) {
        let Preview {
            bounds,
            face_count,
            upload,
        } = preview;
        self.fit_camera(bounds);
        self.history.clear();
        if let (Some(renderer), Some(upload)) = (&self.renderer, upload) {
            renderer.install_prepared_mesh(upload);
        }
        self.work_mode = WorkMode::View;
        self.document = Some(MeshDocument {
            mesh: None,
            face_count,
            bounds,
            remesh_disabled_reason: None,
            source_path: path,
            dirty: false,
        });
    }

    fn fit_camera(&mut self, bounds: Option<MeshBounds>) {
        let (minimum, maximum) = bounds
            .map(MeshBounds::min_max)
            .unwrap_or((Vec3::splat(-1.0), Vec3::ONE));
        self.camera.fit(minimum, maximum);
    }

    fn install_import(
        &mut self,
        path: PathBuf,
        previewed: bool,
        prepared: PreparedMesh,
        report: CleanupReport,
    ) {
        let PreparedMesh {
            mesh,
            upload,
            remesh_disabled_reason,
        } = prepared;
        let bounds = MeshBounds::from_mesh(&mesh);
        if !previewed {
            self.fit_camera(bounds);
        }
        self.work_mode = WorkMode::View;
        self.history.clear();
        self.sculpt.reset_for_document(&mesh);
        if let (Some(renderer), Some(upload)) = (&self.renderer, upload) {
            renderer.install_prepared_mesh(upload);
        }
        self.status = if report.has_topology_warnings() {
            format!("Loaded {} with topology warnings: {report}", path.display())
        } else if report.removed_faces() != 0 {
            format!("Loaded {}: {report}", path.display())
        } else {
            format!("Loaded {}", path.display())
        };
        self.document = Some(MeshDocument {
            face_count: mesh.triangles.len(),
            mesh: Some(mesh),
            bounds,
            remesh_disabled_reason,
            source_path: path,
            dirty: false,
        });
        self.stroke_sampler = None;
        self.grab_transform = None;
        self.frame_render = FrameRenderBatch::default();
    }

    /// Replaces the mesh of the open document with a changed one.
    fn install_worker_mesh(&mut self, prepared: PreparedMesh) {
        let PreparedMesh {
            mesh,
            upload,
            remesh_disabled_reason,
        } = prepared;
        let bounds = MeshBounds::from_mesh(&mesh);
        self.sculpt.reset_for_mesh(&mesh);
        if let (Some(renderer), Some(upload)) = (&self.renderer, upload) {
            renderer.install_prepared_mesh(upload);
        }
        if let Some(document) = self.document.as_mut() {
            document.face_count = mesh.triangles.len();
            document.mesh = Some(mesh);
            document.bounds = bounds;
            document.remesh_disabled_reason = remesh_disabled_reason;
            document.dirty = true;
        }
        self.stroke_sampler = None;
        self.grab_transform = None;
        self.frame_render = FrameRenderBatch::default();
    }

    fn poll_background_task(&mut self, context: &egui::Context) {
        if self.background_task.is_none() {
            return;
        }
        let Some(worker) = &self.worker else {
            return;
        };
        let result = match worker.receiver.try_recv() {
            Ok(result) => result,
            Err(TryRecvError::Empty) => return,
            Err(TryRecvError::Disconnected) => {
                self.background_task = None;
                self.worker_error = Some("The mesh worker stopped unexpectedly".to_owned());
                return;
            }
        };
        if let WorkerResult::Preview { path, preview } = result {
            if let Some(BackgroundTask::Import { previewed, .. }) = &mut self.background_task {
                *previewed = true;
            }
            self.install_preview(path, *preview);
            return;
        }
        let Some(task) = self.background_task.take() else {
            return;
        };

        match (task, result) {
            (BackgroundTask::Import { previewed, .. }, WorkerResult::Import { path, result }) => {
                match result {
                    Ok(imported) => {
                        let (prepared, report) = *imported;
                        self.install_import(path, previewed, prepared, report);
                    }
                    Err(error) => {
                        if previewed {
                            self.document = None;
                        }
                        self.status = "The file could not be opened".to_owned();
                        self.error = Some(format!("Could not open {}\n\n{error}", path.display()));
                    }
                }
            }
            (BackgroundTask::Export { after, .. }, WorkerResult::Export { path, mesh, result }) => {
                if let Some(document) = self.document.as_mut() {
                    document.mesh = Some(*mesh);
                }
                match result {
                    Ok(()) => {
                        if let Some(document) = self.document.as_mut() {
                            document.dirty = false;
                        }
                        self.status = format!("Exported {}", path.display());
                        if let Some(action) = after {
                            self.perform_action(action, context);
                        }
                    }
                    Err(error) => {
                        self.pending_action = after;
                        self.status = "Export failed; the changes are not saved".to_owned();
                        self.error =
                            Some(format!("Could not export {}\n\n{error}", path.display()));
                    }
                }
            }
            (
                BackgroundTask::VoxelRemesh { started },
                WorkerResult::VoxelRemesh { original, result },
            ) => match result {
                Ok(remeshed) => {
                    let RemeshedMesh {
                        source,
                        prepared,
                        voxel_size,
                        source_faces,
                        output_faces,
                    } = *remeshed;
                    self.install_worker_mesh(prepared);
                    let undo_note = if self.history.record(HistoryEntry::MeshReplacement(source)) {
                        ""
                    } else {
                        " · not undoable (history memory limit)"
                    };
                    self.status = format!(
                        "Voxel remeshed {} → {} faces in {:.1}s · voxel {:.6}{undo_note}",
                        grouped(source_faces),
                        grouped(output_faces),
                        started.elapsed().as_secs_f32(),
                        voxel_size,
                    );
                }
                Err(error) => {
                    if let Some(document) = self.document.as_mut() {
                        document.mesh = Some(*original);
                    }
                    self.status =
                        "Voxel remesh failed; the original mesh was left unchanged".to_owned();
                    self.error = Some(format!("Could not voxel remesh the mesh\n\n{error}"));
                }
            },
            (
                BackgroundTask::RestoreSnapshot { started, pending },
                WorkerResult::RestoreSnapshot { original, result },
            ) => {
                let label = history_direction_label(pending.direction());
                match result {
                    Ok(restored) => {
                        let RestoredMesh { inverse, prepared } = *restored;
                        match self.history.complete_mesh_replacement(pending, inverse) {
                            Ok(opposite_saved) => {
                                self.install_worker_mesh(prepared);
                                let memory_note = if opposite_saved {
                                    ""
                                } else {
                                    " · opposite history unavailable (memory limit)"
                                };
                                self.status = format!(
                                    "{label} in {:.1}s{memory_note}",
                                    started.elapsed().as_secs_f32()
                                );
                            }
                            Err(error) => {
                                self.history.clear();
                                if let Some(document) = self.document.as_mut() {
                                    document.mesh = Some(*original);
                                }
                                self.error = Some(format!(
                                    "Could not complete {}\n\n{error}",
                                    label.to_lowercase()
                                ));
                            }
                        }
                    }
                    Err(error) => {
                        if let Err(history_error) = self.history.cancel_mesh_replacement(pending) {
                            self.history.clear();
                            self.worker_error = Some(history_error.to_string());
                        }
                        if let Some(document) = self.document.as_mut() {
                            document.mesh = Some(*original);
                        }
                        self.status = format!("{label} failed; the mesh was left unchanged");
                        self.error = Some(format!(
                            "Could not prepare {}\n\n{error}",
                            label.to_lowercase()
                        ));
                    }
                }
            }
            _ => unreachable!("the mesh worker answers the job it was given"),
        }
    }

    fn export_as(&mut self, after: Option<PendingAction>, context: &egui::Context) -> bool {
        if self.background_task.is_some() || self.file_dialog.is_some() || self.sculpt.is_stroking()
        {
            return false;
        }
        let Some(document) = self.document.as_ref() else {
            return false;
        };
        if document.mesh.is_none() {
            return false;
        }

        let suggested_name = document
            .source_path
            .file_stem()
            .and_then(|name| name.to_str())
            .map_or_else(
                || "sculpted.stl".to_owned(),
                |name| format!("{name}-sculpted.stl"),
            );
        self.release_fly(context);
        let dialog = rfd::AsyncFileDialog::new()
            .add_filter("STL mesh", &["stl"])
            .set_title("Export STL As")
            .set_file_name(suggested_name)
            .save_file();
        let receiver = match spawn_file_dialog(context.clone(), move || {
            pollster::block_on(dialog).map(|file| file.path().to_path_buf())
        }) {
            Ok(receiver) => receiver,
            Err(error) => {
                self.error = Some(format!("Could not open the export file dialog\n\n{error}"));
                return false;
            }
        };
        self.file_dialog = Some(FileDialogTask::Export { receiver, after });
        self.status = "Choose an export destination in the file dialog".to_owned();
        true
    }

    fn poll_file_dialog(&mut self, context: &egui::Context) {
        let result = match self.file_dialog.as_ref().map(FileDialogTask::receiver) {
            Some(receiver) => match receiver.try_recv() {
                Ok(path) => Ok(path),
                Err(TryRecvError::Disconnected) => Err(()),
                Err(TryRecvError::Empty) => return,
            },
            None => return,
        };
        let task = self
            .file_dialog
            .take()
            .expect("completed file dialog remains active");
        match (task, result) {
            (FileDialogTask::Import { .. }, Ok(Some(path))) => self.start_import(path, context),
            (FileDialogTask::Import { .. }, Ok(None)) => {
                self.status = "Open canceled".to_owned();
            }
            (FileDialogTask::Import { .. }, Err(())) => {
                self.error = Some("The file dialog stopped unexpectedly".to_owned());
            }
            (FileDialogTask::Export { after, .. }, Ok(Some(mut path))) => {
                if path.extension().is_none() {
                    path.set_extension("stl");
                    // The dialog only asked about replacing the name without the extension.
                    if path.exists() {
                        self.pending_action = after;
                        self.status = "Export canceled".to_owned();
                        self.error = Some(format!(
                            "{} already exists\n\nTo replace it, export again and enter the \
                             name with .stl at the end.",
                            path.display()
                        ));
                        return;
                    }
                }
                let pending_after = after.clone();
                if !self.start_export(path, after, context) {
                    self.pending_action = pending_after;
                }
            }
            (FileDialogTask::Export { after, .. }, Ok(None)) => {
                self.pending_action = after;
                self.status = "Export canceled".to_owned();
            }
            (FileDialogTask::Export { after, .. }, Err(())) => {
                self.pending_action = after;
                self.error = Some("The export file dialog stopped unexpectedly".to_owned());
            }
        }
    }

    fn open_import_dialog(&mut self, context: &egui::Context) -> bool {
        if self.background_task.is_some() || self.file_dialog.is_some() || self.sculpt.is_stroking()
        {
            return false;
        }
        self.release_fly(context);
        let dialog = rfd::AsyncFileDialog::new()
            .add_filter("STL mesh", &["stl"])
            .set_title("Open STL")
            .pick_file();
        let receiver = match spawn_file_dialog(context.clone(), move || {
            pollster::block_on(dialog).map(|file| file.path().to_path_buf())
        }) {
            Ok(receiver) => receiver,
            Err(error) => {
                self.error = Some(format!("Could not open the file dialog\n\n{error}"));
                return false;
            }
        };
        self.file_dialog = Some(FileDialogTask::Import { receiver });
        self.status = "Choose an STL in the file dialog".to_owned();
        true
    }

    fn start_export(
        &mut self,
        path: PathBuf,
        after: Option<PendingAction>,
        context: &egui::Context,
    ) -> bool {
        self.release_fly(context);
        let Some(mesh) = self
            .document
            .as_mut()
            .and_then(|document| document.mesh.take())
        else {
            return false;
        };
        let Some(worker) = &self.worker else {
            if let Some(document) = self.document.as_mut() {
                document.mesh = Some(mesh);
            }
            self.error = Some("The mesh worker is unavailable".to_owned());
            return false;
        };
        match worker.sender.send(WorkerJob::Export {
            mesh: Box::new(mesh),
            path: path.clone(),
        }) {
            Ok(()) => {
                self.background_task = Some(BackgroundTask::Export {
                    path,
                    started: Instant::now(),
                    after,
                });
                context.request_repaint();
                true
            }
            Err(error) => {
                let WorkerJob::Export { mesh, .. } = error.0 else {
                    unreachable!("the submitted worker job remains an export")
                };
                if let Some(document) = self.document.as_mut() {
                    document.mesh = Some(*mesh);
                }
                self.worker_error = Some("The mesh worker stopped unexpectedly".to_owned());
                false
            }
        }
    }

    fn start_voxel_remesh(&mut self, context: &egui::Context) {
        if self.background_task.is_some() || self.sculpt.is_stroking() {
            return;
        }
        if let Some(reason) = self
            .document
            .as_ref()
            .and_then(|document| document.remesh_disabled_reason.as_deref())
        {
            self.status = reason.to_owned();
            return;
        }
        let Some(mesh) = self
            .document
            .as_mut()
            .and_then(|document| document.mesh.take())
        else {
            return;
        };
        self.release_fly(context);
        let Some(worker) = &self.worker else {
            if let Some(document) = self.document.as_mut() {
                document.mesh = Some(mesh);
            }
            self.error = Some("The mesh worker is unavailable".to_owned());
            return;
        };
        let settings = self.voxel_remesh_settings;
        match worker.sender.send(WorkerJob::VoxelRemesh {
            mesh: Box::new(mesh),
            settings,
        }) {
            Ok(()) => {
                self.background_task = Some(BackgroundTask::VoxelRemesh {
                    started: Instant::now(),
                });
                self.status = "Sampling the signed-distance field".to_owned();
                context.request_repaint();
            }
            Err(error) => {
                let WorkerJob::VoxelRemesh { mesh, .. } = error.0 else {
                    unreachable!("the submitted worker job remains a voxel remesh")
                };
                if let Some(document) = self.document.as_mut() {
                    document.mesh = Some(*mesh);
                }
                self.worker_error = Some("The mesh worker stopped unexpectedly".to_owned());
            }
        }
    }

    fn start_snapshot_restore(&mut self, pending: PendingMeshReplacement, context: &egui::Context) {
        let direction = pending.direction();
        let target = Arc::clone(pending.target());
        let Some(mesh) = self
            .document
            .as_mut()
            .and_then(|document| document.mesh.take())
        else {
            if self.history.cancel_mesh_replacement(pending).is_err() {
                self.history.clear();
            }
            return;
        };
        self.release_fly(context);
        let Some(worker) = &self.worker else {
            if let Some(document) = self.document.as_mut() {
                document.mesh = Some(mesh);
            }
            if self.history.cancel_mesh_replacement(pending).is_err() {
                self.history.clear();
            }
            self.error = Some("The mesh worker is unavailable".to_owned());
            return;
        };
        match worker.sender.send(WorkerJob::RestoreSnapshot {
            mesh: Box::new(mesh),
            target,
        }) {
            Ok(()) => {
                self.background_task = Some(BackgroundTask::RestoreSnapshot {
                    started: Instant::now(),
                    pending,
                });
                self.status = format!("Preparing {}", history_direction_label(direction));
                context.request_repaint();
            }
            Err(error) => {
                let WorkerJob::RestoreSnapshot { mesh, .. } = error.0 else {
                    unreachable!("the submitted worker job remains a snapshot restoration")
                };
                if let Some(document) = self.document.as_mut() {
                    document.mesh = Some(*mesh);
                }
                if self.history.cancel_mesh_replacement(pending).is_err() {
                    self.history.clear();
                }
                self.worker_error = Some("The mesh worker stopped unexpectedly".to_owned());
            }
        }
    }

    /// Sends everything that changed in the mesh to the renderer.
    fn upload_changes(&mut self, changed_vertices: &[u32]) {
        if let (Some(renderer), Some(mesh)) = (
            &self.renderer,
            self.document
                .as_mut()
                .and_then(|document| document.mesh.as_mut()),
        ) {
            let topology = std::mem::take(&mut mesh.topology.changes);
            renderer.update_partial(mesh, changed_vertices, &topology);
        }
    }

    fn begin_frame_render_batch(&mut self) {
        self.frame_render.clear();
    }

    fn queue_frame_render_update(&mut self, updated_vertices: Vec<u32>) {
        self.frame_render.queue(updated_vertices);
    }

    fn flush_frame_render_batch(&mut self, context: &egui::Context) {
        if !self.frame_render.changed {
            return;
        }
        self.frame_render.vertices.sort_unstable();
        self.frame_render.vertices.dedup();
        let vertices = std::mem::take(&mut self.frame_render.vertices);
        self.upload_changes(&vertices);
        context.request_repaint();
    }

    fn frame_mesh(&mut self, context: &egui::Context) {
        self.release_fly(context);
        self.camera.set_mode(CameraMode::Orbit);
        self.refresh_document_bounds();
        if let Some(document) = &self.document {
            self.fit_camera(document.bounds);
        }
    }

    fn refresh_document_bounds(&mut self) {
        if let Some(document) = self.document.as_mut()
            && let Some(mesh) = &document.mesh
        {
            document.bounds = MeshBounds::from_mesh(mesh);
        }
    }

    fn update_document_bounds(&mut self, changed_vertices: &[u32]) {
        let Some(document) = self.document.as_mut() else {
            return;
        };
        let Some(mesh) = document.mesh.as_ref() else {
            document.bounds = None;
            return;
        };
        if let Some(bounds) = document.bounds.as_mut() {
            bounds.update(mesh, changed_vertices);
        } else {
            document.bounds = MeshBounds::from_mesh(mesh);
        }
    }

    fn undo(&mut self, context: &egui::Context) {
        if self.background_task.is_some() || self.sculpt.is_stroking() {
            return;
        }
        let action = self
            .document
            .as_mut()
            .and_then(|document| document.mesh.as_mut())
            .map_or(HistoryAction::Empty, |mesh| self.history.undo(mesh));
        match action {
            HistoryAction::Empty => {}
            HistoryAction::Local {
                changed_vertices,
                moved,
            } => {
                if let Some(document) = self.document.as_mut() {
                    document.dirty |= moved;
                }
                self.upload_changes(&changed_vertices);
                self.refresh_document_bounds();
                self.status = "Undo".to_owned();
            }
            HistoryAction::MeshReplacement(pending) => {
                self.start_snapshot_restore(pending, context);
            }
        }
    }

    fn redo(&mut self, context: &egui::Context) {
        if self.background_task.is_some() || self.sculpt.is_stroking() {
            return;
        }
        let action = self
            .document
            .as_mut()
            .and_then(|document| document.mesh.as_mut())
            .map_or(HistoryAction::Empty, |mesh| self.history.redo(mesh));
        match action {
            HistoryAction::Empty => {}
            HistoryAction::Local {
                changed_vertices,
                moved,
            } => {
                if let Some(document) = self.document.as_mut() {
                    document.dirty |= moved;
                }
                self.upload_changes(&changed_vertices);
                self.refresh_document_bounds();
                self.status = "Redo".to_owned();
            }
            HistoryAction::MeshReplacement(pending) => {
                self.start_snapshot_restore(pending, context);
            }
        }
    }

    fn edit_mask(&mut self, invert: bool) {
        if self.background_task.is_some() || self.sculpt.is_stroking() {
            return;
        }
        let Some(document) = self.document.as_mut() else {
            return;
        };
        let Some(mesh) = document.mesh.as_mut() else {
            return;
        };
        let mut changes = Vec::new();
        for (vertex, value) in mesh.mask.iter_mut().enumerate() {
            let before = *value;
            let after = if invert {
                1.0 - before.clamp(0.0, 1.0)
            } else {
                0.0
            };
            if before == after {
                continue;
            }
            *value = after;
            changes.push(MaskChange {
                vertex: vertex as u32,
                before,
                after,
            });
        }
        let edit = LocalEdit::new(Vec::new(), changes);
        if edit.is_empty() {
            return;
        }
        let changed_vertices = edit
            .masks
            .iter()
            .map(|change| change.vertex)
            .collect::<Vec<_>>();
        let history_saved = self.history.record(HistoryEntry::Local(edit));
        self.status = format!(
            "{}{}",
            if invert {
                "Mask inverted"
            } else {
                "Mask cleared"
            },
            if history_saved {
                ""
            } else {
                " (undo memory limit reached)"
            }
        );
        self.upload_changes(&changed_vertices);
    }

    fn shortcut_availability(&self) -> ShortcutAvailability {
        let actions_ready = self.background_task.is_none()
            && self.file_dialog.is_none()
            && !self.sculpt.is_stroking();
        let document = self.document.as_ref();
        let editing = self.work_mode == WorkMode::Edit;
        ShortcutAvailability {
            actions_ready,
            view_ready: document.is_some()
                && self.file_dialog.is_none()
                && !self.sculpt.is_stroking(),
            mesh_ready: actions_ready && document.is_some_and(|document| document.mesh.is_some()),
            editing,
            can_export: editing || document.is_some_and(|document| document.dirty),
            can_undo: self.history.can_undo(),
            can_redo: self.history.can_redo(),
            tool: self.tool,
        }
    }

    fn toggle_editing(&mut self, context: &egui::Context) {
        self.release_fly(context);
        self.work_mode = match self.work_mode {
            WorkMode::View => WorkMode::Edit,
            WorkMode::Edit => WorkMode::View,
        };
    }

    fn apply_shortcut(&mut self, action: ShortcutAction, context: &egui::Context) {
        if !shortcut_is_enabled(action, self.shortcut_availability()) {
            return;
        }

        match action {
            ShortcutAction::Open => self.request_action(PendingAction::OpenDialog, context),
            ShortcutAction::Export => {
                self.export_as(None, context);
            }
            ShortcutAction::ToggleEditing => self.toggle_editing(context),
            ShortcutAction::Undo => self.undo(context),
            ShortcutAction::Redo => self.redo(context),
            ShortcutAction::Frame => self.frame_mesh(context),
            ShortcutAction::ToggleCameraMode => {
                let mode = match self.camera.mode() {
                    CameraMode::Orbit => CameraMode::Fly,
                    CameraMode::Fly => CameraMode::Orbit,
                };
                self.set_camera_mode(mode, context);
            }
            ShortcutAction::ToggleWireframe => self.wireframe = !self.wireframe,
            ShortcutAction::NextLook => {
                self.look = self.look.next();
                self.status = format!("{} look", self.look.label());
            }
            ShortcutAction::SelectTool(tool) => self.tool = tool,
            ShortcutAction::AdjustRadius(direction) => match direction {
                ShortcutDirection::Decrease => {
                    self.brush_radius_points =
                        (self.brush_radius_points / 1.12).max(MIN_BRUSH_RADIUS_POINTS);
                }
                ShortcutDirection::Increase => {
                    self.brush_radius_points =
                        (self.brush_radius_points * 1.12).min(MAX_BRUSH_RADIUS_POINTS);
                }
            },
            ShortcutAction::AdjustStrength(direction) => {
                self.tool_settings[self.tool].strength = adjusted_brush_value(
                    self.tool_settings[self.tool].strength,
                    direction,
                    0.01,
                    1.0,
                );
            }
            ShortcutAction::AdjustHardness(direction) => {
                self.tool_settings[self.tool].hardness = adjusted_brush_value(
                    self.tool_settings[self.tool].hardness,
                    direction,
                    0.0,
                    0.95,
                );
            }
            ShortcutAction::CycleStrokeApplication => {
                let settings = &mut self.tool_settings[self.tool];
                settings.behavior = settings.behavior.next(self.tool);
                let behavior = settings.behavior;
                self.status = format!("{} stroke: {}", self.tool.label(), behavior.label());
            }
            ShortcutAction::ToggleBrushInvert => self.brush_invert = !self.brush_invert,
            ShortcutAction::SetSymmetry(symmetry) => self.symmetry = symmetry,
            ShortcutAction::ClearMask => self.edit_mask(false),
            ShortcutAction::InvertMask => self.edit_mask(true),
        }
    }

    fn handle_shortcuts(&mut self, context: &egui::Context) {
        let secondary_button_down =
            context.input(|input| input.pointer.button_down(PointerButton::Secondary));
        if fly_shortcuts_suppressed(self.camera.mode(), self.fly_captured, secondary_button_down)
            || context.egui_wants_keyboard_input()
            || self.pending_action.is_some()
            || self.file_dialog.is_some()
            || self.error.is_some()
        {
            return;
        }

        let actions = context.input_mut(|input| {
            let mut actions = Vec::new();
            for binding in SHORTCUT_BINDINGS {
                if input.consume_shortcut(&binding.shortcut) && !actions.contains(&binding.action) {
                    actions.push(binding.action);
                }
            }
            actions
        });
        for action in actions {
            self.apply_shortcut(action, context);
        }
    }

    fn top_bar(&mut self, root_ui: &mut egui::Ui, context: &egui::Context) {
        egui::Panel::top("top_bar")
            .frame(
                egui::Frame::new()
                    .fill(theme::BACKGROUND)
                    .inner_margin(egui::Margin::symmetric(10, 7)),
            )
            .show(root_ui, |ui| {
                let ShortcutAvailability {
                    actions_ready,
                    view_ready,
                    mesh_ready,
                    editing,
                    can_export,
                    can_undo,
                    can_redo,
                    ..
                } = self.shortcut_availability();
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 6.0;
                    ui::brand_mark(ui, &self.logo, Vec2::new(24.0, 28.0), 22.0);
                    if Button::new("Open STL…", Kind::Secondary)
                        .icon(Icon::FolderOpen)
                        .enabled(actions_ready)
                        .show(ui)
                        .on_hover_text(shortcut_tooltip(context, &[ShortcutAction::Open]))
                        .clicked()
                    {
                        self.request_action(PendingAction::OpenDialog, context);
                    }
                    if can_export
                        && Button::new("Export as…", Kind::Secondary)
                            .icon(Icon::Export)
                            .enabled(mesh_ready)
                            .show(ui)
                            .on_hover_text(shortcut_tooltip(context, &[ShortcutAction::Export]))
                            .clicked()
                    {
                        self.export_as(None, context);
                    }
                    ui::separator(ui);
                    if editing {
                        if ui::icon_button(
                            ui,
                            Icon::Undo,
                            "Undo",
                            mesh_ready && can_undo,
                            &shortcut_label(context, "Undo", &[ShortcutAction::Undo]),
                        )
                        .clicked()
                        {
                            self.undo(context);
                        }
                        if ui::icon_button(
                            ui,
                            Icon::Redo,
                            "Redo",
                            mesh_ready && can_redo,
                            &shortcut_label(context, "Redo", &[ShortcutAction::Redo]),
                        )
                        .clicked()
                        {
                            self.redo(context);
                        }
                        ui::separator(ui);
                    }
                    if Button::new("Frame", Kind::Secondary)
                        .icon(Icon::Frame)
                        .enabled(view_ready)
                        .show(ui)
                        .on_hover_text(shortcut_tooltip(context, &[ShortcutAction::Frame]))
                        .clicked()
                    {
                        self.frame_mesh(context);
                    }
                    let camera_mode = ui
                        .add_enabled_ui(view_ready, |ui| {
                            ui.set_max_width(116.0);
                            ui::segmented_toggle(
                                ui,
                                self.camera.mode(),
                                &[(CameraMode::Orbit, "Orbit"), (CameraMode::Fly, "Fly")],
                                &shortcut_tooltip(context, &[ShortcutAction::ToggleCameraMode]),
                            )
                        })
                        .inner;
                    if let Some(mode) = camera_mode {
                        self.set_camera_mode(mode, context);
                    }
                    ui.add_enabled_ui(view_ready && !self.fly_captured, |ui| {
                        ui.set_max_width(150.0);
                        match self.camera.mode() {
                            CameraMode::Orbit => {
                                if let Some(mode) = ui::segmented_toggle(
                                    ui,
                                    self.camera.rotation_mode(),
                                    &[
                                        (RotationMode::Upright, "Upright"),
                                        (RotationMode::Free, "Free"),
                                    ],
                                    "Upright keeps Z up while orbiting. Free turns in every \
                                     direction, and Ctrl/Cmd + middle-drag rolls.",
                                ) {
                                    self.camera.set_rotation_mode(mode);
                                }
                            }
                            CameraMode::Fly => {
                                if let Some(mode) = ui::segmented_toggle(
                                    ui,
                                    self.camera.fly_movement_mode(),
                                    &[FlyMovementMode::Level, FlyMovementMode::Free]
                                        .map(|mode| (mode, fly_movement_mode_label(mode))),
                                    "Choose whether W/S stays level or follows look pitch",
                                ) {
                                    self.camera.set_fly_movement_mode(mode);
                                }
                            }
                        }
                    });
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        let (label, icon) = if editing {
                            ("Done", Icon::Check)
                        } else {
                            ("Edit", Icon::Edit)
                        };
                        if Button::new(label, Kind::Primary)
                            .icon(icon)
                            .enabled(mesh_ready)
                            .show(ui)
                            .on_hover_text(shortcut_tooltip(
                                context,
                                &[ShortcutAction::ToggleEditing],
                            ))
                            .clicked()
                        {
                            self.toggle_editing(context);
                        }
                    });
                });
            });
    }

    fn tool_panel(&mut self, root_ui: &mut egui::Ui) {
        egui::Panel::left("tools")
            .resizable(false)
            .exact_size(264.0)
            .frame(
                egui::Frame::new()
                    .fill(theme::BACKGROUND)
                    .inner_margin(egui::Margin::same(10)),
            )
            .show(root_ui, |ui| {
                let mesh_ready = self.background_task.is_none()
                    && self.file_dialog.is_none()
                    && !self.sculpt.is_stroking()
                    && self
                        .document
                        .as_ref()
                        .is_some_and(|document| document.mesh.is_some());
                let footer_height = match self.camera.mode() {
                    CameraMode::Orbit => match self.camera.rotation_mode() {
                        RotationMode::Upright => 58.0,
                        RotationMode::Free => 74.0,
                    },
                    CameraMode::Fly => 88.0,
                };
                egui::ScrollArea::vertical()
                    .max_height((ui.available_height() - footer_height).max(0.0))
                    .auto_shrink([false, false])
                    .show(ui, |ui| {
                        ui.spacing_mut().item_spacing.y = theme::SPACING;
                        ui::section_label(ui, "Tools");
                        ui.add_enabled_ui(mesh_ready, |ui| {
                            let spacing = 6.0;
                            let width = two_column_item_width(ui.available_width(), spacing);
                            egui::Grid::new("tool_grid")
                                .num_columns(2)
                                .spacing([spacing, spacing])
                                .show(ui, |ui| {
                                    for (index, tool) in SculptTool::ALL.into_iter().enumerate() {
                                        let action = ShortcutAction::SelectTool(tool);
                                        let key = shortcut_hint(ui.ctx(), &[action]);
                                        let name =
                                            shortcut_label(ui.ctx(), tool.label(), &[action]);
                                        if ui::tool_button(
                                            ui,
                                            tool.label(),
                                            &key,
                                            &name,
                                            self.tool == tool,
                                            width,
                                        )
                                        .on_hover_text(format!(
                                            "{}\nShortcut: {key}",
                                            tool.description()
                                        ))
                                        .clicked()
                                        {
                                            self.tool = tool;
                                        }
                                        if index % 2 == 1 {
                                            ui.end_row();
                                        }
                                    }
                                });
                        });

                        ui::section(ui, "brush_section", "Brush", true, |ui| {
                                ui.add_enabled_ui(mesh_ready, |ui| {
                                    {
let label = shortcut_label(
                                        ui.ctx(),
                                        "Radius",
                                        &[
                                            ShortcutAction::AdjustRadius(
                                                ShortcutDirection::Decrease,
                                            ),
                                            ShortcutAction::AdjustRadius(
                                                ShortcutDirection::Increase,
                                            ),
                                        ],
                                    );
ui::field_label(ui, &label);
}
                                    ui::slider(ui, "Radius", egui::Slider::new(
                                            &mut self.brush_radius_points,
                                            MIN_BRUSH_RADIUS_POINTS..=MAX_BRUSH_RADIUS_POINTS,
                                        )
                                        .suffix(" px")
                                        .logarithmic(true),
                                    );
                                    {
let label = shortcut_label(
                                        ui.ctx(),
                                        "Strength",
                                        &[
                                            ShortcutAction::AdjustStrength(
                                                ShortcutDirection::Decrease,
                                            ),
                                            ShortcutAction::AdjustStrength(
                                                ShortcutDirection::Increase,
                                            ),
                                        ],
                                    );
ui::field_label(ui, &label);
}
                                    ui::slider(ui, "Strength", egui::Slider::new(
                                        &mut self.tool_settings[self.tool].strength,
                                        0.01..=1.0,
                                    ));
                                    {
let label = shortcut_label(
                                        ui.ctx(),
                                        "Hardness",
                                        &[
                                            ShortcutAction::AdjustHardness(
                                                ShortcutDirection::Decrease,
                                            ),
                                            ShortcutAction::AdjustHardness(
                                                ShortcutDirection::Increase,
                                            ),
                                        ],
                                    );
ui::field_label(ui, &label);
}
                                    ui::slider(ui, "Hardness", egui::Slider::new(
                                        &mut self.tool_settings[self.tool].hardness,
                                        0.0..=0.95,
                                    ));
                                    let invert_label = shortcut_label(
                                        ui.ctx(),
                                        "Invert brush",
                                        &[ShortcutAction::ToggleBrushInvert],
                                    );
                                    ui::checkbox(ui, &mut self.brush_invert, &invert_label);
                                    ui::checkbox(
                                        ui,
                                        &mut self.add_detail,
                                        "Add detail under the brush",
                                    )
                                    .on_hover_text(
                                        "Split triangles that are too coarse for the brush. The \
                                         rest of the mesh stays as it is.",
                                    );
                                });
                            });

                        ui::section(ui, "stroke_section", "Stroke", true, |ui| {
                                ui.add_enabled_ui(mesh_ready, |ui| {
                                    let supports_application = self.tool != SculptTool::Grab;
                                    let current = self.tool_settings[self.tool].behavior;
                                    let mut selected = current;
                                    {
let label = shortcut_label(
                                        ui.ctx(),
                                        "Application",
                                        &[ShortcutAction::CycleStrokeApplication],
                                    );
ui::field_label(ui, &label);
}
                                    ui.add_enabled_ui(supports_application, |ui| {
                                        egui::ComboBox::from_id_salt("stroke_application")
                                            .width(ui.available_width())
                                            .selected_text(selected.label())
                                            .show_ui(ui, |ui| {
                                                for &behavior in StrokeBehavior::choices(self.tool) {
                                                    ui.selectable_value(
                                                        &mut selected,
                                                        behavior,
                                                        behavior.label(),
                                                    )
                                                    .on_hover_text(behavior.description());
                                                }
                                            }).response.accessible_name("Application");
                                    });
                                    if supports_application && selected != current {
                                        self.tool_settings[self.tool].behavior = selected;
                                        self.status = format!(
                                            "{} stroke: {}",
                                            self.tool.label(),
                                            selected.label()
                                        );
                                    }
                                    if !supports_application {
                                        ui::note(ui, "Grab is movement-driven.");
                                    } else {
                                        ui::note(ui, selected.description());
                                    }
                                    ui::field_label(ui, "Rate");
                                    let airbrush = supports_application
                                        && selected.method == StrokeMethod::Airbrush;
                                    ui.add_enabled_ui(airbrush, |ui| {
                                        ui::slider(
                                            ui,
                                            "Rate",
                                            egui::Slider::new(
                                                &mut self.airbrush_dabs_per_second,
                                                MIN_AIRBRUSH_DABS_PER_SECOND
                                                    ..=MAX_AIRBRUSH_DABS_PER_SECOND,
                                            )
                                            .suffix(" dabs/s"),
                                        );
                                    });
                                });
                            });

                        ui::section(ui, "symmetry_section", "Symmetry", true, |ui| {
                                ui.add_enabled_ui(mesh_ready, |ui| {
                                    egui::ComboBox::from_id_salt("symmetry")
                                        .width(ui.available_width())
                                        .selected_text(match self.symmetry {
                                            None => shortcut_label(
                                                ui.ctx(),
                                                "Off",
                                                &[ShortcutAction::SetSymmetry(None)],
                                            ),
                                            Some(SymmetryAxis::X) => shortcut_label(
                                                ui.ctx(),
                                                "X axis",
                                                &[ShortcutAction::SetSymmetry(Some(
                                                    SymmetryAxis::X,
                                                ))],
                                            ),
                                            Some(SymmetryAxis::Y) => shortcut_label(
                                                ui.ctx(),
                                                "Y axis",
                                                &[ShortcutAction::SetSymmetry(Some(
                                                    SymmetryAxis::Y,
                                                ))],
                                            ),
                                            Some(SymmetryAxis::Z) => shortcut_label(
                                                ui.ctx(),
                                                "Z axis",
                                                &[ShortcutAction::SetSymmetry(Some(
                                                    SymmetryAxis::Z,
                                                ))],
                                            ),
                                        })
                                        .show_ui(ui, |ui| {
                                            for (symmetry, label) in [
                                                (None, "Off"),
                                                (Some(SymmetryAxis::X), "X axis"),
                                                (Some(SymmetryAxis::Y), "Y axis"),
                                                (Some(SymmetryAxis::Z), "Z axis"),
                                            ] {
                                                let action =
                                                    ShortcutAction::SetSymmetry(symmetry);
                                                let label = shortcut_label(
                                                    ui.ctx(),
                                                    label,
                                                    &[action],
                                                );
                                                ui.selectable_value(
                                                    &mut self.symmetry,
                                                    symmetry,
                                                    label,
                                                );
                                            }
                                        }).response.accessible_name("Symmetry axis");
                                });
                            });

                        ui::section(ui, "mask_section", "Mask", true, |ui| {
                                ui.add_enabled_ui(mesh_ready, |ui| {
                                    if self.tool == SculptTool::Mask {
                                        ui.label("Mask painting active");
                                        ui::note(ui, "Paint to protect the surface; hold Ctrl to erase.");
                                    } else {
                                        ui::note(ui, "Masks protect the surface from sculpting tools.");
                                    }
                                    ui.horizontal(|ui| {
                                        let width = two_column_item_width(
                                            ui.available_width(),
                                            ui.spacing().item_spacing.x,
                                        );
                                        if Button::new("Clear", Kind::Secondary)
.show_sized(ui, width)
                                            .on_hover_text(shortcut_tooltip(
                                                ui.ctx(),
                                                &[ShortcutAction::ClearMask],
                                            ))
                                            .clicked()
                                        {
                                            self.edit_mask(false);
                                        }
                                        if Button::new("Invert", Kind::Secondary)
.show_sized(ui, width)
                                            .on_hover_text(shortcut_tooltip(
                                                ui.ctx(),
                                                &[ShortcutAction::InvertMask],
                                            ))
                                            .clicked()
                                        {
                                            self.edit_mask(true);
                                        }
                                    });
                                });
                            });

                        let mesh_heading = self.document.as_ref().map_or_else(
                            || "Mesh · none".to_owned(),
                            |document| {
                                document.mesh.as_ref().map_or_else(
                                    || "Mesh · working…".to_owned(),
                                    |mesh| {
                                        format!("Mesh · {} faces", grouped(mesh.triangles.len()))
                                    },
                                )
                            },
                        );
                        let mut remesh_requested = false;
                        ui::section(ui, "mesh_section", &mesh_heading, false, |ui| {
                                if let Some(document) = &self.document {
                                    if let Some(mesh) = &document.mesh {
                                        ui::readout(ui, &format!(
                                            "{} vertices",
                                            grouped(mesh.vertex_count())
                                        ));
                                        ui::readout(ui, &format!(
                                            "{} faces",
                                            grouped(mesh.triangles.len())
                                        ));
                                        if let Some((minimum, maximum)) =
                                            document.bounds.map(MeshBounds::min_max)
                                        {
                                            let size = maximum - minimum;
                                            ui::readout(ui, &format!(
                                                "{:.1} × {:.1} × {:.1}",
                                                size.x, size.y, size.z
                                            ));
                                        }
                                    } else {
                                        ui::note(ui, "Mesh operation in progress");
                                    }
                                } else {
                                    ui::note(ui, "Open an STL mesh to begin sculpting.");
                                }

                                ui::hairline(ui);
                                ui::field_label(ui, &format!(
                                    "Voxel resolution (default {DEFAULT_REMESH_RESOLUTION})"
                                ));
                                ui.add_enabled_ui(mesh_ready, |ui| {
                                    ui::slider(
                                        ui,
                                        "Voxel resolution",
                                        egui::Slider::new(
                                            &mut self.voxel_remesh_settings.resolution,
                                            MIN_REMESH_RESOLUTION..=MAX_REMESH_RESOLUTION,
                                        )
                                        .suffix(" cells"),
                                    );
                                });
                                if let Some((minimum, maximum)) = self
                                    .document
                                    .as_ref()
                                    .and_then(|document| document.bounds)
                                    .map(MeshBounds::min_max)
                                {
                                    let longest_axis = (maximum - minimum).max_element();
                                    let size = longest_axis
                                        / self.voxel_remesh_settings.resolution as f32;
                                    ui::readout(ui, &format!("Voxel size: {size:.6}"));
                                }
                                ui.label(RichText::new("Sub-voxel features can disappear or merge. This replaces the whole mesh.").size(11.5).color(theme::WARNING));

                                let disabled_reason = self
                                    .document
                                    .as_ref()
                                    .and_then(|document| document.remesh_disabled_reason.as_deref());
                                if let Some(reason) = disabled_reason {
                                    ui.label(RichText::new(reason).size(11.5).color(theme::ERROR));
                                }
                                let width = ui.available_width();
if Button::new("Voxel remesh", Kind::Secondary)
.enabled(mesh_ready && disabled_reason.is_none())
.show_sized(ui, width)
.clicked() {
                                    remesh_requested = true;
                                }
                            });
                        if remesh_requested {
                            self.start_voxel_remesh(ui.ctx());
                        }
                    });

                ui::hairline(ui);
                ui.with_layout(Layout::bottom_up(Align::LEFT), |ui| {
                    let mib = self.history.bytes_used() as f64 / (1024.0 * 1024.0);
                    let budget_mib = self.history.byte_budget() as f64 / (1024.0 * 1024.0);
                    ui.spacing_mut().item_spacing.y = 2.0;
                    ui::readout(ui, &format!("Undo: {mib:.1} / {budget_mib:.0} MiB"));
                    ui::note(ui, "Shift: smooth · Ctrl: invert");
                    match self.camera.mode() {
                        CameraMode::Orbit => {
                            ui::note(ui, match self.camera.rotation_mode() {
                                RotationMode::Upright => "RMB: pan · MMB: orbit · Wheel/pinch: zoom",
                                RotationMode::Free => {
                                    "RMB: pan · MMB: orbit · Ctrl+MMB: roll · Wheel/pinch: zoom"
                                }
                            });
                        }
                        CameraMode::Fly => {
                            let movement = match self.camera.fly_movement_mode() {
                                FlyMovementMode::Level => "WASD: horizontal",
                                FlyMovementMode::Free => "W/S: follow look · A/D: strafe",
                            };
                            ui::note(ui, &format!(
                                "Hold RMB: look/fly · {movement} · Shift/Space: height · Ctrl: boost · Wheel: speed"
                            ));
                        }
                    }
                });
            });
    }

    fn status_bar(&mut self, root_ui: &mut egui::Ui) {
        egui::Panel::bottom("status_bar")
            .frame(
                egui::Frame::new()
                    .fill(theme::BACKGROUND)
                    .inner_margin(egui::Margin::symmetric(10, 4)),
            )
            .show(root_ui, |ui| {
                ui.horizontal(|ui| {
                    ui.set_min_height(20.0);
                    if let Some(error) = &self.renderer_error {
                        ui::error_pill(ui, &format!("Renderer unavailable: {error}"));
                    }
                    if let Some(error) = &self.worker_error {
                        ui::error_pill(ui, error);
                    }
                    let status = if let Some(task) = &self.background_task {
                        ui.add(egui::Spinner::new().size(12.0).color(theme::TEXT_SECONDARY));
                        task.progress_text()
                    } else {
                        self.status.clone()
                    };
                    let text = |text| {
                        egui::Label::new(
                            RichText::new(text).size(11.5).color(theme::TEXT_SECONDARY),
                        )
                    };
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        if let Some(document) = &self.document {
                            ui.add(text(document.summary()).extend());
                            ui.add_space(theme::SPACING_LG);
                        }
                        ui.with_layout(Layout::left_to_right(Align::Center), |ui| {
                            ui.add(text(status).truncate());
                        });
                    });
                });
            });
    }

    /// The start card, shown in the viewport until a mesh is open.
    fn start_card(&mut self, ui: &mut egui::Ui, area: Rect, context: &egui::Context) {
        let loading = self
            .background_task
            .as_ref()
            .map(BackgroundTask::progress_text);
        let size = Vec2::new(
            456.0_f32.min(area.width() - 32.0),
            if loading.is_some() { 170.0 } else { 224.0 },
        );
        let card = Align2::CENTER_CENTER.align_size_within_rect(size, area);
        ui.scope_builder(egui::UiBuilder::new().max_rect(card), |ui| {
            ui::card_frame().show(ui, |ui| {
                ui.set_width(ui.available_width());
                ui.vertical_centered(|ui| {
                    ui::brand_mark(ui, &self.logo, Vec2::splat(48.0), 48.0);
                    ui.add_space(10.0);
                    if let Some(progress) = loading {
                        ui.label(RichText::new("Loading…").size(16.0));
                        ui.add_space(6.0);
                        ui.label(RichText::new(progress).size(12.0).color(theme::MUTED));
                        return;
                    }
                    ui.label(RichText::new("Drop an STL mesh here").size(17.0));
                    ui.add_space(4.0);
                    ui.label(
                        RichText::new(
                            "View, sculpt and export · Everything stays on this computer",
                        )
                        .size(12.0)
                        .color(theme::MUTED),
                    );
                    ui.add_space(14.0);
                    let shortcut = shortcut_hint(context, &[ShortcutAction::Open]);
                    if Button::new("Open STL…", Kind::Primary)
                        .icon(Icon::FolderOpen)
                        .shortcut(&shortcut)
                        .enabled(self.file_dialog.is_none())
                        .show(ui)
                        .clicked()
                    {
                        self.request_action(PendingAction::OpenDialog, context);
                    }
                });
            });
        });
    }

    /// The switch between the looks, in the corner of the viewport.
    fn look_bar(&mut self, context: &egui::Context, viewport: Rect) {
        egui::Area::new(egui::Id::unique("look_bar"))
            .order(egui::Order::Foreground)
            .pivot(Align2::RIGHT_BOTTOM)
            .fixed_pos(viewport.max - Vec2::splat(12.0))
            .show(context, |ui| {
                ui::overlay_frame().inner_margin(6).show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = 6.0;
                        for look in Look::ALL {
                            let tooltip = format!(
                                "{} · {}. {}",
                                look.label(),
                                look.description(),
                                shortcut_label(context, "Next look", &[ShortcutAction::NextLook])
                            );
                            if ui::look_swatch(ui, look, look == self.look, &tooltip).clicked() {
                                self.look = look;
                            }
                        }
                        ui::separator(ui);
                        // Edges are not known before the mesh has loaded completely.
                        let loading =
                            matches!(self.background_task, Some(BackgroundTask::Import { .. }));
                        if Button::new("Wireframe", Kind::Secondary)
                            .icon(Icon::Wireframe)
                            .enabled(!loading)
                            .selected(self.wireframe)
                            .show(ui)
                            .on_hover_text(shortcut_tooltip(
                                context,
                                &[ShortcutAction::ToggleWireframe],
                            ))
                            .clicked()
                        {
                            self.wireframe = !self.wireframe;
                        }
                    });
                });
            });
    }

    fn viewport(&mut self, root_ui: &mut egui::Ui, context: &egui::Context) {
        self.begin_frame_render_batch();
        egui::CentralPanel::default()
            .frame(egui::Frame::NONE.fill(theme::WELL))
            .show(root_ui, |ui| {
                let has_mesh = self
                    .document
                    .as_ref()
                    .is_some_and(|document| document.mesh.is_some());
                let rect = ui.available_rect_before_wrap();
                let response = ui.allocate_rect(rect, viewport_sense());
                if let Some(sampler) = self.stroke_sampler.as_mut() {
                    sampler.advance_to(Instant::now());
                }

                if self.document.is_none() {
                    self.start_card(ui, rect, context);
                    return;
                }

                let pointer = response
                    .hover_pos()
                    .or_else(|| context.pointer_latest_pos());
                match self.camera.mode() {
                    CameraMode::Orbit => {
                        let (pointer_delta, modifiers) =
                            context.input(|input| (input.pointer.delta(), input.modifiers));
                        let navigation = [
                            PointerButton::Secondary,
                            PointerButton::Middle,
                            PointerButton::Primary,
                        ]
                        .into_iter()
                        .find(|&button| response.dragged_by(button))
                        .and_then(|button| navigation_action(button, modifiers, self.work_mode));
                        match navigation {
                            Some(NavigationAction::Pan) => {
                                self.camera.pan(pointer_delta, rect.height());
                            }
                            Some(NavigationAction::Orbit) => self.camera.orbit(pointer_delta),
                            Some(NavigationAction::Roll) => match self.camera.rotation_mode() {
                                RotationMode::Upright => self.camera.orbit(pointer_delta),
                                RotationMode::Free => self.camera.roll(pointer_delta),
                            },
                            None => {}
                        }
                        if response.hovered() {
                            // egui reports touchpad pinches and Ctrl/Cmd + wheel as a zoom
                            // instead of a scroll. Windows sends pinches as Ctrl + wheel.
                            let (scroll, zoom) = context
                                .input(|input| (input.smooth_scroll_delta.y, input.zoom_delta()));
                            if scroll != 0.0 {
                                self.camera.zoom(scroll);
                            }
                            if zoom != 1.0 {
                                self.camera.zoom_by(zoom);
                            }
                        }
                    }
                    CameraMode::Fly => {
                        let (focused, secondary_pressed) = context.input(|input| {
                            (
                                input.focused,
                                input.pointer.button_pressed(PointerButton::Secondary),
                            )
                        });
                        if secondary_pressed
                            && fly_capture_eligible(FlyCaptureEligibility {
                                mode: self.camera.mode(),
                                viewport_hovered: response.hovered(),
                                focused,
                                has_mesh,
                                stroke_active: self.sculpt.is_stroking(),
                                mesh_job_active: self.background_task.is_some(),
                                modal_active: self.pending_action.is_some()
                                    || self.file_dialog.is_some()
                                    || self.error.is_some(),
                            })
                        {
                            self.capture_fly(context);
                        }
                        if self.fly_captured {
                            let (look_delta, movement, wheel_points, delta_seconds) = context
                                .input(|input| {
                                    let keys = FlyKeyState {
                                        w: input.key_down(Key::W),
                                        s: input.key_down(Key::S),
                                        a: input.key_down(Key::A),
                                        d: input.key_down(Key::D),
                                        shift: input.modifiers.shift,
                                        space: input.key_down(Key::Space),
                                        ctrl: input.modifiers.ctrl,
                                    };
                                    (
                                        fly_look_delta(
                                            input.pointer.motion(),
                                            input.pointer.delta(),
                                            input.pixels_per_point(),
                                        ),
                                        fly_movement(keys),
                                        fly_wheel_points(&input.events, rect.height()),
                                        input.stable_dt,
                                    )
                                });
                            self.camera.fly_look(look_delta);
                            self.camera.fly_move(movement, delta_seconds);
                            if wheel_points != 0.0 {
                                self.camera.adjust_fly_speed(wheel_points);
                            }
                        }
                    }
                }

                let Some(camera_frame) = self.camera.frame(rect) else {
                    return;
                };
                let modifiers = context.input(|input| input.modifiers);
                let editing = self.work_mode == WorkMode::Edit;
                let cursor = (editing && !self.fly_captured)
                    .then_some(pointer)
                    .flatten()
                    .filter(|position| rect.contains(*position))
                    .map(|position| {
                        let mut cursor = BrushCursor::new(position, self.brush_radius_points);
                        cursor.active = self.sculpt.is_stroking();
                        cursor.color = brush_cursor_color(self.tool, self.brush_invert, modifiers);
                        cursor
                    });
                if let Some(renderer) = &self.renderer {
                    renderer.update_view(camera_frame, self.look);
                    renderer.paint(ui, rect, self.look, cursor, self.wireframe);
                } else {
                    ui.painter()
                        .rect_filled(rect, 0.0, self.look.style().background);
                }
                self.look_bar(context, rect);

                let mut quick_controls_rect = Rect::NOTHING;
                if self.show_quick_controls {
                    let mode = self.camera.mode();
                    let (sculpt_controls, view_controls) = quick_controls_copy(
                        self.work_mode,
                        mode,
                        self.camera.rotation_mode(),
                        self.camera.fly_movement_mode(),
                    );
                    let view_label = match mode {
                        CameraMode::Orbit => "Orbit",
                        CameraMode::Fly => "Fly",
                    };
                    // Both side gaps, and the margin and border of the overlay itself.
                    let widest = if editing || mode == CameraMode::Fly {
                        698.0
                    } else {
                        360.0
                    };
                    let overlay_width = (rect.width() - 24.0 - 22.0).clamp(218.0, widest);
                    let mut dismiss = false;
                    quick_controls_rect =
                        egui::Area::new(egui::Id::unique("quick_controls_overlay"))
                            .order(egui::Order::Foreground)
                            .fixed_pos(rect.min + Vec2::splat(12.0))
                            .constrain_to(rect)
                            .default_width(overlay_width)
                            .show(context, |ui| {
                                ui::overlay_frame().show(ui, |ui| {
                                    ui.set_width(overlay_width);
                                    ui.spacing_mut().item_spacing.y = 4.0;
                                    ui.spacing_mut().interact_size.y = 16.0;
                                    ui.horizontal(|ui| {
                                        ui::section_label(ui, "Controls");
                                        ui.with_layout(
                                            Layout::right_to_left(Align::Center),
                                            |ui| {
                                                dismiss = ui::icon_button(
                                                    ui,
                                                    Icon::Close,
                                                    "Hide controls",
                                                    true,
                                                    "Hide controls",
                                                )
                                                .clicked();
                                            },
                                        );
                                    });
                                    let rows = sculpt_controls
                                        .map(|controls| ("Sculpt", controls))
                                        .into_iter()
                                        .chain([(view_label, view_controls)]);
                                    for (label, controls) in rows {
                                        ui.horizontal_wrapped(|ui| {
                                            ui.label(RichText::new(label).size(11.5));
                                            ui::field_label(ui, controls);
                                        });
                                    }
                                });
                            })
                            .response
                            .rect;
                    if dismiss {
                        self.show_quick_controls = false;
                    }
                }

                let tool_text =
                    editing.then(|| active_tool_text(self.tool, self.brush_invert, modifiers));
                let speed = self.camera.fly_speed();
                let badge = match self.camera.mode() {
                    CameraMode::Orbit => tool_text,
                    CameraMode::Fly if self.fly_captured => Some(format!(
                        "Fly · active · {speed:.3} radii/s · Esc to release"
                    )),
                    CameraMode::Fly => Some(
                        ["Fly · hold RMB".to_owned(), format!("{speed:.3} radii/s")]
                            .into_iter()
                            .chain(tool_text)
                            .collect::<Vec<_>>()
                            .join(" · "),
                    ),
                };
                if let Some(badge) = badge {
                    let color = if self.fly_captured {
                        theme::WARNING
                    } else if editing {
                        brush_cursor_color(self.tool, self.brush_invert, modifiers)
                    } else {
                        theme::TEXT_SECONDARY
                    };
                    ui::overlay_chip(
                        ui.painter(),
                        rect.right_top() + Vec2::new(-12.0, 12.0),
                        badge,
                        color,
                        quick_controls_rect,
                    );
                }

                let (primary_press, primary_down, primary_released) = context.input(|input| {
                    let primary_press = input.events.iter().find_map(|event| match event {
                        egui::Event::PointerButton {
                            pos,
                            button: PointerButton::Primary,
                            pressed: true,
                            modifiers,
                        } => Some((*pos, *modifiers)),
                        _ => None,
                    });
                    (
                        primary_press,
                        input.pointer.button_down(PointerButton::Primary),
                        input.pointer.button_released(PointerButton::Primary),
                    )
                });
                let viewport_primary_press = primary_press.filter(|(position, _modifiers)| {
                    response.interact_rect.contains(*position)
                        && context.layer_id_at(*position) == Some(response.layer_id)
                });
                if editing
                    && sculpting_allowed(self.fly_captured)
                    && self.background_task.is_none()
                    && self.file_dialog.is_none()
                    && !self.sculpt.is_stroking()
                    && let Some((position, modifiers)) = viewport_primary_press
                    && let Some(hit) = self.hit_at(position, camera_frame)
                    && let Some(document) = self.document.as_ref()
                    && let Some(mesh) = document.mesh.as_ref()
                {
                    self.sculpt.begin_stroke(mesh);
                    self.dab_spread = 1.0;
                    let sculpt_input = self.sculpt_input(camera_frame);
                    self.stroke_sampler = Some(StrokeSampler::begin(
                        position,
                        MOUSE_PRESSURE,
                        modifiers,
                        self.brush_spacing(),
                        sculpt_input,
                        Instant::now(),
                    ));
                    if self.tool == SculptTool::Grab {
                        self.anchor_grab(sculpt_input, hit, modifiers);
                    }
                    if effective_tool(self.tool, modifiers) != SculptTool::Grab {
                        let initial_dab = self
                            .stroke_sampler
                            .as_mut()
                            .and_then(StrokeSampler::take_initial_dab);
                        if let Some(initial_dab) = initial_dab {
                            self.apply_pointer_sample(
                                initial_dab.context,
                                PointerDab {
                                    position: initial_dab.position,
                                    pressure: initial_dab.pressure,
                                    modifiers: initial_dab.modifiers,
                                    hit: Some(hit),
                                    kind: DabKind::Spatial,
                                    spacing: DAB_SPACING,
                                },
                            );
                        }
                    }
                }

                if sculpting_allowed(self.fly_captured) && self.sculpt.is_stroking() {
                    let modifiers = context.input(|input| input.modifiers);
                    let sculpt_input = self.sculpt_input(camera_frame);
                    let brush_spacing = self.brush_spacing();
                    let effective_tool = effective_tool(sculpt_input.tool, modifiers);
                    if (primary_down || primary_released)
                        && let Some(position) = pointer
                    {
                        if effective_tool == SculptTool::Grab {
                            let delta = self
                                .stroke_sampler
                                .as_mut()
                                .and_then(|sampler| {
                                    sampler.consume_grab_delta(position, MOUSE_PRESSURE)
                                })
                                .unwrap_or(Vec2::ZERO);
                            if delta.length_sq() > f32::EPSILON {
                                if let Some(transform) = self.grab_transform {
                                    let changed = self.document.as_mut().is_some_and(|document| {
                                        document.mesh.as_mut().is_some_and(|mesh| {
                                            self.sculpt.apply_grab_delta(
                                                mesh,
                                                transform.world_delta(delta),
                                            )
                                        })
                                    });
                                    self.consume_sculpt_step(changed, true);
                                }
                                if let Some(sampler) = self.stroke_sampler.as_mut() {
                                    sampler.record_spatial_dab();
                                }
                            }
                        } else if let Some(sampler) = self.stroke_sampler.as_mut() {
                            sampler.enqueue_pointer(
                                position,
                                MOUSE_PRESSURE,
                                modifiers,
                                brush_spacing,
                                sculpt_input,
                            );
                        }
                    }
                    if primary_released && let Some(sampler) = self.stroke_sampler.as_mut() {
                        sampler.release();
                    }

                    self.apply_spatial_dabs();
                    if effective_tool != SculptTool::Grab {
                        self.apply_airbrush_dab();
                    }

                    let finished = self.stroke_sampler.as_ref().is_some_and(|sampler| {
                        sampler.is_released() && !sampler.has_pending_path()
                    }) && self.sculpt.waiting_tool().is_none();
                    if finished {
                        self.finish_pointer_stroke();
                    }
                }
            });
        self.flush_frame_render_batch(context);
    }

    fn hit_at(&self, pointer: Pos2, camera: CameraFrame) -> Option<RayHit> {
        let ray = camera.screen_ray(pointer)?;
        self.document
            .as_ref()?
            .mesh
            .as_ref()?
            .raycast(ray.origin, ray.direction)
    }

    fn sculpt_input(&self, camera: CameraFrame) -> SculptInput {
        SculptInput {
            camera,
            tool: self.tool,
            radius_points: self.brush_radius_points,
        }
    }

    fn brush_settings(&self, tool: SculptTool, radius: f32) -> BrushSettings {
        let ToolSettings {
            strength,
            hardness,
            behavior,
        } = self.tool_settings[tool];
        BrushSettings {
            radius,
            strength,
            hardness,
            invert: self.brush_invert,
            symmetry: self.symmetry,
            accumulation: behavior.accumulation,
            add_detail: self.add_detail,
        }
    }

    fn brush_spacing(&self) -> f32 {
        (self.brush_radius_points * DAB_SPACING).max(1.0)
    }

    fn anchor_grab(&mut self, input: SculptInput, hit: RayHit, modifiers: Modifiers) {
        let units_per_point = input.camera.world_units_per_point_at(hit.position);
        let settings = self.brush_settings(SculptTool::Grab, input.radius_points * units_per_point);
        let sample = BrushSample::from_hit(&hit, MOUSE_PRESSURE, modifiers.ctrl, DAB_SPACING);
        let anchored = self
            .document
            .as_mut()
            .and_then(|document| document.mesh.as_mut())
            .is_some_and(|mesh| self.sculpt.anchor_grab(mesh, &settings, sample));
        if anchored {
            self.grab_transform = Some(GrabTransform {
                right: input.camera.right(),
                up: input.camera.up(),
                units_per_point,
            });
        }
    }

    fn apply_spatial_dabs(&mut self) {
        let started = Instant::now();
        let mut processed = 0;
        let mut late = false;
        while processed < MAX_DABS_PER_FRAME {
            if let Some(tool) = self.sculpt.waiting_tool() {
                let mesh = self
                    .document
                    .as_mut()
                    .and_then(|document| document.mesh.as_mut());
                let changed = mesh.is_some_and(|mesh| self.sculpt.apply_waiting_dab(mesh));
                self.consume_sculpt_step(changed, tool != SculptTool::Mask);
            } else {
                let spread = self.dab_spread;
                let dab = self
                    .stroke_sampler
                    .as_mut()
                    .and_then(|sampler| sampler.next_spatial_dab(spread));
                let Some(dab) = dab else {
                    break;
                };
                self.apply_pointer_sample(
                    dab.context,
                    PointerDab {
                        position: dab.position,
                        pressure: dab.pressure,
                        modifiers: dab.modifiers,
                        hit: None,
                        kind: DabKind::Spatial,
                        spacing: dab.spacing / dab.context.radius_points,
                    },
                );
            }
            processed += 1;
            if started.elapsed() >= SCULPT_FRAME_BUDGET {
                late = true;
                break;
            }
        }
        let Some(sampler) = self.stroke_sampler.as_mut() else {
            return;
        };
        if processed != 0 {
            sampler.record_spatial_dab();
        }
        // Dabs that cannot keep up with the pointer get further apart, but have more effect each.
        let is_behind = sampler.has_pending_path() || self.sculpt.waiting_tool().is_some();
        self.dab_spread = if late && is_behind {
            (self.dab_spread * 1.25).min(MAX_DAB_SPREAD)
        } else {
            (self.dab_spread / 1.05).max(1.0)
        };
    }

    fn apply_airbrush_dab(&mut self) {
        let interval = self.airbrush_interval();
        let dab = self.stroke_sampler.as_ref().and_then(|sampler| {
            let pointer = sampler.pointer();
            let tool = effective_tool(pointer.context.tool, pointer.modifiers);
            (timed_dabs_enabled(
                self.tool_settings[tool].behavior,
                tool,
                sampler.is_released(),
            ) && sampler.airbrush_due(interval))
            .then_some(pointer)
        });
        let Some(dab) = dab else {
            return;
        };
        self.apply_pointer_sample(
            dab.context,
            PointerDab {
                position: dab.position,
                pressure: dab.pressure,
                modifiers: dab.modifiers,
                hit: None,
                kind: DabKind::Timed,
                spacing: DAB_SPACING,
            },
        );
        if let Some(sampler) = self.stroke_sampler.as_mut() {
            sampler.record_airbrush_dab();
        }
    }

    fn airbrush_interval(&self) -> Duration {
        Duration::from_secs_f32(
            self.airbrush_dabs_per_second
                .clamp(MIN_AIRBRUSH_DABS_PER_SECOND, MAX_AIRBRUSH_DABS_PER_SECOND)
                .recip(),
        )
    }

    fn finish_pointer_stroke(&mut self) {
        let outcome = self
            .document
            .as_mut()
            .and_then(|document| document.mesh.as_mut())
            .map(|mesh| self.sculpt.end_stroke(mesh))
            .unwrap_or_default();
        let updated_vertices = self.sculpt.take_updated_vertices();
        self.queue_frame_render_update(updated_vertices);
        let warning = outcome.warning;
        let history_entry = (!outcome.edit.is_empty()).then_some(HistoryEntry::Local(outcome.edit));
        if let Some(history_entry) = history_entry {
            let history_saved = self.history.record(history_entry);
            let base_status = if history_saved {
                format!("{} stroke", self.tool.label())
            } else {
                format!("{} stroke (undo memory limit reached)", self.tool.label())
            };
            self.status = match warning {
                Some(warning) => format!("{base_status} · {warning}"),
                None => base_status,
            };
        } else if let Some(warning) = warning {
            self.status = warning.to_owned();
        }
        if self
            .document
            .as_ref()
            .is_some_and(|document| document.bounds.is_some_and(|bounds| !bounds.exact))
        {
            self.refresh_document_bounds();
        }
        self.stroke_sampler = None;
        self.grab_transform = None;
    }

    fn apply_pointer_sample(&mut self, input: SculptInput, dab: PointerDab) {
        let Some(hit) = dab.hit.or_else(|| self.hit_at(dab.position, input.camera)) else {
            return;
        };
        let units_per_point = input.camera.world_units_per_point_at(hit.position);
        let effective_tool = effective_tool(input.tool, dab.modifiers);
        let settings = self.brush_settings(effective_tool, input.radius_points * units_per_point);
        let sample = BrushSample::from_hit(&hit, dab.pressure, dab.modifiers.ctrl, dab.spacing);

        let changed = self.document.as_mut().is_some_and(|document| {
            document.mesh.as_mut().is_some_and(|mesh| {
                self.sculpt
                    .apply_sample(mesh, effective_tool, &settings, sample, dab.kind)
            })
        });
        self.consume_sculpt_step(changed, effective_tool != SculptTool::Mask);
    }

    fn consume_sculpt_step(&mut self, changed: bool, geometry_changed: bool) {
        let committed = self.sculpt.take_sample_committed();
        let updated_vertices = self.sculpt.take_updated_vertices();
        // STL cannot store masks, so painting one leaves nothing to export.
        if committed
            && geometry_changed
            && let Some(document) = self.document.as_mut()
        {
            document.dirty = true;
        }
        if changed {
            if geometry_changed {
                self.update_document_bounds(&updated_vertices);
            }
            self.queue_frame_render_update(updated_vertices);
        }
    }

    fn unsaved_prompt(&mut self, context: &egui::Context) {
        let Some(pending) = self.pending_action.clone() else {
            return;
        };
        let response = ui::modal(
            context,
            "Unsaved sculpt",
            440.0,
            &[
                ("Cancel", Kind::Secondary),
                ("Discard changes", Kind::Danger),
                ("Export as…", Kind::Primary),
            ],
            |ui| {
                ui.label("The current sculpt has changes that have not been exported.");
                ui.label("Export it before continuing?");
            },
        );
        match response.clicked {
            Some(2) => {
                if self.export_as(Some(pending), context) {
                    self.pending_action = None;
                }
            }
            Some(1) => {
                self.pending_action = None;
                self.perform_action(pending, context);
            }
            Some(_) => self.pending_action = None,
            None if response.dismissed => self.pending_action = None,
            None => {}
        }
    }

    fn error_prompt(&mut self, context: &egui::Context) {
        let Some(message) = self.error.clone() else {
            return;
        };
        let response = ui::modal(
            context,
            "SculptLite error",
            440.0,
            &[("Close", Kind::Primary)],
            |ui| {
                ui.label(message);
            },
        );
        if response.clicked.is_some() || response.dismissed {
            self.error = None;
        }
    }

    fn file_dialog_prompt(&self, context: &egui::Context) {
        let (heading, message) = match self.file_dialog.as_ref() {
            Some(FileDialogTask::Import { .. }) => {
                ("Open STL", "Choose an STL in the file dialog.")
            }
            Some(FileDialogTask::Export { .. }) => {
                ("Export STL As", "Choose a destination in the file dialog.")
            }
            None => return,
        };
        ui::waiting_modal(context, heading, message);
    }
}

impl eframe::App for SculptLiteApp {
    // Runs even while the desktop does not draw the window, when `ui` does not. Closing has to be
    // decided here, or the window would close without asking about unsaved changes.
    fn logic(&mut self, context: &egui::Context, _frame: &mut eframe::Frame) {
        self.poll_file_dialog(context);
        self.poll_background_task(context);
        self.enforce_fly_release(context);
        if context.input(|input| input.viewport().close_requested()) && !self.allow_close {
            if self.file_dialog.is_some() {
                context.send_viewport_cmd(egui::ViewportCommand::CancelClose);
                self.status = "Finish or cancel the file dialog before closing".to_owned();
            } else if self
                .background_task
                .as_ref()
                .is_some_and(BackgroundTask::owns_mesh)
            {
                context.send_viewport_cmd(egui::ViewportCommand::CancelClose);
                self.status = "Wait for the current mesh operation before closing".to_owned();
            } else if self
                .document
                .as_ref()
                .is_some_and(|document| document.dirty)
            {
                context.send_viewport_cmd(egui::ViewportCommand::CancelClose);
                if self.pending_action.is_none() {
                    self.pending_action = Some(PendingAction::Close);
                }
            }
        }
    }

    fn ui(&mut self, root_ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let context = root_ui.ctx().clone();
        let (dropped_any, dropped_stl) = context.input(|input| {
            let files = &input.raw.dropped_files;
            let stl = files
                .iter()
                .map(|file| file.path().to_path_buf())
                .find(|path| {
                    path.extension()
                        .and_then(|extension| extension.to_str())
                        .is_some_and(|extension| extension.eq_ignore_ascii_case("stl"))
                });
            (!files.is_empty(), stl)
        });
        if let Some(path) = dropped_stl {
            self.request_action(PendingAction::Import(path), &context);
        } else if dropped_any {
            self.status = "Only STL files can be opened".to_owned();
        }

        self.handle_shortcuts(&context);
        let title = self.document.as_ref().map_or_else(
            || "SculptLite".to_owned(),
            |document| {
                let name = document
                    .source_path
                    .file_name()
                    .and_then(|name| name.to_str())
                    .unwrap_or("Untitled STL");
                format!(
                    "SculptLite — {name}{}",
                    if document.dirty { " *" } else { "" }
                )
            },
        );
        if title != self.window_title {
            context.send_viewport_cmd(egui::ViewportCommand::Title(title.clone()));
            self.window_title = title;
        }

        self.top_bar(root_ui, &context);
        self.status_bar(root_ui);
        if self.work_mode == WorkMode::Edit {
            self.tool_panel(root_ui);
        }
        self.viewport(root_ui, &context);
        if self.file_dialog.is_some() {
            self.file_dialog_prompt(&context);
        } else if self.error.is_some() {
            self.error_prompt(&context);
        } else {
            self.unsaved_prompt(&context);
        }
        ui::drop_overlay(&context, "Drop an STL to open");

        if let Some(sampler) = &self.stroke_sampler {
            if sampler.has_pending_path() || self.sculpt.waiting_tool().is_some() {
                context.request_repaint();
            } else {
                let pointer = sampler.pointer();
                let tool = effective_tool(pointer.context.tool, pointer.modifiers);
                let behavior = self.tool_settings[tool].behavior;
                if timed_dabs_enabled(behavior, tool, sampler.is_released()) {
                    context.request_repaint_after(sampler.airbrush_wait(self.airbrush_interval()));
                }
            }
        }
        if self.background_task.is_some() {
            context.request_repaint_after(Duration::from_millis(100));
        }
        if self.file_dialog.is_some() {
            context.request_repaint_after(Duration::from_millis(100));
        }
        if self.fly_captured {
            context.request_repaint();
        }
    }
}

fn panic_message(payload: Box<dyn std::any::Any + Send>) -> String {
    if let Some(message) = payload.downcast_ref::<&str>() {
        (*message).to_owned()
    } else if let Some(message) = payload.downcast_ref::<String>() {
        message.clone()
    } else {
        "mesh operation panicked".to_owned()
    }
}

fn grouped(value: usize) -> String {
    let digits = value.to_string();
    let mut output = String::with_capacity(digits.len() + digits.len() / 3);
    for (index, character) in digits.chars().enumerate() {
        if index > 0 && (digits.len() - index).is_multiple_of(3) {
            output.push(',');
        }
        output.push(character);
    }
    output
}

fn two_column_item_width(available_width: f32, item_spacing: f32) -> f32 {
    ((available_width - item_spacing) / 2.0).max(1.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn closed_tetrahedron(scale: f32) -> Mesh {
        Mesh::new(
            vec![
                Vec3::new(1.0, 1.0, 1.0) * scale,
                Vec3::new(-1.0, -1.0, 1.0) * scale,
                Vec3::new(-1.0, 1.0, -1.0) * scale,
                Vec3::new(1.0, -1.0, -1.0) * scale,
            ],
            vec![[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]],
        )
        .unwrap()
    }

    #[test]
    fn voxel_worker_failure_returns_the_exact_original() {
        let worker = BackgroundWorker::start(egui::Context::default(), None).unwrap();
        let source = Mesh::new(vec![Vec3::ZERO, Vec3::X, Vec3::Y], vec![[0, 1, 2]]).unwrap();
        let expected = MeshSnapshot::capture(&source);
        worker
            .sender
            .send(WorkerJob::VoxelRemesh {
                mesh: Box::new(source),
                settings: VoxelRemeshSettings { resolution: 32 },
            })
            .unwrap();

        let result = worker
            .receiver
            .recv_timeout(Duration::from_secs(5))
            .unwrap();
        let WorkerResult::VoxelRemesh { original, result } = result else {
            panic!("remesh result expected");
        };
        assert!(result.is_err());
        assert_eq!(MeshSnapshot::capture(&original), expected);
    }

    #[test]
    fn snapshot_restore_worker_prepares_an_exact_transaction() {
        let worker = BackgroundWorker::start(egui::Context::default(), None).unwrap();
        let mut current = closed_tetrahedron(1.0);
        current.mask = vec![0.0, 0.25, 0.5, 1.0];
        let current_snapshot = MeshSnapshot::capture(&current);
        let mut target = closed_tetrahedron(2.0);
        target.mask = vec![1.0, 0.5, 0.25, 0.0];
        let target_snapshot = Arc::new(MeshSnapshot::capture(&target));
        worker
            .sender
            .send(WorkerJob::RestoreSnapshot {
                mesh: Box::new(current),
                target: Arc::clone(&target_snapshot),
            })
            .unwrap();

        let result = worker
            .receiver
            .recv_timeout(Duration::from_secs(5))
            .unwrap();
        let WorkerResult::RestoreSnapshot { original, result } = result else {
            panic!("restore result expected");
        };
        assert_eq!(MeshSnapshot::capture(&original), current_snapshot);
        let RestoredMesh { inverse, prepared } = *result.ok().unwrap();
        assert_eq!(inverse.as_ref(), &current_snapshot);
        assert!(prepared.upload.is_none());
        assert!(prepared.remesh_disabled_reason.is_none());
        assert_eq!(MeshSnapshot::capture(&prepared.mesh), *target_snapshot);
    }

    #[test]
    fn grouped_formats_face_counts() {
        assert_eq!(grouped(0), "0");
        assert_eq!(grouped(999), "999");
        assert_eq!(grouped(1_000), "1,000");
        assert_eq!(grouped(1_234_567), "1,234,567");
    }

    #[test]
    fn two_column_row_does_not_grow_its_panel_across_frames() {
        let context = egui::Context::default();

        for frame in 0..16 {
            let input = egui::RawInput {
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(1_280.0, 800.0))),
                time: Some(f64::from(frame) / 60.0),
                ..Default::default()
            };
            let mut panel_width = 0.0;
            context
                .run_ui(input, |root_ui| {
                    let panel = egui::Panel::left("tools")
                        .resizable(false)
                        .default_size(240.0)
                        .show(root_ui, |ui| {
                            egui::ScrollArea::vertical()
                                .auto_shrink([false, false])
                                .show(ui, |ui| {
                                    egui::CollapsingHeader::new("Mask").default_open(true).show(
                                        ui,
                                        |ui| {
                                            ui.horizontal(|ui| {
                                                let width = two_column_item_width(
                                                    ui.available_width(),
                                                    ui.spacing().item_spacing.x,
                                                );
                                                ui.add_sized(
                                                    [width, 26.0],
                                                    egui::Button::new("Clear"),
                                                );
                                                ui.add_sized(
                                                    [width, 26.0],
                                                    egui::Button::new("Invert"),
                                                );
                                            });
                                        },
                                    );
                                });
                        });
                    panel_width = panel.response.rect.width();
                    egui::CentralPanel::default().show(root_ui, |_| {});
                })
                .textures_delta
                .clear();

            assert_eq!(panel_width, 240.0, "panel grew on frame {frame}");
        }
    }

    #[test]
    fn left_drag_orbits_only_while_viewing() {
        for mode in [WorkMode::View, WorkMode::Edit] {
            for (button, modifiers, action) in [
                (
                    PointerButton::Secondary,
                    Modifiers::NONE,
                    NavigationAction::Pan,
                ),
                (
                    PointerButton::Middle,
                    Modifiers::NONE,
                    NavigationAction::Orbit,
                ),
                (
                    PointerButton::Middle,
                    Modifiers::CTRL,
                    NavigationAction::Roll,
                ),
            ] {
                assert_eq!(navigation_action(button, modifiers, mode), Some(action));
            }
        }
        let left = |mode| navigation_action(PointerButton::Primary, Modifiers::NONE, mode);
        assert_eq!(left(WorkMode::View), Some(NavigationAction::Orbit));
        assert_eq!(left(WorkMode::Edit), None);
    }

    #[test]
    fn quick_controls_copy_matches_the_active_mode() {
        let copy = |work_mode, mode, rotation, movement| {
            quick_controls_copy(work_mode, mode, rotation, movement)
        };
        let (level, free) = (FlyMovementMode::Level, FlyMovementMode::Free);
        let (sculpt, view) = copy(
            WorkMode::View,
            CameraMode::Orbit,
            RotationMode::Upright,
            level,
        );
        assert_eq!(sculpt, None);
        assert!(view.contains("LMB drag orbit") && !view.contains("roll"));
        let (sculpt, view) = copy(WorkMode::Edit, CameraMode::Orbit, RotationMode::Free, level);
        assert!(sculpt.unwrap().contains("LMB drag"));
        assert!(view.contains("MMB drag orbit") && view.contains("Ctrl+MMB drag roll"));
        let (_, view) = copy(
            WorkMode::Edit,
            CameraMode::Fly,
            RotationMode::Upright,
            level,
        );
        assert!(view.contains("Hold RMB") && view.contains("WASD horizontal"));
        let (_, view) = copy(WorkMode::View, CameraMode::Fly, RotationMode::Upright, free);
        assert!(view.contains("W/S follow look") && view.contains("A/D strafe"));
    }

    #[test]
    fn fly_key_mapping_uses_expected_signed_axes() {
        assert_eq!(
            fly_movement(FlyKeyState {
                w: true,
                a: true,
                space: true,
                ..FlyKeyState::default()
            }),
            FlyMovement {
                forward: 1.0,
                right: -1.0,
                up: 1.0,
                ..FlyMovement::default()
            }
        );
        assert_eq!(
            fly_movement(FlyKeyState {
                shift: true,
                ..FlyKeyState::default()
            }),
            FlyMovement {
                up: -1.0,
                ..FlyMovement::default()
            }
        );
        assert_eq!(
            fly_movement(FlyKeyState {
                w: true,
                s: true,
                a: true,
                d: true,
                shift: true,
                space: true,
                ctrl: false,
            }),
            FlyMovement::default()
        );
        assert!(
            fly_movement(FlyKeyState {
                ctrl: true,
                ..FlyKeyState::default()
            })
            .boost
        );
    }

    #[test]
    fn fly_wheel_units_convert_to_points_and_clamp_spikes() {
        assert_eq!(
            wheel_delta_points(egui::MouseWheelUnit::Point, 3.5, 600.0),
            3.5
        );
        assert_eq!(
            wheel_delta_points(egui::MouseWheelUnit::Line, 2.0, 600.0),
            80.0
        );
        assert_eq!(
            wheel_delta_points(egui::MouseWheelUnit::Page, -0.5, 600.0),
            -300.0
        );
        let events = [egui::Event::MouseWheel {
            unit: egui::MouseWheelUnit::Page,
            delta: Vec2::new(0.0, 20.0),
            phase: egui::TouchPhase::Move,
            source: egui::MouseWheelSource::Unknown,
            modifiers: Modifiers::NONE,
        }];
        assert_eq!(fly_wheel_points(&events, 600.0), MAX_FLY_WHEEL_POINTS);
    }

    #[test]
    fn fly_look_prefers_raw_motion_with_pointer_fallback() {
        assert_eq!(
            fly_look_delta(Some(Vec2::new(8.0, 4.0)), Vec2::new(1.0, 2.0), 2.0),
            Vec2::new(4.0, 2.0)
        );
        assert_eq!(
            fly_look_delta(None, Vec2::new(1.0, 2.0), 2.0),
            Vec2::new(1.0, 2.0)
        );
    }

    #[test]
    fn fly_capture_eligibility_rejects_strokes_mesh_jobs_and_modals() {
        let ready = FlyCaptureEligibility {
            mode: CameraMode::Fly,
            viewport_hovered: true,
            focused: true,
            has_mesh: true,
            stroke_active: false,
            mesh_job_active: false,
            modal_active: false,
        };
        assert!(fly_capture_eligible(ready));
        assert!(!fly_capture_eligible(FlyCaptureEligibility {
            stroke_active: true,
            ..ready
        }));
        assert!(!fly_capture_eligible(FlyCaptureEligibility {
            mesh_job_active: true,
            ..ready
        }));
        assert!(!fly_capture_eligible(FlyCaptureEligibility {
            modal_active: true,
            ..ready
        }));
        assert!(!fly_capture_eligible(FlyCaptureEligibility {
            viewport_hovered: false,
            ..ready
        }));
        assert!(!fly_capture_eligible(FlyCaptureEligibility {
            mode: CameraMode::Orbit,
            ..ready
        }));
    }

    #[test]
    fn active_flight_suppresses_shortcuts_and_releases_on_escape_or_focus_loss() {
        assert!(fly_shortcuts_suppressed(CameraMode::Fly, true, true));
        assert!(fly_shortcuts_suppressed(CameraMode::Fly, false, true));
        assert!(!fly_shortcuts_suppressed(CameraMode::Orbit, false, true));
        assert!(fly_capture_should_release(true, true, true, true, true));
        assert!(fly_capture_should_release(true, true, false, false, true));
        assert!(fly_capture_should_release(true, false, false, true, true));
        assert!(fly_capture_should_release(true, true, false, true, false));
        assert!(!fly_capture_should_release(true, true, false, true, true));
    }

    #[test]
    fn releasing_flight_restores_existing_sculpt_interactions() {
        assert!(!sculpting_allowed(true));
        assert!(sculpting_allowed(false));
        assert_eq!(
            effective_tool(SculptTool::Draw, Modifiers::NONE),
            SculptTool::Draw
        );
        assert_eq!(
            effective_tool(SculptTool::Grab, Modifiers::NONE),
            SculptTool::Grab
        );
        assert_eq!(
            effective_tool(SculptTool::Draw, Modifiers::SHIFT),
            SculptTool::Smooth
        );
        assert_eq!(
            active_tool_text(SculptTool::Draw, false, Modifiers::CTRL),
            "Draw · inverted"
        );
    }

    #[test]
    fn active_tool_feedback_explains_temporary_modifiers() {
        assert_eq!(
            active_tool_text(SculptTool::Clay, false, Modifiers::NONE),
            "Clay"
        );
        assert_eq!(
            active_tool_text(SculptTool::Clay, false, Modifiers::SHIFT),
            "Smooth · temporary"
        );
        assert_eq!(
            active_tool_text(SculptTool::Clay, false, Modifiers::CTRL),
            "Clay · inverted"
        );
        assert_eq!(
            active_tool_text(
                SculptTool::Clay,
                false,
                Modifiers::SHIFT.plus(Modifiers::CTRL)
            ),
            "Smooth · temporary"
        );
        assert_eq!(
            active_tool_text(SculptTool::Mask, false, Modifiers::SHIFT),
            "Mask"
        );
        assert_eq!(
            active_tool_text(SculptTool::Clay, true, Modifiers::NONE),
            "Clay · inverted"
        );
        assert_eq!(
            active_tool_text(SculptTool::Clay, true, Modifiers::CTRL),
            "Clay"
        );
    }

    #[test]
    fn stroke_application_cycles_through_what_the_tool_supports() {
        let cycle = |tool: SculptTool| {
            let first = AllToolSettings::default()[tool].behavior;
            let second = first.next(tool);
            [first, second, second.next(tool)]
        };
        assert_eq!(
            cycle(SculptTool::Draw),
            [
                StrokeBehavior::CAPPED,
                StrokeBehavior::ACCUMULATE,
                StrokeBehavior::AIRBRUSH
            ]
        );
        assert_eq!(
            cycle(SculptTool::Smooth),
            [
                StrokeBehavior::ACCUMULATE,
                StrokeBehavior::AIRBRUSH,
                StrokeBehavior::ACCUMULATE
            ]
        );
    }

    #[test]
    fn every_tool_has_its_own_settings() {
        let mut settings = AllToolSettings::default();
        for tool in SculptTool::ALL {
            assert_eq!(settings[tool].strength, tool.default_strength());
            assert_eq!(settings[tool].hardness, tool.default_hardness());
        }
        settings[SculptTool::Draw].strength = 0.9;
        assert_eq!(settings[SculptTool::Draw].strength, 0.9);
        assert_eq!(
            settings[SculptTool::Clay].strength,
            SculptTool::Clay.default_strength()
        );
    }

    #[test]
    fn only_active_airbrush_strokes_schedule_timed_dabs() {
        assert!(!timed_dabs_enabled(
            StrokeBehavior::CAPPED,
            SculptTool::Draw,
            false
        ));
        assert!(!timed_dabs_enabled(
            StrokeBehavior::ACCUMULATE,
            SculptTool::Draw,
            false
        ));
        assert!(timed_dabs_enabled(
            StrokeBehavior::AIRBRUSH,
            SculptTool::Draw,
            false
        ));
        assert!(!timed_dabs_enabled(
            StrokeBehavior::AIRBRUSH,
            SculptTool::Grab,
            false
        ));
        assert!(!timed_dabs_enabled(
            StrokeBehavior::AIRBRUSH,
            SculptTool::Draw,
            true
        ));
    }

    #[test]
    fn cursor_color_tracks_temporary_brush_behavior() {
        let normal = brush_cursor_color(SculptTool::Clay, false, Modifiers::NONE);
        let smooth = brush_cursor_color(SculptTool::Clay, false, Modifiers::SHIFT);
        let inverted = brush_cursor_color(SculptTool::Clay, false, Modifiers::CTRL);

        assert_ne!(normal, smooth);
        assert_ne!(normal, inverted);
        assert_eq!(
            brush_cursor_color(
                SculptTool::Clay,
                false,
                Modifiers::SHIFT.plus(Modifiers::CTRL)
            ),
            smooth
        );
        assert_eq!(
            brush_cursor_color(SculptTool::Mask, false, Modifiers::SHIFT),
            normal
        );
        assert_eq!(
            brush_cursor_color(SculptTool::Clay, true, Modifiers::NONE),
            inverted
        );
        assert_eq!(
            brush_cursor_color(SculptTool::Clay, true, Modifiers::CTRL),
            normal
        );
    }

    #[test]
    fn every_sculpt_tool_has_help_text() {
        for tool in SculptTool::ALL {
            assert!(!tool.description().is_empty(), "missing help for {tool}");
        }
    }

    #[test]
    fn viewport_drag_sense_has_no_click_threshold_delay() {
        let sense = viewport_sense();

        assert!(sense.senses_drag());
        assert!(!sense.senses_click());
    }

    #[test]
    fn file_dialog_work_does_not_block_the_event_thread() {
        let context = egui::Context::default();
        let (release_sender, release_receiver) = mpsc::channel();
        let result_receiver = spawn_file_dialog(context, move || {
            release_receiver.recv().unwrap();
            42
        })
        .unwrap();

        assert!(matches!(
            result_receiver.try_recv(),
            Err(TryRecvError::Empty)
        ));
        release_sender.send(()).unwrap();
        assert_eq!(result_receiver.recv_timeout(Duration::from_secs(1)), Ok(42));
    }

    #[test]
    fn grab_pointer_motion_uses_the_captured_world_space_transform() {
        let transform = GrabTransform {
            right: Vec3::X,
            up: Vec3::Y,
            units_per_point: 0.25,
        };

        assert_eq!(
            transform.world_delta(Vec2::new(4.0, -2.0)),
            Vec3::new(1.0, 0.5, 0.0)
        );
    }

    #[test]
    fn tool_shortcuts_follow_workflow_order() {
        let assignments = [
            (SculptTool::Draw, Key::Num1),
            (SculptTool::Clay, Key::Num2),
            (SculptTool::Crease, Key::Num3),
            (SculptTool::Inflate, Key::Num4),
            (SculptTool::Smooth, Key::Num5),
            (SculptTool::Pinch, Key::Num6),
            (SculptTool::Flatten, Key::Num7),
            (SculptTool::Grab, Key::Num8),
            (SculptTool::Mask, Key::Num9),
            (SculptTool::Shrink, Key::Num0),
        ];

        assert_eq!(SculptTool::ALL, assignments.map(|(tool, _shortcut)| tool));
        for (tool, key) in assignments {
            assert_eq!(
                shortcuts_for(ShortcutAction::SelectTool(tool)).collect::<Vec<_>>(),
                [KeyboardShortcut::new(Modifiers::NONE, key)]
            );
        }
    }

    #[test]
    fn inline_shortcut_labels_put_the_key_after_the_label_in_parentheses() {
        let context = egui::Context::default();
        context
            .run_ui(egui::RawInput::default(), |ui| {
                assert_eq!(
                    shortcut_label(
                        ui.ctx(),
                        "Draw",
                        &[ShortcutAction::SelectTool(SculptTool::Draw)]
                    ),
                    "Draw (1)"
                );
                assert_eq!(
                    shortcut_label(ui.ctx(), "Off", &[ShortcutAction::SetSymmetry(None)]),
                    "Off (\\)"
                );
            })
            .textures_delta
            .clear();
    }

    #[test]
    fn shortcut_bindings_are_unique_and_prioritize_specific_redo() {
        for (index, binding) in SHORTCUT_BINDINGS.iter().enumerate() {
            assert!(
                SHORTCUT_BINDINGS[..index]
                    .iter()
                    .all(|earlier| earlier.shortcut != binding.shortcut),
                "duplicate shortcut: {:?}",
                binding.shortcut
            );
        }

        let shifted_redo = KeyboardShortcut::new(Modifiers::COMMAND.plus(Modifiers::SHIFT), Key::Z);
        let undo = KeyboardShortcut::new(Modifiers::COMMAND, Key::Z);
        let shifted_redo_index = SHORTCUT_BINDINGS
            .iter()
            .position(|binding| binding.shortcut == shifted_redo)
            .unwrap();
        let undo_index = SHORTCUT_BINDINGS
            .iter()
            .position(|binding| binding.shortcut == undo)
            .unwrap();
        assert!(shifted_redo_index < undo_index);

        assert_eq!(
            shortcuts_for(ShortcutAction::ToggleBrushInvert).collect::<Vec<_>>(),
            [KeyboardShortcut::new(Modifiers::NONE, Key::I)]
        );
        assert_eq!(
            shortcuts_for(ShortcutAction::InvertMask).collect::<Vec<_>>(),
            [KeyboardShortcut::new(Modifiers::COMMAND, Key::I)]
        );
        assert_eq!(
            shortcuts_for(ShortcutAction::ToggleCameraMode).collect::<Vec<_>>(),
            [KeyboardShortcut::new(Modifiers::NONE, Key::V)]
        );
        assert_eq!(
            shortcuts_for(ShortcutAction::CycleStrokeApplication).collect::<Vec<_>>(),
            [KeyboardShortcut::new(Modifiers::NONE, Key::A)]
        );
    }

    #[test]
    fn shortcut_availability_matches_control_state() {
        let ready = ShortcutAvailability {
            actions_ready: true,
            view_ready: true,
            mesh_ready: true,
            editing: true,
            can_export: true,
            can_undo: true,
            can_redo: false,
            tool: SculptTool::Draw,
        };
        assert!(shortcut_is_enabled(ShortcutAction::Open, ready));
        assert!(shortcut_is_enabled(ShortcutAction::Undo, ready));
        assert!(!shortcut_is_enabled(ShortcutAction::Redo, ready));
        let cycle = ShortcutAction::CycleStrokeApplication;
        assert!(shortcut_is_enabled(cycle, ready));
        let grab = ShortcutAvailability {
            tool: SculptTool::Grab,
            ..ready
        };
        assert!(!shortcut_is_enabled(cycle, grab));

        let viewing = ShortcutAvailability {
            editing: false,
            can_export: false,
            ..ready
        };
        for action in [
            ShortcutAction::Undo,
            ShortcutAction::Export,
            ShortcutAction::ClearMask,
            ShortcutAction::SelectTool(SculptTool::Clay),
            ShortcutAction::SetSymmetry(None),
        ] {
            assert!(shortcut_is_enabled(action, ready), "{action:?}");
            assert!(!shortcut_is_enabled(action, viewing), "{action:?}");
        }
        assert!(shortcut_is_enabled(ShortcutAction::ToggleEditing, viewing));

        let loading = ShortcutAvailability {
            actions_ready: false,
            mesh_ready: false,
            ..viewing
        };
        assert!(!shortcut_is_enabled(ShortcutAction::Open, loading));
        assert!(!shortcut_is_enabled(ShortcutAction::ToggleEditing, loading));
        assert!(shortcut_is_enabled(ShortcutAction::Frame, loading));
        assert!(shortcut_is_enabled(
            ShortcutAction::ToggleWireframe,
            loading
        ));
    }

    #[test]
    fn brush_shortcut_steps_clamp_to_slider_bounds() {
        assert_eq!(
            adjusted_brush_value(0.5, ShortcutDirection::Decrease, 0.01, 1.0),
            0.45
        );
        assert_eq!(
            adjusted_brush_value(0.5, ShortcutDirection::Increase, 0.01, 1.0),
            0.55
        );
        assert_eq!(
            adjusted_brush_value(0.01, ShortcutDirection::Decrease, 0.01, 1.0),
            0.01
        );
        assert_eq!(
            adjusted_brush_value(0.95, ShortcutDirection::Increase, 0.0, 0.95),
            0.95
        );
    }

    #[test]
    fn frame_render_batch_merges_edits() {
        let mut batch = FrameRenderBatch::default();
        batch.queue(vec![1, 2]);
        batch.queue(vec![3, 4]);
        batch.queue(vec![5, 2]);
        batch.vertices.sort_unstable();
        batch.vertices.dedup();

        assert!(batch.changed);
        assert_eq!(batch.vertices, [1, 2, 3, 4, 5]);
    }

    #[test]
    fn queued_stroke_context_is_unchanged_by_later_camera_navigation() {
        let viewport = Rect::from_min_size(Pos2::ZERO, Vec2::new(800.0, 600.0));
        let mut camera = Camera::default();
        let original = SculptInput {
            camera: camera.frame(viewport).unwrap(),
            tool: SculptTool::Draw,
            radius_points: 55.0,
        };
        let mut sampler = StrokeSampler::begin(
            Pos2::ZERO,
            1.0,
            Modifiers::NONE,
            10.0,
            original,
            Instant::now(),
        );
        sampler.enqueue_pointer(Pos2::new(20.0, 0.0), 1.0, Modifiers::NONE, 10.0, original);

        camera.orbit(Vec2::new(80.0, 20.0));
        let navigated = camera.frame(viewport).unwrap();
        let queued = sampler.next_spatial_dab(1.0).unwrap();

        assert_eq!(queued.context, original);
        assert_ne!(queued.context.camera, navigated);
    }

    #[test]
    fn mesh_bounds_update_locally_and_rebuild_when_an_extreme_moves_inward() {
        let mut mesh = Mesh::new(
            vec![
                Vec3::new(-2.0, 0.0, 0.0),
                Vec3::new(2.0, 0.0, 0.0),
                Vec3::new(0.0, -1.0, 0.0),
                Vec3::new(0.0, 1.0, 1.0),
            ],
            vec![[0, 2, 3], [1, 3, 2], [0, 3, 1], [0, 1, 2]],
        )
        .unwrap();
        let mut bounds = MeshBounds::from_mesh(&mesh).unwrap();

        mesh.positions[3].z = 3.0;
        bounds.update(&mesh, &[3]);
        assert!(bounds.exact);
        assert_eq!(bounds.maximum.z, 3.0);

        mesh.positions[1].x = 0.5;
        bounds.update(&mesh, &[1]);
        assert!(!bounds.exact);
        bounds = MeshBounds::from_mesh(&mesh).unwrap();
        assert_eq!(bounds.min_max(), mesh.bounds().unwrap());
    }
}

#[cfg(test)]
mod ui_tests;
