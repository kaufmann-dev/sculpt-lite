//! The brushes. Every dab first splits triangles that are too coarse for the brush, then moves the
//! vertices below it.

use std::{
    cmp::Reverse,
    collections::BinaryHeap,
    fmt,
    iter::Sum,
    ops::{Add, Div},
};

use glam::Vec3;
use rayon::prelude::*;
use smallvec::SmallVec;

use crate::{
    history::{LocalEdit, MaskChange, PositionChange},
    mesh::{
        EdgeSplit, Marks, Mesh, PARALLEL_THRESHOLD, RayHit, TopologyEdit,
        positions_form_valid_triangle, triangle_quality,
    },
};

/// The distance between two dabs as a fraction of the brush radius.
pub const DAB_SPACING: f32 = 0.1;
/// Splitting makes edges shorter than this fraction of the brush radius.
const DETAIL_PER_RADIUS: f32 = 1.0 / 12.0;
/// How far Draw, Inflate, and Crease move the surface at full strength, as a fraction of the radius.
const PEAK: f32 = 0.4;
/// More faces than this are too slow to handle, so brushes stop adding any.
const FACE_LIMIT: usize = 8_000_000;

/// The most triangles that one brush sample adds, so that none takes long. The next one goes on
/// from there.
/// An even surface needs less than half as many, but a crumpled one has a lot more area.
const MAX_ADDED_FACES: usize = 16_000;

/// Faces that meet at a smaller angle than this form a smooth surface.
const SMOOTH_COSINE: f32 = 0.85;

/// How often values are averaged with their neighbors to turn a step into a slope.
const SPREAD: usize = 6;

const COARSE_WARNING: &str = "The triangles are too coarse for this brush; use a larger brush, add detail under the brush, or voxel-remesh the mesh";
const FACE_LIMIT_WARNING: &str =
    "The mesh has 8 million triangles, so brushes no longer add detail";

#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub enum SculptTool {
    Grab,
    #[default]
    Draw,
    Clay,
    Crease,
    Inflate,
    Smooth,
    Pinch,
    Flatten,
    Mask,
    Shrink,
}

impl SculptTool {
    pub const ALL: [Self; 10] = [
        Self::Draw,
        Self::Clay,
        Self::Crease,
        Self::Inflate,
        Self::Smooth,
        Self::Pinch,
        Self::Flatten,
        Self::Grab,
        Self::Mask,
        Self::Shrink,
    ];

    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Grab => "Grab",
            Self::Draw => "Draw",
            Self::Clay => "Clay",
            Self::Crease => "Crease",
            Self::Inflate => "Inflate",
            Self::Smooth => "Smooth",
            Self::Pinch => "Pinch",
            Self::Flatten => "Flatten",
            Self::Mask => "Mask",
            Self::Shrink => "Shrink",
        }
    }

    #[must_use]
    pub const fn description(self) -> &'static str {
        match self {
            Self::Grab => "Pull a region of the surface along with the pointer.",
            Self::Draw => "Raise the surface, or lower it while inverted.",
            Self::Clay => "Fill up low areas in broad layers, or trim high areas while inverted.",
            Self::Crease => {
                "Cut a sharp groove along the stroke, or raise a sharp ridge while inverted."
            }
            Self::Inflate => "Expand the surface along its normals, or deflate it while inverted.",
            Self::Smooth => "Remove bumps and keep the volume.",
            Self::Pinch => "Pull the surface toward the stroke, or spread it while inverted.",
            Self::Flatten => "Level the surface, or exaggerate its bumps while inverted.",
            Self::Mask => "Paint protection that limits the effect of sculpting tools.",
            Self::Shrink => "Smooth the surface and let it lose volume.",
        }
    }

    /// Whether inverting the brush changes what the tool does.
    #[must_use]
    pub const fn can_invert(self) -> bool {
        !matches!(self, Self::Grab | Self::Smooth | Self::Shrink)
    }

    /// Whether a stroke can stop at a peak. The other tools work by repetition.
    #[must_use]
    pub const fn can_cap(self) -> bool {
        matches!(
            self,
            Self::Draw | Self::Clay | Self::Crease | Self::Inflate | Self::Mask
        )
    }

    #[must_use]
    pub const fn default_strength(self) -> f32 {
        match self {
            Self::Grab | Self::Mask => 1.0,
            Self::Inflate => 0.4,
            _ => 0.5,
        }
    }

    #[must_use]
    pub const fn default_hardness(self) -> f32 {
        match self {
            Self::Clay | Self::Mask => 0.5,
            Self::Flatten => 0.3,
            Self::Draw | Self::Inflate => 0.1,
            Self::Crease | Self::Smooth | Self::Pinch | Self::Grab | Self::Shrink => 0.0,
        }
    }

    /// The cosines of the angle to the brush normal between which the effect of the brush sets in.
    /// This keeps it away from the back of a thin wall.
    const fn angle_fade(self) -> Option<[f32; 2]> {
        match self {
            Self::Grab | Self::Smooth | Self::Shrink => None,
            // These level the surface, which steep sides cannot follow.
            Self::Clay | Self::Flatten => Some([-0.2, 0.7]),
            // Steep sides move along with the top. They would be sheared otherwise.
            Self::Draw | Self::Crease | Self::Inflate | Self::Pinch | Self::Mask => {
                Some([-0.9, 0.1])
            }
        }
    }
}

impl fmt::Display for SculptTool {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.label())
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SymmetryAxis {
    X,
    Y,
    Z,
}

impl SymmetryAxis {
    #[must_use]
    pub fn reflect_point(self, point: Vec3, plane_center: Vec3) -> Vec3 {
        let mut reflected = point;
        match self {
            Self::X => reflected.x = 2.0 * plane_center.x - reflected.x,
            Self::Y => reflected.y = 2.0 * plane_center.y - reflected.y,
            Self::Z => reflected.z = 2.0 * plane_center.z - reflected.z,
        }
        reflected
    }

    #[must_use]
    pub fn reflect_vector(self, vector: Vec3) -> Vec3 {
        match self {
            Self::X => Vec3::new(-vector.x, vector.y, vector.z),
            Self::Y => Vec3::new(vector.x, -vector.y, vector.z),
            Self::Z => Vec3::new(vector.x, vector.y, -vector.z),
        }
    }
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum Accumulation {
    #[default]
    Capped,
    Accumulate,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BrushSettings {
    /// Brush radius in mesh/world coordinates.
    pub radius: f32,
    /// Effect strength from 0 to 1.
    pub strength: f32,
    /// Hard core of the brush from 0 (fully soft) to 1 (hard edged).
    pub hardness: f32,
    pub invert: bool,
    pub symmetry: Option<SymmetryAxis>,
    pub accumulation: Accumulation,
    /// Whether triangles that are too coarse for the brush are split.
    pub add_detail: bool,
}

/// One world-space sample of an active pointer stroke.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BrushSample {
    pub center: Vec3,
    /// The surface normal, facing the viewer.
    pub normal: Vec3,
    pub seed_triangle: u32,
    pub pressure: f32,
    /// Temporary inversion, normally supplied by the Ctrl modifier.
    pub invert_modifier: bool,
    /// Distance from the previous dab as a fraction of the radius. Dabs that are further apart have
    /// more effect, so the result of a stroke does not depend on the spacing.
    pub spacing: f32,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DabKind {
    Spatial,
    Timed,
}

impl BrushSample {
    #[must_use]
    pub fn from_hit(hit: &RayHit, pressure: f32, invert_modifier: bool, spacing: f32) -> Self {
        Self {
            center: hit.position,
            normal: hit.normal,
            seed_triangle: hit.triangle,
            pressure,
            invert_modifier,
            spacing,
        }
    }

    fn reflected(self, axis: SymmetryAxis, plane_center: Vec3, mesh: &Mesh) -> Option<Self> {
        let center = axis.reflect_point(self.center, plane_center);
        Some(Self {
            center,
            normal: axis.reflect_vector(self.normal),
            seed_triangle: mesh.nearest_triangle(center)?,
            ..self
        })
    }

    fn is_usable(&self, settings: &BrushSettings) -> bool {
        settings.radius.is_finite()
            && settings.radius > f32::EPSILON
            && settings.strength.is_finite()
            && settings.strength > 0.0
            && self.center.is_finite()
            && self.normal.is_finite()
            && self.pressure > 0.0
            && self.spacing > 0.0
    }
}

/// The samples of a dab: the pointer and, with symmetry, its mirror image.
type Samples = SmallVec<[BrushSample; 2]>;

#[derive(Clone, Copy, Debug)]
struct BrushFrame {
    origin: Vec3,
    normal: Vec3,
}

/// What one side of a stroke remembers from its previous dabs.
#[derive(Clone, Copy, Debug, Default)]
struct Guide {
    /// The averaged surface plane of Clay and Flatten.
    plane: Option<(SculptTool, BrushFrame)>,
    previous_center: Option<Vec3>,
    /// The direction of the stroke.
    direction: Option<Vec3>,
}

impl Guide {
    fn advance(&mut self, center: Vec3, radius: f32) {
        // A pointer that crosses a silhouette continues on another surface.
        let Some(previous) = self
            .previous_center
            .filter(|previous| previous.distance(center) < radius)
        else {
            *self = Self {
                previous_center: Some(center),
                ..Self::default()
            };
            return;
        };
        let step = center - previous;
        if step.length() < radius * 0.02 {
            return;
        }
        let step = step.normalize_or_zero();
        let direction = self.direction.map_or(step, |direction| direction + step);
        self.direction = direction.try_normalize().or(Some(step));
        self.previous_center = Some(center);
    }
}

#[derive(Debug)]
struct StrokeState {
    symmetry_center: Vec3,
    /// Vertices from here on were added by this stroke.
    first_added_vertex: u32,
    /// How the stroke changed the triangles, in order.
    topology: Vec<TopologyEdit>,
    moved: bool,
    /// The first position and mask of every older vertex that changed.
    positions: Vec<(u32, Vec3)>,
    masks: Vec<(u32, f32)>,
    /// The tool and polarity that the coverage of a capped stroke belongs to.
    coverage_channel: Option<(SculptTool, bool)>,
    guides: [Guide; 2],
    density_checked: bool,
    warning: Option<&'static str>,
    grab: Option<GrabState>,
    waiting: Option<WaitingDabs>,
}

/// The steps that are left on the way to a sample that was far from the one before.
#[derive(Clone, Copy, Debug)]
struct WaitingDabs {
    tool: SculptTool,
    settings: BrushSettings,
    start: Vec3,
    sample: BrushSample,
    next: u32,
    count: u32,
}

#[derive(Clone, Copy, Debug)]
struct GrabVertex {
    vertex: u32,
    /// Where the vertex would be without the grab.
    base: Vec3,
    /// How much the vertex follows the pointer and its mirror image.
    influences: [f32; 2],
}

#[derive(Debug)]
struct GrabState {
    vertices: Vec<GrabVertex>,
    delta: Vec3,
    symmetry: Option<SymmetryAxis>,
    /// Edges stretched beyond this length are split.
    detail: Option<f32>,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct StrokeOutcome {
    pub edit: LocalEdit,
    pub warning: Option<&'static str>,
}

/// What moves the vertices of a dab.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Mover {
    Brush,
    /// The drag of a grab, which places every vertex relative to where it would be without it.
    Grab,
}

/// Maps vertices to their place in a list.
#[derive(Debug, Default)]
struct Slots {
    marks: Marks,
    slots: Vec<u32>,
}

impl Slots {
    fn assign(&mut self, vertices: impl Iterator<Item = u32>, vertex_count: usize) {
        self.marks.reset(vertex_count);
        for (slot, vertex) in vertices.enumerate() {
            self.insert(vertex, slot as u32);
        }
    }

    fn insert(&mut self, vertex: u32, slot: u32) {
        let len = self.slots.len().max(vertex as usize + 1);
        self.slots.resize(len, 0);
        self.marks.grow(len);
        self.marks.insert(vertex);
        self.slots[vertex as usize] = slot;
    }

    fn get(&self, vertex: u32) -> Option<usize> {
        self.marks
            .contains(vertex)
            .then(|| self.slots[vertex as usize] as usize)
    }
}

/// The vertices below one side of the brush.
#[derive(Debug, Default)]
struct Pass {
    vertices: Vec<u32>,
    locals: Vec<Local>,
}

/// What the brushes need to know about a vertex.
#[derive(Clone, Copy, Debug)]
struct Local {
    position: Vec3,
    /// The vertex normal on the side of the viewer.
    normal: Vec3,
    /// The share of the surface that belongs to the vertex.
    area: f32,
    /// The cosine of the largest angle between the vertex normal and a face around the vertex.
    flatness: f32,
    /// The shape of the worst triangle around the vertex: 1 if equilateral, 0 if collapsed.
    quality: f32,
    falloff: f32,
    /// Strength, falloff, angle, and mask combined.
    influence: f32,
}

/// The movement of a vertex at full influence.
#[derive(Clone, Copy, Debug, Default)]
struct Motion {
    /// The part that a capped stroke limits.
    limited: Vec3,
    /// The part that repeats with every dab.
    repeated: Vec3,
}

/// The proposals of all passes for a vertex.
#[derive(Clone, Copy, Debug, Default)]
struct Proposal {
    vertex: u32,
    motion: Motion,
    influence_sum: f32,
    influence: f32,
}

#[derive(Debug, Default)]
pub struct SculptEngine {
    active: Option<StrokeState>,
    symmetry_center: Option<Vec3>,
    passes: [Pass; 2],
    /// The places of vertices in the proposals, and later in the movements.
    slots: Slots,
    pass_slots: Slots,
    grab_slots: Slots,
    visited: Marks,
    /// Vertices whose first position or mask the stroke has saved.
    saved: Marks,
    /// Vertices where the surface was folded before the stroke.
    flawed: Marks,
    /// The strongest influence of a capped stroke so far.
    covered: Marks,
    coverage: Vec<f32>,
    updated_vertices: Vec<u32>,
    sample_committed: bool,
}

impl SculptEngine {
    #[must_use]
    pub fn is_stroking(&self) -> bool {
        self.active.is_some()
    }

    /// Resets the state for a newly opened object and puts its symmetry planes in its center.
    pub fn reset_for_document(&mut self, mesh: &Mesh) {
        self.symmetry_center = Some(mesh.center().unwrap_or(Vec3::ZERO));
        self.reset_for_mesh(mesh);
    }

    /// Resets the state that belongs to the replaced mesh of an object. The symmetry planes stay,
    /// because sculpting has usually moved the center.
    pub fn reset_for_mesh(&mut self, mesh: &Mesh) {
        *self = Self {
            symmetry_center: self.symmetry_center,
            ..Self::default()
        };
        // Allocating here, with room for new vertices, keeps the first dab from being slow.
        let len = mesh.positions.capacity();
        for marks in [
            &mut self.slots.marks,
            &mut self.pass_slots.marks,
            &mut self.grab_slots.marks,
            &mut self.visited,
            &mut self.saved,
            &mut self.flawed,
            &mut self.covered,
        ] {
            marks.grow(len);
        }
        for slots in [&mut self.slots, &mut self.pass_slots, &mut self.grab_slots] {
            slots.slots.resize(len, 0);
        }
        self.coverage.resize(len, 0.0);
    }

    pub fn begin_stroke(&mut self, mesh: &Mesh) {
        let symmetry_center = *self
            .symmetry_center
            .get_or_insert_with(|| mesh.center().unwrap_or(Vec3::ZERO));
        self.saved.reset(mesh.positions.len());
        self.flawed.reset(mesh.positions.len());
        self.active = Some(StrokeState {
            symmetry_center,
            first_added_vertex: mesh.positions.len() as u32,
            topology: Vec::new(),
            moved: false,
            positions: Vec::new(),
            masks: Vec::new(),
            coverage_channel: None,
            guides: [Guide::default(); 2],
            density_checked: false,
            warning: None,
            grab: None,
            waiting: None,
        });
        self.clear_step_outputs();
    }

    /// Captures the region affected by Grab without deforming it.
    pub fn anchor_grab(
        &mut self,
        mesh: &mut Mesh,
        settings: &BrushSettings,
        sample: BrushSample,
    ) -> bool {
        if self.active.is_none() || !sample.is_usable(settings) {
            return false;
        }
        let samples = self.gather(mesh, SculptTool::Grab, settings, sample);
        let mut vertices = Vec::<GrabVertex>::new();
        self.grab_slots
            .assign(std::iter::empty(), mesh.positions.len());
        for (side, sample) in samples.iter().enumerate() {
            self.weigh(mesh, SculptTool::Grab, settings, sample, side);
            let pass = &self.passes[side];
            for (&vertex, local) in pass.vertices.iter().zip(&pass.locals) {
                if local.influence <= 0.0 {
                    continue;
                }
                let slot = self.grab_slots.get(vertex).unwrap_or_else(|| {
                    self.grab_slots.insert(vertex, vertices.len() as u32);
                    vertices.push(GrabVertex {
                        vertex,
                        base: local.position,
                        influences: [0.0; 2],
                    });
                    vertices.len() - 1
                });
                vertices[slot].influences[side] = local.influence.min(1.0);
            }
        }
        let anchored = !vertices.is_empty();
        let stroke = self.active.as_mut().expect("the stroke is active");
        stroke.grab = anchored.then_some(GrabState {
            vertices,
            delta: Vec3::ZERO,
            symmetry: settings.symmetry,
            detail: settings
                .add_detail
                .then(|| detail_length(settings, &sample)),
        });
        anchored
    }

    /// Moves an anchored Grab selection without requiring another surface hit.
    pub fn apply_grab_delta(&mut self, mesh: &mut Mesh, drag_delta: Vec3) -> bool {
        self.clear_step_outputs();
        let Some(grab) = self
            .active
            .as_mut()
            .and_then(|stroke| stroke.grab.as_mut())
            .filter(|_| drag_delta.is_finite())
        else {
            return false;
        };
        grab.delta += drag_delta;
        let delta = grab.delta;
        let mirrored = grab
            .symmetry
            .map_or(delta, |axis| axis.reflect_vector(delta));
        let detail = grab.detail;
        let moves = grab
            .vertices
            .iter()
            .map(|grabbed| {
                let [primary, secondary] = grabbed.influences;
                // Both sides pull at a vertex near the symmetry plane, which keeps it on the plane.
                let offset = (delta * primary + mirrored * secondary) / (primary + secondary)
                    * primary.max(secondary);
                let current = mesh.positions[grabbed.vertex as usize];
                (grabbed.vertex, grabbed.base + offset - current)
            })
            .collect::<Vec<_>>();
        let Some(faces) = self.displace(mesh, moves, Mover::Grab) else {
            return false;
        };
        if let Some(detail) = detail {
            self.split_stretched_faces(mesh, detail, faces);
        }
        true
    }

    /// Splits the faces that the grab has stretched.
    fn split_stretched_faces(&mut self, mesh: &mut Mesh, detail: f32, mut faces: Vec<u32>) {
        let stretched = faces.clone();
        let face_limit = face_limit(mesh);
        // Every round can reach the vertices added by the one before.
        for _ in 0..8 {
            let slots = &self.grab_slots;
            let is_grabbed = |mesh: &Mesh, face: u32| {
                mesh.triangles[face as usize]
                    .iter()
                    .any(|&vertex| slots.get(vertex).is_some())
            };
            let mut splits = Vec::new();
            mesh.refine_region(is_grabbed, detail, &mut faces, face_limit, &mut splits);
            if splits.is_empty() {
                break;
            }
            faces.extend(
                splits
                    .iter()
                    .flat_map(|split| &split.faces)
                    .flat_map(|&(kept, added)| [kept, added]),
            );
            self.adopt_splits(mesh, splits);
        }
        self.repair_faces(mesh, stretched);
    }

    /// Takes the vertex IDs changed by the latest brush sample. Some can occur several times.
    ///
    /// This includes mask-only edits and is cleared before every sample, so an
    /// empty result always means the latest sample made no editable change.
    #[must_use]
    pub fn take_updated_vertices(&mut self) -> Vec<u32> {
        std::mem::take(&mut self.updated_vertices)
    }

    /// Returns whether the latest completed sample committed an editable change.
    #[must_use]
    pub fn take_sample_committed(&mut self) -> bool {
        std::mem::take(&mut self.sample_committed)
    }

    /// Applies a sample of the pointer. If it is far from the last one, only the first step toward
    /// it is taken, and `apply_waiting_dab` takes the others, so that the window can draw meanwhile.
    pub fn apply_sample(
        &mut self,
        mesh: &mut Mesh,
        tool: SculptTool,
        settings: &BrushSettings,
        sample: BrushSample,
        dab_kind: DabKind,
    ) -> bool {
        self.clear_step_outputs();
        let Some(stroke) = self.active.as_mut() else {
            return false;
        };
        stroke.waiting = None;
        let start = stroke.guides[0].previous_center.filter(|_| {
            dab_kind == DabKind::Spatial && sample.is_usable(settings) && tool != SculptTool::Grab
        });
        if let Some(start) = start {
            let gap = start.distance(sample.center) / settings.radius;
            let dabs = (gap / (sample.spacing * 1.5)).ceil().max(1.0);
            if dabs > 1.0 && gap < 1.0 {
                stroke.waiting = Some(WaitingDabs {
                    tool,
                    settings: *settings,
                    start,
                    sample: BrushSample {
                        spacing: gap / dabs,
                        ..sample
                    },
                    next: 1,
                    count: dabs as u32,
                });
                return self.apply_waiting_dab(mesh);
            }
        }
        self.apply_dab(mesh, tool, settings, sample, dab_kind)
    }

    /// The tool of the steps that are left of the last sample.
    #[must_use]
    pub fn waiting_tool(&self) -> Option<SculptTool> {
        Some(self.active.as_ref()?.waiting.as_ref()?.tool)
    }

    /// Takes the next step toward the last sample.
    pub fn apply_waiting_dab(&mut self, mesh: &mut Mesh) -> bool {
        self.clear_step_outputs();
        let Some(stroke) = self.active.as_mut() else {
            return false;
        };
        let Some(mut waiting) = stroke.waiting.take() else {
            return false;
        };
        let progress = waiting.next as f32 / waiting.count as f32;
        let on_line = waiting.start.lerp(waiting.sample.center, progress);
        let WaitingDabs {
            tool,
            settings,
            sample,
            ..
        } = waiting;
        waiting.next += 1;
        if waiting.next <= waiting.count {
            stroke.waiting = Some(waiting);
        }
        mesh.closest_surface_point(on_line).is_some_and(|closest| {
            let dab = BrushSample {
                center: closest.point,
                seed_triangle: closest.triangle,
                ..sample
            };
            self.apply_dab(mesh, tool, &settings, dab, DabKind::Spatial)
        })
    }

    #[cfg(test)]
    pub(crate) fn apply_whole_sample(
        &mut self,
        mesh: &mut Mesh,
        tool: SculptTool,
        settings: &BrushSettings,
        sample: BrushSample,
    ) {
        self.apply_sample(mesh, tool, settings, sample, DabKind::Spatial);
        while self.waiting_tool().is_some() {
            self.apply_waiting_dab(mesh);
        }
    }

    fn apply_dab(
        &mut self,
        mesh: &mut Mesh,
        tool: SculptTool,
        settings: &BrushSettings,
        sample: BrushSample,
        dab_kind: DabKind,
    ) -> bool {
        self.clear_step_outputs();
        if tool == SculptTool::Grab || !sample.is_usable(settings) {
            return false;
        }
        let samples = self.gather(mesh, tool, settings, sample);
        let inverted = tool.can_invert() && settings.invert ^ sample.invert_modifier;
        let capped = dab_kind == DabKind::Spatial
            && tool.can_cap()
            && settings.accumulation == Accumulation::Capped;
        let rate = sample.spacing.min(1.0);

        let mut proposals = Vec::<Proposal>::new();
        for (side, sample) in samples.iter().enumerate() {
            self.weigh(mesh, tool, settings, sample, side);
            let motions = self.motions(mesh, tool, settings, sample, side, inverted);
            let pass = &self.passes[side];
            let weighted = pass
                .vertices
                .iter()
                .zip(&pass.locals)
                .zip(motions)
                .filter(|((_, local), _)| local.influence > 0.0);
            for ((&vertex, local), motion) in weighted {
                let influence = local.influence;
                let slot = (side != 0).then(|| self.slots.get(vertex)).flatten();
                let proposal = match slot {
                    Some(slot) => &mut proposals[slot],
                    None => {
                        proposals.push(Proposal {
                            vertex,
                            ..Proposal::default()
                        });
                        proposals.last_mut().expect("a proposal was just added")
                    }
                };
                proposal.motion.limited += motion.limited * influence;
                proposal.motion.repeated += motion.repeated * influence;
                proposal.influence_sum += influence;
                proposal.influence = proposal.influence.max(influence);
            }
            if side + 1 < samples.len() {
                let vertices = proposals.iter().map(|proposal| proposal.vertex);
                self.slots.assign(vertices, mesh.positions.len());
            }
        }

        if capped {
            self.select_coverage(tool, inverted, mesh.positions.len());
        }
        let amounts = proposals
            .iter()
            .map(|proposal| {
                if capped {
                    self.cover(proposal.vertex, proposal.influence)
                } else {
                    proposal.influence * rate
                }
            })
            .collect::<Vec<_>>();

        if tool == SculptTool::Mask {
            let direction = if inverted { -1.0 } else { 1.0 };
            return self.paint_mask(mesh, &proposals, &amounts, direction);
        }
        let mut moves = proposals
            .iter()
            .zip(amounts)
            .map(|(proposal, amount)| {
                let Motion { limited, repeated } = proposal.motion;
                let movement = limited * amount + repeated * proposal.influence;
                (proposal.vertex, movement / proposal.influence_sum)
            })
            .collect::<Vec<_>>();
        if !matches!(tool, SculptTool::Smooth | SculptTool::Shrink) {
            self.soften_squeezes(mesh, &mut moves);
            self.even_out(mesh, samples.len(), &mut moves);
        }
        self.displace(mesh, moves, Mover::Brush).is_some()
    }

    /// Collects the vertices below the brush and its mirror image, after splitting the triangles
    /// there that are too coarse.
    fn gather(
        &mut self,
        mesh: &mut Mesh,
        tool: SculptTool,
        settings: &BrushSettings,
        sample: BrushSample,
    ) -> Samples {
        /// After so many rounds of changes, the brush takes the triangles as they are.
        const ROUNDS: usize = 8;

        let face_limit = face_limit(mesh);
        let stroke = self.active.as_ref().expect("the stroke is active");
        let mut samples = Samples::from_slice(&[sample]);
        samples.extend(
            settings
                .symmetry
                .and_then(|axis| sample.reflected(axis, stroke.symmetry_center, mesh)),
        );
        let add_detail = settings.add_detail && tool != SculptTool::Mask;
        let detail = if add_detail {
            detail_length(settings, &sample)
        } else {
            f32::INFINITY
        };
        let radius = settings.radius;
        // Changes on one side can reach the other one, so both start again. Splitting long strips
        // brings vertices close to each other, and merging these leaves fewer strips to split.
        for round in 0.. {
            let mut changed = false;
            for (side, sample) in samples.iter_mut().enumerate() {
                if round != 0 {
                    let nearest = mesh.nearest_triangle(sample.center);
                    sample.seed_triangle = nearest.unwrap_or(sample.seed_triangle);
                }
                let mut coarse_faces = mesh.connected_vertices(
                    sample.seed_triangle,
                    sample.center,
                    radius,
                    detail,
                    &mut self.visited,
                    &mut self.passes[side].vertices,
                );
                if !add_detail || round == ROUNDS {
                    continue;
                }
                let center = sample.center;
                let mut splits = Vec::new();
                mesh.refine_region(
                    |mesh, face| mesh.face_touches_sphere(face, center, radius),
                    detail,
                    &mut coarse_faces,
                    face_limit.min(mesh.triangles.len() + MAX_ADDED_FACES / 4),
                    &mut splits,
                );
                changed |= !splits.is_empty();
                let mut near = self.passes[side].vertices.clone();
                near.extend(splits.iter().map(|split| split.vertex));
                self.adopt_splits(mesh, splits);
                changed |= self.merge_thin_faces(mesh, &near, detail);
            }
            if !changed {
                break;
            }
        }

        if add_detail {
            for side in 0..samples.len() {
                let faces = mesh.faces_around(&self.passes[side].vertices);
                self.repair_faces(mesh, faces);
            }
        }

        let stroke = self.active.as_mut().expect("the stroke is active");
        for (guide, sample) in stroke.guides.iter_mut().zip(&samples) {
            guide.advance(sample.center, radius);
        }
        if !stroke.density_checked {
            stroke.density_checked = true;
            let too_coarse = mean_edge_length(mesh, &self.passes[0].vertices)
                .is_none_or(|length| length * 2.0 > radius);
            if !add_detail && too_coarse {
                stroke.warning = Some(COARSE_WARNING);
            }
        }
        samples
    }

    /// Merges vertices that are too close to each other for the brush, and returns whether it did.
    fn merge_thin_faces(&mut self, mesh: &mut Mesh, vertices: &[u32], detail: f32) -> bool {
        let faces = mesh.faces_around(vertices);
        let stroke = self.active.as_mut().expect("the stroke is active");
        let changed = mesh.merge_thin_faces(faces, detail, &mut stroke.topology);
        self.updated_vertices
            .extend(mesh.update_deformed_vertices(&changed));
        self.updated_vertices.extend(&changed);
        !changed.is_empty()
    }

    /// Improves the triangles that the brush has squeezed or stretched, without changing the shape.
    fn repair_faces(&mut self, mesh: &mut Mesh, faces: Vec<u32>) {
        let stroke = self.active.as_mut().expect("the stroke is active");
        let changed = mesh.turn_bad_edges(faces, &mut stroke.topology);
        self.updated_vertices
            .extend(mesh.update_deformed_faces(&changed));
    }

    /// Gives the vertices added by splits the average state of both ends of their edge.
    fn adopt_splits(&mut self, mesh: &Mesh, splits: Vec<EdgeSplit>) {
        self.make_room_for_coverage(mesh.positions.len());
        let stroke = self.active.as_mut().expect("the stroke is active");
        if mesh.triangles.len() >= FACE_LIMIT {
            stroke.warning = Some(FACE_LIMIT_WARNING);
        }
        if splits.is_empty() {
            return;
        }
        for &EdgeSplit { a, b, vertex, .. } in &splits {
            if self.covered.contains(a) || self.covered.contains(b) {
                let coverage = |vertex| {
                    if self.covered.contains(vertex) {
                        self.coverage[vertex as usize]
                    } else {
                        0.0
                    }
                };
                self.coverage[vertex as usize] = (coverage(a) + coverage(b)) * 0.5;
                self.covered.insert(vertex);
            }
            let Some(grab) = stroke.grab.as_mut() else {
                continue;
            };
            let ends = [a, b].map(|end| self.grab_slots.get(end).map(|slot| grab.vertices[slot]));
            if ends.iter().all(Option::is_none) {
                continue;
            }
            let [first, second] = [a, b].map(|end| {
                self.grab_slots
                    .get(end)
                    .map_or((mesh.positions[end as usize], [0.0; 2]), |slot| {
                        let grabbed = grab.vertices[slot];
                        (grabbed.base, grabbed.influences)
                    })
            });
            self.grab_slots.insert(vertex, grab.vertices.len() as u32);
            grab.vertices.push(GrabVertex {
                vertex,
                base: first.0.midpoint(second.0),
                influences: [0, 1].map(|side| (first.1[side] + second.1[side]) * 0.5),
            });
        }
        stroke
            .topology
            .extend(splits.into_iter().map(TopologyEdit::Split));
    }

    /// Computes position, normal, area, and influence of the vertices of a pass.
    fn weigh(
        &mut self,
        mesh: &Mesh,
        tool: SculptTool,
        settings: &BrushSettings,
        sample: &BrushSample,
        side: usize,
    ) {
        let pass = &mut self.passes[side];
        let vertices = &pass.vertices;
        // The sample normal faces the viewer, who may look at the inside of an open mesh.
        let [a, b, c] = mesh.triangles[sample.seed_triangle as usize]
            .map(|vertex| mesh.positions[vertex as usize]);
        let facing = (b - a).cross(c - a).dot(sample.normal);
        let orientation = if facing < 0.0 { -1.0 } else { 1.0 };
        self.pass_slots
            .assign(vertices.iter().copied(), mesh.positions.len());
        // Around an edge, the way along the surface is longer than the straight one. The strength
        // has to follow it, or neighboring vertices would move differently and tear the surface.
        let is_bent = vertices
            .iter()
            .any(|&vertex| mesh.normals[vertex as usize].dot(sample.normal) * orientation < 0.5);
        let distances = (is_bent && tool != SculptTool::Grab)
            .then(|| surface_distances(mesh, vertices, &self.pass_slots, sample));
        let mut locals = map_items(vertices.len(), |index| {
            let vertex = vertices[index] as usize;
            let position = mesh.positions[vertex];
            let normal = mesh.normals[vertex];
            let (mut area, mut quality, mut cosine) = (0.0, 1.0_f32, 1.0_f32);
            for &face in &mesh.topology.vertex_triangles[vertex] {
                let corners =
                    mesh.triangles[face as usize].map(|vertex| mesh.positions[vertex as usize]);
                let [a, b, c] = corners;
                let cross = (b - a).cross(c - a);
                let length = cross.length();
                area += length / 6.0;
                quality = quality.min(triangle_quality(corners));
                cosine = cosine.min(cross.dot(normal) / length.max(f32::MIN_POSITIVE));
            }
            let distance = match &distances {
                Some(distances) => distances[index],
                None => position.distance(sample.center),
            } / settings.radius;
            let falloff = brush_falloff(distance, settings.hardness);
            let shape = if tool == SculptTool::Crease {
                sharp_falloff(distance, settings.hardness)
            } else {
                falloff
            };
            let unmasked = if tool == SculptTool::Mask {
                1.0
            } else {
                1.0 - mesh.mask[vertex]
            };
            Local {
                position,
                normal: normal * orientation,
                area,
                flatness: cosine,
                quality,
                falloff,
                influence: settings.strength * sample.pressure.min(1.0) * shape * unmasked,
            }
        });
        if let Some([hidden, visible]) = tool.angle_fade() {
            let normal = brush_frame(&locals, sample).normal;
            let facing = locals
                .iter()
                .map(|local| {
                    let facing = (local.normal.dot(normal) - hidden) / (visible - hidden);
                    let facing = facing.clamp(0.0, 1.0);
                    facing * facing * (3.0 - 2.0 * facing)
                })
                .collect::<Vec<_>>();
            if facing.iter().any(|&facing| facing < 1.0) {
                let facing = spread_out(mesh, vertices, &self.pass_slots, SPREAD, facing);
                for (local, facing) in locals.iter_mut().zip(facing) {
                    local.influence *= facing;
                }
            }
        }
        pass.locals = locals;
    }

    /// How far each vertex of a pass would move at full influence.
    fn motions(
        &mut self,
        mesh: &Mesh,
        tool: SculptTool,
        settings: &BrushSettings,
        sample: &BrushSample,
        side: usize,
        inverted: bool,
    ) -> Vec<Motion> {
        let radius = settings.radius;
        let rate = sample.spacing.min(1.0);
        let direction = if inverted { -1.0 } else { 1.0 };
        let locals = &self.passes[side].locals;
        let vertices = &self.passes[side].vertices;
        let guide = &mut self.active.as_mut().expect("the stroke is active").guides[side];
        let mut frame = brush_frame(locals, sample);
        if matches!(tool, SculptTool::Clay | SculptTool::Flatten) {
            if let Some((_, previous)) = guide.plane.filter(|&(owner, _)| owner == tool) {
                let blend = 1.0 - 0.75_f32.powf(rate / DAB_SPACING);
                frame = BrushFrame {
                    origin: previous.origin.lerp(frame.origin, blend),
                    normal: previous
                        .normal
                        .lerp(frame.normal, blend)
                        .try_normalize()
                        .unwrap_or(frame.normal),
                };
            }
            guide.plane = Some((tool, frame));
        }
        let limited = |limited: Vec3| Motion {
            limited,
            repeated: Vec3::ZERO,
        };
        let repeated = |repeated: Vec3| Motion {
            limited: Vec3::ZERO,
            repeated,
        };
        // From a vertex to the line of the stroke, or to the center of a single dab.
        let line = guide
            .direction
            .and_then(|line| line.reject_from_normalized(frame.normal).try_normalize());
        let toward_line = |local: &Local| {
            let across = (sample.center - local.position).reject_from_normalized(frame.normal);
            line.map_or(across, |line| across.reject_from_normalized(line))
        };
        // How far the brush may move the surface.
        let peak = {
            let inward = match tool {
                SculptTool::Crease => !inverted,
                SculptTool::Draw | SculptTool::Clay | SculptTool::Inflate => inverted,
                _ => false,
            };
            let thickness = if inward {
                let direction = (tool != SculptTool::Inflate).then_some(-frame.normal);
                wall_thickness(mesh, locals, direction, radius)
            } else {
                f32::INFINITY
            };
            (radius * PEAK).min(thickness * 0.5)
        };
        match tool {
            SculptTool::Grab | SculptTool::Mask => vec![Motion::default(); locals.len()],
            SculptTool::Draw => {
                let motion = limited(frame.normal * (direction * peak));
                vec![motion; locals.len()]
            }
            SculptTool::Inflate => {
                self.pass_slots
                    .assign(vertices.iter().copied(), mesh.positions.len());
                // The normals of single vertices would turn every small bump into a big one.
                let normals = locals.iter().map(|local| local.normal).collect();
                // Inwards, the sides of a sharp edge need more room to give way to each other.
                let passes = if inverted { SPREAD * 5 } else { SPREAD };
                spread_out(mesh, vertices, &self.pass_slots, passes, normals)
                    .into_iter()
                    .zip(locals)
                    .map(|(normal, local)| {
                        let mut normal = normal.try_normalize().unwrap_or(local.normal);
                        if inverted {
                            // The sides of an edge would run into each other on the way inwards.
                            let shared = frame.normal * normal.dot(frame.normal).max(0.0);
                            normal = (normal * 0.35 + shared).normalize_or(normal);
                        }
                        limited(normal * (direction * peak))
                    })
                    .collect()
            }
            SculptTool::Clay => {
                let top = frame.origin + frame.normal * (direction * radius * 0.25);
                map_items(locals.len(), |index| {
                    let height = (top - locals[index].position).dot(frame.normal) * direction;
                    limited(frame.normal * (direction * height.clamp(0.0, peak * 1.25)))
                })
            }
            SculptTool::Crease => map_items(locals.len(), |index| {
                let local = &locals[index];
                let distance = local.position.distance(sample.center) / radius;
                // The pull reaches further than the sharp groove.
                let reach = local.falloff
                    / sharp_falloff(distance, settings.hardness).max(f32::MIN_POSITIVE);
                Motion {
                    limited: frame.normal * (-direction * peak),
                    repeated: toward_line(local) * (1.5 * rate * reach),
                }
            }),
            SculptTool::Pinch => map_items(locals.len(), |index| {
                // Spreading grows with the distance, so it needs less strength.
                let strength = if inverted { -0.8 } else { 2.5 };
                repeated(toward_line(&locals[index]) * (strength * rate))
            }),
            SculptTool::Flatten => map_items(locals.len(), |index| {
                let height = (frame.origin - locals[index].position)
                    .dot(frame.normal)
                    .clamp(-radius, radius);
                let height = if inverted {
                    (-height * rate).clamp(-radius * 0.02, radius * 0.02)
                } else {
                    height * (3.0 * rate).min(1.0)
                };
                repeated(frame.normal * height)
            }),
            SculptTool::Smooth | SculptTool::Shrink => {
                self.pass_slots
                    .assign(vertices.iter().copied(), mesh.positions.len());
                let mut movements = smoothed(mesh, vertices, &self.pass_slots, radius, rate);
                if tool == SculptTool::Smooth {
                    keep_volume(locals, &mut movements);
                }
                movements.into_iter().map(repeated).collect()
            }
        }
    }

    /// Evens out the movement where it would push neighboring vertices into each other, such as in
    /// a narrow gap or on a part that is smaller than the brush. The surface would fold there.
    fn soften_squeezes(&mut self, mesh: &Mesh, moves: &mut [(u32, Vec3)]) {
        const PASSES: usize = 8;
        /// How much shorter an edge may get before its ends start to move alike, and when they do.
        const ALLOWED: [f32; 2] = [0.15, 0.5];

        self.slots.assign(
            moves.iter().map(|&(vertex, _)| vertex),
            mesh.positions.len(),
        );
        for _ in 0..PASSES {
            let softened = map_items(moves.len(), |index| {
                let (vertex, movement) = moves[index];
                let position = mesh.positions[vertex as usize];
                let neighbors = &mesh.topology.vertex_neighbors[vertex as usize];
                let mut squeeze = 0.0_f32;
                let mut sum = Vec3::ZERO;
                for &neighbor in neighbors {
                    let other = self
                        .slots
                        .get(neighbor)
                        .map_or(Vec3::ZERO, |slot| moves[slot].1);
                    let edge = mesh.positions[neighbor as usize] - position;
                    let length = edge.length_squared().max(f32::MIN_POSITIVE);
                    squeeze = squeeze.max((movement - other).dot(edge) / length);
                    sum += other;
                }
                let weight = ((squeeze - ALLOWED[0]) / (ALLOWED[1] - ALLOWED[0])).clamp(0.0, 1.0);
                (weight > 0.0).then(|| movement.lerp(sum / neighbors.len() as f32, weight))
            });
            let mut is_even = true;
            for ((_, movement), softened) in moves.iter_mut().zip(softened) {
                if let Some(softened) = softened {
                    *movement = softened;
                    is_even = false;
                }
            }
            if is_even {
                break;
            }
        }
    }

    /// Slides vertices along the surface to where the triangles are too large, which undoes the
    /// squeezing and stretching of the brush. The shape stays the same, except where the surface is
    /// crumpled: it is smoothed there, before the next dabs make it worse.
    fn even_out(&mut self, mesh: &Mesh, sides: usize, moves: &mut [(u32, Vec3)]) {
        const STEP: f32 = 0.4;

        self.slots.assign(
            moves.iter().map(|&(vertex, _)| vertex),
            mesh.positions.len(),
        );
        for pass in &self.passes[..sides] {
            let slides = map_items(pass.vertices.len(), |index| {
                let vertex = pass.vertices[index];
                let local = &pass.locals[index];
                let topology = &mesh.topology;
                let squeezed = ((0.6 - local.quality) * 4.0).clamp(0.0, 1.0);
                let weight = (local.influence * 8.0).min(1.0) * STEP;
                if weight <= 0.0
                    || (squeezed <= 0.0 && local.flatness > SMOOTH_COSINE)
                    || topology.boundary_vertices[vertex as usize]
                    || topology.non_manifold_vertices[vertex as usize]
                {
                    return Vec3::ZERO;
                }
                let toward = |neighbors: &[u32]| {
                    neighbors
                        .iter()
                        .map(|&neighbor| mesh.positions[neighbor as usize] - local.position)
                        .sum::<Vec3>()
                        / neighbors.len() as f32
                };
                let neighbors = &topology.vertex_neighbors[vertex as usize];
                // A longer way could lead across a small triangle.
                let shortest = neighbors
                    .iter()
                    .map(|&neighbor| mesh.positions[neighbor as usize].distance(local.position))
                    .fold(f32::INFINITY, f32::min);
                let toward = |neighbors: &[u32]| toward(neighbors).clamp_length_max(shortest);
                if local.flatness > SMOOTH_COSINE {
                    let slide = toward(neighbors).reject_from_normalized(local.normal);
                    return slide * (squeezed * weight);
                }
                match sharp_neighbors(mesh, vertex).as_slice() {
                    [] => {
                        toward(neighbors).reject_from_normalized(local.normal) * (squeezed * weight)
                    }
                    // A sharp edge stays sharp, so its vertices only slide along it.
                    &[a, b] if local.flatness > 0.0 => {
                        let [a_position, b_position] =
                            [a, b].map(|end| mesh.positions[end as usize]);
                        let line = (b_position - a_position).normalize_or_zero();
                        toward(&[a, b]).project_onto_normalized(line) * (squeezed * weight)
                    }
                    _ => toward(neighbors) * weight,
                }
            });
            for (&vertex, slide) in pass.vertices.iter().zip(slides) {
                if let Some(slot) = self.slots.get(vertex) {
                    moves[slot].1 += slide;
                }
            }
        }
    }

    fn make_room_for_coverage(&mut self, vertex_count: usize) {
        if self.coverage.len() < vertex_count {
            self.coverage.resize(vertex_count, 0.0);
        }
        self.covered.grow(vertex_count);
    }

    /// Starts the coverage of a capped stroke again when it belongs to another tool or polarity.
    fn select_coverage(&mut self, tool: SculptTool, inverted: bool, vertex_count: usize) {
        self.make_room_for_coverage(vertex_count);
        let stroke = self.active.as_mut().expect("the stroke is active");
        if stroke.coverage_channel != Some((tool, inverted)) {
            stroke.coverage_channel = Some((tool, inverted));
            self.covered.reset(vertex_count);
        }
    }

    /// Raises the coverage of a vertex to `influence` and returns by how much.
    fn cover(&mut self, vertex: u32, influence: f32) -> f32 {
        let coverage = &mut self.coverage[vertex as usize];
        if self.covered.insert(vertex) {
            *coverage = 0.0;
        }
        let added = (influence - *coverage).max(0.0);
        *coverage += added;
        added
    }

    fn paint_mask(
        &mut self,
        mesh: &mut Mesh,
        proposals: &[Proposal],
        amounts: &[f32],
        direction: f32,
    ) -> bool {
        let stroke = self.active.as_mut().expect("the stroke is active");
        for (proposal, amount) in proposals.iter().zip(amounts) {
            let vertex = proposal.vertex;
            let mask = &mut mesh.mask[vertex as usize];
            let next = (*mask + direction * amount).clamp(0.0, 1.0);
            // The many small steps of a stroke never add up to exactly nothing or everything.
            let next = if (next - next.round()).abs() < 1.0e-5 {
                next.round()
            } else {
                next
            };
            if *mask == next {
                continue;
            }
            if self.saved.insert(vertex) {
                stroke.masks.push((vertex, *mask));
            }
            *mask = next;
            self.updated_vertices.push(vertex);
        }
        self.sample_committed = !self.updated_vertices.is_empty();
        self.sample_committed
    }

    /// Moves vertices, but none so far that a triangle breaks. Returns the changed faces, or nothing
    /// if no vertex moved.
    fn displace(
        &mut self,
        mesh: &mut Mesh,
        mut moves: Vec<(u32, Vec3)>,
        mover: Mover,
    ) -> Option<Vec<u32>> {
        moves.retain(|&(vertex, movement)| {
            let position = mesh.positions[vertex as usize];
            movement.is_finite() && position + movement != position
        });
        if moves.is_empty() {
            return None;
        }
        self.slots.assign(
            moves.iter().map(|&(vertex, _)| vertex),
            mesh.positions.len(),
        );
        let vertices = moves.iter().map(|&(vertex, _)| vertex).collect::<Vec<_>>();
        let faces = mesh.faces_around(&vertices);
        limit_movement(mesh, &self.slots, &mut moves, &faces);

        let stroke = self.active.as_mut().expect("the stroke is active");
        let flawed = map_items(moves.len(), |index| {
            let vertex = moves[index].0;
            vertex < stroke.first_added_vertex
                && !self.saved.contains(vertex)
                && is_folded(mesh, vertex)
        });
        for (&(vertex, _), flawed) in moves.iter().zip(flawed) {
            if flawed {
                self.flawed.insert(vertex);
            }
        }
        for &(vertex, movement) in &moves {
            let position = &mut mesh.positions[vertex as usize];
            if vertex < stroke.first_added_vertex && self.saved.insert(vertex) {
                stroke.positions.push((vertex, *position));
            }
            *position += movement;
            if mover == Mover::Brush
                && let Some(grab) = stroke.grab.as_mut()
                && let Some(slot) = self.grab_slots.get(vertex)
            {
                grab.vertices[slot].base += movement;
            }
        }
        stroke.moved = true;
        self.updated_vertices
            .extend(mesh.update_deformed_faces(&faces));
        self.sample_committed = true;
        Some(faces)
    }

    fn clear_step_outputs(&mut self) {
        self.updated_vertices.clear();
        self.sample_committed = false;
    }

    /// Relaxes the spots where the stroke has folded the surface. Everything else stays as it is,
    /// and so do spots with as many folds as before.
    fn unfold(&mut self, mesh: &mut Mesh) {
        const PASSES: usize = 24;

        let Some(stroke) = self.active.as_ref().filter(|stroke| stroke.moved) else {
            return;
        };
        let added = stroke.first_added_vertex..mesh.positions.len() as u32;
        let touched = stroke.positions.iter().map(|&(vertex, _)| vertex);
        let touched = touched.chain(added).collect::<Vec<_>>();
        self.visited.reset(mesh.positions.len());
        for &vertex in touched.iter().filter(|&&v| !self.flawed.contains(v)) {
            self.visited.insert(vertex);
        }
        let folded = map_items(touched.len(), |index| {
            self.visited.contains(touched[index]) && is_folded(mesh, touched[index])
        });
        let folded = touched.iter().zip(folded).filter(|&(_, folded)| folded);
        let mut folded = folded.map(|(&vertex, _)| vertex).collect::<Vec<_>>();
        let folded_before = folded.clone();
        // The relaxed vertices and where they were.
        let mut relaxed = Vec::<(u32, Vec3)>::new();
        self.pass_slots
            .assign(std::iter::empty(), mesh.positions.len());
        for _ in 0..PASSES {
            // The neighbors make room, but only where the stroke has been.
            let mut spots = folded.clone();
            for &vertex in &folded {
                spots.extend_from_slice(&mesh.topology.vertex_neighbors[vertex as usize]);
            }
            spots.sort_unstable();
            spots.dedup();
            spots.retain(|&vertex| {
                self.visited.contains(vertex)
                    && !mesh.topology.boundary_vertices[vertex as usize]
                    && !mesh.topology.non_manifold_vertices[vertex as usize]
            });
            let moves = map_items(spots.len(), |index| {
                let vertex = spots[index] as usize;
                let neighbors = &mesh.topology.vertex_neighbors[vertex];
                let sum = neighbors
                    .iter()
                    .map(|&neighbor| mesh.positions[neighbor as usize])
                    .sum::<Vec3>();
                let target = sum / neighbors.len() as f32 - mesh.positions[vertex];
                (spots[index], target * (0.5 * (1.0 - mesh.mask[vertex])))
            });
            for &vertex in &spots {
                if self.pass_slots.get(vertex).is_none() {
                    self.pass_slots.insert(vertex, relaxed.len() as u32);
                    relaxed.push((vertex, mesh.positions[vertex as usize]));
                }
            }
            let Some(faces) = self.displace(mesh, moves, Mover::Grab) else {
                break;
            };
            folded = faces
                .into_iter()
                .flat_map(|face| mesh.triangles[face as usize])
                .collect();
            folded.sort_unstable();
            folded.dedup();
            folded.retain(|&vertex| self.visited.contains(vertex) && is_folded(mesh, vertex));
        }

        // Connected vertices form a spot. Folds next to one belong to it, too.
        let mut spot_of = vec![u32::MAX; relaxed.len()];
        let mut balance = Vec::<i32>::new();
        for first in 0..relaxed.len() {
            if spot_of[first] != u32::MAX {
                continue;
            }
            let spot = balance.len() as u32;
            balance.push(0);
            spot_of[first] = spot;
            let mut open = vec![first];
            while let Some(slot) = open.pop() {
                for &neighbor in &mesh.topology.vertex_neighbors[relaxed[slot].0 as usize] {
                    if let Some(next) = self.pass_slots.get(neighbor)
                        && spot_of[next] == u32::MAX
                    {
                        spot_of[next] = spot;
                        open.push(next);
                    }
                }
            }
        }
        for (vertices, change) in [(&folded_before, -1), (&folded, 1)] {
            for &vertex in vertices {
                let neighbors = &mesh.topology.vertex_neighbors[vertex as usize];
                let slot = std::iter::once(&vertex)
                    .chain(neighbors)
                    .find_map(|&vertex| self.pass_slots.get(vertex));
                if let Some(slot) = slot {
                    balance[spot_of[slot] as usize] += change;
                }
            }
        }
        let restored = relaxed
            .iter()
            .zip(&spot_of)
            .filter(|&(_, &spot)| balance[spot as usize] >= 0)
            .map(|(&(vertex, position), _)| (vertex, position - mesh.positions[vertex as usize]))
            .collect();
        self.displace(mesh, restored, Mover::Grab);
    }

    /// Finishes the stroke. A stroke that moved nothing also restores the triangles.
    #[must_use]
    pub fn end_stroke(&mut self, mesh: &mut Mesh) -> StrokeOutcome {
        self.clear_step_outputs();
        self.unfold(mesh);
        let Some(stroke) = self.active.take() else {
            return StrokeOutcome::default();
        };
        let mut topology = stroke.topology;
        if !stroke.moved && !topology.is_empty() {
            for edit in topology.iter().rev() {
                mesh.revert_edit(edit);
            }
            let corners = topology
                .drain(..)
                .flat_map(|edit| edit.corners())
                .filter(|&vertex| vertex < stroke.first_added_vertex)
                .collect::<Vec<_>>();
            self.updated_vertices = mesh.update_deformed_vertices(&corners);
        }
        let positions = stroke
            .positions
            .into_iter()
            .map(|(vertex, before)| PositionChange {
                vertex,
                before,
                after: mesh.positions[vertex as usize],
            })
            .collect();
        let masks = stroke
            .masks
            .into_iter()
            .map(|(vertex, before)| MaskChange {
                vertex,
                before,
                after: mesh.mask[vertex as usize],
            })
            .collect();
        StrokeOutcome {
            edit: LocalEdit::new(positions, masks).with_topology(topology, mesh),
            warning: stroke.warning,
        }
    }
}

/// Runs on several threads if there are enough items for it to be faster.
fn map_items<T: Send>(count: usize, function: impl Fn(usize) -> T + Sync + Send) -> Vec<T> {
    if count < PARALLEL_THRESHOLD {
        (0..count).map(function).collect()
    } else {
        (0..count).into_par_iter().map(function).collect()
    }
}

/// The number of faces at which a dab stops splitting.
fn face_limit(mesh: &Mesh) -> usize {
    FACE_LIMIT.min(mesh.triangles.len() + MAX_ADDED_FACES)
}

/// The longest edge that the brush leaves as it is.
fn detail_length(settings: &BrushSettings, sample: &BrushSample) -> f32 {
    // Coordinates far from the origin cannot represent finer triangles.
    let precision = (sample.center.abs().max_element() + settings.radius) * f32::EPSILON;
    (settings.radius * DETAIL_PER_RADIUS).max(precision * 256.0)
}

/// Estimates the edge length below the brush from some of the vertices there.
fn mean_edge_length(mesh: &Mesh, vertices: &[u32]) -> Option<f32> {
    let mut sum = 0.0;
    let mut count = 0;
    for &vertex in vertices.iter().step_by((vertices.len() / 256).max(1)) {
        for &neighbor in &mesh.topology.vertex_neighbors[vertex as usize] {
            sum += mesh.positions[vertex as usize].distance(mesh.positions[neighbor as usize]);
            count += 1;
        }
    }
    (count != 0).then(|| sum / count as f32)
}

/// Whether a face at the vertex looks the other way than the surface around it.
pub(crate) fn is_folded(mesh: &Mesh, vertex: u32) -> bool {
    let normal = mesh.normals[vertex as usize];
    mesh.topology.vertex_triangles[vertex as usize]
        .iter()
        .any(|&face| {
            let [a, b, c] = mesh.triangles[face as usize].map(|v| mesh.positions[v as usize]);
            (b - a).cross(c - a).dot(normal) < 0.0
        })
}

/// The neighbors to which a vertex has a sharp edge. Along an edge of the model there are two, and
/// at a corner three or more. A crumpled surface looks like a corner everywhere.
fn sharp_neighbors(mesh: &Mesh, vertex: u32) -> SmallVec<[u32; 8]> {
    let normal = |face: u32| {
        let [a, b, c] = mesh.triangles[face as usize].map(|vertex| mesh.positions[vertex as usize]);
        (b - a).cross(c - a).normalize_or_zero()
    };
    mesh.topology.vertex_neighbors[vertex as usize]
        .iter()
        .copied()
        .filter(
            |&neighbor| match mesh.topology.faces_at_edge(vertex, neighbor) {
                &[first, second] => normal(first).dot(normal(second)) < SMOOTH_COSINE,
                _ => true,
            },
        )
        .collect()
}

/// The thickness of the object below the brush. Most of the brush has at least this much below it.
fn wall_thickness(mesh: &Mesh, locals: &[Local], direction: Option<Vec3>, radius: f32) -> f32 {
    const SAMPLES: usize = 24;

    let strongest = locals
        .iter()
        .map(|local| local.influence)
        .fold(0.0, f32::max);
    let below = locals
        .iter()
        .filter(|local| local.influence > strongest * 0.3)
        .collect::<Vec<_>>();
    let mut distances = below
        .iter()
        .step_by((below.len() / SAMPLES).max(1))
        .map(|local| {
            let direction = direction.unwrap_or(-local.normal);
            let start = local.position + direction * (radius * 1.0e-3);
            mesh.raycast(start, direction)
                .map_or(f32::INFINITY, |hit| hit.distance)
        })
        .collect::<Vec<_>>();
    distances.sort_unstable_by(f32::total_cmp);
    distances
        .get(distances.len() / 4)
        .copied()
        .unwrap_or(f32::INFINITY)
}

/// The distance of every vertex from the center of the brush along the surface.
///
/// Walks from vertex to vertex in the order of their distance, and across every triangle in a
/// straight line, so the result does not depend on the directions of the edges.
fn surface_distances(
    mesh: &Mesh,
    vertices: &[u32],
    slots: &Slots,
    sample: &BrushSample,
) -> Vec<f32> {
    let position = |vertex: u32| mesh.positions[vertex as usize];
    let mut distances = vec![f32::INFINITY; vertices.len()];
    let mut is_final = vec![false; vertices.len()];
    let mut queue = BinaryHeap::new();
    for start in mesh.triangles[sample.seed_triangle as usize] {
        if let Some(slot) = slots.get(start) {
            distances[slot] = position(start).distance(sample.center);
            // The bits of positive numbers have the same order as the numbers.
            queue.push(Reverse((distances[slot].to_bits(), slot as u32)));
        }
    }
    while let Some(Reverse((_, slot))) = queue.pop() {
        let slot = slot as usize;
        if std::mem::replace(&mut is_final[slot], true) {
            continue;
        }
        let from = vertices[slot];
        for &face in &mesh.topology.vertex_triangles[from as usize] {
            let triangle = mesh.triangles[face as usize];
            let others = match triangle {
                [a, b, c] if a == from => [b, c],
                [a, b, c] if b == from => [c, a],
                [a, b, _] => [a, b],
            };
            for [to, side] in [others, [others[1], others[0]]] {
                let Some(to_slot) = slots.get(to).filter(|&slot| !is_final[slot]) else {
                    continue;
                };
                let mut distance = distances[slot] + position(from).distance(position(to));
                if let Some(side_slot) = slots.get(side).filter(|&slot| is_final[slot]) {
                    distance = distance.min(distance_across(
                        [position(from), position(side), position(to)],
                        [distances[slot], distances[side_slot]],
                    ));
                }
                if distance < distances[to_slot] {
                    distances[to_slot] = distance;
                    queue.push(Reverse((distance.to_bits(), to_slot as u32)));
                }
            }
        }
    }
    distances
}

/// The distance of the third corner of a triangle in a straight line through the opposite edge, if
/// the distances of both ends of that edge are known.
fn distance_across([a, b, c]: [Vec3; 3], [from_a, from_b]: [f32; 2]) -> f32 {
    let edge = b - a;
    let length = edge.length();
    // The start in the plane of the triangle, on the other side of the edge.
    let along = (from_a * from_a - from_b * from_b + length * length) / (2.0 * length);
    let away = (from_a * from_a - along * along).max(0.0).sqrt();
    let corner_along = (c - a).dot(edge) / length;
    let corner_away = (c - a).cross(edge).length() / length;
    let crossing = along + (corner_along - along) * away / (away + corner_away);
    if (0.0..=length).contains(&crossing) {
        (corner_along - along).hypot(corner_away + away)
    } else {
        f32::INFINITY
    }
}

/// Averages a value with the neighbors a few times, which turns a step into a slope.
fn spread_out<T>(
    mesh: &Mesh,
    vertices: &[u32],
    slots: &Slots,
    passes: usize,
    mut values: Vec<T>,
) -> Vec<T>
where
    T: Copy + Send + Sync + Add<Output = T> + Div<f32, Output = T> + Sum,
{
    for _ in 0..passes {
        values = map_items(vertices.len(), |index| {
            let own = values[index];
            let neighbors = &mesh.topology.vertex_neighbors[vertices[index] as usize];
            let sum = neighbors
                .iter()
                .map(|&neighbor| slots.get(neighbor).map_or(own, |slot| values[slot]))
                .sum::<T>();
            (own + sum) / (neighbors.len() + 1) as f32
        });
    }
    values
}

/// The average surface below the brush.
fn brush_frame(locals: &[Local], sample: &BrushSample) -> BrushFrame {
    let mut origin = Vec3::ZERO;
    let mut normal = Vec3::ZERO;
    let mut weight_sum = 0.0;
    for local in locals {
        // Surfaces that face away, such as the back of a thin wall, do not count.
        let facing = local.normal.dot(sample.normal).max(0.0);
        let weight = local.falloff * local.area * facing * facing;
        origin += (local.position - sample.center) * weight;
        normal += local.normal * weight;
        weight_sum += weight;
    }
    BrushFrame {
        origin: if weight_sum > 0.0 {
            sample.center + origin / weight_sum
        } else {
            sample.center
        },
        normal: normal.try_normalize().unwrap_or(sample.normal),
    }
}

/// Repeatedly moves every vertex toward the average of its neighbors and returns the movements.
///
/// One pass only evens out neighboring vertices, so the number of passes grows with the number of
/// triangles below the brush.
fn smoothed(mesh: &Mesh, vertices: &[u32], slots: &Slots, radius: f32, rate: f32) -> Vec<Vec3> {
    const STEP: f32 = 0.7;
    const MAX_PASSES: f32 = 10.0;
    /// Marks a neighbor outside of the brush, which stays where it is.
    const FIXED: u32 = 1 << 31;

    let topology = &mesh.topology;
    let neighbors = map_items(vertices.len(), |index| {
        let vertex = vertices[index];
        if topology.non_manifold_vertices[vertex as usize] {
            return SmallVec::<[u32; 8]>::new();
        }
        let on_boundary = topology.boundary_vertices[vertex as usize];
        topology.vertex_neighbors[vertex as usize]
            .iter()
            // The rim of an open mesh is a line of its own, which the inside must not pull in.
            .filter(|&&neighbor| {
                !on_boundary || topology.faces_at_edge(vertex, neighbor).len() == 1
            })
            .map(|&neighbor| {
                slots
                    .get(neighbor)
                    .map_or(neighbor | FIXED, |slot| slot as u32)
            })
            .collect()
    });
    let start = map_items(vertices.len(), |index| {
        mesh.positions[vertices[index] as usize]
    });
    let edge_length = mean_edge_length(mesh, vertices).unwrap_or(radius);
    let passes = (0.026 * (radius / edge_length).powi(2) * rate / DAB_SPACING)
        .round()
        .clamp(1.0, MAX_PASSES) as usize;
    let mut positions = start.clone();
    for _ in 0..passes {
        positions = map_items(vertices.len(), |index| {
            let position = positions[index];
            let neighbors = &neighbors[index];
            if neighbors.is_empty() {
                return position;
            }
            let sum = neighbors
                .iter()
                .map(|&neighbor| {
                    if neighbor & FIXED == 0 {
                        positions[neighbor as usize]
                    } else {
                        mesh.positions[(neighbor & !FIXED) as usize]
                    }
                })
                .sum::<Vec3>();
            position.lerp(sum / neighbors.len() as f32, STEP)
        });
    }
    for (position, start) in positions.iter_mut().zip(start) {
        *position -= start;
    }
    positions
}

/// Smoothing makes round shapes smaller. This moves the smoothed vertices back by the average loss,
/// but none further than it moved itself, so that flat areas stay flat.
fn keep_volume(locals: &[Local], movements: &mut [Vec3]) {
    let mut volume = 0.0;
    let mut surface = 0.0;
    for (local, movement) in locals.iter().zip(movements.iter()) {
        let weight = local.area * local.influence;
        volume += movement.dot(local.normal) * weight;
        surface += weight;
    }
    if surface <= 0.0 {
        return;
    }
    let mean = volume / surface;
    for (local, movement) in locals.iter().zip(movements) {
        let own = movement.dot(local.normal).abs();
        *movement -= local.normal * mean.clamp(-own, own);
    }
}

/// Shortens the movement of the vertices of every triangle that would fold over or collapse. The
/// rest of the brush is not affected.
///
/// A grab may fold the surface: it moves smoothly as a whole, so dragging it back unfolds it.
/// Holding back single vertices would crumple it instead.
fn limit_movement(mesh: &mut Mesh, slots: &Slots, moves: &mut [(u32, Vec3)], faces: &[u32]) {
    /// After this many halvings a vertex stays where it is.
    const MAX_HALVINGS: u8 = 4;

    let mut halvings = Vec::new();
    let mut unchecked = faces.to_vec();
    let mut shortened = Vec::<u32>::new();
    loop {
        let folds = |&face: &u32| {
            let triangle = mesh.triangles[face as usize];
            let before = triangle.map(|vertex| mesh.positions[vertex as usize]);
            // A triangle that is already broken must not hold back the brush.
            if !positions_form_valid_triangle(before) {
                return false;
            }
            let after = triangle.map(|vertex| {
                let movement = slots.get(vertex).map_or(Vec3::ZERO, |slot| moves[slot].1);
                mesh.positions[vertex as usize] + movement
            });
            !positions_form_valid_triangle(after)
        };
        let folded = if unchecked.len() < PARALLEL_THRESHOLD {
            unchecked.iter().copied().filter(folds).collect::<Vec<_>>()
        } else {
            unchecked.par_iter().copied().filter(folds).collect()
        };
        if folded.is_empty() {
            return;
        }
        halvings.resize(moves.len(), 0_u8);
        shortened.clear();
        for vertex in folded
            .iter()
            .flat_map(|&face| mesh.triangles[face as usize])
        {
            if let Some(slot) = slots.get(vertex)
                && halvings[slot] <= MAX_HALVINGS
            {
                shortened.push(vertex);
            }
        }
        shortened.sort_unstable();
        shortened.dedup();
        if shortened.is_empty() {
            return;
        }
        for &vertex in &shortened {
            let slot = slots
                .get(vertex)
                .expect("only moved vertices are shortened");
            halvings[slot] += 1;
            if halvings[slot] > MAX_HALVINGS {
                moves[slot].1 = Vec3::ZERO;
            } else {
                moves[slot].1 *= 0.5;
            }
        }
        unchecked = mesh.faces_around(&shortened);
    }
}

/// Falls off to a point instead of a round top.
fn sharp_falloff(normalized_distance: f32, hardness: f32) -> f32 {
    let core = hardness.clamp(0.0, 0.95);
    let falloff = 1.0 - ((normalized_distance - core) / (1.0 - core)).clamp(0.0, 1.0);
    falloff * falloff
}

/// Smooth radial brush weight with an optional hard inner core.
#[must_use]
pub fn brush_falloff(normalized_distance: f32, hardness: f32) -> f32 {
    if !normalized_distance.is_finite() || normalized_distance >= 1.0 {
        return 0.0;
    }
    if normalized_distance <= 0.0 {
        return 1.0;
    }

    let hardness = hardness.clamp(0.0, 0.999_9);
    if normalized_distance <= hardness {
        return 1.0;
    }
    let t = ((normalized_distance - hardness) / (1.0 - hardness)).clamp(0.0, 1.0);
    let smoothstep = t * t * (3.0 - 2.0 * t);
    1.0 - smoothstep
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        history::{History, HistoryAction, HistoryEntry, MeshSnapshot},
        voxel_remesh::{VoxelRemeshSettings, voxel_remesh},
    };
    use glam::Vec3Swizzles;
    use std::{sync::Arc, time::Instant};

    /// A square in the XY plane around the origin.
    fn grid(cells: usize, size: f32, height: impl Fn(f32, f32) -> f32) -> Mesh {
        let row = cells + 1;
        let mut positions = Vec::with_capacity(row * row);
        for y in 0..row {
            for x in 0..row {
                let [x, y] = [x, y].map(|step| (step as f32 / cells as f32 - 0.5) * size);
                positions.push(Vec3::new(x, y, height(x, y)));
            }
        }
        let mut triangles = Vec::with_capacity(cells * cells * 2);
        for y in 0..cells {
            for x in 0..cells {
                let a = (y * row + x) as u32;
                let (b, c, d) = (a + 1, a + row as u32, a + row as u32 + 1);
                triangles.extend([[a, b, d], [a, d, c]]);
            }
        }
        Mesh::new(positions, triangles).unwrap()
    }

    fn flat(cells: usize) -> Mesh {
        grid(cells, 4.0, |_, _| 0.0)
    }

    /// A closed ball made from a cube.
    fn ball(cells: usize, radius: f32) -> Mesh {
        let mut mesh = cube(cells);
        for position in &mut mesh.positions {
            *position = position.normalize() * radius;
        }
        mesh.rebuild();
        mesh
    }

    /// A cube from -1 to 1 whose sides are divided into cells.
    fn cube(cells: usize) -> Mesh {
        let mut builder = crate::mesh::TriangleSoupBuilder::default();
        let at = |step: usize| step as f32 / cells as f32 * 2.0 - 1.0;
        for axis in 0..3 {
            for side in [-1.0, 1.0] {
                for u in 0..cells {
                    for v in 0..cells {
                        let point = |u: usize, v: usize| {
                            let mut point = Vec3::ZERO;
                            point[axis] = side;
                            point[(axis + 1) % 3] = at(u);
                            point[(axis + 2) % 3] = at(v);
                            point
                        };
                        let [a, b, c, d] = [
                            point(u, v),
                            point(u + 1, v),
                            point(u + 1, v + 1),
                            point(u, v + 1),
                        ];
                        let faces = [[a, b, c], [a, c, d]];
                        for [a, b, c] in faces {
                            builder.push_triangle(if side > 0.0 { [a, b, c] } else { [a, c, b] });
                        }
                    }
                }
            }
        }
        builder.finish().unwrap().0
    }

    fn settings(tool: SculptTool, radius: f32) -> BrushSettings {
        BrushSettings {
            radius,
            strength: tool.default_strength(),
            hardness: tool.default_hardness(),
            invert: false,
            symmetry: None,
            accumulation: if tool.can_cap() && tool != SculptTool::Clay {
                Accumulation::Capped
            } else {
                Accumulation::Accumulate
            },
            add_detail: true,
        }
    }

    /// Dabs along a line seen from +Z, like a stroke with the mouse.
    fn dabs(
        engine: &mut SculptEngine,
        mesh: &mut Mesh,
        tool: SculptTool,
        settings: &BrushSettings,
        [from, to]: [Vec3; 2],
        spacing: f32,
    ) {
        let steps = (from.distance(to) / (settings.radius * spacing)).round() as usize;
        for step in 0..=steps {
            let point = from.lerp(to, step as f32 / steps.max(1) as f32);
            if let Some(hit) = mesh.raycast(point + Vec3::Z * 100.0, Vec3::NEG_Z) {
                let sample = BrushSample::from_hit(&hit, 1.0, false, spacing);
                engine.apply_whole_sample(mesh, tool, settings, sample);
            }
        }
    }

    fn stroke(
        mesh: &mut Mesh,
        tool: SculptTool,
        settings: &BrushSettings,
        line: [Vec3; 2],
    ) -> StrokeOutcome {
        let mut engine = SculptEngine::default();
        engine.begin_stroke(mesh);
        dabs(&mut engine, mesh, tool, settings, line, DAB_SPACING);
        engine.end_stroke(mesh)
    }

    const LINE: [Vec3; 2] = [Vec3::new(-0.6, 0.0, 0.0), Vec3::new(0.6, 0.0, 0.0)];

    fn height_at(mesh: &Mesh, x: f32, y: f32) -> f32 {
        mesh.raycast(Vec3::new(x, y, 100.0), Vec3::NEG_Z)
            .unwrap()
            .position
            .z
    }

    fn volume(mesh: &Mesh) -> f64 {
        mesh.triangles
            .iter()
            .map(|triangle| {
                let [a, b, c] = triangle.map(|vertex| mesh.positions[vertex as usize].as_dvec3());
                a.dot(b.cross(c)) / 6.0
            })
            .sum()
    }

    #[test]
    fn falloff_has_stable_center_and_edge_values() {
        assert_eq!(brush_falloff(0.0, 0.3), 1.0);
        assert_eq!(brush_falloff(0.29, 0.3), 1.0);
        assert_eq!(brush_falloff(1.0, 0.3), 0.0);
        assert_eq!(brush_falloff(f32::NAN, 0.3), 0.0);
        assert!(brush_falloff(0.5, 0.0) > brush_falloff(0.7, 0.0));
    }

    #[test]
    fn draw_has_the_same_height_on_every_mesh_and_with_every_spacing() {
        for accumulation in [Accumulation::Capped, Accumulation::Accumulate] {
            let mut heights = Vec::new();
            for cells in [2, 60, 160] {
                for spacing in [DAB_SPACING, DAB_SPACING * 2.5] {
                    let mut mesh = flat(cells);
                    let settings = BrushSettings {
                        accumulation,
                        ..settings(SculptTool::Draw, 0.5)
                    };
                    let mut engine = SculptEngine::default();
                    engine.begin_stroke(&mesh);
                    dabs(
                        &mut engine,
                        &mut mesh,
                        SculptTool::Draw,
                        &settings,
                        LINE,
                        spacing,
                    );
                    let _ = engine.end_stroke(&mut mesh);
                    heights.push(height_at(&mesh, 0.0, 0.0) / settings.radius);
                }
            }
            let (low, high) = heights
                .iter()
                .fold((f32::MAX, f32::MIN), |(low, high), &height| {
                    (low.min(height), high.max(height))
                });
            assert!(low > 0.15 && high < 0.25, "{accumulation:?} {heights:?}");
            assert!(high - low < 0.1 * high, "{accumulation:?} {heights:?}");
        }
    }

    #[test]
    fn wide_gaps_between_samples_are_filled() {
        // On a surface seen from the side, a step on the screen is a long way on the surface.
        let settings = settings(SculptTool::Draw, 0.4);
        let heights = |gap: f32| {
            let mut mesh = flat(40);
            let mut engine = SculptEngine::default();
            engine.begin_stroke(&mesh);
            for step in 0..=(1.2 / (gap * settings.radius)).round() as u32 {
                let point = Vec3::new(step as f32 * gap * settings.radius - 0.6, 0.0, 1.0);
                let hit = mesh.raycast(point, Vec3::NEG_Z).unwrap();
                let sample = BrushSample::from_hit(&hit, 1.0, false, DAB_SPACING);
                engine.apply_whole_sample(&mut mesh, SculptTool::Draw, &settings, sample);
            }
            [-0.45, -0.3, -0.15, 0.0, 0.15, 0.3, 0.45].map(|x| height_at(&mesh, x, 0.0))
        };
        let expected = heights(DAB_SPACING);
        for (height, expected) in heights(0.75).into_iter().zip(expected) {
            assert!((height / expected - 1.0).abs() < 0.1, "{height} {expected}");
        }
    }

    #[test]
    fn a_stroke_that_jumps_to_another_surface_starts_anew_there() {
        let settings = settings(SculptTool::Pinch, 0.3);
        let positions = |centers: &[f32]| {
            let mut mesh = flat(40);
            let mut engine = SculptEngine::default();
            engine.begin_stroke(&mesh);
            for &x in centers {
                let hit = mesh.raycast(Vec3::new(x, 0.0, 1.0), Vec3::NEG_Z).unwrap();
                let sample = BrushSample::from_hit(&hit, 1.0, false, DAB_SPACING);
                engine.apply_whole_sample(&mut mesh, SculptTool::Pinch, &settings, sample);
            }
            mesh.positions
        };
        let (jumped, alone) = (positions(&[-1.0, 1.0]), positions(&[1.0]));
        let untouched = flat(40).positions.len();
        for (jumped, alone) in jumped[..untouched].iter().zip(&alone) {
            assert!(alone.x < 0.0 || jumped.distance(*alone) < 1.0e-5);
        }
    }

    #[test]
    fn capped_strokes_stop_at_their_peak_and_the_next_stroke_adds_to_it() {
        let mut mesh = flat(40);
        let settings = settings(SculptTool::Draw, 0.5);
        let mut engine = SculptEngine::default();
        engine.begin_stroke(&mesh);
        for _ in 0..4 {
            dabs(
                &mut engine,
                &mut mesh,
                SculptTool::Draw,
                &settings,
                LINE,
                DAB_SPACING,
            );
        }
        let _ = engine.end_stroke(&mut mesh);
        let first = height_at(&mesh, 0.0, 0.0);
        assert!((first / 0.5 - 0.2).abs() < 0.02, "{first}");
        let _ = stroke(&mut mesh, SculptTool::Draw, &settings, LINE);
        assert!(height_at(&mesh, 0.0, 0.0) > first * 1.7);
    }

    #[test]
    fn inverting_reverses_the_tools_that_can_be_inverted() {
        for (tool, sign) in [
            (SculptTool::Draw, 1.0),
            (SculptTool::Clay, 1.0),
            (SculptTool::Inflate, 1.0),
            (SculptTool::Crease, -1.0),
        ] {
            for invert in [false, true] {
                let mut mesh = flat(40);
                let settings = BrushSettings {
                    invert,
                    ..settings(tool, 0.5)
                };
                let _ = stroke(&mut mesh, tool, &settings, LINE);
                let height = height_at(&mesh, 0.0, 0.0) * if invert { -sign } else { sign };
                assert!(height > 0.05, "{tool} {invert} {height}");
            }
        }
    }

    #[test]
    fn clay_fills_low_areas_and_leaves_high_ones() {
        let step = |x: f32, _: f32| if x > 0.0 { 0.2 } else { 0.0 };
        let mut mesh = grid(80, 4.0, step);
        let settings = settings(SculptTool::Clay, 0.5);
        let _ = stroke(&mut mesh, SculptTool::Clay, &settings, LINE);
        let low = height_at(&mesh, -0.3, 0.0);
        let high = height_at(&mesh, 0.3, 0.0) - 0.2;
        assert!(low > 0.05 && high >= -1.0e-6 && low > high, "{low} {high}");
    }

    #[test]
    fn crease_is_sharp_and_equally_deep_along_the_stroke() {
        let mut mesh = flat(2);
        let settings = settings(SculptTool::Crease, 0.5);
        let _ = stroke(&mut mesh, SculptTool::Crease, &settings, LINE);
        let depths = (-8..=8)
            .map(|step| -height_at(&mesh, step as f32 * 0.05, 0.0) / settings.radius)
            .collect::<Vec<_>>();
        let mean = depths.iter().sum::<f32>() / depths.len() as f32;
        assert!(mean > 0.14, "{depths:?}");
        for depth in &depths {
            assert!((depth / mean - 1.0).abs() < 0.12, "{depths:?}");
        }
        let side = -height_at(&mesh, 0.0, 0.1) / settings.radius;
        assert!(side < mean * 0.7, "a groove must not have a flat bottom");
    }

    #[test]
    fn pinch_pulls_across_the_stroke_and_not_along_it() {
        let mut mesh = flat(80);
        let before = mesh.positions.clone();
        let settings = BrushSettings {
            add_detail: false,
            ..settings(SculptTool::Pinch, 0.5)
        };
        let _ = stroke(&mut mesh, SculptTool::Pinch, &settings, LINE);
        let (mut across, mut along) = (0.0_f32, 0.0_f32);
        for (before, after) in before.iter().zip(&mesh.positions) {
            if before.x.abs() < 0.3 && before.y.abs() < 0.4 {
                across = across.max(before.y.abs() - after.y.abs());
                along = along.max((after.x - before.x).abs());
            }
        }
        assert!(across > 0.05, "{across}");
        assert!(along < across * 0.15, "{along} {across}");
    }

    #[test]
    fn flatten_levels_bumps() {
        let bumps = |x: f32, y: f32| 0.04 * (x * 12.0).sin() * (y * 12.0).sin();
        let mut mesh = grid(80, 4.0, bumps);
        let settings = settings(SculptTool::Flatten, 0.6);
        let before = roughness(&mesh);
        let _ = stroke(&mut mesh, SculptTool::Flatten, &settings, LINE);
        assert!(roughness(&mesh) < before * 0.5);
    }

    /// The mean height difference to a flat surface around the center.
    fn roughness(mesh: &Mesh) -> f32 {
        let heights = mesh
            .positions
            .iter()
            .filter(|position| position.x.abs() < 0.3 && position.y.abs() < 0.12)
            .map(|position| position.z)
            .collect::<Vec<_>>();
        let mean = heights.iter().sum::<f32>() / heights.len() as f32;
        heights
            .iter()
            .map(|height| (height - mean).abs())
            .sum::<f32>()
            / heights.len() as f32
    }

    #[test]
    fn smooth_removes_bumps_on_coarse_and_dense_meshes() {
        for cells in [60, 150] {
            let bumps = |x: f32, y: f32| 0.03 * (x * 25.0).sin() * (y * 25.0).sin();
            let mut mesh = grid(cells, 4.0, bumps);
            let settings = settings(SculptTool::Smooth, 0.5);
            let before = roughness(&mesh);
            let _ = stroke(&mut mesh, SculptTool::Smooth, &settings, LINE);
            let after = roughness(&mesh);
            assert!(after < before * 0.4, "{cells}: {before} -> {after}");
        }
    }

    #[test]
    fn smooth_keeps_the_volume_that_shrink_removes() {
        let original = ball(16, 1.0);
        let lost = |tool| {
            let mut mesh = original.clone();
            for _ in 0..4 {
                let _ = stroke(&mut mesh, tool, &settings(tool, 0.6), LINE);
            }
            (volume(&original) - volume(&mesh)) / volume(&original)
        };
        let (smooth, shrink) = (lost(SculptTool::Smooth), lost(SculptTool::Shrink));
        assert!(smooth.abs() < 0.003, "{smooth}");
        assert!(
            shrink > 0.005 && shrink > smooth.abs() * 3.0,
            "{shrink} {smooth}"
        );
    }

    #[test]
    fn smoothing_an_edge_leaves_the_flat_sides_flat() {
        let mut mesh = cube(20);
        let line = [Vec3::new(1.0, -0.4, 0.0), Vec3::new(1.0, 0.4, 0.0)];
        let _ = stroke(
            &mut mesh,
            SculptTool::Smooth,
            &settings(SculptTool::Smooth, 0.5),
            line,
        );
        assert!(
            mesh.positions
                .iter()
                .all(|position| position.max_element() < 1.003)
        );
        assert!(height_at(&mesh, 0.99, 0.0) < 0.99);
    }

    #[test]
    fn a_far_sample_is_reached_in_single_steps() {
        let settings = settings(SculptTool::Draw, 0.3);
        let mut mesh = flat(40);
        let mut engine = SculptEngine::default();
        engine.begin_stroke(&mesh);
        let sample = |mesh: &Mesh, x: f32| {
            let hit = mesh.raycast(Vec3::new(x, 0.0, 1.0), Vec3::NEG_Z).unwrap();
            BrushSample::from_hit(&hit, 1.0, false, DAB_SPACING)
        };
        let start = sample(&mesh, 0.0);
        engine.apply_sample(
            &mut mesh,
            SculptTool::Draw,
            &settings,
            start,
            DabKind::Spatial,
        );
        assert_eq!(engine.waiting_tool(), None);
        let far = sample(&mesh, 0.25);
        engine.apply_sample(
            &mut mesh,
            SculptTool::Draw,
            &settings,
            far,
            DabKind::Spatial,
        );
        let mut steps = 1;
        while engine.waiting_tool() == Some(SculptTool::Draw) {
            assert!(engine.apply_waiting_dab(&mut mesh));
            steps += 1;
        }
        assert_eq!(steps, 6);
        assert!(!engine.apply_waiting_dab(&mut mesh));
    }

    #[test]
    fn the_end_of_a_stroke_removes_folds_but_keeps_older_ones() {
        let fold = |mesh: &Mesh, center: Vec3| {
            let vertex = (0..mesh.positions.len())
                .min_by(|&a, &b| {
                    let [a, b] = [a, b].map(|v| mesh.positions[v].distance(center));
                    a.total_cmp(&b)
                })
                .unwrap() as u32;
            (vertex, Vec3::new(0.12, 0.0, 0.0))
        };
        let folds = |mesh: &Mesh| {
            (0..mesh.positions.len() as u32)
                .filter(|&vertex| is_folded(mesh, vertex))
                .collect::<Vec<_>>()
        };
        let mut mesh = flat(40);
        let (old, movement) = fold(&mesh, Vec3::new(-0.5, 0.0, 0.0));
        mesh.positions[old as usize] += movement;
        mesh.rebuild();
        let older = folds(&mesh);
        assert!(!older.is_empty());
        let original = mesh.clone();

        let mut engine = SculptEngine::default();
        engine.begin_stroke(&mesh);
        let added = fold(&mesh, Vec3::new(0.5, 0.0, 0.0));
        engine.displace(&mut mesh, vec![added], Mover::Brush);
        assert!(folds(&mesh).len() > older.len());
        let edit = engine.end_stroke(&mut mesh).edit;
        assert_eq!(folds(&mesh), older);
        assert_eq!(
            mesh.positions[old as usize],
            original.positions[old as usize]
        );
        let _ = edit.apply_before(&mut mesh);
        assert_eq!(mesh.positions, original.positions);
    }

    /// Strokes along sharp edges once shredded them and filled the memory with triangles.
    #[test]
    fn no_tool_tears_sharp_edges_and_everything_can_be_undone() {
        let mut fin = cube(6);
        for position in &mut fin.positions {
            position.y *= 0.03;
        }
        fin.rebuild();
        for tool in SculptTool::ALL {
            // Grab follows a drag instead of a stroke.
            if tool == SculptTool::Grab {
                continue;
            }
            for invert in [false, true] {
                let mut mesh = fin.clone();
                let mut settings = settings(tool, 0.2);
                settings.invert = invert;
                let mut edits = Vec::new();
                for height in [1.0, 0.97] {
                    let line = [Vec3::new(-0.3, 0.0, height), Vec3::new(0.3, 0.0, height)];
                    edits.push(stroke(&mut mesh, tool, &settings, line).edit);
                }
                let name = format!("{tool}, inverted: {invert}");
                mesh.validate().unwrap();
                assert_eq!(mesh.topology.boundary_edge_count(), 0, "{name}");
                assert!(
                    mesh.triangles.len() < 60_000,
                    "{name} {}",
                    mesh.triangles.len()
                );
                let folded = (0..mesh.triangles.len())
                    .filter(|&face| {
                        let triangle = mesh.triangles[face];
                        let [a, b, c] = triangle.map(|vertex| mesh.positions[vertex as usize]);
                        let cross = (b - a).cross(c - a);
                        triangle
                            .iter()
                            .any(|&vertex| cross.dot(mesh.normals[vertex as usize]) < 0.0)
                    })
                    .count();
                assert!(folded * 50 < mesh.triangles.len(), "{name} {folded}");
                for edit in edits.iter().rev() {
                    let _ = edit.apply_before(&mut mesh);
                }
                assert_eq!(mesh.positions, fin.positions, "{name}");
                assert_eq!(mesh.triangles, fin.triangles, "{name}");
                assert_eq!(mesh.mask, fin.mask, "{name}");
            }
        }
    }

    /// Rounded edges of CAD files came out rippled, because their strips are far thinner than what a
    /// brush can move evenly.
    #[test]
    fn no_tool_ripples_the_thin_strips_of_a_rounded_edge() {
        let mut strips = crate::mesh::tests::rounded_edge();
        // The brush comes from above.
        strips.positions.iter_mut().for_each(|p| *p = p.zxy());
        strips.rebuild();
        let line = [Vec3::new(3.5, 0.7, 0.0), Vec3::new(5.5, 0.7, 0.0)];
        for tool in SculptTool::ALL {
            if matches!(tool, SculptTool::Grab | SculptTool::Mask) {
                continue;
            }
            for invert in [false, true] {
                let mut mesh = strips.clone();
                let mut settings = settings(tool, 0.4);
                settings.invert = invert;
                let edit = stroke(&mut mesh, tool, &settings, line).edit;
                let name = format!("{tool}, inverted: {invert}");
                assert_ne!(mesh.positions, strips.positions, "{name}");
                crate::mesh::tests::assert_consistent(&mesh);
                assert!(
                    mesh.triangles.len() < 40_000,
                    "{name} {}",
                    mesh.triangles.len()
                );
                // Ripples turn neighboring faces against each other.
                let normal = |face: u32| {
                    let corners = mesh.triangles[face as usize];
                    let [a, b, c] = corners.map(|vertex| mesh.positions[vertex as usize]);
                    (b - a).cross(c - a).normalize_or_zero()
                };
                let bent = mesh.topology.edge_faces.iter().filter(|faces| {
                    faces.len() == 2 && normal(faces[0]).dot(normal(faces[1])) < 0.5
                });
                let bent = bent.count();
                assert!(
                    bent * 500 < mesh.triangles.len(),
                    "{name} {bent} of {}",
                    mesh.triangles.len()
                );
                let _ = edit.apply_before(&mut mesh);
                assert_eq!(mesh.positions, strips.positions, "{name}");
                assert_eq!(mesh.triangles, strips.triangles, "{name}");
            }
        }
    }

    #[test]
    fn grab_follows_the_pointer_and_splits_what_it_stretches() {
        let mut mesh = cube(1);
        let settings = settings(SculptTool::Grab, 0.5);
        let mut engine = SculptEngine::default();
        engine.begin_stroke(&mesh);
        let hit = mesh.raycast(Vec3::Z * 10.0, Vec3::NEG_Z).unwrap();
        let sample = BrushSample::from_hit(&hit, 1.0, false, DAB_SPACING);
        assert!(engine.anchor_grab(&mut mesh, &settings, sample));
        let anchored_faces = mesh.triangles.len();
        for _ in 0..20 {
            assert!(engine.apply_grab_delta(&mut mesh, Vec3::new(0.0, 0.0, 0.075)));
        }
        let outcome = engine.end_stroke(&mut mesh);
        let top = height_at(&mesh, 0.0, 0.0);
        assert!((top - 2.5).abs() < 0.015, "{top}");
        assert!(mesh.triangles.len() > anchored_faces * 3 / 2);
        // The rest of the cube is still made of its large triangles.
        assert!(mesh.triangles.len() < 20_000, "{}", mesh.triangles.len());
        assert!(outcome.warning.is_none());
        let longest = mesh
            .topology
            .edges
            .iter()
            .map(|&(a, b)| [a, b].map(|vertex| mesh.positions[vertex as usize]))
            .filter(|[a, b]| a.z > 1.05 && b.z > 1.05)
            .map(|[a, b]| a.distance(b))
            .fold(0.0, f32::max);
        assert!(longest < 0.06, "{longest}");
    }

    #[test]
    fn grab_can_drag_the_surface_over_itself_and_back() {
        let mut mesh = grid(20, 4.0, |x, y| (x * 5.0).sin() * (y * 5.0).cos() * 0.1);
        let settings = settings(SculptTool::Grab, 0.5);
        let mut engine = SculptEngine::default();
        engine.begin_stroke(&mesh);
        let hit = mesh.raycast(Vec3::Z * 10.0, Vec3::NEG_Z).unwrap();
        let sample = BrushSample::from_hit(&hit, 1.0, false, DAB_SPACING);
        assert!(engine.anchor_grab(&mut mesh, &settings, sample));
        let anchored = mesh.positions.clone();
        let faces = mesh.triangles.len();
        for direction in [1.0, -1.0] {
            for _ in 0..30 {
                engine.apply_grab_delta(&mut mesh, Vec3::new(0.04 * direction, 0.0, 0.0));
            }
        }
        assert!(
            mesh.triangles.len() < faces * 4,
            "{faces} {}",
            mesh.triangles.len()
        );
        for (before, after) in anchored.iter().zip(&mesh.positions) {
            assert!(before.distance(*after) < 1.0e-3, "{before} {after}");
        }
        mesh.validate().unwrap();
        let _ = engine.end_stroke(&mut mesh);
    }

    #[test]
    fn smoothing_during_a_grab_does_not_jump_back() {
        let mut mesh = flat(40);
        let settings = settings(SculptTool::Grab, 0.5);
        let mut engine = SculptEngine::default();
        engine.begin_stroke(&mesh);
        let hit = mesh.raycast(Vec3::Z * 10.0, Vec3::NEG_Z).unwrap();
        let sample = BrushSample::from_hit(&hit, 1.0, false, DAB_SPACING);
        assert!(engine.anchor_grab(&mut mesh, &settings, sample));
        assert!(engine.apply_grab_delta(&mut mesh, Vec3::Z * 0.4));
        let smooth = super::tests::settings(SculptTool::Smooth, 0.5);
        for _ in 0..5 {
            dabs(
                &mut engine,
                &mut mesh,
                SculptTool::Smooth,
                &smooth,
                LINE,
                DAB_SPACING,
            );
        }
        let smoothed = height_at(&mesh, 0.0, 0.0);
        assert!(smoothed < 0.38, "{smoothed}");
        assert!(engine.apply_grab_delta(&mut mesh, Vec3::Z * 0.001));
        assert!((height_at(&mesh, 0.0, 0.0) - smoothed).abs() < 0.005);
        let _ = engine.end_stroke(&mut mesh);
    }

    #[test]
    fn grab_symmetry_keeps_the_middle_on_the_plane() {
        let mut mesh = flat(40);
        let settings = BrushSettings {
            symmetry: Some(SymmetryAxis::X),
            ..settings(SculptTool::Grab, 0.5)
        };
        let mut engine = SculptEngine::default();
        engine.begin_stroke(&mesh);
        let hit = mesh.raycast(Vec3::new(0.2, 0.0, 9.0), Vec3::NEG_Z).unwrap();
        let sample = BrushSample::from_hit(&hit, 1.0, false, DAB_SPACING);
        assert!(engine.anchor_grab(&mut mesh, &settings, sample));
        assert!(engine.apply_grab_delta(&mut mesh, Vec3::new(0.05, 0.0, 0.2)));
        let _ = engine.end_stroke(&mut mesh);
        assert!((height_at(&mesh, 0.2, 0.0) - height_at(&mesh, -0.2, 0.0)).abs() < 0.01);
        for position in mesh.positions.iter().filter(|p| p.x.abs() < 1.0e-4) {
            assert!(position.x.abs() < 1.0e-3);
        }
    }

    #[test]
    fn symmetry_mirrors_a_stroke_without_doubling_it_in_the_middle() {
        let mut mesh = flat(40);
        let settings = BrushSettings {
            symmetry: Some(SymmetryAxis::X),
            ..settings(SculptTool::Draw, 0.5)
        };
        let line = [Vec3::new(0.0, 0.0, 0.0), Vec3::new(1.0, 0.0, 0.0)];
        let _ = stroke(&mut mesh, SculptTool::Draw, &settings, line);
        for x in [0.0, 0.4, 0.8, 1.2] {
            let (right, left) = (height_at(&mesh, x, 0.0), height_at(&mesh, -x, 0.0));
            assert!((right - left).abs() < 0.01, "{x}: {right} {left}");
            assert!(right < 0.5 * 0.23);
        }
    }

    #[test]
    fn masks_protect_and_can_be_erased() {
        let mut mesh = flat(40);
        let mut mask = settings(SculptTool::Mask, 0.8);
        let faces = mesh.triangles.len();
        let _ = stroke(&mut mesh, SculptTool::Mask, &mask, LINE);
        assert_eq!(
            mesh.triangles.len(),
            faces,
            "painting a mask adds no triangles"
        );
        let _ = stroke(
            &mut mesh,
            SculptTool::Draw,
            &settings(SculptTool::Draw, 0.25),
            LINE,
        );
        assert!(mesh.positions.iter().all(|position| position.z == 0.0));
        assert_eq!(
            mesh.triangles.len(),
            faces,
            "a stroke without effect adds no triangles"
        );
        mask.invert = true;
        let _ = stroke(&mut mesh, SculptTool::Mask, &mask, LINE);
        assert!(mesh.mask.iter().all(|&mask| mask < 1.0e-6));
    }

    #[test]
    fn the_back_of_a_thin_wall_stays_in_place() {
        let mut mesh = cube(12);
        for position in &mut mesh.positions {
            position.z *= 0.05;
        }
        mesh.rebuild();
        for tool in [SculptTool::Draw, SculptTool::Clay, SculptTool::Inflate] {
            let mut mesh = mesh.clone();
            let line = [Vec3::new(0.6, 0.0, 0.0), Vec3::new(0.99, 0.0, 0.0)];
            let _ = stroke(&mut mesh, tool, &settings(tool, 0.4), line);
            // The effect fades out around the rim. A sudden end there would tear the surface.
            for position in mesh.positions.iter().filter(|p| p.z < -0.048) {
                let inside = position.x.abs() < 0.8 && position.y.abs() < 0.8;
                let allowed = if inside { 1.0e-6 } else { 0.01 };
                assert!((position.z + 0.05).abs() < allowed, "{tool} {position}");
            }
        }
    }

    #[test]
    fn a_folding_triangle_only_holds_back_itself() {
        let build = |spike: bool| {
            let mut mesh = flat(40);
            if spike {
                // A needle whose tip leans over, so that raising its surroundings would fold it.
                let tip = mesh.positions.len() as u32;
                mesh.positions.push(Vec3::new(0.0502, 0.0301, -1.0e-5));
                let face = mesh.nearest_triangle(Vec3::new(0.05, 0.03, 0.0)).unwrap();
                let [a, b, c] = mesh.triangles[face as usize];
                mesh.triangles[face as usize] = [a, b, tip];
                mesh.triangles.extend([[b, c, tip], [c, a, tip]]);
                mesh.rebuild();
            }
            mesh
        };
        let settings = BrushSettings {
            add_detail: false,
            ..settings(SculptTool::Pinch, 0.5)
        };
        let [plain, spiked] = [false, true].map(|spike| {
            let mut mesh = build(spike);
            let _ = stroke(&mut mesh, SculptTool::Pinch, &settings, LINE);
            mesh.positions
        });
        let far = plain
            .iter()
            .zip(&spiked)
            .filter(|(plain, _)| plain.distance(Vec3::new(0.05, 0.03, 0.0)) > 0.25);
        for (plain, spiked) in far {
            assert!(plain.distance(*spiked) < 0.01);
        }
    }

    #[test]
    fn coarse_meshes_warn_only_without_added_detail() {
        for (add_detail, tool, warns) in [
            (true, SculptTool::Draw, false),
            (false, SculptTool::Draw, true),
            (true, SculptTool::Mask, true),
        ] {
            let mut mesh = flat(2);
            let settings = BrushSettings {
                add_detail,
                ..settings(tool, 0.1)
            };
            let outcome = stroke(&mut mesh, tool, &settings, LINE);
            assert_eq!(outcome.warning.is_some(), warns, "{add_detail} {tool}");
        }
    }

    /// Small numbers that look random but are the same in every run.
    struct Noise(u32);

    impl Noise {
        fn next(&mut self) -> f32 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 17;
            self.0 ^= self.0 << 5;
            self.0 as f32 / u32::MAX as f32
        }

        fn direction(&mut self) -> Vec3 {
            let vector = Vec3::from_array(std::array::from_fn(|_| self.next() - 0.5));
            vector.try_normalize().unwrap_or(Vec3::Z)
        }
    }

    fn random_stroke(engine: &mut SculptEngine, mesh: &mut Mesh, noise: &mut Noise) -> LocalEdit {
        let tool = SculptTool::ALL[(noise.next() * 9.99) as usize];
        let settings = BrushSettings {
            invert: noise.next() < 0.3,
            strength: noise.next(),
            hardness: noise.next(),
            accumulation: if noise.next() < 0.5 {
                Accumulation::Capped
            } else {
                Accumulation::Accumulate
            },
            symmetry: (noise.next() < 0.3).then_some(SymmetryAxis::X),
            ..settings(tool, 0.2 + noise.next() * 0.6)
        };
        engine.begin_stroke(mesh);
        let view = noise.direction();
        let mut target = noise.direction() * 0.7;
        for step in 0..10 {
            let faces = mesh.triangles.len();
            let sample = mesh
                .raycast(target - view * 20.0, view)
                .map(|hit| BrushSample::from_hit(&hit, 1.0, false, DAB_SPACING));
            if tool == SculptTool::Grab {
                match sample {
                    Some(sample) if step == 0 => {
                        engine.anchor_grab(mesh, &settings, sample);
                    }
                    _ => {
                        engine.apply_grab_delta(mesh, noise.direction() * 0.15);
                    }
                }
            } else if let Some(sample) = sample {
                engine.apply_whole_sample(mesh, tool, &settings, sample);
            }
            assert!(mesh.triangles.len() <= faces + MAX_ADDED_FACES + 2);
            target += noise.direction() * 0.1;
        }
        engine.end_stroke(mesh).edit
    }

    type Editable = (Vec<Vec3>, Vec<[u32; 3]>, Vec<f32>);

    fn editable(mesh: &Mesh) -> Editable {
        (
            mesh.positions.clone(),
            mesh.triangles.clone(),
            mesh.mask.clone(),
        )
    }

    fn step(history: &mut History, mesh: &mut Mesh, undo: bool) {
        let action = if undo {
            history.undo(mesh)
        } else {
            history.redo(mesh)
        };
        match action {
            HistoryAction::Local { .. } => {}
            HistoryAction::MeshReplacement(pending) => {
                let inverse = Arc::new(MeshSnapshot::capture(mesh));
                *mesh = pending.target().restore_mesh().unwrap();
                assert!(history.complete_mesh_replacement(pending, inverse).unwrap());
            }
            HistoryAction::Empty => panic!("the history ended too early"),
        }
    }

    /// Strokes with every tool in random places, a remesh in the middle, then all of it undone and
    /// repeated. Everything has to come back exactly.
    fn random_history(mut mesh: Mesh, seed: u32) {
        let closed = mesh.topology.boundary_edge_count() == 0
            && mesh.topology.non_manifold_edge_count() == 0;
        let mut noise = Noise(seed);
        let mut engine = SculptEngine::default();
        let mut history = History::default();
        let mut states = vec![editable(&mesh)];
        for round in 0..24 {
            if round == 12 && closed {
                let source = Arc::new(MeshSnapshot::capture(&mesh));
                mesh = voxel_remesh(&mesh, VoxelRemeshSettings { resolution: 32 })
                    .unwrap()
                    .mesh;
                assert!(history.record(HistoryEntry::MeshReplacement(source)));
                engine.reset_for_mesh(&mesh);
            } else {
                let edit = random_stroke(&mut engine, &mut mesh, &mut noise);
                if edit.is_empty() {
                    continue;
                }
                assert!(history.record(HistoryEntry::Local(edit)));
            }
            mesh.validate().unwrap();
            crate::mesh::tests::assert_consistent(&mesh);
            states.push(editable(&mesh));
        }
        assert!(states.len() > 12);
        if closed {
            assert_eq!(mesh.topology.boundary_edge_count(), 0);
        }
        for expected in states.iter().rev().skip(1) {
            step(&mut history, &mut mesh, true);
            assert!(editable(&mesh) == *expected, "undo");
        }
        crate::mesh::tests::assert_consistent(&mesh);
        for expected in states.iter().skip(1) {
            step(&mut history, &mut mesh, false);
            assert!(editable(&mesh) == *expected, "redo");
        }
        crate::mesh::tests::assert_consistent(&mesh);
    }

    #[test]
    fn random_strokes_on_a_cube_can_be_undone_and_repeated() {
        random_history(cube(1), 7);
    }

    #[test]
    fn random_strokes_on_a_ball_can_be_undone_and_repeated() {
        random_history(ball(8, 1.0), 11);
    }

    #[test]
    fn random_strokes_on_an_open_mesh_can_be_undone_and_repeated() {
        random_history(grid(6, 2.0, |x, y| x * y * 0.3), 13);
    }

    #[test]
    fn random_strokes_on_a_non_manifold_mesh_can_be_undone_and_repeated() {
        let mesh = Mesh::new(
            vec![Vec3::NEG_X, Vec3::X, Vec3::Y, Vec3::NEG_Y, Vec3::Z],
            vec![[0, 1, 2], [1, 0, 3], [0, 1, 4]],
        )
        .unwrap();
        random_history(mesh, 17);
    }

    #[test]
    #[ignore = "release-mode performance envelope"]
    fn million_face_dabs() {
        let mut mesh = grid(708, 708.0, |x, y| (x * 0.1).sin() * (y * 0.1).cos());
        let mut engine = SculptEngine::default();
        engine.reset_for_document(&mesh);
        let mut time = |name: &str, tool: SculptTool, radius: f32| {
            let settings = settings(tool, radius);
            engine.begin_stroke(&mesh);
            let mut times = Vec::new();
            let mut updated = 0;
            for step in 0..24 {
                let point = Vec3::new(step as f32 * radius * DAB_SPACING, 0.0, 100.0);
                let started = Instant::now();
                let hit = mesh.raycast(point, Vec3::NEG_Z).unwrap();
                let sample = BrushSample::from_hit(&hit, 1.0, false, DAB_SPACING);
                engine.apply_whole_sample(&mut mesh, tool, &settings, sample);
                times.push(started.elapsed());
                updated = updated.max(engine.take_updated_vertices().len());
            }
            let outcome = engine.end_stroke(&mut mesh);
            let mut history = History::default();
            history.record(HistoryEntry::Local(outcome.edit));
            let started = Instant::now();
            let _ = history.undo(&mut mesh);
            let undo = started.elapsed();
            let first = times[0];
            times.sort_unstable();
            eprintln!(
                "{name} {tool}: {updated} vertices, first {first:?}, median {:?}, slowest {:?}, undo {undo:?}",
                times[times.len() / 2],
                times[times.len() - 1],
            );
        };
        for tool in SculptTool::ALL {
            if tool != SculptTool::Grab {
                time("medium", tool, 40.0);
                time("large", tool, 126.0);
                time("splitting", tool, 6.0);
            }
        }
    }
}
