use std::{
    cmp::Reverse,
    collections::VecDeque,
    f32::consts::{FRAC_PI_2, FRAC_PI_4},
    fmt,
};

use glam::{DVec3, Vec3};
use hashbrown::{HashMap, HashSet};
use rayon::prelude::*;
use smallvec::SmallVec;
use thiserror::Error;

pub type EdgeKey = (u32, u32);

const TRIANGLE_RELATIVE_EPSILON: f32 = 1.0e-12;
const BVH_LEAF_SIZE: usize = 8;
/// Edge splits add faces to a leaf until it holds this many, then the leaf is divided.
const BVH_MAX_LEAF_SIZE: usize = 16;
/// Work on fewer items than this is faster on one thread.
pub(crate) const PARALLEL_THRESHOLD: usize = 4_096;
const RAY_BARYCENTRIC_AMBIGUITY_EPSILON: f64 = 1.0e-10;

#[derive(Debug, Error, Clone, PartialEq)]
pub enum MeshError {
    #[error("vertex {index} has non-finite coordinates")]
    NonFiniteVertex { index: usize },
    #[error(
        "triangle {triangle} references vertex {index}, but the mesh has only {vertex_count} vertices"
    )]
    IndexOutOfBounds {
        triangle: usize,
        index: u32,
        vertex_count: usize,
    },
    #[error("the mesh has too many vertices for 32-bit indices")]
    TooManyVertices,
    #[error("vertex normal count {actual} does not match vertex count {expected}")]
    NormalCountMismatch { actual: usize, expected: usize },
    #[error("mask count {actual} does not match vertex count {expected}")]
    MaskCountMismatch { actual: usize, expected: usize },
    #[error("triangle {triangle} is degenerate")]
    DegenerateTriangle { triangle: usize },
    #[error("triangle {triangle} duplicates an earlier face")]
    DuplicateTriangle { triangle: usize },
    #[error("mask value {index} is non-finite or outside the inclusive range 0 to 1")]
    InvalidMask { index: usize },
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CleanupReport {
    pub removed_invalid_faces: usize,
    pub removed_degenerate_faces: usize,
    pub removed_duplicate_faces: usize,
    pub output_vertices: usize,
    pub output_triangles: usize,
    pub boundary_edges: usize,
    pub non_manifold_edges: usize,
}

impl CleanupReport {
    pub fn has_topology_warnings(self) -> bool {
        self.boundary_edges != 0 || self.non_manifold_edges != 0
    }

    pub fn removed_faces(self) -> usize {
        self.removed_invalid_faces + self.removed_degenerate_faces + self.removed_duplicate_faces
    }
}

impl fmt::Display for CleanupReport {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "{} triangles, {} vertices; {} boundary edges, {} non-manifold edges",
            self.output_triangles,
            self.output_vertices,
            self.boundary_edges,
            self.non_manifold_edges
        )?;
        let removed = self.removed_faces();
        if removed != 0 {
            write!(formatter, "; {removed} unusable faces removed")?;
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RayHit {
    pub position: Vec3,
    pub normal: Vec3,
    pub triangle: u32,
    pub distance: f32,
    pub barycentric: Vec3,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ClosestSurfacePoint {
    pub triangle: u32,
    pub point: Vec3,
    pub barycentric: Vec3,
    pub distance: f32,
}

/// The result of counting every forward intersection along a ray.
///
/// An edge or vertex hit is deliberately reported as ambiguous instead of
/// assigning ownership to one incident triangle. Callers performing parity
/// tests can retry with another deterministic direction.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct RayIntersectionCount {
    pub intersections: usize,
    pub ambiguous: bool,
}

#[derive(Clone, Debug)]
pub struct MeshBvh {
    root: u32,
    nodes: Vec<BvhNode>,
    leaf_faces: Vec<Vec<u32>>,
    triangle_leaves: Vec<u32>,
}

/// A set of indices that is cleared in constant time, so that local work never depends on the size
/// of the complete mesh.
#[derive(Clone, Debug, Default)]
pub(crate) struct Marks {
    stamps: Vec<u32>,
    current: u32,
}

impl Marks {
    /// Empties the set and makes room for indices below `len`.
    pub(crate) fn reset(&mut self, len: usize) {
        self.current = self.current.wrapping_add(1);
        if self.current == 0 {
            self.stamps.fill(0);
            self.current = 1;
        }
        self.grow(len);
    }

    /// Makes room for indices below `len` and keeps the content.
    pub(crate) fn grow(&mut self, len: usize) {
        if self.stamps.len() < len {
            self.stamps.resize(len, 0);
        }
    }

    /// Adds an index and returns whether it is new.
    pub(crate) fn insert(&mut self, index: u32) -> bool {
        let stamp = &mut self.stamps[index as usize];
        let added = *stamp != self.current;
        *stamp = self.current;
        added
    }

    pub(crate) fn contains(&self, index: u32) -> bool {
        self.current != 0 && self.stamps.get(index as usize) == Some(&self.current)
    }
}

/// Sets reused by the local refresh after a deformation.
#[derive(Clone, Debug, Default)]
struct RefreshScratch {
    faces: Marks,
    vertices: Marks,
    nodes: Marks,
}

/// Faces and edges whose vertex indices changed since the renderer last asked.
#[derive(Clone, Debug, Default)]
pub(crate) struct TopologyChanges {
    pub(crate) faces: Vec<u32>,
    pub(crate) edges: Vec<u32>,
}

impl TopologyChanges {
    pub(crate) fn is_empty(&self) -> bool {
        self.faces.is_empty() && self.edges.is_empty()
    }
}

/// One edge divided at its midpoint, with everything needed to take it back or repeat it.
#[derive(Clone, Debug, PartialEq)]
pub struct EdgeSplit {
    pub a: u32,
    pub b: u32,
    /// The vertex added at the midpoint.
    pub vertex: u32,
    /// Every face at the edge, which keeps the side of `a`, and the face added for the side of `b`.
    pub faces: SmallVec<[(u32, u32); 2]>,
}

/// The edge between two triangles, turned so that it connects their other corners.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EdgeTurn {
    faces: [u32; 2],
    /// The corners of both faces before the turn.
    before: [[u32; 3]; 2],
    after: [[u32; 3]; 2],
}

/// A vertex merged into a neighbor, which removes the thin triangles between the two. The vertex
/// stays in the list without any faces, so that no other vertex gets a new number.
#[derive(Clone, Debug, PartialEq)]
pub struct VertexMerge {
    pub kept: u32,
    pub removed: u32,
    /// The faces at both vertices and their corners, in the order in which they were removed.
    faces: SmallVec<[(u32, [u32; 3]); 2]>,
    /// The other faces of the removed vertex, which belong to the kept one now.
    moved: SmallVec<[u32; 8]>,
}

/// One change of the triangles during a stroke. A list of them can be taken back from the end.
#[derive(Clone, Debug, PartialEq)]
pub enum TopologyEdit {
    Split(EdgeSplit),
    Turn(EdgeTurn),
    Merge(VertexMerge),
}

impl TopologyEdit {
    /// Vertices whose faces include all faces that changed.
    pub fn corners(&self) -> SmallVec<[u32; 4]> {
        match self {
            Self::Split(split) => SmallVec::from_slice(&[split.a, split.b, split.vertex]),
            Self::Merge(merge) => SmallVec::from_slice(&[merge.kept, merge.removed]),
            Self::Turn(turn) => {
                let [[a, b, c], other] = turn.before;
                let mut corners = SmallVec::from_slice(&[a, b, c]);
                corners.extend(
                    other
                        .into_iter()
                        .filter(|corner| ![a, b, c].contains(corner)),
                );
                corners
            }
        }
    }
}

impl Default for MeshBvh {
    fn default() -> Self {
        Self {
            root: u32::MAX,
            nodes: Vec::new(),
            leaf_faces: Vec::new(),
            triangle_leaves: Vec::new(),
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct BvhNode {
    min: Vec3,
    max: Vec3,
    parent: u32,
    left: u32,
    right: u32,
    leaf: u32,
    depth: u32,
}

impl Default for BvhNode {
    fn default() -> Self {
        Self {
            min: Vec3::ZERO,
            max: Vec3::ZERO,
            parent: u32::MAX,
            left: u32::MAX,
            right: u32::MAX,
            leaf: u32::MAX,
            depth: 0,
        }
    }
}

impl BvhNode {
    fn is_leaf(self) -> bool {
        self.leaf != u32::MAX
    }
}

#[derive(Clone, Debug, Default)]
pub struct MeshTopology {
    pub vertex_neighbors: Vec<SmallVec<[u32; 8]>>,
    pub vertex_triangles: Vec<SmallVec<[u32; 8]>>,
    pub edges: Vec<EdgeKey>,
    /// The faces at each entry of `edges`.
    pub edge_faces: Vec<SmallVec<[u32; 2]>>,
    edge_indices: HashMap<EdgeKey, u32>,
    pub boundary_vertices: Vec<bool>,
    pub non_manifold_vertices: Vec<bool>,
    /// The number of vertices without faces, which merges leave behind.
    unused_vertices: usize,
    pub bvh: MeshBvh,
    pub(crate) changes: TopologyChanges,
    refresh: RefreshScratch,
}

impl MeshTopology {
    pub fn boundary_edge_count(&self) -> usize {
        self.edge_faces
            .iter()
            .filter(|faces| faces.len() == 1)
            .count()
    }

    pub fn non_manifold_edge_count(&self) -> usize {
        self.edge_faces
            .iter()
            .filter(|faces| faces.len() > 2)
            .count()
    }

    pub fn is_unused(&self, vertex: u32) -> bool {
        self.vertex_triangles[vertex as usize].is_empty()
    }

    /// The faces at the edge between two vertices, or none if they are not connected.
    pub fn faces_at_edge(&self, a: u32, b: u32) -> &[u32] {
        self.edge_indices
            .get(&edge_key(a, b))
            .map_or(&[], |&edge| &self.edge_faces[edge as usize])
    }

    fn push_edge(&mut self, key: EdgeKey, faces: SmallVec<[u32; 2]>) {
        let edge = self.edges.len() as u32;
        self.edges.push(key);
        self.edge_faces.push(faces);
        self.edge_indices.insert(key, edge);
        self.changes.edges.push(edge);
    }

    /// Removes an edge and moves the last edge into its place.
    fn remove_edge(&mut self, key: EdgeKey) {
        let edge = self
            .edge_indices
            .remove(&key)
            .expect("a removed edge exists");
        self.edges.swap_remove(edge as usize);
        self.edge_faces.swap_remove(edge as usize);
        if let Some(&moved) = self.edges.get(edge as usize) {
            self.edge_indices.insert(moved, edge);
            self.changes.edges.push(edge);
        }
    }

    fn rename_edge(&mut self, from: EdgeKey, to: EdgeKey) -> u32 {
        let edge = self
            .edge_indices
            .remove(&from)
            .expect("a renamed edge exists");
        self.edges[edge as usize] = to;
        self.edge_indices.insert(to, edge);
        self.changes.edges.push(edge);
        edge
    }

    fn replace_edge_face(&mut self, key: EdgeKey, from: u32, to: u32) {
        let edge = self.edge_indices[&key];
        replace_item(&mut self.edge_faces[edge as usize], from, to);
    }

    pub fn non_manifold_vertex_count(&self) -> usize {
        self.non_manifold_vertices
            .iter()
            .filter(|&&value| value)
            .count()
    }

    fn build(positions: &[Vec3], triangles: &[[u32; 3]]) -> Self {
        let mut topology = Self {
            vertex_neighbors: vec![SmallVec::new(); positions.len()],
            vertex_triangles: vec![SmallVec::new(); positions.len()],
            edges: Vec::with_capacity(triangles.len().saturating_mul(3) / 2),
            edge_faces: Vec::with_capacity(triangles.len().saturating_mul(3) / 2),
            edge_indices: HashMap::with_capacity(triangles.len().saturating_mul(3) / 2),
            boundary_vertices: vec![false; positions.len()],
            non_manifold_vertices: vec![false; positions.len()],
            ..Self::default()
        };

        for (face_index, triangle) in triangles.iter().enumerate() {
            for &vertex in triangle {
                topology.vertex_triangles[vertex as usize].push(face_index as u32);
            }
            for edge_index in 0..3 {
                let a = triangle[edge_index];
                let b = triangle[(edge_index + 1) % 3];
                topology.vertex_neighbors[a as usize].push(b);
                topology.vertex_neighbors[b as usize].push(a);
                let key = edge_key(a, b);
                let next = topology.edges.len() as u32;
                let edge = *topology.edge_indices.entry(key).or_insert(next);
                if edge == next {
                    topology.edges.push(key);
                    topology.edge_faces.push(SmallVec::new());
                }
                topology.edge_faces[edge as usize].push(face_index as u32);
            }
        }

        for neighbors in &mut topology.vertex_neighbors {
            neighbors.sort_unstable();
            neighbors.dedup();
        }

        for (&(a, b), faces) in topology.edges.iter().zip(&topology.edge_faces) {
            match faces.len() {
                1 => {
                    topology.boundary_vertices[a as usize] = true;
                    topology.boundary_vertices[b as usize] = true;
                }
                2 => {}
                _ => {
                    topology.non_manifold_vertices[a as usize] = true;
                    topology.non_manifold_vertices[b as usize] = true;
                }
            }
        }

        // Detect bow-tie vertices and invalid boundary fans, not just edges with >2 faces. Reusing
        // one face-mark array avoids allocating hash maps for every vertex on large meshes.
        let mut face_marks = vec![0_u32; triangles.len()];
        let mut mark = 0_u32;
        let mut face_queue = Vec::new();
        for vertex in 0..positions.len() {
            let incident = &topology.vertex_triangles[vertex];
            if incident.is_empty() {
                topology.unused_vertices += 1;
                continue;
            }
            let mut boundary_degree = 0;
            for &neighbor in &topology.vertex_neighbors[vertex] {
                if topology.faces_at_edge(vertex as u32, neighbor).len() == 1 {
                    boundary_degree += 1;
                }
            }
            if boundary_degree != 0 && boundary_degree != 2 {
                topology.non_manifold_vertices[vertex] = true;
            }

            mark = mark.wrapping_add(1);
            if mark == 0 {
                face_marks.fill(0);
                mark = 1;
            }
            face_queue.clear();
            face_queue.push(incident[0]);
            face_marks[incident[0] as usize] = mark;
            let mut visited_count = 0;
            while let Some(face) = face_queue.pop() {
                visited_count += 1;
                let triangle = triangles[face as usize];
                for edge_index in 0..3 {
                    let a = triangle[edge_index];
                    let b = triangle[(edge_index + 1) % 3];
                    if a != vertex as u32 && b != vertex as u32 {
                        continue;
                    }
                    let adjacent_faces = topology.faces_at_edge(a, b);
                    if adjacent_faces.len() == 2 {
                        for &neighbor_face in adjacent_faces {
                            if face_marks[neighbor_face as usize] != mark {
                                face_marks[neighbor_face as usize] = mark;
                                face_queue.push(neighbor_face);
                            }
                        }
                    }
                }
            }
            if visited_count != incident.len() {
                topology.non_manifold_vertices[vertex] = true;
            }
        }

        topology.bvh = MeshBvh::build(positions, triangles);
        topology
    }
}

#[derive(Clone, Debug, Default)]
pub struct Mesh {
    pub positions: Vec<Vec3>,
    pub triangles: Vec<[u32; 3]>,
    pub normals: Vec<Vec3>,
    pub mask: Vec<f32>,
    pub topology: MeshTopology,
}

#[derive(Default)]
pub(crate) struct TriangleSoupBuilder {
    pub(crate) positions: Vec<Vec3>,
    pub(crate) triangles: Vec<[u32; 3]>,
    vertices: HashMap<[u32; 3], u32>,
    invalid_faces: usize,
    degenerate_faces: usize,
}

impl TriangleSoupBuilder {
    /// Adds a triangle and welds its corners. Unusable triangles are only counted, so that their
    /// corners do not stay behind as stray vertices that distort the bounds.
    pub(crate) fn push_triangle(&mut self, triangle: [Vec3; 3]) {
        if !triangle.iter().all(|position| position.is_finite()) {
            self.invalid_faces += 1;
            return;
        }
        if !positions_form_valid_triangle(triangle) {
            self.degenerate_faces += 1;
            return;
        }
        let indices = triangle.map(|position| {
            // Adding zero turns -0.0 into 0.0, which is the same coordinate with other bits.
            let bits = (position + Vec3::ZERO).to_array().map(f32::to_bits);
            *self.vertices.entry(bits).or_insert_with(|| {
                self.positions.push(position);
                (self.positions.len() - 1) as u32
            })
        });
        self.triangles.push(indices);
    }

    pub(crate) fn finish(self) -> Result<(Mesh, CleanupReport), MeshError> {
        let Self {
            positions,
            triangles,
            vertices,
            invalid_faces,
            degenerate_faces,
        } = self;
        drop(vertices);
        if positions.len() > u32::MAX as usize {
            return Err(MeshError::TooManyVertices);
        }
        let unique_vertices = positions.len();
        let mut mesh = Mesh {
            positions,
            triangles,
            normals: vec![Vec3::ZERO; unique_vertices],
            mask: vec![0.0; unique_vertices],
            topology: MeshTopology::default(),
        };
        let mut report = mesh.rebuild();
        report.removed_invalid_faces += invalid_faces;
        report.removed_degenerate_faces += degenerate_faces;
        Ok((mesh, report))
    }
}

impl Mesh {
    /// Builds a mesh from already-indexed geometry without repairing or
    /// otherwise rewriting the supplied positions, triangles, or mask.
    ///
    /// This is the installation path for generated geometry whose topology has
    /// already been validated. Unlike [`Mesh::rebuild`], invalid or duplicate
    /// faces are rejected instead of being removed silently.
    pub(crate) fn from_indexed(
        positions: Vec<Vec3>,
        triangles: Vec<[u32; 3]>,
        mask: Vec<f32>,
    ) -> Result<Self, MeshError> {
        validate_positions_and_indices(&positions, &triangles)?;
        if mask.len() != positions.len() {
            return Err(MeshError::MaskCountMismatch {
                actual: mask.len(),
                expected: positions.len(),
            });
        }
        if let Some(index) = mask
            .iter()
            .position(|weight| !weight.is_finite() || !(0.0..=1.0).contains(weight))
        {
            return Err(MeshError::InvalidMask { index });
        }

        let mut unique_faces = HashSet::with_capacity(triangles.len());
        for (triangle_index, &triangle) in triangles.iter().enumerate() {
            if !triangle_is_valid(&positions, triangle) {
                return Err(MeshError::DegenerateTriangle {
                    triangle: triangle_index,
                });
            }
            if !unique_faces.insert(sorted_triangle(triangle)) {
                return Err(MeshError::DuplicateTriangle {
                    triangle: triangle_index,
                });
            }
        }

        let topology = MeshTopology::build(&positions, &triangles);
        let mut mesh = Self {
            normals: vec![Vec3::ZERO; positions.len()],
            positions,
            triangles,
            mask,
            topology,
        };
        mesh.recompute_normals_without_bvh_refit();
        Ok(mesh)
    }

    #[cfg(test)]
    pub fn new(positions: Vec<Vec3>, triangles: Vec<[u32; 3]>) -> Result<Self, MeshError> {
        validate_positions_and_indices(&positions, &triangles)?;
        let vertex_count = positions.len();
        let mut mesh = Self {
            positions,
            triangles,
            normals: vec![Vec3::ZERO; vertex_count],
            mask: vec![0.0; vertex_count],
            topology: MeshTopology::default(),
        };
        mesh.rebuild();
        Ok(mesh)
    }

    pub fn validate(&self) -> Result<(), MeshError> {
        validate_positions_and_indices(&self.positions, &self.triangles)?;
        if self.normals.len() != self.positions.len() {
            return Err(MeshError::NormalCountMismatch {
                actual: self.normals.len(),
                expected: self.positions.len(),
            });
        }
        if self.mask.len() != self.positions.len() {
            return Err(MeshError::MaskCountMismatch {
                actual: self.mask.len(),
                expected: self.positions.len(),
            });
        }
        if let Some(index) = self
            .mask
            .iter()
            .position(|weight| !weight.is_finite() || !(0.0..=1.0).contains(weight))
        {
            return Err(MeshError::InvalidMask { index });
        }
        Ok(())
    }

    /// Restores all derived data and removes unusable faces.
    ///
    /// Faces with invalid indices, non-finite coordinates, repeated vertices, negligible area,
    /// or duplicate vertex sets are removed. Public editing code may therefore mutate the geometry
    /// arrays directly and call `rebuild` before rendering or querying the mesh.
    pub fn rebuild(&mut self) -> CleanupReport {
        let mut report = CleanupReport::default();
        let vertex_count = self.positions.len();
        let mut unique_faces = HashSet::with_capacity(self.triangles.len());
        self.triangles.retain(|triangle| {
            if triangle.iter().any(|&index| index as usize >= vertex_count)
                || triangle
                    .iter()
                    .any(|&index| !self.positions[index as usize].is_finite())
            {
                report.removed_invalid_faces += 1;
                return false;
            }
            if !triangle_is_valid(&self.positions, *triangle) {
                report.removed_degenerate_faces += 1;
                return false;
            }
            let key = sorted_triangle(*triangle);
            if !unique_faces.insert(key) {
                report.removed_duplicate_faces += 1;
                return false;
            }
            true
        });

        self.mask.resize(self.positions.len(), 0.0);
        for weight in &mut self.mask {
            *weight = if weight.is_finite() {
                weight.clamp(0.0, 1.0)
            } else {
                0.0
            };
        }
        self.topology = MeshTopology::build(&self.positions, &self.triangles);
        orient_manifold_faces(&mut self.triangles, &self.topology);
        self.recompute_normals_without_bvh_refit();
        self.reserve_for_splits();

        report.output_vertices = self.positions.len();
        report.output_triangles = self.triangles.len();
        report.boundary_edges = self.topology.boundary_edge_count();
        report.non_manifold_edges = self.topology.non_manifold_edge_count();
        report
    }

    /// Makes room for a fourth more triangles. Without it, the first split of a large mesh would
    /// have to move all of it in memory in the middle of a stroke.
    fn reserve_for_splits(&mut self) {
        let vertices = self.positions.len() / 4;
        let faces = self.triangles.len() / 4;
        let edges = self.topology.edges.len() / 4;
        self.positions.reserve(vertices);
        self.normals.reserve(vertices);
        self.mask.reserve(vertices);
        self.triangles.reserve(faces);
        let topology = &mut self.topology;
        topology.vertex_neighbors.reserve(vertices);
        topology.vertex_triangles.reserve(vertices);
        topology.boundary_vertices.reserve(vertices);
        topology.non_manifold_vertices.reserve(vertices);
        topology.edges.reserve(edges);
        topology.edge_faces.reserve(edges);
        topology.edge_indices.reserve(edges);
        topology.bvh.nodes.reserve(faces / 2);
        topology.bvh.leaf_faces.reserve(faces / 4);
        topology.bvh.triangle_leaves.reserve(faces);
        let refresh = &mut topology.refresh;
        refresh.vertices.grow(self.positions.capacity());
        refresh.faces.grow(self.triangles.capacity());
        refresh.nodes.grow(topology.bvh.nodes.capacity());
    }

    fn recompute_normals_without_bvh_refit(&mut self) {
        self.normals = (0..self.positions.len() as u32)
            .into_par_iter()
            .map(|vertex| self.vertex_normal(vertex))
            .collect();
    }

    /// The average of the surrounding face normals, weighted by the angle of each face at the
    /// vertex. Splitting an edge does not change these weights, so it does not change the shading.
    fn vertex_normal(&self, vertex: u32) -> Vec3 {
        self.topology.vertex_triangles[vertex as usize]
            .iter()
            .map(|&face| {
                let triangle = self.triangles[face as usize];
                corner_normal(
                    triangle.map(|index| self.positions[index as usize]),
                    triangle,
                    vertex,
                )
            })
            .sum::<Vec3>()
            .try_normalize()
            .unwrap_or(Vec3::ZERO)
    }

    /// Whether the faces around a vertex meet at sharp angles (1) or form a smooth surface (0).
    pub(crate) fn vertex_sharpness(&self, vertex: u32) -> f32 {
        let normal = self.normals[vertex as usize];
        let smallest = self.topology.vertex_triangles[vertex as usize]
            .iter()
            .map(|&face| {
                let triangle = self.triangles[face as usize];
                face_cosine(triangle.map(|index| self.positions[index as usize]), normal)
            })
            .fold(1.0, f32::min);
        sharpness(smallest)
    }

    /// Recomputes only normals and BVH branches touched by moved vertices.
    ///
    /// Returns the complete set of vertices whose render normals changed, so
    /// the renderer can issue compact partial vertex-buffer writes.
    pub fn update_deformed_vertices(&mut self, moved_vertices: &[u32]) -> Vec<u32> {
        let faces = self.faces_around(moved_vertices);
        self.update_deformed_faces(&faces)
    }

    /// Every face with a corner in `vertices`, once.
    pub(crate) fn faces_around(&mut self, vertices: &[u32]) -> Vec<u32> {
        let topology = &mut self.topology;
        let marks = &mut topology.refresh.faces;
        marks.reset(self.triangles.len());
        let mut faces = Vec::with_capacity(vertices.len() * 2 + 8);
        for &vertex in vertices {
            for &face in topology
                .vertex_triangles
                .get(vertex as usize)
                .into_iter()
                .flatten()
            {
                if marks.insert(face) {
                    faces.push(face);
                }
            }
        }
        faces
    }

    pub(crate) fn update_deformed_faces(&mut self, affected_faces: &[u32]) -> Vec<u32> {
        if affected_faces.is_empty() {
            return Vec::new();
        }
        let marks = &mut self.topology.refresh.vertices;
        marks.reset(self.positions.len());
        let mut vertices = Vec::with_capacity(affected_faces.len());
        for &face in affected_faces {
            for vertex in self.triangles[face as usize] {
                if marks.insert(vertex) {
                    vertices.push(vertex);
                }
            }
        }

        if vertices.len() < PARALLEL_THRESHOLD {
            for &vertex in &vertices {
                self.normals[vertex as usize] = self.vertex_normal(vertex);
            }
        } else {
            let normals = vertices
                .par_iter()
                .map(|&vertex| self.vertex_normal(vertex))
                .collect::<Vec<_>>();
            for (&vertex, normal) in vertices.iter().zip(normals) {
                self.normals[vertex as usize] = normal;
            }
        }
        self.topology.bvh.refit_triangles(
            &self.positions,
            &self.triangles,
            affected_faces,
            &mut self.topology.refresh.nodes,
        );
        vertices
    }

    /// Divides an edge at its midpoint without changing the shape of the surface.
    ///
    /// Returns nothing if the coordinates are too coarse for a vertex between the two ends.
    pub(crate) fn split_edge(&mut self, a: u32, b: u32) -> Option<EdgeSplit> {
        let (a, b) = edge_key(a, b);
        let (start, end) = (self.positions[a as usize], self.positions[b as usize]);
        let middle = start.midpoint(end);
        if middle == start || middle == end {
            return None;
        }
        let faces = self.topology.faces_at_edge(a, b);
        let stays_valid = !faces.is_empty()
            && faces.iter().all(|&face| {
                let triangle = self.triangles[face as usize];
                let corners = triangle.map(|index| self.positions[index as usize]);
                let normal = (corners[1] - corners[0]).cross(corners[2] - corners[0]);
                [a, b].into_iter().all(|replaced| {
                    let half: [Vec3; 3] = std::array::from_fn(|corner| {
                        if triangle[corner] == replaced {
                            middle
                        } else {
                            corners[corner]
                        }
                    });
                    positions_form_valid_triangle(half)
                        && (half[1] - half[0]).cross(half[2] - half[0]).dot(normal) > 0.0
                })
            });
        if !stays_valid || self.positions.len() >= u32::MAX as usize {
            return None;
        }
        let first_face = self.triangles.len() as u32;
        let split = EdgeSplit {
            a,
            b,
            vertex: self.positions.len() as u32,
            faces: faces.iter().copied().zip(first_face..).collect(),
        };
        self.apply_split(&split);
        Some(split)
    }

    /// Performs a split that was valid before, in its original order.
    pub(crate) fn apply_split(&mut self, split: &EdgeSplit) {
        let &EdgeSplit { a, b, vertex, .. } = split;
        debug_assert_eq!(vertex as usize, self.positions.len());
        let (a_index, b_index) = (a as usize, b as usize);
        self.positions
            .push(self.positions[a_index].midpoint(self.positions[b_index]));
        self.mask
            .push((self.mask[a_index] + self.mask[b_index]) * 0.5);

        let topology = &mut self.topology;
        let mut neighbors = SmallVec::<[u32; 8]>::from_slice(&[a, b]);
        let mut faces = SmallVec::<[u32; 8]>::new();
        replace_item(&mut topology.vertex_neighbors[a_index], b, vertex);
        replace_item(&mut topology.vertex_neighbors[b_index], a, vertex);
        let edge = topology.rename_edge((a, b), edge_key(a, vertex));
        debug_assert_eq!(topology.edge_faces[edge as usize].len(), split.faces.len());
        topology.push_edge(
            edge_key(vertex, b),
            split.faces.iter().map(|&(_, added)| added).collect(),
        );
        for &(face, added) in &split.faces {
            let triangle = self.triangles[face as usize];
            let opposite = triangle
                .into_iter()
                .find(|&corner| corner != a && corner != b)
                .expect("a face has a corner opposite to its edge");
            self.triangles[face as usize] =
                triangle.map(|corner| if corner == b { vertex } else { corner });
            debug_assert_eq!(added as usize, self.triangles.len());
            self.triangles
                .push(triangle.map(|corner| if corner == a { vertex } else { corner }));

            replace_item(&mut topology.vertex_triangles[b_index], face, added);
            topology.vertex_triangles[opposite as usize].push(added);
            topology.vertex_neighbors[opposite as usize].push(vertex);
            faces.extend([face, added]);
            neighbors.push(opposite);
            topology.replace_edge_face(edge_key(b, opposite), face, added);
            topology.push_edge(
                edge_key(vertex, opposite),
                SmallVec::from_slice(&[face, added]),
            );
            topology.changes.faces.extend([face, added]);
            topology
                .bvh
                .add_face(&self.positions, &self.triangles, face);
        }
        topology.vertex_neighbors.push(neighbors);
        topology.vertex_triangles.push(faces);
        topology.boundary_vertices.push(split.faces.len() == 1);
        topology.non_manifold_vertices.push(split.faces.len() > 2);
        let normal = self.vertex_normal(vertex);
        self.normals.push(normal);
    }

    /// Turns badly shaped triangles into better ones, starting with `faces`. Only edges on a nearly
    /// flat part of the surface are turned, so the shape stays the same.
    ///
    /// Every turn makes the worse of two triangles better, so this always comes to an end. Returns
    /// the changed faces, whose normals and bounds the caller refreshes.
    pub(crate) fn turn_bad_edges(
        &mut self,
        mut faces: Vec<u32>,
        edits: &mut Vec<TopologyEdit>,
    ) -> Vec<u32> {
        // Most bad triangles cannot be improved, which is found out faster on all cores.
        if faces.len() >= PARALLEL_THRESHOLD / 4 {
            faces = faces
                .into_par_iter()
                .with_min_len(256)
                .filter(|&face| self.best_turn(face).is_some())
                .collect();
        }
        let mut changed = Vec::new();
        while let Some(face) = faces.pop() {
            if let Some(turn) = self.best_turn(face) {
                self.exchange_corners(turn.faces, turn.before, turn.after);
                edits.push(TopologyEdit::Turn(turn));
                faces.extend(turn.faces);
                changed.extend(turn.faces);
            }
        }
        changed
    }

    fn best_turn(&self, face: u32) -> Option<EdgeTurn> {
        const GOOD: f32 = 0.5;

        let triangle = self.triangles[face as usize];
        if self.face_quality(triangle) >= GOOD {
            return None;
        }
        triangle_edges(triangle)
            .into_iter()
            .filter_map(|(a, b)| self.possible_turn(a, b))
            .max_by(|left, right| left.1.total_cmp(&right.1))
            .map(|(turn, _)| turn)
    }

    fn face_quality(&self, triangle: [u32; 3]) -> f32 {
        triangle_quality(triangle.map(|vertex| self.positions[vertex as usize]))
    }

    /// The turn of an edge and by how much it improves the worse triangle, unless it would change
    /// the shape or makes no difference.
    fn possible_turn(&self, a: u32, b: u32) -> Option<(EdgeTurn, f32)> {
        let &[first, second] = self.topology.faces_at_edge(a, b) else {
            return None;
        };
        let before = [first, second].map(|face| self.triangles[face as usize]);
        // Put the edge first, so that the first face goes from `a` to `b` and the second one back.
        let turned = |triangle: [u32; 3], from: u32, to: u32| match triangle {
            [x, y, z] if (x, y) == (from, to) => Some(z),
            [x, y, z] if (y, z) == (from, to) => Some(x),
            [x, y, z] if (z, x) == (from, to) => Some(y),
            _ => None,
        };
        let (a, b) = if turned(before[0], a, b).is_some() {
            (a, b)
        } else {
            (b, a)
        };
        let c = turned(before[0], a, b)?;
        let d = turned(before[1], b, a)?;
        if c == d {
            return None;
        }
        let after = [[a, d, c], [d, b, c]];
        let worst =
            |faces: [[u32; 3]; 2]| self.face_quality(faces[0]).min(self.face_quality(faces[1]));
        let (old, new) = (worst(before), worst(after));
        if new < old * 1.05 + 0.01 {
            return None;
        }
        let [a_at, b_at, c_at, d_at] = [a, b, c, d].map(|vertex| self.positions[vertex as usize]);
        let cross = |[a, b, c]: [u32; 3]| {
            let [a, b, c] = [a, b, c].map(|vertex| self.positions[vertex as usize]);
            (b - a).cross(c - a)
        };
        // The distance between both edges is how far the surface moves.
        let (old_edge, new_edge) = (b_at - a_at, d_at - c_at);
        let across = old_edge.cross(new_edge).try_normalize()?;
        let gap = (c_at - a_at).dot(across).abs();
        let length = old_edge.length().max(new_edge.length());
        let normal = cross(before[0]) + cross(before[1]);
        let stays_flat = gap < length * 0.03
            && after.iter().all(|&face| {
                let cross = cross(face);
                cross.dot(normal) > 0.8 * cross.length() * normal.length()
            });
        let turn = EdgeTurn {
            faces: [first, second],
            before,
            after,
        };
        let is_free = || self.topology.faces_at_edge(c, d).is_empty();
        (stays_flat && is_free()).then_some((turn, new - old))
    }

    /// Gives two faces with a common edge other corners, which turns the edge.
    fn exchange_corners(&mut self, faces: [u32; 2], from: [[u32; 3]; 2], to: [[u32; 3]; 2]) {
        let missing = |from: [u32; 3], other: [u32; 3]| {
            from.into_iter()
                .find(|corner| !other.contains(corner))
                .expect("a turn exchanges one corner of each face")
        };
        let [first, second] = faces;
        let (first_loses, first_gains) = (missing(from[0], to[0]), missing(to[0], from[0]));
        let (second_loses, second_gains) = (missing(from[1], to[1]), missing(to[1], from[1]));
        self.triangles[first as usize] = to[0];
        self.triangles[second as usize] = to[1];

        let topology = &mut self.topology;
        topology.rename_edge(
            edge_key(first_loses, second_loses),
            edge_key(first_gains, second_gains),
        );
        topology.replace_edge_face(edge_key(first_loses, second_gains), first, second);
        topology.replace_edge_face(edge_key(second_loses, first_gains), second, first);
        let neighbors = &mut topology.vertex_neighbors;
        neighbors[first_loses as usize].retain(|vertex| *vertex != second_loses);
        neighbors[second_loses as usize].retain(|vertex| *vertex != first_loses);
        neighbors[first_gains as usize].push(second_gains);
        neighbors[second_gains as usize].push(first_gains);
        let triangles = &mut topology.vertex_triangles;
        triangles[first_loses as usize].retain(|face| *face != first);
        triangles[second_loses as usize].retain(|face| *face != second);
        triangles[first_gains as usize].push(first);
        triangles[second_gains as usize].push(second);
        topology.changes.faces.extend(faces);
    }

    /// Repeats a change that was valid before, in its original order.
    pub(crate) fn apply_edit(&mut self, edit: &TopologyEdit) {
        match edit {
            TopologyEdit::Split(split) => self.apply_split(split),
            TopologyEdit::Turn(turn) => {
                self.exchange_corners(turn.faces, turn.before, turn.after);
            }
            TopologyEdit::Merge(merge) => {
                let repeated = self.merge_vertices(merge.kept, merge.removed);
                debug_assert_eq!(repeated.faces, merge.faces);
            }
        }
    }

    /// Takes back the latest change that is still in the mesh.
    pub(crate) fn revert_edit(&mut self, edit: &TopologyEdit) {
        match edit {
            TopologyEdit::Split(split) => self.revert_split(split),
            TopologyEdit::Turn(turn) => {
                self.exchange_corners(turn.faces, turn.after, turn.before);
            }
            TopologyEdit::Merge(merge) => self.revert_merge(merge),
        }
    }

    /// Merges vertices that are much closer to each other than `target` where the triangles are
    /// far too thin, starting with `faces`. Brushes would turn such triangles into ripples.
    ///
    /// The surface moves by a small fraction of `target` at most. Well-shaped triangles stay, no
    /// matter how small they are, because they can hold details. Returns the vertices whose faces
    /// have changed, including the removed ones.
    pub(crate) fn merge_thin_faces(
        &mut self,
        mut faces: Vec<u32>,
        target: f32,
        edits: &mut Vec<TopologyEdit>,
    ) -> Vec<u32> {
        // The numbers of faces change on the way, so only vertices can wait in a list.
        faces.retain(|&face| self.thin_edge(face, target).is_some());
        let mut waiting = faces
            .iter()
            .flat_map(|&face| self.triangles[face as usize])
            .collect::<Vec<_>>();
        waiting.sort_unstable();
        waiting.dedup();
        let mut changed = Vec::new();
        while let Some(vertex) = waiting.pop() {
            let merge = self.topology.vertex_triangles[vertex as usize]
                .iter()
                .filter_map(|&face| self.thin_edge(face, target))
                .flat_map(|(a, b)| [(a, b), (b, a)])
                .filter_map(|(kept, removed)| {
                    let error = self.merge_error(kept, removed, target)?;
                    Some((error, kept, removed))
                })
                .min_by(|left, right| left.0.total_cmp(&right.0));
            if let Some((_, kept, removed)) = merge {
                let merge = self.merge_vertices(kept, removed);
                waiting.extend([kept, vertex]);
                changed.extend([kept, removed]);
                edits.push(TopologyEdit::Merge(merge));
            }
        }
        changed
    }

    /// The shortest edge of a face if the face is far too thin and the edge far too short.
    fn thin_edge(&self, face: u32, target: f32) -> Option<(u32, u32)> {
        const THIN: f32 = 0.35;
        const SHORT: f32 = 0.35;

        let triangle = self.triangles[face as usize];
        if self.face_quality(triangle) >= THIN {
            return None;
        }
        let length = |&(a, b): &(u32, u32)| {
            self.positions[a as usize].distance_squared(self.positions[b as usize])
        };
        triangle_edges(triangle)
            .into_iter()
            .min_by(|left, right| length(left).total_cmp(&length(right)))
            .filter(|edge| length(edge) < (target * SHORT).powi(2))
    }

    /// How far the merge of two neighbors would move the surface, or nothing if that would be
    /// visible or leave a hole, a fold, or faces on top of each other.
    fn merge_error(&self, kept: u32, removed: u32, target: f32) -> Option<f32> {
        /// How far the surface may move, as a fraction of the wanted edge length.
        const TOLERANCE: f32 = 0.05;

        let topology = &self.topology;
        if topology.boundary_vertices[removed as usize]
            || topology.non_manifold_vertices[removed as usize]
            || topology.non_manifold_vertices[kept as usize]
        {
            return None;
        }
        let &[first, second] = topology.faces_at_edge(kept, removed) else {
            return None;
        };
        let others = &topology.vertex_neighbors[removed as usize];
        let shared = others
            .iter()
            .filter(|vertex| topology.vertex_neighbors[kept as usize].contains(vertex));
        let opposite = [first, second].map(|face| {
            self.triangles[face as usize]
                .into_iter()
                .find(|&corner| corner != kept && corner != removed)
        });
        if shared.count() != 2
            || opposite[0] == opposite[1]
            || opposite
                .iter()
                .flatten()
                .any(|&corner| topology.vertex_neighbors[corner as usize].len() < 4)
        {
            return None;
        }

        let position = |vertex: u32| self.positions[vertex as usize];
        let (from, to) = (position(removed), position(kept));
        let limit = target * target;
        let becomes_long = others.iter().any(|&other| {
            let length = position(other).distance_squared(to);
            length > limit && length > position(other).distance_squared(from) * 1.1
        });
        if becomes_long {
            return None;
        }
        let normal = self.vertex_normal(removed);
        let mut distance = f32::INFINITY;
        for &face in &topology.vertex_triangles[removed as usize] {
            if face == first || face == second {
                continue;
            }
            let triangle = self.triangles[face as usize];
            let before = triangle.map(position);
            let after =
                triangle.map(|corner| position(if corner == removed { kept } else { corner }));
            let [old, new] =
                [before, after].map(|[a, b, c]| (b - a).cross(c - a).normalize_or_zero());
            // The direction of a very thin face says nothing about the surface.
            let turns = triangle_quality(before) > 0.05 && old.dot(new) < 0.9;
            if turns || new.dot(normal) < 0.2 || !positions_form_valid_triangle(after) {
                return None;
            }
            let (closest, _) = closest_point_on_triangle(from, after);
            distance = distance.min(closest.distance(from));
        }
        (distance <= target * TOLERANCE).then_some(distance)
    }

    /// Merges a vertex into a neighbor. Their common faces disappear.
    fn merge_vertices(&mut self, kept: u32, removed: u32) -> VertexMerge {
        let mut faces = self
            .topology
            .faces_at_edge(kept, removed)
            .iter()
            .map(|&face| (face, self.triangles[face as usize]))
            .collect::<SmallVec<[_; 2]>>();
        faces.sort_unstable_by_key(|&(face, _)| Reverse(face));
        for &(face, _) in &faces {
            self.remove_face(face);
        }
        let moved = self.topology.vertex_triangles[removed as usize].clone();
        for &face in &moved {
            self.replace_corner(face, removed, kept);
        }
        self.normals[removed as usize] = Vec3::ZERO;
        self.topology.unused_vertices += 1;
        VertexMerge {
            kept,
            removed,
            faces,
            moved,
        }
    }

    fn revert_merge(&mut self, merge: &VertexMerge) {
        for &face in &merge.moved {
            self.replace_corner(face, merge.kept, merge.removed);
        }
        for &(face, corners) in merge.faces.iter().rev() {
            self.insert_face(face, corners, merge.removed);
        }
        self.topology.unused_vertices -= 1;
    }

    /// Removes a face. The last one gets its number.
    fn remove_face(&mut self, face: u32) {
        self.detach_face(face);
        self.topology.bvh.remove_face(face);
        self.triangles.swap_remove(face as usize);
        let last = self.triangles.len() as u32;
        if face != last {
            self.renumber_face(last, face);
        }
    }

    /// Takes back the removal of a face. `beside` is a corner that still has another face.
    fn insert_face(&mut self, face: u32, corners: [u32; 3], beside: u32) {
        let last = self.triangles.len() as u32;
        if face == last {
            self.triangles.push(corners);
        } else {
            self.triangles.push(self.triangles[face as usize]);
            self.triangles[face as usize] = corners;
            self.renumber_face(face, last);
        }
        let beside = self.topology.vertex_triangles[beside as usize][0];
        self.topology.bvh.insert_face(face, beside);
        self.attach_face(face);
    }

    /// Changes the number of a face everywhere except in `triangles`, where it is up to date.
    fn renumber_face(&mut self, from: u32, to: u32) {
        let triangle = self.triangles[to as usize];
        for vertex in triangle {
            replace_item(
                &mut self.topology.vertex_triangles[vertex as usize],
                from,
                to,
            );
        }
        for (a, b) in triangle_edges(triangle) {
            self.topology.replace_edge_face(edge_key(a, b), from, to);
        }
        self.topology.changes.faces.push(to);
    }

    fn replace_corner(&mut self, face: u32, from: u32, to: u32) {
        self.detach_face(face);
        self.triangles[face as usize] =
            self.triangles[face as usize].map(|corner| if corner == from { to } else { corner });
        self.attach_face(face);
    }

    /// Removes a face from its vertices and edges, and the edges that have no other face.
    fn detach_face(&mut self, face: u32) {
        let triangle = self.triangles[face as usize];
        let topology = &mut self.topology;
        for vertex in triangle {
            topology.vertex_triangles[vertex as usize].retain(|item| *item != face);
        }
        for (a, b) in triangle_edges(triangle) {
            let key = edge_key(a, b);
            let faces = &mut topology.edge_faces[topology.edge_indices[&key] as usize];
            faces.retain(|item| *item != face);
            if faces.is_empty() {
                topology.remove_edge(key);
                topology.vertex_neighbors[a as usize].retain(|vertex| *vertex != b);
                topology.vertex_neighbors[b as usize].retain(|vertex| *vertex != a);
            }
        }
    }

    fn attach_face(&mut self, face: u32) {
        let triangle = self.triangles[face as usize];
        let topology = &mut self.topology;
        for vertex in triangle {
            topology.vertex_triangles[vertex as usize].push(face);
        }
        for (a, b) in triangle_edges(triangle) {
            let key = edge_key(a, b);
            if let Some(&edge) = topology.edge_indices.get(&key) {
                topology.edge_faces[edge as usize].push(face);
            } else {
                topology.push_edge(key, SmallVec::from_slice(&[face]));
                topology.vertex_neighbors[a as usize].push(b);
                topology.vertex_neighbors[b as usize].push(a);
            }
        }
        topology.changes.faces.push(face);
    }

    /// Takes back the latest split that is still in the mesh. The caller refreshes the normals and
    /// bounds of the remaining faces, because their corners may have moved since.
    pub(crate) fn revert_split(&mut self, split: &EdgeSplit) {
        let &EdgeSplit { a, b, vertex, .. } = split;
        debug_assert_eq!(vertex as usize + 1, self.positions.len());
        let topology = &mut self.topology;
        for &(face, added) in split.faces.iter().rev() {
            debug_assert_eq!(added as usize + 1, self.triangles.len());
            let triangle = self.triangles[face as usize];
            let opposite = triangle
                .into_iter()
                .find(|&corner| corner != a && corner != vertex)
                .expect("a face has a corner opposite to its edge");
            self.triangles[face as usize] =
                triangle.map(|corner| if corner == vertex { b } else { corner });
            self.triangles.pop();

            replace_item(&mut topology.vertex_triangles[b as usize], added, face);
            topology.vertex_triangles[opposite as usize].retain(|item| *item != added);
            topology.vertex_neighbors[opposite as usize].retain(|item| *item != vertex);
            topology.remove_edge(edge_key(vertex, opposite));
            topology.replace_edge_face(edge_key(b, opposite), added, face);
            topology.changes.faces.push(face);
            topology.bvh.remove_last_face();
        }
        topology.remove_edge(edge_key(vertex, b));
        topology.rename_edge(edge_key(a, vertex), (a, b));
        replace_item(&mut topology.vertex_neighbors[a as usize], vertex, b);
        replace_item(&mut topology.vertex_neighbors[b as usize], vertex, a);
        topology.vertex_neighbors.pop();
        topology.vertex_triangles.pop();
        topology.boundary_vertices.pop();
        topology.non_manifold_vertices.pop();
        self.positions.pop();
        self.mask.pop();
        self.normals.pop();
    }

    /// Splits edges longer than `target` until no face that is connected to `faces` and lies in the
    /// region has one, and appends the splits to `splits`.
    ///
    /// Only the longest edge of a face is ever split (Rivara's bisection), which keeps the smallest
    /// angle of every new triangle above half of the original one. That can also split faces just
    /// outside the region. It stops early when the mesh reaches `face_limit`.
    pub(crate) fn refine_region(
        &mut self,
        in_region: impl Fn(&Self, u32) -> bool,
        target: f32,
        faces: &mut Vec<u32>,
        face_limit: usize,
        splits: &mut Vec<EdgeSplit>,
    ) {
        let target_squared = target * target;
        while let Some(face) = faces.pop() {
            let triangle = self.triangles[face as usize];
            if self.longest_edge(face).0 <= target_squared || !in_region(self, face) {
                continue;
            }
            loop {
                if self.triangles.len() >= face_limit {
                    return;
                }
                let own_edge = self.longest_edge(face).1;
                let edge = self.terminal_edge(face);
                let Some(split) = self.split_edge(edge.0, edge.1) else {
                    break;
                };
                for &(kept, added) in &split.faces {
                    faces.extend([kept, added]);
                }
                splits.push(split);
                if edge == own_edge {
                    // The faces across the remaining edges may be coarse, too.
                    for (a, b) in triangle_edges(triangle) {
                        faces.extend_from_slice(self.topology.faces_at_edge(a, b));
                    }
                    break;
                }
            }
        }
    }

    pub(crate) fn face_touches_sphere(&self, face: u32, center: Vec3, radius: f32) -> bool {
        let corners = self.triangles[face as usize].map(|index| self.positions[index as usize]);
        let (closest, _) = closest_point_on_triangle(center, corners);
        closest.distance_squared(center) < radius * radius
    }

    /// Follows ever longer edges from face to face until one is the longest of all its faces.
    fn terminal_edge(&self, mut face: u32) -> EdgeKey {
        loop {
            let longest = self.longest_edge(face);
            let &[first, second] = self.topology.faces_at_edge(longest.1.0, longest.1.1) else {
                return longest.1;
            };
            let across = if first == face { second } else { first };
            if self.longest_edge(across).1 == longest.1 {
                return longest.1;
            }
            face = across;
        }
    }

    /// The squared length and key of the longest edge. The key decides between equal lengths, so
    /// that neighboring faces always agree on an order.
    fn longest_edge(&self, face: u32) -> (f32, EdgeKey) {
        triangle_edges(self.triangles[face as usize])
            .map(|(a, b)| {
                let (a, b) = edge_key(a, b);
                let length =
                    self.positions[a as usize].distance_squared(self.positions[b as usize]);
                (length, (a, b))
            })
            .into_iter()
            .max_by(|left, right| left.0.total_cmp(&right.0).then(left.1.cmp(&right.1)))
            .expect("a triangle has three edges")
    }

    pub fn vertex_count(&self) -> usize {
        self.positions.len() - self.topology.unused_vertices
    }

    /// The position of a vertex, unless it is missing, unusable, or without faces.
    pub fn used_position(&self, vertex: u32) -> Option<Vec3> {
        let position = *self.positions.get(vertex as usize)?;
        (position.is_finite() && !self.topology.is_unused(vertex)).then_some(position)
    }

    pub fn bounds(&self) -> Option<(Vec3, Vec3)> {
        let mut positions =
            (0..self.positions.len() as u32).filter_map(|vertex| self.used_position(vertex));
        let first = positions.next()?;
        let mut min = first;
        let mut max = first;
        for position in positions {
            min = min.min(position);
            max = max.max(position);
        }
        Some((min, max))
    }

    pub fn center(&self) -> Option<Vec3> {
        self.bounds().map(|(min, max)| min.midpoint(max))
    }

    pub fn raycast(&self, origin: Vec3, direction: Vec3) -> Option<RayHit> {
        let direction = direction.try_normalize()?;
        if !origin.is_finite() {
            return None;
        }
        self.topology.bvh.raycast(
            &self.positions,
            &self.triangles,
            origin,
            direction,
            &self.normals,
        )
    }

    /// Returns the nearest point on the surface, choosing the lowest triangle
    /// index when multiple faces are exactly equidistant.
    pub fn closest_surface_point(&self, point: Vec3) -> Option<ClosestSurfacePoint> {
        if !point.is_finite() {
            return None;
        }
        self.topology
            .bvh
            .closest_surface_point(&self.positions, &self.triangles, point)
    }

    pub fn nearest_triangle(&self, point: Vec3) -> Option<u32> {
        self.closest_surface_point(point)
            .map(|closest| closest.triangle)
    }

    pub(crate) fn ray_intersection_count(
        &self,
        origin: Vec3,
        direction: Vec3,
    ) -> Option<RayIntersectionCount> {
        let direction = direction.try_normalize()?;
        if !origin.is_finite() {
            return None;
        }
        Some(self.topology.bvh.ray_intersection_count(
            &self.positions,
            &self.triangles,
            origin,
            direction,
        ))
    }

    /// Collects the vertices inside a sphere that are connected to a face at its center, and the
    /// faces among them that have an edge longer than `coarse_length`.
    pub(crate) fn connected_vertices(
        &self,
        seed_triangle: u32,
        center: Vec3,
        radius: f32,
        coarse_length: f32,
        marks: &mut Marks,
        vertices: &mut Vec<u32>,
    ) -> Vec<u32> {
        let mut coarse_faces = Vec::new();
        vertices.clear();
        let Some(seed) = self.triangles.get(seed_triangle as usize) else {
            return coarse_faces;
        };
        let radius_squared = radius * radius;
        let coarse_squared = coarse_length * coarse_length;
        marks.reset(self.positions.len());
        if self.longest_edge(seed_triangle).0 > coarse_squared {
            coarse_faces.push(seed_triangle);
        }
        for &vertex in seed {
            if marks.insert(vertex)
                && self.positions[vertex as usize].distance_squared(center) < radius_squared
            {
                vertices.push(vertex);
            }
        }
        let mut next = 0;
        while let Some(&vertex) = vertices.get(next) {
            next += 1;
            for &neighbor in &self.topology.vertex_neighbors[vertex as usize] {
                if marks.insert(neighbor)
                    && self.positions[neighbor as usize].distance_squared(center) < radius_squared
                {
                    vertices.push(neighbor);
                }
            }
        }
        // The work that follows then reads memory in order.
        vertices.sort_unstable();
        let is_coarse = |vertex: &u32| {
            let position = self.positions[*vertex as usize];
            self.topology.vertex_neighbors[*vertex as usize]
                .iter()
                .any(|&neighbor| {
                    position.distance_squared(self.positions[neighbor as usize]) > coarse_squared
                })
        };
        let coarse_vertices = if coarse_length == f32::INFINITY {
            Vec::new()
        } else if vertices.len() < PARALLEL_THRESHOLD {
            vertices.iter().copied().filter(is_coarse).collect()
        } else {
            vertices.par_iter().copied().filter(is_coarse).collect()
        };
        for vertex in coarse_vertices {
            coarse_faces.extend_from_slice(&self.topology.vertex_triangles[vertex as usize]);
        }
        coarse_faces
    }
}

impl MeshBvh {
    fn build(positions: &[Vec3], triangles: &[[u32; 3]]) -> Self {
        if triangles.is_empty() {
            return Self::default();
        }
        let estimated_leaves = triangles.len().div_ceil(BVH_LEAF_SIZE);
        let mut bvh = Self {
            nodes: Vec::with_capacity(estimated_leaves.saturating_mul(2)),
            leaf_faces: Vec::with_capacity(estimated_leaves),
            triangle_leaves: vec![u32::MAX; triangles.len()],
            ..Self::default()
        };
        let centroids = triangles
            .iter()
            .map(|&triangle| triangle_centroid(positions, triangle))
            .collect::<Vec<_>>();
        let mut faces = (0..triangles.len() as u32).collect::<Vec<_>>();
        bvh.root = bvh.build_node(positions, triangles, &centroids, &mut faces, u32::MAX, 0);
        bvh
    }

    fn build_node(
        &mut self,
        positions: &[Vec3],
        triangles: &[[u32; 3]],
        centroids: &[Vec3],
        faces: &mut [u32],
        parent: u32,
        depth: u32,
    ) -> u32 {
        let node_index = self.allocate_node();
        if faces.len() <= BVH_LEAF_SIZE {
            let leaf = self.allocate_leaf(faces.to_vec());
            let (min, max) = triangle_range_bounds(positions, triangles, faces);
            self.nodes[node_index as usize] = BvhNode {
                min,
                max,
                parent,
                leaf,
                depth,
                ..BvhNode::default()
            };
            for &triangle in faces.iter() {
                self.triangle_leaves[triangle as usize] = node_index;
            }
            return node_index;
        }

        let (centroid_min, centroid_max) = centroid_range_bounds(centroids, faces);
        let extent = centroid_max - centroid_min;
        let axis = if extent.x >= extent.y && extent.x >= extent.z {
            0
        } else if extent.y >= extent.z {
            1
        } else {
            2
        };
        let middle = faces.len() / 2;
        faces.select_nth_unstable_by(middle, |&left, &right| {
            centroids[left as usize][axis].total_cmp(&centroids[right as usize][axis])
        });
        let (left_faces, right_faces) = faces.split_at_mut(middle);
        let next = depth + 1;
        let left = self.build_node(
            positions, triangles, centroids, left_faces, node_index, next,
        );
        let right = self.build_node(
            positions,
            triangles,
            centroids,
            right_faces,
            node_index,
            next,
        );
        let left_node = self.nodes[left as usize];
        let right_node = self.nodes[right as usize];
        self.nodes[node_index as usize] = BvhNode {
            min: left_node.min.min(right_node.min),
            max: left_node.max.max(right_node.max),
            parent,
            left,
            right,
            leaf: u32::MAX,
            depth,
        };
        node_index
    }

    /// Puts the last triangle, which is a part of `parent`, into the leaf of `parent`. The bounds
    /// of that leaf stay valid.
    fn add_face(&mut self, positions: &[Vec3], triangles: &[[u32; 3]], parent: u32) {
        let node = self.triangle_leaves[parent as usize];
        let face = self.triangle_leaves.len() as u32;
        self.triangle_leaves.push(node);
        let faces = &mut self.leaf_faces[self.nodes[node as usize].leaf as usize];
        faces.push(face);
        if faces.len() <= BVH_MAX_LEAF_SIZE {
            return;
        }

        let faces = std::mem::take(faces);
        let mut ordered = faces
            .iter()
            .map(|&face| (triangle_centroid(positions, triangles[face as usize]), face))
            .collect::<Vec<_>>();
        let (min, max) = ordered.iter().fold(
            (Vec3::splat(f32::INFINITY), Vec3::splat(f32::NEG_INFINITY)),
            |(min, max), &(centroid, _)| (min.min(centroid), max.max(centroid)),
        );
        let axis = (max - min).max_position();
        ordered.sort_by(|left, right| left.0[axis].total_cmp(&right.0[axis]));
        let split_node = self.nodes[node as usize];
        let middle = ordered.len() / 2;
        // The leaf of the divided node stays behind unused.
        let children = [&ordered[..middle], &ordered[middle..]].map(|part| {
            let faces = part.iter().map(|&(_, face)| face).collect::<Vec<_>>();
            let (min, max) = triangle_range_bounds(positions, triangles, &faces);
            let child = self.allocate_node();
            for &face in &faces {
                self.triangle_leaves[face as usize] = child;
            }
            let leaf = self.allocate_leaf(faces);
            self.nodes[child as usize] = BvhNode {
                min,
                max,
                parent: node,
                leaf,
                depth: split_node.depth + 1,
                ..BvhNode::default()
            };
            child
        });
        let split_node = &mut self.nodes[node as usize];
        split_node.leaf = u32::MAX;
        [split_node.left, split_node.right] = children;
    }

    /// Removes a triangle. The last one gets its number.
    fn remove_face(&mut self, face: u32) {
        let last = self.triangle_leaves.len() as u32 - 1;
        let node = self.triangle_leaves.swap_remove(face as usize);
        self.leaf_faces[self.nodes[node as usize].leaf as usize].retain(|&item| item != face);
        if face != last {
            self.renumber_in_leaf(face, last, face);
        }
    }

    /// Takes back the removal of a triangle. It joins the leaf of the triangle `beside`, whose
    /// bounds the caller refreshes.
    fn insert_face(&mut self, face: u32, beside: u32) {
        let last = self.triangle_leaves.len() as u32;
        self.triangle_leaves.push(u32::MAX);
        if face != last {
            self.triangle_leaves[last as usize] = self.triangle_leaves[face as usize];
            self.renumber_in_leaf(last, face, last);
        }
        let node = self.triangle_leaves[beside as usize];
        self.triangle_leaves[face as usize] = node;
        self.leaf_faces[self.nodes[node as usize].leaf as usize].push(face);
    }

    /// Changes the number of a triangle in the leaf that `triangle_leaves[index]` names.
    fn renumber_in_leaf(&mut self, index: u32, from: u32, to: u32) {
        let node = self.triangle_leaves[index as usize];
        let faces = &mut self.leaf_faces[self.nodes[node as usize].leaf as usize];
        if let Some(item) = faces.iter_mut().find(|item| **item == from) {
            *item = to;
        }
    }

    /// Removes the last triangle. Its leaf may stay behind empty.
    fn remove_last_face(&mut self) {
        let node = self
            .triangle_leaves
            .pop()
            .expect("a removed face is in a leaf");
        let face = self.triangle_leaves.len() as u32;
        self.leaf_faces[self.nodes[node as usize].leaf as usize].retain(|&item| item != face);
    }

    fn refit_triangles(
        &mut self,
        positions: &[Vec3],
        triangles: &[[u32; 3]],
        affected_faces: &[u32],
        marks: &mut Marks,
    ) {
        if affected_faces.is_empty() {
            return;
        }
        marks.reset(self.nodes.len());
        let mut leaves = Vec::new();
        // Children lie deeper than their parent, so going up by depth refits every node once.
        let mut ancestors = Vec::<Vec<u32>>::new();
        for &face in affected_faces {
            let leaf = self.triangle_leaves[face as usize];
            if !marks.insert(leaf) {
                continue;
            }
            leaves.push(leaf);
            let mut ancestor = self.nodes[leaf as usize].parent;
            while ancestor != u32::MAX && marks.insert(ancestor) {
                let node = self.nodes[ancestor as usize];
                let depth = node.depth as usize;
                if ancestors.len() <= depth {
                    ancestors.resize_with(depth + 1, Vec::new);
                }
                ancestors[depth].push(ancestor);
                ancestor = node.parent;
            }
        }
        let leaf_bounds = |&leaf: &u32| {
            let faces = &self.leaf_faces[self.nodes[leaf as usize].leaf as usize];
            triangle_range_bounds(positions, triangles, faces)
        };
        let bounds = if affected_faces.len() < PARALLEL_THRESHOLD {
            leaves.iter().map(leaf_bounds).collect::<Vec<_>>()
        } else {
            leaves.par_iter().map(leaf_bounds).collect()
        };
        for (&leaf, (min, max)) in leaves.iter().zip(bounds) {
            self.nodes[leaf as usize].min = min;
            self.nodes[leaf as usize].max = max;
        }
        for &node in ancestors.iter().rev().flatten() {
            let current = self.nodes[node as usize];
            let left = self.nodes[current.left as usize];
            let right = self.nodes[current.right as usize];
            self.nodes[node as usize].min = left.min.min(right.min);
            self.nodes[node as usize].max = left.max.max(right.max);
        }
    }

    fn allocate_node(&mut self) -> u32 {
        let node = self.nodes.len() as u32;
        self.nodes.push(BvhNode::default());
        node
    }

    fn allocate_leaf(&mut self, faces: Vec<u32>) -> u32 {
        let leaf = self.leaf_faces.len() as u32;
        self.leaf_faces.push(faces);
        leaf
    }

    fn raycast(
        &self,
        positions: &[Vec3],
        triangles: &[[u32; 3]],
        origin: Vec3,
        direction: Vec3,
        normals: &[Vec3],
    ) -> Option<RayHit> {
        if self.root == u32::MAX {
            return None;
        }
        let mut stack = SmallVec::<[u32; 64]>::new();
        stack.push(self.root);
        let mut best: Option<RayHit> = None;
        while let Some(node_index) = stack.pop() {
            let node = self.nodes[node_index as usize];
            let max_distance = best.map_or(f32::INFINITY, |hit| hit.distance);
            let Some(near) = ray_aabb(origin, direction, node.min, node.max) else {
                continue;
            };
            if near > max_distance {
                continue;
            }
            if node.is_leaf() {
                for &triangle_index in &self.leaf_faces[node.leaf as usize] {
                    let triangle = triangles[triangle_index as usize];
                    let vertices = triangle.map(|index| positions[index as usize]);
                    let Some((distance, barycentric)) = ray_triangle(origin, direction, vertices)
                    else {
                        continue;
                    };
                    if distance >= best.map_or(f32::INFINITY, |hit| hit.distance) {
                        continue;
                    }
                    let position = origin + direction * distance;
                    let interpolated = normals[triangle[0] as usize] * barycentric.x
                        + normals[triangle[1] as usize] * barycentric.y
                        + normals[triangle[2] as usize] * barycentric.z;
                    let mut normal = interpolated.try_normalize().unwrap_or_else(|| {
                        (vertices[1] - vertices[0])
                            .cross(vertices[2] - vertices[0])
                            .normalize_or_zero()
                    });
                    if normal.dot(direction) > 0.0 {
                        normal = -normal;
                    }
                    best = Some(RayHit {
                        position,
                        normal,
                        triangle: triangle_index,
                        distance,
                        barycentric,
                    });
                }
            } else {
                let left = self.nodes[node.left as usize];
                let right = self.nodes[node.right as usize];
                let left_near = ray_aabb(origin, direction, left.min, left.max);
                let right_near = ray_aabb(origin, direction, right.min, right.max);
                match (left_near, right_near) {
                    (Some(left_distance), Some(right_distance)) => {
                        if left_distance < right_distance {
                            stack.push(node.right);
                            stack.push(node.left);
                        } else {
                            stack.push(node.left);
                            stack.push(node.right);
                        }
                    }
                    (Some(_), None) => stack.push(node.left),
                    (None, Some(_)) => stack.push(node.right),
                    (None, None) => {}
                }
            }
        }
        best
    }

    fn closest_surface_point(
        &self,
        positions: &[Vec3],
        triangles: &[[u32; 3]],
        point: Vec3,
    ) -> Option<ClosestSurfacePoint> {
        if self.root == u32::MAX {
            return None;
        }
        let mut stack = SmallVec::<[u32; 64]>::new();
        stack.push(self.root);
        let mut best = None;
        let mut best_distance_squared = f32::INFINITY;
        while let Some(node_index) = stack.pop() {
            let node = self.nodes[node_index as usize];
            if point_aabb_distance_squared(point, node.min, node.max) > best_distance_squared {
                continue;
            }
            if node.is_leaf() {
                for &triangle_index in &self.leaf_faces[node.leaf as usize] {
                    let triangle = triangles[triangle_index as usize];
                    let vertices = triangle.map(|index| positions[index as usize]);
                    let (surface_point, barycentric) = closest_point_on_triangle(point, vertices);
                    let distance_squared = point.distance_squared(surface_point);
                    let replaces_best = distance_squared < best_distance_squared
                        || (distance_squared == best_distance_squared
                            && best.is_none_or(|closest: ClosestSurfacePoint| {
                                triangle_index < closest.triangle
                            }));
                    if replaces_best {
                        best_distance_squared = distance_squared;
                        best = Some(ClosestSurfacePoint {
                            triangle: triangle_index,
                            point: surface_point,
                            barycentric,
                            distance: distance_squared.sqrt(),
                        });
                    }
                }
            } else {
                let left = self.nodes[node.left as usize];
                let right = self.nodes[node.right as usize];
                let left_distance = point_aabb_distance_squared(point, left.min, left.max);
                let right_distance = point_aabb_distance_squared(point, right.min, right.max);
                if left_distance < right_distance {
                    if right_distance <= best_distance_squared {
                        stack.push(node.right);
                    }
                    if left_distance <= best_distance_squared {
                        stack.push(node.left);
                    }
                } else {
                    if left_distance <= best_distance_squared {
                        stack.push(node.left);
                    }
                    if right_distance <= best_distance_squared {
                        stack.push(node.right);
                    }
                }
            }
        }
        best
    }

    fn ray_intersection_count(
        &self,
        positions: &[Vec3],
        triangles: &[[u32; 3]],
        origin: Vec3,
        direction: Vec3,
    ) -> RayIntersectionCount {
        if self.root == u32::MAX {
            return RayIntersectionCount::default();
        }

        let mut result = RayIntersectionCount::default();
        let mut stack = SmallVec::<[u32; 64]>::new();
        stack.push(self.root);
        while let Some(node_index) = stack.pop() {
            let node = self.nodes[node_index as usize];
            if ray_aabb(origin, direction, node.min, node.max).is_none() {
                continue;
            }
            if node.is_leaf() {
                for &triangle_index in &self.leaf_faces[node.leaf as usize] {
                    let triangle = triangles[triangle_index as usize];
                    let vertices = triangle.map(|index| positions[index as usize]);
                    match ray_triangle_for_parity(origin, direction, vertices) {
                        ParityRayIntersection::Miss => {}
                        ParityRayIntersection::Ambiguous => result.ambiguous = true,
                        ParityRayIntersection::Hit {
                            distance,
                            minimum_barycentric,
                        } => {
                            result.intersections += 1;
                            result.ambiguous |= distance == 0.0
                                || minimum_barycentric <= RAY_BARYCENTRIC_AMBIGUITY_EPSILON;
                        }
                    }
                }
            } else {
                stack.push(node.left);
                stack.push(node.right);
            }
        }
        result
    }
}

fn validate_positions_and_indices(
    positions: &[Vec3],
    triangles: &[[u32; 3]],
) -> Result<(), MeshError> {
    if positions.len() > u32::MAX as usize {
        return Err(MeshError::TooManyVertices);
    }
    for (index, position) in positions.iter().enumerate() {
        if !position.is_finite() {
            return Err(MeshError::NonFiniteVertex { index });
        }
    }
    for (triangle_index, triangle) in triangles.iter().enumerate() {
        for &index in triangle {
            if index as usize >= positions.len() {
                return Err(MeshError::IndexOutOfBounds {
                    triangle: triangle_index,
                    index,
                    vertex_count: positions.len(),
                });
            }
        }
    }
    Ok(())
}

fn edge_key(a: u32, b: u32) -> EdgeKey {
    if a < b { (a, b) } else { (b, a) }
}

fn sorted_triangle(mut triangle: [u32; 3]) -> [u32; 3] {
    triangle.sort_unstable();
    triangle
}

fn triangle_edges([a, b, c]: [u32; 3]) -> [(u32, u32); 3] {
    [(a, b), (b, c), (c, a)]
}

fn replace_item<A: smallvec::Array<Item = u32>>(items: &mut SmallVec<A>, from: u32, to: u32) {
    if let Some(item) = items.iter_mut().find(|item| **item == from) {
        *item = to;
    }
}

/// The same normals and sharpness as those of a [`Mesh`], from triangles alone.
pub(crate) fn soup_shading(positions: &[Vec3], triangles: &[[u32; 3]]) -> Vec<(Vec3, f32)> {
    let corners = |triangle: [u32; 3]| triangle.map(|index| positions[index as usize]);
    let mut shading = vec![(Vec3::ZERO, 1.0_f32); positions.len()];
    for &triangle in triangles {
        for vertex in triangle {
            shading[vertex as usize].0 += corner_normal(corners(triangle), triangle, vertex);
        }
    }
    for (normal, _) in &mut shading {
        *normal = normal.normalize_or_zero();
    }
    for &triangle in triangles {
        for vertex in triangle {
            let (normal, cosine) = &mut shading[vertex as usize];
            *cosine = cosine.min(face_cosine(corners(triangle), *normal));
        }
    }
    for (_, cosine) in &mut shading {
        *cosine = sharpness(*cosine);
    }
    shading
}

/// The shape of a triangle: 1 if all sides are equal, 0 if it has no area.
pub(crate) fn triangle_quality([a, b, c]: [Vec3; 3]) -> f32 {
    let edges = (b - a).length_squared() + (c - a).length_squared() + (c - b).length_squared();
    (b - a).cross(c - a).length() * 3.464 / edges.max(f32::MIN_POSITIVE)
}

/// The cosine of the angle between a face and a vertex normal.
fn face_cosine([a, b, c]: [Vec3; 3], normal: Vec3) -> f32 {
    let cross = (b - a).cross(c - a);
    cross.dot(normal) / cross.length().max(f32::MIN_POSITIVE)
}

/// 0 while all faces around a vertex are within 30 degrees of its normal, 1 from 42 degrees on.
/// The corners of a cube have 55 degrees and its edges 45.
fn sharpness(smallest_cosine: f32) -> f32 {
    const SMOOTH: f32 = 0.866;
    const SHARP: f32 = 0.743;
    ((SMOOTH - smallest_cosine) / (SMOOTH - SHARP)).clamp(0.0, 1.0)
}

/// The unit normal of a face, scaled by its angle at one of its corners.
fn corner_normal(corners: [Vec3; 3], triangle: [u32; 3], vertex: u32) -> Vec3 {
    // Which corner it is cannot be predicted, so searching for it would be slow.
    let corner = usize::from(triangle[1] == vertex) + 2 * usize::from(triangle[2] == vertex);
    let [origin, first, second] =
        [[0, 1, 2], [1, 2, 0], [2, 0, 1], [0, 1, 2]][corner & 3].map(|corner| corners[corner]);
    let (first, second) = (first - origin, second - origin);
    let cross = first.cross(second);
    let area = cross.length();
    if !(area > 0.0 && area.is_finite()) {
        return Vec3::ZERO;
    }
    cross * (corner_angle(area, first.dot(second)) / area)
}

/// `sine.atan2(cosine)` for a positive sine, to within 0.00001. The normals of a large brush need
/// hundreds of thousands of these, and the exact function is several times slower.
fn corner_angle(sine: f32, cosine: f32) -> f32 {
    let flat = cosine.abs();
    let ratio = sine.min(flat) / sine.max(flat);
    let square = ratio * ratio;
    let polynomial = (((((-0.011_721_2 * square + 0.052_653_32) * square - 0.116_432_87)
        * square
        + 0.193_543_46)
        * square
        - 0.332_623_47)
        * square
        + 0.999_977_26)
        * ratio;
    // Selecting by sign instead of branching: the angles of neighboring corners follow no pattern.
    let steep = (sine - flat).signum();
    let acute = FRAC_PI_4 + steep * (FRAC_PI_4 - polynomial);
    FRAC_PI_2 - (FRAC_PI_2 - acute).copysign(cosine)
}

fn triangle_is_valid(positions: &[Vec3], triangle: [u32; 3]) -> bool {
    if triangle[0] == triangle[1] || triangle[1] == triangle[2] || triangle[2] == triangle[0] {
        return false;
    }
    positions_form_valid_triangle(triangle.map(|index| positions[index as usize]))
}

pub(crate) fn positions_form_valid_triangle([a, b, c]: [Vec3; 3]) -> bool {
    let ab = b - a;
    let ac = c - a;
    let bc = c - b;
    let max_edge_squared = ab
        .length_squared()
        .max(ac.length_squared())
        .max(bc.length_squared());
    let cross_squared = ab.cross(ac).length_squared();
    max_edge_squared.is_finite()
        && cross_squared.is_finite()
        && max_edge_squared > 0.0
        && cross_squared > max_edge_squared * max_edge_squared * TRIANGLE_RELATIVE_EPSILON
}

fn orient_manifold_faces(triangles: &mut [[u32; 3]], topology: &MeshTopology) {
    let mut adjacency = vec![SmallVec::<[(u32, bool); 3]>::new(); triangles.len()];
    let edges = topology.edges.iter().zip(&topology.edge_faces);
    for (&(a, b), occurrences) in edges.filter(|(_, faces)| faces.len() == 2) {
        let first_face = occurrences[0];
        let second_face = occurrences[1];
        let first_direction = triangle_edge_direction(triangles[first_face as usize], a, b);
        let second_direction = triangle_edge_direction(triangles[second_face as usize], a, b);
        let parity_changes = first_direction == second_direction;
        adjacency[first_face as usize].push((second_face, parity_changes));
        adjacency[second_face as usize].push((first_face, parity_changes));
    }

    let mut flips = vec![None; triangles.len()];
    for seed in 0..triangles.len() {
        if flips[seed].is_some() {
            continue;
        }
        flips[seed] = Some(false);
        let mut queue = VecDeque::from([seed as u32]);
        while let Some(face) = queue.pop_front() {
            let face_flip = flips[face as usize].unwrap_or(false);
            for &(neighbor, parity_changes) in &adjacency[face as usize] {
                let expected = face_flip ^ parity_changes;
                if flips[neighbor as usize].is_none() {
                    flips[neighbor as usize] = Some(expected);
                    queue.push_back(neighbor);
                }
            }
        }
    }

    for (triangle, flip) in triangles.iter_mut().zip(flips) {
        if flip.unwrap_or(false) {
            triangle.swap(1, 2);
        }
    }
}

fn triangle_edge_direction(triangle: [u32; 3], a: u32, b: u32) -> bool {
    (0..3).any(|index| triangle[index] == a && triangle[(index + 1) % 3] == b)
}

fn triangle_centroid(positions: &[Vec3], triangle: [u32; 3]) -> Vec3 {
    let [a, b, c] = triangle.map(|index| positions[index as usize]);
    (a + b + c) / 3.0
}

fn triangle_range_bounds(
    positions: &[Vec3],
    triangles: &[[u32; 3]],
    indices: &[u32],
) -> (Vec3, Vec3) {
    let mut min = Vec3::splat(f32::INFINITY);
    let mut max = Vec3::splat(f32::NEG_INFINITY);
    for &triangle_index in indices {
        for vertex in triangles[triangle_index as usize] {
            let position = positions[vertex as usize];
            min = min.min(position);
            max = max.max(position);
        }
    }
    (min, max)
}

fn centroid_range_bounds(centroids: &[Vec3], indices: &[u32]) -> (Vec3, Vec3) {
    let mut min = Vec3::splat(f32::INFINITY);
    let mut max = Vec3::splat(f32::NEG_INFINITY);
    for &triangle_index in indices {
        let centroid = centroids[triangle_index as usize];
        min = min.min(centroid);
        max = max.max(centroid);
    }
    (min, max)
}

fn ray_aabb(origin: Vec3, direction: Vec3, min: Vec3, max: Vec3) -> Option<f32> {
    let mut near: f32 = 0.0;
    let mut far = f32::INFINITY;
    for axis in 0..3 {
        let direction_axis = direction[axis];
        if direction_axis.abs() < 1.0e-20 {
            if origin[axis] < min[axis] || origin[axis] > max[axis] {
                return None;
            }
            continue;
        }
        let inverse = direction_axis.recip();
        let mut first = (min[axis] - origin[axis]) * inverse;
        let mut second = (max[axis] - origin[axis]) * inverse;
        if first > second {
            std::mem::swap(&mut first, &mut second);
        }
        near = near.max(first);
        far = far.min(second);
        if near > far {
            return None;
        }
    }
    (far >= 0.0).then_some(near)
}

fn ray_triangle(origin: Vec3, direction: Vec3, [a, b, c]: [Vec3; 3]) -> Option<(f32, Vec3)> {
    let edge_ab = b - a;
    let edge_ac = c - a;
    let perpendicular = direction.cross(edge_ac);
    let determinant = edge_ab.dot(perpendicular);
    let scale = edge_ab.length() * edge_ac.length();
    if determinant.abs() <= scale * 1.0e-7 {
        return None;
    }
    let inverse = determinant.recip();
    let origin_offset = origin - a;
    let v_weight = origin_offset.dot(perpendicular) * inverse;
    if !(-1.0e-6..=1.0 + 1.0e-6).contains(&v_weight) {
        return None;
    }
    let cross = origin_offset.cross(edge_ab);
    let w_weight = direction.dot(cross) * inverse;
    if w_weight < -1.0e-6 || v_weight + w_weight > 1.0 + 1.0e-6 {
        return None;
    }
    let distance = edge_ac.dot(cross) * inverse;
    if distance < 0.0 || !distance.is_finite() {
        return None;
    }
    let u_weight = 1.0 - v_weight - w_weight;
    Some((distance, Vec3::new(u_weight, v_weight, w_weight)))
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum ParityRayIntersection {
    Miss,
    Ambiguous,
    Hit {
        distance: f64,
        minimum_barycentric: f64,
    },
}

/// A parity-specific ray/triangle test evaluated in f64.
///
/// Picking uses a scale-aware parallel threshold for stable viewport behavior,
/// but containment parity must not silently discard a valid shallow crossing.
/// Exact or numerically coplanar rays are marked ambiguous so the caller can
/// retry a deterministic fallback direction.
fn ray_triangle_for_parity(
    origin: Vec3,
    direction: Vec3,
    [a, b, c]: [Vec3; 3],
) -> ParityRayIntersection {
    let origin = origin.as_dvec3();
    let direction = direction.as_dvec3();
    let a = a.as_dvec3();
    let edge_ab = b.as_dvec3() - a;
    let edge_ac = c.as_dvec3() - a;
    let perpendicular = direction.cross(edge_ac);
    let determinant = edge_ab.dot(perpendicular);
    let determinant_scale = edge_ab.length() * perpendicular.length();
    if determinant.abs() <= determinant_scale * f64::EPSILON * 16.0 {
        let normal = edge_ab.cross(edge_ac);
        let origin_offset = origin - a;
        let plane_scale = normal.length()
            * origin_offset
                .length()
                .max(edge_ab.length())
                .max(edge_ac.length());
        return if origin_offset.dot(normal).abs() <= plane_scale * f64::EPSILON * 16.0 {
            ParityRayIntersection::Ambiguous
        } else {
            ParityRayIntersection::Miss
        };
    }

    let inverse = determinant.recip();
    let origin_offset = origin - a;
    let v_weight = origin_offset.dot(perpendicular) * inverse;
    let cross = origin_offset.cross(edge_ab);
    let w_weight = direction.dot(cross) * inverse;
    let u_weight = 1.0 - v_weight - w_weight;
    const BARYCENTRIC_TOLERANCE: f64 = 1.0e-12;
    if u_weight < -BARYCENTRIC_TOLERANCE
        || v_weight < -BARYCENTRIC_TOLERANCE
        || w_weight < -BARYCENTRIC_TOLERANCE
        || u_weight > 1.0 + BARYCENTRIC_TOLERANCE
        || v_weight > 1.0 + BARYCENTRIC_TOLERANCE
        || w_weight > 1.0 + BARYCENTRIC_TOLERANCE
    {
        return ParityRayIntersection::Miss;
    }
    let distance = edge_ac.dot(cross) * inverse;
    if distance < 0.0 || !distance.is_finite() {
        return ParityRayIntersection::Miss;
    }
    ParityRayIntersection::Hit {
        distance,
        minimum_barycentric: u_weight.min(v_weight).min(w_weight),
    }
}

fn point_aabb_distance_squared(point: Vec3, min: Vec3, max: Vec3) -> f32 {
    let below = (min - point).max(Vec3::ZERO);
    let above = (point - max).max(Vec3::ZERO);
    (below + above).length_squared()
}

// Closest-point regions from Real-Time Collision Detection, Christer Ericson.
/// Returns the closest point and its barycentric coordinates.
fn closest_point_on_triangle(point: Vec3, triangle: [Vec3; 3]) -> (Vec3, Vec3) {
    // Single precision is off by a quarter of the width of a long, thin triangle.
    let point = point.as_dvec3();
    let [a, b, c] = triangle.map(Vec3::as_dvec3);
    let ab = b - a;
    let ac = c - a;
    let ap = point - a;
    let d1 = ab.dot(ap);
    let d2 = ac.dot(ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return (a.as_vec3(), Vec3::X);
    }

    let bp = point - b;
    let d3 = ab.dot(bp);
    let d4 = ac.dot(bp);
    if d3 >= 0.0 && d4 <= d3 {
        return (b.as_vec3(), Vec3::Y);
    }

    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3);
        return (
            (a + ab * v).as_vec3(),
            DVec3::new(1.0 - v, v, 0.0).as_vec3(),
        );
    }

    let cp = point - c;
    let d5 = ab.dot(cp);
    let d6 = ac.dot(cp);
    if d6 >= 0.0 && d5 <= d6 {
        return (c.as_vec3(), Vec3::Z);
    }

    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6);
        return (
            (a + ac * w).as_vec3(),
            DVec3::new(1.0 - w, 0.0, w).as_vec3(),
        );
    }

    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let edge = c - b;
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return (
            (b + edge * w).as_vec3(),
            DVec3::new(0.0, 1.0 - w, w).as_vec3(),
        );
    }

    let denominator = (va + vb + vc).recip();
    let v = vb * denominator;
    let w = vc * denominator;
    let barycentric = DVec3::new(1.0 - v - w, v, w);
    ((a + ab * v + ac * w).as_vec3(), barycentric.as_vec3())
}

#[cfg(test)]
fn point_triangle_distance_squared(point: Vec3, triangle: [Vec3; 3]) -> f32 {
    point.distance_squared(closest_point_on_triangle(point, triangle).0)
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use std::time::Instant;

    fn square() -> Mesh {
        Mesh::new(
            vec![
                Vec3::new(-1.0, -1.0, 0.0),
                Vec3::new(1.0, -1.0, 0.0),
                Vec3::new(1.0, 1.0, 0.0),
                Vec3::new(-1.0, 1.0, 0.0),
            ],
            vec![[0, 1, 2], [0, 2, 3]],
        )
        .unwrap()
    }

    fn octahedron() -> Mesh {
        Mesh::new(
            vec![
                Vec3::X,
                Vec3::Y,
                Vec3::NEG_X,
                Vec3::NEG_Y,
                Vec3::Z,
                Vec3::NEG_Z,
            ],
            vec![
                [4, 0, 1],
                [4, 1, 2],
                [4, 2, 3],
                [4, 3, 0],
                [5, 1, 0],
                [5, 2, 1],
                [5, 3, 2],
                [5, 0, 3],
            ],
        )
        .unwrap()
    }

    #[test]
    fn rejects_non_finite_vertices_and_bad_indices() {
        assert!(matches!(
            Mesh::new(vec![Vec3::new(f32::NAN, 0.0, 0.0)], vec![]),
            Err(MeshError::NonFiniteVertex { .. })
        ));
        assert!(matches!(
            Mesh::new(vec![Vec3::ZERO; 3], vec![[0, 1, 3]]),
            Err(MeshError::IndexOutOfBounds { .. })
        ));
        let mut mesh = square();
        mesh.mask[0] = f32::NAN;
        assert!(matches!(
            mesh.validate(),
            Err(MeshError::InvalidMask { index: 0 })
        ));
    }

    #[test]
    fn rebuild_removes_degenerate_and_duplicate_faces() {
        let mut mesh = Mesh {
            positions: vec![Vec3::ZERO, Vec3::X, Vec3::Y, Vec3::new(2.0, 0.0, 0.0)],
            triangles: vec![[0, 1, 2], [2, 1, 0], [0, 1, 3], [0, 0, 2], [0, 1, 99]],
            normals: Vec::new(),
            mask: Vec::new(),
            topology: MeshTopology::default(),
        };
        let report = mesh.rebuild();
        assert_eq!(mesh.triangles, vec![[0, 1, 2]]);
        assert_eq!(report.removed_duplicate_faces, 1);
        assert_eq!(report.removed_degenerate_faces, 2);
        assert_eq!(report.removed_invalid_faces, 1);
        assert_eq!(mesh.normals.len(), mesh.positions.len());
        assert_eq!(mesh.mask.len(), mesh.positions.len());
    }

    #[test]
    fn triangle_soup_welds_equal_corners() {
        let mut builder = TriangleSoupBuilder::default();
        builder.push_triangle([Vec3::ZERO, Vec3::X, Vec3::Y]);
        builder.push_triangle([Vec3::ZERO, Vec3::Y, Vec3::Z]);
        let (mesh, _) = builder.finish().unwrap();
        assert_eq!(mesh.positions.len(), 4);
        assert_eq!(mesh.triangles.len(), 2);
    }

    #[test]
    fn manifold_neighbors_are_oriented_oppositely() {
        let mesh = Mesh::new(
            vec![Vec3::ZERO, Vec3::X, Vec3::Y, Vec3::X + Vec3::Y],
            // Both input faces traverse 1 -> 2; the second must be flipped.
            vec![[0, 1, 2], [1, 2, 3]],
        )
        .unwrap();
        let directions = mesh
            .triangles
            .iter()
            .map(|triangle| {
                (0..3).any(|index| triangle[index] == 1 && triangle[(index + 1) % 3] == 2)
            })
            .collect::<Vec<_>>();
        assert_ne!(directions[0], directions[1]);
    }

    #[test]
    fn topology_reports_boundaries_and_non_manifold_edges() {
        let boundary = square();
        assert_eq!(boundary.topology.boundary_edge_count(), 4);
        assert_eq!(boundary.topology.boundary_vertices, [true; 4]);

        let non_manifold = Mesh::new(
            vec![Vec3::ZERO, Vec3::X, Vec3::Y, Vec3::NEG_Y, Vec3::Z],
            vec![[0, 1, 2], [1, 0, 3], [0, 1, 4]],
        )
        .unwrap();
        assert_eq!(non_manifold.topology.non_manifold_edge_count(), 1);
        assert!(non_manifold.topology.non_manifold_vertices[0]);
        assert!(non_manifold.topology.non_manifold_vertices[1]);
    }

    #[test]
    fn bounds_and_center_preserve_coordinates() {
        let mesh = Mesh::new(
            vec![
                Vec3::new(-2.0, 3.0, 4.0),
                Vec3::new(6.0, 7.0, 8.0),
                Vec3::new(0.0, 7.0, 5.0),
            ],
            vec![[0, 1, 2]],
        )
        .unwrap();
        assert_eq!(
            mesh.bounds(),
            Some((Vec3::new(-2.0, 3.0, 4.0), Vec3::new(6.0, 7.0, 8.0)))
        );
        assert_eq!(mesh.center(), Some(Vec3::new(2.0, 5.0, 6.0)));
    }

    #[test]
    fn bvh_raycast_returns_nearest_hit_and_barycentrics() {
        let mesh = square();
        let hit = mesh
            .raycast(Vec3::new(0.25, 0.25, 2.0), Vec3::NEG_Z)
            .unwrap();
        assert!((hit.distance - 2.0).abs() < 1.0e-6);
        assert!(hit.position.abs_diff_eq(Vec3::new(0.25, 0.25, 0.0), 1.0e-6));
        assert!((hit.barycentric.element_sum() - 1.0).abs() < 1.0e-6);
        assert!(hit.normal.dot(Vec3::Z).abs() > 0.99);
        assert!(
            mesh.raycast(Vec3::new(3.0, 3.0, 2.0), Vec3::NEG_Z)
                .is_none()
        );
    }

    #[test]
    fn bvh_nearest_triangle_finds_the_closest_component() {
        let mesh = Mesh::new(
            vec![
                Vec3::ZERO,
                Vec3::X,
                Vec3::Y,
                Vec3::new(10.0, 0.0, 0.0),
                Vec3::new(11.0, 0.0, 0.0),
                Vec3::new(10.0, 1.0, 0.0),
            ],
            vec![[0, 1, 2], [3, 4, 5]],
        )
        .unwrap();
        assert_eq!(mesh.nearest_triangle(Vec3::new(10.2, 0.2, 3.0)), Some(1));
        assert_eq!(mesh.nearest_triangle(Vec3::new(0.2, 0.2, 3.0)), Some(0));
    }

    #[test]
    fn closest_surface_point_reports_face_edge_and_vertex_barycentrics() {
        let mesh = Mesh::new(vec![Vec3::ZERO, Vec3::X, Vec3::Y], vec![[0, 1, 2]]).unwrap();

        let face = mesh
            .closest_surface_point(Vec3::new(0.25, 0.25, 2.0))
            .unwrap();
        assert_eq!(face.triangle, 0);
        assert!(face.point.abs_diff_eq(Vec3::new(0.25, 0.25, 0.0), 1.0e-6));
        assert!(
            face.barycentric
                .abs_diff_eq(Vec3::new(0.5, 0.25, 0.25), 1.0e-6)
        );
        assert!((face.distance - 2.0).abs() < 1.0e-6);

        let edge = mesh
            .closest_surface_point(Vec3::new(0.75, 0.75, 0.0))
            .unwrap();
        assert!(edge.point.abs_diff_eq(Vec3::new(0.5, 0.5, 0.0), 1.0e-6));
        assert!(
            edge.barycentric
                .abs_diff_eq(Vec3::new(0.0, 0.5, 0.5), 1.0e-6)
        );

        let vertex = mesh
            .closest_surface_point(Vec3::new(-1.0, -1.0, 0.0))
            .unwrap();
        assert_eq!(vertex.point, Vec3::ZERO);
        assert_eq!(vertex.barycentric, Vec3::X);
    }

    #[test]
    fn closest_surface_point_breaks_exact_ties_by_triangle_index() {
        let mesh = Mesh::new(
            vec![
                Vec3::new(0.0, 0.0, 1.0),
                Vec3::new(1.0, 0.0, 1.0),
                Vec3::new(0.0, 1.0, 1.0),
                Vec3::new(0.0, 0.0, -1.0),
                Vec3::new(1.0, 0.0, -1.0),
                Vec3::new(0.0, 1.0, -1.0),
            ],
            vec![[0, 1, 2], [3, 4, 5]],
        )
        .unwrap();

        let closest = mesh
            .closest_surface_point(Vec3::new(0.25, 0.25, 0.0))
            .unwrap();
        assert_eq!(closest.triangle, 0);
        assert_eq!(mesh.nearest_triangle(Vec3::new(0.25, 0.25, 0.0)), Some(0));
    }

    #[test]
    fn ray_intersection_count_marks_edge_and_vertex_hits_ambiguous() {
        let mesh = square();
        let interior = mesh
            .ray_intersection_count(Vec3::new(0.5, 0.25, 1.0), Vec3::NEG_Z)
            .unwrap();
        assert_eq!(interior.intersections, 1);
        assert!(!interior.ambiguous);

        let shared_edge = mesh
            .ray_intersection_count(Vec3::new(0.0, 0.0, 1.0), Vec3::NEG_Z)
            .unwrap();
        assert_eq!(shared_edge.intersections, 2);
        assert!(shared_edge.ambiguous);

        let vertex = mesh
            .ray_intersection_count(Vec3::new(1.0, 1.0, 1.0), Vec3::NEG_Z)
            .unwrap();
        assert!(vertex.intersections >= 1);
        assert!(vertex.ambiguous);
    }

    #[test]
    fn ray_intersection_count_keeps_valid_shallow_crossings() {
        let mesh = Mesh::new(vec![Vec3::ZERO, Vec3::X, Vec3::Y], vec![[0, 1, 2]]).unwrap();
        let direction = Vec3::new(1.0, 0.0, -5.0e-8).normalize();
        let intersection = mesh
            .ray_intersection_count(Vec3::new(0.1, 0.25, 1.0e-8), direction)
            .unwrap();

        assert_eq!(intersection.intersections, 1);
        assert!(!intersection.ambiguous);
    }

    #[test]
    fn indexed_constructor_rejects_faces_instead_of_repairing_them() {
        let duplicate = Mesh::from_indexed(
            vec![Vec3::ZERO, Vec3::X, Vec3::Y],
            vec![[0, 1, 2], [2, 1, 0]],
            vec![0.0, 0.5, 1.0],
        );
        assert!(matches!(
            duplicate,
            Err(MeshError::DuplicateTriangle { triangle: 1 })
        ));

        let mesh = Mesh::from_indexed(
            vec![Vec3::ZERO, Vec3::X, Vec3::Y],
            vec![[0, 2, 1]],
            vec![0.0, 0.5, 1.0],
        )
        .unwrap();
        assert_eq!(mesh.triangles, vec![[0, 2, 1]]);
        assert_eq!(mesh.mask, vec![0.0, 0.5, 1.0]);
    }

    #[test]
    fn local_deformation_refresh_matches_full_normals_and_refits_bvh() {
        let mut local = octahedron();
        local.positions[0] = Vec3::new(2.5, 0.2, 0.1);
        let updated = local.update_deformed_vertices(&[0]);

        let mut full = octahedron();
        full.positions[0] = local.positions[0];
        full.rebuild();

        assert!(updated.contains(&0));
        for (local_normal, full_normal) in local.normals.iter().zip(&full.normals) {
            assert!(local_normal.abs_diff_eq(*full_normal, 1.0e-6));
        }
        let local_hit = local
            .raycast(Vec3::new(1.8, 0.1, 2.0), Vec3::NEG_Z)
            .expect("the expanded mesh bounds must be pickable after a local refit");
        let full_hit = full.raycast(Vec3::new(1.8, 0.1, 2.0), Vec3::NEG_Z).unwrap();
        assert!((local_hit.distance - full_hit.distance).abs() < 1.0e-5);
        assert_eq!(local_hit.triangle, full_hit.triangle);
    }

    #[test]
    fn connected_collection_stays_on_the_seed_component_and_finds_coarse_faces() {
        let mesh = Mesh::new(
            vec![
                Vec3::ZERO,
                Vec3::X,
                Vec3::Y,
                Vec3::new(0.1, 0.1, 0.05),
                Vec3::new(1.1, 0.1, 0.05),
                Vec3::new(0.1, 1.1, 0.05),
            ],
            vec![[0, 1, 2], [3, 5, 4]],
        )
        .unwrap();
        let mut marks = Marks::default();
        let mut vertices = Vec::new();
        let center = Vec3::new(0.3, 0.3, 0.0);
        let coarse = mesh.connected_vertices(0, center, 2.0, 2.0, &mut marks, &mut vertices);
        vertices.sort_unstable();
        assert_eq!(vertices, [0, 1, 2]);
        assert!(coarse.is_empty());

        let coarse = mesh.connected_vertices(0, center, 0.1, 0.5, &mut marks, &mut vertices);
        assert!(vertices.is_empty(), "the brush lies inside of one face");
        assert_eq!(coarse, [0]);
    }

    #[test]
    fn hard_edges_are_sharp_and_a_preview_is_shaded_like_the_mesh() {
        let mesh = cube();
        assert!((0..8).all(|vertex| mesh.vertex_sharpness(vertex) == 1.0));
        let mut mesh = square();
        assert!((0..4).all(|vertex| mesh.vertex_sharpness(vertex) == 0.0));
        mesh.positions[0].z = 0.4;
        mesh.rebuild();
        for mesh in [cube(), mesh] {
            let preview = soup_shading(&mesh.positions, &mesh.triangles);
            for (vertex, (normal, sharpness)) in preview.into_iter().enumerate() {
                assert!(normal.distance(mesh.normals[vertex]) < 1.0e-5);
                assert!((sharpness - mesh.vertex_sharpness(vertex as u32)).abs() < 1.0e-4);
            }
        }
    }

    #[test]
    fn corner_angles_are_accurate_enough() {
        for step in 1..3_140 {
            let angle = step as f32 * 0.001;
            let approximation = corner_angle(angle.sin() * 3.0, angle.cos() * 3.0);
            assert!(
                (approximation - angle).abs() < 2.0e-5,
                "{angle} {approximation}"
            );
        }
    }

    #[test]
    fn closest_point_regions_cover_faces_edges_and_vertices() {
        let triangle = [Vec3::ZERO, Vec3::X, Vec3::Y];
        assert!(
            (point_triangle_distance_squared(Vec3::new(0.25, 0.25, 2.0), triangle) - 4.0).abs()
                < 1.0e-6
        );
        assert!(
            (point_triangle_distance_squared(Vec3::new(-1.0, 0.0, 0.0), triangle) - 1.0).abs()
                < 1.0e-6
        );
        assert!(
            (point_triangle_distance_squared(Vec3::new(0.75, 0.75, 0.0), triangle) - 0.125).abs()
                < 1.0e-6
        );
    }

    fn cube() -> Mesh {
        let positions = (0..8)
            .map(|corner| {
                Vec3::new(
                    (corner & 1) as f32,
                    (corner >> 1 & 1) as f32,
                    (corner >> 2 & 1) as f32,
                )
            })
            .collect();
        let quads: [[u32; 4]; 6] = [
            [0, 2, 3, 1],
            [4, 5, 7, 6],
            [0, 1, 5, 4],
            [2, 6, 7, 3],
            [0, 4, 6, 2],
            [1, 3, 7, 5],
        ];
        let triangles = quads
            .into_iter()
            .flat_map(|[a, b, c, d]| [[a, b, c], [a, c, d]])
            .collect();
        Mesh::new(positions, triangles).unwrap()
    }

    /// Checks everything that splits update locally against the same data built from scratch.
    pub(crate) fn assert_consistent(mesh: &Mesh) {
        mesh.validate().unwrap();
        let fresh = MeshTopology::build(&mesh.positions, &mesh.triangles);
        let local = &mesh.topology;
        let sorted = |lists: &[SmallVec<[u32; 8]>]| {
            lists
                .iter()
                .map(|list| {
                    let mut list = list.to_vec();
                    list.sort_unstable();
                    list
                })
                .collect::<Vec<_>>()
        };
        assert_eq!(
            sorted(&local.vertex_neighbors),
            sorted(&fresh.vertex_neighbors)
        );
        assert_eq!(
            sorted(&local.vertex_triangles),
            sorted(&fresh.vertex_triangles)
        );
        assert_eq!(local.boundary_vertices, fresh.boundary_vertices);
        assert_eq!(local.non_manifold_vertices, fresh.non_manifold_vertices);
        assert_eq!(local.unused_vertices, fresh.unused_vertices);
        assert_eq!(local.edges.len(), fresh.edges.len());
        assert_eq!(local.edges.len(), local.edge_indices.len());
        for (edge, &(a, b)) in local.edges.iter().enumerate() {
            assert_eq!(local.edge_indices[&(a, b)] as usize, edge);
            let mut faces = local.edge_faces[edge].to_vec();
            let mut expected = fresh.faces_at_edge(a, b).to_vec();
            faces.sort_unstable();
            expected.sort_unstable();
            assert_eq!(faces, expected);
        }
        assert_eq!(local.bvh.triangle_leaves.len(), mesh.triangles.len());
        for (face, &node) in local.bvh.triangle_leaves.iter().enumerate() {
            let mut node = local.bvh.nodes[node as usize];
            assert!(local.bvh.leaf_faces[node.leaf as usize].contains(&(face as u32)));
            for vertex in mesh.triangles[face] {
                let position = mesh.positions[vertex as usize];
                assert!(node.min.cmple(position).all() && node.max.cmpge(position).all());
            }
            while node.parent != u32::MAX {
                let parent = local.bvh.nodes[node.parent as usize];
                assert!(parent.min.cmple(node.min).all() && parent.max.cmpge(node.max).all());
                node = parent;
            }
        }
    }

    /// A rounded edge as CAD programs export it: long strips, every second one hardly wide.
    pub(crate) fn rounded_edge() -> Mesh {
        let mut profile = Vec::new();
        for step in 0..=12 {
            let angle = step as f32 / 12.0 * std::f32::consts::FRAC_PI_2;
            let point = glam::Vec2::new(angle.cos(), angle.sin());
            profile.extend([
                point,
                point + glam::Vec2::new(-angle.sin(), angle.cos()) * 0.001,
            ]);
        }
        let mut soup = TriangleSoupBuilder::default();
        for pair in profile.windows(2) {
            let at = |point: glam::Vec2, z: f32| point.extend(z);
            let [a, b] = [pair[0], pair[1]];
            soup.push_triangle([at(a, 0.0), at(b, 0.0), at(b, 9.0)]);
            soup.push_triangle([at(a, 0.0), at(b, 9.0), at(a, 9.0)]);
        }
        soup.finish().unwrap().0
    }

    #[test]
    fn needle_thin_faces_are_merged_and_can_be_taken_back() {
        let mut mesh = rounded_edge();
        let center = Vec3::new(0.7, 0.7, 4.5);
        let _ = refine(&mut mesh, center, 1.5, 0.12);
        let original = mesh.clone();
        let thin = |mesh: &Mesh| {
            let near = |face: &&[u32; 3]| {
                let inside = |&v: &u32| mesh.positions[v as usize].distance(center) < 1.2;
                face.iter().all(inside)
            };
            let faces = mesh.triangles.iter().filter(near);
            faces.filter(|&&face| mesh.face_quality(face) < 0.1).count()
        };
        let mut edits = Vec::new();
        let faces = (0..mesh.triangles.len() as u32).collect();
        let changed = mesh.merge_thin_faces(faces, 0.12, &mut edits);
        mesh.update_deformed_vertices(&changed);
        assert!(
            thin(&mesh) * 20 < thin(&original),
            "{} {}",
            thin(&mesh),
            thin(&original)
        );
        assert_eq!(
            mesh.topology.boundary_edge_count(),
            original.topology.boundary_edge_count()
        );
        assert_eq!(mesh.topology.non_manifold_edge_count(), 0);
        assert_consistent(&mesh);
        for position in &original.positions {
            let closest = mesh.closest_surface_point(*position).unwrap();
            assert!(closest.point.distance(*position) < 0.12 * 0.2);
        }
        let unused = mesh.positions.len() - mesh.vertex_count();
        assert_eq!(unused, edits.len());
        // What a merge leaves behind does not count for the size of the model.
        let stray = changed.into_iter().find(|&v| mesh.topology.is_unused(v));
        let stray = stray.unwrap() as usize;
        let mut moved = mesh.clone();
        moved.positions[stray] = Vec3::splat(1000.0);
        assert_eq!(moved.bounds(), mesh.bounds());
        let merged = mesh.triangles.clone();
        let corners = |edits: &[TopologyEdit]| {
            let corners = edits.iter().flat_map(TopologyEdit::corners);
            corners.collect::<Vec<_>>()
        };
        for edit in edits.iter().rev() {
            mesh.revert_edit(edit);
        }
        mesh.update_deformed_vertices(&corners(&edits));
        assert_eq!(mesh.triangles, original.triangles);
        assert_consistent(&mesh);
        for edit in &edits {
            mesh.apply_edit(edit);
        }
        mesh.update_deformed_vertices(&corners(&edits));
        assert_eq!(mesh.triangles, merged);
        assert_consistent(&mesh);
    }

    #[test]
    fn turned_edges_improve_triangles_and_can_be_taken_back() {
        // A flat strip whose points were pushed to one side.
        let mut mesh = square();
        refine(&mut mesh, Vec3::ZERO, 10.0, 0.2);
        for position in &mut mesh.positions {
            if position.x.abs() < 0.9 && position.y.abs() < 0.9 {
                position.x += position.y * 0.4 * (1.0 - position.x.abs());
            }
        }
        mesh.rebuild();
        let original = mesh.clone();
        let quality = |mesh: &Mesh| {
            let sum = mesh.triangles.iter().map(|&face| mesh.face_quality(face));
            sum.sum::<f32>() / mesh.triangles.len() as f32
        };
        let mut edits = Vec::new();
        let faces = (0..mesh.triangles.len() as u32).collect();
        let changed = mesh.turn_bad_edges(faces, &mut edits);
        mesh.update_deformed_faces(&changed);
        assert!(!edits.is_empty());
        assert!(quality(&mesh) > quality(&original));
        assert_consistent(&mesh);
        for edit in edits.iter().rev() {
            mesh.revert_edit(edit);
        }
        mesh.update_deformed_faces(&changed);
        assert_eq!(mesh.triangles, original.triangles);
        assert_consistent(&mesh);
        for edit in &edits {
            mesh.apply_edit(edit);
        }
        mesh.update_deformed_faces(&changed);
        assert_consistent(&mesh);
    }

    fn refine(mesh: &mut Mesh, center: Vec3, radius: f32, target: f32) -> Vec<EdgeSplit> {
        let mut splits = Vec::new();
        let mut faces = vec![mesh.nearest_triangle(center).unwrap()];
        let in_region = |mesh: &Mesh, face: u32| mesh.face_touches_sphere(face, center, radius);
        mesh.refine_region(in_region, target, &mut faces, usize::MAX, &mut splits);
        splits
    }

    fn surface_area(mesh: &Mesh) -> f64 {
        mesh.triangles
            .iter()
            .map(|triangle| {
                let [a, b, c] = triangle.map(|index| mesh.positions[index as usize].as_dvec3());
                (b - a).cross(c - a).length() * 0.5
            })
            .sum()
    }

    #[test]
    fn refining_keeps_the_surface_and_adjacency_and_can_be_taken_back() {
        let open_sliver = Mesh::new(
            vec![
                Vec3::ZERO,
                Vec3::new(100.0, 0.0, 0.0),
                Vec3::new(0.0, 0.1, 0.0),
                Vec3::new(100.0, 0.1, 0.0),
            ],
            vec![[0, 1, 2], [2, 1, 3]],
        )
        .unwrap();
        let non_manifold = Mesh::new(
            vec![Vec3::ZERO, Vec3::X, Vec3::Y, Vec3::NEG_Y, Vec3::Z],
            vec![[0, 1, 2], [1, 0, 3], [0, 1, 4]],
        )
        .unwrap();
        for (mut mesh, center, radius, target) in [
            (cube(), Vec3::new(0.5, 0.4, 1.0), 0.2, 0.02),
            (cube(), Vec3::ONE, 0.3, 0.05),
            (open_sliver, Vec3::new(40.0, 0.05, 0.0), 2.0, 0.17),
            (non_manifold, Vec3::new(0.5, 0.0, 0.0), 0.3, 0.05),
        ] {
            let before = mesh.clone();
            let area = surface_area(&mesh);
            let splits = refine(&mut mesh, center, radius, target);
            assert!(splits.len() > 20);
            assert_consistent(&mesh);
            assert!((surface_area(&mesh) - area).abs() < area * 1.0e-6);
            assert_eq!(
                mesh.topology.boundary_edge_count() == 0,
                before.topology.boundary_edge_count() == 0
            );
            for vertex in before.positions.len()..mesh.positions.len() {
                let position = mesh.positions[vertex];
                let distance = before.closest_surface_point(position).unwrap().distance;
                assert!(distance < 1.0e-5, "{distance}");
            }
            for (face, &triangle) in mesh.triangles.iter().enumerate() {
                let corners = triangle.map(|index| mesh.positions[index as usize]);
                let distance = point_triangle_distance_squared(center, corners).sqrt();
                assert!(
                    distance >= radius || mesh.longest_edge(face as u32).0 <= target * target,
                    "a face below the brush is still coarse"
                );
            }
            // A brush never gets more than a bounded number of vertices from splitting.
            assert!(splits.len() < 4_000, "{}", splits.len());

            let refined = mesh.clone();
            for split in splits.iter().rev() {
                mesh.revert_split(split);
            }
            assert_eq!(mesh.positions, before.positions);
            assert_eq!(mesh.triangles, before.triangles);
            assert_consistent(&{
                let mut mesh = mesh.clone();
                let faces = (0..mesh.triangles.len() as u32).collect::<Vec<_>>();
                mesh.update_deformed_faces(&faces);
                mesh
            });
            for split in &splits {
                mesh.apply_split(split);
            }
            assert_eq!(mesh.positions, refined.positions);
            assert_eq!(mesh.triangles, refined.triangles);
        }
    }

    #[test]
    fn refining_keeps_triangles_well_shaped_and_normals_unchanged() {
        let mut mesh = cube();
        let normals = mesh.normals.clone();
        refine(&mut mesh, Vec3::ONE, 0.4, 0.03);
        for (before, after) in normals.iter().zip(&mesh.normals) {
            assert!(before.abs_diff_eq(*after, 1.0e-5));
        }
        for &triangle in &mesh.triangles {
            for vertex in triangle {
                let corners = triangle.map(|index| mesh.positions[index as usize]);
                let angle = corner_normal(corners, triangle, vertex)
                    .length()
                    .to_degrees();
                assert!(angle > 22.0, "{angle}");
            }
        }
    }

    #[test]
    fn refining_stops_at_the_face_limit_and_at_the_coordinate_precision() {
        let mut mesh = cube();
        let mut splits = Vec::new();
        let center = Vec3::new(0.5, 0.4, 1.0);
        let in_region = |mesh: &Mesh, face: u32| mesh.face_touches_sphere(face, center, 0.2);
        mesh.refine_region(in_region, 0.01, &mut vec![2, 3], 40, &mut splits);
        assert!(mesh.triangles.len() <= 42);
        assert_consistent(&mesh);

        let far = Vec3::splat(4.0e6);
        let mut mesh = Mesh::new(vec![far, far + Vec3::X, far + Vec3::Y], vec![[0, 1, 2]]).unwrap();
        refine(&mut mesh, far, 2.0, 1.0e-3);
        assert_consistent(&mesh);
    }

    #[test]
    #[ignore = "release-mode performance envelope"]
    fn million_face_mesh_build_pick_and_deform_refresh() {
        const CELLS: usize = 708;
        let row = CELLS + 1;
        let mut positions = Vec::with_capacity(row * row);
        for y in 0..=CELLS {
            for x in 0..=CELLS {
                positions.push(Vec3::new(x as f32, y as f32, 0.0));
            }
        }
        let mut triangles = Vec::with_capacity(CELLS * CELLS * 2);
        for y in 0..CELLS {
            for x in 0..CELLS {
                let a = (y * row + x) as u32;
                let b = a + 1;
                let c = a + row as u32;
                let d = c + 1;
                triangles.push([a, b, d]);
                triangles.push([a, d, c]);
            }
        }

        let build_started = Instant::now();
        let mut mesh = Mesh::new(positions, triangles).unwrap();
        let build_elapsed = build_started.elapsed();
        assert!(mesh.triangles.len() >= 1_000_000);

        let center = Vec3::new(CELLS as f32 * 0.5, CELLS as f32 * 0.5, 0.0);
        let pick_started = Instant::now();
        let hit = mesh.raycast(center + Vec3::Z * 10.0, Vec3::NEG_Z);
        let pick_elapsed = pick_started.elapsed();
        assert!(hit.is_some());

        let half_patch = 10;
        let middle = CELLS / 2;
        let mut active = Vec::new();
        for y in middle - half_patch..=middle + half_patch {
            for x in middle - half_patch..=middle + half_patch {
                active.push((y * row + x) as u32);
            }
        }
        for &vertex in &active {
            mesh.positions[vertex as usize].z = 0.01;
        }
        let deform_refresh_started = Instant::now();
        let updated_vertices = mesh.update_deformed_vertices(&active);
        let deform_refresh_elapsed = deform_refresh_started.elapsed();
        assert!(updated_vertices.len() >= active.len());
        mesh.validate().unwrap();

        eprintln!(
            "million-face benchmark: build={build_elapsed:?}, pick={pick_elapsed:?}, deform_refresh={deform_refresh_elapsed:?}"
        );
    }
}
