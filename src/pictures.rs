//! Draws the brushes and looks as pictures, to judge them by eye. `SCULPT_LITE_PICTURES` is the
//! folder for the pictures, `SCULPT_LITE_MODELS` a list of STL files separated by colons.

use std::{
    f32::consts::{FRAC_PI_2, PI, TAU},
    path::{Path, PathBuf},
    sync::atomic::{AtomicUsize, Ordering},
    time::Instant,
};

use eframe::{
    egui::{IconData, Pos2, Rect, Vec2, pos2, vec2},
    icon_data::IconDataExt as _,
};
use glam::{Quat, Vec3};

use crate::{
    camera::{Camera, CameraFrame},
    look::Look,
    mesh::{Mesh, TriangleSoupBuilder, triangle_quality},
    renderer::render_offscreen,
    sculpt::{
        Accumulation, BrushSample, BrushSettings, DAB_SPACING, DabKind, SculptEngine, SculptTool,
        is_folded,
    },
    stl::load_stl,
};

const TILE: [u32; 2] = [560, 420];

/// Pictures side by side.
struct Sheet {
    columns: u32,
    size: [u32; 2],
    tiles: Vec<Vec<u8>>,
}

impl Sheet {
    fn save(self, path: &Path) {
        let [width, height] = self.size;
        let rows = (self.tiles.len() as u32).div_ceil(self.columns);
        let mut icon = IconData {
            rgba: vec![0; (width * self.columns * height * rows * 4) as usize],
            width: width * self.columns,
            height: height * rows,
        };
        let line = (width * 4) as usize;
        for (index, tile) in self.tiles.iter().enumerate() {
            let column = index % self.columns as usize;
            let row = index / self.columns as usize;
            for (y, pixels) in tile.chunks_exact(line).enumerate() {
                let start = ((row * height as usize + y) * self.columns as usize + column) * line;
                icon.rgba[start..start + line].copy_from_slice(pixels);
            }
        }
        std::fs::write(path, icon.to_png_bytes().unwrap()).unwrap();
    }
}

/// A cube of twelve triangles.
fn cube() -> Mesh {
    let mut builder = TriangleSoupBuilder::default();
    for axis in 0..3 {
        for side in [-1.0, 1.0] {
            let point = |u: f32, v: f32| {
                let mut point = Vec3::splat(side);
                point[(axis + 1) % 3] = u * side;
                point[(axis + 2) % 3] = v;
                point
            };
            let [a, b, c, d] =
                [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)].map(|(u, v)| point(u, v));
            builder.push_triangle([a, b, c]);
            builder.push_triangle([a, c, d]);
        }
    }
    builder.finish().unwrap().0
}

/// The models to draw, each with a name and how close to look at it.
fn models() -> Vec<(String, Mesh, f32)> {
    let mut models = vec![("cube".to_owned(), cube(), 60.0)];
    let paths = std::env::var_os("SCULPT_LITE_MODELS").unwrap_or_default();
    for path in std::env::split_paths(&paths).filter(|path| path.is_file()) {
        let name = path.file_stem().unwrap().to_string_lossy().into_owned();
        models.push((name, load_stl(&path, |_, _| {}).unwrap().0, 700.0));
    }
    models
}

fn view(mesh: &Mesh, zoom: f32) -> CameraFrame {
    let area = Rect::from_min_size(Pos2::ZERO, vec2(TILE[0] as f32, TILE[1] as f32));
    let (minimum, maximum) = mesh.bounds().unwrap();
    let mut camera = Camera::default();
    camera.fit(minimum, maximum);
    camera.zoom(zoom);
    camera.orbit(Vec2::new(12.0, 10.0));
    camera.frame(area).unwrap()
}

/// A slightly curved stroke across the middle of the picture, with the defaults of the tool.
fn sculpt(mesh: &mut Mesh, camera: CameraFrame, tool: SculptTool, invert: bool) {
    const RADIUS: f32 = 44.0;
    let from = pos2(TILE[0] as f32 * 0.30, TILE[1] as f32 * 0.55);
    let path = |step: f32| from + vec2(step, -(step / 70.0).sin() * 24.0);
    let mut engine = SculptEngine::default();
    engine.reset_for_document(mesh);
    let settings = |units: f32| BrushSettings {
        radius: RADIUS * units,
        strength: tool.default_strength(),
        hardness: tool.default_hardness(),
        invert,
        symmetry: None,
        accumulation: if tool.can_cap() && tool != SculptTool::Clay {
            Accumulation::Capped
        } else {
            Accumulation::Accumulate
        },
        add_detail: true,
    };
    engine.begin_stroke(mesh);
    if tool == SculptTool::Grab {
        let center = pos2(TILE[0] as f32 * 0.5, TILE[1] as f32 * 0.5);
        let ray = camera.screen_ray(center).unwrap();
        let hit = mesh.raycast(ray.origin, ray.direction).unwrap();
        let units = camera.world_units_per_point_at(hit.position);
        let sample = BrushSample::from_hit(&hit, 1.0, false, DAB_SPACING);
        assert!(engine.anchor_grab(mesh, &settings(units), sample));
        for _ in 0..30 {
            engine.apply_grab_delta(mesh, (camera.right() + camera.up() * 0.5) * units);
        }
    } else {
        let mut distance = 0.0;
        while distance <= TILE[0] as f32 * 0.4 {
            let ray = camera.screen_ray(path(distance)).unwrap();
            if let Some(hit) = mesh.raycast(ray.origin, ray.direction) {
                let units = camera.world_units_per_point_at(hit.position);
                let sample = BrushSample::from_hit(&hit, 1.0, false, DAB_SPACING);
                engine.apply_whole_sample(mesh, tool, &settings(units), sample);
            }
            distance += RADIUS * DAB_SPACING;
        }
    }
    let _ = engine.end_stroke(mesh);
}

#[test]
#[ignore = "draws pictures, which someone has to look at"]
fn draw_brushes_and_looks() {
    let folder = PathBuf::from(std::env::var_os("SCULPT_LITE_PICTURES").expect("a folder"));
    let state = egui_kittest::wgpu::create_render_state(
        egui_kittest::wgpu::default_wgpu_setup(),
        egui_wgpu::RendererOptions::default(),
    );
    let gpu = (&state.device, &state.queue);
    for (name, mesh, zoom) in models() {
        let camera = view(&mesh, zoom);
        let draw = |mesh: &Mesh, look, wireframe| {
            render_offscreen(gpu, mesh, camera, look, wireframe, TILE)
        };
        for wireframe in [false, true] {
            let mut tiles = vec![draw(&mesh, Look::Studio, wireframe)];
            let inverted_crease = (SculptTool::Crease, true);
            for (tool, invert) in SculptTool::ALL
                .map(|tool| (tool, false))
                .into_iter()
                .chain([inverted_crease])
            {
                let mut mesh = mesh.clone();
                sculpt(&mut mesh, camera, tool, invert);
                tiles.push(draw(&mesh, Look::Studio, wireframe));
            }
            let kind = if wireframe { "wireframe" } else { "tools" };
            let sheet = Sheet {
                columns: 4,
                size: TILE,
                tiles,
            };
            sheet.save(&folder.join(format!("{name}-{kind}.png")));
        }

        let mut masked = mesh.clone();
        sculpt(&mut masked, camera, SculptTool::Mask, false);
        let tiles = Look::ALL
            .into_iter()
            .map(|look| draw(&masked, look, false))
            .chain([draw(&mesh, Look::Light, true)])
            .collect();
        Sheet {
            columns: 3,
            size: TILE,
            tiles,
        }
        .save(&folder.join(format!("{name}-looks.png")));
    }
}

fn from_faces(faces: impl IntoIterator<Item = [Vec3; 3]>) -> Mesh {
    let mut builder = TriangleSoupBuilder::default();
    for face in faces {
        builder.push_triangle(face);
    }
    builder.finish().unwrap().0
}

fn faces_of(mesh: &Mesh) -> impl Iterator<Item = [Vec3; 3]> + '_ {
    mesh.triangles
        .iter()
        .map(|face| face.map(|vertex| mesh.positions[vertex as usize]))
}

/// The surface that a function makes from a grid of `columns` by `rows` cells.
fn surface(columns: usize, rows: usize, at: impl Fn(f32, f32) -> Vec3) -> Vec<[Vec3; 3]> {
    let point =
        |column: usize, row: usize| at(column as f32 / columns as f32, row as f32 / rows as f32);
    (0..columns * rows)
        .flat_map(|cell| {
            let (column, row) = (cell % columns, cell / columns);
            let [a, b, c, d] = [
                point(column, row),
                point(column + 1, row),
                point(column + 1, row + 1),
                point(column, row + 1),
            ];
            [[a, b, c], [a, c, d]]
        })
        .collect()
}

fn ball(columns: usize, rows: usize) -> Mesh {
    from_faces(surface(columns, rows, |u, v| {
        let (around, down) = ((u * TAU) % TAU, v * PI);
        let ring = if v == 0.0 || v == 1.0 {
            0.0
        } else {
            down.sin()
        };
        Vec3::new(around.cos() * ring, around.sin() * ring, -down.cos())
    }))
}

/// A closed shape around the Z axis from pairs of radius and height.
fn turned(columns: usize, profile: &[(f32, f32)]) -> Mesh {
    from_faces(surface(columns, profile.len() - 1, |u, v| {
        let (radius, height) = profile[(v * (profile.len() - 1) as f32).round() as usize];
        let around = ((u * columns as f32).round() as usize % columns) as f32 / columns as f32;
        let around = around * TAU;
        Vec3::new(around.cos() * radius, around.sin() * radius, height)
    }))
}

/// A flat outline in the XZ plane, given counterclockwise and star-shaped around its first point,
/// with a thickness along Y.
fn extruded(outline: &[(f32, f32)], thickness: f32) -> Vec<[Vec3; 3]> {
    let point = |index: usize, side: f32| {
        let (x, z) = outline[index % outline.len()];
        Vec3::new(x, side * thickness * 0.5, z)
    };
    (0..outline.len())
        .flat_map(|index| {
            let [a, b] = [index, index + 1];
            let mut faces = vec![
                [point(a, -1.0), point(b, -1.0), point(b, 1.0)],
                [point(a, -1.0), point(b, 1.0), point(a, 1.0)],
            ];
            if index != 0 && b < outline.len() {
                faces.push([point(0, -1.0), point(a, -1.0), point(b, -1.0)]);
                faces.push([point(0, 1.0), point(b, 1.0), point(a, 1.0)]);
            }
            faces
        })
        .collect()
}

/// Deterministic values from 0 to 1.
struct Noise(u32);

impl Noise {
    fn next(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (self.0 >> 8) as f32 / (1 << 24) as f32
    }
}

/// All kinds of shapes that brushes have to cope with.
fn shapes() -> Vec<(&'static str, Mesh)> {
    let half_disk = (0..=60)
        .map(|step| (step as f32 / 60.0 * PI).sin_cos())
        .map(|(z, x)| (x, z))
        .collect::<Vec<_>>();
    let fins = (0..5).flat_map(|index| {
        extruded(&half_disk, 0.12)
            .into_iter()
            .map(move |face| face.map(|point| point + Vec3::Y * index as f32 * 0.24))
    });
    let groove = [
        (0.0, 0.0),
        (1.0, -0.5),
        (1.0, 0.5),
        (0.3, 0.5),
        (0.2, 0.05),
        (-0.2, 0.05),
        (-0.3, 0.5),
        (-1.0, 0.5),
        (-1.0, -0.5),
    ];
    let screw = (0..=80)
        .map(|step| match step {
            0 => (0.0, -1.0),
            80 => (0.0, 1.0),
            _ if step % 4 < 2 => (0.2, step as f32 / 40.0 - 1.0),
            _ => (0.28, step as f32 / 40.0 - 1.0),
        })
        .collect::<Vec<_>>();
    let mut noise = Noise(5);
    let mut rough = ball(160, 80);
    for position in &mut rough.positions {
        *position *= 1.0 + (noise.next() - 0.5) * 0.02;
    }
    let mut uneven = ball(120, 60);
    uneven
        .positions
        .iter_mut()
        .for_each(|p| p.z = p.z.signum() * p.z.abs().powi(3));
    let sheet = |cells| {
        surface(cells, cells, |u, v| {
            let height = (u * 9.0).sin() * (v * 7.0).cos() * 0.12;
            Vec3::new(u * 2.0 - 1.0, v * 2.0 - 1.0, height)
        })
    };
    let mut crossing = sheet(20);
    crossing.extend(surface(20, 10, |u, v| {
        let u = u * 2.0 - 1.0;
        let height = ((u + 1.0) * 4.5).sin() * (3.5_f32).cos() * 0.12;
        Vec3::new(u, 0.0, height + v * 0.6)
    }));
    let mut tiny = ball(48, 24);
    tiny.positions
        .iter_mut()
        .for_each(|p| *p = *p * 0.01 + Vec3::new(40.0, -25.0, 60.0));
    let mut huge = extruded(&half_disk, 0.3);
    huge.iter_mut().flatten().for_each(|p| *p *= 20_000.0);
    // CAD programs export rounded edges as long strips, some of which are hardly wide at all.
    let mut rounded = Vec::new();
    let centers = [(0.9, 0.4), (-0.9, 0.4), (-0.9, -0.4), (0.9, -0.4)];
    for (quarter, (x, y)) in centers.into_iter().enumerate() {
        for step in 0..=14 {
            let angle = (quarter as f32 + step as f32 / 14.0) * FRAC_PI_2;
            let (sin, cos) = angle.sin_cos();
            let point = (x + cos * 0.05, y + sin * 0.05);
            rounded.extend([point, (point.0 - sin * 2.0e-5, point.1 + cos * 2.0e-5)]);
        }
    }
    let wedge = [
        (0.0, 0.0),
        (1.0, -0.02),
        (1.0, 0.0),
        (-1.0, 0.25),
        (-1.0, -0.25),
    ];
    let mut shapes = vec![
        ("cube", cube()),
        ("fins", from_faces(fins)),
        ("groove", from_faces(extruded(&groove, 1.0))),
        (
            "thin plate",
            turned(48, &[(0.0, -0.01), (1.0, -0.01), (1.0, 0.01), (0.0, 0.01)]),
        ),
        ("wedge", from_faces(extruded(&wedge, 0.8))),
        ("rounded edges", from_faces(extruded(&rounded, 2.0))),
        ("smooth ball", ball(200, 100)),
        ("coarse ball", ball(8, 5)),
        ("rough ball", rough),
        ("uneven ball", uneven),
        (
            "cylinder",
            turned(90, &[(0.0, -1.5), (0.4, -1.5), (0.4, 1.5), (0.0, 1.5)]),
        ),
        ("spike", turned(40, &[(0.0, -0.5), (0.5, -0.5), (0.0, 1.5)])),
        (
            "needle",
            turned(24, &[(0.0, -1.0), (0.03, -1.0), (0.03, 1.0), (0.0, 1.0)]),
        ),
        ("screw", turned(40, &screw)),
        (
            "ring",
            from_faces(surface(60, 24, |u, v| {
                let [u, v] = [
                    (u * 60.0).round() % 60.0 / 60.0,
                    (v * 24.0).round() % 24.0 / 24.0,
                ]
                .map(|turn| turn * TAU);
                let radius = 1.0 + v.cos() * 0.15;
                Vec3::new(u.cos() * radius, u.sin() * radius, v.sin() * 0.15)
            })),
        ),
        ("open sheet", from_faces(sheet(60))),
        ("crossing sheets", from_faces(crossing)),
        ("tiny ball", tiny),
        ("huge fin", from_faces(huge)),
    ];
    for (_, mesh) in &mut shapes {
        mesh.rebuild();
    }
    shapes
}

/// One way of using a tool.
#[derive(Clone, Copy, Debug)]
struct Case {
    tool: SculptTool,
    invert: bool,
    /// The radius of the brush as a fraction of the size of the model.
    size: f32,
}

impl Case {
    fn all() -> Vec<Self> {
        SculptTool::ALL
            .into_iter()
            .flat_map(|tool| [false, true].map(|invert| (tool, invert)))
            .filter(|&(tool, invert)| !invert || tool.can_invert())
            .flat_map(|(tool, invert)| [0.01, 0.03, 0.12].map(|size| Self { tool, invert, size }))
            .collect()
    }
}

/// What a tool did to a model.
#[derive(Debug, Default)]
struct Damage {
    /// The share of the touched vertices at which the surface is tangled.
    tangled: f32,
    /// How many vertices stick out of their surroundings like a needle.
    spikes: usize,
    added_faces: usize,
    slowest_ms: f32,
    /// The same for the end of a stroke.
    slowest_end_ms: f32,
    broken: Option<&'static str>,
}

fn is_tangled(mesh: &Mesh, vertex: u32) -> bool {
    !mesh.topology.non_manifold_vertices[vertex as usize] && is_folded(mesh, vertex)
}

/// Goes over two places of a model several times: at its sharpest edge and at its worst triangles,
/// because brushes break there first. Returns what the damaged place looks like from outside.
fn try_out(original: &Mesh, case: Case) -> (Mesh, Damage, [Vec3; 2], f32) {
    let Case { tool, invert, size } = case;
    let (minimum, maximum) = original.bounds().unwrap();
    let radius = (maximum - minimum).max_element() * size;
    let settings = BrushSettings {
        radius,
        strength: tool.default_strength(),
        hardness: tool.default_hardness(),
        invert,
        symmetry: None,
        accumulation: if tool.can_cap() && tool != SculptTool::Clay {
            Accumulation::Capped
        } else {
            Accumulation::Accumulate
        },
        add_detail: true,
    };
    let mut noise = Noise(3);
    let mut mesh = original.clone();
    let mut engine = SculptEngine::default();
    engine.reset_for_document(&mesh);
    let mut damage = Damage::default();
    let mut edits = Vec::new();
    let mut first_place = [Vec3::ZERO, Vec3::Z];
    for place in 0..2 {
        let reach = (maximum - minimum).length();
        // Places with a direction from which they are visible. People rarely look at a surface
        // straight from above.
        let mut candidates = Vec::new();
        for _ in 0..400 {
            let vertex = (noise.next() * original.positions.len() as f32) as u32;
            let position = original.positions[vertex as usize];
            let normal = original.normals[vertex as usize];
            let (side, up) = normal.any_orthonormal_pair();
            let tilt = side * (noise.next() - 0.5) + up * (noise.next() - 0.5);
            let view = -(normal + tilt * 2.0).normalize();
            let hit = original.raycast(position - view * reach, view);
            // A ray that ends exactly at an edge can miss it.
            if hit.is_none_or(|hit| hit.position.distance(position) < radius * 0.1) {
                candidates.push((vertex, view));
            }
        }
        let (vertex, view) = if place == 0 {
            let sharpness = |&(vertex, _): &(u32, Vec3)| original.vertex_sharpness(vertex);
            candidates
                .into_iter()
                .max_by(|a, b| sharpness(a).total_cmp(&sharpness(b)))
        } else {
            // The worst triangles come next.
            let quality = |&(vertex, _): &(u32, Vec3)| {
                original.topology.vertex_triangles[vertex as usize]
                    .iter()
                    .map(|&face| {
                        let corners = original.triangles[face as usize];
                        triangle_quality(corners.map(|v| original.positions[v as usize]))
                    })
                    .fold(1.0, f32::min)
            };
            candidates
                .into_iter()
                .min_by(|a, b| quality(a).total_cmp(&quality(b)))
        }
        .expect("a model is visible from outside");
        let start = original.positions[vertex as usize];
        let (side, _) = view.any_orthonormal_pair();
        let along = side;
        let across = along.cross(view);
        if place == 0 {
            first_place = [start, -view];
        }
        for round in 0..4 {
            engine.begin_stroke(&mesh);
            let mut is_grabbing = false;
            for step in 0..60 {
                let progress = step as f32 / 60.0;
                let wobble = (progress * 9.0 + round as f32 * 2.3).sin() * 0.5;
                let point = start + (along * (progress - 0.5) * 6.0 + across * wobble) * radius;
                let hit = mesh.raycast(point - view * radius * 4.0, view);
                let mut started = Instant::now();
                if tool == SculptTool::Grab {
                    if is_grabbing {
                        let pull = (along * wobble - view * 0.5 + across * 0.5) * radius / 40.0;
                        engine.apply_grab_delta(&mut mesh, pull);
                    } else if let Some(hit) = hit {
                        let sample = BrushSample::from_hit(&hit, 1.0, false, DAB_SPACING);
                        is_grabbing = engine.anchor_grab(&mut mesh, &settings, sample);
                    }
                } else if let Some(hit) = hit {
                    let sample = BrushSample::from_hit(&hit, 1.0, false, DAB_SPACING);
                    engine.apply_sample(&mut mesh, tool, &settings, sample, DabKind::Spatial);
                    // The app draws the window between the steps, so each one counts by itself.
                    while engine.waiting_tool().is_some() {
                        let elapsed = started.elapsed().as_secs_f32() * 1000.0;
                        damage.slowest_ms = damage.slowest_ms.max(elapsed);
                        started = Instant::now();
                        engine.apply_waiting_dab(&mut mesh);
                    }
                }
                let elapsed = started.elapsed().as_secs_f32() * 1000.0;
                damage.slowest_ms = damage.slowest_ms.max(elapsed);
            }
            let started = Instant::now();
            edits.push(engine.end_stroke(&mut mesh).edit);
            damage.slowest_end_ms = damage
                .slowest_end_ms
                .max(started.elapsed().as_secs_f32() * 1000.0);
        }
    }

    let is_touched = |vertex: u32| {
        original.positions.get(vertex as usize) != Some(&mesh.positions[vertex as usize])
    };
    let touched = (0..mesh.positions.len() as u32).filter(|&vertex| is_touched(vertex));
    let touched = touched.collect::<Vec<_>>();
    let tangled = touched
        .iter()
        .filter(|&&vertex| {
            let was_tangled =
                (vertex as usize) < original.positions.len() && is_tangled(original, vertex);
            !was_tangled && is_tangled(&mesh, vertex)
        })
        .count();
    damage.tangled = tangled as f32 / touched.len().max(1) as f32;
    // A single vertex that sticks out of its surroundings.
    damage.spikes = touched
        .iter()
        .filter(|&&vertex| {
            let position = mesh.positions[vertex as usize];
            let neighbors = &mesh.topology.vertex_neighbors[vertex as usize];
            let offsets = neighbors
                .iter()
                .map(|&neighbor| mesh.positions[neighbor as usize] - position);
            let height = (offsets.clone().sum::<Vec3>() / neighbors.len() as f32).length();
            let is_narrow = offsets
                .clone()
                .all(|offset| offsets.clone().all(|other| offset.dot(other) > 0.0));
            is_narrow && height > radius * 0.1
        })
        .count();
    damage.added_faces = mesh
        .triangles
        .len()
        .saturating_sub(original.triangles.len());
    let state = |mesh: &Mesh| {
        (
            mesh.topology.boundary_edge_count(),
            mesh.topology.non_manifold_vertex_count(),
        )
    };
    if mesh.validate().is_err() {
        damage.broken = Some("invalid mesh");
    } else if original.topology.boundary_edge_count() == 0 && state(&mesh).0 != 0 {
        damage.broken = Some("holes");
    }
    let mut undone = mesh.clone();
    for edit in edits.iter().rev() {
        let _ = edit.apply_before(&mut undone);
    }
    if undone.positions != original.positions
        || undone.triangles != original.triangles
        || undone.mask != original.mask
    {
        damage.broken = Some("undo");
    }
    (mesh, damage, first_place, radius)
}

/// The surroundings of a place, turned toward the viewer.
fn close_up(mesh: &Mesh, [place, outward]: [Vec3; 2], radius: f32) -> (Mesh, CameraFrame) {
    let area = Rect::from_min_size(Pos2::ZERO, vec2(SMALL_TILE[0] as f32, SMALL_TILE[1] as f32));
    let mut camera = Camera::default();
    let extent = Vec3::splat(2.0);
    camera.fit(-extent, extent);
    let camera = camera.frame(area).unwrap();
    let turn = Quat::from_rotation_arc(outward, camera.eye().normalize());
    let near = faces_of(mesh)
        .filter(|face| {
            face.iter()
                .any(|point| point.distance(place) < radius * 9.0)
        })
        .map(|face| face.map(|point| turn * ((point - place) / radius)));
    let mut mesh = from_faces(near);
    mesh.rebuild();
    (mesh, camera)
}

const SMALL_TILE: [u32; 2] = [320, 240];

/// Tries every tool on every model and prints what went wrong. `ONLY` limits it to models whose
/// name contains one of the texts, separated by commas.
#[test]
#[ignore = "takes minutes and draws pictures, which someone has to look at"]
fn try_every_tool_on_every_model() {
    let folder = PathBuf::from(std::env::var_os("SCULPT_LITE_PICTURES").expect("a folder"));
    let state = egui_kittest::wgpu::create_render_state(
        egui_kittest::wgpu::default_wgpu_setup(),
        egui_wgpu::RendererOptions::default(),
    );
    let only = std::env::var("ONLY").unwrap_or_default();
    let tools = std::env::var("TOOLS").unwrap_or_default();
    let shapes = shapes()
        .into_iter()
        .map(|(name, mesh)| (name.to_owned(), mesh));
    let files = models()
        .into_iter()
        .skip(1)
        .map(|(name, mesh, _)| (name, mesh));
    for (name, original) in shapes
        .chain(files)
        .filter(|(name, _)| only.is_empty() || only.split(',').any(|only| name.contains(only)))
    {
        let cases = Case::all()
            .into_iter()
            .filter(|case| {
                tools.is_empty() || tools.split(',').any(|tool| tool == case.tool.label())
            })
            .collect::<Vec<_>>();
        // Threads of their own, because a worker of the thread pool would do other cases while it
        // waits for a brush, which spoils the times.
        let next = AtomicUsize::new(0);
        let mut results = std::thread::scope(|scope| {
            // Times are only exact if nothing else runs.
            let count = if tools.is_empty() { 4 } else { 1 };
            let workers = (0..count).map(|_| {
                scope.spawn(|| {
                    let mut results = Vec::new();
                    while let index = next.fetch_add(1, Ordering::Relaxed)
                        && let Some(&case) = cases.get(index)
                    {
                        let (mesh, damage, place, radius) = try_out(&original, case);
                        let (mesh, camera) = close_up(&mesh, place, radius);
                        results.push((index, (mesh, camera, damage)));
                    }
                    results
                })
            });
            let workers = workers.collect::<Vec<_>>();
            workers
                .into_iter()
                .flat_map(|worker| worker.join().unwrap())
                .collect::<Vec<_>>()
        });
        results.sort_unstable_by_key(|&(index, _)| index);
        let mut tiles = Vec::new();
        for (case, (_, (mesh, camera, damage))) in cases.iter().zip(&results) {
            let is_bad = damage.tangled > 0.002
                || damage.spikes != 0
                || damage.added_faces > 300_000
                || damage.broken.is_some();
            println!(
                "{} {name:<16} {:<8} {:<8} {:.2}  tangled {:>6.2}%  spikes {:>4}  added {:>7}  slowest {:>6.1} ms  end {:>5.1} ms  {}",
                if is_bad { "BAD" } else { "ok " },
                case.tool.label(),
                if case.invert { "inverted" } else { "" },
                case.size,
                damage.tangled * 100.0,
                damage.spikes,
                damage.added_faces,
                damage.slowest_ms,
                damage.slowest_end_ms,
                damage.broken.unwrap_or_default(),
            );
            let gpu = (&state.device, &state.queue);
            tiles.push(render_offscreen(
                gpu,
                mesh,
                *camera,
                Look::Normals,
                false,
                SMALL_TILE,
            ));
        }
        let sheet = Sheet {
            columns: 6,
            size: SMALL_TILE,
            tiles,
        };
        sheet.save(&folder.join(format!("matrix-{}.png", name.replace(' ', "-"))));
    }
}
