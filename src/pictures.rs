//! Draws the brushes and looks as pictures, to judge them by eye. `SCULPT_LITE_PICTURES` is the
//! folder for the pictures, `SCULPT_LITE_MODELS` a list of STL files separated by colons.

use std::path::{Path, PathBuf};

use eframe::{
    egui::{IconData, Pos2, Rect, Vec2, pos2, vec2},
    icon_data::IconDataExt as _,
};
use glam::Vec3;

use crate::{
    camera::{Camera, CameraFrame},
    look::Look,
    mesh::{Mesh, TriangleSoupBuilder},
    renderer::render_offscreen,
    sculpt::{
        Accumulation, BrushSample, BrushSettings, DAB_SPACING, DabKind, SculptEngine, SculptTool,
    },
    stl::load_stl,
};

const TILE: [u32; 2] = [560, 420];

/// Pictures side by side.
struct Sheet {
    columns: u32,
    tiles: Vec<Vec<u8>>,
}

impl Sheet {
    fn save(self, path: &Path) {
        let [width, height] = TILE;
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
    for path in std::env::split_paths(&paths) {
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
                engine.apply_sample(mesh, tool, &settings(units), sample, DabKind::Spatial);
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
            let sheet = Sheet { columns: 4, tiles };
            sheet.save(&folder.join(format!("{name}-{kind}.png")));
        }

        let mut masked = mesh.clone();
        sculpt(&mut masked, camera, SculptTool::Mask, false);
        let tiles = Look::ALL
            .into_iter()
            .map(|look| draw(&masked, look, false))
            .chain([draw(&mesh, Look::Light, true)])
            .collect();
        Sheet { columns: 3, tiles }.save(&folder.join(format!("{name}-looks.png")));
    }
}
